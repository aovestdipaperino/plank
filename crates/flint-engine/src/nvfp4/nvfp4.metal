// NVFP4 kernels for flint-engine. The block decode mirrors upstream ggml
// (llama.cpp 970b51c): 36-byte blocks of 64 values, four UE4M3 scales
// (halved on decode) then 32 bytes of codes into the doubled E2M1 table.
// Activations and accumulation are f32. Every kernel multiplies its output
// by the weight's tensor scale (per expert for the MoE kernels).
//
// The launch constants (SIMD_WIDTH, MV_ROWS_PER_SG, MV_SG_PER_TG, MM_TN,
// MM_TT, MM_THREADS, SUM_THREADS) are not defined here: metal.rs prepends
// them from the Rust constants its dispatches use.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant float KVALUES[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

inline float ue4m3_to_f32(uchar x) {
    if (x == 0 || x == 0x7F) {
        return 0.0f;
    }
    int e = (x >> 3) & 0xF;
    float m = float(x & 0x7);
    float raw = e == 0 ? ldexp(m, -9) : ldexp(1.0f + m / 8.0f, e - 7);
    return raw * 0.5f;
}

// Adds to acc[r] this lane's share of the dot of rows r < rows (row_bytes
// apart from w0) with x, k values long. The lane takes every SIMD_WIDTH-th
// 16-value run of all the rows at once, so one x load serves every row and
// the rows' code loads are in flight together. Codes are read as 32-bit
// words: rows, blocks and runs all start on 4-byte boundaries.
inline void rows_dot(
    device const uchar *w0,
    uint row_bytes,
    uint rows,
    device const float *x,
    uint k,
    uint lane,
    thread float *acc)
{
    uint nsub = k / 16;
    for (uint sb = lane; sb < nsub; sb += SIMD_WIDTH) {
        uint b = sb >> 2;
        uint s = sb & 3;
        device const packed_float4 *xs = (device const packed_float4 *)(x + b * 64 + s * 16);
        float4 xv[4] = {float4(xs[0]), float4(xs[1]), float4(xs[2]), float4(xs[3])};
        for (uint r = 0; r < rows; ++r) {
            device const uchar *blk = w0 + r * row_bytes + b * 36;
            device const uint *qw = (device const uint *)(blk + 4 + s * 8);
            uint q[2] = {qw[0], qw[1]};
            float lo = 0.0f;
            float hi = 0.0f;
            for (uint j = 0; j < 8; ++j) {
                uint byte = (q[j >> 2] >> ((j & 3) * 8)) & 0xFF;
                lo += KVALUES[byte & 0xF] * xv[j >> 2][j & 3];
                hi += KVALUES[byte >> 4] * xv[2 + (j >> 2)][j & 3];
            }
            acc[r] += (lo + hi) * ue4m3_to_f32(blk[s]);
        }
    }
}

struct MatParams {
    uint k;          // columns (input width)
    uint n;          // rows (output width)
    uint tokens;
    uint row_bytes;
    float scale;
};

// One token per threadgroup row of the grid; each simdgroup computes
// MV_ROWS_PER_SG rows, its SIMD_WIDTH lanes splitting the row's 16-value runs.
kernel void mv_nvfp4(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MatParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint t = tg.y;
    uint row0 = (tg.x * MV_SG_PER_TG + sg) * MV_ROWS_PER_SG;
    if (row0 >= p.n) {
        return; // uniform across the simdgroup
    }
    uint rows = min(uint(MV_ROWS_PER_SG), p.n - row0);
    device const float *xt = x + (ulong)t * p.k;
    float acc[MV_ROWS_PER_SG] = {};
    rows_dot(w + (ulong)row0 * p.row_bytes, p.row_bytes, rows, xt, p.k, lane, acc);
    for (uint r = 0; r < rows; ++r) {
        float a = simd_sum(acc[r]);
        if (lane == 0) {
            y[(ulong)t * p.n + row0 + r] = a * p.scale;
        }
    }
}

// Each thread loads one 16-value run (of four per block) of one row and one
// token, so the threads cover the tile's MM_TN rows and MM_TT tokens.
static_assert(MM_THREADS == 4 * MM_TN && MM_TN == MM_TT, "mm_nvfp4 thread mapping");
static_assert(MM_TN == 32, "mm_nvfp4 uses a 2x2 grid of 16x16 simdgroup patches");

// mm_nvfp4 stages in f16, as llama.cpp's matmul does: the weights decode
// exactly into f16 and the activations round to it, and the products
// accumulate in f32. mm_nvfp4_f32 stages in f32, for inputs that can exceed
// f16's range (a down projection's SiLU(gate) * up).
// MM_THREADS threads = 4 simdgroups in a 2x2 arrangement, each owning a
// 16x16 patch of the MM_TN x MM_TT (rows x tokens) output tile as 2x2 8x8
// f32 matrices. Each step decodes one 64-value block column of MM_TN weight
// rows into threadgroup memory next to the matching MM_TT tokens of x.
template <typename T>
inline void mm_impl(
    device const uchar *w,
    device const float *x,
    device float *y,
    constant MatParams &p,
    uint3 tg,
    uint tid,
    uint sg,
    threadgroup T *ws,
    threadgroup T *xs,
    threadgroup float *cs)
{
    uint n0 = tg.x * MM_TN;
    uint t0 = tg.y * MM_TT;
    uint sn = (sg & 1) * 16;
    uint st = (sg >> 1) * 16;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            acc[i][j] = simdgroup_float8x8(0.0f);
        }
    }
    uint r = tid / 4; // 0..MM_TN-1: the weight row / token this thread loads
    uint s = tid % 4; // 0..3: which 16-value run
    uint nb = p.k / 64;
    for (uint b = 0; b < nb; ++b) {
        threadgroup T *wd = ws + r * 64 + s * 16;
        uint row = n0 + r;
        if (row < p.n) {
            device const uchar *blk = w + (ulong)row * p.row_bytes + b * 36;
            float d = ue4m3_to_f32(blk[s]);
            device const uchar *qs = blk + 4 + s * 8;
            for (uint j = 0; j < 8; ++j) {
                uchar q = qs[j];
                wd[j] = T(KVALUES[q & 0xF] * d);
                wd[j + 8] = T(KVALUES[q >> 4] * d);
            }
        } else {
            for (uint j = 0; j < 16; ++j) {
                wd[j] = T(0.0f);
            }
        }
        threadgroup T *xd = xs + r * 64 + s * 16;
        uint t = t0 + r;
        if (t < p.tokens) {
            device const float *src = x + (ulong)t * p.k + b * 64 + s * 16;
            for (uint j = 0; j < 16; ++j) {
                xd[j] = T(src[j]);
            }
        } else {
            for (uint j = 0; j < 16; ++j) {
                xd[j] = T(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_matrix<T, 8, 8> a[2];
            simdgroup_matrix<T, 8, 8> bm[2];
            for (uint i = 0; i < 2; ++i) {
                // A[n][k] straight from ws.
                simdgroup_load(a[i], ws + (sn + i * 8) * 64 + kk, 64);
            }
            for (uint j = 0; j < 2; ++j) {
                // xs holds [t][k]; transposed it is B[k][t].
                simdgroup_load(bm[j], xs + (st + j * 8) * 64 + kk, 64, ulong2(0, 0), true);
            }
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // acc[i][j] is C[n][t]; store it transposed so cs is [t][n].
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], cs + (st + j * 8) * MM_TN + (sn + i * 8), MM_TN, ulong2(0, 0), true);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < MM_TT * MM_TN; e += MM_THREADS) {
        uint tt = e / MM_TN;
        uint nn = e % MM_TN;
        uint t = t0 + tt;
        uint n = n0 + nn;
        if (t < p.tokens && n < p.n) {
            y[(ulong)t * p.n + n] = cs[e] * p.scale;
        }
    }
}

#define MM_KERNEL(NAME, T)                                                     \
    kernel void NAME(                                                          \
        device const uchar *w [[buffer(0)]],                                   \
        device const float *x [[buffer(1)]],                                   \
        device float *y [[buffer(2)]],                                         \
        constant MatParams &p [[buffer(3)]],                                   \
        uint3 tg [[threadgroup_position_in_grid]],                             \
        uint tid [[thread_index_in_threadgroup]],                              \
        uint sg [[simdgroup_index_in_threadgroup]])                            \
    {                                                                          \
        threadgroup T ws[MM_TN * 64];                                          \
        threadgroup T xs[MM_TT * 64];                                          \
        threadgroup float cs[MM_TT * MM_TN];                                   \
        mm_impl<T>(w, x, y, p, tg, tid, sg, ws, xs, cs);                       \
    }

MM_KERNEL(mm_nvfp4, half)
MM_KERNEL(mm_nvfp4_f32, float)

// The routed experts' activation of gate and up. Flint's is SiLU(gate) * up;
// a crate that compiles these kernels into its own library (inkling-engine)
// may define MOE_ACT before this file to use another.
#ifndef MOE_ACT
#define MOE_ACT(g, u) ((g) / (1.0f + exp(-(g))) * (u))
#endif

struct MoeParams {
    uint d;                 // model width (gate/up columns, down rows)
    uint f;                 // expert FFN width (gate/up rows, down columns)
    uint slots;             // tokens * k_used
    uint k_used;
    uint experts;
    uint gu_row_bytes;
    uint gu_expert_bytes;
    uint down_row_bytes;
    uint down_expert_bytes;
};

// h[slot][r] = MOE_ACT (SiLU in flint) of gs[e] * gate_e[r].x and
// us[e] * up_e[r].x, e = ids[slot].
kernel void moe_gate_up(
    device const uchar *wg [[buffer(0)]],
    device const uchar *wu [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const uint *ids [[buffer(3)]],
    device const float *gs [[buffer(4)]],
    device const float *us [[buffer(5)]],
    device float *h [[buffer(6)]],
    constant MoeParams &p [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint slot = tg.y;
    uint e = ids[slot];
    uint row0 = (tg.x * MV_SG_PER_TG + sg) * MV_ROWS_PER_SG;
    device float *hs = h + (ulong)slot * p.f;
    if (e >= p.experts) {
        // Out-of-range slot: contributes nothing (the CPU path errors instead).
        if (lane == 0) {
            for (uint r = 0; r < MV_ROWS_PER_SG && row0 + r < p.f; ++r) {
                hs[row0 + r] = 0.0f;
            }
        }
        return;
    }
    if (row0 >= p.f) {
        return;
    }
    uint rows = min(uint(MV_ROWS_PER_SG), p.f - row0);
    device const float *xt = x + (ulong)(slot / p.k_used) * p.d;
    ulong off = (ulong)e * p.gu_expert_bytes + (ulong)row0 * p.gu_row_bytes;
    float g[MV_ROWS_PER_SG] = {};
    float u[MV_ROWS_PER_SG] = {};
    rows_dot(wg + off, p.gu_row_bytes, rows, xt, p.d, lane, g);
    rows_dot(wu + off, p.gu_row_bytes, rows, xt, p.d, lane, u);
    for (uint r = 0; r < rows; ++r) {
        float gr = simd_sum(g[r]) * gs[e];
        float ur = simd_sum(u[r]) * us[e];
        if (lane == 0) {
            hs[row0 + r] = MOE_ACT(gr, ur);
        }
    }
}

// ys[slot][r] = (ds[e] * down_e[r].h[slot]) * route[slot].
kernel void moe_down(
    device const uchar *wd [[buffer(0)]],
    device const float *h [[buffer(1)]],
    device const uint *ids [[buffer(2)]],
    device const float *ds [[buffer(3)]],
    device const float *route [[buffer(4)]],
    device float *ys [[buffer(5)]],
    constant MoeParams &p [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint slot = tg.y;
    uint e = ids[slot];
    uint row0 = (tg.x * MV_SG_PER_TG + sg) * MV_ROWS_PER_SG;
    device float *yo = ys + (ulong)slot * p.d;
    if (e >= p.experts) {
        if (lane == 0) {
            for (uint r = 0; r < MV_ROWS_PER_SG && row0 + r < p.d; ++r) {
                yo[row0 + r] = 0.0f;
            }
        }
        return;
    }
    if (row0 >= p.d) {
        return;
    }
    uint rows = min(uint(MV_ROWS_PER_SG), p.d - row0);
    device const float *hs = h + (ulong)slot * p.f;
    ulong off = (ulong)e * p.down_expert_bytes + (ulong)row0 * p.down_row_bytes;
    float acc[MV_ROWS_PER_SG] = {};
    rows_dot(wd + off, p.down_row_bytes, rows, hs, p.f, lane, acc);
    for (uint r = 0; r < rows; ++r) {
        float a = simd_sum(acc[r]);
        if (lane == 0) {
            yo[row0 + r] = a * ds[e] * route[slot];
        }
    }
}

// out[t][i] = sum over j in slot order of ys[t * k_used + j][i].
kernel void moe_sum(
    device const float *ys [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant MoeParams &p [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint t = tg.y;
    uint i = tg.x * SUM_THREADS + tid;
    if (i >= p.d) {
        return;
    }
    float acc = 0.0f;
    for (uint j = 0; j < p.k_used; ++j) {
        acc += ys[((ulong)t * p.k_used + j) * p.d + i];
    }
    out[(ulong)t * p.d + i] = acc;
}
