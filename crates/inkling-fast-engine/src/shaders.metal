#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#ifdef INKLING_HAS_NAX
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct block_q8_0 {
    half d;
    char qs[32];
};

static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");

// ============================================================================
// 1. Embedding lookup (Q8_0) + RMSNorm
// ============================================================================
kernel void embed_q8_0_norm(
    device const block_q8_0* embd [[buffer(0)]],
    device const float* norm_w    [[buffer(1)]],
    device float* out             [[buffer(2)]],
    constant uint& token_id       [[buffer(3)]],
    constant uint& dim            [[buffer(4)]],
    constant float& eps           [[buffer(5)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint tg_size                  [[threads_per_threadgroup]]
) {
    uint n_blocks = dim / 32;
    device const block_q8_0* row = embd + (ulong)token_id * n_blocks;

    float sum_sq = 0.0f;
    for (uint i = tid; i < dim; i += tg_size) {
        uint b = i >> 5;
        uint q = i & 31;
        float val = float(row[b].d) * float(row[b].qs[q]);
        out[i] = val;
        sum_sq += val * val;
    }

    threadgroup float shared[32];
    sum_sq = simd_sum(sum_sq);
    uint lane = tid & 31;
    uint sg = tid >> 5;
    if (lane == 0) shared[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_sg = (tg_size + 31) >> 5;
    float total = 0.0f;
    if (tid < n_sg) total = shared[tid];
    total = simd_sum(total);
    if (tid == 0) shared[0] = rsqrt(total / float(dim) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = shared[0];
    for (uint i = tid; i < dim; i += tg_size) {
        out[i] = out[i] * scale * norm_w[i];
    }
}

// ============================================================================
// 2. RMSNorm (weighted or plain if has_weight == 0)
// ============================================================================
kernel void rms_norm(
    device const float* x      [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out          [[buffer(2)]],
    constant uint& dim         [[buffer(3)]],
    constant float& eps        [[buffer(4)]],
    constant uint& has_weight  [[buffer(5)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    float sum_sq = 0.0f;
    for (uint i = tid; i < dim; i += tg_size) {
        float v = x[i];
        sum_sq += v * v;
    }

    threadgroup float shared[32];
    sum_sq = simd_sum(sum_sq);
    uint lane = tid & 31;
    uint sg = tid >> 5;
    if (lane == 0) shared[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_sg = (tg_size + 31) >> 5;
    float total = (tid < n_sg) ? shared[tid] : 0.0f;
    total = simd_sum(total);
    if (tid == 0) shared[0] = rsqrt(total / float(dim) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = shared[0];
    if (has_weight) {
        for (uint i = tid; i < dim; i += tg_size) {
            out[i] = x[i] * scale * weight[i];
        }
    } else {
        for (uint i = tid; i < dim; i += tg_size) {
            out[i] = x[i] * scale;
        }
    }
}

// ============================================================================
// 2b. Fused plain RMSNorm(live_raw) + DepthAttention(stack, live) + optional weighted RMSNorm!
//     Eliminates ~139 serial 1-TG dispatches per decode token (D=2304, 256 threads = 9 elems/thread).
//     Dispatch: grid = (n_queries, 1, 1), tg = (256, 1, 1)
// ============================================================================
kernel void rms_depth_attn_rms_fused(
    device const float* live_raw  [[buffer(0)]],
    device const float* stack     [[buffer(1)]],
    device const float* query     [[buffer(2)]],
    device const float* norm_w    [[buffer(3)]],
    device float* live_normed_out [[buffer(4)]],
    device float* out_raw         [[buffer(5)]],
    device float* out_normed      [[buffer(6)]],
    constant uint& n_stack        [[buffer(7)]],
    constant uint& dim            [[buffer(8)]],
    constant float& eps           [[buffer(9)]],
    constant uint& save_live      [[buffer(10)]],
    constant uint& do_post_norm   [[buffer(11)]],
    uint q_idx                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint tg_size                  [[threads_per_threadgroup]]
) {
    float lv[9];
    float sum_sq = 0.0f;
    for (uint j = 0; j < 9; ++j) {
        uint i = tid + j * 256;
        float v = (i < dim) ? live_raw[i] : 0.0f;
        lv[j] = v;
        sum_sq += v * v;
    }

    threadgroup float shared[32];
    threadgroup float scores[16];
    uint lane = tid & 31;
    uint sg = tid >> 5;

    sum_sq = simd_sum(sum_sq);
    if (lane == 0) shared[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (tid < 8) ? shared[tid] : 0.0f;
    total = simd_sum(total);
    if (tid == 0) shared[0] = rsqrt(total / float(dim) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float live_scale = shared[0];
    for (uint j = 0; j < 9; ++j) {
        lv[j] *= live_scale;
        if (save_live && q_idx == 0) {
            uint i = tid + j * 256;
            if (i < dim) live_normed_out[i] = lv[j];
        }
    }

    uint total_m = n_stack + 1;
    device const float* q = query + q_idx * dim;
    float inv_sqrt_d = rsqrt(float(dim));

    for (uint m = 0; m < n_stack; ++m) {
        device const float* src = stack + m * dim;
        float dotv = 0.0f;
        for (uint j = 0; j < 9; ++j) {
            uint i = tid + j * 256;
            if (i < dim) dotv += src[i] * q[i];
        }
        dotv = simd_sum(dotv);
        if (lane == 0) shared[sg] = dotv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s = (tid < 8) ? shared[tid] : 0.0f;
        s = simd_sum(s);
        if (tid == 0) scores[m] = s * inv_sqrt_d;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    {
        float dotv = 0.0f;
        for (uint j = 0; j < 9; ++j) {
            uint i = tid + j * 256;
            if (i < dim) dotv += lv[j] * q[i];
        }
        dotv = simd_sum(dotv);
        if (lane == 0) shared[sg] = dotv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s = (tid < 8) ? shared[tid] : 0.0f;
        s = simd_sum(s);
        if (tid == 0) scores[n_stack] = s * inv_sqrt_d;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        float mx = scores[0];
        for (uint m = 1; m < total_m; ++m) mx = max(mx, scores[m]);
        float s = 0.0f;
        for (uint m = 0; m < total_m; ++m) {
            scores[m] = exp(scores[m] - mx);
            s += scores[m];
        }
        float inv_s = 1.0f / s;
        for (uint m = 0; m < total_m; ++m) scores[m] *= inv_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dst_raw = out_raw + q_idx * dim;
    float acc[9];
    float sum_sq2 = 0.0f;
    float w_live = scores[n_stack];
    for (uint j = 0; j < 9; ++j) {
        uint i = tid + j * 256;
        if (i < dim) {
            float v = w_live * lv[j];
            for (uint m = 0; m < n_stack; ++m) {
                v += scores[m] * stack[m * dim + i];
            }
            acc[j] = v;
            dst_raw[i] = v;
            sum_sq2 += v * v;
        }
    }

    if (do_post_norm) {
        sum_sq2 = simd_sum(sum_sq2);
        if (lane == 0) shared[sg] = sum_sq2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot2 = (tid < 8) ? shared[tid] : 0.0f;
        tot2 = simd_sum(tot2);
        if (tid == 0) shared[0] = rsqrt(tot2 / float(dim) + eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float post_scale = shared[0];
        device float* dst_n = out_normed + q_idx * dim;
        for (uint j = 0; j < 9; ++j) {
            uint i = tid + j * 256;
            if (i < dim) dst_n[i] = acc[j] * post_scale * norm_w[i];
        }
    }
}

// ============================================================================
// 3. Depth Attention (attn_res)
//    stack: [n_stack, D], live: [D] (already plain-RMS-normed)
//    query: [n_queries, D]
//    out:   [n_queries, D]
//    Dispatched with grid = (n_queries, 1, 1), tg = (256, 1, 1)
// ============================================================================
kernel void depth_attention(
    device const float* stack  [[buffer(0)]],
    device const float* live   [[buffer(1)]],
    device const float* query  [[buffer(2)]],
    device float* out          [[buffer(3)]],
    constant uint& n_stack     [[buffer(4)]],
    constant uint& dim         [[buffer(5)]],
    uint q_idx                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    uint total_m = n_stack + 1;
    device const float* q = query + q_idx * dim;
    float inv_sqrt_d = rsqrt(float(dim));

    threadgroup float scores[16];
    threadgroup float shared[32];

    for (uint m = 0; m < total_m; ++m) {
        device const float* src = (m < n_stack) ? (stack + m * dim) : live;
        float dot = 0.0f;
        for (uint i = tid; i < dim; i += tg_size) {
            dot += src[i] * q[i];
        }
        dot = simd_sum(dot);
        uint lane = tid & 31;
        uint sg = tid >> 5;
        if (lane == 0) shared[sg] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_sg = (tg_size + 31) >> 5;
        float sum = (tid < n_sg) ? shared[tid] : 0.0f;
        sum = simd_sum(sum);
        if (tid == 0) scores[m] = sum * inv_sqrt_d;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        float mx = scores[0];
        for (uint m = 1; m < total_m; ++m) mx = max(mx, scores[m]);
        float s = 0.0f;
        for (uint m = 0; m < total_m; ++m) {
            scores[m] = exp(scores[m] - mx);
            s += scores[m];
        }
        float inv_s = 1.0f / s;
        for (uint m = 0; m < total_m; ++m) scores[m] *= inv_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dst = out + q_idx * dim;
    for (uint i = tid; i < dim; i += tg_size) {
        float acc = 0.0f;
        for (uint m = 0; m < total_m; ++m) {
            device const float* src = (m < n_stack) ? (stack + m * dim) : live;
            acc += scores[m] * src[i];
        }
        dst[i] = acc;
    }
}

// ============================================================================
// 4. Loop Message Gate (fused 2-step or single-kernel):
//    Step A: concat(plainNorm(h), plainNorm(msg)) -> buf_both [2*D]
//    Step B: st[64] = down[64, 2*D] @ buf_both
//    Step C: out[i] = (1 - tanh(dot(forget[i], st))) * h[i] + tanh(dot(gain[i], st)) * msg[i]
// ============================================================================
kernel void loop_gate_prepare_both(
    device const float* h   [[buffer(0)]],
    device const float* msg [[buffer(1)]],
    device float* both      [[buffer(2)]],
    constant uint& dim      [[buffer(3)]],
    constant float& eps     [[buffer(4)]],
    uint which              [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]],
    uint tg_size            [[threads_per_threadgroup]]
) {
    device const float* src = (which == 0) ? h : msg;
    device float* dst = both + which * dim;
    float sum_sq = 0.0f;
    for (uint i = tid; i < dim; i += tg_size) {
        float v = src[i];
        sum_sq += v * v;
    }
    threadgroup float shared[32];
    sum_sq = simd_sum(sum_sq);
    if ((tid & 31) == 0) shared[tid >> 5] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31) >> 5;
    float tot = (tid < n_sg) ? shared[tid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0) shared[0] = rsqrt(tot / float(dim) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = shared[0];
    for (uint i = tid; i < dim; i += tg_size) {
        dst[i] = src[i] * sc;
    }
}

kernel void loop_gate_apply(
    device const float* h        [[buffer(0)]],
    device const float* msg      [[buffer(1)]],
    device const float* st       [[buffer(2)]],
    device const float* w_forget [[buffer(3)]],
    device const float* w_gain   [[buffer(4)]],
    device float* out            [[buffer(5)]],
    constant uint& dim           [[buffer(6)]],
    constant uint& rank          [[buffer(7)]],
    uint gid                     [[thread_position_in_grid]]
) {
    if (gid >= dim) return;
    device const float* wf = w_forget + gid * rank;
    device const float* wg = w_gain + gid * rank;
    float f = 0.0f;
    float g = 0.0f;
    for (uint r = 0; r < rank; ++r) {
        float s = st[r];
        f += wf[r] * s;
        g += wg[r] * s;
    }
    out[gid] = (1.0f - tanh(f)) * h[gid] + tanh(g) * msg[gid];
}

// ============================================================================
// 4b. Vectorized & Batched Loop Gate Kernels (exp-04)
//     - loop_gate_prepare_3way: prepares gate_both[3, 2*D] in 1 dispatch (grid=6)
//     - loop_gate_down_3way: computes gate_st[3, 64] in 1 dispatch (grid=(16,3,1))
//     - loop_gate_apply_3way: vectorized float4 + threadgroup st[64], grid=(D/256, 3, 1)
//     - loop_gate_apply_v2: vectorized float4 + threadgroup st[64] for single gate (mlp)
//     - rms_norm_3way: normalizes 3 vectors in 1 dispatch (grid=3)
// ============================================================================
kernel void loop_gate_prepare_3way(
    device const float* attn_in [[buffer(0)]], // [3, D] if is_global else [1, D]
    device const float* msgs    [[buffer(1)]], // [4, D]
    device float* both3         [[buffer(2)]], // [3, 2*D]
    constant uint& dim          [[buffer(3)]],
    constant float& eps         [[buffer(4)]],
    constant uint& is_global    [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]], // 0..5: g=tgid/2, which=tgid%2
    uint tid                    [[thread_index_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]]
) {
    uint g = tgid >> 1;
    uint which = tgid & 1;
    device const float* src = (which == 0)
        ? (attn_in + (is_global ? g * dim : 0))
        : (msgs + g * dim);
    device float* dst = both3 + (g * 2 + which) * dim;

    float sum_sq = 0.0f;
    for (uint i = tid; i < dim; i += tg_size) {
        float v = src[i];
        sum_sq += v * v;
    }
    threadgroup float shared[32];
    sum_sq = simd_sum(sum_sq);
    if ((tid & 31) == 0) shared[tid >> 5] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31) >> 5;
    float tot = (tid < n_sg) ? shared[tid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0) shared[0] = rsqrt(tot / float(dim) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = shared[0];
    for (uint i = tid; i < dim; i += tg_size) {
        dst[i] = src[i] * sc;
    }
}

kernel void loop_gate_down_3way(
    device const float* W0   [[buffer(0)]], // [64, 4608]
    device const float* W1   [[buffer(1)]], // [64, 4608]
    device const float* W2   [[buffer(2)]], // [64, 4608]
    device const float* both [[buffer(3)]], // [3, 4608]
    device float* st3        [[buffer(4)]], // [3, 64]
    constant uint& N         [[buffer(5)]], // 64
    constant uint& K         [[buffer(6)]], // 4608
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x * 4 + sg;
    uint g = tgid.y;
    if (row >= N) return;
    device const float* W = (g == 0) ? W0 : ((g == 1) ? W1 : W2);
    device const float* wrow = W + (ulong)row * K;
    device const float* x = both + (ulong)g * K;
    float acc = 0.0f;
    for (uint k = lane * 4; k < K; k += 128) {
        float4 wv = *(device const float4*)(wrow + k);
        float4 xv = *(device const float4*)(x + k);
        acc += dot(wv, xv);
    }
    acc = simd_sum(acc);
    if (lane == 0) st3[g * N + row] = acc;
}

kernel void loop_gate_apply_3way(
    device const float* attn_in [[buffer(0)]],
    device const float* msgs    [[buffer(1)]],
    device const float* st3     [[buffer(2)]],
    device const float* wf0     [[buffer(3)]],
    device const float* wf1     [[buffer(4)]],
    device const float* wf2     [[buffer(5)]],
    device const float* wg0     [[buffer(6)]],
    device const float* wg1     [[buffer(7)]],
    device const float* wg2     [[buffer(8)]],
    device float* out3          [[buffer(9)]],
    constant uint& dim          [[buffer(10)]],
    constant uint& is_global    [[buffer(11)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint2 tg_size_v             [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size_v.x;
    uint g = tgid.y;
    uint gid = tgid.x * tg_size + tid;
    threadgroup float4 st_s[16];
    if (tid < 16) {
        st_s[tid] = *(device const float4*)(st3 + g * 64 + tid * 4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gid >= dim) return;

    device const float* wf = ((g == 0) ? wf0 : ((g == 1) ? wf1 : wf2)) + gid * 64;
    device const float* wg = ((g == 0) ? wg0 : ((g == 1) ? wg1 : wg2)) + gid * 64;
    float f = 0.0f, ga = 0.0f;
    for (uint r = 0; r < 16; ++r) {
        float4 s = st_s[r];
        f  += dot(*(device const float4*)(wf + r * 4), s);
        ga += dot(*(device const float4*)(wg + r * 4), s);
    }
    float hv = attn_in[(is_global ? g * dim : 0) + gid];
    float mv = msgs[g * dim + gid];
    out3[g * dim + gid] = (1.0f - tanh(f)) * hv + tanh(ga) * mv;
}

kernel void loop_gate_apply_v2(
    device const float* h        [[buffer(0)]],
    device const float* msg      [[buffer(1)]],
    device const float* st       [[buffer(2)]],
    device const float* w_forget [[buffer(3)]],
    device const float* w_gain   [[buffer(4)]],
    device float* out            [[buffer(5)]],
    constant uint& dim           [[buffer(6)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]]
) {
    uint gid = tgid * tg_size + tid;
    threadgroup float4 st_s[16];
    if (tid < 16) {
        st_s[tid] = *(device const float4*)(st + tid * 4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gid >= dim) return;
    device const float* wf = w_forget + gid * 64;
    device const float* wg = w_gain + gid * 64;
    float f = 0.0f, ga = 0.0f;
    for (uint r = 0; r < 16; ++r) {
        float4 s = st_s[r];
        f  += dot(*(device const float4*)(wf + r * 4), s);
        ga += dot(*(device const float4*)(wg + r * 4), s);
    }
    out[gid] = (1.0f - tanh(f)) * h[gid] + tanh(ga) * msg[gid];
}

kernel void rms_norm_3way(
    device const float* x3 [[buffer(0)]], // [3, D]
    device const float* w0 [[buffer(1)]],
    device const float* w1 [[buffer(2)]],
    device const float* w2 [[buffer(3)]],
    device float* out3     [[buffer(4)]], // [3, D]
    constant uint& dim     [[buffer(5)]],
    constant float& eps    [[buffer(6)]],
    uint g                 [[threadgroup_position_in_grid]],
    uint tid               [[thread_index_in_threadgroup]],
    uint tg_size           [[threads_per_threadgroup]]
) {
    device const float* x = x3 + g * dim;
    device const float* w = (g == 0) ? w0 : ((g == 1) ? w1 : w2);
    device float* out = out3 + g * dim;
    float sum_sq = 0.0f;
    for (uint i = tid; i < dim; i += tg_size) {
        float v = x[i];
        sum_sq += v * v;
    }
    threadgroup float shared[32];
    sum_sq = simd_sum(sum_sq);
    if ((tid & 31) == 0) shared[tid >> 5] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31) >> 5;
    float tot = (tid < n_sg) ? shared[tid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0) shared[0] = rsqrt(tot / float(dim) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = shared[0];
    for (uint i = tid; i < dim; i += tg_size) {
        out[i] = x[i] * sc * w[i];
    }
}

// ============================================================================
// 9b. Fused Clip Q/K/R + VNorm + KV Append (4 dispatches -> 1 dispatch!)
//     64 threadgroups of 128 threads:
//       tgid  0..23: Q L2 clip (24 heads, dim=128)
//       tgid 24..47: R L2 clip (24 heads, dim=16)
//       tgid 48..55: K L2 clip + V plainNorm + KV F16 append (8 KV heads, dim=128)
//     Total = 56 threadgroups -> saturates all 40 M5 Max cores in ONE launch!
// ============================================================================
kernel void clip_qkr_vnorm_kv_fused(
    device float* Q              [[buffer(0)]],
    device const float* q_clip   [[buffer(1)]],
    device float* R              [[buffer(2)]],
    device const float* r_clip   [[buffer(3)]],
    device const float* K_in     [[buffer(4)]],
    device const float* V_in     [[buffer(5)]],
    device half* K_cache         [[buffer(6)]],
    device half* V_cache         [[buffer(7)]],
    constant uint& slot          [[buffer(8)]],
    constant float& tau          [[buffer(9)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    threadgroup float shared[4];
    uint lane = tid & 31;
    uint sg = tid >> 5;

    if (tgid < 24) {
        // Q clip: 128 threads, 1 elem/thread
        uint h = tgid;
        uint idx = h * 128 + tid;
        float v = Q[idx] * q_clip[idx];
        float s = simd_sum(v * v);
        if (lane == 0) shared[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = shared[0] + shared[1] + shared[2] + shared[3];
        float mult = min(22.627417f / (sqrt(tot) + 1e-6f), 1.0f) * tau;
        Q[idx] = v * mult;
    } else if (tgid < 48) {
        // R clip: only first 16 threads active
        if (tid < 32) {
            uint h = tgid - 24;
            float v = (tid < 16) ? (R[h * 16 + tid] * r_clip[h * 16 + tid]) : 0.0f;
            float tot = simd_sum(v * v);
            if (tid < 16) {
                float mult = min(8.0f / (sqrt(tot) + 1e-6f), 1.0f) * tau;
                R[h * 16 + tid] = v * mult;
            }
        }
    } else {
        // K clip + V plainNorm + KV F16 append: 8 KV heads, 128 threads
        uint h = tgid - 48;
        uint idx = h * 128 + tid;
        float kv = K_in[idx];
        float ks = simd_sum(kv * kv);
        if (lane == 0) shared[sg] = ks;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ktot = shared[0] + shared[1] + shared[2] + shared[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float kmult = min(22.627417f / (sqrt(ktot) + 1e-6f), 1.0f);

        float vv = V_in[idx];
        float vs = simd_sum(vv * vv);
        if (lane == 0) shared[sg] = vs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float vtot = shared[0] + shared[1] + shared[2] + shared[3];
        float vscale = rsqrt(vtot * (1.0f / 128.0f) + 1e-6f);

        ulong dst_off = ((ulong)slot * 8 + h) * 128 + tid;
        K_cache[dst_off] = half(kv * kmult);
        V_cache[dst_off] = half(vv * vscale);
    }
}

// ============================================================================
// 7b. Fused static K+V short conv (2 dispatches -> 1 dispatch)
//     grid = (2048, 1, 1), tg = (256, 1, 1)
// ============================================================================
kernel void short_conv_kv_static(
    device const float* k_in    [[buffer(0)]],
    device const float* v_in    [[buffer(1)]],
    device const float* wk      [[buffer(2)]],
    device const float* wv      [[buffer(3)]],
    device float* k_state       [[buffer(4)]],
    device float* v_state       [[buffer(5)]],
    device float* k_out         [[buffer(6)]],
    device float* v_out         [[buffer(7)]],
    uint gid                    [[thread_position_in_grid]]
) {
    bool is_k = (gid < 1024);
    uint c = is_k ? gid : (gid - 1024);
    device const float* x = is_k ? k_in : v_in;
    device const float* w = (is_k ? wk : wv) + c * 4;
    device float* st = is_k ? k_state : v_state;
    device float* out = is_k ? k_out : v_out;

    float s0 = st[0 * 1024 + c];
    float s1 = st[1 * 1024 + c];
    float s2 = st[2 * 1024 + c];
    float xv = x[c];
    float conv = s0 * w[0] + s1 * w[1] + s2 * w[2] + xv * w[3];
    out[c] = (conv + xv) * 0.4472135955f;
    st[0 * 1024 + c] = s1;
    st[1 * 1024 + c] = s2;
    st[2 * 1024 + c] = xv;
}

// ============================================================================
// 7c. Fused post-conv + residual add (o_conv + residual, or mlp_conv + h)
//     If is_boundary == 1: residual = conv_out (and copies normed -> block_dst)
//     If is_boundary == 0: residual = prev + conv_out
// ============================================================================
kernel void short_conv_post_residual(
    device const float* x         [[buffer(0)]],
    device const float* weight    [[buffer(1)]],
    device float* state           [[buffer(2)]],
    device const float* prev      [[buffer(3)]],
    device float* out             [[buffer(4)]],
    device const float* normed    [[buffer(5)]],
    device float* block_dst       [[buffer(6)]],
    constant uint& C              [[buffer(7)]],
    constant uint& is_boundary    [[buffer(8)]],
    uint gid                      [[thread_position_in_grid]]
) {
    if (gid >= C) return;
    float s0 = state[0 * C + gid];
    float s1 = state[1 * C + gid];
    float s2 = state[2 * C + gid];
    float xv = x[gid];
    device const float* w = weight + gid * 4;
    float conv_out = (s0 * w[0] + s1 * w[1] + s2 * w[2] + xv * w[3] + xv) * 0.4472135955f;
    state[0 * C + gid] = s1;
    state[1 * C + gid] = s2;
    state[2 * C + gid] = xv;

    if (is_boundary) {
        block_dst[gid] = normed[gid];
        out[gid] = conv_out;
    } else {
        out[gid] = prev[gid] + conv_out;
    }
}

// ============================================================================
// 4c. F16 Loop Controller Kernels (exp-05: halves 227 MB/tok -> 113.7 MB/tok!)
// ============================================================================
kernel void loop_gate_down_3way_f16(
    device const half* W0    [[buffer(0)]],
    device const half* W1    [[buffer(1)]],
    device const half* W2    [[buffer(2)]],
    device const float* both [[buffer(3)]],
    device float* st3        [[buffer(4)]],
    constant uint& N         [[buffer(5)]],
    constant uint& K         [[buffer(6)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x * 4 + sg;
    uint g = tgid.y;
    if (row >= N) return;
    device const half* W = (g == 0) ? W0 : ((g == 1) ? W1 : W2);
    device const half* wrow = W + (ulong)row * K;
    device const float* x = both + (ulong)g * K;
    float acc = 0.0f;
    for (uint k = lane * 4; k < K; k += 128) {
        float4 wv = float4(*(device const half4*)(wrow + k));
        float4 xv = *(device const float4*)(x + k);
        acc += dot(wv, xv);
    }
    acc = simd_sum(acc);
    if (lane == 0) st3[g * N + row] = acc;
}

kernel void f16_matvec(
    device const half* W  [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y       [[buffer(2)]],
    constant uint& N      [[buffer(3)]],
    constant uint& K      [[buffer(4)]],
    uint tgid             [[threadgroup_position_in_grid]],
    uint sg               [[simdgroup_index_in_threadgroup]],
    uint lane             [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sg;
    if (row >= N) return;
    device const half* wrow = W + (ulong)row * K;
    float acc = 0.0f;
    for (uint k = lane * 4; k < K; k += 128) {
        float4 wv = float4(*(device const half4*)(wrow + k));
        float4 xv = *(device const float4*)(x + k);
        acc += dot(wv, xv);
    }
    acc = simd_sum(acc);
    if (lane == 0) y[row] = acc;
}

kernel void loop_gate_apply_3way_f16(
    device const float* attn_in [[buffer(0)]],
    device const float* msgs    [[buffer(1)]],
    device const float* st3     [[buffer(2)]],
    device const half* wf0      [[buffer(3)]],
    device const half* wf1      [[buffer(4)]],
    device const half* wf2      [[buffer(5)]],
    device const half* wg0      [[buffer(6)]],
    device const half* wg1      [[buffer(7)]],
    device const half* wg2      [[buffer(8)]],
    device float* out3          [[buffer(9)]],
    constant uint& dim          [[buffer(10)]],
    constant uint& is_global    [[buffer(11)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint2 tg_size_v             [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size_v.x;
    uint g = tgid.y;
    uint gid = tgid.x * tg_size + tid;
    threadgroup float4 st_s[16];
    if (tid < 16) {
        st_s[tid] = *(device const float4*)(st3 + g * 64 + tid * 4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gid >= dim) return;

    device const half* wf = ((g == 0) ? wf0 : ((g == 1) ? wf1 : wf2)) + gid * 64;
    device const half* wg = ((g == 0) ? wg0 : ((g == 1) ? wg1 : wg2)) + gid * 64;
    float f = 0.0f, ga = 0.0f;
    for (uint r = 0; r < 16; ++r) {
        float4 s = st_s[r];
        f  += dot(float4(*(device const half4*)(wf + r * 4)), s);
        ga += dot(float4(*(device const half4*)(wg + r * 4)), s);
    }
    float hv = attn_in[(is_global ? g * dim : 0) + gid];
    float mv = msgs[g * dim + gid];
    out3[g * dim + gid] = (1.0f - tanh(f)) * hv + tanh(ga) * mv;
}

kernel void loop_gate_apply_v2_f16(
    device const float* h       [[buffer(0)]],
    device const float* msg     [[buffer(1)]],
    device const float* st      [[buffer(2)]],
    device const half* w_forget [[buffer(3)]],
    device const half* w_gain   [[buffer(4)]],
    device float* out           [[buffer(5)]],
    constant uint& dim          [[buffer(6)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]]
) {
    uint gid = tgid * tg_size + tid;
    threadgroup float4 st_s[16];
    if (tid < 16) {
        st_s[tid] = *(device const float4*)(st + tid * 4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gid >= dim) return;
    device const half* wf = w_forget + gid * 64;
    device const half* wg = w_gain + gid * 64;
    float f = 0.0f, ga = 0.0f;
    for (uint r = 0; r < 16; ++r) {
        float4 s = st_s[r];
        f  += dot(float4(*(device const half4*)(wf + r * 4)), s);
        ga += dot(float4(*(device const half4*)(wg + r * 4)), s);
    }
    out[gid] = (1.0f - tanh(f)) * h[gid] + tanh(ga) * msg[gid];
}

// ============================================================================
// 5. F32 Matvec (baseline: 1 simdgroup = 32 threads per output row)
//    W: [N, K] row-major, x: [K], y: [N]
//    Dispatch: grid = ((N + 3) / 4, 1, 1), tg = (128, 1, 1) (4 simdgroups/TG)
// ============================================================================
kernel void f32_matvec(
    device const float* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y       [[buffer(2)]],
    constant uint& N      [[buffer(3)]],
    constant uint& K      [[buffer(4)]],
    uint tgid             [[threadgroup_position_in_grid]],
    uint sg               [[simdgroup_index_in_threadgroup]],
    uint lane             [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sg;
    if (row >= N) return;
    device const float* wrow = W + (ulong)row * K;
    float acc = 0.0f;
    uint k4 = K & ~3u;
    for (uint k = lane * 4; k < k4; k += 128) {
        float4 wv = *(device const float4*)(wrow + k);
        float4 xv = *(device const float4*)(x + k);
        acc += dot(wv, xv);
    }
    for (uint k = k4 + lane; k < K; k += 32) {
        acc += wrow[k] * x[k];
    }
    acc = simd_sum(acc);
    if (lane == 0) y[row] = acc;
}

// ============================================================================
// 6. Q8_0 Matvec (baseline: 1 simdgroup = 32 threads per output row, 4 rows/TG)
//    W: [N, K/32] block_q8_0, x: [K] f32, y: [N] f32
//    Dispatch: grid = ((N + 3) / 4, 1, 1), tg = (128, 1, 1)
// ============================================================================
kernel void q8_0_matvec_baseline(
    device const block_q8_0* W [[buffer(0)]],
    device const float* x      [[buffer(1)]],
    device float* y            [[buffer(2)]],
    constant uint& N           [[buffer(3)]],
    constant uint& K           [[buffer(4)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sg;
    if (row >= N) return;
    uint nb = K >> 5;
    device const block_q8_0* wrow = W + (ulong)row * nb;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        device const block_q8_0* blk = wrow + b;
        float d = float(blk->d);
        device const float* xp = x + (b << 5);
        float bsum = 0.0f;
        for (uint q = 0; q < 32; q += 4) {
            float4 xv = *(device const float4*)(xp + q);
            float4 qv = float4(blk->qs[q], blk->qs[q+1], blk->qs[q+2], blk->qs[q+3]);
            bsum += dot(xv, qv);
        }
        acc += d * bsum;
    }
    acc = simd_sum(acc);
    if (lane == 0) y[row] = acc;
}

// ============================================================================
// 6b. Q8_0 Matvec V1 (M5 Max tailored):
//     4 threads per Q8_0 block (8 bytes/thread via 2-byte aligned short loads),
//     8 blocks per simdgroup iteration (100% lane utilization for D=2304 & Q=3072),
//     NR=4 output rows per simdgroup (reuses x in registers 4x, 4x MLP!).
//     NSG=2 simdgroups per threadgroup (64 threads -> 8 output rows per TG).
//     Dispatch: grid = ((N + 7) / 8, 1, 1), tg = (64, 1, 1)
// ============================================================================
inline float dot_q8_0_8(device const block_q8_0* blk, uint q_off, float4 x0, float4 x1) {
    device const short* sp = (device const short*)(blk->qs + q_off);
    short s0 = sp[0];
    short s1 = sp[1];
    short s2 = sp[2];
    short s3 = sp[3];
    float4 q0 = float4(float(char(s0 & 0xFF)), float(char(s0 >> 8)),
                       float(char(s1 & 0xFF)), float(char(s1 >> 8)));
    float4 q1 = float4(float(char(s2 & 0xFF)), float(char(s2 >> 8)),
                       float(char(s3 & 0xFF)), float(char(s3 >> 8)));
    return float(blk->d) * (dot(x0, q0) + dot(x1, q1));
}

kernel void q8_0_matvec_v1(
    device const block_q8_0* W [[buffer(0)]],
    device const float* x      [[buffer(1)]],
    device float* y            [[buffer(2)]],
    constant uint& N           [[buffer(3)]],
    constant uint& K           [[buffer(4)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 2 + sg) * 4;
    if (row0 >= N) return;

    uint nb = K >> 5;
    uint b_lane = lane >> 2;        // 0..7 (8 blocks in parallel per simdgroup)
    uint q_off  = (lane & 3) << 3;  // 0, 8, 16, 24

    uint r1 = min(row0 + 1, N - 1);
    uint r2 = min(row0 + 2, N - 1);
    uint r3 = min(row0 + 3, N - 1);

    device const block_q8_0* w0 = W + (ulong)row0 * nb;
    device const block_q8_0* w1 = W + (ulong)r1 * nb;
    device const block_q8_0* w2 = W + (ulong)r2 * nb;
    device const block_q8_0* w3 = W + (ulong)r3 * nb;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint b = b_lane; b < nb; b += 8) {
        device const float* xp = x + (b << 5) + q_off;
        float4 x0 = *(device const float4*)(xp);
        float4 x1 = *(device const float4*)(xp + 4);

        acc0 += dot_q8_0_8(w0 + b, q_off, x0, x1);
        acc1 += dot_q8_0_8(w1 + b, q_off, x0, x1);
        acc2 += dot_q8_0_8(w2 + b, q_off, x0, x1);
        acc3 += dot_q8_0_8(w3 + b, q_off, x0, x1);
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);

    if (lane == 0) {
        y[row0] = acc0;
        if (row0 + 1 < N) y[row0 + 1] = acc1;
        if (row0 + 2 < N) y[row0 + 2] = acc2;
        if (row0 + 3 < N) y[row0 + 3] = acc3;
    }
}

// ============================================================================
// 6c. Fused Q+Gate+R+Sink+K+V (6-way Q8_0 matvec in ONE single dispatch!)
//     Rows: Q(3072) + Gate(3072) + R(384) + Sink(24) + K(1024) + V(1024) = 8600
//     All 6 are multiples of 8! 1075 TGs x 64 threads -> saturates all 40 M5 Max cores!
//     Dispatch: grid = (1075, 1, 1), tg = (64, 1, 1)
// ============================================================================
kernel void q8_0_matvec_qkvgrs(
    device const block_q8_0* Wq    [[buffer(0)]],
    device const block_q8_0* Wgate [[buffer(1)]],
    device const block_q8_0* Wr    [[buffer(2)]],
    device const block_q8_0* Wsink [[buffer(3)]],
    device const block_q8_0* Wk    [[buffer(4)]],
    device const block_q8_0* Wv    [[buffer(5)]],
    device const float* xq         [[buffer(6)]],
    device const float* xk         [[buffer(7)]],
    device const float* xv         [[buffer(8)]],
    device float* yq               [[buffer(9)]],
    device float* ygate            [[buffer(10)]],
    device float* yr               [[buffer(11)]],
    device float* ysink            [[buffer(12)]],
    device float* yk               [[buffer(13)]],
    device float* yv               [[buffer(14)]],
    constant uint& K               [[buffer(15)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint grow = (tgid * 2 + sg) * 4;
    device const block_q8_0* W;
    device const float* x;
    device float* y;
    uint row0;
    if (grow < 3072) {
        W = Wq; x = xq; y = yq; row0 = grow;
    } else if (grow < 6144) {
        W = Wgate; x = xq; y = ygate; row0 = grow - 3072;
    } else if (grow < 6528) {
        W = Wr; x = xq; y = yr; row0 = grow - 6144;
    } else if (grow < 6552) {
        W = Wsink; x = xq; y = ysink; row0 = grow - 6528;
    } else if (grow < 7576) {
        W = Wk; x = xk; y = yk; row0 = grow - 6552;
    } else if (grow < 8600) {
        W = Wv; x = xv; y = yv; row0 = grow - 7576;
    } else {
        return;
    }

    uint nb = K >> 5;
    uint b_lane = lane >> 2;
    uint q_off  = (lane & 3) << 3;

    device const block_q8_0* w0 = W + (ulong)row0 * nb;
    device const block_q8_0* w1 = W + (ulong)(row0 + 1) * nb;
    device const block_q8_0* w2 = W + (ulong)(row0 + 2) * nb;
    device const block_q8_0* w3 = W + (ulong)(row0 + 3) * nb;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = b_lane; b < nb; b += 8) {
        device const float* xp = x + (b << 5) + q_off;
        float4 x0 = *(device const float4*)(xp);
        float4 x1 = *(device const float4*)(xp + 4);
        a0 += dot_q8_0_8(w0 + b, q_off, x0, x1);
        a1 += dot_q8_0_8(w1 + b, q_off, x0, x1);
        a2 += dot_q8_0_8(w2 + b, q_off, x0, x1);
        a3 += dot_q8_0_8(w3 + b, q_off, x0, x1);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0) {
        y[row0] = a0; y[row0 + 1] = a1; y[row0 + 2] = a2; y[row0 + 3] = a3;
    }
}

// ============================================================================
// 12b. Fused MoE Router Matvec + Sigmoid + Bias + Top-8
//      Single threadgroup of 128 threads (4 simdgroups, 1 thread per expert? No:
//      256 threads = 8 simdgroups -> each simdgroup computes 16 rows sequentially?
//      Even faster: 128 threads, each thread computes 1 expert dot product over D=2304
//      with float4 loads = 576 iterations, 100% parallel across 128 threads -> ~3 us!)
//      Dispatch: grid = (1, 1, 1), tg = (128, 1, 1)
// ============================================================================
kernel void moe_router_fused(
    device const float* W       [[buffer(0)]], // [128, 2304]
    device const float* x       [[buffer(1)]], // [2304]
    device const float* bias    [[buffer(2)]], // [128]
    device uint* top_idx        [[buffer(3)]], // [8]
    device float* top_weights   [[buffer(4)]], // [8]
    constant float& route_scale [[buffer(5)]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    device const float4* wrow = (device const float4*)(W + (ulong)tid * 2304);
    device const float4* xv = (device const float4*)x;
    float acc = 0.0f;
    for (uint i = 0; i < 2304 / 4; ++i) {
        acc += dot(wrow[i], xv[i]);
    }
    threadgroup float scores[128];
    threadgroup float biased[128];
    float s = 1.0f / (1.0f + exp(-acc));
    scores[tid] = s;
    biased[tid] = s + bias[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float wsum = 0.0f;
        for (uint k = 0; k < 8; ++k) {
            uint best_i = 0;
            float best_v = -1e30f;
            for (uint e = 0; e < 128; ++e) {
                if (biased[e] > best_v) {
                    best_v = biased[e];
                    best_i = e;
                }
            }
            top_idx[k] = best_i;
            float w = scores[best_i];
            top_weights[k] = w;
            wsum += w;
            biased[best_i] = -1e30f;
        }
        float inv = route_scale / (wsum + 1e-20f);
        for (uint k = 0; k < 8; ++k) {
            top_weights[k] *= inv;
        }
    }
}

// ============================================================================
// 13b. MoE Gate+Up+SiTU V1:
//      4 threads/block, 8 blocks/iter, NR=2 (gate+up = 4 weight rows per SG!),
//      NSG=2 -> 4 inter rows per TG.
//      Dispatch: grid = ((inter + 3) / 4, 8, 1), tg = (64, 1, 1)
// ============================================================================
kernel void moe_gate_up_situ_v1(
    device const block_q8_0* W_gu [[buffer(0)]],
    device const float* x         [[buffer(1)]],
    device const uint* top_idx    [[buffer(2)]],
    device float* act             [[buffer(3)]],
    constant uint& inter          [[buffer(4)]],
    constant uint& K              [[buffer(5)]],
    constant float& gate_cap      [[buffer(6)]],
    constant float& up_cap        [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid.x * 2 + sg) * 2;
    uint k_slot = tgid.y;
    if (row0 >= inter) return;
    uint row1 = min(row0 + 1, inter - 1);

    uint expert = top_idx[k_slot];
    uint nb = K >> 5;
    ulong exp_base = (ulong)expert * (2 * inter) * nb;

    device const block_q8_0* wg0 = W_gu + exp_base + (ulong)row0 * nb;
    device const block_q8_0* wu0 = W_gu + exp_base + (ulong)(row0 + inter) * nb;
    device const block_q8_0* wg1 = W_gu + exp_base + (ulong)row1 * nb;
    device const block_q8_0* wu1 = W_gu + exp_base + (ulong)(row1 + inter) * nb;

    uint b_lane = lane >> 2;
    uint q_off  = (lane & 3) << 3;

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (uint b = b_lane; b < nb; b += 8) {
        device const float* xp = x + (b << 5) + q_off;
        float4 x0 = *(device const float4*)(xp);
        float4 x1 = *(device const float4*)(xp + 4);

        ag0 += dot_q8_0_8(wg0 + b, q_off, x0, x1);
        au0 += dot_q8_0_8(wu0 + b, q_off, x0, x1);
        ag1 += dot_q8_0_8(wg1 + b, q_off, x0, x1);
        au1 += dot_q8_0_8(wu1 + b, q_off, x0, x1);
    }
    ag0 = simd_sum(ag0); au0 = simd_sum(au0);
    ag1 = simd_sum(ag1); au1 = simd_sum(au1);

    if (lane == 0) {
        float sg0 = 1.0f / (1.0f + exp(-ag0));
        act[k_slot * inter + row0] = (tanh(ag0 / gate_cap) * gate_cap * sg0) * (tanh(au0 / up_cap) * up_cap);
        if (row0 + 1 < inter) {
            float sg1 = 1.0f / (1.0f + exp(-ag1));
            act[k_slot * inter + row0 + 1] = (tanh(ag1 / gate_cap) * gate_cap * sg1) * (tanh(au1 / up_cap) * up_cap);
        }
    }
}

// ============================================================================
// 14b. MoE Down+Combine V1:
//      4 threads/block, 8 blocks/iter, NR=4 rows/SG, NSG=2 -> 8 rows/TG.
//      Dispatch: grid = ((D + 7) / 8, 1, 1), tg = (64, 1, 1)
// ============================================================================
kernel void moe_down_combine_v1(
    device const block_q8_0* W_down [[buffer(0)]],
    device const float* act         [[buffer(1)]],
    device const uint* top_idx      [[buffer(2)]],
    device const float* top_weights [[buffer(3)]],
    device float* out               [[buffer(4)]],
    constant uint& D                [[buffer(5)]],
    constant uint& inter            [[buffer(6)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 2 + sg) * 4;
    if (row0 >= D) return;
    uint r1 = min(row0 + 1, D - 1);
    uint r2 = min(row0 + 2, D - 1);
    uint r3 = min(row0 + 3, D - 1);

    uint nb = inter >> 5;
    uint b_lane = lane >> 2;
    uint q_off  = (lane & 3) << 3;

    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;

    for (uint k_slot = 0; k_slot < 8; ++k_slot) {
        uint expert = top_idx[k_slot];
        float w = top_weights[k_slot];
        ulong ebase = (ulong)expert * D * nb;
        device const block_q8_0* w0 = W_down + ebase + (ulong)row0 * nb;
        device const block_q8_0* w1 = W_down + ebase + (ulong)r1 * nb;
        device const block_q8_0* w2 = W_down + ebase + (ulong)r2 * nb;
        device const block_q8_0* w3 = W_down + ebase + (ulong)r3 * nb;
        device const float* ap = act + k_slot * inter;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint b = b_lane; b < nb; b += 8) {
            device const float* xp = ap + (b << 5) + q_off;
            float4 x0 = *(device const float4*)(xp);
            float4 x1 = *(device const float4*)(xp + 4);

            a0 += dot_q8_0_8(w0 + b, q_off, x0, x1);
            a1 += dot_q8_0_8(w1 + b, q_off, x0, x1);
            a2 += dot_q8_0_8(w2 + b, q_off, x0, x1);
            a3 += dot_q8_0_8(w3 + b, q_off, x0, x1);
        }
        t0 += w * simd_sum(a0);
        t1 += w * simd_sum(a1);
        t2 += w * simd_sum(a2);
        t3 += w * simd_sum(a3);
    }
    if (lane == 0) {
        out[row0] = t0;
        if (row0 + 1 < D) out[row0 + 1] = t1;
        if (row0 + 2 < D) out[row0 + 2] = t2;
        if (row0 + 3 < D) out[row0 + 3] = t3;
    }
}

// ============================================================================
// 7. Short Convolution (Static, K=4)
//    state: [3, C] (older -> newer: state[0]=t-3, state[1]=t-2, state[2]=t-1)
//    weight: [C, 4] (tap 0 = t-3, tap 1 = t-2, tap 2 = t-1, tap 3 = t)
//    out = (conv + x) / sqrt(5)
// ============================================================================
kernel void short_conv_static(
    device const float* x      [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* state        [[buffer(2)]],
    device float* out          [[buffer(3)]],
    constant uint& C           [[buffer(4)]],
    uint gid                   [[thread_position_in_grid]]
) {
    if (gid >= C) return;
    float s0 = state[0 * C + gid];
    float s1 = state[1 * C + gid];
    float s2 = state[2 * C + gid];
    float xv = x[gid];

    device const float* w = weight + gid * 4;
    float conv = s0 * w[0] + s1 * w[1] + s2 * w[2] + xv * w[3];
    out[gid] = (conv + xv) * 0.4472135955f; // 1 / sqrt(5)

    state[0 * C + gid] = s1;
    state[1 * C + gid] = s2;
    state[2 * C + gid] = xv;
}

// ============================================================================
// 8. Short Convolution (Dynamic, K=4, global layers)
//    static_w: [C, 4] (tap 0 = t-3 .. tap 3 = t)
//    dyn_proj: [n_kv_heads, 4] (per-head dynamic taps)
//    out = (conv + x) / sqrt(9) = (conv + x) / 3.0
// ============================================================================
kernel void short_conv_dynamic(
    device const float* x        [[buffer(0)]],
    device const float* static_w [[buffer(1)]],
    device const float* dyn_proj [[buffer(2)]],
    device float* state          [[buffer(3)]],
    device float* out            [[buffer(4)]],
    constant uint& C             [[buffer(5)]],
    constant uint& head_dim      [[buffer(6)]],
    uint gid                     [[thread_position_in_grid]]
) {
    if (gid >= C) return;
    uint h = gid / head_dim;
    float s0 = state[0 * C + gid];
    float s1 = state[1 * C + gid];
    float s2 = state[2 * C + gid];
    float xv = x[gid];

    device const float* sw = static_w + gid * 4;
    device const float* dw = dyn_proj + h * 4;
    // Static taps are oldest->newest [t-3, t-2, t-1, t]; dynamic taps are lag-fastest [t, t-1, t-2, t-3]!
    float conv = s0 * (sw[0] + dw[3])
               + s1 * (sw[1] + dw[2])
               + s2 * (sw[2] + dw[1])
               + xv * (sw[3] + dw[0]);
    out[gid] = (conv + xv) * (1.0f / 3.0f); // 1 / sqrt(2*4 + 1)

    state[0 * C + gid] = s1;
    state[1 * C + gid] = s2;
    state[2 * C + gid] = xv;
}

// ============================================================================
// 9. L2 Clip per head (for Q with scale, K without scale, R with scale) + tau
//    x: [n_heads, head_dim], scale: [n_heads, head_dim] (if has_scale)
//    Dispatch: grid = (n_heads, 1, 1), tg = (128, 1, 1) or (32, 1, 1)
// ============================================================================
kernel void l2_clip_heads(
    device float* x            [[buffer(0)]],
    device const float* scale  [[buffer(1)]],
    constant uint& head_dim    [[buffer(2)]],
    constant float& threshold  [[buffer(3)]],
    constant float& tau        [[buffer(4)]],
    constant uint& has_scale   [[buffer(5)]],
    uint h                     [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    device float* row = x + h * head_dim;
    device const float* sc = scale + h * head_dim;
    float sum_sq = 0.0f;
    for (uint i = tid; i < head_dim; i += tg_size) {
        float v = has_scale ? (row[i] * sc[i]) : row[i];
        row[i] = v;
        sum_sq += v * v;
    }
    threadgroup float shared[32];
    sum_sq = simd_sum(sum_sq);
    if ((tid & 31) == 0) shared[tid >> 5] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31) >> 5;
    float tot = (tid < n_sg) ? shared[tid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0) {
        float norm = sqrt(tot);
        float mult = min(threshold / (norm + 1e-6f), 1.0f) * tau;
        shared[0] = mult;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mult = shared[0];
    for (uint i = tid; i < head_dim; i += tg_size) {
        row[i] *= mult;
    }
}

// ============================================================================
// 10. Value plain RMSNorm per KV head + write K, V to F16 KV cache
//     KV layout: [max_len, n_kv_heads, head_dim] half
//     Dispatch: grid = (n_kv_heads, 1, 1), tg = (128, 1, 1)
// ============================================================================
kernel void vnorm_and_kv_append(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device half* k_cache     [[buffer(2)]],
    device half* v_cache     [[buffer(3)]],
    constant uint& slot      [[buffer(4)]],
    constant uint& n_kv      [[buffer(5)]],
    constant uint& head_dim  [[buffer(6)]],
    constant float& eps      [[buffer(7)]],
    uint h                   [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    uint tg_size             [[threads_per_threadgroup]]
) {
    device const float* kr = k_in + h * head_dim;
    device const float* vr = v_in + h * head_dim;
    float sum_sq = 0.0f;
    for (uint i = tid; i < head_dim; i += tg_size) {
        float v = vr[i];
        sum_sq += v * v;
    }
    threadgroup float shared[32];
    sum_sq = simd_sum(sum_sq);
    if ((tid & 31) == 0) shared[tid >> 5] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31) >> 5;
    float tot = (tid < n_sg) ? shared[tid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0) shared[0] = rsqrt(tot / float(head_dim) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float vscale = shared[0];

    ulong dst_off = ((ulong)slot * n_kv + h) * head_dim;
    for (uint i = tid; i < head_dim; i += tg_size) {
        k_cache[dst_off + i] = half(kr[i]);
        v_cache[dst_off + i] = half(vr[i] * vscale);
    }
}

// ============================================================================
// 11. Inkling-2 Attention Decode (GQA 24Q / 8KV, D=128, rel_bias, sink, gate)
//     1 threadgroup (128 threads = 4 simdgroups) per Q head -> 24 threadgroups.
//     Each thread holds 1 element of Q[h, tid] and accumulates out[h, tid]!
//     No huge score buffer needed: online softmax over KV positions!
// ============================================================================
kernel void inkling2_attn_decode(
    device const float* Q        [[buffer(0)]], // [24, 128]
    device const half* K_cache   [[buffer(1)]], // [cap, 8, 128]
    device const half* V_cache   [[buffer(2)]], // [cap, 8, 128]
    device const float* R        [[buffer(3)]], // [24, 16]
    device const float* rel_bias [[buffer(4)]], // [1024, 16]
    device const float* sinks    [[buffer(5)]], // [24]
    device const float* gate     [[buffer(6)]], // [24, 128]
    device float* out            [[buffer(7)]], // [24, 128]
    constant uint& pos           [[buffer(8)]], // current token position (0-based)
    constant uint& is_sliding    [[buffer(9)]],
    constant uint& window_size   [[buffer(10)]],
    constant uint& rel_extent    [[buffer(11)]],
    uint h                       [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    // 128 threads per TG, head_dim = 128 -> tid in [0, 128)
    uint kv_h = h / 3; // 24 Q heads / 8 KV heads = 3
    float q_val = Q[h * 128 + tid] * 0.08838834764831845f; // 1 / sqrt(128)

    threadgroup float r_shared[16];
    if (tid < 16) r_shared[tid] = R[h * 16 + tid];
    threadgroup float sg_buf[4];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint start_p = (is_sliding && pos >= window_size) ? (pos - window_size + 1) : 0;
    uint end_p = pos + 1;

    // Initialize online softmax with the attention sink (V = 0, logit = sinks[h])
    float max_score = sinks[h];
    float sum_exp = 1.0f;
    float acc_v = 0.0f;

    uint lane = tid & 31;
    uint sg = tid >> 5;

    for (uint p = start_p; p < end_p; ++p) {
        uint slot = is_sliding ? (p & 2047u) : p;
        ulong kv_off = ((ulong)slot * 8 + kv_h) * 128;

        float prod = q_val * float(K_cache[kv_off + tid]);
        float s_part = simd_sum(prod);
        if (lane == 0) sg_buf[sg] = s_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float score = sg_buf[0] + sg_buf[1] + sg_buf[2] + sg_buf[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint dist = pos - p;
        if (dist < rel_extent) {
            device const float* rb = rel_bias + dist * 16;
            float rdot = 0.0f;
            for (uint d = 0; d < 16; ++d) {
                rdot += r_shared[d] * rb[d];
            }
            score += rdot;
        }

        float new_max = max(max_score, score);
        float alpha = exp(max_score - new_max);
        float w = exp(score - new_max);
        acc_v = acc_v * alpha + w * float(V_cache[kv_off + tid]);
        sum_exp = sum_exp * alpha + w;
        max_score = new_max;
    }

    float g_val = gate[h * 128 + tid];
    float sig_g = 1.0f / (1.0f + exp(-g_val));
    out[h * 128 + tid] = (acc_v / sum_exp) * sig_g;
}

// ============================================================================
// 11b. Inkling-2 Attention Decode V2 (Barrier-free SIMDgroup attention!):
//      1 simdgroup (32 threads) per Q head, each lane holds float4 (4 dims = 128/32).
//      Vectorized half4 loads for K/V, simd_sum for Q*K and rel_bias (ZERO barriers!).
//      Dispatch: grid = (24, 1, 1), tg = (32, 1, 1)
// ============================================================================
kernel void inkling2_attn_decode_v2(
    device const float* Q        [[buffer(0)]], // [24, 128]
    device const half* K_cache   [[buffer(1)]], // [cap, 8, 128]
    device const half* V_cache   [[buffer(2)]], // [cap, 8, 128]
    device const float* R        [[buffer(3)]], // [24, 16]
    device const float* rel_bias [[buffer(4)]], // [1024, 16]
    device const float* sinks    [[buffer(5)]], // [24]
    device const float* gate     [[buffer(6)]], // [24, 128]
    device float* out            [[buffer(7)]], // [24, 128]
    constant uint& pos           [[buffer(8)]],
    constant uint& is_sliding    [[buffer(9)]],
    constant uint& window_size   [[buffer(10)]],
    constant uint& rel_extent    [[buffer(11)]],
    uint h                       [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint kv_h = h / 3;
    uint d4 = lane * 4;
    float4 q_val = (*(device const float4*)(Q + h * 128 + d4)) * 0.08838834764831845f;
    float r_val = (lane < 16) ? R[h * 16 + lane] : 0.0f;

    uint start_p = (is_sliding && pos >= window_size) ? (pos - window_size + 1) : 0;
    uint end_p = pos + 1;

    float max_score = sinks[h];
    float sum_exp = 1.0f;
    float4 acc_v = float4(0.0f);

    for (uint p = start_p; p < end_p; ++p) {
        uint slot = is_sliding ? (p & 2047u) : p;
        ulong kv_off = ((ulong)slot * 8 + kv_h) * 128 + d4;

        float4 k_val = float4(*(device const half4*)(K_cache + kv_off));
        float score = simd_sum(dot(q_val, k_val));

        uint dist = pos - p;
        if (dist < rel_extent) {
            float rb = (lane < 16) ? rel_bias[dist * 16 + lane] : 0.0f;
            score += simd_sum(r_val * rb);
        }

        float new_max = max(max_score, score);
        float alpha = exp(max_score - new_max);
        float w = exp(score - new_max);
        float4 v_val = float4(*(device const half4*)(V_cache + kv_off));
        acc_v = acc_v * alpha + w * v_val;
        sum_exp = sum_exp * alpha + w;
        max_score = new_max;
    }

    float4 g_val = *(device const float4*)(gate + h * 128 + d4);
    float4 sig_g = 1.0f / (1.0f + exp(-g_val));
    *(device float4*)(out + h * 128 + d4) = (acc_v / sum_exp) * sig_g;
}

// ============================================================================
// 11c. Split-K Flash Attention Decode V3 (exp-07: saturates all 40 M5 Max cores at long ctx!)
//      Stage 1: grid = (24 heads, N_SPLITS=16, 1), tg = (32, 1, 1) -> 384 TGs = 12,288 threads!
//      Each split computes partial (max_score, sum_exp, acc_v[128]) for its KV slice.
//      Stage 2: grid = (24 heads, 1, 1), tg = (32, 1, 1) -> merges 16 splits via LSE + sigmoid(gate)!
// ============================================================================
kernel void inkling2_attn_splitk_stage1(
    device const float* Q        [[buffer(0)]], // [24, 128]
    device const half* K_cache   [[buffer(1)]], // [cap, 8, 128]
    device const half* V_cache   [[buffer(2)]], // [cap, 8, 128]
    device const float* R        [[buffer(3)]], // [24, 16]
    device const float* rel_bias [[buffer(4)]], // [1024, 16]
    device const float* sinks    [[buffer(5)]], // [24]
    device float* partial_out    [[buffer(6)]], // [24, 16, 128]
    device float2* partial_ml    [[buffer(7)]], // [24, 16] -> (max_score, sum_exp)
    constant uint& pos           [[buffer(8)]],
    constant uint& is_sliding    [[buffer(9)]],
    constant uint& window_size   [[buffer(10)]],
    constant uint& rel_extent    [[buffer(11)]],
    constant uint& n_splits      [[buffer(12)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint sp = tgid.y;
    uint kv_h = h / 3;
    uint d4 = lane * 4;

    uint start_p = (is_sliding && pos >= window_size) ? (pos - window_size + 1) : 0;
    uint end_p = pos + 1;
    uint total_len = end_p - start_p;
    uint chunk = (total_len + n_splits - 1) / n_splits;
    uint p0 = start_p + sp * chunk;
    uint p1 = min(p0 + chunk, end_p);

    float max_score = (sp == 0) ? sinks[h] : -1e30f;
    float sum_exp = (sp == 0) ? 1.0f : 0.0f;
    float4 acc_v = float4(0.0f);

    if (p0 < p1) {
        float4 q_val = (*(device const float4*)(Q + h * 128 + d4)) * 0.08838834764831845f;
        float r_val = (lane < 16) ? R[h * 16 + lane] : 0.0f;

        for (uint p = p0; p < p1; ++p) {
            uint slot = is_sliding ? (p & 2047u) : p;
            ulong kv_off = ((ulong)slot * 8 + kv_h) * 128 + d4;

            float4 k_val = float4(*(device const half4*)(K_cache + kv_off));
            float score = simd_sum(dot(q_val, k_val));

            uint dist = pos - p;
            if (dist < rel_extent) {
                float rb = (lane < 16) ? rel_bias[dist * 16 + lane] : 0.0f;
                score += simd_sum(r_val * rb);
            }

            float new_max = max(max_score, score);
            float alpha = exp(max_score - new_max);
            float w = exp(score - new_max);
            float4 v_val = float4(*(device const half4*)(V_cache + kv_off));
            acc_v = acc_v * alpha + w * v_val;
            sum_exp = sum_exp * alpha + w;
            max_score = new_max;
        }
    }

    uint out_idx = h * n_splits + sp;
    *(device float4*)(partial_out + (ulong)out_idx * 128 + d4) = acc_v;
    if (lane == 0) {
        partial_ml[out_idx] = float2(max_score, sum_exp);
    }
}

kernel void inkling2_attn_splitk_stage2(
    device const float* partial_out [[buffer(0)]], // [24, 16, 128]
    device const float2* partial_ml [[buffer(1)]], // [24, 16]
    device const float* gate        [[buffer(2)]], // [24, 128]
    device float* out               [[buffer(3)]], // [24, 128]
    constant uint& n_splits         [[buffer(4)]],
    uint h                          [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint d4 = lane * 4;
    float g_max = -1e30f;
    for (uint sp = 0; sp < n_splits; ++sp) {
        float2 ml = partial_ml[h * n_splits + sp];
        if (ml.y > 0.0f) g_max = max(g_max, ml.x);
    }
    float g_sum = 0.0f;
    float4 acc_v = float4(0.0f);
    for (uint sp = 0; sp < n_splits; ++sp) {
        float2 ml = partial_ml[h * n_splits + sp];
        if (ml.y > 0.0f) {
            float scale = exp(ml.x - g_max);
            g_sum += ml.y * scale;
            acc_v += (*(device const float4*)(partial_out + (ulong)(h * n_splits + sp) * 128 + d4)) * scale;
        }
    }
    float4 g_val = *(device const float4*)(gate + h * 128 + d4);
    float4 sig_g = 1.0f / (1.0f + exp(-g_val));
    *(device float4*)(out + h * 128 + d4) = (acc_v / g_sum) * sig_g;
}

// ============================================================================
// 12. MoE Router: sigmoid(logits) + bias -> top-8 indices & scaled weights
//     Single threadgroup of 128 threads (1 thread per expert)
// ============================================================================
kernel void moe_route_top8(
    device const float* logits [[buffer(0)]], // [128]
    device const float* bias   [[buffer(1)]], // [128]
    device uint* top_idx       [[buffer(2)]], // [8]
    device float* top_weights  [[buffer(3)]], // [8]
    constant float& route_scale [[buffer(4)]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    threadgroup float scores[128];
    threadgroup float biased[128];

    float s = 1.0f / (1.0f + exp(-logits[tid]));
    scores[tid] = s;
    biased[tid] = s + bias[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float wsum = 0.0f;
        for (uint k = 0; k < 8; ++k) {
            uint best_i = 0;
            float best_v = -1e30f;
            for (uint e = 0; e < 128; ++e) {
                if (biased[e] > best_v) {
                    best_v = biased[e];
                    best_i = e;
                }
            }
            top_idx[k] = best_i;
            float w = scores[best_i];
            top_weights[k] = w;
            wsum += w;
            biased[best_i] = -1e30f;
        }
        float inv = route_scale / (wsum + 1e-20f);
        for (uint k = 0; k < 8; ++k) {
            top_weights[k] *= inv;
        }
    }
}

// ============================================================================
// 13. MoE Gate+Up (interleaved) + SiTU activation for top-8 experts (Q8_0)
//     W_gu: [128, 2*inter, K/32] block_q8_0 (rows 2*i = gate, 2*i+1 = up)
//     x: [K] f32
//     act: [8, inter] f32
//     Dispatch: grid = ((inter + 3) / 4, 8, 1), tg = (128, 1, 1)
// ============================================================================
kernel void moe_gate_up_situ_baseline(
    device const block_q8_0* W_gu [[buffer(0)]],
    device const float* x         [[buffer(1)]],
    device const uint* top_idx    [[buffer(2)]],
    device float* act             [[buffer(3)]],
    constant uint& inter          [[buffer(4)]],
    constant uint& K              [[buffer(5)]],
    constant float& gate_cap      [[buffer(6)]],
    constant float& up_cap        [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x * 4 + sg;
    uint k_slot = tgid.y;
    if (row >= inter) return;

    uint expert = top_idx[k_slot];
    uint nb = K >> 5;
    ulong exp_base = (ulong)expert * (2 * inter) * nb;
    device const block_q8_0* w_gate = W_gu + exp_base + (ulong)(row) * nb;
    device const block_q8_0* w_up   = W_gu + exp_base + (ulong)(row + inter) * nb;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        device const float* xp = x + (b << 5);
        device const block_q8_0* bg = w_gate + b;
        device const block_q8_0* bu = w_up + b;
        float dg = float(bg->d);
        float du = float(bu->d);
        float sg_sum = 0.0f;
        float su_sum = 0.0f;
        for (uint q = 0; q < 32; q += 4) {
            float4 xv = *(device const float4*)(xp + q);
            float4 qg = float4(bg->qs[q], bg->qs[q+1], bg->qs[q+2], bg->qs[q+3]);
            float4 qu = float4(bu->qs[q], bu->qs[q+1], bu->qs[q+2], bu->qs[q+3]);
            sg_sum += dot(xv, qg);
            su_sum += dot(xv, qu);
        }
        acc_g += dg * sg_sum;
        acc_u += du * su_sum;
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (lane == 0) {
        float sig_g = 1.0f / (1.0f + exp(-acc_g));
        float g_val = tanh(acc_g / gate_cap) * gate_cap * sig_g;
        float u_val = tanh(acc_u / up_cap) * up_cap;
        act[k_slot * inter + row] = g_val * u_val;
    }
}

// ============================================================================
// 14. MoE Down projection + weighted sum over top-8 experts (Q8_0)
//     W_down: [128, D, inter/32] block_q8_0
//     act: [8, inter] f32
//     out: [D] f32
//     Dispatch: grid = ((D + 3) / 4, 1, 1), tg = (128, 1, 1)
// ============================================================================
kernel void moe_down_combine_baseline(
    device const block_q8_0* W_down [[buffer(0)]],
    device const float* act         [[buffer(1)]],
    device const uint* top_idx      [[buffer(2)]],
    device const float* top_weights [[buffer(3)]],
    device float* out               [[buffer(4)]],
    constant uint& D                [[buffer(5)]],
    constant uint& inter            [[buffer(6)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sg;
    if (row >= D) return;
    uint nb = inter >> 5;
    float total = 0.0f;

    for (uint k_slot = 0; k_slot < 8; ++k_slot) {
        uint expert = top_idx[k_slot];
        float w = top_weights[k_slot];
        device const block_q8_0* wrow = W_down + ((ulong)expert * D + row) * nb;
        device const float* ap = act + k_slot * inter;

        float acc = 0.0f;
        for (uint b = lane; b < nb; b += 32) {
            device const block_q8_0* blk = wrow + b;
            float d = float(blk->d);
            device const float* xp = ap + (b << 5);
            float bsum = 0.0f;
            for (uint q = 0; q < 32; q += 4) {
                float4 xv = *(device const float4*)(xp + q);
                float4 qv = float4(blk->qs[q], blk->qs[q+1], blk->qs[q+2], blk->qs[q+3]);
                bsum += dot(xv, qv);
            }
            acc += d * bsum;
        }
        acc = simd_sum(acc);
        total += w * acc;
    }
    if (lane == 0) out[row] = total;
}

// ============================================================================
// 15. Elementwise helpers: vec_add, vec_copy
// ============================================================================
kernel void vec_add(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out     [[buffer(2)]],
    constant uint& n      [[buffer(3)]],
    uint gid              [[thread_position_in_grid]]
) {
    if (gid < n) out[gid] = a[gid] + b[gid];
}

kernel void vec_copy(
    device const float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant uint& n        [[buffer(2)]],
    uint gid                [[thread_position_in_grid]]
) {
    if (gid < n) dst[gid] = src[gid];
}

// ============================================================================
// 16. GPU Argmax with logit softcap over [0, vocab_unpadded)
//     Stage 1: 256 threadgroups reduce chunks -> partial_val[256], partial_idx[256]
//     Stage 2: 1 threadgroup reduces 256 -> argmax_out[0]
// ============================================================================
kernel void argmax_stage1(
    device const float* logits [[buffer(0)]],
    device float* partial_val  [[buffer(1)]],
    device uint* partial_idx   [[buffer(2)]],
    constant uint& n           [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]],
    uint num_tgs               [[threadgroups_per_grid]]
) {
    float best_v = -1e30f;
    uint best_i = 0;
    uint stride = num_tgs * tg_size;
    for (uint i = tgid * tg_size + tid; i < n; i += stride) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    threadgroup float sv[256];
    threadgroup uint si[256];
    sv[tid] = best_v;
    si[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        partial_val[tgid] = sv[0];
        partial_idx[tgid] = si[0];
    }
}

kernel void argmax_stage2(
    device const float* partial_val [[buffer(0)]],
    device const uint* partial_idx  [[buffer(1)]],
    device uint* out_idx            [[buffer(2)]],
    constant uint& count            [[buffer(3)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint tg_size                    [[threads_per_threadgroup]]
) {
    threadgroup float sv[256];
    threadgroup uint si[256];
    if (tid < count) {
        sv[tid] = partial_val[tid];
        si[tid] = partial_idx[tid];
    } else {
        sv[tid] = -1e30f;
        si[tid] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        out_idx[0] = si[0];
    }
}

kernel void argmax_stage2_remap(
    device const float* partial_val [[buffer(0)]],
    device const uint* partial_idx  [[buffer(1)]],
    device const uint* remap        [[buffer(2)]],
    device uint* out_idx            [[buffer(3)]],
    constant uint& count            [[buffer(4)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint tg_size                    [[threads_per_threadgroup]]
) {
    threadgroup float sv[256];
    threadgroup uint si[256];
    if (tid < count) {
        sv[tid] = partial_val[tid];
        si[tid] = partial_idx[tid];
    } else {
        sv[tid] = -1e30f;
        si[tid] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        out_idx[0] = remap[si[0]];
    }
}

// ============================================================================
// 17. Batched Prefill Kernels (exp-06: B <= 64 tokens in ONE command buffer!)
// ============================================================================
kernel void embed_q8_0_norm_batch(
    device const block_q8_0* embd [[buffer(0)]],
    device const float* norm_w    [[buffer(1)]],
    device const uint* token_ids  [[buffer(2)]],
    device float* out             [[buffer(3)]], // [B, D]
    constant uint& dim            [[buffer(4)]],
    constant float& eps           [[buffer(5)]],
    uint t                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint tg_size                  [[threads_per_threadgroup]]
) {
    uint token_id = token_ids[t];
    uint n_blocks = dim / 32;
    device const block_q8_0* row = embd + (ulong)token_id * n_blocks;
    device float* dst = out + (ulong)t * dim;

    float sum_sq = 0.0f;
    for (uint i = tid; i < dim; i += tg_size) {
        uint b = i >> 5;
        uint q = i & 31;
        float val = float(row[b].d) * float(row[b].qs[q]);
        dst[i] = val;
        sum_sq += val * val;
    }
    threadgroup float shared[32];
    sum_sq = simd_sum(sum_sq);
    if ((tid & 31) == 0) shared[tid >> 5] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31) >> 5;
    float total = (tid < n_sg) ? shared[tid] : 0.0f;
    total = simd_sum(total);
    if (tid == 0) shared[0] = rsqrt(total / float(dim) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = shared[0];
    for (uint i = tid; i < dim; i += tg_size) {
        dst[i] = dst[i] * scale * norm_w[i];
    }
}

kernel void rms_norm_batch(
    device const float* x      [[buffer(0)]], // [B, D]
    device const float* weight [[buffer(1)]],
    device float* out          [[buffer(2)]], // [B, D]
    constant uint& dim         [[buffer(3)]],
    constant float& eps        [[buffer(4)]],
    constant uint& has_weight  [[buffer(5)]],
    uint t                     [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    device const float* xr = x + (ulong)t * dim;
    device float* dst = out + (ulong)t * dim;
    float sum_sq = 0.0f;
    for (uint i = tid; i < dim; i += tg_size) {
        float v = xr[i];
        sum_sq += v * v;
    }
    threadgroup float shared[32];
    sum_sq = simd_sum(sum_sq);
    if ((tid & 31) == 0) shared[tid >> 5] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31) >> 5;
    float total = (tid < n_sg) ? shared[tid] : 0.0f;
    total = simd_sum(total);
    if (tid == 0) shared[0] = rsqrt(total / float(dim) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = shared[0];
    if (has_weight) {
        for (uint i = tid; i < dim; i += tg_size) dst[i] = xr[i] * scale * weight[i];
    } else {
        for (uint i = tid; i < dim; i += tg_size) dst[i] = xr[i] * scale;
    }
}

// stack: [n_stack, B, D], live: [B, D], query: [n_queries, D], out: [n_queries, B, D]
// grid = (n_queries, B, 1), tg = (256, 1, 1)
kernel void depth_attention_batch(
    device const float* stack  [[buffer(0)]],
    device const float* live   [[buffer(1)]],
    device const float* query  [[buffer(2)]],
    device float* out          [[buffer(3)]],
    constant uint& n_stack     [[buffer(4)]],
    constant uint& B           [[buffer(5)]],
    constant uint& dim         [[buffer(6)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint2 tg_size_v            [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size_v.x;
    uint q_idx = tgid.x;
    uint t = tgid.y;
    uint total_m = n_stack + 1;
    device const float* q = query + q_idx * dim;
    float inv_sqrt_d = rsqrt(float(dim));

    threadgroup float scores[16];
    threadgroup float shared[32];

    for (uint m = 0; m < total_m; ++m) {
        device const float* src = (m < n_stack)
            ? (stack + ((ulong)m * B + t) * dim)
            : (live + (ulong)t * dim);
        float dot_v = 0.0f;
        for (uint i = tid; i < dim; i += tg_size) dot_v += src[i] * q[i];
        dot_v = simd_sum(dot_v);
        if ((tid & 31) == 0) shared[tid >> 5] = dot_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_sg = (tg_size + 31) >> 5;
        float sum = (tid < n_sg) ? shared[tid] : 0.0f;
        sum = simd_sum(sum);
        if (tid == 0) scores[m] = sum * inv_sqrt_d;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float mx = scores[0];
        for (uint m = 1; m < total_m; ++m) mx = max(mx, scores[m]);
        float s = 0.0f;
        for (uint m = 0; m < total_m; ++m) { scores[m] = exp(scores[m] - mx); s += scores[m]; }
        float inv_s = 1.0f / s;
        for (uint m = 0; m < total_m; ++m) scores[m] *= inv_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dst = out + ((ulong)q_idx * B + t) * dim;
    for (uint i = tid; i < dim; i += tg_size) {
        float acc = 0.0f;
        for (uint m = 0; m < total_m; ++m) {
            device const float* src = (m < n_stack)
                ? (stack + ((ulong)m * B + t) * dim)
                : (live + (ulong)t * dim);
            acc += scores[m] * src[i];
        }
        dst[i] = acc;
    }
}

// Batched Q8_0 GEMM: Y[B, N] = X[B, K] @ W[N, K]^T
// Each simdgroup computes NR=4 output rows x BT=4 tokens (16 accumulators, 4x weight reuse!)
// NSG=2 -> 8 output rows x 4 tokens per TG.
// Dispatch: grid = ((N + 7) / 8, (B + 3) / 4, 1), tg = (64, 1, 1)
kernel void q8_0_matmul_batch(
    device const block_q8_0* W [[buffer(0)]],
    device const float* X      [[buffer(1)]], // [B, K]
    device float* Y            [[buffer(2)]], // [B, N]
    constant uint& B           [[buffer(3)]],
    constant uint& N           [[buffer(4)]],
    constant uint& K           [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid.x * 2 + sg) * 4;
    uint t0 = tgid.y * 4;
    if (row0 >= N || t0 >= B) return;

    uint nb = K >> 5;
    uint b_lane = lane >> 2;
    uint q_off  = (lane & 3) << 3;

    uint r1 = min(row0 + 1, N - 1);
    uint r2 = min(row0 + 2, N - 1);
    uint r3 = min(row0 + 3, N - 1);
    uint t1 = min(t0 + 1, B - 1);
    uint t2 = min(t0 + 2, B - 1);
    uint t3 = min(t0 + 3, B - 1);

    device const block_q8_0* w[4] = {
        W + (ulong)row0 * nb,
        W + (ulong)r1 * nb,
        W + (ulong)r2 * nb,
        W + (ulong)r3 * nb
    };
    device const float* xp0 = X + (ulong)t0 * K;
    device const float* xp1 = X + (ulong)t1 * K;
    device const float* xp2 = X + (ulong)t2 * K;
    device const float* xp3 = X + (ulong)t3 * K;

    float acc[4][4] = {
        {0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}
    };

    for (uint b = b_lane; b < nb; b += 8) {
        uint xoff = (b << 5) + q_off;
        float4 x00 = *(device const float4*)(xp0 + xoff), x01 = *(device const float4*)(xp0 + xoff + 4);
        float4 x10 = *(device const float4*)(xp1 + xoff), x11 = *(device const float4*)(xp1 + xoff + 4);
        float4 x20 = *(device const float4*)(xp2 + xoff), x21 = *(device const float4*)(xp2 + xoff + 4);
        float4 x30 = *(device const float4*)(xp3 + xoff), x31 = *(device const float4*)(xp3 + xoff + 4);

        for (uint ri = 0; ri < 4; ++ri) {
            device const block_q8_0* blk = w[ri] + b;
            float d = float(blk->d);
            device const short* sp = (device const short*)(blk->qs + q_off);
            short s0 = sp[0], s1 = sp[1], s2 = sp[2], s3 = sp[3];
            float4 q0 = float4(float(char(s0 & 0xFF)), float(char(s0 >> 8)),
                               float(char(s1 & 0xFF)), float(char(s1 >> 8)));
            float4 q1 = float4(float(char(s2 & 0xFF)), float(char(s2 >> 8)),
                               float(char(s3 & 0xFF)), float(char(s3 >> 8)));
            acc[ri][0] += d * (dot(x00, q0) + dot(x01, q1));
            acc[ri][1] += d * (dot(x10, q0) + dot(x11, q1));
            acc[ri][2] += d * (dot(x20, q0) + dot(x21, q1));
            acc[ri][3] += d * (dot(x30, q0) + dot(x31, q1));
        }
    }

    for (uint ri = 0; ri < 4; ++ri) {
        float v0 = simd_sum(acc[ri][0]);
        float v1 = simd_sum(acc[ri][1]);
        float v2 = simd_sum(acc[ri][2]);
        float v3 = simd_sum(acc[ri][3]);
        if (lane == 0 && (row0 + ri) < N) {
            uint r = row0 + ri;
            Y[(ulong)t0 * N + r] = v0;
            if (t0 + 1 < B) Y[(ulong)(t0 + 1) * N + r] = v1;
            if (t0 + 2 < B) Y[(ulong)(t0 + 2) * N + r] = v2;
            if (t0 + 3 < B) Y[(ulong)(t0 + 3) * N + r] = v3;
        }
    }
}

// Batched F32/F16 matmul: Y[B, N] = X[B, K] @ W[N, K]^T
// Dispatch: grid = ((N + 3) / 4, B, 1), tg = (128, 1, 1)
kernel void f32_matmul_batch(
    device const float* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint& B      [[buffer(3)]],
    constant uint& N      [[buffer(4)]],
    constant uint& K      [[buffer(5)]],
    uint2 tgid            [[threadgroup_position_in_grid]],
    uint sg               [[simdgroup_index_in_threadgroup]],
    uint lane             [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x * 4 + sg;
    uint t = tgid.y;
    if (row >= N || t >= B) return;
    device const float* wrow = W + (ulong)row * K;
    device const float* x = X + (ulong)t * K;
    float acc = 0.0f;
    for (uint k = lane * 4; k < K; k += 128) {
        acc += dot(*(device const float4*)(wrow + k), *(device const float4*)(x + k));
    }
    acc = simd_sum(acc);
    if (lane == 0) Y[(ulong)t * N + row] = acc;
}

kernel void f16_matmul_batch(
    device const half* W  [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint& B      [[buffer(3)]],
    constant uint& N      [[buffer(4)]],
    constant uint& K      [[buffer(5)]],
    uint2 tgid            [[threadgroup_position_in_grid]],
    uint sg               [[simdgroup_index_in_threadgroup]],
    uint lane             [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x * 4 + sg;
    uint t = tgid.y;
    if (row >= N || t >= B) return;
    device const half* wrow = W + (ulong)row * K;
    device const float* x = X + (ulong)t * K;
    float acc = 0.0f;
    for (uint k = lane * 4; k < K; k += 128) {
        acc += dot(float4(*(device const half4*)(wrow + k)), *(device const float4*)(x + k));
    }
    acc = simd_sum(acc);
    if (lane == 0) Y[(ulong)t * N + row] = acc;
}

// Batched causal short conv (static): 1 thread per channel, loops t=0..B!
kernel void short_conv_static_batch(
    device const float* x      [[buffer(0)]], // [B, C]
    device const float* weight [[buffer(1)]], // [C, 4]
    device float* state        [[buffer(2)]], // [3, C]
    device float* out          [[buffer(3)]], // [B, C]
    constant uint& B           [[buffer(4)]],
    constant uint& C           [[buffer(5)]],
    uint gid                   [[thread_position_in_grid]]
) {
    if (gid >= C) return;
    float s0 = state[0 * C + gid];
    float s1 = state[1 * C + gid];
    float s2 = state[2 * C + gid];
    device const float* w = weight + gid * 4;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (uint t = 0; t < B; ++t) {
        float xv = x[(ulong)t * C + gid];
        float conv = s0 * w0 + s1 * w1 + s2 * w2 + xv * w3;
        out[(ulong)t * C + gid] = (conv + xv) * 0.4472135955f;
        s0 = s1; s1 = s2; s2 = xv;
    }
    state[0 * C + gid] = s0;
    state[1 * C + gid] = s1;
    state[2 * C + gid] = s2;
}

kernel void short_conv_dynamic_batch(
    device const float* x        [[buffer(0)]], // [B, C]
    device const float* static_w [[buffer(1)]], // [C, 4]
    device const float* dyn_proj [[buffer(2)]], // [B, 32]
    device float* state          [[buffer(3)]], // [3, C]
    device float* out            [[buffer(4)]], // [B, C]
    constant uint& B             [[buffer(5)]],
    constant uint& C             [[buffer(6)]],
    constant uint& head_dim      [[buffer(7)]],
    uint gid                     [[thread_position_in_grid]]
) {
    if (gid >= C) return;
    uint h = gid / head_dim;
    float s0 = state[0 * C + gid];
    float s1 = state[1 * C + gid];
    float s2 = state[2 * C + gid];
    device const float* sw = static_w + gid * 4;
    float sw0 = sw[0], sw1 = sw[1], sw2 = sw[2], sw3 = sw[3];
    for (uint t = 0; t < B; ++t) {
        float xv = x[(ulong)t * C + gid];
        device const float* dw = dyn_proj + t * 32 + h * 4;
        float conv = s0 * (sw0 + dw[3]) + s1 * (sw1 + dw[2]) + s2 * (sw2 + dw[1]) + xv * (sw3 + dw[0]);
        out[(ulong)t * C + gid] = (conv + xv) * (1.0f / 3.0f);
        s0 = s1; s1 = s2; s2 = xv;
    }
    state[0 * C + gid] = s0;
    state[1 * C + gid] = s1;
    state[2 * C + gid] = s2;
}

// Parallel causal short conv (static): 2D parallel across (channel, token), read-only on state!
// Call short_conv_state_update right after to advance state[0..3] for the next chunk.
// Dispatch: grid = ((C + 255) / 256, B, 1), tg = (256, 1, 1)
kernel void short_conv_static_par(
    device const float* x      [[buffer(0)]], // [B, C]
    device const float* weight [[buffer(1)]], // [C, 4]
    device const float* state  [[buffer(2)]], // [3, C] (read-only)
    device float* out          [[buffer(3)]], // [B, C]
    constant uint& B           [[buffer(4)]],
    constant uint& C           [[buffer(5)]],
    uint2 gid                  [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= C || t >= B) return;
    float s0 = (t >= 3u) ? x[(ulong)(t - 3u) * C + c] : state[t * C + c];
    float s1 = (t >= 2u) ? x[(ulong)(t - 2u) * C + c] : state[(t + 1u) * C + c];
    float s2 = (t >= 1u) ? x[(ulong)(t - 1u) * C + c] : state[2u * C + c];
    float xv = x[(ulong)t * C + c];
    device const float* w = weight + c * 4u;
    float conv = s0 * w[0] + s1 * w[1] + s2 * w[2] + xv * w[3];
    out[(ulong)t * C + c] = (conv + xv) * 0.4472135955f;
}

// Parallel causal short conv (dynamic): 2D parallel across (channel, token), read-only on state!
// Dispatch: grid = ((C + 255) / 256, B, 1), tg = (256, 1, 1)
kernel void short_conv_dynamic_par(
    device const float* x        [[buffer(0)]], // [B, C]
    device const float* static_w [[buffer(1)]], // [C, 4]
    device const float* dyn_proj [[buffer(2)]], // [B, 32]
    device const float* state    [[buffer(3)]], // [3, C] (read-only)
    device float* out            [[buffer(4)]], // [B, C]
    constant uint& B             [[buffer(5)]],
    constant uint& C             [[buffer(6)]],
    constant uint& head_dim      [[buffer(7)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= C || t >= B) return;
    uint h = c / head_dim;
    float s0 = (t >= 3u) ? x[(ulong)(t - 3u) * C + c] : state[t * C + c];
    float s1 = (t >= 2u) ? x[(ulong)(t - 2u) * C + c] : state[(t + 1u) * C + c];
    float s2 = (t >= 1u) ? x[(ulong)(t - 1u) * C + c] : state[2u * C + c];
    float xv = x[(ulong)t * C + c];
    device const float* sw = static_w + c * 4u;
    device const float* dw = dyn_proj + (ulong)t * 32u + h * 4u;
    float conv = s0 * (sw[0] + dw[3]) + s1 * (sw[1] + dw[2]) + s2 * (sw[2] + dw[1]) + xv * (sw[3] + dw[0]);
    out[(ulong)t * C + c] = (conv + xv) * (1.0f / 3.0f);
}

// Advance 3-slot causal short conv state after short_conv_*_par.
// Dispatch: threads = (C, 1, 1), tg = (256, 1, 1)
kernel void short_conv_state_update(
    device const float* x [[buffer(0)]], // [B, C]
    device float* state   [[buffer(1)]], // [3, C]
    constant uint& B      [[buffer(2)]],
    constant uint& C      [[buffer(3)]],
    uint gid              [[thread_position_in_grid]]
) {
    if (gid >= C || B == 0u) return;
    if (B >= 3u) {
        state[0u * C + gid] = x[(ulong)(B - 3u) * C + gid];
        state[1u * C + gid] = x[(ulong)(B - 2u) * C + gid];
        state[2u * C + gid] = x[(ulong)(B - 1u) * C + gid];
    } else if (B == 2u) {
        state[0u * C + gid] = state[2u * C + gid];
        state[1u * C + gid] = x[0u * C + gid];
        state[2u * C + gid] = x[1u * C + gid];
    } else {
        state[0u * C + gid] = state[1u * C + gid];
        state[1u * C + gid] = state[2u * C + gid];
        state[2u * C + gid] = x[0u * C + gid];
    }
}

// Batched clip Q/K/R + VNorm + KV Append: grid = (56, B, 1), tg = (128, 1, 1)
kernel void clip_qkr_vnorm_kv_batch(
    device float* Q              [[buffer(0)]], // [B, 3072]
    device const float* q_clip   [[buffer(1)]],
    device float* R              [[buffer(2)]], // [B, 384]
    device const float* r_clip   [[buffer(3)]],
    device const float* K_in     [[buffer(4)]], // [B, 1024]
    device const float* V_in     [[buffer(5)]], // [B, 1024]
    device half* K_cache         [[buffer(6)]],
    device half* V_cache         [[buffer(7)]],
    constant uint& base_pos      [[buffer(8)]],
    constant uint& is_sliding    [[buffer(9)]],
    constant uint& window_size   [[buffer(10)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint g = tgid.x;
    uint t = tgid.y;
    uint pos = base_pos + t;
    float tau = (!is_sliding) ? (1.0f + 0.1f * log(max(float(pos + 1) / 8192.0f, 1.0f))) : 1.0f;
    uint slot = is_sliding ? (pos & 2047u) : pos;

    threadgroup float shared[4];
    uint lane = tid & 31;
    uint sg = tid >> 5;

    if (g < 24) {
        uint h = g;
        ulong idx = (ulong)t * 3072 + h * 128 + tid;
        float v = Q[idx] * q_clip[h * 128 + tid];
        float s = simd_sum(v * v);
        if (lane == 0) shared[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = shared[0] + shared[1] + shared[2] + shared[3];
        Q[idx] = v * min(22.627417f / (sqrt(tot) + 1e-6f), 1.0f) * tau;
    } else if (g < 48) {
        if (tid < 32) {
            uint h = g - 24;
            ulong idx = (ulong)t * 384 + h * 16 + tid;
            float v = (tid < 16) ? (R[idx] * r_clip[h * 16 + tid]) : 0.0f;
            float tot = simd_sum(v * v);
            if (tid < 16) {
                R[idx] = v * min(8.0f / (sqrt(tot) + 1e-6f), 1.0f) * tau;
            }
        }
    } else {
        uint h = g - 48;
        ulong idx = (ulong)t * 1024 + h * 128 + tid;
        float kv = K_in[idx];
        float ks = simd_sum(kv * kv);
        if (lane == 0) shared[sg] = ks;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ktot = shared[0] + shared[1] + shared[2] + shared[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float kmult = min(22.627417f / (sqrt(ktot) + 1e-6f), 1.0f);

        float vv = V_in[idx];
        float vs = simd_sum(vv * vv);
        if (lane == 0) shared[sg] = vs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float vtot = shared[0] + shared[1] + shared[2] + shared[3];
        float vscale = rsqrt(vtot * (1.0f / 128.0f) + 1e-6f);

        ulong dst_off = ((ulong)slot * 8 + h) * 128 + tid;
        K_cache[dst_off] = half(kv * kmult);
        V_cache[dst_off] = half(vv * vscale);
    }
}

// Batched causal attention: grid = (24, B, 1), tg = (32, 1, 1)
kernel void inkling2_attn_prefill_batch(
    device const float* Q        [[buffer(0)]], // [B, 24, 128]
    device const half* K_cache   [[buffer(1)]],
    device const half* V_cache   [[buffer(2)]],
    device const float* R        [[buffer(3)]], // [B, 24, 16]
    device const float* rel_bias [[buffer(4)]], // [1024, 16]
    device const float* sinks    [[buffer(5)]], // [B, 24]
    device const float* gate     [[buffer(6)]], // [B, 24, 128]
    device float* out            [[buffer(7)]], // [B, 24, 128]
    constant uint& base_pos      [[buffer(8)]],
    constant uint& is_sliding    [[buffer(9)]],
    constant uint& window_size   [[buffer(10)]],
    constant uint& rel_extent    [[buffer(11)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    uint pos = base_pos + t;
    uint kv_h = h / 3;
    uint d4 = lane * 4;
    ulong q_off = (ulong)t * 3072 + h * 128 + d4;
    float4 q_val = (*(device const float4*)(Q + q_off)) * 0.08838834764831845f;
    float r_val = (lane < 16) ? R[(ulong)t * 384 + h * 16 + lane] : 0.0f;

    uint start_p = (is_sliding && pos >= window_size) ? (pos - window_size + 1) : 0;
    uint end_p = pos + 1;

    float max_score = sinks[t * 24 + h];
    float sum_exp = 1.0f;
    float4 acc_v = float4(0.0f);

    for (uint p = start_p; p < end_p; ++p) {
        uint slot = is_sliding ? (p & 2047u) : p;
        ulong kv_off = ((ulong)slot * 8 + kv_h) * 128 + d4;

        float4 k_val = float4(*(device const half4*)(K_cache + kv_off));
        float score = simd_sum(dot(q_val, k_val));

        uint dist = pos - p;
        if (dist < rel_extent) {
            float rb = (lane < 16) ? rel_bias[dist * 16 + lane] : 0.0f;
            score += simd_sum(r_val * rb);
        }

        float new_max = max(max_score, score);
        float alpha = exp(max_score - new_max);
        float w = exp(score - new_max);
        float4 v_val = float4(*(device const half4*)(V_cache + kv_off));
        acc_v = acc_v * alpha + w * v_val;
        sum_exp = sum_exp * alpha + w;
        max_score = new_max;
    }

    float4 g_val = *(device const float4*)(gate + q_off);
    float4 sig_g = 1.0f / (1.0f + exp(-g_val));
    *(device float4*)(out + q_off) = (acc_v / sum_exp) * sig_g;
}

// FlashAttention-2 SIMDgroup-MMA Prefill Attention: Br=16, Bc=32, D=128, 4 SGs (128 threads), 23 KB TG mem!
// Dispatch: grid = (24, (B + 15) / 16, 1), tg = (128, 1, 1)
kernel void inkling2_attn_prefill_mma(
    device const float* Q        [[buffer(0)]], // [B, 24, 128]
    device const half* K_cache   [[buffer(1)]],
    device const half* V_cache   [[buffer(2)]],
    device const float* R        [[buffer(3)]], // [B, 24, 16]
    device const float* rel_bias [[buffer(4)]], // [1024, 16]
    device const float* sinks    [[buffer(5)]], // [B, 24]
    device const float* gate     [[buffer(6)]], // [B, 24, 128]
    device float* out            [[buffer(7)]], // [B, 24, 128]
    constant uint& base_pos      [[buffer(8)]],
    constant uint& is_sliding    [[buffer(9)]],
    constant uint& window_size   [[buffer(10)]],
    constant uint& rel_extent    [[buffer(11)]],
    constant uint& B             [[buffer(12)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint kv_h = h / 3;
    uint b0 = tgid.y * 16;
    if (b0 >= B) return;
    uint n_q = min(16u, B - b0);

    threadgroup half Q_s[16 * 128];
    threadgroup half KV_s[32 * 128];
    threadgroup float S_s[16 * 32];
    threadgroup half P_s[16 * 32];
    threadgroup float O_s[16 * 128];
    threadgroup float L_s[16];

    uint qr = tid >> 3;           // 0..15
    uint qc = (tid & 7) << 4;     // 0, 16, ..., 112
    if (qr < n_q) {
        ulong q_base = (ulong)(b0 + qr) * 3072 + h * 128 + qc;
        for (uint i = 0; i < 16; i += 4) {
            float4 v = (*(device const float4*)(Q + q_base + i)) * 0.08838834764831845f;
            *(threadgroup half4*)(Q_s + qr * 128 + qc + i) = half4(v);
            *(threadgroup float4*)(O_s + qr * 128 + qc + i) = float4(0.0f);
        }
    } else {
        for (uint i = 0; i < 16; i += 4) {
            *(threadgroup half4*)(Q_s + qr * 128 + qc + i) = half4(0.0h);
            *(threadgroup float4*)(O_s + qr * 128 + qc + i) = float4(0.0f);
        }
    }

    float m_row[4];
    float l_row[4];
    for (uint rr = 0; rr < 4; ++rr) {
        uint t = b0 + sg * 4 + rr;
        m_row[rr] = (t < B) ? sinks[t * 24 + h] : -1e30f;
        l_row[rr] = 1.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint p_min = (is_sliding && (base_pos + b0) >= window_size) ? (base_pos + b0 - window_size + 1) : 0;
    uint p_max = base_pos + b0 + n_q;

    uint kr = tid >> 2;           // 0..31
    uint kc = (tid & 3) << 5;     // 0, 32, 64, 96
    uint sg_m = sg >> 1;          // 0..1
    uint sg_n = sg & 1;           // 0..1
    uint d0 = sg * 32;

    for (uint p0 = p_min; p0 < p_max; p0 += 32) {
        uint p_load = p0 + kr;
        if (p_load < p_max) {
            uint slot = is_sliding ? (p_load & 2047u) : p_load;
            ulong k_off = ((ulong)slot * 8 + kv_h) * 128 + kc;
            for (uint i = 0; i < 32; i += 4) {
                *(threadgroup half4*)(KV_s + kr * 128 + kc + i) = *(device const half4*)(K_cache + k_off + i);
            }
        } else {
            for (uint i = 0; i < 32; i += 4) {
                *(threadgroup half4*)(KV_s + kr * 128 + kc + i) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kk = 0; kk < 128; kk += 8) {
            simdgroup_half8x8 mq, mk0, mk1;
            simdgroup_load(mq, Q_s + (sg_m * 8) * 128 + kk, 128, ulong2(0, 0), false);
            simdgroup_load(mk0, KV_s + (sg_n * 16) * 128 + kk, 128, ulong2(0, 0), true);
            simdgroup_load(mk1, KV_s + (sg_n * 16 + 8) * 128 + kk, 128, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, mq, mk0, s0);
            simdgroup_multiply_accumulate(s1, mq, mk1, s1);
        }
        simdgroup_store(s0, S_s + (sg_m * 8) * 32 + (sg_n * 16), 32);
        simdgroup_store(s1, S_s + (sg_m * 8) * 32 + (sg_n * 16 + 8), 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = 0; rr < 4; ++rr) {
            uint r = sg * 4 + rr;
            uint t = b0 + r;
            if (t < B) {
                uint pos = base_pos + t;
                uint start_p = (is_sliding && pos >= window_size) ? (pos - window_size + 1) : 0;
                uint p = p0 + lane;
                bool valid = (p >= start_p) && (p <= pos);
                float score = -1e30f;
                if (valid) {
                    score = S_s[r * 32 + lane];
                    uint dist = pos - p;
                    if (dist < rel_extent) {
                        device const float4* rp = (device const float4*)(R + (ulong)t * 384 + h * 16);
                        device const float4* rbp = (device const float4*)(rel_bias + dist * 16);
                        score += dot(rp[0], rbp[0]) + dot(rp[1], rbp[1]) + dot(rp[2], rbp[2]) + dot(rp[3], rbp[3]);
                    }
                }
                float row_max = simd_max(score);
                float new_max = max(m_row[rr], row_max);
                float alpha = exp(m_row[rr] - new_max);
                float w = valid ? exp(score - new_max) : 0.0f;
                float w_sum = simd_sum(w);
                l_row[rr] = l_row[rr] * alpha + w_sum;
                m_row[rr] = new_max;
                P_s[r * 32 + lane] = half(w);
                *(threadgroup float4*)(O_s + r * 128 + lane * 4) *= alpha;
            } else {
                P_s[r * 32 + lane] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (p_load < p_max) {
            uint slot = is_sliding ? (p_load & 2047u) : p_load;
            ulong v_off = ((ulong)slot * 8 + kv_h) * 128 + kc;
            for (uint i = 0; i < 32; i += 4) {
                *(threadgroup half4*)(KV_s + kr * 128 + kc + i) = *(device const half4*)(V_cache + v_off + i);
            }
        } else {
            for (uint i = 0; i < 32; i += 4) {
                *(threadgroup half4*)(KV_s + kr * 128 + kc + i) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rm = 0; rm < 16; rm += 8) {
            simdgroup_float8x8 o0, o1, o2, o3;
            simdgroup_load(o0, O_s + rm * 128 + d0, 128, ulong2(0, 0), false);
            simdgroup_load(o1, O_s + rm * 128 + d0 + 8, 128, ulong2(0, 0), false);
            simdgroup_load(o2, O_s + rm * 128 + d0 + 16, 128, ulong2(0, 0), false);
            simdgroup_load(o3, O_s + rm * 128 + d0 + 24, 128, ulong2(0, 0), false);
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 mp, mv0, mv1, mv2, mv3;
                simdgroup_load(mp, P_s + rm * 32 + kk, 32, ulong2(0, 0), false);
                simdgroup_load(mv0, KV_s + kk * 128 + d0, 128, ulong2(0, 0), false);
                simdgroup_load(mv1, KV_s + kk * 128 + d0 + 8, 128, ulong2(0, 0), false);
                simdgroup_load(mv2, KV_s + kk * 128 + d0 + 16, 128, ulong2(0, 0), false);
                simdgroup_load(mv3, KV_s + kk * 128 + d0 + 24, 128, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(o0, mp, mv0, o0);
                simdgroup_multiply_accumulate(o1, mp, mv1, o1);
                simdgroup_multiply_accumulate(o2, mp, mv2, o2);
                simdgroup_multiply_accumulate(o3, mp, mv3, o3);
            }
            simdgroup_store(o0, O_s + rm * 128 + d0, 128);
            simdgroup_store(o1, O_s + rm * 128 + d0 + 8, 128);
            simdgroup_store(o2, O_s + rm * 128 + d0 + 16, 128);
            simdgroup_store(o3, O_s + rm * 128 + d0 + 24, 128);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0) {
        for (uint rr = 0; rr < 4; ++rr) L_s[sg * 4 + rr] = l_row[rr];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (qr < n_q) {
        float inv_l = 1.0f / L_s[qr];
        ulong out_base = (ulong)(b0 + qr) * 3072 + h * 128 + qc;
        for (uint i = 0; i < 16; i += 4) {
            float4 ov = (*(threadgroup const float4*)(O_s + qr * 128 + qc + i)) * inv_l;
            float4 gv = *(device const float4*)(gate + out_base + i);
            float4 sig_g = 1.0f / (1.0f + exp(-gv));
            *(device float4*)(out + out_base + i) = ov * sig_g;
        }
    }
}

// GQA + KV-Tiled FlashAttention Prefill:
// Each TG (4 simdgroups = 128 threads) handles 1 KV head (all 3 GQA Q heads) x 4 query tokens,
// cooperatively staging BK = 16 K/V positions in 8 KB threadgroup SRAM -> 12x fewer KV DRAM reads
// and 3x fewer rel_bias reads! Exact FP32 online softmax.
// Dispatch: grid = (8, (B + 3) / 4, 1), tg = (128, 1, 1)
kernel void inkling2_attn_prefill_gqa(
    device const float* Q        [[buffer(0)]], // [B, 24, 128]
    device const half* K_cache   [[buffer(1)]],
    device const half* V_cache   [[buffer(2)]],
    device const float* R        [[buffer(3)]], // [B, 24, 16]
    device const float* rel_bias [[buffer(4)]], // [1024, 16]
    device const float* sinks    [[buffer(5)]], // [B, 24]
    device const float* gate     [[buffer(6)]], // [B, 24, 128]
    device float* out            [[buffer(7)]], // [B, 24, 128]
    constant uint& B             [[buffer(8)]],
    constant uint& base_pos      [[buffer(9)]],
    constant uint& is_sliding    [[buffer(10)]],
    constant uint& window_size   [[buffer(11)]],
    constant uint& rel_extent    [[buffer(12)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint kv_h = tgid.x;
    uint t0 = tgid.y * 4u;
    if (t0 >= B) return;

    uint t = t0 + sg;
    bool valid_t = t < B;
    uint pos = base_pos + t;
    uint h0 = kv_h * 3u;
    uint d4 = lane * 4u;

    float4 q0 = float4(0.0f), q1 = float4(0.0f), q2 = float4(0.0f);
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f;
    float l0 = 1.0f, l1 = 1.0f, l2 = 1.0f;
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f);

    if (valid_t) {
        ulong q_base = (ulong)t * 3072u + h0 * 128u + d4;
        const float sc = 0.08838834764831845f;
        q0 = (*(device const float4*)(Q + q_base)) * sc;
        q1 = (*(device const float4*)(Q + q_base + 128u)) * sc;
        q2 = (*(device const float4*)(Q + q_base + 256u)) * sc;
        if (lane < 16u) {
            ulong r_base = (ulong)t * 384u + h0 * 16u + lane;
            r0 = R[r_base];
            r1 = R[r_base + 16u];
            r2 = R[r_base + 32u];
        }
        m0 = sinks[t * 24u + h0];
        m1 = sinks[t * 24u + h0 + 1u];
        m2 = sinks[t * 24u + h0 + 2u];
    }

    uint my_start = (is_sliding && pos >= window_size) ? (pos - window_size + 1u) : 0u;
    uint my_end = pos + 1u;

    // Tile range covering all valid tokens in [t0 .. min(t0+3, B-1)]
    uint t_last = min(t0 + 3u, B - 1u);
    uint pos0 = base_pos + t0;
    uint pos_last = base_pos + t_last;
    uint tile_start = (is_sliding && pos0 >= window_size) ? (pos0 - window_size + 1u) : 0u;
    uint tile_end = pos_last + 1u;

    threadgroup half sk[16 * 128]; // 4 KB
    threadgroup half sv[16 * 128]; // 4 KB

    // Cooperative staging: 128 threads load 16 KV rows x 128 halfs = 2048 halfs (16 halfs = 4 half4/thread)
    // tid -> row_in_tile = tid >> 3 (0..15), col_off = (tid & 7) << 4 (0, 16, ..., 112)
    uint ld_row = tid >> 3;
    uint ld_col = (tid & 7u) << 4;

    for (uint p0 = tile_start; p0 < tile_end; p0 += 16u) {
        uint p_ld = p0 + ld_row;
        threadgroup half* dst_k = sk + ld_row * 128u + ld_col;
        threadgroup half* dst_v = sv + ld_row * 128u + ld_col;
        if (p_ld < tile_end) {
            uint slot = is_sliding ? (p_ld & 2047u) : p_ld;
            ulong kv_off = ((ulong)slot * 8u + kv_h) * 128u + ld_col;
            *(threadgroup half4*)(dst_k)      = *(device const half4*)(K_cache + kv_off);
            *(threadgroup half4*)(dst_k + 4)  = *(device const half4*)(K_cache + kv_off + 4);
            *(threadgroup half4*)(dst_k + 8)  = *(device const half4*)(K_cache + kv_off + 8);
            *(threadgroup half4*)(dst_k + 12) = *(device const half4*)(K_cache + kv_off + 12);
            *(threadgroup half4*)(dst_v)      = *(device const half4*)(V_cache + kv_off);
            *(threadgroup half4*)(dst_v + 4)  = *(device const half4*)(V_cache + kv_off + 4);
            *(threadgroup half4*)(dst_v + 8)  = *(device const half4*)(V_cache + kv_off + 8);
            *(threadgroup half4*)(dst_v + 12) = *(device const half4*)(V_cache + kv_off + 12);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_t) {
            uint j_lo = (my_start > p0) ? (my_start - p0) : 0u;
            uint j_hi = min(16u, (my_end > p0) ? (my_end - p0) : 0u);
            for (uint j = j_lo; j < j_hi; ++j) {
                uint p = p0 + j;
                float4 kv = float4(*(threadgroup const half4*)(sk + j * 128u + d4));
                float s0 = simd_sum(dot(q0, kv));
                float s1 = simd_sum(dot(q1, kv));
                float s2 = simd_sum(dot(q2, kv));

                uint dist = pos - p;
                if (dist < rel_extent) {
                    float rb = (lane < 16u) ? rel_bias[dist * 16u + lane] : 0.0f;
                    s0 += simd_sum(r0 * rb);
                    s1 += simd_sum(r1 * rb);
                    s2 += simd_sum(r2 * rb);
                }

                float4 vv = float4(*(threadgroup const half4*)(sv + j * 128u + d4));

                float nm0 = max(m0, s0);
                float al0 = exp(m0 - nm0);
                float w0  = exp(s0 - nm0);
                a0 = a0 * al0 + w0 * vv;
                l0 = l0 * al0 + w0;
                m0 = nm0;

                float nm1 = max(m1, s1);
                float al1 = exp(m1 - nm1);
                float w1  = exp(s1 - nm1);
                a1 = a1 * al1 + w1 * vv;
                l1 = l1 * al1 + w1;
                m1 = nm1;

                float nm2 = max(m2, s2);
                float al2 = exp(m2 - nm2);
                float w2  = exp(s2 - nm2);
                a2 = a2 * al2 + w2 * vv;
                l2 = l2 * al2 + w2;
                m2 = nm2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_t) {
        ulong q_base = (ulong)t * 3072u + h0 * 128u + d4;
        float4 g0 = *(device const float4*)(gate + q_base);
        float4 g1 = *(device const float4*)(gate + q_base + 128u);
        float4 g2 = *(device const float4*)(gate + q_base + 256u);
        *(device float4*)(out + q_base)        = (a0 / l0) * (1.0f / (1.0f + exp(-g0)));
        *(device float4*)(out + q_base + 128u) = (a1 / l1) * (1.0f / (1.0f + exp(-g1)));
        *(device float4*)(out + q_base + 256u) = (a2 / l2) * (1.0f / (1.0f + exp(-g2)));
    }
}

// Batched loop gate prepare: grid = (2, B, 1), tg = (256, 1, 1)
kernel void loop_gate_prepare_batch(
    device const float* h   [[buffer(0)]], // [B, D]
    device const float* msg [[buffer(1)]], // [B, D]
    device float* both      [[buffer(2)]], // [B, 2*D]
    constant uint& dim      [[buffer(3)]],
    constant float& eps     [[buffer(4)]],
    uint2 tgid              [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]],
    uint2 tg_size_v         [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size_v.x;
    uint which = tgid.x;
    uint t = tgid.y;
    device const float* src = (which == 0) ? (h + (ulong)t * dim) : (msg + (ulong)t * dim);
    device float* dst = both + (ulong)t * (2 * dim) + which * dim;
    float sum_sq = 0.0f;
    for (uint i = tid; i < dim; i += tg_size) { float v = src[i]; sum_sq += v * v; }
    threadgroup float shared[32];
    sum_sq = simd_sum(sum_sq);
    if ((tid & 31) == 0) shared[tid >> 5] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31) >> 5;
    float tot = (tid < n_sg) ? shared[tid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0) shared[0] = rsqrt(tot / float(dim) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = shared[0];
    for (uint i = tid; i < dim; i += tg_size) dst[i] = src[i] * sc;
}

// Batched loop gate apply (F16 weights): grid = ((dim+255)/256, B, 1), tg = (256, 1, 1)
kernel void loop_gate_apply_batch_f16(
    device const float* h       [[buffer(0)]], // [B, D]
    device const float* msg     [[buffer(1)]], // [B, D]
    device const float* st      [[buffer(2)]], // [B, 64]
    device const half* w_forget [[buffer(3)]],
    device const half* w_gain   [[buffer(4)]],
    device float* out           [[buffer(5)]], // [B, D]
    constant uint& dim          [[buffer(6)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint2 tg_size_v             [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size_v.x;
    uint gid = tgid.x * tg_size + tid;
    uint t = tgid.y;
    threadgroup float4 st_s[16];
    if (tid < 16) st_s[tid] = *(device const float4*)(st + t * 64 + tid * 4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gid >= dim) return;
    device const half* wf = w_forget + gid * 64;
    device const half* wg = w_gain + gid * 64;
    float f = 0.0f, ga = 0.0f;
    for (uint r = 0; r < 16; ++r) {
        float4 s = st_s[r];
        f  += dot(float4(*(device const half4*)(wf + r * 4)), s);
        ga += dot(float4(*(device const half4*)(wg + r * 4)), s);
    }
    ulong off = (ulong)t * dim + gid;
    out[off] = (1.0f - tanh(f)) * h[off] + tanh(ga) * msg[off];
}

// Batched MoE Router Top-8: grid = (B, 1, 1), tg = (128, 1, 1)
kernel void moe_route_top8_batch(
    device const float* logits [[buffer(0)]], // [B, 128]
    device const float* bias   [[buffer(1)]], // [128]
    device uint* top_idx       [[buffer(2)]], // [B, 8]
    device float* top_weights  [[buffer(3)]], // [B, 8]
    constant float& route_scale [[buffer(4)]],
    uint t                     [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    threadgroup float scores[128];
    threadgroup float biased[128];
    float s = 1.0f / (1.0f + exp(-logits[t * 128 + tid]));
    scores[tid] = s;
    biased[tid] = s + bias[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float wsum = 0.0f;
        for (uint k = 0; k < 8; ++k) {
            uint best_i = 0;
            float best_v = -1e30f;
            for (uint e = 0; e < 128; ++e) {
                if (biased[e] > best_v) { best_v = biased[e]; best_i = e; }
            }
            top_idx[t * 8 + k] = best_i;
            float w = scores[best_i];
            top_weights[t * 8 + k] = w;
            wsum += w;
            biased[best_i] = -1e30f;
        }
        float inv = route_scale / (wsum + 1e-20f);
        for (uint k = 0; k < 8; ++k) top_weights[t * 8 + k] *= inv;
    }
}

// Batched MoE Gate+Up+SiTU: grid = ((inter+3)/4, 8, B), tg = (64, 1, 1)
kernel void moe_gate_up_situ_batch(
    device const block_q8_0* W_gu [[buffer(0)]],
    device const float* X         [[buffer(1)]], // [B, K]
    device const uint* top_idx    [[buffer(2)]], // [B, 8]
    device float* act             [[buffer(3)]], // [B, 8, inter]
    constant uint& inter          [[buffer(4)]],
    constant uint& K              [[buffer(5)]],
    constant float& gate_cap      [[buffer(6)]],
    constant float& up_cap        [[buffer(7)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid.x * 2 + sg) * 2;
    uint k_slot = tgid.y;
    uint t = tgid.z;
    if (row0 >= inter) return;
    uint row1 = min(row0 + 1, inter - 1);

    uint expert = top_idx[t * 8 + k_slot];
    uint nb = K >> 5;
    ulong exp_base = (ulong)expert * (2 * inter) * nb;
    device const block_q8_0* wg0 = W_gu + exp_base + (ulong)row0 * nb;
    device const block_q8_0* wu0 = W_gu + exp_base + (ulong)(row0 + inter) * nb;
    device const block_q8_0* wg1 = W_gu + exp_base + (ulong)row1 * nb;
    device const block_q8_0* wu1 = W_gu + exp_base + (ulong)(row1 + inter) * nb;
    device const float* x = X + (ulong)t * K;

    uint b_lane = lane >> 2;
    uint q_off  = (lane & 3) << 3;
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (uint b = b_lane; b < nb; b += 8) {
        device const float* xp = x + (b << 5) + q_off;
        float4 x0 = *(device const float4*)(xp);
        float4 x1 = *(device const float4*)(xp + 4);
        ag0 += dot_q8_0_8(wg0 + b, q_off, x0, x1);
        au0 += dot_q8_0_8(wu0 + b, q_off, x0, x1);
        ag1 += dot_q8_0_8(wg1 + b, q_off, x0, x1);
        au1 += dot_q8_0_8(wu1 + b, q_off, x0, x1);
    }
    ag0 = simd_sum(ag0); au0 = simd_sum(au0);
    ag1 = simd_sum(ag1); au1 = simd_sum(au1);
    if (lane == 0) {
        ulong base = ((ulong)t * 8 + k_slot) * inter;
        float sg0 = 1.0f / (1.0f + exp(-ag0));
        act[base + row0] = (tanh(ag0 / gate_cap) * gate_cap * sg0) * (tanh(au0 / up_cap) * up_cap);
        if (row0 + 1 < inter) {
            float sg1 = 1.0f / (1.0f + exp(-ag1));
            act[base + row0 + 1] = (tanh(ag1 / gate_cap) * gate_cap * sg1) * (tanh(au1 / up_cap) * up_cap);
        }
    }
}

// Batched MoE Down+Combine: grid = ((D+7)/8, B, 1), tg = (64, 1, 1)
kernel void moe_down_combine_batch(
    device const block_q8_0* W_down [[buffer(0)]],
    device const float* act         [[buffer(1)]], // [B, 8, inter]
    device const uint* top_idx      [[buffer(2)]], // [B, 8]
    device const float* top_weights [[buffer(3)]], // [B, 8]
    device float* out               [[buffer(4)]], // [B, D]
    constant uint& D                [[buffer(5)]],
    constant uint& inter            [[buffer(6)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid.x * 2 + sg) * 4;
    uint t = tgid.y;
    if (row0 >= D) return;
    uint r1 = min(row0 + 1, D - 1);
    uint r2 = min(row0 + 2, D - 1);
    uint r3 = min(row0 + 3, D - 1);

    uint nb = inter >> 5;
    uint b_lane = lane >> 2;
    uint q_off  = (lane & 3) << 3;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;

    for (uint k_slot = 0; k_slot < 8; ++k_slot) {
        uint expert = top_idx[t * 8 + k_slot];
        float w = top_weights[t * 8 + k_slot];
        ulong ebase = (ulong)expert * D * nb;
        device const block_q8_0* w0 = W_down + ebase + (ulong)row0 * nb;
        device const block_q8_0* w1 = W_down + ebase + (ulong)r1 * nb;
        device const block_q8_0* w2 = W_down + ebase + (ulong)r2 * nb;
        device const block_q8_0* w3 = W_down + ebase + (ulong)r3 * nb;
        device const float* ap = act + ((ulong)t * 8 + k_slot) * inter;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint b = b_lane; b < nb; b += 8) {
            device const float* xp = ap + (b << 5) + q_off;
            float4 x0 = *(device const float4*)(xp);
            float4 x1 = *(device const float4*)(xp + 4);
            a0 += dot_q8_0_8(w0 + b, q_off, x0, x1);
            a1 += dot_q8_0_8(w1 + b, q_off, x0, x1);
            a2 += dot_q8_0_8(w2 + b, q_off, x0, x1);
            a3 += dot_q8_0_8(w3 + b, q_off, x0, x1);
        }
        t0 += w * simd_sum(a0);
        t1 += w * simd_sum(a1);
        t2 += w * simd_sum(a2);
        t3 += w * simd_sum(a3);
    }
    if (lane == 0) {
        ulong off = (ulong)t * D + row0;
        out[off] = t0;
        if (row0 + 1 < D) out[off + 1] = t1;
        if (row0 + 2 < D) out[off + 2] = t2;
        if (row0 + 3 < D) out[off + 3] = t3;
    }
}

// ============================================================================
// 18. Expert-Grouped MoE Kernels (exp-08: reads each unique expert ONCE!)
// ============================================================================
// Single threadgroup of 128 threads: O(B*8 / 128) parallel atomic histogram + scatter!
kernel void moe_group_experts(
    device const uint* top_idx      [[buffer(0)]], // [B, 8]
    device const float* top_weights [[buffer(1)]], // [B, 8]
    device uint* expert_counts      [[buffer(2)]], // [128]
    device uint* expert_offsets     [[buffer(3)]], // [128]
    device uint* sorted_tokens      [[buffer(4)]], // [B * 8]
    device uint* sorted_kslots      [[buffer(5)]], // [B * 8]
    device float* sorted_weights    [[buffer(6)]], // [B * 8]
    constant uint& B                [[buffer(7)]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint total_pairs = B * 8;
    threadgroup atomic_uint tg_counts[128];
    threadgroup atomic_uint tg_cursor[128];
    atomic_store_explicit(&tg_counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total_pairs; i += 128) {
        uint e = top_idx[i];
        atomic_fetch_add_explicit(&tg_counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cnt = atomic_load_explicit(&tg_counts[tid], memory_order_relaxed);
    expert_counts[tid] = cnt;

    // Exclusive prefix sum across 128 threads (4 simdgroups)
    uint lane = tid & 31;
    uint sg = tid >> 5;
    uint sg_scan = simd_prefix_exclusive_sum(cnt);
    uint sg_tot = simd_sum(cnt);
    threadgroup uint sg_sums[4];
    if (lane == 0) sg_sums[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_base = 0;
    for (uint s = 0; s < sg; ++s) sg_base += sg_sums[s];
    uint off = sg_base + sg_scan;
    expert_offsets[tid] = off;
    atomic_store_explicit(&tg_cursor[tid], off, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total_pairs; i += 128) {
        uint e = top_idx[i];
        uint pos = atomic_fetch_add_explicit(&tg_cursor[e], 1u, memory_order_relaxed);
        sorted_tokens[pos] = i >> 3;
        sorted_kslots[pos] = i & 7;
        sorted_weights[pos] = top_weights[i];
    }
}

// Grouped MoE Gate+Up+SiTU: reads each active expert's W_gu ONCE per 4 routed tokens!
// Dispatch: grid = ((inter + 3) / 4, 128, 1), tg = (64, 1, 1)
kernel void moe_gate_up_situ_grouped(
    device const block_q8_0* W_gu  [[buffer(0)]],
    device const float* X          [[buffer(1)]], // [B, K]
    device const uint* exp_counts  [[buffer(2)]], // [128]
    device const uint* exp_offsets [[buffer(3)]], // [128]
    device const uint* s_tokens    [[buffer(4)]], // [B*8]
    device const uint* s_kslots    [[buffer(5)]], // [B*8]
    device float* act              [[buffer(6)]], // [B, 8, inter]
    constant uint& inter           [[buffer(7)]],
    constant uint& K               [[buffer(8)]],
    constant float& gate_cap       [[buffer(9)]],
    constant float& up_cap         [[buffer(10)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint expert = tgid.y;
    uint cnt = exp_counts[expert];
    if (cnt == 0) return;

    uint row0 = (tgid.x * 2 + sg) * 2;
    if (row0 >= inter) return;
    uint row1 = min(row0 + 1, inter - 1);

    uint nb = K >> 5;
    ulong exp_base = (ulong)expert * (2 * inter) * nb;
    device const block_q8_0* wg0 = W_gu + exp_base + (ulong)row0 * nb;
    device const block_q8_0* wu0 = W_gu + exp_base + (ulong)(row0 + inter) * nb;
    device const block_q8_0* wg1 = W_gu + exp_base + (ulong)row1 * nb;
    device const block_q8_0* wu1 = W_gu + exp_base + (ulong)(row1 + inter) * nb;

    uint off = exp_offsets[expert];
    uint b_lane = lane >> 2;
    uint q_off  = (lane & 3) << 3;

    // Process up to 4 routed tokens per weight read!
    for (uint c0 = 0; c0 < cnt; c0 += 4) {
        uint n_cur = min(4u, cnt - c0);
        uint t0 = s_tokens[off + c0];
        uint t1 = (n_cur > 1) ? s_tokens[off + c0 + 1] : t0;
        uint t2 = (n_cur > 2) ? s_tokens[off + c0 + 2] : t0;
        uint t3 = (n_cur > 3) ? s_tokens[off + c0 + 3] : t0;

        device const float* xp0 = X + (ulong)t0 * K;
        device const float* xp1 = X + (ulong)t1 * K;
        device const float* xp2 = X + (ulong)t2 * K;
        device const float* xp3 = X + (ulong)t3 * K;

        float ag0[4] = {0,0,0,0}, au0[4] = {0,0,0,0};
        float ag1[4] = {0,0,0,0}, au1[4] = {0,0,0,0};

        for (uint b = b_lane; b < nb; b += 8) {
            uint xoff = (b << 5) + q_off;
            float4 x00 = *(device const float4*)(xp0 + xoff), x01 = *(device const float4*)(xp0 + xoff + 4);
            float4 x10 = *(device const float4*)(xp1 + xoff), x11 = *(device const float4*)(xp1 + xoff + 4);
            float4 x20 = *(device const float4*)(xp2 + xoff), x21 = *(device const float4*)(xp2 + xoff + 4);
            float4 x30 = *(device const float4*)(xp3 + xoff), x31 = *(device const float4*)(xp3 + xoff + 4);

            #define UNPACK_AND_ACC(Wptr, acc_arr) { \
                device const block_q8_0* blk = (Wptr) + b; \
                float d = float(blk->d); \
                device const short* sp = (device const short*)(blk->qs + q_off); \
                short s0 = sp[0], s1 = sp[1], s2 = sp[2], s3 = sp[3]; \
                float4 q0 = float4(float(char(s0&0xFF)), float(char(s0>>8)), float(char(s1&0xFF)), float(char(s1>>8))); \
                float4 q1 = float4(float(char(s2&0xFF)), float(char(s2>>8)), float(char(s3&0xFF)), float(char(s3>>8))); \
                acc_arr[0] += d * (dot(x00, q0) + dot(x01, q1)); \
                if (n_cur > 1) acc_arr[1] += d * (dot(x10, q0) + dot(x11, q1)); \
                if (n_cur > 2) acc_arr[2] += d * (dot(x20, q0) + dot(x21, q1)); \
                if (n_cur > 3) acc_arr[3] += d * (dot(x30, q0) + dot(x31, q1)); \
            }
            UNPACK_AND_ACC(wg0, ag0);
            UNPACK_AND_ACC(wu0, au0);
            UNPACK_AND_ACC(wg1, ag1);
            UNPACK_AND_ACC(wu1, au1);
            #undef UNPACK_AND_ACC
        }

        for (uint ci = 0; ci < n_cur; ++ci) {
            float g0 = simd_sum(ag0[ci]);
            float u0 = simd_sum(au0[ci]);
            float g1 = simd_sum(ag1[ci]);
            float u1 = simd_sum(au1[ci]);
            if (lane == 0) {
                uint tok = s_tokens[off + c0 + ci];
                uint ks  = s_kslots[off + c0 + ci];
                ulong base = ((ulong)tok * 8 + ks) * inter;
                float sg0 = 1.0f / (1.0f + exp(-g0));
                act[base + row0] = (tanh(g0 / gate_cap) * gate_cap * sg0) * (tanh(u0 / up_cap) * up_cap);
                if (row0 + 1 < inter) {
                    float sg1 = 1.0f / (1.0f + exp(-g1));
                    act[base + row0 + 1] = (tanh(g1 / gate_cap) * gate_cap * sg1) * (tanh(u1 / up_cap) * up_cap);
                }
            }
        }
    }
}

// Grouped MoE Down: reads each active expert's W_down ONCE per 4 routed tokens, writes partials [B, 8, D]
// Dispatch: grid = ((D + 7) / 8, 128, 1), tg = (64, 1, 1)
kernel void moe_down_grouped(
    device const block_q8_0* W_down [[buffer(0)]],
    device const float* act         [[buffer(1)]], // [B, 8, inter]
    device const uint* exp_counts   [[buffer(2)]], // [128]
    device const uint* exp_offsets  [[buffer(3)]], // [128]
    device const uint* s_tokens     [[buffer(4)]], // [B*8]
    device const uint* s_kslots     [[buffer(5)]], // [B*8]
    device const float* s_weights   [[buffer(6)]], // [B*8]
    device float* partials          [[buffer(7)]], // [B, 8, D]
    constant uint& D                [[buffer(8)]],
    constant uint& inter            [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint expert = tgid.y;
    uint cnt = exp_counts[expert];
    if (cnt == 0) return;

    uint row0 = (tgid.x * 2 + sg) * 4;
    if (row0 >= D) return;
    uint r1 = min(row0 + 1, D - 1);
    uint r2 = min(row0 + 2, D - 1);
    uint r3 = min(row0 + 3, D - 1);

    uint nb = inter >> 5;
    ulong ebase = (ulong)expert * D * nb;
    device const block_q8_0* w[4] = {
        W_down + ebase + (ulong)row0 * nb,
        W_down + ebase + (ulong)r1 * nb,
        W_down + ebase + (ulong)r2 * nb,
        W_down + ebase + (ulong)r3 * nb
    };

    uint off = exp_offsets[expert];
    uint b_lane = lane >> 2;
    uint q_off  = (lane & 3) << 3;

    for (uint c0 = 0; c0 < cnt; c0 += 4) {
        uint n_cur = min(4u, cnt - c0);
        uint t0 = s_tokens[off + c0], k0 = s_kslots[off + c0];
        uint t1 = (n_cur > 1) ? s_tokens[off + c0 + 1] : t0, k1 = (n_cur > 1) ? s_kslots[off + c0 + 1] : k0;
        uint t2 = (n_cur > 2) ? s_tokens[off + c0 + 2] : t0, k2 = (n_cur > 2) ? s_kslots[off + c0 + 2] : k0;
        uint t3 = (n_cur > 3) ? s_tokens[off + c0 + 3] : t0, k3 = (n_cur > 3) ? s_kslots[off + c0 + 3] : k0;

        device const float* ap0 = act + ((ulong)t0 * 8 + k0) * inter;
        device const float* ap1 = act + ((ulong)t1 * 8 + k1) * inter;
        device const float* ap2 = act + ((ulong)t2 * 8 + k2) * inter;
        device const float* ap3 = act + ((ulong)t3 * 8 + k3) * inter;

        float acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

        for (uint b = b_lane; b < nb; b += 8) {
            uint xoff = (b << 5) + q_off;
            float4 x00 = *(device const float4*)(ap0 + xoff), x01 = *(device const float4*)(ap0 + xoff + 4);
            float4 x10 = *(device const float4*)(ap1 + xoff), x11 = *(device const float4*)(ap1 + xoff + 4);
            float4 x20 = *(device const float4*)(ap2 + xoff), x21 = *(device const float4*)(ap2 + xoff + 4);
            float4 x30 = *(device const float4*)(ap3 + xoff), x31 = *(device const float4*)(ap3 + xoff + 4);

            for (uint ri = 0; ri < 4; ++ri) {
                device const block_q8_0* blk = w[ri] + b;
                float d = float(blk->d);
                device const short* sp = (device const short*)(blk->qs + q_off);
                short s0 = sp[0], s1 = sp[1], s2 = sp[2], s3 = sp[3];
                float4 q0 = float4(float(char(s0&0xFF)), float(char(s0>>8)), float(char(s1&0xFF)), float(char(s1>>8)));
                float4 q1 = float4(float(char(s2&0xFF)), float(char(s2>>8)), float(char(s3&0xFF)), float(char(s3>>8)));
                acc[ri][0] += d * (dot(x00, q0) + dot(x01, q1));
                if (n_cur > 1) acc[ri][1] += d * (dot(x10, q0) + dot(x11, q1));
                if (n_cur > 2) acc[ri][2] += d * (dot(x20, q0) + dot(x21, q1));
                if (n_cur > 3) acc[ri][3] += d * (dot(x30, q0) + dot(x31, q1));
            }
        }

        for (uint ci = 0; ci < n_cur; ++ci) {
            float wt = s_weights[off + c0 + ci];
            uint tok = s_tokens[off + c0 + ci];
            uint ks  = s_kslots[off + c0 + ci];
            ulong pbase = ((ulong)tok * 8 + ks) * D;
            for (uint ri = 0; ri < 4; ++ri) {
                float v = simd_sum(acc[ri][ci]);
                if (lane == 0 && (row0 + ri) < D) {
                    partials[pbase + row0 + ri] = wt * v;
                }
            }
        }
    }
}

// Deterministic reduction of 8 expert partials [B, 8, D] -> out [B, D]
// Dispatch: grid = (B * D, 1, 1), tg = (256, 1, 1)
kernel void moe_reduce_8(
    device const float* partials [[buffer(0)]], // [B, 8, D]
    device float* out            [[buffer(1)]], // [B, D]
    constant uint& B             [[buffer(2)]],
    constant uint& D             [[buffer(3)]],
    uint gid                     [[thread_position_in_grid]]
) {
    if (gid >= B * D) return;
    uint t = gid / D;
    uint d = gid % D;
    ulong base = (ulong)t * 8 * D + d;
    float s = 0.0f;
    for (uint k = 0; k < 8; ++k) {
        s += partials[base + (ulong)k * D];
    }
    out[gid] = s;
}

// ============================================================================
// 19. Speculative Decoding & DSpark Drafter Kernels (exp-09)
// ============================================================================

// Save tap vectors [B, D] f32 -> taps_buf[(base_pos + t) * 4 + tap_idx, D] half
kernel void save_tap_batch(
    device const float* src [[buffer(0)]], // [B, D]
    device half* taps_buf   [[buffer(1)]], // [max_ctx, 4, D]
    constant uint& base_pos [[buffer(2)]],
    constant uint& tap_idx  [[buffer(3)]],
    constant uint& B        [[buffer(4)]],
    constant uint& D        [[buffer(5)]],
    uint gid                [[thread_position_in_grid]]
) {
    if (gid >= B * D) return;
    uint t = gid / D;
    uint d = gid % D;
    ulong dst = ((ulong)(base_pos + t) * 4 + tap_idx) * D + d;
    taps_buf[dst] = half(src[gid]);
}

// Batched causal short conv with per-prefix history recording for exact speculative rollback!
// hist layout: [B, 3, C] f32 -> hist[t] holds the [3, C] state AFTER processing token t!
kernel void short_conv_static_verify(
    device const float* x      [[buffer(0)]], // [B, C]
    device const float* weight [[buffer(1)]], // [C, 4]
    device float* state        [[buffer(2)]], // [3, C]
    device float* hist         [[buffer(3)]], // [B, 3, C]
    device float* out          [[buffer(4)]], // [B, C]
    constant uint& B           [[buffer(5)]],
    constant uint& C           [[buffer(6)]],
    uint gid                   [[thread_position_in_grid]]
) {
    if (gid >= C) return;
    float s0 = state[0 * C + gid];
    float s1 = state[1 * C + gid];
    float s2 = state[2 * C + gid];
    device const float* w = weight + gid * 4;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (uint t = 0; t < B; ++t) {
        float xv = x[(ulong)t * C + gid];
        float conv = s0 * w0 + s1 * w1 + s2 * w2 + xv * w3;
        out[(ulong)t * C + gid] = (conv + xv) * 0.4472135955f;
        s0 = s1; s1 = s2; s2 = xv;
        ulong hbase = (ulong)t * 3 * C + gid;
        hist[hbase + 0 * C] = s0;
        hist[hbase + 1 * C] = s1;
        hist[hbase + 2 * C] = s2;
    }
    state[0 * C + gid] = s0;
    state[1 * C + gid] = s1;
    state[2 * C + gid] = s2;
}

kernel void short_conv_dynamic_verify(
    device const float* x        [[buffer(0)]], // [B, C]
    device const float* static_w [[buffer(1)]], // [C, 4]
    device const float* dyn_proj [[buffer(2)]], // [B, 32]
    device float* state          [[buffer(3)]], // [3, C]
    device float* hist           [[buffer(4)]], // [B, 3, C]
    device float* out            [[buffer(5)]], // [B, C]
    constant uint& B             [[buffer(6)]],
    constant uint& C             [[buffer(7)]],
    constant uint& head_dim      [[buffer(8)]],
    uint gid                     [[thread_position_in_grid]]
) {
    if (gid >= C) return;
    uint h = gid / head_dim;
    float s0 = state[0 * C + gid];
    float s1 = state[1 * C + gid];
    float s2 = state[2 * C + gid];
    device const float* sw = static_w + gid * 4;
    float sw0 = sw[0], sw1 = sw[1], sw2 = sw[2], sw3 = sw[3];
    for (uint t = 0; t < B; ++t) {
        float xv = x[(ulong)t * C + gid];
        device const float* dw = dyn_proj + t * 32 + h * 4;
        float conv = s0 * (sw0 + dw[3]) + s1 * (sw1 + dw[2]) + s2 * (sw2 + dw[1]) + xv * (sw3 + dw[0]);
        out[(ulong)t * C + gid] = (conv + xv) * (1.0f / 3.0f);
        s0 = s1; s1 = s2; s2 = xv;
        ulong hbase = (ulong)t * 3 * C + gid;
        hist[hbase + 0 * C] = s0;
        hist[hbase + 1 * C] = s1;
        hist[hbase + 2 * C] = s2;
    }
    state[0 * C + gid] = s0;
    state[1 * C + gid] = s1;
    state[2 * C + gid] = s2;
}

// Batched argmax over B rows of logits [B, N] -> out_tokens[B]
// Dispatch: grid = (B, 1, 1), tg = (256, 1, 1)
kernel void argmax_batch(
    device const float* logits [[buffer(0)]], // [B, stride]
    device uint* out_tokens    [[buffer(1)]], // [B]
    constant uint& N           [[buffer(2)]],
    constant uint& stride      [[buffer(3)]],
    uint b                     [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    device const float* row = logits + (ulong)b * stride;
    float best_v = -1e30f;
    uint best_i = 0;
    for (uint i = tid; i < N; i += tg_size) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    threadgroup float sv[256];
    threadgroup uint si[256];
    sv[tid] = best_v;
    si[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_tokens[b] = si[0];
}

// DSpark: Mix 4 taps [n, 4, D] half with alpha[4] + RMSNorm(norm_w) -> out [n, D] f32
// Dispatch: grid = (n, 1, 1), tg = (256, 1, 1)
kernel void dspark_mix_taps(
    device const half* taps_buf [[buffer(0)]], // [max_ctx, 4, D]
    device const float* norm_w  [[buffer(1)]], // [D]
    device float* out           [[buffer(2)]], // [n, D]
    constant uint& start_pos    [[buffer(3)]],
    constant float4& alpha      [[buffer(4)]],
    constant uint& D            [[buffer(5)]],
    constant float& eps         [[buffer(6)]],
    uint t                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]]
) {
    ulong base = (ulong)(start_pos + t) * 4 * D;
    device float* dst = out + (ulong)t * D;
    float sum_sq = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float m = alpha.x * float(taps_buf[base + 0 * D + i])
                + alpha.y * float(taps_buf[base + 1 * D + i])
                + alpha.z * float(taps_buf[base + 2 * D + i])
                + alpha.w * float(taps_buf[base + 3 * D + i]);
        dst[i] = m;
        sum_sq += m * m;
    }
    threadgroup float shared[32];
    sum_sq = simd_sum(sum_sq);
    if ((tid & 31) == 0) shared[tid >> 5] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31) >> 5;
    float tot = (tid < n_sg) ? shared[tid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0) shared[0] = rsqrt(tot / float(D) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = shared[0];
    for (uint i = tid; i < D; i += tg_size) {
        dst[i] = dst[i] * sc * norm_w[i];
    }
}

// DSpark: Build initial block h[0..B] where h[0] = anchor, h[1..B] = mask_embd
kernel void dspark_init_block(
    device const float* anchor [[buffer(0)]], // [D]
    device const float* mask_e [[buffer(1)]], // [D]
    device float* h            [[buffer(2)]], // [B, D]
    constant uint& B           [[buffer(3)]],
    constant uint& D           [[buffer(4)]],
    uint gid                   [[thread_position_in_grid]]
) {
    if (gid >= B * D) return;
    uint t = gid / D;
    uint d = gid % D;
    h[gid] = (t == 0) ? anchor[d] : mask_e[d];
}

// DSpark: Per-head RMSNorm + NeoX half-split RoPE (theta=1e6, head_dim=128)
// Optionally writes to F16 KV cache if write_kv == 1!
// Dispatch: grid = (n_heads, n_toks, 1), tg = (64, 1, 1) (each thread handles pair (d, d+64)!)
kernel void dspark_head_norm_rope(
    device float* x           [[buffer(0)]], // [n_toks, n_heads, 128]
    device const float* nw    [[buffer(1)]], // [128]
    device half* kv_cache     [[buffer(2)]], // [cap, n_heads, 128] if write_kv
    constant uint& n_heads    [[buffer(3)]],
    constant uint& base_pos   [[buffer(4)]],
    constant uint& write_kv   [[buffer(5)]],
    constant uint& is_sliding [[buffer(6)]],
    constant uint& kv_cap     [[buffer(7)]],
    constant float& eps       [[buffer(8)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    ulong off = ((ulong)t * n_heads + h) * 128;
    float x0 = x[off + tid];
    float x1 = x[off + tid + 64];

    float ss = x0 * x0 + x1 * x1;
    threadgroup float sg_s[2];
    ss = simd_sum(ss);
    if ((tid & 31) == 0) sg_s[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = rsqrt((sg_s[0] + sg_s[1]) * (1.0f / 128.0f) + eps);

    float v0 = x0 * sc * nw[tid];
    float v1 = x1 * sc * nw[tid + 64];

    float pos = float(base_pos + t);
    float inv_freq = pow(1000000.0f, -float(2 * tid) / 128.0f);
    float angle = pos * inv_freq;
    float c = cos(angle), s = sin(angle);
    float r0 = v0 * c - v1 * s;
    float r1 = v0 * s + v1 * c;

    if (write_kv) {
        uint slot = is_sliding ? ((base_pos + t) % kv_cap) : (base_pos + t);
        ulong kv_off = ((ulong)slot * n_heads + h) * 128;
        kv_cache[kv_off + tid] = half(r0);
        kv_cache[kv_off + tid + 64] = half(r1);
    } else {
        x[off + tid] = r0;
        x[off + tid + 64] = r1;
    }
}

// DSpark: Copy V_ctx [n_toks, 8, 128] f32 -> V_cache half
kernel void dspark_v_cache_write(
    device const float* v_in  [[buffer(0)]],
    device half* v_cache      [[buffer(1)]],
    constant uint& n_toks     [[buffer(2)]],
    constant uint& base_pos   [[buffer(3)]],
    constant uint& is_sliding [[buffer(4)]],
    constant uint& kv_cap     [[buffer(5)]],
    uint gid                  [[thread_position_in_grid]]
) {
    if (gid >= n_toks * 1024) return;
    uint t = gid / 1024;
    uint c = gid % 1024;
    uint slot = is_sliding ? ((base_pos + t) % kv_cap) : (base_pos + t);
    v_cache[(ulong)slot * 1024 + c] = half(v_in[gid]);
}

// DSpark Bidirectional Attention over [ctx_KV (ctx_start..ctx_end), block_KV (0..B)]!
// Barrier-free SIMDgroup attention: grid = (24 heads, B tokens, 1), tg = (32, 1, 1)
kernel void dspark_attn_bidir(
    device const float* Q       [[buffer(0)]], // [B, 24, 128]
    device const half* K_ctx    [[buffer(1)]], // [cap, 8, 128]
    device const half* V_ctx    [[buffer(2)]], // [cap, 8, 128]
    device const float* K_blk   [[buffer(3)]], // [B, 8, 128]
    device const float* V_blk   [[buffer(4)]], // [B, 8, 128]
    device float* out           [[buffer(5)]], // [B, 24, 128]
    constant uint& B            [[buffer(6)]],
    constant uint& ctx_len      [[buffer(7)]], // total committed positions so far
    constant uint& is_sliding   [[buffer(8)]],
    constant uint& window_size  [[buffer(9)]], // 1023 for sliding
    constant uint& kv_cap       [[buffer(10)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    uint kv_h = h / 3;
    uint d4 = lane * 4;

    ulong q_off = (ulong)t * 3072 + h * 128 + d4;
    float4 q_val = (*(device const float4*)(Q + q_off)) * 0.08838834764831845f;

    uint start_p = (is_sliding && ctx_len > window_size) ? (ctx_len - window_size) : 0;
    float max_score = -1e30f;
    float sum_exp = 0.0f;
    float4 acc_v = float4(0.0f);

    // 1. Attend over committed context KV
    for (uint p = start_p; p < ctx_len; ++p) {
        uint slot = is_sliding ? (p % kv_cap) : p;
        ulong kv_off = ((ulong)slot * 8 + kv_h) * 128 + d4;
        float4 k_val = float4(*(device const half4*)(K_ctx + kv_off));
        float score = simd_sum(dot(q_val, k_val));
        float new_max = max(max_score, score);
        float alpha = (sum_exp > 0.0f) ? exp(max_score - new_max) : 0.0f;
        float w = exp(score - new_max);
        float4 v_val = float4(*(device const half4*)(V_ctx + kv_off));
        acc_v = acc_v * alpha + w * v_val;
        sum_exp = sum_exp * alpha + w;
        max_score = new_max;
    }

    // 2. Attend bidirectionally over all B block tokens
    for (uint bp = 0; bp < B; ++bp) {
        ulong kv_off = ((ulong)bp * 8 + kv_h) * 128 + d4;
        float4 k_val = *(device const float4*)(K_blk + kv_off);
        float score = simd_sum(dot(q_val, k_val));
        float new_max = max(max_score, score);
        float alpha = (sum_exp > 0.0f) ? exp(max_score - new_max) : 0.0f;
        float w = exp(score - new_max);
        float4 v_val = *(device const float4*)(V_blk + kv_off);
        acc_v = acc_v * alpha + w * v_val;
        sum_exp = sum_exp * alpha + w;
        max_score = new_max;
    }

    *(device float4*)(out + q_off) = acc_v / sum_exp;
}

// DSpark SwiGLU: out[i] = silu(gate[i]) * up[i]
kernel void silu_mul(
    device const float* gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    device float* out        [[buffer(2)]],
    constant uint& n         [[buffer(3)]],
    uint gid                 [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float g = gate[gid];
    out[gid] = (g / (1.0f + exp(-g))) * up[gid];
}

// BF16 -> float helper
inline float bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16);
}

// Pre-fold: fold_weight[V, 256] half = Target_LM_Head[V, 2304] Q8_0 @ hidden_out[2304, 256] BF16
// Wait: hidden_out in GGUF has dims (256, 2304) BF16 -> row d has 256 bf16s (hidden_out[d*256 + r])!
// We transpose hidden_out on CPU into hidden_out_f32[256, 2304] and call q8_0_matmul_batch!
// And convert F32 -> F16 transpose [V, 256] half!
kernel void f32_to_f16_transpose(
    device const float* src [[buffer(0)]], // [R, V]
    device half* dst        [[buffer(1)]], // [V, R]
    constant uint& R        [[buffer(2)]],
    constant uint& V        [[buffer(3)]],
    uint gid                [[thread_position_in_grid]]
) {
    if (gid >= R * V) return;
    uint r = gid / V;
    uint v = gid % V;
    dst[(ulong)v * R + r] = half(src[gid]);
}

// DSpark Markov RNN step:
// 1. Prepare fed[5120] = [state(256), markov_w1[prev_tok](256), row_i(2304), newest(2304)]
//    and compute p[768] = joint_proj(fed) + bias, update state[256], write latent[256]
kernel void dspark_markov_prep(
    device const float* state     [[buffer(0)]], // [256]
    device const ushort* markov_w1 [[buffer(1)]], // [vocab, 256] bf16
    device const uint* prev_tok   [[buffer(2)]], // [1] u32
    device const float* row_i     [[buffer(3)]], // [2304]
    device const float* newest    [[buffer(4)]], // [2304]
    device float* fed             [[buffer(5)]], // [5120]
    uint gid                      [[thread_position_in_grid]]
) {
    if (gid >= 5120) return;
    if (gid < 256) {
        fed[gid] = state[gid];
    } else if (gid < 512) {
        uint tok = prev_tok[0];
        fed[gid] = bf16_to_f32(markov_w1[(ulong)tok * 256 + (gid - 256)]);
    } else if (gid < 2816) {
        fed[gid] = row_i[gid - 512];
    } else {
        fed[gid] = newest[gid - 2816];
    }
}

// BF16 matvec + bias: p[768] = joint_proj[768, 5120] bf16 @ fed[5120] + bias[768]
// Dispatch: grid = (768/4, 1, 1), tg = (128, 1, 1)
kernel void bf16_matvec_bias(
    device const ushort* W   [[buffer(0)]], // [N, K] bf16
    device const float* bias [[buffer(1)]], // [N]
    device const float* x    [[buffer(2)]], // [K]
    device float* y          [[buffer(3)]], // [N]
    constant uint& N         [[buffer(4)]],
    constant uint& K         [[buffer(5)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sg;
    if (row >= N) return;
    device const ushort* wrow = W + (ulong)row * K;
    float acc = 0.0f;
    for (uint k = lane * 4; k < K; k += 128) {
        float4 wv = float4(bf16_to_f32(wrow[k]), bf16_to_f32(wrow[k+1]),
                           bf16_to_f32(wrow[k+2]), bf16_to_f32(wrow[k+3]));
        float4 xv = *(device const float4*)(x + k);
        acc += dot(wv, xv);
    }
    acc = simd_sum(acc);
    if (lane == 0) y[row] = acc + bias[row];
}

// Update RNN state & latent from p[768] = [keep:256, cand:256, latent:256]
kernel void dspark_markov_update(
    device const float* p [[buffer(0)]], // [768]
    device float* state   [[buffer(1)]], // [256]
    device float* latent  [[buffer(2)]], // [256]
    uint gid              [[thread_position_in_grid]]
) {
    if (gid >= 256) return;
    float keep = 1.0f / (1.0f + exp(-p[gid]));
    float cand = tanh(p[256 + gid]);
    state[gid] = keep * state[gid] + (1.0f - keep) * cand;
    latent[gid] = tanh(p[512 + gid]);
}

// Fused fold matvec + base_logits + fold_bias -> logits[V], then argmax!
// fold_w: [V, 256] half, latent: [256] f32, base: [V] f32, fold_bias: [V] f32
// 1 thread per vocab row? No, 1 simdgroup handles 4 rows with half4 loads -> 16 iters!
// Even better: 1 threadgroup of 256 threads caches latent[256] in threadgroup memory,
// and each thread computes 1 vocab row (64 half4 loads)!
// Dispatch: grid = ((V + 255) / 256, 1, 1), tg = (256, 1, 1)
kernel void dspark_markov_logits(
    device const half* fold_w    [[buffer(0)]], // [V, 256] half
    device const float* fold_b   [[buffer(1)]], // [V]
    device const float* base     [[buffer(2)]], // [V]
    device const float* latent   [[buffer(3)]], // [256]
    device float* out_logits     [[buffer(4)]], // [V]
    constant uint& V             [[buffer(5)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    threadgroup float4 lat_s[64];
    if (tid < 64) {
        lat_s[tid] = *(device const float4*)(latent + tid * 4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint v = tgid * 256 + tid;
    if (v >= V) return;
    device const half4* wrow = (device const half4*)(fold_w + (ulong)v * 256);
    float acc = 0.0f;
    for (uint i = 0; i < 64; ++i) {
        acc += dot(float4(wrow[i]), lat_s[i]);
    }
    out_logits[v] = base[v] + fold_b[v] + acc;
}

// ============================================================================
// 20. Fast Verify Kernels (exp-10: BT <= 8 single-pass weight read + 6-way fused QKVGRS!)
// ============================================================================

// Single-pass Q8_0 matmul for B <= 8 verify tokens: reads each Q8_0 weight block ONCE for all B tokens!
// NR=2 output rows x B<=8 tokens per simdgroup (16 accumulators -> zero register spilling!)
// NSG=2 -> 4 output rows per TG. Dispatch: grid = ((N + 3) / 4, 1, 1), tg = (64, 1, 1)
kernel void q8_0_matmul_verify8(
    device const block_q8_0* W [[buffer(0)]],
    device const float* X      [[buffer(1)]], // [B, K]
    device float* Y            [[buffer(2)]], // [B, N]
    constant uint& B           [[buffer(3)]], // 1..=8
    constant uint& N           [[buffer(4)]],
    constant uint& K           [[buffer(5)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 2 + sg) * 2;
    if (row0 >= N) return;
    uint row1 = min(row0 + 1, N - 1);

    uint nb = K >> 5;
    uint b_lane = lane >> 2;
    uint q_off  = (lane & 3) << 3;

    device const block_q8_0* w0 = W + (ulong)row0 * nb;
    device const block_q8_0* w1 = W + (ulong)row1 * nb;

    float a0[8] = {0,0,0,0,0,0,0,0};
    float a1[8] = {0,0,0,0,0,0,0,0};

    for (uint b = b_lane; b < nb; b += 8) {
        uint xoff = (b << 5) + q_off;

        device const block_q8_0* blk0 = w0 + b;
        float d0 = float(blk0->d);
        device const short* sp0 = (device const short*)(blk0->qs + q_off);
        short s00 = sp0[0], s01 = sp0[1], s02 = sp0[2], s03 = sp0[3];
        float4 q00 = float4(float(char(s00&0xFF)), float(char(s00>>8)), float(char(s01&0xFF)), float(char(s01>>8))) * d0;
        float4 q01 = float4(float(char(s02&0xFF)), float(char(s02>>8)), float(char(s03&0xFF)), float(char(s03>>8))) * d0;

        device const block_q8_0* blk1 = w1 + b;
        float d1 = float(blk1->d);
        device const short* sp1 = (device const short*)(blk1->qs + q_off);
        short s10 = sp1[0], s11 = sp1[1], s12 = sp1[2], s13 = sp1[3];
        float4 q10 = float4(float(char(s10&0xFF)), float(char(s10>>8)), float(char(s11&0xFF)), float(char(s11>>8))) * d1;
        float4 q11 = float4(float(char(s12&0xFF)), float(char(s12>>8)), float(char(s13&0xFF)), float(char(s13>>8))) * d1;

        for (uint t = 0; t < B; ++t) {
            device const float* xp = X + (ulong)t * K + xoff;
            float4 x0 = *(device const float4*)(xp);
            float4 x1 = *(device const float4*)(xp + 4);
            a0[t] += dot(x0, q00) + dot(x1, q01);
            a1[t] += dot(x0, q10) + dot(x1, q11);
        }
    }

    for (uint t = 0; t < B; ++t) {
        float v0 = simd_sum(a0[t]);
        float v1 = simd_sum(a1[t]);
        if (lane == 0) {
            Y[(ulong)t * N + row0] = v0;
            if (row0 + 1 < N) Y[(ulong)t * N + row0 + 1] = v1;
        }
    }
}

// Fused 6-way Q+Gate+R+Sink+K+V for B <= 8 verify tokens in ONE dispatch (reads weights ONCE!)
// Total rows = 8600 -> 4 rows/TG -> grid = (2150, 1, 1), tg = (64, 1, 1)
kernel void q8_0_matmul_qkvgrs_verify8(
    device const block_q8_0* Wq    [[buffer(0)]],
    device const block_q8_0* Wgate [[buffer(1)]],
    device const block_q8_0* Wr    [[buffer(2)]],
    device const block_q8_0* Wsink [[buffer(3)]],
    device const block_q8_0* Wk    [[buffer(4)]],
    device const block_q8_0* Wv    [[buffer(5)]],
    device const float* xq         [[buffer(6)]],
    device const float* xk         [[buffer(7)]],
    device const float* xv         [[buffer(8)]],
    device float* yq               [[buffer(9)]],
    device float* ygate            [[buffer(10)]],
    device float* yr               [[buffer(11)]],
    device float* ysink            [[buffer(12)]],
    device float* yk               [[buffer(13)]],
    device float* yv               [[buffer(14)]],
    constant uint& B               [[buffer(15)]],
    constant uint& K               [[buffer(16)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint grow = (tgid * 2 + sg) * 2;
    device const block_q8_0* W;
    device const float* X;
    device float* Y;
    uint row0, N;
    if (grow < 3072) {
        W = Wq; X = xq; Y = yq; row0 = grow; N = 3072;
    } else if (grow < 6144) {
        W = Wgate; X = xq; Y = ygate; row0 = grow - 3072; N = 3072;
    } else if (grow < 6528) {
        W = Wr; X = xq; Y = yr; row0 = grow - 6144; N = 384;
    } else if (grow < 6552) {
        W = Wsink; X = xq; Y = ysink; row0 = grow - 6528; N = 24;
    } else if (grow < 7576) {
        W = Wk; X = xk; Y = yk; row0 = grow - 6552; N = 1024;
    } else if (grow < 8600) {
        W = Wv; X = xv; Y = yv; row0 = grow - 7576; N = 1024;
    } else {
        return;
    }

    uint nb = K >> 5;
    uint b_lane = lane >> 2;
    uint q_off  = (lane & 3) << 3;

    device const block_q8_0* w0 = W + (ulong)row0 * nb;
    device const block_q8_0* w1 = W + (ulong)(row0 + 1) * nb;

    float a0[8] = {0,0,0,0,0,0,0,0};
    float a1[8] = {0,0,0,0,0,0,0,0};

    for (uint b = b_lane; b < nb; b += 8) {
        uint xoff = (b << 5) + q_off;

        device const block_q8_0* blk0 = w0 + b;
        float d0 = float(blk0->d);
        device const short* sp0 = (device const short*)(blk0->qs + q_off);
        short s00 = sp0[0], s01 = sp0[1], s02 = sp0[2], s03 = sp0[3];
        float4 q00 = float4(float(char(s00&0xFF)), float(char(s00>>8)), float(char(s01&0xFF)), float(char(s01>>8))) * d0;
        float4 q01 = float4(float(char(s02&0xFF)), float(char(s02>>8)), float(char(s03&0xFF)), float(char(s03>>8))) * d0;

        device const block_q8_0* blk1 = w1 + b;
        float d1 = float(blk1->d);
        device const short* sp1 = (device const short*)(blk1->qs + q_off);
        short s10 = sp1[0], s11 = sp1[1], s12 = sp1[2], s13 = sp1[3];
        float4 q10 = float4(float(char(s10&0xFF)), float(char(s10>>8)), float(char(s11&0xFF)), float(char(s11>>8))) * d1;
        float4 q11 = float4(float(char(s12&0xFF)), float(char(s12>>8)), float(char(s13&0xFF)), float(char(s13>>8))) * d1;

        for (uint t = 0; t < B; ++t) {
            device const float* xp = X + (ulong)t * K + xoff;
            float4 x0 = *(device const float4*)(xp);
            float4 x1 = *(device const float4*)(xp + 4);
            a0[t] += dot(x0, q00) + dot(x1, q01);
            a1[t] += dot(x0, q10) + dot(x1, q11);
        }
    }

    for (uint t = 0; t < B; ++t) {
        float v0 = simd_sum(a0[t]);
        float v1 = simd_sum(a1[t]);
        if (lane == 0) {
            Y[(ulong)t * N + row0] = v0;
            Y[(ulong)t * N + row0 + 1] = v1;
        }
    }
}

// ============================================================================
// 21. Spill-Free Unrolled Verify Kernels (exp-11):
//     - q8_0_matmul_qkvgrs_bt4: 6-way fused Q+Gate+R+Sink+K+V for B<=4 (NR=4, BT=4, 1075 TGs!)
//     - q8_0_matmul_bt5: single-pass B=5 (NR=2, 5 explicit scalar regs -> ZERO stack spill!)
//     - q8_0_matmul_qkvgrs_bt5: 6-way fused for B=5 (reads all 6 matrices ONCE, ZERO stack spill!)
// ============================================================================
kernel void q8_0_matmul_qkvgrs_bt4(
    device const block_q8_0* Wq    [[buffer(0)]],
    device const block_q8_0* Wgate [[buffer(1)]],
    device const block_q8_0* Wr    [[buffer(2)]],
    device const block_q8_0* Wsink [[buffer(3)]],
    device const block_q8_0* Wk    [[buffer(4)]],
    device const block_q8_0* Wv    [[buffer(5)]],
    device const float* xq         [[buffer(6)]],
    device const float* xk         [[buffer(7)]],
    device const float* xv         [[buffer(8)]],
    device float* yq               [[buffer(9)]],
    device float* ygate            [[buffer(10)]],
    device float* yr               [[buffer(11)]],
    device float* ysink            [[buffer(12)]],
    device float* yk               [[buffer(13)]],
    device float* yv               [[buffer(14)]],
    constant uint& B               [[buffer(15)]], // 1..=4
    constant uint& K               [[buffer(16)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint grow = (tgid * 2 + sg) * 4;
    device const block_q8_0* W;
    device const float* X;
    device float* Y;
    uint row0, N;
    if (grow < 3072) {
        W = Wq; X = xq; Y = yq; row0 = grow; N = 3072;
    } else if (grow < 6144) {
        W = Wgate; X = xq; Y = ygate; row0 = grow - 3072; N = 3072;
    } else if (grow < 6528) {
        W = Wr; X = xq; Y = yr; row0 = grow - 6144; N = 384;
    } else if (grow < 6552) {
        W = Wsink; X = xq; Y = ysink; row0 = grow - 6528; N = 24;
    } else if (grow < 7576) {
        W = Wk; X = xk; Y = yk; row0 = grow - 6552; N = 1024;
    } else if (grow < 8600) {
        W = Wv; X = xv; Y = yv; row0 = grow - 7576; N = 1024;
    } else {
        return;
    }

    uint nb = K >> 5;
    uint b_lane = lane >> 2;
    uint q_off  = (lane & 3) << 3;

    uint t1 = min(1u, B - 1);
    uint t2 = min(2u, B - 1);
    uint t3 = min(3u, B - 1);

    device const block_q8_0* w0 = W + (ulong)row0 * nb;
    device const block_q8_0* w1 = W + (ulong)(row0 + 1) * nb;
    device const block_q8_0* w2 = W + (ulong)(row0 + 2) * nb;
    device const block_q8_0* w3 = W + (ulong)(row0 + 3) * nb;

    device const float* xp0 = X;
    device const float* xp1 = X + (ulong)t1 * K;
    device const float* xp2 = X + (ulong)t2 * K;
    device const float* xp3 = X + (ulong)t3 * K;

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);

    for (uint b = b_lane; b < nb; b += 8) {
        uint xoff = (b << 5) + q_off;
        float4 x00 = *(device const float4*)(xp0 + xoff), x01 = *(device const float4*)(xp0 + xoff + 4);
        float4 x10 = *(device const float4*)(xp1 + xoff), x11 = *(device const float4*)(xp1 + xoff + 4);
        float4 x20 = *(device const float4*)(xp2 + xoff), x21 = *(device const float4*)(xp2 + xoff + 4);
        float4 x30 = *(device const float4*)(xp3 + xoff), x31 = *(device const float4*)(xp3 + xoff + 4);

        #define ACC4(wptr, avec) { \
            device const block_q8_0* blk = (wptr) + b; \
            float d = float(blk->d); \
            device const short* sp = (device const short*)(blk->qs + q_off); \
            short s0 = sp[0], s1 = sp[1], s2 = sp[2], s3 = sp[3]; \
            float4 q0 = float4(float(char(s0&0xFF)), float(char(s0>>8)), float(char(s1&0xFF)), float(char(s1>>8))); \
            float4 q1 = float4(float(char(s2&0xFF)), float(char(s2>>8)), float(char(s3&0xFF)), float(char(s3>>8))); \
            avec += d * float4(dot(x00,q0)+dot(x01,q1), dot(x10,q0)+dot(x11,q1), dot(x20,q0)+dot(x21,q1), dot(x30,q0)+dot(x31,q1)); \
        }
        ACC4(w0, a0); ACC4(w1, a1); ACC4(w2, a2); ACC4(w3, a3);
        #undef ACC4
    }

    #define STORE4(avec, r) { \
        float v0 = simd_sum(avec.x), v1 = simd_sum(avec.y), v2 = simd_sum(avec.z), v3 = simd_sum(avec.w); \
        if (lane == 0) { \
            Y[r] = v0; \
            if (B > 1) Y[(ulong)1 * N + r] = v1; \
            if (B > 2) Y[(ulong)2 * N + r] = v2; \
            if (B > 3) Y[(ulong)3 * N + r] = v3; \
        } \
    }
    STORE4(a0, row0); STORE4(a1, row0 + 1); STORE4(a2, row0 + 2); STORE4(a3, row0 + 3);
    #undef STORE4
}

// Spill-free unrolled B=5 Q8_0 matmul (NR=4 rows x 5 tokens = 20 float regs -> reads weights ONCE!)
// NSG=2 -> 8 output rows per TG. Dispatch: grid = ((N + 7) / 8, 1, 1), tg = (64, 1, 1)
kernel void q8_0_matmul_bt5(
    device const block_q8_0* W [[buffer(0)]],
    device const float* X      [[buffer(1)]], // [5, K]
    device float* Y            [[buffer(2)]], // [5, N]
    constant uint& N           [[buffer(3)]],
    constant uint& K           [[buffer(4)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 2 + sg) * 4;
    if (row0 >= N) return;
    uint r1 = min(row0 + 1, N - 1);
    uint r2 = min(row0 + 2, N - 1);
    uint r3 = min(row0 + 3, N - 1);

    uint nb = K >> 5;
    uint b_lane = lane >> 2;
    uint q_off  = (lane & 3) << 3;

    device const block_q8_0* w0 = W + (ulong)row0 * nb;
    device const block_q8_0* w1 = W + (ulong)r1 * nb;
    device const block_q8_0* w2 = W + (ulong)r2 * nb;
    device const block_q8_0* w3 = W + (ulong)r3 * nb;

    device const float* xp0 = X;
    device const float* xp1 = X + (ulong)1 * K;
    device const float* xp2 = X + (ulong)2 * K;
    device const float* xp3 = X + (ulong)3 * K;
    device const float* xp4 = X + (ulong)4 * K;

    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    float  b0 = 0, b1 = 0, b2 = 0, b3 = 0;

    for (uint b = b_lane; b < nb; b += 8) {
        uint xoff = (b << 5) + q_off;
        float4 x00 = *(device const float4*)(xp0 + xoff), x01 = *(device const float4*)(xp0 + xoff + 4);
        float4 x10 = *(device const float4*)(xp1 + xoff), x11 = *(device const float4*)(xp1 + xoff + 4);
        float4 x20 = *(device const float4*)(xp2 + xoff), x21 = *(device const float4*)(xp2 + xoff + 4);
        float4 x30 = *(device const float4*)(xp3 + xoff), x31 = *(device const float4*)(xp3 + xoff + 4);
        float4 x40 = *(device const float4*)(xp4 + xoff), x41 = *(device const float4*)(xp4 + xoff + 4);

        #define ACC5(wptr, av, bv) { \
            device const block_q8_0* blk = (wptr) + b; \
            float d = float(blk->d); \
            device const short* sp = (device const short*)(blk->qs + q_off); \
            short s0 = sp[0], s1 = sp[1], s2 = sp[2], s3 = sp[3]; \
            float4 q0 = float4(float(char(s0&0xFF)), float(char(s0>>8)), float(char(s1&0xFF)), float(char(s1>>8))); \
            float4 q1 = float4(float(char(s2&0xFF)), float(char(s2>>8)), float(char(s3&0xFF)), float(char(s3>>8))); \
            av += d * float4(dot(x00,q0)+dot(x01,q1), dot(x10,q0)+dot(x11,q1), dot(x20,q0)+dot(x21,q1), dot(x30,q0)+dot(x31,q1)); \
            bv += d * (dot(x40,q0)+dot(x41,q1)); \
        }
        ACC5(w0, a0, b0); ACC5(w1, a1, b1); ACC5(w2, a2, b2); ACC5(w3, a3, b3);
        #undef ACC5
    }

    #define STORE5(av, bv, r) { \
        float v0 = simd_sum(av.x), v1 = simd_sum(av.y), v2 = simd_sum(av.z), v3 = simd_sum(av.w), v4 = simd_sum(bv); \
        if (lane == 0 && (r) < N) { \
            Y[(ulong)0 * N + (r)] = v0; \
            Y[(ulong)1 * N + (r)] = v1; \
            Y[(ulong)2 * N + (r)] = v2; \
            Y[(ulong)3 * N + (r)] = v3; \
            Y[(ulong)4 * N + (r)] = v4; \
        } \
    }
    STORE5(a0, b0, row0); STORE5(a1, b1, row0 + 1); STORE5(a2, b2, row0 + 2); STORE5(a3, b3, row0 + 3);
    #undef STORE5
}


// Spill-free 6-way fused Q+Gate+R+Sink+K+V for B=5 (1075 TGs, reads ALL 6 matrices ONCE!)
kernel void q8_0_matmul_qkvgrs_bt5(
    device const block_q8_0* Wq    [[buffer(0)]],
    device const block_q8_0* Wgate [[buffer(1)]],
    device const block_q8_0* Wr    [[buffer(2)]],
    device const block_q8_0* Wsink [[buffer(3)]],
    device const block_q8_0* Wk    [[buffer(4)]],
    device const block_q8_0* Wv    [[buffer(5)]],
    device const float* xq         [[buffer(6)]],
    device const float* xk         [[buffer(7)]],
    device const float* xv         [[buffer(8)]],
    device float* yq               [[buffer(9)]],
    device float* ygate            [[buffer(10)]],
    device float* yr               [[buffer(11)]],
    device float* ysink            [[buffer(12)]],
    device float* yk               [[buffer(13)]],
    device float* yv               [[buffer(14)]],
    constant uint& K               [[buffer(15)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint grow = (tgid * 2 + sg) * 4;
    device const block_q8_0* W;
    device const float* X;
    device float* Y;
    uint row0, N;
    if (grow < 3072) {
        W = Wq; X = xq; Y = yq; row0 = grow; N = 3072;
    } else if (grow < 6144) {
        W = Wgate; X = xq; Y = ygate; row0 = grow - 3072; N = 3072;
    } else if (grow < 6528) {
        W = Wr; X = xq; Y = yr; row0 = grow - 6144; N = 384;
    } else if (grow < 6552) {
        W = Wsink; X = xq; Y = ysink; row0 = grow - 6528; N = 24;
    } else if (grow < 7576) {
        W = Wk; X = xk; Y = yk; row0 = grow - 6552; N = 1024;
    } else if (grow < 8600) {
        W = Wv; X = xv; Y = yv; row0 = grow - 7576; N = 1024;
    } else {
        return;
    }

    uint nb = K >> 5;
    uint b_lane = lane >> 2;
    uint q_off  = (lane & 3) << 3;

    device const block_q8_0* w0 = W + (ulong)row0 * nb;
    device const block_q8_0* w1 = W + (ulong)(row0 + 1) * nb;
    device const block_q8_0* w2 = W + (ulong)(row0 + 2) * nb;
    device const block_q8_0* w3 = W + (ulong)(row0 + 3) * nb;

    device const float* xp0 = X;
    device const float* xp1 = X + (ulong)1 * K;
    device const float* xp2 = X + (ulong)2 * K;
    device const float* xp3 = X + (ulong)3 * K;
    device const float* xp4 = X + (ulong)4 * K;

    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    float  b0 = 0, b1 = 0, b2 = 0, b3 = 0;

    for (uint b = b_lane; b < nb; b += 8) {
        uint xoff = (b << 5) + q_off;
        float4 x00 = *(device const float4*)(xp0 + xoff), x01 = *(device const float4*)(xp0 + xoff + 4);
        float4 x10 = *(device const float4*)(xp1 + xoff), x11 = *(device const float4*)(xp1 + xoff + 4);
        float4 x20 = *(device const float4*)(xp2 + xoff), x21 = *(device const float4*)(xp2 + xoff + 4);
        float4 x30 = *(device const float4*)(xp3 + xoff), x31 = *(device const float4*)(xp3 + xoff + 4);
        float4 x40 = *(device const float4*)(xp4 + xoff), x41 = *(device const float4*)(xp4 + xoff + 4);

        #define ACC5(wptr, av, bv) { \
            device const block_q8_0* blk = (wptr) + b; \
            float d = float(blk->d); \
            device const short* sp = (device const short*)(blk->qs + q_off); \
            short s0 = sp[0], s1 = sp[1], s2 = sp[2], s3 = sp[3]; \
            float4 q0 = float4(float(char(s0&0xFF)), float(char(s0>>8)), float(char(s1&0xFF)), float(char(s1>>8))); \
            float4 q1 = float4(float(char(s2&0xFF)), float(char(s2>>8)), float(char(s3&0xFF)), float(char(s3>>8))); \
            av += d * float4(dot(x00,q0)+dot(x01,q1), dot(x10,q0)+dot(x11,q1), dot(x20,q0)+dot(x21,q1), dot(x30,q0)+dot(x31,q1)); \
            bv += d * (dot(x40,q0)+dot(x41,q1)); \
        }
        ACC5(w0, a0, b0); ACC5(w1, a1, b1); ACC5(w2, a2, b2); ACC5(w3, a3, b3);
        #undef ACC5
    }

    #define STORE5(av, bv, r) { \
        float v0 = simd_sum(av.x), v1 = simd_sum(av.y), v2 = simd_sum(av.z), v3 = simd_sum(av.w), v4 = simd_sum(bv); \
        if (lane == 0) { \
            Y[(ulong)0 * N + (r)] = v0; \
            Y[(ulong)1 * N + (r)] = v1; \
            Y[(ulong)2 * N + (r)] = v2; \
            Y[(ulong)3 * N + (r)] = v3; \
            Y[(ulong)4 * N + (r)] = v4; \
        } \
    }
    STORE5(a0, b0, row0); STORE5(a1, b1, row0 + 1); STORE5(a2, b2, row0 + 2); STORE5(a3, b3, row0 + 3);
    #undef STORE5
}

// ============================================================================
// 22. exp-16: simdgroup_half8x8 MMA Prefill GEMM + Grouped MoE MMA Kernels!
// ============================================================================
// Dense Q8_0 MMA GEMM: Y[B, N] = X[B, K] @ W[N, K]^T
// Tile: BM=32, BN=32, BK=32; 4 simdgroups (128 threads), 2x2 simdgroup_float8x8 accumulators.
// Dispatch: grid = ((N + 31) / 32, (B + 31) / 32, 1), tg = (128, 1, 1)
kernel void q8_0_matmul_mma(
    device const block_q8_0* W [[buffer(0)]],
    device const float* X      [[buffer(1)]], // [B, K]
    device float* Y            [[buffer(2)]], // [B, N]
    constant uint& B           [[buffer(3)]],
    constant uint& N           [[buffer(4)]],
    constant uint& K           [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]]
) {
    uint n0 = tgid.x * 32;
    uint b0 = tgid.y * 32;
    if (n0 >= N || b0 >= B) return;

    threadgroup half sa[32 * 32];
    threadgroup half sb[32 * 32];
    threadgroup float sc[32 * 32];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint nb = K >> 5;
    uint r_load = tid >> 2;        // 0..31
    uint c_load = (tid & 3) << 3;  // 0, 8, 16, 24
    uint sg_m = sg >> 1;           // 0..1
    uint sg_n = sg & 1;            // 0..1

    uint row_x = b0 + r_load;
    uint row_w = n0 + r_load;
    bool valid_x = row_x < B;
    bool valid_w = row_w < N;
    device const float* xp = valid_x ? (X + (ulong)row_x * K) : X;
    device const block_q8_0* wp = valid_w ? (W + (ulong)row_w * nb) : W;

    for (uint kb = 0; kb < nb; ++kb) {
        // Load 8 floats of X -> sa[r_load, c_load..+8]
        uint xoff = (kb << 5) + c_load;
        if (valid_x) {
            float4 v0 = *(device const float4*)(xp + xoff);
            float4 v1 = *(device const float4*)(xp + xoff + 4);
            threadgroup half* dst = sa + r_load * 32 + c_load;
            dst[0] = half(v0.x); dst[1] = half(v0.y); dst[2] = half(v0.z); dst[3] = half(v0.w);
            dst[4] = half(v1.x); dst[5] = half(v1.y); dst[6] = half(v1.z); dst[7] = half(v1.w);
        } else {
            threadgroup half* dst = sa + r_load * 32 + c_load;
            for (uint i = 0; i < 8; ++i) dst[i] = half(0.0f);
        }

        // Dequantize 8 Q8_0 weights -> sb[r_load, c_load..+8]
        if (valid_w) {
            device const block_q8_0* blk = wp + kb;
            half d = blk->d;
            device const short* sp = (device const short*)(blk->qs + c_load);
            short s0 = sp[0], s1 = sp[1], s2 = sp[2], s3 = sp[3];
            threadgroup half* dst = sb + r_load * 32 + c_load;
            dst[0] = half(char(s0 & 0xFF)) * d; dst[1] = half(char(s0 >> 8)) * d;
            dst[2] = half(char(s1 & 0xFF)) * d; dst[3] = half(char(s1 >> 8)) * d;
            dst[4] = half(char(s2 & 0xFF)) * d; dst[5] = half(char(s2 >> 8)) * d;
            dst[6] = half(char(s3 & 0xFF)) * d; dst[7] = half(char(s3 >> 8)) * d;
        } else {
            threadgroup half* dst = sb + r_load * 32 + c_load;
            for (uint i = 0; i < 8; ++i) dst[i] = half(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, sa + (sg_m * 16) * 32 + kk, 32, ulong2(0, 0), false);
            simdgroup_load(ma1, sa + (sg_m * 16 + 8) * 32 + kk, 32, ulong2(0, 0), false);
            simdgroup_load(mb0, sb + (sg_n * 16) * 32 + kk, 32, ulong2(0, 0), true);
            simdgroup_load(mb1, sb + (sg_n * 16 + 8) * 32 + kk, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
            simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
            simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
            simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, sc + (sg_m * 16) * 32 + (sg_n * 16), 32);
    simdgroup_store(acc01, sc + (sg_m * 16) * 32 + (sg_n * 16 + 8), 32);
    simdgroup_store(acc10, sc + (sg_m * 16 + 8) * 32 + (sg_n * 16), 32);
    simdgroup_store(acc11, sc + (sg_m * 16 + 8) * 32 + (sg_n * 16 + 8), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_x) {
        device float* yp = Y + (ulong)row_x * N + n0 + c_load;
        threadgroup const float* src = sc + r_load * 32 + c_load;
        for (uint i = 0; i < 8; ++i) {
            if (n0 + c_load + i < N) yp[i] = src[i];
        }
    }
}

// Tiled F32 MMA GEMM (pre-M5 fallback): Y[B, N] = X[B, K] @ W[N, K]^T
// Full FP32 simdgroup_float8x8 operands (lossless router precision).
// Tile: 32x32x32, 4 simdgroups (128 threads). Dispatch: grid = ((N+31)/32, (B+31)/32, 1), tg = (128, 1, 1)
kernel void f32_matmul_mma(
    device const float* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint& B      [[buffer(3)]],
    constant uint& N      [[buffer(4)]],
    constant uint& K      [[buffer(5)]],
    uint2 tgid            [[threadgroup_position_in_grid]],
    uint tid              [[thread_index_in_threadgroup]],
    uint sg               [[simdgroup_index_in_threadgroup]]
) {
    uint n0 = tgid.x * 32u;
    uint b0 = tgid.y * 32u;
    if (n0 >= N || b0 >= B) return;

    threadgroup float sa[32 * 32];
    threadgroup float sb[32 * 32];
    threadgroup float sc[32 * 32];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint nb = K >> 5;
    uint r_load = tid >> 2;
    uint c_load = (tid & 3u) << 3;
    uint sg_m = sg >> 1;
    uint sg_n = sg & 1u;

    uint row_x = b0 + r_load;
    uint row_w = n0 + r_load;
    bool valid_x = row_x < B;
    bool valid_w = row_w < N;
    device const float* xp = valid_x ? (X + (ulong)row_x * K) : X;
    device const float* wp = valid_w ? (W + (ulong)row_w * K) : W;

    for (uint kb = 0; kb < nb; ++kb) {
        uint koff = (kb << 5) + c_load;
        threadgroup float* dsta = sa + r_load * 32u + c_load;
        threadgroup float* dstb = sb + r_load * 32u + c_load;
        if (valid_x) {
            *(threadgroup float4*)(dsta)     = *(device const float4*)(xp + koff);
            *(threadgroup float4*)(dsta + 4) = *(device const float4*)(xp + koff + 4);
        } else {
            *(threadgroup float4*)(dsta)     = float4(0.0f);
            *(threadgroup float4*)(dsta + 4) = float4(0.0f);
        }
        if (valid_w) {
            *(threadgroup float4*)(dstb)     = *(device const float4*)(wp + koff);
            *(threadgroup float4*)(dstb + 4) = *(device const float4*)(wp + koff + 4);
        } else {
            *(threadgroup float4*)(dstb)     = float4(0.0f);
            *(threadgroup float4*)(dstb + 4) = float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, sa + (sg_m * 16) * 32 + kk, 32, ulong2(0, 0), false);
            simdgroup_load(ma1, sa + (sg_m * 16 + 8) * 32 + kk, 32, ulong2(0, 0), false);
            simdgroup_load(mb0, sb + (sg_n * 16) * 32 + kk, 32, ulong2(0, 0), true);
            simdgroup_load(mb1, sb + (sg_n * 16 + 8) * 32 + kk, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
            simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
            simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
            simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, sc + (sg_m * 16) * 32 + (sg_n * 16), 32);
    simdgroup_store(acc01, sc + (sg_m * 16) * 32 + (sg_n * 16 + 8), 32);
    simdgroup_store(acc10, sc + (sg_m * 16 + 8) * 32 + (sg_n * 16), 32);
    simdgroup_store(acc11, sc + (sg_m * 16 + 8) * 32 + (sg_n * 16 + 8), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_x) {
        device float* yp = Y + (ulong)row_x * N + n0 + c_load;
        threadgroup const float* src = sc + r_load * 32u + c_load;
        for (uint i = 0; i < 8; ++i) {
            if (n0 + c_load + i < N) yp[i] = src[i];
        }
    }
}

// Tiled F16 MMA GEMM (pre-M5 fallback): Y[B, N] = X[B, K] @ W_f16[N, K]^T
// Tile: 32x32x32, 4 simdgroups (128 threads). Dispatch: grid = ((N+31)/32, (B+31)/32, 1), tg = (128, 1, 1)
kernel void f16_matmul_mma(
    device const half* W  [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint& B      [[buffer(3)]],
    constant uint& N      [[buffer(4)]],
    constant uint& K      [[buffer(5)]],
    uint2 tgid            [[threadgroup_position_in_grid]],
    uint tid              [[thread_index_in_threadgroup]],
    uint sg               [[simdgroup_index_in_threadgroup]]
) {
    uint n0 = tgid.x * 32u;
    uint b0 = tgid.y * 32u;
    if (n0 >= N || b0 >= B) return;

    threadgroup half sa[32 * 32];
    threadgroup half sb[32 * 32];
    threadgroup float sc[32 * 32];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint nb = K >> 5;
    uint r_load = tid >> 2;
    uint c_load = (tid & 3u) << 3;
    uint sg_m = sg >> 1;
    uint sg_n = sg & 1u;

    uint row_x = b0 + r_load;
    uint row_w = n0 + r_load;
    bool valid_x = row_x < B;
    bool valid_w = row_w < N;
    device const float* xp = valid_x ? (X + (ulong)row_x * K) : X;
    device const half* wp = valid_w ? (W + (ulong)row_w * K) : W;

    for (uint kb = 0; kb < nb; ++kb) {
        uint koff = (kb << 5) + c_load;
        threadgroup half* dsta = sa + r_load * 32u + c_load;
        threadgroup half* dstb = sb + r_load * 32u + c_load;
        if (valid_x) {
            float4 v0 = *(device const float4*)(xp + koff);
            float4 v1 = *(device const float4*)(xp + koff + 4);
            *(threadgroup half4*)(dsta)     = half4(v0);
            *(threadgroup half4*)(dsta + 4) = half4(v1);
        } else {
            *(threadgroup half4*)(dsta)     = half4(0.0h);
            *(threadgroup half4*)(dsta + 4) = half4(0.0h);
        }
        if (valid_w) {
            *(threadgroup half4*)(dstb)     = *(device const half4*)(wp + koff);
            *(threadgroup half4*)(dstb + 4) = *(device const half4*)(wp + koff + 4);
        } else {
            *(threadgroup half4*)(dstb)     = half4(0.0h);
            *(threadgroup half4*)(dstb + 4) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, sa + (sg_m * 16) * 32 + kk, 32, ulong2(0, 0), false);
            simdgroup_load(ma1, sa + (sg_m * 16 + 8) * 32 + kk, 32, ulong2(0, 0), false);
            simdgroup_load(mb0, sb + (sg_n * 16) * 32 + kk, 32, ulong2(0, 0), true);
            simdgroup_load(mb1, sb + (sg_n * 16 + 8) * 32 + kk, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
            simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
            simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
            simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, sc + (sg_m * 16) * 32 + (sg_n * 16), 32);
    simdgroup_store(acc01, sc + (sg_m * 16) * 32 + (sg_n * 16 + 8), 32);
    simdgroup_store(acc10, sc + (sg_m * 16 + 8) * 32 + (sg_n * 16), 32);
    simdgroup_store(acc11, sc + (sg_m * 16 + 8) * 32 + (sg_n * 16 + 8), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_x) {
        device float* yp = Y + (ulong)row_x * N + n0 + c_load;
        threadgroup const float* src = sc + r_load * 32u + c_load;
        for (uint i = 0; i < 8; ++i) {
            if (n0 + c_load + i < N) yp[i] = src[i];
        }
    }
}

// Tiled Fused Loop Gate Apply (pre-M5 fallback): K = 64 (2 tiles of 32)
// f = st @ w_forget^T, ga = st @ w_gain^T, out = (1 - tanh(f)) * h + tanh(ga) * msg
// Dispatch: grid = ((dim+31)/32, (B+31)/32, 1), tg = (128, 1, 1)
kernel void loop_gate_apply_mma_f16(
    device const float* h       [[buffer(0)]], // [B, D]
    device const float* msg     [[buffer(1)]], // [B, D]
    device const float* st      [[buffer(2)]], // [B, 64]
    device const half* w_forget [[buffer(3)]], // [D, 64]
    device const half* w_gain   [[buffer(4)]], // [D, 64]
    device float* out           [[buffer(5)]], // [B, D]
    constant uint& B            [[buffer(6)]],
    constant uint& dim          [[buffer(7)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]]
) {
    uint n0 = tgid.x * 32u;
    uint b0 = tgid.y * 32u;
    if (n0 >= dim || b0 >= B) return;

    threadgroup half sa[32 * 32];
    threadgroup half sbf[32 * 32];
    threadgroup half sbg[32 * 32];
    threadgroup float scf[32 * 32];
    threadgroup float scg[32 * 32];

    simdgroup_float8x8 f00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 f01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 f10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 f11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r_load = tid >> 2;
    uint c_load = (tid & 3u) << 3;
    uint sg_m = sg >> 1;
    uint sg_n = sg & 1u;

    uint row_x = b0 + r_load;
    uint row_w = n0 + r_load;
    bool valid_x = row_x < B;
    bool valid_w = row_w < dim;
    device const float* xp = valid_x ? (st + (ulong)row_x * 64u) : st;
    device const half* wfp = valid_w ? (w_forget + (ulong)row_w * 64u) : w_forget;
    device const half* wgp = valid_w ? (w_gain + (ulong)row_w * 64u) : w_gain;

    for (uint kb = 0; kb < 2u; ++kb) {
        uint koff = (kb << 5) + c_load;
        threadgroup half* dsta  = sa  + r_load * 32u + c_load;
        threadgroup half* dstbf = sbf + r_load * 32u + c_load;
        threadgroup half* dstbg = sbg + r_load * 32u + c_load;
        if (valid_x) {
            float4 v0 = *(device const float4*)(xp + koff);
            float4 v1 = *(device const float4*)(xp + koff + 4);
            *(threadgroup half4*)(dsta)     = half4(v0);
            *(threadgroup half4*)(dsta + 4) = half4(v1);
        } else {
            *(threadgroup half4*)(dsta)     = half4(0.0h);
            *(threadgroup half4*)(dsta + 4) = half4(0.0h);
        }
        if (valid_w) {
            *(threadgroup half4*)(dstbf)     = *(device const half4*)(wfp + koff);
            *(threadgroup half4*)(dstbf + 4) = *(device const half4*)(wfp + koff + 4);
            *(threadgroup half4*)(dstbg)     = *(device const half4*)(wgp + koff);
            *(threadgroup half4*)(dstbg + 4) = *(device const half4*)(wgp + koff + 4);
        } else {
            *(threadgroup half4*)(dstbf)     = half4(0.0h);
            *(threadgroup half4*)(dstbf + 4) = half4(0.0h);
            *(threadgroup half4*)(dstbg)     = half4(0.0h);
            *(threadgroup half4*)(dstbg + 4) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 ma0, ma1, mbf0, mbf1, mbg0, mbg1;
            simdgroup_load(ma0,  sa  + (sg_m * 16) * 32 + kk, 32, ulong2(0, 0), false);
            simdgroup_load(ma1,  sa  + (sg_m * 16 + 8) * 32 + kk, 32, ulong2(0, 0), false);
            simdgroup_load(mbf0, sbf + (sg_n * 16) * 32 + kk, 32, ulong2(0, 0), true);
            simdgroup_load(mbf1, sbf + (sg_n * 16 + 8) * 32 + kk, 32, ulong2(0, 0), true);
            simdgroup_load(mbg0, sbg + (sg_n * 16) * 32 + kk, 32, ulong2(0, 0), true);
            simdgroup_load(mbg1, sbg + (sg_n * 16 + 8) * 32 + kk, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(f00, ma0, mbf0, f00);
            simdgroup_multiply_accumulate(f01, ma0, mbf1, f01);
            simdgroup_multiply_accumulate(f10, ma1, mbf0, f10);
            simdgroup_multiply_accumulate(f11, ma1, mbf1, f11);
            simdgroup_multiply_accumulate(g00, ma0, mbg0, g00);
            simdgroup_multiply_accumulate(g01, ma0, mbg1, g01);
            simdgroup_multiply_accumulate(g10, ma1, mbg0, g10);
            simdgroup_multiply_accumulate(g11, ma1, mbg1, g11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(f00, scf + (sg_m * 16) * 32 + (sg_n * 16), 32);
    simdgroup_store(f01, scf + (sg_m * 16) * 32 + (sg_n * 16 + 8), 32);
    simdgroup_store(f10, scf + (sg_m * 16 + 8) * 32 + (sg_n * 16), 32);
    simdgroup_store(f11, scf + (sg_m * 16 + 8) * 32 + (sg_n * 16 + 8), 32);
    simdgroup_store(g00, scg + (sg_m * 16) * 32 + (sg_n * 16), 32);
    simdgroup_store(g01, scg + (sg_m * 16) * 32 + (sg_n * 16 + 8), 32);
    simdgroup_store(g10, scg + (sg_m * 16 + 8) * 32 + (sg_n * 16), 32);
    simdgroup_store(g11, scg + (sg_m * 16 + 8) * 32 + (sg_n * 16 + 8), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_x) {
        ulong row_off = (ulong)row_x * dim + n0 + c_load;
        threadgroup const float* sf = scf + r_load * 32u + c_load;
        threadgroup const float* sg_p = scg + r_load * 32u + c_load;
        for (uint i = 0; i < 8; ++i) {
            if (n0 + c_load + i < dim) {
                ulong off = row_off + i;
                out[off] = (1.0f - tanh(sf[i])) * h[off] + tanh(sg_p[i]) * msg[off];
            }
        }
    }
}

// Grouped MoE Gate+Up+SiTU with simdgroup_half8x8 MMA!
// Reads each active expert's W_gu ONCE per 32 routed tokens (8x less weight traffic than BT=4!)
// Dispatch: grid = ((inter + 31) / 32, 128, 1), tg = (128, 1, 1)
kernel void moe_gate_up_situ_mma(
    device const block_q8_0* W_gu  [[buffer(0)]],
    device const float* X          [[buffer(1)]], // [B, K]
    device const uint* exp_counts  [[buffer(2)]], // [128]
    device const uint* exp_offsets [[buffer(3)]], // [128]
    device const uint* s_tokens    [[buffer(4)]], // [B*8]
    device const uint* s_kslots    [[buffer(5)]], // [B*8]
    device float* act              [[buffer(6)]], // [B, 8, inter]
    constant uint& inter           [[buffer(7)]],
    constant uint& K               [[buffer(8)]],
    constant float& gate_cap       [[buffer(9)]],
    constant float& up_cap         [[buffer(10)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]]
) {
    uint expert = tgid.y;
    uint cnt = exp_counts[expert];
    if (cnt == 0) return;

    uint n0 = tgid.x * 32;
    if (n0 >= inter) return;

    threadgroup half sa[32 * 32];
    threadgroup half sbg[32 * 32];
    threadgroup half sbu[32 * 32];
    threadgroup float scg[32 * 32];
    threadgroup float scu[32 * 32];

    uint nb = K >> 5;
    uint off = exp_offsets[expert];
    uint r_load = tid >> 2;
    uint c_load = (tid & 3) << 3;
    uint sg_m = sg >> 1;
    uint sg_n = sg & 1;

    uint row_w = n0 + r_load;
    bool valid_w = row_w < inter;
    ulong exp_base = (ulong)expert * (2 * inter) * nb;
    device const block_q8_0* wg = valid_w ? (W_gu + exp_base + (ulong)row_w * nb) : W_gu;
    device const block_q8_0* wu = valid_w ? (W_gu + exp_base + (ulong)(row_w + inter) * nb) : W_gu;

    for (uint c0 = 0; c0 < cnt; c0 += 32) {
        uint n_cur = min(32u, cnt - c0);
        bool valid_x = r_load < n_cur;
        uint tok = valid_x ? s_tokens[off + c0 + r_load] : 0;
        uint ks  = valid_x ? s_kslots[off + c0 + r_load] : 0;
        device const float* xp = X + (ulong)tok * K;

        simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint kb = 0; kb < nb; ++kb) {
            uint xoff = (kb << 5) + c_load;
            threadgroup half* da = sa + r_load * 32 + c_load;
            if (valid_x) {
                float4 v0 = *(device const float4*)(xp + xoff);
                float4 v1 = *(device const float4*)(xp + xoff + 4);
                da[0] = half(v0.x); da[1] = half(v0.y); da[2] = half(v0.z); da[3] = half(v0.w);
                da[4] = half(v1.x); da[5] = half(v1.y); da[6] = half(v1.z); da[7] = half(v1.w);
            } else {
                for (uint i = 0; i < 8; ++i) da[i] = half(0.0f);
            }

            threadgroup half* dg = sbg + r_load * 32 + c_load;
            threadgroup half* du = sbu + r_load * 32 + c_load;
            if (valid_w) {
                device const block_q8_0* bg = wg + kb;
                half dg_s = bg->d;
                device const short* sg_p = (device const short*)(bg->qs + c_load);
                short s0 = sg_p[0], s1 = sg_p[1], s2 = sg_p[2], s3 = sg_p[3];
                dg[0] = half(char(s0 & 0xFF)) * dg_s; dg[1] = half(char(s0 >> 8)) * dg_s;
                dg[2] = half(char(s1 & 0xFF)) * dg_s; dg[3] = half(char(s1 >> 8)) * dg_s;
                dg[4] = half(char(s2 & 0xFF)) * dg_s; dg[5] = half(char(s2 >> 8)) * dg_s;
                dg[6] = half(char(s3 & 0xFF)) * dg_s; dg[7] = half(char(s3 >> 8)) * dg_s;

                device const block_q8_0* bu = wu + kb;
                half du_s = bu->d;
                device const short* su_p = (device const short*)(bu->qs + c_load);
                short t0 = su_p[0], t1 = su_p[1], t2 = su_p[2], t3 = su_p[3];
                du[0] = half(char(t0 & 0xFF)) * du_s; du[1] = half(char(t0 >> 8)) * du_s;
                du[2] = half(char(t1 & 0xFF)) * du_s; du[3] = half(char(t1 >> 8)) * du_s;
                du[4] = half(char(t2 & 0xFF)) * du_s; du[5] = half(char(t2 >> 8)) * du_s;
                du[6] = half(char(t3 & 0xFF)) * du_s; du[7] = half(char(t3 >> 8)) * du_s;
            } else {
                for (uint i = 0; i < 8; ++i) { dg[i] = half(0.0f); du[i] = half(0.0f); }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 ma0, ma1, mg0, mg1, mu0, mu1;
                simdgroup_load(ma0, sa + (sg_m * 16) * 32 + kk, 32, ulong2(0, 0), false);
                simdgroup_load(ma1, sa + (sg_m * 16 + 8) * 32 + kk, 32, ulong2(0, 0), false);
                simdgroup_load(mg0, sbg + (sg_n * 16) * 32 + kk, 32, ulong2(0, 0), true);
                simdgroup_load(mg1, sbg + (sg_n * 16 + 8) * 32 + kk, 32, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(g00, ma0, mg0, g00);
                simdgroup_multiply_accumulate(g01, ma0, mg1, g01);
                simdgroup_multiply_accumulate(g10, ma1, mg0, g10);
                simdgroup_multiply_accumulate(g11, ma1, mg1, g11);
                simdgroup_load(mu0, sbu + (sg_n * 16) * 32 + kk, 32, ulong2(0, 0), true);
                simdgroup_load(mu1, sbu + (sg_n * 16 + 8) * 32 + kk, 32, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(u00, ma0, mu0, u00);
                simdgroup_multiply_accumulate(u01, ma0, mu1, u01);
                simdgroup_multiply_accumulate(u10, ma1, mu0, u10);
                simdgroup_multiply_accumulate(u11, ma1, mu1, u11);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(g00, scg + (sg_m * 16) * 32 + (sg_n * 16), 32);
        simdgroup_store(g01, scg + (sg_m * 16) * 32 + (sg_n * 16 + 8), 32);
        simdgroup_store(g10, scg + (sg_m * 16 + 8) * 32 + (sg_n * 16), 32);
        simdgroup_store(g11, scg + (sg_m * 16 + 8) * 32 + (sg_n * 16 + 8), 32);
        simdgroup_store(u00, scu + (sg_m * 16) * 32 + (sg_n * 16), 32);
        simdgroup_store(u01, scu + (sg_m * 16) * 32 + (sg_n * 16 + 8), 32);
        simdgroup_store(u10, scu + (sg_m * 16 + 8) * 32 + (sg_n * 16), 32);
        simdgroup_store(u11, scu + (sg_m * 16 + 8) * 32 + (sg_n * 16 + 8), 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_x) {
            device float* dst = act + ((ulong)tok * 8 + ks) * inter + n0 + c_load;
            threadgroup const float* pg = scg + r_load * 32 + c_load;
            threadgroup const float* pu = scu + r_load * 32 + c_load;
            for (uint i = 0; i < 8; ++i) {
                if (n0 + c_load + i < inter) {
                    float gv = pg[i];
                    float uv = pu[i];
                    float sgv = 1.0f / (1.0f + exp(-gv));
                    dst[i] = (tanh(gv / gate_cap) * gate_cap * sgv) * (tanh(uv / up_cap) * up_cap);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Grouped MoE Down with simdgroup_half8x8 MMA!
// Reads each active expert's W_down ONCE per 32 routed tokens.
// Dispatch: grid = ((D + 31) / 32, 128, 1), tg = (128, 1, 1)
kernel void moe_down_mma(
    device const block_q8_0* W_down [[buffer(0)]],
    device const float* act         [[buffer(1)]], // [B, 8, inter]
    device const uint* exp_counts   [[buffer(2)]], // [128]
    device const uint* exp_offsets  [[buffer(3)]], // [128]
    device const uint* s_tokens     [[buffer(4)]], // [B*8]
    device const uint* s_kslots     [[buffer(5)]], // [B*8]
    device const float* s_weights   [[buffer(6)]], // [B*8]
    device float* partials          [[buffer(7)]], // [B, 8, D]
    constant uint& D                [[buffer(8)]],
    constant uint& inter            [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]]
) {
    uint expert = tgid.y;
    uint cnt = exp_counts[expert];
    if (cnt == 0) return;

    uint n0 = tgid.x * 32;
    if (n0 >= D) return;

    threadgroup half sa[32 * 32];
    threadgroup half sb[32 * 32];
    threadgroup float sc[32 * 32];

    uint nb = inter >> 5;
    uint off = exp_offsets[expert];
    uint r_load = tid >> 2;
    uint c_load = (tid & 3) << 3;
    uint sg_m = sg >> 1;
    uint sg_n = sg & 1;

    uint row_w = n0 + r_load;
    bool valid_w = row_w < D;
    ulong ebase = (ulong)expert * D * nb;
    device const block_q8_0* wp = valid_w ? (W_down + ebase + (ulong)row_w * nb) : W_down;

    for (uint c0 = 0; c0 < cnt; c0 += 32) {
        uint n_cur = min(32u, cnt - c0);
        bool valid_x = r_load < n_cur;
        uint tok = valid_x ? s_tokens[off + c0 + r_load] : 0;
        uint ks  = valid_x ? s_kslots[off + c0 + r_load] : 0;
        float wt = valid_x ? s_weights[off + c0 + r_load] : 0.0f;
        device const float* ap = act + ((ulong)tok * 8 + ks) * inter;

        simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint kb = 0; kb < nb; ++kb) {
            uint xoff = (kb << 5) + c_load;
            threadgroup half* da = sa + r_load * 32 + c_load;
            if (valid_x) {
                float4 v0 = *(device const float4*)(ap + xoff);
                float4 v1 = *(device const float4*)(ap + xoff + 4);
                da[0] = half(v0.x); da[1] = half(v0.y); da[2] = half(v0.z); da[3] = half(v0.w);
                da[4] = half(v1.x); da[5] = half(v1.y); da[6] = half(v1.z); da[7] = half(v1.w);
            } else {
                for (uint i = 0; i < 8; ++i) da[i] = half(0.0f);
            }

            threadgroup half* db = sb + r_load * 32 + c_load;
            if (valid_w) {
                device const block_q8_0* blk = wp + kb;
                half d = blk->d;
                device const short* sp = (device const short*)(blk->qs + c_load);
                short s0 = sp[0], s1 = sp[1], s2 = sp[2], s3 = sp[3];
                db[0] = half(char(s0 & 0xFF)) * d; db[1] = half(char(s0 >> 8)) * d;
                db[2] = half(char(s1 & 0xFF)) * d; db[3] = half(char(s1 >> 8)) * d;
                db[4] = half(char(s2 & 0xFF)) * d; db[5] = half(char(s2 >> 8)) * d;
                db[6] = half(char(s3 & 0xFF)) * d; db[7] = half(char(s3 >> 8)) * d;
            } else {
                for (uint i = 0; i < 8; ++i) db[i] = half(0.0f);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 ma0, ma1, mb0, mb1;
                simdgroup_load(ma0, sa + (sg_m * 16) * 32 + kk, 32, ulong2(0, 0), false);
                simdgroup_load(ma1, sa + (sg_m * 16 + 8) * 32 + kk, 32, ulong2(0, 0), false);
                simdgroup_load(mb0, sb + (sg_n * 16) * 32 + kk, 32, ulong2(0, 0), true);
                simdgroup_load(mb1, sb + (sg_n * 16 + 8) * 32 + kk, 32, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
                simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
                simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
                simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc00, sc + (sg_m * 16) * 32 + (sg_n * 16), 32);
        simdgroup_store(acc01, sc + (sg_m * 16) * 32 + (sg_n * 16 + 8), 32);
        simdgroup_store(acc10, sc + (sg_m * 16 + 8) * 32 + (sg_n * 16), 32);
        simdgroup_store(acc11, sc + (sg_m * 16 + 8) * 32 + (sg_n * 16 + 8), 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_x) {
            device float* dst = partials + ((ulong)tok * 8 + ks) * D + n0 + c_load;
            threadgroup const float* src = sc + r_load * 32 + c_load;
            for (uint i = 0; i < 8; ++i) {
                if (n0 + c_load + i < D) dst[i] = wt * src[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 23. Split-K Flash Decoding for Batched Verify (B<=8) & DSpark Global Attention
// ============================================================================
// Stage 1: grid = (24, B, n_splits), tg = (32, 1, 1)
kernel void inkling2_attn_verify_splitk_s1(
    device const float* Q        [[buffer(0)]], // [B, 24, 128]
    device const half* K_cache   [[buffer(1)]],
    device const half* V_cache   [[buffer(2)]],
    device const float* R        [[buffer(3)]], // [B, 24, 16]
    device const float* rel_bias [[buffer(4)]], // [1024, 16]
    device float* part_o         [[buffer(5)]], // [B, 24, n_splits, 128]
    device float* part_m         [[buffer(6)]], // [B, 24, n_splits]
    device float* part_l         [[buffer(7)]], // [B, 24, n_splits]
    constant uint& base_pos      [[buffer(8)]],
    constant uint& is_sliding    [[buffer(9)]],
    constant uint& window_size   [[buffer(10)]],
    constant uint& rel_extent    [[buffer(11)]],
    constant uint& n_splits      [[buffer(12)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    uint s = tgid.z;
    uint pos = base_pos + t;
    uint kv_h = h / 3;
    uint d4 = lane * 4;
    ulong q_off = (ulong)t * 3072 + h * 128 + d4;
    float4 q_val = (*(device const float4*)(Q + q_off)) * 0.08838834764831845f;
    float r_val = (lane < 16) ? R[(ulong)t * 384 + h * 16 + lane] : 0.0f;

    uint start_p = (is_sliding && pos >= window_size) ? (pos - window_size + 1) : 0;
    uint end_p = pos + 1;
    uint total = end_p - start_p;
    uint chunk = (total + n_splits - 1) / n_splits;
    uint sp_start = start_p + s * chunk;
    uint sp_end = min(sp_start + chunk, end_p);

    float max_score = -1e30f;
    float sum_exp = 0.0f;
    float4 acc_v = float4(0.0f);

    for (uint p = sp_start; p < sp_end; ++p) {
        uint slot = is_sliding ? (p & 2047u) : p;
        ulong kv_off = ((ulong)slot * 8 + kv_h) * 128 + d4;

        float4 k_val = float4(*(device const half4*)(K_cache + kv_off));
        float score = simd_sum(dot(q_val, k_val));

        uint dist = pos - p;
        if (dist < rel_extent) {
            float rb = (lane < 16) ? rel_bias[dist * 16 + lane] : 0.0f;
            score += simd_sum(r_val * rb);
        }

        float new_max = max(max_score, score);
        float alpha = (sum_exp > 0.0f) ? exp(max_score - new_max) : 0.0f;
        float w = exp(score - new_max);
        float4 v_val = float4(*(device const half4*)(V_cache + kv_off));
        acc_v = acc_v * alpha + w * v_val;
        sum_exp = sum_exp * alpha + w;
        max_score = new_max;
    }

    ulong idx = ((ulong)t * 24 + h) * n_splits + s;
    *(device float4*)(part_o + idx * 128 + d4) = acc_v;
    if (lane == 0) {
        part_m[idx] = max_score;
        part_l[idx] = sum_exp;
    }
}

// Stage 2: grid = (24, B, 1), tg = (32, 1, 1)
kernel void inkling2_attn_verify_splitk_s2(
    device const float* part_o [[buffer(0)]], // [B, 24, n_splits, 128]
    device const float* part_m [[buffer(1)]], // [B, 24, n_splits]
    device const float* part_l [[buffer(2)]], // [B, 24, n_splits]
    device const float* sinks  [[buffer(3)]], // [B, 24]
    device const float* gate   [[buffer(4)]], // [B, 24, 128]
    device float* out          [[buffer(5)]], // [B, 24, 128]
    constant uint& n_splits    [[buffer(6)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    uint d4 = lane * 4;
    ulong base_idx = ((ulong)t * 24 + h) * n_splits;

    float max_score = sinks[t * 24 + h];
    float sum_exp = 1.0f;
    float4 acc_v = float4(0.0f);

    for (uint s = 0; s < n_splits; ++s) {
        float l_s = part_l[base_idx + s];
        if (l_s <= 0.0f) continue;
        float m_s = part_m[base_idx + s];
        float4 o_s = *(device const float4*)(part_o + (base_idx + s) * 128 + d4);
        float new_max = max(max_score, m_s);
        float alpha = exp(max_score - new_max);
        float beta = exp(m_s - new_max);
        acc_v = acc_v * alpha + o_s * beta;
        sum_exp = sum_exp * alpha + l_s * beta;
        max_score = new_max;
    }

    ulong q_off = (ulong)t * 3072 + h * 128 + d4;
    float4 g_val = *(device const float4*)(gate + q_off);
    float4 sig_g = 1.0f / (1.0f + exp(-g_val));
    *(device float4*)(out + q_off) = (acc_v / sum_exp) * sig_g;
}

// DSpark Split-K Bidirectional Attention Stage 1: grid = (24, B, n_splits), tg = (32, 1, 1)
kernel void dspark_attn_bidir_splitk_s1(
    device const float* Q       [[buffer(0)]], // [B, 24, 128]
    device const half* K_ctx    [[buffer(1)]], // [cap, 8, 128]
    device const half* V_ctx    [[buffer(2)]], // [cap, 8, 128]
    device const float* K_blk   [[buffer(3)]], // [B, 8, 128]
    device const float* V_blk   [[buffer(4)]], // [B, 8, 128]
    device float* part_o        [[buffer(5)]], // [B, 24, n_splits, 128]
    device float* part_m        [[buffer(6)]], // [B, 24, n_splits]
    device float* part_l        [[buffer(7)]], // [B, 24, n_splits]
    constant uint& B            [[buffer(8)]],
    constant uint& ctx_len      [[buffer(9)]],
    constant uint& is_sliding   [[buffer(10)]],
    constant uint& window_size  [[buffer(11)]],
    constant uint& kv_cap       [[buffer(12)]],
    constant uint& n_splits     [[buffer(13)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    uint s = tgid.z;
    uint kv_h = h / 3;
    uint d4 = lane * 4;

    ulong q_off = (ulong)t * 3072 + h * 128 + d4;
    float4 q_val = (*(device const float4*)(Q + q_off)) * 0.08838834764831845f;

    uint start_p = (is_sliding && ctx_len > window_size) ? (ctx_len - window_size) : 0;
    uint total = ctx_len - start_p;
    uint chunk = (total + n_splits - 1) / n_splits;
    uint sp_start = start_p + s * chunk;
    uint sp_end = min(sp_start + chunk, ctx_len);

    float max_score = -1e30f;
    float sum_exp = 0.0f;
    float4 acc_v = float4(0.0f);

    for (uint p = sp_start; p < sp_end; ++p) {
        uint slot = is_sliding ? (p % kv_cap) : p;
        ulong kv_off = ((ulong)slot * 8 + kv_h) * 128 + d4;
        float4 k_val = float4(*(device const half4*)(K_ctx + kv_off));
        float score = simd_sum(dot(q_val, k_val));
        float new_max = max(max_score, score);
        float alpha = (sum_exp > 0.0f) ? exp(max_score - new_max) : 0.0f;
        float w = exp(score - new_max);
        float4 v_val = float4(*(device const half4*)(V_ctx + kv_off));
        acc_v = acc_v * alpha + w * v_val;
        sum_exp = sum_exp * alpha + w;
        max_score = new_max;
    }

    // Split 0 also attends bidirectionally over the B block tokens
    if (s == 0) {
        for (uint bp = 0; bp < B; ++bp) {
            ulong kv_off = ((ulong)bp * 8 + kv_h) * 128 + d4;
            float4 k_val = *(device const float4*)(K_blk + kv_off);
            float score = simd_sum(dot(q_val, k_val));
            float new_max = max(max_score, score);
            float alpha = (sum_exp > 0.0f) ? exp(max_score - new_max) : 0.0f;
            float w = exp(score - new_max);
            float4 v_val = *(device const float4*)(V_blk + kv_off);
            acc_v = acc_v * alpha + w * v_val;
            sum_exp = sum_exp * alpha + w;
            max_score = new_max;
        }
    }

    ulong idx = ((ulong)t * 24 + h) * n_splits + s;
    *(device float4*)(part_o + idx * 128 + d4) = acc_v;
    if (lane == 0) {
        part_m[idx] = max_score;
        part_l[idx] = sum_exp;
    }
}

// DSpark Split-K Bidirectional Attention Stage 2: grid = (24, B, 1), tg = (32, 1, 1)
kernel void dspark_attn_bidir_splitk_s2(
    device const float* part_o [[buffer(0)]], // [B, 24, n_splits, 128]
    device const float* part_m [[buffer(1)]], // [B, 24, n_splits]
    device const float* part_l [[buffer(2)]], // [B, 24, n_splits]
    device float* out          [[buffer(3)]], // [B, 24, 128]
    constant uint& n_splits    [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    uint d4 = lane * 4;
    ulong base_idx = ((ulong)t * 24 + h) * n_splits;

    float max_score = -1e30f;
    float sum_exp = 0.0f;
    float4 acc_v = float4(0.0f);

    for (uint s = 0; s < n_splits; ++s) {
        float l_s = part_l[base_idx + s];
        if (l_s <= 0.0f) continue;
        float m_s = part_m[base_idx + s];
        float4 o_s = *(device const float4*)(part_o + (base_idx + s) * 128 + d4);
        float new_max = max(max_score, m_s);
        float alpha = (sum_exp > 0.0f) ? exp(max_score - new_max) : 0.0f;
        float beta = exp(m_s - new_max);
        acc_v = acc_v * alpha + o_s * beta;
        sum_exp = sum_exp * alpha + l_s * beta;
        max_score = new_max;
    }

    ulong q_off = (ulong)t * 3072 + h * 128 + d4;
    *(device float4*)(out + q_off) = acc_v / sum_exp;
}

// ============================================================================
// 24. Native Q4_0 MoE Expert Kernels (18 bytes/32 weights -> 1.89x less MoE BW!)
// ============================================================================
struct block_q4_0 {
    half d;
    uchar qs[16];
};
static_assert(sizeof(block_q4_0) == 18, "block_q4_0 must be 18 bytes");

inline float dot_q4_0_8(
    device const block_q4_0* blk,
    uint q4_off, // 0, 4, 8, 12
    float4 x_lo,
    float4 x_hi
) {
    float d = float(blk->d);
    // block_q4_0 is 18 bytes (2-byte aligned); qs + q4_off is 2-byte aligned -> single ushort2 load!
    ushort2 u = *(device const ushort2*)(blk->qs + q4_off);
    uchar b0 = u.x & 0xFFu, b1 = u.x >> 8;
    uchar b2 = u.y & 0xFFu, b3 = u.y >> 8;
    float4 q_lo = float4(float(int(b0 & 0xFu) - 8), float(int(b1 & 0xFu) - 8),
                         float(int(b2 & 0xFu) - 8), float(int(b3 & 0xFu) - 8));
    float4 q_hi = float4(float(int(b0 >> 4) - 8), float(int(b1 >> 4) - 8),
                         float(int(b2 >> 4) - 8), float(int(b3 >> 4) - 8));
    return d * (dot(x_lo, q_lo) + dot(x_hi, q_hi));
}

// Fast in-place logit softcapping on GPU: x = tanh(x / cap) * cap
kernel void logit_softcap(
    device float* x       [[buffer(0)]],
    constant uint& n      [[buffer(1)]],
    constant float& cap   [[buffer(2)]],
    uint gid              [[thread_position_in_grid]]
) {
    uint i = gid * 4;
    if (i + 3 < n) {
        float4 v = *(device const float4*)(x + i);
        *(device float4*)(x + i) = tanh(v / cap) * cap;
    } else {
        for (uint k = i; k < n && k < i + 4; ++k) {
            x[k] = tanh(x[k] / cap) * cap;
        }
    }
}

// Single-token AR MoE Gate+Up+SiTU (Q4_0): grid = ((inter + 3) / 4, 8, 1), tg = (64, 1, 1)
kernel void moe_gate_up_situ_q4_0(
    device const block_q4_0* W_gu [[buffer(0)]],
    device const float* X         [[buffer(1)]],
    device const uint* top_idx    [[buffer(2)]],
    device float* act             [[buffer(3)]], // [8, inter]
    constant uint& inter          [[buffer(4)]],
    constant uint& K              [[buffer(5)]],
    constant float& gate_cap      [[buffer(6)]],
    constant float& up_cap        [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint k_slot = tgid.y;
    uint row0 = (tgid.x * 2 + sg) * 2;
    if (row0 >= inter) return;
    uint row1 = min(row0 + 1, inter - 1);

    uint expert = top_idx[k_slot];
    uint nb = K >> 5;
    ulong exp_base = (ulong)expert * (2 * inter) * nb;
    device const block_q4_0* wg0 = W_gu + exp_base + (ulong)row0 * nb;
    device const block_q4_0* wu0 = W_gu + exp_base + (ulong)(row0 + inter) * nb;
    device const block_q4_0* wg1 = W_gu + exp_base + (ulong)row1 * nb;
    device const block_q4_0* wu1 = W_gu + exp_base + (ulong)(row1 + inter) * nb;

    uint b_lane = lane >> 2;
    uint q4_off = (lane & 3) << 2;

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (uint b = b_lane; b < nb; b += 8) {
        uint xbase = b << 5;
        float4 x_lo = *(device const float4*)(X + xbase + q4_off);
        float4 x_hi = *(device const float4*)(X + xbase + 16 + q4_off);
        ag0 += dot_q4_0_8(wg0 + b, q4_off, x_lo, x_hi);
        au0 += dot_q4_0_8(wu0 + b, q4_off, x_lo, x_hi);
        ag1 += dot_q4_0_8(wg1 + b, q4_off, x_lo, x_hi);
        au1 += dot_q4_0_8(wu1 + b, q4_off, x_lo, x_hi);
    }

    float g0 = simd_sum(ag0), u0 = simd_sum(au0);
    float g1 = simd_sum(ag1), u1 = simd_sum(au1);
    if (lane == 0) {
        float sg0 = 1.0f / (1.0f + exp(-g0));
        act[k_slot * inter + row0] = (tanh(g0 / gate_cap) * gate_cap * sg0) * (tanh(u0 / up_cap) * up_cap);
        if (row0 + 1 < inter) {
            float sg1 = 1.0f / (1.0f + exp(-g1));
            act[k_slot * inter + row0 + 1] = (tanh(g1 / gate_cap) * gate_cap * sg1) * (tanh(u1 / up_cap) * up_cap);
        }
    }
}

// Single-token AR MoE Down + Weighted Combine (Q4_0): grid = ((D + 7) / 8, 1, 1), tg = (64, 1, 1)
kernel void moe_down_combine_q4_0(
    device const block_q4_0* W_down [[buffer(0)]],
    device const float* act         [[buffer(1)]], // [8, inter]
    device const uint* top_idx      [[buffer(2)]],
    device const float* top_weights [[buffer(3)]],
    device float* out               [[buffer(4)]], // [D]
    constant uint& D                [[buffer(5)]],
    constant uint& inter            [[buffer(6)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 2 + sg) * 4;
    if (row0 >= D) return;
    uint r1 = min(row0 + 1, D - 1);
    uint r2 = min(row0 + 2, D - 1);
    uint r3 = min(row0 + 3, D - 1);

    uint nb = inter >> 5;
    uint b_lane = lane >> 2;
    uint q4_off = (lane & 3) << 2;

    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (uint k_slot = 0; k_slot < 8; ++k_slot) {
        uint expert = top_idx[k_slot];
        float w = top_weights[k_slot];
        ulong ebase = (ulong)expert * D * nb;
        device const block_q4_0* w0 = W_down + ebase + (ulong)row0 * nb;
        device const block_q4_0* w1 = W_down + ebase + (ulong)r1 * nb;
        device const block_q4_0* w2 = W_down + ebase + (ulong)r2 * nb;
        device const block_q4_0* w3 = W_down + ebase + (ulong)r3 * nb;
        device const float* ap = act + k_slot * inter;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint b = b_lane; b < nb; b += 8) {
            uint xbase = b << 5;
            float4 x_lo = *(device const float4*)(ap + xbase + q4_off);
            float4 x_hi = *(device const float4*)(ap + xbase + 16 + q4_off);
            a0 += dot_q4_0_8(w0 + b, q4_off, x_lo, x_hi);
            a1 += dot_q4_0_8(w1 + b, q4_off, x_lo, x_hi);
            a2 += dot_q4_0_8(w2 + b, q4_off, x_lo, x_hi);
            a3 += dot_q4_0_8(w3 + b, q4_off, x_lo, x_hi);
        }
        t0 += w * simd_sum(a0);
        t1 += w * simd_sum(a1);
        t2 += w * simd_sum(a2);
        t3 += w * simd_sum(a3);
    }
    if (lane == 0) {
        out[row0] = t0;
        if (row0 + 1 < D) out[row0 + 1] = t1;
        if (row0 + 2 < D) out[row0 + 2] = t2;
        if (row0 + 3 < D) out[row0 + 3] = t3;
    }
}

// Grouped MoE Gate+Up+SiTU (Q4_0): reads each active expert ONCE per 4 routed tokens!
// Dispatch: grid = ((inter + 3) / 4, 128, 1), tg = (64, 1, 1)
kernel void moe_gate_up_situ_grouped_q4_0(
    device const block_q4_0* W_gu  [[buffer(0)]],
    device const float* X          [[buffer(1)]], // [B, K]
    device const uint* exp_counts  [[buffer(2)]], // [128]
    device const uint* exp_offsets [[buffer(3)]], // [128]
    device const uint* s_tokens    [[buffer(4)]], // [B*8]
    device const uint* s_kslots    [[buffer(5)]], // [B*8]
    device float* act              [[buffer(6)]], // [B, 8, inter]
    constant uint& inter           [[buffer(7)]],
    constant uint& K               [[buffer(8)]],
    constant float& gate_cap       [[buffer(9)]],
    constant float& up_cap         [[buffer(10)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint expert = tgid.y;
    uint cnt = exp_counts[expert];
    if (cnt == 0) return;

    uint row0 = (tgid.x * 2 + sg) * 2;
    if (row0 >= inter) return;
    uint row1 = min(row0 + 1, inter - 1);

    uint nb = K >> 5;
    ulong exp_base = (ulong)expert * (2 * inter) * nb;
    device const block_q4_0* wg0 = W_gu + exp_base + (ulong)row0 * nb;
    device const block_q4_0* wu0 = W_gu + exp_base + (ulong)(row0 + inter) * nb;
    device const block_q4_0* wg1 = W_gu + exp_base + (ulong)row1 * nb;
    device const block_q4_0* wu1 = W_gu + exp_base + (ulong)(row1 + inter) * nb;

    uint off = exp_offsets[expert];
    uint b_lane = lane >> 2;
    uint q4_off = (lane & 3) << 2;

    for (uint c0 = 0; c0 < cnt; c0 += 4) {
        uint n_cur = min(4u, cnt - c0);
        uint t0 = s_tokens[off + c0];
        uint t1 = (n_cur > 1) ? s_tokens[off + c0 + 1] : t0;
        uint t2 = (n_cur > 2) ? s_tokens[off + c0 + 2] : t0;
        uint t3 = (n_cur > 3) ? s_tokens[off + c0 + 3] : t0;

        device const float* xp0 = X + (ulong)t0 * K;
        device const float* xp1 = X + (ulong)t1 * K;
        device const float* xp2 = X + (ulong)t2 * K;
        device const float* xp3 = X + (ulong)t3 * K;

        float ag0[4] = {0,0,0,0}, au0[4] = {0,0,0,0};
        float ag1[4] = {0,0,0,0}, au1[4] = {0,0,0,0};

        for (uint b = b_lane; b < nb; b += 8) {
            uint xbase = b << 5;
            float4 x0l = *(device const float4*)(xp0 + xbase + q4_off), x0h = *(device const float4*)(xp0 + xbase + 16 + q4_off);
            float4 x1l = *(device const float4*)(xp1 + xbase + q4_off), x1h = *(device const float4*)(xp1 + xbase + 16 + q4_off);
            float4 x2l = *(device const float4*)(xp2 + xbase + q4_off), x2h = *(device const float4*)(xp2 + xbase + 16 + q4_off);
            float4 x3l = *(device const float4*)(xp3 + xbase + q4_off), x3h = *(device const float4*)(xp3 + xbase + 16 + q4_off);

            #define UNPACK_Q4_AND_ACC(Wptr, acc_arr) { \
                device const block_q4_0* blk = (Wptr) + b; \
                float d = float(blk->d); \
                ushort2 u = *(device const ushort2*)(blk->qs + q4_off); \
                uchar b0 = u.x & 0xFFu, b1 = u.x >> 8, b2 = u.y & 0xFFu, b3 = u.y >> 8; \
                float4 ql = float4(float(int(b0&0xFu)-8), float(int(b1&0xFu)-8), float(int(b2&0xFu)-8), float(int(b3&0xFu)-8)); \
                float4 qh = float4(float(int(b0>>4)-8), float(int(b1>>4)-8), float(int(b2>>4)-8), float(int(b3>>4)-8)); \
                acc_arr[0] += d * (dot(x0l, ql) + dot(x0h, qh)); \
                if (n_cur > 1) acc_arr[1] += d * (dot(x1l, ql) + dot(x1h, qh)); \
                if (n_cur > 2) acc_arr[2] += d * (dot(x2l, ql) + dot(x2h, qh)); \
                if (n_cur > 3) acc_arr[3] += d * (dot(x3l, ql) + dot(x3h, qh)); \
            }
            UNPACK_Q4_AND_ACC(wg0, ag0);
            UNPACK_Q4_AND_ACC(wu0, au0);
            UNPACK_Q4_AND_ACC(wg1, ag1);
            UNPACK_Q4_AND_ACC(wu1, au1);
            #undef UNPACK_Q4_AND_ACC
        }

        for (uint ci = 0; ci < n_cur; ++ci) {
            float g0 = simd_sum(ag0[ci]);
            float u0 = simd_sum(au0[ci]);
            float g1 = simd_sum(ag1[ci]);
            float u1 = simd_sum(au1[ci]);
            if (lane == 0) {
                uint tok = s_tokens[off + c0 + ci];
                uint ks  = s_kslots[off + c0 + ci];
                ulong base = ((ulong)tok * 8 + ks) * inter;
                float sg0 = 1.0f / (1.0f + exp(-g0));
                act[base + row0] = (tanh(g0 / gate_cap) * gate_cap * sg0) * (tanh(u0 / up_cap) * up_cap);
                if (row0 + 1 < inter) {
                    float sg1 = 1.0f / (1.0f + exp(-g1));
                    act[base + row0 + 1] = (tanh(g1 / gate_cap) * gate_cap * sg1) * (tanh(u1 / up_cap) * up_cap);
                }
            }
        }
    }
}

// Grouped MoE Down (Q4_0): reads each active expert ONCE per 4 routed tokens, writes partials [B, 8, D]
// Dispatch: grid = ((D + 7) / 8, 128, 1), tg = (64, 1, 1)
kernel void moe_down_grouped_q4_0(
    device const block_q4_0* W_down [[buffer(0)]],
    device const float* act         [[buffer(1)]], // [B, 8, inter]
    device const uint* exp_counts   [[buffer(2)]], // [128]
    device const uint* exp_offsets  [[buffer(3)]], // [128]
    device const uint* s_tokens     [[buffer(4)]], // [B*8]
    device const uint* s_kslots     [[buffer(5)]], // [B*8]
    device const float* s_weights   [[buffer(6)]], // [B*8]
    device float* partials          [[buffer(7)]], // [B, 8, D]
    constant uint& D                [[buffer(8)]],
    constant uint& inter            [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint expert = tgid.y;
    uint cnt = exp_counts[expert];
    if (cnt == 0) return;

    uint row0 = (tgid.x * 2 + sg) * 4;
    if (row0 >= D) return;
    uint r1 = min(row0 + 1, D - 1);
    uint r2 = min(row0 + 2, D - 1);
    uint r3 = min(row0 + 3, D - 1);

    uint nb = inter >> 5;
    ulong ebase = (ulong)expert * D * nb;
    device const block_q4_0* w[4] = {
        W_down + ebase + (ulong)row0 * nb,
        W_down + ebase + (ulong)r1 * nb,
        W_down + ebase + (ulong)r2 * nb,
        W_down + ebase + (ulong)r3 * nb
    };

    uint off = exp_offsets[expert];
    uint b_lane = lane >> 2;
    uint q4_off = (lane & 3) << 2;

    for (uint c0 = 0; c0 < cnt; c0 += 4) {
        uint n_cur = min(4u, cnt - c0);
        uint t0 = s_tokens[off + c0], k0 = s_kslots[off + c0];
        uint t1 = (n_cur > 1) ? s_tokens[off + c0 + 1] : t0, k1 = (n_cur > 1) ? s_kslots[off + c0 + 1] : k0;
        uint t2 = (n_cur > 2) ? s_tokens[off + c0 + 2] : t0, k2 = (n_cur > 2) ? s_kslots[off + c0 + 2] : k0;
        uint t3 = (n_cur > 3) ? s_tokens[off + c0 + 3] : t0, k3 = (n_cur > 3) ? s_kslots[off + c0 + 3] : k0;

        device const float* ap0 = act + ((ulong)t0 * 8 + k0) * inter;
        device const float* ap1 = act + ((ulong)t1 * 8 + k1) * inter;
        device const float* ap2 = act + ((ulong)t2 * 8 + k2) * inter;
        device const float* ap3 = act + ((ulong)t3 * 8 + k3) * inter;

        float acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

        for (uint b = b_lane; b < nb; b += 8) {
            uint xbase = b << 5;
            float4 x0l = *(device const float4*)(ap0 + xbase + q4_off), x0h = *(device const float4*)(ap0 + xbase + 16 + q4_off);
            float4 x1l = *(device const float4*)(ap1 + xbase + q4_off), x1h = *(device const float4*)(ap1 + xbase + 16 + q4_off);
            float4 x2l = *(device const float4*)(ap2 + xbase + q4_off), x2h = *(device const float4*)(ap2 + xbase + 16 + q4_off);
            float4 x3l = *(device const float4*)(ap3 + xbase + q4_off), x3h = *(device const float4*)(ap3 + xbase + 16 + q4_off);

            for (uint ri = 0; ri < 4; ++ri) {
                device const block_q4_0* blk = w[ri] + b;
                float d = float(blk->d);
                ushort2 u = *(device const ushort2*)(blk->qs + q4_off);
                uchar b0 = u.x & 0xFFu, b1 = u.x >> 8, b2 = u.y & 0xFFu, b3 = u.y >> 8;
                float4 ql = float4(float(int(b0&0xFu)-8), float(int(b1&0xFu)-8), float(int(b2&0xFu)-8), float(int(b3&0xFu)-8));
                float4 qh = float4(float(int(b0>>4)-8), float(int(b1>>4)-8), float(int(b2>>4)-8), float(int(b3>>4)-8));
                acc[ri][0] += d * (dot(x0l, ql) + dot(x0h, qh));
                if (n_cur > 1) acc[ri][1] += d * (dot(x1l, ql) + dot(x1h, qh));
                if (n_cur > 2) acc[ri][2] += d * (dot(x2l, ql) + dot(x2h, qh));
                if (n_cur > 3) acc[ri][3] += d * (dot(x3l, ql) + dot(x3h, qh));
            }
        }

        for (uint ci = 0; ci < n_cur; ++ci) {
            float wt = s_weights[off + c0 + ci];
            uint tok = s_tokens[off + c0 + ci];
            uint ks  = s_kslots[off + c0 + ci];
            ulong pbase = ((ulong)tok * 8 + ks) * D;
            for (uint ri = 0; ri < 4; ++ri) {
                float v = simd_sum(acc[ri][ci]);
                if (lane == 0 && (row0 + ri) < D) {
                    partials[pbase + row0 + ri] = wt * v;
                }
            }
        }
    }
}

// Grouped MoE Gate+Up+SiTU MMA (Q4_0): BM=32, BN=32, BK=32
kernel void moe_gate_up_situ_mma_q4_0(
    device const block_q4_0* W_gu  [[buffer(0)]],
    device const float* X          [[buffer(1)]], // [B, K]
    device const uint* exp_counts  [[buffer(2)]], // [128]
    device const uint* exp_offsets [[buffer(3)]], // [128]
    device const uint* s_tokens    [[buffer(4)]], // [B*8]
    device const uint* s_kslots    [[buffer(5)]], // [B*8]
    device float* act              [[buffer(6)]], // [B, 8, inter]
    constant uint& inter           [[buffer(7)]],
    constant uint& K               [[buffer(8)]],
    constant float& gate_cap       [[buffer(9)]],
    constant float& up_cap         [[buffer(10)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]]
) {
    uint expert = tgid.y;
    uint cnt = exp_counts[expert];
    if (cnt == 0) return;

    uint n0 = tgid.x * 32;
    if (n0 >= inter) return;

    threadgroup half sa[32 * 32];
    threadgroup half sbg[32 * 32];
    threadgroup half sbu[32 * 32];
    threadgroup float scg[32 * 32];
    threadgroup float scu[32 * 32];

    uint nb = K >> 5;
    uint off = exp_offsets[expert];
    uint r_load = tid >> 2;
    uint c4_load = (tid & 3) << 2; // 0, 4, 8, 12
    uint c8_load = (tid & 3) << 3; // 0, 8, 16, 24
    uint sg_m = sg >> 1;
    uint sg_n = sg & 1;

    uint row_w = n0 + r_load;
    bool valid_w = row_w < inter;
    ulong exp_base = (ulong)expert * (2 * inter) * nb;
    device const block_q4_0* wg = valid_w ? (W_gu + exp_base + (ulong)row_w * nb) : W_gu;
    device const block_q4_0* wu = valid_w ? (W_gu + exp_base + (ulong)(row_w + inter) * nb) : W_gu;

    for (uint c0 = 0; c0 < cnt; c0 += 32) {
        uint n_cur = min(32u, cnt - c0);
        bool valid_x = r_load < n_cur;
        uint tok = valid_x ? s_tokens[off + c0 + r_load] : 0;
        uint ks  = valid_x ? s_kslots[off + c0 + r_load] : 0;
        device const float* xp = X + (ulong)tok * K;

        simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint kb = 0; kb < nb; ++kb) {
            uint xoff = (kb << 5) + c8_load;
            threadgroup half* da = sa + r_load * 32 + c8_load;
            if (valid_x) {
                float4 v0 = *(device const float4*)(xp + xoff);
                float4 v1 = *(device const float4*)(xp + xoff + 4);
                da[0] = half(v0.x); da[1] = half(v0.y); da[2] = half(v0.z); da[3] = half(v0.w);
                da[4] = half(v1.x); da[5] = half(v1.y); da[6] = half(v1.z); da[7] = half(v1.w);
            } else {
                for (uint i = 0; i < 8; ++i) da[i] = half(0.0f);
            }

            threadgroup half* dgl = sbg + r_load * 32 + c4_load;
            threadgroup half* dgh = sbg + r_load * 32 + 16 + c4_load;
            threadgroup half* dul = sbu + r_load * 32 + c4_load;
            threadgroup half* duh = sbu + r_load * 32 + 16 + c4_load;
            if (valid_w) {
                device const block_q4_0* bg = wg + kb;
                half dg_s = bg->d;
                device const uchar* pg = bg->qs + c4_load;
                for (uint i = 0; i < 4; ++i) {
                    uchar bv = pg[i];
                    dgl[i] = half(int(bv & 0xF) - 8) * dg_s;
                    dgh[i] = half(int(bv >> 4) - 8) * dg_s;
                }
                device const block_q4_0* bu = wu + kb;
                half du_s = bu->d;
                device const uchar* pu = bu->qs + c4_load;
                for (uint i = 0; i < 4; ++i) {
                    uchar bv = pu[i];
                    dul[i] = half(int(bv & 0xF) - 8) * du_s;
                    duh[i] = half(int(bv >> 4) - 8) * du_s;
                }
            } else {
                for (uint i = 0; i < 4; ++i) {
                    dgl[i] = half(0.0f); dgh[i] = half(0.0f);
                    dul[i] = half(0.0f); duh[i] = half(0.0f);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 ma0, ma1, mg0, mg1, mu0, mu1;
                simdgroup_load(ma0, sa + (sg_m * 16) * 32 + kk, 32, ulong2(0, 0), false);
                simdgroup_load(ma1, sa + (sg_m * 16 + 8) * 32 + kk, 32, ulong2(0, 0), false);
                simdgroup_load(mg0, sbg + (sg_n * 16) * 32 + kk, 32, ulong2(0, 0), true);
                simdgroup_load(mg1, sbg + (sg_n * 16 + 8) * 32 + kk, 32, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(g00, ma0, mg0, g00);
                simdgroup_multiply_accumulate(g01, ma0, mg1, g01);
                simdgroup_multiply_accumulate(g10, ma1, mg0, g10);
                simdgroup_multiply_accumulate(g11, ma1, mg1, g11);
                simdgroup_load(mu0, sbu + (sg_n * 16) * 32 + kk, 32, ulong2(0, 0), true);
                simdgroup_load(mu1, sbu + (sg_n * 16 + 8) * 32 + kk, 32, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(u00, ma0, mu0, u00);
                simdgroup_multiply_accumulate(u01, ma0, mu1, u01);
                simdgroup_multiply_accumulate(u10, ma1, mu0, u10);
                simdgroup_multiply_accumulate(u11, ma1, mu1, u11);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(g00, scg + (sg_m * 16) * 32 + (sg_n * 16), 32);
        simdgroup_store(g01, scg + (sg_m * 16) * 32 + (sg_n * 16 + 8), 32);
        simdgroup_store(g10, scg + (sg_m * 16 + 8) * 32 + (sg_n * 16), 32);
        simdgroup_store(g11, scg + (sg_m * 16 + 8) * 32 + (sg_n * 16 + 8), 32);
        simdgroup_store(u00, scu + (sg_m * 16) * 32 + (sg_n * 16), 32);
        simdgroup_store(u01, scu + (sg_m * 16) * 32 + (sg_n * 16 + 8), 32);
        simdgroup_store(u10, scu + (sg_m * 16 + 8) * 32 + (sg_n * 16), 32);
        simdgroup_store(u11, scu + (sg_m * 16 + 8) * 32 + (sg_n * 16 + 8), 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_x) {
            device float* dst = act + ((ulong)tok * 8 + ks) * inter + n0 + c8_load;
            threadgroup const float* pg = scg + r_load * 32 + c8_load;
            threadgroup const float* pu = scu + r_load * 32 + c8_load;
            for (uint i = 0; i < 8; ++i) {
                if (n0 + c8_load + i < inter) {
                    float gv = pg[i];
                    float uv = pu[i];
                    float sgv = 1.0f / (1.0f + exp(-gv));
                    dst[i] = (tanh(gv / gate_cap) * gate_cap * sgv) * (tanh(uv / up_cap) * up_cap);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Grouped MoE Down MMA (Q4_0): BM=32, BN=32, BK=32
kernel void moe_down_mma_q4_0(
    device const block_q4_0* W_down [[buffer(0)]],
    device const float* act         [[buffer(1)]], // [B, 8, inter]
    device const uint* exp_counts   [[buffer(2)]], // [128]
    device const uint* exp_offsets  [[buffer(3)]], // [128]
    device const uint* s_tokens     [[buffer(4)]], // [B*8]
    device const uint* s_kslots     [[buffer(5)]], // [B*8]
    device const float* s_weights   [[buffer(6)]], // [B*8]
    device float* partials          [[buffer(7)]], // [B, 8, D]
    constant uint& D                [[buffer(8)]],
    constant uint& inter            [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]]
) {
    uint expert = tgid.y;
    uint cnt = exp_counts[expert];
    if (cnt == 0) return;

    uint n0 = tgid.x * 32;
    if (n0 >= D) return;

    threadgroup half sa[32 * 32];
    threadgroup half sb[32 * 32];
    threadgroup float sc[32 * 32];

    uint nb = inter >> 5;
    uint off = exp_offsets[expert];
    uint r_load = tid >> 2;
    uint c4_load = (tid & 3) << 2;
    uint c8_load = (tid & 3) << 3;
    uint sg_m = sg >> 1;
    uint sg_n = sg & 1;

    uint row_w = n0 + r_load;
    bool valid_w = row_w < D;
    ulong ebase = (ulong)expert * D * nb;
    device const block_q4_0* wp = valid_w ? (W_down + ebase + (ulong)row_w * nb) : W_down;

    for (uint c0 = 0; c0 < cnt; c0 += 32) {
        uint n_cur = min(32u, cnt - c0);
        bool valid_x = r_load < n_cur;
        uint tok = valid_x ? s_tokens[off + c0 + r_load] : 0;
        uint ks  = valid_x ? s_kslots[off + c0 + r_load] : 0;
        float wt = valid_x ? s_weights[off + c0 + r_load] : 0.0f;
        device const float* ap = act + ((ulong)tok * 8 + ks) * inter;

        simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint kb = 0; kb < nb; ++kb) {
            uint xoff = (kb << 5) + c8_load;
            threadgroup half* da = sa + r_load * 32 + c8_load;
            if (valid_x) {
                float4 v0 = *(device const float4*)(ap + xoff);
                float4 v1 = *(device const float4*)(ap + xoff + 4);
                da[0] = half(v0.x); da[1] = half(v0.y); da[2] = half(v0.z); da[3] = half(v0.w);
                da[4] = half(v1.x); da[5] = half(v1.y); da[6] = half(v1.z); da[7] = half(v1.w);
            } else {
                for (uint i = 0; i < 8; ++i) da[i] = half(0.0f);
            }

            threadgroup half* dbl = sb + r_load * 32 + c4_load;
            threadgroup half* dbh = sb + r_load * 32 + 16 + c4_load;
            if (valid_w) {
                device const block_q4_0* blk = wp + kb;
                half d = blk->d;
                device const uchar* p = blk->qs + c4_load;
                for (uint i = 0; i < 4; ++i) {
                    uchar bv = p[i];
                    dbl[i] = half(int(bv & 0xF) - 8) * d;
                    dbh[i] = half(int(bv >> 4) - 8) * d;
                }
            } else {
                for (uint i = 0; i < 4; ++i) { dbl[i] = half(0.0f); dbh[i] = half(0.0f); }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 ma0, ma1, mb0, mb1;
                simdgroup_load(ma0, sa + (sg_m * 16) * 32 + kk, 32, ulong2(0, 0), false);
                simdgroup_load(ma1, sa + (sg_m * 16 + 8) * 32 + kk, 32, ulong2(0, 0), false);
                simdgroup_load(mb0, sb + (sg_n * 16) * 32 + kk, 32, ulong2(0, 0), true);
                simdgroup_load(mb1, sb + (sg_n * 16 + 8) * 32 + kk, 32, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
                simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
                simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
                simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc00, sc + (sg_m * 16) * 32 + (sg_n * 16), 32);
        simdgroup_store(acc01, sc + (sg_m * 16) * 32 + (sg_n * 16 + 8), 32);
        simdgroup_store(acc10, sc + (sg_m * 16 + 8) * 32 + (sg_n * 16), 32);
        simdgroup_store(acc11, sc + (sg_m * 16 + 8) * 32 + (sg_n * 16 + 8), 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_x) {
            device float* dst = partials + ((ulong)tok * 8 + ks) * D + n0 + c8_load;
            threadgroup const float* src = sc + r_load * 32 + c8_load;
            for (uint i = 0; i < 8; ++i) {
                if (n0 + c8_load + i < D) dst[i] = wt * src[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}







// ============================================================================
// 25. Native Q4_0 Dense Matvec / Matmul Kernels (for Q4_0 Attention QKV/R/Gate/O)
// ============================================================================
kernel void q4_0_matvec_v1(
    device const block_q4_0* W [[buffer(0)]],
    device const float* x      [[buffer(1)]],
    device float* y            [[buffer(2)]],
    constant uint& N           [[buffer(3)]],
    constant uint& K           [[buffer(4)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 2 + sg) * 4;
    if (row0 >= N) return;

    uint nb = K >> 5;
    uint b_lane = lane >> 2;
    uint q4_off = (lane & 3) << 2;

    uint r1 = min(row0 + 1, N - 1);
    uint r2 = min(row0 + 2, N - 1);
    uint r3 = min(row0 + 3, N - 1);

    device const block_q4_0* w0 = W + (ulong)row0 * nb;
    device const block_q4_0* w1 = W + (ulong)r1 * nb;
    device const block_q4_0* w2 = W + (ulong)r2 * nb;
    device const block_q4_0* w3 = W + (ulong)r3 * nb;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = b_lane; b < nb; b += 8) {
        uint xbase = b << 5;
        float4 x_lo = *(device const float4*)(x + xbase + q4_off);
        float4 x_hi = *(device const float4*)(x + xbase + 16 + q4_off);
        acc0 += dot_q4_0_8(w0 + b, q4_off, x_lo, x_hi);
        acc1 += dot_q4_0_8(w1 + b, q4_off, x_lo, x_hi);
        acc2 += dot_q4_0_8(w2 + b, q4_off, x_lo, x_hi);
        acc3 += dot_q4_0_8(w3 + b, q4_off, x_lo, x_hi);
    }

    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);
    if (lane == 0) {
        y[row0] = acc0;
        if (row0 + 1 < N) y[row0 + 1] = acc1;
        if (row0 + 2 < N) y[row0 + 2] = acc2;
        if (row0 + 3 < N) y[row0 + 3] = acc3;
    }
}

// Fused Q+Gate+R+Sink(Q8_0)+K+V in ONE dispatch (Q4_0 for Q,Gate,R,K,V; Q8_0 for Sink)
kernel void q4_0_matvec_qkvgrs(
    device const block_q4_0* Wq    [[buffer(0)]],
    device const block_q4_0* Wgate [[buffer(1)]],
    device const block_q4_0* Wr    [[buffer(2)]],
    device const block_q8_0* Wsink [[buffer(3)]],
    device const block_q4_0* Wk    [[buffer(4)]],
    device const block_q4_0* Wv    [[buffer(5)]],
    device const float* xq         [[buffer(6)]],
    device const float* xk         [[buffer(7)]],
    device const float* xv         [[buffer(8)]],
    device float* yq               [[buffer(9)]],
    device float* ygate            [[buffer(10)]],
    device float* yr               [[buffer(11)]],
    device float* ysink            [[buffer(12)]],
    device float* yk               [[buffer(13)]],
    device float* yv               [[buffer(14)]],
    constant uint& K               [[buffer(15)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint grow = (tgid * 2 + sg) * 4;
    uint nb = K >> 5;
    uint b_lane = lane >> 2;

    if (grow >= 6528 && grow < 6552) {
        // Sink stays Q8_0 (only 24 rows)
        uint row0 = grow - 6528;
        uint q_off = (lane & 3) << 3;
        device const block_q8_0* w0 = Wsink + (ulong)row0 * nb;
        device const block_q8_0* w1 = Wsink + (ulong)(row0 + 1) * nb;
        device const block_q8_0* w2 = Wsink + (ulong)(row0 + 2) * nb;
        device const block_q8_0* w3 = Wsink + (ulong)(row0 + 3) * nb;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint b = b_lane; b < nb; b += 8) {
            device const float* xp = xq + (b << 5) + q_off;
            float4 x0 = *(device const float4*)(xp);
            float4 x1 = *(device const float4*)(xp + 4);
            a0 += dot_q8_0_8(w0 + b, q_off, x0, x1);
            a1 += dot_q8_0_8(w1 + b, q_off, x0, x1);
            a2 += dot_q8_0_8(w2 + b, q_off, x0, x1);
            a3 += dot_q8_0_8(w3 + b, q_off, x0, x1);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane == 0) {
            ysink[row0] = a0; ysink[row0 + 1] = a1; ysink[row0 + 2] = a2; ysink[row0 + 3] = a3;
        }
        return;
    }

    device const block_q4_0* W;
    device const float* x;
    device float* y;
    uint row0;
    if (grow < 3072) {
        W = Wq; x = xq; y = yq; row0 = grow;
    } else if (grow < 6144) {
        W = Wgate; x = xq; y = ygate; row0 = grow - 3072;
    } else if (grow < 6528) {
        W = Wr; x = xq; y = yr; row0 = grow - 6144;
    } else if (grow < 7576) {
        W = Wk; x = xk; y = yk; row0 = grow - 6552;
    } else if (grow < 8600) {
        W = Wv; x = xv; y = yv; row0 = grow - 7576;
    } else {
        return;
    }

    uint q4_off = (lane & 3) << 2;
    device const block_q4_0* w0 = W + (ulong)row0 * nb;
    device const block_q4_0* w1 = W + (ulong)(row0 + 1) * nb;
    device const block_q4_0* w2 = W + (ulong)(row0 + 2) * nb;
    device const block_q4_0* w3 = W + (ulong)(row0 + 3) * nb;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = b_lane; b < nb; b += 8) {
        uint xbase = b << 5;
        float4 x_lo = *(device const float4*)(x + xbase + q4_off);
        float4 x_hi = *(device const float4*)(x + xbase + 16 + q4_off);
        a0 += dot_q4_0_8(w0 + b, q4_off, x_lo, x_hi);
        a1 += dot_q4_0_8(w1 + b, q4_off, x_lo, x_hi);
        a2 += dot_q4_0_8(w2 + b, q4_off, x_lo, x_hi);
        a3 += dot_q4_0_8(w3 + b, q4_off, x_lo, x_hi);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0) {
        y[row0] = a0; y[row0 + 1] = a1; y[row0 + 2] = a2; y[row0 + 3] = a3;
    }
}

kernel void q4_0_matmul_batch(
    device const block_q4_0* W [[buffer(0)]],
    device const float* X      [[buffer(1)]], // [B, K]
    device float* Y            [[buffer(2)]], // [B, N]
    constant uint& B           [[buffer(3)]],
    constant uint& N           [[buffer(4)]],
    constant uint& K           [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid.x * 2 + sg) * 4;
    uint t0 = tgid.y * 4;
    if (row0 >= N || t0 >= B) return;

    uint nb = K >> 5;
    uint b_lane = lane >> 2;
    uint q4_off = (lane & 3) << 2;

    uint r1 = min(row0 + 1, N - 1);
    uint r2 = min(row0 + 2, N - 1);
    uint r3 = min(row0 + 3, N - 1);
    uint t1 = min(t0 + 1, B - 1);
    uint t2 = min(t0 + 2, B - 1);
    uint t3 = min(t0 + 3, B - 1);

    device const block_q4_0* w[4] = {
        W + (ulong)row0 * nb,
        W + (ulong)r1 * nb,
        W + (ulong)r2 * nb,
        W + (ulong)r3 * nb
    };
    device const float* xp0 = X + (ulong)t0 * K;
    device const float* xp1 = X + (ulong)t1 * K;
    device const float* xp2 = X + (ulong)t2 * K;
    device const float* xp3 = X + (ulong)t3 * K;

    float acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

    for (uint b = b_lane; b < nb; b += 8) {
        uint xbase = b << 5;
        float4 x0l = *(device const float4*)(xp0 + xbase + q4_off), x0h = *(device const float4*)(xp0 + xbase + 16 + q4_off);
        float4 x1l = *(device const float4*)(xp1 + xbase + q4_off), x1h = *(device const float4*)(xp1 + xbase + 16 + q4_off);
        float4 x2l = *(device const float4*)(xp2 + xbase + q4_off), x2h = *(device const float4*)(xp2 + xbase + 16 + q4_off);
        float4 x3l = *(device const float4*)(xp3 + xbase + q4_off), x3h = *(device const float4*)(xp3 + xbase + 16 + q4_off);

        for (uint ri = 0; ri < 4; ++ri) {
            device const block_q4_0* blk = w[ri] + b;
            float d = float(blk->d);
            ushort2 u = *(device const ushort2*)(blk->qs + q4_off);
            uchar b0 = u.x & 0xFFu, b1 = u.x >> 8, b2 = u.y & 0xFFu, b3 = u.y >> 8;
            float4 ql = float4(float(int(b0&0xFu)-8), float(int(b1&0xFu)-8), float(int(b2&0xFu)-8), float(int(b3&0xFu)-8));
            float4 qh = float4(float(int(b0>>4)-8), float(int(b1>>4)-8), float(int(b2>>4)-8), float(int(b3>>4)-8));
            acc[ri][0] += d * (dot(x0l, ql) + dot(x0h, qh));
            acc[ri][1] += d * (dot(x1l, ql) + dot(x1h, qh));
            acc[ri][2] += d * (dot(x2l, ql) + dot(x2h, qh));
            acc[ri][3] += d * (dot(x3l, ql) + dot(x3h, qh));
        }
    }

    for (uint ri = 0; ri < 4; ++ri) {
        float v0 = simd_sum(acc[ri][0]);
        float v1 = simd_sum(acc[ri][1]);
        float v2 = simd_sum(acc[ri][2]);
        float v3 = simd_sum(acc[ri][3]);
        if (lane == 0 && (row0 + ri) < N) {
            Y[(ulong)t0 * N + row0 + ri] = v0;
            if (t0 + 1 < B) Y[(ulong)(t0 + 1) * N + row0 + ri] = v1;
            if (t0 + 2 < B) Y[(ulong)(t0 + 2) * N + row0 + ri] = v2;
            if (t0 + 3 < B) Y[(ulong)(t0 + 3) * N + row0 + ri] = v3;
        }
    }
}

kernel void q4_0_matmul_mma(
    device const block_q4_0* W [[buffer(0)]],
    device const float* X      [[buffer(1)]], // [B, K]
    device float* Y            [[buffer(2)]], // [B, N]
    constant uint& B           [[buffer(3)]],
    constant uint& N           [[buffer(4)]],
    constant uint& K           [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]]
) {
    uint n0 = tgid.x * 32;
    uint b0 = tgid.y * 32;
    if (n0 >= N || b0 >= B) return;

    threadgroup half sa[32 * 32];
    threadgroup half sb[32 * 32];
    threadgroup float sc[32 * 32];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint nb = K >> 5;
    uint r_load = tid >> 2;
    uint c4_load = (tid & 3) << 2;
    uint c8_load = (tid & 3) << 3;
    uint sg_m = sg >> 1;
    uint sg_n = sg & 1;

    uint row_x = b0 + r_load;
    uint row_w = n0 + r_load;
    bool valid_x = row_x < B;
    bool valid_w = row_w < N;
    device const float* xp = valid_x ? (X + (ulong)row_x * K) : X;
    device const block_q4_0* wp = valid_w ? (W + (ulong)row_w * nb) : W;

    for (uint kb = 0; kb < nb; ++kb) {
        uint xoff = (kb << 5) + c8_load;
        threadgroup half* da = sa + r_load * 32 + c8_load;
        if (valid_x) {
            float4 v0 = *(device const float4*)(xp + xoff);
            float4 v1 = *(device const float4*)(xp + xoff + 4);
            da[0] = half(v0.x); da[1] = half(v0.y); da[2] = half(v0.z); da[3] = half(v0.w);
            da[4] = half(v1.x); da[5] = half(v1.y); da[6] = half(v1.z); da[7] = half(v1.w);
        } else {
            for (uint i = 0; i < 8; ++i) da[i] = half(0.0f);
        }

        threadgroup half* dbl = sb + r_load * 32 + c4_load;
        threadgroup half* dbh = sb + r_load * 32 + 16 + c4_load;
        if (valid_w) {
            device const block_q4_0* blk = wp + kb;
            half d = blk->d;
            ushort2 u = *(device const ushort2*)(blk->qs + c4_load);
            uchar b0 = u.x & 0xFFu, b1 = u.x >> 8, b2 = u.y & 0xFFu, b3 = u.y >> 8;
            dbl[0] = half(int(b0 & 0xFu) - 8) * d; dbh[0] = half(int(b0 >> 4) - 8) * d;
            dbl[1] = half(int(b1 & 0xFu) - 8) * d; dbh[1] = half(int(b1 >> 4) - 8) * d;
            dbl[2] = half(int(b2 & 0xFu) - 8) * d; dbh[2] = half(int(b2 >> 4) - 8) * d;
            dbl[3] = half(int(b3 & 0xFu) - 8) * d; dbh[3] = half(int(b3 >> 4) - 8) * d;
        } else {
            for (uint i = 0; i < 4; ++i) { dbl[i] = half(0.0f); dbh[i] = half(0.0f); }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, sa + (sg_m * 16) * 32 + kk, 32, ulong2(0, 0), false);
            simdgroup_load(ma1, sa + (sg_m * 16 + 8) * 32 + kk, 32, ulong2(0, 0), false);
            simdgroup_load(mb0, sb + (sg_n * 16) * 32 + kk, 32, ulong2(0, 0), true);
            simdgroup_load(mb1, sb + (sg_n * 16 + 8) * 32 + kk, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
            simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
            simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
            simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, sc + (sg_m * 16) * 32 + (sg_n * 16), 32);
    simdgroup_store(acc01, sc + (sg_m * 16) * 32 + (sg_n * 16 + 8), 32);
    simdgroup_store(acc10, sc + (sg_m * 16 + 8) * 32 + (sg_n * 16), 32);
    simdgroup_store(acc11, sc + (sg_m * 16 + 8) * 32 + (sg_n * 16 + 8), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_x) {
        device float* yp = Y + (ulong)row_x * N + n0 + c8_load;
        threadgroup const float* src = sc + r_load * 32 + c8_load;
        for (uint i = 0; i < 8; ++i) {
            if (n0 + c8_load + i < N) yp[i] = src[i];
        }
    }
}

// ============================================================================
// 26. Native IQ4_NL MoE Expert Kernels (GGML type 20: 18 bytes/32 weights + 16-entry LUT)
// ============================================================================
constant short kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline float dot_iq4_nl_8(
    device const block_q4_0* blk,
    uint q4_off,
    float4 x_lo,
    float4 x_hi
) {
    float d = float(blk->d);
    ushort2 u = *(device const ushort2*)(blk->qs + q4_off);
    uchar b0 = u.x & 0xFFu, b1 = u.x >> 8;
    uchar b2 = u.y & 0xFFu, b3 = u.y >> 8;
    float4 q_lo = float4(float(kvalues_iq4nl[b0 & 0xFu]), float(kvalues_iq4nl[b1 & 0xFu]),
                         float(kvalues_iq4nl[b2 & 0xFu]), float(kvalues_iq4nl[b3 & 0xFu]));
    float4 q_hi = float4(float(kvalues_iq4nl[b0 >> 4]), float(kvalues_iq4nl[b1 >> 4]),
                         float(kvalues_iq4nl[b2 >> 4]), float(kvalues_iq4nl[b3 >> 4]));
    return d * (dot(x_lo, q_lo) + dot(x_hi, q_hi));
}

inline float dot_iq4_nl_8_tg(
    device const block_q4_0* blk,
    uint q4_off,
    float4 x_lo,
    float4 x_hi,
    threadgroup const float* lut
) {
    float d = float(blk->d);
    ushort2 u = *(device const ushort2*)(blk->qs + q4_off);
    uchar b0 = u.x & 0xFFu, b1 = u.x >> 8;
    uchar b2 = u.y & 0xFFu, b3 = u.y >> 8;
    float4 q_lo = float4(lut[b0 & 0xFu], lut[b1 & 0xFu], lut[b2 & 0xFu], lut[b3 & 0xFu]);
    float4 q_hi = float4(lut[b0 >> 4], lut[b1 >> 4], lut[b2 >> 4], lut[b3 >> 4]);
    return d * (dot(x_lo, q_lo) + dot(x_hi, q_hi));
}

kernel void moe_gate_up_situ_iq4_nl(
    device const block_q4_0* W_gu [[buffer(0)]],
    device const float* X         [[buffer(1)]],
    device const uint* top_idx    [[buffer(2)]],
    device float* act             [[buffer(3)]],
    constant uint& inter          [[buffer(4)]],
    constant uint& K              [[buffer(5)]],
    constant float& gate_cap      [[buffer(6)]],
    constant float& up_cap        [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup float lut[16];
    if (tid < 16) lut[tid] = float(kvalues_iq4nl[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k_slot = tgid.y;
    uint row0 = (tgid.x * 2 + sg) * 2;
    if (row0 >= inter) return;
    uint row1 = min(row0 + 1, inter - 1);

    uint expert = top_idx[k_slot];
    uint nb = K >> 5;
    ulong exp_base = (ulong)expert * (2 * inter) * nb;
    device const block_q4_0* wg0 = W_gu + exp_base + (ulong)row0 * nb;
    device const block_q4_0* wu0 = W_gu + exp_base + (ulong)(row0 + inter) * nb;
    device const block_q4_0* wg1 = W_gu + exp_base + (ulong)row1 * nb;
    device const block_q4_0* wu1 = W_gu + exp_base + (ulong)(row1 + inter) * nb;

    uint b_lane = lane >> 2;
    uint q4_off = (lane & 3) << 2;

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (uint b = b_lane; b < nb; b += 8) {
        uint xbase = b << 5;
        float4 x_lo = *(device const float4*)(X + xbase + q4_off);
        float4 x_hi = *(device const float4*)(X + xbase + 16 + q4_off);
        ag0 += dot_iq4_nl_8_tg(wg0 + b, q4_off, x_lo, x_hi, lut);
        au0 += dot_iq4_nl_8_tg(wu0 + b, q4_off, x_lo, x_hi, lut);
        ag1 += dot_iq4_nl_8_tg(wg1 + b, q4_off, x_lo, x_hi, lut);
        au1 += dot_iq4_nl_8_tg(wu1 + b, q4_off, x_lo, x_hi, lut);
    }

    float g0 = simd_sum(ag0), u0 = simd_sum(au0);
    float g1 = simd_sum(ag1), u1 = simd_sum(au1);
    if (lane == 0) {
        float sg0 = 1.0f / (1.0f + exp(-g0));
        act[k_slot * inter + row0] = (tanh(g0 / gate_cap) * gate_cap * sg0) * (tanh(u0 / up_cap) * up_cap);
        if (row0 + 1 < inter) {
            float sg1 = 1.0f / (1.0f + exp(-g1));
            act[k_slot * inter + row0 + 1] = (tanh(g1 / gate_cap) * gate_cap * sg1) * (tanh(u1 / up_cap) * up_cap);
        }
    }
}

kernel void moe_down_combine_iq4_nl(
    device const block_q4_0* W_down [[buffer(0)]],
    device const float* act         [[buffer(1)]],
    device const uint* top_idx      [[buffer(2)]],
    device const float* top_weights [[buffer(3)]],
    device float* out               [[buffer(4)]],
    constant uint& D                [[buffer(5)]],
    constant uint& inter            [[buffer(6)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup float lut[16];
    if (tid < 16) lut[tid] = float(kvalues_iq4nl[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tgid * 2 + sg) * 4;
    if (row0 >= D) return;
    uint r1 = min(row0 + 1, D - 1);
    uint r2 = min(row0 + 2, D - 1);
    uint r3 = min(row0 + 3, D - 1);

    uint nb = inter >> 5;
    uint b_lane = lane >> 2;
    uint q4_off = (lane & 3) << 2;

    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (uint k_slot = 0; k_slot < 8; ++k_slot) {
        uint expert = top_idx[k_slot];
        float w = top_weights[k_slot];
        ulong ebase = (ulong)expert * D * nb;
        device const block_q4_0* w0 = W_down + ebase + (ulong)row0 * nb;
        device const block_q4_0* w1 = W_down + ebase + (ulong)r1 * nb;
        device const block_q4_0* w2 = W_down + ebase + (ulong)r2 * nb;
        device const block_q4_0* w3 = W_down + ebase + (ulong)r3 * nb;
        device const float* ap = act + k_slot * inter;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint b = b_lane; b < nb; b += 8) {
            uint xbase = b << 5;
            float4 x_lo = *(device const float4*)(ap + xbase + q4_off);
            float4 x_hi = *(device const float4*)(ap + xbase + 16 + q4_off);
            a0 += dot_iq4_nl_8_tg(w0 + b, q4_off, x_lo, x_hi, lut);
            a1 += dot_iq4_nl_8_tg(w1 + b, q4_off, x_lo, x_hi, lut);
            a2 += dot_iq4_nl_8_tg(w2 + b, q4_off, x_lo, x_hi, lut);
            a3 += dot_iq4_nl_8_tg(w3 + b, q4_off, x_lo, x_hi, lut);
        }
        t0 += w * simd_sum(a0);
        t1 += w * simd_sum(a1);
        t2 += w * simd_sum(a2);
        t3 += w * simd_sum(a3);
    }
    if (lane == 0) {
        out[row0] = t0;
        if (row0 + 1 < D) out[row0 + 1] = t1;
        if (row0 + 2 < D) out[row0 + 2] = t2;
        if (row0 + 3 < D) out[row0 + 3] = t3;
    }
}

kernel void moe_gate_up_situ_grouped_iq4_nl(
    device const block_q4_0* W_gu  [[buffer(0)]],
    device const float* X          [[buffer(1)]],
    device const uint* exp_counts  [[buffer(2)]],
    device const uint* exp_offsets [[buffer(3)]],
    device const uint* s_tokens    [[buffer(4)]],
    device const uint* s_kslots    [[buffer(5)]],
    device float* act              [[buffer(6)]],
    constant uint& inter           [[buffer(7)]],
    constant uint& K               [[buffer(8)]],
    constant float& gate_cap       [[buffer(9)]],
    constant float& up_cap         [[buffer(10)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint expert = tgid.y;
    uint cnt = exp_counts[expert];
    if (cnt == 0) return;

    uint row0 = (tgid.x * 2 + sg) * 2;
    if (row0 >= inter) return;
    uint row1 = min(row0 + 1, inter - 1);

    uint nb = K >> 5;
    ulong exp_base = (ulong)expert * (2 * inter) * nb;
    device const block_q4_0* wg0 = W_gu + exp_base + (ulong)row0 * nb;
    device const block_q4_0* wu0 = W_gu + exp_base + (ulong)(row0 + inter) * nb;
    device const block_q4_0* wg1 = W_gu + exp_base + (ulong)row1 * nb;
    device const block_q4_0* wu1 = W_gu + exp_base + (ulong)(row1 + inter) * nb;

    uint off = exp_offsets[expert];
    uint b_lane = lane >> 2;
    uint q4_off = (lane & 3) << 2;

    for (uint c0 = 0; c0 < cnt; c0 += 4) {
        uint n_cur = min(4u, cnt - c0);
        uint t0 = s_tokens[off + c0];
        uint t1 = (n_cur > 1) ? s_tokens[off + c0 + 1] : t0;
        uint t2 = (n_cur > 2) ? s_tokens[off + c0 + 2] : t0;
        uint t3 = (n_cur > 3) ? s_tokens[off + c0 + 3] : t0;

        device const float* xp0 = X + (ulong)t0 * K;
        device const float* xp1 = X + (ulong)t1 * K;
        device const float* xp2 = X + (ulong)t2 * K;
        device const float* xp3 = X + (ulong)t3 * K;

        float ag0[4] = {0,0,0,0}, au0[4] = {0,0,0,0};
        float ag1[4] = {0,0,0,0}, au1[4] = {0,0,0,0};

        for (uint b = b_lane; b < nb; b += 8) {
            uint xbase = b << 5;
            float4 x0l = *(device const float4*)(xp0 + xbase + q4_off), x0h = *(device const float4*)(xp0 + xbase + 16 + q4_off);
            float4 x1l = *(device const float4*)(xp1 + xbase + q4_off), x1h = *(device const float4*)(xp1 + xbase + 16 + q4_off);
            float4 x2l = *(device const float4*)(xp2 + xbase + q4_off), x2h = *(device const float4*)(xp2 + xbase + 16 + q4_off);
            float4 x3l = *(device const float4*)(xp3 + xbase + q4_off), x3h = *(device const float4*)(xp3 + xbase + 16 + q4_off);

            #define UNPACK_IQ4NL_AND_ACC(Wptr, acc_arr) { \
                device const block_q4_0* blk = (Wptr) + b; \
                float d = float(blk->d); \
                ushort2 u = *(device const ushort2*)(blk->qs + q4_off); \
                uchar b0 = u.x & 0xFFu, b1 = u.x >> 8, b2 = u.y & 0xFFu, b3 = u.y >> 8; \
                float4 ql = float4(float(kvalues_iq4nl[b0&0xFu]), float(kvalues_iq4nl[b1&0xFu]), float(kvalues_iq4nl[b2&0xFu]), float(kvalues_iq4nl[b3&0xFu])); \
                float4 qh = float4(float(kvalues_iq4nl[b0>>4]), float(kvalues_iq4nl[b1>>4]), float(kvalues_iq4nl[b2>>4]), float(kvalues_iq4nl[b3>>4])); \
                acc_arr[0] += d * (dot(x0l, ql) + dot(x0h, qh)); \
                if (n_cur > 1) acc_arr[1] += d * (dot(x1l, ql) + dot(x1h, qh)); \
                if (n_cur > 2) acc_arr[2] += d * (dot(x2l, ql) + dot(x2h, qh)); \
                if (n_cur > 3) acc_arr[3] += d * (dot(x3l, ql) + dot(x3h, qh)); \
            }
            UNPACK_IQ4NL_AND_ACC(wg0, ag0);
            UNPACK_IQ4NL_AND_ACC(wu0, au0);
            UNPACK_IQ4NL_AND_ACC(wg1, ag1);
            UNPACK_IQ4NL_AND_ACC(wu1, au1);
            #undef UNPACK_IQ4NL_AND_ACC
        }

        for (uint ci = 0; ci < n_cur; ++ci) {
            float g0 = simd_sum(ag0[ci]);
            float u0 = simd_sum(au0[ci]);
            float g1 = simd_sum(ag1[ci]);
            float u1 = simd_sum(au1[ci]);
            if (lane == 0) {
                uint tok = s_tokens[off + c0 + ci];
                uint ks  = s_kslots[off + c0 + ci];
                ulong base = ((ulong)tok * 8 + ks) * inter;
                float sg0 = 1.0f / (1.0f + exp(-g0));
                act[base + row0] = (tanh(g0 / gate_cap) * gate_cap * sg0) * (tanh(u0 / up_cap) * up_cap);
                if (row0 + 1 < inter) {
                    float sg1 = 1.0f / (1.0f + exp(-g1));
                    act[base + row0 + 1] = (tanh(g1 / gate_cap) * gate_cap * sg1) * (tanh(u1 / up_cap) * up_cap);
                }
            }
        }
    }
}

kernel void moe_down_grouped_iq4_nl(
    device const block_q4_0* W_down [[buffer(0)]],
    device const float* act         [[buffer(1)]],
    device const uint* exp_counts   [[buffer(2)]],
    device const uint* exp_offsets  [[buffer(3)]],
    device const uint* s_tokens     [[buffer(4)]],
    device const uint* s_kslots     [[buffer(5)]],
    device const float* s_weights   [[buffer(6)]],
    device float* partials          [[buffer(7)]],
    constant uint& D                [[buffer(8)]],
    constant uint& inter            [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint expert = tgid.y;
    uint cnt = exp_counts[expert];
    if (cnt == 0) return;

    uint row0 = (tgid.x * 2 + sg) * 4;
    if (row0 >= D) return;
    uint r1 = min(row0 + 1, D - 1);
    uint r2 = min(row0 + 2, D - 1);
    uint r3 = min(row0 + 3, D - 1);

    uint nb = inter >> 5;
    ulong ebase = (ulong)expert * D * nb;
    device const block_q4_0* w[4] = {
        W_down + ebase + (ulong)row0 * nb,
        W_down + ebase + (ulong)r1 * nb,
        W_down + ebase + (ulong)r2 * nb,
        W_down + ebase + (ulong)r3 * nb
    };

    uint off = exp_offsets[expert];
    uint b_lane = lane >> 2;
    uint q4_off = (lane & 3) << 2;

    for (uint c0 = 0; c0 < cnt; c0 += 4) {
        uint n_cur = min(4u, cnt - c0);
        uint t0 = s_tokens[off + c0], k0 = s_kslots[off + c0];
        uint t1 = (n_cur > 1) ? s_tokens[off + c0 + 1] : t0, k1 = (n_cur > 1) ? s_kslots[off + c0 + 1] : k0;
        uint t2 = (n_cur > 2) ? s_tokens[off + c0 + 2] : t0, k2 = (n_cur > 2) ? s_kslots[off + c0 + 2] : k0;
        uint t3 = (n_cur > 3) ? s_tokens[off + c0 + 3] : t0, k3 = (n_cur > 3) ? s_kslots[off + c0 + 3] : k0;

        device const float* ap0 = act + ((ulong)t0 * 8 + k0) * inter;
        device const float* ap1 = act + ((ulong)t1 * 8 + k1) * inter;
        device const float* ap2 = act + ((ulong)t2 * 8 + k2) * inter;
        device const float* ap3 = act + ((ulong)t3 * 8 + k3) * inter;

        float acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

        for (uint b = b_lane; b < nb; b += 8) {
            uint xbase = b << 5;
            float4 x0l = *(device const float4*)(ap0 + xbase + q4_off), x0h = *(device const float4*)(ap0 + xbase + 16 + q4_off);
            float4 x1l = *(device const float4*)(ap1 + xbase + q4_off), x1h = *(device const float4*)(ap1 + xbase + 16 + q4_off);
            float4 x2l = *(device const float4*)(ap2 + xbase + q4_off), x2h = *(device const float4*)(ap2 + xbase + 16 + q4_off);
            float4 x3l = *(device const float4*)(ap3 + xbase + q4_off), x3h = *(device const float4*)(ap3 + xbase + 16 + q4_off);

            for (uint ri = 0; ri < 4; ++ri) {
                device const block_q4_0* blk = w[ri] + b;
                float d = float(blk->d);
                ushort2 u = *(device const ushort2*)(blk->qs + q4_off);
                uchar b0 = u.x & 0xFFu, b1 = u.x >> 8, b2 = u.y & 0xFFu, b3 = u.y >> 8;
                float4 ql = float4(float(kvalues_iq4nl[b0&0xFu]), float(kvalues_iq4nl[b1&0xFu]), float(kvalues_iq4nl[b2&0xFu]), float(kvalues_iq4nl[b3&0xFu]));
                float4 qh = float4(float(kvalues_iq4nl[b0>>4]), float(kvalues_iq4nl[b1>>4]), float(kvalues_iq4nl[b2>>4]), float(kvalues_iq4nl[b3>>4]));
                acc[ri][0] += d * (dot(x0l, ql) + dot(x0h, qh));
                if (n_cur > 1) acc[ri][1] += d * (dot(x1l, ql) + dot(x1h, qh));
                if (n_cur > 2) acc[ri][2] += d * (dot(x2l, ql) + dot(x2h, qh));
                if (n_cur > 3) acc[ri][3] += d * (dot(x3l, ql) + dot(x3h, qh));
            }
        }

        for (uint ci = 0; ci < n_cur; ++ci) {
            float wt = s_weights[off + c0 + ci];
            uint tok = s_tokens[off + c0 + ci];
            uint ks  = s_kslots[off + c0 + ci];
            ulong pbase = ((ulong)tok * 8 + ks) * D;
            for (uint ri = 0; ri < 4; ++ri) {
                float v = simd_sum(acc[ri][ci]);
                if (lane == 0 && (row0 + ri) < D) {
                    partials[pbase + row0 + ri] = wt * v;
                }
            }
        }
    }
}

kernel void moe_gate_up_situ_mma_iq4_nl(
    device const block_q4_0* W_gu  [[buffer(0)]],
    device const float* X          [[buffer(1)]],
    device const uint* exp_counts  [[buffer(2)]],
    device const uint* exp_offsets [[buffer(3)]],
    device const uint* s_tokens    [[buffer(4)]],
    device const uint* s_kslots    [[buffer(5)]],
    device float* act              [[buffer(6)]],
    constant uint& inter           [[buffer(7)]],
    constant uint& K               [[buffer(8)]],
    constant float& gate_cap       [[buffer(9)]],
    constant float& up_cap         [[buffer(10)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]]
) {
    uint expert = tgid.y;
    uint cnt = exp_counts[expert];
    if (cnt == 0) return;

    uint n0 = tgid.x * 32;
    if (n0 >= inter) return;

    threadgroup half sa[32 * 32];
    threadgroup half sbg[32 * 32];
    threadgroup half sbu[32 * 32];
    threadgroup float scg[32 * 32];
    threadgroup float scu[32 * 32];

    uint nb = K >> 5;
    uint off = exp_offsets[expert];
    uint r_load = tid >> 2;
    uint c4_load = (tid & 3) << 2;
    uint c8_load = (tid & 3) << 3;
    uint sg_m = sg >> 1;
    uint sg_n = sg & 1;

    uint row_w = n0 + r_load;
    bool valid_w = row_w < inter;
    ulong exp_base = (ulong)expert * (2 * inter) * nb;
    device const block_q4_0* wg = valid_w ? (W_gu + exp_base + (ulong)row_w * nb) : W_gu;
    device const block_q4_0* wu = valid_w ? (W_gu + exp_base + (ulong)(row_w + inter) * nb) : W_gu;

    for (uint c0 = 0; c0 < cnt; c0 += 32) {
        uint n_cur = min(32u, cnt - c0);
        bool valid_x = r_load < n_cur;
        uint tok = valid_x ? s_tokens[off + c0 + r_load] : 0;
        uint ks  = valid_x ? s_kslots[off + c0 + r_load] : 0;
        device const float* xp = X + (ulong)tok * K;

        simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint kb = 0; kb < nb; ++kb) {
            uint xoff = (kb << 5) + c8_load;
            threadgroup half* da = sa + r_load * 32 + c8_load;
            if (valid_x) {
                float4 v0 = *(device const float4*)(xp + xoff);
                float4 v1 = *(device const float4*)(xp + xoff + 4);
                da[0] = half(v0.x); da[1] = half(v0.y); da[2] = half(v0.z); da[3] = half(v0.w);
                da[4] = half(v1.x); da[5] = half(v1.y); da[6] = half(v1.z); da[7] = half(v1.w);
            } else {
                for (uint i = 0; i < 8; ++i) da[i] = half(0.0f);
            }

            threadgroup half* dgl = sbg + r_load * 32 + c4_load;
            threadgroup half* dgh = sbg + r_load * 32 + 16 + c4_load;
            threadgroup half* dul = sbu + r_load * 32 + c4_load;
            threadgroup half* duh = sbu + r_load * 32 + 16 + c4_load;
            if (valid_w) {
                device const block_q4_0* bg = wg + kb;
                half dg_s = bg->d;
                ushort2 ug = *(device const ushort2*)(bg->qs + c4_load);
                uchar g0b = ug.x & 0xFFu, g1b = ug.x >> 8, g2b = ug.y & 0xFFu, g3b = ug.y >> 8;
                dgl[0] = half(kvalues_iq4nl[g0b & 0xFu]) * dg_s; dgh[0] = half(kvalues_iq4nl[g0b >> 4]) * dg_s;
                dgl[1] = half(kvalues_iq4nl[g1b & 0xFu]) * dg_s; dgh[1] = half(kvalues_iq4nl[g1b >> 4]) * dg_s;
                dgl[2] = half(kvalues_iq4nl[g2b & 0xFu]) * dg_s; dgh[2] = half(kvalues_iq4nl[g2b >> 4]) * dg_s;
                dgl[3] = half(kvalues_iq4nl[g3b & 0xFu]) * dg_s; dgh[3] = half(kvalues_iq4nl[g3b >> 4]) * dg_s;

                device const block_q4_0* bu = wu + kb;
                half du_s = bu->d;
                ushort2 uu = *(device const ushort2*)(bu->qs + c4_load);
                uchar u0b = uu.x & 0xFFu, u1b = uu.x >> 8, u2b = uu.y & 0xFFu, u3b = uu.y >> 8;
                dul[0] = half(kvalues_iq4nl[u0b & 0xFu]) * du_s; duh[0] = half(kvalues_iq4nl[u0b >> 4]) * du_s;
                dul[1] = half(kvalues_iq4nl[u1b & 0xFu]) * du_s; duh[1] = half(kvalues_iq4nl[u1b >> 4]) * du_s;
                dul[2] = half(kvalues_iq4nl[u2b & 0xFu]) * du_s; duh[2] = half(kvalues_iq4nl[u2b >> 4]) * du_s;
                dul[3] = half(kvalues_iq4nl[u3b & 0xFu]) * du_s; duh[3] = half(kvalues_iq4nl[u3b >> 4]) * du_s;
            } else {
                for (uint i = 0; i < 4; ++i) {
                    dgl[i] = half(0.0f); dgh[i] = half(0.0f);
                    dul[i] = half(0.0f); duh[i] = half(0.0f);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 ma0, ma1, mg0, mg1, mu0, mu1;
                simdgroup_load(ma0, sa + (sg_m * 16) * 32 + kk, 32, ulong2(0, 0), false);
                simdgroup_load(ma1, sa + (sg_m * 16 + 8) * 32 + kk, 32, ulong2(0, 0), false);
                simdgroup_load(mg0, sbg + (sg_n * 16) * 32 + kk, 32, ulong2(0, 0), true);
                simdgroup_load(mg1, sbg + (sg_n * 16 + 8) * 32 + kk, 32, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(g00, ma0, mg0, g00);
                simdgroup_multiply_accumulate(g01, ma0, mg1, g01);
                simdgroup_multiply_accumulate(g10, ma1, mg0, g10);
                simdgroup_multiply_accumulate(g11, ma1, mg1, g11);
                simdgroup_load(mu0, sbu + (sg_n * 16) * 32 + kk, 32, ulong2(0, 0), true);
                simdgroup_load(mu1, sbu + (sg_n * 16 + 8) * 32 + kk, 32, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(u00, ma0, mu0, u00);
                simdgroup_multiply_accumulate(u01, ma0, mu1, u01);
                simdgroup_multiply_accumulate(u10, ma1, mu0, u10);
                simdgroup_multiply_accumulate(u11, ma1, mu1, u11);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(g00, scg + (sg_m * 16) * 32 + (sg_n * 16), 32);
        simdgroup_store(g01, scg + (sg_m * 16) * 32 + (sg_n * 16 + 8), 32);
        simdgroup_store(g10, scg + (sg_m * 16 + 8) * 32 + (sg_n * 16), 32);
        simdgroup_store(g11, scg + (sg_m * 16 + 8) * 32 + (sg_n * 16 + 8), 32);
        simdgroup_store(u00, scu + (sg_m * 16) * 32 + (sg_n * 16), 32);
        simdgroup_store(u01, scu + (sg_m * 16) * 32 + (sg_n * 16 + 8), 32);
        simdgroup_store(u10, scu + (sg_m * 16 + 8) * 32 + (sg_n * 16), 32);
        simdgroup_store(u11, scu + (sg_m * 16 + 8) * 32 + (sg_n * 16 + 8), 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_x) {
            device float* dst = act + ((ulong)tok * 8 + ks) * inter + n0 + c8_load;
            threadgroup const float* pg = scg + r_load * 32 + c8_load;
            threadgroup const float* pu = scu + r_load * 32 + c8_load;
            for (uint i = 0; i < 8; ++i) {
                if (n0 + c8_load + i < inter) {
                    float gv = pg[i];
                    float uv = pu[i];
                    float sgv = 1.0f / (1.0f + exp(-gv));
                    dst[i] = (tanh(gv / gate_cap) * gate_cap * sgv) * (tanh(uv / up_cap) * up_cap);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void moe_down_mma_iq4_nl(
    device const block_q4_0* W_down [[buffer(0)]],
    device const float* act         [[buffer(1)]],
    device const uint* exp_counts   [[buffer(2)]],
    device const uint* exp_offsets  [[buffer(3)]],
    device const uint* s_tokens     [[buffer(4)]],
    device const uint* s_kslots     [[buffer(5)]],
    device const float* s_weights   [[buffer(6)]],
    device float* partials          [[buffer(7)]],
    constant uint& D                [[buffer(8)]],
    constant uint& inter            [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]]
) {
    uint expert = tgid.y;
    uint cnt = exp_counts[expert];
    if (cnt == 0) return;

    uint n0 = tgid.x * 32;
    if (n0 >= D) return;

    threadgroup half sa[32 * 32];
    threadgroup half sb[32 * 32];
    threadgroup float sc[32 * 32];

    uint nb = inter >> 5;
    uint off = exp_offsets[expert];
    uint r_load = tid >> 2;
    uint c4_load = (tid & 3) << 2;
    uint c8_load = (tid & 3) << 3;
    uint sg_m = sg >> 1;
    uint sg_n = sg & 1;

    uint row_w = n0 + r_load;
    bool valid_w = row_w < D;
    ulong ebase = (ulong)expert * D * nb;
    device const block_q4_0* wp = valid_w ? (W_down + ebase + (ulong)row_w * nb) : W_down;

    for (uint c0 = 0; c0 < cnt; c0 += 32) {
        uint n_cur = min(32u, cnt - c0);
        bool valid_x = r_load < n_cur;
        uint tok = valid_x ? s_tokens[off + c0 + r_load] : 0;
        uint ks  = valid_x ? s_kslots[off + c0 + r_load] : 0;
        float wt = valid_x ? s_weights[off + c0 + r_load] : 0.0f;
        device const float* ap = act + ((ulong)tok * 8 + ks) * inter;

        simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint kb = 0; kb < nb; ++kb) {
            uint xoff = (kb << 5) + c8_load;
            threadgroup half* da = sa + r_load * 32 + c8_load;
            if (valid_x) {
                float4 v0 = *(device const float4*)(ap + xoff);
                float4 v1 = *(device const float4*)(ap + xoff + 4);
                da[0] = half(v0.x); da[1] = half(v0.y); da[2] = half(v0.z); da[3] = half(v0.w);
                da[4] = half(v1.x); da[5] = half(v1.y); da[6] = half(v1.z); da[7] = half(v1.w);
            } else {
                for (uint i = 0; i < 8; ++i) da[i] = half(0.0f);
            }

            threadgroup half* dbl = sb + r_load * 32 + c4_load;
            threadgroup half* dbh = sb + r_load * 32 + 16 + c4_load;
            if (valid_w) {
                device const block_q4_0* blk = wp + kb;
                half d = blk->d;
                ushort2 u = *(device const ushort2*)(blk->qs + c4_load);
                uchar b0 = u.x & 0xFFu, b1 = u.x >> 8, b2 = u.y & 0xFFu, b3 = u.y >> 8;
                dbl[0] = half(kvalues_iq4nl[b0 & 0xFu]) * d; dbh[0] = half(kvalues_iq4nl[b0 >> 4]) * d;
                dbl[1] = half(kvalues_iq4nl[b1 & 0xFu]) * d; dbh[1] = half(kvalues_iq4nl[b1 >> 4]) * d;
                dbl[2] = half(kvalues_iq4nl[b2 & 0xFu]) * d; dbh[2] = half(kvalues_iq4nl[b2 >> 4]) * d;
                dbl[3] = half(kvalues_iq4nl[b3 & 0xFu]) * d; dbh[3] = half(kvalues_iq4nl[b3 >> 4]) * d;
            } else {
                for (uint i = 0; i < 4; ++i) { dbl[i] = half(0.0f); dbh[i] = half(0.0f); }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 ma0, ma1, mb0, mb1;
                simdgroup_load(ma0, sa + (sg_m * 16) * 32 + kk, 32, ulong2(0, 0), false);
                simdgroup_load(ma1, sa + (sg_m * 16 + 8) * 32 + kk, 32, ulong2(0, 0), false);
                simdgroup_load(mb0, sb + (sg_n * 16) * 32 + kk, 32, ulong2(0, 0), true);
                simdgroup_load(mb1, sb + (sg_n * 16 + 8) * 32 + kk, 32, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
                simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
                simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
                simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc00, sc + (sg_m * 16) * 32 + (sg_n * 16), 32);
        simdgroup_store(acc01, sc + (sg_m * 16) * 32 + (sg_n * 16 + 8), 32);
        simdgroup_store(acc10, sc + (sg_m * 16 + 8) * 32 + (sg_n * 16), 32);
        simdgroup_store(acc11, sc + (sg_m * 16 + 8) * 32 + (sg_n * 16 + 8), 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_x) {
            device float* dst = partials + ((ulong)tok * 8 + ks) * D + n0 + c8_load;
            threadgroup const float* src = sc + r_load * 32 + c8_load;
            for (uint i = 0; i < 8; ++i) {
                if (n0 + c8_load + i < D) dst[i] = wt * src[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#ifdef INKLING_HAS_NAX
// ============================================================================
// Metal 4 TensorOps (NAX) 64x64x32 Prefill GEMMs (Runtime-Detected on M5+)
// ============================================================================

inline void nax_stage_q8_16(device const block_q8_0* blk, uint half_idx, threadgroup half* dst) {
    half d = blk->d;
    uint c0 = half_idx << 4;
    device const short* sp = (device const short*)(blk->qs + c0);
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        short s = sp[i];
        dst[c0 + i * 2]     = half(char(s & 0xFF)) * d;
        dst[c0 + i * 2 + 1] = half(char(s >> 8)) * d;
    }
}

inline void nax_stage_q4_16(device const block_q4_0* blk, uint half_idx, threadgroup half* dst) {
    half d = blk->d;
    uint c0 = half_idx << 3; // 0 or 8 bytes -> 8 low nibbles at c0..+8, 8 high nibbles at 16+c0..+8
    device const ushort* up = (device const ushort*)(blk->qs + c0);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        ushort u = up[i];
        uchar b0 = u & 0xFFu, b1 = u >> 8;
        dst[c0 + i * 2]          = half(int(b0 & 0xFu) - 8) * d;
        dst[16 + c0 + i * 2]     = half(int(b0 >> 4) - 8) * d;
        dst[c0 + i * 2 + 1]      = half(int(b1 & 0xFu) - 8) * d;
        dst[16 + c0 + i * 2 + 1] = half(int(b1 >> 4) - 8) * d;
    }
}

inline void nax_stage_iq4nl_16(device const block_q4_0* blk, uint half_idx, threadgroup half* dst) {
    half d = blk->d;
    uint c0 = half_idx << 3;
    device const ushort* up = (device const ushort*)(blk->qs + c0);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        ushort u = up[i];
        uchar b0 = u & 0xFFu, b1 = u >> 8;
        dst[c0 + i * 2]          = half(kvalues_iq4nl[b0 & 0xFu]) * d;
        dst[16 + c0 + i * 2]     = half(kvalues_iq4nl[b0 >> 4]) * d;
        dst[c0 + i * 2 + 1]      = half(kvalues_iq4nl[b1 & 0xFu]) * d;
        dst[16 + c0 + i * 2 + 1] = half(kvalues_iq4nl[b1 >> 4]) * d;
    }
}

inline void nax_stage_x_16(device const float* xp, uint k_off, uint half_idx, threadgroup half* dst) {
    uint c0 = half_idx << 4;
    device const float4* fp = (device const float4*)(xp + k_off + c0);
    threadgroup half4* hp = (threadgroup half4*)(dst + c0);
    hp[0] = half4(fp[0]);
    hp[1] = half4(fp[1]);
    hp[2] = half4(fp[2]);
    hp[3] = half4(fp[3]);
}

inline void nax_zero_16(uint half_idx, threadgroup half* dst) {
    uint c0 = half_idx << 4;
    threadgroup half4* hp = (threadgroup half4*)(dst + c0);
    hp[0] = half4(0.0h); hp[1] = half4(0.0h); hp[2] = half4(0.0h); hp[3] = half4(0.0h);
}

// Dense Q8_0 NAX GEMM: Y[B, N] = X[B, K] @ W[N, K]^T
// Tile: 64x64x32, 4 simdgroups (128 threads), 16 KB threadgroup memory.
// Dispatch: grid = ((N + 63) / 64, (B + 63) / 64, 1), tg = (128, 1, 1)
kernel void q8_0_matmul_nax(
    device const block_q8_0* W [[buffer(0)]],
    device const float* X      [[buffer(1)]],
    device float* Y            [[buffer(2)]],
    constant uint& B           [[buffer(3)]],
    constant uint& N           [[buffer(4)]],
    constant uint& K           [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    using namespace mpp::tensor_ops;
    uint n0 = tgid.x * 64u;
    uint b0 = tgid.y * 64u;
    if (n0 >= N || b0 >= B) return;

    threadgroup uint4 buf[1024]; // 16 KB
    threadgroup half* sa = (threadgroup half*)buf;            // [64 B][32 K] = 4 KB
    threadgroup half* sb = sa + 64 * 32;                      // [64 N][32 K] = 4 KB
    threadgroup float* sc = (threadgroup float*)buf;          // [64 B][64 N] = 16 KB

    auto tA = tensor(sa, dextents<int32_t, 2>(32, 64));
    auto tB = tensor(sb, dextents<int32_t, 2>(32, 64));
    matmul2d<matmul2d_descriptor(64, 64, 32, false, true, false,
                                 matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }

    uint nb = K >> 5;
    uint r = tid >> 1;      // 0..63
    uint h = tid & 1u;      // 0..1
    bool valid_x = (b0 + r) < B;
    bool valid_w = (n0 + r) < N;
    device const float* xp = valid_x ? (X + (ulong)(b0 + r) * K) : X;
    device const block_q8_0* wp = valid_w ? (W + (ulong)(n0 + r) * nb) : W;

    for (uint kb = 0; kb < nb; ++kb) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_x) nax_stage_x_16(xp, kb << 5, h, sa + r * 32u);
        else nax_zero_16(h, sa + r * 32u);
        if (valid_w) nax_stage_q8_16(wp + kb, h, sb + r * 32u);
        else nax_zero_16(h, sb + r * 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);
        mm.run(sA, sB, cT);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto tC = tensor(sc, dextents<int32_t, 2>(64, 64));
        auto sC = tC.slice(0, 0);
        cT.store(sC);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 64u * 64u; i += 128u) {
        uint lb = i >> 6, ln = i & 63u;
        uint gb = b0 + lb, gn = n0 + ln;
        if (gb < B && gn < N) Y[(ulong)gb * N + gn] = sc[lb * 64u + ln];
    }
}

// Dense Q4_0 NAX GEMM: Y[B, N] = X[B, K] @ W[N, K]^T
kernel void q4_0_matmul_nax(
    device const block_q4_0* W [[buffer(0)]],
    device const float* X      [[buffer(1)]],
    device float* Y            [[buffer(2)]],
    constant uint& B           [[buffer(3)]],
    constant uint& N           [[buffer(4)]],
    constant uint& K           [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    using namespace mpp::tensor_ops;
    uint n0 = tgid.x * 64u;
    uint b0 = tgid.y * 64u;
    if (n0 >= N || b0 >= B) return;

    threadgroup uint4 buf[1024];
    threadgroup half* sa = (threadgroup half*)buf;
    threadgroup half* sb = sa + 64 * 32;
    threadgroup float* sc = (threadgroup float*)buf;

    auto tA = tensor(sa, dextents<int32_t, 2>(32, 64));
    auto tB = tensor(sb, dextents<int32_t, 2>(32, 64));
    matmul2d<matmul2d_descriptor(64, 64, 32, false, true, false,
                                 matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }

    uint nb = K >> 5;
    uint r = tid >> 1;
    uint h = tid & 1u;
    bool valid_x = (b0 + r) < B;
    bool valid_w = (n0 + r) < N;
    device const float* xp = valid_x ? (X + (ulong)(b0 + r) * K) : X;
    device const block_q4_0* wp = valid_w ? (W + (ulong)(n0 + r) * nb) : W;

    for (uint kb = 0; kb < nb; ++kb) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_x) nax_stage_x_16(xp, kb << 5, h, sa + r * 32u);
        else nax_zero_16(h, sa + r * 32u);
        if (valid_w) nax_stage_q4_16(wp + kb, h, sb + r * 32u);
        else nax_zero_16(h, sb + r * 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);
        mm.run(sA, sB, cT);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto tC = tensor(sc, dextents<int32_t, 2>(64, 64));
        auto sC = tC.slice(0, 0);
        cT.store(sC);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 64u * 64u; i += 128u) {
        uint lb = i >> 6, ln = i & 63u;
        uint gb = b0 + lb, gn = n0 + ln;
        if (gb < B && gn < N) Y[(ulong)gb * N + gn] = sc[lb * 64u + ln];
    }
}

// Grouped MoE Gate+Up+SiTU NAX (64 tokens x 64 inter x 32 K), templated over quant type:
// QT: 0 = Q8_0, 1 = Q4_0, 2 = IQ4_NL
template <typename WBlk, int QT>
kernel void moe_gate_up_situ_nax_t(
    device const WBlk* W_gu        [[buffer(0)]],
    device const float* X          [[buffer(1)]],
    device const uint* exp_counts  [[buffer(2)]],
    device const uint* exp_offsets [[buffer(3)]],
    device const uint* s_tokens    [[buffer(4)]],
    device const uint* s_kslots    [[buffer(5)]],
    device float* act              [[buffer(6)]],
    constant uint& inter           [[buffer(7)]],
    constant uint& K               [[buffer(8)]],
    constant float& gate_cap       [[buffer(9)]],
    constant float& up_cap         [[buffer(10)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    using namespace mpp::tensor_ops;
    uint expert = tgid.y;
    uint cnt = exp_counts[expert];
    if (cnt == 0) return;

    uint n0 = tgid.x * 64u;
    if (n0 >= inter) return;

    threadgroup uint4 buf[1024]; // 16 KB
    threadgroup half* sa  = (threadgroup half*)buf;            // [64][32] = 4 KB
    threadgroup half* sbg = sa + 64 * 32;                      // [64][32] = 4 KB
    threadgroup half* sbu = sbg + 64 * 32;                     // [64][32] = 4 KB
    threadgroup float* sc = (threadgroup float*)buf;           // [64][64] = 16 KB (after loop)

    auto tA  = tensor(sa,  dextents<int32_t, 2>(32, 64));
    auto tBg = tensor(sbg, dextents<int32_t, 2>(32, 64));
    auto tBu = tensor(sbu, dextents<int32_t, 2>(32, 64));
    matmul2d<matmul2d_descriptor(64, 64, 32, false, true, false,
                                 matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm;

    uint nb = K >> 5;
    uint off = exp_offsets[expert];
    uint r = tid >> 1;
    uint h = tid & 1u;
    bool valid_w = (n0 + r) < inter;
    ulong exp_base = (ulong)expert * (2u * inter) * nb;
    device const WBlk* wg = valid_w ? (W_gu + exp_base + (ulong)(n0 + r) * nb) : W_gu;
    device const WBlk* wu = valid_w ? (W_gu + exp_base + (ulong)(n0 + r + inter) * nb) : W_gu;

    for (uint c0 = 0; c0 < cnt; c0 += 64u) {
        uint n_cur = min(64u, cnt - c0);
        bool valid_x = r < n_cur;
        uint tok = valid_x ? s_tokens[off + c0 + r] : 0u;
        device const float* xp = X + (ulong)tok * K;

        auto cG = mm.template get_destination_cooperative_tensor<decltype(tA), decltype(tBg), float>();
        auto cU = mm.template get_destination_cooperative_tensor<decltype(tA), decltype(tBu), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) { if (cG.is_valid_element(i)) cG[i] = 0.0f; }
        #pragma unroll
        for (uint16_t i = 0; i < cU.get_capacity(); ++i) { if (cU.is_valid_element(i)) cU[i] = 0.0f; }

        for (uint kb = 0; kb < nb; ++kb) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_x) nax_stage_x_16(xp, kb << 5, h, sa + r * 32u);
            else nax_zero_16(h, sa + r * 32u);
            if (valid_w) {
                if constexpr (QT == 0) {
                    nax_stage_q8_16(wg + kb, h, sbg + r * 32u);
                    nax_stage_q8_16(wu + kb, h, sbu + r * 32u);
                } else if constexpr (QT == 1) {
                    nax_stage_q4_16(wg + kb, h, sbg + r * 32u);
                    nax_stage_q4_16(wu + kb, h, sbu + r * 32u);
                } else {
                    nax_stage_iq4nl_16(wg + kb, h, sbg + r * 32u);
                    nax_stage_iq4nl_16(wu + kb, h, sbu + r * 32u);
                }
            } else {
                nax_zero_16(h, sbg + r * 32u);
                nax_zero_16(h, sbu + r * 32u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sA  = tA.slice(0, 0);
            auto sBg = tBg.slice(0, 0);
            auto sBu = tBu.slice(0, 0);
            mm.run(sA, sBg, cG);
            mm.run(sA, sBu, cU);
        }

        // Fuse SiTU directly in cooperative tensor registers!
        #pragma unroll
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                float gv = cG[i];
                float uv = cU[i];
                float sgv = 1.0f / (1.0f + exp(-gv));
                cG[i] = (tanh(gv / gate_cap) * gate_cap * sgv) * (tanh(uv / up_cap) * up_cap);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            auto tC = tensor(sc, dextents<int32_t, 2>(64, 64));
            auto sC = tC.slice(0, 0);
            cG.store(sC);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < n_cur * 64u; i += 128u) {
            uint lt = i >> 6, ln = i & 63u;
            uint gn = n0 + ln;
            if (gn < inter) {
                uint t_out = s_tokens[off + c0 + lt];
                uint ks_out = s_kslots[off + c0 + lt];
                act[((ulong)t_out * 8u + ks_out) * inter + gn] = sc[lt * 64u + ln];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Grouped MoE Down NAX (64 tokens x 64 D x 32 K), templated over quant type:
// QT: 0 = Q8_0, 1 = Q4_0, 2 = IQ4_NL
template <typename WBlk, int QT>
kernel void moe_down_nax_t(
    device const WBlk* W_down      [[buffer(0)]],
    device const float* act        [[buffer(1)]],
    device const uint* exp_counts  [[buffer(2)]],
    device const uint* exp_offsets [[buffer(3)]],
    device const uint* s_tokens    [[buffer(4)]],
    device const uint* s_kslots    [[buffer(5)]],
    device const float* s_weights  [[buffer(6)]],
    device float* partials         [[buffer(7)]],
    constant uint& D               [[buffer(8)]],
    constant uint& inter           [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    using namespace mpp::tensor_ops;
    uint expert = tgid.y;
    uint cnt = exp_counts[expert];
    if (cnt == 0) return;

    uint n0 = tgid.x * 64u;
    if (n0 >= D) return;

    threadgroup uint4 buf[1024]; // 16 KB
    threadgroup half* sa = (threadgroup half*)buf;
    threadgroup half* sb = sa + 64 * 32;
    threadgroup float* sc = (threadgroup float*)buf;

    auto tA = tensor(sa, dextents<int32_t, 2>(32, 64));
    auto tB = tensor(sb, dextents<int32_t, 2>(32, 64));
    matmul2d<matmul2d_descriptor(64, 64, 32, false, true, false,
                                 matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm;

    uint nb = inter >> 5;
    uint off = exp_offsets[expert];
    uint r = tid >> 1;
    uint h = tid & 1u;
    bool valid_w = (n0 + r) < D;
    ulong ebase = (ulong)expert * D * nb;
    device const WBlk* wp = valid_w ? (W_down + ebase + (ulong)(n0 + r) * nb) : W_down;

    for (uint c0 = 0; c0 < cnt; c0 += 64u) {
        uint n_cur = min(64u, cnt - c0);
        bool valid_x = r < n_cur;
        uint tok = valid_x ? s_tokens[off + c0 + r] : 0u;
        uint ks  = valid_x ? s_kslots[off + c0 + r] : 0u;
        device const float* ap = act + ((ulong)tok * 8u + ks) * inter;

        auto cT = mm.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }

        for (uint kb = 0; kb < nb; ++kb) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_x) nax_stage_x_16(ap, kb << 5, h, sa + r * 32u);
            else nax_zero_16(h, sa + r * 32u);
            if (valid_w) {
                if constexpr (QT == 0)      nax_stage_q8_16(wp + kb, h, sb + r * 32u);
                else if constexpr (QT == 1) nax_stage_q4_16(wp + kb, h, sb + r * 32u);
                else                        nax_stage_iq4nl_16(wp + kb, h, sb + r * 32u);
            } else {
                nax_zero_16(h, sb + r * 32u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sA = tA.slice(0, 0);
            auto sB = tB.slice(0, 0);
            mm.run(sA, sB, cT);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            auto tC = tensor(sc, dextents<int32_t, 2>(64, 64));
            auto sC = tC.slice(0, 0);
            cT.store(sC);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < n_cur * 64u; i += 128u) {
            uint lt = i >> 6, ln = i & 63u;
            uint gn = n0 + ln;
            if (gn < D) {
                uint t_out = s_tokens[off + c0 + lt];
                uint ks_out = s_kslots[off + c0 + lt];
                float wt_out = s_weights[off + c0 + lt];
                partials[((ulong)t_out * 8u + ks_out) * D + gn] = wt_out * sc[lt * 64u + ln];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define INKLING_NAX_GU_SIG(T) \
    device const T*, device const float*, device const uint*, device const uint*, \
    device const uint*, device const uint*, device float*, constant uint&, \
    constant uint&, constant float&, constant float&, uint2, uint
#define INKLING_NAX_DN_SIG(T) \
    device const T*, device const float*, device const uint*, device const uint*, \
    device const uint*, device const uint*, device const float*, device float*, \
    constant uint&, constant uint&, uint2, uint

template [[host_name("moe_gate_up_situ_nax")]]        kernel void moe_gate_up_situ_nax_t<block_q8_0, 0>(INKLING_NAX_GU_SIG(block_q8_0));
template [[host_name("moe_gate_up_situ_nax_q4_0")]]   kernel void moe_gate_up_situ_nax_t<block_q4_0, 1>(INKLING_NAX_GU_SIG(block_q4_0));
template [[host_name("moe_gate_up_situ_nax_iq4_nl")]] kernel void moe_gate_up_situ_nax_t<block_q4_0, 2>(INKLING_NAX_GU_SIG(block_q4_0));
template [[host_name("moe_down_nax")]]                kernel void moe_down_nax_t<block_q8_0, 0>(INKLING_NAX_DN_SIG(block_q8_0));
template [[host_name("moe_down_nax_q4_0")]]           kernel void moe_down_nax_t<block_q4_0, 1>(INKLING_NAX_DN_SIG(block_q4_0));
template [[host_name("moe_down_nax_iq4_nl")]]         kernel void moe_down_nax_t<block_q4_0, 2>(INKLING_NAX_DN_SIG(block_q4_0));

#undef INKLING_NAX_GU_SIG
#undef INKLING_NAX_DN_SIG

// Dense F32 NAX GEMM (MoE router): Y[B, N] = X[B, K] @ W[N, K]^T
// Full FP32 threadgroup operands (lossless router precision), 64x64x32 tile, 16 KB TG memory.
// Dispatch: grid = ((N + 63) / 64, (B + 63) / 64, 1), tg = (128, 1, 1)
kernel void f32_matmul_nax(
    device const float* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint& B      [[buffer(3)]],
    constant uint& N      [[buffer(4)]],
    constant uint& K      [[buffer(5)]],
    uint2 tgid            [[threadgroup_position_in_grid]],
    uint tid              [[thread_index_in_threadgroup]]
) {
    using namespace mpp::tensor_ops;
    uint n0 = tgid.x * 64u;
    uint b0 = tgid.y * 64u;
    if (n0 >= N || b0 >= B) return;

    threadgroup uint4 buf[1024]; // 16 KB
    threadgroup float* sa = (threadgroup float*)buf;          // [64 B][32 K] = 8 KB
    threadgroup float* sb = sa + 64 * 32;                     // [64 N][32 K] = 8 KB
    threadgroup float* sc = (threadgroup float*)buf;          // [64 B][64 N] = 16 KB

    auto tA = tensor(sa, dextents<int32_t, 2>(32, 64));
    auto tB = tensor(sb, dextents<int32_t, 2>(32, 64));
    matmul2d<matmul2d_descriptor(64, 64, 32, false, true, false,
                                 matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }

    uint nb = K >> 5;
    uint r = tid >> 1;      // 0..63
    uint h = tid & 1u;      // 0..1
    bool valid_x = (b0 + r) < B;
    bool valid_w = (n0 + r) < N;
    device const float* xp = valid_x ? (X + (ulong)(b0 + r) * K) : X;
    device const float* wp = valid_w ? (W + (ulong)(n0 + r) * K) : W;

    for (uint kb = 0; kb < nb; ++kb) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint koff = (kb << 5) + (h << 4);
        threadgroup float* dsta = sa + r * 32u + (h << 4);
        threadgroup float* dstb = sb + r * 32u + (h << 4);
        if (valid_x) {
            *(threadgroup float4*)(dsta)      = *(device const float4*)(xp + koff);
            *(threadgroup float4*)(dsta + 4)  = *(device const float4*)(xp + koff + 4);
            *(threadgroup float4*)(dsta + 8)  = *(device const float4*)(xp + koff + 8);
            *(threadgroup float4*)(dsta + 12) = *(device const float4*)(xp + koff + 12);
        } else {
            *(threadgroup float4*)(dsta)      = float4(0.0f);
            *(threadgroup float4*)(dsta + 4)  = float4(0.0f);
            *(threadgroup float4*)(dsta + 8)  = float4(0.0f);
            *(threadgroup float4*)(dsta + 12) = float4(0.0f);
        }
        if (valid_w) {
            *(threadgroup float4*)(dstb)      = *(device const float4*)(wp + koff);
            *(threadgroup float4*)(dstb + 4)  = *(device const float4*)(wp + koff + 4);
            *(threadgroup float4*)(dstb + 8)  = *(device const float4*)(wp + koff + 8);
            *(threadgroup float4*)(dstb + 12) = *(device const float4*)(wp + koff + 12);
        } else {
            *(threadgroup float4*)(dstb)      = float4(0.0f);
            *(threadgroup float4*)(dstb + 4)  = float4(0.0f);
            *(threadgroup float4*)(dstb + 8)  = float4(0.0f);
            *(threadgroup float4*)(dstb + 12) = float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);
        mm.run(sA, sB, cT);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto tC = tensor(sc, dextents<int32_t, 2>(64, 64));
        auto sC = tC.slice(0, 0);
        cT.store(sC);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 64u * 64u; i += 128u) {
        uint lb = i >> 6, ln = i & 63u;
        uint gb = b0 + lb, gn = n0 + ln;
        if (gb < B && gn < N) Y[(ulong)gb * N + gn] = sc[lb * 64u + ln];
    }
}

// Dense F16 NAX GEMM (Loop message gate ctrl_down): Y[B, N] = X[B, K] @ W_f16[N, K]^T
// Tile: 64x64x32, 4 simdgroups (128 threads), 16 KB threadgroup memory.
// Dispatch: grid = ((N + 63) / 64, (B + 63) / 64, 1), tg = (128, 1, 1)
kernel void f16_matmul_nax(
    device const half* W  [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint& B      [[buffer(3)]],
    constant uint& N      [[buffer(4)]],
    constant uint& K      [[buffer(5)]],
    uint2 tgid            [[threadgroup_position_in_grid]],
    uint tid              [[thread_index_in_threadgroup]]
) {
    using namespace mpp::tensor_ops;
    uint n0 = tgid.x * 64u;
    uint b0 = tgid.y * 64u;
    if (n0 >= N || b0 >= B) return;

    threadgroup uint4 buf[1024]; // 16 KB
    threadgroup half* sa = (threadgroup half*)buf;            // [64 B][32 K] = 4 KB
    threadgroup half* sb = sa + 64 * 32;                      // [64 N][32 K] = 4 KB
    threadgroup float* sc = (threadgroup float*)buf;          // [64 B][64 N] = 16 KB

    auto tA = tensor(sa, dextents<int32_t, 2>(32, 64));
    auto tB = tensor(sb, dextents<int32_t, 2>(32, 64));
    matmul2d<matmul2d_descriptor(64, 64, 32, false, true, false,
                                 matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }

    uint nb = K >> 5;
    uint r = tid >> 1;      // 0..63
    uint h = tid & 1u;      // 0..1
    bool valid_x = (b0 + r) < B;
    bool valid_w = (n0 + r) < N;
    device const float* xp = valid_x ? (X + (ulong)(b0 + r) * K) : X;
    device const half* wp = valid_w ? (W + (ulong)(n0 + r) * K) : W;

    for (uint kb = 0; kb < nb; ++kb) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_x) nax_stage_x_16(xp, kb << 5, h, sa + r * 32u);
        else nax_zero_16(h, sa + r * 32u);
        uint koff = (kb << 5) + (h << 4);
        threadgroup half* dstb = sb + r * 32u + (h << 4);
        if (valid_w) {
            *(threadgroup half4*)(dstb)      = *(device const half4*)(wp + koff);
            *(threadgroup half4*)(dstb + 4)  = *(device const half4*)(wp + koff + 4);
            *(threadgroup half4*)(dstb + 8)  = *(device const half4*)(wp + koff + 8);
            *(threadgroup half4*)(dstb + 12) = *(device const half4*)(wp + koff + 12);
        } else {
            nax_zero_16(h, sb + r * 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);
        mm.run(sA, sB, cT);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto tC = tensor(sc, dextents<int32_t, 2>(64, 64));
        auto sC = tC.slice(0, 0);
        cT.store(sC);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 64u * 64u; i += 128u) {
        uint lb = i >> 6, ln = i & 63u;
        uint gb = b0 + lb, gn = n0 + ln;
        if (gb < B && gn < N) Y[(ulong)gb * N + gn] = sc[lb * 64u + ln];
    }
}

// Fused Loop Gate Apply NAX (K = 64 -> 2 tiles of 32):
// f = st @ w_forget^T, ga = st @ w_gain^T, out = (1 - tanh(f)) * h + tanh(ga) * msg
// Tile: 64x64x32, 4 simdgroups (128 threads), 16 KB threadgroup memory.
// Dispatch: grid = ((dim + 63) / 64, (B + 63) / 64, 1), tg = (128, 1, 1)
kernel void loop_gate_apply_nax_f16(
    device const float* h       [[buffer(0)]], // [B, D]
    device const float* msg     [[buffer(1)]], // [B, D]
    device const float* st      [[buffer(2)]], // [B, 64]
    device const half* w_forget [[buffer(3)]], // [D, 64]
    device const half* w_gain   [[buffer(4)]], // [D, 64]
    device float* out           [[buffer(5)]], // [B, D]
    constant uint& B            [[buffer(6)]],
    constant uint& dim          [[buffer(7)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    using namespace mpp::tensor_ops;
    uint n0 = tgid.x * 64u;
    uint b0 = tgid.y * 64u;
    if (n0 >= dim || b0 >= B) return;

    threadgroup uint4 buf[1024]; // 16 KB
    threadgroup half* sa  = (threadgroup half*)buf;           // [64 B][32 K] = 4 KB
    threadgroup half* sbf = sa + 64 * 32;                     // [64 N][32 K] = 4 KB
    threadgroup half* sbg = sbf + 64 * 32;                    // [64 N][32 K] = 4 KB
    threadgroup float* sc = (threadgroup float*)buf;          // [64 B][64 N] = 16 KB

    auto tA  = tensor(sa,  dextents<int32_t, 2>(32, 64));
    auto tBf = tensor(sbf, dextents<int32_t, 2>(32, 64));
    auto tBg = tensor(sbg, dextents<int32_t, 2>(32, 64));
    matmul2d<matmul2d_descriptor(64, 64, 32, false, true, false,
                                 matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm;
    auto cF = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tBf), float>();
    auto cG = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tBg), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cF.get_capacity(); ++i) { if (cF.is_valid_element(i)) cF[i] = 0.0f; }
    #pragma unroll
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) { if (cG.is_valid_element(i)) cG[i] = 0.0f; }

    uint r = tid >> 1;      // 0..63
    uint hl = tid & 1u;     // 0..1
    bool valid_x = (b0 + r) < B;
    bool valid_w = (n0 + r) < dim;
    device const float* xp = valid_x ? (st + (ulong)(b0 + r) * 64u) : st;
    device const half* wfp = valid_w ? (w_forget + (ulong)(n0 + r) * 64u) : w_forget;
    device const half* wgp = valid_w ? (w_gain + (ulong)(n0 + r) * 64u) : w_gain;

    for (uint kb = 0; kb < 2u; ++kb) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_x) nax_stage_x_16(xp, kb << 5, hl, sa + r * 32u);
        else nax_zero_16(hl, sa + r * 32u);
        uint koff = (kb << 5) + (hl << 4);
        threadgroup half* dstf = sbf + r * 32u + (hl << 4);
        threadgroup half* dstg = sbg + r * 32u + (hl << 4);
        if (valid_w) {
            *(threadgroup half4*)(dstf)      = *(device const half4*)(wfp + koff);
            *(threadgroup half4*)(dstf + 4)  = *(device const half4*)(wfp + koff + 4);
            *(threadgroup half4*)(dstf + 8)  = *(device const half4*)(wfp + koff + 8);
            *(threadgroup half4*)(dstf + 12) = *(device const half4*)(wfp + koff + 12);
            *(threadgroup half4*)(dstg)      = *(device const half4*)(wgp + koff);
            *(threadgroup half4*)(dstg + 4)  = *(device const half4*)(wgp + koff + 4);
            *(threadgroup half4*)(dstg + 8)  = *(device const half4*)(wgp + koff + 8);
            *(threadgroup half4*)(dstg + 12) = *(device const half4*)(wgp + koff + 12);
        } else {
            nax_zero_16(hl, sbf + r * 32u);
            nax_zero_16(hl, sbg + r * 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA  = tA.slice(0, 0);
        auto sBf = tBf.slice(0, 0);
        auto sBg = tBg.slice(0, 0);
        mm.run(sA, sBf, cF);
        mm.run(sA, sBg, cG);
    }

    #pragma unroll
    for (uint16_t i = 0; i < cF.get_capacity(); ++i) {
        if (cF.is_valid_element(i)) {
            cF[i] = 1.0f - tanh(cF[i]);
            cG[i] = tanh(cG[i]);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto tC = tensor(sc, dextents<int32_t, 2>(64, 64));
        auto sC = tC.slice(0, 0);
        cF.store(sC);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float f_vals[32];
    #pragma unroll
    for (uint j = 0; j < 32u; ++j) {
        f_vals[j] = sc[tid + j * 128u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto tC = tensor(sc, dextents<int32_t, 2>(64, 64));
        auto sC = tC.slice(0, 0);
        cG.store(sC);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint j = 0; j < 32u; ++j) {
        uint i = tid + j * 128u;
        uint lb = i >> 6, ln = i & 63u;
        uint gb = b0 + lb, gn = n0 + ln;
        if (gb < B && gn < dim) {
            ulong off = (ulong)gb * dim + gn;
            out[off] = f_vals[j] * h[off] + sc[i] * msg[off];
        }
    }
}
#endif /* INKLING_HAS_NAX */

// ============================================================================
// Multi-Slot Fanout Kernels (Single-Session Concurrent Sub-Agents)
//   - Two-tier KV: shared read-only parent prefix [0..prefix_len) + per-slot
//     private suffix [0..suffix_cap) for global visits, and per-slot sliding
//     ring buffer [0..2048) seeded from parent at fork time.
//   - Per-slot short-conv states: [n_slots, 3, C] f32.
// ============================================================================

kernel void short_conv_static_slots(
    device const float* x       [[buffer(0)]], // [B, C]
    device const float* weight  [[buffer(1)]], // [C, 4]
    device float* states        [[buffer(2)]], // [n_slots, 3, C]
    device float* out           [[buffer(3)]], // [B, C]
    device const uint* slot_ids [[buffer(4)]], // [B]
    constant uint& C            [[buffer(5)]],
    uint2 gid                   [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= C) return;
    uint s = slot_ids[t];
    device float* st = states + (ulong)s * 3 * C;
    float s0 = st[0 * C + c];
    float s1 = st[1 * C + c];
    float s2 = st[2 * C + c];
    float xv = x[(ulong)t * C + c];
    device const float* w = weight + c * 4;
    float conv = s0 * w[0] + s1 * w[1] + s2 * w[2] + xv * w[3];
    out[(ulong)t * C + c] = (conv + xv) * 0.4472135955f;
    st[0 * C + c] = s1;
    st[1 * C + c] = s2;
    st[2 * C + c] = xv;
}

kernel void short_conv_dynamic_slots(
    device const float* x        [[buffer(0)]], // [B, C]
    device const float* static_w [[buffer(1)]], // [C, 4]
    device const float* dyn_proj [[buffer(2)]], // [B, 32]
    device float* states         [[buffer(3)]], // [n_slots, 3, C]
    device float* out            [[buffer(4)]], // [B, C]
    device const uint* slot_ids  [[buffer(5)]], // [B]
    constant uint& C             [[buffer(6)]],
    constant uint& head_dim      [[buffer(7)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= C) return;
    uint s = slot_ids[t];
    uint h = c / head_dim;
    device float* st = states + (ulong)s * 3 * C;
    float s0 = st[0 * C + c];
    float s1 = st[1 * C + c];
    float s2 = st[2 * C + c];
    float xv = x[(ulong)t * C + c];
    device const float* sw = static_w + c * 4;
    device const float* dw = dyn_proj + (ulong)t * 32 + h * 4;
    float conv = s0 * (sw[0] + dw[3]) + s1 * (sw[1] + dw[2]) + s2 * (sw[2] + dw[1]) + xv * (sw[3] + dw[0]);
    out[(ulong)t * C + c] = (conv + xv) * (1.0f / 3.0f);
    st[0 * C + c] = s1;
    st[1 * C + c] = s2;
    st[2 * C + c] = xv;
}

kernel void clip_qkr_vnorm_kv_slots(
    device float* Q              [[buffer(0)]],  // [B, 3072]
    device const float* q_clip   [[buffer(1)]],
    device float* R              [[buffer(2)]],  // [B, 384]
    device const float* r_clip   [[buffer(3)]],
    device const float* K_in     [[buffer(4)]],  // [B, 1024]
    device const float* V_in     [[buffer(5)]],  // [B, 1024]
    device half* K_slots         [[buffer(6)]],  // [n_slots, cap, 8, 128]
    device half* V_slots         [[buffer(7)]],  // [n_slots, cap, 8, 128]
    device const uint* slot_ids  [[buffer(8)]],  // [B]
    device const uint* slot_pos  [[buffer(9)]],  // [B]
    constant uint& prefix_len    [[buffer(10)]],
    constant uint& suffix_cap    [[buffer(11)]], // 2048 for sliding, suffix_cap for global
    constant uint& is_sliding    [[buffer(12)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint g = tgid.x;
    uint t = tgid.y;
    uint s = slot_ids[t];
    uint pos = slot_pos[t];
    float tau = (!is_sliding) ? (1.0f + 0.1f * log(max(float(pos + 1) / 8192.0f, 1.0f))) : 1.0f;

    threadgroup float shared[4];
    uint lane = tid & 31;
    uint sg = tid >> 5;

    if (g < 24) {
        uint h = g;
        ulong idx = (ulong)t * 3072 + h * 128 + tid;
        float v = Q[idx] * q_clip[h * 128 + tid];
        float ss = simd_sum(v * v);
        if (lane == 0) shared[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = shared[0] + shared[1] + shared[2] + shared[3];
        Q[idx] = v * min(22.627417f / (sqrt(tot) + 1e-6f), 1.0f) * tau;
    } else if (g < 48) {
        if (tid < 32) {
            uint h = g - 24;
            ulong idx = (ulong)t * 384 + h * 16 + tid;
            float v = (tid < 16) ? (R[idx] * r_clip[h * 16 + tid]) : 0.0f;
            float tot = simd_sum(v * v);
            if (tid < 16) {
                R[idx] = v * min(8.0f / (sqrt(tot) + 1e-6f), 1.0f) * tau;
            }
        }
    } else {
        uint h = g - 48;
        ulong idx = (ulong)t * 1024 + h * 128 + tid;
        float kv = K_in[idx];
        float ks = simd_sum(kv * kv);
        if (lane == 0) shared[sg] = ks;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ktot = shared[0] + shared[1] + shared[2] + shared[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float kmult = min(22.627417f / (sqrt(ktot) + 1e-6f), 1.0f);

        float vv = V_in[idx];
        float vs = simd_sum(vv * vv);
        if (lane == 0) shared[sg] = vs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float vtot = shared[0] + shared[1] + shared[2] + shared[3];
        float vscale = rsqrt(vtot * (1.0f / 128.0f) + 1e-6f);

        uint kv_row = is_sliding ? (pos & 2047u) : (pos - prefix_len);
        ulong dst_off = (((ulong)s * suffix_cap + kv_row) * 8 + h) * 128 + tid;
        K_slots[dst_off] = half(kv * kmult);
        V_slots[dst_off] = half(vv * vscale);
    }
}

kernel void inkling2_attn_slots(
    device const float* Q        [[buffer(0)]],  // [B, 24, 128]
    device const half* K_prefix  [[buffer(1)]],  // [parent_cap, 8, 128]
    device const half* V_prefix  [[buffer(2)]],
    device const half* K_slots   [[buffer(3)]],  // [n_slots, suffix_cap, 8, 128]
    device const half* V_slots   [[buffer(4)]],
    device const float* R        [[buffer(5)]],  // [B, 24, 16]
    device const float* rel_bias [[buffer(6)]],  // [1024, 16]
    device const float* sinks    [[buffer(7)]],  // [B, 24]
    device const float* gate     [[buffer(8)]],  // [B, 24, 128]
    device float* out            [[buffer(9)]],  // [B, 24, 128]
    device const uint* slot_ids  [[buffer(10)]], // [B]
    device const uint* slot_pos  [[buffer(11)]], // [B]
    constant uint& prefix_len    [[buffer(12)]],
    constant uint& suffix_cap    [[buffer(13)]], // 2048 for sliding, suffix_cap for global
    constant uint& is_sliding    [[buffer(14)]],
    constant uint& window_size   [[buffer(15)]],
    constant uint& rel_extent    [[buffer(16)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    uint s = slot_ids[t];
    uint pos = slot_pos[t];
    uint kv_h = h / 3;
    uint d4 = lane * 4;
    ulong q_off = (ulong)t * 3072 + h * 128 + d4;
    float4 q_val = (*(device const float4*)(Q + q_off)) * 0.08838834764831845f;
    float r_val = (lane < 16) ? R[(ulong)t * 384 + h * 16 + lane] : 0.0f;

    float max_score = sinks[t * 24 + h];
    float sum_exp = 1.0f;
    float4 acc_v = float4(0.0f);

    if (is_sliding) {
        uint start_p = (pos >= window_size) ? (pos - window_size + 1) : 0;
        uint end_p = pos + 1;
        ulong slot_base = (ulong)s * 2048u;
        for (uint p = start_p; p < end_p; ++p) {
            ulong kv_off = ((slot_base + (p & 2047u)) * 8 + kv_h) * 128 + d4;
            float4 k_val = float4(*(device const half4*)(K_slots + kv_off));
            float score = simd_sum(dot(q_val, k_val));

            uint dist = pos - p;
            if (dist < rel_extent) {
                float rb = (lane < 16) ? rel_bias[dist * 16 + lane] : 0.0f;
                score += simd_sum(r_val * rb);
            }

            float new_max = max(max_score, score);
            float alpha = exp(max_score - new_max);
            float w = exp(score - new_max);
            float4 v_val = float4(*(device const half4*)(V_slots + kv_off));
            acc_v = acc_v * alpha + w * v_val;
            sum_exp = sum_exp * alpha + w;
            max_score = new_max;
        }
    } else {
        uint end_p = pos + 1;
        uint pref_end = min(prefix_len, end_p);
        for (uint p = 0; p < pref_end; ++p) {
            ulong kv_off = ((ulong)p * 8 + kv_h) * 128 + d4;
            float4 k_val = float4(*(device const half4*)(K_prefix + kv_off));
            float score = simd_sum(dot(q_val, k_val));

            uint dist = pos - p;
            if (dist < rel_extent) {
                float rb = (lane < 16) ? rel_bias[dist * 16 + lane] : 0.0f;
                score += simd_sum(r_val * rb);
            }

            float new_max = max(max_score, score);
            float alpha = exp(max_score - new_max);
            float w = exp(score - new_max);
            float4 v_val = float4(*(device const half4*)(V_prefix + kv_off));
            acc_v = acc_v * alpha + w * v_val;
            sum_exp = sum_exp * alpha + w;
            max_score = new_max;
        }
        ulong slot_base = (ulong)s * suffix_cap;
        for (uint p = prefix_len; p < end_p; ++p) {
            ulong kv_off = ((slot_base + (p - prefix_len)) * 8 + kv_h) * 128 + d4;
            float4 k_val = float4(*(device const half4*)(K_slots + kv_off));
            float score = simd_sum(dot(q_val, k_val));

            uint dist = pos - p;
            if (dist < rel_extent) {
                float rb = (lane < 16) ? rel_bias[dist * 16 + lane] : 0.0f;
                score += simd_sum(r_val * rb);
            }

            float new_max = max(max_score, score);
            float alpha = exp(max_score - new_max);
            float w = exp(score - new_max);
            float4 v_val = float4(*(device const half4*)(V_slots + kv_off));
            acc_v = acc_v * alpha + w * v_val;
            sum_exp = sum_exp * alpha + w;
            max_score = new_max;
        }
    }

    float4 g_val = *(device const float4*)(gate + q_off);
    float4 sig_g = 1.0f / (1.0f + exp(-g_val));
    *(device float4*)(out + q_off) = (acc_v / sum_exp) * sig_g;
}

// 16-way Split-K Flash Decoding Stage 1 for Multi-Slot Two-Tier Attention (B <= 8, long ctx):
//   grid = (24, B, n_splits), tg = (32, 1, 1); paired with inkling2_attn_verify_splitk_s2!
kernel void inkling2_attn_slots_splitk_s1(
    device const float* Q        [[buffer(0)]],  // [B, 24, 128]
    device const half* K_prefix  [[buffer(1)]],  // [parent_cap, 8, 128]
    device const half* V_prefix  [[buffer(2)]],
    device const half* K_slots   [[buffer(3)]],  // [n_slots, suffix_cap, 8, 128]
    device const half* V_slots   [[buffer(4)]],
    device const float* R        [[buffer(5)]],  // [B, 24, 16]
    device const float* rel_bias [[buffer(6)]],  // [1024, 16]
    device float* part_o         [[buffer(7)]],  // [B, 24, n_splits, 128]
    device float* part_m         [[buffer(8)]],  // [B, 24, n_splits]
    device float* part_l         [[buffer(9)]],  // [B, 24, n_splits]
    device const uint* slot_ids  [[buffer(10)]], // [B]
    device const uint* slot_pos  [[buffer(11)]], // [B]
    constant uint& prefix_len    [[buffer(12)]],
    constant uint& suffix_cap    [[buffer(13)]], // 2048 for sliding, suffix_cap for global
    constant uint& is_sliding    [[buffer(14)]],
    constant uint& window_size   [[buffer(15)]],
    constant uint& rel_extent    [[buffer(16)]],
    constant uint& n_splits      [[buffer(17)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    uint sp = tgid.z;
    uint s = slot_ids[t];
    uint pos = slot_pos[t];
    uint kv_h = h / 3;
    uint d4 = lane * 4;
    ulong q_off = (ulong)t * 3072 + h * 128 + d4;
    float4 q_val = (*(device const float4*)(Q + q_off)) * 0.08838834764831845f;
    float r_val = (lane < 16) ? R[(ulong)t * 384 + h * 16 + lane] : 0.0f;

    uint start_p = (is_sliding && pos >= window_size) ? (pos - window_size + 1) : 0;
    uint end_p = pos + 1;
    uint total = end_p - start_p;
    uint chunk = (total + n_splits - 1) / n_splits;
    uint sp_start = start_p + sp * chunk;
    uint sp_end = min(sp_start + chunk, end_p);

    float max_score = -1e30f;
    float sum_exp = 0.0f;
    float4 acc_v = float4(0.0f);

    if (is_sliding) {
        ulong slot_base = (ulong)s * 2048u;
        for (uint p = sp_start; p < sp_end; ++p) {
            ulong kv_off = ((slot_base + (p & 2047u)) * 8 + kv_h) * 128 + d4;
            float4 k_val = float4(*(device const half4*)(K_slots + kv_off));
            float score = simd_sum(dot(q_val, k_val));
            uint dist = pos - p;
            if (dist < rel_extent) {
                float rb = (lane < 16) ? rel_bias[dist * 16 + lane] : 0.0f;
                score += simd_sum(r_val * rb);
            }
            float new_max = max(max_score, score);
            float alpha = (sum_exp > 0.0f) ? exp(max_score - new_max) : 0.0f;
            float w = exp(score - new_max);
            float4 v_val = float4(*(device const half4*)(V_slots + kv_off));
            acc_v = acc_v * alpha + w * v_val;
            sum_exp = sum_exp * alpha + w;
            max_score = new_max;
        }
    } else {
        uint pref_end = min(prefix_len, sp_end);
        for (uint p = sp_start; p < pref_end; ++p) {
            ulong kv_off = ((ulong)p * 8 + kv_h) * 128 + d4;
            float4 k_val = float4(*(device const half4*)(K_prefix + kv_off));
            float score = simd_sum(dot(q_val, k_val));
            uint dist = pos - p;
            if (dist < rel_extent) {
                float rb = (lane < 16) ? rel_bias[dist * 16 + lane] : 0.0f;
                score += simd_sum(r_val * rb);
            }
            float new_max = max(max_score, score);
            float alpha = (sum_exp > 0.0f) ? exp(max_score - new_max) : 0.0f;
            float w = exp(score - new_max);
            float4 v_val = float4(*(device const half4*)(V_prefix + kv_off));
            acc_v = acc_v * alpha + w * v_val;
            sum_exp = sum_exp * alpha + w;
            max_score = new_max;
        }
        uint suf_start = max(sp_start, prefix_len);
        ulong slot_base = (ulong)s * suffix_cap;
        for (uint p = suf_start; p < sp_end; ++p) {
            ulong kv_off = ((slot_base + (p - prefix_len)) * 8 + kv_h) * 128 + d4;
            float4 k_val = float4(*(device const half4*)(K_slots + kv_off));
            float score = simd_sum(dot(q_val, k_val));
            uint dist = pos - p;
            if (dist < rel_extent) {
                float rb = (lane < 16) ? rel_bias[dist * 16 + lane] : 0.0f;
                score += simd_sum(r_val * rb);
            }
            float new_max = max(max_score, score);
            float alpha = (sum_exp > 0.0f) ? exp(max_score - new_max) : 0.0f;
            float w = exp(score - new_max);
            float4 v_val = float4(*(device const half4*)(V_slots + kv_off));
            acc_v = acc_v * alpha + w * v_val;
            sum_exp = sum_exp * alpha + w;
            max_score = new_max;
        }
    }

    ulong idx = ((ulong)t * 24 + h) * n_splits + sp;
    *(device float4*)(part_o + idx * 128 + d4) = acc_v;
    if (lane == 0) {
        part_m[idx] = max_score;
        part_l[idx] = sum_exp;
    }
}
