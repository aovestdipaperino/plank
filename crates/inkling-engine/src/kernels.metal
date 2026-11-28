// inkling-engine's own Metal kernels, compiled into one library after
// flint-engine's NVFP4 source (kernels.rs). Every name starts with ik_ so
// nothing collides with flint's. Correct first, not tuned: one simdgroup per
// output row for the matvecs, one threadgroup per row for the row ops.

#include <metal_stdlib>
using namespace metal;

// A matvec over `tokens` input rows: y[t][r] = sum_c W[r][c] * x[t][c].
struct IkMv {
    uint k;          // columns (input width)
    uint n;          // rows (output width)
    uint row_bytes;  // bytes of one weight row
    uint x_stride;   // floats between input rows
    uint y_stride;   // floats between output rows
};

inline float ik_bf16(ushort h) {
    return as_type<float>(uint(h) << 16);
}

// The one-row dots of the matvec, multi-matvec and routed kernels: lane
// `lane`'s share of row `wr` against `x`, before the simdgroup sum.

// Q8_0: blocks of 34 bytes, an f16 scale then 32 int8 quants.
inline float ik_q8_dot(device const uchar *wr, device const float *x, uint k, uint lane) {
    float acc = 0.0f;
    for (uint b = lane; b < k / 32; b += 32) {
        device const uchar *blk = wr + b * 34;
        const float d = float(*(device const half *)blk);
        device const char *q = (device const char *)(blk + 2);
        float s = 0.0f;
        for (uint i = 0; i < 32; ++i) {
            s += float(q[i]) * x[b * 32 + i];
        }
        acc += s * d;
    }
    return acc;
}

// F32 (synthetic test models only).
inline float ik_f32_dot(device const uchar *wr, device const float *x, uint k, uint lane) {
    device const float *wf = (device const float *)wr;
    float acc = 0.0f;
    for (uint i = lane; i < k; i += 32) {
        acc += wf[i] * x[i];
    }
    return acc;
}

// BF16 (the unsloth file's dense weights, and its experts in the last four
// layers).
inline float ik_bf16_dot(device const uchar *wr, device const float *x, uint k, uint lane) {
    device const ushort *wb = (device const ushort *)wr;
    float acc = 0.0f;
    for (uint i = lane; i < k; i += 32) {
        acc += ik_bf16(wb[i]) * x[i];
    }
    return acc;
}

// BF16 rows of k % 4 == 0 columns from an 8-byte aligned weight and a
// 16-byte aligned input (Spec D): lane l loads one ushort4 at columns
// 4(l + 32 i), widens it and takes the dot with the input's float4.
inline float ik_bf16v_dot(device const ushort4 *wr, device const float4 *xr, uint k4, uint lane) {
    float acc = 0.0f;
    for (uint i = lane; i < k4; i += 32) {
        const ushort4 h = wr[i];
        acc += dot(float4(ik_bf16(h.x), ik_bf16(h.y), ik_bf16(h.z), ik_bf16(h.w)), xr[i]);
    }
    return acc;
}

kernel void ik_mv_q8_0(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant IkMv &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tg.x;
    if (row >= p.n) {
        return;
    }
    const float acc = simd_sum(ik_q8_dot(w + (ulong)row * p.row_bytes, x + (ulong)tg.y * p.x_stride, p.k, lane));
    if (lane == 0) {
        y[(ulong)tg.y * p.y_stride + row] = acc;
    }
}

kernel void ik_mv_bf16(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant IkMv &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tg.x;
    if (row >= p.n) {
        return;
    }
    const float acc = simd_sum(ik_bf16_dot(w + (ulong)row * p.k * 2, x + (ulong)tg.y * p.x_stride, p.k, lane));
    if (lane == 0) {
        y[(ulong)tg.y * p.y_stride + row] = acc;
    }
}

kernel void ik_mv_f32(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant IkMv &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tg.x;
    if (row >= p.n) {
        return;
    }
    const float acc = simd_sum(ik_f32_dot(w + (ulong)row * p.k * 4, x + (ulong)tg.y * p.x_stride, p.k, lane));
    if (lane == 0) {
        y[(ulong)tg.y * p.y_stride + row] = acc;
    }
}

// RMS norm of `rows` rows of `width`, optionally times a weight; in place
// allowed. 256 threads (8 simdgroups) per row.
struct IkRows {
    uint width;
    uint has_w;
    float eps;
};

kernel void ik_rms_norm(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant IkRows &p [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[8];
    device const float *xr = x + (ulong)r * p.width;
    device float *yr = y + (ulong)r * p.width;
    float s = 0.0f;
    for (uint i = tid; i < p.width; i += 256) {
        const float v = xr[i];
        s += v * v;
    }
    s = simd_sum(s);
    if (lane == 0) {
        part[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < 8; ++i) {
        tot += part[i];
    }
    const float inv = 1.0f / sqrt(tot / float(p.width) + p.eps);
    for (uint i = tid; i < p.width; i += 256) {
        float v = xr[i] * inv;
        if (p.has_w != 0) {
            v *= w[i];
        }
        yr[i] = v;
    }
}

// Per-channel scale (row r reads scale row r % heads), then shrink the row
// to an L2 norm of at most `threshold`, then multiply by tau; in place. One
// simdgroup per row.
struct IkClip {
    uint width;
    uint heads;
    uint has_scale;
    float threshold;
    float tau;
};

kernel void ik_clip_rows(
    device float *x [[buffer(0)]],
    device const float *scale [[buffer(1)]],
    constant IkClip &p [[buffer(2)]],
    uint r [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    device float *xr = x + (ulong)r * p.width;
    device const float *sr = scale + (ulong)(r % p.heads) * p.width;
    float s = 0.0f;
    for (uint i = lane; i < p.width; i += 32) {
        float v = xr[i];
        if (p.has_scale != 0) {
            v *= sr[i];
        }
        xr[i] = v;
        s += v * v;
    }
    s = simd_sum(s);
    const float f = clamp(p.threshold / (sqrt(s) + 1e-6f), 0.0f, 1.0f);
    for (uint i = lane; i < p.width; i += 32) {
        xr[i] = xr[i] * f * p.tau;
    }
}

// One token of the causal short conv with a residual, continuing `hist`
// ((n_conv-1) rows of `channels`, oldest first) and writing the shifted
// history (ending with this token's input) to `hist_out`, which may be
// `hist` itself. Static tap k reads token t-(n_conv-1-k); dynamic tap
// (head, lag) reads token t-lag. One thread per channel; each thread
// touches only its own column of both.
struct IkConv {
    uint channels;
    uint n_conv;
    uint dyn_heads;  // 0: static only
    float norm;      // sqrt(n_conv+1), or sqrt(2*n_conv+1) with dynamic taps
};

kernel void ik_conv_step(
    device const float *c [[buffer(0)]],
    device const float *hist [[buffer(1)]],
    device const float *taps [[buffer(2)]],
    device const float *dyn [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant IkConv &p [[buffer(5)]],
    device float *hist_out [[buffer(6)]],
    uint ch [[thread_position_in_grid]])
{
    if (ch >= p.channels) {
        return;
    }
    const uint past = p.n_conv - 1;
    const float cur = c[ch];
    float acc = 0.0f;
    for (uint k = 0; k < p.n_conv; ++k) {
        const float v = k == past ? cur : hist[(ulong)k * p.channels + ch];
        acc += taps[(ulong)ch * p.n_conv + k] * v;
    }
    if (p.dyn_heads != 0) {
        const uint h = ch / (p.channels / p.dyn_heads);
        for (uint lag = 0; lag < p.n_conv; ++lag) {
            const uint i = past - lag;
            const float v = i == past ? cur : hist[(ulong)i * p.channels + ch];
            acc += dyn[h * p.n_conv + lag] * v;
        }
    }
    y[ch] = (cur + acc) / p.norm;
    // hist_out may be hist: ascending order reads row i + 1 before row i + 1
    // is written
    for (uint i = 0; i + 1 < past; ++i) {
        hist_out[(ulong)i * p.channels + ch] = hist[(ulong)(i + 1) * p.channels + ch];
    }
    if (past > 0) {
        hist_out[(ulong)(past - 1) * p.channels + ch] = cur;
    }
}

// Elementwise: op 0 copy, 1 add, 2 x0 * sigmoid(x1), 3 b * tanh(x0 * a).
// The softcap takes precise::tanh: the library builds with fast math, whose
// tanh returns 0 at 44 and NaN from 45 up instead of saturating.
struct IkEw {
    uint n;
    uint op;
    float a;
    float b;
};

kernel void ik_ew(
    device const float *x0 [[buffer(0)]],
    device const float *x1 [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant IkEw &p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n) {
        return;
    }
    const float v = x0[i];
    switch (p.op) {
        case 0: y[i] = v; break;
        case 1: y[i] = v + x1[i]; break;
        case 2: y[i] = v * (1.0f / (1.0f + exp(-x1[i]))); break;
        default: y[i] = precise::tanh(v * p.a) * p.b; break;
    }
}

// Attention of one query token at `pos` over the cached keys 0..=pos (the
// last `window` of them when window > 0), with the relative bias gathered
// by distance (the pad row past `extent`: bias 0), minus the sink, and a
// zero-logit sink in the softmax. One threadgroup (256 threads) per head;
// the scores go through a device scratch row of the head. Both exps take
// precise::exp: the library builds with fast math, and the arguments are
// never positive but can be large and negative (fast exp measured the same
// on logits in the thousands on an M5 Max; precise is kept as the guard).
struct IkAttn {
    uint pos;
    uint heads;
    uint kv_heads;
    uint hd;
    uint n_rel;
    uint extent;
    uint window;
    uint score_stride;
    float scale;
};

kernel void ik_attn_decode(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const float *r [[buffer(3)]],
    device const float *sinks [[buffer(4)]],
    device const float *table [[buffer(5)]],
    device float *scores [[buffer(6)]],
    device float *out [[buffer(7)]],
    constant IkAttn &p [[buffer(8)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float pmax[8];
    threadgroup float psum[8];
    const uint kh = h / (p.heads / p.kv_heads);
    const uint lo = (p.window != 0 && p.pos + 1 > p.window) ? p.pos + 1 - p.window : 0;
    const uint n = p.pos + 1 - lo;
    device const float *qh = q + (ulong)h * p.hd;
    device const float *rh = r + (ulong)h * p.n_rel;
    device float *sc = scores + (ulong)h * p.score_stride;
    float m = 0.0f;  // the sink's zero logit takes part in the max
    for (uint j = tid; j < n; j += 256) {
        const uint kv = lo + j;
        device const float *kr = k + ((ulong)kv * p.kv_heads + kh) * p.hd;
        float s = 0.0f;
        for (uint d = 0; d < p.hd; ++d) {
            s += qh[d] * kr[d];
        }
        const uint row = min(p.pos - kv, p.extent);  // the pad row past the extent
        float b = 0.0f;
        if (row < p.extent) {
            device const float *tr = table + (ulong)row * p.n_rel;
            for (uint i = 0; i < p.n_rel; ++i) {
                b += tr[i] * rh[i];
            }
        }
        s = s * p.scale + (b - sinks[h]);
        sc[j] = s;
        m = max(m, s);
    }
    m = simd_max(m);
    if (lane == 0) {
        pmax[sg] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = pmax[0];
    for (uint g = 1; g < 8; ++g) {
        m = max(m, pmax[g]);
    }
    float sum = 0.0f;
    for (uint j = tid; j < n; j += 256) {
        const float e = precise::exp(sc[j] - m);
        sc[j] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        psum[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    float total = precise::exp(-m);  // the sink's share
    for (uint g = 0; g < 8; ++g) {
        total += psum[g];
    }
    for (uint d = tid; d < p.hd; d += 256) {
        float o = 0.0f;
        for (uint j = 0; j < n; ++j) {
            o += (sc[j] / total) * v[((ulong)(lo + j) * p.kv_heads + kh) * p.hd + d];
        }
        out[(ulong)h * p.hd + d] = o;
    }
}

// Attention over the depth for each of the queries: RMS-normalise each of
// the n_states states (eps), score dot(normed, q) / sqrt(hidden), softmax
// over the states, weighted sum of the normed states, the states summed in
// their given order. One threadgroup (256 threads) per (query, token); at
// most IK_MIX_MAX states (kernels.rs MIX_MAX_STATES). The exp takes precise::exp
// (the library builds with fast math; its argument is never positive).
#define IK_MIX_MAX 8
struct IkMix {
    uint hidden;
    uint n_states;
    float eps;
    uint state_stride;  // floats from state i to state i + 1
    uint tokens;        // grid y; token t's state i at i * state_stride + t * hidden
};

kernel void ik_mix(
    device const float *states [[buffer(0)]],
    device const float *queries [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant IkMix &p [[buffer(3)]],
    uint2 tq [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float ss[IK_MIX_MAX][8];
    threadgroup float dd[IK_MIX_MAX][8];
    threadgroup float inv[IK_MIX_MAX];
    threadgroup float wgt[IK_MIX_MAX];
    const uint j = tq.x;
    const uint tid = tid2.x;
    device const float *qj = queries + (ulong)j * p.hidden;
    device const float *sts = states + (ulong)tq.y * p.hidden;
    for (uint i = 0; i < p.n_states; ++i) {
        device const float *st = sts + (ulong)i * p.state_stride;
        float a = 0.0f;
        float b = 0.0f;
        for (uint c = tid; c < p.hidden; c += 256) {
            const float v = st[c];
            a += v * v;
            b += v * qj[c];
        }
        a = simd_sum(a);
        b = simd_sum(b);
        if (lane == 0) {
            ss[i][sg] = a;
            dd[i][sg] = b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float score[IK_MIX_MAX];
        for (uint i = 0; i < p.n_states; ++i) {
            float a = 0.0f;
            float b = 0.0f;
            for (uint w = 0; w < 8; ++w) {
                a += ss[i][w];
                b += dd[i][w];
            }
            inv[i] = 1.0f / sqrt(a / float(p.hidden) + p.eps);
            score[i] = b * inv[i] / sqrt(float(p.hidden));
        }
        float top = score[0];
        for (uint i = 1; i < p.n_states; ++i) {
            top = max(top, score[i]);
        }
        float total = 0.0f;
        for (uint i = 0; i < p.n_states; ++i) {
            score[i] = precise::exp(score[i] - top);
            total += score[i];
        }
        for (uint i = 0; i < p.n_states; ++i) {
            wgt[i] = score[i] / total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < p.hidden; c += 256) {
        float o = 0.0f;
        for (uint i = 0; i < p.n_states; ++i) {
            o += wgt[i] * (sts[(ulong)i * p.state_stride + c] * inv[i]);
        }
        out[((ulong)j * p.tokens + tq.y) * p.hidden + c] = o;
    }
}

// The Spec B router, one thread per token, kept as ik_route's bit-exact
// oracle (the_parallel_router_equals_the_serial_one_bit_for_bit).
// Sigmoid router with a selection bias: the top k by sigmoid(logit) + bias,
// picked one at a time, a strictly greater score winning, so an exact tie
// goes to the lower expert as refops::route's stable sort does. llama.cpp's
// op is ggml_argsort_top_k (llama-graph.cpp:2442), a full unstable
// std::sort descending and a view of the first k, so its pick order is
// descending score with an undefined order at exact ties: the lower-index
// tie-break is a valid choice, not a llama.cpp match. The
// weights are the unbiased sigmoids over their sum (in pick order) plus
// 1e-20, times the scale. The sigmoid takes precise::exp, the library being
// fast math. One thread per token does the whole pick (k * experts
// compares): correct first. At most 256 experts (kernels.rs
// ROUTE_MAX_EXPERTS).
struct IkRoute {
    uint experts;
    uint k;
    uint has_bias;
    float scale;
};

kernel void ik_route_serial(
    device const float *logits [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device uint *ids [[buffer(2)]],
    device float *w [[buffer(3)]],
    constant IkRoute &p [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (tid != 0) {
        return;
    }
    device const float *lg = logits + (ulong)t * p.experts;
    device uint *it = ids + (ulong)t * p.k;
    device float *wt = w + (ulong)t * p.k;
    float pr[256];
    bool used[256];
    for (uint e = 0; e < p.experts; ++e) {
        pr[e] = 1.0f / (1.0f + precise::exp(-lg[e]));
        used[e] = false;
    }
    float sum = 0.0f;
    for (uint i = 0; i < p.k; ++i) {
        // seeded from the first unused expert, so a NaN or -inf score can
        // never pick an expert twice
        uint at = p.experts;
        float best = 0.0f;
        for (uint e = 0; e < p.experts; ++e) {
            if (used[e]) {
                continue;
            }
            const float s = pr[e] + (p.has_bias != 0 ? bias[e] : 0.0f);
            if (at == p.experts || s > best) {
                best = s;
                at = e;
            }
        }
        used[at] = true;
        it[i] = at;
        wt[i] = pr[at];
        sum += pr[at];
    }
    sum += 1e-20f;
    for (uint i = 0; i < p.k; ++i) {
        wt[i] = wt[i] / sum * p.scale;
    }
}

// Sigmoid router with a selection bias, one simdgroup per token: lane l owns
// experts l, l + 32, ... (at most 8 each, ROUTE_MAX_EXPERTS 256). Each of
// the k picks reduces (live, key, expert) over the lanes with a xor
// butterfly under one total order: a live expert beats a retired one, the
// higher score key wins, an exact tie goes to the lower expert. The key is
// the score's bits made monotone as an unsigned integer, with every NaN at
// 0 (below -inf) and -0 equal to +0: integer compares, so the fast-math
// build cannot assume NaN or infinities away, and the order is total, so
// every lane ends the butterfly with the same winner. On finite and
// infinite scores that is ik_route_serial's pick (the first strictly
// greater score in expert order), and lane 0 forms the weights in pick
// order with ik_route_serial's arithmetic, so ids and weights are
// bit-identical to it. NaN is never preferred.
inline uint ik_route_key(float s) {
    uint b = as_type<uint>(s);
    if ((b & 0x7f800000u) == 0x7f800000u && (b & 0x007fffffu) != 0) {
        return 0;
    }
    if (b == 0x80000000u) {
        b = 0;
    }
    return (b & 0x80000000u) != 0 ? ~b : (b | 0x80000000u);
}

inline bool ik_route_better(uint ha, uint ka, uint ea, uint hb, uint kb, uint eb) {
    if (ha != hb) {
        return ha > hb;
    }
    if (ka != kb) {
        return ka > kb;
    }
    return ea < eb;
}

kernel void ik_route(
    device const float *logits [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device uint *ids [[buffer(2)]],
    device float *w [[buffer(3)]],
    constant IkRoute &p [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    device const float *lg = logits + (ulong)t * p.experts;
    float pr[8];
    float sc[8];
    uint live = 0;  // bit j: expert lane + 32 j exists and is not picked yet
    for (uint j = 0; j < 8; ++j) {
        const uint e = lane + 32 * j;
        pr[j] = 0.0f;
        sc[j] = 0.0f;
        if (e < p.experts) {
            pr[j] = 1.0f / (1.0f + precise::exp(-lg[e]));
            sc[j] = pr[j] + (p.has_bias != 0 ? bias[e] : 0.0f);
            live |= 1u << j;
        }
    }
    device uint *it = ids + (ulong)t * p.k;
    device float *wt = w + (ulong)t * p.k;
    float tot = 0.0f;
    for (uint i = 0; i < p.k; ++i) {
        // this lane's best live expert, in expert order
        uint h = 0;
        uint key = 0;
        uint e = 0;
        float s = 0.0f;
        float q = 0.0f;
        for (uint j = 0; j < 8; ++j) {
            const uint ej = lane + 32 * j;
            const uint kj = ik_route_key(sc[j]);
            if (((live >> j) & 1u) != 0 && ik_route_better(1, kj, ej, h, key, e)) {
                h = 1;
                key = kj;
                e = ej;
                s = sc[j];
                q = pr[j];
            }
        }
        for (ushort d = 16; d > 0; d >>= 1) {
            const uint oh = simd_shuffle_xor(h, d);
            const uint ok = simd_shuffle_xor(key, d);
            const uint oe = simd_shuffle_xor(e, d);
            const float os = simd_shuffle_xor(s, d);
            const float oq = simd_shuffle_xor(q, d);
            if (ik_route_better(oh, ok, oe, h, key, e)) {
                h = oh;
                key = ok;
                e = oe;
                s = os;
                q = oq;
            }
        }
        // every lane holds the winner; its owner retires it
        if (e % 32 == lane) {
            live &= ~(1u << (e / 32));
        }
        if (lane == 0) {
            it[i] = e;
            wt[i] = q;
            tot += q;
        }
    }
    if (lane == 0) {
        tot += 1e-20f;
        for (uint i = 0; i < p.k; ++i) {
            wt[i] = wt[i] / tot * p.scale;
        }
    }
}

// The routed experts slot by slot (slot = token * k_used + pick). gate_up
// holds per expert the gate rows 0..f then the up rows f..2f, each `row_gu`
// bytes, `expert_gu` bytes per expert; down holds d rows of `row_dn` bytes.
// The activation is MOE_ACT, the SiTU define kernels.rs puts before flint's
// source, so the Q8_0, BF16, F32 and NVFP4 paths share one definition. An expert
// id at or past `experts` contributes zeros.
struct IkMoe {
    uint d;
    uint f;
    uint k_used;
    uint experts;
    uint row_gu;
    uint expert_gu;
    uint row_dn;
    uint expert_dn;
};

// The expert weight formats of the routed kernels.
constant uint IK_FMT_F32 = 0;
constant uint IK_FMT_Q8 = 1;
constant uint IK_FMT_BF16 = 2;

template <uint FMT>
inline float ik_row_dot(device const uchar *wr, device const float *x, uint k, uint lane) {
    if (FMT == IK_FMT_Q8) {
        return ik_q8_dot(wr, x, k, lane);
    }
    if (FMT == IK_FMT_BF16) {
        return ik_bf16_dot(wr, x, k, lane);
    }
    return ik_f32_dot(wr, x, k, lane);
}

// h[s][r] = MOE_ACT(gate_e[r] . x[s / k_used], up_e[r] . x[s / k_used]);
// one simdgroup per (r, s).
template <uint FMT>
inline void ik_moe_gate_up_at(
    device const uchar *w,
    device const float *x,
    device const uint *ids,
    device float *h,
    constant IkMoe &p,
    uint2 tg,
    uint lane)
{
    const uint r = tg.x;
    const uint s = tg.y;
    if (r >= p.f) {
        return;
    }
    const uint e = ids[s];
    device float *hs = h + (ulong)s * p.f;
    if (e >= p.experts) {
        if (lane == 0) {
            hs[r] = 0.0f;
        }
        return;
    }
    device const uchar *base = w + (ulong)e * p.expert_gu;
    device const float *xt = x + (ulong)(s / p.k_used) * p.d;
    const float g = simd_sum(ik_row_dot<FMT>(base + (ulong)r * p.row_gu, xt, p.d, lane));
    const float u = simd_sum(ik_row_dot<FMT>(base + (ulong)(p.f + r) * p.row_gu, xt, p.d, lane));
    if (lane == 0) {
        hs[r] = MOE_ACT(g, u);
    }
}

// ys[s][r] = (down_e[r] . h[s]) * route[s]; one simdgroup per (r, s).
template <uint FMT>
inline void ik_moe_down_at(
    device const uchar *w,
    device const float *h,
    device const uint *ids,
    device const float *route,
    device float *ys,
    constant IkMoe &p,
    uint2 tg,
    uint lane)
{
    const uint r = tg.x;
    const uint s = tg.y;
    if (r >= p.d) {
        return;
    }
    const uint e = ids[s];
    device float *yo = ys + (ulong)s * p.d;
    if (e >= p.experts) {
        if (lane == 0) {
            yo[r] = 0.0f;
        }
        return;
    }
    device const uchar *wr = w + (ulong)e * p.expert_dn + (ulong)r * p.row_dn;
    const float a = simd_sum(ik_row_dot<FMT>(wr, h + (ulong)s * p.f, p.f, lane));
    if (lane == 0) {
        yo[r] = a * route[s];
    }
}

kernel void ik_moe_q8_gate_up(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const uint *ids [[buffer(2)]],
    device float *h [[buffer(3)]],
    constant IkMoe &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    ik_moe_gate_up_at<IK_FMT_Q8>(w, x, ids, h, p, tg, lane);
}

kernel void ik_moe_f32_gate_up(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const uint *ids [[buffer(2)]],
    device float *h [[buffer(3)]],
    constant IkMoe &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    ik_moe_gate_up_at<IK_FMT_F32>(w, x, ids, h, p, tg, lane);
}

kernel void ik_moe_q8_down(
    device const uchar *w [[buffer(0)]],
    device const float *h [[buffer(1)]],
    device const uint *ids [[buffer(2)]],
    device const float *route [[buffer(3)]],
    device float *ys [[buffer(4)]],
    constant IkMoe &p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    ik_moe_down_at<IK_FMT_Q8>(w, h, ids, route, ys, p, tg, lane);
}

kernel void ik_moe_f32_down(
    device const uchar *w [[buffer(0)]],
    device const float *h [[buffer(1)]],
    device const uint *ids [[buffer(2)]],
    device const float *route [[buffer(3)]],
    device float *ys [[buffer(4)]],
    constant IkMoe &p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    ik_moe_down_at<IK_FMT_F32>(w, h, ids, route, ys, p, tg, lane);
}

kernel void ik_moe_bf16_gate_up(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const uint *ids [[buffer(2)]],
    device float *h [[buffer(3)]],
    constant IkMoe &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    ik_moe_gate_up_at<IK_FMT_BF16>(w, x, ids, h, p, tg, lane);
}

kernel void ik_moe_bf16_down(
    device const uchar *w [[buffer(0)]],
    device const float *h [[buffer(1)]],
    device const uint *ids [[buffer(2)]],
    device const float *route [[buffer(3)]],
    device float *ys [[buffer(4)]],
    constant IkMoe &p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    ik_moe_down_at<IK_FMT_BF16>(w, h, ids, route, ys, p, tg, lane);
}

// out[t][i] = the sum over the k_used slots of token t, in pick order
// (descending selection score, as llama.cpp's llama-graph.cpp:2719-2722
// sums). reflayer0::ffn_stage sums the routed experts in ascending expert id
// order instead, a few ulps apart, so a layer-level GPU-vs-scalar gate must
// allow for it on top of the per-kernel gates (the TOL_MOE_* constants in
// kernels.rs, measured per kernel).
kernel void ik_moe_sum(
    device const float *ys [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant IkMoe &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint i = gid.x;
    const uint t = gid.y;
    if (i >= p.d) {
        return;
    }
    device const float *yt = ys + (ulong)t * p.k_used * p.d;
    float acc = 0.0f;
    for (uint j = 0; j < p.k_used; ++j) {
        acc += yt[(ulong)j * p.d + i];
    }
    out[(ulong)t * p.d + i] = acc;
}

// Grouped Q8_0 experts for many tokens, after flint's moe_group: perm lists
// the slots grouped by expert, and tile t covers perm[tiles[t].y .. + tiles[t].z)
// (at most 16 slots) of expert tiles[t].x. One simdgroup per (weight row,
// tile) reads the row once and accumulates every slot of the tile at the
// same time, each dot in the per-slot kernels' lane and block order. Grid
// rows past n_tiles return at once.
kernel void ik_moe_q8_mm_gate_up(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const uint *perm [[buffer(2)]],
    device const uint3 *tiles [[buffer(3)]],
    device const uint *n_tiles [[buffer(4)]],
    device float *h [[buffer(5)]],
    constant IkMoe &p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tg.y >= n_tiles[0] || tg.x >= p.f) {
        return;
    }
    const uint3 tile = tiles[tg.y];
    const uint n = min(tile.z, 16u);
    device const uchar *base = w + (ulong)tile.x * p.expert_gu;
    device const uchar *gr = base + (ulong)tg.x * p.row_gu;
    device const uchar *ur = base + (ulong)(p.f + tg.x) * p.row_gu;
    float ag[16] = {};
    float au[16] = {};
    for (uint b = lane; b < p.d / 32; b += 32) {
        const float dg = float(*(device const half *)(gr + b * 34));
        const float du = float(*(device const half *)(ur + b * 34));
        device const char *qg = (device const char *)(gr + b * 34 + 2);
        device const char *qu = (device const char *)(ur + b * 34 + 2);
        for (uint ts = 0; ts < n; ++ts) {
            device const float *xb = x + (ulong)(perm[tile.y + ts] / p.k_used) * p.d + b * 32;
            float sg = 0.0f;
            float su = 0.0f;
            for (uint i = 0; i < 32; ++i) {
                sg += float(qg[i]) * xb[i];
                su += float(qu[i]) * xb[i];
            }
            ag[ts] += sg * dg;
            au[ts] += su * du;
        }
    }
    for (uint ts = 0; ts < n; ++ts) {
        const float g = simd_sum(ag[ts]);
        const float u = simd_sum(au[ts]);
        if (lane == 0) {
            h[(ulong)perm[tile.y + ts] * p.f + tg.x] = MOE_ACT(g, u);
        }
    }
}

kernel void ik_moe_q8_mm_down(
    device const uchar *w [[buffer(0)]],
    device const float *h [[buffer(1)]],
    device const uint *perm [[buffer(2)]],
    device const uint3 *tiles [[buffer(3)]],
    device const uint *n_tiles [[buffer(4)]],
    device const float *route [[buffer(5)]],
    device float *ys [[buffer(6)]],
    constant IkMoe &p [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tg.y >= n_tiles[0] || tg.x >= p.d) {
        return;
    }
    const uint3 tile = tiles[tg.y];
    const uint n = min(tile.z, 16u);
    device const uchar *wr = w + (ulong)tile.x * p.expert_dn + (ulong)tg.x * p.row_dn;
    float acc[16] = {};
    for (uint b = lane; b < p.f / 32; b += 32) {
        const float d = float(*(device const half *)(wr + b * 34));
        device const char *q = (device const char *)(wr + b * 34 + 2);
        for (uint ts = 0; ts < n; ++ts) {
            device const float *hb = h + (ulong)perm[tile.y + ts] * p.f + b * 32;
            float s = 0.0f;
            for (uint i = 0; i < 32; ++i) {
                s += float(q[i]) * hb[i];
            }
            acc[ts] += s * d;
        }
    }
    for (uint ts = 0; ts < n; ++ts) {
        const float a = simd_sum(acc[ts]);
        if (lane == 0) {
            const uint slot = perm[tile.y + ts];
            ys[(ulong)slot * p.d + tg.x] = a * route[slot];
        }
    }
}

// The NVFP4 dot of one 16-value run (block b, run s) of a weight row with
// the input run xr, in flint's rows_dot order (low then high nibbles of 8
// code bytes, summed, times the block scale); all f32. KVALUES and
// ue4m3_to_f32 come from flint's nvfp4.metal, compiled before this file.
inline float ik_nv_run(device const uchar *row, uint b, uint s, device const float *xr) {
    device const uchar *blk = row + b * 36;
    device const uint *qw = (device const uint *)(blk + 4 + s * 8);
    const uint q[2] = {qw[0], qw[1]};
    device const packed_float4 *xs = (device const packed_float4 *)xr;
    const float4 xv[4] = {float4(xs[0]), float4(xs[1]), float4(xs[2]), float4(xs[3])};
    float lo = 0.0f;
    float hi = 0.0f;
    for (uint j = 0; j < 8; ++j) {
        const uint byte = (q[j >> 2] >> ((j & 3) * 8)) & 0xFF;
        lo += KVALUES[byte & 0xF] * xv[j >> 2][j & 3];
        hi += KVALUES[byte >> 4] * xv[2 + (j >> 2)][j & 3];
    }
    return (lo + hi) * ue4m3_to_f32(blk[s]);
}

// Grouped NVFP4 experts in f32, the Q8_0 grouped kernels' layout over
// moe_group's tiles: one simdgroup per (weight row, tile) reads the row
// once for every slot of the tile, each dot in the order of flint's
// per-slot moe_gate_up / moe_down (lanes over 16-value runs); the results
// agree with the per-slot ones within 3.3e-7 (not bit-equal, unlike Q8_0). gs holds one scale per expert, applied
// to gate and up (the fused tensor has one .scale); ds likewise for down.
kernel void ik_moe_nv_mm_gate_up(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const uint *perm [[buffer(2)]],
    device const uint3 *tiles [[buffer(3)]],
    device const uint *n_tiles [[buffer(4)]],
    device const float *gs [[buffer(5)]],
    device float *h [[buffer(6)]],
    constant IkMoe &p [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tg.y >= n_tiles[0] || tg.x >= p.f) {
        return;
    }
    const uint3 tile = tiles[tg.y];
    const uint n = min(tile.z, 16u);
    device const uchar *base = w + (ulong)tile.x * p.expert_gu;
    device const uchar *gr = base + (ulong)tg.x * p.row_gu;
    device const uchar *ur = base + (ulong)(p.f + tg.x) * p.row_gu;
    float ag[16] = {};
    float au[16] = {};
    for (uint sb = lane; sb < p.d / 16; sb += 32) {
        const uint b = sb >> 2;
        const uint s = sb & 3;
        for (uint ts = 0; ts < n; ++ts) {
            device const float *xr = x + (ulong)(perm[tile.y + ts] / p.k_used) * p.d + b * 64 + s * 16;
            ag[ts] += ik_nv_run(gr, b, s, xr);
            au[ts] += ik_nv_run(ur, b, s, xr);
        }
    }
    for (uint ts = 0; ts < n; ++ts) {
        const float g = simd_sum(ag[ts]) * gs[tile.x];
        const float u = simd_sum(au[ts]) * gs[tile.x];
        if (lane == 0) {
            h[(ulong)perm[tile.y + ts] * p.f + tg.x] = MOE_ACT(g, u);
        }
    }
}

kernel void ik_moe_nv_mm_down(
    device const uchar *w [[buffer(0)]],
    device const float *h [[buffer(1)]],
    device const uint *perm [[buffer(2)]],
    device const uint3 *tiles [[buffer(3)]],
    device const uint *n_tiles [[buffer(4)]],
    device const float *ds [[buffer(5)]],
    device const float *route [[buffer(6)]],
    device float *ys [[buffer(7)]],
    constant IkMoe &p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tg.y >= n_tiles[0] || tg.x >= p.d) {
        return;
    }
    const uint3 tile = tiles[tg.y];
    const uint n = min(tile.z, 16u);
    device const uchar *wr = w + (ulong)tile.x * p.expert_dn + (ulong)tg.x * p.row_dn;
    float acc[16] = {};
    for (uint sb = lane; sb < p.f / 16; sb += 32) {
        const uint b = sb >> 2;
        const uint s = sb & 3;
        for (uint ts = 0; ts < n; ++ts) {
            acc[ts] += ik_nv_run(wr, b, s, h + (ulong)perm[tile.y + ts] * p.f + b * 64 + s * 16);
        }
    }
    for (uint ts = 0; ts < n; ++ts) {
        const float a = simd_sum(acc[ts]);
        if (lane == 0) {
            const uint slot = perm[tile.y + ts];
            ys[(ulong)slot * p.d + tg.x] = a * ds[tile.x] * route[slot];
        }
    }
}

// Split attention (Spec D). The keys of query t (position pos0 + t, keys
// lo ..= pos0 + t, lo past the window) are cut into splits of
// ik_attn_split(n) keys. One threadgroup (4 simdgroups) per (kv head,
// split, query) runs, for each query head of the kv head's group, an online
// softmax over its split: the running max, the sum of exps and the
// exp-weighted sum of V, the lanes spread over the head dim so every K and
// V row read is coalesced and shared by the group. ik_attn_merge then folds
// the splits and the zero-logit sink. A query's arithmetic depends only on
// its own position, so it gives the same bits alone or in a block. Every
// exp is precise (fast math; the arguments are never positive). The per-
// split partials live at part[t][head][split][hd + 2]: the weighted V sum,
// then the max, then the sum of exps. IK_ATTN_MAX_HD, IK_ATTN_MAX_G,
// IK_ATTN_MAX_REL, IK_ATTN_SPLIT_MIN and IK_ATTN_MAX_SPLITS are defined by
// kernels.rs source() from its ATTN_* constants.

struct IkAttnS {
    uint pos0;
    uint t_n;
    uint heads;
    uint kv_heads;
    uint hd;
    uint n_rel;
    uint extent;
    uint window;
    float scale;
};

// The first key the query at position p attends.
inline uint ik_attn_lo(uint p, uint window) {
    return (window != 0 && p + 1 > window) ? p + 1 - window : 0;
}

// Keys per split for a query over n keys: at least IK_ATTN_SPLIT_MIN, and
// never more than IK_ATTN_MAX_SPLITS splits (kernels.rs attn_splits).
inline uint ik_attn_split(uint n) {
    return max((uint)IK_ATTN_SPLIT_MIN, (n + IK_ATTN_MAX_SPLITS - 1) / IK_ATTN_MAX_SPLITS);
}

template <typename KV>
inline void ik_attn_part_at(
    device const float *q,
    device const KV *k,
    device const KV *v,
    device const float *r,
    device const float *sinks,
    device const float *table,
    device float *part,
    constant IkAttnS &p,
    uint3 tg,
    uint sg,
    uint lane,
    threadgroup float *tm,
    threadgroup float *tl,
    threadgroup float *to)
{
    const uint kh = tg.x;
    const uint sp = tg.y;
    const uint t = tg.z;
    const uint pq = p.pos0 + t;
    const uint lo = ik_attn_lo(pq, p.window);
    const uint n = pq + 1 - lo;
    const uint split = ik_attn_split(n);
    const uint k0 = lo + sp * split;
    if (k0 > pq) {
        return;  // this query has fewer splits (uniform over the threadgroup)
    }
    const uint k1 = min(k0 + split, pq + 1);
    const uint g_n = p.heads / p.kv_heads;
    const uint per = (p.hd + 31) / 32;
    // m starts at 0, the sink's logit, as the scalar softmax's max over the
    // scores and the sink: no infinities anywhere (the fast-math build may
    // assume none), and every exp argument stays at or below 0
    float qr[IK_ATTN_MAX_G][8];
    float rr[IK_ATTN_MAX_G];
    float sk[IK_ATTN_MAX_G];
    float m[IK_ATTN_MAX_G];
    float l[IK_ATTN_MAX_G];
    float o[IK_ATTN_MAX_G][8];
    for (uint g = 0; g < g_n; ++g) {
        const uint hq = kh * g_n + g;
        device const float *qh = q + ((ulong)t * p.heads + hq) * p.hd;
        for (uint i = 0; i < per; ++i) {
            const uint d = lane + 32 * i;
            qr[g][i] = d < p.hd ? qh[d] : 0.0f;
            o[g][i] = 0.0f;
        }
        rr[g] = lane < p.n_rel ? r[((ulong)t * p.heads + hq) * p.n_rel + lane] : 0.0f;
        sk[g] = sinks[(ulong)t * p.heads + hq];
        m[g] = 0.0f;
        l[g] = 0.0f;
    }
    for (uint kv = k0 + sg; kv < k1; kv += 4) {
        device const KV *kr = k + ((ulong)kv * p.kv_heads + kh) * p.hd;
        device const KV *vr = v + ((ulong)kv * p.kv_heads + kh) * p.hd;
        const uint row = min(pq - kv, p.extent);  // the pad row past the extent
        const float tv = (row < p.extent && lane < p.n_rel) ? table[(ulong)row * p.n_rel + lane] : 0.0f;
        float kx[8];
        float vx[8];
        for (uint i = 0; i < per; ++i) {
            const uint d = lane + 32 * i;
            kx[i] = d < p.hd ? float(kr[d]) : 0.0f;
            vx[i] = d < p.hd ? float(vr[d]) : 0.0f;
        }
        for (uint g = 0; g < g_n; ++g) {
            float qk = 0.0f;
            for (uint i = 0; i < per; ++i) {
                qk += qr[g][i] * kx[i];
            }
            const float sc = simd_sum(qk) * p.scale + (simd_sum(tv * rr[g]) - sk[g]);
            const float mn = max(m[g], sc);
            const float a = precise::exp(m[g] - mn);
            const float ev = precise::exp(sc - mn);
            l[g] = l[g] * a + ev;
            for (uint i = 0; i < per; ++i) {
                o[g][i] = o[g][i] * a + ev * vx[i];
            }
            m[g] = mn;
        }
    }
    // fold the four simdgroups of each head into the split's partial
    for (uint g = 0; g < g_n; ++g) {
        if (lane == 0) {
            tm[sg] = m[g];
            tl[sg] = l[g];
        }
        for (uint i = 0; i < per; ++i) {
            const uint d = lane + 32 * i;
            if (d < p.hd) {
                to[sg * IK_ATTN_MAX_HD + d] = o[g][i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float mx = tm[0];
            for (uint j = 1; j < 4; ++j) {
                mx = max(mx, tm[j]);
            }
            float f[4];
            float ls = 0.0f;
            for (uint j = 0; j < 4; ++j) {
                f[j] = precise::exp(tm[j] - mx);  // a simdgroup with no keys has l = o = 0
                ls += tl[j] * f[j];
            }
            const uint ho = kh * g_n + g;
            device float *pr = part + (((ulong)t * p.heads + ho) * IK_ATTN_MAX_SPLITS + sp) * (p.hd + 2);
            for (uint i = 0; i < per; ++i) {
                const uint d = lane + 32 * i;
                if (d < p.hd) {
                    float acc = 0.0f;
                    for (uint j = 0; j < 4; ++j) { acc += to[j * IK_ATTN_MAX_HD + d] * f[j]; }
                    pr[d] = acc;
                }
            }
            if (lane == 0) {
                pr[p.hd] = mx;
                pr[p.hd + 1] = ls;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void ik_attn_part(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const float *r [[buffer(3)]],
    device const float *sinks [[buffer(4)]],
    device const float *table [[buffer(5)]],
    device float *part [[buffer(6)]],
    constant IkAttnS &p [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tm[4];
    threadgroup float tl[4];
    threadgroup float to[4 * IK_ATTN_MAX_HD];
    ik_attn_part_at<float>(q, k, v, r, sinks, table, part, p, tg, sg, lane, tm, tl, to);
}

// The splits of query t, head h (grid (heads, t_n), one simdgroup) folded
// with the sink's zero logit: out = sum_s o_s e^(m_s - M) / (e^-M + sum_s
// l_s e^(m_s - M)), M = max(0, m_s).
kernel void ik_attn_merge(
    device const float *part [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant IkAttnS &p [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = tg.x;
    const uint t = tg.y;
    const uint pq = p.pos0 + t;
    const uint n = pq + 1 - ik_attn_lo(pq, p.window);
    const uint split = ik_attn_split(n);
    const uint ns = (n + split - 1) / split;
    const uint w = p.hd + 2;
    device const float *pr = part + ((ulong)t * p.heads + h) * IK_ATTN_MAX_SPLITS * w;
    float mx = 0.0f;  // the sink's zero logit
    for (uint s = 0; s < ns; ++s) { mx = max(mx, pr[s * w + p.hd]); }
    float tot = precise::exp(-mx);  // the sink's share
    for (uint s = 0; s < ns; ++s) { tot += pr[s * w + p.hd + 1] * precise::exp(pr[s * w + p.hd] - mx); }
    for (uint d = lane; d < p.hd; d += 32) {
        float acc = 0.0f;
        for (uint s = 0; s < ns; ++s) { acc += pr[s * w + d] * precise::exp(pr[s * w + p.hd] - mx); }
        out[((ulong)t * p.heads + h) * p.hd + d] = acc / tot;
    }
}

// Spec D controllers, two dispatches per controller. W is F32, BF16 or
// Q8_0 (whole blocks per row), read element by element.
struct IkCtrl {
    uint hidden;
    uint rank;
    uint down_rb;  // bytes of one down row
    uint up_rb;    // bytes of one gain (and forget) row
    float eps;
};

template <uint FMT>
inline float ik_ctrl_w(device const uchar *w, uint row_bytes, uint row, uint col) {
    device const uchar *wr = w + (ulong)row * row_bytes;
    if (FMT == IK_FMT_Q8) {
        device const uchar *blk = wr + (col / 32) * 34;
        return float(*(device const half *)blk) * float(((device const char *)(blk + 2))[col % 32]);
    }
    if (FMT == IK_FMT_BF16) {
        return ik_bf16(((device const ushort *)wr)[col]);
    }
    return ((device const float *)wr)[col];
}

// The inverse RMS of hidden values, in ik_rms_norm's exact order (a
// 256-thread stride, simd sums, the 8 partials added in order), so every
// normalised value is the bits ik_rms_norm writes. All 256 threads get it.
inline float ik_ctrl_inv(device const float *x, constant IkCtrl &p, uint tid, uint sg, uint lane, threadgroup float *part) {
    float s = 0.0f;
    for (uint c = tid; c < p.hidden; c += 256) {
        const float v = x[c];
        s += v * v;
    }
    s = simd_sum(s);
    if (lane == 0) {
        part[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint g8 = 0; g8 < 8; ++g8) { tot += part[g8]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return 1.0f / sqrt(tot / float(p.hidden) + p.eps);
}

// g[t][r] = down[r] . concat(rms(cur[t]), rms(msg[t])): one threadgroup
// (256 threads) per (rank row r, token t), the dot spread over the 256.
template <uint FMT>
inline void ik_ctrl_down_at(
    device const uchar *w,
    device const float *cur,
    device const float *msg,
    device float *g,
    constant IkCtrl &p,
    uint2 tg,
    uint tid,
    uint sg,
    uint lane,
    threadgroup float *part)
{
    const uint r = tg.x;
    device const float *ct = cur + (ulong)tg.y * p.hidden;
    device const float *mt = msg + (ulong)tg.y * p.hidden;
    const float ic = ik_ctrl_inv(ct, p, tid, sg, lane, part);
    const float im = ik_ctrl_inv(mt, p, tid, sg, lane, part);
    float acc = 0.0f;
    for (uint c = tid; c < 2 * p.hidden; c += 256) {
        const float x = c < p.hidden ? ct[c] * ic : mt[c - p.hidden] * im;
        acc += ik_ctrl_w<FMT>(w, p.down_rb, r, c) * x;
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        part[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint g8 = 0; g8 < 8; ++g8) { s += part[g8]; }
        g[(ulong)tg.y * p.rank + r] = s;
    }
}

// out[t][i] = (cur - tanh(fp) cur) + tanh(gp) msg with gp = gain[i] . g[t],
// fp = forget[i] . g[t]: one simdgroup per channel i (8 per threadgroup),
// token t; the lanes stride the rank in ik_mv_f32's order, and the mix is
// llama.cpp's order with precise tanh (the pre-activations reach the
// hundreds). out may be exactly cur.
template <uint FMT>
inline void ik_ctrl_up_at(
    device const uchar *gain,
    device const uchar *forget,
    device const float *g,
    device const float *cur,
    device const float *msg,
    device float *out,
    constant IkCtrl &p,
    uint2 tg,
    uint sg,
    uint lane)
{
    const uint i = tg.x * 8 + sg;
    if (i >= p.hidden) {
        return;
    }
    device const float *gt = g + (ulong)tg.y * p.rank;
    float a = 0.0f;
    float b = 0.0f;
    for (uint j = lane; j < p.rank; j += 32) {
        a += ik_ctrl_w<FMT>(gain, p.up_rb, i, j) * gt[j];
        b += ik_ctrl_w<FMT>(forget, p.up_rb, i, j) * gt[j];
    }
    const float gv = simd_sum(a);
    const float fv = simd_sum(b);
    if (lane == 0) {
        const ulong at = (ulong)tg.y * p.hidden + i;
        const float cv = cur[at];
        out[at] = (cv - precise::tanh(fv) * cv) + precise::tanh(gv) * msg[at];
    }
}

#define IK_CTRL_KERNELS(SUFFIX, FMT)                                                   \
kernel void ik_ctrl_down_##SUFFIX(                                                      \
    device const uchar *w [[buffer(0)]],                                                \
    device const float *cur [[buffer(1)]],                                              \
    device const float *msg [[buffer(2)]],                                              \
    device float *g [[buffer(3)]],                                                      \
    constant IkCtrl &p [[buffer(4)]],                                                   \
    uint2 tg [[threadgroup_position_in_grid]],                                          \
    uint2 tid [[thread_position_in_threadgroup]],                                       \
    uint sg [[simdgroup_index_in_threadgroup]],                                         \
    uint lane [[thread_index_in_simdgroup]])                                            \
{                                                                                       \
    threadgroup float part[8];                                                          \
    ik_ctrl_down_at<FMT>(w, cur, msg, g, p, tg, tid.x, sg, lane, part);                 \
}                                                                                       \
kernel void ik_ctrl_up_##SUFFIX(                                                        \
    device const uchar *gain [[buffer(0)]],                                             \
    device const uchar *forget [[buffer(1)]],                                           \
    device const float *g [[buffer(2)]],                                                \
    device const float *cur [[buffer(3)]],                                              \
    device const float *msg [[buffer(4)]],                                              \
    device float *out [[buffer(5)]],                                                    \
    constant IkCtrl &p [[buffer(6)]],                                                   \
    uint2 tg [[threadgroup_position_in_grid]],                                          \
    uint sg [[simdgroup_index_in_threadgroup]],                                         \
    uint lane [[thread_index_in_simdgroup]])                                            \
{                                                                                       \
    ik_ctrl_up_at<FMT>(gain, forget, g, cur, msg, out, p, tg, sg, lane);                \
}

IK_CTRL_KERNELS(f32, IK_FMT_F32)
IK_CTRL_KERNELS(bf16, IK_FMT_BF16)
IK_CTRL_KERNELS(q8, IK_FMT_Q8)

// Two rows per simdgroup, four simdgroups (8 rows) per threadgroup; grid y
// is the token.
kernel void ik_mv_bf16_v(
    device const ushort4 *w [[buffer(0)]],
    device const float4 *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant IkMv &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint k4 = p.k / 4;
    device const float4 *xr = x + (ulong)tg.y * (p.x_stride / 4);
    for (uint rr = 0; rr < 2; ++rr) {
        const uint row = (tg.x * 4 + sg) * 2 + rr;
        if (row >= p.n) {
            return;
        }
        const float acc = simd_sum(ik_bf16v_dot(w + (ulong)row * k4, xr, k4, lane));
        if (lane == 0) {
            y[(ulong)tg.y * p.y_stride + row] = acc;
        }
    }
}

// Up to 8 one-token matvecs of one weight type in one dispatch (Spec D
// fusion): entry m covers grid rows start[m] .. start[m + 1] and reads its
// own weight, input and output (buffers m, 8 + m, 16 + m). Each row is the
// single kernel's inline dot, one simdgroup per row, so the outputs are the
// single kernels' bits.
struct IkMvMulti {
    uint n;
    uint start[9];
    uint k[8];
    uint row_bytes[8];
};

template <typename T>
inline T ik_pick8(uint m, T a0, T a1, T a2, T a3, T a4, T a5, T a6, T a7) {
    switch (m) {
        case 0: return a0;
        case 1: return a1;
        case 2: return a2;
        case 3: return a3;
        case 4: return a4;
        case 5: return a5;
        case 6: return a6;
        default: return a7;
    }
}

#define IK_MULTI_BUFS                                                                         \
    device const uchar *w0 [[buffer(0)]], device const uchar *w1 [[buffer(1)]],              \
    device const uchar *w2 [[buffer(2)]], device const uchar *w3 [[buffer(3)]],              \
    device const uchar *w4 [[buffer(4)]], device const uchar *w5 [[buffer(5)]],              \
    device const uchar *w6 [[buffer(6)]], device const uchar *w7 [[buffer(7)]],              \
    device const float *x0 [[buffer(8)]], device const float *x1 [[buffer(9)]],              \
    device const float *x2 [[buffer(10)]], device const float *x3 [[buffer(11)]],            \
    device const float *x4 [[buffer(12)]], device const float *x5 [[buffer(13)]],            \
    device const float *x6 [[buffer(14)]], device const float *x7 [[buffer(15)]],            \
    device float *y0 [[buffer(16)]], device float *y1 [[buffer(17)]],                        \
    device float *y2 [[buffer(18)]], device float *y3 [[buffer(19)]],                        \
    device float *y4 [[buffer(20)]], device float *y5 [[buffer(21)]],                        \
    device float *y6 [[buffer(22)]], device float *y7 [[buffer(23)]],                        \
    constant IkMvMulti &p [[buffer(24)]]

// grid row `row` (below p.start[p.n]): find its entry, then its dot
#define IK_MULTI_ROW(DOT)                                                                     \
    {                                                                                         \
        uint m = 0;                                                                           \
        while (m + 1 < p.n && row >= p.start[m + 1]) { ++m; }                                 \
        const uint r = row - p.start[m];                                                      \
        device const uchar *w = ik_pick8(m, w0, w1, w2, w3, w4, w5, w6, w7);                  \
        device const float *x = ik_pick8(m, x0, x1, x2, x3, x4, x5, x6, x7);                  \
        device float *y = ik_pick8(m, y0, y1, y2, y3, y4, y5, y6, y7);                        \
        const float acc = simd_sum(DOT);                                                      \
        if (lane == 0) {                                                                      \
            y[r] = acc;                                                                       \
        }                                                                                     \
    }

#define IK_MULTI_KERNEL(NAME, DOT)                                                            \
kernel void NAME(IK_MULTI_BUFS,                                                               \
    uint row [[threadgroup_position_in_grid]],                                                \
    uint lane [[thread_index_in_simdgroup]])                                                  \
{                                                                                             \
    if (row >= p.start[p.n]) {                                                                \
        return;                                                                               \
    }                                                                                         \
    IK_MULTI_ROW(DOT)                                                                         \
}

IK_MULTI_KERNEL(ik_mv_multi_q8_0, ik_q8_dot(w + (ulong)r * p.row_bytes[m], x, p.k[m], lane))
IK_MULTI_KERNEL(ik_mv_multi_bf16, ik_bf16_dot(w + (ulong)r * p.row_bytes[m], x, p.k[m], lane))
IK_MULTI_KERNEL(ik_mv_multi_f32, ik_f32_dot(w + (ulong)r * p.row_bytes[m], x, p.k[m], lane))

// The vectorised BF16 entries keep ik_mv_bf16_v's layout, where its speed
// comes from: two rows per simdgroup, four simdgroups (8 rows) per
// threadgroup. Each row still finds its own entry.
kernel void ik_mv_multi_bf16_v(IK_MULTI_BUFS,
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    for (uint rr = 0; rr < 2; ++rr) {
        const uint row = (tgid * 4 + sg) * 2 + rr;
        if (row >= p.start[p.n]) {
            return;
        }
        IK_MULTI_ROW(ik_bf16v_dot((device const ushort4 *)(w + (ulong)r * p.row_bytes[m]), (device const float4 *)x, p.k[m] / 4, lane))
    }
}

// Few-row F32 and BF16 matvecs (Spec D; the router's 128 rows): one
// threadgroup of 256 threads per (row, token), the columns over all 256,
// the 8 simdgroup partials added in order.
template <uint FMT>
inline void ik_mv_wide_at(
    device const uchar *w,
    device const float *x,
    device float *y,
    constant IkMv &p,
    uint2 tg,
    uint tid,
    uint sg,
    uint lane,
    threadgroup float *part)
{
    if (tg.x >= p.n) {
        return;
    }
    device const uchar *wr = w + (ulong)tg.x * p.row_bytes;
    device const float *xr = x + (ulong)tg.y * p.x_stride;
    float acc = 0.0f;
    for (uint c = tid; c < p.k; c += 256) {
        const float wv = FMT == IK_FMT_BF16 ? ik_bf16(((device const ushort *)wr)[c]) : ((device const float *)wr)[c];
        acc += wv * xr[c];
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        part[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float acc8 = 0.0f;
        for (uint g8 = 0; g8 < 8; ++g8) { acc8 += part[g8]; }
        y[(ulong)tg.y * p.y_stride + tg.x] = acc8;
    }
}

kernel void ik_mv_wide_f32(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant IkMv &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[8];
    ik_mv_wide_at<IK_FMT_F32>(w, x, y, p, tg, tid2.x, sg, lane, part);
}

kernel void ik_mv_wide_bf16(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant IkMv &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[8];
    ik_mv_wide_at<IK_FMT_BF16>(w, x, y, p, tg, tid2.x, sg, lane, part);
}

// The split attention over an f16 K/V cache (Spec D, optional): the same
// arithmetic, each key and value widened to f32 as it is read.
kernel void ik_attn_part_h(
    device const float *q [[buffer(0)]],
    device const half *k [[buffer(1)]],
    device const half *v [[buffer(2)]],
    device const float *r [[buffer(3)]],
    device const float *sinks [[buffer(4)]],
    device const float *table [[buffer(5)]],
    device float *part [[buffer(6)]],
    constant IkAttnS &p [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tm[4];
    threadgroup float tl[4];
    threadgroup float to[4 * IK_ATTN_MAX_HD];
    ik_attn_part_at<half>(q, k, v, r, sinks, table, part, p, tg, sg, lane, tm, tl, to);
}

// y[i] = half(x[i]) (round to nearest even), for writing K/V rows into an
// f16 cache.
kernel void ik_to_f16(
    device const float *x [[buffer(0)]],
    device half *y [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i < n) {
        y[i] = half(x[i]);
    }
}

// Token-tiled dense products (Spec D, the batched graph): one simdgroup per
// (weight row, tile of IK_MM_TILE tokens) reads the row once and keeps one
// accumulator per token. Each token's dot runs in the single-token kernel's
// lane and block order (Q8_0 as ik_mv_q8_0, F32 as ik_mv_f32, BF16 as
// ik_mv_bf16 or, on aligned rows, ik_mv_bf16_v), so a token gets the same
// bits batched or alone.
#define IK_MM_TILE 8
struct IkMm {
    uint k;
    uint n;
    uint row_bytes;
    uint x_stride;
    uint y_stride;
    uint tokens;
};

#define IK_MM_HEAD                                                  \
    const uint row = tg.x;                                          \
    const uint t0 = tg.y * IK_MM_TILE;                              \
    if (row >= p.n || t0 >= p.tokens) {                             \
        return;                                                     \
    }                                                               \
    const uint nt = min((uint)IK_MM_TILE, p.tokens - t0);           \
    device const uchar *wr = w + (ulong)row * p.row_bytes;          \
    float acc[IK_MM_TILE] = {};

#define IK_MM_TAIL                                                  \
    for (uint t = 0; t < nt; ++t) {                                 \
        const float a = simd_sum(acc[t]);                           \
        if (lane == 0) {                                            \
            y[(ulong)(t0 + t) * p.y_stride + row] = a;              \
        }                                                           \
    }

kernel void ik_mm_q8_0(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant IkMm &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    IK_MM_HEAD
    for (uint b = lane; b < p.k / 32; b += 32) {
        device const uchar *blk = wr + b * 34;
        const float d = float(*(device const half *)blk);
        device const char *q = (device const char *)(blk + 2);
        for (uint t = 0; t < nt; ++t) {
            device const float *xt = x + (ulong)(t0 + t) * p.x_stride + b * 32;
            float s = 0.0f;
            for (uint i = 0; i < 32; ++i) {
                s += float(q[i]) * xt[i];
            }
            acc[t] += s * d;
        }
    }
    IK_MM_TAIL
}

kernel void ik_mm_f32(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant IkMm &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    IK_MM_HEAD
    device const float *wf = (device const float *)wr;
    for (uint i = lane; i < p.k; i += 32) {
        const float wv = wf[i];
        for (uint t = 0; t < nt; ++t) {
            acc[t] += wv * x[(ulong)(t0 + t) * p.x_stride + i];
        }
    }
    IK_MM_TAIL
}

kernel void ik_mm_bf16(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant IkMm &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    IK_MM_HEAD
    device const ushort *wb = (device const ushort *)wr;
    for (uint i = lane; i < p.k; i += 32) {
        const float wv = ik_bf16(wb[i]);
        for (uint t = 0; t < nt; ++t) {
            acc[t] += wv * x[(ulong)(t0 + t) * p.x_stride + i];
        }
    }
    IK_MM_TAIL
}

kernel void ik_mm_bf16_v(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant IkMm &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    IK_MM_HEAD
    device const ushort4 *w4 = (device const ushort4 *)wr;
    for (uint i = lane; i < p.k / 4; i += 32) {
        const ushort4 h = w4[i];
        const float4 wf = float4(ik_bf16(h.x), ik_bf16(h.y), ik_bf16(h.z), ik_bf16(h.w));
        for (uint t = 0; t < nt; ++t) {
            acc[t] += dot(wf, ((device const float4 *)(x + (ulong)(t0 + t) * p.x_stride))[i]);
        }
    }
    IK_MM_TAIL
}

// t_n tokens of the causal short conv (Spec D, the batched graph), token by
// token with ik_conv_step's arithmetic, the last n_conv - 1 raw inputs kept
// in registers; reads hist, writes the history after the last token to
// hist_out (which may be hist). c and y hold one row per token, dyn one row
// of dyn_heads * n_conv taps per token. At most IK_CONV_MAX taps
// (kernels.rs CONV_MAX_TAPS).
#define IK_CONV_MAX 8
struct IkConvB {
    uint channels;
    uint n_conv;
    uint dyn_heads;
    float norm;
    uint t_n;
};

kernel void ik_conv_block(
    device const float *c [[buffer(0)]],
    device const float *hist [[buffer(1)]],
    device const float *taps [[buffer(2)]],
    device const float *dyn [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant IkConvB &p [[buffer(5)]],
    device float *hist_out [[buffer(6)]],
    uint ch [[thread_position_in_grid]])
{
    if (ch >= p.channels) {
        return;
    }
    const uint past = p.n_conv - 1;
    float win[IK_CONV_MAX];
    for (uint i = 0; i < past; ++i) {
        win[i] = hist[(ulong)i * p.channels + ch];
    }
    const uint dh = p.dyn_heads != 0 ? ch / (p.channels / p.dyn_heads) : 0;
    for (uint t = 0; t < p.t_n; ++t) {
        const float cur = c[(ulong)t * p.channels + ch];
        float acc = 0.0f;
        for (uint k = 0; k < p.n_conv; ++k) {
            const float v = k == past ? cur : win[k];
            acc += taps[(ulong)ch * p.n_conv + k] * v;
        }
        if (p.dyn_heads != 0) {
            device const float *dt = dyn + (ulong)t * p.dyn_heads * p.n_conv;
            for (uint lag = 0; lag < p.n_conv; ++lag) {
                const uint at = past - lag;
                const float v = at == past ? cur : win[at];
                acc += dt[dh * p.n_conv + lag] * v;
            }
        }
        y[(ulong)t * p.channels + ch] = (cur + acc) / p.norm;
        for (uint i = 0; i + 1 < past; ++i) { win[i] = win[i + 1]; }
        if (past > 0) {
            win[past - 1] = cur;
        }
    }
    for (uint i = 0; i < past; ++i) { hist_out[(ulong)i * p.channels + ch] = win[i]; }
}
