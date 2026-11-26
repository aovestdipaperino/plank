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

// Q8_0: blocks of 34 bytes, an f16 scale then 32 int8 quants.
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
    device const uchar *wr = w + (ulong)row * p.row_bytes;
    device const float *xr = x + (ulong)tg.y * p.x_stride;
    float acc = 0.0f;
    for (uint b = lane; b < p.k / 32; b += 32) {
        device const uchar *blk = wr + b * 34;
        const float d = float(*(device const half *)blk);
        device const char *q = (device const char *)(blk + 2);
        device const float *xb = xr + b * 32;
        float s = 0.0f;
        for (uint i = 0; i < 32; ++i) {
            s += float(q[i]) * xb[i];
        }
        acc += s * d;
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[(ulong)tg.y * p.y_stride + row] = acc;
    }
}

kernel void ik_mv_bf16(
    device const ushort *w [[buffer(0)]],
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
    device const ushort *wr = w + (ulong)row * p.k;
    device const float *xr = x + (ulong)tg.y * p.x_stride;
    float acc = 0.0f;
    for (uint i = lane; i < p.k; i += 32) {
        acc += ik_bf16(wr[i]) * xr[i];
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[(ulong)tg.y * p.y_stride + row] = acc;
    }
}

kernel void ik_mv_f32(
    device const float *w [[buffer(0)]],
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
    device const float *wr = w + (ulong)row * p.k;
    device const float *xr = x + (ulong)tg.y * p.x_stride;
    float acc = 0.0f;
    for (uint i = lane; i < p.k; i += 32) {
        acc += wr[i] * xr[i];
    }
    acc = simd_sum(acc);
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
// ((n_conv-1) rows of `channels`, oldest first) and shifting it. Static tap
// k reads token t-(n_conv-1-k); dynamic tap (head, lag) reads token t-lag.
// One thread per channel; each thread touches only its own column of hist.
struct IkConv {
    uint channels;
    uint n_conv;
    uint dyn_heads;  // 0: static only
    float norm;      // sqrt(n_conv+1), or sqrt(2*n_conv+1) with dynamic taps
};

kernel void ik_conv_step(
    device const float *c [[buffer(0)]],
    device float *hist [[buffer(1)]],
    device const float *taps [[buffer(2)]],
    device const float *dyn [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant IkConv &p [[buffer(5)]],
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
    for (uint i = 0; i + 1 < past; ++i) {
        hist[(ulong)i * p.channels + ch] = hist[(ulong)(i + 1) * p.channels + ch];
    }
    if (past > 0) {
        hist[(ulong)(past - 1) * p.channels + ch] = cur;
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
// their given order. One threadgroup (256 threads) per query; at most
// IK_MIX_MAX states (kernels.rs MIX_MAX_STATES). The exp takes precise::exp
// (the library builds with fast math; its argument is never positive).
#define IK_MIX_MAX 8
struct IkMix {
    uint hidden;
    uint n_states;
    float eps;
};

kernel void ik_mix(
    device const float *states [[buffer(0)]],
    device const float *queries [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant IkMix &p [[buffer(3)]],
    uint j [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float ss[IK_MIX_MAX][8];
    threadgroup float dd[IK_MIX_MAX][8];
    threadgroup float inv[IK_MIX_MAX];
    threadgroup float wgt[IK_MIX_MAX];
    device const float *qj = queries + (ulong)j * p.hidden;
    for (uint i = 0; i < p.n_states; ++i) {
        device const float *st = states + (ulong)i * p.hidden;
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
            o += wgt[i] * (states[(ulong)i * p.hidden + c] * inv[i]);
        }
        out[(ulong)j * p.hidden + c] = o;
    }
}

// The controller's last step: out = (cur - tanh(fp) * cur) + tanh(gp) * msg,
// in llama.cpp's order. Both tanhs are precise: the pre-activations reach
// the hundreds, where the fast-math tanh returns 0 or NaN.
kernel void ik_control_mix(
    device const float *cur [[buffer(0)]],
    device const float *msg [[buffer(1)]],
    device const float *gp [[buffer(2)]],
    device const float *fp [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant uint &n [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) {
        return;
    }
    const float c = cur[i];
    out[i] = (c - precise::tanh(fp[i]) * c) + precise::tanh(gp[i]) * msg[i];
}
