// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

/* NemoChonk kernels (`metal::nemochonk`), appended after the Qwen4 sources in
 * the same library (see `build.rs`). Every kernel, function, struct and
 * constant here carries a `nemo_` / `kernel_nemo_` prefix so nothing collides
 * with the vendored kernels. */

struct nemo_copy_args {
    uint32_t n;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

/* The smoke kernel: dst[i] = src[i] for i < n, one thread per element. */
[[host_name("kernel_nemo_copy")]]
kernel void kernel_nemo_copy(
        constant nemo_copy_args &args,
        device const float *src,
        device float *dst,
        uint i [[thread_position_in_grid]]) {
    if (i < args.n) {
        dst[i] = src[i];
    }
}

/* --- reductions ---------------------------------------------------------- */

/* Sum of `v` over the threadgroup, returned to every thread. Needs a
 * threadgroup size that is a multiple of 32 (at most 1024) and a 32-float
 * scratch `red`; ends with a barrier so `red` may be reused. */
static inline float nemo_tg_sum(float v, threadgroup float *red, ushort nth,
                                ushort sgitg, ushort tiisg) {
    v = simd_sum(v);
    if (tiisg == 0) red[sgitg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    const ushort nsg = nth / 32;
    for (ushort q = 0; q < nsg; q++) tot += red[q];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tot;
}

/* --- hyper-connections --------------------------------------------------- */

struct nemo_hc_args {
    uint32_t n_embd;
    uint32_t n_stream;   /* S, at most NEMO_HC_MAX_STREAMS */
    uint32_t n_tokens;
    float    eps;
};

#define NEMO_HC_MAX_STREAMS 8

/* HC read of one token (one threadgroup):
 * out[d] = rms_norm(sum_s read[s] * streams[d*S + s]) * norm[d].
 * streams is [T][n_embd*S], out is [T][n_embd]. The mixed value is
 * recomputed in the second pass rather than stored. */
[[host_name("kernel_nemo_hc_read")]]
kernel void kernel_nemo_hc_read(
        constant nemo_hc_args &args,
        device const float *streams,
        device const float *read,
        device const float *norm,
        device float *out,
        uint tok [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort nth [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    if (tok >= args.n_tokens) return;
    threadgroup float red[32];
    const uint E = args.n_embd, S = args.n_stream;
    device const float *st = streams + (uint64_t)tok * E * S;
    device float *o = out + (uint64_t)tok * E;
    float ss = 0.0f;
    for (uint d = tid; d < E; d += nth) {
        float m = 0.0f;
        for (uint s = 0; s < S; s++) m += read[s] * st[d * S + s];
        ss += m * m;
    }
    const float tot = nemo_tg_sum(ss, red, nth, sgitg, tiisg);
    const float inv = 1.0f / sqrt(tot / (float)E + args.eps);
    for (uint d = tid; d < E; d += nth) {
        float m = 0.0f;
        for (uint s = 0; s < S; s++) m += read[s] * st[d * S + s];
        o[d] = m * inv * norm[d];
    }
}

/* HC write, in place, one thread per (d, token):
 * streams[d*S+i] = sum_k mix[i*S+k] * streams[d*S+k] + write[i] * upd[d].
 * Each thread copies its S values before writing any of them, and no other
 * thread touches them. */
[[host_name("kernel_nemo_hc_write")]]
kernel void kernel_nemo_hc_write(
        constant nemo_hc_args &args,
        device float *streams,
        device const float *mix,
        device const float *write,
        device const float *upd,
        uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, tok = gid.y;
    const uint E = args.n_embd, S = args.n_stream;
    if (d >= E || tok >= args.n_tokens || S > NEMO_HC_MAX_STREAMS) return;
    device float *row = streams + ((uint64_t)tok * E + d) * S;
    const float u = upd[(uint64_t)tok * E + d];
    float prev[NEMO_HC_MAX_STREAMS];
    for (uint k = 0; k < S; k++) prev[k] = row[k];
    for (uint i = 0; i < S; i++) {
        float m = 0.0f;
        for (uint k = 0; k < S; k++) m += mix[i * S + k] * prev[k];
        row[i] = m + write[i] * u;
    }
}

/* --- norms --------------------------------------------------------------- */

struct nemo_norm_args {
    uint32_t n;      /* row width */
    uint32_t rows;
    float    eps;
    uint32_t pad0;
};

/* LayerNorm with weight and bias (`LLM_NORM`), one threadgroup per row:
 * out = (x - mean) / sqrt(var + eps) * w + b, two-pass like the CPU. */
[[host_name("kernel_nemo_layer_norm")]]
kernel void kernel_nemo_layer_norm(
        constant nemo_norm_args &args,
        device const float *x,
        device const float *w,
        device const float *b,
        device float *out,
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort nth [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    if (row >= args.rows) return;
    threadgroup float red[32];
    const uint n = args.n;
    device const float *xr = x + (uint64_t)row * n;
    device float *o = out + (uint64_t)row * n;
    float sum = 0.0f;
    for (uint i = tid; i < n; i += nth) sum += xr[i];
    const float mean = nemo_tg_sum(sum, red, nth, sgitg, tiisg) / (float)n;
    float sq = 0.0f;
    for (uint i = tid; i < n; i += nth) {
        const float c = xr[i] - mean;
        sq += c * c;
    }
    const float var = nemo_tg_sum(sq, red, nth, sgitg, tiisg) / (float)n;
    const float scale = 1.0f / sqrt(var + args.eps);
    for (uint i = tid; i < n; i += nth) o[i] = (xr[i] - mean) * scale * w[i] + b[i];
}

/* L2 norm in place (`build_gdn_l2_norm`), one threadgroup per row:
 * x *= 1 / sqrt(sum x^2 + eps). Every thread reads its own elements for the
 * sum before the barrier inside nemo_tg_sum, so the in-place write is safe. */
[[host_name("kernel_nemo_l2_norm")]]
kernel void kernel_nemo_l2_norm(
        constant nemo_norm_args &args,
        device float *x,
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort nth [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    if (row >= args.rows) return;
    threadgroup float red[32];
    const uint n = args.n;
    device float *xr = x + (uint64_t)row * n;
    float ss = 0.0f;
    for (uint i = tid; i < n; i += nth) ss += xr[i] * xr[i];
    const float s = 1.0f / sqrt(nemo_tg_sum(ss, red, nth, sgitg, tiisg) + args.eps);
    for (uint i = tid; i < n; i += nth) xr[i] *= s;
}
