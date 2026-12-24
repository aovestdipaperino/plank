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
 * streams is [T][n_embd*S], out is [T][n_embd]. Caches `read` in registers
 * and keeps up to 8 mixed values per thread so `streams` is only read once
 * whenever n_embd <= 8 * nth (3072 <= 4096 at nth = 512). */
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
    float rv[NEMO_HC_MAX_STREAMS];
    for (uint s = 0; s < S; s++) rv[s] = read[s];
    if (E <= (uint)nth * 8u) {
        float mv[8];
        float ss = 0.0f;
        uint k = 0;
        if (S == 3u) {
            const float r0 = rv[0], r1 = rv[1], r2 = rv[2];
            for (uint d = tid; d < E; d += nth, k++) {
                const uint idx = d * 3u;
                const float m = fma(r2, st[idx + 2u], fma(r1, st[idx + 1u], r0 * st[idx]));
                mv[k] = m;
                ss = fma(m, m, ss);
            }
        } else {
            for (uint d = tid; d < E; d += nth, k++) {
                float m = 0.0f;
                for (uint s = 0; s < S; s++) m = fma(rv[s], st[d * S + s], m);
                mv[k] = m;
                ss = fma(m, m, ss);
            }
        }
        const float tot = nemo_tg_sum(ss, red, nth, sgitg, tiisg);
        const float inv = 1.0f / sqrt(tot / (float)E + args.eps);
        k = 0;
        for (uint d = tid; d < E; d += nth, k++) {
            o[d] = mv[k] * inv * norm[d];
        }
        return;
    }
    float ss = 0.0f;
    for (uint d = tid; d < E; d += nth) {
        float m = 0.0f;
        for (uint s = 0; s < S; s++) m += rv[s] * st[d * S + s];
        ss += m * m;
    }
    const float tot = nemo_tg_sum(ss, red, nth, sgitg, tiisg);
    const float inv = 1.0f / sqrt(tot / (float)E + args.eps);
    for (uint d = tid; d < E; d += nth) {
        float m = 0.0f;
        for (uint s = 0; s < S; s++) m += rv[s] * st[d * S + s];
        o[d] = m * inv * norm[d];
    }
}

/* HC write, in place, one thread per (d, token):
 * streams[d*S+i] = sum_k mix[i*S+k] * streams[d*S+k] + write[i] * upd[d].
 * Mix and write are staged once per threadgroup. */
[[host_name("kernel_nemo_hc_write")]]
kernel void kernel_nemo_hc_write(
        constant nemo_hc_args &args,
        device float *streams,
        device const float *mix,
        device const float *write,
        device const float *upd,
        uint2 gid [[thread_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort2 nth [[threads_per_threadgroup]]) {
    const uint E = args.n_embd, S = args.n_stream;
    if (S > NEMO_HC_MAX_STREAMS) return;
    threadgroup float t_mix[NEMO_HC_MAX_STREAMS * NEMO_HC_MAX_STREAMS];
    threadgroup float t_write[NEMO_HC_MAX_STREAMS];
    const uint n_tg = (uint)nth.x * (uint)nth.y;
    for (uint i = tid; i < S * S; i += n_tg) t_mix[i] = mix[i];
    for (uint i = tid; i < S; i += n_tg) t_write[i] = write[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint d = gid.x, tok = gid.y;
    if (d >= E || tok >= args.n_tokens) return;
    device float *row = streams + ((uint64_t)tok * E + d) * S;
    const float u = upd[(uint64_t)tok * E + d];
    if (S == 3u) {
        const float p0 = row[0], p1 = row[1], p2 = row[2];
        row[0] = fma(t_mix[0], p0, fma(t_mix[1], p1, fma(t_mix[2], p2, t_write[0] * u)));
        row[1] = fma(t_mix[3], p0, fma(t_mix[4], p1, fma(t_mix[5], p2, t_write[1] * u)));
        row[2] = fma(t_mix[6], p0, fma(t_mix[7], p1, fma(t_mix[8], p2, t_write[2] * u)));
        return;
    }
    float prev[NEMO_HC_MAX_STREAMS];
    for (uint k = 0; k < S; k++) prev[k] = row[k];
    for (uint i = 0; i < S; i++) {
        float m = 0.0f;
        for (uint k = 0; k < S; k++) m += t_mix[i * S + k] * prev[k];
        row[i] = m + t_write[i] * u;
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

/* Same as kernel_nemo_layer_norm, writing f16 rows directly into cache.idx_k
 * when PLANK_NEMO_IDX_F16 is enabled (halves indexer key cache bandwidth). */
[[host_name("kernel_nemo_layer_norm_f16")]]
kernel void kernel_nemo_layer_norm_f16(
        constant nemo_norm_args &args,
        device const float *x,
        device const float *w,
        device const float *b,
        device half *out,
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort nth [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    if (row >= args.rows) return;
    threadgroup float red[32];
    const uint n = args.n;
    device const float *xr = x + (uint64_t)row * n;
    device half *o = out + (uint64_t)row * n;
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
    for (uint i = tid; i < n; i += nth) o[i] = half((xr[i] - mean) * scale * w[i] + b[i]);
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

/* --- gated delta net ----------------------------------------------------- */

/* The Householder gated delta net of `nemochonk::gdn::mix`, after the conv
 * (`kernel_qwen4_conv_stream`, whose state and weight layouts are the CPU's).
 * Each token's conv output row (`channels` f32) holds q at 0 laid
 * [head][dk], k at h*dk laid [step][head][dk] and v at h*dk*(1+r) laid
 * [step][head][dv]. The state is [head][dv][dk]: row (h, j) is column j of
 * the CPU's S, dk long. dk is fixed at NEMO_GDN_DK (`Config` refuses any
 * other) so a simdgroup lane owns one float4 of a row. */

#define NEMO_GDN_DK 128

struct nemo_gdn_prep_args {
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t steps;      /* Householder sub-steps r */
    uint32_t channels;   /* conv row width */
    float    decay_min;  /* clamp g to [decay_min, 0] when negative */
    float    l2_eps;
    uint32_t pad0;
    uint32_t pad1;
};

static inline float nemo_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + exp(-x));
    const float e = exp(x);
    return e / (1.0f + e);
}

/* `qwen4::ops::softplus`: x above 20, else log(1 + e^x). */
static inline float nemo_softplus(float x) {
    return x > 20.0f ? x : log(1.0f + exp(x));
}

/* One simdgroup per (q/k row, token), grid ((1+r)*h, T):
 *  - L2-normalises the dk-long q/k row in place
 *    (x *= 1/sqrt(sum x^2 + l2_eps), `build_gdn_l2_norm`);
 *  - for row < r*h, lane 0 turns beta[tok][row] ([step][head]) into its
 *    sigmoid, in place;
 *  - for row < h, lane 0 turns alpha[tok][row] into the per-token decay
 *    exp(g), g = softplus(alpha + dt_b) * a, clamped to [decay_min, 0] when
 *    decay_min < 0, in place. */
[[host_name("kernel_nemo_gdn_prep")]]
kernel void kernel_nemo_gdn_prep(
        constant nemo_gdn_prep_args &args,
        device float *qkv,          /* [T][channels] */
        device float *beta,         /* [T][r*h] */
        device float *alpha,        /* [T][h] */
        device const float *a,      /* [h] */
        device const float *dt_b,   /* [h] */
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint row = tgpig.x, tok = tgpig.y;
    const uint H = args.n_head;
    if (row >= (1 + args.steps) * H || tok >= args.n_tokens) return;
    device float4 *x = (device float4 *)(qkv + (uint64_t)tok * args.channels
                                         + (uint64_t)row * NEMO_GDN_DK) + tiisg;
    const float4 v = *x;
    const float ss = simd_sum(dot(v, v));
    *x = v * (1.0f / sqrt(ss + args.l2_eps));
    if (tiisg != 0) return;
    if (row < args.steps * H) {
        device float *b = beta + (uint64_t)tok * args.steps * H + row;
        *b = nemo_sigmoid(*b);
    }
    if (row < H) {
        device float *al = alpha + (uint64_t)tok * H + row;
        float g = nemo_softplus(*al + dt_b[row]) * a[row];
        if (args.decay_min < 0.0f) g = clamp(g, args.decay_min, 0.0f);
        *al = exp(g);
    }
}

struct nemo_gdn_scan_args {
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t dv;         /* a multiple of 4 */
    uint32_t steps;
    uint32_t channels;
    float    scale;      /* 1/sqrt(dk): the padded value width, FINDINGS.md */
    uint32_t n_snaps;    /* 0 on normal forward; 1..=3 on speculative verify */
    uint32_t pad1;
};

/* The delta-rule scan. One simdgroup per (4 value columns, head), grid
 * (dv/4, h), 32 threads: lane l holds dk elements [4l, 4l+4) of the four
 * state rows (h, j0..j0+3) in registers for all T tokens, reusing each k/q
 * load across all four rows while pipelining the four dot + simd_sum chains
 * (as kernel_qwen4_gdn_scan_r4). */
[[host_name("kernel_nemo_gdn_scan")]]
kernel void kernel_nemo_gdn_scan(
        constant nemo_gdn_scan_args &args,
        device const float *qkv,     /* [T][channels], after prep */
        device const float *beta,    /* [T][r*h], sigmoid */
        device const float *decay,   /* [T][h], exp(g) */
        device float *state,         /* [h][dv][dk] */
        device float *out,           /* [T][h*dv] */
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint j0 = tgpig.x * 4u, h = tgpig.y;
    const uint H = args.n_head, DV = args.dv, R = args.steps;
    if (j0 >= DV || h >= H) return;
    const uint D = NEMO_GDN_DK;
    const uint k_off = H * D, v_off = H * D * (1u + R);
    device float *srow = state + ((uint64_t)h * DV + j0) * D + tiisg * 4u;
    float4 s[4];
#pragma unroll
    for (uint c = 0; c < 4u; c++) s[c] = *(device const float4 *)(srow + c * D);

    if (R == 3u) {
        const uint k0_off = k_off + h * D;
        const uint k1_off = k_off + (H + h) * D;
        const uint k2_off = k_off + (2u * H + h) * D;
        const uint v0_off = v_off + h * DV + j0;
        const uint v1_off = v_off + (H + h) * DV + j0;
        const uint v2_off = v_off + (2u * H + h) * DV + j0;
        for (uint tok = 0; tok < args.n_tokens; tok++) {
            device const float *base = qkv + (uint64_t)tok * args.channels;
            const uint64_t bbase = (uint64_t)tok * 3u * H + h;
            const float g = decay[(uint64_t)tok * H + h];
            const float4 k0 = *((device const float4 *)(base + k0_off) + tiisg);
            const float4 v0 = *(device const float4 *)(base + v0_off);
            const float b0 = beta[bbase];
            float u[4];
#pragma unroll
            for (uint c = 0; c < 4u; c++) { s[c] *= g; u[c] = dot(s[c], k0); }
#pragma unroll
            for (uint c = 0; c < 4u; c++) u[c] = simd_sum(u[c]);
            const float4 k1 = *((device const float4 *)(base + k1_off) + tiisg);
            const float4 v1 = *(device const float4 *)(base + v1_off);
            const float b1 = beta[bbase + H];
#pragma unroll
            for (uint c = 0; c < 4u; c++) { s[c] += k0 * ((v0[c] - u[c]) * b0); u[c] = dot(s[c], k1); }
#pragma unroll
            for (uint c = 0; c < 4u; c++) u[c] = simd_sum(u[c]);
            const float4 k2 = *((device const float4 *)(base + k2_off) + tiisg);
            const float4 v2 = *(device const float4 *)(base + v2_off);
            const float b2 = beta[bbase + 2u * H];
#pragma unroll
            for (uint c = 0; c < 4u; c++) { s[c] += k1 * ((v1[c] - u[c]) * b1); u[c] = dot(s[c], k2); }
#pragma unroll
            for (uint c = 0; c < 4u; c++) u[c] = simd_sum(u[c]);
            const float4 q = *((device const float4 *)(base + h * D) + tiisg);
            float o[4];
#pragma unroll
            for (uint c = 0; c < 4u; c++) { s[c] += k2 * ((v2[c] - u[c]) * b2); o[c] = dot(s[c], q); }
#pragma unroll
            for (uint c = 0; c < 4u; c++) o[c] = simd_sum(o[c]);
            if (tiisg == 0) {
                *(device float4 *)(out + (uint64_t)tok * H * DV + h * DV + j0) =
                    args.scale * float4(o[0], o[1], o[2], o[3]);
            }
        }
    } else {
        for (uint tok = 0; tok < args.n_tokens; tok++) {
            device const float *base = qkv + (uint64_t)tok * args.channels;
            const float g = decay[(uint64_t)tok * H + h];
#pragma unroll
            for (uint c = 0; c < 4u; c++) s[c] *= g;
            for (uint st = 0; st < R; st++) {
                const uint sh = st * H + h;
                const float4 k = *((device const float4 *)(base + k_off + sh * D) + tiisg);
                const float4 v = *(device const float4 *)(base + v_off + sh * DV + j0);
                const float b = beta[(uint64_t)tok * R * H + sh];
                float u[4];
#pragma unroll
                for (uint c = 0; c < 4u; c++) u[c] = dot(s[c], k);
#pragma unroll
                for (uint c = 0; c < 4u; c++) u[c] = simd_sum(u[c]);
#pragma unroll
                for (uint c = 0; c < 4u; c++) s[c] += k * ((v[c] - u[c]) * b);
            }
            const float4 q = *((device const float4 *)(base + h * D) + tiisg);
            float o[4];
#pragma unroll
            for (uint c = 0; c < 4u; c++) o[c] = dot(s[c], q);
#pragma unroll
            for (uint c = 0; c < 4u; c++) o[c] = simd_sum(o[c]);
            if (tiisg == 0) {
                *(device float4 *)(out + (uint64_t)tok * H * DV + h * DV + j0) =
                    args.scale * float4(o[0], o[1], o[2], o[3]);
            }
        }
    }
#pragma unroll
    for (uint c = 0; c < 4u; c++) *(device float4 *)(srow + c * D) = s[c];
}

struct nemo_gdn_out_args {
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t dv;
    float    eps;        /* rms_eps */
};

/* The GDN output, in place, one simdgroup per (head, token):
 * o *= silu(gate), then RMS over the head's dv lanes
 * (o / sqrt(mean(o^2) + eps)) times norm[h*dv + j]. Silu, not Qwen4's
 * sigmoid gate, and the gate comes before the norm, as on the CPU. Each
 * lane reads its own lanes before the simd_sum, so in place is safe. */
[[host_name("kernel_nemo_gdn_out")]]
kernel void kernel_nemo_gdn_out(
        constant nemo_gdn_out_args &args,
        device float *o,             /* [T][h*dv], in place */
        device const float *gate,    /* [T][h*dv] */
        device const float *norm,    /* [h*dv] */
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x, tok = tgpig.y;
    if (h >= args.n_head || tok >= args.n_tokens) return;
    const uint DV = args.dv;
    const uint64_t base = ((uint64_t)tok * args.n_head + h) * DV;
    float ss = 0.0f;
    for (uint i = tiisg; i < DV; i += 32) {
        const float gt = gate[base + i];
        const float v = o[base + i] * (gt * nemo_sigmoid(gt));
        o[base + i] = v;
        ss += v * v;
    }
    const float inv = 1.0f / sqrt(simd_sum(ss) / (float)DV + args.eps);
    for (uint i = tiisg; i < DV; i += 32) o[base + i] = o[base + i] * inv * norm[h * DV + i];
}

/* --- attention ---------------------------------------------------------- */

struct nemo_kv_store_args {
    uint32_t n_tokens;
    uint32_t dim;          /* row width: head_dim (one KV head) */
    uint32_t pos0;         /* first cache row written */
    uint32_t pad0;
};

/* Appends t rows of K and V to the f16 caches: k_cache[pos0 + tok][d] =
 * (half)k[tok][d], the same for v. One thread per element; the conversion
 * rounds to nearest even, as `quant::f16::from_f32`. */
[[host_name("kernel_nemo_kv_store")]]
kernel void kernel_nemo_kv_store(
        constant nemo_kv_store_args &args,
        device const float *k,        /* [T][dim] */
        device const float *v,        /* [T][dim] */
        device half        *k_cache,  /* [cap][dim] */
        device half        *v_cache,  /* [cap][dim] */
        uint i [[thread_position_in_grid]]) {
    const uint n = args.n_tokens * args.dim;
    if (i >= n) return;
    const uint64_t at = (uint64_t)args.pos0 * args.dim + i;
    k_cache[at] = (half)k[i];
    v_cache[at] = (half)v[i];
}

/* ---- Lightning indexer ------------------------------------------------
 * The scores reuse `kernel_glm_indexer_scores_tiled_f32` (dsv4_misc.metal)
 * with scale 1, f32 keys and row groups of 1: score = sum_h max(q_h.k, 0) *
 * w[h], -inf past the token's own position. The weights arrive scaled by
 * kernel_nemo_idx_wscale, the same single f32 multiply as the CPU. */

struct nemo_idx_wscale_args {
    uint32_t n;
    float    scale;
    uint32_t pad0;
    uint32_t pad1;
};

/* In place: w[i] = w[i] * scale (`build_indexer_mask`'s ggml_scale). */
[[host_name("kernel_nemo_idx_wscale")]]
kernel void kernel_nemo_idx_wscale(
        constant nemo_idx_wscale_args &args,
        device float *w,
        uint i [[thread_position_in_grid]]) {
    if (i >= args.n) return;
    w[i] = w[i] * args.scale;
}

struct nemo_idx_topk_args {
    uint32_t n_rows;       /* score columns per token row (pos0 + n_tokens at most) */
    uint32_t n_tokens;
    uint32_t pos0;         /* position of token 0 */
    uint32_t k;            /* positions kept once more are visible */
    uint32_t sel_stride;   /* i32 entries per selection row */
    uint32_t score_stride; /* floats between token rows of the scores */
    uint32_t pad0;
    uint32_t pad1;
};

/* An order-preserving u32 key: a larger score gives a larger key. The bits
 * are tested, never isnan (fast math may fold it): a NaN becomes -inf, as
 * `indexer::select` ranks it, and -0 becomes +0, which partial_cmp ties. */
static inline uint nemo_idx_key(float f) {
    uint b = as_type<uint>(f);
    if ((b & 0x7fffffffu) > 0x7f800000u) b = 0xff800000u;
    if (b == 0x80000000u) b = 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

/* Exclusive prefix sum of v over the threadgroup (at most 32 simdgroups);
 * the total in `total`. sums holds 65 uints; every thread must call it. */
static inline uint nemo_idx_scan(uint v, threadgroup uint *sums, ushort nsg,
                                 ushort sg, ushort lane, thread uint &total) {
    const uint pre = simd_prefix_exclusive_sum(v);
    const uint tot = simd_sum(v);
    if (lane == 0) sums[sg] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const uint s = lane < nsg ? sums[lane] : 0u;
        const uint sp = simd_prefix_exclusive_sum(s);
        const uint st = simd_sum(s);
        sums[32 + lane] = sp;
        if (lane == 0) sums[64] = st;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = sums[64];
    const uint r = sums[32 + sg] + pre;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

/* Exact top-k of one token's scores, one threadgroup per token: the token
 * at pos0 + tok sees n = min(pos0 + tok + 1, n_rows) positions. With n <= k
 * it keeps all of them (0..n). Otherwise a radix select over nemo_idx_key,
 * four 8-bit digits from the top, finds the k-th largest key T and how many
 * keys equal to T are needed; a compaction in index order then writes every
 * key > T and the first of the keys == T, so the row comes out ascending and
 * a tie goes to the lower position (`indexer::select`). sel_n[tok] is the
 * count written: min(n, k), never past sel_stride, and every position is
 * below n, so at most the token's own. */
[[host_name("kernel_nemo_idx_topk")]]
kernel void kernel_nemo_idx_topk(
        constant nemo_idx_topk_args &args,
        device const float *scores,   /* [n_tokens][score_stride] */
        device int         *sel,      /* [n_tokens][sel_stride] */
        device uint        *sel_n,    /* [n_tokens] */
        uint   tok  [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort nth  [[threads_per_threadgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (tok >= args.n_tokens) return;
    threadgroup atomic_uint hist[256];
    threadgroup uint sums[65];
    threadgroup uint state[2];
    const ushort nsg = (nth + 31) / 32;
    const uint n = min(args.pos0 + tok + 1u, args.n_rows);
    const uint k = min(args.k, args.sel_stride);
    device const float *row = scores + (uint64_t)tok * args.score_stride;
    device int *out = sel + (uint64_t)tok * args.sel_stride;
    if (n <= k) {
        for (uint i = tid; i < n; i += nth) out[i] = (int)i;
        if (tid == 0) sel_n[tok] = n;
        return;
    }
    uint prefix = 0u;
    uint mask = 0u;
    uint rem = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint b = tid; b < 256u; b += nth) {
            atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n; i += nth) {
            const uint key = nemo_idx_key(row[i]);
            if ((key & mask) == prefix) {
                atomic_fetch_add_explicit(&hist[(key >> shift) & 255u], 1u,
                                          memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            /* The digit b holding the rem-th largest of the keys still in
             * play: fewer than rem keys above it, at least rem from it up. */
            uint above = 0u;
            uint b = 255u;
            for (;;) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (above + c >= rem || b == 0u) break;
                above += c;
                b--;
            }
            state[0] = prefix | (b << shift);
            state[1] = rem - above;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = state[0];
        rem = state[1];
        mask |= 255u << shift;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thr = prefix;
    const uint need_eq = rem;
    uint base = 0u;
    uint eq_base = 0u;
    for (uint start = 0u; start < n && base < k; start += nth) {
        const uint i = start + tid;
        const uint key = i < n ? nemo_idx_key(row[i]) : 0u;
        const uint gt = (i < n && key > thr) ? 1u : 0u;
        const uint eq = (i < n && key == thr) ? 1u : 0u;
        uint eq_tot;
        const uint eq_pre = nemo_idx_scan(eq, sums, nsg, sg, lane, eq_tot);
        const uint take = (gt != 0u || (eq != 0u && eq_base + eq_pre < need_eq)) ? 1u : 0u;
        uint take_tot;
        const uint at = nemo_idx_scan(take, sums, nsg, sg, lane, take_tot);
        if (take != 0u) out[base + at] = (int)i;
        base += take_tot;
        eq_base += eq_tot;
    }
    if (tid == 0) sel_n[tok] = base;
}

/* --- FFN: router, relu^2 experts, dense relu^2 ---------------------------- *
 * `nemochonk::ffn`: the router picks the top k experts by sigmoid(logit) +
 * bias and weights them by the unbiased probabilities, normalised and scaled;
 * the experts (and the shared expert and dense FFN) use the clamped relu^2,
 * relu_sq_clamped(x, L) = max(L * tanh(x / L), 0)^2. The routed down rows and
 * the weighted sum reuse kernel_qwen4_moe_down_mxfp4_pf and
 * kernel_qwen4_moe_reduce. */

#define NEMO_ROUTER_MAX_EXPERT 1024
#define NEMO_ROUTER_MAX_K 32

struct nemo_router_args {
    uint32_t n_tokens;
    uint32_t n_expert;   /* at most NEMO_ROUTER_MAX_EXPERT */
    uint32_t k;          /* at most min(n_expert, NEMO_ROUTER_MAX_K) */
    uint32_t pad0;
    float    scale;      /* expert_weights_scale */
    float    floor;      /* the floor on the summed weights */
    uint32_t pad1;
    uint32_t pad2;
};

/* `sigmoid_stable` with correctly rounded exp and division, so fast math
 * does not move a probability past a near tie. */
static inline float nemo_sigmoid_precise(float x) {
    if (x >= 0.0f) return precise::divide(1.0f, 1.0f + precise::exp(-x));
    const float e = precise::exp(x);
    return precise::divide(e, 1.0f + e);
}

/* The u32 key whose unsigned order is f32::total_cmp's (the order the CPU
 * sorts by): -0 below +0, NaNs by their bits. */
static inline uint nemo_total_key(float f) {
    const uint b = as_type<uint>(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

/* `ffn::route` for one token per threadgroup. Expert i's rank is the number
 * of experts whose key is larger, or equal with a lower index (the CPU's
 * stable descending sort), so ranks are distinct and a tie goes to the lower
 * index. The k lowest ranks are the picks, in rank order; thread 0 sums
 * their probabilities in that order, floors the sum, and writes
 * prob / sum * scale. */
[[host_name("kernel_nemo_router")]]
kernel void kernel_nemo_router(
        constant nemo_router_args &args,
        device const float *logits,   /* [n_tokens][n_expert] */
        device const float *bias,     /* [n_expert] */
        device int         *selected, /* [n_tokens][k] */
        device float       *weights,  /* [n_tokens][k] */
        uint   tok [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort nth [[threads_per_threadgroup]]) {
    if (tok >= args.n_tokens) return;
    threadgroup float prob[NEMO_ROUTER_MAX_EXPERT];
    threadgroup uint key[NEMO_ROUTER_MAX_EXPERT];
    threadgroup int pick[NEMO_ROUTER_MAX_K];
    const uint n = args.n_expert, k = args.k;
    device const float *row = logits + (uint64_t)tok * n;
    for (uint i = tid; i < n; i += nth) {
        const float p = nemo_sigmoid_precise(row[i]);
        prob[i] = p;
        key[i] = nemo_total_key(p + bias[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n; i += nth) {
        const uint ki = key[i];
        uint rank = 0u;
        for (uint j = 0; j < n; j++) {
            const uint kj = key[j];
            rank += (kj > ki || (kj == ki && j < i)) ? 1u : 0u;
        }
        if (rank < k) pick[rank] = (int)i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    float sum = 0.0f;
    for (uint r = 0; r < k; r++) sum += prob[pick[r]];
    sum = max(sum, args.floor);
    for (uint r = 0; r < k; r++) {
        const int e = pick[r];
        selected[(uint64_t)tok * k + r] = e;
        weights[(uint64_t)tok * k + r] = precise::divide(prob[e], sum) * args.scale;
    }
}

/* relu_sq_clamped(x, limit). Non-positive and NaN inputs short-circuit to 0,
 * matching Rust's `(limit * (x / limit).tanh()).max(0.0).powi(2)`. */
static inline float nemo_relu2(float x, float limit) {
    if (!(x > 0.0f)) return 0.0f;
    const float y = limit * precise::tanh(precise::divide(x, limit));
    return y * y;
}

struct nemo_moe_up_args {
    uint32_t n_tokens;
    uint32_t n_slots;        /* experts per token */
    uint32_t in_dim;         /* the latent width, a multiple of 32 */
    uint32_t out_rows;       /* rows per expert */
    uint32_t weight_type;    /* a qwen4_row_dot type: 39 for MXFP4 */
    uint32_t row_bytes;
    uint64_t expert_bytes;
    float    limit;          /* relu_clamp */
    uint32_t n_total_expert; /* experts in the table (grouped path) */
    uint32_t list_cap;       /* entries per expert list (grouped path) */
    uint32_t pad2;
};

#define NEMO_MOE_UP_NR 2

/* mid[t][s][r] = relu_sq_clamped(up_row . x[t]) for the expert in slot s of
 * token t; NEMO_MOE_UP_NR rows per simdgroup, one (slot, token) per grid
 * y/z. MXFP4 uses the 4-block prefetched inner loop (bit-exact with
 * qwen4_row_dot); other types fall back to qwen4_row_dot. */
[[host_name("kernel_nemo_moe_up_relu2")]]
kernel void kernel_nemo_moe_up_relu2(
        constant nemo_moe_up_args &args,
        device const char    *up_base,
        device const int32_t *selected,  /* [T][n_slots] */
        device const float   *x,         /* [T][in_dim] */
        device float         *mid,       /* [T][n_slots][out_rows] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint tok = tgpig.z;
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * NEMO_MOE_UP_NR;
    if (row0 >= args.out_rows || slot >= args.n_slots || tok >= args.n_tokens) return;
    const uint64_t ebase =
        (uint64_t)(uint)selected[(uint64_t)tok * args.n_slots + slot] * args.expert_bytes;
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    device float *m = mid + ((uint64_t)tok * args.n_slots + slot) * args.out_rows;
    if (args.weight_type != 39u) {
        for (uint r = row0; r < row0 + NEMO_MOE_UP_NR && r < args.out_rows; r++) {
            const float v = qwen4_row_dot(up_base + ebase + (uint64_t)r * args.row_bytes, xt,
                                          args.weight_type, args.in_dim, tiisg);
            if (tiisg == 0) m[r] = nemo_relu2(v, args.limit);
        }
        return;
    }
    const uint ix = tiisg / 8u, it = tiisg % 8u;
    const uint nb = args.in_dim / 32u;
    for (uint r = row0; r < row0 + NEMO_MOE_UP_NR && r < args.out_rows; r++) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
        device const uchar *row = (device const uchar *)(up_base + ebase + (uint64_t)r * args.row_bytes);
        float acc = 0.0f;
        uint ib = ix;
        for (; ib + 12u < nb; ib += 16u) {
            device const uchar *b0 = row + (uint64_t)ib * 17u;
            device const uchar *b1 = b0 + 4u * 17u, *b2 = b0 + 8u * 17u, *b3 = b0 + 12u * 17u;
            device const float *y0 = xt + ib * 32u + it * 2u;
            device const float *y1 = y0 + 128u, *y2 = y0 + 256u, *y3 = y0 + 384u;
            const uchar e0 = b0[0], e1 = b1[0], e2 = b2[0], e3 = b3[0];
            const uint p0 = b0[1 + it * 2u], q0 = b0[2 + it * 2u];
            const uint p1 = b1[1 + it * 2u], q1 = b1[2 + it * 2u];
            const uint p2 = b2[1 + it * 2u], q2 = b2[2 + it * 2u];
            const uint p3 = b3[1 + it * 2u], q3 = b3[2 + it * 2u];
            const float y0a = y0[0], y0b = y0[1], y0c = y0[16], y0d = y0[17];
            const float y1a = y1[0], y1b = y1[1], y1c = y1[16], y1d = y1[17];
            const float y2a = y2[0], y2b = y2[1], y2c = y2[16], y2d = y2[17];
            const float y3a = y3[0], y3b = y3[1], y3c = y3[16], y3d = y3[17];
            QWEN4_MXFP4_PF_ACC(e0, p0, q0, y0a, y0b, y0c, y0d);
            QWEN4_MXFP4_PF_ACC(e1, p1, q1, y1a, y1b, y1c, y1d);
            QWEN4_MXFP4_PF_ACC(e2, p2, q2, y2a, y2b, y2c, y2d);
            QWEN4_MXFP4_PF_ACC(e3, p3, q3, y3a, y3b, y3c, y3d);
        }
        for (; ib < nb; ib += 4u) {
            device const uchar *b0 = row + (uint64_t)ib * 17u;
            device const float *y0 = xt + ib * 32u + it * 2u;
            const uchar e0 = b0[0];
            const uint p0 = b0[1 + it * 2u], q0 = b0[2 + it * 2u];
            const float y0a = y0[0], y0b = y0[1], y0c = y0[16], y0d = y0[17];
            QWEN4_MXFP4_PF_ACC(e0, p0, q0, y0a, y0b, y0c, y0d);
        }
        const float v = simd_sum(acc);
        if (tiisg == 0) m[r] = nemo_relu2(v, args.limit);
    }
}

/* One pass of the small-batch grouped MXFP4 up kernel over NJ pairs of one
 * expert: mirrors qwen4_moe_down_mxfp4_pass, reading x[tok] and writing
 * relu_sq_clamped(up . x[tok]) to mid[pair]. Bit-exact with
 * kernel_nemo_moe_up_relu2. */
template <uint NJ>
static inline void nemo_moe_up_mxfp4_pass(
        constant nemo_moe_up_args &args,
        device const char *up_base, device const float *x, device float *mid,
        device const int32_t *list, uint64_t ebase, uint row0, uint nb, uint ix, uint it, ushort tiisg) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    uint pairs[NJ];
    device const float *xs[NJ];
#pragma unroll
    for (uint j = 0; j < NJ; j++) {
        pairs[j] = (uint)list[j];
        xs[j] = x + (uint64_t)(pairs[j] / args.n_slots) * args.in_dim;
    }
    const bool two = row0 + 1u < args.out_rows;
    device const uchar *rowa = (device const uchar *)(up_base + ebase + (uint64_t)row0 * args.row_bytes);
    device const uchar *rowb = rowa + (two ? args.row_bytes : 0u);
    float acca[NJ], accb[NJ];
#pragma unroll
    for (uint j = 0; j < NJ; j++) { acca[j] = 0.0f; accb[j] = 0.0f; }
    uint ib = ix;
    for (; ib + 12u < nb; ib += 16u) {
        device const uchar *a0 = rowa + (uint64_t)ib * 17u;
        device const uchar *a1 = a0 + 4u * 17u, *a2 = a0 + 8u * 17u, *a3 = a0 + 12u * 17u;
        device const uchar *c0 = rowb + (uint64_t)ib * 17u;
        device const uchar *c1 = c0 + 4u * 17u, *c2 = c0 + 8u * 17u, *c3 = c0 + 12u * 17u;
        const uchar ea0 = a0[0], ea1 = a1[0], ea2 = a2[0], ea3 = a3[0];
        const uint pa0 = a0[1 + it * 2u], qa0 = a0[2 + it * 2u];
        const uint pa1 = a1[1 + it * 2u], qa1 = a1[2 + it * 2u];
        const uint pa2 = a2[1 + it * 2u], qa2 = a2[2 + it * 2u];
        const uint pa3 = a3[1 + it * 2u], qa3 = a3[2 + it * 2u];
        const uchar eb0 = c0[0], eb1 = c1[0], eb2 = c2[0], eb3 = c3[0];
        const uint pb0 = c0[1 + it * 2u], qb0 = c0[2 + it * 2u];
        const uint pb1 = c1[1 + it * 2u], qb1 = c1[2 + it * 2u];
        const uint pb2 = c2[1 + it * 2u], qb2 = c2[2 + it * 2u];
        const uint pb3 = c3[1 + it * 2u], qb3 = c3[2 + it * 2u];
#pragma unroll
        for (uint j = 0; j < NJ; j++) {
            device const float *y0 = xs[j] + ib * 32u + it * 2u;
            device const float *y1 = y0 + 128u, *y2 = y0 + 256u, *y3 = y0 + 384u;
            const float y0a = y0[0], y0b = y0[1], y0c = y0[16], y0d = y0[17];
            const float y1a = y1[0], y1b = y1[1], y1c = y1[16], y1d = y1[17];
            const float y2a = y2[0], y2b = y2[1], y2c = y2[16], y2d = y2[17];
            const float y3a = y3[0], y3b = y3[1], y3c = y3[16], y3d = y3[17];
            QWEN4_MXFP4_PF_ACC_TO(acca[j], ea0, pa0, qa0, y0a, y0b, y0c, y0d);
            QWEN4_MXFP4_PF_ACC_TO(acca[j], ea1, pa1, qa1, y1a, y1b, y1c, y1d);
            QWEN4_MXFP4_PF_ACC_TO(acca[j], ea2, pa2, qa2, y2a, y2b, y2c, y2d);
            QWEN4_MXFP4_PF_ACC_TO(acca[j], ea3, pa3, qa3, y3a, y3b, y3c, y3d);
            QWEN4_MXFP4_PF_ACC_TO(accb[j], eb0, pb0, qb0, y0a, y0b, y0c, y0d);
            QWEN4_MXFP4_PF_ACC_TO(accb[j], eb1, pb1, qb1, y1a, y1b, y1c, y1d);
            QWEN4_MXFP4_PF_ACC_TO(accb[j], eb2, pb2, qb2, y2a, y2b, y2c, y2d);
            QWEN4_MXFP4_PF_ACC_TO(accb[j], eb3, pb3, qb3, y3a, y3b, y3c, y3d);
        }
    }
    for (; ib < nb; ib += 4u) {
        device const uchar *a0 = rowa + (uint64_t)ib * 17u;
        device const uchar *c0 = rowb + (uint64_t)ib * 17u;
        const uchar ea0 = a0[0], eb0 = c0[0];
        const uint pa0 = a0[1 + it * 2u], qa0 = a0[2 + it * 2u];
        const uint pb0 = c0[1 + it * 2u], qb0 = c0[2 + it * 2u];
#pragma unroll
        for (uint j = 0; j < NJ; j++) {
            device const float *y0 = xs[j] + ib * 32u + it * 2u;
            const float y0a = y0[0], y0b = y0[1], y0c = y0[16], y0d = y0[17];
            QWEN4_MXFP4_PF_ACC_TO(acca[j], ea0, pa0, qa0, y0a, y0b, y0c, y0d);
            QWEN4_MXFP4_PF_ACC_TO(accb[j], eb0, pb0, qb0, y0a, y0b, y0c, y0d);
        }
    }
#pragma unroll
    for (uint j = 0; j < NJ; j++) {
        const float va = simd_sum(acca[j]);
        const float vb = simd_sum(accb[j]);
        if (tiisg == 0) {
            mid[(uint64_t)pairs[j] * args.out_rows + row0] = nemo_relu2(va, args.limit);
            if (two) mid[(uint64_t)pairs[j] * args.out_rows + row0 + 1u] = nemo_relu2(vb, args.limit);
        }
    }
}

/* Small-batch grouped MXFP4 up kernel, matching kernel_qwen4_moe_down_mxfp4_grouped. */
[[host_name("kernel_nemo_moe_up_mxfp4_grouped")]]
kernel void kernel_nemo_moe_up_mxfp4_grouped(
        constant nemo_moe_up_args &args,
        device const char    *up_base,
        device const int32_t *selected,
        device const float   *x,
        device float         *mid,
        device const int32_t *lists,
        device const int32_t *counts,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint slot = tgpig.y, tok = tgpig.z;
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * 2u;
    if (row0 >= args.out_rows || slot >= args.n_slots || tok >= args.n_tokens) return;
    const uint pair = tok * args.n_slots + slot;
    const int32_t expert = selected[pair];
    if (expert < 0 || (uint)expert >= args.n_total_expert) {
        if (tiisg == 0) {
            for (uint r = row0; r < row0 + 2u && r < args.out_rows; r++) {
                mid[(uint64_t)pair * args.out_rows + r] = 0.0f;
            }
        }
        return;
    }
    device const int32_t *list = lists + (uint64_t)(uint)expert * args.list_cap;
    const uint count = min((uint)counts[expert], args.list_cap);
    if (count == 0u || (uint)list[0] != pair) return;
    const uint64_t ebase = (uint64_t)(uint)expert * args.expert_bytes;
    const uint ix = tiisg / 8u, it = tiisg % 8u;
    const uint nb = args.in_dim / 32u;
    for (uint j0 = 0u; j0 < count; j0 += 4u) {
        const uint nj = min(4u, count - j0);
        switch (nj) {
        case 1u: nemo_moe_up_mxfp4_pass<1>(args, up_base, x, mid, list + j0, ebase, row0, nb, ix, it, tiisg); break;
        case 2u: nemo_moe_up_mxfp4_pass<2>(args, up_base, x, mid, list + j0, ebase, row0, nb, ix, it, tiisg); break;
        case 3u: nemo_moe_up_mxfp4_pass<3>(args, up_base, x, mid, list + j0, ebase, row0, nb, ix, it, tiisg); break;
        default: nemo_moe_up_mxfp4_pass<4>(args, up_base, x, mid, list + j0, ebase, row0, nb, ix, it, tiisg); break;
        }
    }
}

/* Per-expert (token, slot) lists from the router selection, up to
 * NEMO_ROUTER_MAX_EXPERT experts. Mirrors kernel_qwen4_moe_build_lists. */
[[host_name("kernel_nemo_moe_build_lists")]]
kernel void kernel_nemo_moe_build_lists(
        constant ds4_metal_args_qwen4_moe_mm &args,
        device const int32_t *selected,   /* [T][n_slots] */
        device int32_t       *lists,      /* [n_expert][list_cap]: t*n_slots + slot */
        device int32_t       *counts,     /* [n_expert] */
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    threadgroup atomic_int cnt[NEMO_ROUTER_MAX_EXPERT];
    const uint nth = ntg.x;
    for (uint e = tid; e < args.n_expert; e += nth) atomic_store_explicit(&cnt[e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_pairs = args.n_tokens * args.n_slots;
    for (uint p = tid; p < n_pairs; p += nth) {
        const uint e = (uint)selected[p];
        if (e >= args.n_expert) continue;
        const int slot = atomic_fetch_add_explicit(&cnt[e], 1, memory_order_relaxed);
        if ((uint)slot < args.list_cap) lists[(uint64_t)e * args.list_cap + (uint)slot] = (int32_t)p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < args.n_expert; e += nth) {
        int c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
        counts[e] = c < (int)args.list_cap ? c : (int)args.list_cap;
    }
}

struct nemo_moe_mm_up_args {
    uint32_t n_tokens;
    uint32_t n_slots;
    uint32_t n_out;
    uint32_t in_dim;
    uint32_t out_rows;
    uint32_t weight_type;
    uint32_t row_bytes;
    uint32_t list_cap;
    uint64_t expert_bytes;
    uint32_t n_expert;
    uint32_t tiles_per_launch;
    uint32_t tail_base;
    uint32_t expert_major;
    float    limit;
    uint32_t pad0;
};

static inline uint2 nemo_moe_mm_block(constant nemo_moe_mm_up_args &args, uint3 tgpig) {
    if (!args.expert_major) return uint2(tgpig.x, tgpig.z);
    const uint n_rb = (args.out_rows + 31u) / 32u;
    return uint2(tgpig.x % n_rb, tgpig.x / n_rb);
}

/* Expert-grouped tiled simdgroup up projection with fused relu_sq_clamped.
 * Requires in_dim to be a multiple of QWEN4_MM_KS (64). */
template <uint NT>
kernel void kernel_nemo_moe_mm_up(
        constant nemo_moe_mm_up_args &args,
        device const char    *up_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device const float   *x,          /* [T][in_dim] */
        device float         *mid,        /* [T][n_out][out_rows] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint TT = QWEN4_MM_TOKS * NT;
    const uint2 block = nemo_moe_mm_block(args, tgpig);
    const uint rb = block.x, e = tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    uint work_count = count, work_start = 0;
    if (qwen4_moe_tail_base) {
        const uint remainder = count % qwen4_moe_tail_base;
        const uint tail_tt = remainder <= 8u ? 8u : remainder <= 16u ? 16u : remainder <= 32u ? 32u : 64u;
        if (TT < qwen4_moe_tail_base) {
            if (!remainder || tail_tt != TT) return;
            work_start = count - remainder;
            work_count = remainder;
        } else if (remainder && tail_tt < TT) {
            work_count = count - remainder;
        }
    }
    threadgroup half Au[QWEN4_MM_ROWS * QWEN4_MM_KS];
    threadgroup half Bs[QWEN4_MM_KS * TT];
    threadgroup float Cs[4][64];
    device const char *ubase = up_base + (uint64_t)e * args.expert_bytes;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * QWEN4_MM_ROWS;
    const uint nk = args.in_dim / QWEN4_MM_KS;
    for (uint tile = block.y; tile * TT < work_count; tile += args.tiles_per_launch) {
        const uint t0 = work_start + tile * TT;
        const uint n_tile = min((uint)TT, work_count - tile * TT);
        simdgroup_float8x8 Cu[NT];
        for (uint nt = 0; nt < NT; nt++) Cu[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint my_tok = tid % TT;
        const int my_pair = my_tok < n_tile ? list[t0 + my_tok] : -1;
        const uint my_t = my_pair >= 0 ? (uint)my_pair / args.n_slots : 0;
        for (uint kb = 0; kb < nk; kb++) {
            {
                const uint r = tid / 4, q = tid % 4;
                threadgroup half *du = Au + r * QWEN4_MM_KS + q * 16;
                if (row0 + r < args.out_rows) {
                    device const char *urow = ubase + (uint64_t)(row0 + r) * args.row_bytes;
                    const uint b = kb * 2 + (q >> 1), quarter0 = (q & 1) * 2;
                    const uint type = qwen4_moe_weight_type ? qwen4_moe_weight_type : args.weight_type;
                    qwen4_mm_stage16(urow, b, quarter0, type, du);
                } else {
                    for (uint i = 0; i < 16; i++) du[i] = 0.0h;
                }
            }
            {
                const uint tok = tid % TT, kq = tid / TT;
                constexpr uint K_PER_THREAD = QWEN4_MM_KS * TT / 128;
                device const float *xr = x + (uint64_t)my_t * args.in_dim + kb * QWEN4_MM_KS + kq * K_PER_THREAD;
                for (uint j = 0; j < K_PER_THREAD; j += 4) {
                    const float4 v = my_pair >= 0 ? *(device const float4 *)(xr + j) : float4(0.0f);
                    Bs[(kq * K_PER_THREAD + j + 0) * TT + tok] = (half)v.x;
                    Bs[(kq * K_PER_THREAD + j + 1) * TT + tok] = (half)v.y;
                    Bs[(kq * K_PER_THREAD + j + 2) * TT + tok] = (half)v.z;
                    Bs[(kq * K_PER_THREAD + j + 3) * TT + tok] = (half)v.w;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint sub = 0; sub < QWEN4_MM_KS / 8; sub++) {
                simdgroup_half8x8 au, b;
                simdgroup_load(au, Au + (sgitg * 8) * QWEN4_MM_KS + sub * 8, QWEN4_MM_KS, 0, false);
                for (uint nt = 0; nt < NT; nt++) {
                    simdgroup_load(b, Bs + sub * 8 * TT + nt * 8, TT, 0, false);
                    simdgroup_multiply_accumulate(Cu[nt], au, b, Cu[nt]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint nt = 0; nt < NT; nt++) {
            simdgroup_store(Cu[nt], Cs[sgitg], 8, 0, false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 4 * 64; idx += 128) {
                const uint sg = idx / 64, el = idx % 64, r = el / 8, tok = nt * 8 + el % 8;
                const uint row = row0 + sg * 8 + r;
                if (tok >= n_tile || row >= args.out_rows) continue;
                const int pair = list[t0 + tok];
                const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
                mid[((uint64_t)t * args.n_out + slot) * args.out_rows + row] = nemo_relu2(Cs[sg][el], args.limit);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template [[host_name("kernel_nemo_moe_mm_up_nt1")]]
kernel void kernel_nemo_moe_mm_up<1>(constant nemo_moe_mm_up_args &, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, uint3, ushort, ushort);

template [[host_name("kernel_nemo_moe_mm_up_nt2")]]
kernel void kernel_nemo_moe_mm_up<2>(constant nemo_moe_mm_up_args &, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, uint3, ushort, ushort);

template [[host_name("kernel_nemo_moe_mm_up")]]
kernel void kernel_nemo_moe_mm_up<4>(constant nemo_moe_mm_up_args &, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, uint3, ushort, ushort);

template [[host_name("kernel_nemo_moe_mm_up_nt8")]]
kernel void kernel_nemo_moe_mm_up<8>(constant nemo_moe_mm_up_args &, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, uint3, ushort, ushort);

#ifdef DS4_METAL_HAS_TENSOR
/* Compact 17-byte MXFP4 block prefetch (5 loads instead of 17 byte loads,
 * and 17 bytes of registers instead of qwen4_raw16's 52 bytes). */
struct nemo_mxfp4_raw {
    uchar e;
    packed_uchar4 q0, q1, q2, q3;
};
static inline nemo_mxfp4_raw nemo_load_mxfp4(device const char *row, uint b) {
    device const uchar *blk = (device const uchar *)(row + (uint64_t)b * 17u);
    nemo_mxfp4_raw r;
    r.e = blk[0];
    r.q0 = *(device const packed_uchar4 *)(blk + 1);
    r.q1 = *(device const packed_uchar4 *)(blk + 5);
    r.q2 = *(device const packed_uchar4 *)(blk + 9);
    r.q3 = *(device const packed_uchar4 *)(blk + 13);
    return r;
}
static inline void nemo_dequant_mxfp4(nemo_mxfp4_raw r, bool hi, threadgroup half *dst) {
    const float d = ds4_metal_e8m0_to_f32(r.e);
    const packed_uchar4 qs[4] = { r.q0, r.q1, r.q2, r.q3 };
#pragma unroll
    for (uint g = 0; g < 4u; g++) {
        const uchar4 b = uchar4(qs[g]);
        const uint4 idx = hi ? (uint4(b) >> 4) : (uint4(b) & 0xfu);
        dst[g * 4u + 0u] = (half)(d * ds4_metal_mxfp4_values[idx.x]);
        dst[g * 4u + 1u] = (half)(d * ds4_metal_mxfp4_values[idx.y]);
        dst[g * 4u + 2u] = (half)(d * ds4_metal_mxfp4_values[idx.z]);
        dst[g * 4u + 3u] = (half)(d * ds4_metal_mxfp4_values[idx.w]);
    }
}

/* Expert-grouped up projection on Metal 4 tensor ops (M5+ Neural
 * Accelerators): 64 expert rows x NR1 tokens per threadgroup, K in 32-wide
 * steps. Applies nemo_relu2 on the cooperative tensor in registers and
 * writes half `midh` directly for `kernel_qwen4_moe_mm_down_nax*` (relu²
 * clamped at 16 lies in [0, 256], well inside half). Threadgroup memory:
 * 8 KB for NR1 = 32, 16 KB for NR1 = 64. */
template <int NR1>
kernel void kernel_nemo_moe_mm_up_nax_t(
        constant nemo_moe_mm_up_args &args,
        device const char    *up_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device const half    *x,          /* [T][in_dim] */
        device half          *midh,       /* [T][n_out][out_rows] */
        threadgroup char     *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr int NR0 = 64, NK = 32;
    constexpr int NB = NR1 * 4 / 128;
    uint rb, tile0;
    if (args.expert_major) {
        const uint n_rb = (args.out_rows + NR0 - 1u) / NR0;
        rb = tgpig.x % n_rb;
        tile0 = tgpig.x / n_rb;
    } else {
        rb = tgpig.x;
        tile0 = tgpig.z;
    }
    const uint e = tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    uint work_count = count, work_start = 0;
    if (qwen4_moe_tail_base) {
        const uint remainder = count % qwen4_moe_tail_base;
        const uint tail_tt = remainder <= 32u ? 32u : 64u;
        if ((uint)NR1 < qwen4_moe_tail_base) {
            if (!remainder || tail_tt != (uint)NR1) return;
            work_start = count - remainder;
            work_count = remainder;
        } else if (remainder && tail_tt < (uint)NR1) {
            work_count = count - remainder;
        }
    }
    threadgroup half *Au = (threadgroup half *)shmem;           /* [64][32] = 4 KB */
    threadgroup half *Bs = (threadgroup half *)(shmem + 4096);  /* [NR1][32] = NR1*64 B */
    threadgroup float *Cs = (threadgroup float *)shmem;         /* [NR1][64] = NR1*256 B */
    device const char *ubase = up_base + (uint64_t)e * args.expert_bytes;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * NR0;
    const uint nk = args.in_dim / NK;
    auto tA = tensor(Au, dextents<int32_t, 2>(NK, NR0));
    auto tB = tensor(Bs, dextents<int32_t, 2>(NK, NR1));
    matmul2d<matmul2d_descriptor(NR1, NR0, NK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm;
    const uint ar = tid / 2u, aq = tid % 2u;
    const bool hi = aq != 0u;
    for (uint tile = tile0; tile * NR1 < work_count; tile += args.tiles_per_launch) {
        const uint t0 = work_start + tile * NR1;
        const uint n_tile = min((uint)NR1, work_count - tile * NR1);
        auto cU = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
#pragma unroll
        for (uint16_t i = 0; i < cU.get_capacity(); ++i) { if (cU.is_valid_element(i)) cU[i] = 0.0f; }
        device const half *xr[NB];
        threadgroup half *bdst[NB];
#pragma unroll
        for (int b = 0; b < NB; b++) {
            const uint item = (uint)tid + (uint)b * 128u, tok = item / 4u, kq = item % 4u;
            const int pair = tok < n_tile ? list[t0 + tok] : -1;
            xr[b] = pair >= 0 ? x + (uint64_t)((uint)pair / args.n_slots) * args.in_dim + kq * 8u : (device const half *)0;
            bdst[b] = Bs + tok * NK + kq * 8u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool a_row = row0 + ar < args.out_rows;
        device const char *urow = ubase + (uint64_t)min(row0 + ar, args.out_rows - 1u) * args.row_bytes;
        nemo_mxfp4_raw ru = nemo_load_mxfp4(urow, 0);
        for (uint kb = 0; kb < nk; kb++) {
            {
                threadgroup half *du = Au + ar * NK + aq * 16u;
                if (a_row) nemo_dequant_mxfp4(ru, hi, du);
                else for (uint i = 0; i < 16; i++) du[i] = 0.0h;
                if (kb + 1 < nk) ru = nemo_load_mxfp4(urow, kb + 1);
            }
#pragma unroll
            for (int b = 0; b < NB; b++) {
                qwen4_nax_stage8(bdst[b], xr[b] ? xr[b] + kb * NK : (device const half *)0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                auto mB = tB.slice(0, 0);
                auto mA = tA.slice(0, 0);
                mm.run(mB, mA, cU);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#pragma unroll
        for (uint16_t i = 0; i < cU.get_capacity(); ++i) {
            if (cU.is_valid_element(i)) cU[i] = nemo_relu2(cU[i], args.limit);
        }
        {
            auto tC = tensor(Cs, dextents<int32_t, 2>(NR0, NR1));
            auto mC = tC.slice(0, 0);
            cU.store(mC);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = sgitg; j < n_tile; j += 4u) {
            const int pair = list[t0 + j];
            const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
            device half *outh = midh + ((uint64_t)t * args.n_out + slot) * args.out_rows + row0;
            for (uint i = tiisg; i < NR0 && row0 + i < args.out_rows; i += 32u) {
                outh[i] = (half)Cs[j * NR0 + i];
            }
        }
    }
}

#define NEMO_NAX_UP_SIG constant nemo_moe_mm_up_args &, device const char *, device const int32_t *, device const int32_t *, device const half *, device half *, threadgroup char *, uint3, ushort, ushort, ushort
template [[host_name("kernel_nemo_moe_mm_up_nax")]] kernel void kernel_nemo_moe_mm_up_nax_t<32>(NEMO_NAX_UP_SIG);
template [[host_name("kernel_nemo_moe_mm_up_nax64")]] kernel void kernel_nemo_moe_mm_up_nax_t<64>(NEMO_NAX_UP_SIG);
#undef NEMO_NAX_UP_SIG
#endif

struct nemo_ew_args {
    uint32_t n;
    float    limit;
    uint32_t pad0;
    uint32_t pad1;
};

/* In place: h[i] = relu_sq_clamped(h[i], limit) (the dense and shared FFNs). */
[[host_name("kernel_nemo_relu2")]]
kernel void kernel_nemo_relu2(
        constant nemo_ew_args &args,
        device float *h,
        uint i [[thread_position_in_grid]]) {
    if (i >= args.n) return;
    h[i] = nemo_relu2(h[i], args.limit);
}

/* out[i] = a[i] + b[i] (the shared expert plus the lifted routed sum). */
[[host_name("kernel_nemo_add")]]
kernel void kernel_nemo_add(
        constant nemo_ew_args &args,
        device const float *a,
        device const float *b,
        device float *out,
        uint i [[thread_position_in_grid]]) {
    if (i >= args.n) return;
    out[i] = a[i] + b[i];
}

/* --- graph glue ---------------------------------------------------------- */

struct nemo_pack_args {
    uint32_t n_tokens;
    uint32_t n;            /* floats per source row */
    uint32_t dst_stride;   /* floats per destination row */
    uint32_t dst_off;      /* first destination column */
};

/* Packs t source rows into columns [dst_off, dst_off + n) of t wider rows:
 * dst[tok*dst_stride + dst_off + i] = src[tok*n + i]. The graph uses it to
 * lay the GDN q, k and v projections side by side in each token's qkv row.
 * One thread per element. */
[[host_name("kernel_nemo_pack_cols")]]
kernel void kernel_nemo_pack_cols(
        constant nemo_pack_args &args,
        device const float *src,
        device float       *dst,
        uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x;
    const uint tok = gid.y;
    if (i >= args.n || tok >= args.n_tokens) return;
    dst[(uint64_t)tok * args.dst_stride + args.dst_off + i] = src[(uint64_t)tok * args.n + i];
}

/* --- MTP & speculative verify snapshots ---------------------------------- */

struct nemo_conv_snap_args {
    uint32_t n_tokens;
    uint32_t n_channels;
    uint32_t conv_kernel;
    uint32_t n_snaps;      /* 1..=3: capture state after tok 0..n_snaps-1 */
};

/* Causal depthwise conv + silu (bit-exact with kernel_qwen4_conv_stream) that
 * snapshots the conv history after tokens 0..n_snaps-1 into snap0..snap2 for
 * O(1) speculative rollback. */
[[host_name("kernel_nemo_conv_stream_snap")]]
kernel void kernel_nemo_conv_stream_snap(
        constant nemo_conv_snap_args &args,
        device float       *x,
        device float       *state,
        device const float *weight,
        device float       *snap0,
        device float       *snap1,
        device float       *snap2,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint c = tgpig.x * ntg.x + tid;
    if (c >= args.n_channels) return;
    const uint C = args.n_channels;
    const uint K = args.conv_kernel;
    float win[3];
    for (uint t = 0; t + 1 < K; t++) win[t] = state[t * C + c];
    float taps[4];
    for (uint t = 0; t < K; t++) taps[t] = weight[c * K + t];
    for (uint tok = 0; tok < args.n_tokens; tok++) {
        const float raw = x[(uint64_t)tok * C + c];
        float acc = taps[K - 1] * raw;
        for (uint t = 0; t + 1 < K; t++) acc += taps[t] * win[t];
        for (uint t = 0; t + 2 < K; t++) win[t] = win[t + 1];
        win[K - 2] = raw;
        x[(uint64_t)tok * C + c] = qwen4_silu(acc);
        if (tok == 0u && args.n_snaps >= 1u) {
            for (uint t = 0; t + 1 < K; t++) snap0[t * C + c] = win[t];
        } else if (tok == 1u && args.n_snaps >= 2u) {
            for (uint t = 0; t + 1 < K; t++) snap1[t * C + c] = win[t];
        } else if (tok == 2u && args.n_snaps >= 3u) {
            for (uint t = 0; t + 1 < K; t++) snap2[t * C + c] = win[t];
        }
    }
    for (uint t = 0; t + 1 < K; t++) state[t * C + c] = win[t];
}

/* Delta-rule scan (bit-exact with kernel_nemo_gdn_scan) that snapshots the
 * recurrent state after tokens 0..n_snaps-1 into snap0..snap2 for O(1)
 * speculative rollback. */
[[host_name("kernel_nemo_gdn_scan_snap")]]
kernel void kernel_nemo_gdn_scan_snap(
        constant nemo_gdn_scan_args &args,
        device const float *qkv,
        device const float *beta,
        device const float *decay,
        device float *state,
        device float *out,
        device float *snap0,
        device float *snap1,
        device float *snap2,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint j0 = tgpig.x * 4u, h = tgpig.y;
    const uint H = args.n_head, DV = args.dv, R = args.steps;
    if (j0 >= DV || h >= H) return;
    const uint D = NEMO_GDN_DK;
    const uint k_off = H * D, v_off = H * D * (1u + R);
    const uint64_t soff = ((uint64_t)h * DV + j0) * D + tiisg * 4u;
    device float *srow = state + soff;
    float4 s[4];
#pragma unroll
    for (uint c = 0; c < 4u; c++) s[c] = *(device const float4 *)(srow + c * D);

    for (uint tok = 0; tok < args.n_tokens; tok++) {
        device const float *base = qkv + (uint64_t)tok * args.channels;
        const float g = decay[(uint64_t)tok * H + h];
#pragma unroll
        for (uint c = 0; c < 4u; c++) s[c] *= g;
        for (uint st = 0; st < R; st++) {
            const uint sh = st * H + h;
            const float4 k = *((device const float4 *)(base + k_off + sh * D) + tiisg);
            const float4 v = *(device const float4 *)(base + v_off + sh * DV + j0);
            const float b = beta[(uint64_t)tok * R * H + sh];
            float u[4];
#pragma unroll
            for (uint c = 0; c < 4u; c++) u[c] = dot(s[c], k);
#pragma unroll
            for (uint c = 0; c < 4u; c++) u[c] = simd_sum(u[c]);
#pragma unroll
            for (uint c = 0; c < 4u; c++) s[c] += k * ((v[c] - u[c]) * b);
        }
        const float4 q = *((device const float4 *)(base + h * D) + tiisg);
        float o[4];
#pragma unroll
        for (uint c = 0; c < 4u; c++) o[c] = dot(s[c], q);
#pragma unroll
        for (uint c = 0; c < 4u; c++) o[c] = simd_sum(o[c]);
        if (tiisg == 0) {
            *(device float4 *)(out + (uint64_t)tok * H * DV + h * DV + j0) =
                args.scale * float4(o[0], o[1], o[2], o[3]);
        }
        if (tok == 0u && args.n_snaps >= 1u) {
            device float *p = snap0 + soff;
#pragma unroll
            for (uint c = 0; c < 4u; c++) *(device float4 *)(p + c * D) = s[c];
        } else if (tok == 1u && args.n_snaps >= 2u) {
            device float *p = snap1 + soff;
#pragma unroll
            for (uint c = 0; c < 4u; c++) *(device float4 *)(p + c * D) = s[c];
        } else if (tok == 2u && args.n_snaps >= 3u) {
            device float *p = snap2 + soff;
#pragma unroll
            for (uint c = 0; c < 4u; c++) *(device float4 *)(p + c * D) = s[c];
        }
    }
#pragma unroll
    for (uint c = 0; c < 4u; c++) *(device float4 *)(srow + c * D) = s[c];
}

struct nemo_mtp_prep_args {
    uint32_t n_embd;
    uint32_t n_tokens;
    float    eps;
    uint32_t pad0;
};

/* Prepares the MTP input concatenation `cat[tok] = [rms(e)*enorm | rms(h)*hnorm]`
 * (`nemochonk.cpp:299-301`), one threadgroup per token. */
[[host_name("kernel_nemo_mtp_prep")]]
kernel void kernel_nemo_mtp_prep(
        constant nemo_mtp_prep_args &args,
        device const float *e,      /* [T][E] */
        device const float *h,      /* [T][E] */
        device const float *enorm,  /* [E] */
        device const float *hnorm,  /* [E] */
        device float       *cat,    /* [T][2*E] */
        uint   tok   [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort nth   [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    if (tok >= args.n_tokens) return;
    threadgroup float red[32];
    const uint E = args.n_embd;
    device const float *er = e + (uint64_t)tok * E;
    device const float *hr = h + (uint64_t)tok * E;
    device float *ce = cat + (uint64_t)tok * 2u * E;
    device float *ch = ce + E;
    float se = 0.0f, sh = 0.0f;
    for (uint d = tid; d < E; d += nth) {
        const float ev = er[d];
        const float hv = hr[d];
        se = fma(ev, ev, se);
        sh = fma(hv, hv, sh);
    }
    const float ie = 1.0f / sqrt(nemo_tg_sum(se, red, nth, sgitg, tiisg) / (float)E + args.eps);
    const float ih = 1.0f / sqrt(nemo_tg_sum(sh, red, nth, sgitg, tiisg) / (float)E + args.eps);
    for (uint d = tid; d < E; d += nth) {
        ce[d] = er[d] * ie * enorm[d];
        ch[d] = hr[d] * ih * hnorm[d];
    }
}

/* Fused pair of HC reads from the same `streams` buffer (used by every MoE
 * block to read `attn_read -> cur` and `moe_read -> routed` in one pass). */
[[host_name("kernel_nemo_hc_read_pair")]]
kernel void kernel_nemo_hc_read_pair(
        constant nemo_hc_args &args,
        device const float *streams,
        device const float *read0,
        device const float *norm0,
        device float *out0,
        device const float *read1,
        device const float *norm1,
        device float *out1,
        uint tok [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort nth [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    if (tok >= args.n_tokens) return;
    threadgroup float red[32];
    const uint E = args.n_embd, S = args.n_stream;
    device const float *st = streams + (uint64_t)tok * E * S;
    device float *o0 = out0 + (uint64_t)tok * E;
    device float *o1 = out1 + (uint64_t)tok * E;
    float r0v[NEMO_HC_MAX_STREAMS], r1v[NEMO_HC_MAX_STREAMS];
    for (uint s = 0; s < S; s++) { r0v[s] = read0[s]; r1v[s] = read1[s]; }
    if (E <= (uint)nth * 8u) {
        float m0[8], m1[8];
        float ss0 = 0.0f, ss1 = 0.0f;
        uint k = 0;
        if (S == 3u) {
            for (uint d = tid; d < E; d += nth, k++) {
                const uint idx = d * 3u;
                const float s0 = st[idx], s1 = st[idx + 1u], s2 = st[idx + 2u];
                const float v0 = fma(r0v[2], s2, fma(r0v[1], s1, r0v[0] * s0));
                const float v1 = fma(r1v[2], s2, fma(r1v[1], s1, r1v[0] * s0));
                m0[k] = v0; ss0 = fma(v0, v0, ss0);
                m1[k] = v1; ss1 = fma(v1, v1, ss1);
            }
        } else {
            for (uint d = tid; d < E; d += nth, k++) {
                float v0 = 0.0f, v1 = 0.0f;
                for (uint s = 0; s < S; s++) {
                    const float sv = st[d * S + s];
                    v0 = fma(r0v[s], sv, v0);
                    v1 = fma(r1v[s], sv, v1);
                }
                m0[k] = v0; ss0 = fma(v0, v0, ss0);
                m1[k] = v1; ss1 = fma(v1, v1, ss1);
            }
        }
        const float inv0 = 1.0f / sqrt(nemo_tg_sum(ss0, red, nth, sgitg, tiisg) / (float)E + args.eps);
        const float inv1 = 1.0f / sqrt(nemo_tg_sum(ss1, red, nth, sgitg, tiisg) / (float)E + args.eps);
        k = 0;
        for (uint d = tid; d < E; d += nth, k++) {
            o0[d] = m0[k] * inv0 * norm0[d];
            o1[d] = m1[k] * inv1 * norm1[d];
        }
        return;
    }
    float ss0 = 0.0f, ss1 = 0.0f;
    for (uint d = tid; d < E; d += nth) {
        float v0 = 0.0f, v1 = 0.0f;
        for (uint s = 0; s < S; s++) {
            const float sv = st[d * S + s];
            v0 += r0v[s] * sv;
            v1 += r1v[s] * sv;
        }
        ss0 += v0 * v0;
        ss1 += v1 * v1;
    }
    const float inv0 = 1.0f / sqrt(nemo_tg_sum(ss0, red, nth, sgitg, tiisg) / (float)E + args.eps);
    const float inv1 = 1.0f / sqrt(nemo_tg_sum(ss1, red, nth, sgitg, tiisg) / (float)E + args.eps);
    for (uint d = tid; d < E; d += nth) {
        float v0 = 0.0f, v1 = 0.0f;
        for (uint s = 0; s < S; s++) {
            const float sv = st[d * S + s];
            v0 += r0v[s] * sv;
            v1 += r1v[s] * sv;
        }
        o0[d] = v0 * inv0 * norm0[d];
        o1[d] = v1 * inv1 * norm1[d];
    }
}

/* Fused HC write (in-place update of `streams`) + HC read (`ffn_read -> out`)
 * in one pass: eliminates a full `streams` DRAM/L2 round-trip on every FFN layer. */
[[host_name("kernel_nemo_hc_write_read")]]
kernel void kernel_nemo_hc_write_read(
        constant nemo_hc_args &args,
        device float *streams,
        device const float *mix,
        device const float *write,
        device const float *upd,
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
    if (S > NEMO_HC_MAX_STREAMS) return;
    device float *st = streams + (uint64_t)tok * E * S;
    device const float *u_row = upd + (uint64_t)tok * E;
    device float *o = out + (uint64_t)tok * E;

    threadgroup float t_mix[NEMO_HC_MAX_STREAMS * NEMO_HC_MAX_STREAMS];
    threadgroup float t_write[NEMO_HC_MAX_STREAMS];
    for (uint i = tid; i < S * S; i += nth) t_mix[i] = mix[i];
    for (uint i = tid; i < S; i += nth) t_write[i] = write[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rv[NEMO_HC_MAX_STREAMS];
    for (uint s = 0; s < S; s++) rv[s] = read[s];

    if (E <= (uint)nth * 8u) {
        float mv[8];
        float ss = 0.0f;
        uint k = 0;
        if (S == 3u) {
            const float r0 = rv[0], r1 = rv[1], r2 = rv[2];
            for (uint d = tid; d < E; d += nth, k++) {
                device float *row = st + d * 3u;
                const float u = u_row[d];
                const float p0 = row[0], p1 = row[1], p2 = row[2];
                const float n0 = fma(t_mix[0], p0, fma(t_mix[1], p1, fma(t_mix[2], p2, t_write[0] * u)));
                const float n1 = fma(t_mix[3], p0, fma(t_mix[4], p1, fma(t_mix[5], p2, t_write[1] * u)));
                const float n2 = fma(t_mix[6], p0, fma(t_mix[7], p1, fma(t_mix[8], p2, t_write[2] * u)));
                row[0] = n0; row[1] = n1; row[2] = n2;
                const float m = fma(r2, n2, fma(r1, n1, r0 * n0));
                mv[k] = m;
                ss = fma(m, m, ss);
            }
        } else {
            for (uint d = tid; d < E; d += nth, k++) {
                device float *row = st + d * S;
                const float u = u_row[d];
                float prev[NEMO_HC_MAX_STREAMS];
                for (uint s = 0; s < S; s++) prev[s] = row[s];
                float m = 0.0f;
                for (uint i = 0; i < S; i++) {
                    float acc = 0.0f;
                    for (uint j = 0; j < S; j++) acc += t_mix[i * S + j] * prev[j];
                    const float nv = acc + t_write[i] * u;
                    row[i] = nv;
                    m = fma(rv[i], nv, m);
                }
                mv[k] = m;
                ss = fma(m, m, ss);
            }
        }
        const float inv = 1.0f / sqrt(nemo_tg_sum(ss, red, nth, sgitg, tiisg) / (float)E + args.eps);
        k = 0;
        for (uint d = tid; d < E; d += nth, k++) {
            o[d] = mv[k] * inv * norm[d];
        }
        return;
    }

    float ss = 0.0f;
    for (uint d = tid; d < E; d += nth) {
        device float *row = st + d * S;
        const float u = u_row[d];
        float prev[NEMO_HC_MAX_STREAMS];
        for (uint s = 0; s < S; s++) prev[s] = row[s];
        float m = 0.0f;
        for (uint i = 0; i < S; i++) {
            float acc = 0.0f;
            for (uint j = 0; j < S; j++) acc += t_mix[i * S + j] * prev[j];
            const float nv = acc + t_write[i] * u;
            row[i] = nv;
            m += rv[i] * nv;
        }
        ss += m * m;
    }
    const float inv = 1.0f / sqrt(nemo_tg_sum(ss, red, nth, sgitg, tiisg) / (float)E + args.eps);
    for (uint d = tid; d < E; d += nth) {
        float m = 0.0f;
        for (uint s = 0; s < S; s++) m += rv[s] * st[d * S + s];
        o[d] = m * inv * norm[d];
    }
}

/* Native 16-head MQA decode kernel for NemoChonk (4 simdgroups x 4 heads/sg,
 * head_dim = 256 = 32 * 8, no gate/sigmoid): reads K/V cache once per token
 * instead of twice (eliminating the 8+8 head chunk split) and batches all
 * decode/verify tokens along grid.z. */
[[host_name("kernel_nemo_attn_decode_16h")]]
kernel void kernel_nemo_attn_decode_16h(
        constant ds4_metal_args_qwen4_attn_decode &args,
        device const float    *q,          /* [T][H*256] */
        device const half     *k_cache,    /* [cap][256] */
        device const half     *v_cache,    /* [cap][256] */
        device const int32_t  *sel_tokens, /* [T][sel_stride] */
        device const uint32_t *n_sel,      /* [T] */
        device float          *out,        /* [T][H*256] */
        device float          *part,       /* [T][n_splits][H][2+256] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint split = tgpig.x;
    const uint tok   = tgpig.z;
    if (split >= args.n_splits || tok >= args.n_tokens) return;
    const uint H = args.n_head;
    constexpr uint NPT = 8u;
    constexpr uint D   = 256u;
    constexpr uint NSG = 4u;
    constexpr uint HPS = 4u;
    const uint hps = (H + NSG - 1u) / NSG;
    const uint g0 = (uint)sgitg * hps;
    if (g0 >= H) return;
    const uint ng = min(hps, H - g0);
    const uint n = args.use_sel ? n_sel[tok] : args.pos0 + tok + 1u;
    const uint k0 = split * args.keys_per_split;
    const uint k1 = min(n, k0 + args.keys_per_split);
    device const int32_t *sel = sel_tokens + (uint64_t)tok * args.sel_stride;

    float qv[HPS][NPT];
    float m[HPS], l[HPS], acc[HPS][NPT];
#pragma unroll
    for (uint g = 0; g < HPS; g++) {
        const uint h = g0 + min(g, ng - 1u);
        device const float *qh = q + ((uint64_t)tok * H + h) * D + tiisg * NPT;
#pragma unroll
        for (uint i = 0; i < NPT; i++) qv[g][i] = qh[i] * args.scale;
        m[g] = -3.0e38f;
        l[g] = 0.0f;
#pragma unroll
        for (uint i = 0; i < NPT; i++) acc[g][i] = 0.0f;
    }
    for (uint idx = k0; idx < k1; idx++) {
        const uint p = args.use_sel ? (uint)sel[idx] : idx;
        device const half *kr = k_cache + (uint64_t)p * D + tiisg * NPT;
        device const half *vr = v_cache + (uint64_t)p * D + tiisg * NPT;
        float kv[NPT], vv[NPT];
#pragma unroll
        for (uint i = 0; i < NPT; i++) { kv[i] = (float)kr[i]; vv[i] = (float)vr[i]; }
#pragma unroll
        for (uint g = 0; g < HPS; g++) {
            if (g < ng) {
                float s = 0.0f;
#pragma unroll
                for (uint i = 0; i < NPT; i++) s = fma(qv[g][i], kv[i], s);
                s = simd_sum(s);
                const float m_new = max(m[g], s);
                const float corr = exp(m[g] - m_new);
                const float w = exp(s - m_new);
                l[g] = l[g] * corr + w;
#pragma unroll
                for (uint i = 0; i < NPT; i++) acc[g][i] = fma(acc[g][i], corr, w * vv[i]);
                m[g] = m_new;
            }
        }
    }
#pragma unroll
    for (uint g = 0; g < HPS; g++) {
        if (g >= ng) break;
        const uint h = g0 + g;
        if (args.n_splits == 1u) {
            device float *dst = out + ((uint64_t)tok * H + h) * D + tiisg * NPT;
            const float inv = l[g] > 0.0f ? 1.0f / l[g] : 0.0f;
#pragma unroll
            for (uint i = 0; i < NPT; i++) dst[i] = acc[g][i] * inv;
        } else {
            device float *dst = part + (((uint64_t)tok * args.n_splits + split) * H + h) * (2u + D);
            if (tiisg == 0) { dst[0] = m[g]; dst[1] = l[g]; }
#pragma unroll
            for (uint i = 0; i < NPT; i++) dst[2u + tiisg * NPT + i] = acc[g][i];
        }
    }
}

/* Split merge for `kernel_nemo_attn_decode_16h`: one threadgroup per (head, tok),
 * 256 threads (1 per head_dim element), no gate/sigmoid. */
[[host_name("kernel_nemo_attn_merge_16h")]]
kernel void kernel_nemo_attn_merge_16h(
        constant ds4_metal_args_qwen4_attn_decode &args,
        device const float *part, /* [T][n_splits][H][2+256] */
        device float       *out,  /* [T][H*256] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]]) {
    const uint h   = tgpig.x;
    const uint tok = tgpig.z;
    const uint H   = args.n_head;
    constexpr uint D = 256u;
    if (h >= H || tok >= args.n_tokens || tid >= D) return;
    const uint64_t base = ((uint64_t)tok * args.n_splits) * H * (2u + D);
    const uint64_t stride = (uint64_t)H * (2u + D);
    float m = -3.0e38f;
    float l = 0.0f;
    float acc = 0.0f;
    for (uint s = 0; s < args.n_splits; s++) {
        device const float *p = part + base + (uint64_t)s * stride + (uint64_t)h * (2u + D);
        const float ms = p[0];
        const float ls = p[1];
        if (ls <= 0.0f) continue;
        const float m_new = max(m, ms);
        const float c_old = exp(m - m_new);
        const float c_new = exp(ms - m_new);
        l = l * c_old + ls * c_new;
        acc = acc * c_old + p[2u + tid] * c_new;
        m = m_new;
    }
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    out[((uint64_t)tok * H + h) * D + tid] = acc * inv;
}

/* --- MTP Q4_0 draft head & GPU Q8_0 embedding lookup --------------------- */

struct nemo_draft_q4_args {
    uint32_t in_dim;
    uint32_t out_rows;
    uint32_t row_bytes;
    uint32_t pad0;
};

/* Single-token Q4_0 matvec for the MTP draft head (262,144 rows, 18 bytes per
 * 32-element block, 1.89x less DRAM traffic than Q8_0). 8 simdgroups x 32
 * lanes, NR0 = 2 rows per threadgroup, 4 lanes per 32-elem block (each lane
 * handles 4 low nibbles + 4 high nibbles). */
[[host_name("kernel_nemo_draft_head_q4_0")]]
kernel void kernel_nemo_draft_head_q4_0(
        constant nemo_draft_q4_args &args,
        device const char  *src0,
        device const float *src1,
        device float       *dst,
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint NSG = 8u;
    constexpr uint NR0 = 2u;
    const uint r0 = tgpig * NR0;
    const uint n_rows = min(NR0, args.out_rows - r0);
    if (n_rows == 0u) return;

    const uint nb = args.in_dim / 32u;
    const uint ix = tiisg >> 2;   /* 0..7 blocks per simdgroup */
    const uint il = tiisg & 3u;   /* 0..3 quarter within block */
    const uint ib0 = (uint)sgitg * 8u + ix;

    device const ds4_dense_block_q4_0 *ax0 =
        (device const ds4_dense_block_q4_0 *)(src0 + (uint64_t)r0 * args.row_bytes);
    device const ds4_dense_block_q4_0 *ax1 =
        (device const ds4_dense_block_q4_0 *)(src0 + (uint64_t)min(r0 + 1u, args.out_rows - 1u) * args.row_bytes);

    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint ib = ib0; ib < nb; ib += NSG * 8u) {
        const uint y_lo = ib * 32u + il * 4u;
        const float4 yl = *(device const float4 *)(src1 + y_lo);
        const float4 yh = *(device const float4 *)(src1 + y_lo + 16u);
        {
            device const ds4_dense_block_q4_0 *b = ax0 + ib;
            device const uchar *q = b->qs + il * 4u;
            const uchar q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
            const float4 wl = float4((float)(q0 & 0xFu) - 8.0f, (float)(q1 & 0xFu) - 8.0f,
                                     (float)(q2 & 0xFu) - 8.0f, (float)(q3 & 0xFu) - 8.0f);
            const float4 wh = float4((float)(q0 >> 4) - 8.0f,   (float)(q1 >> 4) - 8.0f,
                                     (float)(q2 >> 4) - 8.0f,   (float)(q3 >> 4) - 8.0f);
            sum0 = fma(dot(wl, yl) + dot(wh, yh), (float)b->d, sum0);
        }
        {
            device const ds4_dense_block_q4_0 *b = ax1 + ib;
            device const uchar *q = b->qs + il * 4u;
            const uchar q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
            const float4 wl = float4((float)(q0 & 0xFu) - 8.0f, (float)(q1 & 0xFu) - 8.0f,
                                     (float)(q2 & 0xFu) - 8.0f, (float)(q3 & 0xFu) - 8.0f);
            const float4 wh = float4((float)(q0 >> 4) - 8.0f,   (float)(q1 >> 4) - 8.0f,
                                     (float)(q2 >> 4) - 8.0f,   (float)(q3 >> 4) - 8.0f);
            sum1 = fma(dot(wl, yl) + dot(wh, yh), (float)b->d, sum1);
        }
    }

    threadgroup float sh[NR0 * NSG];
    const float s0 = simd_sum(sum0);
    const float s1 = simd_sum(sum1);
    if (tiisg == 0u) {
        sh[sgitg] = s0;
        sh[NSG + sgitg] = s1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u && tiisg == 0u) {
        float t0 = 0.0f, t1 = 0.0f;
        for (uint sg = 0u; sg < NSG; sg++) {
            t0 += sh[sg];
            t1 += sh[NSG + sg];
        }
        dst[r0] = t0;
        if (n_rows > 1u) dst[r0 + 1u] = t1;
    }
}

struct nemo_embd_args {
    uint32_t n_embd;
    uint32_t n_stream;
    uint32_t n_tokens;
    uint32_t n_vocab;
    uint32_t row_bytes;
    uint32_t pad0;
};

/* GPU Q8_0 token embedding lookup: reads `tok_ids[tok]` on GPU and writes its
 * dequantized f32 row to `out_e[tok * E ..]`. Eliminates host syncs between
 * chained MTP draft steps. */
[[host_name("kernel_nemo_embd_lookup_q8_0")]]
kernel void kernel_nemo_embd_lookup_q8_0(
        constant nemo_embd_args &args,
        device const char    *embd_q8,
        device const int32_t *tok_ids,
        device float         *out_e,
        uint   tok [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort nth [[threads_per_threadgroup]]) {
    if (tok >= args.n_tokens) return;
    const uint raw_id = (uint)max(tok_ids[tok], 0);
    const uint id = min(raw_id, args.n_vocab - 1u);
    device const block_q8_0 *row =
        (device const block_q8_0 *)(embd_q8 + (uint64_t)id * args.row_bytes);
    device float *dst = out_e + (uint64_t)tok * args.n_embd;
    for (uint d = tid; d < args.n_embd; d += nth) {
        const uint ib = d >> 5;
        const uint iq = d & 31u;
        dst[d] = (float)row[ib].d * (float)row[ib].qs[iq];
    }
}

/* GPU Q8_0 token embedding lookup + broadcast into hyper-connection `streams`:
 * reads `tok_ids[0..n_tokens]` on GPU and fills `streams[(tok*E + d)*S + s]`. */
[[host_name("kernel_nemo_embd_to_streams_q8_0")]]
kernel void kernel_nemo_embd_to_streams_q8_0(
        constant nemo_embd_args &args,
        device const char    *embd_q8,
        device const int32_t *tok_ids,
        device float         *streams,
        uint   tok [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort nth [[threads_per_threadgroup]]) {
    if (tok >= args.n_tokens) return;
    const uint raw_id = (uint)max(tok_ids[tok], 0);
    const uint id = min(raw_id, args.n_vocab - 1u);
    const uint E = args.n_embd, S = args.n_stream;
    device const block_q8_0 *row =
        (device const block_q8_0 *)(embd_q8 + (uint64_t)id * args.row_bytes);
    device float *st = streams + (uint64_t)tok * E * S;
    for (uint d = tid; d < E; d += nth) {
        const uint ib = d >> 5;
        const uint iq = d & 31u;
        const float v = (float)row[ib].d * (float)row[ib].qs[iq];
        device float *out = st + (uint64_t)d * S;
        for (uint s = 0u; s < S; s++) out[s] = v;
    }
}

/* --- Directional steering over hyper-connection streams ------------------ */

struct nemo_steer_streams_args {
    uint32_t n_embd;
    uint32_t n_stream;
    uint32_t n_tokens;
    uint32_t layer;
    uint32_t n_threads;
    float    scale;
};

/* Projects each hyper-connection stream `s` of `streams[tok][d][s]` in-place
 * against `directions[layer][0..n_embd]`: `x -= scale * dot(x, dir) * dir`.
 * One threadgroup per `(stream, token)` pair. */
[[host_name("kernel_nemo_steer_streams")]]
kernel void kernel_nemo_steer_streams(
        constant nemo_steer_streams_args &args,
        device float       *streams,
        device const float *directions,
        threadgroup float  *scratch [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    const uint s   = tgpig.x;
    const uint tok = tgpig.y;
    const uint E   = args.n_embd;
    const uint S   = args.n_stream;
    if (s >= S || tok >= args.n_tokens || E == 0u) return;

    device float *st = streams + (uint64_t)tok * E * S;
    device const float *dir = directions + (uint64_t)args.layer * E;
    const uint nth = args.n_threads;

    float sum = 0.0f;
    for (uint d = tid; d < E; d += nth) {
        sum += st[(uint64_t)d * S + s] * dir[d];
    }
    scratch[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = nth >> 1; step > 0u; step >>= 1) {
        if (tid < step) scratch[tid] += scratch[tid + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float coeff = args.scale * scratch[0];
    for (uint d = tid; d < E; d += nth) {
        st[(uint64_t)d * S + s] -= coeff * dir[d];
    }
}
