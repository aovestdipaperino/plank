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
    uint32_t pad0;
    uint32_t pad1;
};

/* The delta-rule scan. One simdgroup per (4 value columns, head), grid
 * (dv/4, h), 32 threads: lane l holds dk elements [4l, 4l+4) of the four
 * state rows (h, j0..j0+3) in registers for all T tokens. The columns are
 * independent (each update reads only its own row, k, v_j and beta), so no
 * threadgroup memory or barrier is needed; the row dots are simd_sums.
 * Per token: rows *= decay; then r sub-steps of
 *   delta_j = (v_j - row_j . k) * beta;  row_j += k * delta_j;
 * then out[tok][h*dv + j] = scale * row_j . q (the last sub-step's read). */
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
    const uint j0 = tgpig.x * 4, h = tgpig.y;
    const uint H = args.n_head, DV = args.dv, R = args.steps;
    if (j0 >= DV || h >= H) return;
    const uint D = NEMO_GDN_DK;
    const uint k_off = H * D, v_off = H * D * (1 + R);
    device float *srow = state + ((uint64_t)h * DV + j0) * D + tiisg * 4;
    float4 s[4];
    for (uint c = 0; c < 4; c++) s[c] = *(device const float4 *)(srow + c * D);

    for (uint tok = 0; tok < args.n_tokens; tok++) {
        device const float *base = qkv + (uint64_t)tok * args.channels;
        const float g = decay[(uint64_t)tok * H + h];
        for (uint c = 0; c < 4; c++) s[c] *= g;
        for (uint st = 0; st < R; st++) {
            const uint sh = st * H + h;
            const float4 k = *((device const float4 *)(base + k_off + sh * D) + tiisg);
            const float4 v = *(device const float4 *)(base + v_off + sh * DV + j0);
            const float b = beta[(uint64_t)tok * R * H + sh];
            for (uint c = 0; c < 4; c++) {
                const float u = simd_sum(dot(s[c], k));
                s[c] += k * ((v[c] - u) * b);
            }
        }
        const float4 q = *((device const float4 *)(base + h * D) + tiisg);
        float o[4];
        for (uint c = 0; c < 4; c++) o[c] = simd_sum(dot(s[c], q));
        if (tiisg == 0) {
            device float *op = out + (uint64_t)tok * H * DV + h * DV + j0;
            for (uint c = 0; c < 4; c++) op[c] = args.scale * o[c];
        }
    }
    for (uint c = 0; c < 4; c++) *(device float4 *)(srow + c * D) = s[c];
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

/* relu_sq_clamped(x, limit). */
static inline float nemo_relu2(float x, float limit) {
    const float y = max(limit * precise::tanh(precise::divide(x, limit)), 0.0f);
    return y * y;
}

struct nemo_moe_up_args {
    uint32_t n_tokens;
    uint32_t n_slots;      /* experts per token */
    uint32_t in_dim;       /* the latent width, a multiple of 32 */
    uint32_t out_rows;     /* rows per expert */
    uint32_t weight_type;  /* a qwen4_row_dot type: 39 for MXFP4 */
    uint32_t row_bytes;
    uint64_t expert_bytes;
    float    limit;        /* relu_clamp */
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

#define NEMO_MOE_UP_NR 2

/* mid[t][s][r] = relu_sq_clamped(up_row . x[t]) for the expert in slot s of
 * token t; NEMO_MOE_UP_NR rows per simdgroup, one (slot, token) per grid
 * y/z. Every token reads its own experts' rows: the decode form, and a
 * correct (not weight-sharing) prefill form. */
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
    for (uint r = row0; r < row0 + NEMO_MOE_UP_NR && r < args.out_rows; r++) {
        const float v = qwen4_row_dot(up_base + ebase + (uint64_t)r * args.row_bytes, xt,
                                      args.weight_type, args.in_dim, tiisg);
        if (tiisg == 0) m[r] = nemo_relu2(v, args.limit);
    }
}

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
