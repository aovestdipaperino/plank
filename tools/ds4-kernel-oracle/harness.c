/*
 * C kernel oracle for ds4-engine.  Includes ds4.c in one translation unit so
 * its static CPU kernels are reachable, runs them on seeded random inputs and
 * prints one JSON document (fixtures/kernels.json) to stdout.
 *
 * Build: see gen.sh.  Compiled with DS4_NO_GPU and with NEON undefined, so the
 * portable scalar branch of every kernel is the oracle, under strict FP.
 */
#include "../../refs/ds4/ds4.c"

/* ---- seeded PRNG ------------------------------------------------------ */
static uint64_t rng_state = 0x9E3779B97F4A7C15ull;

static uint64_t rnd64(void) {
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return x * 0x2545F4914F6CDD1Dull;
}
static uint32_t rnd32(void) { return (uint32_t)(rnd64() >> 32); }
/* uniform in [0,1) */
static double rndu(void) { return (double)(rnd64() >> 11) * (1.0 / 9007199254740992.0); }
/* bell-shaped, roughly in [-2,2] */
static double rndn(void) { return rndu() + rndu() + rndu() + rndu() - 2.0; }

/* A finite f16 with exponent field in [elo, ehi], random sign/mantissa. */
static uint16_t rnd_f16(int elo, int ehi) {
    uint32_t sign = rnd32() & 1u;
    uint32_t e = (uint32_t)elo + rnd32() % (uint32_t)(ehi - elo + 1);
    uint32_t m = rnd32() & 0x3ffu;
    return (uint16_t)((sign << 15) | (e << 10) | m);
}

/* ---- JSON helpers ----------------------------------------------------- */
static int first_item;
static void sep(void) {
    if (!first_item) fputc(',', stdout);
    first_item = 0;
}
static uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static void p_hex(const char *key, const void *p, size_t n) {
    const uint8_t *b = p;
    printf(",\"%s\":\"", key);
    for (size_t i = 0; i < n; i++) printf("%02x", b[i]);
    fputc('"', stdout);
}
static void p_f32s(const char *key, const float *x, size_t n) {
    printf(",\"%s\":[", key);
    for (size_t i = 0; i < n; i++) printf(i ? ",%u" : "%u", fbits(x[i]));
    fputc(']', stdout);
}
static void p_u32(const char *key, uint32_t v) { printf(",\"%s\":%u", key, v); }
static void p_str(const char *key, const char *v) { printf(",\"%s\":\"%s\"", key, v); }
static void family_begin(const char *name, const char *cfn, const char *notes) {
    static int first_family = 1;
    if (!first_family) fputc(',', stdout);
    first_family = 0;
    printf("\n\"%s\":{\"c_function\":\"%s\",\"notes\":\"%s\",\"cases\":[", name, cfn, notes);
    first_item = 1;
}
static void family_end(void) { fputs("]}", stdout); }
static void case_begin(const char *kind) {
    sep();
    printf("\n{\"kind\":\"%s\"", kind);
}
static void case_end(void) { fputc('}', stdout); }

/* ---- random / edge vectors -------------------------------------------- */
enum { V_RANDOM, V_ZERO, V_EQUAL, V_OUTLIER, V_TINY, V_DENORMAL_MIX, V_NKINDS };
static const char *vkind_name[] = {"random", "zeros", "all_equal", "one_huge_outlier",
                                   "tiny_magnitude", "denormal_mix"};

/* tiny_magnitude is ~1e-36: smallest scale for which 1/scale stays finite
 * (denormal-only vectors overflow the C's 1/scale to inf, and lrintf(inf) is
 * implementation-defined, so they are deliberately not generated). */
static void fill_vec(float *x, size_t n, int kind) {
    double mag = pow(10.0, -2.0 + 4.0 * rndu());
    for (size_t i = 0; i < n; i++) {
        switch (kind) {
        case V_RANDOM: x[i] = (float)(rndn() * mag); break;
        case V_ZERO: x[i] = 0.0f; break;
        case V_EQUAL: x[i] = (rnd32() & 1) ? 1.5f : -1.5f; break;
        case V_OUTLIER: x[i] = (float)(rndn() * 0.5); break;
        case V_TINY: x[i] = (float)(rndn() * 1e-36); break;
        case V_DENORMAL_MIX:
            x[i] = (rnd32() % 4 == 0) ? (float)(rndn() * 1e-39) : (float)(rndn() * mag);
            break;
        }
    }
    if (kind == V_EQUAL) {
        float v = (rnd32() & 1) ? 3.25f : -3.25f;
        for (size_t i = 0; i < n; i++) x[i] = v;
    }
    if (kind == V_OUTLIER) x[rnd32() % n] = (rnd32() & 1) ? 1e30f : -1e30f;
}

/* Edge vector kinds for the quantizer families. */
static int quant_kind(int c) { return c < 64 ? V_RANDOM : (c - 64) % (V_NKINDS - 1) + 1; }

/* Case count per length, keeping the JSON small: long rows are big. */
static int cases_for(int n) { return n >= 5120 ? 3 : n >= 2304 ? 8 : n >= 1024 ? 12 : 24; }

/* ---- families --------------------------------------------------------- */
static void fam_f16_to_f32(void) {
    family_begin("f16_to_f32", "f16_to_f32 (ds4.c:3842)",
                 "result[i] is the f32 bit pattern of f16_to_f32(i), i = 0..65535");
    printf("{\"result\":[");
    for (uint32_t h = 0; h < 65536; h++) printf(h ? ",%u" : "%u", fbits(f16_to_f32((uint16_t)h)));
    printf("]}");
    family_end();
}

static void fam_q8_0_quantize(void) {
    family_begin("q8_0_quantize", "quantize_q8_0_activation (ds4.c:9570)",
                 "x: f32 bits; xq: hex of int8 qs (n bytes); scales: f32 bits, one per 32-block. "
                 "The C keeps scales and qs in separate arrays");
    static const int ks[] = {1, 2, 5, 16};
    for (int c = 0; c < 64 + 5 * 4; c++) {
        int kind = quant_kind(c);
        int k = ks[c % 4];
        size_t n = 32u * k;
        float x[512], scale[16];
        int8_t xq[512];
        fill_vec(x, n, kind);
        quantize_q8_0_activation(x, xq, scale, n);
        case_begin(vkind_name[kind]);
        p_u32("n", (uint32_t)n);
        p_f32s("x", x, n);
        p_hex("xq", xq, n);
        p_f32s("scales", scale, k);
        case_end();
    }
    family_end();
}

static void fam_q8_k_quantize(void) {
    family_begin("q8_k_quantize", "ds4_quantize_row_q8_K (ds4.c:4058)",
                 "x: f32 bits; blocks: hex of block_q8_K[n/256], 292 bytes each "
                 "(f32 d, 256 i8 qs, 16 i16 bsums), little-endian");
    static const int ks[] = {1, 2, 4};
    for (int c = 0; c < 64 + 5 * 3; c++) {
        int kind = quant_kind(c);
        int k = ks[c % 3];
        size_t n = 256u * k;
        float x[1024];
        block_q8_K y[4];
        memset(y, 0, sizeof(y));
        fill_vec(x, n, kind);
        ds4_quantize_row_q8_K(x, y, (int64_t)n);
        case_begin(vkind_name[kind]);
        p_u32("n", (uint32_t)n);
        p_f32s("x", x, n);
        p_hex("blocks", y, sizeof(block_q8_K) * k);
        case_end();
    }
    family_end();
}

/* Random f32 activation of length n, quantized both ways. */
static void rand_act(float *x, size_t n) { fill_vec(x, n, V_RANDOM); }

static void fam_q8_0_dot(void) {
    family_begin("q8_0_dot", "dot_q8_0_row (ds4.c:9333)",
                 "row: hex of n/32 block_q8_0 (f16 scale + 32 i8, 34 bytes); xq/scales from "
                 "quantize_q8_0_activation over x; result: f32 bits of "
                 "sum_b f16(scale_b)*xscale_b*(float)int_dot_b, accumulated in order");
    static const int ns[] = {32, 64, 160, 512, 5120};
    for (int si = 0; si < 5; si++) {
        int cases = cases_for(ns[si]);
        for (int c = 0; c < cases; c++) {
            size_t n = (size_t)ns[si], blocks = n / 32;
            static uint8_t row[160 * 34];
            static float x[5120], scale[160];
            static int8_t xq[5120];
            for (size_t b = 0; b < blocks; b++) {
                uint16_t d = rnd_f16(5, 20);
                if (rnd32() % 16 == 0) d = 0;
                memcpy(row + b * 34, &d, 2);
                for (int i = 0; i < 32; i++) row[b * 34 + 2 + i] = (uint8_t)rnd32();
            }
            rand_act(x, n);
            quantize_q8_0_activation(x, xq, scale, n);
            float out = dot_q8_0_row(row, xq, scale, n, blocks);
            case_begin("random");
            p_u32("n", (uint32_t)n);
            p_hex("row", row, blocks * 34);
            p_f32s("x", x, n);
            p_hex("xq", xq, n);
            p_f32s("scales", scale, blocks);
            p_u32("result", fbits(out));
            case_end();
        }
    }
    family_end();
}

static void rand_q2k(block_q2_K *b, size_t nb) {
    for (size_t i = 0; i < nb; i++) {
        for (int j = 0; j < 16; j++) b[i].scales[j] = (uint8_t)rnd32();
        for (int j = 0; j < 64; j++) b[i].qs[j] = (uint8_t)rnd32();
        b[i].d = rnd_f16(8, 18);
        b[i].dmin = rnd_f16(8, 18);
    }
}

static void fam_q2_k_dot(void) {
    family_begin("q2_k_dot_q8_k", "ds4_vec_dot_q2_K_q8_K (ds4.c:4098)",
                 "row: hex of n/256 block_q2_K (u8 scales[16], u8 qs[64], f16 d, f16 dmin: 84 bytes); "
                 "xq: hex of block_q8_K[n/256] from ds4_quantize_row_q8_K over x; result: f32 bits");
    static const int ns[] = {256, 512, 1024, 2304, 5120};
    for (int si = 0; si < 5; si++) {
        int cases = cases_for(ns[si]);
        for (int c = 0; c < cases; c++) {
            size_t n = (size_t)ns[si], nb = n / 256;
            static block_q2_K row[20];
            static block_q8_K y[20];
            static float x[5120];
            rand_q2k(row, nb);
            rand_act(x, n);
            ds4_quantize_row_q8_K(x, y, (int64_t)n);
            float out;
            ds4_vec_dot_q2_K_q8_K((int)n, &out, row, y);
            case_begin("random");
            p_u32("n", (uint32_t)n);
            p_hex("row", row, nb * sizeof(block_q2_K));
            p_f32s("x", x, n);
            p_hex("xq", y, nb * sizeof(block_q8_K));
            p_u32("result", fbits(out));
            case_end();
        }
    }
    family_end();
}

static void fam_q2_k_value(void) {
    family_begin("q2_k_value", "q2_k_value_f32 (ds4.c:4218)",
                 "row: hex of 2 block_q2_K; values[k] is the f32 bit pattern of q2_k_value_f32(row, k), k = 0..511");
    for (int c = 0; c < 8; c++) {
        block_q2_K row[2];
        float vals[512];
        rand_q2k(row, 2);
        for (uint32_t k = 0; k < 512; k++) vals[k] = q2_k_value_f32(row, k);
        case_begin("random");
        p_hex("row", row, sizeof(row));
        p_f32s("values", vals, 512);
        case_end();
    }
    family_end();
}

static void rand_iq2(block_iq2_xxs *b, size_t nb) {
    for (size_t i = 0; i < nb; i++) {
        b[i].d = rnd_f16(8, 18);
        for (int j = 0; j < 32; j++) b[i].qs[j] = (uint16_t)rnd32();
    }
}

static void fam_iq2_xxs_q8k(void) {
    family_begin("iq2_xxs_dot_q8_k", "ds4_vec_dot_iq2_xxs_q8_K (ds4.c:4655)",
                 "row: hex of n/256 block_iq2_xxs (f16 d, u16 qs[32]: 66 bytes); "
                 "xq: hex of block_q8_K[n/256] from ds4_quantize_row_q8_K over x; result: f32 bits. "
                 "This is the dot matvec_iq2_xxs_* uses (via the pair variant at ds4.c:4744, which calls it twice)");
    static const int ns[] = {256, 512, 1024, 2304, 5120};
    for (int si = 0; si < 5; si++) {
        int cases = cases_for(ns[si]);
        for (int c = 0; c < cases; c++) {
            size_t n = (size_t)ns[si], nb = n / 256;
            static block_iq2_xxs row[20];
            static block_q8_K y[20];
            static float x[5120];
            rand_iq2(row, nb);
            rand_act(x, n);
            ds4_quantize_row_q8_K(x, y, (int64_t)n);
            float out;
            ds4_vec_dot_iq2_xxs_q8_K((int)n, &out, row, y);
            case_begin("random");
            p_u32("n", (uint32_t)n);
            p_hex("row", row, nb * sizeof(block_iq2_xxs));
            p_f32s("x", x, n);
            p_hex("xq", y, nb * sizeof(block_q8_K));
            p_u32("result", fbits(out));
            case_end();
        }
    }
    family_end();
}

static void fam_iq2_xxs_f32(void) {
    family_begin("iq2_xxs_dot_f32", "ds4_vec_dot_iq2_xxs_f32 (ds4.c:4560)",
                 "row: hex of n/256 block_iq2_xxs; x: f32 bits of the activation; result: f32 bits");
    static const int ns[] = {256, 512, 1024, 2304, 5120};
    for (int si = 0; si < 5; si++) {
        int cases = cases_for(ns[si]);
        for (int c = 0; c < cases; c++) {
            size_t n = (size_t)ns[si], nb = n / 256;
            static block_iq2_xxs row[20];
            static float x[5120];
            rand_iq2(row, nb);
            rand_act(x, n);
            float out = ds4_vec_dot_iq2_xxs_f32((int)n, row, x);
            case_begin("random");
            p_u32("n", (uint32_t)n);
            p_hex("row", row, nb * sizeof(block_iq2_xxs));
            p_f32s("x", x, n);
            p_u32("result", fbits(out));
            case_end();
        }
    }
    family_end();
}

static void fam_f16_dot(void) {
    family_begin("f16_dot", "dot_f16_row (ds4.c:9183)",
                 "row: hex of n little-endian f16; x: f32 bits; result: f32 bits "
                 "(sequential f32 accumulation, acc += f16_to_f32(row[i]) * x[i])");
    static const int ns[] = {1, 7, 32, 64, 5120};
    for (int si = 0; si < 5; si++) {
        int cases = cases_for(ns[si]);
        for (int c = 0; c < cases; c++) {
            size_t n = (size_t)ns[si];
            static uint16_t row[5120];
            static float x[5120];
            for (size_t i = 0; i < n; i++) row[i] = rnd_f16(0, 30);
            rand_act(x, n);
            float out = dot_f16_row(row, x, n);
            case_begin("random");
            p_u32("n", (uint32_t)n);
            p_hex("row", row, n * 2);
            p_f32s("x", x, n);
            p_u32("result", fbits(out));
            case_end();
        }
    }
    family_end();
}


/* ---- milestone 2b: norms, hyper-connections, RoPE ---------------------- */
static void fam_rms_norm(void) {
    family_begin("rms_norm", "rms_norm_no_weight (ds4.c:9147), rms_norm_weight (9156), head_rms_norm_inplace (9165)",
                 "x, weight: f32 bits; eps: f32 bits; mode: 0 no weight, 1 weight, 2 per-head "
                 "(n_head heads of head_dim, no weight); result: f32 bits. Bitwise: f64 sum, "
                 "f32 sqrt, same order as the C");
    static const int ns[] = {7, 512, 5120, 20480};
    static const float epss[] = {1.0e-20f, 1.0e-6f};
    for (int si = 0; si < 4; si++) {
        for (int c = 0; c < (ns[si] >= 20480 ? 3 : ns[si] >= 5120 ? 6 : 12); c++) {
            size_t n = (size_t)ns[si];
            static float x[20480], w[20480], out[20480];
            int kind = c < 6 ? V_RANDOM : (c - 6) % 5 + 1; /* 1..5 are the edge kinds */
            fill_vec(x, n, kind);
            for (size_t i = 0; i < n; i++) w[i] = (float)(0.5 + rndu());
            float eps = epss[c & 1];
            int mode = c % 3;
            if (mode == 0) rms_norm_no_weight(out, x, n, eps);
            else if (mode == 1) rms_norm_weight(out, x, w, n, eps);
            else {
                uint32_t hd = n >= 512 ? 512 : 7;
                uint32_t nh = (uint32_t)(n / hd);
                memcpy(out, x, n * sizeof(float));
                head_rms_norm_inplace(out, nh, hd, eps);
            }
            case_begin(vkind_name[kind]);
            p_u32("n", (uint32_t)n);
            p_u32("mode", (uint32_t)mode);
            p_u32("head_dim", mode == 2 ? (n >= 512 ? 512u : 7u) : 0u);
            p_u32("eps", fbits(eps));
            p_f32s("x", x, n);
            p_f32s("weight", w, mode == 1 ? n : 0);
            p_f32s("result", out, n);
            case_end();
        }
    }
    family_end();
}

static void fam_sigmoid_stable(void) {
    family_begin("sigmoid_stable", "sigmoid_stable (ds4.c:12812)",
                 "x: f32 bits; result: f32 bits. expf is libm, so compared with a 2 ulp tolerance");
    static float x[4096], out[4096];
    for (size_t i = 0; i < 4096; i++) {
        x[i] = i < 64 ? (float)((int)i - 32) * 4.0f : (float)(rndn() * 30.0);
        out[i] = sigmoid_stable(x[i]);
    }
    case_begin("sweep");
    p_f32s("x", x, 4096);
    p_f32s("result", out, 4096);
    case_end();
    family_end();
}

static void fam_hc_split(void) {
    family_begin("hc_split_sinkhorn", "hc_split_sinkhorn_one (ds4.c:12111)",
                 "mix[24], scale[3], base[24]: f32 bits; n_hc 4, iters 20, eps 1e-6; result[24] f32 bits "
                 "(pre 4, post 4, comb 16). expf is libm: 4 ulp tolerance");
    for (int c = 0; c < 48; c++) {
        float mix[24], scale[3], base[24], out[24];
        double mag = c < 24 ? 1.0 : 6.0;
        for (int i = 0; i < 24; i++) { mix[i] = (float)(rndn() * mag); base[i] = (float)(rndn() * mag); }
        for (int i = 0; i < 3; i++) scale[i] = (float)(0.1 + rndu() * 2.0);
        hc_split_sinkhorn_one(out, mix, scale, base, 4, 20, 1.0e-6f);
        case_begin("random");
        p_f32s("mix", mix, 24);
        p_f32s("scale", scale, 3);
        p_f32s("base", base, 24);
        p_f32s("result", out, 24);
        case_end();
    }
    family_end();
}

static void fam_hc_sum_post(void) {
    family_begin("hc_sum_post", "hc_weighted_sum_one (ds4.c:12192), hc_post_one (12291), output head weights (16395)",
                 "mode 0 weighted sum: x[n_hc*n_embd], weights[n_hc] -> result[n_embd]; "
                 "mode 1 post: block[n_embd], residual[n_hc*n_embd], post[n_hc], comb[n_hc*n_hc] -> "
                 "result[n_hc*n_embd]; mode 2 output head weights: pre[4], scale0, base[4], eps -> w[4]. "
                 "Bitwise (modes 0, 1); mode 2 uses expf: 2 ulp tolerance");
    static const uint32_t nes[] = {1, 64, 5120};
    for (int si = 0; si < 3; si++) {
        for (int c = 0; c < (nes[si] >= 5120 ? 2 : 8); c++) {
            uint32_t ne = nes[si];
            static float x[4 * 5120], w[4], blk[5120], post[4], comb[16], out[4 * 5120];
            for (uint32_t i = 0; i < 4 * ne; i++) x[i] = (float)(rndn());
            for (int i = 0; i < 4; i++) { w[i] = (float)rndn(); post[i] = (float)(rndu() * 2.0); }
            for (uint32_t i = 0; i < ne; i++) blk[i] = (float)rndn();
            for (int i = 0; i < 16; i++) comb[i] = (float)(rndu() * 0.6);
            hc_weighted_sum_one(out, x, w, ne, 4);
            case_begin("sum");
            p_u32("mode", 0);
            p_u32("n_embd", ne);
            p_f32s("x", x, 4 * ne);
            p_f32s("weights", w, 4);
            p_f32s("result", out, ne);
            case_end();
            hc_post_one(out, blk, x, post, comb, ne, 4);
            case_begin("post");
            p_u32("mode", 1);
            p_u32("n_embd", ne);
            p_f32s("block", blk, ne);
            p_f32s("residual", x, 4 * ne);
            p_f32s("post", post, 4);
            p_f32s("comb", comb, 16);
            p_f32s("result", out, 4 * ne);
            case_end();
        }
    }
    for (int c = 0; c < 32; c++) {
        float pre[4], base[4], w[4], scale0 = (float)(0.1 + rndu() * 2.0);
        for (int i = 0; i < 4; i++) { pre[i] = (float)(rndn() * 4.0); base[i] = (float)rndn(); }
        for (uint32_t i = 0; i < 4; i++) w[i] = sigmoid_stable(pre[i] * scale0 + base[i]) + DS4_HC_EPS;
        case_begin("head_weights");
        p_u32("mode", 2);
        p_f32s("pre", pre, 4);
        p_f32s("scale0", &scale0, 1);
        p_f32s("base", base, 4);
        p_f32s("eps", &(float){DS4_HC_EPS}, 1);
        p_f32s("result", w, 4);
        case_end();
    }
    family_end();
}

static void fam_rope(void) {
    family_begin("rope_tail", "rope_tail_layer_inplace (ds4.c:12685) under the V4.1 shape",
                 "layer: il; compress ratio taken from the V4.1 layout (0 for il<2, 2 for il<20, else 1); "
                 "x: n_head*head_dim f32 bits; n_rot 64, head_dim 512; inverse 0/1; result f32 bits. "
                 "cosf/sinf/powf/logf are libm: 4 ulp tolerance");
    g_ds4_shape = DS4_SHAPE_FLASH41;
    for (uint32_t il = 0; il < 40; il++) {
        g_ds4_compress_ratios[il] = il < 2 ? 0u : il < 20 ? 2u : 1u;
    }
    static const uint32_t layers[] = {0, 1, 2, 19, 20, 39};
    static const uint32_t poss[] = {0, 1, 7, 127, 4095, 70000};
    for (int li = 0; li < 6; li++) {
        for (int pi = 0; pi < 6; pi++) {
            for (int inv = 0; inv < 2; inv++) {
                static float x[2 * 512], out[2 * 512];
                for (int i = 0; i < 2 * 512; i++) x[i] = (float)rndn();
                memcpy(out, x, sizeof(out));
                rope_tail_layer_inplace(out, 2, 512, 64, poss[pi], layers[li], inv != 0);
                case_begin("rope");
                p_u32("layer", layers[li]);
                p_u32("compress_ratio", layers[li] < 2 ? 0u : layers[li] < 20 ? 2u : 1u);
                p_u32("pos", poss[pi]);
                p_u32("inverse", (uint32_t)inv);
                p_f32s("x", x, 2 * 512);
                p_f32s("result", out, 2 * 512);
                case_end();
            }
        }
    }
    family_end();
}

/* ---- M2c-1: sink attention, grouped output projection, shared FFN ------ *
 * These call the C's own layer functions on a fake ds4_model whose "mapped
 * file" is a heap buffer, so tensor_data() and the matvec drivers run
 * unchanged. The shape is a copy of FLASH41 with the dimensions the case
 * needs (the real tensors would not fit a fixture). */
static ds4_model fake_model(uint8_t *map, uint64_t size) {
    ds4_model m;
    memset(&m, 0, sizeof(m));
    m.map = map;
    m.size = size;
    m.file_size = size;
    return m;
}

static void fake_tensor(ds4_tensor *t, uint64_t off, uint64_t bytes, uint32_t type,
                        uint64_t d0, uint64_t d1) {
    memset(t, 0, sizeof(*t));
    t->ndim = 2;
    t->dim[0] = d0;
    t->dim[1] = d1;
    t->type = type;
    t->abs_offset = off;
    t->bytes = bytes;
    t->elements = d0 * d1;
}

static void rand_q8_rows(uint8_t *p, size_t rows, size_t blocks, int elo, int ehi) {
    for (size_t r = 0; r < rows; r++) {
        for (size_t b = 0; b < blocks; b++) {
            uint16_t d = rnd_f16(elo, ehi);
            if (rnd32() % 16 == 0) d = 0;
            memcpy(p, &d, 2);
            for (int i = 0; i < 32; i++) p[2 + i] = (uint8_t)rnd32();
            p += 34;
        }
    }
}

static void fam_attention_rows(void) {
    family_begin("attention_rows", "layer_attention_rows_one (ds4.c:12822)",
                 "q: n_head*head_dim f32 bits (NOT pre-scaled: the C multiplies each dot by "
                 "1/sqrtf(head_dim)); kv: n_kv*head_dim f32 bits; sinks: n_head f32 bits; "
                 "result: n_head*head_dim f32 bits. The shape is FLASH41 with n_head/head_dim "
                 "overridden per case. expf is libm: ulp/abs tolerance");
    struct { uint32_t nh, hd, nkv; double qmag, smag; } cs[] = {
        {4, 64, 1, 1.0, 1.0},   {4, 64, 2, 1.0, 1.0},   {4, 64, 5, 3.0, 1.0},
        {4, 64, 33, 1.0, 1.0},  {4, 64, 200, 2.0, 1.0}, {1, 16, 513, 1.0, 1.0},
        {1, 16, 513, 8.0, 1.0}, {2, 32, 9, 1.0, 40.0},  {2, 32, 9, 4.0, -60.0},
        {3, 8, 7, 0.0, 1.0},    {16, 512, 4, 1.0, 1.0}, {16, 512, 40, 0.5, 2.0},
    };
    for (size_t c = 0; c < sizeof(cs) / sizeof(cs[0]); c++) {
        uint32_t nh = cs[c].nh, hd = cs[c].hd, nkv = cs[c].nkv;
        g_ds4_shape = DS4_SHAPE_FLASH41;
        g_ds4_shape.n_head = nh;
        g_ds4_shape.n_head_dim = hd;
        float *q = malloc((size_t)nh * hd * 4), *kv = malloc((size_t)nkv * hd * 4);
        float *out = malloc((size_t)nh * hd * 4), sinks[16];
        for (size_t i = 0; i < (size_t)nh * hd; i++) q[i] = (float)(rndn() * cs[c].qmag);
        for (size_t i = 0; i < (size_t)nkv * hd; i++) kv[i] = (float)rndn();
        for (uint32_t h = 0; h < nh; h++) sinks[h] = (float)(rndn() * cs[c].smag);
        if (cs[c].smag == -60.0 || cs[c].smag == 40.0) for (uint32_t h = 0; h < nh; h++) sinks[h] = (float)cs[c].smag + (float)h;
        ds4_model m = fake_model((uint8_t *)sinks, sizeof(sinks));
        ds4_tensor ts;
        fake_tensor(&ts, 0, (uint64_t)nh * 4, 0, nh, 1);
        ds4_layer_weights layer;
        memset(&layer, 0, sizeof(layer));
        layer.attn_sinks = &ts;
        layer_attention_rows_one(out, &m, &layer, q, kv, nkv);
        case_begin("random");
        p_u32("n_head", nh);
        p_u32("head_dim", hd);
        p_u32("n_kv", nkv);
        p_f32s("q", q, (size_t)nh * hd);
        p_f32s("kv", kv, (size_t)nkv * hd);
        p_f32s("sinks", sinks, nh);
        p_f32s("result", out, (size_t)nh * hd);
        case_end();
        free(q); free(kv); free(out);
    }
    family_end();
}

static void fam_grouped_out(void) {
    family_begin("grouped_out", "matvec_q8_0_grouped_rows + matvec_q8_0 (ds4.c:10097, 9989), as layer_grouped_out_one (12875) calls them",
                 "layer_grouped_out_one hardcodes n_groups 8 and rank 1024 (a 35 MB tensor), so the "
                 "harness makes the same two calls it makes with the case's own n_groups/group_dim/rank "
                 "on a fake model. heads: n_groups*group_dim f32 bits; wa: hex of n_groups*rank Q8_0 rows "
                 "of group_dim values; wb: hex of out_dim Q8_0 rows of n_groups*rank values; "
                 "result: out_dim f32 bits. Pure integer dots and in-order f32 sums: bitwise");
    struct { uint32_t ng, gd, rank, out; } cs[] = {
        {2, 64, 16, 8}, {2, 64, 16, 8}, {3, 48, 8, 5}, {1, 32, 32, 4},
        {4, 96, 8, 7},  {8, 512, 16, 32}, {2, 40, 12, 6},
    };
    for (size_t c = 0; c < sizeof(cs) / sizeof(cs[0]); c++) {
        uint32_t ng = cs[c].ng, gd = cs[c].gd, rank = cs[c].rank, od = cs[c].out;
        uint32_t ba = (gd + 31) / 32, bb = (ng * rank + 31) / 32;
        size_t a_bytes = (size_t)ng * rank * ba * 34, b_bytes = (size_t)od * bb * 34;
        uint8_t *map = malloc(a_bytes + b_bytes);
        rand_q8_rows(map, (size_t)ng * rank, ba, 5, 12);
        rand_q8_rows(map + a_bytes, od, bb, 5, 12);
        float *heads = malloc((size_t)ng * gd * 4), *low = calloc((size_t)ng * rank, 4);
        float *out = malloc((size_t)od * 4);
        for (size_t i = 0; i < (size_t)ng * gd; i++) heads[i] = (float)(rndn() * 1.5);
        ds4_model m = fake_model(map, a_bytes + b_bytes);
        ds4_tensor ta, tb;
        fake_tensor(&ta, 0, a_bytes, 8, gd, (uint64_t)ng * rank);
        fake_tensor(&tb, a_bytes, b_bytes, 8, (uint64_t)ng * rank, od);
        matvec_q8_0_grouped_rows(low, &m, &ta, heads, ng, gd, rank);
        matvec_q8_0(out, &m, &tb, low);
        case_begin("random");
        p_u32("n_groups", ng);
        p_u32("group_dim", gd);
        p_u32("rank", rank);
        p_u32("out_dim", od);
        p_f32s("heads", heads, (size_t)ng * gd);
        p_hex("wa", map, a_bytes);
        p_hex("wb", map + a_bytes, b_bytes);
        p_f32s("result", out, od);
        case_end();
        free(map); free(heads); free(low); free(out);
    }
    family_end();
}

static void fam_swiglu_shared_ffn(void) {
    family_begin("shared_ffn", "layer_shared_ffn_one (ds4.c:12963), swiglu (12950), silu (12940)",
                 "mode 0 swiglu: gate/up f32 bits, clamp f32 bits, result f32 bits (expf: ulp tolerance). "
                 "mode 1 shared ffn on a fake model: x: in_dim f32 bits; wg/wu: hex of hidden Q8_0 rows "
                 "of in_dim values; wd: hex of out_dim=in_dim Q8_0 rows of hidden values; clamp is "
                 "shape.swiglu_clamp_exp (0 disables); result: in_dim f32 bits (expf: tolerance)");
    for (int c = 0; c < 12; c++) {
        static const float clamps[] = {10.0f, 0.0f, 0.5f};
        float clamp = clamps[c % 3];
        float g[256], u[256], out[256];
        for (int i = 0; i < 256; i++) {
            g[i] = (float)(rndn() * (c < 6 ? 2.0 : 12.0));
            u[i] = (float)(rndn() * (c < 6 ? 2.0 : 12.0));
        }
        swiglu(out, g, u, 256, clamp);
        case_begin("swiglu");
        p_u32("mode", 0);
        p_f32s("gate", g, 256);
        p_f32s("up", u, 256);
        p_f32s("clamp", &clamp, 1);
        p_f32s("result", out, 256);
        case_end();
    }
    struct { uint32_t in, hid; float clamp; } cs[] = {
        {64, 64, 10.0f}, {64, 96, 10.0f}, {32, 32, 0.0f}, {96, 64, 0.5f},
        {128, 256, 10.0f}, {64, 40, 10.0f}, {40, 64, 10.0f},
    };
    for (size_t c = 0; c < sizeof(cs) / sizeof(cs[0]); c++) {
        uint32_t in = cs[c].in, hid = cs[c].hid;
        uint32_t bi = (in + 31) / 32, bh = (hid + 31) / 32;
        size_t g_bytes = (size_t)hid * bi * 34, d_bytes = (size_t)in * bh * 34;
        uint8_t *map = malloc(2 * g_bytes + d_bytes);
        rand_q8_rows(map, hid, bi, 6, 11);
        rand_q8_rows(map + g_bytes, hid, bi, 6, 11);
        rand_q8_rows(map + 2 * g_bytes, in, bh, 6, 11);
        float *x = malloc((size_t)in * 4), *out = malloc((size_t)in * 4);
        for (size_t i = 0; i < in; i++) x[i] = (float)(rndn() * 2.0);
        g_ds4_shape = DS4_SHAPE_FLASH41;
        g_ds4_shape.n_ff_exp = hid;
        g_ds4_shape.swiglu_clamp_exp = cs[c].clamp;
        ds4_model m = fake_model(map, 2 * g_bytes + d_bytes);
        ds4_tensor tg, tu, td;
        fake_tensor(&tg, 0, g_bytes, 8, in, hid);
        fake_tensor(&tu, g_bytes, g_bytes, 8, in, hid);
        fake_tensor(&td, 2 * g_bytes, d_bytes, 8, hid, in);
        ds4_layer_weights layer;
        memset(&layer, 0, sizeof(layer));
        layer.ffn_gate_shexp = &tg;
        layer.ffn_up_shexp = &tu;
        layer.ffn_down_shexp = &td;
        layer_shared_ffn_one(out, &m, &layer, x);
        case_begin("shared");
        p_u32("mode", 1);
        p_u32("in_dim", in);
        p_u32("hidden", hid);
        p_f32s("clamp", &cs[c].clamp, 1);
        p_f32s("x", x, in);
        p_hex("wg", map, g_bytes);
        p_hex("wu", map + g_bytes, g_bytes);
        p_hex("wd", map + 2 * g_bytes, d_bytes);
        p_f32s("result", out, in);
        case_end();
        free(map); free(x); free(out);
    }
    family_end();
}

/* ---- M2c-2: raw SWA cache, KV compressor, indexer top-k, mixed attention - *
 * Same approach as above: the C's own functions on a fake ds4_model over a
 * heap arena, with g_ds4_shape = a FLASH41 copy whose dimensions each case
 * overrides. Bulk f32 arrays are printed as little-endian hex (8 chars a
 * float) to keep the fixture small. layer_attention_raw_swa_one itself needs a
 * whole layer's projections and hyper-connection tensors, so the "swa_decode"
 * family replicates its KV half (rope, fp8 round trip, kv_cache_push_raw)
 * followed by layer_attention_rows_one, all the real C helpers. */
static void p_f32hex(const char *key, const float *x, size_t n) {
    printf(",\"%s\":\"", key);
    for (size_t i = 0; i < n; i++) {
        uint32_t b = fbits(x[i]);
        printf("%02x%02x%02x%02x", b & 255u, (b >> 8) & 255u, (b >> 16) & 255u, b >> 24);
    }
    fputc('"', stdout);
}

typedef struct { uint8_t *buf; size_t len; } arena;
/* Reserve n zeroed bytes at a 64-byte aligned offset; the buffer may move, so
 * callers use offsets until the arena is complete. */
static uint64_t arena_alloc(arena *a, size_t n) {
    size_t off = (a->len + 63) & ~(size_t)63;
    a->buf = realloc(a->buf, off + n);
    memset(a->buf + a->len, 0, off + n - a->len);
    a->len = off + n;
    return off;
}

static size_t weight_bytes(uint32_t type, uint32_t in_dim, uint32_t rows) {
    if (type == 0) return (size_t)rows * in_dim * 4;
    if (type == 1) return (size_t)rows * in_dim * 2;
    return (size_t)rows * ((in_dim + 31) / 32) * 34;
}

/* type 0 f32, 1 f16, 8 Q8_0 */
static void fill_weight(uint8_t *p, uint32_t type, uint32_t in_dim, uint32_t rows) {
    if (type == 8) {
        rand_q8_rows(p, rows, (in_dim + 31) / 32, 5, 11);
    } else if (type == 1) {
        for (size_t i = 0; i < (size_t)rows * in_dim; i++) {
            uint16_t h = rnd_f16(9, 13);
            memcpy(p + 2 * i, &h, 2);
        }
    } else {
        for (size_t i = 0; i < (size_t)rows * in_dim; i++) {
            float f = (float)(rndn() * 0.2);
            memcpy(p + 4 * i, &f, 4);
        }
    }
}

static void set_layers_compressed(uint32_t ratio) {
    for (uint32_t il = 0; il < 40; il++) g_ds4_compress_ratios[il] = il < 2 ? 0u : ratio;
}

static void fam_f32_to_f16(void) {
    family_begin("f32_to_f16", "f32_to_f16 (ds4.c:3877, scalar branch)",
                 "x: f32 bits (random magnitudes 1e-9..1e5 plus zeros, infinities, NaN, subnormal-half "
                 "and tie cases); result: hex of the u16 patterns, little endian");
    enum { N = 4096 };
    static float x[N];
    static uint16_t r[N];
    size_t n = 0;
    static const float specials[] = {0.0f, -0.0f, 1.0f, 65504.0f, 65520.0f, 65519.99f, 1e-8f,
                                     5.9604645e-8f, 2.9802322e-8f, 8.940697e-8f, 6.1035156e-5f,
                                     6.0975552e-5f, 1.00048828125f, 1.0014648437f, 3.4e38f, -3.4e38f};
    for (size_t i = 0; i < sizeof(specials) / sizeof(specials[0]); i++) x[n++] = specials[i];
    uint32_t inf = 0x7f800000u, ninf = 0xff800000u, nan = 0x7fc01234u, nnan = 0xffc00001u;
    memcpy(&x[n++], &inf, 4);
    memcpy(&x[n++], &ninf, 4);
    memcpy(&x[n++], &nan, 4);
    memcpy(&x[n++], &nnan, 4);
    while (n < N) {
        double m = pow(10.0, -9.0 + 14.0 * rndu());
        x[n++] = (float)(((rnd32() & 1) ? -1.0 : 1.0) * m * (0.5 + rndu()));
    }
    for (size_t i = 0; i < N; i++) r[i] = f32_to_f16(x[i]);
    case_begin("random");
    p_f32s("x", x, N);
    p_hex("result", r, sizeof(r));
    case_end();
    family_end();
}

static void fam_kv_quant(void) {
    family_begin("kv_quant", "dsv4_fp8_kv_quantize_row_inplace_cpu (ds4.c:3963), dsv4_indexer_qat_row_inplace_cpu (4044)",
                 "mode 0 fp8: x: head_dim f32 bits, n_rot, result f32 bits (the first head_dim-n_rot values "
                 "in 64-blocks through E4M3FN with a power-of-two scale; the tail untouched). mode 1 qat: "
                 "x: 128 f32 bits, result: Hadamard then FP4 round trip. log2f is libm; compare bitwise");
    static const uint32_t hds[] = {128, 192, 512};
    for (int hi = 0; hi < 3; hi++) {
        for (int k = 0; k < V_NKINDS; k++) {
            for (int rep = 0; rep < 2; rep++) {
                uint32_t hd = hds[hi];
                float x[512], out[512];
                fill_vec(x, hd, k);
                memcpy(out, x, sizeof(x));
                dsv4_fp8_kv_quantize_row_inplace_cpu(out, hd, 64);
                case_begin(vkind_name[k]);
                p_u32("mode", 0);
                p_u32("n_rot", 64);
                p_f32s("x", x, hd);
                p_f32s("result", out, hd);
                case_end();
            }
        }
    }
    {   /* E4M3 round-to-nearest-even ties at several exponents, scale 1 */
        float x[128], out[128];
        for (int i = 0; i < 128; i++) x[i] = 0.0f;
        x[0] = 448.0f;
        int n = 1;
        for (int e = 1; e <= 8 && n < 64; e++) {
            for (int m = 0; m < 7 && n < 64; m++) x[n++] = (1.0f + ((float)m + 0.5f) * 0.125f) * (float)(1 << (e - 1));
        }
        for (int i = 64; i < 128; i++) x[i] = (float)rndn();
        memcpy(out, x, sizeof(x));
        dsv4_fp8_kv_quantize_row_inplace_cpu(out, 128, 64);
        case_begin("e4m3_ties");
        p_u32("mode", 0);
        p_u32("n_rot", 64);
        p_f32s("x", x, 128);
        p_f32s("result", out, 128);
        case_end();
    }
    for (int k = 0; k < V_NKINDS; k++) {
        for (int rep = 0; rep < 3; rep++) {
            float x[128], out[128];
            fill_vec(x, 128, k);
            memcpy(out, x, sizeof(x));
            dsv4_indexer_qat_row_inplace_cpu(out, 128);
            case_begin(vkind_name[k]);
            p_u32("mode", 1);
            p_u32("n_rot", 0);
            p_f32s("x", x, 128);
            p_f32s("result", out, 128);
            case_end();
        }
    }
    {   /* FP4 ties after a Hadamard that is the identity on a basis vector scaled: use rows
           whose Hadamard image has amax 6: a single nonzero element 6*sqrt(128) */
        float x[128], out[128];
        for (int i = 0; i < 128; i++) x[i] = 0.0f;
        x[0] = 6.0f * 11.313708498984761f;
        x[1] = 0.25f * 11.313708498984761f;
        x[2] = 0.75f * 11.313708498984761f;
        memcpy(out, x, sizeof(x));
        dsv4_indexer_qat_row_inplace_cpu(out, 128);
        case_begin("fp4_ties");
        p_u32("mode", 1);
        p_u32("n_rot", 0);
        p_f32s("x", x, 128);
        p_f32s("result", out, 128);
        case_end();
    }
    family_end();
}

static void fam_swa_decode(void) {
    family_begin("swa_decode",
                 "rope_tail_layer_inplace + dsv4_fp8_kv_quantize_row_inplace_cpu + kv_cache_push_raw (14800 area, 14610) "
                 "+ layer_attention_rows_one, the KV half of layer_attention_raw_swa_one (15455)",
                 "REPLICATED LOOP, not a call of layer_attention_raw_swa_one (that needs a whole layer's "
                 "projections): per token the harness ropes the kv row at pos0+t for layer il, applies the "
                 "fp8 round trip, pushes it (f16 round trip, slide once full) and attends the roped q over "
                 "the cache with the real layer_attention_rows_one. kv/q/sinks are inputs (hex f32), "
                 "heads: n_tokens*n_head*head_dim per-token outputs, rows: the final cache rows. cap is "
                 "the window (raw_cap); il 0 is an uncompressed layer, il 2 a compressed one (RoPE constants)");
    struct { uint32_t nh, hd, cap, t, pos0, il; } cs[] = {
        {2, 128, 6, 14, 0, 0},     {2, 128, 6, 14, 1000, 2}, {1, 128, 128, 131, 0, 0},
        {4, 192, 3, 8, 70000, 2},  {1, 512, 4, 7, 5, 0},     {2, 128, 1, 4, 9, 2},
        {3, 128, 9, 9, 3, 0},      {2, 128, 5, 5, 64, 2},
    };
    for (size_t c = 0; c < sizeof(cs) / sizeof(cs[0]); c++) {
        uint32_t nh = cs[c].nh, hd = cs[c].hd, cap = cs[c].cap, nt = cs[c].t;
        g_ds4_shape = DS4_SHAPE_FLASH41;
        g_ds4_shape.n_head = nh;
        g_ds4_shape.n_head_dim = hd;
        set_layers_compressed(2);
        float *q = malloc((size_t)nt * nh * hd * 4), *kv = malloc((size_t)nt * hd * 4);
        float *heads = malloc((size_t)nt * nh * hd * 4), sinks[4];
        for (size_t i = 0; i < (size_t)nt * nh * hd; i++) q[i] = (float)(rndn() * 1.5);
        for (size_t i = 0; i < (size_t)nt * hd; i++) kv[i] = (float)(rndn() * 2.0);
        for (uint32_t h = 0; h < nh; h++) sinks[h] = (float)(rndn() * 2.0);
        ds4_model m = fake_model((uint8_t *)sinks, sizeof(sinks));
        ds4_tensor ts;
        fake_tensor(&ts, 0, (uint64_t)nh * 4, 0, nh, 1);
        ds4_layer_weights layer;
        memset(&layer, 0, sizeof(layer));
        layer.attn_sinks = &ts;
        ds4_layer_cache cache;
        memset(&cache, 0, sizeof(cache));
        cache.cap_raw = cap;
        cache.raw_kv = calloc((size_t)cap * hd, 4);
        for (uint32_t t = 0; t < nt; t++) {
            uint32_t pos = cs[c].pos0 + t;
            float row[512], qt[4 * 512];
            memcpy(row, kv + (size_t)t * hd, (size_t)hd * 4);
            memcpy(qt, q + (size_t)t * nh * hd, (size_t)nh * hd * 4);
            rope_tail_layer_inplace(qt, nh, hd, DS4_N_ROT, pos, cs[c].il, false);
            rope_tail_layer_inplace(row, 1, hd, DS4_N_ROT, pos, cs[c].il, false);
            dsv4_fp8_kv_quantize_row_inplace_cpu(row, hd, DS4_N_ROT);
            kv_cache_push_raw(&cache, row);
            layer_attention_rows_one(heads + (size_t)t * nh * hd, &m, &layer, qt, cache.raw_kv, cache.n_raw);
        }
        case_begin("swa");
        p_u32("n_head", nh);
        p_u32("head_dim", hd);
        p_u32("cap", cap);
        p_u32("n_tokens", nt);
        p_u32("pos0", cs[c].pos0);
        p_u32("layer", cs[c].il);
        p_f32hex("q", q, (size_t)nt * nh * hd);
        p_f32hex("kv", kv, (size_t)nt * hd);
        p_f32hex("sinks", sinks, nh);
        p_f32hex("heads", heads, (size_t)nt * nh * hd);
        p_f32hex("rows", cache.raw_kv, (size_t)cache.n_raw * hd);
        case_end();
        free(q); free(kv); free(heads); free(cache.raw_kv);
    }
    family_end();
}

static void rand_state(float *kv, float *sc, size_t rows, size_t width, int neg_rows) {
    for (size_t r = 0; r < rows; r++) {
        int neg = neg_rows && rnd32() % 4 == 0;
        for (size_t j = 0; j < width; j++) {
            kv[r * width + j] = (float)rndn();
            sc[r * width + j] = (neg || (neg_rows && rnd32() % 16 == 0)) ? DS4_NEG_INF : (float)(rndn() * 3.0);
        }
    }
}

static void fam_compressor_state(void) {
    family_begin("compressor_state",
                 "compressor_pool_decode_state (ds4.c:14845), compressor_finish_prefill_state_cpu (14800)",
                 "mode 0 pool: head_dim 8, ratio, state_kv/state_score hex f32 (coff*ratio rows of "
                 "coff*head_dim), result: head_dim f32 bits (expf: tolerance). mode 1 finish_prefill: same "
                 "state and n_tokens, result_kv/result_score: the cleared state, exact");
    static const uint32_t ratios[] = {1, 2, 3, 4, 8};
    for (int ri = 0; ri < 5; ri++) {
        uint32_t ratio = ratios[ri], coff = ratio == 4 ? 2u : 1u, hd = 8, width = coff * hd;
        size_t rows = (size_t)coff * ratio, n = rows * width;
        for (int rep = 0; rep < 3; rep++) {
            float kv[16 * 16], sc[16 * 16], out[8];
            rand_state(kv, sc, rows, width, rep > 0);
            if (rep == 2 && ratio != 1) for (size_t i = 0; i < n; i++) sc[i] = DS4_NEG_INF;
            float kv0[16 * 16], sc0[16 * 16];
            memcpy(kv0, kv, n * 4);
            memcpy(sc0, sc, n * 4);
            compressor_pool_decode_state(out, kv, sc, hd, ratio);
            case_begin("pool");
            p_u32("mode", 0);
            p_u32("ratio", ratio);
            p_u32("head_dim", hd);
            p_f32hex("state_kv", kv0, n);
            p_f32hex("state_score", sc0, n);
            p_f32s("result", out, hd);
            case_end();
        }
        for (uint32_t nt = 0; nt < 10; nt++) {
            float kv[16 * 16], sc[16 * 16];
            rand_state(kv, sc, rows, width, 1);
            float kv0[16 * 16], sc0[16 * 16];
            memcpy(kv0, kv, n * 4);
            memcpy(sc0, sc, n * 4);
            compressor_finish_prefill_state_cpu(kv, sc, hd, ratio, nt);
            case_begin("finish_prefill");
            p_u32("mode", 1);
            p_u32("ratio", ratio);
            p_u32("head_dim", hd);
            p_u32("n_tokens", nt);
            p_f32hex("state_kv", kv0, n);
            p_f32hex("state_score", sc0, n);
            p_f32hex("result_kv", kv, n);
            p_f32hex("result_score", sc, n);
            case_end();
        }
    }
    family_end();
}

static void fam_compressor_decode(void) {
    family_begin("compressor_decode", "compressor_decode_one (ds4.c:14900) driven token by token, rows pushed with kv_cache_push_comp (14625)",
                 "ratio, head_dim (128), lane 0 attention (fp8 round trip) / 1 indexer (QAT), wkv_type/wgate_type "
                 "(0 f32, 1 f16, 8 Q8_0; both 8 takes the C's paired prequant path, else matvec_any), in_dim, "
                 "n_tokens from pos0 on fresh state, layer 2 (compressed RoPE constants). x: n_tokens*in_dim "
                 "(hex f32); wkv/wgate: hex weight bytes, coff*head_dim rows of in_dim; ape: ratio rows of "
                 "coff*head_dim f32; norm: head_dim f32. emitted: n_emit rows before the f16 push, cached: the "
                 "same rows after kv_cache_push_comp; state_kv/state_score at the end. expf/sincosf/log2f are libm");
    struct { uint32_t ratio, hd, lane, wt0, wt1, in, nt, pos0; } cs[] = {
        {1, 128, 0, 8, 8, 64, 9, 0},     {2, 128, 0, 8, 8, 64, 12, 0},    {2, 128, 0, 1, 1, 96, 11, 1},
        {2, 128, 1, 8, 1, 64, 9, 0},     {4, 128, 0, 8, 8, 64, 14, 0},    {4, 128, 1, 1, 1, 64, 13, 2},
        {1, 128, 1, 0, 0, 32, 6, 5},     {4, 128, 0, 0, 8, 64, 10, 3},    {2, 128, 0, 8, 8, 64, 30, 7},
        {4, 128, 1, 8, 8, 64, 12, 65530}, {4, 128, 0, 8, 8, 100, 9, 1},
    };
    for (size_t c = 0; c < sizeof(cs) / sizeof(cs[0]); c++) {
        uint32_t ratio = cs[c].ratio, hd = cs[c].hd, in = cs[c].in, nt = cs[c].nt;
        uint32_t coff = ratio == 4 ? 2u : 1u, width = coff * hd;
        g_ds4_shape = DS4_SHAPE_FLASH41;
        g_ds4_shape.n_head_dim = cs[c].lane == 0 ? hd : 192;
        set_layers_compressed(ratio);
        size_t wb0 = weight_bytes(cs[c].wt0, in, width), wb1 = weight_bytes(cs[c].wt1, in, width);
        arena a = {0};
        uint64_t o0 = arena_alloc(&a, wb0), o1 = arena_alloc(&a, wb1);
        uint64_t oa = arena_alloc(&a, (size_t)width * ratio * 4), on = arena_alloc(&a, (size_t)hd * 4);
        fill_weight(a.buf + o0, cs[c].wt0, in, width);
        fill_weight(a.buf + o1, cs[c].wt1, in, width);
        float *ape = (float *)(a.buf + oa), *norm = (float *)(a.buf + on);
        for (size_t i = 0; i < (size_t)width * ratio; i++) ape[i] = (float)(rndn() * 1.0);
        for (uint32_t i = 0; i < hd; i++) norm[i] = (float)(0.5 + rndu());
        ds4_model m = fake_model(a.buf, a.len);
        ds4_tensor tk, tg, ta, tn;
        fake_tensor(&tk, o0, wb0, cs[c].wt0, in, width);
        fake_tensor(&tg, o1, wb1, cs[c].wt1, in, width);
        fake_tensor(&ta, oa, (uint64_t)width * ratio * 4, 0, width, ratio);
        fake_tensor(&tn, on, (uint64_t)hd * 4, 0, hd, 1);
        size_t srows = (size_t)coff * ratio, sn = srows * width;
        float *skv = calloc(sn, 4), *ssc = malloc(sn * 4);
        for (size_t i = 0; i < sn; i++) ssc[i] = DS4_NEG_INF;
        float *x = malloc((size_t)nt * in * 4), *emit = malloc((size_t)nt * hd * 4);
        float *cached = calloc((size_t)nt * hd, 4);
        for (size_t i = 0; i < (size_t)nt * in; i++) x[i] = (float)(rndn() * 1.5);
        uint32_t n_emit = 0, n_cached = 0;
        for (uint32_t t = 0; t < nt; t++) {
            float out[512];
            if (compressor_decode_one(out, &m, &tk, &tg, &ta, &tn, x + (size_t)t * in, skv, ssc, hd,
                                      ratio, 2, cs[c].pos0 + t)) {
                memcpy(emit + (size_t)n_emit * hd, out, (size_t)hd * 4);
                n_emit++;
                kv_cache_push_comp(cached, &n_cached, nt, hd, out);
            }
        }
        case_begin("compressor");
        p_u32("ratio", ratio);
        p_u32("head_dim", hd);
        p_u32("lane", cs[c].lane);
        p_u32("wkv_type", cs[c].wt0);
        p_u32("wgate_type", cs[c].wt1);
        p_u32("in_dim", in);
        p_u32("n_tokens", nt);
        p_u32("pos0", cs[c].pos0);
        p_u32("n_emit", n_emit);
        p_f32hex("x", x, (size_t)nt * in);
        p_hex("wkv", a.buf + o0, wb0);
        p_hex("wgate", a.buf + o1, wb1);
        p_f32hex("ape", ape, (size_t)width * ratio);
        p_f32hex("norm", norm, hd);
        p_f32hex("emitted", emit, (size_t)n_emit * hd);
        p_f32hex("cached", cached, (size_t)n_cached * hd);
        p_f32hex("state_kv", skv, sn);
        p_f32hex("state_score", ssc, sn);
        case_end();
        free(a.buf); free(skv); free(ssc); free(x); free(emit); free(cached);
    }
    family_end();
}

static void fam_indexer(void) {
    family_begin("indexer_allowed", "indexer_allowed_decode_one (ds4.c:15329)",
                 "n_head, top_k (shape overrides; head_dim is 128), n_comp, q_type (indexer_attn_q_b: 0 f32, 1 f16, "
                 "8 Q8_0), proj_type (indexer_proj), qr_dim/cur_dim (input widths), pos, layer 2. cur/qr_norm: f32 "
                 "hex; q_b: hex bytes of n_head*128 rows of qr_dim; proj: hex bytes of n_head rows of cur_dim; "
                 "index_comp: n_comp*128 f32 hex; result: n_comp bytes, 0 or 1 (empty with null 1 when n_comp is 0). "
                 "Compared exactly");
    struct { uint32_t nh, tk, nc, qt, pt, qd, cd, pos; int tie; } cs[] = {
        {2, 3, 0, 8, 1, 64, 64, 10, 0},    {2, 8, 5, 8, 1, 64, 64, 10, 0},    {2, 3, 4, 8, 1, 64, 64, 10, 0},
        {2, 4, 4, 8, 1, 64, 64, 10, 0},    {2, 5, 30, 8, 1, 64, 64, 77, 0},   {2, 16, 60, 1, 1, 64, 64, 300, 0},
        {2, 7, 30, 8, 1, 64, 64, 5, 1},    {2, 10, 30, 8, 1, 64, 64, 90, 2},  {1, 1, 20, 8, 0, 64, 32, 1, 0},
        {2, 39, 40, 8, 1, 64, 64, 12345, 0}, {4, 32, 70, 0, 1, 64, 64, 70001, 0}, {2, 6, 24, 1, 8, 96, 64, 31, 0},
        {32, 512, 520, 8, 1, 32, 32, 40000, 0},
    };
    for (size_t c = 0; c < sizeof(cs) / sizeof(cs[0]); c++) {
        uint32_t nh = cs[c].nh, tk = cs[c].tk, nc = cs[c].nc, qd = cs[c].qd, cd = cs[c].cd;
        g_ds4_shape = DS4_SHAPE_FLASH41;
        g_ds4_shape.n_indexer_head = nh;
        g_ds4_shape.n_indexer_top_k = tk;
        set_layers_compressed(4);
        size_t qb = weight_bytes(cs[c].qt, qd, nh * 128), pb = weight_bytes(cs[c].pt, cd, nh);
        arena a = {0};
        uint64_t oq = arena_alloc(&a, qb), op = arena_alloc(&a, pb);
        fill_weight(a.buf + oq, cs[c].qt, qd, nh * 128);
        fill_weight(a.buf + op, cs[c].pt, cd, nh);
        ds4_model m = fake_model(a.buf, a.len);
        ds4_tensor tq, tp;
        fake_tensor(&tq, oq, qb, cs[c].qt, qd, (uint64_t)nh * 128);
        fake_tensor(&tp, op, pb, cs[c].pt, cd, nh);
        ds4_layer_weights layer;
        memset(&layer, 0, sizeof(layer));
        layer.indexer_attn_q_b = &tq;
        layer.indexer_proj = &tp;
        float *cur = malloc((size_t)cd * 4), *qr = malloc((size_t)qd * 4);
        float *comp = calloc((size_t)(nc ? nc : 1) * 128, 4);
        for (uint32_t i = 0; i < cd; i++) cur[i] = (float)(rndn() * 1.5);
        for (uint32_t i = 0; i < qd; i++) qr[i] = (float)(rndn() * 1.5);
        for (size_t i = 0; i < (size_t)nc * 128; i++) comp[i] = (float)rndn();
        if (cs[c].tie == 1) for (size_t i = 0; i < (size_t)nc * 128; i++) comp[i] = 0.0f;
        if (cs[c].tie == 2) for (uint32_t r = 3; r < nc; r++) memcpy(comp + (size_t)r * 128, comp + (size_t)(r % 3) * 128, 128 * 4);
        bool *allowed = indexer_allowed_decode_one(&m, &layer, cur, qr, comp, nc, 2, cs[c].pos);
        uint8_t *mask = calloc(nc ? nc : 1, 1);
        for (uint32_t i = 0; allowed && i < nc; i++) mask[i] = allowed[i] ? 1 : 0;
        case_begin("indexer");
        p_u32("n_head", nh);
        p_u32("top_k", tk);
        p_u32("n_comp", nc);
        p_u32("q_type", cs[c].qt);
        p_u32("proj_type", cs[c].pt);
        p_u32("qr_dim", qd);
        p_u32("cur_dim", cd);
        p_u32("pos", cs[c].pos);
        p_u32("null", allowed == NULL);
        p_f32hex("cur", cur, cd);
        p_f32hex("qr_norm", qr, qd);
        p_hex("q_b", a.buf + oq, qb);
        p_hex("proj", a.buf + op, pb);
        p_f32hex("index_comp", comp, (size_t)nc * 128);
        p_hex("result", mask, nc);
        case_end();
        free(allowed); free(mask); free(cur); free(qr); free(comp); free(a.buf);
    }
    family_end();
}

static void fam_mixed_attention(void) {
    family_begin("mixed_attention", "layer_attention_mixed_one (ds4.c:15086)",
                 "n_head, head_dim (shape overrides), n_raw raw rows then n_comp compressed rows, mask: "
                 "0 none (NULL), 1 random, 2 all false, 3 all true, 4 one true. q: n_head*head_dim (NOT "
                 "pre-scaled); raw/comp: f32 hex; sinks: n_head f32 hex; allowed: n_comp bytes; result: "
                 "n_head*head_dim f32 bits (expf: tolerance). n_total over 512 takes the C's heap score path");
    struct { uint32_t nh, hd, nr, nc; int mask; double sink; } cs[] = {
        {4, 128, 1, 0, 0, 1.0},   {4, 128, 5, 3, 0, 1.0},  {2, 128, 128, 10, 1, 1.0},
        {2, 192, 20, 7, 1, 1.0},  {2, 128, 9, 6, 2, 1.0},  {2, 128, 9, 6, 3, 1.0},
        {3, 64, 33, 40, 1, 1.0},  {1, 16, 4, 600, 1, 1.0}, {2, 512, 4, 5, 4, 1.0},
        {4, 128, 3, 12, 1, 40.0}, {4, 128, 6, 9, 1, -50.0}, {1, 128, 0, 4, 3, 1.0},
    };
    for (size_t c = 0; c < sizeof(cs) / sizeof(cs[0]); c++) {
        uint32_t nh = cs[c].nh, hd = cs[c].hd, nr = cs[c].nr, nc = cs[c].nc;
        g_ds4_shape = DS4_SHAPE_FLASH41;
        g_ds4_shape.n_head = nh;
        g_ds4_shape.n_head_dim = hd;
        float *q = malloc((size_t)nh * hd * 4), *raw = malloc((size_t)(nr ? nr : 1) * hd * 4);
        float *comp = malloc((size_t)(nc ? nc : 1) * hd * 4), *out = malloc((size_t)nh * hd * 4), sinks[4];
        bool *allowed = malloc(nc ? nc : 1);
        uint8_t *mask = malloc(nc ? nc : 1);
        for (size_t i = 0; i < (size_t)nh * hd; i++) q[i] = (float)(rndn() * 1.2);
        for (size_t i = 0; i < (size_t)nr * hd; i++) raw[i] = (float)rndn();
        for (size_t i = 0; i < (size_t)nc * hd; i++) comp[i] = (float)rndn();
        for (uint32_t h = 0; h < nh; h++) sinks[h] = (float)(rndn() * cs[c].sink);
        for (uint32_t i = 0; i < nc; i++) {
            bool v = cs[c].mask == 1 ? (rnd32() % 2) == 0 : cs[c].mask == 3 ? true : cs[c].mask == 4 ? i == nc / 2 : false;
            allowed[i] = v;
            mask[i] = v ? 1 : 0;
        }
        ds4_model m = fake_model((uint8_t *)sinks, sizeof(sinks));
        ds4_tensor ts;
        fake_tensor(&ts, 0, (uint64_t)nh * 4, 0, nh, 1);
        ds4_layer_weights layer;
        memset(&layer, 0, sizeof(layer));
        layer.attn_sinks = &ts;
        layer_attention_mixed_one(out, &m, &layer, q, raw, nr, comp, nc, cs[c].mask == 0 ? NULL : allowed);
        case_begin("mixed");
        p_u32("n_head", nh);
        p_u32("head_dim", hd);
        p_u32("n_raw", nr);
        p_u32("n_comp", nc);
        p_u32("mask", (uint32_t)cs[c].mask);
        p_f32hex("q", q, (size_t)nh * hd);
        p_f32hex("raw", raw, (size_t)nr * hd);
        p_f32hex("comp", comp, (size_t)nc * hd);
        p_f32hex("sinks", sinks, nh);
        p_hex("allowed", mask, nc);
        p_f32s("result", out, (size_t)nh * hd);
        case_end();
        free(q); free(raw); free(comp); free(out); free(allowed); free(mask);
    }
    family_end();
}

int main(void) {
    /* The engine runs this at startup (ds4.c:2190); the Q8_K variant of the
     * IQ2_XXS dot reads the table without initialising it. */
    pthread_once(&iq2xxs_signed_grid_once, iq2xxs_signed_grid_init);
    fputs("{\"seed\":\"0x9E3779B97F4A7C15\",\"generator\":\"tools/ds4-kernel-oracle\","
          "\"policy\":\"scalar C branches (NEON undefined), -O2 -ffp-contract=off\","
          "\"families\":{", stdout);
    fam_f16_to_f32();
    fam_q8_0_quantize();
    fam_q8_k_quantize();
    fam_q8_0_dot();
    fam_q2_k_dot();
    fam_q2_k_value();
    fam_iq2_xxs_q8k();
    fam_iq2_xxs_f32();
    fam_f16_dot();
    fam_rms_norm();
    fam_sigmoid_stable();
    fam_hc_split();
    fam_hc_sum_post();
    fam_rope();
    fam_attention_rows();
    fam_grouped_out();
    fam_swiglu_shared_ffn();
    fam_f32_to_f16();
    fam_kv_quant();
    fam_swa_decode();
    fam_compressor_state();
    fam_compressor_decode();
    fam_indexer();
    fam_mixed_attention();
    fputs("\n}}\n", stdout);
    return 0;
}
