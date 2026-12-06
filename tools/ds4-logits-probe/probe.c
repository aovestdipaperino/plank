/*
 * Per-layer probe of the C's V4.1 decode graph, for debugging ds4-engine's
 * Rust forward pass.  Includes ds4.c in one translation unit so the graph's
 * static functions are reachable, opens the model on Metal with SSD
 * streaming, and runs `ds41_graph_step` one token at a time, split at the
 * attention/MoE boundary of every layer so the intermediate tensors can be
 * read back.  The split only adds command-buffer boundaries the step already
 * has between layers (tp_world 1 drains after every layer), so the numbers
 * are the production ones.
 *
 * Usage: probe <model.gguf> <out-dir> <case> <token>...
 * Writes <out-dir>/c-<case>-<pos>.bin per position: for each layer
 *   block_attn[n_embd] after_attn[n_hc*n_embd] ffn_norm[n_embd]
 *   block_moe[n_embd] residual[n_hc*n_embd] selected[6] (int32) weights[6]
 *   qr[n_lora_q] kv[head_dim] latent[head_dim] heads[n_head*head_dim]
 *   low[n_out_group*n_lora_o]
 * (latent is the last compressed row written, stale on layers that publish
 * none)
 * then the logits[n_vocab].  Run with the cwd at refs/ds4 (kernel sources).
 */
#include "../../refs/ds4/ds4.c"

static bool dump(FILE *f, ds4_gpu_tensor *t, uint64_t n) {
    float *buf = xmalloc((size_t)n * sizeof(float));
    bool ok = ds4_gpu_tensor_read(t, 0, buf, n * sizeof(float)) != 0 &&
              fwrite(buf, sizeof(float), (size_t)n, f) == (size_t)n;
    free(buf);
    return ok;
}

/* ds41_graph_step without TP, imatrix, DSpark or images, with dumps. */
static bool probe_step(ds41_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                       int token, float *logits, FILE *f) {
    uint32_t ids[2][DS4_ENGRAM_COLS];
    ds4_engram_history next_history = g->history;
    if (!ds41_hash_tokens(g, &next_history, &token, 1, &ids[0][0])) return false;
    for (uint32_t i = 0; i < 2; i++)
        if (!ds4_engram_read_batch(&g->table[i], ids[i], 1, DS4_ENGRAM_COLS, g->rows[i]))
            return false;
    const float initial_pre[] = {1, 0, 0, 0};
    bool ok = ds4_gpu_tensor_write(g->pre, 0, initial_pre, sizeof(initial_pre)) &&
        ds4_gpu_begin_commands() && ds41_embed(g, m, w, g->residual, g->x, token, g->pos);
    for (uint32_t il = 0; ok && il < DS4_N_LAYER; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        if (ds41_engram_layer(il)) {
            const uint32_t i = il == 1 ? 0 : 1;
            ok = ds4_gpu_tensor_write(g->engram_rows, 0, g->rows[i], sizeof(g->rows[i]));
        }
        ok = ok && ds41_graph_before_moe(g, m, l, il) && ds4_gpu_end_commands();
        ok = ok && dump(f, g->block, DS4_N_EMBD) &&
             dump(f, g->after_attn, (uint64_t)DS4_N_HC * DS4_N_EMBD) &&
             dump(f, g->norm, DS4_N_EMBD) && ds4_gpu_begin_commands();
        ok = ok && ds41_moe(g, m, l, il, (uint32_t)token) && ds41_graph_after_moe(g) &&
             ds4_gpu_end_commands();
        ok = ok && dump(f, g->block, DS4_N_EMBD) &&
             dump(f, g->residual, (uint64_t)DS4_N_HC * DS4_N_EMBD) &&
             dump(f, g->selected, DS4_N_EXPERT_USED) &&
             dump(f, g->route_weights, DS4_N_EXPERT_USED) &&
             dump(f, g->qr, DS4_N_LORA_Q) && dump(f, g->kv, DS4_N_HEAD_DIM) &&
             dump(f, g->latent, DS4_N_HEAD_DIM) &&
             dump(f, g->heads, (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM) &&
             dump(f, g->low, (uint64_t)DS4_N_OUT_GROUP * DS4_N_LORA_O);
        if (ok && il + 1u < DS4_N_LAYER) ok = ds4_gpu_begin_commands() != 0;
        if (!ok) fprintf(stderr, "probe: layer %u failed at position %u\n", il, g->pos);
    }
    if (ok) ok = ds41_graph_logits(g, m, w, logits);
    if (ok) ok = fwrite(logits, sizeof(float), DS4_N_VOCAB, f) == DS4_N_VOCAB;
    if (!ok) return false;
    g->history = next_history;
    g->pos++;
    return true;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: probe <model.gguf> <out-dir> <case> <token>...\n");
        return 2;
    }
    ds4_engine_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.model_path = argv[1];
    opt.backend = DS4_BACKEND_METAL;
    opt.context_size = 512;
    opt.placement_ctx_hint = 512;
    opt.power_percent = 100;
    opt.ssd_streaming = true;
    ds4_engine *e = NULL;
    if (ds4_engine_open(&e, &opt) != 0 || !e) return 1;
    ds4_session *s = NULL;
    if (ds4_session_create(&s, e, 512) != 0 || !s) return 1;
    ds41_gpu_graph *g = &s->ds41_graph;
    ds41_graph_reset(g);
    float *logits = xmalloc((size_t)DS4_N_VOCAB * sizeof(float));
    for (int i = 4; i < argc; i++) {
        char path[4096];
        snprintf(path, sizeof(path), "%s/c-%s-%d.bin", argv[2], argv[3], i - 4);
        FILE *f = fopen(path, "wb");
        if (!f || !probe_step(g, &e->model, &e->weights, atoi(argv[i]), logits, f)) {
            fprintf(stderr, "probe: position %d failed\n", i - 4);
            return 1;
        }
        fclose(f);
        int best = 0;
        for (int v = 1; v < (int)DS4_N_VOCAB; v++) if (logits[v] > logits[best]) best = v;
        fprintf(stderr, "probe: case %s pos %d token %s argmax %d (%.4f)\n",
                argv[3], i - 4, argv[i], best, logits[best]);
    }
    free(logits);
    ds4_session_free(s);
    ds4_engine_close(e);
    return 0;
}
