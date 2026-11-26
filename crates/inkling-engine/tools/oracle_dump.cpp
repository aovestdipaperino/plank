// Copyright (c) 2023-2026 The ggml authors (llama.cpp, MIT License; the full
// text is in THIRD-PARTY-NOTICES.md). This file is derived from llama.cpp's
// examples/eval-callback/eval-callback.cpp.
//
// Dumps layer-0 activations of a llama.cpp model for a fixed 16-token prompt.
// Derived from examples/eval-callback/eval-callback.cpp: same model load,
// context creation with cb_eval, tokenize and decode; only the callback and
// the output differ.
//
// Usage: oracle_dump <model.gguf> <outdir>   (LLAMA_COMMIT names the checkout)
//        ORACLE_DEBUG_NAMES=1 prints every tensor name seen and writes nothing.
//        ORACLE_FULL_LOUT=1 writes every slot's l_out for all 16 tokens
//        (`l_out-N.f32` instead of `.last`; the l_out files alone are about
//        7 MB, the whole directory about 9 MB) and every slot's
//        `ffn_moe_topk-N` (8 expert ids per token, stored as f32): the
//        depth-forced fixtures of `tests/forward_oracle.rs`, kept out of the
//        repository.

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <clocale>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

static const char * PROMPT = "The capital of France is Paris. The capital of Italy is Rome. The capital";
static const size_t N_TOKENS = 16;

struct dump_state {
    std::string outdir;
    std::string tmpdir;  // outdir/.tmp: everything is written here, then renamed into place
    bool debug = false;
    // graph node name -> fixture key (the file name)
    std::map<std::string, std::string> wanted;
    // fixture key -> fixture key it is the same node as
    std::map<std::string, std::string> aliases;
    std::map<std::string, std::vector<int64_t>> dims;  // seen and written
    std::set<std::string> seen;
    std::string failure;
};

static float elem_to_float(const uint8_t * p, ggml_type type) {
    if (type == GGML_TYPE_F32) {
        float v;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }
    if (type == GGML_TYPE_I32) {
        int32_t v;
        std::memcpy(&v, p, sizeof(v));
        return (float) v;
    }
    const ggml_type_traits * tr = ggml_get_type_traits(type);
    if (tr == nullptr || tr->to_float == nullptr) {
        std::fprintf(stderr, "no to_float for type %s\n", ggml_type_name(type));
        std::exit(1);
    }
    float v = 0.0f;
    tr->to_float(p, &v, 1);
    return v;
}

static bool dump_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<dump_state *>(user_data);
    const std::string name = t->name;
    if (st->debug) {
        if (ask && st->seen.insert(name).second) {
            std::fprintf(stderr, "tensor %s type=%s ne=[%lld,%lld,%lld,%lld]\n", name.c_str(),
                         ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1],
                         (long long) t->ne[2], (long long) t->ne[3]);
        }
        return ask ? false : true;
    }
    const auto wit = st->wanted.find(name);
    if (wit == st->wanted.end()) {
        return ask ? false : true;
    }
    const std::string key = wit->second;
    if (ask) {
        return true;
    }
    if (st->dims.count(key)) {
        return true;  // keep the first occurrence only
    }

    if (ggml_is_quantized(t->type)) {
        st->failure = name + ": quantized activation not supported";
        return true;
    }
    const int n_dims = ggml_n_dims(t);
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());

    // Gather in ggml memory order (ne0 fastest), honouring strides.
    std::vector<float> out;
    out.reserve(ggml_nelements(t));
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++) {
                for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
                    const size_t off = i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1] + i0 * t->nb[0];
                    out.push_back(elem_to_float(raw.data() + off, t->type));
                }
            }
        }
    }

    std::vector<int64_t> dims(t->ne, t->ne + n_dims);
    if (name == "result_output" && n_dims == 2 && t->ne[1] > 1) {
        // Only the last token's row: the full logits are 12.8 MB.
        out.erase(out.begin(), out.end() - t->ne[0]);
        dims = { t->ne[0] };
    }

    if (key.size() > 5 && key.compare(key.size() - 5, 5, ".last") == 0) {
        // keep only the last token: the outermost dim is the token axis
        const int64_t n_tok = t->ne[n_dims - 1];
        const size_t row = out.size() / (size_t) n_tok;
        out.erase(out.begin(), out.end() - (std::ptrdiff_t) row);
        dims.pop_back();
    }

    std::ofstream f(st->tmpdir + "/" + key + ".f32", std::ios::binary);
    f.write(reinterpret_cast<const char *>(out.data()), out.size() * sizeof(float));
    if (!f) {
        st->failure = name + ": write failed";
        return true;
    }
    st->dims[key] = dims;
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <outdir>\n", argv[0]);
        return 2;
    }

    dump_state st;
    st.outdir = argv[2];
    st.tmpdir = st.outdir + "/.tmp";
    const char * commit = std::getenv("LLAMA_COMMIT");
    if (commit == nullptr || *commit == '\0') {
        std::fprintf(stderr, "LLAMA_COMMIT must name the llama.cpp commit\n");
        return 1;
    }
    st.debug = std::getenv("ORACLE_DEBUG_NAMES") != nullptr;
    // llama.cpp's inkling2 graph (46f4da2) names these nodes differently from the
    // requested set, established from the graph source and a name listing:
    //  - the token embedding rows are the node "embd" (the node "inp_embd" is the
    //    unused raw-embedding input leaf); "norm" is that output after tok_norm;
    //  - layer 0 starts a residual block, so cb(cur, "attn_out", 0) is renamed
    //    "ffn_inp-0" on the same tensor: attn_out-0 is an alias of ffn_inp-0.
    st.wanted = { {"embd", "inp_embd"}, {"norm", "tok_norm_out"},
                  {"Qcur-0", "Qcur-0"}, {"Kcur-0", "Kcur-0"}, {"Vcur-0", "Vcur-0"},
                  {"Rcur-0", "Rcur-0"}, {"kq_b-0", "kq_b-0"}, {"ffn_inp-0", "ffn_inp-0"},
                  {"ffn_out-0", "ffn_out-0"}, {"l_out-0", "l_out-0"},
                  {"result_output", "result_output"} };
    // Spec B: the last prompt token's row of every slot's l_out (slot 0 keeps
    // its full tensor above), and Q/K/V/R of one full-attention slot (5) and
    // Q/K/V of one message slot (24: pass 1 over layer 6), so a final-logits
    // mismatch can be localised to a slot.
    const bool full_lout = std::getenv("ORACLE_FULL_LOUT") != nullptr;
    for (int il = 1; il < 48; ++il) {
        const std::string n = "l_out-" + std::to_string(il);
        st.wanted[n] = full_lout ? n : n + ".last";
    }
    if (full_lout) {
        // The routed experts of every token (ids 0..255, exact in f32): the
        // depth-forced test checks its router flips against these.
        for (int il = 0; il < 48; ++il) {
            const std::string n = "ffn_moe_topk-" + std::to_string(il);
            st.wanted[n] = n;
        }
    }
    for (const char * n : {"Qcur-5", "Kcur-5", "Vcur-5", "Rcur-5", "Qcur-24", "Kcur-24", "Vcur-24"}) {
        st.wanted[n] = std::string(n) + ".last";
    }
    st.aliases = { {"attn_out-0", "ffn_inp-0"} };

    if (!st.debug) {
        std::error_code ec;
        std::filesystem::remove_all(st.tmpdir, ec);
        std::filesystem::create_directories(st.tmpdir, ec);
        if (ec) {
            std::fprintf(stderr, "cannot create %s: %s\n", st.tmpdir.c_str(), ec.message().c_str());
            return 1;
        }
    }

    common_init();

    common_params params;
    params.model.path = argv[1];
    params.prompt = PROMPT;
    params.n_gpu_layers = 0;            // CPU only: no Metal reduced-precision paths
    params.devices.push_back(nullptr);  // no offload devices
    params.no_op_offload = true;
    params.fit_params = false;
    params.n_ctx = 512;
    params.warmup = false;
    params.cpuparams.n_threads = common_cpu_get_num_math();
    params.cpuparams_batch.n_threads = common_cpu_get_num_math();
    params.cb_eval = dump_cb;
    params.cb_eval_user_data = &st;

    llama_backend_init();
    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx = llama_init->context();
    if (model == nullptr || ctx == nullptr) {
        std::fprintf(stderr, "failed to init\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, /*add_special=*/true, true);
    std::fprintf(stderr, "token count = %zu\n", tokens.size());
    if (tokens.size() != N_TOKENS) {
        std::fprintf(stderr, "expected %zu tokens, got %zu\n", N_TOKENS, tokens.size());
        return 1;
    }

    common_batch batch = common_batch_get_one(ctx, tokens);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        std::fprintf(stderr, "failed to eval\n");
        return 1;
    }
    if (st.debug) {
        return 0;
    }
    if (!st.failure.empty()) {
        std::fprintf(stderr, "dump failed: %s\n", st.failure.c_str());
        return 1;
    }
    for (const auto & w : st.wanted) {
        if (!st.dims.count(w.second)) {
            std::fprintf(stderr, "wanted tensor %s (node %s) was not seen during the decode\n",
                         w.second.c_str(), w.first.c_str());
            return 1;
        }
    }
    {
        auto piece = [&](llama_token id) {
            char buf[256];
            const int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
            return std::string(buf, n > 0 ? n : 0);
        };
        std::fprintf(stderr, "tokens:");
        for (auto id : tokens) {
            std::fprintf(stderr, " %d=[%s]", id, piece(id).c_str());
        }
        std::ifstream lf(st.tmpdir + "/result_output.f32", std::ios::binary);
        std::vector<float> lg(st.dims["result_output"][0]);
        lf.read(reinterpret_cast<char *>(lg.data()), lg.size() * sizeof(float));
        size_t best = 0;
        for (size_t i = 1; i < lg.size(); i++) {
            if (lg[i] > lg[best]) {
                best = i;
            }
        }
        std::fprintf(stderr, "\nargmax token %zu = [%s] logit %f\n", best, piece((llama_token) best).c_str(), lg[best]);
    }
    for (const auto & a : st.aliases) {
        if (!st.dims.count(a.second)) {
            std::fprintf(stderr, "alias %s targets unseen tensor %s\n", a.first.c_str(), a.second.c_str());
            return 1;
        }
        st.dims[a.first] = st.dims[a.second];
    }

    // Per-tensor notes recorded in the manifest (readers ignore unknown keys).
    const std::map<std::string, std::string> notes = {
        {"attn_out-0", "layer 0 has no residual add, so attn_out-0 and ffn_inp-0 are the same tensor"},
        {"kq_b-0", "layout [kv_cells_padded=256, tokens=16, heads=24], ne0 fastest. Only the first 16 kv cells are live. "
                   "The other 240 cells are padding: for each (token, head) they all hold one constant value (neither zero nor -inf), "
                   "the same value the causally masked cells of that row hold, so consumers must slice the first 16 kv entries."},
    };
    const std::string mpath = st.tmpdir + "/manifest.json.tmp";
    std::ofstream m(mpath);
    m << "{\n  \"llama_cpp_commit\": \"" << commit << "\",\n";
    std::string mp = argv[1];
    m << "  \"model\": \"" << mp.substr(mp.find_last_of('/') + 1) << "\",\n";
    m << "  \"prompt\": \"" << PROMPT << "\",\n  \"tokens\": [";
    for (size_t i = 0; i < tokens.size(); i++) {
        m << (i ? ", " : "") << tokens[i];
    }
    m << "],\n  \"tensors\": {\n";
    size_t k = 0;
    for (const auto & kv : st.dims) {
        const auto al = st.aliases.find(kv.first);
        const std::string & file = al == st.aliases.end() ? kv.first : al->second;
        m << "    \"" << kv.first << "\": {\"file\": \"" << file << ".f32\", \"dims\": [";
        for (size_t i = 0; i < kv.second.size(); i++) {
            m << (i ? ", " : "") << kv.second[i];
        }
        m << "]";
        if (al != st.aliases.end()) {
            m << ", \"alias_of\": \"" << al->second << "\"";
        }
        const auto nt = notes.find(kv.first);
        if (nt != notes.end()) {
            m << ", \"note\": \"" << nt->second << "\"";
        }
        m << "}" << (++k < st.dims.size() ? "," : "") << "\n";
    }
    m << "  }\n}\n";
    m.close();
    if (!m) {
        std::fprintf(stderr, "manifest write failed\n");
        return 1;
    }

    // Publish: blobs first, the manifest last, so a failure part-way never
    // leaves a manifest that points at a mix of old and new blobs.
    try {
        namespace fs = std::filesystem;
        for (const auto & kv : st.dims) {
            if (st.aliases.count(kv.first)) {
                continue;
            }
            fs::rename(st.tmpdir + "/" + kv.first + ".f32", st.outdir + "/" + kv.first + ".f32");
        }
        fs::rename(mpath, st.outdir + "/manifest.json");
        fs::remove_all(st.tmpdir);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "publish failed: %s\n", e.what());
        return 1;
    }

    llama_backend_free();
    return 0;
}
