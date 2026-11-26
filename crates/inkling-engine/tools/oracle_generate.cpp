// Copyright (c) 2023-2026 The ggml authors (llama.cpp, MIT License; the full
// text is in THIRD-PARTY-NOTICES.md). This file is derived from llama.cpp's
// examples/eval-callback/eval-callback.cpp, by way of oracle_dump.cpp: same
// model load, context creation, tokenize and decode.
//
// Greedy-decodes 64 tokens after the fixed 16-token prompt on the CPU and
// writes, per step, the chosen token, the top 32 (id, logit) pairs and the
// top-1 minus top-2 margin, as JSON.
//
// Usage: oracle_generate <model.gguf> <out.json>   (LLAMA_COMMIT names the checkout)

#include "arg.h"
#include "common.h"
#include "llama.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

static const char * PROMPT = "The capital of France is Paris. The capital of Italy is Rome. The capital";
static const size_t N_PROMPT = 16;
static const int N_GEN = 64;
static const int TOP = 32;

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <out.json>\n", argv[0]);
        return 2;
    }
    const char * commit = std::getenv("LLAMA_COMMIT");
    if (commit == nullptr || *commit == '\0') {
        std::fprintf(stderr, "LLAMA_COMMIT must name the llama.cpp commit\n");
        return 1;
    }
    common_init();
    common_params params;
    params.model.path = argv[1];
    params.prompt = PROMPT;
    params.n_gpu_layers = 0;
    params.devices.push_back(nullptr);
    params.no_op_offload = true;
    params.fit_params = false;
    params.n_ctx = 512;
    params.warmup = false;
    params.cpuparams.n_threads = common_cpu_get_num_math();
    params.cpuparams_batch.n_threads = common_cpu_get_num_math();

    llama_backend_init();
    auto init = common_init_from_params(params);
    auto * model = init->model();
    auto * ctx = init->context();
    if (model == nullptr || ctx == nullptr) {
        std::fprintf(stderr, "failed to init\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> prompt = common_tokenize(ctx, params.prompt, true, true);
    if (prompt.size() != N_PROMPT) {
        std::fprintf(stderr, "expected %zu prompt tokens, got %zu\n", N_PROMPT, prompt.size());
        return 1;
    }
    {
        common_batch b = common_batch_get_one(ctx, prompt);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) {
            std::fprintf(stderr, "prompt decode failed\n");
            return 1;
        }
    }
    std::vector<llama_token> gen;
    std::vector<std::vector<std::pair<int, float>>> tops;
    std::vector<float> margins;
    std::vector<int> order(n_vocab);
    for (int s = 0; s < N_GEN; ++s) {
        const float * lg = llama_get_logits_ith(ctx, -1);
        std::iota(order.begin(), order.end(), 0);
        // ties break toward the lower id, as an argmax scan does
        std::partial_sort(order.begin(), order.begin() + TOP, order.end(),
                          [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
        std::vector<std::pair<int, float>> top;
        for (int i = 0; i < TOP; ++i) {
            top.emplace_back(order[i], lg[order[i]]);
        }
        const llama_token tok = order[0];
        gen.push_back(tok);
        tops.push_back(top);
        margins.push_back(lg[order[0]] - lg[order[1]]);
        std::vector<llama_token> one = {tok};
        common_batch b = common_batch_get_one(ctx, one);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) {
            std::fprintf(stderr, "decode failed at step %d\n", s);
            return 1;
        }
    }
    const std::string tmp = std::string(argv[2]) + ".tmp";
    {
        std::ofstream o(tmp);
        std::string mp = argv[1];
        o << "{\n  \"llama_cpp_commit\": \"" << commit << "\",\n";
        o << "  \"model\": \"" << mp.substr(mp.find_last_of('/') + 1) << "\",\n";
        o << "  \"prompt_tokens\": [";
        for (size_t i = 0; i < prompt.size(); ++i) {
            o << (i ? ", " : "") << prompt[i];
        }
        o << "],\n  \"generated\": [";
        for (size_t i = 0; i < gen.size(); ++i) {
            o << (i ? ", " : "") << gen[i];
        }
        o << "],\n  \"steps\": [\n";
        char buf[64];
        for (size_t s = 0; s < tops.size(); ++s) {
            o << "    {\"top\": [";
            for (size_t i = 0; i < tops[s].size(); ++i) {
                std::snprintf(buf, sizeof(buf), "%.9g", tops[s][i].second);
                o << (i ? ", " : "") << "[" << tops[s][i].first << ", " << buf << "]";
            }
            std::snprintf(buf, sizeof(buf), "%.9g", margins[s]);
            o << "], \"margin\": " << buf << "}" << (s + 1 < tops.size() ? "," : "") << "\n";
        }
        o << "  ]\n}\n";
        if (!o) {
            std::fprintf(stderr, "write failed\n");
            return 1;
        }
    }
    std::rename(tmp.c_str(), argv[2]);
    std::string text;
    for (auto t : gen) {
        char p[256];
        const int n = llama_token_to_piece(vocab, t, p, sizeof(p), 0, true);
        text.append(p, n > 0 ? n : 0);
    }
    std::fprintf(stderr, "generated: %s\n", text.c_str());
    llama_backend_free();
    return 0;
}
