# NemoChonk (Mistral 5)

NemoChonk is Mistral's hybrid model family. The one plank targets first is the
Nano preview, a 95B-parameter mixture of experts with about 7B parameters
active per token, shipped by ggml-org as `NemoChonk-Nano-95B-A7B-Preview-GGUF`.
On a 128 GiB machine the MXFP4 main file (53,382,640,032 bytes) plus its MTP
sidecar sit under `~/.plank/models/nemochonk/`; the 422B Flash variant does
not fit. The reference implementation is llama.cpp at commit 50e24fd
(`src/models/nemochonk.cpp`), and every module under
`crates/qwen4-engine/src/nemochonk/` cites the function it follows, the way
the Qwen4 code cites `ds4.c`.

This document describes the CPU reference that exists today. It is the
foundation for a Metal engine and for wiring the family into plank, neither of
which is done yet.

## Block layout

The trunk has 40 blocks. Each block has a token mixer and, usually, a
feed-forward half. Eight blocks mix with multi-query attention and the other
32 with a gated delta net (GDN). Eight of the GDN blocks have no feed-forward
half at all; the rest carry either a dense `relu^2` FFN or the latent mixture
of experts. The header decides which is which: a block whose
`attention.head_count_kv` is 0 is a GDN block, a value of 1 is attention, and
`Config` (`config.rs`) turns the per-block arrays into a `Mixer` and an `Ffn`
for every layer, refusing a header that does not fit (more than one KV head, a
state size other than 128, a convolution kernel other than 4, a stream count
other than 3, a softmax router, and so on). Refusing early matters because the
forward pass hard-codes those shapes.

## What differs from Qwen4

Four things separate NemoChonk from the Qwen4 trunk, and together they are why
this is a new module tree and not a variant of the old one.

The residual path is a set of three hyper-connection streams with static
weights. The embedding is copied into all three streams, and a block never
adds its output to a single residual vector. Instead it reads a mixture of the
streams (`hc_read`: a weighted sum over the streams, then an RMS norm), runs
the mixer on that, and writes the result back with `hc_write`, where each
stream becomes a mix of the old streams plus a per-stream multiple of the
update. The mixing weights are tensors in the file, not computed from the
input, which is what static means here.

The GDN mixer is a Householder gated delta net. Each token carries one query
and three key, value and beta triples (the Householder count). They run as
three kernel sub-steps: the decay applies on the first sub-step only, and only
the last sub-step's read of the state is kept. A short causal convolution of
width 4 sits in front, and the log-decay is clamped to the header's
`ssm.decay_min` when that is negative.

The attention mixer is NoPE multi-query attention: one KV head, no RoPE, no
q/k norm, no gate, no softcap, and a scale of `1/sqrt(head_dim)`. A lightning
indexer sits beside it, with a LayerNorm (weight and bias) on the indexer key,
whose job is to pick the top 2048 positions once the context outgrows that.

The feed-forward half is a latent MoE with `relu^2` experts: the routed input
is projected down to a latent width, run through the experts with sigmoid
gating and normalised top-k weights, and projected back up. The routed path
has its own hyper-connection read (`hc_moe_read`, with `ffn_pre_exp_norm`)
that happens before the mixer writes back, so the experts see the streams as
they were at the start of the block, while the shared FFN read happens after
the mixer's write.

```mermaid
flowchart TD
    S["3 streams (before)"] --> AR["attn read: weighted sum + RMS norm"]
    S --> MR["moe read: weighted sum + RMS norm (MoE blocks only)"]
    AR --> MX["mixer: GDN or MQA attention"]
    MX --> AW["attn write: mix streams + add update"]
    S --> AW
    AW --> S2["3 streams (after mixer)"]
    S2 --> FR["ffn read: weighted sum + RMS norm"]
    FR --> FF["FFN: dense relu^2 or latent MoE"]
    MR -.-> FF
    FF --> FW["ffn write: mix streams + add update"]
    S2 --> FW
    FW --> S3["3 streams (block output)"]
```

A GDN block without an FFN stops after the first write. After the last block a
final read (`hc_head_read`, `output_norm`) collapses the streams into the
hidden state and `output` maps it to logits.

## MXFP4

The expert and most dense weights are MXFP4 (GGML type 39): blocks of 32
values in 17 bytes, one E8M0 exponent byte followed by 16 bytes of nibble
codes, the low nibbles being elements 0 to 15 and the high nibbles 16 to 31.
The codebook in `src/quant/mxfp4.rs` holds doubled E2M1 values (0, 1, 2, 3, 4,
6, 8, 12 and their negatives) and the scale is `ggml_e8m0_to_fp32_half(e)`,
that is `2^(e-128)`, so scale times code equals the OCP value. The row dot is
accumulated in f64 and rounded once, to stay close to llama.cpp's CPU kernel.

## Tokenizer and chat format

The vocabulary uses the `tekken-num3` pre-tokenizer
(`src/tokenizer/pretok_tekken.rs`): a word rule with case-aware
alternation, digits grouped in threes from the right, and the usual
punctuation and whitespace rules. Merging follows llama.cpp's
`ignore_merges`: a piece that is already a single token is emitted whole,
without running BPE on it. Both are pinned by `tests/nemochonk_tokenizer_parity.rs`
against ids recorded from `llama-tokenize`.

The chat renderer (`nemochonk/chat.rs`) reproduces the GGUF's embedded
`mistralai-NemoChonk.jinja` natively and excludes the BOS, which the caller
prepends. Runs of one role are grouped as the template groups them: user
messages share one `[INST]..[/INST]` pair, an assistant run closes with a
single `</s>`, and a run of tool results is emitted once. Reasoning renders as
`[THINK]..[/THINK]` and the `reasoning_effort` setting (low, high, max) goes
into `[MODEL_SETTINGS]`. Two limits: tool results are rendered in call order
(the types carry no call ids, so the caller must supply them in that order,
which plank's dispatcher does), and the template's assistant `prefix`
continuation is not supported.

## Fixtures and how to regenerate them

The tests compare against files recorded from llama.cpp, kept in
`crates/qwen4-engine/tests/fixtures/nemochonk/`: `tokenizer.json`,
`chat-cases.json` (the inputs) with `chat.json` (the rendered prompts),
`logits.json` (top-20 logprobs for three prompts) and `layer_sums.json` (per
block output sums, for triage only). `tools/nemochonk_fixtures.sh
tokenizer|chat|logits|all` regenerates them. It needs a built llama.cpp (the
`LLAMA` variable, default `~/Code/llama.cpp`) and the model (`NEMOCHONK_GGUF`,
else the default path above), starts a `llama-server` on port 8091 for the
chat and logits cases, and writes each file only after every case succeeded.
Review the diff of a regenerated fixture before committing it.

Tests that need the model print `skipped: no NemoChonk GGUF` and return when it
is absent, so `cargo test` stays runnable anywhere.

## The CPU reference: results and limits

The forward pass (`forward.rs`) runs one token at a time on the CPU. Weights
load lazily, one `pread` per tensor the first time it is used, and then stay
resident, so a full pass keeps about 50 GiB in memory. Throughput is about 2.8
tokens per second. The embedding table is never resident; one row is read per
token.

Logits parity against llama.cpp 50e24fd on three prompts (6, 6 and 300
tokens): the argmax matches on all three, and the largest difference in any
top-10 logprob is 0.0008, 0.0015 and 0.091 nats against a tolerance of 0.15.
The test is ignored by default because it is long:

```sh
cargo test -p qwen4-engine --release --test nemochonk_logits_parity -- --ignored --nocapture
```

The known limits are these. It is CPU only; Metal is the next plan. Contexts
are limited to 2048 positions, because the lightning indexer is not computed
yet: while the cache holds at most `indexer_top_k` positions the indexer
returns no mask, so the engine appends the indexer keys and, past that length,
`forward` returns `Error::Unsupported` instead of guessing. There is no MTP
use, and the family is not yet wired into plank (Plan 3).

## Baseline numbers

`bench/nemochonk-baseline.sh` measures llama.cpp itself, the bar a native
engine has to meet. `bench` runs `llama-bench` at depth 0, 16K and 32K, `spec`
compares server decode with and without MTP, and `serve` leaves a
`llama-server` up so plank can drive it over the OpenAI-compatible API. On
llama.cpp 50e24fd with Metal the Nano preview prefills at about 1,000 tokens
per second and decodes at 50 to 56 tokens per second at empty context, falling
to about 40 at 16K. MTP with a draft length of 3 is slower than plain decoding
(38% acceptance), which is why the first native engine skips it; see
`FINDINGS.md` for the numbers.
