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

## MXFP4 and the other weight types

Despite the file's name, only the routed expert tensors are MXFP4:
`ffn_up_exps` and `ffn_down_exps`. Every dense
projection (attention, GDN, the shared expert, the latent down and up
projections, the dense FFNs, the indexer's key and query) and the embedding
and `output` tables are Q8_0. The hyper-connection mixes (`hc_attn_mix`,
`hc_ffn_mix`) and `indexer.proj` are BF16, and the norms, the router
(`ffn_gate_inp`), the biases, the hyper-connection read and write vectors
and the convolution are F32. `model.rs` enforces the split when it binds:
`Kind::Expert` takes only MXFP4, `Kind::Dense` takes F32, F16, BF16 or Q8_0,
and `Kind::Vector` takes F32, F16 or BF16.

MXFP4 is GGML type 39: blocks of 32 values in 17 bytes, one E8M0 exponent
byte followed by 16 bytes of nibble codes, the low nibbles being elements 0
to 15 and the high nibbles 16 to 31. The codebook in `src/quant/mxfp4.rs`
holds doubled E2M1 values (0, 1, 2, 3, 4, 6, 8, 12 and their negatives) and
the scale is `ggml_e8m0_to_fp32_half(e)`, that is `2^(e-128)`, so scale times
code equals the OCP value. The row dot is accumulated in f64 and rounded
once, which is this crate's convention for every quantised dot and not a copy
of llama.cpp: llama.cpp's CPU kernel quantises the activations to q8 before
the dot, and the logits oracle was recorded on Metal anyway.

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
token. A step that fails on its context limit or on a token outside the
vocabulary leaves the state untouched; one that fails on a weight read may
have advanced earlier blocks, and the caller has to restore the state from a
snapshot.

Logits parity against llama.cpp 50e24fd on three prompts (6, 6 and 300
tokens): the argmax matches on all three, and the largest difference in any
top-10 logprob is 0.0008, 0.0015 and 0.091 nats against a tolerance of 0.15.
The test is ignored by default because it is long:

```sh
cargo test -p qwen4-engine --release --test nemochonk_logits_parity -- --ignored --nocapture
```

The known limits are these. It is CPU only; Metal is the next plan. While
the cache holds at most `indexer_top_k` (2048) positions the indexer returns
no mask and every position is attended. Past that, the lightning indexer
(`indexer.rs`) scores each cached key as the sum over its heads of
`max(q_h . k, 0)` times the head's weight (`idx_proj(x)` scaled by
`1/sqrt(dim*heads)`), keeps the 2048 best (on a tie, the lower position, as
llama.cpp's Metal top-k does) and attention runs over those alone. The
sequence is limited only by the header's `context_length`: one more token
than that and `forward` returns `Error::Unsupported`. The indexer keys stay
f32 here, while llama.cpp stores them at the KV cache type (F16 by default),
so a near tie at the cut can select differently. Long contexts past 2048 have
no parity test yet. There is no MTP use, and the family is not yet wired into
plank (Plan 3).

## Known limits and hand-offs

These are the gaps the CPU reference leaves on purpose, each with the plan
that has to close it.

Control tokens can be injected through content. `nemochonk::chat` renders a
conversation to one flat string, and `tokenize_rendered_chat` turns every
control spelling it finds in that string (`[INST]`, `</s>`, `[TOOL_CALLS]`
and the rest) into its control id, including spellings that came from a
user message or a tool result. That is what llama.cpp does with the same
template, which is why the chat fixtures agree, but it means a file or a web
page the agent reads can close the turn and open a new one. Plan 3 must
render to segments or straight to tokens, with content tokenized as plain
text, and must not wire the flat-string path into plank.

Tool results are rendered in call order with no call ids, because the
renderer's types carry none; the caller has to supply them in the order the
calls were made. The template's assistant `prefix` continuation is not
supported either.

Long-context parity is measured only up to 300 tokens. Over the three
prompts the worst top-10 logprob error grows from 0.0008 nats at 6 tokens to
0.091 at 300, still inside the 0.15 tolerance, but nothing says where the
curve goes at 2,000. Before Plan 2 uses the CPU pass as the oracle for the
Metal engine, it should add a case of about 2,000 tokens, a fixture recorded
from llama.cpp with `-ngl 0` (its CPU path, so the oracle is not itself a
GPU result), or both.

The `layer_sums` triage path (`forward::layer_sums` against
`layer_sums.json`) is unproven. The parity test prints it only when a prompt
fails, and every prompt has passed, so it has not yet located a divergence
and its per-block sums have not been shown to line up with llama.cpp's.

The whole file ends up resident: every tensor read with `pread` stays in
memory, about 50 GiB after one full pass. Plan 2 should map the file
instead, so the weights live in the page cache and the engine does not own a
second copy.

## Baseline numbers

`bench/nemochonk-baseline.sh` measures llama.cpp itself, the bar a native
engine has to meet. `bench` runs `llama-bench` at depth 0, 16K and 32K, `spec`
compares server decode with and without MTP, and `serve` leaves a
`llama-server` up so plank can drive it over the OpenAI-compatible API.

The two harnesses measure different things, so their numbers do not compare
directly. With `llama-bench` (pp512 and tg128, `bench`) on llama.cpp 50e24fd
with Metal, the Nano preview prefills at about 1,000 tokens per second and
decodes at 50 to 56 tokens per second at empty context, falling to about 40
at 16K. That tg128 figure is the bar for the native Metal engine. The `spec`
mode instead reads `llama-server`'s own decode-only timings over 512-token
chat completions, a different harness, which is why its figures differ: there,
plain decoding runs at about 38 tokens per second and MTP with a draft
length of 3 at 26 to 28 (38% acceptance), slower than without it, which is
why the first native engine skips MTP; see `FINDINGS.md` for the numbers.
