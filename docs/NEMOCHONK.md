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

This document describes the CPU reference and how plank runs it. Plank runs
the family on Metal by default on macOS (`NemoMetalStepper`,
`crates/qwen4-engine/src/metal/nemochonk/`), and on the CPU reference with
`--cpu`, off macOS, or on a paravirtual GPU.

## Running it in plank

NemoChonk is the `nemochonk` cargo feature, on by default, and it runs through
`NemoFamily` in `crates/native-engine/src/nemochonkengine.rs`. Point plank at
the GGUF with `plank -m <path>`: the file's own architecture routes it to the
native engine, and a build without the feature refuses the file by name
("this plank was built without NemoChonk support"). The shipped `engines.json`
lists it as `nemochonk-nano` (pinned to a Hub commit, `kvBytesPerToken` 12,288,
the Metal figure), so the engine menu offers it and `--model nemochonk-nano`
downloads it; the catalog `version` stayed at 2 (FINDINGS.md, "catalog
version").

With no device chosen it opens on Metal on macOS (`SUPPORTS_METAL` is true)
and on the CPU elsewhere. `NemoFamily::open` falls back to the CPU when no
Metal context opens or the GPU is paravirtual (`metal_choice`), and the
engine then reports `cpu` (`NativeFamily::device_label`). On Metal the K/V is
f16 (12,288 bytes a token against the CPU's 20,480), a prefill forward is 64
tokens, the session keeps up to 64 recurrent checkpoints (2 GiB of GPU
buffers, counted by the weights' working-set check together with the KV and
scratch), and one warm-up forward compiles the pipelines at open. The engine
menu dims it where weights, 8K of KV, state and checkpoints exceed 75% of
RAM (the GPU's working set on a 64 GB Mac), or 80% under `--cpu`. Snapshots
are shared: a CPU snapshot restores on Metal and the other way round. A cut
on Metal restores a checkpoint and replays the recorded spans, which gives
the pre-cut state bit for bit; unlike the CPU, a fresh run with other span
boundaries differs from it within the Metal tolerance, because the chunked
kernels depend on the boundaries.

The reasoning flags map onto the template's three efforts: `--nothink` and
`--think-low` are `low`, `--think` is `high`, and `--think-max` is `max`.
`--nothink` goes further, because the template's lowest effort still reasons:
every reply opens with a closed `[THINK][/THINK]` block and `[THINK]` is
banned, so the model answers directly. Changing the level rewrites
`[MODEL_SETTINGS]` near the start of the prompt, which invalidates the live
session.

The model writes tool calls in the Mistral stanza
`[TOOL_CALLS]name[ARGS]{json}`, read by `crates/trace-stream/src/mistral.rs`.
Plank's tools block sits between the `NEMOCHONK_TOOLS_OPEN` and
`NEMOCHONK_TOOLS_CLOSE` fence lines (`crates/engine-api/src/native.rs`) and
becomes the template's `[AVAILABLE_TOOLS]`. Every section's text, plank's own
prose included, is tokenized as plain text, so no message, tool result or tool
description can become a control id. Consecutive user messages (a turn
interrupted before the model wrote anything) render as two `[INST]` pairs
rather than one joined message, a deviation from the template that costs
nothing but a different prompt; the rest are listed in the module comment of
`nemochonkengine.rs`.

Transcripts use the `.nemochonk.kv` extension. The session keeps recurrent
checkpoints so truncation is exact: a budget of 3 GiB, at most 96, about 30
MiB each. The measured speeds and footprint (about 1.45 to 2 tokens per second
of prefill, 1.7 to 2.0 of decode, a first launch of over an hour that
prefills the system prompt once, a warm relaunch of 28 seconds through the
checkpoint) are in "End-to-end in plank (CPU)" below.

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

The remaining limits are in the section below.

The long-context case is a 3,000-token prompt (BOS plus source text) run
through the session in 512-token spans, which leaves about 950 positions with
the indexer active. It has the same argmax as llama.cpp on Metal and a
largest top-10 |delta logprob| of 0.0994 against the 0.15 tolerance; the three
earlier cases are unchanged (0.0008, 0.0015, 0.0912). On the CPU that case
runs at about 2.4 tokens per second, roughly 21 minutes, with a peak near 54
GB.

## The lightning indexer

Once the cache holds more than `indexer_top_k` (2048) positions, each query
attends only to the `top_k` positions with the best score
`sum_h relu(q_h . k) * w_h`, where `w = idx_proj(x) / sqrt(dim * heads)`,
`q = idx_q_b(LayerNorm(x))`, and the keys are LayerNorm'd and cached per
position (`indexer.rs`, called from `attn.rs`). A tie at the cut keeps the
lower position, as llama.cpp's Metal top-k does. The keys stay f32 here while
llama.cpp stores them at F16; no divergence has been observed. At or below
2048 positions every position is attended. The context length now comes from
`nemochonk.context_length` and the old 2,048 cap is gone; one token past the
header's value returns `Error::Unsupported`.

## Session, snapshots and chat tokens

`nemochonk::session::NemoCpuStepper` implements `qwen4::session::Stepper`, so
`Session<NemoCpuStepper>` gives exact truncation by checkpoint and replay, and
snapshots. The snapshot body has its own layout with a magic and a version.
The session's payload shape (including the vocabulary of 262,144 and its own
header tag) comes from the stepper through `Stepper::payload_shape`; Qwen4's
bytes are unchanged and pinned. There is no fan-out (`fork` is unsupported),
no speculative decoding and no steering.

`chat::render_tokens` renders a conversation straight to `Vec<i32>` (the
vocabulary id type): control tokens enter by id and every text piece is
tokenized as plain text, so message or tool content can never become a
control token. The flat-string `chat::render` stays for the parity tests
only.

`nemochonk::toy` (public but doc-hidden) writes a deterministic NemoChonk
GGUF of a few hundred KB with a real-id tokenizer, for model-free tests in
any crate.

## Known limits and hand-offs

These are the gaps the CPU reference leaves on purpose, each with the plan
that has to close it.

Plank renders through the section functions that agree with
`chat::render_tokens` and never uses the flat-string `render`: the flat path
turns every control spelling in a user message or tool result into its control
id, which is what lets content close a turn. Keep it that way.

Tool results are rendered in call order with no call ids, because the
renderer's types carry none; the caller has to supply them in the order the
calls were made. The template's assistant `prefix` continuation is not
supported either.

Still true: the engine uses no MTP, renders
tool results in call order with no call ids, and supports no `prefix`
continuation.

The `layer_sums` triage path (`forward::layer_sums` against
`layer_sums.json`) is unproven. The parity test prints it only when a prompt
fails, and every prompt has passed, so it has not yet located a divergence
and its per-block sums have not been shown to line up with llama.cpp's.

The whole file ends up resident: every tensor read with `pread` stays in
memory, about 50 GiB after one full pass. Plan 2 should map the file
instead, so the weights live in the page cache and the engine does not own a
second copy.

## End-to-end in plank (CPU)

`tools/nemochonk_smoke.sh <model.gguf> [label]` drives the release plank
headless (`--ui console -p`, `-c 8192`, `--no-sandbox`) in a scratch HOME, in
four launches: a one-word `answer`, a second one-word launch (`again`) that
must restore the system-prompt checkpoint, a `tool` run that has to read
`notes.txt`, and a `fix` run that has to repair a `calc.py` whose `sub` adds.
Every reply is grepped for raw control tokens (`[INST]`, `[TOOL_CALLS]`,
`[THINK]`, `</s>` and the rest), and any hit fails the script. Logs land in
`${NEMOCHONK_LOGS:-~/.cache/nemochonk-logs}/smoke-<label>/`.

The first full run, on 2026-12-19 on the 128 GiB Mac, passed all four. The
script marked it NOT QUIET (one-minute load 20.8 at the start), so read the
timings as upper bounds. The cold `answer` launch spent 1 h 02 min, almost
all of it prefilling plank's 5,400-token system prompt with its tools block,
about 1.45 tokens per second, slower than the 2 per second measured on short
prompts because attention and the indexer grow with depth. It answered
"Paris" after a short `<think>` block. The `again` launch never printed
"Updating system prompt cache": it restored the 143 MB checkpoint, prefilled
only the 13 new tokens and answered "Rome" in 28 s wall, model load included.

The `tool` launch took 4 min 14 s. The model called `read` on `notes.txt`,
then answered with "smoke line two" in a second pass whose prompt continued
the first exactly (5,455 tokens, 5,431 reused). The `fix` launch took 8 min
27 s: it read `calc.py`, edited `a + b` to `a - b`, ran a `python3 -c` check of
`sub(10, 3)` and `sub(3, 10)`, and reported the fix, four agent passes each
reusing the whole previous prefix. In both launches the last two generate
lines are the after-turn memory pass, which then rewinds the session with
`sync_to_prefix` to the turn's end, keeping every token.

Decode held between 1.7 and 2.0 tokens per second at depths of 5,400 to
6,000. Peak resident size was 51.7 GiB (55.6 GB) on the cold launch and about
51 GiB on the others, with a peak footprint of 54.1 GiB. No reply leaked a
control token: `[THINK]` reached the console as `<think>`, and nothing else
of the chat format showed. The kv debug log's `mtp true` is the requested
option echoed by the shared adapter; this family runs no MTP.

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
