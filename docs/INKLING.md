# Inkling on the native Rust engine

Status: implemented as a library (v1). Inkling-2-Mini runs as plank's main
agent model on `InklingEngine` (`src/inklingengine.rs`), which is
`NativeEngine<InklingFamily>`: the shared native adapter in
`src/nativeengine.rs` that Gemma and Flint also use, with Inkling's template,
stream rules and session plugged in. The weights run on
`crates/inkling-engine`.

## What it is

`crates/inkling-engine` reads both GGUF layouts of the model: mainline
(`general.architecture = inkling2_loop`, the file llama.cpp reads) and
Unsloth (`inkling2`). It runs on Metal only. There are no CPU or CUDA
kernels, so off macOS, with `--cpu`, or on a Mac where no Metal device is
found, opening an Inkling model answers "Inkling needs Metal on this build"
(or says which flag to drop), and the engine picker shows both catalog
entries dimmed with the reason. Under `--cpu` or `--cuda` the picker dims them
too, naming the flag to drop, and an explicit `--model` with either flag is
refused before anything is downloaded. A Mac with no Metal device and no flag
is the one case still found late: the CPU fallback is refused only when the
model loads, after a managed engine's download.

The cargo feature `inkling` is on by default in plank, so every build carries
the adapter, including the ones that cannot run it. Like Gemma and Flint it
needs neither the `refs/ds4` submodule nor any C.

Two catalog engines in `engines.json`, both main-only with a
`"family": "inkling"` hint (so a not-yet-downloaded one still names
`.inkling.kv` transcripts):

| engine | file | bytes |
|---|---|---|
| `inkling2-mini` | `Inkling-2-Mini-UD-Q8_K_XL.gguf` (Unsloth layout) | 22,867,451,616 |
| `inkling2-mini-q8` | `Inkling-2-Mini-Q8_0.gguf` (mainline layout) | 27,820,099,264 |

Their URLs are pinned by commit, not `resolve/main`. Unsloth had replaced its
root files by 2026-11-23, and the new root file (NVFP4 experts with `.scale`
tensors) is not supported yet, so a `main` URL would hand plank a file the
engine refuses. The pinned commits give the bytes the checksums were taken
from. A repository can still rewrite history, and an actual download through
plank's downloader was not exercised.

Neither entry is the catalog default, and the catalog `version` stayed at 2
on purpose: see the Inkling note in `FINDINGS.md`. Release notes should say
the catalog version did not move.

## Memory

A position costs 453,120 bytes: 393,216 of K/V, allocated for the whole
window when the session opens, and 59,904 of conv checkpoints kept on the
host. Both grow with the context, and the catalog's `kvBytesPerToken` is the
sum.

Because the K/V is allocated up front, the shared default window rule (the
whole trained context when it fits in half of RAM) would allocate tens of
gigabytes at launch. Inkling's `probe` reports its own window instead,
`inklingengine::default_window`: the positions that fit, in steps of 1,024,
at least 8,192 and at most 32,768 (13 GB of K/V at the cap). `-c N` asks for
more.

The budget (`src/inklingbudget.rs`, shared by the engine and the menu) has two
shares of physical RAM, because Metal caps the GPU working set below the whole
of RAM and because `get_kv` copies the whole session into a host buffer:

- the resident state (file, the 1.4 GB dense upload, K/V, checkpoints) stays
  within 70% of RAM;
- the resident state plus a full-window snapshot (453,124 bytes a position
  plus about 8.5 MB fixed) stays within 90%.

Resulting default windows:

| RAM GiB | Unsloth file | mainline file |
|---|---|---|
| 128, 64 | 32,768 | 32,768 |
| 52 | 27,648 | 21,504 |
| 48 | 23,552 | 14,336 |
| 40 | 12,288 | refused |
| 36 and below | refused | refused |

At the 8,192 floor the Unsloth file needs 37.2 GiB of RAM and the mainline
file 43.8 GiB. A machine below that is refused at open ("needs ... RAM, this
machine has ..."), on every path, `-c` included. A managed engine not yet on
disk is refused with the same text before its download, from the catalog's
byte count and `kvBytesPerToken` (`enginefit::inkling_refusal_before_download`),
so a small Mac never fetches 23-28 GB only to be refused. The engine menu dims the
same rows through the same predicate (`ram_shortfall`): a 37 GiB machine sees
the Unsloth entry dimmed and a 38 GiB one sees it offered, and the same pair
for mainline sits at 43 and 44. The dense upload (about 1.4 GB, made once per
session) is counted in this rule, not in the catalog's byte figure. An
explicit `-c` above the floor is checked only by the shared half-of-RAM K/V
rule, not by the 70% share, so `-c 32768` on a 48 GiB machine still opens past
the resident share.

## Chat format

The template comes from `tokenizer.chat_template` of both files. Each message
is `<|message_ROLE|>` then a content marker, the text and `<|end_message|>`;
an assistant turn ends with `<|content_model_end_sampling|>`. There is no
generation prompt and no BOS. How plank's sections map onto it (the family's
`render`):

| section | ids |
|---|---|
| system | one `tool_declare` message when the text holds the tools fence, then one system message of the prose and whatever follows the fence |
| first non-system section | the effort message (`Thinking effort level: N`), then the section |
| any section after an assistant span | `<\|content_model_end_sampling\|>`, then the section (the reply's own stop token is neither recorded nor evaluated) |
| user | the user message |
| tool result | one `<\|message_tool\|>NAME` message per result |
| assistant (re-rendered from text) | the blocks parsed back from plank's text form, see Tool calls |

Stop ids are `<|content_model_end_sampling|>` and `<|endoftext|>`. User, tool
and system text is encoded as plain text and can never become a control id.
A reply cut short inside a block (interrupt, token budget) records
`<|end_message|>` through `reply_closing`, so the history reads as the
template would render it.

## Thinking

`ThinkMode` maps onto the template's effort names: `Off` to `none` (0), `Low`
to `low` (0.2), `Medium` to `medium` (0.7), `Max` to `max` (0.99), and
`Level(n)` reads as `Medium`. The template's own default, `high` (0.9), has no
plank level. The effort message is part of the first non-system section, so a
level change invalidates the session below the system prompt (the
system-prompt checkpoint is shared by every level).

Reasoning Off does not switch thinking off on this model. `/think off`
renders effort 0 exactly as the GGUF chat template does (`effort_map` maps
`none` to 0.0, rendered as the literal `0`), and Inkling still writes a short
reasoning block at level 0. That is the model's behaviour, not plank's: the
engine's own `chat` example does the same (`crates/inkling-engine/LAYOUTS.md`,
the Chat example section, lines 605-606), and the plank side was ruled out.
The real-file runs (Task 13, effort 0, both files) showed a `<think>` block on
every reply; replies stayed short, so "off" here means "short".
plank renders exactly what the template specifies (`effort_of(Off)` is `Effort::None`, literal `0`, and `generation_prefix` is empty), so the cause is the model's own behaviour at effort 0.

plank does not force a closed think block on a session that is itself Off. The
closed-think recovery (`<think></think>` recorded in the ids) applies only when
the session is not Off and a single pass is Off, and on Inkling it does not
stop the reasoning either. In the real-file characterisation
(`unsloth_closed_think_recovery_characterisation`, Unsloth, 2026-11-29, NOT
QUIET) a `Medium` session given an `Off` pass wrote the forced empty block
(`<|message_model|><|content_thinking|><|end_message|>`) and then opened a
second reasoning block of its own before answering:
`<think></think><think>The user asks: ...</think>Paris`.

So Inkling reasons briefly even under `/think off`, and the closed-block
recovery does not prevent it. Decision: ship as is. Two changes remain possible
later: suppress the reasoning by banning the think-open id
(`<|content_thinking|>` after `<|message_model|>`) once the closed block is
written, or hide the block from the display.

## Tool calls

Inkling has a native tool format: a `<|message_model|>` block holding
`NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>`.
plank's agent parses a text dialect, so the family translates at its boundary,
the way Gemma's thought channel becomes `<think>`.

Going out (ids to text): the thinking block becomes `<think>` and `</think>`,
a text block passes through, and a tool block is emitted as Flint's text
stanza, `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>`,
each string value raw and anything else as compact JSON. The stanza is written
as soon as the block's JSON object parses (a call ended by `<|endoftext|>`
instead of `<|end_message|>` still shows). A block whose JSON does not parse
is emitted raw inside `<tool_call>`, so the agent reports a malformed call.
The parser accepts both the wrapped form and an args-only object.

Coming back (text to ids): an assistant span re-rendered from text is parsed
by the same grammar and rebuilt as native blocks with the arguments sorted by
key, as the template's `dictsort` does. In plank, `ToolSyntax::Inkling` uses
Flint's opener and parser in `trace-stream`, and the tools prompt lists the
tools as JSON lines inside `<!-- plank:inkling-tools -->` fence lines, which
the family turns into exactly one `tool_declare` message.

Three costs, stated: a call appears in the stream only when its block is
complete, so a long `write` shows nothing until it ends; a re-rendered history
can differ from what the model wrote where a string looks like a number (the
recorded spans keep the model's own ids, so this matters only after a resume
without KV, a compaction or a rollback); and text the model writes as an
answer that looks like a block (`<think>`, `<tool_call>`) reads back as one,
and an argument containing `</arg_value>` or `</tool_call>` breaks the stanza
(Flint's limit too).

In the one real-file round trip (Task 13, Unsloth, effort 0, not at the
default effort) the model wrote a native block and plank parsed one call; the
same call written as `<|content_text|>` text, in three spellings, translates
to the same stanza when it is the stanza or a native block and to no call when
it is template JSON or prose. Whether the model always emits native blocks at
the default effort is not known.

## KV

The session's K/V is not a prefix cache that drops rows. A truncation to a
position restores the conv checkpoint at or below it (one every 64 positions)
and replays up to 64 tokens through the prefill kernels. A prefill or step
either commits or leaves the session as it was; a failure that cannot be undone
breaks (poisons) it, and the adapter then opens a fresh empty session and
reports the break, so the transcript is prefilled again.

The snapshot is the engine's `PLIK` blob (format 2, `LAYOUTS.md`), with f32
K/V whatever the cache type. It cannot be trimmed to a window the way Gemma's
snapshots are, so it grows with the session: 453,124 bytes a position plus
about 8.5 MB. A 5K-token system-prompt tier checkpoint is 2.3 GB, a 20K-token
session payload 9.1 GB, and 14.8 GB at 32K, against a default
`kvcache.maxBytes` of 20 GiB for the whole cache directory. One long Inkling
session plus its tiers can fill that budget alone, after which the sweep evicts
the least recently used blobs. Restoring a snapshot is bit for bit.

### The exactness flag

`Engine::kv_truncates_exactly` is read by the agent as "a divergence does not
rebuild from zero", not as a claim of bit-exactness. Per family the choice is:

| setting | what the agent does | cost per side pass |
|---|---|---|
| `true` (default) | no fork snapshot, no ladder rung; `sync_to_prefix` trims the session when a side pass (suggestion, memory pass, sub-agent) ends | one truncation: a checkpoint restore and a replay of at most 64 tokens |
| `false` (`PLANK_INKLING_EXACT=0`) | fork snapshot before the pass and `set_kv` after; ladder rungs captured | one full snapshot out and one back, growing with the depth |
| `false` with no `get_kv` | nothing saved anywhere | rejected: it would lose resume and the system-prompt checkpoint |

A truncation on Inkling restores a conv checkpoint and replays up to 64 tokens through the prefill kernels, so the state it leaves is within the Spec D truncation gates of the original (equal tokens on every gate so far) and is not bit-exact.

The `PLANK_INKLING_EXACT=0` rerun in `tools/inkling_lib_real.sh` only flips
`kv_truncates_exactly` and checks the replies are unchanged; the real
snapshot-against-truncation comparison is the U1 side-pass test.

`PLANK_INKLING_EXACT=0` (only the exact value `0`) makes the family report
`false`: the agent then takes the snapshot discipline for side passes, which
is bit-exact for the parent state and costs a full copy of the session out and
back each time, plus a full snapshot per ladder rung. The probe reports
`live == common` on a healthy session either way, because the session can
always truncate to the common prefix; reporting the real length would make the
agent restore rungs and skip suggestions for nothing. A broken session reports
its real length, which is true.

Snapshots the flag does not gate: a tier checkpoint at launch, the session
payload after `/save` and at exit, `/checkpoint` and the tail `/rollback`
discards. None fires per turn.

Measured figures: see Measurements.

## Not in v1

Vision (the `mmproj` files), MTP or any speculation, `Engine::decide`,
`release_session` (the memory-pressure yield), CPU and CUDA, and an Inkling
session in `local-inference-engine` for `pt`.

## Running it

```sh
cargo build --release          # inkling is a default feature
# from the catalog (downloads 22.9 GB on first use):
target/release/plank --model inkling2-mini
# or a file you already have, with an explicit window:
target/release/plank -m <path>/Inkling-2-Mini-UD-Q8_K_XL.gguf -c 32768
# one shot, headless:
target/release/plank --ui console -m <path>/Inkling-2-Mini-UD-Q8_K_XL.gguf -p "hello"
```

At launch plank prints `plank: model ready: Inkling-2-Mini (metal)` (the
mainline file names itself `Inkling 2 Mini`) within a second or two, since
the weights are memory-mapped. With no `-c`, the window comes from
`inklingengine::default_window` (see Memory). The first launch in a home then
says `· System prompt (will rebuild)` and `Updating system prompt cache...`
and prefills the whole system prompt with the tools block, about 6,400
tokens. That is the long wait: 83 s on the Unsloth file and 117 s on the
mainline one in the smoke runs at `d469b74` (NOT QUIET, 1-minute load 2.03
and 1.54). It writes a `sysprompt-<fingerprint>.kv_raw` checkpoint of about
2.9 GB to `~/.plank/kvcache`. Every later launch restores the checkpoint
instead, skips that line, and goes straight to `Updating session context...`:
a one-word answer took 6.5 s in total there, against 1 min 30 s for the cold
launch (Unsloth, NOT QUIET). Each launch also leaves a session KV blob of
about the same size, even under `--no-session`, so the cache directory grows
by about 3 GB a launch until its GC runs.

A development build run where the real home must not be touched needs a
scratch `HOME` with `.plank` already inside (`H=$(mktemp -d); mkdir
"$H/.plank"; HOME="$H" target/release/plank ...`). Without the `.plank`
directory plank falls back to the shared home and migrates or writes real
user state.

`tools/inkling_smoke.sh <model.gguf> [label]` does this three times, headless,
in such a scratch home: a plain answer (the cold launch), a second launch
that must restore the checkpoint, and a prompt that makes the model read a
file through a tool. It stamps each launch's stderr with seconds since start,
prints the load as QUIET or NOT QUIET, and deletes each session blob after
its run so the three launches fit on a nearly full disk.

## Running the tests

Model-free, on every platform (the family's render and stream translation
against `inkling_engine::testgguf`'s tiny tokenizer, and the whole
`NativeEngine` behaviour through a scripted `InklingSeq` fake):

```sh
PLANK_NO_DS4=1 cargo test --lib inklingengine
PLANK_NO_DS4=1 cargo test --lib
```

On Metal with the real files (both `#[ignore]` tests print `SKIPPED` when
their variable is unset):

```sh
export INKLING_UNSLOTH_GGUF=<path>/Inkling-2-Mini-UD-Q8_K_XL.gguf
export INKLING_MAINLINE_GGUF=<path>/Inkling-2-Mini-Q8_0.gguf
tools/inkling_lib_real.sh <label>
```

The script runs each real-file test in its own release cargo process (two
turns with reuse on both files, a snapshot and a divergence, the U1 side-pass
cost at two depths, a tool round trip, a call written as answer text, the
closed-think recovery characterisation) and repeats the Unsloth two-turn test
under `PLANK_INKLING_EXACT=0`, whose log must say `kv_truncates_exactly false`
(every other engine log must say `true`). A `SKIPPED` line fails the run. It prints the
machine load as QUIET or NOT QUIET at the top. The engine's own gates are
`crates/inkling-engine/tools/spec_d_gates.sh <label> all`, whose figure lines
`spec_c_figdiff.sh` compares against a reference run; see `LAYOUTS.md`.

## Measurements

Figures from the real-file runs at `d632ca3` (Metal, 128 GiB machine), all
NOT QUIET (1-minute load 2.26), so none is a speed claim and none may be
compared with a QUIET figure:

| file | load label | prefill tok/s | decode tok/s | first text | reuse |
|---|---|---|---|---|---|
| Unsloth | NOT QUIET | not measured | 45.6 (turn 1), 49.7 (turn 2) | 6.49 s cold, 0.230 s turn 2 | probe 68/68 |
| mainline | NOT QUIET | not measured | 51.2 (turn 1), 54.0 (turn 2) | 0.448 s, 0.180 s turn 2 | probe 79/79 |

Derived, not measured: a 6,379-token tool-round-trip session took 119.6 s in
total, which puts cold prefill near 55 tok/s, about decode speed. If that
holds, a first launch with the tools prompt may wait about two minutes before
the first token. Task 17 owes a direct measurement and the final table.

Side-pass cost (U1, Unsloth, NOT QUIET), snapshot against truncation, with
the follow-up greedy replies equal in both:

| depth | snapshot | get_kv + set_kv | sync_to_prefix |
|---|---|---|---|
| 2,002 tokens | 914,544,981 B | 0.575 s | 0.420 s |
| 12,622 tokens | 5,726,962,805 B | 1.974 s | 2.202 s |

Still owed by Task 17 (placeholders): QUIET prefill and decode through plank,
launch time with and without the system-prompt checkpoint, and resident memory
at 8,192 and 32,768 positions.
