# Inkling on the native Rust engine

Status: implemented as a library (v1). Inkling-2-Mini runs as plank's main
agent model on `InklingEngine` (`crates/native-engine/src/inklingengine.rs`, feature `inkling`), which is
`NativeEngine<InklingFamily>`: the shared native adapter in
`crates/native-engine/src/nativeengine.rs` that Gemma and Flint also use, with Inkling's template,
stream rules and session plugged in. The weights run on
`crates/inkling-engine`.

The engine's one hook into the root is `inklingengine::set_interrupt_poll`, which `interrupt::install` registers so a truncation replay can stop on Ctrl-C; the real tools prompt is pinned in `crates/native-engine/tests/fixtures/inkling_tools_prompt.txt`, which `tests/inkling_engine_root.rs` checks against `sysprompt` (regenerate with `PLANK_REGEN_FIXTURES=1`).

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
at least 13,312 and at most 32,768 (13 GB of K/V at the cap). `-c N` asks for
more, and a `-c` below 13,312 is refused (see The floor below).

The budget (`crates/native-engine/src/inklingbudget.rs`, shared by the engine and the menu; the root's `src/inklingbudget.rs` re-exports it) has two
shares of physical RAM, because Metal caps the GPU working set below the whole
of RAM and because saving the session copies all of it into host memory:

- the resident state (file, the 1.4 GB dense upload, K/V, checkpoints) stays
  within 70% of RAM;
- the resident state plus two full-window snapshots (453,124 bytes a position
  plus 8,468,766 fixed, each) stays within 90%.

Two snapshots, because that is what a turn end holds. Every turn that moved
the transcript saves the session payload (`Agent::save_payload_if_dirty`,
through `get_kv`), and on Inkling `get_kv` is a full `PLIK` snapshot of every
live position: about 9.1 GB at 20K tokens and 14.9 GB at 32,768. Writing it
(`KVCache::persist`) serializes it into a second buffer (`encode`) before the
first is dropped, so the peak is the resident state plus two copies. Reading a
payload back at resume makes two copies too (`from_file` reads the file and
`decode` copies the K/V out of it). Both are the cache code every engine
shares, so the budget counts the copies rather than changing how the cache is
written; streaming `persist` and `decode` would give the second copy back.

Resulting default windows:

| RAM GiB | Unsloth file | mainline file |
|---|---|---|
| 128, 96 | 32,768 | 32,768 |
| 64 | 26,624 | 23,552 |
| 52 | 18,432 | 15,360 |
| 48 | 15,360 | refused |
| 40 | refused | refused |
| 36 and below | refused | refused |

No Apple Silicon Mac ships with 40 or 52 GiB; those rows show where the rules
bite. At the 13,312 floor the Unsloth file needs 43.9 GiB of RAM and the
mainline file 49.0 GiB, and the snapshot share is the one that binds. So a
48 GiB Mac runs the Unsloth file at 15,360 positions (31.23 GB resident, 60.6%
of RAM, and 45.16 GB at a turn end with the window full, 87.6%) and is
refused the mainline one. A
machine below that is refused at open, on every path, with one sentence that
names what is needed and why:

```text
Inkling needs 43.9 GiB of RAM for a 13312-token window: the 21.3 GiB file, the
1.4 GiB dense upload and 5.7 GiB of K/V and checkpoints within 70% of RAM, and
with them 2 copies of a 5.7 GiB session snapshot (a turn end saves one) within
90%; this Mac has 24.0 GiB
```

What is needed is rounded up and what the machine has rounded down, in GiB. A
managed engine not yet on disk is refused with the same text before its
download, from the catalog's byte count and `kvBytesPerToken`
(`enginefit::inkling_refusal_before_download`), so a small Mac never fetches
23-28 GB only to be refused. The engine menu dims the same rows through the
same predicate (`ram_shortfall`): a 43 GiB machine sees the Unsloth entry
dimmed and a 44 GiB one sees it offered, and the same pair for mainline sits
at 48 and 49. The dense upload (about 1.4 GB, made once per session) is
counted in this rule, not in the catalog's byte figure.

An explicit `-c` is checked against the same rule at its own size (within the
trained context), not at the floor: `-c 32768` on a 48 GiB Mac with the
Unsloth file is refused, with the sentence above for a 32768-token window, at
open, before a managed download, and in the engine menu, which also dims
Inkling under a `-c` below the floor. With no `-c` the default window fits
wherever the floor does, so only a machine below the floor is refused.

The engine binds a file larger than one Metal buffer (`maxBufferLength`) by
copying each tensor into a buffer of its own instead of refusing it, and the
resident share already counts the whole file, mapped or copied. So, unlike
Flint, the menu does not dim Inkling for the buffer limit: the RAM rule is the
only one. A Mac with no Metal device at all is still dimmed.

### The floor

13,312 tokens (`inklingbudget::MIN_WINDOW`) is the smallest window step in
which plank's tools system prompt is usable. The prompt plank sends Inkling
from an empty folder (the tools prompt, the cwd and date lines) is 6,421
tokens on both files (`inklingbudget::TOOLS_PROMPT_TOKENS`, read from the
smoke runs' generate lines); a folder's `AGENTS.md`, git status and memory
come on top of it. Usable means two things, both from `compact.rs`:

- a message is admitted only when it and the system prompt leave
  `compact_reserve` (1,024 + 64 + an eighth of the window) plus 128 free, so
  the system prompt must stay under seven eighths of the window minus 1,216;
- a full compaction keeps the system prompt, a summary of up to an eighth of
  the window and a verbatim tail of up to an eighth, and that must land
  below the compaction trigger (three quarters of the window at these
  sizes), or every turn compacts again.

The second is the binding one: it needs about twice the system prompt,
12,839 tokens, and 13,312 is the next step. There the first compaction fires
after about 3,563 tokens of conversation and a worst-case compaction lands
235 tokens under the trigger. The old floor, 8,192, admitted 5,952 tokens,
less than the system prompt alone, so every prompt was refused.
`the_floor_is_the_smallest_usable_window_step` recomputes the minimum from
the compaction functions and fails if the floor drifts from it either way,
and `the_tools_prompt_has_not_grown_since_it_was_counted` fails when the
tools prompt grows past the bytes the count was taken at.

A `-c` below the floor is refused before anything loads, with one text on
every path: `a 8192-token window is too small for Inkling: its tools system
prompt is about 6421 tokens and compaction needs room beside it; use -c
13312 or more, or leave -c out` (`inklingbudget::window_refusal`). The
engine prints it at open, before the file is mapped, and the launch prints it
before downloading a managed engine, whatever the RAM. A `--profile` with a
shorter prompt is refused the same way, since the engine does not see the
prompt when it opens.

The floor is sized for an empty folder, and a real folder's `AGENTS.md`, git
status and memory come on top of the 6,421 tokens. The settling rule leaves
little room for them near the floor: the largest system prompt a window
settles is 6,655 tokens at 13,312 (234 tokens of folder context), 7,679 at
15,360 (1,258), 8,191 at 16,384 and 16,383 at 32,768. Past that every
compaction lands above its own trigger, so turns keep compacting; further out
(10,416 tokens at 13,312) every prompt is refused as too large. The engine
cannot see the prompt when it opens, so the agent checks it when the session
starts (`Agent::inkling_window_warning`, through
`inklingbudget::session_start_warning`, Inkling only): it counts the real
system prompt and session-context messages and, when either rule fails,
prints a warning on stderr (plain and headless runs) or in the TUI banner,
naming the smallest window step that would work, for example:

```text
plank: warning: the system prompt and session context take 7680 tokens of
Inkling's 15360-token window: a compaction cannot get back under its own
trigger, so turns will keep compacting; use -c 16384 or more (if RAM allows
it), or a shorter AGENTS.md or memory
```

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

Stop ids are `<|content_model_end_sampling|>` and `<|endoftext|>`, and the
three role markers `<|message_user|>`, `<|message_system|>` and
`<|message_tool|>`: a model that starts writing another turn is done with its
own (`InklingFamily::is_stop`). A stop id is never recorded. User, tool and
system text is encoded as plain text and can never become a control id.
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
The real-file runs (the ignored `real_tests`, effort 0, both files) showed a `<think>` block on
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
can differ from what the model wrote where a string looks like a number, or
where the model wrote a header before a text or reasoning block (text after
`<|message_model|>` and before `<|content_text|>`, which the template writes
only before a tool call's content marker: the text form has no spelling for
it, so it is dropped from the text and kept in the recorded ids, pinned by
`a_header_before_a_text_block_is_dropped_from_the_text_only`); the recorded
spans keep the model's own ids, so both matter only after a resume without
KV, a compaction or a rollback. And text the model writes as an answer that
looks like a block (`<think>`, `<tool_call>`) reads back as one, and an
argument containing `</arg_value>` or `</tool_call>` breaks the stanza
(Flint's limit too).

In the one real-file round trip (`unsloth_a_tool_call_round_trip`, Unsloth, effort 0, not at the
default effort) the model wrote a native block and plank parsed one call; the
same call written as `<|content_text|>` text, in three spellings, translates
to the same stanza when it is the stanza or a native block and to no call when
it is template JSON or prose. Whether the model always emits native blocks at
the default effort is not known.

Through the release binary (`tools/inkling_smoke.sh`, headless, plank's own
settings, asked to read `notes.txt` and quote its second line), both files
completed the round trip in every run at `d469b74` and `700ebab` (three on
the Unsloth file, two on the mainline one), and the model did not always take
the short path. The Unsloth file called
`read` once and answered in two generate passes, reusing the whole prefix
each time (6,421 then 6,501 tokens). The mainline file, in both of its runs,
first ran `cat -A notes.txt`, a GNU-only flag that fails on macOS, said so,
then called `read`, then ran `sed -n '2p' notes.txt | od -c | head` to check
the bytes, and only then answered, correctly but with a stray trailing
backtick. At `700ebab` its KV log shows four generate passes for the turn
(three calls and the answer), each reusing everything before it except the
new tool result, then two more passes on a 781-token longer prompt that
`sync_to_prefix` trimmed back to the 6,873-token transcript afterwards: side
passes after the turn, as the exactness flag intends.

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
8,468,766 fixed (the engine's `SNAPSHOT_BYTES_PER_POSITION` and
`SNAPSHOT_FIXED_BYTES`, which its real-file snapshot test asserts and plank's
budget is checked against). A 5K-token system-prompt tier checkpoint is
2.3 GB, a 20K-token session payload 9.1 GB, and 14.9 GB at 32K, written again
at every turn end that moved the transcript (see Memory), against a default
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

The `PLANK_INKLING_EXACT=0` rerun in `tools/inkling_lib_real.sh` only checks
that the variable flips `kv_truncates_exactly` (its log must say `false`); it
compares nothing between the two runs. The snapshot-against-truncation
comparison is the side-pass test, measured below.

`PLANK_INKLING_EXACT=0` (only the exact value `0`) makes the family report
`false`: the agent then takes the snapshot discipline for side passes, which
is bit-exact for the parent state and costs a full copy of the session out and
back each time, plus a full snapshot per ladder rung. The probe reports
`live == common` on a healthy session either way, because the session can
always truncate to the common prefix; reporting the real length would make the
agent restore rungs and skip suggestions for nothing. A broken session reports
its real length, which is true.

Snapshots the flag does not gate: the session payload at every turn end that
moved the transcript (`Agent::save_payload_if_dirty`), after `/save` and at
exit, a tier checkpoint at launch, `/checkpoint`, the tail `/rollback`
discards, and a GPU yield. The turn-end one fires per turn: a 20K-token
session copies and writes about 9.1 GB at each turn end, held twice in memory
while it is written, which is why the budget counts two snapshot copies (see
Memory).

Measured (`unsloth_side_pass_cost_at_two_depths`, Unsloth, both ways in
one process, so one load label per run): at 2,002 tokens the two ways cost
about the same, half a second each, and the faster one changed between runs;
at 12,622 tokens the snapshot way was faster in both runs, by 0.29 s and
0.44 s, at the price of a 5.73 GB host copy held during the pass (and 914 MB
at 2,002). In every run the greedy follow-up after `sync_to_prefix` equalled
the one after `set_kv` token for token (51 of 51 ids at 2,002, 64 of 64 at
12,622), as it did on every Spec D truncation gate. The default stays `true`:
the truncation is within the gates and not bit-exact, adds no snapshot of its
own to a side pass (the turn-end payload is paid either way), and its time is
within half a second of the snapshot's at the depths measured. Figures and labels: see Measurements.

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
tokens (6,421 by the engine's count). That is the long wait: 83.5 s on the
Unsloth file and 116.8 s on the mainline one at `d469b74`, about 77 and 55
tok/s (NOT QUIET, 1-minute load 2.03 and 1.54), and two to three times
longer at `700ebab` on a machine under memory pressure (see Measurements).
It writes a `sysprompt-<fingerprint>.kv_raw` checkpoint of 2,901,923,739
bytes to `~/.plank/kvcache`. Every later launch restores the checkpoint
instead, skips that line, and goes straight to `Updating session context...`:
a one-word answer took 6.5 s in total at `d469b74`, against 1 min 30 s for
the cold launch (Unsloth, NOT QUIET). Each launch also leaves a session KV
blob of about the same size (2.92 to 3.12 GB in the smoke runs), even under
`--no-session`, so the cache directory grows by about 3 GB a launch until its
GC runs.

Up to `05788df` the floor was 8,192, and at `-c 8192` the tools system
prompt left no room for any message: plank opened the model, then refused
even `hi` with `user message is too large for --ctx 8192`. The floor is now
13,312 and a smaller `-c` is refused before the model loads (see The floor).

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
PLANK_NO_DS4=1 cargo test -p native-engine --features inkling inklingengine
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
turns with reuse on both files, a snapshot and a divergence, the side-pass
cost at two depths, a tool round trip, a call written as answer text, the
closed-think recovery characterisation) and repeats the Unsloth two-turn test
under `PLANK_INKLING_EXACT=0`, whose log must say `kv_truncates_exactly false`
(every other engine log must say `true`). A `SKIPPED` line fails the run. It prints the
machine load as QUIET or NOT QUIET at the top. The engine's own gates are
`crates/inkling-engine/tools/spec_d_gates.sh <label> all`, whose figure lines
`spec_c_figdiff.sh` compares against a reference run; see `LAYOUTS.md`.

## Measurements

All on one 128 GiB Apple-silicon Mac, Metal, release builds. A figure is
QUIET only when the 1-minute load stayed below about 1.0 from start to end;
none here did, so every figure is NOT QUIET, labelled with the load sampled
before and after its run, and none is a speed claim. Two more things the
load does not show: from 10:44 on 2026-11-29, when it was first sampled, the
machine had 20.0 to 20.6 GB of its 21.5 GB swap in use and 81 to 105 GB
wired (down to 6 to 7 GB wired by 12:21, cause not traced; the interactive
plank below had exited by then, and whether it held a model is not known),
and another
agent's cargo builds ran during the engine-alone runs. Two other processes
sat stopped throughout (a `plank --model flint` and its `pt tune eval`
parent, state T), and an interactive plank in another directory started at
10:32, so it ran beside every `700ebab` smoke launch and the memory figures,
but not beside the engine-alone runs or the `real_tests` run, which ended
before it started. Rows from `d469b74` and `700ebab` (this branch's final
code, measured 2026-11-29) are kept apart: the same launch took two to three
times longer in the later runs, at a similar load, which points at the
memory pressure, not at the code (the inference code did not change between
them).

### Prefill

Measured directly: through plank, the stamped interval from `Updating system
prompt cache...` to `Updating session context...` on a cold launch (it
includes writing the 2.9 GB checkpoint, about a second of `get_kv` and the
write); the engine alone, the `prefill N tok in S s` line of
`examples/chat.rs --bench --ctx 8192` after its warm-up pass.

| path | file | tokens | seconds | tok/s | commit, load (1-min, before / after) |
|---|---|---|---|---|---|
| plank, cold system prompt | Unsloth | 6,421 | 83.5 | 76.9 | `d469b74`, NOT QUIET 2.03 |
| plank, cold system prompt | mainline | 6,421 | 116.8 | 55.0 | `d469b74`, NOT QUIET 1.54 |
| plank, cold system prompt | Unsloth | 6,421 | 153.6 | 41.8 | `700ebab`, NOT QUIET 3.69 / 2.90 |
| plank, cold system prompt | Unsloth | 6,421 | 267.7 | 24.0 | `700ebab`, NOT QUIET 3.44 / 6.39, swap full |
| plank, cold system prompt | mainline | 6,421 | 298.0 | 21.5 | `700ebab`, NOT QUIET 2.90 / 3.87, swap full |
| engine alone, one prefill | Unsloth | 7,051 | 169.9 | 41.5 | `700ebab`, NOT QUIET 10.52 / 12.49 |
| engine alone, one prefill | mainline | 7,051 | 176.6 | 39.9 | `700ebab`, NOT QUIET 10.83 / 3.58 |
| engine alone, 33-token prompt | Unsloth | 33 | 0.313 | 105.5 | `700ebab`, NOT QUIET 11.58 / 10.52 |
| engine alone, 33-token prompt | mainline | 33 | 0.273 | 120.8 | `700ebab`, NOT QUIET 12.49 / 10.83 |

This replaces the earlier "about 55 tok/s, derived" (a 6,379-token
tool-round-trip test took 119.6 s in total, decode included): prefill of a
6,400-token prompt runs at a fraction of the short-prompt rate, from about 77
tok/s (Unsloth) and 55 tok/s (mainline) on the less loaded machine down to
21 to 42 tok/s under load and memory pressure, so the first launch in a home
waits one and a half to five minutes before its first token. plank's adapter
cost against the engine alone is not stated: no pair of runs shared a load
label.

### Decode and first text

| path | file | decode tok/s | first text | load (1-min, before / after) |
|---|---|---|---|---|
| plank `real_tests` two turns | Unsloth | 38.86 turn 1, 30.84 turn 2 | 6.688 s cold, 0.330 s turn 2 | NOT QUIET 3.19 / 4.00 |
| same, `PLANK_INKLING_EXACT=0` | Unsloth | 38.73, 36.51 | 0.437 s, 0.249 s | NOT QUIET 3.19 / 4.00 |
| plank `real_tests` two turns | mainline | 40.88, 43.01 | 0.558 s, 0.235 s | NOT QUIET 3.19 / 4.00 |
| engine alone, 289 steps | Unsloth | 28.14 | 0.315 s | NOT QUIET 11.58 / 10.52 |
| engine alone, 289 steps | mainline | 31.32 | 0.275 s | NOT QUIET 12.49 / 10.83 |
| engine alone, 127 steps after 7,051 | Unsloth / mainline | 25.46 / 30.36 | | NOT QUIET 10.52 / 12.49 (Unsloth), 10.83 / 3.58 (mainline) |

Earlier, at `d632ca3` (NOT QUIET 2.26): Unsloth 45.6 and 49.7, mainline 51.2
and 54.0. Again no ratio: plank's figures were taken at a load of 3 to 4 and
the engine's at 10 to 12, which is why plank looks faster than the engine
under it here.

### End to end (`tools/inkling_smoke.sh`, `-c 16384`)

| launch | file | wall | generate line | max RSS | peak footprint | commit, load |
|---|---|---|---|---|---|---|
| cold (prefills the system prompt) | Unsloth | 1:30 | `prompt=6435 live=6421 reused=6421` | 17.4 GB | 30.9 GB | `d469b74`, NOT QUIET 2.03 |
| with checkpoint | Unsloth | 6.5 s | same | | | `d469b74`, NOT QUIET 2.03 |
| cold | mainline | 2:02 | same | 15.5 GB | 24.3 GB | `d469b74`, NOT QUIET 1.54 |
| with checkpoint | mainline | 6.2 s | same | | | `d469b74`, NOT QUIET 1.54 |
| cold | Unsloth | 2:45 / 4:49 | same | 12.1 / 8.6 GB | 31.1 / 29.7 GB | `700ebab`, NOT QUIET 3.69 / 3.44 at start |
| with checkpoint | Unsloth | 21.3 s / 20.9 s | same | 12.6 / 12.7 GB | 17.1 / 19.2 GB | `700ebab`, same runs |
| tool round trip | Unsloth | 37.7 s / 34.2 s | `6445/6421/6421`, `6529/6501/6501` | 11.8 / 11.9 GB | 18.7 / 21.7 GB | `700ebab`, same runs |
| cold | mainline | 5:23 | same | 7.8 GB | 20.0 GB | `700ebab`, NOT QUIET 2.90 / 3.87 |
| with checkpoint | mainline | 29.1 s | same | 11.0 GB | 16.3 GB | `700ebab`, same run |
| tool round trip | mainline | 3:29 | six passes, each reusing all but the new tool result | 11.2 GB | 18.1 GB | `700ebab`, same run |

Wall is plank's own `total time`. The cold launch's generate line shows full
reuse too, because every launch warms the system prompt before its first
generate; the checkpoint shows only as the missing `Updating system prompt
cache...` line, which both second launches lacked.

On disk, per smoke run: the system-prompt checkpoint was 2,901,923,739 bytes
(Unsloth) and 2,901,923,740 (mainline), and each session payload 2.92 to
3.12 GB (2,947,341,306 bytes after the cold Unsloth launch, 3,121,343,771
after the mainline tool run), against a default `kvcache.maxBytes` of 20 GiB.

### Memory at open (U4)

Checkpoint-restored launches of the Unsloth file in one scratch home
(`700ebab`, NOT QUIET 3.44 / 6.39, swap full):

| `-c` | K/V allocated | max RSS | peak footprint |
|---|---|---|---|
| 8,192 | 3.2 GB | 12.9 GB (12.3 GB in an earlier run) | 18.2 GB (15.4 GB earlier) |
| 16,384 | 6.4 GB | 12.7 GB | 19.2 GB |
| 32,768 | 12.9 GB | 13.0 GB | 24.0 GB |

The 8,192 launches (at `05788df`, before the floor moved) opened the model
and were then refused (see Running it), so they count for memory only. All of these restored the same checkpoint of
about 6,400 positions, so K/V pages committed only when written would add
nothing between them. From 8,192 to 32,768 the K/V allocation grows by 9.7
GB and the peak footprint by 5.8 GB (or 8.6 GB against the earlier 8,192
sample): most of the allocation is charged to the process at open, whether
or not it is written. The resident size does not follow it, and is no guide
here: these are single samples on a machine whose pager was squeezing every
process (the same cold launch's max RSS read 17.4, 12.1 and 8.6 GB in three
runs while its peak footprint held at 29.7 to 31.1 GB), so read them within
2 to 3 GB.

### Side passes and truncation

`unsloth_side_pass_cost_at_two_depths`, both ways in one process:

| depth | snapshot | get_kv + set_kv | sync_to_prefix | follow-up | run, load |
|---|---|---|---|---|---|
| 2,002 tokens | 914,544,981 B | 0.440 + 0.098 = 0.538 s | 0.403 s | ids 51/51 equal | `d144148`, NOT QUIET 1.73 at start |
| 12,622 tokens | 5,726,962,805 B | 1.313 + 0.672 = 1.985 s | 2.272 s | ids 64/64 equal | `d144148`, same |
| 2,002 tokens | 914,544,981 B | 0.408 + 0.100 = 0.508 s | 0.576 s | ids 51/51 equal | `700ebab`, NOT QUIET 3.19 / 4.00 |
| 12,622 tokens | 5,726,962,805 B | 1.218 + 0.474 = 1.692 s | 2.130 s | ids 64/64 equal | `700ebab`, same |

At 2,002 tokens the two are a tie (each was faster in one run); at 12,622
the snapshot way was faster in both, by 0.29 s and 0.44 s, for a 5.73 GB
copy. Truncation in the snapshot test (`700ebab`): the turn after a
divergence, truncated from 85 to 25 tokens, took 2.357 s including its generated
reply (1.551 s at `d144148`); `get_kv` at 85 tokens 45,726,321 bytes in 0.171 s,
`set_kv` 0.011 s.

### What the default build pays for Inkling

The feature is on by default, so its cost falls on every build. Clean
`PLANK_NO_DS4=1 cargo build --release --locked` in fresh target directories,
with the defaults and with the defaults minus `inkling` (`--no-default-features
--features use_obscura,builtin_editor,docparse,images,plugins,gemma,flint`),
the user's `kache` rustc wrapper switched off (`RUSTC_WRAPPER=` and
`CARGO_BUILD_RUSTC_WRAPPER=`) so nothing came from a compile cache, at
`700ebab`, 2026-11-29, on battery power, two pairs run back to back:

| build | order | wall | user + sys CPU | binary | load (1-min, before / after) |
|---|---|---|---|---|---|
| with `inkling` | pair 1, first | 109.5 s | 1,337 + 77 s | 169,106,096 B | NOT QUIET 7.61 / 14.24 |
| without | pair 1, second | 127.0 s | 1,500 + 87 s | 166,944,992 B | NOT QUIET 14.24 / 16.93 |
| without | pair 2, first | 120.9 s | 1,530 + 89 s | 166,944,992 B | NOT QUIET 13.40 / 15.34 |
| with `inkling` | pair 2, second | 149.8 s | 1,656 + 103 s | 169,106,096 B | NOT QUIET 15.34 / 19.23 |

The binary grows by 2,161,104 bytes (2.1 MiB, 1.3%) with the feature. The
build time difference is not measured in any useful sense: in each pair the
second build was the slower one, by 17 s and 29 s, whichever it was, so the
order and the rising load (the builds' own and others') outweigh whatever
`inkling-engine` adds. With the wrapper on, the same two builds took 109.2 s
and 94.7 s, and their binaries were 33,024 bytes smaller each (169,073,072
and 166,911,968 bytes; the cause of that difference was not traced).

Linux: `PLANK_NO_DS4=1 cargo check --target x86_64-unknown-linux-gnu` with the
default features does not get past the C build scripts on this Mac (`ring`,
`aws-lc-sys`, `libz-sys`, the `tree-sitter` grammars need
`x86_64-linux-gnu-gcc`), and neither does `--no-default-features --features
gemma,flint,inkling`, since `ring` is not optional. `inkling-engine` alone
checks for Linux (`cargo check -p inkling-engine --features candle --target
x86_64-unknown-linux-gnu`). The full default Linux build is proven only by
CI's Linux job.
