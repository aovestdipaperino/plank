# plank Architecture

plank is a Rust port of the `ds4_agent` reference (a single-file C agent for the
DeepSeek V4 Flash model). It is a **functionality-by-functionality** port, not a
line-by-line translation: each C section became an idiomatic Rust module with
its own tests, while preserving the model-facing behavior (prompt shape, tool
protocol, output formats) that the model was trained on.

The C reference lives in the `refs/ds4` git submodule and is the source of truth
for wire formats and prompt text.

## Design principles

- **Narrow engine surface.** All inference sits behind the `Engine` trait, so
  the agent, UI, and tools never touch model internals. A stub `EchoEngine`
  keeps the whole app runnable without a model.
- **Sink-agnostic rendering.** Model output flows through a streaming pipeline
  whose final destination (stdout, or a Ratatui buffer) is a swappable sink.
- **Preserve model-facing formats.** Tool output framing, the DSML tool-call
  syntax, and the system prompt are reproduced verbatim from the C reference.
- **Correctness before cleverness.** The KV cache reuses only a genuinely
  matching token prefix; a stale disk checkpoint is rebuilt, never trusted.
- **The log-everything invariant.** Anything that reaches a model request must
  be reconstructible from the session log — either as a transcript entry, or
  as the separately-fingerprinted system prompt. `/fork`, `/clone`,
  `/rollback`, `/checkpoint`, `/branch`, `/resume` and `/repro` all replay the
  transcript, and a replayed transcript that differs from the recorded one
  produces a KV prefix that silently disagrees with the blob on disk. This is
  the text-level analogue of the KV discipline in `docs/KV-CACHE.md` (a
  blob's embedded signature is the sole trust input): the same rule applied to
  text instead of tensors. Where content is injected at request-assembly time,
  log the *rendered* text as a system-role transcript entry at the moment it
  is injected, rather than recomputing it at replay time. Deliberate
  exceptions are recorded in `FINDINGS.md` with the reason.

## Layers

```mermaid
flowchart TD
    main[main.rs<br/>CLI parse, engine selection]
    subgraph frontend [Front-ends]
        tui[tui + ui::run_tui<br/>Ratatui full-screen]
        plain[ui::run_repl_plain<br/>piped / headless]
    end
    agent[ui::Agent<br/>turn loop, slash commands]
    pipeline[viz + render<br/>streaming display]
    tools[tools<br/>files, edit, search, bash, web]
    session[session + compact + sysprompt<br/>transcript, persistence]
    engine[engine::Engine trait]
    ds4[ds4engine + ffi<br/>real ds4 model]
    native[nativeengine<br/>NativeEngine adapter]
    gemma[gemmaengine<br/>Gemma 4, feature gemma]
    flint[flintengine<br/>Flint, feature flint]
    inkling[inklingengine<br/>Inkling 2, feature inkling]
    echo[EchoEngine<br/>stub]
    profile[profile.rs<br/>active --profile spec]

    main --> frontend
    frontend --> agent
    agent --> pipeline
    agent --> tools
    agent --> session
    agent --> engine
    engine --> ds4
    engine --> native
    native --> gemma
    native --> flint
    native --> inkling
    engine --> echo
    ds4 --> cengine[(refs/ds4 C engine<br/>Metal)]
    gemma --> gcrate[(crates/gemma-engine<br/>candle: Metal or CPU)]
    flint --> fcrate[(crates/flint-engine<br/>NVFP4 on Metal or CPU)]
    fcrate --> gcrate
    inkling --> icrate[(crates/inkling-engine<br/>Metal only)]
    profile -.-> session
    profile -.-> tools
    profile -.-> agent
```

## The turn lifecycle

A "turn" is one user prompt driven to a settled answer. The agent generates,
runs any tool calls the model emitted, feeds the results back, and repeats until
a generation produces no tool calls. At the end of a turn (and on interrupt,
once the transcript is consistent with the engine state) the agent flushes KV
state to disk: the session payload when the transcript changed, and a new
ladder rung when one is due — see **Per-session KV payloads** below.

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent
    participant E as Engine
    participant V as Stream pipeline
    participant T as Tools

    U->>A: prompt
    A->>A: maybe compact / re-inject system reminder
    loop until no tool calls
        A->>E: generate(transcript)
        E-->>V: Prefill progress + Text tokens
        V-->>U: styled output (banners, gray thinking)
        E-->>A: stats + parsed tool calls
        alt tool calls present
            A->>T: dispatch(calls)
            T-->>A: observations
            A->>A: append <tool_result> to transcript
        else no calls
            A-->>U: final answer
        end
    end
```


## Where `~/.plank` lives (`home.rs`)

Everything user-scoped — models, sessions, plugins, skills, settings, the
trust store, logs — hangs off one directory, and `home::plank_home_in` is the
only place that decides where it is. Normally it is `$HOME/.plank`. When a
machine has no `$HOME/.plank` but does have a shared `/Users/.plank`, plank
uses that instead, so several accounts on one box share a single ~87 GB model
set and one plugin install. The shared directory is never created: with
neither present, a fresh install still lands in `$HOME/.plank`, so plank never
writes outside the user's own home unless an administrator put the shared
directory there first.

The fallback applies only when the caller's `home` really is this process's
`$HOME`. Every function that takes a `home` parameter as a hermetic test seam
keeps getting `home/.plank` verbatim, so a test with a temp home can never
pick up the machine's shared directory and pass or fail by accident.

Project-scoped `./.plank` is a different thing and is unaffected.

## Module reference

### Model families (`gguf.rs`, `engines.rs`, `trace_stream::syntax`)
plank supports two DeepSeek model families and tells them apart three times, from three
different sources, because each answer is needed at a different moment.

A third family, Gemma 4 (`ModelFamily::Gemma`, `ToolSyntax::Gemma`,
`.gemma.kv` transcripts), runs on its own engine rather than the C one.
`gguf::family_of` recognises it by `general.architecture == "gemma4"`. For a
catalog engine that has not been downloaded yet, the entry's
`"family": "gemma"` hint (`gemma4-e4b`, `gemma4-12b`) does the same job,
because there is no header to read. The dialect follows from the reported
shape name (`Gemma 4 …`), as it does for the other families. See
`docs/GEMMA.md`.

A fourth family, Flint (`ModelFamily::Flint`, `ToolSyntax::Flint`,
`.flint.kv` transcripts), runs on the same native engine adapter as Gemma.
`gguf::family_of` recognises it by `general.architecture == "flint"`, the
`flint` catalog engine carries a `"family": "flint"` hint for the same reason
as the Gemma ones, and the shape name the engine reports (`Flint …`, from
`general.name`) selects the dialect. See `docs/FLINT.md`.

A fifth family, Inkling (`ModelFamily::Inkling`, `ToolSyntax::Inkling`,
`.inkling.kv` transcripts), runs on the same adapter over a different session.
`gguf::family_of` recognises both of its layouts, `general.architecture` of
`inkling2_loop` (mainline) and `inkling2` (Unsloth). The two catalog engines,
`inkling2-mini` and `inkling2-mini-q8`, carry a `"family": "inkling"` hint for
the same reason as the others, and the shape name the engine reports
(`Inkling …`) selects the dialect. The engine is Metal only, so off macOS or
with `--cpu` opening one answers "Inkling needs Metal on this build" and the
picker dims both entries with the reason. See `docs/INKLING.md`.

A `family` hint the build does not know is never taken for DeepSeek: the
engine menu (`enginefit::fit_of`) shows such an entry disabled, as "needs a
newer plank", so a catalog published ahead of a release cannot send an
older binary to download a model it would then fail to open. A known native
family whose feature is compiled out reads "built without gemma" or "built
without flint".

The second family is DeepSeek V4.1 Flash. It is not a revision of V4 but a
separate model: different weights, tokenizer and vision encoder, and its own
DSML dialect (the same markers respelled with a leading space). Nothing
captured under one family may be replayed under the other, so the split runs
all the way down — `ModelFamily::Ds4`/`Ds41`, `ToolSyntax::Dsml`/`Dsml41`,
and `.ds4.kv`/`.ds41.kv` transcripts.

Retiring a family is a third thing, neither supporting it nor deleting it.
plank once served Qwen3.8-Flash-Next; upstream removed its Metal kernels, so
the support is gone — no Cargo feature, no flag, no dialect, no manifest. What
remains is `gguf::RETIRED_MODEL_PREFIXES`: `ModelFamily::for_model_name`
answers `None` for a retired shape name, and because `session::blob_family`
routes through it, `blob_family(meta) == Some(family())` can never hold for a
blob captured under one. `.qwn.kv` transcripts and their bodies are therefore
**inert** — never listed, never swept, never restored. That `None` is the
data-safety guarantee, not an oversight: folding a retired name into `Ds4`
would hand one model's KV cache to another. It is meant to stay unmatchable.

`gguf::family_of` reads a model's own `general.architecture` — matching
`deepseek41` whole, exactly as the C's `config_validate_model` does, since V4's
`deepseek4` is not a prefix match away — and is the only answer available
*before* `ds4_engine_open`. It has to be: the companion GGUF goes in `mtp_path`
and must be populated before that call, while only the V4 set ships a drafter
to put there at all. Opening twice to ask the engine is not an option — the
first open pays the whole residency cost. It also decides the vision skip, the
side-artifact downloads, and the transcript extension.

`Ds4EngineOptions` (`crates/local-inference-engine/src/ffi.rs`) mirrors the C `ds4_engine_options`
field-for-field, and is declared through a macro that also emits the field-name
list `tests/c_parity.rs` checks against `refs/ds4/ds4.h`. The guard is there
because the failure it catches is silent: when a field was dropped from the
middle of the C struct and plank's mirror kept it, every later field shifted
eight bytes and `--ssd-streaming` stopped reaching the engine with no error
anywhere. A field added, removed or reordered in the C now fails the build.

`ToolSyntax::for_model_name` reads the shape name the engine reports *after*
opening, and selects the tool-call dialect: the tools prompt, the parser, the
syntax reminder, and the model-visible error text. It lives in `trace-stream`
because the renderer needs it and that crate cannot depend on plank; `From` is
the single place the two enums are reconciled.

`engines.rs` scopes everything on disk per named engine: catalog entry,
staging directory, install slots (`main`/`mtp`/`vision`), installed record,
job file, remote URLs. Engines share no artifact, staging or install state,
because the invariant that makes a swap safe is per-engine: the staged
`<engine>.installed.json` moves last, so its presence proves that engine's set
landed, and one shared staging area would let a half-staged download of one
engine read as proof about another. The helper's bookkeeping under
`~/.plank/downloads/` is machine-wide on purpose, since only one download runs
at a time: `state.json`, `declined` and `lock` are shared by every engine.
`manifest-check`, which records when the catalog was last fetched, lives one
level up at `~/.plank/manifest-check`, also shared by every engine.

Every engine in `engines.json` is managed this way, keyed by its own
monotonic `version`; `ds4vision` is the catalog's `default` and is what a
fresh install resolves to with no `--model` given. V4.1 (`ds41`) is a named
engine like any other, reached with `--model ds41` or by pointing `-m` at a
V4.1 GGUF path directly. Loaded by path, the family, dialect and transcript
extension still follow from the file, but a bare path has no install paths:
plank neither downloads nor upgrades it, and looks up no companions beside it.
The exception is a path to a managed engine's main file under another name
(compared canonicalized, or by inode), which selects that engine outright. An engine whose
remote fetch 404s or times out is treated like being offline: nothing
printed, nothing offered, and the 24-hour check file stamped before the fetch
so it is not retried until tomorrow.

- `enginefit.rs` — which engines fit this machine, and why not; pure.
- `enginepick.rs` — the pre-launch engine menu (and `/engines`, which restarts
  into it with `--pick-engine`). Esc on the wait screen leaves the download
  running. A staged set for the *selected* engine is installed at the next
  launch, before the menu; a staged set for another engine is only announced
  at launch and is installed when it is picked.

The downloader (`downloader.rs`) fetches in one stream per file by default.
With `HF_API_KEY` set, requests to Hugging Face hosts carry the bearer token
(never any other host) and each artifact is fetched as `HF_PARALLEL_RANGES`
(4) concurrent ranges, with a `.chunks` sidecar recording completed ranges so
a resume skips them and a final full-file SHA-256 rehash verifying the
assembled result.

### Weight deltas (`ggufdelta.rs`, `crates/gguf-delta`)
A `.ggd` file is the difference between two GGUF files of identical layout —
same metadata, same tensor table — as the changed byte spans, each stored as a
deflate-compressed byte-wise `(target - base) mod 256` difference. Quantized
weights nudged by a small edit (an abliteration touches 33 of 1328 tensors)
compress far better this way than the raw target bytes do: ~440 MB for a
1.18 GB span. The format, its reader and writer, and the small GGUF layout
reader they need live in the `gguf-delta` workspace crate, published on its own;
`ggufdelta.rs` is plank's side.

`plank -m file.ggd` loads a delta as the model it derives. The engine cannot
apply it in memory — `model_open` in `refs/ds4/ds4.c` maps the model read-only
and, on Metal, `MAP_SHARED`, then wraps slices as no-copy `MTLBuffer`s — so
`ggufdelta::resolve` APFS-clones the base into `~/.plank/models/patched/`
(`clonefile(2)`, instant, sharing every untouched block), writes the changed
spans into the clone, and `main::parse_config` swaps the clone's path in for
the configured model before anything reads a header. Everything downstream
sees an ordinary GGUF. The clone is reused across launches when its `.json`
sidecar names the same delta hash; a base on another volume falls back to a
full copy with a warning. Neither the base nor the delta is ever opened for
writing.

The delta records its base's filename and `general.*` metadata, never a
path: a `.ggd` sits beside its base, so the pair moves together. Lookup tries
`<ggd dir>/<base_name>`, then `~/.plank/models/<name>`, then the default
model path, accepting only a file
whose size and header hash match; every chunk additionally checks a hash of
the base bytes it replaces, so the wrong base fails at the first chunk.

When the base found is a managed engine's main, `main::finish_selection`
passes the selection through `engines::inherit_companions_in`: it takes that
engine's `id`, `mtp` and `vision` but keeps `managed_main` false, so the
companions are fetched on demand as for the engine itself while the patched
clone is never offered for download or upgraded. A delta on any other base
gets no companions, like a bare path.

KV caches are shared between base and derived weights on purpose: the engine
reports one shape name for both and nothing here changes it, so the sysprompt
snapshot, checkpoints and rungs are all reused. The only visible trace of the
delta is the startup line. The crate's `ggd` binary (`ggd create`, `ggd
info`) creates and inspects deltas; plank itself only loads them. A second
crate, `gguf-delta-ffi`, wraps the same API as a C library with a header and a
`ctypes` Python package, so other loaders can materialize a delta into a GGUF.

### Agent core (`ui.rs`, `worker.rs`)
Owns the `Agent` struct (engine, session, tools, system prompt, trace) and the
turn loop (`run_turn` / `worker_turn`). Hosts the two interactive front-ends and
the slash-command handlers. Also holds `render_transcript`, which flattens the
message list into the `[system]`/`[user]`/`[assistant]` text the engine tokenizes.

In the TUI, each turn runs on a scoped worker thread (the C's "Model Worker
Thread" split): the worker owns the agent — generation, tool dispatch,
compaction — and reports over an mpsc channel of `worker::UiEvent`s (the
`RenderSink` calls made by its stream renderer, plus log lines and status
snapshots). The UI thread stays in a real event loop: the next prompt remains
editable while the model runs, Enter queues it (the worker drains queued lines
into the transcript between tool rounds, like the C's `queued_user_drain`;
lines left over when the turn settles start a fresh turn), and Esc/Ctrl-C set
a shared interrupt flag. The plain line REPL keeps the synchronous inline
loop — with piped stdin there is no live input to multiplex.

- `goal.rs` — `/goal` autonomous loop: iteration state, adjudication prompt, and verdict parsing. Pure logic; `ui.rs` drives it from both front ends.

### Engine abstraction (`engine.rs`, `crates/ds4-engine` (`ds4engine.rs`), `crates/native-engine` (`nativeengine.rs`, `gemmaengine.rs`, `flintengine.rs`, `inklingengine.rs`), `crates/local-inference-engine`, the engine plugin crates, `crates/ds4-engine/src/snapshot.rs`)
- `engine.rs` — the `Engine` trait (`generate` over `Prompt::{Flat, Structured}`,
  `warm_reset`/`warm_append`/`warm_sync`, `get_kv`/`set_kv`, `count_tokens`,
  `ctx_size`, plus `generate_aside` /
  `supports_aside` for mid-generation asides and `snapshot_kv` / `restore_kv`
  for checkpoints), the event types (`EngineEvent::{Prefill, Text}`), options,
  stats, and the `EchoEngine` stub. Trait methods default to unsupported so
  non-ds4 engines opt in only to what they support.
- `crates/local-inference-engine` — local inference as its own crate. Its
  `Model`/`Session` API serves every family, routing on the GGUF's
  `general.architecture` (`Family::of`): `gemma4` to `crates/gemma-engine`
  (feature `gemma`), `flint` to `crates/flint-engine` (feature `flint`; both
  are the crate's default features), the rest to the C engine. For the C engine it holds the build of
  `libds4core.a`, `ffi.rs` (raw declarations for the subset of the ds4 C API
  plank uses: engine open/close, chat-template tokenization, session
  sync/sample/eval, speculative decode, KV snapshots; re-exported as
  `plank::ffi`), `metal.rs` (the kernel table and its lookup), and the
  backend's own safe types in `ds4`. The declarations always
  compile; calling them links only under the `ds4_engine` cfg.
  `Ds4EngineOptions` mirrors the C `ds4_engine_options` **positionally**, so a
  field inserted mid-struct upstream shifts everything after it with no compile
  error; `ffi::tests` pins every offset and the struct size against `offsetof`
  on the checked-out header.
- `speeds.rs` — per-model prefill, generation and tool-dispatch totals for the
  current session (tokens and wall-clock seconds), printed in the exit message
  as a time plus the session average rate for each phase. Session-scoped and
  never persisted.
- `crates/ds4-engine/src/ds4engine.rs` (re-exported as `plank::ds4engine` under the `ds4_engine` cfg) — the safe wrapper, split (issue #28) into `Ds4Model` (immutable
  `Arc`-shareable weights / tokenizer / Metal queue) and `Ds4Session` (one live
  FFI session, its KV suffix + cursor, implements `Engine`). The single-owner
  path is a `Ds4Session` over a solely-owned `Ds4Model`; it keeps one live session
  across turns so `ds4_session_sync` reuses the cached KV prefix and only prefills
  the new suffix. With speculation enabled (`--mtp`) and greedy sampling, the decode loop drives
  `ds4_session_eval_speculative_argmax` instead of one `ds4_session_eval` per
  token — the only entry point that consumes drafts, and the reason configuring
  the engine for speculation is not on its own enough to get any benefit from it.
- `nativeengine.rs` (in `crates/native-engine`, re-exported as `plank::nativeengine`; the Gemma and Flint families below live there too) — `NativeEngine<F: NativeFamily>`, the one `Engine`
  implementation for models that run in native Rust. The live session is a
  `NativeSession` (a trait: gemma-engine's `Session` for Gemma and Flint, the
  Inkling engine's `OwnedSession` behind `InklingSession` for Inkling). It owns the model, the
  live session and the token transcript, and does everything that does not
  depend on the chat format: span reconciliation, exact truncation,
  `kv_reuse_probe`, snapshots (`get_kv`/`set_kv`), the warm walk, sampling,
  and `default_ctx`, the RAM-sized default window. A `NativeFamily` supplies
  the rest: opening the model, rendering a section to tokens, the generation
  prefix, stop ids, stream translation, a logit filter, an optional default
  context cap, the prefill chunk size at a given depth, whether a truncation
  counts as exact (`truncates_exactly`) and what closes a cut-short reply
  (`reply_closing`).
  `make_local_engine` routes a Gemma or Flint model here under either cfg.
- `gemmaengine.rs` (`crates/native-engine/src/gemmaengine.rs`) — `GemmaFamily` and `GemmaEngine`
  (`NativeEngine<GemmaFamily>`), Gemma 4 behind `Engine` (feature `gemma`,
  default on). Unlike `Ds4Engine` it needs neither `refs/ds4` nor macOS. It
  keeps the ds4 engine's transcript discipline: the leading sections that
  match recorded spans keep their tokens verbatim, and only the rest is
  rendered and tokenized. Gemma's KV truncates exactly, so a prompt that
  diverges anywhere keeps the KV up to that token, and `kv_reuse_probe`
  reports `live == common`. `ThinkTranslator` streams the
  `<|channel>thought…<channel|>` block as `<think>…</think>`
  (`Engine::emits_think_tags`). The format, the rulings and the v1 limits
  are in `docs/GEMMA.md`.
- `crates/gemma-engine` — the native-Rust Gemma 4 inference crate, on candle
  0.9 (Metal on macOS, CPU elsewhere; no C anywhere in its tree).
  `template.rs` is the pure chat format, compiled without the `candle`
  feature so plank's tests cover it without a model. It renders each section
  from its own text and the previous section's kind, and the `<turn|>`
  closing a model turn is rendered by the next user section. `tokenizer.rs`
  is the GGUF tokenizer, with trusted and plain encoding. `model.rs` is the
  quantized forward pass, with a row-lookup `QEmbedding` for the per-layer
  table. `kv.rs` is the prefix-truncatable KV, which keeps every position on
  sliding layers. `session.rs` holds the live session, with chunked prefill
  and truncate. `sample.rs` is the sampler. `tests/reference.rs` checks the
  forward pass against llama.cpp; it is opt-in through `PLANK_GEMMA_GGUF`.
- `flintengine.rs` (`crates/native-engine/src/flintengine.rs`) — `FlintFamily` and `FlintEngine`
  (`NativeEngine<FlintFamily>`), Flint behind `Engine` (feature `flint`,
  default on). It renders with `flint_engine::template`, turns the tools
  block that the system text carries between the `sysprompt::FLINT_TOOLS_OPEN`
  and `FLINT_TOOLS_CLOSE` fence lines into the template's tools turn, applies
  the GGUF's `top_k` before the shared sampler, sizes each prefill chunk so one f32 attention score copy
  stays within 2 GiB (`chunk_for`), and refuses a file larger than the Metal
  device's `maxBufferLength`. The format, the decisions behind it and the v1
  limits are in `docs/FLINT.md`.
- Engine plugin crates — `crates/engine-api` (the `Engine` seam and the
  small shared types), `crates/engine-protocol` (frames and messages),
  `crates/engine-host` (`serve` any `Engine` on stdio), `crates/engine-client`
  (`PluginEngine`, re-exported as `plank::pluginengine`) and
  `crates/flint-plugin` (a standalone Flint host binary that links neither
  the root crate nor the C engine). Opt-in only: `PLANK_ENGINE_HOST=1` runs a
  Gemma model in a `plank --engine-host` child and
  `PLANK_FLINT_PLUGIN=<path>` runs Flint in that binary; see
  `docs/ENGINE-PLUGINS.md`.
- `crates/native-engine/src/inklingengine.rs`: `InklingFamily` and `InklingSession` (feature
  `inkling`, default on; the engine itself is macOS only). `InklingSession`
  puts one `crates/inkling-engine` `OwnedSession` behind `NativeSession`:
  its K/V is allocated at open, its truncation replays up to 64 tokens (within
  the engine's truncation gates, not bit-exact), a failure that cannot be
  undone poisons it and the adapter swaps in a fresh empty one, and its
  snapshot is the engine's `PLIK` blob. `InklingFamily` renders the template's
  messages, turns the tools fence into one `tool_declare` message, translates
  the reply's blocks (thinking to `<think>`, a tool block to Flint's text
  stanza) and sizes the window by RAM (`default_window`, at most 32,768; the
  budget is `crates/native-engine/src/inklingbudget.rs`, shared with the engine menu; the root's `src/inklingbudget.rs` re-exports it and keeps `prompt_problem`). Both are
  generic over an `InklingSeq` trait so a scripted fake runs the whole adapter
  in `cargo test --lib`. `kv_truncates_exactly` is true by default and
  `PLANK_INKLING_EXACT=0` makes it false. Details in `docs/INKLING.md`.
  The engine's one hook into the root is `inklingengine::set_interrupt_poll`, which `interrupt::install` registers so a truncation replay can stop on Ctrl-C; the real tools prompt is pinned in `crates/native-engine/tests/fixtures/inkling_tools_prompt.txt`, which `tests/inkling_engine_root.rs` checks against `sysprompt` (regenerate with `PLANK_REGEN_FIXTURES=1`).
- `crates/inkling-engine`: the native-Rust Inkling-2-Mini inference crate:
  GGUF loading for both layouts, a scalar reference, the Metal forward pass
  and decode graph, and `api::OwnedSession`, a session that keeps its model
  alive through an `Arc`. `snapshot.rs` is the `PLIK` format, `chat.rs` the
  template's pieces, and the `testgguf` feature a tiny tokenizer header and
  chat model for dependents' tests. Layouts, tolerances and gate logs are in
  its `LAYOUTS.md`.
- `crates/flint-engine` — the native-Rust Flint inference crate. `nvfp4/`
  holds the NVFP4 (ggml type 40) block decoder and its Metal and CPU matmul
  kernels; `model.rs` is the MoE forward pass, which holds a `Mutex` on Metal
  for a whole `forward`; `tokenizer.rs` and `template.rs` are the GGUF's
  tokenizer and transformers-rendered chat format. It reuses gemma-engine's
  generic `Session` (snapshot magic `PLFK`), KV and sampler.
  `tests/reference_model.rs` checks the tokenizer and the forward pass
  against llama.cpp and an f64 NumPy oracle; it is opt-in through
  `PLANK_FLINT_GGUF`.
- `crates/ds4-engine`: a leaf crate holding the ds4 C-engine wrapper
  (`ds4engine.rs`, `Ds4Model`/`Ds4Session`/`Ds4Engine`) with the pieces only it
  uses: `snapshot.rs`, the slice scheduler `slice.rs`, the `cbuf.rs` C-buffer
  helper and, on unix, the `ds4chatter.rs` stderr filter. It depends on
  `engine-api`, `trace-stream` and `local-inference-engine` and never on the
  `plank` package (`tests/dependency_guard.rs` enforces it). The root
  re-exports `ds4engine` under `#[cfg(ds4_engine)]`, so `plank::ds4engine::*`
  paths are unchanged; the crate's own `build.rs` derives the same cfg from
  `DEP_DS4CORE_ENGINE`. The root's remaining engine-side facilities
  (system-prompt access, pressure and interrupt call-outs) reach the crate
  through `engine_api::hooks`. `host.rs` (`EngineHost`) and `ds4web.rs` stay in
  the root.
- `crates/ds4-engine/src/snapshot.rs` — the safe KV snapshot primitive: `SessionSnapshot`
  (`capture`/`restore`/`as_bytes`/`restore_bytes`) over the FFI, plus an
  unconditional-restore `RestoreOnDrop` guard. Shared by `generate_aside`,
  `/checkpoint`, and per-session KV payloads.

### GPU yield (`gpuyield.rs`)

A child command can need the GPU the loaded model occupies (`mex`, which runs a
diffusion model on Metal, is the first). plank sets `PLANK_GPU_YIELD=1` in
every bash job so a tool knows plank can step aside, and
`PLANK_GPU_YIELD_FILE` naming a signal file for that run alone
(`gpuyield::signal_path`: `$TMPDIR/plank-gpu-yield-<uid>/signal-<nonce>`,
the directory created or tightened to 0700 and refused unless it is a real
directory this user owns; the file is never created by plank). A command asks
for the GPU by writing one line into that file, whatever its exit status, or
by exiting 75 and printing a line starting with `GPU not available`. The file
is the primary signal because models pipe almost everything, and in
`mex x 2>&1 | tail -20` the shell's status is `tail`'s 0, which hides the 75.

Detection lives at the bash layer: a foreground `bash` call whose command ended
inside the call leaves a `ForegroundExit` on `BashJobs::last_foreground`, with
the exit status, the signal line (`gpuyield::take_signal`, which reads at most
4 KiB, keeps the first non-blank line for the notice, and deletes the file
whatever it held), whether that or the whole output file (not the head the
observation shows) having the marker at a line start asks for the GPU, and the
sandbox decision the run used. A job still running when the call returns keeps
its signal path until it is reaped, and `BashJob`'s drop deletes the file, so a
background job that signals is never retried and leaves nothing behind.
`Agent::dispatch_tool`, the per-call path of `run_tool_calls`, reads it. That
seam is shared by `run_turn` (plain REPL and every headless mode),
`worker_turn` (TUI), sub-agent rounds and fan-out rounds; a stanza goes call by
call only while a cycle is armed, otherwise `dispatch_all` runs unchanged.

The cycle (`gpuyield::run_cycle` over the agent as a `CycleHost`) runs inside
the turn, on the thread that owns the agent, so no memory or suggestion pass
can be touching the engine:

1. a notice through `ToolContext::publish_status` (stderr when headless);
2. `get_kv` into a nonce-signed file in the temp directory, freeing the RAM on
   unified memory;
3. the engine swapped for an `UnloadedEngine` placeholder and dropped. Only
   `Ds4Model`'s drop calls `ds4_engine_close`, which frees the Metal state and
   releases the instance lock the C took in `ds4_engine_open`; the
   `Ds4Session`'s drop frees its live session and the System-1 decision
   session. `Engine::can_release_gpu` is true only when that session is the
   model's sole `Arc` owner, since forks for asides are call-scoped;
4. the same call dispatched once more, with the first run's sandbox decision
   replayed and `BashJobs::wait_to_exit` set, so the call waits for the
   command to exit (its own timeout and a user interrupt still end it) rather
   than returning `status=running` after `refresh_sec`; being a new job it
   gets a fresh signal path, its result is what the model sees, and it never
   cycles again;
5. the `ReopenFn` that `make_local_engine` built from the exact resolved
   parameters (companion retry included). It first checks that the model, the
   DSpark draft model and the vision encoder are readable regular files
   (`gpuyield::check_model_files`) and probes the lock, because the C calls
   `exit(1)` on a file it cannot map and `exit(2)` on a contended lock; then
   `set_trusted_system_prefix`, `set_think_mode`, and `set_kv`.

Before step 3 the session is saved through the normal save path, with the
prefixes a provider sidechain parked beside its parent engine put back and
anything past the outermost sub-agent fork cut off, so `/resume` can recover
if the process dies in the C. Steps 3 and 5 run with fd 2 appended to
`~/.plank/gpu-yield.log` (`stderrline::logging_to`, restored by a drop guard),
and while the reload runs an `atexit` hook is armed: should the C `exit`
anyway (a failure the checks do not foresee, or a plank that took the lock
between the probe and the open), it restores fd 2, resets the terminal the TUI
left in raw mode on the alternate screen, and prints the log's last line.
Making `ds4_engine_open` return an error instead is the lasting fix, and lives
in `refs/ds4` (`FINDINGS.md`).

A missing or refused snapshot leaves the fresh engine empty and re-warms the
tiers from their disk checkpoints (`rewarm_after_reset`), so nothing but bytes
captured a moment earlier is ever restored. A failed reopen keeps the
placeholder, whose `generate` errors, and owes a reload (`GpuYield::pending`,
holding only the snapshot, whose file goes when it is dropped). The retry runs
at the next top-level turn start, never inside a sidechain, and looks the
placeholder up by `Engine::is_gpu_placeholder` before calling the factory,
because a sidechain unwinding moves it: a parked parent returns to
`Agent::engine`, a sidechain's local engine goes into `alt_engines`. With no
placeholder left the reload is dropped. While one is owed, the idle slot runs
no memory or suggestion pass. A turn runs at most two cycles
(`GPU_YIELD_CYCLES_PER_TURN`); a third request gets its first result with a
note, which is also what bounds a tool that writes its signal file on every
run. The re-run is an ordinary dispatch, so tool hooks fire for both runs.
The local engine can be `Agent::engine`, the `EngineKey::Local` alternate under
a provider main agent, or a parent parked in `Agent::parked_engines` while a
provider sidechain runs. The user's `!` and `!!` escapes get the same cycle
through `Agent::run_bang`: `run_immediate` exports both variables too, with a
fresh signal path per call, and hands back the signal line it read and deleted
as `ImmediateOutput::gpu_signal`, and the
cycle's re-run step is a `CycleRerun` the agent's host is generic over, the
tool call's re-dispatch (`ToolRerun`) or the escape's second `run_immediate`
through the front end's `BangIo` (`BangRerun`; console lines, or the TUI log
redrawn on the UI thread, which stays blocked through the reload), so save,
release, reopen, restore and the retry are one code path. An escape runs
between turns: one cycle each, outside the per-turn cap, skipped with a note
if ever reached inside a sidechain. Background jobs, a local engine inside a
fan-out slot and `plank serve` are not covered.

The model can also ask before a command runs. `bash` accepts an extra
`suspend_model` parameter (`tools::bash::suspend_model_requested`: `true`, `1`
or `yes` in any case), which the trained bash schema deliberately does not
declare, because that schema must stay byte-identical to the C. Both parsers
already pass an unknown parameter through, so only plank's prompt changes: a
short `# GPU commands` note (`sysprompt::GPU_SUSPEND_NOTE`) with the call form
in the model's dialect goes after the working style, inside the trusted span
on DSML (so V4.1 respells it with the rest), and only when `new_agent` holds a
`ReopenFn`, so the Tier 1 fingerprint differs between a local and a provider
launch but never within one. `Agent::dispatch_tool` routes such a call to
`dispatch_suspended_bash`, which runs `gpuyield::run_suspended`: the same
cycle body as `run_cycle` with its own notice and the `ToolRerun` as the
command's only run, sandbox decided as usual. It counts against the per-turn
cap and, since `ToolRerun` drops the `ForegroundExit`, a run that signals for
the GPU anyway is returned, not cycled. With no releasable slot (Echo, a
provider, a remote engine, a reload still owed), a self-backgrounding command
(`backgrounds_itself`) or the cap reached, the call runs as any other and
its result gets one line saying why the parameter was ignored. A stanza
holding such a call goes call by call even when no cycle is armed, so the note
is never lost to `dispatch_all`. `backgrounds_itself` is a best-effort
heuristic, not a shell parser: it scans for any unquoted, unescaped `&` that
is not half of `&&`, `>&`, `&>` or `|&`, so `mex x &`, `(mex x &)` and
`mex x & echo started` are all caught, but it can still be fooled by shell
constructs it does not model (command substitution, here-docs, and the like).

An interrupt (Esc in the TUI, Ctrl-C in the REPL) already pending when a
`bash` call is dispatched, or one that arrives while its first run is still
going, always wins over a GPU-yield cycle: `foreground_result` never trusts a
signal file or an exit-75 marker from a run the interrupt killed, and both
`dispatch_tool_reactive` and `dispatch_suspended_bash` check
`crate::interrupt::pending()` before ever unloading. Esc/Ctrl-C must stop the
command, not start an unload-run-reload cycle for it.

### Remote, hosted, and shared engines (`serve.rs`, `host.rs`, `remote/`)
- `remote/provider.rs` — additional `Engine` impls for hosted providers
  (OpenAI-compatible and Anthropic Messages) over synchronous `ureq`+SSE.
  Native provider tool calls are synthesized back into the canonical DSML
  stanza and fed through the real `dsml.rs` parser, so dispatch is
  backend-agnostic.
- `remote/ds4_client.rs` — `RemoteDs4Engine`, a client `Engine` that speaks to a
  `plank serve` host; `serve.rs` is that HTTP+SSE host, generic over any
  `Engine`.
- `host.rs` — `EngineHost`: a refcounted `Ds4Model` shared across many
  `Ds4Session`s driven by one cooperative GPU thread (round-robin, admission
  caps, warm-prefix bootstrap, idle KV reclamation). The concurrency layer under
  `plank serve --shared-engine`.
- `remote/control.rs`, `remote/client.rs` — the remote-control WebSocket server
  (mirrors the live turn loop via a `BroadcastBus`, token auth, Origin
  allow-list, bounded queues, a served web client) and the `plank remote <url>`
  terminal client.

### Streaming display (`viz.rs`, `render.rs`, `dsml.rs`)
Model text is fed byte-by-byte through a pipeline:
1. `viz::StreamRenderer` detects the DSML tool-call marker (in plain text and
   inside `<think>` blocks), suppresses raw markup, and emits human-friendly
   tool banners. It routes output to a `RenderSink` (visible, thinking, and
   red-styled error banners; raw DSML never reaches the screen, even on parse
   failure). A DSML stanza opened inside `<think>` is dispatched as an
   ordinary tool call once it reaches its stop token.
2. `render.rs` (stdout path) turns that into ANSI: markdown, syntax
   highlighting, and gray thinking text.
3. `dsml.rs` is the strict parser that turns a completed stanza into executable
   `ToolCall`s.
4. The other dialects have their own incremental parsers in `trace-stream`,
   sharing `ToolCall` and the state enum with `dsml.rs`: `qwen.rs`,
   `gemma.rs`, and `flint.rs` for Flint's
   `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>`,
   whose values are raw (no escaping) and typed by the Qwen parser's
   `value_is_json` rule. The renderer detects the opener and hands the
   stanza to the parser of the dialect it names.

A headless sub-agent's `StreamRenderer` output does not write to the caller's
screen directly: it is routed by `ui::SubSinkTarget` through a channel to
`worker::SubAgentSink`, which re-emits it as `UiEvent::Sub`. From there the
TUI event loop applies it to the run's own buffer in `tui::SubPane` (the
roster), the plain
REPL prints it inline, or — for `SubSinkTarget::Null` under
`--ui console` — it is discarded so the headless stdout protocol stays
uncorrupted.

### Tools (`tools/`)
`dispatch` maps a `ToolCall` to an implementation, mirroring the C tool table:
`files.rs` (read/more/write/list), `edit.rs` (edit with `[upto]` anchoring,
search), `bash.rs` (sync + async jobs), `web.rs` (`google_search`, `visit_page`).
Output framing matches the C byte-for-byte. Every tool that writes a path
resolves it through `ToolContext::resolve_for_write` (`tools/mod.rs`), the
single write-containment choke point: with the sandbox enabled the target must
sit under one of `Sandbox::write_roots` (cwd, the temp roots, the toolchain
caches such as `~/.cargo/registry` and `~/.npm/_cacache`, configured
`writablePaths`, and the `Protected` families — `~/.plank`, and the `PATH`
directories `~/.cargo/bin`, `~/.local/bin`, `/usr/local/bin` — once granted) or
the tool returns
`Tool error: <tool> path escapes workspace: <path>`. The Seatbelt profile is
built from the same list, so the two cannot drift; reads are deliberately not
contained. `dispatch` also runs `BashJobs::sweep` first, so a timed-out async
job is reaped by any later tool call, and every child (bash, MCP servers,
hooks) is spawned in its own process group and killed through
`kill_process_group`.

### Worktree isolation (`worktree.rs`, `tools/worktree.rs`)

An isolated second checkout of the repository, under
`<mainRepoRoot>/.plank/worktrees/<slug>` on branch `worktree-<slug>`, so a
session's edits cannot collide with the main working copy or with another
session. `worktree.rs` owns the mechanics (slug validation, git plumbing,
create/resume/remove, change accounting, the stale sweep);
`tools/worktree.rs` is the model-facing `EnterWorktree` / `ExitWorktree` pair.

Three entry points, all sharing that core:

- **`EnterWorktree` / `ExitWorktree`** — the model moves the session in and
  out mid-turn. The session lives on `ToolContext::worktree`, and switching
  `ToolContext::cwd` is what actually isolates every other tool. Exit takes
  `keep` (leave it on disk) or `remove`; a `remove` that would destroy
  uncommitted files or commits is refused unless `discard_changes` is passed.
- **`--worktree NAME` / `--worktree-pr N`** — `main.rs` creates the worktree
  and `chdir`s into it *before* the agent is built, so the worktree becomes the
  session's project: its hooks, agent definitions, and settings are the ones
  found there. The session is parked in `worktree::set_startup_session` and
  adopted by `new_agent`, so `ExitWorktree` can still leave it.
- **`isolation: worktree` sub-agents** — an agent definition (or the
  `worktree.isolateAgents` setting) gives each sub-agent run a throwaway
  worktree named `agent-a<7 hex>`, so a fan-out cannot overwrite itself. A
  clean one is removed when the run ends; one holding work is kept and its path
  reported back to the parent.

`WorktreeCreate` / `WorktreeRemove` hooks replace the git backend entirely when
configured, for non-git VCS. Everything destructive is fail-closed:
`count_changes` returns `None` for unverifiable state and callers must read that
as "there is work here", and the stale sweep only ever considers directory names
of the exact ephemeral shape plank itself generates. Worktree state is
in-memory only — a resumed session always starts where it was launched.

### Sessions & context (`session.rs`, `compact.rs`, `sysprompt.rs`)

See `docs/SYSTEM-PROMPT.md` for the full story of how the system prompt is
built, snapshotted to `sysprompt.kv`, and invalidated across versions.
- `session.rs` — save/load/list/switch/delete/rename and history rendering
  under `~/.plank/kvcache`. The filename stem is the identity: a memorable
  `adjective-celebrity` slug minted on session start (legacy 40-hex ids still
  load by prefix), and `validate_name` accepts only the grammar
  `is_valid_id_prefix` lists by (ASCII alphanumerics and `-`), so a renamed
  session can never disappear from `/list`.
- `branch.rs` — the session *tree* behind `/tree`, `/fork` and `/clone`: one
  node per message, one active path (the live transcript), and the pure
  fork/clone/common-prefix operations. Off-path branches serialize as extra
  `node` records, so a linear session's file is unchanged and older files load
  as a single-branch tree.
- `compact.rs` — the durable-summary + verbatim-tail rebuild and its pressure
  thresholds. Token measurement stays behind `Engine::count_tokens` and never
  migrates into the compaction module: the compaction code reasons about
  *bytes* and *counts*, and only the engine boundary measures tokens.
- `sysprompt.rs` — the verbatim tools/system prompt, datetime context, and the
  token-distance policy for re-injecting the system-prompt reminder.
- `kvladder.rs` — a depth-indexed ladder of KV snapshots ("rungs") at
  increasing transcript depths, pure logic over span/token counts (no engine
  dependency). Micro-compaction rewrites old tool-result bodies *in place*,
  which the engine can only ever prefill again from token zero unless a
  snapshot exists that predates the rewrite; `Agent` (`ui.rs`) captures a rung
  just before a large tool result is appended to the transcript
  (`anchor_rung_before_tool_result`, at exactly the index micro-compaction will
  later rewrite) and restores the deepest usable one immediately
  before a compaction pass mutates the transcript (`restore_rung_below`), so
  the engine extends forward from the rung instead of rebuilding. See
  `docs/KV-CACHE.md` for the rationale and the full mechanics.

### Skills (`skills.rs`)
- A skill is a directory holding a `SKILL.md`: optional frontmatter (`name`,
  `description`, `argument-hint`) over a markdown body that becomes a user-turn
  preamble, with `$ARGUMENTS` substituted (or the arguments appended as a
  trailing paragraph when the body has no placeholder, so they are never
  silently dropped). The name becomes a slash command, so it must be routable:
  no whitespace, no `/`, and no `:` — the colon belongs to `<plugin>:<name>`.
- Six skills ship compiled into the binary from `src/resources/skills/`
  (`code-review`, `debug`, `remember`, `skillify`, `update-config`, `verify`),
  declared in the `BUILTIN` table and parsed by the *same* loader as a user's,
  so a built-in cannot rely on anything a user's skill could not use. They have
  no source directory, which is what `Skill::is_builtin` keys on and what
  `/skills` marks `[built-in]`.
- Layering is `load_layered`: built-ins first, then `~/.plank/skills`, then
  `./.plank/skills`, each layer replacing the last by name. A project
  `code-review/` therefore *replaces* the built-in rather than colliding with
  it — the built-ins are defaults, not reserved words.
- `load_from` is deliberately disk-only. `plugins::gather` loads each plugin's
  `skills/` directory through it, and seeding built-ins there would re-attribute
  plank's own skills to every plugin as `<plugin>:code-review`.
- The model reaches skills through the `skill` tool (enumerate with no name,
  expand by name), bounded per turn by `SKILL_DEPTH_CAP` so a skill whose text
  invokes another cannot loop.

### Plugins (`plugins.rs`, `claudeplugin.rs`)
- `plugins.rs` — what a plugin *is* once it is on disk: a directory bundling
  skills, agents, templates, hooks, an `.mcp.json` and a `settings.json`,
  discovered under `~/.plank/plugins/claude/`, `~/.plank/plugins/dev/`,
  `./.plank/plugins/`, in that scan order, with a later root winning a name
  collision: a user-authored `dev/` plugin beats a fetched one, and project
  plugins outrank both. Both the plank
  (`.plank-plugin/plugin.json`, `templates/`, `hooks.json`) and Claude Code
  (`.claude-plugin/plugin.json`, `commands/`, `hooks/hooks.json`) spellings are
  accepted. A plugin's `settings.json` layers below the user's and cannot set
  `engine.*`, `worktree.*`, `tools.*` or `pluginConfig`
  (`PLUGIN_REFUSED_SECTIONS`); those keys are dropped and reported through
  `settings_audit_warnings`.
- `claudeplugin.rs` — the other half: fetching a Claude Code plugin from a git
  repository, a marketplace repository, or a `.tar.gz`, validating it against
  the hook events plank implements, and installing it into
  `~/.plank/plugins/claude/`, the scan root `plugins.rs` checks first, before
  `dev/`. Downloads stage under `~/.plank/.claude-staging`, outside every scan
  root. It is a separate module because it owns a different
  set of questions than `plugins.rs` — network, subprocess and trust decisions
  that only matter once, at install time, not on every scan.

### Profiles (`profile.rs`)
A leaf module: it parses the `profile` block of a plugin manifest into a
`ProfileSpec` and holds the one process-global `ActiveProfile` that
`--profile <name>` installs at startup (see `docs/PROFILES.md` for the
manifest reference). Everything else that needs to know whether a profile is
running, and which one, reads this module rather than reaching into
`plugins.rs` directly: `sysprompt` composes the profile's own prompt text and
expands `{{plank:tool-protocol}}` into it, `tools::dispatch` consults the
builtin allow-list before running a tool, `settings` overlays the profile's
`settings` layer, `tui` and `logo` paint the accent and banner, `title` sets
the window title, and `session` records which profile a saved session was
started under and refuses to resume it under another.

### Terminal front-ends (`tui.rs`, `status.rs`, `statusbar.rs`, `editor.rs`, `configform.rs`, `miniedit/`)
- `tui.rs` — the Ratatui presentation layer: a styled scrollback `OutputLog`
  (a `RenderSink`), the frame layout, and the magenta-colored progress bar.
  `OutputView` tracks the scroll viewport: it follows the newest output by
  default, pins in place when the user wheels back (also mid-generation),
  and shows a jump-to-bottom hint until End resumes following. `draw_config`
  renders the `/config` modal overlay.
- `status.rs` — the compact footer text and the prefill progress bar (whose
  readout appends `~<eta> left` from `prefill_eta` once the rate is known and
  tokens remain, so it never shows a bogus `~0s left`). Also owns
  the rotating status-bar tips (`TIPS`/`rotating_tip`), shown in yellow at the
  tail of the bar and advanced off the animation clock. The verb's effect is
  chosen by `status::verb_anim` from the phase that `status::prefill_label`
  publishes through `publish_verb_phase` into a process-global and that
  `status::current_verb_phase` reads back at paint time. It is published rather
  than passed because by the time the renderer sees the verb it is a formatted
  string inside a larger line, and threading the phase would touch every
  `progress_line` caller in `ui.rs` to deliver something the renderer can simply
  read. `tui::push_shimmered` branches on the resulting `anim::VerbAnim`: the
  sweep walks the ramp column by column, the flash paints one span. The
  running-tool label keeps the ordinary sweep whatever the verb does, and
  reduced motion renders both effects flat, since a sweep's resting position
  clears the word by one column while the highlight is two columns wide.

  The git diff stat
  (`+N -M`) uses `git2`'s tree-to-workdir-with-index diff. libgit2 treats
  untracked files as binary blobs, so `DiffStats::insertions` reports 0 lines
  for them; `diff_stats` manually counts lines in each `Delta::Untracked` file
  and adds them to the insertion count so newly-created files show `+N`.
- `configform.rs` — the front-end-agnostic `/config` editor: the `FIELDS`
  registry, the `ConfigForm` key/edit state machine, and the textual setter used
  by the plain REPL.
- `statusbar.rs` — the single-line `\r`-updated bar for the stdout path.
- `editor.rs` — `LineBuffer`/`History` primitives reused by the TUI input.
  `LineBuffer` also carries an optional *selection anchor*: the fixed end of a
  selection whose moving end is the cursor, so every existing motion doubles as
  a selecting motion once the anchor is pinned. Nothing pins it on its own, so
  callers that never select are unaffected. `insert`/`backspace`/`delete`
  consume an active selection; the other mutators clear it.
- `slashmenu.rs` — the `/` command menu, sibling to `complete.rs`'s `@` popup
  and mutually exclusive with it (`@` needs whitespace before it, `/` only opens
  at byte 0). Synchronous: the candidates are `config::SLASH_COMMANDS` plus the
  skills and templates already loaded, so there is no index and no worker. A
  test in `config.rs` asserts every advertised command is one dispatch knows.
- **Prompt selection** — `TuiInput::selection_key` is the one keymap both TUI
  key loops call for Shift+motion, `Ctrl-C`/`Ctrl-X`/`Ctrl-V` and
  `Ctrl-Shift-A`, the twin of `popup_key` and for the same reason: the idle and
  mid-turn loops must not drift. Shift pins the anchor and falls through to the
  caller's own motion binding; only Shift+Up/Down are consumed outright, since
  unshifted they walk the history. Mouse selection in the prompt hit-tests
  against the input rect `render_input` records each frame (`tui::input_hit`),
  which is why it is recorded rather than recomputed — the prompt's position
  depends on the task strip's height.
- **Screensaver** (`arcade.rs` + the TUI input loop): after `ui.screensaver`
  of idleness (`1m` by default; `2m`, `5m`, `never`) one of the two ambient
  screens takes the whole screen — the matrix rain (`arcade/matrix.rs`) by
  default, the perspective starfield, the minions (`arcade/minions.rs`), or a
  fresh draw off the opening seed, per `ui.screensaverFace`.
  `open_screensaver` reads the setting; `open_screensaver_as` takes the face
  directly, so tests drive each one without touching process-wide state. The
  next key, click or paste puts the UI back — consumed, not typed. Idleness is
  measured in the outer input loop, which is the only place that can be idle: a
  running turn is inside `tui_turn`, so a long generation is never mistaken for
  an absent user. Focus and resize events deliberately do not count as
  activity, or a window manager moving focus around would pin the timer at
  zero. It reuses the arcade's draw and step path but is not an easter egg: no
  command, no parking slot, no footer, and `ui.easterEggs` does not gate it.
  The rain and the minions are also reachable on demand as `/matrix` and
  `/minions`, which *are* gated — same screens, two ways in. Being ambient
  (`Game::ambient`), none is ever parked: rain resumed is indistinguishable
  from rain dealt fresh, and so is a skit. The minions' six poses are the only
  art in the tree that ships packed: `build.rs` runs `minions/codec.rs` over
  `src/resources/minions.txt` and writes the blob into `OUT_DIR`, so the
  readable sheet stays in the repository and 218 bytes reach the binary.
- **Built-in editor** (`miniedit/`, feature `builtin_editor`): Ctrl-G opens an
  in-process, single-buffer fork of Microsoft Edit (`refs/edit`, MIT) on the
  half-typed prompt. plank suspends its own TUI through `with_tui_suspended`
  and miniedit takes the raw terminal, exactly as `$EDITOR` did. Ctrl-S accepts
  and returns the text; Esc cancels, asking first when the text was edited.
  F10 opens a menubar (Prompt / Edit / View) carrying undo, clipboard,
  find/replace and the display toggles. No file I/O — the buffer starts from a
  string and ends as one. `ui.builtinEditor` (or building without the feature)
  falls back to `$EDITOR`.
  Three things about `edit`'s immediate-mode TUI are load-bearing here and are
  easy to get wrong: the first focusable widget takes the focus, so the text
  area has to claim it explicitly or every keystroke lands on the closed
  menubar; an `editline` collapses to nothing without an explicit
  `attr_intrinsic_size`; and `TextBuffer::save_as_string` marks the buffer
  clean, so "was it edited?" compares against the original string rather than
  asking the buffer whether it is dirty.

### Remote control of the TUI (`uiremote.rs`)
`--ui-remote[=PORT]` (bare form binds an ephemeral port; `=PORT` picks one)
starts the normal Ratatui TUI and, in addition, opens a `127.0.0.1`-only
`TcpListener` a test harness can attach to and drive line-by-line JSON: `{
"cmd": "keypress", "keys": ["down", "enter"] }` → `{"ok":true}`; `{"cmd":
"snapshot"}` → `{"ok":true,"ansi":"...","cols":100,"rows":30,"cursor":[12,28]}`
(the screen as ANSI text, one line per row, with `cursor` reporting where the
frame left the caret — JSON `null` when it is hidden, never invented
coordinates); `{"cmd":"uitree"}` → `{"ok":true,"tree":{"name":"root",...}}` (the
current frame's instrumented regions as nested JSON). The address is not
configurable — only the port is — so this is deliberately unreachable from
anything but the local machine, matching the `/rc` remote-control server's own
loopback-only posture. Connections are served one at a time on the
listener's own thread; a second client that connects while the first is
attached does not get an error, it queues in the kernel's accept backlog and
is served once the first disconnects — there is no busy-rejection.

`keypress` is acknowledged immediately, but `snapshot`/`uitree` are
deliberately held: `UiRemote::drain` queues injected keys and defers replies
until the *next* qualifying draw, so a client that sends `keypress`
then `snapshot` back-to-back always sees the screen *after* those keys took
effect, never a stale pre-injection frame. This inject → redraw → answer
ordering is what lets harness tests assert on the result without sleeping or
polling: the reply itself is the synchronization point.

That ordering covers the keys and the frame, but not work those keys set in
motion on another thread. `@` completion results, for instance, come back from
`complete::IndexWorker` and are pumped into the popup a tick or two later, so a
`uitree` issued immediately after typing `@src/` shows the input text but no
popup region yet — query again and it is there. State produced asynchronously
needs a second look, not a longer wait.

Two windows do not service remote commands, and a command issued inside
either is answered with `{"ok":false,"error":"ui thread timed out"}` after ten
seconds rather than hanging. The first is model warm-up, which a cold start
can spend well over ten seconds in — a harness should retry until its first
`snapshot` succeeds instead of assuming the port is broken. The second is a
running `!` shell command: `tui_bang` draws and polls the terminal on its own,
so injected keys cannot interrupt one and a snapshot taken during one will
time out. Nothing observed through `--ui-remote` can therefore say anything
about what the screen looked like *while* a `!` command ran — a poll loop just
gets every frame at once when the command ends, which reads exactly like output
that never streamed. Verifying mid-command behaviour needs an observer outside
plank's event loop, such as a terminal screenshot.

`uitree` reflects only draw sites that call `uiremote::region(name, rect,
state)` — an uninstrumented widget is simply invisible to it, not an empty
node. `frame_tree`'s JSON shape depends on how many regions have no
enclosing parent: the common case (one full-screen root) renders that root
directly as a bare `{"name":"root",...}` object with its children nested
inside; when more than one region is top-level (e.g. a popup drawn outside
the root's bounds, or two same-sized siblings), all of them are wrapped in a
synthetic `{"children":[...]}` object that carries no `"name"` key of its
own.

### Support (`config.rs`, `trace.rs`, `interrupt.rs`, `logo.rs`, `repro.rs`)
CLI parsing, trace logging (`--trace`), the SIGINT flag for interrupting
generation, the startup banner, and `/repro` — a read-only diagnostic dump of
the exact rendered engine input plus generation knobs, written to
`~/.plank/repro/` for bug reports. Sub-agent sidechains are truncated out of
the transcript the moment they end, so the agent keeps the last
`repro::SIDECHAIN_DUMPS_KEPT` finished sidechains (`repro::SidechainDump`,
captured in `end_subagent_fork` and after a fan-out) and `/repro` writes each
beside the main file as `repro-<secs>.sub-<n>.md`, with the sub-agent's label,
task and outcome (`report`, `no report`, or `failed: interrupted`).
`/repro` also works mid-turn in the TUI, typed or from the footer's camera
shutter, although the worker owns the agent for the whole turn: at every main
pass start `worker_generate_kind` builds the full report (`Agent::repro_base`)
and publishes it as a `repro::ReproBase` on `TurnShared`
(`begin_repro_pass`), then streams the pass's text into `TurnShared::live_pass`;
the UI thread's `TurnShared::write_repro` saves that base with an
`## In-progress pass` section carrying the note and the partial output. An
untyped note defaults to `repro::MID_TURN_NOTE` (`manually triggered mid
turn`), stamped onto the header too. Sidechain and `/btw` passes never
publish, the base is dropped at turn end (`end_repro`), and the written path
is handed to `last_edited` when the turn ends so a bare `/open` finds it.

### Activity report (`stats.rs`)
`stats.rs` is `/stats`'s GitHub-style activity heatmap and headline figures
(favorite model, total tokens, sessions, longest span, days started,
longest streak, most active day, current streak), computed deterministically
from the per-session metadata `insights::collect_metas` already caches under
`~/.plank/usage-data/session-meta/` — the model is never called. Token counts
are transcript bytes / 4, because plank keeps no real per-session token count;
the report states the figure without the caveat, since a number nobody can act
on is not made more useful by doubting it in the margin. The heatmap is always
all-time; only the
figures below it take a scope (all time, last 7 days, last 30 days). In the
TUI it opens in the same dismissable `ReportPanel` as `/usage`, with the scope
carried in the panel title so re-issuing `/stats` with no argument can cycle
it and `/stats 7`/`/stats 30`/`/stats all` jump directly; the plain REPL
prints the same report as text. Like `/insights`, it is handled only while
plank is idle, not mid-turn.

### Settings (`settings.rs`)
Persistent user preferences, read from `~/.plank/settings.json` then
`./.plank/settings.json` with the later file winning key by key. The precedence
chain is:

```text
built-in defaults < ~/.plank/settings.json < ./.plank/settings.json < env < CLI flags
```

The file holds only *stable preferences*, never per-run choices — `--prompt`,
`--ui`, `--ui-remote`, `--trace`, `--chdir`, `--seed`,
`--worktree`, and the serve/control options deliberately have no key. Seven
groups:

| Group | Keys | Replaces |
|---|---|---|
| `engine` | `model`, `threads`, `backend`, `power`, `ctx` | `-m`/`-t`/`--backend`/`--power`/`-c`, and the catalog default (`ds4vision`) fallback |
| `ui` | `respectGitignore`, `popupRows`, `indexRefreshSecs`, `historySize`, `showToolCalls`, `showToolResults`, `showThinking`, `screensaver`, `screensaverFace` | magic numbers in `complete.rs` and `ui.rs` |
| `safety` | `sandbox`, `btwSuspend` | the defaults behind `--sandbox`/`--no-sandbox` and `--btw-suspend`/`--disable-btw-suspend` |
| `mcp` | `timeoutSecs` | `MCP_TIMEOUT_SEC` in `tools/mcp.rs` |
| `ask` | `maxOptions` | the `ask` tool's option cap |
| `agents` | `autoRoute`, `maxParallel` | the `agent` tool's routing and fan-out bounds |
| `worktree` | `sparsePaths`, `symlinkDirectories`, `isolateAgents` | full-checkout worktrees, and per-sub-agent isolation being off |

Editing: `/config` opens an interactive modal (`configform.rs`) in the TUI, or
`/config <section>.<key> <value>` sets one from the prompt (e.g. `/config
ui.showThinking false`). Both write `./.plank/settings.json` via
`Settings::save_to` — which round-trips the existing file so unknown keys
survive — and then call `settings::reinstall` so the change takes effect in the
running session without a restart. The `configform` module is front-end-agnostic
(the plain REPL renders the same `FIELDS` table as text); only `tui::draw_config`
knows about the terminal.

Two rules govern the implementation. **A broken settings file never stops plank
from starting**: malformed JSON, a wrongly-typed value, an unknown key, or an
unrecognised `engine.backend` all fall back to the default for that key (the
same text passed to `--backend` is still a hard error, because a flag is an
explicit instruction). **No secrets**: `./.plank/settings.json` sits inside the
working tree and is easy to commit by accident, so the provider API key stays
on `--api-key` and the environment.

`main` calls `Settings::load()` once and hands it to
`config::parse_options_with`, which seeds `AgentConfig` before flag parsing, so
flags override the file simply by assigning over it. `parse_options` (no
settings argument) stays hermetic on the built-in defaults — that is what tests
and library consumers get. Non-CLI settings reach their consumers through
`settings::active()`, a process-global installed at startup that returns the
built-in defaults until `install` runs. It is a swappable `&'static` (the
payload is `Box::leak`ed), so `/config` can `reinstall` a fresh copy live
without touching `active()`'s many call sites.

`settings::startup_note` prints one stderr line naming the settings actually in
force, because a file that quietly selects the CPU backend or shrinks the
context is otherwise invisible — it shows up only as "plank got slow". The note
consults the parsed `AgentConfig`, so a setting a flag overrode is *not*
reported: it describes what is in force, never what a file asked for.

One limitation: settings are read from the launch directory, because `--chdir`
is parsed from the very arguments the settings seed.

## Data flows worth understanding

### System-prompt KV cache
See **`docs/KV-CACHE.md`** for why this subsystem is shaped the way it is and for the full mechanics — tiers, fingerprints, the
warm walk, the on-disk format, forks, and GC. In outline, on startup the agent
warms the cache before the first turn:

1. `kvtier::plan` builds the tier list, keyed from
   `system_fingerprint(model, think, trusted_len, system)` downward, each tier's
   fingerprint chaining its parent's.
2. `kvtier::warm` restores the deepest tier whose checkpoint loads — a disk read,
   no prefill — and prefills only the tiers below it, persisting each at its own
   boundary.
3. Before the walk, `kvtier::warm_plan` predicts which tiers will prefill from
   checkpoint file existence, and the launch screen (`warmscreen::WarmScreen`,
   drawn by `tui::draw_warm`) lists every tier at once: a checkmark for a cached
   or finished tier, a live bar for the one prefilling, an empty bar for the
   ones still to come. `warm` reports `StageEvent::Start`/`Finish` per tier so
   the rows follow the real walk even when a predicted checkpoint is refused.
   The sub-agent's tier 1 is one more row on the same screen. The checklist
   appears with the first prefill or notice event (engines that never prefill
   draw nothing, as before); the plain REPL prints the plan, once, just before
   the first stage announcement and only when a cacheable (non-session-volatile)
   tier will rebuild. The window title
   stays `🚀 launching...` until the UI accepts input.

Within a run, the live session then makes each turn reuse the common prefix, so
only the new user/assistant suffix is evaluated.

### Per-session KV payloads

The payload is no longer only written by `/save`: the agent now saves it at
the end of every turn that changed the transcript, and on interrupt once the
transcript is consistent with the engine (a `payload_dirty` flag tracks
whether anything actually needs saving, so a quiet turn costs nothing). This
turns a crash or `Ctrl-C` mid-session into something `/resume` can still skip
re-prefilling, rather than only a clean `/save`.

`/save` also snapshots the live engine KV to a sidecar next to the transcript
(`~/.plank/kvcache/<sha>.payload`). The raw KV bytes come from the shared
`Engine::snapshot_kv` / `restore_kv` primitive (the same one `/checkpoint`
uses, wrapping `SessionSnapshot::as_bytes` / `restore_bytes` in `crates/ds4-engine/src/snapshot.rs`);
`snapshot_kv` returns `None` on the echo stub, so no payload is written there.
The payload sidecar and fingerprint staleness check live one layer up, in the
`Agent` (`save_session_payload` / `load_session_payload` in `ui.rs`, backed by
`session::write_payload` / `read_payload`) — there is no second hand-rolled
KV-serialize path at the FFI level. The payload file layout matches
`sysprompt.kv`: a fingerprint line, then the raw `ds4_session_save_snapshot`
bytes. The fingerprint is `SHA-1(model_name + "\0" + system_prompt + "\0" +
rendered_transcript)`, so *any* drift — different model, changed system prompt,
or a transcript that gained turns or was compacted since the save — makes the
payload stale.

### The KV snapshot ladder

The payload is a snapshot of the *whole* live transcript, and it only helps a
`/resume`. Micro-compaction rewrites tool-result bodies *in place* mid-session,
which invalidates the live KV from the rewrite point on — the engine can only
extend its live end, never roll it back — so absent a snapshot of the
prefix as it stood *before* the rewrite, every pass forces a full re-prefill.
`kvladder.rs` keeps up to three such snapshots ("rungs"), one per session,
recorded as anchors immediately before a large tool result is appended
(`Agent::anchor_rung_before_tool_result`), which is exactly the index
micro-compaction later rewrites; `Agent::restore_rung_below` restores the
deepest rung that predates a compaction pass's known edit point immediately
before the rewrite happens, so the next generation extends forward from the
rung rather than from token zero. The restoring path has so far only been
exercised in unit tests with a synthetic small `ctx_size`: no live session has
reached the context pressure the opportunistic gate needs before it accepts a
pass. Rungs live on disk beside the session
(`<id>.rung-<n>.kv_raw`), trusted only by the signature embedded in the blob
— never by filename — and are discarded whenever the session they describe
is replaced or rewritten (`/new`, `/clear`, `/switch`, `/resume`, full
compaction, exit). See `docs/KV-CACHE.md` for the rationale and the full
mechanics, and `FINDINGS.md` for the gotchas that made this hard to get right.

`/switch` and `/resume` try to restore the payload; on a fingerprint match the
resumed session skips re-prefilling the transcript entirely. A stale, missing,
or unloadable payload silently falls back to a full prefill: stale payloads
are rebuilt, never trusted (the C reference's policy). `/strip <sha>` deletes
the payload while keeping the transcript, reporting the token count a later
`/switch` pays to rebuild it; `/list` shows payload size or `stripped`.
Transcript files stay in the v1 text format — payloads are pure sidecar
caches, so old session files and old readers are unaffected. Upgrade
maintenance (`upgrade.rs`) deletes `*.payload` on minor/major bumps purely to
reclaim disk; correctness never depends on that because of the fingerprint.

### Interruption
Between tokens the engine polls an `interrupt` closure. In the TUI the worker
thread's closure reads `TurnShared::interrupt`, set by the UI thread on
Esc/Ctrl-C (plus the SIGINT atomic); in the plain path it reads the SIGINT
atomic (`interrupt.rs`) directly.

## Front-end selection

`main::run` picks the path from the terminal:

| stdin & stdout are a TTY | `--ui console` / `--ui chart` | Front-end |
| --- | --- | --- |
| yes | no | Ratatui TUI (`run_tui`) |
| no | no | Plain line REPL (`run_repl_plain`) |
| — | yes | Headless stdin protocol (`run_non_interactive`) |

The TUI uses the alternate screen, so block-based terminals (Warp) render it as
a proper full-screen app rather than reflowing it.

`--ui chart` and `--ui quiet` also show the time *while* the turn runs, each
in the one place its mode leaves free. The chart gets a dim `elapsed 12.4s`
footer under the panels (`ui::elapsed_footer`) — its own line, because the
panels are the fixed grid `toks::render_report` also draws for `/toks`, where a
wall clock printed after the fact would mean nothing. Quiet has no line to
spare, so its clock rewrites itself in place at the end of the one line the
mode prints (`ui::InlineClock`, backspaces rather than a carriage return, which
would take `Prompting. Started working... ` with it), leaving its last reading
where it stops: `Prompting. Started working... 12.4s done.`. Both clocks run
from the turn's start, and quiet's runs only on a TTY — a redirected run keeps
the three notes and no backspaces.

A headless run given `-p` is a one-shot: it runs the single turn and exits,
closing with `total time: <elapsed>` on **stderr** (`ui::total_time_line`),
measured from the agent being built — so the model load and the warm are in it
— to after the session save and `SessionEnd`. Stderr because stdout carries the
reply a caller is piping, and under `--ui chart` and `--ui quiet` it carries
that mode's one deliberate piece of output. The interactive paths need nothing
here: both already close with `Agent::report_run_stats`, which prints the same
wall clock beside the token totals.

## Build

`crates/local-inference-engine`'s build script compiles the ds4 C engine from the
`refs/ds4` submodule on macOS (Metal objects → `libds4core.a`, or from
`DS4_SRC` when set) and links Foundation + Metal. It declares
`links = "ds4core"` and reports `engine=1` when it built, which reaches plank's
`build.rs` as `DEP_DS4CORE_ENGINE`; that is what emits plank's `ds4_engine`
cfg. Off macOS, or without the submodule, neither cfg is set and plank builds
without the ds4 engine. `PLANK_NO_DS4=1` skips it even when the submodule is
there. The Metal kernel directory is baked into the crate so the engine can
locate its `.metal` sources at runtime. The crate stands alone, so a tool such
as `pt` in `../plank-replay` can depend on it by path and load a model
in-process instead of spawning the `ds4` binary. The default `gemma` feature compiles
`crates/gemma-engine` (candle, pure Rust) into every build, so a build without
the C engine still runs Gemma for real.

## Testing

Each module carries unit tests (the DSML parser, renderers, tools, session
persistence, compaction thresholds, config parsing). The pure logic is testable
without a model; the `EchoEngine` exercises the turn loop end-to-end. The
pre-commit hook runs `cargo fmt` and `cargo clippy --workspace --all-targets`.
