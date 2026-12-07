# Engine plugins

Status: the protocol, the host, the client and a standalone Flint plugin
binary are implemented. Flint is behind opt-in environment variables. DeepSeek
V4.1 and Qwen run through the ds4 plugin by default on Apple silicon builds
that link the C engine (`PLANK_ENGINE_PLUGINS=0` turns that off), and
in-process everywhere else, exactly as before.

An engine plugin is a process that owns one `Engine` and serves it over a
pair of byte streams, normally its own stdin and stdout. plank talks to it
through `PluginEngine`, which is itself an `Engine`, so the agent core, the
KV-cache discipline and both front ends cannot tell a hosted engine from an
in-process one. The point is to let an engine ship and upgrade as its own
small binary, without the plank root crate and without the C engine.

## The leaf crates

The pieces a plugin needs live in crates that do not depend on the `plank`
package, so a plugin binary links them alone.

- `crates/engine-api` is the seam between the agent core and any engine:
  the `Engine` trait, the prompt, event and option types it exchanges, the
  in-memory KV snapshot (`KVCache`), the System-1 decision types, and the
  small shared types an engine needs from the core (`Backend`, the native
  sizing constants `NATIVE_KV_RAM_DIVISOR` and `NATIVE_MIN_CTX`, and the
  Flint tools fence `FLINT_TOOLS_OPEN`/`FLINT_TOOLS_CLOSE`). The root
  re-exports each of them at its old path.
- `crates/engine-protocol` is the wire format: length-prefixed frames
  (`frame.rs`) and the `Request`/`Response` messages (`msg.rs`), with
  `PROTOCOL_VERSION` (currently 3).
- `crates/engine-host` serves any `Engine` over the protocol (`serve`), and
  owns `take_protocol_stdout`, the guard a host calls first so stray
  `println!` output goes to stderr and only the returned writer reaches the
  protocol stream.
- `crates/engine-client` holds `PluginEngine`, the client side: it spawns or
  connects to a host, checks the handshake, and implements `Engine` by
  sending one request at a time. It also names the host log
  (`ENGINE_HOST_LOG`, `engine_host_log_in`). The root keeps it reachable as
  `plank::pluginengine`.
- `crates/native-engine` holds the native Rust adapter `NativeEngine<F>`
  (`nativeengine.rs`) with the Gemma (`gemmaengine.rs`) and Flint
  (`flintengine.rs`) families and the OS probes they need (`sys.rs`). The
  root re-exports them as `plank::nativeengine`, `plank::gemmaengine` and
  `plank::flintengine`. Inkling lives there too (`inklingengine.rs`, feature `inkling`, and the
  budget arithmetic in `inklingbudget.rs`), re-exported as
  `plank::inklingengine`; only the compaction-dependent `prompt_problem` stays in
  the root's `src/inklingbudget.rs`. The engine's one hook into the root is `inklingengine::set_interrupt_poll`, which `interrupt::install` registers so a truncation replay can stop on Ctrl-C; the real tools prompt is pinned in `crates/native-engine/tests/fixtures/inkling_tools_prompt.txt`, which `tests/inkling_engine_root.rs` checks against `sysprompt` (regenerate with `PLANK_REGEN_FIXTURES=1`).
- `crates/ds4-engine` holds the ds4 C-engine wrapper (`Ds4Engine`, with its
  `snapshot`, `slice`, `cbuf` and `ds4chatter` helpers), moved out of the root
  so a plugin can link it without the `plank` package; the root re-exports it
  as `plank::ds4engine`. The facilities the engine used to take from the root
  (system prompt, pressure and interrupt call-outs) are the hooks in
  `engine_api::hooks`, which the root registers at startup. Its `test-support`
  feature exposes `ds4engine::test_support`, the bodies of the model-gated
  tests that need the root's system prompt; only the root's dev-dependencies
  turn it on. The `ds4-plugin` binary serves it over this protocol (below).
- `crates/flint-plugin` is the first plugin binary:
  `flint-plugin <model.gguf> [--ctx N] [--cpu|--metal|--cuda]` opens native-engine's
  `FlintEngine` and serves it on stdio, logging to stderr. With no `--ctx`
  it sizes the window from the RAM up to the file's own, as a plank launch
  without `-c` does; without `--cpu` it opens on Metal on macOS and on the
  CPU elsewhere.
- `crates/ds4-plugin` is the ds4 plugin binary, described under "The ds4
  plugin".

## The protocol at a glance

Every frame is a big-endian `u32` payload length, one kind byte and the
payload. A `Json` frame carries one message; a `Raw` frame carries opaque
bytes that a preceding message announced (a KV blob). A payload is capped at
`MAX_FRAME`, just under 2 GiB, so a corrupt length cannot allocate gigabytes.

The plugin speaks first. It sends `Hello` with its protocol version, its
name and version, the identifier of the tool-call syntax its model speaks,
and the trace-stream version it was built against, then `Ready` with the
loaded model's capabilities (context size, model name, whether
its KV truncates exactly, and so on). `PluginEngine` refuses a plugin whose
protocol, syntax id or trace-stream version differs from what the caller
expects, so a plugin for one model family cannot be mistaken for another:
the Flint route expects `ToolSyntax::Flint.id()`.

After the handshake plank sends requests and reads responses; a generation
streams `Event`s and ends with `Done` or `Failed`. Durable KV snapshots cross
by path, not by value: `SaveKv` and `LoadKv` carry only the file path and the
signature, and the engine reads or writes the file on its own side. The
reasons and the by-value exceptions are in `docs/KV-CACHE.md`, section
"Across the engine boundary".

## Protocol version 3

The protocol is at version 3: version 2 carried generation, the warm walk and
KV by path, and version 3 adds the rest of the `Engine` trait (asides,
System-1 decisions, batch and multiplexed generation, steering, vision) and
plugin-side KV handles, so a hosted engine can do everything an in-process one
does. `PluginEngine` refuses a `Hello` whose `protocol` is not exactly 3 (a
version 2 plugin is rejected at the handshake, not half-served). The catalog
`version` in `engines.json` is a different number and stays at 2.

Every request is answered with one response unless the table says it streams.

| Request | Answer | Notes |
| --- | --- | --- |
| `Generate { id, prompt, opts }` | `Event { id, event }`..., then `Done { id, stats }` | `Failed { id: Some(id), .. }` ends it instead |
| `GenerateAside { id, prompt, opts }` | `Event`..., `Done` | destructive aside on the live session, restored afterwards |
| `GenerateAsideForked { id, prompt, opts }` | `Event`..., `Done` | aside on a forked session |
| `GenerateBatch { id, prompts, opts }` | `SlotEvent { id, slot, event }`..., then `BatchDone { id, results }` | one result per prompt, in order, each text and stats or its own error |
| `GenerateMultiplexed { id, main_prompt, aside_prompt, opts }` | `StreamEvent { id, stream, event }`..., a `StreamEnd { id, stream }` per stream, then `MultiDone { id, main, aside }` | the stream tag (`Main` or `Aside`) is in every frame, never inferred from order; the aside's `StreamEnd` arrives before `MultiDone` |
| `Cancel { id }` | none | interrupts the generation, aside, batch or multiplexed run with that id |
| `Decide { state, question }` | `Verdict(RawVerdict)` | System-1 decision, no tokens generated |
| `CountTokens { text }` | `Count(i32)` | |
| `WarmReset { system }`, `WarmAppend { text }`, `WarmAppendSystem { text }` | `Ack` or `Failed` | the warm walk |
| `WarmSync`, `SyncToPrefix { transcript }` | `Event { id: 0, .. }`..., then `Bool` or `Failed` | prefill progress streams as events |
| `KvReuseProbe { transcript, think }` | `Probe(Option<KvReuse>)` | |
| `SetThinkMode { mode }`, `SetTrustedSystemPrefix { len }` | `Ack` | configuration, replayed after a respawn |
| `GetKv` | `KvFollows` plus one `Raw` frame, or `NoKv` | by value, bounded by the host's `max_kv` |
| `SetKv` | `Ack` or `Failed` | followed by one `Raw` frame holding `KVCache::encode(KV_SIGNATURE)` |
| `SaveKv { path, signature }` | `Saved(bool)` or `Failed` | by path; `false` means no KV to save |
| `LoadKv { path, signature }` | `Loaded(bool)` or `Failed` | by path; `false` is a miss, including a signature mismatch |
| `SetSteeringFfn { scale }` | `Ack` or `Failed` | |
| `SetSteeringDirection { file, ffn }` | `Ack` or `Failed` | `file` is on the host's filesystem |
| `VisionEncodeFile { path }` | `Vision { id, tokens }` or `Failed` | the embedding stays in the plugin; `id` names it |
| `SetPendingImages { images }` | `Ack` or `Failed` | `images` is `(section key, embedding id)` pairs |
| `SnapshotKv` | `Handle(u64)` or `Failed` | |
| `RestoreKv { handle }` | `Ack` or `Failed` | `Failed` for a handle the plugin does not hold |
| `DropKv { handle }` | `Ack` | |
| `ResetAndLoad { system, handle }` | `Ack` or `Failed` | reset to `system`, then restore `handle`, as one request |
| `ReleaseSession` | `Bool` | drops the live session |
| `Shutdown` | none | the plugin exits |

The capability flags in `Ready(Caps)` decide what the client ever sends. A
flag that is false (or `Caps.steering_ffn` that is `None`) means the client
answers `unsupported` locally and sends nothing, so a plugin that implements
none of version 3's additions, like `flint-plugin` today, is served exactly as
before. The flags are `wants_structured`, `emits_think_tags`,
`kv_truncates_exactly`, `splits_system_tail`, `has_vision`, `spec_capable`,
`is_local`, `supports_aside`, `supports_decide`, `supports_forked_aside`,
`supports_multiplexing`, `supports_batch_fanout` and `supports_handles`, plus
the values `ctx_size`, `model_name`, `kv_variant` and `max_parallel`.
`Caps.steering_ffn` is an `Option<f32>`: the FFN scale the engine starts with,
and `None` when it has no steering vector at all. The conformance suite skips
`aside`, `forked_aside`, `decide`, `batch`, `multiplexed`, `steering`, `vision`
and `handles` when the engine does not advertise the matching capability, and
the `caps` check compares every flag with what the engine answers in-process.

### KV handles

A handle (`SnapshotKv`, `RestoreKv`, `DropKv`, `ResetAndLoad`) names a
snapshot the plugin keeps in its own memory, so a restore costs no pipe
traffic and no disk. The rules are:

- Handles are plugin-side and ephemeral. They die with the process, and core
  never persists one. The durable record of a session stays the path snapshot
  (`SaveKv`/`LoadKv`).
- The plugin numbers its handles itself and restarts from scratch in each
  process, so a replacement process may issue a number the dead one already
  used. `PluginEngine` therefore keeps an epoch, bumped at every respawn, and
  the handle value core sees is `(epoch << 48) | plugin_id`. A plugin id that
  does not fit 48 bits is refused with an `EngineError` (and the snapshot is
  dropped on the plugin's side). On every request that carries a handle the
  client splits the value: when the epoch part is not the current epoch, or
  the id is not one this process issued and has not dropped, the call returns
  the `handle lost` error without sending anything; otherwise it sends the low
  48 bits. A stale handle can never be mistaken for a fresh one, even when the
  new process reissues the same number.
- `handle lost` is what a respawn looks like to a caller holding a handle, and
  it also consumes the pending crash report: the caller's answer to a refused
  or lost handle is to fall back to the durable path snapshot, so there is
  nothing more to tell it.
- `ResetAndLoad` is one request so the caller never sees the half-way state
  (the session reset but the snapshot not yet restored). If it fails the
  session is unspecified and the caller reloads from the path snapshot.
- The host refuses a handle it never issued with one `Failed`, never a hang.

### Vision and pending images

`VisionEncodeFile` returns an embedding id and a token count; the embedding
itself never crosses the pipe, so the `VisionEmbedding` the client hands core
has no data and carries the id (`opaque_id`). `SetPendingImages` carries one
`(section key, embedding id)` pair per image: the key is the transcript
section the image belongs to, which is how the engine places each image under
the right turn. The host resolves the whole set or none of it, and an id it
does not hold is a `Failed`. The `Engine::set_pending_images` trait method has
no error channel, so the client cannot report that refusal: a host refusal is
not surfaced to the caller, and the earlier set stays in place on the plugin.
An embedding that did not come from this plugin has no id and is left out
client-side.

### GPU yield in a hosted engine

For a hosted engine the GPU-yield cycle (`gpuyield.rs`) changes what it
means rather than what it does. Releasing the GPU is the end of the process:
the core saves the session and the KV by path (`SaveKv`), then drops the
engine, which sends `Shutdown`, closes the plugin's stdin and waits for it to
exit; the exit is what frees Metal and the engine lock, replacing the
in-process drop of the last `Arc` that runs `ds4_engine_close`. Reopening is a
respawn followed by `LoadKv` of the saved file, so the plugin's lifetime is the
GPU's lifetime. Because the process is replaced, every handle the old one
issued is lost by the epoch rule above, and the path snapshot is the only
thing that crosses the yield. Only the ds4 route has a reopen factory today
("The ds4 route", below); every other hosted engine still answers that it
cannot release the GPU.

## The ds4 plugin

`crates/ds4-plugin` serves `ds4-engine`'s `Ds4Engine` (DeepSeek V4 and V4.1
Flash, Qwen; the C engine, Metal on macOS only) over the same protocol, on
stdio, logging to stderr. plank runs it only when asked to ("The ds4
route", below); a default launch still runs the C engine in-process.

    ds4-plugin <model.gguf> [--ctx N] [--threads N] [--power P] [--mtp PATH]
        [--vision PATH] [--tuning-json JSON] [--chat [--max-tokens N] [--temp F]]

The options mean what plank's own do: `--ctx` is the window (absent or 0, the
RAM-sized default `engine_api::gguf::default_ctx_size` gives plank), `--threads`
the CPU helper threads, `--power` 1 to 100 percent, `--mtp` and `--vision` the
companion GGUFs. `--tuning-json` is an `EngineTuning` object: serde defaults
fill every missing field, unknown fields are ignored, a wrongly typed one is
refused. `--mtp` and `--vision` override the same fields in the JSON, and a
`--mtp` is explicit, so the open never drops it. The plugin does not download
anything and leaves the companion decisions that need no machine probing to its
own rules: Qwen takes neither companion, V4.1 and a V4 without a companion run
without speculation, and a draft model the checkpoint rejects is dropped once,
as plank's `make_local_engine` does.

**SSD streaming is the caller's decision.** plank enables it by itself when the
model file exceeds 80 percent of RAM less the context reserve, a heuristic that
lives in the root crate. The plugin opens with whatever `ssd_streaming` the
tuning says, so a hand run of a bare V4.1 checkpoint on a 128 GiB Mac needs
`--tuning-json '{"ssd_streaming":true}'`. plank's route computes the tuning
in the core and passes it whole.

**The model lock.** The C engine allows one process per machine through
`flock` on `/tmp/ds4.lock` (or `DS4_LOCK_FILE`). The plugin probes it before
reading the model and refuses at once when a plank (or another plugin) holds
it, with plank's message and the holder's PID. Exit codes: 0 on `Shutdown` or a
client hang-up; 1 for a model or companion file that cannot be read or an open
that fails; 2 for a bad command line or backend (a non-Metal tuning, a non-macOS
host) and for a build without the C engine, which prints one line and does
nothing else; 3 for a held model lock. Every refusal writes to stderr and leaves
stdout, the protocol stream, empty. Because the process owns the engine, ending
it is what frees Metal and the lock, which is how the hosted GPU-yield cycle
works ("GPU yield in a hosted engine").

**KV handles.** The plugin advertises `supports_handles`: a handle is a copy of
the live session's KV in the plugin's memory (`Ds4Session::snapshot_handle`).
It refuses to restore, with an `EngineError` and without changing anything, in
two cases. One is a session holding vision embeddings, whose state a handle
does not capture. The other is a handle taken under different settings: it
records the steering variant, the trusted system prefix length and the think
preamble, and a restore under another value names which differ. Steering under
`dir_steering_from_user` (the default) is part of the activations but not of the
recorded variant, so a handle restored across a `/steer` change in that mode is
not refused. Vision and decide depend on the checkpoint, so the handshake
reports them per file rather than the plugin promising either.

**`--chat`.** As with Flint, `--chat` runs the bare harness (see "Quick harness")
on the loaded model with the `Flat` turn format, which writes the `[user]` and
`[assistant]` headers `Ds4Session` parses, so it works for DeepSeek and Qwen
alike. There is no system prompt and no tools; the first reply of a turn
prefills only the new text. `--temp` and `--max-tokens` only apply with it.

**Catalog entries, one per family.** `PluginEntry.syntax_id` is one string and
the resolver matches on it (`pluginroute::entry_for`), but
one ds4 binary speaks the dialect of whichever checkpoint it loads, so the
catalog lists the same binary twice: `ds4-deepseek` with `syntax_id` `dsml41`
and `ds4-qwen` with `qwen`, both `binary: ds4-plugin`. The handshake reports
the dialect from the loaded model's name, and the client refuses a mismatch, so
a V4 (`dsml`) checkpoint is not served by either entry until it gets its own.
`.github/scripts/plugin-catalog-entry.sh <binary> <url> ds4-deepseek|ds4-qwen`
prints a family's whole entry (see "Producing a catalog entry"). Both entries
are in the shipped `engines.json`, pointing at the `ds4-plugin-v0.1.0`
prerelease (one binary, one hash, 3,286,304 bytes), and the catalog `version`
stays 2; they reach users in the next plank release's compiled-in catalog, and
only the opt-in route reads them.
The two entries are exercised only in test fixtures (`engines.rs`,
`engineplugin.rs`, `pluginroute.rs`).

**Release.** Tagging `ds4-plugin-vX.Y.Z` (or running
`.github/workflows/engine-plugin.yml` by hand) builds `ds4-plugin` on the
macOS 15 arm64 runner for `aarch64-apple-darwin` only, linking the published
pre-built core (`PLANK_DS4_PREBUILT=github`, `docs/PLATFORMS.md`), which must
already exist for the commit `refs/ds4` pins (`ds4core-<first 12 hex>`). The
job first runs the model-free tests, then attaches the bare executable
`ds4-plugin-aarch64-apple-darwin` and its `.sha256` to the tag's prerelease
(never latest, no clobber). The executable is uploaded as it is, not as an
archive, because the installer hashes and runs the downloaded file itself.
The two catalog entries are printed in the job summary.

**Tests.** `crates/ds4-plugin/tests/binary.rs` and the `cli` unit tests need no
model; `tests/dependency_guard.rs` bans `plank`, `engine-client` and
`native-engine` from the normal dependency graph (`local-inference-engine` is
allowed: the plugin links the C core). `tests/hosted_ds4.rs` runs the real
binary on a real checkpoint through `PluginEngine`: the conformance suite, a
handle round trip, a clean shutdown and a respawn after a kill. Its tests are
`#[ignore]`d because a live plank holds the model lock; run them by hand with
`PLANK_TEST_DS4_MODEL=<gguf>` (and `PLANK_TEST_DS4_SSD=1` for a bare V4.1,
`PLANK_TEST_DS4_SYNTAX` for a checkpoint other than `dsml41`) and
`-- --ignored --test-threads=1`.

## Turning it on

Three variables route an engine to another process. All are ignored by
`plank serve` and inside a host, so a host never spawns another host.

`PLANK_ENGINE_HOST=1` runs a Gemma model in a `plank --engine-host` child:
the same plank binary, re-executed with this launch's own arguments, which
builds the engine as a normal launch would and serves it instead of starting
the agent. Only the exact value `1` turns it on.

`PLANK_FLINT_PLUGIN=<path>` runs a Flint model in the `flint-plugin` binary
at that path. plank passes the model path, `--ctx N` when the launch pins a
window with `-c`, and `--cpu` when it asks for the CPU; `--metal` needs no
flag, and `--cuda` is refused in the parent as the in-process engine refuses
it, since Flint has no CUDA kernels. A path that is not an existing file is
ignored with one line on stderr, and Flint runs in-process as usual.

`PLANK_DS4_PLUGIN=<path>` runs a DeepSeek or Qwen model in the `ds4-plugin`
binary at that path, with the same "not a file is ignored" rule; what plank
passes it and what it keeps for itself is under "The ds4 route".

In both cases the model download still happens in plank before the spawn,
where a missing model can be offered on the terminal (the child's stdin is
the protocol pipe). The child's stderr is appended to
`~/.plank/engine-host.log`, and it runs in its own process group, so a
Ctrl-C at the terminal reaches only plank, which cancels over the protocol.
A hosted engine has no reopen factory, so the GPU-yield cycle does not
apply to it, except on the ds4 route (see "GPU yield in a hosted engine").

## The managed route

`PLANK_ENGINE_PLUGINS=1` (exactly `1`) routes Flint, and DeepSeek V4.1 and
Qwen ("The ds4 route"), through the plugin the catalog's `plugins` section lists, installed under
`~/.plank/plugins/engines/<name>/` and trusted by exact SHA-256. With the
variable unset Flint and every other family are unchanged, including the
engine menu, which renders byte for byte as before. DeepSeek V4.1 and Qwen
are the exception: on Apple silicon with the C engine linked
(`pluginroute::DS4_MANAGED_BY_DEFAULT`) they take the managed route unless
`PLANK_ENGINE_PLUGINS=0`; the first launch downloads the plugin and asks the
trust question, a non-terminal stdin declines it, and any managed failure runs
the model in-process with a one-line note. The core hands the plugin
`DS4_METAL_DIR` (`ds4plugin::metal_dir`, its own `share/plank/metal`), because
the engine compiles its kernels from source and a bare installed plugin has
none beside it.

The order of precedence is fixed. `PLANK_FLINT_PLUGIN`, when set, wins and
the managed route is not consulted. A host (`--engine-host`) and `plank
serve` never route. Otherwise a catalog plugin whose `syntax_id` is `flint`
and that has a build for this machine's target triple is resolved
(`engineplugin::resolve_in`): when it is installed, intact and trusted it
runs at once; when it is missing or its hash was never trusted,
`ensure_ready_in` downloads it over https, verifies size and SHA-256, and
asks a plain `[y/N]` on a terminal stdin (the plain REPL's shape for a
profile's component offer). On a stdin that is not a terminal the question
is refused without being asked.

Any failure (no catalog entry, no build for this target, a download or hash
failure, a declined trust) prints one line on stderr and Flint runs
in-process:

    plank: flint plugin unavailable: <reason>; running Flint in-process

The managed route decides in `pluginroute::route` (`src/pluginroute.rs`;
`route_by_syntax` for a family whose entry is picked by dialect), a pure
function over the environment value, the host flag, the arguments and the
resolved `Launch`, so its precedence is tested without a network or a
`~/.plank`. A `PluginFamily` names each family's variable and catalog
`syntax_id`s (`FLINT`, `DS4`).

With `PLANK_ENGINE_PLUGINS=1` the engine menu adds a note to an engine whose
family a catalog plugin serves: `plugin not installed (<n> MiB)` when it has
to be downloaded, `plugin needs trust` when it is installed but untrusted,
nothing when it is ready. When the plugin has no build for this machine and
this plank build cannot run the engine in-process either, the engine is
dimmed as `no plugin for this platform`; when it can, the row is unchanged.
`enginefit::annotate_plugins` does this on top of the ordinary rows;
`annotate_plugins_with` also places the engines without a `family` (the C
engine's) under the ds4 entry of their dialect, read the way the launch reads
it (`ds4plugin::route_syntax`).

## The ds4 route

DeepSeek V4.1 and Qwen reach `ds4-plugin` the way Flint reaches its plugin,
and only when asked: `PLANK_DS4_PLUGIN=<path>` names the binary (it wins over
the managed route, takes any dialect, and its failure is an error), or
the managed route uses the catalog's entry for the model's dialect: on by
default on Apple silicon with the C engine (`PLANK_ENGINE_PLUGINS=0` opts out),
opt-in with `PLANK_ENGINE_PLUGINS=1` elsewhere. When it is off and no explicit
variable is set, `ds4_engine_on_route` (`src/main.rs`) returns before reading
anything, the catalog included, and the launch is exactly the in-process one.

**Which entry.** The dialect picks the entry (`dsml41` is `ds4-deepseek`,
`qwen` is `ds4-qwen`). It is read from the model file when it is on disk, and
otherwise from the catalog engine's `syntax` hint (`"dsml"` for `ds4vision`,
`"dsml41"` for `ds41`, `"qwen"` for `qwen`), so an engine not downloaded yet
still reaches its plugin on the first launch (`ds4plugin::route_syntax`). The
file wins whenever it exists, and a mismatch with the hint is not an error:
the handshake checks the dialect the file gives. The hint is a key of its own
rather than a `family` value, because 7.0.x clients read any `family` other
than `gemma` as DeepSeek and the new client's `family` also decides the
transcript extension and the fit rules (`FINDINGS.md`, "The ds4 catalog
engines gained a `syntax` hint without a version bump"); an unknown value is
ignored and the engine behaves as if it had none. DeepSeek V4 (`dsml`) has no
managed entry: on the managed route it runs in-process with `ds4 plugin
unavailable: no ds4 plugin serves dsml models`, while `PLANK_DS4_PLUGIN` still
takes it.

**What the core still does.** In the in-process order: the backend refusal
(the plugin opens only on Metal and never sees `--cpu`/`--cuda`, so the core
refuses any other backend before spawning), the 96 GiB RAM floor
(`require_min_ram`, before any plugin download or trust prompt), the manifest
check and the model download (`ensure_model`), the window and the companion
decisions with SSD-streaming auto-enable and their downloads
(`ensure_side_artifacts`). The result is one finished `EngineTuning`, passed
whole as `--tuning-json` (`ds4plugin::ds4_plugin_args`; companions travel only
in the JSON, never as `--mtp`, which would mark a draft as user-named). The
plugin copies none of that logic. The banner is `plank: model ready: <name>
(ds4 plugin)`, with the weight-delta suffix when a `.ggd` was given.

**The lock.** The core does not call `acquire_model_lock` on this route; the
plugin probes `/tmp/ds4.lock` itself and exits 3 when another plank or plugin
holds it. A failed start appends the last three non-blank lines the plugin
wrote to `~/.plank/engine-host.log` to the error, so the holder's PID reaches
the user.

**Fallbacks.** On the managed route a failure (a non-Metal backend, a missing
build, a declined trust, a failed spawn or handshake) prints one line and runs
the model in-process: `plank: ds4 plugin unavailable: <reason>; running
DeepSeek/Qwen in-process`. A failure after the core prepared the open reuses
what it decided (no second download), probing the model lock first, which the
C needs. On the explicit route the failure is the error. A build without the C
engine has nothing in-process to fall back to, so there every failure once the
plugin route is taken is the error, and the lines leave out their in-process
clause. The managed binary is re-hashed and trust-checked before every exec
(the first start, crash restarts and GPU-yield reopens); the binary
`PLANK_DS4_PLUGIN` names is the user's and is not.

**GPU yield.** The ds4 route returns a reopen factory, so the cycle of
"GPU yield in a hosted engine" is live on it. Dropping a `PluginEngine` sends
`Shutdown`, closes the plugin's stdin and waits up to 10 s
(`engine_client::DROP_WAIT`) for it to exit before killing and reaping it, so
Metal and the lock are free when the drop returns. `can_release_gpu` is true
for every engine built with a respawn factory (Flint's included, whose route
still has no reopen factory, so the cycle stays disarmed there).
`Engine::saves_kv_by_path` makes the cycle save with `kv_save_to` into a
one-time signed file and restore with `kv_load_from`, so the KV never crosses
the pipe; a failed save leaves the reopened plugin to rebuild from the
transcript, with no `get_kv` fallback, and the file is removed either way. The
reopen re-checks the managed binary, checks that the model and the companions
the tuning named are still readable files, and starts a fresh plugin with the
same arguments; its stderr goes to `~/.plank/gpu-yield.log`. A reopen that
fails does not fall back in-process (that would need the model lock this route
leaves to the plugin): the engine slot keeps its placeholder, which answers
`the model could not be reloaded after a command used the GPU (<error>); it
will be retried at the next prompt`, and the next top-level turn retries.
Because a reopen factory exists, the tools prompt also carries the
`suspend_model` note (`sysprompt::GPU_SUSPEND_NOTE`), and a `bash` call with
`suspend_model` runs the same cycle on the plugin.

`docs/DS4-PLUGIN-SMOKE.md` is the by-hand check with a real model.

## The plugin contract

A plugin is one executable that:

- takes the model path first, then its own options (`flint-plugin <model.gguf>
  [--ctx N] [--cpu|--metal|--cuda]`), and opens the model before saying anything;
- calls `engine_host::take_protocol_stdout` first, so stray prints go to
  stderr, and then serves its engine with `engine_host::serve` on stdin and
  stdout, speaking first with `Hello` then `Ready`;
- exits with success when the client sends `Shutdown` or closes the pipe, and
  with a failure status and a message on stderr (nothing on stdout) when the
  model cannot be opened or a flag is refused;
- reports a `syntax_id` that names the tool-call dialect its model speaks, the
  protocol version and the trace-stream version it was built against;
- keeps durable KV by path (`SaveKv`/`LoadKv`), treating a signature that does
  not match as a miss (`false`), never as an error.

It must not link the `plank` package; a plugin that does not need the C engine
must not link `local-inference-engine` either.
`crates/flint-plugin/tests/dependency_guard.rs` enforces both for Flint, and
`crates/ds4-plugin/tests/dependency_guard.rs` the first for ds4, which is the
plugin that links the C core.

## The conformance suite

`crates/engine-conformance` is the check every plugin must pass, the same one
for a bundled plugin and a downloaded one. `engine_conformance::run(engine,
&Expect)` takes any `Engine`, normally a `PluginEngine` connected to the
plugin under test so the wire is checked and not only the engine behind it,
and returns a `Report` with the checks that passed, failed (with a reason) or
were skipped. Each check runs on its own and a panic in one is reported as a
failure of that check, so one bad answer never hides the rest.

The checks are `caps` (the handshake capabilities equal what the engine
answers in-process, `ExpectedCaps::of`), `count_tokens_stable`,
`greedy_deterministic` (two greedy runs after `warm_reset` say the same),
`kv_roundtrip` (`kv_save_to` then `kv_load_from` restores a session that
continues identically), `kv_wrong_signature` (a different signature loads as
`false`), `cancel_within_5s` (an interrupt ends a generation, reported as
interrupted, within five seconds) and `release_session_idempotent` (two
releases in a row leave the engine answering as before). Eight more checks
cover version 3 and run only when the engine advertises the capability:
`aside`, `forked_aside`, `decide`, `batch`, `multiplexed`, `steering`,
`vision` and `handles` (a restore returns the session to its snapshot, and
`reset_and_load_handle` reaches the same state). `Expect::kv_by_path` false
skips the two KV checks, for an engine with no durable KV.

For Flint the command is

    PLANK_NO_DS4=1 cargo test -p flint-plugin --test conformance

which builds a tiny Flint GGUF, starts the real `flint-plugin` binary on the
CPU and runs the suite over its stdio. A new plugin adds the same few lines as
a test: spawn the binary with `PluginEngine::spawn_command`, build the
expectation from an in-process engine on the same file, and assert
`report.ok()`. The suite's own tests (`cargo test -p engine-conformance`) show
it passing for a served `EchoEngine` and failing exactly the signature check
for an engine whose `kv_load_from` always answers `true`.

## Quick harness (`--chat`)

An engine binary can also be a bare chat harness for quick tests, with no
agent and no system prompt. `engine_host::chat::chat` reads one stdin line per
user turn, grows a flat transcript that begins at the first user turn
(`[user]\n{text}\n`, then `[assistant]\n{reply}\n`, the shape the native
families parse), streams the reply to stdout, and appends it so the next turn
reuses the KV prefix. A stats line (tokens, tok/s, prefilled tokens, context
in use) goes to stderr after each turn, so stdout can be piped. A blank line
is skipped; `/quit` or end of input ends it; the first Ctrl-C stops the reply
in progress and returns to the prompt, a second exits. The turn shape is a
`TurnFormat`, `Flat` by default, so an engine that needs another transcript
plugs its own. `flint-plugin <model.gguf> --chat [--temp F] [--max-tokens N]`
wires it to Flint (other flags as usual); with `--chat` the binary does not
speak the protocol, and a `> ` prompt is written to stderr only on a terminal.
The native adapter needs no `[system]` section: a transcript ending on a user
turn starts the reply itself, which a `native-engine` test pins.

## Installing a plugin

A plugin lives under `~/.plank/plugins/engines/<name>/`:

- `<binary>` is the executable, named by the catalog entry's `binary`.
- `installed.json` records the installed `version` and `sha256`. It is written last, so its presence means the whole install
  landed.

Trust is kept beside the plugin directories, in
`~/.plank/plugins/engines/trust.json`, as the SHA-256 the user accepted for
each plugin name.

The trust flow is by exact hash. The first time a plugin is installed plank
asks once, `[y/N]`, on a terminal stdin (a stdin that is not a terminal is
refused without asking). The answer is stored against the binary's hash, so a
release with a different hash asks again, and a declined or unanswered prompt
falls back to the in-process engine. The installed binary is re-hashed at every
launch, and again just before every start, a crash restart included, so a
swapped or edited file reads as not installed and is never run. A reinstall
restores the hash that was already trusted, so it is a silent re-download, not
a new question; a different hash asks again. If the file no longer matches when
a crashed plugin is to be restarted, the restart is refused with one stderr
line and the engine stays failed.

## The managed route and crashes

The route itself (`PLANK_ENGINE_PLUGINS=1`, the one-line fallback to the
in-process engine, `plank: flint plugin unavailable: <reason>; running Flint
in-process`, and the rule that `PLANK_FLINT_PLUGIN` wins over it) is described
above under "The managed route".

A plugin that dies mid-session is replaced, on the managed route and on the
`PLANK_FLINT_PLUGIN` and `PLANK_DS4_PLUGIN` routes alike. The failed call is reported as a crash and
nothing is replayed; plank prints one dim line (`engine plugin restarted`).
The fresh process has an empty session, so before it serves anything plank
replays the last think mode and trusted system prefix the core set, which are
configuration and not session work. A `generate` after a restart then simply
runs on the fresh process with the full prompt, prefilling cold. When the
crash was met by a call with no error channel (`count_tokens`, for one), the
next `warm_*`, KV or `set_kv` call reports it once as a crash, because a
silently empty session would be wrong for those. A plugin is restarted at
most three times in the life of the engine, and never twice in a row without
a completed request between the restarts; after that every call reports the
crash and nothing is spawned again.

## Producing a catalog entry from a release

Tagging `engine-plugin-vX.Y.Z` (or running the workflow by hand) runs
`.github/workflows/engine-plugin.yml`. It tests `flint-plugin` on one runner,
builds it for `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`,
`aarch64-apple-darwin`, `x86_64-apple-darwin` (a cross build on the arm64
runner, not run in CI) and `x86_64-pc-windows-msvc`, uploads each binary as
`flint-plugin-<triple>[.exe]`, and for a tag attaches them to the release. Each
build job also prints, in its summary, the target's entry:

    .github/scripts/plugin-catalog-entry.sh flint-plugin-<triple> <download url>
    {"url":"...","bytes":123,"sha256":"..."}

The catalog entry is added by hand once the release exists: copy each target's
JSON under `plugins.flint.targets.<triple>` in `engines.json`, alongside the
plugin's `version`, `binary` and `syntax_id`. The catalog `version` stays at 2
(`FINDINGS.md`, "The flint catalog entry shipped without a catalog version
bump"): releases 7.0.8 and older adopt any remote catalog with a higher
version and treat families other than `gemma` as ds4, so a bump would offer
them downloads their C engine cannot open. The entry therefore reaches users
in a new plank release's compiled-in `engines.json`, or through the remote
catalog layer only once clients that tolerate it are the floor. A rotated
hash needs a plank release the same way. No release URL is committed before
the release exists.

For a ds4 family the same script takes the family and prints that family's whole
`plugins` entry, the target keyed by the triple in the file name:

    .github/scripts/plugin-catalog-entry.sh ds4-plugin-aarch64-apple-darwin <url> ds4-deepseek
    {"ds4-deepseek":{"version":1,"binary":"ds4-plugin","syntax_id":"dsml41","targets":{"aarch64-apple-darwin":{...}}}}

## What keeps it honest

`crates/flint-plugin/tests/dependency_guard.rs` runs `cargo tree` on
`flint-plugin` and fails if its normal dependency graph contains the `plank`
package or `local-inference-engine`, so a plugin can never quietly start
linking the root crate or the C engine.
`crates/flint-plugin/tests/hosted_flint.rs` drives the real binary through
`PluginEngine` and checks it answers exactly as the in-process
`FlintEngine` on the same file. `tests/plugin_engine.rs` does the same for a
tiny Gemma engine hosted behind a pipe, including the KV files written and
read by path.
`crates/flint-plugin/tests/conformance.rs` runs the conformance suite against
the real binary, and `crates/ds4-plugin/tests/hosted_ds4.rs` does for ds4 on a
checkpoint you supply.
