# Engine plugins

Status: the protocol, the host, the client and a standalone Flint plugin
binary are implemented, behind two opt-in environment variables. Nothing
about the default launch changes: with neither variable set, every engine
runs inside the plank process exactly as before.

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
  `PROTOCOL_VERSION`.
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
- `crates/flint-plugin` is the first plugin binary:
  `flint-plugin <model.gguf> [--ctx N] [--cpu|--metal|--cuda]` opens native-engine's
  `FlintEngine` and serves it on stdio, logging to stderr. With no `--ctx`
  it sizes the window from the RAM up to the file's own, as a plank launch
  without `-c` does; without `--cpu` it opens on Metal on macOS and on the
  CPU elsewhere.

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

After the handshake plank sends requests (`Generate`, `Cancel`,
`CountTokens`, the warm-walk requests, `GetKv`/`SetKv`, `SaveKv`/`LoadKv`,
`Shutdown` and the rest) and reads responses; a generation streams `Event`s
and ends with `Done` or `Failed`. Durable KV snapshots cross by path, not by
value: `SaveKv` and `LoadKv` carry only the file path and the signature, and
the engine reads or writes the file on its own side. The reasons and the
by-value exceptions are in `docs/KV-CACHE.md`, section "Across the engine
boundary".

## Turning it on

Two variables route an engine to another process. Both are ignored by
`plank serve`, and both are ignored inside a host, so a host never spawns
another host.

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

In both cases the model download still happens in plank before the spawn,
where a missing model can be offered on the terminal (the child's stdin is
the protocol pipe). The child's stderr is appended to
`~/.plank/engine-host.log`, and it runs in its own process group, so a
Ctrl-C at the terminal reaches only plank, which cancels over the protocol.
A hosted engine has no reopen factory, so the GPU-yield cycle does not
apply to it.

## The managed route

`PLANK_ENGINE_PLUGINS=1` (exactly `1`) routes Flint through the plugin the
catalog's `plugins` section lists, installed under
`~/.plank/plugins/engines/<name>/` and trusted by exact SHA-256. With the
variable unset nothing changes, including the engine menu, which renders
byte for byte as before.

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

The managed route decides in `flint_route` (`src/main.rs`), a pure function
over the environment value, the host flag, the arguments and the resolved
`Launch`, so its precedence is tested without a network or a `~/.plank`.

With `PLANK_ENGINE_PLUGINS=1` the engine menu adds a note to an engine whose
family a catalog plugin serves: `plugin not installed (<n> MiB)` when it has
to be downloaded, `plugin needs trust` when it is installed but untrusted,
nothing when it is ready. When the plugin has no build for this machine and
this plank build cannot run the engine in-process either, the engine is
dimmed as `no plugin for this platform`; when it can, the row is unchanged.
`enginefit::annotate_plugins` does this on top of the ordinary rows.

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

It must not link the `plank` package or `local-inference-engine`;
`crates/flint-plugin/tests/dependency_guard.rs` enforces that for Flint.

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
releases in a row leave the engine answering as before). `Expect::kv_by_path`
false skips the two KV checks, for an engine with no durable KV.

For Flint the command is

    PLANK_NO_DS4=1 cargo test -p flint-plugin --test conformance

which builds a tiny Flint GGUF, starts the real `flint-plugin` binary on the
CPU and runs the suite over its stdio. A new plugin adds the same few lines as
a test: spawn the binary with `PluginEngine::spawn_command`, build the
expectation from an in-process engine on the same file, and assert
`report.ok()`. The suite's own tests (`cargo test -p engine-conformance`) show
it passing for a served `EchoEngine` and failing exactly the signature check
for an engine whose `kv_load_from` always answers `true`.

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
`PLANK_FLINT_PLUGIN` route alike. The failed call is reported as a crash and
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
the real binary.
