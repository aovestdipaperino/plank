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
  `plank::flintengine`. Inkling still lives in the root (`inklingengine.rs`,
  `inklingbudget.rs`), because it pulls too much of it to move yet.
- `crates/flint-plugin` is the first plugin binary:
  `flint-plugin <model.gguf> [--ctx N] [--cpu]` opens native-engine's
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

## What plan 3b adds

Today a plugin is something a developer builds and points plank at. Plan 3b
makes it a product: an `engines.json` entry for a plugin (URL, SHA-256,
size, syntax id, binary name), installed under
`~/.plank/plugins/engines/<name>/` by the existing downloader with its
SHA-256 verification; a one-time trust prompt on that exact hash, asked
again whenever the hash changes; the engine menu dimming a plugin engine
that cannot launch on this machine; a crashed plugin respawned with one dim
line; and a conformance suite every plugin must pass.
