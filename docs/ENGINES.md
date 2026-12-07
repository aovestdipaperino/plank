# Engine layer architecture

plank talks to every model through one trait, `Engine` (`src/engine.rs`). Everything above it (the agent loop in `ui.rs`, sessions, compaction, KV discipline, tools) is engine-agnostic. Everything below it is a family-specific runtime. This document describes how the pieces fit, how a model file becomes an engine, and what to touch to add a family.

## Layers

```
 agent core (ui.rs, session.rs, compact.rs, kvladder.rs)
        │  Engine trait: generate, warm_*, get_kv/set_kv, count_tokens, ctx_size
 ┌──────┴────────────────────────────────────────────────────────────────┐
 │ EchoEngine   FakeGpuEngine   UnloadedEngine   NativeEngine<F>         │
 └────────────────────────────────────────────────────┬──────────────────┘
                                                      │ F: NativeFamily
                           ┌──────────────┬───────────┼──────────┐
                         Qwen4          Gemma       Flint     Inkling*
                     qwen4-engine   gemma-engine flint-engine inkling-engine
```

`*` Qwen4 and Inkling wrap their own session types (`Qwen4Session`, `InklingSession`) behind `NativeSession` and plug into the same `NativeEngine<F>` adapter.

## The `Engine` trait

`Engine` is the whole contract the agent needs:

- **Generation:** `generate` streams a reply from a prompt and options (think mode, limits, sampling, stop conditions). Optional variants (`generate_aside`, `generate_aside_forked`, `generate_multiplexed`, `decide`) are gated by `supports_*` methods, so an engine that cannot do them says so instead of failing.
- **Warm session:** `warm_reset`, `warm_append`, `warm_append_system`, `warm_sync` keep one live session across turns, so only the new suffix is prefilled.
- **KV:** `get_kv`/`set_kv` snapshot and restore the cache; `kv_reuse_probe` and `kv_truncates_exactly` tell the agent whether a divergence behind the live end rebuilds from zero (and so whether fork snapshots and ladder rungs are needed). `release_session` and `can_release_gpu` support the GPU-yield cycle.
- **Facts:** `ctx_size`, `model_name`, `count_tokens`, `is_local`, `has_vision`, `spec_capable`, `max_parallel`.

Defaults make an engine small: only `generate` and `ctx_size` are required.

## The engines that exist

| Engine | Where | Notes |
| --- | --- | --- |
| `EchoEngine` | `engine.rs` | Always available stub. Keeps the app and every `cargo test --lib` runnable with no model. |
| `FakeGpuEngine`, `UnloadedEngine` | `fakegpu.rs`, `gpuyield.rs` | Test double and the placeholder left while the GPU is yielded to a foreground command. |
| `NativeEngine<F>` | `nativeengine.rs` | Shared adapter for all native Rust families (below). |

## `NativeEngine<F: NativeFamily>`

A native family supplies only model-specific parts; the adapter owns everything every family would otherwise reimplement: span reconciliation against the transcript, exact truncation, snapshots, the RAM-sized default context, the `PLANK_KV_DEBUG` trace.

A family implements two traits:

- `NativeFamily`: `open` (load weights on a device), `probe` (context length and KV bytes per token from the header alone), `session` (an empty session of at most `ctx` tokens), `kv_bytes_per_token`, `context_length`, `truncates_exactly`, plus a `Translator` that turns sampled ids into text (and tool-call stanzas).
- `NativeSession`: `tokens`, `ctx`, `reusable`, `truncate`, `prefill`, `step`, and an optional zero-copy greedy step.

| Family | Module | Crate | Backends |
| --- | --- | --- | --- |
| Qwen4 (`qwen4exp`) | `qwen4engine.rs` | `qwen4-engine` | Metal, CPU |
| Gemma 4 | `gemmaengine.rs` | `gemma-engine` (candle) | Metal, CUDA, CPU |
| Flint | `flintengine.rs` | `flint-engine` (NVFP4 kernels over gemma-engine's session and sampler) | Metal, CPU |
| Inkling 2 | `inklingengine.rs` | `inkling-engine` | Metal (macOS only) |

Per-family detail lives in `GEMMA.md`, `FLINT.md` and `INKLING.md`.

## The Qwen4 engine

`crates/qwen4-engine` is a pure-Rust Qwen4-35B-A3B (`qwen4exp`) runtime. Its seam is the `Stepper` trait (`src/qwen4/session.rs`): `CpuStepper` runs on std threads on any platform (`PLANK_QWEN4_CPU=1` forces CPU), and on macOS `MetalStepper` runs one-encoder decode and batched prefill graphs on the vendored `.metal` kernels (`crates/qwen4-engine/metal/`, assembled by `build.rs`) with all 256 experts resident and the 38 GiB n-gram PLE table read on demand from disk. `Session` manages f16 KV + GDN recurrent checkpoints (geometric retention) and v2 snapshot trailers carrying the active directional-steering variant. `Qwen4Family` and `Qwen4Session` (`src/qwen4engine.rs`) plug it into `NativeEngine<Qwen4Family>` with `Engine::supports_steering() == true`.

Correctness is pinned by fixture-replay tests (kernels, tokenizer, chat, CPU forward, session, Metal decode/prefill, and directional steering) recorded from the C oracle before it was removed; they cannot be regenerated from the repo.

## From a model file to an engine

1. **Catalog** (`engines.rs`, `engines.json`): an *engine* is a named main model plus optional companions. Layers: compiled-in baseline, a fetched cache, then `~/.plank/engines.local.json` (the only layer that may point at a local `path`). `--model <name|path>` or `engine.model` selects one; `qwen4fast` is the default engine (in `~/.plank/engines.local.json` until download URLs are published in `engines.json`).
2. **Fit** (`enginefit.rs`): per engine, can this machine run it? Checks build support, memory (resident weights plus KV at the 8K minimum window within 80% of RAM for native families; for Qwen4 the 38.15 GiB n-gram PLE table stays on disk), disk for missing bytes, and refuses families the build does not support. The menu (`enginepick.rs`) dims what does not fit.
3. **Family** (`gguf.rs`, `ModelFamily`): a catalog `"family"` hint routes a not-yet-downloaded file; a file given by path is classified by its own `general.architecture`.
4. **Routing** (`main.rs`): `make_local_engine` routes through `route_native` for Qwen4, Gemma, Flint and Inkling, refusing unsupported architectures cleanly. Nothing claimed the model: `EchoEngine`.
5. **Download** (`downloader.rs`, `download.rs`): a detached helper streams artifacts into staging, SHA-256 verified; the install manifest moves last so its presence proves the whole set landed.

## Invariants

- The agent never sees a family: no engine-specific branches above the trait. Capabilities are asked through `supports_*`/`has_*` methods.
- A transcript prefix is reused only when tokens genuinely match; a stale checkpoint is rebuilt, never trusted.
- Wire formats and prompt text are fixed by committed fixtures, not by an engine.
- Native crates stay free of C (`unsafe` only inside Metal modules), and clippy pedantic runs with `-D warnings`.

## Adding a family

1. A runtime crate with a session that can prefill, step, truncate and snapshot.
2. A `NativeFamily`/`NativeSession` impl and an `engine` module, or a direct `Engine` impl if the family cannot share the adapter.
3. A `ModelFamily` variant and its `general.architecture` mapping in `gguf.rs`; a Cargo feature.
4. An arm in `route_native_with` (or its own router) and its fit rules in `enginefit.rs`.
5. Catalog entries with a `"family"` hint and `kvBytesPerToken`.
6. A chat/tool-call translator in `trace-stream`, and parity fixtures for anything the model was trained on byte-for-byte.
