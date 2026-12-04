// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The ds4 C engine behind plank's [`Engine`](engine_api::engine::Engine) trait.
//!
//! `ds4engine` is present only under the `ds4_engine` cfg, which `build.rs`
//! sets when `local-inference-engine` compiled (or linked) the C core; without
//! it (`PLANK_NO_DS4=1`, or no `refs/ds4`) the crate is an empty shell. plank
//! re-exports the module as `plank::ds4engine`.
//!
//! The private helpers the engine alone uses (the fork scheduler, the KV
//! snapshot guard, the C-owned buffer copy and the fd-2 chatter filter) live
//! beside it. They are compiled in tests without the engine too, so their own
//! tests keep running on the `PLANK_NO_DS4=1` path.

#[cfg(any(ds4_engine, test))]
pub(crate) mod cbuf;
#[cfg(all(unix, any(ds4_engine, test)))]
pub(crate) mod ds4chatter;
#[cfg(ds4_engine)]
pub mod ds4engine;
/// Plugin-side KV handles: the byte-capped in-memory snapshot table.
#[cfg(any(ds4_engine, test))]
pub(crate) mod handles;
/// Cooperative round-robin over several sessions on the caller's thread — the
/// hostless counterpart to plank's `EngineHost` scheduler, for fanning out forks.
#[cfg(any(ds4_engine, test))]
pub(crate) mod slice;
#[cfg(any(ds4_engine, test))]
pub(crate) mod snapshot;
