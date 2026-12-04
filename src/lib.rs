// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Plank: a Rust port of the ds4 agent.
//!
//! The port proceeds functionality-by-functionality from the C reference in
//! `refs/ds4/ds4_agent.c`, not line-by-line. Each module maps to one functional
//! section of the original agent.

pub mod agents;
pub mod agentsmd;
pub mod anim;
pub mod arcade;
pub mod branch;
pub mod buddy;
pub mod cbuf;
pub mod checkpoint;
pub mod claudeplugin;
pub mod compact;
pub mod complete;
pub mod config;
pub mod configform;
pub mod consent;
pub mod context;
pub mod ctxreport;
pub mod cursor;
pub mod debugmirror;
/// Document ingestion for the `read` tool (PDF → Markdown). Always compiled so
/// the extension routing is CI-tested; the conversion itself needs `docparse`.
pub mod doc;
pub mod download;
pub mod downloader;
#[cfg(ds4_engine)]
pub mod ds4engine;
/// The no-engine stand-in for the cancel-flag entry points `ui.rs` calls
/// unconditionally. Without the native engine no generation reads the flag,
/// but the flag itself keeps the real one's per-thread semantics, so the
/// front end's pressure-stop bookkeeping behaves the same either way.
#[cfg(not(ds4_engine))]
pub mod ds4engine {
    use std::cell::Cell;

    thread_local! {
        /// Whether a memory-pressure cancel is raised on this thread.
        static PRESSURE: Cell<bool> = const { Cell::new(false) };
    }

    /// Raises a memory-pressure cancel on the calling thread.
    pub fn request_pressure_cancel() {
        PRESSURE.with(|f| f.set(true));
    }

    /// True when the last stop was a memory-pressure yield.
    #[must_use]
    pub fn cancelled_by_pressure() -> bool {
        PRESSURE.with(Cell::get)
    }

    /// Clears the cancel flag.
    pub fn clear_cancel() {
        PRESSURE.with(|f| f.set(false));
    }
}
#[cfg(unix)]
pub mod ds4chatter;
/// Token-primary transcript core for the ds4 backend (issue #58). FFI-free and
/// always compiled so its reconciliation/persistence logic is CI-tested; the
/// gated `ds4engine` drives it.
#[cfg(ds4_engine)]
pub mod ds4web;
pub mod dump;
pub use trace_stream::dsml;
pub mod editor;
pub use engine_api::{decide, ds4tokens, engine, kvcache};

#[cfg(test)]
mod engine_ffi_tests;
pub mod enginefit;
pub mod enginemigrate;
pub mod enginenote;
pub mod engineplugin;
pub mod enginepick;
pub mod engines;
pub mod errlog;
pub mod experts;
pub mod export;
pub mod fakegpu;
pub mod feedback;
/// The ds4 C API, re-exported from `crates/local-inference-engine` so `crate::ffi` paths
/// keep working.
pub use local_inference_engine::ffi;
/// Flint behind [`engine::Engine`], over the native-Rust `flint-engine`
/// crate (candle on Metal). On by default, like Gemma.
#[cfg(feature = "flint")]
pub mod flintengine {
    pub use native_engine::flintengine::*;
}
pub mod framebridge;
/// Gemma 4 behind [`engine::Engine`], over the native-Rust `gemma-engine`
/// crate (candle on Metal). Needs no submodule, so it is on by default.
#[cfg(feature = "gemma")]
pub mod gemmaengine {
    pub use native_engine::gemmaengine::*;
}
pub mod gguf;
pub mod ggufdelta;
pub mod goal;
pub mod gpuyield;
pub mod grid;
pub mod guard;
pub mod hints;
pub mod home;
pub mod hooks;
pub mod host;
pub mod imagepaste;
/// Inkling's memory budget, shared by the engine and the engine menu, so it
/// is compiled in builds without the engine too. The arithmetic is in
/// `native-engine`; the compaction-dependent part stays here.
pub(crate) mod inklingbudget;
/// Inkling 2 behind [`engine::Engine`], over the native-Rust `inkling-engine`
/// crate (Metal). On by default, like Gemma and Flint.
#[cfg(feature = "inkling")]
pub mod inklingengine {
    pub use native_engine::inklingengine::*;
}
pub mod insights;
pub mod interrupt;
pub mod kvgc;
pub mod kvladder;
pub mod kvmeta;
pub mod kvpane;
/// Volatility-tiered KV cache planning (issues #60, #64). FFI-free and always
/// compiled so the tier walk is CI-tested; the gated `ds4engine` executes it.
pub mod kvtier;
pub mod kvtree;
#[cfg(target_os = "linux")]
pub mod landlock;
pub mod logo;
pub mod lowil;
pub mod manifest;
pub mod memextract;
pub mod memory;
pub mod mempressure;
#[cfg(feature = "builtin_editor")]
pub mod miniedit;
pub mod names;
/// A native-Rust model behind [`engine::Engine`], generic over its family
/// (Gemma, Flint and Inkling): the transcript reconcile, the KV and the warm walk.
#[cfg(any(feature = "gemma", feature = "flint", feature = "inkling"))]
pub mod nativeengine {
    pub use native_engine::nativeengine::*;
}
pub mod notify;
#[cfg(feature = "use_obscura")]
pub mod obscura_web;
pub mod openfile;
pub mod platform;
pub mod pluginengine {
    pub use engine_client::*;
}
pub mod plugins;
pub mod prefix;
pub mod profile;
pub mod profileedit;
pub mod profiles;
pub mod provenance;
pub mod remote;
pub use trace_stream::render;
pub mod filehistory;
pub mod gitguard;
pub mod repro;
pub mod resumepane;
pub mod sandbox;
pub mod serve;
pub mod session;
pub mod sessionindex;
pub mod settings;
pub mod singleton;
pub mod skills;
pub mod slashmenu;
/// Cooperative round-robin over several sessions on the caller's thread — the
/// hostless counterpart to `EngineHost`'s scheduler, for fanning out forks.
pub mod slice;
pub mod snapshot;
pub mod speeds;
pub mod spill;
pub mod stats;
pub mod status;
pub mod statusbar;
#[cfg(unix)]
pub mod stderrline;
#[cfg(windows)]
#[path = "stderrline_windows.rs"]
pub mod stderrline;
pub mod steervec;
pub mod suggest;
pub mod sysprompt;
pub mod tasks;
pub mod templates;
pub mod title;
pub mod toks;
pub mod tools;
pub mod trace;
pub mod treedigest;
pub mod tui;
pub mod ui;
pub mod uiremote;
pub mod upgrade;
pub use trace_stream::viz;
pub mod warmscreen;
pub mod warp;
pub mod wasmcaps;
pub mod wasmevents;
pub mod wasmglyph;
pub mod wasmhost;
pub mod wasmreg;
pub mod wasmsig;
pub mod worker;
pub mod worktree;
pub mod yieldpolicy;
