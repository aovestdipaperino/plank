// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! plank's model-token stream renderer, shared by the `plank` agent and the
//! `plank-console` Turbo Vision monitor.
//!
//! The pipeline is three layers, each usable on its own:
//!
//! - [`call`], [`qwen`], [`gemma`], [`flint`], [`mistral`] — shared tool-call types and
//!   strict streaming parsers for the supported tool-call dialects.
//! - [`viz`] — [`viz::StreamRenderer`], which splits a raw byte stream into
//!   visible text, thinking text, tool banners and error banners, driving a
//!   [`viz::RenderSink`].
//! - [`render`] — [`render::TokenRenderer`], the byte-at-a-time ANSI markdown
//!   and syntax-highlighting renderer.

pub mod call;

/// This crate's version; an engine host and its client compare it in the handshake.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub mod flint;
pub mod gemma;
pub mod mistral;
pub mod qwen;
pub mod render;
pub mod sink;
pub mod syntax;
pub mod viz;

pub use sink::TerminalSink;
