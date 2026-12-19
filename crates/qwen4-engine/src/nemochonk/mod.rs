// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `NemoChonk` (Mistral 5) inference: the CPU reference forward pass
//! (`forward`), its header and tensor binding (`config`, `model`), the
//! mixers (`gdn`, `attn`, with the lightning `indexer`), the feed-forward halves (`ffn`), the
//! hyper-connection and norm ops (`ops`), and the native chat renderer
//! (`chat`), the CPU backend for Qwen4's shared session (`session`), plus a
//! tiny test checkpoint (`toy`). See `docs/NEMOCHONK.md`.

/// The `general.architecture` value of a `NemoChonk` GGUF.
pub const ARCH: &str = "nemochonk";

pub mod attn;
pub mod chat;
pub mod config;
pub mod ffn;
pub mod forward;
pub mod gdn;
pub mod indexer;
pub mod model;
pub mod ops;
pub mod session;
#[doc(hidden)]
pub mod toy;
