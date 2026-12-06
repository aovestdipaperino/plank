// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `DeepSeek` V4.1 inference in native Rust: the GGUF reader, the tokenizer
//! and chat templates, the CPU forward pass, the session with its undo
//! journal, and the Metal stepper. The ds4 C engine was the oracle: every
//! result here is checked against fixtures recorded from it (`tests/fixtures/`).
//! The C engine, its submodule (`refs/ds4`) and the recorders were removed
//! from plank after commit 323ea7d7, so the fixtures are regression pins now
//! and can no longer be regenerated; source paths such as `refs/ds4/ds4.c`
//! in this crate's comments name the C at `refs/ds4` commit 68ba9aa5.

#![deny(unsafe_code)]

pub mod attn;
pub mod compressor;
pub mod dense;
pub mod engram;
pub mod error;
pub mod ffn;
pub mod forward;
pub mod gguf;
pub mod indexer;
pub mod kvquant;
#[cfg(all(feature = "metal", target_os = "macos"))]
#[expect(
    unsafe_code,
    reason = "Metal FFI: Objective-C calls and shared buffer contents"
)]
pub mod metal;
pub mod model;
pub mod moe;
pub mod ops;
pub mod quant;
pub mod qwen4;
pub mod router;
pub mod session;
pub mod swa;
pub mod tokenizer;
pub mod v41;

#[cfg(test)]
mod testgguf;

pub use error::{Error, Result};
