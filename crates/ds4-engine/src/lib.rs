// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `DeepSeek` V4 / V4.1 inference in native Rust. Milestone 1: the GGUF reader
//! and the tokenizer. The C engine in `refs/ds4` is the oracle: every result
//! here is checked token for token against recorded fixtures from it.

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
pub mod router;
pub mod session;
pub mod swa;
pub mod tokenizer;
pub mod v41;

#[cfg(test)]
mod testgguf;

pub use error::{Error, Result};
