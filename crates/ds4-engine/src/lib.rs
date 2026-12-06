// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `DeepSeek` V4 / V4.1 inference in native Rust. Milestone 1: the GGUF reader
//! and the tokenizer. The C engine in `refs/ds4` is the oracle: every result
//! here is checked token for token against recorded fixtures from it.

pub mod attn;
pub mod error;
pub mod ffn;
pub mod gguf;
pub mod ops;
pub mod quant;
pub mod tokenizer;

#[cfg(test)]
mod testgguf;

pub use error::{Error, Result};
