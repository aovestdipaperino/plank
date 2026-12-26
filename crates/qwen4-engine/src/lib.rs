// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Qwen4-35B-A3B (`qwen4exp`) inference in native Rust: the GGUF reader, the
//! tokenizer and chat templates, the CPU forward pass, the session with
//! checkpoints and directional steering, and the Metal decode/prefill stepper.
//! The ds4 C engine (`refs/ds4` commit 68ba9aa5) was the oracle: every result
//! here is checked against fixtures recorded from it (`tests/fixtures/`).

#![deny(unsafe_code)]

pub mod error;
pub mod gguf;
#[cfg(all(feature = "metal", target_os = "macos"))]
#[expect(
    unsafe_code,
    reason = "Metal FFI: Objective-C calls and shared buffer contents"
)]
pub mod metal;
pub mod nemochonk;
pub mod quant;
pub mod qwen4;
pub mod tokenizer;
pub mod vision;

#[cfg(test)]
mod testgguf;

pub use error::{Error, Result};
