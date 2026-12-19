// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `NemoChonk` (Mistral 5) inference; this stub holds the architecture name the
//! tokenizer keys on until the model lands.

/// The `general.architecture` value of a `NemoChonk` GGUF.
pub const ARCH: &str = "nemochonk";

pub mod attn;
pub mod chat;
pub mod config;
pub mod ffn;
pub mod forward;
pub mod gdn;
pub mod model;
pub mod ops;
