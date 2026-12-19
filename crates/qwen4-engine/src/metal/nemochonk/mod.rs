// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `NemoChonk` (95B-A7B) on Metal, over the same [`Context`](super::Context)
//! and library as Qwen4 (`metal/nemochonk.metal` is concatenated into it).
//! The CPU reference is [`crate::nemochonk`]; this backend mirrors its
//! layout.
//!
//! - [`weights`]: every trunk tensor resident in its own shared buffer, read
//!   from the file with `pread`, never through the CPU model's lazy caches.

pub mod weights;
