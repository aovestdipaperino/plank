// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `NemoChonk` (95B-A7B) on Metal, over the same [`Context`](super::Context)
//! and library as Qwen4 (`metal/nemochonk.metal` is concatenated into it).
//! The CPU reference is [`crate::nemochonk`]; this backend mirrors its
//! layout.
//!
//! - [`weights`]: every trunk tensor resident in its own shared buffer, read
//!   from the file with `pread`, never through the CPU model's lazy caches.
//! - [`hc`]: the static hyper-connection read and write.
//! - [`gdn`]: the gated delta net after its input projections.
//! - [`norm`]: `LayerNorm`, L2 and RMS row norms.
//! - [`cache`]: the attention blocks' f16 K/V and f32 indexer-key caches.
//! - [`attn`]: `NoPE` multi-query attention over that cache.
//! - [`indexer`]: the lightning indexer's keys, scores and exact top-k.
//! - [`moe`]: the router, the latent `MoE` block and the dense `ReLU²` FFN,
//!   each with its projections.
//! - [`graph`]: the forward pass over every block, with the projections
//!   the modules above leave to it, and the output head.
//! - [`stepper`]: [`stepper::NemoMetalStepper`], the session backend.

pub mod attn;
pub mod cache;
pub mod gdn;
pub mod graph;
pub mod hc;
pub mod indexer;
pub mod moe;
pub mod norm;
pub mod stepper;
pub mod weights;
