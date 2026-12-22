// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The native-Rust engine adapter ([`nativeengine::NativeEngine`]) and the
//! two OS probes it needs ([`sys`]), outside the plank root crate so an
//! engine plugin can link them without plank.

/// Flint behind [`engine_api::engine::Engine`], over the native-Rust
/// `flint-engine` crate (candle on Metal).
#[cfg(feature = "flint")]
pub mod flintengine;
/// Gemma 4 behind [`engine_api::engine::Engine`], over the native-Rust
/// `gemma-engine` crate (candle on Metal).
#[cfg(feature = "gemma")]
pub mod gemmaengine;
/// Inkling's memory budget: pure arithmetic with no model or feature
/// dependency, so the root's engine menu can use it in every build.
pub mod inklingbudget;
/// Inkling 2 behind [`engine_api::engine::Engine`], over the native-Rust
/// `inkling-engine` crate (Metal).
#[cfg(feature = "inkling")]
pub mod inklingengine;
/// A native-Rust model behind [`engine_api::engine::Engine`], generic over its
/// family (Gemma, Flint, Inkling, Qwen4 and NemoChonk): the transcript reconcile, the KV and the
/// warm walk.
#[cfg(any(
    feature = "gemma",
    feature = "flint",
    feature = "inkling",
    feature = "nemochonk",
    feature = "qwen4"
))]
pub mod nativeengine;
/// `NemoChonk` (Mistral 5): section rendering, reply translation, stops and
/// effort over `qwen4-engine`'s `nemochonk` module.
#[cfg(feature = "nemochonk")]
pub mod nemochonkengine;
#[cfg(feature = "qwen4")]
pub mod qwen4engine;
pub mod sys;
