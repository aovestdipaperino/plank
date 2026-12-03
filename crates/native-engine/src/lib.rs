// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The native-Rust engine adapter ([`nativeengine::NativeEngine`]) and the
//! two OS probes it needs ([`sys`]), outside the plank root crate so an
//! engine plugin can link them without plank.

/// A native-Rust model behind [`engine_api::engine::Engine`], generic over its
/// family (Gemma, Flint and Inkling): the transcript reconcile, the KV and the
/// warm walk.
#[cfg(any(feature = "gemma", feature = "flint", feature = "inkling"))]
pub mod nativeengine;
pub mod sys;
