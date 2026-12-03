// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The Gemma and Flint families live in this crate, each behind its feature,
//! so an engine plugin can link them without the plank root.

#[cfg(feature = "gemma")]
#[test]
fn gemma_engine_resolves() {
    let none: Option<native_engine::gemmaengine::GemmaEngine> = None;
    assert!(none.is_none());
}

#[cfg(feature = "flint")]
#[test]
fn flint_engine_resolves() {
    let none: Option<native_engine::flintengine::FlintEngine> = None;
    assert!(none.is_none());
}
