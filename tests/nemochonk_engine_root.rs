// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Pins plank's `NemoChonk` (Mistral dialect) tools prompt for `native-engine`'s
//! `NemoChonk` tests.
//!
//! `native-engine` cannot build the prompt (it lives in the plank root), so
//! its tests read a pinned copy; this test is what keeps that copy equal to
//! what the builder writes. Regenerate with
//! `PLANK_REGEN_FIXTURES=1 cargo test --test nemochonk_engine_root`.

#![cfg(feature = "qwen4")]

use std::path::Path;

#[test]
fn the_native_engine_fixture_is_the_real_nemochonk_tools_prompt() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("crates/native-engine/tests/fixtures/nemochonk_tools_prompt.txt");
    let got = plank::sysprompt::nemochonk_tools_prompt_for_tests();
    if std::env::var_os("PLANK_REGEN_FIXTURES").is_some() {
        std::fs::write(&path, &got).unwrap();
        return;
    }
    let want = std::fs::read_to_string(&path)
        .unwrap_or_else(|_| panic!("missing fixture; regenerate with PLANK_REGEN_FIXTURES=1"));
    assert!(
        got == want,
        "the NemoChonk tools prompt drifted; review and regenerate if intended"
    );
}
