//! Pins plank's Inkling tools prompt for `native-engine`'s Inkling tests.
//!
//! `native-engine` cannot build the prompt (it lives in the plank root), so
//! its tests read a pinned copy; this test is what keeps that copy equal to
//! what the builder writes. Regenerate with
//! `PLANK_REGEN_FIXTURES=1 cargo test --test inkling_engine_root`.

#![cfg(feature = "inkling")]

use std::path::Path;

#[test]
fn the_native_engine_fixture_is_the_real_inkling_tools_prompt() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("crates/native-engine/tests/fixtures/inkling_tools_prompt.txt");
    let got = plank::sysprompt::inkling_tools_prompt_for_tests();
    if std::env::var_os("PLANK_REGEN_FIXTURES").is_some() {
        std::fs::write(&path, &got).unwrap();
        return;
    }
    let want = std::fs::read_to_string(&path)
        .unwrap_or_else(|_| panic!("missing fixture; regenerate with PLANK_REGEN_FIXTURES=1"));
    assert!(
        got == want,
        "the Inkling tools prompt drifted; review and regenerate if intended"
    );
}
