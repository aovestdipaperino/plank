// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Model-gated smoke test of the pure-Rust ds4 engine behind plank's `Engine`
//! trait. Needs the `ds4-rust` feature and a `DeepSeek` V4.1 GGUF at
//! `DS4_RUST_GGUF`, else `~/.plank/ds41.gguf`; without one it passes
//! without doing anything. The Rust engine takes no `/tmp/ds4.lock`.
//!
//! The C oracle (`crates/ds4-engine/tests/fixtures/logits_oracle.json`) is
//! teacher-forced over the prompt positions only, so it pins the prompt and
//! the first generated token, not an 8-token continuation: this test checks
//! that the engine builds case 0's exact prompt, that its first greedy token
//! is the C's argmax after it, and that it then decodes up to 8 tokens and
//! round-trips the session through `get_kv`/`set_kv`.

#![cfg(feature = "ds4-rust")]

use std::path::PathBuf;

use plank::ds4rustengine::Ds4RustEngine;
use plank::engine::{Engine, EngineEvent, GenerationOptions, Prompt, ThinkMode};

fn model_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("DS4_RUST_GGUF") {
        return Some(p.into());
    }
    let home = std::env::var_os("HOME")?;
    let p = PathBuf::from(home).join(".plank/ds41.gguf");
    p.exists().then_some(p)
}

/// Case 0 of the logits oracle: its prompt ids and the C's argmax after the
/// last of them.
fn oracle_case0() -> (Vec<u32>, u32) {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/crates/ds4-engine/tests/fixtures/logits_oracle.json"
    );
    let text = std::fs::read_to_string(path).expect("logits oracle fixture");
    let v: serde_json::Value = serde_json::from_str(&text).expect("oracle json");
    let case = &v["cases"][0];
    assert_eq!(case["kind"], "chat");
    assert_eq!(case["text"], "Hello");
    let tokens: Vec<u32> = case["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(|t| u32::try_from(t.as_u64().expect("token id")).expect("u32"))
        .collect();
    let last = case["positions"]
        .as_array()
        .expect("positions")
        .last()
        .expect("a position");
    let argmax = u32::try_from(last["argmax"].as_u64().expect("argmax")).expect("u32");
    (tokens, argmax)
}

#[test]
fn rust_engine_builds_the_c_prompt_and_greedy_decodes() {
    let Some(path) = model_path() else {
        eprintln!("skipped: no DeepSeek V4.1 GGUF");
        return;
    };
    let (prompt, argmax) = oracle_case0();
    let mut engine = Ds4RustEngine::open(&path, 512).expect("open the model");
    assert_eq!(engine.model_name(), "DeepSeek V4.1 Flash");
    // The oracle's chat case has thinking off and no effort preamble.
    engine.set_think_mode(ThinkMode::Off);
    let opts = GenerationOptions {
        n_predict: 8,
        temperature: 0.0,
        think_mode: ThinkMode::Off,
        think_tool_recovery: false,
        ..GenerationOptions::default()
    };
    let mut text = String::new();
    let t0 = std::time::Instant::now();
    let stats = engine
        .generate(
            Prompt::Flat("[user]\nHello\n"),
            &opts,
            &|| false,
            &|| true,
            &mut |ev| {
                if let EngineEvent::Text(t) = ev {
                    text.push_str(&t);
                }
            },
        )
        .expect("generate");
    eprintln!(
        "ds4-rust smoke: {} tokens in {:.1}s: {text:?}",
        stats.generated,
        t0.elapsed().as_secs_f64()
    );
    let held = engine.session_tokens().to_vec();
    assert_eq!(
        &held[..prompt.len()],
        prompt.as_slice(),
        "the C's prompt ids"
    );
    assert!(stats.generated >= 1 && stats.generated <= 8);
    assert_eq!(
        held.len(),
        prompt.len() + usize::try_from(stats.generated).unwrap()
    );
    assert_eq!(
        held[prompt.len()],
        argmax,
        "first greedy token is the C's argmax"
    );
    assert!(!text.is_empty());

    let kv = engine.get_kv().expect("a live session snapshots");
    engine.set_kv(&kv).expect("its own snapshot restores");
    assert_eq!(engine.session_tokens(), held.as_slice());
}
