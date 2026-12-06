// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Replays the C engine's recorded tokenizer output against the Rust
//! tokenizer. Needs the GGUF the fixture was recorded from: `DS4_RUST_GGUF`,
//! else `~/.plank/ds41.gguf`. Without it the test passes with a message,
//! like `tests/c_parity.rs` does without the submodule.

use std::path::PathBuf;

use ds4_engine::gguf::Gguf;
use ds4_engine::tokenizer::{Think, Vocab};
use serde_json::Value;

fn model_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("DS4_RUST_GGUF") {
        return Some(p.into());
    }
    let home = std::env::var_os("HOME")?;
    let p = PathBuf::from(home).join(".plank/ds41.gguf");
    p.exists().then_some(p)
}

fn tokens(case: &Value) -> Vec<i32> {
    case["tokens"]
        .as_array()
        .expect("tokens array")
        .iter()
        .map(|t| i32::try_from(t.as_i64().expect("int")).expect("i32"))
        .collect()
}

fn think(name: &str) -> Think {
    match name {
        "off" => Think::None,
        "high" => Think::High,
        "max" => Think::Max,
        other => panic!("unknown think mode {other}"),
    }
}

#[test]
fn rust_tokenizer_matches_the_c_engine() {
    let Some(path) = model_path() else {
        eprintln!("skipping: no GGUF (set DS4_RUST_GGUF or install ~/.plank/ds41.gguf)");
        return;
    };
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/tokenizer_oracle.json")).expect("fixture json");
    let vocab = Vocab::from_gguf(&Gguf::open(&path).expect("open gguf")).expect("vocab");

    let mut failures = Vec::new();
    let mut total = 0;
    for case in fixture["cases"].as_array().expect("cases") {
        total += 1;
        let want = tokens(case);
        let (label, got) = match case["kind"].as_str().expect("kind") {
            "text" | "rendered" => {
                let text = case["text"].as_str().expect("text");
                (format!("{text:?}"), vocab.tokenize_rendered_chat(text))
            }
            "chat" => {
                let system = case["system"].as_str().expect("system");
                let prompt = case["prompt"].as_str().expect("prompt");
                let mode = case["think"].as_str().expect("think");
                (
                    format!("chat({system:?}, {prompt:?}, {mode})"),
                    vocab
                        .encode_chat_prompt(system, prompt, think(mode))
                        .expect("chat"),
                )
            }
            other => panic!("unknown case kind {other}"),
        };
        if got != want {
            failures.push(format!("{label}\n  want {want:?}\n  got  {got:?}"));
        }
    }
    eprintln!(
        "{}/{total} cases match the C engine",
        total - failures.len()
    );
    assert!(
        failures.is_empty(),
        "{} case(s) differ from the C engine:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
