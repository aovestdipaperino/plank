// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Replays the recorded Qwen4 tokenizer output
//! (`fixtures/qwen4/tokenizer.json`, recorded at `refs/ds4` 68ba9aa5) against
//! the Rust tokenizer. Needs the GGUF the fixture was recorded from:
//! `QWEN4_GGUF`, else `~/.plank/models/qwen4/Qwen4-35B-A3B-qwen4exp-Q4K.gguf`.
//! Without it the test passes with a message.

use std::path::PathBuf;

use qwen4_engine::gguf::Gguf;
use qwen4_engine::tokenizer::{Family, Vocab};
use serde_json::Value;

fn model_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("QWEN4_GGUF") {
        return Some(p.into());
    }
    let home = std::env::var_os("HOME")?;
    let p = PathBuf::from(home).join(".plank/models/qwen4/Qwen4-35B-A3B-qwen4exp-Q4K.gguf");
    p.exists().then_some(p)
}

fn ints(v: &Value) -> Vec<i64> {
    v.as_array()
        .expect("int array")
        .iter()
        .map(|t| t.as_i64().expect("int"))
        .collect()
}

fn tokens(case: &Value) -> Vec<i32> {
    ints(&case["tokens"])
        .into_iter()
        .map(|t| i32::try_from(t).expect("i32"))
        .collect()
}

fn bytes(v: &Value) -> Vec<u8> {
    ints(v)
        .into_iter()
        .map(|b| u8::try_from(b).expect("byte"))
        .collect()
}

/// The tokens as their text, for a readable failure.
fn decode(vocab: &Vocab, toks: &[i32]) -> String {
    let raw: Vec<u8> = toks.iter().flat_map(|&t| vocab.token_bytes(t)).collect();
    format!("{:?}", String::from_utf8_lossy(&raw))
}

#[test]
fn rust_qwen4_tokenizer_matches_the_c_engine() {
    let Some(path) = model_path() else {
        eprintln!("skipping: no Qwen4 GGUF (set QWEN4_GGUF or install the Q4K file)");
        return;
    };
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/qwen4/tokenizer.json")).expect("fixture json");
    let vocab = Vocab::from_gguf(&Gguf::open(&path).expect("open gguf")).expect("vocab");
    assert_eq!(vocab.family(), Family::Qwen4);

    let mut failures = Vec::new();
    let mut total = 0;
    for case in fixture["cases"].as_array().expect("cases") {
        total += 1;
        let want = tokens(case);
        let text = bytes(&case["text"]);
        let kind = case["kind"].as_str().expect("kind");
        let got = match kind {
            "text" => vocab.tokenize_text_bytes(&text),
            "rendered" => vocab.tokenize_rendered_chat_bytes(&text),
            other => panic!("unknown case kind {other}"),
        };
        if got != want {
            let shown = String::from_utf8_lossy(&text[..text.len().min(80)]).into_owned();
            failures.push(format!(
                "{kind} {shown:?}\n  want {want:?}\n       {}\n  got  {got:?}\n       {}",
                decode(&vocab, &want),
                decode(&vocab, &got)
            ));
        }
    }
    eprintln!(
        "{}/{total} cases match the recorded reference",
        total - failures.len()
    );
    assert!(
        failures.is_empty(),
        "{} case(s) differ from the recorded reference:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
