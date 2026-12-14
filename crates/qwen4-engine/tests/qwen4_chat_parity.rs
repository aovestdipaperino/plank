// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Replays the recorded Qwen4 chat building
//! (`fixtures/qwen4/chat.json`, recorded at `refs/ds4` 68ba9aa5:
//! `ds4_chat_begin`, `ds4_chat_append_think_prefix`,
//! `ds4_chat_append_message`, `ds4_chat_append_assistant_prefix`,
//! `ds4_encode_chat_prompt` and `ds4_token_text`) against `Vocab`. Needs the
//! GGUF the fixture was recorded from: `QWEN4_GGUF`, else
//! `~/.plank/models/qwen4/Qwen4-35B-A3B-qwen4exp-Q4K.gguf`. Without it the
//! test passes with a message.

use std::path::PathBuf;

use qwen4_engine::gguf::Gguf;
use qwen4_engine::tokenizer::{Family, Think, Vocab};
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

fn tokens(v: &Value) -> Vec<i32> {
    ints(v)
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

/// The chat fixtures hold valid UTF-8 only; the byte arrays keep JSON honest.
fn text(v: &Value) -> String {
    String::from_utf8(bytes(v)).expect("utf-8 chat text")
}

fn mode(v: &Value) -> Think {
    Think::from_mode(i32::try_from(v.as_i64().expect("mode")).expect("i32"))
}

fn decode(vocab: &Vocab, toks: &[i32]) -> String {
    let raw: Vec<u8> = toks.iter().flat_map(|&t| vocab.token_bytes(t)).collect();
    format!("{:?}", String::from_utf8_lossy(&raw))
}

/// Applies one case's ops; returns a label and the tokens.
fn run_chat(vocab: &Vocab, case: &Value) -> (String, Vec<i32>) {
    let mut out = Vec::new();
    let mut label = Vec::new();
    for op in case["ops"].as_array().expect("ops") {
        match op["op"].as_str().expect("op") {
            "begin" => {
                vocab.chat_begin(&mut out);
                label.push("begin".to_owned());
            }
            "think_prefix" => {
                vocab.append_think_prefix(&mut out, mode(&op["mode"]));
                label.push(format!("think_prefix({})", op["mode"]));
            }
            "message" => {
                let role = op["role"].as_str().expect("role");
                let content = text(&op["content"]);
                vocab.append_message(&mut out, role, &content);
                label.push(format!("message({role:?}, {content:?})"));
            }
            "assistant_prefix" => {
                vocab.append_assistant_prefix(&mut out, mode(&op["mode"]));
                label.push(format!("assistant_prefix({})", op["mode"]));
            }
            other => panic!("unknown op {other}"),
        }
    }
    (label.join(" "), out)
}

#[test]
fn rust_qwen4_chat_matches_the_c_engine() {
    let Some(path) = model_path() else {
        eprintln!("skipping: no Qwen4 GGUF (set QWEN4_GGUF or install the Q4K file)");
        return;
    };
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/qwen4/chat.json")).expect("fixture json");
    let vocab = Vocab::from_gguf(&Gguf::open(&path).expect("open gguf")).expect("vocab");
    assert_eq!(vocab.family(), Family::Qwen4);

    let mut failures = Vec::new();
    let mut total = 0;
    for case in fixture["cases"].as_array().expect("cases") {
        total += 1;
        match case["kind"].as_str().expect("kind") {
            "chat" | "encode" => {
                let want = tokens(&case["tokens"]);
                let (label, got) = if case["kind"] == "chat" {
                    run_chat(&vocab, case)
                } else {
                    let system = text(&case["system"]);
                    let prompt = text(&case["prompt"]);
                    (
                        format!("encode({system:?}, {prompt:?}, {})", case["mode"]),
                        vocab
                            .encode_chat_prompt(&system, &prompt, mode(&case["mode"]))
                            .expect("encode"),
                    )
                };
                if got != want {
                    failures.push(format!(
                        "{label}\n  want {want:?}\n       {}\n  got  {got:?}\n       {}",
                        decode(&vocab, &want),
                        decode(&vocab, &got)
                    ));
                }
            }
            "token_bytes" => {
                let id = i32::try_from(case["id"].as_i64().expect("id")).expect("i32");
                let want = bytes(&case["bytes"]);
                let got = vocab.token_bytes(id);
                if got != want {
                    failures.push(format!(
                        "token_bytes({id})\n  want {want:?}\n  got  {got:?}"
                    ));
                }
            }
            other => panic!("unknown case kind {other}"),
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
