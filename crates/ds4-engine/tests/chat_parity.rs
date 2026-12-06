// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Replays the C engine's recorded chat-building output (`ds4_chat_begin`,
//! `ds4_chat_append_message`, `ds4_chat_append_assistant_prefix`,
//! `ds4_chat_append_think_prefix`) and `ds4_token_text` against the Rust
//! `Vocab`. Needs the GGUF the fixture was recorded from: `DS4_RUST_GGUF`,
//! else `~/.plank/ds41.gguf`. Without it the test passes with a message,
//! like `tokenizer_parity.rs`.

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

fn ints(v: &Value) -> Vec<i32> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|t| i32::try_from(t.as_i64().expect("int")).expect("i32"))
        .collect()
}

fn mode(op: &Value) -> Think {
    Think::from_mode(i32::try_from(op["mode"].as_i64().expect("mode")).expect("i32 mode"))
}

/// Decodes tokens to lossy text through `token_bytes`, one `|`-joined piece per token.
fn decode(vocab: &Vocab, tokens: &[i32]) -> String {
    tokens
        .iter()
        .map(|&t| format!("{:?}", String::from_utf8_lossy(&vocab.token_bytes(t))))
        .collect::<Vec<_>>()
        .join("|")
}

fn apply(vocab: &Vocab, ops: &[Value]) -> Vec<i32> {
    let mut out = Vec::new();
    for op in ops {
        match op["op"].as_str().expect("op") {
            "begin" => vocab.chat_begin(&mut out),
            "think_prefix" => vocab.append_think_prefix(&mut out, mode(op)),
            "message" => vocab.append_message(
                &mut out,
                op["role"].as_str().expect("role"),
                op["content"].as_str().expect("content"),
            ),
            "assistant_prefix" => vocab.append_assistant_prefix(&mut out, mode(op)),
            other => panic!("unknown op {other}"),
        }
    }
    out
}

#[test]
fn rust_chat_builders_match_the_c_engine() {
    let Some(path) = model_path() else {
        eprintln!("skipping: no GGUF (set DS4_RUST_GGUF or install ~/.plank/ds41.gguf)");
        return;
    };
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/chat_oracle.json")).expect("fixture json");
    let vocab = Vocab::from_gguf(&Gguf::open(&path).expect("open gguf")).expect("vocab");

    let mut failures = Vec::new();
    let (mut total, mut chat, mut bytes) = (0, 0, 0);
    for case in fixture["cases"].as_array().expect("cases") {
        total += 1;
        match case["kind"].as_str().expect("kind") {
            "chat" => {
                chat += 1;
                let ops = case["ops"].as_array().expect("ops");
                let want = ints(&case["tokens"]);
                let got = apply(&vocab, ops);
                if got != want {
                    failures.push(format!(
                        "chat {}\n  want {want:?}\n       {}\n  got  {got:?}\n       {}",
                        case["ops"],
                        decode(&vocab, &want),
                        decode(&vocab, &got),
                    ));
                }
            }
            "token_bytes" => {
                bytes += 1;
                let id = i32::try_from(case["id"].as_i64().expect("id")).expect("i32 id");
                let want: Vec<u8> = ints(&case["bytes"])
                    .into_iter()
                    .map(|b| u8::try_from(b).expect("byte"))
                    .collect();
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
        "{}/{total} cases match the C engine ({chat} chat, {bytes} token_bytes)",
        total - failures.len()
    );
    assert!(
        failures.is_empty(),
        "{} case(s) differ from the C engine:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
