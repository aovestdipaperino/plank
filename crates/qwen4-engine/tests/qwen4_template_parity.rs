// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Checks `ChatFormat::Template` against prompts rendered from the Qwen4
//! GGUF's own `tokenizer.chat_template` with jinja2
//! (`fixtures/qwen4/template.json`, generation tags stripped,
//! `add_generation_prompt` true): for each case the builders' tokens must
//! equal the rendered string tokenized as rendered chat. The fixture carries
//! the template text it was rendered from, and a GGUF with another template
//! fails the test. Needs the GGUF: `QWEN4_GGUF`, else
//! `~/.plank/models/qwen4/Qwen4-35B-A3B-qwen4exp-Q4K.gguf`. Without it the
//! test passes with a message.

use std::path::PathBuf;

use qwen4_engine::gguf::Gguf;
use qwen4_engine::tokenizer::{ChatFormat, Think, Vocab};
use serde_json::Value;

fn model_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("QWEN4_GGUF") {
        return Some(p.into());
    }
    let home = std::env::var_os("HOME")?;
    let p = PathBuf::from(home).join(".plank/models/qwen4/Qwen4-35B-A3B-qwen4exp-Q4K.gguf");
    p.exists().then_some(p)
}

/// The think mode plank would pass for the template's `reasoning_effort`.
fn think(effort: &str) -> Think {
    match effort {
        "xhigh" => Think::Max,
        "high" => Think::High,
        "low" => Think::Low,
        "off" => Think::None,
        other => panic!("unknown effort {other}"),
    }
}

fn decode(vocab: &Vocab, toks: &[i32]) -> String {
    let raw: Vec<u8> = toks.iter().flat_map(|&t| vocab.token_bytes(t)).collect();
    format!("{:?}", String::from_utf8_lossy(&raw))
}

#[test]
fn template_framing_matches_the_rendered_template() {
    let Some(path) = model_path() else {
        eprintln!("skipping: no Qwen4 GGUF (set QWEN4_GGUF or install the Q4K file)");
        return;
    };
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/qwen4/template.json")).expect("fixture json");
    let g = Gguf::open(&path).expect("open gguf");
    assert_eq!(
        g.str("tokenizer.chat_template"),
        fixture["template"].as_str(),
        "the GGUF's chat template is not the one the fixture was rendered from \
         (sha256 {})",
        fixture["template_sha256"]
    );
    let vocab = Vocab::from_gguf(&g)
        .expect("vocab")
        .with_chat_format(ChatFormat::Template);

    let mut failures = Vec::new();
    let cases = fixture["cases"].as_array().expect("cases");
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let think = think(case["effort"].as_str().expect("effort"));
        let mut got = Vec::new();
        vocab.chat_begin(&mut got);
        vocab.append_think_prefix(&mut got, think);
        for m in case["messages"].as_array().expect("messages") {
            let role = m["role"].as_str().expect("role");
            let content = m["content"].as_str().expect("content");
            vocab.append_message(&mut got, role, content);
        }
        vocab.append_assistant_prefix(&mut got, think);
        let want = vocab.tokenize_rendered_chat(case["rendered"].as_str().expect("rendered"));
        if got != want {
            failures.push(format!(
                "{name}\n  want {want:?}\n       {}\n  got  {got:?}\n       {}",
                decode(&vocab, &want),
                decode(&vocab, &got)
            ));
        }
    }
    eprintln!(
        "{}/{} cases match the rendered template",
        cases.len() - failures.len(),
        cases.len()
    );
    assert!(
        failures.is_empty(),
        "{} case(s) differ from the rendered template:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
