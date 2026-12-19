// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

mod nemochonk_common;

use qwen4_engine::gguf::Gguf;
use qwen4_engine::tokenizer::{Family, Vocab};

fn open() -> Option<Vocab> {
    let path = nemochonk_common::gguf()?;
    Some(Vocab::from_gguf(&Gguf::open(&path).expect("header")).expect("vocab"))
}

#[test]
fn plain_text_matches_llama_tokenize() {
    let Some(vocab) = open() else { return };
    assert_eq!(vocab.family(), Family::NemoChonk);
    assert_eq!(vocab.bos, 1);
    assert_eq!(vocab.eos(), 2);
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("fixtures/nemochonk/tokenizer.json")).expect("fixture");
    assert!(!cases.is_empty());
    for c in cases {
        let text = c["text"].as_str().expect("text");
        let want: Vec<i32> = c["ids"]
            .as_array()
            .expect("ids")
            .iter()
            .map(|v| i32::try_from(v.as_i64().expect("id")).expect("i32"))
            .collect();
        assert_eq!(vocab.tokenize_text(text), want, "text {text:?}");
    }
}

#[test]
fn control_tokens_are_single_ids_in_rendered_chat() {
    let Some(vocab) = open() else { return };
    let ids = vocab.tokenize_rendered_chat("[INST]hi[/INST]");
    assert_eq!(ids.first().copied(), vocab.nemochonk_special("[INST]"));
    assert_eq!(ids.last().copied(), vocab.nemochonk_special("[/INST]"));
    for (text, id) in [
        ("<s>", 1),
        ("</s>", 2),
        ("[INST]", 3),
        ("[/INST]", 4),
        ("[AVAILABLE_TOOLS]", 5),
        ("[/AVAILABLE_TOOLS]", 6),
        ("[TOOL_RESULTS]", 7),
        ("[/TOOL_RESULTS]", 8),
        ("[TOOL_CALLS]", 9),
        ("[SYSTEM_PROMPT]", 17),
        ("[/SYSTEM_PROMPT]", 18),
        ("[ARGS]", 32),
        ("[THINK]", 34),
        ("[/THINK]", 35),
        ("[MODEL_SETTINGS]", 36),
        ("[/MODEL_SETTINGS]", 37),
    ] {
        assert_eq!(vocab.nemochonk_special(text), Some(id), "{text}");
        assert_eq!(vocab.tokenize_rendered_chat(text), vec![id], "{text}");
    }
    assert_eq!(vocab.nemochonk_special("hello"), None);
}
