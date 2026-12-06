// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Records the C engine's tokenizer output for a fixed set of inputs, as the
//! oracle fixture `ds4-engine`'s parity test replays.
//!
//! Usage: `cargo run -p local-inference-engine --example record_tokenizer_oracle -- <model.gguf> <out.json>`
//! Quit any running plank first: the C engine takes `/tmp/ds4.lock`.

use local_inference_engine::{Model, Options, Think};
use serde_json::{Value, json};

/// Plain-text inputs: ASCII, digits, CJK, accents, whitespace runs, code,
/// punctuation, tabs and CRLF, plus CJK mid-word, an accent after punctuation,
/// a control char, an ideographic space, a special-token spelling and a
/// 200-letter word.
const TEXTS: &[&str] = &[
    "",
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "12345 6789012 3.14159",
    "perché sì, è già così",
    "日本語のテキストと中文混合 text",
    "    int main(void) {\n        return 0;\n    }\n",
    "a  b   c\t\td\r\ne\n\n\nf",
    "foo.bar(baz, qux) // comment\n/* block */",
    "https://example.com/path?x=1&y=2#frag",
    "emoji 😀 and symbols ©®™ and \u{a0}nbsp",
    "-abc --flag=value (x) [y] {z} <w>",
    "   leading and trailing   ",
    "x = y\n\n\n\n  z",
    "ab日本語cd",
    " 日本語",
    "(é",
    "\u{1}abc",
    "x\u{3000}y",
    "<｜System｜>",
    "abcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghij",
];

/// Rendered-chat inputs with special-token spellings.
const RENDERED: &[&str] = &[
    "<｜begin▁of▁sentence｜><｜User｜>Hi<｜Assistant｜></think>",
    "<｜begin▁of▁sentence｜><｜System｜>Be brief.<｜User｜>Hi<｜Assistant｜><think>",
    "[gMASK]text<|user|>x<|assistant|>y",
    "a<think>b</think>c｜DSML｜d<｜end▁of▁sentence｜>",
    "no specials at all",
    "<｜User｜><｜User｜><｜Assistant｜>",
];

/// (system, prompt) pairs for `encode_chat`.
const CHATS: &[(&str, &str)] = &[
    ("", "Hello"),
    ("You are a helpful assistant.", "Explain BPE in one line."),
    ("", "日本語で答えて"),
    ("Line one.\nLine two.", "  indented prompt\n"),
];

fn think_name(t: Think) -> &'static str {
    match t {
        Think::Off => "off",
        Think::High => "high",
        Think::Max => "max",
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (Some(model_path), Some(out_path)) = (args.next(), args.next()) else {
        eprintln!("usage: record_tokenizer_oracle <model.gguf> <out.json>");
        std::process::exit(2);
    };
    let model = Model::open(&Options::new(&model_path).ctx_size(512).ssd_streaming(true))
        .expect("open model");

    let mut cases: Vec<Value> = Vec::new();
    for t in TEXTS {
        let tokens = model.tokenize_rendered(t).expect("tokenize");
        cases.push(json!({"kind": "text", "text": t, "tokens": tokens}));
    }
    for t in RENDERED {
        let tokens = model.tokenize_rendered(t).expect("tokenize rendered");
        cases.push(json!({"kind": "rendered", "text": t, "tokens": tokens}));
    }
    for (system, prompt) in CHATS {
        for think in [Think::Off, Think::High, Think::Max] {
            let tokens = model
                .encode_chat(system, prompt, think)
                .expect("encode chat");
            cases.push(json!({
                "kind": "chat", "system": system, "prompt": prompt,
                "think": think_name(think), "tokens": tokens,
            }));
        }
    }

    let name = std::path::Path::new(&model_path)
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let doc = json!({"model": name, "cases": cases});
    std::fs::write(&out_path, serde_json::to_string_pretty(&doc).expect("json")).expect("write");
    eprintln!("wrote {} cases to {out_path}", cases.len());
}
