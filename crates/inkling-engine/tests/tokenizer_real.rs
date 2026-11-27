//! The tokenizer and chat markers against a real file and llama.cpp's
//! tokens. Ignored by default: set `INKLING_MAINLINE_GGUF` and
//! `INKLING_UNSLOTH_GGUF` and run with `-- --ignored`.
//!
//! Two references: the oracle prompt as llama.cpp 46f4da2 tokenized it
//! (`generate.json`), and `tokenize.json`, sixteen mixed-script, code and
//! whitespace strings tokenized by the unslothai llama.cpp fork at 8832860
//! (`llama-server` `/tokenize`, no special tokens; 46f4da2 was not on hand,
//! and it maps `inkling2` to the same GPT-4o pre-tokenizer).

#![cfg(feature = "candle")]

use std::path::{Path, PathBuf};

use flint_engine::file::GgufFile;
use inkling_engine::chat::ChatIds;
use inkling_engine::fixture::Generated;
use inkling_engine::tokenizer::InklingTokenizer;

/// The prompt `tools/oracle_generate.cpp` tokenized with llama.cpp 46f4da2.
const PROMPT: &str = "The capital of France is Paris. The capital of Italy is Rome. The capital";

fn tokenizer(var: &str) -> InklingTokenizer {
    let p =
        PathBuf::from(std::env::var(var).unwrap_or_else(|_| panic!("set {var} to run this test")));
    InklingTokenizer::from_header(&GgufFile::open(&p).expect("open").header).expect("tokenizer")
}

fn fixture() -> Generated {
    Generated::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/generate.json"))
        .expect("generate.json")
}

fn u32s(v: &[i32]) -> Vec<u32> {
    v.iter().map(|&t| u32::try_from(t).unwrap()).collect()
}

fn check_strings(t: &InklingTokenizer) {
    let raw = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tokenize.json"),
    )
    .expect("tokenize.json");
    let v: serde_json::Value = serde_json::from_str(&raw).expect("json");
    let cases = v["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 16);
    for c in cases {
        let text = c["text"].as_str().unwrap();
        let want: Vec<u32> = c["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| u32::try_from(t.as_u64().unwrap()).unwrap())
            .collect();
        assert_eq!(t.encode(text), want, "{text:?}");
        assert_eq!(t.decode(&want), text.as_bytes(), "{text:?}");
    }
}

fn check(t: &InklingTokenizer) {
    check_strings(t);
    let g = fixture();
    let prompt = u32s(&g.prompt_tokens);
    assert_eq!(t.encode(PROMPT), prompt, "encode matches llama.cpp");
    assert_eq!(t.decode(&prompt), PROMPT.as_bytes());
    let generated = u32s(&g.generated);
    let text = String::from_utf8(t.decode(&generated)).expect("utf-8");
    println!("llama.cpp's greedy continuation decodes to: {text:?}");
    assert_eq!(
        t.encode(&text),
        generated,
        "encode(decode(generated)) round-trips"
    );
    let ids = ChatIds::resolve(|s| t.control_id(s)).unwrap();
    assert_eq!(ids.end_sampling, t.eos());
    assert_eq!(
        (ids.end_sampling, ids.end_message, ids.end_of_text),
        (200_006, 200_010, 199_999)
    );
}

#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF (ggml-org Inkling-2-Mini-Q8_0.gguf)"]
fn mainline_tokenizer_matches_llama_cpp() {
    check(&tokenizer("INKLING_MAINLINE_GGUF"));
}

#[test]
#[ignore = "needs INKLING_UNSLOTH_GGUF (Inkling-2-Mini-UD-Q8_K_XL.gguf)"]
fn unsloth_tokenizer_matches_llama_cpp() {
    check(&tokenizer("INKLING_UNSLOTH_GGUF"));
}
