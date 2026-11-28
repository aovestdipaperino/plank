//! A tiny tokenizer header and a tiny chat model for tests in other crates
//! (the `testgguf` feature): the config keys and the tokenizer of the
//! synthetic model of `testmodel`, so `InklingConfig::from_header`,
//! `InklingTokenizer::from_header` and `InklingModel::open` can run on
//! files built in memory.

use flint_engine::gguf::Value;
use flint_engine::testgguf::Builder;

use crate::config::InklingConfig;
use crate::reflayer0::synth::Synth;
use crate::testmodel::{config_keys, synth_model, tiny_model_cfg};

/// The control spellings, in id order after the 262 ordinary tokens. The
/// last one is the eos id, as in the real files.
pub const TINY_MARKERS: [&str; 12] = [
    "<|message_user|>",
    "<|message_model|>",
    "<|message_system|>",
    "<|message_tool|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|content_xml|>",
    "<|content_invoke_tool_json|>",
    "<|end_message|>",
    "<|endoftext|>",
    "<|unused|>",
    "<|content_model_end_sampling|>",
];

const MERGES: [&str; 6] = ["h e", "l l", "he ll", "Ġ w", "o r", "Ġw or"];
const WORDS: [&str; 6] = ["he", "ll", "hell", "Ġw", "or", "Ġwor"];

/// The tokenizer metadata: 256 byte tokens, the six words, then `extra`
/// (spelling and token type), with the pre-tokenizer named `pre` and the
/// last id as eos and eot.
pub(crate) fn tokenizer_keys_with(b: Builder, pre: &str, extra: &[(&str, i32)]) -> Builder {
    let table = crate::tokenizer::bytes_to_unicode();
    let mut tokens: Vec<String> = table.iter().map(char::to_string).collect();
    let mut types = vec![1i32; 256];
    for w in WORDS {
        tokens.push(w.to_string());
        types.push(1);
    }
    for (t, ty) in extra {
        tokens.push((*t).to_string());
        types.push(*ty);
    }
    let eos = u32::try_from(tokens.len() - 1).unwrap();
    b.kv("tokenizer.ggml.model", &Value::Str("gpt2".into()))
        .kv("tokenizer.ggml.pre", &Value::Str(pre.into()))
        .kv(
            "tokenizer.ggml.tokens",
            &Value::Array(tokens.into_iter().map(Value::Str).collect()),
        )
        .kv(
            "tokenizer.ggml.token_type",
            &Value::Array(types.into_iter().map(Value::I32).collect()),
        )
        .kv(
            "tokenizer.ggml.merges",
            &Value::Array(MERGES.iter().map(|m| Value::Str((*m).into())).collect()),
        )
        .kv("tokenizer.ggml.eos_token_id", &Value::U32(eos))
        .kv("tokenizer.ggml.eot_token_id", &Value::U32(eos))
}

/// The tokenizer of the tiny model: `inkling2` pre-tokenizer, every
/// [`TINY_MARKERS`] spelling as a control token.
pub(crate) fn tokenizer_keys(b: Builder) -> Builder {
    let markers: Vec<(&str, i32)> = TINY_MARKERS.iter().map(|m| (*m, 3)).collect();
    tokenizer_keys_with(b, "inkling2", &markers)
}

/// The tiny model's config with the tokenizer's vocabulary (274).
fn chat_cfg() -> InklingConfig {
    let vocab = 256 + WORDS.len() + TINY_MARKERS.len();
    InklingConfig {
        vocab,
        vocab_padded: vocab,
        ..tiny_model_cfg()
    }
}

/// A GGUF with the tiny model's config keys, the tokenizer and no tensors:
/// enough for `InklingConfig::from_header` and `InklingTokenizer::from_header`.
#[must_use]
pub fn tiny_chat_header() -> Vec<u8> {
    tokenizer_keys(config_keys(Builder::new(), &chat_cfg())).bytes()
}

/// The tiny F32 mainline model with the tokenizer's vocabulary: opens with
/// `InklingModel::open`.
#[must_use]
pub fn tiny_chat_model() -> Vec<u8> {
    let cfg = chat_cfg();
    let s: Synth = synth_model(&cfg);
    let mut b = tokenizer_keys(config_keys(Builder::new(), &cfg));
    let mut names: Vec<&String> = s.t.keys().collect();
    names.sort();
    for n in names {
        let (dims, values) = &s.t[n];
        let dims: Vec<u64> = dims.iter().map(|d| *d as u64).collect();
        let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        b = b.tensor(n, &dims, flint_engine::gguf::GGML_F32, &bytes);
    }
    b.bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::ChatIds;
    use crate::tokenizer::InklingTokenizer;
    use flint_engine::gguf::Header;

    #[test]
    fn the_tiny_header_has_a_config_a_tokenizer_and_every_marker() {
        let h = Header::parse(&tiny_chat_header()).unwrap();
        let c = InklingConfig::from_header(&h).unwrap();
        let t = InklingTokenizer::from_header(&h).unwrap();
        assert_eq!(c.vocab, t.vocab_size());
        ChatIds::resolve(|s| t.control_id(s)).unwrap();
        for m in TINY_MARKERS {
            let id = t.control_id(m).unwrap_or_else(|| panic!("{m}"));
            assert!(t.is_control(id));
        }
        // plain text never becomes a marker and round-trips
        let ids = t.encode("hello <|end_message|> world");
        assert!(ids.iter().all(|i| !t.is_control(*i)));
        assert_eq!(t.decode(&ids), b"hello <|end_message|> world");
    }

    #[test]
    fn the_tiny_model_opens() {
        let dir = std::env::temp_dir().join(format!("inkling-testgguf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("m.gguf");
        std::fs::write(&p, tiny_chat_model()).unwrap();
        #[cfg(target_os = "macos")]
        {
            let m = crate::api::InklingModel::open(&p).unwrap();
            assert_eq!(m.config().vocab, 274);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
