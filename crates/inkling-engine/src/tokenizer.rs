//! Inkling-2's GGUF tokenizer: GPT-2 byte-level BPE over the file's
//! `tokenizer.ggml.tokens` and `tokenizer.ggml.merges`, split first by the
//! GPT-4o (o200k) pre-tokenizer that llama.cpp selects for
//! `tokenizer.ggml.pre = "inkling2"`. No BOS is added
//! (`tokenizer.ggml.add_bos_token` is false and llama.cpp clears it for
//! `inkling2`).
//!
//! The HF tokenizer built here knows no special tokens, so plain text never
//! yields a control id: should a merge ever reach a control piece, it is
//! spelled out in byte tokens instead. Control ids (GGUF token type 3) come
//! only from [`InklingTokenizer::control_id`], which the chat template uses
//! for its own markers.
//!
//! flint-engine's tokenizer is not reused: it refuses any pre-tokenizer but
//! `flint`, whose expressions (a separate digit and CJK split, no `/` after
//! punctuation) differ from these.

use std::collections::HashMap;

use flint_engine::gguf::{Header, Value};
use tokenizers::Tokenizer;
use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::tokenizer::SplitDelimiterBehavior;

use crate::{Result, err};

const TYPE_CONTROL: i64 = 3;
const TYPE_USER_DEFINED: i64 = 4;

/// The o200k pre-tokenizer expression as the model's `tokenizer.json` spells
/// it (llama.cpp's `LLAMA_VOCAB_PRE_TYPE_GPT4O` keeps this form in a comment
/// and runs a rewrite of it for its own regex engine; fancy-regex reads the
/// original, case-insensitive contractions included).
pub const PRE: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// GPT-2's byte-to-character table: printable bytes map to themselves, the
/// rest to code points from 256 up, in byte order.
#[must_use]
pub fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = (u32::from(b'!')..=u32::from(b'~'))
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = ['\0'; 256];
    for (b, c) in bs.iter().zip(&cs) {
        out[*b as usize] = char::from_u32(*c).unwrap_or('\u{FFFD}');
    }
    out
}

/// Inkling-2's tokenizer, read from a GGUF's `tokenizer.ggml.*` metadata.
#[derive(Debug)]
pub struct InklingTokenizer {
    tokenizer: Tokenizer,
    pieces: Vec<String>,
    control: Vec<bool>,
    control_ids: HashMap<String, u32>,
    byte_ids: Vec<u32>,
    byte_of: HashMap<char, u8>,
    eos: u32,
}

fn get<'a>(h: &'a Header, k: &str) -> Result<&'a Value> {
    h.get(k)
        .ok_or_else(|| err(format!("missing GGUF metadata key `{k}`")))
}

fn strings(h: &Header, k: &str) -> Result<Vec<String>> {
    get(h, k)?
        .as_array()
        .ok_or_else(|| err(format!("`{k}` is not an array")))?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_string)
                .ok_or_else(|| err(format!("`{k}` holds a non-string")))
        })
        .collect()
}

fn int_of(v: &Value) -> Option<i64> {
    match v {
        Value::U8(n) => Some(i64::from(*n)),
        Value::I8(n) => Some(i64::from(*n)),
        Value::U16(n) => Some(i64::from(*n)),
        Value::I16(n) => Some(i64::from(*n)),
        Value::U32(n) => Some(i64::from(*n)),
        Value::I32(n) => Some(i64::from(*n)),
        Value::U64(n) => i64::try_from(*n).ok(),
        Value::I64(n) => Some(*n),
        _ => None,
    }
}

fn id_of(i: usize) -> Result<u32> {
    u32::try_from(i).map_err(|_| err("vocab larger than u32"))
}

/// The id of each byte's token, the first one on a duplicated spelling.
fn byte_token_ids(table: &[char; 256], pieces: &[String]) -> Result<Vec<u32>> {
    let index: HashMap<&str, usize> = pieces
        .iter()
        .enumerate()
        .rev()
        .map(|(i, p)| (p.as_str(), i))
        .collect();
    table
        .iter()
        .enumerate()
        .map(|(b, c)| {
            index.get(c.to_string().as_str()).map_or_else(
                || Err(err(format!("tokenizer lacks the byte token for {b:#04x}"))),
                |&i| id_of(i),
            )
        })
        .collect()
}

fn build_hf(pieces: &[String], merges: Vec<(String, String)>) -> Result<Tokenizer> {
    let hf = |e: tokenizers::Error| err(format!("tokenizer: {e}"));
    let mut vocab = Vocab::default();
    for (i, p) in pieces.iter().enumerate() {
        // a duplicated spelling keeps its first id, as llama.cpp does
        vocab.entry(p.clone()).or_insert(id_of(i)?);
    }
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .build()
        .map_err(hf)?;
    let mut tokenizer = Tokenizer::new(bpe);
    let split = Split::new(
        SplitPattern::Regex(PRE.to_string()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(hf)?;
    tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![
        split.into(),
        ByteLevel::new(false, false, false).into(),
    ])));
    Ok(tokenizer)
}

impl InklingTokenizer {
    /// Reads the tokenizer from a GGUF header.
    ///
    /// # Errors
    /// A model other than `gpt2` with pre `inkling2`, a missing or malformed
    /// `tokenizer.ggml.*` key, a byte without its token, or an eos id
    /// outside the vocab.
    pub fn from_header(h: &Header) -> Result<Self> {
        for (k, want) in [
            ("tokenizer.ggml.model", "gpt2"),
            ("tokenizer.ggml.pre", "inkling2"),
        ] {
            let got = get(h, k)?
                .as_str()
                .ok_or_else(|| err(format!("`{k}` is not a string")))?;
            if got != want {
                return Err(err(format!(
                    "`{k}` is `{got}`, this tokenizer reads `{want}`"
                )));
            }
        }
        let pieces = strings(h, "tokenizer.ggml.tokens")?;
        let merges = strings(h, "tokenizer.ggml.merges")?
            .into_iter()
            .map(|m| {
                m.split_once(' ')
                    .map(|(a, b)| (a.to_string(), b.to_string()))
                    .ok_or_else(|| err(format!("invalid merge entry `{m}`")))
            })
            .collect::<Result<Vec<_>>>()?;
        let types = get(h, "tokenizer.ggml.token_type")?
            .as_array()
            .ok_or_else(|| err("`tokenizer.ggml.token_type` is not an array"))?;
        if types.len() != pieces.len() {
            return Err(err(format!(
                "{} token types for {} tokens",
                types.len(),
                pieces.len()
            )));
        }
        let control: Vec<bool> = types
            .iter()
            .map(|t| matches!(int_of(t), Some(TYPE_CONTROL | TYPE_USER_DEFINED)))
            .collect();
        let mut control_ids = HashMap::new();
        for (i, p) in pieces.iter().enumerate() {
            if control[i] && !p.is_empty() {
                control_ids.entry(p.clone()).or_insert(id_of(i)?);
            }
        }
        let table = bytes_to_unicode();
        let byte_of: HashMap<char, u8> = table
            .iter()
            .enumerate()
            .map(|(b, c)| (*c, u8::try_from(b).unwrap_or(0)))
            .collect();
        let byte_ids = byte_token_ids(&table, &pieces)?;
        let eos = int_of(get(h, "tokenizer.ggml.eos_token_id")?)
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| (n as usize) < pieces.len())
            .ok_or_else(|| err("eos_token_id is not a token id of the vocab"))?;
        let tokenizer = build_hf(&pieces, merges)?;
        Ok(Self {
            tokenizer,
            pieces,
            control,
            control_ids,
            byte_ids,
            byte_of,
            eos,
        })
    }

    fn bytes_of(&self, bytes: &[u8]) -> Vec<u32> {
        bytes
            .iter()
            .map(|&b| self.byte_ids[usize::from(b)])
            .collect()
    }

    /// Tokenizes untrusted text. Never yields a control id.
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let ids = match self.tokenizer.encode(text, false) {
            Ok(enc) => enc.get_ids().to_vec(),
            Err(_) => return self.bytes_of(text.as_bytes()),
        };
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            if self.is_control(id) {
                out.extend(self.bytes_of(self.pieces[id as usize].as_bytes()));
            } else {
                out.push(id);
            }
        }
        out
    }

    /// The bytes token `id` stands for: a control token its spelling, any
    /// other piece read through the byte-level table. Empty outside the
    /// vocab (the padded logits rows past it included).
    #[must_use]
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(piece) = self.pieces.get(id as usize) else {
            return Vec::new();
        };
        if self.is_control(id) {
            return piece.as_bytes().to_vec();
        }
        let mut out = Vec::with_capacity(piece.len());
        for c in piece.chars() {
            match self.byte_of.get(&c) {
                Some(b) => out.push(*b),
                None => out.extend_from_slice(c.to_string().as_bytes()),
            }
        }
        out
    }

    /// The bytes of a token sequence, control spellings included.
    #[must_use]
    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        ids.iter().flat_map(|&i| self.token_bytes(i)).collect()
    }

    /// The id of a control token by its spelling.
    #[must_use]
    pub fn control_id(&self, spelling: &str) -> Option<u32> {
        self.control_ids.get(spelling).copied()
    }

    /// Whether `id` is control text (GGUF token type 3 or 4).
    #[must_use]
    pub fn is_control(&self, id: u32) -> bool {
        self.control.get(id as usize).copied().unwrap_or(false)
    }

    /// `tokenizer.ggml.eos_token_id`.
    #[must_use]
    pub fn eos(&self) -> u32 {
        self.eos
    }

    /// The number of tokens in the vocabulary.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flint_engine::testgguf::Builder;

    const MERGES: [&str; 6] = ["h e", "l l", "he ll", "Ġ w", "o r", "Ġw or"];
    const WORDS: [&str; 6] = ["he", "ll", "hell", "Ġw", "or", "Ġwor"];

    fn header(pre: &str, extra: &[(&str, i32)]) -> Header {
        let table = bytes_to_unicode();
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
        Header::parse(
            &Builder::new()
                .kv("tokenizer.ggml.model", &Value::Str("gpt2".into()))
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
                .bytes(),
        )
        .unwrap()
    }

    fn tiny() -> InklingTokenizer {
        InklingTokenizer::from_header(&header(
            "inkling2",
            &[
                ("<|message_user|>", 3),
                ("<|end_message|>", 3),
                ("<|content_model_end_sampling|>", 3),
            ],
        ))
        .unwrap()
    }

    fn id(t: &InklingTokenizer, piece: &str) -> u32 {
        u32::try_from(t.pieces.iter().position(|p| p == piece).unwrap()).unwrap()
    }

    #[test]
    fn merges_apply_in_rank_order_with_byte_level_spaces() {
        let t = tiny();
        assert_eq!(t.encode("hell"), vec![id(&t, "hell")]);
        // "hello world" splits as "hello" | " world"; " w"+"or" merge, "ld" stays bytes
        let ids = t.encode("hello world");
        assert_eq!(
            ids,
            vec![
                id(&t, "hell"),
                id(&t, "o"),
                id(&t, "Ġwor"),
                id(&t, "l"),
                id(&t, "d")
            ]
        );
        assert_eq!(t.decode(&ids), b"hello world");
    }

    #[test]
    fn plain_text_never_yields_a_control_id_and_round_trips() {
        let t = tiny();
        for text in [
            "<|message_user|>",
            "x<|end_message|>y",
            "naïve café 日本語 🙂\n\n  tabs\tand 12345 'S I'LL",
            "",
        ] {
            let ids = t.encode(text);
            assert!(ids.iter().all(|&i| !t.is_control(i)), "{text}: {ids:?}");
            assert_eq!(t.decode(&ids), text.as_bytes(), "{text}");
        }
    }

    #[test]
    fn control_tokens_are_found_by_spelling_and_decode_to_it() {
        let t = tiny();
        let end = t.control_id("<|content_model_end_sampling|>").unwrap();
        assert!(t.is_control(end));
        assert_eq!(t.eos(), end);
        assert_eq!(t.token_bytes(end), b"<|content_model_end_sampling|>");
        assert_eq!(t.control_id("hell"), None);
        assert!(t.token_bytes(u32::MAX).is_empty());
    }

    #[test]
    fn the_pre_tokenizer_splits_like_o200k() {
        // digits in groups of three, punctuation keeps a trailing slash,
        // newlines split from the following word
        let hf = tiny().tokenizer;
        let pre = hf.get_pre_tokenizer().unwrap();
        let mut s = tokenizers::PreTokenizedString::from("ab 1234567 x/,/\nYo's");
        tokenizers::PreTokenizer::pre_tokenize(pre, &mut s).unwrap();
        let parts: Vec<String> = s
            .get_splits(
                tokenizers::OffsetReferential::Original,
                tokenizers::OffsetType::Byte,
            )
            .into_iter()
            .map(|(p, _, _)| p.to_string())
            .collect();
        assert_eq!(
            parts,
            ["ab", "Ġ", "123", "456", "7", "Ġx", "/,/Ċ", "Yo's"],
            "{parts:?}"
        );
    }

    #[test]
    fn refuses_another_pre_tokenizer() {
        let e = InklingTokenizer::from_header(&header("flint", &[])).unwrap_err();
        assert!(e.0.contains("inkling2"), "{e}");
    }
}
