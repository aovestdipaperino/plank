// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The `DeepSeek` tokenizer: byte-level BPE behind the `JoyAI` pre-tokenizer,
//! plus the special-token handling of `tokenize_rendered_chat_vocab` in
//! `refs/ds4/ds4.c`.

pub mod bpe;
pub mod pretok;

use crate::error::{Error, Result};
use crate::gguf::Gguf;
use bpe::Bpe;

/// Which `DeepSeek` checkpoint the vocabulary belongs to. V4.1 adds the
/// `<｜System｜>` role token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    DeepSeek4,
    DeepSeek41,
}

/// Token strings, merge ranks and the ids of the chat markers.
#[derive(Debug)]
pub struct Vocab {
    tokens: Vec<Vec<u8>>,
    bpe: Bpe,
    family: Family,
    pub bos: i32,
    pub eos: i32,
    /// `-1` for `DeepSeek4`, which has no system role token.
    pub system: i32,
    pub user: i32,
    pub assistant: i32,
    pub think_start: i32,
    pub think_end: i32,
    pub dsml: i32,
}

impl Vocab {
    /// Reads the vocabulary from a GGUF header.
    ///
    /// # Errors
    /// [`Error::Format`] if the token or merge table is missing,
    /// [`Error::Unsupported`] for Qwen4 and GLM checkpoints (a later
    /// milestone), [`Error::MissingToken`] if a chat marker is absent.
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let family = match g.str("general.architecture") {
            Some("deepseek41") => Family::DeepSeek41,
            Some(a @ ("qwen4exp" | "glm-dsa" | "glm5-next")) => {
                return Err(Error::Unsupported(format!(
                    "tokenizer for architecture {a}"
                )));
            }
            _ => Family::DeepSeek4,
        };
        let tokens = g
            .strings("tokenizer.ggml.tokens")
            .ok_or_else(|| Error::Format("tokenizer token table is missing".into()))?;
        let merges = g
            .strings("tokenizer.ggml.merges")
            .ok_or_else(|| Error::Format("tokenizer merge table is missing".into()))?;
        Self::from_parts(tokens.to_vec(), merges, family)
    }

    /// Builds a vocabulary from its tables.
    ///
    /// # Errors
    /// [`Error::MissingToken`] if a chat marker is absent.
    pub fn from_parts(tokens: Vec<Vec<u8>>, merges: &[Vec<u8>], family: Family) -> Result<Self> {
        let bpe = Bpe::new(&tokens, merges);
        let need = |text: &str| {
            bpe.lookup(text.as_bytes())
                .ok_or_else(|| Error::MissingToken(text.into()))
        };
        let bos = need("<｜begin▁of▁sentence｜>")?;
        let eos = need("<｜end▁of▁sentence｜>")?;
        let system = if family == Family::DeepSeek41 {
            need("<｜System｜>")?
        } else {
            -1
        };
        let user = need("<｜User｜>")?;
        let assistant = need("<｜Assistant｜>")?;
        let think_start = need("<think>")?;
        let think_end = need("</think>")?;
        let dsml = need("｜DSML｜")?;
        Ok(Self {
            tokens,
            bpe,
            family,
            bos,
            eos,
            system,
            user,
            assistant,
            think_start,
            think_end,
            dsml,
        })
    }

    /// The end-of-sequence token id.
    #[must_use]
    pub fn eos(&self) -> i32 {
        self.eos
    }

    /// The checkpoint family.
    #[must_use]
    pub fn family(&self) -> Family {
        self.family
    }

    /// Number of vocabulary entries.
    #[must_use]
    pub fn n_vocab(&self) -> usize {
        self.tokens.len()
    }

    /// The text of a token id.
    #[must_use]
    pub fn token_text(&self, id: i32) -> Option<&[u8]> {
        usize::try_from(id)
            .ok()
            .and_then(|i| self.tokens.get(i))
            .map(Vec::as_slice)
    }

    #[cfg(test)]
    pub(crate) fn bpe_lookup(&self, text: &str) -> i32 {
        self.bpe.lookup(text.as_bytes()).expect("test token exists")
    }

    /// Tokenizes plain text (no special-token recognition). Stops at the
    /// first NUL, as the C string it was ported from does.
    #[must_use]
    pub fn tokenize_text(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        self.tokenize_bytes(cstr(text.as_bytes()), &mut out);
        out
    }

    fn tokenize_bytes(&self, text: &[u8], out: &mut Vec<i32>) {
        for (a, b) in pretok::split(text) {
            self.bpe.emit_piece(&text[a..b], out);
        }
    }

    /// The marker spellings `special_token_at` recognises, in the C's order.
    /// An id of `-1` (absent for this family) is skipped by the caller.
    fn specials(&self) -> [(&'static str, i32); 10] {
        let system41 = if self.family == Family::DeepSeek41 {
            self.system
        } else {
            -1
        };
        [
            ("<｜begin▁of▁sentence｜>", self.bos),
            ("<｜end▁of▁sentence｜>", self.eos),
            ("[gMASK]", self.bos),
            ("<|system|>", self.system),
            ("<｜System｜>", system41),
            ("<｜User｜>", self.user),
            ("<｜Assistant｜>", self.assistant),
            ("<|user|>", self.user),
            ("<|assistant|>", self.assistant),
            ("<think>", self.think_start),
        ]
    }

    fn special_at(&self, p: &[u8]) -> Option<(i32, usize)> {
        // `</think>` and `｜DSML｜` follow `<think>` in the C table; they are
        // checked after the first ten so the order is unchanged.
        let tail = [("</think>", self.think_end), ("｜DSML｜", self.dsml)];
        self.specials()
            .into_iter()
            .chain(tail)
            .filter(|&(_, id)| id >= 0)
            .find(|(text, _)| p.starts_with(text.as_bytes()))
            .map(|(text, id)| (id, text.len()))
    }

    /// Tokenizes rendered chat text, turning marker spellings into their
    /// special tokens and running BPE over the text between them.
    #[must_use]
    pub fn tokenize_rendered_chat(&self, text: &str) -> Vec<i32> {
        let bytes = cstr(text.as_bytes());
        let mut out = Vec::new();
        let mut span = 0;
        let mut p = 0;
        while p < bytes.len() {
            if let Some((id, len)) = self.special_at(&bytes[p..]) {
                self.tokenize_bytes(&bytes[span..p], &mut out);
                out.push(id);
                p += len;
                span = p;
            } else {
                p += 1;
            }
        }
        self.tokenize_bytes(&bytes[span..p], &mut out);
        out
    }
}

/// The bytes before the first NUL.
fn cstr(b: &[u8]) -> &[u8] {
    b.split(|&c| c == 0).next().unwrap_or(&[])
}

/// The prompt `DeepSeek4` renders ahead of the conversation for max thinking.
/// Byte-identical to `DS4_REASONING_EFFORT_MAX_PREFIX`; deliberately built
/// with `concat!` and no `\` continuations.
pub const MAX_EFFORT_PREFIX: &str = concat!(
    "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n",
    "You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\n",
    "Explicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n",
);

/// How much the model reasons: the C's `ds4_think_mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Think {
    None,
    High,
    Max,
    /// Qwen-oriented; other models render it as ordinary thinking.
    Low,
    /// Qwen-oriented; other models render it as ordinary thinking.
    Medium,
    /// An explicit effort level, `0..=100` (0 means off); larger values count as
    /// off, as in the C.
    Level(u8),
}

impl Think {
    /// `ds4_think_mode_enabled`.
    #[must_use]
    pub fn enabled(self) -> bool {
        match self {
            Self::None => false,
            Self::High | Self::Max | Self::Low | Self::Medium => true,
            Self::Level(n) => (1..=100).contains(&n),
        }
    }

    /// `ds4_think_mode_level`: the numeric level, `None` for a named mode.
    fn level(self) -> Option<u8> {
        match self {
            Self::Level(n) if n <= 100 => Some(n),
            _ => None,
        }
    }
}

/// `ds4_deepseek41_reasoning_effort_text`, `None` for `DeepSeek4` (which has
/// the separate [`MAX_EFFORT_PREFIX`]) and for modes without a level.
#[must_use]
pub fn reasoning_effort_text(family: Family, think: Think) -> Option<String> {
    if family != Family::DeepSeek41 {
        return None;
    }
    let level = match think {
        Think::High => 75,
        Think::Max => 100,
        other => i32::from(other.level()?),
    };
    (level > 0).then(|| {
        format!("Reasoning Effort: {level} (range 1-100, the higher the value, the more thorough the reasoning)\n\n")
    })
}

impl Vocab {
    /// `ds4_chat_begin`: the BOS token.
    pub fn chat_begin(&self, out: &mut Vec<i32>) {
        if self.bos >= 0 {
            out.push(self.bos);
        }
    }

    /// `chat_push_think_prefix` for the `DeepSeek` families.
    fn push_think_prefix(&self, think: Think, out: &mut Vec<i32>) {
        match self.family {
            Family::DeepSeek41 => {
                if let Some(text) = reasoning_effort_text(self.family, think) {
                    out.push(self.system);
                    self.tokenize_bytes(text.as_bytes(), out);
                }
            }
            Family::DeepSeek4 => {
                if think == Think::Max {
                    self.tokenize_bytes(MAX_EFFORT_PREFIX.as_bytes(), out);
                }
            }
        }
    }

    /// `encode_chat_prompt`: BOS, the reasoning prefix, optional system text,
    /// the user prompt, the assistant marker and the think marker.
    ///
    /// # Errors
    /// [`Error::MissingToken`] never occurs for a `Vocab` built by
    /// [`Vocab::from_parts`]; the signature mirrors the C, which can abort
    /// when a marker is missing.
    pub fn encode_chat_prompt(&self, system: &str, prompt: &str, think: Think) -> Result<Vec<i32>> {
        let mut out = Vec::new();
        self.chat_begin(&mut out);
        self.push_think_prefix(think, &mut out);
        if !cstr(system.as_bytes()).is_empty() {
            if self.family == Family::DeepSeek41 && !think.enabled() {
                out.push(self.system);
            }
            self.tokenize_bytes(cstr(system.as_bytes()), &mut out);
        }
        out.push(self.user);
        self.tokenize_bytes(cstr(prompt.as_bytes()), &mut out);
        out.push(self.assistant);
        out.push(if think.enabled() {
            self.think_start
        } else {
            self.think_end
        });
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::testgguf::Builder;

    /// A vocabulary with every `DeepSeek` marker, the letters and the space
    /// character, and no merges, so each piece is one token per character.
    fn tiny(family: Family) -> Vocab {
        let mut toks: Vec<String> = vec![
            "<｜begin▁of▁sentence｜>".into(),
            "<｜end▁of▁sentence｜>".into(),
            "<｜User｜>".into(),
            "<｜Assistant｜>".into(),
            "<think>".into(),
            "</think>".into(),
            "｜DSML｜".into(),
        ];
        if family == Family::DeepSeek41 {
            toks.push("<｜System｜>".into());
        }
        for c in "abcdefghij\u{120}".chars() {
            toks.push(c.to_string());
        }
        let toks: Vec<Vec<u8>> = toks.into_iter().map(String::into_bytes).collect();
        Vocab::from_parts(toks, &[], family).unwrap()
    }

    #[test]
    fn special_ids_resolve_by_family() {
        let v4 = tiny(Family::DeepSeek4);
        assert_eq!(v4.bos, 0);
        assert_eq!(v4.eos, 1);
        assert_eq!(v4.user, 2);
        assert_eq!(v4.assistant, 3);
        assert_eq!(v4.think_start, 4);
        assert_eq!(v4.think_end, 5);
        assert_eq!(v4.dsml, 6);
        assert_eq!(v4.system, -1);
        let v41 = tiny(Family::DeepSeek41);
        assert_eq!(v41.system, 7);
    }

    #[test]
    fn a_missing_required_marker_is_an_error() {
        let toks = vec![b"a".to_vec()];
        let err = Vocab::from_parts(toks, &[], Family::DeepSeek4).unwrap_err();
        assert!(matches!(err, crate::Error::MissingToken(_)));
    }

    #[test]
    fn plain_text_is_bpe_per_piece() {
        let v = tiny(Family::DeepSeek4);
        let a = v.bpe_lookup("a");
        let b = v.bpe_lookup("b");
        let sp = v.bpe_lookup("\u{120}");
        // "a b" -> pieces "a", " b" -> [a] then [space, b] (no merges).
        assert_eq!(v.tokenize_text("a b"), vec![a, sp, b]);
    }

    #[test]
    fn text_stops_at_the_first_nul_like_a_c_string() {
        let v = tiny(Family::DeepSeek4);
        assert_eq!(v.tokenize_text("a\0b"), v.tokenize_text("a"));
    }

    #[test]
    fn rendered_chat_maps_specials_and_tokenizes_the_spans() {
        let v = tiny(Family::DeepSeek4);
        let a = v.bpe_lookup("a");
        let toks = v.tokenize_rendered_chat("<｜User｜>a<｜Assistant｜><think>");
        assert_eq!(toks, vec![v.user, a, v.assistant, v.think_start]);
    }

    #[test]
    fn gmask_and_the_lowercase_role_spellings_alias_the_markers() {
        // Quirks of `special_token_at`: "[gMASK]" is the BOS token, and
        // "<|user|>" / "<|assistant|>" match the user / assistant ids, even
        // for DeepSeek.
        let v = tiny(Family::DeepSeek4);
        assert_eq!(v.tokenize_rendered_chat("[gMASK]"), vec![v.bos]);
        assert_eq!(v.tokenize_rendered_chat("<|user|>"), vec![v.user]);
        assert_eq!(v.tokenize_rendered_chat("<|assistant|>"), vec![v.assistant]);
    }

    #[test]
    fn system_spellings_only_match_when_the_family_has_a_system_token() {
        let v4 = tiny(Family::DeepSeek4);
        let v41 = tiny(Family::DeepSeek41);
        // DeepSeek4: "<｜System｜>" is plain text, not a special.
        assert!(!v4.tokenize_rendered_chat("<｜System｜>").contains(&-1));
        assert_ne!(v4.tokenize_rendered_chat("<｜System｜>"), vec![v4.system]);
        assert_eq!(v41.tokenize_rendered_chat("<｜System｜>"), vec![v41.system]);
        assert_eq!(v41.tokenize_rendered_chat("<|system|>"), vec![v41.system]);
    }

    #[test]
    fn from_gguf_reads_tokens_merges_and_family() {
        let bytes = Builder::new()
            .kv_string("general.architecture", "deepseek41")
            .kv_strings(
                "tokenizer.ggml.tokens",
                &[
                    "<｜begin▁of▁sentence｜>",
                    "<｜end▁of▁sentence｜>",
                    "<｜System｜>",
                    "<｜User｜>",
                    "<｜Assistant｜>",
                    "<think>",
                    "</think>",
                    "｜DSML｜",
                    "a",
                    "b",
                    "ab",
                ],
            )
            .kv_strings("tokenizer.ggml.merges", &["a b"])
            .build();
        let g = Gguf::parse(&bytes[..]).unwrap();
        let v = Vocab::from_gguf(&g).unwrap();
        assert_eq!(v.family(), Family::DeepSeek41);
        assert_eq!(v.tokenize_text("ab"), vec![v.bpe_lookup("ab")]);
        assert_eq!(v.token_text(8), Some(&b"a"[..]));
        assert_eq!(v.n_vocab(), 11);
    }

    #[test]
    fn qwen_and_glm_architectures_are_unsupported_here() {
        for arch in ["qwen4exp", "glm-dsa", "glm5-next"] {
            let bytes = Builder::new()
                .kv_string("general.architecture", arch)
                .kv_strings("tokenizer.ggml.tokens", &["a"])
                .kv_strings("tokenizer.ggml.merges", &[])
                .build();
            let g = Gguf::parse(&bytes[..]).unwrap();
            assert!(matches!(
                Vocab::from_gguf(&g),
                Err(crate::Error::Unsupported(_))
            ));
        }
    }

    #[test]
    fn think_enabled_matches_the_c() {
        assert!(!Think::None.enabled());
        assert!(Think::High.enabled());
        assert!(Think::Max.enabled());
        assert!(Think::Low.enabled());
        assert!(Think::Medium.enabled());
        assert!(!Think::Level(0).enabled());
        assert!(Think::Level(1).enabled());
    }

    #[test]
    fn v41_effort_text() {
        let f = Family::DeepSeek41;
        assert_eq!(reasoning_effort_text(f, Think::None), None);
        // LOW and MEDIUM have no numeric level, so no text (but still think).
        assert_eq!(reasoning_effort_text(f, Think::Low), None);
        assert_eq!(reasoning_effort_text(f, Think::Medium), None);
        assert_eq!(reasoning_effort_text(f, Think::Level(0)), None);
        let text = |n: &str| {
            format!(
                "Reasoning Effort: {n} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
            )
        };
        assert_eq!(reasoning_effort_text(f, Think::High), Some(text("75")));
        assert_eq!(reasoning_effort_text(f, Think::Max), Some(text("100")));
        assert_eq!(reasoning_effort_text(f, Think::Level(42)), Some(text("42")));
        // DeepSeek4 never renders that line.
        assert_eq!(reasoning_effort_text(Family::DeepSeek4, Think::High), None);
    }

    #[test]
    fn chat_off_ends_with_think_end() {
        let v = tiny(Family::DeepSeek4);
        let a = v.bpe_lookup("a");
        let b = v.bpe_lookup("b");
        let got = v.encode_chat_prompt("", "b", Think::None).unwrap();
        assert_eq!(got, vec![v.bos, v.user, b, v.assistant, v.think_end]);
        let got = v.encode_chat_prompt("a", "b", Think::None).unwrap();
        assert_eq!(got, vec![v.bos, a, v.user, b, v.assistant, v.think_end]);
    }

    #[test]
    fn chat_on_ends_with_think_start() {
        let v = tiny(Family::DeepSeek4);
        let b = v.bpe_lookup("b");
        let got = v.encode_chat_prompt("", "b", Think::High).unwrap();
        assert_eq!(got, vec![v.bos, v.user, b, v.assistant, v.think_start]);
    }

    #[test]
    fn v4_max_prepends_the_fixed_effort_prefix_text() {
        let v = tiny(Family::DeepSeek4);
        let got = v.encode_chat_prompt("", "", Think::Max).unwrap();
        let mut want = vec![v.bos];
        want.extend(v.tokenize_text(MAX_EFFORT_PREFIX));
        want.extend([v.user, v.assistant, v.think_start]);
        assert_eq!(got, want);
    }

    #[test]
    fn v41_system_text_gets_a_role_token_only_when_thinking_is_off() {
        let v = tiny(Family::DeepSeek41);
        let a = v.bpe_lookup("a");
        let off = v.encode_chat_prompt("a", "", Think::None).unwrap();
        assert_eq!(
            off,
            vec![v.bos, v.system, a, v.user, v.assistant, v.think_end]
        );
        // Thinking on: the effort line (with its own system token) comes
        // first and the system text follows it without another role token.
        let on = v.encode_chat_prompt("a", "", Think::Level(7)).unwrap();
        let mut want = vec![v.bos, v.system];
        want.extend(
            v.tokenize_text(&reasoning_effort_text(Family::DeepSeek41, Think::Level(7)).unwrap()),
        );
        want.extend([a, v.user, v.assistant, v.think_start]);
        assert_eq!(on, want);
    }

    #[test]
    fn out_of_range_levels_count_as_off() {
        assert!(!Think::Level(101).enabled());
        assert!(Think::Level(100).enabled());
        assert_eq!(
            reasoning_effort_text(Family::DeepSeek41, Think::Level(100)).map(|t| t.contains("100")),
            Some(true)
        );
        assert_eq!(
            reasoning_effort_text(Family::DeepSeek41, Think::Level(200)),
            None
        );
        for family in [Family::DeepSeek4, Family::DeepSeek41] {
            let v = tiny(family);
            assert_eq!(
                v.encode_chat_prompt("", "a", Think::Level(200)).unwrap(),
                v.encode_chat_prompt("", "a", Think::None).unwrap()
            );
        }
    }

    #[test]
    fn chat_begin_pushes_bos() {
        let v = tiny(Family::DeepSeek4);
        let mut out = vec![9];
        v.chat_begin(&mut out);
        assert_eq!(out, vec![9, v.bos]);
    }
}
