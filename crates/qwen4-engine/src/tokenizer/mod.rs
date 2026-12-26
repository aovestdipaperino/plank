// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The tokenizer for both vocabulary families: byte-level BPE behind the
//! `qwen35` pre-tokenizer (Qwen4) or the `tekken-num3` one (`NemoChonk`), plus
//! special-token handling. Chat framing here (`qwen_chat`) is Qwen4 only;
//! `NemoChonk` renders its chat in `crate::nemochonk::chat`.

pub mod bpe;
pub mod pretok_qwen;
pub mod pretok_tekken;
pub mod qwen_chat;
pub mod qwen_unicode;

use crate::error::{Error, Result};
use crate::gguf::Gguf;
use bpe::Bpe;
pub use qwen_chat::ChatFormat;

/// Checkpoint vocabulary family: Qwen4 (`qwen4exp`, `ChatML` without a BOS)
/// or `NemoChonk` (Mistral 5, tekken pre-tokenizer, `[INST]` control tokens).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Qwen4,
    NemoChonk,
}

/// The `NemoChonk` control tokens `tokenize_rendered_chat` turns into their
/// single ids, longest spelling first where one is a prefix of another.
const NEMOCHONK_CONTROL: [&str; 14] = [
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[MODEL_SETTINGS]",
    "[/MODEL_SETTINGS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "[INST]",
    "[/INST]",
    "[ARGS]",
    "[THINK]",
    "[/THINK]",
];

/// Token strings, merge ranks and the ids of the chat markers.
#[derive(Debug)]
pub struct Vocab {
    tokens: Vec<Vec<u8>>,
    bpe: Bpe,
    family: Family,
    chat_format: ChatFormat,
    /// Beginning of sequence: `<s>` for `NemoChonk`, `-1` for Qwen4 (none).
    pub bos: i32,
    pub eos: i32,
    /// `NemoChonk`'s control spellings and ids, in match order (empty for Qwen4).
    nemochonk_specials: Vec<(&'static str, i32)>,
    pub think_start: i32,
    pub think_end: i32,
    pub im_start: i32,
    pub im_end: i32,
    pub endoftext: i32,
    /// `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`:
    /// optional Qwen4 markers, `-1` when absent.
    pub tool_call_start: i32,
    pub tool_call_end: i32,
    pub tool_response_start: i32,
    pub tool_response_end: i32,
}

impl Vocab {
    /// Reads the vocabulary from a GGUF header.
    ///
    /// # Errors
    /// [`Error::Format`] if the token or merge table is missing,
    /// [`Error::Unsupported`] for an architecture other than `qwen4exp` or
    /// `nemochonk`, or a `NemoChonk` file whose `tokenizer.ggml.pre` is not
    /// `tekken-num3`, [`Error::MissingToken`] if a required chat marker is
    /// absent.
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.str("general.architecture").unwrap_or("<missing>");
        let family = if arch == crate::qwen4::ARCH {
            Family::Qwen4
        } else if arch == crate::nemochonk::ARCH {
            // `pretok_tekken` implements this one pre-tokenizer; another
            // would split text differently without failing.
            let pre = g.str("tokenizer.ggml.pre").unwrap_or("<missing>");
            if pre != "tekken-num3" {
                return Err(Error::Unsupported(format!(
                    "nemochonk tokenizer.ggml.pre {pre} (only tekken-num3)"
                )));
            }
            Family::NemoChonk
        } else {
            return Err(Error::Unsupported(format!(
                "tokenizer for architecture {arch}"
            )));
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
    /// [`Error::MissingToken`] if a required chat marker is absent.
    pub fn from_parts(tokens: Vec<Vec<u8>>, merges: &[Vec<u8>], family: Family) -> Result<Self> {
        let bpe = Bpe::new(&tokens, merges);
        match family {
            Family::Qwen4 => Self::qwen_from_parts(tokens, bpe),
            Family::NemoChonk => Self::nemochonk_from_parts(tokens, bpe),
        }
    }

    /// The `NemoChonk` branch: `<s>` / `</s>` and the `[INST]`-style control
    /// tokens (llama.cpp `tekken-num3`); the Qwen-only markers are `-1`.
    fn nemochonk_from_parts(tokens: Vec<Vec<u8>>, bpe: Bpe) -> Result<Self> {
        let need = |text: &str| {
            bpe.lookup(text.as_bytes())
                .ok_or_else(|| Error::MissingToken(text.into()))
        };
        let bos = need("<s>")?;
        let eos = need("</s>")?;
        let mut nemochonk_specials = vec![("<s>", bos), ("</s>", eos)];
        for text in NEMOCHONK_CONTROL {
            nemochonk_specials.push((text, need(text)?));
        }
        let think_start = need("[THINK]")?;
        let think_end = need("[/THINK]")?;
        Ok(Self {
            tokens,
            bpe,
            family: Family::NemoChonk,
            chat_format: ChatFormat::C,
            bos,
            eos,
            nemochonk_specials,
            think_start,
            think_end,
            im_start: -1,
            im_end: -1,
            endoftext: -1,
            tool_call_start: -1,
            tool_call_end: -1,
            tool_response_start: -1,
            tool_response_end: -1,
        })
    }

    /// The id of a `NemoChonk` control spelling (`[INST]`, `<s>`, ...), `None`
    /// for anything else or on another family.
    #[must_use]
    pub fn nemochonk_special(&self, text: &str) -> Option<i32> {
        self.nemochonk_specials
            .iter()
            .find(|(t, _)| *t == text)
            .map(|&(_, id)| id)
    }

    /// Exact token id for `text` (checks both the BPE table and `NemoChonk`
    /// control spellings).
    #[must_use]
    pub fn lookup_token(&self, text: &str) -> Option<u32> {
        self.bpe
            .lookup(text.as_bytes())
            .or_else(|| self.nemochonk_special(text))
            .and_then(|id| u32::try_from(id).ok())
    }

    /// The Qwen4 branch of `vocab_load`: `ChatML` without a BOS, `<|im_end|>`
    /// as the end of sequence, required think markers, optional tool
    /// markers (`vocab_lookup` / `vocab_lookup_optional`).
    fn qwen_from_parts(tokens: Vec<Vec<u8>>, bpe: Bpe) -> Result<Self> {
        let need = |text: &str| {
            bpe.lookup(text.as_bytes())
                .ok_or_else(|| Error::MissingToken(text.into()))
        };
        let optional = |text: &str| bpe.lookup(text.as_bytes()).unwrap_or(-1);
        let im_start = need("<|im_start|>")?;
        let im_end = need("<|im_end|>")?;
        let endoftext = need("<|endoftext|>")?;
        let think_start = need("<think>")?;
        let think_end = need("</think>")?;
        let tool_call_start = optional("<tool_call>");
        let tool_call_end = optional("</tool_call>");
        let tool_response_start = optional("<tool_response>");
        let tool_response_end = optional("</tool_response>");
        Ok(Self {
            tokens,
            bpe,
            family: Family::Qwen4,
            chat_format: ChatFormat::C,
            bos: -1,
            eos: im_end,
            nemochonk_specials: Vec::new(),
            think_start,
            think_end,
            im_start,
            im_end,
            endoftext,
            tool_call_start,
            tool_call_end,
            tool_response_start,
            tool_response_end,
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

    /// The same vocabulary building chats in `format`.
    #[must_use]
    pub fn with_chat_format(mut self, format: ChatFormat) -> Self {
        self.chat_format = format;
        self
    }

    /// The chat framing in use.
    #[must_use]
    pub fn chat_format(&self) -> ChatFormat {
        self.chat_format
    }

    /// Qwen4 with the GGUF template's framing.
    fn qwen_template(&self) -> bool {
        self.chat_format == ChatFormat::Template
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
        self.tokenize_text_bytes(text.as_bytes())
    }

    /// [`Vocab::tokenize_text`] over raw bytes, which need not be UTF-8.
    #[must_use]
    pub fn tokenize_text_bytes(&self, text: &[u8]) -> Vec<i32> {
        let mut out = Vec::new();
        self.tokenize_bytes(cstr(text), &mut out);
        out
    }

    /// `bpe_tokenize_text`: the Qwen pre-tokenizer, then BPE per piece.
    /// Not special-token aware: `<tool_response>` here is ordinary text.
    fn tokenize_bytes(&self, text: &[u8], out: &mut Vec<i32>) {
        match self.family {
            Family::Qwen4 => {
                for piece in pretok_qwen::split(text) {
                    self.bpe.emit_piece(piece, out);
                }
            }
            Family::NemoChonk => {
                // llama.cpp's `ignore_merges`: a piece that is a token whole
                // skips the merge loop.
                for piece in pretok_tekken::split(text) {
                    if let Some(id) = self.bpe.lookup(&self.bpe.encode_bytes(piece)) {
                        out.push(id);
                    } else {
                        self.bpe.emit_piece(piece, out);
                    }
                }
            }
        }
    }

    /// The marker spellings `special_token_at` recognises, in the C's order.
    /// An id of `-1` (absent optional marker) is skipped by the caller.
    fn specials(&self) -> [(&'static str, i32); 9] {
        [
            ("<think>", self.think_start),
            ("</think>", self.think_end),
            ("<tool_call>", self.tool_call_start),
            ("</tool_call>", self.tool_call_end),
            ("<tool_response>", self.tool_response_start),
            ("</tool_response>", self.tool_response_end),
            ("<|im_start|>", self.im_start),
            ("<|im_end|>", self.im_end),
            ("<|endoftext|>", self.endoftext),
        ]
    }

    fn special_at(&self, p: &[u8]) -> Option<(i32, usize)> {
        if self.family == Family::NemoChonk {
            return self
                .nemochonk_specials
                .iter()
                .find(|(text, _)| p.starts_with(text.as_bytes()))
                .map(|&(text, id)| (id, text.len()));
        }
        self.specials()
            .into_iter()
            .filter(|&(_, id)| id >= 0)
            .find(|(text, _)| p.starts_with(text.as_bytes()))
            .map(|(text, id)| (id, text.len()))
    }

    /// Tokenizes rendered chat text, turning marker spellings into their
    /// special tokens and running BPE over the text between them.
    #[must_use]
    pub fn tokenize_rendered_chat(&self, text: &str) -> Vec<i32> {
        self.tokenize_rendered_chat_bytes(text.as_bytes())
    }

    /// [`Vocab::tokenize_rendered_chat`] over raw bytes, which need not be
    /// UTF-8.
    #[must_use]
    pub fn tokenize_rendered_chat_bytes(&self, text: &[u8]) -> Vec<i32> {
        let bytes = cstr(text);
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

/// `utf8_decode_one`, quirks included: a lead byte at the last position, or
/// a sequence cut short, is returned as the single byte, and continuation
/// bytes are not validated.
fn utf8_decode_one(s: &[u8], pos: &mut usize) -> u32 {
    let c = s[*pos];
    let rest = s.len() - *pos;
    let cont = |i: usize| u32::from(s[*pos + i] & 0x3f);
    let (cp, len) = if c < 0x80 || rest <= 1 {
        (u32::from(c), 1)
    } else if c & 0xe0 == 0xc0 {
        ((u32::from(c & 0x1f) << 6) | cont(1), 2)
    } else if c & 0xf0 == 0xe0 && rest > 2 {
        ((u32::from(c & 0x0f) << 12) | (cont(1) << 6) | cont(2), 3)
    } else if c & 0xf8 == 0xf0 && rest > 3 {
        (
            (u32::from(c & 0x07) << 18) | (cont(1) << 12) | (cont(2) << 6) | cont(3),
            4,
        )
    } else {
        (u32::from(c), 1)
    };
    *pos += len;
    cp
}

/// `ds4_tool_text_escaped_close`: `&`, any number of `amp;`, then `lt;` and
/// the sentinel's tail.
fn tool_text_escaped_close(s: &[u8], end: &[u8]) -> bool {
    let Some(mut s) = s.strip_prefix(b"&") else {
        return false;
    };
    while let Some(rest) = s.strip_prefix(b"amp;") {
        s = rest;
    }
    s.strip_prefix(b"lt;")
        .is_some_and(|tail| tail.starts_with(&end[1..]))
}

/// `ds4_tool_text_needs_escape`.
fn tool_text_needs_escape(s: &[u8], end: &[u8]) -> bool {
    s.starts_with(end) || tool_text_escaped_close(s, end)
}

/// The bytes before the first NUL.
fn cstr(b: &[u8]) -> &[u8] {
    b.split(|&c| c == 0).next().unwrap_or(&[])
}

/// The prompt prefix rendered ahead of the conversation for max thinking
/// (`DS4_REASONING_EFFORT_MAX_PREFIX`); deliberately built with `concat!` and
/// no `\` continuations.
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
    Low,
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

    /// The C's `ds4_think_mode` integers: 0 none, 1 high, 2 max, 3 low,
    /// 4 medium, `1000 + n` level `n` (`0..=100`); anything else counts as off.
    #[must_use]
    pub fn from_mode(mode: i32) -> Self {
        match mode {
            1 => Self::High,
            2 => Self::Max,
            3 => Self::Low,
            4 => Self::Medium,
            1000..=1100 => u8::try_from(mode - 1000).map_or(Self::None, Self::Level),
            _ => Self::None,
        }
    }
}

impl Vocab {
    /// Qwen4-only chat framing must not run on another family.
    fn debug_assert_qwen(&self, what: &str) {
        debug_assert!(
            self.family == Family::Qwen4,
            "{what} is Qwen4 chat framing; NemoChonk renders with nemochonk::chat"
        );
    }

    /// `ds4_chat_begin`: no-op for Qwen4, which has no BOS token.
    ///
    /// # Panics
    /// In a debug build, on a `NemoChonk` vocabulary: this is Qwen4 framing
    /// (`<|im_start|>`, `<|im_end|>`, which are `-1` there); render a
    /// `NemoChonk` chat with `crate::nemochonk::chat`.
    pub fn chat_begin(&self, _out: &mut Vec<i32>) {
        self.debug_assert_qwen("chat_begin");
    }

    /// `ds4_chat_append_think_prefix` (`chat_push_think_prefix`): in
    /// [`ChatFormat::C`], only `Max` renders [`MAX_EFFORT_PREFIX`]. With
    /// [`ChatFormat::Template`], Qwen4 renders the template's effort-only
    /// system turn here instead, for every mode, so a chat built in that
    /// format must call this right after [`Vocab::chat_begin`].
    ///
    /// # Panics
    /// In a debug build, on a `NemoChonk` vocabulary: this is Qwen4 framing
    /// (`<|im_start|>`, `<|im_end|>`, which are `-1` there); render a
    /// `NemoChonk` chat with `crate::nemochonk::chat`.
    pub fn append_think_prefix(&self, out: &mut Vec<i32>, think: Think) {
        self.debug_assert_qwen("append_think_prefix");
        if self.qwen_template() {
            self.template_effort_turn(out, think);
            return;
        }
        if think == Think::Max {
            self.tokenize_bytes(MAX_EFFORT_PREFIX.as_bytes(), out);
        }
    }

    /// `ds4_chat_append_message` (see [`qwen_chat`]). Role and content stop at
    /// the first NUL.
    ///
    /// # Panics
    /// In a debug build, on a `NemoChonk` vocabulary: this is Qwen4 framing
    /// (`<|im_start|>`, `<|im_end|>`, which are `-1` there); render a
    /// `NemoChonk` chat with `crate::nemochonk::chat`.
    pub fn append_message(&self, out: &mut Vec<i32>, role: &str, content: &str) {
        self.debug_assert_qwen("append_message");
        let content = cstr(content.as_bytes());
        let role = cstr(role.as_bytes());
        if self.qwen_template() {
            self.template_append_message(out, role, content);
        } else {
            self.qwen_append_message(out, role, content);
        }
    }

    /// `bpe_tokenize_wrapped_payload_text`: tool output is plain data, but
    /// the wrapper's closing sentinel (and spellings that would collide with
    /// its escape) get `&lt;` / `&amp;` escapes. The walk is bytewise.
    fn tokenize_wrapped_payload(&self, content: &[u8], end: &[u8], out: &mut Vec<i32>) {
        let mut span = 0;
        for p in 0..content.len() {
            if tool_text_needs_escape(&content[p..], end) {
                self.tokenize_bytes(&content[span..p], out);
                let escape: &[u8] = if content[p] == b'<' {
                    b"&lt;"
                } else {
                    b"&amp;"
                };
                self.tokenize_bytes(escape, out);
                span = p + 1;
            }
        }
        self.tokenize_bytes(&content[span..], out);
    }

    /// `ds4_chat_append_assistant_prefix` (see [`qwen_chat`]).
    ///
    /// # Panics
    /// In a debug build, on a `NemoChonk` vocabulary: this is Qwen4 framing
    /// (`<|im_start|>`, `<|im_end|>`, which are `-1` there); render a
    /// `NemoChonk` chat with `crate::nemochonk::chat`.
    pub fn append_assistant_prefix(&self, out: &mut Vec<i32>, think: Think) {
        self.debug_assert_qwen("append_assistant_prefix");
        if self.qwen_template() {
            self.template_assistant_prefix(out, think);
        } else {
            self.qwen_assistant_prefix(out, think);
        }
    }

    /// `ds4_token_text`: the raw bytes a token stands for. A token holding
    /// the fullwidth bar `｜` is returned verbatim; otherwise each character
    /// is mapped back through the GPT-2 byte table and unmapped ones are
    /// dropped. Out-of-range ids give no bytes.
    #[must_use]
    pub fn token_bytes(&self, id: i32) -> Vec<u8> {
        let Some(s) = self.token_text(id) else {
            return Vec::new();
        };
        if s.windows(3).any(|w| w == [0xef, 0xbd, 0x9c]) {
            return s.to_vec();
        }
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < s.len() {
            if let Some(b) = bpe::char_byte(utf8_decode_one(s, &mut pos)) {
                out.push(b);
            }
        }
        out
    }

    /// `encode_chat_prompt` (see [`qwen_chat`]).
    ///
    /// # Errors
    /// [`Error::Unsupported`] on a `NemoChonk` vocabulary, whose chat is
    /// rendered by `crate::nemochonk::chat`; never fails on Qwen4.
    pub fn encode_chat_prompt(&self, system: &str, prompt: &str, think: Think) -> Result<Vec<i32>> {
        if self.family != Family::Qwen4 {
            return Err(Error::Unsupported(
                "encode_chat_prompt is Qwen4 chat framing; NemoChonk renders with nemochonk::chat"
                    .into(),
            ));
        }
        if self.qwen_template() {
            Ok(self.template_encode_chat_prompt(system.as_bytes(), prompt.as_bytes(), think))
        } else {
            Ok(self.qwen_encode_chat_prompt(system.as_bytes(), prompt.as_bytes(), think))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::testgguf::Builder;

    /// A Qwen vocabulary: the `ChatML` and think markers, the optional tool
    /// markers when `tools`, the printable ASCII characters, the space and
    /// newline characters. No merges.
    fn qwen_vocab(tools: bool) -> Vocab {
        let mut toks: Vec<Vec<u8>> = [
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<think>",
            "</think>",
        ]
        .iter()
        .map(|s| s.as_bytes().to_vec())
        .collect();
        if tools {
            for s in [
                "<tool_call>",
                "</tool_call>",
                "<tool_response>",
                "</tool_response>",
            ] {
                toks.push(s.as_bytes().to_vec());
            }
        }
        for c in (33u8..=126).map(char::from) {
            toks.push(c.to_string().into_bytes());
        }
        toks.push("\u{120}".into());
        toks.push("\u{10a}".into());
        toks.push("\u{120}\u{121}".into());
        toks.push("a｜b".into());
        toks.push("日".into());
        toks.push(vec![b'a', 0xc4]);
        Vocab::from_parts(toks, &[], Family::Qwen4).unwrap()
    }

    #[test]
    fn qwen_markers_resolve() {
        let v = qwen_vocab(true);
        assert_eq!((v.im_start, v.im_end, v.endoftext), (0, 1, 2));
        assert_eq!((v.think_start, v.think_end), (3, 4));
        assert_eq!(
            (
                v.tool_call_start,
                v.tool_call_end,
                v.tool_response_start,
                v.tool_response_end
            ),
            (5, 6, 7, 8)
        );
        assert_eq!(v.eos, v.im_end);
        let bare = qwen_vocab(false);
        assert_eq!(bare.tool_call_start, -1);
        assert_eq!(bare.tool_response_end, -1);
    }

    #[test]
    fn a_missing_qwen_marker_is_an_error() {
        let toks = vec![b"<|im_start|>".to_vec(), b"<think>".to_vec()];
        assert!(matches!(
            Vocab::from_parts(toks, &[], Family::Qwen4),
            Err(crate::Error::MissingToken(m)) if m == "<|im_end|>"
        ));
    }

    #[test]
    fn qwen_rendered_chat_maps_every_marker() {
        let v = qwen_vocab(true);
        let text = "<|im_start|><|im_end|><|endoftext|><think></think><tool_call></tool_call><tool_response></tool_response>";
        assert_eq!(v.tokenize_rendered_chat(text), (0..9).collect::<Vec<i32>>());
        assert!(!v.tokenize_rendered_chat("[gMASK]").is_empty());
        assert_eq!(
            v.tokenize_rendered_chat("[gMASK]"),
            v.tokenize_text("[gMASK]")
        );
    }

    #[test]
    fn qwen_plain_text_does_not_match_specials() {
        let v = qwen_vocab(true);
        let plain = v.tokenize_text("<tool_response>");
        assert!(!plain.contains(&v.tool_response_start));
        assert_eq!(plain.len(), "<tool_response>".len());
        let bare = qwen_vocab(false);
        assert_eq!(
            bare.tokenize_rendered_chat("<tool_call>"),
            bare.tokenize_text("<tool_call>")
        );
    }

    #[test]
    fn qwen_text_uses_the_qwen_pretokenizer() {
        let v = qwen_vocab(true);
        let sp = v.bpe_lookup("\u{120}");
        assert_eq!(
            v.tokenize_text("a b"),
            vec![v.bpe_lookup("a"), sp, v.bpe_lookup("b")]
        );
    }

    #[test]
    fn text_stops_at_the_first_nul_like_a_c_string() {
        let v = qwen_vocab(true);
        assert_eq!(v.tokenize_text("a\0b"), v.tokenize_text("a"));
    }

    #[test]
    fn from_gguf_reads_a_qwen_vocab() {
        let bytes = Builder::new()
            .kv_string("general.architecture", "qwen4exp")
            .kv_strings(
                "tokenizer.ggml.tokens",
                &[
                    "<|im_start|>",
                    "<|im_end|>",
                    "<|endoftext|>",
                    "<think>",
                    "</think>",
                    "a",
                ],
            )
            .kv_strings("tokenizer.ggml.merges", &[])
            .build();
        let g = Gguf::parse(&bytes[..]).unwrap();
        let v = Vocab::from_gguf(&g).unwrap();
        assert_eq!(v.family(), Family::Qwen4);
        assert_eq!(v.eos(), 1);
    }

    /// A `NemoChonk` header with the given `tokenizer.ggml.pre` (none when
    /// `None`) and the minimal control-token table.
    fn nemochonk_gguf(pre: Option<&str>) -> Vec<u8> {
        let mut toks = vec!["<s>", "</s>"];
        toks.extend(NEMOCHONK_CONTROL);
        toks.push("a");
        let mut b = Builder::new().kv_string("general.architecture", crate::nemochonk::ARCH);
        if let Some(pre) = pre {
            b = b.kv_string("tokenizer.ggml.pre", pre);
        }
        b.kv_strings("tokenizer.ggml.tokens", &toks)
            .kv_strings("tokenizer.ggml.merges", &[])
            .build()
    }

    #[test]
    fn from_gguf_reads_a_nemochonk_vocab_only_with_tekken_num3() {
        let bytes = nemochonk_gguf(Some("tekken-num3"));
        let v = Vocab::from_gguf(&Gguf::parse(&bytes[..]).unwrap()).unwrap();
        assert_eq!(v.family(), Family::NemoChonk);
        assert_eq!((v.bos, v.eos), (0, 1));
        for pre in [Some("tekken"), None] {
            let bytes = nemochonk_gguf(pre);
            let err = Vocab::from_gguf(&Gguf::parse(&bytes[..]).unwrap()).unwrap_err();
            let want = pre.unwrap_or("<missing>");
            assert!(
                matches!(&err, crate::Error::Unsupported(m) if m.contains(want)),
                "{err}"
            );
        }
    }

    #[test]
    fn qwen_chat_framing_is_refused_on_nemochonk() {
        let bytes = nemochonk_gguf(Some("tekken-num3"));
        let v = Vocab::from_gguf(&Gguf::parse(&bytes[..]).unwrap()).unwrap();
        assert!(matches!(
            v.encode_chat_prompt("", "hi", Think::None),
            Err(crate::Error::Unsupported(_))
        ));
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "Qwen4 chat framing")]
    fn qwen_append_message_panics_on_nemochonk_in_debug() {
        let bytes = nemochonk_gguf(Some("tekken-num3"));
        let v = Vocab::from_gguf(&Gguf::parse(&bytes[..]).unwrap()).unwrap();
        v.append_message(&mut Vec::new(), "user", "hi");
    }

    #[test]
    fn non_qwen4_architectures_are_unsupported_here() {
        for arch in ["deepseek4", "deepseek41", "glm-dsa", "glm5-next"] {
            let bytes = Builder::new()
                .kv_string("general.architecture", arch)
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
    fn think_from_mode_maps_the_c_ints() {
        assert_eq!(Think::from_mode(0), Think::None);
        assert_eq!(Think::from_mode(1), Think::High);
        assert_eq!(Think::from_mode(2), Think::Max);
        assert_eq!(Think::from_mode(3), Think::Low);
        assert_eq!(Think::from_mode(4), Think::Medium);
        assert_eq!(Think::from_mode(1000), Think::Level(0));
        assert_eq!(Think::from_mode(1042), Think::Level(42));
        assert_eq!(Think::from_mode(1100), Think::Level(100));
        for off in [1101, 999, -1, 5, i32::MIN, i32::MAX] {
            assert_eq!(Think::from_mode(off), Think::None, "{off}");
        }
    }

    #[test]
    fn token_bytes_decodes_the_gpt2_map() {
        let v = qwen_vocab(true);
        let id = |s: &str| v.bpe_lookup(s);
        assert_eq!(v.token_bytes(id("a")), b"a");
        assert_eq!(v.token_bytes(id("\u{120}")), b" ");
        assert_eq!(v.token_bytes(id("\u{120}\u{121}")), vec![0x20, 0x7f]);
        assert_eq!(v.token_bytes(id("a｜b")), "a｜b".as_bytes());
        assert!(v.token_bytes(id("日")).is_empty());
        let trunc = i32::try_from(v.n_vocab()).unwrap() - 1;
        assert_eq!(v.token_bytes(trunc), vec![b'a', 0xc4]);
        assert_eq!(v.token_bytes(v.think_start), b"<think>");
    }

    #[test]
    fn token_bytes_out_of_range_is_empty() {
        let v = qwen_vocab(true);
        assert!(v.token_bytes(-1).is_empty());
        assert!(
            v.token_bytes(i32::try_from(v.n_vocab()).unwrap())
                .is_empty()
        );
        assert!(v.token_bytes(i32::MAX).is_empty());
    }
}
