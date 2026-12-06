// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The `DeepSeek` and Qwen4 tokenizers: byte-level BPE behind the `JoyAI`
//! pre-tokenizer (`DeepSeek`) or the `qwen35` one (Qwen4), plus the
//! special-token handling of `tokenize_rendered_chat_vocab` in
//! `refs/ds4/ds4.c`.

pub mod bpe;
pub mod pretok;
pub mod pretok_qwen;
pub mod qwen_chat;
pub mod qwen_unicode;

use crate::error::{Error, Result};
use crate::gguf::Gguf;
use bpe::Bpe;
pub use qwen_chat::ChatFormat;

/// Which checkpoint family the vocabulary belongs to. V4.1 adds the
/// `<｜System｜>` role token; Qwen4 (`qwen4exp`) is `ChatML` without a BOS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    DeepSeek4,
    DeepSeek41,
    Qwen4,
}

/// Token strings, merge ranks and the ids of the chat markers.
#[derive(Debug)]
pub struct Vocab {
    tokens: Vec<Vec<u8>>,
    bpe: Bpe,
    family: Family,
    chat_format: ChatFormat,
    pub bos: i32,
    pub eos: i32,
    /// `-1` for `DeepSeek4`, which has no system role token.
    pub system: i32,
    pub user: i32,
    pub assistant: i32,
    pub think_start: i32,
    pub think_end: i32,
    /// `-1` for Qwen4.
    pub dsml: i32,
    /// `<|im_start|>`, `<|im_end|>` and `<|endoftext|>`: Qwen4 only, `-1`
    /// otherwise.
    pub im_start: i32,
    pub im_end: i32,
    pub endoftext: i32,
    /// `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`:
    /// optional Qwen4 markers, `-1` when absent and for `DeepSeek`.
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
    /// [`Error::Unsupported`] for GLM checkpoints, [`Error::MissingToken`]
    /// if a chat marker is absent.
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let family = match g.str("general.architecture") {
            Some("deepseek41") => Family::DeepSeek41,
            Some(crate::qwen4::ARCH) => Family::Qwen4,
            Some(a @ ("glm-dsa" | "glm5-next")) => {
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
        if family == Family::Qwen4 {
            return Self::qwen_from_parts(tokens, bpe);
        }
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
            chat_format: ChatFormat::C,
            bos,
            eos,
            system,
            user,
            assistant,
            think_start,
            think_end,
            dsml,
            im_start: -1,
            im_end: -1,
            endoftext: -1,
            tool_call_start: -1,
            tool_call_end: -1,
            tool_response_start: -1,
            tool_response_end: -1,
        })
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
            system: -1,
            user: -1,
            assistant: -1,
            think_start,
            think_end,
            dsml: -1,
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

    /// The same vocabulary building chats in `format`. Only Qwen4 has a
    /// second format; other families ignore it.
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
        self.family == Family::Qwen4 && self.chat_format == ChatFormat::Template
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

    /// `bpe_tokenize_text`: the family's pre-tokenizer, then BPE per piece.
    /// Not special-token aware: `<tool_response>` here is ordinary text.
    fn tokenize_bytes(&self, text: &[u8], out: &mut Vec<i32>) {
        if self.family == Family::Qwen4 {
            for piece in pretok_qwen::split(text) {
                self.bpe.emit_piece(piece, out);
            }
            return;
        }
        for (a, b) in pretok::split(text) {
            self.bpe.emit_piece(&text[a..b], out);
        }
    }

    /// The marker spellings `special_token_at` recognises, in the C's order.
    /// An id of `-1` (absent for this family) is skipped by the caller. The
    /// C's `<sop>`, `<|observation|>` and `<arg_*>` entries are GLM-only and
    /// always `-1` here, so they are left out.
    fn specials(&self) -> [(&'static str, i32); 19] {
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
            ("</think>", self.think_end),
            ("<tool_call>", self.tool_call_start),
            ("</tool_call>", self.tool_call_end),
            ("<tool_response>", self.tool_response_start),
            ("</tool_response>", self.tool_response_end),
            ("｜DSML｜", self.dsml),
            ("<|im_start|>", self.im_start),
            ("<|im_end|>", self.im_end),
            ("<|endoftext|>", self.endoftext),
        ]
    }

    fn special_at(&self, p: &[u8]) -> Option<(i32, usize)> {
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
    /// `ds4_chat_begin`: the BOS token (nothing for Qwen4, which has none).
    pub fn chat_begin(&self, out: &mut Vec<i32>) {
        if self.bos >= 0 {
            out.push(self.bos);
        }
    }

    /// `ds4_chat_append_think_prefix` (`chat_push_think_prefix`): V4.1's
    /// effort line; for V4 and Qwen4 only `Max` renders anything, the fixed
    /// [`MAX_EFFORT_PREFIX`]. With [`ChatFormat::Template`] Qwen4 renders
    /// the template's effort-only system turn here instead, for every mode,
    /// so a chat built in that format must call this right after
    /// [`Vocab::chat_begin`].
    pub fn append_think_prefix(&self, out: &mut Vec<i32>, think: Think) {
        if self.qwen_template() {
            self.template_effort_turn(out, think);
            return;
        }
        match self.family {
            Family::DeepSeek41 => {
                if let Some(text) = reasoning_effort_text(self.family, think) {
                    out.push(self.system);
                    self.tokenize_bytes(text.as_bytes(), out);
                }
            }
            Family::DeepSeek4 | Family::Qwen4 => {
                if think == Think::Max {
                    self.tokenize_bytes(MAX_EFFORT_PREFIX.as_bytes(), out);
                }
            }
        }
    }

    /// `ds4_chat_append_message` (Qwen4: see [`qwen_chat`]). `system` and
    /// `developer` open with V4.1's role marker (see `system_marker`),
    /// `assistant` closes thinking unless the content starts with a think
    /// tag, `tool` and `function` wrap an escaped payload, and any other role
    /// is a user turn. Role and content stop at the first NUL.
    pub fn append_message(&self, out: &mut Vec<i32>, role: &str, content: &str) {
        let content = cstr(content.as_bytes());
        if self.qwen_template() {
            self.template_append_message(out, cstr(role.as_bytes()), content);
            return;
        }
        if self.family == Family::Qwen4 {
            self.qwen_append_message(out, cstr(role.as_bytes()), content);
            return;
        }
        match cstr(role.as_bytes()) {
            b"system" | b"developer" => {
                if self.family == Family::DeepSeek41 {
                    self.system_marker(out);
                }
                self.tokenize_bytes(content, out);
            }
            b"assistant" => {
                out.push(self.assistant);
                if !content.starts_with(b"<think>") && !content.starts_with(b"</think>") {
                    out.push(self.think_end);
                }
                self.tokenize_bytes(content, out);
            }
            b"tool" | b"function" => {
                out.push(self.user);
                self.tokenize_bytes(b"<tool_result>", out);
                self.tokenize_wrapped_payload(content, b"</tool_result>", out);
                self.tokenize_bytes(b"</tool_result>", out);
            }
            _ => {
                out.push(self.user);
                self.tokenize_bytes(content, out);
            }
        }
    }

    /// `ds41_chat_system_marker`: the first user or assistant token already
    /// built means a later system message needs its own role token;
    /// otherwise one is pushed only when no system token is present yet.
    fn system_marker(&self, out: &mut Vec<i32>) {
        let mut has_system = false;
        for &t in out.iter() {
            if t == self.user || t == self.assistant {
                out.push(self.system);
                return;
            }
            if t == self.system {
                has_system = true;
            }
        }
        if !has_system {
            out.push(self.system);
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

    /// `ds4_chat_append_assistant_prefix` (Qwen4: see [`qwen_chat`]): the
    /// assistant token, then the
    /// think-start marker when thinking is on and the think-end marker when
    /// it is off.
    pub fn append_assistant_prefix(&self, out: &mut Vec<i32>, think: Think) {
        if self.qwen_template() {
            self.template_assistant_prefix(out, think);
            return;
        }
        if self.family == Family::Qwen4 {
            self.qwen_assistant_prefix(out, think);
            return;
        }
        out.push(self.assistant);
        out.push(if think.enabled() {
            self.think_start
        } else {
            self.think_end
        });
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

    /// `encode_chat_prompt` (Qwen4: see [`qwen_chat`]): BOS, the reasoning
    /// prefix, optional system text,
    /// the user prompt, the assistant marker and the think marker.
    ///
    /// # Errors
    /// [`Error::MissingToken`] never occurs for a `Vocab` built by
    /// [`Vocab::from_parts`]; the signature mirrors the C, which can abort
    /// when a marker is missing.
    pub fn encode_chat_prompt(&self, system: &str, prompt: &str, think: Think) -> Result<Vec<i32>> {
        if self.qwen_template() {
            return Ok(self.template_encode_chat_prompt(
                system.as_bytes(),
                prompt.as_bytes(),
                think,
            ));
        }
        if self.family == Family::Qwen4 {
            return Ok(self.qwen_encode_chat_prompt(system.as_bytes(), prompt.as_bytes(), think));
        }
        let mut out = Vec::new();
        self.chat_begin(&mut out);
        self.append_think_prefix(&mut out, think);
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
    fn glm_architectures_are_unsupported_here() {
        for arch in ["glm-dsa", "glm5-next"] {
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
        // No BOS; the end of sequence is <|im_end|>; no DeepSeek role tokens.
        assert_eq!((v.bos, v.eos), (-1, v.im_end));
        assert_eq!((v.system, v.user, v.assistant, v.dsml), (-1, -1, -1, -1));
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
        // DeepSeek spellings are plain text for Qwen.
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
        // Without the optional markers the rendered path leaves them as text.
        let bare = qwen_vocab(false);
        assert_eq!(
            bare.tokenize_rendered_chat("<tool_call>"),
            bare.tokenize_text("<tool_call>")
        );
    }

    #[test]
    fn qwen_text_uses_the_qwen_pretokenizer() {
        let v = qwen_vocab(true);
        // The space is mapped through the GPT-2 byte table (U+0120).
        let sp = v.bpe_lookup("\u{120}");
        assert_eq!(
            v.tokenize_text("a b"),
            vec![v.bpe_lookup("a"), sp, v.bpe_lookup("b")]
        );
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

    /// Markers plus every printable ASCII character, the space character,
    /// and a few raw tokens for `token_bytes` (including a literal `｜` token
    /// and a truncated multi-byte sequence). No merges.
    fn chat_vocab(family: Family) -> Vocab {
        let mut toks: Vec<Vec<u8>> = vec![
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
        for c in (33u8..=126).map(char::from) {
            toks.push(c.to_string().into_bytes());
        }
        toks.push("\u{120}".into());
        toks.push("a｜b".into());
        toks.push("\u{120}\u{121}".into());
        toks.push("日".into());
        toks.push(vec![b'a', 0xc4]);
        Vocab::from_parts(toks, &[], family).unwrap()
    }

    fn msg(v: &Vocab, history: &[i32], role: &str, content: &str) -> Vec<i32> {
        let mut out = history.to_vec();
        v.append_message(&mut out, role, content);
        out
    }

    fn t(v: &Vocab, s: &str) -> Vec<i32> {
        v.tokenize_text(s)
    }

    #[test]
    fn user_like_roles_push_user_then_content() {
        for family in [Family::DeepSeek4, Family::DeepSeek41] {
            let v = chat_vocab(family);
            let mut want = vec![v.user];
            want.extend(t(&v, "ab"));
            for role in ["user", "", "weird", "User", "systemx"] {
                assert_eq!(msg(&v, &[], role, "ab"), want, "role {role:?}");
            }
        }
    }

    #[test]
    fn system_and_developer_on_v4_have_no_marker() {
        let v = chat_vocab(Family::DeepSeek4);
        for role in ["system", "developer"] {
            assert_eq!(
                msg(&v, &[v.bos], role, "ab"),
                [vec![v.bos], t(&v, "ab")].concat()
            );
        }
    }

    #[test]
    fn v41_system_marker_cases() {
        let v = chat_vocab(Family::DeepSeek41);
        let ab = t(&v, "ab");
        for role in ["system", "developer"] {
            // Empty history and BOS only: no system token seen, push one.
            assert_eq!(
                msg(&v, &[], role, "ab"),
                [vec![v.system], ab.clone()].concat()
            );
            assert_eq!(
                msg(&v, &[v.bos], role, "ab"),
                [vec![v.bos, v.system], ab.clone()].concat()
            );
            // A system token already present and no user/assistant: none added.
            assert_eq!(
                msg(&v, &[v.bos, v.system], role, "ab"),
                [vec![v.bos, v.system], ab.clone()].concat()
            );
            // A user token: a role token is pushed.
            assert_eq!(
                msg(&v, &[v.bos, v.user], role, "ab"),
                [vec![v.bos, v.user, v.system], ab.clone()].concat()
            );
            // An assistant token likewise.
            assert_eq!(
                msg(&v, &[v.bos, v.assistant], role, "ab"),
                [vec![v.bos, v.assistant, v.system], ab.clone()].concat()
            );
            // The first user/assistant hit wins even after a system token.
            assert_eq!(
                msg(&v, &[v.bos, v.system, v.user], role, "ab"),
                [vec![v.bos, v.system, v.user, v.system], ab.clone()].concat()
            );
            // A system token after the user token does not suppress it.
            assert_eq!(
                msg(&v, &[v.user, v.system], role, "ab"),
                [vec![v.user, v.system, v.system], ab.clone()].concat()
            );
        }
    }

    #[test]
    fn two_system_messages_in_a_row_share_one_marker() {
        let v = chat_vocab(Family::DeepSeek41);
        let first = msg(&v, &[v.bos], "system", "a");
        let second = msg(&v, &first, "system", "b");
        assert_eq!(
            second,
            [vec![v.bos, v.system], t(&v, "a"), t(&v, "b")].concat()
        );
    }

    #[test]
    fn assistant_pushes_think_end_unless_content_starts_with_a_think_tag() {
        for family in [Family::DeepSeek4, Family::DeepSeek41] {
            let v = chat_vocab(family);
            let plain = msg(&v, &[], "assistant", "ab");
            assert_eq!(
                plain,
                [vec![v.assistant, v.think_end], t(&v, "ab")].concat()
            );
            // Startswith, not substring.
            let inner = msg(&v, &[], "assistant", "a<think>");
            assert_eq!(
                inner,
                [vec![v.assistant, v.think_end], t(&v, "a<think>")].concat()
            );
            let open = msg(&v, &[], "assistant", "<think>ab");
            assert_eq!(open[0], v.assistant);
            assert_ne!(open[1], v.think_end);
            assert_eq!(open[1..], t(&v, "<think>ab")[..]);
            let close = msg(&v, &[], "assistant", "</think>ab");
            assert_eq!(close[0], v.assistant);
            assert_eq!(close[1..], t(&v, "</think>ab")[..]);
            // Prefix of the tag is not the tag.
            let partial = msg(&v, &[], "assistant", "<thin");
            assert_eq!(partial[1], v.think_end);
            // Empty content: just the markers.
            assert_eq!(
                msg(&v, &[], "assistant", ""),
                vec![v.assistant, v.think_end]
            );
        }
    }

    fn tool_msg(v: &Vocab, parts: &[Vec<i32>]) -> Vec<i32> {
        let mut want = vec![v.user];
        want.extend(t(v, "<tool_result>"));
        for p in parts {
            want.extend(p);
        }
        want.extend(t(v, "</tool_result>"));
        want
    }

    #[test]
    fn tool_and_function_wrap_the_payload() {
        for family in [Family::DeepSeek4, Family::DeepSeek41] {
            let v = chat_vocab(family);
            for role in ["tool", "function"] {
                assert_eq!(msg(&v, &[], role, "ab"), tool_msg(&v, &[t(&v, "ab")]));
                assert_eq!(msg(&v, &[], role, ""), tool_msg(&v, &[]));
            }
        }
    }

    #[test]
    fn tool_payload_keeps_lt_and_amp_unless_they_start_an_escape() {
        let v = chat_vocab(Family::DeepSeek41);
        let got = msg(&v, &[], "tool", "a < b && c > d");
        assert_eq!(got, tool_msg(&v, &[t(&v, "a < b && c > d")]));
    }

    #[test]
    fn tool_payload_escapes_the_closing_sentinel() {
        let v = chat_vocab(Family::DeepSeek41);
        let lt = t(&v, "&lt;");
        let amp = t(&v, "&amp;");
        let cases: [(&str, Vec<Vec<i32>>); 5] = [
            ("</tool_result>", vec![lt.clone(), t(&v, "/tool_result>")]),
            (
                "x</tool_result>y",
                vec![t(&v, "x"), lt.clone(), t(&v, "/tool_result>y")],
            ),
            // `&lt;/tool_result>` collides with the escape: the & is escaped.
            (
                "&lt;/tool_result>",
                vec![amp.clone(), t(&v, "lt;/tool_result>")],
            ),
            (
                "&amp;lt;/tool_result>",
                vec![amp.clone(), t(&v, "amp;lt;/tool_result>")],
            ),
            // Not a collision: an ordinary entity.
            ("&lt;b>", vec![t(&v, "&lt;b>")]),
        ];
        for (content, parts) in cases {
            assert_eq!(
                msg(&v, &[], "tool", content),
                tool_msg(&v, &parts),
                "content {content:?}"
            );
        }
    }

    #[test]
    fn tool_payload_ending_exactly_at_an_escape() {
        let v = chat_vocab(Family::DeepSeek41);
        let got = msg(&v, &[], "tool", "ab</tool_result>");
        assert_eq!(
            got,
            tool_msg(&v, &[t(&v, "ab"), t(&v, "&lt;"), t(&v, "/tool_result>")])
        );
        // A bare prefix of the sentinel is plain data.
        let got = msg(&v, &[], "tool", "ab</tool_result");
        assert_eq!(got, tool_msg(&v, &[t(&v, "ab</tool_result")]));
        let got = msg(&v, &[], "tool", "&lt;/tool_result");
        assert_eq!(got, tool_msg(&v, &[t(&v, "&lt;/tool_result")]));
    }

    #[test]
    fn nul_truncates_content_and_role() {
        let v = chat_vocab(Family::DeepSeek41);
        assert_eq!(msg(&v, &[], "user", "a\0b"), msg(&v, &[], "user", "a"));
        assert_eq!(msg(&v, &[], "tool", "a\0b"), msg(&v, &[], "tool", "a"));
        assert_eq!(
            msg(&v, &[], "assistant", "\0<think>"),
            msg(&v, &[], "assistant", "")
        );
        // The role is a C string too: "tool\0x" is "tool", "\0tool" is "".
        assert_eq!(msg(&v, &[], "tool\0x", "a"), msg(&v, &[], "tool", "a"));
        assert_eq!(msg(&v, &[], "\0tool", "a"), msg(&v, &[], "", "a"));
    }

    #[test]
    fn assistant_prefix_for_every_think_variant() {
        for family in [Family::DeepSeek4, Family::DeepSeek41] {
            let v = chat_vocab(family);
            let cases = [
                (Think::None, v.think_end),
                (Think::High, v.think_start),
                (Think::Max, v.think_start),
                (Think::Low, v.think_start),
                (Think::Medium, v.think_start),
                (Think::Level(0), v.think_end),
                (Think::Level(1), v.think_start),
                (Think::Level(100), v.think_start),
                (Think::Level(101), v.think_end),
            ];
            for (think, marker) in cases {
                let mut out = vec![v.bos];
                v.append_assistant_prefix(&mut out, think);
                assert_eq!(out, vec![v.bos, v.assistant, marker], "{think:?}");
            }
        }
    }

    #[test]
    fn append_think_prefix_matches_the_private_push() {
        let v = chat_vocab(Family::DeepSeek41);
        let mut out = vec![v.bos];
        v.append_think_prefix(&mut out, Think::Level(7));
        let mut want = vec![v.bos, v.system];
        want.extend(t(
            &v,
            &reasoning_effort_text(Family::DeepSeek41, Think::Level(7)).unwrap(),
        ));
        assert_eq!(out, want);
        let mut none = vec![v.bos];
        v.append_think_prefix(&mut none, Think::None);
        assert_eq!(none, vec![v.bos]);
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
        let v = chat_vocab(Family::DeepSeek41);
        let id = |s: &str| v.bpe_lookup(s);
        assert_eq!(v.token_bytes(id("a")), b"a");
        assert_eq!(v.token_bytes(id("\u{120}")), b" ");
        // Two mapped characters: U+0120 -> 0x20, U+0121 -> 0x7f.
        assert_eq!(v.token_bytes(id("\u{120}\u{121}")), vec![0x20, 0x7f]);
        // A token with the literal fullwidth bar is returned verbatim.
        assert_eq!(v.token_bytes(id("a｜b")), "a｜b".as_bytes());
        assert_eq!(v.token_bytes(v.dsml), "｜DSML｜".as_bytes());
        assert_eq!(v.token_bytes(v.bos), "<｜begin▁of▁sentence｜>".as_bytes());
        // A character with no mapping is dropped.
        assert!(v.token_bytes(id("日")).is_empty());
        // A lead byte at the last position is the single byte (0xc4 is direct).
        let trunc = i32::try_from(v.n_vocab()).unwrap() - 1;
        assert_eq!(v.token_bytes(trunc), vec![b'a', 0xc4]);
        // Specials without the bar decode char by char: "<think>" is ASCII.
        assert_eq!(v.token_bytes(v.think_start), b"<think>");
    }

    #[test]
    fn token_bytes_out_of_range_is_empty() {
        let v = chat_vocab(Family::DeepSeek4);
        assert!(v.token_bytes(-1).is_empty());
        assert!(
            v.token_bytes(i32::try_from(v.n_vocab()).unwrap())
                .is_empty()
        );
        assert!(v.token_bytes(i32::MAX).is_empty());
    }
}
