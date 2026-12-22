// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The `tekken-num3` pre-tokenizer (`NemoChonk`), from llama.cpp
//! `LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3` in `src/llama-vocab.cpp`, the ordered
//! alternation
//!
//! ```text
//! [^\r\n\p{L}\p{N}]?[^a-z]*[^A-Z]+ | [^\r\n\p{L}\p{N}]?[^a-z]+[^A-Z]* |
//! \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2} |
//!  ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
//! ```
//!
//! where each `[^a-z]` / `[^A-Z]` in a word is also restricted to letters and
//! marks, so only the ASCII letters have a case. Digits group in threes from
//! the right.

use super::qwen_unicode::{self, LETTER, MARK, NUMBER, SPACE};

/// Same helpers as `pretok_qwen` (private there, copied so Qwen stays untouched): `utf8_len_from_first_byte`: 1 for ASCII and for any byte that cannot
/// lead a sequence.
fn utf8_len(c: u8) -> usize {
    if c < 0x80 {
        1
    } else if c & 0xe0 == 0xc0 {
        2
    } else if c & 0xf0 == 0xe0 {
        3
    } else if c & 0xf8 == 0xf0 {
        4
    } else {
        1
    }
}

/// `utf8_peek_one`: the codepoint at `pos` and where the next one starts. A
/// sequence cut short by the end of the text is the single lead byte, read
/// as a codepoint (so `0xff` is U+00FF, a letter); continuation bytes are not
/// validated.
fn peek(s: &[u8], pos: usize) -> (u32, usize) {
    let c0 = s[pos];
    let mut n = utf8_len(c0);
    if pos + n > s.len() {
        n = 1;
    }
    let cont = |i: usize| u32::from(s[pos + i] & 0x3f);
    let cp = match n {
        1 => u32::from(c0),
        2 => (u32::from(c0 & 0x1f) << 6) | cont(1),
        3 => (u32::from(c0 & 0x0f) << 12) | (cont(1) << 6) | cont(2),
        _ => (u32::from(c0 & 0x07) << 18) | (cont(1) << 12) | (cont(2) << 6) | cont(3),
    };
    (cp, pos + n)
}

/// `qwen4_char_info`: one character; its classes are looked up on demand.
/// Past the end of the text it is invalid with codepoint 0, which is in no
/// class.
#[derive(Clone, Copy, Default)]
struct CharInfo {
    cp: u32,
    next: usize,
    valid: bool,
}

impl CharInfo {
    fn letter(self) -> bool {
        qwen_unicode::has(LETTER, self.cp)
    }

    fn mark(self) -> bool {
        qwen_unicode::has(MARK, self.cp)
    }

    fn number(self) -> bool {
        qwen_unicode::has(NUMBER, self.cp)
    }

    fn space(self) -> bool {
        qwen_unicode::has(SPACE, self.cp)
    }

    fn letter_or_mark(self) -> bool {
        self.letter() || self.mark()
    }

    fn is_newline(self) -> bool {
        self.cp == u32::from(b'\r') || self.cp == u32::from(b'\n')
    }
}

/// `qwen4_char_at`.
fn char_at(s: &[u8], pos: usize) -> CharInfo {
    if pos >= s.len() {
        return CharInfo::default();
    }
    let (cp, next) = peek(s, pos);
    CharInfo {
        cp,
        next,
        valid: true,
    }
}

/// One character of a letter/mark run, with its end offset.
#[derive(Clone, Copy)]
struct RunChar {
    upper: bool,
    lower: bool,
    end: usize,
}

/// The maximal run of letters and marks starting at `start`.
fn word_run(text: &[u8], start: usize) -> Vec<RunChar> {
    let mut run = Vec::new();
    let mut p = start;
    while p < text.len() {
        let c = char_at(text, p);
        if !c.letter_or_mark() {
            break;
        }
        run.push(RunChar {
            upper: (u32::from(b'A')..=u32::from(b'Z')).contains(&c.cp),
            lower: (u32::from(b'a')..=u32::from(b'z')).contains(&c.cp),
            end: c.next,
        });
        p = c.next;
    }
    run
}

/// Rule 1, `[^a-z]*[^A-Z]+` over a run, with backtracking: the end offset.
fn word_rule1(run: &[RunChar]) -> Option<usize> {
    let lead = run.iter().take_while(|c| !c.lower).count();
    for i in (0..=lead).rev() {
        let j = i + run[i..].iter().take_while(|c| !c.upper).count();
        if j > i {
            return Some(run[j - 1].end);
        }
    }
    None
}

/// Rule 2, `[^a-z]+[^A-Z]*` over a run: the end offset.
fn word_rule2(run: &[RunChar]) -> Option<usize> {
    let lead = run.iter().take_while(|c| !c.lower).count();
    if lead == 0 {
        return None;
    }
    let j = lead + run[lead..].iter().take_while(|c| !c.upper).count();
    Some(run[j - 1].end)
}

/// Splits `text` into the pieces BPE runs over, in order. The text is a C
/// string: it ends at the first NUL. The pieces concatenate to that prefix.
#[must_use]
pub fn split(text: &[u8]) -> Vec<&[u8]> {
    let text = text.split(|&c| c == 0).next().unwrap_or(&[]);
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < text.len() {
        let start = pos;
        pos = piece_end(text, pos);
        out.push(&text[start..pos]);
    }
    out
}

/// The end of the piece starting at `pos`: the first alternative that matches.
fn piece_end(text: &[u8], pos: usize) -> usize {
    let len = text.len();
    let cur = char_at(text, pos);

    // Words: the optional prefix is tried first, then dropped. The prefix is
    // any character but CR, LF, a letter or a number (a mark qualifies).
    let mut starts = Vec::with_capacity(2);
    if !cur.is_newline() && !cur.letter() && !cur.number() {
        starts.push(cur.next);
    }
    starts.push(pos);
    let runs: Vec<(usize, Vec<RunChar>)> =
        starts.into_iter().map(|s| (s, word_run(text, s))).collect();
    for (_, run) in &runs {
        if let Some(end) = word_rule1(run) {
            return end;
        }
    }
    for (_, run) in &runs {
        if let Some(end) = word_rule2(run) {
            return end;
        }
    }

    // `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`: right-aligned groups of three.
    // (`\p{N}{1,2}` can never be reached after it.)
    if cur.number() {
        let mut digits = 0;
        let mut p = pos;
        while p < len {
            let c = char_at(text, p);
            if !c.number() {
                break;
            }
            digits += 1;
            p = c.next;
        }
        let take = if digits % 3 == 0 { 3 } else { digits % 3 };
        let mut end = pos;
        for _ in 0..take {
            end = char_at(text, end).next;
        }
        return end;
    }

    // ` ?[^\s\p{L}\p{N}]+[\r\n/]*` (marks count as punctuation here).
    let (punct, punct_pos) = if cur.cp == u32::from(b' ') {
        (char_at(text, cur.next), cur.next)
    } else {
        (cur, pos)
    };
    if punct.valid && !punct.space() && !punct.letter() && !punct.number() {
        let mut p = punct_pos;
        while p < len {
            let c = char_at(text, p);
            if c.space() || c.letter() || c.number() {
                break;
            }
            p = c.next;
        }
        while p < len {
            let c = char_at(text, p);
            if !(c.is_newline() || c.cp == u32::from(b'/')) {
                break;
            }
            p = c.next;
        }
        return p;
    }

    // `\s*[\r\n]+ | \s+(?!\S) | \s+`: up to the last newline in the run; else
    // a run that more text follows gives its last space to that text.
    if cur.space() {
        let mut p = pos;
        let mut last_newline_end = None;
        let mut last_ws_start = pos;
        let mut nspace = 0;
        while p < len {
            let c = char_at(text, p);
            if !c.space() {
                break;
            }
            last_ws_start = p;
            if c.is_newline() {
                last_newline_end = Some(c.next);
            }
            p = c.next;
            nspace += 1;
        }
        return match last_newline_end {
            Some(end) => end,
            None if nspace > 1 && p < len => last_ws_start,
            None => p,
        };
    }

    cur.next
}

#[cfg(test)]
mod tests {
    use super::split;

    fn s(text: &str) -> Vec<&str> {
        split(text.as_bytes())
            .into_iter()
            .map(|p| std::str::from_utf8(p).expect("utf8"))
            .collect()
    }

    #[test]
    fn case_runs_follow_the_two_word_rules() {
        // rule 1 backtracks: [^a-z]* = "HTTPS", [^A-Z]+ = "erver"
        assert_eq!(s("HTTPServer parseJSON"), ["HTTPServer", " parse", "JSON"]);
    }

    #[test]
    fn numbers_group_in_threes_from_the_right() {
        assert_eq!(s("1234567"), ["1", "234", "567"]);
        assert_eq!(s("x 12"), ["x", " ", "12"]);
    }

    #[test]
    fn punctuation_keeps_one_leading_space_and_trailing_newlines() {
        assert_eq!(s("a, b"), ["a", ",", " b"]);
        assert_eq!(s("// x"), ["//", " x"]);
        assert_eq!(s("fn():\n"), ["fn", "():\n"]);
    }

    #[test]
    fn whitespace_runs() {
        assert_eq!(s("a  \n\nb"), ["a", "  \n\n", "b"]);
        assert_eq!(s("a   b"), ["a", "  ", " b"]);
    }

    #[test]
    fn non_ascii_letters_have_no_case() {
        assert_eq!(s("émigré Ünïcödé"), ["émigré", " Ünïcödé"]);
    }

    #[test]
    fn digits_next_to_letters() {
        assert_eq!(s("abc123def"), ["abc", "123", "def"]);
    }

    #[test]
    fn crlf_stays_with_its_run() {
        assert_eq!(s("a\r\nb"), ["a", "\r\n", "b"]);
        assert_eq!(s("x;\r\n"), ["x", ";\r\n"]);
    }
}
