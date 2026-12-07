// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The Qwen pre-tokenizer: `bpe_tokenize_text_qwen35` in `ds4.c`, the
//! ordered alternation
//!
//! ```text
//! (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N} |
//!  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
//! ```
//!
//! with the codepoint classes of [`super::qwen_unicode`]. The GGUF labels its
//! pre-tokenizer `qwen4`; the C ignores the label and runs these rules.

use super::qwen_unicode::{self, LETTER, MARK, NUMBER, SPACE};

/// `utf8_len_from_first_byte`: 1 for ASCII and for any byte that cannot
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

/// `ascii_tolower_cp`.
fn ascii_lower(cp: u32) -> u32 {
    if (u32::from(b'A')..=u32::from(b'Z')).contains(&cp) {
        cp + 32
    } else {
        cp
    }
}

fn is(cp: u32, c: u8) -> bool {
    cp == u32::from(c)
}

/// Splits `text` into the pieces BPE runs over, in order. The text is a C
/// string: it ends at the first NUL. The pieces concatenate to that prefix.
#[must_use]
pub fn split(text: &[u8]) -> Vec<&[u8]> {
    let text = text.split(|&c| c == 0).next().unwrap_or(&[]);
    let len = text.len();
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < len {
        let start = pos;
        pos = piece_end(text, pos);
        out.push(&text[start..pos]);
    }
    out
}

/// The end of the piece starting at `pos`, following the C's branch order.
fn piece_end(text: &[u8], pos: usize) -> usize {
    let len = text.len();
    let cur = char_at(text, pos);

    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if is(cur.cp, b'\'') && cur.next < len {
        let n1 = char_at(text, cur.next);
        let c1 = ascii_lower(n1.cp);
        if b"stmd".iter().any(|&c| is(c1, c)) {
            return n1.next;
        }
        if n1.valid && n1.next < len {
            let n2 = char_at(text, n1.next);
            let c2 = ascii_lower(n2.cp);
            if (is(c1, b'r') && is(c2, b'e'))
                || (is(c1, b'v') && is(c2, b'e'))
                || (is(c1, b'l') && is(c2, b'l'))
            {
                return n2.next;
            }
        }
    }

    // An optional non-letter prefix, then a run of letters and marks.
    let run = if cur.letter_or_mark() {
        Some(cur.next)
    } else if !cur.is_newline() && !cur.number() {
        let n1 = char_at(text, cur.next);
        (n1.valid && n1.letter_or_mark()).then_some(n1.next)
    } else {
        None
    };
    if let Some(mut p) = run {
        while p < len {
            let scan = char_at(text, p);
            if !scan.letter_or_mark() {
                break;
            }
            p = scan.next;
        }
        return p;
    }

    // \p{N}: one character.
    if cur.number() {
        return cur.next;
    }

    // ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
    let (punct, punct_pos) = if is(cur.cp, b' ') {
        (char_at(text, cur.next), cur.next)
    } else {
        (cur, pos)
    };
    if punct.valid && !punct.space() && !punct.letter() && !punct.mark() && !punct.number() {
        let mut p = punct_pos;
        while p < len {
            let scan = char_at(text, p);
            if scan.space() || scan.letter() || scan.mark() || scan.number() {
                break;
            }
            p = scan.next;
        }
        while p < len {
            let scan = char_at(text, p);
            if !scan.is_newline() {
                break;
            }
            p = scan.next;
        }
        return p;
    }

    // `\s*[\r\n]+ | \s+(?!\S) | \s+`: up to the last newline in the run;
    // else a run that more text follows gives its last space to that text.
    if cur.space() {
        let mut p = pos;
        let mut last_newline_end = None;
        let mut last_ws_start = pos;
        let mut nspace = 0;
        while p < len {
            let scan = char_at(text, p);
            if !scan.space() {
                break;
            }
            last_ws_start = p;
            if scan.is_newline() {
                last_newline_end = Some(scan.next);
            }
            p = scan.next;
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
    use super::*;

    fn s(text: &[u8]) -> Vec<&[u8]> {
        split(text)
    }

    #[test]
    fn tables_are_sorted_and_disjoint() {
        for table in [LETTER, MARK, NUMBER, SPACE] {
            for &(lo, hi) in table {
                assert!(lo <= hi);
            }
            for w in table.windows(2) {
                assert!(w[0].1 < w[1].0, "{w:?}");
            }
        }
    }

    #[test]
    fn class_spot_checks() {
        assert!(qwen_unicode::has(LETTER, 'A' as u32));
        assert!(qwen_unicode::has(MARK, 0x301));
        assert!(qwen_unicode::has(NUMBER, 0x663));
        assert!(qwen_unicode::has(SPACE, 0x3000));
        assert!(!qwen_unicode::has(LETTER, '1' as u32));
        assert!(!qwen_unicode::has(SPACE, 'x' as u32));
    }

    #[test]
    fn contractions_are_their_own_pieces() {
        // The contraction branch; "It" comes from the letter-run branch.
        assert_eq!(s(b"It's"), [&b"It"[..], b"'s"]);
        // Case-insensitive two-letter forms.
        assert_eq!(s(b"x'RE"), [&b"x"[..], b"'RE"]);
        // A lone apostrophe at the end is punctuation.
        assert_eq!(s(b"x'"), [&b"x"[..], b"'"]);
    }

    #[test]
    fn a_space_prefixes_the_following_word() {
        assert_eq!(s(b" hello world"), [&b" hello"[..], b" world"]);
    }

    #[test]
    fn numbers_are_one_character_each() {
        assert_eq!(s(b"123"), [&b"1"[..], b"2", b"3"]);
    }

    #[test]
    fn punctuation_keeps_its_trailing_newlines() {
        assert_eq!(s(b"a>;\n\nb"), [&b"a"[..], b">;\n\n", b"b"]);
    }

    #[test]
    fn whitespace_runs() {
        // `\s*[\r\n]+` ends at the last newline; then `\s+(?!\S)` leaves the
        // last space to the word that follows.
        assert_eq!(s(b"  \n  x"), [&b"  \n"[..], b" ", b" x"]);
        // Trailing spaces with nothing after them stay one piece.
        assert_eq!(s(b"a   "), [&b"a"[..], b"   "]);
    }

    #[test]
    fn a_combining_mark_joins_its_letter() {
        assert_eq!(s("e\u{301}".as_bytes()), ["e\u{301}".as_bytes()]);
    }

    #[test]
    fn invalid_bytes_follow_utf8_peek_one() {
        // 0xff cannot lead a sequence: it is read as U+00FF, a letter, so it
        // joins the run. A lead byte cut short at the end is read the same
        // way (0xc3 is U+00C3, a letter).
        assert_eq!(s(b"a\xffb"), [&b"a\xffb"[..]]);
        assert_eq!(s(b"x \xc3"), [&b"x"[..], b" \xc3"]);
    }

    #[test]
    fn nul_ends_the_text() {
        assert_eq!(s(b"ab\0cd"), [&b"ab"[..]]);
        assert!(s(b"\0ab").is_empty());
        assert!(s(b"").is_empty());
    }
}
