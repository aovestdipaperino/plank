// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The `JoyAI` pre-tokenizer `DeepSeek` V4 uses ahead of BPE: a hand-written
//! stand-in for its regex, ported branch for branch from `bpe_tokenize_text`
//! in `refs/ds4/ds4.c`. It works on bytes, because the C does.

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

/// Position after the (possibly truncated) character at `pos`.
fn next_char(s: &[u8], pos: usize) -> usize {
    let mut n = utf8_len(s[pos]);
    if pos + n > s.len() {
        n = 1;
    }
    pos + n
}

fn alpha(c: u8) -> bool {
    c.is_ascii_alphabetic()
}

fn digit(c: u8) -> bool {
    c.is_ascii_digit()
}

/// `isspace` in the C locale: space, \t, \n, \v, \f, \r.
fn space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

fn newline(c: u8) -> bool {
    c == b'\n' || c == b'\r'
}

fn punct_symbol(c: u8) -> bool {
    matches!(c, b'!'..=b'/' | b':'..=b'@' | b'['..=b'`' | b'{'..=b'~')
}

/// The code point at `pos`, decoded as the C does (no validation of
/// continuation bytes).
fn peek(s: &[u8], pos: usize) -> u32 {
    let c0 = s[pos];
    let mut n = utf8_len(c0);
    if pos + n > s.len() {
        n = 1;
    }
    let cont = |i: usize| u32::from(s[pos + i] & 0x3f);
    match n {
        1 => u32::from(c0),
        2 => (u32::from(c0 & 0x1f) << 6) | cont(1),
        3 => (u32::from(c0 & 0x0f) << 12) | (cont(1) << 6) | cont(2),
        _ => (u32::from(c0 & 0x07) << 18) | (cont(1) << 12) | (cont(2) << 6) | cont(3),
    }
}

fn cjk_at(s: &[u8], pos: usize) -> bool {
    if s[pos] < 128 {
        return false;
    }
    matches!(peek(s, pos), 0x4e00..=0x9fa5 | 0x3040..=0x309f | 0x30a0..=0x30ff)
}

/// ASCII letters, and every non-ASCII byte sequence (the C's deliberate
/// simplification of the `JoyAI` letter class).
fn letter_like_at(s: &[u8], pos: usize) -> bool {
    let c = s[pos];
    c >= 128 || alpha(c)
}

fn consume_letters(s: &[u8], mut pos: usize) -> usize {
    while pos < s.len() && letter_like_at(s, pos) {
        pos = next_char(s, pos);
    }
    pos
}

/// Splits `text` into the pieces BPE runs on, as byte ranges.
#[must_use]
pub fn split(text: &[u8]) -> Vec<(usize, usize)> {
    let len = text.len();
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < len {
        let start = pos;
        let c = text[pos];

        if digit(c) {
            let mut n = 0;
            while pos < len && digit(text[pos]) && n < 3 {
                pos += 1;
                n += 1;
            }
        } else if cjk_at(text, pos) {
            loop {
                pos = next_char(text, pos);
                if !(pos < len && cjk_at(text, pos)) {
                    break;
                }
            }
        } else if punct_symbol(c) && pos + 1 < len && alpha(text[pos + 1]) {
            pos += 1;
            while pos < len && alpha(text[pos]) {
                pos += 1;
            }
        } else if letter_like_at(text, pos) {
            pos = consume_letters(text, pos);
        } else if !newline(c) && !punct_symbol(c) && pos + 1 < len && letter_like_at(text, pos + 1)
        {
            pos += 1;
            pos = consume_letters(text, pos);
        } else if c == b' ' && pos + 1 < len && punct_symbol(text[pos + 1]) {
            pos += 1;
            while pos < len && punct_symbol(text[pos]) {
                pos += 1;
            }
            while pos < len && newline(text[pos]) {
                pos += 1;
            }
        } else if punct_symbol(c) {
            while pos < len && punct_symbol(text[pos]) {
                pos += 1;
            }
            while pos < len && newline(text[pos]) {
                pos += 1;
            }
        } else if space(c) {
            let mut p = pos;
            let mut last_newline_end = 0;
            while p < len && space(text[p]) {
                let sc = text[p];
                p += 1;
                if newline(sc) {
                    last_newline_end = p;
                }
            }
            if last_newline_end != 0 {
                pos = last_newline_end;
            } else if p < len && p > pos + 1 && (letter_like_at(text, p) || punct_symbol(text[p])) {
                // A single leading space joins the next word or punctuation:
                // "    int" is "   " then " int".
                pos = p - 1;
            } else {
                pos = p;
            }
        } else {
            pos = next_char(text, pos);
        }

        if pos == start {
            pos = next_char(text, pos);
        }
        out.push((start, pos));
    }
    out
}
#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(text: &str) -> Vec<&str> {
        split(text.as_bytes())
            .into_iter()
            .map(|(a, b)| &text[a..b])
            .collect()
    }

    #[test]
    fn ranges_cover_the_input_exactly() {
        let text = "Hello, wörld! 12345 日本語\n\n  x";
        let r = split(text.as_bytes());
        let mut at = 0;
        for (a, b) in r {
            assert_eq!(a, at);
            assert!(b > a);
            at = b;
        }
        assert_eq!(at, text.len());
    }

    #[test]
    fn digits_come_in_groups_of_at_most_three() {
        assert_eq!(pieces("12345"), vec!["123", "45"]);
    }

    #[test]
    fn a_leading_space_joins_the_following_word() {
        // Rule 5: a non-newline, non-punct char followed by a letter.
        assert_eq!(pieces("a bc"), vec!["a", " bc"]);
    }

    #[test]
    fn punctuation_then_letters_is_one_piece() {
        // Rule 3: punct followed by an ASCII letter.
        assert_eq!(pieces("-abc"), vec!["-abc"]);
    }

    #[test]
    fn punctuation_runs_absorb_trailing_newlines() {
        // Rule 7: a punct run, then any newlines.
        assert_eq!(pieces("((\n\nx"), vec!["((\n\n", "x"]);
    }

    #[test]
    fn space_before_punct_takes_the_whole_run() {
        // Rule 6: a space followed by punct.
        assert_eq!(pieces("a ,,\nb"), vec!["a", " ,,\n", "b"]);
    }

    #[test]
    fn whitespace_run_ending_in_newline_stops_at_the_last_newline() {
        // Rule 8: stop after the last newline of the run.
        assert_eq!(pieces("x  \n  y"), vec!["x", "  \n", " ", " y"]);
    }

    #[test]
    fn a_single_leading_space_is_left_for_the_next_word() {
        // The comment in the C: "    int" -> "   " then " int".
        assert_eq!(pieces("    int"), vec!["   ", " int"]);
    }

    #[test]
    fn cjk_runs_are_isolated() {
        // CJK is isolated only at the start of a piece: the C's letter rule
        // runs before and swallows every non-ASCII char after a letter.
        assert_eq!(pieces("日本語cd"), vec!["日本語", "cd"]);
        assert_eq!(pieces("ab日本語cd"), vec!["ab日本語cd"]);
    }

    #[test]
    fn non_ascii_non_cjk_counts_as_letters() {
        assert_eq!(pieces("perché sì"), vec!["perché", " sì"]);
    }

    #[test]
    fn truncated_utf8_advances_one_byte() {
        // A lone lead byte at the end must not loop or panic.
        let r = split(&[b'1', 0xe3]);
        assert_eq!(r.last().copied(), Some((1, 2)));
        // After a letter the lone byte is consumed by the letter run.
        assert_eq!(split(&[b'a', 0xe3]), vec![(0, 2)]);
    }
}
