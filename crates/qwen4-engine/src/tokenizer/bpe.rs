// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! GPT-2 style byte-level BPE, ported from `bpe_emit_piece`, `byte_encode` and
//! `gpt2_byte_to_codepoint` in `refs/ds4/ds4.c`.

use std::collections::HashMap;

/// Bytes the GPT-2 map leaves as themselves.
fn is_direct(b: u32) -> bool {
    matches!(b, 33..=126 | 161..=172 | 174..=255)
}

/// The GPT-2 byte to printable-character table: direct bytes map to
/// themselves, the rest to U+0100 upward in byte order.
#[must_use]
pub fn byte_chars() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut next = 256u32;
    for b in 0u32..256 {
        let cp = if is_direct(b) {
            b
        } else {
            let cp = next;
            next += 1;
            cp
        };
        // 0..=0x143 are all valid scalar values.
        table[b as usize] = char::from_u32(cp).unwrap_or('\u{fffd}');
    }
    table
}

/// The inverse of [`byte_chars`]: the byte a code point stands for, `None`
/// for a code point outside the map (`gpt2_codepoint_to_byte`).
#[must_use]
pub fn char_byte(cp: u32) -> Option<u8> {
    if is_direct(cp) {
        return u8::try_from(cp).ok();
    }
    let n = cp.checked_sub(256)?;
    (0u32..256)
        .filter(|&b| !is_direct(b))
        .nth(usize::try_from(n).ok()?)
        .and_then(|b| u8::try_from(b).ok())
}

/// A vocabulary with merge ranks, ready to turn one pre-tokenized piece into
/// token ids.
#[derive(Debug)]
pub struct Bpe {
    token_to_id: HashMap<Vec<u8>, i32>,
    merge_rank: HashMap<Vec<u8>, i32>,
    byte_char: [char; 256],
}

impl Bpe {
    /// Builds the lookup tables. A duplicate key keeps its last index, as
    /// `table_put` does in the C.
    ///
    /// # Panics
    /// If a table has more than `i32::MAX` entries.
    #[must_use]
    pub fn new(tokens: &[Vec<u8>], merges: &[Vec<u8>]) -> Self {
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.insert(t.clone(), i32::try_from(i).expect("vocabulary fits i32"));
        }
        let mut merge_rank = HashMap::with_capacity(merges.len());
        for (i, m) in merges.iter().enumerate() {
            merge_rank.insert(m.clone(), i32::try_from(i).expect("merge table fits i32"));
        }
        Self {
            token_to_id,
            merge_rank,
            byte_char: byte_chars(),
        }
    }

    /// The id of an exact vocabulary string.
    #[must_use]
    pub fn lookup(&self, text: &[u8]) -> Option<i32> {
        self.token_to_id.get(text).copied()
    }

    /// The GPT-2 byte-to-character spelling of `raw`: how a whole piece
    /// appears as a vocabulary entry.
    #[must_use]
    pub fn encode_bytes(&self, raw: &[u8]) -> Vec<u8> {
        raw.iter()
            .flat_map(|&b| {
                let mut buf = [0u8; 4];
                self.byte_char[usize::from(b)]
                    .encode_utf8(&mut buf)
                    .as_bytes()
                    .to_vec()
            })
            .collect()
    }

    /// Applies BPE to one pre-tokenized piece and appends the token ids.
    pub fn emit_piece(&self, raw: &[u8], out: &mut Vec<i32>) {
        let mut sym: Vec<Vec<u8>> = raw
            .iter()
            .map(|&b| {
                let mut buf = [0u8; 4];
                self.byte_char[usize::from(b)]
                    .encode_utf8(&mut buf)
                    .as_bytes()
                    .to_vec()
            })
            .collect();

        let mut key = Vec::new();
        loop {
            let mut best: Option<usize> = None;
            let mut best_rank = i32::MAX;
            for i in 0..sym.len().saturating_sub(1) {
                key.clear();
                key.extend_from_slice(&sym[i]);
                key.push(b' ');
                key.extend_from_slice(&sym[i + 1]);
                if let Some(&rank) = self.merge_rank.get(&key)
                    && rank >= 0
                    && rank < best_rank
                {
                    best_rank = rank;
                    best = Some(i);
                }
            }
            let Some(i) = best else { break };
            let right = sym.remove(i + 1);
            sym[i].extend_from_slice(&right);
        }

        for s in &sym {
            if let Some(&t) = self.token_to_id.get(s) {
                out.push(t);
            } else {
                for j in 0..s.len() {
                    if let Some(&t) = self.token_to_id.get(&s[j..=j]) {
                        out.push(t);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(items: &[&str]) -> Vec<Vec<u8>> {
        items.iter().map(|s| s.as_bytes().to_vec()).collect()
    }

    #[test]
    fn byte_map_matches_gpt2() {
        let m = byte_chars();
        assert_eq!(m[b'a' as usize], 'a');
        assert_eq!(m[b'!' as usize], '!');
        assert_eq!(m[0xa1], '\u{a1}');
        // The first unmapped byte (0x00) goes to U+0100, then 0x01 to U+0101.
        assert_eq!(m[0x00], '\u{100}');
        assert_eq!(m[0x01], '\u{101}');
        // Space (0x20) is the 33rd unmapped byte: 0..=32 are unmapped.
        assert_eq!(m[0x20], '\u{120}');
        // 0x7f..=0xa0 follow, then 0xad.
        assert_eq!(m[0x7f], '\u{121}');
        assert_eq!(m[0xad], '\u{143}');
    }

    #[test]
    fn char_byte_inverts_byte_chars() {
        for (b, c) in byte_chars().into_iter().enumerate() {
            assert_eq!(char_byte(u32::from(c)), u8::try_from(b).ok());
        }
        assert_eq!(char_byte(0x144), None);
        assert_eq!(char_byte(0x20), None);
        assert_eq!(char_byte(0x65e5), None);
        assert_eq!(char_byte(u32::MAX), None);
    }

    #[test]
    fn merges_by_lowest_rank_then_leftmost() {
        // "abab": merges "a b" (rank 0) twice -> "ab","ab", then "ab ab" (rank 1).
        let tokens = v(&["a", "b", "ab", "abab"]);
        let merges = v(&["a b", "ab ab"]);
        let bpe = Bpe::new(&tokens, &merges);
        let mut out = Vec::new();
        bpe.emit_piece(b"abab", &mut out);
        assert_eq!(out, vec![3]);
    }

    #[test]
    fn tie_goes_to_the_leftmost_pair() {
        // "aaa" with merge "a a": the leftmost pair merges first -> "aa","a".
        let tokens = v(&["a", "aa"]);
        let merges = v(&["a a"]);
        let bpe = Bpe::new(&tokens, &merges);
        let mut out = Vec::new();
        bpe.emit_piece(b"aaa", &mut out);
        assert_eq!(out, vec![1, 0]);
    }

    #[test]
    fn space_is_mapped_to_its_codepoint() {
        // A leading space encodes as U+0120, so the vocabulary entry for it
        // is that character, not an ASCII space.
        let sp = "\u{120}";
        let tokens = v(&[sp, "a", &format!("{sp}a")]);
        let merges = v(&[&format!("{sp} a")]);
        let bpe = Bpe::new(&tokens, &merges);
        let mut out = Vec::new();
        bpe.emit_piece(b" a", &mut out);
        assert_eq!(out, vec![2]);
    }

    #[test]
    fn unknown_symbol_falls_back_to_single_bytes_that_exist() {
        // "é" is bytes C3 A9, encoded as two mapped chars; neither the pair
        // nor the merged symbol is in the vocabulary, but one of the two
        // bytes of the merged text is: the C emits only the ones found.
        let m = byte_chars();
        let c3 = m[0xc3].to_string();
        let tokens = v(&[&c3]);
        let bpe = Bpe::new(&tokens, &[]);
        let mut out = Vec::new();
        bpe.emit_piece("é".as_bytes(), &mut out);
        // Each mapped char is its own symbol (no merges); the C3 symbol is a
        // vocabulary token, the A9 symbol is not and has no byte fallback hit.
        assert_eq!(out, vec![0]);
    }

    #[test]
    fn duplicate_vocab_entries_keep_the_last() {
        let tokens = v(&["x", "y", "x"]);
        let bpe = Bpe::new(&tokens, &[]);
        assert_eq!(bpe.lookup(b"x"), Some(2));
    }
}
