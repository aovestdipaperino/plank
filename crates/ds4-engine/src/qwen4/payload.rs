// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The Qwen4 session snapshot: the C payload layout
//! (`qwen4_session_save_payload`, ds4.c 68ba9aa5 ~63965) followed by a
//! plank trailer that carries the span list. No C reads these blobs any
//! more, so C compatibility is not required; the layout keeps the format
//! documented. The GDN state and conv history are written in the CPU
//! session's own order (`GdnState`), which need not match the C GPU's.
//!
//! ```text
//! header   13 x u32   (`header`)
//! tokens   rows x u32
//! logits   n_vocab x f32
//! body     `body_bytes(rows)`
//! trailer  TRAILER_MAGIC, TRAILER_VERSION, span count, span lengths (u32)
//! ```

use crate::error::{Error, Result};
use crate::session::{PAYLOAD_HEADER_WORDS, PAYLOAD_MAGIC, PAYLOAD_VERSION};

/// `DS4_QWEN4_PAYLOAD_TAG`: the family tag in header word 12.
pub const PAYLOAD_TAG: u32 = 0x5157_3802;
/// `"QW4X"` read as a little-endian u32.
pub const TRAILER_MAGIC: u32 = 0x5834_5751;
/// The trailer's version.
pub const TRAILER_VERSION: u32 = 1;

/// `DS4_MAX_PLE_NGRAM`: previous-token words the payload carries.
pub const PLE_PREV_WORDS: usize = 8;

/// The A3B shape the header pins.
pub const HC_DIM: u32 = 8192;
pub const N_LAYER: u32 = 41;
pub const HEAD_DIM: u32 = 256;
pub const IDX_HEAD_DIM: u32 = 128;
pub const N_VOCAB: u32 = 248_320;

/// GDN layers and attention layers among the 40 trunk layers (the MTP block
/// 40 is an attention layer written with 0 rows).
const N_GDN: usize = 30;
const N_ATTN: usize = 10;
/// One GDN state (32 x 128 x 128 f32) and conv history (3 x 8192 f32).
const GDN_BYTES: usize = (32 * 128 * 128 + 3 * 8192) * 4;
/// Per position per attention layer: K and V f16 (2 x 512 x 2), the raw key
/// f32 (128 x 4).
const ATTN_ROW_BYTES: usize = 2 * 512 * 2 + 128 * 4;
/// One block key f16 (128 x 2), per 4 positions.
const BLOCK_KEY_BYTES: usize = 128 * 2;
/// The PLE history (3 x 3 x 8192 f32).
const PLE_HIST_BYTES: usize = 9 * 8192 * 4;

/// Header words in the C's order (`qwen4_session_save_payload`): MAGIC,
/// VERSION, `ctx_size`, `prefill_cap`, `ctx_cap`, `ctx_cap`, `hc_dim`
/// (8192), rows, `n_layer` (41), `head_dim` (256), `idx_head_dim` (128),
/// `n_vocab` (248320), [`PAYLOAD_TAG`].
#[must_use]
pub fn header(ctx: u32, prefill_cap: u32, rows: u32) -> [u32; PAYLOAD_HEADER_WORDS] {
    [
        PAYLOAD_MAGIC,
        PAYLOAD_VERSION,
        ctx,
        prefill_cap,
        ctx,
        ctx,
        HC_DIM,
        rows,
        N_LAYER,
        HEAD_DIM,
        IDX_HEAD_DIM,
        N_VOCAB,
        PAYLOAD_TAG,
    ]
}

/// Body bytes after the header, tokens and logits, as the C writes them:
/// `mtp_rows` (0); per layer 0..41 a GDN layer's state and conv history, or
/// an attention layer's (the MTP block 40 included, with 0 rows) K f16
/// `[rows][512]`, V f16 `[rows][512]`, raw keys f32 `[rows][128]`, block
/// keys f16 `[rows / 4][128]`; the PLE history; 8 previous-token words;
/// `mrope_delta`; `pos3` `[rows][4]` u32 (the 4th word 0).
#[must_use]
pub fn body_bytes(rows: usize) -> usize {
    4 + N_GDN * GDN_BYTES
        + N_ATTN * (rows * ATTN_ROW_BYTES + rows / 4 * BLOCK_KEY_BYTES)
        + PLE_HIST_BYTES
        + PLE_PREV_WORDS * 4
        + 4
        + rows * 16
}

/// The trailer for `spans`.
///
/// # Panics
/// If there are more than `u32::MAX` spans.
#[must_use]
pub fn trailer(spans: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + 4 * spans.len());
    let count = u32::try_from(spans.len()).expect("span count fits u32");
    for w in [TRAILER_MAGIC, TRAILER_VERSION, count] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    for &s in spans {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Parses a whole trailer (nothing may follow it).
///
/// # Errors
/// Another magic or version, or a length that does not match the count.
pub fn parse_trailer(b: &[u8]) -> Result<Vec<u32>> {
    let mut r = Reader::new(b);
    if r.u32()? != TRAILER_MAGIC {
        return Err(bad("trailer magic"));
    }
    if r.u32()? != TRAILER_VERSION {
        return Err(bad("trailer version"));
    }
    let n = r.u32()? as usize;
    if r.remaining() != n * 4 {
        return Err(bad("trailer length"));
    }
    (0..n).map(|_| r.u32()).collect()
}

fn bad(what: &str) -> Error {
    Error::Format(format!("qwen4 snapshot: bad {what}"))
}

/// A little-endian cursor over a payload.
#[derive(Debug)]
pub struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    #[must_use]
    pub fn new(b: &'a [u8]) -> Self {
        Self { b, at: 0 }
    }

    /// Bytes not yet read.
    #[must_use]
    pub fn remaining(&self) -> usize {
        self.b.len() - self.at
    }

    /// The next `n` bytes.
    ///
    /// # Errors
    /// Fewer than `n` bytes left.
    pub fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.remaining() < n {
            return Err(Error::Format("qwen4 snapshot: truncated".into()));
        }
        let s = &self.b[self.at..self.at + n];
        self.at += n;
        Ok(s)
    }

    /// The next u32.
    ///
    /// # Errors
    /// Fewer than 4 bytes left.
    pub fn u32(&mut self) -> Result<u32> {
        let b = self.bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// The next `n` f32 values.
    ///
    /// # Errors
    /// Fewer than `4 * n` bytes left.
    pub fn f32s(&mut self, n: usize) -> Result<Vec<f32>> {
        let b = self.bytes(4 * n)?;
        Ok(b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    /// The next `n` u16 values.
    ///
    /// # Errors
    /// Fewer than `2 * n` bytes left.
    pub fn u16s(&mut self, n: usize) -> Result<Vec<u16>> {
        let b = self.bytes(2 * n)?;
        Ok(b.as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect())
    }
}

/// Appends `v` as little-endian f32.
pub fn put_f32s(out: &mut Vec<u8>, v: &[f32]) {
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

/// Appends `v` as little-endian u16.
pub fn put_u16s(out: &mut Vec<u8>, v: &[u16]) {
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

/// Appends `w` as a little-endian u32.
pub fn put_u32(out: &mut Vec<u8>, w: u32) {
    out.extend_from_slice(&w.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn body_bytes_term_by_term() {
        let gdn = 30 * ((32 * 128 * 128) * 4 + (3 * 8192) * 4);
        let fixed = 4 + gdn + 9 * 8192 * 4 + 8 * 4 + 4;
        assert_eq!(body_bytes(0), fixed);
        // 8 rows: per attention layer K + V f16, raw keys f32, 2 block keys.
        let attn8 = 10 * (8 * 512 * 2 + 8 * 512 * 2 + 8 * 128 * 4 + 2 * 128 * 2);
        assert_eq!(body_bytes(8), fixed + attn8 + 8 * 16);
        assert_eq!(body_bytes(8) - body_bytes(0), 8 * (26_240 + 16));
    }

    #[test]
    fn header_word_order() {
        let h = header(4096, 0, 40);
        assert_eq!(
            h,
            [
                0x3456_5344,
                2,
                4096,
                0,
                4096,
                4096,
                8192,
                40,
                41,
                256,
                128,
                248_320,
                0x5157_3802
            ]
        );
        assert_eq!(TRAILER_MAGIC.to_le_bytes(), *b"QW4X");
    }

    #[test]
    fn trailer_round_trip() {
        for spans in [vec![], vec![13, 27], vec![1, 1, 2048, 152]] {
            let t = trailer(&spans);
            assert_eq!(t.len(), 12 + 4 * spans.len());
            assert_eq!(parse_trailer(&t).unwrap(), spans);
        }
        let mut t = trailer(&[3]);
        t.push(0);
        assert!(parse_trailer(&t).is_err(), "extra byte");
        assert!(parse_trailer(&trailer(&[3])[..15]).is_err(), "short");
        assert!(parse_trailer(&[]).is_err(), "missing");
    }
}
