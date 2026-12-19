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
//! header   13 x u32   (`header`; `header_for` another family's `Shape`)
//! tokens   rows x u32
//! logits   n_vocab x f32   (the shape's n_vocab)
//! body     `body_bytes(rows)`
//! trailer  TRAILER_MAGIC, TRAILER_VERSION (2), span count, span lengths (u32),
//!          variant byte length (u32), variant UTF-8 bytes
//! ```

use crate::error::{Error, Result};

/// `DS4_SESSION_PAYLOAD_MAGIC`: `"DSV4"` read as a little-endian `u32`.
pub const PAYLOAD_MAGIC: u32 = 0x3456_5344;
/// `DS4_SESSION_PAYLOAD_VERSION`.
pub const PAYLOAD_VERSION: u32 = 2;
/// Number of `u32` words in the fixed session payload header.
pub const PAYLOAD_HEADER_WORDS: usize = 13;

/// `DS4_QWEN4_PAYLOAD_TAG`: the family tag in header word 12.
pub const PAYLOAD_TAG: u32 = 0x5157_3802;
/// `"QW4X"` read as a little-endian u32.
pub const TRAILER_MAGIC: u32 = 0x5834_5751;
/// The trailer's current version (v2 adds the UTF-8 steering variant).
pub const TRAILER_VERSION: u32 = 2;
/// Legacy trailer version (spans only; empty steering variant).
const TRAILER_VERSION_V1: u32 = 1;

/// Parsed plank snapshot trailer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trailer {
    pub spans: Vec<u32>,
    pub steering_variant: String,
}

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

/// The model-shape words of the header (6 and 8 to 12): what a restore
/// requires to match before it reads anything else. A session gets its
/// shape from its stepper (`Stepper::payload_shape`); `n_vocab` also sizes
/// the logits section and bounds every token id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub hc_dim: u32,
    pub n_layer: u32,
    pub head_dim: u32,
    pub idx_head_dim: u32,
    pub n_vocab: u32,
    /// The family tag in header word 12.
    pub tag: u32,
}

impl Shape {
    /// The Qwen4 A3B shape: what every Qwen4 snapshot has always carried.
    pub const QWEN4: Self = Self {
        hc_dim: HC_DIM,
        n_layer: N_LAYER,
        head_dim: HEAD_DIM,
        idx_head_dim: IDX_HEAD_DIM,
        n_vocab: N_VOCAB,
        tag: PAYLOAD_TAG,
    };

    /// `n_vocab` as a length.
    #[must_use]
    pub fn vocab_len(&self) -> usize {
        self.n_vocab as usize
    }
}

/// Header words in the C's order (`qwen4_session_save_payload`): MAGIC,
/// VERSION, `ctx_size`, `prefill_cap`, `ctx_cap`, `ctx_cap`, `hc_dim`
/// (8192), rows, `n_layer` (41), `head_dim` (256), `idx_head_dim` (128),
/// `n_vocab` (248320), [`PAYLOAD_TAG`]: [`header_for`] with [`Shape::QWEN4`].
#[must_use]
pub fn header(ctx: u32, prefill_cap: u32, rows: u32) -> [u32; PAYLOAD_HEADER_WORDS] {
    header_for(&Shape::QWEN4, ctx, prefill_cap, rows)
}

/// The header for a model of `shape`, in the same word order as [`header`].
#[must_use]
pub fn header_for(
    shape: &Shape,
    ctx: u32,
    prefill_cap: u32,
    rows: u32,
) -> [u32; PAYLOAD_HEADER_WORDS] {
    [
        PAYLOAD_MAGIC,
        PAYLOAD_VERSION,
        ctx,
        prefill_cap,
        ctx,
        ctx,
        shape.hc_dim,
        rows,
        shape.n_layer,
        shape.head_dim,
        shape.idx_head_dim,
        shape.n_vocab,
        shape.tag,
    ]
}

/// Body bytes after the header, tokens and logits, as the C writes them:
/// `mtp_rows` (always `0`: MTP is proposal-only, so snapshots omit layer 40's
/// cache and `restore()` resets MTP state, preserving full compatibility with
/// M3/M4/M8 snapshot payloads); per layer 0..41 a GDN layer's state and conv
/// history, or an attention layer's (the MTP block 40 included, with 0 rows)
/// K f16 `[rows][512]`, V f16 `[rows][512]`, raw keys f32 `[rows][128]`, block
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

/// The legacy v1 trailer for `spans` (empty steering variant).
///
/// # Panics
/// If there are more than `u32::MAX` spans.
#[must_use]
pub fn trailer(spans: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + 4 * spans.len());
    let count = u32::try_from(spans.len()).expect("span count fits u32");
    for w in [TRAILER_MAGIC, TRAILER_VERSION_V1, count] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    for &s in spans {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Writes v2 trailer: `TRAILER_MAGIC`, `2`, `span_count`, `spans..`,
/// `variant_len`, `variant_bytes`.
///
/// # Panics
/// If there are more than `u32::MAX` spans or `steering_variant` exceeds `u32::MAX` bytes.
#[must_use]
pub fn trailer_v2(spans: &[u32], steering_variant: &str) -> Vec<u8> {
    let variant_bytes = steering_variant.as_bytes();
    let mut out = Vec::with_capacity(16 + 4 * spans.len() + variant_bytes.len());
    let count = u32::try_from(spans.len()).expect("span count fits u32");
    let variant_len = u32::try_from(variant_bytes.len()).expect("variant length fits u32");
    for w in [TRAILER_MAGIC, TRAILER_VERSION, count] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    for &s in spans {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out.extend_from_slice(&variant_len.to_le_bytes());
    out.extend_from_slice(variant_bytes);
    out
}

/// Parses a whole v1 or v2 trailer (nothing may follow it).
///
/// Legacy v1 trailers decode with an empty `steering_variant`.
///
/// # Errors
/// Another magic or version, a length that does not match the counts, or
/// non-UTF-8 variant bytes.
pub fn parse_trailer_v2(b: &[u8]) -> Result<Trailer> {
    let mut r = Reader::new(b);
    if r.u32()? != TRAILER_MAGIC {
        return Err(bad("trailer magic"));
    }
    let version = r.u32()?;
    match version {
        TRAILER_VERSION_V1 => {
            let n = r.u32()? as usize;
            if r.remaining() != n * 4 {
                return Err(bad("trailer length"));
            }
            let spans = (0..n).map(|_| r.u32()).collect::<Result<Vec<_>>>()?;
            Ok(Trailer {
                spans,
                steering_variant: String::new(),
            })
        }
        TRAILER_VERSION => {
            let n = r.u32()? as usize;
            let spans = (0..n).map(|_| r.u32()).collect::<Result<Vec<_>>>()?;
            let vlen = r.u32()? as usize;
            if r.remaining() != vlen {
                return Err(bad("trailer variant length"));
            }
            let vbytes = r.bytes(vlen)?;
            let steering_variant = String::from_utf8(vbytes.to_vec())
                .map_err(|_| bad("trailer steering variant UTF-8"))?;
            Ok(Trailer {
                spans,
                steering_variant,
            })
        }
        _ => Err(bad("trailer version")),
    }
}

/// Parses a whole trailer and returns its span list.
///
/// # Errors
/// As [`parse_trailer_v2`].
pub fn parse_trailer(b: &[u8]) -> Result<Vec<u32>> {
    parse_trailer_v2(b).map(|t| t.spans)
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
    fn qwen4_shape_is_the_old_snapshot_constants() {
        assert_eq!(
            Shape::QWEN4,
            Shape {
                hc_dim: 8192,
                n_layer: 41,
                head_dim: 256,
                idx_head_dim: 128,
                n_vocab: 248_320,
                tag: 0x5157_3802,
            }
        );
    }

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

    #[test]
    fn trailer_v2_round_trip_and_v1_compat() {
        for (spans, variant) in [
            (vec![], ""),
            (vec![13, 27], ""),
            (vec![1, 1, 2048, 152], "steer:a9993e364706:ffn=1.5:attn=0"),
        ] {
            let t = trailer_v2(&spans, variant);
            assert_eq!(t.len(), 16 + 4 * spans.len() + variant.len());
            let parsed = parse_trailer_v2(&t).unwrap();
            assert_eq!(parsed.spans, spans);
            assert_eq!(parsed.steering_variant, variant);
        }

        // Legacy v1 trailer decodes with empty steering_variant.
        let v1 = trailer(&[4, 8]);
        let parsed = parse_trailer_v2(&v1).unwrap();
        assert_eq!(parsed.spans, vec![4, 8]);
        assert_eq!(parsed.steering_variant, "");

        // Truncated variant or extra trailing bytes fail.
        let good = trailer_v2(&[3], "steer:abc:ffn=1:attn=0");
        assert!(parse_trailer_v2(&good[..good.len() - 1]).is_err());
        let mut extra = good.clone();
        extra.push(b'x');
        assert!(parse_trailer_v2(&extra).is_err());

        // Invalid UTF-8 in variant fails.
        let mut bad_utf8 = trailer_v2(&[3], "ab");
        let len = bad_utf8.len();
        bad_utf8[len - 2] = 0xFF;
        bad_utf8[len - 1] = 0xFE;
        assert!(parse_trailer_v2(&bad_utf8).is_err());
    }
}
