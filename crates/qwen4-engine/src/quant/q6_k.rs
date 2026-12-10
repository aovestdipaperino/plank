// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `Q6_K` (GGML type 14): 256 values per 210-byte super-block — 128 bytes of
//! low 4-bit quants (`ql`), 64 bytes of high 2-bit quants (`qh`), 16 signed
//! 8-bit sub-block scales (`scales`, one per 16 values), and one little-endian
//! f16 super-block scale `d`.

use super::{f16, f64_to_f32, read_u16};

/// Values per `Q6_K` super-block (`QK_K`).
pub const BLOCK_VALUES: usize = 256;
/// Bytes per `Q6_K` super-block (`128 + 64 + 16 + 2`).
pub const BLOCK_BYTES: usize = 210;

/// Bytes of one `Q6_K` row of `n` values (`n` a multiple of 256).
#[must_use]
pub const fn row_bytes(n: usize) -> usize {
    (n / BLOCK_VALUES) * BLOCK_BYTES
}

/// Calls `emit(i, w_i)` for the first `n` values of `row`, in index order.
#[inline]
fn for_each(row: &[u8], n: usize, mut emit: impl FnMut(usize, f32)) {
    let (blocks, _) = row.as_chunks::<BLOCK_BYTES>();
    for (bi, block) in blocks.iter().take(n / BLOCK_VALUES).enumerate() {
        let ql = &block[0..128];
        let qh = &block[128..192];
        let sc = &block[192..208];
        let d = f16::to_f32(read_u16(block, 208));
        for half in 0..2 {
            let low = &ql[half * 64..(half + 1) * 64];
            let high = &qh[half * 32..(half + 1) * 32];
            let sc_h = &sc[half * 8..(half + 1) * 8];
            let base = bi * BLOCK_VALUES + half * 128;

            for l in 0..32 {
                let is = l / 16;
                let q = i8::try_from(i32::from((low[l] & 0x0F) | ((high[l] & 0x03) << 4)) - 32)
                    .expect("6-bit signed quant fits i8");
                let s = i8::from_ne_bytes([sc_h[is]]);
                emit(base + l, d * f32::from(s) * f32::from(q));
            }
            for l in 0..32 {
                let is = l / 16;
                let q = i8::try_from(
                    i32::from((low[l + 32] & 0x0F) | (((high[l] >> 2) & 0x03) << 4)) - 32,
                )
                .expect("6-bit signed quant fits i8");
                let s = i8::from_ne_bytes([sc_h[is + 2]]);
                emit(base + l + 32, d * f32::from(s) * f32::from(q));
            }
            for l in 0..32 {
                let is = l / 16;
                let q =
                    i8::try_from(i32::from((low[l] >> 4) | (((high[l] >> 4) & 0x03) << 4)) - 32)
                        .expect("6-bit signed quant fits i8");
                let s = i8::from_ne_bytes([sc_h[is + 4]]);
                emit(base + l + 64, d * f32::from(s) * f32::from(q));
            }
            for l in 0..32 {
                let is = l / 16;
                let q = i8::try_from(
                    i32::from((low[l + 32] >> 4) | (((high[l] >> 6) & 0x03) << 4)) - 32,
                )
                .expect("6-bit signed quant fits i8");
                let s = i8::from_ne_bytes([sc_h[is + 6]]);
                emit(base + l + 96, d * f32::from(s) * f32::from(q));
            }
        }
    }
}

/// Dequantizes `out.len()` values of `row`.
pub fn dequant_row(row: &[u8], out: &mut [f32]) {
    for_each(row, out.len(), |i, w| out[i] = w);
}

/// `(float) sum_i (double)w_i * (double)x_i` over `x.len()` values, in index
/// order, with no row buffer.
#[must_use]
pub fn dot_f64(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f64;
    for_each(row, x.len(), |i, w| acc += f64::from(w) * f64::from(x[i]));
    f64_to_f32(acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hand_block_matches_ggml_formula() {
        let mut blk = vec![0u8; BLOCK_BYTES];
        for (i, b) in blk[0..128].iter_mut().enumerate() {
            *b = u8::try_from((i * 29 + 7) % 256).unwrap();
        }
        for (i, b) in blk[128..192].iter_mut().enumerate() {
            *b = u8::try_from((i * 53 + 13) % 256).unwrap();
        }
        for (i, b) in blk[192..208].iter_mut().enumerate() {
            let s = i8::try_from(i).unwrap() * 3 - 20;
            *b = s.to_ne_bytes()[0];
        }
        blk[208..210].copy_from_slice(&f16::from_f32(0.0625).to_le_bytes());

        let mut out = vec![0.0f32; 256];
        dequant_row(&blk, &mut out);

        let d = 0.0625f32;
        for half in 0..2 {
            let ql = &blk[half * 64..(half + 1) * 64];
            let qh = &blk[128 + half * 32..128 + (half + 1) * 32];
            let sc = &blk[192 + half * 8..192 + (half + 1) * 8];
            let base = half * 128;
            for l in 0..32 {
                let is = l / 16;
                let q1 = i32::from((ql[l] & 0xF) | ((qh[l] & 3) << 4)) - 32;
                let q2 = i32::from((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                let q3 = i32::from((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                let q4 = i32::from((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                let s0 = f32::from(i8::from_ne_bytes([sc[is]]));
                let s2 = f32::from(i8::from_ne_bytes([sc[is + 2]]));
                let s4 = f32::from(i8::from_ne_bytes([sc[is + 4]]));
                let s6 = f32::from(i8::from_ne_bytes([sc[is + 6]]));
                assert_eq!(
                    out[base + l].to_bits(),
                    (d * s0 * f32::from(i8::try_from(q1).unwrap())).to_bits()
                );
                assert_eq!(
                    out[base + l + 32].to_bits(),
                    (d * s2 * f32::from(i8::try_from(q2).unwrap())).to_bits()
                );
                assert_eq!(
                    out[base + l + 64].to_bits(),
                    (d * s4 * f32::from(i8::try_from(q3).unwrap())).to_bits()
                );
                assert_eq!(
                    out[base + l + 96].to_bits(),
                    (d * s6 * f32::from(i8::try_from(q4).unwrap())).to_bits()
                );
            }
        }
    }
}
