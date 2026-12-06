// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `Q4_K` weight rows, dequantized exactly as the `DS4_TENSOR_Q4_K` branch of
//! the Qwen4 f32 reference (`qwen4_ref_row`, ds4.c ~68367): a 144-byte block
//! of 256 values holds an f16 `d`, an f16 `dmin`, 12 bytes of packed 6-bit
//! scales and mins for eight 32-value groups, then 128 bytes of nibbles.
//! Value `j` of group `g` is `d * s - dmin * m`, computed as
//! `(d * s) * q - (dmin * m)` in f32.

use super::{f16, f64_to_f32, read_u16};

/// Values per block.
pub const BLOCK_VALUES: usize = 256;
/// Bytes per block: f16 d, f16 dmin, 12 scale bytes, 128 quant bytes.
pub const BLOCK_BYTES: usize = 144;

/// Bytes of one row of `n` values (`n` a multiple of 256).
#[must_use]
pub fn row_bytes(n: usize) -> usize {
    n / BLOCK_VALUES * BLOCK_BYTES
}

/// The 6-bit scale and min of group `g` (0..8), the C's two branches.
fn scale_min(sc: &[u8], g: usize) -> (u8, u8) {
    if g < 4 {
        (sc[g] & 63, sc[g + 4] & 63)
    } else {
        (
            (sc[g + 4] & 0xF) | ((sc[g - 4] & 0xC0) >> 2),
            (sc[g + 4] >> 4) | ((sc[g] & 0xC0) >> 2),
        )
    }
}

/// Calls `emit(i, w_i)` for the first `n` values of `row`, in index order.
#[inline]
fn for_each(row: &[u8], n: usize, mut emit: impl FnMut(usize, f32)) {
    let (blocks, _) = row.as_chunks::<BLOCK_BYTES>();
    for (bi, block) in blocks.iter().take(n / BLOCK_VALUES).enumerate() {
        let d = f16::to_f32(read_u16(block, 0));
        let dmin = f16::to_f32(read_u16(block, 2));
        let sc = &block[4..16];
        for group in 0..8 {
            let (scale, min) = scale_min(sc, group);
            let ds = d * f32::from(scale);
            let dm = dmin * f32::from(min);
            let qs = &block[16 + (group >> 1) * 32..16 + (group >> 1) * 32 + 32];
            let shift = (group & 1) * 4;
            let base = bi * BLOCK_VALUES + group * 32;
            for (j, &q) in qs.iter().enumerate() {
                emit(base + j, ds * f32::from((q >> shift) & 0xF) - dm);
            }
        }
    }
}

/// Dequantizes `out.len()` values of `row`.
pub fn dequant_row(row: &[u8], out: &mut [f32]) {
    for_each(row, out.len(), |i, w| out[i] = w);
}

/// `(float) sum_i (double)w_i * (double)x_i` over `x.len()` values, in index
/// order (`qwen4_ref_matvec_rows`), with no row buffer.
#[must_use]
pub fn dot_f64(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f64;
    for_each(row, x.len(), |i, w| acc += f64::from(w) * f64::from(x[i]));
    f64_to_f32(acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A block with distinct d/dmin, scales and mins in both packing halves,
    /// the high bits of `sc[0..4]` and `sc[4..8]` set.
    fn block() -> Vec<u8> {
        let mut b = vec![0u8; BLOCK_BYTES];
        b[0..2].copy_from_slice(&f16::from_f32(0.125).to_le_bytes());
        b[2..4].copy_from_slice(&f16::from_f32(0.0625).to_le_bytes());
        let sc: [u8; 12] = [
            0xC5, 0x41, 0x83, 0x3F, // scales 0..4 (low 6 bits) + high bits for g 4..8
            0xE2, 0x87, 0x09, 0x7A, // mins 0..4 + high bits for g 4..8 mins
            0x3C, 0xA5, 0x0F, 0xF1, // low nibble: scale g4..8, high nibble: min g4..8
        ];
        b[4..16].copy_from_slice(&sc);
        for (i, q) in b[16..].iter_mut().enumerate() {
            *q = u8::try_from((i * 37 + 11) % 256).unwrap();
        }
        b
    }

    #[test]
    fn hand_block_matches_the_c_formula() {
        let blk = block();
        let mut out = vec![0.0f32; 256];
        dequant_row(&blk, &mut out);
        let d = 0.125f32;
        let dmin = 0.0625f32;
        let sc = &blk[4..16];
        for g in 0..8usize {
            // The C's expressions, spelled out independently.
            let (s, m): (u32, u32) = if g < 4 {
                (u32::from(sc[g]) & 63, u32::from(sc[g + 4]) & 63)
            } else {
                (
                    (u32::from(sc[g + 4]) & 0xF) | ((u32::from(sc[g - 4]) & 0xC0) >> 2),
                    (u32::from(sc[g + 4]) >> 4) | ((u32::from(sc[g]) & 0xC0) >> 2),
                )
            };
            let ds = d * f32::from(u8::try_from(s).unwrap());
            let dm = dmin * f32::from(u8::try_from(m).unwrap());
            for j in 0..32 {
                let q = (blk[16 + (g >> 1) * 32 + j] >> ((g & 1) * 4)) & 0xF;
                let want = ds * f32::from(q) - dm;
                assert_eq!(out[g * 32 + j].to_bits(), want.to_bits(), "g {g} j {j}");
            }
        }
        // The high bits really were exercised.
        assert!(scale_min(sc, 4).0 >= 16 && scale_min(sc, 4).1 >= 16);
    }

    #[test]
    fn row_bytes_of_2048() {
        assert_eq!(row_bytes(2048), 1152);
    }
}
