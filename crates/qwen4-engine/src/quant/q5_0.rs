// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `Q5_0` (GGML type 6): 32 values per 22-byte block — one little-endian f16
//! scale `d`, 4 bytes of packed high bits (`qh`, bit `i` is bit 4 of element
//! `i`), and 16 bytes of low nibbles (`qs`, low nibbles = elements `0..16`,
//! high nibbles = elements `16..32`). Value `i` is `d * (q_i - 16)`.

use super::{f16, f64_to_f32, read_u16};

/// Elements per `Q5_0` block (`QK5_0`).
pub const BLOCK_ELEMS: usize = 32;
/// Bytes per `Q5_0` block (`2 + 4 + 16`).
pub const BLOCK_BYTES: usize = 22;

/// Bytes of one `Q5_0` row of `n` elements (`n` a multiple of 32).
#[must_use]
pub const fn row_bytes(n: usize) -> usize {
    (n / BLOCK_ELEMS) * BLOCK_BYTES
}

/// Calls `emit(i, w_i)` for the first `n` values of `row`, in index order.
#[inline]
fn for_each(row: &[u8], n: usize, mut emit: impl FnMut(usize, f32)) {
    let (blocks, _) = row.as_chunks::<BLOCK_BYTES>();
    for (bi, block) in blocks.iter().take(n / BLOCK_ELEMS).enumerate() {
        let d = f16::to_f32(read_u16(block, 0));
        let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
        let qs = &block[6..22];
        let base = bi * BLOCK_ELEMS;
        for (j, &byte) in qs.iter().enumerate() {
            let xh0 = u8::try_from(((qh >> j) & 1) << 4).expect("single bit << 4 fits u8");
            let q0 = i8::try_from(i32::from((byte & 0x0F) | xh0) - 16)
                .expect("5-bit signed quant fits i8");
            emit(base + j, d * f32::from(q0));
        }
        for (j, &byte) in qs.iter().enumerate() {
            let xh1 = u8::try_from(((qh >> (j + 16)) & 1) << 4).expect("single bit << 4 fits u8");
            let q1 = i8::try_from(i32::from((byte >> 4) | xh1) - 16)
                .expect("5-bit signed quant fits i8");
            emit(base + j + 16, d * f32::from(q1));
        }
    }
}

/// Dequantizes one `Q5_0` row into `out`.
pub fn dequant_row(row: &[u8], out: &mut [f32]) {
    for_each(row, out.len(), |i, w| out[i] = w);
}

/// `(float) sum_i (double)w_i * (double)x_i` over one `Q5_0` row, in index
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
        blk[0..2].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
        let qh: u32 = 0xA5C3_691E;
        blk[2..6].copy_from_slice(&qh.to_le_bytes());
        for (j, b) in blk[6..22].iter_mut().enumerate() {
            *b = u8::try_from((j * 19 + 5) % 256).unwrap();
        }
        let mut out = vec![0.0f32; 32];
        dequant_row(&blk, &mut out);
        let d = 0.25f32;
        for j in 0..16 {
            let byte = blk[6 + j];
            let q0 = i32::from((byte & 0x0F) | u8::try_from(((qh >> j) & 1) << 4).unwrap()) - 16;
            let q1 =
                i32::from((byte >> 4) | u8::try_from(((qh >> (j + 16)) & 1) << 4).unwrap()) - 16;
            assert_eq!(
                out[j].to_bits(),
                (d * f32::from(i8::try_from(q0).unwrap())).to_bits()
            );
            assert_eq!(
                out[j + 16].to_bits(),
                (d * f32::from(i8::try_from(q1).unwrap())).to_bits()
            );
        }
    }
}
