// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `Q2_K` weight blocks (`block_q2_K`, 84 bytes): 16 scale/min nibble pairs,
//! 64 bytes of 2-bit quants, then `f16` `d` and `dmin`.

use super::{f16, i32_to_f32, q8_k, read_u16};

/// Values per block.
pub const BLOCK_VALUES: usize = 256;
/// Bytes per block.
pub const BLOCK_BYTES: usize = 84;

const QS_OFFSET: usize = 16;
const D_OFFSET: usize = 80;
const DMIN_OFFSET: usize = 82;

/// `q2_k_value_f32`: the dequantized value at element `k` of a row.
#[must_use]
pub fn value(row: &[u8], k: usize) -> f32 {
    let block = k / BLOCK_VALUES;
    let idx = k % BLOCK_VALUES;
    let b = &row[block * BLOCK_BYTES..(block + 1) * BLOCK_BYTES];
    let group = idx / 16;
    let l = idx % 16;
    let q_base = 32 * (group / 8) + 16 * (group & 1);
    let shift = ((group / 2) & 3) * 2;
    let q = (b[QS_OFFSET + q_base + l] >> shift) & 3;
    let sc = b[group];
    f16::to_f32(read_u16(b, D_OFFSET)) * f32::from(sc & 0x0f) * f32::from(q)
        - f16::to_f32(read_u16(b, DMIN_OFFSET)) * f32::from(sc >> 4)
}

/// `ds4_vec_dot_q2_K_q8_K`, scalar branch, over `n` values: `xq` is `Q8_K`
/// blocks. Per block `dall * (float)isum - dmin * (float)summs`, accumulated
/// in block order.
///
/// # Panics
/// If `row` or `xq` is shorter than `n / 256` blocks.
#[must_use]
pub fn dot_q8_k(row: &[u8], xq: &[u8], n: usize) -> f32 {
    let mut sumf = 0.0f32;
    for i in 0..n / BLOCK_VALUES {
        let b = &row[i * BLOCK_BYTES..(i + 1) * BLOCK_BYTES];
        let q8 = q8_k::qs(xq, i);
        let bsums = q8_k::bsums(xq, i);
        let y_d = q8_k::scale(xq, i);

        let summs: i32 = bsums
            .iter()
            .enumerate()
            .map(|(j, &s)| i32::from(s) * i32::from(b[j] >> 4))
            .sum();
        let dall = y_d * f16::to_f32(read_u16(b, D_OFFSET));
        let dmin = y_d * f16::to_f32(read_u16(b, DMIN_OFFSET));

        let mut isum = 0i32;
        let mut is = 0;
        for half in 0..2 {
            let q2 = &b[QS_OFFSET + 32 * half..QS_OFFSET + 32 * half + 32];
            for j in 0..4 {
                let shift = 2 * j;
                let q8o = half * 128 + j * 32;
                for part in 0..2 {
                    let d = i32::from(b[is] & 0x0f);
                    is += 1;
                    let isuml: i32 = (0..16)
                        .map(|t| {
                            i32::from(q8[q8o + 16 * part + t].cast_signed())
                                * i32::from((q2[16 * part + t] >> shift) & 3)
                        })
                        .sum();
                    isum += d * isuml;
                }
            }
        }
        sumf += dall * i32_to_f32(isum) - dmin * i32_to_f32(summs);
    }
    sumf
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(scales: u8, qs: u8, d: u16, dmin: u16) -> Vec<u8> {
        let mut b = vec![0u8; BLOCK_BYTES];
        b[..16].fill(scales);
        b[16..80].fill(qs);
        b[80..82].copy_from_slice(&d.to_le_bytes());
        b[82..84].copy_from_slice(&dmin.to_le_bytes());
        b
    }

    #[test]
    fn block_size_is_84() {
        assert_eq!(BLOCK_BYTES, 16 + 64 + 2 + 2);
    }

    #[test]
    fn value_uses_scale_low_nibble_and_min_high_nibble() {
        // scale 3, min 2, all quants 0b11 = 3, d = 1.0, dmin = 0.5.
        let b = block(0x23, 0xff, 0x3c00, 0x3800);
        assert_eq!(value(&b, 0), 1.0 * 3.0 * 3.0 - 0.5 * 2.0);
        assert_eq!(value(&b, 255), 1.0 * 3.0 * 3.0 - 0.5 * 2.0);
    }

    #[test]
    fn dot_matches_dequantized_reference() {
        let b = block(0x32, 0b1110_0100, 0x3c00, 0x3800);
        let x: Vec<f32> = (0..256u16).map(|i| f32::from(i % 13) - 6.0).collect();
        let xq = q8_k::quantize_row(&x);
        let got = dot_q8_k(&b, &xq, 256);
        let want: f32 = (0..256).map(|k| value(&b, k) * x[k]).sum();
        assert!(
            (got - want).abs() <= 0.02 * want.abs().max(1.0),
            "{got} vs {want}"
        );
    }
}
