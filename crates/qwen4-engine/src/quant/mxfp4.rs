// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `MXFP4` (GGML type 39): 32 values per 17-byte block, one E8M0 exponent
//! then 16 nibble-packed FP4 (E2M1) codes; low nibbles are elements `0..16`,
//! high nibbles `16..32`. The codebook holds doubled E2M1 values, so the
//! scale is `2^(e-128)` (`ggml_e8m0_to_fp32_half`, llama.cpp `ggml-impl.h`).

use super::f64_to_f32;

/// Elements per block (`QK_MXFP4`).
pub const BLOCK_ELEMS: usize = 32;
/// Bytes per block: the exponent plus 16 bytes of codes.
pub const BLOCK_BYTES: usize = 17;

/// `kvalues_mxfp4`: E2M1 values times two.
pub const KVALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// `ggml_e8m0_to_fp32_half`: `2^(e-128)`, with the two denormal codes.
#[must_use]
pub fn e8m0_half(e: u8) -> f32 {
    let bits = if e < 2 {
        0x0020_0000u32 << e
    } else {
        u32::from(e - 1) << 23
    };
    f32::from_bits(bits)
}

/// Bytes of one row of `n` elements (`n` a multiple of 32).
#[must_use]
pub const fn row_bytes(n: usize) -> usize {
    (n / BLOCK_ELEMS) * BLOCK_BYTES
}

/// Dequantizes one row into `out`.
///
/// # Panics
/// If `out.len()` is not a multiple of 32 or `row` is too short.
pub fn dequant_row(row: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % BLOCK_ELEMS, 0, "MXFP4 row length % 32 != 0");
    let nb = out.len() / BLOCK_ELEMS;
    assert!(row.len() >= nb * BLOCK_BYTES, "MXFP4 row too short");
    for b in 0..nb {
        let blk = &row[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES];
        let d = e8m0_half(blk[0]);
        let dst = &mut out[b * BLOCK_ELEMS..(b + 1) * BLOCK_ELEMS];
        for j in 0..16 {
            dst[j] = d * f32::from(KVALUES[usize::from(blk[1 + j] & 0x0f)]);
            dst[j + 16] = d * f32::from(KVALUES[usize::from(blk[1 + j] >> 4)]);
        }
    }
}

/// `(float) sum_i (double)w_i * (double)x_i` over one row.
///
/// # Panics
/// If `x.len()` is not a multiple of 32 or `row` is too short.
#[must_use]
pub fn dot_f64(row: &[u8], x: &[f32]) -> f32 {
    assert_eq!(x.len() % BLOCK_ELEMS, 0, "MXFP4 row length % 32 != 0");
    let nb = x.len() / BLOCK_ELEMS;
    assert!(row.len() >= nb * BLOCK_BYTES, "MXFP4 row too short");
    let mut acc = 0.0f64;
    let mut w = [0f32; BLOCK_ELEMS];
    for b in 0..nb {
        dequant_row(&row[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES], &mut w);
        for (wi, xi) in w.iter().zip(&x[b * BLOCK_ELEMS..(b + 1) * BLOCK_ELEMS]) {
            acc += f64::from(*wi) * f64::from(*xi);
        }
    }
    f64_to_f32(acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e8m0_half_matches_ggml() {
        assert_eq!(e8m0_half(128), 1.0);
        assert_eq!(e8m0_half(129), 2.0);
        assert_eq!(e8m0_half(127), 0.5);
        assert_eq!(e8m0_half(0).to_bits(), 0x0020_0000);
        assert_eq!(e8m0_half(1).to_bits(), 0x0040_0000);
    }

    #[test]
    fn one_block_decodes_low_then_high_nibbles() {
        let mut block = [0u8; BLOCK_BYTES];
        block[0] = 129; // d = 2
        block[1] = 0x91; // value 0: code 1 -> 1; value 16: code 9 -> -1
        block[16] = 0xF7; // value 15: code 7 -> 12; value 31: code 15 -> -12
        let mut out = [0f32; BLOCK_ELEMS];
        dequant_row(&block, &mut out);
        assert_eq!(out[0], 2.0);
        assert_eq!(out[16], -2.0);
        assert_eq!(out[15], 24.0);
        assert_eq!(out[31], -24.0);
        assert_eq!(out[1], 0.0);
    }

    #[test]
    fn dot_is_dequant_then_f64_dot() {
        let mut row = vec![0u8; 2 * BLOCK_BYTES];
        for (i, b) in row.iter_mut().enumerate() {
            *b = u8::try_from((i * 37 + 11) % 256).expect("byte");
        }
        row[0] = 126;
        row[BLOCK_BYTES] = 131;
        let x: Vec<f32> = (0..64)
            .map(|i| f32::from(u8::try_from(i).expect("small")) * 0.25 - 4.0)
            .collect();
        let mut w = vec![0f32; 64];
        dequant_row(&row, &mut w);
        let want: f64 = w
            .iter()
            .zip(&x)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        assert_eq!(dot_f64(&row, &x), super::super::f64_to_f32(want));
    }
}
