// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `IQ4_NL` (GGML type 20): 32 values per 18-byte block — one little-endian
//! f16 scale `d` followed by 16 nibble-packed lookup indices into
//! [`KVALUES_IQ4NL`] (low nibbles = elements `0..16`, high nibbles = `16..32`).

use super::{f16, f64_to_f32, read_u16};

/// Elements per `IQ4_NL` block (`QK4_NL`).
pub const BLOCK_ELEMS: usize = 32;
/// Bytes per `IQ4_NL` block (`2 + 16`).
pub const BLOCK_BYTES: usize = 18;

/// Standard `ggml` non-linear 4-bit codebook (`kvalues_iq4nl`).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Bytes of one `IQ4_NL` row of `n` elements (`n` a multiple of 32).
#[must_use]
pub const fn row_bytes(n: usize) -> usize {
    (n / BLOCK_ELEMS) * BLOCK_BYTES
}

/// Dequantizes one `IQ4_NL` row into `out`.
///
/// # Panics
/// If `out.len()` is not a multiple of 32 or `row.len() < row_bytes(out.len())`.
pub fn dequant_row(row: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % BLOCK_ELEMS, 0, "IQ4_NL row length % 32 != 0");
    let nb = out.len() / BLOCK_ELEMS;
    assert!(row.len() >= nb * BLOCK_BYTES, "IQ4_NL row too short");
    for b in 0..nb {
        let off = b * BLOCK_BYTES;
        let d = f16::to_f32(read_u16(row, off));
        let qs = &row[off + 2..off + BLOCK_BYTES];
        let dst = &mut out[b * BLOCK_ELEMS..(b + 1) * BLOCK_ELEMS];
        for j in 0..16 {
            let byte = qs[j];
            dst[j] = d * f32::from(KVALUES_IQ4NL[usize::from(byte & 0x0f)]);
            dst[j + 16] = d * f32::from(KVALUES_IQ4NL[usize::from(byte >> 4)]);
        }
    }
}

/// `(float) sum_i (double)w_i * (double)x_i` over one `IQ4_NL` row.
///
/// # Panics
/// If `x.len()` is not a multiple of 32 or `row.len() < row_bytes(x.len())`.
#[must_use]
pub fn dot_f64(row: &[u8], x: &[f32]) -> f32 {
    assert_eq!(x.len() % BLOCK_ELEMS, 0, "IQ4_NL row length % 32 != 0");
    let nb = x.len() / BLOCK_ELEMS;
    assert!(row.len() >= nb * BLOCK_BYTES, "IQ4_NL row too short");
    let mut acc = 0.0f64;
    for b in 0..nb {
        let off = b * BLOCK_BYTES;
        let d = f16::to_f32(read_u16(row, off));
        let qs = &row[off + 2..off + BLOCK_BYTES];
        let xb = &x[b * BLOCK_ELEMS..(b + 1) * BLOCK_ELEMS];
        for j in 0..16 {
            let byte = qs[j];
            let lo = d * f32::from(KVALUES_IQ4NL[usize::from(byte & 0x0f)]);
            let hi = d * f32::from(KVALUES_IQ4NL[usize::from(byte >> 4)]);
            acc += f64::from(lo) * f64::from(xb[j]);
            acc += f64::from(hi) * f64::from(xb[j + 16]);
        }
    }
    f64_to_f32(acc)
}
