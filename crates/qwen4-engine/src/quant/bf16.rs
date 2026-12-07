// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! bfloat16 weight rows, as the `DS4_TENSOR_BF16` branch of `qwen4_ref_row`
//! (ds4.c ~68317): the 16 bits become the high half of an f32, so NaN
//! payloads and signed zeros pass through unchanged.

use super::{f64_to_f32, read_u16};

/// `(uint32_t)h << 16` reinterpreted as `f32`.
#[must_use]
pub fn to_f32(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// Dequantizes `out.len()` values of `row` (little-endian u16s).
pub fn dequant_row(row: &[u8], out: &mut [f32]) {
    for (i, o) in out.iter_mut().enumerate() {
        *o = to_f32(read_u16(row, 2 * i));
    }
}

/// `(float) sum_i (double)w_i * (double)x_i`, in index order.
#[must_use]
pub fn dot_f64(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f64;
    for (i, &v) in x.iter().enumerate() {
        acc += f64::from(to_f32(read_u16(row, 2 * i))) * f64::from(v);
    }
    f64_to_f32(acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_values() {
        assert_eq!(to_f32(0x3F80), 1.0);
        assert_eq!(to_f32(0x8000).to_bits(), 0x8000_0000);
        assert_eq!(to_f32(0x7F80), f32::INFINITY);
        assert_eq!(to_f32(0xFFC1).to_bits(), 0xFFC1_0000);
    }
}
