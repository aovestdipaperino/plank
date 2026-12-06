// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! IEEE half precision, converted exactly as the scalar `f16_to_f32` in
//! `ds4.c` (NaN payloads kept, subnormals normalised).

/// Converts half-precision bits to `f32`.
#[must_use]
pub fn to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let mut exp = u32::from((h >> 10) & 0x1f);
    let mut mant = u32::from(h & 0x03ff);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            exp = 1;
            while mant & 0x0400 == 0 {
                mant <<= 1;
                exp = exp.wrapping_sub(1);
            }
            mant &= 0x03ff;
            // exp may have wrapped below zero in C unsigned arithmetic.
            sign | (exp.wrapping_add(127 - 15) << 23) | (mant << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// `dot_f16_row`'s scalar branch: left to right f32 accumulation of
/// `to_f32(row[i]) * x[i]`.
#[must_use]
pub fn dot_row(row: &[u16], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&h, &v) in row.iter().zip(x) {
        acc += to_f32(h) * v;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_values() {
        assert_eq!(to_f32(0x3c00), 1.0);
        assert_eq!(to_f32(0xc000), -2.0);
        assert_eq!(to_f32(0), 0.0);
        assert!(to_f32(0x8000).is_sign_negative());
        assert!(to_f32(0x7c00).is_infinite());
        assert!(to_f32(0x7e00).is_nan());
        assert_eq!(to_f32(1), 2.0f32.powi(-24));
    }

    #[test]
    fn dot_of_empty_is_zero() {
        assert_eq!(dot_row(&[], &[]), 0.0);
    }

    #[test]
    fn dot_small() {
        assert_eq!(dot_row(&[0x3c00, 0x4000], &[3.0, 4.0]), 11.0);
    }
}
