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

/// `f32_to_f16`'s scalar branch (round to nearest even, subnormals handled,
/// overflow to infinity, NaN to the quiet pattern `0x7e00`).
///
/// # Panics
/// Never in practice: every returned pattern fits 16 bits by construction.
#[must_use]
pub fn from_f32(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = i32::try_from((bits >> 23) & 0xff).expect("8-bit field") - 127 + 15;
    let mut mant = bits & 0x007f_ffff;
    let half = if exp <= 0 {
        if exp < -10 {
            return u16::try_from(sign).expect("sign bit");
        }
        mant |= 0x0080_0000;
        let shift = u32::try_from(14 - exp).expect("shift is positive");
        let mut half_mant = mant >> shift;
        let round_bit = (mant >> (shift - 1)) & 1;
        let sticky = mant & ((1u32 << (shift - 1)) - 1);
        if round_bit != 0 && (sticky != 0 || half_mant & 1 != 0) {
            half_mant += 1;
        }
        sign | half_mant
    } else if exp >= 31 {
        if (bits >> 23) & 0xff == 0xff && mant != 0 {
            return u16::try_from(sign | 0x7e00).expect("fits");
        }
        return u16::try_from(sign | 0x7c00).expect("fits");
    } else {
        let mut half = sign | (u32::try_from(exp).expect("exp is positive") << 10) | (mant >> 13);
        let round = mant & 0x1fff;
        if round > 0x1000 || (round == 0x1000 && half & 1 != 0) {
            half += 1;
        }
        half
    };
    u16::try_from(half).expect("half fits 16 bits")
}

/// `f16_to_f32(f32_to_f16(x))`: the round trip the KV caches store rows
/// through.
#[must_use]
pub fn round_trip(f: f32) -> f32 {
    to_f32(from_f32(f))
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

/// Dequantizes `out.len()` values of a little-endian f16 byte row
/// (`qwen4_ref_row`'s `DS4_TENSOR_F16` branch).
pub fn dequant_row(row: &[u8], out: &mut [f32]) {
    for (i, o) in out.iter_mut().enumerate() {
        *o = to_f32(super::read_u16(row, 2 * i));
    }
}

/// `(float) sum_i (double)w_i * (double)x_i` over a little-endian f16 byte
/// row, in index order (`qwen4_ref_matvec_rows`).
#[must_use]
pub fn dot_f64(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f64;
    for (i, &v) in x.iter().enumerate() {
        acc += f64::from(to_f32(super::read_u16(row, 2 * i))) * f64::from(v);
    }
    super::f64_to_f32(acc)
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
    fn from_f32_known_values() {
        assert_eq!(from_f32(1.0), 0x3c00);
        assert_eq!(from_f32(-2.0), 0xc000);
        assert_eq!(from_f32(70000.0), 0x7c00);
        assert_eq!(from_f32(f32::NAN), 0x7e00);
        assert_eq!(from_f32(1.0e-10), 0);
        assert_eq!(from_f32(2.0f32.powi(-24)), 1);
        // Exactly half way between 1.0 and the next half: ties to even.
        assert_eq!(from_f32(1.0 + 2.0f32.powi(-11)), 0x3c00);
    }

    #[test]
    fn every_half_survives_the_round_trip() {
        for h in 0..=u16::MAX {
            let f = to_f32(h);
            if !f.is_nan() {
                assert_eq!(from_f32(f), h, "{h:#06x}");
            }
        }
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
