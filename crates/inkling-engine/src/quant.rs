//! f32 readers for the ggml types Inkling files use outside the NVFP4 experts.

use std::ops::Range;

pub use flint_engine::gguf::{GGML_BF16, GGML_F16, GGML_F32, GGML_NVFP4};

use crate::{Result, err};

pub const GGML_Q8_0: u32 = 8;
const Q8_BLOCK: usize = 32;
const Q8_BYTES: usize = 34;

/// Bytes `elements` values take in `ggml_type`.
///
/// # Errors
/// A type this crate does not read, a `Q8_0` or `NVFP4` count that is not whole
/// blocks, or an overflow.
pub fn tensor_len(ggml_type: u32, elements: u64) -> Result<u64> {
    let bytes = match ggml_type {
        GGML_F32 => elements.checked_mul(4),
        GGML_F16 | GGML_BF16 => elements.checked_mul(2),
        GGML_Q8_0 => {
            if !elements.is_multiple_of(Q8_BLOCK as u64) {
                return Err(err(format!("{elements} values are not whole Q8_0 blocks")));
            }
            (elements / Q8_BLOCK as u64).checked_mul(Q8_BYTES as u64)
        }
        GGML_NVFP4 => {
            if !elements.is_multiple_of(64) {
                return Err(err(format!("{elements} values are not whole NVFP4 blocks")));
            }
            (elements / 64).checked_mul(36)
        }
        t => return Err(err(format!("ggml type {t} is not read by inkling-engine"))),
    };
    bytes.ok_or_else(|| err("tensor size overflows"))
}

fn half_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let man = u32::from(h & 0x3ff);
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, m) => {
            // subnormal half: normalise
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
        (31, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// Dequantizes `rows` of a 2-D tensor whose rows hold `cols` values.
///
/// # Errors
/// NVFP4 and any other type this function does not dequantize (`tensor_len`
/// sizes NVFP4, but only `F32`, `F16`, `BF16` and `Q8_0` are read here), `cols` that is
/// not whole blocks, a reversed `rows` range (`end < start`), or bytes that do
/// not cover the rows.
pub fn read_rows(
    bytes: &[u8],
    ggml_type: u32,
    cols: usize,
    rows: Range<usize>,
) -> Result<Vec<f32>> {
    if rows.end < rows.start {
        return Err(err(format!(
            "row range {}..{} is reversed",
            rows.start, rows.end
        )));
    }
    let row_bytes =
        usize::try_from(tensor_len(ggml_type, cols as u64)?).map_err(|_| err("row too large"))?;
    let start = rows
        .start
        .checked_mul(row_bytes)
        .ok_or_else(|| err("row offset overflows"))?;
    let end = rows
        .end
        .checked_mul(row_bytes)
        .ok_or_else(|| err("row offset overflows"))?;
    let src = bytes
        .get(start..end)
        .ok_or_else(|| err("tensor bytes end before the requested rows"))?;
    let mut out = Vec::with_capacity(cols * (rows.end - rows.start));
    match ggml_type {
        GGML_F32 => out.extend(
            src.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c)),
        ),
        GGML_BF16 => out.extend(
            src.as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16)),
        ),
        GGML_F16 => out.extend(
            src.as_chunks::<2>()
                .0
                .iter()
                .map(|c| half_to_f32(u16::from_le_bytes(*c))),
        ),
        GGML_Q8_0 => {
            for block in src.as_chunks::<Q8_BYTES>().0 {
                let d = half_to_f32(u16::from_le_bytes([block[0], block[1]]));
                out.extend(block[2..].iter().map(|q| f32::from(q.cast_signed()) * d));
            }
        }
        t => return Err(err(format!("read_rows does not dequantize ggml type {t}"))),
    }
    Ok(out)
}

/// IEEE half bits of `x` rounded to nearest, ties to even (out of range
/// becomes infinity), the inverse of the reader's half decode on halves.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "bit-field packing of a value already rounded to a half"
)]
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let r = crate::refops::round_f16(x);
    let sign = if r.is_sign_negative() { 0x8000u16 } else { 0 };
    let a = r.abs();
    if a == 0.0 {
        return sign;
    }
    if a.is_infinite() {
        return sign | 0x7c00;
    }
    if a.is_nan() {
        return sign | 0x7e00;
    }
    let bits = a.to_bits();
    let e = ((bits >> 23) & 0xff) as i32 - 127;
    if e < -14 {
        // subnormal half: an exact multiple of 2^-24
        return sign | (a * 2f32.powi(24)) as u16;
    }
    sign | (((e + 15) as u16) << 10) | ((bits >> 13) & 0x3ff) as u16
}

/// ggml's `Q8_0` encoding of `x` (whole blocks of 32): per block
/// `d = amax / 127` stored as f16, then `round(x / d)` as i8. For synthetic
/// test weights (a test-only helper): it rounds ties to even where ggml
/// rounds them away from zero.
///
/// # Errors
/// A length that is not whole blocks.
#[expect(
    clippy::cast_possible_truncation,
    reason = "quants are clamped to the i8 range first"
)]
pub fn quantize_q8_0(x: &[f32]) -> Result<Vec<u8>> {
    if !x.len().is_multiple_of(Q8_BLOCK) {
        return Err(err(format!("{} values are not whole Q8_0 blocks", x.len())));
    }
    let mut out = Vec::with_capacity(x.len() / Q8_BLOCK * Q8_BYTES);
    for block in x.chunks(Q8_BLOCK) {
        let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend(f32_to_f16_bits(d).to_le_bytes());
        out.extend(
            block
                .iter()
                .map(|v| ((v * id).round_ties_even().clamp(-127.0, 127.0) as i8).cast_unsigned()),
        );
    }
    Ok(out)
}

#[cfg_attr(
    not(all(feature = "candle", target_os = "macos")),
    allow(dead_code, reason = "only the macOS Metal path calls it")
)]
/// Little-endian f32 `bytes` as BF16 bytes when every value is exactly a
/// BF16 value (its low 16 bits zero), else `None`. Mainline's F32 loop
/// controllers are all exact (they hold the unsloth file's BF16 values, Spec
/// B Task 7), so they narrow losslessly to half the bytes.
#[must_use]
pub(crate) fn bf16_exact(bytes: &[u8]) -> Option<Vec<u8>> {
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for c in bytes.as_chunks::<4>().0 {
        let b = u32::from_le_bytes(*c);
        if b & 0xffff != 0 {
            return None;
        }
        out.extend_from_slice(&u16::try_from(b >> 16).ok()?.to_le_bytes());
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_exact_narrows_only_when_every_value_survives() {
        let exact = [
            1.0f32,
            -2.5,
            0.0,
            -0.0,
            f32::INFINITY,
            3.140_625,
            // the negative of the smallest normal (the parentheses matter:
            // `-1.0e-30_f32.max(..)` is `-(1.0e-30.max(..))`, not BF16)
            (-1.0e-30_f32).max(f32::from_bits(0x8080_0000)),
            // the quiet NaN BF16 holds, and a subnormal BF16 holds
            f32::from_bits(0x7fc0_0000),
            f32::from_bits(0x0001_0000),
        ];
        let bytes: Vec<u8> = exact.iter().flat_map(|v| v.to_le_bytes()).collect();
        let narrow = bf16_exact(&bytes).expect("all exact");
        assert_eq!(narrow.len(), bytes.len() / 2);
        for (v, b) in exact.iter().zip(narrow.chunks(2)) {
            let back = f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16);
            assert_eq!(back.to_bits(), v.to_bits());
        }
        let mut one_off = bytes.clone();
        one_off[4] ^= 1; // the low mantissa bit of value 1
        assert!(bf16_exact(&one_off).is_none());
        let mut high_off = bytes.clone();
        high_off[5] ^= 0x80; // bit 15 of value 1, the highest one BF16 drops
        assert!(bf16_exact(&high_off).is_none());
        for (what, bits) in [
            (
                "a NaN whose payload is only in the low bits",
                0x7fc0_0001u32,
            ),
            ("a subnormal below BF16's", 0x0000_0001),
        ] {
            let mut b = bytes.clone();
            b.extend(bits.to_le_bytes());
            assert!(bf16_exact(&b).is_none(), "{what}");
        }
        assert!(bf16_exact(&bytes[..6]).is_none(), "not whole f32");
        assert_eq!(bf16_exact(&[]), Some(Vec::new()));
    }

    #[expect(
        clippy::cast_sign_loss,
        reason = "test helper stores i8 quants as their raw bytes"
    )]
    fn q8_block(d: f32, qs: &[i8; 32]) -> Vec<u8> {
        let h = f32_to_f16_bits(d);
        let mut v = h.to_le_bytes().to_vec();
        v.extend(qs.iter().map(|q| *q as u8));
        v
    }

    #[test]
    fn q8_0_block_is_scale_times_quants() {
        let mut qs = [0i8; 32];
        qs[0] = 10;
        qs[31] = -4;
        let bytes = q8_block(0.5, &qs);
        let out = read_rows(&bytes, GGML_Q8_0, 32, 0..1).unwrap();
        assert_eq!(out[0], 5.0);
        assert_eq!(out[31], -2.0);
        assert_eq!(out[1], 0.0);
    }

    #[test]
    fn q8_0_rows_are_read_by_index() {
        let mut bytes = q8_block(1.0, &[1; 32]);
        bytes.extend(q8_block(2.0, &[3; 32]));
        let out = read_rows(&bytes, GGML_Q8_0, 32, 1..2).unwrap();
        assert_eq!(out, vec![6.0; 32]);
    }

    #[test]
    fn bf16_widens_by_shifting() {
        let bytes: Vec<u8> = [1.5f32, -2.0]
            .iter()
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        assert_eq!(
            read_rows(&bytes, GGML_BF16, 2, 0..1).unwrap(),
            vec![1.5, -2.0]
        );
    }

    #[test]
    fn f32_passes_through() {
        let bytes: Vec<u8> = [0.25f32, 4.0]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        assert_eq!(
            read_rows(&bytes, GGML_F32, 2, 0..1).unwrap(),
            vec![0.25, 4.0]
        );
    }

    #[test]
    fn sizes_follow_the_type() {
        assert_eq!(tensor_len(GGML_Q8_0, 64).unwrap(), 68);
        assert_eq!(tensor_len(GGML_BF16, 10).unwrap(), 20);
        assert_eq!(tensor_len(GGML_NVFP4, 128).unwrap(), 72);
        assert!(tensor_len(GGML_Q8_0, 33).is_err());
        assert!(tensor_len(99, 8).is_err());
    }

    #[test]
    fn a_short_buffer_is_an_error_not_a_panic() {
        assert!(read_rows(&[0u8; 10], GGML_Q8_0, 32, 0..1).is_err());
    }

    #[test]
    fn a_reversed_row_range_is_an_error_not_a_panic() {
        // Built by hand: a `5..3` literal trips clippy's reversed_empty_ranges.
        let reversed = std::ops::Range { start: 5, end: 3 };
        assert!(read_rows(&[0u8; 8], GGML_F32, 0, reversed.clone()).is_err());
        assert!(read_rows(&[0u8; 8], GGML_F32, 2, reversed).is_err());
    }

    #[test]
    fn half_floats_decode_subnormals_signs_infinities_and_nan() {
        // Smallest positive subnormal: 2^-24.
        assert_eq!(
            half_to_f32(0x0001).to_bits(),
            f32::from_bits(0x3380_0000).to_bits()
        );
        // Largest subnormal: 1023 * 2^-24.
        assert_eq!(
            half_to_f32(0x03ff).to_bits(),
            (1023.0 * f32::from_bits(0x3380_0000)).to_bits()
        );
        // Negative zero keeps its sign bit.
        let neg_zero = half_to_f32(0x8000);
        assert!(neg_zero.is_sign_negative());
        assert_eq!(neg_zero.to_bits(), (-0.0_f32).to_bits());
        assert_eq!(half_to_f32(0xbc00).to_bits(), (-1.0_f32).to_bits());
        // A normal value with a non-zero mantissa, exact in f32.
        // 1365 / 4096 = 0.333_251_953_125, exact in f32.
        assert_eq!(
            half_to_f32(0x3555).to_bits(),
            (1365.0_f32 / 4096.0).to_bits()
        );
        assert_eq!(half_to_f32(0x7c00).to_bits(), f32::INFINITY.to_bits());
        assert_eq!(half_to_f32(0xfc00).to_bits(), f32::NEG_INFINITY.to_bits());
        assert!(half_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn f16_rows_widen_little_endian() {
        let bytes: Vec<u8> = [0x3c00_u16, 0xc000]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let out = read_rows(&bytes, GGML_F16, 2, 0..1).unwrap();
        let bits: Vec<u32> = out.iter().map(|v| v.to_bits()).collect();
        assert_eq!(bits, vec![1.0_f32.to_bits(), (-2.0_f32).to_bits()]);
    }

    #[test]
    fn q8_0_negative_non_power_of_two_scale_is_exact() {
        let mut bytes = 0xb555_u16.to_le_bytes().to_vec();
        bytes.extend([3u8; 32]);
        let out = read_rows(&bytes, GGML_Q8_0, 32, 0..1).unwrap();
        // Scale 0xb555 is -1365 / 4096 = -0.333_251_953_125.
        let expected = (3.0_f32 * -(1365.0_f32 / 4096.0)).to_bits();
        assert_eq!(out.len(), 32);
        assert!(out.iter().all(|v| v.to_bits() == expected));
    }

    #[test]
    fn quantize_q8_0_round_trips_through_read_rows() {
        let x: Vec<f32> = (0..64u8)
            .map(|i| (f32::from(i) * 0.37).sin() * 3.0)
            .collect();
        let bytes = quantize_q8_0(&x).unwrap();
        assert_eq!(bytes.len(), 68);
        let back = read_rows(&bytes, GGML_Q8_0, 64, 0..1).unwrap();
        for (a, b) in x.iter().zip(&back) {
            assert!((a - b).abs() <= 3.0 / 127.0, "{a} vs {b}");
        }
        assert!(quantize_q8_0(&x[..33]).is_err());
    }

    #[test]
    fn f32_to_f16_bits_inverts_half_to_f32_on_halves() {
        for h in [
            0x0000u16, 0x8000, 0x0001, 0x03ff, 0x3c00, 0xbc00, 0x3555, 0x7bff, 0x7c00,
        ] {
            assert_eq!(f32_to_f16_bits(half_to_f32(h)), h, "{h:#06x}");
        }
        assert_eq!(
            f32_to_f16_bits(1.0 + 2f32.powi(-11)),
            0x3c00,
            "ties to even"
        );
    }
}
