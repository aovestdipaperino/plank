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
/// An unsupported type, `cols` that is not whole blocks, or bytes that do not
/// cover the rows.
pub fn read_rows(
    bytes: &[u8],
    ggml_type: u32,
    cols: usize,
    rows: Range<usize>,
) -> Result<Vec<f32>> {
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

#[cfg(test)]
mod tests {
    use super::*;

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

    /// f32 to IEEE half bits, round to nearest, enough for test scales.
    #[expect(
        clippy::cast_possible_wrap,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "test helper: bit-field extraction for small, known-range scales"
    )]
    fn f32_to_f16_bits(x: f32) -> u16 {
        let b = x.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
        let man = (b >> 13) & 0x3ff;
        if exp <= 0 {
            return sign;
        }
        sign | ((exp as u16) << 10) | man as u16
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
}
