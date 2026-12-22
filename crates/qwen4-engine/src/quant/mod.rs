// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Block formats and dot-product kernels of the Qwen4 CPU path, ported from
//! the portable scalar branches of `refs/ds4/ds4.c`. Each kernel is replayed
//! against the C in `tests/kernel_parity.rs` and `tests/qwen4_kernel_parity.rs`.

pub mod bf16;
pub mod f16;
pub mod f32;
pub mod iq4_nl;
pub mod mxfp4;
pub mod q4_k;
pub mod q5_0;
pub mod q6_k;
pub mod q8_0;

/// `(float)i` for an integer partial sum. The C converts `int` to `float`
/// with the same round-to-nearest, so exactness holds only while the sum fits
/// the 24-bit mantissa, which every block-level partial does.
#[expect(
    clippy::cast_precision_loss,
    reason = "mirrors the C's (float)int; block partial sums fit f32 exactly"
)]
pub(crate) fn i32_to_f32(v: i32) -> f32 {
    v as f32
}

/// `(float)acc` for an f64 accumulator: round to nearest, as the C converts.
#[expect(
    clippy::cast_possible_truncation,
    reason = "mirrors the C's (float)double, round to nearest"
)]
pub(crate) fn f64_to_f32(acc: f64) -> f32 {
    acc as f32
}

/// `(int8_t)clamp((int)lrintf(v), -128, 127)`: round half to even, saturate.
#[expect(
    clippy::cast_possible_truncation,
    reason = "clamped to the i8 range first"
)]
pub(crate) fn lrint_i8(v: f32) -> i8 {
    v.round_ties_even().clamp(-128.0, 127.0) as i8
}

/// Little-endian `f32` at byte offset `o`.
pub(crate) fn read_f32(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// Little-endian `u16` at byte offset `o`.
pub(crate) fn read_u16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

#[cfg(test)]
mod tests {
    type Dequant = fn(&[u8], &mut [f32]);
    type Dot = fn(&[u8], &[f32]) -> f32;

    /// Deterministic bytes (xorshift), so NaN and infinite scales occur too.
    fn bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s.to_le_bytes()[0]
            })
            .collect()
    }

    #[test]
    fn dot_f64_is_dequant_then_f64_dot() {
        let n = 512;
        let formats: [(&str, usize, Dequant, Dot); 9] = [
            ("f32", 4 * n, super::f32::dequant_row, super::f32::dot_f64),
            ("f16", 2 * n, super::f16::dequant_row, super::f16::dot_f64),
            (
                "bf16",
                2 * n,
                super::bf16::dequant_row,
                super::bf16::dot_f64,
            ),
            (
                "q5_0",
                super::q5_0::row_bytes(n),
                super::q5_0::dequant_row,
                super::q5_0::dot_f64,
            ),
            (
                "q8_0",
                super::q8_0::row_bytes(n),
                super::q8_0::dequant_row,
                super::q8_0::dot_f64,
            ),
            (
                "q4_k",
                super::q4_k::row_bytes(n),
                super::q4_k::dequant_row,
                super::q4_k::dot_f64,
            ),
            (
                "q6_k",
                super::q6_k::row_bytes(n),
                super::q6_k::dequant_row,
                super::q6_k::dot_f64,
            ),
            (
                "iq4_nl",
                super::iq4_nl::row_bytes(n),
                super::iq4_nl::dequant_row,
                super::iq4_nl::dot_f64,
            ),
            (
                "mxfp4",
                super::mxfp4::row_bytes(n),
                super::mxfp4::dequant_row,
                super::mxfp4::dot_f64,
            ),
        ];
        let x: Vec<f32> = bytes(n, 99)
            .iter()
            .map(|&b| (f32::from(b) - 128.0) / 64.0)
            .collect();
        for (seed, (name, len, dequant, dot)) in (1u64..).zip(formats) {
            let row = bytes(len, seed);
            let mut w = vec![0.0f32; n];
            dequant(&row, &mut w);
            let mut acc = 0.0f64;
            for (a, b) in w.iter().zip(&x) {
                acc += f64::from(*a) * f64::from(*b);
            }
            let want = super::f64_to_f32(acc);
            assert_eq!(dot(&row, &x).to_bits(), want.to_bits(), "{name}");
        }
    }
}
