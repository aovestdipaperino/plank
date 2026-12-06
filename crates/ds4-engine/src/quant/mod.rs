// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Block formats and dot-product kernels of the V4.1 CPU path, ported from the
//! portable scalar branches of `refs/ds4/ds4.c`. Each kernel is replayed
//! against the C in `tests/kernel_parity.rs`.

pub mod f16;
pub mod iq2_xxs;
pub mod q2_k;
pub mod q8_0;
pub mod q8_k;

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

/// Little-endian `u32` at byte offset `o`.
pub(crate) fn read_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
