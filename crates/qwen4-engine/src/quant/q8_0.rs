// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `Q8_0`: weight rows are 34-byte blocks (f16 scale, then 32 `i8`); the
//! activation side, as in the C (`quantize_q8_0_activation`), keeps quants and
//! f32 scales in two separate arrays rather than in blocks.

use super::{f16, i32_to_f32, lrint_i8};

/// Values per block.
pub const BLOCK_VALUES: usize = 32;
/// Bytes per weight block: f16 scale plus 32 quants.
pub const BLOCK_BYTES: usize = 34;

/// Quantizes `src` (length a multiple of 32) into `Q8_0` weight blocks in `dst`.
///
/// # Panics
/// If `src.len()` is not a multiple of 32 or `dst.len() < row_bytes(src.len())`.
pub fn quantize_row(src: &[f32], dst: &mut [u8]) {
    assert_eq!(src.len() % BLOCK_VALUES, 0, "Q8_0 row length % 32 != 0");
    let nb = src.len() / BLOCK_VALUES;
    assert!(dst.len() >= nb * BLOCK_BYTES, "Q8_0 dst too short");
    for b in 0..nb {
        let chunk = &src[b * BLOCK_VALUES..(b + 1) * BLOCK_VALUES];
        let mut amax = 0.0f32;
        for &v in chunk {
            let ax = v.abs();
            if ax > amax {
                amax = ax;
            }
        }
        let d = amax / 127.0;
        let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        let off = b * BLOCK_BYTES;
        dst[off..off + 2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
        for (i, &v) in chunk.iter().enumerate() {
            dst[off + 2 + i] = lrint_i8(v * id).to_le_bytes()[0];
        }
    }
}

/// A quantized activation vector: `qs` padded to whole blocks with zeros, one
/// f32 scale per block.
#[derive(Debug, Clone, PartialEq)]
pub struct Activation {
    qs: Vec<i8>,
    scales: Vec<f32>,
}

impl Activation {
    /// `quantize_q8_0_activation`: per 32-block scale `amax / 127`, quants
    /// `lrintf(x * (1 / scale))` clamped to `[-128, 127]` (0 when the scale is 0).
    #[must_use]
    pub fn quantize(x: &[f32]) -> Self {
        let blocks = x.len().div_ceil(BLOCK_VALUES);
        let mut qs = vec![0i8; blocks * BLOCK_VALUES];
        let mut scales = Vec::with_capacity(blocks);
        for (b, chunk) in x.chunks(BLOCK_VALUES).enumerate() {
            let mut amax = 0.0f32;
            for &v in chunk {
                let ax = v.abs();
                if ax > amax {
                    amax = ax;
                }
            }
            let d = amax / 127.0;
            let id = if d == 0.0 { 0.0 } else { 1.0 / d };
            scales.push(d);
            for (i, &v) in chunk.iter().enumerate() {
                qs[b * BLOCK_VALUES + i] = lrint_i8(v * id);
            }
        }
        Self { qs, scales }
    }

    /// Builds an activation from already quantized parts.
    ///
    /// # Panics
    /// If `qs.len()` is not `scales.len() * 32`.
    #[must_use]
    pub fn from_parts(qs: Vec<i8>, scales: Vec<f32>) -> Self {
        assert_eq!(
            qs.len(),
            scales.len() * BLOCK_VALUES,
            "padded to whole blocks"
        );
        Self { qs, scales }
    }

    /// The quants, padded to whole blocks.
    #[must_use]
    pub fn qs(&self) -> &[i8] {
        &self.qs
    }

    /// One scale per block.
    #[must_use]
    pub fn scales(&self) -> &[f32] {
        &self.scales
    }
}

/// The f16 scale bits of weight block `b` in `row`.
#[must_use]
pub fn weight_scale_bits(row: &[u8], b: usize) -> u16 {
    let o = b * BLOCK_BYTES;
    u16::from_le_bytes([row[o], row[o + 1]])
}

/// The 32 quants of weight block `b` in `row`.
#[must_use]
pub fn weight_quants(row: &[u8], b: usize) -> &[u8] {
    let o = b * BLOCK_BYTES + 2;
    &row[o..o + BLOCK_VALUES]
}

/// `dot_q8_0_row` scalar branch over `n` values: per block the exact integer
/// dot, then `acc += f16(scale) * xscale * (float)dot` in block order.
#[must_use]
pub fn dot_row(row: &[u8], x: &Activation, n: usize) -> f32 {
    let blocks = n.div_ceil(BLOCK_VALUES);
    let mut acc = 0.0f32;
    for b in 0..blocks {
        let i0 = b * BLOCK_VALUES;
        let len = (n - i0).min(BLOCK_VALUES);
        let dot: i32 = weight_quants(row, b)[..len]
            .iter()
            .zip(&x.qs[i0..i0 + len])
            .map(|(&w, &q)| i32::from(w.cast_signed()) * i32::from(q))
            .sum();
        acc += f16::to_f32(weight_scale_bits(row, b)) * x.scales[b] * i32_to_f32(dot);
    }
    acc
}

/// Bytes of one weight row of `in_dim` values.
#[must_use]
pub fn row_bytes(in_dim: usize) -> usize {
    in_dim.div_ceil(BLOCK_VALUES) * BLOCK_BYTES
}

/// `matvec_q8_0_rows_prequant`: `out[r] = dot_row(row r, x)` over consecutive
/// rows of `in_dim` values held back to back in `w`.
///
/// # Panics
/// If `w` holds fewer than `out.len()` rows.
pub fn matvec(w: &[u8], x: &Activation, in_dim: usize, out: &mut [f32]) {
    let stride = row_bytes(in_dim);
    for (row, o) in w.chunks_exact(stride).zip(out.iter_mut()) {
        *o = dot_row(row, x, in_dim);
    }
    assert!(w.len() >= out.len() * stride, "weight rows");
}

/// Calls `f(i, w_i)` for the first `n` values of `row`, with
/// `w = f16(d) * (float)q` as `qwen4_ref_row`'s `DS4_TENSOR_Q8_0` branch.
#[inline]
fn for_each_value(row: &[u8], n: usize, mut f: impl FnMut(usize, f32)) {
    let (blocks, _) = row.as_chunks::<BLOCK_BYTES>();
    for (b, block) in blocks.iter().take(n / BLOCK_VALUES).enumerate() {
        let d = f16::to_f32(u16::from_le_bytes([block[0], block[1]]));
        for (j, &q) in block[2..].iter().enumerate() {
            f(b * BLOCK_VALUES + j, d * f32::from(q.cast_signed()));
        }
    }
}

/// Dequantizes `out.len()` values of `row` (a multiple of 32), as the Qwen4
/// f32 reference does.
pub fn dequant_row(row: &[u8], out: &mut [f32]) {
    for_each_value(row, out.len(), |i, w| out[i] = w);
}

/// `(float) sum_i (double)w_i * (double)x_i` over `x.len()` values (a
/// multiple of 32), in index order (`qwen4_ref_matvec_rows`), with no row
/// buffer. Unlike [`dot_row`], the activations are not quantized.
#[must_use]
pub fn dot_f64(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f64;
    for_each_value(row, x.len(), |i, w| acc += f64::from(w) * f64::from(x[i]));
    super::f64_to_f32(acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_is_34_bytes() {
        assert_eq!(BLOCK_BYTES, 2 + BLOCK_VALUES);
    }

    #[test]
    fn zero_vector_quantizes_to_scale_zero() {
        let a = Activation::quantize(&[0.0; 64]);
        assert_eq!(a.scales(), &[0.0, 0.0]);
        assert!(a.qs().iter().all(|&q| q == 0));
    }

    #[test]
    fn roundtrip_error_is_within_half_a_step() {
        let x: Vec<f32> = (0..64u8).map(|i| f32::from(i) * 0.37 - 11.0).collect();
        let a = Activation::quantize(&x);
        for (i, &v) in x.iter().enumerate() {
            let back = f32::from(a.qs()[i]) * a.scales()[i / 32];
            assert!((back - v).abs() <= a.scales()[i / 32] * 0.5 + 1e-6, "i={i}");
        }
    }

    #[test]
    fn partial_block_is_zero_padded() {
        let a = Activation::quantize(&[1.0; 40]);
        assert_eq!(a.qs().len(), 64);
        assert!(a.qs()[40..].iter().all(|&q| q == 0));
        assert_eq!(a.scales().len(), 2);
    }

    #[test]
    fn dot_of_unit_scales() {
        let mut row = vec![0u8; BLOCK_BYTES];
        row[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // scale 1.0
        row[2..].fill(2);
        let act = Activation::from_parts(vec![3; 32], vec![0.5]);
        assert_eq!(dot_row(&row, &act, 32), 1.0 * 0.5 * 192.0);
    }
}
