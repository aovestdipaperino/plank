// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `matvec_any` (ds4.c:10244): the dense F32 / F16 / `Q8_0` matrix-vector
//! dispatch used by the auxiliary projections (compressor, indexer).

use crate::quant::{f16, q8_0};

/// One weight matrix, `out_dim` rows of `x.len()` values, row-major.
#[derive(Debug, Clone, Copy)]
pub enum Dense<'a> {
    /// `matvec_f32`: accumulates in f64.
    F32(&'a [f32]),
    /// `matvec_f16` (scalar branch of `dot_f16_row`).
    F16(&'a [u16]),
    /// `matvec_q8_0`: the activation is quantized to `Q8_0` first.
    Q8_0(&'a [u8]),
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "mirrors the C's (float)double narrowing of the f64 accumulator"
)]
fn f64_to_f32(v: f64) -> f32 {
    v as f32
}

impl Dense<'_> {
    /// `out[o] = row_o . x` for `o` in `0..out_dim`.
    ///
    /// # Panics
    /// If the matrix holds fewer than `out_dim` rows of `x.len()` values.
    #[must_use]
    pub fn matvec(&self, x: &[f32], out_dim: usize) -> Vec<f32> {
        let in_dim = x.len();
        match *self {
            Dense::F32(w) => {
                assert!(w.len() >= out_dim * in_dim, "f32 rows");
                w.chunks_exact(in_dim)
                    .take(out_dim)
                    .map(|row| {
                        let mut acc = 0.0f64;
                        for (&a, &b) in row.iter().zip(x) {
                            acc += f64::from(a) * f64::from(b);
                        }
                        f64_to_f32(acc)
                    })
                    .collect()
            }
            Dense::F16(w) => {
                assert!(w.len() >= out_dim * in_dim, "f16 rows");
                w.chunks_exact(in_dim)
                    .take(out_dim)
                    .map(|row| f16::dot_row(row, x))
                    .collect()
            }
            Dense::Q8_0(w) => {
                let act = q8_0::Activation::quantize(x);
                let mut out = vec![0.0f32; out_dim];
                q8_0::matvec(w, &act, in_dim, &mut out);
                out
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_and_f16_agree_on_exact_values() {
        let w32 = [1.0f32, 2.0, 3.0, 4.0];
        let w16: Vec<u16> = w32.iter().map(|&v| f16::from_f32(v)).collect();
        let x = [0.5f32, 0.25];
        assert_eq!(Dense::F32(&w32).matvec(&x, 2), vec![1.0, 2.5]);
        assert_eq!(Dense::F16(&w16).matvec(&x, 2), vec![1.0, 2.5]);
    }
}
