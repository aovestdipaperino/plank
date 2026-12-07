// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! F32 weight rows (the Qwen4 router and shared-expert gate are F32
//! matrices): the `DS4_TENSOR_F32` branch of `qwen4_ref_row` is a copy.

use super::{f64_to_f32, read_f32};

/// Copies `out.len()` little-endian f32 values of `row`.
pub fn dequant_row(row: &[u8], out: &mut [f32]) {
    for (i, o) in out.iter_mut().enumerate() {
        *o = read_f32(row, 4 * i);
    }
}

/// `(float) sum_i (double)w_i * (double)x_i`, in index order.
#[must_use]
pub fn dot_f64(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f64;
    for (i, &v) in x.iter().enumerate() {
        acc += f64::from(read_f32(row, 4 * i)) * f64::from(v);
    }
    f64_to_f32(acc)
}
