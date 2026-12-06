// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The quantize-dequantize round trips V4 applies to cache rows, ported from
//! the scalar C in `refs/ds4/ds4.c`: the E4M3 pass over the non-`RoPE` part
//! of attention KV rows (`dsv4_fp8_kv_quantize_row_inplace_cpu`) and the
//! Hadamard + FP4 pass over indexer rows (`dsv4_indexer_qat_row_inplace_cpu`).

#[expect(
    clippy::cast_possible_truncation,
    reason = "mirrors the C's (int)ceilf(...) of a small exponent"
)]
fn ceil_to_i32(f: f32) -> i32 {
    f.ceil() as i32
}

/// `ldexpf(1.0f, e)` for the exponents these quantizers produce.
fn pow2(e: i32) -> f32 {
    if e >= -126 {
        f32::from_bits(u32::try_from(e + 127).expect("normal exponent") << 23)
    } else {
        f32::from_bits(1u32 << u32::try_from(e + 149).expect("subnormal exponent"))
    }
}

/// `dsv4_e4m3fn_value_cpu`.
fn e4m3fn_value(i: u32) -> f32 {
    const EXP_SCALE: [f32; 16] = [
        0.0, 0.015_625, 0.031_25, 0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0,
        128.0, 256.0,
    ];
    let exp = ((i >> 3) & 0x0f) as usize;
    let mant = f32::from(u8::try_from(i & 0x07).expect("3-bit field"));
    if exp == 0 {
        mant * 0.001_953_125
    } else {
        (1.0 + mant * 0.125) * EXP_SCALE[exp]
    }
}

/// `dsv4_e4m3fn_dequant_cpu`: the nearest E4M3FN value, ties to even.
pub(crate) fn e4m3fn_dequant(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0 };
    let ax = x.abs().min(448.0);
    let (mut lo, mut hi) = (0u32, 126u32);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if e4m3fn_value(mid) <= ax {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let mut best = lo;
    if best < 126 {
        let best_diff = (ax - e4m3fn_value(best)).abs();
        let next_diff = (ax - e4m3fn_value(best + 1)).abs();
        if next_diff < best_diff
            || (next_diff.total_cmp(&best_diff).is_eq()
                && (best + 1).is_multiple_of(2)
                && !best.is_multiple_of(2))
        {
            best += 1;
        }
    }
    sign * e4m3fn_value(best)
}

/// `dsv4_fp8_kv_quantize_row_inplace_cpu`: every 64-value block of the first
/// `head_dim - n_rot` values is scaled by a power of two so its largest value
/// fits 448, rounded to E4M3FN and scaled back. The `RoPE` tail is untouched.
pub fn fp8_kv_quantize_row(x: &mut [f32], n_rot: usize) {
    let n_nope = x.len() - n_rot;
    for block in x[..n_nope].chunks_mut(64) {
        let mut amax = 0.0f32;
        for &v in block.iter() {
            amax = amax.max(v.abs());
        }
        let amax = amax.max(1.0e-4);
        let scale = pow2(ceil_to_i32((amax / 448.0).log2()));
        for v in block {
            let q = (*v / scale).clamp(-448.0, 448.0);
            *v = e4m3fn_dequant(q) * scale;
        }
    }
}

/// `dsv4_e2m1fn_dequant_cpu`: the nearest FP4 value, ties to even.
pub(crate) fn e2m1fn_dequant(x: f32) -> f32 {
    const VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let sign = if x < 0.0 { -1.0f32 } else { 1.0 };
    let ax = x.abs().min(6.0);
    let mut best = 0usize;
    let mut best_diff = (ax - VALUES[0]).abs();
    for (i, &v) in VALUES.iter().enumerate().skip(1) {
        let diff = (ax - v).abs();
        if diff < best_diff
            || (diff.total_cmp(&best_diff).is_eq()
                && i.is_multiple_of(2)
                && !best.is_multiple_of(2))
        {
            best = i;
            best_diff = diff;
        }
    }
    sign * VALUES[best]
}

/// The C literal `0.08838834764831845f` (1/sqrt(128)); a decimal Rust literal
/// short enough for clippy rounds one ulp away, so the bits are spelled out.
const HADAMARD_SCALE: f32 = f32::from_bits(0x3db5_04f3);

/// `dsv4_hadamard128_inplace_cpu`: the unnormalised butterfly then `1/sqrt(128)`.
fn hadamard128(x: &mut [f32]) {
    let mut stride = 1;
    while stride < 128 {
        let mut base = 0;
        while base < 128 {
            for i in 0..stride {
                let a = x[base + i];
                let b = x[base + stride + i];
                x[base + i] = a + b;
                x[base + stride + i] = a - b;
            }
            base += 2 * stride;
        }
        stride <<= 1;
    }
    for v in x.iter_mut() {
        *v *= HADAMARD_SCALE;
    }
}

/// `dsv4_fp4_act_quantize_row_inplace_cpu`: 32-value blocks, power-of-two
/// scale so the block maximum fits 6, rounded to E2M1.
fn fp4_act_quantize_row(x: &mut [f32]) {
    assert_eq!(x.len() % 32, 0, "FP4 rows are 32-aligned");
    for block in x.chunks_mut(32) {
        let mut amax = 0.0f32;
        for &v in block.iter() {
            amax = amax.max(v.abs());
        }
        let amax = amax.max(7.052_966e-38);
        let scale = pow2(ceil_to_i32((amax / 6.0).log2()));
        for v in block {
            let q = (*v / scale).clamp(-6.0, 6.0);
            *v = e2m1fn_dequant(q) * scale;
        }
    }
}

/// `dsv4_indexer_qat_row_inplace_cpu`: Hadamard rotation then FP4 round trip
/// of one 128-wide indexer row.
///
/// # Panics
/// If the row is not 128 values wide.
pub fn indexer_qat_row(x: &mut [f32]) {
    assert_eq!(x.len(), 128, "indexer rows are 128 wide");
    hadamard128(x);
    fp4_act_quantize_row(x);
}

/// `dsv4_indexer_qat_rows_inplace_cpu`: [`indexer_qat_row`] on every row.
pub fn indexer_qat_rows(x: &mut [f32]) {
    for row in x.chunks_mut(128) {
        indexer_qat_row(row);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hadamard_constant_is_the_c_literal() {
        let c: f32 = "0.08838834764831845".parse().expect("float");
        assert_eq!(c.to_bits(), HADAMARD_SCALE.to_bits());
        let c: f32 = "7.052966104933725e-38".parse().expect("float");
        assert_eq!(c.to_bits(), 7.052_966e-38f32.to_bits());
    }

    #[test]
    fn pow2_matches_powi() {
        for e in -126..=20 {
            assert_eq!(pow2(e), 2.0f32.powi(e), "{e}");
        }
        assert_eq!(pow2(-149).to_bits(), 1);
    }

    #[test]
    fn e4m3_values_are_fixed_points() {
        for i in 0..127 {
            let v = e4m3fn_value(i);
            assert_eq!(e4m3fn_dequant(v), v, "{i}");
        }
        assert_eq!(e4m3fn_dequant(1000.0), 448.0);
    }

    #[test]
    fn fp4_snaps_to_the_grid() {
        assert_eq!(e2m1fn_dequant(2.4), 2.0);
        assert_eq!(e2m1fn_dequant(2.6), 3.0);
        assert_eq!(e2m1fn_dequant(-9.0), -6.0);
    }

    #[test]
    fn fp8_leaves_the_rope_tail_alone() {
        let mut x: Vec<f32> = (0..192)
            .map(|i| f32::from(u8::try_from(i).unwrap()) * 0.37 + 0.01)
            .collect();
        let tail = x[128..].to_vec();
        fp8_kv_quantize_row(&mut x, 64);
        assert_eq!(&x[128..], &tail[..]);
    }
}
