// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The Qwen4 f32 reference's scalar and vector ops (ds4.c 68ba9aa5):
//! `sigmoid_stable` (~12812), `silu` (~12939), `qwen4_ref_softplus` (~68488),
//! `qwen4_ref_rms` (~68457), `qwen4_ref_grouped_rms` (~68464) and
//! `qwen4_ref_l2norm` (~68470). The sums of squares accumulate in f64 in
//! index order and round once; everything else is f32, left to right, never
//! contracted into an FMA.

use crate::quant::f64_to_f32;

/// `sigmoid_stable` (ds4.c:12812).
#[must_use]
pub fn sigmoid_stable(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// `x * sigmoid_stable(x)`.
#[must_use]
pub fn silu(x: f32) -> f32 {
    x * sigmoid_stable(x)
}

/// `qwen4_ref_softplus`: `x` above 20, else `log1pf(expf(x))`. Unlike the
/// V4.1 `softplus_stable` there is no second branch for `x < -20`.
#[must_use]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// `(double)n` for a vector length.
fn len_f64(n: usize) -> f64 {
    f64::from(u32::try_from(n).expect("vector length fits u32"))
}

/// f64 sum of `(double)x * x` in index order.
fn sum_sq(x: &[f32]) -> f64 {
    let mut ss = 0.0f64;
    for &v in x {
        ss += f64::from(v) * f64::from(v);
    }
    ss
}

/// `qwen4_ref_rms`: `out = x * (1 / sqrtf((float)(ss / n) + eps)) * g`,
/// with `g = 1.0` when `None`. `out`, `x` and `g` have the same length.
pub fn rms(out: &mut [f32], x: &[f32], g: Option<&[f32]>, eps: f32) {
    let scale = 1.0 / (f64_to_f32(sum_sq(x) / len_f64(x.len())) + eps).sqrt();
    for (i, (o, &v)) in out.iter_mut().zip(x).enumerate() {
        *o = v * scale * g.map_or(1.0, |g| g[i]);
    }
}

/// `qwen4_ref_grouped_rms`: [`rms`] over `groups` equal slices of `x` (and
/// of `g`).
pub fn grouped_rms(out: &mut [f32], x: &[f32], g: Option<&[f32]>, groups: usize, eps: f32) {
    let n = x.len() / groups;
    for s in 0..groups {
        let r = s * n..(s + 1) * n;
        rms(&mut out[r.clone()], &x[r.clone()], g.map(|g| &g[r]), eps);
    }
}

/// `qwen4_ref_l2norm`: `x *= 1 / sqrtf((float)ss + 1e-6f)`.
pub fn l2norm(x: &mut [f32]) {
    let scale = 1.0 / (f64_to_f32(sum_sq(x)) + 1e-6).sqrt();
    for v in x {
        *v *= scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softplus_edges() {
        assert_eq!(softplus(20.0).to_bits(), 20.0f32.exp().ln_1p().to_bits());
        assert_eq!(softplus(20.5), 20.5);
        assert_eq!(
            softplus(-30.0).to_bits(),
            (-30.0f32).exp().ln_1p().to_bits()
        );
    }

    #[test]
    fn rms_of_zero_is_zero() {
        let x = [0.0f32; 8];
        let mut out = [1.0f32; 8];
        rms(&mut out, &x, None, 1e-6);
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn rms_scales_by_inverse_root_mean_square() {
        let x = [3.0f32, 4.0];
        let g = [1.0f32, 2.0];
        let mut out = [0.0f32; 2];
        rms(&mut out, &x, Some(&g), 0.0);
        let scale = 1.0 / 12.5f32.sqrt();
        assert_eq!(out, [3.0 * scale, 4.0 * scale * 2.0]);
    }

    #[test]
    fn grouped_rms_is_rms_per_group() {
        let x = [1.0f32, 2.0, 30.0, 40.0];
        let mut a = [0.0f32; 4];
        grouped_rms(&mut a, &x, None, 2, 1e-6);
        let mut b = [0.0f32; 2];
        rms(&mut b, &x[2..], None, 1e-6);
        assert_eq!(&a[2..], &b);
    }

    #[test]
    fn l2norm_gives_unit_length() {
        let mut x = [3.0f32, 4.0];
        l2norm(&mut x);
        assert!((x[0] - 0.6).abs() < 1e-6 && (x[1] - 0.8).abs() < 1e-6);
    }
}
