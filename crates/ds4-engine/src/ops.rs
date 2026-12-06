// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Normalisation, hyper-connection and `RoPE` primitives of the V4 graph,
//! ported from the scalar C in `refs/ds4/ds4.c` (milestone 2b). Each function
//! names its C counterpart; `tests/kernel_parity.rs` replays them against the
//! C.
//!
//! The norms and the hyper-connection sums keep the C's exact operation order
//! and are bit-exact. The functions that call `expf`/`sinf`/`cosf`/`powf`/`logf`
//! depend on the platform libm in both implementations, so their parity is
//! checked with a few-ulp tolerance.

/// `DS4_NEG_INF`.
pub(crate) const NEG_INF: f32 = -1.0e30;

#[expect(
    clippy::cast_precision_loss,
    reason = "mirrors the C's (float) conversion of an index or position"
)]
fn u32_to_f32(v: u32) -> f32 {
    v as f32
}

#[expect(
    clippy::cast_precision_loss,
    reason = "mirrors the C's (float)uint32 of a head dimension"
)]
pub(crate) fn usize_to_f32(v: usize) -> f32 {
    v as f32
}

#[expect(
    clippy::cast_precision_loss,
    reason = "mirrors the C's (double)/(float) conversion of an element count"
)]
fn usize_to_f64(v: usize) -> f64 {
    v as f64
}

#[expect(
    clippy::cast_precision_loss,
    reason = "mirrors the C's (float)uint64 of the original context length"
)]
fn u64_to_f32(v: u64) -> f32 {
    v as f32
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "mirrors the C's (float)double narrowing"
)]
fn f64_to_f32(v: f64) -> f32 {
    v as f32
}

/// `1 / sqrtf((float)(sum(x^2) / n) + eps)` with the sum in f64, as the C.
pub(crate) fn inv_rms(x: &[f32], eps: f32) -> f32 {
    let mut ss = 0.0f64;
    for &v in x {
        ss += f64::from(v) * f64::from(v);
    }
    1.0 / (f64_to_f32(ss / usize_to_f64(x.len())) + eps).sqrt()
}

/// `rms_norm_no_weight` (ds4.c:9147).
pub fn rms_norm_no_weight(out: &mut [f32], x: &[f32], eps: f32) {
    let scale = inv_rms(x, eps);
    for (o, &v) in out.iter_mut().zip(x) {
        *o = v * scale;
    }
}

/// `rms_norm_weight` (ds4.c:9156): `x * scale * weight`, left to right.
pub fn rms_norm_weight(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    let scale = inv_rms(x, eps);
    for ((o, &v), &w) in out.iter_mut().zip(x).zip(weight) {
        *o = v * scale * w;
    }
}

/// `head_rms_norm_inplace` (ds4.c:9165): each `head_dim` slice normalised on
/// its own, no weight.
pub fn head_rms_norm(x: &mut [f32], head_dim: usize, eps: f32) {
    for head in x.chunks_mut(head_dim) {
        let scale = inv_rms(head, eps);
        for v in head {
            *v *= scale;
        }
    }
}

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

/// `hc_split_sinkhorn_one` (ds4.c:12111). `mix` and `base` hold
/// `2 * n_hc + n_hc * n_hc` values, `scale` three. Returns the same layout:
/// `pre[n_hc]`, `post[n_hc]`, then the doubly-stochastic `comb[n_hc * n_hc]`
/// (index `src + dst * n_hc`).
///
/// # Panics
/// If `n_hc` exceeds 16, the C's scratch size.
#[must_use]
pub fn hc_split_sinkhorn(
    mix: &[f32],
    scale: &[f32],
    base: &[f32],
    n_hc: usize,
    iters: usize,
    eps: f32,
) -> Vec<f32> {
    assert!(n_hc <= 16, "n_hc {n_hc} exceeds the C scratch of 16");
    let mut out = vec![0.0f32; 2 * n_hc + n_hc * n_hc];
    for i in 0..n_hc {
        let z = mix[i] * scale[0] + base[i];
        out[i] = 1.0 / (1.0 + (-z).exp()) + eps;
    }
    for i in 0..n_hc {
        let off = n_hc + i;
        let z = mix[off] * scale[1] + base[off];
        out[off] = 2.0 / (1.0 + (-z).exp());
    }

    let mut c = [0.0f32; 16 * 16];
    for dst in 0..n_hc {
        let mut row_max = NEG_INF;
        for src in 0..n_hc {
            let idx = src + dst * n_hc;
            let off = 2 * n_hc + idx;
            let v = mix[off] * scale[2] + base[off];
            c[idx] = v;
            if v > row_max {
                row_max = v;
            }
        }
        let mut row_sum = 0.0f32;
        for src in 0..n_hc {
            let idx = src + dst * n_hc;
            let v = (c[idx] - row_max).exp();
            c[idx] = v;
            row_sum += v;
        }
        let inv = 1.0 / row_sum;
        for src in 0..n_hc {
            let idx = src + dst * n_hc;
            c[idx] = c[idx] * inv + eps;
        }
    }

    normalise_columns(&mut c, n_hc, eps);
    for _ in 1..iters {
        normalise_rows(&mut c, n_hc, eps);
        normalise_columns(&mut c, n_hc, eps);
    }
    out[2 * n_hc..].copy_from_slice(&c[..n_hc * n_hc]);
    out
}

/// For each `src`, divide the column `c[src + dst * n_hc]` over `dst` by its
/// sum plus `eps`.
fn normalise_columns(c: &mut [f32], n_hc: usize, eps: f32) {
    for src in 0..n_hc {
        let mut sum = 0.0f32;
        for dst in 0..n_hc {
            sum += c[src + dst * n_hc];
        }
        let inv = 1.0 / (sum + eps);
        for dst in 0..n_hc {
            c[src + dst * n_hc] *= inv;
        }
    }
}

/// For each `dst`, divide the row `c[src + dst * n_hc]` over `src` by its sum
/// plus `eps`.
fn normalise_rows(c: &mut [f32], n_hc: usize, eps: f32) {
    for dst in 0..n_hc {
        let mut sum = 0.0f32;
        for src in 0..n_hc {
            sum += c[src + dst * n_hc];
        }
        let inv = 1.0 / (sum + eps);
        for src in 0..n_hc {
            c[src + dst * n_hc] *= inv;
        }
    }
}

/// `hc_weighted_sum_one` (ds4.c:12192): collapse the `n_hc` streams of `x`
/// (stream-major, `n_embd` each) with `weights`.
pub fn hc_weighted_sum(out: &mut [f32], x: &[f32], weights: &[f32], n_embd: usize) {
    for (d, o) in out.iter_mut().enumerate().take(n_embd) {
        let mut acc = 0.0f32;
        for (h, &w) in weights.iter().enumerate() {
            acc += x[h * n_embd + d] * w;
        }
        *o = acc;
    }
}

/// `hc_post_one` (ds4.c:12291): inject the block output and mix the previous
/// streams through `comb`, addressed `[dst + src * n_hc]`.
pub fn hc_post(
    out_hc: &mut [f32],
    block_out: &[f32],
    residual_hc: &[f32],
    post: &[f32],
    comb: &[f32],
    n_embd: usize,
) {
    let n_hc = post.len();
    for dst in 0..n_hc {
        for d in 0..n_embd {
            let mut acc = block_out[d] * post[dst];
            for src in 0..n_hc {
                acc += comb[dst + src * n_hc] * residual_hc[src * n_embd + d];
            }
            out_hc[dst * n_embd + d] = acc;
        }
    }
}

/// The streams' collapse weights of the output head (`output_hc_head_one`,
/// ds4.c:16395): `sigmoid(pre * scale0 + base) + eps` per stream. `pre` is the
/// F16 projection of the normalised flat state, computed by the caller.
#[must_use]
pub fn output_hc_weights(pre: &[f32], scale0: f32, base: &[f32], eps: f32) -> Vec<f32> {
    pre.iter()
        .zip(base)
        .map(|(&p, &b)| sigmoid_stable(p * scale0 + b) + eps)
        .collect()
}

/// Per-model `RoPE` constants (`g_ds4_shape`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeShape {
    pub freq_base: f32,
    pub scale_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    /// `compress_rope_freq_base`; compressed layers use it when positive.
    pub compress_freq_base: f32,
    pub orig_ctx: u64,
}

impl RopeShape {
    /// `DS4_SHAPE_FLASH41` (ds4.c:640).
    pub const FLASH41: Self = Self {
        freq_base: 10000.0,
        scale_factor: 16.0,
        beta_fast: 32.0,
        beta_slow: 1.0,
        compress_freq_base: 160_000.0,
        orig_ctx: 65536,
    };
}

/// Arguments of `rope_tail_ext_inplace` for one layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeParams {
    pub n_ctx_orig: u64,
    pub freq_base: f32,
    pub freq_scale: f32,
    pub ext_factor: f32,
    pub attn_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
}

impl RopeParams {
    /// `layer_rope_freq_base`, `layer_rope_freq_scale` and the `YaRN`
    /// attention-factor compensation of `rope_tail_layer_inplace`
    /// (ds4.c:12685). `compressed` is "this layer's compress ratio is not 0".
    #[must_use]
    pub fn for_layer(shape: &RopeShape, compressed: bool) -> Self {
        let freq_base = if compressed && shape.compress_freq_base > 0.0 {
            shape.compress_freq_base
        } else {
            shape.freq_base
        };
        let freq_scale = if !compressed || shape.scale_factor <= 0.0 {
            1.0
        } else {
            1.0 / shape.scale_factor
        };
        let ext_factor = if compressed && shape.scale_factor > 1.0 {
            1.0
        } else {
            0.0
        };
        let mut attn_factor = 1.0f32;
        if ext_factor != 0.0 && freq_scale > 0.0 {
            attn_factor /= 1.0 + 0.1 * (1.0 / freq_scale).ln();
        }
        Self {
            n_ctx_orig: if compressed { shape.orig_ctx } else { 0 },
            freq_base,
            freq_scale,
            ext_factor,
            attn_factor,
            beta_fast: shape.beta_fast,
            beta_slow: shape.beta_slow,
        }
    }
}

fn yarn_ramp(low: f32, high: f32, i0: u32) -> f32 {
    let y = (u32_to_f32(i0 / 2) - low) / (high - low).max(0.001);
    1.0 - y.clamp(0.0, 1.0)
}

fn yarn_corr_dim(n_dims: u32, n_ctx_orig: u64, n_rot: f32, base: f32) -> f32 {
    u32_to_f32(n_dims) * (u64_to_f32(n_ctx_orig) / (n_rot * 2.0 * std::f32::consts::PI)).ln()
        / (2.0 * base.ln())
}

fn yarn_corr_dims(
    n_dims: u32,
    n_ctx_orig: u64,
    freq_base: f32,
    beta_fast: f32,
    beta_slow: f32,
) -> [f32; 2] {
    let start = yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, freq_base).floor();
    let end = yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, freq_base).ceil();
    [start.max(0.0), end.min(u32_to_f32(n_dims - 1))]
}

/// `rope_tail_ext_inplace` (ds4.c:12621): rotate the last `n_rot` values of
/// each `head_dim` slice of `x`; `inverse` negates the sine (rotating the
/// attention output back before the grouped output projection).
///
/// # Panics
/// If `n_rot` or an index within it does not fit `u32`.
pub fn rope_tail(
    x: &mut [f32],
    head_dim: usize,
    n_rot: usize,
    pos: u32,
    params: &RopeParams,
    inverse: bool,
) {
    let n_nope = head_dim - n_rot;
    let n_rot_u32 = u32::try_from(n_rot).expect("n_rot fits u32");
    let theta_scale = params.freq_base.powf(-2.0 / u32_to_f32(n_rot_u32));
    let sin_sign = if inverse { -1.0f32 } else { 1.0 };
    let corr_dims = if params.ext_factor == 0.0 {
        [0.0, 0.0]
    } else {
        yarn_corr_dims(
            n_rot_u32,
            params.n_ctx_orig,
            params.freq_base,
            params.beta_fast,
            params.beta_slow,
        )
    };

    for head in x.chunks_mut(head_dim) {
        let tail = &mut head[n_nope..];
        let mut theta_extrap = u32_to_f32(pos);
        for i in (0..n_rot).step_by(2) {
            let theta_interp = params.freq_scale * theta_extrap;
            let mut theta = theta_interp;
            let mut mscale = params.attn_factor;
            if params.ext_factor != 0.0 {
                let i_u32 = u32::try_from(i).expect("index fits u32");
                let ramp_mix = yarn_ramp(corr_dims[0], corr_dims[1], i_u32) * params.ext_factor;
                theta = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
                mscale *= 1.0 + 0.1 * (1.0 / params.freq_scale).ln();
            }
            let c = theta.cos() * mscale;
            let s = sin_sign * theta.sin() * mscale;
            let x0 = tail[i];
            let x1 = tail[i + 1];
            tail[i] = x0 * c - x1 * s;
            tail[i + 1] = x0 * s + x1 * c;
            theta_extrap *= theta_scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_vector_normalises_to_zero() {
        let mut out = [1.0f32; 4];
        rms_norm_no_weight(&mut out, &[0.0; 4], 1.0e-20);
        assert_eq!(out, [0.0; 4]);
    }

    #[test]
    fn unit_rms_after_norm() {
        let x = [3.0f32, -4.0, 5.0, 12.0];
        let mut out = [0.0f32; 4];
        rms_norm_no_weight(&mut out, &x, 1.0e-6);
        let ms: f32 = out.iter().map(|v| v * v).sum::<f32>() / 4.0;
        assert!((ms - 1.0).abs() < 1.0e-4, "{ms}");
    }

    #[test]
    fn sigmoid_is_symmetric_and_bounded() {
        assert!((sigmoid_stable(0.0) - 0.5).abs() < f32::EPSILON);
        let a = sigmoid_stable(7.0);
        let b = sigmoid_stable(-7.0);
        assert!((a + b - 1.0).abs() < 1.0e-6);
        assert_eq!(sigmoid_stable(-200.0), 0.0);
        assert_eq!(sigmoid_stable(200.0), 1.0);
    }

    #[test]
    fn sinkhorn_comb_is_nearly_doubly_stochastic() {
        let mix: Vec<f32> = (0..24).map(|i| u32_to_f32(i) * 0.1 - 1.0).collect();
        let base = vec![0.0f32; 24];
        let out = hc_split_sinkhorn(&mix, &[1.0, 1.0, 1.0], &base, 4, 20, 1.0e-6);
        let comb = &out[8..];
        for dst in 0..4 {
            let row: f32 = (0..4).map(|s| comb[s + dst * 4]).sum();
            assert!((row - 1.0).abs() < 1.0e-3, "row {dst} {row}");
        }
        for src in 0..4 {
            let col: f32 = (0..4).map(|d| comb[src + d * 4]).sum();
            assert!((col - 1.0).abs() < 1.0e-3, "col {src} {col}");
        }
    }

    #[test]
    fn rope_pos_zero_is_identity_when_not_compressed() {
        let p = RopeParams::for_layer(&RopeShape::FLASH41, false);
        let mut x: Vec<f32> = (0..512).map(|i| u32_to_f32(i) * 0.01).collect();
        let before = x.clone();
        rope_tail(&mut x, 512, 64, 0, &p, false);
        assert_eq!(x, before);
    }

    #[test]
    fn rope_inverse_undoes_forward() {
        let p = RopeParams::for_layer(&RopeShape::FLASH41, false);
        let mut x: Vec<f32> = (0..512).map(|i| u32_to_f32(i) * 0.01).collect();
        let before = x.clone();
        rope_tail(&mut x, 512, 64, 37, &p, false);
        rope_tail(&mut x, 512, 64, 37, &p, true);
        for (a, b) in x.iter().zip(&before) {
            assert!((a - b).abs() < 1.0e-4, "{a} {b}");
        }
    }

    #[test]
    fn compressed_layer_uses_long_context_constants() {
        let p = RopeParams::for_layer(&RopeShape::FLASH41, true);
        assert!((p.freq_base - 160_000.0).abs() < f32::EPSILON);
        assert!((p.freq_scale - 1.0 / 16.0).abs() < f32::EPSILON);
        assert!((p.ext_factor - 1.0).abs() < f32::EPSILON);
        assert_eq!(p.n_ctx_orig, 65536);
    }
}
