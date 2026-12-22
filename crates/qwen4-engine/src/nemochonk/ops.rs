// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `NemoChonk` scalar ops, after llama.cpp `build_relu_clamp`, `build_norm`
//! (`LLM_NORM`), `build_gdn_l2_norm` and the `build_trunk` read/write lambdas
//! in `src/models/nemochonk.cpp`.

use crate::qwen4::ops::rms;

/// `build_relu_clamp` then square: `relu(limit * tanh(x / limit))^2`
/// (`limit > 0`).
#[must_use]
pub fn relu_sq_clamped(x: f32, limit: f32) -> f32 {
    let y = (limit * (x / limit).tanh()).max(0.0);
    y * y
}

/// `LayerNorm` with weight and bias (`LLM_NORM`).
///
/// # Panics
/// If a slice is shorter than `x`, or `out` is.
pub fn layer_norm(out: &mut [f32], x: &[f32], w: &[f32], b: &[f32], eps: f32) {
    let n = (0..x.len()).fold(0f32, |c, _| c + 1.0);
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let scale = 1.0 / (var + eps).sqrt();
    for (i, o) in out.iter_mut().enumerate().take(x.len()) {
        *o = (x[i] - mean) * scale * w[i] + b[i];
    }
}

/// `build_gdn_l2_norm`: `x / sqrt(sum x^2 + eps)`.
pub fn l2_norm(x: &mut [f32], eps: f32) {
    let s = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
    for v in x {
        *v *= s;
    }
}

/// Static HC read: `out[d] = rms_norm(sum_s read[s] * streams[d*S + s]) * norm[d]`.
///
/// # Panics
/// If `streams` is not `out.len() * read.len()` long.
pub fn hc_read(out: &mut [f32], streams: &[f32], read: &[f32], norm: &[f32], eps: f32) {
    let s = read.len();
    let mut mixed = vec![0f32; out.len()];
    for (d, m) in mixed.iter_mut().enumerate() {
        *m = read
            .iter()
            .zip(&streams[d * s..(d + 1) * s])
            .map(|(r, v)| r * v)
            .sum();
    }
    rms(out, &mixed, Some(norm), eps);
}

/// Static HC write:
/// `streams[d*S+i] = sum_k mix[i*S+k] * streams[d*S+k] + write[i] * update[d]`.
///
/// # Panics
/// If the slice lengths disagree with `write.len()` streams.
pub fn hc_write(streams: &mut [f32], mix: &[f32], write: &[f32], update: &[f32]) {
    let s = write.len();
    for (d, old) in streams.chunks_exact_mut(s).enumerate() {
        let prev: Vec<f32> = old.to_vec();
        for (i, o) in old.iter_mut().enumerate() {
            let m: f32 = mix[i * s..(i + 1) * s]
                .iter()
                .zip(&prev)
                .map(|(a, b)| a * b)
                .sum();
            *o = m + write[i] * update[d];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relu_sq_clamps_smoothly() {
        assert_eq!(relu_sq_clamped(-3.0, 16.0), 0.0);
        let v = relu_sq_clamped(2.0, 16.0);
        let want = (16.0f32 * (2.0f32 / 16.0).tanh()).powi(2);
        assert!((v - want).abs() < 1e-6);
        assert!(relu_sq_clamped(1000.0, 16.0) <= 256.0);
    }

    #[test]
    fn l2_norm_matches_ggml_rms_trick() {
        let mut x = [3.0f32, 4.0];
        l2_norm(&mut x, 1e-6);
        assert!((x[0] - 0.6).abs() < 1e-6 && (x[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn hc_write_mixes_streams_then_adds_the_update() {
        let mut s = [1.0f32, 2.0, 3.0];
        let mix = [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.5, 0.0];
        hc_write(&mut s, &mix, &[0.1, 0.2, 0.3], &[10.0]);
        assert_eq!(s, [2.0, 5.0, 4.5]);
    }

    #[test]
    fn hc_read_weights_streams_then_rms_norms() {
        let s = [1.0f32, 1.0, 1.0, 2.0, 2.0, 2.0];
        let mut out = [0f32; 2];
        hc_read(&mut out, &s, &[1.0, 0.0, 0.0], &[1.0, 1.0], 0.0);
        let r = (2.5f32).sqrt();
        assert!((out[0] - 1.0 / r).abs() < 1e-6 && (out[1] - 2.0 / r).abs() < 1e-6);
    }

    #[test]
    fn layer_norm_centres_and_scales() {
        let mut out = [0f32; 2];
        layer_norm(&mut out, &[1.0, 3.0], &[1.0, 1.0], &[0.5, 0.5], 0.0);
        assert!((out[0] - (-1.0 + 0.5)).abs() < 1e-6 && (out[1] - 1.5).abs() < 1e-6);
    }
}
