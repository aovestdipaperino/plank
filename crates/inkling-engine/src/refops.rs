//! Scalar f32 reference ops for Inkling layers. Slow and obvious on purpose:
//! this is what the Metal path is checked against.

#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Sum of squares accumulated in f64, so long rows do not lose precision.
/// Each square is taken in f32 first, as ggml's CPU `rms_norm` does
/// (`sum += (ggml_float)(x*x)`): squaring in f64 instead moves the norm by an
/// ulp now and then, which was enough to flip one `Q8_0` activation code of
/// the attention input on two fixture tokens (see the task 6 report).
fn sum_sq(x: &[f32]) -> f64 {
    x.iter().map(|v| f64::from(v * v)).sum()
}

/// RMS norm of one row in place, then the optional per-channel weight.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "row lengths are far below 2^52 and the mean square is narrowed to f32 on purpose"
)]
pub fn rms_norm(x: &mut [f32], weight: Option<&[f32]>, eps: f32) {
    let ms = sum_sq(x) / x.len().max(1) as f64;
    let inv = 1.0 / (ms as f32 + eps).sqrt();
    for (i, v) in x.iter_mut().enumerate() {
        *v *= inv;
        if let Some(w) = weight {
            *v *= w[i];
        }
    }
}

/// The factor [`clip`] multiplies an (already scaled) row by:
/// `clamp(threshold / (|x| + 1e-6), 0, 1)`, as llama.cpp's `inkling2.cpp`
/// `clip` computes it. Below 1 exactly when the row is longer than the
/// threshold (less the 1e-6).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "the norm is narrowed to f32 as ggml does"
)]
pub fn clip_factor(x: &[f32], threshold: f32) -> f32 {
    let norm = sum_sq(x).sqrt() as f32 + 1e-6;
    (threshold / norm).clamp(0.0, 1.0)
}

/// Per-channel scale, then shrink the row to an L2 norm of at most
/// `threshold`. Returns the factor applied after the scale, so a caller can
/// count the rows that were actually shrunk (factor < 1).
pub fn clip(x: &mut [f32], scale: Option<&[f32]>, threshold: f32) -> f32 {
    if let Some(s) = scale {
        for (v, s) in x.iter_mut().zip(s) {
            *v *= s;
        }
    }
    let factor = clip_factor(x, threshold);
    for v in x.iter_mut() {
        *v *= factor;
    }
    factor
}

/// Causal depthwise conv with a residual. `c` is `[token][channel]`,
/// `taps[channel * n_conv + k]` with tap `n_conv - 1` on the current token.
/// `y = (c + conv) / sqrt(n_conv + 1)`.
#[must_use]
#[expect(clippy::cast_precision_loss, reason = "n_conv is a small tap count")]
pub fn conv(c: &[f32], channels: usize, tokens: usize, taps: &[f32], n_conv: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; c.len()];
    let norm = ((n_conv + 1) as f32).sqrt();
    for t in 0..tokens {
        for ch in 0..channels {
            let mut acc = 0.0f32;
            for k in 0..n_conv {
                // padded index t + k covers tokens t - (n_conv - 1) ..= t
                if let Some(src) = (t + k).checked_sub(n_conv - 1) {
                    acc += taps[ch * n_conv + k] * c[src * channels + ch];
                }
            }
            out[t * channels + ch] = (c[t * channels + ch] + acc) / norm;
        }
    }
    out
}

/// `beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)`.
#[must_use]
pub fn situ(gate: f32, up: f32, beta: f32, lb: f32) -> f32 {
    let act = beta * (gate / beta).tanh() * sigmoid(gate);
    act * if lb > 0.0 { lb * (up / lb).tanh() } else { up }
}

/// Sigmoid router: top `k` by `sigmoid(logit) + bias`, weights from the
/// unbiased probabilities, divided by their sum plus 1e-20, times `scale`.
/// A missing bias entry counts as 0, so an empty `bias` is the unbiased
/// router (llama.cpp's `exp_probs_b` is `TENSOR_NOT_REQUIRED`).
#[must_use]
pub fn route(logits: &[f32], bias: &[f32], k: usize, scale: f32) -> Vec<(usize, f32)> {
    let probs: Vec<f32> = logits.iter().map(|l| sigmoid(*l)).collect();
    let score = |i: usize| probs[i] + bias.get(i).copied().unwrap_or(0.0);
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|a, b| score(*b).total_cmp(&score(*a)));
    let top = &order[..k.min(order.len())];
    let sum: f32 = top.iter().map(|i| probs[*i]).sum::<f32>() + 1e-20;
    top.iter().map(|i| (*i, probs[*i] / sum * scale)).collect()
}

/// The relative-bias row each `[query][key]` cell reads, for `tokens`
/// queries over `kv` keys: the distance `query - key` when it is inside the
/// window (`0..extent`), else `extent`, the pad row (a zero row appended to
/// the bias table), which covers both far keys and keys after the query.
/// Row-major `[query][key]`.
///
/// This is the single definition of the bias window, shared by the scalar
/// `kq_bias` and the Metal path, so a Metal-vs-scalar comparison cannot catch
/// a mistake here. The independent, literal-valued checks are
/// `reflayer0::tests::kq_bias_gathers_by_distance_and_leaves_far_cells_with_only_the_sink`
/// (a far cell equals `-sink`) and
/// `reflayer0::tests::attend_with_a_window_of_two_sees_only_the_last_two_tokens`
/// (a far key is left out of the softmax).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "distances are below the window, a few thousand at most"
)]
pub fn rel_index(tokens: usize, kv: usize, extent: usize) -> Vec<u32> {
    let mut idx = Vec::with_capacity(tokens * kv);
    for t in 0..tokens {
        for k in 0..kv {
            let row = match t.checked_sub(k) {
                Some(dist) if dist < extent => dist,
                _ => extent,
            };
            idx.push(row as u32);
        }
    }
    idx
}

/// Softmax of `s` with one extra zero logit counted in the denominator only.
pub fn softmax_with_sink(s: &mut [f32]) {
    let m = s.iter().copied().fold(0.0f32, f32::max); // the sink logit is 0
    let mut sum = (-m).exp();
    for v in s.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    for v in s.iter_mut() {
        *v /= sum;
    }
}

/// `x` rounded to the nearest IEEE half (ties to even) and widened back.
/// Out-of-range values become infinities, as a hardware conversion does.
#[must_use]
#[expect(
    clippy::cast_possible_wrap,
    reason = "the biased exponent is an 8-bit field"
)]
pub fn round_f16(x: f32) -> f32 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let a = x.abs();
    // smallest half subnormal step is 2^-24; normal halves have 10 mantissa bits
    let exp = ((a.to_bits() >> 23) & 0xff) as i32 - 127;
    let step = 2f32.powi(if exp < -14 { -24 } else { exp - 10 });
    let q = (a / step).round_ties_even() * step;
    // the largest finite half is 65504; 65520 and above round to infinity
    let q = if q >= 65520.0 { f32::INFINITY } else { q };
    q.copysign(x)
}

/// Round-trips one row through ggml's `Q8_0` activation quantization (per 32
/// values: `d = amax / 127` stored as f16, `q = round(x / d)`), which is what
/// llama.cpp's CPU path multiplies a `Q8_0` weight with. Used only to measure
/// how much of a mismatch that quantization explains.
///
/// The rounding is ties-to-even, as the ARM NEON `quantize_row_q8_0` does
/// (`vcvtnq_s32_f32`), which is what produced the fixtures. That is platform
/// dependent: AVX also rounds ties to even (`_MM_ROUND_NEAREST`), but ggml's
/// scalar `quantize_row_q8_0_ref` uses `roundf`, ties away from zero.
pub fn q8_0_roundtrip(x: &mut [f32]) {
    for block in x.chunks_mut(32) {
        let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        let dh = round_f16(d);
        for v in block.iter_mut() {
            *v = (*v * id).round_ties_even() * dh;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_scales_to_unit_rms_then_applies_the_weight() {
        let mut x = vec![3.0f32, 4.0];
        rms_norm(&mut x, Some(&[2.0, 1.0]), 0.0);
        let r = (12.5f32).sqrt();
        assert!((x[0] - 3.0 / r * 2.0).abs() < 1e-6 && (x[1] - 4.0 / r).abs() < 1e-6);
    }

    #[test]
    fn clip_only_shrinks_rows_longer_than_the_threshold() {
        let mut long = vec![30.0f32, 40.0]; // norm 50
        clip(&mut long, None, 5.0);
        let n = (long[0] * long[0] + long[1] * long[1]).sqrt();
        assert!((n - 5.0).abs() < 1e-3, "{n}");
        let mut short = vec![0.3f32, 0.4];
        clip(&mut short, None, 5.0);
        assert_eq!(short, vec![0.3, 0.4]);
    }

    #[test]
    fn clip_above_the_threshold_returns_the_hand_computed_factor() {
        // the Q threshold 22.627417 (sqrt 512); a row of norm 50 after a
        // per-channel scale of 2 on [15, 20] -> [30, 40]
        let mut x = vec![15.0f32, 20.0];
        let f = clip(&mut x, Some(&[2.0, 2.0]), 22.627_417);
        let want = 22.627_417 / (50.0 + 1e-6);
        assert!((f - want).abs() < 1e-7, "{f} vs {want}");
        assert!((x[0] - 30.0 * want).abs() < 1e-5 && (x[1] - 40.0 * want).abs() < 1e-5);
        // the relative threshold 8 on a norm-10 row: factor 0.8
        let mut r = vec![6.0f32, 8.0];
        let f = clip(&mut r, None, 8.0);
        assert!((f - 8.0 / (10.0 + 1e-6)).abs() < 1e-7, "{f}");
        assert!(f < 1.0);
    }

    #[test]
    fn clip_below_the_threshold_has_factor_one_and_leaves_the_scaled_row() {
        let mut x = vec![3.0f32, 4.0]; // norm 5, scaled to norm 2.5
        let f = clip(&mut x, Some(&[0.5, 0.5]), 8.0);
        assert_eq!(f, 1.0);
        assert_eq!(x, vec![1.5, 2.0]);
        // exactly at the threshold the 1e-6 keeps the factor just below 1
        assert!(clip_factor(&[8.0], 8.0) < 1.0);
        assert_eq!(clip_factor(&[0.0, 0.0], 8.0), 1.0);
    }

    #[test]
    #[expect(
        clippy::identity_op,
        clippy::erasing_op,
        reason = "the brief's indexing"
    )]
    fn rel_index_is_distance_inside_the_extent_and_the_pad_row_outside() {
        let idx = rel_index(3, 3, 2); // 3 queries, 3 keys, extent 2
        // query 2: key 0 is 2 away (>= extent -> pad row 2), key 1 is 1, key 2 is 0
        assert_eq!(&idx[2 * 3..3 * 3], &[2, 1, 0]);
        // keys after the query (negative distance) are the pad row
        assert_eq!(idx[0 * 3 + 1], 2);
        assert_eq!(rel_index(3, 3, 2), vec![0, 2, 2, 1, 0, 2, 2, 1, 0]);
    }

    #[test]
    fn route_with_an_empty_bias_is_the_unbiased_router() {
        let logits = [0.0f32, 2.0, 1.0, -3.0];
        assert_eq!(
            route(&logits, &[], 2, 8.0),
            route(&logits, &[0.0; 4], 2, 8.0)
        );
    }

    #[test]
    fn conv_with_one_nonzero_tap_delays_the_signal() {
        // one channel, taps [0,0,0,1]: tap 3 is the current token
        let out = conv(&[1.0, 2.0, 3.0], 1, 3, &[0.0, 0.0, 0.0, 1.0], 4);
        // y = (c + c) / sqrt(5)
        let s = 5.0f32.sqrt();
        assert!((out[0] - 2.0 / s).abs() < 1e-6 && (out[2] - 6.0 / s).abs() < 1e-6);
        // tap 2 is the previous token
        let out = conv(&[1.0, 2.0, 3.0], 1, 3, &[0.0, 0.0, 1.0, 0.0], 4);
        assert!((out[0] - 1.0 / s).abs() < 1e-6 && (out[1] - 3.0 / s).abs() < 1e-6);
    }

    #[test]
    fn situ_is_zero_at_zero_and_bounded_in_the_up_branch() {
        assert_eq!(situ(0.0, 5.0, 4.0, 25.0), 0.0);
        let big = situ(100.0, 1e6, 4.0, 25.0);
        assert!(big <= 4.0 * 25.0 + 1e-3, "{big}");
    }

    #[test]
    fn route_picks_by_biased_score_weights_by_unbiased_probability_and_normalises() {
        // logits so that probs differ; bias flips the winner between experts 1 and 2
        let logits = [0.0f32, 2.0, 1.0, -3.0];
        let bias = [0.0f32, 0.0, 5.0, 0.0];
        let r = route(&logits, &bias, 2, 8.0);
        let ids: Vec<usize> = r.iter().map(|x| x.0).collect();
        assert!(ids.contains(&2) && ids.contains(&1));
        let sum: f32 = r.iter().map(|x| x.1).sum();
        assert!(
            (sum - 8.0).abs() < 1e-3,
            "weights normalise to 1 then scale by 8, got {sum}"
        );
    }

    #[test]
    fn softmax_with_sink_leaves_the_sink_mass_out_of_the_row() {
        let mut s = vec![0.0f32, 0.0];
        softmax_with_sink(&mut s);
        // exp(0)/(exp(0)+exp(0)+exp(0)) = 1/3 each
        assert!((s[0] - 1.0 / 3.0).abs() < 1e-6 && (s[1] - 1.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn round_f16_keeps_halves_and_rounds_the_rest_to_eleven_bits() {
        for v in [1.0f32, -2.5, 0.000_061_035_156, 65504.0, 5.960_464_5e-8] {
            assert_eq!(round_f16(v), v, "{v} is a half");
        }
        // 1 + 2^-11 is a tie between 1 and 1 + 2^-10: ties go to even (1.0)
        assert_eq!(round_f16(1.0 + 2f32.powi(-11)), 1.0);
        assert_eq!(
            round_f16(1.0 + 3.0 * 2f32.powi(-11)),
            1.0 + 2.0 * 2f32.powi(-10)
        );
        assert_eq!(round_f16(70000.0), f32::INFINITY);
    }

    #[test]
    fn q8_0_roundtrip_keeps_the_block_maximum_and_rounds_the_rest() {
        let mut x: Vec<f32> = (0..32u8).map(|i| f32::from(i) * 0.1).collect();
        x[31] = 12.7;
        q8_0_roundtrip(&mut x);
        assert!((x[31] - 12.7).abs() < 1e-2, "{}", x[31]);
        // d = 0.1, so 0.1 * i stays on the grid
        assert!((x[5] - 0.5).abs() < 1e-3, "{}", x[5]);
        let mut z = vec![0.0f32; 32];
        q8_0_roundtrip(&mut z);
        assert!(z.iter().all(|v| *v == 0.0));
    }
}
