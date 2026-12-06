// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Qwen4's partial `NeoX` M-RoPE, as the f32 reference applies it
//! (`qwen4_ref_rope`, ds4.c ~68477), with the frequency table of
//! `qwen4_rope_configure` (~7211). The C passes `context_length` (1048576)
//! as the native context, so the optional static `YaRN` band is computed over
//! 1M positions. The rotation pairs `x[i]` with `x[i + n_rot/2]` and turns
//! pair `i` by `p3[i % 3] * freq[i]`: the three M-RoPE position components
//! interleave by pair index, not by `rope.dimension_sections`. For text all
//! three are equal, so the two cannot be told apart there.

use std::f64::consts::PI;

use crate::quant::f64_to_f32;
use crate::qwen4::Config;

/// The rotary table and its magnitude scale.
#[derive(Debug, Clone, PartialEq)]
pub struct Rope {
    freq: [f32; 32],
    mscale: f32,
    n_rot: usize,
}

impl Rope {
    /// `qwen4_rope_configure`: `native_ctx` is `context_length` (1048576),
    /// as the C passes it. `yarn_factor` above 1 applies static `YaRN`
    /// (`DS4_QWEN4_YARN_FACTOR` in the C); it is never read from the
    /// environment here.
    ///
    /// # Panics
    /// If `n_rot` does not fit `u32`.
    #[must_use]
    pub fn new(n_rot: usize, base: f32, native_ctx: u32, yarn_factor: Option<f64>) -> Self {
        let rot = f64::from(u32::try_from(n_rot).expect("n_rot fits u32"));
        let half = n_rot / 2;
        let base = f64::from(base);
        let factor = yarn_factor.unwrap_or(0.0);
        let yarn = factor > 1.0 && native_ctx > 0;
        let ctx = f64::from(native_ctx);
        let (mut low, mut high) = (0.0f64, 0.0f64);
        if yarn {
            low = (rot * (ctx / (32.0 * 2.0 * PI)).ln() / (2.0 * base.ln()))
                .floor()
                .max(0.0);
            high = (rot * (ctx / (2.0 * PI)).ln() / (2.0 * base.ln()))
                .ceil()
                .min(rot - 1.0);
            #[expect(clippy::float_cmp, reason = "the C's exact `high == low` nudge")]
            if high == low {
                high += 0.001;
            }
        }
        let mut freq = [0.0f32; 32];
        for (i, slot) in (0u32..).zip(freq.iter_mut()) {
            let idx = f64::from(i);
            let mut f = if (i as usize) < half {
                base.powf(-2.0 * idx / rot)
            } else {
                0.0
            };
            if yarn && (i as usize) < half {
                // fmin(1, fmax(0, v)), in the C's order.
                let extrap = 1.0 - 1.0f64.min(0.0f64.max((idx - low) / (high - low)));
                f = (f / factor) * (1.0 - extrap) + f * extrap;
            }
            *slot = f64_to_f32(f);
        }
        let mscale = if yarn {
            f64_to_f32(0.1 * factor.ln() + 1.0)
        } else {
            1.0
        };
        Self {
            freq,
            mscale,
            n_rot,
        }
    }

    /// The table for a checkpoint's shape.
    #[must_use]
    pub fn from_config(c: &Config, yarn_factor: Option<f64>) -> Self {
        Self::new(c.n_rot, c.rope_base, c.native_ctx, yarn_factor)
    }

    /// The inverse frequencies (entries at or past `n_rot / 2` are zero).
    #[must_use]
    pub fn freq(&self) -> &[f32; 32] {
        &self.freq
    }

    /// The `YaRN` magnitude scale (1.0 without `YaRN`).
    #[must_use]
    pub fn mscale(&self) -> f32 {
        self.mscale
    }

    /// `qwen4_ref_rope`: rotates `x[i]`, `x[i + n_rot/2]` for `i < n_rot/2` by
    /// `p3[i % 3] * freq[i]`; dimensions from `n_rot` on are untouched.
    pub fn apply(&self, x: &mut [f32], p3: [u32; 3]) {
        let half = self.n_rot / 2;
        for i in 0..half {
            let theta = f64::from(p3[i % 3]) * f64::from(self.freq[i]);
            let c = f64_to_f32(theta.cos()) * self.mscale;
            let s = f64_to_f32(theta.sin()) * self.mscale;
            let x0 = x[i];
            let x1 = x[i + half];
            x[i] = x0 * c - x1 * s;
            x[i + half] = x0 * s + x1 * c;
        }
    }
}

/// Text positions (no vision span): all three M-RoPE components equal `p`.
#[must_use]
pub fn text_pos3(p: u32) -> [u32; 3] {
    [p, p, p]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_positions_repeat() {
        assert_eq!(text_pos3(5), [5, 5, 5]);
    }

    #[test]
    fn no_yarn_has_unit_mscale() {
        let r = Rope::new(64, 1e7, 1_048_576, None);
        assert_eq!(r.mscale(), 1.0);
        assert_eq!(r.freq()[0], 1.0);
        assert!(r.freq().iter().all(|&f| f > 0.0));
        // A factor of 1 or less is no YaRN, as in the C.
        assert_eq!(Rope::new(64, 1e7, 1_048_576, Some(1.0)), r);
    }

    #[test]
    fn position_zero_is_the_identity() {
        let r = Rope::new(64, 1e7, 1_048_576, None);
        let x: Vec<f32> = (0..256u16).map(|i| f32::from(i) * 0.37 - 20.0).collect();
        let mut y = x.clone();
        r.apply(&mut y, [0, 0, 0]);
        assert!(x.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn dims_past_n_rot_are_untouched() {
        let r = Rope::new(64, 1e7, 1_048_576, Some(4.0));
        let x: Vec<f32> = (0..256u16).map(|i| f32::from(i) * 0.37 - 20.0).collect();
        let mut y = x.clone();
        r.apply(&mut y, [100_000, 17, 4096]);
        assert!(
            x[64..]
                .iter()
                .zip(&y[64..])
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert_ne!(x[..64], y[..64]);
    }
}
