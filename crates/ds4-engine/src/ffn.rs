// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The shared-expert `SwiGLU` MLP, ported from the scalar C in
//! `refs/ds4/ds4.c` (`silu`, `swiglu`, `layer_shared_ffn_one`). Weights are
//! `Q8_0` row bytes.

use crate::ops::sigmoid_stable;
use crate::quant::q8_0::{self, Activation};

/// `silu`: `x * sigmoid(x)`.
#[must_use]
pub fn silu(x: f32) -> f32 {
    x * sigmoid_stable(x)
}

/// `swiglu`: `silu(gate) * up`. When `clamp > 1e-6` the gate is clamped from
/// above and the up value to `[-clamp, clamp]` first.
///
/// # Panics
/// If the slices differ in length.
pub fn swiglu(out: &mut [f32], gate: &[f32], up: &[f32], clamp: f32) {
    assert!(out.len() == gate.len() && out.len() == up.len(), "lengths");
    for ((o, &g0), &u0) in out.iter_mut().zip(gate).zip(up) {
        let (mut g, mut u) = (g0, u0);
        if clamp > 1.0e-6 {
            if g > clamp {
                g = clamp;
            }
            if u > clamp {
                u = clamp;
            }
            if u < -clamp {
                u = -clamp;
            }
        }
        *o = silu(g) * u;
    }
}

/// Dimensions of the shared expert: `in_dim` (and the output size, since the
/// down projection returns to the hidden state) and `hidden` (`n_ff_exp`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SharedFfn {
    pub in_dim: usize,
    pub hidden: usize,
    /// `swiglu_clamp_exp`; 0 disables clamping.
    pub clamp: f32,
}

/// `layer_shared_ffn_one`: quantize `x` once, project through the gate and up
/// rows, `swiglu`, then the down rows back to `in_dim` values.
///
/// # Panics
/// If a weight slice holds fewer rows than `shape` requires.
#[must_use]
pub fn shared_ffn(
    x: &[f32],
    gate_w: &[u8],
    up_w: &[u8],
    down_w: &[u8],
    shape: SharedFfn,
) -> Vec<f32> {
    let SharedFfn {
        in_dim,
        hidden,
        clamp,
    } = shape;
    let xq = Activation::quantize(&x[..in_dim]);
    let mut gate = vec![0.0f32; hidden];
    let mut up = vec![0.0f32; hidden];
    q8_0::matvec(gate_w, &xq, in_dim, &mut gate);
    q8_0::matvec(up_w, &xq, in_dim, &mut up);
    let mut mid = vec![0.0f32; hidden];
    swiglu(&mut mid, &gate, &up, clamp);
    let mq = Activation::quantize(&mid);
    let mut out = vec![0.0f32; in_dim];
    q8_0::matvec(down_w, &mq, hidden, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_limits_gate_and_up() {
        let mut out = [0.0];
        swiglu(&mut out, &[100.0], &[-100.0], 2.0);
        assert_eq!(out[0], silu(2.0) * -2.0);
    }

    #[test]
    fn zero_clamp_is_off() {
        let mut out = [0.0];
        swiglu(&mut out, &[100.0], &[3.0], 0.0);
        assert_eq!(out[0], silu(100.0) * 3.0);
    }
}
