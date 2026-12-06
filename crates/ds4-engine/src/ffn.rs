// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The shared-expert `SwiGLU` MLP, ported from the scalar C in
//! `refs/ds4/ds4.c` (`silu`, `swiglu`, `layer_shared_ffn_one`). Weights are
//! `Q8_0` row bytes.

use crate::dense::Dense;
use crate::error::Result;
use crate::moe::{self, Experts, MoeShape};
use crate::ops::{self, sigmoid_stable};
use crate::quant::q8_0::{self, Activation};
use crate::router::Routing;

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

/// The weights and constants of one layer's FFN sublayer, borrowed from the
/// model (V4.1: `n_hc` 4, 20 Sinkhorn iterations, `hc_eps` 1e-6, `rms_eps` 1e-20).
#[derive(Debug, Clone, Copy)]
pub struct FfnLayer<'a> {
    /// Hidden size.
    pub n_embd: usize,
    /// Hyper-connection streams.
    pub n_hc: usize,
    /// Sinkhorn iterations of the hyper-connection split.
    pub sinkhorn_iters: usize,
    /// `hc_eps`.
    pub hc_eps: f32,
    /// `rms_eps` of the `ffn_norm` `RMSNorm`.
    pub rms_eps: f32,
    /// `hc_ffn_fn`: `F16`, `2 * n_hc + n_hc^2` rows of `n_hc * n_embd`.
    pub hc_fn: &'a [u16],
    /// `hc_ffn_scale`: three values.
    pub hc_scale: &'a [f32],
    /// `hc_ffn_base`: `2 * n_hc + n_hc^2` values.
    pub hc_base: &'a [f32],
    /// `ffn_norm` weight.
    pub ffn_norm: &'a [f32],
    /// Router matrix `ffn_gate_inp`.
    pub gate_inp: Dense<'a>,
    /// Routed experts in the model.
    pub n_expert: usize,
    /// Experts used per token.
    pub n_used: usize,
    /// `expert_weight_scale`.
    pub expert_weight_scale: f32,
    /// The routed expert tensors.
    pub experts: Experts<'a>,
    /// Routed expert dimensions (`n_embd`, `ff`, clamp).
    pub moe: MoeShape,
    /// Shared expert `Q8_0` gate rows.
    pub shared_gate: &'a [u8],
    /// Shared expert `Q8_0` up rows.
    pub shared_up: &'a [u8],
    /// Shared expert `Q8_0` down rows.
    pub shared_down: &'a [u8],
}

/// `layer_ffn_one` (ds4.c:13956) for one token, without directional steering:
/// hyper-connection pre-mix of `inp_hc` (`n_hc` streams, stream-major), the
/// `ffn_norm` `RMSNorm`, routed `MoE` plus shared expert, and the hyper-connection
/// post step. Returns the new `n_hc * n_embd` state.
///
/// # Errors
/// If a hash route falls outside its table or the router range.
///
/// # Panics
/// If a slice is shorter than the layer's dimensions require.
pub fn ffn_layer_one(
    layer: &FfnLayer<'_>,
    inp_hc: &[f32],
    routing: Routing<'_>,
) -> Result<Vec<f32>> {
    let (n_embd, n_hc) = (layer.n_embd, layer.n_hc);
    let hc_dim = n_embd * n_hc;
    let mix_dim = 2 * n_hc + n_hc * n_hc;

    // hc_pre_from_state_one: flat RMSNorm, F16 projection, Sinkhorn split.
    let mut flat = vec![0.0f32; hc_dim];
    ops::rms_norm_no_weight(&mut flat, &inp_hc[..hc_dim], layer.rms_eps);
    let mix = Dense::F16(layer.hc_fn).matvec(&flat, mix_dim);
    let split = ops::hc_split_sinkhorn(
        &mix,
        layer.hc_scale,
        layer.hc_base,
        n_hc,
        layer.sinkhorn_iters,
        layer.hc_eps,
    );
    let mut ffn_cur = vec![0.0f32; n_embd];
    ops::hc_weighted_sum(&mut ffn_cur, inp_hc, &split[..n_hc], n_embd);
    let post = &split[n_hc..2 * n_hc];
    let comb = &split[2 * n_hc..];

    let mut norm = vec![0.0f32; n_embd];
    ops::rms_norm_weight(&mut norm, &ffn_cur, layer.ffn_norm, layer.rms_eps);

    let routed = moe::routed_moe_one(
        &norm,
        layer.gate_inp,
        layer.n_expert,
        layer.n_used,
        routing,
        layer.expert_weight_scale,
        layer.experts,
        layer.moe,
    )?;
    let shared = shared_ffn(
        &norm,
        layer.shared_gate,
        layer.shared_up,
        layer.shared_down,
        SharedFfn {
            in_dim: n_embd,
            hidden: layer.moe.ff,
            clamp: layer.moe.clamp,
        },
    );
    let ffn_out: Vec<f32> = routed.iter().zip(&shared).map(|(a, b)| a + b).collect();

    let mut out_hc = vec![0.0f32; hc_dim];
    ops::hc_post(&mut out_hc, &ffn_out, inp_hc, post, comb, n_embd);
    Ok(out_hc)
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
