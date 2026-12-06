// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The routed mixture of experts for one token, ported from the scalar C in
//! `refs/ds4/ds4.c` (`layer_routed_moe_one`): `IQ2_XXS` gate and up
//! projections of the `Q8_K`-quantized input, a clamped `SwiGLU` scaled by the
//! router weight, then the `Q2_K` down projections accumulated per output row
//! in slot order.

use crate::dense::Dense;
use crate::error::Result;
use crate::ffn::silu;
use crate::quant::{iq2_xxs, q2_k, q8_k};
use crate::router::{self, Routing, Selection};

/// The three stacked expert tensors in GGUF layout: expert `e`'s matrix is
/// the `e`-th contiguous slab of rows.
#[derive(Debug, Clone, Copy)]
pub struct Experts<'a> {
    /// `ffn_gate_exps`: `IQ2_XXS`, `[n_embd, ff, n_expert]`.
    pub gate: &'a [u8],
    /// `ffn_up_exps`: `IQ2_XXS`, `[n_embd, ff, n_expert]`.
    pub up: &'a [u8],
    /// `ffn_down_exps`: `Q2_K`, `[ff, n_embd, n_expert]`.
    pub down: &'a [u8],
}

/// Dimensions of the routed experts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeShape {
    /// Hidden size: the input and output width (`n_embd`).
    pub n_embd: usize,
    /// Expert hidden size (`n_ff_exp`).
    pub ff: usize,
    /// `swiglu_clamp_exp`; 0 disables clamping.
    pub clamp: f32,
}

/// `layer_routed_moe_one` after selection: run the experts of `sel` over `x`
/// and return the weighted sum (`n_embd` values).
///
/// # Panics
/// If `n_embd` or `ff` is not a multiple of 256, or a tensor holds fewer
/// bytes than the selected experts need.
#[must_use]
pub fn routed_moe(x: &[f32], sel: &Selection, experts: Experts<'_>, shape: MoeShape) -> Vec<f32> {
    let MoeShape { n_embd, ff, clamp } = shape;
    assert!(
        n_embd % 256 == 0 && ff % 256 == 0,
        "routed expert dims are not QK_K aligned"
    );
    let gate_rb = n_embd / iq2_xxs::BLOCK_VALUES * iq2_xxs::BLOCK_BYTES;
    let down_rb = ff / q2_k::BLOCK_VALUES * q2_k::BLOCK_BYTES;
    let xq = q8_k::quantize_row(&x[..n_embd]);

    let mut midq: Vec<Vec<u8>> = Vec::with_capacity(sel.experts.len());
    for (&e, &weight) in sel.experts.iter().zip(&sel.weights) {
        let slab = e * ff * gate_rb;
        let gate = &experts.gate[slab..slab + ff * gate_rb];
        let up = &experts.up[slab..slab + ff * gate_rb];
        let mid: Vec<f32> = gate
            .chunks_exact(gate_rb)
            .zip(up.chunks_exact(gate_rb))
            .map(|(g, u)| {
                let mut g = iq2_xxs::dot_q8_k(g, &xq, n_embd);
                let mut u = iq2_xxs::dot_q8_k(u, &xq, n_embd);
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
                silu(g) * u * weight
            })
            .collect();
        midq.push(q8_k::quantize_row(&mid));
    }

    let mut out = vec![0.0f32; n_embd];
    for (row, o) in out.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for (&e, mq) in sel.experts.iter().zip(&midq) {
            let start = (e * n_embd + row) * down_rb;
            acc += q2_k::dot_q8_k(&experts.down[start..start + down_rb], mq, ff);
        }
        *o = acc;
    }
    out
}

/// `layer_routed_moe_one`: route `x` (`n_expert` router rows, `n_used`
/// experts, weights summing to `scale`), then [`routed_moe`].
///
/// # Errors
/// If a hash lookup falls outside its table or the router range.
///
/// # Panics
/// As [`routed_moe`].
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the C's layer, token and shape inputs one for one"
)]
pub fn routed_moe_one(
    x: &[f32],
    gate_inp: Dense<'_>,
    n_expert: usize,
    n_used: usize,
    routing: Routing<'_>,
    scale: f32,
    experts: Experts<'_>,
    shape: MoeShape,
) -> Result<Vec<f32>> {
    let sel = router::route(x, gate_inp, n_expert, n_used, routing, scale)?;
    Ok(routed_moe(x, &sel, experts, shape))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_weights_give_zero_output() {
        let (n_embd, ff) = (256, 256);
        let gate = vec![0u8; ff * iq2_xxs::BLOCK_BYTES];
        let down = vec![0u8; n_embd * q2_k::BLOCK_BYTES];
        let sel = Selection {
            experts: vec![0],
            weights: vec![1.5],
        };
        let out = routed_moe(
            &vec![1.0; n_embd],
            &sel,
            Experts {
                gate: &gate,
                up: &gate,
                down: &down,
            },
            MoeShape {
                n_embd,
                ff,
                clamp: 10.0,
            },
        );
        assert!(out.iter().all(|&v| v == 0.0));
    }
}
