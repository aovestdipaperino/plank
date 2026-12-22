// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `NemoChonk` FFNs: dense `relu^2` and the latent `MoE` (`build_moe` in
//! llama.cpp `src/models/nemochonk.cpp`, `build_moe_ffn` in `llama-graph.cpp`).

use super::model::{DenseW, Model, MoeW, Tensor};
use super::ops::relu_sq_clamped;
use crate::error::Result;
use crate::qwen4::ops::{rms, sigmoid_stable};
use crate::qwen4::pool::Pool;

/// Floor on the summed routing weights (`build_moe_ffn`'s clamp).
const WEIGHT_SUM_FLOOR: f32 = 6.103_515_6e-5;

/// Dense FFN: `down(relu_sq(up(x)))`.
///
/// # Errors
/// If a weight cannot be read.
pub fn dense(m: &Model, pool: &Pool, w: &DenseW, x: &[f32], out: &mut [f32]) -> Result<()> {
    up_down(m, pool, &w.up, &w.down, x, out)
}

fn up_down(
    m: &Model,
    pool: &Pool,
    up: &Tensor,
    down: &Tensor,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let limit = m.config().relu_clamp;
    let up = m.rows(up)?;
    let mut h = vec![0f32; up.rows];
    pool.matvec(&up, x, &mut h);
    for v in &mut h {
        *v = relu_sq_clamped(*v, limit);
    }
    pool.matvec(&m.rows(down)?, &h, out);
    Ok(())
}

/// Router: top-`k` expert ids by `sigmoid(logit) + bias`, weights =
/// normalized unbiased probs * scale.
///
/// Ties pick the lower expert index first; ggml's argsort is not stable, but
/// exact ties are measure-zero in practice.
#[must_use]
pub fn route(logits: &[f32], bias: &[f32], k: usize, scale: f32) -> Vec<(usize, f32)> {
    let probs: Vec<f32> = logits.iter().map(|&l| sigmoid_stable(l)).collect();
    let mut ids: Vec<usize> = (0..probs.len()).collect();
    ids.sort_by(|&a, &b| (probs[b] + bias[b]).total_cmp(&(probs[a] + bias[a])));
    ids.truncate(k);
    let sum = ids
        .iter()
        .map(|&e| probs[e])
        .sum::<f32>()
        .max(WEIGHT_SUM_FLOOR);
    ids.into_iter()
        .map(|e| (e, probs[e] / sum * scale))
        .collect()
}

/// Latent `MoE`. `x` is the FFN read, `routed` the `MoE` shortcut read; writes
/// `out` (`n_embd`).
///
/// # Errors
/// If a weight cannot be read.
pub fn moe(
    m: &Model,
    pool: &Pool,
    w: &MoeW,
    x: &[f32],
    routed: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let cfg = m.config();
    let gate = m.rows(&w.gate)?;
    let mut logits = vec![0f32; gate.rows];
    pool.matvec(&gate, routed, &mut logits);
    let picks = route(
        &logits,
        &m.f32s(&w.bias)?,
        cfg.n_expert_used,
        cfg.expert_scale,
    );

    let down = m.rows(&w.latent_down)?;
    let mut latent = vec![0f32; down.rows];
    pool.matvec(&down, routed, &mut latent);

    let mut acc = vec![0f32; latent.len()];
    for (expert, weight) in picks {
        let up = m.expert(&w.up_exps, expert)?;
        let mut hidden = vec![0f32; up.rows];
        pool.matvec(&up, &latent, &mut hidden);
        for v in &mut hidden {
            *v = relu_sq_clamped(*v, cfg.relu_clamp);
        }
        let dn = m.expert(&w.down_exps, expert)?;
        let mut yv = vec![0f32; dn.rows];
        pool.matvec(&dn, &hidden, &mut yv);
        for (a, v) in acc.iter_mut().zip(&yv) {
            *a += weight * v;
        }
    }
    let mut normed = vec![0f32; acc.len()];
    rms(
        &mut normed,
        &acc,
        Some(&m.f32s(&w.routed_norm)?),
        cfg.rms_eps,
    );

    let mut shared = vec![0f32; out.len()];
    up_down(m, pool, &w.up_sh, &w.down_sh, x, &mut shared)?;
    let mut lifted = vec![0f32; out.len()];
    pool.matvec(&m.rows(&w.latent_up)?, &normed, &mut lifted);
    for (o, (s, l)) in out.iter_mut().zip(shared.iter().zip(&lifted)) {
        *o = s + l;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_uses_biased_selection_but_unbiased_weights() {
        let logits = [0.0f32, 2.0, -1.0, 1.0];
        let bias = [5.0f32, 0.0, 0.0, 0.0];
        let r = route(&logits, &bias, 2, 1.0);
        let ids: Vec<usize> = r.iter().map(|p| p.0).collect();
        assert_eq!(ids, [0, 1]);
        let p0 = 0.5f32;
        let p1 = 1.0 / (1.0 + (-2.0f32).exp());
        assert!((r[0].1 - p0 / (p0 + p1)).abs() < 1e-6);
    }
}
