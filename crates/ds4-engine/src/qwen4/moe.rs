// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The mixture-of-experts block of the Qwen4 f32 reference (ds4.c 68ba9aa5):
//! `qwen4_ref_moe` (~68840).

use crate::error::Result;
use crate::quant::f64_to_f32;
use crate::qwen4::Config;
use crate::qwen4::model::{FfnWeights, Model};
use crate::qwen4::ops::{sigmoid_stable, silu};
use crate::qwen4::pool::{MatvecJob, Pool};

/// The router's choice: experts in selection order and their renormalised
/// weights.
#[derive(Debug, Clone, PartialEq)]
pub struct Route {
    pub experts: Vec<usize>,
    pub weights: Vec<f32>,
}

/// The f64 softmax of `qwen4_ref_moe`: `mx` is the largest logit,
/// `prob[e] = exp((double)logit - mx)`, summed in order, then divided.
fn probs(logits: &[f32]) -> Vec<f64> {
    let mut mx = f64::MIN;
    for &l in logits {
        if f64::from(l) > mx {
            mx = f64::from(l);
        }
    }
    let mut prob: Vec<f64> = logits.iter().map(|&l| (f64::from(l) - mx).exp()).collect();
    let sum: f64 = prob.iter().fold(0.0, |acc, &p| acc + p);
    for p in &mut prob {
        *p /= sum;
    }
    prob
}

/// `(float)(prob[e] / wsum)` per expert, `wsum` the f64 sum of the chosen
/// probabilities in selection order.
fn renormalised(prob: &[f64], experts: Vec<usize>) -> Route {
    let wsum = experts.iter().fold(0.0f64, |acc, &e| acc + prob[e]);
    let weights = experts
        .iter()
        .map(|&e| f64_to_f32(prob[e] / wsum))
        .collect();
    Route { experts, weights }
}

/// f64 softmax over the logits, top `k` by repeated argmax over the f64
/// probabilities (strict `>`, so the lower id wins a tie, as in the C;
/// distinct logits can round to equal probabilities), weights
/// `prob / sum(selected prob)` as f32. Pure; CI-testable on recorded logits.
///
/// # Panics
/// If `k` exceeds the expert count.
#[must_use]
pub fn route(logits: &[f32], k: usize) -> Route {
    let prob = probs(logits);
    let mut experts: Vec<usize> = Vec::with_capacity(k);
    for _ in 0..k {
        let mut best: Option<usize> = None;
        for (e, &p) in prob.iter().enumerate() {
            if !experts.contains(&e) && best.is_none_or(|b| p > prob[b]) {
                best = Some(e);
            }
        }
        experts.push(best.expect("the router selected more experts than available"));
    }
    renormalised(&prob, experts)
}

/// `qwen4_ref_moe`: the router (F32 matvec) and [`route`], then per chosen
/// expert `y = down(silu(gate(x)) * up(x))`, accumulated as
/// `out[d] += wgt * y[d]` serially in selection order from 0.0; then the
/// shared expert, `out[d] += sigmoid(gate_inp_shexp . x) * y_shexp[d]`.
/// `pin` replaces the router's choice (diagnostics); its weights are the
/// pinned experts' probabilities renormalised the same way.
///
/// Independent matvecs share dispatches (router, the 16 expert gate/up and
/// the shared gate/up/gate-input; then the 8 expert downs with the shared
/// down); no value depends on the thread count.
///
/// # Errors
/// `Error::Io` when a weight cannot be read.
///
/// # Panics
/// If `x` or `out` do not have the configured width, or a pool worker
/// panics.
pub fn step(
    m: &Model,
    pool: &Pool,
    weights: &FfnWeights,
    cfg: &Config,
    x: &[f32],
    out: &mut [f32],
    pin: Option<&[usize]>,
) -> Result<Route> {
    let (embd, ff) = (cfg.n_embd, cfg.n_ff_exp);
    let mut logits = vec![0.0f32; cfg.n_expert];
    pool.matvec(&m.rows(&weights.router)?, x, &mut logits);
    let route = match pin {
        Some(p) => renormalised(&probs(&logits), p.to_vec()),
        None => route(&logits, cfg.n_expert_used),
    };
    let n_sel = route.experts.len();

    // Gate and up of every chosen expert, the shared expert's gate, up and
    // gate input: all independent.
    let mut gate = vec![vec![0.0f32; ff]; n_sel + 1];
    let mut up = vec![vec![0.0f32; ff]; n_sel + 1];
    let mut sg = [0.0f32];
    {
        let mut jobs = Vec::with_capacity(2 * n_sel + 3);
        for (i, (g, u)) in gate.iter_mut().zip(&mut up).enumerate() {
            let (gw, uw) = match route.experts.get(i) {
                Some(&e) => (
                    m.expert_rows(&weights.gate_exps, e)?,
                    m.expert_rows(&weights.up_exps, e)?,
                ),
                None => (m.rows(&weights.gate_shexp)?, m.rows(&weights.up_shexp)?),
            };
            jobs.push(MatvecJob { w: gw, x, out: g });
            jobs.push(MatvecJob { w: uw, x, out: u });
        }
        jobs.push(MatvecJob {
            w: m.rows(&weights.shexp_gate_inp)?,
            x,
            out: &mut sg,
        });
        pool.matvecs(&mut jobs);
    }
    for (g, u) in gate.iter_mut().zip(&up) {
        for (gv, &uv) in g.iter_mut().zip(u) {
            *gv = silu(*gv) * uv;
        }
    }
    let mut ys = vec![vec![0.0f32; embd]; n_sel + 1];
    {
        let mut jobs = Vec::with_capacity(n_sel + 1);
        for (i, (g, yv)) in gate.iter().zip(&mut ys).enumerate() {
            let dw = match route.experts.get(i) {
                Some(&e) => m.expert_rows(&weights.down_exps, e)?,
                None => m.rows(&weights.down_shexp)?,
            };
            jobs.push(MatvecJob {
                w: dw,
                x: g,
                out: yv,
            });
        }
        pool.matvecs(&mut jobs);
    }

    let out = &mut out[..embd];
    out.fill(0.0);
    for (&wgt, yv) in route.weights.iter().zip(&ys) {
        for (o, &v) in out.iter_mut().zip(yv) {
            *o += wgt * v;
        }
    }
    let sg = sigmoid_stable(sg[0]);
    for (o, &v) in out.iter_mut().zip(&ys[n_sel]) {
        *o += sg * v;
    }
    Ok(route)
}
