// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The Gated `DeltaNet` layer of the Qwen4 f32 reference (ds4.c 68ba9aa5):
//! `qwen4_ref_linear` (~68653).

use std::sync::Arc;

use crate::error::Result;
use crate::quant::f64_to_f32;
use crate::qwen4::Config;
use crate::qwen4::model::{GdnWeights, Model};
use crate::qwen4::ops::{l2norm, rms, sigmoid_stable, silu, softplus};
use crate::qwen4::pool::{MatvecJob, Pool};

/// One GDN layer's recurrent state: `s` `[Hv][Dk][Dv]` f32 and the conv
/// history `[(K-1)][conv_dim]` of raw qkv rows, oldest first.
#[derive(Debug, Clone, PartialEq)]
pub struct GdnState {
    pub s: Vec<f32>,
    pub hist: Vec<f32>,
}

impl GdnState {
    /// Zeros: `Hv * D * D` and `(K - 1) * conv_dim`.
    #[must_use]
    pub fn new(cfg: &Config) -> Self {
        let d = cfg.lin_head_dim;
        Self {
            s: vec![0.0; cfg.lin_v_heads * d * d],
            hist: vec![0.0; (cfg.lin_conv - 1) * cfg.lin_conv_dim()],
        }
    }
}

/// What one V head reads, shared by every head of a step.
struct Heads {
    /// The conv output after the per-K-head norms: q, k, v.
    conv: Vec<f32>,
    z: Vec<f32>,
    beta_logit: Vec<f32>,
    alpha: Vec<f32>,
    a: Arc<[f32]>,
    dt: Arc<[f32]>,
    norm: Arc<[f32]>,
    /// The state before this step, `[Hv][Dk][Dv]`.
    s: Vec<f32>,
    n_k: usize,
    dim: usize,
    eps: f32,
}

impl Heads {
    /// V head `head`: decay, delta rule over its `[Dk][Dv]` state, RMS
    /// norm, `sigmoid(z)` gate. Returns the new state slice and the output.
    fn run(&self, head: usize) -> (Vec<f32>, Vec<f32>) {
        let dim = self.dim;
        let k_dim = self.n_k * dim;
        let kh = head % self.n_k;
        let query = &self.conv[kh * dim..(kh + 1) * dim];
        let key = &self.conv[k_dim + kh * dim..k_dim + (kh + 1) * dim];
        let val = &self.conv[2 * k_dim + head * dim..2 * k_dim + (head + 1) * dim];
        let decay = (self.a[head] * softplus(self.alpha[head] + self.dt[head])).exp();
        let beta = sigmoid_stable(self.beta_logit[head]);
        let mut state = self.s[head * dim * dim..(head + 1) * dim * dim].to_vec();
        let mut outv = vec![0.0f32; dim];
        for dv in 0..dim {
            let mut kv = 0.0f64;
            for (dk, &kk) in key.iter().enumerate() {
                let cell = &mut state[dk * dim + dv];
                *cell *= decay;
                kv += f64::from(*cell) * f64::from(kk);
            }
            let delta = (val[dv] - f64_to_f32(kv)) * beta;
            let mut acc = 0.0f64;
            for (dk, (&kk, &qq)) in key.iter().zip(query).enumerate() {
                let cell = &mut state[dk * dim + dv];
                *cell += kk * delta;
                acc += f64::from(*cell) * f64::from(qq);
            }
            outv[dv] = f64_to_f32(acc);
        }
        let mut tmp = vec![0.0f32; dim];
        rms(&mut tmp, &outv, Some(&self.norm), self.eps);
        for (dv, o) in outv.iter_mut().enumerate() {
            *o = tmp[dv] * sigmoid_stable(self.z[head * dim + dv]);
        }
        (state, outv)
    }
}

/// `qwen4_ref_linear`: the `qkv`, `z`, `beta` and `alpha` projections; the
/// causal depthwise conv (kernel `K` over the `K - 1` raw history rows) and
/// silu; per K head the L2 norm of q and k and `q *= 1 / sqrtf(D)`; per V
/// head `j` (paired with K head `j % Hk`) the decay
/// `g = expf(A[j] * softplus(alpha[j] + dt[j]))`, `beta = sigmoid(b[j])` and
/// the delta rule on its `[Dk][Dv]` state; the output RMS-normed by
/// `ssm_norm`, gated by `sigmoid(z)`, then `ssm_out`.
///
/// V heads are independent, so they run on `pool.map`; each returns its own
/// state slice and output, written back in head order. No arithmetic depends
/// on the thread count.
///
/// # Errors
/// `Error::Io` when a weight cannot be read.
///
/// # Panics
/// If `x`, `out` or the state do not have the configured shapes, or a pool
/// worker panics.
pub fn step(
    m: &Model,
    pool: &Pool,
    weights: &GdnWeights,
    cfg: &Config,
    st: &mut GdnState,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let (n_k, n_v, dim, taps) = (
        cfg.lin_k_heads,
        cfg.lin_v_heads,
        cfg.lin_head_dim,
        cfg.lin_conv,
    );
    let (k_dim, v_dim, conv_dim) = (n_k * dim, n_v * dim, cfg.lin_conv_dim());
    let mut qkv = vec![0.0f32; conv_dim];
    let mut z = vec![0.0f32; v_dim];
    let mut beta_logit = vec![0.0f32; n_v];
    let mut alpha = vec![0.0f32; n_v];
    pool.matvecs(&mut [
        MatvecJob {
            w: m.rows(&weights.qkv)?,
            x,
            out: &mut qkv,
        },
        MatvecJob {
            w: m.rows(&weights.gate)?,
            x,
            out: &mut z,
        },
        MatvecJob {
            w: m.rows(&weights.beta)?,
            x,
            out: &mut beta_logit,
        },
        MatvecJob {
            w: m.rows(&weights.alpha)?,
            x,
            out: &mut alpha,
        },
    ]);

    let cw = m.f32s(&weights.conv)?;
    let mut conv = vec![0.0f32; conv_dim];
    for (c, cv) in conv.iter_mut().enumerate() {
        let mut acc = f64::from(cw[c * taps + taps - 1]) * f64::from(qkv[c]);
        for tap in 0..taps - 1 {
            acc += f64::from(cw[c * taps + tap]) * f64::from(st.hist[tap * conv_dim + c]);
        }
        *cv = silu(f64_to_f32(acc));
    }
    st.hist.copy_within(conv_dim.., 0);
    st.hist[(taps - 2) * conv_dim..].copy_from_slice(&qkv);

    let qscale = 1.0 / f32::from(u16::try_from(dim).expect("head dim fits u16")).sqrt();
    for h in 0..n_k {
        l2norm(&mut conv[h * dim..(h + 1) * dim]);
        l2norm(&mut conv[k_dim + h * dim..k_dim + (h + 1) * dim]);
        for q in &mut conv[h * dim..(h + 1) * dim] {
            *q *= qscale;
        }
    }

    let heads = Arc::new(Heads {
        conv,
        z,
        beta_logit,
        alpha,
        a: m.f32s(&weights.a)?,
        dt: m.f32s(&weights.dt_bias)?,
        norm: m.f32s(&weights.norm)?,
        s: std::mem::take(&mut st.s),
        n_k,
        dim,
        eps: cfg.rms_eps,
    });
    let done = pool.map(n_v, {
        let heads = Arc::clone(&heads);
        Arc::new(move |head| heads.run(head))
    });
    // The state moved into the shared head state for the map; `map`
    // releases every clone of its closure before it returns, so the unwrap
    // finds the only reference and takes the buffer back without a copy.
    // Each head's new slice is then written over its old one.
    st.s = match Arc::try_unwrap(heads) {
        Ok(h) => h.s,
        Err(h) => h.s.clone(),
    };
    let mut gated = vec![0.0f32; v_dim];
    for (head, (state, outv)) in done.into_iter().enumerate() {
        st.s[head * dim * dim..(head + 1) * dim * dim].copy_from_slice(&state);
        gated[head * dim..(head + 1) * dim].copy_from_slice(&outv);
    }
    pool.matvec(&m.rows(&weights.out)?, &gated, out);
    Ok(())
}
