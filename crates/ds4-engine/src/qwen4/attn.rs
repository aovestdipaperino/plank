// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Gated GQA attention with the QSA block indexer, as the Qwen4 f32
//! reference computes it (ds4.c 68ba9aa5): `qwen4_ref_select` (~68720) and
//! `qwen4_ref_attention` (~68784).

use std::sync::Arc;

use crate::error::Result;
use crate::quant::f64_to_f32;
use crate::qwen4::Config;
use crate::qwen4::model::{AttnWeights, Model};
use crate::qwen4::ops::{rms, sigmoid_stable};
use crate::qwen4::pool::{MatvecJob, Pool};
use crate::qwen4::rope::Rope;

/// Tokens per QSA block (`ratio` in `qwen4_ref_select`).
const RATIO: usize = 4;

/// The indexer head dim (`DS4_N_INDEXER_HEAD_DIM`), which `Config` pins to
/// the A3B value; it sizes one `idx_k` row.
const IDX_DIM: usize = 128;

/// One attention layer's cache, f32 as in the reference: K after norm and
/// rope, V raw, raw indexer keys; one row per position (`n_head_kv *
/// head_dim` values for K and V, 128 for the indexer key).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AttnCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub idx_k: Vec<f32>,
}

impl AttnCache {
    /// Positions held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.idx_k.len() / IDX_DIM
    }

    /// No position held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.idx_k.is_empty()
    }
}

/// `x` as the C's `(double)x` for a small count.
fn count_f64(n: usize) -> f64 {
    f64::from(u32::try_from(n).expect("count fits u32"))
}

/// `qwen4_ref_select` after its two projections: pure, so it is
/// CI-testable. `qi_raw` is the indexer query (`heads x Di`) before norm and
/// rope; `idx_k` holds the raw indexer keys of positions `0..=pos` (this
/// position's included); `pos3` holds positions `0..=pos`.
///
/// While the query sees at most `top_k / 4` complete blocks the selection
/// is dense, `0..=pos`. Otherwise each query head is RMS-normed and roped at
/// `pos3[pos]`; each complete block's raw keys are averaged in f64, normed
/// and roped at the block's first position, and scored by the f64 sum over
/// heads of the positive dots. The top `top_k / 4` blocks by repeated
/// argmax (strict `>`, so the lower index wins a tie) are emitted in block
/// order, four tokens each, then the incomplete tail.
///
/// # Panics
/// If the slices are shorter than `pos` requires.
#[must_use]
#[expect(clippy::too_many_arguments, reason = "the planned interface")]
pub fn select_blocks(
    qi_raw: &[f32],
    q_norm: &[f32],
    k_norm: &[f32],
    idx_k: &[f32],
    pos3: &[[u32; 3]],
    pos: usize,
    rope: &Rope,
    eps: f32,
    top_k: usize,
) -> Vec<u32> {
    let di = q_norm.len();
    let heads = qi_raw.len() / di;
    let k_blocks = top_k / RATIO;
    let n_vis = pos + 1;
    let n_blocks = n_vis / RATIO;
    let to_u32 = |t: usize| u32::try_from(t).expect("position fits u32");
    if n_blocks <= k_blocks {
        return (0..n_vis).map(to_u32).collect();
    }
    let mut qi = vec![0.0f32; heads * di];
    for h in 0..heads {
        let span = h * di..(h + 1) * di;
        rms(
            &mut qi[span.clone()],
            &qi_raw[span.clone()],
            Some(q_norm),
            eps,
        );
        rope.apply(&mut qi[span], pos3[pos]);
    }
    let ratio = count_f64(RATIO);
    let mut score = vec![0.0f32; n_blocks];
    let mut pooled = vec![0.0f32; di];
    let mut key = vec![0.0f32; di];
    for (b, sc) in score.iter_mut().enumerate() {
        for (d, p) in pooled.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for t in 0..RATIO {
                acc += f64::from(idx_k[(b * RATIO + t) * di + d]);
            }
            *p = f64_to_f32(acc / ratio);
        }
        rms(&mut key, &pooled, Some(k_norm), eps);
        rope.apply(&mut key, pos3[b * RATIO]);
        let mut sum = 0.0f64;
        for h in 0..heads {
            let mut dot = 0.0f64;
            for (&q, &k) in qi[h * di..(h + 1) * di].iter().zip(&key) {
                dot += f64::from(q) * f64::from(k);
            }
            if dot > 0.0 {
                sum += dot;
            }
        }
        *sc = f64_to_f32(sum);
    }
    let mut taken = vec![false; n_blocks];
    for _ in 0..k_blocks {
        let mut best: Option<usize> = None;
        for b in 0..n_blocks {
            if taken[b] {
                continue;
            }
            if best.is_none_or(|x| score[b] > score[x]) {
                best = Some(b);
            }
        }
        taken[best.expect("a block is left")] = true;
    }
    let mut sel = Vec::with_capacity(k_blocks * RATIO + RATIO);
    for (b, _) in taken.iter().enumerate().filter(|(_, t)| **t) {
        sel.extend((b * RATIO..(b + 1) * RATIO).map(to_u32));
    }
    sel.extend((n_blocks * RATIO..n_vis).map(to_u32));
    sel
}

/// What every head of one attention step reads.
struct Heads {
    q: Vec<f32>,
    gate: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    sel: Vec<u32>,
    group: usize,
    dim: usize,
    kv_dim: usize,
}

impl Heads {
    /// Head `h`: softmax over the selected positions of its KV head, the
    /// f64 weighted sum of V, gated by `sigmoid(gate)`.
    fn run(&self, h: usize) -> Vec<f32> {
        let (dim, kv_dim) = (self.dim, self.kv_dim);
        let kvh = h / self.group;
        let scale = 1.0 / f32::from(u16::try_from(dim).expect("head dim fits u16")).sqrt();
        let q = &self.q[h * dim..(h + 1) * dim];
        let mut p = vec![0.0f32; self.sel.len()];
        let mut mx = f32::MIN;
        for (pi, &t) in p.iter_mut().zip(&self.sel) {
            let row = t as usize * kv_dim + kvh * dim;
            let mut dot = 0.0f64;
            for (&qq, &kk) in q.iter().zip(&self.k[row..row + dim]) {
                dot += f64::from(qq) * f64::from(kk);
            }
            *pi = f64_to_f32(dot) * scale;
            if *pi > mx {
                mx = *pi;
            }
        }
        let mut sum = 0.0f64;
        for pi in &mut p {
            *pi = (*pi - mx).exp();
            sum += f64::from(*pi);
        }
        let mut o = vec![0.0f32; dim];
        for (d, od) in o.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for (&pi, &t) in p.iter().zip(&self.sel) {
                acc += f64::from(pi) * f64::from(self.v[t as usize * kv_dim + kvh * dim + d]);
            }
            *od = f64_to_f32(acc / sum) * sigmoid_stable(self.gate[h * dim + d]);
        }
        o
    }
}

/// `qwen4_ref_attention` at position `pos == cache.len()`; appends this
/// position's K (normed and roped), V and raw indexer key before the
/// selection, as the C writes them; `pos3` holds positions `0..=pos`.
///
/// The q (query and gate halves per head), k, v and indexer projections are
/// one matvec dispatch. Heads are independent, so they run on `pool.map`;
/// the output projection follows.
///
/// # Errors
/// `Error::Io` when a weight cannot be read.
///
/// # Panics
/// If `pos3` does not reach `cache.len()`, a slice has the wrong length, or
/// a pool worker panics.
#[expect(clippy::too_many_arguments, reason = "the planned interface")]
pub fn step(
    m: &Model,
    pool: &Pool,
    weights: &AttnWeights,
    cfg: &Config,
    rope: &Rope,
    cache: &mut AttnCache,
    pos3: &[[u32; 3]],
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let (n_head, n_kv, dim) = (cfg.n_head, cfg.n_head_kv, cfg.head_dim);
    let (q_dim, kv_dim) = (n_head * dim, n_kv * dim);
    let pos = cache.len();
    let at = pos3[pos];
    let mut qg = vec![0.0f32; 2 * q_dim];
    let mut kc = vec![0.0f32; kv_dim];
    let mut vc = vec![0.0f32; kv_dim];
    let mut qi = vec![0.0f32; cfg.idx_heads * cfg.idx_head_dim];
    let mut ki = vec![0.0f32; cfg.idx_head_dim];
    pool.matvecs(&mut [
        MatvecJob {
            w: m.rows(&weights.q)?,
            x,
            out: &mut qg,
        },
        MatvecJob {
            w: m.rows(&weights.k)?,
            x,
            out: &mut kc,
        },
        MatvecJob {
            w: m.rows(&weights.v)?,
            x,
            out: &mut vc,
        },
        MatvecJob {
            w: m.rows(&weights.idx_q)?,
            x,
            out: &mut qi,
        },
        MatvecJob {
            w: m.rows(&weights.idx_k)?,
            x,
            out: &mut ki,
        },
    ]);
    let eps = cfg.rms_eps;
    let q_norm = m.f32s(&weights.q_norm)?;
    let mut q = vec![0.0f32; q_dim];
    let mut gate = vec![0.0f32; q_dim];
    for h in 0..n_head {
        let src = h * 2 * dim;
        let qh = &mut q[h * dim..(h + 1) * dim];
        rms(qh, &qg[src..src + dim], Some(&q_norm), eps);
        rope.apply(qh, at);
        gate[h * dim..(h + 1) * dim].copy_from_slice(&qg[src + dim..src + 2 * dim]);
    }
    let k_norm = m.f32s(&weights.k_norm)?;
    let mut tmp = vec![0.0f32; dim];
    for h in 0..n_kv {
        rms(&mut tmp, &kc[h * dim..(h + 1) * dim], Some(&k_norm), eps);
        rope.apply(&mut tmp, at);
        kc[h * dim..(h + 1) * dim].copy_from_slice(&tmp);
    }
    cache.k.extend_from_slice(&kc);
    cache.v.extend_from_slice(&vc);
    cache.idx_k.extend_from_slice(&ki);

    let sel = select_blocks(
        &qi,
        &m.f32s(&weights.idx_q_norm)?,
        &m.f32s(&weights.idx_k_norm)?,
        &cache.idx_k,
        pos3,
        pos,
        rope,
        eps,
        cfg.idx_top_k,
    );
    // The cache moves into the shared head state for the map and comes
    // back afterwards: `map` releases every clone of its closure before it
    // returns, so the unwrap finds the only reference and nothing is copied.
    let heads = Arc::new(Heads {
        q,
        gate,
        k: std::mem::take(&mut cache.k),
        v: std::mem::take(&mut cache.v),
        sel,
        group: n_head / n_kv,
        dim,
        kv_dim,
    });
    let done = pool.map(n_head, {
        let heads = Arc::clone(&heads);
        Arc::new(move |h| heads.run(h))
    });
    match Arc::try_unwrap(heads) {
        Ok(h) => {
            cache.k = h.k;
            cache.v = h.v;
        }
        Err(h) => {
            cache.k.clone_from(&h.k);
            cache.v.clone_from(&h.v);
        }
    }
    let mut o = vec![0.0f32; q_dim];
    for (h, oh) in done.into_iter().enumerate() {
        o[h * dim..(h + 1) * dim].copy_from_slice(&oh);
    }
    pool.matvec(&m.rows(&weights.output)?, &o, out);
    Ok(())
}
