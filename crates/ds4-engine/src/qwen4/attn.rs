// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Gated GQA attention with the QSA block indexer, as the Qwen4 f32
//! reference computes it (ds4.c 68ba9aa5): `qwen4_ref_select` (~68720) and
//! `qwen4_ref_attention` (~68784).

use std::sync::Arc;

use crate::error::Result;
use crate::quant::{f16, f64_to_f32};
use crate::qwen4::Config;
use crate::qwen4::model::{AttnWeights, Model};
use crate::qwen4::ops::{rms, sigmoid_stable};
use crate::qwen4::pool::{MatvecJob, Pool};
use crate::qwen4::rope::Rope;
use crate::qwen4::state::KvF16;

/// Tokens per QSA block (`ratio` in `qwen4_ref_select`).
const RATIO: usize = 4;

/// The indexer head dim (`DS4_N_INDEXER_HEAD_DIM`), which `Config` pins to
/// the A3B value; it sizes one `idx_k` row.
pub(crate) const IDX_DIM: usize = 128;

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

/// One pooled block key exactly as the reference computes it on the fly in
/// `qwen4_ref_select`: `pooled[d] = f64_to_f32((sum over the 4 raw keys of
/// f64::from(k)) / 4.0)`, then `rms(k_norm)`, then rope at `pos3_first`
/// (the block's first position). `raw4` is the block's 4 raw keys
/// (`4 * k_norm.len()` values).
///
/// # Panics
/// If `raw4` is shorter than 4 keys.
#[must_use]
pub fn block_key(
    raw4: &[f32],
    k_norm: &[f32],
    pos3_first: [u32; 3],
    rope: &Rope,
    eps: f32,
) -> Vec<f32> {
    let di = k_norm.len();
    let ratio = count_f64(RATIO);
    let mut pooled = vec![0.0f32; di];
    for (d, p) in pooled.iter_mut().enumerate() {
        let mut acc = 0.0f64;
        for t in 0..RATIO {
            acc += f64::from(raw4[t * di + d]);
        }
        *p = f64_to_f32(acc / ratio);
    }
    let mut key = vec![0.0f32; di];
    rms(&mut key, &pooled, Some(k_norm), eps);
    rope.apply(&mut key, pos3_first);
    key
}

/// The dense selection `0..=pos`, or `None` when the query sees more than
/// `top_k / 4` complete blocks.
fn dense(pos: usize, top_k: usize) -> Option<Vec<u32>> {
    let n_vis = pos + 1;
    (n_vis / RATIO <= top_k / RATIO).then(|| (0..n_vis).map(to_u32).collect())
}

fn to_u32(t: usize) -> u32 {
    u32::try_from(t).expect("position fits u32")
}

/// Scores `n_blocks` pooled block keys (`keys` holds at least `n_blocks *
/// q_norm.len()` values) for one raw indexer query `qi_raw` at `pos3_pos`,
/// exactly as [`select_from_keys`] computes them.
#[doc(hidden)]
#[must_use]
pub fn block_scores(
    qi_raw: &[f32],
    q_norm: &[f32],
    keys: &[f32],
    pos3_pos: [u32; 3],
    n_blocks: usize,
    rope: &Rope,
    eps: f32,
) -> Vec<f32> {
    let di = q_norm.len();
    let heads = qi_raw.len() / di;
    assert!(
        keys.len() >= n_blocks * di,
        "a pooled key per complete block"
    );
    let mut qi = vec![0.0f32; heads * di];
    for h in 0..heads {
        let span = h * di..(h + 1) * di;
        rms(
            &mut qi[span.clone()],
            &qi_raw[span.clone()],
            Some(q_norm),
            eps,
        );
        rope.apply(&mut qi[span], pos3_pos);
    }
    let mut score = vec![0.0f32; n_blocks];
    for (b, sc) in score.iter_mut().enumerate() {
        let key = &keys[b * di..(b + 1) * di];
        let mut sum = 0.0f64;
        for h in 0..heads {
            let mut dot = 0.0f64;
            for (&q, &k) in qi[h * di..(h + 1) * di].iter().zip(key) {
                dot += f64::from(q) * f64::from(k);
            }
            if dot > 0.0 {
                sum += dot;
            }
        }
        *sc = f64_to_f32(sum);
    }
    score
}

/// The scoring and top-k half of [`select_blocks`], over already pooled
/// keys (`keys` holds at least `(pos + 1) / 4` keys of `q_norm.len()`
/// values, see [`block_key`]).
///
/// While the query sees at most `top_k / 4` complete blocks the selection
/// is dense, `0..=pos`. Otherwise each query head is RMS-normed and roped at
/// `pos3[pos]`, each complete block is scored by the f64 sum over heads of
/// the positive dots with its key, and the top `top_k / 4` blocks by
/// repeated argmax (strict `>`, so the lower index wins a tie) are emitted
/// in block order, four tokens each, then the incomplete tail.
///
/// # Panics
/// If the slices are shorter than `pos` requires.
#[must_use]
#[expect(clippy::too_many_arguments, reason = "the planned interface")]
pub fn select_from_keys(
    qi_raw: &[f32],
    q_norm: &[f32],
    keys: &[f32],
    pos3: &[[u32; 3]],
    pos: usize,
    rope: &Rope,
    eps: f32,
    top_k: usize,
) -> Vec<u32> {
    if let Some(sel) = dense(pos, top_k) {
        return sel;
    }
    let k_blocks = top_k / RATIO;
    let n_vis = pos + 1;
    let n_blocks = n_vis / RATIO;
    let score = block_scores(qi_raw, q_norm, keys, pos3[pos], n_blocks, rope, eps);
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

/// `qwen4_ref_select` after its two projections: pure, so it is
/// CI-testable. `qi_raw` is the indexer query (`heads x Di`) before norm and
/// rope; `idx_k` holds the raw indexer keys of positions `0..=pos` (this
/// position's included); `pos3` holds positions `0..=pos`.
///
/// [`block_key`] for every complete block, then [`select_from_keys`]: each
/// complete block's raw keys are averaged in f64, normed and roped at the
/// block's first position, then scored and the top `top_k / 4` kept.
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
    if let Some(sel) = dense(pos, top_k) {
        return sel;
    }
    let di = k_norm.len();
    let n_blocks = (pos + 1) / RATIO;
    let mut keys = Vec::with_capacity(n_blocks * di);
    for b in 0..n_blocks {
        keys.extend(block_key(
            &idx_k[b * RATIO * di..(b + 1) * RATIO * di],
            k_norm,
            pos3[b * RATIO],
            rope,
            eps,
        ));
    }
    select_from_keys(qi_raw, q_norm, &keys, pos3, pos, rope, eps, top_k)
}

/// A stored K/V value, widened to f32 where a head reads it.
pub(crate) trait Elem: Copy + Send + Sync + 'static {
    fn widen(self) -> f32;
}

impl Elem for f32 {
    #[inline]
    fn widen(self) -> f32 {
        self
    }
}

impl Elem for u16 {
    #[inline]
    fn widen(self) -> f32 {
        f16::to_f32(self)
    }
}

/// What a block key needs besides its four raw keys, and what selection
/// needs to score them.
pub(crate) struct KeyCtx<'a> {
    pub k_norm: &'a [f32],
    pub pos3: &'a [[u32; 3]],
    pub rope: &'a Rope,
    pub eps: f32,
}

/// A cache the attention core runs over: M2's f32 [`AttnCache`] or the
/// session's [`KvF16`].
pub(crate) trait KvRows {
    type Elem: Elem;
    /// Positions held.
    fn positions(&self) -> usize;
    /// Appends one position: K (normed and roped), V and the raw key.
    fn push(&mut self, k: &[f32], v: &[f32], ik: &[f32], keys: &KeyCtx<'_>);
    /// The positions the query at `pos` attends to.
    fn select(
        &self,
        qi: &[f32],
        q_norm: &[f32],
        keys: &KeyCtx<'_>,
        pos: usize,
        top_k: usize,
    ) -> Vec<u32>;
    /// Moves K and V out for the head map.
    fn take_kv(&mut self) -> (Vec<Self::Elem>, Vec<Self::Elem>);
    /// Puts K and V back after it.
    fn put_kv(&mut self, k: Vec<Self::Elem>, v: Vec<Self::Elem>);
}

impl KvRows for AttnCache {
    type Elem = f32;

    fn positions(&self) -> usize {
        self.len()
    }

    fn push(&mut self, k: &[f32], v: &[f32], ik: &[f32], _keys: &KeyCtx<'_>) {
        self.k.extend_from_slice(k);
        self.v.extend_from_slice(v);
        self.idx_k.extend_from_slice(ik);
    }

    fn select(
        &self,
        qi: &[f32],
        q_norm: &[f32],
        keys: &KeyCtx<'_>,
        pos: usize,
        top_k: usize,
    ) -> Vec<u32> {
        select_blocks(
            qi,
            q_norm,
            keys.k_norm,
            &self.idx_k,
            keys.pos3,
            pos,
            keys.rope,
            keys.eps,
            top_k,
        )
    }

    fn take_kv(&mut self) -> (Vec<f32>, Vec<f32>) {
        (std::mem::take(&mut self.k), std::mem::take(&mut self.v))
    }

    fn put_kv(&mut self, k: Vec<f32>, v: Vec<f32>) {
        self.k = k;
        self.v = v;
    }
}

impl KvRows for KvF16 {
    type Elem = u16;

    fn positions(&self) -> usize {
        self.len()
    }

    /// Rounds K and V to f16; when this position completes a block, pools,
    /// norms and ropes its key with [`block_key`] and stores it rounded.
    fn push(&mut self, k: &[f32], v: &[f32], ik: &[f32], keys: &KeyCtx<'_>) {
        debug_assert_eq!(self.blocks(), self.len() / RATIO, "block keys in step");
        self.k.extend(k.iter().map(|&x| f16::from_f32(x)));
        self.v.extend(v.iter().map(|&x| f16::from_f32(x)));
        self.idx_k.extend_from_slice(ik);
        let n = self.len();
        if n.is_multiple_of(RATIO) {
            let first = n - RATIO;
            let key = block_key(
                &self.idx_k[first * IDX_DIM..n * IDX_DIM],
                keys.k_norm,
                keys.pos3[first],
                keys.rope,
                keys.eps,
            );
            self.block_k.extend(key.iter().map(|&x| f16::from_f32(x)));
        }
    }

    fn select(
        &self,
        qi: &[f32],
        q_norm: &[f32],
        keys: &KeyCtx<'_>,
        pos: usize,
        top_k: usize,
    ) -> Vec<u32> {
        if let Some(sel) = dense(pos, top_k) {
            return sel;
        }
        let pooled: Vec<f32> = self.block_k.iter().map(|&h| f16::to_f32(h)).collect();
        select_from_keys(
            qi, q_norm, &pooled, keys.pos3, pos, keys.rope, keys.eps, top_k,
        )
    }

    fn take_kv(&mut self) -> (Vec<u16>, Vec<u16>) {
        (std::mem::take(&mut self.k), std::mem::take(&mut self.v))
    }

    fn put_kv(&mut self, k: Vec<u16>, v: Vec<u16>) {
        self.k = k;
        self.v = v;
    }
}

/// What every head of one attention step reads.
struct Heads<E> {
    q: Vec<f32>,
    gate: Vec<f32>,
    k: Vec<E>,
    v: Vec<E>,
    sel: Vec<u32>,
    group: usize,
    dim: usize,
    kv_dim: usize,
}

impl<E: Elem> Heads<E> {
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
                dot += f64::from(qq) * f64::from(kk.widen());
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
                acc +=
                    f64::from(pi) * f64::from(self.v[t as usize * kv_dim + kvh * dim + d].widen());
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
    attend(m, pool, weights, cfg, rope, cache, pos3, x, out)
}

/// [`step`] on a session's f16 cache: the same projections, norms, rope
/// and softmax; K and V rounded to f16 on write and widened with
/// `f16::to_f32` on read; the block key of a block completed at this
/// position computed with [`block_key`] and stored rounded; selection over
/// the widened cached keys ([`select_from_keys`]).
///
/// # Errors
/// `Error::Io` when a weight cannot be read.
///
/// # Panics
/// As [`step`]; also if the cache's block keys are not one per complete
/// block (debug builds).
#[expect(clippy::too_many_arguments, reason = "the planned interface")]
pub fn step_f16(
    m: &Model,
    pool: &Pool,
    weights: &AttnWeights,
    cfg: &Config,
    rope: &Rope,
    cache: &mut KvF16,
    pos3: &[[u32; 3]],
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    attend(m, pool, weights, cfg, rope, cache, pos3, x, out)
}

/// The attention body shared by [`step`] and [`step_f16`]; the caches
/// differ only in how a value is stored and read back.
#[expect(clippy::too_many_arguments, reason = "step's interface")]
fn attend<C: KvRows>(
    m: &Model,
    pool: &Pool,
    weights: &AttnWeights,
    cfg: &Config,
    rope: &Rope,
    cache: &mut C,
    pos3: &[[u32; 3]],
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let (n_head, n_kv, dim) = (cfg.n_head, cfg.n_head_kv, cfg.head_dim);
    let (q_dim, kv_dim) = (n_head * dim, n_kv * dim);
    let pos = cache.positions();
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
    let idx_k_norm = m.f32s(&weights.idx_k_norm)?;
    let keys = KeyCtx {
        k_norm: &idx_k_norm,
        pos3,
        rope,
        eps,
    };
    cache.push(&kc, &vc, &ki, &keys);
    let sel = cache.select(
        &qi,
        &m.f32s(&weights.idx_q_norm)?,
        &keys,
        pos,
        cfg.idx_top_k,
    );
    // The cache moves into the shared head state for the map and comes
    // back afterwards: `map` releases every clone of its closure before it
    // returns, so the unwrap finds the only reference and nothing is copied.
    let (k_rows, v_rows) = cache.take_kv();
    let heads = Arc::new(Heads {
        q,
        gate,
        k: k_rows,
        v: v_rows,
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
        Ok(h) => cache.put_kv(h.k, h.v),
        Err(h) => cache.put_kv(h.k.clone(), h.v.clone()),
    }
    let mut o = vec![0.0f32; q_dim];
    for (h, oh) in done.into_iter().enumerate() {
        o[h * dim..(h + 1) * dim].copy_from_slice(&oh);
    }
    pool.matvec(&m.rows(&weights.output)?, &o, out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_cache_stores_rounded_rows() {
        let row = [1.0f32, 0.1, 65504.0, 70000.0, -0.0];
        let rope = Rope::new(64, 1e7, 1_048_576, None);
        let pos3 = [[0u32; 3]];
        let keys = KeyCtx {
            k_norm: &[1.0; IDX_DIM],
            pos3: &pos3,
            rope: &rope,
            eps: 1e-6,
        };
        let mut c = KvF16::default();
        let neg: Vec<f32> = row.iter().map(|v| -v).collect();
        c.push(&row, &neg, &[0.25; IDX_DIM], &keys);
        let want: Vec<u16> = row.iter().map(|&v| f16::from_f32(v)).collect();
        let want_v: Vec<u16> = neg.iter().map(|&v| f16::from_f32(v)).collect();
        assert_eq!(c.k, want);
        assert_eq!(c.v, want_v);
        assert_eq!(c.idx_k, vec![0.25; IDX_DIM], "raw keys stay f32");
        assert!(c.block_k.is_empty(), "no block is complete after one row");
        let (mut k, mut v) = (vec![0.0f32; row.len()], vec![0.0f32; row.len()]);
        c.k_row(0, 0, &mut k);
        c.v_row(0, 0, &mut v);
        let back: Vec<f32> = want.iter().map(|&h| f16::to_f32(h)).collect();
        let back_v: Vec<f32> = want_v.iter().map(|&h| f16::to_f32(h)).collect();
        assert_eq!(k, back);
        assert_eq!(v, back_v);
        assert_eq!(k[3], f32::INFINITY, "70000 overflows to infinity");
        assert!(k[4].is_sign_negative() && k[4] == 0.0);
    }
}
