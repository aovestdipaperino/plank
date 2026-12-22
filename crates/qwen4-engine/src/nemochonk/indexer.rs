// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The `NemoChonk` lightning indexer: which cached positions an attention
//! query may see once the cache holds more than `indexer_top_k` of them.
//!
//! llama.cpp `src/models/nemochonk.cpp` `build_indexer_mask` builds the query
//! side only when `n_kv > indexer_top_k`: `q = idx_q_b(LayerNorm(x,
//! idx_q_norm, idx_q_norm_b))` reshaped to `[dim, heads]`, and
//! `weights = idx_proj(x) * 1/sqrtf(dim*heads)` (from the raw `x`, like the
//! key). `ggml_lightning_indexer` (`ggml/src/ggml-cpu/ops.cpp`) scores every
//! cached key as `sum_h max(q_h . k, 0) * weights[h]` plus the causal mask,
//! `ggml_top_k` keeps the `indexer_top_k` best, and `build_top_k_mask`
//! (`src/llama-graph.cpp`, or the fused `ggml_top_k_mask`) turns every other
//! position into `-inf` before `build_attn` uses it as the KQ mask. A
//! one-token step sees every cached position, so the causal term is zero.

use super::config::Config;
use crate::quant::f64_to_f32;
use std::cmp::Ordering;

/// `1/sqrtf(dim*heads)`, the prescale `build_indexer_mask` applies to
/// `idx_proj(x)` with `ggml_scale`.
///
/// # Panics
/// If `dim * heads` does not fit `u32`.
#[must_use]
pub fn weight_scale(cfg: &Config) -> f32 {
    let n = u32::try_from(cfg.idx_dim * cfg.idx_heads).expect("indexer width fits u32");
    1.0 / f64_to_f32(f64::from(n).sqrt())
}

/// The indexer score of every cached position: for key `k`,
/// `sum_h max(q_h . k, 0) * weights[h]`, accumulated in f32 over the heads
/// in order, as `ggml_compute_forward_lightning_indexer` does. `q` is
/// `[heads][dim]`, `keys` is `[n_kv][dim]`, `weights` is `[heads]` (already
/// scaled).
///
/// # Panics
/// If `q` or `weights` is shorter than `heads` implies.
#[must_use]
pub fn scores(q: &[f32], keys: &[f32], weights: &[f32], heads: usize, dim: usize) -> Vec<f32> {
    keys.chunks_exact(dim)
        .map(|k| {
            let mut score = 0f32;
            for (qh, w) in q.chunks_exact(dim).zip(weights).take(heads) {
                let qk: f32 = qh.iter().zip(k).map(|(a, b)| a * b).sum();
                score += qk.max(0.0) * w;
            }
            score
        })
        .collect()
}

/// Higher score first, the lower position on a tie (`select` has replaced
/// any NaN, so this is a total order). The tie rule is the
/// Metal `kernel_top_k_f32_i32` (`ggml/src/ggml-metal/kernels/argsort.metal`),
/// which keeps the lowest tied indices; the CPU `ggml_compute_forward_top_k_f32`
/// uses `std::partial_sort`, which leaves ties unspecified.
fn rank(scores: &[f32], a: usize, b: usize) -> Ordering {
    scores[b]
        .partial_cmp(&scores[a])
        .unwrap_or(Ordering::Equal)
        .then(a.cmp(&b))
}

/// Positions attention may see for the current query once the cache holds
/// more than `top_k`: the `top_k` best by [`scores`], ascending. With at
/// most `top_k` cached positions every one is returned (llama.cpp builds no
/// mask then). `q` is the indexer query `[idx_heads][idx_dim]` (after
/// `idx_q_b`), `keys` the `LayerNorm`'d cached keys `[n_kv][idx_dim]`, the
/// current position included, and `weights` the scaled `idx_proj` output.
///
/// # Panics
/// If a slice is shorter than the config implies.
#[must_use]
pub fn select(cfg: &Config, q: &[f32], keys: &[f32], weights: &[f32], top_k: usize) -> Vec<usize> {
    let n_kv = keys.len() / cfg.idx_dim;
    if n_kv <= top_k {
        return (0..n_kv).collect();
    }
    select_scores(scores(q, keys, weights, cfg.idx_heads, cfg.idx_dim), top_k)
}

/// The ranking half of [`select`], over scores already computed: every
/// position when there are at most `top_k`, else the `top_k` best,
/// ascending, the lower position winning a tie and a NaN ranking as `-inf`.
/// The Metal top-k (`metal::nemochonk::indexer`) is checked against this
/// on the very same score bits.
#[must_use]
pub fn select_scores(mut s: Vec<f32>, top_k: usize) -> Vec<usize> {
    let n_kv = s.len();
    if n_kv <= top_k {
        return (0..n_kv).collect();
    }
    for v in &mut s {
        if v.is_nan() {
            *v = f32::NEG_INFINITY;
        }
    }
    let mut idx: Vec<usize> = (0..n_kv).collect();
    if top_k > 0 {
        idx.select_nth_unstable_by(top_k - 1, |&a, &b| rank(&s, a, b));
    }
    idx.truncate(top_k);
    idx.sort_unstable();
    idx
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::config::{Ffn, Mixer};

    fn cfg(heads: usize, dim: usize) -> Config {
        Config {
            n_embd: 8,
            n_layer: 1,
            n_vocab: 4,
            n_ctx: 64,
            n_head: 1,
            head_dim: 4,
            n_stream: 1,
            rms_eps: 1e-5,
            ln_eps: 1e-5,
            idx_heads: heads,
            idx_dim: dim,
            idx_top_k: 3,
            gdn_heads: 1,
            gdn_dk: 4,
            gdn_dv: 4,
            gdn_conv: 4,
            householder: 1,
            n_expert: 1,
            n_expert_used: 1,
            expert_scale: 1.0,
            latent: 4,
            relu_clamp: 16.0,
            decay_min: 0.0,
            mixers: vec![Mixer::Attn],
            ffns: vec![Ffn::None],
        }
    }

    /// An independent reference: score by explicit index loops, then pick
    /// by repeatedly taking the first strictly best remaining position.
    fn reference(
        query: &[f32],
        keys: &[f32],
        weights: &[f32],
        heads: usize,
        dim: usize,
        top_k: usize,
    ) -> Vec<usize> {
        let n_kv = keys.len() / dim;
        let mut score = vec![0f32; n_kv];
        for (pos, sp) in score.iter_mut().enumerate() {
            for head in 0..heads {
                let mut dot = 0f32;
                for d in 0..dim {
                    dot += query[head * dim + d] * keys[pos * dim + d];
                }
                if dot > 0.0 {
                    *sp += dot * weights[head];
                }
            }
        }
        let mut taken = vec![false; n_kv];
        let mut out = Vec::new();
        for _ in 0..top_k.min(n_kv) {
            let mut best: Option<usize> = None;
            for pos in 0..n_kv {
                if !taken[pos] && best.is_none_or(|bp| score[pos] > score[bp]) {
                    best = Some(pos);
                }
            }
            let bp = best.expect("a remaining position");
            taken[bp] = true;
            out.push(bp);
        }
        out.sort_unstable();
        out
    }

    #[test]
    fn weight_scale_is_one_over_sqrt_width() {
        let c = cfg(4, 128);
        assert!((weight_scale(&c) - 1.0 / 512f32.sqrt()).abs() < 1e-9);
    }

    #[test]
    fn relu_comes_before_the_weight() {
        // Head 0: dot 2, weight -1 -> -2. Head 1: dot -3 (clamped to 0),
        // weight 5 -> 0. A ReLU after the weighting would give 0 + 0.
        let q = [1.0f32, 1.0, -1.0, -2.0];
        let k = [1.0f32, 1.0];
        let s = scores(&q, &k, &[-1.0, 5.0], 2, 2);
        assert!((s[0] + 2.0).abs() < 1e-6, "{}", s[0]);
    }

    #[test]
    fn select_matches_a_scalar_loop() {
        let (heads, dim) = (2, 3);
        let q = [0.5f32, -1.0, 0.25, 1.0, 0.5, -0.5];
        let w = [0.7f32, -0.3];
        let keys: Vec<f32> = (0..9 * dim)
            .map(|i| (f32::from(u8::try_from(i * 37 % 17).expect("small")) - 8.0) / 4.0)
            .collect();
        let c = cfg(heads, dim);
        for k in 1..=9 {
            assert_eq!(
                select(&c, &q, &keys, &w, k),
                reference(&q, &keys, &w, heads, dim, k),
                "top_k {k}"
            );
        }
    }

    #[test]
    fn a_tie_across_the_cut_keeps_the_lower_position() {
        // One head, dim 1, weight 1: the scores are the keys (clamped at 0).
        let c = cfg(1, 1);
        let keys = [1.0f32, 3.0, 2.0, 3.0, 2.0, 0.5];
        // Two slots: both 3s. Three slots: one of the two 2s, the lower one.
        assert_eq!(select(&c, &[1.0], &keys, &[1.0], 2), [1, 3]);
        assert_eq!(select(&c, &[1.0], &keys, &[1.0], 3), [1, 2, 3]);
        assert_eq!(
            select(&c, &[1.0], &keys, &[1.0], 3),
            reference(&[1.0], &keys, &[1.0], 1, 1, 3)
        );
        // All tied at zero (negative dots): the lowest positions win.
        let neg = [-1.0f32; 5];
        assert_eq!(select(&c, &[1.0], &neg, &[1.0], 2), [0, 1]);
    }

    #[test]
    fn at_most_top_k_positions_are_all_kept() {
        let c = cfg(1, 2);
        let keys = [1.0f32, 0.0, -5.0, 0.0, 0.0, 9.0];
        assert_eq!(select(&c, &[1.0, 1.0], &keys, &[1.0], 3), [0, 1, 2]);
        assert_eq!(select(&c, &[1.0, 1.0], &keys, &[1.0], 4), [0, 1, 2]);
        assert_eq!(select(&c, &[1.0, 1.0], &keys, &[1.0], 2), [0, 2]);
    }
}
