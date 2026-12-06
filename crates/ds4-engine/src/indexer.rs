// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The indexer top-k and the mixed raw + compressed attention, ported from
//! `refs/ds4/ds4.c` (`indexer_allowed_decode_one`, `layer_attention_mixed_one`).

use crate::dense::Dense;
use crate::kvquant;
use crate::ops::{self, NEG_INF, RopeParams};

/// Geometry of the indexer: the model uses 32 heads of 128, top-k 512.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexerShape {
    pub n_head: usize,
    /// Must be 128 (the QAT rotation is 128 wide).
    pub head_dim: usize,
    pub top_k: usize,
    pub n_rot: usize,
}

/// Weights of the indexer at one layer.
#[derive(Debug, Clone, Copy)]
pub struct IndexerWeights<'a> {
    /// `indexer_attn_q_b`: `n_head * head_dim` rows over `qr_norm`.
    pub q_b: Dense<'a>,
    /// `indexer_proj`: `n_head` rows over `cur`.
    pub proj: Dense<'a>,
}

/// Per-token inputs of [`allowed_decode_one`].
#[derive(Debug, Clone, Copy)]
pub struct IndexerInput<'a> {
    /// Attention-normed activation of the token.
    pub cur: &'a [f32],
    /// Normed Q low-rank vector of the token.
    pub qr_norm: &'a [f32],
    /// The indexer cache: `n_comp` rows of `head_dim`.
    pub index_comp: &'a [f32],
    pub n_comp: usize,
    pub pos: u32,
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        acc += x * y;
    }
    acc
}

/// `indexer_allowed_decode_one`: which of the `n_comp` compressed rows the
/// attention may see. `None` when there are no rows. When `top_k` covers every
/// row all are allowed and the weights are never touched; otherwise each row
/// is scored by `sum_h relu(index_row . q_h) * w_h` and the `top_k` best are
/// picked by repeated strict-greater scans (first index wins a tie; if only
/// `-inf` scores remain the scan re-picks row 0, so fewer than `top_k` rows
/// may end up allowed, exactly as in the C).
///
///
/// # Panics
/// If `index_comp` holds fewer than `n_comp` rows or the weights are short.
#[must_use]
pub fn allowed_decode_one(
    weights: &IndexerWeights<'_>,
    shape: &IndexerShape,
    rope: &RopeParams,
    input: &IndexerInput<'_>,
) -> Option<Vec<bool>> {
    let IndexerInput {
        cur,
        qr_norm,
        index_comp,
        n_comp,
        pos,
    } = *input;
    if n_comp == 0 {
        return None;
    }
    let top_k = shape.top_k.min(n_comp);
    let mut allowed = vec![false; n_comp];
    if top_k == n_comp {
        allowed.fill(true);
        return Some(allowed);
    }

    let (hd, nh) = (shape.head_dim, shape.n_head);
    let mut q = weights.q_b.matvec(qr_norm, nh * hd);
    ops::rope_tail(&mut q, hd, shape.n_rot, pos, rope, false);
    kvquant::indexer_qat_rows(&mut q);

    let mut head_w = weights.proj.matvec(cur, nh);
    let scale = 1.0 / ops::usize_to_f32(hd * nh).sqrt();
    for w in &mut head_w {
        *w *= scale;
    }

    let scores: Vec<f32> = index_comp
        .chunks_exact(hd)
        .take(n_comp)
        .map(|kv| {
            let mut s = 0.0f32;
            for (qh, &w) in q.chunks_exact(hd).zip(&head_w) {
                let dot = dot_f32(kv, qh).max(0.0);
                s += dot * w;
            }
            s
        })
        .collect();
    assert_eq!(scores.len(), n_comp, "index_comp rows");

    for _ in 0..top_k {
        let mut best = 0;
        let mut best_score = NEG_INF;
        for (c, &s) in scores.iter().enumerate() {
            if !allowed[c] && s > best_score {
                best = c;
                best_score = s;
            }
        }
        allowed[best] = true;
    }
    Some(allowed)
}

/// `layer_attention_mixed_one`: sink-aware attention of every head over the
/// raw window rows followed by the compressed rows `allowed` admits
/// (`None` admits all). `q` is `n_head * head_dim`, not pre-scaled.
///
/// # Panics
/// If the slice lengths disagree with `sinks.len()` heads of `head_dim`, or
/// `allowed` is shorter than the compressed rows.
#[must_use]
pub fn mixed_attention(
    q: &[f32],
    raw_kv: &[f32],
    comp_kv: &[f32],
    allowed: Option<&[bool]>,
    sinks: &[f32],
    head_dim: usize,
) -> Vec<f32> {
    assert_eq!(q.len(), sinks.len() * head_dim, "q is n_head * head_dim");
    assert_eq!(raw_kv.len() % head_dim, 0, "raw rows");
    assert_eq!(comp_kv.len() % head_dim, 0, "compressed rows");
    let n_comp = comp_kv.len() / head_dim;
    if let Some(a) = allowed {
        assert!(a.len() >= n_comp, "allowed mask covers the compressed rows");
    }
    let kq_scale = 1.0 / ops::usize_to_f32(head_dim).sqrt();
    let mut out = vec![0.0f32; q.len()];
    let mut score = vec![0.0f32; raw_kv.len() / head_dim + n_comp];
    for ((qh, oh), &sink) in q
        .chunks_exact(head_dim)
        .zip(out.chunks_exact_mut(head_dim))
        .zip(sinks)
    {
        let n_raw = raw_kv.len() / head_dim;
        let mut max_score = sink;
        for (s, kv) in score.iter_mut().zip(raw_kv.chunks_exact(head_dim)) {
            *s = dot_f32(qh, kv) * kq_scale;
            max_score = max_score.max(*s);
        }
        for (r, (s, kv)) in score[n_raw..]
            .iter_mut()
            .zip(comp_kv.chunks_exact(head_dim))
            .enumerate()
        {
            if allowed.is_some_and(|a| !a[r]) {
                *s = NEG_INF;
                continue;
            }
            *s = dot_f32(qh, kv) * kq_scale;
            max_score = max_score.max(*s);
        }

        let mut denom = (sink - max_score).exp();
        for (&s, kv) in score[..n_raw].iter().zip(raw_kv.chunks_exact(head_dim)) {
            let weight = (s - max_score).exp();
            denom += weight;
            for (o, &k) in oh.iter_mut().zip(kv) {
                *o += weight * k;
            }
        }
        for (&s, kv) in score[n_raw..].iter().zip(comp_kv.chunks_exact(head_dim)) {
            if s <= NEG_INF * 0.5 {
                continue;
            }
            let weight = (s - max_score).exp();
            denom += weight;
            for (o, &k) in oh.iter_mut().zip(kv) {
                *o += weight * k;
            }
        }
        let inv = 1.0 / denom;
        for o in oh.iter_mut() {
            *o *= inv;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_without_compressed_rows_is_plain_attention() {
        let q = [0.3f32, 0.1, -0.2, 0.5];
        let raw = [1.0f32, 2.0, 3.0, 4.0, -1.0, 0.5, 0.25, 0.0];
        let sinks = [0.7f32, -0.3];
        let a = mixed_attention(&q, &raw, &[], None, &sinks, 2);
        let b = crate::attn::attention_rows(&q, &raw, &sinks, 2);
        assert_eq!(a, b);
    }

    #[test]
    fn fully_masked_compressed_rows_change_nothing() {
        let q = [0.3f32, 0.1];
        let raw = [1.0f32, 2.0];
        let comp = [9.0f32, 9.0, 7.0, 7.0];
        let a = mixed_attention(&q, &raw, &comp, Some(&[false, false]), &[0.1], 2);
        let b = mixed_attention(&q, &raw, &[], None, &[0.1], 2);
        assert_eq!(a, b);
    }

    fn input(n_comp: usize) -> IndexerInput<'static> {
        IndexerInput {
            cur: &[],
            qr_norm: &[],
            index_comp: &[],
            n_comp,
            pos: 0,
        }
    }

    #[test]
    fn no_rows_means_no_mask_and_full_cover_skips_the_weights() {
        let w = IndexerWeights {
            q_b: Dense::F32(&[]),
            proj: Dense::F32(&[]),
        };
        let shape = IndexerShape {
            n_head: 4,
            head_dim: 128,
            top_k: 3,
            n_rot: 64,
        };
        let rope = RopeParams::for_layer(&ops::RopeShape::FLASH41, true);
        assert!(allowed_decode_one(&w, &shape, &rope, &input(0)).is_none());
        let all = allowed_decode_one(&w, &shape, &rope, &input(3));
        assert_eq!(all, Some(vec![true; 3]));
    }
}
