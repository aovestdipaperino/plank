// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Attention over a set of KV rows with a learned sink, and the grouped
//! output projection, ported from the scalar C in `refs/ds4/ds4.c`
//! (`layer_attention_rows_one`, `layer_grouped_out_one`). Plain slices, no
//! model types: the caller passes `Q8_0` weight rows as bytes.

use crate::quant::q8_0::{self, Activation};

/// `dot_f32` scalar branch: a left-to-right f32 accumulation.
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        acc += x * y;
    }
    acc
}

/// `layer_attention_rows_one`: sink-aware attention of every head over
/// `kv_rows` (one shared K=V row set, `head_dim` values per row).
///
/// `q` holds `n_head * head_dim` values and is **not** pre-scaled: each dot is
/// multiplied by `1 / sqrt(head_dim)` here, as in the C. `sinks` holds one
/// learned logit per head; it joins the softmax denominator but contributes
/// no value vector. Returns `n_head * head_dim` values.
///
/// # Panics
/// If the slice lengths disagree with `sinks.len()` heads of `head_dim`.
#[must_use]
pub fn attention_rows(q: &[f32], kv_rows: &[f32], sinks: &[f32], head_dim: usize) -> Vec<f32> {
    assert_eq!(q.len(), sinks.len() * head_dim, "q is n_head * head_dim");
    assert_eq!(kv_rows.len() % head_dim, 0, "kv is whole rows");
    let kq_scale = 1.0 / super::ops::usize_to_f32(head_dim).sqrt();
    let mut out = vec![0.0f32; q.len()];
    let mut score = vec![0.0f32; kv_rows.len() / head_dim];
    for ((qh, oh), &sink) in q
        .chunks_exact(head_dim)
        .zip(out.chunks_exact_mut(head_dim))
        .zip(sinks)
    {
        let mut max_score = sink;
        for (s, kv) in score.iter_mut().zip(kv_rows.chunks_exact(head_dim)) {
            *s = dot_f32(qh, kv) * kq_scale;
            if *s > max_score {
                max_score = *s;
            }
        }
        let mut denom = (sink - max_score).exp();
        for (&s, kv) in score.iter().zip(kv_rows.chunks_exact(head_dim)) {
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

/// Geometry of the grouped output projection. The model uses 8 groups, a
/// rank of 1024 and `group_dim = head_dim * n_head / 8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupedOut {
    pub n_groups: usize,
    pub group_dim: usize,
    pub rank: usize,
    pub out_dim: usize,
}

/// `layer_grouped_out_one`: each group's slice of `heads` is quantized and
/// projected to `rank` values by its own rows of `w_a`
/// (`matvec_q8_0_grouped_rows`), then the concatenated low vector is
/// projected to `out_dim` by `w_b` (`matvec_q8_0`).
///
/// # Panics
/// If `heads`, `w_a` or `w_b` are shorter than `shape` requires.
#[must_use]
pub fn grouped_out(heads: &[f32], w_a: &[u8], w_b: &[u8], shape: GroupedOut) -> Vec<f32> {
    let GroupedOut {
        n_groups,
        group_dim,
        rank,
        out_dim,
    } = shape;
    assert!(heads.len() >= n_groups * group_dim, "heads");
    let a_stride = q8_0::row_bytes(group_dim);
    assert!(w_a.len() >= n_groups * rank * a_stride, "w_a rows");
    let mut low = vec![0.0f32; n_groups * rank];
    for (g, (x, low_g)) in heads
        .chunks_exact(group_dim)
        .zip(low.chunks_exact_mut(rank))
        .take(n_groups)
        .enumerate()
    {
        let act = Activation::quantize(x);
        q8_0::matvec(&w_a[g * rank * a_stride..], &act, group_dim, low_g);
    }
    let act = Activation::quantize(&low);
    let mut out = vec![0.0f32; out_dim];
    q8_0::matvec(w_b, &act, low.len(), &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_row_with_dominant_sink_attends_to_nothing() {
        let out = attention_rows(&[1.0, 0.0], &[5.0, 5.0], &[60.0], 2);
        assert!(out.iter().all(|v| v.abs() < 1.0e-20), "{out:?}");
    }

    #[test]
    fn sink_free_weights_sum_to_one_over_equal_rows() {
        // Two identical rows and a very negative sink: output is the row.
        let out = attention_rows(&[0.3, 0.1], &[2.0, 4.0, 2.0, 4.0], &[-80.0], 2);
        assert!((out[0] - 2.0).abs() < 1.0e-6 && (out[1] - 4.0).abs() < 1.0e-6);
    }

    #[test]
    fn zero_heads_zero_output() {
        let shape = GroupedOut {
            n_groups: 1,
            group_dim: 32,
            rank: 1,
            out_dim: 1,
        };
        let w = vec![0u8; q8_0::BLOCK_BYTES];
        assert_eq!(grouped_out(&[0.0; 32], &w, &w, shape), vec![0.0]);
    }
}
