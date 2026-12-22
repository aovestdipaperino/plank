// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The `NemoChonk` attention layer: `build_mqa` in llama.cpp
//! `src/models/nemochonk.cpp` (the function after `build_nextn`). It is plain
//! multi-query attention: `wq x` reshaped to `[head_dim, n_head]`, `wk x` and
//! `wv x` to one KV head, no q/k norm, no `RoPE`, no gate, softcap or sink, and
//! `kq_scale = 1/sqrtf(n_embd_head_k)`; the result goes through `wo`.
//!
//! `build_indexer_mask` (same file) stores the `LayerNorm`'d indexer key of
//! every token (`build_norm` with `indexer_k_norm`/`_b`, `LLM_NORM`) and
//! returns no mask while the cache holds at most `indexer_top_k` positions;
//! past that, the lightning indexer (`indexer`) picks the `indexer_top_k`
//! positions the query attends over, and `build_attn` uses that mask in
//! place of the causal one. The sequence is limited only by the header's
//! `context_length` (`check_room`).

use super::config::Config;
use super::indexer;
use super::model::{AttnW, Model};
use super::ops::layer_norm;
use crate::error::{Error, Result};
use crate::quant::f64_to_f32;
use crate::qwen4::pool::{MatvecJob, Pool};

/// One attention layer's cache: K and V rows (`head_dim` each, one KV head),
/// f32, and the `LayerNorm`'d indexer keys (`idx_dim` each), kept for the
/// lightning indexer.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AttnCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub idx_k: Vec<f32>,
}

impl AttnCache {
    /// Cached positions.
    #[must_use]
    pub fn len(&self, head_dim: usize) -> usize {
        self.k.len().checked_div(head_dim).unwrap_or(0)
    }

    /// True with no cached position.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.k.is_empty()
    }
}

/// Softmax attention of `n_head` queries over one KV head, scale
/// `1/sqrt(head_dim)`. `q` is `[head][head_dim]`, `k` and `v` are
/// `[pos][head_dim]`; returns `[head][head_dim]`.
///
/// # Panics
/// If a slice is shorter than the shapes imply.
#[must_use]
pub fn attend(q: &[f32], k: &[f32], v: &[f32], n_head: usize, head_dim: usize) -> Vec<f32> {
    let n_pos = k.len().checked_div(head_dim).unwrap_or(0);
    let scale = 1.0 / f64::from(u32::try_from(head_dim).expect("head_dim fits u32")).sqrt();
    let mut out = vec![0f32; n_head * head_dim];
    let mut score = vec![0f64; n_pos];
    for (qh, oh) in q
        .chunks_exact(head_dim)
        .zip(out.chunks_exact_mut(head_dim))
        .take(n_head)
    {
        for (s, kp) in score.iter_mut().zip(k.chunks_exact(head_dim)) {
            let dot: f64 = qh
                .iter()
                .zip(kp)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum();
            *s = dot * scale;
        }
        let max = score.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0f64;
        for s in &mut score {
            *s = (*s - max).exp();
            sum += *s;
        }
        let mut acc = vec![0f64; head_dim];
        for (s, vp) in score.iter().zip(v.chunks_exact(head_dim)) {
            for (a, x) in acc.iter_mut().zip(vp) {
                *a += s / sum * f64::from(*x);
            }
        }
        for (o, a) in oh.iter_mut().zip(&acc) {
            *o = f64_to_f32(*a);
        }
    }
    out
}

/// The cached K and V rows at the positions `keep`, then [`attend`] over
/// them: softmax attention with every other position masked to `-inf`, as
/// `build_top_k_mask` leaves the KQ mask.
///
/// # Panics
/// If a position in `keep` is not cached.
#[must_use]
pub fn attend_kept(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n_head: usize,
    head_dim: usize,
    keep: &[usize],
) -> Vec<f32> {
    let gather = |src: &[f32]| -> Vec<f32> {
        keep.iter()
            .flat_map(|&p| &src[p * head_dim..(p + 1) * head_dim])
            .copied()
            .collect()
    };
    attend(q, &gather(k), &gather(v), n_head, head_dim)
}

/// `Error::Unsupported` once one more position would pass the header's
/// `context_length`.
pub(crate) fn check_room(cfg: &Config, cached: usize) -> Result<()> {
    if cached + 1 > cfg.n_ctx {
        return Err(Error::Unsupported(format!(
            "nemochonk: the context is full ({} tokens, nemochonk.context_length)",
            cfg.n_ctx
        )));
    }
    Ok(())
}

/// The indexer query side, built only when the cache will hold more than
/// `idx_top_k` positions: `idx_q_b(LayerNorm(x))` as `[heads][dim]` and the
/// scaled `idx_proj(x)` weights (`build_indexer_mask`).
fn indexer_query(
    model: &Model,
    pool: &Pool,
    layer: &AttnW,
    x: &[f32],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let cfg = model.config();
    let mut xn = vec![0f32; x.len()];
    layer_norm(
        &mut xn,
        x,
        &model.f32s(&layer.idx_q_norm)?,
        &model.f32s(&layer.idx_q_norm_b)?,
        cfg.ln_eps,
    );
    let mut q = vec![0f32; cfg.idx_heads * cfg.idx_dim];
    let mut w = vec![0f32; cfg.idx_heads];
    let mut jobs = [
        MatvecJob {
            w: model.rows(&layer.idx_q_b)?,
            x: &xn,
            out: &mut q,
        },
        MatvecJob {
            w: model.rows(&layer.idx_proj)?,
            x,
            out: &mut w,
        },
    ];
    pool.matvecs(&mut jobs);
    let scale = indexer::weight_scale(cfg);
    for v in &mut w {
        *v *= scale;
    }
    Ok((q, w))
}

/// One token: appends to `cache`, attends over every cached position
/// (causal) or, once the cache holds more than `cfg.idx_top_k`, over the
/// positions the lightning indexer selects, and writes `out` (`n_embd`,
/// after `wo`).
///
/// # Errors
/// `Error::Unsupported` once the cache would exceed `cfg.n_ctx`. A weight
/// that cannot be read propagates. Every weight, `wo` and the indexer query
/// side included, is read before the append, so on any error the cache is
/// untouched.
pub fn step(
    model: &Model,
    pool: &Pool,
    layer: &AttnW,
    cache: &mut AttnCache,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let cfg = model.config();
    let hd = cfg.head_dim;
    check_room(cfg, cache.len(hd))?;
    let mut query = vec![0f32; cfg.n_head * hd];
    let mut key = vec![0f32; hd];
    let mut val = vec![0f32; hd];
    let mut ik = vec![0f32; cfg.idx_dim];
    let mut jobs = [
        MatvecJob {
            w: model.rows(&layer.wq)?,
            x,
            out: &mut query,
        },
        MatvecJob {
            w: model.rows(&layer.wk)?,
            x,
            out: &mut key,
        },
        MatvecJob {
            w: model.rows(&layer.wv)?,
            x,
            out: &mut val,
        },
        MatvecJob {
            w: model.rows(&layer.idx_k)?,
            x,
            out: &mut ik,
        },
    ];
    pool.matvecs(&mut jobs);
    let mut ik_norm = vec![0f32; cfg.idx_dim];
    layer_norm(
        &mut ik_norm,
        &ik,
        &model.f32s(&layer.idx_k_norm)?,
        &model.f32s(&layer.idx_k_norm_b)?,
        cfg.ln_eps,
    );
    // `build_indexer_mask` compares `n_kv` (padded to 256, the current token
    // included) with `indexer_top_k`; `indexer_top_k` is a multiple of 256
    // in the shipped header, so that is "more than `idx_top_k` after the
    // append".
    let iq = if cache.len(hd) + 1 > cfg.idx_top_k {
        Some(indexer_query(model, pool, layer, x)?)
    } else {
        None
    };
    let wo = model.rows(&layer.wo)?;
    cache.k.extend_from_slice(&key);
    cache.v.extend_from_slice(&val);
    cache.idx_k.extend_from_slice(&ik_norm);
    let att = match iq {
        Some((iq, iw)) => {
            let keep = indexer::select(cfg, &iq, &cache.idx_k, &iw, cfg.idx_top_k);
            attend_kept(&query, &cache.k, &cache.v, cfg.n_head, hd, &keep)
        }
        None => attend(&query, &cache.k, &cache.v, cfg.n_head, hd),
    };
    pool.matvec(&wo, &att, out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::config::{Ffn, Mixer};

    fn toy_cfg(top_k: usize) -> Config {
        Config {
            n_embd: 8,
            n_layer: 1,
            n_vocab: 4,
            n_ctx: 64,
            n_head: 2,
            head_dim: 4,
            n_stream: 1,
            rms_eps: 1e-5,
            ln_eps: 1e-5,
            idx_heads: 1,
            idx_dim: 4,
            idx_top_k: top_k,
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
            mixers: vec![Mixer::Gdn],
            ffns: vec![Ffn::None],
        }
    }

    #[test]
    fn one_position_returns_v_for_every_head() {
        let q = [0.3, -1.0, 2.0, 0.5, 1.0, 1.0, -2.0, 0.1];
        let k = [0.7, 0.2, -0.4, 1.1];
        let v = [1.0, 2.0, 3.0, 4.0];
        let out = attend(&q, &k, &v, 2, 4);
        for head in out.chunks(4) {
            for (o, e) in head.iter().zip(&v) {
                assert!((o - e).abs() < 1e-6, "{o} vs {e}");
            }
        }
    }

    #[test]
    fn two_positions_weight_by_softmax_of_scaled_dots() {
        // head_dim 256 so the scale is 1/16: q.k0 = 0, q.k1 = 16 ln 3
        // gives logits 0 and ln 3, weights [1/4, 3/4].
        let hd = 256;
        let mut q = vec![0f32; hd];
        q[0] = 1.0;
        let mut k = vec![0f32; 2 * hd];
        k[hd] = 16.0 * 3f32.ln();
        let mut v = vec![0f32; 2 * hd];
        v[0] = 4.0;
        v[hd] = 8.0;
        v[1] = 1.0;
        v[hd + 1] = -3.0;
        let out = attend(&q, &k, &v, 1, hd);
        assert!(
            (out[0] - (0.25 * 4.0 + 0.75 * 8.0)).abs() < 1e-5,
            "{}",
            out[0]
        );
        assert!((out[1] - (0.25 - 0.75 * 3.0)).abs() < 1e-5, "{}", out[1]);
        assert!(out[2..].iter().all(|x| x.abs() < 1e-7));
    }

    #[test]
    fn matches_a_direct_softmax_loop_on_three_positions() {
        let hd = 4;
        let query = [0.5f32, -0.25, 1.0, 0.75];
        let keys = [
            1.0f32, 0.0, 0.5, -1.0, 0.2, 0.4, -0.6, 0.8, -1.0, 1.0, 1.0, 0.0,
        ];
        let vals = [
            1.0f32, 2.0, 3.0, 4.0, -1.0, 0.0, 1.0, 2.0, 5.0, 5.0, -5.0, 0.5,
        ];
        let mut logit = [0f64; 3];
        for (p, l) in logit.iter_mut().enumerate() {
            for d in 0..hd {
                *l += f64::from(query[d]) * f64::from(keys[p * hd + d]);
            }
            *l /= 2.0;
        }
        let norm: f64 = logit.iter().map(|l| l.exp()).sum();
        let out = attend(&query, &keys, &vals, 1, hd);
        for d in 0..hd {
            let mut want = 0f64;
            for p in 0..3 {
                want += logit[p].exp() / norm * f64::from(vals[p * hd + d]);
            }
            assert!((f64::from(out[d]) - want).abs() < 1e-6, "d={d}");
        }
    }

    #[test]
    fn cache_len_counts_positions() {
        let mut c = AttnCache::default();
        assert!(c.is_empty() && c.len(4) == 0);
        c.k.extend_from_slice(&[0.0; 8]);
        assert_eq!(c.len(4), 2);
    }

    #[test]
    fn only_past_the_context_length_is_unsupported() {
        let mut cfg = toy_cfg(3);
        cfg.n_ctx = 5;
        assert!(check_room(&cfg, 3).is_ok());
        assert!(check_room(&cfg, 4).is_ok());
        assert!(matches!(check_room(&cfg, 5), Err(Error::Unsupported(_))));
    }

    #[test]
    fn keeping_every_position_is_plain_attention() {
        let hd = 4;
        let q = [0.5f32, -0.25, 1.0, 0.75, 1.0, 0.0, -1.0, 0.5];
        let k = [
            1.0f32, 0.0, 0.5, -1.0, 0.2, 0.4, -0.6, 0.8, -1.0, 1.0, 1.0, 0.0,
        ];
        let v = [
            1.0f32, 2.0, 3.0, 4.0, -1.0, 0.0, 1.0, 2.0, 5.0, 5.0, -5.0, 0.5,
        ];
        assert_eq!(
            attend_kept(&q, &k, &v, 2, hd, &[0, 1, 2]),
            attend(&q, &k, &v, 2, hd)
        );
    }

    #[test]
    fn kept_positions_match_a_masked_softmax() {
        let hd = 4;
        let q = [0.5f32, -0.25, 1.0, 0.75];
        let k = [
            1.0f32, 0.0, 0.5, -1.0, 0.2, 0.4, -0.6, 0.8, -1.0, 1.0, 1.0, 0.0,
        ];
        let v = [
            1.0f32, 2.0, 3.0, 4.0, -1.0, 0.0, 1.0, 2.0, 5.0, 5.0, -5.0, 0.5,
        ];
        // Position 1 masked to -inf: weights over 0 and 2 only.
        let dot = |p: usize| -> f64 {
            (0..hd)
                .map(|d| f64::from(q[d]) * f64::from(k[p * hd + d]))
                .sum::<f64>()
                / 2.0
        };
        let (l0, l2) = (dot(0).exp(), dot(2).exp());
        let out = attend_kept(&q, &k, &v, 1, hd, &[0, 2]);
        for d in 0..hd {
            let want = (l0 * f64::from(v[d]) + l2 * f64::from(v[2 * hd + d])) / (l0 + l2);
            assert!((f64::from(out[d]) - want).abs() < 1e-6, "d={d}");
        }
    }
}
