// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The streaming KV compressor, ported from `refs/ds4/ds4.c`
//! (`compressor_decode_one`, `compressor_pool_decode_state`,
//! `compressor_finish_prefill_state_cpu`, `kv_cache_push_comp`).
//!
//! Every `ratio` tokens the compressor pools the last window of projected
//! rows, weighted by a per-dimension softmax over learned scores, into one
//! compressed row. Ratio 4 layers keep two overlapping lanes (`coff == 2`).

use crate::dense::Dense;
use crate::kvquant;
use crate::ops::{self, NEG_INF, RopeParams};
use crate::quant::f16;

/// Which cache the compressed row feeds, which picks its final round trip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lane {
    /// Attention KV rows: E4M3 on the non-`RoPE` part.
    Attention,
    /// Indexer rows (128 wide): Hadamard + FP4.
    Indexer,
}

/// Weights of one compressor (`attn_compressor_*` or `indexer_compressor_*`).
#[derive(Debug, Clone, Copy)]
pub struct CompressorWeights<'a> {
    /// KV projection, `coff * head_dim` rows.
    pub wkv: Dense<'a>,
    /// Score projection, same shape as `wkv`.
    pub wgate: Dense<'a>,
    /// Absolute position embedding, `ratio` rows of `coff * head_dim`.
    pub ape: &'a [f32],
    /// Output norm weight, `head_dim` values.
    pub norm: &'a [f32],
}

/// What emitting a row needs besides the weights.
#[derive(Debug, Clone, Copy)]
pub struct Emit {
    /// `RoPE` constants of the layer (compressed layers use the long-context set).
    pub rope: RopeParams,
    pub n_rot: usize,
    pub lane: Lane,
    /// `rms_eps`.
    pub eps: f32,
}

/// Rolling state of one compressor lane.
#[derive(Debug, Clone, PartialEq)]
pub struct Compressor {
    head_dim: usize,
    ratio: usize,
    state_kv: Vec<f32>,
    state_score: Vec<f32>,
}

impl Compressor {
    /// Fresh state (`kv_cache_init`): zero rows, scores at `-inf`.
    ///
    /// # Panics
    /// If `ratio` or `head_dim` is zero.
    #[must_use]
    pub fn new(head_dim: usize, ratio: usize) -> Self {
        assert!(head_dim > 0 && ratio > 0, "non-empty window");
        let coff = if ratio == 4 { 2 } else { 1 };
        let n = coff * head_dim * coff * ratio;
        Self {
            head_dim,
            ratio,
            state_kv: vec![0.0; n],
            state_score: vec![NEG_INF; n],
        }
    }

    /// Rows of the state buffers: `coff * ratio`.
    fn width(&self) -> usize {
        if self.ratio == 4 {
            2 * self.head_dim
        } else {
            self.head_dim
        }
    }

    /// The rolling projected rows (`state_kv`), `coff * ratio` rows of `width`.
    #[must_use]
    pub fn state_kv(&self) -> &[f32] {
        &self.state_kv
    }

    /// The rolling scores (`state_score`), same layout as [`Self::state_kv`].
    #[must_use]
    pub fn state_score(&self) -> &[f32] {
        &self.state_score
    }

    /// Replace both state buffers (resuming from a saved cache).
    ///
    /// # Panics
    /// If either length differs from the state size.
    pub fn set_state(&mut self, kv: &[f32], score: &[f32]) {
        assert_eq!(kv.len(), self.state_kv.len(), "state_kv size");
        assert_eq!(score.len(), self.state_score.len(), "state_score size");
        self.state_kv.copy_from_slice(kv);
        self.state_score.copy_from_slice(score);
    }

    /// `compressor_finish_prefill_state_cpu`: after a prefill of `n_tokens`,
    /// clear the state rows the streaming path would not have written yet.
    pub fn finish_prefill(&mut self, n_tokens: usize) {
        let width = self.width();
        let rem = n_tokens % self.ratio;
        let (start, end) = if self.ratio == 4 {
            (self.ratio + rem, 2 * self.ratio)
        } else {
            (rem, self.ratio)
        };
        for row in start..end {
            self.state_kv[row * width..(row + 1) * width].fill(0.0);
            self.state_score[row * width..(row + 1) * width].fill(NEG_INF);
        }
    }

    /// `compressor_pool_decode_state`: softmax-weighted pooling of the window.
    #[must_use]
    pub fn pool(&self) -> Vec<f32> {
        let (hd, ratio, width) = (self.head_dim, self.ratio, self.width());
        let (kv, sc) = (&self.state_kv, &self.state_score);
        let mut out = vec![0.0f32; hd];
        for (j, o) in out.iter_mut().enumerate() {
            let mut max_score = NEG_INF;
            if ratio == 4 {
                for r in 0..ratio {
                    max_score = max_score.max(sc[r * width + j]);
                    max_score = max_score.max(sc[(ratio + r) * width + hd + j]);
                }
            } else {
                for r in 0..ratio {
                    max_score = max_score.max(sc[r * width + j]);
                }
            }
            if max_score <= NEG_INF * 0.5 {
                *o = 0.0;
                continue;
            }
            let mut denom = 0.0f32;
            let mut sum = 0.0f32;
            if ratio == 4 {
                for r in 0..ratio {
                    let wp = (sc[r * width + j] - max_score).exp();
                    let wc = (sc[(ratio + r) * width + hd + j] - max_score).exp();
                    denom += wp + wc;
                    sum += wp * kv[r * width + j];
                    sum += wc * kv[(ratio + r) * width + hd + j];
                }
            } else {
                for r in 0..ratio {
                    let w = (sc[r * width + j] - max_score).exp();
                    denom += w;
                    sum += w * kv[r * width + j];
                }
            }
            *o = if denom > 0.0 { sum / denom } else { 0.0 };
        }
        out
    }

    /// `compressor_decode_one`: project `x` (the layer's attention-normed
    /// activation) for token `pos`, update the state, and on every
    /// `ratio`-th token return the new compressed row (before it is stored
    /// through [`CompCache::push`]).
    ///
    /// # Panics
    /// If the weights are smaller than the shapes require, or `pos` is below
    /// `ratio - 1` at an emission.
    pub fn decode_one(
        &mut self,
        w: &CompressorWeights<'_>,
        x: &[f32],
        pos: usize,
        emit: &Emit,
    ) -> Option<Vec<f32>> {
        let (hd, ratio, width) = (self.head_dim, self.ratio, self.width());
        let pos_mod = pos % ratio;
        let row = if ratio == 4 { ratio + pos_mod } else { pos_mod };
        let kv_cur = w.wkv.matvec(x, width);
        let mut sc_cur = w.wgate.matvec(x, width);
        for (j, s) in sc_cur.iter_mut().enumerate() {
            *s += w.ape[pos_mod * width + j];
        }
        self.state_kv[row * width..(row + 1) * width].copy_from_slice(&kv_cur);
        self.state_score[row * width..(row + 1) * width].copy_from_slice(&sc_cur);

        if !(pos + 1).is_multiple_of(ratio) {
            return None;
        }

        let pooled = self.pool();
        let rms = ops::inv_rms(&pooled, emit.eps);
        let mut out: Vec<f32> = pooled
            .iter()
            .zip(w.norm)
            .map(|(&p, &n)| p * rms * n)
            .collect();
        let comp_pos = u32::try_from(pos + 1 - ratio).expect("position fits u32");
        ops::rope_tail(&mut out, hd, emit.n_rot, comp_pos, &emit.rope, false);
        match emit.lane {
            Lane::Attention => kvquant::fp8_kv_quantize_row(&mut out, emit.n_rot),
            Lane::Indexer => kvquant::indexer_qat_row(&mut out),
        }

        if ratio == 4 {
            // The C copies the second half of the window into the first and
            // then copies it back, leaving the second half as it was.
            self.state_kv
                .copy_within(ratio * width..2 * ratio * width, 0);
            self.state_score
                .copy_within(ratio * width..2 * ratio * width, 0);
        }
        Some(out)
    }
}

/// A compressed-row cache (`attn_comp_kv` or `index_comp_kv`): rows stored
/// through an f16 round trip, with a fixed capacity.
#[derive(Debug, Clone)]
pub struct CompCache {
    row_dim: usize,
    cap: usize,
    rows: Vec<f32>,
}

impl CompCache {
    /// An empty cache holding at most `cap` rows of `row_dim` values.
    #[must_use]
    pub fn new(row_dim: usize, cap: usize) -> Self {
        Self {
            row_dim,
            cap,
            rows: Vec::new(),
        }
    }

    /// `kv_cache_push_comp`.
    ///
    /// # Panics
    /// When the capacity is exceeded (the C dies) or `kv` is not one row.
    pub fn push(&mut self, kv: &[f32]) {
        assert_eq!(kv.len(), self.row_dim, "one row");
        assert!(
            self.len() < self.cap,
            "compressed KV cache capacity exceeded"
        );
        self.rows.extend(kv.iter().map(|&v| f16::round_trip(v)));
    }

    /// All rows, oldest first.
    #[must_use]
    pub fn rows(&self) -> &[f32] {
        &self.rows
    }

    /// Number of rows held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len() / self.row_dim
    }

    /// True before the first emission.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_window_pools_to_zero() {
        assert_eq!(Compressor::new(8, 2).pool(), vec![0.0; 8]);
        assert_eq!(Compressor::new(8, 4).pool(), vec![0.0; 8]);
    }

    #[test]
    fn finish_prefill_keeps_the_written_rows() {
        let mut c = Compressor::new(2, 4);
        let n = c.state_kv.len();
        c.set_state(&vec![1.0; n], &vec![0.5; n]);
        c.finish_prefill(6);
        let width = 4;
        // Ratio 4: rows 4 + 6 % 4 .. 8 are cleared, rows 0..6 survive.
        assert_eq!(c.state_kv[..6 * width], vec![1.0; 6 * width]);
        assert_eq!(c.state_kv[6 * width..], vec![0.0; 2 * width]);
        assert_eq!(c.state_score[6 * width..], vec![NEG_INF; 2 * width]);
    }

    #[test]
    fn comp_cache_rounds_to_half() {
        let mut c = CompCache::new(1, 2);
        c.push(&[1.0 + 2.0f32.powi(-13)]);
        assert_eq!(c.rows(), &[1.0]);
        assert_eq!(c.len(), 1);
    }

    #[test]
    #[should_panic(expected = "capacity")]
    fn comp_cache_dies_at_capacity() {
        let mut c = CompCache::new(1, 1);
        c.push(&[1.0]);
        c.push(&[1.0]);
    }
}
