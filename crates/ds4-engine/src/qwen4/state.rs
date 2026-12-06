// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The CPU session's state in the GPU's storage layout (M3).
//!
//! K and V are stored as f16 bits, rounded on write with
//! [`f16::from_f32`] exactly where `kernel_qwen4_attn_prep` stores `(half)`;
//! raw indexer keys stay f32 (`ik_cache` is `float`); a pooled block key is
//! computed once its block of 4 completes and stored f16, as
//! `kernel_qwen4_idx_block_key` does. M2's `RefState` keeps f32 and pools on
//! the fly: it is the C oracle, not a session.

use crate::quant::f16;
use crate::qwen4::attn::IDX_DIM;

/// One attention layer's session cache in the GPU's layout: K (after norm
/// and rope) and V as f16 bits, raw indexer keys f32, pooled block keys f16
/// (one per complete block of 4). Rows are `n_head_kv * head_dim` for K/V,
/// 128 for keys.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct KvF16 {
    pub k: Vec<u16>,
    pub v: Vec<u16>,
    pub idx_k: Vec<f32>,
    pub block_k: Vec<u16>,
}

impl KvF16 {
    /// Bytes held per position, for the memory figures: K and V f16
    /// (2 x 512 values x 2 bytes), the raw key f32 (128 x 4), a quarter of
    /// a block key f16 (128 x 2 / 4). 26,240 over the 10 attention layers.
    pub const BYTES_PER_POS: usize = 2 * 2 * 512 + 512 + 64;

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

    /// Complete blocks whose pooled key is cached (`len() / 4`).
    #[must_use]
    pub fn blocks(&self) -> usize {
        self.block_k.len() / IDX_DIM
    }

    /// Values in one K (or V) row.
    fn kv_row(&self) -> usize {
        self.k.len().checked_div(self.len()).unwrap_or(0)
    }

    /// Keeps positions `0..n` and the blocks complete within them (`n / 4`);
    /// `n >= len()` changes nothing.
    pub fn truncate(&mut self, n: usize) {
        if n >= self.len() {
            return;
        }
        let row = self.kv_row();
        self.k.truncate(n * row);
        self.v.truncate(n * row);
        self.idx_k.truncate(n * IDX_DIM);
        self.block_k.truncate(n / 4 * IDX_DIM);
    }

    /// K of position `t`, KV head `kvh`, widened: `out.len()` values from
    /// `t * row + kvh * out.len()`.
    ///
    /// # Panics
    /// If the row is outside the cache.
    pub fn k_row(&self, t: usize, kvh: usize, out: &mut [f32]) {
        widen(&self.k, t * self.kv_row() + kvh * out.len(), out);
    }

    /// V of position `t`, KV head `kvh`, widened as [`Self::k_row`].
    ///
    /// # Panics
    /// If the row is outside the cache.
    pub fn v_row(&self, t: usize, kvh: usize, out: &mut [f32]) {
        widen(&self.v, t * self.kv_row() + kvh * out.len(), out);
    }
}

fn widen(src: &[u16], start: usize, out: &mut [f32]) {
    let n = out.len();
    for (o, &h) in out.iter_mut().zip(&src[start..start + n]) {
        *o = f16::to_f32(h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pushed(n: usize) -> KvF16 {
        let mut c = KvF16::default();
        for t in 0..n {
            c.k.extend(std::iter::repeat_n(1u16, 512));
            c.v.extend(std::iter::repeat_n(2u16, 512));
            c.idx_k.extend(std::iter::repeat_n(0.5f32, 128));
            if (t + 1).is_multiple_of(4) {
                c.block_k.extend(std::iter::repeat_n(3u16, 128));
            }
        }
        c
    }

    #[test]
    fn kv_f16_len_and_blocks_agree() {
        for n in 1..=9 {
            let c = pushed(n);
            assert_eq!(c.len(), n);
            assert!(!c.is_empty());
            assert_eq!(c.blocks(), n / 4, "{n} positions");
        }
        assert!(KvF16::default().is_empty());
    }

    #[test]
    fn kv_f16_truncate_keeps_complete_blocks() {
        for n in 0..=9 {
            let mut c = pushed(9);
            c.truncate(n);
            assert_eq!(c, pushed(n), "truncate to {n}");
            assert_eq!(c.blocks(), n / 4);
        }
        let mut c = pushed(5);
        c.truncate(7);
        assert_eq!(c, pushed(5), "truncate past the end changes nothing");
    }

    #[test]
    fn kv_f16_bytes_per_position() {
        assert_eq!(KvF16::BYTES_PER_POS, 2_624);
        assert_eq!(KvF16::BYTES_PER_POS * 10, 26_240);
    }
}
