// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The raw sliding-window KV cache of one layer and the per-token row
//! preparation that feeds it, ported from `refs/ds4/ds4.c`
//! (`layer_attention_raw_swa_one`, `kv_cache_push_raw`).
//!
//! The C function interleaves these with the layer's projections and
//! hyper-connections; this module holds the parts that are KV-cache logic and
//! leaves the projections to the caller. A token's attention over the window
//! is [`crate::attn::attention_rows`] on [`RawCache::rows`].

use crate::kvquant;
use crate::ops::{self, RopeParams};
use crate::quant::f16;

/// Rotate a freshly projected KV row to `pos` and apply the E4M3 round trip
/// to its non-`RoPE` part, as `layer_attention_raw_swa_one` does before
/// `kv_cache_push_raw`.
pub fn encode_kv_row(kv: &mut [f32], n_rot: usize, pos: u32, rope: &RopeParams) {
    ops::rope_tail(kv, kv.len(), n_rot, pos, rope, false);
    kvquant::fp8_kv_quantize_row(kv, n_rot);
}

/// The raw cache of one layer: at most `cap` rows of `head_dim` values, the
/// newest last. Rows are stored through an f16 round trip.
#[derive(Debug, Clone)]
pub struct RawCache {
    head_dim: usize,
    cap: usize,
    rows: Vec<f32>,
    n: usize,
}

impl RawCache {
    /// An empty cache (`kv_cache_init` with `raw_cap == cap`); `cap` is the
    /// model's sliding window (`n_swa`, 128).
    ///
    /// # Panics
    /// If `cap` or `head_dim` is zero.
    #[must_use]
    pub fn new(head_dim: usize, cap: usize) -> Self {
        assert!(head_dim > 0 && cap > 0, "non-empty cache");
        Self {
            head_dim,
            cap,
            rows: vec![0.0; head_dim * cap],
            n: 0,
        }
    }

    /// `kv_cache_push_raw`: append, sliding the window by one row once full.
    ///
    /// # Panics
    /// If `kv` is not `head_dim` values.
    pub fn push(&mut self, kv: &[f32]) {
        assert_eq!(kv.len(), self.head_dim, "one row");
        let at = if self.n < self.cap {
            self.n += 1;
            self.n - 1
        } else {
            self.rows.copy_within(self.head_dim.., 0);
            self.cap - 1
        };
        let dst = &mut self.rows[at * self.head_dim..(at + 1) * self.head_dim];
        for (d, &v) in dst.iter_mut().zip(kv) {
            *d = f16::round_trip(v);
        }
    }

    /// Rows currently held, oldest first (`n_raw * head_dim` values).
    #[must_use]
    pub fn rows(&self) -> &[f32] {
        &self.rows[..self.n * self.head_dim]
    }

    /// Number of rows held (`n_raw`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.n
    }

    /// True before the first push.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(v: f32) -> Vec<f32> {
        vec![v; 4]
    }

    #[test]
    fn fills_then_slides_oldest_out() {
        let mut c = RawCache::new(4, 3);
        assert!(c.is_empty());
        for v in [1.0, 2.0, 3.0] {
            c.push(&row(v));
        }
        assert_eq!(c.len(), 3);
        c.push(&row(4.0));
        assert_eq!(c.len(), 3);
        assert_eq!(c.rows()[0], 2.0);
        assert_eq!(c.rows()[8], 4.0);
    }

    #[test]
    fn rows_are_stored_at_half_precision() {
        let mut c = RawCache::new(1, 2);
        c.push(&[1.0 + 2.0f32.powi(-13)]);
        assert_eq!(c.rows()[0], 1.0);
    }
}
