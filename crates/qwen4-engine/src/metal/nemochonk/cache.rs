// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The attention blocks' GPU caches: the Metal side of
//! [`crate::nemochonk::attn::AttnCache`].
//!
//! Per attention block, one KV head (`Config` refuses more):
//!
//! - `k`, `v`: f16 `[cap][head_dim]` (256 on the real model);
//! - `idx_k`: f32 `[cap][idx_dim]` (128), the `LayerNorm`'d indexer keys,
//!   kept f32 so the lightning indexer's top-k is exact. Allocated here and
//!   exposed; the indexer task fills and reads it.
//!
//! On the real model (8 attention blocks) that is
//! `8 * (2 * 256 * 2 + 128 * 4)` = 12,288 bytes per token.

use crate::metal::{Buffer, Context};
use crate::nemochonk::config::{Config, Mixer};
use crate::{Error, Result};

/// Bytes per cached position of one attention block: f16 K and V plus the
/// f32 indexer key.
#[must_use]
pub const fn block_bytes_per_token(head_dim: usize, idx_dim: usize) -> usize {
    2 * head_dim * 2 + idx_dim * 4
}

/// Whether `AttnCache::idx_k` is stored in `f16` (`PLANK_NEMO_IDX_F16=1`)
/// instead of `f32`, halving lightning-indexer key cache bandwidth and size.
#[must_use]
pub fn idx_f16_from_env() -> bool {
    std::env::var("PLANK_NEMO_IDX_F16").is_ok_and(|v| v == "1")
}

/// One attention block's cache.
#[derive(Debug)]
pub struct AttnCache {
    /// f16 `[cap][head_dim]`.
    pub k: Buffer,
    /// f16 `[cap][head_dim]`.
    pub v: Buffer,
    /// f32 or f16 `[cap][idx_dim]` (see [`Self::idx_f16`]).
    pub idx_k: Buffer,
    cap: usize,
    head_dim: usize,
    idx_dim: usize,
    idx_f16: bool,
}

impl AttnCache {
    /// Lazy shared buffers for `cap` positions (pages commit as written).
    ///
    /// # Errors
    /// `cap == 0`, a zero width, or a failed allocation.
    pub fn new(ctx: &Context, cap: usize, head_dim: usize, idx_dim: usize) -> Result<Self> {
        Self::with_idx_f16(ctx, cap, head_dim, idx_dim, idx_f16_from_env())
    }

    /// As [`Self::new`], with explicit `idx_f16` storage choice.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn with_idx_f16(
        ctx: &Context,
        cap: usize,
        head_dim: usize,
        idx_dim: usize,
        idx_f16: bool,
    ) -> Result<Self> {
        if cap == 0 || head_dim == 0 || idx_dim == 0 {
            return Err(Error::Format(format!(
                "nemo AttnCache: cap {cap} head_dim {head_dim} idx_dim {idx_dim}"
            )));
        }
        let kv = cap
            .checked_mul(head_dim * 2)
            .ok_or_else(|| Error::Format(format!("nemo AttnCache: cap {cap} overflows")))?;
        let idx_elem = if idx_f16 { 2 } else { 4 };
        Ok(Self {
            k: ctx.buffer_lazy(kv)?,
            v: ctx.buffer_lazy(kv)?,
            idx_k: ctx.buffer_lazy(cap * idx_dim * idx_elem)?,
            cap,
            head_dim,
            idx_dim,
            idx_f16,
        })
    }

    /// Whether `idx_k` holds `f16` elements (`2` bytes) instead of `f32` (`4`).
    #[must_use]
    pub const fn idx_f16(&self) -> bool {
        self.idx_f16
    }

    /// Bytes per `idx_k` element (`2` for f16, `4` for f32).
    #[must_use]
    pub const fn idx_elem_bytes(&self) -> usize {
        if self.idx_f16 { 2 } else { 4 }
    }

    /// Positions the cache holds.
    #[must_use]
    pub const fn cap(&self) -> usize {
        self.cap
    }

    /// K/V row width.
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Indexer key width.
    #[must_use]
    pub const fn idx_dim(&self) -> usize {
        self.idx_dim
    }
}

/// Every attention block's cache, indexed by layer (`None` for a GDN block).
#[derive(Debug)]
pub struct KvCache {
    layers: Vec<Option<AttnCache>>,
    cap: usize,
}

impl KvCache {
    /// One [`AttnCache`] of `cap` positions per [`Mixer::Attn`] layer.
    ///
    /// # Errors
    /// As [`AttnCache::new`].
    pub fn new(ctx: &Context, cfg: &Config, cap: usize) -> Result<Self> {
        let layers = cfg
            .mixers
            .iter()
            .map(|m| match m {
                Mixer::Attn => AttnCache::new(ctx, cap, cfg.head_dim, cfg.idx_dim).map(Some),
                Mixer::Gdn => Ok(None),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { layers, cap })
    }

    /// Layer `il`'s cache, `None` for a GDN block or past the last layer.
    #[must_use]
    pub fn layer(&self, il: usize) -> Option<&AttnCache> {
        self.layers.get(il).and_then(Option::as_ref)
    }

    /// Positions every block holds.
    #[must_use]
    pub const fn cap(&self) -> usize {
        self.cap
    }

    /// Bytes per cached position over every attention block of `cfg`.
    #[must_use]
    pub fn bytes_per_token(cfg: &Config) -> usize {
        let blocks = cfg.mixers.iter().filter(|m| **m == Mixer::Attn).count();
        blocks * block_bytes_per_token(cfg.head_dim, cfg.idx_dim)
    }
}
