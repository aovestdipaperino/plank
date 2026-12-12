// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! One Qwen4 attention layer's GPU cache in the C layout (`qwen4_graph_alloc`,
//! `ds4.c` ~59190): f16 K/V, f32 raw indexer keys, and f16 pooled block keys.

use super::{IDX_HEAD_DIM, KV_DIM};
use crate::Result;
use crate::metal::{Batch, Buffer, Context};
use crate::qwen4::state::KvF16;

/// One attention layer's GPU cache (`layer_k_cache`, `layer_v_cache`,
/// `layer_ik_cache`, `layer_block_key`).
#[derive(Debug)]
pub struct LayerCache {
    pub k: Buffer,
    pub v: Buffer,
    pub ik: Buffer,
    pub block_k: Buffer,
    ctx_cap: usize,
}

impl LayerCache {
    /// Allocates lazy shared buffers for `ctx_cap` positions: f16 K/V
    /// (`ctx_cap * 512 * 2` bytes each), f32 raw indexer keys
    /// (`ctx_cap * 128 * 4` bytes), and f16 pooled block keys
    /// (`(ctx_cap / 4 + 1) * 128 * 2` bytes). Pages commit as written.
    ///
    /// # Errors
    /// When Metal cannot allocate a buffer.
    pub fn new(ctx: &Context, ctx_cap: usize) -> Result<Self> {
        let cap = ctx_cap.max(1);
        let n_block_cap = cap / 4 + 1;
        Ok(Self {
            k: ctx.buffer_lazy(cap * KV_DIM * 2)?,
            v: ctx.buffer_lazy(cap * KV_DIM * 2)?,
            ik: ctx.buffer_lazy(cap * IDX_HEAD_DIM * 4)?,
            block_k: ctx.buffer_lazy(n_block_cap * IDX_HEAD_DIM * 2)?,
            ctx_cap: cap,
        })
    }

    /// Context capacity in positions.
    #[must_use]
    pub const fn ctx_cap(&self) -> usize {
        self.ctx_cap
    }

    /// Writes a CPU [`KvF16`] into rows `0..kv.len()` (between batches only).
    ///
    /// # Panics
    /// If `kv` exceeds `ctx_cap`.
    pub fn upload(&self, kv: &KvF16) {
        assert!(kv.len() <= self.ctx_cap, "KvF16 exceeds LayerCache ctx_cap");
        if !kv.k.is_empty() {
            self.k.write(0, &u16s_to_le(&kv.k));
        }
        if !kv.v.is_empty() {
            self.v.write(0, &u16s_to_le(&kv.v));
        }
        if !kv.idx_k.is_empty() {
            self.ik.write_f32(0, &kv.idx_k);
        }
        if !kv.block_k.is_empty() {
            self.block_k.write(0, &u16s_to_le(&kv.block_k));
        }
    }

    /// Reads rows `0..n` back as a CPU [`KvF16`] (after any writing batch has
    /// finished).
    ///
    /// # Panics
    /// If `n` exceeds `ctx_cap`.
    #[must_use]
    pub fn download(&self, n: usize) -> KvF16 {
        assert!(n <= self.ctx_cap, "download exceeds LayerCache ctx_cap");
        let n_blocks = n / 4;
        KvF16 {
            k: le_to_u16s(&self.k.read_bytes(0, n * KV_DIM * 2)),
            v: le_to_u16s(&self.v.read_bytes(0, n * KV_DIM * 2)),
            idx_k: self.ik.read_f32(0, n * IDX_HEAD_DIM),
            block_k: le_to_u16s(&self.block_k.read_bytes(0, n_blocks * IDX_HEAD_DIM * 2)),
        }
    }

    /// Encodes GPU copies of rows `0..n` (K, V, raw indexer keys) and the
    /// pooled block keys through block `n / 4` (the one a later token
    /// completes, so a fork carries its partial state) into `dst`.
    ///
    /// # Errors
    /// `n` above either cache's capacity, or a Metal failure.
    pub fn copy_rows_to(&self, batch: &mut Batch<'_>, dst: &Self, n: usize) -> Result<()> {
        if n > self.ctx_cap || n > dst.ctx_cap {
            return Err(crate::Error::Format(format!(
                "qwen4 LayerCache::copy_rows_to: {n} rows past a capacity of {}/{}",
                self.ctx_cap, dst.ctx_cap
            )));
        }
        if n > 0 {
            let kv = n * KV_DIM * 2;
            batch.copy(dst.k.view(0, kv), self.k.view(0, kv))?;
            batch.copy(dst.v.view(0, kv), self.v.view(0, kv))?;
            let ik = n * IDX_HEAD_DIM * 4;
            batch.copy(dst.ik.view(0, ik), self.ik.view(0, ik))?;
        }
        let blocks = (n / 4 + 1)
            .min(self.ctx_cap / 4 + 1)
            .min(dst.ctx_cap / 4 + 1);
        let bk = blocks * IDX_HEAD_DIM * 2;
        batch.copy(dst.block_k.view(0, bk), self.block_k.view(0, bk))
    }

    /// Zeroes rows `start..end` (clamped to `ctx_cap`) and any pooled block
    /// keys from `start / 4` through `end.div_ceil(4)` (between batches only).
    pub fn zero_rows(&mut self, start: usize, end: usize) {
        let s = start.min(self.ctx_cap);
        let e = end.min(self.ctx_cap);
        if s >= e {
            return;
        }
        let n = e - s;
        self.k.slice_mut(s * KV_DIM * 2, n * KV_DIM * 2).fill(0);
        self.v.slice_mut(s * KV_DIM * 2, n * KV_DIM * 2).fill(0);
        self.ik
            .slice_mut(s * IDX_HEAD_DIM * 4, n * IDX_HEAD_DIM * 4)
            .fill(0);
        let bs = s / 4;
        let be = e.div_ceil(4).min(self.ctx_cap / 4 + 1);
        if bs < be {
            self.block_k
                .slice_mut(bs * IDX_HEAD_DIM * 2, (be - bs) * IDX_HEAD_DIM * 2)
                .fill(0);
        }
    }
}

fn u16s_to_le(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn le_to_u16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}
