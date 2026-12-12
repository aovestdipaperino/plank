// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Qwen4 gated GQA attention with the QSA block indexer on Metal: ports
//! `qwen4_graph_attention` (`ds4.c` ~59700), `qwen4_graph_attention_tail`
//! (~59642), and `qwen4_graph_attention_core` (~59591) for any `t` up to
//! `cap_tokens`.

use super::args::{
    AttnDecodeArgs, AttnPrepArgs, IdxBlockKeyArgs, IdxExpandArgs, IdxScoreArgs, IdxSelectArgs,
};
use super::cache::LayerCache;
use super::weights::ResAttn;
use super::{
    ATTN_MAX_SPLITS, HEAD_DIM, IDX_HEAD_DIM, IDX_HEADS, IQ_DIM, N_HEAD, N_HEAD_KV, N_ROT, Q_DIM,
    RMS_EPS, ROPE_BASE, Scratch, dense,
};
use crate::metal::{Args, Batch, Grid, View};
use crate::qwen4::rope::Rope;
use crate::{Error, Result};

/// QSA block pooling ratio (4 tokens per block).
const RATIO: usize = 4;

/// Default keys per split in `qwen4_attn_split_keys` (`ds4_metal.m` ~49298).
const SPLIT_KEYS: usize = 32;

/// Simdgroups per threadgroup of `kernel_qwen4_attn_decode_npt8`
/// (`QWEN4_ATTN_NSG`, `ds4_metal.m` ~48391).
const ATTN_NSG: usize = 4;

/// The rotary frequency table and magnitude scale passed in Metal kernel args
/// (`rope_freq[32]`, `rope_mscale`, `rope_base`), built from M2's [`Rope`].
#[derive(Debug, Clone, Copy)]
pub struct RopeArgs {
    pub freq: [f32; 32],
    pub mscale: f32,
    pub base: f32,
}

impl RopeArgs {
    /// Extracts the kernel table from [`Rope`].
    #[must_use]
    pub fn from_rope(r: &Rope) -> Self {
        Self {
            freq: *r.freq(),
            mscale: r.mscale(),
            base: ROPE_BASE,
        }
    }
}

/// `qwen4_graph_attention` (`ds4.c` ~59700) for any `t` in `1..=scratch.cap_tokens`:
/// 1. `q` gemv into `s.qg`, and at `t <= 2` fused `multi_gemv` of `k`, `v`,
///    `idx_q`, `idx_k` (four separate `dense::gemv` calls at `t > 2`).
/// 2. `attn_prep` (`ds4_metal.m` ~49141): writes normed/roped `q`, `gate`,
///    `iqn`, and appends f16 K/V and f32 raw indexer key to `c` at `pos0..`.
/// 3. `idx_block_key` (~49189) for every block of 4 completed in this call.
/// 4. Dense rows (below `sparse_pos = (k_blocks + 1) * 4 - 1`) through
///    `attn_decode` (~49308, `attn_mm`/`attn_mm_nax` when `t > 2` and
///    `n_dense > 8`, `attn_decode_npt8` with splits only when `t <= 2`);
///    sparse rows through `idx_score` (`idx_score_mm`/`_nax` when
///    `n_sparse > 2`, `_vec` on M5 otherwise), `idx_select` (`_pre` only when
///    `n_sparse <= 2` and `n_blocks > 8 * top_k` on M5), `idx_expand`, and
///    `attn_decode` (`attn_mm`/`_nax` when `n_sparse > 8`).
/// 5. `attn_output` gemv into `s.blk`.
///
/// # Errors
/// `t == 0`, `t > s.cap_tokens`, `pos0 + t > c.ctx_cap()`, undersized `pos3`,
/// or a Metal failure.
#[expect(clippy::too_many_arguments, reason = "the planned interface")]
pub fn step(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResAttn,
    cache: &LayerCache,
    pos3: View<'_>,
    rope: &RopeArgs,
    pos0: usize,
    t: usize,
) -> Result<()> {
    if t == 0 || t > scratch.cap_tokens {
        return Err(Error::Unsupported(format!(
            "qwen4::attn::step requires T in 1..={} (got {t})",
            scratch.cap_tokens
        )));
    }
    let cap = cache.ctx_cap();
    if pos0 + t > cap || pos3.bytes() < (pos0 + t) * 16 {
        return Err(Error::Format(
            "qwen4 attn::step: pos0 + t exceeds cache_cap or pos3".into(),
        ));
    }

    project(batch, scratch, w, t)?;
    core(batch, scratch, w, cache, pos3, rope, pos0, t)?;
    dense::gemv(batch, scratch.blk.all(), &w.out, scratch.attn_o.all(), t)
}

/// The row-independent input projections of an attention layer over `t`
/// rows of `s.mixed`: `q` (with its gate), `k`, `v`, and the indexer's
/// `idx_q`/`idx_k`, into `s.qg`, `s.kp`, `s.vp`, `s.iq`, `s.ik`.
///
/// # Errors
/// A Metal failure.
pub(crate) fn project(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResAttn,
    t: usize,
) -> Result<()> {
    if t <= 2 {
        batch.overlap(|b| {
            dense::gemv(b, scratch.qg.all(), &w.q, scratch.mixed.all(), t)?;
            dense::multi_gemv(
                b,
                scratch.mixed.all(),
                t,
                &[
                    (scratch.kp.all(), &w.k),
                    (scratch.vp.all(), &w.v),
                    (scratch.iq.all(), &w.idx_q),
                    (scratch.ik.all(), &w.idx_k),
                ],
            )
        })?;
    } else {
        dense::gemv(batch, scratch.qg.all(), &w.q, scratch.mixed.all(), t)?;
        dense::gemv(batch, scratch.kp.all(), &w.k, scratch.mixed.all(), t)?;
        dense::gemv(batch, scratch.vp.all(), &w.v, scratch.mixed.all(), t)?;
        dense::gemv(batch, scratch.iq.all(), &w.idx_q, scratch.mixed.all(), t)?;
        dense::gemv(batch, scratch.ik.all(), &w.idx_k, scratch.mixed.all(), t)?;
    }
    Ok(())
}

/// The stateful middle of an attention layer over `t` rows already
/// projected into `s` ([`project`]): rope and cache writes, the indexer's
/// block keys, and sparse attention into `s.attn_o`.
///
/// # Errors
/// `pos0 + t` past the cache or `pos3`, or a Metal failure.
#[expect(clippy::too_many_arguments, reason = "the planned interface")]
pub(crate) fn core(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResAttn,
    cache: &LayerCache,
    pos3: View<'_>,
    rope: &RopeArgs,
    pos0: usize,
    t: usize,
) -> Result<()> {
    let io = CoreIo::of(scratch);
    core_io(batch, scratch, &io, w, cache, pos3, rope, pos0, t)
}

/// Where [`core_io`] reads its projected rows and writes its output:
/// `scratch`'s own buffers for [`core`], a fan-out driver's rows for a slot,
/// so the slot's core needs no copies in and out.
pub(crate) struct CoreIo<'a> {
    pub qg: View<'a>,
    pub kp: View<'a>,
    pub vp: View<'a>,
    pub iq: View<'a>,
    pub ik: View<'a>,
    pub attn_o: View<'a>,
}

impl<'a> CoreIo<'a> {
    /// `scratch`'s own projection and output buffers.
    pub(crate) fn of(scratch: &'a Scratch) -> Self {
        Self {
            qg: scratch.qg.all(),
            kp: scratch.kp.all(),
            vp: scratch.vp.all(),
            iq: scratch.iq.all(),
            ik: scratch.ik.all(),
            attn_o: scratch.attn_o.all(),
        }
    }
}

/// [`core`] with its projected rows read from, and its output written to,
/// `io` instead of `scratch`; every temporary stays in `scratch`.
#[expect(clippy::too_many_arguments, reason = "the planned interface plus io")]
pub(crate) fn core_io(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    io: &CoreIo<'_>,
    w: &ResAttn,
    cache: &LayerCache,
    pos3: View<'_>,
    rope: &RopeArgs,
    pos0: usize,
    t: usize,
) -> Result<()> {
    if t == 0 || t > scratch.cap_tokens {
        return Err(Error::Unsupported(format!(
            "qwen4::attn::core requires T in 1..={} (got {t})",
            scratch.cap_tokens
        )));
    }
    if pos0 + t > cache.ctx_cap() || pos3.bytes() < (pos0 + t) * 16 {
        return Err(Error::Format(
            "qwen4 attn::core: pos0 + t exceeds cache_cap or pos3".into(),
        ));
    }
    attn_prep(batch, scratch, io, w, cache, pos3, rope, pos0, t)?;

    let last = pos0 + t - 1;
    let first_block = pos0 / RATIO;
    let n_blocks_after = (last + 1) / RATIO;
    if n_blocks_after > first_block {
        idx_block_key(
            batch,
            w,
            cache,
            pos3,
            rope,
            first_block,
            n_blocks_after - first_block,
        )?;
    }

    attention_core(batch, scratch, io.attn_o, cache, n_blocks_after, pos0, t)
}

/// `ds4_gpu_qwen4_attn_prep_tensor` (`ds4_metal.m` ~49141).
#[expect(clippy::too_many_arguments, reason = "mirrors C host function")]
fn attn_prep(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    io: &CoreIo<'_>,
    w: &ResAttn,
    cache: &LayerCache,
    pos3: View<'_>,
    rope: &RopeArgs,
    pos0: usize,
    t: usize,
) -> Result<()> {
    let args = AttnPrepArgs {
        n_tokens: u32::try_from(t).map_err(|_| Error::Format("attn_prep n_tokens".into()))?,
        n_head: u32::try_from(N_HEAD).map_err(|_| Error::Format("attn_prep n_head".into()))?,
        n_head_kv: u32::try_from(N_HEAD_KV)
            .map_err(|_| Error::Format("attn_prep n_head_kv".into()))?,
        head_dim: u32::try_from(HEAD_DIM)
            .map_err(|_| Error::Format("attn_prep head_dim".into()))?,
        n_rot: u32::try_from(N_ROT).map_err(|_| Error::Format("attn_prep n_rot".into()))?,
        n_idx_head: u32::try_from(IDX_HEADS)
            .map_err(|_| Error::Format("attn_prep n_idx_head".into()))?,
        idx_dim: u32::try_from(IDX_HEAD_DIM)
            .map_err(|_| Error::Format("attn_prep idx_dim".into()))?,
        pos0: u32::try_from(pos0).map_err(|_| Error::Format("attn_prep pos0".into()))?,
        cache_cap: u32::try_from(cache.ctx_cap())
            .map_err(|_| Error::Format("attn_prep cache_cap".into()))?,
        rope_base: rope.base,
        eps: RMS_EPS,
        pad0: 0,
        rope_mscale: rope.mscale,
        rope_freq: rope.freq,
    };
    batch.dispatch(
        "kernel_qwen4_attn_prep",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, io.qg)
            .buf(2, io.kp)
            .buf(3, io.vp)
            .buf(4, io.iq)
            .buf(5, io.ik)
            .buf(6, w.q_norm.buf.all())
            .buf(7, w.k_norm.buf.all())
            .buf(8, w.idx_q_norm.buf.all())
            .buf(9, scratch.q.all())
            .buf(10, scratch.gate.all())
            .buf(11, cache.k.all())
            .buf(12, cache.v.all())
            .buf(13, scratch.iqn.all())
            .buf(14, cache.ik.all())
            .buf(15, pos3),
        Grid::Groups([N_HEAD + N_HEAD_KV + IDX_HEADS + 1, t, 1], [32, 1, 1]),
    )
}

/// `ds4_gpu_qwen4_idx_block_key_tensor` (`ds4_metal.m` ~49189).
fn idx_block_key(
    batch: &mut Batch<'_>,
    w: &ResAttn,
    cache: &LayerCache,
    pos3: View<'_>,
    rope: &RopeArgs,
    block0: usize,
    n_blocks: usize,
) -> Result<()> {
    let args = IdxBlockKeyArgs {
        block0: u32::try_from(block0).map_err(|_| Error::Format("idx_block_key block0".into()))?,
        n_blocks: u32::try_from(n_blocks)
            .map_err(|_| Error::Format("idx_block_key n_blocks".into()))?,
        ratio: u32::try_from(RATIO).map_err(|_| Error::Format("idx_block_key ratio".into()))?,
        idx_dim: u32::try_from(IDX_HEAD_DIM)
            .map_err(|_| Error::Format("idx_block_key idx_dim".into()))?,
        n_rot: u32::try_from(N_ROT).map_err(|_| Error::Format("idx_block_key n_rot".into()))?,
        rope_base: rope.base,
        eps: RMS_EPS,
        pad0: 0,
        rope_mscale: rope.mscale,
        rope_freq: rope.freq,
    };
    batch.dispatch(
        "kernel_qwen4_idx_block_key",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, cache.ik.all())
            .buf(2, w.idx_k_norm.buf.all())
            .buf(3, pos3)
            .buf(4, cache.block_k.all()),
        Grid::Groups([n_blocks, 1, 1], [32, 1, 1]),
    )
}

/// `qwen4_graph_attention_core` (`ds4.c` ~59591) for any `t`.
fn attention_core(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    attn_o: View<'_>,
    cache: &LayerCache,
    n_blocks_after: usize,
    pos0: usize,
    t: usize,
) -> Result<()> {
    let scale = 1.0f32 / f32::from(u16::try_from(HEAD_DIM).expect("HEAD_DIM fits u16")).sqrt();
    let sparse_pos = (scratch.k_blocks + 1) * RATIO - 1;
    let last = pos0 + t - 1;
    let n_dense = if last < sparse_pos {
        t
    } else {
        sparse_pos.saturating_sub(pos0)
    };
    let use_splits = t <= 2;
    if n_dense > 0 {
        attn_decode(
            batch,
            attn_o,
            scratch.q.all(),
            scratch.gate.all(),
            cache,
            scratch.sel_tokens.all(),
            scratch.n_sel.all(),
            scratch.attn_part.all(),
            use_splits,
            n_dense,
            pos0,
            false,
            scratch.sel_stride,
            scale,
        )?;
    }
    if n_dense >= t {
        return Ok(());
    }
    let n_sparse = t - n_dense;
    let sp0 = pos0 + n_dense;
    let q_sp = scratch.q.f32s(n_dense * Q_DIM, n_sparse * Q_DIM);
    let gate_sp = scratch.gate.f32s(n_dense * Q_DIM, n_sparse * Q_DIM);
    let o_sp = attn_o.f32s(n_dense * Q_DIM, n_sparse * Q_DIM);
    let iqn_sp = scratch.iqn.f32s(n_dense * IQ_DIM, n_sparse * IQ_DIM);

    idx_score(batch, scratch, cache, iqn_sp, n_sparse, n_blocks_after, sp0)?;
    idx_select(batch, scratch, n_blocks_after, n_sparse)?;
    idx_expand(batch, scratch, n_sparse, sp0)?;
    attn_decode(
        batch,
        o_sp,
        q_sp,
        gate_sp,
        cache,
        scratch.sel_tokens.all(),
        scratch.n_sel.all(),
        scratch.attn_part.all(),
        use_splits,
        n_sparse,
        sp0,
        true,
        scratch.sel_stride,
        scale,
    )
}

/// `ds4_gpu_qwen4_idx_score_tensor` (`ds4_metal.m` ~49212): `idx_score_mm`
/// (or `_nax` on M5 with Metal 4 tensor API) at `n_tokens > 2`, `_vec` on M5
/// at `n_tokens <= 2`, scalar otherwise.
fn idx_score(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    cache: &LayerCache,
    iqn: View<'_>,
    n_tokens: usize,
    n_blocks: usize,
    pos0: usize,
) -> Result<()> {
    let args = IdxScoreArgs {
        n_tokens: u32::try_from(n_tokens)
            .map_err(|_| Error::Format("idx_score n_tokens".into()))?,
        n_blocks: u32::try_from(n_blocks)
            .map_err(|_| Error::Format("idx_score n_blocks".into()))?,
        n_idx_head: u32::try_from(IDX_HEADS)
            .map_err(|_| Error::Format("idx_score n_idx_head".into()))?,
        idx_dim: u32::try_from(IDX_HEAD_DIM)
            .map_err(|_| Error::Format("idx_score idx_dim".into()))?,
        pos0: u32::try_from(pos0).map_err(|_| Error::Format("idx_score pos0".into()))?,
        ratio: u32::try_from(RATIO).map_err(|_| Error::Format("idx_score ratio".into()))?,
        pad0: 0,
        pad1: 0,
    };
    let ctx = batch.context();
    if n_tokens > 2 {
        let kernel = if ctx.tensor_api() && ctx.is_m5() {
            "kernel_qwen4_idx_score_mm_nax"
        } else {
            "kernel_qwen4_idx_score_mm"
        };
        return batch.dispatch(
            kernel,
            0,
            &Args::new()
                .val(0, &args)
                .buf(1, iqn)
                .buf(2, cache.block_k.all())
                .buf(3, scratch.score.all()),
            Grid::Groups(
                [n_blocks.div_ceil(64), n_tokens.div_ceil(16), 1],
                [128, 1, 1],
            ),
        );
    }
    let grid = Grid::Groups([n_blocks.div_ceil(128), n_tokens, 1], [128, 1, 1]);
    if ctx.is_m5() {
        batch.dispatch(
            "kernel_qwen4_idx_score_vec",
            0,
            &Args::new()
                .val(0, &args)
                .buf(1, iqn)
                .buf(2, cache.block_k.all())
                .buf(3, scratch.score.all())
                .buf(4, scratch.tile_max.all()),
            grid,
        )
    } else {
        batch.dispatch(
            "kernel_qwen4_idx_score",
            0,
            &Args::new()
                .val(0, &args)
                .buf(1, iqn)
                .buf(2, cache.block_k.all())
                .buf(3, scratch.score.all()),
            grid,
        )
    }
}

/// `ds4_gpu_qwen4_idx_select_tensor` (`ds4_metal.m` ~49249): `_pre` only when
/// `n_tokens <= 2`, `n_blocks > 8 * top_k`, and M5 (where `idx_score_vec`
/// populates `tile_max`).
fn idx_select(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    n_blocks: usize,
    n_tokens: usize,
) -> Result<()> {
    let top_k = scratch.k_blocks;
    let args = IdxSelectArgs {
        n_tokens: u32::try_from(n_tokens)
            .map_err(|_| Error::Format("idx_select n_tokens".into()))?,
        n_blocks: u32::try_from(n_blocks)
            .map_err(|_| Error::Format("idx_select n_blocks".into()))?,
        top_k: u32::try_from(top_k).map_err(|_| Error::Format("idx_select top_k".into()))?,
        pad0: 0,
    };
    let grid = Grid::Groups([n_tokens, 1, 1], [1024, 1, 1]);
    let pre = n_tokens <= 2 && batch.context().is_m5() && n_blocks > 8 * top_k;
    if pre {
        batch.dispatch(
            "kernel_qwen4_idx_select_pre",
            0,
            &Args::new()
                .val(0, &args)
                .buf(1, scratch.score.all())
                .buf(2, scratch.tile_max.all())
                .buf(3, scratch.sel_blocks.all()),
            grid,
        )
    } else {
        batch.dispatch(
            "kernel_qwen4_idx_select",
            0,
            &Args::new()
                .val(0, &args)
                .buf(1, scratch.score.all())
                .buf(2, scratch.sel_blocks.all()),
            grid,
        )
    }
}

/// `ds4_gpu_qwen4_idx_expand_tensor` (`ds4_metal.m` ~49280).
fn idx_expand(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    n_tokens: usize,
    pos0: usize,
) -> Result<()> {
    let args = IdxExpandArgs {
        n_tokens: u32::try_from(n_tokens)
            .map_err(|_| Error::Format("idx_expand n_tokens".into()))?,
        n_sel_blocks: u32::try_from(scratch.k_blocks)
            .map_err(|_| Error::Format("idx_expand n_sel_blocks".into()))?,
        ratio: u32::try_from(RATIO).map_err(|_| Error::Format("idx_expand ratio".into()))?,
        pos0: u32::try_from(pos0).map_err(|_| Error::Format("idx_expand pos0".into()))?,
        sel_stride: u32::try_from(scratch.sel_stride)
            .map_err(|_| Error::Format("idx_expand sel_stride".into()))?,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    batch.dispatch(
        "kernel_qwen4_idx_expand",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, scratch.sel_blocks.all())
            .buf(2, scratch.sel_tokens.all())
            .buf(3, scratch.n_sel.all()),
        Grid::Groups([n_tokens, 1, 1], [256, 1, 1]),
    )
}

/// `ds4_gpu_qwen4_attn_decode_tensor` (`ds4_metal.m` ~49308) for any
/// `n_tokens`, `head_dim == 256`: `attn_mm` (or `attn_mm_nax` on M5 with
/// Metal 4 tensor API) when `n_splits == 1 && n_tokens > 8`, else
/// `attn_decode_npt8` (+ wide merge on M5 when `n_splits > 1`).
#[expect(clippy::too_many_arguments, reason = "mirrors C host function")]
fn attn_decode(
    batch: &mut Batch<'_>,
    out: View<'_>,
    q: View<'_>,
    gate: View<'_>,
    cache: &LayerCache,
    sel_tokens: View<'_>,
    n_sel: View<'_>,
    part: View<'_>,
    use_splits: bool,
    n_tokens: usize,
    pos0: usize,
    use_sel: bool,
    sel_stride: usize,
    scale: f32,
) -> Result<()> {
    let n_keys = if use_sel { sel_stride } else { pos0 + n_tokens };
    let n_splits = if use_splits {
        n_keys.div_ceil(SPLIT_KEYS).clamp(1, ATTN_MAX_SPLITS)
    } else {
        1
    };
    let keys_per_split = n_keys.div_ceil(n_splits);
    let args = AttnDecodeArgs {
        n_tokens: u32::try_from(n_tokens)
            .map_err(|_| Error::Format("attn_decode n_tokens".into()))?,
        n_head: u32::try_from(N_HEAD).map_err(|_| Error::Format("attn_decode n_head".into()))?,
        n_head_kv: u32::try_from(N_HEAD_KV)
            .map_err(|_| Error::Format("attn_decode n_head_kv".into()))?,
        head_dim: u32::try_from(HEAD_DIM)
            .map_err(|_| Error::Format("attn_decode head_dim".into()))?,
        pos0: u32::try_from(pos0).map_err(|_| Error::Format("attn_decode pos0".into()))?,
        use_sel: u32::from(use_sel),
        sel_stride: u32::try_from(sel_stride)
            .map_err(|_| Error::Format("attn_decode sel_stride".into()))?,
        scale,
        n_splits: u32::try_from(n_splits)
            .map_err(|_| Error::Format("attn_decode n_splits".into()))?,
        keys_per_split: u32::try_from(keys_per_split)
            .map_err(|_| Error::Format("attn_decode keys_per_split".into()))?,
        pad0: 0,
        pad1: 0,
    };
    let (sel_v, n_sel_v) = if use_sel { (sel_tokens, n_sel) } else { (q, q) };
    if n_splits == 1 && n_tokens > 8 {
        let ctx = batch.context();
        let kernel = if ctx.tensor_api() && ctx.is_m5() {
            "kernel_qwen4_attn_mm_nax"
        } else {
            "kernel_qwen4_attn_mm"
        };
        return batch.dispatch(
            kernel,
            0,
            &Args::new()
                .val(0, &args)
                .buf(1, q)
                .buf(2, gate)
                .buf(3, cache.k.all())
                .buf(4, cache.v.all())
                .buf(5, sel_v)
                .buf(6, n_sel_v)
                .buf(7, out),
            Grid::Groups([N_HEAD_KV, n_tokens, 1], [128, 1, 1]),
        );
    }
    let part_v = if n_splits > 1 { part } else { out };
    batch.dispatch(
        "kernel_qwen4_attn_decode_npt8",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, q)
            .buf(2, gate)
            .buf(3, cache.k.all())
            .buf(4, cache.v.all())
            .buf(5, sel_v)
            .buf(6, n_sel_v)
            .buf(7, out)
            .buf(8, part_v),
        Grid::Groups([n_splits, N_HEAD_KV, n_tokens], [32 * ATTN_NSG, 1, 1]),
    )?;
    if n_splits == 1 {
        return Ok(());
    }
    let merge_args = Args::new()
        .val(0, &args)
        .buf(1, part)
        .buf(2, gate)
        .buf(3, out);
    if batch.context().is_m5() {
        batch.dispatch(
            "kernel_qwen4_attn_merge_wide_npt8",
            0,
            &merge_args,
            Grid::Groups([N_HEAD, n_tokens, 1], [HEAD_DIM, 1, 1]),
        )
    } else {
        batch.dispatch(
            "kernel_qwen4_attn_merge_npt8",
            0,
            &merge_args,
            Grid::Groups([N_HEAD, n_tokens, 1], [32, 1, 1]),
        )
    }
}
