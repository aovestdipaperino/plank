// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Metal Multi-Token Prediction (MTP) draft path for Qwen4 (`blk.40.*` /
//! `nextn.*`), porting `qwen4_graph_mtp_steps` (`ds4.c` ~60250) and
//! `ds4_gpu_qwen4_mtp_{stage,combine}_tensor` (`ds4_metal.m` ~50181, ~50200).

use super::args::{MtpCombineArgs, MtpStageArgs};
use super::attn::{self, RopeArgs};
use super::cache::LayerCache;
use super::weights::{Res, ResMtpLayer};
use super::{HC_DIM, N_EMBD, N_HC, N_VOCAB, RMS_EPS, Scratch, dense, hc, moe};
use crate::metal::{Args, Batch, Buffer, Context, Grid, View};
use crate::qwen4::mtp::{DEFAULT_MTP_DRAFT_ROWS, resolve_draft_rows};
use crate::{Error, Result};

/// Maximum MTP steps handled in a single batched `mtp_steps` call (matches
/// `ds4.c` `T <= 3`).
pub const MAX_MTP_TOKENS: usize = 3;

/// Per-graph MTP scratch buffers (~2.5 MiB total), allocated only when the
/// loaded model carries layer 40 (`w.mtp.is_some()`).
#[derive(Debug)]
pub struct MtpScratch {
    pub e: Buffer,
    pub cat: Buffer,
    pub proj: Buffer,
    pub r: Buffer,
    bytes: u64,
}

impl MtpScratch {
    /// Allocates the four MTP scratch buffers for up to `MAX_MTP_TOKENS` (3)
    /// causal steps.
    ///
    /// # Errors
    /// If Metal buffer allocation fails.
    pub fn new(ctx: &Context) -> Result<Self> {
        let e_bytes = MAX_MTP_TOKENS * N_EMBD * 4;
        let cat_bytes = MAX_MTP_TOKENS * (N_HC + 1) * 2 * N_EMBD * 4;
        let proj_bytes = MAX_MTP_TOKENS * (N_HC + 1) * N_EMBD * 4;
        let r_bytes = MAX_MTP_TOKENS * HC_DIM * 4;
        let e = ctx.buffer_lazy(e_bytes)?;
        let cat = ctx.buffer_lazy(cat_bytes)?;
        let proj = ctx.buffer_lazy(proj_bytes)?;
        let r = ctx.buffer_lazy(r_bytes)?;
        let bytes = (e_bytes + cat_bytes + proj_bytes + r_bytes) as u64;
        Ok(Self {
            e,
            cat,
            proj,
            r,
            bytes,
        })
    }

    /// Total bytes held across the four MTP scratch buffers.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// What a [`super::graph::Graph::mtp_steps`] call computes and reads back.
#[derive(Debug)]
pub enum MtpOut<'a> {
    /// Update layer 40's KV cache without running the output head.
    None,
    /// Run the pruned draft head (`Graph::mtp_draft_rows()`, default 65,536)
    /// and GPU argmax on the last row, reading back only the 4-byte token id.
    Argmax(&'a mut u32),
    /// Run the draft head with an explicit leading row count (`0` or
    /// `>= N_VOCAB` -> full `N_VOCAB`) and GPU argmax on the last row.
    ArgmaxRows(&'a mut u32, usize),
    /// Run the full `N_VOCAB` head on the last row and copy all `N_VOCAB`
    /// logits to the host (also returns argmax in the second field if needed).
    Last(&'a mut [f32]),
}

/// Active leading row count for argmax-only MTP drafting, honoring
/// `PLANK_QWEN4_MTP_DRAFT_ROWS` (default `65_536`; `0` or `>= N_VOCAB` means
/// full `N_VOCAB`).
#[must_use]
pub fn draft_rows_from_env() -> usize {
    let raw = std::env::var("PLANK_QWEN4_MTP_DRAFT_ROWS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_MTP_DRAFT_ROWS);
    resolve_draft_rows(raw, N_VOCAB)
}

/// Active speculative lookahead `K` (`1` or `2`), honoring `PLANK_QWEN4_MTP_K`.
#[must_use]
pub fn draft_k_from_env() -> usize {
    std::env::var("PLANK_QWEN4_MTP_K")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map_or(1, |k| k.clamp(1, 2))
}

/// `ds4_gpu_qwen4_mtp_stage_tensor` (`ds4_metal.m` ~50181): stages one token's
/// `[1 + n_hc][2 * n_embd]` concat matrix for `eh_proj` from next-token
/// embedding `e_row` (`[n_embd]`) and pre-mixer residual `r_row` (`[n_hc * n_embd]`).
///
/// # Errors
/// Invalid dimensions, undersized views, or a Metal dispatch failure.
#[expect(
    clippy::too_many_arguments,
    reason = "ports ds4_gpu_qwen4_mtp_stage_tensor directly"
)]
pub fn stage(
    b: &mut Batch<'_>,
    cat_row: View<'_>,
    e_row: View<'_>,
    r_row: View<'_>,
    enorm: View<'_>,
    hnorm: View<'_>,
    n_embd: usize,
    n_hc: usize,
    eps: f32,
) -> Result<()> {
    let hc_dim = n_hc * n_embd;
    if n_embd == 0
        || n_hc == 0
        || !e_row.holds_f32(n_embd)
        || !r_row.holds_f32(hc_dim)
        || !enorm.holds_f32(n_embd)
        || !hnorm.holds_f32(hc_dim)
        || !cat_row.holds_f32((n_hc + 1) * 2 * n_embd)
    {
        return Err(Error::Format("qwen4 mtp::stage: bad arguments".into()));
    }
    let args = MtpStageArgs {
        n_embd: u32::try_from(n_embd).map_err(|_| Error::Format("mtp stage n_embd".into()))?,
        n_hc: u32::try_from(n_hc).map_err(|_| Error::Format("mtp stage n_hc".into()))?,
        pad0: 0,
        eps,
    };
    b.dispatch(
        "kernel_qwen4_mtp_stage",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, e_row)
            .buf(2, r_row)
            .buf(3, enorm)
            .buf(4, hnorm)
            .buf(5, cat_row),
        Grid::Groups([n_hc + 1, 1, 1], [256, 1, 1]),
    )
}

/// `ds4_gpu_qwen4_mtp_combine_tensor` (`ds4_metal.m` ~50200): sums the shared
/// embedding projection `proj[0]` into each stream projection `proj[1 + s]` to
/// form `r_out[s]` (`[n_hc * n_embd]`).
///
/// # Errors
/// Invalid dimensions, undersized views, or a Metal dispatch failure.
pub fn combine(
    b: &mut Batch<'_>,
    r_out_row: View<'_>,
    proj_row: View<'_>,
    n_embd: usize,
    n_hc: usize,
) -> Result<()> {
    let hc_dim = n_hc * n_embd;
    if n_embd == 0
        || n_hc == 0
        || !proj_row.holds_f32((n_hc + 1) * n_embd)
        || !r_out_row.holds_f32(hc_dim)
    {
        return Err(Error::Format("qwen4 mtp::combine: bad arguments".into()));
    }
    let args = MtpCombineArgs {
        n_embd: u32::try_from(n_embd).map_err(|_| Error::Format("mtp combine n_embd".into()))?,
        n_hc: u32::try_from(n_hc).map_err(|_| Error::Format("mtp combine n_hc".into()))?,
    };
    b.dispatch(
        "kernel_qwen4_mtp_combine",
        0,
        &Args::new().val(0, &args).buf(1, proj_row).buf(2, r_out_row),
        Grid::Groups([hc_dim.div_ceil(256), 1, 1], [256, 1, 1]),
    )
}

/// Encodes `n_tok` (`1..=3`) causal MTP steps at `idx` into `batch`, reading
/// pre-mixer trunk streams from `trunk_r` starting at row `row`.
///
/// If `head_rows > 0`, runs `hc_head` + `dense::gemv_rows(output, head_rows)`
/// on the last row; if `do_argmax` is also true, runs `moe::argmax` over
/// `head_rows`.
///
/// # Errors
/// On invalid parameters or a Metal dispatch failure.
#[expect(
    clippy::too_many_arguments,
    reason = "ports qwen4_graph_mtp_steps over explicit GPU buffer borrows"
)]
pub fn encode_steps<'a>(
    batch: &mut Batch<'a>,
    scratch: &'a Scratch,
    ms: &'a MtpScratch,
    mtp_w: &'a ResMtpLayer,
    output_w: &'a Res,
    mtp_cache: &'a LayerCache,
    pos3: View<'a>,
    rope: &RopeArgs,
    trunk_r: &'a Buffer,
    row: usize,
    n_tok: usize,
    idx: usize,
    head_rows: usize,
    do_argmax: bool,
) -> Result<()> {
    let cat_stride = (N_HC + 1) * 2 * N_EMBD;
    let proj_stride = (N_HC + 1) * N_EMBD;
    for t in 0..n_tok {
        let e_row = ms.e.f32s(t * N_EMBD, N_EMBD);
        let r_row = trunk_r.f32s((row + t) * HC_DIM, HC_DIM);
        let cat_row = ms.cat.f32s(t * cat_stride, cat_stride);
        stage(
            batch,
            cat_row,
            e_row,
            r_row,
            mtp_w.enorm.buf.all(),
            mtp_w.hnorm.buf.all(),
            N_EMBD,
            N_HC,
            RMS_EPS,
        )?;
    }

    dense::gemv(
        batch,
        ms.proj.all(),
        &mtp_w.eh_proj,
        ms.cat.all(),
        n_tok * (N_HC + 1),
    )?;

    for t in 0..n_tok {
        let proj_row = ms.proj.f32s(t * proj_stride, proj_stride);
        let r_out = ms.r.f32s(t * HC_DIM, HC_DIM);
        combine(batch, r_out, proj_row, N_EMBD, N_HC)?;
    }

    hc::mix(batch, scratch, &mtp_w.hc_attn, ms.r.all(), n_tok)?;
    attn::step(
        batch,
        scratch,
        &mtp_w.attn,
        mtp_cache,
        pos3,
        rope,
        idx,
        n_tok,
    )?;
    hc::combine(
        batch,
        ms.r.all(),
        scratch.blk.all(),
        scratch.inj.all(),
        n_tok,
    )?;
    hc::mix(batch, scratch, &mtp_w.hc_ffn, ms.r.all(), n_tok)?;
    // Layer 40 is never steered.
    moe::step_with_r(
        batch,
        scratch,
        &mtp_w.ffn,
        ms.r.all(),
        scratch.inj.all(),
        n_tok,
    )?;

    if head_rows > 0 {
        let last_r = ms.r.f32s((n_tok - 1) * HC_DIM, HC_DIM);
        hc::mix(batch, scratch, &mtp_w.hc_head, last_r, 1)?;
        dense::gemv_rows(
            batch,
            scratch.logits.all(),
            output_w,
            scratch.mixed.all(),
            1,
            head_rows,
        )?;
        if do_argmax {
            moe::argmax(batch, scratch, scratch.logits.all(), head_rows)?;
        }
    }
    Ok(())
}
