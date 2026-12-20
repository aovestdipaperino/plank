// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Qwen4 Gated `DeltaNet` (linear attention) on Metal:
//! - [`step`]: ports `qwen4_graph_linear` (`ds4.c` ~59539) for any `t` up to
//!   `cap_tokens`: fused front (`ds4_gpu_qwen4_gdn_front_tensor` ~50214) at
//!   `t <= 2` and unfused front (`alpha`/`beta` gemvs, `conv_stream` ~48718,
//!   `gdn_prep` ~48762) at `t > 2`; `gdn_scan_r4` (`ds4_metal.m` ~48782,
//!   `nsg = 1`) at `t <= 2` or `t > 8` and `gdn_scan` at `t in 3..=8`;
//!   `gdn_out` (~49006) and `ssm_out` gemv into `scratch.blk`.
//! - [`step_unfused`]: forces the unfused front for any `t` (parity cross-check).

use super::args::{ConvStreamArgs, GdnFrontArgs, GdnOutArgs, GdnPrepArgs, GdnScanArgs};
use super::graph::decode_fusions_enabled;
use super::weights::ResGdn;
use super::{
    LIN_CONV, LIN_CONV_DIM, LIN_HEAD_DIM, LIN_K_HEADS, LIN_V_HEADS, N_EMBD, RMS_EPS, Scratch, dense,
};
use crate::metal::{Args, Batch, Grid, View};
use crate::qwen4::model::WType;
use crate::{Error, Result};

/// Transposes each head's `[D][D]` matrix in a `[Hv][D][D]` GDN state slice,
/// converting between the CPU layout `[Hv][Dk][Dv]` and the GPU layout
/// `[Hv][Dv][Dk]`.
#[must_use]
pub fn transpose_state(src: &[f32], n_v: usize, dim: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; src.len()];
    let stride = dim * dim;
    for h in 0..n_v {
        let s = &src[h * stride..(h + 1) * stride];
        let d = &mut dst[h * stride..(h + 1) * stride];
        for i in 0..dim {
            for j in 0..dim {
                d[j * dim + i] = s[i * dim + j];
            }
        }
    }
    dst
}

fn check_args(scratch: &Scratch, state: View<'_>, hist: View<'_>, t: usize) -> Result<u32> {
    if t == 0 || t > scratch.cap_tokens {
        return Err(Error::Unsupported(format!(
            "qwen4::gdn requires T in 1..={} (got {t})",
            scratch.cap_tokens
        )));
    }
    if !state.holds_f32(LIN_V_HEADS * LIN_HEAD_DIM * LIN_HEAD_DIM) {
        return Err(Error::Format("qwen4 gdn: undersized state view".into()));
    }
    if !hist.holds_f32((LIN_CONV - 1) * LIN_CONV_DIM) {
        return Err(Error::Format("qwen4 gdn: undersized hist view".into()));
    }
    u32::try_from(t).map_err(|_| Error::Format("gdn n_tokens".into()))
}

/// `qwen4_graph_linear` (`ds4.c` ~59539) for any `t` in `1..=scratch.cap_tokens`:
/// fused front at `t <= 2`, unfused front (`alpha`/`beta` gemvs,
/// `conv_stream`, `gdn_prep`) at `t > 2`; `gdn_scan_r4` at `t <= 2` or `t > 8`
/// and `gdn_scan` at `t in 3..=8`; `gdn_out` and `ssm_out` gemv into
/// `scratch.blk`.
///
/// # Errors
/// `t == 0`, `t > scratch.cap_tokens`, mismatched `alpha`/`beta` types at
/// `t <= 2`, undersized views, or a Metal failure.
pub fn step(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResGdn,
    state: View<'_>,
    hist: View<'_>,
    t: usize,
) -> Result<()> {
    step_snap(batch, scratch, w, state, hist, None, None, t)
}

/// [`step`] with optional `snap_state`/`snap_hist` (`tok == 0`) and
/// `snap2_state`/`snap2_hist` (`tok == 1`) buffers for O(1) speculative
/// rollback on 2-row (`K = 1`) or 3-row (`K = 2`) verify (`t <= 3`).
#[expect(
    clippy::too_many_arguments,
    reason = "matches qwen4_graph_linear with optional snap buffers"
)]
pub(crate) fn step_snap(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResGdn,
    state: View<'_>,
    hist: View<'_>,
    snap_state: Option<View<'_>>,
    snap_hist: Option<View<'_>>,
    t: usize,
) -> Result<()> {
    step_snap2(
        batch,
        scratch,
        w,
        state,
        hist,
        [snap_state, None],
        [snap_hist, None],
        t,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "matches qwen4_graph_linear with two optional snap slots"
)]
pub(crate) fn step_snap2(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResGdn,
    state: View<'_>,
    hist: View<'_>,
    state_snaps: [Option<View<'_>>; 2],
    hist_snaps: [Option<View<'_>>; 2],
    t: usize,
) -> Result<()> {
    let any_snap =
        state_snaps.iter().any(Option::is_some) || hist_snaps.iter().any(Option::is_some);
    if t > 3 || (t > 2 && !any_snap) {
        if any_snap {
            return Err(Error::Unsupported(format!(
                "qwen4::gdn::step_snap requires T <= 3 (got {t})"
            )));
        }
        return step_unfused(batch, scratch, w, state, hist, t);
    }
    let t32 = check_args(scratch, state, hist, t)?;
    for s in state_snaps.into_iter().flatten() {
        if !s.holds_f32(LIN_V_HEADS * LIN_HEAD_DIM * LIN_HEAD_DIM) {
            return Err(Error::Format(
                "qwen4 gdn: undersized snap_state view".into(),
            ));
        }
    }
    for h in hist_snaps.into_iter().flatten() {
        if !h.holds_f32((LIN_CONV - 1) * LIN_CONV_DIM) {
            return Err(Error::Format("qwen4 gdn: undersized snap_hist view".into()));
        }
    }
    if w.alpha.ty != w.beta.ty {
        return Err(Error::Format(
            "qwen4 gdn_front requires matching alpha/beta types".into(),
        ));
    }
    if t == 1 && decode_fusions_enabled() && w.qkv.ty == WType::Q8_0 && w.gate.ty == WType::Q8_0 {
        dense::q8_pair(
            batch,
            scratch.qkv.all(),
            scratch.z.all(),
            &w.qkv,
            &w.gate,
            scratch.mixed.all(),
        )?;
    } else {
        batch.overlap(|b| {
            dense::gemv(b, scratch.qkv.all(), &w.qkv, scratch.mixed.all(), t)?;
            dense::gemv(b, scratch.z.all(), &w.gate, scratch.mixed.all(), t)
        })?;
    }

    dispatch_front(
        batch,
        w,
        scratch.qkv.all(),
        hist,
        scratch.mixed.all(),
        scratch.ga.all(),
        scratch.gb.all(),
        hist_snaps,
        t32,
    )?;

    scan_out_proj(batch, scratch, w, state, state_snaps, t, t32)
}

/// Unfused GDN path (`DS4_QWEN4_NO_FUSE`, `ds4.c` ~59562): `alpha`/`beta`
/// gemvs, `kernel_qwen4_conv_stream` (~48718), `kernel_qwen4_gdn_prep`
/// (~48762), then scan, out, and `ssm_out` gemv.
///
/// # Errors
/// `t` outside `1..=2` or above `scratch.cap_tokens`, undersized views, or a
/// Metal failure.
pub fn step_unfused(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResGdn,
    state: View<'_>,
    hist: View<'_>,
    t: usize,
) -> Result<()> {
    let t32 = check_args(scratch, state, hist, t)?;
    dense::gemv(batch, scratch.qkv.all(), &w.qkv, scratch.mixed.all(), t)?;
    dense::gemv(batch, scratch.z.all(), &w.gate, scratch.mixed.all(), t)?;
    dense::gemv(batch, scratch.ga.all(), &w.alpha, scratch.mixed.all(), t)?;
    dense::gemv(batch, scratch.gb.all(), &w.beta, scratch.mixed.all(), t)?;

    let conv_args = ConvStreamArgs {
        n_tokens: t32,
        n_channels: u32::try_from(LIN_CONV_DIM)
            .map_err(|_| Error::Format("conv n_channels".into()))?,
        conv_kernel: u32::try_from(LIN_CONV).map_err(|_| Error::Format("conv kernel".into()))?,
        apply_silu: 1,
    };
    batch.dispatch(
        "kernel_qwen4_conv_stream",
        0,
        &Args::new()
            .val(0, &conv_args)
            .buf(1, scratch.qkv.all())
            .buf(2, hist)
            .buf(3, w.conv.buf.all()),
        Grid::Groups([LIN_CONV_DIM.div_ceil(256), 1, 1], [256, 1, 1]),
    )?;

    let prep_args = GdnPrepArgs {
        n_tokens: t32,
        n_k_head: u32::try_from(LIN_K_HEADS).map_err(|_| Error::Format("prep n_k_head".into()))?,
        n_v_head: u32::try_from(LIN_V_HEADS).map_err(|_| Error::Format("prep n_v_head".into()))?,
        head_dim: u32::try_from(LIN_HEAD_DIM).map_err(|_| Error::Format("prep head_dim".into()))?,
    };
    batch.dispatch(
        "kernel_qwen4_gdn_prep",
        0,
        &Args::new()
            .val(0, &prep_args)
            .buf(1, scratch.qkv.all())
            .buf(2, scratch.ga.all())
            .buf(3, scratch.gb.all())
            .buf(4, w.a.buf.all())
            .buf(5, w.dt_bias.buf.all()),
        Grid::Groups([LIN_K_HEADS, t, 1], [32, 1, 1]),
    )?;

    scan_out_proj(batch, scratch, w, state, [None, None], t, t32)
}

/// Shared tail of `qwen4_graph_linear`: `gdn_scan_r4` (`nsg = 1`), `gdn_out`,
/// and `ssm_out` gemv into `scratch.blk`.
fn scan_out_proj(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResGdn,
    state: View<'_>,
    state_snaps: [Option<View<'_>>; 2],
    t: usize,
    t32: u32,
) -> Result<()> {
    dispatch_scan(
        batch,
        scratch.qkv.all(),
        scratch.ga.all(),
        scratch.gb.all(),
        state,
        scratch.lin_o.all(),
        state_snaps,
        t,
        t32,
    )?;

    dispatch_out(batch, scratch, w, t, t32)?;

    dense::gemv(batch, scratch.blk.all(), &w.out, scratch.lin_o.all(), t)
}

/// `kernel_qwen4_gdn_front` over `t32` rows of explicit views: the conv over
/// `qkv` with `hist` (in place), q/k normalisation, and the `alpha`/`beta`
/// projections of `mixed` into `ga`/`gb`.
#[expect(
    clippy::too_many_arguments,
    reason = "matches kernel_qwen4_gdn_front buffer bindings"
)]
fn dispatch_front(
    batch: &mut Batch<'_>,
    w: &ResGdn,
    qkv: View<'_>,
    hist: View<'_>,
    mixed: View<'_>,
    ga: View<'_>,
    gb: View<'_>,
    hist_snaps: [Option<View<'_>>; 2],
    t32: u32,
) -> Result<()> {
    let row_bytes = u32::try_from(w.alpha.ty.row_bytes(N_EMBD))
        .map_err(|_| Error::Format("gdn_front row_bytes".into()))?;
    let front_args = GdnFrontArgs {
        n_tokens: t32,
        n_k_head: u32::try_from(LIN_K_HEADS).map_err(|_| Error::Format("gdn n_k_head".into()))?,
        n_v_head: u32::try_from(LIN_V_HEADS).map_err(|_| Error::Format("gdn n_v_head".into()))?,
        head_dim: u32::try_from(LIN_HEAD_DIM).map_err(|_| Error::Format("gdn head_dim".into()))?,
        conv_kernel: u32::try_from(LIN_CONV)
            .map_err(|_| Error::Format("gdn conv_kernel".into()))?,
        weight_type: w.alpha.ty.ggml_type(),
        in_dim: u32::try_from(N_EMBD).map_err(|_| Error::Format("gdn in_dim".into()))?,
        row_bytes,
        snap_tok: if hist_snaps[0].is_some() { 0 } else { u32::MAX },
        snap2_tok: if hist_snaps[1].is_some() { 1 } else { u32::MAX },
        pad1: 0,
        pad2: 0,
    };
    let first_hist = hist_snaps[0].unwrap_or(hist);
    let second_hist = hist_snaps[1].unwrap_or(hist);
    let nth = if batch.context().is_m5() { 1024 } else { 256 };
    batch.dispatch(
        "kernel_qwen4_gdn_front",
        0,
        &Args::new()
            .val(0, &front_args)
            .buf(1, qkv)
            .buf(2, hist)
            .buf(3, w.conv.buf.all())
            .buf(4, mixed)
            .buf(5, w.alpha.buf.all())
            .buf(6, w.beta.buf.all())
            .buf(7, w.a.buf.all())
            .buf(8, w.dt_bias.buf.all())
            .buf(9, ga)
            .buf(10, gb)
            .buf(11, first_hist)
            .buf(12, second_hist),
        Grid::Groups([LIN_K_HEADS, 1, 1], [nth, 1, 1]),
    )
}

/// `kernel_qwen4_gdn_scan_r4` (or `_scan` at `t in 3..=8`) over explicit
/// views: advances `state` and writes the per-head outputs into `lin_o`.
#[expect(
    clippy::too_many_arguments,
    reason = "matches kernel_qwen4_gdn_scan buffer bindings"
)]
fn dispatch_scan(
    batch: &mut Batch<'_>,
    qkv: View<'_>,
    ga: View<'_>,
    gb: View<'_>,
    state: View<'_>,
    lin_o: View<'_>,
    state_snaps: [Option<View<'_>>; 2],
    t: usize,
    t32: u32,
) -> Result<()> {
    let scan_args = GdnScanArgs {
        n_tokens: t32,
        n_k_head: u32::try_from(LIN_K_HEADS).map_err(|_| Error::Format("scan n_k_head".into()))?,
        n_v_head: u32::try_from(LIN_V_HEADS).map_err(|_| Error::Format("scan n_v_head".into()))?,
        head_dim: u32::try_from(LIN_HEAD_DIM).map_err(|_| Error::Format("scan head_dim".into()))?,
        snap_tok: if state_snaps[0].is_some() {
            0
        } else {
            u32::MAX
        },
        snap2_tok: if state_snaps[1].is_some() {
            1
        } else {
            u32::MAX
        },
        pad1: 0,
        pad2: 0,
    };
    let first_state = state_snaps[0].unwrap_or(state);
    let second_state = state_snaps[1].unwrap_or(state);
    let scan_kargs = Args::new()
        .val(0, &scan_args)
        .buf(1, qkv)
        .buf(2, ga)
        .buf(3, gb)
        .buf(4, state)
        .buf(5, lin_o)
        .buf(6, first_state)
        .buf(7, second_state);
    if t <= 3 || t > 8 {
        batch.dispatch(
            "kernel_qwen4_gdn_scan_r4",
            0,
            &scan_kargs,
            Grid::Groups([LIN_HEAD_DIM.div_ceil(4), LIN_V_HEADS, 1], [32, 1, 1]),
        )?;
    } else {
        batch.dispatch(
            "kernel_qwen4_gdn_scan",
            0,
            &scan_kargs,
            Grid::Groups([LIN_HEAD_DIM, LIN_V_HEADS, 1], [32, 1, 1]),
        )?;
    }
    Ok(())
}

/// The row-independent input projections of a GDN layer for a batched
/// fan-out step: `qkv` and `gate` (z) gemvs over `t` rows of `s.mixed`.
///
/// # Errors
/// A Metal failure.
pub(crate) fn project(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResGdn,
    t: usize,
) -> Result<()> {
    batch.overlap(|b| {
        dense::gemv(b, scratch.qkv.all(), &w.qkv, scratch.mixed.all(), t)?;
        dense::gemv(b, scratch.z.all(), &w.gate, scratch.mixed.all(), t)
    })
}

/// The stateful middle of a GDN layer for one row of a batched fan-out
/// step, bound to that row's views: the front (conv with `hist`, `alpha` and
/// `beta` from `mixed`) and the scan advancing `state` into `lin_o`.
///
/// # Errors
/// Mismatched `alpha`/`beta` types, undersized views, or a Metal failure.
#[expect(clippy::too_many_arguments, reason = "one view per bound row")]
pub(crate) fn front_scan_row(
    batch: &mut Batch<'_>,
    w: &ResGdn,
    qkv: View<'_>,
    mixed: View<'_>,
    ga: View<'_>,
    gb: View<'_>,
    lin_o: View<'_>,
    state: View<'_>,
    hist: View<'_>,
) -> Result<()> {
    if w.alpha.ty != w.beta.ty {
        return Err(Error::Format(
            "qwen4 gdn_front requires matching alpha/beta types".into(),
        ));
    }
    if !state.holds_f32(LIN_V_HEADS * LIN_HEAD_DIM * LIN_HEAD_DIM)
        || !hist.holds_f32((LIN_CONV - 1) * LIN_CONV_DIM)
        || !qkv.holds_f32(LIN_CONV_DIM)
        || !mixed.holds_f32(N_EMBD)
        || !ga.holds_f32(LIN_V_HEADS)
        || !gb.holds_f32(LIN_V_HEADS)
        || !lin_o.holds_f32(LIN_V_HEADS * LIN_HEAD_DIM)
    {
        return Err(Error::Format(
            "qwen4 gdn::front_scan_row: undersized view".into(),
        ));
    }
    dispatch_front(batch, w, qkv, hist, mixed, ga, gb, [None, None], 1)?;
    dispatch_scan(batch, qkv, ga, gb, state, lin_o, [None, None], 1, 1)
}

/// The row-independent tail of a GDN layer for a batched fan-out step:
/// `kernel_qwen4_gdn_out` (norm and gate by z, in place on `s.lin_o`) and the
/// `ssm_out` gemv into `s.blk`, over `t` rows.
///
/// # Errors
/// A Metal failure.
pub(crate) fn out_rows(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResGdn,
    t: usize,
) -> Result<()> {
    let t32 = u32::try_from(t).map_err(|_| Error::Format("gdn_out n_tokens".into()))?;
    dispatch_out(batch, scratch, w, t, t32)?;
    dense::gemv(batch, scratch.blk.all(), &w.out, scratch.lin_o.all(), t)
}

/// `kernel_qwen4_gdn_out` over `t` rows of `s.lin_o` (in place) with `s.z`.
fn dispatch_out(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResGdn,
    t: usize,
    t32: u32,
) -> Result<()> {
    let out_args = GdnOutArgs {
        n_tokens: t32,
        n_head: u32::try_from(LIN_V_HEADS).map_err(|_| Error::Format("gdn_out n_head".into()))?,
        head_dim: u32::try_from(LIN_HEAD_DIM)
            .map_err(|_| Error::Format("gdn_out head_dim".into()))?,
        eps: RMS_EPS,
    };
    batch.dispatch(
        "kernel_qwen4_gdn_out",
        0,
        &Args::new()
            .val(0, &out_args)
            .buf(1, scratch.lin_o.all())
            .buf(2, scratch.z.all())
            .buf(3, w.norm.buf.all()),
        Grid::Groups([LIN_V_HEADS, t, 1], [32, 1, 1]),
    )?;
    Ok(())
}
