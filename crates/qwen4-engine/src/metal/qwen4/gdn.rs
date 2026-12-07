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

/// [`step`] with optional `snap_state` and `snap_hist` buffers that capture
/// the GDN recurrent state and conv history right after token 0 (`snap_tok = 0`)
/// for O(1) speculative rollback (`t <= 2`).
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
    if t > 2 {
        if snap_state.is_some() || snap_hist.is_some() {
            return Err(Error::Unsupported(format!(
                "qwen4::gdn::step_snap requires T <= 2 (got {t})"
            )));
        }
        return step_unfused(batch, scratch, w, state, hist, t);
    }
    let t32 = check_args(scratch, state, hist, t)?;
    if let Some(s) = snap_state
        && !s.holds_f32(LIN_V_HEADS * LIN_HEAD_DIM * LIN_HEAD_DIM)
    {
        return Err(Error::Format(
            "qwen4 gdn: undersized snap_state view".into(),
        ));
    }
    if let Some(h) = snap_hist
        && !h.holds_f32((LIN_CONV - 1) * LIN_CONV_DIM)
    {
        return Err(Error::Format("qwen4 gdn: undersized snap_hist view".into()));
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
        snap_tok: if snap_hist.is_some() { 0 } else { u32::MAX },
        snap2_tok: u32::MAX,
        pad1: 0,
        pad2: 0,
    };
    let snap_hist_view = snap_hist.unwrap_or(hist);
    let nth = if batch.context().is_m5() { 1024 } else { 256 };
    batch.dispatch(
        "kernel_qwen4_gdn_front",
        0,
        &Args::new()
            .val(0, &front_args)
            .buf(1, scratch.qkv.all())
            .buf(2, hist)
            .buf(3, w.conv.buf.all())
            .buf(4, scratch.mixed.all())
            .buf(5, w.alpha.buf.all())
            .buf(6, w.beta.buf.all())
            .buf(7, w.a.buf.all())
            .buf(8, w.dt_bias.buf.all())
            .buf(9, scratch.ga.all())
            .buf(10, scratch.gb.all())
            .buf(11, snap_hist_view)
            .buf(12, hist),
        Grid::Groups([LIN_K_HEADS, 1, 1], [nth, 1, 1]),
    )?;

    scan_out_proj(batch, scratch, w, state, snap_state, t, t32)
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

    scan_out_proj(batch, scratch, w, state, None, t, t32)
}

/// Shared tail of `qwen4_graph_linear`: `gdn_scan_r4` (`nsg = 1`), `gdn_out`,
/// and `ssm_out` gemv into `scratch.blk`.
fn scan_out_proj(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResGdn,
    state: View<'_>,
    snap_state: Option<View<'_>>,
    t: usize,
    t32: u32,
) -> Result<()> {
    let scan_args = GdnScanArgs {
        n_tokens: t32,
        n_k_head: u32::try_from(LIN_K_HEADS).map_err(|_| Error::Format("scan n_k_head".into()))?,
        n_v_head: u32::try_from(LIN_V_HEADS).map_err(|_| Error::Format("scan n_v_head".into()))?,
        head_dim: u32::try_from(LIN_HEAD_DIM).map_err(|_| Error::Format("scan head_dim".into()))?,
        snap_tok: if snap_state.is_some() { 0 } else { u32::MAX },
        snap2_tok: u32::MAX,
        pad1: 0,
        pad2: 0,
    };
    let snap_view = snap_state.unwrap_or(state);
    let scan_kargs = Args::new()
        .val(0, &scan_args)
        .buf(1, scratch.qkv.all())
        .buf(2, scratch.ga.all())
        .buf(3, scratch.gb.all())
        .buf(4, state)
        .buf(5, scratch.lin_o.all())
        .buf(6, snap_view)
        .buf(7, state);
    if t <= 2 || t > 8 {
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

    dense::gemv(batch, scratch.blk.all(), &w.out, scratch.lin_o.all(), t)
}
