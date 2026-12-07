// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Qwen4 per-layer embedding (PLE) block on Metal: ports `ds4.c` ~59972-59983
//! (`ple_key` and `ple_val` gemvs over the staged n-gram rows `s.ple_emb`,
//! `ds4_gpu_qwen4_ple_gate_tensor` ~49024, and
//! `ds4_gpu_qwen4_ple_conv_tensor` ~49048).

use super::args::{PleConvArgs, PleGateArgs};
use super::weights::ResPle;
use super::{HC_DIM, N_EMBD, N_HC, PLE_CONV, PLE_NGRAM, RMS_EPS, Scratch, dense};
use crate::metal::{Args, Batch, Grid, View};
use crate::qwen4::model::WType;
use crate::{Error, Result};

/// Runs the PLE block over `t` staged tokens in `s.ple_emb`, updating `s.r`
/// and advancing `ple_hist` (`(PLE_CONV - 1) * PLE_NGRAM` rows of `HC_DIM`).
///
/// # Errors
/// `t == 0` or `t > s.cap_tokens`, unsupported conv tap type, undersized
/// `ple_hist`, or a Metal failure.
pub fn apply(
    b: &mut Batch<'_>,
    s: &Scratch,
    w: &ResPle,
    ple_hist: View<'_>,
    t: usize,
) -> Result<()> {
    apply_r(b, s, w, s.r.all(), ple_hist, t)
}

/// [`apply`] targeting an explicit residual stream buffer `residual` (used when
/// `hc_combine_norm` ping-pongs `s.r` and `s.hc_u`).
pub(crate) fn apply_r(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    weights: &ResPle,
    residual: View<'_>,
    ple_hist: View<'_>,
    t: usize,
) -> Result<()> {
    apply_r_snap(batch, scratch, weights, residual, ple_hist, None, t)
}

/// [`apply_r`] with an optional `snap_ple_hist` buffer that captures the PLE
/// conv history right after token 0 (`snap_tok = 0`) for O(1) speculative
/// rollback.
pub(crate) fn apply_r_snap(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    weights: &ResPle,
    residual: View<'_>,
    ple_hist: View<'_>,
    snap_ple_hist: Option<View<'_>>,
    t: usize,
) -> Result<()> {
    if t == 0 || t > scratch.cap_tokens {
        return Err(Error::Unsupported(format!(
            "qwen4::ple::apply requires T in 1..={} (got {t})",
            scratch.cap_tokens
        )));
    }
    let hist_rows = (PLE_CONV - 1) * PLE_NGRAM;
    if !ple_hist.holds_f32(hist_rows * HC_DIM) {
        return Err(Error::Format(
            "qwen4 ple::apply: undersized ple_hist".into(),
        ));
    }
    if let Some(snap) = snap_ple_hist
        && !snap.holds_f32(hist_rows * HC_DIM)
    {
        return Err(Error::Format(
            "qwen4 ple::apply: undersized snap_ple_hist".into(),
        ));
    }
    let weight_f16 = match weights.conv.ty {
        WType::F16 => 1u32,
        WType::F32 => 0u32,
        other => {
            return Err(Error::Unsupported(format!(
                "qwen4 ple_conv unsupported tap type {other:?}"
            )));
        }
    };

    if t <= 2 {
        batch.overlap(|b| {
            dense::gemv(
                b,
                scratch.ple_key.all(),
                &weights.key,
                scratch.ple_emb.all(),
                t,
            )?;
            dense::gemv(
                b,
                scratch.ple_val.all(),
                &weights.value,
                scratch.ple_emb.all(),
                t,
            )
        })?;
    } else {
        dense::gemv(
            batch,
            scratch.ple_key.all(),
            &weights.key,
            scratch.ple_emb.all(),
            t,
        )?;
        dense::gemv(
            batch,
            scratch.ple_val.all(),
            &weights.value,
            scratch.ple_emb.all(),
            t,
        )?;
    }

    let t32 = u32::try_from(t).map_err(|_| Error::Format("ple n_tokens".into()))?;
    let gate_args = PleGateArgs {
        n_tokens: t32,
        n_embd: u32::try_from(N_EMBD).map_err(|_| Error::Format("ple n_embd".into()))?,
        n_hc: u32::try_from(N_HC).map_err(|_| Error::Format("ple n_hc".into()))?,
        eps: RMS_EPS,
    };
    batch.dispatch(
        "kernel_qwen4_ple_gate",
        0,
        &Args::new()
            .val(0, &gate_args)
            .buf(1, residual)
            .buf(2, scratch.ple_key.all())
            .buf(3, scratch.ple_val.all())
            .buf(4, weights.norm_key.buf.all())
            .buf(5, weights.norm_query.buf.all())
            .buf(6, weights.norm_conv.buf.all())
            .buf(7, scratch.ple_gated.all())
            .buf(8, scratch.ple_normed.all()),
        Grid::Groups([t, 1, 1], [256, 1, 1]),
    )?;

    ple_conv(
        batch,
        scratch,
        weights,
        residual,
        ple_hist,
        snap_ple_hist,
        t32,
        weight_f16,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "matches kernel_qwen4_ple_conv buffer bindings"
)]
fn ple_conv(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    weights: &ResPle,
    residual: View<'_>,
    ple_hist: View<'_>,
    snap_ple_hist: Option<View<'_>>,
    t32: u32,
    weight_f16: u32,
) -> Result<()> {
    let conv_args = PleConvArgs {
        n_tokens: t32,
        n_channels: u32::try_from(HC_DIM).map_err(|_| Error::Format("ple n_channels".into()))?,
        conv_kernel: u32::try_from(PLE_CONV)
            .map_err(|_| Error::Format("ple conv_kernel".into()))?,
        dilation: u32::try_from(PLE_NGRAM).map_err(|_| Error::Format("ple dilation".into()))?,
        weight_f16,
        snap_tok: if snap_ple_hist.is_some() { 0 } else { u32::MAX },
        snap2_tok: u32::MAX,
        pad2: 0,
    };
    let snap_view = snap_ple_hist.unwrap_or(ple_hist);
    batch.dispatch(
        "kernel_qwen4_ple_conv",
        0,
        &Args::new()
            .val(0, &conv_args)
            .buf(1, residual)
            .buf(2, scratch.ple_gated.all())
            .buf(3, scratch.ple_normed.all())
            .buf(4, ple_hist)
            .buf(5, weights.conv.buf.all())
            .buf(6, snap_view)
            .buf(7, ple_hist),
        Grid::Groups([HC_DIM.div_ceil(256), 1, 1], [256, 1, 1]),
    )
}
