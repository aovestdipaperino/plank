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
/// `t` outside `1..=2` or above `s.cap_tokens`, unsupported conv tap type,
/// undersized `ple_hist`, or a Metal failure.
pub fn apply(
    b: &mut Batch<'_>,
    s: &Scratch,
    w: &ResPle,
    ple_hist: View<'_>,
    t: usize,
) -> Result<()> {
    if t == 0 || t > 2 || t > s.cap_tokens {
        return Err(Error::Unsupported(format!(
            "qwen4::ple::apply only supports T in 1..=2 within cap_tokens (got {t})"
        )));
    }
    let hist_rows = (PLE_CONV - 1) * PLE_NGRAM;
    if !ple_hist.holds_f32(hist_rows * HC_DIM) {
        return Err(Error::Format(
            "qwen4 ple::apply: undersized ple_hist".into(),
        ));
    }
    let weight_f16 = match w.conv.ty {
        WType::F16 => 1u32,
        WType::F32 => 0u32,
        other => {
            return Err(Error::Unsupported(format!(
                "qwen4 ple_conv unsupported tap type {other:?}"
            )));
        }
    };

    dense::gemv(b, s.ple_key.all(), &w.key, s.ple_emb.all(), t)?;
    dense::gemv(b, s.ple_val.all(), &w.value, s.ple_emb.all(), t)?;

    let t32 = u32::try_from(t).map_err(|_| Error::Format("ple n_tokens".into()))?;
    let gate_args = PleGateArgs {
        n_tokens: t32,
        n_embd: u32::try_from(N_EMBD).map_err(|_| Error::Format("ple n_embd".into()))?,
        n_hc: u32::try_from(N_HC).map_err(|_| Error::Format("ple n_hc".into()))?,
        eps: RMS_EPS,
    };
    b.dispatch(
        "kernel_qwen4_ple_gate",
        0,
        &Args::new()
            .val(0, &gate_args)
            .buf(1, s.r.all())
            .buf(2, s.ple_key.all())
            .buf(3, s.ple_val.all())
            .buf(4, w.norm_key.buf.all())
            .buf(5, w.norm_query.buf.all())
            .buf(6, w.norm_conv.buf.all())
            .buf(7, s.ple_gated.all())
            .buf(8, s.ple_normed.all()),
        Grid::Groups([t, 1, 1], [256, 1, 1]),
    )?;

    let conv_args = PleConvArgs {
        n_tokens: t32,
        n_channels: u32::try_from(HC_DIM).map_err(|_| Error::Format("ple n_channels".into()))?,
        conv_kernel: u32::try_from(PLE_CONV)
            .map_err(|_| Error::Format("ple conv_kernel".into()))?,
        dilation: u32::try_from(PLE_NGRAM).map_err(|_| Error::Format("ple dilation".into()))?,
        weight_f16,
        snap_tok: u32::MAX,
        snap2_tok: u32::MAX,
        pad2: 0,
    };
    b.dispatch(
        "kernel_qwen4_ple_conv",
        0,
        &Args::new()
            .val(0, &conv_args)
            .buf(1, s.r.all())
            .buf(2, s.ple_gated.all())
            .buf(3, s.ple_normed.all())
            .buf(4, ple_hist)
            .buf(5, w.conv.buf.all())
            .buf(6, ple_hist)
            .buf(7, ple_hist),
        Grid::Groups([HC_DIM.div_ceil(256), 1, 1], [256, 1, 1]),
    )
}
