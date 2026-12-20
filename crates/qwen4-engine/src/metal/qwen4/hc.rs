// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Qwen4 hyper-connection mix and combine on Metal:
//! - [`mix`]: ports `qwen4_graph_hc_mix` (`ds4.c` ~59491) for any `t` up to
//!   `cap_tokens` (`ds4_gpu_qwen4_hc_norm_tensor` ~48611, `lo` gemv,
//!   `ds4_gpu_qwen4_hc_gate_mix_tensor` ~48656 at `t <= 8`, and the batched
//!   GEMM path `hc_lo_act` ~50604 + `up` gemv + `hc_mix_rows` ~50618 at
//!   `t > 8`).
//! - [`combine`]: ports `ds4_gpu_qwen4_hc_combine_tensor` (`ds4_metal.m`
//!   ~48694).

use super::args::{HcCombineArgs, HcGateMixArgs, HcNormArgs};
use super::weights::ResHc;
use super::{HC_CHUNKS, HC_DIM, N_EMBD, N_HC, RMS_EPS, Scratch, dense};
use crate::metal::{Args, Batch, Grid, View};
use crate::qwen4::model::WType;
use crate::{Error, Result};

/// `qwen4_graph_hc_mix` (`ds4.c` ~59491) for any `t` in `1..=scratch.cap_tokens`:
/// 1. `kernel_qwen4_hc_norm_<W>` (`ds4_metal.m` ~48611): grouped RMS norm of
///    `r` into `s.xn`, plus chunked injection dot partials into `s.inj` when
///    `w.inject` is `Some`.
/// 2. `dense::gemv` of `w.down` over `s.xn` into `s.lo`.
/// 3. At `t <= 8`, `kernel_qwen4_hc_gate_mix_<W>` (`ds4_metal.m` ~48656):
///    low-rank gate and stream mix into `s.mixed`. At `t > 8`, the batched
///    GEMM path: `kernel_qwen4_hc_lo_act`, `dense::gemv` of `w.up` into
///    `s.hc_u`, and `kernel_qwen4_hc_mix_rows` into `s.mixed`.
///
/// # Errors
/// `t == 0`, `t > scratch.cap_tokens`, unsupported weight types, undersized
/// views, or a Metal failure.
pub fn mix(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResHc,
    r: View<'_>,
    t: usize,
) -> Result<()> {
    if t == 0 || t > scratch.cap_tokens {
        return Err(Error::Unsupported(format!(
            "qwen4::hc::mix requires T in 1..={} (got {t})",
            scratch.cap_tokens
        )));
    }
    if !r.holds_f32(t * HC_DIM) {
        return Err(Error::Format("qwen4 hc::mix: undersized r view".into()));
    }
    hc_norm(batch, scratch, w, r, t)?;
    dense::gemv(batch, scratch.lo.all(), &w.down, scratch.xn.all(), t)?;
    let use_batched = t > 8 || (w.up.ty == WType::Q4K && t > 4);
    if use_batched {
        hc_lo_act(batch, scratch, w, t)?;
        dense::gemv(batch, scratch.hc_u.all(), &w.up, scratch.hc_lo_act.all(), t)?;
        hc_mix_rows(batch, scratch, t)
    } else {
        hc_gate_mix(batch, scratch, w, t)
    }
}

/// `ds4_gpu_qwen4_hc_norm_tensor` (`ds4_metal.m` ~48611) for T <= 2 (`reuse`
/// is always false below T = 8192).
fn hc_norm(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResHc,
    r: View<'_>,
    t: usize,
) -> Result<()> {
    let (n_inject, weight_ty, w_inj_view, inj_out_view) = match &w.inject {
        Some(inj_w) => (N_HC, inj_w.ty, inj_w.buf.all(), scratch.inj.all()),
        None => (0, WType::F32, w.norm.buf.all(), scratch.xn.all()),
    };
    let kernel = match weight_ty {
        WType::F16 => "kernel_qwen4_hc_norm_f16",
        WType::F32 => "kernel_qwen4_hc_norm_f32",
        WType::Q8_0 => "kernel_qwen4_hc_norm_q8",
        other => {
            return Err(Error::Unsupported(format!(
                "qwen4 hc_norm unsupported weight type {other:?}"
            )));
        }
    };
    let args = HcNormArgs {
        n_tokens: u32::try_from(t).map_err(|_| Error::Format("hc_norm n_tokens".into()))?,
        n_embd: u32::try_from(N_EMBD).map_err(|_| Error::Format("hc_norm n_embd".into()))?,
        n_hc: u32::try_from(N_HC).map_err(|_| Error::Format("hc_norm n_hc".into()))?,
        n_inject: u32::try_from(n_inject).map_err(|_| Error::Format("hc_norm n_inject".into()))?,
        eps: RMS_EPS,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    batch.dispatch(
        kernel,
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, r)
            .buf(2, w.norm.buf.all())
            .buf(3, w_inj_view)
            .buf(4, scratch.xn.all())
            .buf(5, inj_out_view),
        Grid::Groups([N_HC * HC_CHUNKS, t, 1], [128, 1, 1]),
    )
}

/// `ds4_gpu_qwen4_hc_gate_mix_tensor` (`ds4_metal.m` ~48656) for small `t`.
fn hc_gate_mix(b: &mut Batch<'_>, s: &Scratch, w: &ResHc, t: usize) -> Result<()> {
    let n_rank = w.down.rows;
    if w.up.ty == WType::Q4K {
        if !n_rank.is_multiple_of(256) || t == 0 || t > 4 {
            return Err(Error::Format(format!(
                "qwen4 hc_gate_mix_q4k bad rank={n_rank} t={t}"
            )));
        }
        let kernel = match t {
            1 => "kernel_qwen4_hc_gate_mix_q4k_t1",
            2 => "kernel_qwen4_hc_gate_mix_q4k_t2",
            3 => "kernel_qwen4_hc_gate_mix_q4k_t3",
            4 => "kernel_qwen4_hc_gate_mix_q4k_t4",
            _ => unreachable!(),
        };
        let nsg = 4usize;
        let args = HcGateMixArgs {
            n_tokens: u32::try_from(t).map_err(|_| Error::Format("hc_gate_mix n_tokens".into()))?,
            n_embd: u32::try_from(N_EMBD)
                .map_err(|_| Error::Format("hc_gate_mix n_embd".into()))?,
            n_hc: u32::try_from(N_HC).map_err(|_| Error::Format("hc_gate_mix n_hc".into()))?,
            n_rank: u32::try_from(n_rank)
                .map_err(|_| Error::Format("hc_gate_mix n_rank".into()))?,
        };
        return b.dispatch(
            kernel,
            0,
            &Args::new()
                .val(0, &args)
                .buf(1, s.xn.all())
                .buf(2, s.lo.all())
                .buf(3, w.up.buf.all())
                .buf(4, s.mixed.all())
                .tg_mem(n_rank * t * 4),
            Grid::Groups([N_EMBD.div_ceil(nsg), 1, 1], [nsg * 32, 1, 1]),
        );
    }
    if !n_rank.is_multiple_of(4) || (w.up.ty == WType::Q8_0 && !n_rank.is_multiple_of(32)) {
        return Err(Error::Format(format!(
            "qwen4 hc_gate_mix bad rank {n_rank}"
        )));
    }
    let pair = t == 2;
    let prefetch = w.up.ty == WType::F16 && b.context().is_m5();
    let kernel = match (pair, prefetch, w.up.ty) {
        (true, true, WType::F16) => "kernel_qwen4_hc_gate_mix_pair_f16_pf",
        (true, false, WType::F16) => "kernel_qwen4_hc_gate_mix_pair_f16",
        (true, _, WType::F32) => "kernel_qwen4_hc_gate_mix_pair_f32",
        (true, _, WType::Q8_0) => "kernel_qwen4_hc_gate_mix_pair_q8",
        (false, true, WType::F16) => "kernel_qwen4_hc_gate_mix_f16_pf",
        (false, false, WType::F16) => "kernel_qwen4_hc_gate_mix_f16",
        (false, _, WType::F32) => "kernel_qwen4_hc_gate_mix_f32",
        (false, _, WType::Q8_0) => "kernel_qwen4_hc_gate_mix_q8",
        (_, _, other) => {
            return Err(Error::Unsupported(format!(
                "qwen4 hc_gate_mix unsupported weight type {other:?}"
            )));
        }
    };
    let nsg = 4usize;
    let args = HcGateMixArgs {
        n_tokens: u32::try_from(t).map_err(|_| Error::Format("hc_gate_mix n_tokens".into()))?,
        n_embd: u32::try_from(N_EMBD).map_err(|_| Error::Format("hc_gate_mix n_embd".into()))?,
        n_hc: u32::try_from(N_HC).map_err(|_| Error::Format("hc_gate_mix n_hc".into()))?,
        n_rank: u32::try_from(n_rank).map_err(|_| Error::Format("hc_gate_mix n_rank".into()))?,
    };
    let mut kargs = Args::new()
        .val(0, &args)
        .buf(1, s.xn.all())
        .buf(2, s.lo.all())
        .buf(3, w.up.buf.all())
        .buf(4, s.mixed.all());
    if pair {
        kargs = kargs.tg_mem(n_rank * 2 * 4);
    }
    b.dispatch(
        kernel,
        0,
        &kargs,
        Grid::Groups(
            [N_EMBD.div_ceil(nsg), if pair { 1 } else { t }, 1],
            [nsg * 32, 1, 1],
        ),
    )
}

/// `ds4_gpu_qwen4_hc_lo_act_tensor` (`ds4_metal.m` ~50604).
fn hc_lo_act(batch: &mut Batch<'_>, scratch: &Scratch, w: &ResHc, t: usize) -> Result<()> {
    let n_rank = w.down.rows;
    let total = t * n_rank;
    let args = HcGateMixArgs {
        n_tokens: u32::try_from(t).map_err(|_| Error::Format("hc_lo_act n_tokens".into()))?,
        n_embd: 0,
        n_hc: u32::try_from(N_HC).map_err(|_| Error::Format("hc_lo_act n_hc".into()))?,
        n_rank: u32::try_from(n_rank).map_err(|_| Error::Format("hc_lo_act n_rank".into()))?,
    };
    batch.dispatch(
        "kernel_qwen4_hc_lo_act",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, scratch.lo.all())
            .buf(2, scratch.hc_lo_act.all()),
        Grid::Groups([total.div_ceil(256), 1, 1], [256, 1, 1]),
    )
}

/// `ds4_gpu_qwen4_hc_mix_rows_tensor` (`ds4_metal.m` ~50618).
fn hc_mix_rows(b: &mut Batch<'_>, s: &Scratch, t: usize) -> Result<()> {
    let args = HcGateMixArgs {
        n_tokens: u32::try_from(t).map_err(|_| Error::Format("hc_mix_rows n_tokens".into()))?,
        n_embd: u32::try_from(N_EMBD).map_err(|_| Error::Format("hc_mix_rows n_embd".into()))?,
        n_hc: u32::try_from(N_HC).map_err(|_| Error::Format("hc_mix_rows n_hc".into()))?,
        n_rank: 0,
    };
    b.dispatch(
        "kernel_qwen4_hc_mix_rows",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, s.hc_u.all())
            .buf(2, s.xn.all())
            .buf(3, s.mixed.all()),
        Grid::Groups([N_EMBD.div_ceil(256), t, 1], [256, 1, 1]),
    )
}

/// `ds4_gpu_qwen4_hc_combine_tensor` (`ds4_metal.m` ~48694): `R += inj * blk`.
///
/// # Errors
/// `t == 0`, undersized views, or a Metal failure.
pub fn combine(
    b: &mut Batch<'_>,
    r: View<'_>,
    blk: View<'_>,
    inj: View<'_>,
    t: usize,
) -> Result<()> {
    if t == 0
        || !r.holds_f32(t * HC_DIM)
        || !blk.holds_f32(t * N_EMBD)
        || !inj.holds_f32(t * N_HC * HC_CHUNKS * N_HC)
    {
        return Err(Error::Format("qwen4 hc::combine: bad arguments".into()));
    }
    let args = HcCombineArgs {
        n_tokens: u32::try_from(t).map_err(|_| Error::Format("hc_combine n_tokens".into()))?,
        n_embd: u32::try_from(N_EMBD).map_err(|_| Error::Format("hc_combine n_embd".into()))?,
        n_hc: u32::try_from(N_HC).map_err(|_| Error::Format("hc_combine n_hc".into()))?,
        pad0: 0,
    };
    b.dispatch(
        "kernel_qwen4_hc_combine",
        0,
        &Args::new().val(0, &args).buf(1, r).buf(2, blk).buf(3, inj),
        Grid::Groups([N_EMBD.div_ceil(256), t, 1], [256, 1, 1]),
    )
}

/// Fused single-token `hc::combine` + `hc::mix` (`ds4_gpu_qwen4_hc_combine_norm_tensor`,
/// `ds4_metal.m` ~48574; `ds4.c` ~60000-60013): combines `r + old_inj * blk`
/// into `next_r` while computing the next norm `s.xn` and inject partials
/// `new_inj`, then runs `w.down` gemv and `hc_gate_mix` into `s.mixed`.
///
/// # Errors
/// Non-F16 `w.inject`, missing `w.inject`, undersized views, or a Metal failure.
#[expect(clippy::too_many_arguments, reason = "mirrors C host function")]
pub fn combine_norm_mix(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResHc,
    next_r: View<'_>,
    r: View<'_>,
    blk: View<'_>,
    old_inj: View<'_>,
    new_inj: View<'_>,
) -> Result<()> {
    let Some(inj_w) = &w.inject else {
        return Err(Error::Format(
            "qwen4 hc::combine_norm_mix requires w.inject".into(),
        ));
    };
    if inj_w.ty != WType::F16 {
        return Err(Error::Unsupported(format!(
            "qwen4 hc::combine_norm_mix requires F16 inject (got {:?})",
            inj_w.ty
        )));
    }
    let args = HcNormArgs {
        n_tokens: 1,
        n_embd: u32::try_from(N_EMBD)
            .map_err(|_| Error::Format("hc_combine_norm n_embd".into()))?,
        n_hc: u32::try_from(N_HC).map_err(|_| Error::Format("hc_combine_norm n_hc".into()))?,
        n_inject: u32::try_from(N_HC)
            .map_err(|_| Error::Format("hc_combine_norm n_inject".into()))?,
        eps: RMS_EPS,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    batch.dispatch(
        "kernel_qwen4_hc_combine_norm_f16",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, r)
            .buf(2, w.norm.buf.all())
            .buf(3, inj_w.buf.all())
            .buf(4, scratch.xn.all())
            .buf(5, new_inj)
            .buf(6, next_r)
            .buf(7, blk)
            .buf(8, old_inj),
        Grid::Groups([N_HC * HC_CHUNKS, 1, 1], [128, 1, 1]),
    )?;
    dense::gemv(batch, scratch.lo.all(), &w.down, scratch.xn.all(), 1)?;
    hc_gate_mix(batch, scratch, w, 1)
}
