// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Qwen4 `MoE` (all 256 experts resident, `Q4_K` and `Q8_0`) and GPU argmax on
//! Metal:
//! - [`step`]: ports `qwen4_graph_moe` (`ds4.c` ~59735) for T = 1 and T = 2:
//!   router F32 gemv, `router_topk` (`ds4_metal.m` ~49091), `moe_mid`
//!   (~49613), `moe_down` (~49672), and `moe_reduce` (~49775, which folds the
//!   FFN hyper-connection combine into `R`).
//! - [`argmax`]: ports `ds4_gpu_qwen4_argmax_tensor` (`ds4_metal.m` ~50164),
//!   two dispatches of `kernel_qwen4_argmax` over `logits`.

use super::args::{ArgmaxArgs, MoeArgs, MoeReduceArgs, RouterTopkArgs};
use super::weights::ResFfn;
use super::{N_EMBD, N_EXPERT, N_EXPERT_USED, N_FF_EXP, N_HC, Scratch, dense};
use crate::metal::{Args, Batch, Fc, Grid, View};
use crate::qwen4::model::WType;
use crate::{Error, Result};

/// `qwen4_graph_moe` (`ds4.c` ~59735) for T in `1..=2`:
/// 1. Router F32 gemv into `s.router`.
/// 2. `kernel_qwen4_router_topk` (`ds4_metal.m` ~49091): softmax, top-8
///    renormalised weights into `s.selected` / `s.weights`, and shared expert
///    gate logit into `s.sh_gate_logit`.
/// 3. `moe_mid` (`ds4_metal.m` ~49613): `kernel_qwen4_moe_mid_q4k_nr1` on M5
///    (or `kernel_qwen4_moe_mid_q4k` elsewhere) for `Q4_K` experts, or
///    `kernel_qwen4_moe_mid` (specialised via function constants 901..=904 on
///    M5) for `Q8_0` experts, with the shared expert as slot 8.
/// 4. `moe_down` (`ds4_metal.m` ~49672): `kernel_qwen4_moe_down` (specialised
///    on M5 for `Q8_0`), with the shared down expert as slot 8.
/// 5. `moe_reduce` (`ds4_metal.m` ~49775): weighted sum of the 8 routed slots
///    plus `sigmoid(sh_gate_logit) * part[8]` into `s.blk`, with the FFN
///    hyper-connection combine folded into `s.r`.
///
/// Steering hook note (M8): in the C (`ds4.c` ~60024),
/// `qwen4_graph_apply_steering_ffn` projects `s.r` (`t * N_HC` rows of
/// `N_EMBD`) immediately after `qwen4_graph_moe` returns.
///
/// # Errors
/// `t` outside `1..=2` or above `s.cap_tokens`, mismatched or unsupported
/// expert weight types, or a Metal failure.
pub fn step(batch: &mut Batch<'_>, scratch: &Scratch, w: &ResFfn, t: usize) -> Result<()> {
    if t == 0 || t > 2 || t > scratch.cap_tokens {
        return Err(Error::Unsupported(format!(
            "qwen4::moe::step only supports T in 1..=2 within cap_tokens (got {t})"
        )));
    }
    if w.gate_exps.ty != w.up_exps.ty {
        return Err(Error::Format(
            "qwen4 moe: gate_exps and up_exps types differ".into(),
        ));
    }
    if w.gate_shexp.ty != w.up_shexp.ty {
        return Err(Error::Format(
            "qwen4 moe: gate_shexp and up_shexp types differ".into(),
        ));
    }

    dense::gemv(
        batch,
        scratch.router.all(),
        &w.router,
        scratch.mixed.all(),
        t,
    )?;
    router_topk(batch, scratch, w, t)?;
    moe_mid(batch, scratch, w, t)?;
    moe_down(batch, scratch, w, t)?;
    moe_reduce(batch, scratch, t)
}

/// `ds4_gpu_qwen4_router_topk_tensor` (`ds4_metal.m` ~49091).
fn router_topk(batch: &mut Batch<'_>, scratch: &Scratch, w: &ResFfn, t: usize) -> Result<()> {
    let args = RouterTopkArgs {
        n_tokens: u32::try_from(t).map_err(|_| Error::Format("router_topk n_tokens".into()))?,
        n_expert: u32::try_from(N_EXPERT)
            .map_err(|_| Error::Format("router_topk n_expert".into()))?,
        n_used: u32::try_from(N_EXPERT_USED)
            .map_err(|_| Error::Format("router_topk n_used".into()))?,
        gate_type: w.shexp_gate_inp.ty.ggml_type(),
        in_dim: u32::try_from(N_EMBD).map_err(|_| Error::Format("router_topk in_dim".into()))?,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    batch.dispatch(
        "kernel_qwen4_router_topk",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, scratch.router.all())
            .buf(2, scratch.selected.all())
            .buf(3, scratch.weights.all())
            .buf(4, scratch.mixed.all())
            .buf(5, w.shexp_gate_inp.buf.all())
            .buf(6, scratch.sh_gate_logit.all()),
        Grid::Groups([t, 1, 1], [256, 1, 1]),
    )
}

/// `ds4_gpu_qwen4_moe_mid_tensor` (`ds4_metal.m` ~49613) with the shared
/// expert as slot 8 (`has_shared = 1`).
fn moe_mid(batch: &mut Batch<'_>, scratch: &Scratch, w: &ResFfn, t: usize) -> Result<()> {
    let weight_type = w.gate_exps.ty.ggml_type();
    let shared_type = w.gate_shexp.ty.ggml_type();
    let row_bytes = w.gate_exps.ty.row_bytes(N_EMBD);
    let sh_row_bytes = w.gate_shexp.ty.row_bytes(N_EMBD);
    if row_bytes == 0 || sh_row_bytes == 0 {
        return Err(Error::Format("qwen4 moe_mid: bad row_bytes".into()));
    }
    let expert_bytes = row_bytes as u64 * N_FF_EXP as u64;
    let n_out = N_EXPERT_USED + 1;
    let args = MoeArgs {
        n_tokens: u32::try_from(t).map_err(|_| Error::Format("moe_mid n_tokens".into()))?,
        n_slots: u32::try_from(N_EXPERT_USED)
            .map_err(|_| Error::Format("moe_mid n_slots".into()))?,
        in_dim: u32::try_from(N_EMBD).map_err(|_| Error::Format("moe_mid in_dim".into()))?,
        out_rows: u32::try_from(N_FF_EXP).map_err(|_| Error::Format("moe_mid out_rows".into()))?,
        weight_type,
        row_bytes: u32::try_from(row_bytes)
            .map_err(|_| Error::Format("moe_mid row_bytes".into()))?,
        expert_bytes,
        has_shared: 1,
        shared_type,
        shared_row_bytes: u32::try_from(sh_row_bytes)
            .map_err(|_| Error::Format("moe_mid shared_row_bytes".into()))?,
        n_total_expert: u32::try_from(N_EXPERT)
            .map_err(|_| Error::Format("moe_mid n_total_expert".into()))?,
        list_cap: 0,
        pad0: 0,
    };
    let kargs = Args::new()
        .val(0, &args)
        .buf(1, w.gate_exps.buf.all())
        .buf(2, w.up_exps.buf.all())
        .buf(3, scratch.selected.all())
        .buf(4, scratch.mixed.all())
        .buf(5, scratch.mid.all())
        .buf(6, w.gate_shexp.buf.all())
        .buf(7, w.up_shexp.buf.all());

    let is_m5 = batch.context().is_m5();
    match w.gate_exps.ty {
        WType::Q4K => {
            // ds4_metal.m ~49652-49666: on M5 at T <= 2, nr = 1, nsg = 4
            // (kernel_qwen4_moe_mid_q4k_nr1); elsewhere nr = 2, nsg = 2
            // (kernel_qwen4_moe_mid_q4k).
            let (kernel, nr, nsg) = if is_m5 {
                ("kernel_qwen4_moe_mid_q4k_nr1", 1usize, 4usize)
            } else {
                ("kernel_qwen4_moe_mid_q4k", 2usize, 2usize)
            };
            let rows_per_tg = nr * nsg;
            batch.dispatch(
                kernel,
                0,
                &kargs,
                Grid::Groups([N_FF_EXP.div_ceil(rows_per_tg), n_out, t], [32 * nsg, 1, 1]),
            )
        }
        WType::Q8_0 => {
            // ds4_metal.m ~48402-48449: on M5, Q8_0 specialises with
            // function constants 901..=904, nr = 1, nsg = 2; elsewhere
            // generic nr = 2, nsg = 4.
            if is_m5 {
                let (nr, nsg) = (1usize, 2usize);
                let rows_per_tg = nr * nsg;
                batch.dispatch_fc(
                    "kernel_qwen4_moe_mid",
                    &[
                        (901, Fc::UInt(weight_type)),
                        (902, Fc::UInt(shared_type)),
                        (903, Fc::UInt(args.in_dim)),
                        (904, Fc::UInt(1)),
                    ],
                    &kargs,
                    Grid::Groups([N_FF_EXP.div_ceil(rows_per_tg), n_out, t], [32 * nsg, 1, 1]),
                )
            } else {
                let (nr, nsg) = (2usize, 4usize);
                let rows_per_tg = nr * nsg;
                batch.dispatch(
                    "kernel_qwen4_moe_mid",
                    0,
                    &kargs,
                    Grid::Groups([N_FF_EXP.div_ceil(rows_per_tg), n_out, t], [32 * nsg, 1, 1]),
                )
            }
        }
        other => Err(Error::Unsupported(format!(
            "qwen4 moe_mid unsupported expert type {other:?}"
        ))),
    }
}

/// `ds4_gpu_qwen4_moe_down_tensor` (`ds4_metal.m` ~49672) with the shared down
/// expert as slot 8 (`has_shared = 1`).
fn moe_down(batch: &mut Batch<'_>, scratch: &Scratch, w: &ResFfn, t: usize) -> Result<()> {
    let weight_type = w.down_exps.ty.ggml_type();
    let shared_type = w.down_shexp.ty.ggml_type();
    let row_bytes = w.down_exps.ty.row_bytes(N_FF_EXP);
    let sh_row_bytes = w.down_shexp.ty.row_bytes(N_FF_EXP);
    if row_bytes == 0 || sh_row_bytes == 0 {
        return Err(Error::Format("qwen4 moe_down: bad row_bytes".into()));
    }
    let expert_bytes = row_bytes as u64 * N_EMBD as u64;
    let n_out = N_EXPERT_USED + 1;
    let args = MoeArgs {
        n_tokens: u32::try_from(t).map_err(|_| Error::Format("moe_down n_tokens".into()))?,
        n_slots: u32::try_from(N_EXPERT_USED)
            .map_err(|_| Error::Format("moe_down n_slots".into()))?,
        in_dim: u32::try_from(N_FF_EXP).map_err(|_| Error::Format("moe_down in_dim".into()))?,
        out_rows: u32::try_from(N_EMBD).map_err(|_| Error::Format("moe_down out_rows".into()))?,
        weight_type,
        row_bytes: u32::try_from(row_bytes)
            .map_err(|_| Error::Format("moe_down row_bytes".into()))?,
        expert_bytes,
        has_shared: 1,
        shared_type,
        shared_row_bytes: u32::try_from(sh_row_bytes)
            .map_err(|_| Error::Format("moe_down shared_row_bytes".into()))?,
        n_total_expert: 0,
        list_cap: 0,
        pad0: 0,
    };
    let kargs = Args::new()
        .val(0, &args)
        .buf(1, w.down_exps.buf.all())
        .buf(2, scratch.selected.all())
        .buf(3, scratch.mid.all())
        .buf(4, scratch.part.all())
        .buf(5, w.down_shexp.buf.all());

    match w.down_exps.ty {
        WType::Q4K | WType::Q8_0 => {
            let specialize = w.down_exps.ty == WType::Q8_0 && batch.context().is_m5();
            if specialize {
                let (nr, nsg) = (1usize, 2usize);
                let rows_per_tg = nr * nsg;
                batch.dispatch_fc(
                    "kernel_qwen4_moe_down",
                    &[
                        (901, Fc::UInt(weight_type)),
                        (902, Fc::UInt(shared_type)),
                        (903, Fc::UInt(args.in_dim)),
                        (904, Fc::UInt(1)),
                    ],
                    &kargs,
                    Grid::Groups([N_EMBD.div_ceil(rows_per_tg), n_out, t], [32 * nsg, 1, 1]),
                )
            } else {
                let (nr, nsg) = (2usize, 4usize);
                let rows_per_tg = nr * nsg;
                batch.dispatch(
                    "kernel_qwen4_moe_down",
                    0,
                    &kargs,
                    Grid::Groups([N_EMBD.div_ceil(rows_per_tg), n_out, t], [32 * nsg, 1, 1]),
                )
            }
        }
        other => Err(Error::Unsupported(format!(
            "qwen4 moe_down unsupported expert type {other:?}"
        ))),
    }
}

/// `ds4_gpu_qwen4_moe_reduce_tensor` (`ds4_metal.m` ~49775): reduces `s.part`
/// (with the shared slot at index `N_EXPERT_USED`, `shared_src = 1`) into
/// `s.blk` and folds the FFN hyper-connection combine into `s.r`.
fn moe_reduce(batch: &mut Batch<'_>, scratch: &Scratch, t: usize) -> Result<()> {
    let args = MoeReduceArgs {
        n_tokens: u32::try_from(t).map_err(|_| Error::Format("moe_reduce n_tokens".into()))?,
        n_slots: u32::try_from(N_EXPERT_USED)
            .map_err(|_| Error::Format("moe_reduce n_slots".into()))?,
        dim: u32::try_from(N_EMBD).map_err(|_| Error::Format("moe_reduce dim".into()))?,
        shared_src: 1,
        n_hc: u32::try_from(N_HC).map_err(|_| Error::Format("moe_reduce n_hc".into()))?,
        part_stride: u32::try_from(N_EXPERT_USED + 1)
            .map_err(|_| Error::Format("moe_reduce part_stride".into()))?,
        pad1: 0,
        pad2: 0,
    };
    batch.dispatch(
        "kernel_qwen4_moe_reduce",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, scratch.part.all())
            .buf(2, scratch.weights.all())
            .buf(3, scratch.sh_gate_logit.all())
            .buf(4, scratch.blk.all())
            .buf(5, scratch.r.all())
            .buf(6, scratch.inj.all())
            .buf(7, scratch.part.all()),
        Grid::Groups([N_EMBD.div_ceil(256), t, 1], [256, 1, 1]),
    )
}

/// `ds4_gpu_qwen4_argmax_tensor` (`ds4_metal.m` ~50164): two dispatches of
/// `kernel_qwen4_argmax` over `logits` (`n_vocab` floats), writing the winning
/// index as `i32` into `scratch.argmax_idx`.
///
/// # Errors
/// `n_vocab == 0`, `n_vocab > i32::MAX`, undersized `logits` or `argmax_tmp`,
/// or a Metal failure.
pub fn argmax(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    logits: View<'_>,
    n_vocab: usize,
) -> Result<()> {
    if n_vocab == 0 || i32::try_from(n_vocab).is_err() {
        return Err(Error::Format("qwen4 argmax: bad n_vocab".into()));
    }
    if !logits.holds_f32(n_vocab) {
        return Err(Error::Format("qwen4 argmax: undersized logits".into()));
    }
    let chunks = n_vocab.div_ceil(4096);
    if scratch.argmax_tmp.len() < chunks * 8 {
        return Err(Error::Format("qwen4 argmax: undersized argmax_tmp".into()));
    }
    let args1 = ArgmaxArgs {
        n: u32::try_from(n_vocab).map_err(|_| Error::Format("argmax n".into()))?,
        finish: 0,
    };
    let kargs1 = Args::new()
        .val(0, &args1)
        .buf(1, logits)
        .buf(2, scratch.argmax_tmp.all())
        .buf(3, scratch.argmax_idx.all());
    batch.dispatch(
        "kernel_qwen4_argmax",
        0,
        &kargs1,
        Grid::Groups([chunks, 1, 1], [256, 1, 1]),
    )?;
    let args2 = ArgmaxArgs {
        n: u32::try_from(chunks).map_err(|_| Error::Format("argmax chunks".into()))?,
        finish: 1,
    };
    let kargs2 = Args::new()
        .val(0, &args2)
        .buf(1, logits)
        .buf(2, scratch.argmax_tmp.all())
        .buf(3, scratch.argmax_idx.all());
    batch.dispatch(
        "kernel_qwen4_argmax",
        0,
        &kargs2,
        Grid::Groups([1, 1, 1], [256, 1, 1]),
    )
}
