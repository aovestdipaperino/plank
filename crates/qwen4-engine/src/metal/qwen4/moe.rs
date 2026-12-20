// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Qwen4 `MoE` (all 256 experts resident, `Q4_K` and `Q8_0`) and GPU argmax on
//! Metal:
//! - [`step`]: ports `qwen4_graph_moe` (`ds4.c` ~59735) for any `t` in
//!   `1..=cap_tokens`:
//!   - `t <= 8`: slot path (`moe_mid`, `moe_down`, `moe_reduce` with the
//!     shared expert as slot 8).
//!   - `t in 9..=64`: shared expert as dense `gemv` + `ops::swiglu`, per-row
//!     `moe_mid`/`moe_down` without the shared slot, and `moe_reduce` reading
//!     `sh_out`.
//!   - `t > 64`: `moe_build_lists`, tiled `moe_mm_mid` / `moe_mm_down` (with
//!     Metal 4 tensor-op NAX variants for `Q4_K` when the tensor API is on),
//!     shared expert as dense `gemv` + `ops::swiglu`, and `moe_reduce`.
//! - [`argmax`]: ports `ds4_gpu_qwen4_argmax_tensor` (`ds4_metal.m` ~50164),
//!   two dispatches of `kernel_qwen4_argmax` over `logits`.

use std::sync::Arc;

use super::args::{
    ArgmaxArgs, MoeArgs, MoeMmArgs, MoeReduceArgs, RouterTopkArgs, RowsF16Args, TopkArgs,
};
use super::weights::ResFfn;
use super::{N_EMBD, N_EXPERT, N_EXPERT_USED, N_FF_EXP, N_HC, Scratch, dense};
use crate::metal::{Args, Batch, Buffer, Fc, Grid, View, ops};
use crate::qwen4::model::WType;
use crate::{Error, Result};

/// Half-precision `mid` buffers handed from `moe_mm_mid` to `moe_mm_down` on
/// the Metal 4 tensor-op path (`ds4_metal.m` ~49991-50012).
struct NaxMidHandoff {
    mid_half: Arc<Buffer>,
    mid_resid: Option<Arc<Buffer>>,
}

/// `qwen4_graph_moe` (`ds4.c` ~59735) for any `t` in `1..=scratch.cap_tokens`.
///
/// Steering hook note (M8): in the C (`ds4.c` ~60024),
/// `qwen4_graph_apply_steering_ffn` projects `s.r` (`t * N_HC` rows of
/// `N_EMBD`) immediately after `qwen4_graph_moe` returns.
///
/// # Errors
/// `t == 0` or `t > s.cap_tokens`, mismatched or unsupported expert weight
/// types, or a Metal failure.
pub fn step(batch: &mut Batch<'_>, scratch: &Scratch, w: &ResFfn, t: usize) -> Result<()> {
    step_impl(
        batch,
        scratch,
        w,
        scratch.r.all(),
        scratch.inj.all(),
        t,
        false,
    )
}

/// [`step`] targeting explicit residual and inject buffers `r` and `inj` (used
/// when `hc_combine_norm` ping-pongs `s.r`/`s.hc_u` and `s.inj`/`s.inj_alt`).
pub(crate) fn step_with_r(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResFfn,
    r: View<'_>,
    inj: View<'_>,
    t: usize,
) -> Result<()> {
    step_impl(batch, scratch, w, r, inj, t, true)
}

fn shared_expert_mid_dense(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResFfn,
    t: usize,
) -> Result<()> {
    dense::gemv(
        batch,
        scratch.sh_gate.all(),
        &w.gate_shexp,
        scratch.mixed.all(),
        t,
    )?;
    dense::gemv(
        batch,
        scratch.sh_up.all(),
        &w.up_shexp,
        scratch.mixed.all(),
        t,
    )?;
    ops::swiglu(
        batch,
        scratch.sh_mid.all(),
        scratch.sh_gate.all(),
        scratch.sh_up.all(),
        t * N_FF_EXP,
        0.0,
        1.0,
    )
}

fn step_impl(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResFfn,
    r: View<'_>,
    inj: View<'_>,
    t: usize,
    allow_grouped: bool,
) -> Result<()> {
    if t == 0 || t > scratch.cap_tokens {
        return Err(Error::Unsupported(format!(
            "qwen4::moe::step requires T in 1..={} (got {t})",
            scratch.cap_tokens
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

    // ds4.c ~59755-59801: T > 64 uses tiled expert GEMMs over per-expert
    // token lists plus dense GEMMs for the shared expert.
    if t > 64 {
        moe_build_lists(batch, scratch, t)?;
        let handoff = moe_mm_mid(batch, scratch, w, t)?;
        shared_expert_mid_dense(batch, scratch, w, t)?;
        moe_mm_down(batch, scratch, w, t, handoff.as_ref())?;
        dense::gemv(
            batch,
            scratch.sh_out.all(),
            &w.down_shexp,
            scratch.sh_mid.all(),
            t,
        )?;
        return moe_reduce(batch, scratch, r, inj, t, true);
    }

    // Small-batch grouped MoE (`T in 2..=8` with Q4_K gate/up experts):
    // builds per-expert token lists so duplicate routed experts across tokens
    // are read once (`kernel_qwen4_moe_mid_q4k_grouped`) and the shared expert
    // runs as streaming dense matvecs (read once instead of T times).
    let use_grouped = allow_grouped
        && (2..=8).contains(&t)
        && w.gate_exps.ty == WType::Q4K
        && env_bool("PLANK_QWEN4_MOE_GROUPED").unwrap_or(true);
    let shared_dense = t > 8 || use_grouped;
    if shared_dense {
        shared_expert_mid_dense(batch, scratch, w, t)?;
        dense::gemv(
            batch,
            scratch.sh_out.all(),
            &w.down_shexp,
            scratch.sh_mid.all(),
            t,
        )?;
    }
    if use_grouped {
        moe_build_lists(batch, scratch, t)?;
        moe_mid_q4k_grouped(batch, scratch, w, t)?;
    } else {
        moe_mid(batch, scratch, w, t, !shared_dense)?;
    }
    moe_down(batch, scratch, w, t, !shared_dense)?;
    moe_reduce(batch, scratch, r, inj, t, shared_dense)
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

/// `ds4_gpu_qwen4_moe_mid_tensor` (`ds4_metal.m` ~49613).
fn moe_mid(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResFfn,
    t: usize,
    has_shared: bool,
) -> Result<()> {
    let weight_type = w.gate_exps.ty.ggml_type();
    let shared_type = if has_shared {
        w.gate_shexp.ty.ggml_type()
    } else {
        0
    };
    let row_bytes = w.gate_exps.ty.row_bytes(N_EMBD);
    let sh_row_bytes = if has_shared {
        w.gate_shexp.ty.row_bytes(N_EMBD)
    } else {
        0
    };
    if row_bytes == 0 || (has_shared && sh_row_bytes == 0) {
        return Err(Error::Format("qwen4 moe_mid: bad row_bytes".into()));
    }
    let expert_bytes = row_bytes as u64 * N_FF_EXP as u64;
    let n_out = N_EXPERT_USED + usize::from(has_shared);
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
        has_shared: u32::from(has_shared),
        shared_type,
        shared_row_bytes: u32::try_from(sh_row_bytes)
            .map_err(|_| Error::Format("moe_mid shared_row_bytes".into()))?,
        n_total_expert: u32::try_from(N_EXPERT)
            .map_err(|_| Error::Format("moe_mid n_total_expert".into()))?,
        list_cap: 0,
        pad0: 0,
    };
    let (sh_gate, sh_up) = if has_shared {
        (w.gate_shexp.buf.all(), w.up_shexp.buf.all())
    } else {
        (w.gate_exps.buf.all(), w.up_exps.buf.all())
    };
    let kargs = Args::new()
        .val(0, &args)
        .buf(1, w.gate_exps.buf.all())
        .buf(2, w.up_exps.buf.all())
        .buf(3, scratch.selected.all())
        .buf(4, scratch.mixed.all())
        .buf(5, scratch.mid.all())
        .buf(6, sh_gate)
        .buf(7, sh_up);

    let is_m5 = batch.context().is_m5();
    match w.gate_exps.ty {
        WType::Q4K => {
            // ds4_metal.m ~49652-49666: on M5 at T <= 2, nr = 1, nsg = 4
            // (kernel_qwen4_moe_mid_q4k_nr1); elsewhere nr = 2, nsg = 2
            // (kernel_qwen4_moe_mid_q4k).
            let (kernel, nr, nsg) = if is_m5 && t <= 3 {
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
        WType::Q6K | WType::Q8_0 => {
            // ds4_metal.m ~48402-48449: on M5, Q8_0 / Q6_K specialises with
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

/// Grouped `Q4_K` mid projection (`kernel_qwen4_moe_mid_q4k_grouped`, `NR = 2`):
/// each unique expert across the `t` tokens is read once per 4 token-slots that
/// select it, writing identical outputs to [`moe_mid`].
fn moe_mid_q4k_grouped(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResFfn,
    t: usize,
) -> Result<()> {
    let weight_type = w.gate_exps.ty.ggml_type();
    let row_bytes = w.gate_exps.ty.row_bytes(N_EMBD);
    let expert_bytes = row_bytes as u64 * N_FF_EXP as u64;
    let args = MoeArgs {
        n_tokens: u32::try_from(t).map_err(|_| Error::Format("moe_mid_grouped n_tokens".into()))?,
        n_slots: u32::try_from(N_EXPERT_USED)
            .map_err(|_| Error::Format("moe_mid_grouped n_slots".into()))?,
        in_dim: u32::try_from(N_EMBD)
            .map_err(|_| Error::Format("moe_mid_grouped in_dim".into()))?,
        out_rows: u32::try_from(N_FF_EXP)
            .map_err(|_| Error::Format("moe_mid_grouped out_rows".into()))?,
        weight_type,
        row_bytes: u32::try_from(row_bytes)
            .map_err(|_| Error::Format("moe_mid_grouped row_bytes".into()))?,
        expert_bytes,
        has_shared: 0,
        shared_type: 0,
        shared_row_bytes: 0,
        n_total_expert: u32::try_from(N_EXPERT)
            .map_err(|_| Error::Format("moe_mid_grouped n_total_expert".into()))?,
        list_cap: u32::try_from(scratch.cap_tokens)
            .map_err(|_| Error::Format("moe_mid_grouped list_cap".into()))?,
        pad0: 0,
    };
    let (nr, nsg) = (2usize, 2usize);
    let rows_per_tg = nr * nsg;
    batch.dispatch(
        "kernel_qwen4_moe_mid_q4k_grouped",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, w.gate_exps.buf.all())
            .buf(2, w.up_exps.buf.all())
            .buf(3, scratch.selected.all())
            .buf(4, scratch.mixed.all())
            .buf(5, scratch.mid.all())
            .buf(6, scratch.moe_lists.all())
            .buf(7, scratch.moe_counts.all()),
        Grid::Groups(
            [N_FF_EXP.div_ceil(rows_per_tg), N_EXPERT_USED, t],
            [32 * nsg, 1, 1],
        ),
    )
}

/// `ds4_gpu_qwen4_moe_down_tensor` (`ds4_metal.m` ~49672).
fn moe_down(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResFfn,
    t: usize,
    has_shared: bool,
) -> Result<()> {
    let weight_type = w.down_exps.ty.ggml_type();
    let shared_type = if has_shared {
        w.down_shexp.ty.ggml_type()
    } else {
        0
    };
    let row_bytes = w.down_exps.ty.row_bytes(N_FF_EXP);
    let sh_row_bytes = if has_shared {
        w.down_shexp.ty.row_bytes(N_FF_EXP)
    } else {
        0
    };
    if row_bytes == 0 || (has_shared && sh_row_bytes == 0) {
        return Err(Error::Format("qwen4 moe_down: bad row_bytes".into()));
    }
    let expert_bytes = row_bytes as u64 * N_EMBD as u64;
    let n_out = N_EXPERT_USED + usize::from(has_shared);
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
        has_shared: u32::from(has_shared),
        shared_type,
        shared_row_bytes: u32::try_from(sh_row_bytes)
            .map_err(|_| Error::Format("moe_down shared_row_bytes".into()))?,
        n_total_expert: 0,
        list_cap: 0,
        pad0: 0,
    };
    let sh_down = if has_shared {
        w.down_shexp.buf.all()
    } else {
        w.down_exps.buf.all()
    };
    let kargs = Args::new()
        .val(0, &args)
        .buf(1, w.down_exps.buf.all())
        .buf(2, scratch.selected.all())
        .buf(3, scratch.mid.all())
        .buf(4, scratch.part.all())
        .buf(5, sh_down);

    match w.down_exps.ty {
        WType::Q4K | WType::Q6K | WType::Q8_0 => {
            let specialize =
                matches!(w.down_exps.ty, WType::Q6K | WType::Q8_0) && batch.context().is_m5();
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

/// `ds4_gpu_qwen4_moe_build_lists_tensor` (`ds4_metal.m` ~49816).
fn moe_build_lists(batch: &mut Batch<'_>, scratch: &Scratch, t: usize) -> Result<()> {
    let args = MoeMmArgs {
        n_tokens: u32::try_from(t).map_err(|_| Error::Format("moe_build_lists n_tokens".into()))?,
        n_slots: u32::try_from(N_EXPERT_USED)
            .map_err(|_| Error::Format("moe_build_lists n_slots".into()))?,
        n_out: 0,
        in_dim: 0,
        out_rows: 0,
        weight_type: 0,
        row_bytes: 0,
        list_cap: u32::try_from(scratch.cap_tokens)
            .map_err(|_| Error::Format("moe_build_lists list_cap".into()))?,
        expert_bytes: 0,
        n_expert: u32::try_from(N_EXPERT)
            .map_err(|_| Error::Format("moe_build_lists n_expert".into()))?,
        tiles_per_launch: 0,
        tail_base: 0,
        expert_major: 0,
    };
    batch.dispatch(
        "kernel_qwen4_moe_build_lists",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, scratch.selected.all())
            .buf(2, scratch.moe_lists.all())
            .buf(3, scratch.moe_counts.all()),
        Grid::Groups([1, 1, 1], [512, 1, 1]),
    )
}

/// `qwen4_moe_mm_tiles` (`ds4_metal.m` ~49831).
fn moe_mm_tiles(n_tokens: usize, mid: bool, is_m5: bool) -> u32 {
    let tiles = n_tokens.div_ceil(32);
    let default_cap = if mid && is_m5 {
        if n_tokens >= 8192 {
            32
        } else if n_tokens >= 4096 {
            16
        } else {
            8
        }
    } else {
        8
    };
    let env_name = if mid {
        "DS4_QWEN4_MOE_MID_TILES"
    } else {
        "DS4_QWEN4_MOE_DOWN_TILES"
    };
    let cap = env_u32(env_name, default_cap, 1, 32);
    u32::try_from(tiles).unwrap_or(cap).min(cap)
}

/// `qwen4_moe_mm_nt` (`ds4_metal.m` ~49845).
fn moe_mm_nt(n_tokens: usize, weight_type: u32, env_name: &str, is_m5: bool) -> u32 {
    let default_nt = if matches!(weight_type, 12 | 14 | 39) && n_tokens >= 4096 && is_m5 {
        8
    } else {
        4
    };
    let nt = env_u32(env_name, default_nt, 1, 8);
    if matches!(nt, 1 | 2 | 4 | 8) {
        nt
    } else {
        default_nt
    }
}

/// `qwen4_moe_mm_nax_level` (`ds4_metal.m` ~49881).
fn moe_mm_nax_level(weight_type: u32) -> i64 {
    if let Ok(val) = std::env::var("DS4_QWEN4_MOE_MM_NAX")
        && !val.trim().is_empty()
        && let Ok(parsed) = val.trim().parse::<i64>()
    {
        return parsed;
    }
    if matches!(weight_type, 10 | 12 | 14 | 16 | 39) {
        2
    } else {
        0
    }
}

/// `qwen4_moe_mm_nax` (`ds4_metal.m` ~49892): token tile width (32 or 64), or
/// 0 for the simdgroup path.
fn moe_mm_nax(tensor_api: bool, weight_type: u32) -> u32 {
    if !tensor_api || !matches!(weight_type, 10 | 12 | 14 | 16 | 39) {
        return 0;
    }
    let n = moe_mm_nax_level(weight_type);
    if n <= 0 {
        0
    } else if matches!(n, 1 | 4 | 6) {
        32
    } else {
        64
    }
}

/// `qwen4_moe_mm_nax_fx` (`ds4_metal.m` ~49900).
fn moe_mm_nax_fx(weight_type: u32) -> bool {
    matches!(moe_mm_nax_level(weight_type), 3 | 4)
}

/// `qwen4_moe_mm_nax_comp` (`ds4_metal.m` ~49907).
fn moe_mm_nax_comp(weight_type: u32) -> bool {
    matches!(moe_mm_nax_level(weight_type), 5 | 6)
}

/// `qwen4_moe_mm_tails` (`ds4_metal.m` ~49949).
fn moe_mm_tails(weight_type: u32, nt: u32, is_m5: bool) -> bool {
    if nt <= 1 {
        return false;
    }
    match env_bool("DS4_QWEN4_MOE_TAILS") {
        Some(v) => v,
        None => matches!(weight_type, 12 | 14 | 39) && is_m5,
    }
}

/// `qwen4_moe_mm_expert_major` (`ds4_metal.m` ~48380).
fn moe_mm_expert_major(is_m5: bool) -> u32 {
    match env_bool("DS4_QWEN4_MOE_MM_ORDER") {
        Some(v) => u32::from(v),
        None => u32::from(is_m5),
    }
}

/// `qwen4_moe_mm_grid` (`ds4_metal.m` ~48385).
const fn moe_mm_grid(
    row_blocks: usize,
    n_expert: usize,
    tiles: usize,
    expert_major: u32,
) -> [usize; 3] {
    if expert_major != 0 {
        [row_blocks * tiles, n_expert, 1]
    } else {
        [row_blocks, n_expert, tiles]
    }
}

/// `qwen4_dispatch_resident` specialisation for `moe_mm_*` kernels
/// (`ds4_metal.m` ~48461-48491): function constants 900 (`weight_type`) and
/// 905 (`tail_base`).
fn dispatch_moe_mm(
    batch: &mut Batch<'_>,
    kernel: &str,
    args: &MoeMmArgs,
    kargs: &Args<'_>,
    grid: [usize; 3],
) -> Result<()> {
    let specialize = match env_bool("DS4_QWEN4_MOE_MM_SPECIALIZE") {
        Some(v) => v,
        None => batch.context().is_m5(),
    };
    let fc_type = if specialize { args.weight_type } else { 0 };
    batch.dispatch_fc(
        kernel,
        &[(900, Fc::UInt(fc_type)), (905, Fc::UInt(args.tail_base))],
        kargs,
        Grid::Groups(grid, [128, 1, 1]),
    )
}

/// `qwen4_nax_half_operand` (`ds4_metal.m` ~49933): converts `count` floats
/// into a growable shared f16 buffer in `Context::nax_half_buf(slot, ...)`.
fn nax_half_operand(
    batch: &mut Batch<'_>,
    slot: usize,
    src: View<'_>,
    count: usize,
) -> Result<Arc<Buffer>> {
    if count == 0 || !count.is_multiple_of(4) {
        return Err(Error::Format(
            "qwen4 nax_half_operand: count must be a positive multiple of 4".into(),
        ));
    }
    let bytes = count * 2;
    let dst = batch.context().nax_half_buf(slot, bytes)?;
    batch.retain(Arc::clone(&dst));
    let n4 = u32::try_from(count / 4).map_err(|_| Error::Format("nax_half_operand n4".into()))?;
    let args = RowsF16Args { n4 };
    let n_threads = (n4 as usize).div_ceil(4);
    batch.dispatch(
        "kernel_qwen4_rows_f32_to_f16",
        0,
        &Args::new().val(0, &args).buf(1, src).buf(2, dst.all()),
        Grid::Groups([n_threads.div_ceil(256), 1, 1], [256, 1, 1]),
    )?;
    Ok(dst)
}

/// `ds4_gpu_qwen4_moe_mm_mid_tensor` (`ds4_metal.m` ~49958).
fn moe_mm_mid(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResFfn,
    t: usize,
) -> Result<Option<NaxMidHandoff>> {
    if !matches!(w.gate_exps.ty, WType::Q4K | WType::Q6K | WType::Q8_0) {
        return Err(Error::Unsupported(format!(
            "qwen4 moe_mm_mid unsupported expert type {:?}",
            w.gate_exps.ty
        )));
    }
    let weight_type = w.gate_exps.ty.ggml_type();
    let row_bytes = w.gate_exps.ty.row_bytes(N_EMBD);
    if row_bytes == 0 {
        return Err(Error::Format("qwen4 moe_mm_mid: bad row_bytes".into()));
    }
    let expert_bytes = row_bytes as u64 * N_FF_EXP as u64;
    let is_m5 = batch.context().is_m5();
    let tensor_api = batch.context().tensor_api();
    let tiles = moe_mm_tiles(t, true, is_m5);
    let nt = moe_mm_nt(t, weight_type, "DS4_QWEN4_MOE_MID_NT", is_m5);
    let expert_major = moe_mm_expert_major(is_m5);
    let tails = moe_mm_tails(weight_type, nt, is_m5);

    let mut args = MoeMmArgs {
        n_tokens: u32::try_from(t).map_err(|_| Error::Format("moe_mm_mid n_tokens".into()))?,
        n_slots: u32::try_from(N_EXPERT_USED)
            .map_err(|_| Error::Format("moe_mm_mid n_slots".into()))?,
        n_out: u32::try_from(N_EXPERT_USED)
            .map_err(|_| Error::Format("moe_mm_mid n_out".into()))?,
        in_dim: u32::try_from(N_EMBD).map_err(|_| Error::Format("moe_mm_mid in_dim".into()))?,
        out_rows: u32::try_from(N_FF_EXP)
            .map_err(|_| Error::Format("moe_mm_mid out_rows".into()))?,
        weight_type,
        row_bytes: u32::try_from(row_bytes)
            .map_err(|_| Error::Format("moe_mm_mid row_bytes".into()))?,
        list_cap: u32::try_from(scratch.cap_tokens)
            .map_err(|_| Error::Format("moe_mm_mid list_cap".into()))?,
        expert_bytes,
        n_expert: u32::try_from(N_EXPERT)
            .map_err(|_| Error::Format("moe_mm_mid n_expert".into()))?,
        tiles_per_launch: tiles,
        tail_base: if tails { nt * 8 } else { 0 },
        expert_major,
    };

    let nax = moe_mm_nax(tensor_api, weight_type);
    if nax > 0 {
        return moe_mm_mid_nax(batch, scratch, w, &mut args, nax, is_m5);
    }

    let kernel = match nt {
        1 => "kernel_qwen4_moe_mm_mid_nt1",
        2 => "kernel_qwen4_moe_mm_mid_nt2",
        8 => "kernel_qwen4_moe_mm_mid_nt8",
        _ => "kernel_qwen4_moe_mm_mid",
    };
    let kargs = Args::new()
        .val(0, &args)
        .buf(1, w.gate_exps.buf.all())
        .buf(2, w.up_exps.buf.all())
        .buf(3, scratch.moe_lists.all())
        .buf(4, scratch.moe_counts.all())
        .buf(5, scratch.mixed.all())
        .buf(6, scratch.mid.all());
    let grid = moe_mm_grid(
        N_FF_EXP.div_ceil(32),
        N_EXPERT,
        tiles as usize,
        expert_major,
    );
    dispatch_moe_mm(batch, kernel, &args, &kargs, grid)?;
    if tails {
        let tail_grid = [N_FF_EXP.div_ceil(32), N_EXPERT, 1];
        dispatch_moe_mm(
            batch,
            "kernel_qwen4_moe_mm_mid_nt1",
            &args,
            &kargs,
            tail_grid,
        )?;
        if nt > 2 {
            dispatch_moe_mm(
                batch,
                "kernel_qwen4_moe_mm_mid_nt2",
                &args,
                &kargs,
                tail_grid,
            )?;
        }
        if nt > 4 {
            dispatch_moe_mm(batch, "kernel_qwen4_moe_mm_mid", &args, &kargs, tail_grid)?;
        }
    }
    Ok(None)
}

/// Metal 4 tensor-op (`_nax*`) branch of [`moe_mm_mid`] (`ds4_metal.m`
/// ~49989-50027).
fn moe_mm_mid_nax(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResFfn,
    args: &mut MoeMmArgs,
    nax: u32,
    is_m5: bool,
) -> Result<Option<NaxMidHandoff>> {
    let t = args.n_tokens as usize;
    let weight_type = args.weight_type;
    let nax_fx = moe_mm_nax_fx(weight_type);
    let nax_comp = moe_mm_nax_comp(weight_type);
    let nax_tails = nax == 64 && moe_mm_tails(weight_type, 8, is_m5);
    args.tail_base = if nax_tails { 64 } else { 0 };
    let mid_count = t * N_EXPERT_USED * N_FF_EXP;

    let (xh, mh, mr, handoff) = if nax_comp {
        let mid_half = batch.context().nax_half_buf(1, mid_count * 2)?;
        let mid_resid = batch.context().nax_half_buf(2, mid_count * 2)?;
        batch.retain(Arc::clone(&mid_half));
        batch.retain(Arc::clone(&mid_resid));
        let h = NaxMidHandoff {
            mid_half: Arc::clone(&mid_half),
            mid_resid: Some(Arc::clone(&mid_resid)),
        };
        (None, Some(mid_half), Some(mid_resid), Some(h))
    } else if nax_fx {
        (None, None, None, None)
    } else {
        let x_half = nax_half_operand(batch, 0, scratch.mixed.all(), t * N_EMBD)?;
        let mid_half = batch.context().nax_half_buf(1, mid_count * 2)?;
        batch.retain(Arc::clone(&mid_half));
        let h = NaxMidHandoff {
            mid_half: Arc::clone(&mid_half),
            mid_resid: None,
        };
        (Some(x_half), Some(mid_half), None, Some(h))
    };

    let (nax_mid, nax_mid_tail) = nax_mid_kernels(nax, nax_fx, nax_comp);
    let tg_mem = if nax == 64 {
        16384
    } else if nax_fx || nax_comp {
        12288
    } else {
        10240
    };
    let tail_tg_mem = if nax_fx || nax_comp { 12288 } else { 10240 };

    let x_view = xh.as_ref().map_or_else(|| scratch.mixed.all(), |b| b.all());
    let mh_view = mh.as_ref().map_or_else(|| scratch.mid.all(), |b| b.all());
    let mut kargs = Args::new()
        .val(0, args)
        .buf(1, w.gate_exps.buf.all())
        .buf(2, w.up_exps.buf.all())
        .buf(3, scratch.moe_lists.all())
        .buf(4, scratch.moe_counts.all())
        .buf(5, x_view)
        .buf(6, scratch.mid.all())
        .buf(7, mh_view)
        .tg_mem(tg_mem);
    if let Some(ref mr_buf) = mr {
        kargs = kargs.buf(8, mr_buf.all());
    }
    let grid = moe_mm_grid(
        N_FF_EXP.div_ceil(64),
        N_EXPERT,
        args.tiles_per_launch as usize,
        args.expert_major,
    );
    dispatch_moe_mm(batch, nax_mid, args, &kargs, grid)?;

    if nax_tails {
        args.tiles_per_launch = 1;
        let mut tail_kargs = Args::new()
            .val(0, args)
            .buf(1, w.gate_exps.buf.all())
            .buf(2, w.up_exps.buf.all())
            .buf(3, scratch.moe_lists.all())
            .buf(4, scratch.moe_counts.all())
            .buf(5, x_view)
            .buf(6, scratch.mid.all())
            .buf(7, mh_view)
            .tg_mem(tail_tg_mem);
        if let Some(ref mr_buf) = mr {
            tail_kargs = tail_kargs.buf(8, mr_buf.all());
        }
        let tail_grid = moe_mm_grid(N_FF_EXP.div_ceil(64), N_EXPERT, 1, args.expert_major);
        dispatch_moe_mm(batch, nax_mid_tail, args, &tail_kargs, tail_grid)?;
    }
    Ok(handoff)
}

const fn nax_mid_kernels(nax: u32, fx: bool, comp: bool) -> (&'static str, &'static str) {
    if comp {
        let main = if nax == 64 {
            "kernel_qwen4_moe_mm_mid_naxc64"
        } else {
            "kernel_qwen4_moe_mm_mid_naxc"
        };
        (main, "kernel_qwen4_moe_mm_mid_naxc")
    } else if fx {
        let main = if nax == 64 {
            "kernel_qwen4_moe_mm_mid_naxf64"
        } else {
            "kernel_qwen4_moe_mm_mid_naxf"
        };
        (main, "kernel_qwen4_moe_mm_mid_naxf")
    } else {
        let main = if nax == 64 {
            "kernel_qwen4_moe_mm_mid_nax64"
        } else {
            "kernel_qwen4_moe_mm_mid_nax"
        };
        (main, "kernel_qwen4_moe_mm_mid_nax")
    }
}

/// `ds4_gpu_qwen4_moe_mm_down_tensor` (`ds4_metal.m` ~50040).
fn moe_mm_down(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResFfn,
    t: usize,
    handoff: Option<&NaxMidHandoff>,
) -> Result<()> {
    if !matches!(w.down_exps.ty, WType::Q4K | WType::Q6K | WType::Q8_0) {
        return Err(Error::Unsupported(format!(
            "qwen4 moe_mm_down unsupported expert type {:?}",
            w.down_exps.ty
        )));
    }
    let weight_type = w.down_exps.ty.ggml_type();
    let row_bytes = w.down_exps.ty.row_bytes(N_FF_EXP);
    if row_bytes == 0 {
        return Err(Error::Format("qwen4 moe_mm_down: bad row_bytes".into()));
    }
    let expert_bytes = row_bytes as u64 * N_EMBD as u64;
    let is_m5 = batch.context().is_m5();
    let tensor_api = batch.context().tensor_api();
    let tiles = moe_mm_tiles(t, false, is_m5);
    let nt = moe_mm_nt(t, weight_type, "DS4_QWEN4_MOE_DOWN_NT", is_m5);
    let expert_major = moe_mm_expert_major(is_m5);
    let tails = moe_mm_tails(weight_type, nt, is_m5);

    let mut args = MoeMmArgs {
        n_tokens: u32::try_from(t).map_err(|_| Error::Format("moe_mm_down n_tokens".into()))?,
        n_slots: u32::try_from(N_EXPERT_USED)
            .map_err(|_| Error::Format("moe_mm_down n_slots".into()))?,
        n_out: u32::try_from(N_EXPERT_USED)
            .map_err(|_| Error::Format("moe_mm_down n_out".into()))?,
        in_dim: u32::try_from(N_FF_EXP).map_err(|_| Error::Format("moe_mm_down in_dim".into()))?,
        out_rows: u32::try_from(N_EMBD)
            .map_err(|_| Error::Format("moe_mm_down out_rows".into()))?,
        weight_type,
        row_bytes: u32::try_from(row_bytes)
            .map_err(|_| Error::Format("moe_mm_down row_bytes".into()))?,
        list_cap: u32::try_from(scratch.cap_tokens)
            .map_err(|_| Error::Format("moe_mm_down list_cap".into()))?,
        expert_bytes,
        n_expert: u32::try_from(N_EXPERT)
            .map_err(|_| Error::Format("moe_mm_down n_expert".into()))?,
        tiles_per_launch: tiles,
        tail_base: if tails { nt * 8 } else { 0 },
        expert_major,
    };

    let nax = moe_mm_nax(tensor_api, weight_type);
    if nax > 0 {
        return moe_mm_down_nax(batch, scratch, w, &mut args, nax, is_m5, handoff);
    }

    let kernel = match nt {
        1 => "kernel_qwen4_moe_mm_down_nt1",
        2 => "kernel_qwen4_moe_mm_down_nt2",
        8 => "kernel_qwen4_moe_mm_down_nt8",
        _ => "kernel_qwen4_moe_mm_down",
    };
    let kargs = Args::new()
        .val(0, &args)
        .buf(1, w.down_exps.buf.all())
        .buf(2, scratch.moe_lists.all())
        .buf(3, scratch.moe_counts.all())
        .buf(4, scratch.mid.all())
        .buf(5, scratch.part.all());
    let grid = moe_mm_grid(N_EMBD.div_ceil(32), N_EXPERT, tiles as usize, expert_major);
    dispatch_moe_mm(batch, kernel, &args, &kargs, grid)?;
    if tails {
        let tail_grid = [N_EMBD.div_ceil(32), N_EXPERT, 1];
        dispatch_moe_mm(
            batch,
            "kernel_qwen4_moe_mm_down_nt1",
            &args,
            &kargs,
            tail_grid,
        )?;
        if nt > 2 {
            dispatch_moe_mm(
                batch,
                "kernel_qwen4_moe_mm_down_nt2",
                &args,
                &kargs,
                tail_grid,
            )?;
        }
        if nt > 4 {
            dispatch_moe_mm(batch, "kernel_qwen4_moe_mm_down", &args, &kargs, tail_grid)?;
        }
    }
    Ok(())
}

/// Metal 4 tensor-op (`_nax*`) branch of [`moe_mm_down`] (`ds4_metal.m`
/// ~50071-50111).
fn moe_mm_down_nax(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    w: &ResFfn,
    args: &mut MoeMmArgs,
    nax: u32,
    is_m5: bool,
    handoff: Option<&NaxMidHandoff>,
) -> Result<()> {
    let t = args.n_tokens as usize;
    let weight_type = args.weight_type;
    let nax_fx = moe_mm_nax_fx(weight_type);
    let mut nax_comp = moe_mm_nax_comp(weight_type);
    let nax_tails = nax == 64 && moe_mm_tails(weight_type, 8, is_m5);
    args.tail_base = if nax_tails { 64 } else { 0 };
    let mid_count = t * N_EXPERT_USED * N_FF_EXP;

    let (mh, mr) = if nax_comp {
        if let Some(h) = handoff
            && let Some(ref resid) = h.mid_resid
        {
            (Some(Arc::clone(&h.mid_half)), Some(Arc::clone(resid)))
        } else {
            nax_comp = false;
            (None, None)
        }
    } else {
        (None, None)
    };

    let mh = if !nax_comp && !nax_fx {
        if let Some(h) = handoff {
            Some(Arc::clone(&h.mid_half))
        } else {
            Some(nax_half_operand(batch, 1, scratch.mid.all(), mid_count)?)
        }
    } else {
        mh
    };

    let (nax_down, nax_down_tail) = nax_down_kernels(nax, nax_fx, nax_comp);
    let tg_mem = if nax == 64 { 16384 } else { 8192 };

    let mid_view = mh.as_ref().map_or_else(|| scratch.mid.all(), |b| b.all());
    let mut kargs = Args::new()
        .val(0, args)
        .buf(1, w.down_exps.buf.all())
        .buf(2, scratch.moe_lists.all())
        .buf(3, scratch.moe_counts.all())
        .buf(4, mid_view)
        .buf(5, scratch.part.all())
        .tg_mem(tg_mem);
    if let Some(ref mr_buf) = mr {
        kargs = kargs.buf(6, mr_buf.all());
    }
    let grid = moe_mm_grid(
        N_EMBD.div_ceil(64),
        N_EXPERT,
        args.tiles_per_launch as usize,
        args.expert_major,
    );
    dispatch_moe_mm(batch, nax_down, args, &kargs, grid)?;

    if nax_tails {
        args.tiles_per_launch = 1;
        let mut tail_kargs = Args::new()
            .val(0, args)
            .buf(1, w.down_exps.buf.all())
            .buf(2, scratch.moe_lists.all())
            .buf(3, scratch.moe_counts.all())
            .buf(4, mid_view)
            .buf(5, scratch.part.all())
            .tg_mem(8192);
        if let Some(ref mr_buf) = mr {
            tail_kargs = tail_kargs.buf(6, mr_buf.all());
        }
        let tail_grid = moe_mm_grid(N_EMBD.div_ceil(64), N_EXPERT, 1, args.expert_major);
        dispatch_moe_mm(batch, nax_down_tail, args, &tail_kargs, tail_grid)?;
    }
    Ok(())
}

const fn nax_down_kernels(nax: u32, fx: bool, comp: bool) -> (&'static str, &'static str) {
    if comp {
        let main = if nax == 64 {
            "kernel_qwen4_moe_mm_down_naxc64"
        } else {
            "kernel_qwen4_moe_mm_down_naxc"
        };
        (main, "kernel_qwen4_moe_mm_down_naxc")
    } else if fx {
        let main = if nax == 64 {
            "kernel_qwen4_moe_mm_down_naxf64"
        } else {
            "kernel_qwen4_moe_mm_down_naxf"
        };
        (main, "kernel_qwen4_moe_mm_down_naxf")
    } else {
        let main = if nax == 64 {
            "kernel_qwen4_moe_mm_down_nax64"
        } else {
            "kernel_qwen4_moe_mm_down_nax"
        };
        (main, "kernel_qwen4_moe_mm_down_nax")
    }
}

/// `ds4_gpu_qwen4_moe_reduce_tensor` (`ds4_metal.m` ~49775): reduces `s.part`
/// (with the shared slot at index `N_EXPERT_USED` when `!shared_dense`, or
/// from `s.sh_out` when `shared_dense`) into `s.blk` and folds the FFN
/// hyper-connection combine into `s.r`.
fn moe_reduce(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    r: View<'_>,
    inj: View<'_>,
    t: usize,
    shared_dense: bool,
) -> Result<()> {
    let (shared_src, part_stride, shared_view) = if shared_dense {
        (2u32, N_EXPERT_USED, scratch.sh_out.all())
    } else {
        (1u32, N_EXPERT_USED + 1, scratch.part.all())
    };
    let args = MoeReduceArgs {
        n_tokens: u32::try_from(t).map_err(|_| Error::Format("moe_reduce n_tokens".into()))?,
        n_slots: u32::try_from(N_EXPERT_USED)
            .map_err(|_| Error::Format("moe_reduce n_slots".into()))?,
        dim: u32::try_from(N_EMBD).map_err(|_| Error::Format("moe_reduce dim".into()))?,
        shared_src,
        n_hc: u32::try_from(N_HC).map_err(|_| Error::Format("moe_reduce n_hc".into()))?,
        part_stride: u32::try_from(part_stride)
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
            .buf(5, r)
            .buf(6, inj)
            .buf(7, shared_view),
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
    argmax_to(
        batch,
        scratch,
        logits,
        scratch.argmax_idx.view(0, 4),
        n_vocab,
    )
}

/// Like [`argmax`], writing the winning `i32` index into `out_idx` (at least
/// 4 bytes), used for dual-row `Out::VerifyTwo` argmax.
///
/// # Errors
/// `n_vocab == 0`, `n_vocab > i32::MAX`, undersized `logits`, `out_idx`, or
/// `argmax_tmp`, or a Metal failure.
pub fn argmax_to(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    logits: View<'_>,
    out_idx: View<'_>,
    n_vocab: usize,
) -> Result<()> {
    if n_vocab == 0 || i32::try_from(n_vocab).is_err() {
        return Err(Error::Format("qwen4 argmax: bad n_vocab".into()));
    }
    if !logits.holds_f32(n_vocab) {
        return Err(Error::Format("qwen4 argmax: undersized logits".into()));
    }
    if out_idx.bytes() < 4 {
        return Err(Error::Format("qwen4 argmax: undersized out_idx".into()));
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
        .buf(3, out_idx);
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
        .buf(3, out_idx);
    batch.dispatch(
        "kernel_qwen4_argmax",
        0,
        &kargs2,
        Grid::Groups([1, 1, 1], [256, 1, 1]),
    )
}

/// Maximum `k` supported by [`topk`] (`kernel_qwen4_topk`).
pub const TOPK_MAX_K: usize = 64;

/// Two-pass GPU top-K extraction over `logits[0..n_vocab]`, writing `k`
/// `uint2(logit_bits, token_id)` pairs into `scratch.topk_out` in descending
/// logit order (ties broken by lowest index).
///
/// # Errors
/// `n_vocab == 0`, `k == 0 || k > TOPK_MAX_K`, `chunks * k > 4096`, undersized
/// buffers, or a Metal failure.
pub fn topk(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    logits: View<'_>,
    n_vocab: usize,
    k: usize,
) -> Result<()> {
    topk_to(
        batch,
        scratch,
        logits,
        scratch.topk_out.view(0, k * 8),
        n_vocab,
        k,
    )
}

/// Like [`topk`], writing `k` `uint2(logit_bits, token_id)` pairs into
/// `out_pairs` (at least `k * 8` bytes).
///
/// # Errors
/// `n_vocab == 0`, `k == 0 || k > TOPK_MAX_K`, `chunks * k > 4096`, undersized
/// buffers, or a Metal failure.
pub fn topk_to(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    logits: View<'_>,
    out_pairs: View<'_>,
    n_vocab: usize,
    k: usize,
) -> Result<()> {
    if n_vocab == 0 || i32::try_from(n_vocab).is_err() {
        return Err(Error::Format("qwen4 topk: bad n_vocab".into()));
    }
    if k == 0 || k > TOPK_MAX_K {
        return Err(Error::Format(format!(
            "qwen4 topk: k={k} outside 1..={TOPK_MAX_K}"
        )));
    }
    if !logits.holds_f32(n_vocab) {
        return Err(Error::Format("qwen4 topk: undersized logits".into()));
    }
    let chunks = n_vocab.div_ceil(4096);
    let n_partials = chunks * k;
    if n_partials > 4096 {
        return Err(Error::Format(format!(
            "qwen4 topk: partials {n_partials} exceed 4096"
        )));
    }
    if scratch.topk_tmp.len() < n_partials * 8 {
        return Err(Error::Format("qwen4 topk: undersized topk_tmp".into()));
    }
    if out_pairs.bytes() < k * 8 {
        return Err(Error::Format("qwen4 topk: undersized out_pairs".into()));
    }
    let k_u32 = u32::try_from(k).map_err(|_| Error::Format("topk k".into()))?;
    let args1 = TopkArgs {
        n: u32::try_from(n_vocab).map_err(|_| Error::Format("topk n".into()))?,
        k: k_u32,
        finish: 0,
        pad: 0,
    };
    let kargs1 = Args::new()
        .val(0, &args1)
        .buf(1, logits)
        .buf(2, scratch.topk_tmp.all())
        .buf(3, out_pairs);
    batch.dispatch(
        "kernel_qwen4_topk",
        0,
        &kargs1,
        Grid::Groups([chunks, 1, 1], [256, 1, 1]),
    )?;
    let args2 = TopkArgs {
        n: u32::try_from(n_partials).map_err(|_| Error::Format("topk partials".into()))?,
        k: k_u32,
        finish: 1,
        pad: 0,
    };
    let kargs2 = Args::new()
        .val(0, &args2)
        .buf(1, logits)
        .buf(2, scratch.topk_tmp.all())
        .buf(3, out_pairs);
    batch.dispatch(
        "kernel_qwen4_topk",
        0,
        &kargs2,
        Grid::Groups([1, 1, 1], [256, 1, 1]),
    )
}

fn env_bool(name: &str) -> Option<bool> {
    let val = std::env::var(name).ok()?;
    let s = val.trim();
    if s.is_empty() {
        return Some(true);
    }
    Some(
        !(s.eq_ignore_ascii_case("0")
            || s.eq_ignore_ascii_case("false")
            || s.eq_ignore_ascii_case("no")
            || s.eq_ignore_ascii_case("off")),
    )
}

fn env_u32(name: &str, default: u32, lo: u32, hi: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .map_or(default, |v| v.clamp(lo, hi))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::Context;
    use crate::metal::qwen4::N_VOCAB;

    #[test]
    fn metal_topk_matches_cpu_exact() {
        let ctx = Context::new().expect("Metal context");
        let scratch = Scratch::new(&ctx, 1, 64).expect("scratch");
        let mut host = vec![-20.0_f32; N_VOCAB];
        // Deterministic pseudo-random values across all 248,320 logits.
        let mut st = 0x9e37_79b9_7f4a_7c15_u64;
        for v in &mut host {
            st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let h = u16::try_from((st >> 48) & 0xffff).unwrap_or(0);
            *v = f32::from(h) / 65536.0 * 20.0 - 10.0;
        }
        // Inject ties, NaNs, and -inf across different 4096-element chunks.
        host[13] = f32::NAN;
        host[4095] = 12.5;
        host[4096] = 12.5;
        host[120_000] = 15.25;
        host[248_319] = 12.5;
        host[50_000] = f32::NEG_INFINITY;

        scratch.logits.write_f32(0, &host);

        let mut expected: Vec<(u32, f32)> = host
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                (
                    u32::try_from(i).unwrap(),
                    if v.is_nan() { f32::NEG_INFINITY } else { v },
                )
            })
            .collect();
        expected.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

        for k in [1, 2, 21, 64] {
            let mut batch = ctx.batch().expect("batch");
            topk(&mut batch, &scratch, scratch.logits.all(), N_VOCAB, k).expect("topk");
            batch.finish().expect("finish");
            let raw = scratch.topk_out.read_i32(0, k * 2);
            let got: Vec<(u32, f32)> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[a, b]| (b.cast_unsigned(), f32::from_bits(a.cast_unsigned())))
                .collect();
            assert_eq!(got, expected[..k], "mismatch at k={k}");
        }
    }
}
