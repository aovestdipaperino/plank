// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The `NemoChonk` FFN blocks on Metal: the latent `MoE` ([`block`], the
//! Metal side of [`crate::nemochonk::ffn::moe`]) and the dense `ReLU²` FFN
//! ([`dense`], [`crate::nemochonk::ffn::dense`]). Unlike the mixers, each
//! block owns its projections: it takes the FFN read (and for the `MoE` the
//! `MoE` shortcut read) and writes the block's update.
//!
//! The latent `MoE` of `t` tokens, as the CPU orders it:
//! 1. router logits `gate · routed` ([`dense::gemv`]), then
//!    `kernel_nemo_router` ([`route`]): top `n_expert_used` by
//!    `sigmoid(logit) + bias`, a tie to the lower index, weights the unbiased
//!    probabilities over their floored sum, times `expert_scale`;
//! 2. `latent = latent_down · routed` ([`dense::gemv`]);
//! 3. per (token, slot), `mid = relu_sq_clamped(up_e · latent)`
//!    (`kernel_nemo_moe_up_relu2`, `qwen4_row_dot` on the MXFP4 rows), then
//!    `part = down_e · mid` (Qwen4's `kernel_qwen4_moe_down_mxfp4_pf`, no
//!    shared slot), then `acc = Σ_s weight_s · part_s` in slot order (Qwen4's
//!    `kernel_qwen4_moe_reduce`, no shared expert, no hyper-connection);
//! 4. `normed = rms(acc) · routed_norm` ([`norm::rms_norm`]);
//! 5. `shared = down_sh · relu_sq_clamped(up_sh · x)` ([`dense::gemv`] and
//!    `kernel_nemo_relu2`);
//! 6. `out = shared + latent_up · normed` (`kernel_nemo_add`).
//!
//! Every step takes any `t` up to the scratch's capacity. The expert kernels
//! run one (token, slot) pair per threadgroup column, so a prefill re-reads
//! each expert's rows once per token that picked it: correct, not tuned.
//! Qwen4's grouped prefill kernels (`moe_build_lists`, `moe_mm_*`) are not
//! wired in (they are built for its `SwiGLU` mid); that is Task 11's.

use std::sync::Arc;

use super::norm::{self, RmsShape};
use super::weights::{DenseRes, MoeRes, MtpMoeRes};
use crate::metal::qwen4::args::{MoeArgs, MoeMmArgs, MoeReduceArgs, RowsF16Args};
use crate::metal::qwen4::dense;
use crate::metal::qwen4::weights::Res;
use crate::metal::{Args, Batch, Buffer, Context, Fc, Grid, View, pod};
use crate::nemochonk::config::{Config, Ffn};
use crate::qwen4::model::WType;
use crate::{Error, Result};

/// Floor on the summed routing weights (`ffn::route`'s, `build_moe_ffn`'s
/// clamp).
pub const WEIGHT_SUM_FLOOR: f32 = 6.103_515_6e-5;

/// Most experts and most picks `kernel_nemo_router` holds
/// (`NEMO_ROUTER_MAX_EXPERT`, `NEMO_ROUTER_MAX_K`).
pub const ROUTER_MAX_EXPERT: usize = 1024;
pub const ROUTER_MAX_K: usize = 32;

/// Threads of a router threadgroup (one per token).
const ROUTER_THREADS: usize = 256;

/// Rows per simdgroup and simdgroups per threadgroup of the per-row expert
/// kernels (`NEMO_MOE_UP_NR`; the down kernel's default `nr` is also 2).
const EXP_NR: usize = 2;
const EXP_NSG: usize = 4;

/// Above this many tokens, experts switch from the small-batch grouped GEMV
/// (`kernel_nemo_moe_up_mxfp4_grouped` / `kernel_qwen4_moe_down_mxfp4_grouped`)
/// to tiled expert GEMMs (`_nax` on Metal 4 / M5+, simdgroup `half8x8`
/// elsewhere).
const MM_MIN_TOKENS: usize = 32;

/// `nemo_router_args` (`metal/nemochonk.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct RouterArgs {
    n_tokens: u32,
    n_expert: u32,
    k: u32,
    pad0: u32,
    scale: f32,
    floor: f32,
    pad1: u32,
    pad2: u32,
}
const _: () = assert!(size_of::<RouterArgs>() == 32);
pod!(RouterArgs);

/// `nemo_moe_up_args` (`metal/nemochonk.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct UpArgs {
    n_tokens: u32,
    n_slots: u32,
    in_dim: u32,
    out_rows: u32,
    weight_type: u32,
    row_bytes: u32,
    expert_bytes: u64,
    limit: f32,
    n_total_expert: u32,
    list_cap: u32,
    pad2: u32,
}
const _: () = assert!(size_of::<UpArgs>() == 48);
pod!(UpArgs);

/// `nemo_moe_mm_up_args` (`metal/nemochonk.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct MmUpArgs {
    n_tokens: u32,
    n_slots: u32,
    n_out: u32,
    in_dim: u32,
    out_rows: u32,
    weight_type: u32,
    row_bytes: u32,
    list_cap: u32,
    expert_bytes: u64,
    n_expert: u32,
    tiles_per_launch: u32,
    tail_base: u32,
    expert_major: u32,
    limit: f32,
    pad0: u32,
}
const _: () = assert!(size_of::<MmUpArgs>() == 64);
pod!(MmUpArgs);

/// `nemo_ew_args` (`metal/nemochonk.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct EwArgs {
    n: u32,
    limit: f32,
    pad0: u32,
    pad1: u32,
}
const _: () = assert!(size_of::<EwArgs>() == 16);
pod!(EwArgs);

fn u32_of(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Format(format!("nemo ffn {what} {v}")))
}

fn need(v: &View<'_>, n: usize, what: &str) -> Result<()> {
    if v.holds_f32(n) {
        Ok(())
    } else {
        Err(Error::Format(format!(
            "nemo ffn {what}: {} bytes for {n} f32",
            v.bytes()
        )))
    }
}

/// The widest FFN of `cfg` (dense, or an expert and the shared expert).
fn max_width(cfg: &Config) -> usize {
    cfg.ffns
        .iter()
        .map(|f| match *f {
            Ffn::None => 0,
            Ffn::Dense(w) | Ffn::Moe(w) => w,
        })
        .max()
        .unwrap_or(0)
}

/// The widest routed `MoE` expert of `cfg`.
fn max_moe_width(cfg: &Config) -> usize {
    cfg.ffns
        .iter()
        .map(|f| match *f {
            Ffn::Moe(w) => w,
            Ffn::None | Ffn::Dense(_) => 0,
        })
        .max()
        .unwrap_or(0)
}

/// The intermediates of [`block`] and [`dense`], for up to `cap_tokens`
/// tokens per call. Shared-storage buffers whose pages commit as written.
#[derive(Debug)]
pub struct Scratch {
    /// `[cap][n_expert]` router logits.
    logits: Buffer,
    /// `[cap][k]` i32 expert ids and their f32 weights.
    selected: Buffer,
    weights: Buffer,
    /// `[n_expert][cap]` i32 per-expert `(token, slot)` lists and `[n_expert]` counts.
    lists: Buffer,
    counts: Buffer,
    /// `[cap][latent]`: the latent input, the routed sum, its norm.
    latent: Buffer,
    acc: Buffer,
    normed: Buffer,
    /// `[cap][k][moe_width]` expert hidden rows, `[cap][k][latent]` expert outputs.
    mid: Buffer,
    part: Buffer,
    /// `[cap][width]` the shared expert's (or the dense FFN's) hidden rows.
    hidden: Buffer,
    /// `[cap][n_embd]` the shared expert's output and the lifted routed sum.
    shared: Buffer,
    lifted: Buffer,
    cap_tokens: usize,
    width: usize,
    moe_width: usize,
}

impl Scratch {
    /// Buffers for `cfg`'s widest FFN and up to `cap_tokens` tokens per call.
    ///
    /// # Errors
    /// `cap_tokens == 0`, a router shape [`route`] refuses, or a failed
    /// allocation.
    pub fn new(ctx: &Context, cfg: &Config, cap_tokens: usize) -> Result<Self> {
        if cap_tokens == 0 {
            return Err(Error::Format("nemo ffn Scratch: cap_tokens 0".into()));
        }
        check_router(cfg.n_expert, cfg.n_expert_used)?;
        let (k, lat, e) = (cfg.n_expert_used, cfg.latent, cfg.n_embd);
        let width = max_width(cfg).max(1);
        let moe_width = max_moe_width(cfg).max(1);
        let f = |n: usize| ctx.buffer_lazy(n * 4);
        Ok(Self {
            logits: f(cap_tokens * cfg.n_expert)?,
            selected: f(cap_tokens * k)?,
            weights: f(cap_tokens * k)?,
            lists: f(cfg.n_expert * cap_tokens)?,
            counts: f(cfg.n_expert)?,
            latent: f(cap_tokens * lat.max(1))?,
            acc: f(cap_tokens * lat.max(1))?,
            normed: f(cap_tokens * lat.max(1))?,
            mid: f(cap_tokens * k * moe_width)?,
            part: f(cap_tokens * k * lat.max(1))?,
            hidden: f(cap_tokens * width)?,
            shared: f(cap_tokens * e)?,
            lifted: f(cap_tokens * e)?,
            cap_tokens,
            width,
            moe_width,
        })
    }

    /// Most tokens per call.
    #[must_use]
    pub const fn cap_tokens(&self) -> usize {
        self.cap_tokens
    }

    /// The last call's router picks, `[t][k]` i32 (for tests and probes).
    #[must_use]
    pub fn selected(&self) -> View<'_> {
        self.selected.all()
    }

    /// The last call's router weights, `[t][k]` f32.
    #[must_use]
    pub fn weights(&self) -> View<'_> {
        self.weights.all()
    }

    fn check_t(&self, t: usize) -> Result<()> {
        if t > self.cap_tokens {
            return Err(Error::Format(format!(
                "nemo ffn: t {t} past the scratch's {} tokens",
                self.cap_tokens
            )));
        }
        Ok(())
    }
}

fn check_router(n_expert: usize, k: usize) -> Result<()> {
    if n_expert == 0 || n_expert > ROUTER_MAX_EXPERT || k == 0 || k > n_expert || k > ROUTER_MAX_K {
        return Err(Error::Format(format!(
            "nemo router: {k} of {n_expert} experts (needs 1..={ROUTER_MAX_K} of at most \
             {ROUTER_MAX_EXPERT})"
        )));
    }
    Ok(())
}

/// `kernel_nemo_router`: [`crate::nemochonk::ffn::route`] for each of `t`
/// tokens. `logits` is `[t][n_expert]`, `bias` `[n_expert]`; writes
/// `selected` (`[t][k]` i32, in pick order) and `weights` (`[t][k]` f32,
/// `prob / max(Σprob, floor) * scale`).
///
/// # Errors
/// An unsupported `n_expert`/`k`, a view too small, or a failed dispatch.
#[expect(clippy::too_many_arguments, reason = "the router interface")]
pub fn route(
    batch: &mut Batch<'_>,
    logits: View<'_>,
    bias: View<'_>,
    selected: View<'_>,
    weights: View<'_>,
    n_expert: usize,
    k: usize,
    scale: f32,
    t: usize,
) -> Result<()> {
    check_router(n_expert, k)?;
    need(&logits, t * n_expert, "router logits")?;
    need(&bias, n_expert, "router bias")?;
    need(&selected, t * k, "router selected")?;
    need(&weights, t * k, "router weights")?;
    if selected.overlaps(&weights) || selected.overlaps(&logits) || weights.overlaps(&logits) {
        return Err(Error::Format(
            "nemo router: the logits, ids and weights overlap".into(),
        ));
    }
    if t == 0 {
        return Ok(());
    }
    let args = RouterArgs {
        n_tokens: u32_of(t, "t")?,
        n_expert: u32_of(n_expert, "n_expert")?,
        k: u32_of(k, "k")?,
        pad0: 0,
        scale,
        floor: WEIGHT_SUM_FLOOR,
        pad1: 0,
        pad2: 0,
    };
    batch.dispatch(
        "kernel_nemo_router",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, logits)
            .buf(2, bias)
            .buf(3, selected)
            .buf(4, weights),
        Grid::Groups([t, 1, 1], [ROUTER_THREADS, 1, 1]),
    )
}

/// In place `h = relu_sq_clamped(h, limit)` over `n` values.
fn relu2(batch: &mut Batch<'_>, h: View<'_>, n: usize, limit: f32) -> Result<()> {
    let args = EwArgs {
        n: u32_of(n, "relu2 n")?,
        limit,
        pad0: 0,
        pad1: 0,
    };
    batch.dispatch(
        "kernel_nemo_relu2",
        0,
        &Args::new().val(0, &args).buf(1, h),
        Grid::Groups([n.div_ceil(256), 1, 1], [256, 1, 1]),
    )
}

/// `out = a + b` over `n` values (`kernel_nemo_add`).
///
/// # Errors
/// When `n` overflows `u32` or Metal dispatch fails.
pub fn add(batch: &mut Batch<'_>, a: View<'_>, b: View<'_>, out: View<'_>, n: usize) -> Result<()> {
    let args = EwArgs {
        n: u32_of(n, "add n")?,
        limit: 0.0,
        pad0: 0,
        pad1: 0,
    };
    batch.dispatch(
        "kernel_nemo_add",
        0,
        &Args::new().val(0, &args).buf(1, a).buf(2, b).buf(3, out),
        Grid::Groups([n.div_ceil(256), 1, 1], [256, 1, 1]),
    )
}

/// `down(relu_sq_clamped(up · x))` for `t` tokens: `x` `[t][up.cols]`,
/// `out` `[t][down.rows]`, the hidden rows in `scratch.hidden`.
#[expect(clippy::too_many_arguments, reason = "one relu² FFN")]
fn up_down(
    batch: &mut Batch<'_>,
    cfg: &Config,
    scratch: &Scratch,
    up: &Res,
    down: &Res,
    x: View<'_>,
    out: View<'_>,
    t: usize,
) -> Result<()> {
    let wd = up.rows;
    if down.cols != wd || wd > scratch.width || up.cols != cfg.n_embd || down.rows != cfg.n_embd {
        return Err(Error::Format(format!(
            "nemo ffn up/down: up {}x{}, down {}x{}, scratch width {}",
            up.rows, up.cols, down.rows, down.cols, scratch.width
        )));
    }
    let h = scratch.hidden.f32s(0, t * wd);
    dense::gemv(batch, h, up, x, t)?;
    relu2(batch, h, t * wd, cfg.relu_clamp)?;
    dense::gemv(batch, out, down, h, t)
}

/// Checks the block's caller views: `x` (and `routed`) hold `t` rows of
/// `n_embd`, `out` too, and `out` overlaps neither input nor the scratch.
fn check_io(
    cfg: &Config,
    scratch: &Scratch,
    ins: &[View<'_>],
    out: View<'_>,
    t: usize,
) -> Result<()> {
    scratch.check_t(t)?;
    let n = t * cfg.n_embd;
    for v in ins {
        need(v, n, "input")?;
    }
    need(&out, n, "out")?;
    let out = out.f32s(0, n);
    for v in ins {
        if v.f32s(0, n).overlaps(&out) {
            return Err(Error::Format("nemo ffn: out overlaps an input".into()));
        }
    }
    for b in [&scratch.hidden, &scratch.shared, &scratch.lifted] {
        if b.all().overlaps(&out) {
            return Err(Error::Format("nemo ffn: out overlaps the scratch".into()));
        }
    }
    Ok(())
}

/// The dense `ReLU²` FFN ([`crate::nemochonk::ffn::dense`]) for `t`
/// tokens: `out = down · relu_sq_clamped(up · x)`, `x` and `out`
/// `[t][n_embd]`.
///
/// # Errors
/// `t` past the scratch, a view too small, `out` overlapping `x`, a weight
/// shape that does not match `cfg`, or a failed dispatch.
pub fn dense(
    batch: &mut Batch<'_>,
    cfg: &Config,
    scratch: &Scratch,
    ffn: &DenseRes,
    x: View<'_>,
    out: View<'_>,
    t: usize,
) -> Result<()> {
    check_io(cfg, scratch, &[x], out, t)?;
    if t == 0 {
        return Ok(());
    }
    let n = t * cfg.n_embd;
    up_down(
        batch,
        cfg,
        scratch,
        &ffn.up,
        &ffn.down,
        x.f32s(0, n),
        out.f32s(0, n),
        t,
    )
}

/// The routed experts' shape.
#[derive(Debug, Clone, Copy)]
struct ExpertShape {
    width: usize,
    up_row_bytes: usize,
    down_row_bytes: usize,
}

/// Borrowed view of the `MoE` weights common to trunk ([`MoeRes`]) and MTP
/// ([`MtpMoeRes`]) blocks.
struct MoeRef<'a> {
    gate: &'a Res,
    bias: &'a Buffer,
    latent_down: &'a Res,
    latent_up: &'a Res,
    routed_norm: &'a Buffer,
    up_exps: &'a Res,
    down_exps: &'a Res,
    up_sh: &'a Res,
    down_sh: &'a Res,
}

impl<'a> From<&'a MoeRes> for MoeRef<'a> {
    fn from(m: &'a MoeRes) -> Self {
        Self {
            gate: &m.gate,
            bias: &m.bias,
            latent_down: &m.latent_down,
            latent_up: &m.latent_up,
            routed_norm: &m.routed_norm,
            up_exps: &m.up_exps,
            down_exps: &m.down_exps,
            up_sh: &m.up_sh,
            down_sh: &m.down_sh,
        }
    }
}

impl<'a> From<&'a MtpMoeRes> for MoeRef<'a> {
    fn from(m: &'a MtpMoeRes) -> Self {
        Self {
            gate: &m.gate,
            bias: &m.bias,
            latent_down: &m.latent_down,
            latent_up: &m.latent_up,
            routed_norm: &m.routed_norm,
            up_exps: &m.up_exps,
            down_exps: &m.down_exps,
            up_sh: &m.up_sh,
            down_sh: &m.down_sh,
        }
    }
}

/// The expert matrices' shape, checked against `cfg`: MXFP4, `n_expert`
/// experts of `width` rows over the latent, widths multiples of 32.
fn expert_shape(cfg: &Config, ffn: &MoeRef<'_>) -> Result<ExpertShape> {
    let (n_exp, lat) = (cfg.n_expert, cfg.latent);
    let (up, down) = (ffn.up_exps, ffn.down_exps);
    let bad = || {
        Error::Format(format!(
            "nemo moe experts: up {:?} {}x{}, down {:?} {}x{} for {n_exp} experts of latent {lat}",
            up.ty, up.rows, up.cols, down.ty, down.rows, down.cols
        ))
    };
    if up.ty != WType::Mxfp4
        || down.ty != WType::Mxfp4
        || n_exp == 0
        || lat == 0
        || !lat.is_multiple_of(32)
        || up.cols != lat
        || !up.rows.is_multiple_of(n_exp)
        || down.rows != lat * n_exp
    {
        return Err(bad());
    }
    let width = up.rows / n_exp;
    if down.cols != width || !width.is_multiple_of(32) {
        return Err(bad());
    }
    Ok(ExpertShape {
        width,
        up_row_bytes: up.ty.row_bytes(lat),
        down_row_bytes: down.ty.row_bytes(width),
    })
}

/// Builds per-expert `(token, slot)` lists in `scratch.lists` / `scratch.counts`.
fn build_lists(batch: &mut Batch<'_>, cfg: &Config, scratch: &Scratch, t: usize) -> Result<()> {
    let args = MoeMmArgs {
        n_tokens: u32_of(t, "build_lists t")?,
        n_slots: u32_of(cfg.n_expert_used, "build_lists k")?,
        n_out: 0,
        in_dim: 0,
        out_rows: 0,
        weight_type: 0,
        row_bytes: 0,
        list_cap: u32_of(scratch.cap_tokens, "build_lists list_cap")?,
        expert_bytes: 0,
        n_expert: u32_of(cfg.n_expert, "build_lists n_expert")?,
        tiles_per_launch: 0,
        tail_base: 0,
        expert_major: 0,
    };
    batch.dispatch(
        "kernel_nemo_moe_build_lists",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, scratch.selected.f32s(0, t * cfg.n_expert_used))
            .buf(2, scratch.lists.all())
            .buf(3, scratch.counts.all()),
        Grid::Groups([1, 1, 1], [512, 1, 1]),
    )
}

/// Converts `count` floats into `Context::nax_half_buf(slot, ...)`.
fn nax_half_operand(
    batch: &mut Batch<'_>,
    slot: usize,
    src: View<'_>,
    count: usize,
) -> Result<Arc<Buffer>> {
    if count == 0 || !count.is_multiple_of(4) {
        return Err(Error::Format(
            "nemo nax_half_operand: count must be a positive multiple of 4".into(),
        ));
    }
    let dst = batch.context().nax_half_buf(slot, count * 2)?;
    batch.retain(Arc::clone(&dst));
    let n4 = u32_of(count / 4, "nax_half_operand n4")?;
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

/// Tiles launched concurrently per `(row_block, expert)`: enough to cover
/// skewed hot experts without flooding the scheduler with idle threadgroups.
fn moe_mm_tiles(t: usize, k: usize, n_expert: usize, tile_toks: usize) -> u32 {
    let avg = (t * k).div_ceil(n_expert.max(1));
    let target = (avg * 2).div_ceil(tile_toks).clamp(1, 8);
    let max_possible = t.div_ceil(tile_toks).max(1);
    u32::try_from(target.min(max_possible)).unwrap_or(8)
}

/// Dispatches an expert-grouped tiled kernel with weight-type (fc 900) and
/// tail-base (fc 905) specialisation.
fn dispatch_moe_mm(
    batch: &mut Batch<'_>,
    kernel: &str,
    weight_type: u32,
    tail_base: u32,
    kargs: &Args<'_>,
    grid: [usize; 3],
) -> Result<()> {
    let fc_type = if batch.context().is_m5() {
        weight_type
    } else {
        0
    };
    batch.dispatch_fc(
        kernel,
        &[(900, Fc::UInt(fc_type)), (905, Fc::UInt(tail_base))],
        kargs,
        Grid::Groups(grid, [128, 1, 1]),
    )
}

/// Per-token MXFP4 routed experts (`t == 1`, prefetched 4-block inner loops).
fn experts_single(
    batch: &mut Batch<'_>,
    cfg: &Config,
    scratch: &Scratch,
    ffn: &MoeRef<'_>,
    sh: ExpertShape,
    t: usize,
) -> Result<()> {
    let (lat, k, width) = (cfg.latent, cfg.n_expert_used, sh.width);
    let selected = scratch.selected.f32s(0, t * k);
    let latent = scratch.latent.f32s(0, t * lat);
    let mid = scratch.mid.f32s(0, t * k * width);
    let part = scratch.part.f32s(0, t * k * lat);
    let up = UpArgs {
        n_tokens: u32_of(t, "t")?,
        n_slots: u32_of(k, "k")?,
        in_dim: u32_of(lat, "latent")?,
        out_rows: u32_of(width, "width")?,
        weight_type: ffn.up_exps.ty.ggml_type(),
        row_bytes: u32_of(sh.up_row_bytes, "up row bytes")?,
        expert_bytes: (sh.up_row_bytes * width) as u64,
        limit: cfg.relu_clamp,
        n_total_expert: 0,
        list_cap: 0,
        pad2: 0,
    };
    batch.dispatch(
        "kernel_nemo_moe_up_relu2",
        0,
        &Args::new()
            .val(0, &up)
            .buf(1, ffn.up_exps.buf.all())
            .buf(2, selected)
            .buf(3, latent)
            .buf(4, mid),
        Grid::Groups(
            [width.div_ceil(EXP_NR * EXP_NSG), k, t],
            [32 * EXP_NSG, 1, 1],
        ),
    )?;
    let down = MoeArgs {
        n_tokens: u32_of(t, "t")?,
        n_slots: u32_of(k, "k")?,
        in_dim: u32_of(width, "width")?,
        out_rows: u32_of(lat, "latent")?,
        weight_type: ffn.down_exps.ty.ggml_type(),
        row_bytes: u32_of(sh.down_row_bytes, "down row bytes")?,
        expert_bytes: (sh.down_row_bytes * lat) as u64,
        has_shared: 0,
        shared_type: 0,
        shared_row_bytes: 0,
        n_total_expert: 0,
        list_cap: 0,
        pad0: 0,
    };
    // `sh_down` is never read without a shared slot; any valid buffer binds.
    batch.dispatch(
        "kernel_qwen4_moe_down_mxfp4_pf",
        0,
        &Args::new()
            .val(0, &down)
            .buf(1, ffn.down_exps.buf.all())
            .buf(2, selected)
            .buf(3, mid)
            .buf(4, part)
            .buf(5, ffn.down_exps.buf.all()),
        Grid::Groups([lat.div_ceil(EXP_NR * EXP_NSG), k, t], [32 * EXP_NSG, 1, 1]),
    )
}

/// Small-batch grouped MXFP4 routed experts (`2 <= t <= MM_MIN_TOKENS`, or
/// non-64-multiple shapes without NAX): bit-exact with [`experts_single`]
/// while reusing each expert's rows across up to 4 tokens per pass.
fn experts_grouped(
    batch: &mut Batch<'_>,
    cfg: &Config,
    scratch: &Scratch,
    ffn: &MoeRef<'_>,
    sh: ExpertShape,
    t: usize,
) -> Result<()> {
    let (lat, k, width) = (cfg.latent, cfg.n_expert_used, sh.width);
    let selected = scratch.selected.f32s(0, t * k);
    let latent = scratch.latent.f32s(0, t * lat);
    let mid = scratch.mid.f32s(0, t * k * width);
    let part = scratch.part.f32s(0, t * k * lat);
    let n_exp = u32_of(cfg.n_expert, "n_expert")?;
    let list_cap = u32_of(scratch.cap_tokens, "list_cap")?;
    let up = UpArgs {
        n_tokens: u32_of(t, "t")?,
        n_slots: u32_of(k, "k")?,
        in_dim: u32_of(lat, "latent")?,
        out_rows: u32_of(width, "width")?,
        weight_type: ffn.up_exps.ty.ggml_type(),
        row_bytes: u32_of(sh.up_row_bytes, "up row bytes")?,
        expert_bytes: (sh.up_row_bytes * width) as u64,
        limit: cfg.relu_clamp,
        n_total_expert: n_exp,
        list_cap,
        pad2: 0,
    };
    batch.dispatch(
        "kernel_nemo_moe_up_mxfp4_grouped",
        0,
        &Args::new()
            .val(0, &up)
            .buf(1, ffn.up_exps.buf.all())
            .buf(2, selected)
            .buf(3, latent)
            .buf(4, mid)
            .buf(5, scratch.lists.all())
            .buf(6, scratch.counts.all()),
        Grid::Groups(
            [width.div_ceil(EXP_NR * EXP_NSG), k, t],
            [32 * EXP_NSG, 1, 1],
        ),
    )?;
    let down = MoeArgs {
        n_tokens: u32_of(t, "t")?,
        n_slots: u32_of(k, "k")?,
        in_dim: u32_of(width, "width")?,
        out_rows: u32_of(lat, "latent")?,
        weight_type: ffn.down_exps.ty.ggml_type(),
        row_bytes: u32_of(sh.down_row_bytes, "down row bytes")?,
        expert_bytes: (sh.down_row_bytes * lat) as u64,
        has_shared: 0,
        shared_type: 0,
        shared_row_bytes: 0,
        n_total_expert: n_exp,
        list_cap,
        pad0: 0,
    };
    batch.dispatch(
        "kernel_qwen4_moe_down_mxfp4_grouped",
        0,
        &Args::new()
            .val(0, &down)
            .buf(1, ffn.down_exps.buf.all())
            .buf(2, selected)
            .buf(3, mid)
            .buf(4, part)
            .buf(5, scratch.lists.all())
            .buf(6, scratch.counts.all()),
        Grid::Groups([lat.div_ceil(EXP_NR * EXP_NSG), k, t], [32 * EXP_NSG, 1, 1]),
    )
}

/// Metal 4 tensor-op (NAX) grouped routed experts: `latent` -> f16,
/// `kernel_nemo_moe_mm_up_nax{,64}` writing f16 `midh` directly, then
/// Qwen4's `kernel_qwen4_moe_mm_down_nax{,64}`.
fn experts_nax(
    batch: &mut Batch<'_>,
    cfg: &Config,
    scratch: &Scratch,
    ffn: &MoeRef<'_>,
    sh: ExpertShape,
    t: usize,
) -> Result<()> {
    let (lat, k, width, n_exp) = (cfg.latent, cfg.n_expert_used, sh.width, cfg.n_expert);
    let x_half = nax_half_operand(batch, 0, scratch.latent.f32s(0, t * lat), t * lat)?;
    let mid_half = batch.context().nax_half_buf(1, t * k * width * 2)?;
    batch.retain(Arc::clone(&mid_half));

    // Average tokens per expert = t * k / n_exp; 64-token tiles (+ 32-token
    // tail) pay off once hot experts routinely exceed 32 tokens.
    let use_64 = t * k >= n_exp * 16;
    let nax: usize = if use_64 { 64 } else { 32 };
    let tiles = moe_mm_tiles(t, k, n_exp, nax);
    experts_nax_up(
        batch,
        cfg,
        scratch,
        ffn,
        sh,
        x_half.all(),
        mid_half.all(),
        t,
        use_64,
        tiles,
    )?;
    experts_nax_down(
        batch,
        cfg,
        scratch,
        ffn,
        sh,
        mid_half.all(),
        t,
        use_64,
        tiles,
    )
}

#[expect(clippy::too_many_arguments, reason = "NAX up dispatch parameters")]
fn experts_nax_up(
    batch: &mut Batch<'_>,
    cfg: &Config,
    scratch: &Scratch,
    ffn: &MoeRef<'_>,
    sh: ExpertShape,
    x_half: View<'_>,
    mid_half: View<'_>,
    t: usize,
    use_64: bool,
    tiles: u32,
) -> Result<()> {
    let (lat, k, width, n_exp) = (cfg.latent, cfg.n_expert_used, sh.width, cfg.n_expert);
    let weight_type = ffn.up_exps.ty.ggml_type();
    let expert_major = u32::from(batch.context().is_m5());
    let tail_base: u32 = if use_64 { 64 } else { 0 };
    let tg_mem = if use_64 { 16384 } else { 8192 };
    let mut up_args = MmUpArgs {
        n_tokens: u32_of(t, "t")?,
        n_slots: u32_of(k, "k")?,
        n_out: u32_of(k, "k")?,
        in_dim: u32_of(lat, "latent")?,
        out_rows: u32_of(width, "width")?,
        weight_type,
        row_bytes: u32_of(sh.up_row_bytes, "up row bytes")?,
        list_cap: u32_of(scratch.cap_tokens, "list_cap")?,
        expert_bytes: (sh.up_row_bytes * width) as u64,
        n_expert: u32_of(n_exp, "n_expert")?,
        tiles_per_launch: tiles,
        tail_base,
        expert_major,
        limit: cfg.relu_clamp,
        pad0: 0,
    };
    let kernel = if use_64 {
        "kernel_nemo_moe_mm_up_nax64"
    } else {
        "kernel_nemo_moe_mm_up_nax"
    };
    let kargs = Args::new()
        .val(0, &up_args)
        .buf(1, ffn.up_exps.buf.all())
        .buf(2, scratch.lists.all())
        .buf(3, scratch.counts.all())
        .buf(4, x_half)
        .buf(5, mid_half)
        .tg_mem(tg_mem);
    let grid = moe_mm_grid(width.div_ceil(64), n_exp, tiles as usize, expert_major);
    dispatch_moe_mm(batch, kernel, weight_type, tail_base, &kargs, grid)?;
    if use_64 {
        up_args.tiles_per_launch = 1;
        let tail_kargs = Args::new()
            .val(0, &up_args)
            .buf(1, ffn.up_exps.buf.all())
            .buf(2, scratch.lists.all())
            .buf(3, scratch.counts.all())
            .buf(4, x_half)
            .buf(5, mid_half)
            .tg_mem(8192);
        let tail_grid = moe_mm_grid(width.div_ceil(64), n_exp, 1, expert_major);
        dispatch_moe_mm(
            batch,
            "kernel_nemo_moe_mm_up_nax",
            weight_type,
            tail_base,
            &tail_kargs,
            tail_grid,
        )?;
    }
    Ok(())
}

#[expect(clippy::too_many_arguments, reason = "NAX down dispatch parameters")]
fn experts_nax_down(
    batch: &mut Batch<'_>,
    cfg: &Config,
    scratch: &Scratch,
    ffn: &MoeRef<'_>,
    sh: ExpertShape,
    mid_half: View<'_>,
    t: usize,
    use_64: bool,
    tiles: u32,
) -> Result<()> {
    let (lat, k, width, n_exp) = (cfg.latent, cfg.n_expert_used, sh.width, cfg.n_expert);
    let weight_type = ffn.down_exps.ty.ggml_type();
    let expert_major = u32::from(batch.context().is_m5());
    let tail_base: u32 = if use_64 { 64 } else { 0 };
    let tg_mem = if use_64 { 16384 } else { 8192 };
    let part = scratch.part.f32s(0, t * k * lat);
    let mut down_args = MoeMmArgs {
        n_tokens: u32_of(t, "t")?,
        n_slots: u32_of(k, "k")?,
        n_out: u32_of(k, "k")?,
        in_dim: u32_of(width, "width")?,
        out_rows: u32_of(lat, "latent")?,
        weight_type,
        row_bytes: u32_of(sh.down_row_bytes, "down row bytes")?,
        list_cap: u32_of(scratch.cap_tokens, "list_cap")?,
        expert_bytes: (sh.down_row_bytes * lat) as u64,
        n_expert: u32_of(n_exp, "n_expert")?,
        tiles_per_launch: tiles,
        tail_base,
        expert_major,
    };
    let kernel = if use_64 {
        "kernel_qwen4_moe_mm_down_nax64"
    } else {
        "kernel_qwen4_moe_mm_down_nax"
    };
    let kargs = Args::new()
        .val(0, &down_args)
        .buf(1, ffn.down_exps.buf.all())
        .buf(2, scratch.lists.all())
        .buf(3, scratch.counts.all())
        .buf(4, mid_half)
        .buf(5, part)
        .buf(6, mid_half)
        .tg_mem(tg_mem);
    let grid = moe_mm_grid(lat.div_ceil(64), n_exp, tiles as usize, expert_major);
    dispatch_moe_mm(batch, kernel, weight_type, tail_base, &kargs, grid)?;
    if use_64 {
        down_args.tiles_per_launch = 1;
        let tail_kargs = Args::new()
            .val(0, &down_args)
            .buf(1, ffn.down_exps.buf.all())
            .buf(2, scratch.lists.all())
            .buf(3, scratch.counts.all())
            .buf(4, mid_half)
            .buf(5, part)
            .buf(6, mid_half)
            .tg_mem(8192);
        let tail_grid = moe_mm_grid(lat.div_ceil(64), n_exp, 1, expert_major);
        dispatch_moe_mm(
            batch,
            "kernel_qwen4_moe_mm_down_nax",
            weight_type,
            tail_base,
            &tail_kargs,
            tail_grid,
        )?;
    }
    Ok(())
}

/// Simdgroup `half8x8` grouped routed experts (non-NAX GPUs or `TensorApi::Off`).
/// Requires `latent` and `width` to be multiples of 64 (`QWEN4_MM_KS`).
fn experts_mm_simd(
    batch: &mut Batch<'_>,
    cfg: &Config,
    scratch: &Scratch,
    ffn: &MoeRef<'_>,
    sh: ExpertShape,
    t: usize,
) -> Result<()> {
    let nt: u32 = if t * cfg.n_expert_used >= cfg.n_expert * 8 {
        4
    } else {
        2
    };
    let tiles = moe_mm_tiles(t, cfg.n_expert_used, cfg.n_expert, (nt * 8) as usize);
    experts_mm_simd_up(batch, cfg, scratch, ffn, sh, t, nt, tiles)?;
    experts_mm_simd_down(batch, cfg, scratch, ffn, sh, t, nt, tiles)
}

#[expect(
    clippy::too_many_arguments,
    reason = "simdgroup up dispatch parameters"
)]
fn experts_mm_simd_up(
    batch: &mut Batch<'_>,
    cfg: &Config,
    scratch: &Scratch,
    ffn: &MoeRef<'_>,
    sh: ExpertShape,
    t: usize,
    nt: u32,
    tiles: u32,
) -> Result<()> {
    let (lat, k, width, n_exp) = (cfg.latent, cfg.n_expert_used, sh.width, cfg.n_expert);
    let weight_type = ffn.up_exps.ty.ggml_type();
    let is_m5 = batch.context().is_m5();
    let expert_major = u32::from(is_m5);
    let tails = is_m5 && nt > 1;
    let tail_base = if tails { nt * 8 } else { 0 };
    let args = MmUpArgs {
        n_tokens: u32_of(t, "t")?,
        n_slots: u32_of(k, "k")?,
        n_out: u32_of(k, "k")?,
        in_dim: u32_of(lat, "latent")?,
        out_rows: u32_of(width, "width")?,
        weight_type,
        row_bytes: u32_of(sh.up_row_bytes, "up row bytes")?,
        list_cap: u32_of(scratch.cap_tokens, "list_cap")?,
        expert_bytes: (sh.up_row_bytes * width) as u64,
        n_expert: u32_of(n_exp, "n_expert")?,
        tiles_per_launch: tiles,
        tail_base,
        expert_major,
        limit: cfg.relu_clamp,
        pad0: 0,
    };
    let kernel = match nt {
        1 => "kernel_nemo_moe_mm_up_nt1",
        2 => "kernel_nemo_moe_mm_up_nt2",
        8 => "kernel_nemo_moe_mm_up_nt8",
        _ => "kernel_nemo_moe_mm_up",
    };
    let kargs = Args::new()
        .val(0, &args)
        .buf(1, ffn.up_exps.buf.all())
        .buf(2, scratch.lists.all())
        .buf(3, scratch.counts.all())
        .buf(4, scratch.latent.f32s(0, t * lat))
        .buf(5, scratch.mid.f32s(0, t * k * width));
    let grid = moe_mm_grid(width.div_ceil(32), n_exp, tiles as usize, expert_major);
    dispatch_moe_mm(batch, kernel, weight_type, tail_base, &kargs, grid)?;
    if tails {
        let tail_grid = [width.div_ceil(32), n_exp, 1];
        dispatch_moe_mm(
            batch,
            "kernel_nemo_moe_mm_up_nt1",
            weight_type,
            tail_base,
            &kargs,
            tail_grid,
        )?;
        if nt > 2 {
            dispatch_moe_mm(
                batch,
                "kernel_nemo_moe_mm_up_nt2",
                weight_type,
                tail_base,
                &kargs,
                tail_grid,
            )?;
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "simdgroup down dispatch parameters"
)]
fn experts_mm_simd_down(
    batch: &mut Batch<'_>,
    cfg: &Config,
    scratch: &Scratch,
    ffn: &MoeRef<'_>,
    sh: ExpertShape,
    t: usize,
    nt: u32,
    tiles: u32,
) -> Result<()> {
    let (lat, k, width, n_exp) = (cfg.latent, cfg.n_expert_used, sh.width, cfg.n_expert);
    let weight_type = ffn.down_exps.ty.ggml_type();
    let is_m5 = batch.context().is_m5();
    let expert_major = u32::from(is_m5);
    let tails = is_m5 && nt > 1;
    let tail_base = if tails { nt * 8 } else { 0 };
    let args = MoeMmArgs {
        n_tokens: u32_of(t, "t")?,
        n_slots: u32_of(k, "k")?,
        n_out: u32_of(k, "k")?,
        in_dim: u32_of(width, "width")?,
        out_rows: u32_of(lat, "latent")?,
        weight_type,
        row_bytes: u32_of(sh.down_row_bytes, "down row bytes")?,
        list_cap: u32_of(scratch.cap_tokens, "list_cap")?,
        expert_bytes: (sh.down_row_bytes * lat) as u64,
        n_expert: u32_of(n_exp, "n_expert")?,
        tiles_per_launch: tiles,
        tail_base,
        expert_major,
    };
    let kernel = match nt {
        1 => "kernel_qwen4_moe_mm_down_nt1",
        2 => "kernel_qwen4_moe_mm_down_nt2",
        8 => "kernel_qwen4_moe_mm_down_nt8",
        _ => "kernel_qwen4_moe_mm_down",
    };
    let kargs = Args::new()
        .val(0, &args)
        .buf(1, ffn.down_exps.buf.all())
        .buf(2, scratch.lists.all())
        .buf(3, scratch.counts.all())
        .buf(4, scratch.mid.f32s(0, t * k * width))
        .buf(5, scratch.part.f32s(0, t * k * lat));
    let grid = moe_mm_grid(lat.div_ceil(32), n_exp, tiles as usize, expert_major);
    dispatch_moe_mm(batch, kernel, weight_type, tail_base, &kargs, grid)?;
    if tails {
        let tail_grid = [lat.div_ceil(32), n_exp, 1];
        dispatch_moe_mm(
            batch,
            "kernel_qwen4_moe_mm_down_nt1",
            weight_type,
            tail_base,
            &kargs,
            tail_grid,
        )?;
        if nt > 2 {
            dispatch_moe_mm(
                batch,
                "kernel_qwen4_moe_mm_down_nt2",
                weight_type,
                tail_base,
                &kargs,
                tail_grid,
            )?;
        }
    }
    Ok(())
}

/// The routed experts of `t` tokens, from the scratch's latent rows and the
/// router's picks and weights into `scratch.acc`: per (token, slot)
/// `relu_sq_clamped(up_e · latent)`, then `down_e ·` that, then the weighted
/// sum in slot order.
fn experts(
    batch: &mut Batch<'_>,
    cfg: &Config,
    scratch: &Scratch,
    ffn: &MoeRef<'_>,
    sh: ExpertShape,
    t: usize,
) -> Result<()> {
    let (lat, k, width) = (cfg.latent, cfg.n_expert_used, sh.width);
    if t == 1 {
        experts_single(batch, cfg, scratch, ffn, sh, t)?;
    } else {
        build_lists(batch, cfg, scratch, t)?;
        if t > MM_MIN_TOKENS
            && batch.context().tensor_api()
            && (lat.is_multiple_of(64) || lat <= 64)
        {
            experts_nax(batch, cfg, scratch, ffn, sh, t)?;
        } else if t > MM_MIN_TOKENS && lat.is_multiple_of(64) && width.is_multiple_of(64) {
            experts_mm_simd(batch, cfg, scratch, ffn, sh, t)?;
        } else {
            experts_grouped(batch, cfg, scratch, ffn, sh, t)?;
        }
    }
    let weights = scratch.weights.f32s(0, t * k);
    let part = scratch.part.f32s(0, t * k * lat);
    let red = MoeReduceArgs {
        n_tokens: u32_of(t, "t")?,
        n_slots: u32_of(k, "k")?,
        dim: u32_of(lat, "latent")?,
        shared_src: 0,
        n_hc: 0,
        part_stride: u32_of(k, "k")?,
        pad1: 0,
        pad2: 0,
    };
    // With `shared_src = 0` and `n_hc = 0` the kernel reads neither the
    // shared gate, `R`, `inj` nor `shared`; they bind valid views all the
    // same.
    batch.dispatch(
        "kernel_qwen4_moe_reduce",
        0,
        &Args::new()
            .val(0, &red)
            .buf(1, part)
            .buf(2, weights)
            .buf(3, weights)
            .buf(4, scratch.acc.f32s(0, t * lat))
            .buf(5, scratch.lifted.all())
            .buf(6, part)
            .buf(7, part),
        Grid::Groups([lat.div_ceil(256), t, 1], [256, 1, 1]),
    )
}

/// The latent `MoE` ([`crate::nemochonk::ffn::moe`]) for `t` tokens: `x` is
/// the FFN read, `routed` the `MoE` shortcut read, both `[t][n_embd]`;
/// writes the block's update to `out` (`[t][n_embd]`). The picks and weights
/// stay in the scratch ([`Scratch::selected`], [`Scratch::weights`]).
///
/// # Errors
/// `t` past the scratch, a view too small, `out` overlapping an input or
/// the scratch, expert weights that are not MXFP4 of `cfg`'s shape, an
/// unsupported projection type, or a failed dispatch.
#[expect(clippy::too_many_arguments, reason = "the MoE block interface")]
pub fn block(
    batch: &mut Batch<'_>,
    cfg: &Config,
    scratch: &Scratch,
    ffn: &MoeRes,
    x: View<'_>,
    routed: View<'_>,
    out: View<'_>,
    t: usize,
) -> Result<()> {
    block_ref(batch, cfg, scratch, &MoeRef::from(ffn), x, routed, out, t)
}

/// As [`block`], for an MTP (`nextn`) latent `MoE` block ([`MtpMoeRes`]).
///
/// # Errors
/// As [`block`].
#[expect(clippy::too_many_arguments, reason = "the MTP MoE block interface")]
pub fn block_mtp(
    batch: &mut Batch<'_>,
    cfg: &Config,
    scratch: &Scratch,
    ffn: &MtpMoeRes,
    x: View<'_>,
    routed: View<'_>,
    out: View<'_>,
    t: usize,
) -> Result<()> {
    block_ref(batch, cfg, scratch, &MoeRef::from(ffn), x, routed, out, t)
}

#[expect(clippy::too_many_arguments, reason = "shared MoE block implementation")]
fn block_ref(
    batch: &mut Batch<'_>,
    cfg: &Config,
    scratch: &Scratch,
    ffn: &MoeRef<'_>,
    x: View<'_>,
    routed: View<'_>,
    out: View<'_>,
    t: usize,
) -> Result<()> {
    check_io(cfg, scratch, &[x, routed], out, t)?;
    let sh = expert_shape(cfg, ffn)?;
    if sh.width > scratch.moe_width {
        return Err(Error::Format(format!(
            "nemo moe: expert width {} past the scratch's {}",
            sh.width, scratch.moe_width
        )));
    }
    if t == 0 {
        return Ok(());
    }
    let (n_embd, lat, n_exp) = (cfg.n_embd, cfg.latent, cfg.n_expert);
    let x = x.f32s(0, t * n_embd);
    let routed = routed.f32s(0, t * n_embd);
    let out = out.f32s(0, t * n_embd);

    // 1. Router.
    let logits = scratch.logits.f32s(0, t * n_exp);
    dense::gemv(batch, logits, ffn.gate, routed, t)?;
    route(
        batch,
        logits,
        ffn.bias.all(),
        scratch.selected.f32s(0, t * cfg.n_expert_used),
        scratch.weights.f32s(0, t * cfg.n_expert_used),
        n_exp,
        cfg.n_expert_used,
        cfg.expert_scale,
        t,
    )?;

    // 2. Latent down; 3. the routed experts into `acc`.
    dense::gemv(
        batch,
        scratch.latent.f32s(0, t * lat),
        ffn.latent_down,
        routed,
        t,
    )?;
    experts(batch, cfg, scratch, ffn, sh, t)?;

    // 4. Routed norm.
    let normed = scratch.normed.f32s(0, t * lat);
    norm::rms_norm(
        batch,
        RmsShape {
            n: lat,
            groups: 1,
            tokens: t,
        },
        scratch.acc.f32s(0, t * lat),
        ffn.routed_norm.all(),
        normed,
        cfg.rms_eps,
    )?;

    // 5. Shared expert on the FFN read.
    let shared = scratch.shared.f32s(0, t * n_embd);
    up_down(batch, cfg, scratch, ffn.up_sh, ffn.down_sh, x, shared, t)?;

    // 6. Latent up, then shared + lifted.
    let lifted = scratch.lifted.f32s(0, t * n_embd);
    dense::gemv(batch, lifted, ffn.latent_up, normed, t)?;
    add(batch, shared, lifted, out, t * n_embd)
}
