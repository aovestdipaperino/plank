// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Host ports of the `ds4_gpu_*` functions the V4.1 decode graph calls
//! (`refs/ds4/ds4_metal.m`), for one token (`n_tok = 1`, one tensor-parallel
//! rank). Each encodes into a [`Batch`] with the C's kernel, argument struct
//! and grid; the line in `ds4_metal.m` is given per function.

use super::{Args, Batch, Buffer, Context, Fc, Grid, View, pod};
use crate::model::ggml;
use crate::v41::{Format, frequencies};
use crate::{Error, Result};

fn bad(what: &str) -> Error {
    Error::Format(format!("Metal {what}: bad arguments"))
}

fn i32_of(v: usize) -> i32 {
    i32::try_from(v).expect("dimension fits i32")
}

fn u32_of(v: usize) -> u32 {
    u32::try_from(v).expect("dimension fits u32")
}

fn u64_of(v: usize) -> u64 {
    v as u64
}

/// `ds4_metal_args_norm` (metal/norm.metal).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct NormArgs {
    ne00: i32,
    ne00_t: i32,
    nb1: u64,
    nb2: u64,
    nb3: u64,
    eps: f32,
    nef1: [i32; 3],
    nef2: [i32; 3],
    nef3: [i32; 3],
    nbf1: [u64; 3],
    nbf2: [u64; 3],
    nbf3: [u64; 3],
}
const _: () = assert!(size_of::<NormArgs>() == 144);

/// `ds4_metal_args_mul_mv` (metal/dense.metal), with its implicit padding
/// spelled out.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct MulMvArgs {
    ne00: i32,
    ne01: i32,
    ne02: i32,
    _pad0: i32,
    nb00: u64,
    nb01: u64,
    nb02: u64,
    nb03: u64,
    ne10: i32,
    ne11: i32,
    ne12: i32,
    _pad1: i32,
    nb10: u64,
    nb11: u64,
    nb12: u64,
    nb13: u64,
    ne0: i32,
    ne1: i32,
    nr0: i32,
    r2: i16,
    r3: i16,
}
const _: () = assert!(size_of::<MulMvArgs>() == 112);

/// `ds4_metal_args_dsv4_hc_split_sinkhorn`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct HcSplitArgs {
    n_hc: i32,
    sinkhorn_iters: i32,
    n_rows: i64,
    mix_hc: i64,
    nb01: u64,
    nb1: u64,
    eps: f32,
    _pad: i32,
}
const _: () = assert!(size_of::<HcSplitArgs>() == 48);

/// `ds4_metal_args_dsv4_hc_weighted_sum`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct HcSumArgs {
    n_embd: i64,
    n_hc: i64,
    n_tokens: i64,
    nb_x0: u64,
    nb_x1: u64,
    nb_x2: u64,
    nb_w0: u64,
    nb_w1: u64,
    nb0: u64,
    nb1: u64,
}
const _: () = assert!(size_of::<HcSumArgs>() == 80);

/// `ds4_metal_args_dsv4_hc_expand`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct HcExpandArgs {
    n_embd: i64,
    n_hc: i64,
    n_tokens: i64,
    nb_block0: u64,
    nb_block1: u64,
    nb_add0: u64,
    nb_add1: u64,
    nb_res0: u64,
    nb_res1: u64,
    nb_res2: u64,
    nb_post0: u64,
    nb_post1: u64,
    nb_comb0: u64,
    nb_comb1: u64,
    nb_comb2: u64,
    nb0: u64,
    nb1: u64,
    nb2: u64,
    has_add: i32,
    _pad: i32,
}
const _: () = assert!(size_of::<HcExpandArgs>() == 152);

/// `ds4_metal_args_dsv41_rope`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct RopeArgs {
    width: u32,
    heads: u32,
    rows: u32,
    start: u32,
    inverse: u32,
    stride: u32,
    frequencies: [f32; 32],
}
const _: () = assert!(size_of::<RopeArgs>() == 152);

/// `ds4_metal_args_dsv41_engram`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct EngramArgs {
    width: u32,
    rows: u32,
    eps: f32,
    masked: u32,
}

/// `ds4_metal_args_flash_attn_ext_pad` (`metal/flash_attn.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct FaPadArgs {
    ne11: i32,
    ne_12_2: i32,
    ne_12_3: i32,
    _pad0: i32,
    nb11: u64,
    nb12: u64,
    nb13: u64,
    nb21: u64,
    nb22: u64,
    nb23: u64,
    ne31: i32,
    ne32: i32,
    ne33: i32,
    _pad1: i32,
    nb31: u64,
    nb32: u64,
    nb33: u64,
}
const _: () = assert!(size_of::<FaPadArgs>() == 104);

/// `ds4_metal_args_flash_attn_ext_vec` (`metal/flash_attn.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct FaVecArgs {
    ne01: i32,
    ne02: i32,
    ne03: i32,
    _pad0: i32,
    nb01: u64,
    nb02: u64,
    nb03: u64,
    ne11: i32,
    ne_12_2: i32,
    ne_12_3: i32,
    ns10: i32,
    nb11: u64,
    nb12: u64,
    nb13: u64,
    ns20: i32,
    _pad1: i32,
    nb21: u64,
    nb22: u64,
    nb23: u64,
    ne31: i32,
    ne32: i32,
    ne33: i32,
    _pad2: i32,
    nb31: u64,
    nb32: u64,
    nb33: u64,
    ne1: i32,
    ne2: i32,
    ne3: i32,
    scale: f32,
    max_bias: f32,
    m0: f32,
    m1: f32,
    n_head_log2: i32,
    logit_softcap: f32,
    _pad3: i32,
}
const _: () = assert!(size_of::<FaVecArgs>() == 192);

/// `ds4_metal_args_mul_mv_id` (metal/moe.metal).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct MulMvIdArgs {
    nei0: i32,
    nei1: i32,
    nbi1: u64,
    ne00: i32,
    ne01: i32,
    ne02: i32,
    _pad0: i32,
    nb00: u64,
    nb01: u64,
    nb02: u64,
    ne10: i32,
    ne11: i32,
    ne12: i32,
    ne13: i32,
    nb10: u64,
    nb11: u64,
    nb12: u64,
    ne0: i32,
    ne1: i32,
    nb1: u64,
    nr0: i32,
    tp_rank: i32,
    tp_world: i32,
    tp_addend: i32,
    tp_expert_base: i32,
    _pad1: i32,
}
const _: () = assert!(size_of::<MulMvIdArgs>() == 136);

/// `ds4_metal_args_glm_indexer_score_one` (`metal/dsv4_misc.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct IndexerScoreArgs {
    n_rows: u32,
    n_head: u32,
    head_dim: u32,
    cache_f16: u32,
    scale: f32,
}

/// `ds4_metal_args_get_rows` (`metal/get_rows.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct GetRowsArgs {
    ne00t: i32,
    ne00: i32,
    nb01: u64,
    nb02: u64,
    nb03: u64,
    ne10: i32,
    _pad0: i32,
    nb10: u64,
    nb11: u64,
    nb12: u64,
    nb1: u64,
    nb2: u64,
    nb3: u64,
}
const _: () = assert!(size_of::<GetRowsArgs>() == 88);

/// `ds4_metal_args_glu` (`metal/glu.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct GluArgs {
    ne00: i32,
    _pad0: i32,
    nb01: u64,
    ne10: i32,
    _pad1: i32,
    nb11: u64,
    ne0: i32,
    _pad2: i32,
    nb1: u64,
    i00: i32,
    i10: i32,
    alpha: f32,
    limit: f32,
}
const _: () = assert!(size_of::<GluArgs>() == 64);

/// `ds4_metal_dsv4_moe_swiglu_weight_args` (`metal/moe.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct SwigluWeightArgs {
    width: u32,
    rows: u32,
    gate_row_stride: u64,
    up_row_stride: u64,
    mid_row_stride: u64,
    weight_stride: u64,
    write_clamped: u32,
    clamp_value: f32,
}
const _: () = assert!(size_of::<SwigluWeightArgs>() == 48);

pod!(
    GluArgs,
    SwigluWeightArgs,
    FaPadArgs,
    FaVecArgs,
    MulMvIdArgs,
    IndexerScoreArgs,
    GetRowsArgs,
    NormArgs,
    MulMvArgs,
    HcSplitArgs,
    HcSumArgs,
    HcExpandArgs,
    RopeArgs,
    EngramArgs
);

/// `ds4_gpu_dsv41_quantize` (47886): in-place BF16 / FP8 / FP4 rounding of
/// `rows` rows of `width` floats.
///
/// # Errors
/// Bad shapes, or a Metal failure.
pub fn quantize(
    b: &mut Batch<'_>,
    x: View<'_>,
    width: usize,
    rows: usize,
    format: Format,
) -> Result<()> {
    let block = if format == Format::Fp4E4m3 { 16 } else { 32 };
    let count = width * rows;
    if width == 0
        || rows == 0
        || (format != Format::Bf16 && !width.is_multiple_of(block))
        || !x.holds_f32(count)
    {
        return Err(bad("quantize"));
    }
    let linear = format == Format::Bf16 && u32::try_from(count).is_ok() && x.off.is_multiple_of(16);
    if linear {
        let n = u64_of(count);
        b.dispatch(
            "kernel_dsv41_bf16_linear",
            0,
            &Args::new().val(0, &n).buf(1, x),
            Grid::Groups([count.div_ceil(1024), 1, 1], [256, 1, 1]),
        )
    } else {
        let mode = match format {
            Format::Bf16 => 0u32,
            Format::Fp8E8m0 => 1,
            Format::Fp4E8m0 => 2,
            Format::Fp4E4m3 => 3,
        };
        let args = [u32_of(width), u32_of(rows), mode];
        b.dispatch(
            "kernel_dsv41_quantize",
            0,
            &Args::new().val(0, &args).buf(1, x),
            Grid::Groups([width.div_ceil(block), rows, 1], [32, 1, 1]),
        )
    }
}

/// `ds41_bf16`: BF16 rounding of the first `count` floats.
///
/// # Errors
/// As [`quantize`].
pub fn bf16(b: &mut Batch<'_>, x: View<'_>, count: usize) -> Result<()> {
    quantize(b, x, count, 1, Format::Bf16)
}

/// `ds4_gpu_make_rms_norm_args`.
fn norm_args(n: usize, rows: usize, eps: f32) -> NormArgs {
    let row = u64_of(n * 4);
    let rows64 = u64_of(rows);
    NormArgs {
        ne00: i32_of(n),
        ne00_t: i32_of(n / 4),
        nb1: row,
        nb2: row * rows64,
        nb3: row * rows64,
        eps,
        nef1: [i32_of(rows), 1, 1],
        nef2: [1, 1, 1],
        nef3: [1, 1, 1],
        nbf1: [row, row, row],
        nbf2: [row * rows64, row, row],
        nbf3: [row * rows64, row, row],
    }
}

/// `ds4_gpu_rms_norm_threads`.
fn norm_threads(n: usize) -> usize {
    let quads = n / 4;
    let mut nth = 32;
    while nth < quads && nth < 1024 {
        nth *= 2;
    }
    nth.min(quads).max(1)
}

/// `ds4_gpu_rms_norm_plain_rows_tensor` (22163): `out = x / rms(x)` per row.
///
/// # Errors
/// Bad shapes, or a Metal failure.
pub fn rms_norm_plain(
    b: &mut Batch<'_>,
    out: View<'_>,
    x: View<'_>,
    n: usize,
    rows: usize,
    eps: f32,
) -> Result<()> {
    if n == 0
        || rows == 0
        || !n.is_multiple_of(4)
        || !x.holds_f32(n * rows)
        || !out.holds_f32(n * rows)
    {
        return Err(bad("plain RMS norm"));
    }
    let args = norm_args(n, rows, eps);
    b.dispatch(
        "kernel_rms_norm_f32_4",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, x)
            .buf(2, x)
            .buf(3, x)
            .buf(4, out)
            .tg_mem(32 * 4),
        Grid::Groups([rows, 1, 1], [norm_threads(n), 1, 1]),
    )
}

/// `ds4_gpu_rms_norm_weight_rows_tensor` (22365): `out = x / rms(x) * w`.
///
/// # Errors
/// Bad shapes, or a Metal failure.
pub fn rms_norm_weight(
    b: &mut Batch<'_>,
    out: View<'_>,
    x: View<'_>,
    weight: View<'_>,
    n: usize,
    eps: f32,
) -> Result<()> {
    if n == 0
        || !n.is_multiple_of(4)
        || !x.holds_f32(n)
        || !out.holds_f32(n)
        || !weight.holds_f32(n)
    {
        return Err(bad("weighted RMS norm"));
    }
    let args = norm_args(n, 1, eps);
    b.dispatch(
        "kernel_rms_norm_mul_f32_4",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, x)
            .buf(2, weight)
            .buf(3, x)
            .buf(4, out)
            .tg_mem(32 * 4),
        Grid::Groups([1, 1, 1], [norm_threads(n), 1, 1]),
    )
}

/// `ds41_norm` on Metal: the weighted norm, then BF16.
///
/// # Errors
/// As [`rms_norm_weight`].
pub fn norm_bf16(
    b: &mut Batch<'_>,
    out: View<'_>,
    x: View<'_>,
    weight: View<'_>,
    n: usize,
    eps: f32,
) -> Result<()> {
    rms_norm_weight(b, out, x, weight, n, eps)?;
    bf16(b, out, n)
}

/// The dense matvec args of `ds4_gpu_make_{q8_0,f16,f32}_mv_args`.
fn mv_args(in_dim: usize, out_dim: usize, elem: u64, row: u64, nr0: i32) -> MulMvArgs {
    let x_row = u64_of(in_dim * 4);
    MulMvArgs {
        ne00: i32_of(in_dim),
        ne01: i32_of(out_dim),
        ne02: 1,
        _pad0: 0,
        nb00: elem,
        nb01: row,
        nb02: row * u64_of(out_dim),
        nb03: row * u64_of(out_dim),
        ne10: i32_of(in_dim),
        ne11: 1,
        ne12: 1,
        _pad1: 0,
        nb10: 4,
        nb11: x_row,
        nb12: x_row,
        nb13: x_row,
        ne0: i32_of(out_dim),
        ne1: 1,
        nr0,
        r2: 1,
        r3: 1,
    }
}

/// `metal_graph_matmul_plain_tensor` for one token (`ds4_gpu_matmul_{f16,
/// f32,q8_0}_tensor`, 21210 / 21908 / 19324): `out[r] = w_r . x` over
/// `out_dim` rows of `in_dim` values of `ggml_type`.
///
/// The F16/F32 row grouping follows `ds4_gpu_make_plain_mv_dispatch` without
/// the M5 one-row variant, which changes the grouping of rows into
/// threadgroups but not any row's reduction.
///
/// # Errors
/// An unsupported type, bad shapes, or a Metal failure.
///
/// # Panics
/// If a dimension does not fit the kernel's 32-bit fields.
pub fn matmul(
    b: &mut Batch<'_>,
    out: View<'_>,
    weight: View<'_>,
    ggml_type: u32,
    in_dim: usize,
    out_dim: usize,
    x: View<'_>,
) -> Result<()> {
    if in_dim == 0 || out_dim == 0 || !x.holds_f32(in_dim) || !out.holds_f32(out_dim) {
        return Err(bad("matmul"));
    }
    let (name, nsg, nr0, elem, row): (&str, i16, usize, u64, usize) = match ggml_type {
        ggml::Q8_0 => {
            if !in_dim.is_multiple_of(32) {
                return Err(bad("Q8_0 matmul"));
            }
            let nsg = if out_dim > 65_536 { 8 } else { 4 };
            ("kernel_mul_mv_q8_0_f32", nsg, 2, 34, in_dim / 32 * 34)
        }
        ggml::F16 | ggml::F32 => {
            let f32w = ggml_type == ggml::F32;
            let elem = if f32w { 4 } else { 2 };
            if in_dim < 32 {
                let name = if f32w {
                    "kernel_mul_mv_f32_f32_short"
                } else {
                    "kernel_mul_mv_f16_f32_short"
                };
                (
                    name,
                    1,
                    32,
                    elem,
                    in_dim * usize::try_from(elem).expect("small"),
                )
            } else {
                let nsg = i16::try_from(in_dim.div_ceil(128).min(8)).expect("at most 8");
                let four = in_dim.is_multiple_of(4);
                let name = match (f32w, four) {
                    (true, true) => "kernel_mul_mv_f32_f32_4",
                    (true, false) => "kernel_mul_mv_f32_f32",
                    (false, true) => "kernel_mul_mv_f16_f32_4",
                    (false, false) => "kernel_mul_mv_f16_f32",
                };
                let nr0 = if !f32w && (out_dim == 512 || out_dim == 1024) && in_dim >= 4096 {
                    4
                } else {
                    2
                };
                (
                    name,
                    nsg,
                    nr0,
                    elem,
                    in_dim * usize::try_from(elem).expect("small"),
                )
            }
        }
        _ => {
            return Err(Error::Unsupported(format!(
                "Metal matmul of ggml type {ggml_type}"
            )));
        }
    };
    if weight.bytes() < row * out_dim {
        return Err(bad("matmul weight"));
    }
    let args = mv_args(in_dim, out_dim, elem, u64_of(row), i32_of(nr0));
    let mut a = Args::new()
        .val(0, &args)
        .buf(1, weight)
        .buf(2, x)
        .buf(3, out);
    if nr0 != 32 {
        a = a.tg_mem(32 * nr0 * 4);
    }
    b.dispatch(
        name,
        nsg,
        &a,
        Grid::Groups(
            [out_dim.div_ceil(nr0), 1, 1],
            [32, usize::try_from(nsg).expect("positive"), 1],
        ),
    )
}

/// `ds41_matmul`: [`matmul`], BF16-rounded when `round`.
///
/// # Errors
/// As [`matmul`].
#[expect(clippy::too_many_arguments, reason = "mirrors the C call")]
pub fn matmul_round(
    b: &mut Batch<'_>,
    out: View<'_>,
    weight: View<'_>,
    ggml_type: u32,
    in_dim: usize,
    out_dim: usize,
    x: View<'_>,
    round: bool,
) -> Result<()> {
    matmul(b, out, weight, ggml_type, in_dim, out_dim, x)?;
    if round { bf16(b, out, out_dim) } else { Ok(()) }
}

/// `ds4_gpu_hc_split_sinkhorn_tensor` (44573) for one row: `mix`
/// (`2 n_hc + n_hc^2` values) to pre, post and the Sinkhorn-normalised comb.
///
/// # Errors
/// Bad shapes, or a Metal failure.
#[expect(clippy::too_many_arguments, reason = "mirrors the C call")]
pub fn hc_split_sinkhorn(
    b: &mut Batch<'_>,
    out: View<'_>,
    mix: View<'_>,
    scale: View<'_>,
    base: View<'_>,
    n_hc: usize,
    iters: usize,
    eps: f32,
) -> Result<()> {
    let mix_hc = 2 * n_hc + n_hc * n_hc;
    if n_hc == 0
        || n_hc > 16
        || !mix.holds_f32(mix_hc)
        || !out.holds_f32(mix_hc)
        || !scale.holds_f32(3)
        || !base.holds_f32(mix_hc)
    {
        return Err(bad("HC split"));
    }
    let bytes = u64_of(mix_hc * 4);
    let args = HcSplitArgs {
        n_hc: i32_of(n_hc),
        sinkhorn_iters: i32_of(iters),
        n_rows: 1,
        mix_hc: i64::from(i32_of(mix_hc)),
        nb01: bytes,
        nb1: bytes,
        eps,
        _pad: 0,
    };
    b.dispatch(
        "kernel_dsv4_hc_split_sinkhorn",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, mix)
            .buf(2, scale)
            .buf(3, base)
            .buf(4, out),
        Grid::Groups([1, 1, 1], [1, 1, 1]),
    )
}

/// `ds4_gpu_hc_weighted_sum_strided` (44645) for one token: the `n_hc`
/// streams of `residual` collapsed with the first `n_hc` values of
/// `weights`. `split` selects the 24-float row stride of a split tensor
/// (`ds4_gpu_hc_weighted_sum_split_tensor`) rather than `n_hc` floats; with
/// one token the stride is not read.
///
/// # Errors
/// Bad shapes, or a Metal failure.
pub fn hc_weighted_sum(
    b: &mut Batch<'_>,
    out: View<'_>,
    residual: View<'_>,
    weights: View<'_>,
    n_embd: usize,
    n_hc: usize,
    split: bool,
) -> Result<()> {
    let stride = if split { 2 * n_hc + n_hc * n_hc } else { n_hc };
    if n_embd == 0
        || n_hc == 0
        || !out.holds_f32(n_embd)
        || !residual.holds_f32(n_hc * n_embd)
        || !weights.holds_f32(n_hc)
    {
        return Err(bad("HC weighted sum"));
    }
    let args = HcSumArgs {
        n_embd: i64::from(i32_of(n_embd)),
        n_hc: i64::from(i32_of(n_hc)),
        n_tokens: 1,
        nb_x0: 4,
        nb_x1: u64_of(n_embd * 4),
        nb_x2: u64_of(n_hc * n_embd * 4),
        nb_w0: 4,
        nb_w1: u64_of(stride * 4),
        nb0: 4,
        nb1: u64_of(n_embd * 4),
    };
    let nth = n_embd.min(256);
    b.dispatch(
        "kernel_dsv4_hc_weighted_sum",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, residual)
            .buf(2, weights)
            .buf(3, out),
        Grid::Groups([n_embd.div_ceil(nth), 1, 1], [nth, 1, 1]),
    )
}

/// `ds41_hc_sum`: [`hc_weighted_sum`], then BF16.
///
/// # Errors
/// As [`hc_weighted_sum`].
pub fn hc_sum(
    b: &mut Batch<'_>,
    out: View<'_>,
    residual: View<'_>,
    weights: View<'_>,
    n_embd: usize,
    n_hc: usize,
    split: bool,
) -> Result<()> {
    hc_weighted_sum(b, out, residual, weights, n_embd, n_hc, split)?;
    bf16(b, out, n_embd)
}

/// `ds4_gpu_hc_expand_split_tensor` (45942) for one token with `n_hc == 4`
/// (`kernel_dsv4_hc_expand4`): `out = block * post + comb^T residual`, post
/// and comb read from `split` at `n_hc` and `2 n_hc`.
///
/// # Errors
/// Bad shapes (or `n_hc != 4`), or a Metal failure.
pub fn hc_expand(
    b: &mut Batch<'_>,
    out: View<'_>,
    block: View<'_>,
    residual: View<'_>,
    split: View<'_>,
    n_embd: usize,
    n_hc: usize,
) -> Result<()> {
    let mix_hc = 2 * n_hc + n_hc * n_hc;
    if n_hc != 4
        || !out.holds_f32(n_hc * n_embd)
        || !block.holds_f32(n_embd)
        || !residual.holds_f32(n_hc * n_embd)
        || !split.holds_f32(mix_hc)
    {
        return Err(bad("HC expand"));
    }
    let e4 = u64_of(n_embd * 4);
    let hc4 = u64_of(n_hc * n_embd * 4);
    let args = HcExpandArgs {
        n_embd: i64::from(i32_of(n_embd)),
        n_hc: i64::from(i32_of(n_hc)),
        n_tokens: 1,
        nb_block0: 4,
        nb_block1: e4,
        nb_add0: 4,
        nb_add1: e4,
        nb_res0: 4,
        nb_res1: e4,
        nb_res2: hc4,
        nb_post0: 4,
        nb_post1: u64_of(mix_hc * 4),
        nb_comb0: 4,
        nb_comb1: u64_of(n_hc * 4),
        nb_comb2: u64_of(mix_hc * 4),
        nb0: 4,
        nb1: e4,
        nb2: hc4,
        has_add: 0,
        _pad: 0,
    };
    let nth = n_embd.min(256);
    b.dispatch(
        "kernel_dsv4_hc_expand4",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, block)
            .buf(2, residual)
            .buf(3, split.sub(n_hc * 4, split.bytes() - n_hc * 4))
            .buf(4, split.sub(2 * n_hc * 4, split.bytes() - 2 * n_hc * 4))
            .buf(5, block)
            .buf(6, out),
        Grid::Groups([n_embd.div_ceil(nth), 1, 1], [nth, 1, 1]),
    )
}

/// `ds41_hc_expand`: [`hc_expand`], then BF16 over the first `n_embd *
/// n_hc` values.
///
/// # Errors
/// As [`hc_expand`].
pub fn hc_expand_bf16(
    b: &mut Batch<'_>,
    out: View<'_>,
    block: View<'_>,
    residual: View<'_>,
    split: View<'_>,
    n_embd: usize,
    n_hc: usize,
) -> Result<()> {
    hc_expand(b, out, block, residual, split, n_embd, n_hc)?;
    bf16(b, out, n_embd * n_hc)
}

/// `ds4_gpu_dsv41_rope` (47881): rotate the last 64 values of each of
/// `heads` heads of `width` at position `pos`.
///
/// # Errors
/// Bad shapes, or a Metal failure.
pub fn rope(
    b: &mut Batch<'_>,
    x: View<'_>,
    width: usize,
    heads: usize,
    pos: u32,
    compressed: bool,
    inverse: bool,
) -> Result<()> {
    if width < 64 || heads == 0 || !x.holds_f32(width * heads) || pos >= 1_048_576 {
        return Err(bad("RoPE"));
    }
    let args = RopeArgs {
        width: u32_of(width),
        heads: u32_of(heads),
        rows: 1,
        start: pos,
        inverse: u32::from(inverse),
        stride: 1,
        frequencies: *frequencies(compressed),
    };
    b.dispatch(
        "kernel_dsv41_rope",
        0,
        &Args::new().val(0, &args).buf(1, x),
        Grid::Groups([heads, 1, 1], [32, 1, 1]),
    )
}

/// `ds4_gpu_dsv41_engram_add` (47922) for one token: gate the Engram value
/// row into each of the four streams of `residual`. `kv` holds five rows of
/// `width` (four keys, then the value).
///
/// # Errors
/// Bad shapes, or a Metal failure.
pub fn engram_add(
    b: &mut Batch<'_>,
    residual: View<'_>,
    kv: View<'_>,
    q_weight: View<'_>,
    k_weight: View<'_>,
    width: usize,
    eps: f32,
) -> Result<()> {
    if width == 0
        || !residual.holds_f32(4 * width)
        || !kv.holds_f32(5 * width)
        || !q_weight.holds_f32(4 * width)
        || !k_weight.holds_f32(4 * width)
    {
        return Err(bad("Engram add"));
    }
    let args = EngramArgs {
        width: u32_of(width),
        rows: 1,
        eps,
        masked: 0,
    };
    b.dispatch(
        "kernel_dsv41_engram_add",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, residual)
            .buf(2, kv)
            .buf(3, q_weight)
            .buf(4, k_weight)
            .buf(5, residual),
        Grid::Groups([1, 4, 1], [32, 1, 1]),
    )
}

/// `ds4_gpu_dsv41_pool2` (47988) for one row at position `pos`: at an odd
/// position, pool the pair (previous even input, this input) into `out`;
/// at an even one keep this input as the previous.
///
/// # Errors
/// Bad shapes, or a Metal failure.
#[expect(clippy::too_many_arguments, reason = "mirrors the C call")]
pub fn pool2(
    b: &mut Batch<'_>,
    out: View<'_>,
    kv: View<'_>,
    scores: View<'_>,
    previous_kv: View<'_>,
    previous_scores: View<'_>,
    width: usize,
    pos: u32,
) -> Result<()> {
    if width == 0
        || !kv.holds_f32(width)
        || !scores.holds_f32(width)
        || !previous_kv.holds_f32(width)
        || !previous_scores.holds_f32(width)
    {
        return Err(bad("pool2"));
    }
    let tail = pos & 1;
    if tail == 1 {
        if !out.holds_f32(width) {
            return Err(bad("pool2 output"));
        }
        let args = [u32_of(width), 1, 1];
        b.dispatch(
            "kernel_dsv41_pool2",
            0,
            &Args::new()
                .val(0, &args)
                .buf(1, out)
                .buf(2, kv)
                .buf(3, scores)
                .buf(4, previous_kv)
                .buf(5, previous_scores),
            Grid::Threads([width, 1, 1], [width.min(256), 1, 1]),
        )
    } else {
        b.copy(previous_kv.sub(0, width * 4), kv.sub(0, width * 4))?;
        b.copy(previous_scores.sub(0, width * 4), scores.sub(0, width * 4))
    }
}

/// `ds4_gpu_cpy_threads`.
fn cpy_threads(n: usize, max_threads: usize) -> usize {
    let mut nth = 32;
    while nth < n && nth < max_threads {
        nth *= 2;
    }
    nth.min(max_threads).min(n).max(1)
}

/// `ds4_gpu_encode_cpy_f32_f16_1d` (27258), contiguous variant: `n` floats
/// of `src` converted to halves in `dst`.
///
/// # Errors
/// Bad sizes, or a Metal failure.
pub fn copy_f32_f16(b: &mut Batch<'_>, dst: View<'_>, src: View<'_>, n: usize) -> Result<()> {
    if n == 0 || !src.holds_f32(n) || dst.bytes() < n * 2 {
        return Err(bad("f32 to f16 copy"));
    }
    let name = "kernel_cpy_contig_f32_f16_4";
    let work = n.div_ceil(4);
    let nth = cpy_threads(work, b.context().max_threads(name, &[])?);
    b.dispatch(
        name,
        0,
        &Args::new().val(0, &u32_of(n)).buf(1, src).buf(2, dst),
        Grid::Groups([work.div_ceil(nth), 1, 1], [nth, 1, 1]),
    )
}

/// Keys per split-K block of the vector flash attention (`ncpsg`).
const FA_NCPSG: usize = 32;
/// Split-K work groups per head (`nwg`, always 32 in the C).
const FA_NWG: usize = 32;
/// The attention head width the kernels are built for.
const FA_DIM: usize = 512;

/// `ds4_gpu_flash_attn_vec_nsg`.
fn fa_nsg(n_keys: usize) -> usize {
    let mut nsg = 1;
    while 2 * FA_NWG * nsg * FA_NCPSG < n_keys && nsg < 4 {
        nsg *= 2;
    }
    nsg
}

/// The scratch buffers of [`attention_heads`] (`g_flash_attn_*_buffer`),
/// sized once for up to `max_keys` keys and `n_head` heads.
#[derive(Debug)]
pub struct AttnScratch {
    kv: Buffer,
    /// All zeros: the decode attention never masks a key.
    mask: Buffer,
    pad: Buffer,
    tmp: Buffer,
    max_keys: usize,
    n_head: usize,
}

impl AttnScratch {
    /// Scratch for up to `max_keys` keys over `n_head` heads.
    ///
    /// # Errors
    /// When Metal cannot allocate the buffers.
    pub fn new(ctx: &Context, max_keys: usize, n_head: usize) -> Result<Self> {
        let row_f16 = FA_DIM * 2;
        Ok(Self {
            kv: ctx.buffer(max_keys * row_f16)?,
            mask: ctx.buffer(max_keys * 2)?,
            pad: ctx.buffer(2 * FA_NCPSG * row_f16 + FA_NCPSG * 2)?,
            tmp: ctx.buffer(n_head * FA_DIM * FA_NWG * 4 + n_head * 2 * FA_NWG * 4)?,
            max_keys,
            n_head,
        })
    }
}

/// `ds4_gpu_encode_copy_raw_ring_to_f16` (27522) then the compressed rows:
/// the keys as halves in `s.kv`, the ring's oldest row first.
fn stage_keys(
    b: &mut Batch<'_>,
    s: &AttnScratch,
    raw: View<'_>,
    n_raw: usize,
    raw_cap: usize,
    raw_start: usize,
    comp: Option<(View<'_>, usize)>,
) -> Result<()> {
    let row = FA_DIM * 4;
    let row_f16 = FA_DIM * 2;
    let tail = (raw_cap - raw_start).min(n_raw);
    let head = n_raw - tail;
    let kv = s.kv.all();
    copy_f32_f16(
        b,
        kv.sub(0, tail * row_f16),
        raw.sub(raw_start * row, tail * row),
        tail * FA_DIM,
    )?;
    if head > 0 {
        copy_f32_f16(
            b,
            kv.sub(tail * row_f16, head * row_f16),
            raw.sub(0, head * row),
            head * FA_DIM,
        )?;
    }
    if let Some((c, n)) = comp {
        copy_f32_f16(
            b,
            kv.sub(n_raw * row_f16, n * row_f16),
            c.sub(0, n * row),
            n * FA_DIM,
        )?;
    }
    Ok(())
}

/// `kernel_flash_attn_ext_pad`: the partial last block of `n_keys` keys
/// copied to the pad buffer.
fn pad_keys(b: &mut Batch<'_>, s: &AttnScratch, n_keys: usize) -> Result<()> {
    let row_f16 = FA_DIM * 2;
    let mask_bytes = u64_of(n_keys * 2);
    let rows = u64_of(n_keys * row_f16);
    let args = FaPadArgs {
        ne11: i32_of(n_keys),
        ne_12_2: 1,
        ne_12_3: 1,
        nb11: u64_of(row_f16),
        nb12: rows,
        nb13: rows,
        nb21: u64_of(row_f16),
        nb22: rows,
        nb23: rows,
        ne31: 1,
        ne32: 1,
        ne33: 1,
        nb31: mask_bytes,
        nb32: mask_bytes,
        nb33: mask_bytes,
        ..FaPadArgs::default()
    };
    let kv = s.kv.all();
    b.dispatch_fc(
        "kernel_flash_attn_ext_pad",
        &[(100, Fc::Bool(true)), (125, Fc::Int(32))],
        &Args::new()
            .val(0, &args)
            .buf(1, kv)
            .buf(2, kv)
            .buf(3, s.mask.all())
            .buf(4, s.pad.all()),
        Grid::Groups([FA_NCPSG, 1, 1], [32, 1, 1]),
    )
}

/// `ds4_gpu_attention_decode_heads_tensor` (31040) without a compressed-row
/// mask: sink attention of `n_head` heads of `q` over the `n_raw` newest
/// rows of the raw ring `raw` (`raw_cap` rows, oldest at `raw_start`)
/// followed by the `n_comp` rows of `comp`. Both encoders it picks from
/// (`ds4_gpu_encode_flash_attention_raw_heads`, 27805, and `_gathered_heads`,
/// 29383) stage the keys as halves and run `kernel_flash_attn_ext_vec_f16_
/// dk512_dv512` with its reduce; this follows their portable branch (the
/// M3/M5 fused staging and packed reduce compute the same values).
///
/// # Errors
/// Bad shapes, or a Metal failure.
#[expect(clippy::too_many_arguments, reason = "mirrors the C call")]
pub fn attention_heads(
    b: &mut Batch<'_>,
    s: &AttnScratch,
    heads: View<'_>,
    sinks: View<'_>,
    q: View<'_>,
    raw: View<'_>,
    n_raw: usize,
    raw_cap: usize,
    raw_start: usize,
    comp: Option<(View<'_>, usize)>,
    n_head: usize,
) -> Result<()> {
    let n_comp = comp.map_or(0, |(_, n)| n);
    let n_keys = n_raw + n_comp;
    if n_raw == 0
        || raw_cap < n_raw
        || raw_start >= raw_cap
        || n_keys > s.max_keys
        || n_head == 0
        || n_head > s.n_head
        || !q.holds_f32(n_head * FA_DIM)
        || !heads.holds_f32(n_head * FA_DIM)
        || !raw.holds_f32(raw_cap * FA_DIM)
        || !sinks.holds_f32(n_head)
        || comp.is_some_and(|(c, n)| n == 0 || !c.holds_f32(n * FA_DIM))
    {
        return Err(bad("attention heads"));
    }
    stage_keys(b, s, raw, n_raw, raw_cap, raw_start, comp)?;
    let row = FA_DIM * 4;
    let row_f16 = FA_DIM * 2;
    let mask_bytes = u64_of(n_keys * 2);
    let rows = u64_of(n_keys * row_f16);
    let has_kvpad = !n_keys.is_multiple_of(FA_NCPSG);
    if has_kvpad {
        pad_keys(b, s, n_keys)?;
    }
    let kv = s.kv.all();
    let nsg = fa_nsg(n_keys);
    let q_row = u64_of(row);
    let args = FaVecArgs {
        ne01: 1,
        ne02: i32_of(n_head),
        ne03: 1,
        nb01: u64_of(n_head) * q_row,
        nb02: q_row,
        nb03: u64_of(n_head) * q_row,
        ne11: i32_of(n_keys),
        ne_12_2: 1,
        ne_12_3: 1,
        ns10: i32_of(FA_DIM),
        nb11: u64_of(row_f16),
        nb12: rows,
        nb13: rows,
        ns20: i32_of(FA_DIM),
        nb21: u64_of(row_f16),
        nb22: rows,
        nb23: rows,
        ne31: 1,
        ne32: 1,
        ne33: 1,
        nb31: mask_bytes,
        nb32: mask_bytes,
        nb33: mask_bytes,
        ne1: i32_of(n_head),
        ne2: 1,
        ne3: 1,
        scale: 1.0 / 512.0f32.sqrt(),
        ..FaVecArgs::default()
    };
    let dim = i32_of(FA_DIM);
    let consts = [
        (400, Fc::Bool(true)),
        (401, Fc::Bool(true)),
        (402, Fc::Bool(false)),
        (403, Fc::Bool(false)),
        (404, Fc::Bool(has_kvpad)),
        (405, Fc::Bool(false)),
        (420, Fc::Int(dim)),
        (421, Fc::Int(dim)),
        (422, Fc::Int(i32_of(nsg))),
        (423, Fc::Int(i32_of(FA_NWG))),
    ];
    // (align128(dk) + 4 ncpsg + 2 align128(dv)) halves per simdgroup.
    let shared = ((FA_DIM + 4 * FA_NCPSG + 2 * FA_DIM) * nsg * 2).next_multiple_of(16);
    b.dispatch_fc(
        "kernel_flash_attn_ext_vec_f16_dk512_dv512",
        &consts,
        &Args::new()
            .val(0, &args)
            .buf(1, q)
            .buf(2, kv)
            .buf(3, kv)
            .buf(4, s.mask.all())
            .buf(5, sinks)
            .buf(6, s.pad.all())
            .buf(7, s.tmp.all())
            .tg_mem(shared),
        Grid::Groups([1, n_head, FA_NWG], [32, nsg, 1]),
    )?;
    b.dispatch_fc(
        "kernel_flash_attn_ext_vec_reduce",
        &[(500, Fc::Int(dim)), (501, Fc::Int(i32_of(FA_NWG)))],
        &Args::new()
            .val(0, &i32_of(n_head))
            .buf(1, s.tmp.all())
            .buf(2, heads),
        Grid::Groups([n_head, 1, 1], [32 * FA_NWG, 1, 1]),
    )
}

/// `ds4_gpu_attention_output_low_q8_tensor` (26939): each of `n_groups`
/// groups of `group_dim` head values projected to `rank` values by its own
/// `Q8_0` rows of `out_a` (`kernel_dsv4_attn_out_low_q8_0_f32`).
///
/// # Errors
/// Bad shapes, or a Metal failure.
pub fn attention_output_low(
    b: &mut Batch<'_>,
    low: View<'_>,
    out_a: View<'_>,
    heads: View<'_>,
    group_dim: usize,
    rank: usize,
    n_groups: usize,
) -> Result<()> {
    let row = group_dim / 32 * 34;
    if group_dim == 0
        || !group_dim.is_multiple_of(32)
        || rank == 0
        || n_groups == 0
        || out_a.bytes() < n_groups * rank * row
        || !heads.holds_f32(n_groups * group_dim)
        || !low.holds_f32(n_groups * rank)
    {
        return Err(bad("attention output low"));
    }
    let nr0 = 2;
    let args = MulMvIdArgs {
        nei0: i32_of(n_groups),
        nei1: 1,
        nbi1: 0,
        ne00: i32_of(group_dim),
        ne01: i32_of(rank),
        ne02: i32_of(n_groups),
        nb00: 34,
        nb01: u64_of(row),
        nb02: u64_of(rank * row),
        ne10: i32_of(group_dim),
        ne11: i32_of(n_groups),
        ne12: 1,
        ne13: 1,
        nb10: 4,
        nb11: u64_of(group_dim * 4),
        nb12: u64_of(n_groups * group_dim * 4),
        ne0: i32_of(rank),
        ne1: i32_of(n_groups),
        nb1: u64_of(rank * 4),
        nr0: i32_of(nr0),
        ..MulMvIdArgs::default()
    };
    b.dispatch(
        "kernel_dsv4_attn_out_low_q8_0_f32",
        4,
        &Args::new()
            .val(0, &args)
            .buf(1, out_a)
            .buf(2, heads)
            .buf(3, low)
            .tg_mem(32 * 2 * 4),
        Grid::Groups([rank.div_ceil(nr0), 1, n_groups], [32, 4, 1]),
    )
}

/// `ds4_gpu_glm_indexer_score_one_tensor` (36025) for 32 heads of 128 with
/// an f32 key cache: `scores[r] = sum_h max(q_h . k_r * scale, 0) * w_h`.
///
/// # Errors
/// Bad shapes, or a Metal failure.
pub fn indexer_scores(
    b: &mut Batch<'_>,
    scores: View<'_>,
    q: View<'_>,
    weights: View<'_>,
    keys: View<'_>,
    n_rows: usize,
    scale: f32,
) -> Result<()> {
    let (n_head, head_dim) = (32, 128);
    if n_rows == 0
        || !scores.holds_f32(n_rows)
        || !q.holds_f32(n_head * head_dim)
        || !weights.holds_f32(n_head)
        || !keys.holds_f32(n_rows * head_dim)
    {
        return Err(bad("indexer scores"));
    }
    let args = IndexerScoreArgs {
        n_rows: u32_of(n_rows),
        n_head: u32_of(n_head),
        head_dim: u32_of(head_dim),
        cache_f16: 0,
        scale,
    };
    b.dispatch(
        "kernel_glm_indexer_score_one_direct",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, q)
            .buf(2, weights)
            .buf(3, keys)
            .buf(4, scores)
            .tg_mem((128 + 4) * 4),
        Grid::Groups([n_rows, 1, 1], [32, 4, 1]),
    )
}

/// `ds4_gpu_dsv41_gather_kv` (48082): `out[i] = source[ids[i]]` for
/// `selected` rows of 512 floats (`kernel_get_rows_f32`).
///
/// # Errors
/// Bad shapes, or a Metal failure.
pub fn gather_rows(
    b: &mut Batch<'_>,
    out: View<'_>,
    source: View<'_>,
    ids: View<'_>,
    source_rows: usize,
    selected: usize,
) -> Result<()> {
    if source_rows == 0
        || selected == 0
        || selected > 512
        || selected > source_rows
        || !source.holds_f32(source_rows * FA_DIM)
        || !out.holds_f32(selected * FA_DIM)
        || ids.bytes() < selected * 4
    {
        return Err(bad("KV gather"));
    }
    let row = u64_of(FA_DIM * 4);
    let ids_row = u64_of(selected * 4);
    let args = GetRowsArgs {
        ne00t: i32_of(FA_DIM),
        ne00: i32_of(FA_DIM),
        nb01: row,
        nb02: u64_of(source_rows) * row,
        nb03: u64_of(source_rows) * row,
        ne10: i32_of(selected),
        _pad0: 0,
        nb10: 4,
        nb11: ids_row,
        nb12: ids_row,
        nb1: row,
        nb2: u64_of(selected) * row,
        nb3: u64_of(selected) * row,
    };
    b.dispatch(
        "kernel_get_rows_f32",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, source)
            .buf(2, ids)
            .buf(3, out),
        Grid::Groups([2 * selected, 1, 1], [256, 1, 1]),
    )
}

/// `ds4_gpu_swiglu_tensor` (31162): `out = silu(min(gate, c)) *
/// clamp(up, -c, c) * weight` over `n` values (`kernel_swiglu_flat_f32`).
///
/// # Errors
/// Bad sizes, or a Metal failure.
pub fn swiglu(
    b: &mut Batch<'_>,
    out: View<'_>,
    gate: View<'_>,
    up: View<'_>,
    n: usize,
    clamp: f32,
    weight: f32,
) -> Result<()> {
    if n == 0 || !out.holds_f32(n) || !gate.holds_f32(n) || !up.holds_f32(n) {
        return Err(bad("SwiGLU"));
    }
    let row = u64_of(n * 4);
    let args = GluArgs {
        ne00: i32_of(n),
        nb01: row,
        ne10: i32_of(n),
        nb11: row,
        ne0: i32_of(n),
        nb1: row,
        alpha: weight,
        limit: clamp,
        ..GluArgs::default()
    };
    let name = "kernel_swiglu_flat_f32";
    let nth = b.context().max_threads(name, &[])?.min(256).min(n).max(1);
    b.dispatch(
        name,
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, gate)
            .buf(2, up)
            .buf(3, out),
        Grid::Groups([n.div_ceil(nth), 1, 1], [nth, 1, 1]),
    )
}

/// `ds4_gpu_add_tensor` (31224): `out = a + b` over `n` values
/// (`kernel_add2_f32`).
///
/// # Errors
/// Bad sizes, or a Metal failure.
pub fn add(b: &mut Batch<'_>, out: View<'_>, x: View<'_>, y: View<'_>, n: usize) -> Result<()> {
    if n == 0 || !out.holds_f32(n) || !x.holds_f32(n) || !y.holds_f32(n) {
        return Err(bad("add"));
    }
    let name = "kernel_add2_f32";
    let nth = b.context().max_threads(name, &[])?.min(256).min(n);
    b.dispatch(
        name,
        0,
        &Args::new()
            .val(0, &u32_of(n))
            .buf(1, x)
            .buf(2, y)
            .buf(3, out),
        Grid::Groups([n.div_ceil(nth), 1, 1], [nth, 1, 1]),
    )
}

/// The routed-expert geometry of one call: `slots` experts of
/// `slot_bytes` each in the bound buffers, `ids` naming the slot of each of
/// the `n_used` selected experts.
#[derive(Debug, Clone, Copy)]
pub struct Routed {
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_used: usize,
    pub slots: usize,
    pub slot_bytes: usize,
}

/// `ds4_gpu_make_mul_mv_id_args`.
#[expect(clippy::too_many_arguments, reason = "mirrors the C helper")]
fn mv_id_args(
    cols: usize,
    rows: usize,
    experts: usize,
    row_bytes: usize,
    expert_bytes: usize,
    src1_rows: usize,
    selected: usize,
    nr0: usize,
) -> MulMvIdArgs {
    let src1_row = u64_of(cols * 4);
    let blocks = cols / 256;
    MulMvIdArgs {
        nei0: i32_of(selected),
        nei1: 1,
        nbi1: u64_of(selected * 4),
        ne00: i32_of(cols),
        ne01: i32_of(rows),
        ne02: i32_of(experts),
        nb00: u64_of(row_bytes.checked_div(blocks).unwrap_or(1)),
        nb01: u64_of(row_bytes),
        nb02: u64_of(expert_bytes),
        ne10: i32_of(cols),
        ne11: i32_of(src1_rows),
        ne12: 1,
        ne13: 1,
        nb10: 4,
        nb11: src1_row,
        nb12: u64_of(src1_rows) * src1_row,
        ne0: i32_of(rows),
        ne1: i32_of(selected),
        nb1: u64_of(rows * 4),
        nr0: i32_of(nr0),
        ..MulMvIdArgs::default()
    }
}

/// `nr0` and `nsg` of the `IQ2_XXS` / `Q2_K` routed matvecs
/// (`ds4_gpu_routed_mv_nr0`, and the nsg of `moe_mv_id_constants`).
const ROUTED_NR0: usize = 4;
const ROUTED_NSG: usize = 2;

/// `ds4_gpu_routed_moe_one_tensor` (40437) on its resident fused branch for
/// `IQ2_XXS` gate/up and `Q2_K` down experts: the IQ2 pair-SwiGLU kernel
/// (`kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32`) writes each selected
/// expert's weighted `SwiGLU` row, then
/// `kernel_mul_mv_id_q2_K_sum6_f32` projects and sums all of them into
/// `out`. `gate`, `up` and `down` view the same slots at their role's
/// offset, so an id is a slot index rather than an expert number.
///
/// # Errors
/// Bad shapes, or a Metal failure.
///
/// # Panics
/// If a dimension does not fit the kernels' 32-bit fields.
#[expect(clippy::too_many_arguments, reason = "mirrors the C call")]
pub fn routed_experts(
    b: &mut Batch<'_>,
    r: Routed,
    out: View<'_>,
    gate_out: View<'_>,
    up_out: View<'_>,
    mid: View<'_>,
    gate: View<'_>,
    up: View<'_>,
    down: View<'_>,
    x: View<'_>,
    ids: View<'_>,
    weights: View<'_>,
    clamp: f32,
) -> Result<()> {
    let gate_row = r.n_embd / 256 * 66;
    let down_row = r.n_ff / 256 * 84;
    let pairs = r.n_used * r.n_ff;
    let span = (r.slots - 1) * r.slot_bytes;
    if r.n_used == 0
        || r.n_used > 8
        || r.slots == 0
        || !r.n_embd.is_multiple_of(256)
        || !r.n_ff.is_multiple_of(256)
        || gate.bytes() < span + r.n_ff * gate_row
        || up.bytes() < span + r.n_ff * gate_row
        || down.bytes() < span + r.n_embd * down_row
        || !x.holds_f32(r.n_embd)
        || !out.holds_f32(r.n_embd)
        || !gate_out.holds_f32(pairs)
        || !up_out.holds_f32(pairs)
        || !mid.holds_f32(pairs)
        || ids.bytes() < r.n_used * 4
        || !weights.holds_f32(r.n_used)
    {
        return Err(bad("routed experts"));
    }
    let gate_args = mv_id_args(
        r.n_embd,
        r.n_ff,
        r.slots,
        gate_row,
        r.slot_bytes,
        1,
        r.n_used,
        ROUTED_NR0,
    );
    let ff_row = u64_of(r.n_ff * 4);
    let act = SwigluWeightArgs {
        width: u32_of(r.n_ff),
        rows: u32_of(r.n_used),
        gate_row_stride: ff_row,
        up_row_stride: ff_row,
        mid_row_stride: ff_row,
        weight_stride: 4,
        write_clamped: 0,
        clamp_value: clamp,
    };
    let nsg = i16::try_from(ROUTED_NSG).expect("small");
    let rows_per_group = ROUTED_NR0 * ROUTED_NSG;
    b.dispatch(
        "kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32",
        nsg,
        &Args::new()
            .val(0, &gate_args)
            .val(1, &act)
            .buf(2, gate)
            .buf(3, up)
            .buf(4, x)
            .buf(5, gate_out)
            .buf(6, up_out)
            .buf(7, mid)
            .buf(8, ids)
            .buf(9, weights)
            .tg_mem(256 * 8 + 128),
        Grid::Groups(
            [r.n_ff.div_ceil(rows_per_group), 1, r.n_used],
            [32, ROUTED_NSG, 1],
        ),
    )?;
    let down_args = mv_id_args(
        r.n_ff,
        r.n_embd,
        r.slots,
        down_row,
        r.slot_bytes,
        r.n_used,
        r.n_used,
        ROUTED_NR0,
    );
    b.dispatch(
        "kernel_mul_mv_id_q2_K_sum6_f32",
        nsg,
        &Args::new()
            .val(0, &down_args)
            .buf(1, down)
            .buf(2, mid)
            .buf(3, out)
            .buf(4, ids)
            .buf(5, out),
        Grid::Groups(
            [r.n_embd.div_ceil(rows_per_group), 1, 1],
            [32, ROUTED_NSG, 1],
        ),
    )
}
