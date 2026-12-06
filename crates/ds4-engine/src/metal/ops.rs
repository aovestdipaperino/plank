// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Host ports of the `ds4_gpu_*` functions the V4.1 decode graph calls
//! (`refs/ds4/ds4_metal.m`), for one token (`n_tok = 1`, one tensor-parallel
//! rank). Each encodes into a [`Batch`] with the C's kernel, argument struct
//! and grid; the line in `ds4_metal.m` is given per function.

use super::{Args, Batch, Grid, View, pod};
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

pod!(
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
