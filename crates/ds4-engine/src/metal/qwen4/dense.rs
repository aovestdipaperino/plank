// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Dense matrix-vector projections for Qwen4 at T = 1 and T = 2:
//! - [`gemv`]: ports `qwen4_gemv_rows` (`ds4.c` ~59319), dispatching `Q8_0`,
//!   `F16` and `F32` through `metal::ops::matmul` at T = 1 and `mul_mv_ext`
//!   at T = 2 (`ds4_metal.m` ~19436, ~21106, ~22011), and `BF16` through
//!   [`multi_gemv`].
//! - [`multi_gemv`]: ports `ds4_gpu_qwen4_multi_gemv_tensor` (`ds4_metal.m`
//!   ~50266), projecting up to 4 matrices off one input in one dispatch.

use super::args::{MulMvExtArgs, MultiGemvArgs};
use super::weights::Res;
use crate::metal::{Args, Batch, Fc, Grid, View, ops};
use crate::qwen4::model::WType;
use crate::{Error, Result};

/// `ds4_gpu_mv_ext_nsg` (`ds4_metal.m` ~5565): default 2 simdgroups per
/// threadgroup.
const fn mv_ext_nsg() -> i16 {
    2
}

/// `ds4_gpu_mv_ext_nxpsg` (`ds4_metal.m` ~5569): lanes along `in_dim` per
/// simdgroup.
const fn mv_ext_nxpsg(in_dim: usize, n_tok: usize) -> i16 {
    if in_dim.is_multiple_of(256) && n_tok < 3 {
        16
    } else if in_dim.is_multiple_of(128) {
        8
    } else {
        4
    }
}

/// `ds4_gpu_mv_ext_r1ptg` (`ds4_metal.m` ~5575): token rows per threadgroup.
const fn mv_ext_r1ptg(n_tok: usize) -> i16 {
    match n_tok {
        2 => 2,
        3 | 6 => 3,
        4 | 7 | 8 => 4,
        5 => 5,
        _ if n_tok > 8 => 4,
        _ => 0,
    }
}

/// `ds4_gpu_mv_ext_name` (`ds4_metal.m` ~5588) and `ds4_gpu_mv_ext_f32_name`
/// (`ds4_metal.m` ~5608).
const fn mv_ext_name(ty: WType, r1ptg: i16) -> Option<&'static str> {
    match (ty, r1ptg) {
        (WType::Q8_0, 2) => Some("kernel_mul_mv_ext_q8_0_f32_r1_2"),
        (WType::Q8_0, 3) => Some("kernel_mul_mv_ext_q8_0_f32_r1_3"),
        (WType::Q8_0, 4) => Some("kernel_mul_mv_ext_q8_0_f32_r1_4"),
        (WType::Q8_0, 5) => Some("kernel_mul_mv_ext_q8_0_f32_r1_5"),
        (WType::F16, 2) => Some("kernel_mul_mv_ext_f16_f32_r1_2"),
        (WType::F16, 3) => Some("kernel_mul_mv_ext_f16_f32_r1_3"),
        (WType::F16, 4) => Some("kernel_mul_mv_ext_f16_f32_r1_4"),
        (WType::F16, 5) => Some("kernel_mul_mv_ext_f16_f32_r1_5"),
        (WType::F32, 2) => Some("kernel_mul_mv_ext_f32_f32_r1_2"),
        (WType::F32, 3) => Some("kernel_mul_mv_ext_f32_f32_r1_3"),
        (WType::F32, 4) => Some("kernel_mul_mv_ext_f32_f32_r1_4"),
        (WType::F32, 5) => Some("kernel_mul_mv_ext_f32_f32_r1_5"),
        _ => None,
    }
}

/// `ds4_gpu_make_mv_ext_args` (`ds4_metal.m` ~5525).
fn make_mv_ext_args(
    in_dim: usize,
    out_dim: usize,
    n_tok: usize,
    elem_bytes: u64,
    row_bytes: u64,
) -> Result<MulMvExtArgs> {
    let ne00 = i32::try_from(in_dim).map_err(|_| Error::Format("mul_mv_ext in_dim".into()))?;
    let ne01 = i32::try_from(out_dim).map_err(|_| Error::Format("mul_mv_ext out_dim".into()))?;
    let ne11 = i32::try_from(n_tok).map_err(|_| Error::Format("mul_mv_ext n_tok".into()))?;
    let w_plane = row_bytes * out_dim as u64;
    let x_row = (in_dim * 4) as u64;
    let x_plane = x_row * n_tok as u64;
    Ok(MulMvExtArgs {
        ne00,
        ne01,
        ne02: 1,
        pad0: 0,
        nb00: elem_bytes,
        nb01: row_bytes,
        nb02: w_plane,
        nb03: w_plane,
        ne10: ne00,
        ne11,
        ne12: 1,
        pad1: 0,
        nb10: 4,
        nb11: x_row,
        nb12: x_plane,
        nb13: x_plane,
        ne0: ne01,
        ne1: ne11,
        r2: 1,
        r3: 1,
        pad2: 0,
    })
}

/// `qwen4_gemv_rows` (`ds4.c` ~59319) at T = 1 and T = 2:
/// - `Q8_0`: `kernel_mul_mv_q8_0_f32` (T = 1, nsg 8 when `out_dim > 65536`
///   else 4) or `mul_mv_ext` (T = 2).
/// - `F16` / `F32`: `metal::ops::matmul` (T = 1) or `mul_mv_ext` (T = 2).
/// - `BF16`: [`multi_gemv`] with one output.
///
/// # Errors
/// `n_tok` outside `1..=2`, `WType::Q4K`, undersized views, an unaligned
/// `in_dim`, or a Metal failure.
pub fn gemv(b: &mut Batch<'_>, out: View<'_>, w: &Res, x: View<'_>, n_tok: usize) -> Result<()> {
    if n_tok == 0 || n_tok > 2 {
        return Err(Error::Unsupported(format!(
            "qwen4::dense::gemv only supports T in 1..=2 (got {n_tok})"
        )));
    }
    if w.cols == 0 || w.rows == 0 || !x.holds_f32(n_tok * w.cols) || !out.holds_f32(n_tok * w.rows)
    {
        return Err(Error::Format("qwen4 gemv: bad arguments".into()));
    }
    match w.ty {
        WType::Bf16 => multi_gemv(b, x, n_tok, &[(out, w)]),
        WType::Q8_0 | WType::F16 | WType::F32 if n_tok == 1 => {
            ops::matmul(b, out, w.buf.all(), w.ty.ggml_type(), w.cols, w.rows, x)
        }
        WType::Q8_0 | WType::F16 | WType::F32 => {
            if !w.cols.is_multiple_of(128) {
                return Err(Error::Unsupported(format!(
                    "qwen4 mul_mv_ext requires in_dim % 128 == 0 (got {})",
                    w.cols
                )));
            }
            let nsg = mv_ext_nsg();
            let nxpsg = mv_ext_nxpsg(w.cols, n_tok);
            let r1ptg = mv_ext_r1ptg(n_tok);
            let fn_name = mv_ext_name(w.ty, r1ptg)
                .ok_or_else(|| Error::Unsupported("qwen4 mul_mv_ext kernel".into()))?;
            let rows_per_sg = 32 / nxpsg;
            let r0ptg = usize::try_from(rows_per_sg * nsg)
                .map_err(|_| Error::Format("qwen4 mul_mv_ext r0ptg".into()))?;
            let r1 =
                usize::try_from(r1ptg).map_err(|_| Error::Format("qwen4 mul_mv_ext r1".into()))?;
            let nsg_u =
                usize::try_from(nsg).map_err(|_| Error::Format("qwen4 mul_mv_ext nsg".into()))?;
            let elem_bytes = match w.ty {
                WType::Q8_0 => 34u64,
                WType::F16 => 2u64,
                WType::F32 => 4u64,
                WType::Bf16 | WType::Q4K => unreachable!(),
            };
            let row_bytes = w.ty.row_bytes(w.cols) as u64;
            let args = make_mv_ext_args(w.cols, w.rows, n_tok, elem_bytes, row_bytes)?;
            b.dispatch_fc(
                fn_name,
                &[(600, Fc::Short(nsg)), (601, Fc::Short(nxpsg))],
                &Args::new()
                    .val(0, &args)
                    .buf(1, w.buf.all())
                    .buf(2, x)
                    .buf(3, out),
                Grid::Groups(
                    [w.rows.div_ceil(r0ptg), n_tok.div_ceil(r1), 1],
                    [32, nsg_u, 1],
                ),
            )
        }
        WType::Q4K => Err(Error::Unsupported(
            "qwen4 dense gemv does not support Q4_K weights".into(),
        )),
    }
}

/// `ds4_gpu_qwen4_multi_gemv_tensor` (`ds4_metal.m` ~50266): up to 4
/// projections of the same input `x` (`[n_tok][in_dim]`) in one dispatch of
/// `kernel_qwen4_multi_gemv`.
///
/// # Errors
/// Empty or > 4 outputs, mismatched `in_dim` (or not a multiple of 32),
/// undersized views, or a Metal failure.
pub fn multi_gemv(
    b: &mut Batch<'_>,
    x: View<'_>,
    n_tok: usize,
    outs: &[(View<'_>, &Res)],
) -> Result<()> {
    if n_tok == 0 || outs.is_empty() || outs.len() > 4 {
        return Err(Error::Format("qwen4 multi_gemv: bad output count".into()));
    }
    let in_dim = outs[0].1.cols;
    if in_dim == 0 || !in_dim.is_multiple_of(32) || !x.holds_f32(n_tok * in_dim) {
        return Err(Error::Format("qwen4 multi_gemv: bad input".into()));
    }
    let mut out_rows = [0u32; 4];
    let mut types = [0u32; 4];
    let mut row_bytes = [0u32; 4];
    let mut total = 0usize;
    for (i, (out, w)) in outs.iter().enumerate() {
        if w.cols != in_dim || w.rows == 0 || !out.holds_f32(n_tok * w.rows) {
            return Err(Error::Format("qwen4 multi_gemv: bad output view".into()));
        }
        let rb = w.ty.row_bytes(in_dim);
        if rb == 0 || w.buf.len() < rb * w.rows {
            return Err(Error::Format("qwen4 multi_gemv: bad weight buffer".into()));
        }
        out_rows[i] =
            u32::try_from(w.rows).map_err(|_| Error::Format("multi_gemv out_rows".into()))?;
        types[i] = w.ty.ggml_type();
        row_bytes[i] =
            u32::try_from(rb).map_err(|_| Error::Format("multi_gemv row_bytes".into()))?;
        total += w.rows;
    }
    let args = MultiGemvArgs {
        n_tokens: u32::try_from(n_tok).map_err(|_| Error::Format("multi_gemv n_tok".into()))?,
        in_dim: u32::try_from(in_dim).map_err(|_| Error::Format("multi_gemv in_dim".into()))?,
        n_out: u32::try_from(outs.len()).map_err(|_| Error::Format("multi_gemv n_out".into()))?,
        pad0: 0,
        out_rows,
        types,
        row_bytes,
    };
    let w0 = outs[0].1.buf.all();
    let o0 = outs[0].0;
    let w_at = |i: usize| outs.get(i).map_or(w0, |(_, w)| w.buf.all());
    let o_at = |i: usize| outs.get(i).map_or(o0, |(o, _)| *o);
    b.dispatch(
        "kernel_qwen4_multi_gemv",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, x)
            .buf(2, w_at(0))
            .buf(3, w_at(1))
            .buf(4, w_at(2))
            .buf(5, w_at(3))
            .buf(6, o_at(0))
            .buf(7, o_at(1))
            .buf(8, o_at(2))
            .buf(9, o_at(3)),
        Grid::Groups([total.div_ceil(8), n_tok, 1], [128, 1, 1]),
    )
}
