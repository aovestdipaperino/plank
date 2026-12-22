// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Dense matrix projections for Qwen4 for any `n_tok` up to `cap_tokens`:
//! - [`gemv`]: ports `qwen4_gemv_rows` (`ds4.c` ~59319), dispatching `Q8_0`,
//!   `F16`, `F32`, and `BF16` through the C's exact T-threshold schedule:
//!   `ops::matmul` (T = 1), `mul_mv_ext`, `batch_mm_q8`, `dense_mm` (with
//!   k-split `dense_mm_reduce` and `dense_mm_f32_nax`), `mul_mm_q8_0` (with
//!   Metal 4 NAX direct-RHS tiles and `split_nax_prefix` at T >= 192),
//!   `mul_mm_f16` (with MPP direct-RHS tiles), and [`multi_gemv`] for `BF16`.
//! - [`multi_gemv`]: ports `ds4_gpu_qwen4_multi_gemv_tensor` (`ds4_metal.m`
//!   ~50266), projecting up to 4 matrices off one input in one dispatch.

use std::sync::Arc;

use super::args::{DenseMmArgs, MulMmArgs, MulMvArgs, MulMvExtArgs, MultiGemvArgs};
use super::weights::Res;
use crate::metal::{Args, Batch, Fc, Grid, View, ops};
use crate::qwen4::model::WType;
use crate::{Error, Result};

/// `FC_MUL_MM`: base function-constant index of `FC_mul_mm_bc_inp` / `bc_out`
/// (`metal/prelude.metal` line 22).
const FC_MUL_MM: usize = 700;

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
        (WType::Q4K, 2) => Some("kernel_mul_mv_ext_q4_K_f32_r1_2"),
        (WType::Q4K, 3) => Some("kernel_mul_mv_ext_q4_K_f32_r1_3"),
        (WType::Q4K, 4) => Some("kernel_mul_mv_ext_q4_K_f32_r1_4"),
        (WType::Q4K, 5) => Some("kernel_mul_mv_ext_q4_K_f32_r1_5"),
        (WType::Q6K, 2) => Some("kernel_mul_mv_ext_q6_K_f32_r1_2"),
        (WType::Q6K, 3) => Some("kernel_mul_mv_ext_q6_K_f32_r1_3"),
        (WType::Q6K, 4) => Some("kernel_mul_mv_ext_q6_K_f32_r1_4"),
        (WType::Q6K, 5) => Some("kernel_mul_mv_ext_q6_K_f32_r1_5"),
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

/// `ds4_gpu_qwen4_q8_pair_tensor` (`ds4_metal.m` ~20356): projects two `Q8_0`
/// matrices off the same single-token input `x` in one `kernel_qwen4_q8_concat`
/// dispatch, retaining each matrix's standalone reduction tree.
///
/// # Errors
/// Non-`Q8_0` weights, mismatched `cols`, `cols % 32 != 0`, `rows > 65_536`,
/// undersized views, or a Metal failure.
pub fn q8_pair(
    b: &mut Batch<'_>,
    out0: View<'_>,
    out1: View<'_>,
    w0: &Res,
    w1: &Res,
    x: View<'_>,
) -> Result<()> {
    if w0.ty != WType::Q8_0
        || w1.ty != WType::Q8_0
        || w0.cols != w1.cols
        || !w0.cols.is_multiple_of(32)
        || w0.rows > 65_536
        || w1.rows > 65_536
        || !x.holds_f32(w0.cols)
        || !out0.holds_f32(w0.rows)
        || !out1.holds_f32(w1.rows)
    {
        return Err(Error::Format("qwen4 q8_pair: bad arguments".into()));
    }
    let row_bytes = (w0.cols / 32 * 34) as u64;
    let make_args = |out_dim: usize| -> Result<MulMvArgs> {
        let ne00 = i32::try_from(w0.cols).map_err(|_| Error::Format("q8_pair cols".into()))?;
        let ne01 = i32::try_from(out_dim).map_err(|_| Error::Format("q8_pair rows".into()))?;
        let w_plane = row_bytes * out_dim as u64;
        let x_bytes = (w0.cols * 4) as u64;
        Ok(MulMvArgs {
            ne00,
            ne01,
            ne02: 1,
            pad0: 0,
            nb00: 34,
            nb01: row_bytes,
            nb02: w_plane,
            nb03: w_plane,
            ne10: ne00,
            ne11: 1,
            ne12: 1,
            pad1: 0,
            nb10: 4,
            nb11: x_bytes,
            nb12: x_bytes,
            nb13: x_bytes,
            ne0: ne01,
            ne1: 1,
            nr0: 2,
            r2: 1,
            r3: 1,
        })
    };
    let args0 = make_args(w0.rows)?;
    let args1 = make_args(w1.rows)?;
    let nsg = 4i16;
    let nr0 = 2usize;
    let smem = 32 * nr0 * 4;
    let groups = (w0.rows + w1.rows).div_ceil(nr0);
    b.dispatch(
        "kernel_qwen4_q8_concat",
        nsg,
        &Args::new()
            .val(0, &args0)
            .val(1, &args1)
            .buf(2, w0.buf.all())
            .buf(3, w1.buf.all())
            .buf(4, x)
            .buf(5, out0)
            .buf(6, out1)
            .tg_mem(2 * smem),
        Grid::Groups([groups, 1, 1], [32, 4, 1]),
    )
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

/// `ds4_gpu_make_mm_args` (`ds4_metal.m` ~5502).
fn make_mm_args(in_dim: usize, out_dim: usize, n_tok: usize, row_bytes: u64) -> Result<MulMmArgs> {
    let ne00 = i32::try_from(in_dim).map_err(|_| Error::Format("mul_mm in_dim".into()))?;
    let ne0 = i32::try_from(out_dim).map_err(|_| Error::Format("mul_mm out_dim".into()))?;
    let ne1 = i32::try_from(n_tok).map_err(|_| Error::Format("mul_mm n_tok".into()))?;
    let w_plane = row_bytes * out_dim as u64;
    let x_row = (in_dim * 4) as u64;
    let x_plane = x_row * n_tok as u64;
    Ok(MulMmArgs {
        ne00,
        ne02: 1,
        nb01: row_bytes,
        nb02: w_plane,
        nb03: w_plane,
        ne12: 1,
        pad0: 0,
        nb10: 4,
        nb11: x_row,
        nb12: x_plane,
        nb13: x_plane,
        ne0,
        ne1,
        r2: 1,
        r3: 1,
        pad1: 0,
    })
}

/// Small-batch (`n_tok` in `2..=4`) streaming dense `Q4_K` / `Q6_K` matvec:
/// reads each weight super-block once from DRAM and dots it against all `n_tok`
/// input vectors from L1, avoiding `mul_mv_ext`'s ~220 GB/s cap on MTP verify.
fn mul_mv_k_dense_nt(
    b: &mut Batch<'_>,
    out: View<'_>,
    w: &Res,
    x: View<'_>,
    n_tok: usize,
    out_rows: usize,
) -> Result<()> {
    let split_k = out_rows <= 512 && w.cols >= 2048;
    let nr0: usize = if split_k || n_tok >= 3 { 1 } else { 2 };
    let (kernel, elem_bytes) = match (w.ty, split_k, n_tok) {
        (WType::Q4K, true, 2) => ("kernel_mul_mv_q4_K_dense_sk_t2_f32", 144u64),
        (WType::Q4K, true, 3) => ("kernel_mul_mv_q4_K_dense_sk_t3_f32", 144u64),
        (WType::Q4K, true, 4) => ("kernel_mul_mv_q4_K_dense_sk_t4_f32", 144u64),
        (WType::Q4K, false, 2) => ("kernel_mul_mv_q4_K_dense_t2_f32", 144u64),
        (WType::Q4K, false, 3) => ("kernel_mul_mv_q4_K_dense_t3_f32", 144u64),
        (WType::Q4K, false, 4) => ("kernel_mul_mv_q4_K_dense_t4_f32", 144u64),
        (WType::Q6K, true, 2) => ("kernel_mul_mv_q6_K_dense_sk_t2_f32", 210u64),
        (WType::Q6K, true, 3) => ("kernel_mul_mv_q6_K_dense_sk_t3_f32", 210u64),
        (WType::Q6K, true, 4) => ("kernel_mul_mv_q6_K_dense_sk_t4_f32", 210u64),
        (WType::Q6K, false, 2) => ("kernel_mul_mv_q6_K_dense_t2_f32", 210u64),
        (WType::Q6K, false, 3) => ("kernel_mul_mv_q6_K_dense_t3_f32", 210u64),
        (WType::Q6K, false, 4) => ("kernel_mul_mv_q6_K_dense_t4_f32", 210u64),
        _ => {
            return Err(Error::Unsupported(format!(
                "qwen4 mul_mv_k_dense_nt unsupported ({:?}, n_tok={n_tok})",
                w.ty
            )));
        }
    };
    let nsg: i16 = if split_k {
        if w.ty == WType::Q4K && w.cols < 4096 {
            2
        } else {
            4
        }
    } else if out_rows > 2048 {
        4
    } else if out_rows > 512 {
        2
    } else {
        1
    };
    let nsg_u = usize::try_from(nsg).expect("positive");
    let rows_per_tg = if split_k { nr0 } else { nsg_u * nr0 };
    let shmem = if split_k { nr0 * n_tok * nsg_u * 4 } else { 4 };
    let row_bytes = w.ty.row_bytes(w.cols) as u64;
    let w_plane = row_bytes * out_rows as u64;
    let x_row = (w.cols * 4) as u64;
    let x_plane = x_row * n_tok as u64;
    let ne00 = i32::try_from(w.cols).map_err(|_| Error::Format("mul_mv_k cols".into()))?;
    let ne01 = i32::try_from(out_rows).map_err(|_| Error::Format("mul_mv_k rows".into()))?;
    let ne11 = i32::try_from(n_tok).map_err(|_| Error::Format("mul_mv_k n_tok".into()))?;
    let args = MulMvArgs {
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
        nr0: i32::try_from(nr0).expect("small"),
        r2: 1,
        r3: 1,
    };
    b.dispatch(
        kernel,
        nsg,
        &Args::new()
            .val(0, &args)
            .buf(1, w.buf.all())
            .buf(2, x)
            .buf(3, out)
            .tg_mem(shmem),
        Grid::Groups([out_rows.div_ceil(rows_per_tg), 1, 1], [32, nsg_u, 1]),
    )
}

/// Small-batch (`n_tok` in `2..=4`) streaming dense `Q8_0` / `F32` matvec:
/// reads each weight block once from DRAM across all `n_tok` input vectors,
/// avoiding `mul_mv_ext`'s ~220 GB/s cap on MTP verify (`T = 2..4`).
fn mul_mv_q8_f32_dense_nt(
    b: &mut Batch<'_>,
    out: View<'_>,
    w: &Res,
    x: View<'_>,
    n_tok: usize,
    out_rows: usize,
) -> Result<()> {
    let narrow = out_rows <= 512;
    let nr0: usize = if w.ty == WType::Q8_0 && n_tok <= 3 && !narrow {
        2
    } else {
        1
    };
    let (kernel, elem_bytes) = match (w.ty, nr0, n_tok) {
        (WType::Q8_0, 2, 2) => ("kernel_mul_mv_q8_0_dense_t2_f32", 34u64),
        (WType::Q8_0, 1, 2) => ("kernel_mul_mv_q8_0_dense_r1_t2_f32", 34u64),
        (WType::Q8_0, 2, 3) => ("kernel_mul_mv_q8_0_dense_t3_f32", 34u64),
        (WType::Q8_0, 1, 3) => ("kernel_mul_mv_q8_0_dense_r1_t3_f32", 34u64),
        (WType::Q8_0, 2, 4) => ("kernel_mul_mv_q8_0_dense_t4_f32", 34u64),
        (WType::Q8_0, 1, 4) => ("kernel_mul_mv_q8_0_dense_r1_t4_f32", 34u64),
        (WType::F32, 1, 2) => ("kernel_mul_mv_f32_dense_t2_f32", 4u64),
        (WType::F32, 1, 3) => ("kernel_mul_mv_f32_dense_t3_f32", 4u64),
        (WType::F32, 1, 4) => ("kernel_mul_mv_f32_dense_t4_f32", 4u64),
        _ => {
            return Err(Error::Unsupported(format!(
                "qwen4 mul_mv_q8_f32_dense_nt unsupported ({:?}, n_tok={n_tok})",
                w.ty
            )));
        }
    };
    let nsg: i16 = if w.ty == WType::Q8_0 && out_rows > 65_536 {
        8
    } else {
        4
    };
    let nsg_u = usize::try_from(nsg).expect("positive");
    let shmem = nr0 * n_tok * nsg_u * 4;
    let row_bytes = w.ty.row_bytes(w.cols) as u64;
    let w_plane = row_bytes * out_rows as u64;
    let x_row = (w.cols * 4) as u64;
    let x_plane = x_row * n_tok as u64;
    let ne00 = i32::try_from(w.cols).map_err(|_| Error::Format("mul_mv_q8_f32 cols".into()))?;
    let ne01 = i32::try_from(out_rows).map_err(|_| Error::Format("mul_mv_q8_f32 rows".into()))?;
    let ne11 = i32::try_from(n_tok).map_err(|_| Error::Format("mul_mv_q8_f32 n_tok".into()))?;
    let args = MulMvArgs {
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
        nr0: i32::try_from(nr0).expect("small"),
        r2: 1,
        r3: 1,
    };
    b.dispatch(
        kernel,
        nsg,
        &Args::new()
            .val(0, &args)
            .buf(1, w.buf.all())
            .buf(2, x)
            .buf(3, out)
            .tg_mem(shmem),
        Grid::Groups([out_rows.div_ceil(nr0), 1, 1], [32, nsg_u, 1]),
    )
}

/// `mul_mv_ext` dispatch (`ds4_metal.m` ~19436, ~21106, ~22011).
fn mul_mv_ext(
    b: &mut Batch<'_>,
    out: View<'_>,
    w: &Res,
    x: View<'_>,
    n_tok: usize,
    out_rows: usize,
) -> Result<()> {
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
    let r1 = usize::try_from(r1ptg).map_err(|_| Error::Format("qwen4 mul_mv_ext r1".into()))?;
    let nsg_u = usize::try_from(nsg).map_err(|_| Error::Format("qwen4 mul_mv_ext nsg".into()))?;
    let elem_bytes = match w.ty {
        WType::Q8_0 => 34u64,
        WType::Q4K => 144u64,
        WType::Q6K => 210u64,
        WType::F16 => 2u64,
        WType::F32 => 4u64,
        WType::Bf16 | WType::Q5_0 | WType::Iq4Nl | WType::Mxfp4 => unreachable!(),
    };
    let row_bytes = w.ty.row_bytes(w.cols) as u64;
    let args = make_mv_ext_args(w.cols, out_rows, n_tok, elem_bytes, row_bytes)?;
    b.dispatch_fc(
        fn_name,
        &[(600, Fc::Short(nsg)), (601, Fc::Short(nxpsg))],
        &Args::new()
            .val(0, &args)
            .buf(1, w.buf.all())
            .buf(2, x)
            .buf(3, out),
        Grid::Groups(
            [out_rows.div_ceil(r0ptg), n_tok.div_ceil(r1), 1],
            [32, nsg_u, 1],
        ),
    )
}

/// `ds4_gpu_qwen4_dense_mm_tensor` (`ds4_metal.m` ~50332): FP32 simdgroup GEMM
/// (`kernel_qwen4_dense_mm` + `kernel_qwen4_dense_mm_reduce` when k-split) or
/// `kernel_qwen4_dense_mm_f32_nax` for F32 at T >= 64 on M5 with Metal 4
/// tensor API enabled.
fn dense_mm(
    b: &mut Batch<'_>,
    out: View<'_>,
    w: &Res,
    x: View<'_>,
    n_tok: usize,
    out_rows: usize,
) -> Result<()> {
    let row_bytes = w.ty.row_bytes(w.cols);
    let mut args = DenseMmArgs {
        n_tokens: u32::try_from(n_tok).map_err(|_| Error::Format("dense_mm n_tok".into()))?,
        in_dim: u32::try_from(w.cols).map_err(|_| Error::Format("dense_mm in_dim".into()))?,
        out_rows: u32::try_from(out_rows).map_err(|_| Error::Format("dense_mm out_rows".into()))?,
        weight_type: w.ty.ggml_type(),
        row_bytes: u32::try_from(row_bytes)
            .map_err(|_| Error::Format("dense_mm row_bytes".into()))?,
        n_split: 1,
        pad1: 0,
        pad2: 0,
    };
    let ctx = b.context();
    if w.ty == WType::F32
        && n_tok >= 64
        && w.cols.is_multiple_of(32)
        && ctx.tensor_api()
        && ctx.is_m5()
    {
        return b.dispatch(
            "kernel_qwen4_dense_mm_f32_nax",
            0,
            &Args::new()
                .val(0, &args)
                .buf(1, w.buf.all())
                .buf(2, x)
                .buf(3, out),
            Grid::Groups([out_rows.div_ceil(64), n_tok.div_ceil(64), 1], [128, 1, 1]),
        );
    }

    let tiles = out_rows.div_ceil(32);
    let tok_tiles = n_tok.div_ceil(32);
    let threadgroups = tiles * tok_tiles;
    let nk = w.cols.div_ceil(32);
    let target = 128usize;
    let want = if threadgroups >= target {
        1
    } else {
        target.div_ceil(threadgroups)
    };
    let n_split = want.min((nk / 4).max(1)).min(64);
    args.n_split = u32::try_from(n_split).map_err(|_| Error::Format("dense_mm n_split".into()))?;
    if n_split <= 1 {
        return b.dispatch(
            "kernel_qwen4_dense_mm",
            0,
            &Args::new()
                .val(0, &args)
                .buf(1, w.buf.all())
                .buf(2, x)
                .buf(3, out),
            Grid::Groups([tiles, tok_tiles, 1], [128, 1, 1]),
        );
    }
    let plane = n_tok * out_rows * 4;
    let partials = ctx.dense_partials(plane * n_split)?;
    b.retain(Arc::clone(&partials));
    let pview = partials.view(0, plane * n_split);
    b.dispatch(
        "kernel_qwen4_dense_mm",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, w.buf.all())
            .buf(2, x)
            .buf(3, pview),
        Grid::Groups([tiles, tok_tiles, n_split], [128, 1, 1]),
    )?;
    let n = n_tok * out_rows;
    b.dispatch(
        "kernel_qwen4_dense_mm_reduce",
        0,
        &Args::new().val(0, &args).buf(1, pview).buf(2, out),
        Grid::Groups([n.div_ceil(256), 1, 1], [256, 1, 1]),
    )
}

/// `ds4_gpu_qwen4_batch_mm_q8_tensor` (`ds4_metal.m` ~50409): 8- or 16-row
/// `Q8_0` batch GEMM (`kernel_qwen4_batch_mm_q8_t1` / `_t2`) with k-split into
/// `kernel_qwen4_dense_mm_reduce`.
fn batch_mm_q8(
    b: &mut Batch<'_>,
    out: View<'_>,
    w: &Res,
    x: View<'_>,
    n_tok: usize,
    out_rows: usize,
) -> Result<()> {
    debug_assert!(n_tok == 8 || n_tok == 16);
    let row_bytes = w.ty.row_bytes(w.cols);
    let nk = w.cols / 32;
    let simdgroups = out_rows / 32;
    let target = 640usize;
    let want = if simdgroups >= target {
        1
    } else {
        target.div_ceil(simdgroups)
    };
    let n_split = want.min((nk / 4).max(1)).min(16);
    let args = DenseMmArgs {
        n_tokens: u32::try_from(n_tok).map_err(|_| Error::Format("batch_mm_q8 n_tok".into()))?,
        in_dim: u32::try_from(w.cols).map_err(|_| Error::Format("batch_mm_q8 in_dim".into()))?,
        out_rows: u32::try_from(out_rows)
            .map_err(|_| Error::Format("batch_mm_q8 out_rows".into()))?,
        weight_type: w.ty.ggml_type(),
        row_bytes: u32::try_from(row_bytes)
            .map_err(|_| Error::Format("batch_mm_q8 row_bytes".into()))?,
        n_split: u32::try_from(n_split).map_err(|_| Error::Format("batch_mm_q8 n_split".into()))?,
        pad1: 0,
        pad2: 0,
    };
    let kernel = if n_tok == 16 {
        "kernel_qwen4_batch_mm_q8_t2"
    } else {
        "kernel_qwen4_batch_mm_q8_t1"
    };
    let grid = Grid::Groups([out_rows.div_ceil(128), 1, n_split], [128, 1, 1]);
    if n_split <= 1 {
        return b.dispatch(
            kernel,
            0,
            &Args::new()
                .val(0, &args)
                .buf(1, w.buf.all())
                .buf(2, x)
                .buf(3, out),
            grid,
        );
    }
    let plane = n_tok * out_rows * 4;
    let partials = b.context().dense_partials(plane * n_split)?;
    b.retain(Arc::clone(&partials));
    let pview = partials.view(0, plane * n_split);
    b.dispatch(
        kernel,
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, w.buf.all())
            .buf(2, x)
            .buf(3, pview),
        grid,
    )?;
    let n = n_tok * out_rows;
    b.dispatch(
        "kernel_qwen4_dense_mm_reduce",
        0,
        &Args::new().val(0, &args).buf(1, pview).buf(2, out),
        Grid::Groups([n.div_ceil(256), 1, 1], [256, 1, 1]),
    )
}

/// `ds4_gpu_matmul_q8_0_legacy_tensor` mm path (`ds4_metal.m` ~19483-19594),
/// generalized across `Q8_0`, `Q4_K`, and `Q6_K`: Metal 4 NAX direct-RHS tiles
/// (128 / 64 / 32) with `split_nax_prefix` at `n_tok >= 192 && n_tok % 32 != 0`,
/// falling back to `kernel_mul_mm_<q>_f32` for the remainder or when NAX is
/// unavailable / unaligned.
fn mul_mm_quant(
    b: &mut Batch<'_>,
    out: View<'_>,
    w: &Res,
    x: View<'_>,
    n_tok: usize,
    out_rows: usize,
) -> Result<()> {
    let (nax_32, nax_64, nax_128, mm_fn, k_align) = match w.ty {
        WType::Q8_0 => (
            "kernel_mul_mm_q8_0_f32_nax_direct_rhs",
            "kernel_mul_mm_q8_0_f32_nax_direct_rhs_n64",
            "kernel_mul_mm_q8_0_f32_nax_direct_rhs_n128",
            "kernel_mul_mm_q8_0_f32",
            64usize,
        ),
        WType::Q4K => (
            "kernel_mul_mm_q4_K_f32_nax_direct_rhs",
            "kernel_mul_mm_q4_K_f32_nax_direct_rhs_n64",
            "kernel_mul_mm_q4_K_f32_nax_direct_rhs_n128",
            "kernel_mul_mm_q4_K_f32",
            256usize,
        ),
        WType::Q6K => (
            "kernel_mul_mm_q6_K_f32_nax_direct_rhs",
            "kernel_mul_mm_q6_K_f32_nax_direct_rhs_n64",
            "kernel_mul_mm_q6_K_f32_nax_direct_rhs_n128",
            "kernel_mul_mm_q6_K_f32",
            256usize,
        ),
        other => {
            return Err(Error::Unsupported(format!(
                "qwen4 mul_mm_quant unsupported weight type {other:?}"
            )));
        }
    };
    let row_bytes = w.ty.row_bytes(w.cols) as u64;
    let split_nax_prefix = n_tok >= 192 && !n_tok.is_multiple_of(32);
    let nax_rows = if n_tok.is_multiple_of(32) {
        n_tok
    } else if split_nax_prefix {
        n_tok - (n_tok % 32)
    } else {
        0
    };
    let mut tail_start = 0usize;
    let mut tail_len = n_tok;
    if b.context().tensor_api()
        && nax_rows >= 32
        && w.cols.is_multiple_of(k_align)
        && out_rows.is_multiple_of(64)
    {
        let (tile_n, nax_fn) = if nax_rows.is_multiple_of(128) {
            (128usize, nax_128)
        } else if nax_rows.is_multiple_of(64) {
            (64usize, nax_64)
        } else {
            (32usize, nax_32)
        };
        let args = make_mm_args(w.cols, out_rows, nax_rows, row_bytes)?;
        b.dispatch(
            nax_fn,
            0,
            &Args::new()
                .val(0, &args)
                .buf(1, w.buf.all())
                .buf(2, x)
                .buf(3, out)
                .tg_mem(2 * 64 * 32 * 2),
            Grid::Groups([nax_rows / tile_n, out_rows / 64, 1], [128, 1, 1]),
        )?;
        if nax_rows == n_tok {
            return Ok(());
        }
        tail_start = nax_rows;
        tail_len = n_tok - nax_rows;
    }

    let bc_inp = !w.cols.is_multiple_of(32);
    let bc_out = !out_rows.is_multiple_of(64) || !tail_len.is_multiple_of(32);
    let args = make_mm_args(w.cols, out_rows, tail_len, row_bytes)?;
    let x_sub = x.f32s(tail_start * w.cols, tail_len * w.cols);
    let out_sub = out.f32s(tail_start * out_rows, tail_len * out_rows);
    b.dispatch_fc(
        mm_fn,
        &[
            (FC_MUL_MM, Fc::Bool(bc_inp)),
            (FC_MUL_MM + 1, Fc::Bool(bc_out)),
        ],
        &Args::new()
            .val(0, &args)
            .buf(1, w.buf.all())
            .buf(2, x_sub)
            .buf(3, out_sub)
            .tg_mem(if bc_out { 8192 } else { 6144 }),
        Grid::Groups(
            [tail_len.div_ceil(32), out_rows.div_ceil(64), 1],
            [128, 1, 1],
        ),
    )
}

/// `ds4_gpu_matmul_f16_tensor_impl` mm path (`ds4_metal.m` ~21141-21203):
/// Metal 4 MPP direct-RHS tiles (128 / 64 / 32) when aligned, else
/// `kernel_mul_mm_f16_f32`.
fn mul_mm_f16(
    b: &mut Batch<'_>,
    out: View<'_>,
    w: &Res,
    x: View<'_>,
    n_tok: usize,
    out_rows: usize,
) -> Result<()> {
    let row_bytes = w.ty.row_bytes(w.cols) as u64;
    if b.context().tensor_api()
        && n_tok >= 32
        && w.cols.is_multiple_of(32)
        && out_rows.is_multiple_of(64)
        && n_tok.is_multiple_of(32)
    {
        let (tile_n, nax_fn) = if n_tok.is_multiple_of(128) {
            (128usize, "kernel_mul_mm_f16_f32_mpp_direct_rhs_n128")
        } else if n_tok.is_multiple_of(64) {
            (64usize, "kernel_mul_mm_f16_f32_mpp_direct_rhs_n64")
        } else {
            (32usize, "kernel_mul_mm_f16_f32_mpp_direct_rhs")
        };
        let args = make_mm_args(w.cols, out_rows, n_tok, row_bytes)?;
        return b.dispatch(
            nax_fn,
            0,
            &Args::new()
                .val(0, &args)
                .buf(1, w.buf.all())
                .buf(2, x)
                .buf(3, out)
                .tg_mem(2 * 64 * 32 * 2),
            Grid::Groups([n_tok / tile_n, out_rows / 64, 1], [128, 1, 1]),
        );
    }

    let bc_inp = !w.cols.is_multiple_of(32);
    let bc_out = !out_rows.is_multiple_of(64) || !n_tok.is_multiple_of(32);
    let args = make_mm_args(w.cols, out_rows, n_tok, row_bytes)?;
    b.dispatch_fc(
        "kernel_mul_mm_f16_f32",
        &[
            (FC_MUL_MM, Fc::Bool(bc_inp)),
            (FC_MUL_MM + 1, Fc::Bool(bc_out)),
        ],
        &Args::new()
            .val(0, &args)
            .buf(1, w.buf.all())
            .buf(2, x)
            .buf(3, out)
            .tg_mem(if bc_out { 8192 } else { 6144 }),
        Grid::Groups([n_tok.div_ceil(32), out_rows.div_ceil(64), 1], [128, 1, 1]),
    )
}

/// `qwen4_gemv_rows` (`ds4.c` ~59319) over the full weight matrix `w`
/// (`out_rows = w.rows`).
///
/// # Errors
/// As [`gemv_rows`].
pub fn gemv(b: &mut Batch<'_>, out: View<'_>, w: &Res, x: View<'_>, n_tok: usize) -> Result<()> {
    gemv_rows(b, out, w, x, n_tok, w.rows)
}

/// `qwen4_gemv_rows` (`ds4.c` ~59319) over the leading `out_rows` rows of `w`
/// (`1 <= out_rows <= w.rows`) without allocating a second weight buffer.
///
/// # Errors
/// `n_tok == 0`, `out_rows == 0 || out_rows > w.rows`, `WType::Q4K`,
/// undersized views, an unaligned `in_dim`, or a Metal failure.
pub fn gemv_rows(
    b: &mut Batch<'_>,
    out: View<'_>,
    w: &Res,
    x: View<'_>,
    n_tok: usize,
    out_rows: usize,
) -> Result<()> {
    if n_tok == 0
        || w.cols == 0
        || out_rows == 0
        || out_rows > w.rows
        || !x.holds_f32(n_tok * w.cols)
        || !out.holds_f32(n_tok * out_rows)
    {
        return Err(Error::Format("qwen4 gemv_rows: bad arguments".into()));
    }
    match w.ty {
        WType::Bf16 => {
            if out_rows != w.rows {
                return Err(Error::Unsupported(
                    "qwen4 gemv_rows prefix is not supported for BF16".into(),
                ));
            }
            multi_gemv(b, x, n_tok, &[(out, w)])
        }
        WType::Q5_0 | WType::Iq4Nl | WType::Mxfp4 => Err(Error::Unsupported(format!(
            "qwen4 dense gemv does not support {:?} weights",
            w.ty
        ))),
        WType::Q4K | WType::Q6K => {
            if n_tok == 1 {
                ops::matmul(b, out, w.buf.all(), w.ty.ggml_type(), w.cols, out_rows, x)
            } else if n_tok <= 4 && w.cols.is_multiple_of(256) {
                mul_mv_k_dense_nt(b, out, w, x, n_tok, out_rows)
            } else if n_tok <= 16 && w.cols.is_multiple_of(256) {
                mul_mv_ext(b, out, w, x, n_tok, out_rows)
            } else {
                mul_mm_quant(b, out, w, x, n_tok, out_rows)
            }
        }
        WType::F32 => {
            if n_tok > 8 && w.cols.is_multiple_of(32) {
                dense_mm(b, out, w, x, n_tok, out_rows)
            } else if n_tok == 1 {
                ops::matmul(b, out, w.buf.all(), w.ty.ggml_type(), w.cols, out_rows, x)
            } else if n_tok <= 4 && w.cols.is_multiple_of(4) {
                mul_mv_q8_f32_dense_nt(b, out, w, x, n_tok, out_rows)
            } else {
                mul_mv_ext(b, out, w, x, n_tok, out_rows)
            }
        }
        WType::F16 => {
            if n_tok > 3
                && n_tok <= 64
                && (out_rows <= 512 || n_tok > 8)
                && w.cols.is_multiple_of(32)
            {
                dense_mm(b, out, w, x, n_tok, out_rows)
            } else if n_tok == 1 {
                ops::matmul(b, out, w.buf.all(), w.ty.ggml_type(), w.cols, out_rows, x)
            } else if n_tok <= 8 && w.cols.is_multiple_of(128) {
                mul_mv_ext(b, out, w, x, n_tok, out_rows)
            } else {
                mul_mm_f16(b, out, w, x, n_tok, out_rows)
            }
        }
        WType::Q8_0 => {
            if (5..=32).contains(&n_tok)
                && w.cols.is_multiple_of(32)
                && out_rows.is_multiple_of(32)
                && x.holds_f32(32 * w.cols)
                && out.holds_f32(32 * out_rows)
            {
                let first = if n_tok <= 8 { 8 } else { 16 };
                batch_mm_q8(b, out, w, x, first, out_rows)?;
                if n_tok > 16 {
                    let x2 = x.f32s(16 * w.cols, 16 * w.cols);
                    let o2 = out.f32s(16 * out_rows, 16 * out_rows);
                    batch_mm_q8(b, o2, w, x2, 16, out_rows)?;
                }
                Ok(())
            } else if n_tok == 1 {
                ops::matmul(b, out, w.buf.all(), w.ty.ggml_type(), w.cols, out_rows, x)
            } else if n_tok <= 4 && w.cols.is_multiple_of(32) {
                mul_mv_q8_f32_dense_nt(b, out, w, x, n_tok, out_rows)
            } else if n_tok <= 16 && w.cols.is_multiple_of(128) {
                mul_mv_ext(b, out, w, x, n_tok, out_rows)
            } else {
                mul_mm_quant(b, out, w, x, n_tok, out_rows)
            }
        }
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
