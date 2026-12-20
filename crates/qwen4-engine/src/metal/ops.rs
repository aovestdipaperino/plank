// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Shared Metal kernel dispatches (`matmul` and `swiglu`) used by the Qwen4
//! Metal graph (`metal::qwen4::dense` and `metal::qwen4::moe`).

use super::{Args, Batch, Grid, View, pod};
use crate::{Error, Result};

const GGML_F32: u32 = 0;
const GGML_F16: u32 = 1;
const GGML_Q8_0: u32 = 8;
const GGML_Q4_K: u32 = 12;
const GGML_Q6_K: u32 = 14;

fn bad(what: &str) -> Error {
    Error::Format(format!("Metal {what}: bad arguments"))
}

fn i32_of(v: usize) -> i32 {
    i32::try_from(v).expect("dimension fits i32")
}

fn u64_of(v: usize) -> u64 {
    v as u64
}

/// `ds4_metal_args_mul_mv` (`metal/dense.metal`), with its implicit padding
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

pod!(GluArgs, MulMvArgs);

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

struct MatmulSpec {
    name: &'static str,
    nsg: i16,
    nr0: usize,
    rows_per_tg: usize,
    elem: u64,
    row: usize,
}

impl MatmulSpec {
    const fn new(
        name: &'static str,
        nsg: i16,
        nr0: usize,
        rows_per_tg: usize,
        elem: u64,
        row: usize,
    ) -> Self {
        Self {
            name,
            nsg,
            nr0,
            rows_per_tg,
            elem,
            row,
        }
    }
}

fn kquant_spec(is_q6k: bool, in_dim: usize, out_dim: usize) -> Result<MatmulSpec> {
    if !in_dim.is_multiple_of(256) || (!is_q6k && !out_dim.is_multiple_of(2)) {
        return Err(bad(if is_q6k { "Q6_K matmul" } else { "Q4_K matmul" }));
    }
    let elem = if is_q6k { 210u64 } else { 144u64 };
    let row = in_dim / 256 * usize::try_from(elem).expect("small");
    if out_dim <= 512 && in_dim >= 2048 {
        let nsg: i16 = if is_q6k || in_dim >= 4096 { 4 } else { 2 };
        let name = if is_q6k {
            "kernel_mul_mv_q6_K_dense_sk_t1_f32"
        } else {
            "kernel_mul_mv_q4_K_dense_sk_t1_f32"
        };
        return Ok(MatmulSpec::new(name, nsg, 1, 1, elem, row));
    }
    let nsg: i16 = if out_dim > 2048 && (is_q6k || out_dim.is_multiple_of(8)) {
        4
    } else if out_dim > 512 && (is_q6k || out_dim.is_multiple_of(4)) {
        2
    } else {
        1
    };
    let rptg = usize::try_from(nsg).expect("positive") * 2;
    let name = if is_q6k {
        "kernel_mul_mv_q6_K_dense_f32"
    } else {
        "kernel_mul_mv_q4_K_dense_f32"
    };
    Ok(MatmulSpec::new(name, nsg, 2, rptg, elem, row))
}

fn matmul_spec(ggml_type: u32, in_dim: usize, out_dim: usize) -> Result<MatmulSpec> {
    match ggml_type {
        GGML_Q8_0 => {
            if !in_dim.is_multiple_of(32) {
                return Err(bad("Q8_0 matmul"));
            }
            let nsg = if out_dim > 65_536 { 8 } else { 4 };
            Ok(MatmulSpec::new(
                "kernel_mul_mv_q8_0_f32",
                nsg,
                2,
                2,
                34,
                in_dim / 32 * 34,
            ))
        }
        GGML_Q4_K => kquant_spec(false, in_dim, out_dim),
        GGML_Q6_K => kquant_spec(true, in_dim, out_dim),
        GGML_F16 | GGML_F32 => {
            let f32w = ggml_type == GGML_F32;
            let elem = if f32w { 4 } else { 2 };
            let row = in_dim * usize::try_from(elem).expect("small");
            if in_dim < 32 {
                let name = if f32w {
                    "kernel_mul_mv_f32_f32_short"
                } else {
                    "kernel_mul_mv_f16_f32_short"
                };
                return Ok(MatmulSpec::new(name, 1, 32, 32, elem, row));
            }
            let nsg = i16::try_from(in_dim.div_ceil(128).min(8)).expect("at most 8");
            let name = match (f32w, in_dim.is_multiple_of(4)) {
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
            Ok(MatmulSpec::new(name, nsg, nr0, nr0, elem, row))
        }
        _ => Err(Error::Unsupported(format!(
            "Metal matmul of ggml type {ggml_type}"
        ))),
    }
}

/// `metal_graph_matmul_plain_tensor` for one token (`ds4_gpu_matmul_{f16,
/// f32,q8_0}_tensor`): `out[r] = w_r . x` over `out_dim` rows of `in_dim`
/// values of `ggml_type`.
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
    let s = matmul_spec(ggml_type, in_dim, out_dim)?;
    if weight.bytes() < s.row * out_dim {
        return Err(bad("matmul weight"));
    }
    let args = mv_args(in_dim, out_dim, s.elem, u64_of(s.row), i32_of(s.nr0));
    let mut a = Args::new()
        .val(0, &args)
        .buf(1, weight)
        .buf(2, x)
        .buf(3, out);
    if s.nr0 != 32 {
        a = a.tg_mem(32 * s.nr0 * 4);
    }
    b.dispatch(
        s.name,
        s.nsg,
        &a,
        Grid::Groups(
            [out_dim.div_ceil(s.rows_per_tg), 1, 1],
            [32, usize::try_from(s.nsg).expect("positive"), 1],
        ),
    )
}

/// `ds4_gpu_swiglu_tensor`: `out = silu(min(gate, c)) * clamp(up, -c, c) *
/// weight` over `n` values (`kernel_swiglu_flat_f32`).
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
