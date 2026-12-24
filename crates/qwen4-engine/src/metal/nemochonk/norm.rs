// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Row norms: `LayerNorm` with bias (the indexer q/k norms), the in-place
//! L2 norm of the GDN q/k heads, and RMS norm (Qwen4's
//! `kernel_qwen4_hc_norm_f32`, which is exactly a grouped RMS norm with no
//! inject rows). The Metal side of [`crate::nemochonk::ops::layer_norm`],
//! [`crate::nemochonk::ops::l2_norm`] and [`crate::qwen4::ops::rms`].

use crate::metal::qwen4::args::HcNormArgs;
use crate::metal::{Args, Batch, Grid, View, pod};
use crate::{Error, Result};

/// Threads per row for `kernel_nemo_layer_norm` and `kernel_nemo_l2_norm`
/// (a multiple of 32, at most 1024: their reduction needs both).
const ROW_THREADS: usize = 256;

/// `QWEN4_HC_CHUNKS`: threadgroups per row of `kernel_qwen4_hc_norm_f32`.
const RMS_CHUNKS: usize = 8;

/// `nemo_norm_args` (`metal/nemochonk.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct NormArgs {
    n: u32,
    rows: u32,
    eps: f32,
    pad0: u32,
}
const _: () = assert!(size_of::<NormArgs>() == 16);
pod!(NormArgs);

/// `rows` rows of `n` f32 each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rows {
    pub n: usize,
    pub rows: usize,
}

fn u32_of(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Format(format!("nemo norm {what} {v}")))
}

/// Fails unless `v` holds `n` f32 values.
fn need(v: &View<'_>, n: usize, what: &str) -> Result<()> {
    if v.holds_f32(n) {
        Ok(())
    } else {
        Err(Error::Format(format!(
            "nemo norm {what}: {} bytes for {n} f32",
            v.bytes()
        )))
    }
}

impl Rows {
    fn args(self, eps: f32) -> Result<NormArgs> {
        if self.n == 0 {
            return Err(Error::Format("nemo norm zero-width rows".into()));
        }
        Ok(NormArgs {
            n: u32_of(self.n, "n")?,
            rows: u32_of(self.rows, "rows")?,
            eps,
            pad0: 0,
        })
    }
}

/// `kernel_nemo_layer_norm`: each row of `x` to `out`,
/// `(x - mean) / sqrt(var + eps) * w + b`, with `w` and `b` of `n` f32
/// shared by every row (`ln_eps`).
///
/// # Errors
/// A view too small for `sh`, zero-width rows, or a failed dispatch.
pub fn layer_norm(
    batch: &mut Batch<'_>,
    sh: Rows,
    x: View<'_>,
    w: View<'_>,
    b: View<'_>,
    out: View<'_>,
    eps: f32,
) -> Result<()> {
    let args = sh.args(eps)?;
    need(&x, sh.n * sh.rows, "x")?;
    need(&w, sh.n, "w")?;
    need(&b, sh.n, "b")?;
    need(&out, sh.n * sh.rows, "out")?;
    if sh.rows == 0 {
        return Ok(());
    }
    batch.dispatch(
        "kernel_nemo_layer_norm",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, x)
            .buf(2, w)
            .buf(3, b)
            .buf(4, out),
        Grid::Groups([sh.rows, 1, 1], [ROW_THREADS, 1, 1]),
    )
}

/// Same as [`layer_norm`], writing `f16` rows into `out` (`sh.n * sh.rows * 2` bytes).
///
/// # Errors
/// As [`layer_norm`].
pub fn layer_norm_f16(
    batch: &mut Batch<'_>,
    sh: Rows,
    x: View<'_>,
    w: View<'_>,
    b: View<'_>,
    out: View<'_>,
    eps: f32,
) -> Result<()> {
    let args = sh.args(eps)?;
    need(&x, sh.n * sh.rows, "x")?;
    need(&w, sh.n, "w")?;
    need(&b, sh.n, "b")?;
    if out.bytes() < sh.n * sh.rows * 2 {
        return Err(Error::Format(format!(
            "nemo layer_norm_f16: out holds {} bytes, need {}",
            out.bytes(),
            sh.n * sh.rows * 2
        )));
    }
    if sh.rows == 0 {
        return Ok(());
    }
    batch.dispatch(
        "kernel_nemo_layer_norm_f16",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, x)
            .buf(2, w)
            .buf(3, b)
            .buf(4, out),
        Grid::Groups([sh.rows, 1, 1], [ROW_THREADS, 1, 1]),
    )
}

/// `kernel_nemo_l2_norm`, in place on each row of `x`:
/// `x *= 1 / sqrt(sum x^2 + eps)` (`build_gdn_l2_norm`, eps `1e-6`).
///
/// # Errors
/// A view too small for `sh`, zero-width rows, or a failed dispatch.
pub fn l2_norm(batch: &mut Batch<'_>, sh: Rows, x: View<'_>, eps: f32) -> Result<()> {
    let args = sh.args(eps)?;
    need(&x, sh.n * sh.rows, "x")?;
    if sh.rows == 0 {
        return Ok(());
    }
    batch.dispatch(
        "kernel_nemo_l2_norm",
        0,
        &Args::new().val(0, &args).buf(1, x),
        Grid::Groups([sh.rows, 1, 1], [ROW_THREADS, 1, 1]),
    )
}

/// The shape of an RMS norm: `tokens` tokens, each `groups` rows of `n`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RmsShape {
    pub n: usize,
    pub groups: usize,
    pub tokens: usize,
}

/// RMS norm, out of place: `out = x / sqrt(mean(x^2) + eps) * g` per row of
/// `n`, with `g` of `groups * n` f32 (group `s` of every token scaled by
/// `g[s*n..(s+1)*n]`; `groups = 1` is a plain RMS norm with one shared
/// weight, and the GDN output norm is `groups = heads`, `n = dv`). This is
/// [`crate::qwen4::ops::rms`] per row, run by Qwen4's
/// `kernel_qwen4_hc_norm_f32` with `n_hc = groups`, `n_tokens = tokens` and
/// no inject rows: its arguments and formula match exactly. `x` and `out`
/// must not overlap (refused with an error): its eight threadgroups per row each re-read the whole
/// row for the sum while the others write.
///
/// # Errors
/// A view too small for `sh`, an empty shape, or a failed dispatch.
pub fn rms_norm(
    batch: &mut Batch<'_>,
    sh: RmsShape,
    x: View<'_>,
    g: View<'_>,
    out: View<'_>,
    eps: f32,
) -> Result<()> {
    if sh.n == 0 || sh.groups == 0 {
        return Err(Error::Format(format!("nemo rms_norm bad shape {sh:?}")));
    }
    let total = sh.tokens * sh.groups * sh.n;
    need(&x, total, "x")?;
    need(&g, sh.groups * sh.n, "g")?;
    need(&out, total, "out")?;
    if x.overlaps(&out) {
        return Err(Error::Format(
            "nemo rms_norm: x and out overlap (not in place)".into(),
        ));
    }
    if sh.tokens == 0 {
        return Ok(());
    }
    let args = HcNormArgs {
        n_tokens: u32_of(sh.tokens, "tokens")?,
        n_embd: u32_of(sh.n, "n")?,
        n_hc: u32_of(sh.groups, "groups")?,
        n_inject: 0,
        eps,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    // With `n_inject = 0` the kernel never reads `w_inject` nor writes
    // `inj_part`; both are bound to valid views all the same.
    batch.dispatch(
        "kernel_qwen4_hc_norm_f32",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, x)
            .buf(2, g)
            .buf(3, g)
            .buf(4, out)
            .buf(5, out),
        Grid::Groups([sh.groups * RMS_CHUNKS, sh.tokens, 1], [128, 1, 1]),
    )
}
