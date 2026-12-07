// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The bandwidth probe of the Qwen4 Metal bench: a large copy through a
//! Metal blit encoder (`Batch::copy`, as `ds4_gpu_tensor_copy`), timed by
//! the command buffers' GPU clocks, plus `copy_f32` (`kernel_cpy_f32_f32`).
//! The decode ceiling is the measured bytes per second over
//! [`super::bytes_per_token`].

use crate::metal::{Args, Batch, Context, Grid, View, pod};
use crate::{Error, Result};

/// `ds4_metal_args_cpy` (`metal/cpy.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CpyArgs {
    nk0: i64,
    ne00: i64,
    ne01: i64,
    ne02: i64,
    ne03: i64,
    nb00: u64,
    nb01: u64,
    nb02: u64,
    nb03: u64,
    ne0: i64,
    ne1: i64,
    ne2: i64,
    ne3: i64,
    nb0: u64,
    nb1: u64,
    nb2: u64,
    nb3: u64,
}
// ds4_metal_args_cpy: 17 eight-byte fields.
const _: () = assert!(size_of::<CpyArgs>() == 136);
pod!(CpyArgs);

/// `ds4_gpu_cpy_threads`: the smallest power of two from 32 covering `n`,
/// within the pipeline's limit.
fn cpy_threads(n: usize, max_threads: usize) -> usize {
    let mut nth = 32;
    while nth < n && nth < max_threads {
        nth *= 2;
    }
    nth.min(max_threads).min(n).max(1)
}

/// `ds4_gpu_encode_cpy_f32_f32` (`ds4_metal.m` ~27160) on one plane of
/// contiguous rows: `rows` rows of `cols` f32 from `src` to `dst`.
///
/// # Errors
/// Empty or undersized views, or a Metal failure.
pub fn copy_f32(
    b: &mut Batch<'_>,
    dst: View<'_>,
    src: View<'_>,
    cols: usize,
    rows: usize,
) -> Result<()> {
    if cols == 0 || rows == 0 || !src.holds_f32(cols * rows) || !dst.holds_f32(cols * rows) {
        return Err(Error::Format("Metal f32 copy: bad arguments".into()));
    }
    let name = "kernel_cpy_f32_f32";
    let row = (cols * 4) as u64;
    let c = i64::try_from(cols).map_err(|_| Error::Format("copy width".into()))?;
    let r = i64::try_from(rows).map_err(|_| Error::Format("copy rows".into()))?;
    let args = CpyArgs {
        nk0: c,
        ne00: c,
        ne01: r,
        ne02: 1,
        ne03: 1,
        nb00: 4,
        nb01: row,
        nb02: row * rows as u64,
        nb03: row * rows as u64,
        ne0: c,
        ne1: r,
        ne2: 1,
        ne3: 1,
        nb0: 4,
        nb1: row,
        nb2: row * rows as u64,
        nb3: row * rows as u64,
    };
    let nth = cpy_threads(cols, b.context().max_threads(name, &[])?);
    b.dispatch(
        name,
        0,
        &Args::new().val(0, &args).buf(1, src).buf(2, dst),
        Grid::Groups([cols.div_ceil(nth) * rows, 1, 1], [nth, 1, 1]),
    )
}

/// One probe's result.
#[derive(Debug, Clone)]
pub struct Bandwidth {
    /// Bytes copied per run (each is read once and written once).
    pub bytes: u64,
    /// GPU seconds of each timed copy, in run order.
    pub seconds: Vec<f64>,
    /// `2 x bytes / median seconds`, in GB/s (10^9 bytes).
    pub gbs: f64,
}

/// Copies `bytes` (a multiple of 16 KiB) from one buffer to another
/// `warm + timed` times via a Metal blit (`Batch::copy`, as
/// `ds4_gpu_tensor_copy`) and reports the timed copies' GPU seconds and the
/// bandwidth of the median. Two buffers of `bytes` each are allocated.
///
/// (`kernel_cpy_f32_f32` is ALU-bound at ~100 GB/s on M5 Max because it
/// computes three 64-bit divisions per scalar float; the blit encoder
/// saturates the memory bus.)
///
/// # Errors
/// Bad sizes, an allocation failure, or a Metal failure.
pub fn bandwidth(ctx: &Context, bytes: usize, warm: usize, timed: usize) -> Result<Bandwidth> {
    const COLS: usize = 4096;
    if bytes == 0 || !bytes.is_multiple_of(COLS * 4) || timed == 0 {
        return Err(Error::Format("bandwidth probe: bad size".into()));
    }
    let a = ctx.buffer_lazy(bytes)?;
    let c = ctx.buffer_lazy(bytes)?;
    // The warm-ups touch every page of both buffers once.
    for i in 0..warm.max(2) {
        let mut b = ctx.batch()?;
        if i % 2 == 0 {
            b.copy(c.all(), a.all())?;
        } else {
            b.copy(a.all(), c.all())?;
        }
        b.finish()?;
    }
    let mut seconds = Vec::with_capacity(timed);
    for _ in 0..timed {
        let mut b = ctx.batch()?;
        b.copy(c.all(), a.all())?;
        #[expect(
            clippy::cast_precision_loss,
            reason = "GPU nanoseconds of one copy, far below 2^52"
        )]
        seconds.push(b.finish_gpu_ns()? as f64 / 1e9);
    }
    let mut sorted = seconds.clone();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    #[expect(clippy::cast_precision_loss, reason = "a byte count far below 2^52")]
    let gbs = 2.0 * bytes as f64 / median / 1e9;
    Ok(Bandwidth {
        bytes: bytes as u64,
        seconds,
        gbs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpy_threads_follows_the_c() {
        assert_eq!(cpy_threads(1, 1024), 1);
        assert_eq!(cpy_threads(33, 1024), 33);
        assert_eq!(cpy_threads(100, 1024), 100);
        assert_eq!(cpy_threads(4096, 1024), 1024);
        assert_eq!(cpy_threads(4096, 256), 256);
    }
}
