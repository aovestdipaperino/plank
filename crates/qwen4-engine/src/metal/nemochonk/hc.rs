// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Static hyper-connection read and write (`build_trunk`'s `read`/`write`
//! lambdas), the Metal side of [`crate::nemochonk::ops::hc_read`] and
//! [`crate::nemochonk::ops::hc_write`].
//!
//! The streams are `[T][n_embd * S]`, stream `s` of lane `d` at
//! `d * S + s`, as on the CPU.

use crate::metal::{Args, Batch, Grid, View, pod};
use crate::{Error, Result};

/// Most streams `kernel_nemo_hc_write` holds per thread
/// (`NEMO_HC_MAX_STREAMS`).
pub const MAX_STREAMS: usize = 8;

/// Threads per `kernel_nemo_hc_read` threadgroup (one per token): 512 keeps
/// up to 4096 lanes in 8 registers/thread so `streams` is read only once.
const READ_THREADS: usize = 512;

/// Threads per `kernel_nemo_hc_write` threadgroup (one thread per lane).
const WRITE_THREADS: usize = 256;

/// `nemo_hc_args` (`metal/nemochonk.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct HcArgs {
    n_embd: u32,
    n_stream: u32,
    n_tokens: u32,
    eps: f32,
}
const _: () = assert!(size_of::<HcArgs>() == 16);
pod!(HcArgs);

/// The shape of a stream bundle: `n_tokens` tokens of `n_embd` lanes, each
/// lane `n_stream` wide.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HcShape {
    pub n_embd: usize,
    pub n_stream: usize,
    pub n_tokens: usize,
}

impl HcShape {
    fn args(self, eps: f32) -> Result<HcArgs> {
        let u = |v: usize, what: &str| {
            u32::try_from(v).map_err(|_| Error::Format(format!("nemo hc {what} {v}")))
        };
        if self.n_stream == 0 || self.n_stream > MAX_STREAMS || self.n_embd == 0 {
            return Err(Error::Format(format!("nemo hc bad shape {self:?}")));
        }
        Ok(HcArgs {
            n_embd: u(self.n_embd, "n_embd")?,
            n_stream: u(self.n_stream, "n_stream")?,
            n_tokens: u(self.n_tokens, "n_tokens")?,
            eps,
        })
    }
}

/// Fails unless `v` holds `n` f32 values.
fn need(v: &View<'_>, n: usize, what: &str) -> Result<()> {
    if v.holds_f32(n) {
        Ok(())
    } else {
        Err(Error::Format(format!(
            "nemo hc {what}: {} bytes for {n} f32",
            v.bytes()
        )))
    }
}

/// `kernel_nemo_hc_read`: `out[t][d] = rms_norm(sum_s read[s] *
/// streams[t][d*S + s]) * norm[d]` with `eps` (`rms_eps`).
///
/// `streams` holds `T * n_embd * S` f32, `read` `S`, `norm` `n_embd`, and
/// `out` `T * n_embd`.
///
/// # Errors
/// A view too small for `sh`, a bad shape, or a failed dispatch.
pub fn hc_read(
    batch: &mut Batch<'_>,
    sh: HcShape,
    streams: View<'_>,
    read: View<'_>,
    norm: View<'_>,
    out: View<'_>,
    eps: f32,
) -> Result<()> {
    let args = sh.args(eps)?;
    need(&streams, sh.n_tokens * sh.n_embd * sh.n_stream, "streams")?;
    need(&read, sh.n_stream, "read")?;
    need(&norm, sh.n_embd, "norm")?;
    need(&out, sh.n_tokens * sh.n_embd, "out")?;
    if sh.n_tokens == 0 {
        return Ok(());
    }
    batch.dispatch(
        "kernel_nemo_hc_read",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, streams)
            .buf(2, read)
            .buf(3, norm)
            .buf(4, out),
        Grid::Groups([sh.n_tokens, 1, 1], [READ_THREADS, 1, 1]),
    )
}

/// `kernel_nemo_hc_write`, in place: `streams[t][d*S+i] = sum_k
/// mix[i*S+k] * streams[t][d*S+k] + write[i] * update[t][d]`.
///
/// `streams` holds `T * n_embd * S` f32, `mix` `S * S`, `write` `S`, and
/// `update` `T * n_embd`.
///
/// # Errors
/// A view too small for `sh`, a bad shape, or a failed dispatch.
pub fn hc_write(
    batch: &mut Batch<'_>,
    sh: HcShape,
    streams: View<'_>,
    mix: View<'_>,
    write: View<'_>,
    update: View<'_>,
) -> Result<()> {
    let args = sh.args(0.0)?;
    need(&streams, sh.n_tokens * sh.n_embd * sh.n_stream, "streams")?;
    need(&mix, sh.n_stream * sh.n_stream, "mix")?;
    need(&write, sh.n_stream, "write")?;
    need(&update, sh.n_tokens * sh.n_embd, "update")?;
    if sh.n_tokens == 0 {
        return Ok(());
    }
    batch.dispatch(
        "kernel_nemo_hc_write",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, streams)
            .buf(2, mix)
            .buf(3, write)
            .buf(4, update),
        Grid::Threads([sh.n_embd, sh.n_tokens, 1], [WRITE_THREADS, 1, 1]),
    )
}

/// Fused pair of [`hc_read`] calls from the same `streams` buffer: reads
/// `streams` once and writes both `out0` (`read0`/`norm0`) and `out1`
/// (`read1`/`norm1`).
///
/// # Errors
/// A view too small for `sh`, a bad shape, or a failed dispatch.
#[expect(clippy::too_many_arguments, reason = "two HC reads off one stream")]
pub fn hc_read_pair(
    batch: &mut Batch<'_>,
    sh: HcShape,
    streams: View<'_>,
    read0: View<'_>,
    norm0: View<'_>,
    out0: View<'_>,
    read1: View<'_>,
    norm1: View<'_>,
    out1: View<'_>,
    eps: f32,
) -> Result<()> {
    let args = sh.args(eps)?;
    need(&streams, sh.n_tokens * sh.n_embd * sh.n_stream, "streams")?;
    need(&read0, sh.n_stream, "read0")?;
    need(&norm0, sh.n_embd, "norm0")?;
    need(&out0, sh.n_tokens * sh.n_embd, "out0")?;
    need(&read1, sh.n_stream, "read1")?;
    need(&norm1, sh.n_embd, "norm1")?;
    need(&out1, sh.n_tokens * sh.n_embd, "out1")?;
    if sh.n_tokens == 0 {
        return Ok(());
    }
    batch.dispatch(
        "kernel_nemo_hc_read_pair",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, streams)
            .buf(2, read0)
            .buf(3, norm0)
            .buf(4, out0)
            .buf(5, read1)
            .buf(6, norm1)
            .buf(7, out1),
        Grid::Groups([sh.n_tokens, 1, 1], [READ_THREADS, 1, 1]),
    )
}

/// Fused [`hc_write`] (in-place update of `streams`) + [`hc_read`] (`read` /
/// `norm` -> `out`) in one pass over `streams`.
///
/// # Errors
/// A view too small for `sh`, a bad shape, or a failed dispatch.
#[expect(clippy::too_many_arguments, reason = "fused HC write + read")]
pub fn hc_write_read(
    batch: &mut Batch<'_>,
    sh: HcShape,
    streams: View<'_>,
    mix: View<'_>,
    write: View<'_>,
    update: View<'_>,
    read: View<'_>,
    norm: View<'_>,
    out: View<'_>,
    eps: f32,
) -> Result<()> {
    let args = sh.args(eps)?;
    need(&streams, sh.n_tokens * sh.n_embd * sh.n_stream, "streams")?;
    need(&mix, sh.n_stream * sh.n_stream, "mix")?;
    need(&write, sh.n_stream, "write")?;
    need(&update, sh.n_tokens * sh.n_embd, "update")?;
    need(&read, sh.n_stream, "read")?;
    need(&norm, sh.n_embd, "norm")?;
    need(&out, sh.n_tokens * sh.n_embd, "out")?;
    if sh.n_tokens == 0 {
        return Ok(());
    }
    batch.dispatch(
        "kernel_nemo_hc_write_read",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, streams)
            .buf(2, mix)
            .buf(3, write)
            .buf(4, update)
            .buf(5, read)
            .buf(6, norm)
            .buf(7, out),
        Grid::Groups([sh.n_tokens, 1, 1], [READ_THREADS, 1, 1]),
    )
}
