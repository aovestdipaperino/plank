// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `NoPE` multi-query attention after its input projections: the Metal side of
//! [`crate::nemochonk::attn::attend`] and
//! [`crate::nemochonk::attn::attend_kept`], over the f16 cache of
//! [`super::cache::AttnCache`].
//!
//! `NemoChonk`'s attention has no q/k norm, no `RoPE` and no gate
//! (`build_mqa`), so the only new kernel is `kernel_nemo_kv_store`, the f16
//! append. The attention itself reuses Qwen4's gated kernels unchanged,
//! with a constant gate of [`GATE_OPEN`], for which `qwen4_sigmoid` returns
//! exactly `1.0f` (its `x >= 0` branch computes `1 / (1 + exp(-x))`, and
//! `exp(-1e30)` is `0`), so the gate multiplies every output by one, bit for
//! bit:
//!
//! - `t > 8`: `kernel_qwen4_attn_mm` (`_nax` on M5 with the tensor API), one
//!   threadgroup per token, every query head of the KV head as two 8-row
//!   tiles, so up to 16 query heads.
//! - `t <= 8`: per token, `kernel_qwen4_attn_decode_npt8` with key splits and
//!   `kernel_qwen4_attn_merge_npt8` (`_wide_` on M5). That kernel holds at
//!   most `QWEN4_ATTN_NSG * QWEN4_ATTN_HPS` = 12 query heads per KV head; a
//!   larger group (16 on the real model) silently leaves heads unwritten, so
//!   the heads are dispatched in chunks of at most 12 (two of 8 for 16), each
//!   chunk an `n_head`-sized view of `q`, the gate and `out`. A chunk's view
//!   is only valid for one token (the kernel strides tokens by its
//!   `n_head`), hence one dispatch per token.
//!
//! The selection (`use_sel`) is the lightning indexer's: row `tok` of
//! `tokens` lists `n[tok]` cached positions, each at most `pos0 + tok`.

use super::cache::AttnCache;
use crate::metal::qwen4::args::AttnDecodeArgs;
use crate::metal::{Args, Batch, Buffer, Context, Grid, View, pod};
use crate::nemochonk::config::Config;
use crate::{Error, Result};

/// The K/V width the reused kernels are built for (`attn_mm` hard-codes it,
/// the decode tile is instantiated for `NPT` 8).
pub const HEAD_DIM: usize = 256;

/// The gate value that makes `qwen4_sigmoid` exactly `1.0f`.
pub const GATE_OPEN: f32 = 1e30;

/// Most query heads `attn_mm` holds per KV head (two 8-row tiles).
const MAX_HEADS: usize = 16;

/// Most query heads the decode tile holds per KV head
/// (`QWEN4_ATTN_NSG * QWEN4_ATTN_HPS`).
const DECODE_MAX_HEADS: usize = 12;

/// Simdgroups per threadgroup of the decode tile (`QWEN4_ATTN_NSG`).
const ATTN_NSG: usize = 4;

/// Keys per split, and the most splits (Qwen4's `SPLIT_KEYS` and
/// `ATTN_MAX_SPLITS`).
const SPLIT_KEYS: usize = 32;
const MAX_SPLITS: usize = 64;

/// Above this many tokens, `attn_mm` (Qwen4's switch point).
const MM_MIN_TOKENS: usize = 8;

/// `nemo_kv_store_args` (`metal/nemochonk.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct KvStoreArgs {
    n_tokens: u32,
    dim: u32,
    pos0: u32,
    pad0: u32,
}
const _: () = assert!(size_of::<KvStoreArgs>() == 16);
pod!(KvStoreArgs);

fn u32_of(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Format(format!("nemo attn {what} {v}")))
}

/// The shapes the reused kernels support.
fn check_cfg(cfg: &Config) -> Result<()> {
    if cfg.head_dim == HEAD_DIM && (1..=MAX_HEADS).contains(&cfg.n_head) {
        Ok(())
    } else {
        Err(Error::Format(format!(
            "nemo attn: unsupported shape n_head {} head_dim {} (needs 1..={MAX_HEADS} heads of {HEAD_DIM})",
            cfg.n_head, cfg.head_dim
        )))
    }
}

/// The query-head chunks of the decode path: `(first head, heads)`, at most
/// [`DECODE_MAX_HEADS`] each, as even as possible.
fn head_chunks(n_head: usize) -> Vec<(usize, usize)> {
    let n = n_head.div_ceil(DECODE_MAX_HEADS);
    let per = n_head.div_ceil(n);
    (0..n_head)
        .step_by(per)
        .map(|h0| (h0, per.min(n_head - h0)))
        .collect()
}

/// The constant gate and the split partials the reused kernels need, for up
/// to `cap_tokens` tokens per call.
#[derive(Debug)]
pub struct Scratch {
    /// `[cap_tokens][n_head * head_dim]` f32, every value [`GATE_OPEN`].
    gate: Buffer,
    /// `[MAX_SPLITS][chunk heads][2 + head_dim]` f32.
    part: Buffer,
    cap_tokens: usize,
}

impl Scratch {
    /// Buffers for `cfg`'s heads and up to `cap_tokens` tokens per call.
    ///
    /// # Errors
    /// An unsupported shape, `cap_tokens == 0`, or a failed allocation.
    pub fn new(ctx: &Context, cfg: &Config, cap_tokens: usize) -> Result<Self> {
        check_cfg(cfg)?;
        if cap_tokens == 0 {
            return Err(Error::Format("nemo attn Scratch: cap_tokens 0".into()));
        }
        let q_dim = cfg.n_head * cfg.head_dim;
        let chunk = head_chunks(cfg.n_head)
            .iter()
            .map(|c| c.1)
            .max()
            .unwrap_or(1);
        Ok(Self {
            gate: ctx.buffer_f32(&vec![GATE_OPEN; cap_tokens * q_dim])?,
            part: ctx.buffer(MAX_SPLITS * chunk * (2 + cfg.head_dim) * 4)?,
            cap_tokens,
        })
    }

    /// Most tokens per call.
    #[must_use]
    pub const fn cap_tokens(&self) -> usize {
        self.cap_tokens
    }

    /// The constant gate buffer.
    #[must_use]
    pub fn gate(&self) -> View<'_> {
        self.gate.all()
    }
}

/// The positions each token attends: row `tok` of `tokens` (`[t][stride]`
/// i32) lists `n[tok]` (`[t]` u32) cached positions, each `<= pos0 + tok`;
/// entries past `n[tok]` are ignored.
#[derive(Debug, Clone, Copy)]
pub struct Sel<'a> {
    pub tokens: View<'a>,
    pub n: View<'a>,
    pub stride: usize,
}

/// Appends `t` rows of `k` and `v` (`[t][head_dim]` f32) to `cache` at rows
/// `pos0..pos0 + t`, as f16.
///
/// # Errors
/// A row past the cache, a view too small, or a failed dispatch. Nothing is
/// dispatched for `t == 0`.
pub fn store_kv(
    batch: &mut Batch<'_>,
    cache: &AttnCache,
    k: View<'_>,
    v: View<'_>,
    pos0: usize,
    t: usize,
) -> Result<()> {
    let dim = cache.head_dim();
    if pos0 + t > cache.cap() {
        return Err(Error::Format(format!(
            "nemo attn store_kv: rows {pos0}..{} past a cap of {}",
            pos0 + t,
            cache.cap()
        )));
    }
    if !k.holds_f32(t * dim) || !v.holds_f32(t * dim) {
        return Err(Error::Format(format!(
            "nemo attn store_kv: k {} / v {} bytes for {t} rows of {dim}",
            k.bytes(),
            v.bytes()
        )));
    }
    if t == 0 {
        return Ok(());
    }
    let args = KvStoreArgs {
        n_tokens: u32_of(t, "tokens")?,
        dim: u32_of(dim, "dim")?,
        pos0: u32_of(pos0, "pos0")?,
        pad0: 0,
    };
    batch.dispatch(
        "kernel_nemo_kv_store",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, k)
            .buf(2, v)
            .buf(3, cache.k.all())
            .buf(4, cache.v.all()),
        Grid::Groups([(t * dim).div_ceil(256), 1, 1], [256, 1, 1]),
    )
}

/// Every view large enough for `t` tokens, and `out` clear of the inputs.
#[expect(clippy::too_many_arguments, reason = "the attention interface")]
fn check_views(
    cfg: &Config,
    scratch: &Scratch,
    cache: &AttnCache,
    q: View<'_>,
    sel: Option<&Sel<'_>>,
    out: View<'_>,
    pos0: usize,
    t: usize,
) -> Result<()> {
    let q_dim = cfg.n_head * cfg.head_dim;
    if cache.head_dim() != cfg.head_dim {
        return Err(Error::Format(format!(
            "nemo attn: cache rows of {} for head_dim {}",
            cache.head_dim(),
            cfg.head_dim
        )));
    }
    if t > scratch.cap_tokens {
        return Err(Error::Format(format!(
            "nemo attn: {t} tokens past the scratch's {}",
            scratch.cap_tokens
        )));
    }
    if pos0 + t > cache.cap() {
        return Err(Error::Format(format!(
            "nemo attn: positions through {} past a cap of {}",
            pos0 + t,
            cache.cap()
        )));
    }
    if !q.holds_f32(t * q_dim) {
        return Err(Error::Format(format!("nemo attn q: {} bytes", q.bytes())));
    }
    if !out.holds_f32(t * q_dim) {
        return Err(Error::Format(format!(
            "nemo attn out: {} bytes",
            out.bytes()
        )));
    }
    if let Some(s) = sel
        && (s.stride == 0 || !s.tokens.holds_f32(t * s.stride) || !s.n.holds_f32(t))
    {
        return Err(Error::Format(format!(
            "nemo attn sel: stride {} tokens {} n {} bytes",
            s.stride,
            s.tokens.bytes(),
            s.n.bytes()
        )));
    }
    let mut inputs = vec![
        ("q", q),
        ("gate", scratch.gate.all()),
        ("part", scratch.part.all()),
        ("k cache", cache.k.all()),
        ("v cache", cache.v.all()),
    ];
    if let Some(s) = sel {
        inputs.push(("sel tokens", s.tokens));
        inputs.push(("sel n", s.n));
    }
    for (name, v) in inputs {
        if out.overlaps(&v) {
            return Err(Error::Format(format!("nemo attn: out overlaps {name}")));
        }
    }
    Ok(())
}

/// Softmax attention of `t` tokens' queries (`q`, `[t][n_head][head_dim]`)
/// over `cache`, with scale `1/sqrt(head_dim)`: token `tok` attends every
/// position `0..=pos0 + tok` (`sel` `None`, causal), or the positions `sel`
/// lists for it. Writes `out` (`[t][n_head][head_dim]`, pre-`wo`).
///
/// The cache must already hold rows `0..pos0 + t` ([`store_kv`]).
///
/// Must not run on a batch whose barriers are deferred (`Batch::overlap` on
/// a concurrent batch): every head chunk and token reuses the scratch's
/// split partials, which race unless each dispatch follows the last.
///
/// # Errors
/// An unsupported shape, a view too small, `out` overlapping an input, or a
/// failed dispatch. Nothing is dispatched for `t == 0`.
#[expect(clippy::too_many_arguments, reason = "the attention interface")]
pub fn attend(
    batch: &mut Batch<'_>,
    cfg: &Config,
    scratch: &Scratch,
    cache: &AttnCache,
    q: View<'_>,
    sel: Option<&Sel<'_>>,
    out: View<'_>,
    pos0: usize,
    t: usize,
) -> Result<()> {
    check_cfg(cfg)?;
    check_views(cfg, scratch, cache, q, sel, out, pos0, t)?;
    if t == 0 {
        return Ok(());
    }
    let (h, d) = (cfg.n_head, cfg.head_dim);
    let scale =
        1.0 / f32::from(u16::try_from(d).map_err(|_| Error::Format("head_dim".into()))?).sqrt();
    let stride = sel.map_or(0, |s| s.stride);
    let base = AttnDecodeArgs {
        n_tokens: u32_of(t, "tokens")?,
        n_head: u32_of(h, "n_head")?,
        n_head_kv: 1,
        head_dim: u32_of(d, "head_dim")?,
        pos0: u32_of(pos0, "pos0")?,
        use_sel: u32::from(sel.is_some()),
        sel_stride: u32_of(stride, "sel_stride")?,
        scale,
        n_splits: 1,
        keys_per_split: 0,
        pad0: 0,
        pad1: 0,
    };
    let gate = scratch.gate.all();
    if t > MM_MIN_TOKENS {
        let (sel_v, n_v) = sel.map_or((q, q), |s| (s.tokens, s.n));
        let ctx = batch.context();
        let kernel = if ctx.tensor_api() && ctx.is_m5() {
            "kernel_qwen4_attn_mm_nax"
        } else {
            "kernel_qwen4_attn_mm"
        };
        return batch.dispatch(
            kernel,
            0,
            &Args::new()
                .val(0, &base)
                .buf(1, q)
                .buf(2, gate)
                .buf(3, cache.k.all())
                .buf(4, cache.v.all())
                .buf(5, sel_v)
                .buf(6, n_v)
                .buf(7, out),
            Grid::Groups([1, t, 1], [128, 1, 1]),
        );
    }
    for tok in 0..t {
        let rows = sel.map(|s| {
            (
                s.tokens.sub(tok * stride * 4, stride * 4),
                s.n.sub(tok * 4, 4),
            )
        });
        let at = tok * h * d;
        decode_token(
            batch,
            scratch,
            cache,
            &base,
            q.f32s(at, h * d),
            out.f32s(at, h * d),
            rows,
            pos0 + tok,
        )?;
    }
    Ok(())
}

/// One token at position `pos` through `kernel_qwen4_attn_decode_npt8`
/// with key splits, its query heads in chunks the tile holds, and the merge
/// when there is more than one split. `q` and `out` are the token's
/// `[n_head][head_dim]` rows; `rows` its selection row and count.
#[expect(clippy::too_many_arguments, reason = "one token of attend")]
fn decode_token(
    batch: &mut Batch<'_>,
    scratch: &Scratch,
    cache: &AttnCache,
    base: &AttnDecodeArgs,
    q: View<'_>,
    out: View<'_>,
    rows: Option<(View<'_>, View<'_>)>,
    pos: usize,
) -> Result<()> {
    let (h, d) = (base.n_head as usize, base.head_dim as usize);
    let n_keys = if rows.is_some() {
        base.sel_stride as usize
    } else {
        pos + 1
    };
    let n_splits = n_keys.div_ceil(SPLIT_KEYS).clamp(1, MAX_SPLITS);
    let keys_per_split = n_keys.div_ceil(n_splits);
    let (sel_v, n_v) = rows.unwrap_or((q, q));
    let wide = batch.context().is_m5();
    let part = scratch.part.all();
    for (h0, hn) in head_chunks(h) {
        let (q_c, g_c, o_c) = (
            q.f32s(h0 * d, hn * d),
            scratch.gate.all().f32s(h0 * d, hn * d),
            out.f32s(h0 * d, hn * d),
        );
        let args = AttnDecodeArgs {
            n_tokens: 1,
            n_head: u32_of(hn, "chunk heads")?,
            pos0: u32_of(pos, "pos")?,
            n_splits: u32_of(n_splits, "splits")?,
            keys_per_split: u32_of(keys_per_split, "keys per split")?,
            ..*base
        };
        batch.dispatch(
            "kernel_qwen4_attn_decode_npt8",
            0,
            &Args::new()
                .val(0, &args)
                .buf(1, q_c)
                .buf(2, g_c)
                .buf(3, cache.k.all())
                .buf(4, cache.v.all())
                .buf(5, sel_v)
                .buf(6, n_v)
                .buf(7, o_c)
                .buf(8, if n_splits > 1 { part } else { o_c }),
            Grid::Groups([n_splits, 1, 1], [32 * ATTN_NSG, 1, 1]),
        )?;
        if n_splits == 1 {
            continue;
        }
        let merge = Args::new()
            .val(0, &args)
            .buf(1, part)
            .buf(2, g_c)
            .buf(3, o_c);
        let (kernel, threads) = if wide {
            ("kernel_qwen4_attn_merge_wide_npt8", d)
        } else {
            ("kernel_qwen4_attn_merge_npt8", 32)
        };
        batch.dispatch(kernel, 0, &merge, Grid::Groups([hn, 1, 1], [threads, 1, 1]))?;
    }
    Ok(())
}

/// [`store_kv`] then [`attend`]: one attention block's middle for `t`
/// tokens at `pos0..`, its projections already run.
///
/// # Errors
/// As [`store_kv`] and [`attend`]; every check runs before any dispatch.
#[expect(clippy::too_many_arguments, reason = "the attention interface")]
pub fn step(
    batch: &mut Batch<'_>,
    cfg: &Config,
    scratch: &Scratch,
    cache: &AttnCache,
    q: View<'_>,
    k: View<'_>,
    v: View<'_>,
    sel: Option<&Sel<'_>>,
    out: View<'_>,
    pos0: usize,
    t: usize,
) -> Result<()> {
    check_cfg(cfg)?;
    check_views(cfg, scratch, cache, q, sel, out, pos0, t)?;
    store_kv(batch, cache, k, v, pos0, t)?;
    attend(batch, cfg, scratch, cache, q, sel, out, pos0, t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_chunks_fit_the_decode_tile() {
        assert_eq!(head_chunks(16), vec![(0, 8), (8, 8)]);
        assert_eq!(head_chunks(12), vec![(0, 12)]);
        assert_eq!(head_chunks(2), vec![(0, 2)]);
        assert_eq!(head_chunks(13), vec![(0, 7), (7, 6)]);
    }

    #[test]
    fn the_open_gate_is_exactly_one_in_the_kernels_formula() {
        // `qwen4_sigmoid`'s `x >= 0` branch, in f32.
        let e = (-GATE_OPEN).exp();
        assert_eq!((1.0f32 / (1.0 + e)).to_bits(), 1.0f32.to_bits());
    }
}
