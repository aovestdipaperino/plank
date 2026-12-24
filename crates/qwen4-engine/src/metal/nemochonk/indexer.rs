// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The lightning indexer on Metal: the Metal side of
//! [`crate::nemochonk::indexer`] and of the indexer-key half of
//! [`crate::nemochonk::attn::step`].
//!
//! Per attention block and call of `t` tokens at `pos0..`:
//!
//! 1. [`store_keys`]: `LayerNorm(idx_k x)` (`indexer_k_norm`/`_b`) written
//!    straight into rows `pos0..pos0 + t` of [`AttnCache::idx_k`], for every
//!    token, whether or not the selection is active.
//! 2. Only when [`active`] (`pos0 + t > idx_top_k`, the CPU's "more than
//!    `idx_top_k` cached positions after the append"): [`scale_weights`] on
//!    `idx_proj(x)`, then [`select`], which runs [`scores`] and [`top_k`]
//!    and fills an [`attn::Sel`] of stride `idx_top_k`. Otherwise attention
//!    runs dense (`sel` `None`).
//!
//! The projections (`idx_k`, `idx_q_b` over `LayerNorm(x)` with
//! `indexer_q_norm`/`_b`, `idx_proj` over the raw `x`) are the graph's job,
//! as they are for the GDN and attention blocks.
//!
//! **Scores** reuse `kernel_glm_indexer_scores_tiled_f32`
//! (`metal/dsv4_misc.metal`) with `scale = 1`, `cache_f16 = 0` and
//! `row_group_size = 1`: it accumulates `max(q_h . k, 0) * w[h]` over the
//! heads in order, exactly the CPU's [`indexer::scores`] once the weights
//! carry the `1/sqrt(dim*heads)` prescale ([`scale_weights`], the same single
//! f32 multiply). Its dot products are simdgroup f32 matrix products, so
//! they round differently from the CPU's sequential sums (about 1e-7 of the
//! scale). Keys past a token's own position score `-inf`. Its tile width is
//! hard-coded to 128, so `idx_dim` must be 128.
//!
//! **Top-k** is `kernel_nemo_idx_topk`, exact: a radix select over
//! order-preserving u32 keys (NaN as `-inf`, `-0` as `+0`), then a
//! compaction in index order, so each row comes out ascending and a tie
//! goes to the lower position, as [`indexer::select_scores`].
//!
//! The selection guarantees the attention contract (checked by
//! [`check_sel`] in the tests): every position is below the cache's cap and
//! at most the token's own position, and `n[tok] <= stride`.
//!
//! Every dispatch here shares scratch across token tiles, so these run on a
//! serial batch, never inside a deferred-barrier region.

use super::attn::Sel;
use super::cache::AttnCache;
use super::norm::{self, Rows};
use crate::metal::{Args, Batch, Buffer, Context, Grid, View, pod};
use crate::nemochonk::config::Config;
use crate::nemochonk::indexer;
use crate::{Error, Result};

/// The key width `kernel_glm_indexer_scores_tiled_f32` is built for.
pub const IDX_DIM: usize = 128;

/// Score tile of the reused kernel: keys and tokens per threadgroup.
const SCORE_ROWS: usize = 32;
const SCORE_TOKENS: usize = 8;
/// Its threadgroup memory: q `[8][128]`, keys `[32][128]`, dots `[8][32]`.
const SCORE_TG_MEM: usize =
    (SCORE_TOKENS * IDX_DIM + SCORE_ROWS * IDX_DIM + SCORE_TOKENS * SCORE_ROWS) * 4;

/// Threads per top-k threadgroup (one per token row; at most 32 simdgroups).
const TOPK_THREADS: usize = 1024;

/// `ds4_metal_args_glm_indexer_scores_batch` (`metal/dsv4_misc.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct ScoresArgs {
    n_rows: u32,
    n_tokens: u32,
    n_head: u32,
    head_dim: u32,
    pos0: u32,
    cache_f16: u32,
    row_group_size: u32,
    pad0: u32,
    q_token_stride: u64,
    q_head_stride: u64,
    weights_token_stride: u64,
    score_token_stride: u64,
    scale: f32,
    pad1: u32,
}
const _: () = assert!(size_of::<ScoresArgs>() == 72);
pod!(ScoresArgs);

/// `nemo_idx_topk_args` (`metal/nemochonk.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct TopkArgs {
    n_rows: u32,
    n_tokens: u32,
    pos0: u32,
    k: u32,
    sel_stride: u32,
    score_stride: u32,
    pad0: u32,
    pad1: u32,
}
const _: () = assert!(size_of::<TopkArgs>() == 32);
pod!(TopkArgs);

/// `nemo_idx_wscale_args` (`metal/nemochonk.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct WscaleArgs {
    n: u32,
    scale: f32,
    pad0: u32,
    pad1: u32,
}
const _: () = assert!(size_of::<WscaleArgs>() == 16);
pod!(WscaleArgs);

fn u32_of(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Format(format!("nemo indexer {what} {v}")))
}

fn u64_of(v: usize) -> u64 {
    v as u64
}

fn need(v: &View<'_>, n: usize, what: &str) -> Result<()> {
    if v.holds_f32(n) {
        Ok(())
    } else {
        Err(Error::Format(format!(
            "nemo indexer {what}: {} bytes for {n} values",
            v.bytes()
        )))
    }
}

fn check_dims(cfg: &Config, cache: &AttnCache) -> Result<()> {
    if cfg.idx_dim != IDX_DIM || cache.idx_dim() != IDX_DIM || cfg.idx_heads == 0 {
        return Err(Error::Format(format!(
            "nemo indexer: unsupported shape {} heads of {} (cache rows {}; needs {IDX_DIM})",
            cfg.idx_heads,
            cfg.idx_dim,
            cache.idx_dim()
        )));
    }
    Ok(())
}

/// Whether a call of `t` tokens at `pos0..` selects: the cache then holds
/// more than `idx_top_k` positions (the CPU's `cache.len() + 1 > idx_top_k`
/// at the last token). While false, attention runs dense.
#[must_use]
pub const fn active(cfg: &Config, pos0: usize, t: usize) -> bool {
    active_at(cfg.idx_top_k, pos0, t)
}

const fn active_at(top_k: usize, pos0: usize, t: usize) -> bool {
    pos0 + t > top_k
}

/// The scores of up to `tile` tokens over up to `cap` positions, reused
/// for each token tile of a call.
#[derive(Debug)]
pub struct Scratch {
    /// f32 `[tile][cap]` (row stride per call: its `n_rows`).
    scores: Buffer,
    cap: usize,
    tile: usize,
}

impl Scratch {
    /// Scores for `tile` tokens over `cap` positions (`4 * tile * cap`
    /// bytes, lazily committed).
    ///
    /// # Errors
    /// A zero size or a failed allocation.
    pub fn new(ctx: &Context, cap: usize, tile: usize) -> Result<Self> {
        let bytes = cap
            .checked_mul(tile)
            .and_then(|n| n.checked_mul(4))
            .filter(|&b| b > 0)
            .ok_or_else(|| Error::Format(format!("nemo indexer Scratch: cap {cap} tile {tile}")))?;
        Ok(Self {
            scores: ctx.buffer_lazy(bytes)?,
            cap,
            tile,
        })
    }

    /// The score buffer.
    #[must_use]
    pub fn scores(&self) -> View<'_> {
        self.scores.all()
    }

    /// Tokens per tile.
    #[must_use]
    pub const fn tile(&self) -> usize {
        self.tile
    }
}

/// `LayerNorm` (`ln_eps`) of the `t` raw indexer keys `ik` (`[t][idx_dim]`,
/// `idx_k x`) into rows `pos0..pos0 + t` of `cache.idx_k`.
///
/// # Errors
/// An unsupported width, rows past the cache, a view too small, `ik`
/// overlapping the cache, or a failed dispatch.
#[expect(clippy::too_many_arguments, reason = "the indexer-key interface")]
pub fn store_keys(
    batch: &mut Batch<'_>,
    cfg: &Config,
    cache: &AttnCache,
    ik: View<'_>,
    norm_w: View<'_>,
    norm_b: View<'_>,
    pos0: usize,
    t: usize,
) -> Result<()> {
    check_dims(cfg, cache)?;
    if pos0 + t > cache.cap() {
        return Err(Error::Format(format!(
            "nemo indexer store_keys: rows {pos0}..{} past a cap of {}",
            pos0 + t,
            cache.cap()
        )));
    }
    need(&ik, t * IDX_DIM, "ik")?;
    if ik.overlaps(&cache.idx_k.all()) {
        return Err(Error::Format(
            "nemo indexer store_keys: ik overlaps the cache".into(),
        ));
    }
    let elem = cache.idx_elem_bytes();
    let rows = cache
        .idx_k
        .all()
        .sub(pos0 * IDX_DIM * elem, t * IDX_DIM * elem);
    let sh = Rows {
        n: IDX_DIM,
        rows: t,
    };
    if cache.idx_f16() {
        norm::layer_norm_f16(batch, sh, ik, norm_w, norm_b, rows, cfg.ln_eps)
    } else {
        norm::layer_norm(batch, sh, ik, norm_w, norm_b, rows, cfg.ln_eps)
    }
}

/// In place, `w *= 1/sqrt(idx_dim * idx_heads)` on the `t` tokens'
/// `idx_proj(x)` rows (`[t][idx_heads]`), as [`indexer::weight_scale`].
///
/// # Errors
/// A view too small, or a failed dispatch.
pub fn scale_weights(batch: &mut Batch<'_>, cfg: &Config, w: View<'_>, t: usize) -> Result<()> {
    let n = t * cfg.idx_heads;
    need(&w, n, "weights")?;
    if n == 0 {
        return Ok(());
    }
    let args = WscaleArgs {
        n: u32_of(n, "weights")?,
        scale: indexer::weight_scale(cfg),
        pad0: 0,
        pad1: 0,
    };
    batch.dispatch(
        "kernel_nemo_idx_wscale",
        0,
        &Args::new().val(0, &args).buf(1, w),
        Grid::Groups([n.div_ceil(64), 1, 1], [64, 1, 1]),
    )
}

/// The indexer scores of `t` query tokens at `pos0..` over the cached keys
/// `0..pos0 + t`: `out[tok][j] = sum_h max(q[tok][h] . idx_k[j], 0) *
/// w[tok][h]` for `j <= pos0 + tok`, `-inf` after. `q` is
/// `[t][idx_heads][idx_dim]`, `w` `[t][idx_heads]` (scaled), `out`
/// `[t][pos0 + t]`.
///
/// # Errors
/// An unsupported width, positions past the cache, a view too small, `out`
/// overlapping an input, or a failed dispatch.
#[expect(clippy::too_many_arguments, reason = "the indexer interface")]
pub fn scores(
    batch: &mut Batch<'_>,
    cfg: &Config,
    cache: &AttnCache,
    q: View<'_>,
    w: View<'_>,
    out: View<'_>,
    pos0: usize,
    t: usize,
) -> Result<()> {
    check_dims(cfg, cache)?;
    let heads = cfg.idx_heads;
    let n_rows = pos0 + t;
    if n_rows > cache.cap() {
        return Err(Error::Format(format!(
            "nemo indexer scores: positions through {n_rows} past a cap of {}",
            cache.cap()
        )));
    }
    need(&q, t * heads * IDX_DIM, "q")?;
    need(&w, t * heads, "weights")?;
    need(&out, t * n_rows, "scores")?;
    for (name, v) in [("q", q), ("weights", w), ("idx_k", cache.idx_k.all())] {
        if out.overlaps(&v) {
            return Err(Error::Format(format!(
                "nemo indexer scores: out overlaps {name}"
            )));
        }
    }
    if t == 0 {
        return Ok(());
    }
    let args = ScoresArgs {
        n_rows: u32_of(n_rows, "rows")?,
        n_tokens: u32_of(t, "tokens")?,
        n_head: u32_of(heads, "heads")?,
        head_dim: u32_of(IDX_DIM, "dim")?,
        pos0: u32_of(pos0, "pos0")?,
        cache_f16: u32::from(cache.idx_f16()),
        row_group_size: 1,
        pad0: 0,
        q_token_stride: u64_of(heads * IDX_DIM * 4),
        q_head_stride: u64_of(IDX_DIM * 4),
        weights_token_stride: u64_of(heads * 4),
        score_token_stride: u64_of(n_rows * 4),
        scale: 1.0,
        pad1: 0,
    };
    batch.dispatch(
        "kernel_glm_indexer_scores_tiled_f32",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, q)
            .buf(2, w)
            .buf(3, cache.idx_k.all())
            .buf(4, out)
            .tg_mem(SCORE_TG_MEM),
        Grid::Groups(
            [n_rows.div_ceil(SCORE_ROWS), t.div_ceil(SCORE_TOKENS), 1],
            [128, 1, 1],
        ),
    )
}

/// The exact top `k` of each token's visible scores into `sel`: token
/// `tok` (position `pos0 + tok`) ranks `scores[tok][0..=pos0 + tok]`
/// (`scores` is `[t][n_rows]`, `n_rows <= cap`), keeps every position when
/// there are at most `k`, and writes them ascending with their count to
/// `sel` row `tok`, as [`indexer::select_scores`].
///
/// # Errors
/// `k` zero or past `sel.stride`, `n_rows` past `cap` or short of
/// `pos0 + t`, a view too small, `sel` overlapping the scores, or a failed
/// dispatch.
#[expect(clippy::too_many_arguments, reason = "the top-k interface")]
pub fn top_k(
    batch: &mut Batch<'_>,
    scores: View<'_>,
    sel: &Sel<'_>,
    n_rows: usize,
    cap: usize,
    pos0: usize,
    t: usize,
    k: usize,
) -> Result<()> {
    if k == 0 || k > sel.stride {
        return Err(Error::Format(format!(
            "nemo indexer top_k: k {k} for a selection stride of {}",
            sel.stride
        )));
    }
    if n_rows > cap || n_rows < pos0 + t {
        return Err(Error::Format(format!(
            "nemo indexer top_k: {n_rows} score rows for positions through {} (cap {cap})",
            pos0 + t
        )));
    }
    need(&scores, t * n_rows, "scores")?;
    need(&sel.tokens, t * sel.stride, "sel tokens")?;
    need(&sel.n, t, "sel n")?;
    for (name, v) in [("sel tokens", sel.tokens), ("sel n", sel.n)] {
        if v.overlaps(&scores) {
            return Err(Error::Format(format!(
                "nemo indexer top_k: {name} overlaps the scores"
            )));
        }
    }
    if sel.tokens.overlaps(&sel.n) {
        return Err(Error::Format(
            "nemo indexer top_k: sel tokens overlaps sel n".into(),
        ));
    }
    if t == 0 {
        return Ok(());
    }
    let args = TopkArgs {
        n_rows: u32_of(n_rows, "rows")?,
        n_tokens: u32_of(t, "tokens")?,
        pos0: u32_of(pos0, "pos0")?,
        k: u32_of(k, "k")?,
        sel_stride: u32_of(sel.stride, "stride")?,
        score_stride: u32_of(n_rows, "score stride")?,
        pad0: 0,
        pad1: 0,
    };
    let threads = batch
        .context()
        .max_threads("kernel_nemo_idx_topk", &[])?
        .min(TOPK_THREADS)
        / 32
        * 32;
    batch.dispatch(
        "kernel_nemo_idx_topk",
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, scores)
            .buf(2, sel.tokens)
            .buf(3, sel.n),
        Grid::Groups([t, 1, 1], [threads.max(32), 1, 1]),
    )
}

/// The lightning indexer for `t` tokens at `pos0..`: when [`active`],
/// [`scores`] and [`top_k`] (`k = idx_top_k`) tile by tile through
/// `scratch`, filling `sel`, and returns `true`; otherwise dispatches
/// nothing and returns `false` (attend dense). `q` is
/// `[t][idx_heads][idx_dim]`, `w` `[t][idx_heads]` already scaled
/// ([`scale_weights`]), and the cache must hold rows `0..pos0 + t`
/// ([`store_keys`]).
///
/// # Errors
/// As [`scores`] and [`top_k`]; `sel.stride` below `idx_top_k`, or
/// `pos0 + t` past the scratch's cap.
#[expect(clippy::too_many_arguments, reason = "the indexer interface")]
pub fn select(
    batch: &mut Batch<'_>,
    cfg: &Config,
    scratch: &Scratch,
    cache: &AttnCache,
    q: View<'_>,
    w: View<'_>,
    sel: &Sel<'_>,
    pos0: usize,
    t: usize,
) -> Result<bool> {
    check_dims(cfg, cache)?;
    if !active(cfg, pos0, t) {
        return Ok(false);
    }
    let heads = cfg.idx_heads;
    let k = cfg.idx_top_k;
    if sel.stride < k {
        return Err(Error::Format(format!(
            "nemo indexer select: stride {} below idx_top_k {k}",
            sel.stride
        )));
    }
    if pos0 + t > scratch.cap || pos0 + t > cache.cap() {
        return Err(Error::Format(format!(
            "nemo indexer select: positions through {} past the scratch's {} or the cache's {}",
            pos0 + t,
            scratch.cap,
            cache.cap()
        )));
    }
    need(&q, t * heads * IDX_DIM, "q")?;
    need(&w, t * heads, "weights")?;
    need(&sel.tokens, t * sel.stride, "sel tokens")?;
    need(&sel.n, t, "sel n")?;
    let mut t0 = 0;
    while t0 < t {
        let tt = scratch.tile.min(t - t0);
        let n_rows = pos0 + t0 + tt;
        let out = scratch.scores.all().sub(0, tt * n_rows * 4);
        scores(
            batch,
            cfg,
            cache,
            q.sub(t0 * heads * IDX_DIM * 4, tt * heads * IDX_DIM * 4),
            w.sub(t0 * heads * 4, tt * heads * 4),
            out,
            pos0 + t0,
            tt,
        )?;
        let rows = Sel {
            tokens: sel.tokens.sub(t0 * sel.stride * 4, tt * sel.stride * 4),
            n: sel.n.sub(t0 * 4, tt * 4),
            stride: sel.stride,
        };
        top_k(batch, out, &rows, n_rows, cache.cap(), pos0 + t0, tt, k)?;
        t0 += tt;
    }
    Ok(true)
}

/// The attention contract of a selection read back from the GPU: for each
/// of the `t` tokens, `n[tok] <= stride`, and its positions strictly
/// ascending, below `cap` and at most `pos0 + tok`.
///
/// # Errors
/// The first violation, named.
pub fn check_sel(tokens: &[i32], n: &[u32], stride: usize, pos0: usize, cap: usize) -> Result<()> {
    let bad = |m: String| Err(Error::Format(format!("nemo indexer selection: {m}")));
    for (tok, &cnt) in n.iter().enumerate() {
        let cnt = cnt as usize;
        if cnt > stride {
            return bad(format!("token {tok} lists {cnt} past a stride of {stride}"));
        }
        let Some(row) = tokens.get(tok * stride..tok * stride + cnt) else {
            return bad(format!("token {tok}: rows missing"));
        };
        let mut prev: Option<i32> = None;
        for &p in row {
            let ok = usize::try_from(p).is_ok_and(|p| p < cap && p <= pos0 + tok);
            if !ok {
                return bad(format!(
                    "token {tok} lists {p} (pos {}, cap {cap})",
                    pos0 + tok
                ));
            }
            if prev.is_some_and(|q| q >= p) {
                return bad(format!("token {tok} lists {p} after {prev:?}"));
            }
            prev = Some(p);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_sel_names_every_broken_rule() {
        // Two tokens at positions 4 and 5, stride 3, cap 6.
        let ok = check_sel(&[0, 2, 4, 1, 3, 5], &[3, 3], 3, 4, 6);
        assert!(ok.is_ok(), "{ok:?}");
        // Garbage past n is ignored.
        assert!(check_sel(&[0, 9, 9, 5, 9, 9], &[1, 1], 3, 4, 6).is_ok());
        let err = |r: Result<()>| format!("{}", r.unwrap_err());
        assert!(err(check_sel(&[0, 1, 2, 0], &[4], 3, 4, 6)).contains("stride"));
        assert!(err(check_sel(&[0, 5, 0], &[2], 3, 4, 6)).contains("lists 5"));
        assert!(err(check_sel(&[0, 1, 2, 0, 1, 6], &[3, 3], 3, 4, 7)).contains("lists 6"));
        assert!(err(check_sel(&[0, 1, 9], &[3], 3, 20, 6)).contains("cap 6"));
        assert!(err(check_sel(&[-1], &[1], 1, 4, 6)).contains("lists -1"));
        assert!(err(check_sel(&[2, 1], &[2], 2, 4, 6)).contains("after"));
        assert!(err(check_sel(&[2, 2], &[2], 2, 4, 6)).contains("after"));
    }

    #[test]
    fn activation_is_more_than_top_k_after_the_append() {
        assert!(!active_at(4, 0, 4));
        assert!(!active_at(4, 3, 1));
        assert!(active_at(4, 4, 1));
        assert!(active_at(4, 0, 5));
        assert!(active_at(4, 2, 3));
    }
}
