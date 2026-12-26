// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The `NemoChonk` forward pass on Metal: the CPU's
//! [`forward::step`](crate::nemochonk::forward::step) for `t >= 1` tokens per
//! call, one serial [`Batch`] per call.
//!
//! Per call: each token's embedding row is read host-side
//! ([`EmbdRows`](crate::nemochonk::model::EmbdRows)) and copied into its
//! `n_stream` hyper-connection streams; then every block, in the CPU's
//! order:
//!
//! 1. `hc_read(attn_read)` into `cur`;
//! 2. for a latent `MoE` block, `hc_read(moe.read)` into `routed`, before the
//!    mixer writes back;
//! 3. the mixer into `upd`: the GDN (`wq`/`wk`/`wv` packed into each token's
//!    qkv row, `beta`, `alpha`, `wg`, [`gdn::mix`], `wo`) or the attention
//!    (`wq`/`wk`/`wv`, `idx_k`; the f16 K/V append and the indexer keys; past
//!    `idx_top_k` the indexer query `idx_q_b(LayerNorm(cur))`, its weights
//!    `idx_proj(cur)` scaled, the selection; [`attn::attend`]; `wo`);
//! 4. `hc_write(attn_write)`;
//! 5. with an FFN, `hc_read(ffn_read)`, the `MoE` or dense FFN, and
//!    `hc_write(ffn_write)`;
//!
//! then, on the last token, `hc_read(head_read, output_norm)` and the
//! output head.
//!
//! Every view handed to a projection is sliced to exactly `t` rows, so the
//! kernel path depends on `t` alone. Everything runs on a serial batch:
//! [`attn::attend`] and [`indexer::select`] reuse their scratch between
//! dispatches.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use super::attn::{self, Sel};
use super::cache::{AttnCache, KvCache, block_bytes_per_token};
use super::gdn::{self, MixW, Proj};
use super::hc::{HcShape, hc_read, hc_read_pair, hc_write, hc_write_read};
use super::indexer;
use super::moe;
use super::norm::{self, RmsShape, Rows};
use super::weights::{self, AttnRes, FfnRes, GdnRes, MixerRes, MtpRes, NemoWeights, QkvRes};
use crate::metal::qwen4::args::{ArgmaxArgs, DirectionalSteeringProjectArgs};
use crate::metal::qwen4::dense::{gemv, gemv_rows, q8_pair};
use crate::metal::{Args, Batch, Buffer, Context, Grid, View, pod};
use crate::nemochonk::config::{Config, Ffn, Mixer};
use crate::nemochonk::model::Model;
use crate::nemochonk::session::ckpt_bytes;
use crate::qwen4::model::WType;
use crate::qwen4::session::SessionConfig;
use crate::qwen4::steering::SteeringConfig;
use crate::{Error, Result};

/// Tokens per forward call unless the caller picks another chunk.
pub const DEFAULT_CHUNK: usize = 2048;
/// Most tokens per call: `kernel_qwen4_conv_stream` indexes the qkv rows
/// with a 32-bit `uint` (`t * gdn_channels`), which wraps past about 254K
/// tokens on the shipped file; this keeps a call far below that.
pub const MAX_CHUNK: usize = 4096;
/// Tokens per indexer score tile ([`indexer::Scratch`]): 64 keeps all 8
/// `SCORE_TOKENS=8` tiles concurrent in one dispatch and fills the GPU in
/// `kernel_nemo_idx_topk` instead of 8 serial tiles.
const IDX_TILE: usize = 64;
/// Maximum speculative draft tokens per verify step (`kernel_nemo_gdn_scan_snap`
/// captures up to 3 intermediate snapshots, so `T = 1 + K <= 4`).
pub const MAX_SPEC_DRAFTS: usize = 3;
/// Maximum tokens in a single verify batch (`1` committed + [`MAX_SPEC_DRAFTS`]).
pub const MAX_VERIFY_TOKENS: usize = MAX_SPEC_DRAFTS + 1;
/// Default number of speculative drafts per step (`PLANK_NEMO_MTP_K`).
/// `K = 2` is the `MoE` bandwidth sweet spot on `NemoChonk` 95B-A7B (~2.37 tok/step
/// vs `K = 3`'s steeper active-expert DRAM cost).
pub const DEFAULT_MTP_K: usize = 2;
/// Default number of leading `output.weight` rows evaluated during MTP
/// drafting (`PLANK_NEMO_MTP_DRAFT_ROWS`; `0` or `>= n_vocab` evaluates all
/// rows — Tekken places common tokens across the full 262k vocabulary).
pub const DEFAULT_MTP_DRAFT_ROWS: usize = 0;
/// Most slots one [`NemoGraph::fanout_driver`] batches into a single GPU pass.
pub const MAX_FANOUT_ROWS: usize = 32;
/// Tile depth for MTP KV catch-up during long prefills.
const MTP_PREFILL_TILE: usize = 256;

fn mtp_enabled_from_env() -> bool {
    std::env::var("PLANK_NEMO_MTP").map_or(true, |v| v != "0")
}

fn mtp_draft_k_from_env() -> usize {
    std::env::var("PLANK_NEMO_MTP_K")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map_or(DEFAULT_MTP_K, |k| k.clamp(1, MAX_SPEC_DRAFTS))
}

fn mtp_draft_rows_from_env(n_vocab: usize) -> usize {
    match std::env::var("PLANK_NEMO_MTP_DRAFT_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        Some(0) | None => n_vocab,
        Some(r) => r.min(n_vocab).max(1),
    }
}

/// Whether `NemoGraph::run` uses GPU-resident `Q8_0` embedding lookup
/// (default on; `PLANK_NEMO_GPU_EMBD=0` falls back to host `pread` + scatter).
fn gpu_embd_enabled() -> bool {
    std::env::var("PLANK_NEMO_GPU_EMBD").map_or(true, |v| v != "0")
}

/// `PLANK_NEMO_TIMING` level: `0` off, `1` zero-sync per-op GPU/wall/MTP
/// counters, `2` per-stage GPU kernel breakdown (inserts stage syncs).
fn nemo_timing_level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        std::env::var("PLANK_NEMO_TIMING")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map_or(0, |n| u8::try_from(n.min(2)).unwrap_or(2))
    })
}

fn elapsed_ns(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

#[derive(Debug, Default)]
struct OpCounters {
    calls: AtomicU64,
    tokens: AtomicU64,
    stage_ns: AtomicU64,
    encode_ns: AtomicU64,
    gpu_ns: AtomicU64,
    wall_ns: AtomicU64,
    read_ns: AtomicU64,
}

impl OpCounters {
    fn record(&self, tokens: usize, stage: u64, encode: u64, gpu: u64, wall: u64, read: u64) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.tokens.fetch_add(tokens as u64, Ordering::Relaxed);
        self.stage_ns.fetch_add(stage, Ordering::Relaxed);
        self.encode_ns.fetch_add(encode, Ordering::Relaxed);
        self.gpu_ns.fetch_add(gpu, Ordering::Relaxed);
        self.wall_ns.fetch_add(wall, Ordering::Relaxed);
        self.read_ns.fetch_add(read, Ordering::Relaxed);
    }

    fn format_row(&self, name: &str) -> Option<String> {
        let calls = self.calls.load(Ordering::Relaxed);
        if calls == 0 {
            return None;
        }
        let toks = self.tokens.load(Ordering::Relaxed);
        #[expect(clippy::cast_precision_loss, reason = "diagnostic timing report")]
        let ms = |a: &AtomicU64| a.load(Ordering::Relaxed) as f64 / 1e6;
        let (st, en, gp, wa, rd) = (
            ms(&self.stage_ns),
            ms(&self.encode_ns),
            ms(&self.gpu_ns),
            ms(&self.wall_ns),
            ms(&self.read_ns),
        );
        #[expect(clippy::cast_precision_loss, reason = "diagnostic timing report")]
        let c = calls as f64;
        #[expect(clippy::cast_precision_loss, reason = "diagnostic timing report")]
        let tps = if wa > 0.0 {
            toks as f64 / (wa / 1000.0)
        } else {
            0.0
        };
        let overhead = (wa - gp).max(0.0);
        Some(format!(
            "{name:<12} calls={calls:>5} toks={toks:>7} wall={wa:>8.1}ms gpu={gp:>8.1}ms ({:.1}%) \
             avg_gpu={:>6.2}ms stage={st:>6.1}ms enc={en:>6.1}ms sync={overhead:>6.1}ms read={rd:>5.1}ms eff={tps:>6.1} tok/s",
            if wa > 0.0 { 100.0 * gp / wa } else { 0.0 },
            gp / c,
        ))
    }
}

#[derive(Debug, Default)]
struct StageCounters {
    mtp_draft: AtomicU64,
    hc: AtomicU64,
    gdn_proj: AtomicU64,
    gdn_mix: AtomicU64,
    attn_proj: AtomicU64,
    attn_core: AtomicU64,
    moe: AtomicU64,
    dense: AtomicU64,
    head: AtomicU64,
}

#[derive(Debug, Default)]
struct NemoProf {
    prefill: OpCounters,
    decode: OpCounters,
    verify: OpCounters,
    fanout: OpCounters,
    mtp_commits: AtomicU64,
    mtp_accepted: AtomicU64,
    mtp_proposed: AtomicU64,
    stages: StageCounters,
}

static NEMO_PROF: OnceLock<NemoProf> = OnceLock::new();

fn prof() -> &'static NemoProf {
    NEMO_PROF.get_or_init(NemoProf::default)
}

fn finish_stage(batch: &mut Batch<'_>, slot: &AtomicU64) -> Result<()> {
    let ns = batch.sync_gpu_ns()?;
    slot.fetch_add(ns, Ordering::Relaxed);
    Ok(())
}

fn dump_nemo_prof() {
    if nemo_timing_level() == 0 {
        return;
    }
    let p = prof();
    let mut lines = vec!["=== PLANK_NEMO_TIMING summary ===".to_owned()];
    for (name, op) in [
        ("prefill", &p.prefill),
        ("decode", &p.decode),
        ("spec_verify", &p.verify),
        ("fanout", &p.fanout),
    ] {
        if let Some(row) = op.format_row(name) {
            lines.push(row);
        }
    }
    let commits = p.mtp_commits.load(Ordering::Relaxed);
    if commits > 0 {
        let acc = p.mtp_accepted.load(Ordering::Relaxed);
        let prop = p.mtp_proposed.load(Ordering::Relaxed);
        #[expect(clippy::cast_precision_loss, reason = "diagnostic timing report")]
        let avg_acc = acc as f64 / commits as f64;
        #[expect(clippy::cast_precision_loss, reason = "diagnostic timing report")]
        let draft_accept_pct = if prop > 0 {
            100.0 * acc.saturating_sub(commits) as f64 / prop as f64
        } else {
            0.0
        };
        lines.push(format!(
            "mtp_accept   commits={commits} accepted_toks={acc} drafts_proposed={prop} avg_toks/step={avg_acc:.2} draft_accept={draft_accept_pct:.1}%"
        ));
    }
    if nemo_timing_level() >= 2 {
        let items = [
            ("mtp_draft", p.stages.mtp_draft.load(Ordering::Relaxed)),
            ("hc", p.stages.hc.load(Ordering::Relaxed)),
            ("gdn_proj", p.stages.gdn_proj.load(Ordering::Relaxed)),
            ("gdn_mix", p.stages.gdn_mix.load(Ordering::Relaxed)),
            ("attn_proj", p.stages.attn_proj.load(Ordering::Relaxed)),
            ("attn_core", p.stages.attn_core.load(Ordering::Relaxed)),
            ("moe", p.stages.moe.load(Ordering::Relaxed)),
            ("dense", p.stages.dense.load(Ordering::Relaxed)),
            ("head", p.stages.head.load(Ordering::Relaxed)),
        ];
        let total: u64 = items.iter().map(|(_, v)| *v).sum();
        if total > 0 {
            lines.push("--- per-stage GPU time (PLANK_NEMO_TIMING=2) ---".to_owned());
            for (name, ns) in items {
                #[expect(clippy::cast_precision_loss, reason = "diagnostic timing report")]
                let ms = ns as f64 / 1e6;
                #[expect(clippy::cast_precision_loss, reason = "diagnostic timing report")]
                let pct = 100.0 * ns as f64 / total as f64;
                lines.push(format!("  {name:<10} {ms:>9.2} ms  ({pct:>5.1}%)"));
            }
            #[expect(clippy::cast_precision_loss, reason = "diagnostic timing report")]
            let tot_ms = total as f64 / 1e6;
            lines.push(format!("  {:<10} {tot_ms:>9.2} ms  (100.0%)", "TOTAL"));
        }
    }
    let report = lines.join("\n") + "\n";
    if let Ok(path) = std::env::var("PLANK_NEMO_TIMING_LOG")
        && !path.is_empty()
    {
        let _ = std::fs::write(path, &report);
    } else {
        eprint!("{report}");
    }
}

/// `nemo_mtp_prep_args` (`metal/nemochonk.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct MtpPrepArgs {
    n_embd: u32,
    n_tokens: u32,
    eps: f32,
    pad0: u32,
}
const _: () = assert!(size_of::<MtpPrepArgs>() == 16);
pod!(MtpPrepArgs);

/// `nemo_draft_q4_args` (`metal/nemochonk.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct DraftQ4Args {
    in_dim: u32,
    out_rows: u32,
    row_bytes: u32,
    pad0: u32,
}
const _: () = assert!(size_of::<DraftQ4Args>() == 16);
pod!(DraftQ4Args);

/// `nemo_embd_args` (`metal/nemochonk.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct EmbdArgs {
    n_embd: u32,
    n_stream: u32,
    n_tokens: u32,
    n_vocab: u32,
    row_bytes: u32,
    pad0: u32,
}
const _: () = assert!(size_of::<EmbdArgs>() == 24);
pod!(EmbdArgs);

/// `nemo_steer_streams_args` (`metal/nemochonk.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct SteerStreamsArgs {
    n_embd: u32,
    n_stream: u32,
    n_tokens: u32,
    layer: u32,
    n_threads: u32,
    scale: f32,
}
const _: () = assert!(size_of::<SteerStreamsArgs>() == 24);
pod!(SteerStreamsArgs);

const STEER_ROWS_KERNEL: &str = "kernel_dsv4_directional_steering_project_f32";
const STEER_STREAMS_KERNEL: &str = "kernel_nemo_steer_streams";

/// Host-side checkpoint of the MTP state (`NemoMetalCkpt`).
#[derive(Debug, Clone)]
pub struct MtpCkpt {
    pub pos: usize,
    pub pending_h: Vec<f32>,
    pub catchup_toks: Vec<u32>,
    pub catchup_h: Vec<f32>,
}

/// Device state and scratch for `blk.{n_layer}` MTP speculative decoding.
/// Allocated only when `NemoWeights::mtp` is present.
#[derive(Debug)]
struct MtpGraphState {
    kv: AttnCache,
    pos: usize,
    base_pos_after_tok: usize,
    /// Per-slot GDN state snapshots captured during [`NemoGraph::forward_verify`].
    snap_s: [Vec<Option<Buffer>>; MAX_SPEC_DRAFTS],
    /// Per-slot GDN conv snapshots captured during [`NemoGraph::forward_verify`].
    snap_conv: [Vec<Option<Buffer>>; MAX_SPEC_DRAFTS],
    snap_pos0: usize,
    snap_n: usize,
    /// Last committed trunk post-`output_norm` hidden state `[n_embd]`.
    pending_h: Buffer,
    /// Deferred accepted tokens not yet written to `kv` (at most `MAX_SPEC_DRAFTS`).
    catchup_toks: Vec<u32>,
    /// Embeddings for `catchup_toks`, `[MAX_SPEC_DRAFTS][n_embd]`.
    catchup_e: Buffer,
    /// Paired trunk hidden states for `catchup_toks`, `[MAX_SPEC_DRAFTS][n_embd]`.
    catchup_h: Buffer,
    /// Draft tokens currently awaiting `spec_commit`.
    pending_drafts: Vec<u32>,
    /// Number of valid rows in `verify_heads` / `verify_logits` (0 when idle).
    verify_slots: usize,
    /// Trunk post-`output_norm` hidden states for the active verify batch `[MAX_VERIFY_TOKENS][n_embd]`.
    verify_heads: Buffer,
    /// Logits for the active verify batch `[MAX_VERIFY_TOKENS][n_vocab]`.
    verify_logits: Buffer,
    /// Argmax token ids for the active verify batch `[MAX_VERIFY_TOKENS]` i32.
    verify_argmax_idx: Buffer,
    /// GPU-resident `[tok, d_0, ..., d_{K-1}]` token ids for single-batch
    /// speculative draft + verify (`[MAX_VERIFY_TOKENS]` i32).
    spec_toks: Buffer,
    /// Embeddings buffer for prefill MTP catch-up / single-step draft `[chunk][n_embd]`.
    e: Buffer,
    /// Concatenated `[rms(e)*enorm | rms(h)*hnorm]` `[tile][2*n_embd]`.
    cat: Buffer,
    /// `eh_proj` output `[tile][n_embd]`.
    x: Buffer,
    /// Post-attention residual `[n_embd]` (T=1 draft step).
    res: Buffer,
    /// Post-`shared_head_norm` MTP hidden state `[n_embd]` (chained across multi-step drafts).
    h_out: Buffer,
    /// Tile depth for prefill KV catch-up (`<= chunk`).
    tile: usize,
}

impl MtpGraphState {
    fn new(ctx: &Context, c: &Config, cap: usize, chunk: usize) -> Result<Self> {
        let kv = AttnCache::new(ctx, cap, c.head_dim, c.idx_dim)?;
        let s_bytes = (c.gdn_heads * c.gdn_dv * c.gdn_dk * 4).max(16);
        let c_bytes = (c.gdn_conv.saturating_sub(1) * c.gdn_channels() * 4).max(16);
        let alloc_snaps = |bytes: usize| -> Result<[Vec<Option<Buffer>>; MAX_SPEC_DRAFTS]> {
            let mut arr: Vec<Vec<Option<Buffer>>> = Vec::with_capacity(MAX_SPEC_DRAFTS);
            for _ in 0..MAX_SPEC_DRAFTS {
                let mut v = Vec::with_capacity(c.n_layer);
                for m in &c.mixers {
                    match m {
                        Mixer::Gdn => v.push(Some(ctx.buffer_lazy(bytes)?)),
                        Mixer::Attn => v.push(None),
                    }
                }
                arr.push(v);
            }
            arr.try_into()
                .map_err(|_| Error::Format("nemo mtp: snap array shape".into()))
        };
        let snap_s = alloc_snaps(s_bytes)?;
        let snap_conv = alloc_snaps(c_bytes)?;
        let e = c.n_embd;
        let tile = MTP_PREFILL_TILE.min(chunk).max(MAX_VERIFY_TOKENS);
        let pending_h = ctx.buffer((e * 4).max(16))?;
        pending_h.zero();
        Ok(Self {
            kv,
            pos: 0,
            base_pos_after_tok: 0,
            snap_s,
            snap_conv,
            snap_pos0: 0,
            snap_n: 0,
            pending_h,
            catchup_toks: Vec::with_capacity(MAX_SPEC_DRAFTS),
            catchup_e: ctx.buffer_lazy((MAX_SPEC_DRAFTS * e * 4).max(16))?,
            catchup_h: ctx.buffer_lazy((MAX_SPEC_DRAFTS * e * 4).max(16))?,
            pending_drafts: Vec::with_capacity(MAX_SPEC_DRAFTS),
            verify_slots: 0,
            verify_heads: ctx.buffer_lazy((MAX_VERIFY_TOKENS * e * 4).max(16))?,
            verify_logits: ctx.buffer_lazy((MAX_VERIFY_TOKENS * c.n_vocab * 4).max(16))?,
            verify_argmax_idx: ctx.buffer_lazy(MAX_VERIFY_TOKENS * 4)?,
            spec_toks: ctx.buffer_lazy(MAX_VERIFY_TOKENS * 4)?,
            e: ctx.buffer_lazy((chunk * e * 4).max(16))?,
            cat: ctx.buffer_lazy((tile * 2 * e * 4).max(16))?,
            x: ctx.buffer_lazy((tile * e * 4).max(16))?,
            res: ctx.buffer_lazy((e * 4).max(16))?,
            h_out: ctx.buffer_lazy((e * 4).max(16))?,
            tile,
        })
    }

    fn reset(&mut self) {
        self.pos = 0;
        self.base_pos_after_tok = 0;
        self.snap_pos0 = 0;
        self.snap_n = 0;
        self.pending_h.zero();
        self.catchup_toks.clear();
        self.pending_drafts.clear();
        self.verify_slots = 0;
    }

    fn invalidate(&mut self) {
        self.snap_n = 0;
        self.verify_slots = 0;
        self.pending_drafts.clear();
    }
}

/// What a forward call reads back.
#[derive(Debug)]
pub enum Out<'a> {
    /// Nothing: the output head does not run.
    None,
    /// The last token's logits, left in the graph's logits buffer
    /// ([`NemoGraph::logits`]).
    LastInPlace,
    /// The last token's `n_vocab` logits, copied.
    Last(&'a mut [f32]),
    /// The argmax of the last token's logits ([`argmax`]'s rule).
    Argmax(&'a mut u32),
}

/// `nemo_pack_args` (`metal/nemochonk.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct PackArgs {
    n_tokens: u32,
    n: u32,
    dst_stride: u32,
    dst_off: u32,
}
const _: () = assert!(size_of::<PackArgs>() == 16);
pod!(PackArgs);

fn u32_of(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Format(format!("nemo graph: {what} {v} past u32")))
}

/// Columns `[off, off + n)` of each of `t` rows `stride` wide in `dst`
/// take the `t` packed rows of `src` (`kernel_nemo_pack_cols`).
fn pack_cols(
    b: &mut Batch<'_>,
    src: View<'_>,
    dst: View<'_>,
    t: usize,
    n: usize,
    stride: usize,
    off: usize,
) -> Result<()> {
    if off + n > stride || !src.holds_f32(t * n) || !dst.holds_f32(t * stride) {
        return Err(Error::Format("nemo pack_cols: bad shape".into()));
    }
    let args = PackArgs {
        n_tokens: u32_of(t, "tokens")?,
        n: u32_of(n, "width")?,
        dst_stride: u32_of(stride, "stride")?,
        dst_off: u32_of(off, "offset")?,
    };
    b.dispatch(
        "kernel_nemo_pack_cols",
        0,
        &Args::new().val(0, &args).buf(1, src).buf(2, dst),
        Grid::Threads([n, t, 1], [256, 1, 1]),
    )
}

/// Per-call working buffers, `chunk` tokens deep.
#[derive(Debug)]
struct Scratch {
    streams: Buffer,
    cur: Buffer,
    routed: Buffer,
    upd: Buffer,
    xn: Buffer,
    // GDN
    qkv: Buffer,
    packed: Option<Buffer>,
    beta: Buffer,
    alpha: Buffer,
    gate: Buffer,
    mixed: Buffer,
    // attention
    aq: Buffer,
    ak: Buffer,
    av: Buffer,
    aik: Buffer,
    iq: Buffer,
    iw: Buffer,
    att: Buffer,
    sel_tok: Buffer,
    sel_n: Buffer,
    // head
    head: Buffer,
    logits: Buffer,
    argmax_tmp: Buffer,
    argmax_idx: Buffer,
    tok_ids: Buffer,
    attn: attn::Scratch,
    idx: indexer::Scratch,
    moe: moe::Scratch,
}

/// f32 counts of every [`Scratch`] buffer, in declaration order (excluding
/// optional `packed`, which is only allocated if a GDN block's `q`/`k`/`v`
/// tensors did not fuse).
fn scratch_floats(c: &Config, chunk: usize) -> [usize; 21] {
    let e = c.n_embd;
    let gh = c.gdn_heads;
    let r = c.householder;
    [
        chunk * e * c.n_stream,
        chunk * e,
        chunk * e,
        chunk * e,
        chunk * e,
        chunk * c.gdn_channels(),
        chunk * gh * r,
        chunk * gh,
        chunk * gh * c.gdn_dv,
        chunk * gh * c.gdn_dv,
        chunk * c.n_head * c.head_dim,
        chunk * c.head_dim,
        chunk * c.head_dim,
        chunk * c.idx_dim,
        chunk * c.idx_heads * c.idx_dim,
        chunk * c.idx_heads,
        chunk * c.n_head * c.head_dim,
        chunk * c.idx_top_k,
        chunk,
        e,
        c.n_vocab,
    ]
}

impl Scratch {
    fn new(ctx: &Context, c: &Config, cap: usize, chunk: usize, need_packed: bool) -> Result<Self> {
        Self::new_with_head_rows(ctx, c, cap, chunk, 1, need_packed)
    }

    fn new_with_head_rows(
        ctx: &Context,
        c: &Config,
        cap: usize,
        chunk: usize,
        head_rows: usize,
        need_packed: bool,
    ) -> Result<Self> {
        let n = scratch_floats(c, chunk);
        let f = |i: usize| ctx.buffer_lazy(n[i].max(4) * 4);
        let packed = if need_packed {
            Some(ctx.buffer_lazy((chunk * c.gdn_channels()).max(4) * 4)?)
        } else {
            None
        };
        Ok(Self {
            streams: f(0)?,
            cur: f(1)?,
            routed: f(2)?,
            upd: f(3)?,
            xn: f(4)?,
            qkv: f(5)?,
            packed,
            beta: f(6)?,
            alpha: f(7)?,
            gate: f(8)?,
            mixed: f(9)?,
            aq: f(10)?,
            ak: f(11)?,
            av: f(12)?,
            aik: f(13)?,
            iq: f(14)?,
            iw: f(15)?,
            att: f(16)?,
            sel_tok: f(17)?,
            sel_n: f(18)?,
            head: ctx.buffer_lazy((head_rows * c.n_embd).max(4) * 4)?,
            logits: ctx.buffer_lazy((head_rows * c.n_vocab).max(4) * 4)?,
            argmax_tmp: ctx.buffer_lazy(c.n_vocab.div_ceil(4096).max(1) * 8)?,
            argmax_idx: ctx.buffer_lazy((head_rows * 4).max(16))?,
            tok_ids: ctx.buffer_lazy((chunk * 4).max(16))?,
            attn: attn::Scratch::new(ctx, c, chunk)?,
            idx: indexer::Scratch::new(ctx, cap, IDX_TILE.min(chunk))?,
            moe: moe::Scratch::new(ctx, c, chunk)?,
        })
    }
}

/// Bytes a graph of `cap` positions and `chunk` tokens per call holds on
/// top of the weights, for a session keeping the default
/// [`SessionConfig::CHECKPOINTS`] checkpoints: [`extra_bytes_for`] with that
/// count.
#[must_use]
pub fn extra_bytes(c: &Config, cap: usize, chunk: usize) -> u64 {
    extra_bytes_for(c, cap, chunk, SessionConfig::CHECKPOINTS)
}

/// Bytes a graph of `cap` positions and `chunk` tokens per call holds on
/// top of the weights, for a session keeping `checkpoints` recurrent
/// checkpoints: the KV cache, the recurrent state, `checkpoints + 1`
/// checkpoints of it (the session saves a new one before it evicts), and
/// the scratch (the reused modules' scratch estimated from their shapes).
/// The working-set check of [`weights::load`] adds it.
#[must_use]
pub fn extra_bytes_for(c: &Config, cap: usize, chunk: usize, checkpoints: usize) -> u64 {
    extra_bytes_for_mtp(c, cap, chunk, checkpoints, false)
}

/// As [`extra_bytes_for`], additionally counting the MTP `AttnCache`,
/// speculative GDN rollback snapshots, and verify/catch-up scratch when
/// `has_mtp` is true.
#[must_use]
pub fn extra_bytes_for_mtp(
    c: &Config,
    cap: usize,
    chunk: usize,
    checkpoints: usize,
    has_mtp: bool,
) -> u64 {
    let kv = KvCache::bytes_per_token(c) * cap;
    let state = ckpt_bytes(c) * (2 + checkpoints);
    let own: usize = scratch_floats(c, chunk).iter().sum::<usize>() * 4;
    let widest = c
        .ffns
        .iter()
        .map(|f| match f {
            Ffn::Dense(w) | Ffn::Moe(w) => *w,
            Ffn::None => 0,
        })
        .max()
        .unwrap_or(0);
    let moe_width = c
        .ffns
        .iter()
        .map(|f| match f {
            Ffn::Moe(w) => *w,
            Ffn::None | Ffn::Dense(_) => 0,
        })
        .max()
        .unwrap_or(0);
    let k = c.n_expert_used;
    let moe = (chunk
        * (2 * c.n_expert
            + 2 * k
            + 3 * c.latent
            + k * moe_width
            + k * c.latent
            + widest
            + 2 * c.n_embd)
        + c.n_expert)
        * 4
        // NAX f16 `mid_half` handoff (`[chunk][k][moe_width]` f16).
        + chunk * k * moe_width * 2;
    // Constant gate plus one token's split partials (at most 64 splits of
    // `head_dim + 2`).
    let attn = chunk * c.n_head * c.head_dim * 4 + c.n_head * 64 * (c.head_dim + 2) * 4;
    let idx = IDX_TILE.min(chunk) * cap * 4;
    let mtp = if has_mtp {
        let tile = MTP_PREFILL_TILE.min(chunk).max(MAX_VERIFY_TOKENS);
        block_bytes_per_token(c.head_dim, c.idx_dim) * cap
            + MAX_SPEC_DRAFTS * ckpt_bytes(c)
            + (chunk * c.n_embd
                + tile * 3 * c.n_embd
                + (2 * MAX_SPEC_DRAFTS + 3 + MAX_VERIFY_TOKENS) * c.n_embd
                + MAX_VERIFY_TOKENS * c.n_vocab)
                * 4
    } else {
        0
    };
    (kv + state + own + moe + attn + idx + mtp) as u64
}

/// The `NemoChonk` model resident on Metal, with its KV cache, recurrent
/// state and scratch, at a position.
#[derive(Debug)]
pub struct NemoGraph {
    ctx: Arc<Context>,
    cfg: Config,
    w: Arc<NemoWeights>,
    kv: KvCache,
    /// Per block: the GDN state `[h][dv][dk]` (`None` on attention blocks).
    gdn_s: Vec<Option<Buffer>>,
    /// Per block: the GDN conv history `[conv-1][channels]`.
    gdn_conv: Vec<Option<Buffer>>,
    s: Scratch,
    mtp: Option<MtpGraphState>,
    steering: Option<(SteeringConfig, Buffer)>,
    pos: usize,
    cap: usize,
    chunk: usize,
    is_primary: bool,
}

impl Drop for NemoGraph {
    fn drop(&mut self) {
        if self.is_primary {
            dump_nemo_prof();
        }
    }
}

impl NemoGraph {
    /// Loads `model`'s weights and allocates a graph of `cap` positions
    /// (never more than the header's `context_length`) running at most
    /// `chunk` tokens per call.
    ///
    /// # Errors
    /// A zero `cap`, a `chunk` outside `1..=MAX_CHUNK`, weights plus
    /// [`extra_bytes`] past the working set, or a load or allocation failure.
    pub fn open(ctx: Arc<Context>, model: &Model, cap: usize, chunk: usize) -> Result<Self> {
        Self::open_for(ctx, model, cap, chunk, SessionConfig::CHECKPOINTS)
    }

    /// As [`Self::open`], for a session keeping `checkpoints` recurrent
    /// checkpoints: the working-set check counts them
    /// ([`extra_bytes_for`]).
    ///
    /// # Errors
    /// As [`Self::open`].
    pub fn open_for(
        ctx: Arc<Context>,
        model: &Model,
        cap: usize,
        chunk: usize,
        checkpoints: usize,
    ) -> Result<Self> {
        let cfg = model.config().clone();
        let cap = cap.min(cfg.n_ctx);
        Self::check_shape(cap, chunk)?;
        let chunk = chunk.min(cap);
        let extra = extra_bytes_for_mtp(&cfg, cap, chunk, checkpoints, model.has_mtp());
        let w = weights::load(&ctx, model, extra)?;
        Self::new(ctx, w, cfg, cap, chunk)
    }

    fn check_shape(cap: usize, chunk: usize) -> Result<()> {
        if cap == 0 || chunk == 0 || chunk > MAX_CHUNK {
            return Err(Error::Format(format!(
                "nemo graph: cap {cap} and chunk {chunk} (1..={MAX_CHUNK})"
            )));
        }
        Ok(())
    }

    /// A graph over weights already loaded for `cfg`.
    ///
    /// # Errors
    /// As [`Self::open`], less the load.
    pub fn new(
        ctx: Arc<Context>,
        w: NemoWeights,
        cfg: Config,
        cap: usize,
        chunk: usize,
    ) -> Result<Self> {
        let cap = cap.min(cfg.n_ctx);
        Self::check_shape(cap, chunk)?;
        let chunk = chunk.min(cap);
        if w.layers.len() != cfg.n_layer {
            return Err(Error::Format("nemo graph: weights of another model".into()));
        }
        let kv = KvCache::new(&ctx, &cfg, cap)?;
        let mut gdn_s = Vec::with_capacity(cfg.n_layer);
        let mut gdn_conv = Vec::with_capacity(cfg.n_layer);
        let s_bytes = cfg.gdn_heads * cfg.gdn_dv * cfg.gdn_dk * 4;
        let c_bytes = cfg.gdn_conv.saturating_sub(1) * cfg.gdn_channels() * 4;
        for m in &cfg.mixers {
            match m {
                Mixer::Gdn => {
                    let s = ctx.buffer(s_bytes.max(16))?;
                    let c = ctx.buffer(c_bytes.max(16))?;
                    s.zero();
                    c.zero();
                    gdn_s.push(Some(s));
                    gdn_conv.push(Some(c));
                }
                Mixer::Attn => {
                    gdn_s.push(None);
                    gdn_conv.push(None);
                }
            }
        }
        let need_packed = w.layers.iter().any(
            |l| matches!(l.mixer, MixerRes::Gdn(ref g) if matches!(g.qkv, QkvRes::Split { .. })),
        );
        let s = Scratch::new(&ctx, &cfg, cap, chunk, need_packed)?;
        let mtp = if w.mtp.is_some() {
            Some(MtpGraphState::new(&ctx, &cfg, cap, chunk)?)
        } else {
            None
        };
        Ok(Self {
            ctx,
            cfg,
            w: Arc::new(w),
            kv,
            gdn_s,
            gdn_conv,
            s,
            mtp,
            steering: None,
            pos: 0,
            cap,
            chunk,
            is_primary: true,
        })
    }

    /// Forks a fan-out slot graph on the same GPU weights holding a copy of
    /// this graph's live state (`0..self.pos`), with room for `cap` tokens
    /// and at most `chunk` tokens per forward call.
    ///
    /// # Errors
    /// `cap` below `self.pos`, invalid shape, or a Metal allocation/copy error.
    pub fn fork_slot(&self, cap: usize, chunk: usize) -> Result<Self> {
        let cap = cap.min(self.cfg.n_ctx);
        if cap < self.pos {
            return Err(Error::Format(format!(
                "nemo graph: fork cap {cap} is below current pos {}",
                self.pos
            )));
        }
        Self::check_shape(cap, chunk)?;
        let chunk = chunk.min(cap);
        let kv = KvCache::new(&self.ctx, &self.cfg, cap)?;
        let mut gdn_s = Vec::with_capacity(self.cfg.n_layer);
        let mut gdn_conv = Vec::with_capacity(self.cfg.n_layer);
        for (s_opt, c_opt) in self.gdn_s.iter().zip(&self.gdn_conv) {
            gdn_s.push(
                s_opt
                    .as_ref()
                    .map(|b| self.ctx.buffer_lazy(b.len()))
                    .transpose()?,
            );
            gdn_conv.push(
                c_opt
                    .as_ref()
                    .map(|b| self.ctx.buffer_lazy(b.len()))
                    .transpose()?,
            );
        }
        let need_packed = self.w.layers.iter().any(
            |l| matches!(l.mixer, MixerRes::Gdn(ref g) if matches!(g.qkv, QkvRes::Split { .. })),
        );
        let s = Scratch::new(&self.ctx, &self.cfg, cap, chunk, need_packed)?;
        let steering = match &self.steering {
            Some((sc, dirs)) => {
                let buf = self.ctx.buffer_lazy(dirs.len())?;
                Some((sc.clone(), buf))
            }
            None => None,
        };

        // Blit-copy GDN states, conv histories, live KV rows `[0..pos)` and
        // any steering directions in one Metal command buffer.
        let mut pairs = Vec::new();
        for (d, src) in gdn_s
            .iter()
            .zip(&self.gdn_s)
            .chain(gdn_conv.iter().zip(&self.gdn_conv))
        {
            if let (Some(d), Some(src)) = (d, src) {
                pairs.push((d.all(), src.all()));
            }
        }
        if self.pos > 0 {
            let kv_bytes = self.pos * self.cfg.head_dim * 2;
            for il in 0..self.cfg.n_layer {
                if let (Some(d), Some(src)) = (kv.layer(il), self.kv.layer(il)) {
                    let idx_bytes = self.pos * self.cfg.idx_dim * d.idx_elem_bytes();
                    pairs.push((d.k.view(0, kv_bytes), src.k.view(0, kv_bytes)));
                    pairs.push((d.v.view(0, kv_bytes), src.v.view(0, kv_bytes)));
                    pairs.push((d.idx_k.view(0, idx_bytes), src.idx_k.view(0, idx_bytes)));
                }
            }
        }
        if let (Some((_, d)), Some((_, src))) = (&steering, &self.steering) {
            pairs.push((d.all(), src.all()));
        }
        if !pairs.is_empty() {
            let mut batch = self.ctx.batch()?;
            if let Err(e) = batch.copy_many(&pairs) {
                batch.finish().ok();
                return Err(e);
            }
            batch.finish()?;
        }

        Ok(Self {
            ctx: Arc::clone(&self.ctx),
            cfg: self.cfg.clone(),
            w: Arc::clone(&self.w),
            kv,
            gdn_s,
            gdn_conv,
            s,
            mtp: None,
            steering,
            pos: self.pos,
            cap,
            chunk,
            is_primary: false,
        })
    }

    /// Allocates a lightweight fan-out driver sharing this graph's GPU weights
    /// and steering, with scratch sized for `rows` concurrent slots
    /// (`1..=MAX_FANOUT_ROWS`) and no per-slot KV/GDN state of its own.
    ///
    /// # Errors
    /// `rows` outside `1..=MAX_FANOUT_ROWS`, or a Metal allocation/copy error.
    pub fn fanout_driver(&self, rows: usize) -> Result<Self> {
        if rows == 0 || rows > MAX_FANOUT_ROWS {
            return Err(Error::Unsupported(format!(
                "nemochonk fan-out of {rows} slots; at most {MAX_FANOUT_ROWS}"
            )));
        }
        let need_packed = self.w.layers.iter().any(
            |l| matches!(l.mixer, MixerRes::Gdn(ref g) if matches!(g.qkv, QkvRes::Split { .. })),
        );
        let s =
            Scratch::new_with_head_rows(&self.ctx, &self.cfg, self.cap, rows, rows, need_packed)?;
        let kv = KvCache::new(&self.ctx, &self.cfg, 1)?;
        let steering = match &self.steering {
            Some((sc, dirs)) => {
                let buf = self.ctx.buffer_lazy(dirs.len())?;
                let mut batch = self.ctx.batch()?;
                if let Err(e) = batch.copy_many(&[(buf.all(), dirs.all())]) {
                    batch.finish().ok();
                    return Err(e);
                }
                batch.finish()?;
                Some((sc.clone(), buf))
            }
            None => None,
        };
        Ok(Self {
            ctx: Arc::clone(&self.ctx),
            cfg: self.cfg.clone(),
            w: Arc::clone(&self.w),
            kv,
            gdn_s: (0..self.cfg.n_layer).map(|_| None).collect(),
            gdn_conv: (0..self.cfg.n_layer).map(|_| None).collect(),
            s,
            mtp: None,
            steering,
            pos: 0,
            cap: self.cap,
            chunk: rows,
            is_primary: false,
        })
    }

    /// Most concurrent slots this [`Self::fanout_driver`] accepts.
    #[must_use]
    pub const fn fanout_driver_rows(&self) -> usize {
        self.chunk
    }

    /// Advances every slot in `slots` by its corresponding token in `toks` in
    /// one batched Metal pass — reading all dense, `MoE` and output-head weights
    /// once across all `t` slots while updating each slot's own GDN state and
    /// KV/indexer cache. Returns each slot's next greedy token id.
    ///
    /// # Errors
    /// Mismatched lengths, `t` outside `1..=fanout_driver_rows()`, a slot at
    /// capacity, an out-of-range token id, or a Metal dispatch failure.
    #[allow(clippy::too_many_lines)]
    pub fn forward_slots_greedy(
        &mut self,
        slots: &mut [&mut Self],
        toks: &[u32],
    ) -> Result<Vec<u32>> {
        let t = slots.len();
        if t == 0 || t != toks.len() || t > self.chunk {
            return Err(Error::Format(format!(
                "nemo fanout: {t} slots for {} toks (driver rows {})",
                toks.len(),
                self.chunk
            )));
        }
        for (r, slot) in slots.iter().enumerate() {
            if slot.pos >= slot.cap {
                return Err(Error::Format(format!(
                    "nemo fanout: slot {r} at pos {} reached cap {}",
                    slot.pos, slot.cap
                )));
            }
        }
        let timing = nemo_timing_level();
        let t0 = (timing > 0).then(Instant::now);
        self.stage_run_embeddings(toks, false)?;
        let stage_ns = t0.map_or(0, elapsed_ns);
        let t_enc = (timing > 0).then(Instant::now);
        let ctx = Arc::clone(&self.ctx);
        let mut batch = ctx.batch()?;
        let res = (|| -> Result<()> {
            let flush_at = if self.cfg.n_layer > 2 { 2 } else { 0 };
            for il in 0..self.cfg.n_layer {
                self.encode_block_slots(&mut batch, il, slots)?;
                if flush_at != 0 && il + 1 == flush_at {
                    batch.flush()?;
                }
            }
            self.encode_slots_head(&mut batch, t)
        })();
        if let Err(err) = res {
            batch.finish().ok();
            return Err(err);
        }
        let encode_ns = t_enc.map_or(0, elapsed_ns);
        let gpu_ns = if timing > 0 {
            batch.finish_gpu_ns()?
        } else {
            batch.finish()?;
            0
        };
        let t_read = (timing > 0).then(Instant::now);

        for slot in slots.iter_mut() {
            slot.pos += 1;
        }
        let raw = self.s.argmax_idx.read_i32(0, t);
        let mut out = Vec::with_capacity(t);
        for v in raw {
            out.push(
                u32::try_from(v)
                    .map_err(|_| Error::Format(format!("nemo fanout argmax returned {v}")))?,
            );
        }
        if timing > 0 {
            let read_ns = t_read.map_or(0, elapsed_ns);
            let wall_ns = t0.map_or(0, elapsed_ns);
            prof()
                .fanout
                .record(t, stage_ns, encode_ns, gpu_ns, wall_ns, read_ns);
        }
        Ok(out)
    }

    fn encode_block_slots(
        &self,
        batch: &mut Batch<'_>,
        il: usize,
        slots: &[&mut Self],
    ) -> Result<()> {
        let t = slots.len();
        let cfg = &self.cfg;
        let n_embd = cfg.n_embd;
        let sh = self.hc(t);
        let streams = self.s.streams.f32s(0, t * n_embd * cfg.n_stream);
        let cur = self.s.cur.f32s(0, t * n_embd);
        let routed = self.s.routed.f32s(0, t * n_embd);
        let upd = self.s.upd.f32s(0, t * n_embd);
        let lw = &self.w.layers[il];
        if let FfnRes::Moe(m) = &lw.ffn {
            hc_read_pair(
                batch,
                sh,
                streams,
                lw.attn_read.read.all(),
                lw.attn_read.norm.all(),
                cur,
                m.read.read.all(),
                m.read.norm.all(),
                routed,
                cfg.rms_eps,
            )?;
        } else {
            hc_read(
                batch,
                sh,
                streams,
                lw.attn_read.read.all(),
                lw.attn_read.norm.all(),
                cur,
                cfg.rms_eps,
            )?;
        }
        match &lw.mixer {
            MixerRes::Gdn(gw) => self.encode_gdn_slots(batch, il, gw, cur, upd, slots)?,
            MixerRes::Attn(aw) => self.encode_attn_slots(batch, il, aw, cur, upd, slots)?,
        }
        if let Some((sc, dirs)) = &self.steering
            && sc.attn_scale() != 0.0
        {
            self.encode_steer_rows(batch, upd, dirs.all(), il, t, sc.attn_scale())?;
        }
        if let (Some(rd), Some(wr)) = (&lw.ffn_read, &lw.ffn_write) {
            hc_write_read(
                batch,
                sh,
                streams,
                lw.attn_write.mix.all(),
                lw.attn_write.write.all(),
                upd,
                rd.read.all(),
                rd.norm.all(),
                cur,
                cfg.rms_eps,
            )?;
            match &lw.ffn {
                FfnRes::Moe(m) => moe::block(batch, cfg, &self.s.moe, m, cur, routed, upd, t)?,
                FfnRes::Dense(d) => moe::dense(batch, cfg, &self.s.moe, d, cur, upd, t)?,
                FfnRes::None => {
                    return Err(Error::Format(format!(
                        "nemo graph: block {il} reads for an FFN it does not have"
                    )));
                }
            }
            hc_write(batch, sh, streams, wr.mix.all(), wr.write.all(), upd)?;
        } else {
            hc_write(
                batch,
                sh,
                streams,
                lw.attn_write.mix.all(),
                lw.attn_write.write.all(),
                upd,
            )?;
        }
        if let Some((sc, dirs)) = &self.steering
            && sc.ffn_scale() != 0.0
        {
            self.encode_steer_streams(batch, streams, dirs.all(), il, t, sc.ffn_scale())?;
        }
        Ok(())
    }

    fn encode_gdn_slots(
        &self,
        batch: &mut Batch<'_>,
        il: usize,
        gw: &GdnRes,
        cur: View<'_>,
        upd: View<'_>,
        slots: &[&mut Self],
    ) -> Result<()> {
        let t = slots.len();
        let cfg = &self.cfg;
        let (heads, dk, dv, steps) = (cfg.gdn_heads, cfg.gdn_dk, cfg.gdn_dv, cfg.householder);
        let ch = cfg.gdn_channels();
        let (nq, nk, nv) = (heads * dk, steps * heads * dk, steps * heads * dv);
        let qkv = self.s.qkv.f32s(0, t * ch);
        let beta = self.s.beta.f32s(0, t * steps * heads);
        let alpha = self.s.alpha.f32s(0, t * heads);
        let gate = self.s.gate.f32s(0, t * heads * dv);
        let mixed = self.s.mixed.f32s(0, t * heads * dv);
        match &gw.qkv {
            QkvRes::Fused(wqkv) => {
                gemv(batch, qkv, wqkv, cur, t)?;
                gemv(batch, gate, &gw.wg, cur, t)?;
            }
            QkvRes::Split { wq, wk, wv } => {
                if t == 1 {
                    gemv(batch, qkv.f32s(0, nq), wq, cur, 1)?;
                    gemv(batch, qkv.f32s(nq, nk), wk, cur, 1)?;
                    gemv(batch, qkv.f32s(nq + nk, nv), wv, cur, 1)?;
                } else {
                    let packed = self.s.packed.as_ref().ok_or_else(|| {
                        Error::Format("nemo graph: split GDN qkv without packed scratch".into())
                    })?;
                    let pq = packed.f32s(0, t * nq);
                    let pk = packed.f32s(t * nq, t * nk);
                    let pv = packed.f32s(t * (nq + nk), t * nv);
                    gemv(batch, pq, wq, cur, t)?;
                    gemv(batch, pk, wk, cur, t)?;
                    gemv(batch, pv, wv, cur, t)?;
                    pack_cols(batch, pq, qkv, t, nq, ch, 0)?;
                    pack_cols(batch, pk, qkv, t, nk, ch, nq)?;
                    pack_cols(batch, pv, qkv, t, nv, ch, nq + nk)?;
                }
                gemv(batch, gate, &gw.wg, cur, t)?;
            }
        }
        gemv(batch, beta, &gw.beta, cur, t)?;
        gemv(batch, alpha, &gw.alpha, cur, t)?;
        let mix_w = MixW::of(gw);
        let (beta_row, alpha_row, gate_row) = (steps * heads, heads, heads * dv);
        for (r, slot) in slots.iter().enumerate() {
            let (Some(st), Some(conv)) = (&slot.gdn_s[il], &slot.gdn_conv[il]) else {
                return Err(Error::Format(format!(
                    "nemo fanout: slot {r} block {il} has no GDN state"
                )));
            };
            let state = gdn::State {
                s: st.all(),
                conv: conv.all(),
            };
            let proj = Proj {
                qkv: self.s.qkv.f32s(r * ch, ch),
                beta: self.s.beta.f32s(r * beta_row, beta_row),
                alpha: self.s.alpha.f32s(r * alpha_row, alpha_row),
                gate: self.s.gate.f32s(r * gate_row, gate_row),
            };
            gdn::mix(
                batch,
                cfg,
                &mix_w,
                &state,
                &proj,
                self.s.mixed.f32s(r * gate_row, gate_row),
                1,
            )?;
        }
        gemv(batch, upd, &gw.wo, mixed, t)
    }

    fn encode_attn_slots(
        &self,
        batch: &mut Batch<'_>,
        il: usize,
        aw: &AttnRes,
        cur: View<'_>,
        upd: View<'_>,
        slots: &[&mut Self],
    ) -> Result<()> {
        let t = slots.len();
        let cfg = &self.cfg;
        let (hd, nh, idim, ih) = (cfg.head_dim, cfg.n_head, cfg.idx_dim, cfg.idx_heads);
        let q_rows = self.s.aq.f32s(0, t * nh * hd);
        let k_rows = self.s.ak.f32s(0, t * hd);
        let v_rows = self.s.av.f32s(0, t * hd);
        let ik_rows = self.s.aik.f32s(0, t * idim);
        let att_rows = self.s.att.f32s(0, t * nh * hd);
        gemv(batch, q_rows, &aw.wq, cur, t)?;
        gemv(batch, k_rows, &aw.wk, cur, t)?;
        gemv(batch, v_rows, &aw.wv, cur, t)?;
        gemv(batch, ik_rows, &aw.idx_k, cur, t)?;

        let any_indexed = slots.iter().any(|s| indexer::active(cfg, s.pos, 1));
        if any_indexed {
            let xn = self.s.xn.f32s(0, t * cfg.n_embd);
            norm::layer_norm(
                batch,
                Rows {
                    n: cfg.n_embd,
                    rows: t,
                },
                cur,
                aw.idx_q_norm.all(),
                aw.idx_q_norm_b.all(),
                xn,
                cfg.ln_eps,
            )?;
            let iq = self.s.iq.f32s(0, t * ih * idim);
            let iw = self.s.iw.f32s(0, t * ih);
            gemv(batch, iq, &aw.idx_q_b, xn, t)?;
            gemv(batch, iw, &aw.idx_proj, cur, t)?;
            indexer::scale_weights(batch, cfg, iw, t)?;
        }

        let q_row_w = nh * hd;
        let iq_row_w = ih * idim;
        for (r, slot) in slots.iter().enumerate() {
            let cache: &AttnCache = slot.kv.layer(il).ok_or_else(|| {
                Error::Format(format!("nemo fanout: slot {r} block {il} has no KV cache"))
            })?;
            let pos0 = slot.pos;
            attn::store_kv(
                batch,
                cache,
                self.s.ak.f32s(r * hd, hd),
                self.s.av.f32s(r * hd, hd),
                pos0,
                1,
            )?;
            indexer::store_keys(
                batch,
                cfg,
                cache,
                self.s.aik.f32s(r * idim, idim),
                aw.idx_k_norm.all(),
                aw.idx_k_norm_b.all(),
                pos0,
                1,
            )?;
            let sel = if indexer::active(cfg, pos0, 1) {
                let sel = Sel {
                    tokens: self.s.sel_tok.view(0, cfg.idx_top_k * 4),
                    n: self.s.sel_n.view(0, 4),
                    stride: cfg.idx_top_k,
                };
                indexer::select(
                    batch,
                    cfg,
                    &self.s.idx,
                    cache,
                    self.s.iq.f32s(r * iq_row_w, iq_row_w),
                    self.s.iw.f32s(r * ih, ih),
                    &sel,
                    pos0,
                    1,
                )?
                .then_some(sel)
            } else {
                None
            };
            attn::attend(
                batch,
                cfg,
                &self.s.attn,
                cache,
                self.s.aq.f32s(r * q_row_w, q_row_w),
                sel.as_ref(),
                self.s.att.f32s(r * q_row_w, q_row_w),
                pos0,
                1,
            )?;
        }
        gemv(batch, upd, &aw.wo, att_rows, t)
    }

    fn encode_slots_head(&self, batch: &mut Batch<'_>, t: usize) -> Result<()> {
        let cfg = &self.cfg;
        let streams = self.s.streams.f32s(0, t * cfg.n_embd * cfg.n_stream);
        let heads = self.s.head.f32s(0, t * cfg.n_embd);
        hc_read(
            batch,
            self.hc(t),
            streams,
            self.w.head_read.all(),
            self.w.output_norm.all(),
            heads,
            cfg.rms_eps,
        )?;
        let logits = self.s.logits.f32s(0, t * cfg.n_vocab);
        gemv(batch, logits, &self.w.output, heads, t)?;
        for j in 0..t {
            self.encode_argmax(
                batch,
                self.s.logits.f32s(j * cfg.n_vocab, cfg.n_vocab),
                self.s.argmax_idx.view(j * 4, 4),
                cfg.n_vocab,
            )?;
        }
        Ok(())
    }

    /// The model's configuration.
    #[must_use]
    pub const fn config(&self) -> &Config {
        &self.cfg
    }

    /// The Metal context.
    #[must_use]
    pub const fn context(&self) -> &Arc<Context> {
        &self.ctx
    }

    /// Tokens the state holds.
    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    /// Most positions.
    #[must_use]
    pub const fn cap(&self) -> usize {
        self.cap
    }

    /// Most tokens per [`Self::forward`] call.
    #[must_use]
    pub const fn chunk(&self) -> usize {
        self.chunk
    }

    /// The attention caches.
    #[must_use]
    pub const fn kv(&self) -> &KvCache {
        &self.kv
    }

    /// Per block, the GDN state buffer (`None` on attention blocks).
    #[must_use]
    pub fn gdn_states(&self) -> &[Option<Buffer>] {
        &self.gdn_s
    }

    /// Per block, the GDN conv history buffer.
    #[must_use]
    pub fn gdn_convs(&self) -> &[Option<Buffer>] {
        &self.gdn_conv
    }

    /// The last [`Out`]-producing call's logits (`n_vocab`).
    #[must_use]
    pub fn logits(&self) -> &[f32] {
        self.s.logits.as_f32_slice(0, self.cfg.n_vocab)
    }

    /// Moves the position, for a checkpoint restore or an installed
    /// snapshot. Rows at or past `pos` in the caches are never read before
    /// they are written again.
    ///
    /// # Panics
    /// If `pos` is past the cap.
    pub fn set_pos(&mut self, pos: usize) {
        assert!(pos <= self.cap, "nemo graph: position past the cap");
        self.pos = pos;
    }

    /// Empty state: zero GDN states and histories, position 0.
    pub fn reset(&mut self) {
        for b in self.gdn_s.iter().chain(&self.gdn_conv).flatten() {
            b.zero();
        }
        if let Some(mtp) = &mut self.mtp {
            mtp.reset();
        }
        self.pos = 0;
    }

    /// Resets only the MTP state (used when installing a trunk snapshot that
    /// carries no MTP KV cache).
    pub fn reset_mtp_only(&mut self) {
        if let Some(mtp) = &mut self.mtp {
            mtp.reset();
        }
    }

    /// Saves the host-side MTP bookkeeping alongside a recurrent checkpoint.
    #[must_use]
    pub fn save_mtp_ckpt(&self) -> Option<MtpCkpt> {
        let mtp = self.mtp.as_ref()?;
        let e = self.cfg.n_embd;
        let m = mtp.catchup_toks.len();
        Some(MtpCkpt {
            pos: mtp.pos,
            pending_h: mtp.pending_h.read_f32(0, e),
            catchup_toks: mtp.catchup_toks.clone(),
            catchup_h: if m > 0 {
                mtp.catchup_h.read_f32(0, m * e)
            } else {
                Vec::new()
            },
        })
    }

    /// Restores MTP bookkeeping from a checkpoint saved by [`Self::save_mtp_ckpt`].
    pub fn restore_mtp_ckpt(&mut self, ckpt: Option<&MtpCkpt>) {
        let Some(mtp) = &mut self.mtp else {
            return;
        };
        mtp.invalidate();
        if let Some(c) = ckpt {
            mtp.pos = c.pos;
            mtp.base_pos_after_tok = c.pos;
            mtp.pending_h.write_f32(0, &c.pending_h);
            mtp.catchup_toks.clone_from(&c.catchup_toks);
            if !c.catchup_h.is_empty() {
                mtp.catchup_h.write_f32(0, &c.catchup_h);
            }
        } else {
            mtp.reset();
        }
    }

    /// Whether MTP speculative decoding is loaded and enabled.
    #[must_use]
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some() && mtp_enabled_from_env()
    }

    /// Drops any uncommitted speculative verify state.
    pub fn invalidate_spec(&mut self) {
        if let Some(mtp) = &mut self.mtp {
            mtp.invalidate();
        }
    }

    /// Active directional steering configuration, if any.
    #[must_use]
    pub fn steering(&self) -> Option<&SteeringConfig> {
        self.steering.as_ref().map(|(sc, _)| sc)
    }

    /// Installs or clears directional steering on this graph.
    ///
    /// # Errors
    /// If the steering matrix shape does not match `(n_layer, n_embd)` or
    /// buffer allocation fails.
    pub fn set_steering(&mut self, steering: Option<&SteeringConfig>) -> Result<()> {
        let Some(sc) = steering else {
            self.steering = None;
            return Ok(());
        };
        let want = self.cfg.n_layer * self.cfg.n_embd;
        if sc.dirs().len() != want {
            return Err(Error::Format(format!(
                "nemo steering: expected {want} floats ({} x {}), got {}",
                self.cfg.n_layer,
                self.cfg.n_embd,
                sc.dirs().len()
            )));
        }
        let buf = self.ctx.buffer(want * 4)?;
        buf.write_f32(0, sc.dirs());
        self.steering = Some((sc.clone(), buf));
        Ok(())
    }

    /// Updates the live FFN steering scale without touching KV state.
    ///
    /// # Errors
    /// If no steering vector is loaded or `scale` is out of range.
    pub fn set_steering_ffn(&mut self, scale: f32) -> Result<()> {
        let Some((sc, _)) = &mut self.steering else {
            return Err(Error::Format(
                "nemochonk: no steering vector loaded to set ffn scale".into(),
            ));
        };
        sc.set_ffn_scale(scale)
    }

    /// Replaces the steering direction matrix and FFN scale live without
    /// touching KV state.
    ///
    /// # Errors
    /// If `dirs` shape or `ffn` is invalid, or buffer allocation fails.
    pub fn set_steering_direction(
        &mut self,
        dirs: Arc<[f32]>,
        digest: String,
        ffn: f32,
    ) -> Result<()> {
        let sc =
            SteeringConfig::from_dirs(dirs, self.cfg.n_layer, self.cfg.n_embd, digest, 0.0, ffn)?;
        self.set_steering(Some(&sc))
    }

    /// Zero-copy slice of the full `n_vocab` logits for verify `slot`
    /// (`0..verify_slots`) from an uncommitted [`Self::spec_verify`] or
    /// [`Self::forward_verify`].
    #[must_use]
    pub fn verify_slot_logits_slice(&self, slot: usize) -> Option<&[f32]> {
        let mtp = self.mtp.as_ref()?;
        if slot >= mtp.verify_slots {
            return None;
        }
        let nv = self.cfg.n_vocab;
        Some(mtp.verify_logits.as_f32_slice(slot * nv, nv))
    }

    /// Runs `toks` (`1..=chunk()` of them) at `pos()`.
    ///
    /// # Errors
    /// An empty or too long call, positions past the cap, a token outside
    /// the vocabulary (all refused before the GPU runs), or a backend
    /// failure, after which the state is undefined until a checkpoint is
    /// restored or the graph is reset.
    pub fn forward(&mut self, toks: &[u32], out: Out<'_>) -> Result<()> {
        self.run(toks, out, None)
    }

    /// [`Self::forward`] with [`Out::None`], adding each block's sum of
    /// every stream value over the call's tokens to `sums[il]` (what
    /// `llama-eval-callback` prints for `l_out-<il>`), for parity triage.
    /// One batch per block.
    ///
    /// # Errors
    /// As [`Self::forward`], or `sums` shorter than the block count.
    pub fn forward_sums(&mut self, toks: &[u32], sums: &mut [f64]) -> Result<()> {
        if sums.len() < self.cfg.n_layer {
            return Err(Error::Format(
                "nemo graph: sums shorter than the blocks".into(),
            ));
        }
        self.run(toks, Out::None, Some(sums))
    }

    /// Runs `toks` (`1..=chunk()`) through every block and returns the last
    /// token's mean across hyper-connection streams after each layer, shaped
    /// `[n_layer, n_embd]` (for offline ablation / steering vector extraction).
    ///
    /// # Errors
    /// As [`Self::forward`].
    pub fn forward_layer_residuals(&mut self, toks: &[u32]) -> Result<Vec<f32>> {
        let t = toks.len();
        if t == 0 || t > self.chunk {
            return Err(Error::Format(format!(
                "nemo graph: {t} tokens per call (1..={})",
                self.chunk
            )));
        }
        if self.pos + t > self.cap {
            return Err(Error::Format(format!(
                "nemochonk metal: {} tokens past the {} the graph holds",
                self.pos + t,
                self.cap
            )));
        }
        let (e, ns) = (self.cfg.n_embd, self.cfg.n_stream);
        self.stage_run_embeddings(toks, false)?;
        let pos0 = self.pos;
        let ctx = Arc::clone(&self.ctx);
        let mut out = vec![0f32; self.cfg.n_layer * e];
        #[expect(clippy::cast_precision_loss, reason = "n_stream is small (3)")]
        let inv_ns = 1.0f32 / ns as f32;
        let last_off = (t - 1) * e * ns;
        for il in 0..self.cfg.n_layer {
            let mut batch = ctx.batch()?;
            if let Err(err) = self.encode_block(&mut batch, il, pos0, t, None) {
                batch.finish().ok();
                return Err(err);
            }
            batch.finish()?;
            let slice = self.s.streams.as_f32_slice(last_off, e * ns);
            let dst = &mut out[il * e..(il + 1) * e];
            for (d, out_d) in dst.iter_mut().enumerate() {
                let mut sum = 0.0f32;
                for s in 0..ns {
                    sum += slice[d * ns + s];
                }
                *out_d = sum * inv_ns;
            }
        }
        self.pos += t;
        Ok(out)
    }

    fn stage_gpu_token_ids(&self, toks: &[u32], run_mtp: bool) -> Result<usize> {
        let mut ids = Vec::with_capacity(toks.len());
        for &id in toks {
            if id as usize >= self.cfg.n_vocab {
                return Err(Error::Format(format!(
                    "nemochonk: token {id} past the {} vocabulary",
                    self.cfg.n_vocab
                )));
            }
            ids.push(
                i32::try_from(id)
                    .map_err(|_| Error::Format(format!("nemochonk: token {id} overflows i32")))?,
            );
        }
        self.s.tok_ids.write_i32(0, &ids);
        if !run_mtp {
            return Ok(0);
        }
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| Error::Format("nemo graph: missing MTP state".into()))?;
        let m = mtp.catchup_toks.len();
        if m > 0 {
            let e = self.cfg.n_embd;
            let mut raw = vec![0u8; self.w.embd.row_bytes()];
            let mut ce = vec![0f32; m * e];
            for (i, &id) in mtp.catchup_toks.iter().enumerate() {
                self.w
                    .embd
                    .row_with_scratch(id, &mut raw, &mut ce[i * e..(i + 1) * e])?;
            }
            mtp.catchup_e.write_f32(0, &ce);
        }
        Ok(m)
    }

    fn stage_run_embeddings(&self, toks: &[u32], run_mtp: bool) -> Result<usize> {
        let t = toks.len();
        let (e, ns) = (self.cfg.n_embd, self.cfg.n_stream);
        let mut x = vec![0f32; e];
        let mut raw = vec![0u8; self.w.embd.row_bytes()];
        let mut streams = vec![0f32; t * e * ns];
        let mut embds = if run_mtp {
            vec![0f32; t * e]
        } else {
            Vec::new()
        };
        for (tok, &id) in toks.iter().enumerate() {
            if id as usize >= self.cfg.n_vocab {
                return Err(Error::Format(format!(
                    "nemochonk: token {id} past the {} vocabulary",
                    self.cfg.n_vocab
                )));
            }
            self.w.embd.row_with_scratch(id, &mut raw, &mut x)?;
            if run_mtp {
                embds[tok * e..(tok + 1) * e].copy_from_slice(&x);
            }
            let row = &mut streams[tok * e * ns..(tok + 1) * e * ns];
            for (d, &v) in x.iter().enumerate() {
                row[d * ns..(d + 1) * ns].fill(v);
            }
        }
        self.s.streams.write_f32(0, &streams);
        if !run_mtp {
            return Ok(0);
        }
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| Error::Format("nemo graph: missing MTP state".into()))?;
        mtp.e.write_f32(0, &embds);
        let m = mtp.catchup_toks.len();
        if m > 0 {
            let mut ce = vec![0f32; m * e];
            for (i, &id) in mtp.catchup_toks.iter().enumerate() {
                self.w
                    .embd
                    .row_with_scratch(id, &mut raw, &mut ce[i * e..(i + 1) * e])?;
            }
            mtp.catchup_e.write_f32(0, &ce);
        }
        Ok(m)
    }

    /// Runs a chunk of external visual embeddings (`embd.len() == t * n_embd`)
    /// through the Metal trunk (+ MTP if loaded) and optional head.
    ///
    /// # Errors
    /// Bad chunk size, context overflow, or Metal failure.
    pub fn forward_vision(&mut self, embd: &[f32], out: Out<'_>) -> Result<()> {
        self.run_inner(None, Some(embd), out, None)
    }

    fn stage_ext_embeddings(&self, embd: &[f32], t: usize, run_mtp: bool) -> Result<usize> {
        let (e, ns) = (self.cfg.n_embd, self.cfg.n_stream);
        let mut streams = vec![0f32; t * e * ns];
        for tok in 0..t {
            let x = &embd[tok * e..(tok + 1) * e];
            let row = &mut streams[tok * e * ns..(tok + 1) * e * ns];
            for (d, &v) in x.iter().enumerate() {
                row[d * ns..(d + 1) * ns].fill(v);
            }
        }
        self.s.streams.write_f32(0, &streams);
        if !run_mtp {
            return Ok(0);
        }
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| Error::Format("nemo graph: missing MTP state".into()))?;
        mtp.e.write_f32(0, embd);
        let m = mtp.catchup_toks.len();
        if m > 0 {
            let mut raw = vec![0u8; self.w.embd.row_bytes()];
            let mut ce = vec![0f32; m * e];
            for (i, &id) in mtp.catchup_toks.iter().enumerate() {
                self.w
                    .embd
                    .row_with_scratch(id, &mut raw, &mut ce[i * e..(i + 1) * e])?;
            }
            mtp.catchup_e.write_f32(0, &ce);
        }
        Ok(m)
    }

    #[allow(clippy::too_many_lines)]
    fn run(&mut self, toks: &[u32], out: Out<'_>, sums: Option<&mut [f64]>) -> Result<()> {
        self.run_inner(Some(toks), None, out, sums)
    }

    #[allow(clippy::too_many_lines)]
    fn run_inner(
        &mut self,
        toks: Option<&[u32]>,
        ext_embd: Option<&[f32]>,
        out: Out<'_>,
        mut sums: Option<&mut [f64]>,
    ) -> Result<()> {
        let (e, ns) = (self.cfg.n_embd, self.cfg.n_stream);
        let t = match (toks, ext_embd) {
            (Some(ts), None) => ts.len(),
            (None, Some(em)) => {
                if !em.len().is_multiple_of(e) {
                    return Err(Error::Format(format!(
                        "nemo graph: vision embd len {} not multiple of {e}",
                        em.len()
                    )));
                }
                em.len() / e
            }
            _ => unreachable!(),
        };
        if t == 0 || t > self.chunk {
            return Err(Error::Format(format!(
                "nemo graph: {t} tokens per call (1..={})",
                self.chunk
            )));
        }
        if self.pos + t > self.cap {
            return Err(Error::Format(format!(
                "nemochonk metal: {} tokens past the {} the graph holds",
                self.pos + t,
                self.cap
            )));
        }
        if let Out::Last(row) = &out
            && row.len() < self.cfg.n_vocab
        {
            return Err(Error::Format("nemo graph: logits row too short".into()));
        }
        let run_mtp = self.has_mtp() && sums.is_none();
        let timing = if sums.is_none() {
            nemo_timing_level()
        } else {
            0
        };
        let t0 = (timing > 0).then(Instant::now);
        let use_gpu_embd = toks.is_some() && gpu_embd_enabled() && self.w.embd_gpu.is_some();
        // Embeddings first: a bad token is refused before anything runs.
        let catchup_n = if let Some(em) = ext_embd {
            self.stage_ext_embeddings(em, t, run_mtp)?
        } else if use_gpu_embd {
            self.stage_gpu_token_ids(toks.unwrap(), run_mtp)?
        } else {
            self.stage_run_embeddings(toks.unwrap(), run_mtp)?
        };
        let stage_ns = t0.map_or(0, elapsed_ns);

        let pos0 = self.pos;
        let ctx = Arc::clone(&self.ctx);
        let flush_at = if sums.is_some() || timing >= 2 {
            0
        } else if t > 2 && self.cfg.n_layer > 8 {
            8
        } else if self.cfg.n_layer > 2 {
            2
        } else {
            0
        };
        let t_enc = (timing > 0).then(Instant::now);
        let mut batch = ctx.batch()?;
        if use_gpu_embd {
            let enc_res = (|| -> Result<()> {
                self.encode_embd_to_streams_q8(&mut batch, self.s.tok_ids.view(0, t * 4), t)?;
                if run_mtp {
                    let mtp = self
                        .mtp
                        .as_ref()
                        .ok_or_else(|| Error::Format("nemo graph: missing MTP state".into()))?;
                    self.encode_embd_lookup_q8(
                        &mut batch,
                        self.s.tok_ids.view(0, t * 4),
                        mtp.e.f32s(0, t * e),
                        t,
                    )?;
                }
                Ok(())
            })();
            if let Err(err) = enc_res {
                batch.finish().ok();
                return Err(err);
            }
        }
        for il in 0..self.cfg.n_layer {
            if let Err(err) = self.encode_block(&mut batch, il, pos0, t, None) {
                // End the encoder before the error leaves: a batch dropped
                // with an open encoder aborts the process.
                batch.finish().ok();
                return Err(err);
            }
            if let Some(s) = sums.as_deref_mut() {
                batch.finish()?;
                s[il] += self
                    .s
                    .streams
                    .as_f32_slice(0, t * e * ns)
                    .iter()
                    .map(|&v| f64::from(v))
                    .sum::<f64>();
                batch = ctx.batch()?;
            } else if flush_at != 0 && il + 1 == flush_at {
                batch.flush()?;
            }
        }
        let head = !matches!(out, Out::None);
        let do_argmax = matches!(out, Out::Argmax(_));
        let new_mtp_pos = if run_mtp {
            match self.encode_head_and_mtp_catchup(&mut batch, t, catchup_n, head, do_argmax) {
                Ok(p) => Some(p),
                Err(err) => {
                    batch.finish().ok();
                    return Err(err);
                }
            }
        } else {
            if head && let Err(err) = self.encode_head(&mut batch, t, do_argmax) {
                batch.finish().ok();
                return Err(err);
            }
            None
        };
        let encode_ns = t_enc.map_or(0, elapsed_ns);
        let gpu_ns = if timing >= 2 {
            let ns = batch.finish_gpu_ns()?;
            prof().stages.head.fetch_add(ns, Ordering::Relaxed);
            ns
        } else if timing == 1 {
            batch.finish_gpu_ns()?
        } else {
            batch.finish()?;
            0
        };
        let t_read = (timing > 0).then(Instant::now);
        self.pos += t;
        if let (Some(mtp), Some(p)) = (&mut self.mtp, new_mtp_pos) {
            mtp.pos = p;
            mtp.base_pos_after_tok = p;
            mtp.catchup_toks.clear();
            mtp.invalidate();
        }
        match out {
            Out::None | Out::LastInPlace => {}
            Out::Last(row) => row[..self.cfg.n_vocab].copy_from_slice(self.logits()),
            Out::Argmax(id) => {
                let raw = self.s.argmax_idx.read_i32(0, 1)[0];
                *id = u32::try_from(raw)
                    .map_err(|_| Error::Format(format!("nemo graph: argmax returned {raw}")))?;
            }
        }
        if timing > 0 {
            let read_ns = t_read.map_or(0, elapsed_ns);
            let wall_ns = t0.map_or(0, elapsed_ns);
            let op = if t > 1 {
                &prof().prefill
            } else {
                &prof().decode
            };
            op.record(t, stage_ns, encode_ns, gpu_ns, wall_ns, read_ns);
        }
        Ok(())
    }

    /// Runs `toks` (`2..=MAX_VERIFY_TOKENS`) through the trunk, capturing GDN
    /// state snapshots after tokens `0..toks.len() - 1` for O(1) rollback via
    /// [`Self::swap_restore_snap`], and computing logits + argmax for every
    /// token row in one `output.weight` projection.
    ///
    /// # Errors
    /// Missing MTP state, invalid token count/ids, insufficient room, or a
    /// Metal failure.
    pub fn forward_verify(&mut self, toks: &[u32]) -> Result<Vec<u32>> {
        let t = toks.len();
        if !(2..=MAX_VERIFY_TOKENS).contains(&t) {
            return Err(Error::Format(format!(
                "nemo graph: forward_verify expects 2..={MAX_VERIFY_TOKENS} tokens (got {t})"
            )));
        }
        if self.mtp.is_none() {
            return Err(Error::Unsupported(
                "nemo graph: forward_verify requires MTP state".into(),
            ));
        }
        if self.pos + t > self.cap {
            return Err(Error::Format(format!(
                "nemochonk metal: {} tokens past the {} the graph holds",
                self.pos + t,
                self.cap
            )));
        }
        let (e, ns) = (self.cfg.n_embd, self.cfg.n_stream);
        let mut x = vec![0f32; e];
        let mut raw = vec![0u8; self.w.embd.row_bytes()];
        let mut streams = vec![0f32; t * e * ns];
        for (tok, &id) in toks.iter().enumerate() {
            if id as usize >= self.cfg.n_vocab {
                return Err(Error::Format(format!(
                    "nemochonk: token {id} past the {} vocabulary",
                    self.cfg.n_vocab
                )));
            }
            self.w.embd.row_with_scratch(id, &mut raw, &mut x)?;
            let row = &mut streams[tok * e * ns..(tok + 1) * e * ns];
            for (d, &v) in x.iter().enumerate() {
                row[d * ns..(d + 1) * ns].fill(v);
            }
        }
        self.s.streams.write_f32(0, &streams);

        let pos0 = self.pos;
        let n_snaps = t - 1;
        let ctx = Arc::clone(&self.ctx);
        let flush_at = if self.cfg.n_layer > 2 { 2 } else { 0 };
        let mut batch = ctx.batch()?;
        for il in 0..self.cfg.n_layer {
            if let Err(err) = self.encode_block(&mut batch, il, pos0, t, Some(n_snaps)) {
                batch.finish().ok();
                return Err(err);
            }
            if flush_at != 0 && il + 1 == flush_at {
                batch.flush()?;
            }
        }
        if let Err(err) = self.encode_verify_head(&mut batch, t) {
            batch.finish().ok();
            return Err(err);
        }
        batch.finish()?;

        self.pos = pos0 + t;
        let mtp = self
            .mtp
            .as_mut()
            .ok_or_else(|| Error::Unsupported("nemo graph: missing MTP state".into()))?;
        mtp.snap_pos0 = pos0;
        mtp.snap_n = n_snaps;
        mtp.verify_slots = t;
        let raw_idx = mtp.verify_argmax_idx.read_i32(0, t);
        let mut targets = Vec::with_capacity(t);
        for v in raw_idx {
            targets.push(
                u32::try_from(v)
                    .map_err(|_| Error::Format(format!("nemo verify argmax returned {v}")))?,
            );
        }
        Ok(targets)
    }

    /// O(1) rollback of the trunk GDN states and position after
    /// [`Self::forward_verify`], keeping `accepted` (`1..=verify_slots`) tokens.
    ///
    /// # Errors
    /// No active verify snapshots or `accepted` outside `1..=verify_slots`.
    pub fn swap_restore_snap(&mut self, accepted: usize) -> Result<()> {
        let mtp = self
            .mtp
            .as_mut()
            .ok_or_else(|| Error::Unsupported("nemo graph: no MTP state".into()))?;
        let t = mtp.verify_slots;
        if t < 2 || accepted == 0 || accepted > t {
            return Err(Error::Format(format!(
                "nemo graph: invalid swap_restore_snap accepted={accepted} (verify_slots={t})"
            )));
        }
        if accepted <= mtp.snap_n {
            let idx = accepted - 1;
            std::mem::swap(&mut self.gdn_s, &mut mtp.snap_s[idx]);
            std::mem::swap(&mut self.gdn_conv, &mut mtp.snap_conv[idx]);
            self.pos = mtp.snap_pos0 + accepted;
        }
        mtp.snap_n = 0;
        Ok(())
    }

    /// Drafts `1..=k` speculative tokens with `blk.{n_layer}` and verifies
    /// `[tok, d_0, ..., d_{k-1}]` in one trunk pass, returning
    /// `Ok(Some((drafts, targets)))` or `Ok(None)` when speculation cannot run.
    ///
    /// # Errors
    /// Invalid `tok` or a Metal failure.
    pub fn spec_verify(&mut self, tok: u32, max_k: usize) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
        if !self.has_mtp() || max_k == 0 || self.pos + 2 > self.cap {
            return Ok(None);
        }
        if tok as usize >= self.cfg.n_vocab {
            return Err(Error::Format(format!(
                "nemochonk: token {tok} past the {} vocabulary",
                self.cfg.n_vocab
            )));
        }
        let k = max_k
            .min(mtp_draft_k_from_env())
            .min(MAX_SPEC_DRAFTS)
            .min(self.cap - self.pos - 1);
        if k == 0 {
            return Ok(None);
        }
        let draft_rows = mtp_draft_rows_from_env(self.cfg.n_vocab);
        let (mtp_pos0, catchup_toks) = {
            let mtp = self
                .mtp
                .as_ref()
                .ok_or_else(|| Error::Unsupported("nemo graph: missing MTP state".into()))?;
            (mtp.pos, mtp.catchup_toks.clone())
        };
        let catchup_n = catchup_toks.len();
        if mtp_pos0 + catchup_n + k > self.cap {
            return Ok(None);
        }

        if self.w.embd_gpu.is_some() {
            return self.spec_verify_fused(tok, k, mtp_pos0, &catchup_toks, draft_rows);
        }
        self.spec_verify_host(tok, k, mtp_pos0, &catchup_toks, draft_rows)
    }

    /// Fallback (non-Q8_0 or toy embeddings): host-side `pread` per draft.
    fn spec_verify_host(
        &mut self,
        tok: u32,
        k: usize,
        mtp_pos0: usize,
        catchup_toks: &[u32],
        draft_rows: usize,
    ) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
        let e = self.cfg.n_embd;
        let catchup_n = catchup_toks.len();
        let mut raw = vec![0u8; self.w.embd.row_bytes()];
        let mut emb = vec![0f32; e];
        if catchup_n > 0 {
            let mut ce = vec![0f32; catchup_n * e];
            for (i, &id) in catchup_toks.iter().enumerate() {
                self.w
                    .embd
                    .row_with_scratch(id, &mut raw, &mut ce[i * e..(i + 1) * e])?;
            }
            if let Some(mtp) = &self.mtp {
                mtp.catchup_e.write_f32(0, &ce);
            }
        }
        self.w.embd.row_with_scratch(tok, &mut raw, &mut emb)?;
        if let Some(mtp) = &self.mtp {
            mtp.e.write_f32(0, &emb);
        }

        let mut drafts = Vec::with_capacity(k);
        let ctx = Arc::clone(&self.ctx);
        {
            let mut batch = ctx.batch()?;
            let res = self.encode_mtp_draft_step0(
                &mut batch,
                mtp_pos0,
                catchup_n,
                draft_rows,
                self.s.argmax_idx.view(0, 4),
            );
            if let Err(err) = res {
                batch.finish().ok();
                return Err(err);
            }
            batch.finish()?;
        }
        let mut cur_mtp_pos = mtp_pos0 + catchup_n + 1;
        let base_pos_after_tok = cur_mtp_pos;
        if let Some(mtp) = &mut self.mtp {
            mtp.pos = cur_mtp_pos;
            mtp.base_pos_after_tok = base_pos_after_tok;
            mtp.catchup_toks.clear();
        }
        let d0 = u32::try_from(self.s.argmax_idx.read_i32(0, 1)[0])
            .map_err(|_| Error::Format("nemo mtp: bad d0 argmax".into()))?;
        drafts.push(d0);

        let mut prev = d0;
        for _step in 1..k {
            self.w.embd.row_with_scratch(prev, &mut raw, &mut emb)?;
            if let Some(mtp) = &self.mtp {
                mtp.e.write_f32(0, &emb);
            }
            let mut batch = ctx.batch()?;
            if let Err(err) = self.encode_mtp_draft_chain(
                &mut batch,
                cur_mtp_pos,
                draft_rows,
                self.s.argmax_idx.view(0, 4),
            ) {
                batch.finish().ok();
                return Err(err);
            }
            batch.finish()?;
            cur_mtp_pos += 1;
            if let Some(mtp) = &mut self.mtp {
                mtp.pos = cur_mtp_pos;
            }
            let di = u32::try_from(self.s.argmax_idx.read_i32(0, 1)[0])
                .map_err(|_| Error::Format("nemo mtp: bad chain argmax".into()))?;
            drafts.push(di);
            prev = di;
        }

        let mut verify_toks = Vec::with_capacity(k + 1);
        verify_toks.push(tok);
        verify_toks.extend_from_slice(&drafts);
        let targets = self.forward_verify(&verify_toks)?;
        if let Some(mtp) = &mut self.mtp {
            mtp.pending_drafts.clone_from(&drafts);
        }
        Ok(Some((drafts, targets)))
    }

    /// Zero-host-sync single-batch speculative step: drafts `k` tokens on GPU
    /// using `embd_gpu` and verifies `[tok, d_0, ..., d_{k-1}]` in the same
    /// Metal command buffer (one `batch.finish()` total).
    #[allow(clippy::too_many_lines)]
    fn spec_verify_fused(
        &mut self,
        tok: u32,
        k: usize,
        mtp_pos0: usize,
        catchup_toks: &[u32],
        draft_rows: usize,
    ) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
        let e = self.cfg.n_embd;
        let catchup_n = catchup_toks.len();
        if catchup_n > 0 {
            let mut raw = vec![0u8; self.w.embd.row_bytes()];
            let mut ce = vec![0f32; catchup_n * e];
            for (i, &id) in catchup_toks.iter().enumerate() {
                self.w
                    .embd
                    .row_with_scratch(id, &mut raw, &mut ce[i * e..(i + 1) * e])?;
            }
            if let Some(mtp) = &self.mtp {
                mtp.catchup_e.write_f32(0, &ce);
            }
        }
        let tok_i32 =
            i32::try_from(tok).map_err(|_| Error::Format("nemo mtp: tok overflow".into()))?;
        if let Some(mtp) = &mut self.mtp {
            mtp.spec_toks
                .slice_mut(0, 4)
                .copy_from_slice(&tok_i32.to_le_bytes());
        }

        let timing = nemo_timing_level();
        let t0 = (timing > 0).then(Instant::now);
        let t = k + 1;
        let pos0 = self.pos;
        let ctx = Arc::clone(&self.ctx);
        let mut batch = ctx.batch()?;
        let res = (|| -> Result<()> {
            let mtp = self
                .mtp
                .as_ref()
                .ok_or_else(|| Error::Unsupported("nemo graph: missing MTP state".into()))?;
            self.encode_embd_lookup_q8(&mut batch, mtp.spec_toks.view(0, 4), mtp.e.f32s(0, e), 1)?;
            self.encode_mtp_draft_step0(
                &mut batch,
                mtp_pos0,
                catchup_n,
                draft_rows,
                mtp.spec_toks.view(4, 4),
            )?;
            for (cur_mtp_pos, step) in (mtp_pos0 + catchup_n + 1..).zip(1..k) {
                self.encode_embd_lookup_q8(
                    &mut batch,
                    mtp.spec_toks.view(step * 4, 4),
                    mtp.e.f32s(0, e),
                    1,
                )?;
                self.encode_mtp_draft_chain(
                    &mut batch,
                    cur_mtp_pos,
                    draft_rows,
                    mtp.spec_toks.view((step + 1) * 4, 4),
                )?;
            }
            self.encode_embd_to_streams_q8(&mut batch, mtp.spec_toks.view(0, t * 4), t)?;
            if timing >= 2 {
                finish_stage(&mut batch, &prof().stages.mtp_draft)?;
            }
            let flush_at = if timing >= 2 {
                0
            } else if self.cfg.n_layer > 2 {
                2
            } else {
                0
            };
            for il in 0..self.cfg.n_layer {
                self.encode_block(&mut batch, il, pos0, t, Some(k))?;
                if flush_at != 0 && il + 1 == flush_at {
                    batch.flush()?;
                }
            }
            self.encode_verify_head(&mut batch, t)
        })();
        if let Err(err) = res {
            batch.finish().ok();
            return Err(err);
        }
        let encode_ns = t0.map_or(0, elapsed_ns);
        let gpu_ns = if timing >= 2 {
            let ns = batch.finish_gpu_ns()?;
            prof().stages.head.fetch_add(ns, Ordering::Relaxed);
            ns
        } else if timing == 1 {
            batch.finish_gpu_ns()?
        } else {
            batch.finish()?;
            0
        };
        let t_read = (timing > 0).then(Instant::now);

        self.pos = pos0 + t;
        let mtp = self
            .mtp
            .as_mut()
            .ok_or_else(|| Error::Unsupported("nemo graph: missing MTP state".into()))?;
        let base_pos_after_tok = mtp_pos0 + catchup_n + 1;
        mtp.pos = base_pos_after_tok + (k - 1);
        mtp.base_pos_after_tok = base_pos_after_tok;
        mtp.catchup_toks.clear();
        mtp.snap_pos0 = pos0;
        mtp.snap_n = k;
        mtp.verify_slots = t;

        let raw_toks = mtp.spec_toks.read_i32(0, t);
        let mut drafts = Vec::with_capacity(k);
        for &v in &raw_toks[1..t] {
            drafts.push(
                u32::try_from(v)
                    .map_err(|_| Error::Format(format!("nemo mtp: bad draft id {v}")))?,
            );
        }
        let raw_targets = mtp.verify_argmax_idx.read_i32(0, t);
        let mut targets = Vec::with_capacity(t);
        for v in raw_targets {
            targets.push(
                u32::try_from(v)
                    .map_err(|_| Error::Format(format!("nemo verify argmax returned {v}")))?,
            );
        }
        mtp.pending_drafts.clone_from(&drafts);
        if timing > 0 {
            let read_ns = t_read.map_or(0, elapsed_ns);
            let wall_ns = t0.map_or(0, elapsed_ns);
            prof()
                .verify
                .record(t, 0, encode_ns, gpu_ns, wall_ns, read_ns);
        }
        Ok(Some((drafts, targets)))
    }

    /// Commits `accepted` tokens (`1..=verify_slots`) from the active
    /// [`Self::spec_verify`] step: O(1) trunk GDN rollback plus zero-GPU-work
    /// deferred MTP catch-up bookkeeping.
    ///
    /// # Errors
    /// No active verify or `accepted` out of range.
    pub fn spec_commit(&mut self, accepted: usize) -> Result<()> {
        if nemo_timing_level() > 0 {
            let proposed = self.mtp.as_ref().map_or(0, |m| m.pending_drafts.len());
            let p = prof();
            p.mtp_commits.fetch_add(1, Ordering::Relaxed);
            p.mtp_accepted.fetch_add(accepted as u64, Ordering::Relaxed);
            p.mtp_proposed.fetch_add(proposed as u64, Ordering::Relaxed);
        }
        self.swap_restore_snap(accepted)?;
        let e = self.cfg.n_embd;
        let mtp = self
            .mtp
            .as_mut()
            .ok_or_else(|| Error::Unsupported("nemo graph: missing MTP state".into()))?;
        mtp.pos = mtp.base_pos_after_tok;
        let heads = mtp.verify_heads.as_f32_slice(0, accepted * e);
        mtp.catchup_toks.clear();
        if accepted >= 2 {
            let n_catch = accepted - 1;
            mtp.catchup_toks
                .extend_from_slice(&mtp.pending_drafts[..n_catch]);
            mtp.catchup_h.write_f32(0, &heads[..n_catch * e]);
        }
        mtp.pending_h
            .write_f32(0, &heads[(accepted - 1) * e..accepted * e]);
        mtp.pending_drafts.clear();
        mtp.verify_slots = 0;
        Ok(())
    }

    fn hc(&self, t: usize) -> HcShape {
        HcShape {
            n_embd: self.cfg.n_embd,
            n_stream: self.cfg.n_stream,
            n_tokens: t,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn encode_block(
        &self,
        batch: &mut Batch<'_>,
        il: usize,
        pos0: usize,
        t: usize,
        n_snaps: Option<usize>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let n_embd = cfg.n_embd;
        let sh = self.hc(t);
        let streams = self.s.streams.f32s(0, t * n_embd * cfg.n_stream);
        let cur = self.s.cur.f32s(0, t * n_embd);
        let routed = self.s.routed.f32s(0, t * n_embd);
        let upd = self.s.upd.f32s(0, t * n_embd);
        let lw = &self.w.layers[il];
        let stage_prof = nemo_timing_level() >= 2;
        if let FfnRes::Moe(m) = &lw.ffn {
            hc_read_pair(
                batch,
                sh,
                streams,
                lw.attn_read.read.all(),
                lw.attn_read.norm.all(),
                cur,
                m.read.read.all(),
                m.read.norm.all(),
                routed,
                cfg.rms_eps,
            )?;
        } else {
            hc_read(
                batch,
                sh,
                streams,
                lw.attn_read.read.all(),
                lw.attn_read.norm.all(),
                cur,
                cfg.rms_eps,
            )?;
        }
        if stage_prof {
            finish_stage(batch, &prof().stages.hc)?;
        }
        match &lw.mixer {
            MixerRes::Gdn(gw) => self.encode_gdn(batch, il, gw, cur, upd, t, n_snaps)?,
            MixerRes::Attn(aw) => self.encode_attn(batch, il, aw, cur, upd, pos0, t)?,
        }
        if let Some((sc, dirs)) = &self.steering
            && sc.attn_scale() != 0.0
        {
            self.encode_steer_rows(batch, upd, dirs.all(), il, t, sc.attn_scale())?;
        }
        if let (Some(rd), Some(wr)) = (&lw.ffn_read, &lw.ffn_write) {
            hc_write_read(
                batch,
                sh,
                streams,
                lw.attn_write.mix.all(),
                lw.attn_write.write.all(),
                upd,
                rd.read.all(),
                rd.norm.all(),
                cur,
                cfg.rms_eps,
            )?;
            if stage_prof {
                finish_stage(batch, &prof().stages.hc)?;
            }
            match &lw.ffn {
                FfnRes::Moe(m) => {
                    moe::block(batch, cfg, &self.s.moe, m, cur, routed, upd, t)?;
                    if stage_prof {
                        finish_stage(batch, &prof().stages.moe)?;
                    }
                }
                FfnRes::Dense(d) => {
                    moe::dense(batch, cfg, &self.s.moe, d, cur, upd, t)?;
                    if stage_prof {
                        finish_stage(batch, &prof().stages.dense)?;
                    }
                }
                FfnRes::None => {
                    return Err(Error::Format(format!(
                        "nemo graph: block {il} reads for an FFN it does not have"
                    )));
                }
            }
            hc_write(batch, sh, streams, wr.mix.all(), wr.write.all(), upd)?;
            if stage_prof {
                finish_stage(batch, &prof().stages.hc)?;
            }
        } else {
            hc_write(
                batch,
                sh,
                streams,
                lw.attn_write.mix.all(),
                lw.attn_write.write.all(),
                upd,
            )?;
            if stage_prof {
                finish_stage(batch, &prof().stages.hc)?;
            }
        }
        if let Some((sc, dirs)) = &self.steering
            && sc.ffn_scale() != 0.0
        {
            self.encode_steer_streams(batch, streams, dirs.all(), il, t, sc.ffn_scale())?;
        }
        Ok(())
    }

    fn encode_steer_rows(
        &self,
        batch: &mut Batch<'_>,
        x: View<'_>,
        dirs: View<'_>,
        il: usize,
        rows: usize,
        scale: f32,
    ) -> Result<()> {
        let width = self.cfg.n_embd;
        let limit = batch
            .context()
            .max_threads(STEER_ROWS_KERNEL, &[])?
            .min(256)
            .min(width);
        let mut nth = 256usize;
        while nth > limit && nth > 1 {
            nth >>= 1;
        }
        let args = DirectionalSteeringProjectArgs {
            width: u32_of(width, "steering width")?,
            rows: u32_of(rows, "steering rows")?,
            layer: u32_of(il, "steering layer")?,
            n_threads: u32_of(nth, "steering n_threads")?,
            scale,
        };
        batch.dispatch(
            STEER_ROWS_KERNEL,
            0,
            &Args::new()
                .val(0, &args)
                .buf(1, x)
                .buf(2, dirs)
                .tg_mem(nth * 4),
            Grid::Groups([rows, 1, 1], [nth, 1, 1]),
        )
    }

    fn encode_steer_streams(
        &self,
        batch: &mut Batch<'_>,
        streams: View<'_>,
        dirs: View<'_>,
        il: usize,
        t: usize,
        scale: f32,
    ) -> Result<()> {
        let width = self.cfg.n_embd;
        let ns = self.cfg.n_stream;
        let limit = batch
            .context()
            .max_threads(STEER_STREAMS_KERNEL, &[])?
            .min(256)
            .min(width);
        let mut nth = 256usize;
        while nth > limit && nth > 1 {
            nth >>= 1;
        }
        let args = SteerStreamsArgs {
            n_embd: u32_of(width, "steering n_embd")?,
            n_stream: u32_of(ns, "steering n_stream")?,
            n_tokens: u32_of(t, "steering n_tokens")?,
            layer: u32_of(il, "steering layer")?,
            n_threads: u32_of(nth, "steering n_threads")?,
            scale,
        };
        batch.dispatch(
            STEER_STREAMS_KERNEL,
            0,
            &Args::new()
                .val(0, &args)
                .buf(1, streams)
                .buf(2, dirs)
                .tg_mem(nth * 4),
            Grid::Groups([ns, t, 1], [nth, 1, 1]),
        )
    }

    #[allow(clippy::too_many_lines)]
    #[expect(clippy::too_many_arguments, reason = "one GDN block's views and snap")]
    fn encode_gdn(
        &self,
        batch: &mut Batch<'_>,
        il: usize,
        gw: &GdnRes,
        cur: View<'_>,
        upd: View<'_>,
        t: usize,
        n_snaps: Option<usize>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let (heads, dk, dv, steps) = (cfg.gdn_heads, cfg.gdn_dk, cfg.gdn_dv, cfg.householder);
        let ch = cfg.gdn_channels();
        let (nq, nk, nv) = (heads * dk, steps * heads * dk, steps * heads * dv);
        let qkv = self.s.qkv.f32s(0, t * ch);
        let beta = self.s.beta.f32s(0, t * steps * heads);
        let alpha = self.s.alpha.f32s(0, t * heads);
        let gate = self.s.gate.f32s(0, t * heads * dv);
        let mixed = self.s.mixed.f32s(0, t * heads * dv);
        match &gw.qkv {
            QkvRes::Fused(wqkv) => {
                if t == 1 && wqkv.ty == WType::Q8_0 && gw.wg.ty == WType::Q8_0 {
                    q8_pair(batch, qkv, gate, wqkv, &gw.wg, cur)?;
                } else {
                    gemv(batch, qkv, wqkv, cur, t)?;
                    gemv(batch, gate, &gw.wg, cur, t)?;
                }
            }
            QkvRes::Split { wq, wk, wv } => {
                if t == 1 {
                    gemv(batch, qkv.f32s(0, nq), wq, cur, 1)?;
                    gemv(batch, qkv.f32s(nq, nk), wk, cur, 1)?;
                    gemv(batch, qkv.f32s(nq + nk, nv), wv, cur, 1)?;
                } else {
                    let packed = self.s.packed.as_ref().ok_or_else(|| {
                        Error::Format("nemo graph: split GDN qkv without packed scratch".into())
                    })?;
                    let pq = packed.f32s(0, t * nq);
                    let pk = packed.f32s(t * nq, t * nk);
                    let pv = packed.f32s(t * (nq + nk), t * nv);
                    gemv(batch, pq, wq, cur, t)?;
                    gemv(batch, pk, wk, cur, t)?;
                    gemv(batch, pv, wv, cur, t)?;
                    pack_cols(batch, pq, qkv, t, nq, ch, 0)?;
                    pack_cols(batch, pk, qkv, t, nk, ch, nq)?;
                    pack_cols(batch, pv, qkv, t, nv, ch, nq + nk)?;
                }
                gemv(batch, gate, &gw.wg, cur, t)?;
            }
        }
        if t == 1 && gw.beta.ty == WType::Q8_0 && gw.alpha.ty == WType::Q8_0 {
            q8_pair(batch, beta, alpha, &gw.beta, &gw.alpha, cur)?;
        } else {
            gemv(batch, beta, &gw.beta, cur, t)?;
            gemv(batch, alpha, &gw.alpha, cur, t)?;
        }
        let stage_prof = nemo_timing_level() >= 2;
        if stage_prof {
            finish_stage(batch, &prof().stages.gdn_proj)?;
        }
        let (Some(st), Some(conv)) = (&self.gdn_s[il], &self.gdn_conv[il]) else {
            return Err(Error::Format(format!(
                "nemo graph: block {il} has no GDN state"
            )));
        };
        let state = gdn::State {
            s: st.all(),
            conv: conv.all(),
        };
        let proj = Proj {
            qkv,
            beta,
            alpha,
            gate,
        };
        if let Some(ns) = n_snaps {
            let mtp = self
                .mtp
                .as_ref()
                .ok_or_else(|| Error::Format("nemo graph: snap without MTP state".into()))?;
            let ss = |slot: usize| -> Result<View<'_>> {
                mtp.snap_s[slot][il]
                    .as_ref()
                    .map(Buffer::all)
                    .ok_or_else(|| Error::Format(format!("nemo graph: block {il} has no snap_s")))
            };
            let sc = |slot: usize| -> Result<View<'_>> {
                mtp.snap_conv[slot][il]
                    .as_ref()
                    .map(Buffer::all)
                    .ok_or_else(|| {
                        Error::Format(format!("nemo graph: block {il} has no snap_conv"))
                    })
            };
            let snap = gdn::Snap {
                s: [ss(0)?, ss(1)?, ss(2)?],
                conv: [sc(0)?, sc(1)?, sc(2)?],
                n_snaps: ns,
            };
            gdn::mix_snap(batch, cfg, &MixW::of(gw), &state, &proj, mixed, t, &snap)?;
        } else {
            gdn::mix(batch, cfg, &MixW::of(gw), &state, &proj, mixed, t)?;
        }
        if stage_prof {
            finish_stage(batch, &prof().stages.gdn_mix)?;
        }
        gemv(batch, upd, &gw.wo, mixed, t)?;
        if stage_prof {
            finish_stage(batch, &prof().stages.gdn_proj)?;
        }
        Ok(())
    }

    #[expect(clippy::too_many_arguments, reason = "one block's views and position")]
    fn encode_attn(
        &self,
        batch: &mut Batch<'_>,
        il: usize,
        aw: &AttnRes,
        cur: View<'_>,
        upd: View<'_>,
        pos0: usize,
        t: usize,
    ) -> Result<()> {
        let cache: &AttnCache = self
            .kv
            .layer(il)
            .ok_or_else(|| Error::Format(format!("nemo graph: block {il} has no KV cache")))?;
        self.encode_attn_on(batch, aw, cache, cur, upd, pos0, t)
    }

    #[expect(clippy::too_many_arguments, reason = "one attention sublayer")]
    fn encode_attn_on(
        &self,
        batch: &mut Batch<'_>,
        aw: &AttnRes,
        cache: &AttnCache,
        cur: View<'_>,
        upd: View<'_>,
        pos0: usize,
        t: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let (hd, nh, idim, ih) = (cfg.head_dim, cfg.n_head, cfg.idx_dim, cfg.idx_heads);
        let q_rows = self.s.aq.f32s(0, t * nh * hd);
        let k_rows = self.s.ak.f32s(0, t * hd);
        let v_rows = self.s.av.f32s(0, t * hd);
        let ik = self.s.aik.f32s(0, t * idim);
        let att = self.s.att.f32s(0, t * nh * hd);
        if t == 1
            && aw.wq.ty == WType::Q8_0
            && aw.wk.ty == WType::Q8_0
            && aw.wv.ty == WType::Q8_0
            && aw.idx_k.ty == WType::Q8_0
        {
            q8_pair(batch, q_rows, k_rows, &aw.wq, &aw.wk, cur)?;
            q8_pair(batch, v_rows, ik, &aw.wv, &aw.idx_k, cur)?;
        } else {
            gemv(batch, q_rows, &aw.wq, cur, t)?;
            gemv(batch, k_rows, &aw.wk, cur, t)?;
            gemv(batch, v_rows, &aw.wv, cur, t)?;
            gemv(batch, ik, &aw.idx_k, cur, t)?;
        }
        let stage_prof = nemo_timing_level() >= 2;
        if stage_prof {
            finish_stage(batch, &prof().stages.attn_proj)?;
        }
        attn::store_kv(batch, cache, k_rows, v_rows, pos0, t)?;
        indexer::store_keys(
            batch,
            cfg,
            cache,
            ik,
            aw.idx_k_norm.all(),
            aw.idx_k_norm_b.all(),
            pos0,
            t,
        )?;
        let sel = if indexer::active(cfg, pos0, t) {
            let xn = self.s.xn.f32s(0, t * cfg.n_embd);
            norm::layer_norm(
                batch,
                Rows {
                    n: cfg.n_embd,
                    rows: t,
                },
                cur,
                aw.idx_q_norm.all(),
                aw.idx_q_norm_b.all(),
                xn,
                cfg.ln_eps,
            )?;
            let iq = self.s.iq.f32s(0, t * ih * idim);
            let iw = self.s.iw.f32s(0, t * ih);
            gemv(batch, iq, &aw.idx_q_b, xn, t)?;
            gemv(batch, iw, &aw.idx_proj, cur, t)?;
            indexer::scale_weights(batch, cfg, iw, t)?;
            let sel = Sel {
                tokens: self.s.sel_tok.view(0, t * cfg.idx_top_k * 4),
                n: self.s.sel_n.view(0, t * 4),
                stride: cfg.idx_top_k,
            };
            indexer::select(batch, cfg, &self.s.idx, cache, iq, iw, &sel, pos0, t)?.then_some(sel)
        } else {
            None
        };
        attn::attend(
            batch,
            cfg,
            &self.s.attn,
            cache,
            q_rows,
            sel.as_ref(),
            att,
            pos0,
            t,
        )?;
        if stage_prof {
            finish_stage(batch, &prof().stages.attn_core)?;
        }
        gemv(batch, upd, &aw.wo, att, t)?;
        if stage_prof {
            finish_stage(batch, &prof().stages.attn_proj)?;
        }
        Ok(())
    }

    fn encode_argmax(
        &self,
        batch: &mut Batch<'_>,
        logits: View<'_>,
        idx_out: View<'_>,
        n: usize,
    ) -> Result<()> {
        let chunks = n.div_ceil(4096);
        let a1 = ArgmaxArgs {
            n: u32_of(n, "argmax n")?,
            finish: 0,
        };
        batch.dispatch(
            "kernel_qwen4_argmax",
            0,
            &Args::new()
                .val(0, &a1)
                .buf(1, logits)
                .buf(2, self.s.argmax_tmp.all())
                .buf(3, idx_out),
            Grid::Groups([chunks, 1, 1], [256, 1, 1]),
        )?;
        let a2 = ArgmaxArgs {
            n: u32_of(chunks, "argmax chunks")?,
            finish: 1,
        };
        batch.dispatch(
            "kernel_qwen4_argmax",
            0,
            &Args::new()
                .val(0, &a2)
                .buf(1, logits)
                .buf(2, self.s.argmax_tmp.all())
                .buf(3, idx_out),
            Grid::Groups([1, 1, 1], [256, 1, 1]),
        )
    }

    fn encode_head(&self, batch: &mut Batch<'_>, t: usize, do_argmax: bool) -> Result<()> {
        let cfg = &self.cfg;
        let width = cfg.n_embd * cfg.n_stream;
        let last = self.s.streams.f32s((t - 1) * width, width);
        let head = self.s.head.f32s(0, cfg.n_embd);
        hc_read(
            batch,
            self.hc(1),
            last,
            self.w.head_read.all(),
            self.w.output_norm.all(),
            head,
            cfg.rms_eps,
        )?;
        let logits = self.s.logits.f32s(0, cfg.n_vocab);
        gemv(batch, logits, &self.w.output, head, 1)?;
        if do_argmax {
            self.encode_argmax(batch, logits, self.s.argmax_idx.view(0, 4), cfg.n_vocab)?;
        }
        Ok(())
    }

    fn encode_verify_head(&self, batch: &mut Batch<'_>, t: usize) -> Result<()> {
        let cfg = &self.cfg;
        let mtp = self.mtp.as_ref().expect("checked");
        let streams = self.s.streams.f32s(0, t * cfg.n_embd * cfg.n_stream);
        let heads = mtp.verify_heads.f32s(0, t * cfg.n_embd);
        hc_read(
            batch,
            self.hc(t),
            streams,
            self.w.head_read.all(),
            self.w.output_norm.all(),
            heads,
            cfg.rms_eps,
        )?;
        let logits = mtp.verify_logits.f32s(0, t * cfg.n_vocab);
        gemv(batch, logits, &self.w.output, heads, t)?;
        for j in 0..t {
            self.encode_argmax(
                batch,
                mtp.verify_logits.f32s(j * cfg.n_vocab, cfg.n_vocab),
                mtp.verify_argmax_idx.view(j * 4, 4),
                cfg.n_vocab,
            )?;
        }
        Ok(())
    }

    fn encode_mtp_prep(
        &self,
        batch: &mut Batch<'_>,
        mtp_w: &MtpRes,
        e_view: View<'_>,
        h_view: View<'_>,
        cat: View<'_>,
        n: usize,
    ) -> Result<()> {
        let args = MtpPrepArgs {
            n_embd: u32_of(self.cfg.n_embd, "n_embd")?,
            n_tokens: u32_of(n, "n_tokens")?,
            eps: self.cfg.rms_eps,
            pad0: 0,
        };
        batch.dispatch(
            "kernel_nemo_mtp_prep",
            0,
            &Args::new()
                .val(0, &args)
                .buf(1, e_view)
                .buf(2, h_view)
                .buf(3, mtp_w.enorm.all())
                .buf(4, mtp_w.hnorm.all())
                .buf(5, cat),
            Grid::Groups([n, 1, 1], [256, 1, 1]),
        )
    }

    /// Populates `mtp.kv` (K/V + indexer keys) for `n` `(e, h)` pairs at
    /// `pos0` without running attention query/attend or `MoE`. Uses `self.s.upd`
    /// (never `self.s.cur`) so `h_view` may safely live in `self.s.cur`.
    #[expect(clippy::too_many_arguments, reason = "one MTP KV catch-up tile")]
    fn encode_mtp_kv_only(
        &self,
        batch: &mut Batch<'_>,
        mtp_w: &MtpRes,
        mtp: &MtpGraphState,
        e_view: View<'_>,
        h_view: View<'_>,
        pos0: usize,
        n: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let (e, hd, idim) = (cfg.n_embd, cfg.head_dim, cfg.idx_dim);
        let cat = mtp.cat.f32s(0, n * 2 * e);
        let x = mtp.x.f32s(0, n * e);
        let attn_in = self.s.upd.f32s(0, n * e);
        self.encode_mtp_prep(batch, mtp_w, e_view, h_view, cat, n)?;
        gemv(batch, x, &mtp_w.eh_proj, cat, n)?;
        norm::rms_norm(
            batch,
            RmsShape {
                n: e,
                groups: 1,
                tokens: n,
            },
            x,
            mtp_w.attn_norm.all(),
            attn_in,
            cfg.rms_eps,
        )?;
        let aw = &mtp_w.attn;
        let k_rows = self.s.ak.f32s(0, n * hd);
        let v_rows = self.s.av.f32s(0, n * hd);
        let ik = self.s.aik.f32s(0, n * idim);
        if n == 1 && aw.wk.ty == WType::Q8_0 && aw.wv.ty == WType::Q8_0 {
            q8_pair(batch, k_rows, v_rows, &aw.wk, &aw.wv, attn_in)?;
            gemv(batch, ik, &aw.idx_k, attn_in, 1)?;
        } else {
            gemv(batch, k_rows, &aw.wk, attn_in, n)?;
            gemv(batch, v_rows, &aw.wv, attn_in, n)?;
            gemv(batch, ik, &aw.idx_k, attn_in, n)?;
        }
        attn::store_kv(batch, &mtp.kv, k_rows, v_rows, pos0, n)?;
        indexer::store_keys(
            batch,
            cfg,
            &mtp.kv,
            ik,
            aw.idx_k_norm.all(),
            aw.idx_k_norm_b.all(),
            pos0,
            n,
        )
    }

    /// Runs the trunk output head (on all `t` tokens into `self.s.cur`), the
    /// optional final-token logits + argmax, and the MTP KV catch-up for any
    /// deferred `catchup_n` tokens plus the `t` current tokens, updating
    /// `mtp.pending_h` on GPU at the end of the batch.
    fn encode_head_and_mtp_catchup(
        &self,
        batch: &mut Batch<'_>,
        t: usize,
        catchup_n: usize,
        head: bool,
        do_argmax: bool,
    ) -> Result<usize> {
        let cfg = &self.cfg;
        let e = cfg.n_embd;
        let mtp_w = self.w.mtp.as_deref().expect("checked");
        let mtp = self.mtp.as_ref().expect("checked");
        let streams = self.s.streams.f32s(0, t * e * cfg.n_stream);
        let heads = self.s.cur.f32s(0, t * e);
        hc_read(
            batch,
            self.hc(t),
            streams,
            self.w.head_read.all(),
            self.w.output_norm.all(),
            heads,
            cfg.rms_eps,
        )?;
        if head {
            let last_head = self.s.cur.f32s((t - 1) * e, e);
            let logits = self.s.logits.f32s(0, cfg.n_vocab);
            gemv(batch, logits, &self.w.output, last_head, 1)?;
            if do_argmax {
                self.encode_argmax(batch, logits, self.s.argmax_idx.view(0, 4), cfg.n_vocab)?;
            }
        }
        let mut mtp_pos = mtp.pos;
        if mtp_pos + catchup_n + t <= self.cap {
            if catchup_n > 0 {
                self.encode_mtp_kv_only(
                    batch,
                    mtp_w,
                    mtp,
                    mtp.catchup_e.f32s(0, catchup_n * e),
                    mtp.catchup_h.f32s(0, catchup_n * e),
                    mtp_pos,
                    catchup_n,
                )?;
                mtp_pos += catchup_n;
            }
            // Token 0 pairs with the prior `pending_h`.
            self.encode_mtp_kv_only(
                batch,
                mtp_w,
                mtp,
                mtp.e.f32s(0, e),
                mtp.pending_h.f32s(0, e),
                mtp_pos,
                1,
            )?;
            mtp_pos += 1;
            // Tokens 1..t pair contiguously with trunk heads 0..t-1 in `self.s.cur`.
            let mut off = 1usize;
            while off < t {
                let n = (t - off).min(mtp.tile);
                self.encode_mtp_kv_only(
                    batch,
                    mtp_w,
                    mtp,
                    mtp.e.f32s(off * e, n * e),
                    self.s.cur.f32s((off - 1) * e, n * e),
                    mtp_pos,
                    n,
                )?;
                mtp_pos += n;
                off += n;
            }
        }
        batch.copy(mtp.pending_h.f32s(0, e), self.s.cur.f32s((t - 1) * e, e))?;
        Ok(mtp_pos)
    }

    fn encode_embd_lookup_q8(
        &self,
        batch: &mut Batch<'_>,
        tok_ids: View<'_>,
        out_e: View<'_>,
        n: usize,
    ) -> Result<()> {
        let embd_gpu = self
            .w
            .embd_gpu
            .as_ref()
            .ok_or_else(|| Error::Unsupported("nemo graph: missing embd_gpu".into()))?;
        let args = EmbdArgs {
            n_embd: u32_of(self.cfg.n_embd, "embd n_embd")?,
            n_stream: u32_of(self.cfg.n_stream, "embd n_stream")?,
            n_tokens: u32_of(n, "embd n_tokens")?,
            n_vocab: u32_of(self.cfg.n_vocab, "embd n_vocab")?,
            row_bytes: u32_of(self.w.embd.row_bytes(), "embd row_bytes")?,
            pad0: 0,
        };
        batch.dispatch(
            "kernel_nemo_embd_lookup_q8_0",
            0,
            &Args::new()
                .val(0, &args)
                .buf(1, embd_gpu.all())
                .buf(2, tok_ids)
                .buf(3, out_e),
            Grid::Groups([n, 1, 1], [256, 1, 1]),
        )
    }

    fn encode_embd_to_streams_q8(
        &self,
        batch: &mut Batch<'_>,
        tok_ids: View<'_>,
        n: usize,
    ) -> Result<()> {
        let embd_gpu = self
            .w
            .embd_gpu
            .as_ref()
            .ok_or_else(|| Error::Unsupported("nemo graph: missing embd_gpu".into()))?;
        let args = EmbdArgs {
            n_embd: u32_of(self.cfg.n_embd, "embd n_embd")?,
            n_stream: u32_of(self.cfg.n_stream, "embd n_stream")?,
            n_tokens: u32_of(n, "embd n_tokens")?,
            n_vocab: u32_of(self.cfg.n_vocab, "embd n_vocab")?,
            row_bytes: u32_of(self.w.embd.row_bytes(), "embd row_bytes")?,
            pad0: 0,
        };
        let streams = self
            .s
            .streams
            .f32s(0, n * self.cfg.n_embd * self.cfg.n_stream);
        batch.dispatch(
            "kernel_nemo_embd_to_streams_q8_0",
            0,
            &Args::new()
                .val(0, &args)
                .buf(1, embd_gpu.all())
                .buf(2, tok_ids)
                .buf(3, streams),
            Grid::Groups([n, 1, 1], [256, 1, 1]),
        )
    }

    fn encode_mtp_draft_step0(
        &self,
        batch: &mut Batch<'_>,
        mtp_pos0: usize,
        catchup_n: usize,
        draft_rows: usize,
        idx_out: View<'_>,
    ) -> Result<()> {
        let e = self.cfg.n_embd;
        let mtp_w = self.w.mtp.as_deref().expect("checked");
        let mtp = self.mtp.as_ref().expect("checked");
        if catchup_n > 0 {
            self.encode_mtp_kv_only(
                batch,
                mtp_w,
                mtp,
                mtp.catchup_e.f32s(0, catchup_n * e),
                mtp.catchup_h.f32s(0, catchup_n * e),
                mtp_pos0,
                catchup_n,
            )?;
        }
        self.encode_mtp_step(
            batch,
            mtp_w,
            mtp,
            mtp.e.f32s(0, e),
            mtp.pending_h.f32s(0, e),
            mtp_pos0 + catchup_n,
            draft_rows,
            idx_out,
        )
    }

    fn encode_mtp_draft_chain(
        &self,
        batch: &mut Batch<'_>,
        mtp_pos: usize,
        draft_rows: usize,
        idx_out: View<'_>,
    ) -> Result<()> {
        let e = self.cfg.n_embd;
        let mtp_w = self.w.mtp.as_deref().expect("checked");
        let mtp = self.mtp.as_ref().expect("checked");
        self.encode_mtp_step(
            batch,
            mtp_w,
            mtp,
            mtp.e.f32s(0, e),
            mtp.h_out.f32s(0, e),
            mtp_pos,
            draft_rows,
            idx_out,
        )
    }

    /// Full single-token `blk.{n_layer}` MTP step (`nemochonk.cpp:299-308`):
    /// writes `mtp.h_out` and `idx_out` over `draft_rows` of `output.weight`
    /// (using the quantized `Q4_0` draft head when present).
    #[expect(clippy::too_many_arguments, reason = "one MTP single-token draft step")]
    fn encode_mtp_step(
        &self,
        batch: &mut Batch<'_>,
        mtp_w: &MtpRes,
        mtp: &MtpGraphState,
        e_view: View<'_>,
        h_view: View<'_>,
        pos0: usize,
        draft_rows: usize,
        idx_out: View<'_>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let e = cfg.n_embd;
        let rms1 = RmsShape {
            n: e,
            groups: 1,
            tokens: 1,
        };
        let cat = mtp.cat.f32s(0, 2 * e);
        let x = mtp.x.f32s(0, e);
        let cur = self.s.cur.f32s(0, e);
        let upd = self.s.upd.f32s(0, e);
        let res = mtp.res.f32s(0, e);
        let h_out = mtp.h_out.f32s(0, e);

        self.encode_mtp_prep(batch, mtp_w, e_view, h_view, cat, 1)?;
        gemv(batch, x, &mtp_w.eh_proj, cat, 1)?;
        norm::rms_norm(batch, rms1, x, mtp_w.attn_norm.all(), cur, cfg.rms_eps)?;
        self.encode_attn_on(batch, &mtp_w.attn, &mtp.kv, cur, upd, pos0, 1)?;
        moe::add(batch, x, upd, res, e)?;
        norm::rms_norm(batch, rms1, res, mtp_w.ffn_norm.all(), cur, cfg.rms_eps)?;
        let routed = if let Some(pre) = &mtp_w.moe.pre_exp_norm {
            let r = self.s.routed.f32s(0, e);
            norm::rms_norm(batch, rms1, x, pre.all(), r, cfg.rms_eps)?;
            r
        } else {
            cur
        };
        moe::block_mtp(batch, cfg, &self.s.moe, &mtp_w.moe, cur, routed, upd, 1)?;
        moe::add(batch, res, upd, cur, e)?;
        norm::rms_norm(
            batch,
            rms1,
            cur,
            mtp_w.shared_head_norm.all(),
            h_out,
            cfg.rms_eps,
        )?;
        let logits = self.s.logits.f32s(0, draft_rows);
        if let Some(q4) = &self.w.output_draft_q4 {
            let args = DraftQ4Args {
                in_dim: u32_of(e, "draft q4 in_dim")?,
                out_rows: u32_of(draft_rows, "draft q4 out_rows")?,
                row_bytes: u32_of((e / 32) * 18, "draft q4 row_bytes")?,
                pad0: 0,
            };
            batch.dispatch(
                "kernel_nemo_draft_head_q4_0",
                0,
                &Args::new()
                    .val(0, &args)
                    .buf(1, q4.all())
                    .buf(2, h_out)
                    .buf(3, logits),
                Grid::Groups([draft_rows.div_ceil(2), 1, 1], [32, 8, 1]),
            )?;
        } else {
            gemv_rows(batch, logits, &self.w.output, h_out, 1, draft_rows)?;
        }
        self.encode_argmax(batch, logits, idx_out, draft_rows)
    }
}
