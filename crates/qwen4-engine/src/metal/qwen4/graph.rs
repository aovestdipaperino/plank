// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! One-batch Qwen4 Metal graph (`ds4_qwen4_gpu_graph`,
//! `qwen4_graph_stage_inputs`, `qwen4_graph_forward_tokens`, `ds4.c`
//! ~59861-60082) for any `T` in `1..=cap_tokens`.

use std::sync::{Arc, OnceLock};
use std::time::Instant;

use super::args::DirectionalSteeringProjectArgs;
use super::attn::{self, RopeArgs};
use super::cache::LayerCache;
use super::mtp::{self, MAX_MTP_TOKENS, MtpOut, MtpScratch};
use super::profile::{self, Stage};
use super::weights::{ResMixer, Weights};
use super::{
    HC_DIM, IDX_HEAD_DIM, IQ_DIM, KV_DIM, LIN_CONV, LIN_CONV_DIM, LIN_HEAD_DIM, LIN_V_DIM,
    LIN_V_HEADS, N_EMBD, N_HC, N_VOCAB, PLE_CONV, PLE_NGRAM, Q_DIM, Scratch, dense, gdn, hc, moe,
    ple,
};
use crate::metal::{Args, Batch, Buffer, Context, Grid, View};
use crate::qwen4::model::{Model, WType};
use crate::qwen4::mtp::resolve_draft_rows;
use crate::qwen4::ple::{self as cpu_ple, PleHash};
use crate::qwen4::rope::{Rope, text_pos3};
use crate::qwen4::steering::{self, SteeringConfig};
use crate::{Error, Result};

/// Most slots one batched fan-out step decodes ([`Graph::fanout_driver`]):
/// the driver reads each row's argmax back from `s.topk_out`, 256 `i32`s.
pub const MAX_FANOUT_ROWS: usize = 64;

/// Default prefill chunk size (`cap_tokens`) for a Qwen4 Metal [`Graph`].
pub const DEFAULT_PREFILL_CHUNK: usize = 2048;

/// Whether the C's single-token decode fusions (`q8_pair` for GDN `qkv`/`z`,
/// and `hc_combine_norm` with `R`/`hc_u` and `inj`/`inj_alt` ping-pong) are
/// enabled. Controlled by `PLANK_QWEN4_DECODE_FUSIONS` (default off on M5).
#[must_use]
pub fn decode_fusions_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let Ok(val) = std::env::var("PLANK_QWEN4_DECODE_FUSIONS") else {
            return false;
        };
        let s = val.trim();
        if s.is_empty() {
            return true;
        }
        !(s.eq_ignore_ascii_case("0")
            || s.eq_ignore_ascii_case("false")
            || s.eq_ignore_ascii_case("no")
            || s.eq_ignore_ascii_case("off"))
    })
}

/// Optional flush-layer override (`PLANK_QWEN4_FLUSH_LAYER`). Defaults to 2
/// for decode (`t <= 2`, matching the C) and 8 for batched prefill (`t > 2`).
fn default_flush_layer(n_layers: usize, t: usize) -> usize {
    static FLUSH: OnceLock<Option<usize>> = OnceLock::new();
    let cfg = *FLUSH.get_or_init(|| {
        std::env::var("PLANK_QWEN4_FLUSH_LAYER")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
    });
    match cfg {
        Some(v) => v.min(n_layers),
        None if t > 2 && n_layers > 8 => 8,
        None if n_layers > 2 => 2,
        None => 0,
    }
}

/// Maximum rows accepted by [`Out::AllRows`] (`DS4_QWEN4_FT_LIST`, `ds4.c`
/// ~69027).
const MAX_ALL_ROWS: usize = 128;

/// What a [`Graph::forward`] call reads back from the GPU.
#[derive(Debug)]
pub enum Out<'a> {
    /// Do not run the output head or read anything back.
    None,
    /// Run the output head on the last token into `s.logits` without copying to host.
    LastInPlace,
    /// Run the output head on the last token and copy its `N_VOCAB` logits.
    Last(&'a mut [f32]),
    /// Run the output head and `kernel_qwen4_argmax` on the last token and
    /// read back only the 4-byte winning token id.
    Argmax(&'a mut u32),
    /// Run the output head and `kernel_qwen4_topk` on the last token and read
    /// back only the top `k` (`1..=64`) `(token_id, logit)` pairs.
    TopK {
        k: usize,
        out: &'a mut Vec<(u32, f32)>,
    },
    /// Run the output head on every token in the batch (`T <= 128`) and copy
    /// all `T * N_VOCAB` logits.
    AllRows(&'a mut [f32]),
    /// Speculative `T = 2` verify: run the full `N_VOCAB` output head on both
    /// rows into `all_logits`, run `kernel_qwen4_argmax` on each row, and read
    /// back only the two 4-byte winning token ids (retaining `all_logits` for
    /// optional [`Graph::read_verify_slot_logits`]).
    VerifyTwo(&'a mut [u32; 2]),
    /// Speculative `T = 2` verify with fused GPU top-K on both rows in the
    /// same command buffer (eliminates a second GPU sync on sampled MTP).
    VerifyTwoTopK {
        k: usize,
        out: &'a mut [Vec<(u32, f32)>; 2],
    },
    /// Speculative `T = 3` (`K = 2`) verify: full `N_VOCAB` output head and
    /// GPU argmax on all three rows `[token, draft0, draft1]`.
    VerifyThree(&'a mut [u32; 3]),
    /// Speculative `T = 3` (`K = 2`) verify with fused GPU top-K on all three
    /// rows in the same command buffer.
    VerifyThreeTopK {
        k: usize,
        out: &'a mut [Vec<(u32, f32)>; 3],
    },
}

/// One session's GPU state and the graph that advances it
/// (`ds4_qwen4_gpu_graph`).
#[derive(Debug)]
pub struct Graph {
    /// Stages a fan-out driver leaves out of its step, for profiling only
    /// ([`Self::set_profile_skip`]); empty otherwise.
    profile_skip: Vec<String>,
    ctx: Arc<Context>,
    w: Arc<Weights>,
    m: Arc<Model>,
    s: Scratch,
    all_logits: Option<Buffer>,
    rope: RopeArgs,
    ple_hash: PleHash,
    lin_state: Vec<Option<Buffer>>,
    lin_hist: Vec<Option<Buffer>>,
    caches: Vec<Option<LayerCache>>,
    mtp_scratch: Option<MtpScratch>,
    mtp_cache: Option<LayerCache>,
    mtp_pos: usize,
    mtp_draft_rows_override: Option<usize>,
    snap_lin_state: Vec<Option<Buffer>>,
    snap_lin_hist: Vec<Option<Buffer>>,
    snap_ple_hist: Option<Buffer>,
    snap_ple_prev: Vec<u32>,
    snap_pos: usize,
    snap_mrope_delta: i32,
    snap2_lin_state: Vec<Option<Buffer>>,
    snap2_lin_hist: Vec<Option<Buffer>>,
    snap2_ple_hist: Option<Buffer>,
    snap2_ple_prev: Vec<u32>,
    snap2_pos: usize,
    /// Number of active speculative verify rows (`0` = none, `2` = `VerifyTwo`
    /// with `snap_*` valid, `3` = `VerifyThree` with `snap_*` and `snap2_*` valid).
    snap_slots: usize,
    ple_hist: Buffer,
    ple_prev: Vec<u32>,
    pos3: Buffer,
    pos: usize,
    ctx_cap: usize,
    mrope_delta: i32,
    timing_calls: u64,
    steer_dirs: Option<Buffer>,
    steer_digest: String,
    steer_attn_scale: f32,
    steer_ffn_scale: f32,
}

impl Graph {
    /// Allocates per-session GPU state (GDN states and conv histories,
    /// attention f16 K/V and indexer caches, PLE history, positions, and
    /// [`Scratch`]) for up to `ctx_cap` positions and `cap_tokens` tokens per
    /// forward call.
    ///
    /// # Errors
    /// Zero `ctx_cap` or `cap_tokens`, or a Metal buffer allocation failure.
    pub fn new(
        ctx: Arc<Context>,
        w: Arc<Weights>,
        m: Arc<Model>,
        ctx_cap: usize,
        cap_tokens: usize,
    ) -> Result<Self> {
        Self::new_with_yarn(ctx, w, m, ctx_cap, cap_tokens, None)
    }

    /// Like [`Self::new`], with an optional static `YaRN` factor (`> 1.0`).
    ///
    /// # Errors
    /// Zero `ctx_cap` or `cap_tokens`, or a Metal buffer allocation failure.
    pub fn new_with_yarn(
        ctx: Arc<Context>,
        w: Arc<Weights>,
        m: Arc<Model>,
        ctx_cap: usize,
        cap_tokens: usize,
        yarn_factor: Option<f64>,
    ) -> Result<Self> {
        if ctx_cap == 0 || cap_tokens == 0 {
            return Err(Error::Format(
                "qwen4 Graph::new requires nonzero ctx_cap and cap_tokens".into(),
            ));
        }
        let cfg = m.config();
        let n_trunk = cfg.n_trunk();
        let s = Scratch::new(&ctx, cap_tokens, ctx_cap)?;
        let rope = RopeArgs::from_rope(&Rope::from_config(cfg, yarn_factor));
        let ple_hash = PleHash::from_config(cfg);

        let mut lin_state = Vec::with_capacity(n_trunk);
        let mut lin_hist = Vec::with_capacity(n_trunk);
        let mut caches = Vec::with_capacity(n_trunk);
        for il in 0..n_trunk {
            if cfg.is_linear(il) {
                lin_state.push(Some(
                    ctx.buffer(LIN_V_HEADS * LIN_HEAD_DIM * LIN_HEAD_DIM * 4)?,
                ));
                lin_hist.push(Some(ctx.buffer((LIN_CONV - 1) * LIN_CONV_DIM * 4)?));
                caches.push(None);
            } else {
                lin_state.push(None);
                lin_hist.push(None);
                caches.push(Some(LayerCache::new(&ctx, ctx_cap)?));
            }
        }
        let ple_eos = cfg.ple_eos;
        let ple_prev_len = cfg.ple_ngram - 1;
        let ple_hist = ctx.buffer((PLE_CONV - 1) * PLE_NGRAM * HC_DIM * 4)?;
        let ple_prev = vec![ple_eos; ple_prev_len];
        let pos3 = ctx.buffer_lazy(ctx_cap * 16)?;
        let (mtp_scratch, mtp_cache, first_snap, second_snap) = if w.mtp.is_some() {
            (
                Some(MtpScratch::new(&ctx)?),
                Some(LayerCache::new(&ctx, ctx_cap)?),
                alloc_snap_buffers(&ctx, cfg)?,
                alloc_snap_buffers(&ctx, cfg)?,
            )
        } else {
            (
                None,
                None,
                (Vec::new(), Vec::new(), None),
                (Vec::new(), Vec::new(), None),
            )
        };

        Ok(Self {
            ctx,
            w,
            m,
            s,
            all_logits: None,
            rope,
            ple_hash,
            lin_state,
            lin_hist,
            caches,
            mtp_scratch,
            mtp_cache,
            mtp_pos: 0,
            profile_skip: Vec::new(),
            mtp_draft_rows_override: None,
            snap_lin_state: first_snap.0,
            snap_lin_hist: first_snap.1,
            snap_ple_hist: first_snap.2,
            snap_ple_prev: vec![ple_eos; ple_prev_len],
            snap_pos: 0,
            snap_mrope_delta: 0,
            snap2_lin_state: second_snap.0,
            snap2_lin_hist: second_snap.1,
            snap2_ple_hist: second_snap.2,
            snap2_ple_prev: vec![ple_eos; ple_prev_len],
            snap2_pos: 0,
            snap_slots: 0,
            ple_hist,
            ple_prev,
            pos3,
            pos: 0,
            ctx_cap,
            mrope_delta: 0,
            timing_calls: 0,
            steer_dirs: None,
            steer_digest: String::new(),
            steer_attn_scale: 0.0,
            steer_ffn_scale: 0.0,
        })
    }

    /// A new graph on the same weights holding a GPU copy of this graph's
    /// state at `pos()` (GDN states and conv histories, attention rows
    /// `0..pos()` with their block keys, PLE history and previous tokens,
    /// positions, `mrope_delta`, steering), with room for `ctx_cap`
    /// positions and `cap_tokens` tokens per forward. The copy shares nothing
    /// mutable with `self`, so the two advance independently: this is one
    /// sub-agent slot of a batched fan-out. The MTP state is not carried; a
    /// slot decodes without speculation.
    ///
    /// # Errors
    /// `ctx_cap` below `pos()`, or a Metal allocation failure.
    pub fn fork_slot(&self, ctx_cap: usize, cap_tokens: usize) -> Result<Self> {
        let n = self.pos;
        if ctx_cap < n {
            return Err(Error::Format(format!(
                "qwen4 Graph::fork_slot: capacity {ctx_cap} below the {n} tokens held"
            )));
        }
        let mut g = Self::new(
            Arc::clone(&self.ctx),
            Arc::clone(&self.w),
            Arc::clone(&self.m),
            ctx_cap,
            cap_tokens,
        )?;
        g.rope = self.rope;
        self.copy_steering_to(&mut g)?;
        let mut batch = self.ctx.batch()?;
        for (dst, src) in g.lin_state.iter().zip(&self.lin_state) {
            if let (Some(d), Some(s)) = (dst, src) {
                batch.copy(d.all(), s.all())?;
            }
        }
        for (dst, src) in g.lin_hist.iter().zip(&self.lin_hist) {
            if let (Some(d), Some(s)) = (dst, src) {
                batch.copy(d.all(), s.all())?;
            }
        }
        for (dst, src) in g.caches.iter().zip(&self.caches) {
            if let (Some(d), Some(s)) = (dst, src) {
                s.copy_rows_to(&mut batch, d, n)?;
            }
        }
        // The MTP predictor's rows too, so a slot that later decodes alone
        // with speculation drafts from the same history the parent would.
        let mtp_rows = self.mtp_pos.min(n);
        if let (Some(d), Some(s)) = (&g.mtp_cache, &self.mtp_cache) {
            s.copy_rows_to(&mut batch, d, mtp_rows)?;
        }
        batch.copy(g.ple_hist.all(), self.ple_hist.all())?;
        if n > 0 {
            batch.copy(g.pos3.view(0, n * 16), self.pos3.view(0, n * 16))?;
        }
        batch.finish()?;
        g.ple_prev.copy_from_slice(&self.ple_prev);
        g.pos = n;
        g.mtp_pos = if g.mtp_cache.is_some() { mtp_rows } else { 0 };
        g.mrope_delta = self.mrope_delta;
        Ok(g)
    }

    /// Gives `g` this graph's steering direction (a GPU copy), digest and
    /// scales.
    fn copy_steering_to(&self, g: &mut Self) -> Result<()> {
        if let Some(src) = &self.steer_dirs {
            let dst = g.ctx.buffer_lazy(src.len())?;
            let mut batch = self.ctx.batch()?;
            batch.copy(dst.all(), src.all())?;
            batch.finish()?;
            g.steer_dirs = Some(dst);
        } else {
            g.steer_dirs = None;
        }
        g.steer_digest.clone_from(&self.steer_digest);
        g.steer_attn_scale = self.steer_attn_scale;
        g.steer_ffn_scale = self.steer_ffn_scale;
        Ok(())
    }

    /// The driver of a batched fan-out step ([`Self::forward_slots_greedy`]):
    /// a graph on the same weights holding no session state of its own (one
    /// position) whose scratch holds `rows` rows, one per slot, and which
    /// carries this graph's steering.
    ///
    /// # Errors
    /// `rows` outside `1..=MAX_FANOUT_ROWS`, or a Metal allocation failure.
    pub fn fanout_driver(&self, rows: usize) -> Result<Self> {
        if rows == 0 || rows > MAX_FANOUT_ROWS {
            return Err(Error::Unsupported(format!(
                "qwen4 fan-out of {rows} slots; at most {MAX_FANOUT_ROWS}"
            )));
        }
        let mut g = Self::new(
            Arc::clone(&self.ctx),
            Arc::clone(&self.w),
            Arc::clone(&self.m),
            1,
            rows,
        )?;
        g.rope = self.rope;
        self.copy_steering_to(&mut g)?;
        Ok(g)
    }

    /// Rows a [`Self::fanout_driver`] accepts: one `i32` argmax per row in
    /// `s.topk_out`.
    #[must_use]
    pub const fn fanout_driver_rows(&self) -> usize {
        self.s.cap_tokens
    }

    /// Profiling only: makes this fan-out driver leave `stages` out of every
    /// [`Self::forward_slots_greedy`] step (`ple`, `plerow`, `hc`, `proj`,
    /// `gdnrow`, `attnrow`, `moe`, `head`). The step's tokens and the slots'
    /// state are then wrong; only its time means anything.
    #[doc(hidden)]
    pub fn set_profile_skip(&mut self, stages: &[&str]) {
        self.profile_skip = stages.iter().map(|&s| s.to_owned()).collect();
    }

    /// One batched decode step across fan-out slots: `toks[i]` is fed to
    /// `slots[i]` at that slot's own position, and the argmax of each row is
    /// returned in order. `self` is a [`Self::fanout_driver`]; the slots are
    /// [`Self::fork_slot`] graphs on the same weights.
    ///
    /// Everything row-independent runs once over all rows in the driver's
    /// scratch, so the weights it reads are read once per step rather than
    /// once per slot: the HC mixes, the PLE key/value projections and gate,
    /// the GDN `qkv`/`z` projections, norm and output projection, the
    /// attention input and output projections, the `MoE` and shared expert, and
    /// the output head. Only what carries per-sequence state runs per slot:
    /// the PLE conv and the GDN front and scan bound straight to the slot's
    /// row of the driver's scratch and to the slot's own history and state,
    /// and the attention core on the slot's own scratch and cache, its row
    /// copied in and out. One command buffer encodes the whole step.
    ///
    /// When `logits` is given it receives every row's `N_VOCAB` logits.
    ///
    /// # Errors
    /// A row count outside `1..=fanout_driver_rows()` or unequal to
    /// `slots.len()`, a token outside the vocabulary, a full slot, or a Metal
    /// failure. A slot's state is undefined after a failure.
    ///
    /// # Panics
    /// Never: every per-slot layer buffer exists for that layer's kind.
    #[allow(clippy::too_many_lines)]
    pub fn forward_slots_greedy(
        &mut self,
        slots: &mut [&mut Self],
        toks: &[u32],
        logits: Option<&mut [f32]>,
    ) -> Result<Vec<u32>> {
        let b = toks.len();
        if b == 0 || b > self.s.cap_tokens || slots.len() != b {
            return Err(Error::Unsupported(format!(
                "qwen4 forward_slots_greedy: {b} tokens for {} slots on a {}-row driver",
                slots.len(),
                self.s.cap_tokens
            )));
        }
        if logits.as_ref().is_some_and(|l| l.len() < b * N_VOCAB) {
            return Err(Error::Format(
                "qwen4 forward_slots_greedy: logits slice too short".into(),
            ));
        }
        for (slot, &tok) in slots.iter().zip(toks) {
            if tok as usize >= N_VOCAB {
                return Err(Error::Format(format!(
                    "qwen4 token {tok} is outside the vocabulary ({N_VOCAB})"
                )));
            }
            if slot.pos + 1 > slot.ctx_cap {
                return Err(Error::Format(format!(
                    "qwen4 fan-out slot is full ({} of {})",
                    slot.pos, slot.ctx_cap
                )));
            }
        }
        let need = b * N_VOCAB * 4;
        if self.all_logits.as_ref().is_none_or(|buf| buf.len() < need) {
            self.all_logits = Some(self.ctx.buffer_lazy(need)?);
        }

        // Host staging: embeddings into the driver's rows; each slot's
        // position and PLE n-gram rows into the slot itself.
        let cfg = self.m.config();
        let heads = (cfg.ple_ngram - 1) * cfg.ple_heads_per_ngram;
        let mut r_host = vec![0.0f32; b * HC_DIM];
        let mut ids = [0u32; 32];
        debug_assert!(heads <= ids.len());
        let mut ple_host = vec![0.0f32; b * N_EMBD];
        for (i, (slot, &tok)) in slots.iter_mut().zip(toks).enumerate() {
            let base = i * HC_DIM;
            self.m.embedding(tok, &mut r_host[base..base + N_EMBD])?;
            for st in 1..cfg.n_hc {
                r_host.copy_within(base..base + N_EMBD, base + st * N_EMBD);
            }
            let logical = i64::try_from(slot.pos)
                .map_err(|_| Error::Format("pos fits i64".into()))?
                + i64::from(slot.mrope_delta);
            let p = text_pos3(
                u32::try_from(logical).map_err(|_| Error::Format("pos fits u32".into()))?,
            );
            let row = [
                p[0].cast_signed(),
                p[1].cast_signed(),
                p[2].cast_signed(),
                0,
            ];
            slot.pos3.write_i32(slot.pos * 4, &row);
            cpu_ple::step_rows(&slot.ple_hash, tok, &mut slot.ple_prev, &mut ids[..heads]);
            self.m
                .ngram_rows(&ids[..heads], &mut ple_host[i * N_EMBD..(i + 1) * N_EMBD])?;
        }
        self.s.r.write_f32(0, &r_host);
        self.s.ple_emb.write_f32(0, &ple_host);

        let this: &Self = self;
        let slots_ro: Vec<&Self> = slots.iter().map(|g| &**g).collect();
        let skip = |stage: &str| this.profile_skip.iter().any(|s| s == stage);
        let mut batch = this.ctx.batch()?;
        let r = &this.s.r;
        for (il, layer) in this.w.layers.iter().enumerate() {
            if let Some(ple_w) = layer.ple.as_ref().filter(|_| !skip("ple")) {
                ple::gate(&mut batch, &this.s, ple_w, r.all(), b)?;
                for (i, slot) in slots_ro.iter().enumerate().filter(|_| !skip("plerow")) {
                    ple::conv_row(
                        &mut batch,
                        ple_w,
                        r.f32s(i * HC_DIM, HC_DIM),
                        this.s.ple_gated.f32s(i * HC_DIM, HC_DIM),
                        this.s.ple_normed.f32s(i * HC_DIM, HC_DIM),
                        slot.ple_hist.all(),
                    )?;
                }
            }

            if !skip("hc") {
                hc::mix(&mut batch, &this.s, &layer.hc_attn, r.all(), b)?;
            }

            match &layer.mixer {
                ResMixer::Gdn(gw) => {
                    if !skip("proj") {
                        gdn::project(&mut batch, &this.s, gw, b)?;
                    }
                    for (i, slot) in slots_ro.iter().enumerate().filter(|_| !skip("gdnrow")) {
                        let st = slot.lin_state[il].as_ref().expect("GDN state");
                        let hi = slot.lin_hist[il].as_ref().expect("GDN hist");
                        gdn::front_scan_row(
                            &mut batch,
                            gw,
                            this.s.qkv.f32s(i * LIN_CONV_DIM, LIN_CONV_DIM),
                            this.s.mixed.f32s(i * N_EMBD, N_EMBD),
                            this.s.ga.f32s(i * LIN_V_HEADS, LIN_V_HEADS),
                            this.s.gb.f32s(i * LIN_V_HEADS, LIN_V_HEADS),
                            this.s.lin_o.f32s(i * LIN_V_DIM, LIN_V_DIM),
                            st.all(),
                            hi.all(),
                        )?;
                    }
                    if !skip("proj") {
                        gdn::out_rows(&mut batch, &this.s, gw, b)?;
                    }
                }
                ResMixer::Attn(aw) => {
                    if !skip("proj") {
                        attn::project(&mut batch, &this.s, aw, b)?;
                    }
                    for (i, slot) in slots_ro.iter().enumerate().filter(|_| !skip("attnrow")) {
                        // The core's temporaries are sized by the slot's own
                        // context, so it runs on the slot's scratch, reading
                        // its projected row from the driver's rows and
                        // writing its output back there.
                        let io = attn::CoreIo {
                            qg: this.s.qg.f32s(i * 2 * Q_DIM, 2 * Q_DIM),
                            kp: this.s.kp.f32s(i * KV_DIM, KV_DIM),
                            vp: this.s.vp.f32s(i * KV_DIM, KV_DIM),
                            iq: this.s.iq.f32s(i * IQ_DIM, IQ_DIM),
                            ik: this.s.ik.f32s(i * IDX_HEAD_DIM, IDX_HEAD_DIM),
                            attn_o: this.s.attn_o.f32s(i * Q_DIM, Q_DIM),
                        };
                        let cache = slot.caches[il].as_ref().expect("attention cache");
                        attn::core_io(
                            &mut batch,
                            &slot.s,
                            &io,
                            aw,
                            cache,
                            slot.pos3.all(),
                            &slot.rope,
                            slot.pos,
                            1,
                        )?;
                    }
                    if !skip("proj") {
                        dense::gemv(
                            &mut batch,
                            this.s.blk.all(),
                            &aw.out,
                            this.s.attn_o.all(),
                            b,
                        )?;
                    }
                }
            }
            this.encode_steering_if_active(
                &mut batch,
                this.s.blk.all(),
                il,
                b,
                this.steer_attn_scale,
            )?;

            let (mut r_alt, mut inj_alt) = (false, false);
            if !skip("hc") {
                this.encode_hc_ffn(
                    &mut batch,
                    &layer.hc_ffn,
                    b,
                    false,
                    &mut r_alt,
                    &mut inj_alt,
                )?;
            }
            debug_assert!(!r_alt, "no ping-pong without decode fusions");
            let inj = if inj_alt {
                &this.s.inj_alt
            } else {
                &this.s.inj
            };
            if !skip("moe") {
                moe::step_with_r(&mut batch, &this.s, &layer.ffn, r.all(), inj.all(), b)?;
            }
            this.encode_steering_if_active(
                &mut batch,
                r.all(),
                il,
                b * N_HC,
                this.steer_ffn_scale,
            )?;
            if il + 1 == 2 {
                batch.flush()?;
            }
        }

        let all = this.all_logits.as_ref().expect("allocated above");
        if !skip("head") {
            hc::mix(&mut batch, &this.s, &this.w.output_hc, r.all(), b)?;
            dense::gemv(&mut batch, all.all(), &this.w.output, this.s.mixed.all(), b)?;
        }
        for i in 0..b {
            moe::argmax_to(
                &mut batch,
                &this.s,
                all.f32s(i * N_VOCAB, N_VOCAB),
                this.s.topk_out.view(i * 4, 4),
                N_VOCAB,
            )?;
        }
        batch.finish()?;

        let raw = self.s.topk_out.read_i32(0, b);
        let mut out = Vec::with_capacity(b);
        for v in raw {
            out.push(
                u32::try_from(v)
                    .map_err(|_| Error::Format(format!("qwen4 fan-out argmax returned {v}")))?,
            );
        }
        if let Some(dst) = logits {
            let rows = self
                .all_logits
                .as_ref()
                .expect("allocated")
                .read_f32(0, b * N_VOCAB);
            dst[..b * N_VOCAB].copy_from_slice(&rows);
        }
        for slot in slots.iter_mut() {
            slot.pos += 1;
            slot.snap_slots = 0;
        }
        Ok(out)
    }

    /// Number of tokens currently in the session state.
    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    /// Maximum number of positions this graph holds.
    #[must_use]
    pub const fn ctx_cap(&self) -> usize {
        self.ctx_cap
    }

    /// Maximum tokens accepted by a single [`Graph::forward`] call.
    #[must_use]
    pub const fn cap_tokens(&self) -> usize {
        self.s.cap_tokens
    }

    /// Total bytes held by the graph's [`Scratch`] buffers (plus MTP scratch
    /// when allocated).
    #[must_use]
    pub fn scratch_bytes(&self) -> u64 {
        self.s.bytes() + self.mtp_scratch.as_ref().map_or(0, MtpScratch::bytes)
    }

    /// Whether the loaded model carries a layer-40 MTP predictor.
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp_scratch.is_some()
    }

    /// Next position in the MTP predictor's KV cache.
    #[must_use]
    pub const fn mtp_pos(&self) -> usize {
        self.mtp_pos
    }

    /// Leading row count used for argmax-only MTP drafting
    /// (`PLANK_QWEN4_MTP_DRAFT_ROWS`, default `65_536`).
    #[must_use]
    pub fn mtp_draft_rows() -> usize {
        mtp::draft_rows_from_env()
    }

    /// Overrides the leading row count used by [`MtpOut::Argmax`] on this
    /// graph (`Some(0)` or `Some(>= N_VOCAB)` -> full `N_VOCAB`; `None`
    /// restores `PLANK_QWEN4_MTP_DRAFT_ROWS` / `65_536`).
    pub fn set_mtp_draft_rows(&mut self, rows: Option<usize>) {
        self.mtp_draft_rows_override = rows.map(|r| resolve_draft_rows(r, N_VOCAB));
    }

    /// Effective leading row count used by [`MtpOut::Argmax`] on this graph.
    #[must_use]
    pub fn effective_mtp_draft_rows(&self) -> usize {
        self.mtp_draft_rows_override
            .unwrap_or_else(Self::mtp_draft_rows)
    }

    /// Zeroes layer 40's MTP cache rows `pos..mtp_pos` and clamps `mtp_pos`
    /// to `pos`.
    pub fn truncate_mtp(&mut self, pos: usize) {
        if let Some(cache) = &mut self.mtp_cache
            && pos < self.mtp_pos
        {
            cache.zero_rows(pos, self.mtp_pos);
        }
        self.mtp_pos = self.mtp_pos.min(pos);
    }

    /// Installs or clears directional steering on this graph.
    ///
    /// # Errors
    /// If `cfg`'s direction length does not match `n_trunk * N_EMBD` or a
    /// Metal buffer allocation fails.
    pub fn set_steering(&mut self, cfg: Option<&SteeringConfig>) -> Result<()> {
        let Some(cfg) = cfg else {
            self.steer_dirs = None;
            self.steer_digest.clear();
            self.steer_attn_scale = 0.0;
            self.steer_ffn_scale = 0.0;
            return Ok(());
        };
        let want = self.w.layers.len() * N_EMBD;
        if cfg.dirs().len() != want {
            return Err(Error::Format(format!(
                "qwen4 metal steering: got {} floats, expected {want}",
                cfg.dirs().len()
            )));
        }
        let buf = match &self.steer_dirs {
            Some(b) => b,
            None => self.steer_dirs.insert(self.ctx.buffer_lazy(want * 4)?),
        };
        buf.write_f32(0, cfg.dirs());
        cfg.digest().clone_into(&mut self.steer_digest);
        self.steer_attn_scale = cfg.attn_scale();
        self.steer_ffn_scale = cfg.ffn_scale();
        Ok(())
    }

    /// Canonical steering variant string (empty when unsteered or inactive).
    #[must_use]
    pub fn steering_variant(&self) -> String {
        if self.steer_dirs.is_none() {
            String::new()
        } else {
            steering::format_variant(
                &self.steer_digest,
                self.steer_attn_scale,
                self.steer_ffn_scale,
            )
        }
    }

    /// Active FFN steering scale when a direction vector is loaded.
    #[must_use]
    pub const fn steering_ffn(&self) -> Option<f32> {
        if self.steer_dirs.is_some() {
            Some(self.steer_ffn_scale)
        } else {
            None
        }
    }

    /// Updates the FFN steering scale live without resetting KV state.
    ///
    /// # Errors
    /// [`Error::Format`] if `scale` is non-finite, outside `-100..=100`, or
    /// non-zero when no direction vector is loaded.
    pub fn set_steering_ffn(&mut self, scale: f32) -> Result<()> {
        SteeringConfig::validate_scale(scale)?;
        if self.steer_dirs.is_none() && scale != 0.0 {
            return Err(Error::Format(
                "qwen4 metal: cannot set non-zero steering scale without a loaded direction vector"
                    .into(),
            ));
        }
        self.steer_ffn_scale = if scale == 0.0 { 0.0 } else { scale };
        Ok(())
    }

    /// Replaces the steering direction matrix and FFN scale live without
    /// resetting KV state, lazily allocating the GPU buffer on first use.
    ///
    /// # Errors
    /// [`Error::Format`] if `dirs.len() != n_trunk * N_EMBD` or `ffn` is
    /// invalid, or a Metal buffer allocation failure.
    pub fn set_steering_direction(&mut self, dirs: &[f32], digest: String, ffn: f32) -> Result<()> {
        SteeringConfig::validate_scale(ffn)?;
        let want = self.w.layers.len() * N_EMBD;
        if dirs.len() != want {
            return Err(Error::Format(format!(
                "qwen4 metal steering: got {} floats, expected {want}",
                dirs.len()
            )));
        }
        let buf = match &self.steer_dirs {
            Some(b) => b,
            None => self.steer_dirs.insert(self.ctx.buffer_lazy(want * 4)?),
        };
        buf.write_f32(0, dirs);
        self.steer_digest = digest;
        self.steer_ffn_scale = if ffn == 0.0 { 0.0 } else { ffn };
        Ok(())
    }

    /// Resets the recurrent state and position to 0 (`qwen4_graph_reset`,
    /// `ds4.c` ~59297). Attention K/V rows past `pos` are never read and are
    /// overwritten as new tokens arrive.
    pub fn reset(&mut self) {
        for buf in self.lin_state.iter_mut().flatten() {
            let len = buf.len();
            buf.slice_mut(0, len).fill(0);
        }
        for buf in self.lin_hist.iter_mut().flatten() {
            let len = buf.len();
            buf.slice_mut(0, len).fill(0);
        }
        let ple_len = self.ple_hist.len();
        self.ple_hist.slice_mut(0, ple_len).fill(0);
        self.ple_prev.fill(self.m.config().ple_eos);
        if let Some(cache) = &mut self.mtp_cache {
            cache.zero_rows(0, self.mtp_pos);
        }
        self.mtp_pos = 0;
        self.snap_slots = 0;
        self.snap_pos = 0;
        self.snap2_pos = 0;
        self.snap_mrope_delta = 0;
        self.snap_ple_prev.fill(self.m.config().ple_eos);
        self.snap2_ple_prev.fill(self.m.config().ple_eos);
        self.pos = 0;
        self.mrope_delta = 0;
    }

    fn text_pos3_at(&self, pos: usize) -> Result<[i32; 4]> {
        let logical = i64::try_from(pos).map_err(|_| Error::Format("pos fits i64".into()))?
            + i64::from(self.mrope_delta);
        let p =
            text_pos3(u32::try_from(logical).map_err(|_| Error::Format("pos fits u32".into()))?);
        Ok([
            p[0].cast_signed(),
            p[1].cast_signed(),
            p[2].cast_signed(),
            0,
        ])
    }

    /// `qwen4_graph_stage_inputs` (`ds4.c` ~59861): reads `token_embd` rows
    /// and tiles them to 4 streams in `s.r`, writes `text_pos3` at `pos..`,
    /// and gathers PLE n-gram rows in groups of 256 into `s.ple_emb`.
    fn stage_inputs(&mut self, toks: &[u32]) -> Result<()> {
        let t = toks.len();
        let cfg = self.m.config();
        let heads = (cfg.ple_ngram - 1) * cfg.ple_heads_per_ngram;
        if t == 1 {
            let tok = toks[0];
            let mut emb = [0.0f32; N_EMBD];
            self.m.embedding(tok, &mut emb)?;
            for s in 0..cfg.n_hc {
                self.s.r.write_f32(s * N_EMBD, &emb);
            }
            let pos3_row = self.text_pos3_at(self.pos)?;
            self.pos3.write_i32(self.pos * 4, &pos3_row);
            let mut ids = [0u32; 32];
            debug_assert!(heads <= ids.len());
            cpu_ple::step_rows(&self.ple_hash, tok, &mut self.ple_prev, &mut ids[..heads]);
            self.m.ngram_rows(&ids[..heads], &mut emb)?;
            self.s.ple_emb.write_f32(0, &emb);
            return Ok(());
        }
        let mut r_host = vec![0.0f32; t * HC_DIM];
        let mut pos3_host = vec![0i32; t * 4];
        for (i, &tok) in toks.iter().enumerate() {
            let base = i * HC_DIM;
            self.m.embedding(tok, &mut r_host[base..base + N_EMBD])?;
            for s in 1..cfg.n_hc {
                r_host.copy_within(base..base + N_EMBD, base + s * N_EMBD);
            }
            let row = self.text_pos3_at(self.pos + i)?;
            pos3_host[i * 4..i * 4 + 4].copy_from_slice(&row);
        }
        self.s.r.write_f32(0, &r_host);
        self.pos3.write_i32(self.pos * 4, &pos3_host);
        self.stage_ple_rows(toks, heads)
    }

    /// Runs a chunk of visual embeddings (`embd.len() == pos3_rows.len() * N_EMBD`)
    /// through the Metal trunk + optional head, using `ple_tok` for PLE n-grams.
    ///
    /// # Errors
    /// Bad chunk size, context overflow, or Metal failure.
    pub fn forward_vision_chunk(
        &mut self,
        embd: &[f32],
        pos3_rows: &[[i32; 4]],
        ple_tok: u32,
        out: Out<'_>,
    ) -> Result<()> {
        let t = pos3_rows.len();
        if t == 0 || t > self.cap_tokens() {
            return Err(Error::Format(format!(
                "qwen4 metal vision: chunk {t} outside 1..={}",
                self.cap_tokens()
            )));
        }
        if embd.len() != t * N_EMBD {
            return Err(Error::Format(format!(
                "qwen4 metal vision: embd len {} != {t}*{N_EMBD}",
                embd.len()
            )));
        }
        if self.pos + t > self.ctx_cap {
            return Err(Error::Format(format!(
                "qwen4 metal vision: {} + {t} exceeds ctx_cap {}",
                self.pos, self.ctx_cap
            )));
        }
        let cfg = self.m.config();
        let heads = (cfg.ple_ngram - 1) * cfg.ple_heads_per_ngram;
        let mut r_host = vec![0.0f32; t * HC_DIM];
        let mut pos3_host = vec![0i32; t * 4];
        for i in 0..t {
            let base = i * HC_DIM;
            r_host[base..base + N_EMBD].copy_from_slice(&embd[i * N_EMBD..(i + 1) * N_EMBD]);
            for s in 1..cfg.n_hc {
                r_host.copy_within(base..base + N_EMBD, base + s * N_EMBD);
            }
            pos3_host[i * 4..i * 4 + 4].copy_from_slice(&pos3_rows[i]);
        }
        self.s.r.write_f32(0, &r_host);
        self.pos3.write_i32(self.pos * 4, &pos3_host);
        let ple_toks = vec![ple_tok; t];
        self.stage_ple_rows(&ple_toks, heads)?;

        let pos0 = self.pos;
        let flush_layer = default_flush_layer(self.w.layers.len(), t);
        let mut batch = self.ctx.batch()?;
        let r_alt = self.encode_trunk(&mut batch, pos0, t, false, flush_layer, 0)?;
        self.encode_head(&mut batch, t, r_alt, &out)?;
        batch.finish()?;
        self.read_out(t, out)?;
        self.pos += t;
        self.snap_slots = 0;
        Ok(())
    }

    /// Adjusts `mrope_delta` after a 2D vision span.
    pub(crate) fn add_mrope_delta(&mut self, delta: i32) {
        self.mrope_delta += delta;
    }

    fn stage_ple_rows(&mut self, toks: &[u32], heads: usize) -> Result<()> {
        let t = toks.len();
        let mut ple_host = vec![0.0f32; t * N_EMBD];
        if t >= 512 {
            let mut all_ids = vec![0u32; t * heads];
            for (i, &tok) in toks.iter().enumerate() {
                cpu_ple::step_rows(
                    &self.ple_hash,
                    tok,
                    &mut self.ple_prev,
                    &mut all_ids[i * heads..(i + 1) * heads],
                );
            }
            let n_threads = 4usize.min(t / 256).max(1);
            let chunk_toks = t.div_ceil(n_threads);
            let m = &*self.m;
            std::thread::scope(|scope| -> Result<()> {
                let mut handles = Vec::with_capacity(n_threads);
                for (ti, out_chunk) in ple_host.chunks_mut(chunk_toks * N_EMBD).enumerate() {
                    let start = ti * chunk_toks;
                    let count = out_chunk.len() / N_EMBD;
                    let ids_slice = &all_ids[start * heads..(start + count) * heads];
                    handles.push(scope.spawn(move || -> Result<()> {
                        for off in (0..count).step_by(256) {
                            let n = (count - off).min(256);
                            m.ngram_rows(
                                &ids_slice[off * heads..(off + n) * heads],
                                &mut out_chunk[off * N_EMBD..(off + n) * N_EMBD],
                            )?;
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    h.join().map_err(|_| {
                        Error::Format("qwen4 stage_inputs thread panicked".into())
                    })??;
                }
                Ok(())
            })?;
        } else {
            let mut ids = vec![0u32; 256 * heads];
            for (i, &tok) in toks.iter().enumerate() {
                let slot = i % 256;
                cpu_ple::step_rows(
                    &self.ple_hash,
                    tok,
                    &mut self.ple_prev,
                    &mut ids[slot * heads..(slot + 1) * heads],
                );
                if slot == 255 || i + 1 == t {
                    let start = (i / 256) * 256;
                    let count = i - start + 1;
                    self.m.ngram_rows(
                        &ids[..count * heads],
                        &mut ple_host[start * N_EMBD..(start + count) * N_EMBD],
                    )?;
                }
            }
        }
        self.s.ple_emb.write_f32(0, &ple_host);
        Ok(())
    }

    /// `qwen4_graph_forward_tokens` (`ds4.c` ~59910) for any `toks.len()` in
    /// `1..=cap_tokens`: stages inputs on the host, encodes all 40 trunk
    /// layers (with a [`Batch::flush`] after layer 2 so the GPU starts while
    /// the host encodes the rest) plus the output head when requested (last
    /// row only unless [`Out::AllRows`]), executes, and reads back the
    /// requested output.
    ///
    /// # Errors
    /// `toks.len() == 0` or above `cap_tokens`, `Out::AllRows` with `T > 128`,
    /// a token outside the vocabulary, `pos + toks.len() > ctx_cap`, an
    /// undersized output slice, or a Metal or file-read failure.
    pub fn forward(&mut self, toks: &[u32], out: Out<'_>) -> Result<()> {
        let t = toks.len();
        self.validate_forward(toks, &out)?;

        let pos0 = self.pos;
        let timing = profile::level();
        let prof_on = (timing == 2 && t > 1) || (timing == 3 && t == 1);
        let flush_layer = if timing < 2 {
            default_flush_layer(self.w.layers.len(), t)
        } else {
            0
        };

        let t0 = (timing > 0).then(Instant::now);
        self.stage_inputs(toks)?;
        let t1 = (timing > 0).then(Instant::now);

        let mut batch = self.ctx.batch()?;
        let r_alt = self.encode_trunk(&mut batch, pos0, t, prof_on, flush_layer, 0)?;
        self.encode_head(&mut batch, t, r_alt, &out)?;

        let t2 = (timing > 0).then(Instant::now);
        let gpu_ns = if timing > 0 {
            batch.finish_gpu_ns()?
        } else {
            batch.finish()?;
            0
        };
        let t3 = (timing > 0).then(Instant::now);

        self.read_out(t, out)?;
        self.pos += t;
        self.snap_slots = 0;

        if timing > 0
            && let (Some(t0), Some(t1), Some(t2), Some(t3)) = (t0, t1, t2, t3)
        {
            let t4 = Instant::now();
            profile::add(Stage::Stage, elapsed_ns(t1, t0));
            profile::add(Stage::Encode, elapsed_ns(t2, t1));
            profile::add(Stage::Gpu, gpu_ns);
            profile::add(Stage::Read, elapsed_ns(t4, t3));
            if prof_on && t > 1 {
                eprintln!("qwen4 forward(pos={pos0} T={t}) ms: {}", profile::line(1));
                profile::reset();
            } else {
                self.timing_calls += 1;
                if self.timing_calls.is_multiple_of(50) {
                    eprintln!("qwen4 forward(T={t}) avg ms: {}", profile::line(50));
                    profile::reset();
                }
            }
        }

        Ok(())
    }

    /// Speculative `T = 2` verify forward on `[tok0, tok1]`: runs all 40 trunk
    /// layers while capturing row-0's recurrent state directly into the GPU
    /// `snap_*` buffers (`snap_tok = 0`), evaluates the full `N_VOCAB` output
    /// head on both rows into `all_logits`, runs dual-row GPU argmax, and reads
    /// back only the two winning token ids `[target_0, target_1]`.
    ///
    /// On draft rejection, [`Self::swap_restore_snap`] rolls the recurrent
    /// state back to `pos0 + 1` in O(1) without any GPU copy.
    ///
    /// # Errors
    /// If the model has no MTP block, `cap_tokens < 2`, `pos + 2 > ctx_cap`,
    /// a token is outside the vocabulary, or Metal or file-read fails.
    pub fn forward_verify_two(&mut self, toks: [u32; 2]) -> Result<[u32; 2]> {
        if self.snap_ple_hist.is_none() {
            return Err(Error::Unsupported(
                "qwen4 Graph::forward_verify_two: model has no MTP block".into(),
            ));
        }
        let mut targets = [0u32; 2];
        let out = Out::VerifyTwo(&mut targets);
        self.validate_forward(&toks, &out)?;

        let pos0 = self.pos;
        let flush_layer = default_flush_layer(self.w.layers.len(), 2);
        self.stage_inputs_verify_two(toks)?;
        self.snap_pos = pos0 + 1;
        self.snap_mrope_delta = self.mrope_delta;

        let mut batch = self.ctx.batch()?;
        let r_alt = self.encode_trunk(&mut batch, pos0, 2, false, flush_layer, 1)?;
        self.encode_head(&mut batch, 2, r_alt, &out)?;
        batch.finish()?;

        self.read_out(2, out)?;
        self.pos = pos0 + 2;
        self.snap_slots = 2;
        Ok(targets)
    }

    /// Speculative `T = 2` verify forward with fused `kernel_qwen4_topk` on
    /// both rows in the same command buffer, returning both rows' top-`k`
    /// `(token_id, logit)` pairs (where index `0` is the exact argmax).
    ///
    /// # Errors
    /// As [`Self::forward_verify_two`], or if `k` is outside `1..=TOPK_MAX_K`.
    pub fn forward_verify_two_topk(
        &mut self,
        toks: [u32; 2],
        k: usize,
    ) -> Result<[Vec<(u32, f32)>; 2]> {
        if self.snap_ple_hist.is_none() {
            return Err(Error::Unsupported(
                "qwen4 Graph::forward_verify_two_topk: model has no MTP block".into(),
            ));
        }
        let mut pairs: [Vec<(u32, f32)>; 2] = [Vec::new(), Vec::new()];
        let out = Out::VerifyTwoTopK { k, out: &mut pairs };
        self.validate_forward(&toks, &out)?;

        let pos0 = self.pos;
        let flush_layer = default_flush_layer(self.w.layers.len(), 2);
        self.stage_inputs_verify_two(toks)?;
        self.snap_pos = pos0 + 1;
        self.snap_mrope_delta = self.mrope_delta;

        let mut batch = self.ctx.batch()?;
        let r_alt = self.encode_trunk(&mut batch, pos0, 2, false, flush_layer, 1)?;
        self.encode_head(&mut batch, 2, r_alt, &out)?;
        batch.finish()?;

        self.read_out(2, out)?;
        self.pos = pos0 + 2;
        self.snap_slots = 2;
        Ok(pairs)
    }

    /// Speculative `T = 3` (`K = 2`) verify forward on `[tok0, draft0, draft1]`:
    /// captures row-0's recurrent state in `snap_*` (`pos0 + 1`) and row-1's
    /// recurrent state in `snap2_*` (`pos0 + 2`), runs the output head and GPU
    /// argmax on all three rows, and returns `[target_0, target_1, target_2]`.
    ///
    /// # Errors
    /// As [`Self::forward_verify_two`], or if `cap_tokens < 3` / `pos + 3 > ctx_cap`.
    pub fn forward_verify_three(&mut self, toks: [u32; 3]) -> Result<[u32; 3]> {
        if self.snap_ple_hist.is_none() || self.snap2_ple_hist.is_none() {
            return Err(Error::Unsupported(
                "qwen4 Graph::forward_verify_three: model has no MTP block".into(),
            ));
        }
        let mut targets = [0u32; 3];
        let out = Out::VerifyThree(&mut targets);
        self.validate_forward(&toks, &out)?;

        let pos0 = self.pos;
        let flush_layer = default_flush_layer(self.w.layers.len(), 3);
        self.stage_inputs_verify_three(toks)?;
        self.snap_pos = pos0 + 1;
        self.snap2_pos = pos0 + 2;
        self.snap_mrope_delta = self.mrope_delta;

        let mut batch = self.ctx.batch()?;
        let r_alt = self.encode_trunk(&mut batch, pos0, 3, false, flush_layer, 2)?;
        self.encode_head(&mut batch, 3, r_alt, &out)?;
        batch.finish()?;

        self.read_out(3, out)?;
        self.pos = pos0 + 3;
        self.snap_slots = 3;
        Ok(targets)
    }

    /// Speculative `T = 3` (`K = 2`) verify forward with fused GPU top-K on all
    /// three rows in the same command buffer.
    ///
    /// # Errors
    /// As [`Self::forward_verify_three`], or if `k` is outside `1..=TOPK_MAX_K`.
    pub fn forward_verify_three_topk(
        &mut self,
        toks: [u32; 3],
        k: usize,
    ) -> Result<[Vec<(u32, f32)>; 3]> {
        if self.snap_ple_hist.is_none() || self.snap2_ple_hist.is_none() {
            return Err(Error::Unsupported(
                "qwen4 Graph::forward_verify_three_topk: model has no MTP block".into(),
            ));
        }
        let mut pairs: [Vec<(u32, f32)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let out = Out::VerifyThreeTopK { k, out: &mut pairs };
        self.validate_forward(&toks, &out)?;

        let pos0 = self.pos;
        let flush_layer = default_flush_layer(self.w.layers.len(), 3);
        self.stage_inputs_verify_three(toks)?;
        self.snap_pos = pos0 + 1;
        self.snap2_pos = pos0 + 2;
        self.snap_mrope_delta = self.mrope_delta;

        let mut batch = self.ctx.batch()?;
        let r_alt = self.encode_trunk(&mut batch, pos0, 3, false, flush_layer, 2)?;
        self.encode_head(&mut batch, 3, r_alt, &out)?;
        batch.finish()?;

        self.read_out(3, out)?;
        self.pos = pos0 + 3;
        self.snap_slots = 3;
        Ok(pairs)
    }

    /// Zero-copy borrow of the last token's logits (`N_VOCAB` values) in
    /// `self.s.logits` after `Out::LastInPlace` / `Out::Last`.
    #[must_use]
    pub fn logits_slice(&self) -> &[f32] {
        self.s.logits.as_f32_slice(0, N_VOCAB)
    }

    /// Zero-copy borrow of verify row `slot` (`0..snap_slots`) retained in
    /// `all_logits` by the most recent verify forward.
    #[must_use]
    pub fn verify_slot_logits_slice(&self, slot: usize) -> Option<&[f32]> {
        if slot >= self.snap_slots {
            return None;
        }
        let buf = self.all_logits.as_ref()?;
        if buf.len() < self.snap_slots * N_VOCAB * 4 {
            return None;
        }
        Some(buf.as_f32_slice(slot * N_VOCAB, N_VOCAB))
    }

    /// Reads back the `N_VOCAB` logits for verify row `slot` retained in
    /// `all_logits` by the most recent verify forward.
    #[must_use]
    pub fn read_verify_slot_logits(&self, slot: usize) -> Option<Vec<f32>> {
        self.verify_slot_logits_slice(slot).map(<[f32]>::to_vec)
    }

    /// Runs `kernel_qwen4_topk` on verify row `slot` retained in `all_logits`
    /// by the most recent verify forward, reading back only `k` (`1..=64`)
    /// `(token_id, logit)` pairs instead of all 1 MB of vocabulary logits.
    ///
    /// # Errors
    /// When `k` is out of range or the Metal dispatch fails.
    pub fn verify_slot_topk(&self, slot: usize, k: usize) -> Result<Option<Vec<(u32, f32)>>> {
        if slot >= self.snap_slots {
            return Ok(None);
        }
        let Some(buf) = self.all_logits.as_ref() else {
            return Ok(None);
        };
        if buf.len() < self.snap_slots * N_VOCAB * 4 {
            return Ok(None);
        }
        let mut batch = self.ctx.batch()?;
        moe::topk(
            &mut batch,
            &self.s,
            buf.f32s(slot * N_VOCAB, N_VOCAB),
            N_VOCAB,
            k,
        )?;
        batch.finish()?;
        Ok(Some(self.read_topk_pairs(k)))
    }

    fn read_topk_pairs(&self, k: usize) -> Vec<(u32, f32)> {
        self.read_topk_pairs_at(0, k)
    }

    fn read_topk_pairs_at(&self, pair_offset: usize, k: usize) -> Vec<(u32, f32)> {
        let raw = self.s.topk_out.read_i32(pair_offset * 2, k * 2);
        let mut pairs = Vec::with_capacity(k);
        for &[a, b] in raw.as_chunks::<2>().0 {
            let bits = a.cast_unsigned();
            let idx = b.cast_unsigned();
            if (idx as usize) < N_VOCAB {
                pairs.push((idx, f32::from_bits(bits)));
            }
        }
        pairs
    }

    /// O(1) swap-rollback after a rejected speculative draft: swaps the live
    /// GDN states/histories and PLE history with the `snap_*` buffers captured
    /// at `tok == 0` during [`Self::forward_verify_two`], and restores
    /// `ple_prev`, `pos`, and `mrope_delta`. Zero GPU copies.
    ///
    /// # Errors
    /// If no verify snapshot is currently valid.
    pub fn swap_restore_snap(&mut self) -> Result<()> {
        if self.snap_slots < 2 {
            return Err(Error::Format(
                "qwen4 Graph::swap_restore_snap: no valid verify snapshot".into(),
            ));
        }
        for (live, snap) in self.lin_state.iter_mut().zip(&mut self.snap_lin_state) {
            if let (Some(a), Some(b)) = (live, snap) {
                std::mem::swap(a, b);
            }
        }
        for (live, snap) in self.lin_hist.iter_mut().zip(&mut self.snap_lin_hist) {
            if let (Some(a), Some(b)) = (live, snap) {
                std::mem::swap(a, b);
            }
        }
        if let Some(snap_ple) = &mut self.snap_ple_hist {
            std::mem::swap(&mut self.ple_hist, snap_ple);
        }
        self.ple_prev.copy_from_slice(&self.snap_ple_prev);
        self.pos = self.snap_pos;
        self.mrope_delta = self.snap_mrope_delta;
        self.snap_slots = 0;
        Ok(())
    }

    /// O(1) swap-rollback after 1-of-2 draft acceptance in [`Self::forward_verify_three`]:
    /// restores the recurrent state captured after token 1 (`pos0 + 2`).
    ///
    /// # Errors
    /// If no 3-row verify snapshot is currently valid.
    pub fn swap_restore_snap2(&mut self) -> Result<()> {
        if self.snap_slots < 3 {
            return Err(Error::Format(
                "qwen4 Graph::swap_restore_snap2: no valid 3-row verify snapshot".into(),
            ));
        }
        for (live, snap) in self.lin_state.iter_mut().zip(&mut self.snap2_lin_state) {
            if let (Some(a), Some(b)) = (live, snap) {
                std::mem::swap(a, b);
            }
        }
        for (live, snap) in self.lin_hist.iter_mut().zip(&mut self.snap2_lin_hist) {
            if let (Some(a), Some(b)) = (live, snap) {
                std::mem::swap(a, b);
            }
        }
        if let Some(snap_ple) = &mut self.snap2_ple_hist {
            std::mem::swap(&mut self.ple_hist, snap_ple);
        }
        self.ple_prev.copy_from_slice(&self.snap2_ple_prev);
        self.pos = self.snap2_pos;
        self.mrope_delta = self.snap_mrope_delta;
        self.snap_slots = 0;
        Ok(())
    }

    fn stage_inputs_verify_two(&mut self, toks: [u32; 2]) -> Result<()> {
        let cfg = self.m.config();
        let heads = (cfg.ple_ngram - 1) * cfg.ple_heads_per_ngram;
        let mut r_host = vec![0.0f32; 2 * HC_DIM];
        let mut pos3_host = [0i32; 8];
        for (i, &tok) in toks.iter().enumerate() {
            let base = i * HC_DIM;
            self.m.embedding(tok, &mut r_host[base..base + N_EMBD])?;
            for s in 1..cfg.n_hc {
                r_host.copy_within(base..base + N_EMBD, base + s * N_EMBD);
            }
            let row = self.text_pos3_at(self.pos + i)?;
            pos3_host[i * 4..i * 4 + 4].copy_from_slice(&row);
        }
        self.s.r.write_f32(0, &r_host);
        self.pos3.write_i32(self.pos * 4, &pos3_host);

        let mut ids = [0u32; 64];
        debug_assert!(2 * heads <= ids.len());
        cpu_ple::step_rows(
            &self.ple_hash,
            toks[0],
            &mut self.ple_prev,
            &mut ids[..heads],
        );
        self.snap_ple_prev.copy_from_slice(&self.ple_prev);
        cpu_ple::step_rows(
            &self.ple_hash,
            toks[1],
            &mut self.ple_prev,
            &mut ids[heads..2 * heads],
        );
        let mut ple_host = vec![0.0f32; 2 * N_EMBD];
        self.m.ngram_rows(&ids[..2 * heads], &mut ple_host)?;
        self.s.ple_emb.write_f32(0, &ple_host);
        Ok(())
    }

    fn stage_inputs_verify_three(&mut self, toks: [u32; 3]) -> Result<()> {
        let cfg = self.m.config();
        let heads = (cfg.ple_ngram - 1) * cfg.ple_heads_per_ngram;
        let mut r_host = vec![0.0f32; 3 * HC_DIM];
        let mut pos3_host = [0i32; 12];
        for (i, &tok) in toks.iter().enumerate() {
            let base = i * HC_DIM;
            self.m.embedding(tok, &mut r_host[base..base + N_EMBD])?;
            for s in 1..cfg.n_hc {
                r_host.copy_within(base..base + N_EMBD, base + s * N_EMBD);
            }
            let row = self.text_pos3_at(self.pos + i)?;
            pos3_host[i * 4..i * 4 + 4].copy_from_slice(&row);
        }
        self.s.r.write_f32(0, &r_host);
        self.pos3.write_i32(self.pos * 4, &pos3_host);

        let mut ids = [0u32; 96];
        debug_assert!(3 * heads <= ids.len());
        cpu_ple::step_rows(
            &self.ple_hash,
            toks[0],
            &mut self.ple_prev,
            &mut ids[..heads],
        );
        self.snap_ple_prev.copy_from_slice(&self.ple_prev);
        cpu_ple::step_rows(
            &self.ple_hash,
            toks[1],
            &mut self.ple_prev,
            &mut ids[heads..2 * heads],
        );
        self.snap2_ple_prev.copy_from_slice(&self.ple_prev);
        cpu_ple::step_rows(
            &self.ple_hash,
            toks[2],
            &mut self.ple_prev,
            &mut ids[2 * heads..3 * heads],
        );
        let mut ple_host = vec![0.0f32; 3 * N_EMBD];
        self.m.ngram_rows(&ids[..3 * heads], &mut ple_host)?;
        self.s.ple_emb.write_f32(0, &ple_host);
        Ok(())
    }

    /// Runs `real_tokens` through layer 40 from `s.r[row..row + real_tokens.len()]`
    /// to draft `d0`, and when `k >= 2` chains one speculative MTP step from
    /// layer 40's own output stream `ms.r` using `d0` to draft `d1`.
    ///
    /// # Errors
    /// As [`Self::mtp_steps`].
    pub fn mtp_draft_chain(
        &mut self,
        row: usize,
        real_tokens: &[u32],
        idx: usize,
        k: usize,
    ) -> Result<Vec<u32>> {
        let mut d0 = 0u32;
        self.mtp_steps(row, real_tokens, idx, MtpOut::Argmax(&mut d0))?;
        if k < 2 || idx + real_tokens.len() + 1 > self.ctx_cap {
            return Ok(vec![d0]);
        }
        let idx2 = idx + real_tokens.len();
        let src_row = real_tokens.len() - 1;
        let head_rows = self.effective_mtp_draft_rows();
        let Some(mtp_w) = self.w.mtp.as_ref() else {
            return Ok(vec![d0]);
        };
        let Some(ms) = self.mtp_scratch.as_ref() else {
            return Ok(vec![d0]);
        };
        let Some(mtp_cache) = self.mtp_cache.as_ref() else {
            return Ok(vec![d0]);
        };
        if d0 as usize >= N_VOCAB {
            return Err(Error::Format(format!(
                "qwen4 MTP chained draft token {d0} outside vocabulary ({N_VOCAB})"
            )));
        }
        let p =
            text_pos3(u32::try_from(idx2).map_err(|_| Error::Format("mtp idx2 fits u32".into()))?);
        self.pos3.write_i32(
            idx2 * 4,
            &[
                p[0].cast_signed(),
                p[1].cast_signed(),
                p[2].cast_signed(),
                0,
            ],
        );
        let mut emb = vec![0.0f32; N_EMBD];
        self.m.embedding(d0, &mut emb)?;
        ms.e.write_f32(0, &emb);

        let mut batch = self.ctx.batch()?;
        mtp::encode_steps(
            &mut batch,
            &self.s,
            ms,
            mtp_w,
            &self.w.output,
            mtp_cache,
            self.pos3.all(),
            &self.rope,
            &ms.r,
            src_row,
            1,
            idx2,
            head_rows,
            true,
        )?;
        batch.finish()?;

        let raw = self.s.argmax_idx.read_i32(0, 1)[0];
        let d1 = u32::try_from(raw)
            .map_err(|_| Error::Format(format!("qwen4 MTP chained argmax returned {raw}")))?;
        self.mtp_pos = idx2 + 1;
        Ok(vec![d0, d1])
    }

    /// Runs `next_tokens.len()` (`1..=3`) causal MTP predictor steps at `idx`
    /// in a single command buffer (`qwen4_graph_mtp_steps`, `ds4.c` ~60250),
    /// reading consecutive pre-mixer trunk streams from `s.r[row..row + T]`
    /// directly on the GPU.
    ///
    /// # Errors
    /// If the model has no MTP block, `next_tokens` is empty or exceeds 3,
    /// `row + T > cap_tokens`, `idx + T > ctx_cap`, a token is outside the
    /// vocabulary, an output slice is too short, or Metal fails.
    pub fn mtp_steps(
        &mut self,
        row: usize,
        next_tokens: &[u32],
        idx: usize,
        out: MtpOut<'_>,
    ) -> Result<()> {
        let t = next_tokens.len();
        if t == 0 || t > MAX_MTP_TOKENS {
            return Err(Error::Unsupported(format!(
                "qwen4 Graph::mtp_steps requires T in 1..={MAX_MTP_TOKENS} (got {t})"
            )));
        }
        if row + t > self.s.cap_tokens {
            return Err(Error::Format(format!(
                "qwen4 Graph::mtp_steps: row {row} + {t} exceeds cap_tokens {}",
                self.s.cap_tokens
            )));
        }
        if idx + t > self.ctx_cap {
            return Err(Error::Format(format!(
                "qwen4 Graph::mtp_steps: idx {idx} + {t} exceeds ctx_cap {}",
                self.ctx_cap
            )));
        }
        for &tok in next_tokens {
            if tok as usize >= N_VOCAB {
                return Err(Error::Format(format!(
                    "qwen4 MTP token {tok} is outside the vocabulary ({N_VOCAB})"
                )));
            }
        }
        let (head_rows, do_argmax) = match &out {
            MtpOut::None => (0, false),
            MtpOut::Argmax(_) => (self.effective_mtp_draft_rows(), true),
            MtpOut::ArgmaxRows(_, r) => (resolve_draft_rows(*r, N_VOCAB), true),
            MtpOut::Last(dst) => {
                if dst.len() < N_VOCAB {
                    return Err(Error::Format(format!(
                        "qwen4 Graph::mtp_steps: logits slice too short ({} < {N_VOCAB})",
                        dst.len()
                    )));
                }
                (N_VOCAB, false)
            }
        };

        let Some(mtp_w) = self.w.mtp.as_ref() else {
            return Err(Error::Unsupported(
                "qwen4 Graph::mtp_steps: model has no MTP block".into(),
            ));
        };
        let Some(ms) = self.mtp_scratch.as_ref() else {
            return Err(Error::Unsupported(
                "qwen4 Graph::mtp_steps: missing MTP scratch".into(),
            ));
        };
        let Some(mtp_cache) = self.mtp_cache.as_ref() else {
            return Err(Error::Unsupported(
                "qwen4 Graph::mtp_steps: missing MTP cache".into(),
            ));
        };

        let mut emb = vec![0.0f32; t * N_EMBD];
        for (i, &tok) in next_tokens.iter().enumerate() {
            self.m
                .embedding(tok, &mut emb[i * N_EMBD..(i + 1) * N_EMBD])?;
        }
        ms.e.write_f32(0, &emb);

        let mut batch = self.ctx.batch()?;
        mtp::encode_steps(
            &mut batch,
            &self.s,
            ms,
            mtp_w,
            &self.w.output,
            mtp_cache,
            self.pos3.all(),
            &self.rope,
            &self.s.r,
            row,
            t,
            idx,
            head_rows,
            do_argmax,
        )?;
        batch.finish()?;

        match out {
            MtpOut::None => {}
            MtpOut::Argmax(dst) | MtpOut::ArgmaxRows(dst, _) => {
                let raw = self.s.argmax_idx.read_i32(0, 1)[0];
                *dst = u32::try_from(raw)
                    .map_err(|_| Error::Format(format!("qwen4 MTP argmax returned {raw}")))?;
            }
            MtpOut::Last(dst) => {
                let logits = self.s.logits.read_f32(0, N_VOCAB);
                dst[..N_VOCAB].copy_from_slice(&logits);
            }
        }
        self.mtp_pos = idx + t;
        Ok(())
    }

    fn validate_forward(&mut self, toks: &[u32], out: &Out<'_>) -> Result<()> {
        let t = toks.len();
        if t == 0 || t > self.s.cap_tokens {
            return Err(Error::Unsupported(format!(
                "qwen4 Graph::forward requires T in 1..={} (got {t})",
                self.s.cap_tokens
            )));
        }
        if self.pos + t > self.ctx_cap {
            return Err(Error::Format(format!(
                "qwen4 Graph::forward: {} + {t} exceeds ctx_cap {}",
                self.pos, self.ctx_cap
            )));
        }
        for &tok in toks {
            if tok as usize >= N_VOCAB {
                return Err(Error::Format(format!(
                    "qwen4 token {tok} is outside the vocabulary ({N_VOCAB})"
                )));
            }
        }
        match out {
            Out::Last(dst) if dst.len() < N_VOCAB => {
                return Err(Error::Format(format!(
                    "qwen4 Graph::forward: logits slice too short ({} < {N_VOCAB})",
                    dst.len()
                )));
            }
            Out::AllRows(dst) => {
                if t > MAX_ALL_ROWS {
                    return Err(Error::Unsupported(format!(
                        "qwen4 Graph::forward Out::AllRows requires T <= {MAX_ALL_ROWS} (got {t})"
                    )));
                }
                if dst.len() < t * N_VOCAB {
                    return Err(Error::Format(format!(
                        "qwen4 Graph::forward: all-rows logits slice too short ({} < {})",
                        dst.len(),
                        t * N_VOCAB
                    )));
                }
                if t > 1 {
                    let need = t * N_VOCAB * 4;
                    if self.all_logits.as_ref().is_none_or(|b| b.len() < need) {
                        self.all_logits = Some(self.ctx.buffer_lazy(need)?);
                    }
                }
            }
            Out::VerifyTwo(_) | Out::VerifyTwoTopK { .. } => {
                if t != 2 {
                    return Err(Error::Unsupported(format!(
                        "qwen4 Graph::forward Out::VerifyTwo requires T == 2 (got {t})"
                    )));
                }
                let need = 2 * N_VOCAB * 4;
                if self.all_logits.as_ref().is_none_or(|b| b.len() < need) {
                    self.all_logits = Some(self.ctx.buffer_lazy(need)?);
                }
            }
            Out::VerifyThree(_) | Out::VerifyThreeTopK { .. } => {
                if t != 3 {
                    return Err(Error::Unsupported(format!(
                        "qwen4 Graph::forward Out::VerifyThree requires T == 3 (got {t})"
                    )));
                }
                let need = 3 * N_VOCAB * 4;
                if self.all_logits.as_ref().is_none_or(|b| b.len() < need) {
                    self.all_logits = Some(self.ctx.buffer_lazy(need)?);
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn encode_head<'a>(
        &'a self,
        batch: &mut Batch<'a>,
        t: usize,
        r_alt: bool,
        out: &Out<'_>,
    ) -> Result<()> {
        let r_buf = if r_alt { &self.s.hc_u } else { &self.s.r };
        match out {
            Out::None => Ok(()),
            Out::LastInPlace | Out::Last(_) | Out::Argmax(_) | Out::TopK { .. } => {
                let last_r = r_buf.f32s((t - 1) * HC_DIM, HC_DIM);
                hc::mix(batch, &self.s, &self.w.output_hc, last_r, 1)?;
                dense::gemv(
                    batch,
                    self.s.logits.all(),
                    &self.w.output,
                    self.s.mixed.all(),
                    1,
                )?;
                match out {
                    Out::Argmax(_) => moe::argmax(batch, &self.s, self.s.logits.all(), N_VOCAB)?,
                    Out::TopK { k, .. } => {
                        moe::topk(batch, &self.s, self.s.logits.all(), N_VOCAB, *k)?;
                    }
                    _ => {}
                }
                Ok(())
            }
            Out::AllRows(_) => {
                hc::mix(batch, &self.s, &self.w.output_hc, r_buf.all(), t)?;
                let logits_buf = if t > 1 {
                    self.all_logits
                        .as_ref()
                        .ok_or_else(|| Error::Format("missing all_logits buffer".into()))?
                } else {
                    &self.s.logits
                };
                dense::gemv(
                    batch,
                    logits_buf.all(),
                    &self.w.output,
                    self.s.mixed.all(),
                    t,
                )
            }
            Out::VerifyTwo(_) => self.encode_verify_head(batch, r_buf, 2, None),
            Out::VerifyTwoTopK { k, .. } => self.encode_verify_head(batch, r_buf, 2, Some(*k)),
            Out::VerifyThree(_) => self.encode_verify_head(batch, r_buf, 3, None),
            Out::VerifyThreeTopK { k, .. } => self.encode_verify_head(batch, r_buf, 3, Some(*k)),
        }
    }

    fn encode_verify_head<'a>(
        &'a self,
        batch: &mut Batch<'a>,
        r_buf: &'a Buffer,
        n_rows: usize,
        topk_k: Option<usize>,
    ) -> Result<()> {
        hc::mix(batch, &self.s, &self.w.output_hc, r_buf.all(), n_rows)?;
        let logits_buf = self
            .all_logits
            .as_ref()
            .ok_or_else(|| Error::Format("missing all_logits buffer".into()))?;
        dense::gemv(
            batch,
            logits_buf.all(),
            &self.w.output,
            self.s.mixed.all(),
            n_rows,
        )?;
        for slot in 0..n_rows {
            let row_logits = logits_buf.f32s(slot * N_VOCAB, N_VOCAB);
            if let Some(k) = topk_k {
                moe::topk_to(
                    batch,
                    &self.s,
                    row_logits,
                    self.s.topk_out.view(slot * moe::TOPK_MAX_K * 8, k * 8),
                    N_VOCAB,
                    k,
                )?;
            } else {
                moe::argmax_to(
                    batch,
                    &self.s,
                    row_logits,
                    self.s.argmax_idx.view(slot * 4, 4),
                    N_VOCAB,
                )?;
            }
        }
        Ok(())
    }

    fn read_out(&self, t: usize, out: Out<'_>) -> Result<()> {
        match out {
            Out::None | Out::LastInPlace => Ok(()),
            Out::Last(dst) => {
                let row = self.s.logits.read_f32(0, N_VOCAB);
                dst[..N_VOCAB].copy_from_slice(&row);
                Ok(())
            }
            Out::Argmax(dst) => {
                let raw = self.s.argmax_idx.read_i32(0, 1)[0];
                *dst = u32::try_from(raw)
                    .map_err(|_| Error::Format(format!("qwen4 argmax returned {raw}")))?;
                Ok(())
            }
            Out::TopK { k, out } => {
                *out = self.read_topk_pairs(k);
                Ok(())
            }
            Out::AllRows(dst) => {
                let buf = if t > 1 {
                    self.all_logits
                        .as_ref()
                        .ok_or_else(|| Error::Format("missing all_logits buffer".into()))?
                } else {
                    &self.s.logits
                };
                let rows = buf.read_f32(0, t * N_VOCAB);
                dst[..t * N_VOCAB].copy_from_slice(&rows);
                Ok(())
            }
            Out::VerifyTwo(dst) => {
                let raw = self.s.argmax_idx.read_i32(0, 2);
                for (slot, &v) in dst.iter_mut().zip(&raw) {
                    *slot = u32::try_from(v)
                        .map_err(|_| Error::Format(format!("qwen4 verify argmax returned {v}")))?;
                }
                Ok(())
            }
            Out::VerifyTwoTopK { k, out } => {
                out[0] = self.read_topk_pairs_at(0, k);
                out[1] = self.read_topk_pairs_at(moe::TOPK_MAX_K, k);
                Ok(())
            }
            Out::VerifyThree(dst) => {
                let raw = self.s.argmax_idx.read_i32(0, 3);
                for (slot, &v) in dst.iter_mut().zip(&raw) {
                    *slot = u32::try_from(v)
                        .map_err(|_| Error::Format(format!("qwen4 verify argmax returned {v}")))?;
                }
                Ok(())
            }
            Out::VerifyThreeTopK { k, out } => {
                for (slot, dst) in out.iter_mut().enumerate() {
                    *dst = self.read_topk_pairs_at(slot * moe::TOPK_MAX_K, k);
                }
                Ok(())
            }
        }
    }

    fn encode_trunk<'a>(
        &'a self,
        batch: &mut Batch<'a>,
        pos0: usize,
        t: usize,
        prof_on: bool,
        flush_layer: usize,
        capture_snaps: usize,
    ) -> Result<bool> {
        let mut prof_last = prof_on.then(Instant::now);
        // Only ping-pong R into hc_u when the final residual lands back in
        // `self.s.r` (even number of F16-inject layers, or no MTP block).
        let n_fusable = self
            .w
            .layers
            .iter()
            .filter(|l| l.hc_ffn.inject.as_ref().is_some_and(|w| w.ty == WType::F16))
            .count();
        let fuse_decode = t == 1
            && (self.w.mtp.is_none() || n_fusable.is_multiple_of(2))
            && decode_fusions_enabled();
        let mut r_alt = false;
        for (il, layer) in self.w.layers.iter().enumerate() {
            let cur_r = if r_alt { &self.s.hc_u } else { &self.s.r };
            if let Some(ple_w) = &layer.ple {
                let ple_snaps = snap_views(
                    self.snap_ple_hist.as_ref(),
                    self.snap2_ple_hist.as_ref(),
                    capture_snaps,
                );
                ple::apply_r_snap2(
                    batch,
                    &self.s,
                    ple_w,
                    cur_r.all(),
                    self.ple_hist.all(),
                    ple_snaps,
                    t,
                )?;
            }
            if prof_on {
                self.prof_boundary(batch, &mut prof_last, Stage::Ple)?;
            }

            hc::mix(batch, &self.s, &layer.hc_attn, cur_r.all(), t)?;
            // `hc::mix` always writes its inject partials into `self.s.inj`.
            let mut inj_alt = false;
            if prof_on {
                self.prof_boundary(batch, &mut prof_last, Stage::HcAttn)?;
            }

            let mixer_stage = self.encode_mixer(batch, il, &layer.mixer, pos0, t, capture_snaps)?;
            self.encode_steering_if_active(batch, self.s.blk.all(), il, t, self.steer_attn_scale)?;
            if prof_on {
                self.prof_boundary(batch, &mut prof_last, mixer_stage)?;
            }

            self.encode_hc_ffn(
                batch,
                &layer.hc_ffn,
                t,
                fuse_decode,
                &mut r_alt,
                &mut inj_alt,
            )?;
            if prof_on {
                self.prof_boundary(batch, &mut prof_last, Stage::HcFfn)?;
            }

            let cur_r = if r_alt { &self.s.hc_u } else { &self.s.r };
            let cur_inj = if inj_alt {
                &self.s.inj_alt
            } else {
                &self.s.inj
            };
            moe::step_with_r(batch, &self.s, &layer.ffn, cur_r.all(), cur_inj.all(), t)?;
            self.encode_steering_if_active(batch, cur_r.all(), il, t * N_HC, self.steer_ffn_scale)?;
            if prof_on {
                self.prof_boundary(batch, &mut prof_last, Stage::Moe)?;
            }

            if flush_layer > 0 && il + 1 == flush_layer {
                batch.flush()?;
            }
        }
        Ok(r_alt)
    }

    fn encode_mixer<'a>(
        &'a self,
        batch: &mut Batch<'a>,
        il: usize,
        mixer: &'a ResMixer,
        pos0: usize,
        t: usize,
        capture_snaps: usize,
    ) -> Result<Stage> {
        match mixer {
            ResMixer::Gdn(gw) => {
                let st = self.lin_state[il].as_ref().expect("GDN state");
                let hi = self.lin_hist[il].as_ref().expect("GDN hist");
                let state_snaps = snap_views(
                    self.snap_lin_state[il].as_ref(),
                    self.snap2_lin_state[il].as_ref(),
                    capture_snaps,
                );
                let hist_snaps = snap_views(
                    self.snap_lin_hist[il].as_ref(),
                    self.snap2_lin_hist[il].as_ref(),
                    capture_snaps,
                );
                gdn::step_snap2(
                    batch,
                    &self.s,
                    gw,
                    st.all(),
                    hi.all(),
                    state_snaps,
                    hist_snaps,
                    t,
                )?;
                Ok(Stage::Gdn)
            }
            ResMixer::Attn(aw) => {
                let cache = self.caches[il].as_ref().expect("attention cache");
                attn::step(
                    batch,
                    &self.s,
                    aw,
                    cache,
                    self.pos3.all(),
                    &self.rope,
                    pos0,
                    t,
                )?;
                Ok(Stage::Attn)
            }
        }
    }

    fn encode_hc_ffn<'a>(
        &'a self,
        batch: &mut Batch<'a>,
        hc_ffn: &'a super::weights::ResHc,
        t: usize,
        fuse_decode: bool,
        r_alt: &mut bool,
        inj_alt: &mut bool,
    ) -> Result<()> {
        let can_fuse_hc = fuse_decode && hc_ffn.inject.as_ref().is_some_and(|w| w.ty == WType::F16);
        if can_fuse_hc {
            let (next_r, cur_r) = if *r_alt {
                (&self.s.r, &self.s.hc_u)
            } else {
                (&self.s.hc_u, &self.s.r)
            };
            let (new_inj, old_inj) = if *inj_alt {
                (&self.s.inj, &self.s.inj_alt)
            } else {
                (&self.s.inj_alt, &self.s.inj)
            };
            hc::combine_norm_mix(
                batch,
                &self.s,
                hc_ffn,
                next_r.all(),
                cur_r.all(),
                self.s.blk.all(),
                old_inj.all(),
                new_inj.all(),
            )?;
            *r_alt = !*r_alt;
            *inj_alt = !*inj_alt;
        } else {
            let cur_r = if *r_alt { &self.s.hc_u } else { &self.s.r };
            let cur_inj = if *inj_alt {
                &self.s.inj_alt
            } else {
                &self.s.inj
            };
            hc::combine(batch, cur_r.all(), self.s.blk.all(), cur_inj.all(), t)?;
            hc::mix(batch, &self.s, hc_ffn, cur_r.all(), t)?;
            *inj_alt = false;
        }
        Ok(())
    }

    fn encode_steering_if_active<'a>(
        &'a self,
        batch: &mut Batch<'a>,
        x: View<'a>,
        il: usize,
        rows: usize,
        scale: f32,
    ) -> Result<()> {
        if let Some(dirs) = &self.steer_dirs
            && scale != 0.0
        {
            encode_steering_project(batch, x, dirs.all(), il, rows, scale)?;
        }
        Ok(())
    }

    fn prof_boundary<'a>(
        &'a self,
        batch: &mut Batch<'a>,
        last: &mut Option<Instant>,
        stage: Stage,
    ) -> Result<()> {
        let finished = std::mem::replace(batch, self.ctx.batch()?);
        finished.finish()?;
        let now = Instant::now();
        if let Some(prev) = last.replace(now) {
            profile::add(stage, elapsed_ns(now, prev));
        }
        Ok(())
    }

    pub(crate) fn context(&self) -> &Context {
        &self.ctx
    }

    pub(crate) fn model(&self) -> &Model {
        &self.m
    }

    pub(crate) fn lin_states(&self) -> &[Option<Buffer>] {
        &self.lin_state
    }

    pub(crate) fn lin_hists(&self) -> &[Option<Buffer>] {
        &self.lin_hist
    }

    pub(crate) fn caches(&self) -> &[Option<LayerCache>] {
        &self.caches
    }

    pub(crate) fn ple_hist(&self) -> &Buffer {
        &self.ple_hist
    }

    pub(crate) fn ple_prev(&self) -> &[u32] {
        &self.ple_prev
    }

    pub(crate) fn ple_prev_mut(&mut self) -> &mut [u32] {
        &mut self.ple_prev
    }

    pub(crate) fn pos3(&self) -> &Buffer {
        &self.pos3
    }

    pub(crate) const fn mrope_delta(&self) -> i32 {
        self.mrope_delta
    }

    pub(crate) fn set_position(&mut self, pos: usize, mrope_delta: i32) {
        self.pos = pos;
        self.mrope_delta = mrope_delta;
        self.snap_slots = 0;
    }
}

type SnapBuffers = (Vec<Option<Buffer>>, Vec<Option<Buffer>>, Option<Buffer>);

fn alloc_snap_buffers(ctx: &Context, cfg: &crate::qwen4::Config) -> Result<SnapBuffers> {
    let n_trunk = cfg.n_trunk();
    let mut states = Vec::with_capacity(n_trunk);
    let mut hists = Vec::with_capacity(n_trunk);
    for il in 0..n_trunk {
        if cfg.is_linear(il) {
            states.push(Some(
                ctx.buffer_lazy(LIN_V_HEADS * LIN_HEAD_DIM * LIN_HEAD_DIM * 4)?,
            ));
            hists.push(Some(ctx.buffer_lazy((LIN_CONV - 1) * LIN_CONV_DIM * 4)?));
        } else {
            states.push(None);
            hists.push(None);
        }
    }
    let ple = ctx.buffer_lazy((PLE_CONV - 1) * PLE_NGRAM * HC_DIM * 4)?;
    Ok((states, hists, Some(ple)))
}

fn snap_views<'a>(
    first: Option<&'a Buffer>,
    second: Option<&'a Buffer>,
    capture_snaps: usize,
) -> [Option<View<'a>>; 2] {
    [
        (capture_snaps >= 1)
            .then(|| first.map(Buffer::all))
            .flatten(),
        (capture_snaps >= 2)
            .then(|| second.map(Buffer::all))
            .flatten(),
    ]
}

fn elapsed_ns(end: Instant, start: Instant) -> u64 {
    u64::try_from(end.saturating_duration_since(start).as_nanos()).unwrap_or(u64::MAX)
}

/// Vendored Metal directional steering projection kernel
/// (`metal/dsv4_misc.metal` line 406; `ds4_metal.m` ~31324).
const STEER_KERNEL: &str = "kernel_dsv4_directional_steering_project_f32";

/// Dispatches `kernel_dsv4_directional_steering_project_f32` into `batch`,
/// projecting `rows` contiguous `N_EMBD`-wide rows of `x` against layer `il`
/// of `dirs` scaled by `scale`.
///
/// # Errors
/// If `x` or `dirs` is undersized, or if Metal dispatch fails.
pub fn encode_steering_project<'a>(
    batch: &mut Batch<'a>,
    x: View<'a>,
    dirs: View<'a>,
    il: usize,
    rows: usize,
    scale: f32,
) -> Result<()> {
    if scale == 0.0 || rows == 0 {
        return Ok(());
    }
    if !x.holds_f32(rows * N_EMBD) {
        return Err(Error::Format(
            "qwen4 steering project: undersized x view".into(),
        ));
    }
    if !dirs.holds_f32((il + 1) * N_EMBD) {
        return Err(Error::Format(
            "qwen4 steering project: undersized dirs view".into(),
        ));
    }
    let limit = batch
        .context()
        .max_threads(STEER_KERNEL, &[])?
        .min(256)
        .min(N_EMBD);
    let mut nth = 256usize;
    while nth > limit && nth > 1 {
        nth >>= 1;
    }
    let args = DirectionalSteeringProjectArgs {
        width: u32::try_from(N_EMBD).map_err(|_| Error::Format("steering width".into()))?,
        rows: u32::try_from(rows).map_err(|_| Error::Format("steering rows".into()))?,
        layer: u32::try_from(il).map_err(|_| Error::Format("steering layer".into()))?,
        n_threads: u32::try_from(nth).map_err(|_| Error::Format("steering n_threads".into()))?,
        scale,
    };
    batch.dispatch(
        STEER_KERNEL,
        0,
        &Args::new()
            .val(0, &args)
            .buf(1, x)
            .buf(2, dirs)
            .tg_mem(nth * 4),
        Grid::Groups([rows, 1, 1], [nth, 1, 1]),
    )
}
