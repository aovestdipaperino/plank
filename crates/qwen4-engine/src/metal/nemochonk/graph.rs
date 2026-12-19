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

use std::sync::Arc;

use super::attn::{self, Sel};
use super::cache::{AttnCache, KvCache};
use super::gdn::{self, MixW, Proj};
use super::hc::{HcShape, hc_read, hc_write};
use super::indexer;
use super::moe;
use super::norm::{self, Rows};
use super::weights::{self, AttnRes, FfnRes, GdnRes, MixerRes, NemoWeights};
use crate::metal::qwen4::dense::gemv;
use crate::metal::{Args, Batch, Buffer, Context, Grid, View, pod};
use crate::nemochonk::config::{Config, Ffn, Mixer};
use crate::nemochonk::model::Model;
use crate::nemochonk::session::ckpt_bytes;
use crate::qwen4::session::{SessionConfig, argmax};
use crate::{Error, Result};

/// Tokens per forward call unless the caller picks another chunk.
pub const DEFAULT_CHUNK: usize = 64;
/// Most tokens per call: `kernel_qwen4_conv_stream` indexes the qkv rows
/// with a 32-bit `uint` (`t * gdn_channels`), which wraps past about 254K
/// tokens on the shipped file; this keeps a call far below that.
pub const MAX_CHUNK: usize = 4096;
/// Tokens per indexer score tile ([`indexer::Scratch`]).
const IDX_TILE: usize = 8;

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
    packed: Buffer,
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
    attn: attn::Scratch,
    idx: indexer::Scratch,
    moe: moe::Scratch,
}

/// f32 counts of every [`Scratch`] buffer, in declaration order.
fn scratch_floats(c: &Config, chunk: usize) -> [usize; 22] {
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
    fn new(ctx: &Context, c: &Config, cap: usize, chunk: usize) -> Result<Self> {
        let n = scratch_floats(c, chunk);
        let f = |i: usize| ctx.buffer_lazy(n[i].max(4) * 4);
        Ok(Self {
            streams: f(0)?,
            cur: f(1)?,
            routed: f(2)?,
            upd: f(3)?,
            xn: f(4)?,
            qkv: f(5)?,
            packed: f(6)?,
            beta: f(7)?,
            alpha: f(8)?,
            gate: f(9)?,
            mixed: f(10)?,
            aq: f(11)?,
            ak: f(12)?,
            av: f(13)?,
            aik: f(14)?,
            iq: f(15)?,
            iw: f(16)?,
            att: f(17)?,
            sel_tok: f(18)?,
            sel_n: f(19)?,
            head: f(20)?,
            logits: f(21)?,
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
    let k = c.n_expert_used;
    let moe = chunk
        * (c.n_expert + 2 * k + 3 * c.latent + k * widest + k * c.latent + widest + 2 * c.n_embd)
        * 4;
    // Gate plus split partials (at most 64 splits of `head_dim + 2`).
    let attn = chunk * c.n_head * c.head_dim * 4 + chunk * c.n_head * 64 * (c.head_dim + 2) * 4;
    let idx = IDX_TILE * cap * 4;
    (kv + state + own + moe + attn + idx) as u64
}

/// The `NemoChonk` model resident on Metal, with its KV cache, recurrent
/// state and scratch, at a position.
#[derive(Debug)]
pub struct NemoGraph {
    ctx: Arc<Context>,
    cfg: Config,
    w: NemoWeights,
    kv: KvCache,
    /// Per block: the GDN state `[h][dv][dk]` (`None` on attention blocks).
    gdn_s: Vec<Option<Buffer>>,
    /// Per block: the GDN conv history `[conv-1][channels]`.
    gdn_conv: Vec<Option<Buffer>>,
    s: Scratch,
    pos: usize,
    cap: usize,
    chunk: usize,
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
        let extra = extra_bytes_for(&cfg, cap, chunk, checkpoints);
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
        let s = Scratch::new(&ctx, &cfg, cap, chunk)?;
        Ok(Self {
            ctx,
            cfg,
            w,
            kv,
            gdn_s,
            gdn_conv,
            s,
            pos: 0,
            cap,
            chunk,
        })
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
        self.pos = 0;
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

    fn run(&mut self, toks: &[u32], out: Out<'_>, mut sums: Option<&mut [f64]>) -> Result<()> {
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
        if let Out::Last(row) = &out
            && row.len() < self.cfg.n_vocab
        {
            return Err(Error::Format("nemo graph: logits row too short".into()));
        }
        let (e, ns) = (self.cfg.n_embd, self.cfg.n_stream);
        // Embeddings first: a bad token is refused before anything runs.
        let mut x = vec![0f32; e];
        let mut streams = vec![0f32; t * e * ns];
        for (tok, &id) in toks.iter().enumerate() {
            if id as usize >= self.cfg.n_vocab {
                return Err(Error::Format(format!(
                    "nemochonk: token {id} past the {} vocabulary",
                    self.cfg.n_vocab
                )));
            }
            self.w.embd.row(id, &mut x)?;
            let row = &mut streams[tok * e * ns..(tok + 1) * e * ns];
            for (d, &v) in x.iter().enumerate() {
                row[d * ns..(d + 1) * ns].fill(v);
            }
        }
        self.s.streams.write_f32(0, &streams);

        let pos0 = self.pos;
        let ctx = Arc::clone(&self.ctx);
        let mut batch = ctx.batch()?;
        for il in 0..self.cfg.n_layer {
            if let Err(err) = self.encode_block(&mut batch, il, pos0, t) {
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
            }
        }
        let head = !matches!(out, Out::None);
        if head && let Err(err) = self.encode_head(&mut batch, t) {
            batch.finish().ok();
            return Err(err);
        }
        batch.finish()?;
        self.pos += t;
        match out {
            Out::None | Out::LastInPlace => {}
            Out::Last(row) => row[..self.cfg.n_vocab].copy_from_slice(self.logits()),
            Out::Argmax(id) => *id = argmax(self.logits()),
        }
        Ok(())
    }

    fn hc(&self, t: usize) -> HcShape {
        HcShape {
            n_embd: self.cfg.n_embd,
            n_stream: self.cfg.n_stream,
            n_tokens: t,
        }
    }

    fn encode_block(&self, batch: &mut Batch<'_>, il: usize, pos0: usize, t: usize) -> Result<()> {
        let cfg = &self.cfg;
        let n_embd = cfg.n_embd;
        let sh = self.hc(t);
        let streams = self.s.streams.f32s(0, t * n_embd * cfg.n_stream);
        let cur = self.s.cur.f32s(0, t * n_embd);
        let routed = self.s.routed.f32s(0, t * n_embd);
        let upd = self.s.upd.f32s(0, t * n_embd);
        let lw = &self.w.layers[il];
        hc_read(
            batch,
            sh,
            streams,
            lw.attn_read.read.all(),
            lw.attn_read.norm.all(),
            cur,
            cfg.rms_eps,
        )?;
        if let FfnRes::Moe(m) = &lw.ffn {
            hc_read(
                batch,
                sh,
                streams,
                m.read.read.all(),
                m.read.norm.all(),
                routed,
                cfg.rms_eps,
            )?;
        }
        match &lw.mixer {
            MixerRes::Gdn(gw) => self.encode_gdn(batch, il, gw, cur, upd, t)?,
            MixerRes::Attn(aw) => self.encode_attn(batch, il, aw, cur, upd, pos0, t)?,
        }
        hc_write(
            batch,
            sh,
            streams,
            lw.attn_write.mix.all(),
            lw.attn_write.write.all(),
            upd,
        )?;
        if let (Some(rd), Some(wr)) = (&lw.ffn_read, &lw.ffn_write) {
            hc_read(
                batch,
                sh,
                streams,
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
        }
        Ok(())
    }

    fn encode_gdn(
        &self,
        batch: &mut Batch<'_>,
        il: usize,
        gw: &GdnRes,
        cur: View<'_>,
        upd: View<'_>,
        t: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let (heads, dk, dv, steps) = (cfg.gdn_heads, cfg.gdn_dk, cfg.gdn_dv, cfg.householder);
        let ch = cfg.gdn_channels();
        let (nq, nk, nv) = (heads * dk, steps * heads * dk, steps * heads * dv);
        let qkv = self.s.qkv.f32s(0, t * ch);
        if t == 1 {
            gemv(batch, qkv.f32s(0, nq), &gw.wq, cur, 1)?;
            gemv(batch, qkv.f32s(nq, nk), &gw.wk, cur, 1)?;
            gemv(batch, qkv.f32s(nq + nk, nv), &gw.wv, cur, 1)?;
        } else {
            let pq = self.s.packed.f32s(0, t * nq);
            let pk = self.s.packed.f32s(t * nq, t * nk);
            let pv = self.s.packed.f32s(t * (nq + nk), t * nv);
            gemv(batch, pq, &gw.wq, cur, t)?;
            gemv(batch, pk, &gw.wk, cur, t)?;
            gemv(batch, pv, &gw.wv, cur, t)?;
            pack_cols(batch, pq, qkv, t, nq, ch, 0)?;
            pack_cols(batch, pk, qkv, t, nk, ch, nq)?;
            pack_cols(batch, pv, qkv, t, nv, ch, nq + nk)?;
        }
        let beta = self.s.beta.f32s(0, t * steps * heads);
        let alpha = self.s.alpha.f32s(0, t * heads);
        let gate = self.s.gate.f32s(0, t * heads * dv);
        let mixed = self.s.mixed.f32s(0, t * heads * dv);
        gemv(batch, beta, &gw.beta, cur, t)?;
        gemv(batch, alpha, &gw.alpha, cur, t)?;
        gemv(batch, gate, &gw.wg, cur, t)?;
        let (Some(st), Some(conv)) = (&self.gdn_s[il], &self.gdn_conv[il]) else {
            return Err(Error::Format(format!(
                "nemo graph: block {il} has no GDN state"
            )));
        };
        gdn::mix(
            batch,
            cfg,
            &MixW::of(gw),
            &gdn::State {
                s: st.all(),
                conv: conv.all(),
            },
            &Proj {
                qkv,
                beta,
                alpha,
                gate,
            },
            mixed,
            t,
        )?;
        gemv(batch, upd, &gw.wo, mixed, t)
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
        let cfg = &self.cfg;
        let (hd, nh, idim, ih) = (cfg.head_dim, cfg.n_head, cfg.idx_dim, cfg.idx_heads);
        let cache: &AttnCache = self
            .kv
            .layer(il)
            .ok_or_else(|| Error::Format(format!("nemo graph: block {il} has no KV cache")))?;
        let q_rows = self.s.aq.f32s(0, t * nh * hd);
        let k_rows = self.s.ak.f32s(0, t * hd);
        let v_rows = self.s.av.f32s(0, t * hd);
        let ik = self.s.aik.f32s(0, t * idim);
        let att = self.s.att.f32s(0, t * nh * hd);
        gemv(batch, q_rows, &aw.wq, cur, t)?;
        gemv(batch, k_rows, &aw.wk, cur, t)?;
        gemv(batch, v_rows, &aw.wv, cur, t)?;
        gemv(batch, ik, &aw.idx_k, cur, t)?;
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
        gemv(batch, upd, &aw.wo, att, t)
    }

    fn encode_head(&self, batch: &mut Batch<'_>, t: usize) -> Result<()> {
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
        gemv(
            batch,
            self.s.logits.f32s(0, cfg.n_vocab),
            &self.w.output,
            head,
            1,
        )
    }
}
