// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! One V4.1 layer on Metal up to the routed experts: `ds41_graph_before_moe`
//! (ds4.c ~41931-41958) with the attention of `ds41_attention` (~41768),
//! for one token.
//!
//! The graph's buffers ([`Work`]) and its per-session caches ([`Caches`],
//! the GPU side of [`State`]) are allocated once. The only host step is the
//! compressed-row selection on index-source layers: the scores are read back
//! and ranked with the CPU path's top-k (the C ranks on the GPU without a
//! sync), so the selection order is the CPU's by construction.

use super::moe::ExpertCache;
use super::ops::{self, AttnScratch, Routed};
use super::{Batch, Buffer, Context, View};
use crate::engram;
use crate::forward::State;
use crate::model::shape::{
    EXPERT_WEIGHT_SCALE, HC_EPS, HC_MIX, HEAD_DIM, N_EMBD, N_EXPERT, N_EXPERT_USED, N_FF_EXP, N_HC,
    N_HC_SINKHORN_ITER, N_HEAD, N_INDEXER_HEAD, N_INDEXER_HEAD_DIM, N_INDEXER_TOP_K, N_LAYER,
    N_LORA_O, N_LORA_Q, N_OUT_GROUP, N_SWA, RMS_EPS, SWIGLU_CLAMP,
};
use crate::model::{self, Model, Tensor, compress_ratio};
use crate::router::softplus_stable;
use crate::v41::Format;
use crate::{Error, Result};
use std::fs::File;
use std::os::unix::fs::FileExt;

/// A tensor resident in a GPU buffer, with its type and matrix shape.
#[derive(Debug)]
pub struct Dense {
    buf: Buffer,
    ggml_type: u32,
    in_dim: usize,
    out_dim: usize,
}

impl Dense {
    /// Uploads `t`'s bytes.
    ///
    /// # Errors
    /// A failed read or allocation.
    pub fn load(ctx: &Context, m: &Model, t: &Tensor) -> Result<Self> {
        let dim = |i: usize| {
            usize::try_from(t.dims.get(i).copied().unwrap_or(1))
                .map_err(|_| Error::Format(format!("{} dims", t.name)))
        };
        // Straight from the file into the buffer: the model's read cache
        // would hold a second copy of every resident weight.
        let len =
            usize::try_from(t.bytes).map_err(|_| Error::Format(format!("{} size", t.name)))?;
        let mut buf = ctx.buffer_lazy(len)?;
        File::open(m.path())?.read_exact_at(buf.slice_mut(0, len), t.offset)?;
        Ok(Self {
            buf,
            ggml_type: t.ggml_type,
            in_dim: dim(0)?,
            out_dim: dim(1)?,
        })
    }

    /// The whole tensor.
    #[must_use]
    pub fn view(&self) -> View<'_> {
        self.buf.all()
    }

    /// `ds41_matmul`: `out = self . x`, BF16-rounded when `round`.
    ///
    /// # Errors
    /// As [`ops::matmul`].
    pub fn matmul(&self, b: &mut Batch<'_>, out: View<'_>, x: View<'_>, round: bool) -> Result<()> {
        ops::matmul_round(
            b,
            out,
            self.view(),
            self.ggml_type,
            self.in_dim,
            self.out_dim,
            x,
            round,
        )
    }
}

/// The compressor of a KV-source layer.
#[derive(Debug)]
pub struct Compressor {
    kv: Dense,
    norm: Dense,
    gate: Option<Dense>,
    indexer_k: Dense,
    indexer_k_norm: Dense,
}

/// The indexer of an index-source layer.
#[derive(Debug)]
pub struct Indexer {
    q_b: Dense,
    proj: Dense,
}

/// The dense weights of one layer that [`Runner::before_moe`] reads.
#[derive(Debug)]
pub struct AttnLayer {
    il: usize,
    hc_attn_fn: Dense,
    hc_attn_scale: Dense,
    hc_attn_base: Dense,
    attn_norm: Dense,
    q_a: Dense,
    q_a_norm: Dense,
    q_b: Dense,
    kv: Dense,
    kv_a_norm: Dense,
    sinks: Dense,
    out_a: Dense,
    out_b: Dense,
    compressor: Option<Compressor>,
    indexer: Option<Indexer>,
    hc_ffn_fn: Dense,
    hc_ffn_scale: Dense,
    hc_ffn_base: Dense,
    ffn_norm: Dense,
}

impl AttnLayer {
    /// Uploads layer `il`'s attention and FFN-mix weights.
    ///
    /// # Errors
    /// A failed read or allocation, or a layer outside the model.
    pub fn load(ctx: &Context, m: &Model, il: usize) -> Result<Self> {
        let l = m
            .layers
            .get(il)
            .ok_or_else(|| Error::Format(format!("no layer {il}")))?;
        let d = |t: &Tensor| Dense::load(ctx, m, t);
        let compressor = match &l.compressor {
            Some(c) => Some(Compressor {
                kv: d(&c.kv)?,
                norm: d(&c.norm)?,
                gate: c.gate.as_ref().map(d).transpose()?,
                indexer_k: d(&c.indexer_k)?,
                indexer_k_norm: d(&c.indexer_k_norm)?,
            }),
            None => None,
        };
        let indexer = match &l.indexer {
            Some(ix) => Some(Indexer {
                q_b: d(&ix.q_b)?,
                proj: d(&ix.proj)?,
            }),
            None => None,
        };
        Ok(Self {
            il,
            hc_attn_fn: d(&l.hc_attn_fn)?,
            hc_attn_scale: d(&l.hc_attn_scale)?,
            hc_attn_base: d(&l.hc_attn_base)?,
            attn_norm: d(&l.attn_norm)?,
            q_a: d(&l.attn_q_a)?,
            q_a_norm: d(&l.attn_q_a_norm)?,
            q_b: d(&l.attn_q_b)?,
            kv: d(&l.attn_kv)?,
            kv_a_norm: d(&l.attn_kv_a_norm)?,
            sinks: d(&l.attn_sinks)?,
            out_a: d(&l.attn_output_a)?,
            out_b: d(&l.attn_output_b)?,
            compressor,
            indexer,
            hc_ffn_fn: d(&l.hc_ffn_fn)?,
            hc_ffn_scale: d(&l.hc_ffn_scale)?,
            hc_ffn_base: d(&l.hc_ffn_base)?,
            ffn_norm: d(&l.ffn_norm)?,
        })
    }

    /// The layer index.
    #[must_use]
    pub fn index(&self) -> usize {
        self.il
    }
}

/// The dense weights of one layer's experts block (`ds41_moe`): the router
/// and the shared expert. The routed experts come from [`ExpertCache`].
#[derive(Debug)]
pub struct MoeLayer {
    il: usize,
    gate_inp: Dense,
    bias: Vec<f32>,
    gate_shexp: Dense,
    up_shexp: Dense,
    down_shexp: Dense,
}

impl MoeLayer {
    /// Uploads layer `il`'s router and shared expert.
    ///
    /// # Errors
    /// A failed read or allocation, or a layer outside the model.
    pub fn load(ctx: &Context, m: &Model, il: usize) -> Result<Self> {
        let l = m
            .layers
            .get(il)
            .ok_or_else(|| Error::Format(format!("no layer {il}")))?;
        Ok(Self {
            il,
            gate_inp: Dense::load(ctx, m, &l.ffn_gate_inp)?,
            bias: m.f32s(&l.exp_probs_b)?,
            gate_shexp: Dense::load(ctx, m, &l.ffn_gate_shexp)?,
            up_shexp: Dense::load(ctx, m, &l.ffn_up_shexp)?,
            down_shexp: Dense::load(ctx, m, &l.ffn_down_shexp)?,
        })
    }
}

/// The Engram injection weights of layers 1 and 14.
#[derive(Debug)]
pub struct EngramLayer {
    kv: Dense,
    q_norm: Dense,
    k_norm: Dense,
}

impl EngramLayer {
    /// Uploads layer `il`'s Engram weights, `None` on a layer without.
    ///
    /// # Errors
    /// A failed read or allocation, or a layer outside the model.
    pub fn load(ctx: &Context, m: &Model, il: usize) -> Result<Option<Self>> {
        let l = m
            .layers
            .get(il)
            .ok_or_else(|| Error::Format(format!("no layer {il}")))?;
        l.engram
            .as_ref()
            .map(|e| {
                Ok(Self {
                    kv: Dense::load(ctx, m, &e.kv)?,
                    q_norm: Dense::load(ctx, m, &e.q_norm)?,
                    k_norm: Dense::load(ctx, m, &e.k_norm)?,
                })
            })
            .transpose()
    }
}

/// The routed experts a layer ran, in selection order, and their weights.
#[derive(Debug, Clone, PartialEq)]
pub struct Route {
    pub selected: Vec<usize>,
    pub weights: Vec<f32>,
}

/// The graph's per-token buffers (`ds41_gpu_graph`'s activations).
#[derive(Debug)]
pub struct Work {
    /// `g->residual`: the four streams entering the layer.
    pub residual: Buffer,
    /// `g->pre`: the collapse weights of the attention input.
    pub pre: Buffer,
    flat: Buffer,
    mix: Buffer,
    /// `g->attn_split` and `g->ffn_split`.
    pub attn_split: Buffer,
    pub ffn_split: Buffer,
    x: Buffer,
    /// `g->norm` of the attention input.
    pub norm: Buffer,
    /// `g->qr`, `g->q`, `g->kv`.
    pub qr: Buffer,
    q: Buffer,
    pub kv: Buffer,
    pool_kv: Buffer,
    pool_score: Buffer,
    /// `g->latent`: the compressed row a KV-source layer published.
    pub latent: Buffer,
    index_k: Buffer,
    index_q: Buffer,
    index_w: Buffer,
    scores: Buffer,
    selected: Buffer,
    selected_kv: Buffer,
    /// `g->heads` after the inverse `RoPE`, and the grouped low projection.
    pub heads: Buffer,
    pub low: Buffer,
    /// `g->block` of the attention.
    pub block: Buffer,
    /// `g->after_attn`.
    pub after_attn: Buffer,
    ffn_x: Buffer,
    /// The FFN input (`g->norm` before the experts).
    pub ffn_norm: Buffer,
    route_logits: Buffer,
    shared_gate: Buffer,
    shared_up: Buffer,
    shared_mid: Buffer,
    shared: Buffer,
    routed: Buffer,
    moe_gate: Buffer,
    moe_up: Buffer,
    moe_mid: Buffer,
    expert_slots: Buffer,
    expert_weights: Buffer,
    /// `g->block` after the experts.
    pub block_moe: Buffer,
    engram_rows: Buffer,
    engram_kv: Buffer,
}

impl Work {
    /// Buffers for a context of `ctx` tokens.
    ///
    /// # Errors
    /// When Metal cannot allocate them.
    pub fn new(c: &Context, ctx: usize) -> Result<Self> {
        let f = |n: usize| c.buffer(n * 4);
        Ok(Self {
            residual: f(N_HC * N_EMBD)?,
            pre: f(N_HC)?,
            flat: f(N_HC * N_EMBD)?,
            mix: f(HC_MIX)?,
            attn_split: f(HC_MIX)?,
            ffn_split: f(HC_MIX)?,
            x: f(N_EMBD)?,
            norm: f(N_EMBD)?,
            qr: f(N_LORA_Q)?,
            q: f(N_HEAD * HEAD_DIM)?,
            kv: f(HEAD_DIM)?,
            pool_kv: f(HEAD_DIM)?,
            pool_score: f(HEAD_DIM)?,
            latent: f(HEAD_DIM)?,
            index_k: f(N_INDEXER_HEAD_DIM)?,
            index_q: f(N_INDEXER_HEAD * N_INDEXER_HEAD_DIM)?,
            index_w: f(N_INDEXER_HEAD)?,
            scores: f(ctx.max(1))?,
            selected: f(N_INDEXER_TOP_K)?,
            selected_kv: f(N_INDEXER_TOP_K * HEAD_DIM)?,
            heads: f(N_HEAD * HEAD_DIM)?,
            low: f(N_OUT_GROUP * N_LORA_O)?,
            block: f(N_EMBD)?,
            after_attn: f(N_HC * N_EMBD)?,
            ffn_x: f(N_EMBD)?,
            ffn_norm: f(N_EMBD)?,
            route_logits: f(N_EXPERT)?,
            shared_gate: f(N_FF_EXP)?,
            shared_up: f(N_FF_EXP)?,
            shared_mid: f(N_FF_EXP)?,
            shared: f(N_EMBD)?,
            routed: f(N_EMBD)?,
            moe_gate: f(N_EXPERT_USED * N_FF_EXP)?,
            moe_up: f(N_EXPERT_USED * N_FF_EXP)?,
            moe_mid: f(N_EXPERT_USED * N_FF_EXP)?,
            expert_slots: f(N_EXPERT_USED)?,
            expert_weights: f(N_EXPERT_USED)?,
            block_moe: f(N_EMBD)?,
            engram_rows: f(engram::COLS * engram::DIM)?,
            engram_kv: f((N_HC + 1) * N_EMBD)?,
        })
    }
}

/// The compression ratio of owner group `o`'s KV-source layer.
fn owner_ratio(o: usize) -> usize {
    compress_ratio([2, 8, 14, 20][o])
}

/// The GPU side of [`State`]: the raw rings and the compressed caches. The
/// selection and the candidate-block mask stay on the host.
#[derive(Debug)]
pub struct Caches {
    window: Vec<Buffer>,
    compressed: [Buffer; 4],
    index_cache: [Buffer; 4],
    previous_kv: [Buffer; 4],
    previous_score: [Buffer; 4],
    /// `g->selected_comp` as row indices (also uploaded to [`Work`]).
    selected: Vec<usize>,
    block_mask: Vec<f32>,
    ctx: usize,
    /// The position the caches hold a state at, once uploaded.
    synced: Option<u32>,
}

impl Caches {
    /// Empty caches for `ctx` tokens.
    ///
    /// # Errors
    /// When Metal cannot allocate them.
    pub fn new(c: &Context, ctx: usize) -> Result<Self> {
        let rows = |o: usize| ctx / owner_ratio(o) + 1;
        let window = (0..N_LAYER)
            .map(|_| c.buffer(N_SWA * HEAD_DIM * 4))
            .collect::<Result<_>>()?;
        let per = |n: usize| -> Result<[Buffer; 4]> {
            Ok([
                c.buffer(rows(0) * n * 4)?,
                c.buffer(rows(1) * n * 4)?,
                c.buffer(rows(2) * n * 4)?,
                c.buffer(rows(3) * n * 4)?,
            ])
        };
        let row = || -> Result<[Buffer; 4]> {
            Ok([
                c.buffer(HEAD_DIM * 4)?,
                c.buffer(HEAD_DIM * 4)?,
                c.buffer(HEAD_DIM * 4)?,
                c.buffer(HEAD_DIM * 4)?,
            ])
        };
        Ok(Self {
            window,
            compressed: per(HEAD_DIM)?,
            index_cache: per(N_INDEXER_HEAD_DIM)?,
            previous_kv: row()?,
            previous_score: row()?,
            selected: Vec::new(),
            block_mask: Vec::new(),
            ctx,
            synced: None,
        })
    }

    /// Whether the caches hold exactly `st` (bit for bit, compressed rows
    /// up to `st.pos`), so a step can start without an upload.
    #[must_use]
    pub fn holds(&self, st: &State) -> bool {
        if self.synced != Some(st.pos)
            || self.selected != st.selected
            || self.block_mask.len() != st.block_mask.len()
            || self
                .block_mask
                .iter()
                .zip(&st.block_mask)
                .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return false;
        }
        let seen = st.pos as usize;
        self.window
            .iter()
            .zip(&st.window)
            .all(|(b, w)| b.same_f32(0, w))
            && (0..4).all(|o| {
                let n = seen / owner_ratio(o);
                st.compressed[o].len() == n * HEAD_DIM
                    && st.index_cache[o].len() == n * N_INDEXER_HEAD_DIM
                    && self.compressed[o].same_f32(0, &st.compressed[o])
                    && self.index_cache[o].same_f32(0, &st.index_cache[o])
                    && self.previous_kv[o].same_f32(0, &st.previous_kv[o])
                    && self.previous_score[o].same_f32(0, &st.previous_score[o])
            })
    }

    /// Brings `st`, which the caches held at position `pos`, to what one
    /// step at `pos` changed in them: each layer's ring slot, the rows
    /// published at `pos`, the pooling inputs and the selection. Leaves
    /// `st.pos` alone; the caches then count as holding position `pos + 1`.
    pub fn download_step(&mut self, st: &mut State, pos: u32) {
        let p = pos as usize;
        let slot = p % N_SWA;
        for (b, w) in self.window.iter().zip(st.window.iter_mut()) {
            w[slot * HEAD_DIM..(slot + 1) * HEAD_DIM]
                .copy_from_slice(&b.read_f32(slot * HEAD_DIM, HEAD_DIM));
        }
        for o in 0..4 {
            let ratio = owner_ratio(o);
            if (p + 1).is_multiple_of(ratio) {
                let n = (p + 1) / ratio;
                st.compressed[o].truncate((n - 1) * HEAD_DIM);
                st.compressed[o].extend(self.compressed[o].read_f32((n - 1) * HEAD_DIM, HEAD_DIM));
                st.index_cache[o].truncate((n - 1) * N_INDEXER_HEAD_DIM);
                st.index_cache[o].extend(
                    self.index_cache[o].read_f32((n - 1) * N_INDEXER_HEAD_DIM, N_INDEXER_HEAD_DIM),
                );
            }
            st.previous_kv[o] = self.previous_kv[o].read_f32(0, HEAD_DIM);
            st.previous_score[o] = self.previous_score[o].read_f32(0, HEAD_DIM);
        }
        st.selected.clone_from(&self.selected);
        st.block_mask.clone_from(&self.block_mask);
        self.synced = Some(pos + 1);
    }

    /// Copies all of `st` in.
    ///
    /// # Errors
    /// A state whose context exceeds the caches'.
    pub fn upload(&mut self, st: &State) -> Result<()> {
        if st.ctx as usize > self.ctx {
            return Err(Error::Format("state context exceeds the GPU caches".into()));
        }
        for (b, w) in self.window.iter().zip(&st.window) {
            b.write_f32(0, w);
        }
        for o in 0..4 {
            self.compressed[o].write_f32(0, &st.compressed[o]);
            self.index_cache[o].write_f32(0, &st.index_cache[o]);
            self.previous_kv[o].write_f32(0, &st.previous_kv[o]);
            self.previous_score[o].write_f32(0, &st.previous_score[o]);
        }
        self.selected.clone_from(&st.selected);
        self.block_mask.clone_from(&st.block_mask);
        self.synced = Some(st.pos);
        Ok(())
    }

    /// Forgets which state the caches hold (after a failed step).
    pub fn invalidate(&mut self) {
        self.synced = None;
    }

    /// Copies everything back into `st`, whose `pos` says how many
    /// compressed rows exist (`pos` tokens consumed, the current one
    /// included when `with_current`).
    pub fn download(&self, st: &mut State, with_current: bool) {
        let seen = st.pos as usize + usize::from(with_current);
        for (b, w) in self.window.iter().zip(st.window.iter_mut()) {
            *w = b.read_f32(0, N_SWA * HEAD_DIM);
        }
        for o in 0..4 {
            let n = seen / owner_ratio(o);
            st.compressed[o] = self.compressed[o].read_f32(0, n * HEAD_DIM);
            st.index_cache[o] = self.index_cache[o].read_f32(0, n * N_INDEXER_HEAD_DIM);
            st.previous_kv[o] = self.previous_kv[o].read_f32(0, HEAD_DIM);
            st.previous_score[o] = self.previous_score[o].read_f32(0, HEAD_DIM);
        }
        st.selected.clone_from(&self.selected);
        st.block_mask.clone_from(&self.block_mask);
    }
}

/// The best `k` of `scores`, best first, ties to the lower index (the CPU
/// path's ranking).
fn topk(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    idx.truncate(k);
    idx
}

/// Runs layers on one context with one set of buffers.
#[derive(Debug)]
pub struct Runner {
    /// The activations.
    pub work: Work,
    /// The session caches.
    pub caches: Caches,
    /// Keep the cache rows the current position would write (the raw K=V
    /// row, the compressed row and its indexer key) as they are instead of
    /// writing the layer's own: with caches uploaded from another engine
    /// after the same layer, the attention then reads that engine's FP8/FP4
    /// rows, which isolates the continuous math in a parity test (like
    /// `forward::Hooks::kv` and `latent` on the CPU side).
    pub pin_cache_rows: bool,
    scratch: AttnScratch,
}

impl Runner {
    /// Buffers and caches for `ctx` tokens.
    ///
    /// # Errors
    /// When Metal cannot allocate them.
    pub fn new(c: &Context, ctx: usize) -> Result<Self> {
        Ok(Self {
            work: Work::new(c, ctx)?,
            caches: Caches::new(c, ctx)?,
            pin_cache_rows: false,
            scratch: AttnScratch::new(c, N_SWA + N_INDEXER_TOP_K, N_HEAD)?,
        })
    }

    /// `ds41_graph_before_moe` at position `pos`: from [`Work::residual`]
    /// and [`Work::pre`] to [`Work::after_attn`], [`Work::ffn_split`] and
    /// [`Work::ffn_norm`], updating the caches.
    ///
    /// # Errors
    /// A Metal failure or a missing selection.
    pub fn before_moe(&mut self, c: &Context, l: &AttnLayer, pos: u32) -> Result<()> {
        let il = l.il;
        let ratio = compress_ratio(il);
        let n_comp = (pos as usize + 1).checked_div(ratio).unwrap_or(0);
        let select = n_comp > 0 && l.indexer.is_some();
        let mut b = c.batch()?;
        self.project(&mut b, l, pos, n_comp)?;
        if select {
            b.finish()?;
            self.pick(il, pos, n_comp);
            b = c.batch()?;
        }
        self.attend(&mut b, l, pos, n_comp)?;
        b.finish()
    }

    /// Everything up to the indexer scores.
    fn project(&self, b: &mut Batch<'_>, l: &AttnLayer, pos: u32, n_comp: usize) -> Result<()> {
        let w = &self.work;
        let il = l.il;
        let compressed = compress_ratio(il) != 0;
        // ds41_graph_before_attention.
        ops::rms_norm_plain(b, w.flat.all(), w.residual.all(), N_HC * N_EMBD, 1, RMS_EPS)?;
        l.hc_attn_fn.matmul(b, w.mix.all(), w.flat.all(), false)?;
        ops::hc_split_sinkhorn(
            b,
            w.attn_split.all(),
            w.mix.all(),
            l.hc_attn_scale.view(),
            l.hc_attn_base.view(),
            N_HC,
            N_HC_SINKHORN_ITER,
            HC_EPS,
        )?;
        ops::hc_sum(
            b,
            w.x.all(),
            w.residual.all(),
            w.pre.all(),
            N_EMBD,
            N_HC,
            false,
        )?;
        ops::norm_bf16(
            b,
            w.norm.all(),
            w.x.all(),
            l.attn_norm.view(),
            N_EMBD,
            RMS_EPS,
        )?;
        // ds41_attention_project.
        l.q_a.matmul(b, w.qr.all(), w.norm.all(), true)?;
        ops::norm_bf16(
            b,
            w.qr.all(),
            w.qr.all(),
            l.q_a_norm.view(),
            N_LORA_Q,
            RMS_EPS,
        )?;
        l.q_b.matmul(b, w.q.all(), w.qr.all(), true)?;
        l.kv.matmul(b, w.kv.all(), w.norm.all(), true)?;
        ops::norm_bf16(
            b,
            w.kv.all(),
            w.kv.all(),
            l.kv_a_norm.view(),
            HEAD_DIM,
            RMS_EPS,
        )?;
        // ds41_attention.
        ops::rope(b, w.q.all(), HEAD_DIM, N_HEAD, pos, compressed, false)?;
        ops::rope(b, w.kv.all(), HEAD_DIM, 1, pos, compressed, false)?;
        ops::quantize(b, w.kv.all(), HEAD_DIM, 1, Format::Fp8E8m0)?;
        let slot = pos as usize % N_SWA;
        let row = HEAD_DIM * 4;
        if !self.pin_cache_rows {
            b.copy(
                self.caches.window[il].view(slot * row, row),
                w.kv.view(0, row),
            )?;
        }
        if let Some(cw) = &l.compressor {
            self.publish(b, cw, il, pos, n_comp)?;
        }
        if n_comp > 0
            && let Some(ix) = &l.indexer
        {
            // ds41_attention_select_published.
            let owner = model::owner(il);
            ix.q_b.matmul(b, w.index_q.all(), w.qr.all(), true)?;
            ops::rope(
                b,
                w.index_q.all(),
                N_INDEXER_HEAD_DIM,
                N_INDEXER_HEAD,
                pos,
                true,
                false,
            )?;
            ops::quantize(
                b,
                w.index_q.all(),
                N_INDEXER_HEAD_DIM,
                N_INDEXER_HEAD,
                Format::Fp4E8m0,
            )?;
            ix.proj.matmul(b, w.index_w.all(), w.norm.all(), true)?;
            ops::indexer_scores(
                b,
                w.scores.f32s(0, n_comp),
                w.index_q.all(),
                w.index_w.all(),
                self.caches.index_cache[owner].f32s(0, n_comp * N_INDEXER_HEAD_DIM),
                n_comp,
                1.0 / 64.0,
            )?;
        }
        Ok(())
    }

    /// `ds41_attention_publish` on a KV-source layer.
    fn publish(
        &self,
        b: &mut Batch<'_>,
        cw: &Compressor,
        il: usize,
        pos: u32,
        n_comp: usize,
    ) -> Result<()> {
        let w = &self.work;
        let ratio = compress_ratio(il);
        let owner = model::owner(il);
        cw.kv.matmul(b, w.pool_kv.all(), w.norm.all(), ratio == 1)?;
        if ratio == 2 {
            let gate = cw
                .gate
                .as_ref()
                .ok_or_else(|| Error::Format(format!("layer {il} has no compressor gate")))?;
            gate.matmul(b, w.pool_score.all(), w.norm.all(), false)?;
            ops::pool2(
                b,
                w.latent.all(),
                w.pool_kv.all(),
                w.pool_score.all(),
                self.caches.previous_kv[owner].all(),
                self.caches.previous_score[owner].all(),
                HEAD_DIM,
                pos,
            )?;
        } else {
            b.copy(w.latent.all(), w.pool_kv.all())?;
        }
        if (pos as usize + 1).is_multiple_of(ratio) {
            let rope_pos = pos + 1 - u32::try_from(ratio).expect("small");
            let latent = w.latent.all();
            ops::norm_bf16(b, latent, latent, cw.norm.view(), HEAD_DIM, RMS_EPS)?;
            cw.indexer_k.matmul(b, w.index_k.all(), latent, true)?;
            let ik = w.index_k.all();
            ops::norm_bf16(
                b,
                ik,
                ik,
                cw.indexer_k_norm.view(),
                N_INDEXER_HEAD_DIM,
                RMS_EPS,
            )?;
            ops::rope(b, ik, N_INDEXER_HEAD_DIM, 1, rope_pos, true, false)?;
            ops::quantize(b, ik, N_INDEXER_HEAD_DIM, 1, Format::Fp4E8m0)?;
            if !self.pin_cache_rows {
                b.copy(
                    self.caches.index_cache[owner]
                        .f32s((n_comp - 1) * N_INDEXER_HEAD_DIM, N_INDEXER_HEAD_DIM),
                    ik,
                )?;
            }
            ops::rope(b, latent, HEAD_DIM, 1, rope_pos, true, false)?;
            ops::quantize(b, latent, HEAD_DIM, 1, Format::Fp4E4m3)?;
            if !self.pin_cache_rows {
                b.copy(
                    self.caches.compressed[owner].f32s((n_comp - 1) * HEAD_DIM, HEAD_DIM),
                    latent,
                )?;
            }
        }
        Ok(())
    }

    /// `ds41_attention_pick` on the host: the candidate-block mask of layer
    /// 20 and later, then the top rows.
    fn pick(&mut self, il: usize, _pos: u32, n_comp: usize) {
        let mut scores = self.work.scores.read_f32(0, n_comp);
        if il == 20 {
            // Below the 2048-block cap every block survives (the CPU path
            // refuses longer contexts the same way).
            self.caches.block_mask = vec![0.0; n_comp.div_ceil(8)];
        } else if il > 20 {
            for (x, sc) in scores.iter_mut().enumerate() {
                if self.caches.block_mask.get(x / 8).is_none_or(|&m| m != 0.0) {
                    *sc = f32::NEG_INFINITY;
                }
            }
        }
        self.caches.selected = topk(&scores, n_comp.min(N_INDEXER_TOP_K));
    }

    /// From the selection to the FFN input.
    fn attend(&self, b: &mut Batch<'_>, l: &AttnLayer, pos: u32, n_comp: usize) -> Result<()> {
        let w = &self.work;
        let il = l.il;
        let owner = model::owner(il);
        let compressed = compress_ratio(il) != 0;
        let attended = n_comp.min(N_INDEXER_TOP_K);
        if attended > 0 {
            let sel = &self.caches.selected;
            if sel.len() < attended {
                return Err(Error::Format(format!(
                    "layer {il} has no compressed-row selection"
                )));
            }
            let ids: Vec<i32> = sel[..attended]
                .iter()
                .map(|&r| i32::try_from(r).expect("row fits i32"))
                .collect();
            w.selected.write_i32(0, &ids);
            ops::gather_rows(
                b,
                w.selected_kv.all(),
                self.caches.compressed[owner].f32s(0, n_comp * HEAD_DIM),
                w.selected.all(),
                n_comp,
                attended,
            )?;
        }
        let n_raw = (pos as usize + 1).min(N_SWA);
        let raw_start = (pos as usize + 1 - n_raw) % N_SWA;
        ops::attention_heads(
            b,
            &self.scratch,
            w.heads.all(),
            l.sinks.view(),
            w.q.all(),
            self.caches.window[il].all(),
            n_raw,
            N_SWA,
            raw_start,
            (attended > 0).then(|| (w.selected_kv.all(), attended)),
            N_HEAD,
        )?;
        ops::bf16(b, w.heads.all(), N_HEAD * HEAD_DIM)?;
        ops::rope(b, w.heads.all(), HEAD_DIM, N_HEAD, pos, compressed, true)?;
        // ds41_attention_output.
        ops::attention_output_low(
            b,
            w.low.all(),
            l.out_a.view(),
            w.heads.all(),
            HEAD_DIM * (N_HEAD / N_OUT_GROUP),
            N_LORA_O,
            N_OUT_GROUP,
        )?;
        ops::bf16(b, w.low.all(), N_OUT_GROUP * N_LORA_O)?;
        l.out_b.matmul(b, w.block.all(), w.low.all(), false)?;
        ops::bf16(b, w.block.all(), N_EMBD)?;
        // ds41_graph_after_attention.
        ops::hc_expand_bf16(
            b,
            w.after_attn.all(),
            w.block.all(),
            w.residual.all(),
            w.attn_split.all(),
            N_EMBD,
            N_HC,
        )?;
        ops::rms_norm_plain(
            b,
            w.flat.all(),
            w.after_attn.all(),
            N_HC * N_EMBD,
            1,
            RMS_EPS,
        )?;
        l.hc_ffn_fn.matmul(b, w.mix.all(), w.flat.all(), false)?;
        ops::hc_split_sinkhorn(
            b,
            w.ffn_split.all(),
            w.mix.all(),
            l.hc_ffn_scale.view(),
            l.hc_ffn_base.view(),
            N_HC,
            N_HC_SINKHORN_ITER,
            HC_EPS,
        )?;
        ops::hc_sum(
            b,
            w.ffn_x.all(),
            w.after_attn.all(),
            w.attn_split.all(),
            N_EMBD,
            N_HC,
            true,
        )?;
        ops::norm_bf16(
            b,
            w.ffn_norm.all(),
            w.ffn_x.all(),
            l.ffn_norm.view(),
            N_EMBD,
            RMS_EPS,
        )
    }
}

/// The output head (`ds41_graph_logits`): final norm and vocabulary matrix.
#[derive(Debug)]
pub struct Head {
    norm: Dense,
    output: Dense,
    logits: Buffer,
}

impl Head {
    /// Uploads the output norm and matrix.
    ///
    /// # Errors
    /// A failed read or allocation.
    pub fn load(ctx: &Context, m: &Model) -> Result<Self> {
        let output = Dense::load(ctx, m, &m.output)?;
        let logits = ctx.buffer(output.out_dim * 4)?;
        Ok(Self {
            norm: Dense::load(ctx, m, &m.output_norm)?,
            output,
            logits,
        })
    }
}

impl Runner {
    /// The next-token logits from [`Work::residual`] collapsed with
    /// [`Work::pre`] (`ds41_graph_logits`).
    ///
    /// # Errors
    /// A Metal failure.
    pub fn logits(&self, c: &Context, h: &Head) -> Result<Vec<f32>> {
        let w = &self.work;
        let mut b = c.batch()?;
        ops::hc_sum(
            &mut b,
            w.x.all(),
            w.residual.all(),
            w.pre.all(),
            N_EMBD,
            N_HC,
            false,
        )?;
        ops::norm_bf16(
            &mut b,
            w.norm.all(),
            w.x.all(),
            h.norm.view(),
            N_EMBD,
            RMS_EPS,
        )?;
        h.output
            .matmul(&mut b, h.logits.all(), w.norm.all(), false)?;
        b.finish()?;
        Ok(h.logits.read_f32(0, h.output.out_dim))
    }

    /// The Engram injection before layers 1 and 14
    /// (`ds41_graph_before_attention`): `rows` are the token's table rows
    /// (`engram::read_token_rows`), added into [`Work::residual`].
    ///
    /// # Errors
    /// Bad sizes, or a Metal failure.
    pub fn engram(&self, c: &Context, e: &EngramLayer, rows: &[f32]) -> Result<()> {
        let w = &self.work;
        if rows.len() != engram::COLS * engram::DIM {
            return Err(Error::Format("Engram rows".into()));
        }
        w.engram_rows.write_f32(0, rows);
        let mut b = c.batch()?;
        e.kv.matmul(&mut b, w.engram_kv.all(), w.engram_rows.all(), true)?;
        ops::engram_add(
            &mut b,
            w.residual.all(),
            w.engram_kv.all(),
            e.q_norm.view(),
            e.k_norm.view(),
            N_EMBD,
            RMS_EPS,
        )?;
        b.finish()
    }

    /// `ds41_moe` and `ds41_graph_after_moe` after [`Runner::before_moe`]:
    /// the router and the shared expert, then (after one sync to pick the
    /// experts on the host and load the missing ones) the routed experts,
    /// the block, the expansion back into [`Work::residual`] and the next
    /// collapse weights into [`Work::pre`]. `pin` replaces the router's
    /// choice (weights still come from this pass's probabilities), like
    /// `forward::Hooks::experts`.
    ///
    /// # Errors
    /// A Metal failure, a bad selection, or a failed expert read.
    ///
    /// # Panics
    /// Never: slot indices fit `i32` (a slot is ~10 MB).
    pub fn moe(
        &self,
        ctx: &Context,
        m: &Model,
        layer: &MoeLayer,
        cache: &mut ExpertCache,
        pin: Option<&[usize]>,
    ) -> Result<Route> {
        let w = &self.work;
        let mut b = ctx.batch()?;
        layer
            .gate_inp
            .matmul(&mut b, w.route_logits.all(), w.ffn_norm.all(), false)?;
        layer
            .gate_shexp
            .matmul(&mut b, w.shared_gate.all(), w.ffn_norm.all(), true)?;
        layer
            .up_shexp
            .matmul(&mut b, w.shared_up.all(), w.ffn_norm.all(), true)?;
        ops::swiglu(
            &mut b,
            w.shared_mid.all(),
            w.shared_gate.all(),
            w.shared_up.all(),
            N_FF_EXP,
            SWIGLU_CLAMP,
            1.0,
        )?;
        ops::bf16(&mut b, w.shared_mid.all(), N_FF_EXP)?;
        layer
            .down_shexp
            .matmul(&mut b, w.shared.all(), w.shared_mid.all(), true)?;
        b.finish()?;

        // ds4_gpu_router_select_tensor's generic branch (V4.1 has 384
        // experts, outside the C's fused 256-expert router), on the host.
        let logits = w.route_logits.read_f32(0, N_EXPERT);
        let probs: Vec<f32> = logits.iter().map(|&x| softplus_stable(x).sqrt()).collect();
        let biased: Vec<f32> = probs
            .iter()
            .zip(&layer.bias)
            .map(|(&p, &b)| p + b)
            .collect();
        let selected = pin.map_or_else(|| topk(&biased, N_EXPERT_USED), <[usize]>::to_vec);
        if selected.len() != N_EXPERT_USED || selected.iter().any(|&e| e >= N_EXPERT) {
            return Err(Error::Format(format!(
                "layer {}: bad expert selection {selected:?}",
                layer.il
            )));
        }
        let sum = selected
            .iter()
            .map(|&e| probs[e])
            .sum::<f32>()
            .max(6.103_515_6e-5);
        let weights: Vec<f32> = selected
            .iter()
            .map(|&e| probs[e] / sum * EXPERT_WEIGHT_SCALE)
            .collect();
        let slots = cache.ensure(m, layer.il, &selected)?;
        let ids: Vec<i32> = slots
            .iter()
            .map(|&s| i32::try_from(s).expect("slot fits i32"))
            .collect();
        w.expert_slots.write_i32(0, &ids);
        w.expert_weights.write_f32(0, &weights);

        let mut b = ctx.batch()?;
        let (gate, up, down) = cache.views();
        ops::routed_experts(
            &mut b,
            Routed {
                n_embd: N_EMBD,
                n_ff: N_FF_EXP,
                n_used: N_EXPERT_USED,
                slots: cache.slots(),
                slot_bytes: cache.slot_bytes(),
            },
            w.routed.all(),
            w.moe_gate.all(),
            w.moe_up.all(),
            w.moe_mid.all(),
            gate,
            up,
            down,
            w.ffn_norm.all(),
            w.expert_slots.all(),
            w.expert_weights.all(),
            SWIGLU_CLAMP,
        )?;
        ops::add(
            &mut b,
            w.block_moe.all(),
            w.routed.all(),
            w.shared.all(),
            N_EMBD,
        )?;
        ops::bf16(&mut b, w.block_moe.all(), N_EMBD)?;
        ops::hc_expand_bf16(
            &mut b,
            w.residual.all(),
            w.block_moe.all(),
            w.after_attn.all(),
            w.ffn_split.all(),
            N_EMBD,
            N_HC,
        )?;
        b.copy(w.pre.all(), w.ffn_split.f32s(0, N_HC))?;
        b.finish()?;
        Ok(Route { selected, weights })
    }
}
