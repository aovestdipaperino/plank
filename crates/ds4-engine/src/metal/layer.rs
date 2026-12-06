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
    /// The two Engram tables' rows of the token, back to back.
    engram_rows: Buffer,
    engram_kv: Buffer,
}

/// Floats of one token's Engram rows (one table).
const ENGRAM_ROWS: usize = engram::COLS * engram::DIM;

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
            engram_rows: f(2 * ENGRAM_ROWS)?,
            engram_kv: f((N_HC + 1) * N_EMBD)?,
        })
    }

    /// The single token's views (decode).
    #[must_use]
    pub fn tok(&self) -> Tok<'_> {
        Tok {
            residual: self.residual.all(),
            pre: self.pre.all(),
            q: self.q.all(),
            attn_split: self.attn_split.all(),
            after_attn: self.after_attn.all(),
            ffn_split: self.ffn_split.all(),
            ffn_norm: self.ffn_norm.all(),
            route_logits: self.route_logits.all(),
            shared: self.shared.all(),
            slots: self.expert_slots.all(),
            weights: self.expert_weights.all(),
            scores: self.scores.all(),
            selected: self.selected.all(),
            pool_kv: self.pool_kv.all(),
            pool_score: self.pool_score.all(),
            engram: [
                self.engram_rows.f32s(0, ENGRAM_ROWS),
                self.engram_rows.f32s(ENGRAM_ROWS, ENGRAM_ROWS),
            ],
        }
    }
}

/// The buffers one token reads and writes across the layers: in a decode
/// step [`Work`]'s own, in a batched prefill one row of [`Rows`] per token.
/// Everything else in [`Work`] is scratch the tokens share in turn.
#[derive(Debug, Clone, Copy)]
pub struct Tok<'a> {
    residual: View<'a>,
    pre: View<'a>,
    q: View<'a>,
    attn_split: View<'a>,
    after_attn: View<'a>,
    ffn_split: View<'a>,
    ffn_norm: View<'a>,
    route_logits: View<'a>,
    shared: View<'a>,
    slots: View<'a>,
    weights: View<'a>,
    scores: View<'a>,
    selected: View<'a>,
    /// The compressor's pool input of the layer's owner group (kept per
    /// token so a batched prefill can journal the pending pool input).
    pool_kv: View<'a>,
    pool_score: View<'a>,
    engram: [View<'a>; 2],
}

/// Per-token rows of a batched prefill chunk of up to `n` tokens, and the
/// chronological staging of the raw K=V rows a chunk attends to.
#[derive(Debug)]
pub struct Rows {
    n: usize,
    score_cap: usize,
    residual: Buffer,
    pre: Buffer,
    q: Buffer,
    attn_split: Buffer,
    after_attn: Buffer,
    ffn_split: Buffer,
    ffn_norm: Buffer,
    route_logits: Buffer,
    shared: Buffer,
    slots: Buffer,
    weights: Buffer,
    scores: Buffer,
    selected: Buffer,
    engram: Buffer,
    pool_kv: [Buffer; 4],
    pool_score: [Buffer; 4],
    /// `g->raw_prefill`: up to `N_SWA - 1` rows before the chunk, then the
    /// chunk's own, oldest first.
    raw: Buffer,
}

impl Rows {
    /// Rows for chunks of up to `n` tokens (at most [`N_SWA`]) in a context
    /// of `ctx` tokens.
    ///
    /// # Errors
    /// When Metal cannot allocate them.
    pub fn new(c: &Context, n: usize, ctx: usize) -> Result<Self> {
        let f = |w: usize| c.buffer(n * w * 4);
        let pool = || -> Result<[Buffer; 4]> {
            Ok([f(HEAD_DIM)?, f(HEAD_DIM)?, f(HEAD_DIM)?, f(HEAD_DIM)?])
        };
        let score_cap = ctx.max(1);
        Ok(Self {
            n,
            score_cap,
            residual: f(N_HC * N_EMBD)?,
            pre: f(N_HC)?,
            q: f(N_HEAD * HEAD_DIM)?,
            attn_split: f(HC_MIX)?,
            after_attn: f(N_HC * N_EMBD)?,
            ffn_split: f(HC_MIX)?,
            ffn_norm: f(N_EMBD)?,
            route_logits: f(N_EXPERT)?,
            shared: f(N_EMBD)?,
            slots: f(N_EXPERT_USED)?,
            weights: f(N_EXPERT_USED)?,
            scores: f(score_cap)?,
            selected: f(N_INDEXER_TOP_K)?,
            engram: f(2 * ENGRAM_ROWS)?,
            pool_kv: pool()?,
            pool_score: pool()?,
            raw: c.buffer((N_SWA - 1 + n) * HEAD_DIM * 4)?,
        })
    }

    /// Token `i`'s views, with owner group `owner`'s pool rows.
    fn tok(&self, i: usize, owner: usize) -> Tok<'_> {
        fn row(b: &Buffer, i: usize, w: usize) -> View<'_> {
            b.f32s(i * w, w)
        }
        let row = |b, w| row(b, i, w);
        Tok {
            residual: row(&self.residual, N_HC * N_EMBD),
            pre: row(&self.pre, N_HC),
            q: row(&self.q, N_HEAD * HEAD_DIM),
            attn_split: row(&self.attn_split, HC_MIX),
            after_attn: row(&self.after_attn, N_HC * N_EMBD),
            ffn_split: row(&self.ffn_split, HC_MIX),
            ffn_norm: row(&self.ffn_norm, N_EMBD),
            route_logits: row(&self.route_logits, N_EXPERT),
            shared: row(&self.shared, N_EMBD),
            slots: row(&self.slots, N_EXPERT_USED),
            weights: row(&self.weights, N_EXPERT_USED),
            scores: row(&self.scores, self.score_cap),
            selected: row(&self.selected, N_INDEXER_TOP_K),
            pool_kv: row(&self.pool_kv[owner], HEAD_DIM),
            pool_score: row(&self.pool_score[owner], HEAD_DIM),
            engram: [
                self.engram.f32s(i * 2 * ENGRAM_ROWS, ENGRAM_ROWS),
                self.engram
                    .f32s(i * 2 * ENGRAM_ROWS + ENGRAM_ROWS, ENGRAM_ROWS),
            ],
        }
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

    /// Brings `st`, which the caches held at `pos0`, to what a chunk of `n`
    /// tokens from `pos0` changed ([`Runner::prefill`]): the ring slots it
    /// wrote, the rows it published, the pooling inputs and the selection.
    /// Leaves `st.pos` alone; the caches then count as holding `pos0 + n`.
    ///
    /// # Panics
    /// Never: positions fit `u32` (the context does).
    pub fn download_chunk(&mut self, st: &mut State, pos0: u32, n: usize) {
        let (p0, end) = (pos0 as usize, pos0 as usize + n);
        for p in end - n.min(N_SWA)..end {
            let slot = p % N_SWA;
            for (b, w) in self.window.iter().zip(st.window.iter_mut()) {
                w[slot * HEAD_DIM..(slot + 1) * HEAD_DIM]
                    .copy_from_slice(&b.read_f32(slot * HEAD_DIM, HEAD_DIM));
            }
        }
        for o in 0..4 {
            let ratio = owner_ratio(o);
            let (old, new) = (p0 / ratio, end / ratio);
            st.compressed[o].truncate(old * HEAD_DIM);
            st.compressed[o]
                .extend(self.compressed[o].read_f32(old * HEAD_DIM, (new - old) * HEAD_DIM));
            st.index_cache[o].truncate(old * N_INDEXER_HEAD_DIM);
            st.index_cache[o].extend(
                self.index_cache[o]
                    .read_f32(old * N_INDEXER_HEAD_DIM, (new - old) * N_INDEXER_HEAD_DIM),
            );
            st.previous_kv[o] = self.previous_kv[o].read_f32(0, HEAD_DIM);
            st.previous_score[o] = self.previous_score[o].read_f32(0, HEAD_DIM);
        }
        st.selected.clone_from(&self.selected);
        st.block_mask.clone_from(&self.block_mask);
        self.synced = Some(u32::try_from(end).expect("position fits u32"));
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

/// `ds41_attention_pick` on the host: the candidate-block mask of layer
/// 20 and later (`block_mask`, carried from layer 20 to the later ones of
/// the same token), then the top rows of the `n_comp` `scores`.
fn pick(mut scores: Vec<f32>, il: usize, n_comp: usize, block_mask: &mut Vec<f32>) -> Vec<usize> {
    let t = super::profile::start();
    if il == 20 {
        // Below the 2048-block cap every block survives (the CPU path
        // refuses longer contexts the same way).
        *block_mask = vec![0.0; n_comp.div_ceil(8)];
    } else if il > 20 {
        for (x, sc) in scores.iter_mut().enumerate() {
            if block_mask.get(x / 8).is_none_or(|&m| m != 0.0) {
                *sc = f32::NEG_INFINITY;
            }
        }
    }
    let out = topk(&scores, n_comp.min(N_INDEXER_TOP_K));
    super::profile::end(super::profile::Phase::Pick, t);
    out
}

/// `ds4_gpu_router_select_tensor`'s generic branch (V4.1 has 384 experts,
/// outside the C's fused 256-expert router), on the host: softplus-sqrt,
/// bias, top-6 (or `pin`), weights normalised and scaled.
fn route(layer: &MoeLayer, logits: &[f32], pin: Option<&[usize]>) -> Result<Route> {
    let t = super::profile::start();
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
    super::profile::end(super::profile::Phase::Route, t);
    Ok(Route { selected, weights })
}

/// Slot indices as the routed kernels' `i32` ids.
fn slot_ids(slots: &[usize]) -> Result<Vec<i32>> {
    slots
        .iter()
        .map(|&s| i32::try_from(s).map_err(|_| Error::Format("slot index".into())))
        .collect()
}

/// Row indices as `i32` ids.
fn row_ids(rows: &[usize]) -> Result<Vec<i32>> {
    rows.iter()
        .map(|&r| i32::try_from(r).map_err(|_| Error::Format("row index".into())))
        .collect()
}

/// The raw K=V rows a token attends to: `n` rows of `ring` (`cap` rows,
/// oldest at `start`, wrapping).
#[derive(Debug, Clone, Copy)]
struct Raw<'a> {
    ring: View<'a>,
    n: usize,
    cap: usize,
    start: usize,
}

/// Encodes the graph's operations against shared scratch, the caches and a
/// token's own buffers ([`Tok`]).
#[derive(Debug, Clone, Copy)]
struct Enc<'a> {
    w: &'a Work,
    c: &'a Caches,
    s: &'a AttnScratch,
    pin: bool,
}

impl Enc<'_> {
    /// The Engram injection before layers 1 and 14 from `table`'s rows.
    fn engram(&self, b: &mut Batch<'_>, e: &EngramLayer, t: &Tok<'_>, table: usize) -> Result<()> {
        let w = self.w;
        e.kv.matmul(b, w.engram_kv.all(), t.engram[table], true)?;
        ops::engram_add(
            b,
            t.residual,
            w.engram_kv.all(),
            e.q_norm.view(),
            e.k_norm.view(),
            N_EMBD,
            RMS_EPS,
        )
    }

    /// Everything up to the indexer scores; the K=V row goes to `raw_row`
    /// (nowhere when `None`).
    fn project(
        &self,
        b: &mut Batch<'_>,
        l: &AttnLayer,
        t: &Tok<'_>,
        pos: u32,
        n_comp: usize,
        raw_row: Option<View<'_>>,
    ) -> Result<()> {
        let w = self.w;
        let il = l.il;
        let compressed = compress_ratio(il) != 0;
        // ds41_graph_before_attention.
        ops::rms_norm_plain(b, w.flat.all(), t.residual, N_HC * N_EMBD, 1, RMS_EPS)?;
        l.hc_attn_fn.matmul(b, w.mix.all(), w.flat.all(), false)?;
        ops::hc_split_sinkhorn(
            b,
            t.attn_split,
            w.mix.all(),
            l.hc_attn_scale.view(),
            l.hc_attn_base.view(),
            N_HC,
            N_HC_SINKHORN_ITER,
            HC_EPS,
        )?;
        ops::hc_sum(b, w.x.all(), t.residual, t.pre, N_EMBD, N_HC, false)?;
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
        l.q_b.matmul(b, t.q, w.qr.all(), true)?;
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
        ops::rope(b, t.q, HEAD_DIM, N_HEAD, pos, compressed, false)?;
        ops::rope(b, w.kv.all(), HEAD_DIM, 1, pos, compressed, false)?;
        ops::quantize(b, w.kv.all(), HEAD_DIM, 1, Format::Fp8E8m0)?;
        if let Some(row) = raw_row {
            b.copy(row, w.kv.view(0, HEAD_DIM * 4))?;
        }
        if let Some(cw) = &l.compressor {
            self.publish(b, cw, il, t, pos, n_comp)?;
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
                t.scores.f32s(0, n_comp),
                w.index_q.all(),
                w.index_w.all(),
                self.c.index_cache[owner].f32s(0, n_comp * N_INDEXER_HEAD_DIM),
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
        t: &Tok<'_>,
        pos: u32,
        n_comp: usize,
    ) -> Result<()> {
        let w = self.w;
        let ratio = compress_ratio(il);
        let owner = model::owner(il);
        cw.kv.matmul(b, t.pool_kv, w.norm.all(), ratio == 1)?;
        if ratio == 2 {
            let gate = cw
                .gate
                .as_ref()
                .ok_or_else(|| Error::Format(format!("layer {il} has no compressor gate")))?;
            gate.matmul(b, t.pool_score, w.norm.all(), false)?;
            ops::pool2(
                b,
                w.latent.all(),
                t.pool_kv,
                t.pool_score,
                self.c.previous_kv[owner].all(),
                self.c.previous_score[owner].all(),
                HEAD_DIM,
                pos,
            )?;
        } else {
            b.copy(w.latent.all(), t.pool_kv.sub(0, HEAD_DIM * 4))?;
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
            if !self.pin {
                b.copy(
                    self.c.index_cache[owner]
                        .f32s((n_comp - 1) * N_INDEXER_HEAD_DIM, N_INDEXER_HEAD_DIM),
                    ik,
                )?;
            }
            ops::rope(b, latent, HEAD_DIM, 1, rope_pos, true, false)?;
            ops::quantize(b, latent, HEAD_DIM, 1, Format::Fp4E4m3)?;
            if !self.pin {
                b.copy(
                    self.c.compressed[owner].f32s((n_comp - 1) * HEAD_DIM, HEAD_DIM),
                    latent,
                )?;
            }
        }
        Ok(())
    }

    /// From the selection (`attended` row ids already in `t.selected`) to
    /// the FFN input.
    #[expect(clippy::too_many_arguments, reason = "one token's attention inputs")]
    fn attend(
        &self,
        b: &mut Batch<'_>,
        l: &AttnLayer,
        t: &Tok<'_>,
        pos: u32,
        n_comp: usize,
        attended: usize,
        raw: Raw<'_>,
    ) -> Result<()> {
        let w = self.w;
        let il = l.il;
        let owner = model::owner(il);
        let compressed = compress_ratio(il) != 0;
        if attended > 0 {
            ops::gather_rows(
                b,
                w.selected_kv.all(),
                self.c.compressed[owner].f32s(0, n_comp * HEAD_DIM),
                t.selected,
                n_comp,
                attended,
            )?;
        }
        ops::attention_heads(
            b,
            self.s,
            w.heads.all(),
            l.sinks.view(),
            t.q,
            raw.ring,
            raw.n,
            raw.cap,
            raw.start,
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
            t.after_attn,
            w.block.all(),
            t.residual,
            t.attn_split,
            N_EMBD,
            N_HC,
        )?;
        ops::rms_norm_plain(b, w.flat.all(), t.after_attn, N_HC * N_EMBD, 1, RMS_EPS)?;
        l.hc_ffn_fn.matmul(b, w.mix.all(), w.flat.all(), false)?;
        ops::hc_split_sinkhorn(
            b,
            t.ffn_split,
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
            t.after_attn,
            t.attn_split,
            N_EMBD,
            N_HC,
            true,
        )?;
        ops::norm_bf16(
            b,
            t.ffn_norm,
            w.ffn_x.all(),
            l.ffn_norm.view(),
            N_EMBD,
            RMS_EPS,
        )
    }

    /// The router logits and the shared expert (`ds41_moe` up to the host
    /// routing).
    fn router(&self, b: &mut Batch<'_>, layer: &MoeLayer, t: &Tok<'_>) -> Result<()> {
        let w = self.w;
        layer
            .gate_inp
            .matmul(b, t.route_logits, t.ffn_norm, false)?;
        layer
            .gate_shexp
            .matmul(b, w.shared_gate.all(), t.ffn_norm, true)?;
        layer
            .up_shexp
            .matmul(b, w.shared_up.all(), t.ffn_norm, true)?;
        ops::swiglu(
            b,
            w.shared_mid.all(),
            w.shared_gate.all(),
            w.shared_up.all(),
            N_FF_EXP,
            SWIGLU_CLAMP,
            1.0,
        )?;
        ops::bf16(b, w.shared_mid.all(), N_FF_EXP)?;
        layer
            .down_shexp
            .matmul(b, t.shared, w.shared_mid.all(), true)
    }

    /// The routed experts (slots and weights already in `t`), the block, the
    /// expansion back into `t.residual` and the next collapse weights into
    /// `t.pre` (`ds41_graph_after_moe`).
    fn routed(&self, b: &mut Batch<'_>, cache: &ExpertCache, t: &Tok<'_>) -> Result<()> {
        let w = self.w;
        let (gate, up, down) = cache.views();
        ops::routed_experts(
            b,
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
            t.ffn_norm,
            t.slots,
            t.weights,
            SWIGLU_CLAMP,
        )?;
        ops::add(b, w.block_moe.all(), w.routed.all(), t.shared, N_EMBD)?;
        ops::bf16(b, w.block_moe.all(), N_EMBD)?;
        ops::hc_expand_bf16(
            b,
            t.residual,
            w.block_moe.all(),
            t.after_attn,
            t.ffn_split,
            N_EMBD,
            N_HC,
        )?;
        b.copy(t.pre, t.ffn_split.f32s(0, N_HC))
    }

    /// `ds41_graph_logits` into the head's logits buffer.
    fn logits(&self, b: &mut Batch<'_>, h: &Head, t: &Tok<'_>) -> Result<()> {
        let w = self.w;
        ops::hc_sum(b, w.x.all(), t.residual, t.pre, N_EMBD, N_HC, false)?;
        ops::norm_bf16(b, w.norm.all(), w.x.all(), h.norm.view(), N_EMBD, RMS_EPS)?;
        h.output.matmul(b, h.logits.all(), w.norm.all(), false)
    }
}

/// Every resident weight of the graph.
#[derive(Debug)]
pub struct Weights {
    pub attn: Vec<AttnLayer>,
    pub moe: Vec<MoeLayer>,
    pub engram: Vec<Option<EngramLayer>>,
    pub head: Head,
}

impl Weights {
    /// Uploads every dense weight of `m`.
    ///
    /// # Errors
    /// A failed read or allocation.
    pub fn load(ctx: &Context, m: &Model) -> Result<Self> {
        let n = m.layers.len();
        Ok(Self {
            attn: (0..n)
                .map(|il| AttnLayer::load(ctx, m, il))
                .collect::<Result<_>>()?,
            moe: (0..n)
                .map(|il| MoeLayer::load(ctx, m, il))
                .collect::<Result<_>>()?,
            engram: (0..n)
                .map(|il| EngramLayer::load(ctx, m, il))
                .collect::<Result<_>>()?,
            head: Head::load(ctx, m)?,
        })
    }

    /// Layer `il`'s Engram weights and table index, if it has them.
    fn engram_of(&self, il: usize) -> Result<Option<(&EngramLayer, usize)>> {
        match &self.engram[il] {
            Some(e) => {
                let i = engram::table_index(il).ok_or_else(|| {
                    Error::Format(format!("layer {il} has Engram weights but no Engram table"))
                })?;
                Ok(Some((e, i)))
            }
            None => Ok(None),
        }
    }
}

/// One token entering a batched prefill: its embedding and its two
/// Engram tables' rows.
#[derive(Debug, Clone)]
pub struct TokenIn {
    pub embd: Vec<f32>,
    pub rows: [Vec<f32>; 2],
}

/// What a batched prefill left: the logits after the last token, the
/// routes every token took (per token, per layer), and per token the
/// host-side state after it (the selection and the block mask), with the
/// pool inputs of the ratio-2 groups after it.
#[derive(Debug, Clone)]
pub struct ChunkOut {
    pub logits: Vec<f32>,
    pub routes: Vec<Vec<Route>>,
    pub selected: Vec<Vec<usize>>,
    pub block_mask: Vec<Vec<f32>>,
    /// `[token][group]`: the pending pool inputs (`previous_kv`,
    /// `previous_score`) of groups 0-2 after each token.
    pub pools: Vec<[(Vec<f32>, Vec<f32>); 3]>,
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
    rows: Option<Rows>,
    ctx: usize,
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
            rows: None,
            ctx,
        })
    }

    fn enc(&self) -> Enc<'_> {
        Enc {
            w: &self.work,
            c: &self.caches,
            s: &self.scratch,
            pin: self.pin_cache_rows,
        }
    }

    /// The raw ring row of layer `il` at `pos`, `None` when pinned.
    fn ring_row(&self, il: usize, pos: u32) -> Option<View<'_>> {
        let row = HEAD_DIM * 4;
        (!self.pin_cache_rows)
            .then(|| self.caches.window[il].view((pos as usize % N_SWA) * row, row))
    }

    /// The decode ring as the attention of `pos` reads it.
    fn ring(&self, il: usize, pos: u32) -> Raw<'_> {
        let n = (pos as usize + 1).min(N_SWA);
        Raw {
            ring: self.caches.window[il].all(),
            n,
            cap: N_SWA,
            start: (pos as usize + 1 - n) % N_SWA,
        }
    }

    /// `ds41_graph_before_moe` at position `pos`: from [`Work::residual`]
    /// and [`Work::pre`] to [`Work::after_attn`], [`Work::ffn_split`] and
    /// [`Work::ffn_norm`], updating the caches.
    ///
    /// # Errors
    /// A Metal failure or a missing selection.
    pub fn before_moe(&mut self, c: &Context, l: &AttnLayer, pos: u32) -> Result<()> {
        let il = l.il;
        let n_comp = (pos as usize + 1)
            .checked_div(compress_ratio(il))
            .unwrap_or(0);
        let select = n_comp > 0 && l.indexer.is_some();
        let t = self.work.tok();
        let mut b = c.batch()?;
        self.enc()
            .project(&mut b, l, &t, pos, n_comp, self.ring_row(il, pos))?;
        if select {
            b.finish()?;
            let mut mask = std::mem::take(&mut self.caches.block_mask);
            self.caches.selected = pick(t.scores.read_f32(n_comp), il, n_comp, &mut mask);
            self.caches.block_mask = mask;
            b = c.batch()?;
        }
        let t = self.work.tok();
        let attended = Self::write_selection(&t, il, n_comp, &self.caches.selected)?;
        self.enc()
            .attend(&mut b, l, &t, pos, n_comp, attended, self.ring(il, pos))?;
        b.finish()
    }

    /// Writes the first `min(n_comp, top-k)` rows of `sel` into
    /// `t.selected`, returning that count.
    fn write_selection(t: &Tok<'_>, il: usize, n_comp: usize, sel: &[usize]) -> Result<usize> {
        let attended = n_comp.min(N_INDEXER_TOP_K);
        if attended > 0 {
            if sel.len() < attended {
                return Err(Error::Format(format!(
                    "layer {il} has no compressed-row selection"
                )));
            }
            t.selected.write_i32(&row_ids(&sel[..attended])?);
        }
        Ok(attended)
    }

    /// The next-token logits from [`Work::residual`] collapsed with
    /// [`Work::pre`] (`ds41_graph_logits`).
    ///
    /// # Errors
    /// A Metal failure.
    pub fn logits(&self, c: &Context, h: &Head) -> Result<Vec<f32>> {
        let mut b = c.batch()?;
        self.enc().logits(&mut b, h, &self.work.tok())?;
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
        if rows.len() != ENGRAM_ROWS {
            return Err(Error::Format("Engram rows".into()));
        }
        let t = self.work.tok();
        t.engram[0].write_f32(rows);
        let mut b = c.batch()?;
        self.enc().engram(&mut b, e, &t, 0)?;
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
    pub fn moe(
        &self,
        ctx: &Context,
        m: &Model,
        layer: &MoeLayer,
        cache: &mut ExpertCache,
        pin: Option<&[usize]>,
    ) -> Result<Route> {
        let t = self.work.tok();
        let mut b = ctx.batch()?;
        self.enc().router(&mut b, layer, &t)?;
        b.finish()?;
        let r = route(layer, &t.route_logits.read_f32(N_EXPERT), pin)?;
        let slots = cache.ensure(m, layer.il, &r.selected)?;
        t.slots.write_i32(&slot_ids(&slots)?);
        t.weights.write_f32(&r.weights);
        let mut b = ctx.batch()?;
        self.enc().routed(&mut b, cache, &t)?;
        b.finish()?;
        Ok(r)
    }

    /// One whole decode step at `pos` from the token's embedding and
    /// Engram rows: every layer and the logits, with the command buffers
    /// merged across layers (one commit per layer for the routing, one more
    /// on index-source layers for the selection, one for the logits). The
    /// operations and their order are those of [`Runner::engram`],
    /// [`Runner::before_moe`], [`Runner::moe`] and [`Runner::logits`].
    ///
    /// # Errors
    /// A Metal failure, a bad selection, or a failed expert read.
    #[expect(clippy::too_many_arguments, reason = "one step's inputs")]
    pub fn decode(
        &mut self,
        ctx: &Context,
        model: &Model,
        wts: &Weights,
        cache: &mut ExpertCache,
        embd: &[f32],
        rows: &[Vec<f32>; 2],
        pos: u32,
        pin: Option<&[Vec<usize>]>,
    ) -> Result<(Vec<f32>, Vec<Route>)> {
        let t = self.work.tok();
        t.residual.write_f32(&embd.repeat(N_HC));
        t.pre.write_f32(&[1.0, 0.0, 0.0, 0.0]);
        for (v, r) in t.engram.iter().zip(rows) {
            v.write_f32(r);
        }
        let mut selected = self.caches.selected.clone();
        let mut mask = self.caches.block_mask.clone();
        let mut routes = Vec::with_capacity(wts.attn.len());
        let enc = self.enc();
        let mut b = ctx.batch()?;
        for (il, (l, layer)) in wts.attn.iter().zip(&wts.moe).enumerate() {
            if let Some((el, table)) = wts.engram_of(il)? {
                enc.engram(&mut b, el, &t, table)?;
            }
            let n_comp = (pos as usize + 1)
                .checked_div(compress_ratio(il))
                .unwrap_or(0);
            enc.project(&mut b, l, &t, pos, n_comp, self.ring_row(il, pos))?;
            if n_comp > 0 && l.indexer.is_some() {
                b.finish()?;
                selected = pick(t.scores.read_f32(n_comp), il, n_comp, &mut mask);
                b = ctx.batch()?;
            }
            let attended = Self::write_selection(&t, il, n_comp, &selected)?;
            enc.attend(&mut b, l, &t, pos, n_comp, attended, self.ring(il, pos))?;
            enc.router(&mut b, layer, &t)?;
            b.finish()?;
            let p = pin.and_then(|p| p.get(il)).map(Vec::as_slice);
            let r = route(layer, &t.route_logits.read_f32(N_EXPERT), p)?;
            let slots = cache.ensure(model, il, &r.selected)?;
            t.slots.write_i32(&slot_ids(&slots)?);
            t.weights.write_f32(&r.weights);
            b = ctx.batch()?;
            enc.routed(&mut b, cache, &t)?;
            routes.push(r);
        }
        enc.logits(&mut b, &wts.head, &t)?;
        b.finish()?;
        let logits = wts.head.logits.read_f32(0, wts.head.output.out_dim);
        self.caches.selected = selected;
        self.caches.block_mask = mask;
        Ok((logits, routes))
    }

    /// The largest chunk [`Runner::prefill`] can take after
    /// [`Runner::reserve_chunk`]`(n)`.
    #[must_use]
    pub fn chunk_capacity(&self) -> usize {
        self.rows.as_ref().map_or(0, |r| r.n)
    }

    /// Allocates the per-token rows for chunks of up to `n` tokens (at most
    /// [`N_SWA`]).
    ///
    /// # Errors
    /// When Metal cannot allocate them, or `n` is out of range.
    pub fn reserve_chunk(&mut self, c: &Context, n: usize) -> Result<()> {
        if n == 0 || n > N_SWA {
            return Err(Error::Format(format!("prefill chunk of {n} tokens")));
        }
        if self.chunk_capacity() < n {
            self.rows = Some(Rows::new(c, n, self.ctx)?);
        }
        Ok(())
    }

    /// Batched prefill: the tokens `toks` at positions `pos0..` through
    /// every layer, layer by layer, each layer's tokens in order. Each
    /// token runs the very operations of a decode step on its own rows, so
    /// the caches, the selection and the logits are bit for bit those of
    /// [`Runner::decode`] over the same tokens; what is shared across the
    /// chunk is the command buffers (two or three commits per layer for the
    /// whole chunk) and the expert loads (each layer's experts are read
    /// once for the chunk). The raw K=V rows are staged chronologically
    /// (`g->raw_prefill`) so no token overwrites a ring row an earlier one
    /// still attends to; they go back to the ring after each layer.
    ///
    /// The caches hold the state after the last token on success, and are
    /// invalidated on failure. `pin` replaces each token's routing per
    /// layer.
    ///
    /// # Errors
    /// A chunk larger than reserved, a Metal failure, a bad selection, or
    /// a failed expert read.
    ///
    /// # Panics
    /// Never: positions fit `u32` (the context does).
    #[expect(clippy::too_many_lines, reason = "one layer-major pass")]
    #[expect(clippy::too_many_arguments, reason = "one chunk's inputs")]
    pub fn prefill(
        &mut self,
        ctx: &Context,
        model: &Model,
        wts: &Weights,
        cache: &mut ExpertCache,
        toks: &[TokenIn],
        pos0: u32,
        pin: Option<&[Vec<Vec<usize>>]>,
    ) -> Result<ChunkOut> {
        let n = toks.len();
        if n == 0 || n > self.chunk_capacity() {
            return Err(Error::Format(format!("prefill chunk of {n} tokens")));
        }
        let rows = self.rows.as_ref().expect("reserved");
        for (i, tk) in toks.iter().enumerate() {
            let t = rows.tok(i, 0);
            t.residual.write_f32(&tk.embd.repeat(N_HC));
            t.pre.write_f32(&[1.0, 0.0, 0.0, 0.0]);
            for (v, r) in t.engram.iter().zip(&tk.rows) {
                v.write_f32(r);
            }
        }
        // The pending pool inputs before the chunk, for the per-token
        // journal: a ratio-2 group's `previous_kv` is the pool input of the
        // last even position.
        let pools_before: [(Vec<f32>, Vec<f32>); 3] = std::array::from_fn(|g| {
            (
                self.caches.previous_kv[g].read_f32(0, HEAD_DIM),
                self.caches.previous_score[g].read_f32(0, HEAD_DIM),
            )
        });
        let p0 = pos0 as usize;
        let pos = |i: usize| pos0 + u32::try_from(i).expect("chunk fits u32");
        let past = p0.min(N_SWA - 1);
        let s0 = p0 - past;
        let staged = past + n;
        let row = HEAD_DIM * 4;
        let mut selected = vec![self.caches.selected.clone(); n];
        let mut mask = vec![self.caches.block_mask.clone(); n];
        let mut routes: Vec<Vec<Route>> = vec![Vec::with_capacity(wts.attn.len()); n];
        let enc = self.enc();
        let raw = rows.raw.f32s(0, staged * HEAD_DIM);
        let mut b = ctx.batch()?;
        for (il, (l, layer)) in wts.attn.iter().zip(&wts.moe).enumerate() {
            let owner = model::owner(il);
            let toks: Vec<Tok<'_>> = (0..n).map(|i| rows.tok(i, owner)).collect();
            if let Some((el, table)) = wts.engram_of(il)? {
                for t in &toks {
                    enc.engram(&mut b, el, t, table)?;
                }
            }
            let ring = self.caches.window[il].all();
            // The rows before the chunk, oldest first.
            copy_ring(&mut b, ring, raw, s0, 0, past, false)?;
            let n_comp = |i: usize| (p0 + i + 1).checked_div(compress_ratio(il)).unwrap_or(0);
            for (i, t) in toks.iter().enumerate() {
                let dst = raw.sub((past + i) * row, row);
                enc.project(&mut b, l, t, pos(i), n_comp(i), Some(dst))?;
            }
            if l.indexer.is_some() && n_comp(n - 1) > 0 {
                b.finish()?;
                for (i, t) in toks.iter().enumerate() {
                    let nc = n_comp(i);
                    if nc > 0 {
                        selected[i] = pick(t.scores.read_f32(nc), il, nc, &mut mask[i]);
                    }
                }
                b = ctx.batch()?;
            }
            for (i, t) in toks.iter().enumerate() {
                let attended = Self::write_selection(t, il, n_comp(i), &selected[i])?;
                let n_raw = (p0 + i + 1).min(N_SWA);
                let start = p0 + i + 1 - n_raw - s0;
                let r = Raw {
                    ring: raw,
                    n: n_raw,
                    cap: staged,
                    start,
                };
                enc.attend(&mut b, l, t, pos(i), n_comp(i), attended, r)?;
            }
            // The chunk's rows (the newest N_SWA of them) back to the ring.
            let kept = n.min(N_SWA);
            copy_ring(&mut b, ring, raw, p0 + n - kept, staged - kept, kept, true)?;
            for t in &toks {
                enc.router(&mut b, layer, t)?;
            }
            b.finish()?;
            let mut tok_routes = Vec::with_capacity(n);
            for (i, t) in toks.iter().enumerate() {
                let p = pin
                    .and_then(|p| p.get(i))
                    .and_then(|p| p.get(il))
                    .map(Vec::as_slice);
                tok_routes.push(route(layer, &t.route_logits.read_f32(N_EXPERT), p)?);
            }
            let groups = group_by_union(&tok_routes, cache.slots());
            let mut pending: Option<Batch<'_>> = None;
            for (members, union) in &groups {
                if let Some(p) = pending.take() {
                    p.finish()?;
                }
                let slots = cache.ensure(model, il, union)?;
                for &i in members {
                    let ids: Vec<usize> = tok_routes[i]
                        .selected
                        .iter()
                        .map(|x| slots[union.iter().position(|u| u == x).expect("in union")])
                        .collect();
                    toks[i].slots.write_i32(&slot_ids(&ids)?);
                    toks[i].weights.write_f32(&tok_routes[i].weights);
                }
                let mut nb = ctx.batch()?;
                for &i in members {
                    enc.routed(&mut nb, cache, &toks[i])?;
                }
                pending = Some(nb);
            }
            b = pending.ok_or_else(|| Error::Format("an empty chunk".into()))?;
            for (i, r) in tok_routes.into_iter().enumerate() {
                routes[i].push(r);
            }
        }
        enc.logits(&mut b, &wts.head, &rows.tok(n - 1, 0))?;
        b.finish()?;
        let logits = wts.head.logits.read_f32(0, wts.head.output.out_dim);
        // The pending pool inputs after each token: a ratio-2 group's
        // `previous_kv` is the pool input of the last even position.
        let mut pools: Vec<[(Vec<f32>, Vec<f32>); 3]> = Vec::with_capacity(n);
        let mut cur = pools_before;
        for i in 0..n {
            if (p0 + i).is_multiple_of(2) {
                for (g, c) in cur.iter_mut().enumerate() {
                    *c = (
                        rows.pool_kv[g].read_f32(i * HEAD_DIM, HEAD_DIM),
                        rows.pool_score[g].read_f32(i * HEAD_DIM, HEAD_DIM),
                    );
                }
            }
            pools.push(cur.clone());
        }
        self.caches.selected.clone_from(&selected[n - 1]);
        self.caches.block_mask.clone_from(&mask[n - 1]);
        Ok(ChunkOut {
            logits,
            routes,
            selected,
            block_mask: mask,
            pools,
        })
    }
}

/// Copies `n` raw rows between the decode ring (`ring`, slot `p % N_SWA`
/// holds position `p`) and the chronological staging `raw`: positions
/// `first..first + n` to staging rows `at..at + n`, or back when `back`.
fn copy_ring(
    b: &mut Batch<'_>,
    ring: View<'_>,
    raw: View<'_>,
    first: usize,
    at: usize,
    n: usize,
    back: bool,
) -> Result<()> {
    let row = HEAD_DIM * 4;
    let mut done = 0;
    while done < n {
        let slot = (first + done) % N_SWA;
        let run = (N_SWA - slot).min(n - done);
        let r = ring.sub(slot * row, run * row);
        let s = raw.sub((at + done) * row, run * row);
        if back {
            b.copy(r, s)?;
        } else {
            b.copy(s, r)?;
        }
        done += run;
    }
    Ok(())
}

/// Splits a chunk's tokens into consecutive groups whose experts (the
/// union of their selections) fit `slots` cache slots, each with its union
/// in first-use order.
fn group_by_union(routes: &[Route], slots: usize) -> Vec<(Vec<usize>, Vec<usize>)> {
    let mut groups: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
    for (i, r) in routes.iter().enumerate() {
        let fits = groups.last().is_some_and(|(_, u)| {
            let new = r.selected.iter().filter(|e| !u.contains(e)).count();
            u.len() + new <= slots
        });
        if !fits {
            groups.push((Vec::new(), Vec::new()));
        }
        let (members, union) = groups.last_mut().expect("a group");
        members.push(i);
        for &x in &r.selected {
            if !union.contains(&x) {
                union.push(x);
            }
        }
    }
    groups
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

#[cfg(test)]
mod tests {
    use super::{Route, group_by_union};

    fn r(sel: &[usize]) -> Route {
        Route {
            selected: sel.to_vec(),
            weights: vec![0.0; sel.len()],
        }
    }

    #[test]
    fn tokens_group_while_their_experts_fit() {
        let routes = [r(&[1, 2, 3]), r(&[2, 3, 4]), r(&[5, 6, 7]), r(&[7, 1, 2])];
        let g = group_by_union(&routes, 4);
        assert_eq!(
            g,
            vec![
                (vec![0, 1], vec![1, 2, 3, 4]),
                (vec![2], vec![5, 6, 7]),
                (vec![3], vec![7, 1, 2]),
            ]
        );
        let all = group_by_union(&routes, 100);
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].1, vec![1, 2, 3, 4, 5, 6, 7]);
    }
}
