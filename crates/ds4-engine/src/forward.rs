// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The V4.1 decode step on the CPU: one token in, the next-token logits out,
//! following the C's graph (`ds41_graph_step` → `ds41_graph_layer` →
//! `ds41_graph_logits`, ds4.c ~41443-42430). Prefill is repeated decode steps.
//!
//! Per layer: Engram injection (layers 1 and 14), the attention
//! hyper-connection mix and collapse, low-rank Q, the shared K=V row with
//! FP8 cache rounding, compressed rows published by the KV-source layer of
//! each group (pair pooling at ratio 2, FP4 rows and an FP4 indexer key),
//! indexer selection on index-source layers, sink attention over the raw
//! window and the selected compressed rows, inverse `RoPE`, the grouped
//! output projection, then the FFN mix, the routed experts plus the shared
//! expert, and the expansion back into the four streams.
//!
//! The collapse weights lag: the attention input of layer `l` uses the `pre`
//! weights of layer `l - 1`'s FFN split (`{1, 0, 0, 0}` at layer 0), the FFN
//! input uses the attention split's, and the output head the last FFN
//! split's, exactly as the graph keeps them in `g->pre`.

use crate::engram::{self, History};
use crate::model::shape::{
    HC_EPS, HC_MIX, HEAD_DIM, N_EMBD, N_EXPERT, N_EXPERT_USED, N_FF_EXP, N_HC, N_HC_SINKHORN_ITER,
    N_HEAD, N_INDEXER_HEAD, N_INDEXER_HEAD_DIM, N_INDEXER_TOP_K, N_LAYER, N_LORA_O, N_OUT_GROUP,
    N_SWA, N_VOCAB, RMS_EPS, SWIGLU_CLAMP,
};
use crate::model::{self, LayerWeights, Model, Tensor, compress_ratio, ggml};
use crate::ops;
use crate::router::softplus_stable;
use crate::v41::{self, Format, Weight, quantize};
use crate::{Error, Result};

/// The per-session state of the graph: everything `ds41_gpu_graph` keeps
/// between tokens.
#[derive(Debug, Clone, PartialEq)]
pub struct State {
    /// Tokens consumed so far.
    pub(crate) pos: u32,
    /// Context size (`ctx` of the graph): positions past it are refused.
    pub(crate) ctx: u32,
    pub(crate) history: History,
    /// Per layer, the raw K=V ring of [`N_SWA`] rows (`g->window[il]`).
    pub(crate) window: Vec<Vec<f32>>,
    /// Per owner group, the compressed rows (`g->compressed[owner]`).
    pub(crate) compressed: [Vec<f32>; 4],
    /// Per owner group, the indexer keys (`g->index_cache[owner]`).
    pub(crate) index_cache: [Vec<f32>; 4],
    /// Per owner group, the last even position's pooling input
    /// (`g->previous_kv`, `g->previous_score`).
    pub(crate) previous_kv: [Vec<f32>; 4],
    pub(crate) previous_score: [Vec<f32>; 4],
    /// `g->selected_comp`: set by index-source layers, reused by the rest.
    pub(crate) selected: Vec<usize>,
    /// `g->block_mask` of the layer-20 candidate blocks.
    pub(crate) block_mask: Vec<f32>,
}

impl State {
    /// A fresh session for up to `ctx` tokens.
    #[must_use]
    pub fn new(ctx: u32) -> Self {
        Self {
            pos: 0,
            ctx,
            history: History::default(),
            window: vec![vec![0.0; N_SWA * HEAD_DIM]; N_LAYER],
            compressed: Default::default(),
            index_cache: Default::default(),
            previous_kv: std::array::from_fn(|_| vec![0.0; HEAD_DIM]),
            previous_score: std::array::from_fn(|_| vec![0.0; HEAD_DIM]),
            selected: Vec::new(),
            block_mask: Vec::new(),
        }
    }

    /// Tokens consumed so far.
    #[must_use]
    pub fn pos(&self) -> u32 {
        self.pos
    }

    /// Layer `il`'s raw K=V ring.
    #[must_use]
    pub fn window(&self, il: usize) -> &[f32] {
        &self.window[il]
    }

    /// Owner group `o`'s compressed rows, indexer keys, and pooling input
    /// (previous K=V row and score).
    #[must_use]
    pub fn owner_caches(&self, o: usize) -> (&[f32], &[f32], &[f32], &[f32]) {
        (
            &self.compressed[o],
            &self.index_cache[o],
            &self.previous_kv[o],
            &self.previous_score[o],
        )
    }

    /// The current compressed-row selection.
    #[must_use]
    pub fn selected(&self) -> &[usize] {
        &self.selected
    }
}

/// The working buffers of one decode step.
struct Step<'m> {
    m: &'m Model,
    pos: u32,
    /// `g->residual`: `N_HC` streams.
    residual: Vec<f32>,
    /// `g->pre`: the collapse weights the next attention input uses.
    pre: [f32; N_HC],
}

fn weight<'a>(t: &Tensor, bytes: &'a [u8]) -> Weight<'a> {
    match t.ggml_type {
        ggml::F32 => Weight::F32(bytes),
        ggml::F16 => Weight::F16(bytes),
        _ => Weight::Q8_0(bytes),
    }
}

fn dims(t: &Tensor) -> (usize, usize) {
    (
        usize::try_from(t.dims[0]).expect("dim fits"),
        usize::try_from(t.dims[1]).expect("dim fits"),
    )
}

impl Step<'_> {
    /// `ds41_matmul`: `t` applied to `x`, BF16-rounded when `round`.
    fn matmul(&self, t: &Tensor, x: &[f32], round: bool) -> Result<Vec<f32>> {
        let (in_dim, out_dim) = dims(t);
        assert_eq!(x.len(), in_dim, "{} input width", t.name);
        let bytes = self.m.data(t)?;
        let w = weight(t, &bytes);
        Ok(if round {
            w.matvec_bf16(x, out_dim)
        } else {
            w.matvec(x, out_dim)
        })
    }

    /// `ds41_norm`: weighted RMS norm, BF16-rounded.
    fn norm(&self, x: &[f32], t: &Tensor) -> Result<Vec<f32>> {
        let w = self.m.f32s(t)?;
        let mut out = vec![0.0f32; x.len()];
        ops::rms_norm_weight(&mut out, x, &w, RMS_EPS);
        quantize(&mut out, x.len(), Format::Bf16);
        Ok(out)
    }

    /// `ds41_hc_mix`: the split (pre, post, comb) of `residual`.
    fn hc_mix(
        &self,
        residual: &[f32],
        f: &Tensor,
        scale: &Tensor,
        base: &Tensor,
    ) -> Result<Vec<f32>> {
        let mut flat = vec![0.0f32; residual.len()];
        ops::rms_norm_no_weight(&mut flat, residual, RMS_EPS);
        let mix = self.matmul(f, &flat, false)?;
        Ok(ops::hc_split_sinkhorn(
            &mix,
            &self.m.f32s(scale)?,
            &self.m.f32s(base)?,
            N_HC,
            N_HC_SINKHORN_ITER,
            HC_EPS,
        ))
    }
}

/// `ds41_hc_sum`: the streams collapsed with `weights`, BF16-rounded.
fn hc_sum(residual: &[f32], weights: &[f32]) -> Vec<f32> {
    let mut x = vec![0.0f32; N_EMBD];
    ops::hc_weighted_sum(&mut x, residual, &weights[..N_HC], N_EMBD);
    quantize(&mut x, N_EMBD, Format::Bf16);
    x
}

/// `ds41_hc_expand`: `block` injected through `split`'s post and comb weights.
fn hc_expand(block: &[f32], residual: &[f32], split: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; N_HC * N_EMBD];
    ops::hc_post(
        &mut out,
        block,
        residual,
        &split[N_HC..2 * N_HC],
        &split[2 * N_HC..HC_MIX],
        N_EMBD,
    );
    quantize(&mut out, N_EMBD, Format::Bf16);
    out
}

/// The `k` highest scores' indices, best first (ties to the lower index).
fn topk(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    idx.truncate(k);
    idx
}

/// The intermediate tensors of one layer, as `tools/ds4-logits-probe`
/// reads them back from the C graph: for comparing the two layer by layer.
#[derive(Debug)]
pub struct LayerProbe<'a> {
    pub layer: usize,
    /// The attention block output (`g->block` after attention).
    pub block_attn: &'a [f32],
    /// The streams after the attention expansion (`g->after_attn`).
    pub after_attn: &'a [f32],
    /// The FFN input (`g->norm` before the `MoE`).
    pub ffn_norm: &'a [f32],
    /// The FFN block output (`g->block` after the `MoE`).
    pub block_moe: &'a [f32],
    /// The streams after the layer (`g->residual`).
    pub residual: &'a [f32],
    /// The routed experts, in selection order, and their weights.
    pub selected: &'a [usize],
    pub weights: &'a [f32],
    /// Attention internals: the normalised low-rank query, the cached K=V
    /// row, the compressed row this layer published (if any), the heads
    /// after inverse `RoPE`, and the grouped low-rank output.
    pub qr: &'a [f32],
    pub kv: &'a [f32],
    pub latent: Option<&'a [f32]>,
    pub heads: &'a [f32],
    pub low: &'a [f32],
}

/// What [`attention`] computed on the way, for [`LayerProbe`].
#[derive(Debug, Default)]
struct AttnTrace {
    qr: Vec<f32>,
    kv: Vec<f32>,
    latent: Option<Vec<f32>>,
    heads: Vec<f32>,
    low: Vec<f32>,
}

/// Runs one decode step for `token` and returns the logits of the next one.
///
/// # Errors
/// [`Error::Format`] for a token outside the vocabulary or a full context,
/// [`Error::Io`] when a weight read fails, [`Error::Unsupported`] past the
/// point where the layer-20 candidate blocks would need pruning (more than
/// 16384 compressed rows), which this port does not implement yet.
pub fn step(m: &Model, state: &mut State, token: u32) -> Result<Vec<f32>> {
    step_hooked(m, state, token, &mut NoHooks)
}

/// Observation and override points of [`step_hooked`], for comparing the
/// pass with the C layer by layer. The overrides replace the step's discrete
/// decisions (expert choices, FP8/FP4 cache rows) with another run's, so the
/// remaining difference isolates the continuous math.
pub trait Hooks {
    /// Called on an Engram layer before the injection, with the four
    /// streams it is added to and the token's table rows it reads.
    fn engram(&mut self, _il: usize, _residual: &[f32], _rows: &[f32]) {}
    /// Called before layer `il` (after its Engram injection) with the
    /// session state, the four streams and the collapse weights its
    /// attention input uses: everything the layer reads besides weights.
    fn enter(&mut self, _il: usize, _state: &State, _residual: &[f32], _pre: &[f32]) {}
    /// The raw K=V row of layer `il` after FP8 rounding, before it is cached.
    fn kv(&mut self, _il: usize, _kv: &mut [f32]) {}
    /// A compressed row of layer `il` after FP4 rounding, before it is cached.
    fn latent(&mut self, _il: usize, _latent: &mut [f32]) {}
    /// The routed experts of layer `il`, before they run.
    fn experts(&mut self, _il: usize, _selected: &mut Vec<usize>) {}
    /// Called after every layer.
    fn layer(&mut self, _probe: &LayerProbe<'_>) {}
}

/// [`Hooks`] that observe and change nothing.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoHooks;

impl Hooks for NoHooks {}

/// [`step`] with [`Hooks`].
///
/// # Errors
/// As [`step`].
pub fn step_hooked(
    m: &Model,
    state: &mut State,
    token: u32,
    hooks: &mut dyn Hooks,
) -> Result<Vec<f32>> {
    if token as usize >= N_VOCAB {
        return Err(Error::Format(format!(
            "token {token} outside the vocabulary"
        )));
    }
    if state.pos >= state.ctx {
        return Err(Error::Format("context is full".into()));
    }
    let mut next_history = state.history;
    let tok = i32::try_from(token).map_err(|_| Error::Format("token".into()))?;
    let ids = engram::hash(&m.engram_layout, &mut next_history, &[tok], None)?;
    let [ids0, ids1] = engram::split_layers(&ids);
    let rows = [
        engram::read_token_rows(&m.engram_tables[0], ids0)?,
        engram::read_token_rows(&m.engram_tables[1], ids1)?,
    ];

    let embd = m.embedding(token)?;
    let mut s = Step {
        m,
        pos: state.pos,
        residual: embd.repeat(N_HC),
        pre: [1.0, 0.0, 0.0, 0.0],
    };
    for (il, l) in m.layers.iter().enumerate() {
        if let Some(e) = &l.engram {
            let i = engram::table_index(il).ok_or_else(|| {
                Error::Format(format!("layer {il} has Engram weights but no Engram table"))
            })?;
            hooks.engram(il, &s.residual, &rows[i]);
            let kv = s.matmul(&e.kv, &rows[i], true)?;
            engram::engram_add(
                &mut s.residual,
                &kv,
                &m.f32s(&e.q_norm)?,
                &m.f32s(&e.k_norm)?,
                N_EMBD,
                RMS_EPS,
            );
        }
        hooks.enter(il, state, &s.residual, &s.pre);
        layer(&mut s, state, l, il, hooks)?;
    }
    let x = hc_sum(&s.residual, &s.pre);
    let norm = s.norm(&x, &m.output_norm)?;
    let logits = s.matmul(&m.output, &norm, false)?;
    state.history = next_history;
    state.pos += 1;
    Ok(logits)
}

/// `ds41_graph_layer` after the Engram injection.
fn layer(
    s: &mut Step,
    state: &mut State,
    l: &LayerWeights,
    il: usize,
    hooks: &mut dyn Hooks,
) -> Result<()> {
    let attn_split = s.hc_mix(
        &s.residual,
        &l.hc_attn_fn,
        &l.hc_attn_scale,
        &l.hc_attn_base,
    )?;
    let x = hc_sum(&s.residual, &s.pre);
    let norm = s.norm(&x, &l.attn_norm)?;
    let mut trace = AttnTrace::default();
    let block = attention(s, state, l, il, &norm, &mut trace, hooks)?;

    let after_attn = hc_expand(&block, &s.residual, &attn_split);
    let ffn_split = s.hc_mix(&after_attn, &l.hc_ffn_fn, &l.hc_ffn_scale, &l.hc_ffn_base)?;
    let x = hc_sum(&after_attn, &attn_split);
    let norm = s.norm(&x, &l.ffn_norm)?;
    let (block_moe, selected, weights) = moe(s, l, il, &norm, hooks)?;

    s.residual = hc_expand(&block_moe, &after_attn, &ffn_split);
    s.pre.copy_from_slice(&ffn_split[..N_HC]);
    hooks.layer(&LayerProbe {
        layer: il,
        block_attn: &block,
        after_attn: &after_attn,
        ffn_norm: &norm,
        block_moe: &block_moe,
        residual: &s.residual,
        selected: &selected,
        weights: &weights,
        qr: &trace.qr,
        kv: &trace.kv,
        latent: trace.latent.as_deref(),
        heads: &trace.heads,
        low: &trace.low,
    });
    Ok(())
}

/// `ds41_attention`: returns the BF16 block output (`N_EMBD`).
fn attention(
    s: &Step,
    state: &mut State,
    l: &LayerWeights,
    il: usize,
    norm: &[f32],
    trace: &mut AttnTrace,
    hooks: &mut dyn Hooks,
) -> Result<Vec<f32>> {
    let pos = s.pos;
    let ratio = compress_ratio(il);
    let owner = model::owner(il);
    let compressed = ratio != 0;
    let n_comp = (pos as usize + 1).checked_div(ratio).unwrap_or(0);

    // ds41_attention_project.
    let qr = s.matmul(&l.attn_q_a, norm, true)?;
    let qr = s.norm(&qr, &l.attn_q_a_norm)?;
    let mut q = s.matmul(&l.attn_q_b, &qr, true)?;
    let kv = s.matmul(&l.attn_kv, norm, true)?;
    let mut kv = s.norm(&kv, &l.attn_kv_a_norm)?;

    v41::rope(&mut q, HEAD_DIM, pos, compressed, false);
    v41::rope(&mut kv, HEAD_DIM, pos, compressed, false);
    quantize(&mut kv, HEAD_DIM, Format::Fp8E8m0);
    hooks.kv(il, &mut kv);
    let slot = pos as usize % N_SWA;
    state.window[il][slot * HEAD_DIM..(slot + 1) * HEAD_DIM].copy_from_slice(&kv);

    if let Some(c) = &l.compressor {
        trace.latent = publish(s, state, c, il, norm, hooks)?;
    }
    if n_comp > 0
        && let Some(ix) = &l.indexer
    {
        select(s, state, ix, il, &qr, norm, n_comp)?;
    }

    // Raw window rows, oldest first, then the selected compressed rows.
    let n_raw = (pos as usize + 1).min(N_SWA);
    let first = pos as usize + 1 - n_raw;
    let attended = n_comp.min(N_INDEXER_TOP_K);
    let mut rows = Vec::with_capacity((n_raw + attended) * HEAD_DIM);
    for p in first..=pos as usize {
        let slot = p % N_SWA;
        rows.extend_from_slice(&state.window[il][slot * HEAD_DIM..(slot + 1) * HEAD_DIM]);
    }
    if attended > 0 {
        if state.selected.len() < attended {
            return Err(Error::Format(format!(
                "layer {il} has no compressed-row selection"
            )));
        }
        for &r in &state.selected[..attended] {
            rows.extend_from_slice(&state.compressed[owner][r * HEAD_DIM..(r + 1) * HEAD_DIM]);
        }
    }
    let sinks = s.m.f32s(&l.attn_sinks)?;
    let mut heads = v41::attention(&q, &rows, &sinks, HEAD_DIM);
    quantize(&mut heads, N_HEAD * HEAD_DIM, Format::Bf16);
    v41::rope(&mut heads, HEAD_DIM, pos, compressed, true);

    // ds41_attention_output: grouped low-rank projection, then output_b.
    let group_dim = HEAD_DIM * (N_HEAD / N_OUT_GROUP);
    let out_a = s.m.data(&l.attn_output_a)?;
    let rb = l.attn_output_a.row_bytes();
    let mut low = vec![0.0f32; N_OUT_GROUP * N_LORA_O];
    for (g, part) in low.chunks_mut(N_LORA_O).enumerate() {
        let w = Weight::Q8_0(&out_a[g * N_LORA_O * rb..(g + 1) * N_LORA_O * rb]);
        part.copy_from_slice(&w.matvec(&heads[g * group_dim..(g + 1) * group_dim], N_LORA_O));
    }
    quantize(&mut low, N_OUT_GROUP * N_LORA_O, Format::Bf16);
    let mut block = s.matmul(&l.attn_output_b, &low, false)?;
    quantize(&mut block, N_EMBD, Format::Bf16);
    trace.qr = qr;
    trace.kv = kv;
    trace.heads = heads;
    trace.low = low;
    Ok(block)
}

/// `ds41_attention_publish` on a KV-source layer: pool the compressor input
/// and, once `ratio` positions are in, append a compressed row and its
/// indexer key to the owner group's caches. Returns the row it appended.
fn publish(
    s: &Step,
    state: &mut State,
    c: &model::CompressorWeights,
    il: usize,
    norm: &[f32],
    hooks: &mut dyn Hooks,
) -> Result<Option<Vec<f32>>> {
    let pos = s.pos as usize;
    let ratio = compress_ratio(il);
    let owner = model::owner(il);
    let pool_kv = s.matmul(&c.kv, norm, ratio == 1)?;
    let mut latent = pool_kv.clone();
    if ratio == 2 {
        let gate = c.gate.as_ref().expect("ratio-2 layers have a gate");
        let pool_score = s.matmul(gate, norm, false)?;
        if pos % 2 == 1 {
            // kernel_dsv41_pool2 with one pair whose first half is the
            // previous (even) position.
            for (i, l) in latent.iter_mut().enumerate() {
                let (ka, sa) = (state.previous_kv[owner][i], state.previous_score[owner][i]);
                let (kb, sb) = (pool_kv[i], pool_score[i]);
                let peak = sa.max(sb);
                let (ea, eb) = ((sa - peak).exp(), (sb - peak).exp());
                *l = crate::engram::bf16_round((ka * ea + kb * eb) / (ea + eb));
            }
        } else {
            state.previous_kv[owner].copy_from_slice(&pool_kv);
            state.previous_score[owner].copy_from_slice(&pool_score);
        }
    }
    if (pos + 1).is_multiple_of(ratio) {
        let rope_pos = u32::try_from(pos + 1 - ratio).expect("position fits u32");
        let latent = s.norm(&latent, &c.norm)?;
        let index_k = s.matmul(&c.indexer_k, &latent, true)?;
        let mut index_k = s.norm(&index_k, &c.indexer_k_norm)?;
        v41::rope(&mut index_k, N_INDEXER_HEAD_DIM, rope_pos, true, false);
        quantize(&mut index_k, N_INDEXER_HEAD_DIM, Format::Fp4E8m0);
        state.index_cache[owner].extend_from_slice(&index_k);
        let mut latent = latent;
        v41::rope(&mut latent, HEAD_DIM, rope_pos, true, false);
        quantize(&mut latent, HEAD_DIM, Format::Fp4E4m3);
        hooks.latent(il, &mut latent);
        state.compressed[owner].extend_from_slice(&latent);
        debug_assert_eq!(state.compressed[owner].len(), (pos + 1) / ratio * HEAD_DIM);
        return Ok(Some(latent));
    }
    Ok(None)
}

/// `ds41_attention_select_published` on an index-source layer: score every
/// visible compressed row and keep the best [`N_INDEXER_TOP_K`].
fn select(
    s: &Step,
    state: &mut State,
    ix: &model::IndexerWeights,
    il: usize,
    qr: &[f32],
    norm: &[f32],
    n_comp: usize,
) -> Result<()> {
    let owner = model::owner(il);
    let mut q = s.matmul(&ix.q_b, qr, true)?;
    v41::rope(&mut q, N_INDEXER_HEAD_DIM, s.pos, true, false);
    quantize(&mut q, N_INDEXER_HEAD_DIM, Format::Fp4E8m0);
    let w = s.matmul(&ix.proj, norm, true)?;
    let keys = &state.index_cache[owner];
    if keys.len() < n_comp * N_INDEXER_HEAD_DIM {
        return Err(Error::Format(format!("layer {il}: indexer cache is short")));
    }
    let mut scores: Vec<f32> = (0..n_comp)
        .map(|r| {
            let k = &keys[r * N_INDEXER_HEAD_DIM..(r + 1) * N_INDEXER_HEAD_DIM];
            let mut score = 0.0f32;
            for (h, &wh) in w.iter().enumerate().take(N_INDEXER_HEAD) {
                let qh = &q[h * N_INDEXER_HEAD_DIM..(h + 1) * N_INDEXER_HEAD_DIM];
                let dot: f32 = qh.iter().zip(k).map(|(&a, &b)| a * b).sum();
                score += (dot * (1.0 / 64.0)).max(0.0) * wh;
            }
            score
        })
        .collect();
    // ds41_attention_candidates (layer 20 and later, ratio 1).
    if il == 20 {
        let blocks = n_comp.div_ceil(8);
        if blocks > 2048 {
            return Err(Error::Unsupported(
                "layer-20 candidate block pruning past 16384 compressed rows".into(),
            ));
        }
        state.block_mask = vec![0.0; blocks];
    } else if il > 20 {
        for (x, sc) in scores.iter_mut().enumerate() {
            if state.block_mask.get(x / 8).is_none_or(|&m| m != 0.0) {
                *sc = f32::NEG_INFINITY;
            }
        }
    }
    state.selected = topk(&scores, n_comp.min(N_INDEXER_TOP_K));
    Ok(())
}

/// `ds41_moe`: routed experts plus the shared expert, BF16-rounded, with
/// the selected experts and their route weights.
fn moe(
    s: &Step,
    l: &LayerWeights,
    il: usize,
    norm: &[f32],
    hooks: &mut dyn Hooks,
) -> Result<(Vec<f32>, Vec<usize>, Vec<f32>)> {
    let m = s.m;
    let logits = s.matmul(&l.ffn_gate_inp, norm, false)?;
    let probs: Vec<f32> = logits.iter().map(|&x| softplus_stable(x).sqrt()).collect();
    let bias = m.f32s(&l.exp_probs_b)?;
    let biased: Vec<f32> = probs.iter().zip(&bias).map(|(&p, &b)| p + b).collect();
    let mut selected = topk(&biased, N_EXPERT_USED);
    hooks.experts(il, &mut selected);
    if selected.len() != N_EXPERT_USED || selected.iter().any(|&e| e >= N_EXPERT) {
        return Err(Error::Format(format!(
            "layer {il}: bad expert selection {selected:?}"
        )));
    }
    let sum = selected
        .iter()
        .map(|&e| probs[e])
        .sum::<f32>()
        .max(6.103_515_6e-5);

    let gate = s.matmul(&l.ffn_gate_shexp, norm, true)?;
    let up = s.matmul(&l.ffn_up_shexp, norm, true)?;
    let mut mid: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(&g, &u)| v41::swiglu(g, u, SWIGLU_CLAMP))
        .collect();
    quantize(&mut mid, N_FF_EXP, Format::Bf16);
    let shared = s.matmul(&l.ffn_down_shexp, &mid, true)?;

    let mut routed = vec![0.0f32; N_EMBD];
    let weights: Vec<f32> = selected
        .iter()
        .map(|&e| probs[e] / sum * crate::model::shape::EXPERT_WEIGHT_SCALE)
        .collect();
    for (&e, &w) in selected.iter().zip(&weights) {
        v41::routed_expert(
            &mut routed,
            norm,
            v41::Expert {
                gate: &m.expert(&l.ffn_gate_exps, e)?,
                up: &m.expert(&l.ffn_up_exps, e)?,
                down: &m.expert(&l.ffn_down_exps, e)?,
                n_ff: N_FF_EXP,
            },
            w,
            SWIGLU_CLAMP,
        );
    }
    let mut block: Vec<f32> = routed.iter().zip(&shared).map(|(&r, &h)| r + h).collect();
    quantize(&mut block, N_EMBD, Format::Bf16);
    Ok((block, selected, weights))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topk_is_descending_with_low_index_ties() {
        assert_eq!(topk(&[1.0, 3.0, 3.0, 2.0], 3), vec![1, 2, 3]);
    }

    #[test]
    fn state_starts_empty() {
        let s = State::new(16);
        assert_eq!(s.pos(), 0);
        assert_eq!(s.window.len(), N_LAYER);
        assert!(s.compressed.iter().all(Vec::is_empty));
    }

    #[test]
    fn hc_sum_rounds_to_bf16() {
        let residual = vec![1.000_001f32; N_HC * N_EMBD];
        let x = hc_sum(&residual, &[0.25, 0.25, 0.25, 0.25]);
        assert!(x.iter().all(|&v| v.to_bits() == 1.0f32.to_bits()));
    }

    #[test]
    fn lora_and_group_shapes_line_up() {
        assert_eq!(HEAD_DIM * N_HEAD / N_OUT_GROUP, 4096);
        assert_eq!(crate::model::shape::N_LORA_Q, 1280);
        assert_eq!(N_INDEXER_HEAD * N_INDEXER_HEAD_DIM, 4096);
    }
}
