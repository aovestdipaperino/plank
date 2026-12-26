// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! [`MetalStepper`]: the Metal backend for M3's [`Session`](crate::qwen4::session::Session),
//! driving [`Graph`] so checkpoints, truncation by replay, greedy stepping, and
//! cross-backend snapshots work on the GPU.
//!
//! Steering note (M8): when directional steering is added, the active steering
//! variant (vector id + attention/FFN scales) will be carried alongside the
//! graph configuration here and will enter both the session's KV cache key and
//! the snapshot signature beside the model identity so a steered snapshot never
//! restores into an unsteered session (or vice versa).

use std::sync::Arc;

use super::gdn;
use super::graph::{Graph, MAX_FANOUT_ROWS, Out};
use super::mtp::{self as metal_mtp};
use super::{LIN_CONV, LIN_CONV_DIM, LIN_HEAD_DIM, LIN_V_HEADS, N_VOCAB};
use crate::metal::Buffer;
use crate::qwen4::mtp;
use crate::qwen4::payload;
use crate::qwen4::session::Stepper;
use crate::qwen4::state::KvF16;
use crate::{Error, Result};

/// A recurrent checkpoint held in GPU buffers: blit copies of every GDN state
/// and conv history and the PLE history, plus `ple_prev`, `mrope_delta`, and
/// `depth`.
#[derive(Debug)]
pub struct MetalCkpt {
    depth: usize,
    lin_state: Vec<Option<Buffer>>,
    lin_hist: Vec<Option<Buffer>>,
    ple_hist: Buffer,
    ple_prev: Vec<u32>,
    mrope_delta: i32,
}

/// Validated, decoded snapshot body ready to upload into [`Graph`].
#[derive(Debug)]
pub struct HostImage {
    rows: usize,
    /// Per trunk layer: GPU-layout `[Hv][Dv][Dk]` GDN state (`None` on attention layers).
    lin_state: Vec<Option<Vec<f32>>>,
    /// Per trunk layer: GDN conv history (`None` on attention layers).
    lin_hist: Vec<Option<Vec<f32>>>,
    /// Per trunk layer: f16 K/V and indexer caches (`None` on GDN layers).
    kv: Vec<Option<KvF16>>,
    ple_hist: Vec<f32>,
    ple_prev: Vec<u32>,
    mrope_delta: i32,
    pos3: Vec<i32>,
}

#[derive(Debug, Clone)]
struct MetalPendingVerify {
    pos0: usize,
    drafts: Vec<u32>,
    targets: Vec<u32>,
    cached_topk: Option<Vec<Vec<(u32, f32)>>>,
}

/// Whether fan-out slots step together in one batched pass
/// ([`Graph::forward_slots_greedy`]); `PLANK_QWEN4_FANOUT_BATCH=0` keeps the
/// slots stepping one after another, for comparison.
fn batch_fanout_enabled() -> bool {
    std::env::var("PLANK_QWEN4_FANOUT_BATCH").map_or(true, |v| v != "0")
}

/// Most tokens one forward call of a fan-out slot's graph runs; a longer
/// slot prefill is chunked. Bounds each slot's [`Scratch`](super::Scratch).
pub const SLOT_CAP_TOKENS: usize = 512;

/// The Metal backend for M3's [`Session`](crate::qwen4::session::Session).
#[derive(Debug)]
pub struct MetalStepper {
    g: Graph,
    /// The batched fan-out driver ([`Graph::fanout_driver`]) while slots
    /// forked from this stepper live; `None` otherwise.
    fanout: Option<Graph>,
    last_r_row: Option<usize>,
    pending_draft: Option<(u32, Vec<u32>)>,
    active_verify: Option<MetalPendingVerify>,
}

impl MetalStepper {
    /// Wraps an allocated [`Graph`].
    #[must_use]
    pub const fn new(g: Graph) -> Self {
        Self {
            g,
            fanout: None,
            last_r_row: None,
            pending_draft: None,
            active_verify: None,
        }
    }

    /// Underlying [`Graph`], for diagnostics and tests.
    #[must_use]
    pub const fn graph(&self) -> &Graph {
        &self.g
    }

    /// Mutable access to the underlying [`Graph`], for configuring MTP draft
    /// rows or diagnostics.
    pub fn graph_mut(&mut self) -> &mut Graph {
        &mut self.g
    }

    /// Downloads rows `0..n` of attention layer `il`'s GPU cache as [`KvF16`].
    ///
    /// # Panics
    /// If `il` is not an attention layer or `n` exceeds `cap()`.
    #[must_use]
    pub fn download_kv(&self, il: usize, n: usize) -> KvF16 {
        self.g.caches()[il]
            .as_ref()
            .expect("not an attention layer")
            .download(n)
    }
}

impl Stepper for MetalStepper {
    type Ckpt = MetalCkpt;
    type Image = HostImage;

    fn len(&self) -> usize {
        self.g.pos()
    }

    fn cap(&self) -> usize {
        self.g.ctx_cap()
    }

    /// Runs `toks` at `len()` in chunks of at most `Graph::cap_tokens()`, in
    /// order, so replaying the same span always uses the same chunk boundaries.
    fn forward(&mut self, toks: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
        if self.g.pos() + toks.len() > self.g.ctx_cap() {
            return Err(Error::Format(format!(
                "qwen4 metal: {} tokens past the {} the graph holds",
                self.g.pos() + toks.len(),
                self.g.ctx_cap()
            )));
        }
        if toks.is_empty() {
            return Ok(None);
        }
        self.pending_draft = None;
        self.active_verify = None;
        let chunk_cap = self.g.cap_tokens();
        let mut logits = None;
        let mut last_chunk_len = 0usize;
        let mut start = 0;
        while start < toks.len() {
            let end = (start + chunk_cap).min(toks.len());
            let chunk = &toks[start..end];
            last_chunk_len = chunk.len();
            if want_logits && end == toks.len() {
                let mut row = vec![0.0f32; N_VOCAB];
                self.g.forward(chunk, Out::Last(&mut row))?;
                logits = Some(row);
            } else {
                self.g.forward(chunk, Out::None)?;
            }
            start = end;
        }
        self.last_r_row = Some(last_chunk_len - 1);
        Ok(logits)
    }

    fn forward_vision(
        &mut self,
        embd: &[f32],
        n_tokens: usize,
        grid_w: u32,
        grid_h: u32,
        placeholder_tok: u32,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        self.pending_draft = None;
        self.active_verify = None;
        self.last_r_row = None;
        let dim = self.g.model().config().n_embd;
        if n_tokens == 0 || embd.len() != n_tokens * dim {
            return Err(Error::Format(format!(
                "qwen4 metal vision: bad embd len {} for {n_tokens}x{dim}",
                embd.len()
            )));
        }
        let start_pos =
            i64::try_from(self.g.pos()).map_err(|_| Error::Format("pos fits i64".into()))?;
        let pos0 = i32::try_from(start_pos + i64::from(self.g.mrope_delta()))
            .map_err(|_| Error::Format("vision pos0 fits i32".into()))?;
        let gx =
            i32::try_from(grid_w.max(1)).map_err(|_| Error::Format("grid_w fits i32".into()))?;
        let mut all_pos3 = Vec::with_capacity(n_tokens);
        for i in 0..n_tokens {
            let ii = i32::try_from(i).map_err(|_| Error::Format("i fits i32".into()))?;
            all_pos3.push([pos0, pos0 + (ii / gx), pos0 + (ii % gx), 0]);
        }
        let chunk_cap = self.g.cap_tokens();
        let mut logits = want_logits.then(|| vec![0.0f32; self.g.model().config().n_vocab]);
        let mut off = 0usize;
        while off < n_tokens {
            let take = (n_tokens - off).min(chunk_cap);
            let is_last = off + take == n_tokens;
            let out = if is_last {
                match logits.as_deref_mut() {
                    Some(l) => Out::Last(l),
                    None => Out::None,
                }
            } else {
                Out::None
            };
            self.g.forward_vision_chunk(
                &embd[off * dim..(off + take) * dim],
                &all_pos3[off..off + take],
                placeholder_tok,
                out,
            )?;
            off += take;
        }
        let max_side = i64::from(grid_w.max(grid_h));
        let delta = i32::try_from(max_side - i64::try_from(n_tokens).expect("n_tokens fits i64"))
            .expect("mrope_delta fits i32");
        self.g.add_mrope_delta(delta);
        Ok(logits)
    }

    fn forward_greedy(&mut self, tok: u32) -> Result<u32> {
        self.pending_draft = None;
        self.active_verify = None;
        let mut next = 0u32;
        self.g.forward(&[tok], Out::Argmax(&mut next))?;
        self.last_r_row = Some(0);
        Ok(next)
    }

    /// Forks a slot graph ([`Graph::fork_slot`]) whose per-call token cap is
    /// the parent's, clamped to [`SLOT_CAP_TOKENS`] so a fan-out of many
    /// slots does not multiply the parent's prefill scratch.
    fn fork(&self, cap: usize) -> Result<Self> {
        let cap_tokens = self.g.cap_tokens().min(SLOT_CAP_TOKENS);
        Ok(Self::new(self.g.fork_slot(cap, cap_tokens)?))
    }

    /// Allocates the batched driver unless `PLANK_QWEN4_FANOUT_BATCH=0`,
    /// which keeps the interleaved per-slot steps.
    fn begin_fanout(&mut self, n: usize) -> Result<()> {
        self.fanout = if batch_fanout_enabled() && n <= MAX_FANOUT_ROWS {
            Some(self.g.fanout_driver(n)?)
        } else {
            None
        };
        Ok(())
    }

    fn end_fanout(&mut self) {
        self.fanout = None;
    }

    /// One batched pass over every active slot ([`Graph::forward_slots_greedy`])
    /// when a driver is live, else the slots one after another.
    fn forward_greedy_slots(
        &mut self,
        slots: &mut [Self],
        active: &[(usize, u32)],
    ) -> Result<Vec<u32>> {
        let Some(driver) = self
            .fanout
            .as_mut()
            .filter(|d| active.len() <= d.fanout_driver_rows())
        else {
            let mut out = Vec::with_capacity(active.len());
            for &(sid, tok) in active {
                let slot = slots
                    .get_mut(sid)
                    .ok_or_else(|| Error::Format(format!("qwen4: no fan-out slot {sid}")))?;
                out.push(slot.forward_greedy(tok)?);
            }
            return Ok(out);
        };
        if active.is_empty() {
            return Ok(Vec::new());
        }
        // Gather the active slots' graphs in `active` order. Indices are
        // distinct (`Session::step_batch` checks), so each `&mut` is unique.
        let mut by_index: Vec<Option<&mut Graph>> =
            slots.iter_mut().map(|s| Some(&mut s.g)).collect();
        let mut graphs: Vec<&mut Graph> = Vec::with_capacity(active.len());
        for &(sid, _) in active {
            let g = by_index
                .get_mut(sid)
                .and_then(Option::take)
                .ok_or_else(|| Error::Format(format!("qwen4: no fan-out slot {sid}")))?;
            graphs.push(g);
        }
        let toks: Vec<u32> = active.iter().map(|&(_, t)| t).collect();
        let out = driver.forward_slots_greedy(&mut graphs, &toks, None)?;
        for &(sid, _) in active {
            let st = &mut slots[sid];
            st.last_r_row = None;
            st.pending_draft = None;
            st.active_verify = None;
        }
        Ok(out)
    }

    fn forward_with<R>(&mut self, tok: u32, f: impl FnOnce(&[f32]) -> R) -> Result<R> {
        self.pending_draft = None;
        self.active_verify = None;
        self.g.forward(&[tok], Out::LastInPlace)?;
        self.last_r_row = Some(0);
        Ok(f(self.g.logits_slice()))
    }

    fn forward_topk(&mut self, tok: u32, k: usize) -> Result<Option<Vec<(u32, f32)>>> {
        if k == 0 || k > super::moe::TOPK_MAX_K {
            return Ok(None);
        }
        self.pending_draft = None;
        self.active_verify = None;
        let mut pairs = Vec::new();
        self.g.forward(&[tok], Out::TopK { k, out: &mut pairs })?;
        self.last_r_row = Some(0);
        Ok(Some(pairs))
    }

    fn save_ckpt(&self) -> Result<MetalCkpt> {
        let ctx = self.g.context();
        let mut lin_state = Vec::with_capacity(self.g.lin_states().len());
        let mut lin_hist = Vec::with_capacity(self.g.lin_hists().len());
        for buf in self.g.lin_states() {
            lin_state.push(match buf {
                Some(b) => Some(ctx.buffer_lazy(b.len())?),
                None => None,
            });
        }
        for buf in self.g.lin_hists() {
            lin_hist.push(match buf {
                Some(b) => Some(ctx.buffer_lazy(b.len())?),
                None => None,
            });
        }
        let ple_hist = ctx.buffer_lazy(self.g.ple_hist().len())?;

        let mut batch = ctx.batch()?;
        for (dst, src) in lin_state.iter().zip(self.g.lin_states()) {
            if let (Some(d), Some(s)) = (dst, src) {
                batch.copy(d.all(), s.all())?;
            }
        }
        for (dst, src) in lin_hist.iter().zip(self.g.lin_hists()) {
            if let (Some(d), Some(s)) = (dst, src) {
                batch.copy(d.all(), s.all())?;
            }
        }
        batch.copy(ple_hist.all(), self.g.ple_hist().all())?;
        batch.finish()?;

        Ok(MetalCkpt {
            depth: self.g.pos(),
            lin_state,
            lin_hist,
            ple_hist,
            ple_prev: self.g.ple_prev().to_vec(),
            mrope_delta: self.g.mrope_delta(),
        })
    }

    /// Restores the recurrent GPU buffers via blits and sets `pos` back to
    /// `c.depth`. K/V rows past the restored depth are left in place and never
    /// read: causal attention reads rows below `pos` only, and `idx_block_key`
    /// rebuilds block keys for every block a replay completes
    /// (`qwen4_graph_attention_tail`, `ds4.c` ~59642).
    fn restore_ckpt(&mut self, c: &MetalCkpt) -> Result<()> {
        if c.depth > self.g.pos() {
            return Err(Error::Format(format!(
                "qwen4 metal: checkpoint at {} is past the state's {} tokens",
                c.depth,
                self.g.pos()
            )));
        }
        let mut batch = self.g.context().batch()?;
        for (dst, src) in self.g.lin_states().iter().zip(&c.lin_state) {
            if let (Some(d), Some(s)) = (dst, src) {
                batch.copy(d.all(), s.all())?;
            }
        }
        for (dst, src) in self.g.lin_hists().iter().zip(&c.lin_hist) {
            if let (Some(d), Some(s)) = (dst, src) {
                batch.copy(d.all(), s.all())?;
            }
        }
        batch.copy(self.g.ple_hist().all(), c.ple_hist.all())?;
        batch.finish()?;

        self.g.ple_prev_mut().copy_from_slice(&c.ple_prev);
        self.g.set_position(c.depth, c.mrope_delta);
        self.g.truncate_mtp(c.depth);
        self.last_r_row = None;
        self.pending_draft = None;
        self.active_verify = None;
        Ok(())
    }

    fn ckpt_depth(c: &MetalCkpt) -> usize {
        c.depth
    }

    fn ckpt_bytes(&self) -> usize {
        let gdn_bytes: usize = self
            .g
            .lin_states()
            .iter()
            .flatten()
            .map(Buffer::len)
            .chain(self.g.lin_hists().iter().flatten().map(Buffer::len))
            .sum();
        gdn_bytes + self.g.ple_hist().len() + self.g.ple_prev().len() * 4 + size_of::<i32>()
    }

    fn reset(&mut self) {
        self.g.reset();
        self.last_r_row = None;
        self.pending_draft = None;
        self.active_verify = None;
    }

    fn body_bytes(&self, rows: usize) -> usize {
        payload::body_bytes(rows)
    }

    /// Downloads the GPU state in the C payload order, transposing each GDN
    /// state from GPU `[Hv][Dv][Dk]` to CPU `[Hv][Dk][Dv]` so snapshots are
    /// interchangeable between [`CpuStepper`](crate::qwen4::session::CpuStepper)
    /// and [`MetalStepper`].
    fn write_body(&self, out: &mut Vec<u8>) -> Result<()> {
        let cfg = self.g.model().config();
        let rows = self.g.pos();
        let state_len = LIN_V_HEADS * LIN_HEAD_DIM * LIN_HEAD_DIM;
        let hist_len = (LIN_CONV - 1) * LIN_CONV_DIM;

        payload::put_u32(out, 0); // mtp_rows
        for il in 0..cfg.n_layer {
            if cfg.is_nextn(il) {
                continue;
            }
            if cfg.is_linear(il) {
                let st_buf = self.g.lin_states()[il]
                    .as_ref()
                    .ok_or_else(|| Error::Format(format!("missing GDN state layer {il}")))?;
                let hi_buf = self.g.lin_hists()[il]
                    .as_ref()
                    .ok_or_else(|| Error::Format(format!("missing GDN hist layer {il}")))?;
                let gpu_s = st_buf.read_f32(0, state_len);
                let cpu_s = gdn::transpose_state(&gpu_s, LIN_V_HEADS, LIN_HEAD_DIM);
                payload::put_f32s(out, &cpu_s);
                let hist = hi_buf.read_f32(0, hist_len);
                payload::put_f32s(out, &hist);
            } else {
                let cache = self.g.caches()[il]
                    .as_ref()
                    .ok_or_else(|| Error::Format(format!("missing attention cache layer {il}")))?;
                let kv = cache.download(rows);
                payload::put_u16s(out, &kv.k);
                payload::put_u16s(out, &kv.v);
                payload::put_f32s(out, &kv.idx_k);
                payload::put_u16s(out, &kv.block_k);
            }
        }
        let ple_f32s = self.g.ple_hist().len() / 4;
        payload::put_f32s(out, &self.g.ple_hist().read_f32(0, ple_f32s));
        for i in 0..payload::PLE_PREV_WORDS {
            payload::put_u32(
                out,
                self.g.ple_prev().get(i).copied().unwrap_or(cfg.ple_eos),
            );
        }
        payload::put_u32(out, self.g.mrope_delta().cast_unsigned());
        if rows > 0 {
            let pos_words = self.g.pos3().read_i32(0, rows * 4);
            for w in pos_words {
                payload::put_u32(out, w.cast_unsigned());
            }
        }
        Ok(())
    }

    fn read_body(&self, rows: usize, body: &[u8]) -> Result<HostImage> {
        if body.len() != payload::body_bytes(rows) {
            return Err(Error::Format("qwen4 snapshot: body length".into()));
        }
        let cfg = self.g.model().config();
        let n_trunk = cfg.n_trunk();
        let state_len = LIN_V_HEADS * LIN_HEAD_DIM * LIN_HEAD_DIM;
        let hist_len = (LIN_CONV - 1) * LIN_CONV_DIM;
        let kv_row = cfg.n_head_kv * cfg.head_dim;

        let mut r = payload::Reader::new(body);
        if r.u32()? != 0 {
            return Err(Error::Format(
                "qwen4 snapshot: MTP rows are not supported".into(),
            ));
        }

        let mut lin_state = Vec::with_capacity(n_trunk);
        let mut lin_hist = Vec::with_capacity(n_trunk);
        let mut kv = Vec::with_capacity(n_trunk);
        for il in 0..cfg.n_layer {
            if cfg.is_nextn(il) {
                continue;
            }
            if cfg.is_linear(il) {
                let cpu_s = r.f32s(state_len)?;
                let gpu_s = gdn::transpose_state(&cpu_s, LIN_V_HEADS, LIN_HEAD_DIM);
                let hist = r.f32s(hist_len)?;
                lin_state.push(Some(gpu_s));
                lin_hist.push(Some(hist));
                kv.push(None);
            } else {
                let k = r.u16s(rows * kv_row)?;
                let v = r.u16s(rows * kv_row)?;
                let idx_k = r.f32s(rows * cfg.idx_head_dim)?;
                let block_k = r.u16s(rows / 4 * cfg.idx_head_dim)?;
                lin_state.push(None);
                lin_hist.push(None);
                kv.push(Some(KvF16 {
                    k,
                    v,
                    idx_k,
                    block_k,
                }));
            }
        }
        let ple_hist = r.f32s(self.g.ple_hist().len() / 4)?;
        let n_prev = self.g.ple_prev().len();
        let mut ple_prev = vec![cfg.ple_eos; n_prev];
        for i in 0..payload::PLE_PREV_WORDS {
            let t = r.u32()?;
            if t >= payload::N_VOCAB {
                return Err(Error::Format(
                    "qwen4 snapshot: n-gram history outside the vocabulary".into(),
                ));
            }
            if let Some(slot) = ple_prev.get_mut(i) {
                *slot = t;
            }
        }
        let mrope_delta = r.u32()?.cast_signed();
        let mut pos3 = Vec::with_capacity(rows * 4);
        for _ in 0..rows {
            for _ in 0..4 {
                pos3.push(r.u32()?.cast_signed());
            }
        }
        debug_assert_eq!(r.remaining(), 0);

        Ok(HostImage {
            rows,
            lin_state,
            lin_hist,
            kv,
            ple_hist,
            ple_prev,
            mrope_delta,
            pos3,
        })
    }

    fn install(&mut self, img: HostImage) {
        for (dst, src) in self.g.lin_states().iter().zip(&img.lin_state) {
            if let (Some(buf), Some(vals)) = (dst, src) {
                buf.write_f32(0, vals);
            }
        }
        for (dst, src) in self.g.lin_hists().iter().zip(&img.lin_hist) {
            if let (Some(buf), Some(vals)) = (dst, src) {
                buf.write_f32(0, vals);
            }
        }
        for (dst, src) in self.g.caches().iter().zip(&img.kv) {
            if let (Some(cache), Some(kv)) = (dst, src) {
                cache.upload(kv);
            }
        }
        self.g.ple_hist().write_f32(0, &img.ple_hist);
        self.g.ple_prev_mut().copy_from_slice(&img.ple_prev);
        if !img.pos3.is_empty() {
            self.g.pos3().write_i32(0, &img.pos3);
        }
        self.g.set_position(img.rows, img.mrope_delta);
        self.g.truncate_mtp(0);
        self.last_r_row = None;
        self.pending_draft = None;
        self.active_verify = None;
    }

    fn steering_variant(&self) -> String {
        self.g.steering_variant()
    }

    fn steering_ffn(&self) -> Option<f32> {
        self.g.steering_ffn()
    }

    fn set_steering_ffn(&mut self, scale: f32) -> Result<()> {
        self.g.set_steering_ffn(scale)
    }

    fn set_steering_direction(&mut self, dirs: Arc<[f32]>, digest: String, ffn: f32) -> Result<()> {
        self.g.set_steering_direction(&dirs, digest, ffn)
    }

    fn supports_spec(&self) -> bool {
        self.g.has_mtp() && mtp::mtp_enabled_from_env()
    }

    fn spec_verify_greedy(
        &mut self,
        token: u32,
        max_k: usize,
    ) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
        self.spec_verify_topk(token, max_k, 0)
    }

    fn spec_verify_topk(
        &mut self,
        token: u32,
        max_k: usize,
        topk_k: usize,
    ) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
        self.active_verify = None;
        let room = self.g.ctx_cap().saturating_sub(self.g.pos() + 1);
        let want_k = metal_mtp::draft_k_from_env().min(max_k).min(room).min(2);
        if !self.supports_spec() || want_k == 0 {
            return Ok(None);
        }
        let drafts = match self.pending_draft.take() {
            Some((parent, ds)) if parent == token && ds.len() >= want_k => ds[..want_k].to_vec(),
            _ => {
                let Some(row) = self.last_r_row else {
                    return Ok(None);
                };
                if self.g.pos() == 0 {
                    return Ok(None);
                }
                let idx = self.g.pos() - 1;
                if idx < self.g.mtp_pos() {
                    self.g.truncate_mtp(idx);
                }
                self.g.mtp_draft_chain(row, &[token], idx, want_k)?
            }
        };
        let k = drafts.len();
        let pos0 = self.g.pos();
        let (targets, cached_topk) = if k == 2 {
            if topk_k > 0 && topk_k <= super::moe::TOPK_MAX_K {
                let pairs = self
                    .g
                    .forward_verify_three_topk([token, drafts[0], drafts[1]], topk_k)?;
                let ts = pairs
                    .iter()
                    .map(|p| p.first().map_or(0, |&(id, _)| id))
                    .collect();
                (ts, Some(pairs.into_iter().collect()))
            } else {
                let ts = self.g.forward_verify_three([token, drafts[0], drafts[1]])?;
                (ts.to_vec(), None)
            }
        } else if topk_k > 0 && topk_k <= super::moe::TOPK_MAX_K {
            let pairs = self.g.forward_verify_two_topk([token, drafts[0]], topk_k)?;
            let ts = pairs
                .iter()
                .map(|p| p.first().map_or(0, |&(id, _)| id))
                .collect();
            (ts, Some(pairs.into_iter().collect()))
        } else {
            let ts = self.g.forward_verify_two([token, drafts[0]])?;
            (ts.to_vec(), None)
        };
        self.active_verify = Some(MetalPendingVerify {
            pos0,
            drafts: drafts.clone(),
            targets: targets.clone(),
            cached_topk,
        });
        Ok(Some((drafts, targets)))
    }

    fn spec_verify_slot_logits(&self, slot: usize) -> Option<Vec<f32>> {
        self.active_verify
            .as_ref()
            .and_then(|_| self.g.read_verify_slot_logits(slot))
    }

    fn spec_verify_slot_with<R>(&self, slot: usize, f: impl FnOnce(&[f32]) -> R) -> Option<R> {
        self.active_verify
            .as_ref()
            .and_then(|_| self.g.verify_slot_logits_slice(slot).map(f))
    }

    fn spec_verify_slot_topk(&self, slot: usize, k: usize) -> Result<Option<Vec<(u32, f32)>>> {
        if k == 0 || k > super::moe::TOPK_MAX_K {
            return Ok(None);
        }
        let Some(v) = self.active_verify.as_ref() else {
            return Ok(None);
        };
        if let Some(cached) = v.cached_topk.as_ref().and_then(|arr| arr.get(slot))
            && cached.len() >= k
        {
            return Ok(Some(cached[..k].to_vec()));
        }
        self.g.verify_slot_topk(slot, k)
    }

    fn spec_commit(&mut self, accepted: usize) -> Result<()> {
        let v = self.active_verify.take().ok_or_else(|| {
            Error::Format("qwen4 metal: spec_commit without active verify".into())
        })?;
        let verify_len = v.drafts.len() + 1;
        if !(1..=verify_len).contains(&accepted) {
            return Err(Error::Format(format!(
                "qwen4 metal: invalid spec_commit accepted={accepted} (expected 1..={verify_len})"
            )));
        }
        if accepted == 1 {
            self.g.swap_restore_snap()?;
        } else if accepted == 2 && verify_len == 3 {
            self.g.swap_restore_snap2()?;
        }
        self.last_r_row = Some(accepted - 1);
        if v.pos0 + accepted < self.g.ctx_cap() {
            if v.pos0 < self.g.mtp_pos() {
                self.g.truncate_mtp(v.pos0);
            }
            let mut real_toks = Vec::with_capacity(accepted);
            for j in 0..accepted - 1 {
                real_toks.push(v.drafts[j]);
            }
            let next_parent = v.targets[accepted - 1];
            real_toks.push(next_parent);
            let want_k = metal_mtp::draft_k_from_env();
            let next_drafts = self.g.mtp_draft_chain(0, &real_toks, v.pos0, want_k)?;
            self.pending_draft = Some((next_parent, next_drafts));
        } else {
            self.pending_draft = None;
        }
        Ok(())
    }

    fn invalidate_spec(&mut self) {
        self.pending_draft = None;
        self.active_verify = None;
    }
}
