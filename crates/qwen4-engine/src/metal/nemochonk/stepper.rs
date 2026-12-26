// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! [`NemoMetalStepper`]: the `NemoChonk` Metal backend for the shared
//! [`Session`](crate::qwen4::session::Session), driving [`NemoGraph`] as
//! [`NemoCpuStepper`](crate::nemochonk::session::NemoCpuStepper) drives
//! the CPU forward pass.
//!
//! - A checkpoint ([`NemoMetalCkpt`]) is a blit copy of every GDN block's
//!   state and conv history, plus the depth. Restoring one blits them back
//!   and moves the position; the K/V and indexer-key rows past it are never
//!   read before a replay writes them again.
//! - A span longer than the graph's chunk runs in chunks of it, in order,
//!   so replaying a span always uses the same boundaries.
//! - The snapshot body is the CPU stepper's
//!   ([`write_state_body`]/[`read_state_body`]): the f16 K/V is widened to
//!   f32 on write and rounded to f16 on install, so snapshots move both
//!   ways between the backends (CPU to Metal rounds K/V to f16 once).

use std::sync::Arc;

use super::graph::{DEFAULT_CHUNK, MAX_FANOUT_ROWS, MtpCkpt, NemoGraph, Out};
use crate::metal::{Buffer, Context};
use crate::nemochonk::forward::{LayerState, State};
use crate::nemochonk::model::Model;
use crate::nemochonk::session::{
    body_bytes, ckpt_bytes, payload_shape, read_state_body, write_state_body,
};
use crate::quant::f16;
use crate::qwen4::payload::Shape;
use crate::qwen4::session::Stepper;
use crate::qwen4::steering::SteeringConfig;
use crate::{Error, Result};

/// A validated snapshot body, not yet installed: the CPU's [`State`], with
/// K/V in f32 (rounded to f16 on install).
pub type HostImage = State;

/// A recurrent checkpoint in GPU buffers: each GDN block's state and conv
/// history (`None` on attention blocks), the depth, and any MTP bookkeeping.
#[derive(Debug)]
pub struct NemoMetalCkpt {
    depth: usize,
    gdn_s: Vec<Option<Buffer>>,
    gdn_conv: Vec<Option<Buffer>>,
    mtp: Option<MtpCkpt>,
}

/// The `NemoChonk` Metal backend.
#[derive(Debug)]
pub struct NemoMetalStepper {
    graph: NemoGraph,
    ctx: Arc<Context>,
    /// Batched multi-slot decode driver while a fan-out is live.
    fanout: Option<NemoGraph>,
}

fn batch_fanout_enabled() -> bool {
    std::env::var("PLANK_NEMO_FANOUT_BATCH").map_or(true, |v| v != "0")
}

/// Loads `model` on Metal with room for `cap` positions (never more than the
/// header's `context_length`), [`DEFAULT_CHUNK`] tokens per GPU call.
///
/// # Errors
/// As [`NemoGraph::open`].
pub fn new(ctx: Arc<Context>, model: &Model, cap: usize) -> Result<NemoMetalStepper> {
    NemoMetalStepper::with_chunk(ctx, model, cap, DEFAULT_CHUNK)
}

fn f16_row(buf: &Buffer, first: usize, n: usize) -> Vec<f32> {
    buf.read_bytes(first * 2, n * 2)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f16::to_f32(u16::from_le_bytes(*b)))
        .collect()
}

/// The largest finite f16. A CPU snapshot's f32 K/V past it is clamped on
/// install rather than turned into an infinity.
const F16_MAX: f32 = 65_504.0;

fn put_f16(buf: &Buffer, v: &[f32]) {
    let bytes: Vec<u8> = v
        .iter()
        .flat_map(|&x| f16::from_f32(x.clamp(-F16_MAX, F16_MAX)).to_le_bytes())
        .collect();
    buf.write(0, &bytes);
}

impl NemoMetalStepper {
    /// As [`new`], running at most `chunk` tokens per GPU call (a prefill
    /// span is split into chunks of it).
    ///
    /// # Errors
    /// As [`NemoGraph::open`].
    pub fn with_chunk(ctx: Arc<Context>, model: &Model, cap: usize, chunk: usize) -> Result<Self> {
        let graph = NemoGraph::open(Arc::clone(&ctx), model, cap, chunk)?;
        Ok(Self {
            graph,
            ctx,
            fanout: None,
        })
    }

    /// As [`Self::with_chunk`], for a session keeping `checkpoints`
    /// recurrent checkpoints, which the working-set check then counts
    /// ([`NemoGraph::open_for`]).
    ///
    /// # Errors
    /// As [`NemoGraph::open`].
    pub fn with_checkpoints(
        ctx: Arc<Context>,
        model: &Model,
        cap: usize,
        chunk: usize,
        checkpoints: usize,
    ) -> Result<Self> {
        let graph = NemoGraph::open_for(Arc::clone(&ctx), model, cap, chunk, checkpoints)?;
        Ok(Self {
            graph,
            ctx,
            fanout: None,
        })
    }

    /// The graph, for diagnostics and tests.
    #[must_use]
    pub const fn graph(&self) -> &NemoGraph {
        &self.graph
    }

    /// Mutable access to the graph, for diagnostics ([`NemoGraph::forward_sums`]).
    pub const fn graph_mut(&mut self) -> &mut NemoGraph {
        &mut self.graph
    }

    /// Installs or clears directional steering on this Metal stepper.
    ///
    /// # Errors
    /// As [`NemoGraph::set_steering`].
    pub fn set_steering(&mut self, steering: Option<&SteeringConfig>) -> Result<()> {
        self.graph.set_steering(steering)
    }

    /// The GPU state at `len()` as the CPU's [`State`] (K/V widened to f32).
    #[must_use]
    pub fn download(&self) -> State {
        let c = self.graph.config();
        let rows = self.graph.pos();
        let mut st = State::new(c);
        for (il, l) in st.layers.iter_mut().enumerate() {
            match l {
                LayerState::Gdn(g) => {
                    if let (Some(s), Some(conv)) =
                        (&self.graph.gdn_states()[il], &self.graph.gdn_convs()[il])
                    {
                        g.s = s.read_f32(0, g.s.len());
                        g.conv = conv.read_f32(0, g.conv.len());
                    }
                }
                LayerState::Attn(a) => {
                    if let Some(cache) = self.graph.kv().layer(il) {
                        a.k = f16_row(&cache.k, 0, rows * c.head_dim);
                        a.v = f16_row(&cache.v, 0, rows * c.head_dim);
                        a.idx_k = if cache.idx_f16() {
                            f16_row(&cache.idx_k, 0, rows * c.idx_dim)
                        } else {
                            cache.idx_k.read_f32(0, rows * c.idx_dim)
                        };
                    }
                }
            }
        }
        st.pos = rows;
        st
    }

    fn copy_sets(
        &self,
        dst_s: &[Option<Buffer>],
        src_s: &[Option<Buffer>],
        dst_c: &[Option<Buffer>],
        src_c: &[Option<Buffer>],
    ) -> Result<()> {
        let mut pairs = Vec::with_capacity(dst_s.len() + dst_c.len());
        for (d, s) in dst_s.iter().zip(src_s).chain(dst_c.iter().zip(src_c)) {
            if let (Some(d), Some(s)) = (d, s) {
                pairs.push((d.all(), s.all()));
            }
        }
        let mut batch = self.ctx.batch()?;
        if let Err(e) = batch.copy_many(&pairs) {
            batch.finish().ok();
            return Err(e);
        }
        batch.finish()
    }

    fn alloc_like(&self, src: &[Option<Buffer>]) -> Result<Vec<Option<Buffer>>> {
        src.iter()
            .map(|b| {
                b.as_ref()
                    .map(|b| self.ctx.buffer_lazy(b.len()))
                    .transpose()
            })
            .collect()
    }
}

impl Stepper for NemoMetalStepper {
    type Ckpt = NemoMetalCkpt;
    type Image = HostImage;

    fn len(&self) -> usize {
        self.graph.pos()
    }

    fn cap(&self) -> usize {
        self.graph.cap()
    }

    fn forward(&mut self, toks: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
        let (pos, cap) = (self.graph.pos(), self.graph.cap());
        if pos + toks.len() > cap {
            return Err(Error::Format(format!(
                "nemochonk: {} tokens past the {cap} the state holds",
                pos + toks.len()
            )));
        }
        let n_vocab = self.graph.config().n_vocab;
        if let Some(&bad) = toks.iter().find(|&&t| t as usize >= n_vocab) {
            return Err(Error::Format(format!(
                "nemochonk: token {bad} past the {n_vocab} vocabulary"
            )));
        }
        let chunk = self.graph.chunk();
        let mut logits = None;
        let n = toks.len().div_ceil(chunk);
        for (i, c) in toks.chunks(chunk).enumerate() {
            if want_logits && i + 1 == n {
                let mut row = vec![0f32; n_vocab];
                self.graph.forward(c, Out::Last(&mut row))?;
                logits = Some(row);
            } else {
                self.graph.forward(c, Out::None)?;
            }
        }
        Ok(logits)
    }

    fn forward_vision(
        &mut self,
        embd: &[f32],
        n_tokens: usize,
        _grid_w: u32,
        _grid_h: u32,
        _placeholder_tok: u32,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let (pos, cap) = (self.graph.pos(), self.graph.cap());
        if pos + n_tokens > cap {
            return Err(Error::Format(format!(
                "nemochonk: {} tokens past the {cap} the state holds",
                pos + n_tokens
            )));
        }
        let dim = self.graph.config().n_embd;
        let n_vocab = self.graph.config().n_vocab;
        if n_tokens == 0 || embd.len() != n_tokens * dim {
            return Err(Error::Format(format!(
                "nemochonk metal vision: bad embd len {} for {n_tokens}x{dim}",
                embd.len()
            )));
        }
        let chunk = self.graph.chunk();
        let mut logits = None;
        let mut off = 0usize;
        while off < n_tokens {
            let take = (n_tokens - off).min(chunk);
            let is_last = off + take == n_tokens;
            let slice = &embd[off * dim..(off + take) * dim];
            if want_logits && is_last {
                let mut row = vec![0f32; n_vocab];
                self.graph.forward_vision(slice, Out::Last(&mut row))?;
                logits = Some(row);
            } else {
                self.graph.forward_vision(slice, Out::None)?;
            }
            off += take;
        }
        Ok(logits)
    }

    fn forward_greedy(&mut self, tok: u32) -> Result<u32> {
        let mut next = 0u32;
        self.graph.forward(&[tok], Out::Argmax(&mut next))?;
        Ok(next)
    }

    fn forward_with<R>(&mut self, tok: u32, f: impl FnOnce(&[f32]) -> R) -> Result<R> {
        self.graph.forward(&[tok], Out::LastInPlace)?;
        Ok(f(self.graph.logits()))
    }

    fn save_ckpt(&self) -> Result<NemoMetalCkpt> {
        let gdn_s = self.alloc_like(self.graph.gdn_states())?;
        let gdn_conv = self.alloc_like(self.graph.gdn_convs())?;
        self.copy_sets(
            &gdn_s,
            self.graph.gdn_states(),
            &gdn_conv,
            self.graph.gdn_convs(),
        )?;
        Ok(NemoMetalCkpt {
            depth: self.graph.pos(),
            gdn_s,
            gdn_conv,
            mtp: self.graph.save_mtp_ckpt(),
        })
    }

    /// Also right after a failed `forward`: the position is set to the
    /// depth whatever the blocks appended.
    fn restore_ckpt(&mut self, c: &NemoMetalCkpt) -> Result<()> {
        if c.depth > self.graph.pos() {
            return Err(Error::Format(format!(
                "nemochonk: checkpoint at {} is past the state's {} tokens",
                c.depth,
                self.graph.pos()
            )));
        }
        if c.gdn_s.len() != self.graph.gdn_states().len() {
            return Err(Error::Format(
                "nemochonk: checkpoint of another model".into(),
            ));
        }
        self.copy_sets(
            self.graph.gdn_states(),
            &c.gdn_s,
            self.graph.gdn_convs(),
            &c.gdn_conv,
        )?;
        self.graph.set_pos(c.depth);
        self.graph.restore_mtp_ckpt(c.mtp.as_ref());
        Ok(())
    }

    fn ckpt_depth(c: &NemoMetalCkpt) -> usize {
        c.depth
    }

    fn ckpt_bytes(&self) -> usize {
        ckpt_bytes(self.graph.config())
    }

    fn reset(&mut self) {
        self.graph.reset();
    }

    fn body_bytes(&self, rows: usize) -> usize {
        body_bytes(self.graph.config(), rows)
    }

    fn write_body(&self, out: &mut Vec<u8>) -> Result<()> {
        write_state_body(self.graph.config(), &self.download(), out)
    }

    fn read_body(&self, rows: usize, body: &[u8]) -> Result<HostImage> {
        read_state_body(self.graph.config(), self.graph.cap(), rows, body)
    }

    /// Uploads `img`: GDN state and history as they are, K/V rounded to
    /// f16, the indexer keys as f32.
    fn install(&mut self, img: HostImage) {
        let g = &self.graph;
        for (il, l) in img.layers.iter().enumerate() {
            match l {
                LayerState::Gdn(st) => {
                    if let (Some(s), Some(conv)) = (&g.gdn_states()[il], &g.gdn_convs()[il]) {
                        s.write_f32(0, &st.s);
                        conv.write_f32(0, &st.conv);
                    }
                }
                LayerState::Attn(a) => {
                    if let Some(cache) = g.kv().layer(il) {
                        put_f16(&cache.k, &a.k);
                        put_f16(&cache.v, &a.v);
                        if cache.idx_f16() {
                            put_f16(&cache.idx_k, &a.idx_k);
                        } else {
                            cache.idx_k.write_f32(0, &a.idx_k);
                        }
                    }
                }
            }
        }
        self.graph.set_pos(img.pos);
        self.graph.reset_mtp_only();
    }

    fn supports_spec(&self) -> bool {
        self.graph.has_mtp()
    }

    fn spec_verify_greedy(
        &mut self,
        token: u32,
        max_k: usize,
    ) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
        self.graph.spec_verify(token, max_k)
    }

    fn spec_verify_slot_logits(&self, slot: usize) -> Option<Vec<f32>> {
        self.graph
            .verify_slot_logits_slice(slot)
            .map(<[f32]>::to_vec)
    }

    fn spec_verify_slot_with<R>(&self, slot: usize, f: impl FnOnce(&[f32]) -> R) -> Option<R> {
        self.graph.verify_slot_logits_slice(slot).map(f)
    }

    fn spec_commit(&mut self, accepted: usize) -> Result<()> {
        self.graph.spec_commit(accepted)
    }

    fn invalidate_spec(&mut self) {
        self.graph.invalidate_spec();
    }

    fn payload_shape(&self) -> Shape {
        payload_shape(self.graph.config())
    }

    fn steering_variant(&self) -> String {
        self.graph
            .steering()
            .map_or_else(String::new, SteeringConfig::variant)
    }

    fn steering_ffn(&self) -> Option<f32> {
        self.graph.steering().map(SteeringConfig::ffn_scale)
    }

    fn set_steering_ffn(&mut self, scale: f32) -> Result<()> {
        self.graph.set_steering_ffn(scale)
    }

    fn set_steering_direction(&mut self, dirs: Arc<[f32]>, digest: String, ffn: f32) -> Result<()> {
        self.graph.set_steering_direction(dirs, digest, ffn)
    }

    fn fork(&self, cap: usize) -> Result<Self> {
        // Clamp slot prefill chunk to 256 tokens so a multi-slot fan-out does
        // not multiply the parent's 2048-token prefill scratch.
        const SLOT_CHUNK: usize = 256;
        let chunk = self.graph.chunk().min(SLOT_CHUNK);
        let graph = self.graph.fork_slot(cap, chunk)?;
        Ok(Self {
            graph,
            ctx: Arc::clone(&self.ctx),
            fanout: None,
        })
    }

    /// Allocates the batched multi-slot driver unless
    /// `PLANK_NEMO_FANOUT_BATCH=0`, which keeps interleaved per-slot steps.
    fn begin_fanout(&mut self, n: usize) -> Result<()> {
        self.fanout = if batch_fanout_enabled() && n <= MAX_FANOUT_ROWS {
            Some(self.graph.fanout_driver(n)?)
        } else {
            None
        };
        Ok(())
    }

    fn end_fanout(&mut self) {
        self.fanout = None;
    }

    /// One batched GPU pass over every active slot
    /// ([`NemoGraph::forward_slots_greedy`]) when a driver is live, else the
    /// slots one after another.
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
                    .ok_or_else(|| Error::Format(format!("nemochonk: no fan-out slot {sid}")))?;
                out.push(slot.forward_greedy(tok)?);
            }
            return Ok(out);
        };
        if active.is_empty() {
            return Ok(Vec::new());
        }
        let mut by_index: Vec<Option<&mut NemoGraph>> =
            slots.iter_mut().map(|s| Some(&mut s.graph)).collect();
        let mut graphs: Vec<&mut NemoGraph> = Vec::with_capacity(active.len());
        let mut toks: Vec<u32> = Vec::with_capacity(active.len());
        for &(sid, tok) in active {
            let g = by_index
                .get_mut(sid)
                .and_then(Option::take)
                .ok_or_else(|| Error::Format(format!("nemochonk: no fan-out slot {sid}")))?;
            graphs.push(g);
            toks.push(tok);
        }
        driver.forward_slots_greedy(&mut graphs, &toks)
    }
}
