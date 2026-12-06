// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The whole V4.1 decode step on Metal (`ds41_graph_step`), as a
//! [`Stepper`]: the embedding and the Engram rows come from the host, every
//! layer runs on the GPU with one host sync for the routed experts (and one
//! more on index-source layers for the compressed-row selection), and the
//! logits are read back.
//!
//! [`State`] stays the session's exact state: the GPU caches are its copy.
//! A step starts by checking that the caches hold the state bit for bit
//! ([`Caches::holds`](super::layer::Caches::holds)); after a rewind, an undo
//! or a restore they do not, and the state is uploaded whole. After the step
//! only what the step changed is read back.

use super::Context;
use super::layer::{AttnLayer, EngramLayer, Head, MoeLayer, Route, Runner};
use super::moe::ExpertCache;
use crate::engram::{self, History};
use crate::forward::State;
use crate::model::Model;
use crate::model::shape::{N_HC, N_VOCAB};
use crate::session::Stepper;
use crate::{Error, Result};
use std::ops::Deref;
use std::sync::{Arc, Mutex, MutexGuard};

/// Everything a step mutates.
#[derive(Debug)]
struct Inner {
    runner: Runner,
    experts: ExpertCache,
}

/// A [`Stepper`] that decodes on the GPU, over a model it borrows
/// (`&Model`) or shares (`Arc<Model>`, so an engine can own it).
///
/// Steps are serialised by a lock: the stepper is `Send + Sync`, but one
/// step runs at a time (the GPU caches hold one session's state).
#[derive(Debug)]
pub struct GpuStepper<M: Deref<Target = Model>> {
    m: M,
    ctx: Arc<Context>,
    attn: Vec<AttnLayer>,
    moe: Vec<MoeLayer>,
    engram: Vec<Option<EngramLayer>>,
    head: Head,
    max_ctx: u32,
    inner: Mutex<Inner>,
}

impl<M: Deref<Target = Model>> GpuStepper<M> {
    /// Uploads `m`'s dense weights and allocates caches for states of up to
    /// `max_ctx` tokens and an expert cache of up to `expert_slots` experts.
    ///
    /// # Errors
    /// No Metal device, a failed read or allocation.
    pub fn new(m: M, max_ctx: u32, expert_slots: usize) -> Result<Self> {
        let ctx = Context::new()?;
        let model: &Model = &m;
        let n = model.layers.len();
        let attn = (0..n)
            .map(|il| AttnLayer::load(&ctx, model, il))
            .collect::<Result<_>>()?;
        let moe = (0..n)
            .map(|il| MoeLayer::load(&ctx, model, il))
            .collect::<Result<_>>()?;
        let engram = (0..n)
            .map(|il| EngramLayer::load(&ctx, model, il))
            .collect::<Result<_>>()?;
        let head = Head::load(&ctx, model)?;
        let inner = Inner {
            runner: Runner::new(&ctx, max_ctx as usize)?,
            experts: ExpertCache::new(&ctx, model, expert_slots)?,
        };
        Ok(Self {
            m,
            ctx,
            attn,
            moe,
            engram,
            head,
            max_ctx,
            inner: Mutex::new(inner),
        })
    }

    /// The model the stepper runs.
    #[must_use]
    pub fn model(&self) -> &Model {
        &self.m
    }

    /// The step lock. A step that panicked leaves caches the next step
    /// re-checks against the state anyway (`Caches::holds`), so a poisoned
    /// lock is taken over rather than propagated.
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Expert cache hits and misses so far.
    #[must_use]
    pub fn expert_stats(&self) -> (u64, u64) {
        let i = self.lock();
        (i.experts.hits, i.experts.misses)
    }

    /// [`Stepper::step`] with the routed experts of every layer given by
    /// `pin` (as `forward::Hooks::experts` does on the CPU), returning the
    /// logits and the routes that ran.
    ///
    /// # Errors
    /// A token outside the vocabulary, a full context, a state larger than
    /// the caches, a Metal failure or a failed expert read.
    pub fn step_with(
        &self,
        state: &mut State,
        token: u32,
        pin: Option<&[Vec<usize>]>,
    ) -> Result<(Vec<f32>, Vec<Route>)> {
        if state.pos >= state.ctx {
            return Err(Error::Format("context is full".into()));
        }
        if state.ctx > self.max_ctx {
            return Err(Error::Format("state context exceeds the GPU caches".into()));
        }
        let (rows, next_history) = self.engram_rows(state, token)?;
        let embd = self.m.embedding(token)?;
        let mut inner = self.lock();
        let Inner { runner, experts } = &mut *inner;
        if !runner.caches.holds(state) {
            runner.caches.upload(state)?;
        }
        let pos = state.pos;
        match self.layers(runner, experts, &rows, &embd, pos, pin) {
            Ok(out) => {
                runner.caches.download_step(state, pos);
                state.history = next_history;
                state.pos += 1;
                Ok(out)
            }
            Err(e) => {
                runner.caches.invalidate();
                Err(e)
            }
        }
    }

    /// The step at `before`'s position, for parity tests, with every
    /// discrete decision taken from another engine's step: the routed
    /// experts from `routes`, and the cache rows from `after` (that
    /// engine's state after the step), which the attention reads instead of
    /// this step's own FP8/FP4 rows (`Runner::pin_cache_rows`). What then
    /// differs is the continuous math alone. Changes neither state.
    ///
    /// # Errors
    /// As [`GpuStepper::step_with`], or `after` not one step past `before`.
    pub fn step_pinned_rows(
        &self,
        before: &State,
        after: &State,
        token: u32,
        routes: &[Vec<usize>],
    ) -> Result<Vec<f32>> {
        if after.pos != before.pos + 1 || after.ctx > self.max_ctx {
            return Err(Error::Format("states are not one step apart".into()));
        }
        let (rows, _) = self.engram_rows(before, token)?;
        let embd = self.m.embedding(token)?;
        let mut inner = self.lock();
        let Inner { runner, experts } = &mut *inner;
        runner.caches.upload(after)?;
        runner.caches.invalidate();
        runner.pin_cache_rows = true;
        let out = self.layers(runner, experts, &rows, &embd, before.pos, Some(routes));
        runner.pin_cache_rows = false;
        out.map(|(logits, _)| logits)
    }

    /// The token's Engram table rows and the history after it.
    fn engram_rows(&self, state: &State, token: u32) -> Result<([Vec<f32>; 2], History)> {
        if token as usize >= N_VOCAB {
            return Err(Error::Format(format!(
                "token {token} outside the vocabulary"
            )));
        }
        let m: &Model = &self.m;
        let mut next_history = state.history;
        let tok = i32::try_from(token).map_err(|_| Error::Format("token".into()))?;
        let ids = engram::hash(&m.engram_layout, &mut next_history, &[tok], None)?;
        let [ids0, ids1] = engram::split_layers(&ids);
        Ok((
            [
                engram::read_token_rows(&m.engram_tables[0], ids0)?,
                engram::read_token_rows(&m.engram_tables[1], ids1)?,
            ],
            next_history,
        ))
    }

    /// Every layer and the head at position `pos`, from the embedding.
    fn layers(
        &self,
        runner: &mut Runner,
        experts: &mut ExpertCache,
        rows: &[Vec<f32>; 2],
        embd: &[f32],
        pos: u32,
        pin: Option<&[Vec<usize>]>,
    ) -> Result<(Vec<f32>, Vec<Route>)> {
        runner.work.residual.write_f32(0, &embd.repeat(N_HC));
        runner.work.pre.write_f32(0, &[1.0, 0.0, 0.0, 0.0]);
        let mut routes = Vec::with_capacity(self.attn.len());
        for (il, (attn, moe)) in self.attn.iter().zip(&self.moe).enumerate() {
            if let Some(e) = &self.engram[il] {
                let i = engram::table_index(il).ok_or_else(|| {
                    Error::Format(format!("layer {il} has Engram weights but no Engram table"))
                })?;
                runner.engram(&self.ctx, e, &rows[i])?;
            }
            runner.before_moe(&self.ctx, attn, pos)?;
            let p = pin.and_then(|p| p.get(il)).map(Vec::as_slice);
            routes.push(runner.moe(&self.ctx, &self.m, moe, experts, p)?);
        }
        Ok((runner.logits(&self.ctx, &self.head)?, routes))
    }
}

impl<M: Deref<Target = Model>> Stepper for GpuStepper<M> {
    fn step(&self, state: &mut State, token: u32) -> Result<Vec<f32>> {
        self.step_with(state, token, None).map(|(logits, _)| logits)
    }

    fn history(&self, tokens: &[u32]) -> Result<History> {
        History::after(&self.m.engram_layout, tokens)
    }
}

/// An engine owns its stepper behind `Arc<dyn Stepper + Send + Sync>`.
const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<GpuStepper<Arc<Model>>>();
};
