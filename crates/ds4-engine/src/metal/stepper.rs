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
use super::layer::{Route, Runner, TokenIn, Weights};
use super::moe::ExpertCache;
use super::profile::{self, Phase};
use crate::engram::{self, History};
use crate::forward::State;
use crate::model::Model;
use crate::model::shape::{N_SWA, N_VOCAB};
use crate::session::{Carry, Stepper};
use crate::{Error, Result};
use std::ops::Deref;
use std::sync::{Arc, Mutex, MutexGuard};

/// Tokens per batched prefill chunk unless told otherwise.
pub const DEFAULT_CHUNK: usize = 64;

/// Threads reading a chunk's embeddings and Engram rows.
const READ_THREADS: usize = 8;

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
    wts: Weights,
    max_ctx: u32,
    chunk: usize,
    inner: Mutex<Inner>,
}

/// What [`GpuStepper::prefill_with`] returns: the logits after the last
/// token, every token's routes, and the carry after every token but the
/// last.
#[derive(Debug, Clone)]
pub struct Prefilled {
    pub logits: Vec<f32>,
    pub routes: Vec<Vec<Route>>,
    pub carries: Vec<Carry>,
}

impl<M: Deref<Target = Model>> GpuStepper<M> {
    /// Uploads `m`'s dense weights and allocates caches for states of up to
    /// `max_ctx` tokens and an expert cache of up to `expert_slots` experts.
    /// Batched prefill takes [`DEFAULT_CHUNK`] tokens at a time (see
    /// [`GpuStepper::with_chunk`]).
    ///
    /// # Errors
    /// No Metal device, a failed read or allocation.
    pub fn new(m: M, max_ctx: u32, expert_slots: usize) -> Result<Self> {
        let ctx = Context::new()?;
        let model: &Model = &m;
        let wts = Weights::load(&ctx, model)?;
        let inner = Inner {
            runner: Runner::new(&ctx, max_ctx as usize)?,
            experts: ExpertCache::new(&ctx, model, expert_slots)?,
        };
        Ok(Self {
            m,
            ctx,
            wts,
            max_ctx,
            chunk: DEFAULT_CHUNK,
            inner: Mutex::new(inner),
        })
    }

    /// Batched prefill in chunks of up to `n` tokens (clamped to 1..=128;
    /// 1 turns it off).
    #[must_use]
    pub fn with_chunk(mut self, n: usize) -> Self {
        self.chunk = n.clamp(1, N_SWA);
        self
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
        let t_step = profile::start();
        let t = profile::start();
        let (rows, next_history) = self.engram_rows(state.history, token)?;
        let embd = self.m.embedding(token)?;
        profile::end(Phase::Engram, t);
        let mut inner = self.lock();
        let Inner { runner, experts } = &mut *inner;
        let t = profile::start();
        if !runner.caches.holds(state) {
            runner.caches.upload(state)?;
        }
        profile::end(Phase::Holds, t);
        let pos = state.pos;
        match runner.decode(
            &self.ctx, &self.m, &self.wts, experts, &embd, &rows, pos, pin,
        ) {
            Ok(out) => {
                let t = profile::start();
                runner.caches.download_step(state, pos);
                profile::end(Phase::Download, t);
                state.history = next_history;
                state.pos += 1;
                profile::end(Phase::Step, t_step);
                Ok(out)
            }
            Err(e) => {
                runner.caches.invalidate();
                Err(e)
            }
        }
    }

    /// The batched prefill of `tokens` (at most 128) from `state.pos`,
    /// with every token's routing per layer given by `pin` when set. The
    /// state, the logits and the routes are bit for bit those of as many
    /// [`GpuStepper::step_with`] calls (see `Runner::prefill`). On error
    /// the state is unchanged.
    ///
    /// # Errors
    /// As [`GpuStepper::step_with`], or an empty or oversized chunk.
    ///
    /// # Panics
    /// Never: a chunk has at least one token and fits `u32`.
    pub fn prefill_with(
        &self,
        state: &mut State,
        tokens: &[u32],
        pin: Option<&[Vec<Vec<usize>>]>,
    ) -> Result<Prefilled> {
        let n = tokens.len();
        if n == 0 || n > N_SWA {
            return Err(Error::Format(format!("prefill chunk of {n} tokens")));
        }
        if state.pos as usize + n > state.ctx as usize {
            return Err(Error::Format("context is full".into()));
        }
        if state.ctx > self.max_ctx {
            return Err(Error::Format("state context exceeds the GPU caches".into()));
        }
        let t_step = profile::start();
        let t = profile::start();
        let (toks, histories) = self.chunk_inputs(state.history, tokens)?;
        let history = *histories.last().expect("a token");
        profile::end(Phase::Engram, t);
        let mut inner = self.lock();
        let Inner { runner, experts } = &mut *inner;
        let t = profile::start();
        if !runner.caches.holds(state) {
            runner.caches.upload(state)?;
        }
        profile::end(Phase::Holds, t);
        runner.reserve_chunk(&self.ctx, self.chunk.max(n))?;
        let pos0 = state.pos;
        match runner.prefill(&self.ctx, &self.m, &self.wts, experts, &toks, pos0, pin) {
            Ok(out) => {
                let t = profile::start();
                runner.caches.download_chunk(state, pos0, n);
                profile::end(Phase::Download, t);
                state.history = history;
                state.pos += u32::try_from(n).expect("chunk fits u32");
                let carries = (0..n - 1)
                    .map(|i| {
                        let [p0, p1, p2] = &out.pools[i];
                        Carry {
                            previous_kv: [p0.0.clone(), p1.0.clone(), p2.0.clone()],
                            previous_score: [p0.1.clone(), p1.1.clone(), p2.1.clone()],
                            selected: out.selected[i].clone(),
                            block_mask: out.block_mask[i].clone(),
                            history: histories[i],
                        }
                    })
                    .collect();
                profile::end(Phase::Step, t_step);
                Ok(Prefilled {
                    logits: out.logits,
                    routes: out.routes,
                    carries,
                })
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
        let (rows, _) = self.engram_rows(before.history, token)?;
        let embd = self.m.embedding(token)?;
        let mut inner = self.lock();
        let Inner { runner, experts } = &mut *inner;
        runner.caches.upload(after)?;
        runner.caches.invalidate();
        runner.pin_cache_rows = true;
        let out = runner.decode(
            &self.ctx,
            &self.m,
            &self.wts,
            experts,
            &embd,
            &rows,
            before.pos,
            Some(routes),
        );
        runner.pin_cache_rows = false;
        out.map(|(logits, _)| logits)
    }

    /// Every token's embedding and Engram rows, and the history after each:
    /// the hashes in order on this thread, the reads (one embedding row and
    /// 48 table rows a token) spread over a few threads.
    fn chunk_inputs(
        &self,
        history: History,
        tokens: &[u32],
    ) -> Result<(Vec<TokenIn>, Vec<History>)> {
        let m: &Model = &self.m;
        let mut h = history;
        let mut ids = Vec::with_capacity(tokens.len());
        let mut histories = Vec::with_capacity(tokens.len());
        for &token in tokens {
            if token as usize >= N_VOCAB {
                return Err(Error::Format(format!(
                    "token {token} outside the vocabulary"
                )));
            }
            let tok = i32::try_from(token).map_err(|_| Error::Format("token".into()))?;
            ids.push(engram::hash(&m.engram_layout, &mut h, &[tok], None)?);
            histories.push(h);
        }
        let read = |token: u32, ids: &[u32]| -> Result<TokenIn> {
            let [ids0, ids1] = engram::split_layers(ids);
            Ok(TokenIn {
                embd: m.embedding(token)?,
                rows: [
                    engram::read_token_rows(&m.engram_tables[0], ids0)?,
                    engram::read_token_rows(&m.engram_tables[1], ids1)?,
                ],
            })
        };
        let per = tokens.len().div_ceil(READ_THREADS).max(1);
        let toks = std::thread::scope(|scope| {
            let handles: Vec<_> = tokens
                .chunks(per)
                .zip(ids.chunks(per))
                .map(|(ts, is)| {
                    scope.spawn(move || {
                        ts.iter()
                            .zip(is)
                            .map(|(&t, i)| read(t, i))
                            .collect::<Result<Vec<_>>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("Engram read thread"))
                .collect::<Result<Vec<_>>>()
        })?;
        Ok((toks.into_iter().flatten().collect(), histories))
    }

    /// The token's Engram table rows after `history`, and the history
    /// after it.
    fn engram_rows(&self, history: History, token: u32) -> Result<([Vec<f32>; 2], History)> {
        if token as usize >= N_VOCAB {
            return Err(Error::Format(format!(
                "token {token} outside the vocabulary"
            )));
        }
        let m: &Model = &self.m;
        let mut next_history = history;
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
}

impl<M: Deref<Target = Model>> Stepper for GpuStepper<M> {
    fn step(&self, state: &mut State, token: u32) -> Result<Vec<f32>> {
        self.step_with(state, token, None).map(|(logits, _)| logits)
    }

    fn history(&self, tokens: &[u32]) -> Result<History> {
        History::after(&self.m.engram_layout, tokens)
    }

    fn chunk(&self) -> usize {
        self.chunk
    }

    fn step_many(&self, state: &mut State, tokens: &[u32]) -> Result<(Vec<f32>, Vec<Carry>)> {
        self.prefill_with(state, tokens, None)
            .map(|p| (p.logits, p.carries))
    }
}

/// An engine owns its stepper behind `Arc<dyn Stepper + Send + Sync>`.
const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<GpuStepper<Arc<Model>>>();
};
