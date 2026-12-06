// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! A decode session: the graph [`State`], the tokens it has consumed and the
//! logits of the last one, with what plank's `Engine` needs from it: prefix
//! reuse ([`Session::common_prefix`], [`Session::sync`]), exact rewinding
//! ([`Session::truncate`]) and snapshots in the C's session payload layout
//! ([`Session::snapshot`], [`Session::restore`]), so a `.kv_raw` blob the C
//! wrote restores here and the other way round.
//!
//! # Payload layout (`ds41_save_payload`, ds4.c)
//!
//! Little-endian throughout. Thirteen `u32` header words: magic `"DSV4"`,
//! version 2, ctx, 1, 128, 128, ctx + 1, pos, 40, 512, 128, the vocabulary
//! size, and the V4.1 tag `0x413431`. Then the `pos` tokens as `u32`, the
//! logits of the last position as `N_VOCAB` `f32`, then the state spans, all
//! `f32`: for each of the 40 layers the first `min(pos, 128)` rows of the
//! raw ring in slot order (slot `p % 128` holds position `p`); then for each
//! owner group the `pos / ratio` compressed rows (512 wide) and indexer keys
//! (128 wide), ratio 2 for groups 0-2 and 1 for group 3; and for groups 0-2,
//! only when `pos` is odd, the pending pool input of the last even position
//! (`previous_kv`, `previous_score`, 512 each). The indexer selection and the
//! layer-20 block mask are not stored: each index-source layer rebuilds them
//! on the next token. The Engram history is not stored either: the loader
//! rebuilds it from the last three tokens.
//!
//! # Rewinding
//!
//! The compressor and the raw ring cannot be rolled back by shortening
//! arrays: a step overwrites ring slot `pos % 128` and, at even positions,
//! the pending pool input. The C therefore drops its checkpoint on any
//! rewind and re-prefills from token zero. This session keeps an undo
//! journal instead: before each step it saves what the step overwrites (one
//! ring row per layer, the pool inputs, the selection, the block mask and
//! the history), so undoing a step restores the state bit for bit, and the
//! append-only caches are cut back to their length at the earlier position.
//! [`Session::truncate`] to `n` undoes down to `n - 1` and re-decodes token
//! `n - 1`, because the logits of a position are not kept; when the journal
//! does not reach that far back (it holds [`DEFAULT_UNDO_STEPS`] steps by
//! default, about 92 KiB each), it re-prefills from zero. Both paths give
//! the state a fresh prefill would, because a step is a deterministic
//! function of the state and the token.
//!
//! # Batched steps
//!
//! A stepper with a batched path ([`Stepper::chunk`] above 1, the Metal
//! one) takes [`Session::append`]'s tokens a chunk at a time through
//! [`Stepper::step_many`], which must leave exactly the state the same
//! tokens stepped one by one would. The journal still gets one entry per
//! token: the ring rows a chunk of at most one raw window overwrites are the
//! state's before the chunk, and the stepper reports the rest of each
//! token's state ([`Carry`]). So a rewind into or across a batched chunk
//! is as exact as after single steps.

use std::collections::VecDeque;

use crate::engram::History;
use crate::forward::{self, State};
use crate::model::Model;
use crate::model::shape::{HEAD_DIM, N_INDEXER_HEAD_DIM, N_LAYER, N_SWA, N_VOCAB};
use crate::{Error, Result};

/// `DS4_SESSION_PAYLOAD_MAGIC`: `"DSV4"` read as a little-endian `u32`.
pub const PAYLOAD_MAGIC: u32 = 0x3456_5344;
/// `DS4_SESSION_PAYLOAD_VERSION`.
pub const PAYLOAD_VERSION: u32 = 2;
/// Header words of a payload (`DS4_SESSION_PAYLOAD_U32_FIELDS`).
pub const PAYLOAD_HEADER_WORDS: usize = 13;
/// The last header word of a V4.1 payload.
pub const PAYLOAD_V41_TAG: u32 = 0x0041_3431;
/// Largest context a payload may name (`ds41_load_payload`).
const PAYLOAD_MAX_CTX: u32 = 1 << 20;
/// The vocabulary size as a header word.
const VOCAB_WORD: u32 = 129_280;
const _: () = assert!(VOCAB_WORD as usize == N_VOCAB);
/// Steps the undo journal keeps unless told otherwise.
pub const DEFAULT_UNDO_STEPS: usize = 128;

/// Owner groups of the compressed caches.
const GROUPS: usize = 4;
/// Groups whose ratio-2 pooling keeps a pending even-position input.
pub const POOLED_GROUPS: usize = 3;

/// The compression ratio of owner group `g`.
fn group_ratio(g: usize) -> usize {
    if g < POOLED_GROUPS { 2 } else { 1 }
}

/// What a session needs from a model: one decode step and the Engram
/// history a token prefix leaves. [`Model`] is the real one; tests and
/// comparison harnesses supply others.
pub trait Stepper {
    /// Decodes `token` at `state.pos()`, returning the next-token logits.
    ///
    /// # Errors
    /// Whatever the step reports; the session then undoes the step.
    fn step(&self, state: &mut State, token: u32) -> Result<Vec<f32>>;

    /// The Engram history after `tokens` (see [`History::after`]).
    ///
    /// # Errors
    /// A token the model cannot map.
    fn history(&self, tokens: &[u32]) -> Result<History>;

    /// The most tokens one [`Stepper::step_many`] call takes. 1, the
    /// default, means the stepper has no batched path and the session
    /// steps token by token.
    fn chunk(&self) -> usize {
        1
    }

    /// Decodes `tokens` (2 to [`Stepper::chunk`] of them, never more than
    /// one raw window) from `state.pos()` exactly as that many
    /// [`Stepper::step`] calls would, returning the logits after the last
    /// token and, for every token but the last, the [`Carry`] it left, so
    /// the session can journal each token. On error the state must be
    /// unchanged.
    ///
    /// # Errors
    /// Whatever the steps report; the default has no batched path.
    fn step_many(&self, _state: &mut State, _tokens: &[u32]) -> Result<(Vec<f32>, Vec<Carry>)> {
        Err(Error::Unsupported("batched steps".into()))
    }
}

/// The state a token of a [`Stepper::step_many`] call left that the undo
/// journal needs and the session cannot see from the state at the chunk's
/// ends: the pending pool inputs of the ratio-2 groups, the selection, the
/// block mask and the Engram history after the token. (The ring rows a
/// chunk of at most one raw window overwrites are the state's before it.)
#[derive(Debug, Clone, PartialEq)]
pub struct Carry {
    pub previous_kv: [Vec<f32>; POOLED_GROUPS],
    pub previous_score: [Vec<f32>; POOLED_GROUPS],
    pub selected: Vec<usize>,
    pub block_mask: Vec<f32>,
    pub history: History,
}

impl Stepper for Model {
    fn step(&self, state: &mut State, token: u32) -> Result<Vec<f32>> {
        forward::step(self, state, token)
    }

    fn history(&self, tokens: &[u32]) -> Result<History> {
        History::after(&self.engram_layout, tokens)
    }
}

/// What one step overwrote, so it can be undone exactly.
#[derive(Debug, Clone)]
struct Undo {
    /// Ring slot `pos % N_SWA` of every layer before the step.
    rows: Vec<f32>,
    previous_kv: [Vec<f32>; POOLED_GROUPS],
    previous_score: [Vec<f32>; POOLED_GROUPS],
    selected: Vec<usize>,
    block_mask: Vec<f32>,
    history: History,
}

/// How [`Session::truncate`] or [`Session::sync`] reached its prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rewind {
    /// Nothing was dropped.
    None,
    /// Steps were undone through the journal, then `replayed` tokens
    /// decoded.
    Undone { undone: usize, replayed: usize },
    /// The journal did not reach back far enough: the state was reset and
    /// `replayed` tokens decoded from zero.
    Reprefilled { replayed: usize },
}

/// A decode session over one [`State`].
#[derive(Debug, Clone)]
pub struct Session {
    state: State,
    tokens: Vec<u32>,
    /// Logits after the last token; empty at position 0.
    logits: Vec<f32>,
    /// One entry per step, oldest first; the last entry undoes the last
    /// token.
    undo: VecDeque<Undo>,
    undo_steps: usize,
}

impl Session {
    /// An empty session for up to `ctx` tokens.
    #[must_use]
    pub fn new(ctx: u32) -> Self {
        Self {
            state: State::new(ctx),
            tokens: Vec::new(),
            logits: Vec::new(),
            undo: VecDeque::new(),
            undo_steps: DEFAULT_UNDO_STEPS,
        }
    }

    /// Keeps at most `steps` undo entries (0 disables the journal, so every
    /// rewind re-prefills).
    #[must_use]
    pub fn with_undo_steps(mut self, steps: usize) -> Self {
        self.undo_steps = steps;
        while self.undo.len() > steps {
            self.undo.pop_front();
        }
        self
    }

    /// Tokens consumed so far.
    #[must_use]
    pub fn pos(&self) -> usize {
        self.tokens.len()
    }

    /// The context size.
    #[must_use]
    pub fn ctx(&self) -> u32 {
        self.state.ctx
    }

    /// The tokens consumed so far.
    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// The next-token logits after the last token, `None` when empty.
    #[must_use]
    pub fn logits(&self) -> Option<&[f32]> {
        (!self.logits.is_empty()).then_some(&self.logits[..])
    }

    /// The graph state.
    #[must_use]
    pub fn state(&self) -> &State {
        &self.state
    }

    /// How many steps back the journal can undo.
    #[must_use]
    pub fn undo_depth(&self) -> usize {
        self.undo.len()
    }

    /// Drops everything.
    pub fn reset(&mut self) {
        self.state = State::new(self.state.ctx);
        self.tokens.clear();
        self.logits.clear();
        self.undo.clear();
    }

    /// The length of the longest common prefix of the session's tokens and
    /// `tokens` (`ds4_session_common_prefix`).
    #[must_use]
    pub fn common_prefix(&self, tokens: &[u32]) -> usize {
        self.tokens
            .iter()
            .zip(tokens)
            .take_while(|(a, b)| a == b)
            .count()
    }

    /// Decodes `tokens` after the current ones.
    ///
    /// # Errors
    /// A full context, or whatever a step reports. A failed step is undone,
    /// so the session stays at the last token that went in.
    pub fn append(&mut self, model: &dyn Stepper, tokens: &[u32]) -> Result<()> {
        let chunk = model.chunk().min(N_SWA);
        if chunk <= 1 {
            for &t in tokens {
                self.step(model, t)?;
            }
            return Ok(());
        }
        for part in tokens.chunks(chunk) {
            self.step_chunk(model, part)?;
        }
        Ok(())
    }

    /// Decodes `part` (at most one raw window) through
    /// [`Stepper::step_many`], journaling every token as [`Session::step`]
    /// would. A single token, or a chunk that does not fit the context,
    /// goes token by token.
    fn step_chunk(&mut self, model: &dyn Stepper, part: &[u32]) -> Result<()> {
        let pos = self.pos();
        if part.len() < 2 || pos + part.len() > self.state.ctx as usize {
            for &t in part {
                self.step(model, t)?;
            }
            return Ok(());
        }
        let first = self.capture_undo();
        // The ring rows each token overwrites are the state's before the
        // chunk: a chunk of at most N_SWA tokens writes distinct slots.
        let rows: Vec<Vec<f32>> = (1..part.len())
            .map(|i| {
                let slot = (pos + i) % N_SWA;
                let mut rows = Vec::with_capacity(N_LAYER * HEAD_DIM);
                for w in &self.state.window {
                    rows.extend_from_slice(&w[slot * HEAD_DIM..(slot + 1) * HEAD_DIM]);
                }
                rows
            })
            .collect();
        let (logits, carries) = model.step_many(&mut self.state, part)?;
        if carries.len() + 1 != part.len() {
            return Err(Error::Format(
                "a batched step left the wrong carries".into(),
            ));
        }
        self.tokens.extend_from_slice(part);
        self.logits = logits;
        if self.undo_steps > 0 {
            let entries =
                std::iter::once(first).chain(rows.into_iter().zip(carries).map(|(rows, c)| Undo {
                    rows,
                    previous_kv: c.previous_kv,
                    previous_score: c.previous_score,
                    selected: c.selected,
                    block_mask: c.block_mask,
                    history: c.history,
                }));
            for entry in entries {
                if self.undo.len() == self.undo_steps {
                    self.undo.pop_front();
                }
                self.undo.push_back(entry);
            }
        }
        Ok(())
    }

    fn step(&mut self, model: &dyn Stepper, token: u32) -> Result<()> {
        if self.state.pos >= self.state.ctx {
            return Err(Error::Format("context is full".into()));
        }
        let entry = self.capture_undo();
        match model.step(&mut self.state, token) {
            Ok(logits) => {
                self.tokens.push(token);
                self.logits = logits;
                if self.undo_steps > 0 {
                    if self.undo.len() == self.undo_steps {
                        self.undo.pop_front();
                    }
                    self.undo.push_back(entry);
                }
                Ok(())
            }
            Err(e) => {
                self.apply_undo(&entry, self.tokens.len());
                Err(e)
            }
        }
    }

    fn capture_undo(&self) -> Undo {
        let s = &self.state;
        let slot = s.pos as usize % N_SWA;
        let mut rows = Vec::with_capacity(N_LAYER * HEAD_DIM);
        for w in &s.window {
            rows.extend_from_slice(&w[slot * HEAD_DIM..(slot + 1) * HEAD_DIM]);
        }
        Undo {
            rows,
            previous_kv: std::array::from_fn(|g| s.previous_kv[g].clone()),
            previous_score: std::array::from_fn(|g| s.previous_score[g].clone()),
            selected: s.selected.clone(),
            block_mask: s.block_mask.clone(),
            history: s.history,
        }
    }

    /// Puts the state back to position `pos` from the entry captured before
    /// the step at `pos`. Does not touch tokens or logits.
    fn apply_undo(&mut self, u: &Undo, pos: usize) {
        let s = &mut self.state;
        let slot = pos % N_SWA;
        for (w, row) in s.window.iter_mut().zip(u.rows.as_chunks::<HEAD_DIM>().0) {
            w[slot * HEAD_DIM..(slot + 1) * HEAD_DIM].copy_from_slice(row);
        }
        for g in 0..POOLED_GROUPS {
            s.previous_kv[g].clone_from(&u.previous_kv[g]);
            s.previous_score[g].clone_from(&u.previous_score[g]);
        }
        for g in 0..GROUPS {
            let rows = pos / group_ratio(g);
            s.compressed[g].truncate(rows * HEAD_DIM);
            s.index_cache[g].truncate(rows * N_INDEXER_HEAD_DIM);
        }
        s.selected.clone_from(&u.selected);
        s.block_mask.clone_from(&u.block_mask);
        s.history = u.history;
        s.pos = u32::try_from(pos).expect("position fits u32");
    }

    /// Moves the state back to position `k` without decoding: through the
    /// journal when it reaches, else to zero. Returns the position reached
    /// and the number of steps undone. Logits are left stale: the caller
    /// decodes at least one token next.
    fn rewind_state(&mut self, k: usize) -> (usize, usize) {
        let pos = self.pos();
        if k >= pos {
            return (pos, 0);
        }
        if pos - k <= self.undo.len() {
            for p in (k..pos).rev() {
                let entry = self.undo.pop_back().expect("journal reaches");
                self.apply_undo(&entry, p);
            }
            self.tokens.truncate(k);
            return (k, pos - k);
        }
        self.reset();
        (0, 0)
    }

    /// Drops every token past the first `n`, leaving the state and the
    /// logits exactly as a fresh prefill of those `n` tokens would.
    ///
    /// # Errors
    /// Whatever re-decoding reports.
    pub fn truncate(&mut self, model: &dyn Stepper, n: usize) -> Result<Rewind> {
        if n >= self.pos() {
            return Ok(Rewind::None);
        }
        if n == 0 {
            self.reset();
            return Ok(Rewind::Reprefilled { replayed: 0 });
        }
        let kept = self.tokens[..n].to_vec();
        let (reached, undone) = self.rewind_state(n - 1);
        self.append(model, &kept[reached..])?;
        Ok(Self::rewind_kind(reached, undone, n))
    }

    fn rewind_kind(reached: usize, undone: usize, n: usize) -> Rewind {
        if undone > 0 {
            Rewind::Undone {
                undone,
                replayed: n - reached,
            }
        } else {
            Rewind::Reprefilled { replayed: n }
        }
    }

    /// Makes the session hold exactly `tokens` (`ds4_session_sync`), reusing
    /// the common prefix and decoding the rest.
    ///
    /// # Errors
    /// Whatever decoding reports.
    pub fn sync(&mut self, model: &dyn Stepper, tokens: &[u32]) -> Result<Rewind> {
        let common = self.common_prefix(tokens);
        if tokens.is_empty() {
            let had = self.pos();
            self.reset();
            return Ok(if had == 0 {
                Rewind::None
            } else {
                Rewind::Reprefilled { replayed: 0 }
            });
        }
        if common == self.pos() {
            self.append(model, &tokens[common..])?;
            return Ok(Rewind::None);
        }
        // Keep a token to re-decode when nothing new follows the prefix:
        // the logits of the prefix's last position are not stored.
        let target = if common < tokens.len() {
            common
        } else {
            common - 1
        };
        let (reached, undone) = self.rewind_state(target);
        self.append(model, &tokens[reached..])?;
        Ok(if undone > 0 {
            Rewind::Undone {
                undone,
                replayed: tokens.len() - reached,
            }
        } else {
            Rewind::Reprefilled {
                replayed: tokens.len(),
            }
        })
    }

    /// The payload body size for `pos` tokens: everything after the header.
    fn body_bytes(pos: usize) -> usize {
        let mut floats = pos + N_VOCAB;
        floats += N_LAYER * pos.min(N_SWA) * HEAD_DIM;
        for g in 0..GROUPS {
            let rows = pos / group_ratio(g);
            floats += rows * (HEAD_DIM + N_INDEXER_HEAD_DIM);
            if g < POOLED_GROUPS && pos % 2 == 1 {
                floats += 2 * HEAD_DIM;
            }
        }
        floats * 4
    }

    /// The session in the C's payload layout (`ds41_save_payload`).
    ///
    /// # Errors
    /// [`Error::Format`] for an empty session, which the C has no checkpoint
    /// for either.
    pub fn snapshot(&self) -> Result<Vec<u8>> {
        let pos = self.pos();
        if pos == 0 || self.logits.len() != N_VOCAB {
            return Err(Error::Format("session has no checkpoint to save".into()));
        }
        let s = &self.state;
        let mut out = Vec::with_capacity(PAYLOAD_HEADER_WORDS * 4 + Self::body_bytes(pos));
        let header = [
            PAYLOAD_MAGIC,
            PAYLOAD_VERSION,
            s.ctx,
            1,
            128,
            128,
            s.ctx + 1,
            s.pos,
            40,
            512,
            128,
            VOCAB_WORD,
            PAYLOAD_V41_TAG,
        ];
        for w in header.iter().chain(&self.tokens) {
            out.extend_from_slice(&w.to_le_bytes());
        }
        let put = |out: &mut Vec<u8>, xs: &[f32]| {
            for x in xs {
                out.extend_from_slice(&x.to_le_bytes());
            }
        };
        put(&mut out, &self.logits);
        let raw = pos.min(N_SWA) * HEAD_DIM;
        for w in &s.window {
            put(&mut out, &w[..raw]);
        }
        for g in 0..GROUPS {
            let rows = pos / group_ratio(g);
            put(&mut out, &s.compressed[g][..rows * HEAD_DIM]);
            put(&mut out, &s.index_cache[g][..rows * N_INDEXER_HEAD_DIM]);
            if g < POOLED_GROUPS && pos % 2 == 1 {
                put(&mut out, &s.previous_kv[g]);
                put(&mut out, &s.previous_score[g]);
            }
        }
        debug_assert_eq!(out.len(), PAYLOAD_HEADER_WORDS * 4 + Self::body_bytes(pos));
        Ok(out)
    }

    /// Replaces the session with a payload from [`Session::snapshot`] or the
    /// C (`ds41_load_payload`), checking it the way the C does: the header
    /// words, a position of at least 1 below both this session's context
    /// and the payload's, the exact size, and every token inside the
    /// vocabulary. The payload's context may differ from this session's.
    /// The undo journal starts empty.
    ///
    /// # Errors
    /// [`Error::Format`] for a payload the C would refuse, or a token the
    /// model's Engram map cannot take. The session is unchanged on error.
    pub fn restore(&mut self, model: &dyn Stepper, blob: &[u8]) -> Result<()> {
        let bad = |what: &str| Err(Error::Format(format!("session payload: {what}")));
        let short = || Error::Format("session payload: truncated".into());
        let mut r = Reader { blob, at: 0 };
        let mut h = [0u32; PAYLOAD_HEADER_WORDS];
        for w in &mut h {
            *w = r.u32().ok_or_else(short)?;
        }
        if h[0] != PAYLOAD_MAGIC || h[1] != PAYLOAD_VERSION {
            return bad("unsupported version");
        }
        let pos = h[7];
        let vocab = VOCAB_WORD;
        if pos == 0
            || pos >= self.state.ctx
            || pos >= h[2]
            || h[2] > PAYLOAD_MAX_CTX
            || h[3] != 1
            || h[4] != 128
            || h[5] != 128
            || h[6] != h[2].wrapping_add(1)
            || h[8] != 40
            || h[9] != 512
            || h[10] != 128
            || h[11] != vocab
            || h[12] != PAYLOAD_V41_TAG
        {
            return bad("invalid V4.1 snapshot dimensions");
        }
        let pos32 = pos;
        let pos = pos as usize;
        if blob.len() - r.at != Self::body_bytes(pos) {
            return bad("size does not match its position");
        }
        let mut tokens = Vec::with_capacity(pos);
        for _ in 0..pos {
            let t = r.u32().ok_or_else(short)?;
            if t >= vocab {
                return bad("token outside the vocabulary");
            }
            tokens.push(t);
        }
        let history = model.history(&tokens)?;
        let mut state = State::new(self.state.ctx);
        let logits = r.f32s(N_VOCAB).ok_or_else(short)?;
        let raw = pos.min(N_SWA) * HEAD_DIM;
        for w in &mut state.window {
            w[..raw].copy_from_slice(&r.f32s(raw).ok_or_else(short)?);
        }
        for g in 0..GROUPS {
            let rows = pos / group_ratio(g);
            state.compressed[g] = r.f32s(rows * HEAD_DIM).ok_or_else(short)?;
            state.index_cache[g] = r.f32s(rows * N_INDEXER_HEAD_DIM).ok_or_else(short)?;
            if g < POOLED_GROUPS && pos % 2 == 1 {
                state.previous_kv[g] = r.f32s(HEAD_DIM).ok_or_else(short)?;
                state.previous_score[g] = r.f32s(HEAD_DIM).ok_or_else(short)?;
            }
        }
        debug_assert_eq!(r.at, blob.len());
        state.history = history;
        state.pos = pos32;
        self.state = state;
        self.tokens = tokens;
        self.logits = logits;
        self.undo.clear();
        Ok(())
    }
}

/// A little-endian cursor over a payload.
struct Reader<'a> {
    blob: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn u32(&mut self) -> Option<u32> {
        let b = self.blob.get(self.at..)?.first_chunk::<4>()?;
        self.at += 4;
        Some(u32::from_le_bytes(*b))
    }

    fn f32s(&mut self, n: usize) -> Option<Vec<f32>> {
        let bytes = self.blob.get(self.at..self.at.checked_add(n * 4)?)?;
        self.at += n * 4;
        Some(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// A stand-in for the model that keeps the graph's cache discipline (ring
    /// slot per position, ratio-2 pooling through the pending even input,
    /// append-only compressed rows and keys, a selection and block mask
    /// rebuilt every step, the Engram history) and makes every value it
    /// writes, and the logits, depend on what it reads, so a state restored
    /// wrongly shows up downstream.
    struct Fake {
        /// Fail the step after mutating the state when this many steps have
        /// run (`usize::MAX`: never).
        fail_at: Cell<usize>,
        steps: Cell<usize>,
    }

    impl Fake {
        fn new() -> Self {
            Self {
                fail_at: Cell::new(usize::MAX),
                steps: Cell::new(0),
            }
        }
    }

    /// `x` folded below 2^16, as an exact `f32`.
    fn small(x: usize) -> f32 {
        f32::from(u16::try_from(x % 65_536).expect("below 2^16"))
    }

    fn mix(a: f32, b: f32) -> f32 {
        let v = a.mul_add(0.618, b * 0.25) + 0.001;
        v - v.floor()
    }

    fn fake_history(tokens: &[u32]) -> History {
        let mut tail = [crate::engram::DEAD; 3];
        for (slot, &t) in tail.iter_mut().zip(tokens.iter().rev()) {
            *slot = i32::try_from(t).expect("token");
        }
        History::from_tail(tail)
    }

    impl Stepper for Fake {
        fn step(&self, s: &mut State, token: u32) -> Result<Vec<f32>> {
            let pos = s.pos as usize;
            let slot = pos % N_SWA;
            let prev = (pos + N_SWA - 1) % N_SWA;
            let hist = s.history.tail();
            let seed = small(token as usize)
                .mul_add(0.001, small(hist[0].unsigned_abs() as usize) * 0.0001);
            let mut digest = seed;
            for il in 0..N_LAYER {
                for d in 0..HEAD_DIM {
                    let old = s.window[il][slot * HEAD_DIM + d];
                    let before = s.window[il][prev * HEAD_DIM + d];
                    let v = mix(mix(old, before), seed + small(il * HEAD_DIM + d) * 1e-4);
                    s.window[il][slot * HEAD_DIM + d] = v;
                }
                digest = mix(digest, s.window[il][slot * HEAD_DIM + il]);
            }
            for g in 0..GROUPS {
                let row: Vec<f32> = (0..HEAD_DIM)
                    .map(|d| mix(s.window[g * 7][slot * HEAD_DIM + d], digest))
                    .collect();
                let mut latent = row.clone();
                if group_ratio(g) == 2 {
                    if pos % 2 == 1 {
                        for (d, l) in latent.iter_mut().enumerate() {
                            *l = mix(s.previous_kv[g][d], s.previous_score[g][d] + row[d]);
                        }
                    } else {
                        s.previous_kv[g].copy_from_slice(&row);
                        for (d, sc) in s.previous_score[g].iter_mut().enumerate() {
                            *sc = mix(row[d], 0.5);
                        }
                    }
                }
                if (pos + 1).is_multiple_of(group_ratio(g)) {
                    if let Some(&last) = s.compressed[g].last() {
                        latent[0] = mix(latent[0], last);
                    }
                    s.index_cache[g]
                        .extend(latent.iter().take(N_INDEXER_HEAD_DIM).map(|&x| mix(x, 0.3)));
                    s.compressed[g].extend_from_slice(&latent);
                }
                digest = mix(digest, s.compressed[g].last().copied().unwrap_or(0.0));
            }
            // Rebuilt every step, never read across steps, as in the graph.
            s.selected = vec![pos % 7, pos % 3];
            s.block_mask = vec![digest; 1 + pos % 3];
            let n = self.steps.get();
            self.steps.set(n + 1);
            if n == self.fail_at.get() {
                return Err(Error::Format("injected failure".into()));
            }
            let mut h = s.history.tail();
            h.rotate_right(1);
            h[0] = i32::try_from(token).expect("token");
            s.history = History::from_tail(h);
            s.pos += 1;
            let mut logits = vec![0.0f32; N_VOCAB];
            let mut x = digest;
            for (i, l) in logits.iter_mut().enumerate().step_by(97) {
                x = mix(x, small(i) * 1e-6);
                *l = x;
            }
            Ok(logits)
        }

        fn history(&self, tokens: &[u32]) -> Result<History> {
            Ok(fake_history(tokens))
        }
    }

    fn tokens(n: usize, salt: u32) -> Vec<u32> {
        (0..n)
            .map(|i| (u32::try_from(i).expect("i") * 7919 + salt) % 50_000)
            .collect()
    }

    fn prefilled(m: &Fake, toks: &[u32]) -> Session {
        let mut s = Session::new(1024);
        s.append(m, toks).expect("append");
        s
    }

    #[test]
    fn common_prefix_counts_matching_tokens() {
        let m = Fake::new();
        let s = prefilled(&m, &[1, 2, 3, 4]);
        assert_eq!(s.common_prefix(&[1, 2, 3, 4]), 4);
        assert_eq!(s.common_prefix(&[1, 2, 9]), 2);
        assert_eq!(s.common_prefix(&[1, 2, 3, 4, 5]), 4);
        assert_eq!(s.common_prefix(&[7]), 0);
        assert_eq!(s.common_prefix(&[]), 0);
    }

    #[test]
    fn payload_layout_and_header() {
        let m = Fake::new();
        let s = prefilled(&m, &tokens(5, 1));
        let blob = s.snapshot().expect("snapshot");
        let floats = 5 + N_VOCAB + 40 * 5 * 512 + 3 * (2 * 640 + 1024) + 5 * 640;
        assert_eq!(blob.len(), 52 + floats * 4);
        let words: Vec<u32> = blob[..52]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        assert_eq!(
            words,
            [
                0x3456_5344,
                2,
                1024,
                1,
                128,
                128,
                1025,
                5,
                40,
                512,
                128,
                129_280,
                0x41_3431
            ]
        );
        assert_eq!(&blob[..4], b"DSV4");
        let even = prefilled(&m, &tokens(4, 1)).snapshot().expect("snapshot");
        let floats = 4 + N_VOCAB + 40 * 4 * 512 + 3 * 2 * 640 + 4 * 640;
        assert_eq!(even.len(), 52 + floats * 4);
    }

    #[test]
    fn empty_session_has_no_snapshot() {
        assert!(Session::new(16).snapshot().is_err());
    }

    /// Restoring a snapshot and continuing gives what the uninterrupted
    /// session gives, at odd and even positions and past the ring's wrap.
    #[test]
    fn snapshot_roundtrip_continues_identically() {
        let m = Fake::new();
        let all = tokens(140, 3);
        for k in [1, 4, 5, 127, 128, 129, 131] {
            let a = prefilled(&m, &all[..k]);
            let blob = a.snapshot().expect("snapshot");
            let mut b = Session::new(1024);
            b.restore(&m, &blob).expect("restore");
            assert_eq!(b.snapshot().expect("re-snapshot"), blob, "k={k}");
            assert_eq!(b.state().history, a.state().history, "k={k}");
            let mut a = a;
            a.append(&m, &all[k..k + 6]).expect("continue a");
            b.append(&m, &all[k..k + 6]).expect("continue b");
            assert_eq!(a.logits(), b.logits(), "k={k}");
            assert_eq!(a.snapshot().expect("a"), b.snapshot().expect("b"), "k={k}");
        }
    }

    #[test]
    fn restore_refuses_what_the_c_refuses() {
        let m = Fake::new();
        let good = prefilled(&m, &tokens(5, 1)).snapshot().expect("snapshot");
        let mut s = prefilled(&m, &tokens(3, 9));
        let before = s.snapshot().expect("before");
        let patch = |word: usize, v: u32| {
            let mut b = good.clone();
            b[word * 4..word * 4 + 4].copy_from_slice(&v.to_le_bytes());
            b
        };
        let cases = [
            patch(0, 0),
            patch(1, 3),
            patch(7, 0),
            patch(7, 6),
            patch(2, 5),
            patch(9, 256),
            patch(12, 0),
            patch(13, 129_280),
            good[..good.len() - 4].to_vec(),
            [good.as_slice(), &[0, 0, 0, 0]].concat(),
            good[..20].to_vec(),
        ];
        for (i, blob) in cases.iter().enumerate() {
            assert!(s.restore(&m, blob).is_err(), "case {i}");
            assert_eq!(s.snapshot().expect("unchanged"), before, "case {i}");
        }
        let mut small = Session::new(5);
        assert!(small.restore(&m, &good).is_err(), "pos must be below ctx");
        let mut other_ctx = Session::new(64);
        other_ctx.restore(&m, &good).expect("ctx may differ");
    }

    /// Truncating through the journal, past the ring's wrap and at odd and
    /// even targets, leaves the state a fresh prefill would.
    #[test]
    fn truncate_through_the_journal_is_exact() {
        let m = Fake::new();
        let all = tokens(170, 5);
        for n in [169, 160, 151, 150, 130, 129, 128, 127, 60, 1] {
            let mut s = prefilled(&m, &all);
            let fresh = prefilled(&m, &all[..n]);
            let how = s.truncate(&m, n).expect("truncate");
            let expect_undo = 170 - (n - 1) <= DEFAULT_UNDO_STEPS;
            assert_eq!(
                matches!(how, Rewind::Undone { replayed: 1, .. }),
                expect_undo,
                "n={n}: {how:?}"
            );
            assert_eq!(s.state(), fresh.state(), "n={n}");
            assert_eq!(s.logits(), fresh.logits(), "n={n}");
            assert_eq!(s.tokens(), fresh.tokens(), "n={n}");
            // The journal is still usable after a rewind.
            s.append(&m, &[11, 12, 13]).expect("append");
            let mut f = fresh;
            f.append(&m, &[11, 12, 13]).expect("append");
            assert_eq!(s.state(), f.state(), "n={n} after append");
        }
    }

    /// [`Fake`] with a batched path that steps token by token underneath
    /// and reports each token's carry, restoring the state on failure.
    struct Batched<'a>(&'a Fake, usize);

    impl Stepper for Batched<'_> {
        fn step(&self, s: &mut State, token: u32) -> Result<Vec<f32>> {
            self.0.step(s, token)
        }

        fn history(&self, tokens: &[u32]) -> Result<History> {
            self.0.history(tokens)
        }

        fn chunk(&self) -> usize {
            self.1
        }

        fn step_many(&self, s: &mut State, tokens: &[u32]) -> Result<(Vec<f32>, Vec<Carry>)> {
            let saved = s.clone();
            let mut carries = Vec::new();
            let mut logits = Vec::new();
            for (i, &t) in tokens.iter().enumerate() {
                match self.0.step(s, t) {
                    Ok(l) => logits = l,
                    Err(e) => {
                        *s = saved;
                        return Err(e);
                    }
                }
                if i + 1 < tokens.len() {
                    carries.push(Carry {
                        previous_kv: std::array::from_fn(|g| s.previous_kv[g].clone()),
                        previous_score: std::array::from_fn(|g| s.previous_score[g].clone()),
                        selected: s.selected.clone(),
                        block_mask: s.block_mask.clone(),
                        history: s.history,
                    });
                }
            }
            Ok((logits, carries))
        }
    }

    #[test]
    fn batched_appends_journal_every_token() {
        let m = Fake::new();
        let all = tokens(300, 3);
        for chunk in [2, 7, 64, 128] {
            let b = Batched(&m, chunk);
            let mut s = Session::new(1024);
            s.append(&b, &all[..1]).expect("one");
            s.append(&b, &all[1..140]).expect("chunked");
            s.append(&b, &all[140..]).expect("chunked");
            let fresh = prefilled(&m, &all);
            assert_eq!(s.state(), fresh.state(), "chunk {chunk}");
            assert_eq!(s.logits(), fresh.logits(), "chunk {chunk}");
            assert_eq!(s.undo_depth(), DEFAULT_UNDO_STEPS);
            for n in [299, 250, 200, 173] {
                let how = s.truncate(&b, n).expect("truncate");
                assert!(matches!(how, Rewind::Undone { .. }), "{how:?}");
                let fresh = prefilled(&m, &all[..n]);
                assert_eq!(s.state(), fresh.state(), "chunk {chunk} n={n}");
                assert_eq!(s.logits(), fresh.logits(), "chunk {chunk} n={n}");
            }
        }
    }

    #[test]
    fn a_failed_batched_chunk_leaves_the_session_alone() {
        let m = Fake::new();
        let all = tokens(40, 9);
        let b = Batched(&m, 16);
        let mut s = Session::new(1024);
        s.append(&b, &all[..10]).expect("append");
        let before = (
            s.state().clone(),
            s.logits().map(<[f32]>::to_vec),
            s.undo_depth(),
        );
        m.fail_at.set(m.steps.get() + 5);
        assert!(s.append(&b, &all[10..30]).is_err());
        assert_eq!(s.pos(), 10);
        assert_eq!(s.state(), &before.0);
        assert_eq!(s.logits().map(<[f32]>::to_vec), before.1);
        assert_eq!(s.undo_depth(), before.2);
    }

    #[test]
    fn truncate_past_the_journal_reprefills() {
        let m = Fake::new();
        let all = tokens(40, 7);
        let mut s = Session::new(1024).with_undo_steps(8);
        s.append(&m, &all).expect("append");
        assert_eq!(s.undo_depth(), 8);
        assert_eq!(
            s.truncate(&m, 30).expect("t"),
            Rewind::Reprefilled { replayed: 30 }
        );
        assert_eq!(s.state(), prefilled(&m, &all[..30]).state());
        assert_eq!(s.truncate(&m, 30).expect("t"), Rewind::None);
        assert_eq!(
            s.truncate(&m, 0).expect("t"),
            Rewind::Reprefilled { replayed: 0 }
        );
        assert_eq!(s.pos(), 0);
        assert!(s.logits().is_none());
    }

    #[test]
    fn sync_reuses_the_prefix() {
        let m = Fake::new();
        let a = tokens(150, 1);
        let mut b = a[..140].to_vec();
        b.extend_from_slice(&[1, 2, 3]);
        let mut s = prefilled(&m, &a);
        assert_eq!(
            s.sync(&m, &b).expect("sync"),
            Rewind::Undone {
                undone: 10,
                replayed: 3
            }
        );
        assert_eq!(s.state(), prefilled(&m, &b).state());
        // A pure prefix of the session: undo to one before, re-decode one.
        assert_eq!(
            s.sync(&m, &b[..100]).expect("sync"),
            Rewind::Undone {
                undone: 44,
                replayed: 1
            }
        );
        assert_eq!(s.logits(), prefilled(&m, &b[..100]).logits());
        // An extension: nothing undone.
        assert_eq!(s.sync(&m, &b[..120]).expect("sync"), Rewind::None);
        assert_eq!(s.state(), prefilled(&m, &b[..120]).state());
        // Nothing in common.
        assert_eq!(
            s.sync(&m, &[9, 9]).expect("sync"),
            Rewind::Reprefilled { replayed: 2 }
        );
        assert_eq!(s.state(), prefilled(&m, &[9, 9]).state());
        assert_eq!(
            s.sync(&m, &[]).expect("sync"),
            Rewind::Reprefilled { replayed: 0 }
        );
        assert_eq!(s.pos(), 0);
    }

    #[test]
    fn a_failed_step_is_undone() {
        let m = Fake::new();
        let all = tokens(9, 2);
        let mut s = prefilled(&m, &all[..8]);
        let before = s.clone();
        m.fail_at.set(m.steps.get());
        assert!(s.append(&m, &all[8..]).is_err());
        assert_eq!(s.state(), before.state());
        assert_eq!(s.tokens(), before.tokens());
        assert_eq!(s.undo_depth(), before.undo_depth());
    }

    #[test]
    fn full_context_is_refused() {
        let m = Fake::new();
        let mut s = Session::new(3);
        s.append(&m, &[1, 2, 3]).expect("fits");
        assert!(s.append(&m, &[4]).is_err());
        assert_eq!(s.pos(), 3);
    }
}
