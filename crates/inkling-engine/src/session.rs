//! A sequence over a backend: prefill, decode and exact truncation.
//!
//! KV truncates exactly, conv history does not: the state at position `p`
//! needs the raw conv inputs of the `conv_len - 1` positions before it, deep
//! hidden states that cannot be recomputed without everything before them.
//! So every slot's conv history is snapshotted at each multiple of
//! [`CHECKPOINT_EVERY`], and `truncate(p)` restores the checkpoint at or
//! before `p` and re-prefills the tokens after it: at most 63, or 64 when
//! `p` is itself a positive multiple of 64, since the logits of token
//! `p - 1` must come back too. On the real model one checkpoint is
//! 3,833,856 bytes of f32.
//!
//! [`Session::verify`] runs up to [`VERIFY_MAX`] tokens through
//! [`Backend::verify`] (the Metal backend's block graph) and commits them; a
//! speculative caller keeps an accepted prefix by truncating back to it.

use std::collections::BTreeMap;

use crate::config::InklingConfig;
use crate::refmodel::{RefModel, Want};
use crate::state::{ConvSnapshot, State};
use crate::{Result, err};

/// Positions between conv checkpoints.
pub const CHECKPOINT_EVERY: usize = 64;

/// The most tokens one verify checks: the decode graph's block size
/// (`DecodeGraph::max_block` on the Metal backend).
pub const VERIFY_MAX: usize = 8;

/// Where the forward pass runs: the scalar reference or Metal.
pub trait Backend {
    fn config(&self) -> &InklingConfig;
    /// Positions the backend's state holds.
    fn pos(&self) -> usize;
    /// The most positions it can hold.
    fn cap(&self) -> usize;
    /// Runs `tokens` at positions `pos() ..` and returns the last token's
    /// logits (`vocab` wide, after the softcap).
    ///
    /// # Errors
    /// Any failure; the state may then hold partial work past `pos()`, which
    /// a [`Session`] discards by restoring a snapshot.
    fn forward(&mut self, tokens: &[i32]) -> Result<Vec<f32>>;
    /// Every slot's conv history at `pos()`.
    ///
    /// # Errors
    /// A device read failure.
    fn snapshot(&self) -> Result<ConvSnapshot>;
    /// Back to `snap.pos`: KV past it dropped, conv history replaced.
    ///
    /// Need not be atomic: a failure may leave the state anywhere between
    /// where it was and `snap`. A [`Session`] whose restore fails is broken
    /// for good and refuses every further call.
    ///
    /// # Errors
    /// A snapshot past `pos()` or of another shape, or a device failure.
    fn restore(&mut self, snap: &ConvSnapshot) -> Result<()>;
    /// Whether a one-token [`Self::forward`] that fails leaves the state
    /// exactly as it was (position and conv history; K/V rows past `pos()`
    /// do not count). A [`Session`] then skips the undo snapshot before a
    /// single-token step that ends off a checkpoint, which on a device
    /// backend is a readback of every slot's conv history per token.
    /// Claim it only when every error path of such a call guarantees it.
    fn one_token_forward_is_atomic(&self) -> bool {
        false
    }
    /// Runs `tokens` (1 ..= [`VERIFY_MAX`] of them) at positions `pos() ..`
    /// as one batched pass and returns every token's logits (`vocab` wide,
    /// after the softcap). The default runs one [`Self::forward`] per token.
    ///
    /// # Errors
    /// As [`Self::forward`].
    fn verify(&mut self, tokens: &[i32]) -> Result<Vec<Vec<f32>>> {
        tokens
            .iter()
            .map(|t| self.forward(std::slice::from_ref(t)))
            .collect()
    }
    /// Whether a [`Self::verify`] that fails leaves the state exactly as it
    /// was (position and conv history; K/V rows past `pos()` do not count),
    /// so a [`Session`] can skip the undo snapshot of a block that reaches
    /// no checkpoint. Claim it only when every error path guarantees it.
    fn verify_is_atomic(&self) -> bool {
        false
    }
    /// The most tokens the backend takes per [`Self::forward_checkpointed`]
    /// call, a multiple of [`CHECKPOINT_EVERY`]. The default is one
    /// checkpoint interval.
    fn prefill_chunk(&self) -> usize {
        CHECKPOINT_EVERY
    }
    /// Runs `tokens` at positions `pos() ..` and returns the last token's
    /// logits and the conv snapshot at every multiple of
    /// [`CHECKPOINT_EVERY`] in `pos() + 1 ..= pos() + tokens.len()`, in
    /// order. The default splits the tokens at those multiples and
    /// snapshots after each part.
    ///
    /// # Errors
    /// As [`Self::forward`] and [`Self::snapshot`]; the state may then hold
    /// partial work past `pos()`.
    fn forward_checkpointed(&mut self, tokens: &[i32]) -> Result<(Vec<f32>, Vec<ConvSnapshot>)> {
        let mut snaps = Vec::new();
        let mut last = Vec::new();
        let mut i = 0;
        while i < tokens.len() {
            let pos = self.pos();
            let n = ((pos / CHECKPOINT_EVERY + 1) * CHECKPOINT_EVERY - pos).min(tokens.len() - i);
            last = self.forward(&tokens[i..i + n])?;
            if self.pos().is_multiple_of(CHECKPOINT_EVERY) {
                snaps.push(self.snapshot()?);
            }
            i += n;
        }
        Ok((last, snaps))
    }
}

/// How a failed [`Session::prefill`] or [`Session::verify`] gets back to where it started.
enum Undo {
    /// The checkpoint at the start position.
    Checkpoint,
    /// A snapshot taken before the call.
    Snapshot(ConvSnapshot),
    /// Nothing to undo: one atomic backend call is the only fallible step
    /// (no checkpoint follows it).
    Atomic,
}

/// One sequence: its tokens, conv checkpoints and last logits.
#[derive(Debug)]
pub struct Session<B: Backend> {
    backend: B,
    tokens: Vec<i32>,
    /// One conv snapshot at every multiple of [`CHECKPOINT_EVERY`] up to
    /// `tokens.len()`, keyed by its position.
    checkpoints: BTreeMap<usize, ConvSnapshot>,
    logits: Option<Vec<f32>>,
    /// Set when a [`Backend::restore`] failed: the backend's state then no
    /// longer matches `tokens`, and every later call is refused with this.
    broken: Option<String>,
}

impl<B: Backend> Session<B> {
    /// A session over an empty backend, with the position-0 checkpoint.
    ///
    /// # Errors
    /// A backend that already holds positions, or a snapshot failure.
    pub fn new(backend: B) -> Result<Self> {
        if backend.pos() != 0 {
            return Err(err("a session starts on an empty backend"));
        }
        let mut checkpoints = BTreeMap::new();
        checkpoints.insert(0, backend.snapshot()?);
        Ok(Self {
            backend,
            tokens: Vec::new(),
            checkpoints,
            logits: None,
            broken: None,
        })
    }

    /// Why the session refuses further calls: a backend restore failed,
    /// leaving the backend's state unknown. `None` while it is usable. A
    /// broken session's [`Self::pos`] and [`Self::tokens`] are the sequence
    /// the failed call was to leave (the target of `truncate(p)`, or the
    /// tokens before a failed `prefill` or `verify`, or the tokens before a
    /// snapshot restore that failed part way), never the backend's state:
    /// feed them to a new session to carry on.
    #[must_use]
    pub fn broken(&self) -> Option<&str> {
        self.broken.as_deref()
    }

    fn usable(&self) -> Result<()> {
        match &self.broken {
            Some(why) => Err(err(format!(
                "the session is broken ({why}); drop it and start a new one"
            ))),
            None => Ok(()),
        }
    }

    /// Records that a restore failed (the backend's state is unknown from
    /// here on) and returns the error to report.
    fn poison(&mut self, msg: String) -> crate::Error {
        self.logits = None;
        self.broken = Some(msg.clone());
        err(msg)
    }

    #[must_use]
    pub fn pos(&self) -> usize {
        self.tokens.len()
    }

    #[must_use]
    pub fn tokens(&self) -> &[i32] {
        &self.tokens
    }

    /// The last fed token's logits; `None` before any token and right after
    /// `truncate(0)`.
    #[must_use]
    pub fn logits(&self) -> Option<&[f32]> {
        self.logits.as_deref()
    }

    #[must_use]
    pub fn backend(&self) -> &B {
        &self.backend
    }

    #[must_use]
    pub fn checkpoint_positions(&self) -> Vec<usize> {
        self.checkpoints.keys().copied().collect()
    }

    #[cfg(all(feature = "candle", target_os = "macos"))]
    pub(crate) fn checkpoints(&self) -> &BTreeMap<usize, ConvSnapshot> {
        &self.checkpoints
    }

    #[cfg(all(feature = "candle", target_os = "macos"))]
    pub(crate) fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Replaces the bookkeeping after the backend was loaded with the state
    /// of `tokens` (the snapshot reader).
    #[cfg(all(feature = "candle", target_os = "macos"))]
    pub(crate) fn replace(
        &mut self,
        tokens: Vec<i32>,
        checkpoints: BTreeMap<usize, ConvSnapshot>,
        logits: Option<Vec<f32>>,
    ) {
        self.tokens = tokens;
        self.checkpoints = checkpoints;
        self.logits = logits;
    }

    /// [`Self::poison`] for the snapshot reader.
    #[cfg(all(feature = "candle", target_os = "macos"))]
    pub(crate) fn mark_broken(&mut self, msg: String) -> crate::Error {
        self.poison(msg)
    }

    fn check(&self, tokens: &[i32]) -> Result<()> {
        if tokens.is_empty() {
            return Err(err("no tokens to feed"));
        }
        if self
            .pos()
            .checked_add(tokens.len())
            .is_none_or(|end| end > self.backend.cap())
        {
            return Err(crate::state::context_exceeded(
                tokens.len(),
                self.pos(),
                self.backend.cap(),
            ));
        }
        let vocab = self.backend.config().vocab_padded;
        if let Some(t) = tokens
            .iter()
            .find(|t| usize::try_from(**t).map_or(true, |t| t >= vocab))
        {
            return Err(err(format!("token {t} is outside the vocabulary")));
        }
        Ok(())
    }

    /// Feeds `tokens` in forward calls of up to the backend's
    /// [`Backend::prefill_chunk`] tokens (one checkpoint interval by
    /// default, so every multiple of 64 then ends a call; a larger chunk
    /// takes the checkpoints it crosses from inside the call). Every
    /// multiple of 64 gets a checkpoint either way. Returns the last
    /// token's logits.
    ///
    /// # Errors
    /// No tokens, a token outside the vocabulary, more tokens than the
    /// context holds (all checked before any work), or a backend failure,
    /// after which the session is as it was before the call: the conv
    /// history at the start is snapshotted first (or is the checkpoint
    /// there) and restored, and no forward call runs on the error path; a
    /// single token on a backend whose one-token forward is atomic (see
    /// [`Backend::one_token_forward_is_atomic`]) and that reaches no
    /// checkpoint needs neither, as its failure changed nothing. If
    /// that restore fails too, both errors are reported and the session is
    /// broken (see [`Self::broken`]): every later call is refused.
    pub fn prefill(&mut self, tokens: &[i32]) -> Result<&[f32]> {
        self.usable()?;
        self.check(tokens)?;
        let start = self.pos();
        // off a boundary the undo costs one conv copy (3.8 MB on the real
        // model), unless the backend guarantees a failed single token
        // changes nothing and no checkpoint snapshot follows that token
        let atomic = tokens.len() == 1
            && !(start + 1).is_multiple_of(CHECKPOINT_EVERY)
            && self.backend.one_token_forward_is_atomic();
        let logits = self.guarded(start, atomic, |s| s.feed(tokens))?;
        Ok(self.logits.insert(logits))
    }

    /// Feeds up to [`VERIFY_MAX`] tokens as one batched pass and returns
    /// every token's logits: entry `i` is what [`Self::decode_step`] returns
    /// for `tokens[i]` after `tokens[..i]`, as far as the backend's block
    /// pass agrees with its one-token pass (the scalar reference and the
    /// tiny Metal models bit for bit; real models within the verify gate
    /// (Task 13), not claimed bit-identical here). The tokens are committed, K/V and
    /// conv state included; to keep only an accepted prefix of `a` tokens,
    /// call `truncate(pos_before + a)`, which restores a conv checkpoint and
    /// replays as any truncation does. A block that reaches a multiple of 64
    /// is split there so the checkpoint is taken.
    ///
    /// # Errors
    /// More than [`VERIFY_MAX`] tokens, or any error of [`Self::prefill`],
    /// with its guarantee: after a failure the session is as it was before
    /// the call, or broken (see [`Self::broken`]) if undoing failed too.
    pub fn verify(&mut self, tokens: &[i32]) -> Result<Vec<Vec<f32>>> {
        self.usable()?;
        if tokens.len() > VERIFY_MAX {
            return Err(err(format!(
                "verify takes at most {VERIFY_MAX} tokens, got {}",
                tokens.len()
            )));
        }
        self.check(tokens)?;
        let start = self.pos();
        let reaches =
            (start + 1..=start + tokens.len()).any(|p| p.is_multiple_of(CHECKPOINT_EVERY));
        let atomic = !reaches && self.backend.verify_is_atomic();
        let out = self.guarded(start, atomic, |s| s.feed_verify(tokens))?;
        self.logits = out.last().cloned();
        Ok(out)
    }

    /// Runs `f`, which feeds tokens from `start`, under one undo rule: the
    /// checkpoint at `start`, else nothing when `atomic` (the caller proved
    /// a failure changes nothing), else a snapshot taken first. On an error
    /// the tokens and checkpoints past `start` are dropped and the state
    /// restored; a failed restore breaks the session.
    fn guarded<T>(
        &mut self,
        start: usize,
        atomic: bool,
        f: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let undo = if self.checkpoints.contains_key(&start) {
            Undo::Checkpoint
        } else if atomic {
            Undo::Atomic
        } else {
            Undo::Snapshot(self.backend.snapshot()?)
        };
        match f(self) {
            Ok(v) => Ok(v),
            Err(e) => {
                let restored = match &undo {
                    Undo::Snapshot(s) => self.backend.restore(s),
                    Undo::Checkpoint => match self.checkpoints.get(&start) {
                        Some(s) => self.backend.restore(s),
                        None => Err(err(format!("no checkpoint at {start}"))),
                    },
                    Undo::Atomic => Ok(()),
                };
                self.tokens.truncate(start);
                self.checkpoints.retain(|k, _| *k <= start);
                match restored {
                    Ok(()) => Err(e),
                    Err(r) => Err(self.poison(format!("{e}; restoring after it failed too: {r}"))),
                }
            }
        }
    }

    /// [`Self::prefill`] of one token.
    ///
    /// # Errors
    /// As [`Self::prefill`].
    pub fn decode_step(&mut self, token: i32) -> Result<&[f32]> {
        self.prefill(&[token])
    }

    /// Back to `p` tokens, exactly as if only `tokens[..p]` had been fed.
    ///
    /// Restores the checkpoint at `c = 64 * floor(p / 64)` (or `p - 64`
    /// when `p` is a positive multiple of 64) and replays `tokens[c..p]`.
    ///
    /// # Errors
    /// `p` past the current position (nothing changes), or a backend
    /// failure. Truncation drops KV, so it cannot be undone: after a failed
    /// replay the session stands consistent at the checkpoint the replay
    /// started from, with no logits. A failed restore (of the checkpoint
    /// at `c`, or of that checkpoint after a failed replay) may leave the
    /// backend part way there, so the session is then broken (see
    /// [`Self::broken`]) and refuses every later call.
    pub fn truncate(&mut self, p: usize) -> Result<()> {
        self.usable()?;
        if p > self.pos() {
            return Err(err(format!("cannot truncate {} tokens to {p}", self.pos())));
        }
        if p == self.pos() {
            return Ok(());
        }
        let base = if p > 0 && p.is_multiple_of(CHECKPOINT_EVERY) {
            p - CHECKPOINT_EVERY
        } else {
            p / CHECKPOINT_EVERY * CHECKPOINT_EVERY
        };
        let target = self.tokens[..p].to_vec();
        let snap = self
            .checkpoints
            .get(&base)
            .ok_or_else(|| err(format!("no checkpoint at {base}")))?;
        if let Err(r) = self.backend.restore(snap) {
            self.tokens = target;
            self.checkpoints.retain(|k, _| *k <= base);
            return Err(self.poison(format!(
                "truncate({p}): restoring the checkpoint at {base} failed: {r}"
            )));
        }
        self.checkpoints.retain(|k, _| *k <= base);
        let replay = self.tokens[base..p].to_vec();
        self.tokens.truncate(base);
        self.logits = None;
        if replay.is_empty() {
            return Ok(());
        }
        match self.feed(&replay) {
            Ok(logits) => {
                self.logits = Some(logits);
                Ok(())
            }
            Err(e) => {
                // every chunk starts on a checkpoint, so one sits at or
                // before where the failure left the tokens
                let Some((&at, snap)) = self.checkpoints.range(..=self.tokens.len()).next_back()
                else {
                    self.tokens = target;
                    return Err(self.poison(format!("{e}; and no checkpoint to fall back to")));
                };
                let restored = self.backend.restore(snap);
                self.tokens.truncate(at);
                self.checkpoints.retain(|key, _| *key <= at);
                match restored {
                    Ok(()) => Err(e),
                    Err(r) => {
                        self.tokens = target;
                        Err(self.poison(format!("{e}; restoring after it failed too: {r}")))
                    }
                }
            }
        }
    }

    /// Runs `tokens` in chunks of up to the backend's `prefill_chunk()`
    /// tokens, each ending on a multiple of 64 unless the tokens run out
    /// (so every chunk after the first starts on a checkpoint, which
    /// `truncate`'s fallback relies on), committing each chunk's tokens and
    /// the checkpoints the backend returns for it. Returns the last chunk's
    /// logits; `self.logits` is left to the caller. On an error the backend
    /// may hold partial work past `pos()`.
    fn feed(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        let chunk = self.backend.prefill_chunk();
        if chunk == 0 || !chunk.is_multiple_of(CHECKPOINT_EVERY) {
            return Err(err(format!(
                "the backend's prefill chunk {chunk} is not a positive multiple of 64"
            )));
        }
        let mut i = 0;
        let mut last = Vec::new();
        while i < tokens.len() {
            let pos = self.pos();
            let end = pos / CHECKPOINT_EVERY * CHECKPOINT_EVERY + chunk;
            let n = (end - pos).min(tokens.len() - i);
            let (logits, snaps) = self.backend.forward_checkpointed(&tokens[i..i + n])?;
            let want: Vec<usize> = (pos + 1..=pos + n)
                .filter(|p| p.is_multiple_of(CHECKPOINT_EVERY))
                .collect();
            let got: Vec<usize> = snaps.iter().map(|s| s.pos).collect();
            // the backend has committed these positions by now, so a reply
            // that breaks the contract leaves it ahead of the session: poison
            // (undoing under `Undo::Atomic` restores nothing)
            if got != want {
                return Err(self.poison(format!(
                    "the backend returned checkpoints at {got:?} for positions {}..={}",
                    pos + 1,
                    pos + n
                )));
            }
            if logits.is_empty() {
                return Err(self.poison(format!(
                    "the backend returned no logits for positions {}..={}",
                    pos + 1,
                    pos + n
                )));
            }
            self.tokens.extend_from_slice(&tokens[i..i + n]);
            for s in snaps {
                self.checkpoints.insert(s.pos, s);
            }
            last = logits;
            i += n;
        }
        Ok(last)
    }

    /// [`Self::feed`] through [`Backend::verify`], keeping every token's
    /// logits.
    fn feed_verify(&mut self, tokens: &[i32]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(tokens.len());
        let mut i = 0;
        while i < tokens.len() {
            let pos = self.pos();
            let next = (pos / CHECKPOINT_EVERY + 1) * CHECKPOINT_EVERY;
            let n = (next - pos).min(tokens.len() - i);
            let part = self.backend.verify(&tokens[i..i + n])?;
            if part.len() != n {
                // committed already: see `feed`
                return Err(self.poison(format!(
                    "the backend returned {} logit rows for {n} tokens",
                    part.len()
                )));
            }
            out.extend(part);
            self.tokens.extend_from_slice(&tokens[i..i + n]);
            if self.pos().is_multiple_of(CHECKPOINT_EVERY) {
                let snap = self.backend.snapshot()?;
                self.checkpoints.insert(self.pos(), snap);
            }
            i += n;
        }
        Ok(out)
    }
}

/// The scalar reference as a backend.
#[derive(Debug)]
pub struct RefBackend<'a> {
    model: RefModel<'a>,
    state: State,
}

impl<'a> RefBackend<'a> {
    /// # Errors
    /// `cap` zero or above the trained context.
    pub fn new(model: RefModel<'a>, cap: usize) -> Result<Self> {
        let state = State::new(model.config(), cap)?;
        Ok(Self { model, state })
    }

    #[must_use]
    pub fn state(&self) -> &State {
        &self.state
    }
}

impl Backend for RefBackend<'_> {
    fn config(&self) -> &InklingConfig {
        self.model.config()
    }

    fn pos(&self) -> usize {
        self.state.pos
    }

    fn cap(&self) -> usize {
        self.state.cap
    }

    fn forward(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        self.model
            .forward(&mut self.state, tokens, Want::Last, None)?
            .pop()
            .ok_or_else(|| err("forward returned no logits"))
    }

    fn verify(&mut self, tokens: &[i32]) -> Result<Vec<Vec<f32>>> {
        self.model.forward(&mut self.state, tokens, Want::All, None)
    }

    fn snapshot(&self) -> Result<ConvSnapshot> {
        Ok(self.state.snapshot())
    }

    fn restore(&mut self, snap: &ConvSnapshot) -> Result<()> {
        self.state.restore(snap)
    }
}

#[cfg(test)]
#[expect(
    clippy::many_single_char_names,
    reason = "c, s, a, b, r, f: config, synth, sessions, reference, fresh"
)]
mod tests {
    use super::*;
    use crate::reflayer0::Emulate;
    use crate::reflayer0::tests::Synth;
    use crate::testmodel::{synth_model, tiny_model_cfg};

    fn seq(n: usize) -> Vec<i32> {
        (0..n)
            .map(|i| i32::try_from((i * 7 + i / 5) % 10).unwrap())
            .collect()
    }

    fn session<'a>(c: &'a InklingConfig, s: &'a Synth) -> Session<RefBackend<'a>> {
        let m = RefModel::new(c, s, Emulate::default()).unwrap();
        Session::new(RefBackend::new(m, 256).unwrap()).unwrap()
    }

    /// The scalar backend asking for chunks of `chunk` tokens and counting
    /// the sizes it receives.
    struct Chunky<'a> {
        inner: RefBackend<'a>,
        chunk: usize,
        calls: Vec<usize>,
    }

    impl Backend for Chunky<'_> {
        fn config(&self) -> &InklingConfig {
            self.inner.config()
        }
        fn pos(&self) -> usize {
            self.inner.pos()
        }
        fn cap(&self) -> usize {
            self.inner.cap()
        }
        fn forward(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
            self.inner.forward(tokens)
        }
        fn snapshot(&self) -> Result<ConvSnapshot> {
            self.inner.snapshot()
        }
        fn restore(&mut self, snap: &ConvSnapshot) -> Result<()> {
            self.inner.restore(snap)
        }
        fn prefill_chunk(&self) -> usize {
            self.chunk
        }
        fn forward_checkpointed(
            &mut self,
            tokens: &[i32],
        ) -> Result<(Vec<f32>, Vec<ConvSnapshot>)> {
            self.calls.push(tokens.len());
            // the trait's default body, through the inner backend
            let mut snaps = Vec::new();
            let mut last = Vec::new();
            let mut i = 0;
            while i < tokens.len() {
                let pos = self.inner.pos();
                let n =
                    ((pos / CHECKPOINT_EVERY + 1) * CHECKPOINT_EVERY - pos).min(tokens.len() - i);
                last = self.inner.forward(&tokens[i..i + n])?;
                if self.inner.pos().is_multiple_of(CHECKPOINT_EVERY) {
                    snaps.push(self.inner.snapshot()?);
                }
                i += n;
            }
            Ok((last, snaps))
        }
    }

    fn chunky<'a>(c: &'a InklingConfig, s: &'a Synth, chunk: usize) -> Session<Chunky<'a>> {
        let m = RefModel::new(c, s, Emulate::default()).unwrap();
        Session::new(Chunky {
            inner: RefBackend::new(m, 512).unwrap(),
            chunk,
            calls: Vec::new(),
        })
        .unwrap()
    }

    #[test]
    fn chunks_of_256_end_on_checkpoints_and_change_nothing() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let all = seq(400);
        let mut a = chunky(&c, &s, 256);
        let la = a.prefill(&all[..300]).unwrap().to_vec();
        assert_eq!(a.backend.calls, vec![256, 44]);
        assert_eq!(a.checkpoint_positions(), vec![0, 64, 128, 192, 256]);
        // the default chunking, at the same capacity
        let mut b = chunky(&c, &s, CHECKPOINT_EVERY);
        let lb = b.prefill(&all[..300]).unwrap().to_vec();
        assert_eq!(bits(&la), bits(&lb));
        // from off a boundary the first chunk ends on 256
        let mut a = chunky(&c, &s, 256);
        a.prefill(&all[..10]).unwrap();
        a.prefill(&all[10..310]).unwrap();
        assert_eq!(a.backend.calls, vec![10, 246, 54]);
        // a truncation replays from the checkpoint before it, as before
        a.truncate(200).unwrap();
        let mut b = chunky(&c, &s, CHECKPOINT_EVERY);
        b.prefill(&all[..200]).unwrap();
        assert_eq!(bits(a.logits().unwrap()), bits(b.logits().unwrap()));
    }

    /// How a [`Liar`] breaks the backend contract.
    #[derive(Clone, Copy)]
    enum Lie {
        /// Checkpoints at the wrong positions.
        NoCheckpoints,
        /// Empty logits from `forward_checkpointed`.
        EmptyLogits,
        /// One logit row too few from `verify`.
        ShortVerify,
    }

    /// The scalar backend, claiming atomic single steps and blocks, that
    /// commits the tokens and then answers against the contract.
    struct Liar<'a> {
        inner: RefBackend<'a>,
        lie: Lie,
        /// Tells the truth until set.
        armed: bool,
    }

    impl Backend for Liar<'_> {
        fn config(&self) -> &InklingConfig {
            self.inner.config()
        }
        fn pos(&self) -> usize {
            self.inner.pos()
        }
        fn cap(&self) -> usize {
            self.inner.cap()
        }
        fn forward(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
            self.inner.forward(tokens)
        }
        fn snapshot(&self) -> Result<ConvSnapshot> {
            self.inner.snapshot()
        }
        fn restore(&mut self, snap: &ConvSnapshot) -> Result<()> {
            self.inner.restore(snap)
        }
        fn one_token_forward_is_atomic(&self) -> bool {
            true
        }
        fn verify_is_atomic(&self) -> bool {
            true
        }
        fn forward_checkpointed(
            &mut self,
            tokens: &[i32],
        ) -> Result<(Vec<f32>, Vec<ConvSnapshot>)> {
            let (logits, snaps) = self.inner.forward_checkpointed(tokens)?;
            Ok(match (self.armed, self.lie) {
                (true, Lie::NoCheckpoints) => (logits, Vec::new()),
                (true, Lie::EmptyLogits) => (Vec::new(), snaps),
                _ => (logits, snaps),
            })
        }
        fn verify(&mut self, tokens: &[i32]) -> Result<Vec<Vec<f32>>> {
            let mut rows = self.inner.verify(tokens)?;
            if self.armed && matches!(self.lie, Lie::ShortVerify) {
                rows.pop();
            }
            Ok(rows)
        }
    }

    fn liar<'a>(c: &'a InklingConfig, s: &'a Synth, lie: Lie) -> Session<Liar<'a>> {
        let m = RefModel::new(c, s, Emulate::default()).unwrap();
        Session::new(Liar {
            inner: RefBackend::new(m, 256).unwrap(),
            lie,
            armed: false,
        })
        .unwrap()
    }

    /// A reply against the contract arrives after the backend committed, so
    /// an atomic claim restores nothing: the session is broken and refuses
    /// the next call, instead of sitting at `start` with the backend ahead.
    #[test]
    fn a_backend_reply_against_the_contract_poisons_the_session() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let all = seq(80);
        // from 5 there is no checkpoint, so a single step takes the atomic
        // path and the backend stays ahead; 70 tokens cross 64
        for (lie, n) in [
            (Lie::EmptyLogits, 1usize),
            (Lie::EmptyLogits, 10),
            (Lie::NoCheckpoints, 70),
        ] {
            let mut a = liar(&c, &s, lie);
            a.prefill(&all[..5]).unwrap();
            a.backend.armed = true;
            let e = a.prefill(&all[5..5 + n]).unwrap_err();
            assert!(
                e.0.contains("no logits") || e.0.contains("checkpoints at"),
                "{e}"
            );
            assert!(a.broken().is_some());
            assert_eq!(a.pos(), 5);
            assert!(a.logits().is_none());
            assert!(a.decode_step(all[5]).unwrap_err().0.contains("broken"));
            if n == 1 {
                assert_eq!(a.backend.pos(), 6, "the backend really is ahead");
            }
        }
        let mut a = liar(&c, &s, Lie::ShortVerify);
        a.prefill(&all[..5]).unwrap();
        a.backend.armed = true;
        let e = a.verify(&all[5..9]).unwrap_err();
        assert!(e.0.contains("logit rows"), "{e}");
        assert!(a.broken().is_some());
        assert_eq!(a.pos(), 5);
        assert!(a.verify(&all[5..9]).unwrap_err().0.contains("broken"));
        assert!(a.truncate(0).unwrap_err().0.contains("broken"));
    }

    #[test]
    fn a_chunk_that_is_not_a_multiple_of_64_is_refused() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let mut a = chunky(&c, &s, 100);
        let e = a.prefill(&seq(10)).unwrap_err();
        assert!(e.0.contains("multiple of 64"), "{e}");
        assert_eq!(a.pos(), 0);
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn checkpoints_sit_at_every_multiple_of_64() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let mut a = session(&c, &s);
        a.prefill(&seq(150)).unwrap();
        assert_eq!(a.checkpoint_positions(), vec![0, 64, 128]);
        assert_eq!(a.pos(), 150);
    }

    #[test]
    fn truncate_then_continue_equals_an_uninterrupted_run_bit_for_bit() {
        // the window (3) is far shorter than every truncation distance, so a
        // ring-buffered KV could not pass this; the conv (2 taps of history)
        // forces the checkpoint path for every p inside an interval
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let all = seq(160);
        let mut b = session(&c, &s);
        let want = b.prefill(&all).unwrap().to_vec();
        for p in [0usize, 1, 2, 63, 64, 65, 100, 127, 128, 129, 149, 150] {
            let mut a = session(&c, &s);
            a.prefill(&all[..150]).unwrap();
            a.truncate(p).unwrap();
            assert_eq!(a.pos(), p);
            if p > 0 {
                let mut r = session(&c, &s);
                let lp = r.prefill(&all[..p]).unwrap().to_vec();
                assert_eq!(
                    a.logits().unwrap(),
                    lp.as_slice(),
                    "logits right after truncate({p})"
                );
            } else {
                assert!(a.logits().is_none());
            }
            let got = a.prefill(&all[p..]).unwrap().to_vec();
            assert_eq!(got, want, "truncate({p}) then continue");
            assert_eq!(a.tokens(), b.tokens());
            assert_eq!(
                a.backend().state(),
                b.backend().state(),
                "state after truncate({p})"
            );
            assert_eq!(a.checkpoint_positions(), b.checkpoint_positions());
        }
    }

    /// Counts the tokens each forward call receives; fails every call from
    /// `fail_from` on (1-based) until `fail_until` (exclusive), after doing
    /// part of the work, as a real backend might.
    struct Counting<'a> {
        inner: RefBackend<'a>,
        fed: Vec<usize>,
        fail_from: Option<usize>,
        fail_until: usize,
        /// With `Some(n)`, the restores after the next `n` do their work,
        /// then report a failure anyway: a restore that failed part way.
        restores_ok: Option<usize>,
        /// The token count of every `verify` call.
        verified: Vec<usize>,
    }

    impl Backend for Counting<'_> {
        fn config(&self) -> &InklingConfig {
            self.inner.config()
        }
        fn pos(&self) -> usize {
            self.inner.pos()
        }
        fn cap(&self) -> usize {
            self.inner.cap()
        }
        fn forward(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
            self.fed.push(tokens.len());
            let n = self.fed.len();
            if self
                .fail_from
                .is_some_and(|f| n >= f && n < self.fail_until)
            {
                self.inner.forward(&tokens[..1])?;
                return Err(err("injected failure"));
            }
            self.inner.forward(tokens)
        }
        fn verify(&mut self, tokens: &[i32]) -> Result<Vec<Vec<f32>>> {
            self.verified.push(tokens.len());
            self.fed.push(tokens.len());
            let n = self.fed.len();
            if self
                .fail_from
                .is_some_and(|f| n >= f && n < self.fail_until)
            {
                self.inner.forward(&tokens[..1])?;
                return Err(err("injected failure"));
            }
            self.inner.verify(tokens)
        }
        fn snapshot(&self) -> Result<ConvSnapshot> {
            self.inner.snapshot()
        }
        fn restore(&mut self, snap: &ConvSnapshot) -> Result<()> {
            self.inner.restore(snap)?;
            match &mut self.restores_ok {
                Some(0) => Err(err("injected restore failure")),
                Some(n) => {
                    *n -= 1;
                    Ok(())
                }
                None => Ok(()),
            }
        }
    }

    fn counting<'a>(
        c: &'a InklingConfig,
        s: &'a Synth,
        fail_at: Option<usize>,
    ) -> Session<Counting<'a>> {
        // the brief's single injected failure: call `fail_at` only
        counting_range(c, s, fail_at, fail_at.map_or(0, |f| f + 1))
    }

    fn counting_range<'a>(
        c: &'a InklingConfig,
        s: &'a Synth,
        fail_from: Option<usize>,
        fail_until: usize,
    ) -> Session<Counting<'a>> {
        let m = RefModel::new(c, s, Emulate::default()).unwrap();
        let inner = RefBackend::new(m, 256).unwrap();
        Session::new(Counting {
            inner,
            fed: Vec::new(),
            fail_from,
            fail_until,
            restores_ok: None,
            verified: Vec::new(),
        })
        .unwrap()
    }

    #[test]
    fn prefill_splits_at_checkpoints_and_truncate_replays_at_most_64() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let mut a = counting(&c, &s, None);
        a.prefill(&seq(150)).unwrap();
        assert_eq!(a.backend().fed, vec![64, 64, 22]);
        for (p, replay) in [(100usize, 36usize), (64, 64), (127, 63), (65, 1)] {
            let mut a = counting(&c, &s, None);
            a.prefill(&seq(150)).unwrap();
            let before = a.backend().fed.len();
            a.truncate(p).unwrap();
            let fed: usize = a.backend().fed[before..].iter().sum();
            assert_eq!(fed, replay, "truncate({p})");
        }
    }

    #[test]
    fn a_failed_forward_leaves_the_session_as_it_was() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let mut a = counting(&c, &s, Some(3));
        a.prefill(&seq(70)).unwrap(); // calls 1 (64) and 2 (6)
        let (tokens, logits) = (a.tokens().to_vec(), a.logits().unwrap().to_vec());
        let state = a.backend().inner.state().clone();
        let e = a.prefill(&seq(5)).unwrap_err(); // call 3 fails part way
        assert!(e.0.contains("injected"), "{e}");
        assert_eq!(a.tokens(), tokens.as_slice());
        assert_eq!(a.logits().unwrap(), logits.as_slice());
        assert_eq!(a.backend().inner.state(), &state);
        // and the session still works
        let mut r = session(&c, &s);
        let mut all = seq(70);
        all.push(4);
        let want = r.prefill(&all).unwrap().to_vec();
        assert_eq!(a.decode_step(4).unwrap(), want.as_slice());
    }

    /// A backend that keeps failing must not be asked to replay anything:
    /// the error path restores a snapshot and runs no forward call, so the
    /// session is byte-identical however many calls fail, mid-interval, on
    /// a boundary, across a boundary, and from position 0.
    #[test]
    fn a_persistently_failing_backend_leaves_the_session_byte_identical() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        // (tokens fed first, tokens of the failing prefill)
        for (first, more) in [
            (70usize, 5usize),
            (64, 3),
            (60, 10),
            (60, 80),
            (0, 1),
            (0, 70),
        ] {
            let calls = if first == 0 {
                0
            } else {
                first.div_ceil(CHECKPOINT_EVERY)
            };
            let mut a = counting_range(&c, &s, Some(calls + 1), usize::MAX);
            if first > 0 {
                a.prefill(&seq(first)).unwrap();
            }
            let tokens = a.tokens().to_vec();
            let logits = a.logits().map(<[f32]>::to_vec);
            let state = a.backend().inner.state().clone();
            let cps = a.checkpoint_positions();
            let snaps: Vec<ConvSnapshot> = a.checkpoints.values().cloned().collect();
            let calls_before = a.backend().fed.len();
            let e = a.prefill(&seq(more)).unwrap_err();
            assert!(e.0.contains("injected"), "{e}");
            assert_eq!(
                a.backend().fed.len(),
                calls_before + 1,
                "({first}, {more}): one failed call, nothing replayed"
            );
            assert_eq!(a.tokens(), tokens.as_slice(), "({first}, {more})");
            assert_eq!(
                a.logits().map(bits),
                logits.as_deref().map(bits),
                "({first}, {more})"
            );
            assert_eq!(a.backend().inner.state(), &state, "({first}, {more})");
            assert_eq!(a.checkpoint_positions(), cps, "({first}, {more})");
            let after: Vec<ConvSnapshot> = a.checkpoints.values().cloned().collect();
            assert_eq!(after, snaps, "({first}, {more})");
            // decode fails the same way
            assert!(a.decode_step(1).is_err());
            assert_eq!(a.backend().inner.state(), &state, "({first}, {more})");
            assert_eq!(a.tokens(), tokens.as_slice(), "({first}, {more})");
        }
    }

    /// A failure inside the second chunk of a prefill that crossed a 64
    /// boundary (so the first chunk already committed tokens and stored a
    /// checkpoint) is undone too, and the session then continues exactly.
    #[test]
    fn a_failure_after_a_committed_chunk_is_undone() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let all = seq(100);
        // call 1: 60 tokens; prefill(40) splits 4 (call 2) + 36 (call 3, fails)
        let mut a = counting(&c, &s, Some(3));
        a.prefill(&all[..60]).unwrap();
        let state = a.backend().inner.state().clone();
        let logits = bits(a.logits().unwrap());
        assert!(a.prefill(&all[60..]).is_err());
        assert_eq!(a.backend().fed, vec![60, 4, 36]);
        assert_eq!(a.pos(), 60);
        assert_eq!(a.checkpoint_positions(), vec![0]);
        assert_eq!(a.backend().inner.state(), &state);
        assert_eq!(bits(a.logits().unwrap()), logits);
        let got = bits(a.prefill(&all[60..]).unwrap());
        let mut r = session(&c, &s);
        assert_eq!(got, bits(r.prefill(&all).unwrap()));
        assert_eq!(a.backend().inner.state(), r.backend().state());
        assert_eq!(a.checkpoint_positions(), vec![0, 64]);
    }

    /// A replay that fails during `truncate` leaves the session consistent:
    /// at the checkpoint the replay started from, its backend matching its
    /// tokens, and still exact afterwards.
    #[test]
    fn a_failed_truncate_replay_leaves_a_consistent_session() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let all = seq(150);
        // calls 1..=3 prefill 150; call 4 is the replay of truncate(100)
        let mut a = counting(&c, &s, Some(4));
        a.prefill(&all).unwrap();
        assert!(a.truncate(100).is_err());
        assert_eq!(a.pos(), 64);
        assert!(a.logits().is_none());
        assert_eq!(a.checkpoint_positions(), vec![0, 64]);
        let mut r = session(&c, &s);
        r.prefill(&all[..64]).unwrap();
        assert_eq!(a.backend().inner.state(), r.backend().state());
        let got = bits(a.prefill(&all[64..]).unwrap());
        let mut fresh = session(&c, &s);
        assert_eq!(got, bits(fresh.prefill(&all).unwrap()));
    }

    /// Every call a broken session must refuse, with the reason named.
    fn assert_refuses_everything(a: &mut Session<Counting<'_>>, what: &str) {
        let calls = a.backend().fed.len();
        assert!(a.broken().is_some(), "{what}: not marked broken");
        assert!(a.logits().is_none(), "{what}: logits survive");
        let p = a.pos();
        for e in [
            a.prefill(&seq(3)).map(|_| ()).unwrap_err(),
            a.decode_step(1).map(|_| ()).unwrap_err(),
            a.truncate(p).unwrap_err(),
            a.truncate(0).unwrap_err(),
        ] {
            assert!(e.0.contains("session is broken"), "{what}: {e}");
            assert!(e.0.contains("injected restore failure"), "{what}: {e}");
        }
        assert_eq!(a.backend().fed.len(), calls, "{what}: the backend ran");
    }

    #[test]
    fn verify_returns_what_decode_steps_return_and_commits_the_tokens() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let all = seq(40);
        for (p0, k) in [(10usize, 1usize), (10, 5), (0, 8), (20, 8)] {
            let mut a = session(&c, &s);
            let mut b = session(&c, &s);
            if p0 > 0 {
                a.prefill(&all[..p0]).unwrap();
                b.prefill(&all[..p0]).unwrap();
            }
            let got = a.verify(&all[p0..p0 + k]).unwrap();
            let want: Vec<Vec<f32>> = all[p0..p0 + k]
                .iter()
                .map(|t| b.decode_step(*t).unwrap().to_vec())
                .collect();
            assert_eq!(got.len(), k);
            for (i, (x, y)) in got.iter().zip(&want).enumerate() {
                assert_eq!(bits(x), bits(y), "verify at {p0} of {k}, token {i}");
            }
            assert_eq!(a.pos(), p0 + k);
            assert_eq!(a.tokens(), &all[..p0 + k]);
            assert_eq!(bits(a.logits().unwrap()), bits(&want[k - 1]));
            assert_eq!(
                a.backend().snapshot().unwrap(),
                b.backend().snapshot().unwrap()
            );
        }
    }

    #[test]
    fn verify_splits_at_a_checkpoint_like_prefill() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let all = seq(80);
        let mut a = counting(&c, &s, None);
        a.prefill(&all[..60]).unwrap();
        a.verify(&all[60..68]).unwrap();
        assert_eq!(a.backend.verified, vec![4, 4], "split at 64");
        assert_eq!(a.checkpoint_positions(), vec![0, 64]);
        let mut b = session(&c, &s);
        b.prefill(&all[..68]).unwrap();
        assert_eq!(
            a.backend().snapshot().unwrap(),
            b.backend().snapshot().unwrap()
        );
    }

    #[test]
    fn a_failed_verify_leaves_the_session_as_it_was() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let all = seq(80);
        // off a checkpoint (snapshot undo), and crossing one (the second
        // part fails after the first committed its checkpoint)
        for (p0, k, fail_call) in [(10usize, 5usize, 2usize), (60, 8, 3)] {
            let mut a = counting(&c, &s, Some(fail_call));
            a.prefill(&all[..p0]).unwrap();
            let before = (
                a.pos(),
                a.tokens().to_vec(),
                a.logits().map(bits),
                a.checkpoint_positions(),
                a.backend().snapshot().unwrap(),
            );
            assert!(
                a.verify(&all[p0..p0 + k])
                    .unwrap_err()
                    .0
                    .contains("injected")
            );
            let after = (
                a.pos(),
                a.tokens().to_vec(),
                a.logits().map(bits),
                a.checkpoint_positions(),
                a.backend().snapshot().unwrap(),
            );
            assert_eq!(before, after, "verify at {p0} of {k}");
            assert!(a.broken().is_none());
            let got = a.verify(&all[p0..p0 + k]).unwrap();
            let mut b = session(&c, &s);
            b.prefill(&all[..p0]).unwrap();
            let want = b.verify(&all[p0..p0 + k]).unwrap();
            assert_eq!(
                got.iter().map(|v| bits(v)).collect::<Vec<_>>(),
                want.iter().map(|v| bits(v)).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn verify_then_truncate_keeps_the_accepted_prefix() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let all = seq(60);
        let mut a = session(&c, &s);
        a.prefill(&all[..20]).unwrap();
        let v = a.verify(&all[20..28]).unwrap();
        // accept 3 of the 8: back to 23, exactly as if only all[..23] was fed
        a.truncate(23).unwrap();
        assert_eq!(bits(a.logits().unwrap()), bits(&v[2]));
        let mut b = session(&c, &s);
        b.prefill(&all[..23]).unwrap();
        assert_eq!(a.checkpoint_positions(), b.checkpoint_positions());
        assert_eq!(
            a.backend().snapshot().unwrap(),
            b.backend().snapshot().unwrap()
        );
        for t in &all[23..30] {
            assert_eq!(
                bits(a.decode_step(*t).unwrap()),
                bits(b.decode_step(*t).unwrap())
            );
        }
    }

    #[test]
    fn verify_across_a_checkpoint_then_truncate_above_it_restores_that_checkpoint() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let all = seq(80);
        let mut a = counting(&c, &s, None);
        a.prefill(&all[..60]).unwrap();
        let v = a.verify(&all[60..68]).unwrap();
        assert_eq!(a.checkpoint_positions(), vec![0, 64], "taken mid-block");
        a.truncate(66).unwrap();
        assert_eq!(a.checkpoint_positions(), vec![0, 64]);
        assert_eq!(bits(a.logits().unwrap()), bits(&v[5]));
        let mut b = session(&c, &s);
        b.prefill(&all[..66]).unwrap();
        assert_eq!(a.pos(), 66);
        assert_eq!(a.checkpoint_positions(), b.checkpoint_positions());
        assert_eq!(
            a.backend().snapshot().unwrap(),
            b.backend().snapshot().unwrap()
        );
        for t in &all[66..72] {
            assert_eq!(
                bits(a.decode_step(*t).unwrap()),
                bits(b.decode_step(*t).unwrap())
            );
        }
    }

    #[test]
    fn an_atomic_verify_failure_needs_no_undo_and_a_failed_undo_breaks_the_session() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let all = seq(40);
        // atomic backend, off a checkpoint: Undo::Atomic, no snapshot, no restore
        let mut a = snapping(&c, &s, true, Some(2));
        a.prefill(&all[..10]).unwrap();
        let (snaps, restores) = (a.backend().snaps.get(), a.backend().restores);
        let before = (
            a.pos(),
            a.tokens().to_vec(),
            a.logits().map(bits),
            a.backend().snapshot().unwrap(),
        );
        assert!(a.verify(&all[10..15]).unwrap_err().0.contains("injected"));
        assert_eq!(
            (a.backend().snaps.get() - 1, a.backend().restores),
            (snaps, restores),
            "no undo snapshot or restore (the one snapshot is the test's own)"
        );
        assert_eq!(
            before,
            (
                a.pos(),
                a.tokens().to_vec(),
                a.logits().map(bits),
                a.backend().snapshot().unwrap()
            )
        );
        assert!(a.broken().is_none());
        a.verify(&all[10..15]).unwrap();
        // a verify that fails (call 2) and whose undo restore fails too
        let mut a = counting(&c, &s, Some(2));
        a.prefill(&all[..10]).unwrap();
        a.backend.restores_ok = Some(0);
        let e = a.verify(&all[10..15]).unwrap_err();
        assert!(e.0.contains("restoring after it failed too"), "{e}");
        assert!(a.broken().is_some());
        assert_eq!(a.pos(), 10, "the tokens before the failed call");
        assert_eq!(a.tokens(), &all[..10]);
        assert!(a.verify(&all[10..12]).is_err());
    }

    #[test]
    fn verify_refuses_a_long_block_and_takes_no_undo_snapshot_when_atomic() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let all = seq(40);
        let mut a = session(&c, &s);
        let e = a.verify(&all[..=VERIFY_MAX]).unwrap_err();
        assert!(e.0.contains("at most"), "{e}");
        assert!(a.verify(&[]).is_err());
        assert_eq!(a.pos(), 0);
        // an atomic backend off a checkpoint: no snapshot; a non-atomic one: one
        for (atomic, want) in [(true, 0usize), (false, 1)] {
            let mut a = snapping(&c, &s, atomic, None);
            a.prefill(&all[..10]).unwrap();
            let before = a.backend().snaps.get();
            a.verify(&all[10..15]).unwrap();
            assert_eq!(a.backend().snaps.get() - before, want, "atomic {atomic}");
        }
    }

    /// A restore that fails part way leaves the backend's state unknown, so
    /// the session refuses every later call instead of reporting a position
    /// its backend no longer holds: truncate's own restore, the restore
    /// after a failed truncate replay, and the undo of a failed prefill.
    #[test]
    fn a_failed_restore_breaks_the_session_for_good() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let all = seq(150);
        // truncate's restore of the checkpoint at 64 fails, after the
        // backend already dropped back to 64 (the session said 150)
        let mut a = counting(&c, &s, None);
        a.prefill(&all).unwrap();
        a.backend.restores_ok = Some(0);
        let e = a.truncate(100).unwrap_err();
        assert!(
            e.0.contains("truncate(100)") && e.0.contains("checkpoint at 64"),
            "{e}"
        );
        assert_eq!(a.backend().pos(), 64, "the restore did its work");
        assert_refuses_everything(&mut a, "truncate restore");
        assert_eq!(
            a.pos(),
            100,
            "a broken session reports the truncation's target"
        );
        assert_eq!(a.tokens(), &all[..100]);
        // the replay of truncate(100) fails (call 4), then the restore back
        // to 64 after it fails too
        let mut a = counting(&c, &s, Some(4));
        a.prefill(&all).unwrap();
        a.backend.restores_ok = Some(1);
        let e = a.truncate(100).unwrap_err();
        assert!(
            e.0.contains("injected failure") && e.0.contains("restoring after it failed too"),
            "{e}"
        );
        assert_refuses_everything(&mut a, "truncate fallback restore");
        assert_eq!(a.pos(), 100);
        // a prefill that fails off a checkpoint (call 2), then its undo
        // restore fails
        let mut a = counting(&c, &s, Some(2));
        a.prefill(&all[..10]).unwrap();
        a.backend.restores_ok = Some(0);
        let e = a.prefill(&all[10..20]).map(|_| ()).unwrap_err();
        assert!(e.0.contains("restoring after it failed too"), "{e}");
        assert_refuses_everything(&mut a, "prefill undo");
        assert_eq!(a.pos(), 10, "the tokens before the failed call");
        // a healthy session is never marked
        let mut a = counting(&c, &s, None);
        a.prefill(&all).unwrap();
        a.truncate(70).unwrap();
        assert!(a.broken().is_none());
    }

    #[test]
    fn the_full_context_error_reads_well_for_one_token_and_many() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let mut a = session(&c, &s);
        a.prefill(&seq(255)).unwrap();
        a.decode_step(1).unwrap();
        let one = a.decode_step(1).map(|_| ()).unwrap_err();
        assert_eq!(
            one.0,
            "1 more token at position 256 exceeds the context of 256"
        );
        let many = a.verify(&[1, 2]).unwrap_err();
        assert_eq!(
            many.0,
            "2 more tokens at position 256 exceed the context of 256"
        );
    }

    #[test]
    fn bad_calls_are_errors_and_change_nothing() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let mut a = session(&c, &s);
        a.prefill(&seq(10)).unwrap();
        let state = a.backend().state().clone();
        assert!(a.truncate(11).is_err());
        assert!(a.prefill(&[]).is_err());
        assert!(
            a.prefill(&[0, 12]).is_err(),
            "token 12 is outside the vocabulary"
        );
        assert!(a.prefill(&[-3]).is_err());
        assert!(a.prefill(&vec![0; 247]).is_err(), "256 positions only");
        assert_eq!(a.backend().state(), &state);
        assert_eq!(a.pos(), 10);
        let m = RefModel::new(&c, &s, Emulate::default()).unwrap();
        assert!(RefBackend::new(m, c.context_length + 1).is_err());
    }

    /// Per-position reference logits from one all-positions forward call:
    /// `r[i]` is the logits after token `i`.
    fn reference(c: &InklingConfig, s: &Synth, toks: &[i32]) -> Vec<Vec<u32>> {
        let m = RefModel::new(c, s, Emulate::default()).unwrap();
        let mut st = State::new(c, 256).unwrap();
        m.forward(&mut st, toks, Want::All, None)
            .unwrap()
            .iter()
            .map(|l| bits(l))
            .collect()
    }

    /// Checkpoints sit exactly at the multiples of 64 up to `pos`, each
    /// recording its own position, all the same size.
    fn assert_bookkeeping<B: Backend>(a: &Session<B>, what: &str) {
        let want: Vec<usize> = (0..=a.pos()).step_by(CHECKPOINT_EVERY).collect();
        assert_eq!(a.checkpoint_positions(), want, "{what}");
        let size = a.checkpoints[&0].byte_len();
        for (k, snap) in &a.checkpoints {
            assert_eq!(snap.pos, *k, "{what}: snapshot under {k}");
            assert_eq!(snap.byte_len(), size, "{what}");
        }
    }

    /// One session truncated again and again, to every kind of `p` in a
    /// shuffled order, growing back between some of them: after each, the
    /// logits are the reference's at `p - 1` bit for bit, the state equals
    /// a fresh prefill of `tokens[..p]`, and the checkpoints are exactly the
    /// multiples of 64 up to `p`.
    #[test]
    fn repeated_truncations_to_many_positions_stay_exact() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let all = seq(200);
        let r = reference(&c, &s, &all);
        let mut a = session(&c, &s);
        a.prefill(&all).unwrap();
        assert_eq!(bits(a.logits().unwrap()), r[199]);
        let ps = [
            199usize, 192, 191, 150, 129, 128, 127, 64, 63, 65, 1, 0, 3, 64, 2, 130, 128, 70,
        ];
        for (i, p) in ps.into_iter().enumerate() {
            if p > a.pos() {
                // grow back by decode steps, checking every one
                for t in a.pos()..p {
                    let got = bits(a.decode_step(all[t]).unwrap());
                    assert_eq!(got, r[t], "decode at {t}");
                }
                assert_bookkeeping(&a, &format!("grown to {p}"));
                continue;
            }
            a.truncate(p).unwrap();
            let what = format!("step {i}: truncate({p})");
            assert_eq!(a.pos(), p, "{what}");
            assert_eq!(a.tokens(), &all[..p], "{what}");
            match p {
                0 => assert!(a.logits().is_none(), "{what}"),
                _ => assert_eq!(bits(a.logits().unwrap()), r[p - 1], "{what}"),
            }
            assert_bookkeeping(&a, &what);
            let mut f = session(&c, &s);
            if p > 0 {
                f.prefill(&all[..p]).unwrap();
            }
            assert_eq!(a.backend().state(), f.backend().state(), "{what}");
        }
    }

    /// Every `p` from 0 to 140, each on a fresh 140-token session.
    #[test]
    fn truncate_to_every_position_matches_the_reference() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let all = seq(140);
        let r = reference(&c, &s, &all);
        let mut base = session(&c, &s);
        base.prefill(&all).unwrap();
        for p in 0..=140 {
            let mut a = Session {
                backend: RefBackend {
                    model: RefModel::new(&c, &s, Emulate::default()).unwrap(),
                    state: base.backend.state.clone(),
                },
                tokens: base.tokens.clone(),
                checkpoints: base.checkpoints.clone(),
                logits: base.logits.clone(),
                broken: None,
            };
            a.truncate(p).unwrap();
            match p {
                0 => assert!(a.logits().is_none()),
                _ => assert_eq!(bits(a.logits().unwrap()), r[p - 1], "truncate({p})"),
            }
            assert_bookkeeping(&a, &format!("truncate({p})"));
            if p < 140 {
                let got = bits(a.decode_step(all[p]).unwrap());
                assert_eq!(got, r[p], "truncate({p}) then decode");
            }
        }
    }

    /// Truncate, then continue with different tokens: equal to a fresh
    /// session fed the kept prefix and the new tokens, logits and state.
    #[test]
    fn truncate_then_diverge_equals_a_fresh_run_of_the_new_sequence() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let all = seq(150);
        let other: Vec<i32> = (0..90).map(|i| (i * 3 + 1) % 10).collect();
        for p in [0usize, 5, 63, 64, 65, 128, 140] {
            let mut a = session(&c, &s);
            a.prefill(&all).unwrap();
            a.truncate(p).unwrap();
            let got = bits(a.prefill(&other).unwrap());
            let mut seqn = all[..p].to_vec();
            seqn.extend(&other);
            let mut f = session(&c, &s);
            let want = bits(f.prefill(&seqn).unwrap());
            assert_eq!(got, want, "truncate({p}) then other tokens");
            assert_eq!(a.tokens(), seqn.as_slice());
            assert_eq!(a.backend().state(), f.backend().state(), "p {p}");
            assert_eq!(a.checkpoint_positions(), f.checkpoint_positions());
            let cps: Vec<&ConvSnapshot> = a.checkpoints.values().collect();
            let fcps: Vec<&ConvSnapshot> = f.checkpoints.values().collect();
            assert_eq!(cps, fcps, "checkpoint contents, p {p}");
        }
    }

    #[test]
    fn truncate_to_the_current_position_is_a_no_op_and_past_it_an_error() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        for n in [0usize, 1, 64, 100] {
            let mut a = counting(&c, &s, None);
            if n > 0 {
                a.prefill(&seq(n)).unwrap();
            }
            let calls = a.backend().fed.len();
            let state = a.backend().inner.state().clone();
            let logits = a.logits().map(bits);
            a.truncate(n).unwrap();
            assert_eq!(a.backend().fed.len(), calls, "truncate({n}) at {n}");
            assert!(a.truncate(n + 1).is_err());
            assert!(a.truncate(n + 64).is_err());
            assert_eq!(a.backend().inner.state(), &state);
            assert_eq!(a.logits().map(bits), logits);
            assert_eq!(a.pos(), n);
        }
    }

    /// Memory stays bounded: one conv snapshot per 64 positions, not per
    /// token or per call, however the tokens arrive.
    #[test]
    fn one_checkpoint_per_64_positions_however_tokens_arrive() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let all = seq(200);
        let mut a = session(&c, &s);
        for t in &all[..70] {
            a.decode_step(*t).unwrap();
        }
        a.prefill(&all[70..130]).unwrap();
        a.prefill(&all[130..131]).unwrap();
        a.prefill(&all[131..]).unwrap();
        assert_eq!(a.checkpoint_positions(), vec![0, 64, 128, 192]);
        assert_bookkeeping(&a, "mixed feeding");
        let mut f = session(&c, &s);
        f.prefill(&all).unwrap();
        let cps: Vec<&ConvSnapshot> = a.checkpoints.values().collect();
        let fcps: Vec<&ConvSnapshot> = f.checkpoints.values().collect();
        assert_eq!(cps, fcps);
    }

    #[test]
    fn a_session_needs_an_empty_backend() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let m = RefModel::new(&c, &s, Emulate::default()).unwrap();
        let mut b = RefBackend::new(m, 256).unwrap();
        b.forward(&[1, 2]).unwrap();
        assert!(Session::new(b).is_err());
    }

    /// The scalar backend, counting snapshots, optionally claiming an atomic
    /// one-token forward, and failing forward call `fail_at` (1-based)
    /// without touching the state (as an atomic backend must).
    struct Snapping<'a> {
        inner: RefBackend<'a>,
        atomic: bool,
        snaps: std::cell::Cell<usize>,
        restores: usize,
        calls: usize,
        fail_at: Option<usize>,
    }

    impl Backend for Snapping<'_> {
        fn config(&self) -> &InklingConfig {
            self.inner.config()
        }
        fn pos(&self) -> usize {
            self.inner.pos()
        }
        fn cap(&self) -> usize {
            self.inner.cap()
        }
        fn forward(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
            self.calls += 1;
            if self.fail_at == Some(self.calls) {
                return Err(err("injected atomic failure"));
            }
            self.inner.forward(tokens)
        }
        fn snapshot(&self) -> Result<ConvSnapshot> {
            self.snaps.set(self.snaps.get() + 1);
            self.inner.snapshot()
        }
        fn restore(&mut self, snap: &ConvSnapshot) -> Result<()> {
            self.restores += 1;
            self.inner.restore(snap)
        }
        fn one_token_forward_is_atomic(&self) -> bool {
            self.atomic
        }
        fn verify(&mut self, tokens: &[i32]) -> Result<Vec<Vec<f32>>> {
            self.calls += 1;
            if self.fail_at == Some(self.calls) {
                return Err(err("injected atomic failure"));
            }
            self.inner.verify(tokens)
        }
        fn verify_is_atomic(&self) -> bool {
            self.atomic
        }
    }

    fn snapping<'a>(
        c: &'a InklingConfig,
        s: &'a Synth,
        atomic: bool,
        fail_at: Option<usize>,
    ) -> Session<Snapping<'a>> {
        let m = RefModel::new(c, s, Emulate::default()).unwrap();
        Session::new(Snapping {
            inner: RefBackend::new(m, 256).unwrap(),
            atomic,
            snaps: std::cell::Cell::new(0),
            restores: 0,
            calls: 0,
            fail_at,
        })
        .unwrap()
    }

    /// Snapshots taken by each of the decode steps at positions `from..to`.
    fn snaps_per_step(a: &mut Session<Snapping<'_>>, from: usize, to: usize) -> Vec<usize> {
        let all = seq(to);
        a.prefill(&all[..from]).unwrap();
        (from..to)
            .map(|p| {
                let before = a.backend().snaps.get();
                a.decode_step(all[p]).unwrap();
                a.backend().snaps.get() - before
            })
            .collect()
    }

    #[test]
    fn only_an_atomic_backend_skips_the_undo_snapshot_and_only_off_checkpoints() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        // decode steps from positions 61..=65: 62, 63, 64 (ends on a
        // checkpoint), 65 (starts on one), 66
        let mut plain = snapping(&c, &s, false, None);
        assert_eq!(snaps_per_step(&mut plain, 61, 66), vec![1, 1, 2, 0, 1]);
        let mut atomic = snapping(&c, &s, true, None);
        assert_eq!(snaps_per_step(&mut atomic, 61, 66), vec![0, 0, 2, 0, 0]);
        // the same results either way
        assert_eq!(plain.logits(), atomic.logits());
        assert_eq!(
            plain.backend().inner.state(),
            atomic.backend().inner.state()
        );
        // a multi-token prefill off a checkpoint still snapshots first
        let before = atomic.backend().snaps.get();
        atomic.prefill(&seq(3)).unwrap();
        assert_eq!(atomic.backend().snaps.get() - before, 1);
    }

    #[test]
    fn a_failed_atomic_step_leaves_the_session_as_it_was_and_it_continues_exactly() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let all = seq(80);
        // call 1 prefills 70 (calls 1: 64, 2: 6); call 3 is the failing step
        let mut a = snapping(&c, &s, true, Some(3));
        a.prefill(&all[..70]).unwrap();
        let (tokens, logits) = (a.tokens().to_vec(), bits(a.logits().unwrap()));
        let state = a.backend().inner.state().clone();
        let cps = a.checkpoint_positions();
        let snaps = a.backend().snaps.get();
        let e = a.decode_step(all[70]).unwrap_err();
        assert!(e.0.contains("injected atomic"), "{e}");
        assert_eq!(a.backend().snaps.get(), snaps, "no snapshot taken");
        assert_eq!(a.backend().restores, 0, "no restore either");
        assert_eq!(a.tokens(), tokens.as_slice());
        assert_eq!(bits(a.logits().unwrap()), logits);
        assert_eq!(a.backend().inner.state(), &state);
        assert_eq!(a.checkpoint_positions(), cps);
        for t in &all[70..] {
            a.decode_step(*t).unwrap();
        }
        let mut r = session(&c, &s);
        assert_eq!(bits(a.logits().unwrap()), bits(r.prefill(&all).unwrap()));
        assert_eq!(a.backend().inner.state(), r.backend().state());
    }

    /// The contrast: a backend that does not claim atomicity gets the undo
    /// snapshot before the failing step and exactly one restore after it,
    /// and ends in the same state as the atomic one.
    #[test]
    fn a_failed_non_atomic_step_is_undone_by_exactly_one_restore() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let all = seq(80);
        let mut a = snapping(&c, &s, false, Some(3));
        a.prefill(&all[..70]).unwrap();
        let (tokens, logits) = (a.tokens().to_vec(), bits(a.logits().unwrap()));
        let state = a.backend().inner.state().clone();
        let snaps = a.backend().snaps.get();
        assert_eq!(a.backend().restores, 0);
        let e = a.decode_step(all[70]).unwrap_err();
        assert!(e.0.contains("injected atomic"), "{e}");
        assert_eq!(a.backend().snaps.get(), snaps + 1, "the undo snapshot");
        assert_eq!(a.backend().restores, 1, "exactly one restore");
        assert_eq!(a.tokens(), tokens.as_slice());
        assert_eq!(bits(a.logits().unwrap()), logits);
        assert_eq!(a.backend().inner.state(), &state);
    }
}
