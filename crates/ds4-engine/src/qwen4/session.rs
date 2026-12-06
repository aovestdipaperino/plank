// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The Qwen4 session (M3): a backend seam ([`Stepper`]), the CPU backend
//! ([`CpuStepper`]) over M2's forward pass with the f16 cache, and the
//! checkpoint retention rule ([`evict_index`]).

use std::sync::Arc;

use crate::error::{Error, Result};
use crate::qwen4::forward::{Forward, NoHooks};
use crate::qwen4::model::Model;
use crate::qwen4::pool::Pool;
use crate::qwen4::state::{Recurrent, State};

/// What a backend does for a session. One span at a time, in order.
pub trait Stepper: Send + std::fmt::Debug + 'static {
    /// A recurrent checkpoint; opaque so Metal can keep it in GPU buffers.
    type Ckpt: Send + std::fmt::Debug;
    /// A validated, not yet installed payload body.
    type Image: Send;
    /// Tokens the backend state holds.
    fn len(&self) -> usize;
    /// The state holds no token.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Most tokens it can hold.
    fn cap(&self) -> usize;
    /// Runs `toks` as one span at `len()`. Returns the last row's logits
    /// when `want_logits`.
    ///
    /// # Errors
    /// A backend failure; the state is then undefined until `restore_ckpt`
    /// or `reset`.
    fn forward(&mut self, toks: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>>;
    /// Runs one token and returns the argmax of its logits
    /// (`kernel_qwen4_argmax`'s rule, [`argmax`]).
    ///
    /// # Errors
    /// As [`Self::forward`].
    fn forward_greedy(&mut self, tok: u32) -> Result<u32>;
    /// The recurrent state at `len()`.
    ///
    /// # Errors
    /// A backend failure.
    fn save_ckpt(&self) -> Result<Self::Ckpt>;
    /// Restores `c` and truncates the per-position caches to its depth.
    ///
    /// # Errors
    /// A checkpoint deeper than the state, or a backend failure.
    fn restore_ckpt(&mut self, c: &Self::Ckpt) -> Result<()>;
    /// The depth `c` was taken at.
    fn ckpt_depth(c: &Self::Ckpt) -> usize;
    /// Bytes one checkpoint holds.
    fn ckpt_bytes(&self) -> usize;
    /// Empty state (depth 0).
    fn reset(&mut self);
    /// The payload body after the header, tokens and logits (C order).
    ///
    /// # Errors
    /// A backend failure.
    fn write_body(&self, out: &mut Vec<u8>) -> Result<()>;
    /// Parses and validates a body for `rows` positions without touching
    /// the state.
    ///
    /// # Errors
    /// A body of the wrong length or with values out of range.
    fn read_body(&self, rows: usize, body: &[u8]) -> Result<Self::Image>;
    /// Installs a validated image; cannot fail on a well-formed image.
    fn install(&mut self, img: Self::Image);
}

/// The CPU backend: M2's forward pass over a session [`State`].
#[derive(Debug)]
pub struct CpuStepper {
    model: Arc<Model>,
    pool: Arc<Pool>,
    yarn_factor: Option<f64>,
    cap: usize,
    st: State,
}

impl CpuStepper {
    /// An empty state on `model`, holding at most `cap` tokens.
    #[must_use]
    pub fn new(model: Arc<Model>, pool: Arc<Pool>, yarn_factor: Option<f64>, cap: usize) -> Self {
        let st = State::new(model.config());
        Self {
            model,
            pool,
            yarn_factor,
            cap,
            st,
        }
    }

    /// The session state, for diagnostics and the payload.
    #[must_use]
    pub fn state(&self) -> &State {
        &self.st
    }

    fn check_room(&self, n: usize) -> Result<()> {
        if self.st.len() + n > self.cap {
            return Err(Error::Format(format!(
                "qwen4: {} tokens past the {} the state holds",
                self.st.len() + n,
                self.cap
            )));
        }
        Ok(())
    }
}

impl Stepper for CpuStepper {
    type Ckpt = Recurrent;
    type Image = State;

    fn len(&self) -> usize {
        self.st.len()
    }

    fn cap(&self) -> usize {
        self.cap
    }

    fn forward(&mut self, toks: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
        self.check_room(toks.len())?;
        let fwd = Forward::new(&self.model, &self.pool, self.yarn_factor);
        let n_vocab = self.model.config().n_vocab;
        let mut logits = None;
        for (i, &t) in toks.iter().enumerate() {
            if want_logits && i + 1 == toks.len() {
                let mut row = vec![0.0f32; n_vocab];
                fwd.token_session(&mut self.st, t, Some(&mut row), &mut NoHooks)?;
                logits = Some(row);
            } else {
                fwd.token_session(&mut self.st, t, None, &mut NoHooks)?;
            }
        }
        Ok(logits)
    }

    fn forward_greedy(&mut self, tok: u32) -> Result<u32> {
        let row = self.forward(&[tok], true)?.expect("logits were asked for");
        Ok(argmax(&row))
    }

    fn save_ckpt(&self) -> Result<Recurrent> {
        Ok(self.st.recurrent())
    }

    fn restore_ckpt(&mut self, c: &Recurrent) -> Result<()> {
        if c.depth > self.st.len() {
            return Err(Error::Format(format!(
                "qwen4: checkpoint at {} is past the state's {} tokens",
                c.depth,
                self.st.len()
            )));
        }
        self.st.rewind_to(c);
        Ok(())
    }

    fn ckpt_depth(c: &Recurrent) -> usize {
        c.depth
    }

    fn ckpt_bytes(&self) -> usize {
        let gdn: usize = self.st.gdn.iter().map(|g| g.s.len() + g.hist.len()).sum();
        (gdn + self.st.ple.hist.len() + self.st.ple.prev.len()) * 4 + size_of::<i32>()
    }

    fn reset(&mut self) {
        self.st = State::new(self.model.config());
    }

    fn write_body(&self, _out: &mut Vec<u8>) -> Result<()> {
        Err(Error::Unsupported("qwen4 payload: Task 6".into()))
    }

    fn read_body(&self, _rows: usize, _body: &[u8]) -> Result<State> {
        Err(Error::Unsupported("qwen4 payload: Task 6".into()))
    }

    fn install(&mut self, img: State) {
        self.st = img;
    }
}

/// `kernel_qwen4_argmax` on the host: NaN is skipped, a larger value wins,
/// the lower index wins a tie, and the scan starts at (-1e30, index 0), so
/// a row with nothing above -1e30 answers 0.
///
/// # Panics
/// If the winning index does not fit u32 (no vocabulary is that large).
#[must_use]
pub fn argmax(logits: &[f32]) -> u32 {
    let (mut best, mut index) = (-1.0e30f32, 0usize);
    for (i, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        if v > best {
            best = v;
            index = i;
        }
    }
    u32::try_from(index).expect("vocabulary index fits u32")
}

/// Which checkpoint to drop when `depths` (ascending, at least 3) is over
/// capacity: the index `i` in `0..depths.len() - 2` minimising
/// `depths[i + 1] - prev(i)`, where `prev(0) = 0`; ties to the lower index.
/// The two newest are never dropped.
///
/// Removing the checkpoint whose removal leaves the smallest merged gap
/// keeps the survivors roughly evenly spaced over the whole session (plus
/// the newest two), not a ring of the latest ones.
///
/// # Panics
/// If `depths` has fewer than 3 entries.
#[must_use]
pub fn evict_index(depths: &[usize]) -> usize {
    assert!(depths.len() >= 3, "eviction needs at least 3 checkpoints");
    let mut best = (usize::MAX, 0);
    for i in 0..depths.len() - 2 {
        let prev = if i == 0 { 0 } else { depths[i - 1] };
        let gap = depths[i + 1] - prev;
        if gap < best.0 {
            best = (gap, i);
        }
    }
    best.1
}

/// A session's sizes and checkpoint policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionConfig {
    /// Most tokens the session holds.
    pub ctx: usize,
    /// A checkpoint is taken after a span once the depth is at least this
    /// far past the newest checkpoint (0 when there is none).
    pub checkpoint_every: usize,
    /// Most checkpoints kept; [`evict_index`] picks the one to drop.
    pub checkpoints: usize,
}

impl SessionConfig {
    /// The default checkpoint interval.
    pub const CHECKPOINT_EVERY: usize = 512;
    /// The default number of checkpoints kept (about 505 MiB on the CPU).
    pub const CHECKPOINTS: usize = 8;

    /// `ctx` with the two defaults.
    #[must_use]
    pub fn new(ctx: usize) -> Self {
        Self {
            ctx,
            checkpoint_every: Self::CHECKPOINT_EVERY,
            checkpoints: Self::CHECKPOINTS,
        }
    }
}

/// A Qwen4 session over a backend: the token transcript, the span log (each
/// `prefill` call one span, each `step` a span of 1), recurrent checkpoints
/// at span ends, and exact truncation by restoring the newest checkpoint at
/// or below the cut and replaying the recorded spans clipped to it.
#[derive(Debug)]
pub struct Session<S: Stepper> {
    s: S,
    cfg: SessionConfig,
    tokens: Vec<u32>,
    spans: Vec<u32>,
    ckpts: Vec<S::Ckpt>,
    logits: Option<Vec<f32>>,
    last_replay: usize,
}

/// `n` as a span length.
fn span_len(n: usize) -> u32 {
    u32::try_from(n).expect("a span fits u32")
}

impl<S: Stepper> Session<S> {
    /// An empty session on `s` (which is reset).
    ///
    /// # Errors
    /// `ctx` above the backend's `cap()`, `checkpoints < 2`, or
    /// `checkpoint_every == 0`.
    pub fn new(mut s: S, cfg: SessionConfig) -> Result<Self> {
        if cfg.ctx > s.cap() {
            return Err(Error::Format(format!(
                "qwen4 session: context {} above the backend's {}",
                cfg.ctx,
                s.cap()
            )));
        }
        if cfg.checkpoints < 2 || cfg.checkpoint_every == 0 {
            return Err(Error::Format(format!(
                "qwen4 session: needs at least 2 checkpoints and a nonzero interval, got {cfg:?}"
            )));
        }
        s.reset();
        Ok(Self {
            s,
            cfg,
            tokens: Vec::new(),
            spans: Vec::new(),
            ckpts: Vec::new(),
            logits: None,
            last_replay: 0,
        })
    }

    /// The tokens the session holds.
    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Most tokens the session holds.
    #[must_use]
    pub fn ctx(&self) -> usize {
        self.cfg.ctx
    }

    /// The span lengths, summing to `tokens().len()`.
    #[must_use]
    pub fn spans(&self) -> &[u32] {
        &self.spans
    }

    /// The depths of the checkpoints kept, ascending.
    #[must_use]
    pub fn checkpoint_depths(&self) -> Vec<usize> {
        self.ckpts.iter().map(S::ckpt_depth).collect()
    }

    /// Tokens replayed by the last `truncate` (0 for a no-op).
    #[must_use]
    pub fn last_replay(&self) -> usize {
        self.last_replay
    }

    /// The longest prefix of the first `n` tokens a cut can keep exactly:
    /// every prefix is reachable, so `min(n, len)`.
    #[must_use]
    pub fn reusable(&self, n: usize) -> usize {
        n.min(self.tokens.len())
    }

    /// The backend.
    #[must_use]
    pub fn stepper(&self) -> &S {
        &self.s
    }

    /// Keeps the first `n` tokens exactly; returns the new length. Drops
    /// every checkpoint deeper than `n`, restores the newest one left (or
    /// resets), and replays the tokens up to `n` following the recorded
    /// spans clipped to the cut; `last_replay()` reports how many.
    ///
    /// # Errors
    /// A replay failure, after which the session is empty.
    pub fn truncate(&mut self, n: usize) -> Result<usize> {
        if n >= self.tokens.len() {
            self.last_replay = 0;
            return Ok(self.tokens.len());
        }
        self.rebuild(n)?;
        Ok(n)
    }

    /// Restores the newest checkpoint at or below `n` and replays to `n`.
    /// Takes no new checkpoint. On failure the session is emptied.
    fn rebuild(&mut self, n: usize) -> Result<()> {
        self.ckpts.retain(|c| S::ckpt_depth(c) <= n);
        let c = if let Some(ck) = self.ckpts.last() {
            let depth = S::ckpt_depth(ck);
            if let Err(e) = self.s.restore_ckpt(ck) {
                self.clear();
                return Err(e);
            }
            depth
        } else {
            self.s.reset();
            0
        };
        // Clip the span log at n.
        let mut kept = Vec::with_capacity(self.spans.len());
        let mut end = 0usize;
        for &len in &self.spans {
            if end >= n {
                break;
            }
            let take = (len as usize).min(n - end);
            kept.push(span_len(take));
            end += take;
        }
        self.spans = kept;
        self.tokens.truncate(n);
        self.logits = None;
        self.last_replay = n - c;
        // Replay [c, n) span piece by span piece.
        let mut a = 0usize;
        let mut pieces = Vec::new();
        for &len in &self.spans {
            let b = a + len as usize;
            if b > c {
                pieces.push((a.max(c), b));
            }
            a = b;
        }
        let last = pieces.len();
        for (i, (from, to)) in pieces.into_iter().enumerate() {
            match self.s.forward(&self.tokens[from..to], i + 1 == last) {
                Ok(l) => {
                    if i + 1 == last {
                        self.logits = l;
                    }
                }
                Err(e) => {
                    self.clear();
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    /// Empties the session and the backend.
    fn clear(&mut self) {
        self.s.reset();
        self.tokens.clear();
        self.spans.clear();
        self.ckpts.clear();
        self.logits = None;
    }

    fn check_room(&self, n: usize) -> Result<()> {
        if self.tokens.len() + n > self.cfg.ctx {
            return Err(Error::Format(format!(
                "context full: {} + {n} tokens above the session's {}",
                self.tokens.len(),
                self.cfg.ctx
            )));
        }
        Ok(())
    }

    /// Records a span that ran, then checkpoints by the policy.
    fn after_span(&mut self, toks: &[u32], prefill: bool) -> Result<()> {
        self.tokens.extend_from_slice(toks);
        self.spans.push(span_len(toks.len()));
        let len = self.tokens.len();
        let newest = self.ckpts.last().map_or(0, S::ckpt_depth);
        if prefill || len - newest >= self.cfg.checkpoint_every {
            let c = self.s.save_ckpt()?;
            self.ckpts.push(c);
            if self.ckpts.len() > self.cfg.checkpoints {
                let i = evict_index(&self.checkpoint_depths());
                self.ckpts.remove(i);
            }
        }
        Ok(())
    }

    /// Undoes a failed span: back to `old_len` by checkpoint and replay, or
    /// empty if that fails too. Returns `e`.
    fn undo(&mut self, old_len: usize, e: Error) -> Error {
        if self.rebuild(old_len).is_err() {
            self.clear();
        }
        e
    }

    /// Runs `toks` as one span and returns its last row's logits; `None`
    /// when `interrupt()` answered true before it ran (polled once).
    ///
    /// # Errors
    /// `Error::Format("context full: ...")` before running when it would not
    /// fit; a backend failure, after which the session is back at its old
    /// length (or empty when that also failed).
    ///
    /// # Panics
    /// If the backend returns no logits for a span that asked for them.
    pub fn prefill(
        &mut self,
        toks: &[u32],
        interrupt: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<f32>>> {
        if interrupt() {
            return Ok(None);
        }
        if toks.is_empty() {
            return Ok(self.logits.clone());
        }
        self.check_room(toks.len())?;
        let old = self.tokens.len();
        let logits = match self.s.forward(toks, true) {
            Ok(l) => l.expect("a prefill asks for logits"),
            Err(e) => return Err(self.undo(old, e)),
        };
        self.logits = Some(logits.clone());
        if let Err(e) = self.after_span(toks, true) {
            return Err(self.undo(old, e));
        }
        Ok(Some(logits))
    }

    /// One token as a span of 1; returns its logits.
    ///
    /// # Errors
    /// As [`Self::prefill`].
    ///
    /// # Panics
    /// If the backend returns no logits.
    pub fn step(&mut self, tok: u32) -> Result<Vec<f32>> {
        self.check_room(1)?;
        let old = self.tokens.len();
        let logits = match self.s.forward(&[tok], true) {
            Ok(l) => l.expect("a step asks for logits"),
            Err(e) => return Err(self.undo(old, e)),
        };
        self.logits = Some(logits.clone());
        if let Err(e) = self.after_span(&[tok], false) {
            return Err(self.undo(old, e));
        }
        Ok(logits)
    }

    /// One token as a span of 1; returns the argmax of its logits, which are
    /// not read back (so a snapshot right after it is refused).
    ///
    /// # Errors
    /// As [`Self::prefill`].
    pub fn step_greedy(&mut self, tok: u32) -> Result<u32> {
        self.check_room(1)?;
        let old = self.tokens.len();
        let next = match self.s.forward_greedy(tok) {
            Ok(t) => t,
            Err(e) => return Err(self.undo(old, e)),
        };
        self.logits = None;
        if let Err(e) = self.after_span(&[tok], false) {
            return Err(self.undo(old, e));
        }
        Ok(next)
    }
}

/// The family's `truncates_exactly()` answer: false only when
/// `PLANK_QWEN4_EXACT` is exactly `"0"`. The session behaves the same
/// either way.
#[must_use]
pub fn exact_truncation_from_env() -> bool {
    std::env::var_os("PLANK_QWEN4_EXACT").is_none_or(|v| v != "0")
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A model-free backend: the state is `(len, h)`, each token folded
    /// into `h`; logits are `h` scaled plus a one-hot at `h % 4`.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) struct FakeStepper {
        pub len: usize,
        pub h: u64,
        pub cap: usize,
        /// Fail (after corrupting `h`) once a token at this depth is fed.
        pub fail_at: Option<usize>,
        /// After the first failure, fail the next `forward` call as well.
        pub fail_twice: bool,
        fail_next: bool,
    }

    impl FakeStepper {
        pub(crate) fn new(cap: usize) -> Self {
            Self {
                len: 0,
                h: 0,
                cap,
                fail_at: None,
                fail_twice: false,
                fail_next: false,
            }
        }

        fn fold(h: u64, tok: u32) -> u64 {
            h.rotate_left(5) ^ u64::from(tok).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        }

        #[expect(clippy::cast_precision_loss, reason = "a test signal")]
        pub(crate) fn logits_of(h: u64) -> Vec<f32> {
            let mut l = vec![h as f32 / 18_446_744_073_709_551_616.0 * 100.0; 4];
            l[usize::try_from(h % 4).expect("small")] += 1.0;
            l
        }

        fn fail(&mut self) -> Result<Option<Vec<f32>>> {
            self.h ^= 0xDEAD_BEEF;
            self.fail_next = self.fail_twice && !self.fail_next;
            Err(Error::Format("fake failure".into()))
        }
    }

    impl Stepper for FakeStepper {
        type Ckpt = (usize, u64);
        type Image = (usize, u64);

        fn len(&self) -> usize {
            self.len
        }

        fn cap(&self) -> usize {
            self.cap
        }

        fn forward(&mut self, toks: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
            if self.fail_next {
                self.fail_twice = false;
                return self.fail();
            }
            for &t in toks {
                if self.fail_at.is_some_and(|p| self.len >= p) {
                    self.fail_at = None;
                    return self.fail();
                }
                self.h = Self::fold(self.h, t);
                self.len += 1;
            }
            Ok(want_logits.then(|| Self::logits_of(self.h)))
        }

        fn forward_greedy(&mut self, tok: u32) -> Result<u32> {
            let l = self.forward(&[tok], true)?.expect("logits");
            Ok(argmax(&l))
        }

        fn save_ckpt(&self) -> Result<(usize, u64)> {
            Ok((self.len, self.h))
        }

        fn restore_ckpt(&mut self, c: &(usize, u64)) -> Result<()> {
            (self.len, self.h) = *c;
            Ok(())
        }

        fn ckpt_depth(c: &(usize, u64)) -> usize {
            c.0
        }

        fn ckpt_bytes(&self) -> usize {
            16
        }

        fn reset(&mut self) {
            (self.len, self.h) = (0, 0);
        }

        fn write_body(&self, out: &mut Vec<u8>) -> Result<()> {
            out.extend_from_slice(&self.h.to_le_bytes());
            Ok(())
        }

        fn read_body(&self, rows: usize, body: &[u8]) -> Result<(usize, u64)> {
            let b: [u8; 8] = body
                .try_into()
                .map_err(|_| Error::Format("fake body is not 8 bytes".into()))?;
            Ok((rows, u64::from_le_bytes(b)))
        }

        fn install(&mut self, img: (usize, u64)) {
            (self.len, self.h) = img;
        }
    }

    #[test]
    fn argmax_follows_the_kernel_rule() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, f32::NAN]), 1);
        // -1e30 ties the kernel's starting score, whose index 0 wins.
        assert_eq!(argmax(&[f32::NAN, f32::NAN, -1e30]), 0);
        assert_eq!(argmax(&[f32::NAN, f32::NAN, -1e29]), 2);
        assert_eq!(argmax(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), 0);
        assert_eq!(argmax(&[0.5, f32::INFINITY, 2.0]), 1);
    }

    #[test]
    fn evict_index_keeps_an_even_spread_and_the_newest_two() {
        let d: Vec<usize> = (1..=9).map(|k| k * 512).collect();
        assert_eq!(evict_index(&d), 0, "even gaps: the oldest goes first");
        assert_eq!(evict_index(&[3, 8, 12, 18]), 0);
        assert_eq!(evict_index(&[100, 200, 210, 300]), 1);
        let mut kept: Vec<usize> = Vec::new();
        for k in 1..=10_000usize {
            kept.push(k * 512);
            if kept.len() > 8 {
                kept.remove(evict_index(&kept));
            }
            assert!(kept.len() <= 8);
            assert!(kept.windows(2).all(|w| w[0] < w[1]), "ascending");
            if k >= 2 {
                assert_eq!(kept[kept.len() - 2..], [(k - 1) * 512, k * 512]);
            }
            if k >= 64 {
                // Not a ring of the latest 8: the oldest is far behind.
                assert!(kept[0] < (k - 32) * 512, "after {k}: {kept:?}");
            }
        }
        println!("after 10,000 insertions: {kept:?}");
    }

    #[test]
    fn fake_stepper_is_deterministic() {
        let (mut a, mut b) = (FakeStepper::new(64), FakeStepper::new(64));
        a.forward(&[1, 2, 3], false).unwrap();
        let la = a.forward(&[4], true).unwrap();
        let lb = b.forward(&[1, 2, 3, 4], true).unwrap();
        assert_eq!((a.len, a.h), (b.len, b.h));
        assert_eq!(la, lb);
    }
    fn never() -> bool {
        false
    }

    fn cfg4(ctx: usize) -> SessionConfig {
        SessionConfig {
            ctx,
            checkpoint_every: 4,
            checkpoints: 3,
        }
    }

    fn fake_session(ctx: usize) -> Session<FakeStepper> {
        Session::new(FakeStepper::new(64), cfg4(ctx)).expect("session")
    }

    /// The token at transcript position `i`.
    fn tok(i: usize) -> u32 {
        u32::try_from(i * 7 + 100).expect("small")
    }

    fn toks(a: usize, b: usize) -> Vec<u32> {
        (a..b).map(tok).collect()
    }

    /// The reference sequence: prefill 3, prefill 5, four steps, prefill 6.
    fn fed() -> Session<FakeStepper> {
        let mut s = fake_session(64);
        s.prefill(&toks(0, 3), &never).unwrap();
        s.prefill(&toks(3, 8), &never).unwrap();
        for i in 8..12 {
            s.step(tok(i)).unwrap();
        }
        s.prefill(&toks(12, 18), &never).unwrap();
        s
    }

    /// The reference spans clipped at `n`.
    fn clipped(n: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut a = 0;
        for len in [3usize, 5, 1, 1, 1, 1, 6] {
            let b = (a + len).min(n);
            if b > a {
                out.push((a, b));
            }
            a += len;
        }
        out
    }

    #[test]
    fn session_config_defaults_and_checks() {
        let c = SessionConfig::new(4096);
        assert_eq!((c.ctx, c.checkpoint_every, c.checkpoints), (4096, 512, 8));
        assert!(
            Session::new(FakeStepper::new(64), cfg4(65)).is_err(),
            "ctx above cap"
        );
        let bad = SessionConfig {
            checkpoints: 1,
            ..cfg4(64)
        };
        assert!(Session::new(FakeStepper::new(64), bad).is_err());
        let bad = SessionConfig {
            checkpoint_every: 0,
            ..cfg4(64)
        };
        assert!(Session::new(FakeStepper::new(64), bad).is_err());
    }

    #[test]
    fn prefill_records_spans_and_checkpoints() {
        let mut s = fake_session(64);
        s.prefill(&toks(0, 3), &never).unwrap();
        assert_eq!(s.checkpoint_depths(), [3]);
        s.prefill(&toks(3, 8), &never).unwrap();
        assert_eq!(s.checkpoint_depths(), [3, 8]);
        for i in 8..11 {
            s.step(tok(i)).unwrap();
            assert_eq!(s.checkpoint_depths(), [3, 8], "step {i}");
        }
        s.step(tok(11)).unwrap();
        assert_eq!(
            s.checkpoint_depths(),
            [3, 8, 12],
            "interval at the 4th step"
        );
        assert_eq!(evict_index(&[3, 8, 12, 18]), 0);
        s.prefill(&toks(12, 18), &never).unwrap();
        assert_eq!(s.spans(), [3, 5, 1, 1, 1, 1, 6]);
        assert_eq!(s.checkpoint_depths(), [8, 12, 18]);
        assert_eq!(s.tokens(), toks(0, 18));
        assert_eq!(s.stepper().len, 18);
    }

    #[test]
    fn truncate_equals_fresh_clipped_spans() {
        for n in 0..=18 {
            let mut s = fed();
            assert_eq!(s.truncate(n).unwrap(), n);
            let got = s.prefill(&[7, 7], &never).unwrap();
            let mut f = fake_session(64);
            for (a, b) in clipped(n) {
                f.prefill(&toks(a, b), &never).unwrap();
            }
            let want = f.prefill(&[7, 7], &never).unwrap();
            assert_eq!(s.stepper().h, f.stepper().h, "n {n}");
            assert_eq!(s.tokens(), f.tokens(), "n {n}");
            assert_eq!(got, want, "n {n}");
            assert_eq!(s.spans(), f.spans(), "n {n}");
        }
    }

    #[test]
    fn truncate_drops_deeper_checkpoints() {
        let mut s = fed();
        let before = s.checkpoint_depths();
        s.truncate(10).unwrap();
        assert_eq!(s.checkpoint_depths(), [8]);
        assert!(s.checkpoint_depths().iter().all(|d| before.contains(d)));
        assert_eq!(s.spans(), [3, 5, 1, 1]);
        s.truncate(30).unwrap();
        assert_eq!(s.last_replay(), 0, "truncating past the end is a no-op");
        assert_eq!(s.tokens().len(), 10);
    }

    #[test]
    fn reusable_is_min_n_len() {
        let s = fed();
        for n in [0, 1, 9, 17, 18, 19, 1000] {
            assert_eq!(s.reusable(n), n.min(18));
        }
    }

    #[test]
    fn last_replay_is_bounded_by_the_newest_checkpoint() {
        let mut s = fed();
        assert_eq!(s.checkpoint_depths(), [8, 12, 18]);
        s.truncate(14).unwrap();
        assert_eq!(s.last_replay(), 2);
        s.truncate(11).unwrap();
        assert_eq!(s.last_replay(), 3);
        assert_eq!(s.checkpoint_depths(), [8]);
        s.truncate(2).unwrap();
        assert_eq!(s.last_replay(), 2, "from zero");
        assert!(s.checkpoint_depths().is_empty());
        s.truncate(0).unwrap();
        assert_eq!(s.last_replay(), 0);
        assert_eq!((s.stepper().len, s.stepper().h), (0, 0));
    }

    #[test]
    fn interrupt_before_running_changes_nothing() {
        let mut s = fed();
        let h = s.stepper().h;
        assert_eq!(s.prefill(&[1, 2], &|| true).unwrap(), None);
        assert_eq!(s.tokens().len(), 18);
        assert_eq!(s.stepper().h, h);
        assert_eq!(s.spans().len(), 7);
    }

    #[test]
    fn context_full_is_refused_before_running() {
        let mut s = fake_session(10);
        s.prefill(&toks(0, 8), &never).unwrap();
        let h = s.stepper().h;
        let e = s.prefill(&toks(8, 11), &never).unwrap_err();
        assert!(e.to_string().contains("context full"), "{e}");
        assert_eq!((s.tokens().len(), s.stepper().h), (8, h));
        s.step(1).unwrap();
        s.step_greedy(2).unwrap();
        assert!(s.step(3).unwrap_err().to_string().contains("context full"));
        assert!(s.step_greedy(3).is_err());
        assert_eq!(s.tokens().len(), 10);
    }

    fn failing(twice: bool) -> (Session<FakeStepper>, u64, Error) {
        let mut s = fake_session(64);
        s.prefill(&toks(0, 3), &never).unwrap();
        s.step(tok(3)).unwrap();
        s.step(tok(4)).unwrap();
        assert_eq!(s.checkpoint_depths(), [3]);
        let h = s.stepper().h;
        s.s.fail_at = Some(7);
        s.s.fail_twice = twice;
        let e = s.prefill(&toks(5, 9), &never).unwrap_err();
        (s, h, e)
    }

    #[test]
    fn failed_forward_undoes_to_the_old_length() {
        let (s, h, e) = failing(false);
        assert!(e.to_string().contains("fake failure"), "{e}");
        assert_eq!(s.tokens(), toks(0, 5));
        assert_eq!(s.spans(), [3, 1, 1]);
        assert_eq!((s.stepper().len, s.stepper().h), (5, h));
        let (s, _, e) = failing(true);
        assert!(e.to_string().contains("fake failure"), "{e}");
        assert!(s.tokens().is_empty() && s.spans().is_empty());
        assert!(s.checkpoint_depths().is_empty());
        assert_eq!((s.stepper().len, s.stepper().h), (0, 0));
    }

    #[test]
    fn step_greedy_reads_no_logits() {
        let mut s = fake_session(64);
        s.prefill(&toks(0, 3), &never).unwrap();
        let mut twin = fake_session(64);
        twin.prefill(&toks(0, 3), &never).unwrap();
        for i in 3..8 {
            assert_eq!(
                s.step_greedy(tok(i)).unwrap(),
                argmax(&twin.step(tok(i)).unwrap())
            );
        }
        assert_eq!(s.spans(), twin.spans());
        assert_eq!(s.checkpoint_depths(), twin.checkpoint_depths());
    }

    /// Run in a child process by `exact_truncation_reads_the_env`, which
    /// sets the variable there (setting it here would need `unsafe`).
    #[test]
    #[ignore = "a child of exact_truncation_reads_the_env"]
    fn exact_truncation_child() {
        let want = std::env::var("QWEN4_EXACT_WANT").expect("run by the parent test");
        assert_eq!(exact_truncation_from_env().to_string(), want);
    }

    #[test]
    fn exact_truncation_reads_the_env() {
        let exe = std::env::current_exe().expect("test binary");
        for (value, want) in [
            (None, true),
            (Some("0"), false),
            (Some("1"), true),
            (Some(""), true),
        ] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args([
                "--ignored",
                "--exact",
                "qwen4::session::tests::exact_truncation_child",
            ])
            .env("QWEN4_EXACT_WANT", want.to_string());
            match value {
                Some(v) => cmd.env("PLANK_QWEN4_EXACT", v),
                None => cmd.env_remove("PLANK_QWEN4_EXACT"),
            };
            let out = cmd.output().expect("run the child");
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success(), "{value:?}: {text}");
            assert!(text.contains("1 passed"), "{value:?}: {text}");
        }
    }
}
