// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Inkling 2 behind [`NativeEngine`](crate::nativeengine::NativeEngine), over
//! `crates/inkling-engine`.
//!
//! This half is the KV-facing one: [`InklingSession`] puts one engine
//! sequence behind [`NativeSession`]. It is generic over [`InklingSeq`], so
//! the engine's owned session runs it on Metal while a scripted fake runs
//! every rule below in `cargo test --lib`, with no model and on any platform.
//!
//! Unlike gemma-engine's session, the engine's is fallible where the trait is
//! not, and keeps state a failure can corrupt:
//!
//! - its K/V is allocated for the whole context when it opens;
//! - a truncation restores the conv checkpoint at or below the cut (one every
//!   64 positions) and replays up to 64 tokens through the candle prefill.
//!   The result is within the Spec D truncation gates but **not bit-exact**,
//!   because the replay may take other kernels than the decode graph did;
//! - a prefill or a step either commits or leaves the sequence as it was, so
//!   an interrupt can only take effect between calls, never inside one;
//! - a failure that could not be undone breaks (poisons) the sequence, and a
//!   broken sequence refuses everything after.
//!
//! The session never keeps a broken sequence: the call that finds the break
//! reports it (an `Err`, or 0 from `truncate`), drops the sequence and opens
//! an empty one, so the transcript is prefilled again from the start on the
//! next pass. The token mirror always equals what the sequence holds.

use std::path::Path;
use std::sync::Arc;

use gemma_engine::Device;

use crate::engine::{EngineError, kv_debug};
use crate::nativeengine::NativeSession;

/// One Inkling sequence as the adapter needs it: the engine's owned session
/// on Metal, a scripted fake in tests.
///
/// Public only because [`InklingSession`] names it as a bound; it is not an
/// extension point.
#[doc(hidden)]
pub trait InklingSeq: Send + std::fmt::Debug + Sized + 'static {
    /// What a session is opened from (the mapped model).
    type Handle: Send + Sync + std::fmt::Debug + 'static;

    /// Opens the file for sessions on `device`.
    ///
    /// # Errors
    /// When the file is not an Inkling model this sequence can run there.
    fn load(path: &Path, device: &Device) -> Result<Arc<Self::Handle>, EngineError>;

    /// An empty sequence of at most `ctx` positions.
    ///
    /// # Errors
    /// When its state cannot be allocated.
    fn open(handle: &Arc<Self::Handle>, ctx: usize) -> Result<Self, EngineError>;

    /// The tokens the sequence holds.
    fn tokens(&self) -> &[i32];

    /// Feeds `toks` (one through the decode path) and returns the last
    /// token's logits.
    ///
    /// # Errors
    /// A device failure. After an `Err` the sequence is as before, or broken.
    fn feed(&mut self, toks: &[i32]) -> Result<Vec<f32>, String>;

    /// Keeps the first `p` tokens.
    ///
    /// # Errors
    /// A device failure. After an `Err` the sequence holds a prefix of its
    /// tokens (an earlier checkpoint), or is broken.
    fn truncate(&mut self, p: usize) -> Result<(), String>;

    /// Whether a failure left the sequence unusable.
    fn broken(&self) -> bool;

    /// The sequence as bytes for [`Self::restore`].
    ///
    /// # Errors
    /// When the state cannot be read back.
    fn snapshot(&self) -> Result<Vec<u8>, String>;

    /// Replaces the sequence with a [`Self::snapshot`].
    ///
    /// # Errors
    /// A blob of another model, format or context (nothing changed), or a
    /// failure while writing it (the sequence is broken).
    fn restore(&mut self, bytes: &[u8]) -> Result<(), String>;
}

/// What the family and its sessions share.
#[derive(Debug)]
pub struct InklingShared<H> {
    pub(crate) handle: Arc<H>,
    /// The context sessions open with (already clamped to the trained one).
    #[expect(dead_code, reason = "read by the Inkling family (Tasks 10 and 11)")]
    pub(crate) ctx: usize,
    /// K/V plus conv checkpoints, bytes per position.
    #[expect(dead_code, reason = "read by the Inkling family (Tasks 10 and 11)")]
    pub(crate) bytes_per_position: usize,
}

/// A live Inkling session behind [`NativeSession`].
#[derive(Debug)]
pub struct InklingSession<S: InklingSeq> {
    handle: Arc<S::Handle>,
    ctx: usize,
    /// `None` only after a broken sequence could not be replaced.
    seq: Option<S>,
    /// `seq`'s tokens as the trait's `u32`s.
    mirror: Vec<u32>,
}

/// `toks` as the engine's `i32` ids; an id that does not fit is an error,
/// never a wrap.
fn to_i32(toks: &[u32]) -> Result<Vec<i32>, EngineError> {
    toks.iter()
        .map(|&t| {
            i32::try_from(t)
                .map_err(|_| EngineError::new(format!("inkling: token {t} does not fit")))
        })
        .collect()
}

/// `seq`'s tokens as `u32`s, or `None` when one is negative (not a token).
fn mirror_of<S: InklingSeq>(seq: &S) -> Option<Vec<u32>> {
    seq.tokens()
        .iter()
        .map(|&t| u32::try_from(t).ok())
        .collect()
}

/// The note appended to an error whose call replaced the sequence.
const RESET_NOTE: &str = "the Inkling session was reset; the transcript will be prefilled again";

impl<S: InklingSeq> InklingSession<S> {
    /// An empty session of at most `ctx` tokens on `shared`'s model.
    ///
    /// # Errors
    /// When the sequence cannot be opened.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "called by the Inkling family (Task 10)")
    )]
    pub(crate) fn open(
        shared: &Arc<InklingShared<S::Handle>>,
        ctx: usize,
    ) -> Result<Self, EngineError> {
        Ok(Self {
            handle: shared.handle.clone(),
            ctx,
            seq: Some(S::open(&shared.handle, ctx)?),
            mirror: Vec::new(),
        })
    }

    /// Drops the sequence for a fresh, empty one. The K/V of the whole
    /// context is freed and allocated again, which is the price of a device
    /// failure. When the open fails the session holds no sequence and the
    /// next call that needs one tries again.
    fn reset(&mut self) {
        self.seq = None; // free first: two caches may not fit
        self.mirror.clear();
        kv_debug(|| "inkling: dropping the session; opening a new one".to_owned());
        match S::open(&self.handle, self.ctx) {
            Ok(seq) => self.seq = Some(seq),
            Err(e) => kv_debug(|| format!("inkling: reopening the session failed: {e}")),
        }
    }

    /// Brings the mirror in line after a failed call. A sequence that is
    /// broken, holds more than `limit` tokens or holds an id that is not a
    /// token cannot represent what the caller asked for, so it is replaced.
    /// Returns whether it was.
    fn settle(&mut self, limit: usize) -> bool {
        let held = match self.seq.as_ref() {
            None => {
                self.mirror.clear();
                return false;
            }
            Some(seq) if seq.broken() => None,
            Some(seq) => mirror_of(seq).filter(|m| m.len() <= limit),
        };
        if let Some(m) = held {
            self.mirror = m;
            false
        } else {
            self.reset();
            true
        }
    }

    /// The live sequence, opening one when a reset could not.
    ///
    /// # Errors
    /// When that open fails, or when the sequence turns out broken (it is
    /// replaced, and the caller's call is refused rather than run on an
    /// empty session it did not expect).
    fn live(&mut self) -> Result<&mut S, EngineError> {
        if self.seq.as_ref().is_some_and(InklingSeq::broken) {
            self.reset();
            return Err(EngineError::new(format!(
                "inkling: the session was broken; {RESET_NOTE}"
            )));
        }
        if self.seq.is_none() {
            let seq = S::open(&self.handle, self.ctx).map_err(|e| {
                EngineError::new(format!("inkling: the session could not be reopened: {e}"))
            })?;
            self.seq = Some(seq);
            self.mirror.clear();
        }
        self.seq
            .as_mut()
            .ok_or_else(|| EngineError::new("inkling: no session"))
    }

    /// Feeds `toks` after the mirror, refusing a context overflow and an id
    /// that does not fit before anything runs.
    fn feed(&mut self, toks: &[u32]) -> Result<Vec<f32>, EngineError> {
        let need = self.mirror.len() + toks.len();
        if need > self.ctx {
            return Err(EngineError::new(format!(
                "context full: {need} tokens > {}",
                self.ctx
            )));
        }
        let ids = to_i32(toks)?;
        let seq = self.live()?;
        match seq.feed(&ids) {
            Ok(logits) => {
                self.mirror.extend_from_slice(toks);
                debug_assert_eq!(
                    self.seq.as_ref().map(|s| s.tokens().len()),
                    Some(self.mirror.len())
                );
                Ok(logits)
            }
            Err(e) => {
                let reset = self.settle(self.ctx);
                Err(failure(&e, reset))
            }
        }
    }
}

/// An engine error, with [`RESET_NOTE`] when the call replaced the sequence.
fn failure(e: &str, reset: bool) -> EngineError {
    if reset {
        EngineError::new(format!("inkling: {e}; {RESET_NOTE}"))
    } else {
        EngineError::new(format!("inkling: {e}"))
    }
}

impl<S: InklingSeq> NativeSession for InklingSession<S> {
    fn tokens(&self) -> &[u32] {
        &self.mirror
    }

    fn ctx(&self) -> usize {
        self.ctx
    }

    fn reusable(&self, n: usize) -> usize {
        if self.seq.as_ref().is_some_and(|s| !s.broken()) {
            n.min(self.mirror.len())
        } else {
            0
        }
    }

    /// Never reports more than `n`: a failure that leaves the sequence
    /// longer than asked replaces it, so the caller never builds on a token
    /// it meant to drop.
    fn truncate(&mut self, n: usize) -> usize {
        let keep = n.min(self.mirror.len());
        if keep == self.mirror.len() {
            return keep;
        }
        let Some(seq) = self.seq.as_mut() else {
            self.mirror.clear();
            return 0;
        };
        match seq.truncate(keep) {
            Ok(()) => {
                self.mirror.truncate(keep);
                debug_assert_eq!(self.seq.as_ref().map(|s| s.tokens().len()), Some(keep));
            }
            Err(e) => {
                kv_debug(|| format!("inkling: truncate({keep}) failed: {e}"));
                self.settle(keep);
            }
        }
        self.mirror.len()
    }

    /// Polls `interrupt` once, before feeding: `NativeEngine` hands over one
    /// chunk per call, and a feed runs to its end once started.
    fn prefill(
        &mut self,
        toks: &[u32],
        interrupt: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        if interrupt() {
            return Ok(None);
        }
        self.feed(toks).map(Some)
    }

    fn step(&mut self, tok: u32) -> Result<Vec<f32>, EngineError> {
        self.feed(&[tok])
    }

    fn snapshot(&self) -> Result<Vec<u8>, EngineError> {
        let seq = self.seq.as_ref().ok_or_else(|| {
            EngineError::new("inkling: no session to snapshot (reopening it failed)")
        })?;
        seq.snapshot().map_err(|e| failure(&e, false))
    }

    fn restore(&mut self, bytes: &[u8]) -> Result<(), EngineError> {
        let seq = self.live()?;
        match seq.restore(bytes) {
            Ok(()) => match self.seq.as_ref().and_then(mirror_of) {
                Some(m) if m.len() <= self.ctx => {
                    self.mirror = m;
                    Ok(())
                }
                _ => {
                    self.reset();
                    Err(failure(
                        "the restored session does not hold valid tokens",
                        true,
                    ))
                }
            },
            Err(e) => {
                let reset = self.settle(self.ctx);
                Err(failure(&e, reset))
            }
        }
    }
}

/// A scripted [`InklingSeq`] with no model, for the adapter's tests.
#[cfg(test)]
pub(crate) mod fake {
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::path::Path;
    use std::sync::Arc;

    use gemma_engine::Device;

    use super::InklingSeq;
    use crate::engine::EngineError;

    thread_local! {
        /// Ids the fake will "predict", one per logits request, then `stop`.
        pub(crate) static SCRIPT: RefCell<VecDeque<u32>> = const { RefCell::new(VecDeque::new()) };
        /// One-shot failures, consumed by the next matching call.
        pub(crate) static FAIL: RefCell<Fail> = const {
            RefCell::new(Fail { feed: None, truncate: None, restore: None, open: false })
        };
        /// Calls seen, for assertions: ("feed", n), ("truncate", p),
        /// ("open", ctx), ("restore", n).
        pub(crate) static LOG: RefCell<Vec<(&'static str, usize)>> = const { RefCell::new(Vec::new()) };
    }

    /// How a scripted failure leaves the sequence.
    #[derive(Debug, Clone, Copy)]
    pub(crate) enum How {
        /// The call fails and the sequence is as before.
        Clean,
        /// The call fails and the sequence is broken.
        Broken,
        /// The call fails and the sequence holds its first `n` tokens (the
        /// engine fell back to an earlier checkpoint).
        Partial(usize),
    }

    /// The failures armed for the next calls.
    #[derive(Debug)]
    pub(crate) struct Fail {
        pub(crate) feed: Option<How>,
        pub(crate) truncate: Option<How>,
        pub(crate) restore: Option<How>,
        pub(crate) open: bool,
    }

    /// The fake's "model".
    #[derive(Debug)]
    pub(crate) struct FakeHandle {
        pub(crate) vocab: usize,
        pub(crate) stop: u32,
    }

    /// A sequence with no model: its logits are one-hot on the next scripted
    /// id, or on the stop id when the script is empty.
    #[derive(Debug)]
    pub(crate) struct FakeSeq {
        handle: Arc<FakeHandle>,
        ctx: usize,
        tokens: Vec<i32>,
        broken: bool,
    }

    const MAGIC: &[u8; 4] = b"FAKE";

    fn log(what: &'static str, n: usize) {
        LOG.with_borrow_mut(|l| l.push((what, n)));
    }

    /// Applies an armed failure: `Some(err)` when the call must fail.
    fn apply(seq: &mut FakeSeq, how: Option<How>, what: &str) -> Option<String> {
        match how? {
            How::Clean => {}
            How::Broken => seq.broken = true,
            How::Partial(n) => seq.tokens.truncate(n),
        }
        Some(format!("fake {what} failed"))
    }

    impl InklingSeq for FakeSeq {
        type Handle = FakeHandle;

        fn load(path: &Path, _device: &Device) -> Result<Arc<FakeHandle>, EngineError> {
            let file = flint_engine::file::GgufFile::open(path)
                .map_err(|e| EngineError::new(format!("{}: {e}", path.display())))?;
            let tok = inkling_engine::tokenizer::InklingTokenizer::from_header(&file.header)
                .map_err(|e| EngineError::new(e.to_string()))?;
            Ok(Arc::new(FakeHandle {
                vocab: tok.vocab_size(),
                stop: tok.eos(),
            }))
        }

        fn open(handle: &Arc<FakeHandle>, ctx: usize) -> Result<Self, EngineError> {
            log("open", ctx);
            if FAIL.with_borrow_mut(|f| std::mem::take(&mut f.open)) {
                return Err(EngineError::new("fake open failed"));
            }
            Ok(Self {
                handle: handle.clone(),
                ctx,
                tokens: Vec::new(),
                broken: false,
            })
        }

        fn tokens(&self) -> &[i32] {
            &self.tokens
        }

        fn feed(&mut self, toks: &[i32]) -> Result<Vec<f32>, String> {
            log("feed", toks.len());
            if let Some(e) = apply(self, FAIL.with_borrow_mut(|f| f.feed.take()), "feed") {
                return Err(e);
            }
            if self.broken {
                return Err("the session is broken".to_owned());
            }
            if self.tokens.len() + toks.len() > self.ctx {
                return Err("fake: past the context".to_owned());
            }
            self.tokens.extend_from_slice(toks);
            let next = SCRIPT
                .with_borrow_mut(VecDeque::pop_front)
                .unwrap_or(self.handle.stop);
            let mut logits = vec![0.0; self.handle.vocab];
            if let Some(l) = usize::try_from(next).ok().and_then(|i| logits.get_mut(i)) {
                *l = 1.0;
            }
            Ok(logits)
        }

        fn truncate(&mut self, p: usize) -> Result<(), String> {
            log("truncate", p);
            if let Some(e) = apply(
                self,
                FAIL.with_borrow_mut(|f| f.truncate.take()),
                "truncate",
            ) {
                return Err(e);
            }
            if self.broken {
                return Err("the session is broken".to_owned());
            }
            if p > self.tokens.len() {
                return Err(format!(
                    "cannot truncate {} tokens to {p}",
                    self.tokens.len()
                ));
            }
            self.tokens.truncate(p);
            Ok(())
        }

        fn broken(&self) -> bool {
            self.broken
        }

        fn snapshot(&self) -> Result<Vec<u8>, String> {
            if self.broken {
                return Err("the session is broken".to_owned());
            }
            let mut out = MAGIC.to_vec();
            for t in &self.tokens {
                out.extend_from_slice(&t.to_le_bytes());
            }
            Ok(out)
        }

        fn restore(&mut self, bytes: &[u8]) -> Result<(), String> {
            let body = bytes
                .strip_prefix(MAGIC.as_slice())
                .filter(|b| b.len().is_multiple_of(4))
                .ok_or("snapshot: not a fake blob")?;
            let n = body.len() / 4;
            log("restore", n);
            if n > self.ctx {
                return Err(format!("snapshot: {n} tokens > {}", self.ctx));
            }
            if let Some(e) = apply(self, FAIL.with_borrow_mut(|f| f.restore.take()), "restore") {
                return Err(e);
            }
            if self.broken {
                return Err("the session is broken".to_owned());
            }
            self.tokens = body
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c))
                .collect();
            Ok(())
        }
    }

    /// Sets the ids the next logits requests answer.
    pub(crate) fn script(ids: &[u32]) {
        SCRIPT.with_borrow_mut(|s| *s = ids.iter().copied().collect());
    }

    /// Arms one failure of the next `feed`.
    pub(crate) fn fail_feed(how: How) {
        FAIL.with_borrow_mut(|f| f.feed = Some(how));
    }

    /// Arms one failure of the next `truncate`.
    pub(crate) fn fail_truncate(how: How) {
        FAIL.with_borrow_mut(|f| f.truncate = Some(how));
    }

    /// Arms one failure of the next `restore` that passes the blob checks.
    pub(crate) fn fail_restore(how: How) {
        FAIL.with_borrow_mut(|f| f.restore = Some(how));
    }

    /// Arms one failure of the next `open`.
    pub(crate) fn fail_open() {
        FAIL.with_borrow_mut(|f| f.open = true);
    }

    /// The calls seen since the last take.
    pub(crate) fn take_log() -> Vec<(&'static str, usize)> {
        LOG.with_borrow_mut(std::mem::take)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::sync::Arc;

    use super::fake::{self, FakeHandle, FakeSeq, How};
    use super::{InklingSeq, InklingSession, InklingShared};
    use crate::nativeengine::NativeSession;

    fn shared(ctx: usize) -> Arc<InklingShared<FakeHandle>> {
        Arc::new(InklingShared {
            handle: Arc::new(FakeHandle {
                vocab: 16,
                stop: 15,
            }),
            ctx,
            bytes_per_position: 1,
        })
    }

    fn session(ctx: usize) -> InklingSession<FakeSeq> {
        fake::take_log();
        InklingSession::<FakeSeq>::open(&shared(ctx), ctx).unwrap()
    }

    /// The invariant every rule keeps: no broken sequence is held, and the
    /// mirror is exactly what the sequence holds.
    fn assert_honest(s: &InklingSession<FakeSeq>) {
        match s.seq.as_ref() {
            None => assert!(s.mirror.is_empty()),
            Some(seq) => {
                assert!(!seq.broken(), "a broken sequence was kept");
                let held: Vec<u32> = seq.tokens().iter().map(|&t| t.cast_unsigned()).collect();
                assert_eq!(s.mirror, held);
            }
        }
    }

    fn argmax(logits: &[f32]) -> usize {
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap()
    }

    #[test]
    fn the_mirror_follows_prefill_step_and_truncate() {
        let mut s = session(32);
        assert!(s.prefill(&[1, 2, 3], &|| false).unwrap().is_some());
        s.step(4).unwrap();
        assert_eq!(s.tokens(), &[1, 2, 3, 4]);
        assert_eq!((s.ctx(), s.reusable(2), s.reusable(9)), (32, 2, 4));
        assert_eq!(s.truncate(9), 4, "past the end keeps everything");
        assert_eq!(s.truncate(2), 2);
        assert_eq!(s.tokens(), &[1, 2]);
        assert_eq!(s.truncate(0), 0);
        assert!(s.tokens().is_empty());
        assert_honest(&s);
    }

    #[test]
    fn the_fake_answers_the_script_then_stop() {
        let mut s = session(32);
        fake::script(&[5, 7]);
        assert_eq!(argmax(&s.prefill(&[1, 2], &|| false).unwrap().unwrap()), 5);
        assert_eq!(argmax(&s.step(5).unwrap()), 7);
        let last = s.step(7).unwrap();
        assert_eq!((last.len(), argmax(&last)), (16, 15));
    }

    #[test]
    fn an_interrupt_before_a_chunk_feeds_nothing() {
        let mut s = session(32);
        assert!(s.prefill(&[1, 2], &|| true).unwrap().is_none());
        assert!(s.tokens().is_empty());
        assert!(fake::take_log().iter().all(|(what, _)| *what != "feed"));
    }

    #[test]
    fn an_interrupt_takes_effect_only_between_calls() {
        let mut s = session(32);
        fake::take_log();
        let polls = Cell::new(0);
        // false at the first poll, true at every later one: a Ctrl-C that
        // arrives while the first chunk runs
        let interrupt = || {
            polls.set(polls.get() + 1);
            polls.get() > 1
        };
        let first = s.prefill(&[1, 2, 3], &interrupt).unwrap();
        assert!(first.is_some(), "a started feed runs to its end");
        assert_eq!((polls.get(), s.tokens()), (1, &[1, 2, 3][..]));
        assert_eq!(fake::take_log(), [("feed", 3)]);
        assert!(s.prefill(&[4, 5], &interrupt).unwrap().is_none());
        assert_eq!(polls.get(), 2);
        assert_eq!(s.tokens(), &[1, 2, 3], "the next chunk is not fed");
        assert!(fake::take_log().is_empty());
        assert_honest(&s);
    }

    #[test]
    fn a_full_context_is_refused_before_feeding() {
        let mut s = session(3);
        let e = s.prefill(&[1, 2, 3, 4], &|| false).unwrap_err();
        assert_eq!(e.to_string(), "context full: 4 tokens > 3");
        assert!(s.tokens().is_empty());
        assert!(fake::take_log().iter().all(|(what, _)| *what != "feed"));
    }

    #[test]
    fn a_token_that_does_not_fit_is_refused_never_wrapped() {
        let mut s = session(32);
        s.prefill(&[1], &|| false).unwrap();
        fake::take_log();
        let e = s.prefill(&[2, u32::MAX], &|| false).unwrap_err();
        assert!(e.to_string().contains("does not fit"), "{e}");
        assert!(s.step(1 << 31).is_err());
        assert_eq!(s.tokens(), &[1]);
        assert!(fake::take_log().is_empty(), "nothing reached the sequence");
    }

    #[test]
    fn a_clean_feed_failure_changes_nothing() {
        let mut s = session(32);
        s.prefill(&[1, 2], &|| false).unwrap();
        fake::fail_feed(How::Clean);
        assert!(s.step(3).is_err());
        assert_eq!(s.tokens(), &[1, 2]);
        assert_honest(&s);
        s.step(3).unwrap();
        assert_eq!(s.tokens(), &[1, 2, 3]);
    }

    #[test]
    fn a_broken_sequence_is_replaced_and_the_session_starts_empty() {
        let mut s = session(32);
        s.prefill(&[1, 2, 3], &|| false).unwrap();
        fake::fail_feed(How::Broken);
        let e = s.step(4).unwrap_err();
        assert!(e.to_string().contains("reset"), "the error says so: {e}");
        assert!(
            s.tokens().is_empty(),
            "the state is gone, and the mirror says so"
        );
        assert_eq!(s.reusable(3), 0);
        assert!(fake::take_log().contains(&("open", 32)));
        assert_honest(&s);
        s.prefill(&[1, 2, 3, 4], &|| false).unwrap();
        assert_eq!(s.tokens(), &[1, 2, 3, 4]);
    }

    #[test]
    fn a_truncation_that_breaks_the_sequence_returns_zero() {
        let mut s = session(32);
        s.prefill(&[1, 2, 3], &|| false).unwrap();
        fake::fail_truncate(How::Broken);
        assert_eq!(s.truncate(2), 0);
        assert!(s.tokens().is_empty());
        assert_honest(&s);
        s.prefill(&[9], &|| false).unwrap();
    }

    #[test]
    fn a_clean_truncation_failure_reports_what_the_sequence_still_holds() {
        let mut s = session(32);
        s.prefill(&[1, 2, 3], &|| false).unwrap();
        fake::fail_truncate(How::Clean);
        let kept = s.truncate(2);
        assert_eq!(kept, s.tokens().len());
        // the sequence still holds 3 tokens, more than asked: it cannot
        // stand for the first 2, so it is replaced rather than reported
        assert!(kept <= 2, "never more than asked: {kept}");
        assert_honest(&s);
    }

    #[test]
    fn a_truncation_that_falls_back_to_a_checkpoint_keeps_that_prefix() {
        let mut s = session(32);
        s.prefill(&[1, 2, 3, 4], &|| false).unwrap();
        fake::take_log();
        fake::fail_truncate(How::Partial(1));
        assert_eq!(s.truncate(3), 1);
        assert_eq!(s.tokens(), &[1]);
        assert_eq!(fake::take_log(), [("truncate", 3)], "no reopen");
        assert_honest(&s);
        s.prefill(&[2, 3], &|| false).unwrap();
        assert_eq!(s.tokens(), &[1, 2, 3]);
    }

    #[test]
    fn a_feed_failure_that_leaves_a_prefix_is_mirrored() {
        let mut s = session(32);
        s.prefill(&[1, 2, 3], &|| false).unwrap();
        fake::fail_feed(How::Partial(2));
        assert!(s.prefill(&[4], &|| false).is_err());
        assert_eq!(s.tokens(), &[1, 2]);
        assert_honest(&s);
    }

    #[test]
    fn a_snapshot_restores_into_another_session_and_a_bad_one_is_refused() {
        let mut a = session(32);
        a.prefill(&[1, 2, 3], &|| false).unwrap();
        let blob = a.snapshot().unwrap();
        let mut b = session(32);
        b.prefill(&[7], &|| false).unwrap();
        b.restore(&blob).unwrap();
        assert_eq!(b.tokens(), &[1, 2, 3]);
        assert!(b.restore(b"nope").is_err());
        assert_eq!(b.tokens(), &[1, 2, 3], "a refused blob changes nothing");
        assert_honest(&b);
        let mut small = session(2);
        assert!(small.restore(&blob).is_err());
        assert!(small.tokens().is_empty());
    }

    #[test]
    fn a_restore_that_breaks_the_sequence_recovers_empty() {
        let mut a = session(32);
        a.prefill(&[1, 2, 3], &|| false).unwrap();
        let blob = a.snapshot().unwrap();
        let mut b = session(32);
        b.prefill(&[7, 8], &|| false).unwrap();
        fake::take_log();
        fake::fail_restore(How::Broken);
        let e = b.restore(&blob).unwrap_err();
        assert!(e.to_string().contains("reset"), "{e}");
        assert!(b.tokens().is_empty());
        assert!(fake::take_log().contains(&("open", 32)));
        assert_honest(&b);
        b.restore(&blob).unwrap();
        assert_eq!(b.tokens(), &[1, 2, 3]);
    }

    #[test]
    fn a_session_whose_reopen_failed_tries_again_on_the_next_prefill() {
        let mut s = session(32);
        s.prefill(&[1], &|| false).unwrap();
        fake::fail_feed(How::Broken);
        fake::fail_open();
        assert!(s.step(2).is_err());
        assert_eq!(s.truncate(0), 0);
        s.prefill(&[1, 2], &|| false).unwrap(); // opens again
        assert_eq!(s.tokens(), &[1, 2]);
    }

    #[test]
    fn without_a_sequence_every_call_fails_until_an_open_succeeds() {
        let mut s = session(32);
        s.prefill(&[1, 2], &|| false).unwrap();
        let blob = s.snapshot().unwrap();
        fake::fail_feed(How::Broken);
        fake::fail_open();
        assert!(s.step(3).is_err());
        assert!(s.seq.is_none());
        assert_honest(&s);
        assert_eq!((s.reusable(2), s.truncate(1), s.tokens().len()), (0, 0, 0));
        assert!(s.snapshot().is_err());
        fake::fail_open();
        let e = s.prefill(&[1], &|| false).unwrap_err();
        assert!(e.to_string().contains("reopened"), "{e}");
        fake::fail_open();
        assert!(s.step(1).is_err());
        fake::fail_open();
        assert!(s.restore(&blob).is_err());
        assert!(s.seq.is_none() && s.tokens().is_empty());
        // the open succeeds now: the restore runs on the fresh sequence
        s.restore(&blob).unwrap();
        assert_eq!(s.tokens(), &[1, 2]);
        assert_honest(&s);
    }

    #[test]
    fn a_failed_first_open_is_an_error() {
        fake::fail_open();
        assert!(InklingSession::<FakeSeq>::open(&shared(8), 8).is_err());
    }

    #[test]
    fn the_fake_loads_its_handle_from_a_gguf_header() {
        let path =
            std::env::temp_dir().join(format!("plank-inkling-fake-{}.gguf", std::process::id()));
        std::fs::write(&path, inkling_engine::testgguf::tiny_chat_header()).unwrap();
        let loaded = FakeSeq::load(&path, &gemma_engine::Device::Cpu);
        std::fs::remove_file(&path).ok();
        let h = loaded.unwrap();
        assert!(
            h.vocab > 0 && usize::try_from(h.stop).unwrap() < h.vocab,
            "{h:?}"
        );
        assert!(FakeSeq::load(&path, &gemma_engine::Device::Cpu).is_err());
    }
}
