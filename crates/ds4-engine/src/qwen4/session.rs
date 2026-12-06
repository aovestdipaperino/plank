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
}
