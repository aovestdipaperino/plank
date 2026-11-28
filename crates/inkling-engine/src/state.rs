//! What a sequence carries between forward calls: the KV of every cache
//! slot and the short-conv history of its four streams. The block bank and
//! the message bank are per token and never persist.

use crate::config::InklingConfig;
use crate::{Result, err};

/// Conv streams per slot: K, V, post-attention, post-FFN.
pub const STREAMS: usize = 4;

/// Channels of each stream: K and V are `kv_heads * head_dim`, the two
/// post convs `hidden`.
#[must_use]
pub fn stream_widths(c: &InklingConfig) -> [usize; STREAMS] {
    let kv = c.kv_heads * c.head_dim;
    [kv, kv, c.hidden, c.hidden]
}

/// The last `conv_len - 1` raw inputs of each stream, `[(conv_len-1)][channels]`,
/// oldest first.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvState {
    pub hist: [Vec<f32>; STREAMS],
}

impl ConvState {
    /// All zeros: a sequence before its first token.
    #[must_use]
    pub fn new(c: &InklingConfig) -> Self {
        let past = c.conv_len.saturating_sub(1);
        let w = stream_widths(c);
        Self {
            hist: std::array::from_fn(|s| vec![0.0; past * w[s]]),
        }
    }
}

/// One slot: K and V rows per position (`[pos][kv_heads * head_dim]`, after
/// the conv and the clip or norm), and its conv history.
#[derive(Debug, Clone, PartialEq)]
pub struct SlotState {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub conv: ConvState,
}

/// Every slot's state at position `pos`; at most `cap` positions.
///
/// Every slot keeps all `pos` KV rows, sliding-window slots included (the
/// window is applied when attending). That is what makes truncation to any
/// earlier position exact; a ring of the last 1024 positions could not
/// truncate exactly once the sequence is longer than the window.
#[derive(Debug, Clone, PartialEq)]
pub struct State {
    pub pos: usize,
    pub cap: usize,
    /// `kv_heads * head_dim`, the width of one K or V row.
    pub kv_w: usize,
    pub slots: Vec<SlotState>,
}

/// The conv history of every slot at position `pos`: with the KV truncated
/// to `pos`, all a sequence needs to continue from there.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvSnapshot {
    pub pos: usize,
    pub slots: Vec<ConvState>,
}

impl ConvSnapshot {
    /// Bytes the snapshot holds as f32.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.slots
            .iter()
            .flat_map(|s| s.hist.iter())
            .map(|h| h.len() * 4)
            .sum()
    }
}

/// The error for `tokens` more positions at `pos` in a context of `cap`.
pub(crate) fn context_exceeded(tokens: usize, pos: usize, cap: usize) -> crate::Error {
    let (s, v) = if tokens == 1 { ("", "s") } else { ("s", "") };
    err(format!(
        "{tokens} more token{s} at position {pos} exceed{v} the context of {cap}"
    ))
}

impl State {
    /// An empty sequence of at most `cap` positions.
    ///
    /// # Errors
    /// `cap` zero or above the trained context.
    pub fn new(c: &InklingConfig, cap: usize) -> Result<Self> {
        if cap == 0 || cap > c.context_length {
            return Err(err(format!(
                "a context of {cap} positions is outside 1..={}, the trained context",
                c.context_length
            )));
        }
        let slot = SlotState {
            k: Vec::new(),
            v: Vec::new(),
            conv: ConvState::new(c),
        };
        Ok(Self {
            pos: 0,
            cap,
            kv_w: c.kv_heads * c.head_dim,
            slots: vec![slot; c.slots],
        })
    }

    /// Refuses `tokens` more positions when they would pass `cap`.
    ///
    /// # Errors
    /// The sequence would exceed its context.
    pub fn ensure_room(&self, tokens: usize) -> Result<()> {
        if self
            .pos
            .checked_add(tokens)
            .is_none_or(|end| end > self.cap)
        {
            return Err(context_exceeded(tokens, self.pos, self.cap));
        }
        Ok(())
    }

    #[must_use]
    pub fn snapshot(&self) -> ConvSnapshot {
        ConvSnapshot {
            pos: self.pos,
            slots: self.slots.iter().map(|s| s.conv.clone()).collect(),
        }
    }

    /// Back to `snap.pos`: KV rows past it dropped, conv history replaced.
    ///
    /// # Errors
    /// A snapshot past the current position or of another slot count or
    /// stream size.
    pub fn restore(&mut self, snap: &ConvSnapshot) -> Result<()> {
        if snap.pos > self.pos || snap.slots.len() != self.slots.len() {
            return Err(err(format!(
                "cannot restore a snapshot at {} over {} slots into a state at {} over {}",
                snap.pos,
                snap.slots.len(),
                self.pos,
                self.slots.len()
            )));
        }
        for (s, c) in self.slots.iter().zip(&snap.slots) {
            if s.conv
                .hist
                .iter()
                .zip(&c.hist)
                .any(|(a, b)| a.len() != b.len())
            {
                return Err(err("a snapshot's conv history has another size"));
            }
        }
        // KV rows past `snap.pos` go, including any a failed forward call
        // appended for positions it never committed (`pos` was not advanced)
        for (s, c) in self.slots.iter_mut().zip(&snap.slots) {
            s.k.truncate(snap.pos * self.kv_w);
            s.v.truncate(snap.pos * self.kv_w);
            s.conv = c.clone();
        }
        self.pos = snap.pos;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reflayer0::tests::tiny_cfg;

    fn real_cfg() -> InklingConfig {
        let mut c = tiny_cfg();
        c.hidden = 2304;
        c.kv_heads = 8;
        c.head_dim = 128;
        c.conv_len = 4;
        c.slots = 48;
        c.context_length = 1 << 20;
        c
    }

    #[test]
    fn a_real_snapshot_is_3_83_mb() {
        let s = State::new(&real_cfg(), 8).unwrap().snapshot();
        assert_eq!(s.byte_len(), (1024 + 1024 + 2304 + 2304) * 3 * 48 * 4);
        assert_eq!(s.byte_len(), 3_833_856);
    }

    #[test]
    fn capacity_is_checked_against_the_trained_context() {
        let c = tiny_cfg();
        assert!(State::new(&c, 0).is_err());
        assert!(State::new(&c, c.context_length + 1).is_err());
        let st = State::new(&c, 4).unwrap();
        assert!(st.ensure_room(4).is_ok());
        let e = st.ensure_room(5).unwrap_err();
        assert!(e.0.contains("context"), "{e}");
        // pos + tokens would overflow: an error, not a panic or a wrap
        let mut far = State::new(&c, 4).unwrap();
        far.pos = 2;
        assert!(far.ensure_room(usize::MAX).is_err());
        assert!(far.ensure_room(usize::MAX - 1).is_err());
    }

    #[test]
    fn restore_drops_kv_past_the_snapshot_and_sets_the_conv() {
        let c = tiny_cfg();
        let mut st = State::new(&c, 8).unwrap();
        let kv_w = c.kv_heads * c.head_dim;
        let snap = st.snapshot();
        st.pos = 3;
        for s in &mut st.slots {
            s.k = vec![1.0; 3 * kv_w];
            s.v = vec![2.0; 3 * kv_w];
            s.conv.hist[0].fill(9.0);
        }
        st.restore(&snap).unwrap();
        assert_eq!(st.pos, 0);
        assert!(st.slots.iter().all(|s| s.k.is_empty() && s.v.is_empty()));
        assert!(
            st.slots
                .iter()
                .all(|s| s.conv.hist[0].iter().all(|v| *v == 0.0))
        );
    }

    #[test]
    fn a_snapshot_from_the_future_or_another_shape_is_refused() {
        let c = tiny_cfg();
        let mut st = State::new(&c, 8).unwrap();
        let mut snap = st.snapshot();
        snap.pos = 5;
        assert!(st.restore(&snap).is_err());
        let mut short = st.snapshot();
        short.slots.pop();
        assert!(st.restore(&short).is_err());
        st.pos = 0;
    }
}
