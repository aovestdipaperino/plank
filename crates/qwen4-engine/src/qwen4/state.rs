// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The CPU session's state in the GPU's storage layout (M3).
//!
//! K and V are stored as f16 bits, rounded on write with
//! [`f16::from_f32`] exactly where `kernel_qwen4_attn_prep` stores `(half)`;
//! raw indexer keys stay f32 (`ik_cache` is `float`); a pooled block key is
//! computed once its block of 4 completes and stored f16, as
//! `kernel_qwen4_idx_block_key` does. M2's `RefState` keeps f32 and pools on
//! the fly: it is the C oracle, not a session.

use crate::quant::f16;
use crate::qwen4::Config;
use crate::qwen4::attn::IDX_DIM;
use crate::qwen4::gdn::GdnState;
use crate::qwen4::ple::PleState;

/// One attention layer's session cache in the GPU's layout: K (after norm
/// and rope) and V as f16 bits, raw indexer keys f32, pooled block keys f16
/// (one per complete block of 4). Rows are `n_head_kv * head_dim` for K/V,
/// 128 for keys.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct KvF16 {
    pub k: Vec<u16>,
    pub v: Vec<u16>,
    pub idx_k: Vec<f32>,
    pub block_k: Vec<u16>,
}

impl KvF16 {
    /// Bytes held per position, for the memory figures: K and V f16
    /// (2 x 512 values x 2 bytes), the raw key f32 (128 x 4), a quarter of
    /// a block key f16 (128 x 2 / 4). 26,240 over the 10 attention layers.
    pub const BYTES_PER_POS: usize = 2 * 2 * 512 + 512 + 64;

    /// Positions held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.idx_k.len() / IDX_DIM
    }

    /// No position held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.idx_k.is_empty()
    }

    /// Complete blocks whose pooled key is cached (`len() / 4`).
    #[must_use]
    pub fn blocks(&self) -> usize {
        self.block_k.len() / IDX_DIM
    }

    /// Values in one K (or V) row.
    fn kv_row(&self) -> usize {
        self.k.len().checked_div(self.len()).unwrap_or(0)
    }

    /// Keeps positions `0..n` and the blocks complete within them (`n / 4`);
    /// `n >= len()` changes nothing.
    pub fn truncate(&mut self, n: usize) {
        if n >= self.len() {
            return;
        }
        let row = self.kv_row();
        self.k.truncate(n * row);
        self.v.truncate(n * row);
        self.idx_k.truncate(n * IDX_DIM);
        self.block_k.truncate(n / 4 * IDX_DIM);
    }

    /// Zero-pads (or truncates) the cache so it holds exactly `n` positions,
    /// matching Metal's zero-initialized `LayerCache` when MTP starts at
    /// `idx > mtp_kv.len()` after a prompt prefill.
    pub fn zero_pad_to(&mut self, n: usize, kv_dim: usize) {
        if n < self.len() {
            self.truncate(n);
            return;
        }
        if n == self.len() {
            return;
        }
        self.k.resize(n * kv_dim, 0);
        self.v.resize(n * kv_dim, 0);
        self.idx_k.resize(n * IDX_DIM, 0.0);
        self.block_k.resize((n / 4) * IDX_DIM, 0);
    }

    /// K of position `t`, KV head `kvh`, widened: `out.len()` values from
    /// `t * row + kvh * out.len()`.
    ///
    /// # Panics
    /// If the row is outside the cache.
    pub fn k_row(&self, t: usize, kvh: usize, out: &mut [f32]) {
        widen(&self.k, t * self.kv_row() + kvh * out.len(), out);
    }

    /// V of position `t`, KV head `kvh`, widened as [`Self::k_row`].
    ///
    /// # Panics
    /// If the row is outside the cache.
    pub fn v_row(&self, t: usize, kvh: usize, out: &mut [f32]) {
        widen(&self.v, t * self.kv_row() + kvh * out.len(), out);
    }
}

fn widen(src: &[u16], start: usize, out: &mut [f32]) {
    let n = out.len();
    for (o, &h) in out.iter_mut().zip(&src[start..start + n]) {
        *o = f16::to_f32(h);
    }
}

/// The CPU session's state: M2's `RefState` with the f16 cache.
///
/// `gdn` and `kv` have one entry per trunk layer; an entry is used only by a
/// layer of its kind, and the other kind's entries stay empty.
#[derive(Debug, Clone, PartialEq)]
pub struct State {
    pub gdn: Vec<GdnState>,
    pub kv: Vec<KvF16>,
    pub mtp_kv: Option<KvF16>,
    pub mtp_pos: usize,
    pub ple: PleState,
    pub pos3: Vec<[u32; 3]>,
    pub mrope_delta: i32,
}

impl State {
    /// The state before the first token, as `RefState::new` (empty
    /// `GdnState` on attention layers, empty `KvF16` on GDN layers).
    #[must_use]
    pub fn new(cfg: &Config) -> Self {
        let n = cfg.n_trunk();
        Self {
            gdn: (0..n)
                .map(|il| {
                    if cfg.is_linear(il) {
                        GdnState::new(cfg)
                    } else {
                        GdnState {
                            s: Vec::new(),
                            hist: Vec::new(),
                        }
                    }
                })
                .collect(),
            kv: vec![KvF16::default(); n],
            mtp_kv: (cfg.n_nextn > 0).then(KvF16::default),
            mtp_pos: 0,
            ple: PleState::new(cfg),
            pos3: Vec::new(),
            mrope_delta: 0,
        }
    }

    /// Tokens consumed.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pos3.len()
    }

    /// No token consumed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pos3.is_empty()
    }

    /// The recurrent half at the current depth.
    #[must_use]
    pub fn recurrent(&self) -> Recurrent {
        Recurrent {
            depth: self.len(),
            gdn: self.gdn.clone(),
            ple: self.ple.clone(),
            mrope_delta: self.mrope_delta,
        }
    }

    /// Puts `r` back and truncates the per-position half (every `KvF16`,
    /// `pos3`) to `r.depth`.
    ///
    /// # Panics
    /// If `r.depth > self.len()` (a checkpoint from the future is a session
    /// bug).
    pub fn rewind_to(&mut self, r: &Recurrent) {
        assert!(
            r.depth <= self.len(),
            "checkpoint at {} is past the state's {} tokens",
            r.depth,
            self.len()
        );
        self.gdn.clone_from(&r.gdn);
        self.ple.clone_from(&r.ple);
        self.mrope_delta = r.mrope_delta;
        for kv in &mut self.kv {
            kv.truncate(r.depth);
        }
        if let Some(mkv) = &mut self.mtp_kv {
            mkv.truncate(r.depth);
        }
        self.mtp_pos = self.mtp_pos.min(r.depth);
        self.pos3.truncate(r.depth);
    }
}

/// What a checkpoint holds (`qwen4_graph_state_copy_set`): every GDN state
/// and conv history, the PLE state, `mrope_delta`, and the depth it was
/// taken at. Positions are not kept: they are truncatable by length.
#[derive(Debug, Clone, PartialEq)]
pub struct Recurrent {
    pub depth: usize,
    pub gdn: Vec<GdnState>,
    pub ple: PleState,
    pub mrope_delta: i32,
}

impl Recurrent {
    /// The bytes of the recurrent values (65,863,680 + 294,912 + 12 = 66,158,604 on the
    /// A3B shape, about 63.1 MiB).
    #[must_use]
    pub fn bytes(&self) -> usize {
        let gdn: usize = self.gdn.iter().map(|g| g.s.len() + g.hist.len()).sum();
        (gdn + self.ple.hist.len() + self.ple.prev.len()) * 4 + size_of::<i32>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::tests::a3b_config;

    fn pushed(n: usize) -> KvF16 {
        let mut c = KvF16::default();
        for t in 0..n {
            c.k.extend(std::iter::repeat_n(1u16, 512));
            c.v.extend(std::iter::repeat_n(2u16, 512));
            c.idx_k.extend(std::iter::repeat_n(0.5f32, 128));
            if (t + 1).is_multiple_of(4) {
                c.block_k.extend(std::iter::repeat_n(3u16, 128));
            }
        }
        c
    }

    #[test]
    fn kv_f16_len_and_blocks_agree() {
        for n in 1..=9 {
            let c = pushed(n);
            assert_eq!(c.len(), n);
            assert!(!c.is_empty());
            assert_eq!(c.blocks(), n / 4, "{n} positions");
        }
        assert!(KvF16::default().is_empty());
    }

    #[test]
    fn kv_f16_truncate_keeps_complete_blocks() {
        for n in 0..=9 {
            let mut c = pushed(9);
            c.truncate(n);
            assert_eq!(c, pushed(n), "truncate to {n}");
            assert_eq!(c.blocks(), n / 4);
        }
        let mut c = pushed(5);
        c.truncate(7);
        assert_eq!(c, pushed(5), "truncate past the end changes nothing");
    }

    /// The harness's xorshift generator (`tests/qwen4_common`'s `Rng`).
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        #[expect(
            clippy::cast_precision_loss,
            reason = "a 24-bit integer converts to f32 exactly"
        )]
        fn uniform(&mut self) -> f32 {
            (self.next() >> 40) as f32 / 8_388_608.0 - 1.0
        }

        fn fill(&mut self, v: &mut [f32]) {
            for x in v {
                *x = self.uniform();
            }
        }

        fn half(&mut self) -> u16 {
            u16::try_from(self.next() >> 48).expect("16 bits")
        }
    }

    /// Fills every recurrent value of `st` from `seed` at scale 1.
    fn fill_recurrent(st: &mut State, seed: u64) {
        let mut r = Rng(seed);
        for g in &mut st.gdn {
            r.fill(&mut g.s);
            r.fill(&mut g.hist);
        }
        r.fill(&mut st.ple.hist);
        for p in &mut st.ple.prev {
            *p = u32::try_from(r.next() % 248_320).expect("token");
        }
        st.mrope_delta = i32::try_from(r.next() % 7).expect("small") - 3;
    }

    /// Pushes `n` positions of seeded rows onto every attention layer.
    fn push_positions(st: &mut State, cfg: &Config, n: usize, seed: u64) {
        let mut r = Rng(seed);
        for _ in 0..n {
            let t = u32::try_from(st.pos3.len()).expect("pos");
            st.pos3.push([t, t, t]);
            for (il, kv) in st.kv.iter_mut().enumerate() {
                if cfg.is_linear(il) {
                    continue;
                }
                let row = cfg.n_head_kv * cfg.head_dim;
                kv.k.extend((0..row).map(|_| r.half()));
                kv.v.extend((0..row).map(|_| r.half()));
                let mut ik = vec![0.0f32; IDX_DIM];
                r.fill(&mut ik);
                kv.idx_k.extend(ik);
                if kv.len().is_multiple_of(4) {
                    kv.block_k.extend((0..IDX_DIM).map(|_| r.half()));
                }
            }
        }
    }

    #[test]
    fn recurrent_round_trip() {
        let cfg = a3b_config();
        let mut st = State::new(&cfg);
        assert!(st.is_empty());
        fill_recurrent(&mut st, 11);
        push_positions(&mut st, &cfg, 10, 21);
        let before = st.clone();
        let r = st.recurrent();
        assert_eq!(r.depth, 10);
        fill_recurrent(&mut st, 12);
        push_positions(&mut st, &cfg, 6, 22);
        assert_eq!(st.len(), 16);
        st.rewind_to(&r);
        assert_eq!(st, before);
        assert_eq!(st.len(), 10);
        for il in (0..cfg.n_trunk()).filter(|&il| !cfg.is_linear(il)) {
            assert_eq!(st.kv[il].len(), 10);
            assert_eq!(st.kv[il].blocks(), 2);
        }
    }

    #[test]
    #[should_panic(expected = "checkpoint")]
    fn rewind_to_a_deeper_checkpoint_panics() {
        let cfg = a3b_config();
        let mut st = State::new(&cfg);
        push_positions(&mut st, &cfg, 3, 1);
        let r = st.recurrent();
        State::new(&cfg).rewind_to(&r);
    }

    #[test]
    fn recurrent_bytes_on_a3b() {
        let cfg = a3b_config();
        let r = State::new(&cfg).recurrent();
        // 30 GDN layers x (state 32 x 128 x 128 + conv history 3 x 8192) f32,
        // the PLE history 9 x 8192 f32, 2 previous tokens, mrope_delta.
        let want = 30 * (32 * 128 * 128 + 3 * 8192) * 4 + 9 * 8192 * 4 + 2 * 4 + 4;
        assert_eq!(r.bytes(), want);
        assert_eq!(want, 65_863_680 + 294_912 + 12);
        assert_eq!(want, 66_158_604, "about 63.1 MiB");
    }

    #[test]
    fn kv_f16_bytes_per_position() {
        assert_eq!(KvF16::BYTES_PER_POS, 2_624);
        assert_eq!(KvF16::BYTES_PER_POS * 10, 26_240);
    }
}
