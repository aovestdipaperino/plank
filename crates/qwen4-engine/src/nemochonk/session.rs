// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The `NemoChonk` CPU backend for Qwen4's [`Session`](crate::qwen4::session::Session):
//! [`NemoCpuStepper`] runs [`forward::step`] token by token over a
//! [`State`], so the session's span log, checkpoints, exact truncation by
//! checkpoint and replay, and snapshots work unchanged.
//!
//! A checkpoint ([`NemoCkpt`]) is every GDN block's recurrent state and
//! conv history plus the depth; the attention caches only grow, so
//! restoring one cuts each cache (K, V, indexer keys) back to the depth.
//!
//! The snapshot body (after the session's header, tokens and logits) is
//! this module's own little-endian layout:
//!
//! ```text
//! magic         u32   BODY_MAGIC ("NCKB")
//! version       u32   BODY_VERSION (1)
//! rows          u32   positions held (the session's row count)
//! n_layer       u32
//! gdn_heads     u32
//! gdn_dv        u32
//! gdn_dk        u32
//! conv_rows     u32   gdn_conv - 1
//! gdn_channels  u32
//! head_dim      u32
//! idx_dim       u32
//! kinds         n_layer x u32   0 = GDN, 1 = attention
//! then per block, in layer order:
//!   GDN        s     f32 [gdn_heads][gdn_dv][gdn_dk]
//!              conv  f32 [conv_rows][gdn_channels]
//!   attention  k     f32 [rows][head_dim]
//!              v     f32 [rows][head_dim]
//!              idx_k f32 [rows][idx_dim]
//! ```
//!
//! [`read_body`](NemoCpuStepper::read_body) checks the length, every word
//! above against the model, and parses the whole body into a [`State`]
//! before anything is installed. Float values are not checked: a non-finite
//! state is a valid state as far as the format goes.

use std::sync::Arc;

use super::config::{Config, Mixer};
use super::forward::{self, LayerState, State};
use super::gdn::GdnState;
use super::model::Model;
use crate::error::{Error, Result};
use crate::qwen4::payload::{self, Shape};
use crate::qwen4::pool::Pool;
use crate::qwen4::session::{Stepper, argmax};
use crate::qwen4::steering::SteeringConfig;

/// `"NCKB"` read as a little-endian u32: the body's own magic.
pub const BODY_MAGIC: u32 = 0x424B_434E;
/// The body layout's version.
pub const BODY_VERSION: u32 = 1;
/// The family tag in the session header's word 12 (`"NCK"`, 5).
pub const PAYLOAD_TAG: u32 = 0x054B_434E;
/// Fixed u32 words before the per-layer kinds.
const BODY_FIXED_WORDS: usize = 11;
const KIND_GDN: u32 = 0;
const KIND_ATTN: u32 = 1;

/// A recurrent checkpoint: each GDN block's state in layer order, and the
/// depth it was taken at.
#[derive(Debug, Clone, PartialEq)]
pub struct NemoCkpt {
    depth: usize,
    gdn: Vec<GdnState>,
}

/// The CPU backend: [`forward::step`] over a session [`State`].
#[derive(Debug)]
pub struct NemoCpuStepper {
    model: Arc<Model>,
    pool: Arc<Pool>,
    cap: usize,
    st: State,
    steering: Option<SteeringConfig>,
}

/// `v` as a header word; a value past u32 (none is) saturates, which a
/// restore then refuses as a different shape.
fn word(v: usize) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

impl NemoCpuStepper {
    /// An empty state on `model`, holding at most `cap` tokens, and never
    /// more than the header's `context_length`.
    #[must_use]
    pub fn new(model: Arc<Model>, pool: Arc<Pool>, cap: usize) -> Self {
        let cfg = model.config();
        let cap = cap.min(cfg.n_ctx);
        let st = State::new(cfg);
        Self {
            model,
            pool,
            cap,
            st,
            steering: None,
        }
    }

    /// Attaches optional directional steering to this CPU stepper.
    #[must_use]
    pub fn with_steering(mut self, steering: Option<SteeringConfig>) -> Self {
        self.steering = steering;
        self
    }

    /// The session state, for diagnostics.
    #[must_use]
    pub fn state(&self) -> &State {
        &self.st
    }

    fn cfg(&self) -> &Config {
        self.model.config()
    }
}

/// The body's fixed words for `rows` positions, in layout order.
fn body_words(c: &Config, rows: usize) -> [u32; BODY_FIXED_WORDS] {
    [
        BODY_MAGIC,
        BODY_VERSION,
        word(rows),
        word(c.n_layer),
        word(c.gdn_heads),
        word(c.gdn_dv),
        word(c.gdn_dk),
        word(c.gdn_conv.saturating_sub(1)),
        word(c.gdn_channels()),
        word(c.head_dim),
        word(c.idx_dim),
    ]
}

/// f32 values one GDN block's state and conv history hold.
fn gdn_floats(c: &Config) -> usize {
    c.gdn_heads * c.gdn_dv * c.gdn_dk + c.gdn_conv.saturating_sub(1) * c.gdn_channels()
}

/// Bytes one recurrent checkpoint holds: every GDN block's state and conv
/// history, plus the depth.
#[must_use]
pub fn ckpt_bytes(c: &Config) -> usize {
    let n_gdn = c.mixers.iter().filter(|m| **m == Mixer::Gdn).count();
    n_gdn * gdn_floats(c) * 4 + size_of::<usize>()
}

/// The body length for `rows` positions on `c`'s model.
#[must_use]
pub fn body_bytes(c: &Config, rows: usize) -> usize {
    let mut floats = 0;
    for m in &c.mixers {
        floats += match m {
            Mixer::Gdn => gdn_floats(c),
            Mixer::Attn => rows * (2 * c.head_dim + c.idx_dim),
        };
    }
    (BODY_FIXED_WORDS + c.n_layer + floats) * 4
}

/// Appends `st`'s body (the layout in the module doc). Shared by every
/// `NemoChonk` backend, so their snapshots restore into one another.
///
/// # Errors
/// An attention cache that does not hold exactly `st.pos` rows.
pub fn write_state_body(c: &Config, st: &State, out: &mut Vec<u8>) -> Result<()> {
    let rows = st.pos;
    let (hd, idx) = (c.head_dim, c.idx_dim);
    for w in body_words(c, rows) {
        payload::put_u32(out, w);
    }
    for l in &st.layers {
        payload::put_u32(
            out,
            match l {
                LayerState::Gdn(_) => KIND_GDN,
                LayerState::Attn(_) => KIND_ATTN,
            },
        );
    }
    for (il, l) in st.layers.iter().enumerate() {
        match l {
            LayerState::Gdn(g) => {
                payload::put_f32s(out, &g.s);
                payload::put_f32s(out, &g.conv);
            }
            LayerState::Attn(a) => {
                if a.k.len() != rows * hd || a.v.len() != rows * hd || a.idx_k.len() != rows * idx {
                    return Err(Error::Format(format!(
                        "nemochonk snapshot: block {il} holds {} rows for {rows}",
                        a.len(hd)
                    )));
                }
                payload::put_f32s(out, &a.k);
                payload::put_f32s(out, &a.v);
                payload::put_f32s(out, &a.idx_k);
            }
        }
    }
    Ok(())
}

/// Parses and checks a body for `rows` positions (at most `cap`) into a
/// [`State`], touching nothing else. Shared by every `NemoChonk` backend.
///
/// # Errors
/// Rows past `cap`, a wrong length, or any word that disagrees with `c`.
pub fn read_state_body(c: &Config, cap: usize, rows: usize, body: &[u8]) -> Result<State> {
    let bad = |what: &str| Error::Format(format!("nemochonk snapshot: bad {what}"));
    if rows > cap {
        return Err(Error::Format(format!(
            "nemochonk snapshot: {rows} rows past the {cap} the state holds"
        )));
    }
    if body.len() != body_bytes(c, rows) {
        return Err(bad("body length"));
    }
    let mut r = payload::Reader::new(body);
    let names = [
        "body magic",
        "body version",
        "body row count",
        "layer count",
        "GDN head count",
        "GDN value width",
        "GDN key width",
        "conv history rows",
        "GDN channels",
        "head width",
        "indexer width",
    ];
    for (want, name) in body_words(c, rows).into_iter().zip(names) {
        if r.u32()? != want {
            return Err(bad(name));
        }
    }
    for m in &c.mixers {
        let want = match m {
            Mixer::Gdn => KIND_GDN,
            Mixer::Attn => KIND_ATTN,
        };
        if r.u32()? != want {
            return Err(bad("block kind"));
        }
    }
    let (hd, idx) = (c.head_dim, c.idx_dim);
    let mut st = State::new(c);
    for l in &mut st.layers {
        match l {
            LayerState::Gdn(g) => {
                g.s = r.f32s(g.s.len())?;
                g.conv = r.f32s(g.conv.len())?;
            }
            LayerState::Attn(a) => {
                a.k = r.f32s(rows * hd)?;
                a.v = r.f32s(rows * hd)?;
                a.idx_k = r.f32s(rows * idx)?;
            }
        }
    }
    if r.remaining() != 0 {
        return Err(bad("body length"));
    }
    st.pos = rows;
    Ok(st)
}

/// The snapshot header's model shape for `c`: `hc_dim` is the
/// hyper-connection width (`n_embd * n_stream`), `head_dim` and
/// `idx_head_dim` the MQA and indexer widths, and the tag [`PAYLOAD_TAG`],
/// so neither family restores the other's blob.
#[must_use]
pub fn payload_shape(c: &Config) -> Shape {
    Shape {
        hc_dim: word(c.n_embd * c.n_stream),
        n_layer: word(c.n_layer),
        head_dim: word(c.head_dim),
        idx_head_dim: word(c.idx_dim),
        n_vocab: word(c.n_vocab),
        tag: PAYLOAD_TAG,
    }
}

impl Stepper for NemoCpuStepper {
    type Ckpt = NemoCkpt;
    type Image = State;

    fn len(&self) -> usize {
        self.st.pos
    }

    fn cap(&self) -> usize {
        self.cap
    }

    fn forward(&mut self, toks: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
        if self.st.pos + toks.len() > self.cap {
            return Err(Error::Format(format!(
                "nemochonk: {} tokens past the {} the state holds",
                self.st.pos + toks.len(),
                self.cap
            )));
        }
        let mut logits = None;
        for (i, &t) in toks.iter().enumerate() {
            let last = i + 1 == toks.len();
            logits = forward::step_with_steering(
                &self.model,
                &self.pool,
                &mut self.st,
                t,
                last && want_logits,
                self.steering.as_ref(),
            )?;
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
        if self.st.pos + n_tokens > self.cap {
            return Err(Error::Format(format!(
                "nemochonk: {} tokens past the {} the state holds",
                self.st.pos + n_tokens,
                self.cap
            )));
        }
        let dim = self.model.config().n_embd;
        if n_tokens == 0 || embd.len() != n_tokens * dim {
            return Err(Error::Format(format!(
                "nemochonk cpu vision: bad embd len {} for {n_tokens}x{dim}",
                embd.len()
            )));
        }
        let mut logits = None;
        for i in 0..n_tokens {
            let last = i + 1 == n_tokens;
            logits = forward::step_embd_with_steering(
                &self.model,
                &self.pool,
                &mut self.st,
                &embd[i * dim..(i + 1) * dim],
                last && want_logits,
                self.steering.as_ref(),
            )?;
        }
        Ok(logits)
    }

    fn forward_greedy(&mut self, tok: u32) -> Result<u32> {
        let row = self.forward(&[tok], true)?.expect("logits were asked for");
        Ok(argmax(&row))
    }

    fn save_ckpt(&self) -> Result<NemoCkpt> {
        let gdn = self
            .st
            .layers
            .iter()
            .filter_map(|l| match l {
                LayerState::Gdn(g) => Some(g.clone()),
                LayerState::Attn(_) => None,
            })
            .collect();
        Ok(NemoCkpt {
            depth: self.st.pos,
            gdn,
        })
    }

    /// Also right after a failed `forward`: a block that ran before the
    /// failure may have appended to its cache without `pos` moving, so the
    /// caches are cut by the depth, not by how much they grew.
    fn restore_ckpt(&mut self, c: &NemoCkpt) -> Result<()> {
        if c.depth > self.st.pos {
            return Err(Error::Format(format!(
                "nemochonk: checkpoint at {} is past the state's {} tokens",
                c.depth, self.st.pos
            )));
        }
        let (hd, idx) = (self.cfg().head_dim, self.cfg().idx_dim);
        let mut saved = c.gdn.iter();
        for l in &mut self.st.layers {
            match l {
                LayerState::Gdn(g) => {
                    let s = saved.next().ok_or_else(|| {
                        Error::Format("nemochonk: checkpoint of another model".into())
                    })?;
                    g.clone_from(s);
                }
                LayerState::Attn(a) => {
                    a.k.truncate(c.depth * hd);
                    a.v.truncate(c.depth * hd);
                    a.idx_k.truncate(c.depth * idx);
                }
            }
        }
        self.st.pos = c.depth;
        Ok(())
    }

    fn ckpt_depth(c: &NemoCkpt) -> usize {
        c.depth
    }

    fn ckpt_bytes(&self) -> usize {
        ckpt_bytes(self.cfg())
    }

    fn reset(&mut self) {
        self.st = State::new(self.model.config());
    }

    fn body_bytes(&self, rows: usize) -> usize {
        body_bytes(self.cfg(), rows)
    }

    fn write_body(&self, out: &mut Vec<u8>) -> Result<()> {
        write_state_body(self.cfg(), &self.st, out)
    }

    fn read_body(&self, rows: usize, body: &[u8]) -> Result<State> {
        read_state_body(self.cfg(), self.cap, rows, body)
    }

    fn install(&mut self, img: State) {
        self.st = img;
    }

    /// See [`payload_shape`].
    fn payload_shape(&self) -> Shape {
        payload_shape(self.cfg())
    }

    fn steering_variant(&self) -> String {
        self.steering
            .as_ref()
            .map_or_else(String::new, SteeringConfig::variant)
    }

    fn steering_ffn(&self) -> Option<f32> {
        self.steering.as_ref().map(SteeringConfig::ffn_scale)
    }

    fn set_steering_ffn(&mut self, scale: f32) -> Result<()> {
        let Some(sc) = &mut self.steering else {
            return Err(Error::Format(
                "nemochonk: no steering vector loaded to set ffn scale".into(),
            ));
        };
        sc.set_ffn_scale(scale)
    }

    fn set_steering_direction(&mut self, dirs: Arc<[f32]>, digest: String, ffn: f32) -> Result<()> {
        let cfg = self.cfg();
        let sc = SteeringConfig::from_dirs(dirs, cfg.n_layer, cfg.n_embd, digest, 0.0, ffn)?;
        self.steering = Some(sc);
        Ok(())
    }

    fn fork(&self, cap: usize) -> Result<Self> {
        let cap = cap.min(self.cfg().n_ctx);
        if cap < self.st.pos {
            return Err(Error::Format(format!(
                "nemochonk: fork cap {cap} is below current length {}",
                self.st.pos
            )));
        }
        Ok(Self {
            model: Arc::clone(&self.model),
            pool: Arc::clone(&self.pool),
            cap,
            st: self.st.clone(),
            steering: self.steering.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::nemochonk::toy::{self, ToyDims};
    use crate::qwen4::session::{Session, SessionConfig};

    /// A per-test toy file under the temp dir, removed on drop.
    struct TempToy(PathBuf);

    impl TempToy {
        fn new(tag: &str) -> Self {
            let p = std::env::temp_dir().join(format!(
                "nemochonk_session_{tag}_{}.gguf",
                std::process::id()
            ));
            toy::write(&p).expect("write toy");
            Self(p)
        }

        fn stepper(&self) -> NemoCpuStepper {
            let m = Arc::new(Model::open(&self.0).expect("open toy"));
            NemoCpuStepper::new(m, Arc::new(Pool::new(2)), usize::MAX)
        }
    }

    impl Drop for TempToy {
        fn drop(&mut self) {
            std::fs::remove_file(&self.0).ok();
        }
    }

    fn never() -> bool {
        false
    }

    /// 64 tokens of the toy's vocabulary, BOS first.
    fn tokens(n: usize) -> Vec<u32> {
        let mut v = vec![ToyDims::BOS];
        let mut x = 7u32;
        while v.len() < n {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            v.push(3 + (x >> 8) % 290);
        }
        v
    }

    fn session(toy: &TempToy, cfg: SessionConfig) -> Session<NemoCpuStepper> {
        Session::new(toy.stepper(), cfg).expect("session")
    }

    fn cfg(every: usize, kept: usize) -> SessionConfig {
        SessionConfig {
            ctx: 64,
            checkpoint_every: every,
            checkpoints: kept,
        }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Logits after each prefix length, from one straight token-by-token run.
    fn straight(toy: &TempToy, toks: &[u32]) -> Vec<Vec<u32>> {
        let mut s = toy.stepper();
        toks.iter()
            .map(|&t| bits(&s.forward(&[t], true).unwrap().unwrap()))
            .collect()
    }

    #[test]
    fn the_cap_is_the_context_length_at_most() {
        let toy = TempToy::new("cap");
        assert_eq!(toy.stepper().cap(), 64);
        let m = Arc::new(Model::open(&toy.0).unwrap());
        let s = NemoCpuStepper::new(m, Arc::new(Pool::new(1)), 20);
        assert_eq!(s.cap(), 20);
        let mut s = s;
        assert!(s.forward(&tokens(21), false).is_err(), "past the cap");
        assert_eq!(s.len(), 0, "refused before running");
    }

    /// (a) 30 tokens in spans of 7, a cut to 12 (from the checkpoint at 7),
    /// and the same tail again: logits bit-identical to a straight run.
    #[test]
    fn truncate_and_reprefill_matches_a_straight_run() {
        let toy = TempToy::new("truncate");
        let toks = tokens(30);
        let want = straight(&toy, &toks);
        let mut s = session(&toy, cfg(512, 8));
        let mut last = Vec::new();
        for c in toks.chunks(7) {
            let end = s.tokens().len() + c.len();
            let l = s.prefill(c, &never).unwrap().unwrap();
            assert_eq!(bits(&l), want[end - 1], "prefill to {end}");
            last = l;
        }
        assert_eq!(s.checkpoint_depths(), [7, 14, 21, 28, 30]);
        assert_eq!(s.truncate(12).unwrap(), 12);
        assert_eq!(s.last_replay(), 5, "replayed from the checkpoint at 7");
        let mid = s.prefill(&[], &never).unwrap().unwrap();
        assert_eq!(bits(&mid), want[11], "logits at the cut");
        let l = s.prefill(&toks[12..], &never).unwrap().unwrap();
        assert_eq!(bits(&l), bits(&last));
        assert_eq!(bits(&l), want[29]);
        assert_eq!(s.tokens(), &toks[..]);
        // And the state itself.
        let mut r = toy.stepper();
        r.forward(&toks, false).unwrap();
        assert_eq!(s.stepper().state(), r.state());
    }

    /// (b) A snapshot restored into a fresh session continues identically.
    #[test]
    fn snapshot_restores_into_a_fresh_session() {
        let toy = TempToy::new("snapshot");
        let toks = tokens(40);
        let mut s = session(&toy, cfg(512, 8));
        s.prefill(&toks[..9], &never).unwrap();
        s.prefill(&toks[9..20], &never).unwrap();
        s.step(toks[20]).unwrap();
        let blob = s.snapshot().unwrap();
        let header: Vec<u32> = blob[..52]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(header[11], 294, "the toy's vocabulary");
        assert_eq!(header[12], PAYLOAD_TAG);

        let mut r = session(&toy, cfg(512, 8));
        r.restore(&blob).unwrap();
        assert_eq!(r.tokens(), s.tokens());
        assert_eq!(r.spans(), s.spans());
        assert_eq!(r.stepper().state(), s.stepper().state());
        assert_eq!(r.snapshot().unwrap(), blob, "round trip is byte-exact");
        for &t in &toks[21..] {
            let a = s.step(t).unwrap();
            let b = r.step(t).unwrap();
            assert_eq!(bits(&a), bits(&b));
        }
        // A cut below the restored depth replays from zero, exactly.
        r.truncate(15).unwrap();
        assert_eq!(r.last_replay(), 15);
        s.truncate(15).unwrap();
        assert_eq!(r.stepper().state(), s.stepper().state());
    }

    /// (c) A corrupted body is refused and changes nothing.
    #[test]
    fn a_corrupted_body_is_refused_without_touching_state() {
        let toy = TempToy::new("corrupt");
        let toks = tokens(20);
        let mut src = session(&toy, cfg(512, 8));
        src.prefill(&toks[..13], &never).unwrap();
        let good = src.snapshot().unwrap();
        let rows = 13;
        let body_at = 13 * 4 + rows * 4 + ToyDims::N_VOCAB * 4;
        let st = src.stepper();
        let body_len = st.body_bytes(rows);
        let body = &good[body_at..body_at + body_len];
        assert!(st.read_body(rows, body).is_ok());

        let mut cases: Vec<(String, Vec<u8>)> = Vec::new();
        // Every fixed word and every kind word, flipped in place.
        for w in 0..BODY_FIXED_WORDS + ToyDims::N_LAYER {
            let mut b = good.clone();
            b[body_at + w * 4] ^= 1;
            cases.push((format!("body word {w}"), b));
        }
        // Token at the vocabulary size.
        let mut b = good.clone();
        b[13 * 4 + 4..13 * 4 + 8].copy_from_slice(&294u32.to_le_bytes());
        cases.push(("token 294".into(), b));
        for (name, blob) in &cases {
            let mut s = session(&toy, cfg(512, 8));
            s.prefill(&toks[..5], &never).unwrap();
            s.step(toks[5]).unwrap();
            let before = (
                s.tokens().to_vec(),
                s.spans().to_vec(),
                s.checkpoint_depths(),
                s.stepper().state().clone(),
            );
            assert!(s.restore(blob).is_err(), "{name} was accepted");
            let after = (
                s.tokens().to_vec(),
                s.spans().to_vec(),
                s.checkpoint_depths(),
                s.stepper().state().clone(),
            );
            assert_eq!(before, after, "{name} changed the session");
        }
        // read_body directly: wrong row count, short, long.
        assert!(st.read_body(rows - 1, body).is_err(), "row count");
        assert!(
            st.read_body(rows, &body[..body.len() - 4]).is_err(),
            "short"
        );
        let mut long = body.to_vec();
        long.extend_from_slice(&[0; 4]);
        assert!(st.read_body(rows, &long).is_err(), "long");
        assert!(st.read_body(65, &[]).is_err(), "rows past the cap");
    }

    /// (d) Checkpoints follow `SessionConfig`: one after each prefill, one
    /// per `checkpoint_every` steps, at most `checkpoints`, evicted by
    /// `evict_index`; and a cut restores from the newest one at or below it.
    #[test]
    fn checkpoints_are_taken_and_evicted_per_the_config() {
        let toy = TempToy::new("ckpts");
        let toks = tokens(40);
        let mut s = session(&toy, cfg(4, 3));
        s.prefill(&toks[..3], &never).unwrap();
        assert_eq!(s.checkpoint_depths(), [3]);
        for &t in &toks[3..10] {
            s.step(t).unwrap();
        }
        // Steps checkpoint once 4 past the newest: at 7 (3 + 4).
        assert_eq!(s.checkpoint_depths(), [3, 7]);
        s.prefill(&toks[10..12], &never).unwrap();
        assert_eq!(s.checkpoint_depths(), [3, 7, 12]);
        s.prefill(&toks[12..20], &never).unwrap();
        // Four over three: evict_index([3, 7, 12, 20]) drops 3 (gap 7).
        assert_eq!(s.checkpoint_depths(), [7, 12, 20]);
        for &t in &toks[20..24] {
            s.step(t).unwrap();
        }
        // 24 is taken; evict_index([7, 12, 20, 24]) drops 7 (gap 12 < 13).
        assert_eq!(s.checkpoint_depths(), [12, 20, 24]);
        assert!(
            s.stepper().ckpt_bytes() > 0,
            "a checkpoint holds the GDN states"
        );

        let want = straight(&toy, &toks[..24]);
        s.truncate(22).unwrap();
        assert_eq!(s.last_replay(), 2, "from the checkpoint at 20");
        let l = s.prefill(&toks[22..24], &never).unwrap().unwrap();
        assert_eq!(bits(&l), want[23]);
    }

    /// `step_greedy` answers the straight run's argmax, leaves no logits
    /// for `snapshot()`, and `snapshot_kv()` restores the same state.
    #[test]
    fn greedy_steps_follow_the_argmax_rule() {
        let toy = TempToy::new("greedy");
        let toks = tokens(12);
        let mut s = session(&toy, cfg(512, 8));
        s.prefill(&toks[..8], &never).unwrap();
        let mut straight_run = toy.stepper();
        straight_run.forward(&toks[..8], false).unwrap();
        for &t in &toks[8..] {
            let want = argmax(&straight_run.forward(&[t], true).unwrap().unwrap());
            assert_eq!(s.step_greedy(t).unwrap(), want);
        }
        assert!(s.snapshot().is_err(), "a greedy step reads no logits back");
        let blob = s.snapshot_kv().unwrap();
        let mut r = session(&toy, cfg(512, 8));
        r.restore(&blob).unwrap();
        assert_eq!(r.stepper().state(), straight_run.state());
    }

    /// A span that fails part way (its third token is outside the
    /// vocabulary, after two advanced the state) leaves the session as it
    /// was, through the checkpoint, and it continues exactly.
    #[test]
    fn a_failed_span_rolls_back_through_the_checkpoint() {
        let toy = TempToy::new("rollback");
        let toks = tokens(16);
        let want = straight(&toy, &toks);
        let mut s = session(&toy, cfg(512, 8));
        s.prefill(&toks[..6], &never).unwrap();
        let before = (
            s.tokens().to_vec(),
            s.spans().to_vec(),
            s.stepper().state().clone(),
        );
        let bad_vocab = u32::try_from(ToyDims::N_VOCAB).unwrap();
        let span = [toks[6], toks[7], bad_vocab];
        assert!(s.prefill(&span, &never).is_err());
        let after = (
            s.tokens().to_vec(),
            s.spans().to_vec(),
            s.stepper().state().clone(),
        );
        assert_eq!(before, after);
        let l = s.prefill(&toks[6..], &never).unwrap().unwrap();
        assert_eq!(bits(&l), want[15]);
    }

    /// `restore_ckpt` cuts each cache by the depth, so rows a failed step
    /// appended without moving `pos` are dropped too.
    #[test]
    fn restore_ckpt_cuts_caches_grown_past_pos() {
        let toy = TempToy::new("grown");
        let toks = tokens(8);
        let mut s = toy.stepper();
        s.forward(&toks[..5], false).unwrap();
        let c = s.save_ckpt().unwrap();
        let clean = s.state().clone();
        let (hd, idx) = (ToyDims::HEAD_DIM, ToyDims::IDX_DIM);
        for l in &mut s.st.layers {
            match l {
                LayerState::Attn(a) => {
                    a.k.extend(std::iter::repeat_n(1.0, hd));
                    a.v.extend(std::iter::repeat_n(1.0, hd));
                    a.idx_k.extend(std::iter::repeat_n(1.0, idx));
                }
                LayerState::Gdn(g) => g.s[0] += 1.0,
            }
        }
        s.restore_ckpt(&c).unwrap();
        assert_eq!(s.state(), &clean);
        s.forward(&toks[5..6], false).unwrap();
        assert!(s.restore_ckpt(&c).is_ok(), "an older checkpoint");
        let deeper = NemoCkpt {
            depth: 6,
            gdn: c.gdn.clone(),
        };
        assert!(s.restore_ckpt(&deeper).is_err(), "past the state");
    }

    /// The Qwen4 fake's blob and this family's are refused by each other.
    #[test]
    fn neither_family_restores_the_other() {
        use crate::qwen4::session::tests::FakeStepper;
        let toy = TempToy::new("cross");
        let mut n = session(&toy, cfg(512, 8));
        n.prefill(&tokens(6), &never).unwrap();
        let nblob = n.snapshot().unwrap();
        let mut q = Session::new(FakeStepper::new(64), cfg(512, 8)).unwrap();
        q.prefill(&[1, 2, 3], &never).unwrap();
        let qblob = q.snapshot().unwrap();
        assert!(q.restore(&nblob).is_err(), "NemoChonk into Qwen4");
        assert!(n.restore(&qblob).is_err(), "Qwen4 into NemoChonk");
        assert_eq!(n.tokens(), &tokens(6)[..]);
    }

    /// Two fan-out slots forked from a shared prefix diverge independently
    /// and match fresh single-slot runs, leaving the parent session untouched.
    #[test]
    fn fork_slots_match_fresh_runs_and_keep_parent_untouched() {
        let toy = TempToy::new("fork_cpu");
        let prefix = tokens(5);
        let suf_a = [7u32, 8];
        let suf_b = [9u32, 10, 11];
        let mut s = session(&toy, cfg(512, 8));
        s.prefill(&prefix, &never).unwrap();
        let before = (s.tokens().to_vec(), s.stepper().state().clone());

        s.fork_slots(2, 16).unwrap();
        let mut ta = s.prefill_slot(0, &suf_a).unwrap();
        let mut tb = s.prefill_slot(1, &suf_b).unwrap();
        let mut got_a = vec![ta];
        let mut got_b = vec![tb];
        for _ in 0..2 {
            let next = s.step_batch(&[(0, ta), (1, tb)]).unwrap();
            ta = next[0];
            tb = next[1];
            got_a.push(ta);
            got_b.push(tb);
        }
        s.drop_slots();
        assert_eq!(s.tokens(), before.0.as_slice());
        assert_eq!(s.stepper().state(), &before.1);

        // Fresh single-slot runs must produce the exact same greedy tokens.
        for (suf, got) in [(&suf_a[..], &got_a), (&suf_b[..], &got_b)] {
            let mut fresh = session(&toy, cfg(512, 8));
            let mut full = prefix.clone();
            full.extend_from_slice(suf);
            let mut t = argmax(&fresh.prefill(&full, &never).unwrap().unwrap());
            let mut want = vec![t];
            for _ in 0..2 {
                t = fresh.step_greedy(t).unwrap();
                want.push(t);
            }
            assert_eq!(got, &want);
        }
    }

    /// On macOS with `metal`, `NemoMetalStepper::fork` copies GPU KV/GDN state
    /// into independent slot graphs and matches fresh Metal runs.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn metal_fork_slots_match_fresh_runs() {
        use crate::metal::Context;
        use crate::metal::nemochonk::stepper::NemoMetalStepper;

        let Ok(ctx) = Context::new() else {
            return;
        };
        let path = std::env::temp_dir().join(format!(
            "nemochonk_session_fork_metal_{}.gguf",
            std::process::id()
        ));
        toy::write_with(&path, &ToyDims::metal()).expect("write metal toy");
        let toy = TempToy(path);
        let model = Model::open(&toy.0).unwrap();
        let prefix = tokens(5);
        let suf_a = [7u32, 8];
        let suf_b = [9u32, 10, 11];
        let st = NemoMetalStepper::with_chunk(Arc::clone(&ctx), &model, 64, 16).unwrap();
        let mut s = Session::new(st, cfg(512, 8)).unwrap();
        s.prefill(&prefix, &never).unwrap();
        let before_toks = s.tokens().to_vec();

        s.fork_slots(2, 16).unwrap();
        let mut ta = s.prefill_slot(0, &suf_a).unwrap();
        let mut tb = s.prefill_slot(1, &suf_b).unwrap();
        let mut got_a = vec![ta];
        let mut got_b = vec![tb];
        for _ in 0..2 {
            let next = s.step_batch(&[(0, ta), (1, tb)]).unwrap();
            ta = next[0];
            tb = next[1];
            got_a.push(ta);
            got_b.push(tb);
        }
        s.drop_slots();
        assert_eq!(s.tokens(), before_toks.as_slice());

        for (suf, got) in [(&suf_a[..], &got_a), (&suf_b[..], &got_b)] {
            let st_fresh = NemoMetalStepper::with_chunk(Arc::clone(&ctx), &model, 64, 16).unwrap();
            let mut fresh = Session::new(st_fresh, cfg(512, 8)).unwrap();
            let mut full = prefix.clone();
            full.extend_from_slice(suf);
            let mut t = argmax(&fresh.prefill(&full, &never).unwrap().unwrap());
            let mut want = vec![t];
            for _ in 0..2 {
                t = fresh.step_greedy(t).unwrap();
                want.push(t);
            }
            assert_eq!(got, &want);
        }

        // Five slots with staggered suffix lengths and a shrinking active set
        // (slots 0..5, then 1,3,4, then 3 alone), verifying the batched Metal
        // driver matches independent single-slot runs at every step.
        let suffixes: [&[u32]; 5] = [&[7], &[8, 9], &[10, 11, 12], &[13, 14], &[15, 16, 17, 18]];
        s.fork_slots(5, 24).unwrap();
        let mut cur: Vec<u32> = suffixes
            .iter()
            .enumerate()
            .map(|(i, suf)| s.prefill_slot(i, suf).unwrap())
            .collect();
        let mut traces: Vec<Vec<u32>> = cur.iter().map(|&t| vec![t]).collect();
        // Step 1: all 5 slots active.
        let all5: Vec<(usize, u32)> = cur.iter().copied().enumerate().collect();
        let next5 = s.step_batch(&all5).unwrap();
        for (i, t) in next5.into_iter().enumerate() {
            cur[i] = t;
            traces[i].push(t);
        }
        // Step 2: subset of 3 slots active (1, 3, 4).
        let sub3 = [(1, cur[1]), (3, cur[3]), (4, cur[4])];
        let next3 = s.step_batch(&sub3).unwrap();
        for ((i, _), t) in sub3.iter().zip(next3) {
            cur[*i] = t;
            traces[*i].push(t);
        }
        // Step 3: lone slot 3 active.
        let next1 = s.step_batch(&[(3, cur[3])]).unwrap();
        traces[3].push(next1[0]);
        s.drop_slots();

        for (i, suf) in suffixes.iter().enumerate() {
            let st_fresh = NemoMetalStepper::with_chunk(Arc::clone(&ctx), &model, 64, 16).unwrap();
            let mut fresh = Session::new(st_fresh, cfg(512, 8)).unwrap();
            let mut full = prefix.clone();
            full.extend_from_slice(suf);
            let mut t = argmax(&fresh.prefill(&full, &never).unwrap().unwrap());
            let mut want = vec![t];
            for _ in 1..traces[i].len() {
                t = fresh.step_greedy(t).unwrap();
                want.push(t);
            }
            assert_eq!(traces[i], want, "slot {i} diverged from single-slot Metal");
        }
    }
}
