// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The Qwen4 session (M3): a backend seam ([`Stepper`]), the CPU backend
//! ([`CpuStepper`]) over M2's forward pass with the f16 cache, the
//! checkpoint retention rule ([`evict_index`]), and [`Session`]: the span
//! log, recurrent checkpoints, exact truncation by replay, and snapshots in
//! the C payload layout ([`payload`]).
//!
//! plank's `Qwen4Session: NativeSession` (M5, `src/qwen4engine.rs`) wraps a
//! `Session` one for one; `native_engine_call_sequence` checks the calls
//! `NativeEngine::generate` makes against it:
//!
//! | `NativeSession` | `Session` | note |
//! |---|---|---|
//! | `tokens()` | `tokens()` | |
//! | `ctx()` | `ctx()` | |
//! | `reusable(n)` | `reusable(n)` | `min(n, len)` |
//! | `truncate(n) -> usize` | `truncate(n)` | on `Err`: log through `kv_debug`, return `tokens().len()` (0: the session emptied itself) |
//! | `prefill(toks, interrupt)` | `prefill(toks, interrupt)` | errors mapped with `EngineError::new(format!("qwen4: {e}"))` |
//! | `step(tok)` | `step(tok)` | |
//! | `step_greedy(tok)` | `step_greedy(tok).map(Some)` | |
//! | `snapshot()` / `restore(b)` | `snapshot()` / `restore(b)` | |
//! | `supports_spec`, `spec_*` | defaults | M7 |
//! | family `truncates_exactly()` | `exact_truncation_from_env()` | |
//! | family `prefill_chunk(keys)` | `2048` on the CPU; M4b decides the Metal value | |
//! | family `kv_bytes_per_token` | `KvF16::BYTES_PER_POS * 10` = 26,240 | |

use std::sync::Arc;

use crate::error::{Error, Result};
use crate::qwen4::forward::{Forward, NoHooks};
use crate::qwen4::model::Model;
use crate::qwen4::mtp;
use crate::qwen4::payload::{self, PAYLOAD_HEADER_WORDS, PAYLOAD_MAGIC, PAYLOAD_VERSION};
use crate::qwen4::pool::Pool;
use crate::qwen4::state::{Recurrent, State};
use crate::qwen4::steering::SteeringConfig;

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
    /// Runs a visual embedding span `[n_tokens × n_embd]` starting at `len()`.
    /// `grid_w` and `grid_h` give the 2D M-RoPE grid (ignored on 1D-RoPE
    /// backends); `placeholder_tok` is fed to PLE tables (Qwen4 `<|image_pad|>`).
    ///
    /// # Errors
    /// `Error::Unsupported` on backends without multimodal prefill, or a
    /// backend failure.
    fn forward_vision(
        &mut self,
        _embd: &[f32],
        _n_tokens: usize,
        _grid_w: u32,
        _grid_h: u32,
        _placeholder_tok: u32,
        _want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        Err(Error::Unsupported(
            "vision prefill is not supported by this backend".into(),
        ))
    }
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
    /// The length of the payload body for `rows` positions.
    fn body_bytes(&self, rows: usize) -> usize;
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
    /// The model shape the session's snapshot header carries and a restore
    /// requires: its `n_vocab` sizes the logits section and bounds every
    /// token id, its `tag` names the family. The default is Qwen4's
    /// ([`payload::Shape::QWEN4`]), which every Qwen4 backend keeps; another
    /// family must override it.
    fn payload_shape(&self) -> payload::Shape {
        payload::Shape::QWEN4
    }
    /// Canonical steering variant string (empty when unsteered or inactive).
    fn steering_variant(&self) -> String {
        String::new()
    }
    /// Active FFN steering scale when a direction vector is loaded.
    fn steering_ffn(&self) -> Option<f32> {
        None
    }
    /// Updates the FFN steering scale live without resetting KV state.
    ///
    /// # Errors
    /// [`Error::Unsupported`] if the backend does not support steering, or
    /// [`Error::Format`] if `scale` is invalid or no vector is loaded.
    fn set_steering_ffn(&mut self, _scale: f32) -> Result<()> {
        Err(Error::Unsupported(
            "stepper does not support steering".into(),
        ))
    }
    /// Replaces the steering direction matrix and FFN scale live without
    /// resetting KV state.
    ///
    /// # Errors
    /// [`Error::Unsupported`] if the backend does not support steering, or
    /// [`Error::Format`] if `dirs` or `ffn` is invalid.
    fn set_steering_direction(
        &mut self,
        _dirs: Arc<[f32]>,
        _digest: String,
        _ffn: f32,
    ) -> Result<()> {
        Err(Error::Unsupported(
            "stepper does not support steering".into(),
        ))
    }
    /// Whether this backend can run MTP speculative verification.
    fn supports_spec(&self) -> bool {
        false
    }
    /// Advances by one token and passes its logits slice directly to `f`
    /// without copying the full vocabulary into a `Vec<f32>` when the backend
    /// supports zero-copy access (e.g. Metal unified memory).
    ///
    /// # Errors
    /// As [`Self::forward`].
    fn forward_with<R>(&mut self, tok: u32, f: impl FnOnce(&[f32]) -> R) -> Result<R> {
        let logits = self
            .forward(&[tok], true)?
            .expect("forward(want_logits=true) returns logits");
        Ok(f(&logits))
    }
    /// Passes verify row `slot`'s logits slice directly to `f` without copying.
    fn spec_verify_slot_with<R>(&self, slot: usize, f: impl FnOnce(&[f32]) -> R) -> Option<R> {
        self.spec_verify_slot_logits(slot).map(|v| f(&v))
    }
    /// Advances by one token and returns the top `k` `(token_id, logit)` pairs
    /// computed on the device (e.g. GPU top-K kernel), or `Ok(None)` when not
    /// supported by the backend.
    ///
    /// # Errors
    /// As [`Self::forward`].
    fn forward_topk(&mut self, _tok: u32, _k: usize) -> Result<Option<Vec<(u32, f32)>>> {
        Ok(None)
    }
    /// Extracts the top `k` `(token_id, logit)` pairs for verify row `slot` on
    /// the device, or `Ok(None)` when not supported or no verify is active.
    ///
    /// # Errors
    /// A backend failure.
    fn spec_verify_slot_topk(&self, _slot: usize, _k: usize) -> Result<Option<Vec<(u32, f32)>>> {
        Ok(None)
    }
    /// Runs speculative verification for `token` with up to `max_k` drafted
    /// tokens; returns `Ok(Some((drafts, targets)))` on success or `Ok(None)`
    /// to fall back to plain `forward_greedy(token)`.
    ///
    /// # Errors
    /// A backend failure; the state is then undefined until `restore_ckpt`
    /// or `reset`.
    fn spec_verify_greedy(
        &mut self,
        _token: u32,
        _max_k: usize,
    ) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
        Ok(None)
    }
    /// Like [`Self::spec_verify_greedy`], but when `topk_k > 0` fuses GPU
    /// top-K extraction into the verify command buffer so a subsequent
    /// [`Self::spec_verify_slot_topk`] needs no extra GPU round-trip.
    ///
    /// # Errors
    /// As [`Self::spec_verify_greedy`].
    fn spec_verify_topk(
        &mut self,
        token: u32,
        max_k: usize,
        _topk_k: usize,
    ) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
        self.spec_verify_greedy(token, max_k)
    }
    /// Reads back the full `N_VOCAB` logits for verify slot `slot` from the
    /// active uncommitted verify step (for non-greedy speculative sampling).
    fn spec_verify_slot_logits(&self, _slot: usize) -> Option<Vec<f32>> {
        None
    }
    /// Commits `accepted` tokens (`1` = draft rejected, `2` = draft accepted)
    /// from the active verify step, rolling back if `accepted == 1` and
    /// drafting the next token.
    ///
    /// # Errors
    /// No active verify step, invalid `accepted`, or a backend failure.
    fn spec_commit(&mut self, _accepted: usize) -> Result<()> {
        Err(Error::Unsupported(
            "stepper does not support speculative decoding".into(),
        ))
    }
    /// Drops any pending speculative draft or uncommitted verify state.
    fn invalidate_spec(&mut self) {}
    /// A new stepper on the same weights holding a copy of this state, with
    /// room for `cap` tokens in all: one sub-agent slot of a fan-out. The
    /// copy advances independently of `self`.
    ///
    /// # Errors
    /// [`Error::Unsupported`] when the backend cannot fork, `cap` below
    /// `len()`, or an allocation failure.
    fn fork(&self, _cap: usize) -> Result<Self>
    where
        Self: Sized,
    {
        Err(Error::Unsupported("stepper cannot fork slots".into()))
    }
    /// Called once a fan-out's `n` slots are forked, before any slot runs:
    /// a backend that batches slot steps allocates what that needs here.
    ///
    /// # Errors
    /// An allocation failure; the fan-out is then abandoned.
    fn begin_fanout(&mut self, _n: usize) -> Result<()> {
        Ok(())
    }
    /// Called when a fan-out's slots are dropped.
    fn end_fanout(&mut self) {}
    /// Advances each `(slot, token)` of `active` by one token and returns
    /// the argmax of each, in `active` order. `slots` were made by
    /// [`Self::fork`] on `self`, which is not advanced. The default steps
    /// the slots one after another; a backend that can batch rows from
    /// different slots into one pass overrides it.
    ///
    /// # Errors
    /// A slot index out of range, or a backend failure.
    fn forward_greedy_slots(
        &mut self,
        slots: &mut [Self],
        active: &[(usize, u32)],
    ) -> Result<Vec<u32>>
    where
        Self: Sized,
    {
        let mut out = Vec::with_capacity(active.len());
        for &(sid, tok) in active {
            let slot = slots
                .get_mut(sid)
                .ok_or_else(|| Error::Format(format!("qwen4: no fan-out slot {sid}")))?;
            out.push(slot.forward_greedy(tok)?);
        }
        Ok(out)
    }
}

#[derive(Debug)]
struct CpuPendingVerify {
    pos0: usize,
    draft: u32,
    targets: [u32; 2],
    snap_after_row0: Recurrent,
    r_row0: Vec<f32>,
    r_row1: Vec<f32>,
    logits: [Vec<f32>; 2],
}

/// The CPU backend: M2's forward pass over a session [`State`].
#[derive(Debug)]
pub struct CpuStepper {
    model: Arc<Model>,
    pool: Arc<Pool>,
    yarn_factor: Option<f64>,
    cap: usize,
    st: State,
    steering: Option<SteeringConfig>,
    last_r: Option<Vec<f32>>,
    pending_draft: Option<(u32, u32)>,
    active_verify: Option<CpuPendingVerify>,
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
            steering: None,
            last_r: None,
            pending_draft: None,
            active_verify: None,
        }
    }

    /// Attaches optional directional steering to this CPU stepper.
    #[must_use]
    pub fn with_steering(mut self, steering: Option<SteeringConfig>) -> Self {
        self.steering = steering;
        self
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
        self.pending_draft = None;
        self.active_verify = None;
        let fwd = Forward::new(&self.model, &self.pool, self.yarn_factor)
            .with_steering(self.steering.as_ref());
        let n_vocab = self.model.config().n_vocab;
        let hc_dim = self.model.config().hc_dim();
        let capture_r = self.model.has_mtp();
        let mut logits = None;
        for (i, &t) in toks.iter().enumerate() {
            let is_last = i + 1 == toks.len();
            if is_last && (want_logits || capture_r) {
                let mut row = want_logits.then(|| vec![0.0f32; n_vocab]);
                let mut r_pre = capture_r.then(|| vec![0.0f32; hc_dim]);
                fwd.token_session_with_stream(
                    &mut self.st,
                    t,
                    row.as_deref_mut(),
                    r_pre.as_deref_mut(),
                    &mut NoHooks,
                )?;
                logits = row;
                if let Some(r) = r_pre {
                    self.last_r = Some(r);
                }
            } else {
                fwd.token_session(&mut self.st, t, None, &mut NoHooks)?;
            }
        }
        Ok(logits)
    }

    fn forward_vision(
        &mut self,
        embd: &[f32],
        n_tokens: usize,
        grid_w: u32,
        grid_h: u32,
        placeholder_tok: u32,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        self.check_room(n_tokens)?;
        self.pending_draft = None;
        self.active_verify = None;
        self.last_r = None;
        let dim = self.model.config().n_embd;
        if n_tokens == 0 || embd.len() != n_tokens * dim {
            return Err(Error::Format(format!(
                "qwen4 cpu vision: bad embd len {} for {n_tokens}x{dim}",
                embd.len()
            )));
        }
        let fwd = Forward::new(&self.model, &self.pool, self.yarn_factor)
            .with_steering(self.steering.as_ref());
        let start_pos = i64::try_from(self.st.len()).expect("pos fits i64");
        let pos0 = u32::try_from(start_pos + i64::from(self.st.mrope_delta))
            .expect("vision pos0 fits u32");
        let gx = grid_w.max(1);
        let mut logits = want_logits.then(|| vec![0.0f32; self.model.config().n_vocab]);
        for i in 0..n_tokens {
            let iu = u32::try_from(i).expect("vision token index fits u32");
            let pos3 = [pos0, pos0 + (iu / gx), pos0 + (iu % gx)];
            let dst = if i + 1 == n_tokens {
                logits.as_deref_mut()
            } else {
                None
            };
            fwd.vision_token_session(
                &mut self.st,
                &embd[i * dim..(i + 1) * dim],
                pos3,
                placeholder_tok,
                dst,
            )?;
        }
        let max_side = i64::from(grid_w.max(grid_h));
        let delta = i32::try_from(max_side - i64::try_from(n_tokens).expect("n_tokens fits i64"))
            .expect("mrope_delta fits i32");
        self.st.mrope_delta += delta;
        Ok(logits)
    }

    fn forward_greedy(&mut self, tok: u32) -> Result<u32> {
        let row = self.forward(&[tok], true)?.expect("logits were asked for");
        Ok(argmax(&row))
    }

    fn fork(&self, cap: usize) -> Result<Self> {
        if cap < self.st.len() {
            return Err(Error::Format(format!(
                "qwen4: fork capacity {cap} below the {} tokens held",
                self.st.len()
            )));
        }
        Ok(Self {
            model: Arc::clone(&self.model),
            pool: Arc::clone(&self.pool),
            yarn_factor: self.yarn_factor,
            cap,
            st: self.st.clone(),
            steering: self.steering.clone(),
            last_r: None,
            pending_draft: None,
            active_verify: None,
        })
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
        self.last_r = None;
        self.pending_draft = None;
        self.active_verify = None;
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
        self.last_r = None;
        self.pending_draft = None;
        self.active_verify = None;
    }

    fn body_bytes(&self, rows: usize) -> usize {
        payload::body_bytes(rows)
    }

    /// Per layer in order: a GDN layer's state and conv history; an
    /// attention layer's K, V, raw keys and block keys (the MTP block with
    /// 0 rows); then the PLE history, 8 previous-token words, `mrope_delta`
    /// and `pos3`. M2's PLE state holds the `ngram - 1 = 2` newest previous
    /// tokens; the C array holds 8 (`DS4_MAX_PLE_NGRAM`), so words 2..8 are
    /// written as EOS (`ple_eos`): a C reader would see EOS history beyond
    /// the n-gram window, which it never reads.
    fn write_body(&self, out: &mut Vec<u8>) -> Result<()> {
        let cfg = self.model.config();
        let rows = self.st.len();
        payload::put_u32(out, 0); // mtp_rows
        for il in 0..cfg.n_layer {
            if cfg.is_nextn(il) {
                continue; // an attention layer with 0 rows: no bytes
            }
            if cfg.is_linear(il) {
                payload::put_f32s(out, &self.st.gdn[il].s);
                payload::put_f32s(out, &self.st.gdn[il].hist);
            } else {
                let kv = &self.st.kv[il];
                if kv.len() != rows || kv.blocks() != rows / 4 {
                    return Err(Error::Format(format!(
                        "qwen4 snapshot: layer {il} holds {} rows for {rows}",
                        kv.len()
                    )));
                }
                payload::put_u16s(out, &kv.k);
                payload::put_u16s(out, &kv.v);
                payload::put_f32s(out, &kv.idx_k);
                payload::put_u16s(out, &kv.block_k);
            }
        }
        payload::put_f32s(out, &self.st.ple.hist);
        for i in 0..payload::PLE_PREV_WORDS {
            payload::put_u32(out, self.st.ple.prev.get(i).copied().unwrap_or(cfg.ple_eos));
        }
        payload::put_u32(out, self.st.mrope_delta.cast_unsigned());
        for p in &self.st.pos3 {
            for w in [p[0], p[1], p[2], 0] {
                payload::put_u32(out, w);
            }
        }
        Ok(())
    }

    fn read_body(&self, rows: usize, body: &[u8]) -> Result<State> {
        if body.len() != payload::body_bytes(rows) {
            return Err(Error::Format("qwen4 snapshot: body length".into()));
        }
        let cfg = self.model.config();
        let mut st = State::new(cfg);
        let mut r = payload::Reader::new(body);
        if r.u32()? != 0 {
            return Err(Error::Format(
                "qwen4 snapshot: MTP rows are not supported".into(),
            ));
        }
        let kv_row = cfg.n_head_kv * cfg.head_dim;
        for il in 0..cfg.n_layer {
            if cfg.is_nextn(il) {
                continue;
            }
            if cfg.is_linear(il) {
                let g = &mut st.gdn[il];
                g.s = r.f32s(g.s.len())?;
                g.hist = r.f32s(g.hist.len())?;
            } else {
                let kv = &mut st.kv[il];
                kv.k = r.u16s(rows * kv_row)?;
                kv.v = r.u16s(rows * kv_row)?;
                kv.idx_k = r.f32s(rows * cfg.idx_head_dim)?;
                kv.block_k = r.u16s(rows / 4 * cfg.idx_head_dim)?;
            }
        }
        st.ple.hist = r.f32s(st.ple.hist.len())?;
        let n_prev = st.ple.prev.len();
        for i in 0..payload::PLE_PREV_WORDS {
            let t = r.u32()?;
            if t >= payload::N_VOCAB {
                return Err(Error::Format(
                    "qwen4 snapshot: n-gram history outside the vocabulary".into(),
                ));
            }
            if i < n_prev {
                st.ple.prev[i] = t;
            }
        }
        st.mrope_delta = r.u32()?.cast_signed();
        st.pos3 = (0..rows)
            .map(|_| {
                let p = [r.u32()?, r.u32()?, r.u32()?];
                r.u32()?;
                Ok(p)
            })
            .collect::<Result<_>>()?;
        debug_assert_eq!(r.remaining(), 0);
        Ok(st)
    }

    fn install(&mut self, img: State) {
        self.st = img;
        self.last_r = None;
        self.pending_draft = None;
        self.active_verify = None;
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
        SteeringConfig::validate_scale(scale)?;
        if let Some(cfg) = &mut self.steering {
            cfg.set_ffn_scale(scale)?;
        } else if scale != 0.0 {
            return Err(Error::Format(
                "qwen4: cannot set non-zero steering scale without a loaded direction vector"
                    .into(),
            ));
        }
        Ok(())
    }

    fn set_steering_direction(&mut self, dirs: Arc<[f32]>, digest: String, ffn: f32) -> Result<()> {
        let cfg = self.model.config();
        let attn_scale = self
            .steering
            .as_ref()
            .map_or(0.0, SteeringConfig::attn_scale);
        let next =
            SteeringConfig::from_dirs(dirs, cfg.n_trunk(), cfg.n_embd, digest, attn_scale, ffn)?;
        self.steering = Some(next);
        Ok(())
    }

    fn supports_spec(&self) -> bool {
        self.model.has_mtp() && mtp::mtp_enabled_from_env()
    }

    fn spec_verify_greedy(
        &mut self,
        token: u32,
        max_k: usize,
    ) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
        self.active_verify = None;
        if !self.supports_spec() || max_k == 0 || self.st.len() + 2 > self.cap {
            return Ok(None);
        }
        let n_vocab = self.model.config().n_vocab;
        let hc_dim = self.model.config().hc_dim();
        let draft_rows = mtp::draft_rows_from_env(n_vocab);
        let draft = match self.pending_draft.take() {
            Some((parent, d)) if parent == token => d,
            _ => {
                let Some(last_r) = self.last_r.as_deref() else {
                    return Ok(None);
                };
                if self.st.is_empty() {
                    return Ok(None);
                }
                let idx = self.st.len() - 1;
                let fwd_mtp = Forward::new(&self.model, &self.pool, self.yarn_factor);
                mtp::mtp_step_session(
                    &fwd_mtp,
                    &mut self.st,
                    last_r,
                    token,
                    idx,
                    mtp::MtpOut::Argmax { draft_rows },
                )?
                .expect("MtpOut::Argmax returns token")
            }
        };

        let pos0 = self.st.len();
        let fwd = Forward::new(&self.model, &self.pool, self.yarn_factor)
            .with_steering(self.steering.as_ref());
        let mut logits0 = vec![0.0f32; n_vocab];
        let mut r0 = vec![0.0f32; hc_dim];
        fwd.token_session_with_stream(
            &mut self.st,
            token,
            Some(&mut logits0),
            Some(&mut r0),
            &mut NoHooks,
        )?;
        let snap_after_row0 = self.st.recurrent();

        let mut logits1 = vec![0.0f32; n_vocab];
        let mut r1 = vec![0.0f32; hc_dim];
        fwd.token_session_with_stream(
            &mut self.st,
            draft,
            Some(&mut logits1),
            Some(&mut r1),
            &mut NoHooks,
        )?;
        let t0 = argmax(&logits0);
        let t1 = argmax(&logits1);
        self.active_verify = Some(CpuPendingVerify {
            pos0,
            draft,
            targets: [t0, t1],
            snap_after_row0,
            r_row0: r0,
            r_row1: r1,
            logits: [logits0, logits1],
        });
        Ok(Some((vec![draft], vec![t0, t1])))
    }

    fn spec_verify_slot_logits(&self, slot: usize) -> Option<Vec<f32>> {
        self.active_verify
            .as_ref()
            .and_then(|v| v.logits.get(slot).cloned())
    }

    fn spec_commit(&mut self, accepted: usize) -> Result<()> {
        let v = self
            .active_verify
            .take()
            .ok_or_else(|| Error::Format("qwen4 cpu: spec_commit without active verify".into()))?;
        let n_vocab = self.model.config().n_vocab;
        let draft_rows = mtp::draft_rows_from_env(n_vocab);
        let fwd_mtp = Forward::new(&self.model, &self.pool, self.yarn_factor);
        match accepted {
            2 => {
                if v.pos0 + 2 < self.cap {
                    mtp::mtp_step_session(
                        &fwd_mtp,
                        &mut self.st,
                        &v.r_row0,
                        v.draft,
                        v.pos0,
                        mtp::MtpOut::None,
                    )?;
                    let next_draft = mtp::mtp_step_session(
                        &fwd_mtp,
                        &mut self.st,
                        &v.r_row1,
                        v.targets[1],
                        v.pos0 + 1,
                        mtp::MtpOut::Argmax { draft_rows },
                    )?
                    .expect("MtpOut::Argmax returns token");
                    self.pending_draft = Some((v.targets[1], next_draft));
                } else {
                    self.pending_draft = None;
                }
                self.last_r = Some(v.r_row1);
                Ok(())
            }
            1 => {
                self.st.rewind_to(&v.snap_after_row0);
                if v.pos0 + 1 < self.cap {
                    let next_draft = mtp::mtp_step_session(
                        &fwd_mtp,
                        &mut self.st,
                        &v.r_row0,
                        v.targets[0],
                        v.pos0,
                        mtp::MtpOut::Argmax { draft_rows },
                    )?
                    .expect("MtpOut::Argmax returns token");
                    self.pending_draft = Some((v.targets[0], next_draft));
                } else {
                    self.pending_draft = None;
                }
                self.last_r = Some(v.r_row0);
                Ok(())
            }
            _ => Err(Error::Format(format!(
                "qwen4 cpu: invalid spec_commit accepted={accepted} (expected 1 or 2)"
            ))),
        }
    }

    fn invalidate_spec(&mut self) {
        self.pending_draft = None;
        self.active_verify = None;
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

/// A recorded visual embedding span inside a [`Session`], kept so exact
/// truncation and checkpoint replay reproduce multimodal states identically.
#[derive(Debug, Clone)]
pub struct VisionSpanRecord {
    pub start: usize,
    pub len: usize,
    pub embd: Arc<[f32]>,
    pub grid_w: u32,
    pub grid_h: u32,
    pub placeholder_tok: u32,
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
    vision_spans: Vec<VisionSpanRecord>,
    ckpts: Vec<S::Ckpt>,
    logits: Option<Vec<f32>>,
    last_replay: usize,
    /// Active uncommitted speculative verify step's tokens `[token, d_0, ...]`
    /// (length `1 + K`), cleared on commit or any non-speculative step.
    pending_spec: Option<Vec<u32>>,
    /// Fan-out slots forked at `tokens.len()` ([`Self::fork_slots`]); empty
    /// outside a fan-out. The session itself never moves while they live.
    slots: Vec<S>,
    /// Per slot, the recurrent state at the end of its last
    /// [`SLOT_MARKS`] prefills, oldest first: where [`Self::slot_truncate`]
    /// rolls a slot back to when its generated tail (or the generation
    /// prefix before it) does not survive into the next round's prompt.
    slot_marks: Vec<Vec<S::Ckpt>>,
    /// The session's tokens when the slots were forked: a slot re-forked
    /// later must start from exactly these.
    slot_prefix: Vec<u32>,
    /// Total tokens each slot holds at most.
    slot_cap: usize,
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
            vision_spans: Vec::new(),
            ckpts: Vec::new(),
            logits: None,
            last_replay: 0,
            pending_spec: None,
            slots: Vec::new(),
            slot_marks: Vec::new(),
            slot_prefix: Vec::new(),
            slot_cap: 0,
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

    /// The session as a blob: the C payload layout (header, tokens, the
    /// last logits, the backend's body) and a trailer with the span list.
    /// Checkpoints are not serialized (each would add 63 MiB).
    ///
    /// # Errors
    /// An empty session; no logits (the last step was greedy, which reads
    /// none back); a backend failure.
    ///
    /// # Panics
    /// If the context or the row count does not fit u32.
    pub fn snapshot(&self) -> Result<Vec<u8>> {
        if self.tokens.is_empty() {
            return Err(Error::Format("qwen4 snapshot of an empty session".into()));
        }
        let Some(logits) = &self.logits else {
            return Err(Error::Format(
                "qwen4 snapshot needs logits: the last step was greedy".into(),
            ));
        };
        self.encode_snapshot(Some(logits))
    }

    /// Like [`Self::snapshot`], but writes zeroed logits when the last step
    /// was greedy or a truncation landed directly on a checkpoint. Used by
    /// plank's `NativeSession::snapshot`, which never reads logits from a
    /// restored blob.
    ///
    /// # Errors
    /// An empty session or a backend failure.
    ///
    /// # Panics
    /// If the context or the row count does not fit u32.
    pub fn snapshot_kv(&self) -> Result<Vec<u8>> {
        if self.tokens.is_empty() {
            return Err(Error::Format("qwen4 snapshot of an empty session".into()));
        }
        self.encode_snapshot(self.logits.as_deref())
    }

    fn encode_snapshot(&self, logits: Option<&[f32]>) -> Result<Vec<u8>> {
        let rows = self.tokens.len();
        let shape = self.s.payload_shape();
        let n_vocab = shape.vocab_len();
        let mut out = Vec::with_capacity(
            (PAYLOAD_HEADER_WORDS + rows + n_vocab) * 4 + self.s.body_bytes(rows),
        );
        let ctx = u32::try_from(self.cfg.ctx).expect("context fits u32");
        // prefill_cap: plank has no fixed cap (the C writes s->prefill_cap).
        let rows_word = u32::try_from(rows).expect("rows fit u32");
        for w in payload::header_for(&shape, ctx, 0, rows_word) {
            payload::put_u32(&mut out, w);
        }
        for &t in &self.tokens {
            payload::put_u32(&mut out, t);
        }
        if let Some(l) = logits {
            if l.len() != n_vocab {
                return Err(Error::Format(format!(
                    "qwen4 snapshot: {} logits for a vocabulary of {n_vocab}",
                    l.len()
                )));
            }
            payload::put_f32s(&mut out, l);
        } else {
            out.resize(out.len() + n_vocab * 4, 0);
        }
        self.s.write_body(&mut out)?;
        out.extend_from_slice(&payload::trailer_v2(
            &self.spans,
            &self.s.steering_variant(),
        ));
        Ok(out)
    }

    /// Replaces the session with `blob`, or changes nothing: the whole blob
    /// is parsed and validated into a staged image before anything is
    /// installed. After a restore the only checkpoint is at the restored
    /// depth, so a later truncate below it replays from zero.
    ///
    /// Header words 2 to 5 (`ctx_size`, `prefill_cap`, `ctx_cap`) are
    /// ignored beyond `rows <= ctx`, as the C does.
    ///
    /// # Errors
    /// Another magic, version, tag or shape (the stepper's
    /// [`Stepper::payload_shape`]); rows above `ctx`; a token at or above
    /// the shape's `n_vocab` (248,320 for Qwen4); a body or trailer of the wrong length; spans that do
    /// not sum to rows.
    pub fn restore(&mut self, blob: &[u8]) -> Result<()> {
        let mut r = payload::Reader::new(blob);
        let mut h = [0u32; PAYLOAD_HEADER_WORDS];
        for w in &mut h {
            *w = r.u32()?;
        }
        let shape = self.s.payload_shape();
        let want = payload::header_for(&shape, 0, 0, h[7]);
        if h[0] != PAYLOAD_MAGIC || h[1] != PAYLOAD_VERSION {
            return Err(Error::Format(
                "qwen4 snapshot: not a session payload".into(),
            ));
        }
        if [6, 8, 9, 10, 11, 12].iter().any(|&i| h[i] != want[i]) {
            return Err(Error::Format(
                "qwen4 snapshot: written by a different model family or shape".into(),
            ));
        }
        let rows = h[7] as usize;
        if rows == 0 || rows > self.cfg.ctx {
            return Err(Error::Format(format!(
                "qwen4 snapshot: {rows} rows for a {}-token session",
                self.cfg.ctx
            )));
        }
        let mut tokens = Vec::with_capacity(rows);
        for _ in 0..rows {
            let t = r.u32()?;
            if t >= shape.n_vocab {
                return Err(Error::Format(format!(
                    "qwen4 snapshot: token {t} outside the vocabulary"
                )));
            }
            tokens.push(t);
        }
        let logits = r.f32s(shape.vocab_len())?;
        let body = r.bytes(self.s.body_bytes(rows))?;
        let trailer = payload::parse_trailer_v2(r.bytes(r.remaining())?)?;
        let expected_variant = self.s.steering_variant();
        if trailer.steering_variant != expected_variant {
            return Err(Error::Format(format!(
                "qwen4 snapshot: steering variant {:?} does not match active {:?}",
                trailer.steering_variant, expected_variant
            )));
        }
        let spans = trailer.spans;
        if spans.contains(&0) || spans.iter().map(|&x| x as usize).sum::<usize>() != rows {
            return Err(Error::Format(
                "qwen4 snapshot: the spans do not cover the rows".into(),
            ));
        }
        let img = self.s.read_body(rows, body)?;
        self.s.install(img);
        self.tokens = tokens;
        self.spans = spans;
        self.logits = Some(logits);
        self.last_replay = 0;
        self.pending_spec = None;
        self.ckpts.clear();
        // A failed save only costs replay from zero later.
        if let Ok(c) = self.s.save_ckpt() {
            self.ckpts.push(c);
        }
        Ok(())
    }

    /// The backend.
    #[must_use]
    pub fn stepper(&self) -> &S {
        &self.s
    }

    /// Canonical steering variant string (empty when unsteered or inactive).
    #[must_use]
    pub fn steering_variant(&self) -> String {
        self.s.steering_variant()
    }

    /// Active FFN steering scale when a direction vector is loaded.
    #[must_use]
    pub fn steering_ffn(&self) -> Option<f32> {
        self.s.steering_ffn()
    }

    /// Updates the FFN steering scale live without resetting KV state.
    ///
    /// # Errors
    /// As [`Stepper::set_steering_ffn`].
    pub fn set_steering_ffn(&mut self, scale: f32) -> Result<()> {
        self.s.set_steering_ffn(scale)
    }

    /// Replaces the steering direction matrix and FFN scale live without
    /// resetting KV state.
    ///
    /// # Errors
    /// As [`Stepper::set_steering_direction`].
    pub fn set_steering_direction(
        &mut self,
        dirs: Arc<[f32]>,
        digest: String,
        ffn: f32,
    ) -> Result<()> {
        self.s.set_steering_direction(dirs, digest, ffn)
    }

    /// Keeps the first `n` tokens exactly; returns the new length. Drops
    /// every checkpoint deeper than `n`, restores the newest one left (or
    /// resets), and replays the tokens up to `n` following the recorded
    /// spans clipped to the cut; `last_replay()` reports how many.
    ///
    /// # Errors
    /// A replay failure, after which the session is empty.
    pub fn truncate(&mut self, n: usize) -> Result<usize> {
        self.pending_spec = None;
        self.s.invalidate_spec();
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
        self.vision_spans.retain(|v| v.start + v.len <= n);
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
            let vspan = self
                .vision_spans
                .iter()
                .find(|v| v.start == from && v.start + v.len == to)
                .cloned();
            let res = if let Some(vs) = vspan {
                self.s.forward_vision(
                    &vs.embd,
                    vs.len,
                    vs.grid_w,
                    vs.grid_h,
                    vs.placeholder_tok,
                    i + 1 == last,
                )
            } else {
                self.s.forward(&self.tokens[from..to], i + 1 == last)
            };
            match res {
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
        self.vision_spans.clear();
        self.ckpts.clear();
        self.logits = None;
        self.pending_spec = None;
    }

    /// Prefills a visual embedding span (`n_tokens × n_embd`) into the session,
    /// recording `n_tokens` copies of `placeholder_tok` in `tokens()` and
    /// checkpointing immediately afterwards.
    ///
    /// # Errors
    /// Context overflow or a backend failure (leaving the session rolled back).
    pub fn prefill_vision(
        &mut self,
        embd: Arc<[f32]>,
        n_tokens: usize,
        grid_w: u32,
        grid_h: u32,
        placeholder_tok: u32,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        self.pending_spec = None;
        self.s.invalidate_spec();
        if n_tokens == 0 {
            return Ok(None);
        }
        self.check_room(n_tokens)?;
        let old_len = self.tokens.len();
        let logits = match self.s.forward_vision(
            &embd,
            n_tokens,
            grid_w,
            grid_h,
            placeholder_tok,
            want_logits,
        ) {
            Ok(l) => l,
            Err(e) => return Err(self.undo(old_len, e)),
        };
        self.vision_spans.push(VisionSpanRecord {
            start: old_len,
            len: n_tokens,
            embd,
            grid_w,
            grid_h,
            placeholder_tok,
        });
        let placeholders = vec![placeholder_tok; n_tokens];
        if let Err(e) = self.after_span(&placeholders, true) {
            return Err(self.undo(old_len, e));
        }
        self.logits.clone_from(&logits);
        Ok(logits)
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
        self.pending_spec = None;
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
        self.pending_spec = None;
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

    /// One token as a span of 1; passes its logits slice directly to `f`
    /// without copying or caching the full-vocab `Vec<f32>`.
    ///
    /// # Errors
    /// As [`Self::prefill`].
    pub fn step_with<R>(&mut self, tok: u32, f: impl FnOnce(&[f32]) -> R) -> Result<R> {
        self.check_room(1)?;
        self.pending_spec = None;
        let old = self.tokens.len();
        let out = match self.s.forward_with(tok, f) {
            Ok(v) => v,
            Err(e) => return Err(self.undo(old, e)),
        };
        self.logits = None;
        if let Err(e) = self.after_span(&[tok], false) {
            return Err(self.undo(old, e));
        }
        Ok(out)
    }

    /// Passes verify row `slot`'s logits slice directly to `f` without copying.
    #[must_use]
    pub fn spec_verify_slot_with<R>(&self, slot: usize, f: impl FnOnce(&[f32]) -> R) -> Option<R> {
        self.s.spec_verify_slot_with(slot, f)
    }

    /// One token as a span of 1; returns the top `k` `(token_id, logit)` pairs
    /// computed on the device without reading back the full vocabulary, or
    /// `Ok(None)` when the backend does not support GPU top-K.
    ///
    /// # Errors
    /// As [`Self::prefill`].
    pub fn step_topk(&mut self, tok: u32, k: usize) -> Result<Option<Vec<(u32, f32)>>> {
        self.check_room(1)?;
        self.pending_spec = None;
        let old = self.tokens.len();
        let pairs = match self.s.forward_topk(tok, k) {
            Ok(Some(v)) => v,
            Ok(None) => return Ok(None),
            Err(e) => return Err(self.undo(old, e)),
        };
        self.logits = None;
        if let Err(e) = self.after_span(&[tok], false) {
            return Err(self.undo(old, e));
        }
        Ok(Some(pairs))
    }

    /// Extracts the top `k` `(token_id, logit)` pairs for verify row `slot` on
    /// the device without reading back all `N_VOCAB` logits.
    ///
    /// # Errors
    /// A backend failure.
    pub fn spec_verify_slot_topk(&self, slot: usize, k: usize) -> Result<Option<Vec<(u32, f32)>>> {
        self.s.spec_verify_slot_topk(slot, k)
    }

    /// One token as a span of 1; returns the argmax of its logits, which are
    /// not read back (so a snapshot right after it is refused).
    ///
    /// # Errors
    /// As [`Self::prefill`].
    pub fn step_greedy(&mut self, tok: u32) -> Result<u32> {
        self.check_room(1)?;
        self.pending_spec = None;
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

    /// Whether this session's backend can run MTP speculative decoding.
    #[must_use]
    pub fn supports_spec(&self) -> bool {
        self.s.supports_spec()
    }

    /// Runs a depth-1 speculative verify step for `token`. Returns
    /// `Ok(Some((drafts, targets)))` on success or `Ok(None)` when the caller
    /// should fall back to [`Self::step_greedy`].
    ///
    /// # Errors
    /// A backend failure, after which the session is rolled back to its prior
    /// length (or emptied if that also fails).
    pub fn spec_verify_greedy(
        &mut self,
        token: u32,
        max_k: usize,
    ) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
        self.spec_verify_topk(token, max_k, 0)
    }

    /// Like [`Self::spec_verify_greedy`], fusing GPU top-K extraction when
    /// `topk_k > 0`.
    ///
    /// # Errors
    /// As [`Self::spec_verify_greedy`].
    pub fn spec_verify_topk(
        &mut self,
        token: u32,
        max_k: usize,
        topk_k: usize,
    ) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
        self.pending_spec = None;
        let eff_k = max_k.min(self.cfg.ctx.saturating_sub(self.tokens.len() + 1));
        if !self.s.supports_spec() || eff_k == 0 {
            return Ok(None);
        }
        let old = self.tokens.len();
        match self.s.spec_verify_topk(token, eff_k, topk_k) {
            Ok(Some((drafts, targets))) => {
                if !drafts.is_empty() {
                    let mut pending = Vec::with_capacity(1 + drafts.len());
                    pending.push(token);
                    pending.extend_from_slice(&drafts);
                    self.pending_spec = Some(pending);
                }
                Ok(Some((drafts, targets)))
            }
            Ok(None) => Ok(None),
            Err(e) => Err(self.undo(old, e)),
        }
    }

    /// Returns the full `N_VOCAB` logits for verify slot `slot` (`0` or `1`)
    /// from the active uncommitted verify step.
    #[must_use]
    pub fn spec_verify_slot_logits(&self, slot: usize) -> Option<Vec<f32>> {
        self.s.spec_verify_slot_logits(slot)
    }

    /// Commits `accepted` tokens (`1` = draft rejected, `2` = draft accepted)
    /// from the active verify step, updating the transcript, span log, and
    /// checkpoints.
    ///
    /// # Errors
    /// No active verify step, `accepted` outside `1..=2`, or a backend failure.
    pub fn spec_commit(&mut self, accepted: usize) -> Result<()> {
        let Some(toks) = self.pending_spec.take() else {
            return Err(Error::Format(
                "qwen4 session: spec_commit without active verify".into(),
            ));
        };
        if !(1..=toks.len()).contains(&accepted) {
            return Err(Error::Format(format!(
                "qwen4 session: invalid spec_commit accepted={accepted} (expected 1..={})",
                toks.len()
            )));
        }
        let old = self.tokens.len();
        if let Err(e) = self.s.spec_commit(accepted) {
            return Err(self.undo(old, e));
        }
        self.logits = None;
        if let Err(e) = self.after_span(&toks[..accepted], false) {
            return Err(self.undo(old, e));
        }
        Ok(())
    }
}

/// Rollback marks a fan-out slot keeps: enough for a round's prompt body and
/// its generation prefix, prefilled as two spans.
pub const SLOT_MARKS: usize = 2;

/// Fan-out slots: independent copies of the session's state at its current
/// depth, each advanced by its own sub-agent, while the session itself (its
/// tokens, spans and checkpoints) stays exactly where it was forked.
impl<S: Stepper> Session<S> {
    /// Forks `n` slots at `tokens().len()`, each with room for `suffix_cap`
    /// more tokens. Any earlier slots are dropped first.
    ///
    /// # Errors
    /// `n == 0`, a backend that cannot fork, or an allocation failure (no
    /// slot is kept then).
    pub fn fork_slots(&mut self, n: usize, suffix_cap: usize) -> Result<()> {
        self.drop_slots();
        if n == 0 {
            return Err(Error::Format(
                "qwen4: fork_slots needs at least one slot".into(),
            ));
        }
        self.pending_spec = None;
        self.s.invalidate_spec();
        // A slot copies the backend state, so it must be exactly the tokens
        // the session records (an uncommitted speculative row would not be).
        if self.s.len() != self.tokens.len() {
            return Err(Error::Format(format!(
                "qwen4: backend holds {} tokens, the session {}",
                self.s.len(),
                self.tokens.len()
            )));
        }
        let cap = self.tokens.len() + suffix_cap;
        let mut slots = Vec::with_capacity(n);
        for _ in 0..n {
            slots.push(self.s.fork(cap)?);
        }
        self.s.begin_fanout(n)?;
        self.slot_marks = (0..n).map(|_| Vec::new()).collect();
        self.slots = slots;
        self.slot_prefix.clone_from(&self.tokens);
        self.slot_cap = cap;
        Ok(())
    }

    /// Tokens slot `slot` holds past the fork point, or `None` without
    /// such a slot.
    #[must_use]
    pub fn slot_len(&self, slot: usize) -> Option<usize> {
        self.slots
            .get(slot)
            .map(|s| s.len().saturating_sub(self.slot_prefix.len()))
    }

    /// Cuts slot `slot` back to at most `n` tokens past the fork point and
    /// returns how many it keeps: all it holds when that is no more than
    /// `n`, else the end of the newest of its last [`SLOT_MARKS`] prefills
    /// within `n`, else none (the slot is forked afresh from the session).
    ///
    /// # Errors
    /// No such slot; the session no longer at the fork point (a fresh fork
    /// would start from the wrong state); or a backend failure.
    pub fn slot_truncate(&mut self, slot: usize, n: usize) -> Result<usize> {
        let base = self.slot_prefix.len();
        let len = self
            .slot_len(slot)
            .ok_or_else(|| Error::Format(format!("qwen4: no fan-out slot {slot}")))?;
        if len <= n {
            return Ok(len);
        }
        let marks = &mut self.slot_marks[slot];
        while let Some(mark) = marks.last() {
            if S::ckpt_depth(mark) <= base + n {
                self.slots[slot].restore_ckpt(mark)?;
                return Ok(S::ckpt_depth(mark) - base);
            }
            marks.pop();
        }
        if self.tokens != self.slot_prefix {
            return Err(Error::Format(
                "qwen4: the session moved since its slots were forked".into(),
            ));
        }
        self.slots[slot] = self.s.fork(self.slot_cap)?;
        Ok(0)
    }

    /// Keeps only the slots `order` names, renumbered in that order (slot
    /// `i` becomes old slot `order[i]`).
    ///
    /// # Errors
    /// An index out of range or named twice; the slots are then unchanged.
    ///
    /// # Panics
    /// Never: `order` is checked to name each slot at most once first.
    pub fn retain_slots(&mut self, order: &[usize]) -> Result<()> {
        let mut seen = vec![false; self.slots.len()];
        for &i in order {
            match seen.get_mut(i) {
                Some(f) if !*f => *f = true,
                _ => return Err(Error::Format(format!("qwen4: bad slot order {order:?}"))),
            }
        }
        let mut old: Vec<Option<(S, Vec<S::Ckpt>)>> = std::mem::take(&mut self.slots)
            .into_iter()
            .zip(std::mem::take(&mut self.slot_marks))
            .map(Some)
            .collect();
        for &i in order {
            let (st, mark) = old[i].take().expect("each index once");
            self.slots.push(st);
            self.slot_marks.push(mark);
        }
        if self.slots.is_empty() {
            self.s.end_fanout();
        }
        Ok(())
    }

    /// Number of live fan-out slots.
    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Prefills `toks` into slot `slot` and returns the argmax of its last
    /// row.
    ///
    /// # Errors
    /// No such slot, empty `toks`, too little room, or a backend failure.
    ///
    /// # Panics
    /// If the backend returns no logits for a span that asked for them.
    pub fn prefill_slot(&mut self, slot: usize, toks: &[u32]) -> Result<u32> {
        let st = self
            .slots
            .get_mut(slot)
            .ok_or_else(|| Error::Format(format!("qwen4: no fan-out slot {slot}")))?;
        if toks.is_empty() {
            return Err(Error::Format("qwen4: prefill_slot with no tokens".into()));
        }
        if st.len() + toks.len() > st.cap() {
            return Err(Error::Format(format!(
                "qwen4: slot {slot} holds {} of {}; {} more do not fit",
                st.len(),
                st.cap(),
                toks.len()
            )));
        }
        let logits = st.forward(toks, true)?.expect("a prefill asks for logits");
        let mark = st.save_ckpt()?;
        let marks = &mut self.slot_marks[slot];
        if marks.len() == SLOT_MARKS {
            marks.remove(0);
        }
        marks.push(mark);
        Ok(argmax(&logits))
    }

    /// Advances every `(slot, token)` of `active` by one token and returns
    /// each slot's next greedy token, in `active` order.
    ///
    /// # Errors
    /// No such slot, a slot out of room, or a backend failure.
    pub fn step_batch(&mut self, active: &[(usize, u32)]) -> Result<Vec<u32>> {
        let mut seen = vec![false; self.slots.len()];
        for &(sid, _) in active {
            if seen.get(sid).copied().unwrap_or(false) {
                return Err(Error::Format(format!("qwen4: slot {sid} stepped twice")));
            }
            if let Some(f) = seen.get_mut(sid) {
                *f = true;
            }
            let st = self
                .slots
                .get(sid)
                .ok_or_else(|| Error::Format(format!("qwen4: no fan-out slot {sid}")))?;
            if st.len() >= st.cap() {
                return Err(Error::Format(format!("qwen4: slot {sid} is full")));
            }
        }
        self.s.forward_greedy_slots(&mut self.slots, active)
    }

    /// One speculative step on slot `slot`: feeds `tok`, drafts the token
    /// after it with the MTP head, verifies both in one pass, and keeps what
    /// the model agrees with. Returns the greedy continuation: `[next]` when
    /// the draft was rejected, `[draft, next]` when it was accepted (the
    /// draft is then already fed). When speculation is unavailable (no MTP
    /// head, no room for two, no hidden state to draft from yet, as after a
    /// batched step) the slot takes one plain step on its own, which leaves
    /// that hidden state for the next call to draft from.
    ///
    /// # Errors
    /// An unknown or full slot, or a backend failure (the slot is then
    /// unusable).
    pub fn slot_spec_step(&mut self, slot: usize, tok: u32) -> Result<Vec<u32>> {
        let st = self
            .slots
            .get_mut(slot)
            .ok_or_else(|| Error::Format(format!("qwen4: no fan-out slot {slot}")))?;
        if st.len() >= st.cap() {
            return Err(Error::Format(format!("qwen4: slot {slot} is full")));
        }
        let verified = if st.supports_spec() && st.len() + 2 <= st.cap() {
            st.spec_verify_greedy(tok, 1)?
        } else {
            None
        };
        let Some((drafts, targets)) = verified else {
            return Ok(vec![st.forward_greedy(tok)?]);
        };
        let (Some(&draft), Some(&t0), Some(&t1)) =
            (drafts.first(), targets.first(), targets.get(1))
        else {
            return Err(Error::Format(
                "qwen4: a verify step without a draft and two targets".into(),
            ));
        };
        if draft == t0 {
            st.spec_commit(2)?;
            Ok(vec![draft, t1])
        } else {
            st.spec_commit(1)?;
            Ok(vec![t0])
        }
    }

    /// Drops every fan-out slot.
    pub fn drop_slots(&mut self) {
        if !self.slots.is_empty() {
            self.slots.clear();
            self.slot_marks.clear();
            self.s.end_fanout();
        }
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
        /// Steering variant string reported by this fake stepper.
        pub variant: String,
        /// The snapshot shape it reports; `None` keeps the trait default.
        pub shape: Option<payload::Shape>,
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
                variant: String::new(),
                shape: None,
            }
        }

        fn fold(h: u64, tok: u32) -> u64 {
            h.rotate_left(5) ^ u64::from(tok).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        }

        #[expect(clippy::cast_precision_loss, reason = "a test signal")]
        fn logits_n(h: u64, n_vocab: usize) -> Vec<f32> {
            let mut l = vec![0.0f32; n_vocab];
            l[..4].fill(h as f32 / 18_446_744_073_709_551_616.0 * 100.0);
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
            let n_vocab = self.payload_shape().vocab_len();
            Ok(want_logits.then(|| Self::logits_n(self.h, n_vocab)))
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

        fn body_bytes(&self, _rows: usize) -> usize {
            8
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

        fn steering_variant(&self) -> String {
            self.variant.clone()
        }

        fn payload_shape(&self) -> payload::Shape {
            self.shape.unwrap_or(payload::Shape::QWEN4)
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
    fn snapshot_of_fed() -> (Session<FakeStepper>, Vec<u8>) {
        let s = fed();
        let blob = s.snapshot().unwrap();
        (s, blob)
    }

    /// The byte offset of header word `i`.
    fn word(i: usize) -> std::ops::Range<usize> {
        i * 4..i * 4 + 4
    }

    fn set_word(b: &mut [u8], at: usize, w: u32) {
        b[at..at + 4].copy_from_slice(&w.to_le_bytes());
    }

    /// FNV-1a 64 of `b`: a dependency-free fingerprint for golden bytes.
    fn fnv1a64(b: &[u8]) -> u64 {
        b.iter().fold(0xcbf2_9ce4_8422_2325, |h, &x| {
            (h ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    /// Pins the bytes a Qwen4 session writes: header, tokens, logits (read
    /// back, and zeroed after a greedy step) and trailer framing, as
    /// recorded on the session code before the snapshot shape was made
    /// generic, so any change to Qwen4's snapshot bytes fails here.
    #[test]
    fn qwen4_snapshot_bytes_are_pinned() {
        let (_, blob) = snapshot_of_fed();
        assert_eq!(blob.len(), 993_456);
        assert_eq!(
            &blob[44..52],
            &[0x00, 0xca, 0x03, 0x00, 0x02, 0x38, 0x57, 0x51]
        );
        assert_eq!(fnv1a64(&blob), 0x868b_d0f2_70b3_9962);
        let mut s = fed();
        s.step_greedy(tok(18)).unwrap();
        let kv = s.snapshot_kv().unwrap();
        assert_eq!(kv.len(), 993_464);
        assert_eq!(fnv1a64(&kv), 0xea0f_4726_ff64_b090);
    }

    /// The vocabulary bound and the logits length come from the stepper's
    /// shape: a 262,144-token family snapshots and restores its top id,
    /// refuses the next one, and neither shape restores the other's blob.
    #[test]
    fn the_stepper_shape_bounds_tokens_and_sizes_logits() {
        let wide = payload::Shape {
            n_vocab: 262_144,
            tag: 0x0102_0304,
            ..payload::Shape::QWEN4
        };
        let wide_session = || {
            let mut f = FakeStepper::new(64);
            f.shape = Some(wide);
            Session::new(f, cfg4(64)).unwrap()
        };
        let mut s = wide_session();
        s.prefill(&[1, 262_143], &never).unwrap();
        let blob = s.snapshot().unwrap();
        assert_eq!(blob[word(11)], 262_144u32.to_le_bytes());
        assert_eq!(blob[word(12)], 0x0102_0304u32.to_le_bytes());
        assert_eq!(blob.len(), (13 + 2 + 262_144) * 4 + 8 + 16 + 4);
        let mut r = wide_session();
        r.restore(&blob).unwrap();
        assert_eq!(r.tokens(), [1, 262_143]);
        assert_eq!(r.snapshot().unwrap(), blob);

        let mut b = blob.clone();
        set_word(&mut b, 13 * 4 + 4, 262_144);
        assert!(wide_session().restore(&b).is_err(), "token 262,144");
        assert!(fake_session(64).restore(&blob).is_err(), "wide into Qwen4");
        let (_, qwen4) = snapshot_of_fed();
        assert!(wide_session().restore(&qwen4).is_err(), "Qwen4 into wide");
    }

    #[test]
    fn snapshot_needs_tokens_and_logits() {
        assert!(fake_session(64).snapshot().is_err(), "empty");
        let mut s = fake_session(64);
        s.prefill(&toks(0, 3), &never).unwrap();
        s.step_greedy(tok(3)).unwrap();
        let e = s.snapshot().unwrap_err().to_string();
        assert!(e.contains("greedy"), "{e}");
        s.step(tok(4)).unwrap();
        assert!(s.snapshot().is_ok());
    }

    #[test]
    fn snapshot_kv_succeeds_after_greedy_and_checkpoint_truncate() {
        assert!(fake_session(64).snapshot_kv().is_err(), "empty");
        let mut s = fake_session(64);
        s.prefill(&toks(0, 4), &never).unwrap();
        s.step_greedy(tok(4)).unwrap();
        assert!(s.snapshot().is_err(), "snapshot() keeps greedy refusal");
        let blob = s.snapshot_kv().unwrap();
        let mut r = fake_session(64);
        r.restore(&blob).unwrap();
        assert_eq!(r.tokens(), s.tokens());
        assert_eq!(r.spans(), s.spans());
        assert_eq!(r.stepper().h, s.stepper().h);

        // Truncate directly onto the checkpoint at depth 4 (leaves logits == None).
        s.truncate(4).unwrap();
        assert!(s.snapshot().is_err(), "checkpoint truncate clears logits");
        let blob2 = s.snapshot_kv().unwrap();
        let mut r2 = fake_session(64);
        r2.restore(&blob2).unwrap();
        assert_eq!(r2.tokens(), s.tokens());
        assert_eq!(r2.spans(), s.spans());
        assert_eq!(r2.stepper().h, s.stepper().h);
    }

    #[test]
    fn restore_round_trips_on_the_fake() {
        let (s, blob) = snapshot_of_fed();
        let mut r = fake_session(64);
        r.restore(&blob).unwrap();
        assert_eq!(r.tokens(), s.tokens());
        assert_eq!(r.spans(), s.spans());
        assert_eq!(
            (r.stepper().len, r.stepper().h),
            (s.stepper().len, s.stepper().h)
        );
        assert_eq!(r.snapshot().unwrap(), blob);
    }

    #[test]
    fn restore_rejects_without_changing_anything() {
        let (_, good) = snapshot_of_fed();
        let rows = 18;
        let tokens_at = 13 * 4;
        let body_at = tokens_at + rows * 4 + payload::N_VOCAB as usize * 4;
        let trailer_at = body_at + 8;
        let mut cases: Vec<(&str, Vec<u8>)> = Vec::new();
        for (name, i) in [("magic", 0), ("version", 1), ("tag", 12), ("n_vocab", 11)] {
            let mut b = good.clone();
            let w = u32::from_le_bytes(b[word(i)].try_into().unwrap());
            set_word(&mut b, i * 4, w ^ 1);
            cases.push((name, b));
        }
        let mut b = good.clone();
        set_word(&mut b, 7 * 4, 65);
        cases.push(("rows > ctx", b));
        let mut b = good.clone();
        set_word(&mut b, tokens_at + 4, payload::N_VOCAB);
        cases.push(("token 248320", b));
        let mut b = good.clone();
        b.remove(body_at + 3);
        cases.push(("truncated body", b));
        let mut b = good.clone();
        b.push(0);
        cases.push(("extra byte", b));
        cases.push(("missing trailer", good[..trailer_at].to_vec()));
        let mut b = good.clone();
        // Trailer v2 ends with `variant_len = 0` (4 bytes); the last span is right before it.
        let last_span = b.len() - 8;
        let w = u32::from_le_bytes(b[last_span..last_span + 4].try_into().unwrap());
        set_word(&mut b, last_span, w + 1);
        cases.push(("spans sum to rows + 1", b));
        for (name, blob) in cases {
            let mut s = fake_session(64);
            s.prefill(&toks(0, 5), &never).unwrap();
            s.step(tok(5)).unwrap();
            let before = (
                s.tokens().to_vec(),
                s.spans().to_vec(),
                s.checkpoint_depths(),
                s.stepper().h,
            );
            assert!(s.restore(&blob).is_err(), "{name} was accepted");
            let after = (
                s.tokens().to_vec(),
                s.spans().to_vec(),
                s.checkpoint_depths(),
                s.stepper().h,
            );
            assert_eq!(before, after, "{name} changed the session");
        }
    }

    #[test]
    fn restore_leaves_one_checkpoint() {
        let (_, blob) = snapshot_of_fed();
        let mut s = fake_session(64);
        s.restore(&blob).unwrap();
        assert_eq!(s.checkpoint_depths(), [18]);
        s.truncate(15).unwrap();
        assert_eq!(
            s.last_replay(),
            15,
            "a cut below the restore replays from zero"
        );
        let mut f = fake_session(64);
        for (a, b) in clipped(15) {
            f.prefill(&toks(a, b), &never).unwrap();
        }
        assert_eq!(s.stepper().h, f.stepper().h);
    }

    #[test]
    fn restore_refuses_mismatched_steering_variant() {
        let mut steered_stepper = FakeStepper::new(64);
        steered_stepper.variant = "steer:abc:ffn=1:attn=0".into();
        let mut src = Session::new(steered_stepper, cfg4(64)).unwrap();
        src.prefill(&toks(0, 5), &never).unwrap();
        src.step(tok(5)).unwrap();
        let blob = src.snapshot().unwrap();

        // Target with empty variant must refuse and stay untouched.
        let mut target = fake_session(64);
        target.prefill(&toks(0, 3), &never).unwrap();
        let before = (
            target.tokens().to_vec(),
            target.spans().to_vec(),
            target.checkpoint_depths(),
            target.stepper().h,
        );
        let err = target.restore(&blob).unwrap_err();
        assert!(err.to_string().contains("steering variant"), "{err}");
        let after = (
            target.tokens().to_vec(),
            target.spans().to_vec(),
            target.checkpoint_depths(),
            target.stepper().h,
        );
        assert_eq!(before, after);

        // Target with matching variant succeeds.
        let mut matching_stepper = FakeStepper::new(64);
        matching_stepper.variant = "steer:abc:ffn=1:attn=0".into();
        let mut matching = Session::new(matching_stepper, cfg4(64)).unwrap();
        matching.restore(&blob).unwrap();
        assert_eq!(matching.tokens(), src.tokens());
        assert_eq!(matching.spans(), src.spans());
        assert_eq!(matching.stepper().h, src.stepper().h);
    }

    #[test]
    fn truncate_and_replay_preserve_active_steering() {
        let mut stepper = FakeStepper::new(64);
        stepper.variant = "steer:abc:ffn=1.5:attn=0.5".into();
        let mut s = Session::new(stepper, cfg4(64)).unwrap();
        s.prefill(&toks(0, 3), &never).unwrap();
        s.prefill(&toks(3, 8), &never).unwrap();
        s.step(tok(8)).unwrap();
        s.step(tok(9)).unwrap();
        assert_eq!(s.steering_variant(), "steer:abc:ffn=1.5:attn=0.5");

        s.truncate(5).unwrap();
        assert_eq!(s.last_replay(), 2);
        assert_eq!(s.steering_variant(), "steer:abc:ffn=1.5:attn=0.5");

        s.truncate(0).unwrap();
        assert_eq!(s.steering_variant(), "steer:abc:ffn=1.5:attn=0.5");
    }
    /// The calls `NativeEngine::generate` makes over two turns, as a trace
    /// of the session after each call (FNV-1a over its `Debug` text).
    fn native_engine_turns() -> u64 {
        use std::fmt::Write as _;
        let mut trace = String::new();
        let mut s = fake_session(64);
        let mut transcript: Vec<u32> = Vec::new();
        let check = |s: &Session<FakeStepper>, t: &[u32], what: &str, trace: &mut String| {
            assert_eq!(s.tokens(), t, "{what}");
            write!(
                trace,
                "{what}: {:?} {:?} {:?} {} {};",
                s.tokens(),
                s.spans(),
                s.checkpoint_depths(),
                s.last_replay(),
                s.stepper().h
            )
            .expect("write to a String");
        };
        // Turn 1: nothing to reuse, a 9-token prompt in chunks of 4, then
        // 5 greedy decode steps.
        assert_eq!(s.reusable(0), 0);
        assert_eq!(s.truncate(0).unwrap(), 0);
        let prompt = toks(0, 9);
        for chunk in prompt.chunks(4) {
            assert!(s.prefill(chunk, &never).unwrap().is_some());
            transcript.extend_from_slice(chunk);
            check(&s, &transcript, "prefill", &mut trace);
        }
        let mut next = 5;
        for _ in 0..5 {
            next = s.step_greedy(next).unwrap();
            transcript.push(*s.tokens().last().unwrap());
            check(&s, &transcript, "step_greedy", &mut trace);
        }
        assert_eq!(s.tokens().len(), 14);
        assert_eq!(s.checkpoint_depths(), [4, 9, 13]);
        // Turn 2: the transcript re-renders and its first 11 tokens match.
        assert_eq!(s.reusable(11), 11, "kv_reuse_probe");
        assert_eq!(s.truncate(11).unwrap(), 11);
        assert_eq!(s.last_replay(), 2, "13 dropped, replayed 9..11");
        transcript.truncate(11);
        check(&s, &transcript, "truncate", &mut trace);
        let new = toks(30, 36);
        s.prefill(&new, &never).unwrap();
        transcript.extend_from_slice(&new);
        check(&s, &transcript, "prefill", &mut trace);
        let blob = s.snapshot().unwrap();
        let mut r = fake_session(64);
        r.restore(&blob).unwrap();
        check(&r, &transcript, "restore", &mut trace);
        assert_eq!(r.stepper().h, s.stepper().h);
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for b in trace.bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    /// Run by `native_engine_call_sequence` with `PLANK_QWEN4_EXACT=0`.
    #[test]
    #[ignore = "a child of native_engine_call_sequence"]
    fn native_engine_call_sequence_child() {
        let want = std::env::var("QWEN4_TRACE").expect("run by the parent test");
        assert!(!exact_truncation_from_env(), "the family answer flips");
        assert_eq!(format!("{:016x}", native_engine_turns()), want);
    }

    #[test]
    fn native_engine_call_sequence() {
        let trace = format!("{:016x}", native_engine_turns());
        // The variable changes only the family answer, not the session.
        let out = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args([
                "--ignored",
                "--exact",
                "qwen4::session::tests::native_engine_call_sequence_child",
            ])
            .env("PLANK_QWEN4_EXACT", "0")
            .env("QWEN4_TRACE", &trace)
            .output()
            .expect("run the child");
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && text.contains("1 passed"), "{text}");
    }
}
