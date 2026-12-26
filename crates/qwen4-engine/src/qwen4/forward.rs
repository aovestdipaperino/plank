// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! One token through the Qwen4 f32 reference trunk (ds4.c 68ba9aa5):
//! `qwen4_ref_layer` (~68888), `qwen4_ref_output` (~68903) and
//! `qwen4_ref_forward_token` (~68909), with the state of `qwen4_ref_state`
//! (~68492).

use crate::error::Result;
use crate::qwen4::Config;
use crate::qwen4::attn::{self, AttnCache};
use crate::qwen4::gdn::{self, GdnState};
use crate::qwen4::hc;
use crate::qwen4::model::AttnWeights;
use crate::qwen4::model::{Mixer, Model};
use crate::qwen4::moe;
use crate::qwen4::ple::{self, PleState};
use crate::qwen4::pool::Pool;
use crate::qwen4::rope::{Rope, text_pos3};
use crate::qwen4::state::State;
use crate::qwen4::steering::{self, SteeringConfig};

/// The reference's state (`qwen4_ref_state`), f32 throughout: the C
/// oracle. The session uses `state::State`, the same with the f16 cache.
///
/// `gdn` and `attn` have one entry per trunk layer, as the C's `[layer]`
/// arrays do; an entry is used only by a layer of its kind, and the other
/// kind's entries stay empty.
#[derive(Debug, Clone, PartialEq)]
pub struct RefState {
    pub gdn: Vec<GdnState>,
    pub attn: Vec<AttnCache>,
    pub ple: PleState,
    pub pos3: Vec<[u32; 3]>,
    pub mrope_delta: i32,
}

impl RefState {
    /// The state before the first token (`qwen4_ref_state_init`).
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
            attn: vec![AttnCache::default(); n],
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
}

/// The per-layer access the shared layer loop needs from a state.
trait TokenState {
    fn len(&self) -> usize;
    fn mrope_delta(&self) -> i32;
    fn push_pos3(&mut self, p: [u32; 3]);
    fn ple_mut(&mut self) -> &mut PleState;
    fn gdn_mut(&mut self, il: usize) -> &mut GdnState;
    /// Attention at trunk layer `il` for the newest position.
    fn attend(
        &mut self,
        il: usize,
        fwd: &Forward<'_>,
        w: &AttnWeights,
        cfg: &Config,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()>;
}

impl TokenState for RefState {
    fn len(&self) -> usize {
        self.pos3.len()
    }
    fn mrope_delta(&self) -> i32 {
        self.mrope_delta
    }
    fn push_pos3(&mut self, p: [u32; 3]) {
        self.pos3.push(p);
    }
    fn ple_mut(&mut self) -> &mut PleState {
        &mut self.ple
    }
    fn gdn_mut(&mut self, il: usize) -> &mut GdnState {
        &mut self.gdn[il]
    }
    fn attend(
        &mut self,
        il: usize,
        fwd: &Forward<'_>,
        w: &AttnWeights,
        cfg: &Config,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        attn::step(
            fwd.model,
            fwd.pool,
            w,
            cfg,
            &fwd.rope,
            &mut self.attn[il],
            &self.pos3,
            x,
            out,
        )
    }
}

impl TokenState for State {
    fn len(&self) -> usize {
        self.pos3.len()
    }
    fn mrope_delta(&self) -> i32 {
        self.mrope_delta
    }
    fn push_pos3(&mut self, p: [u32; 3]) {
        self.pos3.push(p);
    }
    fn ple_mut(&mut self) -> &mut PleState {
        &mut self.ple
    }
    fn gdn_mut(&mut self, il: usize) -> &mut GdnState {
        &mut self.gdn[il]
    }
    fn attend(
        &mut self,
        il: usize,
        fwd: &Forward<'_>,
        w: &AttnWeights,
        cfg: &Config,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        attn::step_f16(
            fwd.model,
            fwd.pool,
            w,
            cfg,
            &fwd.rope,
            &mut self.kv[il],
            &self.pos3,
            x,
            out,
        )
    }
}

/// Optional overrides for diagnostics; the default does nothing.
pub trait Hooks {
    /// Experts to use at trunk layer `il` instead of the router's choice.
    fn experts(&mut self, _il: usize) -> Option<Vec<usize>> {
        None
    }
}

/// The no-op [`Hooks`].
#[derive(Debug, Clone, Copy, Default)]
pub struct NoHooks;

impl Hooks for NoHooks {}

/// The CPU forward pass over one open model.
#[derive(Debug)]
pub struct Forward<'m> {
    pub model: &'m Model,
    pub pool: &'m Pool,
    pub rope: Rope,
    pub steering: Option<&'m SteeringConfig>,
}

impl<'m> Forward<'m> {
    /// `yarn_factor` is the open `YaRN` option (`None`: off).
    #[must_use]
    pub fn new(model: &'m Model, pool: &'m Pool, yarn_factor: Option<f64>) -> Self {
        Self {
            model,
            pool,
            rope: Rope::from_config(model.config(), yarn_factor),
            steering: None,
        }
    }

    /// Attaches optional directional steering for the trunk layers.
    #[must_use]
    pub const fn with_steering(mut self, steering: Option<&'m SteeringConfig>) -> Self {
        self.steering = steering;
        self
    }

    /// `qwen4_ref_forward_token` at `pos = st.len()`: the embedding row
    /// copied to the `n_hc` streams, the text M-RoPE position
    /// (`qwen4_mrope_pos` with no vision span: `pos + mrope_delta` on all
    /// three axes), trunk layers `0..n_trunk` (the MTP block excluded), then,
    /// when `logits` is given, the output hyper-connection mix (no inject)
    /// and the output matvec. `streams` (`n_trunk * hc_dim` values) receives
    /// the stream after every trunk layer.
    ///
    /// Each layer is `qwen4_ref_layer`: PLE on the PLE layer, the attention
    /// mix, GDN or attention, combine, the FFN mix, the `MoE` (whose experts
    /// `hooks` may pin), combine.
    ///
    /// # Errors
    /// `Error::Io` when a weight or n-gram row cannot be read;
    /// `Error::Format` for a token outside the vocabulary.
    ///
    /// # Panics
    /// If `logits` or `streams` is shorter than its shape, the position does
    /// not fit u32, or a pool worker panics.
    pub fn token(
        &self,
        st: &mut RefState,
        token: u32,
        logits: Option<&mut [f32]>,
        streams: Option<&mut [f32]>,
        hooks: &mut dyn Hooks,
    ) -> Result<()> {
        self.run(st, token, logits, streams, None, hooks)
    }

    /// [`Self::token`] that also writes the post-trunk, pre-output-mixer
    /// residual stream (`hc_dim` values) into `r_pre` for MTP drafting.
    ///
    /// # Errors
    /// As [`Self::token`].
    ///
    /// # Panics
    /// As [`Self::token`].
    pub fn token_with_stream(
        &self,
        st: &mut RefState,
        token: u32,
        logits: Option<&mut [f32]>,
        r_pre: Option<&mut [f32]>,
        hooks: &mut dyn Hooks,
    ) -> Result<()> {
        self.run(st, token, logits, None, r_pre, hooks)
    }

    /// [`Self::token`] over a session [`State`]: the identical layer loop,
    /// attention through `attn::step_f16` (K/V f16 at rest, cached pooled
    /// block keys).
    ///
    /// # Errors
    /// As [`Self::token`].
    ///
    /// # Panics
    /// As [`Self::token`].
    pub fn token_session(
        &self,
        st: &mut State,
        token: u32,
        logits: Option<&mut [f32]>,
        hooks: &mut dyn Hooks,
    ) -> Result<()> {
        self.run(st, token, logits, None, None, hooks)
    }

    /// [`Self::token_session`] that also writes the post-trunk,
    /// pre-output-mixer residual stream (`hc_dim` values) into `r_pre` for
    /// MTP drafting.
    ///
    /// # Errors
    /// As [`Self::token`].
    ///
    /// # Panics
    /// As [`Self::token`].
    pub fn token_session_with_stream(
        &self,
        st: &mut State,
        token: u32,
        logits: Option<&mut [f32]>,
        r_pre: Option<&mut [f32]>,
        hooks: &mut dyn Hooks,
    ) -> Result<()> {
        self.run(st, token, logits, None, r_pre, hooks)
    }

    /// A diagnostic sibling of [`Self::token_session`]: no logits, and
    /// `streams` (`n_trunk * hc_dim` values) receives the stream after
    /// every trunk layer, as [`Self::token`]'s `streams` does.
    ///
    /// # Errors
    /// As [`Self::token`].
    ///
    /// # Panics
    /// As [`Self::token`].
    pub fn token_session_streams(
        &self,
        st: &mut State,
        token: u32,
        streams: &mut [f32],
    ) -> Result<()> {
        self.run(st, token, None, Some(streams), None, &mut NoHooks)
    }

    /// Like [`Self::token_session`], but injects an external visual embedding
    /// row (`n_embd` floats), an explicit 3D M-RoPE position `[t, y, x]`, and
    /// `ple_tok` for the per-layer n-gram table.
    ///
    /// # Errors
    /// `Error::Io` when a weight or n-gram row cannot be read; `Error::Format`
    /// when `embd.len() != cfg.n_embd`.
    pub fn vision_token_session(
        &self,
        st: &mut State,
        embd: &[f32],
        pos3: [u32; 3],
        ple_tok: u32,
        logits: Option<&mut [f32]>,
    ) -> Result<()> {
        self.run_embd(
            st,
            Some(embd),
            Some(pos3),
            ple_tok,
            logits,
            None,
            None,
            &mut NoHooks,
        )
    }

    /// The layer loop shared by the reference and the session.
    fn run<S: TokenState>(
        &self,
        st: &mut S,
        token: u32,
        logits: Option<&mut [f32]>,
        streams: Option<&mut [f32]>,
        r_pre: Option<&mut [f32]>,
        hooks: &mut dyn Hooks,
    ) -> Result<()> {
        self.run_embd(st, None, None, token, logits, streams, r_pre, hooks)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_embd<S: TokenState>(
        &self,
        st: &mut S,
        ext_embd: Option<&[f32]>,
        ext_pos3: Option<[u32; 3]>,
        token: u32,
        logits: Option<&mut [f32]>,
        mut streams: Option<&mut [f32]>,
        r_pre: Option<&mut [f32]>,
        hooks: &mut dyn Hooks,
    ) -> Result<()> {
        let (m, pool) = (self.model, self.pool);
        let cfg = m.config();
        let (embd, hc_dim) = (cfg.n_embd, cfg.hc_dim());
        let mut res = vec![0.0f32; hc_dim];
        if let Some(ext) = ext_embd {
            if ext.len() != embd {
                return Err(crate::Error::Format(format!(
                    "qwen4 vision: expected {embd} floats, got {}",
                    ext.len()
                )));
            }
            res[..embd].copy_from_slice(ext);
        } else {
            m.embedding(token, &mut res[..embd])?;
        }
        for s in 1..cfg.n_hc {
            res.copy_within(..embd, s * embd);
        }
        if let Some(p3) = ext_pos3 {
            st.push_pos3(p3);
        } else {
            // `(uint32_t)((int64_t)p + delta)`; text never moves below zero.
            let pos = i64::try_from(st.len()).expect("position fits i64");
            let text_pos =
                u32::try_from(pos + i64::from(st.mrope_delta())).expect("text position fits u32");
            st.push_pos3(text_pos3(text_pos));
        }

        let mut mixed = vec![0.0f32; embd];
        let mut blk = vec![0.0f32; embd];
        let mut inj = vec![0.0f32; cfg.n_hc];
        for il in 0..cfg.n_trunk() {
            let l = m.layer(il);
            if let Some(w) = &l.ple {
                ple::apply(m, pool, w, st.ple_mut(), token, &mut res)?;
            }
            hc::mix(m, pool, &l.hc_attn, &res, &mut mixed, Some(&mut inj))?;
            match &l.mixer {
                Mixer::Gdn(w) => gdn::step(m, pool, w, cfg, st.gdn_mut(il), &mixed, &mut blk)?,
                Mixer::Attn(w) => st.attend(il, self, w, cfg, &mixed, &mut blk)?,
            }
            if let Some(st_cfg) = self.steering
                && st_cfg.attn_scale() != 0.0
            {
                steering::project_rows(&mut blk, st_cfg.layer_dir(il), st_cfg.attn_scale());
            }
            hc::combine(&mut res, &blk, &inj);
            hc::mix(m, pool, &l.hc_ffn, &res, &mut mixed, Some(&mut inj))?;
            let pin = hooks.experts(il);
            moe::step(m, pool, &l.ffn, cfg, &mixed, &mut blk, pin.as_deref())?;
            hc::combine(&mut res, &blk, &inj);
            if let Some(st_cfg) = self.steering
                && st_cfg.ffn_scale() != 0.0
            {
                steering::project_rows(&mut res, st_cfg.layer_dir(il), st_cfg.ffn_scale());
            }
            if let Some(s) = streams.as_deref_mut() {
                s[il * hc_dim..(il + 1) * hc_dim].copy_from_slice(&res);
            }
        }
        if let Some(r_out) = r_pre {
            r_out[..hc_dim].copy_from_slice(&res);
        }
        if let Some(logits) = logits {
            hc::mix(m, pool, m.output_hc(), &res, &mut mixed, None)?;
            pool.matvec(&m.rows(m.output())?, &mixed, logits);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::tests::a3b_config;

    #[test]
    fn ref_state_starts_empty_with_one_entry_per_trunk_layer() {
        let cfg = a3b_config();
        let st = RefState::new(&cfg);
        assert!(st.is_empty());
        assert_eq!(st.len(), 0);
        assert_eq!(st.mrope_delta, 0);
        assert_eq!(st.gdn.len(), cfg.n_trunk());
        assert_eq!(st.attn.len(), cfg.n_trunk());
        assert_eq!(st.ple, PleState::new(&cfg));
        for il in 0..cfg.n_trunk() {
            assert!(st.attn[il].is_empty());
            if cfg.is_linear(il) {
                assert_eq!(st.gdn[il], GdnState::new(&cfg));
            } else {
                assert!(st.gdn[il].s.is_empty() && st.gdn[il].hist.is_empty());
            }
        }
    }
}
