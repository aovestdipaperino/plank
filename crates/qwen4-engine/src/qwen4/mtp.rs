// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! CPU Multi-Token Prediction (MTP) draft path for Qwen4 (`blk.40.*` /
//! `nextn.*`), porting `qwen4_ref_mtp` (`ds4.c` ~68938).
//!
//! Layer 40 is always unsteered: steering applies to trunk layers
//! `0..n_trunk` only, and MTP drafts are verified by the steered target trunk.

use crate::error::{Error, Result};
use crate::qwen4::Config;
use crate::qwen4::attn::{self, AttnCache};
use crate::qwen4::forward::Forward;
use crate::qwen4::hc;
use crate::qwen4::model::{AttnWeights, Mixer, MtpLayerWeights};
use crate::qwen4::moe;
use crate::qwen4::ops::rms;
use crate::qwen4::rope::text_pos3;
use crate::qwen4::state::State;

/// Default leading rows of `output.weight` used for argmax-only MTP drafting
/// (BPE merge order places frequent tokens at low ids).
pub const DEFAULT_MTP_DRAFT_ROWS: usize = 65_536;

/// Output mode for a CPU MTP step.
#[derive(Debug)]
pub enum MtpOut<'a> {
    /// Update the MTP attention cache only (e.g. token 0 of a paired catch-up).
    None,
    /// Compute the draft head over `draft_rows` (`0` or `>= n_vocab` means
    /// full `n_vocab`) and return the argmax token id.
    Argmax { draft_rows: usize },
    /// Compute full `n_vocab` logits into the slice and return the argmax.
    Logits(&'a mut [f32]),
}

/// F32 reference MTP state (`qwen4_ref_state` for layer 40 alone), used for
/// bit-exact comparison against the strict-FP C oracle.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MtpRefState {
    pub attn: AttnCache,
    pub pos3: Vec<[u32; 3]>,
    pub mrope_delta: i32,
}

impl MtpRefState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

trait MtpAttnState {
    fn attend(
        &mut self,
        idx: usize,
        fwd: &Forward<'_>,
        w: &AttnWeights,
        cfg: &Config,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()>;
}

impl MtpAttnState for MtpRefState {
    fn attend(
        &mut self,
        idx: usize,
        fwd: &Forward<'_>,
        w: &AttnWeights,
        cfg: &Config,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        assert_eq!(
            self.attn.len(),
            idx,
            "MtpRefState position mismatch: cache len {} vs idx {idx}",
            self.attn.len()
        );
        let pos = i64::try_from(idx).expect("position fits i64");
        let text_pos =
            u32::try_from(pos + i64::from(self.mrope_delta)).expect("text position fits u32");
        self.pos3.push(text_pos3(text_pos));
        attn::step(
            fwd.model,
            fwd.pool,
            w,
            cfg,
            &fwd.rope,
            &mut self.attn,
            &self.pos3,
            x,
            out,
        )
    }
}

impl MtpAttnState for State {
    fn attend(
        &mut self,
        idx: usize,
        fwd: &Forward<'_>,
        w: &AttnWeights,
        cfg: &Config,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let mkv = self
            .mtp_kv
            .as_mut()
            .ok_or_else(|| Error::Unsupported("session state has no MTP KV cache".into()))?;
        mkv.zero_pad_to(idx, kv_dim);
        // Ensure pos3 covers 0..=idx; normally trunk forward has already
        // populated self.pos3 up to at least idx + 1.
        let owned_pos3: Option<Vec<[u32; 3]>>;
        let pos3: &[[u32; 3]] = if idx < self.pos3.len() {
            &self.pos3
        } else {
            let mut v = self.pos3.clone();
            for p in v.len()..=idx {
                let tp = u32::try_from(
                    i64::try_from(p).expect("pos fits i64") + i64::from(self.mrope_delta),
                )
                .expect("text pos fits u32");
                v.push(text_pos3(tp));
            }
            owned_pos3 = Some(v);
            owned_pos3.as_deref().expect("just set")
        };
        attn::step_f16(fwd.model, fwd.pool, w, cfg, &fwd.rope, mkv, pos3, x, out)?;
        self.mtp_pos = idx + 1;
        Ok(())
    }
}

/// Runs one MTP draft step on the f32 reference cache ([`MtpRefState`]),
/// matching `qwen4_ref_mtp` bit-for-bit on macOS.
///
/// # Errors
/// `Error::Unsupported` if the model has no bound MTP block; `Error::Io` or
/// `Error::Format` on weight or embedding read failure.
pub fn mtp_step_ref(
    fwd: &Forward<'_>,
    st: &mut MtpRefState,
    r_pre: &[f32],
    next_token: u32,
    idx: usize,
    out: MtpOut<'_>,
) -> Result<Option<u32>> {
    run_mtp(fwd, st, r_pre, next_token, idx, out)
}

/// Runs one MTP draft step on the session's f16 cache (`State::mtp_kv`).
/// If `idx > mtp_kv.len()`, zero-pads `mtp_kv` up to `idx` so attention
/// behaves identically to Metal's zero-initialized `LayerCache`.
///
/// # Errors
/// `Error::Unsupported` if the model or state has no MTP block; `Error::Io`
/// or `Error::Format` on weight or embedding read failure.
pub fn mtp_step_session(
    fwd: &Forward<'_>,
    st: &mut State,
    r_pre: &[f32],
    next_token: u32,
    idx: usize,
    out: MtpOut<'_>,
) -> Result<Option<u32>> {
    run_mtp(fwd, st, r_pre, next_token, idx, out)
}

fn run_mtp<S: MtpAttnState>(
    fwd: &Forward<'_>,
    st: &mut S,
    r_pre: &[f32],
    next_token: u32,
    idx: usize,
    out: MtpOut<'_>,
) -> Result<Option<u32>> {
    let m = fwd.model;
    let pool = fwd.pool;
    let cfg = m.config();
    let mtp: &MtpLayerWeights = m
        .mtp()
        .ok_or_else(|| Error::Unsupported("model has no MTP block".into()))?;
    let Mixer::Attn(attn_w) = &mtp.layer.mixer else {
        return Err(Error::Format("MTP layer mixer must be attention".into()));
    };

    let embd = cfg.n_embd;
    let hc_dim = cfg.hc_dim();
    assert!(r_pre.len() >= hc_dim, "r_pre too short for hc_dim={hc_dim}");

    let mut e = vec![0.0f32; embd];
    m.embedding(next_token, &mut e)?;

    let enorm = m.f32s(&mtp.enorm)?;
    let hnorm = m.f32s(&mtp.hnorm)?;
    let mut en = vec![0.0f32; embd];
    let mut hn = vec![0.0f32; hc_dim];
    rms(&mut en, &e, Some(&enorm), cfg.rms_eps);
    // Single RMS over all hc_dim = n_hc * n_embd values, NOT grouped per stream.
    rms(&mut hn, &r_pre[..hc_dim], Some(&hnorm), cfg.rms_eps);

    // eh_proj = [W_e | W_h] over concat(en, hn_s): compute W_e * en once,
    // then W_h * hn_s + ep per stream, matching qwen4_ref_mtp exactly.
    let eh_proj = m.rows(&mtp.eh_proj)?;
    let mut cat = vec![0.0f32; 2 * embd];
    cat[..embd].copy_from_slice(&en);
    let mut ep = vec![0.0f32; embd];
    pool.matvec(&eh_proj, &cat, &mut ep);

    cat[..embd].fill(0.0);
    let mut res = vec![0.0f32; hc_dim];
    for s in 0..cfg.n_hc {
        cat[embd..].copy_from_slice(&hn[s * embd..(s + 1) * embd]);
        let dst = &mut res[s * embd..(s + 1) * embd];
        pool.matvec(&eh_proj, &cat, dst);
        for (r, &e_v) in dst.iter_mut().zip(&ep) {
            *r += e_v;
        }
    }

    let mut mixed = vec![0.0f32; embd];
    let mut blk = vec![0.0f32; embd];
    let mut inj = vec![0.0f32; cfg.n_hc];

    hc::mix(
        m,
        pool,
        &mtp.layer.hc_attn,
        &res,
        &mut mixed,
        Some(&mut inj),
    )?;
    st.attend(idx, fwd, attn_w, cfg, &mixed, &mut blk)?;
    hc::combine(&mut res, &blk, &inj);

    hc::mix(m, pool, &mtp.layer.hc_ffn, &res, &mut mixed, Some(&mut inj))?;
    // Layer 40 is never steered.
    moe::step(m, pool, &mtp.layer.ffn, cfg, &mixed, &mut blk, None)?;
    hc::combine(&mut res, &blk, &inj);

    match out {
        MtpOut::None => Ok(None),
        MtpOut::Logits(logits) => {
            assert!(
                logits.len() >= cfg.n_vocab,
                "logits slice too short ({} < {})",
                logits.len(),
                cfg.n_vocab
            );
            hc::mix(m, pool, &mtp.hc_head, &res, &mut mixed, None)?;
            pool.matvec(&m.rows(m.output())?, &mixed, &mut logits[..cfg.n_vocab]);
            Ok(Some(argmax_f32(&logits[..cfg.n_vocab])))
        }
        MtpOut::Argmax { draft_rows } => {
            let head_rows = resolve_draft_rows(draft_rows, cfg.n_vocab);
            hc::mix(m, pool, &mtp.hc_head, &res, &mut mixed, None)?;
            let mut out_w = m.rows(m.output())?;
            out_w.rows = head_rows;
            let mut logits = vec![0.0f32; head_rows];
            pool.matvec(&out_w, &mixed, &mut logits);
            Ok(Some(argmax_f32(&logits)))
        }
    }
}

/// Resolves a requested draft-head row count (`0` or `>= n_vocab` -> `n_vocab`).
#[must_use]
pub const fn resolve_draft_rows(draft_rows: usize, n_vocab: usize) -> usize {
    if draft_rows == 0 || draft_rows >= n_vocab {
        n_vocab
    } else {
        draft_rows
    }
}

/// Active leading row count for argmax-only MTP drafting, honoring
/// `PLANK_QWEN4_MTP_DRAFT_ROWS` (default `65_536`; `0` or `>= n_vocab` means
/// full `n_vocab`).
#[must_use]
pub fn draft_rows_from_env(n_vocab: usize) -> usize {
    let raw = std::env::var("PLANK_QWEN4_MTP_DRAFT_ROWS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_MTP_DRAFT_ROWS);
    resolve_draft_rows(raw, n_vocab)
}

/// Whether MTP speculative decoding is allowed by `PLANK_QWEN4_MTP` (default
/// `true`; `"0"`, `"false"`, `"no"`, `"off"` disable it for A/B debugging).
#[must_use]
pub fn mtp_enabled_from_env() -> bool {
    let Ok(val) = std::env::var("PLANK_QWEN4_MTP") else {
        return true;
    };
    let s = val.trim();
    !(s.eq_ignore_ascii_case("0")
        || s.eq_ignore_ascii_case("false")
        || s.eq_ignore_ascii_case("no")
        || s.eq_ignore_ascii_case("off"))
}

/// Argmax over a non-empty f32 slice, breaking ties to the lowest index.
///
/// # Panics
/// If `vals` is empty or its length exceeds `u32::MAX`.
#[must_use]
pub fn argmax_f32(vals: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = vals[0];
    for (i, &v) in vals.iter().enumerate().skip(1) {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    u32::try_from(best_i).expect("vocab index fits u32")
}
