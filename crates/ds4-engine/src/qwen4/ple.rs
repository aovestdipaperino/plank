// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The hashed n-gram PLE block of the Qwen4 f32 reference (ds4.c 68ba9aa5):
//! `qwen4_ple_step` (~68573) and `qwen4_ref_ple` (~68595).

use crate::error::Result;
use crate::quant::f64_to_f32;
use crate::qwen4::Config;
use crate::qwen4::model::{Model, PleWeights};
use crate::qwen4::ops::{grouped_rms, sigmoid_stable, silu};
use crate::qwen4::pool::{MatvecJob, Pool};

/// Previous tokens, newest first (`ple_prev`), and the normed-row history
/// (`ple_hist`, `(ple_conv - 1) * ple_ngram` rows of `hc_dim`, oldest first).
///
/// The C shifts a `DS4_MAX_PLE_NGRAM`-long (8) `prev` array but reads only
/// its first `ngram - 1` entries, so `prev` holds `ngram - 1` here.
#[derive(Debug, Clone, PartialEq)]
pub struct PleState {
    pub prev: Vec<u32>,
    pub hist: Vec<f32>,
}

impl PleState {
    /// `prev` filled with `ple_eos`, `hist` zeros (`qwen4_ref_state_init`).
    #[must_use]
    pub fn new(cfg: &Config) -> Self {
        Self {
            prev: vec![cfg.ple_eos; cfg.ple_ngram - 1],
            hist: vec![0.0; (cfg.ple_conv - 1) * cfg.ple_ngram * cfg.hc_dim()],
        }
    }
}

/// The hash parameters (`g_ds4_qwen4_ple`).
#[derive(Debug, Clone, PartialEq)]
pub struct PleHash {
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab: Vec<u64>,
    pub eos: u32,
    pub ngram: usize,
    pub heads_per_ngram: usize,
}

impl PleHash {
    /// The parameters `Config` read from the GGUF.
    #[must_use]
    pub fn from_config(cfg: &Config) -> Self {
        Self {
            multipliers: cfg.ple_multipliers.clone(),
            head_offsets: cfg.ple_head_offsets.clone(),
            head_vocab: cfg.ple_head_vocab.clone(),
            eos: cfg.ple_eos,
            ngram: cfg.ple_ngram,
            heads_per_ngram: cfg.ple_heads_per_ngram,
        }
    }
}

/// `qwen4_ple_step`: the `(ngram - 1) * heads_per_ngram` table rows for
/// `token`, then advances `prev` (newest first, `ngram - 1` entries).
///
/// The context is `token` followed by `prev`, cut to EOS at and after the
/// first EOS; for each order `n` in `2..=ngram` the u64 hash is
/// `ctx[0] * mult[0] ^ ... ^ ctx[n-1] * mult[n-1]` (wrapping), and head `h`
/// reads row `(uint32_t)(hash % vocab[h]) + offset[h]` (u32, wrapping).
///
/// # Panics
/// If `prev` is shorter than `ngram - 1`, or a hash or offset does not fit
/// u32 (never, for a validated `Config`).
pub fn step_rows(h: &PleHash, token: u32, prev: &mut [u32], rows: &mut [u32]) {
    let mut ctx = vec![u64::from(token); h.ngram];
    let mut cut = false;
    for s in 1..h.ngram {
        let t = if cut { h.eos } else { prev[s - 1] };
        cut = cut || t == h.eos;
        ctx[s] = u64::from(if cut { h.eos } else { t });
    }
    for n in 2..=h.ngram {
        let mut mixed = ctx[0].wrapping_mul(h.multipliers[0]);
        for (&c, &mult) in ctx[1..n].iter().zip(&h.multipliers[1..n]) {
            mixed ^= c.wrapping_mul(mult);
        }
        for g in 0..h.heads_per_ngram {
            let head = (n - 2) * h.heads_per_ngram + g;
            let row = u32::try_from(mixed % h.head_vocab[head]).expect("hash row fits u32");
            let off = u32::try_from(h.head_offsets[head]).expect("head offset fits u32");
            rows[head] = row.wrapping_add(off);
        }
    }
    let len = h.ngram - 1;
    for s in (1..len).rev() {
        prev[s] = prev[s - 1];
    }
    if len > 0 {
        prev[0] = token;
    }
}

/// `(double)E` and `sqrt((double)E)` for the gate scale.
fn sqrt_len(n: usize) -> f64 {
    f64::from(u32::try_from(n).expect("width fits u32")).sqrt()
}

/// `qwen4_ref_ple`: hash `token` into n-gram rows (advancing `st.prev`),
/// read them, project to key (`hc_dim`) and value (`n_embd`), gate each
/// stream by `sigmoid(sign(g) * sqrt(max(|g|, 1e-6)))` of the scaled dot of
/// the normed key with the normed residual, normalise, run the depthwise
/// conv (kernel `ple_conv`, dilated by `ple_ngram`) over the history, and
/// `R[c] += gated[c] + silu(conv[c])`. The history then shifts by one row
/// and takes this step's normed row.
///
/// # Errors
/// `Error::Io` when a weight or an n-gram row cannot be read; `Error::Format`
/// for a row outside the table.
pub fn apply(
    m: &Model,
    pool: &Pool,
    w: &PleWeights,
    st: &mut PleState,
    token: u32,
    r: &mut [f32],
) -> Result<()> {
    let cfg = m.config();
    let (embd, hc, eps) = (cfg.n_embd, cfg.n_hc, cfg.rms_eps);
    let hc_dim = cfg.hc_dim();
    let (taps, dil) = (cfg.ple_conv, cfg.ple_ngram);
    let hist_rows = (taps - 1) * dil;

    let mut rows = vec![0u32; cfg.ple_heads()];
    step_rows(&PleHash::from_config(cfg), token, &mut st.prev, &mut rows);
    let mut emb = vec![0.0f32; rows.len() * cfg.ple_head_dim];
    m.ngram_rows(&rows, &mut emb)?;

    let mut key = vec![0.0f32; hc_dim];
    let mut value = vec![0.0f32; embd];
    pool.matvecs(&mut [
        MatvecJob {
            w: m.rows(&w.key)?,
            x: &emb,
            out: &mut key,
        },
        MatvecJob {
            w: m.rows(&w.value)?,
            x: &emb,
            out: &mut value,
        },
    ]);
    let mut keyn = vec![0.0f32; hc_dim];
    grouped_rms(&mut keyn, &key, Some(&m.f32s(&w.norm_key)?), hc, eps);
    let mut query = vec![0.0f32; hc_dim];
    grouped_rms(
        &mut query,
        &r[..hc_dim],
        Some(&m.f32s(&w.norm_query)?),
        hc,
        eps,
    );

    let scale = sqrt_len(embd);
    let mut gated = vec![0.0f32; hc_dim];
    for s in 0..hc {
        let span = s * embd..(s + 1) * embd;
        let mut dot = 0.0f64;
        for (&k, &q) in keyn[span.clone()].iter().zip(&query[span.clone()]) {
            dot += f64::from(k) * f64::from(q);
        }
        let g = f64_to_f32(dot / scale);
        let mag = g.abs().max(1e-6).sqrt();
        let signed = if g > 0.0 {
            mag
        } else if g < 0.0 {
            -mag
        } else {
            0.0
        };
        let g = sigmoid_stable(signed);
        for (o, &v) in gated[span].iter_mut().zip(&value) {
            *o = g * v;
        }
    }
    let mut normed = vec![0.0f32; hc_dim];
    grouped_rms(&mut normed, &gated, Some(&m.f32s(&w.norm_conv)?), hc, eps);

    let cw = m.f32s(&w.conv)?;
    for c in 0..hc_dim {
        let mut acc = 0.0f64;
        for k in 0..taps {
            let back = (taps - 1 - k) * dil;
            let xk = if back == 0 {
                normed[c]
            } else {
                st.hist[(hist_rows - back) * hc_dim + c]
            };
            acc += f64::from(cw[c * taps + k]) * f64::from(xk);
        }
        r[c] += gated[c] + silu(f64_to_f32(acc));
    }
    st.hist.copy_within(hc_dim.., 0);
    st.hist[(hist_rows - 1) * hc_dim..].copy_from_slice(&normed);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::tests::a3b_config;

    #[test]
    fn hash_and_state_follow_the_config() {
        let cfg = a3b_config();
        let h = PleHash::from_config(&cfg);
        assert_eq!(h.multipliers, cfg.ple_multipliers);
        assert_eq!(h.head_offsets, cfg.ple_head_offsets);
        assert_eq!(h.head_vocab, cfg.ple_head_vocab);
        assert_eq!(h.eos, cfg.ple_eos);
        assert_eq!(h.ngram, cfg.ple_ngram);
        assert_eq!(h.heads_per_ngram, cfg.ple_heads_per_ngram);
        let st = PleState::new(&cfg);
        assert_eq!(st.prev, vec![cfg.ple_eos; cfg.ple_ngram - 1]);
        assert_eq!(
            st.hist.len(),
            (cfg.ple_conv - 1) * cfg.ple_ngram * cfg.hc_dim()
        );
        assert!(st.hist.iter().all(|&v| v.to_bits() == 0));
    }
}
