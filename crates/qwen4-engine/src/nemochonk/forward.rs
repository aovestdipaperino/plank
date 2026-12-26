// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The `NemoChonk` trunk, one token at a time on the CPU:
//! `llama_model_nemochonk::graph::build_trunk` and the graph constructor that
//! applies `output` to its result (llama.cpp `src/models/nemochonk.cpp`).
//!
//! The token's embedding is copied into all `n_stream` hyper-connection
//! streams (`ggml_repeat_4d` of the `[1, n_embd]` row, so the stream index is
//! the fastest one: `streams[d * n_stream + s]`). Each block then reads its
//! mixer input from the streams (`read(hc_attn_read, attn_norm)`), and, when
//! its FFN is the latent `MoE`, also reads the routed input
//! (`read(hc_moe_read, ffn_pre_exp_norm)`) *before* the mixer writes back.
//! The mixer (GDN or MQA) output is written with `hc_attn_mix`/`hc_attn_write`;
//! a block with an FFN reads again (`hc_ffn_read`, `ffn_norm`), runs the
//! `MoE` (`build_moe(cur, shortcut)`) or the dense `ReLU²` FFN, and writes
//! with `hc_ffn_mix`/`hc_ffn_write`. After the last block
//! `read(hc_head_read, output_norm)` is the final hidden state and `output`
//! maps it to logits.

use super::attn::{self, AttnCache};
use super::config::{Config, Mixer};
use super::ffn;
use super::gdn::{self, GdnState};
use super::model::{FfnW, HcRead, HcWrite, MixerW, Model};
use super::ops::{hc_read, hc_write};
use crate::error::Result;
use crate::qwen4::pool::Pool;
use crate::qwen4::steering::{SteeringConfig, project_rows};

/// Projects each hyper-connection stream `s in 0..n_stream` of `streams`
/// (`[n_embd][n_stream]`) in-place against `dir` (`[n_embd]`):
/// `x -= scale * dot(x, dir) * dir`.
pub fn steer_streams_in_place(
    streams: &mut [f32],
    n_embd: usize,
    n_stream: usize,
    dir: &[f32],
    scale: f32,
) {
    if scale == 0.0 || n_embd == 0 || n_stream == 0 {
        return;
    }
    debug_assert_eq!(streams.len(), n_embd * n_stream);
    debug_assert_eq!(dir.len(), n_embd);
    for s in 0..n_stream {
        let mut dot = 0.0f32;
        for (d, &w) in dir.iter().enumerate() {
            dot += streams[d * n_stream + s] * w;
        }
        let coeff = scale * dot;
        for (d, &w) in dir.iter().enumerate() {
            streams[d * n_stream + s] -= coeff * w;
        }
    }
}

/// One block's recurrent state: the GDN state or the attention cache.
#[derive(Debug, Clone, PartialEq)]
pub enum LayerState {
    Gdn(GdnState),
    Attn(AttnCache),
}

/// A sequence's state across every block; `pos` counts the tokens stepped.
#[derive(Debug, Clone, PartialEq)]
pub struct State {
    pub layers: Vec<LayerState>,
    pub pos: usize,
}

impl State {
    /// The empty state a fresh sequence starts from.
    #[must_use]
    pub fn new(cfg: &Config) -> Self {
        Self {
            layers: cfg
                .mixers
                .iter()
                .map(|m| match m {
                    Mixer::Gdn => LayerState::Gdn(GdnState::new(cfg)),
                    Mixer::Attn => LayerState::Attn(AttnCache::default()),
                })
                .collect(),
            pos: 0,
        }
    }
}

/// `read` in `build_trunk`: the streams weighted by `r.read`, `RMSNorm`'d with `r.norm`.
fn read(m: &Model, r: &HcRead, streams: &[f32], out: &mut [f32]) -> Result<()> {
    hc_read(
        out,
        streams,
        &m.f32s(&r.read)?,
        &m.f32s(&r.norm)?,
        m.config().rms_eps,
    );
    Ok(())
}

/// `write` in `build_trunk`: `mix · streams + write ⊗ update`.
fn write(m: &Model, w: &HcWrite, streams: &mut [f32], update: &[f32]) -> Result<()> {
    hc_write(streams, &m.f32s(&w.mix)?, &m.f32s(&w.write)?, update);
    Ok(())
}

/// Block `il` over one token's streams.
fn block(
    m: &Model,
    pool: &Pool,
    il: usize,
    ls: &mut LayerState,
    streams: &mut [f32],
    steering: Option<&SteeringConfig>,
) -> Result<()> {
    let n_embd = m.config().n_embd;
    let layer = m.layer(il);
    let mut cur = vec![0f32; n_embd];
    read(m, &layer.attn_read, streams, &mut cur)?;
    let shortcut = match &layer.ffn {
        FfnW::Moe(w) => {
            let mut routed = vec![0f32; n_embd];
            read(m, &w.read, streams, &mut routed)?;
            Some(routed)
        }
        _ => None,
    };
    let mut upd = vec![0f32; n_embd];
    match (&layer.mixer, ls) {
        (MixerW::Gdn(w), LayerState::Gdn(st)) => gdn::step(m, pool, w, st, &cur, &mut upd)?,
        (MixerW::Attn(w), LayerState::Attn(cache)) => {
            attn::step(m, pool, w, cache, &cur, &mut upd)?;
        }
        _ => unreachable!("State::new follows the config's mixers"),
    }
    if let Some(sc) = steering
        && sc.attn_scale() != 0.0
    {
        project_rows(&mut upd, sc.layer_dir(il), sc.attn_scale());
    }
    write(m, &layer.attn_write, streams, &upd)?;
    if let (Some(rd), Some(wr)) = (&layer.ffn_read, &layer.ffn_write) {
        read(m, rd, streams, &mut cur)?;
        match (&layer.ffn, &shortcut) {
            (FfnW::Moe(w), Some(routed)) => ffn::moe(m, pool, w, &cur, routed, &mut upd)?,
            (FfnW::Dense(w), _) => ffn::dense(m, pool, w, &cur, &mut upd)?,
            _ => unreachable!("a block with an FFN read has an FFN"),
        }
        write(m, wr, streams, &upd)?;
    }
    if let Some(sc) = steering
        && sc.ffn_scale() != 0.0
    {
        steer_streams_in_place(
            streams,
            n_embd,
            m.config().n_stream,
            sc.layer_dir(il),
            sc.ffn_scale(),
        );
    }
    Ok(())
}

fn trunk_embd(
    m: &Model,
    pool: &Pool,
    st: &mut State,
    x: &[f32],
    mut sums: Option<&mut [f64]>,
    steering: Option<&SteeringConfig>,
) -> Result<Vec<f32>> {
    let cfg = m.config();
    // Refuse before any block mutates its state.
    attn::check_room(cfg, st.pos)?;
    let (n, ns) = (cfg.n_embd, cfg.n_stream);
    if x.len() != n {
        return Err(crate::Error::Format(format!(
            "nemochonk vision: expected {n} floats, got {}",
            x.len()
        )));
    }
    let mut streams: Vec<f32> = x.iter().flat_map(|&v| std::iter::repeat_n(v, ns)).collect();
    for (il, ls) in st.layers.iter_mut().enumerate() {
        block(m, pool, il, ls, &mut streams, steering)?;
        if let Some(s) = sums.as_deref_mut() {
            s[il] += streams.iter().map(|&v| f64::from(v)).sum::<f64>();
        }
    }
    st.pos += 1;
    Ok(streams)
}

/// Runs one token through every block; `sums`, when given, gets each block's
/// stream sum added at its index.
fn trunk(
    m: &Model,
    pool: &Pool,
    st: &mut State,
    token: u32,
    sums: Option<&mut [f64]>,
    steering: Option<&SteeringConfig>,
) -> Result<Vec<f32>> {
    let cfg = m.config();
    attn::check_room(cfg, st.pos)?;
    let mut x = vec![0f32; cfg.n_embd];
    m.embedding(token, &mut x)?;
    trunk_embd(m, pool, st, &x, sums, steering)
}

/// Runs one external embedding vector (`n_embd` floats); returns logits when `want_logits`.
///
/// # Errors
/// Context overflow, embedding dimension mismatch, or weight read failure.
pub fn step_embd_with_steering(
    m: &Model,
    pool: &Pool,
    st: &mut State,
    embd: &[f32],
    want_logits: bool,
    steering: Option<&SteeringConfig>,
) -> Result<Option<Vec<f32>>> {
    let streams = trunk_embd(m, pool, st, embd, None, steering)?;
    if !want_logits {
        return Ok(None);
    }
    let mut h = vec![0f32; m.config().n_embd];
    hc_read(
        &mut h,
        &streams,
        &m.f32s(m.head_read())?,
        &m.f32s(m.output_norm())?,
        m.config().rms_eps,
    );
    let out = m.rows(m.output())?;
    let mut logits = vec![0f32; out.rows];
    pool.matvec(&out, &h, &mut logits);
    Ok(Some(logits))
}

/// Runs one token; returns the logits (`n_vocab`) when `want_logits`.
///
/// # Errors
/// `Error::Unsupported` past the header's `context_length` (`cfg.n_ctx`)
/// positions, and a token outside the vocabulary: both are refused before
/// any block runs, so the state is untouched. Any other error, such as a weight that cannot be read, can come
/// after earlier blocks (or this block's mixer, when its FFN fails) have
/// advanced their state while `st.pos` has not moved, so `st` is then
/// inconsistent and the caller must restore it from a snapshot (a clone taken
/// before the call) rather than retry on it. With `want_logits`, a failed
/// read of the head weights comes after every block ran and `st.pos` moved:
/// the state is fully advanced but no logits came back, so `st.pos` cannot
/// tell a partial step from a whole one.
pub fn step(
    m: &Model,
    pool: &Pool,
    st: &mut State,
    token: u32,
    want_logits: bool,
) -> Result<Option<Vec<f32>>> {
    step_with_steering(m, pool, st, token, want_logits, None)
}

/// As [`step`], applying optional directional steering at each block.
///
/// # Errors
/// As [`step`].
pub fn step_with_steering(
    m: &Model,
    pool: &Pool,
    st: &mut State,
    token: u32,
    want_logits: bool,
    steering: Option<&SteeringConfig>,
) -> Result<Option<Vec<f32>>> {
    let streams = trunk(m, pool, st, token, None, steering)?;
    if !want_logits {
        return Ok(None);
    }
    let mut h = vec![0f32; m.config().n_embd];
    hc_read(
        &mut h,
        &streams,
        &m.f32s(m.head_read())?,
        &m.f32s(m.output_norm())?,
        m.config().rms_eps,
    );
    let out = m.rows(m.output())?;
    let mut logits = vec![0f32; out.rows];
    pool.matvec(&out, &h, &mut logits);
    Ok(Some(logits))
}

/// Debug hook for parity triage: sum of all stream values after layer `il`,
/// over every token of `tokens` (what `llama-eval-callback` prints for
/// `l_out-<il>` on one batch).
///
/// # Errors
/// As [`step`].
pub fn layer_sums(m: &Model, pool: &Pool, tokens: &[u32]) -> Result<Vec<f64>> {
    let mut st = State::new(m.config());
    let mut sums = vec![0f64; m.config().n_layer];
    for &t in tokens {
        trunk(m, pool, &mut st, t, Some(&mut sums), None)?;
    }
    Ok(sums)
}
