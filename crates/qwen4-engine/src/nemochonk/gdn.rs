// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The `NemoChonk` Householder gated delta net: `build_gdp` in llama.cpp
//! `src/models/nemochonk.cpp`, with the recurrence of the CPU gated delta net
//! kernel (`ggml/src/ggml-cpu/ops.cpp`) and the short convolution of
//! `ggml_compute_forward_ssm_conv_t` (same file).
//!
//! Each token carries one query and `r` (Householder count) key/value/beta
//! triples. `build_gdp` runs them as `r` kernel sub-steps: `g` is padded at
//! the end of the step axis, so the decay `exp(g)` applies on sub-step 0
//! only, and `q` is padded at the front, so only the last sub-step's read is
//! kept.
//!
//! `build_gdp` also clamps `g` to `[ssm.decay_min, 0]` when the header sets
//! a negative `ssm.decay_min` (`Config::decay_min`); [`mix`] does the same.

use super::config::Config;
use super::model::{GdnW, Model};
use super::ops::l2_norm;
use crate::error::Result;
use crate::qwen4::ops::{rms, sigmoid_stable, silu, softplus};
use crate::qwen4::pool::{MatvecJob, Pool};

/// `build_gdn_l2_norm(ctx0, x, 1e-6f)` in `build_gdp`.
const L2_EPS: f32 = 1e-6;

/// Recurrent state of one GDN layer.
///
/// `s` is `[head][j][i]` with `j < dv` and `i < dk`, so
/// `s[h*dv*dk + j*dk + i] = S[i][j]` (ggml's transposed layout, cut to the
/// live columns). The kernel's state is `dk x dk` because `v` is zero-padded
/// from `dv` to `dk`, but the padded columns `j >= dv` start at zero and stay
/// zero (see [`mix`]), so they are not stored.
///
/// `conv` is the last `conv-1` qkv rows, oldest first, laid `[row][ch]`
/// (`conv[row*channels + ch]`) so that shifting the window is one
/// `copy_within` and appending a row is one contiguous copy. ggml's
/// `conv_states` stores the transpose, `[ch][row]`; a snapshot shared with
/// llama.cpp would need it transposed.
#[derive(Debug, Clone, PartialEq)]
pub struct GdnState {
    pub s: Vec<f32>,
    pub conv: Vec<f32>,
}

impl GdnState {
    /// A zero state, as a fresh sequence starts.
    #[must_use]
    pub fn new(cfg: &Config) -> Self {
        Self {
            s: vec![0.0; cfg.gdn_heads * cfg.gdn_dv * cfg.gdn_dk],
            conv: vec![0.0; cfg.gdn_conv.saturating_sub(1) * cfg.gdn_channels()],
        }
    }
}

/// The per-token projections [`mix`] consumes.
#[derive(Debug, Clone, Copy)]
pub struct Proj<'a> {
    /// The conv input row: `wq x ++ wk x ++ wv x` (channels).
    pub qkv: &'a [f32],
    /// `ssm_beta x`, `[step][head]` (h*r), pre-sigmoid.
    pub beta: &'a [f32],
    /// `ssm_alpha x` (h).
    pub alpha: &'a [f32],
    /// `wg x` (h*dv), pre-silu.
    pub gate: &'a [f32],
}

/// The layer's small F32 weights [`mix`] consumes.
#[derive(Debug, Clone, Copy)]
pub struct MixW<'a> {
    /// `ssm_conv1d`, `conv[ch*conv_len + j]`, `j = 0` the oldest row.
    pub conv: &'a [f32],
    /// `ssm_a` (h).
    pub a: &'a [f32],
    /// `ssm_dt.bias` (h).
    pub dt_b: &'a [f32],
    /// `ssm_norm` (h*dv).
    pub norm: &'a [f32],
}

fn dot(lhs: &[f32], rhs: &[f32]) -> f32 {
    lhs.iter().zip(rhs).map(|(l, r)| l * r).sum()
}

/// The math after the projections: conv, the `r` delta-rule sub-steps per
/// head, gate and per-head norm. Returns the pre-`wo` output (h*dv) and
/// advances `st`.
///
/// # Panics
/// If a slice is shorter than `cfg` implies, or `gdn_conv` is zero.
#[must_use]
pub fn mix(cfg: &Config, st: &mut GdnState, proj: &Proj, wts: &MixW) -> Vec<f32> {
    let (heads, dk, dv) = (cfg.gdn_heads, cfg.gdn_dk, cfg.gdn_dv);
    let steps = cfg.householder;
    let taps = cfg.gdn_conv;
    let channels = cfg.gdn_channels();

    // `ggml_ssm_conv` over `concat(conv_state, x)`: channel `ch`'s window is
    // `s[i0 + ch*ncs]`, `i0 = 0` the oldest row, times `c[i0 + ch*nc]`;
    // then silu (`build_gdp`).
    let mut mixed = vec![0f32; channels];
    for (ch, out) in mixed.iter_mut().enumerate() {
        let cw = &wts.conv[ch * taps..(ch + 1) * taps];
        let mut sum = 0f32;
        for (row, &tap) in cw[..taps - 1].iter().enumerate() {
            sum += st.conv[row * channels + ch] * tap;
        }
        sum += proj.qkv[ch] * cw[taps - 1];
        *out = silu(sum);
    }
    // The conv state keeps the last `taps - 1` raw rows.
    if taps > 1 {
        st.conv.copy_within(channels.., 0);
        let last = (taps - 2) * channels;
        st.conv[last..last + channels].copy_from_slice(&proj.qkv[..channels]);
    }

    // The `part` views of `build_gdp`: q at 0 laid `[head][dk]`, k at `h*dk`
    // laid `[step][head][dk]`, v at `h*dk*(1+r)` laid `[step][head][dv]`.
    let k_off = heads * dk;
    let v_off = heads * dk * (1 + steps);
    for qk in mixed[..k_off + steps * heads * dk].chunks_exact_mut(dk) {
        l2_norm(qk, L2_EPS);
    }

    // `1/sqrt(S_v)` of the kernel, with `S_v` the padded value width (dk).
    let scale = 1.0 / f32::from(u16::try_from(dk).expect("dk fits u16")).sqrt();
    let mut out = vec![0f32; heads * dv];
    for head in 0..heads {
        let state = &mut st.s[head * dv * dk..(head + 1) * dv * dk];
        // Sub-step 0 alone decays: `g` is padded with zeros at the end.
        let mut g = softplus(proj.alpha[head] + wts.dt_b[head]) * wts.a[head];
        if cfg.decay_min < 0.0 {
            g = g.clamp(cfg.decay_min, 0.0);
        }
        let decay = g.exp();
        for cell in state.iter_mut() {
            *cell *= decay;
        }
        for step in 0..steps {
            let sh = step * heads + head;
            let beta = sigmoid_stable(proj.beta[sh]);
            let key = &mixed[k_off + sh * dk..][..dk];
            let val = &mixed[v_off + sh * dv..][..dv];
            // v is zero-padded from dv to dk: columns `j >= dv` of S start
            // at zero and keep `delta_j = (0 - 0) * beta = 0`, so they stay
            // zero; `GdnState` does not store them and skipping them is exact.
            for (col, &vj) in val.iter().enumerate() {
                let row = &mut state[col * dk..(col + 1) * dk];
                let delta = (vj - dot(row, key)) * beta;
                for (cell, &ki) in row.iter_mut().zip(key) {
                    *cell += ki * delta;
                }
            }
        }
        // The read on the last sub-step (`q` padded at the front), lanes
        // `< dv` (the output view of `build_gdp`).
        let query = &mixed[head * dk..(head + 1) * dk];
        for (col, lane) in out[head * dv..(head + 1) * dv].iter_mut().enumerate() {
            *lane = scale * dot(&state[col * dk..(col + 1) * dk], query);
        }
    }

    // `out * silu(wg x)`, then `ggml_rms_norm` per head over dv, then
    // `* ssm_norm`.
    for (lane, &gate) in out.iter_mut().zip(proj.gate) {
        *lane *= silu(gate);
    }
    let mut normed = vec![0f32; heads * dv];
    for head in 0..heads {
        let span = head * dv..(head + 1) * dv;
        rms(
            &mut normed[span.clone()],
            &out[span.clone()],
            Some(&wts.norm[span]),
            cfg.rms_eps,
        );
    }
    normed
}

/// One token through one GDN layer: `x` is the attn read (`n_embd`), writes
/// `out` (`n_embd`).
///
/// # Errors
/// If a weight cannot be read. Every weight, `wo` included, is fetched before
/// [`mix`] advances `st`, so on an error the state is untouched.
///
/// # Panics
/// If `out` is shorter than `wo`'s rows.
pub fn step(
    model: &Model,
    pool: &Pool,
    layer: &GdnW,
    st: &mut GdnState,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let cfg = model.config();
    let (heads, dk, dv) = (cfg.gdn_heads, cfg.gdn_dk, cfg.gdn_dv);
    let steps = cfg.householder;
    let mut qkv = vec![0f32; cfg.gdn_channels()];
    let mut beta = vec![0f32; heads * steps];
    let mut alpha = vec![0f32; heads];
    let mut gate = vec![0f32; heads * dv];
    {
        let (query, rest) = qkv.split_at_mut(heads * dk);
        let (key, val) = rest.split_at_mut(steps * heads * dk);
        let mut jobs = [
            MatvecJob {
                w: model.rows(&layer.wq)?,
                x,
                out: query,
            },
            MatvecJob {
                w: model.rows(&layer.wk)?,
                x,
                out: key,
            },
            MatvecJob {
                w: model.rows(&layer.wv)?,
                x,
                out: val,
            },
            MatvecJob {
                w: model.rows(&layer.beta)?,
                x,
                out: &mut beta,
            },
            MatvecJob {
                w: model.rows(&layer.alpha)?,
                x,
                out: &mut alpha,
            },
            MatvecJob {
                w: model.rows(&layer.wg)?,
                x,
                out: &mut gate,
            },
        ];
        pool.matvecs(&mut jobs);
    }
    let conv = model.f32s(&layer.conv)?;
    let a = model.f32s(&layer.a)?;
    let dt_b = model.f32s(&layer.dt_b)?;
    let norm = model.f32s(&layer.norm)?;
    let wo = model.rows(&layer.wo)?;
    let mixed = mix(
        cfg,
        st,
        &Proj {
            qkv: &qkv,
            beta: &beta,
            alpha: &alpha,
            gate: &gate,
        },
        &MixW {
            conv: &conv,
            a: &a,
            dt_b: &dt_b,
            norm: &norm,
        },
    );
    pool.matvec(&wo, &mixed, out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::config::{Ffn, Mixer};

    fn toy(heads: usize, dk: usize, dv: usize, steps: usize) -> Config {
        Config {
            n_embd: 8,
            n_layer: 1,
            n_vocab: 4,
            n_ctx: 64,
            n_head: 1,
            head_dim: 4,
            n_stream: 1,
            rms_eps: 1e-5,
            ln_eps: 1e-5,
            idx_heads: 1,
            idx_dim: 4,
            idx_top_k: 4,
            gdn_heads: heads,
            gdn_dk: dk,
            gdn_dv: dv,
            gdn_conv: 4,
            householder: steps,
            n_expert: 1,
            n_expert_used: 1,
            expert_scale: 1.0,
            latent: 4,
            relu_clamp: 16.0,
            decay_min: 0.0,
            mixers: vec![Mixer::Gdn],
            ffns: vec![Ffn::None],
        }
    }

    fn flt(n: usize) -> f32 {
        f32::from(u16::try_from(n).expect("small"))
    }

    // Independent scalar helpers, written out rather than shared with `mix`.
    fn sig(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }
    fn swish(x: f32) -> f32 {
        x * sig(x)
    }
    fn unit(x: &[f32]) -> Vec<f32> {
        let n = (x.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
        x.iter().map(|v| v / n).collect()
    }
    fn soft(x: f32) -> f32 {
        (1.0 + x.exp()).ln()
    }
    fn inner(lhs: &[f32], rhs: &[f32]) -> f32 {
        lhs.iter().zip(rhs).map(|(l, r)| l * r).sum()
    }
    /// Gate with silu, rms over the head, times norm.
    fn finish(lanes: &[f32], gate: &[f32], norm: &[f32], eps: f32) -> Vec<f32> {
        let gated: Vec<f32> = lanes.iter().zip(gate).map(|(l, g)| l * swish(*g)).collect();
        let ms = gated.iter().map(|v| v * v).sum::<f32>() / flt(gated.len());
        let inv = 1.0 / (ms + eps).sqrt();
        gated.iter().zip(norm).map(|(v, n)| v * inv * n).collect()
    }

    /// Conv weights that pass only tap `tap` (3 = the newest row).
    fn one_tap(channels: usize, tap: usize) -> Vec<f32> {
        let mut conv = vec![0f32; channels * 4];
        for ch in 0..channels {
            conv[ch * 4 + tap] = 1.0;
        }
        conv
    }

    fn vals(n: usize, seed: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((flt(i) + 1.0) * seed).sin() * 0.9)
            .collect()
    }

    fn close(got: &[f32], want: &[f32], tol: f32) {
        assert_eq!(got.len(), want.len());
        for (i, (x, y)) in got.iter().zip(want).enumerate() {
            assert!((x - y).abs() <= tol, "[{i}] {x} vs {y}");
        }
    }

    /// `S = beta k ⊗ v` read by `q`: `o_j = beta (k.q) v_j / sqrt(dk)`.
    fn rank_one_read(query: &[f32], key: &[f32], val: &[f32], beta: f32) -> Vec<f32> {
        let kq = inner(key, query);
        let root = flt(key.len()).sqrt();
        val.iter().map(|vj| beta * kq * vj / root).collect()
    }

    #[test]
    fn state_stores_only_the_live_value_columns() {
        let cfg = toy(2, 4, 3, 3);
        let st = GdnState::new(&cfg);
        assert_eq!(st.s.len(), 2 * 3 * 4);
        assert_eq!(st.conv.len(), 3 * cfg.gdn_channels());
    }

    #[test]
    fn one_update_from_zero_is_the_closed_form() {
        let cfg = toy(1, 4, 4, 1);
        let qkv = vals(cfg.gdn_channels(), 0.7);
        let (beta_raw, alpha, gate) = ([0.3f32], [0.2f32], vals(4, 1.3));
        let (decay_a, dt_b, norm) = ([-0.5f32], [0.1f32], vals(4, 2.1));
        let conv = one_tap(cfg.gdn_channels(), 3);
        let mut st = GdnState::new(&cfg);
        let got = mix(
            &cfg,
            &mut st,
            &Proj {
                qkv: &qkv,
                beta: &beta_raw,
                alpha: &alpha,
                gate: &gate,
            },
            &MixW {
                conv: &conv,
                a: &decay_a,
                dt_b: &dt_b,
                norm: &norm,
            },
        );

        let act: Vec<f32> = qkv.iter().map(|&v| swish(v)).collect();
        let (query, key, val) = (unit(&act[0..4]), unit(&act[4..8]), &act[8..12]);
        let beta = sig(0.3);
        let lanes = rank_one_read(&query, &key, val, beta);
        close(&got, &finish(&lanes, &gate, &norm, cfg.rms_eps), 1e-5);
        for (col, vj) in val.iter().enumerate() {
            for (row, ki) in key.iter().enumerate() {
                assert!((st.s[col * 4 + row] - beta * ki * vj).abs() < 1e-6);
            }
        }
        assert_eq!(&st.conv[2 * 12..], &qkv[..]);
    }

    #[test]
    fn extra_updates_with_zero_beta_are_no_ops() {
        // Two heads, v padded from 2 to 4, r = 3 with beta ~0 on steps 1, 2.
        let (heads, dk, dv) = (2usize, 4usize, 2usize);
        let cfg = toy(heads, dk, dv, 3);
        let channels = cfg.gdn_channels();
        assert_eq!(channels, heads * (dk + 3 * (dk + dv)));
        let qkv = vals(channels, 0.37);
        let beta_raw = [0.4f32, -0.6, -200.0, -200.0, -200.0, -200.0];
        let alpha = [0.2f32, -0.1];
        let gate = vals(heads * dv, 1.1);
        let (decay_a, dt_b) = ([-0.5f32, -1.0], [0.1f32, 0.3]);
        let norm = vals(heads * dv, 2.3);
        let conv = one_tap(channels, 3);
        let mut st = GdnState::new(&cfg);
        let got = mix(
            &cfg,
            &mut st,
            &Proj {
                qkv: &qkv,
                beta: &beta_raw,
                alpha: &alpha,
                gate: &gate,
            },
            &MixW {
                conv: &conv,
                a: &decay_a,
                dt_b: &dt_b,
                norm: &norm,
            },
        );

        let act: Vec<f32> = qkv.iter().map(|&v| swish(v)).collect();
        let mut want = Vec::new();
        for head in 0..heads {
            let query = unit(&act[head * dk..(head + 1) * dk]);
            // step 0 of head `head`
            let key = unit(&act[heads * dk + head * dk..][..dk]);
            let val = &act[heads * dk * 4 + head * dv..][..dv];
            let lanes = rank_one_read(&query, &key, val, sig(beta_raw[head]));
            let span = head * dv..(head + 1) * dv;
            want.extend(finish(
                &lanes,
                &gate[span.clone()],
                &norm[span],
                cfg.rms_eps,
            ));
        }
        close(&got, &want, 1e-5);
    }

    #[test]
    fn decay_applies_once_per_token() {
        let cfg = toy(1, 4, 4, 3);
        let channels = cfg.gdn_channels();
        let qkv = vals(channels, 0.53);
        let beta_raw = [0.5f32, -200.0, -200.0];
        let (alpha, dt_b, decay_a) = ([4.0f32], [1.0f32], [-1.0f32]);
        let (gate, norm) = (vals(4, 0.9), vals(4, 1.7));
        let conv = one_tap(channels, 3);
        let mut st = GdnState::new(&cfg);
        st.s = vals(16, 0.31);
        let s0 = st.s.clone();
        let _ = mix(
            &cfg,
            &mut st,
            &Proj {
                qkv: &qkv,
                beta: &beta_raw,
                alpha: &alpha,
                gate: &gate,
            },
            &MixW {
                conv: &conv,
                a: &decay_a,
                dt_b: &dt_b,
                norm: &norm,
            },
        );

        let act: Vec<f32> = qkv.iter().map(|&v| swish(v)).collect();
        let (key, val) = (unit(&act[4..8]), &act[16..20]);
        let decay = (-soft(5.0)).exp();
        let beta = sig(0.5);
        // st.s[col*4 + row] = S[row][col]
        let mut want = vec![0f32; 16];
        for (col, vj) in val.iter().enumerate() {
            let decayed: Vec<f32> = s0[col * 4..(col + 1) * 4]
                .iter()
                .map(|x| decay * x)
                .collect();
            let delta = (vj - inner(&decayed, &key)) * beta;
            for (row, cell) in want[col * 4..(col + 1) * 4].iter_mut().enumerate() {
                *cell = decayed[row] + key[row] * delta;
            }
        }
        close(&st.s, &want, 1e-6);
    }

    #[test]
    fn decay_min_clamps_a_strongly_negative_log_decay() {
        // g = softplus(5 + 1) * -3 ~ -18.0, clamped to -0.5, so decay = e^-0.5.
        let mut cfg = toy(1, 4, 4, 3);
        cfg.decay_min = -0.5;
        let channels = cfg.gdn_channels();
        let qkv = vals(channels, 0.53);
        let beta_raw = [-200.0f32; 3];
        let (alpha, dt_b, decay_a) = ([5.0f32], [1.0f32], [-3.0f32]);
        let (gate, norm) = (vals(4, 0.9), vals(4, 1.7));
        let conv = one_tap(channels, 3);
        let mut st = GdnState::new(&cfg);
        st.s = vals(16, 0.31);
        let s0 = st.s.clone();
        let _ = mix(
            &cfg,
            &mut st,
            &Proj {
                qkv: &qkv,
                beta: &beta_raw,
                alpha: &alpha,
                gate: &gate,
            },
            &MixW {
                conv: &conv,
                a: &decay_a,
                dt_b: &dt_b,
                norm: &norm,
            },
        );
        // beta ~ 0 leaves S = decay * S0; decay = e^-0.5 = 0.60653066.
        let want: Vec<f32> = s0.iter().map(|x| 0.606_530_66 * x).collect();
        close(&st.s, &want, 1e-6);
    }

    #[test]
    fn three_updates_match_a_direct_reference() {
        // Every sub-step live: a plain-matrix reference with S[i][j].
        let (heads, dk, dv, steps) = (2usize, 4usize, 3usize, 3usize);
        let cfg = toy(heads, dk, dv, steps);
        let channels = cfg.gdn_channels();
        let qkv = vals(channels, 0.29);
        let beta_raw = vals(heads * steps, 0.77);
        let alpha = [0.3f32, -0.4];
        let gate = vals(heads * dv, 1.9);
        let (decay_a, dt_b) = ([-0.7f32, -0.2], [0.05f32, 0.2]);
        let norm = vals(heads * dv, 0.6);
        let conv = one_tap(channels, 3);
        let mut st = GdnState::new(&cfg);
        assert_eq!(st.s.len(), heads * dv * dk);
        st.s = vals(heads * dv * dk, 0.11);
        let s0 = st.s.clone();
        let got = mix(
            &cfg,
            &mut st,
            &Proj {
                qkv: &qkv,
                beta: &beta_raw,
                alpha: &alpha,
                gate: &gate,
            },
            &MixW {
                conv: &conv,
                a: &decay_a,
                dt_b: &dt_b,
                norm: &norm,
            },
        );

        let act: Vec<f32> = qkv.iter().map(|&v| swish(v)).collect();
        let mut want = Vec::new();
        for head in 0..heads {
            // mat[row][col] = S[row][col]; the padded columns `col >= dv`
            // are zero, as in the kernel's dk x dk state.
            let mut mat = [[0f32; 4]; 4];
            for (row, cells) in mat.iter_mut().enumerate() {
                for (col, cell) in cells.iter_mut().enumerate().take(dv) {
                    *cell = s0[head * dv * dk + col * dk + row];
                }
            }
            let decay = (soft(alpha[head] + dt_b[head]) * decay_a[head]).exp();
            mat.iter_mut().flatten().for_each(|x| *x *= decay);
            for step in 0..steps {
                let sh = step * heads + head;
                let key = unit(&act[heads * dk + sh * dk..][..dk]);
                let mut val = act[heads * dk * (1 + steps) + sh * dv..][..dv].to_vec();
                val.resize(dk, 0.0);
                let beta = sig(beta_raw[sh]);
                let delta: Vec<f32> = (0..dk)
                    .map(|col| {
                        let sk: f32 = mat.iter().zip(&key).map(|(r, k)| r[col] * k).sum();
                        (val[col] - sk) * beta
                    })
                    .collect();
                for (cells, ki) in mat.iter_mut().zip(&key) {
                    for (cell, dj) in cells.iter_mut().zip(&delta) {
                        *cell += ki * dj;
                    }
                }
            }
            let query = unit(&act[head * dk..(head + 1) * dk]);
            let lanes: Vec<f32> = (0..dv)
                .map(|col| mat.iter().zip(&query).map(|(r, q)| r[col] * q).sum::<f32>() / 2.0)
                .collect();
            let span = head * dv..(head + 1) * dv;
            want.extend(finish(
                &lanes,
                &gate[span.clone()],
                &norm[span],
                cfg.rms_eps,
            ));
            for (row, cells) in mat.iter().enumerate() {
                for (col, cell) in cells.iter().enumerate() {
                    if col < dv {
                        let got_cell = st.s[head * dv * dk + col * dk + row];
                        assert!((got_cell - cell).abs() < 1e-5, "S[{head}][{row}][{col}]");
                    } else {
                        // The padded columns the state does not store stay zero.
                        assert!(
                            cell.abs() < 1e-12,
                            "padded S[{head}][{row}][{col}] = {cell}"
                        );
                    }
                }
            }
        }
        close(&got, &want, 1e-5);
    }

    #[test]
    fn conv_window_is_oldest_first() {
        // Weights select only the oldest row of the window.
        let cfg = toy(1, 4, 4, 1);
        let channels = cfg.gdn_channels();
        let conv = one_tap(channels, 0);
        let (gate, norm) = (vec![1f32; 4], vec![1f32; 4]);
        let run = |st: &mut GdnState, row: &[f32], beta: f32| {
            let _ = mix(
                &cfg,
                st,
                &Proj {
                    qkv: row,
                    beta: &[beta],
                    alpha: &[0.0],
                    gate: &gate,
                },
                &MixW {
                    conv: &conv,
                    a: &[0.0],
                    dt_b: &[0.0],
                    norm: &norm,
                },
            );
        };
        let mut st = GdnState::new(&cfg);
        let rows: Vec<Vec<f32>> = [0.4f32, 1.4, 2.4, 3.4]
            .iter()
            .map(|&seed| vals(channels, seed))
            .collect();
        for row in &rows {
            run(&mut st, row, -200.0);
        }
        assert_eq!(st.conv, [&rows[1][..], &rows[2][..], &rows[3][..]].concat());
        // A fifth token reads token 2's row (the oldest in its window).
        st.s.fill(0.0);
        run(&mut st, &vals(channels, 9.1), 0.0);
        let act: Vec<f32> = rows[1].iter().map(|&v| swish(v)).collect();
        let (key, val) = (unit(&act[4..8]), &act[8..12]);
        for (col, vj) in val.iter().enumerate() {
            for (row, ki) in key.iter().enumerate() {
                assert!((st.s[col * 4 + row] - 0.5 * ki * vj).abs() < 1e-6);
            }
        }
        // The first token saw only zeros before it: the state stays zero.
        let mut fresh = GdnState::new(&cfg);
        run(&mut fresh, &rows[0], 5.0);
        assert!(fresh.s.iter().all(|&x| x == 0.0));
    }
}
