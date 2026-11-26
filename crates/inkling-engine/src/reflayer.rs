//! One layer of Inkling in scalar f32, for any cache slot: sliding-window or
//! full attention, with or without cross-pass messages, continuing a slot's
//! KV and conv state from position `pos0`. The math is llama.cpp's
//! `inkling2.cpp::build_layer`; see the plan's Facts. Slow and obvious on
//! purpose: it is what every Metal path is checked against.

use std::iter::once;

use crate::config::InklingConfig;
use crate::layout::{Ctrl, LayerTensor, LoopPart, loop_ctrl_name, name};
use crate::quant::GGML_Q8_0;
use crate::reflayer0::{ClipCounts, Emulate, WeightSource, dot, flat, matvec, mix, rows_of};
use crate::refops::{
    DynTaps, clip, control_input, control_mix, conv_cont, q8_0_roundtrip, rel_index_at, rms_norm,
    round_f16, route, sigmoid, situ, softmax_with_sink, tau,
};
use crate::slots::Step;
use crate::state::SlotState;
use crate::{Result, err};

/// `[token][width]`.
pub type Rows = Vec<Vec<f32>>;

/// The weights, the config and the llama.cpp roundings to emulate.
#[derive(Clone, Copy)]
pub struct Ctx<'a> {
    pub cfg: &'a InklingConfig,
    pub src: &'a dyn WeightSource,
    pub emu: Emulate,
}

impl std::fmt::Debug for Ctx<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ctx")
            .field("cfg", &self.cfg)
            .field("emu", &self.emu)
            .finish_non_exhaustive()
    }
}

/// A layer's intermediate values, flattened in the order of the matching
/// llama.cpp tensor (`[token][...]`; `kq_b` `[head][token][kv]` over every
/// key `0 .. pos0 + tokens`), for tests and oracle diagnosis.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LayerTrace {
    pub qcur: Vec<f32>,
    pub kcur: Vec<f32>,
    pub vcur: Vec<f32>,
    pub rcur: Vec<f32>,
    pub clipped: ClipCounts,
    pub kq_b: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub ffn_inp: Vec<f32>,
    pub ffn_out: Vec<f32>,
    pub l_out: Vec<f32>,
}

impl Ctx<'_> {
    fn t(&self, phys: usize, t: LayerTensor) -> String {
        name(self.cfg.layout, phys, t)
    }

    fn q8(&self, wname: &str) -> bool {
        self.emu.q8_activations && self.src.ggml_type(wname) == Some(GGML_Q8_0)
    }

    fn exact_named(&self, n: &str, len: usize) -> Result<Vec<f32>> {
        let v = self.src.f32s(n)?;
        if v.len() == len {
            Ok(v)
        } else {
            Err(err(format!("{n} holds {} values, want {len}", v.len())))
        }
    }

    fn exact(&self, phys: usize, t: LayerTensor, len: usize) -> Result<Vec<f32>> {
        self.exact_named(&self.t(phys, t), len)
    }

    /// A `[in, out]` weight stored as `out` rows of `in` values.
    fn matrix(&self, wname: &str, out: usize, cols: usize) -> Result<Vec<f32>> {
        let m = self.src.rows(wname, 0..out)?;
        if m.len() == out * cols {
            Ok(m)
        } else {
            Err(err(format!(
                "{wname} holds {} values, want {out} x {cols}",
                m.len()
            )))
        }
    }

    /// `y = W x` for every row of `xs`.
    fn project(&self, wname: &str, out: usize, xs: &Rows) -> Result<Rows> {
        let cols = xs.first().map_or(0, Vec::len);
        let m = self.matrix(wname, out, cols)?;
        let q8 = self.q8(wname);
        Ok(xs
            .iter()
            .map(|x| {
                if q8 {
                    let mut xq = x.clone();
                    q8_0_roundtrip(&mut xq);
                    matvec(&m, out, cols, &xq)
                } else {
                    matvec(&m, out, cols, x)
                }
            })
            .collect())
    }
}

/// `control(cur, msg)` of controller `ctrl` in core layer `phys`, per token.
///
/// # Errors
/// A missing control tensor or one of the wrong size, or rows of different
/// counts.
pub fn control(cx: &Ctx<'_>, phys: usize, ctrl: Ctrl, cur: &Rows, msg: &Rows) -> Result<Rows> {
    let c = cx.cfg;
    let (hid, rank) = (c.hidden, c.gate_rank);
    if cur.len() != msg.len() {
        return Err(err(format!(
            "control over {} rows with {} messages",
            cur.len(),
            msg.len()
        )));
    }
    let part = |p| loop_ctrl_name(c.layout, phys, ctrl, p);
    let down = cx.matrix(&part(LoopPart::Down), rank, 2 * hid)?;
    let gain = cx.matrix(&part(LoopPart::Gain), hid, rank)?;
    let forget = cx.matrix(&part(LoopPart::Forget), hid, rank)?;
    cur.iter()
        .zip(msg)
        .map(|(x, m)| {
            if x.len() != hid || m.len() != hid {
                return Err(err(format!("control wants rows of {hid}")));
            }
            let g = matvec(&down, rank, 2 * hid, &control_input(x, m));
            let gp = matvec(&gain, hid, rank, &g);
            let fp = matvec(&forget, hid, rank, &g);
            Ok(control_mix(x, m, &gp, &fp))
        })
        .collect()
}

/// `mix(blocks ∪ {cur}, query)` per token.
fn mix_rows(blocks: &[Rows], cur: &Rows, query: &[f32]) -> Rows {
    (0..cur.len())
        .map(|t| {
            let states: Vec<&[f32]> = blocks
                .iter()
                .map(|b| b[t].as_slice())
                .chain(once(cur[t].as_slice()))
                .collect();
            mix(&states, query)
        })
        .collect()
}

fn norm_rows(xs: &mut Rows, w: &[f32], eps: f32) {
    for x in xs {
        rms_norm(x, Some(w), eps);
    }
}

/// Runs the layer of `step` over `cur` (tokens at positions `pos0 ..`),
/// appending K and V to `st` and advancing its conv history; pushes onto
/// `blocks` when `step.ip` starts a residual block. Returns `l_out`.
///
/// # Errors
/// No tokens, rows of the wrong width, a state that does not hold `pos0`
/// positions, a layer outside the config, a block or message bank of another
/// token count, a missing tensor, or a tensor of the wrong size.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "one function per llama.cpp build_layer, in its order, so the two can be read side by side"
)]
#[expect(clippy::cast_precision_loss, reason = "head_dim is 128")]
pub fn layer(
    cx: &Ctx<'_>,
    step: Step,
    cur: &Rows,
    blocks: &mut Vec<Rows>,
    messages: Option<&[Rows; 4]>,
    st: &mut SlotState,
    pos0: usize,
    trace: Option<&mut LayerTrace>,
) -> Result<Rows> {
    use LayerTensor as T;
    let c = cx.cfg;
    let phys = step.phys;
    let swa = *c.swa.get(phys).ok_or_else(|| {
        err(format!(
            "layer {phys} is outside the {} layers",
            c.swa.len()
        ))
    })?;
    let t_n = cur.len();
    if t_n == 0 {
        return Err(err("a layer needs at least one token"));
    }
    let (hid, heads, kvh, hd, n_rel, n_conv) = (
        c.hidden,
        c.heads,
        c.kv_heads,
        c.head_dim,
        c.n_relative,
        c.conv_len,
    );
    if [hid, heads, hd, n_rel, n_conv].contains(&0) || kvh == 0 || !heads.is_multiple_of(kvh) {
        return Err(err(
            "hidden, heads, head_dim, n_relative and conv_len must be non-zero, and heads must group over kv heads",
        ));
    }
    if cur.iter().any(|r| r.len() != hid)
        || blocks.iter().any(|b| b.len() != t_n)
        || messages.is_some_and(|m| m.iter().any(|r| r.len() != t_n))
    {
        return Err(err(format!(
            "layer {phys} wants {t_n} rows of {hid} in cur, every block and every message"
        )));
    }
    let (q_w, kv_w) = (heads * hd, kvh * hd);
    if st.k.len() != pos0 * kv_w || st.v.len() != pos0 * kv_w {
        return Err(err(format!(
            "slot {} holds {} positions, the layer runs from position {pos0}",
            step.slot,
            st.k.len() / kv_w.max(1)
        )));
    }
    let extent = if swa {
        c.sliding_window
    } else {
        c.relative_extent
    };
    if extent == 0 {
        return Err(err("the relative extent or sliding window is empty"));
    }
    let wn = |t| cx.t(phys, t);

    // attention inputs: mix (all but layer 0), messages, input norms
    let mut inputs: [Rows; 3] = [cur.clone(), cur.clone(), cur.clone()];
    if phys > 0 {
        let nq = if swa { 1 } else { 3 };
        let qs = cx.exact(phys, T::AttnResQuery, hid * nq)?;
        for (j, input) in inputs.iter_mut().enumerate() {
            let q = if swa { 0 } else { j };
            *input = mix_rows(blocks, cur, &qs[q * hid..(q + 1) * hid]);
        }
    }
    if let Some(m) = messages {
        for (j, ctrl) in [Ctrl::Q, Ctrl::K, Ctrl::V].into_iter().enumerate() {
            inputs[j] = control(cx, phys, ctrl, &inputs[j], &m[ctrl.index()])?;
        }
    }
    if swa {
        let w = cx.exact(phys, T::AttnNorm, hid)?;
        if messages.is_some() {
            for input in &mut inputs {
                norm_rows(input, &w, c.rms_eps);
            }
        } else {
            let [q_in, k_in, v_in] = &mut inputs;
            norm_rows(q_in, &w, c.rms_eps);
            k_in.clone_from(q_in);
            v_in.clone_from(q_in);
        }
    } else {
        for (input, t) in inputs
            .iter_mut()
            .zip([T::AttnQInpNorm, T::AttnKInpNorm, T::AttnVInpNorm])
        {
            let w = cx.exact(phys, t, hid)?;
            norm_rows(input, &w, c.rms_eps);
        }
    }

    // projections, convs (with history; dynamic taps on full attention)
    let mut qcur = flat(cx.project(&wn(T::AttnQ), q_w, &inputs[0])?);
    let k_raw = flat(cx.project(&wn(T::AttnK), kv_w, &inputs[1])?);
    let v_raw = flat(cx.project(&wn(T::AttnV), kv_w, &inputs[2])?);
    let mut rcur = flat(cx.project(&wn(T::AttnRel), n_rel * heads, &inputs[0])?);
    let (kd, vd) = if swa {
        (None, None)
    } else {
        (
            Some(flat(cx.project(
                &wn(T::AttnKConvProj),
                n_conv * kvh,
                &inputs[1],
            )?)),
            Some(flat(cx.project(
                &wn(T::AttnVConvProj),
                n_conv * kvh,
                &inputs[2],
            )?)),
        )
    };
    let k_taps = cx.exact(phys, T::AttnKConv, kv_w * n_conv)?;
    let v_taps = cx.exact(phys, T::AttnVConv, kv_w * n_conv)?;
    // disjoint field borrows: the four histories here, `st.k`/`st.v` below
    let [h_k, h_v, h_post, h_ffn] = &mut st.conv.hist;
    let mut kcur = conv_cont(
        &k_raw,
        kv_w,
        &k_taps,
        n_conv,
        kd.as_deref().map(|taps| DynTaps { taps, heads: kvh }),
        h_k,
    )?;
    let mut vcur = conv_cont(
        &v_raw,
        kv_w,
        &v_taps,
        n_conv,
        vd.as_deref().map(|taps| DynTaps { taps, heads: kvh }),
        h_v,
    )?;

    // clips, the V norm, tau on full attention
    let q_clip = cx.exact(phys, T::AttnQClip, q_w)?;
    let rel_clip = cx.exact(phys, T::AttnRelClip, n_rel * heads)?;
    let mut clipped = ClipCounts::default();
    for (i, row) in qcur.chunks_mut(hd).enumerate() {
        let h = i % heads;
        if clip(row, Some(&q_clip[h * hd..(h + 1) * hd]), c.qk_clip) < 1.0 {
            clipped.q += 1;
        }
        if !swa {
            let f = tau(pos0 + i / heads, c.log_scale_floor, c.log_scale_alpha);
            for v in row.iter_mut() {
                *v *= f;
            }
        }
    }
    for row in kcur.chunks_mut(hd) {
        if clip(row, None, c.qk_clip) < 1.0 {
            clipped.k += 1;
        }
    }
    for row in vcur.chunks_mut(hd) {
        rms_norm(row, None, c.rms_eps);
    }
    for (i, row) in rcur.chunks_mut(n_rel).enumerate() {
        let h = i % heads;
        if clip(
            row,
            Some(&rel_clip[h * n_rel..(h + 1) * n_rel]),
            c.relative_clip,
        ) < 1.0
        {
            clipped.rel += 1;
        }
        if !swa {
            let f = tau(pos0 + i / heads, c.log_scale_floor, c.log_scale_alpha);
            for v in row.iter_mut() {
                *v *= f;
            }
        }
    }
    st.k.extend_from_slice(&kcur);
    st.v.extend_from_slice(&vcur);

    // the bias: relative table by distance (pad row past the extent) minus the sink
    let sinks = flat(cx.project(&wn(T::AttnSinkProj), heads, &inputs[0])?);
    let table = cx.exact(phys, T::AttnRelBias, n_rel * extent)?;
    let kv_n = pos0 + t_n;
    let idx = rel_index_at(pos0, t_n, kv_n, extent);
    let mut kq_b = vec![0.0f32; heads * t_n * kv_n];
    for t in 0..t_n {
        for h in 0..heads {
            let rr = &rcur[(t * heads + h) * n_rel..(t * heads + h + 1) * n_rel];
            let sink = sinks[t * heads + h];
            for kv in 0..kv_n {
                let row = idx[t * kv_n + kv] as usize;
                let bias = if row < extent {
                    dot(&table[row * n_rel..(row + 1) * n_rel], rr)
                } else {
                    0.0
                };
                kq_b[(h * t_n + t) * kv_n + kv] = bias - sink;
            }
        }
    }

    // attention: causal, windowed on SWA layers, zero-logit sink
    let f16 = |v: &[f32]| -> Vec<f32> {
        if cx.emu.f16_attention {
            v.iter().map(|x| round_f16(*x)).collect()
        } else {
            v.to_vec()
        }
    };
    let (kk, vv, bb) = (f16(&st.k), f16(&st.v), f16(&kq_b));
    let group = heads / kvh;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut attn = vec![0.0f32; t_n * q_w];
    for t in 0..t_n {
        let p = pos0 + t;
        let lo = if swa {
            p.saturating_sub(c.sliding_window - 1)
        } else {
            0
        };
        for h in 0..heads {
            let kh = h / group;
            let qv = &qcur[(t * heads + h) * hd..(t * heads + h + 1) * hd];
            let mut scores: Vec<f32> = (lo..=p)
                .map(|kv| {
                    let k = &kk[(kv * kvh + kh) * hd..(kv * kvh + kh + 1) * hd];
                    dot(qv, k) * scale + bb[(h * t_n + t) * kv_n + kv]
                })
                .collect();
            softmax_with_sink(&mut scores);
            let out = &mut attn[(t * heads + h) * hd..(t * heads + h + 1) * hd];
            for (pr, kv) in scores.iter().zip(lo..=p) {
                let v = &vv[(kv * kvh + kh) * hd..(kv * kvh + kh + 1) * hd];
                for (o, x) in out.iter_mut().zip(v) {
                    *o += pr * x;
                }
            }
        }
    }

    // gate, output projection, post conv
    let gate = flat(cx.project(&wn(T::AttnGate), q_w, &inputs[0])?);
    for (o, g) in attn.iter_mut().zip(&gate) {
        *o *= sigmoid(*g);
    }
    let proj = flat(cx.project(&wn(T::AttnOutput), hid, &rows_of(&attn, q_w))?);
    let post_taps = cx.exact(phys, T::AttnPostConv, hid * n_conv)?;
    let attn_out = conv_cont(&proj, hid, &post_taps, n_conv, None, h_post)?;

    // residual blocks: the first layer of a block starts a new stream
    let ffn_inp: Rows = if step.ip.is_multiple_of(c.attn_res_block) {
        blocks.push(cur.clone());
        rows_of(&attn_out, hid)
    } else {
        cur.iter()
            .zip(attn_out.chunks(hid))
            .map(|(a, b)| a.iter().zip(b).map(|(x, y)| x + y).collect())
            .collect()
    };

    // FFN input: mix, messages, norm
    let res_q = cx.exact(phys, T::FfnResQuery, hid)?;
    let ffn_norm = cx.exact(phys, T::FfnNorm, hid)?;
    let mut hs = mix_rows(blocks, &ffn_inp, &res_q);
    if let Some(m) = messages {
        hs = control(cx, phys, Ctrl::Ffn, &hs, &m[Ctrl::Ffn.index()])?;
    }
    norm_rows(&mut hs, &ffn_norm, c.rms_eps);

    // router (exp_probs_b optional, as in Spec A) and experts grouped by expert
    let router = cx.project(&wn(T::FfnGateInp), c.experts, &hs)?;
    let bias_name = wn(T::ExpProbsBias);
    let bias = if cx.src.has(&bias_name) {
        cx.exact_named(&bias_name, c.experts)?
    } else {
        Vec::new()
    };
    let picks: Vec<Vec<(usize, f32)>> = router
        .iter()
        .map(|l| route(l, &bias, c.experts_used, c.weights_scale))
        .collect();
    let gu_name = wn(T::FfnGateUpExps);
    let down_name = wn(T::FfnDownExps);
    let (q8_gu, q8_down) = (cx.q8(&gu_name), cx.q8(&down_name));
    let gu_prefix = gu_name.trim_end_matches(".weight");
    let down_prefix = down_name.trim_end_matches(".weight");
    let ff = c.expert_ffn;
    let mut moe = vec![0.0f32; t_n * hid];
    for e in 0..c.experts {
        let users: Vec<(usize, f32)> = picks
            .iter()
            .enumerate()
            .filter_map(|(t, p)| p.iter().find(|(id, _)| *id == e).map(|(_, w)| (t, *w)))
            .collect();
        if users.is_empty() {
            continue;
        }
        let ins: Vec<Vec<f32>> = users
            .iter()
            .map(|(t, _)| {
                let mut v = hs[*t].clone();
                if q8_gu {
                    q8_0_roundtrip(&mut v);
                }
                v
            })
            .collect();
        let gus = cx.src.expert_matmul_many(gu_prefix, e, &ins)?;
        let acts = gus
            .iter()
            .map(|gu| {
                if gu.len() != 2 * ff {
                    return Err(err(format!(
                        "{gu_name} gives {}, want {}",
                        gu.len(),
                        2 * ff
                    )));
                }
                let mut act: Vec<f32> = (0..ff)
                    .map(|i| situ(gu[i], gu[ff + i], c.situ_beta, c.situ_linear_beta))
                    .collect();
                if q8_down {
                    q8_0_roundtrip(&mut act);
                }
                Ok(act)
            })
            .collect::<Result<Vec<_>>>()?;
        let downs = cx.src.expert_matmul_many(down_prefix, e, &acts)?;
        for ((t, w), d) in users.iter().zip(&downs) {
            if d.len() != hid {
                return Err(err(format!("{down_name} gives {}, want {hid}", d.len())));
            }
            for (m, v) in moe[t * hid..(t + 1) * hid].iter_mut().zip(d) {
                *m += w * v;
            }
        }
    }
    let ffn_taps = cx.exact(phys, T::FfnPostConv, hid * n_conv)?;
    let ffn_out = conv_cont(&moe, hid, &ffn_taps, n_conv, None, h_ffn)?;
    let l_out: Rows = ffn_inp
        .iter()
        .zip(ffn_out.chunks(hid))
        .map(|(a, b)| a.iter().zip(b).map(|(x, y)| x + y).collect())
        .collect();

    if let Some(tr) = trace {
        *tr = LayerTrace {
            qcur,
            kcur,
            vcur,
            rcur,
            clipped,
            kq_b,
            attn_out,
            ffn_inp: ffn_inp.concat(),
            ffn_out,
            l_out: l_out.concat(),
        };
    }
    Ok(l_out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reflayer0::tests::{synth, tiny_cfg};
    use crate::reflayer0::{embed_rows, run};
    use crate::state::{ConvState, SlotState};
    use crate::testmodel::{synth_model, tiny_model_cfg, vals};

    fn fresh(c: &InklingConfig) -> SlotState {
        SlotState {
            k: Vec::new(),
            v: Vec::new(),
            conv: ConvState::new(c),
        }
    }

    fn step(phys: usize) -> Step {
        Step {
            slot: phys,
            phys,
            ip: phys,
            pass: 0,
        }
    }

    fn rows(t_n: usize, w: usize, salt: u64) -> Rows {
        vals(t_n * w, salt).chunks(w).map(<[f32]>::to_vec).collect()
    }

    /// The normed embedding, as the model's first layer sees it.
    fn x_rows(c: &InklingConfig, s: &dyn WeightSource, toks: &[i32]) -> Rows {
        let w = s
            .f32s(crate::layout::global_name(
                crate::layout::Global::TokenEmbdNorm,
            ))
            .unwrap();
        embed_rows(c, s, toks)
            .unwrap()
            .into_iter()
            .map(|mut r| {
                rms_norm(&mut r, None, c.rms_eps);
                r.iter().zip(&w).map(|(v, g)| v * g).collect()
            })
            .collect()
    }

    #[test]
    fn slot0_equals_spec_a_layer0_bit_for_bit() {
        let c = tiny_cfg();
        let s = synth(&c);
        let toks = [2, 0, 1, 3, 3, 1];
        for emu in [
            Emulate::default(),
            Emulate {
                q8_activations: true,
                f16_attention: true,
            },
        ] {
            let want = run(&c, &s, &toks, emu).unwrap();
            let cx = Ctx {
                cfg: &c,
                src: &s,
                emu,
            };
            let mut blocks = Vec::new();
            let mut st = fresh(&c);
            let mut tr = LayerTrace::default();
            let x = x_rows(&c, &s, &toks);
            let out = layer(
                &cx,
                step(0),
                &x,
                &mut blocks,
                None,
                &mut st,
                0,
                Some(&mut tr),
            )
            .unwrap();
            assert_eq!(tr.qcur, want.qcur);
            assert_eq!(tr.kcur, want.kcur);
            assert_eq!(tr.vcur, want.vcur);
            assert_eq!(tr.rcur, want.rcur);
            assert_eq!(tr.clipped, want.clipped);
            assert_eq!(tr.kq_b, want.kq_b);
            assert_eq!(tr.attn_out, want.attn_out);
            assert_eq!(tr.ffn_out, want.ffn_out);
            assert_eq!(out.concat(), want.l_out);
            assert_eq!(blocks.len(), 1, "layer 0 starts residual block 0");
            assert_eq!(st.k.len(), toks.len() * c.kv_heads * c.head_dim);
        }
    }

    /// Runs `phys` over `t_n` tokens at once and in the chunks `cuts`,
    /// continuing the slot state, and asserts identical outputs and state.
    fn chunked_equals_whole(phys: usize, msgs: bool, cuts: &[usize]) {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let cx = Ctx {
            cfg: &c,
            src: &s,
            emu: Emulate::default(),
        };
        let t_n = *cuts.last().unwrap();
        let cur = rows(t_n, c.hidden, 7);
        let base_blocks = vec![rows(t_n, c.hidden, 8)];
        let m: [Rows; 4] = std::array::from_fn(|j| rows(t_n, c.hidden, 20 + j as u64));
        let mut b_all = base_blocks.clone();
        let mut st_all = fresh(&c);
        let st = Step {
            slot: phys,
            phys,
            ip: phys,
            pass: usize::from(msgs),
        };
        let all = layer(
            &cx,
            st,
            &cur,
            &mut b_all,
            msgs.then_some(&m),
            &mut st_all,
            0,
            None,
        )
        .unwrap();
        let mut st_parts = fresh(&c);
        let mut b_parts: Vec<Rows> = Vec::new();
        let mut got = Vec::new();
        let mut t0 = 0;
        for &t1 in cuts {
            let mut b: Vec<Rows> = base_blocks.iter().map(|r| r[t0..t1].to_vec()).collect();
            let mp: [Rows; 4] = std::array::from_fn(|j| m[j][t0..t1].to_vec());
            got.extend(
                layer(
                    &cx,
                    st,
                    &cur[t0..t1].to_vec(),
                    &mut b,
                    msgs.then_some(&mp),
                    &mut st_parts,
                    t0,
                    None,
                )
                .unwrap(),
            );
            b_parts = b;
            t0 = t1;
        }
        assert_eq!(got, all, "layer {phys}, messages {msgs}");
        assert_eq!(st_parts, st_all);
        assert_eq!(b_parts.len(), b_all.len());
    }

    #[test]
    fn every_kind_of_layer_in_chunks_equals_the_layer_at_once() {
        // 1: full attention, residual add; 2: SWA, starts a block; 4: full
        // attention in the core, starts a block, with messages; 3: SWA with
        // messages and a residual add
        chunked_equals_whole(1, false, &[1, 4, 7]);
        chunked_equals_whole(2, false, &[2, 3, 7]);
        chunked_equals_whole(4, true, &[1, 2, 7]);
        chunked_equals_whole(3, true, &[3, 7]);
    }

    #[test]
    fn tau_scales_q_and_r_on_full_attention_layers_only() {
        let mut c = tiny_model_cfg();
        let s = synth_model(&c);
        let cur = rows(5, c.hidden, 9);
        let run_q = |c: &InklingConfig, phys: usize| {
            let cx = Ctx {
                cfg: c,
                src: &s,
                emu: Emulate::default(),
            };
            let mut tr = LayerTrace::default();
            let mut b = vec![rows(5, c.hidden, 10)];
            layer(
                &cx,
                step(phys),
                &cur,
                &mut b,
                None,
                &mut fresh(c),
                0,
                Some(&mut tr),
            )
            .unwrap();
            tr
        };
        let small = run_q(&c, 1);
        let swa_small = run_q(&c, 2);
        c.log_scale_floor = 1 << 20;
        let big = run_q(&c, 1);
        let swa_big = run_q(&c, 2);
        let q_w = c.heads * c.head_dim;
        // positions 0 and 1 are below floor 2 ((pos + 1) / 2 <= 1): no scaling
        assert_eq!(small.qcur[..2 * q_w], big.qcur[..2 * q_w]);
        for t in 2..5 {
            let f = crate::refops::tau(t, 2, c.log_scale_alpha);
            for i in t * q_w..(t + 1) * q_w {
                assert!((small.qcur[i] - big.qcur[i] * f).abs() < 1e-6);
            }
        }
        let r_w = c.heads * c.n_relative;
        assert_ne!(small.rcur[4 * r_w..], big.rcur[4 * r_w..]);
        assert_eq!(swa_small.qcur, swa_big.qcur);
        assert_eq!(swa_small.rcur, swa_big.rcur);
    }

    #[test]
    fn far_keys_stay_attended_on_full_layers_and_leave_the_window_on_swa_layers() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let orig = rows(8, c.hidden, 11);
        let mut moved = orig.clone();
        moved[0] = vals(c.hidden, 99); // only token 0 differs
        let run = |phys: usize, cur: &Rows| {
            let cx = Ctx {
                cfg: &c,
                src: &s,
                emu: Emulate::default(),
            };
            let mut tr = LayerTrace::default();
            let mut blocks = vec![rows(8, c.hidden, 12)];
            layer(
                &cx,
                step(phys),
                cur,
                &mut blocks,
                None,
                &mut fresh(&c),
                0,
                Some(&mut tr),
            )
            .unwrap();
            tr
        };
        let hid = c.hidden;
        // on a SWA layer attn_out[T] reaches back 6 tokens at most: the post
        // conv 2, the window (3) 2, the K/V conv 2. So token 7 cannot see
        // token 0 there, and can on a full-attention layer
        assert_eq!(
            run(2, &orig).attn_out[7 * hid..],
            run(2, &moved).attn_out[7 * hid..]
        );
        assert_ne!(
            run(1, &orig).attn_out[7 * hid..],
            run(1, &moved).attn_out[7 * hid..]
        );
        // distances 7 and 6 are past the extent (3): both cells read the pad
        // row, so both hold only minus the sink
        let tr = run(1, &orig);
        let (t_n, kv_n) = (8, 8);
        let key0 = tr.kq_b[7 * kv_n]; // head 0, token 7, key 0
        let key1 = tr.kq_b[7 * kv_n + 1]; // head 0, token 7, key 1
        assert_eq!(key0, key1);
        assert_eq!(tr.kq_b.len(), c.heads * t_n * kv_n);
    }

    #[test]
    fn each_message_reaches_only_its_own_input() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let cx = Ctx {
            cfg: &c,
            src: &s,
            emu: Emulate::default(),
        };
        let cur = rows(3, c.hidden, 13);
        let base: [Rows; 4] = std::array::from_fn(|j| rows(3, c.hidden, 30 + j as u64));
        let go = |m: &[Rows; 4]| {
            let mut tr = LayerTrace::default();
            let mut b = vec![rows(3, c.hidden, 14)];
            let st = Step {
                slot: 8,
                phys: 2,
                ip: 2,
                pass: 1,
            };
            layer(
                &cx,
                st,
                &cur,
                &mut b,
                Some(m),
                &mut fresh(&c),
                0,
                Some(&mut tr),
            )
            .unwrap();
            tr
        };
        let t0 = go(&base);
        for (j, ctrl) in Ctrl::ALL.into_iter().enumerate() {
            let mut m = base.clone();
            m[j] = rows(3, c.hidden, 90 + j as u64);
            let t = go(&m);
            assert_eq!(t.qcur == t0.qcur, ctrl != Ctrl::Q, "{ctrl:?} vs qcur");
            assert_eq!(t.kcur == t0.kcur, ctrl != Ctrl::K, "{ctrl:?} vs kcur");
            assert_eq!(t.vcur == t0.vcur, ctrl != Ctrl::V, "{ctrl:?} vs vcur");
            if ctrl == Ctrl::Ffn {
                assert_eq!(t.attn_out, t0.attn_out);
                assert_ne!(t.ffn_out, t0.ffn_out);
            }
        }
    }

    #[test]
    fn bad_inputs_are_errors() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let cx = Ctx {
            cfg: &c,
            src: &s,
            emu: Emulate::default(),
        };
        let mut b = Vec::new();
        let e = layer(
            &cx,
            step(0),
            &Vec::new(),
            &mut b,
            None,
            &mut fresh(&c),
            0,
            None,
        )
        .unwrap_err();
        assert!(e.0.contains("at least one token"), "{e}");
        let cur = rows(2, c.hidden, 1);
        let e = layer(&cx, step(0), &cur, &mut b, None, &mut fresh(&c), 3, None).unwrap_err();
        assert!(e.0.contains("positions"), "{e}");
        let e = layer(&cx, step(9), &cur, &mut b, None, &mut fresh(&c), 0, None).unwrap_err();
        assert!(e.0.contains("layer 9"), "{e}");
        let narrow = rows(2, c.hidden - 1, 1);
        assert!(layer(&cx, step(0), &narrow, &mut b, None, &mut fresh(&c), 0, None).is_err());
    }
}
