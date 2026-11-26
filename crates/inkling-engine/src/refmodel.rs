//! The whole Inkling forward pass in scalar f32 over a [`State`]: prelude,
//! the core run `passes` times with cross-pass messages, the tail, then the
//! output mix, norm, head and softcap. llama.cpp `inkling2-loop.cpp` graph
//! plus `inkling2.cpp::build_output`; see the plan's Facts.

use std::collections::BTreeMap;

use crate::config::InklingConfig;
use crate::layout::{Global, global_name};
use crate::loops::message_queries;
use crate::quant::GGML_Q8_0;
use crate::reflayer::{Ctx, LayerTrace, Rows, layer};
use crate::reflayer0::{Emulate, WeightSource, embed_rows, matvec, mix};
use crate::refops::{q8_0_roundtrip, rms_norm, softcap};
use crate::slots::{Step, slot_of};
use crate::state::State;
use crate::{Result, err};

/// Which tokens' logits a forward call returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Want {
    Last,
    All,
}

/// Optional diagnostics: the last token's `l_out` of every slot, and full
/// traces of the slots in `trace_slots`.
#[derive(Debug, Clone, Default)]
pub struct Taps {
    pub trace_slots: Vec<usize>,
    pub traces: BTreeMap<usize, LayerTrace>,
    pub l_out_last: BTreeMap<usize, Vec<f32>>,
}

/// Rows of the output head read at once, so the 201024-row head is never
/// dequantized whole (it would be 1.85 GB of f32).
const HEAD_CHUNK: usize = 4096;

/// The scalar model: weights, config and the message queries of each core
/// layer, read once.
pub struct RefModel<'a> {
    cx: Ctx<'a>,
    msg: Vec<[Vec<f32>; 4]>,
}

impl std::fmt::Debug for RefModel<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RefModel")
            .field("cx", &self.cx)
            .finish_non_exhaustive()
    }
}

/// `mix(blocks ∪ {cur}, query)` per token, for the message bank and the
/// output mix. The states are summed in the order `[b0, .., bn, cur]`, while
/// ggml concatenates each block in front (`[bn, .., b0, cur]`), so once two
/// or more blocks exist expect last-bit differences against llama.cpp; the
/// Task 6 tolerances must allow for them.
fn mix_rows(blocks: &[Rows], cur: &Rows, query: &[f32]) -> Rows {
    (0..cur.len())
        .map(|t| {
            let states: Vec<&[f32]> = blocks
                .iter()
                .map(|b| b[t].as_slice())
                .chain(std::iter::once(cur[t].as_slice()))
                .collect();
            mix(&states, query)
        })
        .collect()
}

impl<'a> RefModel<'a> {
    /// # Errors
    /// The message queries do not read.
    pub fn new(cfg: &'a InklingConfig, src: &'a dyn WeightSource, emu: Emulate) -> Result<Self> {
        let msg = (cfg.loop_start..cfg.loop_end)
            .map(|p| message_queries(cfg, src, p))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            cx: Ctx { cfg, src, emu },
            msg,
        })
    }

    #[must_use]
    pub fn config(&self) -> &InklingConfig {
        self.cx.cfg
    }

    fn exact(&self, n: &str, len: usize) -> Result<Vec<f32>> {
        let v = self.cx.src.f32s(n)?;
        if v.len() == len {
            Ok(v)
        } else {
            Err(err(format!("{n} holds {} values, want {len}", v.len())))
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one layer visit and its bookkeeping"
    )]
    fn visit(
        &self,
        st: &mut State,
        taps: &mut Option<&mut Taps>,
        step: Step,
        cur: &Rows,
        blocks: &mut Vec<Rows>,
        messages: Option<&[Rows; 4]>,
        pos0: usize,
    ) -> Result<Rows> {
        let want_trace = taps
            .as_ref()
            .is_some_and(|t| t.trace_slots.contains(&step.slot));
        let mut tr = LayerTrace::default();
        let slot = st
            .slots
            .get_mut(step.slot)
            .ok_or_else(|| err(format!("the state has no slot {}", step.slot)))?;
        let out = layer(
            &self.cx,
            step,
            cur,
            blocks,
            messages,
            slot,
            pos0,
            want_trace.then_some(&mut tr),
        )?;
        if let Some(t) = taps.as_mut() {
            if let Some(last) = out.last() {
                t.l_out_last.insert(step.slot, last.clone());
            }
            if want_trace {
                t.traces.insert(step.slot, tr);
            }
        }
        Ok(out)
    }

    /// The output of the `wanted` tokens: depth mix over the blocks, output
    /// norm, head (read `HEAD_CHUNK` rows at a time), softcap, and the
    /// padded vocabulary dropped.
    fn output(&self, blocks: &[Rows], cur: &Rows, wanted: &[usize]) -> Result<Vec<Vec<f32>>> {
        let c = self.cx.cfg;
        let hid = c.hidden;
        let query = self.exact(global_name(Global::OutputResQuery), hid)?;
        let norm = self.exact(global_name(Global::OutputNorm), hid)?;
        let mut normed = mix_rows(blocks, cur, &query);
        for row in &mut normed {
            rms_norm(row, Some(&norm), c.rms_eps);
        }
        let head = global_name(Global::Output);
        let q8 = self.cx.emu.q8_activations && self.cx.src.ggml_type(head) == Some(GGML_Q8_0);
        let ins: Vec<Vec<f32>> = wanted
            .iter()
            .map(|&tok| {
                let mut row = normed[tok].clone();
                if q8 {
                    q8_0_roundtrip(&mut row);
                }
                row
            })
            .collect();
        let mut logits = vec![Vec::with_capacity(c.vocab_padded); ins.len()];
        let mut lo = 0;
        while lo < c.vocab_padded {
            let hi = (lo + HEAD_CHUNK).min(c.vocab_padded);
            let chunk = self.cx.src.rows(head, lo..hi)?;
            if chunk.len() != (hi - lo) * hid {
                return Err(err(format!(
                    "{head} rows {lo}..{hi} hold {} values",
                    chunk.len()
                )));
            }
            for (out, row) in logits.iter_mut().zip(&ins) {
                out.extend(matvec(&chunk, hi - lo, hid, row));
            }
            lo = hi;
        }
        for out in &mut logits {
            softcap(out, c.softcap);
            out.truncate(c.vocab);
        }
        Ok(logits)
    }

    /// Runs `tokens` at positions `st.pos ..`, advancing `st`. On an error
    /// the state may hold partial work for this call's positions and must be
    /// restored by the caller (a `Session` does).
    ///
    /// # Errors
    /// No tokens, more than the state has room for, a token outside the
    /// vocabulary, a state of another slot count, or any layer error.
    pub fn forward(
        &self,
        st: &mut State,
        tokens: &[i32],
        want: Want,
        mut taps: Option<&mut Taps>,
    ) -> Result<Vec<Vec<f32>>> {
        let c = self.cx.cfg;
        if tokens.is_empty() {
            return Err(err("forward needs at least one token"));
        }
        st.ensure_room(tokens.len())?;
        if st.slots.len() != c.slots {
            return Err(err(format!(
                "the state has {} slots, the model {}",
                st.slots.len(),
                c.slots
            )));
        }
        let pos0 = st.pos;
        let hid = c.hidden;

        // embedding, token norm
        let tok_w = self.exact(global_name(Global::TokenEmbdNorm), hid)?;
        let x: Rows = embed_rows(c, self.cx.src, tokens)?
            .into_iter()
            .map(|mut r| {
                rms_norm(&mut r, None, c.rms_eps);
                r.iter().zip(&tok_w).map(|(v, g)| v * g).collect()
            })
            .collect();

        let step0 = |ip: usize| Step {
            slot: ip,
            phys: ip,
            ip,
            pass: 0,
        };
        let mut cur = x;
        let mut blocks: Vec<Rows> = Vec::new();
        for ip in 0..c.loop_start {
            cur = self.visit(st, &mut taps, step0(ip), &cur, &mut blocks, None, pos0)?;
        }

        // every pass restarts from the prelude output and blocks
        let prelude = cur.clone();
        let prelude_blocks = blocks.clone();
        for pass in 0..c.passes {
            let bank = if pass > 0 {
                let b = blocks
                    .get(prelude_blocks.len() + 1..)
                    .unwrap_or(&[])
                    .to_vec();
                let out = std::mem::replace(&mut cur, prelude.clone());
                blocks.clone_from(&prelude_blocks);
                Some((b, out))
            } else {
                None
            };
            for ip in c.loop_start..c.loop_end {
                let messages: Option<[Rows; 4]> = bank.as_ref().map(|(b, out)| {
                    let q = &self.msg[ip - c.loop_start];
                    std::array::from_fn(|j| mix_rows(b, out, &q[j]))
                });
                let step = Step {
                    slot: slot_of(c, pass, ip)?,
                    phys: ip,
                    ip,
                    pass,
                };
                cur = self.visit(
                    st,
                    &mut taps,
                    step,
                    &cur,
                    &mut blocks,
                    messages.as_ref(),
                    pos0,
                )?;
            }
        }
        for ip in c.loop_end..c.physical_layers {
            cur = self.visit(st, &mut taps, step0(ip), &cur, &mut blocks, None, pos0)?;
        }

        let wanted: Vec<usize> = match want {
            Want::Last => vec![tokens.len() - 1],
            Want::All => (0..tokens.len()).collect(),
        };
        let logits = self.output(&blocks, &cur, &wanted)?;
        st.pos += tokens.len();
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{Ctrl, LoopPart, loop_ctrl_name};
    use crate::testmodel::{synth_model, tiny_model_cfg};

    const TOKS: [i32; 9] = [3, 1, 4, 1, 5, 9, 2, 6, 5];

    #[test]
    fn token_by_token_equals_all_at_once_bit_for_bit() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let m = RefModel::new(&c, &s, Emulate::default()).unwrap();
        let mut st_all = State::new(&c, 64).unwrap();
        let all = m.forward(&mut st_all, &TOKS, Want::All, None).unwrap();
        assert_eq!(all.len(), TOKS.len());
        assert_eq!(st_all.pos, TOKS.len());
        let mut st = State::new(&c, 64).unwrap();
        for (i, t) in TOKS.iter().enumerate() {
            let one = m.forward(&mut st, &[*t], Want::Last, None).unwrap();
            assert_eq!(one.len(), 1);
            assert_eq!(one[0], all[i], "position {i}");
        }
        assert_eq!(st, st_all);
        // and in two uneven chunks
        let mut st2 = State::new(&c, 64).unwrap();
        let first = m.forward(&mut st2, &TOKS[..4], Want::All, None).unwrap();
        let rest = m.forward(&mut st2, &TOKS[4..], Want::Last, None).unwrap();
        assert_eq!(first[3], all[3]);
        assert_eq!(rest[0], all[8]);
    }

    #[test]
    fn logits_are_vocab_wide_and_softcapped() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let m = RefModel::new(&c, &s, Emulate::default()).unwrap();
        let mut st = State::new(&c, 64).unwrap();
        let l = m.forward(&mut st, &TOKS[..2], Want::Last, None).unwrap();
        assert_eq!(l[0].len(), c.vocab);
        assert!(l[0].iter().all(|v| v.abs() < c.softcap));
    }

    #[test]
    fn with_silent_controllers_the_extra_passes_repeat_the_first() {
        let c = tiny_model_cfg();
        let mut s = synth_model(&c);
        for ip in c.loop_start..c.loop_end {
            for ctrl in Ctrl::ALL {
                for part in [LoopPart::Gain, LoopPart::Forget] {
                    let n = loop_ctrl_name(c.layout, ip, ctrl, part);
                    let len = s.t[&n].1.len();
                    let dims = s.t[&n].0.clone();
                    s.set(&n, &dims, vec![0.0; len]);
                }
            }
        }
        let mut one = c.clone();
        one.passes = 1;
        one.slots = c.physical_layers;
        let three = RefModel::new(&c, &s, Emulate::default()).unwrap();
        let single = RefModel::new(&one, &s, Emulate::default()).unwrap();
        let three_out = three
            .forward(&mut State::new(&c, 64).unwrap(), &TOKS, Want::All, None)
            .unwrap();
        let single_out = single
            .forward(&mut State::new(&one, 64).unwrap(), &TOKS, Want::All, None)
            .unwrap();
        assert_eq!(
            three_out, single_out,
            "every pass restarts from the prelude output and blocks"
        );
        // with live controllers the passes matter
        let live = synth_model(&c);
        let m = RefModel::new(&c, &live, Emulate::default()).unwrap();
        let live_out = m
            .forward(&mut State::new(&c, 64).unwrap(), &TOKS, Want::All, None)
            .unwrap();
        assert_ne!(live_out, single_out);
    }

    #[test]
    fn taps_record_every_slots_last_row_and_chosen_traces() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let m = RefModel::new(&c, &s, Emulate::default()).unwrap();
        let mut taps = Taps {
            trace_slots: vec![1, 9],
            ..Taps::default()
        };
        m.forward(
            &mut State::new(&c, 64).unwrap(),
            &TOKS[..3],
            Want::Last,
            Some(&mut taps),
        )
        .unwrap();
        assert_eq!(taps.l_out_last.len(), c.slots);
        assert!(taps.l_out_last.values().all(|r| r.len() == c.hidden));
        assert_eq!(taps.traces.keys().copied().collect::<Vec<_>>(), vec![1, 9]);
    }

    #[test]
    fn bad_calls_are_errors() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let m = RefModel::new(&c, &s, Emulate::default()).unwrap();
        let mut st = State::new(&c, 4).unwrap();
        assert!(m.forward(&mut st, &[], Want::Last, None).is_err());
        assert!(m.forward(&mut st, &[0; 5], Want::Last, None).is_err());
        assert!(m.forward(&mut st, &[12], Want::Last, None).is_err());
        assert!(m.forward(&mut st, &[-1], Want::Last, None).is_err());
        assert_eq!(st.pos, 0, "a refused call leaves the state alone");
        let mut wrong = State::new(&c, 4).unwrap();
        wrong.slots.pop();
        assert!(m.forward(&mut wrong, &[0], Want::Last, None).is_err());
    }
}
