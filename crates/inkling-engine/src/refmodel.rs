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
///
/// `force` teacher-forces across depth: a slot listed there still runs (its
/// own `l_out` lands in the taps), but the rows given replace its output for
/// everything after it, the next slot, the block bank and the pass bank. Fed
/// an oracle's per-slot outputs, each slot's error is then its own rather
/// than everything upstream carried in, which is how the Task 6 oracle test
/// localises a mismatch to one slot.
#[derive(Debug, Clone, Default)]
pub struct Taps {
    pub trace_slots: Vec<usize>,
    pub traces: BTreeMap<usize, LayerTrace>,
    pub l_out_last: BTreeMap<usize, Vec<f32>>,
    pub force: BTreeMap<usize, Rows>,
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

/// The message bank a looped pass reads from the previous pass's blocks:
/// those after the first core block (the prelude's blocks, then the one the
/// first core layer pushed), as `blocks.begin() + prelude_blocks.size() + 1`
/// in llama.cpp `inkling2-loop.cpp`. An empty bank (a core of one block) is
/// defined; fewer blocks than that is undefined in the C and an error here.
/// `InklingConfig::from_header` refuses a core not aligned to the block size,
/// which is what guarantees the first core layer pushes a block, so only a
/// hand-built config reaches the error.
///
/// # Errors
/// `blocks` holds no block past the prelude's.
pub(crate) fn pass_bank(blocks: &[Rows], prelude_len: usize) -> Result<&[Rows]> {
    blocks.get(prelude_len + 1..).ok_or_else(|| {
        err(format!(
            "the previous pass left {} blocks, but the bank skips the prelude's {prelude_len} and the first core block; the core does not start a residual block",
            blocks.len()
        ))
    })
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
            if let Some(f) = t.force.get(&step.slot) {
                if f.len() != out.len() || f.iter().any(|r| r.len() != self.cx.cfg.hidden) {
                    return Err(err(format!(
                        "the forced output of slot {} is not {} rows of {}",
                        step.slot,
                        out.len(),
                        self.cx.cfg.hidden
                    )));
                }
                return Ok(f.clone());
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
            // a cap of 0 means no cap, as in llama.cpp `build_output`
            if c.softcap != 0.0 {
                softcap(out, c.softcap);
            }
            out.truncate(c.vocab);
        }
        Ok(logits)
    }

    /// Runs `tokens` at positions `st.pos ..`, advancing `st`.
    ///
    /// The checks before the first layer leave `st` untouched. On any error
    /// after the first layer runs (a layer, the message bank, or the output
    /// head and `output_norm`), every slot visited so far may hold this
    /// call's positions and the taps may be partial; `st.pos` is unchanged.
    /// The caller must restore `st` from a snapshot taken before the call.
    ///
    /// # Errors
    /// No tokens, more than the state has room for, a token outside the
    /// vocabulary, a state of another slot count, a core that does not start
    /// a residual block (see [`pass_bank`]), or any layer or output error.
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
                let b = pass_bank(&blocks, prelude_blocks.len())?.to_vec();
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
    fn forcing_every_slot_to_its_own_output_changes_nothing_and_forcing_one_slot_moves_the_logits()
    {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let m = RefModel::new(&c, &s, Emulate::default()).unwrap();
        let mut taps = Taps {
            trace_slots: (0..c.slots).collect(),
            ..Taps::default()
        };
        let mut st = State::new(&c, 64).unwrap();
        let free = m
            .forward(&mut st, &TOKS, Want::All, Some(&mut taps))
            .unwrap();
        let own: BTreeMap<usize, Rows> = taps
            .traces
            .iter()
            .map(|(slot, tr)| {
                (
                    *slot,
                    tr.l_out.chunks(c.hidden).map(<[f32]>::to_vec).collect(),
                )
            })
            .collect();
        assert_eq!(own.len(), c.slots);
        // every trace records each token's routed experts
        for tr in taps.traces.values() {
            assert_eq!(tr.routes.len(), TOKS.len());
            assert!(tr.routes.iter().all(|r| r.len() == c.experts_used));
        }
        let mut forced = Taps {
            force: own.clone(),
            ..Taps::default()
        };
        let mut st = State::new(&c, 64).unwrap();
        let same = m
            .forward(&mut st, &TOKS, Want::All, Some(&mut forced))
            .unwrap();
        assert_eq!(same, free);
        // one slot forced to other rows: its own l_out is still recorded, the
        // logits move
        let slot = c.loop_start + 1;
        let mut moved = own[&slot].clone();
        for v in moved.iter_mut().flatten() {
            *v = -*v;
        }
        let mut one = Taps::default();
        one.force.insert(slot, moved);
        let mut st = State::new(&c, 64).unwrap();
        let other = m
            .forward(&mut st, &TOKS, Want::All, Some(&mut one))
            .unwrap();
        assert_eq!(one.l_out_last[&slot], *own[&slot].last().unwrap());
        assert_ne!(other, free);
        // a forced output of the wrong shape is an error
        let mut bad = Taps::default();
        bad.force.insert(0, vec![vec![0.0; c.hidden]]);
        let mut st = State::new(&c, 64).unwrap();
        assert!(
            m.forward(&mut st, &TOKS, Want::All, Some(&mut bad))
                .is_err()
        );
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

    /// A one-row, one-wide block holding `id`, so a bank reads as its ids.
    fn tagged(id: u8) -> Rows {
        vec![vec![f32::from(id)]]
    }

    fn ids(bank: &[Rows]) -> Vec<f32> {
        bank.iter().map(|b| b[0][0]).collect()
    }

    #[test]
    fn the_bank_is_the_blocks_after_the_first_core_block() {
        // the tiny layout: the prelude pushes the input of layer 0, the core
        // [2, 6) pushes the inputs of layers 2 and 4, so the bank is exactly
        // the input of layer 4
        let tiny = [tagged(0), tagged(2), tagged(4)];
        assert_eq!(ids(pass_bank(&tiny, 1).unwrap()), vec![4.0]);
        // two prelude blocks, then a core of four blocks
        let more: Vec<Rows> = (0..6).map(tagged).collect();
        assert_eq!(ids(pass_bank(&more, 2).unwrap()), vec![3.0, 4.0, 5.0]);
        // a core of one block leaves an empty bank, which is defined
        assert!(pass_bank(&more[..3], 2).unwrap().is_empty());
        // no core block at all is the C's undefined case
        assert!(pass_bank(&more[..2], 2).is_err());
        assert!(pass_bank(&[], 0).is_err());
    }

    #[test]
    fn a_core_that_starts_no_block_is_an_error_not_an_empty_bank() {
        // from_header refuses this; a hand-built config can still say it
        let mut c = tiny_model_cfg();
        c.attn_res_block = 8;
        let s = synth_model(&c);
        let m = RefModel::new(&c, &s, Emulate::default()).unwrap();
        let mut st = State::new(&c, 8).unwrap();
        let e = m
            .forward(&mut st, &TOKS[..1], Want::Last, None)
            .unwrap_err();
        assert!(e.0.contains("residual block"), "{e}");
        assert_eq!(st.pos, 0);
    }

    #[test]
    fn each_looped_layer_reads_the_previous_pass_bank_through_its_own_queries() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let m = RefModel::new(&c, &s, Emulate::default()).unwrap();
        let core = c.loop_start..c.loop_end;
        let mut taps = Taps {
            trace_slots: (0..c.slots).collect(),
            ..Taps::default()
        };
        // one token, so every row is the last row and `l_out_last` holds the
        // whole of each layer's output
        m.forward(
            &mut State::new(&c, 8).unwrap(),
            &TOKS[..1],
            Want::Last,
            Some(&mut taps),
        )
        .unwrap();
        let out = |pass: usize, ip: usize| taps.l_out_last[&slot_of(&c, pass, ip).unwrap()].clone();
        let queries: Vec<[Vec<f32>; 4]> = core
            .clone()
            .map(|ip| message_queries(&c, &s, ip).unwrap())
            .collect();

        // the test is only as sharp as the synthetic queries are distinct
        for (a, qa) in queries.iter().enumerate() {
            for j in 0..4 {
                for k in j + 1..4 {
                    assert_ne!(qa[j], qa[k], "layer {a} columns {j} {k}");
                }
                for qb in &queries[a + 1..] {
                    assert_ne!(qa[j], qb[j], "column {j}");
                }
            }
        }
        // the gain is live: a looped pass changes what a core layer outputs
        assert_ne!(out(1, 3), out(0, 3));
        assert_ne!(out(2, 3), out(1, 3));

        for ip in core.clone() {
            let slot = slot_of(&c, 0, ip).unwrap();
            assert!(taps.traces[&slot].messages.is_empty(), "pass 0 layer {ip}");
        }
        for pass in 1..c.passes {
            // the previous pass's bank: the input of its second core block
            // (the output of layer 3) and its output (that of layer 5)
            let bank = [out(pass - 1, 3), out(pass - 1, 5)];
            let states: Vec<&[f32]> = bank.iter().map(Vec::as_slice).collect();
            let mut seen: Vec<&Vec<Vec<f32>>> = Vec::new();
            for ip in core.clone() {
                let q = &queries[ip - c.loop_start];
                let want: Vec<Vec<f32>> = q.iter().map(|qj| mix(&states, qj)).collect();
                let got = &taps.traces[&slot_of(&c, pass, ip).unwrap()].messages;
                assert_eq!(got, &want, "pass {pass} layer {ip}");
                for other in &seen {
                    assert_ne!(*other, got, "pass {pass}: layers share messages");
                }
                seen.push(got);
            }
        }
    }

    #[test]
    fn a_softcap_of_zero_means_no_cap() {
        let c = tiny_model_cfg();
        let mut open = c.clone();
        open.softcap = 0.0;
        let s = synth_model(&c);
        let capped = RefModel::new(&c, &s, Emulate::default())
            .unwrap()
            .forward(&mut State::new(&c, 8).unwrap(), &TOKS[..3], Want::All, None)
            .unwrap();
        let raw = RefModel::new(&open, &s, Emulate::default())
            .unwrap()
            .forward(
                &mut State::new(&open, 8).unwrap(),
                &TOKS[..3],
                Want::All,
                None,
            )
            .unwrap();
        assert!(raw.iter().flatten().all(|v| v.is_finite()));
        assert_ne!(raw, capped);
        for (r, k) in raw.iter().zip(&capped) {
            let mut r = r.clone();
            softcap(&mut r, c.softcap);
            assert_eq!(&r, k, "capping the uncapped logits gives the capped ones");
        }
    }
}
