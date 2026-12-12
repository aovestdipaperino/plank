// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Sub-agent fan-out slots (`Session::fork_slots` / `prefill_slot` /
//! `step_batch` / `drop_slots`): every slot must decode exactly what a fresh
//! session fed the same prefix and suffix in the same spans decodes, however
//! the slots' steps are interleaved, and the parent session must come out of
//! a fan-out untouched.
//!
//! Needs a Qwen4 GGUF (`QWEN4_ANY_GGUF`, any Qwen4 file, else `QWEN4_GGUF`
//! or the default Q4K path); skipped
//! without one. Run the Metal half with `--test-threads=1`.

mod qwen4_common;

use std::sync::{Arc, OnceLock};

use qwen4_common::q4k_path;
use qwen4_engine::qwen4::model::Model;
use qwen4_engine::qwen4::pool::Pool;
use qwen4_engine::qwen4::session::{CpuStepper, Session, SessionConfig, Stepper, argmax};

const CFG: SessionConfig = SessionConfig {
    ctx: 128,
    checkpoint_every: 8,
    checkpoints: 3,
};

/// Shared prefix (the parent's transcript) and two different suffixes (the
/// sub-agents' task turns). Arbitrary in-vocabulary ids; what matters is
/// that the slots diverge from one another and from the parent.
const PREFIX: [u32; 9] = [151_644, 872, 198, 785, 3_974, 315, 279, 1_879, 30];
const SUFFIX_A: [u32; 5] = [3_838, 374, 220, 17, 10];
const SUFFIX_B: [u32; 7] = [7_985, 264, 2_805, 32_794, 911, 279, 16_115];
const STEPS: usize = 4;

fn never() -> bool {
    false
}

fn model() -> Option<Arc<Model>> {
    static M: OnceLock<Option<Arc<Model>>> = OnceLock::new();
    M.get_or_init(|| {
        // These tests compare slots with each other, not with recorded
        // values, so any Qwen4 file will do: `QWEN4_ANY_GGUF` names one
        // without making the fixture tests, which read `QWEN4_GGUF`, run on
        // a checkpoint they were not recorded from.
        let Some(p) = std::env::var_os("QWEN4_ANY_GGUF")
            .map(std::path::PathBuf::from)
            .or_else(q4k_path)
        else {
            eprintln!("skipping fan-out tests: no Qwen4 GGUF (set QWEN4_ANY_GGUF)");
            return None;
        };
        Some(Arc::new(Model::open(&p).expect("open Qwen4 model")))
    })
    .clone()
}

fn pool() -> &'static Arc<Pool> {
    static POOL: OnceLock<Arc<Pool>> = OnceLock::new();
    POOL.get_or_init(|| Arc::new(Pool::new(0)))
}

/// What a fresh session decodes greedily after `prefix` then `suffix` (two
/// spans), for `steps` tokens: the first from the suffix's logits.
fn reference<S: Stepper>(mut s: Session<S>, suffix: &[u32], steps: usize) -> Vec<u32> {
    s.prefill(&PREFIX, &never).expect("prefill prefix");
    let logits = s
        .prefill(suffix, &never)
        .expect("prefill suffix")
        .expect("logits");
    let mut out = vec![argmax(&logits)];
    while out.len() < steps {
        let next = s.step_greedy(*out.last().expect("a token")).expect("step");
        out.push(next);
    }
    out
}

/// Runs the two-slot fan-out on `parent` (already holding `PREFIX`), with
/// slot 1 skipping its first step so the slots go out of lockstep, and
/// returns each slot's greedy tokens.
fn fan_out<S: Stepper>(parent: &mut Session<S>) -> [Vec<u32>; 2] {
    parent.fork_slots(2, 32).expect("fork_slots");
    let mut toks = [
        vec![parent.prefill_slot(0, &SUFFIX_A).expect("prefill slot 0")],
        vec![parent.prefill_slot(1, &SUFFIX_B).expect("prefill slot 1")],
    ];
    let mut round = 0;
    while toks.iter().any(|t| t.len() < STEPS) {
        let active: Vec<(usize, u32)> = (0..2)
            .filter(|&s| toks[s].len() < STEPS && !(s == 1 && round == 0))
            .map(|s| (s, *toks[s].last().expect("a token")))
            .collect();
        let next = parent.step_batch(&active).expect("step_batch");
        for (&(s, _), t) in active.iter().zip(next) {
            toks[s].push(t);
        }
        round += 1;
    }
    parent.drop_slots();
    toks
}

/// The whole contract on one backend: slots match fresh sessions, and the
/// parent's state is unchanged by the fan-out.
fn check<S: Stepper>(label: &str, mut make: impl FnMut() -> Session<S>) {
    let want_a = reference(make(), &SUFFIX_A, STEPS);
    let want_b = reference(make(), &SUFFIX_B, STEPS);
    assert_ne!(
        want_a, want_b,
        "{label}: the suffixes should decode differently"
    );

    let mut parent = make();
    let before = parent
        .prefill(&PREFIX, &never)
        .expect("prefill")
        .expect("logits");
    let tokens_before = parent.tokens().to_vec();
    let spans_before = parent.spans().to_vec();

    let [got_a, got_b] = fan_out(&mut parent);
    assert_eq!(
        got_a, want_a,
        "{label}: slot 0 diverged from a fresh session"
    );
    assert_eq!(
        got_b, want_b,
        "{label}: slot 1 diverged from a fresh session"
    );

    assert_eq!(parent.slot_count(), 0, "{label}: slots outlived drop_slots");
    assert_eq!(
        parent.tokens(),
        tokens_before,
        "{label}: parent tokens moved"
    );
    assert_eq!(parent.spans(), spans_before, "{label}: parent spans moved");
    // The parent's recurrent and KV state: its next step must equal a fresh
    // session's next step after the same prefix.
    let probe = argmax(&before);
    let got = parent.step(probe).expect("parent step");
    let mut fresh = make();
    fresh.prefill(&PREFIX, &never).expect("prefill");
    let want = fresh.step(probe).expect("fresh step");
    assert!(
        got.iter()
            .zip(&want)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "{label}: the parent's state changed across the fan-out"
    );
}

/// What a fresh session's greedy next token is after `spans`, each
/// prefilled as its own span.
fn next_after<S: Stepper>(mut s: Session<S>, spans: &[&[u32]]) -> u32 {
    let mut last = None;
    for span in spans {
        last = s.prefill(span, &never).expect("prefill");
    }
    argmax(&last.expect("logits"))
}

/// A slot cut back to one of its prefill marks, or past every mark (forked
/// afresh), continues exactly as a fresh session fed the same spans.
fn check_rollback<S: Stepper>(label: &str, mut make: impl FnMut() -> Session<S>) {
    let mut parent = make();
    parent.prefill(&PREFIX, &never).expect("prefill");
    parent.fork_slots(1, 64).expect("fork_slots");
    // Body, then "generation prefix", then two generated tokens.
    parent.prefill_slot(0, &SUFFIX_A[..3]).expect("body");
    let t = parent.prefill_slot(0, &SUFFIX_A[3..]).expect("prefix");
    let u = parent.step_batch(&[(0, t)]).expect("step")[0];
    parent.step_batch(&[(0, u)]).expect("step");
    assert_eq!(parent.slot_len(0), Some(SUFFIX_A.len() + 2));

    // Within the body mark: back to the end of the body.
    assert_eq!(parent.slot_truncate(0, 4).expect("truncate"), 3, "{label}");
    let got = parent.prefill_slot(0, &SUFFIX_B).expect("prefill");
    let want = next_after(make(), &[&PREFIX, &SUFFIX_A[..3], &SUFFIX_B]);
    assert_eq!(got, want, "{label}: resumed from the body mark");

    // Before every mark: forked afresh from the parent.
    assert_eq!(parent.slot_truncate(0, 1).expect("truncate"), 0, "{label}");
    let got = parent.prefill_slot(0, &SUFFIX_B).expect("prefill");
    let want = next_after(make(), &[&PREFIX, &SUFFIX_B]);
    assert_eq!(got, want, "{label}: re-forked");

    // A slot can no longer be re-forked once the parent moved on.
    parent.step(1).expect("parent step");
    assert!(
        parent.slot_truncate(0, 0).is_err(),
        "{label}: stale fork refused"
    );
    parent.drop_slots();
}

#[test]
fn cpu_slot_rollback_matches_fresh_sessions() {
    let Some(m) = model() else { return };
    check_rollback("cpu", || {
        let s = CpuStepper::new(Arc::clone(&m), Arc::clone(pool()), None, CFG.ctx);
        Session::new(s, CFG).expect("Session::new")
    });
}

#[test]
fn cpu_fanout_slots_match_fresh_sessions_and_leave_the_parent() {
    let Some(m) = model() else { return };
    check("cpu", || {
        let s = CpuStepper::new(Arc::clone(&m), Arc::clone(pool()), None, CFG.ctx);
        Session::new(s, CFG).expect("Session::new")
    });
}

#[test]
fn slot_errors_leave_the_parent_usable() {
    let Some(m) = model() else { return };
    let s = CpuStepper::new(Arc::clone(&m), Arc::clone(pool()), None, CFG.ctx);
    let mut parent = Session::new(s, CFG).expect("Session::new");
    parent.prefill(&PREFIX, &never).expect("prefill");
    parent.fork_slots(1, 2).expect("fork_slots");
    assert!(parent.prefill_slot(1, &SUFFIX_A).is_err(), "no slot 1");
    assert!(
        parent.prefill_slot(0, &SUFFIX_B).is_err(),
        "suffix past the cap"
    );
    assert!(parent.step_batch(&[(3, 1)]).is_err(), "no slot 3");
    parent.drop_slots();
    assert_eq!(parent.tokens(), PREFIX);
    parent.step(1).expect("the parent still steps");
}

#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal {
    use super::*;
    use qwen4_engine::metal::Context;
    use qwen4_engine::metal::qwen4::graph::Graph;
    use qwen4_engine::metal::qwen4::stepper::MetalStepper;
    use qwen4_engine::metal::qwen4::weights::Weights;

    fn bundle() -> Option<(Arc<Context>, Arc<Model>, Arc<Weights>)> {
        static B: OnceLock<Option<(Arc<Context>, Arc<Weights>)>> = OnceLock::new();
        let m = model()?;
        let (c, w) = B
            .get_or_init(|| {
                let c = match Context::new() {
                    Ok(c) => c,
                    Err(e) => {
                        eprintln!("skipping Metal fan-out tests: {e}");
                        return None;
                    }
                };
                let w = Arc::new(Weights::load(&c, &m, 0).expect("load Metal weights"));
                Some((c, w))
            })
            .clone()?;
        Some((c, m, w))
    }

    fn session(
        c: &Arc<Context>,
        m: &Arc<Model>,
        w: &Arc<Weights>,
        chunk: usize,
    ) -> Session<MetalStepper> {
        let g = Graph::new(Arc::clone(c), Arc::clone(w), Arc::clone(m), CFG.ctx, chunk)
            .expect("Graph::new");
        Session::new(MetalStepper::new(g), CFG).expect("Session::new")
    }

    /// Batched rows run the T = B kernels where a lone slot runs T = 1, so
    /// logits agree to the end-to-end bound the CPU/Metal parity tests use,
    /// not bit for bit.
    fn close(label: &str, got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len(), "{label}: length");
        let mut worst = 0.0f32;
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            let bound = 2e-3 + 1e-4 * w.abs();
            let d = (g - w).abs();
            assert!(g.is_finite() && d <= bound, "{label}[{i}]: {g} vs {w}");
            worst = worst.max(d / bound);
        }
        eprintln!("{label}: worst |d|/bound {worst:.3}");
    }

    /// `Graph::forward_slots_greedy` against the same slots stepped one at a
    /// time: every row's logits and argmax, over several steps fed the
    /// reference argmax, for 1 to 16 slots at different depths (the row
    /// kernels switch paths past 2 and past 8 rows), unsteered and steered.
    #[test]
    #[expect(clippy::cast_precision_loss, reason = "small synthetic values")]
    fn metal_batched_slot_step_matches_lone_slot_steps() {
        use qwen4_engine::metal::qwen4::graph::Out;
        use qwen4_engine::qwen4::steering::SteeringConfig;
        let Some((c, m, w)) = bundle() else { return };
        #[expect(non_snake_case, reason = "reads as the constant it stands for")]
        let N_VOCAB = m.config().n_vocab;
        let n_trunk = m.config().n_trunk();
        let n_embd = m.config().n_embd;
        // A unit direction per layer, deterministic.
        let mut dirs = vec![0.0f32; n_trunk * n_embd];
        for (i, d) in dirs.iter_mut().enumerate() {
            *d = (((i * 2_654_435_761) % 1000) as f32 / 500.0 - 1.0) / (n_embd as f32).sqrt();
        }
        let steer = SteeringConfig::from_dirs(
            Arc::from(dirs),
            n_trunk,
            n_embd,
            "0123456789ab".to_owned(),
            0.0,
            4.0,
        )
        .expect("steering");
        // Suffixes of different lengths, so the slots sit at different depths.
        let suffix = |i: usize| -> Vec<u32> {
            (0..=(i % 5))
                .map(|k| 2_000 + 97 * u32::try_from(i * 7 + k).expect("small"))
                .collect()
        };
        for (n, steered) in [
            (1, false),
            (2, false),
            (3, false),
            (4, false),
            (9, false),
            (16, false),
            (3, true),
        ] {
            let mut parent =
                Graph::new(Arc::clone(&c), Arc::clone(&w), Arc::clone(&m), CFG.ctx, 16)
                    .expect("Graph::new");
            if steered {
                parent.set_steering(Some(&steer)).expect("steer");
            }
            parent.forward(&PREFIX, Out::None).expect("prefix");
            let fork = |suffix: &[u32]| {
                let mut g = parent.fork_slot(64, 16).expect("fork_slot");
                let mut row = vec![0.0f32; N_VOCAB];
                g.forward(suffix, Out::Last(&mut row)).expect("suffix");
                (g, argmax(&row))
            };
            let mut lone: Vec<(Graph, u32)> = (0..n).map(|i| fork(&suffix(i))).collect();
            let mut batched: Vec<Graph> = (0..n).map(|i| fork(&suffix(i)).0).collect();
            let mut driver = parent.fanout_driver(n).expect("driver");
            for step in 0..STEPS {
                let toks: Vec<u32> = lone.iter().map(|(_, t)| *t).collect();
                let mut want = vec![0.0f32; n * N_VOCAB];
                for (i, (g, t)) in lone.iter_mut().enumerate() {
                    g.forward(&[*t], Out::Last(&mut want[i * N_VOCAB..(i + 1) * N_VOCAB]))
                        .expect("lone step");
                }
                let mut got = vec![0.0f32; n * N_VOCAB];
                let mut refs: Vec<&mut Graph> = batched.iter_mut().collect();
                let ids = driver
                    .forward_slots_greedy(&mut refs, &toks, Some(&mut got))
                    .expect("batched step");
                for i in 0..n {
                    let label = format!("n={n} steered={steered} step={step} row={i}");
                    let rw = &want[i * N_VOCAB..(i + 1) * N_VOCAB];
                    let rg = &got[i * N_VOCAB..(i + 1) * N_VOCAB];
                    close(&label, rg, rw);
                    assert_eq!(ids[i], argmax(rg), "{label}: GPU argmax");
                    lone[i].1 = argmax(rw);
                }
                for (b, (l, _)) in batched.iter().zip(&lone) {
                    assert_eq!(b.pos(), l.pos(), "n={n}: positions");
                }
            }
        }
    }

    /// Steering reaches the slots: a steered parent's slot decodes what a
    /// steered lone graph decodes, not what an unsteered one does.
    #[test]
    fn metal_steering_is_carried_into_slots_and_the_driver() {
        use qwen4_engine::metal::qwen4::graph::Out;
        use qwen4_engine::qwen4::steering::SteeringConfig;
        let Some((c, m, w)) = bundle() else { return };
        let n_trunk = m.config().n_trunk();
        let n_embd = m.config().n_embd;
        let dirs: Vec<f32> = (0..n_trunk * n_embd)
            .map(|i| if i % n_embd == 0 { 1.0 } else { 0.0 })
            .collect();
        let steer = SteeringConfig::from_dirs(
            Arc::from(dirs),
            n_trunk,
            n_embd,
            "aaaaaaaaaaaa".to_owned(),
            0.0,
            8.0,
        )
        .expect("steering");
        let n_vocab = m.config().n_vocab;
        let last = |g: &mut Graph, t: u32| {
            let mut row = vec![0.0f32; n_vocab];
            g.forward(&[t], Out::Last(&mut row)).expect("step");
            row
        };
        let mut plain =
            Graph::new(Arc::clone(&c), Arc::clone(&w), Arc::clone(&m), CFG.ctx, 16).expect("g");
        let mut steered =
            Graph::new(Arc::clone(&c), Arc::clone(&w), Arc::clone(&m), CFG.ctx, 16).expect("g");
        steered.set_steering(Some(&steer)).expect("steer");
        plain.forward(&PREFIX, Out::None).expect("prefix");
        steered.forward(&PREFIX, Out::None).expect("prefix");
        let mut slot = steered.fork_slot(64, 16).expect("fork");
        let want = last(&mut steered, 7);
        let differs = last(&mut plain, 7);
        let got = last(&mut slot, 7);
        assert!(
            want.iter()
                .zip(&differs)
                .any(|(a, b)| a.to_bits() != b.to_bits()),
            "the steering must change the logits for this check to mean anything"
        );
        assert!(
            got.iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "a forked slot carries the parent's steering"
        );
    }

    /// A slot left to decode alone steps speculatively (MTP draft plus a
    /// two-token verify) and yields exactly the tokens a plainly stepped slot
    /// does, after batched steps have left it without a hidden state to
    /// draft from.
    #[test]
    fn metal_spec_stepped_slot_matches_plain_steps() {
        const N: usize = 40;
        let Some((c, m, w)) = bundle() else { return };
        let mut parent = session(&c, &m, &w, 16);
        if !parent.supports_spec() {
            eprintln!("skipped: the model has no MTP head");
            return;
        }
        parent.prefill(&PREFIX, &never).expect("prefill");
        parent.fork_slots(2, 64).expect("fork_slots");
        let mut plain = vec![parent.prefill_slot(0, &SUFFIX_A).expect("prefill slot 0")];
        let mut spec = vec![parent.prefill_slot(1, &SUFFIX_A).expect("prefill slot 1")];
        // Two batched steps first, as a fan-out does before its tail.
        for _ in 0..2 {
            let next = parent
                .step_batch(&[(0, *plain.last().unwrap()), (1, *spec.last().unwrap())])
                .expect("step_batch");
            plain.push(next[0]);
            spec.push(next[1]);
        }
        while plain.len() < N {
            let next = parent
                .step_batch(&[(0, *plain.last().unwrap())])
                .expect("plain");
            plain.push(next[0]);
        }
        let mut calls = 0;
        while spec.len() < N {
            let got = parent
                .slot_spec_step(1, *spec.last().unwrap())
                .expect("spec step");
            spec.extend(got);
            calls += 1;
        }
        spec.truncate(N);
        eprintln!("{N} tokens in {calls} speculative steps");
        assert_eq!(spec, plain, "speculation changed the greedy tokens");
        assert!(calls < N - 3, "no draft was ever accepted ({calls} steps)");
        assert_eq!(
            parent.slot_len(0),
            Some(SUFFIX_A.len() + N - 1),
            "the plain slot holds suffix and fed tokens"
        );
    }

    #[test]
    fn metal_slot_rollback_matches_fresh_sessions() {
        let Some((c, m, w)) = bundle() else { return };
        check_rollback("metal", || session(&c, &m, &w, 16));
    }

    #[test]
    fn metal_fanout_slots_match_fresh_sessions_and_leave_the_parent() {
        let Some((c, m, w)) = bundle() else { return };
        // Chunk 2: the suffix prefills span several forward calls; chunk 16:
        // one call per span, as a live session runs them.
        for chunk in [2, 16] {
            check(&format!("metal chunk {chunk}"), || {
                session(&c, &m, &w, chunk)
            });
        }
    }
}

/// Decode throughput of batched slot steps against the same slots stepped
/// one at a time, at a few fan-out widths. A measurement, not a check:
/// `cargo test --release --features metal --test qwen4_fanout -- --ignored
/// --nocapture`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "small synthetic ids and token counts"
)]
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "timing; needs a model and an idle GPU"]
fn metal_fanout_throughput() {
    use qwen4_engine::metal::Context;
    use qwen4_engine::metal::qwen4::graph::{Graph, Out};
    use qwen4_engine::metal::qwen4::weights::Weights;
    use std::time::Instant;
    let Some(m) = model() else { return };
    let c = Context::new().expect("Metal");
    let w = Arc::new(Weights::load(&c, &m, 0).expect("weights"));
    // QWEN4_FANOUT_DEPTHS / QWEN4_FANOUT_NS (comma lists) pick the
    // depths and widths; QWEN4_FANOUT_SKIP_LONE=1 skips the interleaved run.
    let list = |var: &str, default: &str| -> Vec<usize> {
        std::env::var(var)
            .unwrap_or_else(|_| default.to_owned())
            .split(',')
            .filter_map(|v| v.trim().parse().ok())
            .collect()
    };
    let skip_lone = std::env::var("QWEN4_FANOUT_SKIP_LONE").is_ok_and(|v| v == "1");
    for depth in list("QWEN4_FANOUT_DEPTHS", "4096") {
        let prefix: Vec<u32> = (0..depth)
            .map(|i| 1_000 + (i * 7919 % 50_000) as u32)
            .collect();
        let mut parent = Graph::new(
            Arc::clone(&c),
            Arc::clone(&w),
            Arc::clone(&m),
            depth + 256,
            512,
        )
        .expect("graph");
        for chunk in prefix.chunks(512) {
            parent.forward(chunk, Out::None).expect("prefix");
        }
        let steps = 32;
        // QWEN4_FANOUT_SLOT_CAP sizes every slot's window (plank gives a
        // persistent slot the whole context); QWEN4_FANOUT_WARM=1 runs the
        // batched steps once before timing them.
        let slot_cap = list("QWEN4_FANOUT_SLOT_CAP", "0")
            .first()
            .copied()
            .unwrap_or(0)
            .max(depth + 128);
        for n in list("QWEN4_FANOUT_NS", "1,2,4,8") {
            let mut slots: Vec<Graph> = (0..n)
                .map(|_| parent.fork_slot(slot_cap, 16).expect("fork"))
                .collect();
            let t0 = Instant::now();
            let mut tok = vec![42u32; n];
            if !skip_lone {
                for _ in 0..steps {
                    for (g, t) in slots.iter_mut().zip(tok.iter_mut()) {
                        let mut id = 0;
                        g.forward(&[*t], Out::Argmax(&mut id)).expect("lone");
                        *t = id;
                    }
                }
            }
            let lone = t0.elapsed().as_secs_f64().max(1e-9);
            let mut slots: Vec<Graph> = (0..n)
                .map(|_| parent.fork_slot(slot_cap, 16).expect("fork"))
                .collect();
            let mut driver = parent.fanout_driver(n).expect("driver");
            let mut tok = vec![42u32; n];
            // Warm the GPU up, then keep the best and the median of three
            // trials: the clock and other load move single runs by 50%.
            let mut trial = |count: usize| {
                let t0 = Instant::now();
                for _ in 0..count {
                    let mut refs: Vec<&mut Graph> = slots.iter_mut().collect();
                    tok = driver
                        .forward_slots_greedy(&mut refs, &tok, None)
                        .expect("batched");
                }
                t0.elapsed().as_secs_f64() * 1000.0 / count as f64
            };
            trial(8);
            let mut ms: Vec<f64> = (0..3).map(|_| trial(steps)).collect();
            ms.sort_by(f64::total_cmp);
            let batched = ms[1] * steps as f64 / 1000.0;
            let total = (n * steps) as f64;
            let rate = |secs: f64| if secs > 1e-6 { total / secs } else { f64::NAN };
            if skip_lone {
                eprintln!(
                    "depth={depth} n={n}: batched {:.1} tok/s, {:.2} ms/step best, {:.2} median",
                    rate(batched),
                    ms[0],
                    ms[1]
                );
            } else {
                eprintln!(
                    "depth={depth} n={n}: interleaved {:.1} tok/s, batched {:.1} tok/s ({:.2}x), {:.2} ms/step best, {:.2} median",
                    rate(lone),
                    rate(batched),
                    lone / batched,
                    ms[0],
                    ms[1]
                );
            }
        }
    }
}

/// Where a batched fan-out step's time goes, on slots that differ (each
/// forked with its own suffix, so rows route to different experts) and, for
/// comparison, on identical slots. Each configuration forks fresh slots,
/// warms them up, then times its step with one stage left out
/// ([`Graph::set_profile_skip`]); all of it in one process, alternating, so
/// the GPU's drift between runs cannot bias one stage. Prints the median
/// ms per step. `QWEN4_FANOUT_DEPTHS`, `QWEN4_FANOUT_NS` as in
/// `metal_fanout_throughput`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "small synthetic ids and token counts"
)]
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "timing; needs a model and an idle GPU"]
fn metal_fanout_stage_profile() {
    use std::fmt::Write as _;
    const STAGES: [&str; 10] = [
        "none", "same", "moe", "proj", "hc", "head", "attnrow", "gdnrow", "plerow", "none",
    ];
    use qwen4_engine::metal::Context;
    use qwen4_engine::metal::qwen4::graph::{Graph, Out};
    use qwen4_engine::metal::qwen4::weights::Weights;
    use std::time::Instant;
    let Some(m) = model() else { return };
    let c = Context::new().expect("Metal");
    let w = Arc::new(Weights::load(&c, &m, 0).expect("weights"));
    let list = |var: &str, default: &str| -> Vec<usize> {
        std::env::var(var)
            .unwrap_or_else(|_| default.to_owned())
            .split(',')
            .filter_map(|v| v.trim().parse().ok())
            .collect()
    };
    for depth in list("QWEN4_FANOUT_DEPTHS", "4096") {
        let prefix: Vec<u32> = (0..depth)
            .map(|i| 1_000 + (i * 7919 % 50_000) as u32)
            .collect();
        let mut parent = Graph::new(
            Arc::clone(&c),
            Arc::clone(&w),
            Arc::clone(&m),
            depth + 512,
            512,
        )
        .expect("graph");
        for chunk in prefix.chunks(512) {
            parent.forward(chunk, Out::None).expect("prefix");
        }
        for n in list("QWEN4_FANOUT_NS", "1,8") {
            let mut line = format!("depth={depth} n={n}:");
            for stage in STAGES {
                let same = stage == "same";
                let mut tok = vec![42u32; n];
                let mut slots: Vec<Graph> = (0..n)
                    .map(|i| {
                        let mut g = parent.fork_slot(depth + 256, 16).expect("fork");
                        if !same {
                            let suffix: Vec<u32> = (0..8)
                                .map(|k| 2_000 + ((i * 7_919 + k * 104_729) % 60_000) as u32)
                                .collect();
                            let mut id = 0;
                            g.forward(&suffix, Out::Argmax(&mut id)).expect("suffix");
                            tok[i] = id;
                        }
                        g
                    })
                    .collect();
                let mut driver = parent.fanout_driver(n).expect("driver");
                let mut step = |driver: &mut Graph, count: usize| {
                    let t0 = Instant::now();
                    for _ in 0..count {
                        let mut refs: Vec<&mut Graph> = slots.iter_mut().collect();
                        tok = driver
                            .forward_slots_greedy(&mut refs, &tok, None)
                            .expect("batched");
                    }
                    t0.elapsed().as_secs_f64() * 1000.0 / count as f64
                };
                step(&mut driver, 4);
                if !matches!(stage, "none" | "same") {
                    driver.set_profile_skip(&[stage]);
                }
                let mut ms: Vec<f64> = (0..3).map(|_| step(&mut driver, 16)).collect();
                ms.sort_by(f64::total_cmp);
                let _ = write!(line, " {stage} {:.1}", ms[1]);
            }
            eprintln!("{line}");
        }
    }
}
