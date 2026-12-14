// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The Qwen4 CPU session (M3) on the real model: the session state against
//! M2's bit-exact `RefState`, checkpoints, truncation by replay, snapshots.
//! The oracle is the Rust CPU path itself: session operations must be
//! bit-identical to the fresh run of the same span list they stand for.
//! Model-gated: each test passes with a message when the GGUF is absent.

mod qwen4_common;

use std::sync::{Arc, OnceLock};

use qwen4_common::{fixture, q4k_path};
use qwen4_engine::qwen4::forward::{Forward, NoHooks, RefState};
use qwen4_engine::qwen4::model::Model;
use qwen4_engine::qwen4::pool::Pool;
use qwen4_engine::qwen4::session::{CpuStepper, Session, SessionConfig, Stepper, argmax};
use qwen4_engine::qwen4::state::State;
use serde_json::Value;

/// One pool per test binary, at the machine's thread count.
fn pool() -> &'static Arc<Pool> {
    static POOL: OnceLock<Arc<Pool>> = OnceLock::new();
    POOL.get_or_init(|| Arc::new(Pool::new(0)))
}

/// The Q4K model, opened once per binary; `None` (with a message) when the
/// file is absent.
fn model(test: &str) -> Option<Arc<Model>> {
    static MODEL: OnceLock<Option<Arc<Model>>> = OnceLock::new();
    let m = MODEL
        .get_or_init(|| {
            let p = q4k_path()?;
            Some(Arc::new(Model::open(&p).expect("open the Q4K model")))
        })
        .clone();
    if m.is_none() {
        println!("{test}: Q4K GGUF absent, skipped");
    }
    m
}

fn logits_fixture() -> &'static Value {
    static F: OnceLock<Value> = OnceLock::new();
    F.get_or_init(|| fixture("logits.json"))
}

/// The ids of the Q4K short case `name`.
fn case_ids(name: &str) -> Vec<u32> {
    let case = logits_fixture()["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|c| c["name"] == name && c["file"] == "Q4K")
        .unwrap_or_else(|| panic!("case {name}"));
    case["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(|t| u32::try_from(t.as_u64().expect("id")).expect("u32"))
        .collect()
}

#[test]
fn token_session_matches_ref_state_before_attention() {
    let Some(m) = model("token_session_matches_ref_state_before_attention") else {
        return;
    };
    let cfg = m.config();
    let hc_dim = cfg.hc_dim();
    let first_attn = (0..cfg.n_trunk())
        .find(|&il| !cfg.is_linear(il))
        .expect("an attention layer");
    assert_eq!(first_attn, 3);
    let fwd = Forward::new(&m, pool(), None);
    let (mut rs, mut st) = (RefState::new(cfg), State::new(cfg));
    for (pos, &t) in case_ids("chat")[..16].iter().enumerate() {
        let mut want = vec![0.0f32; cfg.n_trunk() * hc_dim];
        let mut got = vec![0.0f32; cfg.n_trunk() * hc_dim];
        fwd.token(&mut rs, t, None, Some(&mut want), &mut NoHooks)
            .expect("reference token");
        fwd.token_session_streams(&mut st, t, &mut got)
            .expect("session token");
        let n = first_attn * hc_dim;
        let same = got[..n]
            .iter()
            .zip(&want[..n])
            .all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same, "pos {pos}: streams before layer {first_attn} differ");
    }
    assert_eq!(st.len(), 16);
    assert_eq!(st.ple, rs.ple);
    assert_eq!(st.pos3, rs.pos3);
    println!("16 positions: layers 0..{first_attn} bit-identical to RefState");
}

#[test]
fn cpu_stepper_checkpoint_restores_bits() {
    let Some(m) = model("cpu_stepper_checkpoint_restores_bits") else {
        return;
    };
    let ids = case_ids("chat");
    let mut s = CpuStepper::new(Arc::clone(&m), Arc::clone(pool()), None, 64);
    s.forward(&ids[..8], false).expect("span 1");
    let c = s.save_ckpt().expect("checkpoint");
    assert_eq!(CpuStepper::ckpt_depth(&c), 8);
    assert_eq!(s.ckpt_bytes(), c.bytes());
    let first = s
        .forward(&ids[8..20], true)
        .expect("span 2")
        .expect("logits");
    s.restore_ckpt(&c).expect("restore");
    assert_eq!(s.len(), 8);
    let again = s
        .forward(&ids[8..20], true)
        .expect("replay")
        .expect("logits");
    assert!(
        first
            .iter()
            .zip(&again)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "logits after restore differ"
    );
    println!("checkpoint at 8 restored: logits at 19 bit-identical");
}

/// The session configuration of every model-gated session test.
const CFG: SessionConfig = SessionConfig {
    ctx: 256,
    checkpoint_every: 8,
    checkpoints: 3,
};

fn session(m: &Arc<Model>) -> Session<CpuStepper> {
    let s = CpuStepper::new(Arc::clone(m), Arc::clone(pool()), None, CFG.ctx);
    Session::new(s, CFG).expect("session")
}

fn never() -> bool {
    false
}

/// A span of the transcript: its length, and whether it was a `step`.
type Span = (usize, bool);

/// Feeds `ids` as `spans` (prefill calls and steps); returns the last
/// logits.
fn feed(s: &mut Session<CpuStepper>, ids: &[u32], spans: &[Span]) -> Option<Vec<f32>> {
    let mut a = s.tokens().len();
    let mut last = None;
    for &(len, is_step) in spans {
        let toks = &ids[a..a + len];
        last = Some(if is_step {
            s.step(toks[0]).expect("step")
        } else {
            s.prefill(toks, &never).expect("prefill").expect("logits")
        });
        a += len;
    }
    last
}

/// `spans` clipped at `n`.
fn clip(spans: &[Span], n: usize) -> Vec<Span> {
    let mut out = Vec::new();
    let mut a = 0;
    for &(len, is_step) in spans {
        let b = (a + len).min(n);
        if b > a {
            out.push((b - a, is_step));
        }
        a += len;
    }
    out
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
#[ignore = "slow for the default gate: run with --release -- --ignored --nocapture"]
// cargo test -p qwen4-engine --release --test qwen4_session_parity -- --ignored --nocapture truncate_then_continue_equals_fresh
fn truncate_then_continue_equals_fresh() {
    let Some(m) = model("truncate_then_continue_equals_fresh") else {
        return;
    };
    let chat = case_ids("chat");
    let mut ids = chat[..40].to_vec();
    ids.extend_from_slice(&case_ids("code")[40..44]);
    let spans: Vec<Span> = [13, 11, 1, 1, 1, 1, 12]
        .iter()
        .enumerate()
        .map(|(i, &l)| (l, (2..6).contains(&i)))
        .collect();
    for n in [0usize, 5, 13, 20, 24, 26, 39] {
        let mut s = session(&m);
        feed(&mut s, &ids, &spans);
        assert_eq!(s.tokens().len(), 40);
        let depths = s.checkpoint_depths();
        assert_eq!(s.truncate(n).expect("truncate"), n);
        let replay = s.last_replay();
        let got = s
            .prefill(&ids[40..44], &never)
            .expect("continue")
            .expect("logits");
        let mut f = session(&m);
        feed(&mut f, &ids, &clip(&spans, n));
        let want = f
            .prefill(&ids[40..44], &never)
            .expect("fresh")
            .expect("logits");
        assert!(
            bits_equal(&got, &want),
            "n {n}: logits differ from the fresh run"
        );
        assert_eq!(s.tokens(), f.tokens(), "n {n}");
        println!("n {n}: checkpoints {depths:?}, replayed {replay}, logits bit-identical");
        if n == 20 {
            // On the CPU another split of the same tokens gives the same bits.
            let mut g = session(&m);
            feed(&mut g, &ids, &[(20, false)]);
            let alt = g
                .prefill(&ids[40..44], &never)
                .expect("split")
                .expect("logits");
            assert!(bits_equal(&got, &alt), "n 20: the [20] split differs");
            println!("n 20: the [20] split is bit-identical too");
        }
    }
}

#[test]
#[ignore = "slow for the default gate: run with --release -- --ignored --nocapture"]
// cargo test -p qwen4-engine --release --test qwen4_session_parity -- --ignored --nocapture greedy_step_matches_argmax_of_step
fn greedy_step_matches_argmax_of_step() {
    let Some(m) = model("greedy_step_matches_argmax_of_step") else {
        return;
    };
    let chat = case_ids("chat");
    let (mut greedy, mut sampled) = (session(&m), session(&m));
    let la = greedy
        .prefill(&chat, &never)
        .expect("prefill")
        .expect("logits");
    let lb = sampled
        .prefill(&chat, &never)
        .expect("prefill")
        .expect("logits");
    assert!(bits_equal(&la, &lb));
    let mut tok = argmax(&la);
    let mut out = Vec::new();
    for _ in 0..8 {
        let g = greedy.step_greedy(tok).expect("greedy");
        let s = argmax(&sampled.step(tok).expect("step"));
        assert_eq!(g, s, "after {out:?}");
        out.push(g);
        tok = g;
    }
    assert_eq!(greedy.tokens(), sampled.tokens());
    println!("8 greedy steps equal argmax of step: {out:?}");
}

#[test]
#[ignore = "slow for the default gate: run with --release -- --ignored --nocapture"]
// cargo test -p qwen4-engine --release --test qwen4_session_parity -- --ignored --nocapture session_drift_against_the_reference
fn session_drift_against_the_reference() {
    // Gate, stated before measuring: wherever the reference's top-1 logit exceeds
    // its top-2 by more than 0.05 the session's argmax equals the reference's. The
    // f16 cache is the only difference from the bit-exact RefState, and
    // these cases stay below position 2051, so selection is dense.
    let Some(m) = model("session_drift_against_the_reference") else {
        return;
    };
    for name in ["chat", "eos", "code", "edges"] {
        let case = logits_fixture()["cases"]
            .as_array()
            .expect("cases")
            .iter()
            .find(|c| c["name"] == name && c["file"] == "Q4K")
            .expect("case");
        let ids = case_ids(name);
        let mut s = session(&m);
        let logits: Vec<Vec<f32>> = ids.iter().map(|&t| s.step(t).expect("step")).collect();
        let (mut worst, mut under, mut n) = (0.0f32, 0usize, 0usize);
        for p in case["positions"].as_array().expect("positions") {
            let pos = usize::try_from(p["pos"].as_u64().expect("pos")).expect("usize");
            let got = &logits[pos];
            let mut top: Vec<(usize, f32)> = p["top"]
                .as_array()
                .expect("top")
                .iter()
                .map(|e| {
                    let id = usize::try_from(e[0].as_u64().expect("id")).expect("usize");
                    let bits = u32::try_from(e[1].as_u64().expect("bits")).expect("u32");
                    (id, f32::from_bits(bits))
                })
                .collect();
            for &(id, want) in &top {
                worst = worst.max((got[id] - want).abs());
            }
            top.sort_by(|x, y| y.1.total_cmp(&x.1));
            n += 1;
            if top[0].1 - top[1].1 > 0.05 {
                let want = u32::try_from(p["argmax"].as_u64().expect("argmax")).expect("u32");
                assert_eq!(argmax(got), want, "{name} pos {pos}: argmax");
            } else {
                under += 1;
            }
        }
        println!(
            "{name}: {n} positions, worst top-64 |r - c| {worst:e}, {under} under the 0.05 margin"
        );
    }
}

#[test]
#[ignore = "slow for the default gate: run with --release -- --ignored --nocapture"]
// cargo test -p qwen4-engine --release --test qwen4_session_parity -- --ignored --nocapture snapshot_round_trip_is_byte_identical
fn snapshot_round_trip_is_byte_identical() {
    let Some(m) = model("snapshot_round_trip_is_byte_identical") else {
        return;
    };
    let chat = case_ids("chat");
    let mut s = session(&m);
    feed(&mut s, &chat, &[(13, false), (27, false)]);
    let blob = s.snapshot().expect("snapshot");
    let mut r = session(&m);
    r.restore(&blob).expect("restore");
    assert_eq!(r.tokens(), &chat[..40]);
    assert_eq!(r.spans(), [13, 27]);
    assert_eq!(r.checkpoint_depths(), [40]);
    let again = r.snapshot().expect("snapshot again");
    assert!(again == blob, "the second snapshot differs");
    println!(
        "40-token snapshot ({} bytes) round-trips byte for byte",
        blob.len()
    );
}

/// Session B (prefill chat 0..30 as [13, 17]) snapshotted and restored into
/// a fresh session C.
fn restored_c(m: &Arc<Model>, chat: &[u32]) -> Session<CpuStepper> {
    let mut b = session(m);
    feed(&mut b, chat, &[(13, false), (17, false)]);
    let blob = b.snapshot().expect("snapshot");
    let mut c = session(m);
    c.restore(&blob).expect("restore");
    c
}

#[test]
#[ignore = "slow for the default gate: run with --release -- --ignored --nocapture"]
// cargo test -p qwen4-engine --release --test qwen4_session_parity -- --ignored --nocapture restore_then_step_equals_uninterrupted
fn restore_then_step_equals_uninterrupted() {
    let Some(m) = model("restore_then_step_equals_uninterrupted") else {
        return;
    };
    let chat = case_ids("chat");
    let mut a = session(&m);
    feed(&mut a, &chat, &[(13, false), (17, false)]);
    let mut c = restored_c(&m, &chat);
    for &t in &chat[30..36] {
        let la = a.step(t).expect("step A");
        let lc = c.step(t).expect("step C");
        assert!(bits_equal(&la, &lc), "step at {}", a.tokens().len() - 1);
    }
    println!("6 steps after a restore at 30 bit-identical to the uninterrupted session");
}

#[test]
fn restored_session_truncates_exactly() {
    let Some(m) = model("restored_session_truncates_exactly") else {
        return;
    };
    let chat = case_ids("chat");
    let mut c = restored_c(&m, &chat);
    for &t in &chat[30..36] {
        c.step(t).expect("step C");
    }
    c.truncate(21).expect("truncate");
    assert_eq!(c.last_replay(), 21, "no checkpoint below the restore");
    let got = c
        .prefill(&[9419, 11], &never)
        .expect("continue")
        .expect("logits");
    let mut f = session(&m);
    feed(&mut f, &chat, &[(13, false), (8, false)]);
    let want = f
        .prefill(&[9419, 11], &never)
        .expect("fresh")
        .expect("logits");
    assert!(
        bits_equal(&got, &want),
        "truncated restore differs from fresh"
    );
    println!("restored session cut at 21 (replayed 21) bit-identical to fresh [13, 8]");
}

/// The C's top-64 at a recorded position: `(id, value)` sorted by value,
/// descending, and the reference's argmax.
fn c_top(p: &Value) -> (Vec<(usize, f32)>, u32) {
    let mut top: Vec<(usize, f32)> = p["top"]
        .as_array()
        .expect("top")
        .iter()
        .map(|e| {
            let id = usize::try_from(e[0].as_u64().expect("id")).expect("usize");
            let bits = u32::try_from(e[1].as_u64().expect("bits")).expect("u32");
            (id, f32::from_bits(bits))
        })
        .collect();
    top.sort_by(|x, y| y.1.total_cmp(&x.1));
    let am = u32::try_from(p["argmax"].as_u64().expect("argmax")).expect("u32");
    (top, am)
}

fn long_ids() -> (Value, Vec<u32>) {
    let fx = fixture("logits_long.json");
    let case = fx["cases"][0].clone();
    let ids = case["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(|t| u32::try_from(t.as_u64().expect("id")).expect("u32"))
        .collect();
    (case, ids)
}

fn long_session(m: &Arc<Model>) -> Session<CpuStepper> {
    let cfg = SessionConfig::new(4096);
    let s = CpuStepper::new(Arc::clone(m), Arc::clone(pool()), None, cfg.ctx);
    Session::new(s, cfg).expect("session")
}

#[test]
#[ignore = "long: run with --release -- --ignored --nocapture"]
// cargo test -p qwen4-engine --release --test qwen4_session_parity -- --ignored --nocapture long_
fn long_checkpoint_512_replay() {
    let Some(m) = model("long_checkpoint_512_replay") else {
        return;
    };
    let t0 = std::time::Instant::now();
    let (_, ids) = long_ids();
    assert_eq!(ids.len(), 2200);
    let mut s = long_session(&m);
    s.prefill(&ids[..2048], &never).expect("prefill 2048");
    let full = s
        .prefill(&ids[2048..], &never)
        .expect("prefill 152")
        .expect("logits");
    assert_eq!(s.checkpoint_depths(), [2048, 2200]);
    s.truncate(2100).expect("truncate 2100");
    assert_eq!(s.last_replay(), 52);
    let again = s
        .prefill(&ids[2100..], &never)
        .expect("refeed")
        .expect("logits");
    assert!(
        bits_equal(&full, &again),
        "logits at 2199 after the cut at 2100"
    );
    println!("cut at 2100: replayed 52 from 2048, logits at 2199 bit-identical");
    s.truncate(600).expect("truncate 600");
    assert_eq!(s.last_replay(), 600, "no checkpoint below 2048");
    let got = s
        .prefill(&ids[600..700], &never)
        .expect("refeed")
        .expect("logits");
    let mut f = long_session(&m);
    f.prefill(&ids[..600], &never).expect("fresh 600");
    let want = f
        .prefill(&ids[600..700], &never)
        .expect("fresh")
        .expect("logits");
    assert!(
        bits_equal(&got, &want),
        "logits at 699 after the cut at 600"
    );
    println!(
        "cut at 600: replayed 600 from zero, logits at 699 bit-identical; {:.0} s",
        t0.elapsed().as_secs_f64()
    );
}

#[test]
#[ignore = "long: run with --release -- --ignored --nocapture"]
// cargo test -p qwen4-engine --release --test qwen4_session_parity -- --ignored --nocapture long_
fn long_session_drift_across_2051() {
    // Gate, stated before measuring: wherever the reference's top-1 leads its top-2
    // by more than 0.05, the session's argmax equals the reference's. The first
    // f16-cache run through sparse selection.
    let Some(m) = model("long_session_drift_across_2051") else {
        return;
    };
    let t0 = std::time::Instant::now();
    let (case, ids) = long_ids();
    let mut s = long_session(&m);
    s.prefill(&ids[..2040], &never).expect("prefill 2040");
    let mut logits = Vec::new();
    for &t in &ids[2040..] {
        logits.push(s.step(t).expect("step"));
    }
    let (mut worst, mut under, mut n) = (0.0f32, 0usize, 0usize);
    for p in case["positions"].as_array().expect("positions") {
        let pos = usize::try_from(p["pos"].as_u64().expect("pos")).expect("usize");
        if pos < 2040 {
            continue;
        }
        let got = &logits[pos - 2040];
        let (top, am) = c_top(p);
        for &(id, want) in &top {
            worst = worst.max((got[id] - want).abs());
        }
        n += 1;
        if top[0].1 - top[1].1 > 0.05 {
            assert_eq!(argmax(got), am, "pos {pos}: argmax");
        } else {
            under += 1;
        }
    }
    println!(
        "2040..2199: {n} positions, worst top-64 |r - c| {worst:e}, {under} under the 0.05 margin; {:.0} s",
        t0.elapsed().as_secs_f64()
    );
}
