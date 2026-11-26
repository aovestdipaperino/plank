//! The whole scalar forward pass against llama.cpp 46f4da2 (CPU, ARM) on the
//! mainline file. Ignored: needs `INKLING_MAINLINE_GGUF`; the two
//! depth-forced tests also need `INKLING_DEPTH_FIXTURES`, a directory written
//! by `ORACLE_FULL_LOUT=1 oracle_dump` (every slot's `l_out` for all 16
//! tokens and every slot's routed experts; the `l_out` files alone are about
//! 7 MB, the whole directory about 9 MB; kept out of the repository, see
//! `LAYOUTS.md`). The depth-forced tests panic without it (or skip loudly with
//! `INKLING_SKIP_DEPTH=1`), so a green run means they ran.
//! Release builds only in practice (a debug build takes tens of minutes per
//! test; in release the prompt tests take about 40 s each and the 64-step
//! tests about 3 minutes each):
//! `INKLING_MAINLINE_GGUF=... INKLING_DEPTH_FIXTURES=... cargo test --release -p inkling-engine --features candle --test forward_oracle -- --ignored --nocapture --test-threads 1`
//!
//! How to read the gates. Free-running, each slot's error is everything
//! upstream carried in, and it is dominated by `MoE` router flips: an expert
//! whose `sigmoid + bias` score sits within ~1e-3 of the 8th/9th boundary in
//! llama.cpp lands on the other side in ours (measured 2026-11-26 against a
//! llama.cpp dump of `ffn_moe_topk`: slot 7 token 15 llama.cpp gap 7.7e-4,
//! slot 5 token 7 gap 8.7e-5, slot 13 token 15 gap 7.95e-3, ...), which moves that
//! token's `l_out` by 1e-1 and then spreads. The free-running jumps at slots
//! 7 and 13 are exactly those flips on the last token, in both paths. The
//! depth-forced tests replace every slot's output by llama.cpp's, so each
//! slot is measured on llama.cpp's own inputs. Emulated, no slot stands out:
//! every slot is at or under 3.2e-3, including the message slots 24..48, the
//! pass resets and the tail, there is no router flip anywhere, and the head
//! reproduces `result_output` to 1.5e-7. Plain f32 is noisier: every slot's
//! non-flip token sits at 3e-3 to 1.3e-2, and exactly seven tokens (slot, token)
//! (7,15) (8,4) (15,10) (23,6) (30,0) (37,2) (47,8) are 2.3e-2 to 8.3e-2 off;
//! those are the tokens where our routed experts differ from llama.cpp's
//! `ffn_moe_topk`, and the test asserts that set exactly, per token, plus a
//! per-slot bound on every other token. Those are the gates that would catch
//! a bug in one slot; the free-running ones only catch a gross one.

#![cfg(feature = "candle")]

use std::path::{Path, PathBuf};

use flint_engine::file::GgufFile;
use inkling_engine::fixture::{Fixtures, Generated, rel_rms};
use inkling_engine::reflayer0::{Emulate, GgufSource};
use inkling_engine::refmodel::{RefModel, Taps, Want};
use inkling_engine::state::State;
use inkling_engine::weights::Weights;

/// `result_output` (last prompt token, all 201024 logits), plain f32 against
/// llama.cpp: measured 2.980e-2 (2026-11-26, llama.cpp 46f4da2), gate about
/// 2x. Flip-dominated (see the module comment).
const TOL_LOGITS: f64 = 6.0e-2;

/// As [`TOL_LOGITS`] with `Emulate` all on: measured 2.951e-2 (2026-11-26,
/// llama.cpp 46f4da2), gate about 2x. Emulation does not help free-running:
/// it is bit-close through slot 0 only, and the router flips downstream are
/// the same.
const TOL_LOGITS_EMULATED: f64 = 6.0e-2;

/// The worst slot's last-token `l_out`, free-running, plain f32: measured
/// 1.925e-1 at slot 14 (2026-11-26, llama.cpp 46f4da2), gate about 2x. The
/// per-slot gates are [`TOL_SLOT_FREE`].
const TOL_SLOT: f64 = 3.9e-1;

/// Free-running last-token `l_out` per slot, plain f32, each about 2x its
/// measured value (2026-11-26, llama.cpp 46f4da2). Measured, slot 0..47:
/// 6.80e-3 6.13e-3 6.41e-3 5.73e-3 4.63e-3 5.40e-3 5.37e-3 6.30e-2 4.56e-2
/// 3.91e-2 2.99e-2 2.89e-2 3.61e-2 1.75e-1 1.93e-1 1.42e-1 9.48e-2 5.22e-2
/// 5.90e-2 4.12e-2 2.90e-2 4.54e-2 3.45e-2 2.74e-2 2.95e-2 3.02e-2 2.91e-2
/// 2.74e-2 6.22e-2 9.01e-2 6.31e-2 6.96e-2 1.20e-1 1.21e-1 9.14e-2 6.06e-2
/// 4.27e-2 4.90e-2 5.46e-2 6.40e-2 6.33e-2 6.72e-2 1.47e-1 1.78e-1 1.38e-1
/// 1.19e-1 8.74e-2 6.66e-2. The steps at 7 and 13 are last-token router
/// flips (slot 7: ours picks expert 127, llama.cpp expert 6; slot 13: 73
/// against 90), not slot bugs: forced, both slots sit at the noise floor.
const TOL_SLOT_FREE: [f64; 48] = [
    1.4e-2, 1.3e-2, 1.3e-2, 1.2e-2, 9.3e-3, 1.1e-2, 1.1e-2, 1.3e-1, 9.2e-2, 7.9e-2, 6.0e-2, 5.8e-2,
    7.3e-2, 3.6e-1, 3.9e-1, 2.9e-1, 1.9e-1, 1.1e-1, 1.2e-1, 8.3e-2, 5.8e-2, 9.1e-2, 7.0e-2, 5.5e-2,
    5.9e-2, 6.1e-2, 5.9e-2, 5.5e-2, 1.3e-1, 1.9e-1, 1.3e-1, 1.4e-1, 2.5e-1, 2.5e-1, 1.9e-1, 1.3e-1,
    8.6e-2, 9.9e-2, 1.1e-1, 1.3e-1, 1.3e-1, 1.4e-1, 3.0e-1, 3.6e-1, 2.8e-1, 2.4e-1, 1.8e-1, 1.4e-1,
];

/// [`TOL_SLOT_FREE`] with `Emulate` all on, each about 2x measured
/// (2026-11-26, llama.cpp 46f4da2, ARM). Measured, slot 0..47: 1.58e-7
/// 2.69e-3 4.52e-3 4.02e-3 3.85e-3 4.22e-3 5.40e-3 6.28e-2 4.58e-2 3.99e-2
/// 2.97e-2 2.74e-2 2.35e-2 1.72e-1 1.90e-1 1.41e-1 9.34e-2 5.15e-2 3.21e-2
/// 2.36e-2 1.94e-2 3.50e-2 4.06e-2 2.62e-2 2.87e-2 3.11e-2 3.07e-2 2.88e-2
/// 6.22e-2 8.97e-2 5.91e-2 6.31e-2 1.15e-1 1.15e-1 8.16e-2 6.40e-2 3.48e-2
/// 6.56e-2 6.75e-2 7.21e-2 6.87e-2 9.16e-2 6.45e-2 6.52e-2 6.02e-2 5.40e-2
/// 4.74e-2 4.07e-2. Asserted on aarch64 only (slot 0's 3.2e-7 reproduces an
/// ARM build's `Q8_0` rounding; elsewhere they are printed).
const TOL_SLOT_FREE_EMULATED: [f64; 48] = [
    3.2e-7, 5.4e-3, 9.1e-3, 8.1e-3, 7.7e-3, 8.5e-3, 1.1e-2, 1.3e-1, 9.2e-2, 8.0e-2, 6.0e-2, 5.5e-2,
    4.8e-2, 3.5e-1, 3.8e-1, 2.9e-1, 1.9e-1, 1.1e-1, 6.5e-2, 4.8e-2, 3.9e-2, 7.1e-2, 8.2e-2, 5.3e-2,
    5.8e-2, 6.3e-2, 6.2e-2, 5.8e-2, 1.3e-1, 1.8e-1, 1.2e-1, 1.3e-1, 2.3e-1, 2.3e-1, 1.7e-1, 1.3e-1,
    7.0e-2, 1.4e-1, 1.4e-1, 1.5e-1, 1.4e-1, 1.9e-1, 1.3e-1, 1.4e-1, 1.3e-1, 1.1e-1, 9.5e-2, 8.2e-2,
];

/// Depth-forced (every slot fed llama.cpp's previous `l_out`), each slot's
/// `l_out` over all 16 tokens, plain f32, each about 2x measured (2026-11-26,
/// llama.cpp 46f4da2). Measured, slot 0..47: 6.79e-3 4.95e-3 4.03e-3 3.60e-3
/// 3.13e-3 3.15e-3 3.88e-3 1.27e-2 8.25e-3 4.31e-3 4.00e-3 3.65e-3 8.17e-3
/// 5.43e-3 4.58e-3 2.36e-2 4.94e-3 2.58e-3 6.51e-3 3.23e-3 3.76e-3 2.98e-3
/// 2.71e-3 1.60e-2 3.10e-3 2.97e-3 3.48e-3 3.08e-3 3.39e-3 2.96e-3 1.10e-2
/// 4.79e-3 4.07e-3 4.00e-3 4.21e-3 2.76e-3 3.21e-3 1.39e-2 3.11e-3 2.90e-3
/// 3.18e-3 2.98e-3 6.32e-3 4.08e-3 3.81e-3 4.58e-3 5.21e-3 1.66e-2. Every
/// value above 1e-2 is one token's router flip (slot 7 token 15, 15 t10,
/// 23 t6, 30 t0, 37 t2, 47 t8; that token alone is 2e-2 to 8e-2, every other
/// token of the slot stays at 3e-3 to 9e-3).
const TOL_SLOT_FORCED: [f64; 48] = [
    1.4e-2, 9.9e-3, 8.1e-3, 7.3e-3, 6.3e-3, 6.4e-3, 7.8e-3, 2.6e-2, 1.7e-2, 8.7e-3, 8.1e-3, 7.4e-3,
    1.7e-2, 1.1e-2, 9.2e-3, 4.8e-2, 9.9e-3, 5.2e-3, 1.4e-2, 6.5e-3, 7.6e-3, 6.0e-3, 5.5e-3, 3.2e-2,
    6.2e-3, 6.0e-3, 7.0e-3, 6.2e-3, 6.8e-3, 6.0e-3, 2.2e-2, 9.6e-3, 8.2e-3, 8.1e-3, 8.5e-3, 5.6e-3,
    6.5e-3, 2.8e-2, 6.3e-3, 5.8e-3, 6.4e-3, 6.0e-3, 1.3e-2, 8.2e-3, 7.7e-3, 9.2e-3, 1.1e-2, 3.4e-2,
];

/// [`TOL_SLOT_FORCED`] with `Emulate` all on, each about 2x measured
/// (2026-11-26, llama.cpp 46f4da2, ARM; asserted on aarch64 only). Measured,
/// slot 0..47: 1.98e-5 1.04e-3 4.10e-6 5.08e-4 1.14e-4 4.16e-4 1.03e-3
/// 7.01e-4 2.52e-4 9.04e-4 9.94e-4 1.22e-3 2.05e-3 6.82e-4 1.72e-3 3.69e-4
/// 8.64e-4 4.76e-4 1.06e-3 9.74e-4 1.25e-3 8.47e-4 3.00e-4 6.20e-4 7.81e-4
/// 2.15e-4 9.59e-4 1.14e-3 1.06e-3 6.66e-4 3.20e-3 6.33e-4 1.95e-3 9.55e-4
/// 1.60e-3 6.78e-4 7.51e-4 8.56e-4 6.30e-4 7.65e-4 1.09e-3 7.24e-4 2.70e-3
/// 1.65e-3 7.77e-4 1.49e-3 2.05e-3 8.46e-4. No router flip on any token.
/// Not bit-close: the median token is above 1e-4 in 30 slots and above
/// 1e-3 in 13 (3.3e-3 at slot 30). A `Q8_0` rounding seed at one token, like
/// Spec A's unexplained token-6 `ffn_out` residual at slot 0 (8.7e-5 there),
/// reaches every later token of the slot through K/V and the convs and is
/// re-rounded to `Q8_0` noise; only slots 0, 2, 4, 8, 12, 15 and 25 keep
/// the median token under 1e-5.
const TOL_SLOT_FORCED_EMULATED: [f64; 48] = [
    4.0e-5, 2.1e-3, 8.2e-6, 1.1e-3, 2.3e-4, 8.4e-4, 2.1e-3, 1.5e-3, 5.1e-4, 1.9e-3, 2.0e-3, 2.5e-3,
    4.2e-3, 1.4e-3, 3.5e-3, 7.4e-4, 1.8e-3, 9.6e-4, 2.2e-3, 2.0e-3, 2.5e-3, 1.7e-3, 6.0e-4, 1.3e-3,
    1.6e-3, 4.3e-4, 2.0e-3, 2.3e-3, 2.2e-3, 1.4e-3, 6.5e-3, 1.3e-3, 4.0e-3, 2.0e-3, 3.2e-3, 1.4e-3,
    1.6e-3, 1.8e-3, 1.3e-3, 1.6e-3, 2.2e-3, 1.5e-3, 5.4e-3, 3.4e-3, 1.6e-3, 3.0e-3, 4.2e-3, 1.7e-3,
];

/// `result_output` from the depth-forced run (the output mix, norm and head
/// fed llama.cpp's slot outputs), plain f32: measured 4.713e-3 (2026-11-26,
/// llama.cpp 46f4da2), gate about 2x.
const TOL_LOGITS_FORCED: f64 = 9.5e-3;

/// As [`TOL_LOGITS_FORCED`] with `Emulate` all on: measured 1.456e-7
/// (2026-11-26, llama.cpp 46f4da2, ARM; asserted on aarch64 only), gate
/// about 2x. The output mix, norm, `Q8_0` head and softcap are bit-close.
const TOL_LOGITS_FORCED_EMULATED: f64 = 3.0e-7;

/// Teacher-forced 64 greedy steps, the worst step's `rel_rms` over
/// llama.cpp's top 32 logits, plain f32: measured 9.822e-2 at step 19
/// (2026-11-26, llama.cpp 46f4da2), gate about 2x. The largest absolute
/// error on one of those logits is 1.80 (step 19), the median step's 0.34;
/// the worst error on a top-1/top-2 margin is 0.86 (step 60), the median
/// 0.070, and the near-tie margins are 0.076 to 0.084 (steps 49, 41, 50).
const TOL_TOP32: f64 = 2.0e-1;

/// As [`TOL_TOP32`] with `Emulate` all on: measured 6.468e-2 at step 36
/// (2026-11-26, llama.cpp 46f4da2), gate about 2x. Largest absolute top-32
/// error 1.02 (step 36), median step 0.22; worst margin error 0.43 (step
/// 26), median 0.060.
const TOL_TOP32_EMULATED: f64 = 1.3e-1;

const EMULATED: Emulate = Emulate {
    q8_activations: true,
    f16_attention: true,
};

const HIDDEN: usize = 2304;

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn open(var: &str) -> (GgufFile, Weights) {
    let p = PathBuf::from(std::env::var(var).unwrap_or_else(|_| panic!("set {var}")));
    let f = GgufFile::open(&p).unwrap();
    let w = Weights::new(f.header.clone()).unwrap();
    (f, w)
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold(
            (0, f32::NEG_INFINITY),
            |b, (i, x)| if *x > b.1 { (i, *x) } else { b },
        )
        .0
}

/// Slots in execution order: prelude 0..6, pass 0 core 6..18, passes 1
/// and 2 in slots 24..36 and 36..48, then the tail 18..24.
fn execution_order() -> Vec<usize> {
    (0..18).chain(24..48).chain(18..24).collect()
}

/// Checks `got[slot]` against `tol[slot]` for every slot, printing each in
/// execution order; asserts only when `strict`.
fn check_slots(what: &str, got: &[f64; 48], tol: &[f64; 48], strict: bool) {
    let mut over = Vec::new();
    for slot in execution_order() {
        let mark = if got[slot] > tol[slot] {
            over.push(slot);
            "  OVER"
        } else {
            ""
        };
        println!(
            "{what} slot {slot:2}: {:.3e} (gate {:.1e}){mark}",
            got[slot], tol[slot]
        );
    }
    if strict {
        assert!(over.is_empty(), "{what}: slots over their gate: {over:?}");
    }
}

/// Runs the prompt free-running with `emu`; prints every slot's last-token
/// `l_out` and the Q/K/V/R taps of slots 5 and 24 against llama.cpp. Returns
/// the per-slot errors and the `result_output` error.
fn prompt_check(emu: Emulate) -> ([f64; 48], f64) {
    let fx = Fixtures::load(&dir()).unwrap();
    let want = &fx.tensor("result_output").unwrap().data;
    let (f, w) = open("INKLING_MAINLINE_GGUF");
    let src = GgufSource::new(&f);
    let m = RefModel::new(&w.cfg, &src, emu).unwrap();
    let mut st = State::new(&w.cfg, 64).unwrap();
    let mut taps = Taps {
        trace_slots: vec![5, 24],
        ..Taps::default()
    };
    let got = m
        .forward(&mut st, &fx.tokens, Want::Last, Some(&mut taps))
        .unwrap()
        .remove(0);
    println!("--- {emu:?}");
    let mut errs = [0.0f64; 48];
    for (slot, e) in errs.iter_mut().enumerate() {
        let want_row: Vec<f32> = if slot == 0 {
            let l0 = &fx.tensor("l_out-0").unwrap().data;
            l0[l0.len() - HIDDEN..].to_vec()
        } else {
            fx.tensor(&format!("l_out-{slot}.last"))
                .unwrap()
                .data
                .clone()
        };
        *e = rel_rms(&taps.l_out_last[&slot], &want_row);
    }
    for (slot, name) in [
        (5, "Qcur-5.last"),
        (5, "Kcur-5.last"),
        (5, "Vcur-5.last"),
        (5, "Rcur-5.last"),
        (24, "Qcur-24.last"),
        (24, "Kcur-24.last"),
        (24, "Vcur-24.last"),
    ] {
        let tr = &taps.traces[&slot];
        let v = match &name[..1] {
            "Q" => &tr.qcur,
            "K" => &tr.kcur,
            "V" => &tr.vcur,
            _ => &tr.rcur,
        };
        let want_row = &fx.tensor(name).unwrap().data;
        let row = &v[v.len() - want_row.len()..];
        println!("{name}: {:.3e}", rel_rms(row, want_row));
    }
    let e = rel_rms(&got, want);
    println!(
        "result_output: {e:.3e}, argmax {} (llama.cpp 149879)",
        argmax(&got)
    );
    assert_eq!(argmax(&got), 149_879, "argmax must be \" of\"");
    (errs, e)
}

#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF"]
fn the_prompt_logits_match_result_output() {
    let (errs, e) = prompt_check(Emulate::default());
    check_slots("free", &errs, &TOL_SLOT_FREE, true);
    let worst = errs.iter().copied().fold(0.0, f64::max);
    assert!(worst <= TOL_SLOT, "worst slot l_out {worst:.3e}");
    assert!(e <= TOL_LOGITS, "result_output rel_rms {e:.3e}");
}

#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF"]
fn the_prompt_logits_match_result_output_with_cpu_roundings_emulated() {
    let (errs, e) = prompt_check(EMULATED);
    check_slots(
        "free emulated",
        &errs,
        &TOL_SLOT_FREE_EMULATED,
        cfg!(target_arch = "aarch64"),
    );
    assert!(e <= TOL_LOGITS_EMULATED, "{e:.3e}");
}

/// An expert id stored as an f32 in the topk fixture (0..256, exact).
fn expert_id(x: f32) -> usize {
    assert!(
        (0.0..256.0).contains(&x) && x.fract() == 0.0,
        "expert id {x}"
    );
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let id = x as usize;
    id
}

/// What the depth-forced run measured.
struct Forced {
    /// Per slot, `l_out` over all 16 tokens against llama.cpp's.
    slot: [f64; 48],
    /// Per slot and token, `rel_rms` of that token's 2304-wide `l_out` row.
    token: Vec<[f64; 16]>,
    /// `(slot, token)` where our routed experts differ as a set from
    /// llama.cpp's `ffn_moe_topk`.
    route_flips: Vec<(usize, usize)>,
    /// `result_output` from llama.cpp's slot outputs.
    logits: f64,
}

/// Teacher-forced across depth: every slot runs on llama.cpp's previous
/// `l_out` (all 16 tokens), so each slot's error is its own.
///
/// Needs `INKLING_DEPTH_FIXTURES` (the fixtures are not committed, see
/// LAYOUTS.md) and panics when it is unset, so a green run always means these
/// tests ran. Returns `None`, after a loud `SKIPPED:` line, only when
/// `INKLING_SKIP_DEPTH=1` asks for the skip explicitly.
fn depth_forced(emu: Emulate) -> Option<Forced> {
    let depth = std::env::var("INKLING_DEPTH_FIXTURES").ok();
    if depth.is_none() && std::env::var("INKLING_SKIP_DEPTH").is_ok_and(|v| v == "1") {
        eprintln!(
            "SKIPPED: depth-forced {emu:?} test did NOT run: INKLING_SKIP_DEPTH=1 and \
             INKLING_DEPTH_FIXTURES is unset"
        );
        return None;
    }
    let depth = depth.unwrap_or_else(|| {
        panic!(
            "set INKLING_DEPTH_FIXTURES to a directory written by `ORACLE_FULL_LOUT=1 \
             oracle_dump` (see LAYOUTS.md), or INKLING_SKIP_DEPTH=1 to skip these tests"
        )
    });
    let fx = Fixtures::load(&dir()).unwrap();
    let depth = PathBuf::from(depth);
    let dfx = Fixtures::load(&depth).unwrap();
    assert_eq!(dfx.llama_cpp_commit, fx.llama_cpp_commit);
    assert_eq!(dfx.tokens, fx.tokens);
    let (f, w) = open("INKLING_MAINLINE_GGUF");
    let src = GgufSource::new(&f);
    let m = RefModel::new(&w.cfg, &src, emu).unwrap();
    let mut st = State::new(&w.cfg, 64).unwrap();
    let llama: Vec<Vec<f32>> = (0..48)
        .map(|s| dfx.tensor(&format!("l_out-{s}")).unwrap().data.clone())
        .collect();
    let mut taps = Taps {
        trace_slots: (0..48).collect(),
        ..Taps::default()
    };
    for (s, l) in llama.iter().enumerate() {
        taps.force
            .insert(s, l.chunks(HIDDEN).map(<[f32]>::to_vec).collect());
    }
    let got = m
        .forward(&mut st, &fx.tokens, Want::Last, Some(&mut taps))
        .unwrap()
        .remove(0);
    println!("--- depth-forced {emu:?}");
    let mut out = Forced {
        slot: [0.0; 48],
        token: Vec::new(),
        route_flips: Vec::new(),
        logits: rel_rms(&got, &fx.tensor("result_output").unwrap().data),
    };
    for (s, llama_s) in llama.iter().enumerate() {
        let tr = &taps.traces[&s];
        out.slot[s] = rel_rms(&tr.l_out, llama_s);
        let mut row = [0.0f64; 16];
        for (t, r) in row.iter_mut().enumerate() {
            *r = rel_rms(
                &tr.l_out[t * HIDDEN..(t + 1) * HIDDEN],
                &llama_s[t * HIDDEN..(t + 1) * HIDDEN],
            );
        }
        out.token.push(row);
        let topk = &dfx.tensor(&format!("ffn_moe_topk-{s}")).unwrap().data;
        assert_eq!(topk.len(), 16 * 8, "slot {s}: ffn_moe_topk is 8 ids x 16");
        for t in 0..16 {
            let mut theirs: Vec<usize> = topk[t * 8..(t + 1) * 8]
                .iter()
                .map(|x| expert_id(*x))
                .collect();
            let mut ours: Vec<usize> = tr.routes[t].iter().map(|(e, _)| *e).collect();
            theirs.sort_unstable();
            ours.sort_unstable();
            if ours != theirs {
                out.route_flips.push((s, t));
            }
        }
    }
    println!(
        "result_output from llama.cpp's slot outputs: {:.3e}",
        out.logits
    );
    println!("router flips (slot, token): {:?}", out.route_flips);
    Some(out)
}

/// Above this a single token's depth-forced `l_out` is a router flip, not
/// noise: the plain non-flip tokens reach at most 1.31e-2 (slot 15; slot 12
/// 1.04e-2, every other slot under 1e-2), a flip is 2.3e-2 to 8.3e-2.
const FLIP_LEVEL: f64 = 1.5e-2;

/// The depth-forced plain run's router flips, measured 2026-11-26 against
/// llama.cpp 46f4da2: the `(slot, token)` pairs whose `l_out` is above
/// [`FLIP_LEVEL`] and, checked against llama.cpp's own `ffn_moe_topk`,
/// exactly the pairs where our routed expert set differs from llama.cpp's.
/// Token errors (`rel_rms`), in this order: 5.97e-2, 2.59e-2, 8.28e-2, 6.10e-2,
/// 2.34e-2, 4.78e-2, 6.34e-2.
const FLIPS_PLAIN: [(usize, usize); 7] = [
    (7, 15),
    (8, 4),
    (15, 10),
    (23, 6),
    (30, 0),
    (37, 2),
    (47, 8),
];

/// Per slot, the bound on every non-flip token's depth-forced `l_out`, plain
/// f32: about 2x the slot's measured worst non-flip token (2026-11-26,
/// llama.cpp 46f4da2), capped at [`FLIP_LEVEL`] (a non-flip token above that
/// already fails the flip-set check). Measured, slot 0..47: 8.94e-3 7.02e-3 5.04e-3 5.76e-3 5.62e-3 3.95e-3 5.02e-3 5.15e-3 6.58e-3 6.73e-3 4.93e-3 4.80e-3 1.04e-2 7.41e-3 5.73e-3 1.31e-2 6.53e-3 3.12e-3 9.25e-3 4.69e-3 5.93e-3 4.28e-3 3.22e-3 4.83e-3 3.90e-3 4.40e-3 4.56e-3 3.80e-3 4.21e-3 3.63e-3 8.50e-3 6.16e-3 5.17e-3 4.81e-3 4.77e-3 3.69e-3 3.91e-3 4.32e-3 4.03e-3 3.61e-3 4.21e-3 4.59e-3 7.43e-3 5.21e-3 5.07e-3 5.19e-3 5.81e-3 8.34e-3. Slots 12
/// and 15 (1.04e-2, 1.31e-2) sit close to the cap, so their gate is the
/// flip level itself, not 2x. The data are per token of the 16 each slot has;
/// the fixtures give every token's row, not only the last.
const TOL_TOKEN_FORCED: [f64; 48] = [
    1.5e-2, 1.5e-2, 1.1e-2, 1.2e-2, 1.2e-2, 7.9e-3, 1.1e-2, 1.1e-2, 1.4e-2, 1.4e-2, 9.9e-3, 9.7e-3,
    1.5e-2, 1.5e-2, 1.2e-2, 1.5e-2, 1.4e-2, 6.3e-3, 1.5e-2, 9.4e-3, 1.2e-2, 8.6e-3, 6.5e-3, 9.7e-3,
    7.8e-3, 8.8e-3, 9.2e-3, 7.7e-3, 8.5e-3, 7.3e-3, 1.5e-2, 1.3e-2, 1.1e-2, 9.7e-3, 9.6e-3, 7.4e-3,
    7.9e-3, 8.7e-3, 8.1e-3, 7.3e-3, 8.5e-3, 9.2e-3, 1.5e-2, 1.1e-2, 1.1e-2, 1.1e-2, 1.2e-2, 1.5e-2,
];

/// The per-token gates of the plain depth-forced run. The per-slot gates
/// alone would let a slot-wide error of up to 3x the noise floor through in
/// the flip slots, whose slot value is inflated by the flip token. So: the
/// tokens above [`FLIP_LEVEL`] must be exactly [`FLIPS_PLAIN`], those must
/// be exactly the tokens where the routed experts differ from llama.cpp's,
/// and every other token is held to its slot's own bound.
fn check_tokens(f: &Forced) {
    let mut above = Vec::new();
    let mut loose = Vec::new();
    for (s, row) in f.token.iter().enumerate() {
        let mut worst = 0.0f64;
        for (t, e) in row.iter().enumerate() {
            if *e > FLIP_LEVEL {
                above.push((s, t));
            } else {
                worst = worst.max(*e);
                if *e > TOL_TOKEN_FORCED[s] {
                    loose.push((s, t, *e));
                }
            }
        }
        println!(
            "forced slot {s:2}: worst non-flip token {worst:.3e} (gate {:.1e})",
            TOL_TOKEN_FORCED[s]
        );
    }
    assert_eq!(
        above,
        FLIPS_PLAIN.to_vec(),
        "tokens above {FLIP_LEVEL:e} are not exactly the documented router flips: a new one \
         is a possible bug"
    );
    assert_eq!(
        f.route_flips,
        FLIPS_PLAIN.to_vec(),
        "the (slot, token) pairs whose routed experts differ from llama.cpp's ffn_moe_topk"
    );
    assert!(
        loose.is_empty(),
        "non-flip tokens over their slot bound: {loose:?}"
    );
}

#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF and INKLING_DEPTH_FIXTURES"]
fn every_slot_matches_llama_cpp_on_its_own_inputs() {
    let Some(f) = depth_forced(Emulate::default()) else {
        return;
    };
    check_slots("forced", &f.slot, &TOL_SLOT_FORCED, true);
    check_tokens(&f);
    assert!(
        f.logits <= TOL_LOGITS_FORCED,
        "result_output {:.3e}",
        f.logits
    );
}

#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF and INKLING_DEPTH_FIXTURES"]
fn every_slot_matches_llama_cpp_on_its_own_inputs_with_cpu_roundings_emulated() {
    let Some(f) = depth_forced(EMULATED) else {
        return;
    };
    let arm = cfg!(target_arch = "aarch64");
    check_slots("forced emulated", &f.slot, &TOL_SLOT_FORCED_EMULATED, arm);
    if arm {
        assert!(
            f.logits <= TOL_LOGITS_FORCED_EMULATED,
            "result_output {:.3e}",
            f.logits
        );
        assert!(
            f.route_flips.is_empty(),
            "emulated depth-forced routing matched llama.cpp on every token (measured)"
        );
    }
}

/// Teacher-forced: one prefill of the prompt plus the first 63 generated
/// tokens (the scalar model is row-independent, so this equals llama.cpp's
/// prefill-then-decode position by position); the argmax at every position
/// from the last prompt token on must be llama.cpp's next token, and the
/// logits of its top 32 must agree. Returns the worst top-32 `rel_rms` and
/// the steps whose argmax differs, and every step's argmax.
fn teacher_forced(emu: Emulate) -> (f64, Vec<usize>, Vec<usize>) {
    let gen_ = Generated::load(&dir().join("generate.json")).unwrap();
    assert_eq!(gen_.steps.len(), 64, "64 greedy steps");
    assert_eq!(gen_.generated.len(), 64, "64 generated tokens");
    for (s, step) in gen_.steps.iter().enumerate() {
        assert_eq!(
            i32::try_from(step.top[0].0).unwrap(),
            gen_.generated[s],
            "step {s}: the generated token is the top logit"
        );
    }
    let manifest = Fixtures::load(&dir()).unwrap();
    assert_eq!(
        gen_.llama_cpp_commit, manifest.llama_cpp_commit,
        "generate.json and manifest.json come from the same llama.cpp commit"
    );
    let all = {
        let (file, w) = open("INKLING_MAINLINE_GGUF");
        let src = GgufSource::new(&file);
        let model = RefModel::new(&w.cfg, &src, emu).unwrap();
        let mut toks = gen_.prompt_tokens.clone();
        toks.extend(&gen_.generated[..gen_.generated.len() - 1]);
        let mut st = State::new(&w.cfg, 128).unwrap();
        model.forward(&mut st, &toks, Want::All, None).unwrap()
    };
    let p0 = gen_.prompt_tokens.len() - 1;
    println!("--- {emu:?}");
    let mut worst = 0.0f64;
    let mut misses = Vec::new();
    let mut picks = Vec::new();
    for (s, step) in gen_.steps.iter().enumerate() {
        let l = &all[p0 + s];
        let ours: Vec<f32> = step.top.iter().map(|(id, _)| l[*id]).collect();
        let theirs: Vec<f32> = step.top.iter().map(|(_, v)| *v).collect();
        let e = rel_rms(&ours, &theirs);
        let max_abs = ours
            .iter()
            .zip(&theirs)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let our_margin = ours[0] - ours[1];
        worst = worst.max(e);
        let a = argmax(l);
        picks.push(a);
        let ok = i32::try_from(a).unwrap() == gen_.generated[s];
        println!(
            "step {s:2}: argmax {a:6} want {:6} margin {:.4} ours {our_margin:.4} top32 rel {e:.3e} max_abs {max_abs:.3e}{}",
            gen_.generated[s],
            step.margin,
            if ok { "" } else { "  MISMATCH" }
        );
        if !ok {
            misses.push(s);
        }
    }
    println!("worst top-32 rel_rms {worst:.3e}, mismatched steps {misses:?}");
    (worst, misses, picks)
}

/// THE RUNG-2 GATE: the plain f32 path must match llama.cpp's 64 greedy
/// tokens exactly, at every step including 41, 49 and 50, and nothing here
/// may be loosened.
///
/// Fragility, recorded so nobody mistakes this for a robust bound: it passes
/// 64/64, but at the three near-ties (steps 41, 49 and 50; llama.cpp margins
/// 0.0807, 0.0764 and 0.0841) our own margin shrinks to 0.0253, 0.0270 and
/// 0.0288 while our top-32 logits there are off by 0.230, 0.205 and 0.468
/// (`max_abs`). The pass is a measured fact about this model, prompt and
/// implementation (2026-11-26, llama.cpp 46f4da2), not a bound. Metal
/// (Task 15 onward) is held to the same exact-token rule against the scalar
/// path; a flip there is reported, never absorbed by loosening.
#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF"]
fn sixty_four_greedy_tokens_match_teacher_forced() {
    let (worst, misses, _) = teacher_forced(Emulate::default());
    assert_eq!(
        misses,
        Vec::<usize>::new(),
        "greedy tokens must match exactly"
    );
    assert!(worst <= TOL_TOP32, "worst top-32 rel_rms {worst:.3e}");
}

/// A RECORDED MEASUREMENT, NOT A GATE (decided by the project owner). The
/// plain test above is the rung-2 gate. This one runs the emulated
/// (Q8_0-activation) teacher-forced path and pins what was observed, so a
/// change in that behaviour is noticed and re-examined rather than ignored:
/// 63 of 64 steps match; step 41 picks 156316 where llama.cpp picks 220
/// (llama.cpp margin 0.0807, ours -0.0147, top-32 `max_abs` 0.108). Step 0's
/// argmax is 149879. It is not a gate because the emulation is bit-close
/// only at slot 0 (1.6e-7; 2.7e-3 by slot 1, indistinguishable from plain
/// f32 from slot 6 on), so it does not make the token check safer; here it
/// is the path that flipped. Measured 2026-11-26 against llama.cpp 46f4da2
/// (aarch64). If this assertion starts failing, re-examine, do not just
/// update the numbers.
#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF"]
fn sixty_four_greedy_tokens_emulated_recorded_measurement() {
    let gen_ = Generated::load(&dir().join("generate.json")).unwrap();
    let (worst, misses, picks) = teacher_forced(EMULATED);
    println!("RECORDED MEASUREMENT (not a gate): emulated flips at steps {misses:?}");
    assert_eq!(gen_.generated[41], 220, "llama.cpp picks 220 there");
    if cfg!(target_arch = "aarch64") {
        assert_eq!(picks[0], 149_879, "step 0 argmax");
        assert_eq!(misses, vec![41], "exactly one flip, at step 41");
        assert_eq!(picks[41], 156_316, "the flip picks 156316");
        assert!(
            worst <= TOL_TOP32_EMULATED,
            "worst top-32 rel_rms {worst:.3e}"
        );
    } else {
        // The emulated numbers reproduce an ARM build's Q8_0 rounding.
        println!(
            "not aarch64, not asserted: step 0 {}, misses {misses:?}, step 41 picks {}, worst {worst:.3e}",
            picks[0], picks[41]
        );
    }
}

/// Gate 1 of the unsloth derivation: every message query and every control
/// tensor of the unsloth file equals the mainline file's bit for bit (both
/// are F32 copies of the same BF16 checkpoint values). Each mainline query
/// column must also match exactly one of the 48 unsloth global columns, and
/// the four queries of a layer must be distinct and non-zero, so the bit
/// match pins the mapping instead of passing on repeated columns.
#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF and INKLING_UNSLOTH_GGUF"]
fn unsloth_loop_tensors_equal_mainline_bit_for_bit() {
    use inkling_engine::layout::{Ctrl, Global, LoopPart, global_name, loop_ctrl_name};
    use inkling_engine::loops::message_queries;
    use inkling_engine::reflayer0::WeightSource;
    let (fm, wm) = open("INKLING_MAINLINE_GGUF");
    let (fu, wu) = open("INKLING_UNSLOTH_GGUF");
    let (sm, su) = (GgufSource::new(&fm), GgufSource::new(&fu));
    let hidden = wu.cfg.hidden;
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let globals: Vec<Vec<u32>> = [Global::LoopResQuery, Global::LoopKvResQuery]
        .iter()
        .flat_map(|g| {
            let v = su.f32s(global_name(*g)).unwrap();
            v.chunks(hidden).map(bits).collect::<Vec<_>>()
        })
        .collect();
    let mut controls = 0usize;
    for ip in wm.cfg.loop_start..wm.cfg.loop_end {
        let a = message_queries(&wm.cfg, &sm, ip).unwrap();
        let b = message_queries(&wu.cfg, &su, ip).unwrap();
        for (i, x) in a.iter().enumerate() {
            assert!(x.iter().any(|v| *v != 0.0), "layer {ip} query {i} is zero");
            for y in &a[i + 1..] {
                assert_ne!(bits(x), bits(y), "layer {ip}: two equal queries");
            }
            let hits = globals.iter().filter(|g| **g == bits(x)).count();
            assert_eq!(hits, 1, "layer {ip} query {i}: unsloth columns matching");
        }
        for ctrl in Ctrl::ALL {
            assert_eq!(
                bits(&a[ctrl.index()]),
                bits(&b[ctrl.index()]),
                "layer {ip} {ctrl:?} query"
            );
            for part in LoopPart::ALL {
                let x = sm
                    .f32s(&loop_ctrl_name(wm.cfg.layout, ip, ctrl, part))
                    .unwrap();
                let y = su
                    .f32s(&loop_ctrl_name(wu.cfg.layout, ip, ctrl, part))
                    .unwrap();
                assert_eq!(bits(&x), bits(&y), "layer {ip} {ctrl:?} {part:?}");
                controls += 1;
            }
        }
    }
    println!(
        "{} layers: 4 queries each and {controls} control tensors equal bit for bit",
        wm.cfg.loop_end - wm.cfg.loop_start
    );
}

/// `v` as `[hidden, n]` columns, reordered so output column `j` is input
/// column `from(j)`.
fn permute_columns(v: &[f32], hidden: usize, from: impl Fn(usize) -> usize) -> Vec<f32> {
    let n = v.len() / hidden;
    (0..n)
        .flat_map(|j| {
            let s = from(j);
            v[s * hidden..(s + 1) * hidden].iter().copied()
        })
        .collect()
}

#[test]
fn permute_columns_moves_whole_columns() {
    let v: Vec<f32> = (0..8u8).map(f32::from).collect(); // 4 columns of 2
    assert_eq!(
        permute_columns(&v, 2, |j| j ^ 1),
        [2.0, 3.0, 0.0, 1.0, 6.0, 7.0, 4.0, 5.0]
    );
    assert_eq!(
        permute_columns(&v, 2, |j| (j + 2) % 4),
        [4.0, 5.0, 6.0, 7.0, 0.0, 1.0, 2.0, 3.0]
    );
}

/// A wrong derivation of the unsloth message queries, for the
/// discrimination check.
#[derive(Clone, Copy, Debug)]
enum WrongMapping {
    /// K and V swapped (`loop_kv_res_query` columns `2c` and `2c+1`).
    SwapKv,
    /// Q and FFN swapped (`loop_res_query` columns `2c` and `2c+1`).
    SwapQFfn,
    /// Off by one core layer: layer `c` reads layer `c+1`'s columns (the last
    /// wraps to the first), in both globals.
    ShiftLayer,
}

/// The unsloth source with its two query globals reordered by a
/// [`WrongMapping`]; every other tensor passes through.
struct Remapped<'a> {
    src: &'a GgufSource<'a>,
    wrong: WrongMapping,
    hidden: usize,
}

impl inkling_engine::reflayer0::WeightSource for Remapped<'_> {
    fn rows(&self, n: &str, r: std::ops::Range<usize>) -> inkling_engine::Result<Vec<f32>> {
        self.src.rows(n, r)
    }
    fn f32s(&self, n: &str) -> inkling_engine::Result<Vec<f32>> {
        use inkling_engine::layout::{Global, global_name};
        let v = self.src.f32s(n)?;
        let res = n == global_name(Global::LoopResQuery);
        let kv = n == global_name(Global::LoopKvResQuery);
        let cols = v.len() / self.hidden;
        Ok(match self.wrong {
            WrongMapping::SwapKv if kv => permute_columns(&v, self.hidden, |j| j ^ 1),
            WrongMapping::SwapQFfn if res => permute_columns(&v, self.hidden, |j| j ^ 1),
            WrongMapping::ShiftLayer if res || kv => {
                permute_columns(&v, self.hidden, |j| (j + 2) % cols)
            }
            _ => v,
        })
    }
    fn expert_matmul(&self, p: &str, e: usize, x: &[f32]) -> inkling_engine::Result<Vec<f32>> {
        self.src.expert_matmul(p, e, x)
    }
    fn expert_matmul_many(
        &self,
        p: &str,
        e: usize,
        xs: &[Vec<f32>],
    ) -> inkling_engine::Result<Vec<Vec<f32>>> {
        self.src.expert_matmul_many(p, e, xs)
    }
    fn ggml_type(&self, n: &str) -> Option<u32> {
        self.src.ggml_type(n)
    }
    fn has(&self, n: &str) -> bool {
        self.src.has(n)
    }
}

/// Per prompt position, the bound on the unsloth logits' `rel_rms` against
/// the mainline file's, both through the plain f32 scalar pass with the
/// derived mapping: about 2x measured (2026-11-26). Measured, position
/// 0..15: 2.602e-3 8.863e-3 5.251e-3 6.039e-3 1.063e-2 4.790e-3 2.921e-2
/// 1.596e-2 3.090e-2 1.168e-2 2.457e-2 2.031e-2 2.746e-2 2.840e-2 5.958e-2
/// 3.181e-2; argmax equal on all 16. Quantization noise (BF16 dense and
/// NVFP4 experts against `Q8_0`): mainline alone is 2.98e-2 from llama.cpp
/// at the last position, and the unsloth file 2.64e-2.
const UNSLOTH_LOGITS_TOL: [f64; 16] = [
    5.3e-3, 1.8e-2, 1.1e-2, 1.3e-2, 2.2e-2, 9.6e-3, 5.9e-2, 3.2e-2, 6.2e-2, 2.4e-2, 5.0e-2, 4.1e-2,
    5.5e-2, 5.7e-2, 1.2e-1, 6.4e-2,
];

/// The early prompt positions, the only ones where a wrong mapping is told
/// apart. From position 6 on the right mapping's own error is dominated by
/// router near-tie flips (1.2e-2 to 6.0e-2), which hide a wrong mapping (the
/// K/V swap measured 0.96x the right mapping at position 6, 1.37x at the
/// last). This is NOT a general bound on how far a wrong mapping lands: the
/// proof of the mapping is the bit-exact column test above, and these logits
/// gates are consistency checks.
const EARLY: std::ops::RangeInclusive<usize> = 0..=5;

/// One `rel_rms` over the logits of positions [`EARLY`] concatenated (all
/// six rows, one statistic), unsloth against mainline: the bound the right
/// mapping must stay under and every [`WrongMapping`] must exceed by at
/// least [`EARLY_MARGIN`]. Measured (2026-11-26): right mapping 6.171e-3,
/// gate about 2x; K/V swapped 3.113e-2 (2.49x the gate), Q/FFN swapped
/// 3.433e-2 (2.75x), shifted one layer 3.226e-2 (2.58x).
///
/// Chosen after seeing the per-position data, so reviewers can judge it:
/// per position the wrong mappings overlap the right one's 2x bounds (Q/FFN
/// swapped at position 1, 0.85x; shifted one layer at position 0, 0.84x),
/// so no single position separates all of them, and the aggregate over the
/// early positions was picked instead. Measured per position 0..=5
/// (2026-11-26), `rel_rms` against mainline:
/// right 2.602e-3 8.863e-3 5.251e-3 6.039e-3 1.063e-2 4.790e-3;
/// K/V swapped 1.819e-2 3.461e-2 1.665e-2 2.281e-2 5.144e-2 4.413e-2;
/// Q/FFN swapped 8.198e-3 1.534e-2 1.466e-2 2.546e-2 7.891e-2 4.251e-2;
/// shifted one layer 4.474e-3 3.041e-2 2.575e-2 2.615e-2 5.517e-2 4.687e-2.
const UNSLOTH_EARLY_TOL: f64 = 1.25e-2;

/// How far above [`UNSLOTH_EARLY_TOL`] every wrong mapping must land.
const EARLY_MARGIN: f64 = 1.5;

/// The rows `EARLY` of `rows`, concatenated.
fn early_rows(rows: &[Vec<f32>]) -> Vec<f32> {
    rows[EARLY].concat()
}

/// The unsloth logits against mainline's: (A) agreement on every position
/// with the derived mapping (per-position bound and argmax), and (B) over
/// the early positions only, as one statistic, every [`WrongMapping`] lands
/// at least [`EARLY_MARGIN`] times above the bound the right mapping meets.
/// (B) is a consistency check limited to the early positions (see
/// [`EARLY`]); the column test is the proof of the mapping.
#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF and INKLING_UNSLOTH_GGUF"]
fn unsloth_logits_agree_with_mainline() {
    let fx = Fixtures::load(&dir()).unwrap();
    let (fm, wm) = open("INKLING_MAINLINE_GGUF");
    let (fu, wu) = open("INKLING_UNSLOTH_GGUF");
    let (sm, su) = (GgufSource::new(&fm), GgufSource::new(&fu));
    let run = |cfg: &inkling_engine::InklingConfig,
               src: &dyn inkling_engine::reflayer0::WeightSource| {
        let m = RefModel::new(cfg, src, Emulate::default()).unwrap();
        let mut st = State::new(cfg, 64).unwrap();
        m.forward(&mut st, &fx.tokens, Want::All, None).unwrap()
    };
    // Per position: rel_rms against mainline and whether the argmax agrees.
    let compare = |what: &str, got: &[Vec<f32>], want: &[Vec<f32>]| -> Vec<(f64, bool)> {
        assert_eq!(got.len(), UNSLOTH_LOGITS_TOL.len(), "16 prompt positions");
        let out: Vec<(f64, bool)> = got
            .iter()
            .zip(want)
            .map(|(g, w)| (rel_rms(g, w), argmax(g) == argmax(w)))
            .collect();
        for (t, (e, same)) in out.iter().enumerate() {
            println!(
                "{what} position {t:2}: rel_rms {e:.3e} ({:.2}x the bound {:.1e}){}",
                e / UNSLOTH_LOGITS_TOL[t],
                UNSLOTH_LOGITS_TOL[t],
                if *same { "" } else { "  ARGMAX DIFFERS" }
            );
        }
        out
    };
    let a = run(&wm.cfg, &sm);
    let early_a = early_rows(&a);
    let b = run(&wu.cfg, &su);
    let right = compare("unsloth", &b, &a);
    let oracle = &fx.tensor("result_output").unwrap().data;
    let (lb, la) = (b.last().unwrap(), a.last().unwrap());
    println!(
        "last position: unsloth vs mainline {:.3e}, unsloth vs llama.cpp {:.3e}, argmax {} / {}",
        rel_rms(lb, la),
        rel_rms(lb, oracle),
        argmax(lb),
        argmax(la)
    );
    let e_right = rel_rms(&early_rows(&b), &early_a);
    println!(
        "unsloth positions 0..=5 aggregate: {e_right:.3e} ({:.2}x the bound {UNSLOTH_EARLY_TOL:.1e})",
        e_right / UNSLOTH_EARLY_TOL
    );
    let mut fails = Vec::new();
    for (t, (e, same)) in right.iter().enumerate() {
        if !same {
            fails.push(format!("unsloth position {t}: argmax differs"));
        }
        if *e > UNSLOTH_LOGITS_TOL[t] {
            fails.push(format!("unsloth position {t}: {e:.3e} over its bound"));
        }
    }
    if e_right > UNSLOTH_EARLY_TOL {
        fails.push(format!(
            "unsloth positions 0..=5: {e_right:.3e} over the bound"
        ));
    }
    let core = wu.cfg.loop_end - wu.cfg.loop_start;
    assert_eq!(2 * core, 24, "two columns per core layer");
    for wrong in [
        WrongMapping::SwapKv,
        WrongMapping::SwapQFfn,
        WrongMapping::ShiftLayer,
    ] {
        let src = Remapped {
            src: &su,
            wrong,
            hidden: wu.cfg.hidden,
        };
        let c = run(&wu.cfg, &src);
        compare(&format!("{wrong:?}"), &c, &a);
        let ew = rel_rms(&early_rows(&c), &early_a);
        println!(
            "{wrong:?} positions 0..=5 aggregate: {ew:.3e}, {:.2}x the bound, {:.2}x the right mapping",
            ew / UNSLOTH_EARLY_TOL,
            ew / e_right
        );
        if ew < EARLY_MARGIN * UNSLOTH_EARLY_TOL {
            fails.push(format!(
                "{wrong:?} positions 0..=5: {ew:.3e} is under {EARLY_MARGIN}x the bound, not \
                 rejected with margin"
            ));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// Rung 2, incrementally: prefill the prompt, then 63 single-token decode
/// steps feeding our own argmax; the 64 tokens must be llama.cpp's. The
/// scalar pass is chunk-invariant bit for bit, so every step's logits must
/// also equal the teacher-forced run's exactly; a difference is a session
/// bug, not numerics.
#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF; about 5 minutes in release"]
fn sixty_four_greedy_tokens_match_incrementally() {
    use inkling_engine::session::{RefBackend, Session};
    let gen_ = Generated::load(&dir().join("generate.json")).unwrap();
    let (file, w) = open("INKLING_MAINLINE_GGUF");
    let src = GgufSource::new(&file);
    let forced = {
        let model = RefModel::new(&w.cfg, &src, Emulate::default()).unwrap();
        let mut toks = gen_.prompt_tokens.clone();
        toks.extend(&gen_.generated[..gen_.generated.len() - 1]);
        let mut st = State::new(&w.cfg, 128).unwrap();
        model.forward(&mut st, &toks, Want::All, None).unwrap()
    };
    let p0 = gen_.prompt_tokens.len() - 1;
    let model = RefModel::new(&w.cfg, &src, Emulate::default()).unwrap();
    let mut sess = Session::new(RefBackend::new(model, 128).unwrap()).unwrap();
    let mut logits = sess.prefill(&gen_.prompt_tokens).unwrap().to_vec();
    let mut worst = 0.0f64;
    let last = gen_.steps.len() - 1;
    for (i, (step, want)) in gen_.steps.iter().zip(&gen_.generated).enumerate() {
        let same = logits
            .iter()
            .zip(&forced[p0 + i])
            .all(|(x, y)| x.to_bits() == y.to_bits());
        assert!(
            same,
            "step {i}: incremental logits differ from teacher-forced"
        );
        let ours: Vec<f32> = want_ids(step).iter().map(|id| logits[*id]).collect();
        let theirs: Vec<f32> = step.top.iter().map(|(_, v)| *v).collect();
        worst = worst.max(rel_rms(&ours, &theirs));
        let pick = i32::try_from(argmax(&logits)).unwrap();
        assert_eq!(
            pick, *want,
            "greedy token mismatch (margin {:.4})",
            step.margin
        );
        if i < last {
            logits = sess.decode_step(pick).unwrap().to_vec();
        }
    }
    println!(
        "incremental worst top-32 rel_rms {worst:.3e}, checkpoints {:?}",
        sess.checkpoint_positions()
    );
    assert!(worst <= TOL_TOP32, "{worst:.3e}");
}

fn want_ids(step: &inkling_engine::fixture::GenStep) -> Vec<usize> {
    step.top.iter().map(|(id, _)| *id).collect()
}
