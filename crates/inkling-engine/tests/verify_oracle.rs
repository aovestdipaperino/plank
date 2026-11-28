//! `Session::verify` against sequential `decode_step` on the real files.
//! Ignored: needs `INKLING_MAINLINE_GGUF` / `INKLING_UNSLOTH_GGUF` and a
//! Metal device (prints SKIPPED without one). Spec C's promise of output
//! identical to plain decoding rests on this gate.
//! `crates/inkling-engine/tools/spec_d_gates.sh <label> verify`

#![cfg(all(feature = "candle", target_os = "macos"))]

use std::path::{Path, PathBuf};

use inkling_engine::fixture::{Generated, rel_rms};
use inkling_engine::metalbackend::MetalBackend;
use inkling_engine::{InklingModel, Session};

// New real-file gates for a new comparison (verify and its prefill replay
// against sequential graph steps), accepted as such; every real-file constant
// that predates Spec D is unchanged, and each value here sits at about 2x its
// measured figure (LAYOUTS.md "Tolerances Spec D introduced").
// Measured over three runs (M5 Max, 2026-11-28; 20 blocks of 1..=8 tokens,
// positions 16..77, ending on and crossing 64): verify against sequential
// decode. Mainline bit-identical in all three (exact comparison). Unsloth
// worst 5.401e-7 (4.293e-7 on the first run's 6 blocks); the grouped NVFP4
// experts differ from the per-slot ones within 3.3e-7 per kernel. Set at ~2x.
const TOL_VERIFY_MAINLINE: f64 = 0.0;
const TOL_VERIFY_UNSLOTH: f64 = 1.1e-6;
// verify, truncate(27) (a replay through the prefill), then 8 decode steps
// against the sequential run: worst 9.697e-7 mainline, 9.500e-7 unsloth in
// all three runs. Set at ~2x. The mainline figure is above the old
// `TOL_TRUNCATE_MAINLINE` (8.0e-7) because this compares a different path (a
// replay against graph steps), so Spec C's rollback may drift up to about
// 2.5x that gate and still pass.
const TOL_VERIFY_TRUNCATE_MAINLINE: f64 = 2.0e-6;
const TOL_VERIFY_TRUNCATE_UNSLOTH: f64 = 1.9e-6;

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn model(var: &str) -> InklingModel {
    let p = PathBuf::from(std::env::var(var).unwrap_or_else(|_| panic!("set {var}")));
    InklingModel::open(&p).unwrap()
}

fn metal() -> bool {
    if candle_core::Device::new_metal(0).is_ok() {
        true
    } else {
        println!("SKIPPED: no Metal device");
        false
    }
}

/// The verify gates are f32-cache gates (the f16 set is the decode set's
/// token gates only), so a run with `INKLING_KV_F16=1` set fails here
/// instead of measuring an f16 cache against f32 tolerances.
fn check_kv(b: &MetalBackend<'_>) {
    use inkling_engine::prefill::KvType;
    assert_eq!(
        b.state().kv,
        KvType::F32,
        "the verify gates need the f32 K/V cache; unset INKLING_KV_F16"
    );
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

/// Brings a fresh session to `start` the way the sequential run got there:
/// the prompt (`seq[..p]`) through the prefill, then one decode step per
/// token.
fn reach(s: &mut Session<MetalBackend<'_>>, seq: &[i32], p: usize, start: usize) {
    s.prefill(&seq[..p]).unwrap();
    for t in &seq[p..start] {
        s.decode_step(*t).unwrap();
    }
}

/// The oracle prompt (16 tokens) and its 64 greedy tokens: prefill the
/// prompt, then decode every later token one step at a time, keeping each
/// step's logits (position 16 + i at index i). Then, for each (start, k),
/// a fresh session reaches `start` the same way and verifies `k` tokens;
/// each row must match the sequential step within `tol` with the same
/// argmax. Finally a verify of 8 is truncated inside its block and must
/// continue like the sequential run.
#[expect(
    clippy::many_single_char_names,
    reason = "the file's other tests' names"
)]
fn verify_gate(var: &str, tol: f64, tol_truncate: f64) {
    let g = Generated::load(&dir().join("generate.json")).unwrap();
    let mut seq = g.prompt_tokens.clone();
    seq.extend(&g.generated);
    let p = g.prompt_tokens.len();
    let m = model(var);
    let mut base = m.session(128).unwrap();
    check_kv(base.backend());
    base.prefill(&seq[..p]).unwrap();
    let mut want: Vec<Vec<f32>> = Vec::new();
    let mut want_routes = Vec::new();
    for t in &seq[p..] {
        want.push(base.decode_step(*t).unwrap().to_vec());
        want_routes.push(base.backend().graph().last_routes().unwrap());
    }
    // routed experts of each block's last token against the sequential
    // step's: reported, not gated (the logits and argmax are)
    let (mut route_cells, mut route_diffs) = (0usize, 0usize);
    let mut worst = (0f64, 0usize, 0usize);
    let mut exact = true;
    // block sizes 1..=8 from the prompt's end and mid-run, blocks ending on
    // 64 and crossing it
    let cases = [
        (p, 1usize),
        (p, 2),
        (17, 3),
        (20, 4),
        (21, 5),
        (30, 6),
        (40, 7),
        (24, 8),
        (48, 8),
        (56, 8),
        (57, 7),
        (58, 6),
        (59, 5),
        (60, 8),
        (61, 3),
        (62, 2),
        (63, 4),
        (63, 8),
        (64, 8),
        (70, 8),
    ];
    for (start, k) in cases {
        let mut s = m.session(128).unwrap();
        reach(&mut s, &seq, p, start);
        let got = s.verify(&seq[start..start + k]).unwrap();
        let r = s.backend().graph().last_routes().unwrap();
        route_cells += r.len();
        route_diffs += r
            .iter()
            .zip(&want_routes[start + k - 1 - p])
            .filter(|(a, b)| a.ids != b.ids)
            .count();
        for (i, row) in got.iter().enumerate() {
            let w = &want[start + i - p];
            let e = rel_rms(row, w);
            exact &= row.iter().zip(w).all(|(a, b)| a.to_bits() == b.to_bits());
            if e > worst.0 {
                worst = (e, start, i);
            }
            assert_eq!(
                argmax(row),
                argmax(w),
                "{var}: verify at {start} of {k}, token {i}"
            );
        }
    }
    println!(
        "{var}: verify vs sequential decode, worst {:.3e} (block at {}, token {}), bit-identical: {exact}",
        worst.0, worst.1, worst.2
    );
    println!(
        "{var}: verify router picks vs sequential (last token of {} blocks): {route_diffs} of {route_cells} slots differ",
        cases.len()
    );
    if tol == 0.0 {
        assert!(exact, "{var}: verify must be bit-identical");
    } else {
        assert!(worst.0 <= tol, "{var}: {:.3e}", worst.0);
    }
    // accept 3 of 8 at 24: truncate(27) restores 0 and replays 27 tokens
    let mut s = m.session(128).unwrap();
    reach(&mut s, &seq, p, 24);
    s.verify(&seq[24..32]).unwrap();
    s.truncate(27).unwrap();
    let mut tw = rel_rms(s.logits().unwrap(), &want[26 - p]);
    assert_eq!(
        argmax(s.logits().unwrap()),
        argmax(&want[26 - p]),
        "{var}: logits after truncate(27)"
    );
    for (i, t) in seq[27..35].iter().enumerate() {
        let row = s.decode_step(*t).unwrap().to_vec();
        tw = tw.max(rel_rms(&row, &want[27 + i - p]));
        assert_eq!(
            argmax(&row),
            argmax(&want[27 + i - p]),
            "{var}: decode after truncate, position {}",
            27 + i
        );
    }
    println!("{var}: verify, truncate(27), 8 steps vs sequential: worst {tw:.3e}");
    assert!(tw <= tol_truncate, "{var}: truncate {tw:.3e}");
}

#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF and a Metal device"]
fn mainline_verify_equals_sequential_decode() {
    if !metal() {
        return;
    }
    verify_gate(
        "INKLING_MAINLINE_GGUF",
        TOL_VERIFY_MAINLINE,
        TOL_VERIFY_TRUNCATE_MAINLINE,
    );
}

#[test]
#[ignore = "needs INKLING_UNSLOTH_GGUF and a Metal device"]
fn unsloth_verify_equals_sequential_decode() {
    if !metal() {
        return;
    }
    verify_gate(
        "INKLING_UNSLOTH_GGUF",
        TOL_VERIFY_UNSLOTH,
        TOL_VERIFY_TRUNCATE_UNSLOTH,
    );
}
