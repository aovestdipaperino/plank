// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Session payload parity with the C. Needs the GGUF the fixtures were
//! recorded from (`DS4_RUST_GGUF`, else `~/.plank/ds41.gguf`); without it the
//! test passes with a message, like `logits_parity.rs`.
//!
//! The fixtures (`record_session_oracle` in `local-inference-engine`) are
//! the C's V4.1 payloads after 4 and 5 tokens of `logits_oracle.json` case 2
//! and the C's logits for the token after each. Everything runs in one test
//! so the 14 GiB weight cache is opened once.
//!
//! * The C payloads restore and re-serialise byte for byte, and their logits
//!   field is bit-identical to the logits `logits_oracle.json` recorded for
//!   the same positions.
//! * Restored from a C payload, the Rust decodes the next token to the C's
//!   logits: the argmax, and with the routing pinned to the C's experts every
//!   one of the C's top-64 logits within [`TOLERANCE`] (M2f's bound).
//! * A Rust prefill of the same tokens serialises to a payload of the same
//!   size whose header and tokens are byte-identical. Its float spans cannot
//!   be: the C sums on Metal in another order, so values differ by BF16 steps
//!   and, where they land near a rounding boundary, by FP8/FP4 grid steps.
//!   The per-span agreement is printed and bounded below (bit-identical
//!   fractions of the cache rows; the logits within [`TOLERANCE`]).
//! * Rust to Rust, restore and truncate are exact: decoding after a restored
//!   snapshot or a rewind gives logits bit-identical to the uninterrupted
//!   run. This is the check that would catch state the payload omits but a
//!   step reads (a stale indexer selection, say).

use std::path::PathBuf;

use ds4_engine::Result;
use ds4_engine::engram::History;
use ds4_engine::forward::{Hooks, State, step_hooked};
use ds4_engine::model::{DEFAULT_CACHE_BYTES, Model};
use ds4_engine::session::{Session, Stepper};
use serde_json::Value;

/// M2f's pinned-routing bound on a top-64 logit.
const TOLERANCE: f32 = 0.75;
const N_VOCAB: usize = 129_280;

fn model_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("DS4_RUST_GGUF") {
        return Some(p.into());
    }
    let home = std::env::var_os("HOME")?;
    let p = PathBuf::from(home).join(".plank/ds41.gguf");
    p.exists().then_some(p)
}

fn int(v: &Value) -> usize {
    usize::try_from(v.as_u64().expect("int")).expect("usize")
}

fn top_of(v: &Value) -> (usize, Vec<(usize, f32)>) {
    let top = v["top"]
        .as_array()
        .expect("top")
        .iter()
        .map(|e| {
            let bits = u32::try_from(int(&e[1])).expect("bits");
            (int(&e[0]), f32::from_bits(bits))
        })
        .collect();
    (int(&v["argmax"]), top)
}

fn argmax(logits: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best
}

/// Pins each position's routing to the C's experts.
struct PinnedHooks<'a> {
    experts: &'a [Vec<usize>],
}

impl Hooks for PinnedHooks<'_> {
    fn experts(&mut self, il: usize, selected: &mut Vec<usize>) {
        selected.clone_from(&self.experts[il]);
    }
}

/// The model with the C's routing, per position.
struct Pinned<'a> {
    model: &'a Model,
    /// `[position][layer]` expert ids.
    experts: &'a [Vec<Vec<usize>>],
}

impl Stepper for Pinned<'_> {
    fn step(&self, state: &mut State, token: u32) -> Result<Vec<f32>> {
        let mut hooks = PinnedHooks {
            experts: &self.experts[state.pos() as usize],
        };
        step_hooked(self.model, state, token, &mut hooks)
    }

    fn history(&self, tokens: &[u32]) -> Result<History> {
        self.model.history(tokens)
    }
}

/// Max |difference| over the C's top-64.
fn top_diff(logits: &[f32], c_top: &[(usize, f32)]) -> f32 {
    c_top
        .iter()
        .map(|&(id, v)| (logits[id] - v).abs())
        .fold(0.0, f32::max)
}

/// The payload's float spans for `pos` tokens, named, as byte ranges.
fn spans(pos: usize) -> Vec<(String, std::ops::Range<usize>)> {
    let mut at = 52 + pos * 4;
    let mut out = Vec::new();
    let mut push = |name: String, floats: usize, at: &mut usize| {
        out.push((name, *at..*at + floats * 4));
        *at += floats * 4;
    };
    push("logits".into(), N_VOCAB, &mut at);
    for il in 0..40 {
        push(format!("window{il}"), pos.min(128) * 512, &mut at);
    }
    for g in 0..4 {
        let rows = pos / if g < 3 { 2 } else { 1 };
        push(format!("compressed{g}"), rows * 512, &mut at);
        push(format!("index{g}"), rows * 128, &mut at);
        if g < 3 && pos % 2 == 1 {
            push(format!("previous_kv{g}"), 512, &mut at);
            push(format!("previous_score{g}"), 512, &mut at);
        }
    }
    out
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Bit-identical count, total, and max |difference| of two float spans.
fn agreement(a: &[u8], b: &[u8]) -> (usize, usize, f32) {
    let (a, b) = (floats(a), floats(b));
    let same = a
        .iter()
        .zip(&b)
        .filter(|(x, y)| x.to_bits() == y.to_bits())
        .count();
    let diff = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max);
    (same, a.len(), diff)
}

fn bit_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Case 2 of `logits_oracle.json` and the session oracle.
struct Fixture {
    oracle: Value,
    tokens: Vec<u32>,
    positions: Vec<Value>,
    experts: Vec<Vec<Vec<usize>>>,
}

fn token_list(v: &Value) -> Vec<u32> {
    v.as_array()
        .expect("tokens")
        .iter()
        .map(|t| u32::try_from(int(t)).expect("u32"))
        .collect()
}

fn fixture() -> Fixture {
    let oracle: Value =
        serde_json::from_str(include_str!("fixtures/session_oracle.json")).expect("oracle json");
    let logits_oracle: Value =
        serde_json::from_str(include_str!("fixtures/logits_oracle.json")).expect("logits json");
    let case = &logits_oracle["cases"][2];
    let tokens = token_list(&case["tokens"]);
    assert_eq!(
        tokens,
        token_list(&oracle["tokens"]),
        "both fixtures replay case 2"
    );
    let positions = case["positions"].as_array().expect("positions").clone();
    let experts = positions
        .iter()
        .map(|p| {
            p["experts"]
                .as_array()
                .expect("experts")
                .iter()
                .map(|l| l.as_array().expect("layer").iter().map(int).collect())
                .collect()
        })
        .collect();
    Fixture {
        oracle,
        tokens,
        positions,
        experts,
    }
}

/// The C payload after `pos` tokens: byte-exact round trip, its logits, and
/// the Rust's next step from it.
fn check_c_payload(
    model: &Model,
    pinned: &Pinned<'_>,
    fx: &Fixture,
    pos: usize,
    blob: &[u8],
    failures: &mut Vec<String>,
) {
    let mut s = Session::new(512);
    s.restore(model, blob).expect("restore C payload");
    assert_eq!(s.pos(), pos);
    assert_eq!(s.tokens(), &fx.tokens[..pos]);
    if s.snapshot().expect("snapshot") != blob {
        failures.push(format!("pos {pos}: re-serialised C payload differs"));
    }
    // Its logits field is the C's logits for position pos - 1.
    let (_, c_prev) = top_of(&fx.positions[pos - 1]);
    let logits = s.logits().expect("logits");
    if !c_prev
        .iter()
        .all(|&(id, v)| logits[id].to_bits() == v.to_bits())
    {
        failures.push(format!(
            "pos {pos}: payload logits differ from logits_oracle"
        ));
    }

    let (c_arg, c_top) = top_of(&fx.oracle["next"][format!("after_pos{pos}")]);
    let (fixture_arg, fixture_top) = top_of(&fx.positions[pos]);
    assert_eq!(
        (c_arg, &c_top[..]),
        (fixture_arg, &fixture_top[..]),
        "the recordings agree on position {pos}"
    );
    for (label, stepper) in [("free", model as &dyn Stepper), ("pinned", pinned)] {
        let mut s = Session::new(512);
        s.restore(model, blob).expect("restore");
        s.append(stepper, &fx.tokens[pos..=pos]).expect("step");
        let logits = s.logits().expect("logits");
        let d = top_diff(logits, &c_top);
        let arg = argmax(logits);
        eprintln!(
            "restored C pos {pos}, {label} step: argmax rust {arg} c {c_arg}, max|d| top64 {d:.4}"
        );
        if arg != c_arg || (label == "pinned" && d > TOLERANCE) {
            failures.push(format!(
                "restored C pos {pos} {label}: argmax {arg} vs {c_arg}, max diff {d}"
            ));
        }
    }
}

/// A Rust prefill of the C payload's tokens: same layout, values close.
fn check_rust_payload(
    pinned: &Pinned<'_>,
    fx: &Fixture,
    pos: usize,
    blob: &[u8],
    failures: &mut Vec<String>,
) {
    let mut r = Session::new(512);
    r.append(pinned, &fx.tokens[..pos]).expect("prefill");
    let ours = r.snapshot().expect("snapshot");
    assert_eq!(ours.len(), blob.len(), "pos {pos}: payload size");
    let head = 52 + pos * 4;
    if ours[..head] != blob[..head] {
        failures.push(format!("pos {pos}: header or tokens differ"));
    }
    let mut by_kind: Vec<(String, usize, usize, f32)> = Vec::new();
    for (name, range) in spans(pos) {
        let kind = name.trim_end_matches(char::is_numeric).to_owned();
        let (same, total, diff) = agreement(&ours[range.clone()], &blob[range]);
        match by_kind.iter_mut().find(|k| k.0 == kind) {
            Some(k) => {
                k.1 += same;
                k.2 += total;
                k.3 = k.3.max(diff);
            }
            None => by_kind.push((kind, same, total, diff)),
        }
    }
    for (kind, same, total, diff) in &by_kind {
        eprintln!("rust prefill pos {pos} {kind}: {same}/{total} bit-identical, max|d| {diff:.4}");
        // Measured: window 80.3-80.9%, compressed 97.7%, index 99.4%.
        let min_pct = match kind.as_str() {
            "window" => 70,
            "compressed" | "index" => 90,
            _ => 0,
        };
        if same * 100 < total * min_pct {
            failures.push(format!(
                "pos {pos} {kind}: only {same}/{total} bit-identical (want {min_pct}%)"
            ));
        }
    }
    let (_, c_prev) = top_of(&fx.positions[pos - 1]);
    let d = top_diff(r.logits().expect("logits"), &c_prev);
    eprintln!("rust prefill pos {pos}: logits max|d| over C top64 {d:.4}");
    if d > TOLERANCE {
        failures.push(format!("pos {pos}: Rust prefill logits differ by {d}"));
    }
}

/// Rust to Rust: restore and rewind are exact.
fn check_rust_exactness(model: &Model, tokens: &[u32], failures: &mut Vec<String>) {
    let mut run = Session::new(512);
    let mut continuous: Vec<Vec<f32>> = Vec::new();
    let mut snaps: Vec<Vec<u8>> = Vec::new();
    for &t in tokens {
        run.append(model, &[t]).expect("step");
        continuous.push(run.logits().expect("logits").to_vec());
        snaps.push(run.snapshot().expect("snapshot"));
    }
    for k in [3usize, 4] {
        let mut s = Session::new(512);
        s.restore(model, &snaps[k - 1]).expect("restore");
        for (i, &t) in tokens.iter().enumerate().skip(k) {
            s.append(model, &[t]).expect("step");
            if !bit_equal(s.logits().expect("logits"), &continuous[i]) {
                failures.push(format!("rust restore at {k}: logits differ at {i}"));
            }
        }
        if s.snapshot().expect("snapshot") != snaps[tokens.len() - 1] {
            failures.push(format!("rust restore at {k}: final payload differs"));
        }
    }
    let state_at_3 = {
        let mut s = Session::new(512);
        s.append(model, &tokens[..3]).expect("prefill");
        s.state().clone()
    };
    for mut s in [Session::new(512), Session::new(512).with_undo_steps(0)] {
        s.append(model, tokens).expect("prefill");
        let how = s.truncate(model, 3).expect("truncate");
        eprintln!("rust truncate {} -> 3: {how:?}", tokens.len());
        if !bit_equal(s.logits().expect("logits"), &continuous[2]) || s.state() != &state_at_3 {
            failures.push(format!("rust truncate ({how:?}) is not exact"));
        }
        if s.snapshot().expect("snapshot") != snaps[2] {
            failures.push(format!("rust truncate ({how:?}): payload differs"));
        }
    }
}

#[test]
fn session_payloads_match_the_c() {
    let Some(path) = model_path() else {
        eprintln!("skipping: no GGUF (set DS4_RUST_GGUF or install ~/.plank/ds41.gguf)");
        return;
    };
    let fx = fixture();
    eprintln!("C self-checks: {}", fx.oracle["c_checks"]);
    let model = Model::open(&path, DEFAULT_CACHE_BYTES).expect("open model");
    let pinned = Pinned {
        model: &model,
        experts: &fx.experts,
    };
    let mut failures: Vec<String> = Vec::new();
    let blobs: [(usize, &[u8]); 2] = [
        (4, include_bytes!("fixtures/session_c_pos4.bin")),
        (5, include_bytes!("fixtures/session_c_pos5.bin")),
    ];
    for (pos, blob) in blobs {
        check_c_payload(&model, &pinned, &fx, pos, blob, &mut failures);
        check_rust_payload(&pinned, &fx, pos, blob, &mut failures);
    }
    check_rust_exactness(&model, &fx.tokens, &mut failures);
    assert!(
        failures.is_empty(),
        "{} mismatches:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
