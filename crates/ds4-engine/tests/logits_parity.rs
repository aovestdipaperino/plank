// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Replays the C engine's recorded next-token logits against the Rust V4.1
//! forward pass. Needs the GGUF the fixture was recorded from:
//! `DS4_RUST_GGUF`, else `~/.plank/ds41.gguf`. Without it the test passes
//! with a message, like `tokenizer_parity.rs`.
//!
//! The oracle is the C's V4.1 decode graph on Metal (`ds41_graph_step`, one
//! token at a time): the C refuses V4.1 on its CPU backend, so no CPU
//! recording exists. The Rust follows the graph's math (BF16 rounding points,
//! FP8/FP4 cache rounding, half-precision attention inputs, f32 dense
//! activations) but sums in its own order, so its activations differ from the
//! C's by about one BF16 step. That noise is harmless until it lands on a
//! discrete decision: a router choice between two experts whose scores
//! differ by less than the noise, or a cache value on an FP8/FP4 rounding
//! boundary. Each such flip is a legitimate result of either engine, but
//! every later position inherits it, so free-running logits drift apart
//! (measured worst 4.26 on a top-64 logit) while the argmax holds.
//!
//! The test therefore runs each case twice:
//!
//! * free-running, requiring the C's argmax at every position;
//! * with the routing pinned to the C's recorded expert choices (the
//!   fixture's `experts`, written by `tools/ds4-logits-probe`), requiring the
//!   argmax, every one of the C's top-64 logits within [`PINNED_TOLERANCE`],
//!   and the top-5 set. Pinning removes the flips that move logits by whole
//!   units, so a real error in the continuous math shows up here. A top-5
//!   member may differ only where the C itself has a tie at the boundary:
//!   a token whose C logit is within twice the position's measured logit
//!   difference of the C's 5th logit (case 2 pos 1 has 13.4200 against
//!   13.4027, closer than the 0.04 noise).

use std::path::PathBuf;

use ds4_engine::forward::{Hooks, State, step_hooked};
use ds4_engine::model::{DEFAULT_CACHE_BYTES, Model};
use serde_json::Value;

/// Largest allowed absolute difference of one of the C's top-64 logits when
/// the routing is pinned. Measured worst over the fixture: 0.657 (case 0
/// pos 3), from the FP8/FP4 cache-row flips that pinning the routing does
/// not remove; the next worst positions are 0.34 and 0.32, the rest under
/// 0.13. Free-running, the same position reaches 4.26.
const PINNED_TOLERANCE: f32 = 0.75;

fn model_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("DS4_RUST_GGUF") {
        return Some(p.into());
    }
    let home = std::env::var_os("HOME")?;
    let p = PathBuf::from(home).join(".plank/ds41.gguf");
    p.exists().then_some(p)
}

fn top(logits: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    idx.truncate(k);
    idx
}

/// Replaces each layer's expert choice with the C's.
struct Pinned<'a> {
    experts: &'a [Vec<usize>],
}

impl Hooks for Pinned<'_> {
    fn experts(&mut self, il: usize, selected: &mut Vec<usize>) {
        selected.clone_from(&self.experts[il]);
    }
}

/// No overrides: the free-running pass.
struct Free;

impl Hooks for Free {}

struct Position {
    token: u32,
    argmax: usize,
    top: Vec<(usize, f32)>,
    experts: Vec<Vec<usize>>,
}

fn int(v: &Value) -> usize {
    usize::try_from(v.as_u64().expect("int")).expect("usize")
}

fn cases(fixture: &Value) -> Vec<Vec<Position>> {
    fixture["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(|case| {
            case["tokens"]
                .as_array()
                .expect("tokens")
                .iter()
                .zip(case["positions"].as_array().expect("positions"))
                .map(|(t, p)| Position {
                    token: u32::try_from(int(t)).expect("u32"),
                    argmax: int(&p["argmax"]),
                    top: p["top"]
                        .as_array()
                        .expect("top")
                        .iter()
                        .map(|e| {
                            let bits = u32::try_from(int(&e[1])).expect("bits");
                            (int(&e[0]), f32::from_bits(bits))
                        })
                        .collect(),
                    experts: p["experts"]
                        .as_array()
                        .expect("experts")
                        .iter()
                        .map(|l| l.as_array().expect("layer").iter().map(int).collect())
                        .collect(),
                })
                .collect()
        })
        .collect()
}

/// Whether the Rust top-5 set `rust5` agrees with the C's `c5`: equal, or
/// differing only in tokens of the C's top-64 whose C logit lies within
/// `2 * max_diff` of the C's 5th logit, where noise of `max_diff` on each
/// logit can legitimately reorder them.
fn top5_agrees(rust5: &[usize], c5: &[usize], c_top: &[(usize, f32)], max_diff: f32) -> bool {
    let fifth = c_top[4].1;
    rust5
        .iter()
        .filter(|id| !c5.contains(id))
        .chain(c5.iter().filter(|id| !rust5.contains(id)))
        .all(|id| {
            c_top
                .iter()
                .find(|&&(t, _)| t == *id)
                .is_some_and(|&(_, v)| (v - fifth).abs() <= 2.0 * max_diff)
        })
}

/// Runs every case, returning the mismatches and the worst top-64 difference.
fn run(model: &Model, cases: &[Vec<Position>], pinned: bool) -> (Vec<String>, f32) {
    let label = if pinned { "pinned" } else { "free" };
    let mut failures = Vec::new();
    let mut worst = 0.0f32;
    for (ci, case) in cases.iter().enumerate() {
        let mut state = State::new(512);
        for (pos, want) in case.iter().enumerate() {
            let t0 = std::time::Instant::now();
            let logits = if pinned {
                let mut hooks = Pinned {
                    experts: &want.experts,
                };
                step_hooked(model, &mut state, want.token, &mut hooks)
            } else {
                step_hooked(model, &mut state, want.token, &mut Free)
            }
            .expect("step");
            let max_diff = want
                .top
                .iter()
                .map(|&(id, v)| (logits[id] - v).abs())
                .fold(0.0f32, f32::max);
            worst = worst.max(max_diff);
            let mut rust5 = top(&logits, 5);
            let argmax = rust5[0];
            let mut c5: Vec<usize> = want.top.iter().take(5).map(|&(id, _)| id).collect();
            rust5.sort_unstable();
            c5.sort_unstable();
            let top5_ok = top5_agrees(&rust5, &c5, &want.top, max_diff);
            eprintln!(
                "{label} case {ci} pos {pos}: argmax rust {argmax} c {} top5 {} \
                 max|d| top64 {max_diff:.4} in {:.1}s",
                want.argmax,
                if rust5 == c5 { "same" } else { "DIFF" },
                t0.elapsed().as_secs_f64()
            );
            let bad =
                argmax != want.argmax || (pinned && (!top5_ok || max_diff > PINNED_TOLERANCE));
            if bad {
                failures.push(format!(
                    "{label} case {ci} pos {pos}: argmax rust {argmax} c {}, top5 rust {rust5:?} \
                     c {c5:?}, max top-64 diff {max_diff}",
                    want.argmax
                ));
            }
        }
    }
    eprintln!("{label}: worst top-64 logit difference {worst}");
    (failures, worst)
}

#[test]
fn rust_forward_matches_the_c_logits() {
    let Some(path) = model_path() else {
        eprintln!("skipping: no GGUF (set DS4_RUST_GGUF or install ~/.plank/ds41.gguf)");
        return;
    };
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/logits_oracle.json")).expect("fixture json");
    let cases = cases(&fixture);
    let model = Model::open(&path, DEFAULT_CACHE_BYTES).expect("open model");
    let (mut failures, _) = run(&model, &cases, false);
    failures.extend(run(&model, &cases, true).0);
    assert!(
        failures.is_empty(),
        "{} mismatches:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
