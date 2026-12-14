// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Replays the strict-FP C's whole-model Qwen4 fixtures
//! (`fixtures/qwen4/logits.json` and `streams.json`, recorded at `refs/ds4`
//! 68ba9aa5 by `ds4 --cpu --first-token-test` through the out-of-repo
//! `~/.plank/oracle/qwen4/ft.sh` and `reduce.py`).
//!
//! Gate 2b: every recorded (position, layer) stream row within relative 1e-4
//! (`max_i |r_i - c_i| <= 1e-4 * max(1, max_i |c_i|)` over the samples, and
//! the row's L2 norm within relative 1e-4). Gate 2c: at every position the
//! C's top-64 logits each within 1e-3 absolute, and the argmax equal.
//! Full-row hash equality is reported and does not gate. Model-gated: each
//! test passes with a message when its GGUF is absent.

mod qwen4_common;

use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

use qwen4_common::{fixture, fnv1a64, q4k_path, q8_path, shared_model};
use qwen4_engine::qwen4::forward::{Forward, NoHooks, RefState};
use qwen4_engine::qwen4::model::Model;
use qwen4_engine::qwen4::pool::Pool;
use serde_json::Value;

/// One pool per test binary, at the machine's thread count.
fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| Pool::new(0))
}

fn logits_fixture() -> &'static Value {
    static F: OnceLock<Value> = OnceLock::new();
    F.get_or_init(|| fixture("logits.json"))
}

fn streams_fixture() -> &'static Value {
    static F: OnceLock<Value> = OnceLock::new();
    F.get_or_init(|| fixture("streams.json"))
}

fn u32_of(v: &Value) -> u32 {
    u32::try_from(v.as_u64().expect("u32")).expect("fits u32")
}

fn usize_of(v: &Value) -> usize {
    usize::try_from(v.as_u64().expect("usize")).expect("fits usize")
}

fn tokens_of(case: &Value) -> Vec<u32> {
    case["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(u32_of)
        .collect()
}

/// One forward pass over a case: the logits at every position and, when
/// asked, the stream after every trunk layer (`[pos][layer * hc_dim]`).
struct Run {
    logits: Vec<Vec<f32>>,
    streams: Vec<Vec<f32>>,
}

fn run(m: &Model, pool: &Pool, tokens: &[u32], streams: bool) -> Run {
    let cfg = m.config();
    let fwd = Forward::new(m, pool, None);
    let mut st = RefState::new(cfg);
    let mut out = Run {
        logits: Vec::with_capacity(tokens.len()),
        streams: Vec::new(),
    };
    for &t in tokens {
        let mut logits = vec![0.0f32; cfg.n_vocab];
        let mut s = streams.then(|| vec![0.0f32; cfg.n_trunk() * cfg.hc_dim()]);
        fwd.token(
            &mut st,
            t,
            Some(&mut logits),
            s.as_deref_mut(),
            &mut NoHooks,
        )
        .expect("forward token");
        out.logits.push(logits);
        if let Some(s) = s {
            out.streams.push(s);
        }
    }
    out
}

/// The Q4K short cases, each run once (logits and streams) and shared by
/// the stream and logit tests; `None` when the file is absent.
fn q4k_runs() -> Option<&'static HashMap<String, Run>> {
    static RUNS: OnceLock<Option<HashMap<String, Run>>> = OnceLock::new();
    RUNS.get_or_init(|| {
        let path = q4k_path()?;
        let m = shared_model(&path);
        let mut runs = HashMap::new();
        for case in logits_fixture()["cases"].as_array().expect("cases") {
            if case["file"] != "Q4K" {
                continue;
            }
            let name = case["name"].as_str().expect("name").to_owned();
            let t0 = std::time::Instant::now();
            let r = run(m, pool(), &tokens_of(case), true);
            println!(
                "{name}: {} tokens in {:.1} s",
                r.logits.len(),
                t0.elapsed().as_secs_f64()
            );
            runs.insert(name, r);
        }
        Some(runs)
    })
    .as_ref()
}

/// Rust's argmax: the first largest value.
fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

/// Gate 2c on one case: per position, the reference's top-64 each within 1e-3 and
/// the argmax equal. Returns (positions, hash matches, worst difference).
fn check_logits(case: &Value, logits: &[Vec<f32>]) -> (usize, usize, f32) {
    let name = format!("{} ({})", case["name"], case["file"]);
    let (mut n, mut hashes, mut worst) = (0, 0, 0.0f32);
    for p in case["positions"].as_array().expect("positions") {
        let pos = usize_of(&p["pos"]);
        let got = &logits[pos];
        n += 1;
        if format!("{:016x}", fnv1a64(got)) == p["hash"].as_str().expect("hash") {
            hashes += 1;
        }
        for e in p["top"].as_array().expect("top") {
            let id = usize_of(&e[0]);
            let want = f32::from_bits(u32_of(&e[1]));
            let d = (got[id] - want).abs();
            if d > worst || d.is_nan() {
                worst = d;
            }
            assert!(
                d <= 1e-3,
                "{name} pos {pos}: logit {id} got {} want {want} (|d| {d:e})",
                got[id]
            );
        }
        assert_eq!(
            argmax(got),
            usize_of(&p["argmax"]),
            "{name} pos {pos}: argmax"
        );
    }
    (n, hashes, worst)
}

/// Gate 2b on one stream row. Returns whether its hash matches.
fn check_stream_row(name: &str, row: &Value, got: &[f32]) -> bool {
    let (pos, layer) = (usize_of(&row["pos"]), usize_of(&row["layer"]));
    let samples: Vec<(usize, f32)> = row["samples"]
        .as_array()
        .expect("samples")
        .iter()
        .map(|s| (usize_of(&s[0]), f32::from_bits(u32_of(&s[1]))))
        .collect();
    let cmax = samples.iter().fold(0.0f32, |a, &(_, c)| a.max(c.abs()));
    let tol = 1e-4 * cmax.max(1.0);
    for &(i, c) in &samples {
        let d = (got[i] - c).abs();
        assert!(
            d <= tol,
            "{name} pos {pos} layer {layer}: stream[{i}] got {} want {c} (|d| {d:e}, tol {tol:e})",
            got[i]
        );
    }
    let want_norm = f64::from_bits(
        u64::from_str_radix(row["norm"].as_str().expect("norm"), 16).expect("norm hex"),
    );
    let mut ss = 0.0f64;
    for &v in got {
        ss += f64::from(v) * f64::from(v);
    }
    let norm = ss.sqrt();
    assert!(
        (norm - want_norm).abs() <= 1e-4 * want_norm,
        "{name} pos {pos} layer {layer}: norm got {norm} want {want_norm}"
    );
    format!("{:016x}", fnv1a64(got)) == row["hash"].as_str().expect("hash")
}

/// Gate 2b over a stream case; prints the first row whose hash differs (a
/// router flip would show there first). Returns (rows, hash matches).
fn check_streams(case: &Value, streams: &[Vec<f32>], hc_dim: usize) -> (usize, usize) {
    let name = case["name"].as_str().expect("name");
    let (mut n, mut hashes) = (0, 0);
    let mut first_diff: Option<(usize, usize)> = None;
    for row in case["rows"].as_array().expect("rows") {
        let (pos, layer) = (usize_of(&row["pos"]), usize_of(&row["layer"]));
        let got = &streams[pos][layer * hc_dim..(layer + 1) * hc_dim];
        n += 1;
        if check_stream_row(name, row, got) {
            hashes += 1;
        } else if first_diff.is_none() {
            first_diff = Some((pos, layer));
        }
    }
    if let Some((pos, layer)) = first_diff {
        println!("{name}: first stream row off by a bit at pos {pos} layer {layer}");
    }
    (n, hashes)
}

#[test]
fn streams_match_the_c() {
    let Some(runs) = q4k_runs() else {
        println!("streams_match_the_c: Q4K GGUF absent, skipped");
        return;
    };
    let hc_dim = shared_model(&q4k_path().expect("q4k")).config().hc_dim();
    for case in streams_fixture()["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        let (n, hashes) = check_streams(case, &runs[name].streams, hc_dim);
        println!("streams {name}: {n} rows within 1e-4, {hashes}/{n} bit-identical rows");
    }
}

#[test]
fn short_logits_match_the_c() {
    let Some(runs) = q4k_runs() else {
        println!("short_logits_match_the_c: Q4K GGUF absent, skipped");
        return;
    };
    for case in logits_fixture()["cases"].as_array().expect("cases") {
        if case["file"] != "Q4K" {
            continue;
        }
        let name = case["name"].as_str().expect("name");
        let (n, hashes, worst) = check_logits(case, &runs[name].logits);
        println!("logits {name}: {n} positions, {hashes}/{n} rows bit-identical, worst {worst:e}");
    }
}

#[test]
fn q8_logits_match_the_c() {
    let Some(path) = q8_path() else {
        println!("q8_logits_match_the_c: Q8 GGUF absent, skipped");
        return;
    };
    let m = shared_model(Path::new(&path));
    for case in logits_fixture()["cases"].as_array().expect("cases") {
        if case["file"] != "Q8" {
            continue;
        }
        let t0 = std::time::Instant::now();
        let r = run(m, pool(), &tokens_of(case), false);
        let (n, hashes, worst) = check_logits(case, &r.logits);
        println!(
            "logits {} (Q8): {n} positions in {:.1} s, {hashes}/{n} rows bit-identical, worst {worst:e}",
            case["name"],
            t0.elapsed().as_secs_f64()
        );
    }
}

#[test]
fn threads_do_not_change_logits() {
    // The Task 14 hard gate: the chat case on a 1-thread pool gives the
    // same logit bits, at every position, as the default pool.
    let Some(runs) = q4k_runs() else {
        println!("threads_do_not_change_logits: Q4K GGUF absent, skipped");
        return;
    };
    let m = shared_model(&q4k_path().expect("q4k"));
    let case = logits_fixture()["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|c| c["name"] == "chat" && c["file"] == "Q4K")
        .expect("the Q4K chat case");
    let one = Pool::new(1);
    let t0 = std::time::Instant::now();
    let single = run(m, &one, &tokens_of(case), false);
    let many = &runs["chat"].logits;
    assert_eq!(single.logits.len(), many.len());
    for (pos, (a, b)) in single.logits.iter().zip(many).enumerate() {
        assert!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "chat pos {pos}: logits at 1 and {} threads differ",
            pool().threads()
        );
    }
    println!(
        "chat: {} positions bit-identical at 1 thread ({:.1} s) and {} threads",
        many.len(),
        t0.elapsed().as_secs_f64(),
        pool().threads()
    );
}

#[test]
#[ignore = "long: run with --release -- --ignored --nocapture"]
fn long_case_matches_the_c() {
    // 2,200 tokens, past position 2051 where QSA block selection turns
    // sparse. Gate 2c at every recorded position, gate 2b on the recorded
    // stream rows. Exact command:
    // cargo test -p qwen4-engine --release --test qwen4_logits_parity -- --ignored --nocapture long_case_matches_the_c
    let Some(path) = q4k_path() else {
        println!("long_case_matches_the_c: Q4K GGUF absent, skipped");
        return;
    };
    let m = shared_model(&path);
    let fx = fixture("logits_long.json");
    let case = &fx["cases"][0];
    let tokens = tokens_of(case);
    let hc_dim = m.config().hc_dim();
    let stream_rows = fx["streams"][0]["rows"].as_array().expect("rows");
    let want_streams: std::collections::BTreeSet<usize> =
        stream_rows.iter().map(|r| usize_of(&r["pos"])).collect();
    let want_logits: std::collections::BTreeSet<usize> = case["positions"]
        .as_array()
        .expect("positions")
        .iter()
        .map(|p| usize_of(&p["pos"]))
        .collect();

    let cfg = m.config();
    let fwd = Forward::new(m, pool(), None);
    let mut st = RefState::new(cfg);
    // Only recorded positions compute logits and streams: neither feeds
    // back into the state.
    let mut logits = vec![Vec::new(); tokens.len()];
    let mut streams = vec![Vec::new(); tokens.len()];
    let t0 = std::time::Instant::now();
    for (pos, &t) in tokens.iter().enumerate() {
        let mut l = want_logits
            .contains(&pos)
            .then(|| vec![0.0f32; cfg.n_vocab]);
        let mut s = want_streams
            .contains(&pos)
            .then(|| vec![0.0f32; cfg.n_trunk() * hc_dim]);
        fwd.token(&mut st, t, l.as_deref_mut(), s.as_deref_mut(), &mut NoHooks)
            .expect("forward token");
        if let Some(l) = l {
            logits[pos] = l;
        }
        if let Some(s) = s {
            streams[pos] = s;
        }
    }
    println!(
        "long: {} tokens in {:.1} s",
        tokens.len(),
        t0.elapsed().as_secs_f64()
    );
    let (n, hashes, worst) = check_logits(case, &logits);
    println!("logits long: {n} positions, {hashes}/{n} rows bit-identical, worst {worst:e}");
    let (n, hashes) = check_streams(&fx["streams"][0], &streams, hc_dim);
    println!("streams long: {n} rows within 1e-4, {hashes}/{n} bit-identical rows");
}
