// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! End-to-end Qwen4 Metal decode graph (`metal::qwen4::graph::Graph`) against
//! the C Metal oracle (`fixtures/qwen4/metal_c.json`) and the Rust CPU f16
//! session (`Session<CpuStepper>`).
//!
//! End-to-end bound (the C's own GPU check, `ds4.c` ~69222): per value,
//! `|r - c| <= 2e-3 + 1e-4 * |c|`, and argmax equal.
//!
//! Run with `--test-threads=1`: holds resident Metal weights on the GPU.

#![cfg(all(feature = "metal", target_os = "macos"))]

mod qwen4_common;

use std::sync::{Arc, OnceLock};

use ds4_engine::metal::Context;
use ds4_engine::metal::qwen4::graph::{Graph, Out};
use ds4_engine::metal::qwen4::weights::Weights;
use ds4_engine::qwen4::model::Model;
use ds4_engine::qwen4::pool::Pool;
use ds4_engine::qwen4::session::{CpuStepper, Session, SessionConfig, argmax as host_argmax};
use qwen4_common::{fixture, fnv1a64, q4k_path, q8_path, shared_model};
use serde_json::Value;

fn pool() -> &'static Arc<Pool> {
    static POOL: OnceLock<Arc<Pool>> = OnceLock::new();
    POOL.get_or_init(|| Arc::new(Pool::new(0)))
}

fn metal_c_fixture() -> &'static Value {
    static FX: OnceLock<Value> = OnceLock::new();
    FX.get_or_init(|| fixture("metal_c.json"))
}

fn logits_fixture() -> &'static Value {
    static FX: OnceLock<Value> = OnceLock::new();
    FX.get_or_init(|| fixture("logits.json"))
}

fn ctx() -> Option<Arc<Context>> {
    static CTX: OnceLock<Option<Arc<Context>>> = OnceLock::new();
    CTX.get_or_init(|| match Context::new() {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("skipping Metal logits tests: {e}");
            None
        }
    })
    .clone()
}

fn q4k_bundle() -> Option<(Arc<Context>, Arc<Model>, Arc<Weights>)> {
    static BUNDLE: OnceLock<(Arc<Model>, Arc<Weights>)> = OnceLock::new();
    let c = ctx()?;
    let path = q4k_path()?;
    let (m, w) = BUNDLE.get_or_init(|| {
        let m = Arc::new(Model::open(&path).expect("open Q4K model"));
        let w = Arc::new(Weights::load(&c, &m, 0).expect("load Q4K Metal weights"));
        (m, w)
    });
    Some((c, Arc::clone(m), Arc::clone(w)))
}

fn usize_of(v: &Value) -> usize {
    usize::try_from(v.as_u64().expect("integer")).expect("usize")
}

fn u32_of(v: &Value) -> u32 {
    u32::try_from(v.as_u64().expect("u32")).expect("u32")
}

fn tokens_of(case: &Value) -> Vec<u32> {
    case["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(u32_of)
        .collect()
}

/// The C's own GPU-vs-reference bound (`ds4.c` ~69222): `2e-3 + 1e-4 * |c|`.
fn end_to_end_bound(c: f32) -> f32 {
    2e-3 + 1e-4 * c.abs()
}

/// Runs `tokens` one at a time through `g`, collecting logits for positions
/// `0..tokens.len() - 1` (and feeding the final token with `Out::None`).
fn run_graph_decode(g: &mut Graph, n_vocab: usize, tokens: &[u32]) -> Vec<Vec<f32>> {
    g.reset();
    let mut rows = Vec::with_capacity(tokens.len().saturating_sub(1));
    for (i, &tok) in tokens.iter().enumerate() {
        if i + 1 < tokens.len() {
            let mut row = vec![0.0f32; n_vocab];
            g.forward(&[tok], Out::Last(&mut row))
                .expect("Graph::forward Out::Last");
            rows.push(row);
        } else {
            g.forward(&[tok], Out::None)
                .expect("Graph::forward Out::None");
        }
    }
    rows
}

fn check_against_c_metal(case: &Value, rows: &[Vec<f32>]) {
    let name = case["name"].as_str().expect("name");
    let file = case["file"].as_str().expect("file");
    let positions = case["positions"].as_array().expect("positions");
    let mut hashes = 0usize;
    let mut exact_vals = 0usize;
    let mut total_vals = 0usize;
    let mut worst_ratio = 0.0f32;
    let mut worst_diff = 0.0f32;

    for p in positions {
        let pos = usize_of(&p["pos"]);
        let got = &rows[pos];
        if format!("{:016x}", fnv1a64(got)) == p["hash"].as_str().expect("hash") {
            hashes += 1;
        }
        for e in p["top"].as_array().expect("top") {
            let id = usize_of(&e[0]);
            let want_bits = u32_of(&e[1]);
            let want = f32::from_bits(want_bits);
            total_vals += 1;
            if got[id].to_bits() == want_bits {
                exact_vals += 1;
            }
            let d = (got[id] - want).abs();
            let bound = end_to_end_bound(want);
            let ratio = d / bound;
            assert!(
                got[id].is_finite() && d <= bound,
                "{name} ({file}) pos {pos} id {id}: got {} want {want} (|d|={d:.3e} > bound={bound:.3e})",
                got[id]
            );
            worst_diff = worst_diff.max(d);
            worst_ratio = worst_ratio.max(ratio);
        }
        let want_argmax = u32_of(&p["argmax"]);
        let got_argmax = host_argmax(got);
        assert_eq!(
            got_argmax, want_argmax,
            "{name} ({file}) pos {pos}: argmax got {got_argmax} want {want_argmax}"
        );
    }

    #[expect(clippy::cast_precision_loss, reason = "percentage display")]
    let exact_pct = 100.0 * exact_vals as f64 / total_vals.max(1) as f64;
    println!(
        "c_metal {name} ({file}): {} pos, hashes {hashes}/{}, top-64 bit-exact {exact_vals}/{total_vals} ({exact_pct:.1}%), worst_diff={worst_diff:.3e} ratio={worst_ratio:.4}",
        positions.len(),
        positions.len()
    );
}

#[test]
fn decode_matches_the_c_metal() {
    let Some((c, m, w)) = q4k_bundle() else {
        return;
    };
    let n_vocab = m.config().n_vocab;
    let mut g = Graph::new(c, w, m, 256, 2).expect("Graph::new");
    for case in metal_c_fixture()["decode"].as_array().expect("decode") {
        if case["file"] != "Q4K" {
            continue;
        }
        let tokens = tokens_of(case);
        let rows = run_graph_decode(&mut g, n_vocab, &tokens);
        check_against_c_metal(case, &rows);
    }
}

#[test]
fn decode_tracks_the_cpu_session() {
    let Some((ctx, model, weights)) = q4k_bundle() else {
        return;
    };
    let mut graph = Graph::new(ctx, weights, Arc::clone(&model), 256, 2).expect("Graph::new");
    let c_metal_cases = metal_c_fixture()["decode"].as_array().expect("decode");

    for case in logits_fixture()["cases"].as_array().expect("cases") {
        if case["file"] != "Q4K" {
            continue;
        }
        let name = case["name"].as_str().expect("name");
        let tokens = tokens_of(case);
        let gpu_rows = run_graph_decode(&mut graph, model.config().n_vocab, &tokens);

        let stepper = CpuStepper::new(Arc::clone(&model), Arc::clone(pool()), None, 256);
        let mut sess = Session::new(stepper, SessionConfig::new(256)).expect("Session::new");
        let mut cpu_rows = Vec::with_capacity(tokens.len().saturating_sub(1));
        for &tok in &tokens[..tokens.len().saturating_sub(1)] {
            cpu_rows.push(sess.step(tok).expect("cpu step"));
        }

        let c_case = c_metal_cases
            .iter()
            .find(|x| x["file"] == "Q4K" && x["name"] == name);

        let mut worst_diff = 0.0f32;
        let mut worst_ratio = 0.0f32;
        let mut worst_c_gpu_cpu = 0.0f32;
        let mut low_margin_mismatches = 0usize;

        for p in case["positions"].as_array().expect("positions") {
            let pos = usize_of(&p["pos"]);
            if pos >= gpu_rows.len() {
                continue;
            }
            let gpu = &gpu_rows[pos];
            let cpu = &cpu_rows[pos];
            for e in p["top"].as_array().expect("top") {
                let id = usize_of(&e[0]);
                let d = (gpu[id] - cpu[id]).abs();
                let bound = end_to_end_bound(cpu[id]);
                let ratio = d / bound;
                assert!(
                    gpu[id].is_finite() && d <= bound,
                    "{name} pos {pos} id {id}: gpu {} vs cpu {} (|d|={d:.3e} > bound={bound:.3e})",
                    gpu[id],
                    cpu[id]
                );
                worst_diff = worst_diff.max(d);
                worst_ratio = worst_ratio.max(ratio);
            }
            let mut top1 = f32::NEG_INFINITY;
            let mut top2 = f32::NEG_INFINITY;
            for &v in cpu {
                if v > top1 {
                    top2 = top1;
                    top1 = v;
                } else if v > top2 {
                    top2 = v;
                }
            }
            let margin = top1 - top2;
            let gpu_top = host_argmax(gpu);
            let cpu_top = host_argmax(cpu);
            if gpu_top != cpu_top {
                let margin_req = 2.0 * end_to_end_bound(top1);
                assert!(
                    margin <= margin_req,
                    "{name} pos {pos}: argmax mismatch gpu={gpu_top} cpu={cpu_top} with margin {margin:.3e} > {margin_req:.3e}"
                );
                low_margin_mismatches += 1;
                println!(
                    "cpu_track {name} pos {pos}: low-margin argmax flip gpu={gpu_top} cpu={cpu_top} (margin={margin:.3e})"
                );
            }
            if let Some(cp) = c_case.and_then(|cc| {
                cc["positions"]
                    .as_array()
                    .and_then(|arr| arr.iter().find(|x| usize_of(&x["pos"]) == pos))
            }) {
                let c_diff = f32::from_bits(u32_of(&cp["c_gpu_vs_cpu"]));
                worst_c_gpu_cpu = worst_c_gpu_cpu.max(c_diff);
            }
        }
        println!(
            "cpu_track {name}: worst_diff={worst_diff:.3e} ratio={worst_ratio:.4} \
             c_gpu_vs_cpu={worst_c_gpu_cpu:.3e} low_margin_flips={low_margin_mismatches}"
        );
    }
}

#[test]
fn argmax_out_equals_host_argmax() {
    let Some((c, m, w)) = q4k_bundle() else {
        return;
    };
    let chat = metal_c_fixture()["decode"]
        .as_array()
        .expect("decode")
        .iter()
        .find(|x| x["file"] == "Q4K" && x["name"] == "chat")
        .expect("chat case");
    let tokens = tokens_of(chat);

    let n_vocab = m.config().n_vocab;
    let mut g_logits = Graph::new(Arc::clone(&c), Arc::clone(&w), Arc::clone(&m), 256, 2)
        .expect("Graph::new logits");
    let mut g_argmax = Graph::new(c, w, m, 256, 2).expect("Graph::new argmax");

    let mut row = vec![0.0f32; n_vocab];
    for (pos, &tok) in tokens.iter().enumerate() {
        g_logits
            .forward(&[tok], Out::Last(&mut row))
            .expect("Out::Last");
        let mut gpu_id = u32::MAX;
        g_argmax
            .forward(&[tok], Out::Argmax(&mut gpu_id))
            .expect("Out::Argmax");
        let host_id = host_argmax(&row);
        assert_eq!(
            gpu_id, host_id,
            "chat pos {pos}: Out::Argmax {gpu_id} != host argmax {host_id}"
        );
    }
    println!(
        "argmax_out_equals_host_argmax: {} steps matched",
        tokens.len()
    );
}

#[test]
fn q8_decode_matches_the_c_metal() {
    let Some(c) = ctx() else { return };
    let Some(path) = q8_path() else {
        println!("q8_decode_matches_the_c_metal: Q8 GGUF absent, skipped");
        return;
    };
    let m = Arc::new(Model::open(&path).expect("open Q8 model"));
    let w = Arc::new(Weights::load(&c, &m, 0).expect("load Q8 Metal weights"));
    let n_vocab = m.config().n_vocab;
    let mut g = Graph::new(c, w, m, 256, 2).expect("Graph::new Q8");
    for case in metal_c_fixture()["decode"].as_array().expect("decode") {
        if case["file"] != "Q8" {
            continue;
        }
        let tokens = tokens_of(case);
        let rows = run_graph_decode(&mut g, n_vocab, &tokens);
        check_against_c_metal(case, &rows);
    }
    // Reference shared_model so qwen4_common helper stays used.
    let _ = shared_model(&path);
}
