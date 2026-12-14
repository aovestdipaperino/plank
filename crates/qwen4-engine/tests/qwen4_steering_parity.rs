// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! End-to-end Qwen4 directional steering parity (M8 Task 4):
//! - Rust Metal (`Graph`, both `T = 16` prefill and `T = 1` decode, plus
//!   `PLANK_QWEN4_DECODE_FUSIONS=1` `r_alt` ping-pong) vs the recorded Metal reference
//!   (`fixtures/qwen4/steering_metal_c.json`);
//! - Rust CPU (`Session<CpuStepper>`) vs Rust Metal (`Session<MetalStepper>`)
//!   with steering enabled, and zero-scale CPU bit-exactness;
//! - Metal session snapshot variant mismatch refusal and matching restore.
//!
//! Run with `--release --features metal --test qwen4_steering_parity -- --test-threads=1`.

#![cfg(all(feature = "metal", target_os = "macos"))]

mod qwen4_common;

use std::sync::{Arc, OnceLock};

use qwen4_common::{fixture, q4k_path};
use qwen4_engine::metal::qwen4::graph::{Graph, Out, decode_fusions_enabled};
use qwen4_engine::metal::qwen4::stepper::MetalStepper;
use qwen4_engine::metal::qwen4::weights::Weights;
use qwen4_engine::metal::{Context, ContextOptions, TensorApi};
use qwen4_engine::qwen4::model::Model;
use qwen4_engine::qwen4::pool::Pool;
use qwen4_engine::qwen4::session::{CpuStepper, Session, SessionConfig, argmax as host_argmax};
use qwen4_engine::qwen4::steering::{SteeringConfig, short_sha1_hex};
use serde_json::Value;

const N_TRUNK: usize = 40;
const N_EMBD: usize = 2048;
const STEER_SEED: u64 = 0x5157_3453_5445_4552;

fn pool() -> &'static Arc<Pool> {
    static POOL: OnceLock<Arc<Pool>> = OnceLock::new();
    POOL.get_or_init(|| Arc::new(Pool::new(0)))
}

fn steer_fixture() -> &'static Value {
    static FX: OnceLock<Value> = OnceLock::new();
    FX.get_or_init(|| fixture("steering_metal_c.json"))
}

fn ctx_auto() -> Option<Arc<Context>> {
    static CTX: OnceLock<Option<Arc<Context>>> = OnceLock::new();
    CTX.get_or_init(|| {
        match Context::with_options(ContextOptions {
            tensor_api: TensorApi::Auto,
        }) {
            Ok(c) => Some(c),
            Err(e) => {
                eprintln!("skipping Metal steering parity tests: {e}");
                None
            }
        }
    })
    .clone()
}

fn q4k_bundle() -> Option<(Arc<Context>, Arc<Model>, Arc<Weights>)> {
    static BUNDLE: OnceLock<(Arc<Model>, Arc<Weights>)> = OnceLock::new();
    let c = ctx_auto()?;
    let path = q4k_path()?;
    let (m, w) = BUNDLE.get_or_init(|| {
        let m = Arc::new(Model::open(&path).expect("open Q4K model"));
        let w = Arc::new(Weights::load(&c, &m, 0).expect("load Q4K Metal weights"));
        (m, w)
    });
    Some((c, Arc::clone(m), Arc::clone(w)))
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Regenerates the exact synthetic unit-normalized `[40, 2048]` f32 direction
/// matrix recorded in `steering_metal_c.json`.
#[expect(
    clippy::cast_precision_loss,
    reason = "top 24 bits centered at 2^23 are exact in f32"
)]
fn synthetic_vector_bytes() -> Vec<u8> {
    let mut dirs = vec![0.0_f32; N_TRUNK * N_EMBD];
    let mut rng = STEER_SEED;
    for il in 0..N_TRUNK {
        let row = &mut dirs[il * N_EMBD..(il + 1) * N_EMBD];
        let mut sum_sq = 0.0_f32;
        for slot in row.iter_mut() {
            let r = xorshift64(&mut rng);
            let q = i32::try_from(r >> 40).expect("24-bit") - 8_388_608;
            let v = (q as f32) / 8_388_608.0_f32;
            *slot = v;
            sum_sq += v * v;
        }
        let norm = sum_sq.sqrt();
        for slot in row.iter_mut() {
            *slot /= norm;
        }
    }
    let mut bytes = Vec::with_capacity(dirs.len() * 4);
    for v in dirs {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn usize_of(v: &Value) -> usize {
    usize::try_from(v.as_u64().expect("integer")).expect("usize")
}

fn u32_of(v: &Value) -> u32 {
    u32::try_from(v.as_u64().expect("u32")).expect("u32")
}

#[expect(clippy::cast_possible_truncation, reason = "JSON scale is f32")]
fn f32_of(v: &Value) -> f32 {
    v.as_f64().expect("f64") as f32
}

/// The C's own GPU-vs-reference bound (`ds4.c` ~69222): `2e-3 + 1e-4 * |c|`.
fn end_to_end_bound(c: f32) -> f32 {
    2e-3 + 1e-4 * c.abs()
}

fn check_case_against_oracle(label: &str, name: &str, target: &Value, got: &[f32]) -> (f32, f32) {
    let want_argmax = u32_of(&target["argmax"]);
    let got_argmax = host_argmax(got);
    assert_eq!(
        got_argmax, want_argmax,
        "{label} {name}: argmax {got_argmax} != oracle {want_argmax}"
    );
    let mut worst_diff = 0.0_f32;
    let mut worst_ratio = 0.0_f32;
    for entry in target["top"].as_array().expect("top") {
        let id = usize_of(&entry[0]);
        let want = f32::from_bits(u32_of(&entry[1]));
        let d = (got[id] - want).abs();
        let bound = end_to_end_bound(want);
        let ratio = d / bound;
        assert!(
            got[id].is_finite() && d <= bound,
            "{label} {name} id {id}: got {} want {want} (|d|={d:.3e} > bound={bound:.3e})",
            got[id]
        );
        worst_diff = worst_diff.max(d);
        worst_ratio = worst_ratio.max(ratio);
    }
    (worst_diff, worst_ratio)
}

fn run_metal_prefill(g: &mut Graph, n_vocab: usize, tokens: &[u32]) -> Vec<f32> {
    g.reset();
    let mut logits = vec![0.0_f32; n_vocab];
    g.forward(tokens, Out::Last(&mut logits))
        .expect("Graph::forward prefill");
    logits
}

fn run_metal_decode(g: &mut Graph, n_vocab: usize, tokens: &[u32]) -> Vec<f32> {
    g.reset();
    let mut logits = vec![0.0_f32; n_vocab];
    for (i, &tok) in tokens.iter().enumerate() {
        if i + 1 == tokens.len() {
            g.forward(&[tok], Out::Last(&mut logits))
                .expect("Graph::forward decode last");
        } else {
            g.forward(&[tok], Out::None).expect("Graph::forward decode");
        }
    }
    logits
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn verify_decode_against_oracle(label: &str) {
    let Some((c, m, w)) = q4k_bundle() else {
        return;
    };
    let fx = steer_fixture();
    let vec_bytes = synthetic_vector_bytes();
    assert_eq!(
        short_sha1_hex(&vec_bytes),
        fx["sha1_12"].as_str().expect("sha1_12"),
        "synthetic steering vector digest mismatch"
    );
    let tokens: Vec<u32> = fx["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(u32_of)
        .collect();
    let n_vocab = m.config().n_vocab;
    let mut g = Graph::new(c, w, m, 256, 32).expect("Graph::new");
    let mut unsteered_logits: Option<Vec<f32>> = None;

    for case in fx["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        let attn = f32_of(&case["attn_scale"]);
        let ffn = f32_of(&case["ffn_scale"]);
        if name == "unsteered" {
            g.set_steering(None).expect("clear steering");
        } else {
            let cfg = SteeringConfig::from_bytes(&vec_bytes, N_TRUNK, N_EMBD, attn, ffn)
                .expect("SteeringConfig");
            g.set_steering(Some(&cfg)).expect("set_steering");
        }
        let got = run_metal_decode(&mut g, n_vocab, &tokens);
        let (wd, wr) = check_case_against_oracle(label, name, &case["decode"], &got);
        if name == "unsteered" {
            unsteered_logits = Some(got);
        } else if let Some(ref base) = unsteered_logits {
            let shift = max_abs_diff(&got, base);
            assert!(
                shift > 0.1,
                "{label} {name}: steered logits did not shift significantly (max_diff={shift:.3e})"
            );
            println!(
                "{label} {name}: worst_diff={wd:.3e} ratio={wr:.4} shift_vs_unsteered={shift:.3e}"
            );
        }
    }
}

#[test]
fn metal_steering_matches_c_metal_oracle() {
    let Some((c, m, w)) = q4k_bundle() else {
        return;
    };
    let fx = steer_fixture();
    let vec_bytes = synthetic_vector_bytes();
    assert_eq!(
        short_sha1_hex(&vec_bytes),
        fx["sha1_12"].as_str().expect("sha1_12"),
        "synthetic steering vector digest mismatch"
    );
    let tokens: Vec<u32> = fx["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(u32_of)
        .collect();
    let n_vocab = m.config().n_vocab;
    let mut g = Graph::new(c, w, m, 256, 32).expect("Graph::new");

    let mut unsteered_prefill: Option<Vec<f32>> = None;
    let mut unsteered_decode: Option<Vec<f32>> = None;

    for case in fx["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        let attn = f32_of(&case["attn_scale"]);
        let ffn = f32_of(&case["ffn_scale"]);
        if name == "unsteered" {
            g.set_steering(None).expect("clear steering");
        } else {
            let cfg = SteeringConfig::from_bytes(&vec_bytes, N_TRUNK, N_EMBD, attn, ffn)
                .expect("SteeringConfig");
            g.set_steering(Some(&cfg)).expect("set_steering");
        }

        let got_prefill = run_metal_prefill(&mut g, n_vocab, &tokens);
        let (pd, pr) =
            check_case_against_oracle("metal_prefill", name, &case["prefill"], &got_prefill);

        let got_decode = run_metal_decode(&mut g, n_vocab, &tokens);
        let (dd, dr) =
            check_case_against_oracle("metal_decode", name, &case["decode"], &got_decode);

        if name == "unsteered" {
            println!("metal_prefill unsteered: worst_diff={pd:.3e} ratio={pr:.4}");
            println!("metal_decode  unsteered: worst_diff={dd:.3e} ratio={dr:.4}");
            unsteered_prefill = Some(got_prefill);
            unsteered_decode = Some(got_decode);
        } else {
            let p_shift = max_abs_diff(&got_prefill, unsteered_prefill.as_ref().unwrap());
            let d_shift = max_abs_diff(&got_decode, unsteered_decode.as_ref().unwrap());
            assert!(
                p_shift > 0.1 && d_shift > 0.1,
                "{name}: steered logits did not shift significantly (prefill={p_shift:.3e}, decode={d_shift:.3e})"
            );
            println!("metal_prefill {name}: worst_diff={pd:.3e} ratio={pr:.4} shift={p_shift:.3e}");
            println!("metal_decode  {name}: worst_diff={dd:.3e} ratio={dr:.4} shift={d_shift:.3e}");
        }
    }

    // Also verify T=1 decode with PLANK_QWEN4_DECODE_FUSIONS=1 (r_alt ping-pong) in a child process.
    let exe = std::env::current_exe().expect("test binary");
    let out = std::process::Command::new(&exe)
        .args([
            "--ignored",
            "--exact",
            "metal_steering_decode_fusions_child",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("PLANK_QWEN4_DECODE_FUSIONS", "1")
        .output()
        .expect("spawn decode_fusions child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stdout.contains("1 passed"),
        "decode_fusions child failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    for line in stdout.lines() {
        if line.starts_with("metal_decode_fused") {
            println!("{line}");
        }
    }
}

#[test]
#[ignore = "child of metal_steering_matches_c_metal_oracle with PLANK_QWEN4_DECODE_FUSIONS=1"]
fn metal_steering_decode_fusions_child() {
    assert!(
        decode_fusions_enabled(),
        "PLANK_QWEN4_DECODE_FUSIONS=1 must be active in child"
    );
    verify_decode_against_oracle("metal_decode_fused");
}

#[test]
fn cpu_and_metal_steering_agree() {
    let Some((ctx, model, weights)) = q4k_bundle() else {
        return;
    };
    let fx = steer_fixture();
    let vec_bytes = synthetic_vector_bytes();
    let tokens: Vec<u32> = fx["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(u32_of)
        .collect();
    let both_case = fx["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|case| case["name"] == "both")
        .expect("both case");

    let cfg_both = SteeringConfig::from_bytes(&vec_bytes, N_TRUNK, N_EMBD, 0.5, 1.5)
        .expect("SteeringConfig both");
    let cfg_zero = SteeringConfig::from_bytes(&vec_bytes, N_TRUNK, N_EMBD, 0.0, 0.0)
        .expect("SteeringConfig zero");

    let scfg = SessionConfig {
        ctx: 256,
        checkpoint_every: 64,
        checkpoints: 3,
    };

    // CPU with `both` (attn=0.5, ffn=1.5).
    let cpu_stepper = CpuStepper::new(Arc::clone(&model), Arc::clone(pool()), None, 256)
        .with_steering(Some(cfg_both.clone()));
    let mut cpu_sess = Session::new(cpu_stepper, scfg).expect("cpu session");
    let cpu_both = cpu_sess
        .prefill(&tokens, &|| false)
        .expect("cpu prefill")
        .expect("cpu logits");

    // Metal with `both` (attn=0.5, ffn=1.5).
    let mut graph = Graph::new(ctx, weights, Arc::clone(&model), 256, 32).expect("Graph::new");
    graph.set_steering(Some(&cfg_both)).expect("set_steering");
    let mut metal_sess = Session::new(MetalStepper::new(graph), scfg).expect("metal session");
    let metal_both = metal_sess
        .prefill(&tokens, &|| false)
        .expect("metal prefill")
        .expect("metal logits");

    assert_eq!(
        host_argmax(&cpu_both),
        host_argmax(&metal_both),
        "CPU and Metal argmax differ on `both`"
    );
    let mut worst_diff = 0.0_f32;
    let mut worst_ratio = 0.0_f32;
    for entry in both_case["prefill"]["top"].as_array().expect("top") {
        let id = usize_of(&entry[0]);
        let diff = (metal_both[id] - cpu_both[id]).abs();
        let bound = end_to_end_bound(cpu_both[id]);
        let ratio = diff / bound;
        assert!(
            metal_both[id].is_finite() && diff <= bound,
            "cpu vs metal `both` id {id}: metal {} cpu {} (|d|={diff:.3e} > bound={bound:.3e})",
            metal_both[id],
            cpu_both[id]
        );
        worst_diff = worst_diff.max(diff);
        worst_ratio = worst_ratio.max(ratio);
    }
    println!(
        "cpu_vs_metal both: worst_diff={worst_diff:.3e} ratio={worst_ratio:.4} argmax={}",
        host_argmax(&cpu_both)
    );

    // Zero-scale CPU must be bit-exact (max_diff == 0.0) to unsteered CPU.
    let mut cpu_unsteered = Session::new(
        CpuStepper::new(Arc::clone(&model), Arc::clone(pool()), None, 256),
        scfg,
    )
    .expect("cpu unsteered");
    let mut cpu_zero = Session::new(
        CpuStepper::new(Arc::clone(&model), Arc::clone(pool()), None, 256)
            .with_steering(Some(cfg_zero)),
        scfg,
    )
    .expect("cpu zero");
    let l_unsteered = cpu_unsteered
        .prefill(&tokens[..4], &|| false)
        .expect("unsteered prefill")
        .expect("logits");
    let l_zero = cpu_zero
        .prefill(&tokens[..4], &|| false)
        .expect("zero prefill")
        .expect("logits");
    let zero_diff = max_abs_diff(&l_unsteered, &l_zero);
    assert_eq!(
        zero_diff, 0.0,
        "CPU (0.0, 0.0) steering must be bit-exact to unsteered CPU"
    );
    for (i, (a, b)) in l_unsteered.iter().zip(l_zero.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "bit mismatch at vocab {i}");
    }
}

#[test]
fn metal_session_snapshot_refuses_mismatched_steering_variant() {
    let Some((c, m, w)) = q4k_bundle() else {
        return;
    };
    let fx = steer_fixture();
    let vec_bytes = synthetic_vector_bytes();
    let tokens: Vec<u32> = fx["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(u32_of)
        .collect();
    let cfg_ffn = SteeringConfig::from_bytes(&vec_bytes, N_TRUNK, N_EMBD, 0.0, 2.0)
        .expect("SteeringConfig ffn=2.0");
    let scfg = SessionConfig {
        ctx: 256,
        checkpoint_every: 64,
        checkpoints: 3,
    };

    let mut g_src = Graph::new(Arc::clone(&c), Arc::clone(&w), Arc::clone(&m), 256, 32)
        .expect("Graph::new src");
    g_src.set_steering(Some(&cfg_ffn)).expect("set_steering");
    let mut src = Session::new(MetalStepper::new(g_src), scfg).expect("src session");
    src.prefill(&tokens[..12], &|| false).expect("src prefill");
    let blob = src.snapshot().expect("src snapshot");

    // Restore into unsteered session must fail.
    let g_unsteered = Graph::new(Arc::clone(&c), Arc::clone(&w), Arc::clone(&m), 256, 32)
        .expect("Graph::new unsteered");
    let mut unsteered =
        Session::new(MetalStepper::new(g_unsteered), scfg).expect("unsteered session");
    let err = unsteered.restore(&blob).unwrap_err();
    assert!(
        err.to_string().contains("steering variant"),
        "expected steering variant mismatch error, got: {err}"
    );
    assert!(unsteered.tokens().is_empty());

    // Restore into matching ffn=2.0 session succeeds and produces identical next-token logits.
    let mut g_match = Graph::new(c, w, m, 256, 32).expect("Graph::new match");
    g_match.set_steering(Some(&cfg_ffn)).expect("set_steering");
    let mut matching = Session::new(MetalStepper::new(g_match), scfg).expect("matching session");
    matching.restore(&blob).expect("matching restore");

    let want_next = src.step(tokens[12]).expect("src step");
    let got_next = matching.step(tokens[12]).expect("matching step");
    let diff = max_abs_diff(&want_next, &got_next);
    assert_eq!(
        diff, 0.0,
        "restored matching steered session must produce identical next-token logits (diff={diff:.3e})"
    );
}
