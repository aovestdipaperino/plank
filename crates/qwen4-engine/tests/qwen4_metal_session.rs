// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `Session<MetalStepper>` end-to-end tests: checkpoint/truncate/replay,
//! snapshot/restore, cross-backend CPU <-> Metal snapshots, and checkpoint
//! byte accounting.
//!
//! Run with `--test-threads=1`: holds resident Metal weights on the GPU.

#![cfg(all(feature = "metal", target_os = "macos"))]

mod qwen4_common;

use std::sync::{Arc, OnceLock};

use qwen4_common::{fixture, q4k_path};
use qwen4_engine::metal::Context;
use qwen4_engine::metal::qwen4::graph::Graph;
use qwen4_engine::metal::qwen4::stepper::MetalStepper;
use qwen4_engine::metal::qwen4::weights::Weights;
use qwen4_engine::qwen4::model::Model;
use qwen4_engine::qwen4::pool::Pool;
use qwen4_engine::qwen4::session::{CpuStepper, Session, SessionConfig, Stepper, argmax};
use serde_json::Value;

const CFG: SessionConfig = SessionConfig {
    ctx: 256,
    checkpoint_every: 8,
    checkpoints: 3,
};

fn never() -> bool {
    false
}

fn pool() -> &'static Arc<Pool> {
    static POOL: OnceLock<Arc<Pool>> = OnceLock::new();
    POOL.get_or_init(|| Arc::new(Pool::new(0)))
}

fn logits_fixture() -> &'static Value {
    static FX: OnceLock<Value> = OnceLock::new();
    FX.get_or_init(|| fixture("logits.json"))
}

fn case_ids(name: &str) -> Vec<u32> {
    logits_fixture()["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|c| c["name"] == name && c["file"] == "Q4K")
        .expect("case")["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(|v| u32::try_from(v.as_u64().expect("token")).expect("u32"))
        .collect()
}

fn ctx() -> Option<Arc<Context>> {
    static CTX: OnceLock<Option<Arc<Context>>> = OnceLock::new();
    CTX.get_or_init(|| match Context::new() {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("skipping Metal session tests: {e}");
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

fn metal_session(c: &Arc<Context>, w: &Arc<Weights>, m: &Arc<Model>) -> Session<MetalStepper> {
    let g =
        Graph::new(Arc::clone(c), Arc::clone(w), Arc::clone(m), CFG.ctx, 2).expect("Graph::new");
    Session::new(MetalStepper::new(g), CFG).expect("Session::new")
}

fn cpu_session(m: &Arc<Model>) -> Session<CpuStepper> {
    let s = CpuStepper::new(Arc::clone(m), Arc::clone(pool()), None, CFG.ctx);
    Session::new(s, CFG).expect("Session::new")
}

type Span = (usize, bool);

fn feed<S: Stepper>(s: &mut Session<S>, ids: &[u32], spans: &[Span]) {
    let mut a = 0;
    for &(len, is_step) in spans {
        if is_step {
            assert_eq!(len, 1);
            s.step(ids[a]).expect("step");
        } else {
            s.prefill(&ids[a..a + len], &never).expect("prefill");
        }
        a += len;
    }
}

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

fn end_to_end_bound(c: f32) -> f32 {
    2e-3 + 1e-4 * c.abs()
}

fn check_logits_close(label: &str, got: &[f32], reference: &[f32]) -> f32 {
    assert_eq!(got.len(), reference.len(), "{label}: length mismatch");
    let mut worst_ratio = 0.0f32;
    for (i, (&g, &r)) in got.iter().zip(reference).enumerate() {
        let d = (g - r).abs();
        let bound = end_to_end_bound(r);
        let ratio = d / bound;
        assert!(
            g.is_finite() && d <= bound,
            "{label}[{i}]: got {g} vs ref {r} (|d|={d:.3e} > bound={bound:.3e})"
        );
        worst_ratio = worst_ratio.max(ratio);
    }
    let mut top1 = f32::NEG_INFINITY;
    let mut top2 = f32::NEG_INFINITY;
    for &v in reference {
        if v > top1 {
            top2 = top1;
            top1 = v;
        } else if v > top2 {
            top2 = v;
        }
    }
    if top1 - top2 > 2.0 * end_to_end_bound(top1) {
        assert_eq!(argmax(got), argmax(reference), "{label}: argmax");
    }
    worst_ratio
}

#[test]
fn metal_truncate_then_continue_equals_fresh() {
    let Some((c, m, w)) = q4k_bundle() else {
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
        let mut s = metal_session(&c, &w, &m);
        feed(&mut s, &ids, &spans);
        assert_eq!(s.tokens().len(), 40);
        let depths = s.checkpoint_depths();
        assert_eq!(s.truncate(n).expect("truncate"), n);
        let replay = s.last_replay();
        let got = s
            .prefill(&ids[40..44], &never)
            .expect("continue")
            .expect("logits");

        let mut fresh = metal_session(&c, &w, &m);
        feed(&mut fresh, &ids, &clip(&spans, n));
        let want = fresh
            .prefill(&ids[40..44], &never)
            .expect("fresh")
            .expect("logits");

        assert!(
            bits_equal(&got, &want),
            "metal truncate n={n}: logits differ from fresh run"
        );
        assert_eq!(s.tokens(), fresh.tokens(), "n={n}");
        println!("metal truncate n={n}: ckpts={depths:?} replayed={replay} bit-identical");
    }
}

#[test]
fn metal_restore_then_step_equals_uninterrupted() {
    let Some((c, m, w)) = q4k_bundle() else {
        return;
    };
    let chat = case_ids("chat");
    let mut uninterrupted = metal_session(&c, &w, &m);
    feed(&mut uninterrupted, &chat, &[(13, false), (17, false)]);

    let blob = uninterrupted.snapshot().expect("metal snapshot");
    let mut restored = metal_session(&c, &w, &m);
    restored.restore(&blob).expect("metal restore");

    for &tok in &chat[30..36] {
        let la = uninterrupted.step(tok).expect("uninterrupted step");
        let lb = restored.step(tok).expect("restored step");
        assert!(
            bits_equal(&la, &lb),
            "metal restore step at {} differs from uninterrupted",
            uninterrupted.tokens().len() - 1
        );
    }
    println!(
        "metal_restore_then_step_equals_uninterrupted: 6 steps after restore at 30 bit-identical"
    );
}

#[test]
fn snapshots_cross_backends() {
    let Some((c, m, w)) = q4k_bundle() else {
        return;
    };
    let cfg = m.config();
    let chat = case_ids("chat");

    // 1. CPU snapshot -> Metal restore.
    let mut cpu_orig = cpu_session(&m);
    feed(&mut cpu_orig, &chat, &[(13, false), (17, false)]);
    let cpu_blob = cpu_orig.snapshot().expect("cpu snapshot");

    let mut gpu_from_cpu = metal_session(&c, &w, &m);
    gpu_from_cpu
        .restore(&cpu_blob)
        .expect("restore cpu snapshot into metal");

    // Verify K/V rows read back from the GPU equal the CPU KvF16 bit for bit.
    let rows = cpu_orig.tokens().len();
    for il in 0..cfg.n_trunk() {
        if !cfg.is_linear(il) {
            let gpu_kv = gpu_from_cpu.stepper().download_kv(il, rows);
            let cpu_kv = &cpu_orig.stepper().state().kv[il];
            assert_eq!(gpu_kv.k, cpu_kv.k, "cpu->metal layer {il} k bits");
            assert_eq!(gpu_kv.v, cpu_kv.v, "cpu->metal layer {il} v bits");
            assert_eq!(
                gpu_kv.idx_k.len(),
                cpu_kv.idx_k.len(),
                "cpu->metal layer {il} idx_k len"
            );
            assert!(
                bits_equal(&gpu_kv.idx_k, &cpu_kv.idx_k),
                "cpu->metal layer {il} idx_k bits"
            );
            assert_eq!(
                gpu_kv.block_k, cpu_kv.block_k,
                "cpu->metal layer {il} block_k bits"
            );
        }
    }

    let mut worst_c2g = 0.0f32;
    for (i, &tok) in chat[30..36].iter().enumerate() {
        let lc = cpu_orig.step(tok).expect("cpu step");
        let lg = gpu_from_cpu.step(tok).expect("gpu step");
        worst_c2g = worst_c2g.max(check_logits_close(
            &format!("cpu->metal step {i}"),
            &lg,
            &lc,
        ));
    }

    // 2. Metal snapshot -> CPU restore.
    let mut gpu_orig = metal_session(&c, &w, &m);
    feed(&mut gpu_orig, &chat, &[(13, false), (17, false)]);
    let gpu_blob = gpu_orig.snapshot().expect("metal snapshot");

    let mut cpu_from_gpu = cpu_session(&m);
    cpu_from_gpu
        .restore(&gpu_blob)
        .expect("restore metal snapshot into cpu");

    for il in 0..cfg.n_trunk() {
        if !cfg.is_linear(il) {
            let gpu_kv = gpu_orig.stepper().download_kv(il, rows);
            let cpu_kv = &cpu_from_gpu.stepper().state().kv[il];
            assert_eq!(cpu_kv.k, gpu_kv.k, "metal->cpu layer {il} k bits");
            assert_eq!(cpu_kv.v, gpu_kv.v, "metal->cpu layer {il} v bits");
            assert!(
                bits_equal(&cpu_kv.idx_k, &gpu_kv.idx_k),
                "metal->cpu layer {il} idx_k bits"
            );
            assert_eq!(
                cpu_kv.block_k, gpu_kv.block_k,
                "metal->cpu layer {il} block_k bits"
            );
        }
    }

    let mut worst_g2c = 0.0f32;
    for (i, &tok) in chat[30..36].iter().enumerate() {
        let lg = gpu_orig.step(tok).expect("gpu step");
        let lc = cpu_from_gpu.step(tok).expect("cpu step");
        worst_g2c = worst_g2c.max(check_logits_close(
            &format!("metal->cpu step {i}"),
            &lc,
            &lg,
        ));
    }

    println!(
        "snapshots_cross_backends: K/V bit-exact on all 10 attention layers; \
         cpu->metal worst_ratio={worst_c2g:.4}, metal->cpu worst_ratio={worst_g2c:.4}"
    );
}

#[test]
fn metal_checkpoint_bytes() {
    let Some((c, m, w)) = q4k_bundle() else {
        return;
    };
    let cpu = CpuStepper::new(Arc::clone(&m), Arc::clone(pool()), None, CFG.ctx);
    let gpu = MetalStepper::new(Graph::new(c, w, m, CFG.ctx, 2).expect("Graph::new"));
    assert_eq!(gpu.ckpt_bytes(), cpu.ckpt_bytes());
    println!("metal_checkpoint_bytes: {} bytes", gpu.ckpt_bytes());
}

#[test]
fn metal_truncate_then_continue_equals_fresh_chunked() {
    let Some((c, m, w)) = q4k_bundle() else {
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

    let chunked_session = || {
        let g = Graph::new(Arc::clone(&c), Arc::clone(&w), Arc::clone(&m), CFG.ctx, 16)
            .expect("Graph::new chunked");
        Session::new(MetalStepper::new(g), CFG).expect("Session::new")
    };

    for n in [0usize, 5, 13, 20, 24, 26, 39] {
        let mut s = chunked_session();
        feed(&mut s, &ids, &spans);
        assert_eq!(s.tokens().len(), 40);
        let depths = s.checkpoint_depths();
        assert_eq!(s.truncate(n).expect("truncate"), n);
        let replay = s.last_replay();
        let got = s
            .prefill(&ids[40..44], &never)
            .expect("continue")
            .expect("logits");

        let mut fresh = chunked_session();
        feed(&mut fresh, &ids, &clip(&spans, n));
        let want = fresh
            .prefill(&ids[40..44], &never)
            .expect("fresh")
            .expect("logits");

        assert!(
            bits_equal(&got, &want),
            "metal chunked truncate n={n}: logits differ from fresh run"
        );
        assert_eq!(s.tokens(), fresh.tokens(), "n={n}");
        println!("metal chunked truncate n={n}: ckpts={depths:?} replayed={replay} bit-identical");
    }

    // Different span split ([24, 1, 1, 1, 1, 12] vs [13, 11, 1, 1, 1, 1, 12]):
    // runs through different chunk boundaries (16+8 vs 13+11), so it stays
    // within the end-to-end bound without being required to be bit-identical.
    let mut s_orig = chunked_session();
    feed(&mut s_orig, &ids, &spans);
    let orig_out = s_orig
        .prefill(&ids[40..44], &never)
        .expect("orig")
        .expect("logits");

    let alt_spans: Vec<Span> = [
        (24, false),
        (1, true),
        (1, true),
        (1, true),
        (1, true),
        (12, false),
    ]
    .into_iter()
    .collect();
    let mut s_alt = chunked_session();
    feed(&mut s_alt, &ids, &alt_spans);
    let alt_out = s_alt
        .prefill(&ids[40..44], &never)
        .expect("alt")
        .expect("logits");

    let ratio = check_logits_close("chunked split [24,..] vs [13,11,..]", &alt_out, &orig_out);
    println!(
        "metal chunked different split: ratio={ratio:.4} bit_identical={}",
        bits_equal(&alt_out, &orig_out)
    );
}
