//! Metal against the scalar reference and llama.cpp on the real files.
//! Ignored: needs `INKLING_MAINLINE_GGUF` and a Metal device (prints
//! SKIPPED without one). Only the mainline (`Q8_0`) file is run here. The
//! unsloth (BF16 dense, NVFP4 and BF16 experts) file is run on Metal by
//! `decode_oracle.rs`: its candle prefill of the prompt (step 0 of that
//! comparison, against the scalar) and 63 decode-graph steps, with the final
//! K/V and conv state checked against the scalar; no truncate or restore
//! replay is run on it (that is mainline only, in `decode_oracle.rs` too),
//! and none of these tests compares it with llama.cpp (which rejects it).
//! `cargo test --release -p inkling-engine --features candle --test session_oracle -- --ignored --nocapture --test-threads 1`

#![cfg(all(feature = "candle", target_os = "macos"))]

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use candle_core::Device;
use flint_engine::file::GgufFile;
use inkling_engine::fixture::{Fixtures, rel_rms};
use inkling_engine::prefill::{DenseMode, DevState, PrefillModel, PrefillTrace};
use inkling_engine::reflayer0::{Emulate, GgufSource};
use inkling_engine::refmodel::{RefModel, Taps, Want};
use inkling_engine::state::State;
use inkling_engine::weights::Weights;

/// The Metal prefill's last-token logits against llama.cpp's `result_output`:
/// measured 2.980e-2 with the f32 `Q8_0` prefill (2026-11-27, llama.cpp
/// 46f4da2, M-series GPU; 2.978e-2 before, with candle's half-weight
/// matmul), the same as the scalar pass's 2.980e-2 (`forward_oracle.rs`
/// `TOL_LOGITS`); gate about 2x. Flip-dominated, as there.
const TOL_PREFILL_REAL: f64 = 6.0e-2;

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn open(var: &str) -> (GgufFile, Weights) {
    let p = PathBuf::from(std::env::var(var).unwrap_or_else(|_| panic!("set {var}")));
    let f = GgufFile::open(&p).unwrap();
    let w = Weights::new(f.header.clone()).unwrap();
    (f, w)
}

fn metal() -> Option<Device> {
    match Device::new_metal(0) {
        Ok(d) => Some(d),
        Err(e) => {
            println!("SKIPPED: no Metal device ({e})");
            None
        }
    }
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

#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF and a Metal device"]
fn metal_prefill_matches_result_output() {
    let Some(dev) = metal() else { return };
    let fx = Fixtures::load(&dir()).unwrap();
    let (f, w) = open("INKLING_MAINLINE_GGUF");
    let p = PrefillModel::new(&f, &w.cfg, &dev).unwrap();
    let mut st = DevState::new(&w.cfg, 64, &dev).unwrap();
    let got = p.forward(&mut st, &fx.tokens).unwrap();
    let e = rel_rms(&got, &fx.tensor("result_output").unwrap().data);
    println!(
        "metal prefill vs result_output {e:.3e}, argmax {}",
        argmax(&got)
    );
    assert_eq!(argmax(&got), 149_879);
    assert!(e <= TOL_PREFILL_REAL, "{e:.3e}");
}

/// The Metal prefill's last-token logits against the plain f32 scalar pass
/// on the same file, the 16-token oracle prompt: measured 6.501e-7 with
/// argmax equal (2026-11-27, M-series GPU); gate about 2x. Before the f32
/// `Q8_0` prefill (candle's `kernel_mul_mm_q8_0_f32`, weights rounded to
/// half) it was 9.869e-5.
const TOL_PREFILL_VS_SCALAR_LOGITS: f64 = 1.3e-6;

/// Every slot's and every token's K and V rows against the scalar pass, one
/// common gate: measured worst token 2.349e-6 (slot 44, token 14; worst
/// slot as a whole 1.1e-6, slots 43 and 44), gate about 2x. Before the f32
/// `Q8_0` prefill every slot sat at 1.5e-4 to 2.6e-4, with slot 22 at
/// 1.5e-3 (token 7) and slot 23 at 6.0e-4; both are now at baseline (4.3e-7
/// and 6.7e-7), so the half-rounded weights were the cause, and the router
/// picks agree with the scalar pass on every `(slot, token)`.
const TOL_PREFILL_VS_SCALAR_KV: f64 = 5.0e-6;

/// The F32-dense counter-run against the native `Q8_0` kernel path: logits
/// measured 1.006e-6, gate about 2x.
const TOL_F32_DENSE_LOGITS: f64 = 2.0e-6;

/// The same, worst slot K/V: measured 2.266e-6 (slot 23), gate about 2x.
const TOL_F32_DENSE_KV: f64 = 4.5e-6;

/// One prefill: logits, every slot's K and V, the router trace.
struct Pass {
    logits: Vec<f32>,
    kv: Vec<(Vec<f32>, Vec<f32>)>,
    trace: PrefillTrace,
}

fn prefill(f: &GgufFile, w: &Weights, dev: &Device, mode: DenseMode, tokens: &[i32]) -> Pass {
    let p = PrefillModel::with_dense(f, &w.cfg, dev, mode).unwrap();
    let mut ds = DevState::new(&w.cfg, 64, dev).unwrap();
    let (logits, trace) = p.forward_traced(&mut ds, tokens).unwrap();
    let kv = (0..w.cfg.slots).map(|s| ds.kv_host(s).unwrap()).collect();
    Pass { logits, kv, trace }
}

/// The gap between the 8th and 9th best biased router scores.
fn gap(scores: &[f32], k: usize) -> f32 {
    let mut s = scores.to_vec();
    s.sort_by(|a, b| b.total_cmp(a));
    s[k - 1] - s[k]
}

/// The Metal prefill against the plain f32 scalar pass on the same file:
/// logits, argmax, every slot's and token's K/V, and the routed experts of
/// every `(slot, token)`.
#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF and a Metal device"]
#[expect(
    clippy::many_single_char_names,
    reason = "the file's other tests' names"
)]
fn metal_prefill_matches_the_scalar_reference() {
    let Some(dev) = metal() else { return };
    let fx = Fixtures::load(&dir()).unwrap();
    let (f, w) = open("INKLING_MAINLINE_GGUF");
    let c = &w.cfg;
    let got = prefill(&f, &w, &dev, DenseMode::Native, &fx.tokens);
    let src = GgufSource::new(&f);
    let r = RefModel::new(c, &src, Emulate::default()).unwrap();
    let mut st = State::new(c, 64).unwrap();
    let mut taps = Taps {
        trace_slots: (0..c.slots).collect(),
        ..Taps::default()
    };
    let want = r
        .forward(&mut st, &fx.tokens, Want::Last, Some(&mut taps))
        .unwrap()
        .remove(0);
    let e = rel_rms(&got.logits, &want);
    let kv_w = c.kv_heads * c.head_dim;
    let t_n = fx.tokens.len();
    let (mut slot_line, mut worst_kv, mut worst_at) = (String::new(), 0f64, (0, 0));
    let mut flips = Vec::new();
    let mut min_gap = (f32::INFINITY, 0, 0);
    for slot in 0..c.slots {
        let (k, v) = &got.kv[slot];
        let ekv = rel_rms(k, &st.slots[slot].k).max(rel_rms(v, &st.slots[slot].v));
        write!(slot_line, " {slot}:{ekv:.1e}").unwrap();
        for t in 0..t_n {
            let rows = t * kv_w..(t + 1) * kv_w;
            let et = rel_rms(&k[rows.clone()], &st.slots[slot].k[rows.clone()])
                .max(rel_rms(&v[rows.clone()], &st.slots[slot].v[rows]));
            if et > worst_kv {
                (worst_kv, worst_at) = (et, (slot, t));
            }
            let mut ours: Vec<usize> = got.trace.routes[slot][t].iter().map(|p| p.0).collect();
            let mut theirs: Vec<usize> = taps.traces[&slot].routes[t].iter().map(|p| p.0).collect();
            ours.sort_unstable();
            theirs.sort_unstable();
            let g = gap(&got.trace.scores[slot][t], c.experts_used);
            if g < min_gap.0 {
                min_gap = (g, slot, t);
            }
            if ours != theirs {
                flips.push((slot, t, g));
            }
        }
    }
    println!("metal prefill vs scalar, per slot worst of K/V:{slot_line}");
    println!(
        "metal prefill vs scalar: worst token K/V {worst_kv:.3e} at (slot, token) {worst_at:?}"
    );
    println!(
        "metal prefill vs scalar: logits {e:.3e}, argmax {} / {}",
        argmax(&got.logits),
        argmax(&want)
    );
    println!("router picks differing from the scalar (slot, token, 8th-9th score gap): {flips:?}");
    println!(
        "smallest 8th-9th router score gap over every (slot, token): {:.3e} at {:?}",
        min_gap.0,
        (min_gap.1, min_gap.2)
    );
    assert_eq!(argmax(&got.logits), argmax(&want));
    assert!(e <= TOL_PREFILL_VS_SCALAR_LOGITS, "logits {e:.3e}");
    // no (slot, token) routes differently from the scalar pass. The closest
    // call measured is a 6.929e-6 gap between the 8th and 9th biased scores
    // (slot 20, token 7), against router-score differences that the 6.5e-7
    // logits and 2.3e-6 K/V figures put far below it; a flip here is a new
    // fact to diagnose (pin it with its gap, as `forward_oracle.rs` does),
    // not noise to absorb.
    assert!(flips.is_empty(), "router flips {flips:?}");
    assert!(
        worst_kv <= TOL_PREFILL_VS_SCALAR_KV,
        "K/V {worst_kv:.3e} at (slot, token) {worst_at:?}"
    );
}

/// The counter-experiment: every dense weight dequantized to F32 on the
/// host (`DenseMode::F32`) against the native `Q8_0` kernel path. Both hold
/// the weights in f32, so they differ by summation order only.
#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF and a Metal device"]
fn metal_prefill_with_f32_dense_weights_matches_the_native_path() {
    let Some(dev) = metal() else { return };
    let fx = Fixtures::load(&dir()).unwrap();
    let (f, w) = open("INKLING_MAINLINE_GGUF");
    let native = prefill(&f, &w, &dev, DenseMode::Native, &fx.tokens);
    let dense = prefill(&f, &w, &dev, DenseMode::F32, &fx.tokens);
    let e = rel_rms(&native.logits, &dense.logits);
    let mut line = String::new();
    let mut worst = 0f64;
    for slot in 0..w.cfg.slots {
        let ((ka, va), (kb, vb)) = (&native.kv[slot], &dense.kv[slot]);
        let ekv = rel_rms(ka, kb).max(rel_rms(va, vb));
        worst = worst.max(ekv);
        write!(line, " {slot}:{ekv:.1e}").unwrap();
    }
    let picks_differ = (0..w.cfg.slots)
        .flat_map(|s| (0..fx.tokens.len()).map(move |t| (s, t)))
        .filter(|(s, t)| {
            let set = |p: &Pass| {
                let mut v: Vec<usize> = p.trace.routes[*s][*t].iter().map(|r| r.0).collect();
                v.sort_unstable();
                v
            };
            set(&native) != set(&dense)
        })
        .collect::<Vec<_>>();
    println!("native vs F32 dense, per slot worst of K/V:{line}");
    println!(
        "native vs F32 dense: logits {e:.3e}, worst slot K/V {worst:.3e}, router picks differing {picks_differ:?}"
    );
    assert!(picks_differ.is_empty(), "{picks_differ:?}");
    assert!(e <= TOL_F32_DENSE_LOGITS, "logits {e:.3e}");
    assert!(worst <= TOL_F32_DENSE_KV, "K/V {worst:.3e}");
}
