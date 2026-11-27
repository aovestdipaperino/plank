//! Metal against the scalar reference and llama.cpp on the real files.
//! Ignored: needs `INKLING_MAINLINE_GGUF` (and `INKLING_UNSLOTH_GGUF` for
//! the unsloth tests) and a Metal device (prints the device's name, or
//! SKIPPED without one). The prefill tests run the mainline (`Q8_0`) file
//! only. Rungs 3 and 4 run through the public API (`InklingModel`,
//! `Session`) on both files: mainline's 64 greedy tokens against llama.cpp,
//! unsloth's against its own scalar reference (llama.cpp rejects that
//! file), unsloth against mainline on Metal, and a truncate-and-continue on
//! each file against its uninterrupted run.
//! `cargo test --release -p inkling-engine --features candle --test session_oracle -- --ignored --nocapture --test-threads 1`

#![cfg(all(feature = "candle", target_os = "macos"))]

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use candle_core::Device;
use flint_engine::file::GgufFile;
use inkling_engine::InklingModel;
use inkling_engine::fixture::{Fixtures, Generated, rel_rms};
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

/// Whether this run's sessions keep an f16 K/V cache (`INKLING_KV_F16=1`,
/// `spec_d_gates.sh <label> f16`). The f16 runs have their own logits and
/// state gates below; the token gates are the same. The prefill-set tests
/// build an f32 `DevState` of their own and are not part of the f16 set.
fn kv_f16() -> bool {
    std::env::var("INKLING_KV_F16").as_deref() == Ok("1")
}

/// The cache type a session built here must have, so an f16 gate never
/// measures an f32 run (or the reverse).
fn check_kv(b: &inkling_engine::metalbackend::MetalBackend<'_>) {
    use inkling_engine::prefill::KvType;
    let want = if kv_f16() { KvType::F16 } else { KvType::F32 };
    assert_eq!(b.state().kv, want, "the backend's K/V cache type");
    println!("K/V cache: {want:?}");
}

/// `f16` when this run keeps an f16 cache, else `f32`.
fn tol(f32_: f64, f16: f64) -> f64 {
    if kv_f16() { f16 } else { f32_ }
}

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn open(var: &str) -> (GgufFile, Weights) {
    let p = PathBuf::from(std::env::var(var).unwrap_or_else(|_| panic!("set {var}")));
    let f = GgufFile::open(&p).unwrap();
    let w = Weights::new(f.header.clone()).unwrap();
    (f, w)
}

/// The first Metal device, its name printed as proof the test ran on it,
/// or `SKIPPED` and `None`.
fn metal() -> Option<Device> {
    use objc2_metal::MTLDevice as _;
    match Device::new_metal(0) {
        Ok(d) => {
            if let Device::Metal(md) = &d {
                let raw: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLDevice> =
                    md.device().as_ref();
                println!("running on Metal device {}", raw.name());
            }
            Some(d)
        }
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

/// The decode graph's routed experts against the scalar pass's, the decode
/// counterpart of the prefill check above: the generate prompt through the
/// Metal prefill, then 63 greedy decode-graph steps, every `(slot, step)`'s
/// picks (`DecodeGraph::last_routes`) against the scalar pass over the same
/// tokens. The router's matvec (`matvec_wide`) sums in another order than
/// the scalar's, so a near-tie between the 8th and 9th scores could flip;
/// the smallest gap seen is printed.
#[expect(
    clippy::many_single_char_names,
    reason = "the file's other tests' names"
)]
fn decode_routes_match_the_scalar(var: &str) {
    use inkling_engine::metalbackend::MetalBackend;
    use inkling_engine::session::Session;
    let g = Generated::load(&dir().join("generate.json")).unwrap();
    let (f, w) = open(var);
    let c = &w.cfg;
    let steps = g.generated.len();
    let mut m = Session::new(MetalBackend::new(&f, c, 128).unwrap()).unwrap();
    check_kv(m.backend());
    let mut l = m.prefill(&g.prompt_tokens).unwrap().to_vec();
    // ours[step - 1][slot]: decode step `step` (1..steps) feeds the token
    // at position prompt.len() + step - 1
    let (mut toks, mut ours) = (Vec::new(), Vec::new());
    for _ in 1..steps {
        let t = i32::try_from(argmax(&l)).unwrap();
        toks.push(t);
        l = m.decode_step(t).unwrap().to_vec();
        ours.push(m.backend().graph().last_routes().unwrap());
    }
    drop(m);
    let src = GgufSource::new(&f);
    let r = RefModel::new(c, &src, Emulate::default()).unwrap();
    let mut st = State::new(c, 128).unwrap();
    let mut taps = Taps {
        trace_slots: (0..c.slots).collect(),
        ..Taps::default()
    };
    let mut all = g.prompt_tokens.clone();
    all.extend(&toks);
    r.forward(&mut st, &all, Want::Last, Some(&mut taps))
        .unwrap();
    let p0 = g.prompt_tokens.len();
    let (mut flips, mut cells) = (Vec::new(), 0usize);
    let mut min_gap = (f32::INFINITY, 0, 0);
    for (i, step_routes) in ours.iter().enumerate() {
        let step = i + 1;
        assert_eq!(step_routes.len(), c.slots);
        for (slot, sr) in step_routes.iter().enumerate() {
            let mut mine = sr.ids.clone();
            mine.sort_unstable();
            mine.dedup();
            assert!(
                mine.len() == c.experts_used && mine.iter().all(|e| *e < c.experts),
                "{var}: slot {slot} step {step}: picks {:?}",
                sr.ids
            );
            let mut theirs: Vec<usize> = taps.traces[&slot].routes[p0 + i]
                .iter()
                .map(|p| p.0)
                .collect();
            theirs.sort_unstable();
            let gp = gap(&sr.scores, c.experts_used);
            if gp < min_gap.0 {
                min_gap = (gp, slot, step);
            }
            if mine != theirs {
                flips.push((slot, step, gp));
            }
            cells += 1;
        }
    }
    println!(
        "{var}: decode-graph router picks differing from the scalar (slot, step, 8th-9th score gap) over {cells} (slot, step): {flips:?}"
    );
    println!(
        "{var}: smallest decode 8th-9th router score gap over every (slot, step): {:.3e} at (slot, step) {:?}",
        min_gap.0,
        (min_gap.1, min_gap.2)
    );
    assert_eq!(cells, c.slots * (steps - 1));
    // a flip is a near-tie the wide router's summation order decided
    // differently from the scalar's: a new fact to diagnose with its gap,
    // never a reason to loosen anything
    assert!(flips.is_empty(), "{var}: decode router flips {flips:?}");
}

/// Mainline: every decode-graph `(slot, step)` routes as the scalar pass.
#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF and a Metal device; scalar half takes minutes"]
fn mainline_metal_decode_routes_match_the_scalar_reference() {
    if metal().is_none() {
        return;
    }
    decode_routes_match_the_scalar("INKLING_MAINLINE_GGUF");
}

/// Unsloth: the same.
#[test]
#[ignore = "needs INKLING_UNSLOTH_GGUF and a Metal device; scalar half takes minutes"]
fn unsloth_metal_decode_routes_match_the_scalar_reference() {
    if metal().is_none() {
        return;
    }
    decode_routes_match_the_scalar("INKLING_UNSLOTH_GGUF");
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

// Rungs 3 and 4 through the public API (`InklingModel`, `Session`). Per-case
// gates, each about 2x its own case's measured figure on one Apple GPU (M5
// Max), 2026-11-27, release build. Separate on purpose: the truncation
// cases sit five orders of magnitude below the llama.cpp comparison.

/// Mainline: llama.cpp's top-32 logits at each of the 64 greedy steps
/// against the Metal session's: measured worst 9.822e-2 (step 19), the
/// scalar pass's own figure (`forward_oracle.rs` `TOL_TOP32`), as Metal sits
/// ~1e-6 from the scalar. Smallest top-2 margin among the 64 steps 0.0764
/// (step 49); every token equal.
const TOL_METAL_TOP32: f64 = 2.0e-1;

/// Unsloth: each of the 64 steps' logits, Metal session against the scalar
/// reference session (one decode step per token on both): measured worst
/// 1.397e-6 (step 22), the same as `decode_oracle.rs`'s
/// `TOL_UNSLOTH_LOGITS` measurement; no argmax flip.
const TOL_UNSLOTH_METAL_VS_SCALAR: f64 = 2.8e-6;

// The f16 cache's own gates (`INKLING_KV_F16=1`), each ~2x its figure in
// `spec_d_gates.sh T8-f16 f16` (M5 Max, 2026-11-27, release); flip-dominated
// as `decode_oracle.rs`'s f16 gates (router picks differ from the scalar's
// under f16, and the router-pick gates below fail with it; LAYOUTS.md
// "Optional f16 K/V cache"). The token and pick gates have no f16 twin.

/// Unsloth Metal f16 against the f32 scalar session: measured 2.055e-2
/// (step 63), no argmax flip.
const TOL_UNSLOTH_METAL_VS_SCALAR_F16: f64 = 4.1e-2;
/// Mainline truncations, f16 against f16: measured 3.355e-5 (37), 0 (64),
/// 8.358e-6 (70), 0 (65 then decode).
const TOL_TRUNCATE_MAINLINE_F16: f64 = 6.7e-5;
/// Unsloth: measured 6.056e-3 (37; likely a pick flip in the replay, not
/// verified), 0 (64), 1.018e-5 (70), 0 (65 then decode).
const TOL_TRUNCATE_UNSLOTH_F16: f64 = 1.2e-2;

/// Mainline truncate-and-continue against the uninterrupted Metal run:
/// measured 3.935e-7 (truncate 37), 0 (truncate 64: the replay is the same
/// 64-token prefill chunk as the uninterrupted run), 2.290e-7 (truncate 70).
const TOL_TRUNCATE_MAINLINE: f64 = 8.0e-7;

/// The same on the unsloth file: measured 6.856e-7 (37), 0 (64), 6.603e-7
/// (70).
const TOL_TRUNCATE_UNSLOTH: f64 = 1.4e-6;

/// Task 7's bound for the unsloth logits against mainline's at the last
/// prompt position (`forward_oracle.rs` `UNSLOTH_LOGITS_TOL[15]`, about 2x
/// its measured 3.181e-2, both through the scalar pass): the prefill below
/// compares that same position, on Metal.
const UNSLOTH_LOGITS_TOL: f64 = 6.4e-2;

fn model(var: &str) -> InklingModel {
    InklingModel::open(&PathBuf::from(
        std::env::var(var).unwrap_or_else(|_| panic!("set {var}")),
    ))
    .unwrap()
}

/// 64 greedy tokens on Metal: prefill, then a decode step per token. Also
/// returns the mean wall time of a decode step in ms.
fn metal_greedy(m: &InklingModel, prompt: &[i32]) -> (Vec<i32>, Vec<Vec<f32>>, f64) {
    let mut s = m.session(128).unwrap();
    check_kv(s.backend());
    let mut l = s.prefill(prompt).unwrap().to_vec();
    let (mut toks, mut all) = (Vec::new(), Vec::new());
    let t0 = std::time::Instant::now();
    for _ in 0..64 {
        let t = i32::try_from(argmax(&l)).unwrap();
        toks.push(t);
        all.push(l.clone());
        l = s.decode_step(t).unwrap().to_vec();
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / 64.0;
    (toks, all, ms)
}

/// Rung 3 against llama.cpp: Metal's 64 greedy tokens are the oracle's.
#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF and a Metal device"]
fn mainline_metal_greedy_matches_llama_cpp() {
    if metal().is_none() {
        return;
    }
    let g = Generated::load(&dir().join("generate.json")).unwrap();
    let (toks, logits, ms) = metal_greedy(&model("INKLING_MAINLINE_GGUF"), &g.prompt_tokens);
    println!("mainline decode step through Session: {ms:.2} ms per token");
    let mut worst = (0.0f64, 0);
    for (s, (step, l)) in g.steps.iter().zip(&logits).enumerate() {
        let ours: Vec<f32> = step.top.iter().map(|(id, _)| l[*id]).collect();
        let theirs: Vec<f32> = step.top.iter().map(|(_, v)| *v).collect();
        let e = rel_rms(&ours, &theirs);
        if e > worst.0 {
            worst = (e, s);
        }
        println!(
            "step {s:2}: {} want {} margin {:.4} top-32 {e:.3e}",
            toks[s], g.generated[s], step.margin
        );
    }
    assert_eq!(toks, g.generated, "Metal greedy tokens must be llama.cpp's");
    println!("Metal top-32 worst {:.3e} at step {}", worst.0, worst.1);
    assert!(worst.0 <= TOL_METAL_TOP32, "{:.3e}", worst.0);
}

/// Rung 3 on the unsloth layout: Metal equals the scalar reference token
/// for token (no llama.cpp oracle exists for this file).
#[test]
#[ignore = "needs INKLING_UNSLOTH_GGUF and a Metal device; scalar half takes minutes"]
#[expect(
    clippy::many_single_char_names,
    reason = "the file's other tests' names: g, m, f, w, r, s, l"
)]
fn unsloth_metal_greedy_equals_unsloth_scalar_greedy() {
    use inkling_engine::session::{RefBackend, Session};
    if metal().is_none() {
        return;
    }
    let g = Generated::load(&dir().join("generate.json")).unwrap();
    let m = model("INKLING_UNSLOTH_GGUF");
    let (mt, ml, ms) = metal_greedy(&m, &g.prompt_tokens);
    println!("unsloth decode step through Session: {ms:.2} ms per token");
    let (f, w) = open("INKLING_UNSLOTH_GGUF");
    let src = GgufSource::new(&f);
    let r = RefModel::new(&w.cfg, &src, Emulate::default()).unwrap();
    let mut s = Session::new(RefBackend::new(r, 128).unwrap()).unwrap();
    let mut l = s.prefill(&g.prompt_tokens).unwrap().to_vec();
    let mut worst = (0.0f64, 0);
    for (i, t) in mt.iter().enumerate() {
        let e = rel_rms(&ml[i], &l);
        if e > worst.0 {
            worst = (e, i);
        }
        assert_eq!(i32::try_from(argmax(&l)).unwrap(), *t, "step {i}");
        l = s.decode_step(*t).unwrap().to_vec();
    }
    println!(
        "unsloth Metal vs scalar worst {:.3e} at step {}",
        worst.0, worst.1
    );
    assert!(
        worst.0 <= tol(TOL_UNSLOTH_METAL_VS_SCALAR, TOL_UNSLOTH_METAL_VS_SCALAR_F16),
        "{:.3e}",
        worst.0
    );
}

/// Unsloth compared against mainline on Metal, as Task 7 did in scalar.
#[test]
#[ignore = "needs both files and a Metal device"]
fn unsloth_metal_agrees_with_mainline_metal() {
    if metal().is_none() {
        return;
    }
    let fx = Fixtures::load(&dir()).unwrap();
    let a = model("INKLING_MAINLINE_GGUF")
        .session(64)
        .unwrap()
        .prefill(&fx.tokens)
        .unwrap()
        .to_vec();
    let b = model("INKLING_UNSLOTH_GGUF")
        .session(64)
        .unwrap()
        .prefill(&fx.tokens)
        .unwrap()
        .to_vec();
    let e = rel_rms(&b, &a);
    println!("unsloth vs mainline on Metal {e:.3e}");
    assert_eq!(argmax(&a), argmax(&b));
    assert!(e <= UNSLOTH_LOGITS_TOL, "{e:.3e}");
}

/// Rung 4 on Metal: truncate inside and onto a checkpoint interval and
/// continue; the result must match an uninterrupted run (tolerance plus the
/// same greedy token: the bit-exact form is the scalar backend's, as a
/// replayed chunk may run through other kernels). Also checks that the
/// trained context is refused up front instead of allocated.
fn truncation(var: &str, tol: f64) {
    let g = Generated::load(&dir().join("generate.json")).unwrap();
    let mut seq = g.prompt_tokens.clone();
    seq.extend(&g.generated); // 80 tokens, past one checkpoint
    let m = model(var);
    let ctx = m.config().context_length;
    let kv = m.kv_bytes(ctx).unwrap();
    let e = m.session(ctx).map(|_| ()).unwrap_err();
    println!(
        "session({ctx}) ({} bytes of K/V, {} per position) refused: {e}",
        kv.total, kv.per_position
    );
    let want = {
        let mut base = m.session(128).unwrap();
        check_kv(base.backend());
        base.prefill(&seq).unwrap().to_vec()
    };
    let mut worst = 0f64;
    for p in [37usize, 64, 70] {
        let mut s = m.session(128).unwrap();
        s.prefill(&seq[..75]).unwrap();
        s.truncate(p).unwrap();
        assert_eq!(s.pos(), p);
        let got = s.prefill(&seq[p..]).unwrap().to_vec();
        let e = rel_rms(&got, &want);
        worst = worst.max(e);
        println!("{var}: truncate({p}) vs uninterrupted {e:.3e}");
        assert_eq!(argmax(&got), argmax(&want), "truncate({p})");
        assert!(e <= tol, "truncate({p}) {e:.3e}");
    }
    println!("{var}: truncation worst {worst:.3e}");
    // The decode graph after a restore: truncate(65) restores the checkpoint
    // at 64 and replays token 64 as one decode-graph step, then 7 decode
    // steps follow. The uninterrupted run takes the same kernel paths:
    // prefill(seq[..64]) (the same 64-token chunk the session's first
    // prefill ran) then one decode step per token.
    let mut base = m.session(128).unwrap();
    base.prefill(&seq[..64]).unwrap();
    let want: Vec<Vec<f32>> = seq[64..72]
        .iter()
        .map(|t| base.decode_step(*t).unwrap().to_vec())
        .collect();
    let mut s = m.session(128).unwrap();
    s.prefill(&seq[..75]).unwrap();
    s.truncate(65).unwrap();
    let mut got = vec![s.logits().unwrap().to_vec()];
    for t in &seq[65..72] {
        got.push(s.decode_step(*t).unwrap().to_vec());
    }
    let mut worst = (0f64, 0);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        let e = rel_rms(g, w);
        if e > worst.0 {
            worst = (e, i);
        }
        assert_eq!(
            argmax(g),
            argmax(w),
            "decode step {} after truncate(65)",
            64 + i
        );
    }
    println!(
        "{var}: truncate(65) then decode vs uninterrupted decode, worst {:.3e} at position {}",
        worst.0,
        64 + worst.1
    );
    assert!(worst.0 <= tol, "decode after truncate(65) {:.3e}", worst.0);
}

#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF and a Metal device"]
fn metal_truncation_on_the_real_file() {
    if metal().is_none() {
        return;
    }
    truncation(
        "INKLING_MAINLINE_GGUF",
        tol(TOL_TRUNCATE_MAINLINE, TOL_TRUNCATE_MAINLINE_F16),
    );
}

#[test]
#[ignore = "needs INKLING_UNSLOTH_GGUF and a Metal device"]
fn metal_truncation_on_the_unsloth_file() {
    if metal().is_none() {
        return;
    }
    truncation(
        "INKLING_UNSLOTH_GGUF",
        tol(TOL_TRUNCATE_UNSLOTH, TOL_TRUNCATE_UNSLOTH_F16),
    );
}
