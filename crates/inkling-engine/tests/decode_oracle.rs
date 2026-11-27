//! The Metal backend (candle prefill, then the one-encoder decode graph)
//! against the scalar reference and llama.cpp on the real files.
//! Ignored: needs `INKLING_MAINLINE_GGUF` (and `INKLING_UNSLOTH_GGUF` for the
//! unsloth test) and a Metal device (prints SKIPPED without one).
//! `cargo test --release -p inkling-engine --features candle --test decode_oracle -- --ignored --nocapture --test-threads 1`

#![cfg(all(feature = "candle", target_os = "macos"))]
#![expect(
    clippy::many_single_char_names,
    reason = "the other oracle tests' names: f file, w weights, c config, m session"
)]

use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_core::Device;
use flint_engine::file::GgufFile;
use inkling_engine::config::InklingConfig;
use inkling_engine::decode::MvDispatch;
use inkling_engine::fixture::{Generated, rel_rms};
use inkling_engine::metalbackend::MetalBackend;
use inkling_engine::prefill::KvType;
use inkling_engine::quant::GGML_BF16;
use inkling_engine::reflayer0::{Emulate, GgufSource};
use inkling_engine::refmodel::{RefModel, Want};
use inkling_engine::session::{Backend, Session};
use inkling_engine::state::State;
use inkling_engine::weights::Weights;

// Per-layout gates, each set at about 2x that file's own measured figure on
// one Apple GPU (M5 Max), 2026-11-27, release build; both files measured
// twice with identical figures. They are separate because the two layouts
// do not sit at the same distance from the scalar (unsloth's BF16 dense
// weights round differently from mainline's `Q8_0`), and one shared
// constant would leave the tighter file about 25% looser than 2x. The gates
// never move: since the wide router matvec (Spec D Task 7) the mainline
// figures sit closer to them than 2x, see the two mainline constants.

/// Mainline: every step's logits (the Metal prefill's, then 63 decode-graph
/// steps) against the scalar pass over the same tokens. Set at ~2x a
/// measured 1.735e-6; measured worst now 2.148e-6 (step 19, Spec D Task 7:
/// the wide router matvec sums in another order), so the gate is ~1.63x the
/// measured figure.
const TOL_MAINLINE_LOGITS: f64 = 3.5e-6;

/// Mainline: every slot's K and V over all 79 positions, and its conv
/// history, after the run, against the scalar pass. Set at ~2x a measured
/// 3.315e-6; measured worst now 3.703e-6 (slot 41, Spec D Task 7), so the
/// gate is ~1.81x the measured figure. No greedy flip, and no router pick
/// differs from the scalar's (`session_oracle.rs`,
/// `mainline_metal_decode_routes_match_the_scalar_reference`).
const TOL_MAINLINE_STATE: f64 = 6.7e-6;

/// Unsloth: the same logits comparison, measured worst 1.397e-6 (step 22).
const TOL_UNSLOTH_LOGITS: f64 = 2.8e-6;

/// Unsloth: the same state comparison, measured worst 2.508e-6 (slot 31).
/// No argmax flip.
const TOL_UNSLOTH_STATE: f64 = 5.0e-6;

/// llama.cpp's top-32 logits at each of the 64 greedy steps against the
/// Metal run: the scalar path's own gate (`forward_oracle.rs` `TOL_TOP32`,
/// measured 9.822e-2), since Metal sits ~1e-6 from the scalar.
const TOL_TOP32: f64 = 2.0e-1;

/// A truncation on the real file (restore the checkpoint at 64, replay
/// through the candle prefill, continue through the graph) against the
/// uninterrupted run: measured worst 6.760e-7 over the 9 steps (mainline,
/// 2026-11-27, M5 Max); gate about 2x. Mainline only here; the unsloth
/// file's truncation runs in `session_oracle.rs`
/// (`metal_truncation_on_the_unsloth_file`).
const TOL_TRUNCATE_REAL: f64 = 1.4e-6;

/// Whether this run's sessions keep an f16 K/V cache (`INKLING_KV_F16=1`,
/// `spec_d_gates.sh <label> f16`). The f16 runs have their own logits and
/// state gates below; the token gates are the same.
fn kv_f16() -> bool {
    std::env::var("INKLING_KV_F16").as_deref() == Ok("1")
}

/// The cache type a backend built here must have: the gates below pick
/// their tolerances by `kv_f16`, so a backend of the other type fails
/// loudly instead of being gated at the wrong size.
fn check_kv(b: &MetalBackend<'_>) {
    let want = if kv_f16() { KvType::F16 } else { KvType::F32 };
    assert_eq!(b.state().kv, want, "the backend's K/V cache type");
    println!("K/V cache: {want:?}");
}

// The f16 cache's own gates (`INKLING_KV_F16=1`), each ~2x its figure in
// `spec_d_gates.sh T8-f16 f16` (one Apple GPU, M5 Max, 2026-11-27, release).
// Flip-dominated, not a rounding bound: under f16 some decode router picks
// differ from the f32 scalar's (608 of 3024 cells mainline, 44 unsloth; the
// router-pick gates in `session_oracle.rs` fail under f16, LAYOUTS.md
// "Optional f16 K/V cache"), and a slot past a flipped pick drifts far more
// than the cache's own rounding (about 2.1e-4 relative, what the slots
// before the first flip read). One prompt; another may flip more.

/// Measured worst step logits 6.382e-2 (step 57).
const TOL_MAINLINE_LOGITS_F16: f64 = 1.3e-1;
/// Measured worst slot K/V/conv 1.507e-1 (slot 44).
const TOL_MAINLINE_STATE_F16: f64 = 3.0e-1;
/// Measured worst step logits 2.055e-2 (step 63).
const TOL_UNSLOTH_LOGITS_F16: f64 = 4.1e-2;
/// Measured worst slot K/V/conv 2.059e-1 (slot 10).
const TOL_UNSLOTH_STATE_F16: f64 = 4.1e-1;
/// Truncate(70) then 9 graph steps, f16 against f16: measured 3.825e-5.
const TOL_TRUNCATE_REAL_F16: f64 = 7.7e-5;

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

fn metal() -> bool {
    match Device::new_metal(0) {
        Ok(_) => true,
        Err(e) => {
            println!("SKIPPED: no Metal device ({e})");
            false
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

/// One greedy Metal run: the prompt through the prefill, then `steps - 1`
/// tokens through the decode graph, each the previous step's argmax.
struct MetalRun {
    /// The logits of every step (the prefill's last, then each decode).
    logits: Vec<Vec<f32>>,
    tokens: Vec<i32>,
    kv: Vec<(Vec<f32>, Vec<f32>)>,
    conv: inkling_engine::state::ConvSnapshot,
    decode_secs: f64,
    no_copy: bool,
    /// Every one-token matvec dispatch the last decode step encoded
    /// (`DecodeGraph::record_matvecs`).
    kernels: Vec<MvDispatch>,
}

/// Every one-token matvec dispatch of a recorded decode step takes its
/// fast kernel: each slot's attention projections exactly one fused
/// `ik_mv_multi_*` dispatch of six or eight matvecs, every router the wide
/// matvec (`ik_mv_wide_*`), and every other BF16 dispatch the vectorised
/// dot (`ik_mv_bf16_v` or `ik_mv_multi_bf16_v`), so a quiet fallback to a
/// slower kernel or a split group fails here. Returns how many non-router
/// dispatches are BF16.
fn check_matvec_kernels(file: &str, ds: &[MvDispatch]) -> usize {
    assert!(!ds.is_empty(), "{file}: no matvec dispatch recorded");
    let mut bf16 = 0;
    let mut routers = 0;
    let mut proj: Vec<(&str, usize)> = Vec::new();
    for d in ds {
        if d.site.contains("attention projections") {
            match proj.iter_mut().find(|(s, _)| *s == d.site) {
                Some((_, n)) => *n += 1,
                None => proj.push((&d.site, 1)),
            }
            assert!(
                d.kernel.starts_with("ik_mv_multi_") && matches!(d.jobs, 6 | 8),
                "{file}: {} (type {}) takes {} over {} jobs, not one fused dispatch",
                d.site,
                d.ty,
                d.kernel,
                d.jobs
            );
        }
        if d.site.ends_with("router") {
            routers += 1;
            assert!(
                matches!(d.kernel, "ik_mv_wide_f32" | "ik_mv_wide_bf16") && d.jobs == 1,
                "{file}: {} (type {}) takes {}, not the wide matvec",
                d.site,
                d.ty,
                d.kernel
            );
        } else if d.ty == GGML_BF16 {
            bf16 += 1;
            assert!(
                matches!(d.kernel, "ik_mv_bf16_v" | "ik_mv_multi_bf16_v"),
                "{file}: BF16 {} takes {}, not the vectorised kernel",
                d.site,
                d.kernel
            );
        }
    }
    for (site, n) in &proj {
        assert_eq!(*n, 1, "{file}: {site} takes {n} dispatches, not one");
    }
    assert!(
        !proj.is_empty(),
        "{file}: no attention projections recorded"
    );
    assert!(routers > 0, "{file}: no router dispatch recorded");
    println!(
        "{file}: {} one-token matvec dispatches in a decode step, {bf16} BF16, each of {} attention projection groups one fused dispatch",
        ds.len(),
        proj.len()
    );
    bf16
}

fn metal_run(f: &GgufFile, c: &InklingConfig, prompt: &[i32], steps: usize) -> MetalRun {
    let mut m = Session::new(MetalBackend::new(f, c, 128).unwrap()).unwrap();
    check_kv(m.backend());
    let mut logits = vec![m.prefill(prompt).unwrap().to_vec()];
    let mut tokens = Vec::new();
    let t0 = Instant::now();
    for i in 1..steps {
        if i + 1 == steps {
            // the last step records its matvec dispatches
            m.backend().graph().record_matvecs(true).unwrap();
        }
        let t = i32::try_from(argmax(logits.last().unwrap())).unwrap();
        tokens.push(t);
        logits.push(m.decode_step(t).unwrap().to_vec());
    }
    let decode_secs = t0.elapsed().as_secs_f64();
    tokens.push(i32::try_from(argmax(logits.last().unwrap())).unwrap());
    let kv = (0..c.slots)
        .map(|s| m.backend().state().kv_host(s).unwrap())
        .collect();
    MetalRun {
        logits,
        tokens,
        kv,
        conv: m.backend().snapshot().unwrap(),
        decode_secs,
        no_copy: m.backend().graph().no_copy(),
        kernels: m.backend().graph().recorded_matvecs().unwrap(),
    }
}

/// The scalar pass over the prompt and the first `n - 1` generated tokens:
/// every position's logits from the last prompt token on, and the state.
fn scalar_run(
    f: &GgufFile,
    c: &InklingConfig,
    prompt: &[i32],
    gen_: &[i32],
) -> (Vec<Vec<f32>>, State) {
    let src = GgufSource::new(f);
    let r = RefModel::new(c, &src, Emulate::default()).unwrap();
    let mut toks = prompt.to_vec();
    toks.extend(&gen_[..gen_.len() - 1]);
    let mut st = State::new(c, 128).unwrap();
    let all = r.forward(&mut st, &toks, Want::All, None).unwrap();
    (all[prompt.len() - 1..].to_vec(), st)
}

/// The worst `rel_rms` over every slot's K, V and conv streams.
fn state_err(run: &MetalRun, st: &State) -> (f64, usize) {
    let mut worst = (0f64, 0);
    let snap = st.snapshot();
    for (slot, (k, v)) in run.kv.iter().enumerate() {
        let e = rel_rms(k, &st.slots[slot].k).max(rel_rms(v, &st.slots[slot].v));
        let conv = (0..inkling_engine::state::STREAMS)
            .map(|j| rel_rms(&run.conv.slots[slot].hist[j], &snap.slots[slot].hist[j]))
            .fold(0f64, f64::max);
        if e.max(conv) > worst.0 {
            worst = (e.max(conv), slot);
        }
    }
    worst
}

/// RUNG 2 AND 3 ON METAL, MAINLINE: the prompt through the Metal prefill,
/// then 63 greedy tokens through the decode graph must be llama.cpp's 64
/// greedy tokens exactly; each step's logits must match the scalar pass
/// over the same tokens and llama.cpp's top 32; every slot's K, V and conv
/// history must match the scalar state. Then a truncation into the
/// checkpoint interval past 64 continues like the uninterrupted run.
#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF and a Metal device"]
fn mainline_metal_decode_matches_llama_cpp_and_the_scalar_token_for_token() {
    if !metal() {
        return;
    }
    let gen_ = Generated::load(&dir().join("generate.json")).unwrap();
    let (f, w) = open("INKLING_MAINLINE_GGUF");
    let c = &w.cfg;
    let run = metal_run(&f, c, &gen_.prompt_tokens, gen_.generated.len());
    check_matvec_kernels("mainline", &run.kernels);
    println!(
        "decode graph weights on the whole-file no-copy buffer: {} (the narrowed controllers in buffers of their own, ~57 MB resident)",
        run.no_copy
    );
    #[expect(clippy::cast_precision_loss, reason = "63 steps")]
    let tps = (gen_.generated.len() - 1) as f64 / run.decode_secs;
    println!(
        "metal decode: {} tokens in {:.2} s, {tps:.2} tok/s (release build only meaningful)",
        gen_.generated.len() - 1,
        run.decode_secs
    );
    let flips: Vec<usize> = (0..gen_.generated.len())
        .filter(|&s| run.tokens[s] != gen_.generated[s])
        .collect();
    println!("metal greedy tokens differing from llama.cpp at steps {flips:?}");
    let mut worst_top = (0f64, 0);
    for (s, step) in gen_.steps.iter().enumerate() {
        let l = &run.logits[s];
        let ours: Vec<f32> = step.top.iter().map(|(id, _)| l[*id]).collect();
        let theirs: Vec<f32> = step.top.iter().map(|(_, v)| *v).collect();
        let e = rel_rms(&ours, &theirs);
        if e > worst_top.0 {
            worst_top = (e, s);
        }
    }
    println!(
        "metal vs llama.cpp top-32, worst step {:.3e} at {}",
        worst_top.0, worst_top.1
    );

    // a truncation into the interval past the first checkpoint: restore 64,
    // replay 6 through the prefill, then 9 graph steps (the Metal run's own
    // tokens, so this holds whatever the token check below finds)
    let mut m = Session::new(MetalBackend::new(&f, c, 128).unwrap()).unwrap();
    check_kv(m.backend());
    println!(
        "controllers narrowed to BF16 at load: {}",
        m.backend().graph().ctrl_narrowed()
    );
    assert_eq!(
        m.backend().graph().ctrl_narrowed(),
        12 * 4 * 3,
        "mainline's controllers are all BF16-exact"
    );
    let mut toks = gen_.prompt_tokens.clone();
    toks.extend(&run.tokens[..run.tokens.len() - 1]);
    m.prefill(&toks[..75]).unwrap();
    m.truncate(70).unwrap();
    let p0 = gen_.prompt_tokens.len() - 1;
    let mut worst_tr = 0f64;
    for (p, t) in toks.iter().enumerate().take(79).skip(70) {
        let got = m.decode_step(*t).unwrap();
        let want = &run.logits[p - p0];
        worst_tr = worst_tr.max(rel_rms(got, want));
        assert_eq!(argmax(got), argmax(want), "after truncate, position {p}");
    }
    drop(m);
    println!("truncate(70) then 9 graph steps vs the uninterrupted run: worst {worst_tr:.3e}");

    // the scalar pass over the Metal run's own tokens
    let (want, st) = scalar_run(&f, c, &gen_.prompt_tokens, &run.tokens);
    let mut worst = (0f64, 0);
    for (s, (a, b)) in run.logits.iter().zip(&want).enumerate() {
        let e = rel_rms(a, b);
        if e > worst.0 {
            worst = (e, s);
        }
        assert_eq!(argmax(a), argmax(b), "step {s}: metal and scalar argmax");
    }
    let (es, slot) = state_err(&run, &st);
    println!(
        "metal (prefill + decode graph) vs scalar: worst step logits {:.3e} at step {} (step 0 is the prefill), worst slot K/V/conv {es:.3e} at slot {slot}",
        worst.0, worst.1
    );
    assert_eq!(
        flips,
        Vec::<usize>::new(),
        "greedy tokens must match exactly"
    );
    assert!(worst_top.0 <= TOL_TOP32, "top-32 {:.3e}", worst_top.0);
    assert!(
        worst.0 <= tol(TOL_MAINLINE_LOGITS, TOL_MAINLINE_LOGITS_F16),
        "logits {:.3e} at {}",
        worst.0,
        worst.1
    );
    assert!(
        es <= tol(TOL_MAINLINE_STATE, TOL_MAINLINE_STATE_F16),
        "state {es:.3e} at slot {slot}"
    );
    assert!(
        worst_tr <= tol(TOL_TRUNCATE_REAL, TOL_TRUNCATE_REAL_F16),
        "truncate {worst_tr:.3e}"
    );
}

/// RUNG 3 ON METAL, UNSLOTH (BF16 dense, NVFP4 experts): the Metal run's
/// greedy tokens must equal the scalar pass's argmax over the same tokens
/// at every step, and its logits and state must match; agreement with the
/// mainline (llama.cpp) tokens is reported, not gated (another
/// quantization of the same model).
#[test]
#[ignore = "needs INKLING_UNSLOTH_GGUF and a Metal device"]
fn unsloth_metal_decode_matches_the_scalar_token_for_token() {
    if !metal() {
        return;
    }
    let gen_ = Generated::load(&dir().join("generate.json")).unwrap();
    let (f, w) = open("INKLING_UNSLOTH_GGUF");
    let c = &w.cfg;
    let n = gen_.generated.len();
    let run = metal_run(&f, c, &gen_.prompt_tokens, n);
    assert!(
        check_matvec_kernels("unsloth", &run.kernels) > 0,
        "the unsloth file has BF16 dense weights"
    );
    println!(
        "decode graph weights on the whole-file no-copy buffer: {}",
        run.no_copy
    );
    #[expect(clippy::cast_precision_loss, reason = "63 steps")]
    let tps = (n - 1) as f64 / run.decode_secs;
    println!(
        "metal decode (unsloth): {} tokens in {:.2} s, {tps:.2} tok/s",
        n - 1,
        run.decode_secs
    );
    let same = (0..n)
        .filter(|&s| run.tokens[s] == gen_.generated[s])
        .count();
    let first_diff = (0..n).find(|&s| run.tokens[s] != gen_.generated[s]);
    println!(
        "unsloth metal tokens equal to mainline llama.cpp's: {same}/{n}, first difference at {first_diff:?} (not gated)"
    );
    let (want, st) = scalar_run(&f, c, &gen_.prompt_tokens, &run.tokens);
    let mut worst = (0f64, 0);
    let mut flips = Vec::new();
    for (s, (a, b)) in run.logits.iter().zip(&want).enumerate() {
        let e = rel_rms(a, b);
        if e > worst.0 {
            worst = (e, s);
        }
        if argmax(a) != argmax(b) {
            let mut sorted = b.clone();
            sorted.sort_by(|x, y| y.total_cmp(x));
            flips.push((s, sorted[0] - sorted[1]));
        }
    }
    let (es, slot) = state_err(&run, &st);
    println!(
        "unsloth metal vs scalar: worst step logits {:.3e} at step {}, worst slot K/V/conv {es:.3e} at slot {slot}, argmax flips (step, scalar top-2 margin) {flips:?}",
        worst.0, worst.1
    );
    assert!(flips.is_empty(), "greedy flips {flips:?}");
    assert!(
        worst.0 <= tol(TOL_UNSLOTH_LOGITS, TOL_UNSLOTH_LOGITS_F16),
        "logits {:.3e} at {}",
        worst.0,
        worst.1
    );
    assert!(
        es <= tol(TOL_UNSLOTH_STATE, TOL_UNSLOTH_STATE_F16),
        "state {es:.3e} at slot {slot}"
    );
}
