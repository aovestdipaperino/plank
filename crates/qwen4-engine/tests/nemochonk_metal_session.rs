// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `NemoMetalStepper` (`metal::nemochonk::stepper`) on the Metal-shaped toy
//! against `NemoCpuStepper`, and through the shared `Session`: stepping,
//! the indexer past `top_k`, multi-token calls, checkpoints, truncation by
//! replay and snapshots across the backends. The ignored test at the end
//! runs the real file against the llama.cpp oracle.
//!
//! Skips without a Metal device; on a paravirtual GPU a miss is printed
//! rather than failed. Run with `--test-threads=1`.

#![cfg(all(feature = "metal", target_os = "macos"))]

mod nemochonk_common;

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use qwen4_engine::Error;
use qwen4_engine::metal::nemochonk::graph::Out;
use qwen4_engine::metal::nemochonk::stepper::{self, NemoMetalStepper};
use qwen4_engine::metal::qwen4::dense::gemv;
use qwen4_engine::metal::{Context, ContextOptions, TensorApi, is_paravirtual};
use qwen4_engine::nemochonk::model::{MixerW, Model};
use qwen4_engine::nemochonk::session::NemoCpuStepper;
use qwen4_engine::nemochonk::toy::{self, ToyDims};
use qwen4_engine::qwen4::pool::Pool;
use qwen4_engine::qwen4::session::{Session, SessionConfig, Stepper, argmax};

/// The CPU/Metal tolerance on the top-10 logits (K/V are f16 on Metal).
const TOL: f32 = 0.02;

fn ctx() -> Option<Arc<Context>> {
    static CTX: OnceLock<Option<Arc<Context>>> = OnceLock::new();
    CTX.get_or_init(|| match Context::new() {
        Ok(c) => Some(c),
        Err(Error::Unsupported(e)) if e == "no Metal device" => {
            eprintln!("skipping NemoChonk Metal session tests: {e}");
            None
        }
        Err(e) => panic!("Metal context: {e}"),
    })
    .clone()
}

/// Asserts `ok`, unless the GPU is paravirtual, where the miss is printed.
fn gpu_gate(ctx: &Context, ok: bool, what: impl FnOnce() -> String) {
    if ok {
        return;
    }
    let msg = what();
    assert!(is_paravirtual(ctx), "{msg}");
    eprintln!("paravirtual GPU, not gated: {msg}");
}

/// A per-test Metal toy file under the temp dir, removed on drop.
struct Toy {
    path: PathBuf,
    model: Arc<Model>,
}

impl Toy {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "nemochonk_metal_session_{tag}_{}.gguf",
            std::process::id()
        ));
        toy::write_with(&path, &ToyDims::metal()).expect("write toy");
        let model = Arc::new(Model::open(&path).expect("open toy"));
        Self { path, model }
    }

    fn cpu(&self) -> NemoCpuStepper {
        NemoCpuStepper::new(Arc::clone(&self.model), Arc::new(Pool::new(2)), usize::MAX)
    }

    fn metal(&self, ctx: &Arc<Context>, chunk: usize) -> NemoMetalStepper {
        NemoMetalStepper::with_chunk(Arc::clone(ctx), &self.model, usize::MAX, chunk)
            .expect("metal stepper")
    }
}

impl Drop for Toy {
    fn drop(&mut self) {
        std::fs::remove_file(&self.path).ok();
    }
}

fn never() -> bool {
    false
}

/// `n` tokens of the toy's vocabulary, BOS first.
fn tokens(n: usize, seed: u32) -> Vec<u32> {
    let mut v = vec![ToyDims::BOS];
    let mut x = seed;
    while v.len() < n {
        x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        v.push(3 + (x >> 8) % 290);
    }
    v
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The ten largest of `want` (ids, best first).
fn top10(want: &[f32]) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..want.len()).collect();
    ids.sort_by(|&a, &b| want[b].total_cmp(&want[a]));
    ids.truncate(10);
    ids
}

/// `Ok` when `got` is within `tol` of `want` over `want`'s top 10 and the
/// argmax agrees; the worst difference either way.
fn compare(what: &str, got: &[f32], want: &[f32], tol: f32) -> (Result<(), String>, f32) {
    let mut worst = 0f32;
    for id in top10(want) {
        let d = (got[id] - want[id]).abs();
        if d.is_nan() {
            return (Err(format!("{what}: logit {id} is NaN")), f32::NAN);
        }
        worst = worst.max(d);
    }
    if !got.iter().all(|v| v.is_finite()) {
        return (Err(format!("{what}: non-finite logits")), worst);
    }
    let (ga, wa) = (argmax(got), argmax(want));
    if ga != wa {
        return (Err(format!("{what}: argmax {ga} vs {wa}")), worst);
    }
    if worst > tol {
        return (Err(format!("{what}: top-10 off by {worst}")), worst);
    }
    (Ok(()), worst)
}

/// Steps `toks` one at a time on both backends and compares every step.
fn step_both(ctx: &Arc<Context>, toy: &Toy, toks: &[u32]) -> f32 {
    let mut cpu = toy.cpu();
    let mut gpu = toy.metal(ctx, 64);
    let mut worst = 0f32;
    for (i, &t) in toks.iter().enumerate() {
        let want = cpu.forward(&[t], true).unwrap().unwrap();
        let got = gpu.forward(&[t], true).unwrap().unwrap();
        let (res, w) = compare(&format!("step {i}"), &got, &want, TOL);
        worst = worst.max(w);
        gpu_gate(ctx, res.is_ok(), || format!("{res:?}"));
    }
    worst
}

#[test]
fn metal_steps_match_the_cpu_for_16_tokens() {
    let Some(ctx) = ctx() else { return };
    let toy = Toy::new("steps16");
    let worst = step_both(&ctx, &toy, &tokens(16, 7));
    eprintln!("16 steps: worst top-10 |dlogit| {worst:.2e}");
}

/// 40 tokens against the toy's `top_k` 16: from position 16 on, attention
/// runs over the indexer's selection.
#[test]
fn metal_steps_match_the_cpu_past_the_indexer_top_k() {
    let Some(ctx) = ctx() else { return };
    let toy = Toy::new("steps40");
    assert_eq!(toy.model.config().idx_top_k, 16);
    let worst = step_both(&ctx, &toy, &tokens(40, 11));
    eprintln!("40 steps: worst top-10 |dlogit| {worst:.2e}");
}

/// One 37-token call (GDN packed qkv, `attn_mm`, the indexer per row across
/// its threshold, the `MoE` per token) against 37 single steps, and against
/// the CPU.
#[test]
fn one_37_token_forward_matches_37_steps() {
    let Some(ctx) = ctx() else { return };
    let toy = Toy::new("chunk37");
    let toks = tokens(37, 23);
    let mut one = toy.metal(&ctx, 64);
    let whole = one.forward(&toks, true).unwrap().unwrap();
    let mut steps = toy.metal(&ctx, 64);
    let mut last = Vec::new();
    for &t in &toks {
        last = steps.forward(&[t], true).unwrap().unwrap();
    }
    let (res, w) = compare("37 vs 37 steps", &whole, &last, TOL);
    eprintln!("37-token call vs steps: worst top-10 |dlogit| {w:.2e}");
    gpu_gate(&ctx, res.is_ok(), || format!("{res:?}"));
    let want = toy.cpu().forward(&toks, true).unwrap().unwrap();
    let (res, w) = compare("37 vs cpu", &whole, &want, TOL);
    eprintln!("37-token call vs CPU: worst top-10 |dlogit| {w:.2e}");
    gpu_gate(&ctx, res.is_ok(), || format!("{res:?}"));
    // Chunked by 5 (t in the decode-tile range, a tail of 2) and by 16.
    for chunk in [5, 16] {
        let mut c = toy.metal(&ctx, chunk);
        let got = c.forward(&toks, true).unwrap().unwrap();
        let (res, w) = compare(&format!("chunks of {chunk} vs cpu"), &got, &want, TOL);
        eprintln!("chunks of {chunk} vs CPU: worst top-10 |dlogit| {w:.2e}");
        gpu_gate(&ctx, res.is_ok(), || format!("{res:?}"));
    }
}

/// The indexer projections at the shipped dtypes (`idx_k` and `idx_q_b`
/// `Q8_0`, `idx_proj` BF16 loaded as F32) against the CPU's matvec, at
/// t = 1, 5, 12 and 37.
#[test]
fn indexer_projections_match_the_cpu() {
    use qwen4_engine::metal::nemochonk::weights::{self, MixerRes};
    let Some(ctx) = ctx() else { return };
    let toy = Toy::new("idxproj");
    let model = &toy.model;
    let mw = weights::load(&ctx, model, 0).expect("load");
    let pool = Pool::new(2);
    let n_embd = model.config().n_embd;
    let il = (0..model.config().n_layer)
        .find(|&i| matches!(mw.layers[i].mixer, MixerRes::Attn(_)))
        .expect("an attention block");
    let (MixerRes::Attn(ga), MixerW::Attn(ca)) = (&mw.layers[il].mixer, &model.layer(il).mixer)
    else {
        unreachable!()
    };
    for (name, res, cw) in [
        ("idx_k", &ga.idx_k, &ca.idx_k),
        ("idx_q_b", &ga.idx_q_b, &ca.idx_q_b),
        ("idx_proj", &ga.idx_proj, &ca.idx_proj),
    ] {
        let rows = model.rows(cw).expect("cpu rows");
        for t in [1usize, 5, 12, 37] {
            let mut seed = 0x9e37_79b9_u32 ^ u32::try_from(t).unwrap();
            let x: Vec<f32> = (0..t * n_embd)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    f32::from(u16::try_from(seed >> 20).unwrap()) / 2048.0 - 1.0
                })
                .collect();
            let bx = ctx.buffer_f32(&x).unwrap();
            let bo = ctx.buffer(t * res.rows * 4).unwrap();
            let mut b = ctx.batch().unwrap();
            let r = gemv(&mut b, bo.all(), res, bx.all(), t);
            b.finish().unwrap();
            r.expect("gemv");
            let got = bo.read_f32(0, t * res.rows);
            let mut want = vec![0f32; t * res.rows];
            for tok in 0..t {
                pool.matvec(
                    &rows,
                    &x[tok * n_embd..(tok + 1) * n_embd],
                    &mut want[tok * res.rows..(tok + 1) * res.rows],
                );
            }
            let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
            let err = got
                .iter()
                .zip(&want)
                .fold(0f32, |a, (g, w)| a.max((g - w).abs()));
            eprintln!(
                "{name} ({:?}) t {t}: max err / scale {:.2e}",
                res.ty,
                err / scale
            );
            gpu_gate(&ctx, err <= 1e-3 * scale, || {
                format!("{name} t {t}: {err} of {scale}")
            });
        }
    }
}

/// Logits after a checkpoint restore equal the run that made them, bit for
/// bit.
#[test]
fn checkpoint_and_restore_give_equal_logits() {
    let Some(ctx) = ctx() else { return };
    let toy = Toy::new("ckpt");
    let toks = tokens(30, 31);
    let mut s = toy.metal(&ctx, 64);
    s.forward(&toks[..20], false).unwrap();
    let c = s.save_ckpt().unwrap();
    assert!(s.ckpt_bytes() > 0);
    let a = s.forward(&toks[20..], true).unwrap().unwrap();
    s.restore_ckpt(&c).unwrap();
    assert_eq!(s.len(), 20);
    let b = s.forward(&toks[20..], true).unwrap().unwrap();
    assert_eq!(bits(&a), bits(&b), "after the restore");
    // Restoring past the state is refused.
    s.restore_ckpt(&c).unwrap();
    let mut short = toy.metal(&ctx, 64);
    short.forward(&toks[..3], false).unwrap();
    assert!(short.restore_ckpt(&c).is_err(), "checkpoint past the state");
}

fn session<S: Stepper>(s: S, every: usize) -> Session<S> {
    Session::new(
        s,
        SessionConfig {
            ctx: 256,
            checkpoint_every: every,
            checkpoints: 8,
        },
    )
    .expect("session")
}

/// A cut by checkpoint and replay is bit-exact against a fresh Metal run
/// that takes the same spans as the replay.
#[test]
fn truncate_by_replay_is_bit_exact_against_a_fresh_run() {
    let Some(ctx) = ctx() else { return };
    let toy = Toy::new("truncate");
    let toks = tokens(30, 41);
    let mut s = session(toy.metal(&ctx, 64), 512);
    for c in toks.chunks(7) {
        s.prefill(c, &never).unwrap();
    }
    assert_eq!(s.checkpoint_depths(), [7, 14, 21, 28, 30]);
    assert_eq!(s.truncate(12).unwrap(), 12);
    assert_eq!(s.last_replay(), 5, "replayed from the checkpoint at 7");
    let mid = s.prefill(&[], &never).unwrap().unwrap();
    let end = s.prefill(&toks[12..], &never).unwrap().unwrap();

    // The replay ran [7, 12) as one span; the fresh run does the same.
    let mut f = session(toy.metal(&ctx, 64), 512);
    f.prefill(&toks[..7], &never).unwrap();
    let want_mid = f.prefill(&toks[7..12], &never).unwrap().unwrap();
    let want_end = f.prefill(&toks[12..], &never).unwrap().unwrap();
    assert_eq!(bits(&mid), bits(&want_mid), "logits at the cut");
    assert_eq!(bits(&end), bits(&want_end), "logits at the end");
    assert_eq!(
        s.stepper().download(),
        f.stepper().download(),
        "the whole state"
    );
}

/// A CPU snapshot restores on Metal (K/V rounded to f16) and the next
/// token's argmax agrees; and a Metal snapshot restores on the CPU.
#[test]
fn snapshots_restore_across_the_backends() {
    let Some(ctx) = ctx() else { return };
    let toy = Toy::new("snapshot");
    let toks = tokens(30, 53);
    // CPU to Metal, past the indexer threshold.
    let mut cpu = session(toy.cpu(), 512);
    cpu.prefill(&toks[..9], &never).unwrap();
    cpu.prefill(&toks[9..24], &never).unwrap();
    let blob = cpu.snapshot().unwrap();
    let mut gpu = session(toy.metal(&ctx, 64), 512);
    gpu.restore(&blob).expect("CPU snapshot onto Metal");
    assert_eq!(gpu.tokens(), cpu.tokens());
    for (i, &t) in toks[24..].iter().enumerate() {
        let want = cpu.step(t).unwrap();
        let got = gpu.step(t).unwrap();
        let (res, w) = compare(&format!("cpu->metal step {i}"), &got, &want, TOL);
        eprintln!("cpu->metal step {i}: worst top-10 |dlogit| {w:.2e}");
        gpu_gate(&ctx, res.is_ok(), || format!("{res:?}"));
    }

    // Metal to CPU: the restored CPU state is the Metal state, K/V widened.
    let mut g2 = session(toy.metal(&ctx, 64), 512);
    g2.prefill(&toks[..21], &never).unwrap();
    let blob = g2.snapshot().unwrap();
    let mut c2 = session(toy.cpu(), 512);
    c2.restore(&blob).expect("Metal snapshot onto the CPU");
    assert_eq!(c2.stepper().state(), &g2.stepper().download());
    let mut g3 = session(toy.metal(&ctx, 64), 512);
    g3.restore(&blob).expect("Metal snapshot onto Metal");
    assert_eq!(
        g3.snapshot().unwrap(),
        blob,
        "Metal round trip is byte-exact"
    );
    let want = c2.step(toks[21]).unwrap();
    let got = g2.step(toks[21]).unwrap();
    let (res, _) = compare("metal->cpu step", &got, &want, TOL);
    gpu_gate(&ctx, res.is_ok(), || format!("{res:?}"));
}

/// A bad token or a span past the cap is refused before the GPU runs.
#[test]
fn bad_input_is_refused_before_running() {
    let Some(ctx) = ctx() else { return };
    let toy = Toy::new("refuse");
    let mut s = NemoMetalStepper::with_chunk(Arc::clone(&ctx), &toy.model, 20, 8).unwrap();
    assert_eq!(s.cap(), 20);
    assert!(s.forward(&tokens(21, 3), false).is_err(), "past the cap");
    assert!(s.forward(&[3, 320], false).is_err(), "past the vocabulary");
    assert_eq!(s.len(), 0);
    let mut row = vec![0f32; 4];
    assert!(
        s.graph_mut().forward(&[3], Out::Last(&mut row)).is_err(),
        "short logits row"
    );
    assert!(
        s.graph_mut().forward(&tokens(9, 3), Out::None).is_err(),
        "past the chunk"
    );
    assert_eq!(s.len(), 0);
    let toks = tokens(10, 5);
    let a = s.forward(&toks, true).unwrap().unwrap();
    let mut t2 = NemoMetalStepper::with_chunk(Arc::clone(&ctx), &toy.model, 20, 8).unwrap();
    let b = t2.forward(&toks, true).unwrap().unwrap();
    assert_eq!(bits(&a), bits(&b), "the refusals left nothing behind");
    assert_eq!(toy.model.resident_bytes(), 0, "no CPU weight cache filled");
}

// ---- the real model -------------------------------------------------------

/// A fixture prompt and llama.cpp's top `(id, logprob)` pairs.
type Case = (Vec<u32>, Vec<(usize, f64)>);

fn fixture_cases() -> Vec<Case> {
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("fixtures/nemochonk/logits.json")).expect("fixture");
    cases
        .iter()
        .map(|c| {
            let toks = c["tokens"]
                .as_array()
                .expect("tokens")
                .iter()
                .map(|v| u32::try_from(v.as_u64().expect("id")).expect("u32"))
                .collect();
            let top = c["top"]
                .as_array()
                .expect("top")
                .iter()
                .map(|p| {
                    (
                        usize::try_from(p[0].as_u64().expect("id")).expect("usize"),
                        p[1].as_f64().expect("logprob"),
                    )
                })
                .collect();
            (toks, top)
        })
        .collect()
}

fn log_sum_exp(v: &[f32]) -> f64 {
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let s: f64 = v.iter().map(|&x| f64::from(x - max).exp()).sum();
    f64::from(max) + s.ln()
}

fn secs_f64(n: usize) -> f64 {
    f64::from(u32::try_from(n).expect("small"))
}

/// The real file on Metal against the llama.cpp oracle (the Plan 1/2
/// fixtures): top-10 log-probabilities within 0.15 nats and the same
/// argmax, every prompt run through `Session` in 512-token prefill spans.
/// Then a rough decode rate over 64 greedy tokens and a prefill rate over
/// one 512-token span. Needs about 52 GB of unified memory: check
/// `vm_stat`, `pgrep -fl llama-server` and `ollama ps` first.
#[test]
#[ignore = "long: run with --release -- --ignored --nocapture"]
fn real_model_matches_llama_cpp_on_metal() {
    // cargo test -p qwen4-engine --release --features metal --test nemochonk_metal_session -- --ignored --nocapture --test-threads=1
    const CTX: usize = 4096;
    let ctx = match Context::with_options(ContextOptions {
        tensor_api: TensorApi::Auto,
    }) {
        Ok(c) => c,
        Err(Error::Unsupported(e)) if e == "no Metal device" => {
            eprintln!("skipping NemoChonk Metal real-model test: {e}");
            return;
        }
        Err(e) => panic!("Metal context: {e}"),
    };
    eprintln!(
        "device={} is_m5={} tensor_api={}",
        ctx.device_name(),
        ctx.is_m5(),
        ctx.tensor_api()
    );
    let Some(path) = nemochonk_common::gguf() else {
        return;
    };
    let m = Model::open(&path).expect("open");
    let t0 = Instant::now();
    let st = stepper::new(Arc::clone(&ctx), &m, CTX).expect("metal stepper");
    eprintln!("loaded in {:.1}s", t0.elapsed().as_secs_f64());
    let mut session = Session::new(st, SessionConfig::new(CTX)).expect("session");
    let mut failures = Vec::new();
    let mut sums_case = None;
    for (toks, top) in fixture_cases() {
        session.truncate(0).expect("reset");
        let t0 = Instant::now();
        let mut logits = None;
        for span in toks.chunks(512) {
            logits = session.prefill(span, &never).expect("prefill");
        }
        let secs = t0.elapsed().as_secs_f64();
        let logits = logits.expect("logits");
        let lse = log_sum_exp(&logits);
        let mut worst = 0f64;
        for &(id, want) in top.iter().take(10) {
            let got = f64::from(logits[id]) - lse;
            worst = worst.max((got - want).abs());
            if got.is_nan() || (got - want).abs() >= 0.15 {
                failures.push(format!(
                    "{} tokens: token {id}: logprob {got:.4} vs llama.cpp {want:.4}",
                    toks.len()
                ));
            }
        }
        let best = argmax(&logits) as usize;
        eprintln!(
            "{} tokens: argmax {best} (llama.cpp {}), max |dlogprob| top10 {worst:.4}, {secs:.1}s ({:.1} tok/s)",
            toks.len(),
            top[0].0,
            secs_f64(toks.len()) / secs
        );
        if best != top[0].0 {
            failures.push(format!(
                "{} tokens: argmax {best} vs llama.cpp {}",
                toks.len(),
                top[0].0
            ));
        }
        if sums_case.is_none() {
            sums_case = Some(toks);
        }
    }

    // Decode: 64 greedy steps after the first prompt.
    let first = sums_case.clone().expect("a case");
    session.truncate(0).expect("reset");
    session.prefill(&first, &never).expect("prefill");
    let mut tok = 1u32;
    let t0 = Instant::now();
    for _ in 0..64 {
        tok = session.step_greedy(tok).expect("step");
    }
    let dec = 64.0 / t0.elapsed().as_secs_f64();
    // Prefill: one 512-token span (the stepper's default chunk).
    let span: Vec<u32> = (0..512u32).map(|i| 1000 + (i * 7919) % 200_000).collect();
    session.truncate(0).expect("reset");
    let t0 = Instant::now();
    session.prefill(&span, &never).expect("prefill 512");
    let pre = 512.0 / t0.elapsed().as_secs_f64();
    eprintln!("decode {dec:.2} tok/s over 64 tokens; prefill {pre:.1} tok/s over 512 tokens");
    assert_eq!(m.resident_bytes(), 0, "the CPU weight caches stayed empty");

    if !failures.is_empty() {
        // Per-block stream sums against llama-eval-callback's, to find the
        // first diverging block.
        let want: Vec<f64> =
            serde_json::from_str(include_str!("fixtures/nemochonk/layer_sums.json")).expect("sums");
        drop(session);
        let mut st = stepper::new(Arc::clone(&ctx), &m, CTX).expect("metal stepper");
        let mut got = vec![0f64; want.len()];
        let chunk = st.graph().chunk();
        for c in first.chunks(chunk) {
            st.graph_mut()
                .forward_sums(c, &mut got)
                .expect("layer sums");
        }
        for (il, (g, w)) in got.iter().zip(&want).enumerate() {
            eprintln!("l_out-{il}: ours {g:.4} llama.cpp {w:.4} diff {:.4}", g - w);
        }
        let report = failures.join("\n");
        panic!("{report}");
    }
}

/// Runs `count` speculative greedy tokens starting from `first_tok`, returning
/// `(tokens, steps, drafted, matched)`. When `check_slots` is true, asserts
/// zero-copy `spec_verify_slot_with` argmax equals every reported target.
fn spec_greedy_run(
    session: &mut Session<NemoMetalStepper>,
    first_tok: u32,
    count: usize,
    check_slots: bool,
) -> (Vec<u32>, usize, usize, usize) {
    let mut got = Vec::with_capacity(count);
    let mut next_tok = first_tok;
    let (mut steps, mut total_drafted, mut total_matched) = (0usize, 0usize, 0usize);
    while got.len() < count {
        got.push(next_tok);
        let rem = count - got.len();
        if rem == 0 {
            break;
        }
        let (drafts, targets) = session
            .spec_verify_greedy(next_tok, rem)
            .expect("spec_verify")
            .expect("spec supported");
        assert!(!drafts.is_empty());
        assert_eq!(targets.len(), drafts.len() + 1);
        if check_slots {
            for (slot, &target) in targets.iter().enumerate() {
                let slot_argmax = session
                    .spec_verify_slot_with(slot, argmax)
                    .expect("slot logits");
                assert_eq!(slot_argmax, target, "slot {slot} argmax");
            }
        }
        let mut matched = 0usize;
        let mut next_slot = drafts.len();
        for (j, &d) in drafts.iter().enumerate() {
            if got.len() >= count {
                break;
            }
            if targets[j] == d {
                got.push(d);
                matched += 1;
            } else {
                next_slot = j;
                break;
            }
        }
        session.spec_commit(matched + 1).expect("spec_commit");
        steps += 1;
        total_drafted += drafts.len();
        total_matched += matched;
        next_tok = targets[next_slot];
    }
    (got, steps, total_drafted, total_matched)
}

fn bench_mtp_prefill_spans(session: &mut Session<NemoMetalStepper>) {
    for span_len in [512usize, 2048] {
        let len_u32 = u32::try_from(span_len).expect("span fits u32");
        let span: Vec<u32> = (0..len_u32).map(|i| 1000 + (i * 7919) % 200_000).collect();
        // SAFETY: test runs single-threaded (`--test-threads=1`).
        unsafe { std::env::set_var("PLANK_NEMO_MTP", "0") };
        session.truncate(0).expect("reset");
        let t0 = Instant::now();
        session.prefill(&span, &never).expect("pp off");
        let off_tps = secs_f64(span_len) / t0.elapsed().as_secs_f64();

        // SAFETY: test runs single-threaded (`--test-threads=1`).
        unsafe { std::env::set_var("PLANK_NEMO_MTP", "1") };
        session.truncate(0).expect("reset");
        let t0 = Instant::now();
        session.prefill(&span, &never).expect("pp on");
        let on_tps = secs_f64(span_len) / t0.elapsed().as_secs_f64();
        eprintln!("pp{span_len}: MTP=0 {off_tps:.1} t/s vs MTP=1 {on_tps:.1} t/s");
    }
}

/// Real-model MTP speculative decoding test and benchmark: verifies 100% exact
/// greedy token parity against non-speculative `step_greedy`, checks prefill
/// overhead, and reports acceptance rate + wall-clock tok/s across `K = 1..=3`
/// and `draft_rows`.
#[test]
#[ignore = "long: run with --release -- --ignored real_model_mtp --nocapture"]
fn real_model_mtp_matches_greedy_and_benchmarks() {
    // cargo test -p qwen4-engine --release --features metal --test nemochonk_metal_session -- --ignored real_model_mtp --nocapture --test-threads=1
    const CTX: usize = 4096;
    const GEN_TOKS: usize = 128;
    let ctx = match Context::with_options(ContextOptions {
        tensor_api: TensorApi::Auto,
    }) {
        Ok(c) => c,
        Err(Error::Unsupported(e)) if e == "no Metal device" => {
            eprintln!("skipping NemoChonk Metal MTP test: {e}");
            return;
        }
        Err(e) => panic!("Metal context: {e}"),
    };
    let Some(path) = nemochonk_common::gguf() else {
        return;
    };
    let mtp_path = path.with_file_name(format!(
        "mtp-{}",
        path.file_name().unwrap().to_str().unwrap()
    ));
    assert!(
        mtp_path.exists(),
        "expected companion MTP file at {}",
        mtp_path.display()
    );
    let m = Model::open_with_mtp(&path, Some(&mtp_path)).expect("open_with_mtp");
    assert!(m.has_mtp(), "model reports has_mtp");
    let t0 = Instant::now();
    let st = stepper::new(Arc::clone(&ctx), &m, CTX).expect("metal stepper with mtp");
    eprintln!("loaded main+MTP in {:.1}s", t0.elapsed().as_secs_f64());
    let mut session = Session::new(st, SessionConfig::new(CTX)).expect("session");
    let prompt = fixture_cases().into_iter().next().expect("case").0;

    let warm_logits = session
        .prefill(&prompt, &never)
        .expect("warmup prefill")
        .expect("logits");
    if let Some((drafts, _)) = session
        .spec_verify_greedy(argmax(&warm_logits), 3)
        .expect("warmup spec")
    {
        assert!(!drafts.is_empty());
        session.spec_commit(1).expect("warmup commit");
    }

    // SAFETY: test runs single-threaded (`--test-threads=1`).
    unsafe { std::env::set_var("PLANK_NEMO_MTP", "0") };
    session.truncate(0).expect("reset");
    let t_pre_off = Instant::now();
    let base_logits = session
        .prefill(&prompt, &never)
        .expect("prefill off")
        .expect("logits");
    let pre_off_ms = t_pre_off.elapsed().as_secs_f64() * 1e3;
    let mut baseline = Vec::with_capacity(GEN_TOKS);
    let mut cur = argmax(&base_logits);
    let t0 = Instant::now();
    for _ in 0..GEN_TOKS {
        baseline.push(cur);
        cur = session.step_greedy(cur).expect("baseline step");
    }
    let base_secs = t0.elapsed().as_secs_f64();
    let base_tps = secs_f64(GEN_TOKS) / base_secs;
    eprintln!(
        "baseline (MTP=0): prefill {} tok in {pre_off_ms:.1} ms ({:.1} t/s), decode {GEN_TOKS} tok in {base_secs:.2}s ({base_tps:.2} t/s)",
        prompt.len(),
        secs_f64(prompt.len()) / (pre_off_ms * 1e-3),
    );

    // SAFETY: test runs single-threaded (`--test-threads=1`).
    unsafe { std::env::set_var("PLANK_NEMO_MTP", "1") };
    for draft_rows in [262_144usize, 131_072, 65_536] {
        // SAFETY: test runs single-threaded (`--test-threads=1`).
        unsafe { std::env::set_var("PLANK_NEMO_MTP_DRAFT_ROWS", draft_rows.to_string()) };
        for k in [3usize, 2, 1] {
            // SAFETY: test runs single-threaded (`--test-threads=1`).
            unsafe { std::env::set_var("PLANK_NEMO_MTP_K", k.to_string()) };
            session.truncate(0).expect("reset");
            let t_pre = Instant::now();
            let pre_logits = session
                .prefill(&prompt, &never)
                .expect("prefill on")
                .expect("logits");
            let pre_ms = t_pre.elapsed().as_secs_f64() * 1e3;
            let t0 = Instant::now();
            let (got, steps, total_drafted, total_matched) =
                spec_greedy_run(&mut session, argmax(&pre_logits), GEN_TOKS, false);
            let secs = t0.elapsed().as_secs_f64();
            let tps = secs_f64(GEN_TOKS) / secs;
            let step_ms = secs * 1e3 / secs_f64(steps.max(1));
            let accept_pct = 100.0 * secs_f64(total_matched) / secs_f64(total_drafted.max(1));
            let tok_per_step = secs_f64(total_matched + steps) / secs_f64(steps.max(1));
            let speedup = tps / base_tps;
            eprintln!(
                "MTP K={k} rows={draft_rows:>6}: prefill {pre_ms:5.1} ms | {tps:6.2} t/s ({speedup:.2}x) | {step_ms:5.1} ms/step | accept {total_matched}/{total_drafted} ({accept_pct:.1}%) | {tok_per_step:.2} tok/step ({steps} steps)"
            );
            assert_eq!(
                got, baseline,
                "MTP greedy output diverged from baseline at K={k} rows={draft_rows}"
            );
        }
    }

    bench_mtp_prefill_spans(&mut session);
    // SAFETY: test runs single-threaded (`--test-threads=1`).
    unsafe {
        std::env::remove_var("PLANK_NEMO_MTP");
        std::env::remove_var("PLANK_NEMO_MTP_K");
        std::env::remove_var("PLANK_NEMO_MTP_DRAFT_ROWS");
    }
}

/// Fast synthetic end-to-end MTP test on the Metal toy: verifies
/// `Model::open_with_mtp`, `Session::supports_spec`, exact greedy parity
/// across `K = 1, 2, 3`, zero-copy `spec_verify_slot_with`, checkpoint
/// truncation/replay, and snapshot restore with MTP loaded.
#[test]
fn metal_mtp_speculative_matches_greedy_and_checkpoints() {
    let Some(ctx) = ctx() else { return };
    let dims = ToyDims::metal();
    let main_path = std::env::temp_dir().join(format!(
        "nemochonk_metal_mtp_main_{}.gguf",
        std::process::id()
    ));
    let mtp_path = std::env::temp_dir().join(format!(
        "nemochonk_metal_mtp_side_{}.gguf",
        std::process::id()
    ));
    toy::write_with(&main_path, &dims).expect("write main");
    toy::write_mtp_sidecar(&mtp_path, &dims).expect("write mtp");
    let model = Arc::new(Model::open_with_mtp(&main_path, Some(&mtp_path)).expect("open_with_mtp"));
    std::fs::remove_file(&main_path).ok();
    std::fs::remove_file(&mtp_path).ok();
    assert!(model.has_mtp());

    let prompt = tokens(12, 41);
    let mut cfg = SessionConfig::new(64);
    cfg.checkpoint_every = 8;

    let ref_stepper = NemoMetalStepper::with_chunk(Arc::clone(&ctx), &model, 64, 32).expect("ref");
    let mut ref_session = Session::new(ref_stepper, cfg).expect("ref_session");
    let pre = ref_session
        .prefill(&prompt, &never)
        .expect("pre")
        .expect("logits");
    let mut want = Vec::with_capacity(20);
    let mut cur = argmax(&pre);
    for _ in 0..20 {
        want.push(cur);
        cur = ref_session.step_greedy(cur).expect("step");
    }

    let spec_stepper =
        NemoMetalStepper::with_chunk(Arc::clone(&ctx), &model, 64, 32).expect("spec");
    let mut spec_session = Session::new(spec_stepper, cfg).expect("spec_session");
    assert!(spec_session.supports_spec());
    for k in [1usize, 2, 3] {
        // SAFETY: `--test-threads=1`.
        unsafe { std::env::set_var("PLANK_NEMO_MTP_K", k.to_string()) };
        spec_session.truncate(0).expect("reset");
        let pre = spec_session
            .prefill(&prompt, &never)
            .expect("pre")
            .expect("logits");
        let (got, _, _, _) = spec_greedy_run(&mut spec_session, argmax(&pre), 20, true);
        gpu_gate(&ctx, got == want, || {
            format!("K={k} spec tokens {got:?} != greedy {want:?}")
        });
    }

    spec_session
        .truncate(prompt.len() + 6)
        .expect("truncate mid");
    let (tail, _, _, _) = spec_greedy_run(&mut spec_session, want[6], 14, false);
    gpu_gate(&ctx, tail == want[6..], || {
        format!("post-truncate spec {tail:?} != {:?}", &want[6..])
    });

    spec_session
        .truncate(prompt.len())
        .expect("trunc to prompt");
    let snap = spec_session.snapshot_kv().expect("snap");
    spec_session.truncate(0).expect("clear");
    spec_session.restore(&snap).expect("restore");
    let (drafts, targets) = spec_session
        .spec_verify_greedy(want[0], 2)
        .expect("sv after restore")
        .expect("supported");
    assert_eq!(targets[0], want[1]);
    assert!(!drafts.is_empty());
    spec_session.spec_commit(1).expect("commit after restore");

    // SAFETY: `--test-threads=1`.
    unsafe { std::env::remove_var("PLANK_NEMO_MTP_K") };
}

/// CPU and Metal agree on directional steering (both `attn_scale` and
/// `ffn_scale`), and steering changes the logits compared to an unsteered run.
#[test]
fn steering_cpu_and_metal_agree() {
    use qwen4_engine::qwen4::steering::SteeringConfig;

    let Some(ctx) = ctx() else { return };
    let toy = Toy::new("steering");
    let cfg = toy.model.config();
    let (nl, ne) = (cfg.n_layer, cfg.n_embd);

    let mut dirs = vec![0.0f32; nl * ne];
    for il in 0..nl {
        let mut norm2 = 0.0f32;
        for d in 0..ne {
            #[expect(clippy::cast_precision_loss, reason = "small toy test indices")]
            let v = (((il * 31 + d * 17) % 97) as f32 - 48.0) / 48.0;
            dirs[il * ne + d] = v;
            norm2 += v * v;
        }
        let inv = 1.0 / norm2.sqrt();
        for d in 0..ne {
            dirs[il * ne + d] *= inv;
        }
    }
    let bytes: Vec<u8> = dirs.iter().flat_map(|v| v.to_le_bytes()).collect();
    let sc = SteeringConfig::from_bytes(&bytes, nl, ne, 0.25, 1.0).unwrap();

    let toks = tokens(12, 71);
    let mut base_cpu = toy.cpu();
    let base_logits = base_cpu.forward(&toks, true).unwrap().unwrap();

    let mut cpu = toy.cpu().with_steering(Some(sc.clone()));
    let cpu_logits = cpu.forward(&toks, true).unwrap().unwrap();

    let mut metal = toy.metal(&ctx, 64);
    metal.set_steering(Some(&sc)).unwrap();
    let metal_logits = metal.forward(&toks, true).unwrap().unwrap();

    let diff_base = base_logits
        .iter()
        .zip(&cpu_logits)
        .fold(0.0f32, |a, (x, y)| a.max((x - y).abs()));
    assert!(
        diff_base > 1e-3,
        "steering must change logits (max diff {diff_base})"
    );

    let scale = cpu_logits.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    let err = cpu_logits
        .iter()
        .zip(&metal_logits)
        .fold(0.0f32, |a, (g, w)| a.max((g - w).abs()));
    gpu_gate(&ctx, err <= 2e-3 * scale, || {
        format!("steering cpu vs metal max err {err:.3e} / {scale:.3e}")
    });
    assert_eq!(cpu.steering_variant(), metal.steering_variant());
    assert!(!metal.steering_variant().is_empty());

    // Live ffn_scale update works on both backends.
    cpu.set_steering_ffn(0.5).unwrap();
    metal.set_steering_ffn(0.5).unwrap();
    assert_eq!(cpu.steering_ffn(), Some(0.5));
    assert_eq!(metal.steering_ffn(), Some(0.5));
    assert_eq!(cpu.steering_variant(), metal.steering_variant());
}
