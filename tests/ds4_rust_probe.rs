// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! A diagnostic probe of the pure-Rust ds4 engine's Metal prefill (ignored;
//! run with `--release --features ds4-rust --test ds4_rust_probe --
//! --ignored --nocapture`). It builds plank's real system prompt (the warm
//! walk's first tier), or a repetitive prose prompt, and decodes it on the
//! Metal stepper token by token (or in chunks with `DS4_PROBE_CHUNK`),
//! printing where the time goes per window of tokens (`DS4_METAL_PROFILE=1`
//! turns the counters on) and writing every token's routed experts to
//! `DS4_PROBE_ROUTES` when set.
//!
//! Knobs: `DS4_PROBE_TEXT` (`real`, the default, or `repeat`),
//! `DS4_PROBE_TOKENS` (a cap), `DS4_PROBE_SLOTS` (expert slots, default
//! 4096), `DS4_PROBE_WINDOW` (tokens per printed line, default 256).

#![cfg(all(feature = "ds4-rust", target_os = "macos"))]

use std::io::Write as _;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use ds4_engine::forward::State;
use ds4_engine::metal::profile;
use ds4_engine::metal::stepper::GpuStepper;
use ds4_engine::model::Model;
use plank::ds4rustengine::Ds4RustEngine;
use plank::engine::Engine;

fn model_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("DS4_RUST_GGUF") {
        return Some(p.into());
    }
    let home = std::env::var_os("HOME")?;
    let p = PathBuf::from(home).join(".plank/ds41.gguf");
    p.exists().then_some(p)
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default)
}

/// Tokens per second.
#[expect(
    clippy::cast_precision_loss,
    reason = "token counts are far below 2^52"
)]
fn rate(tokens: u64, secs: f64) -> f64 {
    tokens as f64 / secs
}

/// The prompt's token ids, built by the engine's own chat code.
fn prompt_tokens(model: &Arc<Model>, path: &std::path::Path) -> Vec<u32> {
    let gguf = ds4_engine::gguf::Gguf::open(path).expect("gguf");
    let vocab = ds4_engine::tokenizer::Vocab::from_gguf(&gguf).expect("vocab");
    drop(gguf);
    let stepper: Arc<dyn ds4_engine::session::Stepper + Send + Sync> = model.clone();
    let mut engine = Ds4RustEngine::with_stepper(stepper, vocab, 1 << 16);
    let text = std::env::var("DS4_PROBE_TEXT").unwrap_or_else(|_| "real".into());
    let system = if text == "repeat" {
        let vocab = [
            "the", "river", "runs", "past", "an", "old", "stone", "mill", "where", "people",
            "used", "to", "grind", "grain", "every", "autumn", "and", "children", "watched",
            "from", "bridge",
        ];
        (0..6000)
            .map(|i| vocab[(i * 7 + i / 3) % vocab.len()])
            .collect::<Vec<_>>()
            .join(" ")
    } else {
        plank::sysprompt::build_system_prompt("", &[], false)
    };
    engine.warm_reset(&system).expect("warm reset");
    engine.warm_token_ids()
}

#[test]
#[ignore = "diagnostic probe: run with --release -- --ignored --nocapture"]
fn prefill_profile() {
    let Some(path) = model_path() else {
        eprintln!("skipped: no DeepSeek V4.1 GGUF");
        return;
    };
    let model = Arc::new(Model::open(&path, 1 << 30).expect("model"));
    let mut tokens = prompt_tokens(&model, &path);
    eprintln!("prompt: {} tokens", tokens.len());
    tokens.truncate(env_usize("DS4_PROBE_TOKENS", tokens.len()));
    let slots = env_usize("DS4_PROBE_SLOTS", 4096);
    let window = env_usize("DS4_PROBE_WINDOW", 256);
    let chunk = env_usize("DS4_PROBE_CHUNK", 1);
    let ctx = u32::try_from(tokens.len() + 16).expect("ctx");
    let t0 = Instant::now();
    let gpu = GpuStepper::new(Arc::clone(&model), ctx, slots).expect("stepper");
    eprintln!("open: {:.1}s, {slots} slots", t0.elapsed().as_secs_f64());
    let mut routes_out = std::env::var_os("DS4_PROBE_ROUTES")
        .map(|p| std::io::BufWriter::new(std::fs::File::create(p).expect("routes file")));
    let mut state = State::new(ctx);
    let mut done = 0usize;
    let mut printed = 0usize;
    let mut last = profile::snapshot();
    let (mut h0, mut m0) = gpu.expert_stats();
    let mut tw = Instant::now();
    let start = Instant::now();
    while done < tokens.len() {
        let n = chunk.min(tokens.len() - done);
        let part = &tokens[done..done + n];
        if n == 1 {
            let (_, routes) = gpu.step_with(&mut state, part[0], None).expect("step");
            if let Some(w) = routes_out.as_mut() {
                for (il, r) in routes.iter().enumerate() {
                    let e: Vec<String> = r.selected.iter().map(ToString::to_string).collect();
                    writeln!(w, "{done} {il} {}", e.join(" ")).expect("write");
                }
            }
        } else {
            chunk_step(&gpu, &mut state, part);
        }
        done += n;
        if done - printed >= window || done == tokens.len() {
            let now = profile::snapshot();
            let (h, m) = gpu.expert_stats();
            let per = (done - printed) as u64;
            let secs = tw.elapsed().as_secs_f64();
            eprintln!(
                "@{done}: {:.2} tok/s, hits {} misses {} | {}",
                rate(per, secs),
                h - h0,
                m - m0,
                now.since(&last).line(per)
            );
            last = now;
            (h0, m0) = (h, m);
            printed = done;
            tw = Instant::now();
        }
    }
    let secs = start.elapsed().as_secs_f64();
    eprintln!(
        "total: {} tokens in {secs:.1}s, {:.2} tok/s",
        tokens.len(),
        rate(tokens.len() as u64, secs)
    );
}

/// A chunk through the batched prefill.
fn chunk_step(gpu: &GpuStepper<Arc<Model>>, state: &mut State, part: &[u32]) {
    gpu.prefill_with(state, part, None).expect("prefill");
}
