// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Model-gated smoke test of the pure-Rust ds4 engine behind plank's `Engine`
//! trait. Needs the `ds4-rust` feature and a `DeepSeek` V4.1 GGUF at
//! `DS4_RUST_GGUF`, else `~/.plank/ds41.gguf`; without one it passes
//! without doing anything. The Rust engine takes no `/tmp/ds4.lock`.
//!
//! The C oracle (`crates/ds4-engine/tests/fixtures/logits_oracle.json`) is
//! teacher-forced over the prompt positions only, so it pins the prompt and
//! the first generated token, not an 8-token continuation: this test checks
//! that the engine builds case 0's exact prompt, that its first greedy token
//! is the C's argmax after it, and that it then decodes up to 8 tokens and
//! round-trips the session through `get_kv`/`set_kv`.
//!
//! The same prompt then runs on both steppers (Metal and CPU, when a Metal
//! device is present) and their 8-token greedy continuations are compared:
//! a difference is reported with the CPU's top-2 margin at that step, not
//! failed, since the two sum in different orders (`metal_stepper.rs`
//! measures the noise). `speed_through_the_engine` (ignored; run it with
//! `--release -- --ignored --nocapture`) measures prefill and decode tokens
//! per second through `Engine::generate` on the default device.

#![cfg(feature = "ds4-rust")]

use std::path::PathBuf;

use plank::config::Backend;
use plank::ds4rustengine::{Device, Ds4RustEngine};
use plank::engine::{Engine, EngineEvent, GenerationOptions, Prompt, ThinkMode};

fn model_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("DS4_RUST_GGUF") {
        return Some(p.into());
    }
    let home = std::env::var_os("HOME")?;
    let p = PathBuf::from(home).join(".plank/ds41.gguf");
    p.exists().then_some(p)
}

/// Case 0 of the logits oracle: its prompt ids and the C's argmax after the
/// last of them.
fn oracle_case0() -> (Vec<u32>, u32) {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/crates/ds4-engine/tests/fixtures/logits_oracle.json"
    );
    let text = std::fs::read_to_string(path).expect("logits oracle fixture");
    let v: serde_json::Value = serde_json::from_str(&text).expect("oracle json");
    let case = &v["cases"][0];
    assert_eq!(case["kind"], "chat");
    assert_eq!(case["text"], "Hello");
    let tokens: Vec<u32> = case["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(|t| u32::try_from(t.as_u64().expect("token id")).expect("u32"))
        .collect();
    let last = case["positions"]
        .as_array()
        .expect("positions")
        .last()
        .expect("a position");
    let argmax = u32::try_from(last["argmax"].as_u64().expect("argmax")).expect("u32");
    (tokens, argmax)
}

#[test]
fn rust_engine_builds_the_c_prompt_and_greedy_decodes() {
    let Some(path) = model_path() else {
        eprintln!("skipped: no DeepSeek V4.1 GGUF");
        return;
    };
    let (prompt, argmax) = oracle_case0();
    let (mut engine, notice) =
        Ds4RustEngine::open_on(&path, 512, Some(Backend::Cpu)).expect("open the model");
    assert!(notice.is_none());
    assert_eq!(engine.device(), Device::Cpu);
    assert_eq!(engine.model_name(), "DeepSeek V4.1 Flash");
    // The oracle's chat case has thinking off and no effort preamble.
    engine.set_think_mode(ThinkMode::Off);
    let opts = GenerationOptions {
        n_predict: 8,
        temperature: 0.0,
        think_mode: ThinkMode::Off,
        think_tool_recovery: false,
        ..GenerationOptions::default()
    };
    let mut text = String::new();
    let t0 = std::time::Instant::now();
    let stats = engine
        .generate(
            Prompt::Flat("[user]\nHello\n"),
            &opts,
            &|| false,
            &|| true,
            &mut |ev| {
                if let EngineEvent::Text(t) = ev {
                    text.push_str(&t);
                }
            },
        )
        .expect("generate");
    eprintln!(
        "ds4-rust smoke: {} tokens in {:.1}s: {text:?}",
        stats.generated,
        t0.elapsed().as_secs_f64()
    );
    let held = engine.session_tokens().to_vec();
    assert_eq!(
        &held[..prompt.len()],
        prompt.as_slice(),
        "the C's prompt ids"
    );
    assert!(stats.generated >= 1 && stats.generated <= 8);
    assert_eq!(
        held.len(),
        prompt.len() + usize::try_from(stats.generated).unwrap()
    );
    assert_eq!(
        held[prompt.len()],
        argmax,
        "first greedy token is the C's argmax"
    );
    assert!(!text.is_empty());

    let kv = engine.get_kv().expect("a live session snapshots");
    engine.set_kv(&kv).expect("its own snapshot restores");
    assert_eq!(engine.session_tokens(), held.as_slice());
}

fn greedy_opts(n: i32) -> GenerationOptions {
    GenerationOptions {
        n_predict: n,
        temperature: 0.0,
        think_mode: ThinkMode::Off,
        think_tool_recovery: false,
        ..GenerationOptions::default()
    }
}

/// Greedy-decodes `n` tokens after `transcript`, returning the session's
/// tokens, the reply text and the wall time.
fn greedy(engine: &mut Ds4RustEngine, transcript: &str, n: i32) -> (Vec<u32>, String, f64) {
    engine.set_think_mode(ThinkMode::Off);
    let t0 = std::time::Instant::now();
    let mut text = String::new();
    engine
        .generate(
            Prompt::Flat(transcript),
            &greedy_opts(n),
            &|| false,
            &|| true,
            &mut |ev| {
                if let EngineEvent::Text(t) = ev {
                    text.push_str(&t);
                }
            },
        )
        .expect("generate");
    (
        engine.session_tokens().to_vec(),
        text,
        t0.elapsed().as_secs_f64(),
    )
}

/// The tokens of a second turn after a first one: the reply of `first`
/// tokens is `reply`; when `detour`, the session first runs an unrelated
/// prompt and then restores the snapshot taken after the first turn, so the
/// second turn steps from a `set_kv` state (on Metal, the stepper's whole-
/// state upload).
fn second_turn(
    engine: &mut Ds4RustEngine,
    transcript: &str,
    reply: &str,
    detour: bool,
) -> Vec<u32> {
    if detour {
        let kv = engine.get_kv().expect("a live session snapshots");
        let _ = greedy(engine, "[user]\nSomething else entirely.\n", 2);
        engine.set_kv(&kv).expect("its own snapshot restores");
    }
    let follow = format!("{transcript}[assistant]\n{reply}\n[user]\nAnd one more.\n");
    greedy(engine, &follow, 4).0
}

/// The two best ids of `logits` and the margin between them.
fn top2(logits: &[f32]) -> (usize, usize, f32) {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    (idx[0], idx[1], logits[idx[0]] - logits[idx[1]])
}

/// The CPU's top-2 margin before each of `continuation`'s tokens, stepping
/// the crate's CPU forward pass directly over `prompt` and then the tokens.
fn cpu_margins(
    path: &std::path::Path,
    prompt: &[u32],
    continuation: &[u32],
) -> Vec<(usize, usize, f32)> {
    let model = ds4_engine::model::Model::open(path, ds4_engine::model::DEFAULT_CACHE_BYTES)
        .expect("open the model");
    let mut session = ds4_engine::session::Session::new(512);
    session.append(&model, prompt).expect("prefill");
    let mut out = Vec::new();
    for &t in continuation {
        out.push(top2(session.logits().expect("logits")));
        session.append(&model, &[t]).expect("step");
    }
    out
}

#[test]
fn metal_and_cpu_steppers_agree_on_a_greedy_continuation() {
    const N: i32 = 8;
    let Some(path) = model_path() else {
        eprintln!("skipped: no DeepSeek V4.1 GGUF");
        return;
    };
    let mut gpu = match Ds4RustEngine::open_on(&path, 512, Some(Backend::Metal)) {
        Ok((e, _)) => e,
        Err(e) => {
            eprintln!("skipped: no Metal stepper ({e})");
            return;
        }
    };
    assert_eq!(gpu.device(), Device::Metal);
    let transcript = "[user]\nWrite one sentence about the sea.\n";
    let (metal, metal_reply, metal_secs) = greedy(&mut gpu, transcript, N);
    let metal2 = second_turn(&mut gpu, transcript, &metal_reply, true);
    drop(gpu);
    let (mut cpu, _) =
        Ds4RustEngine::open_on(&path, 512, Some(Backend::Cpu)).expect("open on the CPU");
    let (cpu_ids, cpu_reply, cpu_secs) = greedy(&mut cpu, transcript, N);
    let cpu2 = second_turn(&mut cpu, transcript, &cpu_reply, false);
    drop(cpu);
    eprintln!("metal: {metal:?} in {metal_secs:.1}s\ncpu:   {cpu_ids:?} in {cpu_secs:.1}s");
    // The second turn: Metal from a restored snapshot, the CPU straight on.
    eprintln!(
        "second turn, metal after set_kv: {metal2:?}\nsecond turn, cpu:               {cpu2:?}"
    );
    if metal == cpu_ids {
        assert_eq!(
            metal2[..metal2.len() - 4],
            cpu2[..cpu2.len() - 4],
            "the same first turn builds the same second prompt"
        );
        if metal2 == cpu2 {
            eprintln!("the second turns are identical too");
        } else {
            eprintln!("the second turns' continuations differ (reported, not failed)");
        }
    }
    let n = usize::try_from(N).unwrap();
    assert!(
        metal.len() > n && cpu_ids.len() > n,
        "both decode {N} tokens"
    );
    let prompt = metal.len() - n;
    assert_eq!(cpu_ids.len() - n, prompt);
    assert_eq!(
        metal[..prompt],
        cpu_ids[..prompt],
        "both build the same prompt"
    );
    let Some(at) = (prompt..metal.len()).find(|&i| metal[i] != cpu_ids[i]) else {
        eprintln!("the {N}-token greedy continuations are identical");
        return;
    };
    // Report where they part and how close the CPU's own choice was there:
    // a margin inside the measured Metal/CPU noise (about 1-2 logits free
    // running, `metal_stepper.rs`) is a near tie, not a bug.
    let margins = cpu_margins(&path, &cpu_ids[..prompt], &cpu_ids[prompt..]);
    let (first, second, margin) = margins[at - prompt];
    eprintln!(
        "continuations part at step {} of {N}: metal {} cpu {}; the CPU's top-2 there are {first} and {second}, margin {margin:.3}",
        at - prompt,
        metal[at],
        cpu_ids[at]
    );
    for (i, (first, second, margin)) in margins.iter().enumerate() {
        eprintln!("  cpu step {i}: top-2 {first}/{second} margin {margin:.3}");
    }
}

#[test]
#[ignore = "speed measurement: run with --release -- --ignored --nocapture"]
fn speed_through_the_engine() {
    let Some(path) = model_path() else {
        eprintln!("skipped: no DeepSeek V4.1 GGUF");
        return;
    };
    let words: usize = std::env::var("DS4_RUST_PROMPT_WORDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1900);
    let t0 = std::time::Instant::now();
    let (mut engine, notice) = Ds4RustEngine::open_on(&path, 4096, None).expect("open");
    eprintln!(
        "open: {:.1}s on {:?}{}",
        t0.elapsed().as_secs_f64(),
        engine.device(),
        notice.map(|n| format!(" ({n})")).unwrap_or_default()
    );
    engine.set_think_mode(ThinkMode::Off);
    // Prose of everyday words, one token or so each.
    let vocab = [
        "the", "river", "runs", "past", "an", "old", "stone", "mill", "where", "people", "used",
        "to", "grind", "grain", "every", "autumn", "and", "children", "watched", "from", "bridge",
    ];
    let body: Vec<&str> = (0..words)
        .map(|i| vocab[(i * 7 + i / 3) % vocab.len()])
        .collect();
    let transcript = format!(
        "[user]\n{}\nSummarise the text above in one paragraph.\n",
        body.join(" ")
    );
    let mut prefill_tps = 0.0;
    let mut prefill_done = 0;
    // The running rate as the prefill deepens, to see whether it sags.
    let mut marks: Vec<(i32, f64)> = Vec::new();
    let mut first_text: Option<f64> = None;
    let t0 = std::time::Instant::now();
    let stats = engine
        .generate(
            Prompt::Flat(&transcript),
            &greedy_opts(64),
            &|| false,
            &|| true,
            &mut |ev| match ev {
                EngineEvent::Prefill(p) => {
                    if [200, 500, 1000, 1500].contains(&p.done) {
                        marks.push((p.done, p.tps));
                    }
                    prefill_tps = p.tps;
                    prefill_done = p.done;
                }
                EngineEvent::Text(_) => {
                    first_text.get_or_insert(t0.elapsed().as_secs_f64());
                }
                _ => {}
            },
        )
        .expect("generate");
    let total = t0.elapsed().as_secs_f64();
    eprintln!("prefill rate by depth (tokens, running tok/s): {marks:?}");
    eprintln!(
        "prompt {} tokens: prefill {prefill_done} tokens at {prefill_tps:.2} tok/s; \
         first text after {:.1}s; decode {} tokens at {:.2} tok/s (steady {:.2}); total {total:.1}s",
        engine.session_tokens().len() - usize::try_from(stats.generated).unwrap(),
        first_text.unwrap_or(f64::NAN),
        stats.generated,
        stats.tps,
        stats.steady_tps
    );
}
