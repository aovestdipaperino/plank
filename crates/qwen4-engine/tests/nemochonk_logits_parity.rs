// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

mod nemochonk_common;

use std::sync::Arc;
use std::time::Instant;

use qwen4_engine::nemochonk::config::{Ffn, Mixer};
use qwen4_engine::nemochonk::forward;
use qwen4_engine::nemochonk::session::NemoCpuStepper;
use qwen4_engine::qwen4::pool::Pool;
use qwen4_engine::qwen4::session::{Session, SessionConfig};

/// Prefill span length: the long case crosses the indexer threshold (2048
/// cached positions) in the middle of its fifth span.
const SPAN: usize = 512;
/// Session context: the longest case (3,000 tokens) fits.
const CTX: usize = 4096;

#[test]
fn the_real_file_binds_with_the_expected_layout() {
    let Some(path) = nemochonk_common::gguf() else {
        return;
    };
    let m = qwen4_engine::nemochonk::model::Model::open(&path).expect("open");
    let c = m.config();
    assert_eq!((c.n_layer, c.n_embd, c.n_vocab), (40, 3072, 262_144));
    let attn: Vec<usize> = (0..40).filter(|&i| c.mixers[i] == Mixer::Attn).collect();
    assert_eq!(attn, [3, 7, 12, 17, 22, 27, 32, 36]);
    let none: Vec<usize> = (0..40).filter(|&i| c.ffns[i] == Ffn::None).collect();
    assert_eq!(none, [2, 6, 11, 16, 21, 26, 31, 35]);
    assert_eq!(c.ffns[0], Ffn::Dense(12_288));
    assert_eq!(c.ffns[4], Ffn::Moe(4096));
    assert_eq!(c.gdn_channels(), 16_896);
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i)
}

fn log_sum_exp(v: &[f32]) -> f64 {
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let s: f64 = v.iter().map(|&x| f64::from(x - max).exp()).sum();
    f64::from(max) + s.ln()
}

/// On failure, the per-block stream sums of "The capital of France is"
/// against `llama-eval-callback`'s `l_out-<il>` sums, to find the first
/// diverging block.
fn print_layer_sums(m: &qwen4_engine::nemochonk::model::Model, pool: &Pool) {
    let want: Vec<f64> =
        serde_json::from_str(include_str!("fixtures/nemochonk/layer_sums.json")).expect("sums");
    let tokens: Vec<u32> = serde_json::from_str::<Vec<serde_json::Value>>(include_str!(
        "fixtures/nemochonk/logits.json"
    ))
    .expect("fixture")[0]["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(|v| u32::try_from(v.as_u64().expect("id")).expect("u32"))
        .collect();
    let got = forward::layer_sums(m, pool, &tokens).expect("layer sums");
    for (il, (g, w)) in got.iter().zip(&want).enumerate() {
        eprintln!("l_out-{il}: ours {g:.4} llama.cpp {w:.4} diff {:.4}", g - w);
    }
}

/// Every case runs through `Session<NemoCpuStepper>` from empty, in
/// prefill spans of [`SPAN`] tokens, so the session's span log and
/// checkpoints run against the real model too; the 3,000-token case runs
/// about 950 positions with the lightning indexer restricting attention.
#[test]
#[ignore = "long: run with --release -- --ignored --nocapture"]
fn next_token_distribution_matches_llama_cpp() {
    // cargo test -p qwen4-engine --release --test nemochonk_logits_parity -- --ignored --nocapture
    let Some(path) = nemochonk_common::gguf() else {
        return;
    };
    let m = Arc::new(qwen4_engine::nemochonk::model::Model::open(&path).expect("open"));
    let pool = Arc::new(Pool::new(0));
    let never = || false;
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("fixtures/nemochonk/logits.json")).expect("fixture");
    let mut failures = Vec::new();
    for c in cases {
        let tokens: Vec<u32> = c["tokens"]
            .as_array()
            .expect("tokens")
            .iter()
            .map(|v| u32::try_from(v.as_u64().expect("id")).expect("u32"))
            .collect();
        let stepper = NemoCpuStepper::new(Arc::clone(&m), Arc::clone(&pool), CTX);
        let mut session = Session::new(stepper, SessionConfig::new(CTX)).expect("session");
        let mut logits = None;
        let t0 = Instant::now();
        for span in tokens.chunks(SPAN) {
            logits = session.prefill(span, &never).expect("prefill");
            if tokens.len() > SPAN {
                eprintln!(
                    "  {} / {} tokens, {:.1}s",
                    session.tokens().len(),
                    tokens.len(),
                    t0.elapsed().as_secs_f64()
                );
            }
        }
        let secs = t0.elapsed().as_secs_f64();
        let logits = logits.expect("a prefill returns logits");
        assert_eq!(session.tokens(), &tokens[..]);
        let lse = log_sum_exp(&logits);
        let top = c["top"].as_array().expect("top");
        let want_best = usize::try_from(top[0][0].as_u64().expect("id")).expect("usize");
        let mut worst = 0f64;
        for pair in top.iter().take(10) {
            let id = usize::try_from(pair[0].as_u64().expect("id")).expect("usize");
            let want = pair[1].as_f64().expect("logprob");
            let got = f64::from(logits[id]) - lse;
            worst = worst.max((got - want).abs());
            if got.is_nan() || (got - want).abs() >= 0.15 {
                failures.push(format!(
                    "{} tokens: token {id}: logprob {got} vs llama.cpp {want}",
                    tokens.len()
                ));
            }
        }
        let best = argmax(&logits);
        eprintln!(
            "{} tokens: argmax {best} (llama.cpp {want_best}), max |dlogprob| top10 {worst:.4}, {secs:.1}s ({:.2} tok/s)",
            tokens.len(),
            f64::from(u32::try_from(tokens.len()).expect("u32")) / secs
        );
        if best != want_best {
            failures.push(format!(
                "{} tokens: argmax {best} vs llama.cpp {want_best}",
                tokens.len()
            ));
        }
    }
    if !failures.is_empty() {
        let report = failures.join("\n");
        eprintln!("{report}");
        print_layer_sums(&m, &pool);
        panic!("{report}");
    }
}
