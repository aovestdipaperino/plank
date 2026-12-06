// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Replays the strict-FP C's Qwen4 layer fixtures
//! (`fixtures/qwen4/layers.json`, recorded at `refs/ds4` 68ba9aa5 by the
//! out-of-repo harness `~/.plank/oracle/qwen4/harness.c`, family `layers`).
//! Model-gated: each test passes with a message when its GGUF is absent.

mod qwen4_common;

use std::path::PathBuf;
use std::sync::OnceLock;

use ds4_engine::qwen4::hc;
use ds4_engine::qwen4::model::Model;
use ds4_engine::qwen4::ple::{self, PleHash, PleState};
use ds4_engine::qwen4::pool::Pool;
use qwen4_common::{
    Class, bits, compare, fixture, fnv1a64, q4k_path, q8_path, seeded, shared_model,
};
use serde_json::Value;

/// One pool per test binary, at the machine's thread count.
fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| Pool::new(0))
}

fn layers() -> &'static Value {
    static LAYERS: OnceLock<Value> = OnceLock::new();
    LAYERS.get_or_init(|| fixture("layers.json"))
}

fn path_for(file: &str) -> Option<PathBuf> {
    match file {
        "Q4K" => q4k_path(),
        "Q8" => q8_path(),
        _ => panic!("unexpected file {file}"),
    }
}

/// The case's model, or `None` (with a message) when its file is absent.
fn model_for(case: &Value, test: &str) -> Option<&'static Model> {
    let file = case["file"].as_str().expect("file");
    let Some(p) = path_for(file) else {
        println!("{test}: {file} GGUF absent, case skipped");
        return None;
    };
    Some(shared_model(&p))
}

fn f32_of(v: &Value) -> f32 {
    f32::from_bits(u32::try_from(v.as_u64().expect("f32 bits")).expect("u32"))
}

fn u64_of(v: &Value) -> u64 {
    v.as_u64().expect("integer")
}

fn usize_of(v: &Value) -> usize {
    usize::try_from(u64_of(v)).expect("usize")
}

fn cases(family: &str) -> &'static [Value] {
    layers()[family].as_array().expect("family")
}

#[test]
fn hc_mix_matches_the_c() {
    for c in cases("hc") {
        let Some(m) = model_for(c, "hc_mix_matches_the_c") else {
            return;
        };
        let w = match &c["layer"] {
            Value::String(s) if s == "output" => m.output_hc(),
            l => {
                let layer = m.layer(usize_of(l));
                match c["which"].as_str().expect("which") {
                    "attn" => &layer.hc_attn,
                    "ffn" => &layer.hc_ffn,
                    w => panic!("unexpected which {w}"),
                }
            }
        };
        let cfg = m.config();
        let r = seeded(u64_of(&c["r_seed"]), cfg.hc_dim(), f32_of(&c["r_scale"]));
        let mut mixed = vec![0.0f32; cfg.n_embd];
        let want_inj = (!c["inj"].is_null()).then(|| bits(&c["inj"]));
        let mut inj = vec![0.0f32; cfg.n_hc];
        hc::mix(
            m,
            pool(),
            w,
            &r,
            &mut mixed,
            want_inj.as_ref().map(|_| inj.as_mut_slice()),
        )
        .expect("mix");
        let name = format!(
            "hc layer {} {} r_scale {}",
            c["layer"],
            c["which"],
            f32_of(&c["r_scale"])
        );
        let rep = compare(
            &format!("{name} mixed"),
            &mixed,
            &bits(&c["mixed"]),
            Class::Libm,
        );
        println!("{name}: mixed {:.4} bit-identical", rep.fraction());
        if let Some(want) = want_inj {
            let rep = compare(&format!("{name} inj"), &inj, &want, Class::Libm);
            println!("{name}: inj {:.4} bit-identical", rep.fraction());
        }
    }
}

fn u32s(v: &Value) -> Vec<u32> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| u32::try_from(u64_of(x)).expect("u32"))
        .collect()
}

#[test]
fn ple_matches_the_c() {
    for run in cases("ple") {
        let Some(m) = model_for(run, "ple_matches_the_c") else {
            return;
        };
        let cfg = m.config();
        let w = m.layer(cfg.ple_layer).ple.as_ref().expect("PLE layer");
        let h = PleHash::from_config(cfg);
        let mut st = PleState::new(cfg);
        let (mut identical, mut total) = (0, 0);
        for (i, step) in run["steps"].as_array().expect("steps").iter().enumerate() {
            let token = u32::try_from(u64_of(&step["token"])).expect("token");
            let mut prev = st.prev.clone();
            let mut rows = vec![0u32; cfg.ple_heads()];
            ple::step_rows(&h, token, &mut prev, &mut rows);
            assert_eq!(rows, u32s(&step["rows"]), "step {i} token {token} rows");
            let mut r = seeded(
                u64_of(&step["r_seed"]),
                cfg.hc_dim(),
                f32_of(&step["r_scale"]),
            );
            ple::apply(m, pool(), w, &mut st, token, &mut r).expect("ple");
            let rep = compare(
                &format!("ple step {i} token {token}"),
                &r,
                &bits(&step["r_out"]),
                Class::Libm,
            );
            identical += rep.identical;
            total += rep.n;
        }
        assert_eq!(
            format!("{:016x}", fnv1a64(&st.hist)),
            run["hist_hash"].as_str().expect("hash"),
            "ple hist hash"
        );
        assert_eq!(st.prev, u32s(&run["prev"]), "ple prev");
        println!("ple run: R {identical}/{total} bit-identical, hist hash and prev exact");
    }
}
