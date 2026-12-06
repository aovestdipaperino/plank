// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Replays the strict-FP C's Qwen4 layer fixtures
//! (`fixtures/qwen4/layers.json`, recorded at `refs/ds4` 68ba9aa5 by the
//! out-of-repo harness `~/.plank/oracle/qwen4/harness.c`, family `layers`).
//! Model-gated: each test passes with a message when its GGUF is absent.

mod qwen4_common;

use std::path::PathBuf;
use std::sync::OnceLock;

use ds4_engine::qwen4::gdn::{self, GdnState};
use ds4_engine::qwen4::hc;
use ds4_engine::qwen4::model::Mixer;
use ds4_engine::qwen4::model::Model;
use ds4_engine::qwen4::ple::{self, PleHash, PleState};
use ds4_engine::qwen4::pool::Pool;
use qwen4_common::{
    Class, Rng, bits, compare, fixture, fnv1a64, q4k_path, q8_path, seeded, shared_model,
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

/// A GDN case's starting state, regenerated from its seed.
fn gdn_state(m: &Model, c: &Value) -> GdnState {
    let mut st = GdnState::new(m.config());
    if c["state"].as_str() == Some("seeded") {
        let mut r = Rng::new(u64_of(&c["state_seed"]));
        st.s = r.fill(st.s.len(), f32_of(&c["state_scale"]));
        st.hist = r.fill(st.hist.len(), f32_of(&c["hist_scale"]));
    }
    st
}

/// Runs every step of a GDN case on `pool`: the outputs and the final state.
fn gdn_run(m: &Model, pool: &Pool, c: &Value) -> (Vec<Vec<f32>>, GdnState) {
    let cfg = m.config();
    let il = usize_of(&c["layer"]);
    let Mixer::Gdn(w) = &m.layer(il).mixer else {
        panic!("layer {il} is not GDN");
    };
    let mut st = gdn_state(m, c);
    let mut outs = Vec::new();
    for step in c["steps"].as_array().expect("steps") {
        let x = seeded(
            u64_of(&step["x_seed"]),
            cfg.n_embd,
            f32_of(&step["x_scale"]),
        );
        let mut out = vec![0.0f32; cfg.n_embd];
        gdn::step(m, pool, w, cfg, &mut st, &x, &mut out).expect("gdn");
        outs.push(out);
    }
    (outs, st)
}

#[test]
fn gdn_matches_the_c() {
    for c in cases("gdn") {
        let Some(m) = model_for(c, "gdn_matches_the_c") else {
            continue;
        };
        let name = format!(
            "gdn {} layer {} state {} x_scale {}",
            c["file"].as_str().expect("file"),
            c["layer"],
            c["state"].as_str().expect("state"),
            f32_of(&c["steps"][0]["x_scale"])
        );
        let (outs, st) = gdn_run(m, pool(), c);
        let (mut identical, mut total) = (0, 0);
        for (i, (out, step)) in outs
            .iter()
            .zip(c["steps"].as_array().expect("steps"))
            .enumerate()
        {
            let rep = compare(
                &format!("{name} step {i}"),
                out,
                &bits(&step["out"]),
                Class::Libm,
            );
            identical += rep.identical;
            total += rep.n;
        }
        let samples = c["state_samples"].as_array().expect("samples");
        let got: Vec<f32> = samples.iter().map(|p| st.s[usize_of(&p[0])]).collect();
        let want: Vec<f32> = samples.iter().map(|p| f32_of(&p[1])).collect();
        compare(&format!("{name} state samples"), &got, &want, Class::Libm);
        assert_eq!(
            format!("{:016x}", fnv1a64(&st.hist)),
            c["hist_hash"].as_str().expect("hist_hash"),
            "{name}: conv history hash"
        );
        let s_hash =
            format!("{:016x}", fnv1a64(&st.s)) == c["state_hash"].as_str().expect("state_hash");
        println!("{name}: out {identical}/{total} bit-identical, state hash match {s_hash}");
    }
}

#[test]
fn gdn_threads_do_not_change_the_result() {
    let c = cases("gdn")
        .iter()
        .find(|c| c["file"] == "Q4K" && c["layer"] == 0 && c["state"] == "seeded")
        .expect("a seeded layer 0 case");
    let Some(m) = model_for(c, "gdn_threads_do_not_change_the_result") else {
        return;
    };
    let one = Pool::new(1);
    let (o1, s1) = gdn_run(m, &one, c);
    let (on, sn) = gdn_run(m, pool(), c);
    for (a, b) in o1.iter().zip(&on) {
        compare("gdn out 1 vs N threads", a, b, Class::Exact);
    }
    compare("gdn state 1 vs N threads", &s1.s, &sn.s, Class::Exact);
    compare("gdn hist 1 vs N threads", &s1.hist, &sn.hist, Class::Exact);
    println!("gdn: 1 and {} threads bit-identical", pool().threads());
}
