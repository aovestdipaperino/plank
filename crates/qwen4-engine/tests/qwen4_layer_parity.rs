// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Replays the strict-FP C's Qwen4 layer fixtures
//! (`fixtures/qwen4/layers.json`, recorded at `refs/ds4` 68ba9aa5 by the
//! out-of-repo harness `~/.plank/oracle/qwen4/harness.c`, family `layers`).
//! Model-gated: each test passes with a message when its GGUF is absent.

mod qwen4_common;

use std::path::PathBuf;
use std::sync::OnceLock;

use qwen4_common::{
    Class, Rng, bits, compare, fixture, fnv1a64, q4k_path, q8_path, seeded, shared_model,
};
use qwen4_engine::quant::f16;
use qwen4_engine::qwen4::attn::{self, AttnCache};
use qwen4_engine::qwen4::gdn::{self, GdnState};
use qwen4_engine::qwen4::hc;
use qwen4_engine::qwen4::model::{AttnWeights, Mixer, Model};
use qwen4_engine::qwen4::moe;
use qwen4_engine::qwen4::ple::{self, PleHash, PleState};
use qwen4_engine::qwen4::pool::Pool;
use qwen4_engine::qwen4::rope::{Rope, text_pos3};
use qwen4_engine::qwen4::state::KvF16;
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

/// `pos3[t] = [t, t, t]` for `t <= pos`.
fn text_positions(pos: usize) -> Vec<[u32; 3]> {
    (0..=pos)
        .map(|t| text_pos3(u32::try_from(t).expect("position fits u32")))
        .collect()
}

fn sel_of(v: &Value, pos: usize) -> Vec<u32> {
    if v.as_str() == Some("dense") {
        (0..=u32::try_from(pos).expect("u32")).collect()
    } else {
        u32s(v)
    }
}

#[test]
fn select_matches_the_c() {
    // Runs without a model: every input is in the fixture or regenerated.
    const DI: usize = 128;
    let rope = Rope::new(64, 1e7, 1_048_576, None);
    for c in cases("select") {
        let pos = usize_of(&c["pos"]);
        let tie = c["tie"].as_str().expect("tie");
        let mut idx_k = vec![0.0f32; (pos + 1) * DI];
        if !c["k_seed"].is_null() {
            let keys = seeded(u64_of(&c["k_seed"]), pos * DI, f32_of(&c["k_scale"]));
            idx_k[..pos * DI].copy_from_slice(&keys);
        }
        let mut pos3 = text_positions(pos);
        if !c["dup"].is_null() {
            let (src, first, end) = (
                usize_of(&c["dup"]["src"]),
                usize_of(&c["dup"]["first"]),
                usize_of(&c["dup"]["end"]),
            );
            for b in first..end {
                idx_k.copy_within(src * 4 * DI..(src + 1) * 4 * DI, b * 4 * DI);
            }
        }
        for o in c["pos3_override"].as_array().expect("pos3_override") {
            let o = u32s(o);
            pos3[o[0] as usize] = [o[1], o[2], o[3]];
        }
        idx_k[pos * DI..].copy_from_slice(&bits(&c["k_pos"]));
        let gap = f32_of(&c["gap"]);
        let sel = attn::select_blocks(
            &bits(&c["qi"]),
            &bits(&c["q_norm"]),
            &bits(&c["k_norm"]),
            &idx_k,
            &pos3,
            pos,
            &rope,
            1.0e-6,
            2048,
        );
        let want = u32s(&c["sel"]);
        // The 512th best score: the scale of the near-tie rule below.
        let score512 = f32_of(&c["score512"]);
        if !cfg!(target_os = "macos") && gap < 1e-5 * score512.abs() {
            // A 1-ulp rope difference off macOS could reorder a near-tie.
            println!(
                "select pos {pos} {tie}: gap {gap:e} below 1e-5 * |{score512:e}|, not asserted off macOS"
            );
            continue;
        }
        assert_eq!(sel, want, "select pos {pos} tie {tie}");
        println!(
            "select pos {pos} {tie}: {} indices exact, gap {gap:e}",
            sel.len()
        );
    }
}

/// An attention case's cache before the step, regenerated from its seed.
fn attn_cache(cfg: &qwen4_engine::qwen4::Config, c: &Value) -> AttnCache {
    let pos = usize_of(&c["pos"]);
    let kv_dim = cfg.n_head_kv * cfg.head_dim;
    let scale = f32_of(&c["hist_scale"]);
    let mut r = Rng::new(u64_of(&c["hist_seed"]));
    let k = r.fill(pos * kv_dim, scale);
    let v = r.fill(pos * kv_dim, scale);
    let idx_k = r.fill(pos * cfg.idx_head_dim, scale);
    AttnCache { k, v, idx_k }
}

/// One attention step of case `c` on `pool`: the output and the cache.
fn attn_run(m: &Model, pool: &Pool, c: &Value) -> (Vec<f32>, AttnCache) {
    let cfg = m.config();
    let il = usize_of(&c["layer"]);
    let Mixer::Attn(w) = &m.layer(il).mixer else {
        panic!("layer {il} is not attention");
    };
    let pos = usize_of(&c["pos"]);
    let rope = Rope::from_config(cfg, None);
    let mut cache = attn_cache(cfg, c);
    assert_eq!(cache.len(), pos);
    let x = seeded(u64_of(&c["x_seed"]), cfg.n_embd, f32_of(&c["x_scale"]));
    let mut out = vec![0.0f32; cfg.n_embd];
    attn::step(
        m,
        pool,
        w,
        cfg,
        &rope,
        &mut cache,
        &text_positions(pos),
        &x,
        &mut out,
    )
    .expect("attention");
    assert_eq!(cache.len(), pos + 1);
    (out, cache)
}

#[test]
fn attention_matches_the_c() {
    for c in cases("attn") {
        let Some(m) = model_for(c, "attention_matches_the_c") else {
            continue;
        };
        let cfg = m.config();
        let (il, pos) = (usize_of(&c["layer"]), usize_of(&c["pos"]));
        let Mixer::Attn(w) = &m.layer(il).mixer else {
            panic!("layer {il} is not attention");
        };
        let name = format!("attention layer {il} pos {pos}");
        let x = seeded(u64_of(&c["x_seed"]), cfg.n_embd, f32_of(&c["x_scale"]));
        let idx_q = m.rows(&w.idx_q).expect("indexer q");
        let qi: Vec<f32> = (0..idx_q.rows).map(|r| idx_q.dot(r, &x)).collect();
        compare(&format!("{name} qi"), &qi, &bits(&c["qi"]), Class::Exact);
        let (out, cache) = attn_run(m, pool(), c);
        let sel = attn::select_blocks(
            &qi,
            &m.f32s(&w.idx_q_norm).expect("q norm"),
            &m.f32s(&w.idx_k_norm).expect("k norm"),
            &cache.idx_k,
            &text_positions(pos),
            pos,
            &Rope::from_config(cfg, None),
            cfg.rms_eps,
            cfg.idx_top_k,
        );
        assert_eq!(sel, sel_of(&c["sel"], pos), "{name}: selection");
        let rep = compare(&format!("{name} out"), &out, &bits(&c["out"]), Class::Libm);
        println!(
            "{name}: qi exact, {} selected, out {:.4} bit-identical",
            sel.len(),
            rep.fraction()
        );
    }
}

#[test]
fn attention_threads_do_not_change_the_result() {
    let one = Pool::new(1);
    for c in cases("attn") {
        let pos = usize_of(&c["pos"]);
        if c["layer"] != 3 || (pos != 2051 && pos != 2054) {
            continue;
        }
        let Some(m) = model_for(c, "attention_threads_do_not_change_the_result") else {
            return;
        };
        let (o1, c1) = attn_run(m, &one, c);
        let (on, cn) = attn_run(m, pool(), c);
        compare(
            &format!("attention pos {pos} 1 vs N threads"),
            &o1,
            &on,
            Class::Exact,
        );
        assert_eq!(c1, cn, "attention pos {pos}: cache 1 vs N threads");
        println!(
            "attention pos {pos}: 1 and {} threads bit-identical",
            pool().threads()
        );
    }
}

/// An attention case's history as a session cache: K and V rounded to f16
/// on write, raw keys f32, a block key (`block_key`, rounded) per complete
/// block, as the GPU stores them.
fn attn_cache_f16(m: &Model, w: &AttnWeights, c: &Value, pos3: &[[u32; 3]]) -> KvF16 {
    let cfg = m.config();
    let f32s = attn_cache(cfg, c);
    let k_norm = m.f32s(&w.idx_k_norm).expect("k norm");
    let rope = Rope::from_config(cfg, None);
    let di = cfg.idx_head_dim;
    let mut block_k = Vec::new();
    for b in 0..f32s.len() / 4 {
        let key = attn::block_key(
            &f32s.idx_k[b * 4 * di..(b + 1) * 4 * di],
            &k_norm,
            pos3[b * 4],
            &rope,
            cfg.rms_eps,
        );
        block_k.extend(key.iter().map(|&x| f16::from_f32(x)));
    }
    KvF16 {
        k: f32s.k.iter().map(|&x| f16::from_f32(x)).collect(),
        v: f32s.v.iter().map(|&x| f16::from_f32(x)).collect(),
        idx_k: f32s.idx_k,
        block_k,
    }
}

#[test]
fn attention_f16_tracks_the_c() {
    // The bound is stated before measuring: per case, max |r - c| <= 5e-3 *
    // max(1, max |c|) over `out`. f16 stores each K/V value with a relative
    // step of 2^-11, and the output is a convex combination of V rows under
    // a softmax perturbed by rounded K. A miss is a finding, not a reason to
    // widen the bound.
    for c in cases("attn") {
        let Some(m) = model_for(c, "attention_f16_tracks_the_c") else {
            continue;
        };
        let cfg = m.config();
        let (il, pos) = (usize_of(&c["layer"]), usize_of(&c["pos"]));
        let Mixer::Attn(w) = &m.layer(il).mixer else {
            panic!("layer {il} is not attention");
        };
        let name = format!("f16 attention layer {il} pos {pos}");
        let pos3 = text_positions(pos);
        let rope = Rope::from_config(cfg, None);
        let mut cache = attn_cache_f16(m, w, c, &pos3);
        assert_eq!(cache.len(), pos);
        let x = seeded(u64_of(&c["x_seed"]), cfg.n_embd, f32_of(&c["x_scale"]));
        let mut out = vec![0.0f32; cfg.n_embd];
        attn::step_f16(m, pool(), w, cfg, &rope, &mut cache, &pos3, &x, &mut out)
            .expect("f16 attention");
        assert_eq!(cache.len(), pos + 1);
        assert_eq!(cache.blocks(), (pos + 1) / 4);
        let idx_q = m.rows(&w.idx_q).expect("indexer q");
        let qi: Vec<f32> = (0..idx_q.rows).map(|r| idx_q.dot(r, &x)).collect();
        let keys: Vec<f32> = cache.block_k.iter().map(|&h| f16::to_f32(h)).collect();
        let sel = attn::select_from_keys(
            &qi,
            &m.f32s(&w.idx_q_norm).expect("q norm"),
            &keys,
            &pos3,
            pos,
            &rope,
            cfg.rms_eps,
            cfg.idx_top_k,
        );
        assert_eq!(sel, sel_of(&c["sel"], pos), "{name}: selection");
        let want = bits(&c["out"]);
        let scale = want.iter().fold(1.0f32, |a, v| a.max(v.abs()));
        let (mut worst, mut same) = (0.0f32, 0usize);
        for (&r, &w) in out.iter().zip(&want) {
            if r.to_bits() == w.to_bits() {
                same += 1;
            }
            worst = worst.max((r - w).abs());
        }
        let ratio = worst / (5e-3 * scale);
        println!(
            "{name}: {same}/{} bit-identical, worst {worst:e}, {ratio:.4} of the bound, selection exact",
            want.len()
        );
        assert!(
            worst <= 5e-3 * scale,
            "{name}: worst {worst:e} over 5e-3 * {scale:e}"
        );
    }
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array().expect("array").iter().map(usize_of).collect()
}

#[test]
fn route_matches_the_c() {
    // Runs without a model: the recorded router logits to the reference's top-8.
    for c in cases("moe") {
        let r = moe::route(&bits(&c["logits"]), 8);
        assert_eq!(
            r.experts,
            usizes(&c["sel"]),
            "{} layer {} x_seed {}",
            c["file"],
            c["layer"],
            c["x_seed"]
        );
        assert_eq!(r.weights.len(), 8);
    }
    println!("{} routes exact", cases("moe").len());
}

#[test]
fn moe_matches_the_c() {
    for c in cases("moe") {
        let Some(m) = model_for(c, "moe_matches_the_c") else {
            continue;
        };
        let cfg = m.config();
        let il = usize_of(&c["layer"]);
        let w = &m.layer(il).ffn;
        let name = format!(
            "moe {} layer {il} x_seed {}",
            c["file"].as_str().expect("file"),
            c["x_seed"]
        );
        let x = seeded(u64_of(&c["x_seed"]), cfg.n_embd, f32_of(&c["x_scale"]));
        let router = m.rows(&w.router).expect("router");
        let logits: Vec<f32> = (0..router.rows).map(|r| router.dot(r, &x)).collect();
        compare(
            &format!("{name} logits"),
            &logits,
            &bits(&c["logits"]),
            Class::Exact,
        );
        let mut out = vec![0.0f32; cfg.n_embd];
        let route = moe::step(m, pool(), w, cfg, &x, &mut out, None).expect("moe");
        assert_eq!(route.experts, usizes(&c["sel"]), "{name}: selection");
        let rep = compare(&format!("{name} out"), &out, &bits(&c["out"]), Class::Libm);
        println!(
            "{name}: logits and selection exact, out {:.4} bit-identical",
            rep.fraction()
        );
    }
}

#[test]
fn moe_threads_do_not_change_the_result() {
    let c = &cases("moe")[0];
    let Some(m) = model_for(c, "moe_threads_do_not_change_the_result") else {
        return;
    };
    let cfg = m.config();
    let w = &m.layer(usize_of(&c["layer"])).ffn;
    let x = seeded(u64_of(&c["x_seed"]), cfg.n_embd, f32_of(&c["x_scale"]));
    let (mut o1, mut on) = (vec![0.0f32; cfg.n_embd], vec![0.0f32; cfg.n_embd]);
    let r1 = moe::step(m, &Pool::new(1), w, cfg, &x, &mut o1, None).expect("moe");
    let rn = moe::step(m, pool(), w, cfg, &x, &mut on, None).expect("moe");
    assert_eq!(r1, rn);
    compare("moe 1 vs N threads", &o1, &on, Class::Exact);
    // Pinning the router's own choice changes nothing.
    let mut op = vec![0.0f32; cfg.n_embd];
    let rp = moe::step(m, pool(), w, cfg, &x, &mut op, Some(&r1.experts)).expect("moe");
    assert_eq!(rp, r1);
    compare("moe pinned to its own route", &op, &o1, Class::Exact);
}
