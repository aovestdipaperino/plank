// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Replays the strict-FP C's Qwen4 kernel fixtures
//! (`fixtures/qwen4/kernels.json`, recorded at `refs/ds4` 68ba9aa5 by the
//! out-of-repo harness `~/.plank/oracle/qwen4/harness.c`). Every test here
//! runs without a model: the inputs are in the fixture or regenerated from
//! its seeds.

mod qwen4_common;

use ds4_engine::quant::{bf16, f16, f32 as qf32, q4_k, q8_0};
use ds4_engine::qwen4::ops;
use ds4_engine::qwen4::ple::{PleHash, step_rows};
use ds4_engine::qwen4::rope::Rope;
use qwen4_common::{Class, bits, compare, fixture, seeded};
use serde_json::Value;

fn hex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
        .collect()
}

type Dequant = fn(&[u8], &mut [f32]);
type Dot = fn(&[u8], &[f32]) -> f32;

fn kernels(ty: &str) -> (Dequant, Dot) {
    match ty {
        "F32" => (qf32::dequant_row, qf32::dot_f64),
        "F16" => (f16::dequant_row, f16::dot_f64),
        "BF16" => (bf16::dequant_row, bf16::dot_f64),
        "Q8_0" => (q8_0::dequant_row, q8_0::dot_f64),
        "Q4_K" => (q4_k::dequant_row, q4_k::dot_f64),
        _ => panic!("unexpected type {ty}"),
    }
}

fn str_of<'a>(v: &'a Value, k: &str) -> &'a str {
    v[k].as_str().unwrap_or_else(|| panic!("{k}"))
}

#[test]
fn dequant_rows_match_the_c() {
    let k = fixture("kernels.json");
    let cases = k["dequant"].as_array().expect("dequant");
    assert!(!cases.is_empty());
    for c in cases {
        let name = format!(
            "{} {} row {}",
            str_of(c, "file"),
            str_of(c, "tensor"),
            c["row"]
        );
        let (dequant, dot) = kernels(str_of(c, "type"));
        let row = hex(str_of(c, "bytes"));
        let want = bits(&c["out"]);
        let mut got = vec![0.0f32; want.len()];
        dequant(&row, &mut got);
        compare(&format!("{name} dequant"), &got, &want, Class::Exact);
        let x = seeded(c["x_seed"].as_u64().expect("x_seed"), want.len(), 1.0);
        let want_dot = f32::from_bits(u32::try_from(c["dot"].as_u64().expect("dot")).expect("u32"));
        compare(
            &format!("{name} dot"),
            &[dot(&row, &x)],
            &[want_dot],
            Class::Exact,
        );
    }
    println!("{} dequant rows and dots bit-identical", cases.len());
}

fn bits_of(v: &Value) -> f32 {
    f32::from_bits(u32::try_from(v.as_u64().expect("u32 bits")).expect("u32"))
}

fn uint(v: &Value, k: &str) -> usize {
    usize::try_from(v[k].as_u64().unwrap_or_else(|| panic!("{k}"))).expect("usize")
}

fn yarn(v: &Value) -> Option<f64> {
    v["yarn_factor"].as_f64()
}

#[test]
fn norms_match_the_c() {
    let k = fixture("kernels.json");
    let cases = k["norm"].as_array().expect("norm");
    assert!(!cases.is_empty());
    for c in cases {
        let func = str_of(c, "fn");
        let (groups, n) = (uint(c, "groups"), uint(c, "n"));
        let eps = bits_of(&c["eps"]);
        let x = seeded(
            c["x_seed"].as_u64().expect("x_seed"),
            groups * n,
            bits_of(&c["x_scale"]),
        );
        let g = c["g_seed"]
            .as_u64()
            .map(|s| seeded(s, groups * n, bits_of(&c["g_scale"])));
        let want = bits(&c["out"]);
        let mut got = vec![0.0f32; groups * n];
        match func {
            "l2norm" => {
                got.copy_from_slice(&x);
                ops::l2norm(&mut got);
            }
            "grouped_rms" => ops::grouped_rms(&mut got, &x, g.as_deref(), groups, eps),
            "rms" | "rms_noweight" => ops::rms(&mut got, &x, g.as_deref(), eps),
            _ => panic!("unexpected norm {func}"),
        }
        let name = format!("{func} {groups}x{n} scale {:e}", bits_of(&c["x_scale"]));
        compare(&name, &got, &want, Class::Exact);
    }
    println!("{} norm cases bit-identical", cases.len());
}

#[test]
fn activations_match_the_c() {
    let k = fixture("kernels.json");
    for c in k["scalar"].as_array().expect("scalar") {
        let f = str_of(c, "fn");
        let x = bits(&c["x"]);
        let act: fn(f32) -> f32 = match f {
            "sigmoid" => ops::sigmoid_stable,
            "silu" => ops::silu,
            "softplus" => ops::softplus,
            _ => panic!("unexpected scalar {f}"),
        };
        let got: Vec<f32> = x.iter().map(|&v| act(v)).collect();
        let rep = compare(f, &got, &bits(&c["y"]), Class::Libm);
        println!(
            "{f}: {}/{} bit-identical ({:.4})",
            rep.identical,
            rep.n,
            rep.fraction()
        );
    }
}

#[test]
fn rope_tables_match_the_c() {
    let k = fixture("kernels.json");
    for c in k["rope_freq"].as_array().expect("rope_freq") {
        let ctx = u32::try_from(c["native_ctx"].as_u64().expect("native_ctx")).expect("u32");
        let r = Rope::new(64, 1e7, ctx, yarn(c));
        let name = format!("rope table yarn {:?}", yarn(c));
        let rep = compare(&name, r.freq(), &bits(&c["freq"]), Class::Libm);
        compare(
            &format!("{name} mscale"),
            &[r.mscale()],
            &[bits_of(&c["mscale"])],
            Class::Libm,
        );
        println!("{name}: {}/{} bit-identical", rep.identical, rep.n);
    }
}

#[test]
fn rope_matches_the_c() {
    let k = fixture("kernels.json");
    let cases = k["rope"].as_array().expect("rope");
    assert_eq!(cases.len(), 32);
    let (mut identical, mut total) = (0, 0);
    for c in cases {
        let r = Rope::new(64, 1e7, 1_048_576, yarn(c));
        let width = uint(c, "width");
        let p: Vec<u32> = c["p3"]
            .as_array()
            .expect("p3")
            .iter()
            .map(|v| u32::try_from(v.as_u64().expect("p")).expect("u32"))
            .collect();
        let mut x = seeded(c["x_seed"].as_u64().expect("x_seed"), width, 1.0);
        r.apply(&mut x, [p[0], p[1], p[2]]);
        let name = format!("rope yarn {:?} width {width} p3 {p:?}", yarn(c));
        let rep = compare(&name, &x, &bits(&c["out"]), Class::Libm);
        identical += rep.identical;
        total += rep.n;
    }
    println!("rope: {identical}/{total} values bit-identical");
}

fn u32s(v: &Value) -> Vec<u32> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| u32::try_from(x.as_u64().expect("int")).expect("u32"))
        .collect()
}

#[test]
fn ple_step_matches_the_c() {
    let k = fixture("kernels.json");
    let p = &k["ple_step"];
    let h = PleHash {
        multipliers: p["multipliers"]
            .as_array()
            .expect("multipliers")
            .iter()
            .map(|m| m.as_str().expect("u64 string").parse().expect("u64"))
            .collect(),
        head_offsets: u32s(&p["head_offsets"])
            .into_iter()
            .map(u64::from)
            .collect(),
        head_vocab: u32s(&p["head_vocab"]).into_iter().map(u64::from).collect(),
        eos: u32::try_from(p["eos"].as_u64().expect("eos")).expect("u32"),
        ngram: 3,
        heads_per_ngram: 8,
    };
    let cases = p["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 6);
    for c in cases {
        let tokens = u32s(&c["tokens"]);
        let want = c["rows"].as_array().expect("rows");
        let mut prev = vec![h.eos; h.ngram - 1];
        for (i, &t) in tokens.iter().enumerate() {
            let mut rows = [0u32; 16];
            step_rows(&h, t, &mut prev, &mut rows);
            assert_eq!(rows.to_vec(), u32s(&want[i]), "tokens {tokens:?} step {i}");
        }
    }
    println!("{} ple_step sequences exact", cases.len());
}
