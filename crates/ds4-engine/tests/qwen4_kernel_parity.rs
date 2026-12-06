// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Replays the strict-FP C's Qwen4 kernel fixtures
//! (`fixtures/qwen4/kernels.json`, recorded at `refs/ds4` 68ba9aa5 by the
//! out-of-repo harness `~/.plank/oracle/qwen4/harness.c`). Every test here
//! runs without a model: the inputs are in the fixture or regenerated from
//! its seeds.

mod qwen4_common;

use ds4_engine::quant::{bf16, f16, f32 as qf32, q4_k, q8_0};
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
