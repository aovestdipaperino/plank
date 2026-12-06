// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Replays `fixtures/kernels.json` (written by `tools/ds4-kernel-oracle`, the
//! C kernels from `refs/ds4/ds4.c`) against the Rust quant kernels. No C is
//! needed at test time.
//!
//! Numeric policy: integer results (quantized bytes, block scales as bit
//! patterns) match exactly. Final f32 results are compared by bit pattern
//! when the Rust reproduces the scalar C's summation order, which the oracle
//! is compiled to (strict FP, no NEON); each test names which it uses.

use std::collections::HashMap;
use std::sync::OnceLock;

use ds4_engine::quant::{f16, q8_0};
use serde_json::Value;

fn fixtures() -> &'static Value {
    static F: OnceLock<Value> = OnceLock::new();
    F.get_or_init(|| {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/kernels.json");
        serde_json::from_str(&std::fs::read_to_string(path).expect("kernels.json")).expect("json")
    })
}

fn cases(family: &str) -> &'static Vec<Value> {
    fixtures()["families"][family]["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("family {family}"))
}

fn hex(v: &Value) -> Vec<u8> {
    let s = v.as_str().expect("hex string");
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex"))
        .collect()
}

fn bits(v: &Value) -> u32 {
    u32::try_from(v.as_u64().expect("u32 bits")).expect("fits u32")
}

fn f32s(v: &Value) -> Vec<f32> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|b| f32::from_bits(bits(b)))
        .collect()
}

fn int(v: &Value) -> usize {
    usize::try_from(v.as_u64().expect("int")).expect("usize")
}

fn u16s_le(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

fn i8s(bytes: &[u8]) -> Vec<i8> {
    bytes.iter().map(|b| b.cast_signed()).collect()
}

/// Tallies per-family matches so a failure names the family and kind.
fn report(family: &str, matched: usize, total: usize) {
    eprintln!("{family}: {matched}/{total} cases bit-exact");
    assert_eq!(matched, total, "{family}");
}

#[test]
fn f16_to_f32_matches_c_for_all_65536_inputs() {
    // Bit-exact, including NaN payloads and subnormals.
    let expected = &cases("f16_to_f32")[0]["result"];
    let expected = expected.as_array().expect("array");
    assert_eq!(expected.len(), 65536);
    let mut bad = HashMap::new();
    for h in 0..=u16::MAX {
        let got = f16::to_f32(h).to_bits();
        let want = bits(&expected[usize::from(h)]);
        if got != want {
            bad.insert(h, (got, want));
        }
    }
    assert!(
        bad.is_empty(),
        "{} mismatches, e.g. {:?}",
        bad.len(),
        bad.iter().next()
    );
}

#[test]
fn f16_dot_matches_c_bitwise() {
    // The scalar C accumulates left to right in f32; so does the Rust.
    let cs = cases("f16_dot");
    let mut ok = 0;
    for c in cs {
        let row = u16s_le(&hex(&c["row"]));
        let x = f32s(&c["x"]);
        assert_eq!(row.len(), int(&c["n"]));
        if f16::dot_row(&row, &x).to_bits() == bits(&c["result"]) {
            ok += 1;
        }
    }
    report("f16_dot", ok, cs.len());
}

#[test]
fn q8_0_quantize_matches_c_exactly() {
    // Quants byte for byte, scales by f32 bit pattern.
    let cs = cases("q8_0_quantize");
    let mut ok = 0;
    for c in cs {
        let x = f32s(&c["x"]);
        let act = q8_0::Activation::quantize(&x);
        let want_q = i8s(&hex(&c["xq"]));
        let want_s: Vec<u32> = c["scales"]
            .as_array()
            .expect("arr")
            .iter()
            .map(bits)
            .collect();
        let got_s: Vec<u32> = act.scales().iter().map(|s| s.to_bits()).collect();
        if act.qs() == want_q.as_slice() && got_s == want_s {
            ok += 1;
        } else {
            eprintln!("mismatch kind={} n={}", c["kind"], c["n"]);
        }
    }
    report("q8_0_quantize", ok, cs.len());
}

#[test]
fn q8_0_dot_matches_c_bitwise() {
    // Integer block dot is exact; the float accumulation is the scalar C's
    // `acc += f16(scale) * xscale[b] * (float)dot` in block order, reproduced.
    let cs = cases("q8_0_dot");
    let mut ok = 0;
    for c in cs {
        let n = int(&c["n"]);
        let row = hex(&c["row"]);
        let want = bits(&c["result"]);
        let act = q8_0::Activation::from_parts(i8s(&hex(&c["xq"])), f32s(&c["scales"]));
        let from_parts = q8_0::dot_row(&row, &act, n).to_bits();
        let end_to_end =
            q8_0::dot_row(&row, &q8_0::Activation::quantize(&f32s(&c["x"])), n).to_bits();
        if from_parts == want && end_to_end == want {
            ok += 1;
        }
    }
    report("q8_0_dot", ok, cs.len());
}
