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

use ds4_engine::dense::Dense;
use ds4_engine::quant::{f16, iq2_xxs, q2_k, q8_0, q8_k};
use ds4_engine::{attn, compressor, ffn, indexer, kvquant, ops, swa};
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

/// A float array stored as little-endian hex (`p_f32hex`).
fn f32_hex(v: &Value) -> Vec<f32> {
    hex(v)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Every element within `rel` of the largest magnitude in `want`.
fn within(got: &[f32], want: &[f32], rel: f32) -> bool {
    let scale = want.iter().fold(1.0e-30f32, |m, v| m.max(v.abs()));
    got.len() == want.len()
        && got
            .iter()
            .zip(want)
            .all(|(g, w)| (g - w).abs() <= rel * scale)
}

/// [`within`], except up to `max_outliers` elements may differ by `outlier_rel`.
fn within_outliers(
    got: &[f32],
    want: &[f32],
    rel: f32,
    max_outliers: usize,
    outlier_rel: f32,
) -> bool {
    let scale = want.iter().fold(1.0e-30f32, |m, v| m.max(v.abs()));
    got.len() == want.len()
        && got
            .iter()
            .zip(want)
            .filter(|(g, w)| (*g - *w).abs() > rel * scale)
            .count()
            <= max_outliers
        && got
            .iter()
            .zip(want)
            .all(|(g, w)| (g - w).abs() <= outlier_rel * scale)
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

#[test]
fn q8_k_quantize_matches_c_exactly() {
    // The whole 292-byte block (f32 scale bits, quants, bsums) byte for byte.
    let cs = cases("q8_k_quantize");
    let mut ok = 0;
    for c in cs {
        let got = q8_k::quantize_row(&f32s(&c["x"]));
        if got == hex(&c["blocks"]) {
            ok += 1;
        } else {
            eprintln!("mismatch kind={} n={}", c["kind"], c["n"]);
        }
    }
    report("q8_k_quantize", ok, cs.len());
}

#[test]
fn q8_k_end_to_end_blocks_replay_through_accessors() {
    let c = &cases("q8_k_quantize")[0];
    let blocks = hex(&c["blocks"]);
    let b = q8_k::quantize_row(&f32s(&c["x"]));
    assert_eq!(
        q8_k::scale(&b, 0).to_bits(),
        q8_k::scale(&blocks, 0).to_bits()
    );
    assert_eq!(q8_k::qs(&b, 0), q8_k::qs(&blocks, 0));
    assert_eq!(q8_k::bsums(&b, 0), q8_k::bsums(&blocks, 0));
}

#[test]
fn q2_k_dot_matches_c_bitwise() {
    // Integer partials are exact; the float tail `dall * isum - dmin * summs`
    // summed per block is the scalar C's order, reproduced. Checked both from
    // the fixture's `xq` and end to end from `x`.
    let cs = cases("q2_k_dot_q8_k");
    let mut ok = 0;
    for c in cs {
        let n = int(&c["n"]);
        let row = hex(&c["row"]);
        let want = bits(&c["result"]);
        let a = q2_k::dot_q8_k(&row, &hex(&c["xq"]), n).to_bits();
        let b = q2_k::dot_q8_k(&row, &q8_k::quantize_row(&f32s(&c["x"])), n).to_bits();
        if a == want && b == want {
            ok += 1;
        }
    }
    report("q2_k_dot_q8_k", ok, cs.len());
}

#[test]
fn q2_k_value_matches_c_bitwise() {
    let cs = cases("q2_k_value");
    let mut ok = 0;
    for c in cs {
        let row = hex(&c["row"]);
        let want = f32s(&c["values"]);
        if (0..want.len()).all(|k| q2_k::value(&row, k).to_bits() == want[k].to_bits()) {
            ok += 1;
        }
    }
    report("q2_k_value", ok, cs.len());
}

// The recorded `iq2_xxs_dot_q8_k` results are all 0: `ds4_vec_dot_iq2_xxs_q8_K`
// reads `iq2xxs_signed_grid` without calling its `pthread_once` initialiser
// (the engine does that at open, ds4.c:2190; the f32 variant does it itself),
// and the harness never did before this family. The fixture is therefore
// invalid until `harness.c` initialises the table and `gen.sh` is rerun. The
// Rust kernel was checked 71/71 bit-exact against the C with the table
// initialised, in a throwaway oracle outside the repo.
#[test]
fn iq2_xxs_dot_q8_k_matches_c_bitwise() {
    // Integer dot per block exact; `d * (float)bsum` summed in block order and
    // scaled by 0.125 as in the scalar C, reproduced.
    let cs = cases("iq2_xxs_dot_q8_k");
    let mut ok = 0;
    for c in cs {
        let n = int(&c["n"]);
        let row = hex(&c["row"]);
        let want = bits(&c["result"]);
        let a = iq2_xxs::dot_q8_k(&row, &hex(&c["xq"]), n).to_bits();
        let b = iq2_xxs::dot_q8_k(&row, &q8_k::quantize_row(&f32s(&c["x"])), n).to_bits();
        if a == want && b == want {
            ok += 1;
        }
    }
    report("iq2_xxs_dot_q8_k", ok, cs.len());
}

#[test]
fn iq2_xxs_dot_f32_matches_c_bitwise() {
    // Per element `sumf += scale * (float)grid * y`, left to right as the C.
    let cs = cases("iq2_xxs_dot_f32");
    let mut ok = 0;
    for c in cs {
        let n = int(&c["n"]);
        if iq2_xxs::dot_f32(&hex(&c["row"]), &f32s(&c["x"]), n).to_bits() == bits(&c["result"]) {
            ok += 1;
        }
    }
    report("iq2_xxs_dot_f32", ok, cs.len());
}

/// Largest distance in units in the last place between two finite f32s.
fn ulps(a: f32, b: f32) -> u64 {
    if a.to_bits() == b.to_bits() {
        return 0;
    }
    if a.is_nan() || b.is_nan() || a.is_infinite() != b.is_infinite() {
        return u64::MAX;
    }
    // Map the sign-magnitude bit pattern onto a monotonic integer line.
    let key = |f: f32| {
        let i = i64::from(f.to_bits().cast_signed());
        if i < 0 { i64::from(i32::MIN) - i } else { i }
    };
    key(a).abs_diff(key(b))
}

/// Every element of `got` within `tol` ulps of `want`, or both tiny (below
/// `1e-30`, where an ulp is meaningless against libm differences).
fn close(got: &[f32], want: &[f32], tol: u64) -> bool {
    got.len() == want.len()
        && got
            .iter()
            .zip(want)
            .all(|(&g, &w)| ulps(g, w) <= tol || (g.abs() < 1.0e-30 && w.abs() < 1.0e-30))
}

#[test]
fn rms_norms_match_c_bitwise() {
    let cs = cases("rms_norm");
    let mut ok = 0;
    for c in cs {
        let x = f32s(&c["x"]);
        let eps = f32::from_bits(bits(&c["eps"]));
        let mut out = vec![0.0f32; x.len()];
        match int(&c["mode"]) {
            0 => ops::rms_norm_no_weight(&mut out, &x, eps),
            1 => ops::rms_norm_weight(&mut out, &x, &f32s(&c["weight"]), eps),
            _ => {
                out.copy_from_slice(&x);
                ops::head_rms_norm(&mut out, int(&c["head_dim"]), eps);
            }
        }
        let want = f32s(&c["result"]);
        if out
            .iter()
            .map(|v| v.to_bits())
            .eq(want.iter().map(|v| v.to_bits()))
        {
            ok += 1;
        }
    }
    report("rms_norm", ok, cs.len());
}

#[test]
fn sigmoid_matches_c_within_2_ulps() {
    let c = &cases("sigmoid_stable")[0];
    let x = f32s(&c["x"]);
    let want = f32s(&c["result"]);
    let got: Vec<f32> = x.iter().map(|&v| ops::sigmoid_stable(v)).collect();
    assert!(close(&got, &want, 2), "sigmoid_stable diverges from the C");
}

#[test]
fn hc_sinkhorn_matches_c_within_4_ulps() {
    let cs = cases("hc_split_sinkhorn");
    let mut ok = 0;
    for c in cs {
        let got = ops::hc_split_sinkhorn(
            &f32s(&c["mix"]),
            &f32s(&c["scale"]),
            &f32s(&c["base"]),
            4,
            20,
            1.0e-6,
        );
        if close(&got, &f32s(&c["result"]), 4) {
            ok += 1;
        }
    }
    report("hc_split_sinkhorn", ok, cs.len());
}

#[test]
fn hc_sum_post_and_head_weights_match_c() {
    let cs = cases("hc_sum_post");
    let mut ok = 0;
    for c in cs {
        let want = f32s(&c["result"]);
        let good = match int(&c["mode"]) {
            0 => {
                let ne = int(&c["n_embd"]);
                let mut out = vec![0.0f32; ne];
                ops::hc_weighted_sum(&mut out, &f32s(&c["x"]), &f32s(&c["weights"]), ne);
                out.iter()
                    .map(|v| v.to_bits())
                    .eq(want.iter().map(|v| v.to_bits()))
            }
            1 => {
                let ne = int(&c["n_embd"]);
                let mut out = vec![0.0f32; 4 * ne];
                ops::hc_post(
                    &mut out,
                    &f32s(&c["block"]),
                    &f32s(&c["residual"]),
                    &f32s(&c["post"]),
                    &f32s(&c["comb"]),
                    ne,
                );
                out.iter()
                    .map(|v| v.to_bits())
                    .eq(want.iter().map(|v| v.to_bits()))
            }
            _ => {
                let got = ops::output_hc_weights(
                    &f32s(&c["pre"]),
                    f32s(&c["scale0"])[0],
                    &f32s(&c["base"]),
                    f32s(&c["eps"])[0],
                );
                close(&got, &want, 2)
            }
        };
        if good {
            ok += 1;
        }
    }
    report("hc_sum_post", ok, cs.len());
}

#[test]
fn rope_tail_matches_c_within_absolute_tolerance() {
    // The rotation subtracts operands of magnitude ~|x|, so a 1-ulp libm
    // difference in cosf/sinf (the C fuses them into one sincos call, Rust
    // calls each) shows as several ulps of a cancelled result. Compare
    // against an absolute 5e-7 instead: real bugs are orders larger.
    let cs = cases("rope_tail");
    let mut ok = 0;
    for c in cs {
        let params =
            ops::RopeParams::for_layer(&ops::RopeShape::FLASH41, int(&c["compress_ratio"]) != 0);
        let mut x = f32s(&c["x"]);
        let pos = u32::try_from(int(&c["pos"])).expect("pos");
        ops::rope_tail(&mut x, 512, 64, pos, &params, int(&c["inverse"]) != 0);
        let want = f32s(&c["result"]);
        if x.iter().zip(&want).all(|(g, w)| (g - w).abs() <= 5.0e-7) {
            ok += 1;
        }
    }
    report("rope_tail", ok, cs.len());
}

#[test]
fn attention_rows_match_c() {
    // Same scalar loop order as the C; only expf is libm, which can differ by
    // an ulp per weight. Outputs are weighted sums of N(0,1)-ish rows and can
    // cancel, so compare against the row magnitude: 1e-5 of the largest |want|
    // per case (a real bug, e.g. a missing scale, is orders larger).
    let cs = cases("attention_rows");
    let mut ok = 0;
    let mut exact = 0;
    for c in cs {
        let got = attn::attention_rows(
            &f32s(&c["q"]),
            &f32s(&c["kv"]),
            &f32s(&c["sinks"]),
            int(&c["head_dim"]),
        );
        let want = f32s(&c["result"]);
        let scale = want.iter().fold(1.0e-30f32, |m, v| m.max(v.abs()));
        if got.len() == want.len()
            && got
                .iter()
                .zip(&want)
                .all(|(g, w)| (g - w).abs() <= 1.0e-5 * scale)
        {
            ok += 1;
        }
        if got
            .iter()
            .map(|v| v.to_bits())
            .eq(want.iter().map(|v| v.to_bits()))
        {
            exact += 1;
        }
    }
    eprintln!(
        "attention_rows: {exact}/{} bit-exact on this libm",
        cs.len()
    );
    report("attention_rows", ok, cs.len());
}

#[test]
fn grouped_out_matches_c_bitwise() {
    let cs = cases("grouped_out");
    let mut ok = 0;
    for c in cs {
        let shape = attn::GroupedOut {
            n_groups: int(&c["n_groups"]),
            group_dim: int(&c["group_dim"]),
            rank: int(&c["rank"]),
            out_dim: int(&c["out_dim"]),
        };
        let got = attn::grouped_out(&f32s(&c["heads"]), &hex(&c["wa"]), &hex(&c["wb"]), shape);
        let want = f32s(&c["result"]);
        if got
            .iter()
            .map(|v| v.to_bits())
            .eq(want.iter().map(|v| v.to_bits()))
        {
            ok += 1;
        }
    }
    report("grouped_out", ok, cs.len());
}

#[test]
fn swiglu_and_shared_ffn_match_c() {
    // The Q8_0 dots are exact; silu goes through expf, so the f32 results are
    // compared within 4 ulps (swiglu) and 1e-5 of the output magnitude (the
    // FFN, whose down projection re-quantizes the swiglu output: a 1-ulp
    // libm difference can flip a quant step, hence the looser bound).
    let cs = cases("shared_ffn");
    let mut ok = 0;
    for c in cs {
        let want = f32s(&c["result"]);
        let good = if int(&c["mode"]) == 0 {
            let gate = f32s(&c["gate"]);
            let mut got = vec![0.0f32; gate.len()];
            ffn::swiglu(&mut got, &gate, &f32s(&c["up"]), f32s(&c["clamp"])[0]);
            close(&got, &want, 4)
        } else {
            let shape = ffn::SharedFfn {
                in_dim: int(&c["in_dim"]),
                hidden: int(&c["hidden"]),
                clamp: f32s(&c["clamp"])[0],
            };
            let got = ffn::shared_ffn(
                &f32s(&c["x"]),
                &hex(&c["wg"]),
                &hex(&c["wu"]),
                &hex(&c["wd"]),
                shape,
            );
            let scale = want.iter().fold(1.0e-30f32, |m, v| m.max(v.abs()));
            got.len() == want.len()
                && got
                    .iter()
                    .zip(&want)
                    .all(|(g, w)| (g - w).abs() <= 1.0e-5 * scale)
        };
        if good {
            ok += 1;
        }
    }
    report("shared_ffn", ok, cs.len());
}

#[test]
fn f32_to_f16_matches_c_bitwise() {
    let c = &cases("f32_to_f16")[0];
    let x = f32s(&c["x"]);
    let want = u16s_le(&hex(&c["result"]));
    let got: Vec<u16> = x.iter().map(|&v| f16::from_f32(v)).collect();
    assert_eq!(got, want);
    eprintln!("f32_to_f16: {} values bit-exact", x.len());
}

#[test]
fn kv_quantizers_match_c_bitwise() {
    let cs = cases("kv_quant");
    let mut ok = 0;
    for c in cs {
        let mut x = f32s(&c["x"]);
        if int(&c["mode"]) == 0 {
            kvquant::fp8_kv_quantize_row(&mut x, int(&c["n_rot"]));
        } else {
            kvquant::indexer_qat_row(&mut x);
        }
        if same_bits(&x, &f32s(&c["result"])) {
            ok += 1;
        }
    }
    report("kv_quant", ok, cs.len());
}

fn rope_for(layer: usize) -> ops::RopeParams {
    // The harness marks layers below 2 uncompressed and the rest compressed.
    ops::RopeParams::for_layer(&ops::RopeShape::FLASH41, layer >= 2)
}

#[test]
fn raw_swa_decode_matches_c() {
    // Row preparation (rope, fp8, f16 push) is compared bitwise where the Rust
    // libm agrees with the C's fused sincos, and the per-token attention with
    // 1e-5 of the output magnitude (expf).
    let cs = cases("swa_decode");
    let mut ok = 0;
    let mut rows_exact = 0;
    for c in cs {
        let (nh, hd, cap) = (int(&c["n_head"]), int(&c["head_dim"]), int(&c["cap"]));
        let (nt, pos0) = (int(&c["n_tokens"]), int(&c["pos0"]));
        let rope = rope_for(int(&c["layer"]));
        let (q, kv, sinks) = (f32_hex(&c["q"]), f32_hex(&c["kv"]), f32_hex(&c["sinks"]));
        let mut cache = swa::RawCache::new(hd, cap);
        let mut heads = Vec::new();
        for t in 0..nt {
            let pos = u32::try_from(pos0 + t).expect("pos");
            let mut row = kv[t * hd..(t + 1) * hd].to_vec();
            swa::encode_kv_row(&mut row, 64, pos, &rope);
            cache.push(&row);
            let mut qt = q[t * nh * hd..(t + 1) * nh * hd].to_vec();
            ops::rope_tail(&mut qt, hd, 64, pos, &rope, false);
            heads.extend(attn::attention_rows(&qt, cache.rows(), &sinks, hd));
        }
        if same_bits(cache.rows(), &f32_hex(&c["rows"])) {
            rows_exact += 1;
        }
        if within(&heads, &f32_hex(&c["heads"]), 1.0e-5) {
            ok += 1;
        }
    }
    eprintln!(
        "swa_decode: {rows_exact}/{} final caches bit-exact",
        cs.len()
    );
    report("swa_decode", ok, cs.len());
}

#[test]
fn compressor_pool_and_finish_prefill_match_c() {
    let cs = cases("compressor_state");
    let mut ok = 0;
    for c in cs {
        let (ratio, hd) = (int(&c["ratio"]), int(&c["head_dim"]));
        let mut comp = compressor::Compressor::new(hd, ratio);
        comp.set_state(&f32_hex(&c["state_kv"]), &f32_hex(&c["state_score"]));
        let good = if int(&c["mode"]) == 0 {
            within(&comp.pool(), &f32s(&c["result"]), 1.0e-5)
        } else {
            comp.finish_prefill(int(&c["n_tokens"]));
            same_bits(comp.state_kv(), &f32_hex(&c["result_kv"]))
                && same_bits(comp.state_score(), &f32_hex(&c["result_score"]))
        };
        if good {
            ok += 1;
        }
    }
    report("compressor_state", ok, cs.len());
}

/// Weight bytes of the harness's `type` code (0 f32, 1 f16, 8 `Q8_0`) as a
/// borrowed view over decoded buffers.
enum Owned {
    F32(Vec<f32>),
    F16(Vec<u16>),
    Q8(Vec<u8>),
}

impl Owned {
    fn decode(ty: usize, bytes: &[u8]) -> Self {
        match ty {
            0 => Owned::F32(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
            ),
            1 => Owned::F16(u16s_le(bytes)),
            8 => Owned::Q8(bytes.to_vec()),
            _ => panic!("weight type {ty}"),
        }
    }

    fn view(&self) -> Dense<'_> {
        match self {
            Owned::F32(w) => Dense::F32(w),
            Owned::F16(w) => Dense::F16(w),
            Owned::Q8(w) => Dense::Q8_0(w),
        }
    }
}

#[test]
fn compressor_decode_matches_c() {
    // pool uses expf and the emitted row goes through sincos, log2f and a
    // quantizer that snaps to a coarse grid, so a 1-ulp libm difference can
    // (rarely) move one value across a rounding boundary by a whole grid step
    // (at most 12.5% of the value). Rows must match within 1e-5 of the row
    // magnitude except for up to two such values (within 15%); the rolling
    // state, which has no quantizer, within 1e-5. Counts are exact. On this
    // host the rows differ only by a few 1-ulp values, no grid flips.
    let cs = cases("compressor_decode");
    let mut ok = 0;
    let mut exact = 0;
    for c in cs {
        let (ratio, hd, in_dim) = (int(&c["ratio"]), int(&c["head_dim"]), int(&c["in_dim"]));
        let (nt, pos0) = (int(&c["n_tokens"]), int(&c["pos0"]));
        let wkv = Owned::decode(int(&c["wkv_type"]), &hex(&c["wkv"]));
        let wgate = Owned::decode(int(&c["wgate_type"]), &hex(&c["wgate"]));
        let (ape, norm) = (f32_hex(&c["ape"]), f32_hex(&c["norm"]));
        let w = compressor::CompressorWeights {
            wkv: wkv.view(),
            wgate: wgate.view(),
            ape: &ape,
            norm: &norm,
        };
        let emit = compressor::Emit {
            rope: rope_for(2),
            n_rot: 64,
            lane: if int(&c["lane"]) == 0 {
                compressor::Lane::Attention
            } else {
                compressor::Lane::Indexer
            },
            eps: 1.0e-20,
        };
        let x = f32_hex(&c["x"]);
        let mut comp = compressor::Compressor::new(hd, ratio);
        let mut cache = compressor::CompCache::new(hd, nt);
        let mut emitted = Vec::new();
        for t in 0..nt {
            if let Some(row) =
                comp.decode_one(&w, &x[t * in_dim..(t + 1) * in_dim], pos0 + t, &emit)
            {
                cache.push(&row);
                emitted.extend(row);
            }
        }
        let want = f32_hex(&c["emitted"]);
        let counts = emitted.len() == want.len() && cache.len() == int(&c["n_emit"]);
        let good = counts
            && within_outliers(&emitted, &want, 1.0e-5, 2, 0.15)
            && within(comp.state_kv(), &f32_hex(&c["state_kv"]), 1.0e-5)
            && within(comp.state_score(), &f32_hex(&c["state_score"]), 1.0e-5);
        if good {
            ok += 1;
        }
        if same_bits(&emitted, &want) && same_bits(cache.rows(), &f32_hex(&c["cached"])) {
            exact += 1;
        }
    }
    eprintln!(
        "compressor_decode: {exact}/{} bit-exact on this libm",
        cs.len()
    );
    report("compressor_decode", ok, cs.len());
}

#[test]
fn indexer_allowed_matches_c_exactly() {
    let cs = cases("indexer_allowed");
    let mut ok = 0;
    for c in cs {
        let (nh, nc) = (int(&c["n_head"]), int(&c["n_comp"]));
        let (qd, cd) = (int(&c["qr_dim"]), int(&c["cur_dim"]));
        let q_b = Owned::decode(int(&c["q_type"]), &hex(&c["q_b"]));
        let proj = Owned::decode(int(&c["proj_type"]), &hex(&c["proj"]));
        let weights = indexer::IndexerWeights {
            q_b: q_b.view(),
            proj: proj.view(),
        };
        let shape = indexer::IndexerShape {
            n_head: nh,
            head_dim: 128,
            top_k: int(&c["top_k"]),
            n_rot: 64,
        };
        let (cur, qr, comp) = (
            f32_hex(&c["cur"]),
            f32_hex(&c["qr_norm"]),
            f32_hex(&c["index_comp"]),
        );
        assert_eq!(cur.len(), cd);
        assert_eq!(qr.len(), qd);
        let input = indexer::IndexerInput {
            cur: &cur,
            qr_norm: &qr,
            index_comp: &comp,
            n_comp: nc,
            pos: u32::try_from(int(&c["pos"])).expect("pos"),
        };
        let got = indexer::allowed_decode_one(&weights, &shape, &rope_for(2), &input);
        let want: Vec<bool> = hex(&c["result"]).iter().map(|&b| b != 0).collect();
        let good = match got {
            None => int(&c["null"]) == 1 && nc == 0,
            Some(mask) => int(&c["null"]) == 0 && mask == want,
        };
        if good {
            ok += 1;
        }
    }
    report("indexer_allowed", ok, cs.len());
}

#[test]
fn mixed_attention_matches_c() {
    let cs = cases("mixed_attention");
    let mut ok = 0;
    for c in cs {
        let hd = int(&c["head_dim"]);
        let allowed: Vec<bool> = hex(&c["allowed"]).iter().map(|&b| b != 0).collect();
        let mask = if int(&c["mask"]) == 0 {
            None
        } else {
            Some(allowed.as_slice())
        };
        let got = indexer::mixed_attention(
            &f32_hex(&c["q"]),
            &f32_hex(&c["raw"]),
            &f32_hex(&c["comp"]),
            mask,
            &f32_hex(&c["sinks"]),
            hd,
        );
        if within(&got, &f32s(&c["result"]), 1.0e-5) {
            ok += 1;
        }
    }
    report("mixed_attention", ok, cs.len());
}
