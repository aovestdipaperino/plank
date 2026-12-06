// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Replays `fixtures/moe.json` (written by `tools/ds4-kernel-oracle moe`, the
//! real `layer_router_probs_one`, selection, `layer_routed_moe_one` and
//! `layer_ffn_one` from `refs/ds4/ds4.c`) against the Rust router, routed `MoE`
//! and FFN layer. No C is needed at test time.
//!
//! Selection is exact: which experts, in which slots. Router scores go through
//! libm (`expf`, `log1pf`), so they are compared within a few ulps; the final
//! outputs re-quantize the `SwiGLU` mid vector to `Q8_K`, where a 1-ulp libm
//! difference can flip a quant step, so they are compared relative to the
//! output magnitude. On the development host (macOS libm) every family is in
//! fact bit-exact; the tolerances only cover another libm.

use std::sync::OnceLock;

use ds4_engine::dense::Dense;
use ds4_engine::ffn::{self, FfnLayer};
use ds4_engine::moe::{self, Experts, MoeShape};
use ds4_engine::router::{self, Routing};
use serde_json::Value;

fn fixtures() -> &'static Value {
    static F: OnceLock<Value> = OnceLock::new();
    F.get_or_init(|| {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/moe.json");
        serde_json::from_str(&std::fs::read_to_string(path).expect("moe.json")).expect("json")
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

/// A float array stored as little-endian hex (`p_f32hex`).
fn f32_hex(v: &Value) -> Vec<f32> {
    hex(v)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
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

fn i32s_le(bytes: &[u8]) -> Vec<i32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect()
}

fn ids(v: &Value) -> Vec<usize> {
    v.as_array().expect("array").iter().map(int).collect()
}

/// Ulp distance between two finite floats of the same sign.
fn ulps(a: f32, b: f32) -> u32 {
    if a.to_bits() == b.to_bits() {
        return 0;
    }
    if a.is_sign_negative() != b.is_sign_negative() {
        return u32::MAX;
    }
    a.to_bits().abs_diff(b.to_bits())
}

fn close(got: &[f32], want: &[f32], max_ulps: u32) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(&g, &w)| ulps(g, w) <= max_ulps)
}

fn within(got: &[f32], want: &[f32], rel: f32) -> bool {
    let scale = want.iter().fold(1.0e-30f32, |m, v| m.max(v.abs()));
    got.len() == want.len()
        && got
            .iter()
            .zip(want)
            .all(|(g, w)| (g - w).abs() <= rel * scale)
}

fn report(family: &str, matched: usize, total: usize) {
    eprintln!("{family}: {matched}/{total} cases match");
    assert_eq!(matched, total, "{family}");
}

fn dense_from<'a>(type_id: usize, f32w: &'a [f32], f16w: &'a [u16]) -> Dense<'a> {
    if type_id == 1 {
        Dense::F16(f16w)
    } else {
        Dense::F32(f32w)
    }
}

#[test]
fn router_probs_match_c() {
    let cs = cases("router_probs");
    let mut ok = 0;
    for c in cs {
        let want = f32_hex(&c["probs"]);
        let got = if int(&c["mode"]) == 0 {
            router::probs_from_logits(&f32_hex(&c["logits"]))
        } else {
            let w = hex(&c["w"]);
            let ty = int(&c["type"]);
            let w32: Vec<f32> = if ty == 0 {
                w.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect()
            } else {
                Vec::new()
            };
            let w16 = if ty == 1 { u16s_le(&w) } else { Vec::new() };
            router::router_probs(
                &f32_hex(&c["x"]),
                dense_from(ty, &w32, &w16),
                int(&c["n_expert"]),
            )
        };
        if close(&got, &want, 4) {
            ok += 1;
        } else {
            let worst = got.iter().zip(&want).map(|(&g, &w)| ulps(g, w)).max();
            eprintln!("router_probs mode {} worst ulps {worst:?}", int(&c["mode"]));
        }
    }
    report("router_probs", ok, cs.len());
}

#[test]
fn selection_matches_c() {
    let cs = cases("router_select");
    let mut ok = 0;
    for c in cs {
        let probs = f32_hex(&c["probs"]);
        let scale = f32_hex(&c["scale"])[0];
        let n_used = int(&c["n_used"]);
        let got = if int(&c["mode"]) == 0 {
            let bias = c.get("bias").map(f32_hex);
            router::topk_select(&probs, bias.as_deref(), n_used, scale)
        } else {
            let table = i32s_le(&hex(&c["table"]));
            let experts = router::hash_selected(&table, n_used, int(&c["token"])).expect("row");
            let weights = router::hash_weights(&probs, &experts, scale).expect("range");
            router::Selection { experts, weights }
        };
        let same_weights = got
            .weights
            .iter()
            .zip(f32_hex(&c["weights"]))
            .all(|(g, w)| g.to_bits() == w.to_bits());
        if got.experts == ids(&c["sel"]) && same_weights {
            ok += 1;
        }
    }
    report("router_select", ok, cs.len());
}

/// The fixture stores only the selected experts; rebuild zero-filled stacked
/// tensors with them at their ids.
struct Stacked {
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
}

fn stack(c: &Value) -> Stacked {
    let (n_embd, ff, n_expert) = (int(&c["n_embd"]), int(&c["ff"]), int(&c["n_expert"]));
    let gate_eb = ff * (n_embd / 256) * 66;
    let down_eb = n_embd * (ff / 256) * 84;
    let sel = ids(&c["sel"]);
    let place = |key: &str, eb: usize| {
        let blob = hex(&c[key]);
        let mut full = vec![0u8; n_expert * eb];
        for (slot, &e) in sel.iter().enumerate() {
            full[e * eb..(e + 1) * eb].copy_from_slice(&blob[slot * eb..(slot + 1) * eb]);
        }
        full
    };
    Stacked {
        gate: place("gate_sel", gate_eb),
        up: place("up_sel", gate_eb),
        down: place("down_sel", down_eb),
    }
}

/// The gate matrix of a case as owned data plus the optional bias and table.
struct Gate {
    f32w: Vec<f32>,
    f16w: Vec<u16>,
    ty: usize,
    bias: Option<Vec<f32>>,
    table: Vec<i32>,
}

fn gate_of(c: &Value) -> Gate {
    let w = hex(&c["gate_inp"]);
    let ty = int(&c["gate_type"]);
    Gate {
        f32w: if ty == 0 {
            w.as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        } else {
            Vec::new()
        },
        f16w: if ty == 1 { u16s_le(&w) } else { Vec::new() },
        ty,
        bias: c.get("bias").map(|b| {
            hex(b)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|x| f32::from_le_bytes(*x))
                .collect()
        }),
        table: c
            .get("tid2eid")
            .map(|t| i32s_le(&hex(t)))
            .unwrap_or_default(),
    }
}

impl Gate {
    fn dense(&self) -> Dense<'_> {
        dense_from(self.ty, &self.f32w, &self.f16w)
    }

    fn routing(&self, c: &Value) -> Routing<'_> {
        if int(&c["hash"]) == 1 {
            Routing::Hash {
                table: &self.table,
                token: int(&c["token"]),
            }
        } else {
            Routing::TopK {
                bias: self.bias.as_deref(),
            }
        }
    }
}

fn shape_of(c: &Value) -> MoeShape {
    MoeShape {
        n_embd: int(&c["n_embd"]),
        ff: int(&c["ff"]),
        clamp: f32_hex(&c["clamp"])[0],
    }
}

#[test]
fn routed_moe_matches_c() {
    let cs = cases("routed_moe");
    let mut ok = 0;
    for c in cs {
        let gate = gate_of(c);
        let st = stack(c);
        let x = f32_hex(&c["x"]);
        let (n_expert, n_used) = (int(&c["n_expert"]), int(&c["n_used"]));
        let scale = f32_hex(&c["ewscale"])[0];
        let sel = router::route(&x, gate.dense(), n_expert, n_used, gate.routing(c), scale)
            .expect("route");
        let selection_ok =
            sel.experts == ids(&c["sel"]) && close(&sel.weights, &f32_hex(&c["weights"]), 4);
        let got = moe::routed_moe_one(
            &x,
            gate.dense(),
            n_expert,
            n_used,
            gate.routing(c),
            scale,
            Experts {
                gate: &st.gate,
                up: &st.up,
                down: &st.down,
            },
            shape_of(c),
        )
        .expect("moe");
        let want = f32_hex(&c["result"]);
        let good = within(&got, &want, 1.0e-5);
        eprintln!(
            "routed_moe {}: selection {selection_ok}, output within 1e-5: {good}",
            c["kind"]
        );
        if selection_ok && good {
            ok += 1;
        }
    }
    report("routed_moe", ok, cs.len());
}

#[test]
fn ffn_layer_matches_c() {
    let cs = cases("ffn_layer");
    let mut ok = 0;
    for c in cs {
        let gate = gate_of(c);
        let st = stack(c);
        let hc_fn = u16s_le(&hex(&c["hc_fn"]));
        let (hc_scale, hc_base, ffn_norm) = (
            f32_hex(&c["hc_scale"]),
            f32_hex(&c["hc_base"]),
            f32_hex(&c["ffn_norm"]),
        );
        let (wg, wu, wd) = (hex(&c["wg"]), hex(&c["wu"]), hex(&c["wd"]));
        let shape = shape_of(c);
        let layer = FfnLayer {
            n_embd: shape.n_embd,
            n_hc: 4,
            sinkhorn_iters: 20,
            hc_eps: 1.0e-6,
            rms_eps: 1.0e-20,
            hc_fn: &hc_fn,
            hc_scale: &hc_scale,
            hc_base: &hc_base,
            ffn_norm: &ffn_norm,
            gate_inp: gate.dense(),
            n_expert: int(&c["n_expert"]),
            n_used: int(&c["n_used"]),
            expert_weight_scale: f32_hex(&c["ewscale"])[0],
            experts: Experts {
                gate: &st.gate,
                up: &st.up,
                down: &st.down,
            },
            moe: shape,
            shared_gate: &wg,
            shared_up: &wu,
            shared_down: &wd,
        };
        let got = ffn::ffn_layer_one(&layer, &f32_hex(&c["inp_hc"]), gate.routing(c)).expect("ffn");
        let want = f32_hex(&c["result"]);
        let good = within(&got, &want, 1.0e-5);
        eprintln!("ffn_layer {}: within 1e-5: {good}", c["kind"]);
        if good {
            ok += 1;
        }
    }
    report("ffn_layer", ok, cs.len());
}
