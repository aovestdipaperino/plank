// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Metal MTP draft path kernel unit tests and end-to-end parity against the
//! strict-FP CPU and recorded Metal references (`mtp_c.json`), plus `T=2` batch check
//! and 65,536-row pruned draft head verification.
//!
//! Run with `--test-threads=1`: holds resident Metal weights on the GPU.

#![cfg(all(feature = "metal", target_os = "macos"))]

mod qwen4_common;

use std::sync::{Arc, OnceLock};

use qwen4_common::{Rng, fixture, q4k_path};
use qwen4_engine::metal::qwen4::dense;
use qwen4_engine::metal::qwen4::graph::{Graph, Out};
use qwen4_engine::metal::qwen4::mtp::{self, MtpOut};
use qwen4_engine::metal::qwen4::weights::Weights;
use qwen4_engine::metal::{Context, ContextOptions, TensorApi};
use qwen4_engine::qwen4::model::Model;
use qwen4_engine::qwen4::mtp::{DEFAULT_MTP_DRAFT_ROWS, argmax_f32};
use qwen4_engine::qwen4::ops::rms;
use serde_json::Value;

const N_EMBD: usize = 2048;
const N_HC: usize = 4;
const N_VOCAB: usize = 248_320;
const RMS_EPS: f32 = 1.0e-6;

fn ctx() -> Option<Arc<Context>> {
    static CTX: OnceLock<Option<Arc<Context>>> = OnceLock::new();
    CTX.get_or_init(|| {
        match Context::with_options(ContextOptions {
            tensor_api: TensorApi::Auto,
        }) {
            Ok(c) => Some(c),
            Err(e) => {
                eprintln!("skipping Metal MTP tests: {e}");
                None
            }
        }
    })
    .clone()
}

type LoadedQ4k = (Arc<Context>, Arc<Model>, Arc<Weights>);

fn q4k_loaded() -> Option<LoadedQ4k> {
    static LOADED: OnceLock<Option<LoadedQ4k>> = OnceLock::new();
    LOADED
        .get_or_init(|| {
            let c = ctx()?;
            let p = q4k_path()?;
            let m = Arc::new(Model::open(&p).expect("open Q4K model"));
            let w = Arc::new(Weights::load(&c, &m, 0).expect("load Q4K Metal weights"));
            Some((c, m, w))
        })
        .clone()
}

fn f32_from_bits(v: &Value) -> f32 {
    f32::from_bits(u32::try_from(v.as_u64().expect("u32 bits")).expect("u32"))
}

fn parse_top64(v: &Value) -> Vec<(usize, f32)> {
    v.as_array()
        .expect("top array")
        .iter()
        .map(|pair| {
            let id = usize::try_from(pair[0].as_u64().expect("id")).expect("usize");
            let val = f32_from_bits(&pair[1]);
            (id, val)
        })
        .collect()
}

/// `kernel_qwen4_mtp_stage` and `kernel_qwen4_mtp_combine` match CPU f32 math
/// within `1e-5` on synthetic inputs.
#[test]
fn mtp_stage_and_combine_kernels_match_cpu() {
    let Some(c) = ctx() else { return };
    let mut rng = Rng::new(77);
    let hc_dim = N_HC * N_EMBD;
    let e_host = rng.fill(N_EMBD, 1.5);
    let mut r_host = rng.fill(hc_dim, 1.0);
    // Skew stream magnitudes so single-RMS-over-hc_dim is exercised.
    for v in &mut r_host[3 * N_EMBD..] {
        *v *= 5.0;
    }
    let enorm_host = rng.fill(N_EMBD, 1.0);
    let hnorm_host = rng.fill(hc_dim, 1.0);

    // CPU reference for stage.
    let mut en_cpu = vec![0.0f32; N_EMBD];
    let mut hn_cpu = vec![0.0f32; hc_dim];
    rms(&mut en_cpu, &e_host, Some(&enorm_host), RMS_EPS);
    rms(&mut hn_cpu, &r_host, Some(&hnorm_host), RMS_EPS);
    let mut cat_cpu = vec![0.0f32; (N_HC + 1) * 2 * N_EMBD];
    cat_cpu[..N_EMBD].copy_from_slice(&en_cpu);
    for s in 0..N_HC {
        let base = (s + 1) * 2 * N_EMBD + N_EMBD;
        cat_cpu[base..base + N_EMBD].copy_from_slice(&hn_cpu[s * N_EMBD..(s + 1) * N_EMBD]);
    }

    let e_buf = c.buffer_f32(&e_host).expect("e");
    let r_buf = c.buffer_f32(&r_host).expect("r");
    let enorm_buf = c.buffer_f32(&enorm_host).expect("enorm");
    let hnorm_buf = c.buffer_f32(&hnorm_host).expect("hnorm");
    let cat_buf = c.buffer((N_HC + 1) * 2 * N_EMBD * 4).expect("cat");

    let mut batch = c.batch().expect("batch");
    mtp::stage(
        &mut batch,
        cat_buf.all(),
        e_buf.all(),
        r_buf.all(),
        enorm_buf.all(),
        hnorm_buf.all(),
        N_EMBD,
        N_HC,
        RMS_EPS,
    )
    .expect("mtp::stage");
    batch.finish().expect("finish stage");

    let cat_got = cat_buf.read_f32(0, cat_cpu.len());
    let max_stage_diff = cat_got
        .iter()
        .zip(&cat_cpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_stage_diff < 1e-5,
        "mtp::stage max diff {max_stage_diff} >= 1e-5"
    );

    // CPU reference and GPU check for combine.
    let proj_host = rng.fill((N_HC + 1) * N_EMBD, 2.0);
    let mut r_out_ref = vec![0.0f32; hc_dim];
    for s in 0..N_HC {
        for d in 0..N_EMBD {
            r_out_ref[s * N_EMBD + d] = proj_host[d] + proj_host[(s + 1) * N_EMBD + d];
        }
    }

    let proj_buf = c.buffer_f32(&proj_host).expect("proj");
    let r_out_buf = c.buffer(hc_dim * 4).expect("r_out");
    let mut batch = c.batch().expect("batch");
    mtp::combine(&mut batch, r_out_buf.all(), proj_buf.all(), N_EMBD, N_HC).expect("mtp::combine");
    batch.finish().expect("finish combine");

    let r_out_got = r_out_buf.read_f32(0, hc_dim);
    let max_combine_diff = r_out_got
        .iter()
        .zip(&r_out_ref)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_combine_diff < 1e-5,
        "mtp::combine max diff {max_combine_diff} >= 1e-5"
    );
}

/// `dense::gemv_rows` prefix equivalence on `output.weight`:
/// - Same `nsg` reduction tree (`out_rows = 65_538` vs full `248_320`, both
///   `nsg = 8`; and `out_rows = 32_768` vs `65_536`, both `nsg = 4`): bit-exact.
/// - Across the `nsg = 4` / `nsg = 8` threshold (`65_536` vs `248_320` in
///   `ops::matmul`): matches within `1e-5` (simdgroup reduction-tree rounding
///   only) with identical argmax.
#[test]
fn gemv_rows_65536_matches_full_gemv_prefix() {
    let Some((c, _m, w)) = q4k_loaded() else {
        eprintln!("skipping: no Metal device or Q4K model");
        return;
    };
    let mut rng = Rng::new(123);
    let x_host = rng.fill(N_EMBD, 1.0);
    let x_buf = c.buffer_f32(&x_host).expect("x");
    let full_out = c.buffer(N_VOCAB * 4).expect("full_out");
    let nsg8_prefix = DEFAULT_MTP_DRAFT_ROWS + 2; // > 65_536 -> nsg = 8
    let prefix8_out = c.buffer(nsg8_prefix * 4).expect("prefix8_out");
    let pruned_out = c.buffer(DEFAULT_MTP_DRAFT_ROWS * 4).expect("pruned_out");
    let half_out = c
        .buffer((DEFAULT_MTP_DRAFT_ROWS / 2) * 4)
        .expect("half_out");

    let mut batch = c.batch().expect("batch");
    dense::gemv(&mut batch, full_out.all(), &w.output, x_buf.all(), 1).expect("full gemv");
    dense::gemv_rows(
        &mut batch,
        prefix8_out.all(),
        &w.output,
        x_buf.all(),
        1,
        nsg8_prefix,
    )
    .expect("nsg8 prefix gemv_rows");
    dense::gemv_rows(
        &mut batch,
        pruned_out.all(),
        &w.output,
        x_buf.all(),
        1,
        DEFAULT_MTP_DRAFT_ROWS,
    )
    .expect("pruned 65536 gemv_rows");
    dense::gemv_rows(
        &mut batch,
        half_out.all(),
        &w.output,
        x_buf.all(),
        1,
        DEFAULT_MTP_DRAFT_ROWS / 2,
    )
    .expect("half 32768 gemv_rows");
    batch.finish().expect("finish gemv_rows");

    let full = full_out.read_f32(0, nsg8_prefix);
    let prefix8 = prefix8_out.read_f32(0, nsg8_prefix);
    for (i, (a, b)) in prefix8.iter().zip(&full).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "same-nsg(8) gemv_rows mismatch at row {i}: {a} vs {b}"
        );
    }

    let pruned = pruned_out.read_f32(0, DEFAULT_MTP_DRAFT_ROWS);
    let half = half_out.read_f32(0, DEFAULT_MTP_DRAFT_ROWS / 2);
    for (i, (a, b)) in half.iter().zip(&pruned[..half.len()]).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "same-nsg(4) gemv_rows mismatch at row {i}: {a} vs {b}"
        );
    }

    let max_cross_nsg = pruned
        .iter()
        .zip(&full[..DEFAULT_MTP_DRAFT_ROWS])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_cross_nsg < 1e-5,
        "cross-nsg 65536 vs full max diff {max_cross_nsg} >= 1e-5"
    );
    assert_eq!(
        argmax_f32(&pruned),
        argmax_f32(&full[..DEFAULT_MTP_DRAFT_ROWS]),
        "cross-nsg argmax mismatch"
    );
    println!("gemv_rows prefix OK: same-nsg bit-exact, cross-nsg max diff {max_cross_nsg:.3e}");
}

/// End-to-end Metal MTP (`T=1`) matches the strict-FP CPU and recorded Metal references
/// across all cases in `mtp_c.json`, with identical argmax at every position.
#[test]
fn metal_mtp_matches_cpu_and_c_oracle() {
    let Some((metal_ctx, model, weights)) = q4k_loaded() else {
        eprintln!("skipping: no Metal device or Q4K model");
        return;
    };
    let fx = fixture("mtp_c.json");
    let mut graph = Graph::new(metal_ctx, weights, model, 64, 4).expect("Graph::new");
    assert!(graph.has_mtp());

    for case in fx["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        let tokens: Vec<u32> = case["tokens"]
            .as_array()
            .expect("tokens")
            .iter()
            .map(|t| u32::try_from(t.as_u64().expect("tok")).expect("u32"))
            .collect();
        let positions = case["positions"].as_array().expect("positions");
        graph.reset();

        let mut logits = vec![0.0f32; N_VOCAB];
        let mut worst_vs_metal = 0.0f32;
        let mut worst_vs_cpu = 0.0f32;
        // Run chunk = 2, matching the recorded Metal reference's DS4_QWEN4_GPU_CHUNK=2.
        let chunk = 2usize;
        let mut t0 = 0usize;
        while t0 < tokens.len() {
            let count = (tokens.len() - t0).min(chunk);
            graph
                .forward(&tokens[t0..t0 + count], Out::None)
                .expect("trunk forward");
            for row in 0..count {
                let idx = t0 + row;
                if idx + 1 >= tokens.len() {
                    break;
                }
                graph
                    .mtp_steps(row, &[tokens[idx + 1]], idx, MtpOut::Last(&mut logits))
                    .expect("mtp_steps T=1");
                let got_argmax = argmax_f32(&logits);

                let pos_ref = &positions[idx];
                let metal_ref = &pos_ref["metal"];
                let cpu_ref = &pos_ref["cpu"];
                let want_metal_argmax =
                    u32::try_from(metal_ref["argmax"].as_u64().expect("argmax")).expect("u32");
                assert_eq!(
                    got_argmax, want_metal_argmax,
                    "{name} pos {idx}: Metal argmax mismatch vs recorded Metal reference"
                );

                for (id, want_v) in parse_top64(&metal_ref["top"]) {
                    let diff = (logits[id] - want_v).abs();
                    worst_vs_metal = worst_vs_metal.max(diff);
                    let bound = 2e-3 + 1e-4 * want_v.abs();
                    assert!(
                        diff <= bound,
                        "{name} pos {idx} id {id}: vs recorded Metal diff {diff} > {bound}"
                    );
                }
                for (id, want_v) in parse_top64(&cpu_ref["top"]) {
                    let diff = (logits[id] - want_v).abs();
                    worst_vs_cpu = worst_vs_cpu.max(diff);
                    let bound = 2e-2 + 1e-3 * want_v.abs();
                    assert!(
                        diff <= bound,
                        "{name} pos {idx} id {id}: vs CPU diff {diff} > {bound}"
                    );
                }
            }
            t0 += count;
        }
        println!(
            "Metal MTP {name} ({} pos): worst vs recorded Metal {worst_vs_metal:.6}, vs CPU {worst_vs_cpu:.6}, top1 15/15 OK",
            positions.len()
        );
    }
}

/// Mirrors C's `DS4_QWEN4_MTP_BATCH_CHECK=1` (`ds4.c` ~69224-69247):
/// two sequential `T = 1` MTP steps match one batched `T = 2` MTP step
/// within `2e-3 + 1e-4 * |ref|` with identical argmax.
#[test]
fn metal_mtp_batch_t2_matches_sequential_t1() {
    let Some((metal_ctx, model, weights)) = q4k_loaded() else {
        eprintln!("skipping: no Metal device or Q4K model");
        return;
    };
    let fx = fixture("mtp_c.json");
    let mut graph = Graph::new(metal_ctx, weights, model, 64, 4).expect("Graph::new");

    for case in fx["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        let tokens: Vec<u32> = case["tokens"]
            .as_array()
            .expect("tokens")
            .iter()
            .map(|t| u32::try_from(t.as_u64().expect("tok")).expect("u32"))
            .collect();
        graph.reset();

        let mut seq_logits = vec![0.0f32; N_VOCAB];
        let mut batch_logits = vec![0.0f32; N_VOCAB];
        let mut pairs = 0usize;
        let mut worst = 0.0f32;

        let mut t0 = 0usize;
        while t0 < tokens.len() {
            let count = (tokens.len() - t0).min(2);
            graph
                .forward(&tokens[t0..t0 + count], Out::None)
                .expect("trunk forward");
            for row in 0..count {
                let idx = t0 + row;
                if idx + 1 >= tokens.len() {
                    break;
                }
                graph
                    .mtp_steps(row, &[tokens[idx + 1]], idx, MtpOut::Last(&mut seq_logits))
                    .expect("mtp T=1");
                if row == 1 {
                    let seq_argmax = argmax_f32(&seq_logits);
                    // Replay the same two positions in a single T=2 batch.
                    let pair_toks = [tokens[idx], tokens[idx + 1]];
                    graph
                        .mtp_steps(0, &pair_toks, idx - 1, MtpOut::Last(&mut batch_logits))
                        .expect("mtp T=2");
                    let batch_argmax = argmax_f32(&batch_logits);
                    assert_eq!(
                        batch_argmax, seq_argmax,
                        "{name} pair ending at {idx}: T=2 argmax mismatch"
                    );
                    for (id, (&bv, &sv)) in batch_logits.iter().zip(&seq_logits).enumerate() {
                        let diff = (bv - sv).abs();
                        worst = worst.max(diff);
                        let bound = 2e-3 + 1e-4 * sv.abs();
                        assert!(
                            bv.is_finite() && sv.is_finite() && diff <= bound,
                            "{name} pos {idx} id {id}: T=2 vs T=1 diff {diff} > {bound}"
                        );
                    }
                    pairs += 1;
                }
            }
            t0 += count;
        }
        assert_eq!(pairs, 7);
        println!("Metal MTP batch check {name}: {pairs} pairs passed, worst max|diff|={worst:.6e}");
    }
}

/// Pruned 65,536-row draft head (`MtpOut::ArgmaxRows(..., 65_536)`) produces
/// the exact same argmax as `argmax(&full_logits[..65_536])`.
#[test]
fn metal_mtp_pruned_head_matches_full_head_prefix() {
    let Some((c, m, w)) = q4k_loaded() else {
        eprintln!("skipping: no Metal device or Q4K model");
        return;
    };
    let fx = fixture("mtp_c.json");
    let case = &fx["cases"][0];
    let tokens: Vec<u32> = case["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(|t| u32::try_from(t.as_u64().expect("tok")).expect("u32"))
        .collect();

    let mut g = Graph::new(c, w, m, 64, 4).expect("Graph::new");
    let mut full_logits = vec![0.0f32; N_VOCAB];
    for idx in 0..tokens.len() - 1 {
        g.forward(&tokens[idx..=idx], Out::None).expect("trunk");
        g.mtp_steps(0, &[tokens[idx + 1]], idx, MtpOut::Last(&mut full_logits))
            .expect("full mtp");
        let want_pruned = argmax_f32(&full_logits[..DEFAULT_MTP_DRAFT_ROWS]);
        let mut got_pruned = u32::MAX;
        g.mtp_steps(
            0,
            &[tokens[idx + 1]],
            idx,
            MtpOut::ArgmaxRows(&mut got_pruned, DEFAULT_MTP_DRAFT_ROWS),
        )
        .expect("pruned mtp");
        assert_eq!(
            got_pruned, want_pruned,
            "pos {idx}: pruned 65536-row argmax mismatch"
        );
    }
    println!(
        "Metal MTP pruned 65536-row head matches full prefix argmax across {} positions OK",
        tokens.len() - 1
    );
}
