// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The Qwen4 Metal host code (`metal::qwen4`) against the Rust CPU path,
//! kernel by kernel, at the reference's own tolerances (`tests/test_qwen4_kernels.c`
//! `check_close`: with `scale = max(1e-6, max |ref|)`, a check passes when
//! `max |got - ref| <= tol * scale`; a non-finite value fails).
//!
//! Skips without a Metal device; the model cases also need the Q4K file
//! (`QWEN4_GGUF`, else `~/.plank/models/qwen4/...Q4K.gguf`) and, where
//! named, the `Q8_0` file (`QWEN4_Q8_GGUF`). Run with `--test-threads=1`:
//! the model cases hold the resident weights in GPU memory.

#![cfg(all(feature = "metal", target_os = "macos"))]

mod qwen4_common;

use std::collections::BTreeSet;
use std::fs::File;
use std::os::unix::fs::FileExt as _;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use qwen4_common::{Rng, fixture, q4k_path, q8_path, seeded, shared_model};
use qwen4_engine::Error;
use qwen4_engine::gguf::Gguf;
use qwen4_engine::metal::qwen4::attn::{self, RopeArgs};
use qwen4_engine::metal::qwen4::cache::LayerCache;
use qwen4_engine::metal::qwen4::weights::{Res, ResMixer, Weights};
use qwen4_engine::metal::qwen4::{Scratch, bytes_per_token, dense, gdn, hc, moe, ple, probe};
use qwen4_engine::metal::{Context, ContextOptions, TensorApi, tensor_api_auto};
use qwen4_engine::quant::f16;
use qwen4_engine::qwen4::attn as cpu_attn;
use qwen4_engine::qwen4::gdn as cpu_gdn;
use qwen4_engine::qwen4::hc as cpu_hc;
use qwen4_engine::qwen4::model::{AttnWeights, Mixer, Model, TensorRef, WType};
use qwen4_engine::qwen4::moe as cpu_moe;
use qwen4_engine::qwen4::ops as cpu_ops;
use qwen4_engine::qwen4::ple as cpu_ple;
use qwen4_engine::qwen4::pool::Pool;
use qwen4_engine::qwen4::rope::{Rope, text_pos3};
use qwen4_engine::qwen4::session::argmax as cpu_argmax;
use qwen4_engine::qwen4::state::KvF16;
use serde_json::Value;

fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| Pool::new(0))
}

fn layers_fixture() -> &'static Value {
    static LAYERS: OnceLock<Value> = OnceLock::new();
    LAYERS.get_or_init(|| fixture("layers.json"))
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

fn ctx() -> Option<Arc<Context>> {
    static CTX: OnceLock<Option<Arc<Context>>> = OnceLock::new();
    CTX.get_or_init(|| match Context::new() {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("skipping Metal tests: {e}");
            None
        }
    })
    .clone()
}

fn ctx_nax() -> Option<Arc<Context>> {
    static CTX_NAX: OnceLock<Option<Arc<Context>>> = OnceLock::new();
    CTX_NAX
        .get_or_init(|| {
            let c = Context::with_options(ContextOptions {
                tensor_api: TensorApi::Auto,
            })
            .ok()?;
            c.tensor_api().then_some(c)
        })
        .clone()
}

/// Shared Q4K resident Metal weights (19.54 GiB), loaded once per test binary.
fn q4k_weights() -> Option<(Arc<Context>, &'static Model, &'static Weights)> {
    static W: OnceLock<&'static Weights> = OnceLock::new();
    let c = ctx()?;
    let path = q4k_path()?;
    let m = shared_model(&path);
    let w = *W.get_or_init(|| {
        let loaded = Weights::load(&c, m, 0).expect("load Q4K Metal weights");
        Box::leak(Box::new(loaded))
    });
    Some((c, m, w))
}

/// `tests/test_qwen4_kernels.c` ~38 `check_close`: with
/// `scale = max(1e-6, max_i |ref_i|)`, asserts every value is finite and
/// `max_i |got_i - ref_i| <= tol * scale`. Returns the worst ratio
/// `(max_diff / (tol * scale))`.
fn check_close(label: &str, got: &[f32], reference: &[f32], tol: f32) -> f32 {
    assert_eq!(got.len(), reference.len(), "{label}: length mismatch");
    let mut max_ref = 0.0f32;
    let mut max_diff = 0.0f32;
    let mut worst_i = 0usize;
    for (i, (&g, &r)) in got.iter().zip(reference).enumerate() {
        assert!(g.is_finite(), "{label}[{i}]: non-finite GPU value {g}");
        assert!(r.is_finite(), "{label}[{i}]: non-finite CPU value {r}");
        max_ref = max_ref.max(r.abs());
        let d = (g - r).abs();
        if d > max_diff {
            max_diff = d;
            worst_i = i;
        }
    }
    let scale = max_ref.max(1e-6);
    let bound = tol * scale;
    let ratio = max_diff / bound;
    assert!(
        max_diff <= bound,
        "{label}: max diff {max_diff:.6e} at [{worst_i}] (got {}, ref {}) exceeds \
         tol {tol:.1e} * scale {scale:.6e} = {bound:.6e} (ratio {ratio:.3})",
        got[worst_i],
        reference[worst_i]
    );
    ratio
}

/// Independent sum of `blk.0..39.*`, `output.weight` and `output_hc_*` tensor
/// byte sizes straight from the GGUF header table.
fn gguf_planned_resident_bytes(path: &Path) -> u64 {
    let g = Gguf::open(path).expect("open gguf");
    let mut sum = 0u64;
    for t in &g.tensors {
        let is_layer = t
            .name
            .strip_prefix("blk.")
            .and_then(|s| s.split('.').next())
            .and_then(|n| n.parse::<usize>().ok())
            .is_some_and(|il| il <= 40);
        let is_out = t.name == "output.weight" || t.name.starts_with("output_hc_");
        if is_layer || is_out {
            let ty = WType::from_ggml(t.ggml_type)
                .unwrap_or_else(|| panic!("unexpected type {} for {}", t.ggml_type, t.name));
            let cols = usize::try_from(t.dims[0]).expect("cols");
            let rows: u64 = t.dims[1..].iter().product();
            sum += ty.row_bytes(cols) as u64 * rows;
        }
    }
    sum
}

/// Work encoded after `Batch::flush` runs after the work before it: a blit
/// writes 1.0 into `a`, the batch is flushed, then `kernel_cpy_f32_f32`
/// copies `a` into `b` in the second command buffer.
#[test]
fn flush_keeps_queue_order() {
    let Some(ctx) = ctx() else { return };
    let n = 1 << 20;
    let ones = ctx.buffer_f32(&vec![1.0; n]).expect("ones");
    let a = ctx.buffer(n * 4).expect("a");
    let b = ctx.buffer(n * 4).expect("b");
    let mut batch = ctx.batch().expect("batch");
    batch.copy(a.all(), ones.all()).expect("blit");
    batch.flush().expect("flush");
    probe::copy_f32(&mut batch, b.all(), a.all(), 1024, n / 1024).expect("copy");
    batch.finish().expect("finish");
    let got = b.read_f32(0, n);
    assert!(got.iter().all(|&v| v.to_bits() == 1.0f32.to_bits()));
}

/// The decode byte count from the tensor table is within 10% of the spec's
/// 3.6 GB at 32K on the Q4K file (spec, "The ceiling on this Mac").
#[test]
fn bytes_per_token_matches_the_spec_table() {
    let Some(path) = q4k_path() else {
        eprintln!("skipping: no Q4K model");
        return;
    };
    let m = shared_model(&path);
    let b = bytes_per_token(m, 32768);
    #[expect(clippy::cast_precision_loss, reason = "a printed byte count")]
    let gb = b as f64 / 1e9;
    println!(
        "bytes per decode token: {b} ({gb:.3} GB) at 32K, {} at 2K",
        bytes_per_token(m, 2048)
    );
    assert!(
        (gb - 3.6).abs() <= 0.36,
        "{gb:.3} GB is not within 10% of 3.6"
    );
}

/// `Weights::load` loads every trunk tensor (all 256 experts), `output` and
/// `output_hc_*`, matching an independent sum over the GGUF header table.
#[test]
fn resident_set_is_the_planned_one() {
    let Some((c, m, w)) = q4k_weights() else {
        eprintln!("skipping: no Metal device or Q4K model");
        return;
    };
    let sum_ref: u64 = m.metal_resident().iter().map(|t| t.byte_len()).sum();
    let gguf_sum = gguf_planned_resident_bytes(m.path());
    assert_eq!(w.bytes(), sum_ref, "Weights::bytes vs metal_resident sum");
    assert_eq!(sum_ref, gguf_sum, "metal_resident sum vs GGUF table sum");
    #[expect(clippy::cast_precision_loss, reason = "GiB display")]
    let gib = w.bytes() as f64 / f64::from(1u32 << 30);
    println!(
        "Q4K resident Metal weights: {} bytes ({gib:.2} GiB)",
        w.bytes()
    );
    assert!(
        (gib - 20.02).abs() <= 0.1,
        "Q4K resident {gib:.2} GiB not within 0.1 of 20.02"
    );
    for (il, l) in w.layers.iter().enumerate() {
        assert_eq!(l.ffn.gate_exps.rows, 512 * 256, "layer {il} gate_exps");
        assert_eq!(l.ffn.up_exps.rows, 512 * 256, "layer {il} up_exps");
        assert_eq!(l.ffn.down_exps.rows, 2048 * 256, "layer {il} down_exps");
    }

    if let Some(q8p) = q8_path() {
        let m8 = shared_model(&q8p);
        let w8 = Weights::load(&c, m8, 0).expect("load Q8 Metal weights");
        let sum8: u64 = m8.metal_resident().iter().map(|t| t.byte_len()).sum();
        let gguf8 = gguf_planned_resident_bytes(m8.path());
        assert_eq!(w8.bytes(), sum8);
        assert_eq!(sum8, gguf8);
        #[expect(clippy::cast_precision_loss, reason = "GiB display")]
        let gib8 = w8.bytes() as f64 / f64::from(1u32 << 30);
        println!(
            "Q8 resident Metal weights: {} bytes ({gib8:.2} GiB)",
            w8.bytes()
        );
        for (il, l) in w8.layers.iter().enumerate() {
            assert_eq!(l.ffn.gate_exps.rows, 512 * 256, "Q8 layer {il} gate_exps");
            assert_eq!(l.ffn.up_exps.rows, 512 * 256, "Q8 layer {il} up_exps");
            assert_eq!(l.ffn.down_exps.rows, 2048 * 256, "Q8 layer {il} down_exps");
        }
    }
}

/// Twelve resident buffers across every tensor type match a direct `pread`
/// of the GGUF file on their first and last 4096 bytes.
#[test]
fn buffers_hold_the_file_bytes() {
    let Some((_, m, w)) = q4k_weights() else {
        eprintln!("skipping: no Metal device or Q4K model");
        return;
    };
    let file = File::open(m.path()).expect("open Q4K file");
    let l0 = m.layer(0);
    let r0 = &w.layers[0];
    let Mixer::Gdn(g0) = &l0.mixer else {
        panic!("layer 0 is GDN");
    };
    let ResMixer::Gdn(rg0) = &r0.mixer else {
        panic!("layer 0 is GDN");
    };
    let p1 = m.layer(1).ple.as_ref().expect("layer 1 PLE");
    let rp1 = w.layers[1].ple.as_ref().expect("layer 1 PLE");
    let Mixer::Attn(a3) = &m.layer(3).mixer else {
        panic!("layer 3 is Attn");
    };
    let ResMixer::Attn(ra3) = &w.layers[3].mixer else {
        panic!("layer 3 is Attn");
    };
    let cases: [(&str, &TensorRef, &Res); 12] = [
        ("blk.0.attn_qkv", &g0.qkv, &rg0.qkv),
        ("blk.0.hc_attn_up", &l0.hc_attn.up, &r0.hc_attn.up),
        ("blk.0.ssm_a", &g0.a, &rg0.a),
        ("blk.0.hc_attn_norm", &l0.hc_attn.norm, &r0.hc_attn.norm),
        ("blk.0.hc_attn_down", &l0.hc_attn.down, &r0.hc_attn.down),
        ("blk.0.ffn_gate_inp", &l0.ffn.router, &r0.ffn.router),
        (
            "blk.0.ffn_gate_exps",
            &l0.ffn.gate_exps.tensor,
            &r0.ffn.gate_exps,
        ),
        ("blk.1.ple_key", &p1.key, &rp1.key),
        ("blk.3.indexer.q_proj", &a3.idx_q, &ra3.idx_q),
        ("blk.3.attn_q", &a3.q, &ra3.q),
        (
            "blk.39.ffn_down_exps",
            &m.layer(39).ffn.down_exps.tensor,
            &w.layers[39].ffn.down_exps,
        ),
        ("output", m.output(), &w.output),
    ];
    for (name, tref, res) in cases {
        let len = usize::try_from(tref.byte_len()).expect("len");
        assert_eq!(res.buf.len(), len, "{name}: buffer length");
        let n = len.min(4096);
        let mut disk = vec![0u8; n];
        file.read_exact_at(&mut disk, tref.file_offset())
            .expect("pread head");
        assert_eq!(res.buf.read_bytes(0, n), disk, "{name}: head bytes");
        if len > n {
            let tail_off = len - n;
            file.read_exact_at(&mut disk, tref.file_offset() + tail_off as u64)
                .expect("pread tail");
            assert_eq!(res.buf.read_bytes(tail_off, n), disk, "{name}: tail bytes");
        }
    }
}

/// CPU reference matvec via `Model::rows` + `WeightRows::dot` for `n_tok` rows.
fn cpu_gemv(m: &Model, tref: &TensorRef, x: &[f32], n_tok: usize) -> Vec<f32> {
    let wr = m.rows(tref).expect("load CPU rows");
    let mut out = vec![0.0f32; n_tok * wr.rows];
    for t in 0..n_tok {
        let xt = &x[t * wr.cols..(t + 1) * wr.cols];
        for r in 0..wr.rows {
            out[t * wr.rows + r] = wr.dot(r, xt);
        }
    }
    out
}

/// Dense `gemv` matches `WeightRows::dot` within `3e-5` at T = 1 and T = 2
/// across `Q8_0`, F16, F32, BF16, and the 248,320-row `output` head (nsg 8).
#[test]
fn gemv_matches_the_cpu() {
    let Some((c, m, w)) = q4k_weights() else {
        eprintln!("skipping: no Metal device or Q4K model");
        return;
    };
    let Mixer::Gdn(g0) = &m.layer(0).mixer else {
        panic!("layer 0 is GDN");
    };
    let ResMixer::Gdn(rg0) = &w.layers[0].mixer else {
        panic!("layer 0 is GDN");
    };
    let Mixer::Attn(a3) = &m.layer(3).mixer else {
        panic!("layer 3 is Attn");
    };
    let ResMixer::Attn(ra3) = &w.layers[3].mixer else {
        panic!("layer 3 is Attn");
    };
    let cases: [(&str, &TensorRef, &Res); 5] = [
        ("blk.0.attn_qkv (Q8_0)", &g0.qkv, &rg0.qkv),
        (
            "blk.0.hc_attn_down (F16)",
            &m.layer(0).hc_attn.down,
            &w.layers[0].hc_attn.down,
        ),
        (
            "blk.0.ffn_gate_inp (F32)",
            &m.layer(0).ffn.router,
            &w.layers[0].ffn.router,
        ),
        ("blk.3.indexer.q_proj (BF16)", &a3.idx_q, &ra3.idx_q),
        ("output (Q8_0, nsg=8)", m.output(), &w.output),
    ];
    for n_tok in [1usize, 2] {
        for (label, tref, res) in cases {
            let x = seeded(21, n_tok * res.cols, 1.0);
            let x_buf = c.buffer_f32(&x).expect("x_buf");
            let out_buf = c.buffer(n_tok * res.rows * 4).expect("out_buf");
            let mut batch = c.batch().expect("batch");
            dense::gemv(&mut batch, out_buf.all(), res, x_buf.all(), n_tok).expect("gemv");
            batch.finish().expect("finish");
            let got = out_buf.read_f32(0, n_tok * res.rows);
            let reference = cpu_gemv(m, tref, &x, n_tok);
            let tag = format!("{label} T={n_tok}");
            let ratio = check_close(&tag, &got, &reference, 3e-5);
            println!("{tag}: worst ratio {ratio:.4} of 3e-5");
        }
    }
}

/// `multi_gemv` computes layer 3's four projections (`k`, `v`, `idx_q`,
/// `idx_k`) in one dispatch within `3e-5` of the CPU at T = 1 and T = 2.
#[test]
fn multi_gemv_matches_the_cpu() {
    let Some((c, m, w)) = q4k_weights() else {
        eprintln!("skipping: no Metal device or Q4K model");
        return;
    };
    let Mixer::Attn(a3) = &m.layer(3).mixer else {
        panic!("layer 3 is Attn");
    };
    let ResMixer::Attn(ra3) = &w.layers[3].mixer else {
        panic!("layer 3 is Attn");
    };
    let cols = ra3.k.cols;
    for n_tok in [1usize, 2] {
        let x = seeded(21, n_tok * cols, 1.0);
        let x_buf = c.buffer_f32(&x).expect("x_buf");
        let ok = c.buffer(n_tok * ra3.k.rows * 4).expect("ok");
        let ov = c.buffer(n_tok * ra3.v.rows * 4).expect("ov");
        let oiq = c.buffer(n_tok * ra3.idx_q.rows * 4).expect("oiq");
        let oik = c.buffer(n_tok * ra3.idx_k.rows * 4).expect("oik");
        let mut batch = c.batch().expect("batch");
        dense::multi_gemv(
            &mut batch,
            x_buf.all(),
            n_tok,
            &[
                (ok.all(), &ra3.k),
                (ov.all(), &ra3.v),
                (oiq.all(), &ra3.idx_q),
                (oik.all(), &ra3.idx_k),
            ],
        )
        .expect("multi_gemv");
        batch.finish().expect("finish");

        for (name, tref, res, buf) in [
            ("blk.3.attn_k", &a3.k, &ra3.k, &ok),
            ("blk.3.attn_v", &a3.v, &ra3.v, &ov),
            ("blk.3.indexer.q_proj", &a3.idx_q, &ra3.idx_q, &oiq),
            ("blk.3.indexer.k_proj", &a3.idx_k, &ra3.idx_k, &oik),
        ] {
            let got = buf.read_f32(0, n_tok * res.rows);
            let reference = cpu_gemv(m, tref, &x, n_tok);
            let tag = format!("multi_gemv {name} T={n_tok}");
            let ratio = check_close(&tag, &got, &reference, 3e-5);
            println!("{tag}: worst ratio {ratio:.4} of 3e-5");
        }
    }
}

/// `Weights::load` refuses before allocating or reading anything when
/// resident bytes + `extra` exceed `recommended_working_set()`.
#[test]
fn load_refuses_over_the_working_set() {
    let Some(c) = ctx() else { return };
    let Some(path) = q4k_path() else {
        eprintln!("skipping: no Q4K model");
        return;
    };
    let m = shared_model(&path);
    let t0 = Instant::now();
    let res = Weights::load(&c, m, c.recommended_working_set());
    let elapsed = t0.elapsed();
    assert!(
        matches!(res, Err(Error::Unsupported(_))),
        "expected Error::Unsupported, got {res:?}"
    );
    assert!(
        elapsed.as_secs_f64() < 1.0,
        "refusal took {elapsed:?} (should not read anything)"
    );
}

/// Reduces GPU `hc_norm` injection partials `[hc * 8][hc]` into the `hc`
/// injection weights (`qwen4_hc_inject_weight`, `metal/qwen4.metal` line 204).
fn reduce_inj_partials(part: &[f32], n_hc: usize) -> Vec<f32> {
    let chunks = 8usize;
    let hcf = f32::from(u16::try_from(n_hc).expect("hc"));
    (0..n_hc)
        .map(|s| {
            let mut a = 0.0f32;
            for src in 0..n_hc * chunks {
                a += part[src * n_hc + s];
            }
            2.0 * cpu_ops::sigmoid_stable(a / hcf)
        })
        .collect()
}

/// `hc::mix` matches the CPU `hc::mix` and `ops::grouped_rms` over all M2 `hc`
/// fixture cases (layers 0 attn/ffn, 3 attn, 39 ffn, output; R scales 1 and 30)
/// at T = 1 and T = 2.
#[test]
fn hc_mix_matches_the_cpu() {
    let Some((c, m, w)) = q4k_weights() else {
        eprintln!("skipping: no Metal device or Q4K model");
        return;
    };
    let cfg = m.config();
    let scratch = Scratch::new(&c, 2, 256).expect("scratch");
    let cases = layers_fixture()["hc"].as_array().expect("hc cases");
    let (mut w_xn, mut w_lo, mut w_inj, mut w_mix) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for case in cases {
        let (cw, gw) = match &case["layer"] {
            Value::String(s) if s == "output" => (m.output_hc(), &w.output_hc),
            l => {
                let il = usize_of(l);
                match case["which"].as_str().expect("which") {
                    "attn" => (&m.layer(il).hc_attn, &w.layers[il].hc_attn),
                    "ffn" => (&m.layer(il).hc_ffn, &w.layers[il].hc_ffn),
                    other => panic!("unexpected which {other}"),
                }
            }
        };
        let seed = u64_of(&case["r_seed"]);
        let scale = f32_of(&case["r_scale"]);
        let name = format!("hc layer {} {} scale {scale}", case["layer"], case["which"]);
        let norm_w = m.f32s(&cw.norm).expect("norm");
        let down_w = m.rows(&cw.down).expect("down");

        for t in [1usize, 2] {
            let mut r = seeded(seed, cfg.hc_dim(), scale);
            if t == 2 {
                r.extend_from_slice(&seeded(seed + 1, cfg.hc_dim(), scale));
            }
            scratch.r.write_f32(0, &r);
            let mut batch = c.batch().expect("batch");
            hc::mix(&mut batch, &scratch, gw, scratch.r.all(), t).expect("hc::mix");
            batch.finish().expect("finish");

            let got_xn = scratch.xn.read_f32(0, t * cfg.hc_dim());
            let got_lo = scratch.lo.read_f32(0, t * cfg.hc_lowrank);
            let got_mixed = scratch.mixed.read_f32(0, t * cfg.n_embd);
            let got_inj_raw = scratch.inj.read_f32(0, t * cfg.n_hc * 8 * cfg.n_hc);

            for row in 0..t {
                let r_row = &r[row * cfg.hc_dim()..(row + 1) * cfg.hc_dim()];
                let mut ref_xn = vec![0.0f32; cfg.hc_dim()];
                cpu_ops::grouped_rms(&mut ref_xn, r_row, Some(&norm_w), cfg.n_hc, cfg.rms_eps);
                let mut ref_lo = vec![0.0f32; cfg.hc_lowrank];
                pool().matvec(&down_w, &ref_xn, &mut ref_lo);
                let mut ref_mixed = vec![0.0f32; cfg.n_embd];
                let mut ref_inj = vec![0.0f32; cfg.n_hc];
                cpu_hc::mix(
                    m,
                    pool(),
                    cw,
                    r_row,
                    &mut ref_mixed,
                    cw.inject.as_ref().map(|_| ref_inj.as_mut_slice()),
                )
                .expect("cpu hc::mix");

                let tag = format!("{name} T={t} row={row}");
                w_xn = w_xn.max(check_close(
                    &format!("{tag} xn"),
                    &got_xn[row * cfg.hc_dim()..(row + 1) * cfg.hc_dim()],
                    &ref_xn,
                    1e-5,
                ));
                w_lo = w_lo.max(check_close(
                    &format!("{tag} lo"),
                    &got_lo[row * cfg.hc_lowrank..(row + 1) * cfg.hc_lowrank],
                    &ref_lo,
                    2e-4,
                ));
                w_mix = w_mix.max(check_close(
                    &format!("{tag} mixed"),
                    &got_mixed[row * cfg.n_embd..(row + 1) * cfg.n_embd],
                    &ref_mixed,
                    2e-5,
                ));
                if cw.inject.is_some() {
                    let stride = cfg.n_hc * 8 * cfg.n_hc;
                    let got_inj = reduce_inj_partials(
                        &got_inj_raw[row * stride..(row + 1) * stride],
                        cfg.n_hc,
                    );
                    w_inj = w_inj.max(check_close(&format!("{tag} inj"), &got_inj, &ref_inj, 2e-5));
                }
            }
        }
    }
    println!(
        "hc_mix worst ratios: xn={w_xn:.4} (1e-5), lo={w_lo:.4} (2e-4), \
         inj={w_inj:.4} (2e-5), mixed={w_mix:.4} (2e-5)"
    );
}

/// `hc::combine` matches CPU `hc::combine` within `2e-5` at T = 1 and T = 2.
#[test]
fn hc_combine_matches_the_cpu() {
    let Some((c, m, w)) = q4k_weights() else {
        eprintln!("skipping: no Metal device or Q4K model");
        return;
    };
    let cfg = m.config();
    let scratch = Scratch::new(&c, 2, 256).expect("scratch");
    let cw = &m.layer(0).hc_attn;
    let gw = &w.layers[0].hc_attn;
    let mut worst = 0.0f32;
    for t in [1usize, 2] {
        let mut r = seeded(101, t * cfg.hc_dim(), 5.0);
        let blk = seeded(202, t * cfg.n_embd, 2.0);
        scratch.r.write_f32(0, &r);
        scratch.blk.write_f32(0, &blk);
        let mut batch = c.batch().expect("batch");
        hc::mix(&mut batch, &scratch, gw, scratch.r.all(), t).expect("mix");
        hc::combine(
            &mut batch,
            scratch.r.all(),
            scratch.blk.all(),
            scratch.inj.all(),
            t,
        )
        .expect("combine");
        batch.finish().expect("finish");
        let got_r = scratch.r.read_f32(0, t * cfg.hc_dim());

        for row in 0..t {
            let r_row = &mut r[row * cfg.hc_dim()..(row + 1) * cfg.hc_dim()];
            let blk_row = &blk[row * cfg.n_embd..(row + 1) * cfg.n_embd];
            let mut mixed = vec![0.0f32; cfg.n_embd];
            let mut inj = vec![0.0f32; cfg.n_hc];
            cpu_hc::mix(m, pool(), cw, r_row, &mut mixed, Some(&mut inj)).expect("cpu mix");
            cpu_hc::combine(r_row, blk_row, &inj);
            worst = worst.max(check_close(
                &format!("hc_combine T={t} row={row}"),
                &got_r[row * cfg.hc_dim()..(row + 1) * cfg.hc_dim()],
                r_row,
                2e-5,
            ));
        }
    }
    println!("hc_combine worst ratio: {worst:.4} of 2e-5");
}

/// `ple::apply` matches CPU `ple::apply` over the three M2 `ple` runs (R after
/// each step and history after each run, within `2e-5`), at T = 1 and with a
/// T = 2 paired step.
#[test]
fn ple_matches_the_cpu() {
    let Some((c, m, w)) = q4k_weights() else {
        eprintln!("skipping: no Metal device or Q4K model");
        return;
    };
    let cfg = m.config();
    let cw = m.layer(cfg.ple_layer).ple.as_ref().expect("CPU PLE");
    let gw = w.layers[cfg.ple_layer].ple.as_ref().expect("GPU PLE");
    let hash = cpu_ple::PleHash::from_config(cfg);
    let hist_len = (cfg.ple_conv - 1) * cfg.ple_ngram * cfg.hc_dim();
    let scratch = Scratch::new(&c, 2, 256).expect("scratch");
    let ple_hist = c.buffer(hist_len * 4).expect("ple_hist");
    let runs = layers_fixture()["ple"].as_array().expect("ple runs");
    let (mut worst_r, mut worst_h) = (0.0f32, 0.0f32);

    for (ri, run) in runs.iter().enumerate() {
        let mut cpu_st = cpu_ple::PleState::new(cfg);
        let mut gpu_prev = vec![cfg.ple_eos; cfg.ple_ngram - 1];
        ple_hist.zero();

        for (si, step) in run["steps"].as_array().expect("steps").iter().enumerate() {
            let tok = u32::try_from(u64_of(&step["token"])).expect("token");
            let mut rows = vec![0u32; cfg.ple_heads()];
            cpu_ple::step_rows(&hash, tok, &mut gpu_prev, &mut rows);
            let mut emb = vec![0.0f32; cfg.n_embd];
            m.ngram_rows(&rows, &mut emb).expect("ngram_rows");

            let mut r_cpu = seeded(
                u64_of(&step["r_seed"]),
                cfg.hc_dim(),
                f32_of(&step["r_scale"]),
            );
            scratch.r.write_f32(0, &r_cpu);
            scratch.ple_emb.write_f32(0, &emb);
            let mut batch = c.batch().expect("batch");
            ple::apply(&mut batch, &scratch, gw, ple_hist.all(), 1).expect("gpu ple");
            batch.finish().expect("finish");

            cpu_ple::apply(m, pool(), cw, &mut cpu_st, tok, &mut r_cpu).expect("cpu ple");
            let got_r = scratch.r.read_f32(0, cfg.hc_dim());
            worst_r = worst_r.max(check_close(
                &format!("ple run {ri} step {si} R"),
                &got_r,
                &r_cpu,
                2e-5,
            ));
        }
        let got_hist = ple_hist.read_f32(0, hist_len);
        worst_h = worst_h.max(check_close(
            &format!("ple run {ri} hist"),
            &got_hist,
            &cpu_st.hist,
            2e-5,
        ));
    }

    // Also check T = 2 on the first two steps of run 0.
    let steps = runs[0]["steps"].as_array().expect("steps");
    let mut cpu_st = cpu_ple::PleState::new(cfg);
    let mut gpu_prev = vec![cfg.ple_eos; cfg.ple_ngram - 1];
    ple_hist.zero();
    let mut r_both = Vec::with_capacity(2 * cfg.hc_dim());
    let mut emb_both = Vec::with_capacity(2 * cfg.n_embd);
    let mut r_ref = Vec::with_capacity(2 * cfg.hc_dim());
    for step in &steps[..2] {
        let tok = u32::try_from(u64_of(&step["token"])).expect("token");
        let mut rows = vec![0u32; cfg.ple_heads()];
        cpu_ple::step_rows(&hash, tok, &mut gpu_prev, &mut rows);
        let mut emb = vec![0.0f32; cfg.n_embd];
        m.ngram_rows(&rows, &mut emb).expect("ngram_rows");
        emb_both.extend_from_slice(&emb);
        let mut r_cpu = seeded(
            u64_of(&step["r_seed"]),
            cfg.hc_dim(),
            f32_of(&step["r_scale"]),
        );
        r_both.extend_from_slice(&r_cpu);
        cpu_ple::apply(m, pool(), cw, &mut cpu_st, tok, &mut r_cpu).expect("cpu ple");
        r_ref.extend_from_slice(&r_cpu);
    }
    scratch.r.write_f32(0, &r_both);
    scratch.ple_emb.write_f32(0, &emb_both);
    let mut batch = c.batch().expect("batch");
    ple::apply(&mut batch, &scratch, gw, ple_hist.all(), 2).expect("gpu ple T=2");
    batch.finish().expect("finish");
    let got_r = scratch.r.read_f32(0, 2 * cfg.hc_dim());
    let got_hist = ple_hist.read_f32(0, hist_len);
    worst_r = worst_r.max(check_close("ple T=2 R", &got_r, &r_ref, 2e-5));
    worst_h = worst_h.max(check_close("ple T=2 hist", &got_hist, &cpu_st.hist, 2e-5));
    println!("ple worst ratios: R={worst_r:.4} (2e-5), hist={worst_h:.4} (2e-5)");
}

/// Regenerates a GDN case's starting CPU `GdnState` from `layers.json`.
fn gdn_case_state(m: &Model, case: &Value) -> cpu_gdn::GdnState {
    let mut st = cpu_gdn::GdnState::new(m.config());
    if case["state"].as_str() == Some("seeded") {
        let mut r = Rng::new(u64_of(&case["state_seed"]));
        st.s = r.fill(st.s.len(), f32_of(&case["state_scale"]));
        st.hist = r.fill(st.hist.len(), f32_of(&case["hist_scale"]));
    }
    st
}

fn check_gdn_case(c: &Context, scratch: &Scratch, m: &Model, w: &Weights, case: &Value) {
    let file = case["file"].as_str().expect("file");
    let cfg = m.config();
    let il = usize_of(&case["layer"]);
    let Mixer::Gdn(cw) = &m.layer(il).mixer else {
        panic!("layer {il} is not GDN");
    };
    let ResMixer::Gdn(gw) = &w.layers[il].mixer else {
        panic!("layer {il} is not GDN");
    };
    let steps = case["steps"].as_array().expect("steps");
    let xs: Vec<Vec<f32>> = steps
        .iter()
        .map(|st| seeded(u64_of(&st["x_seed"]), cfg.n_embd, f32_of(&st["x_scale"])))
        .collect();

    let init_st = gdn_case_state(m, case);
    let mut cpu_st = init_st.clone();
    let mut cpu_outs = Vec::with_capacity(xs.len());
    for x in &xs {
        let mut out = vec![0.0f32; cfg.n_embd];
        cpu_gdn::step(m, pool(), cw, cfg, &mut cpu_st, x, &mut out).expect("cpu gdn");
        cpu_outs.push(out);
    }

    let init_gpu_s = gdn::transpose_state(&init_st.s, cfg.lin_v_heads, cfg.lin_head_dim);
    let state_buf = c.buffer(init_gpu_s.len() * 4).expect("state_buf");
    let hist_buf = c.buffer(init_st.hist.len() * 4).expect("hist_buf");

    let label = format!(
        "gdn {file} layer {il} {} x_scale {}",
        case["state"].as_str().expect("state"),
        f32_of(&steps[0]["x_scale"])
    );
    let (mut w_out, mut w_st, mut w_hist, mut w_lin) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut fused_lin_o: [Option<Vec<f32>>; 2] = [None, None];

    for (mode_idx, fused) in [true, false].into_iter().enumerate() {
        let mode = if fused { "fused" } else { "unfused" };
        for (sched_idx, chunks) in [&[1usize, 1, 1][..], &[2usize, 1][..]]
            .into_iter()
            .enumerate()
        {
            let sched = if sched_idx == 0 { "T=1" } else { "T=2+1" };
            state_buf.write_f32(0, &init_gpu_s);
            hist_buf.write_f32(0, &init_st.hist);

            let mut step_i = 0usize;
            let mut lin_o_all = Vec::with_capacity(xs.len() * cfg.lin_v_heads * cfg.lin_head_dim);
            for &t in chunks {
                let mut x_cat = Vec::with_capacity(t * cfg.n_embd);
                for row in 0..t {
                    x_cat.extend_from_slice(&xs[step_i + row]);
                }
                scratch.mixed.write_f32(0, &x_cat);
                let mut batch = c.batch().expect("batch");
                let call = if fused { gdn::step } else { gdn::step_unfused };
                call(&mut batch, scratch, gw, state_buf.all(), hist_buf.all(), t).expect("gdn");
                batch.finish().expect("finish");

                let got_blk = scratch.blk.read_f32(0, t * cfg.n_embd);
                lin_o_all.extend_from_slice(
                    &scratch
                        .lin_o
                        .read_f32(0, t * cfg.lin_v_heads * cfg.lin_head_dim),
                );
                for row in 0..t {
                    w_out = w_out.max(check_close(
                        &format!("{label} {mode} {sched} step {} out", step_i + row),
                        &got_blk[row * cfg.n_embd..(row + 1) * cfg.n_embd],
                        &cpu_outs[step_i + row],
                        3e-5,
                    ));
                }
                step_i += t;
            }

            if mode_idx == 0 {
                fused_lin_o[sched_idx] = Some(lin_o_all);
            } else if let Some(ref fl) = fused_lin_o[sched_idx] {
                w_lin = w_lin.max(check_close(
                    &format!("{label} {sched} lin_o fused vs unfused"),
                    &lin_o_all,
                    fl,
                    5e-5,
                ));
            }

            let got_s_gpu = state_buf.read_f32(0, init_gpu_s.len());
            let got_s = gdn::transpose_state(&got_s_gpu, cfg.lin_v_heads, cfg.lin_head_dim);
            w_st = w_st.max(check_close(
                &format!("{label} {mode} {sched} state"),
                &got_s,
                &cpu_st.s,
                5e-5,
            ));
            let got_hist = hist_buf.read_f32(0, init_st.hist.len());
            w_hist = w_hist.max(check_close(
                &format!("{label} {mode} {sched} hist"),
                &got_hist,
                &cpu_st.hist,
                1e-6,
            ));
        }
    }
    println!(
        "{label}: worst ratios out={w_out:.4} (3e-5), lin_o={w_lin:.4} (5e-5), \
         state={w_st:.4} (5e-5), hist={w_hist:.4} (1e-6)"
    );
}

/// `gdn::step` (fused front) and `gdn::step_unfused` match CPU `gdn::step` over
/// every M2 `gdn` case (layers 0 and 38, zero and seeded state, x scales 1 and
/// 8, and the Q8 case; three consecutive steps) at T = 1 and T = 2.
#[test]
fn gdn_matches_the_cpu() {
    let Some((c, m_q4, w_q4)) = q4k_weights() else {
        eprintln!("skipping: no Metal device or Q4K model");
        return;
    };
    let q8_loaded: Option<(&'static Model, Weights)> = q8_path().map(|p| {
        let m8 = shared_model(&p);
        let w8 = Weights::load(&c, m8, 0).expect("load Q8 Metal weights");
        (m8, w8)
    });
    let scratch = Scratch::new(&c, 2, 256).expect("scratch");
    let cases = layers_fixture()["gdn"].as_array().expect("gdn cases");

    for case in cases {
        let (m, w): (&Model, &Weights) = match case["file"].as_str().expect("file") {
            "Q4K" => (m_q4, w_q4),
            "Q8" => {
                let Some((m8, w8)) = &q8_loaded else {
                    println!("gdn_matches_the_cpu: Q8 GGUF absent, skipping Q8 case");
                    continue;
                };
                (*m8, w8)
            }
            other => panic!("unexpected file {other}"),
        };
        check_gdn_case(&c, &scratch, m, w, case);
    }
}

/// Builds a seeded f16 attention cache of `pos` prior positions in the GPU's
/// layout, mirroring `qwen4_layer_parity::attn_cache_f16`.
fn seeded_kv_f16(
    m: &Model,
    w: &AttnWeights,
    pos: usize,
    hist_seed: u64,
    hist_scale: f32,
    pos3: &[[u32; 3]],
) -> KvF16 {
    let cfg = m.config();
    let kv_dim = cfg.n_head_kv * cfg.head_dim;
    let di = cfg.idx_head_dim;
    let mut r = Rng::new(hist_seed);
    let k_f32 = r.fill(pos * kv_dim, hist_scale);
    let v_f32 = r.fill(pos * kv_dim, hist_scale);
    let idx_k = r.fill(pos * di, hist_scale);
    let k_norm = m.f32s(&w.idx_k_norm).expect("idx_k_norm");
    let rope = Rope::from_config(cfg, None);
    let mut block_k = Vec::with_capacity((pos / 4) * di);
    for b in 0..pos / 4 {
        let key = cpu_attn::block_key(
            &idx_k[b * 4 * di..(b + 1) * 4 * di],
            &k_norm,
            pos3[b * 4],
            &rope,
            cfg.rms_eps,
        );
        block_k.extend(key.iter().map(|&v| f16::from_f32(v)));
    }
    KvF16 {
        k: k_f32.iter().map(|&v| f16::from_f32(v)).collect(),
        v: v_f32.iter().map(|&v| f16::from_f32(v)).collect(),
        idx_k,
        block_k,
    }
}

/// Uploads text positions `0..cap` as `uint4` (`[p, p, p, 0]`) into a Metal buffer.
fn upload_text_pos3(c: &Context, cap: usize) -> qwen4_engine::metal::Buffer {
    let mut data = Vec::with_capacity(cap * 4);
    for p in 0..cap {
        let p32 = i32::try_from(p).expect("pos fits i32");
        data.extend_from_slice(&[p32, p32, p32, 0]);
    }
    let buf = c.buffer(cap * 16).expect("pos3 buf");
    buf.write_i32(0, &data);
    buf
}

/// CPU block scores for `pos` over `kv.block_k` (widened), returning
/// `(cpu_sel, score_512th, score_513th)` when sparse.
fn cpu_sparse_selection(
    m: &Model,
    w: &AttnWeights,
    kv: &KvF16,
    pos3: &[[u32; 3]],
    pos: usize,
    x: &[f32],
) -> (Vec<u32>, f32, f32) {
    let cfg = m.config();
    let di = cfg.idx_head_dim;
    let heads = cfg.idx_heads;
    let rope = Rope::from_config(cfg, None);
    let idx_q = m.rows(&w.idx_q).expect("idx_q");
    let qi_raw: Vec<f32> = (0..idx_q.rows).map(|r| idx_q.dot(r, x)).collect();
    let q_norm = m.f32s(&w.idx_q_norm).expect("idx_q_norm");
    let keys: Vec<f32> = kv.block_k.iter().map(|&h| f16::to_f32(h)).collect();
    let sel = cpu_attn::select_from_keys(
        &qi_raw,
        &q_norm,
        &keys,
        pos3,
        pos,
        &rope,
        cfg.rms_eps,
        cfg.idx_top_k,
    );
    let n_blocks = (pos + 1) / 4;
    let mut qi = vec![0.0f32; heads * di];
    for h in 0..heads {
        let span = h * di..(h + 1) * di;
        cpu_ops::rms(
            &mut qi[span.clone()],
            &qi_raw[span.clone()],
            Some(&q_norm),
            cfg.rms_eps,
        );
        rope.apply(&mut qi[span], pos3[pos]);
    }
    let mut scores = vec![0.0f32; n_blocks];
    for (b, sc) in scores.iter_mut().enumerate() {
        let key = &keys[b * di..(b + 1) * di];
        let mut sum = 0.0f64;
        for h in 0..heads {
            let mut dot = 0.0f64;
            for (&q, &k) in qi[h * di..(h + 1) * di].iter().zip(key) {
                dot += f64::from(q) * f64::from(k);
            }
            if dot > 0.0 {
                sum += dot;
            }
        }
        #[expect(clippy::cast_possible_truncation, reason = "exact f32 score rounding")]
        {
            *sc = sum as f32;
        }
    }
    scores.sort_by(|a, b| b.total_cmp(a));
    (sel, scores[511], scores[512])
}

fn widen_f16(vals: &[u16]) -> Vec<f32> {
    vals.iter().map(|&h| f16::to_f32(h)).collect()
}

#[expect(clippy::too_many_arguments, reason = "test helper")]
fn check_sparse_sel(
    tag: &str,
    model: &Model,
    cw: &AttnWeights,
    ref_kv: &KvF16,
    host_pos3: &[[u32; 3]],
    scratch: &Scratch,
    pos: usize,
    input: &[f32],
) -> String {
    let sparse_pos = (scratch.k_blocks + 1) * 4 - 1;
    if pos < sparse_pos {
        return "dense".to_owned();
    }
    let n_sel = usize::try_from(scratch.n_sel.read_i32(0, 1)[0]).expect("n_sel");
    let gpu_sel: BTreeSet<u32> = scratch
        .sel_tokens
        .read_i32(0, n_sel)
        .into_iter()
        .map(|v| u32::try_from(v).expect("tok >= 0"))
        .collect();
    let (cpu_sel_vec, s512, s513) = cpu_sparse_selection(model, cw, ref_kv, host_pos3, pos, input);
    let cpu_sel: BTreeSet<u32> = cpu_sel_vec.into_iter().collect();
    let sym_diff = gpu_sel.symmetric_difference(&cpu_sel).count();
    let gap = s512 - s513;
    if gap > 1e-4 * s512.abs() {
        assert_eq!(
            gpu_sel, cpu_sel,
            "{tag}: selection differs (sym_diff={sym_diff}, gap={gap:.3e}, s512={s512:.3e})"
        );
    }
    format!("sparse sel sym_diff={sym_diff} gap={gap:.2e}")
}

/// Checks one single-token attention case against CPU `step_f16`.
#[expect(clippy::too_many_arguments, reason = "test helper")]
fn check_attn_case(
    ctx: &Context,
    model: &Model,
    weights: &Weights,
    il: usize,
    pos: usize,
    hist_seed: u64,
    hist_scale: f32,
    x_seed: u64,
    x_scale: f32,
) {
    let cfg = model.config();
    let Mixer::Attn(cw) = &model.layer(il).mixer else {
        panic!("layer {il} is not attention");
    };
    let ResMixer::Attn(gw) = &weights.layers[il].mixer else {
        panic!("layer {il} is not attention");
    };
    let cap = pos + 1;
    let host_pos3: Vec<[u32; 3]> = (0..=pos)
        .map(|p| text_pos3(u32::try_from(p).expect("u32")))
        .collect();
    let dev_pos3 = upload_text_pos3(ctx, cap);
    let rope = Rope::from_config(cfg, None);
    let rope_args = RopeArgs::from_rope(&rope);
    let mut ref_kv = seeded_kv_f16(model, cw, pos, hist_seed, hist_scale, &host_pos3);
    let cache = LayerCache::new(ctx, cap).expect("LayerCache");
    cache.upload(&ref_kv);
    let scratch = Scratch::new(ctx, 2, cap).expect("Scratch");

    let input = seeded(x_seed, cfg.n_embd, x_scale);
    scratch.mixed.write_f32(0, &input);
    let mut batch = ctx.batch().expect("batch");
    attn::step(
        &mut batch,
        &scratch,
        gw,
        &cache,
        dev_pos3.all(),
        &rope_args,
        pos,
        1,
    )
    .expect("attn::step");
    batch.finish().expect("finish");

    let mut cpu_out = vec![0.0f32; cfg.n_embd];
    cpu_attn::step_f16(
        model,
        pool(),
        cw,
        cfg,
        &rope,
        &mut ref_kv,
        &host_pos3,
        &input,
        &mut cpu_out,
    )
    .expect("cpu step_f16");

    let tag = format!("attn layer {il} pos {pos}");
    let ratio_out = check_close(
        &format!("{tag} out"),
        &scratch.blk.read_f32(0, cfg.n_embd),
        &cpu_out,
        5e-4,
    );

    let got_kv = cache.download(pos + 1);
    let kv_dim = cfg.n_head_kv * cfg.head_dim;
    let di = cfg.idx_head_dim;
    let kv_span = pos * kv_dim..(pos + 1) * kv_dim;
    let ratio_key = check_close(
        &format!("{tag} K"),
        &widen_f16(&got_kv.k[kv_span.clone()]),
        &widen_f16(&ref_kv.k[kv_span.clone()]),
        1e-3,
    );
    let ratio_val = check_close(
        &format!("{tag} V"),
        &widen_f16(&got_kv.v[kv_span.clone()]),
        &widen_f16(&ref_kv.v[kv_span]),
        1e-3,
    );
    let ratio_raw_key = check_close(
        &format!("{tag} ik"),
        &got_kv.idx_k[pos * di..(pos + 1) * di],
        &ref_kv.idx_k[pos * di..(pos + 1) * di],
        3e-5,
    );
    let ratio_blk_key = if (pos + 1).is_multiple_of(4) {
        let blk_span = (pos / 4) * di..(pos / 4 + 1) * di;
        check_close(
            &format!("{tag} block_k"),
            &widen_f16(&got_kv.block_k[blk_span.clone()]),
            &widen_f16(&ref_kv.block_k[blk_span]),
            1e-3,
        )
    } else {
        0.0
    };

    let sel_note = check_sparse_sel(&tag, model, cw, &ref_kv, &host_pos3, &scratch, pos, &input);
    println!(
        "{tag}: out={ratio_out:.4} (5e-4), K={ratio_key:.4} V={ratio_val:.4} \
         bk={ratio_blk_key:.4} (1e-3), ik={ratio_raw_key:.4} (3e-5), {sel_note}"
    );
}

/// `attn::step` matches CPU `attn::step_f16` over all M2 `attn` cases (layers
/// 3 and 39 at positions 0, 5, 2050, 2051, 2054), extended positions 4095,
/// 8191, and 16387 (exercising `kernel_qwen4_idx_select_pre` at `n_blocks` =
/// 4097 > 8 * 512), and T = 2 at (2050, 2051) straddling the dense/sparse
/// split in one call.
#[test]
fn attention_matches_the_cpu() {
    let Some((c, m, w)) = q4k_weights() else {
        eprintln!("skipping: no Metal device or Q4K model");
        return;
    };
    for case in layers_fixture()["attn"].as_array().expect("attn cases") {
        check_attn_case(
            &c,
            m,
            w,
            usize_of(&case["layer"]),
            usize_of(&case["pos"]),
            u64_of(&case["hist_seed"]),
            f32_of(&case["hist_scale"]),
            u64_of(&case["x_seed"]),
            f32_of(&case["x_scale"]),
        );
    }
    for pos in [4095usize, 8191, 16387] {
        check_attn_case(&c, m, w, 3, pos, 8100, 0.5, 8200 + pos as u64, 1.0);
    }

    // T = 2 straddling the dense/sparse boundary at positions (2050, 2051).
    let cfg = m.config();
    let il = 3usize;
    let Mixer::Attn(cw) = &m.layer(il).mixer else {
        panic!("layer 3 is not attention");
    };
    let ResMixer::Attn(gw) = &w.layers[il].mixer else {
        panic!("layer 3 is not attention");
    };
    let pos0 = 2050usize;
    let cap = pos0 + 2;
    let host_pos3: Vec<[u32; 3]> = (0..cap)
        .map(|p| text_pos3(u32::try_from(p).expect("u32")))
        .collect();
    let dev_pos3 = upload_text_pos3(&c, cap);
    let rope = Rope::from_config(cfg, None);
    let rope_args = RopeArgs::from_rope(&rope);
    let mut kv_cpu = seeded_kv_f16(m, cw, pos0, 8300, 0.5, &host_pos3);
    let cache = LayerCache::new(&c, cap).expect("LayerCache");
    cache.upload(&kv_cpu);
    let scratch = Scratch::new(&c, 2, cap).expect("Scratch");

    let x0 = seeded(8301, cfg.n_embd, 1.0);
    let x1 = seeded(8302, cfg.n_embd, 1.0);
    let mut x_both = x0.clone();
    x_both.extend_from_slice(&x1);
    scratch.mixed.write_f32(0, &x_both);
    let mut batch = c.batch().expect("batch");
    attn::step(
        &mut batch,
        &scratch,
        gw,
        &cache,
        dev_pos3.all(),
        &rope_args,
        pos0,
        2,
    )
    .expect("attn::step T=2");
    batch.finish().expect("finish");

    let mut out0 = vec![0.0f32; cfg.n_embd];
    let mut out1 = vec![0.0f32; cfg.n_embd];
    cpu_attn::step_f16(
        m,
        pool(),
        cw,
        cfg,
        &rope,
        &mut kv_cpu,
        &host_pos3,
        &x0,
        &mut out0,
    )
    .expect("cpu 2050");
    cpu_attn::step_f16(
        m,
        pool(),
        cw,
        cfg,
        &rope,
        &mut kv_cpu,
        &host_pos3,
        &x1,
        &mut out1,
    )
    .expect("cpu 2051");

    let got = scratch.blk.read_f32(0, 2 * cfg.n_embd);
    let r0 = check_close("attn T=2 pos 2050 (dense)", &got[..cfg.n_embd], &out0, 5e-4);
    let r1 = check_close(
        "attn T=2 pos 2051 (sparse)",
        &got[cfg.n_embd..],
        &out1,
        5e-4,
    );
    println!("attn T=2 straddle (2050, 2051): dense={r0:.4} sparse={r1:.4} (5e-4)");
}

struct MoeRef {
    logits: Vec<f32>,
    route: cpu_moe::Route,
    sh_gate_logit: f32,
    mid: Vec<Vec<f32>>,
    part: Vec<Vec<f32>>,
    r_out: Vec<f32>,
}

#[derive(Default)]
struct MoeRatios {
    w_diff: f32,
    sh: f32,
    mid: f32,
    part: f32,
    r: f32,
}

impl MoeRatios {
    fn merge(&mut self, other: &Self) {
        self.w_diff = self.w_diff.max(other.w_diff);
        self.sh = self.sh.max(other.sh);
        self.mid = self.mid.max(other.mid);
        self.part = self.part.max(other.part);
        self.r = self.r.max(other.r);
    }
}

/// CPU per-slot `mid` (`silu(gate(x)) * up(x)`), `part` (`down(mid)`),
/// `sh_gate_logit`, router logits, and `moe::step` + `hc::combine` on `r`.
fn cpu_moe_reference(m: &Model, il: usize, x: &[f32], r_in: &[f32], inj_w: &[f32]) -> MoeRef {
    let cfg = m.config();
    let ffn = &m.layer(il).ffn;
    let mut logits = vec![0.0f32; cfg.n_expert];
    pool().matvec(&m.rows(&ffn.router).expect("router"), x, &mut logits);
    let route = cpu_moe::route(&logits, cfg.n_expert_used);

    let sh_gate_w = m.rows(&ffn.shexp_gate_inp).expect("shexp_gate_inp");
    let sh_gate_logit = sh_gate_w.dot(0, x);

    let n_slots = cfg.n_expert_used;
    let mut mid = vec![vec![0.0f32; cfg.n_ff_exp]; n_slots + 1];
    let mut part = vec![vec![0.0f32; cfg.n_embd]; n_slots + 1];
    for s in 0..=n_slots {
        let (gw, uw, dw) = if s < n_slots {
            let e = route.experts[s];
            (
                m.expert_rows(&ffn.gate_exps, e).expect("gate_exps"),
                m.expert_rows(&ffn.up_exps, e).expect("up_exps"),
                m.expert_rows(&ffn.down_exps, e).expect("down_exps"),
            )
        } else {
            (
                m.rows(&ffn.gate_shexp).expect("gate_shexp"),
                m.rows(&ffn.up_shexp).expect("up_shexp"),
                m.rows(&ffn.down_shexp).expect("down_shexp"),
            )
        };
        let mut g = vec![0.0f32; cfg.n_ff_exp];
        let mut u = vec![0.0f32; cfg.n_ff_exp];
        pool().matvec(&gw, x, &mut g);
        pool().matvec(&uw, x, &mut u);
        for d in 0..cfg.n_ff_exp {
            mid[s][d] = cpu_ops::silu(g[d]) * u[d];
        }
        pool().matvec(&dw, &mid[s], &mut part[s]);
    }

    let mut blk = vec![0.0f32; cfg.n_embd];
    cpu_moe::step(m, pool(), ffn, cfg, x, &mut blk, None).expect("cpu moe::step");
    let mut r_out = r_in.to_vec();
    cpu_hc::combine(&mut r_out, &blk, inj_w);
    MoeRef {
        logits,
        route,
        sh_gate_logit,
        mid,
        part,
        r_out,
    }
}

fn check_moe_row(
    tag: &str,
    m: &Model,
    il: usize,
    reference: &MoeRef,
    scratch: &Scratch,
    row: usize,
) -> MoeRatios {
    let cfg = m.config();
    let n_slots = cfg.n_expert_used;
    let n_out = n_slots + 1;
    let hc_dim = cfg.n_hc * cfg.n_embd;

    let gpu_sel_i32 = scratch.selected.read_i32(row * n_slots, n_slots);
    let gpu_sel: Vec<usize> = gpu_sel_i32
        .iter()
        .map(|&v| usize::try_from(v).expect("non-negative expert id"))
        .collect();
    let gpu_w = scratch.weights.read_f32(row * n_slots, n_slots);
    let gpu_sh_gate = scratch.sh_gate_logit.read_f32(row, 1)[0];
    let gpu_mid = scratch
        .mid
        .read_f32(row * n_out * cfg.n_ff_exp, n_out * cfg.n_ff_exp);
    let gpu_part = scratch
        .part
        .read_f32(row * n_out * cfg.n_embd, n_out * cfg.n_embd);
    let gpu_r = scratch.r.read_f32(row * hc_dim, hc_dim);

    let mut sorted = reference.logits.clone();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let margin = (sorted[n_slots - 1] - sorted[n_slots]).abs();
    if gpu_sel != reference.route.experts {
        assert!(
            margin < 1e-5,
            "{tag} L{il}: selected experts differ with 8th/9th margin {margin:.3e}: \
             gpu={gpu_sel:?} cpu={:?}",
            reference.route.experts
        );
        println!(
            "{tag} L{il}: near-tie at 8th/9th router logit (margin {margin:.3e}): \
             gpu={gpu_sel:?} cpu={:?}",
            reference.route.experts
        );
    }

    let mut w_diff = 0.0f32;
    for (s, (&g, &r)) in gpu_w.iter().zip(&reference.route.weights).enumerate() {
        let d = (g - r).abs();
        assert!(
            d <= 1e-6,
            "{tag}: router weight[{s}] diff {d:.3e} (got {g}, ref {r}) exceeds 1e-6"
        );
        w_diff = w_diff.max(d);
    }

    let sh = check_close(
        &format!("{tag} sh_gate_logit"),
        &[gpu_sh_gate],
        &[reference.sh_gate_logit],
        1e-5,
    );

    let mut mid = 0.0f32;
    let mut part = 0.0f32;
    for s in 0..n_out {
        let mr = check_close(
            &format!("{tag} mid[{s}]"),
            &gpu_mid[s * cfg.n_ff_exp..(s + 1) * cfg.n_ff_exp],
            &reference.mid[s],
            2e-5,
        );
        let pr = check_close(
            &format!("{tag} part[{s}]"),
            &gpu_part[s * cfg.n_embd..(s + 1) * cfg.n_embd],
            &reference.part[s],
            2e-5,
        );
        mid = mid.max(mr);
        part = part.max(pr);
    }

    let r = check_close(&format!("{tag} R"), &gpu_r, &reference.r_out, 2e-5);
    MoeRatios {
        w_diff,
        sh,
        mid,
        part,
        r,
    }
}

fn run_moe_case(c: &Context, scratch: &Scratch, m: &Model, w: &Weights, case: &Value) {
    let file = case["file"].as_str().expect("file");
    let cfg = m.config();
    let il = usize_of(&case["layer"]);
    let seed = u64_of(&case["x_seed"]);
    let scale = f32_of(&case["x_scale"]);
    let hc_dim = cfg.n_hc * cfg.n_embd;

    let x0 = seeded(seed, cfg.n_embd, scale);
    let r0 = seeded(seed + 500, hc_dim, 1.0);
    let x1 = seeded(seed + 1000, cfg.n_embd, scale);
    let r1 = seeded(seed + 1500, hc_dim, 1.0);

    let mut inj0 = vec![0.0f32; cfg.n_hc];
    let mut mixed_tmp = vec![0.0f32; cfg.n_embd];
    cpu_hc::mix(
        m,
        pool(),
        &m.layer(il).hc_ffn,
        &r0,
        &mut mixed_tmp,
        Some(&mut inj0),
    )
    .expect("cpu hc_ffn mix 0");
    let mut inj1 = vec![0.0f32; cfg.n_hc];
    cpu_hc::mix(
        m,
        pool(),
        &m.layer(il).hc_ffn,
        &r1,
        &mut mixed_tmp,
        Some(&mut inj1),
    )
    .expect("cpu hc_ffn mix 1");

    let ref0 = cpu_moe_reference(m, il, &x0, &r0, &inj0);
    let ref1 = cpu_moe_reference(m, il, &x1, &r1, &inj1);

    // T = 1: run hc_ffn mix to populate scratch.inj, then overwrite
    // scratch.mixed with the exact M2 moe test vector x0.
    scratch.r.write_f32(0, &r0);
    let mut batch = c.batch().expect("batch hc1");
    hc::mix(
        &mut batch,
        scratch,
        &w.layers[il].hc_ffn,
        scratch.r.all(),
        1,
    )
    .expect("hc::mix T=1");
    batch.finish().expect("finish hc1");

    scratch.mixed.write_f32(0, &x0);
    let mut batch = c.batch().expect("batch moe1");
    moe::step(&mut batch, scratch, &w.layers[il].ffn, 1).expect("moe::step T=1");
    batch.finish().expect("finish moe1");

    let mut worst = check_moe_row(
        &format!("{file} L{il} seed={seed} T=1"),
        m,
        il,
        &ref0,
        scratch,
        0,
    );

    // T = 2: same for two tokens in one dispatch.
    let mut r_both = r0.clone();
    r_both.extend_from_slice(&r1);
    scratch.r.write_f32(0, &r_both);
    let mut batch = c.batch().expect("batch hc2");
    hc::mix(
        &mut batch,
        scratch,
        &w.layers[il].hc_ffn,
        scratch.r.all(),
        2,
    )
    .expect("hc::mix T=2");
    batch.finish().expect("finish hc2");

    let mut x_both = x0.clone();
    x_both.extend_from_slice(&x1);
    scratch.mixed.write_f32(0, &x_both);
    let mut batch = c.batch().expect("batch moe2");
    moe::step(&mut batch, scratch, &w.layers[il].ffn, 2).expect("moe::step T=2");
    batch.finish().expect("finish moe2");

    worst.merge(&check_moe_row(
        &format!("{file} L{il} seed={seed} T=2[0]"),
        m,
        il,
        &ref0,
        scratch,
        0,
    ));
    worst.merge(&check_moe_row(
        &format!("{file} L{il} seed={seed} T=2[1]"),
        m,
        il,
        &ref1,
        scratch,
        1,
    ));
    println!(
        "moe {file} L{il} seed={seed}: w_diff={:.2e} sh={:.4} mid={:.4} part={:.4} R={:.4}",
        worst.w_diff, worst.sh, worst.mid, worst.part, worst.r,
    );
}

#[test]
fn moe_matches_the_cpu() {
    let Some((c, m_q4, w_q4)) = q4k_weights() else {
        return;
    };
    let q8_loaded: Option<(&'static Model, Weights)> = q8_path().map(|p| {
        let m8 = shared_model(&p);
        let w8 = Weights::load(&c, m8, 0).expect("load Q8 Metal weights");
        (m8, w8)
    });
    let scratch = Scratch::new(&c, 2, 256).expect("scratch");
    let cases = layers_fixture()["moe"].as_array().expect("moe cases");

    for case in cases {
        let (m, w): (&Model, &Weights) = match case["file"].as_str().expect("file") {
            "Q4K" => (m_q4, w_q4),
            "Q8" => {
                let Some((m8, w8)) = &q8_loaded else {
                    println!("moe_matches_the_cpu: Q8 GGUF absent, skipping Q8 case");
                    continue;
                };
                (*m8, w8)
            }
            other => panic!("unexpected file {other}"),
        };
        run_moe_case(&c, &scratch, m, w, case);
    }
}

#[test]
fn argmax_follows_the_kernel_rule() {
    let Some(c) = ctx() else { return };
    let n_vocab = 248_320usize;
    let scratch = Scratch::new(&c, 1, 64).expect("scratch");

    let run = |label: &str, row: &[f32]| {
        scratch.logits.write_f32(0, row);
        let mut batch = c.batch().expect("batch");
        moe::argmax(&mut batch, &scratch, scratch.logits.all(), n_vocab).expect("moe::argmax");
        batch.finish().expect("finish");
        let gpu = u32::try_from(scratch.argmax_idx.read_i32(0, 1)[0]).expect("non-negative idx");
        let cpu = cpu_argmax(row);
        assert_eq!(gpu, cpu, "{label}: gpu={gpu} != cpu={cpu}");
    };

    // Maximum at index 0.
    let mut row = vec![-10.0f32; n_vocab];
    row[0] = 42.5;
    run("max at 0", &row);

    // Maximum at last index 248,319.
    row[0] = -10.0;
    row[n_vocab - 1] = 42.5;
    run("max at 248319", &row);

    // Duplicated maximum across the 4096-chunk boundary (4095 and 4096): lower wins.
    row[n_vocab - 1] = -10.0;
    row[4095] = 99.0;
    row[4096] = 99.0;
    run("tie 4095 vs 4096", &row);
    assert_eq!(cpu_argmax(&row), 4095);

    // NaN at the true maximum's place is skipped; second-highest wins.
    row[4095] = f32::NAN;
    row[4096] = f32::NAN;
    row[123_456] = 55.0;
    run("nan skipped", &row);
    assert_eq!(cpu_argmax(&row), 123_456);

    // All -inf answers 0 (matching host argmax's -1e30 floor).
    let neg_inf = vec![f32::NEG_INFINITY; n_vocab];
    run("all -inf", &neg_inf);
    assert_eq!(cpu_argmax(&neg_inf), 0);
}

#[test]
fn auto_matches_the_c_rule() {
    let cases = [
        ("Apple M5", true, false, true),
        ("Apple M5 Max", true, false, true),
        ("Apple M5 Ultra", true, false, true),
        ("Apple M6 Pro", true, false, true),
        ("Apple A19 Pro", true, false, true),
        ("Apple A20", true, false, true),
        ("Apple M5 Max", false, false, false),
        ("Apple M5 Max", true, true, false),
        ("Apple M4 Max", true, false, false),
        ("Apple M3 Ultra", true, false, false),
        ("Apple M1", true, false, false),
        ("Apple A18 Pro", true, false, false),
        ("", true, false, false),
    ];
    for (name, metal4, disabled, want) in cases {
        assert_eq!(
            tensor_api_auto(name, metal4, disabled),
            want,
            "tensor_api_auto({name:?}, metal4={metal4}, disabled={disabled})"
        );
    }
}

#[test]
fn tensor_api_builds_the_nax_pipelines() {
    let auto = match Context::with_options(ContextOptions {
        tensor_api: TensorApi::Auto,
    }) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping tensor_api_builds_the_nax_pipelines: {e}");
            return;
        }
    };
    if !auto.tensor_api() {
        eprintln!(
            "skipping tensor_api_builds_the_nax_pipelines: TensorApi::Auto resolved off on {}",
            auto.device_name()
        );
        return;
    }
    let on = Context::with_options(ContextOptions {
        tensor_api: TensorApi::On,
    })
    .expect("Context with TensorApi::On");
    assert!(on.tensor_api());
    let off = Context::with_options(ContextOptions {
        tensor_api: TensorApi::Off,
    })
    .expect("Context with TensorApi::Off");
    assert!(!off.tensor_api());

    let kernels = [
        "kernel_qwen4_idx_score_mm_nax",
        "kernel_qwen4_attn_mm_nax",
        "kernel_qwen4_dense_mm_f32_nax",
        "kernel_qwen4_moe_mm_mid_nax",
        "kernel_mul_mm_q8_0_f32_nax_direct_rhs",
    ];
    for name in kernels {
        let mt = on
            .max_threads(name, &[])
            .unwrap_or_else(|e| panic!("TensorApi::On failed to build {name}: {e}"));
        assert!(mt > 0, "{name}: max_threads must be positive");
        let err = off
            .max_threads(name, &[])
            .expect_err(&format!("TensorApi::Off unexpectedly built {name}"));
        let msg = err.to_string().to_lowercase();
        assert!(
            msg.contains("not found") || msg.contains("function"),
            "TensorApi::Off error for {name} should report missing function, got: {err}"
        );
    }
}

/// Parallel CPU reference for `gemv` over `n_tok` rows using `pool()`.
fn cpu_gemv_par(m: &Model, t: &TensorRef, x: &[f32], n_tok: usize) -> Vec<f32> {
    let wr = m.rows(t).expect("cpu rows");
    let rows = wr.rows;
    let cols = wr.cols;
    let mut out = vec![0.0f32; n_tok * rows];
    let p = pool();
    for tok in 0..n_tok {
        let xt = &x[tok * cols..(tok + 1) * cols];
        let dst = &mut out[tok * rows..(tok + 1) * rows];
        p.matvec(&wr, xt, dst);
    }
    out
}

fn check_gemv_thresholds(ts: &[usize]) {
    let Some((c_off, m, w)) = q4k_weights() else {
        eprintln!("skipping: no Metal device or Q4K model");
        return;
    };
    let mut contexts: Vec<(&str, Arc<Context>)> = vec![("nax=off", c_off)];
    if let Some(c_on) = ctx_nax() {
        contexts.push(("nax=on", c_on));
    }

    let Mixer::Gdn(g0) = &m.layer(0).mixer else {
        panic!("layer 0 is GDN");
    };
    let ResMixer::Gdn(rg0) = &w.layers[0].mixer else {
        panic!("layer 0 is GDN");
    };
    let Mixer::Attn(a3) = &m.layer(3).mixer else {
        panic!("layer 3 is Attn");
    };
    let ResMixer::Attn(ra3) = &w.layers[3].mixer else {
        panic!("layer 3 is Attn");
    };
    let cases: [(&str, &TensorRef, &Res); 6] = [
        ("blk.0.attn_qkv (Q8_0)", &g0.qkv, &rg0.qkv),
        (
            "blk.0.hc_attn_down (F16)",
            &m.layer(0).hc_attn.down,
            &w.layers[0].hc_attn.down,
        ),
        (
            "blk.0.hc_attn_up (F16)",
            &m.layer(0).hc_attn.up,
            &w.layers[0].hc_attn.up,
        ),
        (
            "blk.0.ffn_gate_inp (F32)",
            &m.layer(0).ffn.router,
            &w.layers[0].ffn.router,
        ),
        ("blk.3.indexer.k_proj (BF16)", &a3.idx_k, &ra3.idx_k),
        ("blk.3.attn_output (Q8_0)", &a3.output, &ra3.out),
    ];

    for (label, tref, res) in cases {
        let mut worst_f32 = [0.0f32; 2];
        let mut worst_f16 = [0.0f32; 2];
        for &t in ts {
            let x = seeded(30 + t as u64, t * res.cols, 1.0);
            let reference = cpu_gemv_par(m, tref, &x, t);
            let is_f16_mm = (res.ty == WType::Q8_0 && t > 32) || (res.ty == WType::F16 && t > 64);
            let tol = if is_f16_mm { 3e-3 } else { 3e-5 };
            // Hold at least 32 rows so batch_mm_q8's 8/16-row tiles trigger at
            // T in 5..=32 (matching Scratch::new with cap_tokens >= 32).
            let buf_rows = t.max(32);
            for (ci, (mode, c)) in contexts.iter().enumerate() {
                let x_buf = c.buffer(buf_rows * res.cols * 4).expect("x_buf");
                x_buf.write_f32(0, &x);
                let out_buf = c.buffer(buf_rows * res.rows * 4).expect("out_buf");
                let mut batch = c.batch().expect("batch");
                dense::gemv(&mut batch, out_buf.all(), res, x_buf.all(), t).expect("gemv");
                batch.finish().expect("finish");
                let got = out_buf.read_f32(0, t * res.rows);
                let tag = format!("{label} T={t} {mode}");
                let ratio = check_close(&tag, &got, &reference, tol);
                if is_f16_mm {
                    worst_f16[ci] = worst_f16[ci].max(ratio);
                } else {
                    worst_f32[ci] = worst_f32[ci].max(ratio);
                }
            }
        }
        for (ci, (mode, _)) in contexts.iter().enumerate() {
            println!(
                "{label} [{mode}]: worst fp32-path {:.4} of 3e-5, fp16-mm {:.4} of 3e-3",
                worst_f32[ci], worst_f16[ci]
            );
        }
    }
}

#[test]
fn gemv_matches_the_cpu_at_every_threshold() {
    check_gemv_thresholds(&[1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 128, 192, 200]);
}

#[test]
#[ignore = "long: run with --release -- --ignored --nocapture"]
fn gemv_matches_the_cpu_at_2048() {
    check_gemv_thresholds(&[2048]);
}

fn check_hc_mix_batched(ts: &[usize]) {
    let Some((c_off, m, w)) = q4k_weights() else {
        eprintln!("skipping: no Metal device or Q4K model");
        return;
    };
    let mut contexts: Vec<(&str, Arc<Context>)> = vec![("nax=off", c_off)];
    if let Some(c_on) = ctx_nax() {
        contexts.push(("nax=on", c_on));
    }
    let hc_dim = 4 * 2048usize;
    let n_embd = 2048usize;
    let p = pool();
    for il in [0usize, 39] {
        let cpu_w = &m.layer(il).hc_ffn;
        let gpu_w = &w.layers[il].hc_ffn;
        let mut worst = [0.0f32; 2];
        for &t in ts {
            let r = seeded(700 + (il as u64) * 100 + t as u64, t * hc_dim, 1.0);
            let mut ref_mixed = vec![0.0f32; t * n_embd];
            let mut inj = [0.0f32; 4];
            for tok in 0..t {
                let rt = &r[tok * hc_dim..(tok + 1) * hc_dim];
                let dst = &mut ref_mixed[tok * n_embd..(tok + 1) * n_embd];
                cpu_hc::mix(m, p, cpu_w, rt, dst, Some(&mut inj)).expect("cpu hc::mix");
            }
            let tol = if t > 64 { 3e-3 } else { 2e-5 };
            let cap = t.max(32);
            for (ci, (mode, c)) in contexts.iter().enumerate() {
                let scratch = Scratch::new(c, cap, 64).expect("scratch");
                scratch.r.write_f32(0, &r);
                let mut batch = c.batch().expect("batch");
                hc::mix(&mut batch, &scratch, gpu_w, scratch.r.all(), t).expect("hc::mix");
                batch.finish().expect("finish");
                let got = scratch.mixed.read_f32(0, t * n_embd);
                let tag = format!("hc_ffn L{il} T={t} {mode}");
                let ratio = check_close(&tag, &got, &ref_mixed, tol);
                worst[ci] = worst[ci].max(ratio);
            }
        }
        let tol_label = if ts.iter().all(|&t| t > 64) {
            "3e-3"
        } else {
            "2e-5"
        };
        for (ci, (mode, _)) in contexts.iter().enumerate() {
            println!(
                "hc_ffn L{il} [{mode}]: worst ratio {:.4} of {tol_label}",
                worst[ci]
            );
        }
    }
}

#[test]
fn hc_mix_matches_the_cpu_batched() {
    check_hc_mix_batched(&[8, 9, 64]);
}

#[test]
#[ignore = "long: run with --release -- --ignored --nocapture"]
fn hc_mix_matches_the_cpu_batched_2048() {
    check_hc_mix_batched(&[2048]);
}

fn run_gdn_chunk_schedule(
    c: &Context,
    gw: &qwen4_engine::metal::qwen4::weights::ResGdn,
    cfg: &qwen4_engine::qwen4::Config,
    init_gpu_s: &[f32],
    init_hist: &[f32],
    x: &[f32],
    sched: &[usize],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let t: usize = sched.iter().sum();
    let scratch = Scratch::new(c, t.max(32), 64).expect("scratch");
    let state_buf = c.buffer(init_gpu_s.len() * 4).expect("state_buf");
    let hist_buf = c.buffer(init_hist.len() * 4).expect("hist_buf");
    state_buf.write_f32(0, init_gpu_s);
    hist_buf.write_f32(0, init_hist);
    let mut got_out = Vec::with_capacity(t * cfg.n_embd);
    let mut off = 0usize;
    for &ct in sched {
        scratch
            .mixed
            .write_f32(0, &x[off * cfg.n_embd..(off + ct) * cfg.n_embd]);
        let mut batch = c.batch().expect("batch");
        gdn::step(
            &mut batch,
            &scratch,
            gw,
            state_buf.all(),
            hist_buf.all(),
            ct,
        )
        .expect("gdn::step");
        batch.finish().expect("finish");
        got_out.extend_from_slice(&scratch.blk.read_f32(0, ct * cfg.n_embd));
        off += ct;
    }
    let got_s = gdn::transpose_state(
        &state_buf.read_f32(0, init_gpu_s.len()),
        cfg.lin_v_heads,
        cfg.lin_head_dim,
    );
    let got_hist = hist_buf.read_f32(0, init_hist.len());
    (got_out, got_s, got_hist)
}

fn check_gdn_chunks(ts: &[usize], check_split: bool) {
    let Some((c_off, m, w)) = q4k_weights() else {
        eprintln!("skipping: no Metal device or Q4K model");
        return;
    };
    let mut contexts: Vec<(&str, Arc<Context>)> = vec![("nax=off", c_off)];
    if let Some(c_on) = ctx_nax() {
        contexts.push(("nax=on", c_on));
    }
    let cfg = m.config();
    let max_t = ts.iter().copied().max().unwrap_or(1);

    for il in [0usize, 38] {
        let Mixer::Gdn(cw) = &m.layer(il).mixer else {
            panic!("layer {il} is not GDN");
        };
        let ResMixer::Gdn(gw) = &w.layers[il].mixer else {
            panic!("layer {il} is not GDN");
        };
        for seeded_state in [false, true] {
            let st_label = if seeded_state { "seeded" } else { "zero" };
            let mut init_st = cpu_gdn::GdnState::new(cfg);
            if seeded_state {
                let mut r = Rng::new(4100 + il as u64);
                init_st.s = r.fill(init_st.s.len(), 0.05);
                init_st.hist = r.fill(init_st.hist.len(), 0.5);
            }
            let init_gpu_s = gdn::transpose_state(&init_st.s, cfg.lin_v_heads, cfg.lin_head_dim);

            let (mut worst_out, mut worst_st, mut worst_hist) =
                ([0.0f32; 2], [0.0f32; 2], [0.0f32; 2]);
            for &t in ts {
                let x = seeded(5000 + (il as u64) * 1000 + t as u64, t * cfg.n_embd, 1.0);
                let mut cpu_st = init_st.clone();
                let mut cpu_out = vec![0.0f32; t * cfg.n_embd];
                for tok in 0..t {
                    let xt = &x[tok * cfg.n_embd..(tok + 1) * cfg.n_embd];
                    let dst = &mut cpu_out[tok * cfg.n_embd..(tok + 1) * cfg.n_embd];
                    cpu_gdn::step(m, pool(), cw, cfg, &mut cpu_st, xt, dst).expect("cpu gdn");
                }
                let schedules: Vec<Vec<usize>> = if check_split {
                    vec![vec![t], vec![t / 2, t - t / 2]]
                } else {
                    vec![vec![t]]
                };
                for (ci, (mode, c)) in contexts.iter().enumerate() {
                    for sched in &schedules {
                        let (got_out, got_s, got_hist) = run_gdn_chunk_schedule(
                            c,
                            gw,
                            cfg,
                            &init_gpu_s,
                            &init_st.hist,
                            &x,
                            sched,
                        );
                        let tag = format!("gdn L{il} {st_label} T={t} {sched:?} {mode}");
                        // At T > 32, Q8_0 projections (qkv/z/out) use mul_mm_q8_0 (FP16 operands).
                        let uses_f16_mm = sched.iter().any(|&ct| ct > 32);
                        let (out_tol, st_tol, hist_tol) = if uses_f16_mm {
                            (3e-3, 3e-3, 3e-3)
                        } else {
                            (5e-5, 5e-5, 1e-6)
                        };
                        worst_out[ci] = worst_out[ci].max(check_close(
                            &format!("{tag} out"),
                            &got_out,
                            &cpu_out,
                            out_tol,
                        ));
                        worst_st[ci] = worst_st[ci].max(check_close(
                            &format!("{tag} state"),
                            &got_s,
                            &cpu_st.s,
                            st_tol,
                        ));
                        worst_hist[ci] = worst_hist[ci].max(check_close(
                            &format!("{tag} hist"),
                            &got_hist,
                            &cpu_st.hist,
                            hist_tol,
                        ));
                    }
                }
            }
            for (ci, (mode, _)) in contexts.iter().enumerate() {
                println!(
                    "gdn chunk L{il} {st_label} (max_t={max_t}) [{mode}]: worst ratios out={:.4} state={:.4} hist={:.4}",
                    worst_out[ci], worst_st[ci], worst_hist[ci]
                );
            }
        }
    }
}

#[test]
fn gdn_chunk_matches_the_cpu() {
    check_gdn_chunks(&[3, 8, 9, 64], true);
}

#[test]
#[ignore = "long: run with --release -- --ignored --nocapture"]
fn gdn_chunk_2048() {
    check_gdn_chunks(&[2048], false);
}

struct AttnChunkRef {
    init_kv: KvF16,
    ref_kv: KvF16,
    x: Vec<f32>,
    cpu_out: Vec<f32>,
    n_dense: usize,
    cpu_scores: Vec<Vec<f32>>,
    cpu_sels: Vec<(BTreeSet<u32>, f32, f32)>,
}

fn build_attn_chunk_ref(
    m: &Model,
    cw: &AttnWeights,
    il: usize,
    pos0: usize,
    t: usize,
) -> AttnChunkRef {
    let cfg = m.config();
    let cap = pos0 + t;
    let host_pos3: Vec<[u32; 3]> = (0..cap)
        .map(|p| text_pos3(u32::try_from(p).expect("u32")))
        .collect();
    let rope = Rope::from_config(cfg, None);
    let init_kv = seeded_kv_f16(m, cw, pos0, 8200, 0.5, &host_pos3);
    let x = seeded(8500 + (il as u64) * 100 + pos0 as u64, t * cfg.n_embd, 1.0);
    let mut ref_kv = init_kv.clone();
    let mut cpu_out = vec![0.0f32; t * cfg.n_embd];
    for row in 0..t {
        let xt = &x[row * cfg.n_embd..(row + 1) * cfg.n_embd];
        let dst = &mut cpu_out[row * cfg.n_embd..(row + 1) * cfg.n_embd];
        cpu_attn::step_f16(m, pool(), cw, cfg, &rope, &mut ref_kv, &host_pos3, xt, dst)
            .expect("cpu attn::step_f16");
    }
    let k_blocks = cfg.idx_top_k / 4;
    let sparse_pos = (k_blocks + 1) * 4 - 1;
    let n_dense = if cap - 1 < sparse_pos {
        t
    } else {
        sparse_pos.saturating_sub(pos0)
    };
    let n_sparse = t - n_dense;
    let idx_q_rows = m.rows(&cw.idx_q).expect("idx_q");
    let q_norm = m.f32s(&cw.idx_q_norm).expect("idx_q_norm");
    let ref_block_keys = widen_f16(&ref_kv.block_k);
    let mut cpu_scores = Vec::with_capacity(n_sparse);
    let mut cpu_sels = Vec::with_capacity(n_sparse);
    for sp in 0..n_sparse {
        let row = n_dense + sp;
        let pos = pos0 + row;
        let xt = &x[row * cfg.n_embd..(row + 1) * cfg.n_embd];
        let qi_raw: Vec<f32> = (0..idx_q_rows.rows)
            .map(|r| idx_q_rows.dot(r, xt))
            .collect();
        let n_vis_blocks = (pos + 1) / 4;
        let scores = cpu_attn::block_scores(
            &qi_raw,
            &q_norm,
            &ref_block_keys,
            host_pos3[pos],
            n_vis_blocks,
            &rope,
            cfg.rms_eps,
        );
        let mut sorted = scores.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let sel: BTreeSet<u32> = cpu_attn::select_from_keys(
            &qi_raw,
            &q_norm,
            &ref_block_keys,
            &host_pos3,
            pos,
            &rope,
            cfg.rms_eps,
            cfg.idx_top_k,
        )
        .into_iter()
        .collect();
        cpu_scores.push(scores);
        cpu_sels.push((sel, sorted[k_blocks - 1], sorted[k_blocks]));
    }
    AttnChunkRef {
        init_kv,
        ref_kv,
        x,
        cpu_out,
        n_dense,
        cpu_scores,
        cpu_sels,
    }
}

fn check_chunk_sparse(
    tag: &str,
    scratch: &Scratch,
    r: &AttnChunkRef,
    pos0: usize,
    t: usize,
    n_blocks_after: usize,
) -> (f32, usize, Vec<bool>) {
    let n_sparse = t - r.n_dense;
    let mut ratio_score = 0.0f32;
    let mut max_sym_diff = 0usize;
    let mut flipped_rows = vec![false; t];
    if n_sparse == 0 {
        return (ratio_score, max_sym_diff, flipped_rows);
    }
    let gpu_scores = scratch.score.read_f32(0, n_sparse * n_blocks_after);
    let gpu_n_sel = scratch.n_sel.read_i32(0, n_sparse);
    let gpu_sel_all = scratch
        .sel_tokens
        .read_i32(0, n_sparse * scratch.sel_stride);
    for sp in 0..n_sparse {
        let n_vis_blocks = (pos0 + r.n_dense + sp + 1) / 4;
        let gs = &gpu_scores[sp * n_blocks_after..sp * n_blocks_after + n_vis_blocks];
        ratio_score = ratio_score.max(check_close(
            &format!("{tag} score sp={sp}"),
            gs,
            &r.cpu_scores[sp],
            4e-3,
        ));
        let ns = usize::try_from(gpu_n_sel[sp]).expect("n_sel");
        let gsel: BTreeSet<u32> = gpu_sel_all
            [sp * scratch.sel_stride..sp * scratch.sel_stride + ns]
            .iter()
            .map(|&v| u32::try_from(v).expect("tok"))
            .collect();
        let (ref csel, s512, s513) = r.cpu_sels[sp];
        let sym_diff = gsel.symmetric_difference(csel).count();
        max_sym_diff = max_sym_diff.max(sym_diff);
        if sym_diff > 0 {
            flipped_rows[r.n_dense + sp] = true;
        }
        let gap = s512 - s513;
        if gap > 4e-3 * s512.abs() {
            assert_eq!(
                gsel, *csel,
                "{tag} sp={sp}: selection differs (sym_diff={sym_diff}, gap={gap:.3e}, s512={s512:.3e})"
            );
        }
    }
    (ratio_score, max_sym_diff, flipped_rows)
}

#[expect(clippy::too_many_arguments, reason = "test helper")]
fn verify_attn_chunk_ctx(
    c: &Context,
    mode: &str,
    cfg: &qwen4_engine::qwen4::Config,
    gw: &qwen4_engine::metal::qwen4::weights::ResAttn,
    rope_args: &RopeArgs,
    r: &AttnChunkRef,
    il: usize,
    pos0: usize,
    t: usize,
) {
    let cap = pos0 + t;
    let kv_row = cfg.n_head_kv * cfg.head_dim;
    let di = cfg.idx_head_dim;
    let first_block = pos0 / 4;
    let n_blocks_after = cap / 4;

    let dev_pos3 = upload_text_pos3(c, cap);
    let cache = LayerCache::new(c, cap).expect("LayerCache");
    cache.upload(&r.init_kv);
    let scratch = Scratch::new(c, t.max(32), cap).expect("Scratch");
    scratch.mixed.write_f32(0, &r.x);
    let mut batch = c.batch().expect("batch");
    attn::step(
        &mut batch,
        &scratch,
        gw,
        &cache,
        dev_pos3.all(),
        rope_args,
        pos0,
        t,
    )
    .expect("attn::step");
    batch.finish().expect("finish");

    let tag = format!("attn chunk L{il} [{pos0}, {cap}) {mode}");
    let got_kv = cache.download(cap);
    let ratio_k = check_close(
        &format!("{tag} K"),
        &widen_f16(&got_kv.k[pos0 * kv_row..cap * kv_row]),
        &widen_f16(&r.ref_kv.k[pos0 * kv_row..cap * kv_row]),
        1e-3,
    );
    let ratio_v = check_close(
        &format!("{tag} V"),
        &widen_f16(&got_kv.v[pos0 * kv_row..cap * kv_row]),
        &widen_f16(&r.ref_kv.v[pos0 * kv_row..cap * kv_row]),
        1e-3,
    );
    let block_key_err = if n_blocks_after > first_block {
        check_close(
            &format!("{tag} block_k"),
            &widen_f16(&got_kv.block_k[first_block * di..n_blocks_after * di]),
            &widen_f16(&r.ref_kv.block_k[first_block * di..n_blocks_after * di]),
            1e-3,
        )
    } else {
        0.0
    };

    let (ratio_score, max_sym_diff, flipped_rows) =
        check_chunk_sparse(&tag, &scratch, r, pos0, t, n_blocks_after);
    let got_out = scratch.blk.read_f32(0, t * cfg.n_embd);
    let out_tol = if t > 8 { 4e-3 } else { 5e-4 };
    let mut ratio_out = 0.0f32;
    let mut n_flipped = 0usize;
    for (row, &flipped) in flipped_rows.iter().enumerate() {
        if flipped {
            n_flipped += 1;
            continue;
        }
        let span = row * cfg.n_embd..(row + 1) * cfg.n_embd;
        ratio_out = ratio_out.max(check_close(
            &format!("{tag} out row={row}"),
            &got_out[span.clone()],
            &r.cpu_out[span],
            out_tol,
        ));
    }
    println!(
        "{tag}: out={ratio_out:.4} ({out_tol:.1e}) K={ratio_k:.4} V={ratio_v:.4} bk={block_key_err:.4} (1e-3) score={ratio_score:.4} (4e-3) max_sym_diff={max_sym_diff} flipped={n_flipped}/{t}"
    );
}

fn check_attn_chunk(il: usize, pos0: usize, t: usize) {
    let Some((c_off, m, w)) = q4k_weights() else {
        eprintln!("skipping: no Metal device or Q4K model");
        return;
    };
    let mut contexts: Vec<(&str, Arc<Context>)> = vec![("nax=off", c_off)];
    if let Some(c_on) = ctx_nax() {
        contexts.push(("nax=on", c_on));
    }
    let cfg = m.config();
    let Mixer::Attn(cw) = &m.layer(il).mixer else {
        panic!("layer {il} is not attention");
    };
    let ResMixer::Attn(gw) = &w.layers[il].mixer else {
        panic!("layer {il} is not attention");
    };
    let rope = Rope::from_config(cfg, None);
    let rope_args = RopeArgs::from_rope(&rope);
    let r = build_attn_chunk_ref(m, cw, il, pos0, t);
    for (mode, c) in &contexts {
        verify_attn_chunk_ctx(c, mode, cfg, gw, &rope_args, &r, il, pos0, t);
    }
}

#[test]
fn attention_chunk_matches_the_cpu() {
    for il in [3usize, 39] {
        check_attn_chunk(il, 0, 128);
        check_attn_chunk(il, 1920, 256);
    }
}

#[test]
#[ignore = "long: run with --release -- --ignored --nocapture"]
fn attention_chunk_4096() {
    for il in [3usize, 39] {
        check_attn_chunk(il, 4096, 2048);
    }
}

/// CPU reference for `kernel_qwen4_moe_reduce` in isolation: reduces the GPU's
/// own `part` (`weights.len()` routed slots) + `sigmoid(sh_gate_logit) * sh_out`
/// into `blk` and folds `hc::combine` into `r_in`.
fn cpu_reduce_isolated(
    part: &[f32],
    weights: &[f32],
    sh_gate_logit: f32,
    sh_out: &[f32],
    r_in: &[f32],
    inj_w: &[f32],
) -> Vec<f32> {
    let n_slots = weights.len();
    let n_embd = sh_out.len();
    let sh_gate = 1.0f32 / (1.0f32 + (-sh_gate_logit).exp());
    let mut blk = vec![0.0f32; n_embd];
    for dim in 0..n_embd {
        let mut acc = 0.0f32;
        for slot in 0..n_slots {
            acc += weights[slot] * part[slot * n_embd + dim];
        }
        acc += sh_gate * sh_out[dim];
        blk[dim] = acc;
    }
    let mut r_out = r_in.to_vec();
    cpu_hc::combine(&mut r_out, &blk, inj_w);
    r_out
}

/// Checks routing for one row and returns `Some(slot_map)` when the selected
/// set matches (allowing internal ordering ties within `1e-5`), or `None` on
/// an allowed 8th/9th-boundary near-tie (`margin < 1e-5`).
fn match_moe_routing(tag: &str, gpu_sel: &[usize], reference: &MoeRef) -> Option<[usize; 8]> {
    let n_slots = reference.route.experts.len();
    let mut slot_map = [0usize; 8];
    if gpu_sel == reference.route.experts {
        for (slot, dst) in slot_map.iter_mut().enumerate() {
            *dst = slot;
        }
        return Some(slot_map);
    }
    let gpu_experts: BTreeSet<usize> = gpu_sel.iter().copied().collect();
    let ref_experts: BTreeSet<usize> = reference.route.experts.iter().copied().collect();
    if gpu_experts == ref_experts {
        for (gs, &exp) in gpu_sel.iter().enumerate() {
            let cs = reference
                .route
                .experts
                .iter()
                .position(|&ce| ce == exp)
                .expect("expert in cpu set");
            if cs != gs {
                let gap =
                    (reference.logits[exp] - reference.logits[reference.route.experts[gs]]).abs();
                assert!(
                    gap < 1e-5,
                    "{tag}: internal top-8 order mismatch with logit gap {gap:.3e}: \
                     gpu={gpu_sel:?} cpu={:?}",
                    reference.route.experts
                );
            }
            slot_map[gs] = cs;
        }
        return Some(slot_map);
    }
    let mut sorted = reference.logits.clone();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let margin = (sorted[n_slots - 1] - sorted[n_slots]).abs();
    assert!(
        margin < 1e-5,
        "{tag}: selected experts differ with 8th/9th margin {margin:.3e}: \
         gpu={gpu_sel:?} cpu={:?}",
        reference.route.experts
    );
    None
}

struct MoeChunkRef {
    x_in: Vec<f32>,
    r_in: Vec<f32>,
    injs: Vec<Vec<f32>>,
    refs: Vec<MoeRef>,
}

fn verify_moe_chunk_ctx(
    ctx: &Context,
    mode: &str,
    label: &str,
    model: &Model,
    weights: &Weights,
    il: usize,
    chunk_ref: &MoeChunkRef,
) {
    let cfg = model.config();
    let t = chunk_ref.refs.len();
    let n_slots = cfg.n_expert_used;
    let is_mm = t > 64;

    let scratch = Scratch::new(ctx, t, 256).expect("scratch");
    scratch.r.write_f32(0, &chunk_ref.r_in);
    let mut batch = ctx.batch().expect("batch hc");
    hc::mix(
        &mut batch,
        &scratch,
        &weights.layers[il].hc_ffn,
        scratch.r.all(),
        t,
    )
    .expect("hc::mix");
    batch.finish().expect("finish hc");

    scratch.mixed.write_f32(0, &chunk_ref.x_in);
    let mut batch = ctx.batch().expect("batch moe");
    moe::step(&mut batch, &scratch, &weights.layers[il].ffn, t).expect("moe::step");
    batch.finish().expect("finish moe");

    if is_mm {
        let counts = scratch.moe_counts.read_i32(0, cfg.n_expert);
        let total: usize = counts
            .iter()
            .map(|&v| usize::try_from(v).expect("non-negative count"))
            .sum();
        assert_eq!(
            total,
            n_slots * t,
            "{label} T={t} {mode}: moe_counts sum {total} != {}",
            n_slots * t
        );
    }

    let tag = format!("{label} T={t} {mode}");
    check_moe_chunk_outputs(&tag, model, &scratch, chunk_ref);
}

#[derive(Default)]
struct MoeAcc {
    mid_got: Vec<f32>,
    mid_ref: Vec<f32>,
    part_got: Vec<f32>,
    part_ref: Vec<f32>,
    sh_got: Vec<f32>,
    sh_ref: Vec<f32>,
    r_got: Vec<f32>,
    r_ref: Vec<f32>,
    iso_got: Vec<f32>,
    iso_ref: Vec<f32>,
}

impl MoeAcc {
    fn verify(&self, tag: &str, t: usize, worst_w: f32, worst_sh: f32, near_ties: usize) {
        let is_mm = t > 64;
        let shared_dense = t > 8;
        let mp_tol = if is_mm { 3e-3 } else { 2e-5 };
        let worst_mid = check_close(&format!("{tag} mid"), &self.mid_got, &self.mid_ref, mp_tol);
        let mut worst_part = check_close(
            &format!("{tag} part"),
            &self.part_got,
            &self.part_ref,
            mp_tol,
        );
        if shared_dense {
            let sh_tol = if t > 32 { 3e-3 } else { 2e-5 };
            worst_part = worst_part.max(check_close(
                &format!("{tag} sh_out"),
                &self.sh_got,
                &self.sh_ref,
                sh_tol,
            ));
        }
        let r_tol = if is_mm || t > 32 { 3e-3 } else { 2e-5 };
        let worst_r = check_close(&format!("{tag} R"), &self.r_got, &self.r_ref, r_tol);
        let worst_iso = if is_mm || t > 32 {
            check_close(
                &format!("{tag} R_isolated"),
                &self.iso_got,
                &self.iso_ref,
                2e-5,
            )
        } else {
            0.0
        };
        println!(
            "moe_chunk {tag}: w={worst_w:.2e} sh={worst_sh:.4} mid={worst_mid:.4} \
             part={worst_part:.4} ({mp_tol:.1e}) R={worst_r:.4} iso_R={worst_iso:.4} (2e-5) \
             near_ties={near_ties}/{t}"
        );
    }
}

fn check_moe_chunk_outputs(tag: &str, model: &Model, scratch: &Scratch, chunk_ref: &MoeChunkRef) {
    let cfg = model.config();
    let t = chunk_ref.refs.len();
    let n_slots = cfg.n_expert_used;
    let hc_dim = cfg.n_hc * cfg.n_embd;
    let is_mm = t > 64;
    let shared_dense = t > 8;
    let n_out = if shared_dense { n_slots } else { n_slots + 1 };

    let gpu_sel_all = scratch.selected.read_i32(0, t * n_slots);
    let gpu_weights_all = scratch.weights.read_f32(0, t * n_slots);
    let gpu_sh_gate_all = scratch.sh_gate_logit.read_f32(0, t);
    let gpu_mid_all = scratch.mid.read_f32(0, t * n_out * cfg.n_ff_exp);
    let gpu_part_all = scratch.part.read_f32(0, t * n_out * cfg.n_embd);
    let gpu_sh_out_all = if shared_dense {
        scratch.sh_out.read_f32(0, t * cfg.n_embd)
    } else {
        Vec::new()
    };
    let gpu_residual_all = scratch.r.read_f32(0, t * hc_dim);

    let ref_sh_gate_all: Vec<f32> = chunk_ref.refs.iter().map(|r| r.sh_gate_logit).collect();
    let worst_sh = check_close(
        &format!("{tag} sh_gate_logit"),
        &gpu_sh_gate_all,
        &ref_sh_gate_all,
        1e-5,
    );

    let mut worst_w = 0.0f32;
    let mut near_ties = 0usize;
    let mut acc = MoeAcc::default();
    let w_tol = if t > 8 { 3e-5 } else { 1e-6 };

    for row in 0..t {
        let row_tag = format!("{tag} row={row}");
        let reference = &chunk_ref.refs[row];
        let gpu_sel: Vec<usize> = gpu_sel_all[row * n_slots..(row + 1) * n_slots]
            .iter()
            .map(|&v| usize::try_from(v).expect("non-negative expert id"))
            .collect();
        let gpu_w = &gpu_weights_all[row * n_slots..(row + 1) * n_slots];
        let row_mid = &gpu_mid_all[row * n_out * cfg.n_ff_exp..(row + 1) * n_out * cfg.n_ff_exp];
        let row_part = &gpu_part_all[row * n_out * cfg.n_embd..(row + 1) * n_out * cfg.n_embd];
        let row_res = &gpu_residual_all[row * hc_dim..(row + 1) * hc_dim];

        if let Some(slot_map) = match_moe_routing(&row_tag, &gpu_sel, reference) {
            for (gs, &got_val) in gpu_w.iter().enumerate() {
                let diff = (got_val - reference.route.weights[slot_map[gs]]).abs();
                assert!(
                    diff <= w_tol,
                    "{row_tag}: router weight[{gs}] diff {diff:.3e} > {w_tol:.1e}"
                );
                worst_w = worst_w.max(diff);
            }
            for gs in 0..n_out {
                let cs = if gs < n_slots { slot_map[gs] } else { gs };
                acc.mid_got
                    .extend_from_slice(&row_mid[gs * cfg.n_ff_exp..(gs + 1) * cfg.n_ff_exp]);
                acc.mid_ref.extend_from_slice(&reference.mid[cs]);
                acc.part_got
                    .extend_from_slice(&row_part[gs * cfg.n_embd..(gs + 1) * cfg.n_embd]);
                acc.part_ref.extend_from_slice(&reference.part[cs]);
            }
            if shared_dense {
                acc.sh_got
                    .extend_from_slice(&gpu_sh_out_all[row * cfg.n_embd..(row + 1) * cfg.n_embd]);
                acc.sh_ref.extend_from_slice(&reference.part[n_slots]);
            }
            acc.r_got.extend_from_slice(row_res);
            acc.r_ref.extend_from_slice(&reference.r_out);
        } else {
            near_ties += 1;
        }

        if is_mm || t > 32 {
            let iso = cpu_reduce_isolated(
                row_part,
                gpu_w,
                gpu_sh_gate_all[row],
                &gpu_sh_out_all[row * cfg.n_embd..(row + 1) * cfg.n_embd],
                &chunk_ref.r_in[row * hc_dim..(row + 1) * hc_dim],
                &chunk_ref.injs[row],
            );
            acc.iso_got.extend_from_slice(row_res);
            acc.iso_ref.extend_from_slice(&iso);
        }
    }

    acc.verify(tag, t, worst_w, worst_sh, near_ties);
}

fn check_moe_chunk_layer(
    contexts: &[(&str, Arc<Context>)],
    label: &str,
    model: &Model,
    weights: &Weights,
    il: usize,
    ts: &[usize],
) {
    let cfg = model.config();
    let hc_dim = cfg.n_hc * cfg.n_embd;

    for &t in ts {
        let seed = 10100u64 + t as u64;
        let x_in = seeded(seed, t * cfg.n_embd, 1.0);
        let r_in = seeded(seed + 500, t * hc_dim, 1.0);

        let mut injs = Vec::with_capacity(t);
        let mut refs = Vec::with_capacity(t);
        let mut mixed_tmp = vec![0.0f32; cfg.n_embd];
        for row in 0..t {
            let r_row = &r_in[row * hc_dim..(row + 1) * hc_dim];
            let x_row = &x_in[row * cfg.n_embd..(row + 1) * cfg.n_embd];
            let mut inj = vec![0.0f32; cfg.n_hc];
            cpu_hc::mix(
                model,
                pool(),
                &model.layer(il).hc_ffn,
                r_row,
                &mut mixed_tmp,
                Some(&mut inj),
            )
            .expect("cpu hc_ffn mix");
            let row_ref = cpu_moe_reference(model, il, x_row, r_row, &inj);
            injs.push(inj);
            refs.push(row_ref);
        }

        let chunk_ref = MoeChunkRef {
            x_in,
            r_in,
            injs,
            refs,
        };
        for &(mode, ref ctx) in contexts {
            verify_moe_chunk_ctx(ctx, mode, label, model, weights, il, &chunk_ref);
        }
    }
}

fn run_moe_chunk_suite(ts: &[usize]) {
    let Some((c_off, m_q4, w_q4)) = q4k_weights() else {
        eprintln!("skipping: no Metal device or Q4K model");
        return;
    };
    let mut contexts: Vec<(&str, Arc<Context>)> = vec![("nax=off", Arc::clone(&c_off))];
    if let Some(c_on) = ctx_nax() {
        contexts.push(("nax=on", c_on));
    }

    check_moe_chunk_layer(&contexts, "Q4K L0", m_q4, w_q4, 0, ts);
    check_moe_chunk_layer(&contexts, "Q4K L39", m_q4, w_q4, 39, ts);

    if let Some(p8) = q8_path() {
        let m_q8 = shared_model(&p8);
        let w_q8 = Weights::load(&c_off, m_q8, 0).expect("load Q8 Metal weights");
        check_moe_chunk_layer(&contexts, "Q8 L0", m_q8, &w_q8, 0, ts);
    } else {
        println!("moe_chunk: Q8 GGUF absent, skipping Q8 L0");
    }
}

#[test]
fn moe_chunk_matches_the_cpu() {
    run_moe_chunk_suite(&[8, 9, 64, 65]);
}

#[test]
#[ignore = "long: run with --release -- --ignored --nocapture"]
fn moe_chunk_2048() {
    run_moe_chunk_suite(&[2048]);
}

#[test]
fn directional_steering_project_matches_cpu() {
    let Some(ctx) = ctx() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let n_layers = 40usize;
    let width = 2048usize;
    let mut rng = Rng::new(0x5157_3453_5445_4552);
    let mut dirs = rng.fill(n_layers * width, 1.0);
    // Unit-normalize each layer direction.
    for il in 0..n_layers {
        let row = &mut dirs[il * width..(il + 1) * width];
        let norm = row.iter().map(|&v| v * v).sum::<f32>().sqrt();
        for v in row {
            *v /= norm;
        }
    }
    let dirs_buf = ctx.buffer(dirs.len() * 4).expect("dirs_buf");
    dirs_buf.write_f32(0, &dirs);

    let mut worst_ratio = 0.0_f32;
    for &rows in &[1usize, 4, 16] {
        let x_init = rng.fill(rows * width, 3.0);
        let x_buf = ctx.buffer(x_init.len() * 4).expect("x_buf");
        for &il in &[0usize, 39] {
            let dir_row = &dirs[il * width..(il + 1) * width];
            for &scale in &[-1.5_f32, 0.5, 2.0] {
                let mut cpu = x_init.clone();
                qwen4_engine::qwen4::steering::project_rows(&mut cpu, dir_row, scale);

                x_buf.write_f32(0, &x_init);
                let mut batch = ctx.batch().expect("batch");
                qwen4_engine::metal::qwen4::graph::encode_steering_project(
                    &mut batch,
                    x_buf.all(),
                    dirs_buf.all(),
                    il,
                    rows,
                    scale,
                )
                .expect("encode_steering_project");
                batch.finish().expect("finish");

                let got = x_buf.read_f32(0, x_init.len());
                worst_ratio = worst_ratio.max(check_close(
                    &format!("steering rows={rows} il={il} scale={scale}"),
                    &got,
                    &cpu,
                    1e-5,
                ));
            }
        }
    }
    println!("directional_steering_project worst ratio: {worst_ratio:.6} (bound 1e-5)");
}

fn synthetic_q4k_matrix(seed: u64, cols: usize, rows: usize) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let nb = cols / 256;
    let mut state = seed;
    let mut next_u8 = || -> u8 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 56) as u8
    };
    let mut out = vec![0u8; rows * nb * 144];
    for r in 0..rows {
        for b in 0..nb {
            let blk = &mut out[(r * nb + b) * 144..(r * nb + b + 1) * 144];
            let d = qwen4_engine::quant::f16::from_f32(0.005 + f32::from(next_u8()) * 1e-4);
            let dmin = qwen4_engine::quant::f16::from_f32(0.004 + f32::from(next_u8()) * 1e-4);
            blk[0..2].copy_from_slice(&d.to_le_bytes());
            blk[2..4].copy_from_slice(&dmin.to_le_bytes());
            for byte in &mut blk[4..144] {
                *byte = next_u8();
            }
        }
    }
    out
}

fn synthetic_q6k_matrix(seed: u64, cols: usize, rows: usize) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let nb = cols / 256;
    let mut state = seed;
    let mut next_u8 = || -> u8 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 56) as u8
    };
    let mut out = vec![0u8; rows * nb * 210];
    for r in 0..rows {
        for b in 0..nb {
            let blk = &mut out[(r * nb + b) * 210..(r * nb + b + 1) * 210];
            for byte in &mut blk[0..208] {
                *byte = next_u8();
            }
            let d = qwen4_engine::quant::f16::from_f32(0.003 + f32::from(next_u8()) * 5e-5);
            blk[208..210].copy_from_slice(&d.to_le_bytes());
        }
    }
    out
}

#[test]
fn q4k_and_q6k_dense_gemv_match_cpu_across_t() {
    let Some(c) = ctx_nax().or_else(ctx) else {
        return;
    };
    for &ty in &[WType::Q4K, WType::Q6K] {
        for &(cols, rows, ts) in &[
            (4096usize, 256usize, &[1usize, 2, 3, 4][..]),
            (2048usize, 1024usize, &[1usize, 2, 3, 4, 6, 64][..]),
        ] {
            let raw = match ty {
                WType::Q4K => synthetic_q4k_matrix(0x4B00 + rows as u64, cols, rows),
                WType::Q6K => synthetic_q6k_matrix(0x6B00 + rows as u64, cols, rows),
                _ => unreachable!(),
            };
            let rb = ty.row_bytes(cols);
            let mut wbuf = c.buffer(raw.len()).expect("wbuf");
            wbuf.slice_mut(0, raw.len()).copy_from_slice(&raw);
            let w = qwen4_engine::metal::qwen4::weights::Res {
                buf: wbuf,
                ty,
                cols,
                rows,
            };
            for &t in ts {
                let x = seeded(0x1000 + t as u64, t * cols, 1.0);
                let xbuf = c.buffer(x.len() * 4).expect("xbuf");
                xbuf.write_f32(0, &x);
                let obuf = c.buffer(t * rows * 4).expect("obuf");
                let mut batch = c.batch().expect("batch");
                dense::gemv(&mut batch, obuf.all(), &w, xbuf.all(), t).expect("dense::gemv");
                batch.finish().expect("finish");
                let got = obuf.read_f32(0, t * rows);

                let mut cpu = vec![0.0f32; t * rows];
                for tok in 0..t {
                    let xt = &x[tok * cols..(tok + 1) * cols];
                    for r in 0..rows {
                        let row = &raw[r * rb..(r + 1) * rb];
                        cpu[tok * rows + r] = match ty {
                            WType::Q4K => qwen4_engine::quant::q4_k::dot_f64(row, xt),
                            WType::Q6K => qwen4_engine::quant::q6_k::dot_f64(row, xt),
                            _ => unreachable!(),
                        };
                    }
                }
                let tol = if t > 16 { 3e-3 } else { 3e-5 };
                check_close(&format!("{ty:?} {cols}x{rows} T={t}"), &got, &cpu, tol);
            }
        }
    }
}

#[test]
fn hc_mix_q4k_matches_cpu_across_t1_to_t4() {
    let Some(c) = ctx() else {
        return;
    };
    let n_embd = 2048usize;
    let n_hc = 4usize;
    let hc_dim = n_hc * n_embd;
    let n_rank = 256usize;
    let scratch = Scratch::new(&c, 4, 64).expect("scratch");

    let norm_w = seeded(0xC001, hc_dim, 1.0);
    let norm_buf = c.buffer(hc_dim * 4).expect("norm");
    norm_buf.write_f32(0, &norm_w);

    let down_raw = synthetic_q4k_matrix(0xC002, hc_dim, n_rank);
    let mut down_buf = c.buffer(down_raw.len()).expect("down");
    down_buf
        .slice_mut(0, down_raw.len())
        .copy_from_slice(&down_raw);

    let up_raw = synthetic_q4k_matrix(0xC003, n_rank, hc_dim);
    let mut up_buf = c.buffer(up_raw.len()).expect("up");
    up_buf.slice_mut(0, up_raw.len()).copy_from_slice(&up_raw);

    let rhc = qwen4_engine::metal::qwen4::weights::ResHc {
        norm: qwen4_engine::metal::qwen4::weights::Res {
            buf: norm_buf,
            ty: WType::F32,
            cols: hc_dim,
            rows: 1,
        },
        down: qwen4_engine::metal::qwen4::weights::Res {
            buf: down_buf,
            ty: WType::Q4K,
            cols: hc_dim,
            rows: n_rank,
        },
        up: qwen4_engine::metal::qwen4::weights::Res {
            buf: up_buf,
            ty: WType::Q4K,
            cols: n_rank,
            rows: hc_dim,
        },
        inject: None,
    };

    let down_rb = WType::Q4K.row_bytes(hc_dim);
    let up_rb = WType::Q4K.row_bytes(n_rank);
    for t in 1..=4usize {
        let r_in = seeded(0xC100 + t as u64, t * hc_dim, 1.0);
        let r_buf = c.buffer(r_in.len() * 4).expect("r");
        r_buf.write_f32(0, &r_in);

        let mut batch = c.batch().expect("batch");
        hc::mix(&mut batch, &scratch, &rhc, r_buf.all(), t).expect("hc::mix q4k");
        batch.finish().expect("finish");
        let got = scratch.mixed.read_f32(0, t * n_embd);

        let mut cpu = vec![0.0f32; t * n_embd];
        for tok in 0..t {
            let rr = &r_in[tok * hc_dim..(tok + 1) * hc_dim];
            let mut xn = vec![0.0f32; hc_dim];
            for s in 0..n_hc {
                let slice = &rr[s * n_embd..(s + 1) * n_embd];
                let ss: f32 = slice.iter().map(|v| v * v).sum();
                let inv = 1.0 / (ss / 2048.0_f32 + 1e-6).sqrt();
                for d in 0..n_embd {
                    xn[s * n_embd + d] = slice[d] * inv * norm_w[s * n_embd + d];
                }
            }
            let mut act = vec![0.0f32; n_rank];
            for k in 0..n_rank {
                let lo = qwen4_engine::quant::q4_k::dot_f64(
                    &down_raw[k * down_rb..(k + 1) * down_rb],
                    &xn,
                );
                let x = lo / 4.0_f32;
                act[k] = x / (1.0 + (-x).exp());
            }
            for d in 0..n_embd {
                let mut sum = 0.0f32;
                for s in 0..n_hc {
                    let row = s * n_embd + d;
                    let g = qwen4_engine::quant::q4_k::dot_f64(
                        &up_raw[row * up_rb..(row + 1) * up_rb],
                        &act,
                    );
                    let sig = 1.0 / (1.0 + (-g).exp());
                    sum += sig * xn[row];
                }
                cpu[tok * n_embd + d] = sum / 4.0_f32;
            }
        }
        check_close(&format!("hc::mix Q4K T={t}"), &got, &cpu, 3e-5);
    }
}

fn synthetic_q6k_ffn(c: &Context) -> qwen4_engine::metal::qwen4::weights::ResFfn {
    use qwen4_engine::metal::qwen4::weights::{Res, ResFfn};
    let (n_embd, n_ff, n_exp) = (2048usize, 512usize, 256usize);
    let make_f32 = |seed: u64, len: usize| {
        let vals = seeded(seed, len, 0.25);
        let buf = c.buffer(len * 4).expect("f32 buf");
        buf.write_f32(0, &vals);
        buf
    };
    let make_buf = |raw: &[u8]| {
        let mut buf = c.buffer(raw.len()).expect("buf");
        buf.slice_mut(0, raw.len()).copy_from_slice(raw);
        buf
    };
    let make_bank = |pat: &[u8], exp_bytes: usize| {
        let mut buf = c.buffer(n_exp * exp_bytes).expect("exp bank");
        let dst = buf.slice_mut(0, n_exp * exp_bytes);
        for e in 0..n_exp {
            let p = e % 4;
            dst[e * exp_bytes..(e + 1) * exp_bytes]
                .copy_from_slice(&pat[p * exp_bytes..(p + 1) * exp_bytes]);
        }
        buf
    };
    let gate_eb = WType::Q4K.row_bytes(n_embd) * n_ff;
    let down_eb = WType::Q6K.row_bytes(n_ff) * n_embd;
    ResFfn {
        router: Res {
            buf: make_f32(0xD001, n_exp * n_embd),
            ty: WType::F32,
            cols: n_embd,
            rows: n_exp,
        },
        shexp_gate_inp: Res {
            buf: make_f32(0xD002, n_embd),
            ty: WType::F32,
            cols: n_embd,
            rows: 1,
        },
        gate_shexp: Res {
            buf: make_buf(&synthetic_q4k_matrix(0xD003, n_embd, n_ff)),
            ty: WType::Q4K,
            cols: n_embd,
            rows: n_ff,
        },
        up_shexp: Res {
            buf: make_buf(&synthetic_q4k_matrix(0xD004, n_embd, n_ff)),
            ty: WType::Q4K,
            cols: n_embd,
            rows: n_ff,
        },
        down_shexp: Res {
            buf: make_buf(&synthetic_q6k_matrix(0xD005, n_ff, n_embd)),
            ty: WType::Q6K,
            cols: n_ff,
            rows: n_embd,
        },
        gate_exps: Res {
            buf: make_bank(&synthetic_q4k_matrix(0xD010, n_embd, n_ff * 4), gate_eb),
            ty: WType::Q4K,
            cols: n_embd,
            rows: n_exp * n_ff,
        },
        up_exps: Res {
            buf: make_bank(&synthetic_q4k_matrix(0xD020, n_embd, n_ff * 4), gate_eb),
            ty: WType::Q4K,
            cols: n_embd,
            rows: n_exp * n_ff,
        },
        down_exps: Res {
            buf: make_bank(&synthetic_q6k_matrix(0xD030, n_ff, n_embd * 4), down_eb),
            ty: WType::Q6K,
            cols: n_ff,
            rows: n_exp * n_embd,
        },
    }
}

#[test]
fn q6k_routed_moe_down_matches_cpu_t1_and_nax() {
    let Some(c) = ctx_nax().or_else(ctx) else {
        return;
    };
    let (n_embd, n_hc) = (2048usize, 4usize);
    let hc_dim = n_hc * n_embd;
    let ffn = synthetic_q6k_ffn(&c);

    // Compare T=1 (qwen4_row_dot Q6_K) against T=65 (Metal 4 NAX Q6_K) on the
    // exact same token row 0: both must produce matching residuals within FP16
    // operand tolerance.
    let x_one = seeded(0xD100, n_embd, 0.5);
    let r_one = seeded(0xD200, hc_dim, 0.5);
    let inj_one = seeded(0xD300, n_hc * 8 * n_hc, 0.05);

    let s1 = Scratch::new(&c, 1, 64).expect("s1");
    s1.mixed.write_f32(0, &x_one);
    s1.r.write_f32(0, &r_one);
    s1.inj.write_f32(0, &inj_one);
    let mut b1 = c.batch().expect("b1");
    moe::step(&mut b1, &s1, &ffn, 1).expect("moe T=1 Q6K");
    b1.finish().expect("f1");
    let got_t1 = s1.r.read_f32(0, hc_dim);

    let t_nax = 65usize;
    let s65 = Scratch::new(&c, t_nax, 128).expect("s65");
    let mut x_many = seeded(0xD400, t_nax * n_embd, 0.5);
    x_many[..n_embd].copy_from_slice(&x_one);
    let mut r_many = seeded(0xD500, t_nax * hc_dim, 0.5);
    r_many[..hc_dim].copy_from_slice(&r_one);
    let mut inj_many = seeded(0xD600, t_nax * inj_one.len(), 0.05);
    inj_many[..inj_one.len()].copy_from_slice(&inj_one);
    s65.mixed.write_f32(0, &x_many);
    s65.r.write_f32(0, &r_many);
    s65.inj.write_f32(0, &inj_many);
    let mut b65 = c.batch().expect("b65");
    moe::step(&mut b65, &s65, &ffn, t_nax).expect("moe T=65 Q6K NAX");
    b65.finish().expect("f65");
    let got_t65 = s65.r.read_f32(0, hc_dim);

    check_close("Q6K MoE T=65 NAX vs T=1", &got_t65, &got_t1, 3e-3);
}
