// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The Metal host ports of `metal::ops` against the CPU functions they
//! replace (`ops`, `v41`, `engram`): the same input on both sides, the
//! outputs compared value by value. Element-wise kernels must agree bit for
//! bit; reductions (norms, matvecs, the Engram gate) differ only by the
//! GPU's summation order, bounded relative to the row's magnitude.
//!
//! Skips without a Metal device or without ds4's kernel sources. The real
//! weight cases also need the V4.1 GGUF (`DS4_RUST_GGUF`, else
//! `~/.plank/ds41.gguf`).

#![cfg(all(feature = "metal", target_os = "macos"))]

use ds4_engine::engram;
use ds4_engine::metal::{Batch, Context, ops};
use ds4_engine::model::{Model, ggml};
use ds4_engine::ops as cpu;
use ds4_engine::v41::{self, Format, Weight};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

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

fn model() -> Option<&'static Model> {
    static MODEL: OnceLock<Option<Model>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            let path = match std::env::var_os("DS4_RUST_GGUF") {
                Some(p) => PathBuf::from(p),
                None => PathBuf::from(std::env::var_os("HOME")?).join(".plank/ds41.gguf"),
            };
            if !path.exists() {
                eprintln!("skipping real-weight cases: no GGUF");
                return None;
            }
            Some(Model::open(&path, 2 << 30).expect("open the GGUF"))
        })
        .as_ref()
}

/// Deterministic values in roughly [-scale, scale].
fn noise(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = f32::from(u16::try_from(s >> 48).expect("16 bits")) / 65535.0;
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

/// Bit-identical fraction, max absolute difference, and max difference
/// relative to the largest |reference| value.
#[derive(Debug)]
struct Diff {
    same: f64,
    max_abs: f32,
    rel: f32,
}

fn diff(gpu: &[f32], cpu: &[f32]) -> Diff {
    assert_eq!(gpu.len(), cpu.len());
    let same = gpu
        .iter()
        .zip(cpu)
        .filter(|(a, b)| a.to_bits() == b.to_bits())
        .count();
    let max_abs = gpu
        .iter()
        .zip(cpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let peak = cpu
        .iter()
        .map(|v| v.abs())
        .fold(0.0f32, f32::max)
        .max(1e-30);
    #[expect(clippy::cast_precision_loss, reason = "test statistics")]
    let same = same as f64 / gpu.len() as f64;
    Diff {
        same,
        max_abs,
        rel: max_abs / peak,
    }
}

fn run(gpu: &Context, f: impl FnOnce(&mut Batch<'_>) -> ds4_engine::Result<()>) {
    let mut b = gpu.batch().expect("batch");
    f(&mut b).expect("encode");
    b.finish().expect("finish");
}

#[test]
fn quantize_matches_cpu_bit_for_bit() {
    let Some(gpu) = ctx() else { return };
    for (i, format) in [
        Format::Bf16,
        Format::Fp8E8m0,
        Format::Fp4E8m0,
        Format::Fp4E4m3,
    ]
    .into_iter()
    .enumerate()
    {
        let width = 512;
        let rows = 3;
        let mut x = noise(width * rows, 11 + i as u64, 40.0);
        x[7] = 0.0;
        x[100] = 1e-9;
        let buf = gpu.buffer_f32(&x).expect("buffer");
        run(&gpu, |b| ops::quantize(b, buf.all(), width, rows, format));
        let got = buf.read_f32(0, width * rows);
        v41::quantize(&mut x, width, format);
        let d = diff(&got, &x);
        eprintln!("quantize {format:?}: {d:?}");
        assert!(
            d.same >= 1.0 && d.max_abs <= 0.0,
            "{format:?} differs: {d:?}"
        );
    }
    // The odd-length BF16 tail path of kernel_dsv41_bf16_linear.
    let mut x = noise(1027, 5, 3.0);
    let buf = gpu.buffer_f32(&x).expect("buffer");
    run(&gpu, |b| ops::bf16(b, buf.all(), 1027));
    v41::quantize(&mut x, 1027, Format::Bf16);
    assert_eq!(diff(&buf.read_f32(0, 1027), &x).same, 1.0);
}

#[test]
fn rms_norms_match_cpu() {
    let Some(gpu) = ctx() else { return };
    for &n in &[512usize, 1280, 5120, 20480] {
        let x = noise(n, n as u64, 2.0);
        let w = noise(n, 3 * n as u64, 1.5);
        let xb = gpu.buffer_f32(&x).expect("x");
        let wb = gpu.buffer_f32(&w).expect("w");
        let plain = gpu.buffer(n * 4).expect("out");
        let weighted = gpu.buffer(n * 4).expect("out");
        run(&gpu, |b| {
            ops::rms_norm_plain(b, plain.all(), xb.all(), n, 1, 1e-6)?;
            ops::rms_norm_weight(b, weighted.all(), xb.all(), wb.all(), n, 1e-6)?;
            Ok(())
        });
        let mut p = vec![0.0f32; n];
        cpu::rms_norm_no_weight(&mut p, &x, 1e-6);
        let mut q = vec![0.0f32; n];
        cpu::rms_norm_weight(&mut q, &x, &w, 1e-6);
        let dp = diff(&plain.read_f32(0, n), &p);
        let dq = diff(&weighted.read_f32(0, n), &q);
        eprintln!("rms norm n={n}: plain {dp:?} weighted {dq:?}");
        assert!(dp.rel < 1e-6 && dq.rel < 1e-6, "n={n}");
    }
}

/// `Q8_0` rows from deterministic noise: per block an f16 scale and 32 i8.
fn q8_0_rows(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let vals = noise(rows * cols, seed, 127.0);
    let scales = noise(rows * cols / 32, seed + 1, 0.01);
    let mut out = Vec::with_capacity(rows * cols / 32 * 34);
    for (blk, s) in vals.chunks(32).zip(&scales) {
        out.extend_from_slice(&f16_bits(*s).to_le_bytes());
        for v in blk {
            #[expect(clippy::cast_possible_truncation, reason = "values within i8")]
            out.push((v.round() as i8).cast_unsigned());
        }
    }
    out
}

/// The f16 nearest to `v` (round to nearest, normal range only).
fn f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = u16::try_from((b >> 16) & 0x8000).expect("sign");
    let exp = i32::try_from((b >> 23) & 0xff).expect("exp") - 127 + 15;
    if exp <= 0 {
        return sign;
    }
    let mant = (b & 0x7f_ffff) + 0x1000;
    let (exp, mant) = if mant & 0x80_0000 != 0 {
        (exp + 1, 0)
    } else {
        (exp, mant >> 13)
    };
    sign | u16::try_from(exp.min(30)).expect("exp") << 10 | u16::try_from(mant).expect("mant")
}

fn f16_rows(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    noise(rows * cols, seed, 0.05)
        .iter()
        .flat_map(|v| f16_bits(*v).to_le_bytes())
        .collect()
}

fn f32_rows(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    noise(rows * cols, seed, 0.05)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

/// Encodes one matvec on the GPU and the CPU and returns the comparison.
fn matvec_case(
    gpu: &Context,
    ty: u32,
    bytes: &[u8],
    in_dim: usize,
    out_dim: usize,
    x: &[f32],
) -> Diff {
    let wb = gpu.buffer_from(bytes).expect("weights");
    let xb = gpu.buffer_f32(x).expect("x");
    let ob = gpu.buffer(out_dim * 4).expect("out");
    run(gpu, |b| {
        ops::matmul(b, ob.all(), wb.all(), ty, in_dim, out_dim, xb.all())
    });
    let w = match ty {
        ggml::F32 => Weight::F32(bytes),
        ggml::F16 => Weight::F16(bytes),
        _ => Weight::Q8_0(bytes),
    };
    diff(&ob.read_f32(0, out_dim), &w.matvec(x, out_dim))
}

#[test]
fn matvecs_match_cpu_on_synthetic_weights() {
    let Some(gpu) = ctx() else { return };
    for &(ty, in_dim, out_dim) in &[
        (ggml::Q8_0, 5120usize, 1280usize),
        (ggml::Q8_0, 1280, 4096),
        (ggml::F16, 5120, 512),
        (ggml::F16, 20480, 24),
        (ggml::F32, 5120, 384),
        (ggml::F16, 16, 7),
    ] {
        let seed = (in_dim * 31 + out_dim) as u64;
        let bytes = match ty {
            ggml::Q8_0 => q8_0_rows(out_dim, in_dim, seed),
            ggml::F16 => f16_rows(out_dim, in_dim, seed),
            _ => f32_rows(out_dim, in_dim, seed),
        };
        let x = noise(in_dim, seed + 9, 1.0);
        let d = matvec_case(&gpu, ty, &bytes, in_dim, out_dim, &x);
        eprintln!("matvec type {ty} {in_dim}x{out_dim}: {d:?}");
        assert!(d.rel < 2e-5, "type {ty} {in_dim}x{out_dim}: {d:?}");
    }
}

#[test]
fn matvecs_match_cpu_on_real_weights() {
    let (Some(gpu), Some(m)) = (ctx(), model()) else {
        return;
    };
    let l = &m.layers[0];
    let x = noise(5120, 77, 1.0);
    for t in [&l.attn_q_a, &l.hc_attn_fn, &l.ffn_gate_inp, &l.attn_kv] {
        let in_dim = usize::try_from(t.dims[0]).expect("dim");
        let out_dim = usize::try_from(t.dims[1]).expect("dim");
        let x = if in_dim == 5120 {
            x.clone()
        } else {
            noise(in_dim, 78, 1.0)
        };
        let bytes = m.data(t).expect("weights");
        let d = matvec_case(&gpu, t.ggml_type, &bytes, in_dim, out_dim, &x);
        eprintln!("real {} ({}): {d:?}", t.name, t.ggml_type);
        assert!(d.rel < 2e-5, "{}: {d:?}", t.name);
    }
}

#[test]
fn hc_ops_match_cpu() {
    let Some(gpu) = ctx() else { return };
    let (n_hc, n_embd) = (4usize, 5120usize);
    let mix_hc = 2 * n_hc + n_hc * n_hc;
    let mix = noise(mix_hc, 1, 3.0);
    let scale = noise(3, 2, 1.0);
    let base = noise(mix_hc, 3, 0.5);
    let (mb, sb, bb) = (
        gpu.buffer_f32(&mix).expect("mix"),
        gpu.buffer_f32(&scale).expect("scale"),
        gpu.buffer_f32(&base).expect("base"),
    );
    let split = gpu.buffer(mix_hc * 4).expect("split");
    run(&gpu, |b| {
        ops::hc_split_sinkhorn(b, split.all(), mb.all(), sb.all(), bb.all(), n_hc, 20, 1e-6)
    });
    let cpu_split = cpu::hc_split_sinkhorn(&mix, &scale, &base, n_hc, 20, 1e-6);
    let got_split = split.read_f32(0, mix_hc);
    let d = diff(&got_split, &cpu_split);
    eprintln!("hc split sinkhorn: {d:?}");
    assert!(d.rel < 1e-5, "{d:?}");

    // Sum and expand from the GPU's own split, so only these kernels differ.
    let residual = noise(n_hc * n_embd, 4, 2.0);
    let block = noise(n_embd, 5, 2.0);
    let (rb, blk) = (
        gpu.buffer_f32(&residual).expect("r"),
        gpu.buffer_f32(&block).expect("b"),
    );
    let sum = gpu.buffer(n_embd * 4).expect("sum");
    let expanded = gpu.buffer(n_hc * n_embd * 4).expect("exp");
    run(&gpu, |b| {
        ops::hc_weighted_sum(b, sum.all(), rb.all(), split.all(), n_embd, n_hc, true)?;
        ops::hc_expand(
            b,
            expanded.all(),
            blk.all(),
            rb.all(),
            split.all(),
            n_embd,
            n_hc,
        )?;
        Ok(())
    });
    let mut s = vec![0.0f32; n_embd];
    cpu::hc_weighted_sum(&mut s, &residual, &got_split[..n_hc], n_embd);
    let mut e = vec![0.0f32; n_hc * n_embd];
    cpu::hc_post(
        &mut e,
        &block,
        &residual,
        &got_split[n_hc..2 * n_hc],
        &got_split[2 * n_hc..],
        n_embd,
    );
    let ds = diff(&sum.read_f32(0, n_embd), &s);
    let de = diff(&expanded.read_f32(0, n_hc * n_embd), &e);
    eprintln!("hc weighted sum: {ds:?}\nhc expand: {de:?}");
    assert!(ds.rel < 1e-6 && de.rel < 1e-6, "{ds:?} {de:?}");
}

#[test]
fn rope_matches_cpu() {
    let Some(gpu) = ctx() else { return };
    for &(width, heads, pos, compressed, inverse) in &[
        (512usize, 64usize, 0u32, false, false),
        (512, 64, 37, false, false),
        (512, 1, 4093, true, false),
        (128, 32, 1000, true, false),
        (512, 64, 777, true, true),
    ] {
        let mut x = noise(width * heads, u64::from(pos) + 3, 4.0);
        v41::quantize(&mut x, width, Format::Bf16);
        let buf = gpu.buffer_f32(&x).expect("x");
        run(&gpu, |b| {
            ops::rope(b, buf.all(), width, heads, pos, compressed, inverse)
        });
        let got = buf.read_f32(0, width * heads);
        v41::rope(&mut x, width, pos, compressed, inverse);
        let d = diff(&got, &x);
        // One BF16 step at most where precise::cos/sin and libm disagree.
        let steps = got
            .iter()
            .zip(&x)
            .map(|(a, b)| (i64::from(a.to_bits() >> 16) - i64::from(b.to_bits() >> 16)).abs())
            .max()
            .unwrap_or(0);
        eprintln!(
            "rope w={width} h={heads} pos={pos} c={compressed} inv={inverse}: {d:?}, max bf16 steps {steps}"
        );
        assert!(steps <= 1, "rope differs by {steps} BF16 steps");
    }
}

#[test]
fn pool2_and_engram_match_cpu() {
    let Some(gpu) = ctx() else { return };
    let width = 512;
    let kv0 = noise(width, 1, 2.0);
    let sc0 = noise(width, 2, 3.0);
    let kv1 = noise(width, 3, 2.0);
    let sc1 = noise(width, 4, 3.0);
    let (k0, s0, k1, s1) = (
        gpu.buffer_f32(&kv0).expect("b"),
        gpu.buffer_f32(&sc0).expect("b"),
        gpu.buffer_f32(&kv1).expect("b"),
        gpu.buffer_f32(&sc1).expect("b"),
    );
    let (pk, ps, out) = (
        gpu.buffer(width * 4).expect("b"),
        gpu.buffer(width * 4).expect("b"),
        gpu.buffer(width * 4).expect("b"),
    );
    run(&gpu, |b| {
        ops::pool2(
            b,
            out.all(),
            k0.all(),
            s0.all(),
            pk.all(),
            ps.all(),
            width,
            6,
        )?;
        ops::pool2(
            b,
            out.all(),
            k1.all(),
            s1.all(),
            pk.all(),
            ps.all(),
            width,
            7,
        )?;
        Ok(())
    });
    assert_eq!(pk.read_f32(0, width), kv0);
    let cpu: Vec<f32> = (0..width)
        .map(|i| {
            let peak = sc0[i].max(sc1[i]);
            let (ea, eb) = ((sc0[i] - peak).exp(), (sc1[i] - peak).exp());
            engram::bf16_round((kv0[i] * ea + kv1[i] * eb) / (ea + eb))
        })
        .collect();
    let d = diff(&out.read_f32(0, width), &cpu);
    eprintln!("pool2: {d:?}");
    // exp() under fast math may move the last bit before BF16 rounding.
    assert!(d.same > 0.99 && d.rel < 1e-2, "{d:?}");

    let n = 5120;
    let mut residual = noise(4 * n, 9, 1.0);
    v41::quantize(&mut residual, n, Format::Bf16);
    let kv = noise(5 * n, 10, 1.0);
    let qw = noise(4 * n, 11, 1.0);
    let kw = noise(4 * n, 12, 1.0);
    let (rb, kvb, qb, kb) = (
        gpu.buffer_f32(&residual).expect("b"),
        gpu.buffer_f32(&kv).expect("b"),
        gpu.buffer_f32(&qw).expect("b"),
        gpu.buffer_f32(&kw).expect("b"),
    );
    run(&gpu, |b| {
        ops::engram_add(b, rb.all(), kvb.all(), qb.all(), kb.all(), n, 1e-20)
    });
    engram::engram_add(&mut residual, &kv, &qw, &kw, n, 1e-20);
    let d = diff(&rb.read_f32(0, 4 * n), &residual);
    eprintln!("engram add: {d:?}");
    assert!(d.same > 0.99 && d.rel < 1e-2, "{d:?}");
}

#[test]
fn attention_heads_match_cpu_over_a_wrapped_ring() {
    let Some(gpu) = ctx() else { return };
    let (n_head, dim, cap) = (64, 512, 128);
    let scratch = ops::AttnScratch::new(&gpu, cap + 512, n_head).expect("scratch");
    let q = noise(n_head * dim, 21, 1.0);
    let ring = noise(cap * dim, 22, 1.0);
    let comp = noise(512 * dim, 23, 1.0);
    let sinks = noise(n_head, 24, 2.0);
    let (qb, rb, cb, sb) = (
        gpu.buffer_f32(&q).expect("b"),
        gpu.buffer_f32(&ring).expect("b"),
        gpu.buffer_f32(&comp).expect("b"),
        gpu.buffer_f32(&sinks).expect("b"),
    );
    let heads = gpu.buffer(n_head * dim * 4).expect("b");
    // (n_raw, raw_start, n_comp): a full wrapped ring with a padded and an
    // unpadded key count, a partial ring, and the most keys decode uses.
    for (n_raw, start, n_comp) in [(128, 37, 100), (128, 5, 32), (17, 0, 0), (128, 127, 512)] {
        run(&gpu, |b| {
            ops::attention_heads(
                b,
                &scratch,
                heads.all(),
                sb.all(),
                qb.all(),
                rb.all(),
                n_raw,
                cap,
                start,
                (n_comp > 0).then(|| (cb.f32s(0, n_comp * dim), n_comp)),
                n_head,
            )
        });
        let mut rows = Vec::with_capacity((n_raw + n_comp) * dim);
        for i in 0..n_raw {
            let slot = (start + i) % cap;
            rows.extend_from_slice(&ring[slot * dim..(slot + 1) * dim]);
        }
        rows.extend_from_slice(&comp[..n_comp * dim]);
        let cpu = v41::attention(&q, &rows, &sinks, dim);
        let d = diff(&heads.read_f32(0, n_head * dim), &cpu);
        eprintln!("attention {n_raw} raw from {start} + {n_comp}: {d:?}");
        assert!(d.rel < 1e-5, "{d:?}");
    }
}

#[test]
fn indexer_scores_and_gather_match_cpu() {
    let Some(gpu) = ctx() else { return };
    let n_rows = 300;
    let q = noise(32 * 128, 31, 1.0);
    let w = noise(32, 32, 1.0);
    let keys = noise(n_rows * 128, 33, 1.0);
    let (qb, wb, kb) = (
        gpu.buffer_f32(&q).expect("b"),
        gpu.buffer_f32(&w).expect("b"),
        gpu.buffer_f32(&keys).expect("b"),
    );
    let scores = gpu.buffer(n_rows * 4).expect("b");
    run(&gpu, |b| {
        ops::indexer_scores(
            b,
            scores.all(),
            qb.all(),
            wb.all(),
            kb.all(),
            n_rows,
            1.0 / 64.0,
        )
    });
    let cpu: Vec<f32> = (0..n_rows)
        .map(|r| {
            let k = &keys[r * 128..(r + 1) * 128];
            (0..32)
                .map(|h| {
                    let dot: f32 = q[h * 128..(h + 1) * 128]
                        .iter()
                        .zip(k)
                        .map(|(a, b)| a * b)
                        .sum();
                    (dot / 64.0).max(0.0) * w[h]
                })
                .sum()
        })
        .collect();
    let d = diff(&scores.read_f32(0, n_rows), &cpu);
    eprintln!("indexer scores: {d:?}");
    assert!(d.rel < 1e-5, "{d:?}");

    let source = noise(40 * 512, 34, 1.0);
    let ids = [7i32, 0, 39, 7, 21];
    let (src, idb) = (
        gpu.buffer_f32(&source).expect("b"),
        gpu.buffer(20).expect("b"),
    );
    idb.write_i32(0, &ids);
    let out = gpu.buffer(ids.len() * 512 * 4).expect("b");
    run(&gpu, |b| {
        ops::gather_rows(b, out.all(), src.all(), idb.all(), 40, ids.len())
    });
    let want: Vec<f32> = ids
        .iter()
        .flat_map(|&i| {
            let i = usize::try_from(i).expect("row");
            source[i * 512..(i + 1) * 512].to_vec()
        })
        .collect();
    assert_eq!(out.read_f32(0, ids.len() * 512), want);
}
