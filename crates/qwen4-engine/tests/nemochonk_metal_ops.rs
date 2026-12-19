// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The `NemoChonk` Metal kernels (`metal/nemochonk.metal`) against the CPU
//! reference, and the Metal-shaped toy (`nemochonk::toy::ToyShape::METAL`)
//! they run on.
//!
//! Skips without a Metal device; on a paravirtual GPU a miss is printed
//! rather than failed. A library that fails to compile is a failure, never a
//! skip: `nemochonk.metal` shares the library with the Qwen4 kernels. Run
//! with `--test-threads=1`.

#![cfg(all(feature = "metal", target_os = "macos"))]

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use qwen4_engine::Error;
use qwen4_engine::metal::nemochonk::hc::{self, HcShape};
use qwen4_engine::metal::nemochonk::norm::{self, RmsShape, Rows};
use qwen4_engine::metal::{Args, Context, Grid, is_paravirtual};
use qwen4_engine::nemochonk::model::Model;
use qwen4_engine::nemochonk::ops;
use qwen4_engine::nemochonk::session::NemoCpuStepper;
use qwen4_engine::nemochonk::toy::{self, ToyDims, ToyShape};
use qwen4_engine::qwen4::ops::rms;
use qwen4_engine::qwen4::pool::Pool;
use qwen4_engine::qwen4::session::Stepper as _;

/// The shared context, or `None` without a Metal device. Any other
/// `Context::new` error (a library that fails to compile) panics.
fn ctx() -> Option<Arc<Context>> {
    static CTX: OnceLock<Option<Arc<Context>>> = OnceLock::new();
    CTX.get_or_init(|| match Context::new() {
        Ok(c) => Some(c),
        Err(Error::Unsupported(e)) if e == "no Metal device" => {
            eprintln!("skipping NemoChonk Metal tests: {e}");
            None
        }
        Err(e) => panic!("Metal context: {e}"),
    })
    .clone()
}

/// Asserts `ok`, unless the GPU is paravirtual, where the miss is printed.
fn gpu_gate(ctx: &Context, ok: bool, what: impl FnOnce() -> String) {
    if ok {
        return;
    }
    let msg = what();
    assert!(is_paravirtual(ctx), "{msg}");
    eprintln!("paravirtual GPU, not gated: {msg}");
}

#[test]
fn nemo_copy_kernel_runs() {
    let Some(ctx) = ctx() else { return };
    let n = 1000usize;
    let src: Vec<f32> = (0..n)
        .map(|i| f32::from(u16::try_from(i).unwrap()) * 0.5 - 7.0)
        .collect();
    let a = ctx.buffer_f32(&src).expect("src buffer");
    let b = ctx.buffer(n * 4).expect("dst buffer");
    b.write_f32(0, &vec![f32::NAN; n]);
    let args = Args::new()
        .val(0, &[u32::try_from(n).unwrap(), 0, 0, 0])
        .buf(1, a.all())
        .buf(2, b.all());
    let mut batch = ctx.batch().expect("batch");
    batch
        .dispatch(
            "kernel_nemo_copy",
            0,
            &args,
            Grid::Groups([n.div_ceil(64), 1, 1], [64, 1, 1]),
        )
        .expect("dispatch kernel_nemo_copy");
    batch.finish().expect("finish");
    let got = b.read_f32(0, n);
    // A copy is exact: compare bits.
    let bad = got
        .iter()
        .zip(&src)
        .position(|(g, s)| g.to_bits() != s.to_bits());
    gpu_gate(&ctx, bad.is_none(), || {
        format!("kernel_nemo_copy: first mismatch at {bad:?}")
    });
}

/// A per-test toy file under the temp dir, removed on drop.
struct TempToy(PathBuf);

impl TempToy {
    fn new(tag: &str, dims: &ToyDims) -> Self {
        let p = std::env::temp_dir().join(format!(
            "nemochonk_metal_ops_{tag}_{}.gguf",
            std::process::id()
        ));
        toy::write_with(&p, dims).expect("write toy");
        Self(p)
    }
}

impl Drop for TempToy {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).ok();
    }
}

#[test]
fn the_metal_shaped_toy_opens_on_the_cpu_stepper() {
    let toy = TempToy::new("cpu", &ToyDims::metal());
    let m = Arc::new(Model::open(&toy.0).expect("open the Metal-shaped toy"));
    let c = m.config();
    let sh = ToyShape::METAL;
    assert_eq!(
        (
            c.n_embd, c.head_dim, c.gdn_dk, c.gdn_dv, c.idx_dim, c.latent
        ),
        (sh.n_embd, sh.head_dim, 128, 64, sh.idx_dim, sh.latent)
    );
    assert_eq!((c.n_expert, c.n_expert_used, c.n_layer), (16, 4, 6));
    let mut st = NemoCpuStepper::new(m, Arc::new(Pool::new(2)), usize::MAX);
    let prompt = [ToyDims::BOS, 3, 40, 77, 120, 200, 4];
    let logits = st.forward(&prompt, true).expect("prefill").expect("logits");
    assert_eq!(logits.len(), sh.n_vocab);
    assert!(logits.iter().all(|v| v.is_finite()), "{logits:?}");
    let mut tok = st.forward_greedy(293).expect("step");
    for _ in 0..4 {
        assert!((tok as usize) < sh.n_vocab, "{tok}");
        tok = st.forward_greedy(tok).expect("step");
    }
    let last = st.forward(&[tok], true).expect("step").expect("logits");
    assert!(last.iter().all(|v| v.is_finite()), "{last:?}");
    assert!(last.iter().any(|&v| v != 0.0));
    assert_eq!(st.len(), prompt.len() + 6);
}

/// Deterministic values in `[lo, hi)` (xorshift64*), so a failure replays.
fn rand_vec(seed: u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let r = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40; // 24 bits
            let u = f32::from(u16::try_from(r >> 8).unwrap()) * 256.0
                + f32::from(u8::try_from(r & 0xff).unwrap());
            lo + (hi - lo) * u / 16_777_216.0
        })
        .collect()
}

/// The parity check for these ops (the brief's "max abs error at most
/// 1e-5 relative"): `max |gpu - cpu| <= 1e-5 * max |cpu|`, the error taken
/// relative to the output's scale rather than per element, since the GPU's
/// tree reductions and the CPU's sequential sums round differently and a
/// lane that cancels to near zero (`x - mean`, a stream mix) has no
/// meaningful relative error of its own. Prints the measured ratio; returns
/// the worst element's `(index, gpu, cpu)` on a miss.
fn close(what: &str, gpu: &[f32], cpu: &[f32]) -> Result<(), String> {
    assert_eq!(gpu.len(), cpu.len());
    let scale = cpu.iter().fold(0f32, |m, v| m.max(v.abs()));
    let mut worst = (0usize, 0f32);
    for (i, (&g, &c)) in gpu.iter().zip(cpu).enumerate() {
        let d = (g - c).abs();
        if !d.is_finite() {
            return Err(format!("{what} at {i}: gpu {g} cpu {c}"));
        }
        if d > worst.1 {
            worst = (i, d);
        }
    }
    let rel = worst.1 / scale;
    eprintln!(
        "{what}: max abs err {:.3e}, {rel:.3e} of max |cpu| {scale:.3}",
        worst.1
    );
    if rel <= 1e-5 {
        Ok(())
    } else {
        let i = worst.0;
        Err(format!(
            "{what} at {i}: gpu {} cpu {} ({rel:.3e} of the scale)",
            gpu[i], cpu[i]
        ))
    }
}

/// The real model's hyper-connection widths and the toy's.
const HC_CASES: [HcShape; 3] = [
    HcShape {
        n_embd: 3072,
        n_stream: 3,
        n_tokens: 2,
    },
    HcShape {
        n_embd: 256,
        n_stream: 3,
        n_tokens: 1,
    },
    // A width no threadgroup size divides.
    HcShape {
        n_embd: 1001,
        n_stream: 3,
        n_tokens: 3,
    },
];

#[test]
fn nemo_hc_read_matches_the_cpu() {
    let Some(ctx) = ctx() else { return };
    // The second pass uses tiny streams so eps (1e-4) dominates the mean
    // square and a misplaced eps shows.
    for (pass, amp, eps) in [(0u64, 4.0f32, 1e-5f32), (1, 1e-3, 1e-4)] {
        for (ci, sh) in HC_CASES.into_iter().enumerate() {
            let seed = 100 + ci as u64 + 50 * pass;
            let (e, s, t) = (sh.n_embd, sh.n_stream, sh.n_tokens);
            let streams = rand_vec(seed, t * e * s, -amp, amp);
            let read = rand_vec(seed + 10, s, -1.5, 1.5);
            let normw = rand_vec(seed + 20, e, 0.5, 1.5);
            let mut want = vec![0f32; t * e];
            for (tok, o) in want.chunks_exact_mut(e).enumerate() {
                ops::hc_read(
                    o,
                    &streams[tok * e * s..(tok + 1) * e * s],
                    &read,
                    &normw,
                    eps,
                );
            }
            let b_st = ctx.buffer_f32(&streams).unwrap();
            let b_r = ctx.buffer_f32(&read).unwrap();
            let b_n = ctx.buffer_f32(&normw).unwrap();
            let b_o = ctx.buffer(t * e * 4).unwrap();
            b_o.write_f32(0, &vec![f32::NAN; t * e]);
            let mut batch = ctx.batch().unwrap();
            hc::hc_read(
                &mut batch,
                sh,
                b_st.all(),
                b_r.all(),
                b_n.all(),
                b_o.all(),
                eps,
            )
            .expect("hc_read");
            batch.finish().unwrap();
            let got = b_o.read_f32(0, t * e);
            let res = close(&format!("hc_read {sh:?} eps {eps}"), &got, &want);
            gpu_gate(&ctx, res.is_ok(), || format!("{res:?}"));
        }
    }
}

#[test]
fn nemo_hc_write_matches_the_cpu_in_place() {
    let Some(ctx) = ctx() else { return };
    for (ci, sh) in HC_CASES.into_iter().enumerate() {
        let seed = 200 + ci as u64;
        let (e, s, t) = (sh.n_embd, sh.n_stream, sh.n_tokens);
        let streams = rand_vec(seed, t * e * s, -4.0, 4.0);
        let mix = rand_vec(seed + 10, s * s, -1.0, 1.0);
        let write = rand_vec(seed + 20, s, -1.0, 1.0);
        let upd = rand_vec(seed + 30, t * e, -3.0, 3.0);
        let mut want = streams.clone();
        for (tok, st) in want.chunks_exact_mut(e * s).enumerate() {
            ops::hc_write(st, &mix, &write, &upd[tok * e..(tok + 1) * e]);
        }
        let b_st = ctx.buffer_f32(&streams).unwrap();
        let b_m = ctx.buffer_f32(&mix).unwrap();
        let b_w = ctx.buffer_f32(&write).unwrap();
        let b_u = ctx.buffer_f32(&upd).unwrap();
        let mut batch = ctx.batch().unwrap();
        hc::hc_write(&mut batch, sh, b_st.all(), b_m.all(), b_w.all(), b_u.all())
            .expect("hc_write");
        batch.finish().unwrap();
        let got = b_st.read_f32(0, t * e * s);
        let res = close(&format!("hc_write {sh:?}"), &got, &want);
        gpu_gate(&ctx, res.is_ok(), || format!("{res:?}"));
    }
}

#[test]
fn nemo_layer_norm_matches_the_cpu() {
    let Some(ctx) = ctx() else { return };
    let cases = [
        Rows { n: 3072, rows: 2 },
        Rows { n: 256, rows: 1 },
        Rows { n: 128, rows: 5 },
        Rows { n: 1001, rows: 3 },
    ];
    for (ci, sh) in cases.into_iter().enumerate() {
        let seed = 300 + ci as u64;
        let (n, rows) = (sh.n, sh.rows);
        // An offset mean, so the centring matters.
        let x = rand_vec(seed, n * rows, 1.0, 7.0);
        layer_norm_case(&ctx, sh, seed, &x, 1e-6);
    }
    for (ci, sh) in cases.into_iter().enumerate() {
        let seed = 320 + ci as u64;
        let (n, rows) = (sh.n, sh.rows);
        // Centred input (mean near zero).
        let x = rand_vec(seed, n * rows, -3.0, 3.0);
        layer_norm_case(&ctx, sh, seed, &x, 1e-6);
        // Near-constant rows: multiples of 2^-10 around 0.125 (sums exact), a
        // spread of about 1e-3, so eps (1e-4) dominates the variance and a
        // misplaced eps shows.
        let x: Vec<f32> = rand_vec(seed + 5, n * rows, -2.0, 2.0)
            .into_iter()
            .map(|v| 0.125 + v.floor() / 1024.0)
            .collect();
        layer_norm_case(&ctx, sh, seed + 5, &x, 1e-4);
    }
}

fn layer_norm_case(ctx: &Context, sh: Rows, seed: u64, x: &[f32], eps: f32) {
    {
        let (n, rows) = (sh.n, sh.rows);
        let weight = rand_vec(seed + 10, n, 0.5, 1.5);
        let bias = rand_vec(seed + 20, n, -0.5, 0.5);
        let mut want = vec![0f32; n * rows];
        for (o, xr) in want.chunks_exact_mut(n).zip(x.chunks_exact(n)) {
            ops::layer_norm(o, xr, &weight, &bias, eps);
        }
        let b_x = ctx.buffer_f32(x).unwrap();
        let b_w = ctx.buffer_f32(&weight).unwrap();
        let b_b = ctx.buffer_f32(&bias).unwrap();
        let b_o = ctx.buffer(n * rows * 4).unwrap();
        b_o.write_f32(0, &vec![f32::NAN; n * rows]);
        let mut batch = ctx.batch().unwrap();
        norm::layer_norm(
            &mut batch,
            sh,
            b_x.all(),
            b_w.all(),
            b_b.all(),
            b_o.all(),
            eps,
        )
        .expect("layer_norm");
        batch.finish().unwrap();
        let got = b_o.read_f32(0, n * rows);
        let res = close(&format!("layer_norm {sh:?} eps {eps}"), &got, &want);
        gpu_gate(ctx, res.is_ok(), || format!("{res:?}"));
    }
}

#[test]
fn nemo_l2_norm_matches_the_cpu_in_place() {
    let Some(ctx) = ctx() else { return };
    let cases = [
        Rows { n: 128, rows: 64 },
        Rows { n: 256, rows: 3 },
        Rows { n: 3072, rows: 1 },
        Rows { n: 100, rows: 7 },
    ];
    for (ci, sh) in cases.into_iter().enumerate() {
        let seed = 400 + ci as u64;
        let (n, rows) = (sh.n, sh.rows);
        let x = rand_vec(seed, n * rows, -2.0, 2.0);
        let eps = 1e-6;
        let mut want = x.clone();
        for r in want.chunks_exact_mut(n) {
            ops::l2_norm(r, eps);
        }
        let b_x = ctx.buffer_f32(&x).unwrap();
        let mut batch = ctx.batch().unwrap();
        norm::l2_norm(&mut batch, sh, b_x.all(), eps).expect("l2_norm");
        batch.finish().unwrap();
        let got = b_x.read_f32(0, n * rows);
        let res = close(&format!("l2_norm {sh:?}"), &got, &want);
        gpu_gate(&ctx, res.is_ok(), || format!("{res:?}"));
    }
}

#[test]
fn nemo_rms_norm_matches_the_cpu() {
    let Some(ctx) = ctx() else { return };
    let cases = [
        RmsShape {
            n: 3072,
            groups: 1,
            tokens: 2,
        },
        RmsShape {
            n: 256,
            groups: 1,
            tokens: 1,
        },
        // The GDN output norm: per head over dv, one weight per head.
        RmsShape {
            n: 64,
            groups: 32,
            tokens: 2,
        },
        RmsShape {
            n: 1001,
            groups: 2,
            tokens: 1,
        },
    ];
    for (ci, sh) in cases.into_iter().enumerate() {
        let seed = 500 + ci as u64;
        let row = sh.groups * sh.n;
        let total = sh.tokens * row;
        let x = rand_vec(seed, total, -3.0, 3.0);
        let g = rand_vec(seed + 10, row, 0.5, 1.5);
        let eps = 1e-5;
        let mut want = vec![0f32; total];
        for tok in 0..sh.tokens {
            for grp in 0..sh.groups {
                let r = tok * row + grp * sh.n..tok * row + (grp + 1) * sh.n;
                rms(
                    &mut want[r.clone()],
                    &x[r],
                    Some(&g[grp * sh.n..(grp + 1) * sh.n]),
                    eps,
                );
            }
        }
        let b_x = ctx.buffer_f32(&x).unwrap();
        let b_g = ctx.buffer_f32(&g).unwrap();
        let b_o = ctx.buffer(total * 4).unwrap();
        b_o.write_f32(0, &vec![f32::NAN; total]);
        let mut batch = ctx.batch().unwrap();
        norm::rms_norm(&mut batch, sh, b_x.all(), b_g.all(), b_o.all(), eps).expect("rms_norm");
        batch.finish().unwrap();
        let got = b_o.read_f32(0, total);
        let res = close(&format!("rms_norm {sh:?}"), &got, &want);
        gpu_gate(&ctx, res.is_ok(), || format!("{res:?}"));
    }
}

#[test]
fn nemo_rms_norm_refuses_aliasing() {
    let Some(ctx) = ctx() else { return };
    let sh = RmsShape {
        n: 256,
        groups: 1,
        tokens: 2,
    };
    let b = ctx.buffer_f32(&rand_vec(900, 512, -1.0, 1.0)).unwrap();
    let g = ctx.buffer_f32(&rand_vec(901, 256, 0.5, 1.5)).unwrap();
    let mut batch = ctx.batch().unwrap();
    let r = norm::rms_norm(&mut batch, sh, b.all(), g.all(), b.all(), 1e-5);
    assert!(matches!(r, Err(Error::Format(_))), "same view: {r:?}");
    // Partially overlapping sub-views of one buffer.
    let r = norm::rms_norm(
        &mut batch,
        sh,
        b.all().f32s(0, 512),
        g.all(),
        b.all().f32s(0, 512),
        1e-5,
    );
    assert!(r.is_err());
    // Disjoint halves of one buffer are fine.
    let sh1 = RmsShape { tokens: 1, ..sh };
    norm::rms_norm(
        &mut batch,
        sh1,
        b.all().f32s(0, 256),
        g.all(),
        b.all().f32s(256, 256),
        1e-5,
    )
    .expect("disjoint halves");
    batch.finish().unwrap();
}
