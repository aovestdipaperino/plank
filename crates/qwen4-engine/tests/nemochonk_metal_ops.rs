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
use qwen4_engine::metal::nemochonk::gdn as mgdn;
use qwen4_engine::metal::nemochonk::hc::{self, HcShape};
use qwen4_engine::metal::nemochonk::norm::{self, RmsShape, Rows};
use qwen4_engine::metal::{Args, Context, Grid, is_paravirtual};
use qwen4_engine::nemochonk::config::{Config, Ffn, Mixer};
use qwen4_engine::nemochonk::gdn as cgdn;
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
    close_tol(what, gpu, cpu, 1e-5)
}

/// [`close`] with the scale-relative bound `tol`:
/// `max |gpu - cpu| <= tol * max |cpu|`.
fn close_tol(what: &str, gpu: &[f32], cpu: &[f32], tol: f32) -> Result<(), String> {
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
    if rel <= tol {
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

/// The real model's GDN shape (`ssm.group_count` 24, `state_size` 128,
/// `inner_size` 1536 so dv 64, conv 4, three Householder sub-steps).
fn gdn_cfg(heads: usize, decay_min: f32) -> Config {
    Config {
        n_embd: 3072,
        n_layer: 1,
        n_vocab: 4,
        n_ctx: 64,
        n_head: 1,
        head_dim: 128,
        n_stream: 3,
        rms_eps: 1e-5,
        ln_eps: 1e-6,
        idx_heads: 1,
        idx_dim: 128,
        idx_top_k: 4,
        gdn_heads: heads,
        gdn_dk: 128,
        gdn_dv: 64,
        gdn_conv: 4,
        householder: 3,
        n_expert: 1,
        n_expert_used: 1,
        expert_scale: 1.0,
        latent: 4,
        relu_clamp: 16.0,
        decay_min,
        mixers: vec![Mixer::Gdn],
        ffns: vec![Ffn::None],
    }
}

/// One GDN parity case: `t` tokens through the CPU `gdn::mix` one token at
/// a time, and through Metal `gdn::mix` in calls of `splits` tokens.
#[derive(Debug, Clone, Copy)]
struct GdnCase {
    seed: u64,
    heads: usize,
    t: usize,
    splits: &'static [usize],
    /// Amplitude of the v channels of `qkv` (small: the output's mean
    /// square falls below `rms_eps`, so the scan's scale shows).
    v_amp: f32,
    /// `ssm_a` range (negative: a decay below 1).
    a_lo: f32,
    a_hi: f32,
    decay_min: f32,
    /// Start from a random state and conv history rather than zeros.
    warm: bool,
}

/// Runs `case`; `Err` describes the first miss at the 1e-4 tolerance.
fn gdn_case(ctx: &Context, case: GdnCase) -> Result<(), String> {
    assert_eq!(case.splits.iter().sum::<usize>(), case.t);
    let cfg = gdn_cfg(case.heads, case.decay_min);
    let (nh, dk, dv, nr) = (cfg.gdn_heads, cfg.gdn_dk, cfg.gdn_dv, cfg.householder);
    let (nc, taps, t) = (cfg.gdn_channels(), cfg.gdn_conv, case.t);
    let seed = case.seed;
    // q and k channels in [-2, 2), v channels in [-v_amp, v_amp).
    let mut qkv = rand_vec(seed, t * nc, -2.0, 2.0);
    let v_off = nh * dk * (1 + nr);
    let vs = rand_vec(seed + 1, t * nc, -case.v_amp, case.v_amp);
    for tok in 0..t {
        qkv[tok * nc + v_off..(tok + 1) * nc]
            .copy_from_slice(&vs[tok * nc + v_off..(tok + 1) * nc]);
    }
    let beta = rand_vec(seed + 2, t * nr * nh, -3.0, 3.0);
    let alpha = rand_vec(seed + 3, t * nh, -2.0, 2.0);
    let gate = rand_vec(seed + 4, t * nh * dv, -3.0, 3.0);
    let conv_wt = rand_vec(seed + 5, nc * taps, -0.6, 0.6);
    let ssm_a = rand_vec(seed + 6, nh, case.a_lo, case.a_hi);
    let dt_b = rand_vec(seed + 7, nh, -1.0, 1.0);
    let normw = rand_vec(seed + 8, nh * dv, 0.5, 1.5);
    let mut cst = cgdn::GdnState::new(&cfg);
    if case.warm {
        cst.s = rand_vec(seed + 9, cst.s.len(), -0.2, 0.2);
        cst.conv = rand_vec(seed + 10, cst.conv.len(), -2.0, 2.0);
    }
    let (s0, conv0) = (cst.s.clone(), cst.conv.clone());

    let mut want = Vec::with_capacity(t * nh * dv);
    for tok in 0..t {
        want.extend(cgdn::mix(
            &cfg,
            &mut cst,
            &cgdn::Proj {
                qkv: &qkv[tok * nc..(tok + 1) * nc],
                beta: &beta[tok * nr * nh..(tok + 1) * nr * nh],
                alpha: &alpha[tok * nh..(tok + 1) * nh],
                gate: &gate[tok * nh * dv..(tok + 1) * nh * dv],
            },
            &cgdn::MixW {
                conv: &conv_wt,
                a: &ssm_a,
                dt_b: &dt_b,
                norm: &normw,
            },
        ));
    }

    let buf = |v: &[f32]| ctx.buffer_f32(v).unwrap();
    let (b_qkv, b_beta, b_alpha, b_gate) = (buf(&qkv), buf(&beta), buf(&alpha), buf(&gate));
    let (b_cw, b_a, b_dt, b_n) = (buf(&conv_wt), buf(&ssm_a), buf(&dt_b), buf(&normw));
    let (b_s, b_conv) = (buf(&s0), buf(&conv0));
    let b_out = ctx.buffer(t * nh * dv * 4).unwrap();
    b_out.write_f32(0, &vec![f32::NAN; t * nh * dv]);
    let w = mgdn::MixW {
        conv: b_cw.all(),
        a: b_a.all(),
        dt_b: b_dt.all(),
        norm: b_n.all(),
    };
    let st = mgdn::State {
        s: b_s.all(),
        conv: b_conv.all(),
    };
    let mut batch = ctx.batch().unwrap();
    let mut tok0 = 0;
    for &n in case.splits {
        let proj = mgdn::Proj {
            qkv: b_qkv.all().f32s(tok0 * nc, n * nc),
            beta: b_beta.all().f32s(tok0 * nr * nh, n * nr * nh),
            alpha: b_alpha.all().f32s(tok0 * nh, n * nh),
            gate: b_gate.all().f32s(tok0 * nh * dv, n * nh * dv),
        };
        let out = b_out.all().f32s(tok0 * nh * dv, n * nh * dv);
        mgdn::mix(&mut batch, &cfg, &w, &st, &proj, out, n).expect("gdn mix");
        tok0 += n;
    }
    batch.finish().unwrap();

    let tag = format!("gdn {case:?}");
    close_tol(
        &format!("{tag} out"),
        &b_out.read_f32(0, t * nh * dv),
        &want,
        1e-4,
    )?;
    close_tol(
        &format!("{tag} state"),
        &b_s.read_f32(0, cst.s.len()),
        &cst.s,
        1e-4,
    )?;
    // The history is the raw rows, copied: exact.
    let got_conv = b_conv.read_f32(0, cst.conv.len());
    if got_conv != cst.conv {
        return Err(format!("{tag}: conv history differs"));
    }
    Ok(())
}

const GDN_BASE: GdnCase = GdnCase {
    seed: 700,
    heads: 24,
    t: 1,
    splits: &[1],
    v_amp: 2.0,
    a_lo: -3.0,
    a_hi: -0.05,
    decay_min: 0.0,
    warm: false,
};

#[test]
fn nemo_gdn_one_token_matches_the_cpu() {
    let Some(ctx) = ctx() else { return };
    let res = gdn_case(&ctx, GDN_BASE);
    gpu_gate(&ctx, res.is_ok(), || res.unwrap_err());
}

#[test]
fn nemo_gdn_seven_tokens_match_the_cpu_token_by_token() {
    let Some(ctx) = ctx() else { return };
    let seven = GdnCase { t: 7, ..GDN_BASE };
    let cases = [
        // Seven single-token calls (decode).
        GdnCase {
            splits: &[1; 7],
            ..seven
        },
        // One seven-token scan (prefill).
        GdnCase {
            seed: 710,
            splits: &[7],
            ..seven
        },
        // 3 + 4 from a warm state and history: the carry between calls.
        GdnCase {
            seed: 720,
            splits: &[3, 4],
            warm: true,
            ..seven
        },
        // A decay floor that clamps (g down to about -24, floored at -0.5).
        GdnCase {
            seed: 730,
            splits: &[7],
            a_lo: -8.0,
            a_hi: -2.0,
            decay_min: -0.5,
            warm: true,
            ..seven
        },
        // Tiny values: the mean square sits below rms_eps, so the output is
        // nearly linear in the scan's 1/sqrt(128).
        GdnCase {
            seed: 740,
            splits: &[2, 5],
            v_amp: 1e-3,
            ..seven
        },
        // Fewer heads, one odd split.
        GdnCase {
            seed: 750,
            heads: 5,
            splits: &[1, 6],
            warm: true,
            ..seven
        },
    ];
    for case in cases {
        let res = gdn_case(&ctx, case);
        gpu_gate(&ctx, res.is_ok(), || res.unwrap_err());
    }
}

#[test]
fn nemo_gdn_refuses_bad_shapes_and_overlap() {
    let Some(ctx) = ctx() else { return };
    let cfg = gdn_cfg(2, 0.0);
    let (heads, dv, chans) = (cfg.gdn_heads, cfg.gdn_dv, cfg.gdn_channels());
    let big = ctx.buffer(1 << 20).unwrap();
    let v = |first: usize, n: usize| big.all().f32s(first, n);
    let w = mgdn::MixW {
        conv: v(0, chans * 4),
        a: v(0, heads),
        dt_b: v(0, heads),
        norm: v(0, heads * dv),
    };
    let st = mgdn::State {
        s: v(20_000, heads * dv * 128),
        conv: v(40_000, 3 * chans),
    };
    let proj = mgdn::Proj {
        qkv: v(60_000, chans),
        beta: v(70_000, 3 * heads),
        alpha: v(70_100, heads),
        gate: v(70_200, heads * dv),
    };
    let mut batch = ctx.batch().unwrap();
    // out on top of qkv.
    assert!(mgdn::mix(&mut batch, &cfg, &w, &st, &proj, v(60_000, heads * dv), 1).is_err());
    // dk other than 128.
    let mut bad = cfg.clone();
    bad.gdn_dk = 64;
    assert!(mgdn::mix(&mut batch, &bad, &w, &st, &proj, v(80_000, heads * dv), 1).is_err());
    // A qkv view too short for two tokens.
    assert!(
        mgdn::mix(
            &mut batch,
            &cfg,
            &w,
            &st,
            &proj,
            v(80_000, 2 * heads * dv),
            2
        )
        .is_err()
    );
    batch.finish().unwrap();
}

/// The checks a view alone fails: `qkv` short with everything else sized,
/// `qkv` or the state off the 16-byte grid, and two views written in place
/// sharing bytes. Each refusal names its view.
#[test]
fn nemo_gdn_refuses_a_short_misaligned_or_shared_view() {
    let Some(ctx) = ctx() else { return };
    let cfg = gdn_cfg(2, 0.0);
    let (heads, dv, chans) = (cfg.gdn_heads, cfg.gdn_dv, cfg.gdn_channels());
    let big = ctx.buffer(1 << 20).unwrap();
    let v = |first: usize, n: usize| big.all().f32s(first, n);
    let w = mgdn::MixW {
        conv: v(0, chans * 4),
        a: v(0, heads),
        dt_b: v(0, heads),
        norm: v(0, heads * dv),
    };
    let st = mgdn::State {
        s: v(20_000, heads * dv * 128),
        conv: v(40_000, 3 * chans),
    };
    let proj = mgdn::Proj {
        qkv: v(60_000, chans),
        beta: v(70_000, 3 * heads),
        alpha: v(70_100, heads),
        gate: v(70_200, heads * dv),
    };
    let mut batch = ctx.batch().unwrap();
    // Only qkv short: every other view holds two tokens.
    let two = mgdn::Proj {
        qkv: v(60_000, chans),
        beta: v(70_000, 2 * 3 * heads),
        alpha: v(70_100, 2 * heads),
        gate: v(70_200, 2 * heads * dv),
    };
    let refused = |r: qwen4_engine::Result<()>, what: &str| match r {
        Err(Error::Format(m)) => assert!(m.contains(what), "{m}"),
        other => panic!("expected a {what} refusal, got {other:?}"),
    };
    refused(
        mgdn::mix(
            &mut batch,
            &cfg,
            &w,
            &st,
            &two,
            v(80_000, 2 * heads * dv),
            2,
        ),
        "qkv",
    );
    // A qkv view off the 16-byte grid.
    let skew = mgdn::Proj {
        qkv: v(60_001, chans),
        ..proj
    };
    refused(
        mgdn::mix(&mut batch, &cfg, &w, &st, &skew, v(80_000, heads * dv), 1),
        "aligned",
    );
    // A state view off the grid.
    let st_skew = mgdn::State {
        s: v(20_002, heads * dv * 128),
        ..st
    };
    refused(
        mgdn::mix(
            &mut batch,
            &cfg,
            &w,
            &st_skew,
            &proj,
            v(80_000, heads * dv),
            1,
        ),
        "aligned",
    );
    // Two views written in place on top of each other.
    let clash = mgdn::Proj {
        alpha: v(70_000, heads),
        ..proj
    };
    refused(
        mgdn::mix(&mut batch, &cfg, &w, &st, &clash, v(80_000, heads * dv), 1),
        "beta overlaps alpha",
    );
    let clash = mgdn::State {
        conv: v(60_000, 3 * chans),
        ..st
    };
    refused(
        mgdn::mix(
            &mut batch,
            &cfg,
            &w,
            &clash,
            &proj,
            v(80_000, heads * dv),
            1,
        ),
        "qkv overlaps conv state",
    );
    batch.finish().unwrap();
}

// --- attention ---------------------------------------------------------------

/// The real model's attention shape (16 query heads of 256 over one KV head)
/// with `n_head` heads.
fn attn_cfg(n_head: usize) -> Config {
    Config {
        n_head,
        head_dim: 256,
        mixers: vec![Mixer::Attn],
        ..gdn_cfg(1, 0.0)
    }
}

/// A non-contiguous, unsorted selection for the token at position `p`: a
/// pseudo-random subset of `0..p` (at most `max - 1` of them), then `p`, in
/// reverse order.
fn sel_for(p: usize, max: usize) -> Vec<usize> {
    let mut s: Vec<usize> = (0..p)
        .filter(|i| (i * 7 + p * 3) % 5 < 2)
        .take(max - 1)
        .collect();
    s.push(p);
    s.reverse();
    s
}

/// One attention parity case: `pos` tokens through one causal call (the
/// prefill), then `tail` tokens at `pos..` attending every position (`sel`
/// `None`) or a [`sel_for`] selection of at most `sel.0` positions in rows of
/// stride `sel.1`.
#[derive(Debug, Clone, Copy)]
struct AttnCase {
    seed: u64,
    n_head: usize,
    pos: usize,
    tail: usize,
    sel: Option<(usize, usize)>,
}

/// The tail's selections, and their rows (stride `case.sel.1`, garbage, a
/// valid but wrong position, past each count) and counts as the kernels
/// read them.
fn attn_sels(case: AttnCase) -> (Vec<Vec<usize>>, Vec<i32>, Vec<i32>) {
    let sels: Vec<Vec<usize>> = (case.pos..case.pos + case.tail)
        .map(|p| case.sel.map_or_else(Vec::new, |(max, _)| sel_for(p, max)))
        .collect();
    let stride = case.sel.map_or(1, |s| s.1);
    let mut rows = vec![0i32; case.tail * stride];
    let mut counts = vec![0i32; case.tail];
    for (i, s) in sels.iter().enumerate() {
        assert!(s.len() <= stride);
        for (j, slot) in rows[i * stride..(i + 1) * stride].iter_mut().enumerate() {
            *slot = i32::try_from(*s.get(j).unwrap_or(&0)).unwrap();
        }
        counts[i] = i32::try_from(s.len()).unwrap();
    }
    (sels, rows, counts)
}

/// The CPU over `k`/`v` for every token of `case`: causal for the prefill
/// rows, the case's selection (or every position) for the tail.
fn attn_cpu(case: AttnCase, sels: &[Vec<usize>], q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
    use qwen4_engine::nemochonk::attn as cattn;
    let (heads, hd) = (case.n_head, 256);
    let qd = heads * hd;
    let mut want = Vec::with_capacity((case.pos + case.tail) * qd);
    for p in 0..case.pos + case.tail {
        let qp = &q[p * qd..(p + 1) * qd];
        let (kp, vp) = (&k[..(p + 1) * hd], &v[..(p + 1) * hd]);
        want.extend(match p.checked_sub(case.pos) {
            Some(i) if case.sel.is_some() => cattn::attend_kept(qp, kp, vp, heads, hd, &sels[i]),
            _ => cattn::attend(qp, kp, vp, heads, hd),
        });
    }
    want
}

/// `got` against the CPU, the prefill rows at `tol(pos)` and the tail at
/// `tol(tail)` of the scale.
fn attn_compare(
    what: &str,
    case: AttnCase,
    got: &[f32],
    want: &[f32],
    tol: impl Fn(usize) -> f32,
) -> Result<(), String> {
    let split = case.pos * case.n_head * 256;
    if case.pos > 0 {
        close_tol(
            &format!("{what} prefill"),
            &got[..split],
            &want[..split],
            tol(case.pos),
        )?;
    }
    close_tol(
        &format!("{what} tail"),
        &got[split..],
        &want[split..],
        tol(case.tail),
    )
}

/// Runs `case` on `ctx`; `Err` describes the first miss. The cache must
/// hold the f16 rounding of K/V bit for bit; the output is checked against
/// the f32 CPU at 2e-3 of the scale (the f16 K/V's rounding), and against
/// the CPU over the f16-rounded K/V, which isolates the kernels, at 1e-4
/// for the decode tile (f32 queries and weights) and 2e-3 for `attn_mm`
/// (more than 8 tokens in one call), which rounds queries and softmax
/// weights to half.
fn attn_case(ctx: &Context, case: AttnCase) -> Result<(), String> {
    use qwen4_engine::metal::nemochonk::attn as mattn;
    use qwen4_engine::metal::nemochonk::cache::AttnCache;
    use qwen4_engine::quant::f16;

    let cfg = attn_cfg(case.n_head);
    let hd = cfg.head_dim;
    let qd = cfg.n_head * hd;
    let total = case.pos + case.tail;
    let q = rand_vec(case.seed, total * qd, -4.0, 4.0);
    let k = rand_vec(case.seed + 1, total * hd, -2.0, 2.0);
    let v = rand_vec(case.seed + 2, total * hd, -1.0, 1.0);

    let cache = AttnCache::new(ctx, total + 3, hd, cfg.idx_dim).unwrap();
    let scratch = mattn::Scratch::new(ctx, &cfg, 512).unwrap();
    let qb = ctx.buffer_f32(&q).unwrap();
    let kb = ctx.buffer_f32(&k).unwrap();
    let vb = ctx.buffer_f32(&v).unwrap();
    let ob = ctx.buffer(total * qd * 4).unwrap();
    ob.write_f32(0, &vec![f32::NAN; total * qd]);
    let (sels, rows, counts) = attn_sels(case);
    let sel_b = ctx.buffer(rows.len() * 4).unwrap();
    sel_b.write_i32(0, &rows);
    let n_b = ctx.buffer(counts.len() * 4).unwrap();
    n_b.write_i32(0, &counts);
    let sel = mattn::Sel {
        tokens: sel_b.all(),
        n: n_b.all(),
        stride: case.sel.map_or(1, |s| s.1),
    };

    let mut batch = ctx.batch().unwrap();
    for (p0, t, s) in [
        (0, case.pos, None),
        (case.pos, case.tail, case.sel.map(|_| &sel)),
    ] {
        if t == 0 {
            continue;
        }
        mattn::step(
            &mut batch,
            &cfg,
            &scratch,
            &cache,
            qb.f32s(p0 * qd, t * qd),
            kb.f32s(p0 * hd, t * hd),
            vb.f32s(p0 * hd, t * hd),
            s,
            ob.f32s(p0 * qd, t * qd),
            p0,
            t,
        )
        .map_err(|e| format!("step at {p0}: {e}"))?;
    }
    batch.finish().map_err(|e| e.to_string())?;

    for (name, buf, src) in [("k", &cache.k, &k), ("v", &cache.v, &v)] {
        let raw = buf.read_bytes(0, total * hd * 2);
        let bad = raw
            .as_chunks::<2>()
            .0
            .iter()
            .zip(src.iter())
            .position(|(c, x)| u16::from_le_bytes(*c) != f16::from_f32(*x));
        if let Some(i) = bad {
            return Err(format!("{name} cache row {} col {}", i / hd, i % hd));
        }
    }

    let got = ob.read_f32(0, total * qd);
    let what = format!("{case:?}");
    let want = attn_cpu(case, &sels, &q, &k, &v);
    attn_compare(&what, case, &got, &want, |_| 2e-3)?;
    let round = |x: &[f32]| x.iter().map(|y| f16::round_trip(*y)).collect::<Vec<_>>();
    let want = attn_cpu(case, &sels, &q, &round(&k), &round(&v));
    attn_compare(&format!("{what}, f16 K/V"), case, &got, &want, |t| {
        if t > 8 { 2e-3 } else { 1e-4 }
    })
}

const ATTN_CASES: [AttnCase; 9] = [
    // Decode at position 1, dense: one split, written directly.
    AttnCase {
        seed: 501,
        n_head: 16,
        pos: 1,
        tail: 1,
        sel: None,
    },
    // Position 1 attending itself only (one of two positions), stride 4.
    AttnCase {
        seed: 508,
        n_head: 16,
        pos: 1,
        tail: 1,
        sel: Some((1, 4)),
    },
    // A second dense attn_mm chunk at 300: the prefill below top_k.
    AttnCase {
        seed: 509,
        n_head: 16,
        pos: 300,
        tail: 12,
        sel: None,
    },
    // Position 5 (a five-token per-token prefill), three of six positions.
    AttnCase {
        seed: 502,
        n_head: 16,
        pos: 5,
        tail: 1,
        sel: Some((3, 8)),
    },
    // Position 300 after a 300-token attn_mm prefill, dense: ten splits and
    // the merge.
    AttnCase {
        seed: 503,
        n_head: 16,
        pos: 300,
        tail: 1,
        sel: None,
    },
    // Position 300, 64 of 301 positions in rows of 80: three splits.
    AttnCase {
        seed: 504,
        n_head: 16,
        pos: 300,
        tail: 1,
        sel: Some((64, 80)),
    },
    // Twelve tokens at 300 through attn_mm with a selection per token.
    AttnCase {
        seed: 505,
        n_head: 16,
        pos: 300,
        tail: 12,
        sel: Some((40, 48)),
    },
    // Three tokens at 5, per-token dispatches, selection.
    AttnCase {
        seed: 506,
        n_head: 16,
        pos: 5,
        tail: 3,
        sel: Some((4, 4)),
    },
    // The toy's two heads, one chunk.
    AttnCase {
        seed: 507,
        n_head: 2,
        pos: 40,
        tail: 2,
        sel: None,
    },
];

#[test]
fn nemo_attn_matches_the_cpu() {
    let Some(ctx) = ctx() else { return };
    for case in ATTN_CASES {
        let r = attn_case(&ctx, case);
        gpu_gate(&ctx, r.is_ok(), || r.unwrap_err());
    }
}

/// The same cases with the Metal 4 tensor API on where the device has it
/// (`Context::new` leaves it off), so the prefill and the selected tail run
/// `kernel_qwen4_attn_mm_nax` rather than the plain `attn_mm`.
#[test]
fn nemo_attn_matches_the_cpu_with_the_tensor_api() {
    use qwen4_engine::metal::{ContextOptions, TensorApi};
    if ctx().is_none() {
        return;
    }
    let ctx = Context::with_options(ContextOptions {
        tensor_api: TensorApi::Auto,
    })
    .expect("a context with the automatic tensor API");
    if !(ctx.tensor_api() && ctx.is_m5()) {
        eprintln!("skipped: no M5 tensor API on this device, attn_mm_nax is not used");
        return;
    }
    for case in [ATTN_CASES[2], ATTN_CASES[4], ATTN_CASES[6]] {
        let r = attn_case(&ctx, case);
        gpu_gate(&ctx, r.is_ok(), || r.unwrap_err());
    }
}

/// With one attended position every path reduces to `v * 1 * gate`, so the
/// output's bits are the f16 V row's exactly when `qwen4_sigmoid(GATE_OPEN)`
/// is exactly `1.0f`: the direct write (one split), the merge (two splits)
/// and `attn_mm` (ten tokens), all over 16 heads; `attn_mm_nax` too where
/// the device has the M5 tensor API.
#[test]
fn nemo_attn_open_gate_is_bitwise_one() {
    use qwen4_engine::metal::{ContextOptions, TensorApi};
    let Some(ctx) = ctx() else { return };
    open_gate_case(&ctx);
    let nax = Context::with_options(ContextOptions {
        tensor_api: TensorApi::Auto,
    })
    .expect("a context with the automatic tensor API");
    if nax.tensor_api() && nax.is_m5() {
        open_gate_case(&nax);
    }
}

fn open_gate_case(ctx: &Context) {
    use qwen4_engine::metal::nemochonk::attn as mattn;
    use qwen4_engine::metal::nemochonk::cache::AttnCache;
    use qwen4_engine::quant::f16;

    let cfg = attn_cfg(16);
    let hd = cfg.head_dim;
    let qd = cfg.n_head * hd;
    let toks = 10;
    let v = rand_vec(603, toks * hd, -1.0, 1.0);
    let cache = AttnCache::new(ctx, toks, hd, cfg.idx_dim).unwrap();
    let scratch = mattn::Scratch::new(ctx, &cfg, toks).unwrap();
    let qb = ctx
        .buffer_f32(&rand_vec(601, toks * qd, -4.0, 4.0))
        .unwrap();
    let kb = ctx
        .buffer_f32(&rand_vec(602, toks * hd, -2.0, 2.0))
        .unwrap();
    let vb = ctx.buffer_f32(&v).unwrap();
    // Every token attends position 0 only; rows of 64 give two splits.
    let stride = 64;
    let sel_b = ctx.buffer(toks * stride * 4).unwrap();
    sel_b.write_i32(0, &vec![0; toks * stride]);
    let n_b = ctx.buffer(toks * 4).unwrap();
    n_b.write_i32(0, &vec![1; toks]);
    let sel = mattn::Sel {
        tokens: sel_b.all(),
        n: n_b.all(),
        stride,
    };
    let direct = ctx.buffer(qd * 4).unwrap();
    let merged = ctx.buffer(qd * 4).unwrap();
    let mm = ctx.buffer(toks * qd * 4).unwrap();
    let mut batch = ctx.batch().unwrap();
    mattn::store_kv(&mut batch, &cache, kb.all(), vb.all(), 0, toks).unwrap();
    // Position 0 alone, dense: one key, one split.
    mattn::attend(
        &mut batch,
        &cfg,
        &scratch,
        &cache,
        qb.f32s(0, qd),
        None,
        direct.all(),
        0,
        1,
    )
    .unwrap();
    let one = mattn::Sel {
        tokens: sel_b.f32s(0, stride),
        n: n_b.f32s(0, 1),
        stride,
    };
    mattn::attend(
        &mut batch,
        &cfg,
        &scratch,
        &cache,
        qb.f32s(0, qd),
        Some(&one),
        merged.all(),
        0,
        1,
    )
    .unwrap();
    mattn::attend(
        &mut batch,
        &cfg,
        &scratch,
        &cache,
        qb.all(),
        Some(&sel),
        mm.all(),
        0,
        toks,
    )
    .unwrap();
    batch.finish().unwrap();

    assert!(
        scratch
            .gate()
            .read_f32(toks * qd)
            .iter()
            .all(|g| g.to_bits() == mattn::GATE_OPEN.to_bits())
    );
    let v0: Vec<u32> = v[..hd]
        .iter()
        .map(|x| f16::round_trip(*x).to_bits())
        .collect();
    for (what, got) in [
        ("direct", direct.read_f32(0, qd)),
        ("merged", merged.read_f32(0, qd)),
        ("attn_mm", mm.read_f32(0, toks * qd)),
    ] {
        rows_are_bitwise(ctx, what, &got, &v0);
    }
}

/// Every `row.len()`-wide row of `got` equals `row` bit for bit.
fn rows_are_bitwise(ctx: &Context, what: &str, got: &[f32], row: &[u32]) {
    let bad = got
        .iter()
        .enumerate()
        .position(|(i, g)| g.to_bits() != row[i % row.len()]);
    gpu_gate(ctx, bad.is_none(), || {
        let i = bad.unwrap();
        format!(
            "{what}: element {i} is {} not {}",
            got[i],
            f32::from_bits(row[i % row.len()])
        )
    });
}

#[test]
fn nemo_attn_cache_is_12288_bytes_per_token_on_the_real_layout() {
    use qwen4_engine::metal::nemochonk::cache::{AttnCache, KvCache};
    let mut cfg = attn_cfg(16);
    cfg.mixers = (0..40)
        .map(|i| {
            if [3, 7, 12, 17, 22, 27, 32, 36].contains(&i) {
                Mixer::Attn
            } else {
                Mixer::Gdn
            }
        })
        .collect();
    assert_eq!(KvCache::bytes_per_token(&cfg), 12_288);
    let Some(ctx) = ctx() else { return };
    let kv = KvCache::new(&ctx, &cfg, 64).unwrap();
    assert!(kv.layer(0).is_none() && kv.layer(40).is_none());
    let c: &AttnCache = kv.layer(3).expect("block 3 is attention");
    assert_eq!((c.cap(), c.head_dim(), c.idx_dim()), (64, 256, 128));
    assert_eq!(c.k.len(), 64 * 256 * 2);
    assert_eq!(c.idx_k.len(), 64 * 128 * 4);
}

#[test]
fn nemo_attn_refuses_bad_shapes_and_overlap() {
    use qwen4_engine::metal::nemochonk::attn as mattn;
    use qwen4_engine::metal::nemochonk::cache::AttnCache;
    let Some(ctx) = ctx() else { return };
    let cfg = attn_cfg(16);
    let qd = 16 * 256;
    let cache = AttnCache::new(&ctx, 8, 256, 128).unwrap();
    let scratch = mattn::Scratch::new(&ctx, &cfg, 4).unwrap();
    let big = ctx.buffer(1 << 20).unwrap();
    let v = |first: usize, n: usize| big.all().f32s(first, n);
    let mut batch = ctx.batch().unwrap();
    let attend = |b: &mut _, cfg: &Config, out, pos0, t| {
        mattn::attend(b, cfg, &scratch, &cache, v(0, 4 * qd), None, out, pos0, t)
    };
    // out on top of q.
    assert!(attend(&mut batch, &cfg, v(qd, qd), 0, 1).is_err());
    // Past the cache, past the scratch.
    assert!(attend(&mut batch, &cfg, v(5 * qd, 2 * qd), 7, 2).is_err());
    assert!(attend(&mut batch, &cfg, v(5 * qd, 5 * qd), 0, 5).is_err());
    // A head_dim or a head count the kernels do not hold.
    let mut bad = cfg.clone();
    bad.head_dim = 128;
    assert!(attend(&mut batch, &bad, v(5 * qd, qd), 0, 1).is_err());
    let mut bad = cfg.clone();
    bad.n_head = 17;
    assert!(mattn::Scratch::new(&ctx, &bad, 1).is_err());
    // A selection too short for two tokens.
    let sel = mattn::Sel {
        tokens: v(10 * qd, 8),
        n: v(10 * qd + 16, 2),
        stride: 8,
    };
    assert!(
        mattn::attend(
            &mut batch,
            &cfg,
            &scratch,
            &cache,
            v(0, 2 * qd),
            Some(&sel),
            v(5 * qd, 2 * qd),
            0,
            2
        )
        .is_err()
    );
    // K rows past the cache.
    assert!(mattn::store_kv(&mut batch, &cache, v(0, 512), v(512, 512), 7, 2).is_err());
    batch.finish().unwrap();
}
