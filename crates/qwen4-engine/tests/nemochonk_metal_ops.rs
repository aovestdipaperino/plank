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
use qwen4_engine::metal::{Args, Batch, Context, Grid, is_paravirtual};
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

/// Runs `f` in a batch of its own and ends the batch before returning its
/// result, so an assert on that result never panics with an encoder open
/// (Metal then aborts, hiding which check failed).
fn in_batch(
    ctx: &Context,
    f: impl FnOnce(&mut Batch<'_>) -> qwen4_engine::Result<()>,
) -> qwen4_engine::Result<()> {
    let mut batch = ctx.batch().unwrap();
    let r = f(&mut batch);
    batch.finish().unwrap();
    r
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
fn nemo_hc_read_pair_matches_the_cpu() {
    let Some(ctx) = ctx() else { return };
    let eps = 1e-6f32;
    for (ci, sh) in HC_CASES.into_iter().enumerate() {
        let seed = 250 + ci as u64;
        let (e, s, t) = (sh.n_embd, sh.n_stream, sh.n_tokens);
        let streams = rand_vec(seed, t * e * s, -4.0, 4.0);
        let read_a = rand_vec(seed + 1, s, -1.0, 1.0);
        let norm_a = rand_vec(seed + 2, e, 0.5, 2.0);
        let read_b = rand_vec(seed + 3, s, -1.0, 1.0);
        let norm_b = rand_vec(seed + 4, e, 0.5, 2.0);
        let mut want_a = vec![0.0f32; t * e];
        let mut want_b = vec![0.0f32; t * e];
        for tok in 0..t {
            let st = &streams[tok * e * s..(tok + 1) * e * s];
            ops::hc_read(
                &mut want_a[tok * e..(tok + 1) * e],
                st,
                &read_a,
                &norm_a,
                eps,
            );
            ops::hc_read(
                &mut want_b[tok * e..(tok + 1) * e],
                st,
                &read_b,
                &norm_b,
                eps,
            );
        }
        let buf_st = ctx.buffer_f32(&streams).unwrap();
        let buf_read_a = ctx.buffer_f32(&read_a).unwrap();
        let buf_norm_a = ctx.buffer_f32(&norm_a).unwrap();
        let buf_out_a = ctx.buffer(t * e * 4).unwrap();
        let buf_read_b = ctx.buffer_f32(&read_b).unwrap();
        let buf_norm_b = ctx.buffer_f32(&norm_b).unwrap();
        let buf_out_b = ctx.buffer(t * e * 4).unwrap();
        let mut batch = ctx.batch().unwrap();
        hc::hc_read_pair(
            &mut batch,
            sh,
            buf_st.all(),
            buf_read_a.all(),
            buf_norm_a.all(),
            buf_out_a.all(),
            buf_read_b.all(),
            buf_norm_b.all(),
            buf_out_b.all(),
            eps,
        )
        .expect("hc_read_pair");
        batch.finish().unwrap();
        let res_a = close(
            &format!("hc_read_pair[0] {sh:?}"),
            &buf_out_a.read_f32(0, t * e),
            &want_a,
        );
        let res_b = close(
            &format!("hc_read_pair[1] {sh:?}"),
            &buf_out_b.read_f32(0, t * e),
            &want_b,
        );
        gpu_gate(&ctx, res_a.is_ok() && res_b.is_ok(), || {
            format!("{res_a:?} / {res_b:?}")
        });
    }
}

#[test]
fn nemo_hc_write_read_matches_the_cpu() {
    let Some(ctx) = ctx() else { return };
    let eps = 1e-6f32;
    for (ci, sh) in HC_CASES.into_iter().enumerate() {
        let seed = 270 + ci as u64;
        let (e, s, t) = (sh.n_embd, sh.n_stream, sh.n_tokens);
        let streams = rand_vec(seed, t * e * s, -4.0, 4.0);
        let read_a = rand_vec(seed + 1, s, -1.0, 1.0);
        let norm_a = rand_vec(seed + 2, e, 0.5, 2.0);
        let mix = rand_vec(seed + 10, s * s, -1.0, 1.0);
        let write = rand_vec(seed + 11, s, -1.0, 1.0);
        let upd = rand_vec(seed + 12, t * e, -3.0, 3.0);
        let mut want_st = streams.clone();
        let mut want_out = vec![0.0f32; t * e];
        for tok in 0..t {
            let st = &mut want_st[tok * e * s..(tok + 1) * e * s];
            ops::hc_write(st, &mix, &write, &upd[tok * e..(tok + 1) * e]);
            ops::hc_read(
                &mut want_out[tok * e..(tok + 1) * e],
                st,
                &read_a,
                &norm_a,
                eps,
            );
        }
        let buf_st = ctx.buffer_f32(&streams).unwrap();
        let buf_mix = ctx.buffer_f32(&mix).unwrap();
        let buf_wr = ctx.buffer_f32(&write).unwrap();
        let buf_upd = ctx.buffer_f32(&upd).unwrap();
        let buf_read = ctx.buffer_f32(&read_a).unwrap();
        let buf_norm = ctx.buffer_f32(&norm_a).unwrap();
        let buf_out = ctx.buffer(t * e * 4).unwrap();
        let mut batch = ctx.batch().unwrap();
        hc::hc_write_read(
            &mut batch,
            sh,
            buf_st.all(),
            buf_mix.all(),
            buf_wr.all(),
            buf_upd.all(),
            buf_read.all(),
            buf_norm.all(),
            buf_out.all(),
            eps,
        )
        .expect("hc_write_read");
        batch.finish().unwrap();
        let res_st = close(
            &format!("hc_write_read st {sh:?}"),
            &buf_st.read_f32(0, t * e * s),
            &want_st,
        );
        let res_out = close(
            &format!("hc_write_read out {sh:?}"),
            &buf_out.read_f32(0, t * e),
            &want_out,
        );
        gpu_gate(&ctx, res_st.is_ok() && res_out.is_ok(), || {
            format!("{res_st:?} / {res_out:?}")
        });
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

#[expect(clippy::too_many_arguments, reason = "GDN reference step helper")]
fn run_gdn_ref_steps(
    ctx: &Context,
    cfg: &Config,
    w: &mgdn::MixW<'_>,
    s0: &[f32],
    c0: &[f32],
    qkv: &[f32],
    beta: &[f32],
    alpha: &[f32],
    gate: &[f32],
    t: usize,
) -> (Vec<f32>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let (heads, dv, steps, chans) = (
        cfg.gdn_heads,
        cfg.gdn_dv,
        cfg.householder,
        cfg.gdn_channels(),
    );
    let ref_s = ctx.buffer_f32(s0).unwrap();
    let ref_c = ctx.buffer_f32(c0).unwrap();
    let mut ref_snaps_s = Vec::new();
    let mut ref_snaps_c = Vec::new();
    let mut ref_out = Vec::new();
    for tok in 0..t {
        let b_q = ctx
            .buffer_f32(&qkv[tok * chans..(tok + 1) * chans])
            .unwrap();
        let b_b = ctx
            .buffer_f32(&beta[tok * steps * heads..(tok + 1) * steps * heads])
            .unwrap();
        let b_al = ctx
            .buffer_f32(&alpha[tok * heads..(tok + 1) * heads])
            .unwrap();
        let b_g = ctx
            .buffer_f32(&gate[tok * heads * dv..(tok + 1) * heads * dv])
            .unwrap();
        let b_o = ctx.buffer(heads * dv * 4).unwrap();
        in_batch(ctx, |b| {
            mgdn::mix(
                b,
                cfg,
                w,
                &mgdn::State {
                    s: ref_s.all(),
                    conv: ref_c.all(),
                },
                &mgdn::Proj {
                    qkv: b_q.all(),
                    beta: b_b.all(),
                    alpha: b_al.all(),
                    gate: b_g.all(),
                },
                b_o.all(),
                1,
            )
        })
        .expect("ref step");
        ref_out.extend(b_o.read_f32(0, heads * dv));
        ref_snaps_s.push(ref_s.read_f32(0, s0.len()));
        ref_snaps_c.push(ref_c.read_f32(0, c0.len()));
    }
    (ref_out, ref_snaps_s, ref_snaps_c)
}

/// `mgdn::mix_snap` over 4 tokens (`n_snaps = 3`) produces bit-exact output,
/// final state, and per-token snapshots (`snap0..snap2`) matching 4 single
/// `mgdn::mix` steps from the same initial state.
#[test]
fn nemo_gdn_mix_snap_matches_token_by_token() {
    let Some(ctx) = ctx() else { return };
    let cfg = gdn_cfg(4, 0.0);
    let (heads, dv, dk, steps, chans) = (
        cfg.gdn_heads,
        cfg.gdn_dv,
        cfg.gdn_dk,
        cfg.householder,
        cfg.gdn_channels(),
    );
    let t = 4usize;
    let seed = 910u64;
    let conv_w = rand_vec(seed, chans * cfg.gdn_conv, -0.4, 0.4);
    let a_w = rand_vec(seed + 1, heads, -2.0, -0.2);
    let dt_b = rand_vec(seed + 2, heads, -1.0, 1.0);
    let norm_w = rand_vec(seed + 3, heads * dv, 0.5, 1.5);
    let s0 = rand_vec(seed + 4, heads * dv * dk, -0.3, 0.3);
    let c0 = rand_vec(seed + 5, (cfg.gdn_conv - 1) * chans, -0.5, 0.5);
    let qkv = rand_vec(seed + 6, t * chans, -0.7, 0.7);
    let beta = rand_vec(seed + 7, t * steps * heads, -1.5, 1.5);
    let alpha = rand_vec(seed + 8, t * heads, -1.5, 1.5);
    let gate = rand_vec(seed + 9, t * heads * dv, -1.0, 1.0);

    let b_conv = ctx.buffer_f32(&conv_w).unwrap();
    let b_a = ctx.buffer_f32(&a_w).unwrap();
    let b_dt = ctx.buffer_f32(&dt_b).unwrap();
    let b_norm = ctx.buffer_f32(&norm_w).unwrap();
    let w = mgdn::MixW {
        conv: b_conv.all(),
        a: b_a.all(),
        dt_b: b_dt.all(),
        norm: b_norm.all(),
    };

    let (ref_out, ref_snaps_s, ref_snaps_c) =
        run_gdn_ref_steps(&ctx, &cfg, &w, &s0, &c0, &qkv, &beta, &alpha, &gate, t);

    let got_s = ctx.buffer_f32(&s0).unwrap();
    let got_c = ctx.buffer_f32(&c0).unwrap();
    let ss0 = ctx.buffer(s0.len() * 4).unwrap();
    let ss1 = ctx.buffer(s0.len() * 4).unwrap();
    let ss2 = ctx.buffer(s0.len() * 4).unwrap();
    let sc0 = ctx.buffer(c0.len() * 4).unwrap();
    let sc1 = ctx.buffer(c0.len() * 4).unwrap();
    let sc2 = ctx.buffer(c0.len() * 4).unwrap();
    let b_q = ctx.buffer_f32(&qkv).unwrap();
    let b_b = ctx.buffer_f32(&beta).unwrap();
    let b_al = ctx.buffer_f32(&alpha).unwrap();
    let b_g = ctx.buffer_f32(&gate).unwrap();
    let b_o = ctx.buffer(t * heads * dv * 4).unwrap();
    in_batch(&ctx, |b| {
        mgdn::mix_snap(
            b,
            &cfg,
            &w,
            &mgdn::State {
                s: got_s.all(),
                conv: got_c.all(),
            },
            &mgdn::Proj {
                qkv: b_q.all(),
                beta: b_b.all(),
                alpha: b_al.all(),
                gate: b_g.all(),
            },
            b_o.all(),
            t,
            &mgdn::Snap {
                s: [ss0.all(), ss1.all(), ss2.all()],
                conv: [sc0.all(), sc1.all(), sc2.all()],
                n_snaps: 3,
            },
        )
    })
    .expect("mix_snap");

    assert_eq!(b_o.read_f32(0, t * heads * dv), ref_out, "mix_snap out");
    assert_eq!(got_s.read_f32(0, s0.len()), ref_snaps_s[3], "final s");
    assert_eq!(got_c.read_f32(0, c0.len()), ref_snaps_c[3], "final conv");
    for (idx, (sb, cb)) in [(ss0, sc0), (ss1, sc1), (ss2, sc2)].into_iter().enumerate() {
        assert_eq!(sb.read_f32(0, s0.len()), ref_snaps_s[idx], "snap s[{idx}]");
        assert_eq!(cb.read_f32(0, c0.len()), ref_snaps_c[idx], "snap c[{idx}]");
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
    // out on top of qkv.
    let r = in_batch(&ctx, |b| {
        mgdn::mix(b, &cfg, &w, &st, &proj, v(60_000, heads * dv), 1)
    });
    assert!(r.is_err(), "out on qkv: {r:?}");
    // dk other than 128.
    let mut bad = cfg.clone();
    bad.gdn_dk = 64;
    let r = in_batch(&ctx, |b| {
        mgdn::mix(b, &bad, &w, &st, &proj, v(80_000, heads * dv), 1)
    });
    assert!(r.is_err(), "dk 64: {r:?}");
    // A qkv view too short for two tokens.
    let r = in_batch(&ctx, |b| {
        mgdn::mix(b, &cfg, &w, &st, &proj, v(80_000, 2 * heads * dv), 2)
    });
    assert!(r.is_err(), "short qkv: {r:?}");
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
    // Only qkv short: every other view holds two tokens.
    let two = mgdn::Proj {
        qkv: v(60_000, chans),
        beta: v(70_000, 2 * 3 * heads),
        alpha: v(70_100, 2 * heads),
        gate: v(70_200, 2 * heads * dv),
    };
    // Each refusal in its own batch, ended before the assert: a panic with
    // an encoder open aborts in Metal and hides which check failed.
    let refused =
        |f: &dyn Fn(&mut Batch<'_>) -> qwen4_engine::Result<()>, what: &str| match in_batch(
            &ctx,
            |b| f(b),
        ) {
            Err(Error::Format(m)) => assert!(m.contains(what), "{m}"),
            other => panic!("expected a {what} refusal, got {other:?}"),
        };
    refused(
        &|b| mgdn::mix(b, &cfg, &w, &st, &two, v(80_000, 2 * heads * dv), 2),
        "qkv",
    );
    // A qkv view off the 16-byte grid.
    let skew = mgdn::Proj {
        qkv: v(60_001, chans),
        ..proj
    };
    refused(
        &|b| mgdn::mix(b, &cfg, &w, &st, &skew, v(80_000, heads * dv), 1),
        "aligned",
    );
    // A state view off the grid.
    let st_skew = mgdn::State {
        s: v(20_002, heads * dv * 128),
        ..st
    };
    refused(
        &|b| mgdn::mix(b, &cfg, &w, &st_skew, &proj, v(80_000, heads * dv), 1),
        "aligned",
    );
    // Two views written in place on top of each other.
    let clash = mgdn::Proj {
        alpha: v(70_000, heads),
        ..proj
    };
    refused(
        &|b| mgdn::mix(b, &cfg, &w, &st, &clash, v(80_000, heads * dv), 1),
        "beta overlaps alpha",
    );
    let clash = mgdn::State {
        conv: v(60_000, 3 * chans),
        ..st
    };
    refused(
        &|b| mgdn::mix(b, &cfg, &w, &clash, &proj, v(80_000, heads * dv), 1),
        "qkv overlaps conv state",
    );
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
    // Each refusal in its own batch (`in_batch`).
    let attend = |cfg: &Config, out, pos0, t| {
        in_batch(&ctx, |b| {
            mattn::attend(b, cfg, &scratch, &cache, v(0, 4 * qd), None, out, pos0, t)
        })
    };
    let refused = |r: qwen4_engine::Result<()>, what: &str| {
        assert!(r.is_err(), "{what}: {r:?}");
    };
    refused(attend(&cfg, v(qd, qd), 0, 1), "out on q");
    refused(attend(&cfg, v(5 * qd, 2 * qd), 7, 2), "past the cache");
    refused(attend(&cfg, v(5 * qd, 5 * qd), 0, 5), "past the scratch");
    // A head_dim or a head count the kernels do not hold.
    let mut bad = cfg.clone();
    bad.head_dim = 128;
    refused(attend(&bad, v(5 * qd, qd), 0, 1), "head_dim 128");
    let mut bad = cfg.clone();
    bad.n_head = 17;
    assert!(mattn::Scratch::new(&ctx, &bad, 1).is_err());
    // A selection too short for two tokens.
    let sel = mattn::Sel {
        tokens: v(10 * qd, 8),
        n: v(10 * qd + 16, 2),
        stride: 8,
    };
    refused(
        in_batch(&ctx, |b| {
            mattn::attend(
                b,
                &cfg,
                &scratch,
                &cache,
                v(0, 2 * qd),
                Some(&sel),
                v(5 * qd, 2 * qd),
                0,
                2,
            )
        }),
        "short selection",
    );
    // K rows past the cache.
    refused(
        in_batch(&ctx, |b| {
            mattn::store_kv(b, &cache, v(0, 512), v(512, 512), 7, 2)
        }),
        "store past the cache",
    );
}

// --- lightning indexer -------------------------------------------------------

/// The real model's indexer widths (4 heads of 128) with `top_k`.
fn idx_cfg(heads: usize, top_k: usize) -> Config {
    Config {
        idx_heads: heads,
        idx_dim: 128,
        idx_top_k: top_k,
        mixers: vec![Mixer::Attn],
        ..gdn_cfg(1, 0.0)
    }
}

/// Values on a grid of `1/den` in `[lo, hi]`, so dot products and their
/// weighted sums are exact in f32 whatever the summation order: the GPU's
/// scores are then the CPU's bit for bit.
fn grid_vec(seed: u64, n: usize, lo: f32, hi: f32, den: f32) -> Vec<f32> {
    rand_vec(seed, n, lo * den, hi * den + 1.0)
        .into_iter()
        .map(|v| v.floor().min(hi * den) / den)
        .collect()
}

/// The selection rows and counts as the GPU wrote them, checked against the
/// attention contract.
fn read_sel(
    sel_b: &qwen4_engine::metal::Buffer,
    n_b: &qwen4_engine::metal::Buffer,
    t: usize,
    stride: usize,
    pos0: usize,
    cap: usize,
) -> Result<Vec<Vec<usize>>, String> {
    use qwen4_engine::metal::nemochonk::indexer as midx;
    let rows = sel_b.read_i32(0, t * stride);
    let n: Vec<u32> = n_b
        .read_i32(0, t)
        .into_iter()
        .map(|c| u32::try_from(c).unwrap_or(u32::MAX))
        .collect();
    midx::check_sel(&rows, &n, stride, pos0, cap).map_err(|e| e.to_string())?;
    Ok((0..t)
        .map(|tok| {
            rows[tok * stride..tok * stride + n[tok] as usize]
                .iter()
                .map(|&p| usize::try_from(p).unwrap())
                .collect()
        })
        .collect())
}

#[test]
fn nemo_idx_store_keys_matches_the_cpu_layer_norm() {
    use qwen4_engine::metal::nemochonk::cache::AttnCache;
    use qwen4_engine::metal::nemochonk::indexer as midx;
    let Some(ctx) = ctx() else { return };
    let cfg = idx_cfg(4, 2048);
    let (cap, pos0, t, d) = (16, 3, 5, 128);
    let cache = AttnCache::new(&ctx, cap, 256, d).unwrap();
    cache.idx_k.write_f32(0, &vec![f32::NAN; cap * d]);
    let ik = rand_vec(600, t * d, -3.0, 5.0);
    let nw = rand_vec(601, d, 0.5, 1.5);
    let nb = rand_vec(602, d, -0.5, 0.5);
    let (ikb, nwb, nbb) = (
        ctx.buffer_f32(&ik).unwrap(),
        ctx.buffer_f32(&nw).unwrap(),
        ctx.buffer_f32(&nb).unwrap(),
    );
    let r = in_batch(&ctx, |b| {
        midx::store_keys(b, &cfg, &cache, ikb.all(), nwb.all(), nbb.all(), pos0, t)
    });
    r.expect("store_keys");
    let got = cache.idx_k.read_f32(0, cap * d);
    let mut want = vec![0f32; t * d];
    for (o, x) in want.chunks_exact_mut(d).zip(ik.chunks_exact(d)) {
        ops::layer_norm(o, x, &nw, &nb, cfg.ln_eps);
    }
    let res = close("idx_k rows", &got[pos0 * d..(pos0 + t) * d], &want);
    gpu_gate(&ctx, res.is_ok(), || format!("{res:?}"));
    let untouched = got[..pos0 * d]
        .iter()
        .chain(&got[(pos0 + t) * d..])
        .all(|v| v.is_nan());
    assert!(
        untouched,
        "store_keys wrote outside rows {pos0}..{}",
        pos0 + t
    );
    // Rows past the cap, a width the kernel does not hold.
    let r = in_batch(&ctx, |b| {
        midx::store_keys(b, &cfg, &cache, ikb.all(), nwb.all(), nbb.all(), 12, t)
    });
    assert!(r.is_err(), "past the cap: {r:?}");
    let narrow = AttnCache::new(&ctx, cap, 256, 64).unwrap();
    let r = in_batch(&ctx, |b| {
        midx::store_keys(b, &cfg, &narrow, ikb.all(), nwb.all(), nbb.all(), 0, 1)
    });
    assert!(r.is_err(), "idx_dim 64: {r:?}");
}

#[test]
fn nemo_idx_weight_scale_is_the_cpus_bit_for_bit() {
    use qwen4_engine::metal::nemochonk::indexer as midx;
    use qwen4_engine::nemochonk::indexer as cidx;
    let Some(ctx) = ctx() else { return };
    let cfg = idx_cfg(4, 2048);
    let t = 7;
    let w = rand_vec(610, t * 4, -3.0, 3.0);
    let wb = ctx.buffer_f32(&w).unwrap();
    in_batch(&ctx, |b| midx::scale_weights(b, &cfg, wb.all(), t)).expect("scale");
    let s = cidx::weight_scale(&cfg);
    let got = wb.read_f32(0, t * 4);
    let bad = got
        .iter()
        .zip(&w)
        .position(|(g, x)| g.to_bits() != (x * s).to_bits());
    gpu_gate(&ctx, bad.is_none(), || {
        format!("weight scale: first miss at {bad:?}")
    });
}

/// The scores kernel against `indexer::scores` on random data at the real
/// widths, decode and prefill, at 1e-4 of the scale; every key past a
/// token's own position must score `-inf`.
#[test]
fn nemo_idx_scores_match_the_cpu() {
    use qwen4_engine::metal::nemochonk::cache::AttnCache;
    use qwen4_engine::metal::nemochonk::indexer as midx;
    use qwen4_engine::nemochonk::indexer as cidx;
    let Some(ctx) = ctx() else { return };
    let cfg = idx_cfg(4, 2048);
    let (h, d) = (cfg.idx_heads, cfg.idx_dim);
    let mut misses = Vec::new();
    for (ci, (pos0, t)) in [(0, 1), (300, 1), (0, 37), (1000, 13), (4999, 1)]
        .into_iter()
        .enumerate()
    {
        let seed = 620 + 10 * ci as u64;
        let n_rows = pos0 + t;
        let keys = rand_vec(seed, n_rows * d, -2.0, 2.0);
        let q = rand_vec(seed + 1, t * h * d, -1.0, 1.0);
        let w: Vec<f32> = rand_vec(seed + 2, t * h, -1.0, 1.0)
            .into_iter()
            .map(|x| x * cidx::weight_scale(&cfg))
            .collect();
        let cache = AttnCache::new(&ctx, n_rows + 5, 256, d).unwrap();
        cache.idx_k.write_f32(0, &keys);
        let (qb, wb) = (ctx.buffer_f32(&q).unwrap(), ctx.buffer_f32(&w).unwrap());
        let out = ctx.buffer(t * n_rows * 4).unwrap();
        out.write_f32(0, &vec![f32::NAN; t * n_rows]);
        in_batch(&ctx, |b| {
            midx::scores(b, &cfg, &cache, qb.all(), wb.all(), out.all(), pos0, t)
        })
        .expect("scores");
        let got = out.read_f32(0, t * n_rows);
        for tok in 0..t {
            let vis = pos0 + tok + 1;
            let want = cidx::scores(
                &q[tok * h * d..(tok + 1) * h * d],
                &keys[..vis * d],
                &w[tok * h..(tok + 1) * h],
                h,
                d,
            );
            let row = &got[tok * n_rows..(tok + 1) * n_rows];
            if let Err(e) = close_tol(
                &format!("scores pos0 {pos0} t {t} tok {tok}"),
                &row[..vis],
                &want,
                1e-4,
            ) {
                misses.push(e);
            }
            if let Some(j) = row[vis..].iter().position(|v| *v != f32::NEG_INFINITY) {
                misses.push(format!(
                    "tok {tok}: key {} past the position not -inf",
                    vis + j
                ));
            }
        }
    }
    gpu_gate(&ctx, misses.is_empty(), || misses.join("\n"));
}

/// Runs `kernel_nemo_idx_topk` (through `midx::top_k`) on `scores`
/// (`[t][n_rows]`, written as given) and returns each row's selection.
fn topk_gpu(
    ctx: &Context,
    scores: &[f32],
    n_rows: usize,
    pos0: usize,
    t: usize,
    k: usize,
) -> Result<Vec<Vec<usize>>, String> {
    use qwen4_engine::metal::nemochonk::attn::Sel;
    use qwen4_engine::metal::nemochonk::indexer as midx;
    let sb = ctx.buffer_f32(scores).unwrap();
    let sel_b = ctx.buffer(t * k * 4).unwrap();
    sel_b.write_i32(0, &vec![-7; t * k]);
    let n_b = ctx.buffer(t * 4).unwrap();
    n_b.write_i32(0, &vec![-1; t]);
    let sel = Sel {
        tokens: sel_b.all(),
        n: n_b.all(),
        stride: k,
    };
    in_batch(ctx, |b| {
        midx::top_k(b, sb.all(), &sel, n_rows, n_rows, pos0, t, k)
    })
    .map_err(|e| e.to_string())?;
    read_sel(&sel_b, &n_b, t, k, pos0, n_rows)
}

/// Each row of `scores` against `indexer::select_scores` over the same
/// bits; `Err` names the first row that differs.
fn topk_case(
    ctx: &Context,
    what: &str,
    scores: &[f32],
    n_rows: usize,
    pos0: usize,
    t: usize,
    k: usize,
) -> Result<(), String> {
    use qwen4_engine::nemochonk::indexer as cidx;
    let got = topk_gpu(ctx, scores, n_rows, pos0, t, k).map_err(|e| format!("{what}: {e}"))?;
    for (tok, g) in got.iter().enumerate() {
        let vis = pos0 + tok + 1;
        let want = cidx::select_scores(scores[tok * n_rows..tok * n_rows + vis].to_vec(), k);
        if *g != want {
            let first = g.iter().zip(&want).position(|(a, b)| a != b);
            return Err(format!(
                "{what} tok {tok}: {} kept vs {} on the CPU, first difference at {first:?}",
                g.len(),
                want.len()
            ));
        }
    }
    eprintln!("{what}: {t} rows match");
    Ok(())
}

/// CPU scores from random data at the real widths; with `inject`, ties put
/// across the cut (positions below the cut set to the k-th best value) and
/// NaNs (one with the sign bit set) injected.
fn tied_scores(seed: u64, n_kv: usize, k: usize, inject: bool) -> Vec<f32> {
    use qwen4_engine::nemochonk::indexer as cidx;
    let cfg = idx_cfg(4, k);
    let (heads, dim) = (cfg.idx_heads, cfg.idx_dim);
    let keys = rand_vec(seed, n_kv * dim, -2.0, 2.0);
    let query = rand_vec(seed + 1, heads * dim, -1.0, 1.0);
    let wts: Vec<f32> = rand_vec(seed + 2, heads, -1.0, 1.0)
        .into_iter()
        .map(|x| x * cidx::weight_scale(&cfg))
        .collect();
    let mut s = cidx::scores(&query, &keys, &wts, heads, dim);
    if !inject {
        return s;
    }
    let keep = cidx::select_scores(s.clone(), k);
    let kth = keep.iter().map(|&p| s[p]).fold(f32::INFINITY, f32::min);
    // Ties: the first six positions not kept, and the last two kept, all
    // equal to the k-th best: some of them must make the cut, the lower
    // first.
    let dropped: Vec<usize> = (0..n_kv)
        .filter(|p| keep.binary_search(p).is_err())
        .collect();
    for &p in dropped.iter().take(6).chain(keep.iter().rev().take(2)) {
        s[p] = kth;
    }
    s[dropped[dropped.len() / 2]] = f32::NAN;
    s[keep[keep.len() / 3]] = f32::from_bits(0xffc0_0000); // a negative NaN
    s
}

/// The top-k against `indexer::select_scores` on the same bits: `n_kv`
/// 2,049 and 5,000 with k 2048 (with injected ties and NaNs), a prefill
/// block straddling the threshold, and small toy rows of zeros of both
/// signs, NaNs and infinities.
#[test]
fn nemo_idx_topk_matches_the_cpu_ranking() {
    let Some(ctx) = ctx() else { return };
    let mut misses = Vec::new();
    let mut run = |r: Result<(), String>| {
        if let Err(e) = r {
            misses.push(e);
        }
    };
    for (seed, n) in [(700u64, 2049usize), (710, 5000)] {
        let s = tied_scores(seed, n, 2048, true);
        run(topk_case(
            &ctx,
            &format!("n_kv {n}, ties and NaN"),
            &s,
            n,
            n - 1,
            1,
            2048,
        ));
        let plain = tied_scores(seed + 5, n, 2048, false);
        run(topk_case(
            &ctx,
            &format!("n_kv {n}"),
            &plain,
            n,
            n - 1,
            1,
            2048,
        ));
    }
    // A prefill block of 6 tokens at 2045..: rows 2045..=2047 keep all,
    // the rest select 2048 of their visible keys; every row a different
    // score row.
    let (pos0, t, n_rows) = (2045, 6, 2051);
    let mut s = Vec::new();
    for tok in 0..t {
        s.extend(tied_scores(720 + tok as u64, n_rows, 2048, tok % 2 == 0));
    }
    run(topk_case(
        &ctx,
        "prefill across the threshold",
        &s,
        n_rows,
        pos0,
        t,
        2048,
    ));
    // Zeros of both signs tied at the cut, NaNs, infinities.
    let z = -0.0f32;
    let toy = [
        0.0,
        z,
        1.0,
        f32::NAN,
        z,
        0.0,
        f32::NEG_INFINITY,
        2.0,
        z,
        f32::INFINITY,
        0.0,
        -1.0,
        f32::from_bits(0xffc0_0000),
        z,
        0.5,
        0.0,
    ];
    for k in 1..=16 {
        run(topk_case(
            &ctx,
            &format!("signed zeros k {k}"),
            &toy,
            16,
            15,
            1,
            k,
        ));
    }
    // Every score NaN: the lowest positions.
    let nan = vec![f32::NAN; 300];
    run(topk_case(&ctx, "all NaN", &nan, 300, 299, 1, 64));
    gpu_gate(&ctx, misses.is_empty(), || misses.join("\n"));
}

/// The tie rule, mutation style: 3,000 equal scores and a few larger ones
/// near the end. The lower-index rule and the higher-index rule pick
/// different sets, so this fails if the kernel broke ties the other way.
#[test]
fn nemo_idx_topk_ties_go_to_the_lower_position() {
    use qwen4_engine::nemochonk::indexer as cidx;
    let Some(ctx) = ctx() else { return };
    let (n, k) = (3000, 2048);
    let mut s = vec![0.25f32; n];
    for p in [2990, 2995, 2999] {
        s[p] = 1.0;
    }
    let want = cidx::select_scores(s.clone(), k);
    let lower: Vec<usize> = (0..k - 3).chain([2990, 2995, 2999]).collect();
    assert_eq!(want, lower, "the CPU keeps the lowest tied positions");
    let higher: Vec<usize> = (n - k..n).collect();
    assert_ne!(lower, higher, "the case must tell the two rules apart");
    let got = topk_gpu(&ctx, &s, n, n - 1, 1, k).expect("top_k");
    gpu_gate(&ctx, got[0] == lower, || {
        format!(
            "ties: kept {} positions, first {:?}, last {:?}",
            got[0].len(),
            got[0].first(),
            got[0].last()
        )
    });
}

/// One end-to-end indexer case: keys stored in the cache, `select` (scores
/// and top-k, tile by tile) for `t` tokens at `pos0`, against
/// `indexer::select` per token. Grid data makes the GPU scores the CPU's
/// bit for bit, with many exact ties at the cut.
fn idx_select_case(
    ctx: &Context,
    seed: u64,
    cfg: &Config,
    pos0: usize,
    t: usize,
    tile: usize,
) -> Result<(), String> {
    use qwen4_engine::metal::nemochonk::attn::Sel;
    use qwen4_engine::metal::nemochonk::cache::AttnCache;
    use qwen4_engine::metal::nemochonk::indexer as midx;
    use qwen4_engine::nemochonk::indexer as cidx;
    let (heads, dim, top_k) = (cfg.idx_heads, cfg.idx_dim, cfg.idx_top_k);
    let n_kv = pos0 + t;
    let cap = n_kv + 7;
    let keys = grid_vec(seed, n_kv * dim, -2.0, 2.0, 8.0);
    let query = grid_vec(seed + 1, t * heads * dim, -1.0, 1.0, 8.0);
    let wts = grid_vec(seed + 2, t * heads, -1.0, 1.0, 16.0);
    let cache = AttnCache::new(ctx, cap, 256, dim).unwrap();
    cache.idx_k.write_f32(0, &keys);
    let scratch = midx::Scratch::new(ctx, cap, tile).unwrap();
    let (qb, wb) = (
        ctx.buffer_f32(&query).unwrap(),
        ctx.buffer_f32(&wts).unwrap(),
    );
    let sel_b = ctx.buffer(t * top_k * 4).unwrap();
    sel_b.write_i32(0, &vec![-7; t * top_k]);
    let n_b = ctx.buffer(t * 4).unwrap();
    n_b.write_i32(0, &vec![-1; t]);
    let sel = Sel {
        tokens: sel_b.all(),
        n: n_b.all(),
        stride: top_k,
    };
    let mut active = false;
    in_batch(ctx, |b| {
        active = midx::select(b, cfg, &scratch, &cache, qb.all(), wb.all(), &sel, pos0, t)?;
        Ok(())
    })
    .map_err(|e| e.to_string())?;
    let what = format!("select pos0 {pos0} t {t} top_k {top_k} tile {tile}");
    if active != midx::active(cfg, pos0, t) || active != (n_kv > top_k) {
        return Err(format!("{what}: active {active}"));
    }
    if !active {
        let untouched = n_b.read_i32(0, t).iter().all(|&c| c == -1);
        return if untouched {
            eprintln!("{what}: inactive, nothing dispatched");
            Ok(())
        } else {
            Err(format!("{what}: inactive but wrote counts"))
        };
    }
    let got = read_sel(&sel_b, &n_b, t, top_k, pos0, cap).map_err(|e| format!("{what}: {e}"))?;
    let mut tied = 0;
    for (tok, g) in got.iter().enumerate() {
        let vis = pos0 + tok + 1;
        let (qt, wt) = (
            &query[tok * heads * dim..(tok + 1) * heads * dim],
            &wts[tok * heads..(tok + 1) * heads],
        );
        let want = cidx::select(cfg, qt, &keys[..vis * dim], wt, top_k);
        if *g != want {
            let first = g.iter().zip(&want).position(|(a, b)| a != b);
            return Err(format!(
                "{what} tok {tok}: {} kept vs {}, first difference at {first:?}",
                g.len(),
                want.len()
            ));
        }
        if vis > top_k {
            let s = cidx::scores(qt, &keys[..vis * dim], wt, heads, dim);
            let kth = want.iter().map(|&p| s[p]).fold(f32::INFINITY, f32::min);
            tied = tied.max(s.iter().filter(|&&v| v.to_bits() == kth.to_bits()).count());
        }
    }
    eprintln!("{what}: {t} rows match (most scores tied at the cut: {tied})");
    Ok(())
}

/// `select` end to end against `indexer::select` at the real widths and
/// k 2048: `n_kv` 2,049 and 5,000 in decode, and a 40-token prefill that
/// straddles the threshold, tiled by 16 tokens.
#[test]
fn nemo_idx_select_matches_the_cpu() {
    let Some(ctx) = ctx() else { return };
    let cfg = idx_cfg(4, 2048);
    let mut misses = Vec::new();
    for (seed, pos0, t, tile) in [
        (800u64, 2048, 1, 8),
        (810, 4999, 1, 8),
        (820, 2030, 40, 16),
        (830, 0, 2048, 64),
    ] {
        if let Err(e) = idx_select_case(&ctx, seed, &cfg, pos0, t, tile) {
            misses.push(e);
        }
    }
    gpu_gate(&ctx, misses.is_empty(), || misses.join("\n"));
}

/// The activation threshold on a toy `top_k` of 4 (one head): four cached
/// positions stay dense, a fifth drops exactly one, and a call straddling
/// it lists every position for the early tokens.
#[test]
fn nemo_idx_select_switches_on_past_top_k() {
    let Some(ctx) = ctx() else { return };
    let cfg = idx_cfg(1, 4);
    let mut misses = Vec::new();
    for (seed, pos0, t, tile) in [
        (900u64, 0, 4, 4),
        (910, 3, 1, 4),
        (920, 4, 1, 4),
        (930, 2, 5, 2),
        (940, 0, 9, 3),
    ] {
        if let Err(e) = idx_select_case(&ctx, seed, &cfg, pos0, t, tile) {
            misses.push(e);
        }
    }
    gpu_gate(&ctx, misses.is_empty(), || misses.join("\n"));
}

#[test]
fn nemo_idx_refuses_bad_shapes_and_overlap() {
    use qwen4_engine::metal::nemochonk::attn::Sel;
    use qwen4_engine::metal::nemochonk::cache::AttnCache;
    use qwen4_engine::metal::nemochonk::indexer as midx;
    let Some(ctx) = ctx() else { return };
    let cfg = idx_cfg(4, 8);
    let cache = AttnCache::new(&ctx, 16, 256, 128).unwrap();
    let scratch = midx::Scratch::new(&ctx, 16, 4).unwrap();
    let big = ctx.buffer(1 << 20).unwrap();
    let v = |first: usize, n: usize| big.all().f32s(first, n);
    let sel = Sel {
        tokens: v(100_000, 2 * 8),
        n: v(100_100, 2),
        stride: 8,
    };
    let refused = |r: qwen4_engine::Result<()>, what: &str| match r {
        Err(Error::Format(m)) => assert!(m.contains(what), "{what}: {m}"),
        other => panic!("expected a {what} refusal, got {other:?}"),
    };
    let select = |cfg: &Config, sel: &Sel<'_>, pos0, t| {
        in_batch(&ctx, |b| {
            midx::select(
                b,
                cfg,
                &scratch,
                &cache,
                v(0, 2 * 512),
                v(2000, 8),
                sel,
                pos0,
                t,
            )
            .map(|_| ())
        })
    };
    // A stride below top_k.
    let narrow = Sel { stride: 4, ..sel };
    refused(select(&cfg, &narrow, 10, 1), "stride");
    // Past the scratch's cap.
    refused(select(&cfg, &sel, 15, 2), "past the scratch");
    // A key width the scores kernel does not hold.
    let mut bad = cfg.clone();
    bad.idx_dim = 64;
    refused(select(&bad, &sel, 10, 1), "unsupported shape");
    // Scores on top of q.
    refused(
        in_batch(&ctx, |b| {
            midx::scores(b, &cfg, &cache, v(0, 512), v(2000, 4), v(0, 11), 10, 1)
        }),
        "out overlaps q",
    );
    // A top-k k past its stride, rows past the cap, the selection on the
    // scores.
    refused(
        in_batch(&ctx, |b| {
            midx::top_k(b, v(50_000, 11), &sel, 11, 16, 10, 1, 9)
        }),
        "k 9",
    );
    refused(
        in_batch(&ctx, |b| {
            midx::top_k(b, v(50_000, 40), &sel, 20, 16, 10, 1, 8)
        }),
        "cap 16",
    );
    let on_scores = Sel {
        tokens: v(50_000, 8),
        ..sel
    };
    refused(
        in_batch(&ctx, |b| {
            midx::top_k(b, v(50_000, 11), &on_scores, 11, 16, 10, 1, 8)
        }),
        "overlaps the scores",
    );
}

// --- FFN: router, latent MoE, dense relu² ----------------------------------

/// Runs `moe::route` on `logits` (`[t][n]`) and `bias`; returns the GPU's
/// picks and weights per token.
fn route_gpu(
    ctx: &Context,
    logits: &[f32],
    bias: &[f32],
    k: usize,
    scale: f32,
) -> Vec<Vec<(usize, f32)>> {
    use qwen4_engine::metal::nemochonk::moe;
    let n = bias.len();
    let t = logits.len() / n;
    let b_l = ctx.buffer_f32(logits).unwrap();
    let b_b = ctx.buffer_f32(bias).unwrap();
    let b_s = ctx.buffer(t * k * 4).unwrap();
    let b_w = ctx.buffer(t * k * 4).unwrap();
    b_w.write_f32(0, &vec![f32::NAN; t * k]);
    in_batch(ctx, |b| {
        moe::route(
            b,
            b_l.all(),
            b_b.all(),
            b_s.all(),
            b_w.all(),
            n,
            k,
            scale,
            t,
        )
    })
    .expect("route");
    let ids = b_s.read_i32(0, t * k);
    let w = b_w.read_f32(0, t * k);
    (0..t)
        .map(|tok| {
            (0..k)
                .map(|r| {
                    (
                        usize::try_from(ids[tok * k + r]).unwrap_or(usize::MAX),
                        w[tok * k + r],
                    )
                })
                .collect()
        })
        .collect()
}

/// The GPU's picks against `ffn::route` on the same logits: the same ids
/// in the same order, each weight within `tol`.
fn route_compare(
    what: &str,
    gpu: &[Vec<(usize, f32)>],
    logits: &[f32],
    bias: &[f32],
    k: usize,
    scale: f32,
    tol: f32,
) -> Result<(), String> {
    use qwen4_engine::nemochonk::ffn;
    let n = bias.len();
    let mut worst = 0f32;
    for (tok, g) in gpu.iter().enumerate() {
        let want = ffn::route(&logits[tok * n..(tok + 1) * n], bias, k, scale);
        let gi: Vec<usize> = g.iter().map(|p| p.0).collect();
        let wi: Vec<usize> = want.iter().map(|p| p.0).collect();
        if gi != wi {
            return Err(format!("{what} token {tok}: ids {gi:?}, cpu {wi:?}"));
        }
        for (a, b) in g.iter().zip(&want) {
            worst = worst.max((a.1 - b.1).abs());
        }
    }
    eprintln!("{what}: max weight err {worst:.3e}");
    if worst <= tol {
        Ok(())
    } else {
        Err(format!("{what}: weight err {worst:e} > {tol:e}"))
    }
}

#[test]
fn nemo_router_matches_the_cpu_route() {
    let Some(ctx) = ctx() else { return };
    // (experts, used, tokens, scale): the real router width and the toy's.
    for (ci, &(n, k, t, scale)) in [(512, 10, 7, 2.5f32), (16, 4, 5, 3.16), (512, 32, 2, 1.0)]
        .iter()
        .enumerate()
    {
        let seed = 7000 + ci as u64;
        let logits = rand_vec(seed, t * n, -8.0, 8.0);
        let bias = rand_vec(seed + 1, n, -0.3, 0.3);
        let gpu = route_gpu(&ctx, &logits, &bias, k, scale);
        let res = route_compare(
            &format!("router {k} of {n}"),
            &gpu,
            &logits,
            &bias,
            k,
            scale,
            1e-6,
        );
        gpu_gate(&ctx, res.is_ok(), || format!("{res:?}"));
    }
}

#[test]
fn nemo_router_ties_go_to_the_lower_index() {
    let Some(ctx) = ctx() else { return };
    let (n, k, scale) = (512usize, 10usize, 2.5f32);
    let mut logits = rand_vec(7100, n, -8.0, 8.0);
    let mut bias = rand_vec(7101, n, -0.3, 0.3);
    // Copy the 10th pick's logit and bias onto three experts, one below it
    // and two above it in index, so four experts tie at the cut and the CPU
    // keeps the lowest index of them.
    let cpu = qwen4_engine::nemochonk::ffn::route(&logits, &bias, k, scale);
    let cut = cpu[k - 1].0;
    let others: Vec<usize> = (0..n).filter(|e| cpu.iter().all(|p| p.0 != *e)).collect();
    let lower = *others
        .iter()
        .find(|&&e| e < cut)
        .expect("an expert below the cut");
    let higher: Vec<usize> = others
        .iter()
        .copied()
        .filter(|&e| e > cut)
        .take(2)
        .collect();
    for e in std::iter::once(lower).chain(higher.iter().copied()) {
        logits[e] = logits[cut];
        bias[e] = bias[cut];
    }
    let tied = qwen4_engine::nemochonk::ffn::route(&logits, &bias, k, scale);
    assert_eq!(
        tied[k - 1].0,
        lower.min(cut),
        "the CPU keeps the lower index"
    );
    // A second token: every expert tied, so the picks are 0..k.
    let mut two = logits.clone();
    two.extend(std::iter::repeat_n(0.25f32, n));
    let flat_bias = bias.clone();
    let gpu = route_gpu(&ctx, &two[..n], &flat_bias, k, scale);
    let res = route_compare(
        "router tie at the cut",
        &gpu,
        &two[..n],
        &bias,
        k,
        scale,
        1e-6,
    );
    gpu_gate(&ctx, res.is_ok(), || format!("{res:?}"));
    let zeros = vec![0f32; n];
    let gpu = route_gpu(&ctx, &two[n..], &zeros, k, scale);
    let ids: Vec<usize> = gpu[0].iter().map(|p| p.0).collect();
    gpu_gate(&ctx, ids == (0..k).collect::<Vec<_>>(), || {
        format!("all tied: {ids:?}")
    });
    let res = route_compare("router all tied", &gpu, &two[n..], &zeros, k, scale, 1e-6);
    gpu_gate(&ctx, res.is_ok(), || format!("{res:?}"));
}

/// The Metal toy's model and resident weights.
fn ffn_toy(
    ctx: &Context,
) -> (
    TempToy,
    Model,
    qwen4_engine::metal::nemochonk::weights::NemoWeights,
) {
    let toy = TempToy::new("ffn", &ToyDims::metal());
    let m = Model::open(&toy.0).expect("open toy");
    let w = qwen4_engine::metal::nemochonk::weights::load(ctx, &m, 0).expect("load weights");
    (toy, m, w)
}

#[test]
fn nemo_moe_block_matches_the_cpu() {
    use qwen4_engine::metal::nemochonk::moe;
    use qwen4_engine::metal::nemochonk::weights::FfnRes;
    use qwen4_engine::nemochonk::ffn;
    use qwen4_engine::nemochonk::model::FfnW;
    let Some(ctx) = ctx() else { return };
    let (_toy, model, mw) = ffn_toy(&ctx);
    let cfg = model.config().clone();
    let pool = Pool::new(2);
    let n_embd = cfg.n_embd;
    let k = cfg.n_expert_used;
    let scratch = moe::Scratch::new(&ctx, &cfg, 24).expect("scratch");
    let mut cases = 0;
    for il in 0..cfg.n_layer {
        let (FfnW::Moe(cw), FfnRes::Moe(gw)) = (&model.layer(il).ffn, &mw.layers[il].ffn) else {
            continue;
        };
        // Amplitude 1 and 24: the larger drives the hidden rows into the
        // relu² clamp's tanh.
        for (ci, &(t, amp)) in [(1usize, 1.0f32), (3, 1.0), (7, 24.0), (20, 2.0), (1, 24.0)]
            .iter()
            .enumerate()
        {
            let seed = 7200 + 10 * il as u64 + ci as u64;
            let x = rand_vec(seed, t * n_embd, -amp, amp);
            let routed = rand_vec(seed + 5, t * n_embd, -amp, amp);
            let mut want = vec![0f32; t * n_embd];
            let mut want_route = Vec::new();
            let gate = model.rows(&cw.gate).unwrap();
            let bias = model.f32s(&cw.bias).unwrap();
            for tok in 0..t {
                let r = tok * n_embd..(tok + 1) * n_embd;
                ffn::moe(
                    &model,
                    &pool,
                    cw,
                    &x[r.clone()],
                    &routed[r.clone()],
                    &mut want[r.clone()],
                )
                .unwrap();
                let mut logits = vec![0f32; cfg.n_expert];
                pool.matvec(&gate, &routed[r], &mut logits);
                want_route.push(ffn::route(&logits, &bias, k, cfg.expert_scale));
            }
            let b_x = ctx.buffer_f32(&x).unwrap();
            let b_r = ctx.buffer_f32(&routed).unwrap();
            let b_o = ctx.buffer(t * n_embd * 4).unwrap();
            b_o.write_f32(0, &vec![f32::NAN; t * n_embd]);
            in_batch(&ctx, |b| {
                moe::block(b, &cfg, &scratch, gw, b_x.all(), b_r.all(), b_o.all(), t)
            })
            .expect("moe block");
            let got = b_o.read_f32(0, t * n_embd);
            let what = format!("moe block {il} t {t} amp {amp}");
            let res = close_tol(&what, &got, &want, 1e-3);
            gpu_gate(&ctx, res.is_ok(), || format!("{res:?}"));
            let ids = scratch.selected().read_f32(t * k);
            let wts = scratch.weights().read_f32(t * k);
            for (tok, cpu) in want_route.iter().enumerate() {
                let gi: Vec<i32> = (0..k)
                    .map(|r| ids[tok * k + r].to_bits().cast_signed())
                    .collect();
                let ci: Vec<i32> = cpu.iter().map(|p| i32::try_from(p.0).unwrap()).collect();
                gpu_gate(&ctx, gi == ci, || {
                    format!("{what} token {tok}: ids {gi:?} cpu {ci:?}")
                });
                for (r, p) in cpu.iter().enumerate() {
                    let d = (wts[tok * k + r] - p.1).abs();
                    gpu_gate(&ctx, d <= 1e-5, || {
                        format!("{what} token {tok} weight {r}: {d}")
                    });
                }
            }
            cases += 1;
        }
    }
    assert_eq!(cases, 15, "three MoE blocks of five cases");
}

#[test]
fn nemo_dense_ffn_matches_the_cpu() {
    use qwen4_engine::metal::nemochonk::moe;
    use qwen4_engine::metal::nemochonk::weights::FfnRes;
    use qwen4_engine::nemochonk::ffn;
    use qwen4_engine::nemochonk::model::FfnW;
    let Some(ctx) = ctx() else { return };
    let (_toy, model, mw) = ffn_toy(&ctx);
    let cfg = model.config().clone();
    let pool = Pool::new(2);
    let n_embd = cfg.n_embd;
    let scratch = moe::Scratch::new(&ctx, &cfg, 24).expect("scratch");
    let mut cases = 0;
    for il in 0..cfg.n_layer {
        let (FfnW::Dense(cw), FfnRes::Dense(gw)) = (&model.layer(il).ffn, &mw.layers[il].ffn)
        else {
            continue;
        };
        for (ci, &(t, amp)) in [(1usize, 1.0f32), (4, 1.0), (9, 40.0), (24, 1.0)]
            .iter()
            .enumerate()
        {
            let seed = 7400 + 10 * il as u64 + ci as u64;
            let x = rand_vec(seed, t * n_embd, -amp, amp);
            let mut want = vec![0f32; t * n_embd];
            for tok in 0..t {
                let r = tok * n_embd..(tok + 1) * n_embd;
                ffn::dense(&model, &pool, cw, &x[r.clone()], &mut want[r]).unwrap();
            }
            let b_x = ctx.buffer_f32(&x).unwrap();
            let b_o = ctx.buffer(t * n_embd * 4).unwrap();
            b_o.write_f32(0, &vec![f32::NAN; t * n_embd]);
            in_batch(&ctx, |b| {
                moe::dense(b, &cfg, &scratch, gw, b_x.all(), b_o.all(), t)
            })
            .expect("dense ffn");
            let got = b_o.read_f32(0, t * n_embd);
            let res = close_tol(
                &format!("dense ffn {il} t {t} amp {amp}"),
                &got,
                &want,
                1e-3,
            );
            gpu_gate(&ctx, res.is_ok(), || format!("{res:?}"));
            cases += 1;
        }
    }
    assert_eq!(cases, 8, "two dense blocks of four cases");
}

#[test]
fn nemo_ffn_refuses_bad_shapes_and_overlap() {
    use qwen4_engine::metal::nemochonk::moe;
    use qwen4_engine::metal::nemochonk::weights::FfnRes;
    let Some(ctx) = ctx() else { return };
    let (_toy, model, mw) = ffn_toy(&ctx);
    let cfg = model.config().clone();
    let n_embd = cfg.n_embd;
    let scratch = moe::Scratch::new(&ctx, &cfg, 4).expect("scratch");
    let FfnRes::Moe(gw) = &mw.layers[2].ffn else {
        panic!("block 2 is a MoE")
    };
    let b_x = ctx.buffer(8 * n_embd * 4).unwrap();
    let b_o = ctx.buffer(8 * n_embd * 4).unwrap();
    let err = |r: qwen4_engine::Result<()>| r.expect_err("refused").to_string();
    let m1 = err(in_batch(&ctx, |b| {
        moe::block(b, &cfg, &scratch, gw, b_x.all(), b_x.all(), b_o.all(), 5)
    }));
    assert!(m1.contains("past the scratch"), "{m1}");
    let m2 = err(in_batch(&ctx, |b| {
        moe::block(b, &cfg, &scratch, gw, b_x.all(), b_x.all(), b_x.all(), 2)
    }));
    assert!(m2.contains("overlaps an input"), "{m2}");
    let m3 = err(in_batch(&ctx, |b| {
        moe::block(
            b,
            &cfg,
            &scratch,
            gw,
            b_x.f32s(0, n_embd),
            b_x.all(),
            b_o.all(),
            2,
        )
    }));
    assert!(m3.contains("input"), "{m3}");
    let lb = ctx.buffer(16 * 4).unwrap();
    let m4 = err(in_batch(&ctx, |b| {
        moe::route(b, lb.all(), lb.all(), b_o.all(), b_x.all(), 16, 33, 1.0, 1)
    }));
    assert!(m4.contains("nemo router"), "{m4}");
    let m5 = err(in_batch(&ctx, |b| {
        moe::route(b, lb.all(), lb.all(), b_o.all(), b_o.all(), 16, 4, 1.0, 1)
    }));
    assert!(m5.contains("overlap"), "{m5}");
}

/// Exercises every routed-expert dispatch path — single-token prefetched
/// MXFP4 (`t = 1`), small-batch grouped MXFP4 (`t = 16`), tiled simdgroup
/// (`TensorApi::Off`, `t = 37, 70`), and Metal 4 tensor-op NAX 32-token and
/// 64-token + 32-token tail (`TensorApi::Auto`, `t = 37, 70, 140`) — on a
/// 512-wide MXFP4 expert table (full 4-block unroll loop) against `ffn::moe`.
#[test]
fn nemo_moe_block_grouped_and_nax_match_the_cpu() {
    use qwen4_engine::metal::nemochonk::moe;
    use qwen4_engine::metal::nemochonk::weights::FfnRes;
    use qwen4_engine::metal::{ContextOptions, TensorApi};
    use qwen4_engine::nemochonk::ffn;
    use qwen4_engine::nemochonk::model::FfnW;
    use qwen4_engine::nemochonk::toy::{ToyFfn, ToyShape};

    let dims = ToyDims {
        shape: ToyShape {
            n_expert: 8,
            n_expert_used: 3,
            latent: 128,
            expert_width: 512,
            blocks: &[(Mixer::Gdn, ToyFfn::Moe)],
            ..ToyShape::METAL
        },
        ..ToyDims::metal()
    };
    let toy = TempToy::new("ffn_wide", &dims);
    let model = Model::open(&toy.0).expect("open wide toy");
    let cfg = model.config().clone();
    let pool = Pool::new(2);
    let n_embd = cfg.n_embd;
    let FfnW::Moe(cw) = &model.layer(0).ffn else {
        panic!("block 0 is a MoE")
    };

    // Precompute CPU reference for every batch size once.
    let cases = [
        (1usize, 2.0f32),
        (16, 2.0),
        (37, 2.0),
        (70, 2.0),
        (140, 2.0),
    ];
    let mut expected = Vec::new();
    for (ci, &(t, amp)) in cases.iter().enumerate() {
        let seed = 7600 + 10 * ci as u64;
        let x = rand_vec(seed, t * n_embd, -amp, amp);
        let routed = rand_vec(seed + 5, t * n_embd, -amp, amp);
        let mut want = vec![0f32; t * n_embd];
        for tok in 0..t {
            let r = tok * n_embd..(tok + 1) * n_embd;
            ffn::moe(
                &model,
                &pool,
                cw,
                &x[r.clone()],
                &routed[r.clone()],
                &mut want[r],
            )
            .unwrap();
        }
        expected.push((t, amp, x, routed, want));
    }

    for (label, tensor_api) in [("simd", TensorApi::Off), ("nax", TensorApi::Auto)] {
        let ctx = match Context::with_options(ContextOptions { tensor_api }) {
            Ok(c) => c,
            Err(Error::Unsupported(e)) if e == "no Metal device" => return,
            Err(e) => panic!("Metal context ({label}): {e}"),
        };
        let mw = qwen4_engine::metal::nemochonk::weights::load(&ctx, &model, 0).expect("load");
        let FfnRes::Moe(gw) = &mw.layers[0].ffn else {
            panic!("block 0 is a MoE")
        };
        let scratch = moe::Scratch::new(&ctx, &cfg, 140).expect("scratch");
        for (t, amp, x, routed, want) in &expected {
            let b_x = ctx.buffer_f32(x).unwrap();
            let b_r = ctx.buffer_f32(routed).unwrap();
            let b_o = ctx.buffer(*t * n_embd * 4).unwrap();
            b_o.write_f32(0, &vec![f32::NAN; *t * n_embd]);
            in_batch(&ctx, |b| {
                moe::block(b, &cfg, &scratch, gw, b_x.all(), b_r.all(), b_o.all(), *t)
            })
            .expect("moe block");
            let got = b_o.read_f32(0, *t * n_embd);
            // Half-precision tiled accumulation (simdgroup half8x8 and NAX)
            // rounds activations to f16 before the matmul, so tolerance is
            // slightly wider than f32 GEMV at larger widths.
            let tol = if *t > 32 { 2e-2 } else { 1e-3 };
            let what = format!("wide moe {label} t {t} amp {amp}");
            let res = close_tol(&what, &got, want, tol);
            gpu_gate(&ctx, res.is_ok(), || format!("{res:?}"));
        }
    }
}
