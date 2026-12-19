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
use qwen4_engine::metal::{Args, Context, Grid, is_paravirtual};
use qwen4_engine::nemochonk::model::Model;
use qwen4_engine::nemochonk::session::NemoCpuStepper;
use qwen4_engine::nemochonk::toy::{self, ToyDims, ToyShape};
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
