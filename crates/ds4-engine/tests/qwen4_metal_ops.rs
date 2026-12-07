// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The Qwen4 Metal host code (`metal::qwen4`) against the Rust CPU path,
//! kernel by kernel, at the C's own tolerances (`tests/test_qwen4_kernels.c`
//! `check_close`: with `scale = max(1e-6, max |ref|)`, a check passes when
//! `max |got - ref| <= tol * scale`; a non-finite value fails).
//!
//! Skips without a Metal device; the model cases also need the Q4K file
//! (`QWEN4_GGUF`, else `~/.plank/models/qwen4/...Q4K.gguf`) and, where
//! named, the `Q8_0` file (`QWEN4_Q8_GGUF`). Run with `--test-threads=1`:
//! the model cases hold the resident weights in GPU memory.

#![cfg(all(feature = "metal", target_os = "macos"))]

mod qwen4_common;

use std::sync::{Arc, OnceLock};

use ds4_engine::metal::Context;
use ds4_engine::metal::qwen4::{bytes_per_token, probe};
use qwen4_common::{q4k_path, shared_model};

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
