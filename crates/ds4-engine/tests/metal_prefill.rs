// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Batched prefill on Metal (`GpuStepper::prefill_with`, through
//! `Session::append`) against the same stepper decoding token by token.
//!
//! The batched pass runs every decode operation per token, only layer by
//! layer over a chunk with shared command buffers, shared expert loads and
//! the raw rows staged chronologically, so it must match token-by-token
//! decode bit for bit: the session payload (tokens, logits, every cache
//! row, the pool inputs) at every chunk boundary, the routes, and every
//! undo-journal entry, which `Session::truncate` checks by rewinding to
//! positions inside and across chunks and comparing with the payloads the
//! sequential run recorded there.
//!
//! The chunks start at position 0 and at odd positions, have odd lengths,
//! cross the raw ring's wrap at 128 and 256; the ignored
//! `batched_prefill_past_the_selection_caps` runs past the 512-row
//! selection cap of the ratio-1 layers and the 1024 of the ratio-2 ones.
//!
//! Skips without a Metal device or the GGUF (`DS4_RUST_GGUF`, else
//! `~/.plank/ds41.gguf`).

#![cfg(all(feature = "metal", target_os = "macos"))]

use ds4_engine::engram::History;
use ds4_engine::forward::State;
use ds4_engine::metal::stepper::GpuStepper;
use ds4_engine::model::Model;
use ds4_engine::session::{Rewind, Session, Stepper};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

fn model_path() -> Option<PathBuf> {
    let p = match std::env::var_os("DS4_RUST_GGUF") {
        Some(p) => PathBuf::from(p),
        None => PathBuf::from(std::env::var_os("HOME")?).join(".plank/ds41.gguf"),
    };
    p.exists().then_some(p)
}

fn open() -> Option<Model> {
    if let Err(e) = ds4_engine::metal::Context::new() {
        eprintln!("skipping: {e}");
        return None;
    }
    let Some(path) = model_path() else {
        eprintln!("skipping: no GGUF");
        return None;
    };
    Some(Model::open(&path, 4 << 30).expect("open the GGUF"))
}

/// The same stepper with its batched path hidden: the session steps token
/// by token.
struct OneByOne<'a, M: std::ops::Deref<Target = Model>>(&'a GpuStepper<M>);

impl<M: std::ops::Deref<Target = Model>> Stepper for OneByOne<'_, M> {
    fn step(&self, state: &mut State, token: u32) -> ds4_engine::Result<Vec<f32>> {
        self.0.step(state, token)
    }

    fn history(&self, tokens: &[u32]) -> ds4_engine::Result<History> {
        self.0.history(tokens)
    }
}

/// A deterministic spread of token ids (ordinary vocabulary range).
fn tokens(n: usize) -> Vec<u32> {
    let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
    (0..n)
        .map(|i| {
            if i == 0 {
                return 0;
            }
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            u32::try_from(x % 100_000).expect("fits") + 100
        })
        .collect()
}

/// Runs `toks` token by token, recording the payload at every position in
/// `at`.
fn sequential(
    gpu: &GpuStepper<&Model>,
    ctx: u32,
    toks: &[u32],
    at: &[usize],
) -> HashMap<usize, Vec<u8>> {
    let seq = OneByOne(gpu);
    let mut s = Session::new(ctx);
    let mut out = HashMap::new();
    let t0 = Instant::now();
    for (i, &t) in toks.iter().enumerate() {
        s.append(&seq, &[t]).expect("step");
        if at.contains(&(i + 1)) {
            out.insert(i + 1, s.snapshot().expect("snapshot"));
        }
    }
    eprintln!(
        "sequential: {} tokens in {:.1}s",
        toks.len(),
        t0.elapsed().as_secs_f64()
    );
    out
}

fn check_batched(len: usize, cuts: &[usize], rewinds: &[usize], chunk: usize) {
    let Some(m) = open() else { return };
    let ctx = u32::try_from(len + 8).expect("ctx");
    let gpu = GpuStepper::new(&m, ctx, 4096)
        .expect("stepper")
        .with_chunk(chunk);
    let toks = tokens(len);
    let mut at: Vec<usize> = cuts.to_vec();
    at.extend(rewinds);
    at.push(len);
    let want = sequential(&gpu, ctx, &toks, &at);

    let mut s = Session::new(ctx);
    let t0 = Instant::now();
    let mut from = 0;
    for &cut in cuts.iter().chain(std::iter::once(&len)) {
        s.append(&gpu, &toks[from..cut]).expect("batched append");
        assert_eq!(s.pos(), cut);
        assert!(
            s.snapshot().expect("snapshot") == want[&cut],
            "batched payload differs from sequential at {cut} (chunk from {from})"
        );
        from = cut;
    }
    eprintln!(
        "batched (chunk {chunk}): {len} tokens in {:.1}s, {} payloads bit-identical",
        t0.elapsed().as_secs_f64(),
        cuts.len() + 1
    );
    assert_eq!(
        s.undo_depth(),
        len.min(ds4_engine::session::DEFAULT_UNDO_STEPS)
    );
    for &r in rewinds {
        let kind = s.truncate(&gpu, r).expect("truncate");
        assert!(
            matches!(kind, Rewind::Undone { .. }),
            "rewind to {r} went through the journal ({kind:?})"
        );
        assert!(
            s.snapshot().expect("snapshot") == want[&r],
            "the journal's rewind to {r} differs from a fresh prefill"
        );
    }
    eprintln!("rewinds to {rewinds:?}: bit-identical");
}

/// Chunks from 0 and from odd positions, odd lengths, across the ring's
/// wraps at 128 and 256; rewinds inside chunks and across their joins.
#[test]
fn batched_prefill_is_bit_identical_to_decode() {
    check_batched(300, &[1, 38, 101, 200, 263], &[299, 262, 233, 201, 190], 64);
}

/// Every chunk boundary the 128-token maximum allows: a chunk of exactly
/// the raw window, starting at an odd position.
#[test]
fn a_full_window_chunk_is_bit_identical() {
    check_batched(260, &[3, 131], &[259, 200, 133], 128);
}

/// Past the 512-row selection cap of the ratio-1 layers and the 1024 of
/// the ratio-2 ones (about 4 minutes sequential in release).
#[test]
#[ignore = "long: run with --release -- --ignored --nocapture"]
fn batched_prefill_past_the_selection_caps() {
    check_batched(1100, &[5, 500, 777, 1030], &[1099, 1040, 1000], 64);
}

/// A cache too small for a chunk's experts splits the routed experts into
/// groups that each fit; the result must not change.
#[test]
fn a_small_expert_cache_splits_the_chunk() {
    let Some(m) = open() else { return };
    let ctx = 40;
    let toks = tokens(12);
    let big = GpuStepper::new(&m, ctx, 4096).expect("stepper");
    let mut want = State::new(ctx);
    let mut want_logits = Vec::new();
    for &t in &toks {
        want_logits = big.step(&mut want, t).expect("step");
    }
    drop(big);
    let small = GpuStepper::new(&m, ctx, 24).expect("stepper");
    let mut st = State::new(ctx);
    let out = small.prefill_with(&mut st, &toks, None).expect("prefill");
    assert!(out.logits == want_logits, "logits differ");
    let (mut a, mut b) = (Session::new(ctx), Session::new(ctx));
    // Compare the states through the payload layout.
    a.append(&OneByOne(&small), &toks).expect("replay");
    b.append(&small, &toks).expect("batched");
    assert!(
        a.snapshot().expect("a") == b.snapshot().expect("b"),
        "the split chunk's payload differs from decode"
    );
    let (h, mis) = small.expert_stats();
    eprintln!("24 slots: {h} hits, {mis} misses");
}
