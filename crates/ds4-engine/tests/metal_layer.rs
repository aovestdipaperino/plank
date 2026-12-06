// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! One V4.1 layer on Metal against the CPU forward pass with real weights:
//! the CPU runs whole decode steps, and at the entry of each layer under
//! test its state, streams and collapse weights are handed to
//! `metal::layer::Runner::before_moe`.
//!
//! Layers 0 (raw window only), 2 (ratio 2, publishes and selects), 3 (ratio
//! 2, reuses layer 2's selection) and 20 (ratio 1, publishes and selects)
//! over 16 positions: pair pooling at even and odd positions, key counts
//! that need the flash-attention pad and one (32 keys at layer 20,
//! position 15) that does not.
//!
//! Each layer runs twice on the GPU:
//!
//! * free, from the CPU's state at the layer's entry. Its discrete results,
//!   the FP8 raw row, the FP4 compressed row and indexer key, and the
//!   compressed-row selection, are compared with the CPU's: the rows must
//!   agree on at least 98% of their values (a value on a rounding boundary
//!   can land one grid step away, as between the C and the CPU path) and
//!   the selection exactly.
//! * pinned, from the CPU's state after the layer with
//!   `Runner::pin_cache_rows`, so the attention reads the CPU's own FP8/FP4
//!   rows. Its continuous outputs (heads, low projection, block, streams,
//!   FFN input) must then match within [`PINNED_REL`] of each vector's peak:
//!   BF16 rounding of values whose f32 sums differ in order.
//!
//! Skips without a Metal device, ds4's kernel sources or the GGUF
//! (`DS4_RUST_GGUF`, else `~/.plank/ds41.gguf`).

#![cfg(all(feature = "metal", target_os = "macos"))]

use ds4_engine::forward::{Hooks, LayerProbe, State, step_hooked};
use ds4_engine::metal::layer::{AttnLayer, Runner};
use ds4_engine::metal::{Buffer, Context};
use ds4_engine::model::{self, Model, compress_ratio};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

const LAYERS: [usize; 4] = [0, 2, 3, 20];
const TOKENS: [u32; 16] = [
    0, 1_270, 9_434, 515, 31_007, 2_200, 77, 10_001, 64_000, 3, 4_096, 12_345, 100, 101, 5_555, 42,
];
const CTX: u32 = 32;
/// Bound on a pinned continuous output's max |gpu - cpu| over its peak.
const PINNED_REL: f32 = 2e-2;
/// Lowest identical fraction of a quantized cache row in the free run.
const MIN_SAME: f64 = 0.98;

/// Max |gpu - cpu| over max |cpu|, and the fraction of identical values.
fn diff(gpu: &[f32], cpu: &[f32]) -> (f32, f64) {
    assert_eq!(gpu.len(), cpu.len(), "lengths");
    if cpu.is_empty() {
        return (0.0, 1.0);
    }
    let peak = cpu
        .iter()
        .map(|v| v.abs())
        .fold(0.0f32, f32::max)
        .max(1e-30);
    let max = gpu
        .iter()
        .zip(cpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let same = gpu
        .iter()
        .zip(cpu)
        .filter(|(a, b)| a.to_bits() == b.to_bits())
        .count();
    #[expect(clippy::cast_precision_loss, reason = "test statistics")]
    let same = same as f64 / gpu.len() as f64;
    (max / peak, same)
}

/// The worst relative difference and lowest identical fraction per quantity.
#[derive(Debug, Default)]
struct Worst(BTreeMap<String, (f32, f64)>);

impl Worst {
    fn add(&mut self, name: &str, gpu: &[f32], cpu: &[f32]) {
        let (rel, same) = diff(gpu, cpu);
        let e = self.0.entry(name.to_owned()).or_insert((0.0, 1.0));
        e.0 = e.0.max(rel);
        e.1 = e.1.min(same);
    }
}

/// What the CPU layer computed, kept until the pinned run.
#[derive(Debug)]
struct Saved {
    il: usize,
    residual: Vec<f32>,
    pre: Vec<f32>,
    outputs: Vec<(&'static str, Vec<f32>)>,
}

struct Check {
    gpu: Arc<Context>,
    runner: Runner,
    layers: BTreeMap<usize, AttnLayer>,
    saved: Option<Saved>,
    free: Worst,
    pinned: Worst,
    selections: usize,
    selection_mismatches: usize,
}

fn rd(b: &Buffer, n: usize) -> Vec<f32> {
    b.read_f32(0, n)
}

impl Check {
    /// At the entry of the layer after `s.il`: the free run's cache updates
    /// against the CPU's, then the pinned run.
    fn after(&mut self, s: &Saved, cpu: &State) {
        let il = s.il;
        let mut st = cpu.clone();
        self.runner.caches.download(&mut st, true);
        let owner = model::owner(il);
        let slot = cpu.pos() as usize % 128;
        let row = slot * 512..(slot + 1) * 512;
        self.free.add(
            &format!("L{il:02} window row"),
            &st.window(il)[row.clone()],
            &cpu.window(il)[row],
        );
        if compress_ratio(il) != 0 && model::kv_source(il) {
            let (g, c) = (st.owner_caches(owner), cpu.owner_caches(owner));
            self.free.add(&format!("L{il:02} compressed"), g.0, c.0);
            self.free.add(&format!("L{il:02} index keys"), g.1, c.1);
            self.free.add(&format!("L{il:02} previous kv"), g.2, c.2);
            self.free.add(&format!("L{il:02} previous score"), g.3, c.3);
        }
        if model::index_source(il) && compress_ratio(il) != 0 {
            self.selections += 1;
            if st.selected() != cpu.selected() {
                self.selection_mismatches += 1;
            }
        }

        let l = &self.layers[&il];
        self.runner.caches.upload(cpu).expect("upload state");
        self.runner.work.residual.write_f32(0, &s.residual);
        self.runner.work.pre.write_f32(0, &s.pre);
        self.runner.pin_cache_rows = true;
        self.runner
            .before_moe(&self.gpu, l, cpu.pos())
            .expect("pinned GPU layer");
        self.runner.pin_cache_rows = false;
        for (name, want) in &s.outputs {
            let got = rd(self.buffer(name), want.len());
            self.pinned.add(&format!("L{il:02} {name}"), &got, want);
        }
    }

    fn buffer(&self, name: &str) -> &Buffer {
        let w = &self.runner.work;
        match name {
            "qr" => &w.qr,
            "heads" => &w.heads,
            "low" => &w.low,
            "block" => &w.block,
            "after_attn" => &w.after_attn,
            "ffn_norm" => &w.ffn_norm,
            _ => unreachable!("{name}"),
        }
    }
}

impl Hooks for Check {
    fn enter(&mut self, il: usize, state: &State, residual: &[f32], pre: &[f32]) {
        if let Some(s) = self.saved.take() {
            self.after(&s, state);
        }
        let Some(l) = self.layers.get(&il) else {
            return;
        };
        self.runner.caches.upload(state).expect("upload state");
        self.runner.work.residual.write_f32(0, residual);
        self.runner.work.pre.write_f32(0, pre);
        self.runner
            .before_moe(&self.gpu, l, state.pos())
            .expect("GPU layer");
        self.saved = Some(Saved {
            il,
            residual: residual.to_vec(),
            pre: pre.to_vec(),
            outputs: Vec::new(),
        });
    }

    fn layer(&mut self, p: &LayerProbe<'_>) {
        let Some(mut s) = self.saved.take() else {
            return;
        };
        let il = p.layer;
        let w = &self.runner.work;
        self.free
            .add(&format!("L{il:02} kv"), &rd(&w.kv, p.kv.len()), p.kv);
        if let Some(lat) = p.latent {
            self.free
                .add(&format!("L{il:02} latent"), &rd(&w.latent, lat.len()), lat);
        }
        for (name, cpu) in [
            ("qr", p.qr),
            ("heads", p.heads),
            ("low", p.low),
            ("block", p.block_attn),
            ("after_attn", p.after_attn),
            ("ffn_norm", p.ffn_norm),
        ] {
            let got = rd(self.buffer(name), cpu.len());
            self.free.add(&format!("L{il:02} {name}"), &got, cpu);
            s.outputs.push((name, cpu.to_vec()));
        }
        self.saved = Some(s);
    }
}

#[test]
fn attention_layers_match_cpu_forward() {
    let gpu = match Context::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping: {e}");
            return;
        }
    };
    let path = match std::env::var_os("DS4_RUST_GGUF") {
        Some(p) => PathBuf::from(p),
        None => PathBuf::from(std::env::var_os("HOME").expect("HOME")).join(".plank/ds41.gguf"),
    };
    if !path.exists() {
        eprintln!("skipping: no GGUF at {}", path.display());
        return;
    }
    let m = Model::open(&path, 4 << 30).expect("open the GGUF");
    let layers = LAYERS
        .iter()
        .map(|&il| (il, AttnLayer::load(&gpu, &m, il).expect("upload layer")))
        .collect();
    let runner = Runner::new(&gpu, CTX as usize).expect("runner");
    let mut check = Check {
        gpu,
        runner,
        layers,
        saved: None,
        free: Worst::default(),
        pinned: Worst::default(),
        selections: 0,
        selection_mismatches: 0,
    };
    let mut state = State::new(CTX);
    for &t in &TOKENS {
        step_hooked(&m, &mut state, t, &mut check).expect("CPU step");
    }
    for (title, w) in [("free", &check.free), ("pinned", &check.pinned)] {
        for (name, (rel, same)) in &w.0 {
            eprintln!(
                "{title:6} {name:24} max rel {rel:.2e}  identical {:.1}%",
                same * 100.0
            );
        }
    }
    eprintln!(
        "selections {} mismatched {}",
        check.selections, check.selection_mismatches
    );
    assert_eq!(check.selection_mismatches, 0, "compressed-row selections");
    for (name, (rel, same)) in &check.free.0 {
        let quantized = ["kv", "window row", "latent", "compressed", "index keys"]
            .iter()
            .any(|q| name.ends_with(q));
        if name.contains("previous") {
            // The pooling inputs are plain f32 matvec outputs.
            assert!(*rel <= 1e-5, "{name}: max rel {rel:.3e}");
        } else if quantized {
            assert!(*same >= MIN_SAME, "{name}: {:.1}% identical", same * 100.0);
        }
    }
    assert_eq!(check.pinned.0.len(), 6 * LAYERS.len(), "pinned quantities");
    for (name, (rel, _)) in &check.pinned.0 {
        assert!(
            *rel <= PINNED_REL,
            "pinned {name}: max rel {rel:.3e} > {PINNED_REL:.0e}"
        );
    }
}
