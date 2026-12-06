// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The routed experts, the shared expert, the router and the Engram
//! injection on Metal against the CPU, with real weights, and whole layers
//! (Engram, attention and experts) against the CPU forward pass.
//!
//! * `routed_experts_match_cpu_through_slots`: six real experts loaded into
//!   an 8-slot `ExpertCache` (so slot index and expert number differ, and a
//!   second set evicts most of the first) against `v41::routed_expert`.
//! * `whole_layers_match_cpu_forward`: layers 0, 1 (Engram), 2, 14 (Engram)
//!   and 20 over 16 positions with an 8-slot cache, so experts are evicted
//!   and re-read at every layer. As in `metal_layer.rs`, a free run from the
//!   CPU's state at the layer's entry must pick the CPU's experts, and a
//!   pinned run (the CPU's cache rows and experts) must match the CPU's
//!   expert block and output streams within [`PINNED_REL`]. The Engram
//!   injection starts from the CPU's streams before it, so it is compared
//!   directly.
//!
//! Skips without a Metal device, ds4's kernel sources or the GGUF
//! (`DS4_RUST_GGUF`, else `~/.plank/ds41.gguf`).

#![cfg(all(feature = "metal", target_os = "macos"))]

use ds4_engine::forward::{Hooks, LayerProbe, State, step_hooked};
use ds4_engine::metal::layer::{AttnLayer, EngramLayer, MoeLayer, Runner};
use ds4_engine::metal::moe::ExpertCache;
use ds4_engine::metal::{Context, ops};
use ds4_engine::model::Model;
use ds4_engine::model::shape::{N_EMBD, N_FF_EXP, SWIGLU_CLAMP};
use ds4_engine::v41;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

const LAYERS: [usize; 5] = [0, 1, 2, 14, 20];
const TOKENS: [u32; 16] = [
    0, 1_270, 9_434, 515, 31_007, 2_200, 77, 10_001, 64_000, 3, 4_096, 12_345, 100, 101, 5_555, 42,
];
const CTX: u32 = 32;
const SLOTS: usize = 8;
/// Bound on a pinned output's max |gpu - cpu| over its peak.
const PINNED_REL: f32 = 2e-2;

fn setup() -> Option<(Arc<Context>, Model)> {
    let gpu = match Context::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping: {e}");
            return None;
        }
    };
    let path = match std::env::var_os("DS4_RUST_GGUF") {
        Some(p) => PathBuf::from(p),
        None => PathBuf::from(std::env::var_os("HOME")?).join(".plank/ds41.gguf"),
    };
    if !path.exists() {
        eprintln!("skipping: no GGUF at {}", path.display());
        return None;
    }
    Some((gpu, Model::open(&path, 4 << 30).expect("open the GGUF")))
}

/// Max |gpu - cpu| over max |cpu|.
fn rel(gpu: &[f32], cpu: &[f32]) -> f32 {
    assert_eq!(gpu.len(), cpu.len(), "lengths");
    let peak = cpu
        .iter()
        .map(|v| v.abs())
        .fold(0.0f32, f32::max)
        .max(1e-30);
    gpu.iter()
        .zip(cpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
        / peak
}

fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            f32::from(u16::try_from(s >> 48).expect("16 bits")) / 32768.0 - 1.0
        })
        .collect()
}

#[test]
fn routed_experts_match_cpu_through_slots() {
    let Some((gpu, m)) = setup() else { return };
    let mut cache = ExpertCache::new(&gpu, &m, SLOTS).expect("cache");
    let il = 3;
    let input = noise(N_EMBD, 5);
    let (xb, out) = (
        gpu.buffer_f32(&input).expect("b"),
        gpu.buffer(N_EMBD * 4).expect("b"),
    );
    let pairs = 6 * N_FF_EXP * 4;
    let (gate_out, up_out, mid) = (
        gpu.buffer(pairs).expect("b"),
        gpu.buffer(pairs).expect("b"),
        gpu.buffer(pairs).expect("b"),
    );
    let (ids, wb) = (gpu.buffer(24).expect("b"), gpu.buffer(24).expect("b"));
    let weights = [0.4f32, 0.3, 0.25, 0.2, 0.15, 0.1];
    for experts in [[383usize, 7, 100, 0, 250, 42], [1, 2, 3, 42, 300, 383]] {
        let slots = cache.ensure(&m, il, &experts).expect("load experts");
        eprintln!("experts {experts:?} in slots {slots:?}");
        let id: Vec<i32> = slots.iter().map(|&s| i32::try_from(s).unwrap()).collect();
        ids.write_i32(0, &id);
        wb.write_f32(0, &weights);
        let mut batch = gpu.batch().expect("batch");
        let (gv, uv, dv) = cache.views();
        ops::routed_experts(
            &mut batch,
            ops::Routed {
                n_embd: N_EMBD,
                n_ff: N_FF_EXP,
                n_used: 6,
                slots: cache.slots(),
                slot_bytes: cache.slot_bytes(),
            },
            out.all(),
            gate_out.all(),
            up_out.all(),
            mid.all(),
            gv,
            uv,
            dv,
            xb.all(),
            ids.all(),
            wb.all(),
            SWIGLU_CLAMP,
        )
        .expect("encode");
        batch.finish().expect("finish");
        let l = &m.layers[il];
        let mut cpu = vec![0.0f32; N_EMBD];
        for (&e, &w) in experts.iter().zip(&weights) {
            v41::routed_expert(
                &mut cpu,
                &input,
                v41::Expert {
                    gate: &m.expert(&l.ffn_gate_exps, e).unwrap(),
                    up: &m.expert(&l.ffn_up_exps, e).unwrap(),
                    down: &m.expert(&l.ffn_down_exps, e).unwrap(),
                    n_ff: N_FF_EXP,
                },
                w,
                SWIGLU_CLAMP,
            );
        }
        let r = rel(&out.read_f32(0, N_EMBD), &cpu);
        eprintln!("routed experts: max rel {r:.2e}");
        assert!(r < 1e-5, "max rel {r:.3e}");
    }
    eprintln!("cache hits {} misses {}", cache.hits, cache.misses);
    assert_eq!(cache.misses, 10, "second set reuses 42 and 383");
}

/// Worst relative difference per quantity.
#[derive(Debug, Default)]
struct Worst(BTreeMap<String, f32>);

impl Worst {
    fn add(&mut self, name: String, gpu: &[f32], cpu: &[f32]) {
        let r = rel(gpu, cpu);
        let e = self.0.entry(name).or_insert(0.0);
        *e = e.max(r);
    }
}

struct Saved {
    il: usize,
    residual: Vec<f32>,
    pre: Vec<f32>,
    selected: Vec<usize>,
    weights: Vec<f32>,
    block_moe: Vec<f32>,
    out: Vec<f32>,
}

struct Layer {
    attn: AttnLayer,
    moe: MoeLayer,
    engram: Option<EngramLayer>,
}

struct Check<'m> {
    gpu: Arc<Context>,
    m: &'m Model,
    runner: Runner,
    cache: ExpertCache,
    layers: BTreeMap<usize, Layer>,
    engram_in: Option<(usize, Vec<f32>, Vec<f32>)>,
    saved: Option<Saved>,
    free: Worst,
    pinned: Worst,
    routes: usize,
    route_mismatches: usize,
}

impl Check<'_> {
    fn pinned_run(&mut self, s: &Saved, cpu: &State, next_pre: &[f32]) {
        let l = &self.layers[&s.il];
        let r = &mut self.runner;
        r.caches.upload(cpu).expect("upload");
        r.work.residual.write_f32(0, &s.residual);
        r.work.pre.write_f32(0, &s.pre);
        r.pin_cache_rows = true;
        r.before_moe(&self.gpu, &l.attn, cpu.pos())
            .expect("pinned attention");
        r.pin_cache_rows = false;
        r.moe(
            &self.gpu,
            self.m,
            &l.moe,
            &mut self.cache,
            Some(&s.selected),
        )
        .expect("pinned experts");
        let il = s.il;
        let w = &self.runner.work;
        self.pinned.add(
            format!("L{il:02} block_moe"),
            &w.block_moe.read_f32(0, N_EMBD),
            &s.block_moe,
        );
        self.pinned.add(
            format!("L{il:02} residual"),
            &w.residual.read_f32(0, s.out.len()),
            &s.out,
        );
        self.pinned.add(
            format!("L{il:02} next pre"),
            &w.pre.read_f32(0, 4),
            next_pre,
        );
    }
}

impl Hooks for Check<'_> {
    fn engram(&mut self, il: usize, residual: &[f32], rows: &[f32]) {
        if self.layers.contains_key(&il) {
            self.engram_in = Some((il, residual.to_vec(), rows.to_vec()));
        }
    }

    fn enter(&mut self, il: usize, state: &State, residual: &[f32], pre: &[f32]) {
        if let Some(s) = self.saved.take() {
            self.pinned_run(&s, state, pre);
        }
        let Some(l) = self.layers.get(&il) else {
            return;
        };
        let r = &mut self.runner;
        r.caches.upload(state).expect("upload state");
        r.work.pre.write_f32(0, pre);
        match (self.engram_in.take(), &l.engram) {
            (Some((eil, before, rows)), Some(e)) if eil == il => {
                r.work.residual.write_f32(0, &before);
                r.engram(&self.gpu, e, &rows).expect("Engram");
                self.free.add(
                    format!("L{il:02} engram residual"),
                    &r.work.residual.read_f32(0, residual.len()),
                    residual,
                );
                // Continue from the CPU's streams, as the free run of the
                // other layers does.
                r.work.residual.write_f32(0, residual);
            }
            (None, None) => r.work.residual.write_f32(0, residual),
            _ => panic!("layer {il}: Engram hook and weights disagree"),
        }
        r.before_moe(&self.gpu, &l.attn, state.pos())
            .expect("GPU attention");
        let route = r
            .moe(&self.gpu, self.m, &l.moe, &mut self.cache, None)
            .expect("GPU experts");
        self.saved = Some(Saved {
            il,
            residual: residual.to_vec(),
            pre: pre.to_vec(),
            selected: route.selected,
            weights: route.weights,
            block_moe: Vec::new(),
            out: Vec::new(),
        });
    }

    fn layer(&mut self, p: &LayerProbe<'_>) {
        let Some(s) = self.saved.as_mut() else {
            return;
        };
        let il = p.layer;
        self.routes += 1;
        if s.selected == p.selected {
            self.free
                .add(format!("L{il:02} route weights"), &s.weights, p.weights);
            let w = &self.runner.work;
            self.free.add(
                format!("L{il:02} free block_moe"),
                &w.block_moe.read_f32(0, N_EMBD),
                p.block_moe,
            );
        } else {
            self.route_mismatches += 1;
            eprintln!(
                "L{il:02}: GPU experts {:?}, CPU {:?}",
                s.selected, p.selected
            );
        }
        s.selected = p.selected.to_vec();
        s.block_moe = p.block_moe.to_vec();
        s.out = p.residual.to_vec();
    }
}

#[test]
fn whole_layers_match_cpu_forward() {
    let Some((gpu, m)) = setup() else { return };
    let layers = LAYERS
        .iter()
        .map(|&il| {
            let l = Layer {
                attn: AttnLayer::load(&gpu, &m, il).expect("attention"),
                moe: MoeLayer::load(&gpu, &m, il).expect("experts"),
                engram: EngramLayer::load(&gpu, &m, il).expect("Engram"),
            };
            (il, l)
        })
        .collect();
    let mut check = Check {
        runner: Runner::new(&gpu, CTX as usize).expect("runner"),
        cache: ExpertCache::new(&gpu, &m, SLOTS).expect("cache"),
        gpu,
        m: &m,
        layers,
        engram_in: None,
        saved: None,
        free: Worst::default(),
        pinned: Worst::default(),
        routes: 0,
        route_mismatches: 0,
    };
    let mut state = State::new(CTX);
    for &t in &TOKENS {
        step_hooked(&m, &mut state, t, &mut check).expect("CPU step");
    }
    for (title, w) in [("free", &check.free), ("pinned", &check.pinned)] {
        for (name, r) in &w.0 {
            eprintln!("{title:6} {name:24} max rel {r:.2e}");
        }
    }
    eprintln!(
        "routes {} mismatched {}; cache hits {} misses {}",
        check.routes, check.route_mismatches, check.cache.hits, check.cache.misses
    );
    assert_eq!(check.route_mismatches, 0, "expert selections");
    assert_eq!(check.pinned.0.len(), 3 * LAYERS.len(), "pinned quantities");
    for (name, r) in check.free.0.iter().chain(&check.pinned.0) {
        // Route weights and the Engram injection are continuous functions
        // of BF16-rounded inputs, like the rest.
        let bound = PINNED_REL;
        assert!(*r <= bound, "{name}: max rel {r:.3e} > {bound:.0e}");
    }
}
