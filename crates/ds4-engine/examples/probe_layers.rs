// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Writes the Rust forward pass's per-layer tensors in the format of
//! `tools/ds4-logits-probe` (`r-<case>-<pos>.bin` instead of `c-...`), for
//! comparing the two layer by layer.
//!
//! With `FORCE=1` in the environment the run reads the C's `c-<case>-<pos>.bin`
//! from the same directory and adopts its discrete decisions (expert choices,
//! FP8 raw rows, FP4 compressed rows), so what still differs is the
//! continuous math alone.
//!
//! Usage: `cargo run --release -p ds4-engine --example probe_layers -- <model.gguf> <out-dir> <case> <token>...`

use ds4_engine::forward::{Hooks, LayerProbe, State, step_hooked};
use ds4_engine::model::{DEFAULT_CACHE_BYTES, Model};
use std::io::Write;

const E: usize = 5120;
const H: usize = 4 * E;
/// Floats per layer record of the probe format.
const PER: usize = E * 3 + H * 2 + 12 + 1280 + 512 + 512 + 32768 + 8192;

fn put(out: &mut Vec<u8>, v: &[f32]) {
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

struct Probe {
    buf: Vec<u8>,
    pos: usize,
    /// Force only the expert choices, not the cache rows.
    experts_only: bool,
    /// The C's records, when forcing.
    c: Option<Vec<f32>>,
}

impl Probe {
    fn c_slice(&self, il: usize, off: usize, n: usize) -> Option<&[f32]> {
        self.c
            .as_ref()
            .map(|c| &c[il * PER + off..il * PER + off + n])
    }
}

impl Hooks for Probe {
    fn kv(&mut self, il: usize, kv: &mut [f32]) {
        let pos = self.pos;
        let only = self.experts_only;
        if let Some(c) = self.c_slice(il, E * 3 + H * 2 + 12 + 1280, 512) {
            report("kv", pos, il, kv, c);
            if !only {
                kv.copy_from_slice(c);
            }
        }
    }
    fn latent(&mut self, il: usize, latent: &mut [f32]) {
        let pos = self.pos;
        let only = self.experts_only;
        if let Some(c) = self.c_slice(il, E * 3 + H * 2 + 12 + 1280 + 512, 512) {
            report("latent", pos, il, latent, c);
            if !only {
                latent.copy_from_slice(c);
            }
        }
    }
    fn experts(&mut self, il: usize, selected: &mut Vec<usize>) {
        let pos = self.pos;
        if let Some(c) = self.c_slice(il, E * 3 + H * 2, 6) {
            let want: Vec<usize> = c
                .iter()
                .map(|v| usize::try_from(v.to_bits()).expect("id"))
                .collect();
            let mut a = selected.clone();
            let mut b = want.clone();
            a.sort_unstable();
            b.sort_unstable();
            if a != b {
                eprintln!("pos {pos} L{il} experts rust {a:?} c {b:?}");
            }
            *selected = want;
        }
    }
    fn layer(&mut self, p: &LayerProbe<'_>) {
        let buf = &mut self.buf;
        put(buf, p.block_attn);
        put(buf, p.after_attn);
        put(buf, p.ffn_norm);
        put(buf, p.block_moe);
        put(buf, p.residual);
        for &e in p.selected {
            buf.extend_from_slice(&i32::try_from(e).expect("expert").to_le_bytes());
        }
        put(buf, p.weights);
        put(buf, p.qr);
        put(buf, p.kv);
        put(buf, p.latent.unwrap_or(&[0.0; 512]));
        put(buf, p.heads);
        put(buf, p.low);
    }
}

/// Prints how a Rust cache row differs from the C's before it is replaced.
fn report(what: &str, pos: usize, il: usize, rust: &[f32], c: &[f32]) {
    let diff: Vec<(usize, f32, f32)> = rust
        .iter()
        .zip(c)
        .enumerate()
        .filter(|(_, (a, b))| a.to_bits() != b.to_bits())
        .map(|(i, (&a, &b))| (i, a, b))
        .collect();
    if !diff.is_empty() {
        let show: Vec<String> = diff
            .iter()
            .take(6)
            .map(|(i, a, b)| format!("[{i}] {a} vs {b}"))
            .collect();
        eprintln!(
            "pos {pos} L{il} {what}: {} of {} differ: {}",
            diff.len(),
            rust.len(),
            show.join(", ")
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 4 {
        eprintln!("usage: probe_layers <model.gguf> <out-dir> <case> <token>...");
        std::process::exit(2);
    }
    let force = std::env::var_os("FORCE").is_some();
    let experts_only = std::env::var("FORCE").is_ok_and(|v| v == "experts");
    let model = Model::open(std::path::Path::new(&args[0]), DEFAULT_CACHE_BYTES).expect("open");
    let mut state = State::new(512);
    for (pos, tok) in args[3..].iter().enumerate() {
        let token: u32 = tok.parse().expect("token id");
        let c = force.then(|| {
            let b = std::fs::read(format!("{}/c-{}-{pos}.bin", args[1], args[2])).expect("c dump");
            b.as_chunks::<4>()
                .0
                .iter()
                .map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                .collect()
        });
        let mut probe = Probe {
            buf: Vec::new(),
            pos,
            experts_only,
            c,
        };
        let logits = step_hooked(&model, &mut state, token, &mut probe).expect("step");
        put(&mut probe.buf, &logits);
        let path = format!("{}/r-{}-{pos}.bin", args[1], args[2]);
        std::fs::File::create(&path)
            .and_then(|mut f| f.write_all(&probe.buf))
            .expect("write");
        eprintln!("wrote {path}");
    }
}
