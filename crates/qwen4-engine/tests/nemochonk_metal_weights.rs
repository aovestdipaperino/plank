// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `metal::nemochonk::weights` on the Metal-shaped toy
//! (`nemochonk::toy::ToyShape::METAL`): tensors land in Metal byte for byte
//! (or as the CPU's f32 values for BF16), straight from the file, without
//! filling the CPU model's lazy caches.
//!
//! These read shared buffers back on the CPU and dispatch no kernel, so they
//! are exact on any GPU, paravirtual included. Skips without a Metal device.
//! Run with `--test-threads=1`.

#![cfg(all(feature = "metal", target_os = "macos"))]

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use qwen4_engine::Error;
use qwen4_engine::metal::Context;
use qwen4_engine::metal::nemochonk::weights::{self, FfnRes, MixerRes};
use qwen4_engine::nemochonk::model::{MixerW, Model};
use qwen4_engine::nemochonk::toy::{self, ToyDims};
use qwen4_engine::quant::bf16;
use qwen4_engine::qwen4::model::WType;

/// The shared context, or `None` without a Metal device. Any other
/// `Context::new` error (a library that fails to compile) panics.
fn ctx() -> Option<Arc<Context>> {
    static CTX: OnceLock<Option<Arc<Context>>> = OnceLock::new();
    CTX.get_or_init(|| match Context::new() {
        Ok(c) => Some(c),
        Err(Error::Unsupported(e)) if e == "no Metal device" => {
            eprintln!("skipping NemoChonk Metal weight tests: {e}");
            None
        }
        Err(e) => panic!("Metal context: {e}"),
    })
    .clone()
}

/// A per-test METAL toy under the temp dir, removed on drop.
struct TempToy(PathBuf);

impl TempToy {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!(
            "nemochonk_metal_weights_{tag}_{}.gguf",
            std::process::id()
        ));
        toy::write_with(&p, &ToyDims::metal()).expect("write toy");
        Self(p)
    }
}

impl Drop for TempToy {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).ok();
    }
}

fn file_bytes(m: &Model, t: &qwen4_engine::nemochonk::model::Tensor) -> Vec<u8> {
    let mut b = vec![0u8; usize::try_from(t.byte_len()).expect("small")];
    m.read_tensor_at(t, &mut b, 0).expect("read file");
    b
}

#[test]
fn loads_the_metal_toy_and_reads_back_three_tensors() {
    let Some(ctx) = ctx() else { return };
    let toy = TempToy::new("three");
    let m = Model::open(&toy.0).expect("open toy");
    let w = weights::load(&ctx, &m, 0).expect("load");
    assert_eq!(w.layers.len(), m.config().n_layer);
    assert_eq!(w.bytes(), weights::plan(&m).total);

    // Q8_0, byte for byte: block 0's fused GDN `wqkv` starts with `attn_q`.
    let MixerW::Gdn(gdn) = &m.layer(0).mixer else {
        panic!("block 0 is GDN")
    };
    let MixerRes::Gdn(gr) = &w.layers[0].mixer else {
        panic!("block 0 is GDN on Metal")
    };
    let qwen4_engine::metal::nemochonk::weights::QkvRes::Fused(wqkv) = &gr.qkv else {
        panic!("matching Q8_0 GDN q/k/v fuse into one buffer")
    };
    assert_eq!((gdn.wq.ty, wqkv.ty), (WType::Q8_0, WType::Q8_0));
    assert_eq!(
        (wqkv.cols, wqkv.rows),
        (gdn.wq.cols(), gdn.wq.rows() + gdn.wk.rows() + gdn.wv.rows())
    );
    let want = file_bytes(&m, &gdn.wq);
    assert_eq!(wqkv.buf.read_bytes(0, want.len()), want);

    // MXFP4 experts, byte for byte: block 2's `ffn_down_exps`.
    let FfnRes::Moe(moe) = &w.layers[2].ffn else {
        panic!("block 2 is MoE on Metal")
    };
    let qwen4_engine::nemochonk::model::FfnW::Moe(cpu_moe) = &m.layer(2).ffn else {
        panic!("block 2 is MoE")
    };
    assert_eq!(moe.down_exps.ty, WType::Mxfp4);
    let want = file_bytes(&m, &cpu_moe.down_exps);
    assert_eq!(moe.down_exps.buf.read_bytes(0, want.len()), want);

    // BF16 to f32, bit for bit as the CPU converts it: block 2's
    // `indexer.proj`.
    let MixerW::Attn(attn) = &m.layer(2).mixer else {
        panic!("block 2 is attention")
    };
    let MixerRes::Attn(ar) = &w.layers[2].mixer else {
        panic!("block 2 is attention on Metal")
    };
    assert_eq!(
        (attn.idx_proj.ty, ar.idx_proj.ty),
        (WType::Bf16, WType::F32)
    );
    let n_vals = attn.idx_proj.n_elems();
    let mut want = vec![0.0f32; n_vals];
    bf16::dequant_row(&file_bytes(&m, &attn.idx_proj), &mut want);
    let got = ar.idx_proj.buf.read_f32(0, n_vals);
    assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    // The 3x3 BF16 hyper-connection mix, converted the same way.
    let mix = &m.layer(2).attn_write.mix;
    assert_eq!(mix.ty, WType::Bf16);
    let mut want = vec![0.0f32; 9];
    bf16::dequant_row(&file_bytes(&m, mix), &mut want);
    assert_eq!(w.layers[2].attn_write.mix.read_f32(0, 9), want);

    // F32 as is: block 0's `attn_norm`, and the 3-value `hc_head_read`,
    // whose 16-byte buffer has a zeroed tail past its 12 bytes.
    let norm = &m.layer(0).attn_read.norm;
    assert_eq!(norm.ty, WType::F32);
    let want = file_bytes(&m, norm);
    assert_eq!(w.layers[0].attn_read.norm.read_bytes(0, want.len()), want);
    let want = file_bytes(&m, m.head_read());
    assert_eq!(want.len(), 12);
    assert_eq!(w.head_read.read_bytes(0, 16)[..12], want[..]);
    assert_eq!(w.head_read.read_bytes(12, 4), [0; 4]);

    // The embedding stays host-side and reads as the CPU's.
    let n_embd = m.config().n_embd;
    let (mut got, mut want) = (vec![0.0f32; n_embd], vec![0.0f32; n_embd]);
    for tok in [0u32, 1, 77, 319] {
        w.embd.row(tok, &mut got).expect("row");
        m.embedding(tok, &mut want).expect("cpu row");
        assert_eq!(got, want, "token {tok}");
    }
    assert!(w.embd.row(320, &mut got).is_err());
    assert_eq!(m.resident_bytes(), 0, "nothing filled the CPU caches");
}

#[test]
fn loading_does_not_touch_the_cpu_model_caches() {
    let Some(ctx) = ctx() else { return };
    let toy = TempToy::new("caches");
    let m = Model::open(&toy.0).expect("open toy");
    assert_eq!(m.resident_bytes(), 0);
    let w = weights::load(&ctx, &m, 0).expect("load");
    assert_eq!(m.resident_bytes(), 0, "load went through the CPU caches");
    assert!(w.bytes() > 0);
    // The counter works: one CPU `rows()` fills exactly that tensor.
    m.rows(m.output()).expect("rows");
    assert_eq!(m.resident_bytes(), m.output().byte_len());
}

/// The shipped model's upload plan, from its header alone (no weight is
/// read): the largest tensor against `maxBufferLength` and the total against
/// `recommendedMaxWorkingSetSize`, printed for the record.
#[test]
#[ignore = "long: opens the NemoChonk GGUF header"]
fn the_shipped_model_plan_fits_this_device() {
    let Some(ctx) = ctx() else { return };
    let path = std::env::var_os("NEMOCHONK_GGUF").map_or_else(
        || {
            PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
                .join(".plank/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf")
        },
        PathBuf::from,
    );
    if !path.exists() {
        eprintln!("skipped: no NemoChonk GGUF");
        return;
    }
    let m = Model::open(&path).expect("open header");
    let p = weights::plan(&m);
    let max_buf = ctx.max_buffer_len() as u64;
    let ws = ctx.recommended_working_set();
    eprintln!(
        "plan: total {} bytes, largest {} ({} bytes); device {}: maxBufferLength {max_buf}, \
         recommendedMaxWorkingSetSize {ws}",
        p.total,
        p.largest,
        p.largest_bytes,
        ctx.device_name()
    );
    assert_eq!(p.largest_bytes, 855_638_016);
    assert_eq!(m.token_embd().byte_len(), 855_638_016);
    assert!(p.largest_bytes <= max_buf, "{p:?} vs {max_buf}");
    assert!(p.total <= ws, "{p:?} vs working set {ws}");
    assert_eq!(m.resident_bytes(), 0);
}
