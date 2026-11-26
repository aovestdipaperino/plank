//! Opens the real model files. Ignored by default: set `INKLING_MAINLINE_GGUF`
//! and `INKLING_UNSLOTH_GGUF` and run with `-- --ignored`.

#![cfg(feature = "candle")]

use std::path::PathBuf;

use flint_engine::file::GgufFile;
use inkling_engine::{Layout, weights::Weights};

fn path(var: &str) -> PathBuf {
    PathBuf::from(std::env::var(var).unwrap_or_else(|_| panic!("set {var} to run this test")))
}

fn open(var: &str) -> (GgufFile, Weights) {
    let f = GgufFile::open(&path(var)).expect("open");
    let w = Weights::new(f.header.clone()).expect("every tensor resolves with the right dims");
    (f, w)
}

#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF (ggml-org Inkling-2-Mini-Q8_0.gguf)"]
fn the_mainline_file_resolves() {
    let (f, w) = open("INKLING_MAINLINE_GGUF");
    assert_eq!(w.cfg.layout, Layout::Mainline);
    assert_eq!(w.cfg.physical_layers, 24);
    assert_eq!(
        w.info(0, inkling_engine::layout::LayerTensor::AttnQ)
            .unwrap()
            .ggml_type,
        8
    );
    assert_eq!(
        f.header.tensor("blk.5.attn_res_query.weight").unwrap().dims,
        vec![2304, 3]
    );
    assert_eq!(
        f.header.tensor("blk.5.attn_rel_bias.weight").unwrap().dims,
        vec![16, 1024]
    );
}

#[test]
#[ignore = "needs INKLING_UNSLOTH_GGUF (unsloth Inkling-2-Mini-UD-Q8_K_XL.gguf)"]
fn the_unsloth_file_resolves() {
    let (f, w) = open("INKLING_UNSLOTH_GGUF");
    assert_eq!(w.cfg.layout, Layout::Unsloth);
    assert_eq!(w.cfg.physical_layers, 24);
    assert_eq!(
        w.info(0, inkling_engine::layout::LayerTensor::AttnQ)
            .unwrap()
            .ggml_type,
        30
    );
    // flint's loader reads the NVFP4 experts with their per-expert scale
    let gu = f
        .nv_weight("blk.0.ffn_gate_up_exps")
        .expect("NVFP4 weight with its .scale");
    assert_eq!(gu.experts(), 128);
    assert_eq!(
        f.header.tensor("blk.5.attn_res_query.weight").unwrap().dims,
        vec![2304, 3]
    );
    assert_eq!(
        f.header.tensor("blk.5.attn_rel_bias.weight").unwrap().dims,
        vec![16, 1024]
    );
}

#[test]
#[ignore = "needs INKLING_UNSLOTH_GGUF"]
fn the_unsloth_file_is_not_the_mainline_layout_and_says_so() {
    // A mainline-only tensor must be absent: the loader finds the layout from
    // the architecture, not from guessing at tensor names.
    let (f, _w) = open("INKLING_UNSLOTH_GGUF");
    assert!(f.header.tensor("blk.6.loop_q_ctrl_down.weight").is_err());
    assert!(f.header.tensor("blk.6.loop_attn_down.weight").is_ok());
    assert!(f.header.tensor("loop_res_query.weight").is_ok());
}

#[test]
#[ignore = "needs INKLING_MAINLINE_GGUF"]
fn every_mainline_tensor_is_mapped() {
    let (_f, w) = open("INKLING_MAINLINE_GGUF");
    assert_eq!(w.cfg.slots, 48);
    assert!(w.unmapped().is_empty(), "unmapped: {:?}", w.unmapped());
}

#[test]
#[ignore = "needs INKLING_UNSLOTH_GGUF"]
fn every_unsloth_tensor_is_mapped() {
    let (_f, w) = open("INKLING_UNSLOTH_GGUF");
    assert_eq!(w.cfg.slots, 48);
    assert!(w.unmapped().is_empty(), "unmapped: {:?}", w.unmapped());
}
