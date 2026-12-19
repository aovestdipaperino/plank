// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

mod nemochonk_common;

use qwen4_engine::nemochonk::config::{Ffn, Mixer};

#[test]
fn the_real_file_binds_with_the_expected_layout() {
    let Some(path) = nemochonk_common::gguf() else {
        return;
    };
    let m = qwen4_engine::nemochonk::model::Model::open(&path).expect("open");
    let c = m.config();
    assert_eq!((c.n_layer, c.n_embd, c.n_vocab), (40, 3072, 262_144));
    let attn: Vec<usize> = (0..40).filter(|&i| c.mixers[i] == Mixer::Attn).collect();
    assert_eq!(attn, [3, 7, 12, 17, 22, 27, 32, 36]);
    let none: Vec<usize> = (0..40).filter(|&i| c.ffns[i] == Ffn::None).collect();
    assert_eq!(none, [2, 6, 11, 16, 21, 26, 31, 35]);
    assert_eq!(c.ffns[0], Ffn::Dense(12_288));
    assert_eq!(c.ffns[4], Ffn::Moe(4096));
    assert_eq!(c.gdn_channels(), 16_896);
}
