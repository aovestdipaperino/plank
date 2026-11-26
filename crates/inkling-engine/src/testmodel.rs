//! A tiny synthetic Inkling for model-free tests: 8 physical layers (1, 4
//! and 7 full attention), residual blocks of 2, a core `[2, 6)` run 3 times
//! (16 slots; the core pushes blocks at layers 2 and 4, so the message bank
//! holds one block plus the pass output, as in the real model), a tail of
//! layers 6 and 7, a sliding window of 3, a relative extent of 4 (different
//! from the window, so a layer that reads the wrong one fails) and a
//! log-scale floor of 2, so the window, the pad row and `tau` all engage
//! within a few tokens. Four heads over two kv heads, so the head grouping
//! and the per-head clip scales are exercised, and clip thresholds of 0.5,
//! low enough that the Q, K and R clips all fire. Mainline layout, every
//! tensor F32.

use flint_engine::gguf::{GGML_F32, Value};
use flint_engine::testgguf::Builder;

use crate::config::{InklingConfig, Layout};
use crate::layout::{Global, LayerTensor, global_name, name};
use crate::reflayer0::tests::Synth;
use crate::weights::{expected_dims, layer_tensors, loop_tensors};

pub(crate) fn tiny_model_cfg() -> InklingConfig {
    InklingConfig {
        layout: Layout::Mainline,
        physical_layers: 8,
        hidden: 8,
        heads: 4,
        kv_heads: 2,
        head_dim: 4,
        experts: 4,
        experts_used: 2,
        expert_ffn: 4,
        vocab_padded: 12,
        vocab: 10,
        rms_eps: 1e-6,
        qk_clip: 0.5,
        relative_clip: 0.5,
        n_relative: 2,
        relative_extent: 4,
        sliding_window: 3,
        swa: vec![true, false, true, true, false, true, true, false],
        conv_len: 3,
        attn_res_block: 2,
        situ_beta: 4.0,
        situ_linear_beta: 25.0,
        weights_scale: 2.0,
        softcap: 30.0,
        log_scale_floor: 2,
        log_scale_alpha: 0.5,
        loop_start: 2,
        loop_end: 6,
        passes: 3,
        gate_rank: 2,
        context_length: 512,
        slots: 16,
    }
}

/// Deterministic values in [-0.5, 0.5), different for every `salt`.
#[expect(clippy::cast_precision_loss, reason = "24-bit fractions")]
pub(crate) fn vals(n: usize, salt: u64) -> Vec<f32> {
    (0..n as u64)
        .map(|i| {
            let x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ salt.wrapping_mul(0xC2B2_AE3D_27D4_EB4F).rotate_left(17);
            let x = x ^ (x >> 29);
            ((x >> 40) as f32) / ((1u64 << 24) as f32) - 0.5
        })
        .collect()
}

/// Every tensor the forward pass reads, sized from `c`: norms and clip
/// scales near 1, everything else from [`vals`].
pub(crate) fn synth_model(c: &InklingConfig) -> Synth {
    use LayerTensor as T;
    let mut s = Synth {
        t: std::collections::HashMap::new(),
    };
    let (hid, vp) = (c.hidden, c.vocab_padded);
    s.set(
        global_name(Global::TokenEmbd),
        &[hid, vp],
        vals(hid * vp, 1),
    );
    s.set(global_name(Global::Output), &[hid, vp], vals(hid * vp, 2));
    for (salt, g) in [Global::TokenEmbdNorm, Global::OutputNorm]
        .into_iter()
        .enumerate()
    {
        let v = vals(hid, 3 + salt as u64)
            .iter()
            .map(|x| 1.0 + 0.2 * x)
            .collect();
        s.set(global_name(g), &[hid], v);
    }
    s.set(global_name(Global::OutputResQuery), &[hid], vals(hid, 5));
    for layer in 0..c.physical_layers {
        for (i, t) in layer_tensors(c, layer).unwrap().into_iter().enumerate() {
            let dims: Vec<usize> = expected_dims(c, layer, t)
                .unwrap()
                .iter()
                .map(|d| usize::try_from(*d).unwrap())
                .collect();
            let n: usize = dims.iter().product();
            let salt = 100 + 50 * layer as u64 + i as u64;
            let v = match t {
                T::AttnNorm
                | T::AttnQInpNorm
                | T::AttnKInpNorm
                | T::AttnVInpNorm
                | T::FfnNorm
                | T::AttnQClip
                | T::AttnRelClip => vals(n, salt).iter().map(|x| 1.0 + 0.2 * x).collect(),
                _ => vals(n, salt),
            };
            s.set(&name(c.layout, layer, t), &dims, v);
        }
        for (i, (n, dims)) in loop_tensors(c, layer).into_iter().enumerate() {
            let dims: Vec<usize> = dims.iter().map(|d| usize::try_from(*d).unwrap()).collect();
            let count: usize = dims.iter().product();
            s.set(&n, &dims, vals(count, 5000 + 50 * layer as u64 + i as u64));
        }
    }
    s
}

/// A GGUF holding `c` as metadata and every tensor of `s` as F32, so the
/// config reader, `Weights::new` and `GgufFile` see the tiny model as they
/// see a real one.
pub(crate) fn gguf_bytes(c: &InklingConfig, s: &Synth) -> Vec<u8> {
    let arch = "inkling2_loop";
    let key = |leaf: &str| format!("{arch}.{leaf}");
    let int = |n: usize| Value::U32(u32::try_from(n).unwrap());
    let float = Value::F32;
    let per_layer = |v: usize| {
        Value::Array(vec![
            Value::I32(i32::try_from(v).unwrap());
            c.physical_layers
        ])
    };
    let mut builder = Builder::new()
        .kv("general.architecture", &Value::Str(arch.into()))
        .kv(&key("block_count"), &int(c.physical_layers))
        .kv(&key("context_length"), &int(c.context_length))
        .kv(&key("embedding_length"), &int(c.hidden))
        .kv(&key("feed_forward_length"), &int(c.expert_ffn))
        .kv(&key("attention.head_count"), &per_layer(c.heads))
        .kv(&key("attention.head_count_kv"), &per_layer(c.kv_heads))
        .kv(&key("attention.layer_norm_rms_epsilon"), &float(c.rms_eps))
        .kv(&key("attention.key_length"), &int(c.head_dim))
        .kv(&key("attention.value_length"), &int(c.head_dim))
        .kv(&key("expert_count"), &int(c.experts))
        .kv(&key("expert_used_count"), &int(c.experts_used))
        .kv(&key("expert_feed_forward_length"), &int(c.expert_ffn))
        .kv(&key("vocab_size"), &int(c.vocab_padded))
        .kv(&key("vocab_size_unpadded"), &int(c.vocab))
        .kv(&key("attention.sliding_window"), &int(c.sliding_window))
        .kv(
            &key("attention.sliding_window_pattern"),
            &Value::Array(c.swa.iter().map(|on| Value::Bool(*on)).collect()),
        )
        .kv(&key("shortconv.l_cache"), &int(c.conv_len))
        .kv(&key("expert_weights_scale"), &float(c.weights_scale))
        .kv(&key("activation.situ_beta"), &float(c.situ_beta))
        .kv(
            &key("activation.situ_linear_beta"),
            &float(c.situ_linear_beta),
        )
        .kv(&key("attn_res.block_size"), &int(c.attn_res_block))
        .kv(&key("final_logit_softcapping"), &float(c.softcap))
        .kv(&key("attention.relative_length"), &int(c.n_relative))
        .kv(&key("attention.relative_extent"), &int(c.relative_extent))
        .kv(&key("attention.qk_clip"), &float(c.qk_clip))
        .kv(&key("attention.relative_clip"), &float(c.relative_clip))
        .kv(&key("attention.log_scale_floor"), &int(c.log_scale_floor))
        .kv(&key("attention.log_scale_alpha"), &float(c.log_scale_alpha))
        .kv(&key("loop.start"), &int(c.loop_start))
        .kv(&key("loop.end"), &int(c.loop_end))
        .kv(&key("loop.count"), &int(c.passes))
        .kv(&key("loop.gate_rank"), &int(c.gate_rank));
    let mut names: Vec<&String> = s.t.keys().collect();
    names.sort();
    for tname in names {
        let (dims, values) = &s.t[tname];
        let dims: Vec<u64> = dims.iter().map(|d| *d as u64).collect();
        let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        builder = builder.tensor(tname, &dims, GGML_F32, &bytes);
    }
    builder.bytes()
}

#[test]
fn the_tiny_model_round_trips_through_a_gguf() {
    use flint_engine::gguf::Header;
    let c = tiny_model_cfg();
    let bytes = gguf_bytes(&c, &synth_model(&c));
    let w = crate::weights::Weights::new(Header::parse(&bytes).unwrap()).unwrap();
    assert_eq!(w.cfg, c);
    assert!(w.unmapped().is_empty(), "{:?}", w.unmapped());
}
