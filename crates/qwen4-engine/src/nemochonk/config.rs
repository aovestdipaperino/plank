// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The `NemoChonk` hyper-parameters, read from the GGUF header as
//! `llama_model_nemochonk::load_arch_hparams` (llama.cpp
//! `src/models/nemochonk.cpp`) reads them, with its refusals.

use crate::error::{Error, Result};
use crate::gguf::{Gguf, Value};

/// A block's token mixer: a gated delta net (`head_count_kv == 0`) or MQA attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mixer {
    Gdn,
    Attn,
}

/// A block's feed-forward half; the payload is the hidden width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ffn {
    None,
    Dense(usize),
    Moe(usize),
}

/// Everything the forward pass needs from the header.
#[derive(Debug, Clone)]
pub struct Config {
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub head_dim: usize,
    /// Hyper-connection streams (`hyper_connection.count`).
    pub n_stream: usize,
    pub rms_eps: f32,
    pub ln_eps: f32,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top_k: usize,
    pub gdn_heads: usize,
    pub gdn_dk: usize,
    pub gdn_dv: usize,
    pub gdn_conv: usize,
    pub householder: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub expert_scale: f32,
    pub latent: usize,
    pub relu_clamp: f32,
    pub mixers: Vec<Mixer>,
    pub ffns: Vec<Ffn>,
}

/// Householder updates per GDN token (`hparams.ssm_householder_count`).
const HOUSEHOLDER: usize = 3;
/// `hparams.relu_clamp`.
const RELU_CLAMP: f32 = 16.0;

fn key(k: &str) -> String {
    format!("{}.{k}", super::ARCH)
}

fn missing(k: &str) -> Error {
    Error::Format(format!("missing or mistyped metadata key {}", key(k)))
}

fn uint(g: &Gguf, k: &str) -> Result<usize> {
    let v = match g.value(&key(k)) {
        Some(Value::U32(v)) => Some(u64::from(*v)),
        Some(Value::U16(v)) => Some(u64::from(*v)),
        Some(Value::U64(v)) => Some(*v),
        Some(Value::I32(v)) => u64::try_from(*v).ok(),
        _ => None,
    };
    v.and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| missing(k))
}

fn float(g: &Gguf, k: &str) -> Result<f32> {
    g.f32(&key(k)).ok_or_else(|| missing(k))
}

/// A per-layer array's first `n` entries; a scalar applies to every layer.
fn per_layer(g: &Gguf, k: &str, n: usize) -> Result<Vec<usize>> {
    if let Some(v) = g.u64s(&key(k)) {
        if v.len() < n {
            return Err(Error::Format(format!(
                "{} has {} entries for {n} blocks",
                key(k),
                v.len()
            )));
        }
        return v[..n]
            .iter()
            .map(|&x| usize::try_from(x).map_err(|_| missing(k)))
            .collect();
    }
    Ok(vec![uint(g, k)?; n])
}

fn refuse(what: &str) -> Error {
    Error::Unsupported(format!("nemochonk: {what}"))
}

impl Config {
    /// Reads the configuration from `g`.
    ///
    /// # Errors
    /// `Error::Format` for a missing key; `Error::Unsupported` for a
    /// configuration `llama.cpp` refuses too.
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let n_layer = uint(g, "block_count")?;
        let n_stream = uint(g, "hyper_connection.count")?;
        let gdn_heads = uint(g, "ssm.group_count")?;
        let gdn_dk = uint(g, "ssm.state_size")?;
        let inner = uint(g, "ssm.inner_size")?;
        let gdn_conv = uint(g, "ssm.conv_kernel")?;
        if gdn_dk != 128 {
            return Err(refuse("ssm.state_size must be 128"));
        }
        if gdn_heads == 0 || inner != 64 * gdn_heads {
            return Err(refuse("ssm.inner_size must be 64 * ssm.group_count"));
        }
        if gdn_conv != 4 {
            return Err(refuse("ssm.conv_kernel must be 4"));
        }
        if n_stream != 3 {
            return Err(refuse("hyper_connection.count must be 3"));
        }
        if uint(g, "expert_gating_func")? != 2 {
            return Err(refuse("expert_gating_func must be sigmoid"));
        }
        if uint(g, "expert_shared_count")? != 1 {
            return Err(refuse("expert_shared_count must be 1"));
        }
        if g.str(&key("router_bias_space")) != Some("score") {
            return Err(refuse("router_bias_space must be \"score\""));
        }
        let kv = per_layer(g, "attention.head_count_kv", n_layer)?;
        let ff = per_layer(g, "feed_forward_length", n_layer)?;
        let ffe = per_layer(g, "expert_feed_forward_length", n_layer)?;
        let mixers = kv
            .iter()
            .map(|&h| if h == 0 { Mixer::Gdn } else { Mixer::Attn })
            .collect();
        let ffns = ff
            .iter()
            .zip(&ffe)
            .map(|(&d, &e)| {
                if e > 0 {
                    Ffn::Moe(e)
                } else if d > 0 {
                    Ffn::Dense(d)
                } else {
                    Ffn::None
                }
            })
            .collect();
        Ok(Self {
            n_embd: uint(g, "embedding_length")?,
            n_layer,
            n_vocab: uint(g, "vocab_size")?,
            n_head: uint(g, "attention.head_count")?,
            head_dim: uint(g, "attention.key_length")?,
            n_stream,
            rms_eps: float(g, "attention.layer_norm_rms_epsilon")?,
            ln_eps: float(g, "attention.layer_norm_epsilon")?,
            idx_heads: uint(g, "attention.indexer.head_count")?,
            idx_dim: uint(g, "attention.indexer.key_length")?,
            idx_top_k: uint(g, "attention.indexer.top_k")?,
            gdn_heads,
            gdn_dk,
            gdn_dv: inner / gdn_heads,
            gdn_conv,
            householder: HOUSEHOLDER,
            n_expert: uint(g, "expert_count")?,
            n_expert_used: uint(g, "expert_used_count")?,
            expert_scale: float(g, "expert_weights_scale")?,
            latent: uint(g, "moe_latent_size")?,
            relu_clamp: RELU_CLAMP,
            mixers,
            ffns,
        })
    }

    /// Channels through the GDN short convolution: `heads * (dk + r * (dk + dv))`.
    #[must_use]
    pub fn gdn_channels(&self) -> usize {
        self.gdn_heads * (self.gdn_dk + self.householder * (self.gdn_dk + self.gdn_dv))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::testgguf::Builder;

    /// A 4-block toy header with every key `from_gguf` reads.
    pub(crate) fn toy() -> Builder {
        let a = super::super::ARCH;
        Builder::new()
            .kv_u32(&format!("{a}.block_count"), 4)
            .kv_u32(&format!("{a}.embedding_length"), 64)
            .kv_u32(&format!("{a}.vocab_size"), 32)
            .kv_u32(&format!("{a}.attention.head_count"), 2)
            .kv_i32s(&format!("{a}.attention.head_count_kv"), &[0, 1, 0, 0])
            .kv_u32(&format!("{a}.attention.key_length"), 16)
            .kv_f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-6)
            .kv_f32(&format!("{a}.attention.layer_norm_epsilon"), 1e-5)
            .kv_u32(&format!("{a}.attention.indexer.head_count"), 2)
            .kv_u32(&format!("{a}.attention.indexer.key_length"), 8)
            .kv_u32(&format!("{a}.attention.indexer.top_k"), 16)
            .kv_u32(&format!("{a}.ssm.group_count"), 2)
            .kv_u32(&format!("{a}.ssm.state_size"), 128)
            .kv_u32(&format!("{a}.ssm.inner_size"), 128)
            .kv_u32(&format!("{a}.ssm.conv_kernel"), 4)
            .kv_u32(&format!("{a}.expert_count"), 4)
            .kv_u32(&format!("{a}.expert_used_count"), 2)
            .kv_f32(&format!("{a}.expert_weights_scale"), 2.5)
            .kv_u32(&format!("{a}.moe_latent_size"), 8)
            .kv_u32s(&format!("{a}.feed_forward_length"), &[8, 0, 0, 0])
            .kv_u32s(&format!("{a}.expert_feed_forward_length"), &[0, 16, 0, 16])
            .kv_u32(&format!("{a}.hyper_connection.count"), 3)
            .kv_u32(&format!("{a}.expert_gating_func"), 2)
            .kv_u32(&format!("{a}.expert_shared_count"), 1)
            .kv_string(&format!("{a}.router_bias_space"), "score")
    }

    fn parse(b: Builder) -> Gguf {
        Gguf::parse(std::io::Cursor::new(b.build())).expect("parse")
    }

    #[test]
    fn mixers_and_ffns_follow_the_per_layer_arrays() {
        let c = Config::from_gguf(&parse(toy())).expect("config");
        assert_eq!(c.mixers, [Mixer::Gdn, Mixer::Attn, Mixer::Gdn, Mixer::Gdn]);
        assert_eq!(
            c.ffns,
            [Ffn::Dense(8), Ffn::Moe(16), Ffn::None, Ffn::Moe(16)]
        );
        assert_eq!((c.gdn_dv, c.householder), (64, 3));
        assert_eq!(c.gdn_channels(), 2 * (128 + 3 * 192));
        assert!((c.expert_scale - 2.5).abs() < f32::EPSILON);
    }

    #[test]
    fn unsupported_shapes_are_refused() {
        let a = super::super::ARCH;
        let bad = toy().kv_u32(&format!("{a}.ssm.conv_kernel"), 5);
        // The later duplicate key wins in the map, so the refusal fires.
        assert!(matches!(
            Config::from_gguf(&parse(bad)),
            Err(Error::Unsupported(_))
        ));
        let bad = toy().kv_string(&format!("{a}.router_bias_space"), "logit");
        assert!(matches!(
            Config::from_gguf(&parse(bad)),
            Err(Error::Unsupported(_))
        ));
    }
}
