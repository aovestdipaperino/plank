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
    /// `context_length` (llama.cpp `n_ctx_train`): the longest sequence the
    /// forward pass accepts.
    pub n_ctx: usize,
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
    /// `ssm.decay_min`: the GDN log-decay floor, applied only when negative
    /// (`0.0` when the key is absent).
    pub decay_min: f32,
    pub mixers: Vec<Mixer>,
    pub ffns: Vec<Ffn>,
}

/// Householder updates per GDN token (`hparams.ssm_householder_count`).
const HOUSEHOLDER: usize = 3;
/// `hparams.relu_clamp`.
const RELU_CLAMP: f32 = 16.0;
/// Upper bound on `block_count`, checked before any per-layer allocation.
const MAX_LAYERS: usize = 4096;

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

/// The per-block mixers and feed-forwards, with `load_arch_hparams`'s
/// per-block refusals. `moe` is `[expert_count, expert_used_count, moe_latent_size]`.
fn layers(
    heads: &[usize],
    kv: &[usize],
    ff: &[usize],
    ffe: &[usize],
    n_head: usize,
    moe: [usize; 3],
) -> Result<(Vec<Mixer>, Vec<Ffn>)> {
    let [n_expert, n_expert_used, latent] = moe;
    let n_layer = kv.len();
    let mut mixers = Vec::with_capacity(n_layer);
    for (il, &h) in kv.iter().enumerate() {
        mixers.push(match h {
            0 => Mixer::Gdn,
            1 => {
                if heads[il] != n_head {
                    return Err(refuse(&format!(
                        "block {il}: attention head count {} differs from {n_head}",
                        heads[il]
                    )));
                }
                Mixer::Attn
            }
            _ => {
                return Err(refuse(&format!(
                    "block {il}: {} is {h}, must be 0 (GDN) or 1 (MQA)",
                    key("attention.head_count_kv")
                )));
            }
        });
    }
    let mut ffns = Vec::with_capacity(n_layer);
    for (il, (&d, &e)) in ff.iter().zip(ffe).enumerate() {
        ffns.push(if e > 0 {
            if n_expert_used == 0 || n_expert_used > n_expert {
                return Err(refuse(&format!(
                    "block {il}: {} must be in 1..={n_expert}",
                    key("expert_used_count")
                )));
            }
            if latent == 0 {
                return Err(refuse(&format!(
                    "block {il}: {} must be nonzero",
                    key("moe_latent_size")
                )));
            }
            Ffn::Moe(e)
        } else if d > 0 {
            Ffn::Dense(d)
        } else {
            Ffn::None
        });
    }
    Ok((mixers, ffns))
}

/// The SSM, hyper-connection, router and indexer refusals.
/// `dims` is `[group_count, state_size, inner_size, conv_kernel, hc_count]`.
fn check_header(g: &Gguf, dims: [usize; 5]) -> Result<()> {
    let [gdn_heads, gdn_dk, inner, gdn_conv, n_stream] = dims;
    let time_step_rank = uint(g, "ssm.time_step_rank")?;
    if gdn_dk != 128 {
        return Err(refuse("ssm.state_size must be 128"));
    }
    if time_step_rank != gdn_heads {
        return Err(refuse("ssm.time_step_rank must equal ssm.group_count"));
    }
    if gdn_heads == 0 || gdn_heads > 256 {
        return Err(refuse("ssm.group_count must be in 1..=256"));
    }
    if gdn_heads.checked_mul(64) != Some(inner) {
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
    // llama.cpp reads this key as required and `build_moe_ffn` normalises the
    // top-k weights only when it is true; `ffn::route` always normalises.
    match g.value(&key("expert_weights_norm")) {
        Some(Value::Bool(true)) => {}
        Some(Value::Bool(false)) => return Err(refuse("expert_weights_norm must be true")),
        _ => return Err(missing("expert_weights_norm")),
    }
    if uint(g, "expert_shared_count")? != 1 {
        return Err(refuse("expert_shared_count must be 1"));
    }
    if g.str(&key("router_bias_space")) != Some("score") {
        return Err(refuse("router_bias_space must be \"score\""));
    }
    if uint(g, "attention.indexer.top_k")? == 0 {
        return Err(refuse("attention.indexer.top_k must be nonzero"));
    }
    if uint(g, "attention.indexer.head_count")? == 0
        || uint(g, "attention.indexer.key_length")? == 0
    {
        return Err(refuse(
            "attention.indexer.head_count and key_length must be nonzero",
        ));
    }
    Ok(())
}

fn pop_mtp_layer(
    n_nextn: usize,
    mixers: &mut Vec<Mixer>,
    ffns: &mut Vec<Ffn>,
) -> Result<Option<usize>> {
    if n_nextn == 0 {
        return Ok(None);
    }
    match (mixers.pop(), ffns.pop()) {
        (Some(Mixer::Attn), Some(Ffn::Moe(w))) => Ok(Some(w)),
        _ => Err(refuse("expected a NemoChonk MTP attention and MoE layer")),
    }
}

impl Config {
    /// Reads the trunk configuration from `g`. If the file also carries a
    /// `nextn_predict_layers = 1` MTP head, `n_layer` is the trunk block count
    /// and [`Self::from_gguf_with_nextn`] also returns the MTP expert width.
    ///
    /// # Errors
    /// `Error::Format` for a missing key; `Error::Unsupported` for a
    /// configuration `llama.cpp` refuses too.
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        Self::from_gguf_with_nextn(g).map(|(c, _)| c)
    }

    /// Reads the trunk configuration from `g` together with the optional MTP
    /// (`nextn_predict_layers == 1`) routed expert hidden width.
    ///
    /// # Errors
    /// As [`Self::from_gguf`], plus refusals when `nextn_predict_layers > 1`
    /// or the MTP layer is not an attention + `MoE` block.
    pub fn from_gguf_with_nextn(g: &Gguf) -> Result<(Self, Option<usize>)> {
        let n_layer_all = uint(g, "block_count")?;
        let n_nextn = if g.value(&key("nextn_predict_layers")).is_some() {
            uint(g, "nextn_predict_layers")?
        } else {
            0
        };
        if n_nextn > 1 || n_layer_all <= n_nextn || n_layer_all > MAX_LAYERS {
            return Err(refuse(&format!(
                "{} ({n_layer_all}) and nextn_predict_layers ({n_nextn}) are invalid",
                key("block_count")
            )));
        }
        let n_layer = n_layer_all - n_nextn;
        let n_embd = uint(g, "embedding_length")?;
        if n_embd == 0 {
            return Err(refuse("embedding_length must be nonzero"));
        }
        let n_stream = uint(g, "hyper_connection.count")?;
        let gdn_heads = uint(g, "ssm.group_count")?;
        let gdn_dk = uint(g, "ssm.state_size")?;
        let inner = uint(g, "ssm.inner_size")?;
        let gdn_conv = uint(g, "ssm.conv_kernel")?;
        check_header(g, [gdn_heads, gdn_dk, inner, gdn_conv, n_stream])?;
        let idx_heads = uint(g, "attention.indexer.head_count")?;
        let idx_dim = uint(g, "attention.indexer.key_length")?;
        let idx_top_k = uint(g, "attention.indexer.top_k")?;
        let heads = per_layer(g, "attention.head_count", n_layer_all)?;
        let n_head = heads.iter().copied().max().unwrap_or(0);
        let head_dim = uint(g, "attention.key_length")?;
        if n_head == 0 || head_dim == 0 {
            return Err(refuse(
                "attention.head_count and attention.key_length must be nonzero",
            ));
        }
        let value_dim = if g.value(&key("attention.value_length")).is_some() {
            uint(g, "attention.value_length")?
        } else {
            head_dim
        };
        if value_dim != head_dim {
            return Err(refuse(
                "attention.value_length must equal attention.key_length",
            ));
        }
        let kv = per_layer(g, "attention.head_count_kv", n_layer_all)?;
        let ff = per_layer(g, "feed_forward_length", n_layer_all)?;
        let ffe = per_layer(g, "expert_feed_forward_length", n_layer_all)?;
        let n_expert = uint(g, "expert_count")?;
        let n_expert_used = uint(g, "expert_used_count")?;
        let latent = uint(g, "moe_latent_size")?;
        let (mut mixers, mut ffns) = layers(
            &heads,
            &kv,
            &ff,
            &ffe,
            n_head,
            [n_expert, n_expert_used, latent],
        )?;
        let mtp_width = pop_mtp_layer(n_nextn, &mut mixers, &mut ffns)?;
        let cfg = Self {
            n_embd,
            n_layer,
            n_vocab: uint(g, "vocab_size")?,
            n_ctx: uint(g, "context_length")?,
            n_head,
            head_dim,
            n_stream,
            rms_eps: float(g, "attention.layer_norm_rms_epsilon")?,
            ln_eps: float(g, "attention.layer_norm_epsilon")?,
            idx_heads,
            idx_dim,
            idx_top_k,
            gdn_heads,
            gdn_dk,
            gdn_dv: inner / gdn_heads,
            gdn_conv,
            householder: HOUSEHOLDER,
            n_expert,
            n_expert_used,
            expert_scale: float(g, "expert_weights_scale")?,
            latent,
            relu_clamp: RELU_CLAMP,
            decay_min: if g.value(&key("ssm.decay_min")).is_some() {
                float(g, "ssm.decay_min")?
            } else {
                0.0
            },
            mixers,
            ffns,
        };
        if cfg.checked_gdn_channels().is_none() {
            return Err(refuse("GDN channel count overflows"));
        }
        Ok((cfg, mtp_width))
    }

    /// Channels through the GDN short convolution: `heads * (dk + r * (dk + dv))`.
    #[must_use]
    pub fn gdn_channels(&self) -> usize {
        self.checked_gdn_channels().unwrap_or(usize::MAX)
    }

    /// `gdn_channels` with overflow reported; `from_gguf` refuses a header
    /// where this is `None`.
    fn checked_gdn_channels(&self) -> Option<usize> {
        let per = self.gdn_dk.checked_add(
            self.householder
                .checked_mul(self.gdn_dk.checked_add(self.gdn_dv)?)?,
        )?;
        self.gdn_heads.checked_mul(per)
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
            .kv_u32(&format!("{a}.context_length"), 4096)
            .kv_u32(&format!("{a}.attention.head_count"), 2)
            .kv_i32s(&format!("{a}.attention.head_count_kv"), &[0, 1, 0, 0])
            .kv_u32(&format!("{a}.attention.key_length"), 16)
            .kv_f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-5)
            .kv_f32(&format!("{a}.attention.layer_norm_epsilon"), 1e-6)
            .kv_u32(&format!("{a}.attention.indexer.head_count"), 2)
            .kv_u32(&format!("{a}.attention.indexer.key_length"), 8)
            .kv_u32(&format!("{a}.attention.indexer.top_k"), 16)
            .kv_u32(&format!("{a}.ssm.group_count"), 2)
            .kv_u32(&format!("{a}.ssm.time_step_rank"), 2)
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
            .kv_bool(&format!("{a}.expert_weights_norm"), true)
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
        assert_eq!(c.n_ctx, 4096);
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

    /// `from_gguf` on `toy()` with one key overridden must be refused with
    /// `needle` in the message.
    fn refused(name: &str, v: u32, needle: &str) {
        let arch = super::super::ARCH;
        let g = parse(toy().kv_u32(&format!("{arch}.{name}"), v));
        match Config::from_gguf(&g) {
            Err(Error::Unsupported(m)) => assert!(m.contains(needle), "{name}: {m}"),
            other => panic!("{name}={v}: expected Unsupported, got {other:?}"),
        }
    }

    #[test]
    fn llama_cpp_refusals_are_mirrored() {
        refused("ssm.time_step_rank", 3, "time_step_rank");
        refused("ssm.group_count", 0, "group_count");
        refused("ssm.group_count", 257, "group_count");
        refused("attention.indexer.top_k", 0, "top_k");
        refused("attention.indexer.head_count", 0, "indexer");
        refused("attention.indexer.key_length", 0, "indexer");
        refused("attention.head_count", 0, "head_count");
        refused("attention.key_length", 0, "key_length");
        refused("attention.value_length", 8, "value_length");
        refused("block_count", 0, "block_count");
        refused("block_count", 100_000, "block_count");
        refused("expert_used_count", 5, "expert_used_count");
        refused("expert_used_count", 0, "expert_used_count");
        refused("moe_latent_size", 0, "moe_latent_size");
    }

    #[test]
    fn decay_min_is_optional_and_read() {
        let a = super::super::ARCH;
        let c = Config::from_gguf(&parse(toy())).expect("config");
        assert!(c.decay_min.abs() < f32::EPSILON);
        let g = parse(toy().kv_f32(&format!("{a}.ssm.decay_min"), -2.5));
        let c = Config::from_gguf(&g).expect("config");
        assert!((c.decay_min + 2.5).abs() < f32::EPSILON);
    }

    #[test]
    fn unnormalised_expert_weights_are_refused() {
        let a = super::super::ARCH;
        let bad = toy().kv_bool(&format!("{a}.expert_weights_norm"), false);
        match Config::from_gguf(&parse(bad)) {
            Err(Error::Unsupported(m)) => assert!(m.contains("expert_weights_norm"), "{m}"),
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }

    #[test]
    fn head_count_kv_must_be_zero_or_one() {
        let a = super::super::ARCH;
        let bad = toy().kv_i32s(&format!("{a}.attention.head_count_kv"), &[0, 2, 0, 0]);
        match Config::from_gguf(&parse(bad)) {
            Err(Error::Unsupported(m)) => assert!(m.contains("block 1"), "{m}"),
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }

    #[test]
    fn attention_blocks_need_the_common_head_count() {
        let a = super::super::ARCH;
        let bad = toy().kv_u32s(&format!("{a}.attention.head_count"), &[2, 4, 2, 2]);
        // Block 1 is the only attention block, so its 4 heads are the maximum.
        assert!(Config::from_gguf(&parse(bad)).is_ok());
        let bad = toy().kv_u32s(&format!("{a}.attention.head_count"), &[2, 2, 2, 4]);
        assert!(matches!(
            Config::from_gguf(&parse(bad)),
            Err(Error::Unsupported(_))
        ));
    }
}
