// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Qwen4 (`general.architecture = "qwen4exp"`): the model shape read from
//! the GGUF header and validated as `config_validate_qwen4_model` in
//! `ds4.c` does. The C calls the graph "Qwen3.8": Qwen3.8-Flash-Next is the
//! same architecture at width 2560 and Qwen4-35B-A3B is it at width 2048,
//! told apart by `embedding_length` alone. Only the 2048 shape runs here.
//!
//! Milestone 2 added the CPU forward pass, a function-by-function port of
//! the C's f32 reference (`qwen4_ref_forward_token`): [`model`] (tensor
//! roles, lazily resident weights, n-gram rows by `pread`), [`pool`] (a
//! std-only worker pool for row-threaded matvecs and per-head maps), the
//! kernels in [`ops`] and [`rope`], and the blocks [`hc`] (hyper-connection
//! mix and combine), [`ple`] (hashed n-gram PLE), [`gdn`] (Gated
//! `DeltaNet`), [`attn`] (gated GQA with QSA block selection) and [`moe`],
//! tied together by [`forward`]. Every value is bit-identical to the
//! strict-FP C on macOS, at any thread count.
//!
//! Milestone 3 added the session: [`state`] (the f16 attention cache in the
//! GPU's layout, the session `State`, and the `Recurrent` half a checkpoint
//! holds), [`session`] (the `Stepper` backend seam, the CPU backend, the
//! retention rule, and `Session` with its span log, checkpoints, exact
//! truncation by replay and atomic restore) and [`payload`] (the snapshot
//! in the C payload layout plus a span trailer). Session operations on the
//! CPU are bit-identical to the fresh run of the same span list. Metal comes
//! in M4.

pub mod attn;
pub mod forward;
pub mod gdn;
pub mod hc;
pub mod model;
pub mod moe;
pub mod mtp;
pub mod ops;
pub mod payload;
pub mod ple;
pub mod pool;
pub mod rope;
pub mod session;
pub mod state;
pub mod steering;

use crate::error::{Error, Result};
use crate::gguf::Gguf;

/// The `general.architecture` this module reads.
pub const ARCH: &str = "qwen4exp";

/// The shape of a `qwen4exp` checkpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// Layers, the MTP block included (41).
    pub n_layer: usize,
    /// MTP blocks at the end of the layer list (0 or 1).
    pub n_nextn: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    /// Rotated dimensions of each head (partial `NeoX` rotation).
    pub n_rot: usize,
    pub rope_base: f32,
    /// `context_length` from the file.
    pub native_ctx: u32,
    pub rms_eps: f32,
    pub n_expert: usize,
    pub n_expert_used: usize,
    /// Routed expert width, also the shared expert's.
    pub n_ff_exp: usize,
    /// Gated `DeltaNet` K heads (`ssm.group_count`).
    pub lin_k_heads: usize,
    /// Gated `DeltaNet` V heads (`ssm.time_step_rank`).
    pub lin_v_heads: usize,
    /// Gated `DeltaNet` head width (`ssm.state_size`).
    pub lin_head_dim: usize,
    pub lin_conv: usize,
    pub full_attn_interval: usize,
    /// Hyper-connection streams.
    pub n_hc: usize,
    pub hc_lowrank: usize,
    pub idx_heads: usize,
    pub idx_head_dim: usize,
    pub idx_top_k: usize,
    /// The one trunk layer carrying the hashed n-gram PLE block.
    pub ple_layer: usize,
    pub ple_ngram: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_conv: usize,
    pub ple_head_dim: usize,
    pub ple_eos: u32,
    pub ple_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab: Vec<u64>,
}

/// The A3B shape (`DS4_SHAPE_QWEN4_A3B`, ds4.c ~845), the only one run here.
/// Its values are what the C's `config_expect_*` calls hold the file to.
mod a3b {
    pub const N_EMBD: u32 = 2048;
    pub const N_TRUNK: u32 = 40;
    pub const N_VOCAB: usize = 248_320;
    pub const N_HEAD: u32 = 16;
    pub const N_HEAD_KV: u32 = 2;
    pub const HEAD_DIM: u32 = 256;
    pub const N_ROT: u32 = 64;
    pub const ROPE_BASE: f32 = 10_000_000.0;
    pub const RMS_EPS: f32 = 1.0e-6;
    pub const N_EXPERT: u32 = 256;
    pub const N_EXPERT_USED: u32 = 8;
    pub const N_FF_EXP: u32 = 512;
    pub const LIN_CONV: u32 = 4;
    pub const LIN_HEAD_DIM: u32 = 128;
    pub const LIN_K_HEADS: u32 = 16;
    pub const LIN_V_HEADS: u32 = 32;
    pub const FULL_ATTN_INTERVAL: u32 = 4;
    pub const N_HC: u32 = 4;
    pub const HC_LOWRANK: u32 = 256;
    pub const IDX_HEADS: u32 = 4;
    pub const IDX_HEAD_DIM: u32 = 128;
    pub const IDX_TOP_K: u32 = 2048;
    pub const PLE_LAYER: u64 = 1;
    pub const PLE_NGRAM: u32 = 3;
    pub const PLE_HEADS_PER_NGRAM: u32 = 8;
    pub const PLE_CONV: u32 = 4;
    pub const PLE_HEAD_DIM: u32 = 128;
    pub const PLE_EOS: u32 = 248_044;
}

/// The message for a width this engine does not run.
fn width_refusal(width: u32) -> String {
    let what = match width {
        2560 => "qwen4exp width 2560 (Qwen3.8-Flash-Next)".to_owned(),
        64 => "qwen4exp width 64 (the C's Qwen3.8 Flash Next mini test model)".to_owned(),
        w => format!("qwen4exp width {w}"),
    };
    format!("{what} is not supported; this engine runs Qwen4 35B A3B (2048)")
}

/// Typed reads of `qwen4exp.*` keys; a missing key is a format error.
struct Keys<'a>(&'a Gguf);

impl Keys<'_> {
    fn missing(key: &str) -> Error {
        Error::Format(format!("{ARCH}: missing {ARCH}.{key}"))
    }

    fn u32(&self, key: &str) -> Result<u32> {
        self.0
            .u32(&format!("{ARCH}.{key}"))
            .ok_or_else(|| Self::missing(key))
    }

    fn f32(&self, key: &str) -> Result<f32> {
        self.0
            .f32(&format!("{ARCH}.{key}"))
            .ok_or_else(|| Self::missing(key))
    }

    fn u64s(&self, key: &str) -> Result<Vec<u64>> {
        self.0
            .u64s(&format!("{ARCH}.{key}"))
            .ok_or_else(|| Self::missing(key))
    }

    /// `config_expect_u32`: the file's value must be the A3B one.
    fn expect(&self, key: &str, want: u32) -> Result<usize> {
        let got = self.u32(key)?;
        if got != want {
            return Err(Error::Unsupported(format!(
                "{ARCH}.{key} is {got}; Qwen4 35B A3B has {want}"
            )));
        }
        Ok(got as usize)
    }

    /// `config_expect_epsilon`: within a relative 1e-5.
    fn expect_f32(&self, key: &str, want: f32) -> Result<f32> {
        let got = self.f32(key)?;
        if (got - want).abs() > (want.abs() * 1.0e-5).max(1.0e-30) {
            return Err(Error::Unsupported(format!(
                "{ARCH}.{key} is {got}; Qwen4 35B A3B has {want}"
            )));
        }
        Ok(got)
    }
}

fn inconsistent(what: &str) -> Error {
    Error::Format(format!("{ARCH}: {what}"))
}

impl Config {
    /// Reads and validates the shape, following `config_validate_qwen4_model`.
    ///
    /// # Errors
    /// [`Error::Unsupported`] for another architecture, a width other than
    /// 2048, or a value that differs from the A3B shape;
    /// [`Error::Format`] for a missing key or an inconsistent header.
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        match g.str("general.architecture") {
            Some(ARCH) => {}
            other => {
                return Err(Error::Unsupported(format!(
                    "architecture {} is not {ARCH}",
                    other.unwrap_or("(none)")
                )));
            }
        }
        let k = Keys(g);
        let n_embd = k.u32("embedding_length")?;
        if n_embd != a3b::N_EMBD {
            return Err(Error::Unsupported(width_refusal(n_embd)));
        }
        // Upstream files carry no MTP block: the key is optional in the C.
        let n_nextn = g.u32(&format!("{ARCH}.nextn_predict_layers")).unwrap_or(0);
        if n_nextn > 1 {
            return Err(inconsistent(&format!(
                "nextn_predict_layers {n_nextn} exceeds 1"
            )));
        }
        let n_layer = k.expect("block_count", a3b::N_TRUNK + n_nextn)?;
        let n_vocab = g
            .strings("tokenizer.ggml.tokens")
            .ok_or_else(|| Error::Format(format!("{ARCH}: missing tokenizer.ggml.tokens")))?
            .len();
        if n_vocab != a3b::N_VOCAB {
            return Err(Error::Unsupported(format!(
                "{ARCH} vocabulary of {n_vocab} tokens; Qwen4 35B A3B has {}",
                a3b::N_VOCAB
            )));
        }
        let head_dim = k.expect("attention.key_length", a3b::HEAD_DIM)?;
        k.expect("attention.value_length", a3b::HEAD_DIM)?;
        let n_ff_exp = k.expect("expert_feed_forward_length", a3b::N_FF_EXP)?;
        let shexp = k.u32("expert_shared_feed_forward_length")?;
        if shexp as usize != n_ff_exp {
            return Err(inconsistent(&format!(
                "expert_shared_feed_forward_length {shexp} differs from expert_feed_forward_length {n_ff_exp}"
            )));
        }
        let lin_head_dim = k.expect("ssm.state_size", a3b::LIN_HEAD_DIM)?;
        let lin_v_heads = k.expect("ssm.time_step_rank", a3b::LIN_V_HEADS)?;
        let inner = k.u32("ssm.inner_size")? as usize;
        if inner != lin_v_heads * lin_head_dim {
            return Err(inconsistent(&format!(
                "ssm.inner_size {inner} is not time_step_rank * state_size ({})",
                lin_v_heads * lin_head_dim
            )));
        }
        let ple_ngram = k.expect("ple.ngram_size", a3b::PLE_NGRAM)?;
        let ple_heads_per_ngram = k.expect("ple.heads_per_ngram", a3b::PLE_HEADS_PER_NGRAM)?;
        let ple_head_dim = k.expect("embedding_length_per_layer_input", a3b::PLE_HEAD_DIM)?;
        let mut cfg = Self {
            n_layer,
            n_nextn: n_nextn as usize,
            n_embd: n_embd as usize,
            n_vocab,
            n_head: k.expect("attention.head_count", a3b::N_HEAD)?,
            n_head_kv: k.expect("attention.head_count_kv", a3b::N_HEAD_KV)?,
            head_dim,
            n_rot: k.expect("rope.dimension_count", a3b::N_ROT)?,
            rope_base: k.expect_f32("rope.freq_base", a3b::ROPE_BASE)?,
            native_ctx: k.u32("context_length")?,
            rms_eps: k.expect_f32("attention.layer_norm_rms_epsilon", a3b::RMS_EPS)?,
            n_expert: k.expect("expert_count", a3b::N_EXPERT)?,
            n_expert_used: k.expect("expert_used_count", a3b::N_EXPERT_USED)?,
            n_ff_exp,
            lin_k_heads: k.expect("ssm.group_count", a3b::LIN_K_HEADS)?,
            lin_v_heads,
            lin_head_dim,
            lin_conv: k.expect("ssm.conv_kernel", a3b::LIN_CONV)?,
            full_attn_interval: k.expect("full_attention_interval", a3b::FULL_ATTN_INTERVAL)?,
            n_hc: k.expect("hyper_connection.count", a3b::N_HC)?,
            hc_lowrank: k.expect("hyper_connection.low_rank", a3b::HC_LOWRANK)?,
            idx_heads: k.expect("attention.indexer.head_count", a3b::IDX_HEADS)?,
            idx_head_dim: k.expect("attention.indexer.key_length", a3b::IDX_HEAD_DIM)?,
            idx_top_k: k.expect("attention.indexer.top_k", a3b::IDX_TOP_K)?,
            ple_layer: 0,
            ple_ngram,
            ple_heads_per_ngram,
            ple_conv: k.expect("ple.conv_kernel", a3b::PLE_CONV)?,
            ple_head_dim,
            ple_eos: u32::try_from(k.expect("ple.eos_token_id", a3b::PLE_EOS)?)
                .unwrap_or(a3b::PLE_EOS),
            ple_multipliers: Vec::new(),
            ple_head_offsets: Vec::new(),
            ple_head_vocab: Vec::new(),
        };
        cfg.check_compress_ratios(&k.u64s("attention.compress_ratios")?)?;
        cfg.read_ple(&k)?;
        Ok(cfg)
    }

    /// 0 marks GDN layers; attention layers and the MTP block use ratio 4.
    fn check_compress_ratios(&self, ratios: &[u64]) -> Result<()> {
        if ratios.len() < self.n_layer {
            return Err(inconsistent(&format!(
                "attention.compress_ratios has {} entries for {} layers",
                ratios.len(),
                self.n_layer
            )));
        }
        for (il, &r) in ratios.iter().take(self.n_layer).enumerate() {
            let want = if self.is_linear(il) { 0 } else { 4 };
            if r != want {
                return Err(inconsistent(&format!(
                    "compress ratio {r} at layer {il}, expected {want}"
                )));
            }
        }
        Ok(())
    }

    /// The PLE constants: one layer, the hash multipliers, and each head's
    /// row range in the n-gram table.
    fn read_ple(&mut self, k: &Keys<'_>) -> Result<()> {
        let layers = k.u64s("ple.layers")?;
        if layers != [a3b::PLE_LAYER] {
            return Err(inconsistent(&format!(
                "ple.layers is {layers:?}, must be [{}]",
                a3b::PLE_LAYER
            )));
        }
        self.ple_layer = 1;
        let multipliers = k.u64s("ple.layer_multipliers")?;
        if multipliers.len() != self.ple_ngram {
            return Err(inconsistent(&format!(
                "ple.layer_multipliers has {} entries, want {}",
                multipliers.len(),
                self.ple_ngram
            )));
        }
        let heads = self.ple_heads();
        let offsets = k.u64s("ple.head_offsets")?;
        let vocab = k.u64s("ple.head_vocab_sizes")?;
        if offsets.len() != heads || vocab.len() != heads {
            return Err(inconsistent(&format!(
                "ple.head_offsets ({}) and ple.head_vocab_sizes ({}) must have {heads} entries",
                offsets.len(),
                vocab.len()
            )));
        }
        if offsets.iter().any(|&o| o > u64::from(u32::MAX)) {
            return Err(inconsistent("a PLE head offset does not fit 32 bits"));
        }
        if vocab.iter().any(|&v| v == 0 || v > u64::from(u32::MAX)) {
            return Err(inconsistent("a PLE head vocab size is out of range"));
        }
        if heads * self.ple_head_dim != self.n_embd {
            return Err(inconsistent(&format!(
                "{heads} PLE heads of {} do not make the width {}",
                self.ple_head_dim, self.n_embd
            )));
        }
        self.ple_multipliers = multipliers;
        self.ple_head_offsets = offsets;
        self.ple_head_vocab = vocab;
        Ok(())
    }

    /// PLE heads: one set per n-gram order above unigrams.
    #[must_use]
    pub fn ple_heads(&self) -> usize {
        self.ple_ngram.saturating_sub(1) * self.ple_heads_per_ngram
    }

    /// A Gated `DeltaNet` layer (`ds4_qwen4_layer_is_linear`): trunk layers
    /// repeat three GDN layers and one attention layer; the MTP block is
    /// attention.
    #[must_use]
    pub fn is_linear(&self, il: usize) -> bool {
        il < self.n_trunk() && !(il + 1).is_multiple_of(self.full_attn_interval)
    }

    /// The MTP block (`ds4_qwen4_layer_is_nextn`).
    #[must_use]
    pub fn is_nextn(&self, il: usize) -> bool {
        self.n_nextn != 0 && il >= self.n_trunk() && il < self.n_layer
    }

    /// Trunk layers, the MTP block excluded.
    #[must_use]
    pub fn n_trunk(&self) -> usize {
        self.n_layer - self.n_nextn
    }

    /// The GDN causal-conv channels: q and k for every K head, v for every
    /// V head.
    #[must_use]
    pub fn lin_conv_dim(&self) -> usize {
        2 * self.lin_k_heads * self.lin_head_dim + self.lin_v_heads * self.lin_head_dim
    }

    /// The width of the hyper-connection residual (all streams).
    #[must_use]
    pub fn hc_dim(&self) -> usize {
        self.n_embd * self.n_hc
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testgguf::Builder;

    const OFFSETS: [u64; 16] = [
        0,
        10_000_019,
        20_000_098,
        30_000_201,
        40_000_322,
        50_000_461,
        60_000_602,
        70_000_771,
        80_000_960,
        90_001_183,
        100_001_412,
        110_001_659,
        120_001_912,
        130_002_173,
        140_002_444,
        150_002_747,
    ];
    const VOCAB: [u64; 16] = [
        10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
        10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
        10_000_303, 10_000_339,
    ];
    const MULTIPLIERS: [u64; 3] = [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071];

    fn ratios() -> Vec<i32> {
        (0..41)
            .map(|il| if il == 40 || (il + 1) % 4 == 0 { 4 } else { 0 })
            .collect()
    }

    /// The real file's header, minus the bulky tables: the token list is
    /// empty strings of the right count.
    fn header(skip: &str, edit: impl FnOnce(Builder) -> Builder) -> Vec<u8> {
        let u32s: [(&str, u32); 30] = [
            ("embedding_length", 2048),
            ("nextn_predict_layers", 1),
            ("block_count", 41),
            ("attention.head_count", 16),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 256),
            ("attention.value_length", 256),
            ("rope.dimension_count", 64),
            ("context_length", 1_048_576),
            ("expert_count", 256),
            ("expert_used_count", 8),
            ("expert_feed_forward_length", 512),
            ("expert_shared_feed_forward_length", 512),
            ("ssm.conv_kernel", 4),
            ("ssm.state_size", 128),
            ("ssm.group_count", 16),
            ("ssm.time_step_rank", 32),
            ("ssm.inner_size", 4096),
            ("full_attention_interval", 4),
            ("hyper_connection.count", 4),
            ("hyper_connection.low_rank", 256),
            ("attention.indexer.head_count", 4),
            ("attention.indexer.key_length", 128),
            ("attention.indexer.top_k", 2048),
            ("ple.ngram_size", 3),
            ("ple.heads_per_ngram", 8),
            ("ple.conv_kernel", 4),
            ("ple.eos_token_id", 248_044),
            ("embedding_length_per_layer_input", 128),
            ("ple.row_dimension", 128),
        ];
        let mut b = Builder::new().kv_string("general.architecture", ARCH);
        for (key, v) in u32s {
            if key != skip {
                b = b.kv_u32(&format!("{ARCH}.{key}"), v);
            }
        }
        let tokens = vec![""; a3b::N_VOCAB];
        b = b
            .kv_f32("qwen4exp.rope.freq_base", 1.0e7)
            .kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1.0e-6)
            .kv_i32s("qwen4exp.attention.compress_ratios", &ratios())
            .kv_i32s("qwen4exp.ple.layers", &[1])
            .kv_u64s("qwen4exp.ple.layer_multipliers", &MULTIPLIERS)
            .kv_u64s("qwen4exp.ple.head_offsets", &OFFSETS)
            .kv_u64s("qwen4exp.ple.head_vocab_sizes", &VOCAB)
            .kv_strings("tokenizer.ggml.tokens", &tokens);
        edit(b).build()
    }

    /// The A3B `Config` of the real file's header, for submodule tests.
    pub(super) fn a3b_config() -> Config {
        parse(&header("", |b| b)).unwrap()
    }

    /// A GGUF [`Builder`] pre-populated with the A3B metadata for `n_nextn`
    /// (`0` or `1`), for synthetic `Model::open` tests.
    pub(super) fn a3b_header_builder(n_nextn: u32) -> Builder {
        let n_layer = a3b::N_TRUNK + n_nextn;
        let ratios: Vec<i32> = (0..n_layer)
            .map(|il| if il == 40 || (il + 1) % 4 == 0 { 4 } else { 0 })
            .collect();
        let u32s: [(&str, u32); 30] = [
            ("embedding_length", 2048),
            ("nextn_predict_layers", n_nextn),
            ("block_count", n_layer),
            ("attention.head_count", 16),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 256),
            ("attention.value_length", 256),
            ("rope.dimension_count", 64),
            ("context_length", 1_048_576),
            ("expert_count", 256),
            ("expert_used_count", 8),
            ("expert_feed_forward_length", 512),
            ("expert_shared_feed_forward_length", 512),
            ("ssm.conv_kernel", 4),
            ("ssm.state_size", 128),
            ("ssm.group_count", 16),
            ("ssm.time_step_rank", 32),
            ("ssm.inner_size", 4096),
            ("full_attention_interval", 4),
            ("hyper_connection.count", 4),
            ("hyper_connection.low_rank", 256),
            ("attention.indexer.head_count", 4),
            ("attention.indexer.key_length", 128),
            ("attention.indexer.top_k", 2048),
            ("ple.ngram_size", 3),
            ("ple.heads_per_ngram", 8),
            ("ple.conv_kernel", 4),
            ("ple.eos_token_id", 248_044),
            ("embedding_length_per_layer_input", 128),
            ("ple.row_dimension", 128),
        ];
        let mut b = Builder::new().kv_string("general.architecture", ARCH);
        for (key, v) in u32s {
            b = b.kv_u32(&format!("{ARCH}.{key}"), v);
        }
        let tokens = vec![""; a3b::N_VOCAB];
        b.kv_f32("qwen4exp.rope.freq_base", 1.0e7)
            .kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1.0e-6)
            .kv_i32s("qwen4exp.attention.compress_ratios", &ratios)
            .kv_i32s("qwen4exp.ple.layers", &[1])
            .kv_u64s("qwen4exp.ple.layer_multipliers", &MULTIPLIERS)
            .kv_u64s("qwen4exp.ple.head_offsets", &OFFSETS)
            .kv_u64s("qwen4exp.ple.head_vocab_sizes", &VOCAB)
            .kv_strings("tokenizer.ggml.tokens", &tokens)
    }

    fn parse(bytes: &[u8]) -> Result<Config> {
        Config::from_gguf(&Gguf::parse(bytes).unwrap())
    }

    #[test]
    fn the_a3b_header_parses() {
        let cfg = parse(&header("", |b| b)).unwrap();
        let want = Config {
            n_layer: 41,
            n_nextn: 1,
            n_embd: 2048,
            n_vocab: 248_320,
            n_head: 16,
            n_head_kv: 2,
            head_dim: 256,
            n_rot: 64,
            rope_base: 1.0e7,
            native_ctx: 1_048_576,
            rms_eps: 1.0e-6,
            n_expert: 256,
            n_expert_used: 8,
            n_ff_exp: 512,
            lin_k_heads: 16,
            lin_v_heads: 32,
            lin_head_dim: 128,
            lin_conv: 4,
            full_attn_interval: 4,
            n_hc: 4,
            hc_lowrank: 256,
            idx_heads: 4,
            idx_head_dim: 128,
            idx_top_k: 2048,
            ple_layer: 1,
            ple_ngram: 3,
            ple_heads_per_ngram: 8,
            ple_conv: 4,
            ple_head_dim: 128,
            ple_eos: 248_044,
            ple_multipliers: MULTIPLIERS.to_vec(),
            ple_head_offsets: OFFSETS.to_vec(),
            ple_head_vocab: VOCAB.to_vec(),
        };
        assert_eq!(cfg, want);
        assert_eq!(cfg.n_trunk(), 40);
        assert_eq!(cfg.lin_conv_dim(), 8192);
        assert_eq!(cfg.hc_dim(), 8192);
        assert_eq!(cfg.ple_heads(), 16);
    }

    #[test]
    fn the_layer_pattern() {
        let cfg = parse(&header("", |b| b)).unwrap();
        for il in [0, 1, 2, 4, 38] {
            assert!(cfg.is_linear(il), "{il}");
        }
        for il in [3, 7, 39, 40] {
            assert!(!cfg.is_linear(il), "{il}");
        }
        assert_eq!((0..40).filter(|&il| !cfg.is_linear(il)).count(), 10);
        assert!(cfg.is_nextn(40));
        assert!(!cfg.is_nextn(39));
        assert!(!cfg.is_nextn(41));
    }

    #[test]
    fn flash_next_width_is_refused_by_name() {
        let bytes = header("embedding_length", |b| {
            b.kv_u32("qwen4exp.embedding_length", 2560)
        });
        let Err(Error::Unsupported(m)) = parse(&bytes) else {
            panic!("2560 must be refused");
        };
        assert_eq!(
            m,
            "qwen4exp width 2560 (Qwen3.8-Flash-Next) is not supported; this engine runs Qwen4 35B A3B (2048)"
        );
        let bytes = header("embedding_length", |b| {
            b.kv_u32("qwen4exp.embedding_length", 64)
        });
        let Err(Error::Unsupported(m)) = parse(&bytes) else {
            panic!("64 must be refused");
        };
        assert!(m.starts_with("qwen4exp width 64 (the C's"), "{m}");
    }

    #[test]
    fn an_attention_ratio_on_a_gdn_layer_is_refused() {
        let mut r = ratios();
        r[0] = 4;
        let bytes = header("", |b| b.kv_i32s("qwen4exp.attention.compress_ratios", &r));
        // A later duplicate key replaces the first in the reader's map.
        assert!(matches!(parse(&bytes), Err(Error::Format(m)) if m.contains("layer 0")));
    }

    #[test]
    fn a_missing_key_is_a_format_error() {
        let bytes = header("ssm.state_size", |b| b);
        let Err(Error::Format(m)) = parse(&bytes) else {
            panic!("missing key must be a format error");
        };
        assert_eq!(m, "qwen4exp: missing qwen4exp.ssm.state_size");
    }

    #[test]
    fn another_architecture_is_unsupported() {
        let bytes = Builder::new()
            .kv_string("general.architecture", "deepseek41")
            .build();
        assert!(matches!(parse(&bytes), Err(Error::Unsupported(_))));
        assert!(matches!(
            parse(&Builder::new().build()),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn inconsistent_ssm_inner_size_is_refused() {
        let bytes = header("ssm.inner_size", |b| {
            b.kv_u32("qwen4exp.ssm.inner_size", 2048)
        });
        assert!(matches!(parse(&bytes), Err(Error::Format(m)) if m.contains("inner_size")));
    }

    #[test]
    fn ple_tables_must_have_one_entry_per_head() {
        let bytes = header("", |b| {
            b.kv_u64s("qwen4exp.ple.head_offsets", &OFFSETS[..15])
        });
        assert!(matches!(parse(&bytes), Err(Error::Format(m)) if m.contains("head_offsets")));
        let bytes = header("", |b| b.kv_i32s("qwen4exp.ple.layers", &[2]));
        assert!(matches!(parse(&bytes), Err(Error::Format(m)) if m.contains("ple.layers")));
    }

    #[test]
    fn no_mtp_block_means_forty_layers() {
        let bytes = header("nextn_predict_layers", |b| {
            b.kv_u32("qwen4exp.block_count", 40)
        });
        // block_count appears twice; the later 40 wins.
        let cfg = parse(&bytes).unwrap();
        assert_eq!((cfg.n_layer, cfg.n_nextn, cfg.n_trunk()), (40, 0, 40));
        assert!(!cfg.is_nextn(39));
        assert!(!cfg.is_linear(39));
    }

    #[test]
    fn the_real_file_when_present() {
        let path = std::env::var_os("QWEN4_GGUF").map_or_else(
            || {
                std::path::PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
                    .join(".plank/models/qwen4/Qwen4-35B-A3B-qwen4exp-Q4K.gguf")
            },
            std::path::PathBuf::from,
        );
        if !path.exists() {
            eprintln!("skipping: no Qwen4 GGUF at {}", path.display());
            return;
        }
        let cfg = Config::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
        assert_eq!(cfg.n_trunk(), 40);
        assert_eq!(
            (0..cfg.n_trunk()).filter(|&il| !cfg.is_linear(il)).count(),
            10
        );
        assert_eq!(cfg.lin_conv_dim(), 8192);
        assert_eq!(cfg.ple_head_vocab[0], 10_000_019);
        assert_eq!(cfg.ple_head_offsets, OFFSETS);
        assert_eq!(cfg.ple_multipliers, MULTIPLIERS);
    }
}
