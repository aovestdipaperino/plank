// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! A tiny, deterministic `NemoChonk` GGUF for model-free tests: every key
//! [`Config::from_gguf`](super::config::Config::from_gguf) reads, every tensor
//! [`Model::open`](super::model::Model::open) binds, and a byte-level
//! vocabulary [`Vocab::from_gguf`](crate::tokenizer::Vocab::from_gguf) loads,
//! at a few hundred kilobytes instead of 53 GB.
//!
//! Four blocks cover every block kind the trunk has: block 0 is a GDN with a
//! dense `ReLU²` FFN, block 1 a GDN without an FFN, block 2 MQA attention
//! (with its lightning indexer) and a latent `MoE`, block 3 a GDN with a
//! latent `MoE`. The GDN keeps the shipped head shape (`ssm.state_size` 128,
//! `inner_size` 64 per head), which `from_gguf` requires; every other width
//! is small. The routed experts are MXFP4, the one type their role accepts;
//! everything else is F32.
//!
//! Values come from a seeded LCG: projections uniform in a small range,
//! norms near 1, `ssm_a` negative, hyper-connection mixes near the identity,
//! so a full 64-token context stays finite.

use std::path::Path;

use crate::error::Result;
use crate::tokenizer::bpe::byte_chars;

/// The toy's variable header values. The fixed widths are the associated
/// constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToyDims {
    /// `attention.indexer.top_k`: the attention block attends over every
    /// cached position up to this many, and over the indexer's pick past it.
    pub idx_top_k: u32,
    /// `context_length`.
    pub n_ctx: u32,
    /// The LCG seed every weight derives from; the header values above do
    /// not change the weights.
    pub seed: u64,
}

impl Default for ToyDims {
    fn default() -> Self {
        Self {
            idx_top_k: 4,
            n_ctx: 64,
            seed: 0x6e65_6d6f_6368_6f6e,
        }
    }
}

impl ToyDims {
    pub const N_EMBD: usize = 16;
    pub const N_LAYER: usize = 4;
    /// Control tokens at ids `0..N_CONTROL`, named as the shipped model's.
    pub const N_CONTROL: usize = 38;
    /// The control tokens, then one token per byte (id `N_CONTROL + byte`).
    pub const N_VOCAB: usize = Self::N_CONTROL + 256;
    pub const BOS: u32 = 1;
    pub const EOS: u32 = 2;
    pub const N_STREAM: usize = 3;
    pub const GDN_HEADS: usize = 2;
    /// `ssm.state_size`, fixed at 128 by `from_gguf`.
    pub const GDN_DK: usize = 128;
    /// `ssm.inner_size / group_count`, fixed at 64 by `from_gguf`.
    pub const GDN_DV: usize = 64;
    pub const GDN_CONV: usize = 4;
    pub const HOUSEHOLDER: usize = 3;
    pub const N_HEAD: usize = 2;
    pub const HEAD_DIM: usize = 8;
    pub const IDX_HEADS: usize = 2;
    pub const IDX_DIM: usize = 4;
    pub const N_EXPERT: usize = 4;
    pub const N_EXPERT_USED: usize = 2;
    /// `moe_latent_size`; a multiple of 32 for the MXFP4 experts.
    pub const LATENT: usize = 32;
    /// `expert_feed_forward_length`; a multiple of 32 for the MXFP4 experts.
    pub const EXPERT_WIDTH: usize = 32;
    /// `feed_forward_length` of the dense block.
    pub const DENSE_WIDTH: usize = 16;
}

/// Writes the default toy to `path`.
///
/// # Errors
/// `Error::Io` when the file cannot be written.
pub fn write(path: &Path) -> Result<()> {
    write_with(path, &ToyDims::default())
}

/// Writes the toy with `dims` to `path`.
///
/// # Errors
/// `Error::Io` when the file cannot be written.
pub fn write_with(path: &Path, dims: &ToyDims) -> Result<()> {
    std::fs::write(path, bytes(dims))?;
    Ok(())
}

/// The toy file's bytes; the same `dims` always give the same bytes.
#[must_use]
pub fn bytes(dims: &ToyDims) -> Vec<u8> {
    let mut w = Writer::default();
    header(&mut w, dims);
    tokenizer(&mut w);
    tensors(&mut w, &mut Lcg(dims.seed));
    w.finish()
}

/// GGUF value types.
const T_U32: u32 = 4;
const T_I32: u32 = 5;
const T_F32: u32 = 6;
const T_BOOL: u32 = 7;
const T_STRING: u32 = 8;
const T_ARRAY: u32 = 9;
/// ggml tensor types.
const GGML_F32: u32 = 0;
const GGML_MXFP4: u32 = 39;
const ALIGN: usize = 32;

fn put_str(out: &mut Vec<u8>, s: &[u8]) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s);
}

fn pad_to(out: &mut Vec<u8>, align: usize) {
    out.resize(out.len().div_ceil(align) * align, 0);
}

/// A GGUF v3 writer: metadata, tensor infos, then the 32-aligned data.
#[derive(Default)]
// Not `testgguf::Builder`: that module is `#[cfg(test)]` and private, and this toy must be public for other crates' tests.
struct Writer {
    kvs: Vec<u8>,
    n_kv: u64,
    infos: Vec<u8>,
    n_tensors: u64,
    data: Vec<u8>,
}

impl Writer {
    fn key(&mut self, key: &str, ty: u32) {
        put_str(&mut self.kvs, key.as_bytes());
        self.kvs.extend_from_slice(&ty.to_le_bytes());
        self.n_kv += 1;
    }

    fn u32(&mut self, key: &str, v: u32) {
        self.key(key, T_U32);
        self.kvs.extend_from_slice(&v.to_le_bytes());
    }

    fn f32(&mut self, key: &str, v: f32) {
        self.key(key, T_F32);
        self.kvs.extend_from_slice(&v.to_le_bytes());
    }

    fn bool(&mut self, key: &str, v: bool) {
        self.key(key, T_BOOL);
        self.kvs.push(u8::from(v));
    }

    fn string(&mut self, key: &str, v: &str) {
        self.key(key, T_STRING);
        put_str(&mut self.kvs, v.as_bytes());
    }

    fn array_head(&mut self, key: &str, ty: u32, n: usize) {
        self.key(key, T_ARRAY);
        self.kvs.extend_from_slice(&ty.to_le_bytes());
        self.kvs.extend_from_slice(&(n as u64).to_le_bytes());
    }

    fn strings(&mut self, key: &str, vs: &[Vec<u8>]) {
        self.array_head(key, T_STRING, vs.len());
        for v in vs {
            put_str(&mut self.kvs, v);
        }
    }

    fn u32s(&mut self, key: &str, vs: &[u32]) {
        self.array_head(key, T_U32, vs.len());
        for v in vs {
            self.kvs.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn i32s(&mut self, key: &str, vs: &[i32]) {
        self.array_head(key, T_I32, vs.len());
        for v in vs {
            self.kvs.extend_from_slice(&v.to_le_bytes());
        }
    }

    /// A tensor whose data follows the previous one at the next 32-byte
    /// boundary.
    fn tensor(&mut self, name: &str, dims: &[usize], ggml_type: u32, bytes: &[u8]) {
        pad_to(&mut self.data, ALIGN);
        put_str(&mut self.infos, name.as_bytes());
        self.infos
            .extend_from_slice(&u32::try_from(dims.len()).expect("few dims").to_le_bytes());
        for &d in dims {
            self.infos.extend_from_slice(&(d as u64).to_le_bytes());
        }
        self.infos.extend_from_slice(&ggml_type.to_le_bytes());
        self.infos
            .extend_from_slice(&(self.data.len() as u64).to_le_bytes());
        self.data.extend_from_slice(bytes);
        self.n_tensors += 1;
    }

    fn finish(self) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&self.n_tensors.to_le_bytes());
        out.extend_from_slice(&self.n_kv.to_le_bytes());
        out.extend_from_slice(&self.kvs);
        out.extend_from_slice(&self.infos);
        pad_to(&mut out, ALIGN);
        out.extend_from_slice(&self.data);
        out
    }
}

/// Knuth's MMIX LCG; the high 16 bits of each state are the output.
struct Lcg(u64);

impl Lcg {
    fn next_u16(&mut self) -> u16 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        u16::try_from(self.0 >> 48).expect("16 bits")
    }

    fn byte(&mut self) -> u8 {
        self.next_u16().to_le_bytes()[1]
    }

    /// Uniform in `[-scale, scale]`.
    fn uniform(&mut self, scale: f32) -> f32 {
        (f32::from(self.next_u16()) / f32::from(u16::MAX) * 2.0 - 1.0) * scale
    }
}

fn arch_key(k: &str) -> String {
    format!("{}.{k}", super::ARCH)
}

fn u32_of(v: usize) -> u32 {
    u32::try_from(v).expect("toy width fits u32")
}

fn header(w: &mut Writer, dims: &ToyDims) {
    type D = ToyDims;
    w.string("general.architecture", super::ARCH);
    w.string("general.name", "NemoChonk toy");
    w.u32("general.alignment", u32_of(ALIGN));
    let k = |s: &str| arch_key(s);
    w.u32(&k("block_count"), u32_of(D::N_LAYER));
    w.u32(&k("embedding_length"), u32_of(D::N_EMBD));
    w.u32(&k("vocab_size"), u32_of(D::N_VOCAB));
    w.u32(&k("context_length"), dims.n_ctx);
    w.u32(&k("attention.head_count"), u32_of(D::N_HEAD));
    w.i32s(&k("attention.head_count_kv"), &[0, 0, 1, 0]);
    w.u32(&k("attention.key_length"), u32_of(D::HEAD_DIM));
    w.u32(&k("attention.value_length"), u32_of(D::HEAD_DIM));
    w.f32(&k("attention.layer_norm_rms_epsilon"), 1e-5);
    w.f32(&k("attention.layer_norm_epsilon"), 1e-6);
    w.u32(&k("attention.indexer.head_count"), u32_of(D::IDX_HEADS));
    w.u32(&k("attention.indexer.key_length"), u32_of(D::IDX_DIM));
    w.u32(&k("attention.indexer.top_k"), dims.idx_top_k);
    w.u32(&k("ssm.group_count"), u32_of(D::GDN_HEADS));
    w.u32(&k("ssm.time_step_rank"), u32_of(D::GDN_HEADS));
    w.u32(&k("ssm.state_size"), u32_of(D::GDN_DK));
    w.u32(&k("ssm.inner_size"), u32_of(D::GDN_DV * D::GDN_HEADS));
    w.u32(&k("ssm.conv_kernel"), u32_of(D::GDN_CONV));
    w.u32(&k("expert_count"), u32_of(D::N_EXPERT));
    w.u32(&k("expert_used_count"), u32_of(D::N_EXPERT_USED));
    w.u32(&k("expert_shared_count"), 1);
    w.f32(&k("expert_weights_scale"), 3.16);
    w.bool(&k("expert_weights_norm"), true);
    w.u32(&k("expert_gating_func"), 2);
    w.string(&k("router_bias_space"), "score");
    w.u32(&k("moe_latent_size"), u32_of(D::LATENT));
    let (dw, ew) = (u32_of(D::DENSE_WIDTH), u32_of(D::EXPERT_WIDTH));
    w.u32s(&k("feed_forward_length"), &[dw, 0, 0, 0]);
    w.u32s(&k("expert_feed_forward_length"), &[0, 0, ew, ew]);
    w.u32(&k("hyper_connection.count"), u32_of(D::N_STREAM));
}

/// The control-token names at their shipped ids; ids not listed here get a
/// `<SPECIAL_n>` placeholder.
const CONTROL: [(usize, &str); 19] = [
    (0, "<unk>"),
    (1, "<s>"),
    (2, "</s>"),
    (3, "[INST]"),
    (4, "[/INST]"),
    (5, "[AVAILABLE_TOOLS]"),
    (6, "[/AVAILABLE_TOOLS]"),
    (7, "[TOOL_RESULTS]"),
    (8, "[/TOOL_RESULTS]"),
    (9, "[TOOL_CALLS]"),
    (10, "[IMG]"),
    (11, "<pad>"),
    (17, "[SYSTEM_PROMPT]"),
    (18, "[/SYSTEM_PROMPT]"),
    (32, "[ARGS]"),
    (34, "[THINK]"),
    (35, "[/THINK]"),
    (36, "[MODEL_SETTINGS]"),
    (37, "[/MODEL_SETTINGS]"),
];

/// llama.cpp `llama_token_type`: normal and control.
const TOKEN_NORMAL: i32 = 1;
const TOKEN_CONTROL: i32 = 3;

fn tokenizer(w: &mut Writer) {
    let mut tokens: Vec<Vec<u8>> = (0..ToyDims::N_CONTROL)
        .map(|id| {
            CONTROL
                .iter()
                .find(|(i, _)| *i == id)
                .map_or_else(|| format!("<SPECIAL_{id}>"), |(_, n)| (*n).to_string())
                .into_bytes()
        })
        .collect();
    let mut types = vec![TOKEN_CONTROL; ToyDims::N_CONTROL];
    for c in byte_chars() {
        tokens.push(c.to_string().into_bytes());
        types.push(TOKEN_NORMAL);
    }
    w.string("tokenizer.ggml.model", "gpt2");
    w.string("tokenizer.ggml.pre", "tekken-num3");
    w.strings("tokenizer.ggml.tokens", &tokens);
    w.i32s("tokenizer.ggml.token_type", &types);
    w.strings("tokenizer.ggml.merges", &[]);
    w.u32("tokenizer.ggml.bos_token_id", ToyDims::BOS);
    w.u32("tokenizer.ggml.eos_token_id", ToyDims::EOS);
    w.u32("tokenizer.ggml.unknown_token_id", 0);
    w.u32("tokenizer.ggml.padding_token_id", 11);
    w.bool("tokenizer.ggml.add_bos_token", true);
    w.bool("tokenizer.ggml.add_eos_token", false);
}

/// The tensors with their seeded values.
struct Gen<'a> {
    w: &'a mut Writer,
    rng: &'a mut Lcg,
}

impl Gen<'_> {
    /// An F32 tensor whose values are `f(rng)`, in file order.
    fn f32(&mut self, name: &str, dims: &[usize], mut f: impl FnMut(&mut Lcg) -> f32) {
        let n: usize = dims.iter().product();
        let bytes: Vec<u8> = (0..n).flat_map(|_| f(self.rng).to_le_bytes()).collect();
        self.w.tensor(name, dims, GGML_F32, &bytes);
    }

    /// A projection or matrix: uniform in `±0.25`.
    fn proj(&mut self, name: &str, dims: &[usize]) {
        self.f32(name, dims, |r| r.uniform(0.25));
    }

    /// A norm weight: `1 ± 0.1`.
    fn norm(&mut self, name: &str, dims: &[usize]) {
        self.f32(name, dims, |r| 1.0 + r.uniform(0.1));
    }

    /// A bias: `±0.1`.
    fn bias(&mut self, name: &str, dims: &[usize]) {
        self.f32(name, dims, |r| r.uniform(0.1));
    }

    /// An MXFP4 tensor: per 17-byte block, exponent 121 (scale `2^-7`, so
    /// at most `12 * 2^-7 ≈ 0.094`) and 16 seeded code bytes.
    fn mxfp4(&mut self, name: &str, dims: &[usize]) {
        let blocks = dims.iter().product::<usize>() / 32;
        let mut bytes = Vec::with_capacity(blocks * 17);
        for _ in 0..blocks {
            bytes.push(121);
            bytes.extend((0..16).map(|_| self.rng.byte()));
        }
        self.w.tensor(name, dims, GGML_MXFP4, &bytes);
    }

    /// `hc_*_read` and its norm.
    fn hc_read(&mut self, il: usize, read: &str, norm: &str) {
        self.f32(&format!("blk.{il}.{read}.weight"), &[3], |r| {
            1.0 / 3.0 + r.uniform(0.05)
        });
        self.norm(&format!("blk.{il}.{norm}.weight"), &[ToyDims::N_EMBD]);
    }

    /// `hc_*_mix` (about the identity) and `hc_*_write` (about 0.5).
    fn hc_write(&mut self, il: usize, mix: &str, write: &str) {
        let s = ToyDims::N_STREAM;
        let mut i = 0;
        self.f32(&format!("blk.{il}.{mix}.weight"), &[s, s], |r| {
            let diag = if i % (s + 1) == 0 { 1.0 } else { 0.0 };
            i += 1;
            diag + r.uniform(0.05)
        });
        self.f32(&format!("blk.{il}.{write}.weight"), &[s], |r| {
            0.5 + r.uniform(0.1)
        });
    }

    fn gdn(&mut self, il: usize) {
        type D = ToyDims;
        let (e, h) = (D::N_EMBD, D::GDN_HEADS);
        let (dk, dv) = (D::GDN_DK * h, D::GDN_DV * h);
        let r = D::HOUSEHOLDER;
        let t = |n: &str| format!("blk.{il}.{n}");
        self.proj(&t("attn_q.weight"), &[e, dk]);
        self.proj(&t("attn_k.weight"), &[e, dk * r]);
        self.proj(&t("attn_v.weight"), &[e, dv * r]);
        self.proj(&t("attn_output.weight"), &[dv, e]);
        self.proj(&t("attn_gate.weight"), &[e, dv]);
        self.f32(
            &t("ssm_conv1d.weight"),
            &[D::GDN_CONV, dk + r * (dk + dv)],
            |g| g.uniform(0.5),
        );
        self.proj(&t("ssm_alpha.weight"), &[e, h]);
        self.proj(&t("ssm_beta.weight"), &[e, h * r]);
        self.f32(&t("ssm_a.weight"), &[h], |g| -1.0 + g.uniform(0.5));
        self.bias(&t("ssm_dt.bias"), &[h]);
        self.norm(&t("ssm_norm.weight"), &[dv]);
    }

    fn attn(&mut self, il: usize) {
        type D = ToyDims;
        let (e, hd) = (D::N_EMBD, D::HEAD_DIM);
        let (ih, id) = (D::IDX_HEADS, D::IDX_DIM);
        let t = |n: &str| format!("blk.{il}.{n}");
        self.proj(&t("attn_q.weight"), &[e, hd * D::N_HEAD]);
        self.proj(&t("attn_k.weight"), &[e, hd]);
        self.proj(&t("attn_v.weight"), &[e, hd]);
        self.proj(&t("attn_output.weight"), &[hd * D::N_HEAD, e]);
        self.proj(&t("indexer.attn_k.weight"), &[e, id]);
        self.norm(&t("indexer.k_norm.weight"), &[id]);
        self.bias(&t("indexer.k_norm.bias"), &[id]);
        self.norm(&t("indexer.q_norm.weight"), &[e]);
        self.bias(&t("indexer.q_norm.bias"), &[e]);
        self.proj(&t("indexer.attn_q_b.weight"), &[e, id * ih]);
        self.proj(&t("indexer.proj.weight"), &[e, ih]);
    }

    fn moe(&mut self, il: usize) {
        type D = ToyDims;
        let (e, lat, n, w) = (D::N_EMBD, D::LATENT, D::N_EXPERT, D::EXPERT_WIDTH);
        let t = |s: &str| format!("blk.{il}.{s}");
        self.hc_read(il, "hc_moe_read", "ffn_pre_exp_norm");
        self.proj(&t("ffn_gate_inp.weight"), &[e, n]);
        self.bias(&t("exp_probs_b.bias"), &[n]);
        self.proj(&t("ffn_latent_down.weight"), &[e, lat]);
        self.proj(&t("ffn_latent_up.weight"), &[lat, e]);
        self.norm(&t("ffn_routed_norm.weight"), &[lat]);
        self.mxfp4(&t("ffn_up_exps.weight"), &[lat, w, n]);
        self.mxfp4(&t("ffn_down_exps.weight"), &[w, lat, n]);
        self.proj(&t("ffn_up_shexp.weight"), &[e, w]);
        self.proj(&t("ffn_down_shexp.weight"), &[w, e]);
    }
}

fn tensors(writer: &mut Writer, rng: &mut Lcg) {
    type D = ToyDims;
    let mut g = Gen { w: writer, rng };
    let (e, v) = (D::N_EMBD, D::N_VOCAB);
    g.f32("token_embd.weight", &[e, v], |r| r.uniform(1.0));
    for il in 0..D::N_LAYER {
        g.hc_read(il, "hc_attn_read", "attn_norm");
        g.hc_write(il, "hc_attn_mix", "hc_attn_write");
        if il == 2 {
            g.attn(il);
        } else {
            g.gdn(il);
        }
        if il != 1 {
            g.hc_read(il, "hc_ffn_read", "ffn_norm");
            g.hc_write(il, "hc_ffn_mix", "hc_ffn_write");
        }
        match il {
            0 => {
                let d = D::DENSE_WIDTH;
                g.proj("blk.0.ffn_up.weight", &[e, d]);
                g.proj("blk.0.ffn_down.weight", &[d, e]);
            }
            2 | 3 => g.moe(il),
            _ => {}
        }
    }
    g.norm("output_norm.weight", &[e]);
    g.f32("hc_head_read.weight", &[D::N_STREAM], |r| {
        1.0 / 3.0 + r.uniform(0.05)
    });
    g.proj("output.weight", &[e, v]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::nemochonk::config::{Ffn, Mixer};
    use crate::nemochonk::forward::{State, step};
    use crate::nemochonk::model::{FfnW, Model};
    use crate::qwen4::model::WType;
    use crate::qwen4::pool::Pool;
    use crate::tokenizer::{Family, Vocab};
    use std::path::PathBuf;

    /// A per-test file under the temp dir, removed on drop.
    struct TempToy(PathBuf);

    impl TempToy {
        fn new(tag: &str, dims: &ToyDims) -> Self {
            let p = std::env::temp_dir()
                .join(format!("nemochonk_toy_{tag}_{}.gguf", std::process::id()));
            write_with(&p, dims).expect("write toy");
            Self(p)
        }
    }

    impl Drop for TempToy {
        fn drop(&mut self) {
            std::fs::remove_file(&self.0).ok();
        }
    }

    /// Logits for each of `tokens`, stepped from an empty state.
    fn run(path: &Path, tokens: &[u32]) -> Vec<Vec<f32>> {
        let m = Model::open(path).expect("open toy");
        let pool = Pool::new(2);
        let mut st = State::new(m.config());
        tokens
            .iter()
            .map(|&t| {
                step(&m, &pool, &mut st, t, true)
                    .expect("step")
                    .expect("logits")
            })
            .collect()
    }

    const TOKENS: [u32; 10] = [1, 3, 40, 77, 120, 200, 4, 293, 55, 9];

    #[test]
    fn opens_and_steps_ten_tokens_to_finite_logits() {
        let toy = TempToy::new("steps", &ToyDims::default());
        let m = Model::open(&toy.0).expect("open toy");
        let c = m.config();
        assert_eq!(c.mixers, [Mixer::Gdn, Mixer::Gdn, Mixer::Attn, Mixer::Gdn]);
        assert_eq!(
            c.ffns,
            [
                Ffn::Dense(ToyDims::DENSE_WIDTH),
                Ffn::None,
                Ffn::Moe(ToyDims::EXPERT_WIDTH),
                Ffn::Moe(ToyDims::EXPERT_WIDTH)
            ]
        );
        assert_eq!((c.n_vocab, c.n_ctx, c.idx_top_k), (ToyDims::N_VOCAB, 64, 4));
        let FfnW::Moe(moe) = &m.layer(2).ffn else {
            panic!("block 2 is MoE")
        };
        assert_eq!(moe.up_exps.ty, WType::Mxfp4);
        let logits = run(&toy.0, &TOKENS);
        for (i, l) in logits.iter().enumerate() {
            assert_eq!(l.len(), ToyDims::N_VOCAB, "token {i}");
            assert!(l.iter().all(|v| v.is_finite()), "token {i}: {l:?}");
            assert!(l.iter().any(|&v| v != 0.0), "token {i} all zero");
        }
    }

    #[test]
    fn a_full_context_stays_finite() {
        let toy = TempToy::new("full", &ToyDims::default());
        let tokens: Vec<u32> = (0..64u32).map(|i| (i * 37 + 5) % 294).collect();
        let logits = run(&toy.0, &tokens);
        assert!(
            logits
                .iter()
                .flatten()
                .all(|v| v.is_finite() && v.abs() < 1e3)
        );
    }

    /// The same weights with `top_k` 4 and 64: positions 0..=3 see every
    /// cached key either way, so their logits are bit-identical; from
    /// position 4 the indexer restricts attention to 4 of them, so they differ.
    #[test]
    fn the_indexer_restricts_attention_past_top_k() {
        let small = TempToy::new("k4", &ToyDims::default());
        let wide = TempToy::new(
            "k64",
            &ToyDims {
                idx_top_k: 64,
                ..ToyDims::default()
            },
        );
        let a = run(&small.0, &TOKENS);
        let b = run(&wide.0, &TOKENS);
        for i in 0..4 {
            assert_eq!(a[i], b[i], "token {i} is within top_k");
        }
        for i in 4..TOKENS.len() {
            assert_ne!(a[i], b[i], "token {i}: the indexer should drop a position");
        }
    }

    #[test]
    fn the_vocab_loads_and_text_round_trips() {
        let toy = TempToy::new("vocab", &ToyDims::default());
        let g = Gguf::open(&toy.0).expect("header");
        let v = Vocab::from_gguf(&g).expect("vocab");
        assert_eq!(v.family(), Family::NemoChonk);
        assert_eq!((v.nemochonk_special("<s>"), v.eos()), (Some(1), 2));
        for (id, name) in [
            (3, "[INST]"),
            (4, "[/INST]"),
            (17, "[SYSTEM_PROMPT]"),
            (32, "[ARGS]"),
            (34, "[THINK]"),
            (37, "[/MODEL_SETTINGS]"),
        ] {
            assert_eq!(v.nemochonk_special(name), Some(id), "{name}");
        }
        let text = "Hello, wörld 123 [x]\n\tok";
        let ids = v.tokenize_text(text);
        assert_eq!(ids.len(), text.len());
        assert!(ids.iter().all(|&id| id >= 38), "{ids:?}");
        let back: Vec<u8> = ids.iter().flat_map(|&id| v.token_bytes(id)).collect();
        assert_eq!(back, text.as_bytes());
        let chat = v.tokenize_rendered_chat("[INST]hi[/INST]");
        assert_eq!(chat, [3, 38 + 104, 38 + 105, 4]);
    }

    #[test]
    fn writes_are_deterministic() {
        let dims = ToyDims::default();
        let first = TempToy::new("det_a", &dims);
        let second = TempToy::new("det_b", &dims);
        let one = std::fs::read(&first.0).expect("read");
        assert_eq!(one, std::fs::read(&second.0).expect("read"));
        assert_eq!(one, bytes(&dims));
        let other = bytes(&ToyDims { seed: 7, ..dims });
        assert_eq!(other.len(), one.len());
        assert_ne!(other, one);
    }
}
