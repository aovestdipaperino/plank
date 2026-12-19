// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! A `NemoChonk` checkpoint's tensors, bound by role as
//! `llama_model_nemochonk::load_arch_tensors` (llama.cpp
//! `src/models/nemochonk.cpp`, trunk only) binds them, checked for type and
//! shape, and loaded lazily.
//!
//! Only the header is read at open. A tensor's bytes are read with one
//! `pread` the first time it is used and then stay resident, like Qwen4's
//! `TensorRef`; the routed experts share their tensor's resident bytes.
//! `token_embd` is never resident: [`Model::embedding`] reads one row per call.

use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use super::config::{Config, Ffn, Mixer};
use crate::error::{Error, Result};
use crate::gguf::Gguf;
use crate::quant::{bf16, f16, f32 as qf32, q8_0};
use crate::qwen4::model::{WType, WeightRows, pread_exact};

/// A tensor's location; its bytes load on first use and stay resident.
#[derive(Debug)]
pub struct Tensor {
    pub name: String,
    pub ty: WType,
    pub dims: Vec<u64>,
    shard: usize,
    offset: u64,
    bytes: u64,
    data: OnceLock<Arc<[u8]>>,
    values: OnceLock<Arc<[f32]>>,
}

impl Tensor {
    /// Values per row (`dims[0]`).
    #[must_use]
    pub fn cols(&self) -> usize {
        to_usize(self.dims[0])
    }

    /// Rows: the product of every dimension after the first (all experts'
    /// rows for a 3-D tensor).
    #[must_use]
    pub fn rows(&self) -> usize {
        to_usize(self.dims[1..].iter().product())
    }

    /// Values in the whole tensor.
    #[must_use]
    pub fn n_elems(&self) -> usize {
        to_usize(self.dims.iter().product())
    }

    /// The shard file holding the tensor.
    #[must_use]
    pub const fn shard(&self) -> usize {
        self.shard
    }

    /// The tensor's absolute byte offset in its shard file.
    #[must_use]
    pub const fn file_offset(&self) -> u64 {
        self.offset
    }

    /// The tensor's size in bytes.
    #[must_use]
    pub fn byte_len(&self) -> u64 {
        self.bytes
    }
}

fn to_usize(v: u64) -> usize {
    usize::try_from(v).expect("tensor size fits usize")
}

/// A hyper-connection read: the stream-mixing vector and the norm that follows.
#[derive(Debug)]
pub struct HcRead {
    pub read: Tensor,
    pub norm: Tensor,
}

/// A hyper-connection write: the stream mix matrix and the write vector.
#[derive(Debug)]
pub struct HcWrite {
    pub mix: Tensor,
    pub write: Tensor,
}

/// A gated delta net block.
#[derive(Debug)]
pub struct GdnW {
    pub wq: Tensor,
    pub wk: Tensor,
    pub wv: Tensor,
    pub wg: Tensor,
    pub wo: Tensor,
    pub conv: Tensor,
    pub alpha: Tensor,
    pub beta: Tensor,
    pub a: Tensor,
    pub dt_b: Tensor,
    pub norm: Tensor,
}

/// An MQA attention block with its (K-side) lightning indexer.
#[derive(Debug)]
pub struct AttnW {
    pub wq: Tensor,
    pub wk: Tensor,
    pub wv: Tensor,
    pub wo: Tensor,
    pub idx_k: Tensor,
    pub idx_k_norm: Tensor,
    pub idx_k_norm_b: Tensor,
    pub idx_q_norm: Tensor,
    pub idx_q_norm_b: Tensor,
    pub idx_q_b: Tensor,
    pub idx_proj: Tensor,
}

/// The latent `MoE` half.
#[derive(Debug)]
pub struct MoeW {
    /// `hc_moe_read` and `ffn_pre_exp_norm`.
    pub read: HcRead,
    pub gate: Tensor,
    pub bias: Tensor,
    pub latent_down: Tensor,
    pub latent_up: Tensor,
    pub routed_norm: Tensor,
    pub up_exps: Tensor,
    pub down_exps: Tensor,
    pub up_sh: Tensor,
    pub down_sh: Tensor,
}

/// A dense `relu^2` FFN.
#[derive(Debug)]
pub struct DenseW {
    pub up: Tensor,
    pub down: Tensor,
}

#[derive(Debug)]
pub enum MixerW {
    Gdn(GdnW),
    Attn(AttnW),
}

#[derive(Debug)]
pub enum FfnW {
    None,
    Dense(Box<DenseW>),
    Moe(Box<MoeW>),
}

/// The latent `MoE` half of the MTP (`nextn`) block: identical to [`MoeW`]
/// except there are no hyper-connection read weights and `ffn_pre_exp_norm`
/// is optional (`nemochonk.cpp:174,305`).
#[derive(Debug)]
pub struct MtpMoeW {
    pub pre_exp_norm: Option<Tensor>,
    pub gate: Tensor,
    pub bias: Tensor,
    pub latent_down: Tensor,
    pub latent_up: Tensor,
    pub routed_norm: Tensor,
    pub up_exps: Tensor,
    pub down_exps: Tensor,
    pub up_sh: Tensor,
    pub down_sh: Tensor,
}

/// The single-stream Multi-Token Prediction (`blk.{n_layer}.*` / `nextn.*`)
/// block from an MTP sidecar or merged GGUF (`nemochonk.cpp:106-184,283-308`).
#[derive(Debug)]
pub struct MtpLayer {
    pub enorm: Tensor,
    pub hnorm: Tensor,
    pub eh_proj: Tensor,
    pub shared_head_norm: Tensor,
    pub attn_norm: Tensor,
    pub attn: AttnW,
    pub ffn_norm: Tensor,
    pub moe: MtpMoeW,
    pub expert_width: usize,
}

/// One trunk block.
#[derive(Debug)]
pub struct Layer {
    pub attn_read: HcRead,
    pub attn_write: HcWrite,
    pub mixer: MixerW,
    pub ffn_read: Option<HcRead>,
    pub ffn_write: Option<HcWrite>,
    pub ffn: FfnW,
}

/// An open `NemoChonk` checkpoint.
#[derive(Debug)]
pub struct Model {
    files: Vec<File>,
    cfg: Config,
    token_embd: Tensor,
    output: Tensor,
    output_norm: Tensor,
    head_read: Tensor,
    layers: Vec<Layer>,
    mtp: Option<Box<MtpLayer>>,
    /// Bytes held by the lazy caches (`data` and `values` of every tensor).
    resident: AtomicU64,
}

/// Which types a role accepts.
#[derive(Clone, Copy)]
enum Kind {
    /// Projections and matrices.
    Dense,
    /// Small vectors read as values.
    Vector,
    /// Routed experts.
    Expert,
}

fn type_name(t: u32) -> String {
    match WType::from_ggml(t) {
        Some(w) => format!("{w:?}"),
        None => format!("ggml type {t}"),
    }
}

/// Values per quantisation block (1 for the float types).
fn block_elems(t: WType) -> usize {
    match t {
        WType::F32 | WType::F16 | WType::Bf16 => 1,
        WType::Q4K | WType::Q6K => 256,
        WType::Q5_0 | WType::Q8_0 | WType::Iq4Nl | WType::Mxfp4 => 32,
    }
}

fn bind(g: &Gguf, name: &str, dims: &[usize], kind: Kind) -> Result<Tensor> {
    let info = g
        .tensor(name)
        .ok_or_else(|| Error::Format(format!("missing tensor {name}")))?;
    let want: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
    // The file pads every tensor to four dimensions with trailing ones.
    let mut have = info.dims.clone();
    while have.len() > 1 && have.last() == Some(&1) {
        have.pop();
    }
    if have != want {
        return Err(Error::Format(format!(
            "tensor {name} has dims {have:?}, expected {want:?}"
        )));
    }
    let ty = WType::from_ggml(info.ggml_type).filter(|t| match kind {
        Kind::Dense => matches!(t, WType::F32 | WType::F16 | WType::Bf16 | WType::Q8_0),
        Kind::Vector => matches!(t, WType::F32 | WType::F16 | WType::Bf16),
        Kind::Expert => *t == WType::Mxfp4,
    });
    let Some(ty) = ty else {
        return Err(Error::Format(format!(
            "tensor {name} has type {}, which its role does not accept",
            type_name(info.ggml_type)
        )));
    };
    let block = block_elems(ty);
    if !want[0].is_multiple_of(block as u64) {
        return Err(Error::Format(format!(
            "tensor {name} has {} columns, not a multiple of the {block}-value blocks of {ty:?}",
            want[0]
        )));
    }
    let rows: u64 = want[1..].iter().product();
    let bytes = ty.row_bytes(to_usize(want[0])) as u64 * rows;
    Ok(Tensor {
        name: name.to_string(),
        ty,
        dims: want,
        shard: info.shard,
        offset: g.tensor_abs_offset(info),
        bytes,
        data: OnceLock::new(),
        values: OnceLock::new(),
    })
}

fn hc_read(g: &Gguf, il: usize, read: &str, norm: &str, c: &Config) -> Result<HcRead> {
    Ok(HcRead {
        read: bind(
            g,
            &format!("blk.{il}.{read}.weight"),
            &[c.n_stream],
            Kind::Vector,
        )?,
        norm: bind(
            g,
            &format!("blk.{il}.{norm}.weight"),
            &[c.n_embd],
            Kind::Vector,
        )?,
    })
}

fn hc_write(g: &Gguf, il: usize, mix: &str, write: &str, c: &Config) -> Result<HcWrite> {
    Ok(HcWrite {
        mix: bind(
            g,
            &format!("blk.{il}.{mix}.weight"),
            &[c.n_stream, c.n_stream],
            Kind::Vector,
        )?,
        write: bind(
            g,
            &format!("blk.{il}.{write}.weight"),
            &[c.n_stream],
            Kind::Vector,
        )?,
    })
}

fn bind_gdn(g: &Gguf, il: usize, c: &Config) -> Result<GdnW> {
    let (heads, hh) = (c.gdn_heads, c.householder);
    let dk = c.gdn_dk * heads;
    let dv = c.gdn_dv * heads;
    let t = |name: &str, dims: &[usize], k: Kind| bind(g, &format!("blk.{il}.{name}"), dims, k);
    Ok(GdnW {
        wq: t("attn_q.weight", &[c.n_embd, dk], Kind::Dense)?,
        wk: t("attn_k.weight", &[c.n_embd, dk * hh], Kind::Dense)?,
        wv: t("attn_v.weight", &[c.n_embd, dv * hh], Kind::Dense)?,
        wo: t("attn_output.weight", &[dv, c.n_embd], Kind::Dense)?,
        wg: t("attn_gate.weight", &[c.n_embd, dv], Kind::Dense)?,
        conv: t(
            "ssm_conv1d.weight",
            &[c.gdn_conv, dk + hh * (dk + dv)],
            Kind::Vector,
        )?,
        alpha: t("ssm_alpha.weight", &[c.n_embd, heads], Kind::Dense)?,
        beta: t("ssm_beta.weight", &[c.n_embd, heads * hh], Kind::Dense)?,
        a: t("ssm_a.weight", &[heads], Kind::Vector)?,
        dt_b: t("ssm_dt.bias", &[heads], Kind::Vector)?,
        norm: t("ssm_norm.weight", &[dv], Kind::Vector)?,
    })
}

fn bind_at(g: &Gguf, shard_base: usize, name: &str, dims: &[usize], kind: Kind) -> Result<Tensor> {
    let mut t = bind(g, name, dims, kind)?;
    t.shard += shard_base;
    Ok(t)
}

fn bind_attn_at(g: &Gguf, shard_base: usize, il: usize, c: &Config) -> Result<AttnW> {
    let t = |n: &str, dims: &[usize], k: Kind| {
        bind_at(g, shard_base, &format!("blk.{il}.{n}"), dims, k)
    };
    let (e, hd) = (c.n_embd, c.head_dim);
    let (ih, id) = (c.idx_heads, c.idx_dim);
    Ok(AttnW {
        wq: t("attn_q.weight", &[e, hd * c.n_head], Kind::Dense)?,
        wk: t("attn_k.weight", &[e, hd], Kind::Dense)?,
        wv: t("attn_v.weight", &[e, hd], Kind::Dense)?,
        wo: t("attn_output.weight", &[hd * c.n_head, e], Kind::Dense)?,
        idx_k: t("indexer.attn_k.weight", &[e, id], Kind::Dense)?,
        idx_k_norm: t("indexer.k_norm.weight", &[id], Kind::Vector)?,
        idx_k_norm_b: t("indexer.k_norm.bias", &[id], Kind::Vector)?,
        idx_q_norm: t("indexer.q_norm.weight", &[e], Kind::Vector)?,
        idx_q_norm_b: t("indexer.q_norm.bias", &[e], Kind::Vector)?,
        idx_q_b: t("indexer.attn_q_b.weight", &[e, id * ih], Kind::Dense)?,
        idx_proj: t("indexer.proj.weight", &[e, ih], Kind::Dense)?,
    })
}

fn bind_mtp_layer(
    g: &Gguf,
    shard_base: usize,
    il: usize,
    c: &Config,
    width: usize,
) -> Result<MtpLayer> {
    let t = |n: &str, dims: &[usize], k: Kind| {
        bind_at(g, shard_base, &format!("blk.{il}.{n}"), dims, k)
    };
    let (emb, lat, n_exp) = (c.n_embd, c.latent, c.n_expert);
    let pre_exp_name = format!("blk.{il}.ffn_pre_exp_norm.weight");
    let pre_exp_norm = g
        .tensor(&pre_exp_name)
        .is_some()
        .then(|| bind_at(g, shard_base, &pre_exp_name, &[emb], Kind::Vector))
        .transpose()?;
    Ok(MtpLayer {
        enorm: t("nextn.enorm.weight", &[emb], Kind::Vector)?,
        hnorm: t("nextn.hnorm.weight", &[emb], Kind::Vector)?,
        eh_proj: t("nextn.eh_proj.weight", &[2 * emb, emb], Kind::Dense)?,
        shared_head_norm: t("nextn.shared_head_norm.weight", &[emb], Kind::Vector)?,
        attn_norm: t("attn_norm.weight", &[emb], Kind::Vector)?,
        attn: bind_attn_at(g, shard_base, il, c)?,
        ffn_norm: t("ffn_norm.weight", &[emb], Kind::Vector)?,
        moe: MtpMoeW {
            pre_exp_norm,
            gate: t("ffn_gate_inp.weight", &[emb, n_exp], Kind::Dense)?,
            bias: t("exp_probs_b.bias", &[n_exp], Kind::Vector)?,
            latent_down: t("ffn_latent_down.weight", &[emb, lat], Kind::Dense)?,
            latent_up: t("ffn_latent_up.weight", &[lat, emb], Kind::Dense)?,
            routed_norm: t("ffn_routed_norm.weight", &[lat], Kind::Vector)?,
            up_exps: t("ffn_up_exps.weight", &[lat, width, n_exp], Kind::Expert)?,
            down_exps: t("ffn_down_exps.weight", &[width, lat, n_exp], Kind::Expert)?,
            up_sh: t("ffn_up_shexp.weight", &[emb, width], Kind::Dense)?,
            down_sh: t("ffn_down_shexp.weight", &[width, emb], Kind::Dense)?,
        },
        expert_width: width,
    })
}

fn check_mtp_compat(trunk: &Config, side: &Config) -> Result<()> {
    let ok = trunk.n_layer == side.n_layer
        && trunk.n_embd == side.n_embd
        && trunk.n_vocab == side.n_vocab
        && trunk.n_head == side.n_head
        && trunk.head_dim == side.head_dim
        && trunk.idx_heads == side.idx_heads
        && trunk.idx_dim == side.idx_dim
        && trunk.n_expert == side.n_expert
        && trunk.n_expert_used == side.n_expert_used
        && trunk.latent == side.latent;
    if ok {
        Ok(())
    } else {
        Err(Error::Format(
            "nemochonk mtp sidecar dimensions do not match the trunk model".into(),
        ))
    }
}

fn bind_attn(g: &Gguf, il: usize, c: &Config) -> Result<AttnW> {
    bind_attn_at(g, 0, il, c)
}

fn bind_moe(g: &Gguf, il: usize, c: &Config, width: usize) -> Result<MoeW> {
    let t = |name: &str, dims: &[usize], k: Kind| bind(g, &format!("blk.{il}.{name}"), dims, k);
    let (emb, lat, n_exp) = (c.n_embd, c.latent, c.n_expert);
    Ok(MoeW {
        read: hc_read(g, il, "hc_moe_read", "ffn_pre_exp_norm", c)?,
        gate: t("ffn_gate_inp.weight", &[emb, n_exp], Kind::Dense)?,
        bias: t("exp_probs_b.bias", &[n_exp], Kind::Vector)?,
        latent_down: t("ffn_latent_down.weight", &[emb, lat], Kind::Dense)?,
        latent_up: t("ffn_latent_up.weight", &[lat, emb], Kind::Dense)?,
        routed_norm: t("ffn_routed_norm.weight", &[lat], Kind::Vector)?,
        up_exps: t("ffn_up_exps.weight", &[lat, width, n_exp], Kind::Expert)?,
        down_exps: t("ffn_down_exps.weight", &[width, lat, n_exp], Kind::Expert)?,
        up_sh: t("ffn_up_shexp.weight", &[emb, width], Kind::Dense)?,
        down_sh: t("ffn_down_shexp.weight", &[width, emb], Kind::Dense)?,
    })
}

fn bind_layer(g: &Gguf, il: usize, c: &Config) -> Result<Layer> {
    let mixer = match c.mixers[il] {
        Mixer::Gdn => MixerW::Gdn(bind_gdn(g, il, c)?),
        Mixer::Attn => MixerW::Attn(bind_attn(g, il, c)?),
    };
    let has_ffn = c.ffns[il] != Ffn::None;
    let ffn = match c.ffns[il] {
        Ffn::None => FfnW::None,
        Ffn::Dense(w) => FfnW::Dense(Box::new(DenseW {
            up: bind(
                g,
                &format!("blk.{il}.ffn_up.weight"),
                &[c.n_embd, w],
                Kind::Dense,
            )?,
            down: bind(
                g,
                &format!("blk.{il}.ffn_down.weight"),
                &[w, c.n_embd],
                Kind::Dense,
            )?,
        })),
        Ffn::Moe(w) => FfnW::Moe(Box::new(bind_moe(g, il, c, w)?)),
    };
    Ok(Layer {
        attn_read: hc_read(g, il, "hc_attn_read", "attn_norm", c)?,
        attn_write: hc_write(g, il, "hc_attn_mix", "hc_attn_write", c)?,
        mixer,
        ffn_read: has_ffn
            .then(|| hc_read(g, il, "hc_ffn_read", "ffn_norm", c))
            .transpose()?,
        ffn_write: has_ffn
            .then(|| hc_write(g, il, "hc_ffn_mix", "hc_ffn_write", c))
            .transpose()?,
        ffn,
    })
}

impl Model {
    /// Opens the checkpoint at `path` (reading only the header) and binds
    /// every trunk tensor.
    ///
    /// # Errors
    /// `Error::Io`, `Error::Format` for a missing tensor or a wrong shape or
    /// type (naming the tensor), `Error::Unsupported` for a configuration
    /// `llama.cpp` refuses too.
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_with_mtp(path, None)
    }

    /// Opens the checkpoint at `path` and optionally binds a Multi-Token
    /// Prediction (`nextn`) companion GGUF at `mtp_path` when the main file
    /// carries no in-file MTP block.
    ///
    /// # Errors
    /// As [`Self::open`], plus MTP sidecar read or compatibility failures.
    pub fn open_with_mtp(path: &Path, mtp_path: Option<&Path>) -> Result<Self> {
        let (g, shard_paths) = Gguf::open_all(path)?;
        let mut files = shard_paths
            .iter()
            .map(File::open)
            .collect::<std::io::Result<Vec<_>>>()?;
        let (cfg, in_file_mtp) = Config::from_gguf_with_nextn(&g)?;
        let layers = (0..cfg.n_layer)
            .map(|il| bind_layer(&g, il, &cfg))
            .collect::<Result<Vec<_>>>()?;
        let mtp = if let Some(width) = in_file_mtp
            && g.tensor(&format!("blk.{}.nextn.eh_proj.weight", cfg.n_layer))
                .is_some()
        {
            Some(Box::new(bind_mtp_layer(&g, 0, cfg.n_layer, &cfg, width)?))
        } else if let Some(mp) = mtp_path {
            let (mg, mshards) = Gguf::open_all(mp)?;
            let (mcfg, Some(width)) = Config::from_gguf_with_nextn(&mg)? else {
                return Err(Error::Format(
                    "nemochonk mtp sidecar has no nextn_predict_layers = 1 head".into(),
                ));
            };
            check_mtp_compat(&cfg, &mcfg)?;
            let shard_base = files.len();
            for sp in &mshards {
                files.push(File::open(sp)?);
            }
            Some(Box::new(bind_mtp_layer(
                &mg,
                shard_base,
                cfg.n_layer,
                &cfg,
                width,
            )?))
        } else {
            None
        };
        Ok(Self {
            token_embd: bind(
                &g,
                "token_embd.weight",
                &[cfg.n_embd, cfg.n_vocab],
                Kind::Dense,
            )?,
            output: bind(&g, "output.weight", &[cfg.n_embd, cfg.n_vocab], Kind::Dense)?,
            output_norm: bind(&g, "output_norm.weight", &[cfg.n_embd], Kind::Vector)?,
            head_read: bind(&g, "hc_head_read.weight", &[cfg.n_stream], Kind::Vector)?,
            layers,
            mtp,
            files,
            cfg,
            resident: AtomicU64::new(0),
        })
    }

    /// The bound MTP (`nextn`) block, if loaded.
    #[must_use]
    pub fn mtp(&self) -> Option<&MtpLayer> {
        self.mtp.as_deref()
    }

    /// Whether an MTP block is bound on this model.
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    #[must_use]
    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// Block `il`.
    ///
    /// # Panics
    /// If `il` is not a block index.
    #[must_use]
    pub fn layer(&self, il: usize) -> &Layer {
        &self.layers[il]
    }

    #[must_use]
    pub fn output(&self) -> &Tensor {
        &self.output
    }

    #[must_use]
    pub fn output_norm(&self) -> &Tensor {
        &self.output_norm
    }

    #[must_use]
    pub fn head_read(&self) -> &Tensor {
        &self.head_read
    }

    /// `token_embd`; read it a row at a time ([`Self::embedding`],
    /// [`EmbdRows`]), never whole.
    #[must_use]
    pub fn token_embd(&self) -> &Tensor {
        &self.token_embd
    }

    /// Every tensor the forward pass reads apart from `token_embd`, in file
    /// binding order: block by block, then `output_norm`, `hc_head_read` and
    /// `output`. What a backend that holds the model resident uploads.
    #[must_use]
    pub fn trunk_tensors(&self) -> Vec<&Tensor> {
        let mut out = Vec::new();
        for l in &self.layers {
            out.extend([&l.attn_read.read, &l.attn_read.norm]);
            out.extend([&l.attn_write.mix, &l.attn_write.write]);
            match &l.mixer {
                MixerW::Gdn(g) => out.extend([
                    &g.wq, &g.wk, &g.wv, &g.wg, &g.wo, &g.conv, &g.alpha, &g.beta, &g.a, &g.dt_b,
                    &g.norm,
                ]),
                MixerW::Attn(a) => out.extend([
                    &a.wq,
                    &a.wk,
                    &a.wv,
                    &a.wo,
                    &a.idx_k,
                    &a.idx_k_norm,
                    &a.idx_k_norm_b,
                    &a.idx_q_norm,
                    &a.idx_q_norm_b,
                    &a.idx_q_b,
                    &a.idx_proj,
                ]),
            }
            if let Some(r) = &l.ffn_read {
                out.extend([&r.read, &r.norm]);
            }
            if let Some(w) = &l.ffn_write {
                out.extend([&w.mix, &w.write]);
            }
            match &l.ffn {
                FfnW::None => {}
                FfnW::Dense(d) => out.extend([&d.up, &d.down]),
                FfnW::Moe(m) => {
                    out.extend([
                        &m.read.read,
                        &m.read.norm,
                        &m.gate,
                        &m.bias,
                        &m.latent_down,
                        &m.latent_up,
                        &m.routed_norm,
                        &m.up_exps,
                        &m.down_exps,
                        &m.up_sh,
                        &m.down_sh,
                    ]);
                }
            }
        }
        if let Some(mtp) = &self.mtp {
            let a = &mtp.attn;
            let m = &mtp.moe;
            out.extend([
                &mtp.enorm,
                &mtp.hnorm,
                &mtp.eh_proj,
                &mtp.shared_head_norm,
                &mtp.attn_norm,
                &a.wq,
                &a.wk,
                &a.wv,
                &a.wo,
                &a.idx_k,
                &a.idx_k_norm,
                &a.idx_k_norm_b,
                &a.idx_q_norm,
                &a.idx_q_norm_b,
                &a.idx_q_b,
                &a.idx_proj,
                &mtp.ffn_norm,
            ]);
            if let Some(pre) = &m.pre_exp_norm {
                out.push(pre);
            }
            out.extend([
                &m.gate,
                &m.bias,
                &m.latent_down,
                &m.latent_up,
                &m.routed_norm,
                &m.up_exps,
                &m.down_exps,
                &m.up_sh,
                &m.down_sh,
            ]);
        }
        out.extend([&self.output_norm, &self.head_read, &self.output]);
        out
    }

    /// Reads `buf.len()` bytes of `t` from byte `off` within the tensor,
    /// straight from the file: never through, and never into, the lazy
    /// caches.
    ///
    /// # Errors
    /// `Error::Format` if the range is outside the tensor; `Error::Io` when
    /// the read fails.
    pub fn read_tensor_at(&self, t: &Tensor, buf: &mut [u8], off: u64) -> Result<()> {
        if off.saturating_add(buf.len() as u64) > t.bytes {
            return Err(Error::Format(format!(
                "read of {} bytes at {off} is outside tensor {} ({} bytes)",
                buf.len(),
                t.name,
                t.bytes
            )));
        }
        pread_exact(&self.files[t.shard], buf, t.offset + off)?;
        Ok(())
    }

    /// Bytes the lazy caches ([`Self::rows`], [`Self::expert`],
    /// [`Self::f32s`]) hold now; 0 until one of them first reads a tensor.
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.resident.load(Ordering::Relaxed)
    }

    /// A row reader for `token_embd` with its own handle on the file, so it
    /// outlives no borrow of `self`.
    ///
    /// # Errors
    /// `Error::Io` when the file handle cannot be duplicated.
    pub fn embd_rows(&self) -> Result<EmbdRows> {
        let t = &self.token_embd;
        Ok(EmbdRows {
            file: self.files[t.shard].try_clone()?,
            offset: t.offset,
            ty: t.ty,
            cols: t.cols(),
            n_vocab: t.dims[1],
        })
    }

    fn resident(&self, t: &Tensor) -> Result<Arc<[u8]>> {
        if let Some(d) = t.data.get() {
            return Ok(Arc::clone(d));
        }
        let mut buf = vec![0u8; to_usize(t.bytes)];
        pread_exact(&self.files[t.shard], &mut buf, t.offset)?;
        let d: Arc<[u8]> = buf.into();
        let held = t.data.get_or_init(|| Arc::clone(&d));
        if Arc::ptr_eq(held, &d) {
            self.resident.fetch_add(t.bytes, Ordering::Relaxed);
        }
        Ok(Arc::clone(held))
    }

    /// The whole of a tensor as rows, resident after first use.
    ///
    /// # Errors
    /// `Error::Io` when the read fails.
    pub fn rows(&self, t: &Tensor) -> Result<WeightRows> {
        Ok(WeightRows {
            data: self.resident(t)?,
            start: 0,
            ty: t.ty,
            cols: t.cols(),
            rows: t.rows(),
        })
    }

    /// The `[in, out]` rows of expert `e` of a 3-D tensor, sharing the
    /// resident bytes.
    ///
    /// # Errors
    /// `Error::Io` when the read fails.
    ///
    /// # Panics
    /// If `t` is not 3-D or `e` is not an expert index.
    pub fn expert(&self, t: &Tensor, e: usize) -> Result<WeightRows> {
        assert!(t.dims.len() == 3 && (e as u64) < t.dims[2], "expert {e}");
        let cols = t.cols();
        let rows = to_usize(t.dims[1]);
        let slice = t.ty.row_bytes(cols) * rows;
        Ok(WeightRows {
            data: self.resident(t)?,
            start: e * slice,
            ty: t.ty,
            cols,
            rows,
        })
    }

    /// The values of an F32/F16/BF16 tensor.
    ///
    /// # Errors
    /// `Error::Format` for another type; `Error::Io` when the read fails.
    pub fn f32s(&self, t: &Tensor) -> Result<Arc<[f32]>> {
        if !matches!(t.ty, WType::F32 | WType::F16 | WType::Bf16) {
            return Err(Error::Format(format!(
                "tensor {} has type {:?}, expected F32/F16/BF16",
                t.name, t.ty
            )));
        }
        if let Some(v) = t.values.get() {
            return Ok(Arc::clone(v));
        }
        let raw = self.resident(t)?;
        let n: usize = t.dims.iter().map(|&d| to_usize(d)).product();
        let mut vals = vec![0.0f32; n];
        match t.ty {
            WType::F32 => qf32::dequant_row(&raw, &mut vals),
            WType::F16 => f16::dequant_row(&raw, &mut vals),
            _ => bf16::dequant_row(&raw, &mut vals),
        }
        let vals: Arc<[f32]> = vals.into();
        let held = t.values.get_or_init(|| Arc::clone(&vals));
        if Arc::ptr_eq(held, &vals) {
            self.resident
                .fetch_add(4 * vals.len() as u64, Ordering::Relaxed);
        }
        Ok(Arc::clone(held))
    }

    /// Token `token`'s embedding row, read by `pread`; never resident.
    ///
    /// # Errors
    /// `Error::Format` for a token past the vocabulary; `Error::Io` when the
    /// read fails.
    pub fn embedding(&self, token: u32, out: &mut [f32]) -> Result<()> {
        let t = &self.token_embd;
        embedding_row(
            &self.files[t.shard],
            t.offset,
            t.ty,
            t.cols(),
            t.dims[1],
            token,
            out,
        )
    }
}

/// Token `token`'s row of a `[cols, n_vocab]` table at `offset` in `file`,
/// dequantised into `out[..cols]`, using caller-provided `raw` scratch of at
/// least `ty.row_bytes(cols)` bytes.
#[expect(clippy::too_many_arguments, reason = "internal embedding row reader")]
fn embedding_row_into(
    file: &File,
    offset: u64,
    ty: WType,
    cols: usize,
    n_vocab: u64,
    token: u32,
    raw: &mut [u8],
    out: &mut [f32],
) -> Result<()> {
    let tok = u64::from(token);
    if tok >= n_vocab {
        return Err(Error::Format(format!(
            "token {token} is outside the vocabulary"
        )));
    }
    let rb = ty.row_bytes(cols);
    let buf = &mut raw[..rb];
    pread_exact(file, buf, offset + tok * rb as u64)?;
    let dst = &mut out[..cols];
    match ty {
        // `bind` with `Kind::Dense` admits only these four types (the
        // shipped file's table is Q8_0), so MXFP4 cannot reach here.
        WType::Q8_0 => q8_0::dequant_row(buf, dst),
        WType::F16 => f16::dequant_row(buf, dst),
        WType::Bf16 => bf16::dequant_row(buf, dst),
        _ => qf32::dequant_row(buf, dst),
    }
    Ok(())
}

/// Token `token`'s row of a `[cols, n_vocab]` table at `offset` in `file`,
/// dequantised into `out[..cols]`.
fn embedding_row(
    file: &File,
    offset: u64,
    ty: WType,
    cols: usize,
    n_vocab: u64,
    token: u32,
    out: &mut [f32],
) -> Result<()> {
    let mut raw = vec![0u8; ty.row_bytes(cols)];
    embedding_row_into(file, offset, ty, cols, n_vocab, token, &mut raw, out)
}

/// `token_embd` read one row per token from its own file handle
/// ([`Model::embd_rows`]): what a backend that keeps the table host-side
/// holds instead of the 855 MB tensor.
#[derive(Debug)]
pub struct EmbdRows {
    file: File,
    offset: u64,
    ty: WType,
    cols: usize,
    n_vocab: u64,
}

impl EmbdRows {
    /// `n_embd`.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Encoded byte length of one row, for [`Self::row_with_scratch`].
    #[must_use]
    pub fn row_bytes(&self) -> usize {
        self.ty.row_bytes(self.cols)
    }

    /// Token `token`'s embedding into `out[..cols]`, as [`Model::embedding`].
    ///
    /// # Errors
    /// `Error::Format` for a token past the vocabulary; `Error::Io` when the
    /// read fails.
    pub fn row(&self, token: u32, out: &mut [f32]) -> Result<()> {
        embedding_row(
            &self.file,
            self.offset,
            self.ty,
            self.cols,
            self.n_vocab,
            token,
            out,
        )
    }

    /// Like [`Self::row`], reusing a caller-supplied `raw` scratch buffer of
    /// at least [`Self::row_bytes`] bytes to avoid per-token heap allocation.
    ///
    /// # Errors
    /// As [`Self::row`].
    pub fn row_with_scratch(&self, token: u32, raw: &mut [u8], out: &mut [f32]) -> Result<()> {
        embedding_row_into(
            &self.file,
            self.offset,
            self.ty,
            self.cols,
            self.n_vocab,
            token,
            raw,
            out,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testgguf::Builder;

    fn parse(b: Builder) -> Gguf {
        Gguf::parse(std::io::Cursor::new(b.build())).expect("parse")
    }

    #[test]
    fn bind_checks_shape_and_type_and_strips_trailing_ones() {
        let g = parse(
            Builder::new()
                .tensor("v", &[8, 1, 1, 1], 0, 0)
                .tensor("w", &[32, 2], 8, 64)
                .tensor("x", &[8], 12, 0),
        );
        let v = bind(&g, "v", &[8], Kind::Vector).expect("padded dims");
        assert_eq!(v.dims, [8]);
        let w = bind(&g, "w", &[32, 2], Kind::Dense).expect("q8_0");
        assert_eq!(w.byte_len(), 2 * 34);
        let e = bind(&g, "w", &[32, 3], Kind::Dense).expect_err("shape");
        assert!(e.to_string().contains('w'), "{e}");
        let e = bind(&g, "x", &[8], Kind::Dense).expect_err("type");
        assert!(e.to_string().contains('x'), "{e}");
        let e = bind(&g, "nope", &[8], Kind::Dense).expect_err("missing");
        assert!(e.to_string().contains("nope"), "{e}");
    }

    /// A 3-D MXFP4 tensor of 2 experts, each 3 rows of 32 values, bound from a
    /// real (synthetic) file: `expert` must slice by whole experts.
    #[test]
    fn expert_slices_by_whole_experts() {
        let header = Builder::new().tensor("e", &[32, 3, 2], 39, 0);
        let probe = parse(Builder::new().tensor("e", &[32, 3, 2], 39, 0));
        let mut bytes = header.build();
        let start = usize::try_from(probe.data_start).expect("data start");
        let row = WType::Mxfp4.row_bytes(32);
        assert_eq!(row, 17);
        bytes.resize(start, 0);
        // Byte i of the data is i + 1: expert 1 starts at byte 3 * 17.
        bytes.extend((0..2 * 3 * row).map(|i| u8::try_from(i + 1).expect("small")));
        let g = Gguf::parse(std::io::Cursor::new(bytes.clone())).expect("parse");
        let path =
            std::env::temp_dir().join(format!("nemochonk_expert_{}.gguf", std::process::id()));
        std::fs::write(&path, &bytes).expect("write");
        let t = bind(&g, "e", &[32, 3, 2], Kind::Expert).expect("bind");
        let model = Model {
            files: vec![File::open(&path).expect("open")],
            cfg: Config::from_gguf(&parse(super::super::config::tests::toy())).expect("cfg"),
            token_embd: bind(&g, "e", &[32, 3, 2], Kind::Expert).expect("bind"),
            output: bind(&g, "e", &[32, 3, 2], Kind::Expert).expect("bind"),
            output_norm: bind(&g, "e", &[32, 3, 2], Kind::Expert).expect("bind"),
            head_read: bind(&g, "e", &[32, 3, 2], Kind::Expert).expect("bind"),
            layers: Vec::new(),
            mtp: None,
            resident: AtomicU64::new(0),
        };
        let e1 = model.expert(&t, 1).expect("expert 1");
        std::fs::remove_file(&path).ok();
        assert_eq!(e1.start, WType::Mxfp4.row_bytes(32) * 3);
        assert_eq!((e1.rows, e1.cols), (3, 32));
        let first = u8::try_from(3 * row + 1).expect("small");
        assert_eq!(e1.data[e1.start], first);
        assert_eq!(e1.data[e1.start + row], first + 17);
    }

    /// `resident_bytes` is 0 at open and through `read_tensor_at` and
    /// `trunk_tensors`, then counts each lazy cache fill exactly once.
    #[test]
    fn resident_bytes_counts_the_lazy_caches() {
        let dims = super::super::toy::ToyDims::metal();
        let path =
            std::env::temp_dir().join(format!("nemochonk_resident_{}.gguf", std::process::id()));
        super::super::toy::write_with(&path, &dims).expect("write toy");
        let m = Model::open(&path).expect("open");
        std::fs::remove_file(&path).ok();
        assert_eq!(m.resident_bytes(), 0);
        let all = m.trunk_tensors();
        assert!(all.iter().all(|t| t.name != "token_embd.weight"));
        assert_eq!(all.last().map(|t| t.name.as_str()), Some("output.weight"));
        let mut head = vec![0u8; 34];
        m.read_tensor_at(m.output(), &mut head, 0).expect("read");
        let e = m
            .read_tensor_at(m.output(), &mut head, m.output().byte_len() - 1)
            .expect_err("past the end");
        assert!(e.to_string().contains("output.weight"), "{e}");
        assert_eq!(m.resident_bytes(), 0);
        m.rows(m.output()).expect("rows");
        m.rows(m.output()).expect("rows again");
        assert_eq!(m.resident_bytes(), m.output().byte_len());
        let norm = m.output_norm();
        m.f32s(norm).expect("f32s");
        let n = norm.n_elems() as u64;
        assert_eq!(
            m.resident_bytes(),
            m.output().byte_len() + norm.byte_len() + 4 * n
        );
    }

    /// The METAL toy keeps the hyper-connection mixes and `indexer.proj` in
    /// BF16 as shipped, and the CPU reads them.
    #[test]
    fn the_metal_toy_has_the_shipped_bf16_tensors() {
        let dims = super::super::toy::ToyDims::metal();
        let path = std::env::temp_dir().join(format!("nemochonk_bf16_{}.gguf", std::process::id()));
        super::super::toy::write_with(&path, &dims).expect("write toy");
        let m = Model::open(&path).expect("open");
        std::fs::remove_file(&path).ok();
        let l = m.layer(2);
        let MixerW::Attn(a) = &l.mixer else {
            panic!("block 2 is attention")
        };
        assert_eq!(a.idx_proj.ty, WType::Bf16);
        assert_eq!(l.attn_write.mix.ty, WType::Bf16);
        assert_eq!(l.ffn_write.as_ref().expect("ffn").mix.ty, WType::Bf16);
        assert_eq!(l.attn_write.write.ty, WType::F32);
        let mix = m.f32s(&l.attn_write.mix).expect("f32s");
        assert!(mix.iter().all(|v| v.is_finite()) && (mix[0] - 1.0).abs() < 0.1);
    }

    #[test]
    fn block_quantised_rows_must_be_whole_blocks() {
        let g = parse(
            Builder::new()
                .tensor("q", &[3, 3], 8, 0)
                .tensor("m", &[3, 3], 1, 0),
        );
        let e = bind(&g, "q", &[3, 3], Kind::Dense).expect_err("partial block");
        assert!(e.to_string().contains("multiple"), "{e}");
        bind(&g, "m", &[3, 3], Kind::Vector).expect("f16 rows have no blocks");
    }
}
