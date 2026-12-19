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
    fn cols(&self) -> usize {
        to_usize(self.dims[0])
    }

    fn rows(&self) -> usize {
        to_usize(self.dims[1..].iter().product())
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

fn bind_attn(g: &Gguf, il: usize, c: &Config) -> Result<AttnW> {
    let t = |n: &str, dims: &[usize], k: Kind| bind(g, &format!("blk.{il}.{n}"), dims, k);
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
        let (g, shard_paths) = Gguf::open_all(path)?;
        let files = shard_paths
            .iter()
            .map(File::open)
            .collect::<std::io::Result<Vec<_>>>()?;
        Self::bind_all(&g, files)
    }

    fn bind_all(g: &Gguf, files: Vec<File>) -> Result<Self> {
        let cfg = Config::from_gguf(g)?;
        let layers = (0..cfg.n_layer)
            .map(|il| bind_layer(g, il, &cfg))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            token_embd: bind(
                g,
                "token_embd.weight",
                &[cfg.n_embd, cfg.n_vocab],
                Kind::Dense,
            )?,
            output: bind(g, "output.weight", &[cfg.n_embd, cfg.n_vocab], Kind::Dense)?,
            output_norm: bind(g, "output_norm.weight", &[cfg.n_embd], Kind::Vector)?,
            head_read: bind(g, "hc_head_read.weight", &[cfg.n_stream], Kind::Vector)?,
            layers,
            files,
            cfg,
        })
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

    fn resident(&self, t: &Tensor) -> Result<Arc<[u8]>> {
        if let Some(d) = t.data.get() {
            return Ok(Arc::clone(d));
        }
        let mut buf = vec![0u8; to_usize(t.bytes)];
        pread_exact(&self.files[t.shard], &mut buf, t.offset)?;
        let d: Arc<[u8]> = buf.into();
        Ok(Arc::clone(t.data.get_or_init(|| d)))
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
        Ok(Arc::clone(t.values.get_or_init(|| vals)))
    }

    /// Token `token`'s embedding row, read by `pread`; never resident.
    ///
    /// # Errors
    /// `Error::Format` for a token past the vocabulary; `Error::Io` when the
    /// read fails.
    pub fn embedding(&self, token: u32, out: &mut [f32]) -> Result<()> {
        let t = &self.token_embd;
        let tok = u64::from(token);
        if tok >= t.dims[1] {
            return Err(Error::Format(format!(
                "token {token} is outside the vocabulary"
            )));
        }
        let rb = t.ty.row_bytes(t.cols());
        let mut buf = vec![0u8; rb];
        pread_exact(&self.files[t.shard], &mut buf, t.offset + tok * rb as u64)?;
        let dst = &mut out[..t.cols()];
        match t.ty {
            // `bind` with `Kind::Dense` admits only these four types (the
            // shipped file's table is Q8_0), so MXFP4 cannot reach here.
            WType::Q8_0 => q8_0::dequant_row(&buf, dst),
            WType::F16 => f16::dequant_row(&buf, dst),
            WType::Bf16 => bf16::dequant_row(&buf, dst),
            _ => qf32::dequant_row(&buf, dst),
        }
        Ok(())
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
        };
        let e1 = model.expert(&t, 1).expect("expert 1");
        std::fs::remove_file(&path).ok();
        assert_eq!(e1.start, WType::Mxfp4.row_bytes(32) * 3);
        assert_eq!((e1.rows, e1.cols), (3, 32));
        let first = u8::try_from(3 * row + 1).expect("small");
        assert_eq!(e1.data[e1.start], first);
        assert_eq!(e1.data[e1.start + row], first + 17);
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
