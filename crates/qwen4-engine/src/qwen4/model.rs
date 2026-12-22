// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! A Qwen4 checkpoint's tensors, bound by role as `weights_bind_qwen4_layer`
//! (ds4.c ~7989) binds them, checked for type and shape, and loaded lazily.
//!
//! Only the header is read at open. A tensor's bytes are read with one
//! `pread` the first time it is used and then stay resident; the routed
//! experts load one expert slice at a time, so the first token does not read
//! every expert. `token_embd` is never resident: [`Model::embedding`] reads
//! one row per call. The 38 GiB n-gram table is never resident either:
//! [`Model::ngram_rows`] reads 128-value BF16 rows by `pread`, as
//! `qwen4_ngram_read` does. When `qwen4exp.nextn_predict_layers == 1`,
//! the MTP block (`blk.40.*`) is bound into [`MtpLayerWeights`].

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use crate::error::{Error, Result};
use crate::gguf::{Gguf, TensorInfo};
use crate::quant::{bf16, f16, f32 as qf32, iq4_nl, mxfp4, q4_k, q5_0, q6_k, q8_0};
use crate::qwen4::Config;

/// The weight formats Qwen4 checkpoints use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WType {
    F32,
    F16,
    Bf16,
    Q5_0,
    Q8_0,
    Q4K,
    Q6K,
    Iq4Nl,
    Mxfp4,
}

impl WType {
    /// GGUF type ids 0, 1, 6, 8, 12, 14, 20, 30 and 39 (`MXFP4`); anything else is `None`.
    #[must_use]
    pub fn from_ggml(t: u32) -> Option<Self> {
        match t {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            6 => Some(Self::Q5_0),
            30 => Some(Self::Bf16),
            8 => Some(Self::Q8_0),
            12 => Some(Self::Q4K),
            14 => Some(Self::Q6K),
            20 => Some(Self::Iq4Nl),
            39 => Some(Self::Mxfp4),
            _ => None,
        }
    }

    /// Bytes of one row of `n` values.
    #[must_use]
    pub fn row_bytes(self, n: usize) -> usize {
        match self {
            Self::F32 => 4 * n,
            Self::F16 | Self::Bf16 => 2 * n,
            Self::Q5_0 => q5_0::row_bytes(n),
            Self::Q8_0 => q8_0::row_bytes(n),
            Self::Q4K => q4_k::row_bytes(n),
            Self::Q6K => q6_k::row_bytes(n),
            Self::Iq4Nl => iq4_nl::row_bytes(n),
            Self::Mxfp4 => mxfp4::row_bytes(n),
        }
    }

    /// GGUF/GGML type id (`0` F32, `1` F16, `6` `Q5_0`, `8` `Q8_0`, `12` `Q4_K`, `14` `Q6_K`, `20` `IQ4_NL`, `30` BF16, `39` MXFP4).
    #[must_use]
    pub const fn ggml_type(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q5_0 => 6,
            Self::Q8_0 => 8,
            Self::Q4K => 12,
            Self::Q6K => 14,
            Self::Iq4Nl => 20,
            Self::Bf16 => 30,
            Self::Mxfp4 => 39,
        }
    }
}

/// A GGUF type id's name, for messages.
fn ggml_name(t: u32) -> String {
    match t {
        0 => "F32".into(),
        1 => "F16".into(),
        2 => "Q4_0".into(),
        6 => "Q5_0".into(),
        8 => "Q8_0".into(),
        10 => "Q2_K".into(),
        12 => "Q4_K".into(),
        14 => "Q6_K".into(),
        16 => "IQ2_XXS".into(),
        20 => "IQ4_NL".into(),
        30 => "BF16".into(),
        39 => "MXFP4".into(),
        _ => format!("type {t}"),
    }
}

/// A tensor's location; its bytes load on first use and stay resident.
#[derive(Debug)]
pub struct TensorRef {
    pub name: String,
    pub ty: WType,
    pub dims: Vec<u64>,
    /// Shard file index inside [`Model::files`].
    shard: usize,
    /// Absolute file offset of the first byte within shard `shard`.
    offset: u64,
    bytes: u64,
    data: OnceLock<Arc<[u8]>>,
    /// The values of an F32/F16/BF16 tensor, for [`Model::f32s`].
    values: OnceLock<Arc<[f32]>>,
}

impl TensorRef {
    /// Values per row (`dims[0]`).
    #[must_use]
    pub(crate) fn cols(&self) -> usize {
        to_usize(self.dims[0])
    }

    /// Rows: the product of the dimensions after the first.
    #[must_use]
    pub(crate) fn rows(&self) -> usize {
        to_usize(self.dims[1..].iter().product())
    }

    /// Shard file index (`0` for single-file GGUFs).
    #[must_use]
    pub fn shard(&self) -> usize {
        self.shard
    }

    /// Absolute byte offset of the first byte in the shard file.
    #[must_use]
    pub fn file_offset(&self) -> u64 {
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

/// Rows of a weight matrix, shareable across threads.
#[derive(Debug, Clone)]
pub struct WeightRows {
    pub data: Arc<[u8]>,
    /// Byte offset of row 0 in `data`.
    pub start: usize,
    pub ty: WType,
    pub cols: usize,
    pub rows: usize,
}

impl WeightRows {
    /// The bytes of row `r`.
    ///
    /// # Panics
    /// If `r` is out of range.
    #[must_use]
    pub fn row(&self, r: usize) -> &[u8] {
        assert!(r < self.rows, "row {r} of {}", self.rows);
        let rb = self.ty.row_bytes(self.cols);
        let o = self.start + r * rb;
        &self.data[o..o + rb]
    }

    /// `(float) sum_i (double)w_i * (double)x_i` over row `r`, as
    /// `qwen4_ref_matvec_rows` computes it. `x` has `cols` values.
    #[must_use]
    pub fn dot(&self, r: usize, x: &[f32]) -> f32 {
        let row = self.row(r);
        match self.ty {
            WType::F32 => qf32::dot_f64(row, x),
            WType::F16 => f16::dot_f64(row, x),
            WType::Bf16 => bf16::dot_f64(row, x),
            WType::Q5_0 => q5_0::dot_f64(row, x),
            WType::Q8_0 => q8_0::dot_f64(row, x),
            WType::Q4K => q4_k::dot_f64(row, x),
            WType::Q6K => q6_k::dot_f64(row, x),
            WType::Iq4Nl => iq4_nl::dot_f64(row, x),
            WType::Mxfp4 => mxfp4::dot_f64(row, x),
        }
    }

    /// Dequantizes row `r` into `out` (`cols` values), as `qwen4_ref_row`.
    pub fn dequant(&self, r: usize, out: &mut [f32]) {
        let row = self.row(r);
        match self.ty {
            WType::F32 => qf32::dequant_row(row, out),
            WType::F16 => f16::dequant_row(row, out),
            WType::Bf16 => bf16::dequant_row(row, out),
            WType::Q5_0 => q5_0::dequant_row(row, out),
            WType::Q8_0 => q8_0::dequant_row(row, out),
            WType::Q4K => q4_k::dequant_row(row, out),
            WType::Q6K => q6_k::dequant_row(row, out),
            WType::Iq4Nl => iq4_nl::dequant_row(row, out),
            WType::Mxfp4 => mxfp4::dequant_row(row, out),
        }
    }
}

/// One hyper-connection mix (`hc_attn_*`, `hc_ffn_*`, or `output_hc_*`
/// with no inject).
#[derive(Debug)]
pub struct HcWeights {
    pub norm: TensorRef,
    pub down: TensorRef,
    pub up: TensorRef,
    pub inject: Option<TensorRef>,
}

/// A Gated `DeltaNet` layer.
#[derive(Debug)]
pub struct GdnWeights {
    pub qkv: TensorRef,
    pub gate: TensorRef,
    pub alpha: TensorRef,
    pub beta: TensorRef,
    pub conv: TensorRef,
    pub a: TensorRef,
    pub dt_bias: TensorRef,
    pub norm: TensorRef,
    pub out: TensorRef,
}

/// A gated attention layer and its QSA indexer.
#[derive(Debug)]
pub struct AttnWeights {
    pub q: TensorRef,
    pub k: TensorRef,
    pub v: TensorRef,
    pub q_norm: TensorRef,
    pub k_norm: TensorRef,
    pub output: TensorRef,
    pub idx_q: TensorRef,
    pub idx_k: TensorRef,
    pub idx_q_norm: TensorRef,
    pub idx_k_norm: TensorRef,
}

/// The hashed n-gram PLE block (one trunk layer).
#[derive(Debug)]
pub struct PleWeights {
    pub key: TensorRef,
    pub value: TensorRef,
    pub norm_key: TensorRef,
    pub norm_query: TensorRef,
    pub norm_conv: TensorRef,
    pub conv: TensorRef,
}

/// A routed-expert tensor `[in, out, n_expert]`, loaded one expert at a time.
#[derive(Debug)]
pub struct Experts {
    pub tensor: TensorRef,
    slices: Vec<OnceLock<Arc<[u8]>>>,
}

impl Experts {
    fn new(tensor: TensorRef) -> Self {
        let n = to_usize(tensor.dims[2]);
        Self {
            tensor,
            slices: (0..n).map(|_| OnceLock::new()).collect(),
        }
    }

    /// Bytes of one expert's slice.
    fn slice_bytes(&self) -> u64 {
        self.tensor.bytes / self.slices.len() as u64
    }
}

/// The `MoE` half of a layer.
#[derive(Debug)]
pub struct FfnWeights {
    pub router: TensorRef,
    pub shexp_gate_inp: TensorRef,
    pub gate_shexp: TensorRef,
    pub up_shexp: TensorRef,
    pub down_shexp: TensorRef,
    pub gate_exps: Experts,
    pub up_exps: Experts,
    pub down_exps: Experts,
}

/// A layer's token mixer.
#[derive(Debug)]
pub enum Mixer {
    Gdn(GdnWeights),
    Attn(AttnWeights),
}

/// One trunk layer.
#[derive(Debug)]
pub struct Layer {
    pub hc_attn: HcWeights,
    pub hc_ffn: HcWeights,
    pub mixer: Mixer,
    pub ple: Option<PleWeights>,
    pub ffn: FfnWeights,
}

/// The layer-40 MTP predictor block (`blk.40.*` and `blk.40.nextn.*`).
#[derive(Debug)]
pub struct MtpLayerWeights {
    pub layer: Layer,
    pub eh_proj: TensorRef,
    pub enorm: TensorRef,
    pub hnorm: TensorRef,
    pub hc_head: HcWeights,
}

/// An open Qwen4 checkpoint (single file, multi-shard split, and optional MTP sidecar).
#[derive(Debug)]
pub struct Model {
    path: PathBuf,
    files: Vec<File>,
    cfg: Config,
    token_embd: TensorRef,
    output: TensorRef,
    output_hc: HcWeights,
    layers: Vec<Layer>,
    mtp: Option<MtpLayerWeights>,
    ngram: TensorRef,
    resident: AtomicU64,
}

#[cfg(test)]
const FUSED: [&str; 4] = [
    "hc_attn_down_inject.weight",
    "hc_ffn_down_inject.weight",
    "attn_qkv_gate.weight",
    "ssm_beta_alpha.weight",
];

#[cfg(test)]
fn is_fused(name: &str) -> bool {
    FUSED.iter().any(|s| name.ends_with(s))
}

#[cfg(test)]
type Expect = (String, WType, Vec<u64>);

fn u(v: usize) -> u64 {
    v as u64
}

/// The bound tensors of trunk layer `il` (name, type, dims), in binding
/// order; `experts` is the routed experts' type.
#[cfg(test)]
fn expected(il: usize, cfg: &Config, experts: WType) -> Vec<Expect> {
    let e = u(cfg.n_embd);
    let hc = u(cfg.hc_dim());
    let lr = u(cfg.hc_lowrank);
    let n_hc = u(cfg.n_hc);
    let mut v: Vec<Expect> = Vec::new();
    let mut put = |suffix: &str, ty: WType, dims: &[u64]| {
        v.push((format!("blk.{il}.{suffix}"), ty, dims.to_vec()));
    };
    for which in ["attn", "ffn"] {
        put(&format!("hc_{which}_norm.weight"), WType::F32, &[hc]);
        put(&format!("hc_{which}_down.weight"), WType::F16, &[hc, lr]);
        put(&format!("hc_{which}_up.weight"), WType::F16, &[lr, hc]);
        put(
            &format!("hc_{which}_inject.weight"),
            WType::F16,
            &[hc, n_hc],
        );
    }
    if cfg.is_linear(il) {
        let hv = u(cfg.lin_v_heads);
        let vd = hv * u(cfg.lin_head_dim);
        put("attn_qkv.weight", WType::Q8_0, &[e, u(cfg.lin_conv_dim())]);
        put("attn_gate.weight", WType::Q8_0, &[e, vd]);
        put("ssm_alpha.weight", WType::Q8_0, &[e, hv]);
        put("ssm_beta.weight", WType::Q8_0, &[e, hv]);
        put(
            "ssm_conv1d.weight",
            WType::F32,
            &[u(cfg.lin_conv), u(cfg.lin_conv_dim())],
        );
        put("ssm_a", WType::F32, &[hv]);
        put("ssm_dt.bias", WType::F32, &[hv]);
        put("ssm_norm.weight", WType::F32, &[u(cfg.lin_head_dim)]);
        put("ssm_out.weight", WType::Q8_0, &[vd, e]);
    } else {
        let d = u(cfg.head_dim);
        let q = u(cfg.n_head) * d;
        let kv = u(cfg.n_head_kv) * d;
        let di = u(cfg.idx_head_dim);
        put("attn_q.weight", WType::Q8_0, &[e, 2 * q]);
        put("attn_k.weight", WType::Q8_0, &[e, kv]);
        put("attn_v.weight", WType::Q8_0, &[e, kv]);
        put("attn_q_norm.weight", WType::F32, &[d]);
        put("attn_k_norm.weight", WType::F32, &[d]);
        put("attn_output.weight", WType::Q8_0, &[q, e]);
        put(
            "indexer.q_proj.weight",
            WType::Bf16,
            &[e, u(cfg.idx_heads) * di],
        );
        put("indexer.k_proj.weight", WType::Bf16, &[e, di]);
        put("indexer.q_norm.weight", WType::F32, &[di]);
        put("indexer.k_norm.weight", WType::F32, &[di]);
    }
    if il == cfg.ple_layer {
        let emb = u(cfg.ple_heads() * cfg.ple_head_dim);
        put("ple_key.weight", WType::Q8_0, &[emb, hc]);
        put("ple_value.weight", WType::Q8_0, &[emb, e]);
        put("ple_norm_key.weight", WType::F32, &[hc]);
        put("ple_norm_query.weight", WType::F32, &[hc]);
        put("ple_norm_conv.weight", WType::F32, &[hc]);
        put("ple_conv1d.weight", WType::F32, &[u(cfg.ple_conv), hc]);
    }
    let ne = u(cfg.n_expert);
    let ff = u(cfg.n_ff_exp);
    put("ffn_gate_inp.weight", WType::F32, &[e, ne]);
    put("ffn_gate_inp_shexp.weight", WType::F32, &[e, 1]);
    put("ffn_gate_shexp.weight", WType::Q8_0, &[e, ff]);
    put("ffn_up_shexp.weight", WType::Q8_0, &[e, ff]);
    put("ffn_down_shexp.weight", WType::Q8_0, &[ff, e]);
    put("ffn_gate_exps.weight", experts, &[e, ff, ne]);
    put("ffn_up_exps.weight", experts, &[e, ff, ne]);
    put("ffn_down_exps.weight", experts, &[ff, e, ne]);
    v
}

/// The 6 MTP-specific `nextn.*` tensors on layer `il` (`cfg.n_trunk()`).
#[cfg(test)]
fn expected_mtp_extra(il: usize, cfg: &Config) -> Vec<Expect> {
    let e = u(cfg.n_embd);
    let hc = u(cfg.hc_dim());
    let lr = u(cfg.hc_lowrank);
    vec![
        (
            format!("blk.{il}.nextn.eh_proj.weight"),
            WType::Q8_0,
            vec![2 * e, e],
        ),
        (format!("blk.{il}.nextn.enorm.weight"), WType::F32, vec![e]),
        (format!("blk.{il}.nextn.hnorm.weight"), WType::F32, vec![hc]),
        (
            format!("blk.{il}.nextn.hc_head_norm.weight"),
            WType::F32,
            vec![hc],
        ),
        (
            format!("blk.{il}.nextn.hc_head_down.weight"),
            WType::F16,
            vec![hc, lr],
        ),
        (
            format!("blk.{il}.nextn.hc_head_up.weight"),
            WType::F16,
            vec![lr, hc],
        ),
    ]
}

/// The global tensors other than the n-gram table.
#[cfg(test)]
fn expected_globals(cfg: &Config) -> Vec<Expect> {
    let e = u(cfg.n_embd);
    let hc = u(cfg.hc_dim());
    let lr = u(cfg.hc_lowrank);
    let nv = u(cfg.n_vocab);
    vec![
        ("token_embd.weight".into(), WType::Q8_0, vec![e, nv]),
        ("output.weight".into(), WType::Q8_0, vec![e, nv]),
        ("output_hc_norm.weight".into(), WType::F32, vec![hc]),
        ("output_hc_down.weight".into(), WType::F16, vec![hc, lr]),
        ("output_hc_up.weight".into(), WType::F16, vec![lr, hc]),
    ]
}

/// Allowed types for hyper-connection projection matrices (`F16` in the
/// oracle; `BF16`, `Q8_0`, `Q4_K`, or `Q6_K` in `llama.cpp` / `ggml-org` /
/// Unsloth / `Q4_K_M` GGUFs).
const HC_TYPES: &[WType] = &[
    WType::F16,
    WType::Bf16,
    WType::Q8_0,
    WType::Q6K,
    WType::Q4K,
    WType::F32,
];

/// Allowed types for dense linear projections (`Q8_0` in the oracle; `BF16`,
/// `F16`, `Q4_K`, or `Q6_K` in standard `llama.cpp` GGUFs).
const DENSE_TYPES: &[WType] = &[
    WType::Q8_0,
    WType::Q6K,
    WType::Q4K,
    WType::Bf16,
    WType::F16,
    WType::F32,
];

/// Allowed types for routed `MoE` expert tensors (`Q4_K`, `Q6_K`, or `Q8_0`;
/// may vary per tensor/layer in mixed `Q4_K_M` checkpoints).
const EXPERT_TYPES: &[WType] = &[WType::Q4K, WType::Q6K, WType::Q8_0];

/// Allowed types for 1-D convolution weights (`F32` in the oracle; `BF16` in
/// `ggml-org` and `F16` in Unsloth on `ple_conv1d.weight`).
const CONV_TYPES: &[WType] = &[WType::F32, WType::Bf16, WType::F16];

/// Builds a `TensorRef` for `name` from `g`, checking type in `allowed` and
/// exact `dims` (or, when `allow_1d` is true and `dims == [n, 1]`, accepting
/// `[n]` and normalizing its stored shape to `[n, 1]`).
fn bind_one(
    g: &Gguf,
    shard_base: usize,
    name: &str,
    allowed: &[WType],
    dims: &[u64],
    allow_1d: bool,
) -> Result<TensorRef> {
    let t: &TensorInfo = g
        .tensor(name)
        .ok_or_else(|| Error::Format(format!("missing tensor {name}")))?;
    let ty = WType::from_ggml(t.ggml_type).filter(|ty| allowed.contains(ty));
    let dims_ok =
        t.dims == dims || (allow_1d && dims.len() == 2 && dims[1] == 1 && t.dims == [dims[0]]);
    let Some(ty) = ty else {
        return Err(Error::Format(format!(
            "tensor {name} has type {} dims {:?}, expected one of {allowed:?} {dims:?}",
            ggml_name(t.ggml_type),
            t.dims
        )));
    };
    if !dims_ok {
        return Err(Error::Format(format!(
            "tensor {name} has type {} dims {:?}, expected {ty:?} {dims:?}",
            ggml_name(t.ggml_type),
            t.dims
        )));
    }
    let cols = to_usize(dims[0]);
    let rows: u64 = dims[1..].iter().product();
    let bytes = u(ty.row_bytes(cols)) * rows;
    Ok(TensorRef {
        name: name.to_owned(),
        ty,
        dims: dims.to_vec(),
        shard: shard_base + t.shard,
        offset: g.tensor_abs_offset(t),
        bytes,
        data: OnceLock::new(),
        values: OnceLock::new(),
    })
}

/// Binds a pair of matrices that may be stored either separately
/// (`first_name`, `second_name`) or row-concatenated in `fused_name`
/// (`[cols, first_rows + second_rows]`, with `first_name` occupying rows
/// `0..first_rows` and `second_name` occupying `first_rows..`).
#[expect(
    clippy::too_many_arguments,
    reason = "describes both unfused and fused tensor names and row splits"
)]
fn bind_pair(
    g: &Gguf,
    shard_base: usize,
    first_name: &str,
    second_name: &str,
    fused_name: &str,
    allowed: &[WType],
    cols: u64,
    first_rows: u64,
    second_rows: u64,
) -> Result<(TensorRef, TensorRef)> {
    if let Some(t) = g.tensor(fused_name) {
        let Some(ty) = WType::from_ggml(t.ggml_type).filter(|ty| allowed.contains(ty)) else {
            return Err(Error::Format(format!(
                "tensor {fused_name} has type {}, expected one of {allowed:?}",
                ggml_name(t.ggml_type),
            )));
        };
        let want = [cols, first_rows + second_rows];
        if t.dims != want {
            return Err(Error::Format(format!(
                "tensor {fused_name} has dims {:?}, expected {want:?}",
                t.dims
            )));
        }
        let rb = u(ty.row_bytes(to_usize(cols)));
        let base_off = g.tensor_abs_offset(t);
        let shard = shard_base + t.shard;
        let first_bytes = rb * first_rows;
        let second_bytes = rb * second_rows;
        let a = TensorRef {
            name: first_name.to_owned(),
            ty,
            dims: vec![cols, first_rows],
            shard,
            offset: base_off,
            bytes: first_bytes,
            data: OnceLock::new(),
            values: OnceLock::new(),
        };
        let b = TensorRef {
            name: second_name.to_owned(),
            ty,
            dims: vec![cols, second_rows],
            shard,
            offset: base_off + first_bytes,
            bytes: second_bytes,
            data: OnceLock::new(),
            values: OnceLock::new(),
        };
        return Ok((a, b));
    }
    let a = bind_one(
        g,
        shard_base,
        first_name,
        allowed,
        &[cols, first_rows],
        false,
    )?;
    let b = bind_one(
        g,
        shard_base,
        second_name,
        allowed,
        &[cols, second_rows],
        false,
    )?;
    Ok((a, b))
}

impl Model {
    /// Reads the header (and any sibling split shards), validates the shape
    /// (`Config::from_gguf`), and binds every trunk tensor (plus in-file MTP
    /// if present). Nothing but the header is read.
    ///
    /// # Errors
    /// `Error::Io` when a file cannot be read; `Error::Format` for a
    /// missing tensor, a wrong type or shape, or a short n-gram table;
    /// `Error::Unsupported` for mixed or unsupported expert types.
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_with_mtp(path, None)
    }

    /// Like [`Model::open`], optionally attaching a standalone MTP sidecar
    /// GGUF (e.g. `ggml-org`'s `mtp-Qwen4-35B-A3B-Q8_0.gguf`) when the trunk
    /// checkpoint has no in-file MTP block (`n_nextn == 0`).
    ///
    /// # Errors
    /// As [`Model::open`], or if the MTP sidecar is invalid or incompatible.
    pub fn open_with_mtp(path: &Path, mtp_path: Option<&Path>) -> Result<Self> {
        let (g, shard_paths) = Gguf::open_all(path)?;
        let mut files = Vec::with_capacity(shard_paths.len() + usize::from(mtp_path.is_some()));
        for p in &shard_paths {
            files.push(File::open(p)?);
        }
        let mut cfg = Config::from_gguf(&g)?;
        validate_experts(&g, 0..cfg.n_trunk())?;
        let mut layers = Vec::with_capacity(cfg.n_trunk());
        for il in 0..cfg.n_trunk() {
            layers.push(bind_layer(&g, 0, &cfg, il)?);
        }
        let mtp = if cfg.n_nextn == 1 {
            let il = cfg.n_trunk();
            validate_experts(&g, il..=il)?;
            Some(bind_mtp(&g, 0, &cfg, il)?)
        } else if let Some(mp) = mtp_path {
            let mg = Gguf::open(mp)?;
            validate_mtp_sidecar(&mg, &cfg)?;
            let mtp_shard = files.len();
            files.push(File::open(mp)?);
            let il = cfg.n_trunk();
            cfg.n_nextn = 1;
            cfg.n_layer = il + 1;
            validate_experts(&mg, il..=il)?;
            Some(bind_mtp(&mg, mtp_shard, &cfg, il)?)
        } else {
            None
        };
        let e = u(cfg.n_embd);
        let hc = u(cfg.hc_dim());
        let lr = u(cfg.hc_lowrank);
        let nv = u(cfg.n_vocab);
        let token_embd = bind_one(&g, 0, "token_embd.weight", DENSE_TYPES, &[e, nv], false)?;
        let output = bind_one(&g, 0, "output.weight", DENSE_TYPES, &[e, nv], false)?;
        let output_hc = HcWeights {
            norm: bind_one(&g, 0, "output_hc_norm.weight", &[WType::F32], &[hc], false)?,
            down: bind_one(&g, 0, "output_hc_down.weight", HC_TYPES, &[hc, lr], false)?,
            up: bind_one(&g, 0, "output_hc_up.weight", HC_TYPES, &[lr, hc], false)?,
            inject: None,
        };
        let ngram = bind_ngram(&g, 0, &cfg)?;
        Ok(Self {
            path: path.to_path_buf(),
            files,
            cfg,
            token_embd,
            output,
            output_hc,
            layers,
            mtp,
            ngram,
            resident: AtomicU64::new(0),
        })
    }

    #[must_use]
    pub fn config(&self) -> &Config {
        &self.cfg
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Trunk layer `il` (`0..n_trunk`).
    #[must_use]
    pub fn layer(&self, il: usize) -> &Layer {
        &self.layers[il]
    }

    /// The bound MTP predictor block (`blk.40.*`), when present.
    #[must_use]
    pub fn mtp(&self) -> Option<&MtpLayerWeights> {
        self.mtp.as_ref()
    }

    /// Whether the checkpoint carries an MTP predictor block (`blk.40.*`).
    #[must_use]
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// The output head (`output.weight`).
    #[must_use]
    pub fn output(&self) -> &TensorRef {
        &self.output
    }

    /// The output hyper-connection mix (no inject).
    #[must_use]
    pub fn output_hc(&self) -> &HcWeights {
        &self.output_hc
    }

    /// `n` bytes at absolute offset `offset` in shard `shard`, counted as resident.
    fn load(&self, shard: usize, offset: u64, n: u64) -> Result<Arc<[u8]>> {
        let mut buf = vec![0u8; to_usize(n)];
        pread_exact(&self.files[shard], &mut buf, offset)?;
        Ok(buf.into())
    }

    /// Reads `buf.len()` raw bytes at absolute file offset `offset` in shard
    /// `shard` without caching them in host RAM (used by Metal weight loading).
    ///
    /// # Errors
    /// `Error::Io` when the read fails.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn read_exact_at(&self, shard: usize, buf: &mut [u8], offset: u64) -> Result<()> {
        pread_exact(&self.files[shard], buf, offset)?;
        Ok(())
    }

    /// Fills `lock` once with `n` bytes at `offset` in `shard`; a racing
    /// loser's read is dropped uncounted.
    fn resident(
        &self,
        lock: &OnceLock<Arc<[u8]>>,
        shard: usize,
        offset: u64,
        n: u64,
    ) -> Result<Arc<[u8]>> {
        if let Some(d) = lock.get() {
            return Ok(Arc::clone(d));
        }
        let d = self.load(shard, offset, n)?;
        if lock.set(Arc::clone(&d)).is_ok() {
            self.resident.fetch_add(n, Ordering::Relaxed);
            return Ok(d);
        }
        Ok(Arc::clone(lock.get().expect("set by the winner")))
    }

    /// The whole of a 2-D (or 1-D) tensor as rows, loaded on first use.
    ///
    /// # Errors
    /// `Error::Io` when the read fails.
    pub fn rows(&self, t: &TensorRef) -> Result<WeightRows> {
        let data = self.resident(&t.data, t.shard, t.offset, t.bytes)?;
        Ok(WeightRows {
            data,
            start: 0,
            ty: t.ty,
            cols: t.cols(),
            rows: t.rows(),
        })
    }

    /// The `[in, out]` rows of expert `e`, its slice loaded on first use.
    ///
    /// # Errors
    /// `Error::Io` when the read fails.
    ///
    /// # Panics
    /// If `e` is not an expert index.
    pub fn expert_rows(&self, x: &Experts, e: usize) -> Result<WeightRows> {
        let sb = x.slice_bytes();
        let off = x.tensor.offset + u(e) * sb;
        let data = self.resident(&x.slices[e], x.tensor.shard, off, sb)?;
        Ok(WeightRows {
            data,
            start: 0,
            ty: x.tensor.ty,
            cols: to_usize(x.tensor.dims[0]),
            rows: to_usize(x.tensor.dims[1]),
        })
    }

    /// The values of an F32/F16/BF16 tensor (norms, conv kernels, router,
    /// biases), loaded on first use and dequantized to `f32`.
    ///
    /// # Errors
    /// `Error::Io` when the read fails; `Error::Format` if `t` is not F32/F16/BF16.
    ///
    /// # Panics
    /// Never: a lost race finds the winner's values set.
    pub fn f32s(&self, t: &TensorRef) -> Result<Arc<[f32]>> {
        if !matches!(t.ty, WType::F32 | WType::F16 | WType::Bf16) {
            return Err(Error::Format(format!(
                "tensor {} has type {:?}, expected F32/F16/BF16",
                t.name, t.ty
            )));
        }
        if let Some(v) = t.values.get() {
            return Ok(Arc::clone(v));
        }
        let raw = self.load(t.shard, t.offset, t.bytes)?;
        let n_elems: usize = t.dims.iter().map(|&d| to_usize(d)).product();
        let mut vals = vec![0.0f32; n_elems];
        match t.ty {
            WType::F32 => qf32::dequant_row(&raw, &mut vals),
            WType::F16 => f16::dequant_row(&raw, &mut vals),
            WType::Bf16 => bf16::dequant_row(&raw, &mut vals),
            _ => unreachable!(),
        }
        let vals: Arc<[f32]> = vals.into();
        if t.values.set(Arc::clone(&vals)).is_ok() {
            self.resident.fetch_add(t.bytes, Ordering::Relaxed);
            return Ok(vals);
        }
        Ok(Arc::clone(t.values.get().expect("set by the winner")))
    }

    /// Token `token`'s embedding row (`n_embd` values), read by `pread` and
    /// dequantized as `qwen4_ref_row` does; never resident.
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
        let rb = u(t.ty.row_bytes(t.cols()));
        let mut buf = vec![0u8; to_usize(rb)];
        pread_exact(&self.files[t.shard], &mut buf, t.offset + tok * rb)?;
        let dst = &mut out[..t.cols()];
        match t.ty {
            WType::Q8_0 => q8_0::dequant_row(&buf, dst),
            WType::Q6K => q6_k::dequant_row(&buf, dst),
            WType::Q4K => q4_k::dequant_row(&buf, dst),
            WType::Q5_0 => q5_0::dequant_row(&buf, dst),
            WType::Iq4Nl => iq4_nl::dequant_row(&buf, dst),
            WType::Mxfp4 => mxfp4::dequant_row(&buf, dst),
            WType::F16 => f16::dequant_row(&buf, dst),
            WType::Bf16 => bf16::dequant_row(&buf, dst),
            WType::F32 => qf32::dequant_row(&buf, dst),
        }
        Ok(())
    }

    /// N-gram table rows (`ple_head_dim` values each, `BF16`, `Q8_0`, or
    /// `IQ4_NL`) by `pread`, row `i` landing at `out[i * ple_head_dim..]`, as
    /// `qwen4_ngram_read`.
    ///
    /// # Errors
    /// `Error::Format` for a row at or past the table's end (the C's
    /// `EINVAL`); `Error::Io` when a read fails.
    pub fn ngram_rows(&self, rows: &[u32], out: &mut [f32]) -> Result<()> {
        let t = &self.ngram;
        let dim = t.cols();
        let rb = u(t.ty.row_bytes(dim));
        let mut buf = vec![0u8; to_usize(rb)];
        for (i, &r) in rows.iter().enumerate() {
            let row = u64::from(r);
            if row >= t.dims[1] {
                return Err(Error::Format(format!(
                    "n-gram row {r} is outside the table ({} rows)",
                    t.dims[1]
                )));
            }
            pread_exact(&self.files[t.shard], &mut buf, t.offset + row * rb)?;
            let dst = &mut out[i * dim..(i + 1) * dim];
            match t.ty {
                WType::Bf16 => bf16::dequant_row(&buf, dst),
                WType::Q8_0 => q8_0::dequant_row(&buf, dst),
                WType::Q5_0 => q5_0::dequant_row(&buf, dst),
                WType::Iq4Nl => iq4_nl::dequant_row(&buf, dst),
                WType::Q4K => q4_k::dequant_row(&buf, dst),
                WType::Q6K => q6_k::dequant_row(&buf, dst),
                other => {
                    return Err(Error::Unsupported(format!(
                        "n-gram table type {other:?} is not supported"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Size on disk of the n-gram PLE table (`per_layer_token_embd.weight`).
    #[must_use]
    pub fn ngram_bytes(&self) -> u64 {
        self.ngram.byte_len()
    }

    /// Bytes loaded so far (resident tensors, expert slices, F32 values).
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.resident.load(Ordering::Relaxed)
    }

    /// Every tensor the Metal graph keeps resident, in `(shard, offset)` file
    /// order: all trunk layer tensors (all 256 experts of each), the MTP
    /// block 40 (when present), `output` and `output_hc_*`. Not `token_embd`
    /// (staged per token on the host, as `qwen4_graph_stage_inputs` does),
    /// not the n-gram table.
    #[must_use]
    pub fn metal_resident(&self) -> Vec<&TensorRef> {
        let mut v: Vec<&TensorRef> = vec![&self.output];
        push_hc(&mut v, &self.output_hc);
        for l in &self.layers {
            push_layer(&mut v, l);
        }
        if let Some(m) = &self.mtp {
            push_layer(&mut v, &m.layer);
            v.extend([&m.eh_proj, &m.enorm, &m.hnorm]);
            push_hc(&mut v, &m.hc_head);
        }
        v.sort_by_key(|t| (t.shard, t.offset));
        v
    }

    /// Loads every trunk tensor and expert slice, the MTP block (when
    /// present), and the output head and output mix, each the way the forward
    /// pass reads it: F32 tensors as values ([`Model::f32s`]), except the two
    /// F32 matrices the `MoE` runs through matvecs (the router and the
    /// shared-expert gate input), which load as rows like every other matrix.
    /// `token_embd` and the n-gram table stay on disk.
    ///
    /// # Errors
    /// `Error::Io` when a read fails.
    pub fn preload(&self) -> Result<()> {
        let mut tensors: Vec<&TensorRef> = vec![&self.output];
        // F32 matrices read through `rows` (matvecs), not `f32s`.
        let mut matrices: Vec<&TensorRef> = Vec::new();
        push_hc(&mut tensors, &self.output_hc);
        for l in &self.layers {
            push_layer_preload(&mut tensors, &mut matrices, l);
        }
        if let Some(m) = &self.mtp {
            push_layer_preload(&mut tensors, &mut matrices, &m.layer);
            tensors.extend([&m.eh_proj, &m.enorm, &m.hnorm]);
            push_hc(&mut tensors, &m.hc_head);
        }
        for t in matrices {
            self.rows(t)?;
        }
        for t in tensors {
            if t.ty == WType::F32 {
                self.f32s(t)?;
            } else {
                self.rows(t)?;
            }
        }
        for l in self.layers.iter().chain(self.mtp.iter().map(|m| &m.layer)) {
            for x in [&l.ffn.gate_exps, &l.ffn.up_exps, &l.ffn.down_exps] {
                for e in 0..x.slices.len() {
                    self.expert_rows(x, e)?;
                }
            }
        }
        Ok(())
    }
}

fn push_hc<'a>(v: &mut Vec<&'a TensorRef>, w: &'a HcWeights) {
    v.extend([&w.norm, &w.down, &w.up]);
    if let Some(i) = &w.inject {
        v.push(i);
    }
}

fn push_layer<'a>(v: &mut Vec<&'a TensorRef>, l: &'a Layer) {
    push_hc(v, &l.hc_attn);
    push_hc(v, &l.hc_ffn);
    match &l.mixer {
        Mixer::Gdn(w) => v.extend([
            &w.qkv, &w.gate, &w.alpha, &w.beta, &w.conv, &w.a, &w.dt_bias, &w.norm, &w.out,
        ]),
        Mixer::Attn(w) => v.extend([
            &w.q,
            &w.k,
            &w.v,
            &w.q_norm,
            &w.k_norm,
            &w.output,
            &w.idx_q,
            &w.idx_k,
            &w.idx_q_norm,
            &w.idx_k_norm,
        ]),
    }
    if let Some(p) = &l.ple {
        v.extend([
            &p.key,
            &p.value,
            &p.norm_key,
            &p.norm_query,
            &p.norm_conv,
            &p.conv,
        ]);
    }
    let f = &l.ffn;
    v.extend([
        &f.router,
        &f.shexp_gate_inp,
        &f.gate_shexp,
        &f.up_shexp,
        &f.down_shexp,
        &f.gate_exps.tensor,
        &f.up_exps.tensor,
        &f.down_exps.tensor,
    ]);
}

fn push_layer_preload<'a>(
    tensors: &mut Vec<&'a TensorRef>,
    matrices: &mut Vec<&'a TensorRef>,
    l: &'a Layer,
) {
    push_hc(tensors, &l.hc_attn);
    push_hc(tensors, &l.hc_ffn);
    match &l.mixer {
        Mixer::Gdn(w) => tensors.extend([
            &w.qkv, &w.gate, &w.alpha, &w.beta, &w.conv, &w.a, &w.dt_bias, &w.norm, &w.out,
        ]),
        Mixer::Attn(w) => tensors.extend([
            &w.q,
            &w.k,
            &w.v,
            &w.q_norm,
            &w.k_norm,
            &w.output,
            &w.idx_q,
            &w.idx_k,
            &w.idx_q_norm,
            &w.idx_k_norm,
        ]),
    }
    if let Some(p) = &l.ple {
        tensors.extend([
            &p.key,
            &p.value,
            &p.norm_key,
            &p.norm_query,
            &p.norm_conv,
            &p.conv,
        ]);
    }
    let f = &l.ffn;
    tensors.extend([&f.gate_shexp, &f.up_shexp, &f.down_shexp]);
    matrices.extend([&f.router, &f.shexp_gate_inp]);
}

/// Validates that a standalone MTP sidecar GGUF matches the trunk `cfg`.
fn validate_mtp_sidecar(mg: &Gguf, cfg: &Config) -> Result<()> {
    match mg.str("general.architecture") {
        Some(crate::qwen4::ARCH) => {}
        other => {
            return Err(Error::Unsupported(format!(
                "MTP sidecar architecture {} is not {}",
                other.unwrap_or("(none)"),
                crate::qwen4::ARCH
            )));
        }
    }
    let embd = mg
        .u32(&format!("{}.embedding_length", crate::qwen4::ARCH))
        .unwrap_or(0) as usize;
    if embd != cfg.n_embd {
        return Err(Error::Format(format!(
            "MTP sidecar embedding_length {embd} != trunk {}",
            cfg.n_embd
        )));
    }
    let nextn = mg
        .u32(&format!("{}.nextn_predict_layers", crate::qwen4::ARCH))
        .unwrap_or(0);
    if nextn != 1 {
        return Err(Error::Format(format!(
            "MTP sidecar nextn_predict_layers is {nextn}, expected 1"
        )));
    }
    Ok(())
}

/// Validates routed experts over `layers`: each tensor must be `Q4_K`, `Q6_K`,
/// or `Q8_0` (may vary per tensor/layer in mixed `Q4_K_M` checkpoints).
fn validate_experts(g: &Gguf, layers: impl IntoIterator<Item = usize>) -> Result<()> {
    let mut saw_any = false;
    for il in layers {
        for which in ["gate", "up", "down"] {
            let name = format!("blk.{il}.ffn_{which}_exps.weight");
            let t = g
                .tensor(&name)
                .ok_or_else(|| Error::Format(format!("missing tensor {name}")))?;
            if !WType::from_ggml(t.ggml_type).is_some_and(|ty| EXPERT_TYPES.contains(&ty)) {
                return Err(Error::Unsupported(format!(
                    "{} routed experts ({name}) are not supported",
                    ggml_name(t.ggml_type)
                )));
            }
            saw_any = true;
        }
    }
    if !saw_any {
        return Err(Error::Format("no routed experts".into()));
    }
    Ok(())
}

fn bind_hc(g: &Gguf, shard_base: usize, il: usize, which: &str, cfg: &Config) -> Result<HcWeights> {
    let hc = u(cfg.hc_dim());
    let lr = u(cfg.hc_lowrank);
    let n_hc = u(cfg.n_hc);
    let norm = bind_one(
        g,
        shard_base,
        &format!("blk.{il}.hc_{which}_norm.weight"),
        &[WType::F32],
        &[hc],
        false,
    )?;
    let (down, inject) = bind_pair(
        g,
        shard_base,
        &format!("blk.{il}.hc_{which}_down.weight"),
        &format!("blk.{il}.hc_{which}_inject.weight"),
        &format!("blk.{il}.hc_{which}_down_inject.weight"),
        HC_TYPES,
        hc,
        lr,
        n_hc,
    )?;
    let up = bind_one(
        g,
        shard_base,
        &format!("blk.{il}.hc_{which}_up.weight"),
        HC_TYPES,
        &[lr, hc],
        false,
    )?;
    Ok(HcWeights {
        norm,
        down,
        up,
        inject: Some(inject),
    })
}

fn bind_gdn(g: &Gguf, shard_base: usize, cfg: &Config, il: usize) -> Result<GdnWeights> {
    let e = u(cfg.n_embd);
    let hv = u(cfg.lin_v_heads);
    let vd = hv * u(cfg.lin_head_dim);
    let conv_dim = u(cfg.lin_conv_dim());
    let (qkv, gate) = bind_pair(
        g,
        shard_base,
        &format!("blk.{il}.attn_qkv.weight"),
        &format!("blk.{il}.attn_gate.weight"),
        &format!("blk.{il}.attn_qkv_gate.weight"),
        DENSE_TYPES,
        e,
        conv_dim,
        vd,
    )?;
    // In llama.cpp's `ssm_beta_alpha.weight`, `beta` is rows `0..hv` and
    // `alpha` is rows `hv..2*hv` (`create_merged(SSM_BETA_ALPHA_CAT, SSM_BETA, SSM_ALPHA)`).
    let (beta, alpha) = bind_pair(
        g,
        shard_base,
        &format!("blk.{il}.ssm_beta.weight"),
        &format!("blk.{il}.ssm_alpha.weight"),
        &format!("blk.{il}.ssm_beta_alpha.weight"),
        DENSE_TYPES,
        e,
        hv,
        hv,
    )?;
    Ok(GdnWeights {
        qkv,
        gate,
        alpha,
        beta,
        conv: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.ssm_conv1d.weight"),
            &[WType::F32],
            &[u(cfg.lin_conv), conv_dim],
            false,
        )?,
        a: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.ssm_a"),
            &[WType::F32],
            &[hv],
            false,
        )?,
        dt_bias: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.ssm_dt.bias"),
            &[WType::F32],
            &[hv],
            false,
        )?,
        norm: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.ssm_norm.weight"),
            &[WType::F32],
            &[u(cfg.lin_head_dim)],
            false,
        )?,
        out: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.ssm_out.weight"),
            DENSE_TYPES,
            &[vd, e],
            false,
        )?,
    })
}

fn bind_attn(g: &Gguf, shard_base: usize, cfg: &Config, il: usize) -> Result<AttnWeights> {
    let e = u(cfg.n_embd);
    let d = u(cfg.head_dim);
    let q = u(cfg.n_head) * d;
    let kv = u(cfg.n_head_kv) * d;
    let di = u(cfg.idx_head_dim);
    Ok(AttnWeights {
        q: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.attn_q.weight"),
            DENSE_TYPES,
            &[e, 2 * q],
            false,
        )?,
        k: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.attn_k.weight"),
            DENSE_TYPES,
            &[e, kv],
            false,
        )?,
        v: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.attn_v.weight"),
            DENSE_TYPES,
            &[e, kv],
            false,
        )?,
        q_norm: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.attn_q_norm.weight"),
            &[WType::F32],
            &[d],
            false,
        )?,
        k_norm: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.attn_k_norm.weight"),
            &[WType::F32],
            &[d],
            false,
        )?,
        output: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.attn_output.weight"),
            DENSE_TYPES,
            &[q, e],
            false,
        )?,
        idx_q: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.indexer.q_proj.weight"),
            &[WType::Bf16, WType::F32, WType::F16],
            &[e, u(cfg.idx_heads) * di],
            false,
        )?,
        idx_k: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.indexer.k_proj.weight"),
            &[WType::Bf16, WType::F32, WType::F16],
            &[e, di],
            false,
        )?,
        idx_q_norm: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.indexer.q_norm.weight"),
            &[WType::F32],
            &[di],
            false,
        )?,
        idx_k_norm: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.indexer.k_norm.weight"),
            &[WType::F32],
            &[di],
            false,
        )?,
    })
}

fn bind_ple(g: &Gguf, shard_base: usize, cfg: &Config, il: usize) -> Result<PleWeights> {
    let e = u(cfg.n_embd);
    let hc = u(cfg.hc_dim());
    let emb = u(cfg.ple_heads() * cfg.ple_head_dim);
    Ok(PleWeights {
        key: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.ple_key.weight"),
            DENSE_TYPES,
            &[emb, hc],
            false,
        )?,
        value: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.ple_value.weight"),
            DENSE_TYPES,
            &[emb, e],
            false,
        )?,
        norm_key: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.ple_norm_key.weight"),
            &[WType::F32],
            &[hc],
            false,
        )?,
        norm_query: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.ple_norm_query.weight"),
            &[WType::F32],
            &[hc],
            false,
        )?,
        norm_conv: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.ple_norm_conv.weight"),
            &[WType::F32],
            &[hc],
            false,
        )?,
        conv: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.ple_conv1d.weight"),
            CONV_TYPES,
            &[u(cfg.ple_conv), hc],
            false,
        )?,
    })
}

fn bind_ffn(g: &Gguf, shard_base: usize, cfg: &Config, il: usize) -> Result<FfnWeights> {
    let e = u(cfg.n_embd);
    let ne = u(cfg.n_expert);
    let ff = u(cfg.n_ff_exp);
    Ok(FfnWeights {
        router: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.ffn_gate_inp.weight"),
            &[WType::F32],
            &[e, ne],
            false,
        )?,
        shexp_gate_inp: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.ffn_gate_inp_shexp.weight"),
            &[WType::F32],
            &[e, 1],
            true,
        )?,
        gate_shexp: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.ffn_gate_shexp.weight"),
            DENSE_TYPES,
            &[e, ff],
            false,
        )?,
        up_shexp: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.ffn_up_shexp.weight"),
            DENSE_TYPES,
            &[e, ff],
            false,
        )?,
        down_shexp: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.ffn_down_shexp.weight"),
            DENSE_TYPES,
            &[ff, e],
            false,
        )?,
        gate_exps: Experts::new(bind_one(
            g,
            shard_base,
            &format!("blk.{il}.ffn_gate_exps.weight"),
            EXPERT_TYPES,
            &[e, ff, ne],
            false,
        )?),
        up_exps: Experts::new(bind_one(
            g,
            shard_base,
            &format!("blk.{il}.ffn_up_exps.weight"),
            EXPERT_TYPES,
            &[e, ff, ne],
            false,
        )?),
        down_exps: Experts::new(bind_one(
            g,
            shard_base,
            &format!("blk.{il}.ffn_down_exps.weight"),
            EXPERT_TYPES,
            &[ff, e, ne],
            false,
        )?),
    })
}

fn bind_layer(g: &Gguf, shard_base: usize, cfg: &Config, il: usize) -> Result<Layer> {
    let hc_attn = bind_hc(g, shard_base, il, "attn", cfg)?;
    let hc_ffn = bind_hc(g, shard_base, il, "ffn", cfg)?;
    let mixer = if cfg.is_linear(il) {
        Mixer::Gdn(bind_gdn(g, shard_base, cfg, il)?)
    } else {
        Mixer::Attn(bind_attn(g, shard_base, cfg, il)?)
    };
    let ple = if il == cfg.ple_layer {
        Some(bind_ple(g, shard_base, cfg, il)?)
    } else {
        None
    };
    let ffn = bind_ffn(g, shard_base, cfg, il)?;
    Ok(Layer {
        hc_attn,
        hc_ffn,
        mixer,
        ple,
        ffn,
    })
}

fn bind_mtp(g: &Gguf, shard_base: usize, cfg: &Config, il: usize) -> Result<MtpLayerWeights> {
    let layer = bind_layer(g, shard_base, cfg, il)?;
    let e = u(cfg.n_embd);
    let hc = u(cfg.hc_dim());
    let lr = u(cfg.hc_lowrank);
    let eh_proj = bind_one(
        g,
        shard_base,
        &format!("blk.{il}.nextn.eh_proj.weight"),
        DENSE_TYPES,
        &[2 * e, e],
        false,
    )?;
    let enorm = bind_one(
        g,
        shard_base,
        &format!("blk.{il}.nextn.enorm.weight"),
        &[WType::F32],
        &[e],
        false,
    )?;
    let hnorm = bind_one(
        g,
        shard_base,
        &format!("blk.{il}.nextn.hnorm.weight"),
        &[WType::F32],
        &[hc],
        false,
    )?;
    let hc_head = HcWeights {
        norm: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.nextn.hc_head_norm.weight"),
            &[WType::F32],
            &[hc],
            false,
        )?,
        down: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.nextn.hc_head_down.weight"),
            HC_TYPES,
            &[hc, lr],
            false,
        )?,
        up: bind_one(
            g,
            shard_base,
            &format!("blk.{il}.nextn.hc_head_up.weight"),
            HC_TYPES,
            &[lr, hc],
            false,
        )?,
        inject: None,
    };
    Ok(MtpLayerWeights {
        layer,
        eh_proj,
        enorm,
        hnorm,
        hc_head,
    })
}

/// `per_layer_token_embd.weight`: `BF16`, `Q8_0`, `Q5_0`, `IQ4_NL`, `Q4_K`,
/// or `Q6_K`, `[ple_head_dim, rows]`, with rows covering every head's
/// `offset + vocab`.
fn bind_ngram(g: &Gguf, shard_base: usize, cfg: &Config) -> Result<TensorRef> {
    let name = "per_layer_token_embd.weight";
    let t = g
        .tensor(name)
        .ok_or_else(|| Error::Format(format!("missing tensor {name}")))?;
    let Some(
        ty @ (WType::Bf16 | WType::Q8_0 | WType::Q5_0 | WType::Iq4Nl | WType::Q4K | WType::Q6K),
    ) = WType::from_ggml(t.ggml_type)
    else {
        return Err(Error::Format(format!(
            "tensor {name} has type {}, expected BF16, Q8_0, Q5_0, IQ4_NL, Q4_K, or Q6_K",
            ggml_name(t.ggml_type)
        )));
    };
    let need = cfg
        .ple_head_offsets
        .iter()
        .zip(&cfg.ple_head_vocab)
        .map(|(o, v)| o + v)
        .max()
        .unwrap_or(0);
    if t.dims.len() != 2 || t.dims[0] != u(cfg.ple_head_dim) || t.dims[1] < need {
        return Err(Error::Format(format!(
            "tensor {name} has dims {:?}, expected [{}, >= {need}]",
            t.dims, cfg.ple_head_dim
        )));
    }
    bind_one(g, shard_base, name, &[ty], &t.dims, false)
}

/// Reads exactly `buf.len()` bytes at `offset` without moving a shared cursor:
/// `pread` on Unix, `seek_read` on Windows (which does move the handle's
/// position, harmless here because every read on the model file is
/// positional).
pub(crate) fn pread_exact(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < buf.len() {
            let n = file.seek_read(&mut buf[done..], offset + done as u64)?;
            if n == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            done += n;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::tests::a3b_config;

    #[test]
    fn wtype_ids_and_row_bytes() {
        assert_eq!(WType::from_ggml(0), Some(WType::F32));
        assert_eq!(WType::from_ggml(1), Some(WType::F16));
        assert_eq!(WType::from_ggml(6), Some(WType::Q5_0));
        assert_eq!(WType::from_ggml(30), Some(WType::Bf16));
        assert_eq!(WType::from_ggml(8), Some(WType::Q8_0));
        assert_eq!(WType::from_ggml(12), Some(WType::Q4K));
        assert_eq!(WType::from_ggml(14), Some(WType::Q6K));
        assert_eq!(WType::from_ggml(20), Some(WType::Iq4Nl));
        assert_eq!(WType::from_ggml(39), Some(WType::Mxfp4));
        assert_eq!(WType::Mxfp4.row_bytes(64), 34);
        assert_eq!(WType::Mxfp4.ggml_type(), 39);
        for t in [2, 10, 16] {
            assert_eq!(WType::from_ggml(t), None, "type {t}");
        }
        assert_eq!(WType::F32.row_bytes(8192), 32768);
        assert_eq!(WType::F16.row_bytes(8192), 16384);
        assert_eq!(WType::Bf16.row_bytes(128), 256);
        assert_eq!(WType::Q5_0.row_bytes(128), 88);
        assert_eq!(WType::Q8_0.row_bytes(2048), 2176);
        assert_eq!(WType::Q4K.row_bytes(2048), 1152);
        assert_eq!(WType::Q6K.row_bytes(2048), 1680);
    }

    #[test]
    fn fused_suffixes_are_refused() {
        for n in [
            "blk.0.hc_attn_down_inject.weight",
            "blk.7.hc_ffn_down_inject.weight",
            "blk.0.attn_qkv_gate.weight",
            "blk.2.ssm_beta_alpha.weight",
        ] {
            assert!(is_fused(n), "{n}");
        }
        for n in [
            "blk.0.hc_attn_down.weight",
            "blk.0.hc_attn_inject.weight",
            "blk.0.attn_qkv.weight",
            "blk.0.attn_gate.weight",
            "blk.0.ssm_beta.weight",
        ] {
            assert!(!is_fused(n), "{n}");
        }
    }

    fn names(v: &[Expect]) -> Vec<&str> {
        v.iter().map(|(n, _, _)| n.as_str()).collect()
    }

    fn find<'a>(v: &'a [Expect], name: &str) -> &'a Expect {
        v.iter().find(|(n, _, _)| n == name).expect(name)
    }

    #[test]
    fn layer_0_is_gdn() {
        let cfg = a3b_config();
        let v = expected(0, &cfg, WType::Q4K);
        assert_eq!(v.len(), 8 + 9 + 8);
        let want: [(&str, WType, &[u64]); 25] = [
            ("blk.0.hc_attn_norm.weight", WType::F32, &[8192]),
            ("blk.0.hc_attn_down.weight", WType::F16, &[8192, 256]),
            ("blk.0.hc_attn_up.weight", WType::F16, &[256, 8192]),
            ("blk.0.hc_attn_inject.weight", WType::F16, &[8192, 4]),
            ("blk.0.hc_ffn_norm.weight", WType::F32, &[8192]),
            ("blk.0.hc_ffn_down.weight", WType::F16, &[8192, 256]),
            ("blk.0.hc_ffn_up.weight", WType::F16, &[256, 8192]),
            ("blk.0.hc_ffn_inject.weight", WType::F16, &[8192, 4]),
            ("blk.0.attn_qkv.weight", WType::Q8_0, &[2048, 8192]),
            ("blk.0.attn_gate.weight", WType::Q8_0, &[2048, 4096]),
            ("blk.0.ssm_alpha.weight", WType::Q8_0, &[2048, 32]),
            ("blk.0.ssm_beta.weight", WType::Q8_0, &[2048, 32]),
            ("blk.0.ssm_conv1d.weight", WType::F32, &[4, 8192]),
            ("blk.0.ssm_a", WType::F32, &[32]),
            ("blk.0.ssm_dt.bias", WType::F32, &[32]),
            ("blk.0.ssm_norm.weight", WType::F32, &[128]),
            ("blk.0.ssm_out.weight", WType::Q8_0, &[4096, 2048]),
            ("blk.0.ffn_gate_inp.weight", WType::F32, &[2048, 256]),
            ("blk.0.ffn_gate_inp_shexp.weight", WType::F32, &[2048, 1]),
            ("blk.0.ffn_gate_shexp.weight", WType::Q8_0, &[2048, 512]),
            ("blk.0.ffn_up_shexp.weight", WType::Q8_0, &[2048, 512]),
            ("blk.0.ffn_down_shexp.weight", WType::Q8_0, &[512, 2048]),
            ("blk.0.ffn_gate_exps.weight", WType::Q4K, &[2048, 512, 256]),
            ("blk.0.ffn_up_exps.weight", WType::Q4K, &[2048, 512, 256]),
            ("blk.0.ffn_down_exps.weight", WType::Q4K, &[512, 2048, 256]),
        ];
        for ((n, t, d), (wn, wt, wd)) in v.iter().zip(want) {
            assert_eq!((n.as_str(), *t, d.as_slice()), (wn, wt, wd));
        }
    }

    #[test]
    fn layer_1_adds_ple() {
        let cfg = a3b_config();
        let v = expected(1, &cfg, WType::Q8_0);
        assert_eq!(v.len(), 8 + 9 + 6 + 8);
        let ple: [(&str, WType, &[u64]); 6] = [
            ("blk.1.ple_key.weight", WType::Q8_0, &[2048, 8192]),
            ("blk.1.ple_value.weight", WType::Q8_0, &[2048, 2048]),
            ("blk.1.ple_norm_key.weight", WType::F32, &[8192]),
            ("blk.1.ple_norm_query.weight", WType::F32, &[8192]),
            ("blk.1.ple_norm_conv.weight", WType::F32, &[8192]),
            ("blk.1.ple_conv1d.weight", WType::F32, &[4, 8192]),
        ];
        for (n, t, d) in ple {
            let got = find(&v, n);
            assert_eq!((got.1, got.2.as_slice()), (t, d), "{n}");
        }
        assert_eq!(find(&v, "blk.1.ffn_down_exps.weight").1, WType::Q8_0);
        assert!(
            expected(0, &cfg, WType::Q4K)
                .iter()
                .all(|(n, _, _)| !n.contains("ple"))
        );
    }

    #[test]
    fn layer_3_is_attention() {
        let cfg = a3b_config();
        let v = expected(3, &cfg, WType::Q4K);
        assert_eq!(v.len(), 8 + 10 + 8);
        let attn: [(&str, WType, &[u64]); 10] = [
            ("blk.3.attn_q.weight", WType::Q8_0, &[2048, 8192]),
            ("blk.3.attn_k.weight", WType::Q8_0, &[2048, 512]),
            ("blk.3.attn_v.weight", WType::Q8_0, &[2048, 512]),
            ("blk.3.attn_q_norm.weight", WType::F32, &[256]),
            ("blk.3.attn_k_norm.weight", WType::F32, &[256]),
            ("blk.3.attn_output.weight", WType::Q8_0, &[4096, 2048]),
            ("blk.3.indexer.q_proj.weight", WType::Bf16, &[2048, 512]),
            ("blk.3.indexer.k_proj.weight", WType::Bf16, &[2048, 128]),
            ("blk.3.indexer.q_norm.weight", WType::F32, &[128]),
            ("blk.3.indexer.k_norm.weight", WType::F32, &[128]),
        ];
        assert_eq!(&names(&v)[8..18], attn.map(|a| a.0).as_slice());
        for (n, t, d) in attn {
            let got = find(&v, n);
            assert_eq!((got.1, got.2.as_slice()), (t, d), "{n}");
        }
        assert!(names(&v).iter().all(|n| !n.contains("ssm")));
    }

    #[test]
    fn expert_slices() {
        let t = TensorRef {
            name: "blk.0.ffn_gate_exps.weight".into(),
            ty: WType::Q4K,
            dims: vec![2048, 512, 256],
            shard: 0,
            offset: 1000,
            bytes: 1152 * 512 * 256,
            data: OnceLock::new(),
            values: OnceLock::new(),
        };
        let x = Experts::new(t);
        assert_eq!(x.slices.len(), 256);
        assert_eq!(x.slice_bytes(), 589_824);
        let down = Experts::new(TensorRef {
            name: "blk.0.ffn_down_exps.weight".into(),
            ty: WType::Q8_0,
            dims: vec![512, 2048, 256],
            shard: 0,
            offset: 0,
            bytes: 544 * 2048 * 256,
            data: OnceLock::new(),
            values: OnceLock::new(),
        });
        assert_eq!(down.slice_bytes(), 544 * 2048);
    }

    fn model_path(var: &str, file: &str) -> Option<PathBuf> {
        if let Some(p) = std::env::var_os(var) {
            let p = PathBuf::from(p);
            return p.exists().then_some(p);
        }
        let p = PathBuf::from(std::env::var_os("HOME")?)
            .join(".plank/models/qwen4")
            .join(file);
        p.exists().then_some(p)
    }

    fn kernels() -> serde_json::Value {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4/kernels.json");
        serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
    }

    /// The `kernels.json` dequant case of `tensor` row `row` on `file`.
    fn kernel_row(k: &serde_json::Value, file: &str, tensor: &str, row: u64) -> Vec<f32> {
        let c = k["dequant"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["file"] == file && c["tensor"] == tensor && c["row"] == row)
            .unwrap_or_else(|| panic!("{file} {tensor} row {row}"));
        c["out"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| f32::from_bits(u32::try_from(b.as_u64().unwrap()).unwrap()))
            .collect()
    }

    fn same_bits(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    #[test]
    fn the_q4k_file_binds() {
        let Some(path) = model_path("QWEN4_GGUF", "Qwen4-35B-A3B-qwen4exp-Q4K.gguf") else {
            println!("no Q4K model; skipped");
            return;
        };
        let m = Model::open(&path).unwrap();
        assert_eq!(m.resident_bytes(), 0);
        assert_eq!(m.layers.len(), 40);
        let attn = m
            .layers
            .iter()
            .filter(|l| matches!(l.mixer, Mixer::Attn(_)))
            .count();
        assert_eq!(attn, 10);
        assert!(m.layer(1).ple.is_some());
        assert_eq!(m.layers.iter().filter(|l| l.ple.is_some()).count(), 1);
        assert_eq!(m.layer(0).ffn.gate_exps.tensor.ty, WType::Q4K);
        assert!(m.has_mtp());
        let mtp = m.mtp().expect("Q4K checkpoint carries blk.40 MTP");
        assert!(matches!(mtp.layer.mixer, Mixer::Attn(_)));
        assert!(mtp.layer.ple.is_none());
        assert_eq!(mtp.eh_proj.dims, vec![4096, 2048]);
        assert_eq!(mtp.enorm.dims, vec![2048]);
        assert_eq!(mtp.hnorm.dims, vec![8192]);
        assert!(mtp.hc_head.inject.is_none());
        let res = m.metal_resident();
        // 40 trunk layers (30*25 + 10*26 + 6 PLE = 1016) + 1 MTP layer (26 + 6 = 32)
        // + output (1) + output_hc (3) = 1052 resident tensors.
        assert_eq!(res.len(), 1052);
        let res_bytes: u64 = res.iter().map(|t| t.byte_len()).sum();
        assert!(res_bytes > 20_000_000_000, "res_bytes={res_bytes}");

        let k = kernels();
        let mut emb = vec![0.0f32; 2048];
        m.embedding(9419, &mut emb).unwrap();
        assert!(same_bits(
            &emb,
            &kernel_row(&k, "Q4K", "token_embd.weight", 9419)
        ));
        assert!(m.embedding(248_320, &mut emb).is_err());
        assert_eq!(m.resident_bytes(), 0, "embedding rows are not resident");

        let mut rows = vec![0.0f32; 256];
        m.ngram_rows(&[0, 160_003_583], &mut rows).unwrap();
        assert!(matches!(
            m.ngram_rows(&[160_003_584], &mut rows),
            Err(Error::Format(_))
        ));

        let gate = m.expert_rows(&m.layer(0).ffn.gate_exps, 255).unwrap();
        assert_eq!((gate.rows, gate.cols), (512, 2048));
        assert_eq!(m.resident_bytes(), 589_824);
        let mut out = vec![0.0f32; 2048];
        gate.dequant(511, &mut out);
        let want = kernel_row(&k, "Q4K", "blk.0.ffn_gate_exps.weight", 256 * 512 - 1);
        assert!(same_bits(&out, &want));

        let router = m.f32s(&m.layer(0).ffn.router).unwrap();
        let want = kernel_row(&k, "Q4K", "blk.0.ffn_gate_inp.weight", 255);
        assert!(same_bits(&router[255 * 2048..256 * 2048], &want));
        let down = m.rows(&m.layer(0).hc_attn.down).unwrap();
        let mut row = vec![0.0f32; 8192];
        down.dequant(255, &mut row);
        let want = kernel_row(&k, "Q4K", "blk.0.hc_attn_down.weight", 255);
        assert!(same_bits(&row, &want));
    }

    #[test]
    #[ignore = "long: run with --release -- --ignored --nocapture"]
    fn preload_reads_the_resident_set() {
        let Some(path) = model_path("QWEN4_GGUF", "Qwen4-35B-A3B-qwen4exp-Q4K.gguf") else {
            println!("no Q4K model; skipped");
            return;
        };
        let m = Model::open(&path).unwrap();
        let t = std::time::Instant::now();
        m.preload().unwrap();
        let gib = f64::from(u32::try_from(m.resident_bytes() >> 20).unwrap()) / 1024.0;
        println!("preload: {gib:.2} GiB in {:.1?}", t.elapsed());
        assert!((19.0..22.0).contains(&gib), "{gib} GiB");
        // Everything the forward pass reads is already resident, each
        // tensor once: a token (an attention layer and the PLE included)
        // loads nothing more.
        let before = m.resident_bytes();
        let pool = crate::qwen4::pool::Pool::new(0);
        let fwd = crate::qwen4::forward::Forward::new(&m, &pool, None);
        let mut st = crate::qwen4::forward::RefState::new(m.config());
        let mut logits = vec![0.0f32; m.config().n_vocab];
        fwd.token(
            &mut st,
            9419,
            Some(&mut logits),
            None,
            &mut crate::qwen4::forward::NoHooks,
        )
        .unwrap();
        assert_eq!(
            m.resident_bytes(),
            before,
            "a token after preload loaded more weights"
        );
    }

    #[test]
    fn the_q8_file_binds() {
        let Some(path) = model_path("QWEN4_Q8_GGUF", "Qwen4-35B-A3B-qwen4exp-Q8_0.gguf") else {
            println!("no Q8_0 model; skipped");
            return;
        };
        let m = Model::open(&path).unwrap();
        assert_eq!(m.resident_bytes(), 0);
        assert_eq!(m.layers.len(), 40);
        assert_eq!(m.layer(39).ffn.down_exps.tensor.ty, WType::Q8_0);
        assert!(m.has_mtp());
        assert_eq!(m.metal_resident().len(), 1052);
        let k = kernels();
        // Row 130000 of the 2-D view is expert 253, row 464.
        let gate = m
            .expert_rows(&m.layer(0).ffn.gate_exps, 130_000 / 512)
            .unwrap();
        let mut out = vec![0.0f32; 2048];
        gate.dequant(130_000 % 512, &mut out);
        let want = kernel_row(&k, "Q8", "blk.0.ffn_gate_exps.weight", 130_000);
        assert!(same_bits(&out, &want));
    }

    fn write_synthetic_gguf(
        tag: &str,
        n_nextn: u32,
        drop_tensor: Option<&str>,
        bad_shape: Option<(&str, &[u64])>,
    ) -> PathBuf {
        let mut cfg = a3b_config();
        cfg.n_nextn = n_nextn as usize;
        cfg.n_layer = 40 + cfg.n_nextn;
        let mut b = crate::qwen4::tests::a3b_header_builder(n_nextn);
        let mut all: Vec<Expect> = Vec::new();
        for il in 0..40 {
            all.extend(expected(il, &cfg, WType::Q4K));
        }
        if n_nextn == 1 {
            all.extend(expected(40, &cfg, WType::Q4K));
            all.extend(expected_mtp_extra(40, &cfg));
        }
        all.extend(expected_globals(&cfg));
        all.push((
            "per_layer_token_embd.weight".into(),
            WType::Bf16,
            vec![128, 160_003_584],
        ));
        let mut off = 0u64;
        for (name, ty, dims) in all {
            if drop_tensor == Some(name.as_str()) {
                continue;
            }
            let d: &[u64] = match bad_shape {
                Some((target, override_dims)) if target == name => override_dims,
                _ => &dims,
            };
            b = b.tensor(&name, d, ty.ggml_type(), off);
            off += 64;
        }
        let path =
            std::env::temp_dir().join(format!("qwen4_mtp_synth_{tag}_{}.gguf", std::process::id()));
        std::fs::write(&path, b.build()).expect("write synthetic gguf");
        path
    }

    #[test]
    fn synthetic_mtp_binds_and_validates() {
        // (a) n_nextn == 1 binds blk.40.* and includes all 32 MTP tensors in metal_resident().
        let p1 = write_synthetic_gguf("nextn1", 1, None, None);
        let m1 = Model::open(&p1).expect("open synthetic n_nextn=1");
        std::fs::remove_file(&p1).ok();
        assert!(m1.has_mtp());
        let mtp = m1.mtp().expect("mtp bound");
        assert!(matches!(mtp.layer.mixer, Mixer::Attn(_)));
        assert!(mtp.layer.ple.is_none());
        assert_eq!(mtp.eh_proj.name, "blk.40.nextn.eh_proj.weight");
        assert_eq!(mtp.eh_proj.dims, vec![4096, 2048]);
        assert_eq!(mtp.enorm.dims, vec![2048]);
        assert_eq!(mtp.hnorm.dims, vec![8192]);
        assert!(mtp.hc_head.inject.is_none());
        let res1 = m1.metal_resident();
        assert_eq!(res1.len(), 1052);
        assert!(res1.iter().any(|t| t.name == "blk.40.nextn.eh_proj.weight"));

        // (b1) missing blk.40.nextn.eh_proj.weight returns Error::Format.
        let p_miss = write_synthetic_gguf("miss_eh", 1, Some("blk.40.nextn.eh_proj.weight"), None);
        let err = Model::open(&p_miss).unwrap_err();
        std::fs::remove_file(&p_miss).ok();
        assert!(matches!(err, Error::Format(_)), "got {err:?}");

        // (b2) wrong shape on blk.40.nextn.eh_proj.weight returns Error::Format.
        let p_bad = write_synthetic_gguf(
            "bad_eh",
            1,
            None,
            Some(("blk.40.nextn.eh_proj.weight", &[2048, 2048])),
        );
        let err = Model::open(&p_bad).unwrap_err();
        std::fs::remove_file(&p_bad).ok();
        assert!(matches!(err, Error::Format(_)), "got {err:?}");

        // (c) n_nextn == 0 succeeds with mtp == None and 1020 resident tensors.
        let p0 = write_synthetic_gguf("nextn0", 0, None, None);
        let m0 = Model::open(&p0).expect("open synthetic n_nextn=0");
        std::fs::remove_file(&p0).ok();
        assert!(!m0.has_mtp());
        assert!(m0.mtp().is_none());
        assert_eq!(m0.metal_resident().len(), 1020);
    }

    fn write_synthetic_standard_trunk(dir: &Path) -> PathBuf {
        let mut cfg = a3b_config();
        cfg.n_nextn = 0;
        cfg.n_layer = 40;
        let trunk_path = dir.join("std-00001-of-00002.gguf");
        let shard2_path = dir.join("std-00002-of-00002.gguf");
        let b1 = crate::qwen4::tests::a3b_header_builder(0)
            .kv_u16("split.no", 0)
            .kv_u16("split.count", 2);
        let mut b2 = crate::testgguf::Builder::new()
            .kv_u16("split.no", 1)
            .kv_u16("split.count", 2);
        let mut off = 0u64;
        for il in 0..40 {
            for (name, ty, dims) in expected(il, &cfg, WType::Q4K) {
                if name.ends_with("hc_attn_inject.weight")
                    || name.ends_with("hc_ffn_inject.weight")
                    || name.ends_with("attn_gate.weight")
                    || name.ends_with("ssm_alpha.weight")
                {
                    continue;
                }
                if name.ends_with("hc_attn_down.weight") {
                    b2 = b2.tensor(
                        &format!("blk.{il}.hc_attn_down_inject.weight"),
                        &[8192, 260],
                        WType::Q8_0.ggml_type(),
                        off,
                    );
                } else if name.ends_with("hc_ffn_down.weight") {
                    b2 = b2.tensor(
                        &format!("blk.{il}.hc_ffn_down_inject.weight"),
                        &[8192, 260],
                        WType::Bf16.ggml_type(),
                        off,
                    );
                } else if name.ends_with("attn_qkv.weight") {
                    b2 = b2.tensor(
                        &format!("blk.{il}.attn_qkv_gate.weight"),
                        &[2048, 12288],
                        WType::Q8_0.ggml_type(),
                        off,
                    );
                } else if name.ends_with("ssm_beta.weight") {
                    b2 = b2.tensor(
                        &format!("blk.{il}.ssm_beta_alpha.weight"),
                        &[2048, 64],
                        WType::Bf16.ggml_type(),
                        off,
                    );
                } else if name.ends_with("ffn_gate_inp_shexp.weight") {
                    b2 = b2.tensor(&name, &[2048], WType::F32.ggml_type(), off);
                } else if name.ends_with("ple_conv1d.weight") || name.ends_with("hc_ffn_up.weight")
                {
                    b2 = b2.tensor(&name, &dims, WType::Bf16.ggml_type(), off);
                } else {
                    b2 = b2.tensor(&name, &dims, ty.ggml_type(), off);
                }
                off += 64;
            }
        }
        for (name, ty, dims) in expected_globals(&cfg) {
            let t = if name.starts_with("output_hc_") && !name.contains("norm") {
                WType::Bf16
            } else {
                ty
            };
            b2 = b2.tensor(&name, &dims, t.ggml_type(), off);
            off += 64;
        }
        b2 = b2.tensor(
            "per_layer_token_embd.weight",
            &[128, 160_003_584],
            WType::Iq4Nl.ggml_type(),
            off,
        );
        std::fs::write(&trunk_path, b1.build()).unwrap();
        std::fs::write(&shard2_path, b2.build()).unwrap();
        trunk_path
    }

    #[test]
    fn synthetic_standard_fused_iq4nl_and_mtp_sidecar_binds() {
        let dir = std::env::temp_dir().join(format!("qwen4_std_synth_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let trunk_path = write_synthetic_standard_trunk(&dir);
        let mtp_path = dir.join("mtp-q8.gguf");

        let mut cfg_mtp = a3b_config();
        cfg_mtp.n_nextn = 1;
        cfg_mtp.n_layer = 41;
        let mut bm = crate::qwen4::tests::a3b_header_builder(1);
        let mut moff = 0u64;
        for (name, ty, dims) in expected(40, &cfg_mtp, WType::Q8_0)
            .into_iter()
            .chain(expected_mtp_extra(40, &cfg_mtp))
        {
            if name.ends_with("hc_attn_inject.weight") || name.ends_with("hc_ffn_inject.weight") {
                continue;
            }
            if name.ends_with("hc_attn_down.weight") {
                bm = bm.tensor(
                    "blk.40.hc_attn_down_inject.weight",
                    &[8192, 260],
                    WType::Q8_0.ggml_type(),
                    moff,
                );
            } else if name.ends_with("hc_ffn_down.weight") {
                bm = bm.tensor(
                    "blk.40.hc_ffn_down_inject.weight",
                    &[8192, 260],
                    WType::Q8_0.ggml_type(),
                    moff,
                );
            } else if name.ends_with("ffn_gate_inp_shexp.weight") {
                bm = bm.tensor(&name, &[2048], WType::F32.ggml_type(), moff);
            } else {
                bm = bm.tensor(&name, &dims, ty.ggml_type(), moff);
            }
            moff += 64;
        }
        std::fs::write(&mtp_path, bm.build()).unwrap();

        let m = Model::open_with_mtp(&trunk_path, Some(&mtp_path)).unwrap();
        assert!(m.has_mtp());
        assert_eq!(m.metal_resident().len(), 1052);
        assert_eq!(m.layer(0).ffn.gate_exps.tensor.ty, WType::Q4K);
        assert_eq!(m.mtp().unwrap().layer.ffn.gate_exps.tensor.ty, WType::Q8_0);
        assert_eq!(m.layer(0).hc_attn.down.shard(), 1);
        assert_eq!(m.mtp().unwrap().eh_proj.shard(), 2);
        let l0 = m.layer(0);
        assert_eq!(
            l0.hc_attn.inject.as_ref().unwrap().file_offset(),
            l0.hc_attn.down.file_offset() + l0.hc_attn.down.byte_len()
        );
        if let Mixer::Gdn(gdn) = &l0.mixer {
            assert_eq!(
                gdn.gate.file_offset(),
                gdn.qkv.file_offset() + gdn.qkv.byte_len()
            );
            assert_eq!(
                gdn.alpha.file_offset(),
                gdn.beta.file_offset() + gdn.beta.byte_len()
            );
        } else {
            panic!("layer 0 must be GDN");
        }
        assert_eq!(m.ngram.ty, WType::Iq4Nl);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn synthetic_q4km_mixed_experts_q5_0_ngram_and_f32_indexer_binds() {
        let mut cfg = a3b_config();
        cfg.n_nextn = 1;
        cfg.n_layer = 41;
        let mut b = crate::qwen4::tests::a3b_header_builder(1);
        let mut off = 0u64;
        for il in 0..41 {
            for (name, ty, dims) in expected(il, &cfg, WType::Q4K) {
                let actual_ty = if (name.ends_with("ffn_down_exps.weight")
                    || name.ends_with("ffn_down_shexp.weight"))
                    && il % 2 == 0
                {
                    WType::Q6K
                } else if name.ends_with("indexer.q_proj.weight")
                    || name.ends_with("indexer.k_proj.weight")
                {
                    WType::F32
                } else if name.ends_with("hc_attn_up.weight") || name.ends_with("attn_q.weight") {
                    WType::Q4K
                } else {
                    ty
                };
                b = b.tensor(&name, &dims, actual_ty.ggml_type(), off);
                off += 64;
            }
        }
        for (name, ty, dims) in expected_mtp_extra(40, &cfg) {
            let actual_ty = if name.ends_with("eh_proj.weight") {
                WType::Q4K
            } else {
                ty
            };
            b = b.tensor(&name, &dims, actual_ty.ggml_type(), off);
            off += 64;
        }
        for (name, ty, dims) in expected_globals(&cfg) {
            let actual_ty = if name == "token_embd.weight" {
                WType::Q4K
            } else if name == "output.weight" {
                WType::Q6K
            } else {
                ty
            };
            b = b.tensor(&name, &dims, actual_ty.ggml_type(), off);
            off += 64;
        }
        b = b.tensor(
            "per_layer_token_embd.weight",
            &[128, 160_003_584],
            WType::Q5_0.ggml_type(),
            off,
        );
        let path =
            std::env::temp_dir().join(format!("qwen4_q4km_synth_{}.gguf", std::process::id()));
        std::fs::write(&path, b.build()).expect("write synthetic q4km gguf");
        let m = Model::open(&path).expect("open synthetic Q4_K_M checkpoint");
        let _ = std::fs::remove_file(&path);
        assert_eq!(m.layer(0).ffn.gate_exps.tensor.ty, WType::Q4K);
        assert_eq!(m.layer(0).ffn.down_exps.tensor.ty, WType::Q6K);
        assert_eq!(m.layer(1).ffn.down_exps.tensor.ty, WType::Q4K);
        assert_eq!(m.token_embd.ty, WType::Q4K);
        assert_eq!(m.output.ty, WType::Q6K);
        assert_eq!(m.ngram.ty, WType::Q5_0);
        assert!(m.has_mtp());
    }
}
