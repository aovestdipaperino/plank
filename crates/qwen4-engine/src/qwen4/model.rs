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
use crate::quant::{bf16, f16, f32 as qf32, q4_k, q8_0};
use crate::qwen4::Config;

/// The weight formats the two Qwen4 files use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WType {
    F32,
    F16,
    Bf16,
    Q8_0,
    Q4K,
}

impl WType {
    /// GGUF type ids 0, 1, 30, 8 and 12; anything else is `None`.
    #[must_use]
    pub fn from_ggml(t: u32) -> Option<Self> {
        match t {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            30 => Some(Self::Bf16),
            8 => Some(Self::Q8_0),
            12 => Some(Self::Q4K),
            _ => None,
        }
    }

    /// Bytes of one row of `n` values.
    #[must_use]
    pub fn row_bytes(self, n: usize) -> usize {
        match self {
            Self::F32 => 4 * n,
            Self::F16 | Self::Bf16 => 2 * n,
            Self::Q8_0 => q8_0::row_bytes(n),
            Self::Q4K => q4_k::row_bytes(n),
        }
    }

    /// GGUF/GGML type id (`0` F32, `1` F16, `8` `Q8_0`, `12` `Q4_K`, `30` BF16).
    #[must_use]
    pub const fn ggml_type(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q8_0 => 8,
            Self::Q4K => 12,
            Self::Bf16 => 30,
        }
    }
}

/// A GGUF type id's name, for messages.
fn ggml_name(t: u32) -> String {
    match t {
        0 => "F32".into(),
        1 => "F16".into(),
        2 => "Q4_0".into(),
        8 => "Q8_0".into(),
        10 => "Q2_K".into(),
        12 => "Q4_K".into(),
        16 => "IQ2_XXS".into(),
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
    /// Absolute file offset of the first byte.
    offset: u64,
    bytes: u64,
    data: OnceLock<Arc<[u8]>>,
    /// The values of an F32 tensor, for [`Model::f32s`].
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

    /// Absolute byte offset of the first byte in the GGUF file.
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
            WType::Q8_0 => q8_0::dot_f64(row, x),
            WType::Q4K => q4_k::dot_f64(row, x),
        }
    }

    /// Dequantizes row `r` into `out` (`cols` values), as `qwen4_ref_row`.
    pub fn dequant(&self, r: usize, out: &mut [f32]) {
        let row = self.row(r);
        match self.ty {
            WType::F32 => qf32::dequant_row(row, out),
            WType::F16 => f16::dequant_row(row, out),
            WType::Bf16 => bf16::dequant_row(row, out),
            WType::Q8_0 => q8_0::dequant_row(row, out),
            WType::Q4K => q4_k::dequant_row(row, out),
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

/// An open Qwen4 checkpoint.
#[derive(Debug)]
pub struct Model {
    path: PathBuf,
    file: File,
    cfg: Config,
    token_embd: TensorRef,
    output: TensorRef,
    output_hc: HcWeights,
    layers: Vec<Layer>,
    mtp: Option<MtpLayerWeights>,
    ngram: TensorRef,
    resident: AtomicU64,
}

/// The fused tensors (`DS4_QWEN4_FUSED_PAIRS`, ds4.c ~2761), which the C
/// splits at load and this port refuses.
const FUSED: [&str; 4] = [
    "hc_attn_down_inject.weight",
    "hc_ffn_down_inject.weight",
    "attn_qkv_gate.weight",
    "ssm_beta_alpha.weight",
];

fn is_fused(name: &str) -> bool {
    FUSED.iter().any(|s| name.ends_with(s))
}

type Expect = (String, WType, Vec<u64>);

fn u(v: usize) -> u64 {
    v as u64
}

/// The bound tensors of trunk layer `il` (name, type, dims), in binding
/// order; `experts` is the routed experts' type.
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

/// Builds a `TensorRef` for `want`, checking the file's type and dims.
fn bind(g: &Gguf, want: &Expect) -> Result<TensorRef> {
    let (name, ty, dims) = want;
    let t: &TensorInfo = g
        .tensor(name)
        .ok_or_else(|| Error::Format(format!("missing tensor {name}")))?;
    if WType::from_ggml(t.ggml_type) != Some(*ty) || t.dims != *dims {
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
        name: name.clone(),
        ty: *ty,
        dims: dims.clone(),
        offset: g.data_start + t.offset,
        bytes,
        data: OnceLock::new(),
        values: OnceLock::new(),
    })
}

/// Pops the next expected tensor, bound, in `expected`'s order.
struct Binder<'a> {
    g: &'a Gguf,
    list: std::vec::IntoIter<Expect>,
}

impl Binder<'_> {
    fn take(&mut self) -> Result<TensorRef> {
        let want = self.list.next().expect("binding list in expected() order");
        bind(self.g, &want)
    }
}

impl Model {
    /// Reads the header, validates the shape (`Config::from_gguf`) and binds
    /// every trunk tensor. Nothing but the header is read.
    ///
    /// # Errors
    /// `Error::Io` when the file cannot be read; `Error::Format` for a
    /// missing tensor, a wrong type or shape, or a short n-gram table;
    /// `Error::Unsupported` for fused tensors, mixed or unsupported expert
    /// types, and a `Q8_0` n-gram table.
    pub fn open(path: &Path) -> Result<Self> {
        let g = Gguf::open(path)?;
        let cfg = Config::from_gguf(&g)?;
        if let Some(t) = g.tensors.iter().find(|t| is_fused(&t.name)) {
            return Err(Error::Unsupported(format!(
                "fused tensor {} is not supported",
                t.name
            )));
        }
        let experts = expert_type(&g, &cfg)?;
        let mut layers = Vec::with_capacity(cfg.n_trunk());
        for il in 0..cfg.n_trunk() {
            layers.push(bind_layer(&g, &cfg, il, experts)?);
        }
        let mtp = if cfg.n_nextn == 1 {
            Some(bind_mtp(&g, &cfg, cfg.n_trunk(), experts)?)
        } else {
            None
        };
        let mut globals = Binder {
            g: &g,
            list: expected_globals(&cfg).into_iter(),
        };
        let token_embd = globals.take()?;
        let output = globals.take()?;
        let output_hc = HcWeights {
            norm: globals.take()?,
            down: globals.take()?,
            up: globals.take()?,
            inject: None,
        };
        let ngram = bind_ngram(&g, &cfg)?;
        Ok(Self {
            path: path.to_path_buf(),
            file: File::open(path)?,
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

    /// `n` bytes at absolute offset `offset`, counted as resident.
    fn load(&self, offset: u64, n: u64) -> Result<Arc<[u8]>> {
        let mut buf = vec![0u8; to_usize(n)];
        pread_exact(&self.file, &mut buf, offset)?;
        Ok(buf.into())
    }

    /// Reads `buf.len()` raw bytes at absolute file offset `offset` without
    /// caching them in host RAM (used by Metal weight loading).
    ///
    /// # Errors
    /// `Error::Io` when the read fails.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> Result<()> {
        pread_exact(&self.file, buf, offset)?;
        Ok(())
    }

    /// Fills `lock` once with `n` bytes at `offset`; a racing loser's read
    /// is dropped uncounted.
    fn resident(&self, lock: &OnceLock<Arc<[u8]>>, offset: u64, n: u64) -> Result<Arc<[u8]>> {
        if let Some(d) = lock.get() {
            return Ok(Arc::clone(d));
        }
        let d = self.load(offset, n)?;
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
        let data = self.resident(&t.data, t.offset, t.bytes)?;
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
        let data = self.resident(&x.slices[e], off, sb)?;
        Ok(WeightRows {
            data,
            start: 0,
            ty: x.tensor.ty,
            cols: to_usize(x.tensor.dims[0]),
            rows: to_usize(x.tensor.dims[1]),
        })
    }

    /// The values of an F32 tensor (norms, conv kernels, router, biases),
    /// loaded on first use.
    ///
    /// # Errors
    /// `Error::Io` when the read fails; `Error::Format` if `t` is not F32.
    ///
    /// # Panics
    /// Never: a lost race finds the winner's values set.
    pub fn f32s(&self, t: &TensorRef) -> Result<Arc<[f32]>> {
        if t.ty != WType::F32 {
            return Err(Error::Format(format!("tensor {} is not F32", t.name)));
        }
        if let Some(v) = t.values.get() {
            return Ok(Arc::clone(v));
        }
        let raw = self.load(t.offset, t.bytes)?;
        let mut vals = vec![0.0f32; raw.len() / 4];
        qf32::dequant_row(&raw, &mut vals);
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
        pread_exact(&self.file, &mut buf, t.offset + tok * rb)?;
        q8_0::dequant_row(&buf, &mut out[..t.cols()]);
        Ok(())
    }

    /// N-gram table rows (`ple_head_dim` BF16 values each) by `pread`, row
    /// `i` landing at `out[i * ple_head_dim..]`, as `qwen4_ngram_read`.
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
            pread_exact(&self.file, &mut buf, t.offset + row * rb)?;
            bf16::dequant_row(&buf, &mut out[i * dim..(i + 1) * dim]);
        }
        Ok(())
    }

    /// Bytes loaded so far (resident tensors, expert slices, F32 values).
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.resident.load(Ordering::Relaxed)
    }

    /// Every tensor the Metal graph keeps resident, in file order: all trunk
    /// layer tensors (all 256 experts of each), the MTP block 40 (when
    /// present), `output` and `output_hc_*`. Not `token_embd` (staged per
    /// token on the host, as `qwen4_graph_stage_inputs` does), not the n-gram
    /// table.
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
        v.sort_by_key(|t| t.offset);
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

/// The routed experts' type: all `Q4_K` or all `Q8_0` over every trunk layer.
fn expert_type(g: &Gguf, cfg: &Config) -> Result<WType> {
    let mut found: Option<u32> = None;
    for il in 0..cfg.n_trunk() {
        for which in ["gate", "up", "down"] {
            let name = format!("blk.{il}.ffn_{which}_exps.weight");
            let t = g
                .tensor(&name)
                .ok_or_else(|| Error::Format(format!("missing tensor {name}")))?;
            match WType::from_ggml(t.ggml_type) {
                Some(WType::Q4K | WType::Q8_0) => {}
                _ => {
                    return Err(Error::Unsupported(format!(
                        "{} routed experts ({name}) are not supported",
                        ggml_name(t.ggml_type)
                    )));
                }
            }
            match found {
                None => found = Some(t.ggml_type),
                Some(f) if f != t.ggml_type => {
                    return Err(Error::Unsupported(format!(
                        "mixed routed expert types: {} and {} ({name})",
                        ggml_name(f),
                        ggml_name(t.ggml_type)
                    )));
                }
                Some(_) => {}
            }
        }
    }
    found
        .and_then(WType::from_ggml)
        .ok_or_else(|| Error::Format("no routed experts".into()))
}

fn bind_hc(b: &mut Binder<'_>) -> Result<HcWeights> {
    Ok(HcWeights {
        norm: b.take()?,
        down: b.take()?,
        up: b.take()?,
        inject: Some(b.take()?),
    })
}

fn bind_layer(g: &Gguf, cfg: &Config, il: usize, experts: WType) -> Result<Layer> {
    let mut b = Binder {
        g,
        list: expected(il, cfg, experts).into_iter(),
    };
    let hc_attn = bind_hc(&mut b)?;
    let hc_ffn = bind_hc(&mut b)?;
    let mixer = if cfg.is_linear(il) {
        Mixer::Gdn(GdnWeights {
            qkv: b.take()?,
            gate: b.take()?,
            alpha: b.take()?,
            beta: b.take()?,
            conv: b.take()?,
            a: b.take()?,
            dt_bias: b.take()?,
            norm: b.take()?,
            out: b.take()?,
        })
    } else {
        Mixer::Attn(AttnWeights {
            q: b.take()?,
            k: b.take()?,
            v: b.take()?,
            q_norm: b.take()?,
            k_norm: b.take()?,
            output: b.take()?,
            idx_q: b.take()?,
            idx_k: b.take()?,
            idx_q_norm: b.take()?,
            idx_k_norm: b.take()?,
        })
    };
    let ple = if il == cfg.ple_layer {
        Some(PleWeights {
            key: b.take()?,
            value: b.take()?,
            norm_key: b.take()?,
            norm_query: b.take()?,
            norm_conv: b.take()?,
            conv: b.take()?,
        })
    } else {
        None
    };
    let ffn = FfnWeights {
        router: b.take()?,
        shexp_gate_inp: b.take()?,
        gate_shexp: b.take()?,
        up_shexp: b.take()?,
        down_shexp: b.take()?,
        gate_exps: Experts::new(b.take()?),
        up_exps: Experts::new(b.take()?),
        down_exps: Experts::new(b.take()?),
    };
    Ok(Layer {
        hc_attn,
        hc_ffn,
        mixer,
        ple,
        ffn,
    })
}

fn bind_mtp(g: &Gguf, cfg: &Config, il: usize, experts: WType) -> Result<MtpLayerWeights> {
    let layer = bind_layer(g, cfg, il, experts)?;
    let mut b = Binder {
        g,
        list: expected_mtp_extra(il, cfg).into_iter(),
    };
    let eh_proj = b.take()?;
    let enorm = b.take()?;
    let hnorm = b.take()?;
    let hc_head = HcWeights {
        norm: b.take()?,
        down: b.take()?,
        up: b.take()?,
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

/// `per_layer_token_embd.weight`: BF16, `[ple_head_dim, rows]`, with rows
/// covering every head's `offset + vocab`.
fn bind_ngram(g: &Gguf, cfg: &Config) -> Result<TensorRef> {
    let name = "per_layer_token_embd.weight";
    let t = g
        .tensor(name)
        .ok_or_else(|| Error::Format(format!("missing tensor {name}")))?;
    match WType::from_ggml(t.ggml_type) {
        Some(WType::Bf16) => {}
        Some(WType::Q8_0) => {
            return Err(Error::Unsupported(
                "Q8_0 n-gram tables are not supported".into(),
            ));
        }
        _ => {
            return Err(Error::Format(format!(
                "tensor {name} has type {}, expected BF16",
                ggml_name(t.ggml_type)
            )));
        }
    }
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
    bind(g, &(name.into(), WType::Bf16, t.dims.clone()))
}

/// Reads exactly `buf.len()` bytes at `offset` without moving a shared cursor:
/// `pread` on Unix, `seek_read` on Windows (which does move the handle's
/// position, harmless here because every read on the model file is
/// positional).
fn pread_exact(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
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
        assert_eq!(WType::from_ggml(30), Some(WType::Bf16));
        assert_eq!(WType::from_ggml(8), Some(WType::Q8_0));
        assert_eq!(WType::from_ggml(12), Some(WType::Q4K));
        for t in [2, 10, 14, 16, 39] {
            assert_eq!(WType::from_ggml(t), None, "type {t}");
        }
        assert_eq!(WType::F32.row_bytes(8192), 32768);
        assert_eq!(WType::F16.row_bytes(8192), 16384);
        assert_eq!(WType::Bf16.row_bytes(128), 256);
        assert_eq!(WType::Q8_0.row_bytes(2048), 2176);
        assert_eq!(WType::Q4K.row_bytes(2048), 1152);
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
}
