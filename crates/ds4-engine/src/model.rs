// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The V4.1 model: every tensor the decode graph reads, resolved per layer
//! with the C's layout checks (`weights_bind_layer` and
//! `weights_validate_layout`, ds4.c ~6140 and ~8050), plus the Engram tables.
//!
//! Nothing is mapped: tensors are read with positioned reads when first
//! used and kept in a byte-bounded LRU cache, so a 365 GB file can be served
//! from a fraction of that in memory. Routed experts are read one expert at a
//! time, only when selected.

use crate::engram::{self, FileTable, Layout};
use crate::gguf::{Gguf, Value};
use crate::{Error, Result};
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// The V4.1 Flash geometry (`DS4_SHAPE_FLASH41`).
pub mod shape {
    pub const N_LAYER: usize = 40;
    pub const N_EMBD: usize = 5120;
    pub const N_VOCAB: usize = 129_280;
    pub const N_HEAD: usize = 64;
    pub const HEAD_DIM: usize = 512;
    pub const N_LORA_Q: usize = 1280;
    pub const N_OUT_GROUP: usize = 8;
    pub const N_LORA_O: usize = 1024;
    pub const N_EXPERT: usize = 384;
    pub const N_EXPERT_USED: usize = 6;
    pub const N_FF_EXP: usize = 2304;
    pub const N_SWA: usize = 128;
    pub const N_INDEXER_HEAD: usize = 32;
    pub const N_INDEXER_HEAD_DIM: usize = 128;
    pub const N_INDEXER_TOP_K: usize = 512;
    pub const N_HC: usize = 4;
    pub const N_HC_SINKHORN_ITER: usize = 20;
    /// `rms_eps` of the shape (the GGUF's 1e-20 as an f32).
    pub const RMS_EPS: f32 = 1.0e-20;
    pub const HC_EPS: f32 = 1.0e-6;
    pub const EXPERT_WEIGHT_SCALE: f32 = 1.5;
    pub const SWIGLU_CLAMP: f32 = 10.0;
    /// `2 * n_hc + n_hc * n_hc`.
    pub const HC_MIX: usize = 2 * N_HC + N_HC * N_HC;
}

use shape::{
    HC_MIX, HEAD_DIM, N_EMBD, N_EXPERT, N_EXPERT_USED, N_FF_EXP, N_HC, N_HEAD, N_INDEXER_HEAD,
    N_INDEXER_HEAD_DIM, N_LAYER, N_LORA_O, N_LORA_Q, N_OUT_GROUP, N_VOCAB,
};

/// ggml type ids the V4.1 GGUF uses.
pub mod ggml {
    pub const F32: u32 = 0;
    pub const F16: u32 = 1;
    pub const Q8_0: u32 = 8;
    pub const Q2_K: u32 = 10;
    pub const IQ2_XXS: u32 = 16;
}

/// One tensor: type, dims (fastest first) and absolute byte range.
#[derive(Debug, Clone)]
pub struct Tensor {
    pub name: String,
    pub ggml_type: u32,
    pub dims: Vec<u64>,
    /// Absolute file offset of the first byte.
    pub offset: u64,
    pub bytes: u64,
}

fn row_bytes(ggml_type: u32, n: u64) -> Option<u64> {
    match ggml_type {
        ggml::F32 => Some(n * 4),
        ggml::F16 => Some(n * 2),
        ggml::Q8_0 if n.is_multiple_of(32) => Some(n / 32 * 34),
        ggml::Q2_K if n.is_multiple_of(256) => Some(n / 256 * 84),
        ggml::IQ2_XXS if n.is_multiple_of(256) => Some(n / 256 * 66),
        _ => None,
    }
}

impl Tensor {
    /// Bytes of one row (`dims[0]` values).
    ///
    /// # Panics
    /// If the type is not one the forward pass reads (checked at load).
    #[must_use]
    pub fn row_bytes(&self) -> usize {
        usize::try_from(row_bytes(self.ggml_type, self.dims[0]).expect("checked type"))
            .expect("row fits usize")
    }

    fn expect(&self, ggml_type: u32, dims: &[u64]) -> Result<()> {
        if self.ggml_type != ggml_type || self.dims != dims {
            return Err(Error::Format(format!(
                "tensor {} has type {} dims {:?}, expected type {ggml_type} dims {dims:?}",
                self.name, self.ggml_type, self.dims
            )));
        }
        Ok(())
    }

    /// `tensor_expect_dense_quant_layout`: F16, F32 or `Q8_0` of `dims`.
    fn expect_dense(&self, dims: &[u64]) -> Result<()> {
        match self.ggml_type {
            ggml::F16 | ggml::F32 | ggml::Q8_0 => self.expect(self.ggml_type, dims),
            _ => self.expect(ggml::Q8_0, dims),
        }
    }
}

/// The tensors of one layer that the V4.1 decode graph reads.
#[derive(Debug, Clone)]
pub struct LayerWeights {
    pub hc_attn_fn: Tensor,
    pub hc_attn_scale: Tensor,
    pub hc_attn_base: Tensor,
    pub attn_norm: Tensor,
    pub attn_q_a: Tensor,
    pub attn_q_a_norm: Tensor,
    pub attn_q_b: Tensor,
    pub attn_kv: Tensor,
    pub attn_kv_a_norm: Tensor,
    pub attn_sinks: Tensor,
    pub attn_output_a: Tensor,
    pub attn_output_b: Tensor,
    /// KV-source layers (2, 8, 14, 20): the compressor and the indexer key.
    pub compressor: Option<CompressorWeights>,
    /// Index-source layers: the indexer query and head weights.
    pub indexer: Option<IndexerWeights>,
    /// Engram layers (1, 14).
    pub engram: Option<EngramWeights>,
    pub hc_ffn_fn: Tensor,
    pub hc_ffn_scale: Tensor,
    pub hc_ffn_base: Tensor,
    pub ffn_norm: Tensor,
    pub ffn_gate_inp: Tensor,
    pub exp_probs_b: Tensor,
    pub ffn_gate_exps: Tensor,
    pub ffn_up_exps: Tensor,
    pub ffn_down_exps: Tensor,
    pub ffn_gate_shexp: Tensor,
    pub ffn_up_shexp: Tensor,
    pub ffn_down_shexp: Tensor,
}

#[derive(Debug, Clone)]
pub struct CompressorWeights {
    pub kv: Tensor,
    pub norm: Tensor,
    /// Ratio-2 layers only.
    pub gate: Option<Tensor>,
    pub indexer_k: Tensor,
    pub indexer_k_norm: Tensor,
}

#[derive(Debug, Clone)]
pub struct IndexerWeights {
    pub q_b: Tensor,
    pub proj: Tensor,
}

#[derive(Debug, Clone)]
pub struct EngramWeights {
    pub kv: Tensor,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
}

/// `ds41_kv_source`.
#[must_use]
pub fn kv_source(il: usize) -> bool {
    matches!(il, 2 | 8 | 14 | 20)
}

/// `ds41_index_source`.
#[must_use]
pub fn index_source(il: usize) -> bool {
    kv_source(il) || matches!(il, 24 | 28 | 32 | 36)
}

/// The compressed-cache owner of a layer: the KV-source layer group.
#[must_use]
pub fn owner(il: usize) -> usize {
    match il {
        0..8 => 0,
        8..14 => 1,
        14..20 => 2,
        _ => 3,
    }
}

/// `ds4_expected_layer_compress_ratio` for `DS4_VARIANT_FLASH41`.
#[must_use]
pub fn compress_ratio(il: usize) -> usize {
    match il {
        0 | 1 => 0,
        2..20 => 2,
        _ => 1,
    }
}

/// A cached range's bytes and the tick of its last use.
type Entry = (Arc<Vec<u8>>, u64);

/// A byte-bounded least-recently-used cache of tensor ranges, keyed by
/// `(offset, length)`.
#[derive(Debug, Default)]
struct Cache {
    entries: HashMap<(u64, u64), Entry>,
    bytes: u64,
    tick: u64,
    budget: u64,
}

impl Cache {
    fn get(&mut self, key: (u64, u64)) -> Option<Arc<Vec<u8>>> {
        self.tick += 1;
        let tick = self.tick;
        self.entries.get_mut(&key).map(|(v, t)| {
            *t = tick;
            Arc::clone(v)
        })
    }

    fn insert(&mut self, key: (u64, u64), value: Arc<Vec<u8>>) {
        let len = key.1;
        if len > self.budget {
            return;
        }
        while self.bytes + len > self.budget && !self.entries.is_empty() {
            let oldest = self
                .entries
                .iter()
                .min_by_key(|(_, (_, t))| *t)
                .map(|(k, _)| *k)
                .expect("non-empty");
            if let Some((v, _)) = self.entries.remove(&oldest) {
                self.bytes -= v.len() as u64;
            }
        }
        self.tick += 1;
        self.bytes += len;
        self.entries.insert(key, (value, self.tick));
    }
}

/// An open V4.1 GGUF.
#[derive(Debug)]
pub struct Model {
    path: PathBuf,
    file: File,
    pub token_embd: Tensor,
    pub output_norm: Tensor,
    pub output: Tensor,
    pub layers: Vec<LayerWeights>,
    pub engram_layout: Layout,
    pub engram_tables: [FileTable; engram::LAYERS],
    cache: Mutex<Cache>,
}

/// Default cache budget: every dense tensor of the model (about 9.4 GiB)
/// plus a few hundred experts.
pub const DEFAULT_CACHE_BYTES: u64 = 14 << 30;

/// Checks the architecture and the metadata sizes the decode graph is
/// written for.
fn check_metadata(g: &Gguf) -> Result<()> {
    if g.str("general.architecture") != Some("deepseek41") {
        return Err(Error::Unsupported(format!(
            "architecture {:?}, only deepseek41 is supported",
            g.str("general.architecture")
        )));
    }
    let ratios: Vec<usize> = match g.value("deepseek41.compress_ratios") {
        Some(Value::I32s(v)) => v
            .iter()
            .map(|&r| usize::try_from(r).unwrap_or(usize::MAX))
            .collect(),
        Some(Value::U32s(v)) => v.iter().map(|&r| r as usize).collect(),
        _ => return Err(Error::Format("missing deepseek41.compress_ratios".into())),
    };
    if ratios != (0..N_LAYER).map(compress_ratio).collect::<Vec<_>>() {
        return Err(Error::Format(format!(
            "unexpected compress ratios {ratios:?}"
        )));
    }
    for (key, want) in [
        ("deepseek41.hidden_size", N_EMBD),
        ("deepseek41.num_hidden_layers", N_LAYER),
        ("deepseek41.vocab_size", N_VOCAB),
        ("deepseek41.num_attention_heads", N_HEAD),
        ("deepseek41.head_dim", HEAD_DIM),
        ("deepseek41.n_routed_experts", N_EXPERT),
        ("deepseek41.num_experts_per_tok", N_EXPERT_USED),
        ("deepseek41.moe_intermediate_size", N_FF_EXP),
        ("deepseek41.hc_mult", N_HC),
    ] {
        if meta_u32(g, key)? as usize != want {
            return Err(Error::Format(format!("{key} is not {want}")));
        }
    }
    Ok(())
}

/// Builds the Engram hash layout from the metadata; also returns the row
/// count of each table.
fn engram_layout(g: &Gguf) -> Result<(Layout, [u32; engram::LAYERS])> {
    let token_map = meta_u32s(g, "deepseek41.engram.token_map")?.to_vec();
    let rows: [u32; engram::LAYERS] = meta_u32s(g, "deepseek41.engram.rows")?
        .try_into()
        .map_err(|_| Error::Format("deepseek41.engram.rows is not 2 values".into()))?;
    let primes_flat = meta_u32s(g, "deepseek41.engram.primes")?;
    let mults_flat = match g.value("deepseek41.engram.multipliers") {
        Some(Value::U64s(v)) => v.clone(),
        _ => {
            return Err(Error::Format(
                "missing deepseek41.engram.multipliers".into(),
            ));
        }
    };
    if primes_flat.len() != engram::LAYERS * engram::COLS
        || mults_flat.len() != engram::LAYERS * engram::NGRAM
    {
        return Err(Error::Format(
            "Engram primes or multipliers have the wrong length".into(),
        ));
    }
    let mut primes = [[0u32; engram::COLS]; engram::LAYERS];
    let mut multipliers = [[0u64; engram::NGRAM]; engram::LAYERS];
    for l in 0..engram::LAYERS {
        primes[l].copy_from_slice(&primes_flat[l * engram::COLS..(l + 1) * engram::COLS]);
        multipliers[l].copy_from_slice(&mults_flat[l * engram::NGRAM..(l + 1) * engram::NGRAM]);
    }
    let layout = Layout::new(
        token_map,
        meta_u32(g, "deepseek41.engram.compressed_vocab_size")?,
        meta_u32(g, "deepseek41.engram.pad_id")?,
        rows,
        multipliers,
        primes,
    )?;
    Ok((layout, rows))
}

fn meta_u32s<'a>(g: &'a Gguf, key: &str) -> Result<&'a [u32]> {
    match g.value(key) {
        Some(Value::U32s(v)) => Ok(v),
        _ => Err(Error::Format(format!("missing u32 array {key}"))),
    }
}

fn meta_u32(g: &Gguf, key: &str) -> Result<u32> {
    g.u32(key)
        .ok_or_else(|| Error::Format(format!("missing u32 {key}")))
}

impl Model {
    /// Opens the GGUF at `path`, checks it is `DeepSeek` V4.1 Flash with the
    /// layout the decode graph expects, and resolves every tensor.
    ///
    /// # Errors
    /// [`Error::Io`] when the file cannot be read, [`Error::Format`] for a
    /// missing or mis-shaped tensor or metadata value,
    /// [`Error::Unsupported`] for another architecture.
    pub fn open(path: &Path, cache_bytes: u64) -> Result<Self> {
        let g = Gguf::open(path)?;
        check_metadata(&g)?;

        let tensors: HashMap<&str, &crate::gguf::TensorInfo> =
            g.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
        let get = |name: &str| -> Result<Tensor> {
            let t = tensors
                .get(name)
                .ok_or_else(|| Error::Format(format!("required tensor {name} is missing")))?;
            let mut bytes = row_bytes(t.ggml_type, t.dims[0]).ok_or_else(|| {
                Error::Format(format!(
                    "tensor {name} has unsupported type {}",
                    t.ggml_type
                ))
            })?;
            for &d in &t.dims[1..] {
                bytes *= d;
            }
            Ok(Tensor {
                name: name.to_owned(),
                ggml_type: t.ggml_type,
                dims: t.dims.clone(),
                offset: g.data_start + t.offset,
                bytes,
            })
        };
        let opt = |name: &str| -> Result<Option<Tensor>> {
            if tensors.contains_key(name) {
                get(name).map(Some)
            } else {
                Ok(None)
            }
        };

        let token_embd = get("token_embd.weight")?;
        token_embd.expect(ggml::F16, &[N_EMBD as u64, N_VOCAB as u64])?;
        let output_norm = get("output_norm.weight")?;
        output_norm.expect(ggml::F32, &[N_EMBD as u64])?;
        let output = get("output.weight")?;
        output.expect_dense(&[N_EMBD as u64, N_VOCAB as u64])?;

        let mut layers = Vec::with_capacity(N_LAYER);
        for il in 0..N_LAYER {
            layers.push(Self::bind_layer(il, &get, &opt)?);
        }

        let (engram_layout, rows) = engram_layout(&g)?;
        let table = |i: usize| -> Result<FileTable> {
            let name = format!("blk.{}.engram_embd.weight", engram::LAYER_IDS[i]);
            let t = tensors
                .get(name.as_str())
                .ok_or_else(|| Error::Format(format!("required tensor {name} is missing")))?;
            if t.dims != [engram::ROW_BYTES as u64, u64::from(rows[i])] {
                return Err(Error::Format(format!(
                    "{name} does not hold the Engram rows"
                )));
            }
            FileTable::open(path, g.data_start + t.offset, rows[i])
        };
        let engram_tables = [table(0)?, table(1)?];

        Ok(Self {
            path: path.to_owned(),
            file: File::open(path)?,
            token_embd,
            output_norm,
            output,
            layers,
            engram_layout,
            engram_tables,
            cache: Mutex::new(Cache {
                budget: cache_bytes,
                ..Cache::default()
            }),
        })
    }

    /// The optional per-layer weights: the compressor (KV-source layers),
    /// the indexer (index-source layers) and Engram.
    fn bind_side(
        il: usize,
        t: &dyn Fn(&str) -> Result<Tensor>,
    ) -> Result<(
        Option<CompressorWeights>,
        Option<IndexerWeights>,
        Option<EngramWeights>,
    )> {
        let embd = N_EMBD as u64;
        let ratio = compress_ratio(il);
        let f32v = |s: &str, n: usize| -> Result<Tensor> {
            let x = t(s)?;
            x.expect(ggml::F32, &[n as u64])?;
            Ok(x)
        };
        let half = |s: &str, i: u64, o: u64| -> Result<Tensor> {
            let x = t(s)?;
            x.expect(ggml::F16, &[i, o])?;
            Ok(x)
        };
        let compressor = if kv_source(il) {
            Some(CompressorWeights {
                kv: half("attn_compressor_kv.weight", embd, HEAD_DIM as u64)?,
                norm: f32v("attn_compressor_norm.weight", HEAD_DIM)?,
                gate: if ratio == 2 {
                    Some(half("attn_compressor_gate.weight", embd, HEAD_DIM as u64)?)
                } else {
                    None
                },
                indexer_k: half(
                    "indexer.attn_k.weight",
                    HEAD_DIM as u64,
                    N_INDEXER_HEAD_DIM as u64,
                )?,
                indexer_k_norm: f32v("indexer.k_norm.weight", N_INDEXER_HEAD_DIM)?,
            })
        } else {
            None
        };
        let indexer = if index_source(il) {
            Some(IndexerWeights {
                q_b: half(
                    "indexer.attn_q_b.weight",
                    N_LORA_Q as u64,
                    (N_INDEXER_HEAD * N_INDEXER_HEAD_DIM) as u64,
                )?,
                proj: half("indexer.proj.weight", embd, N_INDEXER_HEAD as u64)?,
            })
        } else {
            None
        };
        let engram = if engram::is_engram_layer(il) {
            let q_norm = t("engram_q_norm.weight")?;
            q_norm.expect(ggml::F32, &[embd, N_HC as u64])?;
            let k_norm = t("engram_k_norm.weight")?;
            k_norm.expect(ggml::F32, &[embd, N_HC as u64])?;
            Some(EngramWeights {
                kv: half(
                    "engram_kv.weight",
                    (engram::COLS * engram::DIM) as u64,
                    ((N_HC + 1) * N_EMBD) as u64,
                )?,
                q_norm,
                k_norm,
            })
        } else {
            None
        };
        Ok((compressor, indexer, engram))
    }

    fn bind_layer(
        il: usize,
        get: &dyn Fn(&str) -> Result<Tensor>,
        opt: &dyn Fn(&str) -> Result<Option<Tensor>>,
    ) -> Result<LayerWeights> {
        let t = |s: &str| get(&format!("blk.{il}.{s}"));
        let embd = N_EMBD as u64;
        let hc_dim = (N_EMBD * N_HC) as u64;
        let q_dim = (N_HEAD * HEAD_DIM) as u64;
        let out_low = (N_OUT_GROUP * N_LORA_O) as u64;

        let hc = |prefix: &str| -> Result<(Tensor, Tensor, Tensor)> {
            let f = t(&format!("hc_{prefix}_fn.weight"))?;
            f.expect(ggml::F16, &[hc_dim, HC_MIX as u64])?;
            let s = t(&format!("hc_{prefix}_scale.weight"))?;
            s.expect(ggml::F32, &[3])?;
            let b = t(&format!("hc_{prefix}_base.weight"))?;
            b.expect(ggml::F32, &[HC_MIX as u64])?;
            Ok((f, s, b))
        };
        let (hc_attn_fn, hc_attn_scale, hc_attn_base) = hc("attn")?;
        let (hc_ffn_fn, hc_ffn_scale, hc_ffn_base) = hc("ffn")?;
        let f32v = |s: &str, n: usize| -> Result<Tensor> {
            let x = t(s)?;
            x.expect(ggml::F32, &[n as u64])?;
            Ok(x)
        };
        let dense = |s: &str, i: u64, o: u64| -> Result<Tensor> {
            let x = t(s)?;
            x.expect_dense(&[i, o])?;
            Ok(x)
        };

        let attn_output_a = t("attn_output_a.weight")?;
        // The V4.1 grouped output kernels consume Q8 blocks directly.
        attn_output_a.expect(
            ggml::Q8_0,
            &[(HEAD_DIM * (N_HEAD / N_OUT_GROUP)) as u64, out_low],
        )?;
        let attn_output_b = t("attn_output_b.weight")?;
        attn_output_b.expect(ggml::Q8_0, &[out_low, embd])?;

        let (compressor, indexer, engram) = Self::bind_side(il, &t)?;

        let gate_inp = t("ffn_gate_inp.weight")?;
        gate_inp.expect(ggml::F32, &[embd, N_EXPERT as u64])?;
        let exp_probs_b = opt(&format!("blk.{il}.exp_probs_b.bias"))?.ok_or_else(|| {
            Error::Format(format!(
                "blk.{il}.exp_probs_b.bias is missing (V4.1 routes by bias)"
            ))
        })?;
        exp_probs_b.expect(ggml::F32, &[N_EXPERT as u64])?;
        let ff = N_FF_EXP as u64;
        let exps = |s: &str, ty: u32, i: u64, o: u64| -> Result<Tensor> {
            let x = t(s)?;
            x.expect(ty, &[i, o, N_EXPERT as u64])?;
            Ok(x)
        };

        Ok(LayerWeights {
            hc_attn_fn,
            hc_attn_scale,
            hc_attn_base,
            attn_norm: f32v("attn_norm.weight", N_EMBD)?,
            attn_q_a: dense("attn_q_a.weight", embd, N_LORA_Q as u64)?,
            attn_q_a_norm: f32v("attn_q_a_norm.weight", N_LORA_Q)?,
            attn_q_b: dense("attn_q_b.weight", N_LORA_Q as u64, q_dim)?,
            attn_kv: dense("attn_kv.weight", embd, HEAD_DIM as u64)?,
            attn_kv_a_norm: f32v("attn_kv_a_norm.weight", HEAD_DIM)?,
            attn_sinks: f32v("attn_sinks.weight", N_HEAD)?,
            attn_output_a,
            attn_output_b,
            compressor,
            indexer,
            engram,
            hc_ffn_fn,
            hc_ffn_scale,
            hc_ffn_base,
            ffn_norm: f32v("ffn_norm.weight", N_EMBD)?,
            ffn_gate_inp: gate_inp,
            exp_probs_b,
            ffn_gate_exps: exps("ffn_gate_exps.weight", ggml::IQ2_XXS, embd, ff)?,
            ffn_up_exps: exps("ffn_up_exps.weight", ggml::IQ2_XXS, embd, ff)?,
            ffn_down_exps: exps("ffn_down_exps.weight", ggml::Q2_K, ff, embd)?,
            ffn_gate_shexp: dense("ffn_gate_shexp.weight", embd, ff)?,
            ffn_up_shexp: dense("ffn_up_shexp.weight", embd, ff)?,
            ffn_down_shexp: dense("ffn_down_shexp.weight", ff, embd)?,
        })
    }

    /// The path the model was opened from.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// `len` bytes at absolute `offset`, through the cache.
    ///
    /// # Errors
    /// [`Error::Io`] when the read fails.
    ///
    /// # Panics
    /// If the cache lock is poisoned.
    pub fn range(&self, offset: u64, len: u64) -> Result<Arc<Vec<u8>>> {
        if let Some(v) = self.cache.lock().expect("cache lock").get((offset, len)) {
            return Ok(v);
        }
        let mut buf = vec![0u8; usize::try_from(len).map_err(|_| Error::Format("range".into()))?];
        self.file.read_exact_at(&mut buf, offset)?;
        let v = Arc::new(buf);
        self.cache
            .lock()
            .expect("cache lock")
            .insert((offset, len), Arc::clone(&v));
        Ok(v)
    }

    /// A whole tensor's bytes.
    ///
    /// # Errors
    /// As [`Model::range`].
    pub fn data(&self, t: &Tensor) -> Result<Arc<Vec<u8>>> {
        self.range(t.offset, t.bytes)
    }

    /// An F32 tensor as values.
    ///
    /// # Errors
    /// As [`Model::range`].
    pub fn f32s(&self, t: &Tensor) -> Result<Vec<f32>> {
        let b = self.data(t)?;
        Ok(b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// The bytes of expert `e` of a 3-D routed expert tensor.
    ///
    /// # Errors
    /// As [`Model::range`].
    pub fn expert(&self, t: &Tensor, e: usize) -> Result<Arc<Vec<u8>>> {
        let per = t.bytes / t.dims[2];
        self.range(t.offset + per * e as u64, per)
    }

    /// The embedding row of `token`, as f32 (`token_embd` is F16). Not cached.
    ///
    /// # Errors
    /// [`Error::Format`] for a token outside the vocabulary, [`Error::Io`]
    /// when the read fails.
    pub fn embedding(&self, token: u32) -> Result<Vec<f32>> {
        if token as usize >= N_VOCAB {
            return Err(Error::Format(format!(
                "token {token} outside the vocabulary"
            )));
        }
        let rb = self.token_embd.row_bytes() as u64;
        let mut buf = vec![0u8; self.token_embd.row_bytes()];
        self.file
            .read_exact_at(&mut buf, self.token_embd.offset + rb * u64::from(token))?;
        Ok(buf
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| crate::quant::f16::to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_tables_match_the_c() {
        let kv: Vec<usize> = (0..N_LAYER).filter(|&l| kv_source(l)).collect();
        assert_eq!(kv, [2, 8, 14, 20]);
        let idx: Vec<usize> = (0..N_LAYER).filter(|&l| index_source(l)).collect();
        assert_eq!(idx, [2, 8, 14, 20, 24, 28, 32, 36]);
        assert_eq!(
            [
                owner(7),
                owner(8),
                owner(13),
                owner(14),
                owner(19),
                owner(20),
                owner(39)
            ],
            [0, 1, 1, 2, 2, 3, 3]
        );
        assert_eq!(
            [
                compress_ratio(1),
                compress_ratio(2),
                compress_ratio(19),
                compress_ratio(20)
            ],
            [0, 2, 2, 1]
        );
    }

    #[test]
    fn cache_evicts_least_recently_used() {
        let mut c = Cache {
            budget: 10,
            ..Cache::default()
        };
        c.insert((0, 4), Arc::new(vec![0; 4]));
        c.insert((10, 4), Arc::new(vec![1; 4]));
        assert!(c.get((0, 4)).is_some());
        c.insert((20, 4), Arc::new(vec![2; 4]));
        assert!(c.get((10, 4)).is_none(), "the older, unused entry goes");
        assert!(c.get((0, 4)).is_some());
        assert_eq!(c.bytes, 8);
        c.insert((30, 11), Arc::new(vec![3; 11]));
        assert!(
            c.get((30, 11)).is_none(),
            "larger than the budget: not kept"
        );
    }
}
