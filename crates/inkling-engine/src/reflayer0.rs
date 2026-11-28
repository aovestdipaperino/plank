//! Layer 0 of Inkling in scalar f32, over any weight source.
//!
//! The math follows llama.cpp's `inkling2.cpp::build_layer` for `il = 0`: a
//! sliding-window layer with no attention-residual query and no loop
//! messages, which starts residual block 0 (so `ffn_inp` is the attention
//! output with no residual add).

use std::ops::Range;

#[cfg(feature = "candle")]
use flint_engine::file::GgufFile;

use crate::config::InklingConfig;
use crate::layout::{Global, LayerTensor, global_name, name};
use crate::quant::GGML_Q8_0;
#[cfg(feature = "candle")]
use crate::quant::{GGML_NVFP4, read_rows, tensor_len};
use crate::refops::{
    clip, conv, q8_0_roundtrip, rel_index, rms_norm, round_f16, route, sigmoid, situ,
    softmax_with_sink,
};
use crate::weights::Weights;
use crate::{Result, err};

/// Where weights come from, so the same layer runs on the `Q8_0` file, the
/// unsloth file or a synthetic one.
pub trait WeightSource {
    /// Dequantized rows `rows` of the 2-D tensor `name` (row length is `ne0`).
    ///
    /// # Errors
    /// No such tensor, an unreadable type, or rows outside the tensor.
    fn rows(&self, name: &str, rows: Range<usize>) -> Result<Vec<f32>>;

    /// A whole tensor as f32 values.
    ///
    /// # Errors
    /// No such tensor or an unreadable type.
    fn f32s(&self, name: &str) -> Result<Vec<f32>>;

    /// `expert`'s matrix of 3-D tensor `prefix` (`prefix` without `.weight`)
    /// times `x`: `out[r] = sum_c W[r][c] * x[c]`.
    ///
    /// # Errors
    /// No such tensor, an unreadable type, or `x` of the wrong length.
    fn expert_matmul(&self, prefix: &str, expert: usize, x: &[f32]) -> Result<Vec<f32>>;

    /// [`Self::expert_matmul`] for several inputs at once, so a source can
    /// dequantize the expert's matrix once.
    ///
    /// # Errors
    /// As [`Self::expert_matmul`].
    fn expert_matmul_many(
        &self,
        prefix: &str,
        expert: usize,
        xs: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>> {
        xs.iter()
            .map(|x| self.expert_matmul(prefix, expert, x))
            .collect()
    }

    /// The ggml type `name` is stored as, when the source knows it. Only
    /// [`Emulate::q8_activations`] reads it.
    fn ggml_type(&self, _name: &str) -> Option<u32> {
        None
    }

    /// Whether the source holds `name` at all, for the one optional tensor
    /// (`exp_probs_b`). The default reads the tensor, so a source that can
    /// answer without reading should override it.
    fn has(&self, name: &str) -> bool {
        self.f32s(name).is_ok()
    }
}

/// llama.cpp CPU roundings to reproduce, for measuring how much of a
/// mismatch against the fixtures they explain. The reference itself runs
/// with none of them (the default).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Emulate {
    /// Round-trip every activation multiplied with a `Q8_0` weight through
    /// `Q8_0`, as ggml's CPU `mul_mat` does (the weight's `vec_dot_type`).
    pub q8_activations: bool,
    /// Round K, V and the attention bias to f16, as llama.cpp's CPU flash
    /// attention sees them: an f16 KV cache and the bias-plus-mask cast to
    /// f16 (`kq_mask_rel_pos`). Q stays f32: at the fixtures' llama.cpp
    /// commit F16's CPU `vec_dot_type` is F32 (`ggml_vec_dot_f16_f32`, which
    /// widens K and sums in f32 on ARM).
    pub f16_attention: bool,
}

/// Weights read straight from a mapped GGUF.
#[cfg(feature = "candle")]
#[derive(Debug)]
pub struct GgufSource<'a> {
    file: &'a GgufFile,
}

#[cfg(feature = "candle")]
impl<'a> GgufSource<'a> {
    #[must_use]
    pub fn new(file: &'a GgufFile) -> Self {
        Self { file }
    }

    pub(crate) fn info(&self, name: &str) -> Result<(&[u8], u32, Vec<usize>)> {
        let t = self.file.header.tensor(name)?;
        let dims = t
            .dims
            .iter()
            .map(|d| usize::try_from(*d).map_err(|_| err(format!("tensor {name} is too large"))))
            .collect::<Result<Vec<_>>>()?;
        // flint's `tensor_bytes` does not size Q8_0, so slice the mapping here
        let n = t
            .elements()
            .ok_or_else(|| err(format!("tensor {name} is too large")))?;
        let len = tensor_len(t.ggml_type, n)?;
        let all = self.file.mapped_file().bytes();
        let bytes = usize::try_from(t.offset)
            .ok()
            .zip(usize::try_from(len).ok())
            .and_then(|(start, len)| all.get(start..start.checked_add(len)?))
            .ok_or_else(|| err(format!("tensor {name} points outside the file")))?;
        Ok((bytes, t.ggml_type, dims))
    }

    /// The dequantized `[rows][cols]` matrix of one expert, with its shape.
    fn expert_matrix(&self, prefix: &str, expert: usize) -> Result<(Vec<f32>, usize, usize)> {
        let wname = format!("{prefix}.weight");
        let (bytes, ty, dims) = self.info(&wname)?;
        let [cols, rows, experts] = dims[..] else {
            return Err(err(format!("{wname} has shape {dims:?}, want 3-D")));
        };
        if expert >= experts {
            return Err(err(format!(
                "{wname} has {experts} experts, asked for {expert}"
            )));
        }
        if ty == GGML_NVFP4 {
            let w = self.file.nv_weight(prefix)?;
            return Ok((w.dequant(expert), rows, cols));
        }
        // rows of this expert in the flattened [cols, rows * experts] view
        let start = expert * rows;
        Ok((read_rows(bytes, ty, cols, start..start + rows)?, rows, cols))
    }
}

#[cfg(feature = "candle")]
impl WeightSource for GgufSource<'_> {
    fn rows(&self, name: &str, rows: Range<usize>) -> Result<Vec<f32>> {
        let (bytes, ty, dims) = self.info(name)?;
        let cols = *dims
            .first()
            .ok_or_else(|| err(format!("tensor {name} has no dims")))?;
        let total: usize = dims[1..].iter().product();
        if rows.end > total {
            return Err(err(format!(
                "tensor {name} has {total} rows, asked for {}..{}",
                rows.start, rows.end
            )));
        }
        read_rows(bytes, ty, cols, rows)
    }

    fn f32s(&self, name: &str) -> Result<Vec<f32>> {
        let (bytes, ty, dims) = self.info(name)?;
        read_rows(bytes, ty, dims.iter().product(), 0..1)
    }

    fn expert_matmul(&self, prefix: &str, expert: usize, x: &[f32]) -> Result<Vec<f32>> {
        Ok(self
            .expert_matmul_many(prefix, expert, &[x.to_vec()])?
            .remove(0))
    }

    fn expert_matmul_many(
        &self,
        prefix: &str,
        expert: usize,
        xs: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>> {
        let (m, rows, cols) = self.expert_matrix(prefix, expert)?;
        xs.iter()
            .map(|x| {
                if x.len() == cols {
                    Ok(matvec(&m, rows, cols, x))
                } else {
                    Err(err(format!(
                        "{prefix}.weight wants {cols} inputs, got {}",
                        x.len()
                    )))
                }
            })
            .collect()
    }

    fn ggml_type(&self, name: &str) -> Option<u32> {
        self.file.header.tensor(name).ok().map(|t| t.ggml_type)
    }

    fn has(&self, name: &str) -> bool {
        self.file.header.tensor(name).is_ok()
    }
}

/// How many rows each clip actually shrank (factor < 1), so a test can tell
/// whether a run exercised the clip at all.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClipCounts {
    /// Of the `tokens * heads` Q rows.
    pub q: usize,
    /// Of the `tokens * kv_heads` K rows.
    pub k: usize,
    /// Of the `tokens * heads` relative-bias query rows.
    pub rel: usize,
}

/// Layer 0's outputs, row-major in the flattening order of the matching ggml
/// tensor (`ne0` fastest), which is what the fixtures hold: `[token][...]` for
/// every field except `kq_b`, which is `[head][token][kv]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Layer0Out {
    /// The raw embedding rows, `[token][hidden]` (fixture `inp_embd`).
    pub inp_embd: Vec<f32>,
    /// The embedding after the RMS norm and before the `token_embd_norm`
    /// weight, `[token][hidden]`: llama.cpp's `norm` node, the fixture
    /// `tok_norm_out`.
    pub tok_rms: Vec<f32>,
    /// The layer input `x` (after the weight too), `[token][hidden]`: the
    /// first residual block.
    pub x: Vec<f32>,
    /// `[token][head][head_dim]`, after the clip.
    pub qcur: Vec<f32>,
    /// `[token][kv_head][head_dim]`, after the conv and the clip.
    pub kcur: Vec<f32>,
    /// `[token][kv_head][head_dim]`, after the conv and the norm.
    pub vcur: Vec<f32>,
    /// `[token][head][n_relative]`, after the clip.
    pub rcur: Vec<f32>,
    /// Rows of `qcur`, `kcur` and `rcur` the clip shrank.
    pub clipped: ClipCounts,
    /// `[head][token][kv]` over the `tokens.len()` live kv cells: ggml's
    /// `kq_b` without the padding cells. Masked cells hold `-sink[t, h]`, as
    /// in llama.cpp; the causal mask is applied only inside the softmax.
    pub kq_b: Vec<f32>,
    /// `[token][hidden]`.
    pub attn_out: Vec<f32>,
    /// `[token][hidden]`; equal to `attn_out` on layer 0.
    pub ffn_inp: Vec<f32>,
    /// `[token][hidden]`.
    pub ffn_out: Vec<f32>,
    /// `[token][hidden]`.
    pub l_out: Vec<f32>,
}

/// The post-clip Q, K, V and relative-bias rows that steps 6 to 8 read,
/// laid out as in [`Layer0Out`].
#[derive(Debug, Clone, Copy)]
pub struct Qkvr<'a> {
    pub qcur: &'a [f32],
    pub kcur: &'a [f32],
    pub vcur: &'a [f32],
    pub rcur: &'a [f32],
    /// A `[head][token][kv]` bias to use in place of the one built from
    /// `rcur` and the sinks (for feeding llama.cpp's own `kq_b`); `None` in
    /// the layer itself.
    pub kq_b: Option<&'a [f32]>,
}

/// What [`attn0_from`] returns: the attention bias and the attention output
/// (after the gate, `attn_output` and the post conv), laid out as in
/// [`Layer0Out`].
#[derive(Debug, Clone, PartialEq)]
pub struct Attn0Out {
    pub kq_b: Vec<f32>,
    pub attn_out: Vec<f32>,
}

/// `out[r] = sum_c m[r][c] * x[c]` for a `[rows][cols]` matrix.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the f64 accumulator is narrowed back to f32"
)]
pub(crate) fn matvec(m: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    (0..rows)
        .map(|r| {
            m[r * cols..(r + 1) * cols]
                .iter()
                .zip(x)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum::<f64>() as f32
        })
        .collect()
}

pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Flattens per-token rows into one `[token][...]` vector.
pub(crate) fn flat(rows: Vec<Vec<f32>>) -> Vec<f32> {
    rows.into_iter().flatten().collect()
}

/// Splits a `[token][width]` vector into per-token rows.
pub(crate) fn rows_of(v: &[f32], width: usize) -> Vec<Vec<f32>> {
    v.chunks(width).map(<[f32]>::to_vec).collect()
}

/// Layer 0's attention shape for `t_n` tokens, checked once.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Dims {
    pub(crate) t_n: usize,
    pub(crate) hid: usize,
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) hd: usize,
    pub(crate) n_rel: usize,
    pub(crate) n_conv: usize,
    /// The sliding window, which on a SWA layer is also the number of rows
    /// of the relative-bias table (llama.cpp: `n_extent = n_swa` there).
    pub(crate) extent: usize,
}

impl Dims {
    pub(crate) fn new(cfg: &InklingConfig, t_n: usize) -> Result<Self> {
        if t_n == 0 {
            return Err(err("layer0 needs at least one token"));
        }
        let d = Self {
            t_n,
            hid: cfg.hidden,
            heads: cfg.heads,
            kv_heads: cfg.kv_heads,
            hd: cfg.head_dim,
            n_rel: cfg.n_relative,
            n_conv: cfg.conv_len,
            extent: cfg.sliding_window,
        };
        if [d.hid, d.heads, d.hd, d.n_rel, d.n_conv].contains(&0) {
            return Err(err(
                "hidden, heads, head_dim, n_relative and conv_len must be non-zero",
            ));
        }
        if d.kv_heads == 0 || !d.heads.is_multiple_of(d.kv_heads) {
            return Err(err(format!(
                "{} heads do not group over {} kv heads",
                d.heads, d.kv_heads
            )));
        }
        // full-attention layers take three input norms and dynamic conv taps
        if !cfg.swa.first().copied().unwrap_or(false) {
            return Err(err("layer 0 is expected to be a sliding-window layer"));
        }
        if d.extent == 0 {
            return Err(err("the sliding window is empty"));
        }
        Ok(d)
    }

    pub(crate) fn q_w(&self) -> usize {
        self.heads * self.hd
    }

    pub(crate) fn kv_w(&self) -> usize {
        self.kv_heads * self.hd
    }
}

/// The weight source, the layer's config and the roundings to emulate.
struct Ctx<'a> {
    cfg: &'a InklingConfig,
    src: &'a dyn WeightSource,
    emu: Emulate,
}

impl Ctx<'_> {
    fn t0(&self, t: LayerTensor) -> String {
        name(self.cfg.layout, 0, t)
    }

    /// Whether the activation multiplied with `wname` is Q8_0-rounded.
    fn q8(&self, wname: &str) -> bool {
        self.emu.q8_activations && self.src.ggml_type(wname) == Some(GGML_Q8_0)
    }

    /// `y = W x` for every token row of `xs`, for a `[in, out]` weight
    /// stored as `out` rows of `in` values.
    fn project(&self, t: LayerTensor, out: usize, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let wname = self.t0(t);
        let cols = xs.first().map_or(0, Vec::len);
        let m = self.src.rows(&wname, 0..out)?;
        if m.len() != out * cols {
            return Err(err(format!(
                "{wname} holds {} values, want {out} x {cols}",
                m.len()
            )));
        }
        let q8 = self.q8(&wname);
        Ok(xs
            .iter()
            .map(|x| {
                if q8 {
                    let mut xq = x.clone();
                    q8_0_roundtrip(&mut xq);
                    matvec(&m, out, cols, &xq)
                } else {
                    matvec(&m, out, cols, x)
                }
            })
            .collect())
    }

    /// A whole tensor that must hold exactly `len` values.
    fn exact_named(&self, tname: &str, len: usize) -> Result<Vec<f32>> {
        let v = self.src.f32s(tname)?;
        if v.len() == len {
            Ok(v)
        } else {
            Err(err(format!("{tname} holds {} values, want {len}", v.len())))
        }
    }

    fn exact(&self, t: LayerTensor, len: usize) -> Result<Vec<f32>> {
        self.exact_named(&self.t0(t), len)
    }
}

/// Attention over the depth (llama.cpp `mix`): RMS-normalise each state
/// (eps 1e-6, no weight), score it against `query` scaled by
/// `1/sqrt(hidden)`, and return the softmax-weighted sum of the normalised
/// states.
#[expect(clippy::cast_precision_loss, reason = "hidden is a few thousand")]
pub(crate) fn mix(states: &[&[f32]], query: &[f32]) -> Vec<f32> {
    let hidden = query.len();
    let normed: Vec<Vec<f32>> = states
        .iter()
        .map(|s| {
            let mut v = s.to_vec();
            rms_norm(&mut v, None, 1e-6);
            v
        })
        .collect();
    let scale = 1.0 / (hidden as f32).sqrt();
    let mut scores: Vec<f32> = normed.iter().map(|s| dot(s, query) * scale).collect();
    let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for s in &mut scores {
        *s = (*s - m).exp();
        sum += *s;
    }
    let mut out = vec![0.0f32; hidden];
    for (s, p) in normed.iter().zip(&scores) {
        for (o, v) in out.iter_mut().zip(s) {
            *o += p / sum * v;
        }
    }
    out
}

/// Step 6: the relative bias gathered by distance minus the sink,
/// `[head][token][kv]`. `table` is `[distance][n_rel]` for distances below
/// the window; farther (and future) cells get only `-sink`.
fn kq_bias(d: &Dims, table: &[f32], rcur: &[f32], sinks: &[f32]) -> Vec<f32> {
    let (t_n, heads, n_rel) = (d.t_n, d.heads, d.n_rel);
    let idx = rel_index(t_n, t_n, d.extent);
    let mut kq_b = vec![0.0f32; heads * t_n * t_n];
    for t in 0..t_n {
        for h in 0..heads {
            let rr = &rcur[(t * heads + h) * n_rel..(t * heads + h + 1) * n_rel];
            let sink = sinks[t * heads + h];
            for kv in 0..t_n {
                let row = idx[t * t_n + kv] as usize;
                let bias = if row < d.extent {
                    dot(&table[row * n_rel..(row + 1) * n_rel], rr)
                } else {
                    0.0
                };
                kq_b[(h * t_n + t) * t_n + kv] = bias - sink;
            }
        }
    }
    kq_b
}

/// Step 7, weight free: causal sliding-window attention with a zero-logit
/// sink. Token `t` attends to `kv` in `t - (extent - 1) ..= t`; the bias is
/// added unscaled. Returns `[token][head][head_dim]`.
#[expect(clippy::cast_precision_loss, reason = "head_dim is 128")]
fn attend(d: &Dims, q: &[f32], k: &[f32], v: &[f32], bias: &[f32]) -> Vec<f32> {
    let (t_n, heads, kv_heads, hd) = (d.t_n, d.heads, d.kv_heads, d.hd);
    let group = heads / kv_heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut attn = vec![0.0f32; t_n * heads * hd];
    for t in 0..t_n {
        for h in 0..heads {
            let kh = h / group;
            let qv = &q[(t * heads + h) * hd..(t * heads + h + 1) * hd];
            let lo = t.saturating_sub(d.extent - 1);
            let mut scores: Vec<f32> = (lo..=t)
                .map(|kv| {
                    let kk = &k[(kv * kv_heads + kh) * hd..(kv * kv_heads + kh + 1) * hd];
                    dot(qv, kk) * scale + bias[(h * t_n + t) * t_n + kv]
                })
                .collect();
            softmax_with_sink(&mut scores);
            let out = &mut attn[(t * heads + h) * hd..(t * heads + h + 1) * hd];
            for (p, kv) in scores.iter().zip(lo..=t) {
                let vv = &v[(kv * kv_heads + kh) * hd..(kv * kv_heads + kh + 1) * hd];
                for (oi, vi) in out.iter_mut().zip(vv) {
                    *oi += p * vi;
                }
            }
        }
    }
    attn
}

/// Step 2: the attention input norm (one input for Q, K and V on a SWA layer).
fn attn_input(cx: &Ctx<'_>, d: &Dims, x: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
    let attn_norm = cx.exact(LayerTensor::AttnNorm, d.hid)?;
    Ok(x.iter()
        .map(|r| {
            let mut v = r.clone();
            rms_norm(&mut v, Some(&attn_norm), cx.cfg.rms_eps);
            v
        })
        .collect())
}

/// Steps 3 to 5's outputs, laid out as in [`Layer0Out`].
struct Projected {
    qcur: Vec<f32>,
    kcur: Vec<f32>,
    vcur: Vec<f32>,
    rcur: Vec<f32>,
    clipped: ClipCounts,
}

/// Steps 3 to 5: projections, convs, clips and the V norm.
fn qkvr_stage(cx: &Ctx<'_>, d: &Dims, attn_in: &[Vec<f32>]) -> Result<Projected> {
    let cfg = cx.cfg;
    let (heads, hd, n_rel, n_conv) = (d.heads, d.hd, d.n_rel, d.n_conv);
    let (q_w, kv_w) = (d.q_w(), d.kv_w());
    let mut qcur = flat(cx.project(LayerTensor::AttnQ, q_w, attn_in)?);
    let k_raw = flat(cx.project(LayerTensor::AttnK, kv_w, attn_in)?);
    let v_raw = flat(cx.project(LayerTensor::AttnV, kv_w, attn_in)?);
    let mut rcur = flat(cx.project(LayerTensor::AttnRel, n_rel * heads, attn_in)?);
    let k_taps = cx.exact(LayerTensor::AttnKConv, kv_w * n_conv)?;
    let v_taps = cx.exact(LayerTensor::AttnVConv, kv_w * n_conv)?;
    let mut kcur = conv(&k_raw, kv_w, d.t_n, &k_taps, n_conv);
    let mut vcur = conv(&v_raw, kv_w, d.t_n, &v_taps, n_conv);
    let q_clip = cx.exact(LayerTensor::AttnQClip, q_w)?;
    let rel_clip = cx.exact(LayerTensor::AttnRelClip, n_rel * heads)?;
    let mut clipped = ClipCounts::default();
    for (i, row) in qcur.chunks_mut(hd).enumerate() {
        let h = i % heads;
        if clip(row, Some(&q_clip[h * hd..(h + 1) * hd]), cfg.qk_clip) < 1.0 {
            clipped.q += 1;
        }
    }
    for row in kcur.chunks_mut(hd) {
        if clip(row, None, cfg.qk_clip) < 1.0 {
            clipped.k += 1;
        }
    }
    for row in vcur.chunks_mut(hd) {
        rms_norm(row, None, cfg.rms_eps);
    }
    for (i, row) in rcur.chunks_mut(n_rel).enumerate() {
        let h = i % heads;
        let scale = &rel_clip[h * n_rel..(h + 1) * n_rel];
        if clip(row, Some(scale), cfg.relative_clip) < 1.0 {
            clipped.rel += 1;
        }
    }
    Ok(Projected {
        qcur,
        kcur,
        vcur,
        rcur,
        clipped,
    })
}

/// Steps 6 to 8: the bias (with the sink projection), the attention, the
/// output gate, `attn_output` and the post conv. Shared by [`layer0_with`]
/// and [`attn0_from`], so the isolated check runs the same code.
fn attn_stage(cx: &Ctx<'_>, d: &Dims, attn_in: &[Vec<f32>], r: Qkvr<'_>) -> Result<Attn0Out> {
    let (heads, hid, n_rel) = (d.heads, d.hid, d.n_rel);
    let q_w = d.q_w();
    let sinks = flat(cx.project(LayerTensor::AttnSinkProj, heads, attn_in)?);
    let table = cx.exact(LayerTensor::AttnRelBias, n_rel * d.extent)?;
    let kq_b = match r.kq_b {
        Some(b) => b.to_vec(),
        None => kq_bias(d, &table, r.rcur, &sinks),
    };

    let f16 = |v: &[f32]| -> Vec<f32> {
        if cx.emu.f16_attention {
            v.iter().map(|x| round_f16(*x)).collect()
        } else {
            v.to_vec()
        }
    };
    let mut attn = attend(d, r.qcur, &f16(r.kcur), &f16(r.vcur), &f16(&kq_b));

    let gate = flat(cx.project(LayerTensor::AttnGate, q_w, attn_in)?);
    for (oi, g) in attn.iter_mut().zip(&gate) {
        *oi *= sigmoid(*g);
    }
    let proj = flat(cx.project(LayerTensor::AttnOutput, hid, &rows_of(&attn, q_w))?);
    let post_taps = cx.exact(LayerTensor::AttnPostConv, hid * d.n_conv)?;
    let attn_out = conv(&proj, hid, d.t_n, &post_taps, d.n_conv);
    Ok(Attn0Out { kq_b, attn_out })
}

/// Runs layer 0 over `tokens` (one sequence starting at position 0).
///
/// # Errors
/// A token outside the vocabulary, an empty prompt, a missing tensor, or a
/// tensor whose size does not match the config.
pub fn layer0(w: &Weights, src: &dyn WeightSource, tokens: &[i32]) -> Result<Layer0Out> {
    layer0_with(w, src, tokens, Emulate::default())
}

/// The embedding rows of `tokens`, one `hidden`-wide row per token, read from
/// the source row by row (never the whole table). Shared with the Metal path.
pub(crate) fn embed_rows(
    cfg: &InklingConfig,
    src: &dyn WeightSource,
    tokens: &[i32],
) -> Result<Vec<Vec<f32>>> {
    let hid = cfg.hidden;
    let mut rows = Vec::with_capacity(tokens.len());
    for &tok in tokens {
        let id = usize::try_from(tok)
            .ok()
            .filter(|id| *id < cfg.vocab_padded)
            .ok_or_else(|| err(format!("token {tok} is outside the vocabulary")))?;
        let row = src.rows(global_name(Global::TokenEmbd), id..id + 1)?;
        if row.len() != hid {
            return Err(err(format!(
                "embedding row holds {}, want {hid}",
                row.len()
            )));
        }
        rows.push(row);
    }
    Ok(rows)
}

/// [`layer0`] with llama.cpp CPU roundings emulated, for measurements.
///
/// # Errors
/// As [`layer0`].
pub fn layer0_with(
    w: &Weights,
    src: &dyn WeightSource,
    tokens: &[i32],
    emu: Emulate,
) -> Result<Layer0Out> {
    run(&w.cfg, src, tokens, emu)
}

/// [`layer0_with`] over a bare config, so tests can run it on a synthetic one.
pub(crate) fn run(
    cfg: &InklingConfig,
    src: &dyn WeightSource,
    tokens: &[i32],
    emu: Emulate,
) -> Result<Layer0Out> {
    let cx = Ctx { cfg, src, emu };
    let d = Dims::new(cfg, tokens.len())?;
    let hid = d.hid;

    // 1. embedding rows, then the token-embedding norm
    let embd = embed_rows(cfg, src, tokens)?;
    let tok_norm_w = cx.exact_named(global_name(Global::TokenEmbdNorm), hid)?;
    let tok_rms: Vec<Vec<f32>> = embd
        .iter()
        .map(|e| {
            let mut v = e.clone();
            rms_norm(&mut v, None, cfg.rms_eps);
            v
        })
        .collect();
    let x: Vec<Vec<f32>> = tok_rms
        .iter()
        .map(|r| r.iter().zip(&tok_norm_w).map(|(v, g)| v * g).collect())
        .collect();

    // 2-5
    let attn_in = attn_input(&cx, &d, &x)?;
    let Projected {
        qcur,
        kcur,
        vcur,
        rcur,
        clipped,
    } = qkvr_stage(&cx, &d, &attn_in)?;

    // 6-8
    let Attn0Out { kq_b, attn_out } = attn_stage(
        &cx,
        &d,
        &attn_in,
        Qkvr {
            qcur: &qcur,
            kcur: &kcur,
            vcur: &vcur,
            rcur: &rcur,
            kq_b: None,
        },
    )?;

    // 9. layer 0 starts residual block 0: no residual add
    let ffn_inp = attn_out.clone();
    let x = flat(x);

    // 10-13. the FFN half
    let ffn_out = ffn_stage(&cx, &x, &ffn_inp)?;
    let l_out: Vec<f32> = ffn_inp.iter().zip(&ffn_out).map(|(a, b)| a + b).collect();

    Ok(Layer0Out {
        inp_embd: flat(embd),
        tok_rms: flat(tok_rms),
        x,
        qcur,
        kcur,
        vcur,
        rcur,
        clipped,
        kq_b,
        attn_out,
        ffn_inp,
        ffn_out,
        l_out,
    })
}

/// Layer 0's steps 6 to 8 alone, from the first residual block `x`
/// (`[token][hidden]`, which the gate and sink projections read through the
/// attention norm) and given post-clip Q, K, V and relative rows. Lets a test
/// feed llama.cpp's own `Qcur`/`Kcur`/`Vcur`/`Rcur` to tell attention error
/// from error carried in from the projections.
///
/// # Errors
/// Inputs whose lengths do not match `x`'s token count and the config, a
/// non-SWA layer 0, a missing tensor, or a tensor of the wrong size.
pub fn attn0_from(
    w: &Weights,
    src: &dyn WeightSource,
    x: &[f32],
    r: Qkvr<'_>,
    emu: Emulate,
) -> Result<Attn0Out> {
    attn_from_cfg(&w.cfg, src, x, r, emu)
}

fn attn_from_cfg(
    cfg: &InklingConfig,
    src: &dyn WeightSource,
    x: &[f32],
    r: Qkvr<'_>,
    emu: Emulate,
) -> Result<Attn0Out> {
    let hid = cfg.hidden;
    if hid == 0 || !x.len().is_multiple_of(hid) {
        return Err(err(format!(
            "attn0_from wants a [token][{hid}] x, got {} values",
            x.len()
        )));
    }
    let d = Dims::new(cfg, x.len() / hid)?;
    let want = [
        ("qcur", r.qcur.len(), d.t_n * d.q_w()),
        ("kcur", r.kcur.len(), d.t_n * d.kv_w()),
        ("vcur", r.vcur.len(), d.t_n * d.kv_w()),
        ("rcur", r.rcur.len(), d.t_n * d.heads * d.n_rel),
        (
            "kq_b",
            r.kq_b.map_or(d.heads * d.t_n * d.t_n, <[f32]>::len),
            d.heads * d.t_n * d.t_n,
        ),
    ];
    for (label, got, len) in want {
        if got != len {
            return Err(err(format!("{label} holds {got} values, want {len}")));
        }
    }
    let cx = Ctx { cfg, src, emu };
    let attn_in = attn_input(&cx, &d, &rows_of(x, hid))?;
    attn_stage(&cx, &d, &attn_in, r)
}

/// Layer 0's FFN half alone: `ffn_out` from the first residual block `x`
/// and `ffn_inp`, both `[token][hidden]`. Lets a test feed llama.cpp's own
/// `ffn_inp` to tell FFN error from error carried in from attention.
///
/// # Errors
/// Inputs of different or non-row lengths, a missing tensor, or a tensor
/// whose size does not match the config.
pub fn ffn0(
    w: &Weights,
    src: &dyn WeightSource,
    x: &[f32],
    ffn_inp: &[f32],
    emu: Emulate,
) -> Result<Vec<f32>> {
    ffn_stage(
        &Ctx {
            cfg: &w.cfg,
            src,
            emu,
        },
        x,
        ffn_inp,
    )
}

/// Layer 0's router choices alone: per token, the `(expert, weight)` pairs
/// the FFN half would use, from `x` and `ffn_inp` as in [`ffn0`]. Lets a test
/// compare two files' expert choices before blaming their expert weights.
///
/// # Errors
/// As [`ffn0`].
pub fn router0(
    w: &Weights,
    src: &dyn WeightSource,
    x: &[f32],
    ffn_inp: &[f32],
    emu: Emulate,
) -> Result<Vec<Vec<(usize, f32)>>> {
    let cx = Ctx {
        cfg: &w.cfg,
        src,
        emu,
    };
    Ok(ffn_route(&cx, x, ffn_inp)?.1)
}

/// Steps 10 and 11: the normed FFN input per token and the router's picks.
type Routed = (Vec<Vec<f32>>, Vec<Vec<(usize, f32)>>);

fn ffn_route(cx: &Ctx<'_>, x: &[f32], ffn_inp: &[f32]) -> Result<Routed> {
    let c = cx.cfg;
    let hid = c.hidden;
    if x.len() != ffn_inp.len() || hid == 0 || !x.len().is_multiple_of(hid) {
        return Err(err(format!(
            "ffn0 wants two [token][{hid}] inputs, got {} and {} values",
            x.len(),
            ffn_inp.len()
        )));
    }
    let t_n = x.len() / hid;

    // 10. depth mix over [x, ffn_inp], then the FFN norm
    let res_q = cx.exact(LayerTensor::FfnResQuery, hid)?;
    let ffn_norm = cx.exact(LayerTensor::FfnNorm, hid)?;
    let hs: Vec<Vec<f32>> = (0..t_n)
        .map(|t| {
            let span = t * hid..(t + 1) * hid;
            let mut m = mix(&[&x[span.clone()], &ffn_inp[span]], &res_q);
            rms_norm(&mut m, Some(&ffn_norm), c.rms_eps);
            m
        })
        .collect();

    // 11. router. `exp_probs_b` is optional in llama.cpp
    //     (`TENSOR_NOT_REQUIRED`) and `route` counts a missing entry as 0, so
    //     an absent tensor means the unbiased router, the same as all zeros.
    //     A tensor that is present must still hold one value per expert.
    let router = cx.project(LayerTensor::FfnGateInp, c.experts, &hs)?;
    let bias_name = cx.t0(LayerTensor::ExpProbsBias);
    let bias = if cx.src.has(&bias_name) {
        cx.exact_named(&bias_name, c.experts)?
    } else {
        Vec::new()
    };
    let picks: Vec<Vec<(usize, f32)>> = router
        .iter()
        .map(|l| route(l, &bias, c.experts_used, c.weights_scale))
        .collect();
    Ok((hs, picks))
}

fn ffn_stage(cx: &Ctx<'_>, x: &[f32], ffn_inp: &[f32]) -> Result<Vec<f32>> {
    let c = cx.cfg;
    let hid = c.hidden;
    let n_conv = c.conv_len;
    let (hs, picks) = ffn_route(cx, x, ffn_inp)?;
    let t_n = hs.len();

    // 12. experts: tokens grouped by expert so each matrix is read once
    let gu_name = cx.t0(LayerTensor::FfnGateUpExps);
    let down_name = cx.t0(LayerTensor::FfnDownExps);
    let gu_prefix = gu_name.trim_end_matches(".weight");
    let down_prefix = down_name.trim_end_matches(".weight");
    let (q8_gu, q8_down) = (cx.q8(&gu_name), cx.q8(&down_name));
    let ff = c.expert_ffn;
    let mut moe = vec![0.0f32; t_n * hid];
    for e in 0..c.experts {
        let users: Vec<(usize, f32)> = picks
            .iter()
            .enumerate()
            .filter_map(|(t, p)| p.iter().find(|(id, _)| *id == e).map(|(_, wt)| (t, *wt)))
            .collect();
        if users.is_empty() {
            continue;
        }
        let ins: Vec<Vec<f32>> = users
            .iter()
            .map(|(t, _)| {
                let mut v = hs[*t].clone();
                if q8_gu {
                    q8_0_roundtrip(&mut v);
                }
                v
            })
            .collect();
        let gus = cx.src.expert_matmul_many(gu_prefix, e, &ins)?;
        let acts = gus
            .iter()
            .map(|gu| {
                if gu.len() != 2 * ff {
                    return Err(err(format!(
                        "{gu_name} gives {}, want {}",
                        gu.len(),
                        2 * ff
                    )));
                }
                let mut act: Vec<f32> = (0..ff)
                    .map(|i| situ(gu[i], gu[ff + i], c.situ_beta, c.situ_linear_beta))
                    .collect();
                if q8_down {
                    q8_0_roundtrip(&mut act);
                }
                Ok(act)
            })
            .collect::<Result<Vec<_>>>()?;
        let downs = cx.src.expert_matmul_many(down_prefix, e, &acts)?;
        for ((t, wt), d) in users.iter().zip(&downs) {
            if d.len() != hid {
                return Err(err(format!("{down_name} gives {}, want {hid}", d.len())));
            }
            for (m, v) in moe[t * hid..(t + 1) * hid].iter_mut().zip(d) {
                *m += wt * v;
            }
        }
    }

    // 13. the post conv
    let ffn_taps = cx.exact(LayerTensor::FfnPostConv, hid * n_conv)?;
    Ok(conv(&moe, hid, t_n, &ffn_taps, n_conv))
}

#[cfg(any(test, feature = "testgguf"))]
pub(crate) mod synth {
    use std::collections::HashMap;
    use std::ops::Range;

    use super::{LayerTensor, Result, WeightSource, err, matvec, name};
    use crate::config::Layout;

    /// Tensors as `(dims with ne0 first, values)`, in memory.
    pub(crate) struct Synth {
        pub(crate) t: HashMap<String, (Vec<usize>, Vec<f32>)>,
    }

    impl Synth {
        pub(crate) fn get(&self, name: &str) -> Result<&(Vec<usize>, Vec<f32>)> {
            self.t
                .get(name)
                .ok_or_else(|| err(format!("no tensor {name}")))
        }

        pub(crate) fn set(&mut self, name: &str, dims: &[usize], v: Vec<f32>) {
            assert_eq!(dims.iter().product::<usize>(), v.len(), "{name}");
            self.t.insert(name.to_owned(), (dims.to_vec(), v));
        }

        #[cfg_attr(
            not(test),
            expect(dead_code, reason = "only the layer-0 tests set one tensor")
        )]
        pub(crate) fn set0(&mut self, t: LayerTensor, dims: &[usize], v: Vec<f32>) {
            self.set(&name(Layout::Mainline, 0, t), dims, v);
        }
    }

    impl WeightSource for Synth {
        fn rows(&self, name: &str, rows: Range<usize>) -> Result<Vec<f32>> {
            let (dims, data) = self.get(name)?;
            let cols = dims[0];
            data.get(rows.start * cols..rows.end * cols)
                .map(<[f32]>::to_vec)
                .ok_or_else(|| err(format!("{name}: rows {rows:?} out of range")))
        }

        fn f32s(&self, name: &str) -> Result<Vec<f32>> {
            Ok(self.get(name)?.1.clone())
        }

        fn expert_matmul(&self, prefix: &str, expert: usize, x: &[f32]) -> Result<Vec<f32>> {
            let (dims, data) = self.get(&format!("{prefix}.weight"))?;
            let [cols, rows, experts] = dims[..] else {
                return Err(err("want a 3-D expert tensor"));
            };
            if expert >= experts || x.len() != cols {
                return Err(err("expert or input out of range"));
            }
            let m = &data[expert * rows * cols..(expert + 1) * rows * cols];
            Ok(matvec(m, rows, cols, x))
        }

        fn has(&self, name: &str) -> bool {
            self.t.contains_key(name)
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::config::Layout;

    pub(crate) use super::synth::*;

    /// A tiny SWA layer 0: hidden 4, two heads of width 2 over one kv head,
    /// two relative channels, two experts (one used), conv length 2. The
    /// clip thresholds are high enough that nothing clips by default.
    pub(crate) fn tiny_cfg() -> InklingConfig {
        InklingConfig {
            layout: Layout::Mainline,
            physical_layers: 1,
            hidden: 4,
            heads: 2,
            kv_heads: 1,
            head_dim: 2,
            experts: 2,
            experts_used: 1,
            expert_ffn: 2,
            vocab_padded: 4,
            vocab: 4,
            rms_eps: 1e-6,
            qk_clip: 100.0,
            relative_clip: 50.0,
            n_relative: 2,
            relative_extent: 8,
            sliding_window: 8,
            swa: vec![true],
            conv_len: 2,
            attn_res_block: 1,
            situ_beta: 4.0,
            situ_linear_beta: 25.0,
            weights_scale: 1.0,
            softcap: 30.0,
            log_scale_floor: 8192,
            log_scale_alpha: 0.1,
            loop_start: 0,
            loop_end: 1,
            passes: 1,
            gate_rank: 1,
            context_length: 64,
            slots: 1,
        }
    }

    /// Small deterministic values in [-0.5, 0.5].
    #[expect(clippy::cast_precision_loss, reason = "tiny indices")]
    fn vals(n: usize, salt: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 37 + salt * 11) % 17) as f32 / 16.0 - 0.5)
            .collect()
    }

    /// Every tensor layer 0 reads, sized from `c`: norm and clip weights are
    /// ones, the rest small deterministic values.
    pub(crate) fn synth(c: &InklingConfig) -> Synth {
        use LayerTensor as T;
        let (hid, q_w, kv_w) = (c.hidden, c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let (n_rel, heads, n_conv, ex, ff) =
            (c.n_relative, c.heads, c.conv_len, c.experts, c.expert_ffn);
        let mut s = Synth { t: HashMap::new() };
        s.set(
            global_name(Global::TokenEmbd),
            &[hid, c.vocab_padded],
            vals(hid * c.vocab_padded, 1),
        );
        s.set(global_name(Global::TokenEmbdNorm), &[hid], vec![1.0; hid]);
        let ones = [
            (T::AttnNorm, hid),
            (T::FfnNorm, hid),
            (T::AttnQClip, q_w),
            (T::AttnRelClip, n_rel * heads),
        ];
        for (t, n) in ones {
            s.set0(t, &[n], vec![1.0; n]);
        }
        let mats = [
            (T::AttnQ, hid, q_w),
            (T::AttnK, hid, kv_w),
            (T::AttnV, hid, kv_w),
            (T::AttnRel, hid, n_rel * heads),
            (T::AttnSinkProj, hid, heads),
            (T::AttnGate, hid, q_w),
            (T::AttnOutput, q_w, hid),
            (T::FfnGateInp, hid, ex),
        ];
        for (salt, (t, cols, rows)) in mats.into_iter().enumerate() {
            s.set0(t, &[cols, rows], vals(cols * rows, salt + 2));
        }
        let vecs = [
            (T::AttnKConv, kv_w * n_conv),
            (T::AttnVConv, kv_w * n_conv),
            (T::AttnPostConv, hid * n_conv),
            (T::AttnRelBias, n_rel * c.sliding_window),
            (T::FfnResQuery, hid),
            (T::ExpProbsBias, ex),
            (T::FfnPostConv, hid * n_conv),
        ];
        for (salt, (t, n)) in vecs.into_iter().enumerate() {
            s.set0(t, &[n], vals(n, salt + 20));
        }
        s.set0(
            T::FfnGateUpExps,
            &[hid, 2 * ff, ex],
            vals(hid * 2 * ff * ex, 30),
        );
        s.set0(T::FfnDownExps, &[ff, hid, ex], vals(ff * hid * ex, 31));
        s
    }

    fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
    }

    #[test]
    fn mix_weights_the_normalised_states_by_a_softmax_of_scaled_scores() {
        // [3, 0] and [0, 4] normalise to [sqrt 2, 0] and [0, sqrt 2]; with
        // the 1/sqrt(2) scale the scores are q0 and q1, so q = [ln 3, 0]
        // weights them 3/4 and 1/4
        let out = mix(&[&[3.0, 0.0], &[0.0, 4.0]], &[3f32.ln(), 0.0]);
        let r2 = 2f32.sqrt();
        assert!(close(&out, &[0.75 * r2, 0.25 * r2], 1e-5), "{out:?}");
    }

    #[test]
    fn matvec_multiplies_each_row_with_the_input() {
        let m = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(matvec(&m, 3, 2, &[2.0, 1.0]), vec![4.0, 10.0, 16.0]);
    }

    fn one_channel(t_n: usize, extent: usize) -> Dims {
        Dims {
            t_n,
            hid: 1,
            heads: 1,
            kv_heads: 1,
            hd: 1,
            n_rel: 1,
            n_conv: 1,
            extent,
        }
    }

    #[test]
    fn attend_with_a_window_of_two_sees_only_the_last_two_tokens() {
        // zero logits everywhere: each visible kv and the sink weigh the same
        let v = [1.0f32, 2.0, 3.0, 4.0];
        let (q, bias) = ([0.0f32; 4], [0.0f32; 16]);
        let out = attend(&one_channel(4, 2), &q, &v, &v, &bias);
        assert!(
            close(&out, &[0.5, 1.0, 5.0 / 3.0, 7.0 / 3.0], 1e-6),
            "{out:?}"
        );
        // the whole prompt in the window: token 3 averages all four
        let out = attend(&one_channel(4, 4), &q, &v, &v, &bias);
        assert!((out[3] - 2.0).abs() < 1e-6, "{out:?}");
    }

    #[test]
    fn kq_bias_gathers_by_distance_and_leaves_far_cells_with_only_the_sink() {
        // window 2: distance 0 -> 10 * r, distance 1 -> 20 * r, farther or
        // future -> 0; then minus the token's sink
        let d = one_channel(3, 2);
        let b = kq_bias(&d, &[10.0, 20.0], &[1.0, 2.0, 3.0], &[0.5, 1.0, 1.5]);
        #[rustfmt::skip]
        let want = [
            10.0 - 0.5, -0.5, -0.5,
            40.0 - 1.0, 20.0 - 1.0, -1.0,
            -1.5, 60.0 - 1.5, 30.0 - 1.5,
        ];
        assert_eq!(b, want);
    }

    #[test]
    fn layer0_window_of_two_changes_only_the_tokens_past_it() {
        let wide = tiny_cfg();
        let mut narrow = tiny_cfg();
        narrow.sliding_window = 2;
        let mut src_w = synth(&wide);
        let mut src_n = synth(&narrow);
        // a zero relative table so the two configs differ only in the window
        src_w.set0(LayerTensor::AttnRelBias, &[2 * 8], vec![0.0; 16]);
        src_n.set0(LayerTensor::AttnRelBias, &[2 * 2], vec![0.0; 4]);
        let toks = [0, 1, 2, 3];
        let a = run(&wide, &src_w, &toks, Emulate::default()).unwrap();
        let b = run(&narrow, &src_n, &toks, Emulate::default()).unwrap();
        assert_eq!(a.qcur, b.qcur);
        // tokens 0 and 1 see at most two kv cells either way (post conv
        // reaches one token back, still inside)
        assert_eq!(a.attn_out[..8], b.attn_out[..8]);
        for t in 2..4 {
            assert!(
                !close(
                    &a.attn_out[t * 4..t * 4 + 4],
                    &b.attn_out[t * 4..t * 4 + 4],
                    1e-6
                ),
                "token {t} should lose kv cells under a window of 2"
            );
        }
    }

    #[test]
    fn a_zero_embedding_gives_all_zero_outputs() {
        let c = tiny_cfg();
        let mut s = synth(&c);
        s.set(global_name(Global::TokenEmbd), &[4, 4], vec![0.0; 16]);
        let out = run(&c, &s, &[0, 3], Emulate::default()).unwrap();
        // a zero row normalises to zero, so every projection, the sinks, the
        // attention, the router input and the experts stay at zero
        let fields = [
            &out.x,
            &out.qcur,
            &out.kcur,
            &out.vcur,
            &out.rcur,
            &out.kq_b,
            &out.attn_out,
            &out.ffn_out,
            &out.l_out,
        ];
        for f in fields {
            assert!(f.iter().all(|v| *v == 0.0), "{f:?}");
        }
        assert_eq!(out.clipped, ClipCounts::default());
        assert_eq!(out.kq_b.len(), 2 * 2 * 2);
    }

    #[test]
    fn clip_thresholds_and_per_head_scales_reach_the_right_rows() {
        let mut c = tiny_cfg();
        // distinct thresholds, so swapping them fails
        c.qk_clip = 1.5;
        c.relative_clip = 0.75;
        let mut s = synth(&c);
        // positive embeddings and constant weights: every raw row is large
        let embd: Vec<f32> = (0..16u8).map(|i| 1.0 + f32::from(i)).collect();
        s.set(global_name(Global::TokenEmbd), &[4, 4], embd);
        s.set0(LayerTensor::AttnQ, &[4, 4], vec![10.0; 16]);
        s.set0(LayerTensor::AttnK, &[4, 2], vec![10.0; 8]);
        s.set0(LayerTensor::AttnRel, &[4, 4], vec![10.0; 16]);
        s.set0(LayerTensor::AttnKConv, &[4], vec![0.0; 4]);
        // head 0 keeps its Q rows, head 1's scale zeroes them (factor 1)
        s.set0(LayerTensor::AttnQClip, &[4], vec![1.0, 1.0, 0.0, 0.0]);
        let out = run(&c, &s, &[0, 1, 2], Emulate::default()).unwrap();
        let norm = |r: &[f32]| r.iter().map(|v| v * v).sum::<f32>().sqrt();
        for t in 0..3 {
            let q = &out.qcur[t * 4..t * 4 + 4];
            assert!((norm(&q[..2]) - 1.5).abs() < 1e-4, "{q:?}");
            assert_eq!(&q[2..], &[0.0, 0.0]);
            assert!((norm(&out.kcur[t * 2..t * 2 + 2]) - 1.5).abs() < 1e-4);
            for h in 0..2 {
                let r = &out.rcur[(t * 2 + h) * 2..(t * 2 + h + 1) * 2];
                assert!((norm(r) - 0.75).abs() < 1e-4, "{r:?}");
            }
        }
        assert_eq!(out.clipped, ClipCounts { q: 3, k: 3, rel: 6 });
    }

    #[test]
    fn layer0_reports_bad_configs_and_tokens_as_errors() {
        let c = tiny_cfg();
        let s = synth(&c);
        let e = |c: &InklingConfig, toks: &[i32]| run(c, &s, toks, Emulate::default()).unwrap_err();
        let mut full = c.clone();
        full.swa[0] = false;
        assert!(e(&full, &[0]).0.contains("sliding-window"));
        let mut zero = c.clone();
        zero.hidden = 0;
        assert!(e(&zero, &[0]).0.contains("non-zero"));
        let mut zero = c.clone();
        zero.head_dim = 0;
        assert!(e(&zero, &[0]).0.contains("non-zero"));
        let mut empty = c.clone();
        empty.sliding_window = 0;
        assert!(e(&empty, &[0]).0.contains("window"));
        assert!(e(&c, &[4]).0.contains("token 4"));
        assert!(e(&c, &[-1]).0.contains("token -1"));
        assert!(e(&c, &[]).0.contains("at least one token"));
    }

    #[test]
    fn a_missing_exp_probs_b_is_the_unbiased_router_and_a_short_one_an_error() {
        let c = tiny_cfg();
        let bias = name(Layout::Mainline, 0, LayerTensor::ExpProbsBias);
        let mut zeros = synth(&c);
        zeros.set(&bias, &[2], vec![0.0; 2]);
        let mut missing = synth(&c);
        missing.t.remove(&bias);
        let toks = [0, 1, 2];
        let a = run(&c, &zeros, &toks, Emulate::default()).unwrap();
        let b = run(&c, &missing, &toks, Emulate::default()).unwrap();
        assert_eq!(a.ffn_out, b.ffn_out);
        let mut short = synth(&c);
        short.set(&bias, &[1], vec![0.0]);
        let e = run(&c, &short, &toks, Emulate::default()).unwrap_err();
        assert!(e.0.contains("exp_probs_b"), "{e}");
    }

    #[test]
    fn attn_from_given_rows_runs_the_same_steps_as_the_layer() {
        let cfg = tiny_cfg();
        let src = synth(&cfg);
        let out = run(&cfg, &src, &[2, 0, 1], Emulate::default()).unwrap();
        let rows = Qkvr {
            qcur: &out.qcur,
            kcur: &out.kcur,
            vcur: &out.vcur,
            rcur: &out.rcur,
            kq_b: None,
        };
        let got = attn_from_cfg(&cfg, &src, &out.x, rows, Emulate::default()).unwrap();
        assert_eq!(got.attn_out, out.attn_out);
        assert_eq!(got.kq_b, out.kq_b);
        let short = Qkvr {
            vcur: &out.vcur[1..],
            ..rows
        };
        let e = attn_from_cfg(&cfg, &src, &out.x, short, Emulate::default()).unwrap_err();
        assert!(e.0.contains("vcur"), "{e}");
    }

    /// The NVFP4 branch of `GgufSource::expert_matrix`: the right expert's
    /// rows, oriented `[rows][cols]`, with that expert's `.scale` applied
    /// (a multiplier, as flint reads it). The unsloth file is the first real
    /// user of this branch; Task 8 checked it there against the mainline
    /// `Q8_0` experts, and this pins the slicing and the scale without it.
    #[cfg(feature = "candle")]
    #[test]
    #[expect(clippy::cast_precision_loss, reason = "small exact integers")]
    fn nvfp4_expert_matmul_uses_the_experts_rows_and_scale() {
        use flint_engine::gguf::GGML_F32;
        use flint_engine::nvfp4::block::{dequant_row, quantize_row};
        use flint_engine::testgguf::Builder;

        let (cols, rows, experts) = (64usize, 2usize, 3usize);
        let mats: Vec<Vec<f32>> = (0..rows * experts)
            .map(|r| {
                (0..cols)
                    .map(|c| ((r * 7 + c) % 13) as f32 * 0.25 - 1.5)
                    .collect()
            })
            .collect();
        let data: Vec<u8> = mats.iter().flat_map(|row| quantize_row(row)).collect();
        let scales = [0.5f32, 3.0, -2.0];
        let scale_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bytes = Builder::new()
            .tensor(
                "e.weight",
                &[cols as u64, rows as u64, experts as u64],
                GGML_NVFP4,
                &data,
            )
            .tensor("e.scale", &[experts as u64], GGML_F32, &scale_bytes)
            .bytes();
        let file = GgufFile::from_bytes(&bytes).unwrap();
        let src = GgufSource::new(&file);
        let x: Vec<f32> = (0..cols).map(|c| (c as f32 * 0.37).sin()).collect();
        for (e, scale) in scales.iter().enumerate() {
            let got = src.expert_matmul("e", e, &x).unwrap();
            assert_eq!(got.len(), rows);
            for (r, g) in got.iter().enumerate() {
                let mut w = vec![0f32; cols];
                let start = (e * rows + r) * (cols / 64) * 36;
                dequant_row(&data[start..start + 36 * cols / 64], &mut w);
                let want: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>() * scale;
                assert!(
                    (g - want).abs() <= 1e-4 * want.abs().max(1.0),
                    "expert {e} row {r}: {g} vs {want}"
                );
            }
        }
        assert!(src.expert_matmul("e", experts, &x).is_err());
        assert!(src.expert_matmul("e", 0, &x[1..]).is_err());
    }
}
