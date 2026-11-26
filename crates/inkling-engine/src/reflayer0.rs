//! Layer 0 of Inkling in scalar f32, over any weight source.
//!
//! The math follows llama.cpp's `inkling2.cpp::build_layer` for `il = 0`: a
//! sliding-window layer with no attention-residual query and no loop
//! messages, which starts residual block 0 (so `ffn_inp` is the attention
//! output with no residual add).

use std::ops::Range;

#[cfg(feature = "candle")]
use flint_engine::file::GgufFile;

use crate::layout::{Global, LayerTensor, global_name, name};
use crate::quant::GGML_Q8_0;
#[cfg(feature = "candle")]
use crate::quant::{GGML_NVFP4, read_rows, tensor_len};
use crate::refops::{
    clip, conv, q8_0_roundtrip, rms_norm, round_f16, route, sigmoid, situ, softmax_with_sink,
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
}

/// llama.cpp CPU roundings to reproduce, for measuring how much of a
/// mismatch against the fixtures they explain. The reference itself runs
/// with none of them (the default).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Emulate {
    /// Round-trip every activation multiplied with a `Q8_0` weight through
    /// `Q8_0`, as ggml's CPU `mul_mat` does (the weight's `vec_dot_type`).
    pub q8_activations: bool,
    /// Round Q, K, V and the attention bias to f16, as llama.cpp's CPU flash
    /// attention sees them (an f16 KV cache and an f16 mask).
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

    fn info(&self, name: &str) -> Result<(&[u8], u32, Vec<usize>)> {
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

/// `out[r] = sum_c m[r][c] * x[c]` for a `[rows][cols]` matrix.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the f64 accumulator is narrowed back to f32"
)]
fn matvec(m: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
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

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Flattens per-token rows into one `[token][...]` vector.
fn flat(rows: Vec<Vec<f32>>) -> Vec<f32> {
    rows.into_iter().flatten().collect()
}

/// Splits a `[token][width]` vector into per-token rows.
fn rows_of(v: &[f32], width: usize) -> Vec<Vec<f32>> {
    v.chunks(width).map(<[f32]>::to_vec).collect()
}

/// The weight source, the layer's config and the roundings to emulate.
struct Ctx<'a> {
    w: &'a Weights,
    src: &'a dyn WeightSource,
    emu: Emulate,
}

impl Ctx<'_> {
    fn t0(&self, t: LayerTensor) -> String {
        name(self.w.cfg.layout, 0, t)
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
fn mix(states: &[&[f32]], query: &[f32]) -> Vec<f32> {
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

/// Runs layer 0 over `tokens` (one sequence starting at position 0).
///
/// # Errors
/// A token outside the vocabulary, an empty prompt, a missing tensor, or a
/// tensor whose size does not match the config.
pub fn layer0(w: &Weights, src: &dyn WeightSource, tokens: &[i32]) -> Result<Layer0Out> {
    layer0_with(w, src, tokens, Emulate::default())
}

/// [`layer0`] with llama.cpp CPU roundings emulated, for measurements.
///
/// # Errors
/// As [`layer0`].
#[expect(
    clippy::too_many_lines,
    reason = "one straight pass over the attention steps of the layer reads best unsplit"
)]
#[expect(clippy::cast_precision_loss, reason = "head_dim is 128")]
pub fn layer0_with(
    w: &Weights,
    src: &dyn WeightSource,
    tokens: &[i32],
    emu: Emulate,
) -> Result<Layer0Out> {
    let cx = Ctx { w, src, emu };
    let cfg = &w.cfg;
    let t_n = tokens.len();
    if t_n == 0 {
        return Err(err("layer0 needs at least one token"));
    }
    let hid = cfg.hidden;
    let (heads, kv_heads, hd) = (cfg.heads, cfg.kv_heads, cfg.head_dim);
    if [hid, heads, hd, cfg.n_relative, cfg.conv_len].contains(&0) {
        return Err(err(
            "hidden, heads, head_dim, n_relative and conv_len must be non-zero",
        ));
    }
    if kv_heads == 0 || heads % kv_heads != 0 {
        return Err(err(format!(
            "{heads} heads do not group over {kv_heads} kv heads"
        )));
    }
    let group = heads / kv_heads;
    let (q_w, kv_w) = (heads * hd, kv_heads * hd);
    let n_rel = cfg.n_relative;
    let n_conv = cfg.conv_len;
    // full-attention layers take three input norms and dynamic conv taps
    if !cfg.swa.first().copied().unwrap_or(false) {
        return Err(err("layer 0 is expected to be a sliding-window layer"));
    }
    let extent = cfg.sliding_window;
    if extent == 0 {
        return Err(err("the sliding window is empty"));
    }

    // 1. embedding rows, then the token-embedding norm
    let mut embd = Vec::with_capacity(t_n);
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
        embd.push(row);
    }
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

    // 2. the attention input norm (one input for Q, K and V on a SWA layer)
    let attn_norm = cx.exact(LayerTensor::AttnNorm, hid)?;
    let attn_in: Vec<Vec<f32>> = x
        .iter()
        .map(|r| {
            let mut v = r.clone();
            rms_norm(&mut v, Some(&attn_norm), cfg.rms_eps);
            v
        })
        .collect();

    // 3-5. projections, convs, clips and the V norm
    let mut qcur = flat(cx.project(LayerTensor::AttnQ, q_w, &attn_in)?);
    let k_raw = flat(cx.project(LayerTensor::AttnK, kv_w, &attn_in)?);
    let v_raw = flat(cx.project(LayerTensor::AttnV, kv_w, &attn_in)?);
    let mut rcur = flat(cx.project(LayerTensor::AttnRel, n_rel * heads, &attn_in)?);
    let sinks = flat(cx.project(LayerTensor::AttnSinkProj, heads, &attn_in)?);
    let k_taps = cx.exact(LayerTensor::AttnKConv, kv_w * n_conv)?;
    let v_taps = cx.exact(LayerTensor::AttnVConv, kv_w * n_conv)?;
    let mut kcur = conv(&k_raw, kv_w, t_n, &k_taps, n_conv);
    let mut vcur = conv(&v_raw, kv_w, t_n, &v_taps, n_conv);
    let q_clip = cx.exact(LayerTensor::AttnQClip, q_w)?;
    let rel_clip = cx.exact(LayerTensor::AttnRelClip, n_rel * heads)?;
    for (i, row) in qcur.chunks_mut(hd).enumerate() {
        let h = i % heads;
        clip(row, Some(&q_clip[h * hd..(h + 1) * hd]), cfg.qk_clip);
    }
    for row in kcur.chunks_mut(hd) {
        clip(row, None, cfg.qk_clip);
    }
    for row in vcur.chunks_mut(hd) {
        rms_norm(row, None, cfg.rms_eps);
    }
    for (i, row) in rcur.chunks_mut(n_rel).enumerate() {
        let h = i % heads;
        clip(
            row,
            Some(&rel_clip[h * n_rel..(h + 1) * n_rel]),
            cfg.relative_clip,
        );
    }

    // 6. relative bias table (row `extent` is the zero pad) minus the sink,
    //    gathered by distance
    let rel_bias = cx.exact(LayerTensor::AttnRelBias, n_rel * extent)?;
    let mut kq_b = vec![0.0f32; heads * t_n * t_n];
    for t in 0..t_n {
        for h in 0..heads {
            let rr = &rcur[(t * heads + h) * n_rel..(t * heads + h + 1) * n_rel];
            let sink = sinks[t * heads + h];
            for kv in 0..t_n {
                let bias = match t.checked_sub(kv) {
                    Some(dist) if dist < extent => {
                        dot(&rel_bias[dist * n_rel..(dist + 1) * n_rel], rr)
                    }
                    _ => 0.0,
                };
                kq_b[(h * t_n + t) * t_n + kv] = bias - sink;
            }
        }
    }

    // 7. attention with the zero-logit sink; the bias is not scaled
    let f16 = |v: &[f32]| -> Vec<f32> {
        if emu.f16_attention {
            v.iter().map(|x| round_f16(*x)).collect()
        } else {
            v.to_vec()
        }
    };
    let (qa, ka, va, ba) = (f16(&qcur), f16(&kcur), f16(&vcur), f16(&kq_b));
    let scale = 1.0 / (hd as f32).sqrt();
    let mut attn = vec![0.0f32; t_n * q_w];
    for t in 0..t_n {
        for h in 0..heads {
            let kh = h / group;
            let qv = &qa[(t * heads + h) * hd..(t * heads + h + 1) * hd];
            let lo = t.saturating_sub(extent - 1);
            let mut scores: Vec<f32> = (lo..=t)
                .map(|kv| {
                    let kk = &ka[(kv * kv_heads + kh) * hd..(kv * kv_heads + kh + 1) * hd];
                    dot(qv, kk) * scale + ba[(h * t_n + t) * t_n + kv]
                })
                .collect();
            softmax_with_sink(&mut scores);
            let out = &mut attn[(t * heads + h) * hd..(t * heads + h + 1) * hd];
            for (p, kv) in scores.iter().zip(lo..=t) {
                let vv = &va[(kv * kv_heads + kh) * hd..(kv * kv_heads + kh + 1) * hd];
                for (oi, vi) in out.iter_mut().zip(vv) {
                    *oi += p * vi;
                }
            }
        }
    }

    // 8. output gate, output projection, post conv
    let gate = flat(cx.project(LayerTensor::AttnGate, q_w, &attn_in)?);
    for (oi, g) in attn.iter_mut().zip(&gate) {
        *oi *= sigmoid(*g);
    }
    let proj = flat(cx.project(LayerTensor::AttnOutput, hid, &rows_of(&attn, q_w))?);
    let post_taps = cx.exact(LayerTensor::AttnPostConv, hid * n_conv)?;
    let attn_out = conv(&proj, hid, t_n, &post_taps, n_conv);

    // 9. layer 0 starts residual block 0: no residual add
    let ffn_inp = attn_out.clone();
    let x = flat(x);

    // 10-13. the FFN half
    let ffn_out = ffn_stage(&cx, &x, &ffn_inp)?;
    let l_out: Vec<f32> = ffn_inp
        .iter()
        .zip(&ffn_out)
        .map(|(attn_in, b)| attn_in + b)
        .collect();

    Ok(Layer0Out {
        inp_embd: flat(embd),
        tok_rms: flat(tok_rms),
        x,
        qcur,
        kcur,
        vcur,
        rcur,
        kq_b,
        attn_out,
        ffn_inp,
        ffn_out,
        l_out,
    })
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
    ffn_stage(&Ctx { w, src, emu }, x, ffn_inp)
}

fn ffn_stage(cx: &Ctx<'_>, x: &[f32], ffn_inp: &[f32]) -> Result<Vec<f32>> {
    let c = &cx.w.cfg;
    let hid = c.hidden;
    if x.len() != ffn_inp.len() || hid == 0 || !x.len().is_multiple_of(hid) {
        return Err(err(format!(
            "ffn0 wants two [token][{hid}] inputs, got {} and {} values",
            x.len(),
            ffn_inp.len()
        )));
    }
    let t_n = x.len() / hid;
    let n_conv = c.conv_len;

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

    // 11. router
    let router = cx.project(LayerTensor::FfnGateInp, c.experts, &hs)?;
    let bias = cx.exact(LayerTensor::ExpProbsBias, c.experts)?;
    let picks: Vec<Vec<(usize, f32)>> = router
        .iter()
        .map(|l| route(l, &bias, c.experts_used, c.weights_scale))
        .collect();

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
