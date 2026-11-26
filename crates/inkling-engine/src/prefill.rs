//! Prefill of a chunk on candle ops over all slots, continuing a
//! [`DevState`]: a translation of `reflayer::layer` and `RefModel::forward`,
//! step for step and in the same order, so the scalar reference is its
//! oracle (the same pattern as Spec A's `metal.rs`). Dense weights are
//! resident candle tensors (`Q8_0` as `QMatMul`, BF16 widened at each use,
//! F32 as is). The router's top-k and the experts run on the host here;
//! Task 17 moves the experts to the grouped kernels. Nothing is Metal
//! specific, so the tests also run it on candle's CPU device.

use std::collections::HashMap;

use candle_core::quantized::ggml_file::qtensor_from_ggml;
use candle_core::quantized::{GgmlDType, QMatMul};
use candle_core::{D, DType, Device, Module, Tensor};
use flint_engine::file::GgufFile;

use crate::config::InklingConfig;
use crate::layout::{Ctrl, Global, LayerTensor, LoopPart, global_name, loop_ctrl_name, name};
use crate::loops::message_queries;
use crate::quant::{GGML_BF16, GGML_F32, GGML_Q8_0};
use crate::reflayer::{Ctx, Rows, experts_host};
use crate::reflayer0::{Emulate, GgufSource, WeightSource, embed_rows};
use crate::refops::{rel_index_at, route, tau};
use crate::slots::{Step, slot_of};
use crate::state::{ConvSnapshot, ConvState, STREAMS, stream_widths};
use crate::weights::{layer_tensors, loop_tensors};
use crate::{Result, err};

/// Every slot's KV and conv history as candle tensors, so the prefill
/// writes them with `slice_set` and the decode graph binds their buffers.
/// All `cap` rows are kept for every slot (see `state::State`).
#[derive(Debug)]
pub struct DevState {
    pub pos: usize,
    pub cap: usize,
    pub k: Vec<Tensor>,
    pub v: Vec<Tensor>,
    pub conv: Vec<[Tensor; STREAMS]>,
}

impl DevState {
    /// # Errors
    /// `cap` zero or above the trained context, or an allocation failure.
    pub fn new(c: &InklingConfig, cap: usize, dev: &Device) -> Result<Self> {
        if cap == 0 || cap > c.context_length {
            return Err(err(format!(
                "a context of {cap} positions is outside 1..={}, the trained context",
                c.context_length
            )));
        }
        let kv_w = c.kv_heads * c.head_dim;
        let past = c.conv_len.saturating_sub(1);
        let w = stream_widths(c);
        let mut k = Vec::with_capacity(c.slots);
        let mut v = Vec::with_capacity(c.slots);
        let mut conv = Vec::with_capacity(c.slots);
        for _ in 0..c.slots {
            k.push(Tensor::zeros((cap, kv_w), DType::F32, dev)?);
            v.push(Tensor::zeros((cap, kv_w), DType::F32, dev)?);
            let streams = [
                Tensor::zeros((past, w[0]), DType::F32, dev)?,
                Tensor::zeros((past, w[1]), DType::F32, dev)?,
                Tensor::zeros((past, w[2]), DType::F32, dev)?,
                Tensor::zeros((past, w[3]), DType::F32, dev)?,
            ];
            conv.push(streams);
        }
        Ok(Self {
            pos: 0,
            cap,
            k,
            v,
            conv,
        })
    }

    /// # Errors
    /// A device read failure.
    pub fn snapshot(&self) -> Result<ConvSnapshot> {
        let slots = self
            .conv
            .iter()
            .map(|streams| {
                let hist = [
                    streams[0].flatten_all()?.to_vec1::<f32>()?,
                    streams[1].flatten_all()?.to_vec1::<f32>()?,
                    streams[2].flatten_all()?.to_vec1::<f32>()?,
                    streams[3].flatten_all()?.to_vec1::<f32>()?,
                ];
                Ok(ConvState { hist })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(ConvSnapshot {
            pos: self.pos,
            slots,
        })
    }

    /// Back to `snap.pos`; KV rows past it are simply overwritten later.
    ///
    /// # Errors
    /// A snapshot past `pos` or of another shape, or a device failure.
    pub fn restore(&mut self, snap: &ConvSnapshot) -> Result<()> {
        if snap.pos > self.pos || snap.slots.len() != self.conv.len() {
            return Err(err("cannot restore this snapshot into the device state"));
        }
        for (streams, c) in self.conv.iter().zip(&snap.slots) {
            for (t, h) in streams.iter().zip(&c.hist) {
                let (rows, cols) = t.dims2()?;
                if h.len() != rows * cols {
                    return Err(err("a snapshot's conv history has another size"));
                }
                t.slice_set(
                    &Tensor::from_vec(h.clone(), (rows, cols), t.device())?,
                    0,
                    0,
                )?;
            }
        }
        self.pos = snap.pos;
        Ok(())
    }

    /// Rows `0..pos` of slot `slot`'s K and V, on the host.
    ///
    /// # Errors
    /// No such slot, or a device read failure.
    pub fn kv_host(&self, slot: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let k = self
            .k
            .get(slot)
            .ok_or_else(|| err(format!("no slot {slot}")))?;
        let v = &self.v[slot];
        Ok((
            k.narrow(0, 0, self.pos)?.flatten_all()?.to_vec1()?,
            v.narrow(0, 0, self.pos)?.flatten_all()?.to_vec1()?,
        ))
    }
}

/// A dense weight for candle.
#[derive(Debug)]
pub enum PMat {
    Q(QMatMul),
    Bf16(Tensor),
    F32(Tensor),
}

impl PMat {
    fn load(src: &GgufSource<'_>, n: &str, dev: &Device) -> Result<Self> {
        let (bytes, ty, dims) = src.info(n)?;
        let [cols, rows] = dims[..] else {
            return Err(err(format!("{n} is not 2-D: {dims:?}")));
        };
        Ok(match ty {
            GGML_Q8_0 => Self::Q(QMatMul::from_qtensor(qtensor_from_ggml(
                GgmlDType::Q8_0,
                bytes,
                vec![rows, cols],
                dev,
            )?)?),
            GGML_BF16 => Self::Bf16(Tensor::from_raw_buffer(
                bytes,
                DType::BF16,
                &[rows, cols],
                dev,
            )?),
            GGML_F32 => Self::F32(Tensor::from_raw_buffer(
                bytes,
                DType::F32,
                &[rows, cols],
                dev,
            )?),
            t => {
                return Err(err(format!(
                    "{n}: ggml type {t} is not a dense prefill weight"
                )));
            }
        })
    }

    /// `x W^T` for `x` of shape `(tokens, in)`.
    ///
    /// # Errors
    /// A shape mismatch or device failure.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(match self {
            Self::Q(q) => q.forward(x)?,
            Self::Bf16(w) => {
                // widen at most BF16_ROWS rows at a time: the 201024-row
                // unsloth head would otherwise need 1.85 GB of f32 at once
                let rows = w.dim(0)?;
                let mut parts = Vec::new();
                let mut r0 = 0;
                while r0 < rows {
                    let n = BF16_ROWS.min(rows - r0);
                    parts.push(x.matmul(&w.narrow(0, r0, n)?.to_dtype(DType::F32)?.t()?)?);
                    r0 += n;
                }
                Tensor::cat(&parts, 1)?
            }
            Self::F32(w) => x.matmul(&w.t()?)?,
        })
    }
}

/// BF16 rows widened to f32 at once in `PMat::forward`.
const BF16_ROWS: usize = 16384;

fn scalar(v: f32, dev: &Device) -> Result<Tensor> {
    Ok(Tensor::new(v, dev)?)
}

/// RMS norm over the last dim (no weight).
fn rms(x: &Tensor, eps: f32) -> Result<Tensor> {
    let ms = x.sqr()?.mean_keepdim(D::Minus1)?;
    let inv = ms
        .broadcast_add(&scalar(eps, x.device())?)?
        .sqrt()?
        .recip()?;
    Ok(x.broadcast_mul(&inv)?)
}

fn sigmoid(x: &Tensor) -> Result<Tensor> {
    Ok((x.neg()?.exp()? + 1.0)?.recip()?)
}

fn softmax_dim(x: &Tensor, dim: usize) -> Result<Tensor> {
    let m = x.max_keepdim(dim)?;
    let e = x.broadcast_sub(&m)?.exp()?;
    Ok(e.broadcast_div(&e.sum_keepdim(dim)?)?)
}

/// Scales each last-dim row by `scale` (broadcast), clips it to
/// `threshold`, then multiplies by `tau` (shape broadcastable).
fn clip(
    x: &Tensor,
    scale: Option<&Tensor>,
    threshold: f32,
    tau: Option<&Tensor>,
) -> Result<Tensor> {
    let dev = x.device();
    let x = match scale {
        Some(s) => x.broadcast_mul(s)?,
        None => x.clone(),
    };
    let norm = x
        .sqr()?
        .sum_keepdim(D::Minus1)?
        .sqrt()?
        .broadcast_add(&scalar(1e-6, dev)?)?;
    let f = scalar(threshold, dev)?
        .broadcast_div(&norm)?
        .clamp(0f32, 1f32)?;
    let y = x.broadcast_mul(&f)?;
    Ok(match tau {
        Some(t) => y.broadcast_mul(t)?,
        None => y,
    })
}

/// The short conv of `c` `(t, ch)` continuing `hist` `(past, ch)`: returns
/// the output and the new history. `dynamic` is `(t, heads, n_conv)`.
#[expect(clippy::cast_precision_loss, reason = "n_conv is a small tap count")]
fn conv(
    c: &Tensor,
    hist: &Tensor,
    taps: &Tensor,
    dynamic: Option<&Tensor>,
) -> Result<(Tensor, Tensor)> {
    let (t_n, ch) = c.dims2()?;
    let past = hist.dim(0)?;
    let n_conv = past + 1;
    let x = Tensor::cat(&[hist, c], 0)?; // (past + t, ch)
    let taps_k = taps.reshape((ch, n_conv))?.t()?.contiguous()?; // (n_conv, ch)
    let mut acc = c.zeros_like()?;
    for k in 0..n_conv {
        acc = (acc
            + x.narrow(0, k, t_n)?
                .broadcast_mul(&taps_k.narrow(0, k, 1)?)?)?;
    }
    let norm = if let Some(d) = dynamic {
        let heads = d.dim(1)?;
        for lag in 0..n_conv {
            let w = x
                .narrow(0, past - lag, t_n)?
                .reshape((t_n, heads, ch / heads))?;
            let tap = d.narrow(2, lag, 1)?; // (t, heads, 1)
            acc = (acc + w.broadcast_mul(&tap)?.reshape((t_n, ch))?)?;
        }
        ((2 * n_conv + 1) as f32).sqrt()
    } else {
        ((n_conv + 1) as f32).sqrt()
    };
    let y = (c + acc)?.broadcast_div(&scalar(norm, c.device())?)?;
    Ok((y, x.narrow(0, t_n, past)?.contiguous()?))
}

/// `(kvh, n, hd)` repeated so head `h` reads kv head `h / group`.
fn expand_kv(x: &Tensor, group: usize) -> Result<Tensor> {
    let (kvh, n, hd) = x.dims3()?;
    Ok(x.unsqueeze(1)?
        .broadcast_as((kvh, group, n, hd))?
        .contiguous()?
        .reshape((kvh * group, n, hd))?)
}

/// The prefill model: resident weights on `dev` plus the host source the
/// embedding rows and (until Task 17) the experts are read from.
pub struct PrefillModel<'a> {
    cfg: InklingConfig,
    src: GgufSource<'a>,
    dev: Device,
    mats: HashMap<String, PMat>,
    vecs: HashMap<String, Tensor>,
    /// Per core layer, the four message queries `(4, hidden)`.
    msg: Vec<Tensor>,
}

impl std::fmt::Debug for PrefillModel<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrefillModel")
            .field("cfg", &self.cfg)
            .finish_non_exhaustive()
    }
}

/// The per-layer tensors the prefill multiplies with (the rest are vectors).
const MATS: [LayerTensor; 10] = [
    LayerTensor::AttnQ,
    LayerTensor::AttnK,
    LayerTensor::AttnV,
    LayerTensor::AttnOutput,
    LayerTensor::AttnGate,
    LayerTensor::AttnSinkProj,
    LayerTensor::AttnRel,
    LayerTensor::AttnKConvProj,
    LayerTensor::AttnVConvProj,
    LayerTensor::FfnGateInp,
];

impl<'a> PrefillModel<'a> {
    /// Loads every dense weight and vector onto `dev`.
    ///
    /// # Errors
    /// A missing tensor, an unreadable type, or a device failure.
    pub fn new(file: &'a GgufFile, cfg: &InklingConfig, dev: &Device) -> Result<Self> {
        let src = GgufSource::new(file);
        let mut mats = HashMap::new();
        let mut vecs = HashMap::new();
        let vec_of = |n: &str, vecs: &mut HashMap<String, Tensor>| -> Result<()> {
            let v = src.f32s(n)?;
            let len = v.len();
            vecs.insert(n.to_string(), Tensor::from_vec(v, len, dev)?);
            Ok(())
        };
        for layer in 0..cfg.physical_layers {
            for t in layer_tensors(cfg, layer)? {
                if matches!(t, LayerTensor::FfnGateUpExps | LayerTensor::FfnDownExps) {
                    continue;
                }
                let n = name(cfg.layout, layer, t);
                if MATS.contains(&t) {
                    mats.insert(n.clone(), PMat::load(&src, &n, dev)?);
                } else {
                    vec_of(&n, &mut vecs)?;
                }
            }
            for (n, _) in loop_tensors(cfg, layer) {
                if !n.ends_with("loop_msg_query.weight") {
                    mats.insert(n.clone(), PMat::load(&src, &n, dev)?);
                }
            }
        }
        for g in [
            Global::TokenEmbdNorm,
            Global::OutputNorm,
            Global::OutputResQuery,
        ] {
            vec_of(global_name(g), &mut vecs)?;
        }
        let out = global_name(Global::Output);
        mats.insert(out.to_string(), PMat::load(&src, out, dev)?);
        let msg = (cfg.loop_start..cfg.loop_end)
            .map(|p| {
                let q = message_queries(cfg, &src, p)?;
                Ok(Tensor::from_vec(q.concat(), (4, cfg.hidden), dev)?)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            cfg: cfg.clone(),
            src,
            dev: dev.clone(),
            mats,
            vecs,
            msg,
        })
    }

    #[must_use]
    pub fn config(&self) -> &InklingConfig {
        &self.cfg
    }

    fn m(&self, n: &str) -> Result<&PMat> {
        self.mats
            .get(n)
            .ok_or_else(|| err(format!("prefill has no matrix {n}")))
    }

    fn v(&self, n: &str) -> Result<&Tensor> {
        self.vecs
            .get(n)
            .ok_or_else(|| err(format!("prefill has no vector {n}")))
    }

    fn t(&self, phys: usize, t: LayerTensor) -> String {
        name(self.cfg.layout, phys, t)
    }

    /// `mix(blocks ∪ {cur}, q_j)` for each row `j` of `queries` `(nq, hid)`.
    #[expect(clippy::cast_precision_loss, reason = "hidden is a few thousand")]
    fn mix(&self, blocks: &[Tensor], cur: &Tensor, queries: &Tensor) -> Result<Vec<Tensor>> {
        let mut states: Vec<&Tensor> = blocks.iter().collect();
        states.push(cur);
        let normed = rms(&Tensor::stack(&states, 1)?, 1e-6)?; // (t, n, hid)
        let scale = scalar(1.0 / (self.cfg.hidden as f32).sqrt(), &self.dev)?;
        let scores = normed
            .broadcast_matmul(&queries.t()?)?
            .broadcast_mul(&scale)?; // (t, n, nq)
        let w = softmax_dim(&scores, 1)?;
        let out = w.transpose(1, 2)?.contiguous()?.matmul(&normed)?; // (t, nq, hid)
        (0..queries.dim(0)?)
            .map(|j| Ok(out.narrow(1, j, 1)?.squeeze(1)?.contiguous()?))
            .collect()
    }

    fn control(&self, phys: usize, ctrl: Ctrl, cur: &Tensor, msg: &Tensor) -> Result<Tensor> {
        let n = |p| loop_ctrl_name(self.cfg.layout, phys, ctrl, p);
        let cat = Tensor::cat(&[&rms(cur, 1e-6)?, &rms(msg, 1e-6)?], 1)?;
        let g = self.m(&n(LoopPart::Down))?.forward(&cat)?;
        let gp = self.m(&n(LoopPart::Gain))?.forward(&g)?;
        let fp = self.m(&n(LoopPart::Forget))?.forward(&g)?;
        Ok(((cur - fp.tanh()?.mul(cur)?)? + gp.tanh()?.mul(msg)?)?)
    }

    fn norm_w(&self, x: &Tensor, w: &str) -> Result<Tensor> {
        Ok(rms(x, self.cfg.rms_eps)?.broadcast_mul(self.v(w)?)?)
    }

    #[expect(
        clippy::too_many_lines,
        clippy::many_single_char_names,
        reason = "one function per llama.cpp build_layer, as reflayer::layer, with its names"
    )]
    #[expect(
        clippy::cast_precision_loss,
        reason = "head_dim and positions are small"
    )]
    fn layer(
        &self,
        st: &mut DevState,
        step: Step,
        cur: &Tensor,
        blocks: &mut Vec<Tensor>,
        msgs: Option<&[Tensor; 4]>,
        pos0: usize,
    ) -> Result<Tensor> {
        use LayerTensor as T;
        let c = &self.cfg;
        let phys = step.phys;
        let swa = c.swa[phys];
        let (t_n, hid) = cur.dims2()?;
        let (heads, kvh, hd, n_rel, n_conv) =
            (c.heads, c.kv_heads, c.head_dim, c.n_relative, c.conv_len);
        let (q_w, kv_w) = (heads * hd, kvh * hd);
        let extent = if swa {
            c.sliding_window
        } else {
            c.relative_extent
        };
        let dev = &self.dev;

        let mut inputs = [cur.clone(), cur.clone(), cur.clone()];
        if phys > 0 {
            let nq = if swa { 1 } else { 3 };
            let qs = self.v(&self.t(phys, T::AttnResQuery))?.reshape((nq, hid))?;
            let mixed = self.mix(blocks, cur, &qs)?;
            for (j, input) in inputs.iter_mut().enumerate() {
                *input = mixed[if swa { 0 } else { j }].clone();
            }
        }
        if let Some(m) = msgs {
            for (j, ctrl) in [Ctrl::Q, Ctrl::K, Ctrl::V].into_iter().enumerate() {
                inputs[j] = self.control(phys, ctrl, &inputs[j], &m[ctrl.index()])?;
            }
        }
        if swa {
            let w = self.t(phys, T::AttnNorm);
            if msgs.is_some() {
                for input in &mut inputs {
                    *input = self.norm_w(input, &w)?;
                }
            } else {
                inputs[0] = self.norm_w(&inputs[0], &w)?;
                inputs[1] = inputs[0].clone();
                inputs[2] = inputs[0].clone();
            }
        } else {
            for (input, t) in
                inputs
                    .iter_mut()
                    .zip([T::AttnQInpNorm, T::AttnKInpNorm, T::AttnVInpNorm])
            {
                *input = self.norm_w(input, &self.t(phys, t))?;
            }
        }

        let q_raw = self.m(&self.t(phys, T::AttnQ))?.forward(&inputs[0])?;
        let k_raw = self.m(&self.t(phys, T::AttnK))?.forward(&inputs[1])?;
        let v_raw = self.m(&self.t(phys, T::AttnV))?.forward(&inputs[2])?;
        let r_raw = self.m(&self.t(phys, T::AttnRel))?.forward(&inputs[0])?;
        let (kd, vd) = if swa {
            (None, None)
        } else {
            (
                Some(
                    self.m(&self.t(phys, T::AttnKConvProj))?
                        .forward(&inputs[1])?
                        .reshape((t_n, kvh, n_conv))?,
                ),
                Some(
                    self.m(&self.t(phys, T::AttnVConvProj))?
                        .forward(&inputs[2])?
                        .reshape((t_n, kvh, n_conv))?,
                ),
            )
        };
        let slot = step.slot;
        let (k_conv, hk) = conv(
            &k_raw,
            &st.conv[slot][0],
            self.v(&self.t(phys, T::AttnKConv))?,
            kd.as_ref(),
        )?;
        let (v_conv, hv) = conv(
            &v_raw,
            &st.conv[slot][1],
            self.v(&self.t(phys, T::AttnVConv))?,
            vd.as_ref(),
        )?;
        st.conv[slot][0].slice_set(&hk, 0, 0)?;
        st.conv[slot][1].slice_set(&hv, 0, 0)?;

        let tau_t = if swa {
            None
        } else {
            let f: Vec<f32> = (0..t_n)
                .map(|t| tau(pos0 + t, c.log_scale_floor, c.log_scale_alpha))
                .collect();
            Some(Tensor::from_vec(f, (t_n, 1, 1), dev)?)
        };
        let q_scale = self.v(&self.t(phys, T::AttnQClip))?.reshape((heads, hd))?;
        let q = clip(
            &q_raw.reshape((t_n, heads, hd))?,
            Some(&q_scale),
            c.qk_clip,
            tau_t.as_ref(),
        )?;
        let k = clip(&k_conv.reshape((t_n, kvh, hd))?, None, c.qk_clip, None)?;
        let v = rms(&v_conv.reshape((t_n, kvh, hd))?, c.rms_eps)?;
        let r_scale = self
            .v(&self.t(phys, T::AttnRelClip))?
            .reshape((heads, n_rel))?;
        let r = clip(
            &r_raw.reshape((t_n, heads, n_rel))?,
            Some(&r_scale),
            c.relative_clip,
            tau_t.as_ref(),
        )?;
        st.k[slot].slice_set(&k.reshape((t_n, kv_w))?.contiguous()?, 0, pos0)?;
        st.v[slot].slice_set(&v.reshape((t_n, kv_w))?.contiguous()?, 0, pos0)?;
        let kv_n = pos0 + t_n;
        let k_all = st.k[slot].narrow(0, 0, kv_n)?.reshape((kv_n, kvh, hd))?;
        let v_all = st.v[slot].narrow(0, 0, kv_n)?.reshape((kv_n, kvh, hd))?;

        // bias: the table (plus a zero pad row) gathered by distance, minus the sink
        let sinks = self
            .m(&self.t(phys, T::AttnSinkProj))?
            .forward(&inputs[0])?; // (t, heads)
        let table = self
            .v(&self.t(phys, T::AttnRelBias))?
            .reshape((extent, n_rel))?
            .pad_with_zeros(0, 0, 1)?;
        let idx_host = rel_index_at(pos0, t_n, kv_n, extent);
        let idx = Tensor::from_slice(&idx_host, t_n * kv_n, dev)?;
        let gathered = table
            .index_select(&idx, 0)?
            .reshape((t_n, kv_n, n_rel))?
            .transpose(1, 2)?
            .contiguous()?;
        let bias = r.contiguous()?.matmul(&gathered)?; // (t, heads, kv)
        let kq_b = bias
            .broadcast_sub(&sinks.unsqueeze(2)?)?
            .transpose(0, 1)?
            .contiguous()?;

        // causal mask, windowed on SWA layers
        let mask: Vec<f32> = (0..t_n)
            .flat_map(|t| (0..kv_n).map(move |kv| (pos0 + t, kv)))
            .map(|(p, kv)| {
                let visible = kv <= p && (!swa || p - kv < c.sliding_window);
                if visible { 0.0 } else { f32::NEG_INFINITY }
            })
            .collect();
        let mask = Tensor::from_vec(mask, (t_n, kv_n), dev)?;
        let group = heads / kvh;
        let qh = q.transpose(0, 1)?.contiguous()?;
        let kh = expand_kv(&k_all.transpose(0, 1)?.contiguous()?, group)?;
        let vh = expand_kv(&v_all.transpose(0, 1)?.contiguous()?, group)?;
        let scale = scalar(1.0 / (hd as f32).sqrt(), dev)?;
        let scores = qh
            .matmul(&kh.t()?)?
            .broadcast_mul(&scale)?
            .add(&kq_b)?
            .broadcast_add(&mask)?;
        let with_sink = Tensor::cat(
            &[&scores, &Tensor::zeros((heads, t_n, 1), DType::F32, dev)?],
            2,
        )?;
        let probs = softmax_dim(&with_sink, 2)?
            .narrow(2, 0, kv_n)?
            .contiguous()?;
        let attn = probs
            .matmul(&vh)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((t_n, q_w))?;
        let gate = self.m(&self.t(phys, T::AttnGate))?.forward(&inputs[0])?;
        let attn = attn.mul(&sigmoid(&gate)?)?;
        let proj = self.m(&self.t(phys, T::AttnOutput))?.forward(&attn)?;
        let (attn_out, hp) = conv(
            &proj,
            &st.conv[slot][2],
            self.v(&self.t(phys, T::AttnPostConv))?,
            None,
        )?;
        st.conv[slot][2].slice_set(&hp, 0, 0)?;

        let ffn_inp = if step.ip.is_multiple_of(c.attn_res_block) {
            blocks.push(cur.clone());
            attn_out
        } else {
            (cur + attn_out)?
        };
        let res_q = self.v(&self.t(phys, T::FfnResQuery))?.reshape((1, hid))?;
        let mut h = self.mix(blocks, &ffn_inp, &res_q)?.remove(0);
        if let Some(m) = msgs {
            h = self.control(phys, Ctrl::Ffn, &h, &m[Ctrl::Ffn.index()])?;
        }
        let h = self.norm_w(&h, &self.t(phys, T::FfnNorm))?;

        // router on the device, top-k and experts on the host (Task 17: grouped kernels)
        let logits: Vec<Vec<f32>> = self
            .m(&self.t(phys, T::FfnGateInp))?
            .forward(&h)?
            .to_vec2()?;
        let bias_name = self.t(phys, T::ExpProbsBias);
        let bias: Vec<f32> = match self.vecs.get(&bias_name) {
            Some(b) => b.to_vec1()?,
            None => Vec::new(),
        };
        let picks: Vec<Vec<(usize, f32)>> = logits
            .iter()
            .map(|l| route(l, &bias, c.experts_used, c.weights_scale))
            .collect();
        let hs: Rows = h.to_vec2()?;
        let cx = Ctx {
            cfg: c,
            src: &self.src,
            emu: Emulate::default(),
        };
        let moe = Tensor::from_vec(experts_host(&cx, phys, &hs, &picks)?, (t_n, hid), dev)?;
        let (ffn_out, hf) = conv(
            &moe,
            &st.conv[slot][3],
            self.v(&self.t(phys, T::FfnPostConv))?,
            None,
        )?;
        st.conv[slot][3].slice_set(&hf, 0, 0)?;
        Ok((ffn_inp + ffn_out)?)
    }

    /// Runs `tokens` at positions `st.pos ..` over every slot and returns the
    /// last token's logits.
    ///
    /// # Errors
    /// No tokens, no room, a token outside the vocabulary, a state of
    /// another slot count, or a device failure (the state may then hold
    /// partial work; a `Session` restores a checkpoint).
    pub fn forward(&self, st: &mut DevState, tokens: &[i32]) -> Result<Vec<f32>> {
        let c = &self.cfg;
        if tokens.is_empty() {
            return Err(err("forward needs at least one token"));
        }
        if st.pos + tokens.len() > st.cap {
            return Err(err(format!(
                "{} more tokens at position {} exceed the context of {}",
                tokens.len(),
                st.pos,
                st.cap
            )));
        }
        if st.k.len() != c.slots {
            return Err(err("the device state has another slot count"));
        }
        let pos0 = st.pos;
        let t_n = tokens.len();
        let rows = embed_rows(c, &self.src, tokens)?;
        let x = Tensor::from_vec(rows.concat(), (t_n, c.hidden), &self.dev)?;
        let x = self.norm_w(&x, global_name(Global::TokenEmbdNorm))?;
        let step0 = |ip: usize| Step {
            slot: ip,
            phys: ip,
            ip,
            pass: 0,
        };
        let mut cur = x;
        let mut blocks: Vec<Tensor> = Vec::new();
        for ip in 0..c.loop_start {
            cur = self.layer(st, step0(ip), &cur, &mut blocks, None, pos0)?;
        }
        let prelude = cur.clone();
        let prelude_blocks = blocks.clone();
        for pass in 0..c.passes {
            let bank = if pass > 0 {
                let b = blocks
                    .get(prelude_blocks.len() + 1..)
                    .unwrap_or(&[])
                    .to_vec();
                let out = std::mem::replace(&mut cur, prelude.clone());
                blocks.clone_from(&prelude_blocks);
                Some((b, out))
            } else {
                None
            };
            for ip in c.loop_start..c.loop_end {
                let msgs: Option<[Tensor; 4]> = match &bank {
                    Some((b, out)) => {
                        let m = self.mix(b, out, &self.msg[ip - c.loop_start])?;
                        Some([m[0].clone(), m[1].clone(), m[2].clone(), m[3].clone()])
                    }
                    None => None,
                };
                let step = Step {
                    slot: slot_of(c, pass, ip)?,
                    phys: ip,
                    ip,
                    pass,
                };
                cur = self.layer(st, step, &cur, &mut blocks, msgs.as_ref(), pos0)?;
            }
        }
        for ip in c.loop_end..c.physical_layers {
            cur = self.layer(st, step0(ip), &cur, &mut blocks, None, pos0)?;
        }
        let oq = self
            .v(global_name(Global::OutputResQuery))?
            .reshape((1, c.hidden))?;
        let last: Vec<Tensor> = blocks
            .iter()
            .map(|b| b.narrow(0, t_n - 1, 1))
            .collect::<candle_core::Result<_>>()?;
        let h = self.mix(&last, &cur.narrow(0, t_n - 1, 1)?, &oq)?.remove(0);
        let h = self.norm_w(&h, global_name(Global::OutputNorm))?;
        let logits = self.m(global_name(Global::Output))?.forward(&h)?;
        let cap = c.softcap;
        let logits = (logits.affine(f64::from(1.0 / cap), 0.0)?.tanh()? * f64::from(cap))?;
        let mut v: Vec<f32> = logits.flatten_all()?.to_vec1()?;
        v.truncate(c.vocab);
        st.pos += t_n;
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::rel_rms;
    use crate::refmodel::{RefModel, Want};
    use crate::state::State;
    use crate::testmodel::{gguf_bytes, synth_model, tiny_model_cfg};

    /// Logits, every slot's K and V rows and every conv history against the
    /// plain f32 scalar pass (the tiny model is F32: accumulation order and
    /// width only). Measured worst 4.50e-6 (CPU, cuts [1, 2, 7], post-attention
    /// conv history; Metal worst 4.27e-6, post-FFN conv), logits worst 1.50e-6
    /// (Metal), identical over three runs (2026-11-26, M-series GPU); gate
    /// about 2x.
    const TOL_PREFILL: f64 = 1e-5;

    fn devices() -> Vec<Device> {
        let mut v = vec![Device::Cpu];
        match Device::new_metal(0) {
            Ok(d) => v.push(d),
            Err(e) => eprintln!("no Metal device, checking prefill on the CPU only: {e}"),
        }
        v
    }

    const TOKS: [i32; 7] = [3, 1, 4, 1, 5, 9, 2];

    #[test]
    #[expect(clippy::many_single_char_names, reason = "the brief's test names")]
    fn prefill_matches_the_scalar_model_logits_kv_and_conv() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &s)).unwrap();
        let r = RefModel::new(&c, &s, crate::reflayer0::Emulate::default()).unwrap();
        let mut st = State::new(&c, 32).unwrap();
        let want = r
            .forward(&mut st, &TOKS, Want::Last, None)
            .unwrap()
            .remove(0);
        for dev in devices() {
            for cuts in [&[7usize][..], &[3, 7], &[1, 2, 7]] {
                let p = PrefillModel::new(&file, &c, &dev).unwrap();
                let mut ds = DevState::new(&c, 32, &dev).unwrap();
                let mut got = Vec::new();
                let mut t0 = 0;
                for &t1 in cuts {
                    got = p.forward(&mut ds, &TOKS[t0..t1]).unwrap();
                    t0 = t1;
                }
                let e = rel_rms(&got, &want);
                assert!(e <= TOL_PREFILL, "logits {cuts:?} on {dev:?}: {e:.3e}");
                assert_eq!(ds.pos, st.pos);
                let (mut ek, mut ev) = (0f64, 0f64);
                for slot in 0..c.slots {
                    let (k, v) = ds.kv_host(slot).unwrap();
                    ek = ek.max(rel_rms(&k, &st.slots[slot].k));
                    ev = ev.max(rel_rms(&v, &st.slots[slot].v));
                }
                let mut ec = [0f64; STREAMS];
                let snap = ds.snapshot().unwrap();
                for (a, b) in snap.slots.iter().zip(&st.snapshot().slots) {
                    for ((worst, ha), hb) in ec.iter_mut().zip(&a.hist).zip(&b.hist) {
                        *worst = worst.max(rel_rms(ha, hb));
                    }
                }
                println!(
                    "prefill {cuts:?} on {dev:?}: logits {e:.3e}, worst k {ek:.3e} v {ev:.3e}, conv {:.3e} {:.3e} {:.3e} {:.3e}",
                    ec[0], ec[1], ec[2], ec[3]
                );
                assert!(ek <= TOL_PREFILL, "k {ek:.3e}");
                assert!(ev <= TOL_PREFILL, "v {ev:.3e}");
                for (s, e) in ec.iter().enumerate() {
                    assert!(*e <= TOL_PREFILL, "conv stream {s}: {e:.3e}");
                }
            }
        }
    }

    #[test]
    fn restore_then_prefill_equals_prefill_on_the_device_state() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &s)).unwrap();
        let dev = Device::Cpu;
        let p = PrefillModel::new(&file, &c, &dev).unwrap();
        let mut a = DevState::new(&c, 32, &dev).unwrap();
        p.forward(&mut a, &TOKS[..3]).unwrap();
        let snap = a.snapshot().unwrap();
        let want = p.forward(&mut a, &TOKS[3..]).unwrap();
        a.restore(&snap).unwrap();
        assert_eq!(a.pos, 3);
        assert_eq!(p.forward(&mut a, &TOKS[3..]).unwrap(), want);
    }

    #[test]
    fn bad_calls_are_errors() {
        let c = tiny_model_cfg();
        let s = synth_model(&c);
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &s)).unwrap();
        let dev = Device::Cpu;
        let p = PrefillModel::new(&file, &c, &dev).unwrap();
        let mut st = DevState::new(&c, 4, &dev).unwrap();
        assert!(p.forward(&mut st, &[]).is_err());
        assert!(p.forward(&mut st, &[0; 5]).is_err());
        assert!(p.forward(&mut st, &[99]).is_err());
        assert_eq!(st.pos, 0);
        assert!(DevState::new(&c, 0, &dev).is_err());
        assert!(DevState::new(&c, c.context_length + 1, &dev).is_err());
    }
}
