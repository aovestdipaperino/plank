//! Layer 0 of Inkling as candle tensor ops, on Metal on a Mac.
//!
//! A translation of [`crate::reflayer0`]'s steps, in the same order and with
//! the same output layouts, so the scalar reference is its oracle. Every op is
//! a stock candle op (no custom kernel): each dense weight is uploaded as f32 on every call,
//! norms, clips, convs, the relative bias, attention, the router and `SiTU` run
//! on the device. Two pieces stay on the host for this first milestone: the
//! top-k expert choice (`refops::route`, so ties break by one definition) and
//! the expert matmuls themselves (`WeightSource::expert_matmul_many`); a
//! grouped Metal mixture-of-experts kernel comes later.
//!
//! Nothing here is Metal specific, so the same code runs on candle's CPU
//! device, which is how the model-free tests cover it without a GPU.

use candle_core::{D, DType, Device, Tensor};

use crate::config::InklingConfig;
use crate::layout::{Global, LayerTensor, global_name, name};
use crate::reflayer0::{ClipCounts, Dims, Layer0Out, WeightSource, embed_rows};
use crate::refops::{rel_index, route};
use crate::weights::Weights;
use crate::{Result, err};

/// Runs layer 0 over `tokens` (one sequence starting at position 0) on `dev`.
///
/// # Errors
/// As [`crate::reflayer0::layer0`], plus any device failure.
pub fn layer0_metal(
    w: &Weights,
    src: &dyn WeightSource,
    tokens: &[i32],
    dev: &Device,
) -> Result<Layer0Out> {
    run_on(&w.cfg, src, tokens, dev)
}

/// Weight access for one layer-0 run: names, exact-size reads and uploads.
struct Up<'a> {
    cfg: &'a InklingConfig,
    src: &'a dyn WeightSource,
    dev: &'a Device,
}

impl Up<'_> {
    fn t0(&self, t: LayerTensor) -> String {
        name(self.cfg.layout, 0, t)
    }

    /// A whole tensor that must hold exactly `len` values, on the host.
    fn host(&self, tname: &str, len: usize) -> Result<Vec<f32>> {
        let v = self.src.f32s(tname)?;
        if v.len() == len {
            Ok(v)
        } else {
            Err(err(format!("{tname} holds {} values, want {len}", v.len())))
        }
    }

    /// A whole tensor of `shape.product()` values, uploaded with `shape`.
    fn vec(&self, t: LayerTensor, shape: &[usize]) -> Result<Tensor> {
        let v = self.host(&self.t0(t), shape.iter().product())?;
        Ok(Tensor::from_vec(v, shape, self.dev)?)
    }

    /// A `[in, out]` matrix stored as `out` rows of `inp` values, uploaded
    /// as an `(out, inp)` f32 tensor.
    fn mat(&self, t: LayerTensor, out: usize, inp: usize) -> Result<Tensor> {
        let wname = self.t0(t);
        let m = self.src.rows(&wname, 0..out)?;
        if m.len() != out * inp {
            return Err(err(format!(
                "{wname} holds {} values, want {out} x {inp}",
                m.len()
            )));
        }
        Ok(Tensor::from_vec(m, (out, inp), self.dev)?)
    }

    /// `x W^T` for `x` of shape `(tokens, inp)`: every token row projected.
    fn project(&self, t: LayerTensor, x: &Tensor, out: usize) -> Result<Tensor> {
        let inp = x.dim(D::Minus1)?;
        Ok(x.matmul(&self.mat(t, out, inp)?.t()?)?)
    }
}

/// A rank-0 f32 tensor on `dev`, for broadcast arithmetic that keeps the
/// scalar reference's exact operation (a divide stays a divide).
fn scalar(v: f32, dev: &Device) -> Result<Tensor> {
    Ok(Tensor::new(v, dev)?)
}

/// RMS norm over the last dim: `x / sqrt(mean(x^2) + eps)`.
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

/// Shrinks each last-dim row to an L2 norm of at most `threshold`, as
/// `refops::clip` does after its scale: factor
/// `clamp(threshold / (|x| + 1e-6), 0, 1)`. Returns the clipped rows and how
/// many factors came out below 1.
fn clip(x: &Tensor, threshold: f32) -> Result<(Tensor, usize)> {
    let dev = x.device();
    let norm = x
        .sqr()?
        .sum_keepdim(D::Minus1)?
        .sqrt()?
        .broadcast_add(&scalar(1e-6, dev)?)?;
    let factor = scalar(threshold, dev)?
        .broadcast_div(&norm)?
        .clamp(0f32, 1f32)?;
    let shrunk = factor
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .filter(|f| **f < 1.0)
        .count();
    Ok((x.broadcast_mul(&factor)?, shrunk))
}

/// Causal depthwise conv with a residual over `c` of shape `(tokens,
/// channels)`, as `refops::conv`: `taps` holds `[channel][k]` with tap
/// `n_conv - 1` on the current token, and `y = (c + conv) / sqrt(n_conv + 1)`.
/// Built from shifted copies of `c` (one per tap), no kernel.
#[expect(clippy::cast_precision_loss, reason = "n_conv is a small tap count")]
fn conv(c: &Tensor, taps: &[f32], n_conv: usize) -> Result<Tensor> {
    let (t_n, ch) = c.dims2()?;
    let dev = c.device();
    // [k][channel], so each tap is one contiguous row
    let taps_k = Tensor::from_vec(taps.to_vec(), (ch, n_conv), dev)?
        .t()?
        .contiguous()?;
    let mut acc = c.zeros_like()?;
    for k in 0..n_conv {
        // tap k reads token t - (n_conv - 1 - k)
        let shift = n_conv - 1 - k;
        if shift >= t_n {
            continue;
        }
        let shifted = if shift == 0 {
            c.clone()
        } else {
            c.pad_with_zeros(0, shift, 0)?.narrow(0, 0, t_n)?
        };
        acc = (acc + shifted.broadcast_mul(&taps_k.narrow(0, k, 1)?)?)?;
    }
    let norm = ((n_conv + 1) as f32).sqrt();
    Ok((c + acc)?.broadcast_div(&scalar(norm, dev)?)?)
}

/// Softmax over the last dim.
fn softmax_last(x: &Tensor) -> Result<Tensor> {
    let m = x.max_keepdim(D::Minus1)?;
    let e = x.broadcast_sub(&m)?.exp()?;
    Ok(e.broadcast_div(&e.sum_keepdim(D::Minus1)?)?)
}

/// `(kv_heads, t, hd)` repeated so head `h` reads kv head `h / group`
/// (repeat-interleave, not tile): `(heads, t, hd)`.
fn expand_kv(x: &Tensor, group: usize) -> Result<Tensor> {
    let (kvh, t, hd) = x.dims3()?;
    Ok(x.unsqueeze(1)?
        .broadcast_as((kvh, group, t, hd))?
        .contiguous()?
        .reshape((kvh * group, t, hd))?)
}

fn host(t: &Tensor) -> Result<Vec<f32>> {
    Ok(t.flatten_all()?.to_vec1::<f32>()?)
}

/// Steps 3 to 5 on the device: Q, K, V and relative rows, each `(t, ...)`.
struct Qkvr {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    r: Tensor,
    clipped: ClipCounts,
}

fn qkvr_stage(up: &Up<'_>, dims: &Dims, attn_in: &Tensor) -> Result<Qkvr> {
    let cfg = up.cfg;
    let (t_n, heads, kvh, hd, n_rel, n_conv) = (
        dims.t_n,
        dims.heads,
        dims.kv_heads,
        dims.hd,
        dims.n_rel,
        dims.n_conv,
    );
    let (q_w, kv_w) = (dims.q_w(), dims.kv_w());
    let q_raw = up.project(LayerTensor::AttnQ, attn_in, q_w)?;
    let k_raw = up.project(LayerTensor::AttnK, attn_in, kv_w)?;
    let v_raw = up.project(LayerTensor::AttnV, attn_in, kv_w)?;
    let r_raw = up.project(LayerTensor::AttnRel, attn_in, n_rel * heads)?;
    let k_taps = up.host(&up.t0(LayerTensor::AttnKConv), kv_w * n_conv)?;
    let v_taps = up.host(&up.t0(LayerTensor::AttnVConv), kv_w * n_conv)?;
    let k_conv = conv(&k_raw, &k_taps, n_conv)?;
    let v_conv = conv(&v_raw, &v_taps, n_conv)?;

    let q_scale = up.vec(LayerTensor::AttnQClip, &[heads, hd])?;
    let (q, cq) = clip(
        &q_raw.reshape((t_n, heads, hd))?.broadcast_mul(&q_scale)?,
        cfg.qk_clip,
    )?;
    let (k, ck) = clip(&k_conv.reshape((t_n, kvh, hd))?, cfg.qk_clip)?;
    let v = rms(&v_conv.reshape((t_n, kvh, hd))?, cfg.rms_eps)?;
    let rel_scale = up.vec(LayerTensor::AttnRelClip, &[heads, n_rel])?;
    let (r, cr) = clip(
        &r_raw
            .reshape((t_n, heads, n_rel))?
            .broadcast_mul(&rel_scale)?,
        cfg.relative_clip,
    )?;
    Ok(Qkvr {
        q,
        k,
        v,
        r,
        clipped: ClipCounts {
            q: cq,
            k: ck,
            rel: cr,
        },
    })
}

/// Steps 6 to 8 on the device: the bias `(heads, t, kv)` and the attention
/// output `(t, hidden)` after the gate, `attn_output` and the post conv.
#[expect(clippy::cast_precision_loss, reason = "head_dim is 128")]
fn attn_stage(up: &Up<'_>, dims: &Dims, attn_in: &Tensor, rows: &Qkvr) -> Result<(Tensor, Tensor)> {
    let dev = up.dev;
    let (t_n, heads, hd, n_rel, ext) = (dims.t_n, dims.heads, dims.hd, dims.n_rel, dims.extent);

    // 6. bias: the relative table gathered by distance (pad row = zero row
    //    at index `extent` for far and future keys), dotted with each query's
    //    relative row, minus the sink
    let sinks = up.project(LayerTensor::AttnSinkProj, attn_in, heads)?;
    let table = up
        .vec(LayerTensor::AttnRelBias, &[ext, n_rel])?
        .pad_with_zeros(0, 0, 1)?;
    let idx_host = rel_index(t_n, t_n, ext);
    let idx = Tensor::from_slice(&idx_host, t_n * t_n, dev)?;
    let gathered = table
        .index_select(&idx, 0)?
        .reshape((t_n, t_n, n_rel))?
        .transpose(1, 2)?
        .contiguous()?;
    // (t, heads, n_rel) x (t, n_rel, kv) -> (t, heads, kv)
    let bias = rows.r.contiguous()?.matmul(&gathered)?;
    let kq_b = bias
        .broadcast_sub(&sinks.unsqueeze(2)?)?
        .transpose(0, 1)?
        .contiguous()?;

    // 7. causal sliding-window attention with a zero-logit sink: the window
    //    mask is exactly the cells off the pad row
    let mask: Vec<f32> = idx_host
        .iter()
        .map(|i| {
            if (*i as usize) < ext {
                0.0
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect();
    let mask = Tensor::from_vec(mask, (t_n, t_n), dev)?;
    let group = heads / dims.kv_heads;
    let q = rows.q.transpose(0, 1)?.contiguous()?;
    let k = expand_kv(&rows.k.transpose(0, 1)?.contiguous()?, group)?;
    let v = expand_kv(&rows.v.transpose(0, 1)?.contiguous()?, group)?;
    let scale = scalar(1.0 / (hd as f32).sqrt(), dev)?;
    let scores = q
        .matmul(&k.t()?)?
        .broadcast_mul(&scale)?
        .add(&kq_b)?
        .broadcast_add(&mask)?;
    let with_sink = Tensor::cat(
        &[&scores, &Tensor::zeros((heads, t_n, 1), DType::F32, dev)?],
        2,
    )?;
    let probs = softmax_last(&with_sink)?.narrow(2, 0, t_n)?.contiguous()?;
    let attn = probs
        .matmul(&v)?
        .transpose(0, 1)?
        .contiguous()?
        .reshape((t_n, dims.q_w()))?;

    // 8. output gate, attn_output, post conv
    let gate = up.project(LayerTensor::AttnGate, attn_in, dims.q_w())?;
    let attn = attn.mul(&sigmoid(&gate)?)?;
    let proj = up.project(LayerTensor::AttnOutput, &attn, dims.hid)?;
    let post = up.host(&up.t0(LayerTensor::AttnPostConv), dims.hid * dims.n_conv)?;
    Ok((kq_b, conv(&proj, &post, dims.n_conv)?))
}

/// Step 10: attention over the depth `[x, ffn_inp]` (eps 1e-6, no weight),
/// then the FFN norm: the router and expert input `(t, hidden)`.
#[expect(clippy::cast_precision_loss, reason = "hidden is a few thousand")]
fn ffn_input(up: &Up<'_>, hid: usize, x: &Tensor, ffn_inp: &Tensor) -> Result<Tensor> {
    let dev = up.dev;
    let res_q = up.vec(LayerTensor::FfnResQuery, &[hid])?;
    let normed = rms(&Tensor::stack(&[x, ffn_inp], 1)?, 1e-6)?;
    let scores = normed
        .broadcast_mul(&res_q)?
        .sum(D::Minus1)?
        .broadcast_mul(&scalar(1.0 / (hid as f32).sqrt(), dev)?)?;
    let weights = softmax_last(&scores)?.unsqueeze(2)?;
    let mixed = normed.broadcast_mul(&weights)?.sum(1)?;
    let ffn_norm = up.vec(LayerTensor::FfnNorm, &[hid])?;
    Ok(rms(&mixed, up.cfg.rms_eps)?.broadcast_mul(&ffn_norm)?)
}

/// One expert pick: the token, the expert and its routing weight.
#[derive(Debug, Clone, Copy)]
struct Slot {
    token: usize,
    expert: usize,
    weight: f32,
}

/// `expert_matmul_many` of 3-D tensor `t` for every slot, each chosen
/// expert called once over all its slots; `input(i)` is slot `i`'s input.
/// Returns `[slot][width]`.
fn per_expert(
    up: &Up<'_>,
    t: LayerTensor,
    slots: &[Slot],
    width: usize,
    input: impl Fn(usize) -> Vec<f32>,
) -> Result<Vec<f32>> {
    let wname = up.t0(t);
    let prefix = wname.trim_end_matches(".weight");
    let mut out = vec![0.0f32; slots.len() * width];
    for expert in 0..up.cfg.experts {
        let ids: Vec<usize> = (0..slots.len())
            .filter(|i| slots[*i].expert == expert)
            .collect();
        if ids.is_empty() {
            continue;
        }
        let ins: Vec<Vec<f32>> = ids.iter().map(|i| input(*i)).collect();
        let outs = up.src.expert_matmul_many(prefix, expert, &ins)?;
        for (i, row) in ids.iter().zip(outs) {
            if row.len() != width {
                return Err(err(format!("{wname} gives {}, want {width}", row.len())));
            }
            out[i * width..(i + 1) * width].copy_from_slice(&row);
        }
    }
    Ok(out)
}

/// `SiTU` over `(slots, 2 * ff)` gate-up rows on the device:
/// `beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb)` (`u` alone when `lb <= 0`).
fn situ(gu: &Tensor, ff: usize, beta: f32, lb: f32) -> Result<Tensor> {
    let dev = gu.device();
    let (gate_in, up_in) = (gu.narrow(1, 0, ff)?, gu.narrow(1, ff, ff)?);
    let gate = gate_in
        .broadcast_div(&scalar(beta, dev)?)?
        .tanh()?
        .broadcast_mul(&scalar(beta, dev)?)?
        .mul(&sigmoid(&gate_in)?)?;
    let upv = if lb > 0.0 {
        up_in
            .broadcast_div(&scalar(lb, dev)?)?
            .tanh()?
            .broadcast_mul(&scalar(lb, dev)?)?
    } else {
        up_in
    };
    Ok(gate.mul(&upv)?)
}

/// Steps 10 to 13: depth mix and FFN norm, router, `SiTU` experts and the post
/// conv. The top-k choice and the expert matmuls run on the host.
fn ffn_stage(up: &Up<'_>, dims: &Dims, x: &Tensor, ffn_inp: &Tensor) -> Result<Tensor> {
    let (cfg, dev) = (up.cfg, up.dev);
    let (t_n, hid) = (dims.t_n, dims.hid);
    let hs = ffn_input(up, hid, x, ffn_inp)?;

    // 11. router logits on the device, top-k on the host
    let logits = up
        .project(LayerTensor::FfnGateInp, &hs, cfg.experts)?
        .to_vec2::<f32>()?;
    let bias_name = up.t0(LayerTensor::ExpProbsBias);
    let bias = if up.src.has(&bias_name) {
        up.host(&bias_name, cfg.experts)?
    } else {
        Vec::new()
    };
    let used = cfg.experts_used.min(cfg.experts);
    // slot `t * used + j` is token t's j-th pick
    let slots: Vec<Slot> = logits
        .iter()
        .enumerate()
        .flat_map(|(token, l)| {
            route(l, &bias, cfg.experts_used, cfg.weights_scale)
                .into_iter()
                .map(move |(expert, weight)| Slot {
                    token,
                    expert,
                    weight,
                })
        })
        .collect();
    if slots.len() != t_n * used {
        return Err(err(format!(
            "router picked {} experts for {t_n} tokens, want {used} each",
            slots.len()
        )));
    }

    // 12. experts: matmuls on the host, SiTU and the weighted sum on the device
    let ff = cfg.expert_ffn;
    let hs_rows = hs.to_vec2::<f32>()?;
    let gu = per_expert(up, LayerTensor::FfnGateUpExps, &slots, 2 * ff, |i| {
        hs_rows[slots[i].token].clone()
    })?;
    let gu = Tensor::from_vec(gu, (slots.len(), 2 * ff), dev)?;
    let act = situ(&gu, ff, cfg.situ_beta, cfg.situ_linear_beta)?.to_vec2::<f32>()?;
    let down = per_expert(up, LayerTensor::FfnDownExps, &slots, hid, |i| {
        act[i].clone()
    })?;
    let weights: Vec<f32> = slots.iter().map(|s| s.weight).collect();
    let weights = Tensor::from_vec(weights, (t_n, used, 1), dev)?;
    let moe = Tensor::from_vec(down, (t_n, used, hid), dev)?
        .broadcast_mul(&weights)?
        .sum(1)?;

    // 13. the post conv
    let taps = up.host(&up.t0(LayerTensor::FfnPostConv), hid * dims.n_conv)?;
    conv(&moe, &taps, dims.n_conv)
}

/// [`layer0_metal`] over a bare config, so tests can run it on a synthetic one.
pub(crate) fn run_on(
    cfg: &InklingConfig,
    src: &dyn WeightSource,
    tokens: &[i32],
    dev: &Device,
) -> Result<Layer0Out> {
    let dims = Dims::new(cfg, tokens.len())?;
    let up = Up { cfg, src, dev };
    let (t_n, hid) = (dims.t_n, dims.hid);

    // 1. embedding rows, then the token-embedding norm
    let embd = Tensor::from_vec(embed_rows(cfg, src, tokens)?.concat(), (t_n, hid), dev)?;
    let tok_norm_w = up.host(global_name(Global::TokenEmbdNorm), hid)?;
    let tok_rms = rms(&embd, cfg.rms_eps)?;
    let x = tok_rms.broadcast_mul(&Tensor::from_vec(tok_norm_w, hid, dev)?)?;

    // 2. attention input norm
    let attn_norm = up.vec(LayerTensor::AttnNorm, &[hid])?;
    let attn_in = rms(&x, cfg.rms_eps)?.broadcast_mul(&attn_norm)?;

    // 3-5, 6-8
    let s = qkvr_stage(&up, &dims, &attn_in)?;
    let (kq_b, attn_out) = attn_stage(&up, &dims, &attn_in, &s)?;

    // 9. layer 0 starts residual block 0: no residual add
    let ffn_out = ffn_stage(&up, &dims, &x, &attn_out)?;
    let l_out = (&attn_out + &ffn_out)?;

    let attn_out = host(&attn_out)?;
    Ok(Layer0Out {
        inp_embd: host(&embd)?,
        tok_rms: host(&tok_rms)?,
        x: host(&x)?,
        qcur: host(&s.q)?,
        kcur: host(&s.k)?,
        vcur: host(&s.v)?,
        rcur: host(&s.r)?,
        clipped: s.clipped,
        kq_b: host(&kq_b)?,
        ffn_inp: attn_out.clone(),
        attn_out,
        ffn_out: host(&ffn_out)?,
        l_out: host(&l_out)?,
    })
}

/// Whether Metal device 0 is the virtualized GPU of a macOS VM ("Apple
/// Paravirtual device"), as on GitHub's macOS runners. Its float arithmetic
/// does not reproduce real Apple silicon's to the last bit, so the parity
/// gates and pinned digests (measured on real hardware) report a miss there
/// instead of failing; real hardware still gates them.
#[cfg(test)]
pub(crate) fn paravirtual_gpu() -> bool {
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        #[cfg(target_os = "macos")]
        if let Ok(candle_core::Device::Metal(d)) = candle_core::Device::new_metal(0) {
            use objc2_metal::MTLDevice as _;
            let raw: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLDevice> =
                d.device().as_ref();
            return raw.name().to_string().contains("Paravirtual");
        }
        false
    })
}

/// Asserts `ok`, unless the GPU is paravirtual, where the miss is printed.
#[cfg(test)]
pub(crate) fn gpu_gate(ok: bool, what: impl FnOnce() -> String) {
    if ok {
        return;
    }
    let msg = what();
    assert!(paravirtual_gpu(), "{msg}");
    eprintln!("paravirtual GPU, not gated: {msg}");
}

/// [`gpu_gate`] for a result computed on `dev`: a CPU result always asserts.
#[cfg(test)]
pub(crate) fn device_gate(dev: &candle_core::Device, ok: bool, what: impl FnOnce() -> String) {
    if dev.is_cpu() {
        assert!(ok, "{}", what());
    } else {
        gpu_gate(ok, what);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::InklingConfig;
    use crate::fixture::rel_rms;
    use crate::reflayer0::tests::{synth, tiny_cfg};
    use crate::reflayer0::{Emulate, run};

    /// The devices to check on: always the CPU, plus Metal when there is one.
    fn devices() -> Vec<Device> {
        let mut v = vec![Device::Cpu];
        match Device::new_metal(0) {
            Ok(d) => v.push(d),
            Err(e) => eprintln!("no Metal device, checking on the CPU only: {e}"),
        }
        v
    }

    /// Runs both paths on `cfg` and asserts every output field agrees.
    fn agree(cfg: &InklingConfig, toks: &[i32]) {
        let src = synth(cfg);
        let want = run(cfg, &src, toks, Emulate::default()).unwrap();
        for dev in devices() {
            let got = run_on(cfg, &src, toks, &dev).unwrap();
            let fields = [
                ("inp_embd", &got.inp_embd, &want.inp_embd),
                ("tok_rms", &got.tok_rms, &want.tok_rms),
                ("x", &got.x, &want.x),
                ("qcur", &got.qcur, &want.qcur),
                ("kcur", &got.kcur, &want.kcur),
                ("vcur", &got.vcur, &want.vcur),
                ("rcur", &got.rcur, &want.rcur),
                ("kq_b", &got.kq_b, &want.kq_b),
                ("attn_out", &got.attn_out, &want.attn_out),
                ("ffn_inp", &got.ffn_inp, &want.ffn_inp),
                ("ffn_out", &got.ffn_out, &want.ffn_out),
                ("l_out", &got.l_out, &want.l_out),
            ];
            for (label, a, b) in fields {
                assert_eq!(a.len(), b.len(), "{label} on {dev:?}");
                let e = rel_rms(a, b);
                println!("{label} on {dev:?}: {e:.3e}");
                // f32 everywhere; the scalar path sums projections in f64.
                // Worst measured 5.9e-7 (ffn_out on Metal, grouped config:
                // 24 values on a hidden size of 4), gate 2x that
                assert!(e <= 1.2e-6, "{label} on {dev:?}: rel_rms {e:.3e}");
            }
            assert_eq!(got.clipped, want.clipped, "clip counts on {dev:?}");
        }
    }

    #[test]
    fn the_device_layer_matches_the_scalar_one_on_a_synthetic_config() {
        agree(&tiny_cfg(), &[2, 0, 1, 3, 3, 1]);
        // two kv heads, so head h must read kv head h / 2 (not h % 2)
        let mut grouped = tiny_cfg();
        grouped.heads = 4;
        grouped.kv_heads = 2;
        agree(&grouped, &[2, 0, 1, 3, 3, 1]);
    }

    #[test]
    fn the_window_and_both_clips_match_the_scalar_layer() {
        // a window shorter than the prompt, and thresholds every Q, K and
        // relative row exceeds (the oracle prompt clips no Q or K row and
        // never leaves the window, so only this test covers them)
        let mut cfg = tiny_cfg();
        cfg.sliding_window = 2;
        // distinct thresholds, so using one for the other fails
        cfg.qk_clip = 0.05;
        cfg.relative_clip = 0.03;
        let toks = [0, 1, 2, 3, 2];
        let src = synth(&cfg);
        let want = run(&cfg, &src, &toks, Emulate::default()).unwrap();
        assert!(want.clipped.q > 0 && want.clipped.k > 0 && want.clipped.rel > 0);
        agree(&cfg, &toks);
    }

    #[test]
    fn bad_tokens_are_errors_on_the_device_too() {
        let cfg = tiny_cfg();
        let src = synth(&cfg);
        let e = run_on(&cfg, &src, &[4], &Device::Cpu).unwrap_err();
        assert!(e.0.contains("token 4"), "{e}");
        let e = run_on(&cfg, &src, &[], &Device::Cpu).unwrap_err();
        assert!(e.0.contains("at least one token"), "{e}");
    }
}
