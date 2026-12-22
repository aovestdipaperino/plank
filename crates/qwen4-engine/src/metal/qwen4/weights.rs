// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Resident Qwen4 weights on Metal: every trunk layer tensor (all 256 routed
//! experts of every layer, no slot cache or host routing), `output`, and
//! `output_hc_*`, each in its own shared-storage [`Buffer`], read directly
//! from the GGUF file with `pread` (`read_exact_at`) on 8 reader threads
//! without caching a second copy in host RAM.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

use crate::metal::{Buffer, Context};
use crate::quant::{bf16, f16, f32 as qf32, q4_k, q5_0, q6_k, q8_0};
use crate::qwen4::model::{
    AttnWeights, FfnWeights, GdnWeights, HcWeights, Mixer, Model, PleWeights, TensorRef, WType,
};
use crate::{Error, Result};

/// Reader threads used by [`Weights::load`] to fill Metal buffers in file
/// order.
const READ_THREADS: usize = 8;

/// One resident tensor: its own shared buffer, filled by `pread`.
#[derive(Debug)]
pub struct Res {
    pub buf: Buffer,
    pub ty: WType,
    pub cols: usize,
    pub rows: usize,
}

/// One resident hyper-connection mix (`hc_attn_*`, `hc_ffn_*`, or
/// `output_hc_*` with `inject: None`).
#[derive(Debug)]
pub struct ResHc {
    pub norm: Res,
    pub down: Res,
    pub up: Res,
    pub inject: Option<Res>,
}

/// Resident Gated `DeltaNet` weights for one linear-attention layer.
#[derive(Debug)]
pub struct ResGdn {
    pub qkv: Res,
    pub gate: Res,
    pub alpha: Res,
    pub beta: Res,
    pub conv: Res,
    pub a: Res,
    pub dt_bias: Res,
    pub norm: Res,
    pub out: Res,
}

/// Resident gated GQA attention and QSA indexer weights for one full
/// attention layer.
#[derive(Debug)]
pub struct ResAttn {
    pub q: Res,
    pub k: Res,
    pub v: Res,
    pub q_norm: Res,
    pub k_norm: Res,
    pub out: Res,
    pub idx_q: Res,
    pub idx_k: Res,
    pub idx_q_norm: Res,
    pub idx_k_norm: Res,
}

/// Resident per-layer embedding (PLE) weights (layer 1 only).
#[derive(Debug)]
pub struct ResPle {
    pub key: Res,
    pub value: Res,
    pub norm_key: Res,
    pub norm_query: Res,
    pub norm_conv: Res,
    pub conv: Res,
}

/// All 256 routed experts and the shared expert of one layer, one buffer per
/// tensor, indexed on the GPU by expert id.
#[derive(Debug)]
pub struct ResFfn {
    pub router: Res,
    pub shexp_gate_inp: Res,
    pub gate_shexp: Res,
    pub up_shexp: Res,
    pub down_shexp: Res,
    pub gate_exps: Res,
    pub up_exps: Res,
    pub down_exps: Res,
}

/// One layer's resident token mixer.
#[derive(Debug)]
pub enum ResMixer {
    Gdn(ResGdn),
    Attn(ResAttn),
}

/// One resident trunk layer.
#[derive(Debug)]
pub struct ResLayer {
    pub hc_attn: ResHc,
    pub hc_ffn: ResHc,
    pub mixer: ResMixer,
    pub ple: Option<ResPle>,
    pub ffn: ResFfn,
}

/// Resident layer-40 MTP predictor weights (`blk.40.*` and `blk.40.nextn.*`).
#[derive(Debug)]
pub struct ResMtpLayer {
    pub hc_attn: ResHc,
    pub hc_ffn: ResHc,
    pub attn: ResAttn,
    pub ffn: ResFfn,
    pub eh_proj: Res,
    pub enorm: Res,
    pub hnorm: Res,
    pub hc_head: ResHc,
}

/// Every Qwen4 weight kept resident on Metal.
#[derive(Debug)]
pub struct Weights {
    pub layers: Vec<ResLayer>,
    pub mtp: Option<ResMtpLayer>,
    pub output: Res,
    pub output_hc: ResHc,
    bytes: u64,
}

struct ReadJob<'a> {
    name: &'a str,
    shard: usize,
    offset: u64,
    src_ty: WType,
    dst_ty: WType,
    src_bytes: usize,
    cols: usize,
    rows: usize,
    buf: Buffer,
}

/// Target Metal storage type for `t`.
///
/// Oracle checkpoints already satisfy every kernel's native type, so this is
/// the identity for them. Standard `llama.cpp` / `ggml-org` checkpoints store
/// some hyper-connection, `ssm_beta_alpha`, and `ple_conv1d` tensors as `BF16`
/// or `Q8_0`; converting those small tensors once at load time keeps every
/// fast Metal kernel and decode fusion (`hc::combine_norm_mix`, `gdn_front`,
/// `ple_conv`) active with zero runtime overhead.
fn metal_target_type(t: &TensorRef) -> WType {
    if t.name.ends_with("_inject.weight") && t.ty != WType::F16 {
        return WType::F16;
    }
    if t.name.ends_with("ple_conv1d.weight") && t.ty == WType::Bf16 {
        return WType::F32;
    }
    // `hc_gate_mix` has a native Q4_K kernel (`kernel_qwen4_hc_gate_mix_q4k_t*`,
    // 3.56x smaller than F16) and an M5 prefetch kernel for F16 (`*_f16_pf`);
    // keep Q4_K native when K % 256 == 0, and keep F16 / convert other types to F16.
    if t.name.ends_with("hc_attn_up.weight")
        || t.name.ends_with("hc_ffn_up.weight")
        || t.name.ends_with("output_hc_up.weight")
        || t.name.ends_with("hc_head_up.weight")
    {
        if t.ty == WType::Q4K && t.cols().is_multiple_of(256) {
            return WType::Q4K;
        }
        if t.ty != WType::F16 {
            return WType::F16;
        }
    }
    // Routed experts: Metal MoE kernels support Q4_K, Q6_K, and Q8_0 natively.
    if t.dims.len() == 3 {
        return t.ty;
    }
    // Dense projections (`dense::gemv` / `gdn_front` / `output`): keep native
    // Q4_K and Q6_K when K is a multiple of 256 (all Qwen4/LeanQwen projections
    // satisfy this); convert remaining BF16/Q5_0/unaligned tensors to Q8_0/F16.
    if matches!(t.ty, WType::Q4K | WType::Q6K)
        && t.cols().is_multiple_of(256)
        && !t.name.ends_with("indexer.q_proj.weight")
        && !t.name.ends_with("indexer.k_proj.weight")
    {
        return t.ty;
    }
    if matches!(t.ty, WType::Bf16 | WType::Q4K | WType::Q6K | WType::Q5_0)
        && !t.name.ends_with("indexer.q_proj.weight")
        && !t.name.ends_with("indexer.k_proj.weight")
    {
        return if t.cols().is_multiple_of(32) {
            WType::Q8_0
        } else {
            WType::F16
        };
    }
    t.ty
}

fn metal_byte_len(t: &TensorRef, dst_ty: WType) -> u64 {
    if dst_ty == t.ty {
        t.byte_len()
    } else {
        dst_ty.row_bytes(t.cols()) as u64 * t.rows() as u64
    }
}

impl Weights {
    /// Reads every [`Model::metal_resident`] tensor into its own shared
    /// Metal buffer using 8 reader threads over a file-ordered work queue,
    /// each calling `read_exact_at` straight into the buffer's contents via
    /// [`Buffer::slice_mut`].
    ///
    /// # Errors
    /// - [`Error::Unsupported`] if any tensor exceeds `ctx.max_buffer_len()`
    ///   or `resident_bytes + extra > ctx.recommended_working_set()` (checked
    ///   before allocating or reading anything).
    /// - [`Error::Metal`] if buffer allocation fails.
    /// - [`Error::Io`] if a file read fails.
    pub fn load(ctx: &Context, m: &Model, extra: u64) -> Result<Self> {
        let tensors = m.metal_resident();
        let max_buf = ctx.max_buffer_len() as u64;
        let mut total = 0u64;
        for t in &tensors {
            let dst_ty = metal_target_type(t);
            let len = metal_byte_len(t, dst_ty);
            if len > max_buf {
                return Err(Error::Unsupported(format!(
                    "tensor {} ({len} bytes) exceeds Metal maxBufferLength ({max_buf})",
                    t.name
                )));
            }
            total = total.saturating_add(len);
        }
        let working_set = ctx.recommended_working_set();
        if total.saturating_add(extra) > working_set {
            return Err(Error::Unsupported(format!(
                "Qwen4 Metal resident weights ({total} bytes) + extra ({extra} bytes) \
                 exceed recommendedMaxWorkingSetSize ({working_set} bytes)"
            )));
        }

        let mut queue = VecDeque::with_capacity(tensors.len());
        for t in &tensors {
            let dst_ty = metal_target_type(t);
            let len = usize::try_from(metal_byte_len(t, dst_ty))
                .map_err(|_| Error::Unsupported(format!("tensor {} size overflow", t.name)))?;
            let src_bytes = usize::try_from(t.byte_len())
                .map_err(|_| Error::Unsupported(format!("tensor {} size overflow", t.name)))?;
            let buf = ctx.buffer_lazy(len)?;
            queue.push_back(ReadJob {
                name: t.name.as_str(),
                shard: t.shard(),
                offset: t.file_offset(),
                src_ty: t.ty,
                dst_ty,
                src_bytes,
                cols: t.cols(),
                rows: t.rows(),
                buf,
            });
        }

        let mut map = read_buffers(m, queue)?;
        let output = take_res(&mut map, m.output())?;
        let output_hc = take_hc(&mut map, m.output_hc())?;
        let n_trunk = m.config().n_trunk();
        let mut layers = Vec::with_capacity(n_trunk);
        for il in 0..n_trunk {
            let l = m.layer(il);
            let hc_attn = take_hc(&mut map, &l.hc_attn)?;
            let hc_ffn = take_hc(&mut map, &l.hc_ffn)?;
            let mixer = match &l.mixer {
                Mixer::Gdn(w) => ResMixer::Gdn(take_gdn(&mut map, w)?),
                Mixer::Attn(w) => ResMixer::Attn(take_attn(&mut map, w)?),
            };
            let ple = match &l.ple {
                Some(p) => Some(take_ple(&mut map, p)?),
                None => None,
            };
            let ffn = take_ffn(&mut map, &l.ffn)?;
            layers.push(ResLayer {
                hc_attn,
                hc_ffn,
                mixer,
                ple,
                ffn,
            });
        }
        let mtp = match m.mtp() {
            Some(mtp) => {
                let Mixer::Attn(attn_w) = &mtp.layer.mixer else {
                    return Err(Error::Format("MTP layer 40 mixer must be attention".into()));
                };
                Some(ResMtpLayer {
                    hc_attn: take_hc(&mut map, &mtp.layer.hc_attn)?,
                    hc_ffn: take_hc(&mut map, &mtp.layer.hc_ffn)?,
                    attn: take_attn(&mut map, attn_w)?,
                    ffn: take_ffn(&mut map, &mtp.layer.ffn)?,
                    eh_proj: take_res(&mut map, &mtp.eh_proj)?,
                    enorm: take_res(&mut map, &mtp.enorm)?,
                    hnorm: take_res(&mut map, &mtp.hnorm)?,
                    hc_head: take_hc(&mut map, &mtp.hc_head)?,
                })
            }
            None => None,
        };
        debug_assert!(map.is_empty(), "unclaimed Metal weight buffers");

        Ok(Self {
            layers,
            mtp,
            output,
            output_hc,
            bytes: total,
        })
    }

    /// Total bytes held across every resident weight buffer.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }
}

fn read_buffers<'a>(
    m: &Model,
    queue: VecDeque<ReadJob<'a>>,
) -> Result<HashMap<&'a str, (Buffer, WType)>> {
    let count = queue.len();
    let work = Mutex::new(queue);
    let done: Mutex<HashMap<&str, (Buffer, WType)>> = Mutex::new(HashMap::with_capacity(count));
    let first_err: Mutex<Option<Error>> = Mutex::new(None);
    let n_threads = READ_THREADS.min(count.max(1));

    std::thread::scope(|s| {
        for _ in 0..n_threads {
            s.spawn(|| {
                loop {
                    if first_err
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .is_some()
                    {
                        return;
                    }
                    let job = work
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .pop_front();
                    let Some(mut job) = job else { return };
                    let res = if job.src_ty == job.dst_ty {
                        let len = job.buf.len();
                        m.read_exact_at(job.shard, job.buf.slice_mut(0, len), job.offset)
                    } else {
                        read_and_convert(m, &mut job)
                    };
                    if let Err(e) = res {
                        let mut slot = first_err
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if slot.is_none() {
                            *slot = Some(e);
                        }
                        return;
                    }
                    done.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .insert(job.name, (job.buf, job.dst_ty));
                }
            });
        }
    });

    if let Some(e) = first_err
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
    {
        return Err(e);
    }
    Ok(done
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner))
}

fn read_and_convert(m: &Model, job: &mut ReadJob<'_>) -> Result<()> {
    let mut raw = vec![0u8; job.src_bytes];
    m.read_exact_at(job.shard, &mut raw, job.offset)?;
    let src_rb = job.src_ty.row_bytes(job.cols);
    let dst_rb = job.dst_ty.row_bytes(job.cols);
    let mut f32_row = vec![0.0f32; job.cols];
    let dst_len = job.buf.len();
    let dst = job.buf.slice_mut(0, dst_len);
    for r in 0..job.rows {
        let src_row = &raw[r * src_rb..(r + 1) * src_rb];
        match job.src_ty {
            WType::Bf16 => bf16::dequant_row(src_row, &mut f32_row),
            WType::Q8_0 => q8_0::dequant_row(src_row, &mut f32_row),
            WType::Q6K => q6_k::dequant_row(src_row, &mut f32_row),
            WType::Q4K => q4_k::dequant_row(src_row, &mut f32_row),
            WType::Q5_0 => q5_0::dequant_row(src_row, &mut f32_row),
            WType::F32 => qf32::dequant_row(src_row, &mut f32_row),
            WType::F16 => f16::dequant_row(src_row, &mut f32_row),
            other @ (WType::Iq4Nl | WType::Mxfp4) => {
                return Err(Error::Unsupported(format!(
                    "cannot convert {} from {other:?} to {:?}",
                    job.name, job.dst_ty
                )));
            }
        }
        let dst_row = &mut dst[r * dst_rb..(r + 1) * dst_rb];
        match job.dst_ty {
            WType::F16 => {
                for (i, &v) in f32_row.iter().enumerate() {
                    let h = f16::from_f32(v).to_le_bytes();
                    dst_row[2 * i] = h[0];
                    dst_row[2 * i + 1] = h[1];
                }
            }
            WType::F32 => {
                for (i, &v) in f32_row.iter().enumerate() {
                    let b = v.to_le_bytes();
                    dst_row[4 * i..4 * i + 4].copy_from_slice(&b);
                }
            }
            WType::Q8_0 => q8_0::quantize_row(&f32_row, dst_row),
            other => {
                return Err(Error::Unsupported(format!(
                    "cannot convert {} to {other:?}",
                    job.name
                )));
            }
        }
    }
    Ok(())
}

fn take_res(map: &mut HashMap<&str, (Buffer, WType)>, t: &TensorRef) -> Result<Res> {
    let (buf, ty) = map
        .remove(t.name.as_str())
        .ok_or_else(|| Error::Format(format!("missing resident buffer for {}", t.name)))?;
    Ok(Res {
        buf,
        ty,
        cols: t.cols(),
        rows: t.rows(),
    })
}

fn take_hc(map: &mut HashMap<&str, (Buffer, WType)>, h: &HcWeights) -> Result<ResHc> {
    Ok(ResHc {
        norm: take_res(map, &h.norm)?,
        down: take_res(map, &h.down)?,
        up: take_res(map, &h.up)?,
        inject: match &h.inject {
            Some(inj) => Some(take_res(map, inj)?),
            None => None,
        },
    })
}

fn take_gdn(map: &mut HashMap<&str, (Buffer, WType)>, w: &GdnWeights) -> Result<ResGdn> {
    Ok(ResGdn {
        qkv: take_res(map, &w.qkv)?,
        gate: take_res(map, &w.gate)?,
        alpha: take_res(map, &w.alpha)?,
        beta: take_res(map, &w.beta)?,
        conv: take_res(map, &w.conv)?,
        a: take_res(map, &w.a)?,
        dt_bias: take_res(map, &w.dt_bias)?,
        norm: take_res(map, &w.norm)?,
        out: take_res(map, &w.out)?,
    })
}

fn take_attn(map: &mut HashMap<&str, (Buffer, WType)>, w: &AttnWeights) -> Result<ResAttn> {
    Ok(ResAttn {
        q: take_res(map, &w.q)?,
        k: take_res(map, &w.k)?,
        v: take_res(map, &w.v)?,
        q_norm: take_res(map, &w.q_norm)?,
        k_norm: take_res(map, &w.k_norm)?,
        out: take_res(map, &w.output)?,
        idx_q: take_res(map, &w.idx_q)?,
        idx_k: take_res(map, &w.idx_k)?,
        idx_q_norm: take_res(map, &w.idx_q_norm)?,
        idx_k_norm: take_res(map, &w.idx_k_norm)?,
    })
}

fn take_ple(map: &mut HashMap<&str, (Buffer, WType)>, p: &PleWeights) -> Result<ResPle> {
    Ok(ResPle {
        key: take_res(map, &p.key)?,
        value: take_res(map, &p.value)?,
        norm_key: take_res(map, &p.norm_key)?,
        norm_query: take_res(map, &p.norm_query)?,
        norm_conv: take_res(map, &p.norm_conv)?,
        conv: take_res(map, &p.conv)?,
    })
}

fn take_ffn(map: &mut HashMap<&str, (Buffer, WType)>, f: &FfnWeights) -> Result<ResFfn> {
    Ok(ResFfn {
        router: take_res(map, &f.router)?,
        shexp_gate_inp: take_res(map, &f.shexp_gate_inp)?,
        gate_shexp: take_res(map, &f.gate_shexp)?,
        up_shexp: take_res(map, &f.up_shexp)?,
        down_shexp: take_res(map, &f.down_shexp)?,
        gate_exps: take_res(map, &f.gate_exps.tensor)?,
        up_exps: take_res(map, &f.up_exps.tensor)?,
        down_exps: take_res(map, &f.down_exps.tensor)?,
    })
}
