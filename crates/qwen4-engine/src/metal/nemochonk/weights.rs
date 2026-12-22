// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Resident `NemoChonk` weights on Metal: every trunk tensor (all routed
//! experts of every block), `output_norm`, `hc_head_read` and `output`, each
//! in its own shared-storage [`Buffer`], read from the GGUF file with `pread`
//! on 8 reader threads straight into the buffer. Nothing passes through the
//! CPU [`Model`]'s lazy caches, so the model is never held twice
//! ([`Model::resident_bytes`] stays 0).
//!
//! What each tensor becomes follows how the CPU reference reads it:
//! - a tensor read whole as values ([`Model::f32s`]: norms, biases, the
//!   hyper-connection read/mix/write vectors, `ssm_conv1d`, `ssm_a`,
//!   `ssm_dt`) is an f32 [`Buffer`];
//! - a matrix read by rows ([`Model::rows`], [`Model::expert`]) is a [`Res`].
//!   `Q8_0` and MXFP4 stay byte-for-byte as in the file;
//! - either way a BF16 or F16 tensor (the shipped file's hyper-connection
//!   mixes and `indexer.proj`) is converted to f32 once at load, and an F32
//!   one is read as is.
//!
//! `token_embd` stays host-side ([`EmbdRows`], one row per token), as on the
//! CPU: 855 MB in the shipped file, of which a step reads one row.

use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, PoisonError};

use crate::metal::qwen4::weights::Res;
use crate::metal::{Buffer, Context};
use crate::nemochonk::model::{
    AttnW, EmbdRows, FfnW, GdnW, HcRead, HcWrite, Layer, MixerW, Model, MoeW, MtpLayer, MtpMoeW,
    Tensor,
};
use crate::quant::{bf16, f16};
use crate::qwen4::model::WType;
use crate::{Error, Result};

/// Reader threads filling the buffers, as Qwen4's loader.
const READ_THREADS: usize = 8;

/// A hyper-connection read: the stream-mixing vector and the norm, f32.
#[derive(Debug)]
pub struct HcReadRes {
    pub read: Buffer,
    pub norm: Buffer,
}

/// A hyper-connection write: the `n_stream x n_stream` mix and the write
/// vector, f32.
#[derive(Debug)]
pub struct HcWriteRes {
    pub mix: Buffer,
    pub write: Buffer,
}

/// GDN `q`/`k`/`v` input projections: fused into one contiguous `[nq+nk+nv, E]`
/// matrix at load time when all three share type and width (the shipped model
/// and the Metal toy), so one `gemv` writes `qkv` directly with no `pack_cols`.
#[derive(Debug)]
pub enum QkvRes {
    Fused(Res),
    Split { wq: Res, wk: Res, wv: Res },
}

/// A gated delta net block ([`GdnW`]).
#[derive(Debug)]
pub struct GdnRes {
    pub qkv: QkvRes,
    pub wg: Res,
    pub wo: Res,
    /// `ssm_conv1d`, `[conv, channels]` f32.
    pub conv: Buffer,
    pub alpha: Res,
    pub beta: Res,
    pub a: Buffer,
    pub dt_b: Buffer,
    pub norm: Buffer,
}

/// An MQA attention block with its lightning indexer ([`AttnW`]).
#[derive(Debug)]
pub struct AttnRes {
    pub wq: Res,
    pub wk: Res,
    pub wv: Res,
    pub wo: Res,
    pub idx_k: Res,
    pub idx_k_norm: Buffer,
    pub idx_k_norm_b: Buffer,
    pub idx_q_norm: Buffer,
    pub idx_q_norm_b: Buffer,
    pub idx_q_b: Res,
    /// `indexer.proj`: BF16 in the shipped file, f32 here.
    pub idx_proj: Res,
}

/// The latent `MoE` half ([`MoeW`]). `up_exps`/`down_exps` hold every
/// expert, MXFP4, `rows` counting all experts' rows.
#[derive(Debug)]
pub struct MoeRes {
    /// `hc_moe_read` and `ffn_pre_exp_norm`.
    pub read: HcReadRes,
    pub gate: Res,
    pub bias: Buffer,
    pub latent_down: Res,
    pub latent_up: Res,
    pub routed_norm: Buffer,
    pub up_exps: Res,
    pub down_exps: Res,
    pub up_sh: Res,
    pub down_sh: Res,
}

/// A dense `relu^2` FFN ([`DenseW`](crate::nemochonk::model::DenseW)).
#[derive(Debug)]
pub struct DenseRes {
    pub up: Res,
    pub down: Res,
}

#[derive(Debug)]
pub enum MixerRes {
    Gdn(GdnRes),
    Attn(AttnRes),
}

#[derive(Debug)]
pub enum FfnRes {
    None,
    Dense(Box<DenseRes>),
    Moe(Box<MoeRes>),
}

/// One resident trunk block ([`Layer`]).
#[derive(Debug)]
pub struct LayerW {
    pub attn_read: HcReadRes,
    pub attn_write: HcWriteRes,
    pub mixer: MixerRes,
    pub ffn_read: Option<HcReadRes>,
    pub ffn_write: Option<HcWriteRes>,
    pub ffn: FfnRes,
}

/// The latent `MoE` half of the MTP block (no hyper-connections).
#[derive(Debug)]
pub struct MtpMoeRes {
    pub pre_exp_norm: Option<Buffer>,
    pub gate: Res,
    pub bias: Buffer,
    pub latent_down: Res,
    pub latent_up: Res,
    pub routed_norm: Buffer,
    pub up_exps: Res,
    pub down_exps: Res,
    pub up_sh: Res,
    pub down_sh: Res,
}

/// Resident MTP (`blk.{n_layer}.*` / `nextn.*`) block on Metal.
#[derive(Debug)]
pub struct MtpRes {
    pub enorm: Buffer,
    pub hnorm: Buffer,
    pub eh_proj: Res,
    pub shared_head_norm: Buffer,
    pub attn_norm: Buffer,
    pub attn: AttnRes,
    pub ffn_norm: Buffer,
    pub moe: MtpMoeRes,
    pub expert_width: usize,
}

/// Every `NemoChonk` weight the Metal backend uses.
#[derive(Debug)]
pub struct NemoWeights {
    /// `token_embd`, host-side: one `pread` per token.
    pub embd: EmbdRows,
    /// Optional GPU-resident `Q8_0` copy of `token_embd` (loaded when MTP is
    /// present and RAM allows) for zero-host-sync GPU embedding lookup in
    /// single-batch speculative draft + verify.
    pub embd_gpu: Option<Buffer>,
    pub output: Res,
    /// Optional `Q4_0` draft-only quantization of `output.weight` (1.89× less
    /// DRAM traffic per MTP draft step; trunk verification always uses the
    /// unmodified `output`).
    pub output_draft_q4: Option<Buffer>,
    pub output_norm: Buffer,
    pub head_read: Buffer,
    pub layers: Vec<LayerW>,
    pub mtp: Option<Box<MtpRes>>,
    bytes: u64,
}

/// What [`load`] would upload: the total and the largest tensor, as held on
/// Metal (after any conversion to f32).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    pub total: u64,
    pub largest: String,
    pub largest_bytes: u64,
}

/// The Metal storage type of `t`: F32 for every float tensor (BF16 and F16
/// are converted), the file's own type for `Q8_0` and MXFP4.
fn metal_type(t: &Tensor) -> WType {
    match t.ty {
        WType::F32 | WType::F16 | WType::Bf16 => WType::F32,
        other => other,
    }
}

/// `t`'s byte length on Metal.
fn metal_bytes(t: &Tensor) -> u64 {
    if metal_type(t) == t.ty {
        t.byte_len()
    } else {
        4 * t.n_elems() as u64
    }
}

/// The upload [`Plan`] for `m`; reads nothing.
#[must_use]
pub fn plan(m: &Model) -> Plan {
    plan_of(
        m.trunk_tensors()
            .iter()
            .map(|t| (t.name.as_str(), metal_bytes(t))),
    )
}

fn plan_of<'a>(sizes: impl Iterator<Item = (&'a str, u64)>) -> Plan {
    let mut p = Plan {
        total: 0,
        largest: String::new(),
        largest_bytes: 0,
    };
    for (name, bytes) in sizes {
        p.total = p.total.saturating_add(bytes);
        if bytes > p.largest_bytes {
            p.largest_bytes = bytes;
            p.largest = name.to_string();
        }
    }
    p
}

/// Refuses a plan whose largest tensor exceeds `max_buf` or whose total
/// exceeds `working_set`.
fn check(p: &Plan, max_buf: u64, working_set: u64) -> Result<()> {
    if p.largest_bytes > max_buf {
        return Err(Error::Unsupported(format!(
            "NemoChonk tensor {} ({} bytes) exceeds Metal maxBufferLength ({max_buf} bytes)",
            p.largest, p.largest_bytes
        )));
    }
    if p.total > working_set {
        return Err(Error::Unsupported(format!(
            "NemoChonk Metal resident weights ({} bytes) exceed \
             recommendedMaxWorkingSetSize ({working_set} bytes)",
            p.total
        )));
    }
    Ok(())
}

struct ReadJob<'a> {
    t: &'a Tensor,
    buf: Buffer,
}

/// Loads every trunk tensor of `m` into Metal.
///
/// # Errors
/// - [`Error::Unsupported`] if a tensor exceeds `ctx.max_buffer_len()` or the
///   total exceeds `ctx.recommended_working_set()`, both checked before
///   anything is allocated or read, naming the tensor or the sizes.
/// - [`Error::Unsupported`] if the weights plus `extra` bytes (the caller's
///   KV cache, recurrent state, checkpoints and scratch) exceed the working
///   set, also checked before anything is allocated.
/// - [`Error::Metal`] if a buffer cannot be allocated.
/// - [`Error::Io`] if a read fails.
pub fn load(ctx: &Context, m: &Model, extra: u64) -> Result<NemoWeights> {
    let p = plan(m);
    let ws = ctx.recommended_working_set();
    check(&p, ctx.max_buffer_len() as u64, ws)?;
    if p.total.saturating_add(extra) > ws {
        return Err(Error::Unsupported(format!(
            "NemoChonk Metal weights ({} bytes) plus KV, state and scratch ({extra} bytes) \
             exceed recommendedMaxWorkingSetSize ({ws} bytes)",
            p.total
        )));
    }
    let tensors = m.trunk_tensors();
    let mut queue = VecDeque::with_capacity(tensors.len());
    for t in tensors {
        let len = usize::try_from(metal_bytes(t))
            .map_err(|_| Error::Unsupported(format!("tensor {} size overflow", t.name)))?;
        queue.push_back(ReadJob {
            t,
            buf: ctx.buffer_lazy(len)?,
        });
    }
    let mut map = read_all(m, queue)?;
    let mut layers = Vec::with_capacity(m.config().n_layer);
    for il in 0..m.config().n_layer {
        layers.push(take_layer(ctx, &mut map, m.layer(il))?);
    }
    let mtp = m
        .mtp()
        .map(|ml| take_mtp(&mut map, ml).map(Box::new))
        .transpose()?;
    let output = take_res(&mut map, m.output())?;
    let mut total_bytes = p.total;
    let embd_gpu = if mtp.is_some() {
        load_embd_gpu(ctx, m, total_bytes.saturating_add(extra), ws)?
    } else {
        None
    };
    if let Some(ref b) = embd_gpu {
        total_bytes = total_bytes.saturating_add(b.len() as u64);
    }
    let output_draft_q4 =
        if mtp.is_some() && std::env::var("PLANK_NEMO_MTP_Q4_HEAD").map_or(true, |v| v != "0") {
            build_draft_head_q4(ctx, &output, total_bytes.saturating_add(extra), ws)?
        } else {
            None
        };
    if let Some(ref b) = output_draft_q4 {
        total_bytes = total_bytes.saturating_add(b.len() as u64);
    }
    let w = NemoWeights {
        embd: m.embd_rows()?,
        embd_gpu,
        output,
        output_draft_q4,
        output_norm: take_buf(&mut map, m.output_norm())?,
        head_read: take_buf(&mut map, m.head_read())?,
        layers,
        mtp,
        bytes: total_bytes,
    };
    debug_assert!(map.is_empty(), "unclaimed NemoChonk Metal buffers");
    Ok(w)
}

/// Loads `token_embd` as a GPU-resident `Q8_0` buffer when it fits within `ws`.
fn load_embd_gpu(ctx: &Context, m: &Model, used: u64, ws: u64) -> Result<Option<Buffer>> {
    let t = m.token_embd();
    if t.ty != WType::Q8_0 || !t.cols().is_multiple_of(32) {
        return Ok(None);
    }
    let bytes = t.byte_len();
    if bytes > ctx.max_buffer_len() as u64 || used.saturating_add(bytes) > ws {
        return Ok(None);
    }
    let len = usize::try_from(bytes)
        .map_err(|_| Error::Unsupported("token_embd size overflow".into()))?;
    let mut buf = ctx.buffer_lazy(len)?;
    m.read_tensor_at(t, buf.slice_mut(0, len), 0)?;
    Ok(Some(buf))
}

/// Quantizes `output` (`Q8_0`) to a `Q4_0` draft-only buffer in parallel across
/// `READ_THREADS` when it fits within `ws`.
fn build_draft_head_q4(ctx: &Context, output: &Res, used: u64, ws: u64) -> Result<Option<Buffer>> {
    if output.ty != WType::Q8_0 || !output.cols.is_multiple_of(32) {
        return Ok(None);
    }
    let blocks_per_row = output.cols / 32;
    let q4_row_bytes = blocks_per_row * 18;
    let total_bytes = (output.rows * q4_row_bytes) as u64;
    if total_bytes > ctx.max_buffer_len() as u64 || used.saturating_add(total_bytes) > ws {
        return Ok(None);
    }
    let len = usize::try_from(total_bytes)
        .map_err(|_| Error::Unsupported("draft head q4 size overflow".into()))?;
    let mut dst_buf = ctx.buffer_lazy(len)?;
    let q8_row_bytes = blocks_per_row * 34;
    let src_bytes = output.buf.read_bytes(0, output.rows * q8_row_bytes);
    let dst_slice = dst_buf.slice_mut(0, len);
    let rows_per_chunk = output.rows.div_ceil(READ_THREADS).max(1);
    std::thread::scope(|s| {
        for (ci, dst_chunk) in dst_slice
            .chunks_mut(rows_per_chunk * q4_row_bytes)
            .enumerate()
        {
            let r0 = ci * rows_per_chunk;
            let n_rows = dst_chunk.len() / q4_row_bytes;
            let src_chunk = &src_bytes[r0 * q8_row_bytes..(r0 + n_rows) * q8_row_bytes];
            s.spawn(move || quantize_q8_0_to_q4_0(src_chunk, dst_chunk));
        }
    });
    Ok(Some(dst_buf))
}

/// Converts contiguous 34-byte `Q8_0` blocks into 18-byte `Q4_0` blocks
/// (low nibbles = elems `0..16`, high nibbles = elems `16..32`, offset 8).
fn quantize_q8_0_to_q4_0(src: &[u8], dst: &mut [u8]) {
    for (sb, db) in src
        .as_chunks::<34>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<18>().0.iter_mut())
    {
        let d_q8 = f16::to_f32(u16::from_le_bytes([sb[0], sb[1]]));
        let qs = &sb[2..34];
        let mut amax = 0i32;
        for &b in qs {
            let v = i32::from(b.cast_signed()).abs();
            if v > amax {
                amax = v;
            }
        }
        if amax == 0 || d_q8 == 0.0 {
            db.fill(0);
            continue;
        }
        #[expect(clippy::cast_precision_loss, reason = "amax is in 1..=127")]
        let amax_f = amax as f32;
        let d_q4 = d_q8 * amax_f / 7.0;
        let inv = 7.0 / amax_f;
        db[0..2].copy_from_slice(&f16::from_f32(d_q4).to_le_bytes());
        for j in 0..16 {
            #[expect(clippy::cast_possible_truncation, reason = "clamped to 0..=15")]
            #[expect(clippy::cast_sign_loss, reason = "clamped to 0..=15")]
            let lo = ((f32::from(qs[j].cast_signed()) * inv).round() as i32 + 8).clamp(0, 15) as u8;
            #[expect(clippy::cast_possible_truncation, reason = "clamped to 0..=15")]
            #[expect(clippy::cast_sign_loss, reason = "clamped to 0..=15")]
            let hi =
                ((f32::from(qs[j + 16].cast_signed()) * inv).round() as i32 + 8).clamp(0, 15) as u8;
            db[2 + j] = lo | (hi << 4);
        }
    }
}

impl NemoWeights {
    /// Bytes held across every resident weight buffer (not counting the
    /// 16-byte minimum of tiny buffers).
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }
}

fn read_all<'a>(m: &Model, queue: VecDeque<ReadJob<'a>>) -> Result<HashMap<&'a str, Buffer>> {
    let count = queue.len();
    let work = Mutex::new(queue);
    let done = Mutex::new(HashMap::with_capacity(count));
    let first_err: Mutex<Option<Error>> = Mutex::new(None);
    std::thread::scope(|s| {
        for _ in 0..READ_THREADS.min(count.max(1)) {
            s.spawn(|| {
                loop {
                    if first_err
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .is_some()
                    {
                        return;
                    }
                    let job = work
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .pop_front();
                    let Some(mut job) = job else { return };
                    if let Err(e) = read_one(m, &mut job) {
                        first_err
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .get_or_insert(e);
                        return;
                    }
                    done.lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .insert(job.t.name.as_str(), job.buf);
                }
            });
        }
    });
    if let Some(e) = first_err
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner)
    {
        return Err(e);
    }
    Ok(done.into_inner().unwrap_or_else(PoisonError::into_inner))
}

/// Fills `job.buf` with its tensor: the file bytes, or for BF16/F16 their f32
/// values. A buffer longer than the tensor (the 16-byte minimum) has its tail
/// zeroed.
fn read_one(m: &Model, job: &mut ReadJob<'_>) -> Result<()> {
    let t = job.t;
    let len = usize::try_from(metal_bytes(t))
        .map_err(|_| Error::Unsupported(format!("tensor {} size overflow", t.name)))?;
    let cap = job.buf.len();
    if metal_type(t) == t.ty {
        m.read_tensor_at(t, job.buf.slice_mut(0, len), 0)?;
    } else {
        let src_len = usize::try_from(t.byte_len())
            .map_err(|_| Error::Unsupported(format!("tensor {} size overflow", t.name)))?;
        let mut raw = vec![0u8; src_len];
        m.read_tensor_at(t, &mut raw, 0)?;
        let mut vals = vec![0.0f32; t.n_elems()];
        match t.ty {
            WType::Bf16 => bf16::dequant_row(&raw, &mut vals),
            WType::F16 => f16::dequant_row(&raw, &mut vals),
            other => {
                return Err(Error::Unsupported(format!(
                    "cannot convert {} from {other:?} to F32",
                    t.name
                )));
            }
        }
        let dst = job.buf.slice_mut(0, len);
        for (d, v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(&vals) {
            *d = v.to_le_bytes();
        }
    }
    job.buf.slice_mut(len, cap - len).fill(0);
    Ok(())
}

fn take_buf(map: &mut HashMap<&str, Buffer>, t: &Tensor) -> Result<Buffer> {
    map.remove(t.name.as_str())
        .ok_or_else(|| Error::Format(format!("missing resident buffer for {}", t.name)))
}

fn take_res(map: &mut HashMap<&str, Buffer>, t: &Tensor) -> Result<Res> {
    Ok(Res {
        buf: take_buf(map, t)?,
        ty: metal_type(t),
        cols: t.cols(),
        rows: t.rows(),
    })
}

fn take_read(map: &mut HashMap<&str, Buffer>, r: &HcRead) -> Result<HcReadRes> {
    Ok(HcReadRes {
        read: take_buf(map, &r.read)?,
        norm: take_buf(map, &r.norm)?,
    })
}

fn take_write(map: &mut HashMap<&str, Buffer>, w: &HcWrite) -> Result<HcWriteRes> {
    Ok(HcWriteRes {
        mix: take_buf(map, &w.mix)?,
        write: take_buf(map, &w.write)?,
    })
}

fn take_gdn(ctx: &Context, map: &mut HashMap<&str, Buffer>, g: &GdnW) -> Result<GdnRes> {
    let wq = take_res(map, &g.wq)?;
    let wk = take_res(map, &g.wk)?;
    let wv = take_res(map, &g.wv)?;
    let qkv = if wq.ty == wk.ty && wk.ty == wv.ty && wq.cols == wk.cols && wk.cols == wv.cols {
        let rb = wq.ty.row_bytes(wq.cols);
        let q_bytes = wq.rows * rb;
        let k_bytes = wk.rows * rb;
        let v_bytes = wv.rows * rb;
        let total = q_bytes + k_bytes + v_bytes;
        if total <= ctx.max_buffer_len() {
            let mut buf = ctx.buffer_lazy(total)?;
            buf.slice_mut(0, q_bytes)
                .copy_from_slice(&wq.buf.read_bytes(0, q_bytes));
            buf.slice_mut(q_bytes, k_bytes)
                .copy_from_slice(&wk.buf.read_bytes(0, k_bytes));
            buf.slice_mut(q_bytes + k_bytes, v_bytes)
                .copy_from_slice(&wv.buf.read_bytes(0, v_bytes));
            QkvRes::Fused(Res {
                buf,
                ty: wq.ty,
                cols: wq.cols,
                rows: wq.rows + wk.rows + wv.rows,
            })
        } else {
            QkvRes::Split { wq, wk, wv }
        }
    } else {
        QkvRes::Split { wq, wk, wv }
    };
    Ok(GdnRes {
        qkv,
        wg: take_res(map, &g.wg)?,
        wo: take_res(map, &g.wo)?,
        conv: take_buf(map, &g.conv)?,
        alpha: take_res(map, &g.alpha)?,
        beta: take_res(map, &g.beta)?,
        a: take_buf(map, &g.a)?,
        dt_b: take_buf(map, &g.dt_b)?,
        norm: take_buf(map, &g.norm)?,
    })
}

fn take_attn(map: &mut HashMap<&str, Buffer>, a: &AttnW) -> Result<AttnRes> {
    Ok(AttnRes {
        wq: take_res(map, &a.wq)?,
        wk: take_res(map, &a.wk)?,
        wv: take_res(map, &a.wv)?,
        wo: take_res(map, &a.wo)?,
        idx_k: take_res(map, &a.idx_k)?,
        idx_k_norm: take_buf(map, &a.idx_k_norm)?,
        idx_k_norm_b: take_buf(map, &a.idx_k_norm_b)?,
        idx_q_norm: take_buf(map, &a.idx_q_norm)?,
        idx_q_norm_b: take_buf(map, &a.idx_q_norm_b)?,
        idx_q_b: take_res(map, &a.idx_q_b)?,
        idx_proj: take_res(map, &a.idx_proj)?,
    })
}

fn take_moe(map: &mut HashMap<&str, Buffer>, w: &MoeW) -> Result<MoeRes> {
    Ok(MoeRes {
        read: take_read(map, &w.read)?,
        gate: take_res(map, &w.gate)?,
        bias: take_buf(map, &w.bias)?,
        latent_down: take_res(map, &w.latent_down)?,
        latent_up: take_res(map, &w.latent_up)?,
        routed_norm: take_buf(map, &w.routed_norm)?,
        up_exps: take_res(map, &w.up_exps)?,
        down_exps: take_res(map, &w.down_exps)?,
        up_sh: take_res(map, &w.up_sh)?,
        down_sh: take_res(map, &w.down_sh)?,
    })
}

fn take_mtp_moe(map: &mut HashMap<&str, Buffer>, w: &MtpMoeW) -> Result<MtpMoeRes> {
    Ok(MtpMoeRes {
        pre_exp_norm: w
            .pre_exp_norm
            .as_ref()
            .map(|t| take_buf(map, t))
            .transpose()?,
        gate: take_res(map, &w.gate)?,
        bias: take_buf(map, &w.bias)?,
        latent_down: take_res(map, &w.latent_down)?,
        latent_up: take_res(map, &w.latent_up)?,
        routed_norm: take_buf(map, &w.routed_norm)?,
        up_exps: take_res(map, &w.up_exps)?,
        down_exps: take_res(map, &w.down_exps)?,
        up_sh: take_res(map, &w.up_sh)?,
        down_sh: take_res(map, &w.down_sh)?,
    })
}

fn take_mtp(map: &mut HashMap<&str, Buffer>, l: &MtpLayer) -> Result<MtpRes> {
    Ok(MtpRes {
        enorm: take_buf(map, &l.enorm)?,
        hnorm: take_buf(map, &l.hnorm)?,
        eh_proj: take_res(map, &l.eh_proj)?,
        shared_head_norm: take_buf(map, &l.shared_head_norm)?,
        attn_norm: take_buf(map, &l.attn_norm)?,
        attn: take_attn(map, &l.attn)?,
        ffn_norm: take_buf(map, &l.ffn_norm)?,
        moe: take_mtp_moe(map, &l.moe)?,
        expert_width: l.expert_width,
    })
}

fn take_layer(ctx: &Context, map: &mut HashMap<&str, Buffer>, l: &Layer) -> Result<LayerW> {
    Ok(LayerW {
        attn_read: take_read(map, &l.attn_read)?,
        attn_write: take_write(map, &l.attn_write)?,
        mixer: match &l.mixer {
            MixerW::Gdn(g) => MixerRes::Gdn(take_gdn(ctx, map, g)?),
            MixerW::Attn(a) => MixerRes::Attn(take_attn(map, a)?),
        },
        ffn_read: l.ffn_read.as_ref().map(|r| take_read(map, r)).transpose()?,
        ffn_write: l
            .ffn_write
            .as_ref()
            .map(|w| take_write(map, w))
            .transpose()?,
        ffn: match &l.ffn {
            FfnW::None => FfnRes::None,
            FfnW::Dense(d) => FfnRes::Dense(Box::new(DenseRes {
                up: take_res(map, &d.up)?,
                down: take_res(map, &d.down)?,
            })),
            FfnW::Moe(w) => FfnRes::Moe(Box::new(take_moe(map, w)?)),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_check_names_the_tensor_past_max_buffer_len() {
        let p = plan_of([("a", 10), ("big", 300), ("c", 20)].into_iter());
        assert_eq!(
            p,
            Plan {
                total: 330,
                largest: "big".into(),
                largest_bytes: 300
            }
        );
        check(&p, 300, 330).expect("fits exactly");
        let e = check(&p, 299, 10_000).expect_err("too big");
        assert!(e.to_string().contains("big") && e.to_string().contains("maxBufferLength"));
        let e = check(&p, 300, 329).expect_err("working set");
        assert!(
            e.to_string().contains("recommendedMaxWorkingSetSize"),
            "{e}"
        );
        assert!(e.to_string().contains("330"), "{e}");
    }
}
