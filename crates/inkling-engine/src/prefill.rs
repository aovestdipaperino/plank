//! Prefill of a chunk on candle ops over all slots, continuing a
//! [`DevState`]: a translation of `reflayer::layer` and `RefModel::forward`,
//! step for step and in the same order, so the scalar reference is its
//! oracle (the same pattern as Spec A's `metal.rs`). Dense weights are
//! resident on the device (`Q8_0` through this crate's f32 matvec kernel on
//! Metal, see `KMat`; BF16 widened at each use; F32 as is), so the
//! prefill holds f32 weights like the scalar pass and the decode. On Metal
//! the router's top-k and the routed experts run on this crate's kernels
//! (`moe_on_device`); off Metal they run on the host. Our kernels are
//! encoded on candle's own command stream (`kernels::Enc::candle`), so
//! Metal's hazard tracking orders them with candle's work and the prefill
//! never waits mid-chunk. The CPU dequantizes `Q8_0` to F32 at load, so the
//! tests also run the prefill on candle's CPU device.

use std::collections::HashMap;

#[cfg(target_os = "macos")]
use std::sync::Arc;

use candle_core::{D, DType, Device, Tensor};
use flint_engine::file::GgufFile;

use crate::config::InklingConfig;
#[cfg(target_os = "macos")]
use crate::kernels::{DevMat, Enc, Kernels, kernels, matvec, shared_bytes};
use crate::layout::{Ctrl, Global, LayerTensor, LoopPart, global_name, loop_ctrl_name, name};
use crate::loops::message_queries;
use crate::quant::{GGML_BF16, GGML_F32, GGML_Q8_0, read_rows, tensor_len};
use crate::reflayer::{Ctx, Rows, experts_host};
use crate::reflayer0::{Emulate, GgufSource, WeightSource, embed_rows};
use crate::refops::{rel_index_at, route, sigmoid as ref_sigmoid, tau};
use crate::session::CHECKPOINT_EVERY;
use crate::slots::{Step, slot_of};
use crate::state::{ConvSnapshot, ConvState, STREAMS, stream_widths};
use crate::weights::{layer_tensors, loop_tensors};
use crate::{Result, err};

/// The most tokens one prefill chunk carries; `forward` splits longer
/// inputs. A chunk of `t` tokens over `kv = pos + t` keys holds, per layer,
/// the gathered bias table `t * n_relative * kv`, the scores and
/// probabilities `heads * t * (kv + 1)` (a few copies), K and V expanded
/// to every head `2 * heads * kv * head_dim`, and the mask `t * kv` on the
/// host and the device, all f32. With the real model's 24 heads, 16
/// relative rows and head dim 128, 256 tokens at 8192 keys is about 134 MB
/// of gathered bias, 200 MB per score copy and 200 MB of expanded K/V, and
/// each grows linearly with the keys. A token's results do not depend on
/// the chunking beyond f32 summation order (`q8_0_prefill_is_independent_of_chunking`).
pub const PREFILL_CHUNK: usize = 256;

/// One chunk's start position, the optional router trace, and the conv
/// checkpoints to capture inside it.
struct Chunk<'t> {
    pos0: usize,
    trace: Option<&'t mut PrefillTrace>,
    /// The token offsets `j` in `1..=t_n` where `pos0 + j` is a multiple of
    /// `CHECKPOINT_EVERY`.
    caps: Vec<usize>,
    /// `[cap][slot][stream]`: the `past` raw inputs before `pos0 + j`.
    snaps: Vec<Vec<[Option<Tensor>; STREAMS]>>,
}

impl Chunk<'_> {
    /// Keeps, for every checkpoint of the chunk, the history of `stream`
    /// of `slot` out of that conv's concatenated input `x`.
    fn capture(&mut self, slot: usize, stream: usize, x: &Tensor, past: usize) -> Result<()> {
        for (ci, &j) in self.caps.iter().enumerate() {
            self.snaps[ci][slot][stream] = Some(x.narrow(0, j, past)?.contiguous()?);
        }
        Ok(())
    }
}

/// The device router's decisions of one prefill (`forward_traced`).
#[derive(Debug, Default, Clone)]
pub struct PrefillTrace {
    /// `routes[slot][token]`: the routed experts and their weights, in
    /// `refops::route` order (the scalar `LayerTrace::routes`).
    pub routes: Vec<Vec<Vec<(usize, f32)>>>,
    /// `scores[slot][token][expert]`: the biased score `sigmoid(logit) +
    /// bias` the router sorts by.
    pub scores: Vec<Vec<Vec<f32>>>,
}

/// The element type of the K/V cache: f32 (the default) or f16
/// (`INKLING_KV_F16=1`, optional). The f16 cache keeps every greedy token on
/// the real files but fails the decode router-pick gates (picks differ from
/// the f32 scalar's), so it is not the default; see LAYOUTS.md "Optional f16
/// K/V cache". The conv history and every other state stay f32.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvType {
    F32,
    F16,
}

impl KvType {
    /// Bytes per cached value.
    #[must_use]
    pub fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }

    /// `F16` when `INKLING_KV_F16` is `1`, read once per process: the first
    /// call (the first backend built) fixes it, and later changes to the
    /// variable are not seen.
    #[must_use]
    pub fn from_env() -> Self {
        static KV: std::sync::OnceLock<KvType> = std::sync::OnceLock::new();
        *KV.get_or_init(|| {
            if std::env::var("INKLING_KV_F16").as_deref() == Ok("1") {
                Self::F16
            } else {
                Self::F32
            }
        })
    }
}

/// Every slot's KV and conv history as candle tensors, so the prefill
/// writes them with `slice_set` and the decode graph binds their buffers.
/// All `cap` rows are kept for every slot (see `state::State`), allocated
/// up front: `cap * slots * 2 * kv_heads * head_dim * kv.bytes()` bytes,
/// about 393 KB per position on the real model with an f32 cache (48
/// slots, 8 kv heads of 128; half that with f16), so a `Session` sizes
/// `cap` deliberately. The conv history is always f32.
#[derive(Debug)]
pub struct DevState {
    pub pos: usize,
    pub cap: usize,
    /// The element type of `k` and `v`.
    pub kv: KvType,
    pub k: Vec<Tensor>,
    pub v: Vec<Tensor>,
    pub conv: Vec<[Tensor; STREAMS]>,
}

impl DevState {
    /// [`Self::new_kv`] with an f32 cache.
    ///
    /// # Errors
    /// As [`Self::new_kv`].
    pub fn new(c: &InklingConfig, cap: usize, dev: &Device) -> Result<Self> {
        Self::new_kv(c, cap, dev, KvType::F32)
    }

    /// `kv` is the cache's element type; f16 halves the K/V bytes
    /// (optional, gated separately).
    ///
    /// # Errors
    /// `cap` zero or above the trained context, or an allocation failure.
    pub(crate) fn new_kv(c: &InklingConfig, cap: usize, dev: &Device, kv: KvType) -> Result<Self> {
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
        let kv_dtype = match kv {
            KvType::F32 => DType::F32,
            KvType::F16 => DType::F16,
        };
        for _ in 0..c.slots {
            k.push(Tensor::zeros((cap, kv_w), kv_dtype, dev)?);
            v.push(Tensor::zeros((cap, kv_w), kv_dtype, dev)?);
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
            kv,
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
    /// Every size is checked before anything is written, so a refused
    /// snapshot leaves the state as it was (as `State::restore`).
    ///
    /// # Errors
    /// A snapshot past `pos` or of another shape (nothing written), or a
    /// device failure.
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
            }
        }
        for (streams, c) in self.conv.iter().zip(&snap.slots) {
            for (t, h) in streams.iter().zip(&c.hist) {
                let (rows, cols) = t.dims2()?;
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

    /// Rows `0..pos` of slot `slot`'s K and V, on the host, widened to f32
    /// from an f16 cache.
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
            k.narrow(0, 0, self.pos)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1()?,
            v.narrow(0, 0, self.pos)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1()?,
        ))
    }

    /// Overwrites rows `0..rows` of slot `slot`'s K and V with host f32
    /// values (converted to the cache's element type: exact for values
    /// [`Self::kv_host`] widened from an f16 cache). `pos` is not touched.
    ///
    /// # Errors
    /// No such slot, a slice of another size, more rows than `cap`, or a
    /// device failure.
    #[cfg(target_os = "macos")]
    pub(crate) fn load_kv(&mut self, slot: usize, rows: usize, k: &[f32], v: &[f32]) -> Result<()> {
        let kt = self
            .k
            .get(slot)
            .ok_or_else(|| err(format!("no slot {slot}")))?;
        let vt = &self.v[slot];
        let (cap, w) = kt.dims2()?;
        let n = rows.checked_mul(w);
        if rows > cap || n != Some(k.len()) || n != Some(v.len()) {
            return Err(err(format!(
                "slot {slot}: {rows} rows do not fit the cache"
            )));
        }
        if rows == 0 {
            return Ok(());
        }
        let dt = kt.dtype();
        kt.slice_set(
            &Tensor::from_slice(k, (rows, w), kt.device())?.to_dtype(dt)?,
            0,
            0,
        )?;
        vt.slice_set(
            &Tensor::from_slice(v, (rows, w), vt.device())?.to_dtype(dt)?,
            0,
            0,
        )?;
        Ok(())
    }
}

/// How the prefill holds its dense weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DenseMode {
    /// Each weight in its own type: `Q8_0` through this crate's f32
    /// `ik_mv_q8_0` kernel on Metal (dequantized to F32 on the CPU), BF16
    /// widened at each use, F32 as is.
    #[default]
    Native,
    /// Every weight dequantized to F32 on the host at load (about 4x the
    /// `Q8_0` upload): the counter-experiment for the native path.
    F32,
}

/// What a dense weight is loaded with: the device, the mode and, on Metal,
/// the compiled kernels for the `Q8_0` (and BF16 head) matvec.
pub struct DenseCtx {
    dev: Device,
    mode: DenseMode,
    #[cfg(target_os = "macos")]
    mv: Option<Arc<Kernels>>,
}

impl std::fmt::Debug for DenseCtx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DenseCtx")
            .field("dev", &self.dev)
            .field("mode", &self.mode)
            .finish_non_exhaustive()
    }
}

impl DenseCtx {
    /// # Errors
    /// The Metal kernels do not compile.
    pub fn new(dev: &Device, cfg: &InklingConfig, mode: DenseMode) -> Result<Self> {
        #[cfg(target_os = "macos")]
        let mv = match dev {
            Device::Metal(m) => Some(kernels(m, cfg.situ_beta, cfg.situ_linear_beta)?),
            _ => None,
        };
        #[cfg(not(target_os = "macos"))]
        let _ = cfg;
        Ok(Self {
            dev: dev.clone(),
            mode,
            #[cfg(target_os = "macos")]
            mv,
        })
    }
}

/// A dense weight resident in a Metal buffer, multiplied by this crate's
/// matvec kernels (`matvec`, which picks the kernel by type): `Q8_0`
/// everywhere, BF16 for the output head (201024 rows on the unsloth file).
/// The head's `c lm head` lap (`INKLING_PROF=sections`, unsloth prefill of
/// 25 tokens, 32 warm calls each, old and new interleaved, M5 Max, NOT
/// QUIET: load 15 to 35) read 23.3 ms minimum / 29.4 ms median through
/// candle's widening matmul (9045ce0) against 2.06 ms / 2.77 ms through
/// this kernel (LAYOUTS.md, "T7-fix"); the plan's profile had put the
/// widening at 15 ms. Since Spec D Task 16B the product is encoded on
/// candle's own command buffer ([`Enc::candle`]): Metal's hazard tracking
/// orders it after the candle work that wrote the input and before the
/// candle work that reads the output, so nothing waits (it used to drain
/// candle with `wait_until_completed` and run on a queue of ours, one
/// round trip per product). Each `(row, token)`
/// is one f32 dot product, so a token's result does not depend on how many
/// tokens share the call. For `Q8_0`, candle's own multi-token matmul
/// (`kernel_mul_mm_q8_0_f32`) dequantizes the weights to half and, in
/// candle 0.9.2, ignores the input's start offset; its one-token path is
/// f32. See `q8_0_dense_weight_is_f32_exact_for_any_token_count`.
#[cfg(target_os = "macos")]
#[doc(hidden)]
pub struct KMat {
    w: DevMat,
    k: Arc<Kernels>,
}

#[cfg(target_os = "macos")]
impl std::fmt::Debug for KMat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KMat")
            .field("rows", &self.w.rows)
            .field("cols", &self.w.cols)
            .finish_non_exhaustive()
    }
}

#[cfg(target_os = "macos")]
impl candle_core::CustomOp1 for KMat {
    fn name(&self) -> &'static str {
        "ik_matvec"
    }

    fn cpu_fwd(
        &self,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
    ) -> candle_core::Result<(candle_core::CpuStorage, candle_core::Shape)> {
        candle_core::bail!("a Metal weight of ours cannot multiply a CPU tensor")
    }

    fn metal_fwd(
        &self,
        s: &candle_core::MetalStorage,
        l: &candle_core::Layout,
    ) -> candle_core::Result<(candle_core::MetalStorage, candle_core::Shape)> {
        use candle_core::backend::BackendStorage as _;
        let (t_n, cols) = l.shape().dims2()?;
        if cols != self.w.cols || !l.is_contiguous() || s.dtype() != DType::F32 {
            candle_core::bail!(
                "our matvec wants contiguous f32 (tokens, {}), got {:?} {l:?}",
                self.w.cols,
                s.dtype()
            );
        }
        let dev = s.device();
        let n = t_n * self.w.rows;
        // allocate before opening the encoder: candle hands out no second
        // encoder while ours is open
        let out = dev.new_buffer(n, DType::F32, "ik_matvec")?;
        let enc = Enc::candle(dev.command_encoder()?);
        matvec(
            &self.k,
            &enc,
            &self.w,
            (s.buffer(), l.start_offset() * 4),
            (&out, 0),
            t_n,
        )
        .map_err(candle_core::Error::msg)?;
        drop(enc);
        Ok((
            candle_core::MetalStorage::new(out, dev.clone(), n, DType::F32),
            candle_core::Shape::from((t_n, self.w.rows)),
        ))
    }
}

/// A dense weight for candle.
#[derive(Debug)]
pub enum PMat {
    /// `Q8_0` (and the BF16 head) on Metal, see [`KMat`].
    #[cfg(target_os = "macos")]
    K(KMat),
    Bf16(Tensor),
    F32(Tensor),
}

impl PMat {
    fn load(src: &GgufSource<'_>, n: &str, cx: &DenseCtx) -> Result<Self> {
        let (bytes, ty, dims) = src.info(n)?;
        let [cols, rows] = dims[..] else {
            return Err(err(format!("{n} is not 2-D: {dims:?}")));
        };
        Self::from_bytes(bytes, ty, rows, cols, cx).map_err(|e| err(format!("{n}: {e}")))
    }

    /// As [`PMat::from_bytes`], except that on Metal a BF16 weight is held
    /// as a [`KMat`] too (in [`DenseMode::Native`]): the output head, whose
    /// prefill product is one row.
    ///
    /// # Errors
    /// As [`PMat::from_bytes`].
    pub fn from_bytes_kernel(
        bytes: &[u8],
        ty: u32,
        rows: usize,
        cols: usize,
        cx: &DenseCtx,
    ) -> Result<Self> {
        #[cfg(target_os = "macos")]
        if ty == GGML_BF16
            && cx.mode == DenseMode::Native
            && let (Device::Metal(m), Some(k)) = (&cx.dev, &cx.mv)
        {
            let want = rows
                .checked_mul(cols)
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(|| err("weight too large"))?;
            if bytes.len() != want {
                return Err(err(format!(
                    "{rows} x {cols} of ggml type {ty} is {want} bytes, got {}",
                    bytes.len()
                )));
            }
            return Ok(Self::K(KMat {
                w: DevMat {
                    buf: shared_bytes(m, bytes)?,
                    off: 0,
                    ty,
                    cols,
                    rows,
                },
                k: Arc::clone(k),
            }));
        }
        Self::from_bytes(bytes, ty, rows, cols, cx)
    }

    /// A `rows x cols` weight from its raw GGUF bytes of ggml type `ty`.
    ///
    /// # Errors
    /// A type that is not a dense prefill weight, bytes of another size, or
    /// a device failure.
    pub fn from_bytes(
        bytes: &[u8],
        ty: u32,
        rows: usize,
        cols: usize,
        cx: &DenseCtx,
    ) -> Result<Self> {
        let dev = &cx.dev;
        let want = rows
            .checked_mul(cols)
            .and_then(|n| u64::try_from(n).ok())
            .ok_or_else(|| err("weight too large"))
            .and_then(|n| tensor_len(ty, n))
            .and_then(|n| usize::try_from(n).map_err(|_| err("weight too large")))?;
        if bytes.len() != want {
            return Err(err(format!(
                "{rows} x {cols} of ggml type {ty} is {want} bytes, got {}",
                bytes.len()
            )));
        }
        let host_f32 = || -> Result<Self> {
            let v = read_rows(bytes, ty, cols, 0..rows)?;
            Ok(Self::F32(Tensor::from_vec(v, (rows, cols), dev)?))
        };
        if cx.mode == DenseMode::F32 && ty != GGML_F32 {
            return host_f32();
        }
        Ok(match ty {
            GGML_Q8_0 => {
                #[cfg(target_os = "macos")]
                if let (Device::Metal(m), Some(k)) = (dev, &cx.mv) {
                    return Ok(Self::K(KMat {
                        w: DevMat {
                            buf: shared_bytes(m, bytes)?,
                            off: 0,
                            ty,
                            cols,
                            rows,
                        },
                        k: Arc::clone(k),
                    }));
                }
                // candle's CPU Q8_0 matmul quantizes the activations to
                // Q8_0, which the scalar pass does not: F32 instead
                return host_f32();
            }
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
                return Err(err(format!("ggml type {t} is not a dense prefill weight")));
            }
        })
    }

    /// `x W^T` for `x` of shape `(tokens, in)`.
    ///
    /// # Errors
    /// A shape mismatch or device failure.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(match self {
            #[cfg(target_os = "macos")]
            // the kernel reads rows in place: a transposed or strided input
            // is made contiguous first (a no-op for one that already is)
            Self::K(q) => x.contiguous()?.apply_op1_no_bwd(q)?,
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
/// the output, the new history and the concatenated input `(past + t, ch)`
/// (row `past + i` is token `i`, so the history before token `j` is rows
/// `j..j + past`). `dynamic` is `(t, heads, n_conv)`.
#[expect(clippy::cast_precision_loss, reason = "n_conv is a small tap count")]
fn conv(
    c: &Tensor,
    hist: &Tensor,
    taps: &Tensor,
    dynamic: Option<&Tensor>,
) -> Result<(Tensor, Tensor, Tensor)> {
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
    Ok((y, x.narrow(0, t_n, past)?.contiguous()?, x))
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
/// embedding rows (and, off Metal, the experts) are read from.
pub struct PrefillModel<'a> {
    cfg: InklingConfig,
    src: GgufSource<'a>,
    dev: Device,
    mats: HashMap<String, PMat>,
    vecs: HashMap<String, Tensor>,
    /// Per core layer, the four message queries `(4, hidden)`.
    msg: Vec<Tensor>,
    /// On Metal: the router top-k and the routed experts on the GPU.
    #[cfg(target_os = "macos")]
    metal: Option<PrefillMetal>,
}

/// The Metal part of the prefill: kernels, every layer's expert tensors
/// (bound as the decode graph binds them, or the decode graph's own), and
/// the routed experts' scratch. Our kernels are encoded on candle's command
/// stream ([`Enc::candle`]), so the prefill has no queue of its own.
#[cfg(target_os = "macos")]
struct PrefillMetal {
    k: Arc<Kernels>,
    dev: candle_core::MetalDevice,
    /// Per physical layer: gate/up, down, and the selection bias.
    experts: Vec<crate::devweights::LayerExperts>,
    /// Behind a lock because the prefill takes `&self`.
    scratch: std::sync::Mutex<MoeScratch>,
}

/// The routed experts' scratch of one prefill chunk, allocated once and
/// reused by every layer: Metal's hazard tracking orders each layer's
/// writes after the previous layer's reads on candle's stream. Every
/// kernel writing it assigns rather than accumulates (as the decode graph's
/// persistent scratch already relies on), so it is never re-zeroed.
#[cfg(target_os = "macos")]
struct MoeScratch {
    /// The most slots (tokens x experts used) one chunk routes.
    slots: usize,
    ids: candle_metal_kernels::metal::Buffer,
    rw: candle_metal_kernels::metal::Buffer,
    moe_h: candle_metal_kernels::metal::Buffer,
    ys: candle_metal_kernels::metal::Buffer,
    /// For the grouped kernels, when any layer's experts are `Q8_0` or NVFP4.
    group: Option<crate::kernels::GroupScratch>,
}

#[cfg(target_os = "macos")]
impl MoeScratch {
    /// Scratch for chunks of at most [`PREFILL_CHUNK`] tokens over `experts`.
    fn new(
        md: &candle_core::MetalDevice,
        cfg: &InklingConfig,
        experts: &[crate::devweights::LayerExperts],
    ) -> Result<Self> {
        use crate::kernels::{GroupScratch, zeros_f32};
        let slots = PREFILL_CHUNK
            .checked_mul(cfg.experts_used)
            .ok_or_else(|| err("prefill MoE scratch: slots overflow"))?;
        let times = |n: usize| {
            slots
                .checked_mul(n)
                .ok_or_else(|| err("prefill MoE scratch: size overflows"))
        };
        let grouped = experts
            .iter()
            .any(|(gu, _, _)| gu.ty == GGML_Q8_0 || gu.ty == crate::quant::GGML_NVFP4);
        Ok(Self {
            slots,
            ids: zeros_f32(md, slots)?,
            rw: zeros_f32(md, slots)?,
            moe_h: zeros_f32(md, times(cfg.expert_ffn)?)?,
            ys: zeros_f32(md, times(cfg.hidden)?)?,
            group: if grouped {
                Some(GroupScratch::new(md, slots, cfg.experts)?)
            } else {
                None
            },
        })
    }
}

/// One layer's experts as the prefill holds them (none off macOS).
#[cfg(target_os = "macos")]
type ExpertsOf = crate::devweights::LayerExperts;
#[cfg(not(target_os = "macos"))]
type ExpertsOf = std::convert::Infallible;

/// The routed experts of one layer's tokens on the device, with the
/// router's logits and picks when a trace asked for them.
type DeviceMoe = (Tensor, Option<(Vec<Vec<f32>>, Vec<Vec<(usize, f32)>>)>);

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
    /// Loads every dense weight and vector onto `dev`, each weight in its
    /// own type ([`DenseMode::Native`]).
    ///
    /// # Errors
    /// A missing tensor, an unreadable type, or a device failure.
    pub fn new(file: &'a GgufFile, cfg: &InklingConfig, dev: &Device) -> Result<Self> {
        Self::with_dense(file, cfg, dev, DenseMode::Native)
    }

    /// [`PrefillModel::new`] with the dense weights held as `mode` says.
    ///
    /// # Errors
    /// As [`PrefillModel::new`].
    pub fn with_dense(
        file: &'a GgufFile,
        cfg: &InklingConfig,
        dev: &Device,
        mode: DenseMode,
    ) -> Result<Self> {
        #[cfg(target_os = "macos")]
        let experts = match dev {
            Device::Metal(md) => Some(crate::devweights::bind_experts(file, cfg, md)?),
            _ => None,
        };
        #[cfg(not(target_os = "macos"))]
        let experts = None;
        Self::build(file, cfg, dev, mode, experts)
    }

    /// [`PrefillModel::with_dense`] over experts already bound on the
    /// device (the decode graph's, [`crate::devweights::DevModel::experts`]),
    /// one per physical layer, instead of binding them a second time.
    ///
    /// # Errors
    /// As [`PrefillModel::new`], a device other than Metal, or another
    /// layer count.
    #[cfg(target_os = "macos")]
    pub(crate) fn with_experts(
        file: &'a GgufFile,
        cfg: &InklingConfig,
        dev: &Device,
        mode: DenseMode,
        experts: Vec<crate::devweights::LayerExperts>,
    ) -> Result<Self> {
        if !matches!(dev, Device::Metal(_)) {
            return Err(err("shared experts need a Metal device"));
        }
        if experts.len() != cfg.physical_layers {
            return Err(err(format!(
                "{} layers of experts for {} physical layers",
                experts.len(),
                cfg.physical_layers
            )));
        }
        Self::build(file, cfg, dev, mode, Some(experts))
    }

    /// Loads the dense weights; `experts` is `Some` exactly on Metal.
    fn build(
        file: &'a GgufFile,
        cfg: &InklingConfig,
        dev: &Device,
        mode: DenseMode,
        experts: Option<Vec<ExpertsOf>>,
    ) -> Result<Self> {
        let src = GgufSource::new(file);
        let cx = DenseCtx::new(dev, cfg, mode)?;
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
                    mats.insert(n.clone(), PMat::load(&src, &n, &cx)?);
                } else {
                    vec_of(&n, &mut vecs)?;
                }
            }
            for (n, _) in loop_tensors(cfg, layer) {
                if !n.ends_with("loop_msg_query.weight") {
                    mats.insert(n.clone(), PMat::load(&src, &n, &cx)?);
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
        let (bytes, ty, dims) = src.info(out)?;
        let [cols, rows] = dims[..] else {
            return Err(err(format!("{out} is not 2-D: {dims:?}")));
        };
        mats.insert(
            out.to_string(),
            PMat::from_bytes_kernel(bytes, ty, rows, cols, &cx)
                .map_err(|e| err(format!("{out}: {e}")))?,
        );
        let msg = (cfg.loop_start..cfg.loop_end)
            .map(|p| {
                let q = message_queries(cfg, &src, p)?;
                Ok(Tensor::from_vec(q.concat(), (4, cfg.hidden), dev)?)
            })
            .collect::<Result<Vec<_>>>()?;
        #[cfg(target_os = "macos")]
        let metal = match (dev, experts) {
            (Device::Metal(md), Some(experts)) => Some(PrefillMetal {
                k: kernels(md, cfg.situ_beta, cfg.situ_linear_beta)?,
                dev: md.clone(),
                scratch: std::sync::Mutex::new(MoeScratch::new(md, cfg, &experts)?),
                experts,
            }),
            (Device::Metal(_), None) => {
                return Err(err("a Metal prefill needs its experts bound"));
            }
            _ => None,
        };
        #[cfg(not(target_os = "macos"))]
        drop(experts);
        Ok(Self {
            cfg: cfg.clone(),
            src,
            dev: dev.clone(),
            mats,
            vecs,
            msg,
            #[cfg(target_os = "macos")]
            metal,
        })
    }

    /// The router's top-k and the experts on the GPU when the device is
    /// Metal (`moe_grouped` for `Q8_0` and NVFP4, `moe_slots` for BF16 and
    /// F32), or `None` for the host path. Encoded on candle's command
    /// stream into a fresh candle tensor's buffer and the persistent
    /// [`MoeScratch`]: Metal's hazard tracking orders it after the candle
    /// work it reads (and the zero fill of that tensor) and before candle's
    /// later commands, so nothing waits. Only `traced` waits, to read back
    /// the router's logits and picks.
    #[cfg(target_os = "macos")]
    fn moe_on_device(&self, phys: usize, h: &Tensor, traced: bool) -> Result<Option<DeviceMoe>> {
        use crate::devweights::tensor_at;
        use crate::kernels::{MoeArgs, moe_grouped, moe_slots, read_f32, route as gpu_route};
        let Some(mt) = &self.metal else {
            return Ok(None);
        };
        let c = &self.cfg;
        let (t_n, hid) = h.dims2()?;
        let slots = t_n
            .checked_mul(c.experts_used)
            .ok_or_else(|| err("prefill MoE: tokens x experts used overflows"))?;
        let (gu, dn, bias) = mt
            .experts
            .get(phys)
            .ok_or_else(|| err(format!("prefill MoE: no experts for layer {phys}")))?;
        let h = h.contiguous()?;
        let logits = self
            .m(&self.t(phys, LayerTensor::FfnGateInp))?
            .forward(&h)?
            .contiguous()?;
        let out = Tensor::zeros((t_n, hid), DType::F32, &self.dev)?;
        let sc = mt
            .scratch
            .lock()
            .map_err(|_| err("prefill MoE: scratch lock poisoned"))?;
        if slots > sc.slots {
            return Err(err(format!(
                "prefill MoE: {slots} slots exceed the chunk scratch's {} (chunks of at most {PREFILL_CHUNK} tokens)",
                sc.slots
            )));
        }
        // buffer references only: the work that fills them is already
        // encoded on candle's stream, and ours is ordered after it
        let (hb, ho) = tensor_at(&h)?;
        let (lb, lo) = tensor_at(&logits)?;
        let (ob, oo) = tensor_at(&out)?;
        let a = MoeArgs {
            x: (&hb, ho),
            ids: (&sc.ids, 0),
            route: (&sc.rw, 0),
            h: (&sc.moe_h, 0),
            ys: (&sc.ys, 0),
            out: (&ob, oo),
        };
        let grouped = gu.ty == GGML_Q8_0 || gu.ty == crate::quant::GGML_NVFP4;
        // the grouped dispatch sized for this chunk's slots, not the
        // scratch's whole chunk (results equal: extra tiles return)
        let group = match (&sc.group, grouped) {
            (Some(gs), true) => Some(gs.for_slots(slots, gu.experts)?),
            _ => None,
        };
        let (beta, lb_) = (c.situ_beta, c.situ_linear_beta);
        {
            // no candle call while this encoder is open (see `Enc::candle`)
            let enc = Enc::candle(mt.dev.command_encoder()?);
            gpu_route(
                &mt.k,
                &enc,
                (&lb, lo),
                bias.as_ref().map(crate::devweights::DevVec::at),
                (&sc.ids, 0),
                (&sc.rw, 0),
                c.experts,
                c.experts_used,
                c.weights_scale,
                t_n,
            )?;
            match &group {
                Some(gs) => {
                    moe_grouped(&mt.k, &enc, gu, dn, &a, gs, t_n, c.experts_used, beta, lb_)?;
                }
                None => moe_slots(&mt.k, &enc, gu, dn, &a, t_n, c.experts_used, beta, lb_)?,
            }
        }
        let routed = if traced {
            // only a trace reads back, so only a trace waits
            self.dev.synchronize()?;
            let idv = read_f32(&sc.ids, 0, slots)?;
            let wv = read_f32(&sc.rw, 0, slots)?;
            let picks = idv
                .chunks(c.experts_used)
                .zip(wv.chunks(c.experts_used))
                .map(|(i, w)| {
                    i.iter()
                        .zip(w)
                        .map(|(e, w)| (e.to_bits() as usize, *w))
                        .collect()
                })
                .collect();
            Some((logits.to_vec2()?, picks))
        } else {
            None
        };
        Ok(Some((out, routed)))
    }

    #[cfg(not(target_os = "macos"))]
    #[expect(
        clippy::unused_self,
        clippy::unnecessary_wraps,
        reason = "the Metal variant reads the model and can fail"
    )]
    fn moe_on_device(&self, _: usize, _: &Tensor, _: bool) -> Result<Option<DeviceMoe>> {
        Ok(None)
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
        chunk: &mut Chunk<'_>,
    ) -> Result<Tensor> {
        use LayerTensor as T;
        let pos0 = chunk.pos0;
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
        let sync = || self.dev.synchronize();
        let mut lap = crate::prof::Lap::new("p sections", sync)?;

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

        lap.mark("1 in mix+ctrl+norm", sync)?;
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
        lap.mark("2 q/k/v/rel(+convproj) dense", sync)?;
        let slot = step.slot;
        let past = c.conv_len - 1;
        let (k_conv, hk, xk) = conv(
            &k_raw,
            &st.conv[slot][0],
            self.v(&self.t(phys, T::AttnKConv))?,
            kd.as_ref(),
        )?;
        let (v_conv, hv, xv) = conv(
            &v_raw,
            &st.conv[slot][1],
            self.v(&self.t(phys, T::AttnVConv))?,
            vd.as_ref(),
        )?;
        chunk.capture(slot, 0, &xk, past)?;
        chunk.capture(slot, 1, &xv, past)?;
        st.conv[slot][0].slice_set(&hk, 0, 0)?;
        st.conv[slot][1].slice_set(&hv, 0, 0)?;
        lap.mark("3 k/v conv", sync)?;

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
        // an f32 cache makes both `to_dtype`s no-ops (candle returns the same
        // tensor); an f16 one rounds this chunk's rows on the way in and
        // widens every row on the way out, so the chunk attends to the
        // rounded keys and values a decode step would
        st.k[slot].slice_set(
            &k.reshape((t_n, kv_w))?
                .contiguous()?
                .to_dtype(st.k[slot].dtype())?,
            0,
            pos0,
        )?;
        st.v[slot].slice_set(
            &v.reshape((t_n, kv_w))?
                .contiguous()?
                .to_dtype(st.v[slot].dtype())?,
            0,
            pos0,
        )?;
        let kv_n = pos0 + t_n;
        let k_all = st.k[slot]
            .narrow(0, 0, kv_n)?
            .to_dtype(DType::F32)?
            .reshape((kv_n, kvh, hd))?;
        let v_all = st.v[slot]
            .narrow(0, 0, kv_n)?
            .to_dtype(DType::F32)?
            .reshape((kv_n, kvh, hd))?;

        lap.mark("4 clips+kv write", sync)?;
        // bias: the table (plus a zero pad row) gathered by distance, minus the sink
        let sinks = self
            .m(&self.t(phys, T::AttnSinkProj))?
            .forward(&inputs[0])?; // (t, heads)
        lap.mark("5 sink dense", sync)?;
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

        lap.mark("6 rel bias", sync)?;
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
        lap.mark("7 attention (candle)", sync)?;
        let gate = self.m(&self.t(phys, T::AttnGate))?.forward(&inputs[0])?;
        let attn = attn.mul(&sigmoid(&gate)?)?;
        let proj = self.m(&self.t(phys, T::AttnOutput))?.forward(&attn)?;
        lap.mark("8 gate+out dense", sync)?;
        let (attn_out, hp, xp) = conv(
            &proj,
            &st.conv[slot][2],
            self.v(&self.t(phys, T::AttnPostConv))?,
            None,
        )?;
        chunk.capture(slot, 2, &xp, past)?;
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
        lap.mark("9 post conv+ffn mix+ctrl+norm", sync)?;

        // the router's top-k and the experts: on the GPU on Metal, else the
        // router on the device and the rest on the host
        let host_bias = || -> Result<Vec<f32>> {
            Ok(match self.vecs.get(&self.t(phys, T::ExpProbsBias)) {
                Some(b) => b.to_vec1()?,
                None => Vec::new(),
            })
        };
        let traced = chunk.trace.is_some();
        let (moe, routed) = if let Some(m) = self.moe_on_device(phys, &h, traced)? {
            m
        } else {
            let logits: Vec<Vec<f32>> = self
                .m(&self.t(phys, T::FfnGateInp))?
                .forward(&h)?
                .to_vec2()?;
            let bias = host_bias()?;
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
            (moe, traced.then_some((logits, picks)))
        };
        if let (Some(tr), Some((logits, picks))) = (chunk.trace.as_deref_mut(), routed) {
            let bias = host_bias()?;
            for (l, p) in logits.iter().zip(picks) {
                tr.routes[slot].push(p);
                // the score `route` sorts by
                tr.scores[slot].push(
                    l.iter()
                        .enumerate()
                        .map(|(i, x)| ref_sigmoid(*x) + bias.get(i).copied().unwrap_or(0.0))
                        .collect(),
                );
            }
        }
        lap.mark("a moe (router+experts)", sync)?;
        let (ffn_out, hf, xf) = conv(
            &moe,
            &st.conv[slot][3],
            self.v(&self.t(phys, T::FfnPostConv))?,
            None,
        )?;
        chunk.capture(slot, 3, &xf, past)?;
        st.conv[slot][3].slice_set(&hf, 0, 0)?;
        let out = (ffn_inp + ffn_out)?;
        lap.mark("b ffn post conv+residual", sync)?;
        Ok(out)
    }

    /// Runs `tokens` at positions `st.pos ..` over every slot and returns the
    /// last token's logits, in chunks of at most [`PREFILL_CHUNK`] tokens.
    ///
    /// # Errors
    /// No tokens, no room, a token outside the vocabulary, a state of
    /// another slot count (all checked before any work, leaving `st`
    /// untouched), or a device failure (the state may then hold partial
    /// work; a `Session` restores a checkpoint).
    pub fn forward(&self, st: &mut DevState, tokens: &[i32]) -> Result<Vec<f32>> {
        self.run(st, tokens, PREFILL_CHUNK, None)
    }

    /// [`PrefillModel::forward`] in chunks of at most `chunk` tokens.
    ///
    /// # Errors
    /// As [`PrefillModel::forward`], or a zero `chunk`.
    pub fn forward_chunked(
        &self,
        st: &mut DevState,
        tokens: &[i32],
        chunk: usize,
    ) -> Result<Vec<f32>> {
        self.run(st, tokens, chunk, None)
    }

    /// [`PrefillModel::forward`] that also records the device router's
    /// decisions for every slot and token.
    ///
    /// # Errors
    /// As [`PrefillModel::forward`].
    pub fn forward_traced(
        &self,
        st: &mut DevState,
        tokens: &[i32],
    ) -> Result<(Vec<f32>, PrefillTrace)> {
        let mut tr = PrefillTrace {
            routes: vec![Vec::new(); self.cfg.slots],
            scores: vec![Vec::new(); self.cfg.slots],
        };
        let logits = self.run(st, tokens, PREFILL_CHUNK, Some(&mut tr))?;
        Ok((logits, tr))
    }

    /// The checks every run makes before any work: tokens, room, slot
    /// count and vocabulary.
    fn check_run(&self, st: &DevState, tokens: &[i32]) -> Result<()> {
        let c = &self.cfg;
        if tokens.is_empty() {
            return Err(err("forward needs at least one token"));
        }
        if st.pos + tokens.len() > st.cap {
            return Err(crate::state::context_exceeded(tokens.len(), st.pos, st.cap));
        }
        if st.k.len() != c.slots {
            return Err(err("the device state has another slot count"));
        }
        if let Some(t) = tokens
            .iter()
            .find(|t| usize::try_from(**t).map_or(true, |id| id >= c.vocab_padded))
        {
            return Err(err(format!("token {t} is outside the vocabulary")));
        }
        Ok(())
    }

    /// Refuses, before any work, a chunk the device's expert scratch cannot
    /// hold (`PREFILL_CHUNK` tokens on Metal), so `st` stays untouched.
    #[cfg_attr(
        not(target_os = "macos"),
        allow(clippy::unused_self, clippy::unnecessary_wraps)
    )]
    fn check_chunk(&self, tokens: usize, chunk: usize) -> Result<()> {
        #[cfg(target_os = "macos")]
        if self.metal.is_some() && chunk.min(tokens) > PREFILL_CHUNK {
            return Err(err(format!(
                "a Metal prefill chunk holds at most {PREFILL_CHUNK} tokens, not {}",
                chunk.min(tokens)
            )));
        }
        let _ = (tokens, chunk);
        Ok(())
    }

    fn run(
        &self,
        st: &mut DevState,
        tokens: &[i32],
        chunk: usize,
        mut trace: Option<&mut PrefillTrace>,
    ) -> Result<Vec<f32>> {
        self.check_run(st, tokens)?;
        if chunk == 0 {
            return Err(err("a prefill chunk holds at least one token"));
        }
        self.check_chunk(tokens.len(), chunk)?;
        let mut logits = Vec::new();
        for part in tokens.chunks(chunk) {
            let mut ch = Chunk {
                pos0: st.pos,
                trace: trace.as_deref_mut(),
                caps: Vec::new(),
                snaps: Vec::new(),
            };
            logits = self.forward_chunk(st, part, &mut ch)?;
        }
        Ok(logits)
    }

    #[cfg_attr(
        not(all(feature = "candle", target_os = "macos")),
        allow(dead_code, reason = "only the macOS Metal path calls it")
    )]
    /// [`PrefillModel::forward`] (chunks of [`PREFILL_CHUNK`]) that also
    /// returns the conv snapshot at every multiple of `CHECKPOINT_EVERY`
    /// crossed, captured from the conv inputs inside each chunk.
    ///
    /// # Errors
    /// As [`PrefillModel::forward`], or a capture that missed a stream. On
    /// a device failure the state may hold partial work and no snapshot is
    /// returned (a `Session` restores a checkpoint).
    pub(crate) fn forward_checkpointed(
        &self,
        st: &mut DevState,
        tokens: &[i32],
    ) -> Result<(Vec<f32>, Vec<ConvSnapshot>)> {
        self.check_run(st, tokens)?;
        let mut logits = Vec::new();
        let mut snaps = Vec::new();
        for part in tokens.chunks(PREFILL_CHUNK) {
            let pos0 = st.pos;
            let caps: Vec<usize> = (1..=part.len())
                .filter(|j| (pos0 + j).is_multiple_of(CHECKPOINT_EVERY))
                .collect();
            let mut ch = Chunk {
                pos0,
                trace: None,
                snaps: vec![vec![[None, None, None, None]; self.cfg.slots]; caps.len()],
                caps,
            };
            logits = self.forward_chunk(st, part, &mut ch)?;
            for (ci, &j) in ch.caps.iter().enumerate() {
                let slots = ch.snaps[ci]
                    .iter()
                    .enumerate()
                    .map(|(slot, streams)| {
                        let mut hist: [Vec<f32>; STREAMS] = Default::default();
                        for (stream, h) in hist.iter_mut().enumerate() {
                            let t = streams[stream].as_ref().ok_or_else(|| {
                                err(format!(
                                    "a checkpoint capture missed slot {slot} stream {stream}"
                                ))
                            })?;
                            *h = t.flatten_all()?.to_vec1()?;
                        }
                        Ok(ConvState { hist })
                    })
                    .collect::<Result<Vec<_>>>()?;
                snaps.push(ConvSnapshot {
                    pos: pos0 + j,
                    slots,
                });
            }
        }
        Ok((logits, snaps))
    }

    fn forward_chunk(
        &self,
        st: &mut DevState,
        tokens: &[i32],
        ch: &mut Chunk<'_>,
    ) -> Result<Vec<f32>> {
        let c = &self.cfg;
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
            cur = self.layer(st, step0(ip), &cur, &mut blocks, None, ch)?;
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
                cur = self.layer(st, step, &cur, &mut blocks, msgs.as_ref(), ch)?;
            }
        }
        for ip in c.loop_end..c.physical_layers {
            cur = self.layer(st, step0(ip), &cur, &mut blocks, None, ch)?;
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
        let sync = || self.dev.synchronize();
        let mut lap = crate::prof::Lap::new("p sections", sync)?;
        let logits = self.m(global_name(Global::Output))?.forward(&h)?;
        lap.mark("c lm head", sync)?;
        let cap = c.softcap;
        // a cap of 0 means no cap (`refmodel`'s rule; 1/0 would zero the logits)
        let logits = if cap == 0.0 {
            logits
        } else {
            (logits.affine(f64::from(1.0 / cap), 0.0)?.tanh()? * f64::from(cap))?
        };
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

    /// A dense weight's `x W^T` against the f64 scalar matvec over the
    /// host-dequantized weight, `Q8_0` and BF16, both modes, CPU and Metal.
    /// Measured worst 2.535e-7 (CPU multi-token vs one-token, BF16; f32
    /// accumulation order only), identical over runs (2026-11-27, M-series
    /// GPU); gate about 2x.
    const TOL_DENSE_EXACT: f64 = 5e-7;

    /// The `Q8_0` tiny model against the scalar pass reading the same file,
    /// worst of logits, K, V and conv: measured 1.084e-6 (Metal; CPU
    /// 9.28e-7), identical over three runs (2026-11-27, M-series GPU); gate
    /// about 2x. Since the Metal prefill routes and runs the experts on the
    /// GPU (Task 17: the tiny model's F32 experts take `moe_slots`, which
    /// sums the picks in pick order where the scalar sums by expert id, and
    /// dots in lane-strided order) Metal measures 1.665e-6, identical over
    /// three runs; the gate was left where the host experts set it.
    const TOL_Q8_PREFILL: f64 = 2.2e-6;

    /// One chunking against another on the `Q8_0` tiny model, worst of
    /// logits, K, V and conv: measured 1.033e-6 (CPU, seven single tokens;
    /// Metal `[6, 1]` 1.029e-6), identical over three runs (2026-11-27);
    /// gate about 2x. The dense `Q8_0` products are bit-identical per token
    /// (`q8_0_dense_weight_is_f32_exact_for_any_token_count`); what is left
    /// is candle's f32 summation order in the attention and mix products,
    /// whose shapes follow the chunk.
    const TOL_CHUNKS: f64 = 2.1e-6;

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

    /// `x W^T` per token of `x` `(t_n, cols)`, against the f64 scalar matvec
    /// over the host-dequantized weight: one call over every token of a
    /// fresh tensor, the same on a narrowed input (a nonzero start offset in
    /// its buffer), and one call per token.
    fn dense_case(ty: u32, bytes: &[u8], rows: usize, cols: usize) -> Vec<(String, f64)> {
        use crate::quant::read_rows;
        use crate::reflayer0::matvec;
        use crate::testmodel::vals;
        let t_n = 5;
        let deq = read_rows(bytes, ty, cols, 0..rows).unwrap();
        let xs: Vec<f32> = (0..=t_n).flat_map(|t| vals(cols, 78 + t as u64)).collect();
        let want: Vec<f32> = xs[cols..]
            .chunks(cols)
            .flat_map(|x| matvec(&deq, rows, cols, x))
            .collect();
        let host = |t: &Tensor| -> Vec<f32> { t.flatten_all().unwrap().to_vec1().unwrap() };
        let mut out = Vec::new();
        let modes = [DenseMode::Native, DenseMode::F32];
        for (dev, mode) in devices()
            .into_iter()
            .flat_map(|d| modes.map(|m| (d.clone(), m)))
        {
            let cx = DenseCtx::new(&dev, &tiny_model_cfg(), mode).unwrap();
            let m = PMat::from_bytes(bytes, ty, rows, cols, &cx).unwrap();
            let fresh = Tensor::from_vec(xs[cols..].to_vec(), (t_n, cols), &dev).unwrap();
            let all = Tensor::from_vec(xs.clone(), (t_n + 1, cols), &dev).unwrap();
            let offset = all.narrow(0, 1, t_n).unwrap();
            let multi = host(&m.forward(&fresh).unwrap());
            let multi_off = host(&m.forward(&offset).unwrap());
            // the same rows through a non-contiguous view (transposed twice
            // from a (cols, tokens) copy) give the same products
            let strided = fresh.t().unwrap().contiguous().unwrap().t().unwrap();
            assert!(!strided.is_contiguous());
            let multi_strided = host(&m.forward(&strided).unwrap());
            assert_eq!(
                multi_strided, multi,
                "{mode:?} on {dev:?}: a non-contiguous input"
            );
            let single: Vec<f32> = (0..t_n)
                .flat_map(|t| host(&m.forward(&offset.narrow(0, t, 1).unwrap()).unwrap()))
                .collect();
            for (what, e) in [
                ("multi-token vs scalar", rel_rms(&multi, &want)),
                (
                    "multi-token offset input vs scalar",
                    rel_rms(&multi_off, &want),
                ),
                ("one-token vs scalar", rel_rms(&single, &want)),
                ("multi-token vs one-token", rel_rms(&multi, &single)),
            ] {
                println!("ggml type {ty} {mode:?} {what} on {dev:?}: {e:.3e}");
                out.push((format!("{mode:?} {what} on {dev:?}"), e));
            }
        }
        out
    }

    /// A `Q8_0` dense weight is f32 exact for any token count: the weights
    /// are dequantized in f32 and the activations stay f32, as in the scalar
    /// pass, so the only difference is f32 accumulation order, and on Metal
    /// a token's result is bit-identical however many tokens share the call.
    /// Before the fix, with candle's `QMatMul` (2026-11-27, M-series GPU):
    /// Metal multi-token 2.617e-5 (`kernel_mul_mm_q8_0_f32` dequantizes the
    /// weights to half) against one token at a time 4.8e-8; the same call
    /// on a narrowed input 1.55e0 (it reads from the buffer's start, not the
    /// layout's offset); the CPU 6.70e-4 for any token count (it quantizes
    /// the activations to `Q8_0`). See [`TOL_DENSE_EXACT`].
    #[test]
    fn q8_0_dense_weight_is_f32_exact_for_any_token_count() {
        use crate::quant::quantize_q8_0;
        use crate::testmodel::vals;
        let (rows, cols) = (96, 256);
        let bytes = quantize_q8_0(&vals(rows * cols, 77)).unwrap();
        for (what, e) in dense_case(GGML_Q8_0, &bytes, rows, cols) {
            assert!(e <= TOL_DENSE_EXACT, "Q8_0 {what}: {e:.3e}");
            if what.starts_with("Native multi-token vs one-token on Metal") {
                assert!(e == 0.0, "Q8_0 {what}: {e:.3e}, want bit-identical");
            }
        }
    }

    /// A BF16 dense weight, widened to f32: exact as the `Q8_0` one.
    #[test]
    fn bf16_dense_weight_is_f32_exact_for_any_token_count() {
        use crate::testmodel::vals;
        let (rows, cols) = (96, 256);
        let bytes: Vec<u8> = vals(rows * cols, 79)
            .iter()
            .flat_map(|x| {
                let b = u16::try_from(x.to_bits() >> 16).unwrap();
                b.to_le_bytes()
            })
            .collect();
        for (what, e) in dense_case(GGML_BF16, &bytes, rows, cols) {
            assert!(e <= TOL_DENSE_EXACT, "BF16 {what}: {e:.3e}");
        }
    }

    /// Measured 4.898e-8 (300 x 2304, three tokens; 4.851e-8 for one) on one
    /// Apple GPU (M5 Max), 2026-11-27, identical over runs; gate ~2x. f32
    /// accumulation order against the f64 scalar matvec only.
    #[cfg(target_os = "macos")]
    const TOL_KMAT_BF16: f64 = 1.0e-7;

    /// The output head's BF16 weight through our matvec kernel against the
    /// host f32 product, for one token (the prefill's head) and three.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_bf16_weight_through_the_kernel_matches_the_host_product() {
        let Ok(dev) = Device::new_metal(0) else {
            eprintln!("SKIPPED: no Metal device");
            return;
        };
        let cfg = crate::testmodel::tiny_model_cfg();
        let cx = DenseCtx::new(&dev, &cfg, DenseMode::Native).unwrap();
        let (rows, cols) = (300usize, 2304usize);
        let weights = crate::testmodel::vals(rows * cols, 7);
        let bytes: Vec<u8> = weights
            .iter()
            .flat_map(|v| u16::try_from(v.to_bits() >> 16).unwrap().to_le_bytes())
            .collect();
        let deq = read_rows(&bytes, GGML_BF16, cols, 0..rows).unwrap();
        let mat = PMat::from_bytes_kernel(&bytes, GGML_BF16, rows, cols, &cx).unwrap();
        assert!(
            matches!(mat, PMat::K(_)),
            "BF16 on Metal goes through our kernel"
        );
        let run = |input: &[f32], tokens: usize| -> Vec<f32> {
            mat.forward(&Tensor::from_vec(input.to_vec(), (tokens, cols), &dev).unwrap())
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap()
        };
        for tokens in [1usize, 3] {
            let input = crate::testmodel::vals(tokens * cols, 8);
            let got = run(&input, tokens);
            let want: Vec<f32> = (0..tokens)
                .flat_map(|t| {
                    crate::reflayer0::matvec(&deq, rows, cols, &input[t * cols..(t + 1) * cols])
                })
                .collect();
            let worst = rel_rms(&got, &want);
            println!("BF16 through the kernel, {tokens} tokens: {worst:.3e}");
            assert!(worst <= TOL_KMAT_BF16, "{worst:.3e}");
            // a token's bits do not depend on how many share the call
            for t in 0..tokens {
                let one = run(&input[t * cols..(t + 1) * cols], 1);
                let (a, b): (Vec<u32>, Vec<u32>) = (
                    got[t * rows..(t + 1) * rows]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect(),
                    one.iter().map(|v| v.to_bits()).collect(),
                );
                assert_eq!(a, b, "token {t} of {tokens}");
            }
        }
        // a BF16 weight of the wrong size is refused at load
        let refused =
            PMat::from_bytes_kernel(&bytes[..bytes.len() - 2], GGML_BF16, rows, cols, &cx)
                .unwrap_err();
        assert!(refused.0.contains("bytes"), "{refused}");
    }

    /// Logits, every slot's K and V, and the conv snapshot after one run.
    type Run = (Vec<f32>, Vec<(Vec<f32>, Vec<f32>)>, ConvSnapshot);

    fn run_cuts(p: &PrefillModel<'_>, c: &InklingConfig, dev: &Device, cuts: &[usize]) -> Run {
        let mut ds = DevState::new(c, 32, dev).unwrap();
        let mut got = Vec::new();
        let mut t0 = 0;
        for &t1 in cuts {
            got = p.forward(&mut ds, &TOKS[t0..t1]).unwrap();
            t0 = t1;
        }
        let kv = (0..c.slots).map(|s| ds.kv_host(s).unwrap()).collect();
        (got, kv, ds.snapshot().unwrap())
    }

    /// The worst of logits, K, V and conv between two runs.
    fn worst(a: &Run, b: &Run) -> f64 {
        let mut e = rel_rms(&a.0, &b.0);
        for ((ka, va), (kb, vb)) in a.1.iter().zip(&b.1) {
            e = e.max(rel_rms(ka, kb)).max(rel_rms(va, vb));
        }
        for (sa, sb) in a.2.slots.iter().zip(&b.2.slots) {
            for (ha, hb) in sa.hist.iter().zip(&sb.hist) {
                e = e.max(rel_rms(ha, hb));
            }
        }
        e
    }

    /// The `Q8_0`-experts tiny model against the scalar pass, worst of
    /// logits, K, V and conv: measured 3.856e-6 (Metal, grouped experts;
    /// CPU host path 1.349e-6), identical over three runs (2026-11-27, M5
    /// Max); gate about 2x. The grouped `Q8_0` dots are bit-identical to the
    /// per-slot kernel's; the gap to the CPU is the GPU's pick-order sum and
    /// lane-strided dots against the scalar's expert-id order, carried
    /// through 16 slots.
    const TOL_Q8_EXPERTS_PREFILL: f64 = 8e-6;

    /// The tiny model with `Q8_0` dense weights and `Q8_0` experts (expert
    /// FFN 32), as the mainline file: on Metal the experts take
    /// `moe_grouped`, on the CPU the host path; both against the scalar
    /// pass reading the same file. On Metal, the same model with the
    /// grouped down kernel's route weight patched out must miss by far,
    /// which proves the grouped kernels are the ones the prefill ran.
    #[test]
    fn q8_0_experts_prefill_runs_grouped_on_metal_and_matches_the_scalar_model() {
        use crate::testmodel::{gguf_bytes_q8_experts, tiny_q8_experts_cfg};
        let c = tiny_q8_experts_cfg();
        let file = GgufFile::from_bytes(&gguf_bytes_q8_experts(&c, &synth_model(&c))).unwrap();
        let src = GgufSource::new(&file);
        let r = RefModel::new(&c, &src, crate::reflayer0::Emulate::default()).unwrap();
        let mut st = State::new(&c, 32).unwrap();
        let logits = r
            .forward(&mut st, &TOKS, Want::Last, None)
            .unwrap()
            .remove(0);
        let kv_w = TOKS.len() * c.kv_heads * c.head_dim;
        let kv = st
            .slots
            .iter()
            .map(|s| (s.k[..kv_w].to_vec(), s.v[..kv_w].to_vec()))
            .collect();
        let want: Run = (logits, kv, st.snapshot());
        for dev in devices() {
            #[cfg_attr(
                not(target_os = "macos"),
                expect(unused_mut, reason = "patched on Metal")
            )]
            let mut p = PrefillModel::new(&file, &c, &dev).unwrap();
            let got = worst(&run_cuts(&p, &c, &dev, &[7]), &want);
            println!("Q8_0-experts prefill on {dev:?}: vs scalar {got:.3e}");
            assert!(got <= TOL_Q8_EXPERTS_PREFILL, "vs scalar {got:.3e}");
            #[cfg(target_os = "macos")]
            if let Some(mt) = &mut p.metal {
                assert!(
                    mt.experts
                        .iter()
                        .all(|(gu, dn, _)| gu.ty == GGML_Q8_0 && dn.ty == GGML_Q8_0)
                );
                let Some(bad) = crate::kernels::Gpu::patched(
                    "ys[(ulong)slot * p.d + tg.x] = a * route[slot];",
                    "ys[(ulong)slot * p.d + tg.x] = a;",
                ) else {
                    return;
                };
                mt.k = bad.k;
                let got = worst(&run_cuts(&p, &c, &dev, &[7]), &want);
                println!(
                    "Q8_0-experts prefill on {dev:?}, grouped route weight dropped: {got:.3e}"
                );
                assert!(got > 10.0 * TOL_Q8_EXPERTS_PREFILL, "{got:.3e}");
            }
        }
    }

    /// The persistent `MoeScratch` carries nothing from one call to the
    /// next: on the `Q8_0`-experts tiny model (grouped experts) and the F32
    /// one (per-slot experts), a prefill of 3 tokens after one of 7 on the
    /// same model equals, bit for bit, the 3 on a fresh model; and the
    /// prefill over the decode graph's experts
    /// ([`PrefillModel::with_experts`]) equals the one binding its own.
    #[cfg(target_os = "macos")]
    #[test]
    fn the_kept_moe_scratch_and_shared_experts_change_no_bit() {
        use crate::testmodel::{gguf_bytes_q8_experts, tiny_q8_experts_cfg};
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let Device::Metal(md) = &dev else {
            return;
        };
        let q8 = tiny_q8_experts_cfg();
        let f32c = tiny_model_cfg();
        let files = [
            (
                q8.clone(),
                GgufFile::from_bytes(&gguf_bytes_q8_experts(&q8, &synth_model(&q8))).unwrap(),
            ),
            (
                f32c.clone(),
                GgufFile::from_bytes(&gguf_bytes(&f32c, &synth_model(&f32c))).unwrap(),
            ),
        ];
        for (c, file) in &files {
            let fresh = PrefillModel::new(file, c, &dev).unwrap();
            let want = run_cuts(&fresh, c, &dev, &[3]);
            let used = PrefillModel::new(file, c, &dev).unwrap();
            let _ = run_cuts(&used, c, &dev, &[7]);
            let got = run_cuts(&used, c, &dev, &[3]);
            assert_eq!(got.0, want.0, "logits after a longer call");
            assert_eq!(got.1, want.1, "K/V after a longer call");
            assert_eq!(got.2, want.2, "conv after a longer call");
            let model = crate::devweights::DevModel::new(file, c, md).unwrap();
            let shared =
                PrefillModel::with_experts(file, c, &dev, DenseMode::Native, model.experts())
                    .unwrap();
            let got = run_cuts(&shared, c, &dev, &[3]);
            assert_eq!(got.0, want.0, "logits over shared experts");
            assert_eq!(got.1, want.1, "K/V over shared experts");
            assert_eq!(got.2, want.2, "conv over shared experts");
        }
    }

    /// The tiny model with `Q8_0` dense weights: the prefill against the
    /// scalar pass reading the same quantized file, and chunk independence:
    /// `[7]`, `[6, 1]` and seven single tokens give the same logits, K, V
    /// and conv. See [`TOL_Q8_PREFILL`] and [`TOL_CHUNKS`].
    #[test]
    fn q8_0_prefill_matches_the_scalar_model_and_is_independent_of_chunking() {
        use crate::testmodel::{gguf_bytes_q8, tiny_q8_cfg};
        let c = tiny_q8_cfg();
        let file = GgufFile::from_bytes(&gguf_bytes_q8(&c, &synth_model(&c))).unwrap();
        let src = GgufSource::new(&file);
        let r = RefModel::new(&c, &src, crate::reflayer0::Emulate::default()).unwrap();
        let mut st = State::new(&c, 32).unwrap();
        let logits = r
            .forward(&mut st, &TOKS, Want::Last, None)
            .unwrap()
            .remove(0);
        let kv = st
            .slots
            .iter()
            .map(|s| {
                (
                    s.k[..TOKS.len() * c.kv_heads * c.head_dim].to_vec(),
                    s.v[..TOKS.len() * c.kv_heads * c.head_dim].to_vec(),
                )
            })
            .collect();
        let want: Run = (logits, kv, st.snapshot());
        for dev in devices() {
            let p = PrefillModel::new(&file, &c, &dev).unwrap();
            #[cfg(target_os = "macos")]
            if dev.is_metal() {
                assert!(
                    p.mats.values().any(|m| matches!(m, PMat::K(_))),
                    "the Metal prefill holds no Q8_0 weight"
                );
            }
            let whole = run_cuts(&p, &c, &dev, &[7]);
            let e_scalar = worst(&whole, &want);
            let e_split = worst(&run_cuts(&p, &c, &dev, &[6, 7]), &whole);
            let e_ones = worst(&run_cuts(&p, &c, &dev, &[1, 2, 3, 4, 5, 6, 7]), &whole);
            println!(
                "Q8_0 prefill on {dev:?}: vs scalar {e_scalar:.3e}, [6, 1] vs [7] {e_split:.3e}, ones vs [7] {e_ones:.3e}"
            );
            assert!(e_scalar <= TOL_Q8_PREFILL, "vs scalar {e_scalar:.3e}");
            assert!(e_split <= TOL_CHUNKS, "[6, 1] vs [7] {e_split:.3e}");
            assert!(e_ones <= TOL_CHUNKS, "ones vs [7] {e_ones:.3e}");
        }
    }

    /// `forward_chunked` with a chunk of 3 equals the cuts `[3, 6, 7]`.
    #[test]
    fn internal_chunks_equal_the_same_cuts_by_hand() {
        let c = tiny_model_cfg();
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &synth_model(&c))).unwrap();
        for dev in devices() {
            let p = PrefillModel::new(&file, &c, &dev).unwrap();
            let by_hand = run_cuts(&p, &c, &dev, &[3, 6, 7]);
            let mut ds = DevState::new(&c, 32, &dev).unwrap();
            let got = p.forward_chunked(&mut ds, &TOKS, 3).unwrap();
            assert_eq!(got, by_hand.0, "on {dev:?}");
            assert_eq!(ds.snapshot().unwrap(), by_hand.2, "on {dev:?}");
        }
    }

    #[test]
    fn a_refused_restore_writes_nothing() {
        let c = tiny_model_cfg();
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &synth_model(&c))).unwrap();
        let dev = Device::Cpu;
        let p = PrefillModel::new(&file, &c, &dev).unwrap();
        let mut a = DevState::new(&c, 32, &dev).unwrap();
        p.forward(&mut a, &TOKS[..3]).unwrap();
        let mut bad = a.snapshot().unwrap();
        p.forward(&mut a, &TOKS[3..]).unwrap();
        let before = a.snapshot().unwrap();
        // the early slots differ, so writing them before the late check shows
        assert_ne!(bad.slots[0], before.slots[0]);
        bad.slots.last_mut().unwrap().hist[3].pop();
        assert!(a.restore(&bad).is_err());
        assert_eq!(a.snapshot().unwrap(), before);
        assert_eq!(a.pos, TOKS.len());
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

    /// Conv checkpoints taken inside a 256-token chunk against those of a
    /// 64-token chunking (a different summation order through the dense
    /// matmuls and the grouped experts, compounding over the layers):
    /// measured worst between 2e-6 and 3e-6 on Metal (the tiny model, 150 and
    /// 300 tokens; 2.866e-6 on the first pattern tried), a little over
    /// [`TOL_CHUNKS`]'s 2.1e-6 for 7 tokens; gate about 2x. Identical (0.0, asserted) when both runs are the same single chunk of at most 64 tokens.
    const TOL_CHECKPOINT: f64 = 5e-6;

    /// The scalar model's snapshots at the same positions, from 30 to 300
    /// tokens of the tiny model on CPU and Metal: measured worst 1.948e-5
    /// (30 tokens, CPU), growing with length only through f32 accumulation
    /// order (`TOL_PREFILL` is 1e-5 for 7 tokens); gate about 2x.
    const TOL_CKPT_SCALAR: f64 = 4e-5;

    fn ckpt_tokens(n: usize) -> Vec<i32> {
        (0..n)
            .map(|i| i32::try_from((i * 3 + i / 7 + 1) % 10).unwrap())
            .collect()
    }

    /// Feeds tokens from `start` through `forward_checkpointed` and checks
    /// every snapshot against the scalar model's state at that position
    /// (ground truth) and, from position 0, against a 64-token chunking
    /// stopped there; also the final state and logits.
    ///
    /// The 64-token chunking is not ground truth: on the tiny model the
    /// 64-chunk run from 100 flips one router near-tie that the single
    /// 156-token chunk and the scalar agree on (conv stream 2 of slot 7
    /// differs 1.5e-2 from the scalar, the single chunk matches it), so
    /// runs that start mid-sequence are held to the scalar only.
    fn check_checkpoints(start: usize, len: usize) {
        let c = tiny_model_cfg();
        let sm = synth_model(&c);
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &sm)).unwrap();
        let toks = ckpt_tokens(start + len);
        let want_pos: Vec<usize> = (start + 1..=start + len)
            .filter(|q| q % CHECKPOINT_EVERY == 0)
            .collect();
        // the scalar's snapshots at the checkpoints and its last logits
        let refm = RefModel::new(&c, &sm, crate::reflayer0::Emulate::default()).unwrap();
        let mut rs = State::new(&c, 512).unwrap();
        let mut ref_snaps = Vec::new();
        let mut ref_logits = Vec::new();
        let mut at = 0;
        for &q in want_pos.iter().chain(std::iter::once(&toks.len())) {
            if q > at {
                ref_logits = refm
                    .forward(&mut rs, &toks[at..q], Want::Last, None)
                    .unwrap()
                    .remove(0);
                at = q;
            }
            ref_snaps.push(rs.snapshot());
        }
        let ref_final = ref_snaps.pop().unwrap();
        let cmp =
            |dev: &Device, what: &str, tol: f64, got: &ConvSnapshot, want: &ConvSnapshot| -> f64 {
                let mut worst = 0.0f64;
                for (x, y) in got.slots.iter().zip(&want.slots) {
                    for st in 0..STREAMS {
                        let e = rel_rms(&x.hist[st], &y.hist[st]);
                        worst = worst.max(e);
                        crate::metal::device_gate(dev, e <= tol, || {
                            format!(
                                "{dev:?}: start {start} len {len}, {what}, stream {st}: {e:.3e}"
                            )
                        });
                    }
                }
                worst
            };
        let mut worst = 0.0f64;
        for dev in devices() {
            let p = PrefillModel::new(&file, &c, &dev).unwrap();
            let mut st_a = DevState::new(&c, 512, &dev).unwrap();
            let mut chk = DevState::new(&c, 512, &dev).unwrap();
            if start > 0 {
                p.forward_chunked(&mut st_a, &toks[..start], 64).unwrap();
            }
            let (logits, snaps) = p.forward_checkpointed(&mut st_a, &toks[start..]).unwrap();
            assert_eq!(snaps.iter().map(|s| s.pos).collect::<Vec<_>>(), want_pos);
            assert_eq!(st_a.pos, toks.len());
            for (snap, want) in snaps.iter().zip(&ref_snaps) {
                worst = worst.max(cmp(
                    &dev,
                    &format!("checkpoint {} vs scalar", snap.pos),
                    TOL_CKPT_SCALAR,
                    snap,
                    want,
                ));
                if start == 0 {
                    let from = chk.pos;
                    p.forward_chunked(&mut chk, &toks[from..snap.pos], 64)
                        .unwrap();
                    let chunked = chk.snapshot().unwrap();
                    worst = worst.max(cmp(
                        &dev,
                        &format!("checkpoint {} vs 64-chunks", snap.pos),
                        TOL_CHECKPOINT,
                        snap,
                        &chunked,
                    ));
                }
            }
            if start == 0 && len <= CHECKPOINT_EVERY {
                // the same single chunk of at most 64 tokens: bit for bit
                let from = chk.pos;
                if from < toks.len() {
                    p.forward_chunked(&mut chk, &toks[from..], 64).unwrap();
                }
                let same = cmp(
                    &dev,
                    "final conv vs the same single chunk",
                    0.0,
                    &st_a.snapshot().unwrap(),
                    &chk.snapshot().unwrap(),
                );
                assert_eq!(same, 0.0);
            }
            worst = worst.max(cmp(
                &dev,
                "final conv vs scalar",
                TOL_CKPT_SCALAR,
                &st_a.snapshot().unwrap(),
                &ref_final,
            ));
            let e = rel_rms(&logits, &ref_logits);
            worst = worst.max(e);
            assert!(e <= TOL_CKPT_SCALAR, "{dev:?}: logits vs scalar {e:.3e}");
        }
        println!("checkpoints start {start} len {len}: worst rel_rms {worst:.3e}");
    }

    /// A 150-token prefill in one chunk takes the snapshots at 64 and 128
    /// that chunks ending there take, within the chunking gate.
    #[test]
    fn checkpoints_inside_a_chunk_match_chunks_ending_there() {
        check_checkpoints(0, 150);
    }

    /// A chunk that ends mid-block, one that starts mid-block and crosses
    /// several checkpoints, a prompt shorter than 64 (no snapshot), an end
    /// exactly on a multiple, and more than one chunk.
    #[test]
    fn checkpoints_hold_for_odd_chunk_shapes() {
        check_checkpoints(0, 30);
        check_checkpoints(0, 64);
        check_checkpoints(100, 200);
        check_checkpoints(63, 2);
        check_checkpoints(0, 300);
    }

    #[test]
    fn a_failing_checkpointed_call_returns_nothing_and_refusals_leave_the_state() {
        let c = tiny_model_cfg();
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &synth_model(&c))).unwrap();
        for dev in devices() {
            let p = PrefillModel::new(&file, &c, &dev).unwrap();
            let mut st = DevState::new(&c, 64, &dev).unwrap();
            let fresh = st.snapshot().unwrap();
            let mut toks = ckpt_tokens(70);
            // no room: refused before any work
            assert!(p.forward_checkpointed(&mut st, &toks).is_err());
            toks.truncate(10);
            toks[5] = 99; // outside the vocabulary
            assert!(p.forward_checkpointed(&mut st, &toks).is_err());
            assert!(p.forward_checkpointed(&mut st, &[]).is_err());
            assert_eq!(st.pos, 0);
            assert_eq!(st.snapshot().unwrap(), fresh);
        }
    }

    /// A chunk over [`PREFILL_CHUNK`] on Metal is refused before any layer
    /// writes K/V or conv.
    #[cfg(target_os = "macos")]
    #[test]
    fn an_oversized_metal_chunk_is_refused_before_any_work() {
        let c = tiny_model_cfg();
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &synth_model(&c))).unwrap();
        for dev in devices().into_iter().filter(Device::is_metal) {
            let p = PrefillModel::new(&file, &c, &dev).unwrap();
            let mut st = DevState::new(&c, 512, &dev).unwrap();
            let toks = ckpt_tokens(300);
            p.forward_chunked(&mut st, &toks[..5], 5).unwrap();
            let before = st.snapshot().unwrap();
            let kv_before = st.k[0].flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let e = p.forward_chunked(&mut st, &toks[5..], 300).unwrap_err();
            assert!(e.to_string().contains("at most"), "{e}");
            assert_eq!(st.pos, 5);
            assert_eq!(st.snapshot().unwrap(), before);
            let kv_after = st.k[0].flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert_eq!(kv_before, kv_after);
            // a chunk over the cap but longer than the tokens is fine
            p.forward_chunked(&mut st, &toks[5..8], 4096).unwrap();
            assert_eq!(st.pos, 8);
        }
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
        assert!(p.forward(&mut st, &[-1]).is_err());
        // a bad token in a later chunk is refused before the first chunk runs
        assert!(p.forward_chunked(&mut st, &[1, 2, 99], 1).is_err());
        assert!(p.forward_chunked(&mut st, &[1], 0).is_err());
        assert_eq!(st.pos, 0);
        assert_eq!(
            st.snapshot().unwrap(),
            DevState::new(&c, 4, &dev).unwrap().snapshot().unwrap()
        );
        assert!(DevState::new(&c, 0, &dev).is_err());
        assert!(DevState::new(&c, c.context_length + 1, &dev).is_err());
    }
}
