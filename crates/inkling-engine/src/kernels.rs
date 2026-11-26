//! inkling-engine's Metal kernels: one library per device (and `SiTU`
//! constants) compiled from flint-engine's NVFP4 shader source, with `SiTU` as
//! its `MoE` activation, followed by our own `kernels.metal`; pipelines by
//! name; a serial encoder; buffer helpers; and the dense matvec dispatch.

use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use candle_core::MetalDevice;
use candle_metal_kernels::metal::{Buffer, ComputePipeline, Library};
use flint_engine::nvfp4::kernels::shader_source;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLDevice, MTLResourceOptions, MTLSize,
};

use crate::quant::{GGML_BF16, GGML_F32, GGML_Q8_0, tensor_len};
use crate::{Result, err};

const OWN: &str = include_str!("kernels.metal");

/// Our kernels and the threads per threadgroup each is dispatched with.
/// Later tasks append to this list.
const OWN_KERNELS: &[(&str, usize)] = &[
    ("ik_mv_q8_0", 32),
    ("ik_mv_bf16", 32),
    ("ik_mv_f32", 32),
    ("ik_rms_norm", 256),
    ("ik_clip_rows", 32),
    ("ik_conv_step", 256),
    ("ik_ew", 256),
];

/// Flint kernels inkling dispatches (Tasks 13 and 17 fill it).
const FLINT_KERNELS: &[(&str, usize)] = &[];

/// The simdgroup width every kernel assumes.
const SIMD: usize = 32;

/// The compiled kernels of one device.
#[derive(Debug)]
pub struct Kernels {
    pipes: HashMap<&'static str, ComputePipeline>,
}

impl Kernels {
    /// The pipeline of kernel `name`.
    ///
    /// # Errors
    /// No such kernel in the library list.
    pub fn get(&self, name: &str) -> Result<&ComputePipeline> {
        self.pipes
            .get(name)
            .ok_or_else(|| err(format!("no Metal kernel {name}")))
    }
}

type CacheEntry = (u64, u32, u32, Arc<Kernels>);
static CACHE: Mutex<Vec<CacheEntry>> = Mutex::new(Vec::new());

/// The library source: `SiTU` as flint's `MoE` activation, flint's NVFP4
/// source, then ours.
fn source(beta: f32, lb: f32) -> String {
    let up = if lb > 0.0 {
        format!("{lb:?}f * tanh((u) / {lb:?}f)")
    } else {
        "(u)".to_string()
    };
    format!(
        "#define MOE_ACT(g, u) ({beta:?}f * tanh((g) / {beta:?}f) / (1.0f + exp(-(g))) * {up})\n\
         {}\n#line 1 \"kernels.metal\"\n{OWN}",
        shader_source()
    )
}

/// The kernels for `dev` and these `SiTU` constants, compiled on first use.
///
/// # Errors
/// A compiler or pipeline failure, or a device whose simdgroups are not 32
/// wide or whose threadgroups are too small.
pub fn kernels(dev: &MetalDevice, situ_beta: f32, situ_lb: f32) -> Result<Arc<Kernels>> {
    let id = dev.device().registry_id();
    let key = (id, situ_beta.to_bits(), situ_lb.to_bits());
    let mut cache = CACHE.lock().map_err(|e| err(e.to_string()))?;
    if let Some(e) = cache.iter().find(|e| (e.0, e.1, e.2) == key) {
        return Ok(Arc::clone(&e.3));
    }
    let k = Arc::new(compile(dev, &source(situ_beta, situ_lb))?);
    cache.push((key.0, key.1, key.2, Arc::clone(&k)));
    Ok(k)
}

/// Compiles `src` and builds a pipeline for every listed kernel (uncached;
/// the tests also compile deliberately patched sources through it).
fn compile(dev: &MetalDevice, src: &str) -> Result<Kernels> {
    let raw: &ProtocolObject<dyn MTLDevice> = dev.device().as_ref();
    let lib = raw
        .newLibraryWithSource_options_error(&NSString::from_str(src), None)
        .map_err(|e| err(format!("inkling kernels do not compile: {e}")))?;
    let lib = Library::new(lib);
    let mut pipes = HashMap::new();
    for (name, threads) in OWN_KERNELS.iter().chain(FLINT_KERNELS) {
        let f = lib
            .get_function(name, None)
            .map_err(|e| err(format!("{name}: {e}")))?;
        let pipe = raw
            .newComputePipelineStateWithFunction_error(f.as_ref())
            .map_err(|e| err(format!("{name}: {e}")))?;
        if pipe.threadExecutionWidth() != SIMD {
            return Err(err(format!("{name}: simdgroups are not {SIMD} wide")));
        }
        if pipe.maxTotalThreadsPerThreadgroup() < *threads {
            return Err(err(format!(
                "{name}: threadgroups hold fewer than {threads} threads"
            )));
        }
        pipes.insert(*name, ComputePipeline::new(pipe));
    }
    Ok(Kernels { pipes })
}

/// A serial compute encoder: each dispatch sees the previous one's writes.
pub struct Enc(Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>);

impl std::fmt::Debug for Enc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Enc")
    }
}

impl Enc {
    /// Binds `p` for the dispatches that follow.
    pub fn pipeline(&self, p: &ComputePipeline) {
        self.0.setComputePipelineState(p.as_ref());
    }

    /// Binds `b` at byte `offset` to buffer slot `index`.
    ///
    /// # Errors
    /// `offset` lies past the end of `b`.
    pub fn buffer(&self, index: usize, b: &Buffer, offset: usize) -> Result<()> {
        if offset > b.length() {
            return Err(err(format!(
                "buffer offset {offset} is past the end of a {} byte buffer",
                b.length()
            )));
        }
        // SAFETY: the caller keeps `b` alive until the command buffer
        // completes (`Queue::run` waits for it), and `offset` was just
        // checked to be inside it.
        unsafe {
            self.0
                .setBuffer_offset_atIndex(Some(b.as_ref()), offset, index);
        }
        Ok(())
    }

    /// Copies `v` into the kernel's constant slot `index`. `T` must be
    /// `repr(C)` without padding bytes, mirroring the kernel's struct.
    pub fn bytes<T: Copy>(&self, index: usize, v: &T) {
        // SAFETY: Metal copies `size_of::<T>()` bytes from `v` during this
        // call; `v` is a live reference for that long.
        unsafe {
            self.0
                .setBytes_length_atIndex(NonNull::from(v).cast(), size_of::<T>(), index);
        }
    }

    /// Dispatches `groups` threadgroups of `threads` threads of the bound
    /// pipeline. Neither may be empty: Metal rejects a zero-size dispatch.
    pub fn dispatch(&self, groups: MTLSize, threads: MTLSize) {
        self.0
            .dispatchThreadgroups_threadsPerThreadgroup(groups, threads);
    }
}

/// A command queue of our own, so one step is one command buffer with one
/// serial encoder, outside candle's pool.
pub struct Queue(Retained<ProtocolObject<dyn MTLCommandQueue>>);

impl std::fmt::Debug for Queue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Queue")
    }
}

impl Queue {
    /// # Errors
    /// The device makes no queue.
    pub fn new(dev: &MetalDevice) -> Result<Self> {
        let raw: &ProtocolObject<dyn MTLDevice> = dev.device().as_ref();
        raw.newCommandQueue()
            .map(Self)
            .ok_or_else(|| err("no Metal command queue"))
    }

    /// Encodes with `f` into one serial encoder, commits and waits.
    ///
    /// # Errors
    /// `f` fails (nothing is committed), or the GPU reports an error.
    pub fn run(&self, f: impl FnOnce(&Enc) -> Result<()>) -> Result<()> {
        let cb = self
            .0
            .commandBuffer()
            .ok_or_else(|| err("no Metal command buffer"))?;
        let raw = cb
            .computeCommandEncoder()
            .ok_or_else(|| err("no Metal compute encoder"))?;
        let enc = Enc(raw);
        let encoded = f(&enc);
        enc.0.endEncoding();
        encoded?;
        cb.commit();
        cb.waitUntilCompleted();
        if let Some(e) = cb.error() {
            return Err(err(format!("Metal command buffer failed: {e}")));
        }
        Ok(())
    }
}

/// A 2-D size (depth 1).
#[must_use]
pub fn grid(width: usize, height: usize) -> MTLSize {
    MTLSize {
        width,
        height,
        depth: 1,
    }
}

/// `n` as a u32 kernel parameter.
///
/// # Errors
/// `n` does not fit.
pub fn u32_of(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| err(format!("{n} does not fit a u32 kernel parameter")))
}

/// A shared-storage buffer holding `bytes` (at least 4 bytes, Metal refuses
/// empty buffers).
///
/// # Errors
/// The allocation fails.
pub fn shared_bytes(dev: &MetalDevice, bytes: &[u8]) -> Result<Buffer> {
    let padded;
    let src = if bytes.len() < 4 {
        padded = [bytes, &[0u8; 4][..4 - bytes.len()]].concat();
        &padded[..]
    } else {
        bytes
    };
    dev.device()
        .new_buffer_with_data(
            src.as_ptr().cast(),
            src.len(),
            MTLResourceOptions::StorageModeShared,
        )
        .map_err(|e| err(format!("Metal buffer: {e}")))
}

/// # Errors
/// The allocation fails.
pub fn shared_f32(dev: &MetalDevice, v: &[f32]) -> Result<Buffer> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    shared_bytes(dev, &bytes)
}

/// # Errors
/// The allocation fails.
pub fn zeros_f32(dev: &MetalDevice, n: usize) -> Result<Buffer> {
    shared_bytes(dev, &vec![0u8; n.max(1) * 4])
}

/// The byte range of `n` f32 from element `off` of `b`, checked against its
/// length.
fn f32_range(b: &Buffer, off: usize, n: usize) -> Result<usize> {
    let end = off
        .checked_add(n)
        .and_then(|e| e.checked_mul(4))
        .filter(|e| *e <= b.length())
        .ok_or_else(|| {
            err(format!(
                "{n} floats at element {off} do not fit a {} byte buffer",
                b.length()
            ))
        })?;
    Ok(end)
}

/// `n` f32 from `b` starting at element `off`. The caller has waited for
/// every GPU write to `b`.
///
/// # Errors
/// The range lies outside `b`.
#[expect(clippy::cast_ptr_alignment, reason = "Metal buffers are page aligned")]
pub fn read_f32(b: &Buffer, off: usize, n: usize) -> Result<Vec<f32>> {
    f32_range(b, off, n)?;
    let mut v = vec![0f32; n];
    // SAFETY: the range was checked inside `b`, no GPU work is in flight on
    // it (`Queue::run` waited), and its contents pointer is page aligned.
    unsafe {
        std::ptr::copy_nonoverlapping(b.contents().cast::<f32>().add(off), v.as_mut_ptr(), n);
    }
    Ok(v)
}

/// Writes `v` into `b` from element `off`. No GPU work may be in flight on
/// `b`.
///
/// # Errors
/// The range lies outside `b`.
#[expect(clippy::cast_ptr_alignment, reason = "Metal buffers are page aligned")]
pub fn write_f32(b: &Buffer, off: usize, v: &[f32]) -> Result<()> {
    f32_range(b, off, v.len())?;
    // SAFETY: as `read_f32`, writing instead of reading.
    unsafe {
        std::ptr::copy_nonoverlapping(v.as_ptr(), b.contents().cast::<f32>().add(off), v.len());
    }
    Ok(())
}

/// Mirrors `IkMv` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct IkMv {
    k: u32,
    n: u32,
    row_bytes: u32,
    x_stride: u32,
    y_stride: u32,
}

/// A dense weight on the device: buffer, byte offset, ggml type, shape
/// (`rows` of `cols` values).
#[derive(Debug, Clone)]
pub struct DevMat {
    pub buf: Buffer,
    pub off: usize,
    pub ty: u32,
    pub cols: usize,
    pub rows: usize,
}

/// `y[t] = W x[t]` for `tokens` contiguous rows (`x` stride `cols`, `y`
/// stride `rows`); `x` and `y` are `(buffer, byte offset)`.
///
/// # Errors
/// A weight type without a kernel, a size that does not fit a u32, a
/// misaligned offset, or a weight, input or output range that runs past its
/// buffer. No tokens or no rows encodes nothing.
pub fn matvec(
    k: &Kernels,
    enc: &Enc,
    w: &DevMat,
    x: (&Buffer, usize),
    y: (&Buffer, usize),
    tokens: usize,
) -> Result<()> {
    let name = match w.ty {
        GGML_Q8_0 => "ik_mv_q8_0",
        GGML_BF16 => "ik_mv_bf16",
        GGML_F32 => "ik_mv_f32",
        ty => return Err(err(format!("no matvec kernel for ggml type {ty}"))),
    };
    let row_bytes =
        usize::try_from(tensor_len(w.ty, w.cols as u64)?).map_err(|_| err("row too large"))?;
    let (align, what) = match w.ty {
        GGML_F32 => (4, "f32"),
        _ => (2, "bf16/q8_0"),
    };
    if !w.off.is_multiple_of(align) || !x.1.is_multiple_of(4) || !y.1.is_multiple_of(4) {
        return Err(err(format!(
            "matvec offsets are not aligned (weight {} for {what}, input {}, output {})",
            w.off, x.1, y.1
        )));
    }
    if tokens == 0 || w.rows == 0 {
        return Ok(());
    }
    let fits = |off: usize, n: usize, unit: usize, buf: &Buffer| {
        n.checked_mul(unit)
            .and_then(|b| b.checked_add(off))
            .is_some_and(|end| end <= buf.length())
    };
    if !fits(w.off, w.rows, row_bytes, &w.buf) {
        return Err(err(format!(
            "weight of {} rows x {row_bytes} bytes at offset {} overruns its {} byte buffer",
            w.rows,
            w.off,
            w.buf.length()
        )));
    }
    if !fits(x.1, tokens, w.cols * 4, x.0) {
        return Err(err(format!(
            "input of {tokens} x {} floats at offset {} overruns its {} byte buffer",
            w.cols,
            x.1,
            x.0.length()
        )));
    }
    if !fits(y.1, tokens, w.rows * 4, y.0) {
        return Err(err(format!(
            "output of {tokens} x {} floats at offset {} overruns its {} byte buffer",
            w.rows,
            y.1,
            y.0.length()
        )));
    }
    let params = IkMv {
        k: u32_of(w.cols)?,
        n: u32_of(w.rows)?,
        row_bytes: u32_of(row_bytes)?,
        x_stride: u32_of(w.cols)?,
        y_stride: u32_of(w.rows)?,
    };
    enc.pipeline(k.get(name)?);
    enc.buffer(0, &w.buf, w.off)?;
    enc.buffer(1, x.0, x.1)?;
    enc.buffer(2, y.0, y.1)?;
    enc.bytes(3, &params);
    enc.dispatch(grid(w.rows, tokens), grid(SIMD, 1));
    Ok(())
}

/// A buffer and a byte offset into it.
pub type At<'a> = (&'a Buffer, usize);

/// Threads per threadgroup of the row, conv and elementwise kernels.
const ROW_THREADS: usize = 256;

/// Checks that `floats` f32 from `at` are 4-byte aligned and inside its
/// buffer; returns the end byte.
fn span(what: &str, at: At<'_>, floats: usize) -> Result<usize> {
    if !at.1.is_multiple_of(4) {
        return Err(err(format!("{what} offset {} is not aligned to 4", at.1)));
    }
    floats
        .checked_mul(4)
        .and_then(|b| b.checked_add(at.1))
        .filter(|end| *end <= at.0.length())
        .ok_or_else(|| {
            err(format!(
                "{what} of {floats} floats at offset {} overruns its {} byte buffer",
                at.1,
                at.0.length()
            ))
        })
}

/// Rejects a written range `w` (of `wn` floats) that overlaps a read range
/// `r` (of `rn` floats) in the same buffer, unless `same_ok` and the two are
/// the very same range (an elementwise in-place update). Both ranges must
/// already have passed [`span`].
fn no_overlap(what: &str, w: At<'_>, wn: usize, r: At<'_>, rn: usize, same_ok: bool) -> Result<()> {
    let same_buf = std::ptr::addr_eq(
        std::ptr::from_ref(w.0.as_ref()),
        std::ptr::from_ref(r.0.as_ref()),
    );
    let (w_end, r_end) = (w.1 + wn * 4, r.1 + rn * 4);
    let overlap = same_buf && wn > 0 && rn > 0 && w.1 < r_end && r.1 < w_end;
    if overlap && !(same_ok && w.1 == r.1 && wn == rn) {
        return Err(err(format!("{what}: the output overlaps an input")));
    }
    Ok(())
}

/// Mirrors `IkRows` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct IkRows {
    width: u32,
    has_w: u32,
    eps: f32,
}

/// RMS norm of `rows` rows of `width` (times `w`, `width` values, when
/// given), `x` into `y`, which may be exactly `x` (in place).
///
/// # Errors
/// A misaligned offset, a range that runs past its buffer, `y` partly
/// overlapping `x` or overlapping `w`, or a size that does not fit a u32. No
/// rows or a zero width encodes nothing.
#[expect(clippy::many_single_char_names, reason = "the kernel's operand names")]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the kernel's parameter block"
)]
pub fn rms_norm(
    k: &Kernels,
    enc: &Enc,
    x: At<'_>,
    w: Option<At<'_>>,
    y: At<'_>,
    width: usize,
    rows: usize,
    eps: f32,
) -> Result<()> {
    let n = width
        .checked_mul(rows)
        .ok_or_else(|| err("rms_norm: rows x width overflows"))?;
    span("rms_norm input", x, n)?;
    span("rms_norm output", y, n)?;
    no_overlap("rms_norm", y, n, x, n, true)?;
    if let Some(w) = w {
        span("rms_norm weight", w, width)?;
        no_overlap("rms_norm", y, n, w, width, false)?;
    }
    let p = IkRows {
        width: u32_of(width)?,
        has_w: u32::from(w.is_some()),
        eps,
    };
    u32_of(n)?;
    if n == 0 {
        return Ok(());
    }
    enc.pipeline(k.get("ik_rms_norm")?);
    enc.buffer(0, x.0, x.1)?;
    let wb = w.unwrap_or(x);
    enc.buffer(1, wb.0, wb.1)?;
    enc.buffer(2, y.0, y.1)?;
    enc.bytes(3, &p);
    enc.dispatch(grid(rows, 1), grid(ROW_THREADS, 1));
    Ok(())
}

/// Mirrors `IkClip` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct IkClip {
    width: u32,
    heads: u32,
    has_scale: u32,
    threshold: f32,
    tau: f32,
}

/// Per-channel scale (row `r` reads row `r % heads` of `scale`, `heads`
/// rows of `width`), clip each row to an L2 norm of at most `threshold`,
/// then times `tau`, in place.
///
/// # Errors
/// `heads` zero, a misaligned offset, a range that runs past its buffer, the
/// scale overlapping `x`, or a size that does not fit a u32. No rows or a
/// zero width encodes nothing.
#[expect(clippy::many_single_char_names, reason = "the kernel's operand names")]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the kernel's parameter block"
)]
pub fn clip_rows(
    k: &Kernels,
    enc: &Enc,
    x: At<'_>,
    scale: Option<At<'_>>,
    width: usize,
    rows: usize,
    heads: usize,
    threshold: f32,
    tau: f32,
) -> Result<()> {
    if heads == 0 {
        return Err(err("clip_rows needs at least one head"));
    }
    let n = width
        .checked_mul(rows)
        .ok_or_else(|| err("clip_rows: rows x width overflows"))?;
    span("clip_rows rows", x, n)?;
    if let Some(s) = scale {
        let sn = width
            .checked_mul(heads)
            .ok_or_else(|| err("clip_rows: heads x width overflows"))?;
        span("clip_rows scale", s, sn)?;
        no_overlap("clip_rows", x, n, s, sn, false)?;
        u32_of(sn)?;
    }
    let p = IkClip {
        width: u32_of(width)?,
        heads: u32_of(heads)?,
        has_scale: u32::from(scale.is_some()),
        threshold,
        tau,
    };
    u32_of(n)?;
    if n == 0 {
        return Ok(());
    }
    enc.pipeline(k.get("ik_clip_rows")?);
    enc.buffer(0, x.0, x.1)?;
    let s = scale.unwrap_or(x);
    enc.buffer(1, s.0, s.1)?;
    enc.bytes(2, &p);
    enc.dispatch(grid(rows, 1), grid(SIMD, 1));
    Ok(())
}

/// Mirrors `IkConv` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct IkConv {
    channels: u32,
    n_conv: u32,
    dyn_heads: u32,
    norm: f32,
}

/// One token of the causal short conv with a residual: `c` (`channels`
/// values) into `y`, continuing `hist` (`n_conv - 1` rows of `channels`, the
/// raw inputs of the previous tokens, oldest first), which it then shifts to
/// end with `c`. `taps` holds `channels * n_conv` static taps (tap
/// `n_conv - 1` on the current token); `dynamic` is this token's `heads *
/// n_conv` input-dependent taps (lag-fastest, lag 0 on the current token) and
/// the head count. `y` may be exactly `c`.
///
/// # Errors
/// `n_conv` zero, channels that do not split over the dynamic heads, a
/// misaligned offset, a range that runs past its buffer, `hist` overlapping
/// anything else, `y` overlapping an input other than exactly `c`, or a size
/// that does not fit a u32. No channels encodes nothing.
#[expect(clippy::too_many_arguments, reason = "mirrors the kernel's buffers")]
#[expect(clippy::many_single_char_names, reason = "the kernel's operand names")]
#[expect(clippy::cast_precision_loss, reason = "n_conv is a small tap count")]
pub fn conv_step(
    k: &Kernels,
    enc: &Enc,
    c: At<'_>,
    hist: At<'_>,
    taps: At<'_>,
    dynamic: Option<(At<'_>, usize)>,
    y: At<'_>,
    channels: usize,
    n_conv: usize,
) -> Result<()> {
    if n_conv == 0 || dynamic.is_some_and(|(_, h)| h == 0 || !channels.is_multiple_of(h)) {
        return Err(err("conv_step: bad tap count or dynamic heads"));
    }
    let heads = dynamic.map_or(0, |(_, h)| h);
    let big = || err("conv_step: sizes overflow");
    let hn = (n_conv - 1).checked_mul(channels).ok_or_else(big)?;
    let tn = n_conv.checked_mul(channels).ok_or_else(big)?;
    let dn = heads.checked_mul(n_conv).ok_or_else(big)?;
    span("conv_step input", c, channels)?;
    span("conv_step history", hist, hn)?;
    span("conv_step taps", taps, tn)?;
    span("conv_step output", y, channels)?;
    no_overlap("conv_step history", hist, hn, c, channels, false)?;
    no_overlap("conv_step history", hist, hn, taps, tn, false)?;
    no_overlap("conv_step history", hist, hn, y, channels, false)?;
    no_overlap("conv_step", y, channels, c, channels, true)?;
    no_overlap("conv_step", y, channels, taps, tn, false)?;
    if let Some((d, _)) = dynamic {
        span("conv_step dynamic taps", d, dn)?;
        no_overlap("conv_step history", hist, hn, d, dn, false)?;
        no_overlap("conv_step", y, channels, d, dn, false)?;
    }
    // Checked before the norm, so a huge tap count is an error, not an
    // integer overflow; exact in f32 for any real tap count.
    let nc = u32_of(n_conv)?;
    let norm = if heads > 0 {
        (2.0 * nc as f32 + 1.0).sqrt()
    } else {
        (nc as f32 + 1.0).sqrt()
    };
    let p = IkConv {
        channels: u32_of(channels)?,
        n_conv: nc,
        dyn_heads: u32_of(heads)?,
        norm,
    };
    u32_of(tn)?;
    u32_of(hn)?;
    if channels == 0 {
        return Ok(());
    }
    enc.pipeline(k.get("ik_conv_step")?);
    enc.buffer(0, c.0, c.1)?;
    enc.buffer(1, hist.0, hist.1)?;
    enc.buffer(2, taps.0, taps.1)?;
    let d = dynamic.map_or(taps, |(d, _)| d);
    enc.buffer(3, d.0, d.1)?;
    enc.buffer(4, y.0, y.1)?;
    enc.bytes(5, &p);
    enc.dispatch(
        grid(channels.div_ceil(ROW_THREADS), 1),
        grid(ROW_THREADS, 1),
    );
    Ok(())
}

/// The elementwise ops of `ik_ew`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Ew {
    /// `y = x0`.
    Copy,
    /// `y = x0 + x1`.
    Add,
    /// `y = x0 * sigmoid(x1)`.
    SigmoidMul,
    /// `y = cap * tanh(x0 / cap)`, computed as `refops::softcap` does
    /// (times the reciprocal of the cap).
    Softcap(f32),
}

/// Mirrors `IkEw` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct IkEw {
    n: u32,
    op: u32,
    a: f32,
    b: f32,
}

/// `y = op(x0, x1)` over `n` values; `x1` is ignored (and unchecked) by the
/// ops that do not read it. `y` may be exactly `x0` or `x1`.
///
/// # Errors
/// A misaligned offset, a range that runs past its buffer, `y` partly
/// overlapping an input, or a size that does not fit a u32. `n` zero encodes
/// nothing.
#[expect(clippy::many_single_char_names, reason = "the kernel's operand names")]
pub fn ew(
    k: &Kernels,
    enc: &Enc,
    op: Ew,
    x0: At<'_>,
    x1: At<'_>,
    y: At<'_>,
    n: usize,
) -> Result<()> {
    let (code, a, b) = match op {
        Ew::Copy => (0, 0.0, 0.0),
        Ew::Add => (1, 0.0, 0.0),
        Ew::SigmoidMul => (2, 0.0, 0.0),
        Ew::Softcap(cap) => (3, 1.0 / cap, cap),
    };
    let reads_x1 = matches!(op, Ew::Add | Ew::SigmoidMul);
    span("ew input", x0, n)?;
    span("ew output", y, n)?;
    no_overlap("ew", y, n, x0, n, true)?;
    if reads_x1 {
        span("ew second input", x1, n)?;
        no_overlap("ew", y, n, x1, n, true)?;
    }
    let p = IkEw {
        n: u32_of(n)?,
        op: code,
        a,
        b,
    };
    if n == 0 {
        return Ok(());
    }
    // An unread x1 is bound as x0, so its offset needs no check.
    let x1 = if reads_x1 { x1 } else { x0 };
    enc.pipeline(k.get("ik_ew")?);
    enc.buffer(0, x0.0, x0.1)?;
    enc.buffer(1, x1.0, x1.1)?;
    enc.buffer(2, y.0, y.1)?;
    enc.bytes(3, &p);
    enc.dispatch(grid(n.div_ceil(ROW_THREADS), 1), grid(ROW_THREADS, 1));
    Ok(())
}

/// A Metal device, its kernels (Inkling's `SiTU` constants) and a queue, for
/// kernel tests. `None`, after a `SKIPPED` line, without a Metal device.
#[cfg(test)]
pub(crate) struct Gpu {
    pub dev: MetalDevice,
    pub k: Arc<Kernels>,
    pub q: Queue,
}

#[cfg(test)]
impl Gpu {
    pub fn new() -> Option<Self> {
        let Ok(candle_core::Device::Metal(dev)) = candle_core::Device::new_metal(0) else {
            eprintln!("SKIPPED: no Metal device");
            return None;
        };
        let k = kernels(&dev, 4.0, 25.0).expect("kernels compile");
        let q = Queue::new(&dev).expect("queue");
        Some(Self { dev, k, q })
    }

    /// As [`Gpu::new`], but with the kernels compiled from our source with
    /// `from` (which must occur exactly once in the whole library source,
    /// inside `kernels.metal`) replaced by `to`: a deliberately broken
    /// kernel, to show a test can see the break.
    pub fn patched(from: &str, to: &str) -> Option<Self> {
        let Ok(candle_core::Device::Metal(dev)) = candle_core::Device::new_metal(0) else {
            eprintln!("SKIPPED: no Metal device");
            return None;
        };
        let src = source(4.0, 25.0);
        assert_eq!(
            OWN.matches(from).count(),
            1,
            "patch site {from:?} in kernels.metal"
        );
        assert_eq!(
            src.matches(from).count(),
            1,
            "patch site {from:?} in the library"
        );
        let k =
            Arc::new(compile(&dev, &src.replacen(from, to, 1)).expect("patched kernels compile"));
        let q = Queue::new(&dev).expect("queue");
        Some(Self { dev, k, q })
    }
}

#[cfg(test)]
#[expect(
    clippy::many_single_char_names,
    reason = "test cases name their buffers after the kernel operands"
)]
pub(crate) mod tests {
    use super::*;
    use crate::fixture::rel_rms;
    use crate::quant::{quantize_q8_0, read_rows};
    use crate::reflayer0::matvec as host_matvec;
    use crate::testmodel::vals;

    /// Measured 5.077e-8 on one Apple GPU (M5 Max), 2026-11-26; gate ~2x.
    const TOL_MV_Q8: f64 = 1.0e-7;
    /// Measured 6.087e-8 on one Apple GPU (M5 Max), 2026-11-26; gate ~2x.
    const TOL_MV_BF16: f64 = 1.2e-7;
    /// Measured 5.396e-8 on one Apple GPU (M5 Max), 2026-11-26; gate ~2x.
    const TOL_MV_F32: f64 = 1.1e-7;

    /// Asserts `got` matches `want` within `tol` and prints the figure.
    pub(crate) fn check(label: &str, got: &[f32], want: &[f32], tol: f64) {
        let e = rel_rms(got, want);
        println!("{label}: rel_rms {e:.3e} (gate {tol:.1e})");
        assert!(e <= tol, "{label}: {e:.3e} > {tol:.1e}");
    }

    /// Asserts a mutated run misses the unmutated reference by more than
    /// 10x the gate: the gate can see the mutation.
    pub(crate) fn sensitive(label: &str, got_mutated: &[f32], want: &[f32], tol: f64) {
        let e = rel_rms(got_mutated, want);
        println!("{label} (mutated): rel_rms {e:.3e}");
        // A NaN figure fails `check` too, so it counts as seen.
        assert!(
            e.is_nan() || e > 10.0 * tol,
            "{label}: the gate {tol:.1e} cannot see the mutation ({e:.3e})"
        );
    }

    fn run_mv(
        g: &Gpu,
        ty: u32,
        bytes: &[u8],
        cols: usize,
        rows: usize,
        x: &[f32],
        tokens: usize,
    ) -> Vec<f32> {
        let w = DevMat {
            buf: shared_bytes(&g.dev, bytes).unwrap(),
            off: 0,
            ty,
            cols,
            rows,
        };
        let xb = shared_f32(&g.dev, x).unwrap();
        let yb = zeros_f32(&g.dev, rows * tokens).unwrap();
        g.q.run(|enc| matvec(&g.k, enc, &w, (&xb, 0), (&yb, 0), tokens))
            .unwrap();
        read_f32(&yb, 0, rows * tokens).unwrap()
    }

    fn host(m: &[f32], rows: usize, cols: usize, x: &[f32], tokens: usize) -> Vec<f32> {
        (0..tokens)
            .flat_map(|t| host_matvec(m, rows, cols, &x[t * cols..(t + 1) * cols]))
            .collect()
    }

    #[test]
    fn the_q8_0_matvec_matches_the_dequantized_scalar_one() {
        let Some(g) = Gpu::new() else { return };
        let (cols, rows, tokens) = (2304, 96, 3);
        let m: Vec<f32> = vals(rows * cols, 41).iter().map(|v| v * 0.2).collect();
        let bytes = quantize_q8_0(&m).unwrap();
        let deq = read_rows(&bytes, GGML_Q8_0, cols, 0..rows).unwrap();
        let x = vals(tokens * cols, 42);
        let want = host(&deq, rows, cols, &x, tokens);
        check(
            "mv_q8_0",
            &run_mv(&g, GGML_Q8_0, &bytes, cols, rows, &x, tokens),
            &want,
            TOL_MV_Q8,
        );
        // mutation: one quant of row 5 flipped in sign
        let mut bad = bytes.clone();
        let at = 5 * (cols / 32) * 34 + 2 + 7;
        bad[at] = (bad[at].cast_signed().wrapping_neg()).cast_unsigned();
        sensitive(
            "mv_q8_0",
            &run_mv(&g, GGML_Q8_0, &bad, cols, rows, &x, tokens),
            &want,
            TOL_MV_Q8,
        );
    }

    #[test]
    fn the_bf16_matvec_matches_the_widened_scalar_one() {
        let Some(g) = Gpu::new() else { return };
        let (cols, rows, tokens) = (3072, 64, 2);
        let m = vals(rows * cols, 43);
        let bytes: Vec<u8> = m
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let deq = read_rows(&bytes, GGML_BF16, cols, 0..rows).unwrap();
        let x = vals(tokens * cols, 44);
        let want = host(&deq, rows, cols, &x, tokens);
        check(
            "mv_bf16",
            &run_mv(&g, GGML_BF16, &bytes, cols, rows, &x, tokens),
            &want,
            TOL_MV_BF16,
        );
        let mut bad = bytes.clone();
        bad[2 * (3 * cols + 11) + 1] ^= 0x40; // an exponent bit of row 3
        sensitive(
            "mv_bf16",
            &run_mv(&g, GGML_BF16, &bad, cols, rows, &x, tokens),
            &want,
            TOL_MV_BF16,
        );
    }

    #[test]
    fn the_f32_matvec_matches_the_scalar_one() {
        let Some(g) = Gpu::new() else { return };
        // Two tokens, so a kernel that ignores the token strides fails too.
        let (cols, rows, tokens) = (4608, 64, 2);
        let m = vals(rows * cols, 45);
        let bytes: Vec<u8> = m.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x = vals(tokens * cols, 46);
        let want = host(&m, rows, cols, &x, tokens);
        check(
            "mv_f32",
            &run_mv(&g, GGML_F32, &bytes, cols, rows, &x, tokens),
            &want,
            TOL_MV_F32,
        );
        let mut bad_m = m.clone();
        bad_m[9 * cols] += 5.0;
        let bad: Vec<u8> = bad_m.iter().flat_map(|v| v.to_le_bytes()).collect();
        sensitive(
            "mv_f32",
            &run_mv(&g, GGML_F32, &bad, cols, rows, &x, tokens),
            &want,
            TOL_MV_F32,
        );
    }

    #[test]
    fn an_unknown_weight_type_is_an_error() {
        let Some(g) = Gpu::new() else { return };
        let w = DevMat {
            buf: zeros_f32(&g.dev, 4).unwrap(),
            off: 0,
            ty: 99,
            cols: 4,
            rows: 1,
        };
        let x = zeros_f32(&g.dev, 4).unwrap();
        let e =
            g.q.run(|enc| matvec(&g.k, enc, &w, (&x, 0), (&x, 0), 1))
                .unwrap_err();
        assert!(e.0.contains("ggml type 99"), "{e}");
    }

    /// A weight of `ty` with `rows` x `cols` of seeded values, as device
    /// bytes plus the dequantized floats the scalar op sees.
    fn weight(ty: u32, rows: usize, cols: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
        let m = vals(rows * cols, seed);
        match ty {
            GGML_Q8_0 => {
                let m: Vec<f32> = m.iter().map(|v| v * 0.2).collect();
                let bytes = quantize_q8_0(&m).unwrap();
                let deq = read_rows(&bytes, ty, cols, 0..rows).unwrap();
                (bytes, deq)
            }
            GGML_BF16 => {
                let bytes: Vec<u8> = m
                    .iter()
                    .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect();
                let deq = read_rows(&bytes, ty, cols, 0..rows).unwrap();
                (bytes, deq)
            }
            _ => (m.iter().flat_map(|v| v.to_le_bytes()).collect(), m),
        }
    }

    /// Runs the matvec with the weight at byte `w_off`, `x` at byte `x_off`
    /// and `y` at byte `y_off`, every surrounding byte a sentinel, and checks
    /// the output against the scalar op and the sentinels untouched.
    fn edge(
        ty: u32,
        rows: usize,
        cols: usize,
        tokens: usize,
        offs: (usize, usize, usize),
        tol: f64,
    ) {
        let Some(g) = Gpu::new() else { return };
        let (w_off, x_off, y_off) = offs;
        let (bytes, deq) = weight(ty, rows, cols, 61);
        let x = vals(tokens * cols, 62);
        let want = host(&deq, rows, cols, &x, tokens);
        let mut wb = vec![0x7fu8; w_off];
        wb.extend_from_slice(&bytes);
        wb.extend_from_slice(&[0x7f; 8]);
        let w = DevMat {
            buf: shared_bytes(&g.dev, &wb).unwrap(),
            off: w_off,
            ty,
            cols,
            rows,
        };
        let mut xs = vec![f32::NAN; x_off / 4];
        xs.extend_from_slice(&x);
        let xb = shared_f32(&g.dev, &xs).unwrap();
        let n = rows * tokens;
        let sentinel = 12345.0f32;
        let total = y_off / 4 + n + 3;
        let yb = shared_f32(&g.dev, &vec![sentinel; total]).unwrap();
        g.q.run(|enc| matvec(&g.k, enc, &w, (&xb, x_off), (&yb, y_off), tokens))
            .unwrap();
        let all = read_f32(&yb, 0, total).unwrap();
        assert!(
            all[..y_off / 4]
                .iter()
                .all(|v| v.to_bits() == sentinel.to_bits())
                && all[y_off / 4 + n..]
                    .iter()
                    .all(|v| v.to_bits() == sentinel.to_bits()),
            "the kernel wrote outside y"
        );
        check(
            &format!("edge ty {ty} rows {rows} cols {cols} tokens {tokens} offs {offs:?}"),
            &all[y_off / 4..y_off / 4 + n],
            &want,
            tol,
        );
    }

    #[test]
    fn q8_0_with_an_offset_weight_and_one_row() {
        edge(GGML_Q8_0, 1, 96, 1, (34, 8, 12), TOL_MV_Q8);
    }

    #[test]
    fn bf16_with_cols_not_a_multiple_of_32() {
        edge(GGML_BF16, 1, 100, 1, (6, 8, 12), TOL_MV_BF16);
        edge(GGML_BF16, 3, 100, 2, (6, 8, 12), TOL_MV_BF16);
    }

    #[test]
    fn f32_with_cols_not_a_multiple_of_32() {
        edge(GGML_F32, 1, 100, 1, (8, 8, 12), TOL_MV_F32);
        edge(GGML_F32, 3, 100, 2, (8, 8, 12), TOL_MV_F32);
    }

    /// Each token's output block is its own input's product: distinct inputs
    /// per token, the blocks compared one by one (ties the `x` stride to
    /// `cols` and the `y` stride to `rows`).
    #[test]
    fn each_tokens_output_block_is_its_own_product() {
        let Some(g) = Gpu::new() else { return };
        let (cols, rows, tokens) = (100, 5, 3);
        let (bytes, deq) = weight(GGML_F32, rows, cols, 63);
        let x = vals(tokens * cols, 64);
        let got = run_mv(&g, GGML_F32, &bytes, cols, rows, &x, tokens);
        for t in 0..tokens {
            let want = host_matvec(&deq, rows, cols, &x[t * cols..(t + 1) * cols]);
            check(
                &format!("token {t}"),
                &got[t * rows..(t + 1) * rows],
                &want,
                TOL_MV_F32,
            );
        }
    }

    /// Runs a matvec of a 4 x 8 f32 weight (128 bytes) with the given
    /// buffers, offsets and token count.
    fn try_mv(
        (wbytes, w_off): (usize, usize),
        ty: u32,
        (xbytes, x_off): (usize, usize),
        (ybytes, y_off): (usize, usize),
        tokens: usize,
    ) -> (Result<()>, Vec<f32>) {
        let g = Gpu::new().expect("these tests need a Metal device");
        let w = DevMat {
            buf: shared_bytes(&g.dev, &vec![0u8; wbytes]).unwrap(),
            off: w_off,
            ty,
            cols: 8,
            rows: 4,
        };
        let xb = zeros_f32(&g.dev, xbytes / 4).unwrap();
        let yb = shared_f32(&g.dev, &vec![7.0; ybytes / 4]).unwrap();
        let r =
            g.q.run(|enc| matvec(&g.k, enc, &w, (&xb, x_off), (&yb, y_off), tokens));
        (r, read_f32(&yb, 0, ybytes / 4).unwrap())
    }

    #[test]
    fn a_weight_buffer_too_small_is_an_error() {
        // 128 bytes needed; 124 present, then 128 present at offset 4.
        let (r, _) = try_mv((124, 0), GGML_F32, (64, 0), (64, 0), 2);
        assert!(r.unwrap_err().0.contains("weight"));
        let (r, _) = try_mv((128, 4), GGML_F32, (64, 0), (64, 0), 2);
        assert!(r.unwrap_err().0.contains("weight"));
        let (r, _) = try_mv((132, 4), GGML_F32, (64, 0), (64, 0), 2);
        assert!(r.is_ok());
    }

    #[test]
    fn an_input_buffer_too_small_is_an_error() {
        // 2 tokens x 8 floats = 64 bytes needed.
        let (r, _) = try_mv((128, 0), GGML_F32, (60, 0), (64, 0), 2);
        assert!(r.unwrap_err().0.contains("input"));
        let (r, _) = try_mv((128, 0), GGML_F32, (64, 4), (64, 0), 2);
        assert!(r.unwrap_err().0.contains("input"));
    }

    #[test]
    fn an_output_buffer_too_small_is_an_error() {
        // 2 tokens x 4 rows = 32 bytes needed.
        let (r, _) = try_mv((128, 0), GGML_F32, (64, 0), (28, 0), 2);
        assert!(r.unwrap_err().0.contains("output"));
        let (r, _) = try_mv((128, 0), GGML_F32, (64, 0), (32, 4), 2);
        assert!(r.unwrap_err().0.contains("output"));
    }

    #[test]
    fn a_misaligned_offset_is_an_error() {
        let (r, _) = try_mv((256, 2), GGML_F32, (64, 0), (64, 0), 1);
        assert!(r.unwrap_err().0.contains("aligned"));
        let (r, _) = try_mv((256, 1), GGML_BF16, (64, 0), (64, 0), 1);
        assert!(r.unwrap_err().0.contains("aligned"));
        let (r, _) = try_mv((256, 0), GGML_F32, (64, 2), (64, 0), 1);
        assert!(r.unwrap_err().0.contains("aligned"));
        let (r, _) = try_mv((256, 0), GGML_F32, (64, 0), (64, 2), 1);
        assert!(r.unwrap_err().0.contains("aligned"));
        // BF16 only needs an even offset
        let (r, _) = try_mv((256, 2), GGML_BF16, (64, 0), (64, 0), 1);
        assert!(r.is_ok());
    }

    #[test]
    fn zero_tokens_dispatch_nothing() {
        let (r, y) = try_mv((128, 0), GGML_F32, (64, 0), (64, 0), 0);
        assert!(r.is_ok());
        assert!(y.iter().all(|v| v.to_bits() == 7.0f32.to_bits()));
    }

    #[test]
    fn a_buffer_offset_past_the_end_is_an_error() {
        let Some(g) = Gpu::new() else { return };
        let b = zeros_f32(&g.dev, 4).unwrap();
        let r = g.q.run(|enc| enc.buffer(0, &b, 20));
        assert!(r.unwrap_err().0.contains("offset"));
    }

    #[test]
    fn host_reads_and_writes_outside_the_buffer_are_errors() {
        let Some(g) = Gpu::new() else { return };
        let b = zeros_f32(&g.dev, 4).unwrap();
        assert!(read_f32(&b, 0, 4).is_ok());
        assert!(read_f32(&b, 1, 4).is_err());
        assert!(read_f32(&b, 5, 0).is_err());
        assert!(read_f32(&b, usize::MAX, 2).is_err());
        assert!(write_f32(&b, 3, &[1.0, 2.0]).is_err());
        assert!(write_f32(&b, usize::MAX, &[1.0]).is_err());
        write_f32(&b, 2, &[1.0, 2.0]).unwrap();
        assert_eq!(read_f32(&b, 0, 4).unwrap(), vec![0.0, 0.0, 1.0, 2.0]);
    }

    /// Measured at most 8.462e-8 (100 x 1, weighted) on one Apple GPU (M5
    /// Max), 2026-11-26; gate ~2x.
    const TOL_RMS: f64 = 1.7e-7;
    /// Measured at most 8.596e-8 (100 x 7 rows over 3 heads) on one Apple GPU
    /// (M5 Max), 2026-11-26; gate ~2x.
    const TOL_CLIP: f64 = 1.7e-7;
    /// Measured at most 6.648e-8 (100 channels, dynamic, chunked) on one
    /// Apple GPU (M5 Max), 2026-11-26; gate ~2x.
    const TOL_CONV: f64 = 1.4e-7;
    /// Measured at most 4.612e-8 (`sigmoid_mul`, n 1001) on one Apple GPU (M5
    /// Max), 2026-11-26; gate ~2x. Copy and add are compared exactly.
    const TOL_EW: f64 = 1.0e-7;

    const SENTINEL: f32 = 12345.0;

    /// A buffer of `v` placed after `pad` sentinels and followed by three
    /// more, so a kernel writing outside its range shows.
    fn padded(g: &Gpu, v: &[f32], pad: usize) -> Buffer {
        let mut all = vec![SENTINEL; pad];
        all.extend_from_slice(v);
        all.extend_from_slice(&[SENTINEL; 3]);
        shared_f32(&g.dev, &all).unwrap()
    }

    /// The `n` floats after `pad` sentinels of `b`, asserting every sentinel
    /// around them is intact.
    fn unpad(b: &Buffer, pad: usize, n: usize, label: &str) -> Vec<f32> {
        let all = read_f32(b, 0, pad + n + 3).unwrap();
        let intact = |s: &[f32]| s.iter().all(|v| v.to_bits() == SENTINEL.to_bits());
        assert!(
            intact(&all[..pad]) && intact(&all[pad + n..]),
            "{label}: a kernel wrote outside its range"
        );
        all[pad..pad + n].to_vec()
    }

    /// The scalar RMS norm of every row.
    fn want_rms(x: &[f32], width: usize, w: Option<&[f32]>) -> Vec<f32> {
        x.chunks(width)
            .flat_map(|r| {
                let mut r = r.to_vec();
                crate::refops::rms_norm(&mut r, w, 1e-6);
                r
            })
            .collect()
    }

    /// RMS norm on the GPU with `x` at float offset `off` (the weight at
    /// `off + 1`), in place or into a separate padded `y` at `off + 2`.
    fn gpu_rms(
        g: &Gpu,
        x: &[f32],
        w: Option<&[f32]>,
        width: usize,
        off: usize,
        in_place: bool,
    ) -> Vec<f32> {
        let rows = x.len() / width;
        let xb = padded(g, x, off);
        let wb = padded(g, w.unwrap_or(&[0.0]), off + 1);
        let wat = w.map(|_| (&wb, (off + 1) * 4));
        if in_place {
            g.q.run(|e| {
                rms_norm(
                    &g.k,
                    e,
                    (&xb, off * 4),
                    wat,
                    (&xb, off * 4),
                    width,
                    rows,
                    1e-6,
                )
            })
            .unwrap();
            unpad(&xb, off, x.len(), "rms_norm")
        } else {
            let yb = padded(g, &vec![0.0; x.len()], off + 2);
            g.q.run(|e| {
                rms_norm(
                    &g.k,
                    e,
                    (&xb, off * 4),
                    wat,
                    (&yb, (off + 2) * 4),
                    width,
                    rows,
                    1e-6,
                )
            })
            .unwrap();
            assert_eq!(
                unpad(&xb, off, x.len(), "rms_norm input"),
                x,
                "the input is untouched"
            );
            unpad(&yb, off + 2, x.len(), "rms_norm")
        }
    }

    fn rms_main(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (width, rows) = (2304, 3);
        let x = vals(width * rows, 50);
        let w: Vec<f32> = vals(width, 51).iter().map(|v| 1.0 + v).collect();
        (
            gpu_rms(g, &x, Some(&w), width, 0, true),
            want_rms(&x, width, Some(&w)),
        )
    }

    fn rms_odd(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (width, rows) = (100, 1);
        let x = vals(width * rows, 70);
        let w: Vec<f32> = vals(width, 71).iter().map(|v| 1.0 + v).collect();
        (
            gpu_rms(g, &x, Some(&w), width, 3, false),
            want_rms(&x, width, Some(&w)),
        )
    }

    #[test]
    fn rms_norm_matches_the_scalar_norm_with_and_without_a_weight() {
        let Some(g) = Gpu::new() else { return };
        let (got, want) = rms_main(&g);
        check("rms_norm 2304x3 weighted in place", &got, &want, TOL_RMS);
        let (got, want) = rms_odd(&g);
        check("rms_norm 100x1 weighted offset", &got, &want, TOL_RMS);
        for (width, rows, weighted, off, in_place) in [
            (128usize, 8usize, false, 0usize, true),
            (2305, 2, true, 5, false),
            (33, 5, false, 1, true),
            (1, 3, true, 2, false),
        ] {
            let x = vals(width * rows, 72);
            let w: Vec<f32> = vals(width, 73).iter().map(|v| 1.0 + v).collect();
            let w = weighted.then_some(&w[..]);
            check(
                &format!(
                    "rms_norm {width}x{rows} weighted {weighted} off {off} in place {in_place}"
                ),
                &gpu_rms(&g, &x, w, width, off, in_place),
                &want_rms(&x, width, w),
                TOL_RMS,
            );
        }
        // input mutation: one weight moved
        let (width, rows) = (2304, 3);
        let x = vals(width * rows, 50);
        let w: Vec<f32> = vals(width, 51).iter().map(|v| 1.0 + v).collect();
        let mut bad = w.clone();
        bad[7] += 1.0;
        sensitive(
            "rms_norm weight",
            &gpu_rms(&g, &x, Some(&bad), width, 0, true),
            &want_rms(&x, width, Some(&w)),
            TOL_RMS,
        );
    }

    /// The scalar clip then tau of every row, and how many rows shrank.
    fn want_clip(
        x: &[f32],
        s: Option<&[f32]>,
        hd: usize,
        heads: usize,
        thr: f32,
        tau: f32,
    ) -> (Vec<f32>, usize) {
        let mut shrunk = 0;
        let out = x
            .chunks(hd)
            .enumerate()
            .flat_map(|(i, r)| {
                let mut r = r.to_vec();
                let h = i % heads;
                if crate::refops::clip(&mut r, s.map(|s| &s[h * hd..(h + 1) * hd]), thr) < 1.0 {
                    shrunk += 1;
                }
                r.iter().map(|v| v * tau).collect::<Vec<_>>()
            })
            .collect();
        (out, shrunk)
    }

    #[expect(clippy::too_many_arguments, reason = "a test case's shape")]
    fn gpu_clip(
        g: &Gpu,
        x: &[f32],
        s: Option<&[f32]>,
        hd: usize,
        heads: usize,
        thr: f32,
        tau: f32,
        off: usize,
    ) -> Vec<f32> {
        let xb = padded(g, x, off);
        let sb = padded(g, s.unwrap_or(&[0.0]), off + 1);
        let sat = s.map(|_| (&sb, (off + 1) * 4));
        g.q.run(|e| {
            clip_rows(
                &g.k,
                e,
                (&xb, off * 4),
                sat,
                hd,
                x.len() / hd,
                heads,
                thr,
                tau,
            )
        })
        .unwrap();
        unpad(&xb, off, x.len(), "clip_rows")
    }

    const CLIP_THR: f32 = 22.627_417;

    /// 24 heads of 128 over 3 tokens, large enough that some rows clip and
    /// some do not.
    fn clip_inputs() -> (Vec<f32>, Vec<f32>) {
        let (hd, heads, tokens) = (128usize, 24usize, 3usize);
        let x: Vec<f32> = vals(hd * heads * tokens, 52)
            .iter()
            .map(|v| v * 6.0)
            .collect();
        let s: Vec<f32> = vals(hd * heads, 53).iter().map(|v| 1.0 + v).collect();
        (x, s)
    }

    fn clip_main(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (x, s) = clip_inputs();
        let (want, _) = want_clip(&x, Some(&s), 128, 24, CLIP_THR, 1.25);
        (gpu_clip(g, &x, Some(&s), 128, 24, CLIP_THR, 1.25, 0), want)
    }

    #[test]
    fn clip_rows_matches_the_scalar_clip_then_tau() {
        let Some(g) = Gpu::new() else { return };
        let (x, s) = clip_inputs();
        let (_, shrunk) = want_clip(&x, Some(&s), 128, 24, CLIP_THR, 1.25);
        println!("clip_rows: {shrunk} of {} rows shrink", x.len() / 128);
        assert!(
            shrunk > 0 && shrunk < x.len() / 128,
            "some rows clip and some do not"
        );
        let (got, want) = clip_main(&g);
        check("clip_rows 128 x 24 heads x 3 tokens", &got, &want, TOL_CLIP);
        // odd width, rows not a multiple of the heads, offsets, no scale, one row
        for (hd, heads, rows, scaled, off, mag) in [
            (100usize, 3usize, 7usize, true, 3usize, 4.0f32),
            (100, 1, 1, false, 0, 8.0),
            (33, 2, 5, true, 1, 9.0),
        ] {
            let x: Vec<f32> = vals(hd * rows, 74).iter().map(|v| v * mag).collect();
            let s: Vec<f32> = vals(hd * heads, 75).iter().map(|v| 1.0 + v).collect();
            let s = scaled.then_some(&s[..]);
            let (want, shrunk) = want_clip(&x, s, hd, heads, 10.0, 0.75);
            check(
                &format!(
                    "clip_rows {hd} x {rows} rows over {heads} heads scaled {scaled} off {off} ({shrunk} shrink)"
                ),
                &gpu_clip(&g, &x, s, hd, heads, 10.0, 0.75, off),
                &want,
                TOL_CLIP,
            );
        }
        // input mutation: head 1 reads head 0's scale
        let mut bad = s.clone();
        bad.copy_within(0..128, 128);
        let (want, _) = want_clip(&x, Some(&s), 128, 24, CLIP_THR, 1.25);
        sensitive(
            "clip_rows scale",
            &gpu_clip(&g, &x, Some(&bad), 128, 24, CLIP_THR, 1.25, 0),
            &want,
            TOL_CLIP,
        );
    }

    /// A conv run on the GPU: `chunks` gives the tokens of each separate
    /// command buffer (the history carries across them in its buffer), every
    /// operand at its own float offset from `off`. Returns the outputs and
    /// the final history.
    #[expect(clippy::too_many_arguments, reason = "a test case's shape")]
    fn gpu_conv(
        g: &Gpu,
        c: &[f32],
        ch: usize,
        taps: &[f32],
        n_conv: usize,
        dynt: Option<(&[f32], usize)>,
        hist0: &[f32],
        chunks: &[usize],
        off: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let tokens = c.len() / ch;
        assert_eq!(chunks.iter().sum::<usize>(), tokens);
        let (oc, oh, ot, od, oy) = (off, off + 1, off + 2, off + 3, off + 4);
        let cb = padded(g, c, oc);
        let hb = padded(g, hist0, oh);
        let tb = padded(g, taps, ot);
        let db = padded(g, dynt.map_or(&[0.0][..], |d| d.0), od);
        let yb = padded(g, &vec![0.0; c.len()], oy);
        let mut t0 = 0;
        for &n in chunks {
            g.q.run(|e| {
                for t in t0..t0 + n {
                    let dynamic =
                        dynt.map(|(_, heads)| ((&db, (od + t * heads * n_conv) * 4), heads));
                    conv_step(
                        &g.k,
                        e,
                        (&cb, (oc + t * ch) * 4),
                        (&hb, oh * 4),
                        (&tb, ot * 4),
                        dynamic,
                        (&yb, (oy + t * ch) * 4),
                        ch,
                        n_conv,
                    )?;
                }
                Ok(())
            })
            .unwrap();
            t0 += n;
        }
        (
            unpad(&yb, oy, c.len(), "conv_step"),
            unpad(&hb, oh, hist0.len(), "conv_step history"),
        )
    }

    /// The scalar conv of the same case, and its final history.
    fn want_conv(
        c: &[f32],
        ch: usize,
        taps: &[f32],
        n_conv: usize,
        dynt: Option<(&[f32], usize)>,
        hist0: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let mut hist = hist0.to_vec();
        let dt = dynt.map(|(taps, heads)| crate::refops::DynTaps { taps, heads });
        let y = crate::refops::conv_cont(c, ch, taps, n_conv, dt, &mut hist).unwrap();
        (y, hist)
    }

    /// 100 channels (not a multiple of the 256 threads) over 4 heads, 4 taps,
    /// 6 tokens in command buffers of 1, 2 and 3 tokens (the first holds
    /// fewer tokens than the 3-column history), from a nonzero history, at
    /// odd offsets. Outputs then final history, GPU and scalar.
    fn conv_chunked(g: &Gpu, dynamic: bool) -> (Vec<f32>, Vec<f32>) {
        let (ch, n_conv, tokens, heads) = (100usize, 4usize, 6usize, 4usize);
        let c = vals(ch * tokens, 76);
        let taps = vals(ch * n_conv, 77);
        let d = vals(tokens * heads * n_conv, 78);
        let hist0 = vals((n_conv - 1) * ch, 79);
        let dynt = dynamic.then_some((&d[..], heads));
        let (y, h) = gpu_conv(g, &c, ch, &taps, n_conv, dynt, &hist0, &[1, 2, 3], 3);
        let (wy, wh) = want_conv(&c, ch, &taps, n_conv, dynt, &hist0);
        ([y, h].concat(), [wy, wh].concat())
    }

    fn conv_static(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        conv_chunked(g, false)
    }

    fn conv_dynamic(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        conv_chunked(g, true)
    }

    #[test]
    fn conv_step_matches_conv_cont_static_and_dynamic() {
        let Some(g) = Gpu::new() else { return };
        let (ch, n_conv, tokens, heads) = (1024usize, 4usize, 6usize, 8usize);
        let c = vals(ch * tokens, 54);
        let taps = vals(ch * n_conv, 55);
        let d = vals(tokens * heads * n_conv, 56);
        let zero = vec![0.0f32; (n_conv - 1) * ch];
        for dynamic in [false, true] {
            let dynt = dynamic.then_some((&d[..], heads));
            let (want, hist) = want_conv(&c, ch, &taps, n_conv, dynt, &zero);
            let (got, got_hist) = gpu_conv(&g, &c, ch, &taps, n_conv, dynt, &zero, &[tokens], 0);
            check(
                &format!("conv_step 1024 ch dynamic {dynamic}"),
                &got,
                &want,
                TOL_CONV,
            );
            assert_eq!(got_hist, hist, "the history holds the raw inputs exactly");
            if dynamic {
                // input mutation: lags reversed (lag 0 read as the oldest token)
                let rev: Vec<f32> = d
                    .chunks(n_conv)
                    .flat_map(|l| l.iter().rev().copied().collect::<Vec<_>>())
                    .collect();
                let (bad, _) = gpu_conv(
                    &g,
                    &c,
                    ch,
                    &taps,
                    n_conv,
                    Some((&rev, heads)),
                    &zero,
                    &[tokens],
                    0,
                );
                sensitive("conv_step dynamic lags", &bad, &want, TOL_CONV);
            }
        }
    }

    #[test]
    fn conv_step_carries_the_history_across_command_buffers() {
        let Some(g) = Gpu::new() else { return };
        for dynamic in [false, true] {
            let (got, want) = conv_chunked(&g, dynamic);
            let n = 100 * 6;
            check(
                &format!("conv_step 100 ch chunks 1+2+3 from a nonzero history, dynamic {dynamic}"),
                &got[..n],
                &want[..n],
                TOL_CONV,
            );
            assert_eq!(
                got[n..],
                want[n..],
                "the carried history holds the raw inputs exactly"
            );
        }
    }

    #[test]
    fn conv_step_with_one_and_two_taps() {
        let Some(g) = Gpu::new() else { return };
        // one tap: no history at all; two taps: a one-column history
        for (n_conv, heads) in [(1usize, 5usize), (2, 1)] {
            let (ch, tokens) = (35usize, 4usize);
            let c = vals(ch * tokens, 80);
            let taps = vals(ch * n_conv, 81);
            let d = vals(tokens * heads * n_conv, 82);
            let hist0 = vals((n_conv - 1) * ch, 83);
            for dynamic in [false, true] {
                let dynt = dynamic.then_some((&d[..], heads));
                let (y, h) = gpu_conv(&g, &c, ch, &taps, n_conv, dynt, &hist0, &[1, 3], 1);
                let (wy, wh) = want_conv(&c, ch, &taps, n_conv, dynt, &hist0);
                check(
                    &format!("conv_step n_conv {n_conv} dynamic {dynamic}"),
                    &y,
                    &wy,
                    TOL_CONV,
                );
                assert_eq!(h, wh);
            }
        }
    }

    fn gpu_ew(g: &Gpu, op: Ew, x0: &[f32], x1: &[f32], off: usize, in_place: bool) -> Vec<f32> {
        let n = x0.len();
        let b0 = padded(g, x0, off);
        let b1 = padded(g, x1, off + 1);
        if in_place {
            g.q.run(|e| {
                ew(
                    &g.k,
                    e,
                    op,
                    (&b0, off * 4),
                    (&b1, (off + 1) * 4),
                    (&b0, off * 4),
                    n,
                )
            })
            .unwrap();
            unpad(&b0, off, n, "ew")
        } else {
            let y = padded(g, &vec![0.0; n], off + 2);
            g.q.run(|e| {
                ew(
                    &g.k,
                    e,
                    op,
                    (&b0, off * 4),
                    (&b1, (off + 1) * 4),
                    (&y, (off + 2) * 4),
                    n,
                )
            })
            .unwrap();
            unpad(&y, off + 2, n, "ew")
        }
    }

    const EW_N: usize = 3072;

    fn ew_add(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (a, b) = (vals(EW_N, 57), vals(EW_N, 58));
        let want = a.iter().zip(&b).map(|(x, y)| x + y).collect();
        (gpu_ew(g, Ew::Add, &a, &b, 0, false), want)
    }

    fn ew_sigmoid(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (a, b) = (vals(EW_N, 57), vals(EW_N, 58));
        let b: Vec<f32> = b.iter().map(|v| v * 8.0).collect();
        let want = a
            .iter()
            .zip(&b)
            .map(|(x, y)| x * crate::refops::sigmoid(*y))
            .collect();
        (gpu_ew(g, Ew::SigmoidMul, &a, &b, 0, false), want)
    }

    fn ew_softcap(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let a: Vec<f32> = vals(EW_N, 57).iter().map(|v| v * 200.0).collect();
        let mut want = a.clone();
        crate::refops::softcap(&mut want, 30.0);
        (gpu_ew(g, Ew::Softcap(30.0), &a, &[0.0], 0, false), want)
    }

    /// Logits up to 30 x 1e4: past where fast-math `tanh` breaks.
    fn ew_softcap_huge(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let a: Vec<f32> = vals(EW_N, 59).iter().map(|v| v * 6e5).collect();
        let mut want = a.clone();
        crate::refops::softcap(&mut want, 30.0);
        (gpu_ew(g, Ew::Softcap(30.0), &a, &[0.0], 0, false), want)
    }

    #[test]
    fn elementwise_ops_match_the_scalar_ones() {
        let Some(g) = Gpu::new() else { return };
        let a = vals(EW_N, 57);
        assert_eq!(gpu_ew(&g, Ew::Copy, &a, &[0.0], 0, false), a);
        let (got, want) = ew_add(&g);
        assert_eq!(got, want, "f32 adds are exact");
        let (got, want) = ew_sigmoid(&g);
        check("sigmoid_mul", &got, &want, TOL_EW);
        let (got, want) = ew_softcap(&g);
        check("softcap", &got, &want, TOL_EW);
        let (got, want_huge) = ew_softcap_huge(&g);
        check("softcap huge", &got, &want_huge, TOL_EW);
        let a_big: Vec<f32> = a.iter().map(|v| v * 200.0).collect();
        sensitive(
            "softcap cap",
            &gpu_ew(&g, Ew::Softcap(20.0), &a_big, &[0.0], 0, false),
            &want,
            TOL_EW,
        );
        // odd sizes, offsets, in place on x0
        for (n, off) in [(1001usize, 3usize), (1, 1), (257, 2)] {
            let (a, b) = (vals(n, 84), vals(n, 85));
            let add: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
            assert_eq!(
                gpu_ew(&g, Ew::Add, &a, &b, off, true),
                add,
                "add n {n} off {off}"
            );
            assert_eq!(
                gpu_ew(&g, Ew::Copy, &a, &[0.0], off, false),
                a,
                "copy n {n} off {off}"
            );
            let sm: Vec<f32> = a
                .iter()
                .zip(&b)
                .map(|(x, y)| x * crate::refops::sigmoid(*y))
                .collect();
            check(
                &format!("sigmoid_mul n {n} off {off} in place"),
                &gpu_ew(&g, Ew::SigmoidMul, &a, &b, off, true),
                &sm,
                TOL_EW,
            );
            let a_big: Vec<f32> = a.iter().map(|v| v * 200.0).collect();
            let mut sc = a_big.clone();
            crate::refops::softcap(&mut sc, 30.0);
            check(
                &format!("softcap n {n} off {off} in place"),
                &gpu_ew(&g, Ew::Softcap(30.0), &a_big, &[0.0], off, true),
                &sc,
                TOL_EW,
            );
        }
    }

    /// The library compiles with fast math, whose `tanh` returns 0 at 44 and
    /// NaN from 45 up (measured on an M5 Max); the softcap uses
    /// `precise::tanh`, so a huge logit saturates to the cap as the scalar op
    /// does. Likewise the sigmoid saturates cleanly at both ends.
    #[test]
    fn softcap_and_sigmoid_saturate_for_huge_inputs() {
        let Some(g) = Gpu::new() else { return };
        let xs = [
            44.0f32, 45.0, 100.0, 1e4, 3e38, -45.0, -1e4, -3e38, 0.0, 1.0,
        ];
        let mut want: Vec<f32> = xs.iter().map(|v| v * 30.0).collect();
        let big = want.clone();
        crate::refops::softcap(&mut want, 30.0);
        let got = gpu_ew(&g, Ew::Softcap(30.0), &big, &[0.0], 0, false);
        println!("softcap of huge inputs: {got:?}");
        assert!(got.iter().all(|v| v.is_finite()), "{got:?}");
        check("softcap huge", &got, &want, TOL_EW);
        let ones = vec![1.0f32; xs.len()];
        let got = gpu_ew(&g, Ew::SigmoidMul, &ones, &xs, 0, false);
        let want: Vec<f32> = xs.iter().map(|v| crate::refops::sigmoid(*v)).collect();
        println!("sigmoid of huge inputs: {got:?}");
        assert!(got.iter().all(|v| v.is_finite()), "{got:?}");
        check("sigmoid huge", &got, &want, TOL_EW);
    }

    type Case = fn(&Gpu) -> (Vec<f32>, Vec<f32>);

    /// Each entry breaks one kernel with a one-line source patch; the test
    /// case it names passes on the real kernel and must miss by more than
    /// 10x its gate on the broken one.
    const KERNEL_MUTATIONS: &[(&str, &str, &str, Case, f64)] = &[
        (
            "rms: drops simdgroup 7's partial sum",
            "for (uint i = 0; i < 8; ++i) {",
            "for (uint i = 0; i < 7; ++i) {",
            rms_main,
            TOL_RMS,
        ),
        (
            "rms: weight read reversed",
            "v *= w[i];",
            "v *= w[p.width - 1 - i];",
            rms_main,
            TOL_RMS,
        ),
        (
            "rms: mean over width + 1",
            "tot / float(p.width)",
            "tot / float(p.width + 1)",
            rms_odd,
            TOL_RMS,
        ),
        (
            "rms: rows past 1 read row r % 2",
            "device const float *xr = x + (ulong)r * p.width;",
            "device const float *xr = x + (ulong)(r % 2) * p.width;",
            rms_main,
            TOL_RMS,
        ),
        (
            "clip: scale row r / heads",
            "scale + (ulong)(r % p.heads) * p.width",
            "scale + (ulong)(r / p.heads) * p.width",
            clip_main,
            TOL_CLIP,
        ),
        (
            "clip: factor allowed above 1",
            "(sqrt(s) + 1e-6f), 0.0f, 1.0f);",
            "(sqrt(s) + 1e-6f), 0.0f, 2.0f);",
            clip_main,
            TOL_CLIP,
        ),
        (
            "clip: tau dropped",
            "xr[i] = xr[i] * f * p.tau;",
            "xr[i] = xr[i] * f;",
            clip_main,
            TOL_CLIP,
        ),
        (
            "clip: per-channel scale reads channel 0",
            "v *= sr[i];",
            "v *= sr[0];",
            clip_main,
            TOL_CLIP,
        ),
        (
            "conv: dynamic lag 0 on the oldest token",
            "const uint i = past - lag;",
            "const uint i = lag;",
            conv_dynamic,
            TOL_CONV,
        ),
        (
            "conv: dynamic head by channel modulo",
            "const uint h = ch / (p.channels / p.dyn_heads);",
            "const uint h = ch % p.dyn_heads;",
            conv_dynamic,
            TOL_CONV,
        ),
        (
            "conv: static taps read the history reversed",
            "const float v = k == past ? cur : hist[(ulong)k * p.channels + ch];",
            "const float v = k == past ? cur : hist[(ulong)(past - 1 - k) * p.channels + ch];",
            conv_static,
            TOL_CONV,
        ),
        (
            "conv: history not shifted",
            "= hist[(ulong)(i + 1) * p.channels + ch];",
            "= hist[(ulong)i * p.channels + ch];",
            conv_static,
            TOL_CONV,
        ),
        (
            "conv: residual dropped",
            "y[ch] = (cur + acc) / p.norm;",
            "y[ch] = acc / p.norm;",
            conv_static,
            TOL_CONV,
        ),
        (
            "conv: 1/sqrt(2 n_conv + 1) scale dropped",
            "y[ch] = (cur + acc) / p.norm;",
            "y[ch] = cur + acc;",
            conv_dynamic,
            TOL_CONV,
        ),
        (
            "ew: add subtracts",
            "case 1: y[i] = v + x1[i];",
            "case 1: y[i] = v - x1[i];",
            ew_add,
            TOL_EW,
        ),
        (
            "ew: sigmoid of -x1",
            "exp(-x1[i])",
            "exp(x1[i])",
            ew_sigmoid,
            TOL_EW,
        ),
        (
            "ew: softcap without 1/cap inside",
            "precise::tanh(v * p.a) * p.b",
            "precise::tanh(v) * p.b",
            ew_softcap,
            TOL_EW,
        ),
        (
            "ew: softcap on fast-math tanh",
            "precise::tanh(v * p.a)",
            "tanh(v * p.a)",
            ew_softcap_huge,
            TOL_EW,
        ),
    ];

    #[test]
    fn every_kernel_source_mutation_fails_its_test() {
        let Some(g) = Gpu::new() else { return };
        for (label, from, to, case, tol) in KERNEL_MUTATIONS {
            let (got, want) = case(&g);
            check(&format!("{label} (unpatched)"), &got, &want, *tol);
            let Some(bad) = Gpu::patched(from, to) else {
                return;
            };
            let (got, want) = case(&bad);
            sensitive(label, &got, &want, *tol);
        }
    }

    /// A Gpu and a fresh buffer of `n` sentinels.
    fn buf(g: &Gpu, n: usize) -> Buffer {
        shared_f32(&g.dev, &vec![SENTINEL; n]).unwrap()
    }

    fn untouched(b: &Buffer, n: usize) -> bool {
        read_f32(b, 0, n)
            .unwrap()
            .iter()
            .all(|v| v.to_bits() == SENTINEL.to_bits())
    }

    #[test]
    fn rms_norm_rejects_bad_ranges() {
        let Some(g) = Gpu::new() else { return };
        let (x, w, y) = (buf(&g, 40), buf(&g, 10), buf(&g, 40));
        let run = |x: At<'_>, w: Option<At<'_>>, y: At<'_>, width, rows| {
            g.q.run(|e| rms_norm(&g.k, e, x, w, y, width, rows, 1e-6))
        };
        assert!(run((&x, 0), Some((&w, 0)), (&y, 0), 10, 4).is_ok());
        let e = |r: Result<()>| r.unwrap_err().0;
        assert!(e(run((&x, 4), None, (&y, 0), 10, 4)).contains("input"));
        assert!(e(run((&x, 0), None, (&y, 4), 10, 4)).contains("output"));
        assert!(e(run((&x, 0), Some((&w, 4)), (&y, 0), 10, 4)).contains("weight"));
        assert!(e(run((&x, 2), None, (&y, 0), 10, 2)).contains("aligned"));
        assert!(e(run((&x, 0), None, (&x, 4), 10, 2)).contains("overlap"));
        assert!(e(run((&x, 0), Some((&x, 0)), (&x, 0), 10, 2)).contains("overlap"));
        assert!(e(run((&x, 0), None, (&y, 0), usize::MAX, 2)).contains("overflow"));
        // zero rows or width: nothing written
        let y2 = buf(&g, 40);
        assert!(run((&x, 0), None, (&y2, 0), 10, 0).is_ok());
        assert!(run((&x, 0), None, (&y2, 0), 0, 4).is_ok());
        assert!(untouched(&y2, 40));
    }

    #[test]
    fn clip_rows_rejects_bad_ranges() {
        let Some(g) = Gpu::new() else { return };
        let (x, s) = (buf(&g, 40), buf(&g, 20));
        let run = |x: At<'_>, s: Option<At<'_>>, width, rows, heads| {
            g.q.run(|e| clip_rows(&g.k, e, x, s, width, rows, heads, 1.0, 1.0))
        };
        assert!(run((&x, 0), Some((&s, 0)), 10, 4, 2).is_ok());
        let e = |r: Result<()>| r.unwrap_err().0;
        assert!(e(run((&x, 0), None, 10, 4, 0)).contains("head"));
        assert!(e(run((&x, 4), None, 10, 4, 1)).contains("rows"));
        assert!(e(run((&x, 0), Some((&s, 4)), 10, 4, 2)).contains("scale"));
        assert!(e(run((&x, 0), Some((&s, 0)), 10, 4, 3)).contains("scale"));
        assert!(e(run((&x, 1), None, 10, 1, 1)).contains("aligned"));
        assert!(e(run((&x, 0), Some((&x, 40)), 10, 2, 1)).contains("overlap"));
        let x2 = buf(&g, 40);
        assert!(run((&x2, 0), None, 10, 0, 1).is_ok());
        assert!(untouched(&x2, 40));
    }

    #[test]
    fn conv_step_rejects_bad_ranges() {
        let Some(g) = Gpu::new() else { return };
        // 8 channels, 4 taps, 2 heads: c 8, hist 24, taps 32, dyn 8, y 8
        let (c, h, t, d, y) = (buf(&g, 8), buf(&g, 24), buf(&g, 32), buf(&g, 8), buf(&g, 8));
        let run =
            |c: At<'_>, h: At<'_>, t: At<'_>, d: Option<(At<'_>, usize)>, y: At<'_>, ch, nc| {
                g.q.run(|e| conv_step(&g.k, e, c, h, t, d, y, ch, nc))
            };
        let e = |r: Result<()>| r.unwrap_err().0;
        assert!(run((&c, 0), (&h, 0), (&t, 0), Some(((&d, 0), 2)), (&y, 0), 8, 4).is_ok());
        assert!(e(run((&c, 0), (&h, 0), (&t, 0), None, (&y, 0), 8, 0)).contains("tap count"));
        assert!(
            e(run(
                (&c, 0),
                (&h, 0),
                (&t, 0),
                Some(((&d, 0), 3)),
                (&y, 0),
                8,
                4
            ))
            .contains("heads")
        );
        assert!(
            e(run(
                (&c, 0),
                (&h, 0),
                (&t, 0),
                Some(((&d, 0), 0)),
                (&y, 0),
                8,
                4
            ))
            .contains("heads")
        );
        assert!(e(run((&c, 4), (&h, 0), (&t, 0), None, (&y, 0), 8, 4)).contains("input"));
        assert!(e(run((&c, 0), (&h, 4), (&t, 0), None, (&y, 0), 8, 4)).contains("history"));
        assert!(e(run((&c, 0), (&h, 0), (&t, 4), None, (&y, 0), 8, 4)).contains("taps"));
        assert!(
            e(run(
                (&c, 0),
                (&h, 0),
                (&t, 0),
                Some(((&d, 4), 2)),
                (&y, 0),
                8,
                4
            ))
            .contains("dynamic")
        );
        assert!(e(run((&c, 0), (&h, 0), (&t, 0), None, (&y, 4), 8, 4)).contains("output"));
        assert!(e(run((&c, 2), (&h, 0), (&t, 0), None, (&y, 0), 4, 4)).contains("aligned"));
        // the history written while an input or the output aliases it
        assert!(e(run((&h, 0), (&h, 0), (&t, 0), None, (&y, 0), 8, 4)).contains("overlap"));
        assert!(e(run((&c, 0), (&h, 0), (&t, 0), None, (&h, 64), 8, 4)).contains("overlap"));
        assert!(e(run((&c, 0), (&h, 0), (&h, 0), None, (&y, 0), 2, 4)).contains("overlap"));
        assert!(
            e(run(
                (&c, 0),
                (&h, 0),
                (&t, 0),
                Some(((&h, 0), 2)),
                (&y, 0),
                8,
                4
            ))
            .contains("overlap")
        );
        // y partly over c is refused; y exactly c is the in-place step
        assert!(e(run((&t, 0), (&h, 0), (&d, 0), None, (&t, 4), 4, 2)).contains("overlap"));
        // channels zero: nothing written
        let (h2, y2) = (buf(&g, 24), buf(&g, 8));
        assert!(run((&c, 0), (&h2, 0), (&t, 0), None, (&y2, 0), 0, 4).is_ok());
        assert!(untouched(&h2, 24) && untouched(&y2, 8));
        // a huge tap count with no channels is an error, not an overflow
        assert!(run((&c, 0), (&h2, 0), (&t, 0), None, (&y2, 0), 0, usize::MAX).is_err());
        assert!(
            run(
                (&c, 0),
                (&h2, 0),
                (&t, 0),
                Some(((&d, 0), 1)),
                (&y2, 0),
                0,
                usize::MAX
            )
            .is_err()
        );
        assert!(run((&c, 0), (&h2, 0), (&t, 0), None, (&y2, 0), 0, 1 << 33).is_err());
    }

    #[test]
    fn conv_step_in_place_matches_out_of_place() {
        let Some(g) = Gpu::new() else { return };
        let (ch, n_conv) = (37usize, 3usize);
        let c = vals(ch, 86);
        let taps = vals(ch * n_conv, 87);
        let hist0 = vals((n_conv - 1) * ch, 88);
        let (want, wh) = want_conv(&c, ch, &taps, n_conv, None, &hist0);
        let (cb, hb, tb) = (
            shared_f32(&g.dev, &c).unwrap(),
            shared_f32(&g.dev, &hist0).unwrap(),
            shared_f32(&g.dev, &taps).unwrap(),
        );
        g.q.run(|e| {
            conv_step(
                &g.k,
                e,
                (&cb, 0),
                (&hb, 0),
                (&tb, 0),
                None,
                (&cb, 0),
                ch,
                n_conv,
            )
        })
        .unwrap();
        check(
            "conv_step in place",
            &read_f32(&cb, 0, ch).unwrap(),
            &want,
            TOL_CONV,
        );
        assert_eq!(read_f32(&hb, 0, wh.len()).unwrap(), wh);
    }

    #[test]
    fn ew_rejects_bad_ranges() {
        let Some(g) = Gpu::new() else { return };
        let (a, b, y) = (buf(&g, 16), buf(&g, 8), buf(&g, 16));
        let run =
            |op, x0: At<'_>, x1: At<'_>, y: At<'_>, n| g.q.run(|e| ew(&g.k, e, op, x0, x1, y, n));
        let e = |r: Result<()>| r.unwrap_err().0;
        assert!(e(run(Ew::Add, (&a, 0), (&b, 0), (&y, 0), 16)).contains("second input"));
        // the unread x1 is not checked
        assert!(run(Ew::Copy, (&a, 0), (&b, 64), (&y, 0), 16).is_ok());
        assert!(run(Ew::Softcap(3.0), (&a, 0), (&b, 64), (&y, 0), 16).is_ok());
        assert!(e(run(Ew::Copy, (&a, 4), (&b, 0), (&y, 0), 16)).contains("input"));
        assert!(e(run(Ew::Copy, (&a, 0), (&b, 0), (&y, 4), 16)).contains("output"));
        assert!(e(run(Ew::Copy, (&a, 2), (&b, 0), (&y, 0), 4)).contains("aligned"));
        assert!(e(run(Ew::Copy, (&a, 0), (&b, 0), (&a, 4), 8)).contains("overlap"));
        assert!(e(run(Ew::Add, (&a, 0), (&y, 4), (&y, 0), 8)).contains("overlap"));
        // in place on either input is allowed
        assert!(run(Ew::Add, (&a, 0), (&y, 0), (&y, 0), 8).is_ok());
        let y2 = buf(&g, 16);
        assert!(run(Ew::Add, (&a, 0), (&b, 0), (&y2, 0), 0).is_ok());
        assert!(untouched(&y2, 16));
    }

    /// Our `SiTU` `MOE_ACT` comes before flint's `#ifndef` default, so the
    /// routed kernels compiled into our library use it (Metal only warns on
    /// a redefined macro, so a successful compile alone would not show it).
    #[test]
    fn the_situ_activation_precedes_flints_default() {
        let src = source(4.0, 25.0);
        let ours = src.find("#define MOE_ACT").expect("our MOE_ACT");
        let guard = src.find("#ifndef MOE_ACT").expect("flint's guard");
        assert!(ours < guard, "MOE_ACT is defined after flint's default");
        assert!(
            src[..guard].contains("4.0f * tanh((g) / 4.0f)"),
            "{}",
            &src[..200]
        );
        assert!(src[..guard].contains("25.0f * tanh((u) / 25.0f)"));
        assert!(src.contains("MOE_ACT(gr, ur)") && src.contains("MOE_ACT(g, u);"));
        assert!(source(4.0, 0.0).starts_with(
            "#define MOE_ACT(g, u) (4.0f * tanh((g) / 4.0f) / (1.0f + exp(-(g))) * (u))\n"
        ));
    }
}
