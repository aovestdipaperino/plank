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
const OWN_KERNELS: &[(&str, usize)] = &[("ik_mv_q8_0", 32), ("ik_mv_bf16", 32), ("ik_mv_f32", 32)];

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
    let raw: &ProtocolObject<dyn MTLDevice> = dev.device().as_ref();
    let lib = raw
        .newLibraryWithSource_options_error(&NSString::from_str(&source(situ_beta, situ_lb)), None)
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
    let k = Arc::new(Kernels { pipes });
    cache.push((key.0, key.1, key.2, Arc::clone(&k)));
    Ok(k)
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
}

#[cfg(test)]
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
        assert!(
            e > 10.0 * tol,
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
