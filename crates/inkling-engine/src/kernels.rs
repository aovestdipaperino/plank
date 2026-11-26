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
    pub fn pipeline(&self, p: &ComputePipeline) {
        self.0.setComputePipelineState(p.as_ref());
    }

    pub fn buffer(&self, index: usize, b: &Buffer, offset: usize) {
        // SAFETY: the caller keeps `b` alive until the command buffer
        // completes (`Queue::run` waits for it), and `offset` is inside it.
        unsafe {
            self.0
                .setBuffer_offset_atIndex(Some(b.as_ref()), offset, index);
        }
    }

    pub fn bytes<T>(&self, index: usize, v: &T) {
        // SAFETY: Metal copies `size_of::<T>()` bytes from `v` during this
        // call; `v` is a live reference for that long.
        unsafe {
            self.0
                .setBytes_length_atIndex(NonNull::from(v).cast(), size_of::<T>(), index);
        }
    }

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

/// `n` f32 from `b` starting at element `off`. The caller has waited for
/// every GPU write to `b`.
#[must_use]
#[expect(clippy::cast_ptr_alignment, reason = "Metal buffers are page aligned")]
pub fn read_f32(b: &Buffer, off: usize, n: usize) -> Vec<f32> {
    let mut v = vec![0f32; n];
    // SAFETY: `b` is shared storage at least `off + n` floats long (callers
    // size it), no GPU work is in flight on it (`Queue::run` waited), and
    // its contents pointer is page aligned.
    unsafe {
        std::ptr::copy_nonoverlapping(b.contents().cast::<f32>().add(off), v.as_mut_ptr(), n);
    }
    v
}

/// Writes `v` into `b` from element `off`. No GPU work may be in flight on
/// `b`.
#[expect(clippy::cast_ptr_alignment, reason = "Metal buffers are page aligned")]
pub fn write_f32(b: &Buffer, off: usize, v: &[f32]) {
    // SAFETY: as `read_f32`, writing instead of reading.
    unsafe {
        std::ptr::copy_nonoverlapping(v.as_ptr(), b.contents().cast::<f32>().add(off), v.len());
    }
}

/// Mirrors `IkMv` in `kernels.metal`.
#[repr(C)]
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
/// A weight type without a kernel, or a size that does not fit a u32.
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
    let params = IkMv {
        k: u32_of(w.cols)?,
        n: u32_of(w.rows)?,
        row_bytes: u32_of(row_bytes)?,
        x_stride: u32_of(w.cols)?,
        y_stride: u32_of(w.rows)?,
    };
    enc.pipeline(k.get(name)?);
    enc.buffer(0, &w.buf, w.off);
    enc.buffer(1, x.0, x.1);
    enc.buffer(2, y.0, y.1);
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
        read_f32(&yb, 0, rows * tokens)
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
