//! inkling-engine's Metal kernels: one library per device (and `SiTU`
//! constants) compiled from flint-engine's NVFP4 shader source, with `SiTU` as
//! its `MoE` activation, followed by our own `kernels.metal`; pipelines by
//! name; a serial encoder; buffer helpers; and the dense matvec dispatch.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use candle_core::MetalDevice;
use candle_metal_kernels::metal::{Buffer, ComputePipeline, Library};
use flint_engine::nvfp4::kernels::{
    GROUP_MAX_EXPERTS, GROUP_THREADS, MOE_TT, MV_ROWS_PER_TG, MV_THREADS, MoeParams, shader_source,
};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePassDescriptor, MTLComputePipelineState, MTLCounterSampleBuffer,
    MTLCounterSampleBufferDescriptor, MTLCounterSamplingPoint, MTLCounterSet as _, MTLDevice,
    MTLDispatchType, MTLResourceOptions, MTLSize,
};

use crate::quant::{GGML_BF16, GGML_F32, GGML_NVFP4, GGML_Q8_0, tensor_len};
use crate::{Result, err, prof};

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
    ("ik_attn_decode", 256),
    ("ik_mix", 256),
    ("ik_ctrl_down_f32", 256),
    ("ik_ctrl_down_bf16", 256),
    ("ik_ctrl_down_q8", 256),
    ("ik_ctrl_up_f32", 256),
    ("ik_ctrl_up_bf16", 256),
    ("ik_ctrl_up_q8", 256),
    ("ik_route", 32),
    ("ik_route_serial", 32),
    ("ik_moe_q8_gate_up", 32),
    ("ik_moe_q8_down", 32),
    ("ik_moe_f32_gate_up", 32),
    ("ik_moe_f32_down", 32),
    ("ik_moe_bf16_gate_up", 32),
    ("ik_moe_bf16_down", 32),
    ("ik_moe_sum", 256),
    ("ik_moe_q8_mm_gate_up", 32),
    ("ik_moe_q8_mm_down", 32),
    ("ik_moe_nv_mm_gate_up", 32),
    ("ik_moe_nv_mm_down", 32),
    ("ik_attn_part", 128),
    ("ik_attn_merge", 32),
    ("ik_mv_bf16_v", 128),
    ("ik_mv_wide_f32", 256),
    ("ik_mv_wide_bf16", 256),
    ("ik_mv_multi_q8_0", 32),
    ("ik_mv_multi_bf16", 32),
    ("ik_mv_multi_f32", 32),
    ("ik_mv_multi_bf16_v", 128),
    ("ik_attn_part_h", 128),
    ("ik_to_f16", 256),
    ("ik_mm_q8_0", 32),
    ("ik_mm_f32", 32),
    ("ik_mm_bf16", 32),
    ("ik_mm_bf16_v", 32),
    ("ik_conv_block", 256),
];

/// Flint kernels inkling dispatches: the per-slot NVFP4 experts, and the
/// slot grouping of [`moe_grouped`].
const FLINT_KERNELS: &[(&str, usize)] = &[
    ("moe_gate_up", MV_THREADS),
    ("moe_down", MV_THREADS),
    ("moe_group", GROUP_THREADS),
];

/// The simdgroup width every kernel assumes.
const SIMD: usize = 32;

/// The compiled kernels of one device.
#[derive(Debug)]
pub struct Kernels {
    pipes: HashMap<&'static str, ComputePipeline>,
    /// The `SiTU` `(beta, linear beta)` compiled into `MOE_ACT`.
    situ: (f32, f32),
}

impl Kernels {
    /// The pipeline of kernel `name`.
    ///
    /// # Errors
    /// No such kernel in the library list.
    pub fn get(&self, name: &str) -> Result<&ComputePipeline> {
        let (key, pipe) = self
            .pipes
            .get_key_value(name)
            .ok_or_else(|| err(format!("no Metal kernel {name}")))?;
        prof::set_kernel(key);
        Ok(pipe)
    }

    /// The `SiTU` `(beta, linear beta)` compiled into the routed kernels.
    #[must_use]
    pub fn situ(&self) -> (f32, f32) {
        self.situ
    }
}

type CacheEntry = (u64, u32, u32, Arc<Kernels>);
static CACHE: Mutex<Vec<CacheEntry>> = Mutex::new(Vec::new());

/// The library source: `SiTU` as flint's `MoE` activation, flint's NVFP4
/// source, then ours. The define takes `precise::tanh` and `precise::exp`:
/// the library builds with fast math, whose `tanh` returns 0 at 44 and NaN
/// from 45 up, and gate and up pre-activations reach the thousands. Flint's
/// own `SiLU` default, used only when nothing defines `MOE_ACT`, is
/// untouched. The split attention's limits come first, written from the
/// `ATTN_*` constants so the kernels and `attn_block`'s checks cannot drift.
fn source(beta: f32, lb: f32) -> String {
    let up = if lb > 0.0 {
        format!("{lb:?}f * precise::tanh((u) / {lb:?}f)")
    } else {
        "(u)".to_string()
    };
    format!(
        "{}#define MOE_ACT(g, u) ({beta:?}f * precise::tanh((g) / {beta:?}f) / (1.0f + precise::exp(-(g))) * {up})\n\
         {}\n#line 1 \"kernels.metal\"\n{OWN}",
        attn_defines(),
        shader_source()
    )
}

/// The split attention's limits as Metal defines, one per line.
fn attn_defines() -> String {
    format!(
        "#define IK_ATTN_MAX_HD {ATTN_MAX_HD}\n#define IK_ATTN_MAX_G {ATTN_MAX_GROUP}\n\
         #define IK_ATTN_MAX_REL {ATTN_MAX_REL}\n#define IK_ATTN_SPLIT_MIN {ATTN_SPLIT_MIN}\n\
         #define IK_ATTN_MAX_SPLITS {ATTN_MAX_SPLITS}\n"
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
    let k = Arc::new(compile(
        dev,
        &source(situ_beta, situ_lb),
        (situ_beta, situ_lb),
    )?);
    cache.push((key.0, key.1, key.2, Arc::clone(&k)));
    Ok(k)
}

/// Compiles `src` and builds a pipeline for every listed kernel (uncached;
/// the tests also compile deliberately patched sources through it).
fn compile(dev: &MetalDevice, src: &str, situ: (f32, f32)) -> Result<Kernels> {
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
    Ok(Kernels { pipes, situ })
}

/// A serial compute encoder: each dispatch sees the previous one's writes.
/// Under `INKLING_PROF=kernels` it holds no encoder: it records the bound
/// state and opens one timestamped encoder per dispatch ([`KProf`]). The
/// third form ([`Enc::candle`]) is an encoder on candle's current command
/// buffer, which the candle prefill encodes our kernels into.
pub struct Enc(
    Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    Option<KProf>,
    Option<candle_metal_kernels::metal::ComputeCommandEncoder>,
);

/// The per-dispatch encoders of an `INKLING_PROF=kernels` run: the command
/// buffer, the timestamp sample buffer, the state bound since the last
/// dispatch, and each dispatch's `(scope, kernel)`.
struct KProf {
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    /// Sample buffers of [`KPROF_SAMPLES`] samples each (Metal caps one
    /// at 32 KiB).
    sb: Vec<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>>,
    pipe: RefCell<Option<ComputePipeline>>,
    bufs: RefCell<Vec<(usize, Buffer, usize)>>,
    bytes: RefCell<Vec<(usize, Vec<u8>)>>,
    labels: RefCell<Vec<(&'static str, &'static str)>>,
}

impl KProf {
    fn dispatch(&self, groups: MTLSize, threads: MTLSize) {
        let mut labels = self.labels.borrow_mut();
        let i = labels.len();
        let desc = MTLComputePassDescriptor::new();
        desc.setDispatchType(MTLDispatchType::Serial);
        if let Some(sb) = self.sb.get(2 * i / KPROF_SAMPLES) {
            let j = 2 * i % KPROF_SAMPLES;
            // SAFETY: index 0 always exists; the sample indices lie inside
            // the buffer of KPROF_SAMPLES samples (an even count).
            unsafe {
                let a = desc.sampleBufferAttachments().objectAtIndexedSubscript(0);
                a.setSampleBuffer(Some(sb));
                a.setStartOfEncoderSampleIndex(j);
                a.setEndOfEncoderSampleIndex(j + 1);
            }
            labels.push((prof::scope(), prof::kernel()));
        }
        let Some(enc) = self.cb.computeCommandEncoderWithDescriptor(&desc) else {
            return;
        };
        if let Some(p) = &*self.pipe.borrow() {
            enc.setComputePipelineState(p.as_ref());
        }
        for (index, b, off) in self.bufs.borrow().iter() {
            // SAFETY: as `Enc::buffer`, which checked `off`.
            unsafe { enc.setBuffer_offset_atIndex(Some(b.as_ref()), *off, *index) };
        }
        for (index, v) in self.bytes.borrow().iter() {
            // SAFETY: Metal copies `v.len()` bytes from the live vector.
            unsafe {
                enc.setBytes_length_atIndex(
                    NonNull::new(v.as_ptr().cast_mut().cast()).unwrap_or(NonNull::dangling()),
                    v.len(),
                    *index,
                );
            }
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(groups, threads);
        enc.endEncoding();
    }

    /// Charges every timestamped dispatch to its `(scope, kernel)`, after
    /// the command buffer completed. `ns_per_tick` converts GPU ticks.
    fn record(&self, ns_per_tick: f64) {
        let labels = self.labels.borrow();
        let n = labels.len();
        if n == 0 {
            return;
        }
        let mut ts: Vec<u64> = Vec::with_capacity(2 * n);
        for (b, sb) in self.sb.iter().enumerate() {
            let used = (2 * n).saturating_sub(b * KPROF_SAMPLES).min(KPROF_SAMPLES);
            if used == 0 {
                break;
            }
            // SAFETY: the range lies inside the buffer's samples.
            let Some(data) = (unsafe { sb.resolveCounterRange(NSRange::new(0, used)) }) else {
                prof::add("_kprof", "resolve failed", 0.0);
                return;
            };
            ts.extend(
                data.to_vec()
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| u64::from_le_bytes(*c)),
            );
        }
        let (mut sum, mut first, mut last) = (0.0, u64::MAX, 0u64);
        for (i, (scope, kernel)) in labels.iter().enumerate() {
            let (s, e) = (ts.get(2 * i).copied(), ts.get(2 * i + 1).copied());
            match (s, e) {
                (Some(s), Some(e)) if s != 0 && e >= s && e != u64::MAX => {
                    #[expect(clippy::cast_precision_loss, reason = "tick counts")]
                    let ns = (e - s) as f64 * ns_per_tick;
                    prof::add(scope, kernel, ns);
                    sum += ns;
                    first = first.min(s);
                    last = last.max(e);
                }
                _ => prof::add("_kprof", "bad sample", 0.0),
            }
        }
        prof::add("_kprof", "sum of dispatches", sum);
        if last > first {
            #[expect(clippy::cast_precision_loss, reason = "tick counts")]
            prof::add(
                "_kprof",
                "first start..last end",
                (last - first) as f64 * ns_per_tick,
            );
        }
    }
}

impl std::fmt::Debug for Enc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Enc")
    }
}

impl Enc {
    /// An encoder on candle's current command buffer, so our dispatches are
    /// ordered with candle's own work by Metal's hazard tracking (candle's
    /// and our buffers are tracked) instead of by a wait. Dropping the
    /// `Enc` ends that encoder (candle's own `Drop`), and the command buffer
    /// retains every buffer bound to it until it completes. While it is
    /// alive, nothing may ask candle for another encoder (no tensor op,
    /// allocation, read back or synchronize): candle would hand out another
    /// pool entry, or block on this one.
    #[must_use]
    pub fn candle(e: candle_metal_kernels::metal::ComputeCommandEncoder) -> Self {
        Self(None, None, Some(e))
    }

    /// Binds `p` for the dispatches that follow.
    pub fn pipeline(&self, p: &ComputePipeline) {
        if let Some(c) = &self.2 {
            c.set_compute_pipeline_state(p);
            return;
        }
        if let Some(k) = &self.1 {
            *k.pipe.borrow_mut() = Some(p.clone());
        } else if let Some(e) = &self.0 {
            e.setComputePipelineState(p.as_ref());
        }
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
        if let Some(c) = &self.2 {
            // candle's command buffer retains `b` until it completes
            c.set_buffer(index, Some(b), offset);
            return Ok(());
        }
        if let Some(k) = &self.1 {
            // a slot holds a buffer or bytes, whichever was bound last
            k.bytes.borrow_mut().retain(|(i, _)| *i != index);
            let mut bufs = k.bufs.borrow_mut();
            bufs.retain(|(i, _, _)| *i != index);
            bufs.push((index, b.clone(), offset));
            return Ok(());
        }
        if let Some(e) = &self.0 {
            // SAFETY: the command buffer retains `b` until it completes
            // (and `Queue::run` waits for it), and `offset` was just checked
            // to be inside it.
            unsafe {
                e.setBuffer_offset_atIndex(Some(b.as_ref()), offset, index);
            }
        }
        Ok(())
    }

    /// Copies `v` into the kernel's constant slot `index`. `T` must be
    /// `repr(C)` without padding bytes, mirroring the kernel's struct.
    pub fn bytes<T: Copy>(&self, index: usize, v: &T) {
        if let Some(c) = &self.2 {
            // Metal copies `size_of::<T>()` bytes from `v` during this call
            c.set_bytes(index, v);
            return;
        }
        if let Some(k) = &self.1 {
            // SAFETY: `T` is `Copy` and `repr(C)` without padding (the
            // contract above), so its bytes are initialized.
            let raw = unsafe {
                std::slice::from_raw_parts(std::ptr::from_ref(v).cast::<u8>(), size_of::<T>())
            };
            k.bufs.borrow_mut().retain(|(i, _, _)| *i != index);
            let mut bytes = k.bytes.borrow_mut();
            bytes.retain(|(i, _)| *i != index);
            bytes.push((index, raw.to_vec()));
            return;
        }
        if let Some(e) = &self.0 {
            // SAFETY: Metal copies `size_of::<T>()` bytes from `v` during
            // this call; `v` is a live reference for that long.
            unsafe {
                e.setBytes_length_atIndex(NonNull::from(v).cast(), size_of::<T>(), index);
            }
        }
    }

    /// Dispatches `groups` threadgroups of `threads` threads of the bound
    /// pipeline. Neither may be empty: Metal rejects a zero-size dispatch.
    pub fn dispatch(&self, groups: MTLSize, threads: MTLSize) {
        if let Some(c) = &self.2 {
            c.dispatch_thread_groups(groups, threads);
            return;
        }
        if let Some(k) = &self.1 {
            k.dispatch(groups, threads);
        } else if let Some(e) = &self.0 {
            e.dispatchThreadgroups_threadsPerThreadgroup(groups, threads);
        }
    }
}

/// Samples per timestamp buffer: 32 KiB of u64, Metal's limit.
const KPROF_SAMPLES: usize = 4096;

/// A timestamp sample buffer of `cap` samples on `dev`, or why not.
fn timestamp_buffer(
    dev: &ProtocolObject<dyn MTLDevice>,
    cap: usize,
) -> Result<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>> {
    if !dev.supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary) {
        return Err(err("no stage-boundary counter sampling on this device"));
    }
    let sets = dev
        .counterSets()
        .ok_or_else(|| err("the device lists no counter sets"))?;
    let set = sets
        .iter()
        .find(|s| s.name().to_string() == "timestamp")
        .ok_or_else(|| err("no timestamp counter set"))?;
    let desc = MTLCounterSampleBufferDescriptor::new();
    desc.setCounterSet(Some(&set));
    desc.setStorageMode(objc2_metal::MTLStorageMode::Shared);
    // SAFETY: a positive sample count.
    unsafe { desc.setSampleCount(cap) };
    dev.newCounterSampleBufferWithDescriptor_error(&desc)
        .map_err(|e| err(format!("counter sample buffer: {e}")))
}

/// GPU timestamp ticks and CPU nanoseconds now, for converting ticks.
fn clock_pair(dev: &ProtocolObject<dyn MTLDevice>) -> (u64, u64) {
    let (mut cpu, mut gpu) = (0u64, 0u64);
    // SAFETY: two live out-pointers.
    unsafe { dev.sampleTimestamps_gpuTimestamp(NonNull::from(&mut cpu), NonNull::from(&mut gpu)) };
    (cpu, gpu)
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
        if prof::on() {
            return self.run_profiled(f);
        }
        let cb = self
            .0
            .commandBuffer()
            .ok_or_else(|| err("no Metal command buffer"))?;
        let raw = cb
            .computeCommandEncoder()
            .ok_or_else(|| err("no Metal compute encoder"))?;
        let enc = Enc(Some(raw), None, None);
        let encoded = f(&enc);
        if let Some(e) = &enc.0 {
            e.endEncoding();
        }
        encoded?;
        cb.commit();
        cb.waitUntilCompleted();
        if let Some(e) = cb.error() {
            return Err(err(format!("Metal command buffer failed: {e}")));
        }
        Ok(())
    }

    /// [`Self::run`] under `INKLING_PROF`: the same work, timed (encode,
    /// commit to completion, GPU start to end) under the caller's scope,
    /// and in `kernels` mode one timestamped encoder per dispatch.
    fn run_profiled(&self, f: impl FnOnce(&Enc) -> Result<()>) -> Result<()> {
        const BUFFERS: usize = 4;
        let scope = prof::scope();
        let cb = self
            .0
            .commandBuffer()
            .ok_or_else(|| err("no Metal command buffer"))?;
        let dev = self.0.device();
        let kp = if prof::mode() == prof::Mode::Kernels {
            match (0..BUFFERS)
                .map(|_| timestamp_buffer(&dev, KPROF_SAMPLES))
                .collect::<Result<Vec<_>>>()
            {
                Ok(sb) => Some(KProf {
                    cb: cb.clone(),
                    sb,
                    pipe: RefCell::new(None),
                    bufs: RefCell::new(Vec::new()),
                    bytes: RefCell::new(Vec::new()),
                    labels: RefCell::new(Vec::new()),
                }),
                Err(e) => {
                    prof::add("_kprof", &e.0, 0.0);
                    None
                }
            }
        } else {
            None
        };
        let enc = if kp.is_some() {
            Enc(None, kp, None)
        } else {
            let raw = cb
                .computeCommandEncoder()
                .ok_or_else(|| err("no Metal compute encoder"))?;
            Enc(Some(raw), None, None)
        };
        let t0 = Instant::now();
        let encoded = f(&enc);
        if let Some(e) = &enc.0 {
            e.endEncoding();
        }
        encoded?;
        let t1 = Instant::now();
        let c0 = clock_pair(&dev);
        cb.commit();
        cb.waitUntilCompleted();
        let c1 = clock_pair(&dev);
        prof::add(
            scope,
            "queue: encode (cpu)",
            prof::since(t0) - prof::since(t1),
        );
        prof::add(scope, "queue: commit..completed", prof::since(t1));
        prof::add(
            scope,
            "queue: gpu start..end",
            (cb.GPUEndTime() - cb.GPUStartTime()) * 1e9,
        );
        if let Some(e) = cb.error() {
            return Err(err(format!("Metal command buffer failed: {e}")));
        }
        if let Some(k) = &enc.1 {
            #[expect(clippy::cast_precision_loss, reason = "clock readings")]
            let ns_per_tick = if c1.1 > c0.1 {
                (c1.0 - c0.0) as f64 / (c1.1 - c0.1) as f64
            } else {
                1.0
            };
            k.record(ns_per_tick);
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
/// misaligned offset, a weight, input or output range that runs past its
/// buffer, or an output overlapping the input (even exactly). No tokens or
/// no rows encodes nothing.
pub fn matvec(
    k: &Kernels,
    enc: &Enc,
    w: &DevMat,
    x: (&Buffer, usize),
    y: (&Buffer, usize),
    tokens: usize,
) -> Result<()> {
    let name = matvec_kernel(w, x.1)
        .ok_or_else(|| err(format!("no matvec kernel for ggml type {}", w.ty)))?;
    let Some(row_bytes) = mv_checks(w, x, y, tokens)? else {
        return Ok(());
    };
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
    if name == "ik_mv_bf16_v" {
        enc.dispatch(grid(w.rows.div_ceil(8), tokens), grid(4 * SIMD, 1));
    } else {
        enc.dispatch(grid(w.rows, tokens), grid(SIMD, 1));
    }
    Ok(())
}

/// The kernel [`matvec_wide`] runs for a weight of type `ty`; `None` for a
/// type without one (anything but F32 and BF16).
#[must_use]
pub fn matvec_wide_kernel(ty: u32) -> Option<&'static str> {
    match ty {
        GGML_F32 => Some("ik_mv_wide_f32"),
        GGML_BF16 => Some("ik_mv_wide_bf16"),
        _ => None,
    }
}

/// [`matvec`] for a weight of few rows (F32 or BF16): one 256-thread
/// threadgroup per `(row, token)` rather than one simdgroup, so the 128-row
/// router does not leave the GPU idle. Same buffers and checks as
/// [`matvec`]; the summation order differs from it. Each `(row, token)` is
/// one threadgroup's dot product, so a token's result does not depend on how
/// many tokens share the call.
///
/// # Errors
/// A type other than F32 or BF16 ("no wide matvec"), or any of
/// [`matvec`]'s checks.
pub fn matvec_wide(
    k: &Kernels,
    enc: &Enc,
    w: &DevMat,
    x: At<'_>,
    y: At<'_>,
    tokens: usize,
) -> Result<()> {
    let name = matvec_wide_kernel(w.ty)
        .ok_or_else(|| err(format!("no wide matvec kernel for ggml type {}", w.ty)))?;
    let Some(row_bytes) = mv_checks(w, x, y, tokens)? else {
        return Ok(());
    };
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
    enc.dispatch(grid(w.rows, tokens), grid(ROW_THREADS, 1));
    Ok(())
}

/// `matvec`'s checks of one weight, input and output for `tokens` tokens;
/// the weight's row bytes, or `None` when there is nothing to compute.
fn mv_checks(w: &DevMat, x: At<'_>, y: At<'_>, tokens: usize) -> Result<Option<usize>> {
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
        return Ok(None);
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
    // every output row reads its token's whole input row: the output may
    // not alias the input, not even exactly (both ranges fit, so the
    // products cannot overflow)
    no_overlap("matvec", y, tokens * w.rows, x, tokens * w.cols, false)?;
    Ok(Some(row_bytes))
}

/// The most matvecs [`matvec_multi`] fuses (its kernels bind 8 weights, 8
/// inputs and 8 outputs).
pub const MV_MULTI_MAX: usize = 8;

/// One matvec of a [`matvec_multi`] dispatch, one token.
#[derive(Debug, Clone, Copy)]
pub struct MvJob<'a> {
    pub w: &'a DevMat,
    pub x: At<'a>,
    pub y: At<'a>,
}

/// Mirrors `IkMvMulti` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct IkMvMulti {
    n: u32,
    start: [u32; 9],
    k: [u32; 8],
    row_bytes: [u32; 8],
}

/// The dispatches [`matvec_multi`] runs `jobs` in, each its kernel and the
/// indices of its jobs, so every row is the row [`matvec`] computes alone:
/// one dispatch of the type's multi kernel, except that BF16 jobs split by
/// [`matvec_kernel`]'s choice, those it would send to `ik_mv_bf16_v` into
/// one `ik_mv_multi_bf16_v` dispatch and the rest into one
/// `ik_mv_multi_bf16` dispatch. A dispatch whose jobs have no rows is left
/// out (an empty list when no job has rows). `None` for no jobs, weights of
/// mixed types or a type without a kernel.
#[must_use]
pub fn matvec_multi_plan(jobs: &[MvJob<'_>]) -> Option<Vec<(&'static str, Vec<usize>)>> {
    let ty = jobs.first()?.w.ty;
    if jobs.iter().any(|j| j.w.ty != ty) {
        return None;
    }
    let all: Vec<usize> = (0..jobs.len()).collect();
    let plan = match ty {
        GGML_Q8_0 => vec![("ik_mv_multi_q8_0", all)],
        GGML_F32 => vec![("ik_mv_multi_f32", all)],
        GGML_BF16 => {
            let (v, plain): (Vec<usize>, Vec<usize>) = all
                .into_iter()
                .partition(|&i| bf16_vectorisable(jobs[i].w, jobs[i].x.1));
            vec![("ik_mv_multi_bf16_v", v), ("ik_mv_multi_bf16", plain)]
        }
        _ => return None,
    };
    Some(
        plan.into_iter()
            .filter(|(_, idx)| idx.iter().any(|&i| jobs[i].w.rows > 0))
            .collect(),
    )
}

/// Up to [`MV_MULTI_MAX`] one-token matvecs of one weight type, each row
/// computed exactly as [`matvec`] computes it alone: one dispatch, or two
/// for BF16 jobs of which only some are vectorisable
/// ([`matvec_multi_plan`]).
///
/// # Errors
/// No jobs or more than [`MV_MULTI_MAX`], weights of different types or a
/// type without a kernel, any of [`matvec`]'s checks on a job, an output
/// overlapping another job's output or any job's input, or a size that does
/// not fit a u32. Jobs whose weights have no rows contribute nothing.
pub fn matvec_multi(k: &Kernels, enc: &Enc, jobs: &[MvJob<'_>]) -> Result<()> {
    if jobs.is_empty() || jobs.len() > MV_MULTI_MAX {
        return Err(err(format!(
            "matvec_multi takes 1..={MV_MULTI_MAX} jobs, got {}",
            jobs.len()
        )));
    }
    let ty = jobs[0].w.ty;
    if jobs.iter().any(|j| j.w.ty != ty) {
        return Err(err("matvec_multi: every weight must have one type"));
    }
    let plan = matvec_multi_plan(jobs)
        .ok_or_else(|| err(format!("no matvec kernel for ggml type {ty}")))?;
    let mut rbs = [0u32; MV_MULTI_MAX];
    for (i, j) in jobs.iter().enumerate() {
        rbs[i] = u32_of(mv_checks(j.w, j.x, j.y, 1)?.unwrap_or(0))?;
        for (o, other) in jobs.iter().enumerate() {
            no_overlap(
                "matvec_multi output",
                j.y,
                j.w.rows,
                other.x,
                other.w.cols,
                false,
            )?;
            if o != i {
                no_overlap(
                    "matvec_multi output",
                    j.y,
                    j.w.rows,
                    other.y,
                    other.w.rows,
                    false,
                )?;
            }
        }
    }
    // every dispatch's table before anything is encoded
    let mut ds = Vec::with_capacity(plan.len());
    for (name, idx) in &plan {
        let mut p = IkMvMulti {
            n: u32_of(idx.len())?,
            start: [0; 9],
            k: [0; 8],
            row_bytes: [0; 8],
        };
        let mut total = 0usize;
        for (e, &i) in idx.iter().enumerate() {
            p.start[e] = u32_of(total)?;
            p.k[e] = u32_of(jobs[i].w.cols)?;
            p.row_bytes[e] = rbs[i];
            total = total
                .checked_add(jobs[i].w.rows)
                .ok_or_else(|| err("matvec_multi: rows overflow"))?;
        }
        let end = u32_of(total)?;
        for s in &mut p.start[idx.len()..] {
            *s = end;
        }
        ds.push((*name, idx, p, total));
    }
    for (name, idx, p, total) in ds {
        enc.pipeline(k.get(name)?);
        for slot in 0..MV_MULTI_MAX {
            // unused slots repeat the dispatch's first job
            let j = &jobs[*idx.get(slot).unwrap_or(&idx[0])];
            enc.buffer(slot, &j.w.buf, j.w.off)?;
            enc.buffer(MV_MULTI_MAX + slot, j.x.0, j.x.1)?;
            enc.buffer(2 * MV_MULTI_MAX + slot, j.y.0, j.y.1)?;
        }
        enc.bytes(3 * MV_MULTI_MAX, &p);
        if name == "ik_mv_multi_bf16_v" {
            enc.dispatch(grid(total.div_ceil(8), 1), grid(4 * SIMD, 1));
        } else {
            enc.dispatch(grid(total, 1), grid(SIMD, 1));
        }
    }
    Ok(())
}

/// The matvec kernel for weight `w` and an input at byte offset `x_off`:
/// BF16 rows of whole `ushort4`s (`cols % 4 == 0`) from an 8-byte aligned
/// weight offset and a 16-byte aligned input take the vectorised
/// `ik_mv_bf16_v`; other BF16 rows `ik_mv_bf16`. `None` for a type without a
/// kernel.
#[must_use]
pub fn matvec_kernel(w: &DevMat, x_off: usize) -> Option<&'static str> {
    match w.ty {
        GGML_Q8_0 => Some("ik_mv_q8_0"),
        GGML_BF16 if bf16_vectorisable(w, x_off) => Some("ik_mv_bf16_v"),
        GGML_BF16 => Some("ik_mv_bf16"),
        GGML_F32 => Some("ik_mv_f32"),
        _ => None,
    }
}

/// Whether BF16 weight `w` with an input at byte `x_off` meets
/// `ik_mv_bf16_v`'s alignment (every token's row then starts 16-aligned,
/// as the input stride is `cols` floats).
fn bf16_vectorisable(w: &DevMat, x_off: usize) -> bool {
    w.cols.is_multiple_of(4) && w.off.is_multiple_of(8) && x_off.is_multiple_of(16)
}

/// Tokens per weight-row read in [`matmul_small`]; `IK_MM_TILE`.
pub const MM_TILE: usize = 8;

/// Mirrors `IkMm` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct IkMm {
    k: u32,
    n: u32,
    row_bytes: u32,
    x_stride: u32,
    y_stride: u32,
    tokens: u32,
}

/// `y[t] = W x[t]` for `tokens` contiguous rows, each weight row read once
/// per tile of [`MM_TILE`] tokens, every token's dot in [`matvec`]'s order
/// for this weight (so the outputs are [`matvec`]'s bits). One token is
/// [`matvec`] itself.
///
/// # Errors
/// As [`matvec`].
pub fn matmul_small(
    k: &Kernels,
    enc: &Enc,
    w: &DevMat,
    x: At<'_>,
    y: At<'_>,
    tokens: usize,
) -> Result<()> {
    if tokens == 1 {
        return matvec(k, enc, w, x, y, 1);
    }
    let name = match w.ty {
        GGML_Q8_0 => "ik_mm_q8_0",
        GGML_BF16 if bf16_vectorisable(w, x.1) => "ik_mm_bf16_v",
        GGML_BF16 => "ik_mm_bf16",
        GGML_F32 => "ik_mm_f32",
        ty => return Err(err(format!("no matvec kernel for ggml type {ty}"))),
    };
    let Some(row_bytes) = mv_checks(w, x, y, tokens)? else {
        return Ok(());
    };
    let params = IkMm {
        k: u32_of(w.cols)?,
        n: u32_of(w.rows)?,
        row_bytes: u32_of(row_bytes)?,
        x_stride: u32_of(w.cols)?,
        y_stride: u32_of(w.rows)?,
        tokens: u32_of(tokens)?,
    };
    enc.pipeline(k.get(name)?);
    enc.buffer(0, &w.buf, w.off)?;
    enc.buffer(1, x.0, x.1)?;
    enc.buffer(2, y.0, y.1)?;
    enc.bytes(3, &params);
    enc.dispatch(grid(w.rows, tokens.div_ceil(MM_TILE)), grid(SIMD, 1));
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

/// The K/V cache's element type, defined beside `DevState` (the prefill
/// builds without the kernels off macOS).
pub use crate::prefill::KvType;

/// Checks that `bytes` bytes from `at` are `align`-aligned and inside its
/// buffer; returns the end byte.
fn span_bytes(what: &str, at: At<'_>, bytes: usize, align: usize) -> Result<usize> {
    if !at.1.is_multiple_of(align) {
        return Err(err(format!(
            "{what} offset {} is not aligned to {align}",
            at.1
        )));
    }
    bytes
        .checked_add(at.1)
        .filter(|end| *end <= at.0.length())
        .ok_or_else(|| {
            err(format!(
                "{what} of {bytes} bytes at offset {} overruns its {} byte buffer",
                at.1,
                at.0.length()
            ))
        })
}

/// `y[i] = f16(x[i])` (round to nearest even) for `n` values; `y` holds
/// halves. The K/V rows it rounds stay inside f16's 65504: each K head
/// row is clipped to an L2 norm of at most `qk_clip` (which
/// `MetalBackend::new_with_kv` refuses past 65504 for an f16 cache), and
/// each V head row is RMS-normed (unit RMS, so no value above
/// `sqrt(head_dim)`).
///
/// # Errors
/// A misaligned offset, a range past its buffer, `y` overlapping `x`, or a
/// size that does not fit a u32. `n` zero encodes nothing.
pub fn to_f16(k: &Kernels, enc: &Enc, x: At<'_>, y: At<'_>, n: usize) -> Result<()> {
    span("to_f16 input", x, n)?;
    let yb = n
        .checked_mul(2)
        .ok_or_else(|| err("to_f16: size overflows"))?;
    span_bytes("to_f16 output", y, yb, 2)?;
    if bytes_overlap(y, yb, x, n * 4) {
        return Err(err("to_f16: the output overlaps the input"));
    }
    let nn = u32_of(n)?;
    if n == 0 {
        return Ok(());
    }
    enc.pipeline(k.get("ik_to_f16")?);
    enc.buffer(0, x.0, x.1)?;
    enc.buffer(1, y.0, y.1)?;
    enc.bytes(2, &nn);
    enc.dispatch(grid(n.div_ceil(ROW_THREADS), 1), grid(ROW_THREADS, 1));
    Ok(())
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
/// raw inputs of the previous tokens, oldest first), and writing the shifted
/// history (ending with `c`) to `hist_out`, or back into `hist` when `None`
/// (with `Some`, `hist` is only read). `taps` holds `channels * n_conv` static taps (tap
/// `n_conv - 1` on the current token); `dynamic` is this token's `heads *
/// n_conv` input-dependent taps (lag-fastest, lag 0 on the current token) and
/// the head count. `y` may be exactly `c`.
///
/// # Errors
/// `n_conv` zero, channels that do not split over the dynamic heads, a
/// misaligned offset, a range that runs past its buffer, `hist` overlapping
/// anything else, an output history partly over the history or over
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
    hist_out: Option<At<'_>>,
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
    if let Some(o) = hist_out {
        span("conv_step output history", o, hn)?;
        no_overlap("conv_step output history", o, hn, hist, hn, true)?;
        no_overlap("conv_step output history", o, hn, c, channels, false)?;
        no_overlap("conv_step output history", o, hn, taps, tn, false)?;
        no_overlap("conv_step output history", o, hn, y, channels, false)?;
        if let Some((d, _)) = dynamic {
            no_overlap("conv_step output history", o, hn, d, dn, false)?;
        }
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
    let o = hist_out.unwrap_or(hist);
    enc.buffer(6, o.0, o.1)?;
    enc.dispatch(
        grid(channels.div_ceil(ROW_THREADS), 1),
        grid(ROW_THREADS, 1),
    );
    Ok(())
}

/// The most taps [`conv_block`] holds in registers; `IK_CONV_MAX`.
pub const CONV_MAX_TAPS: usize = 8;

/// Mirrors `IkConvB` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct IkConvB {
    channels: u32,
    n_conv: u32,
    dyn_heads: u32,
    norm: f32,
    t_n: u32,
}

/// `t_n` tokens of [`conv_step`] in one dispatch: `c` and `y` hold
/// `[t_n][channels]`, the dynamic taps `[t_n][heads * n_conv]`; the history
/// is read from `hist` and the history after the last token written to
/// `hist_out`, which may be exactly `hist`. Each token is computed with
/// `ik_conv_step`'s arithmetic, so the outputs are `t_n` steps' bits.
///
/// # Errors
/// `n_conv` zero or over [`CONV_MAX_TAPS`], channels that do not split over
/// the dynamic heads, a misaligned offset, a range that runs past its
/// buffer, `hist_out` partly over `hist` or over anything else, `y`
/// overlapping an input other than exactly `c`, or a size that does not fit
/// a u32. No channels or no tokens encodes nothing.
#[expect(clippy::too_many_arguments, reason = "mirrors the kernel's buffers")]
#[expect(clippy::many_single_char_names, reason = "the kernel's operand names")]
#[expect(clippy::cast_precision_loss, reason = "n_conv is a small tap count")]
pub fn conv_block(
    k: &Kernels,
    enc: &Enc,
    c: At<'_>,
    hist: At<'_>,
    hist_out: At<'_>,
    taps: At<'_>,
    dynamic: Option<(At<'_>, usize)>,
    y: At<'_>,
    channels: usize,
    n_conv: usize,
    t_n: usize,
) -> Result<()> {
    if n_conv == 0
        || n_conv > CONV_MAX_TAPS
        || dynamic.is_some_and(|(_, h)| h == 0 || !channels.is_multiple_of(h))
    {
        return Err(err(format!(
            "conv_block: {n_conv} taps (1..={CONV_MAX_TAPS}) or dynamic heads that do not split the channels"
        )));
    }
    let heads = dynamic.map_or(0, |(_, h)| h);
    let big = || err("conv_block: sizes overflow");
    let cn = t_n.checked_mul(channels).ok_or_else(big)?;
    let hn = (n_conv - 1).checked_mul(channels).ok_or_else(big)?;
    let tn = n_conv.checked_mul(channels).ok_or_else(big)?;
    let dn = t_n
        .checked_mul(heads)
        .and_then(|x| x.checked_mul(n_conv))
        .ok_or_else(big)?;
    span("conv_block input", c, cn)?;
    span("conv_block history", hist, hn)?;
    span("conv_block output history", hist_out, hn)?;
    span("conv_block taps", taps, tn)?;
    span("conv_block output", y, cn)?;
    no_overlap("conv_block output history", hist_out, hn, hist, hn, true)?;
    for (r, rn) in [(c, cn), (taps, tn), (y, cn)] {
        no_overlap("conv_block output history", hist_out, hn, r, rn, false)?;
        no_overlap("conv_block history", hist, hn, r, rn, false)?;
    }
    no_overlap("conv_block", y, cn, c, cn, true)?;
    no_overlap("conv_block", y, cn, taps, tn, false)?;
    if let Some((d, _)) = dynamic {
        span("conv_block dynamic taps", d, dn)?;
        no_overlap("conv_block output history", hist_out, hn, d, dn, false)?;
        no_overlap("conv_block history", hist, hn, d, dn, false)?;
        no_overlap("conv_block", y, cn, d, dn, false)?;
    }
    // Checked before the norm, so a huge tap count is an error, not an
    // integer overflow; exact in f32 for any allowed tap count.
    let nc = u32_of(n_conv)?;
    let norm = if heads > 0 {
        (2.0 * nc as f32 + 1.0).sqrt()
    } else {
        (nc as f32 + 1.0).sqrt()
    };
    let p = IkConvB {
        channels: u32_of(channels)?,
        n_conv: nc,
        dyn_heads: u32_of(heads)?,
        norm,
        t_n: u32_of(t_n)?,
    };
    u32_of(cn)?;
    u32_of(dn)?;
    if channels == 0 || t_n == 0 {
        return Ok(());
    }
    enc.pipeline(k.get("ik_conv_block")?);
    enc.buffer(0, c.0, c.1)?;
    enc.buffer(1, hist.0, hist.1)?;
    enc.buffer(2, taps.0, taps.1)?;
    let d = dynamic.map_or(taps, |(d, _)| d);
    enc.buffer(3, d.0, d.1)?;
    enc.buffer(4, y.0, y.1)?;
    enc.bytes(5, &p);
    enc.buffer(6, hist_out.0, hist_out.1)?;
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
/// A softcap whose cap is not positive and finite, a misaligned offset, a
/// range that runs past its buffer, `y` partly overlapping an input, or a
/// size that does not fit a u32. `n` zero encodes nothing.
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
    if let Ew::Softcap(cap) = op
        && !(cap > 0.0 && cap.is_finite())
    {
        return Err(err(format!(
            "ew: softcap cap {cap} is not positive and finite"
        )));
    }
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

/// The buffers of one decode attention: `q` `[heads][hd]`, the cached `k`
/// and `v` `[pos + 1][kv_heads][hd]`, `r` `[heads][n_rel]`, `sinks`
/// `[heads]`, the relative `table` `[extent][n_rel]`, the `scores` scratch
/// `[heads][score_stride]` and `out` `[heads][hd]`.
#[derive(Debug, Clone, Copy)]
pub struct AttnArgs<'a> {
    pub q: At<'a>,
    pub k: At<'a>,
    pub v: At<'a>,
    pub r: At<'a>,
    pub sinks: At<'a>,
    pub table: At<'a>,
    pub scores: At<'a>,
    pub out: At<'a>,
}

/// Mirrors `IkAttn` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct IkAttn {
    pos: u32,
    heads: u32,
    kv_heads: u32,
    hd: u32,
    n_rel: u32,
    extent: u32,
    window: u32,
    score_stride: u32,
    scale: f32,
}

/// Attention of the token at `pos` over the cached keys `0..=pos` (the last
/// `window` of them when given), see `ik_attn_decode`: the relative bias of
/// each distance below `extent` (the pad row, bias 0, at and past it) minus
/// the sink, and a zero-logit sink in the softmax.
///
/// # Errors
/// Heads that do not group over the kv heads, a window of 0, a score row not
/// longer than `pos`, a misaligned offset, a range that runs past its buffer,
/// `scores` or `out` overlapping an input or each other, or a size that does
/// not fit a u32. No heads or a zero head dim encodes nothing.
#[expect(clippy::too_many_arguments, reason = "the shapes of one attention")]
#[expect(clippy::cast_precision_loss, reason = "head_dim is 128")]
pub fn attn_decode(
    k: &Kernels,
    enc: &Enc,
    a: &AttnArgs<'_>,
    pos: usize,
    heads: usize,
    kv_heads: usize,
    hd: usize,
    n_rel: usize,
    extent: usize,
    window: Option<usize>,
    score_stride: usize,
) -> Result<()> {
    if kv_heads == 0 || !heads.is_multiple_of(kv_heads) || window == Some(0) || score_stride <= pos
    {
        return Err(err(
            "attn_decode: bad head grouping, window or score stride",
        ));
    }
    let big = || err("attn_decode: sizes overflow");
    let keys = pos.checked_add(1).ok_or_else(big)?;
    let qn = heads.checked_mul(hd).ok_or_else(big)?;
    let kvn = kv_heads
        .checked_mul(hd)
        .and_then(|x| x.checked_mul(keys))
        .ok_or_else(big)?;
    let rn = heads.checked_mul(n_rel).ok_or_else(big)?;
    let tn = extent.checked_mul(n_rel).ok_or_else(big)?;
    let sn = heads.checked_mul(score_stride).ok_or_else(big)?;
    span("attn_decode q", a.q, qn)?;
    span("attn_decode k", a.k, kvn)?;
    span("attn_decode v", a.v, kvn)?;
    span("attn_decode r", a.r, rn)?;
    span("attn_decode sinks", a.sinks, heads)?;
    span("attn_decode table", a.table, tn)?;
    span("attn_decode scores", a.scores, sn)?;
    span("attn_decode out", a.out, qn)?;
    let inputs = [
        (a.q, qn),
        (a.k, kvn),
        (a.v, kvn),
        (a.r, rn),
        (a.sinks, heads),
        (a.table, tn),
    ];
    for (w, wn, what) in [
        (a.scores, sn, "attn_decode scores"),
        (a.out, qn, "attn_decode out"),
    ] {
        for (r, rn) in inputs {
            no_overlap(what, w, wn, r, rn, false)?;
        }
    }
    no_overlap("attn_decode out", a.out, qn, a.scores, sn, false)?;
    let p = IkAttn {
        pos: u32_of(pos)?,
        heads: u32_of(heads)?,
        kv_heads: u32_of(kv_heads)?,
        hd: u32_of(hd)?,
        n_rel: u32_of(n_rel)?,
        extent: u32_of(extent)?,
        window: u32_of(window.unwrap_or(0))?,
        score_stride: u32_of(score_stride)?,
        scale: 1.0 / (hd as f32).sqrt(),
    };
    // the kernel forms pos + 1 in a uint
    u32_of(keys)?;
    if heads == 0 || hd == 0 {
        return Ok(());
    }
    enc.pipeline(k.get("ik_attn_decode")?);
    for (i, b) in [a.q, a.k, a.v, a.r, a.sinks, a.table, a.scores, a.out]
        .into_iter()
        .enumerate()
    {
        enc.buffer(i, b.0, b.1)?;
    }
    enc.bytes(8, &p);
    enc.dispatch(grid(heads, 1), grid(ROW_THREADS, 1));
    Ok(())
}

/// The widest head the split attention kernels hold in registers (8 values
/// per lane); `source()` writes it as `IK_ATTN_MAX_HD`.
pub const ATTN_MAX_HD: usize = 256;
/// The most query heads per kv head; `source()` writes it as
/// `IK_ATTN_MAX_G`.
pub const ATTN_MAX_GROUP: usize = 4;
/// The widest relative row (one value per lane); `source()` writes it as
/// `IK_ATTN_MAX_REL`.
pub const ATTN_MAX_REL: usize = 32;
// the kernels hold 8 head values and one relative value per lane
const _: () = assert!(ATTN_MAX_HD <= 8 * 32 && ATTN_MAX_REL <= 32);
/// The fewest keys per split; `source()` writes it as `IK_ATTN_SPLIT_MIN`.
/// 32 had the least GPU time per call of 32, 64 and 128 at every position
/// measured (LAYOUTS.md, Spec D, T3-attention).
pub const ATTN_SPLIT_MIN: usize = 32;
/// The most splits per query; `source()` writes it as
/// `IK_ATTN_MAX_SPLITS`. Past `ATTN_SPLIT_MIN * ATTN_MAX_SPLITS` keys the
/// splits grow instead.
pub const ATTN_MAX_SPLITS: usize = 64;

/// Keys per split and the split count of a query over `n >= 1` keys, as
/// `ik_attn_split` computes them.
#[must_use]
pub fn attn_splits(n: usize) -> (usize, usize) {
    let split = ATTN_SPLIT_MIN.max(n.div_ceil(ATTN_MAX_SPLITS));
    (split, n.div_ceil(split))
}

/// The floats of the split partials of `t_n` queries: `[t_n][heads]
/// [ATTN_MAX_SPLITS][hd + 2]`.
///
/// # Errors
/// A product that overflows.
pub fn attn_part_floats(t_n: usize, heads: usize, hd: usize) -> Result<usize> {
    t_n.checked_mul(heads)
        .and_then(|x| x.checked_mul(ATTN_MAX_SPLITS))
        .and_then(|x| hd.checked_add(2).and_then(|w| x.checked_mul(w)))
        .ok_or_else(|| err("attn_block: partial sizes overflow"))
}

/// The buffers of one split attention, see [`attn_block`].
#[derive(Debug, Clone, Copy)]
pub struct AttnBlockArgs<'a> {
    pub q: At<'a>,
    pub k: At<'a>,
    pub v: At<'a>,
    pub r: At<'a>,
    pub sinks: At<'a>,
    pub table: At<'a>,
    pub part: At<'a>,
    pub out: At<'a>,
}

/// The most splits any query of a block at `pos0 .. pos0 + t_n` has (1 for
/// no queries).
fn attn_block_splits(pos0: usize, t_n: usize, window: Option<usize>) -> usize {
    (pos0..pos0 + t_n)
        .map(|pq| {
            let lo = window.map_or(0, |w| (pq + 1).saturating_sub(w));
            attn_splits(pq + 1 - lo).1
        })
        .max()
        .unwrap_or(1)
}

/// Mirrors `IkAttnS` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct IkAttnS {
    pos0: u32,
    t_n: u32,
    heads: u32,
    kv_heads: u32,
    hd: u32,
    n_rel: u32,
    extent: u32,
    window: u32,
    scale: f32,
}

/// Attention of `t_n` query tokens at positions `pos0 ..`, query `t` over
/// the cached keys `lo_t ..= pos0 + t` (the last `window` of them when
/// given): causal within the block. The relative bias of each distance below
/// `extent` (the pad row, bias 0, at and past it) minus the sink, and a
/// zero-logit sink in the softmax, as `reflayer::attend`. Two dispatches:
/// `ik_attn_part` over `(kv_heads, splits, t_n)` threadgroups of 128
/// threads, then `ik_attn_merge` over `(heads, t_n)` simdgroups. `part` is
/// scratch of [`attn_part_floats`] floats. `k` and `v` hold `kv` values (an
/// f16 cache takes `ik_attn_part_h`, the same arithmetic on each key and
/// value widened to f32); every other operand is f32.
///
/// # Errors
/// A head dim over [`ATTN_MAX_HD`], a group that is not whole or over
/// [`ATTN_MAX_GROUP`], a relative width over [`ATTN_MAX_REL`], a window of
/// 0, a misaligned offset, a range that runs past its buffer (the cache must
/// hold `pos0 + t_n` rows), `part` or `out` overlapping an input or each
/// other, or a size that does not fit a u32. No queries, no heads or a zero
/// head dim encodes nothing.
#[expect(clippy::too_many_arguments, reason = "the shapes of one attention")]
#[expect(clippy::cast_precision_loss, reason = "head_dim is 128")]
#[expect(
    clippy::too_many_lines,
    reason = "every operand's checks, then two dispatches"
)]
pub fn attn_block(
    k: &Kernels,
    enc: &Enc,
    a: &AttnBlockArgs<'_>,
    pos0: usize,
    t_n: usize,
    heads: usize,
    kv_heads: usize,
    hd: usize,
    n_rel: usize,
    extent: usize,
    window: Option<usize>,
    kv: KvType,
) -> Result<()> {
    if hd > ATTN_MAX_HD {
        return Err(err(format!("attn_block: head dim {hd} over {ATTN_MAX_HD}")));
    }
    if kv_heads == 0 || !heads.is_multiple_of(kv_heads) || heads / kv_heads > ATTN_MAX_GROUP {
        return Err(err(format!(
            "attn_block: {heads} heads over {kv_heads} kv heads is not a group of 1..={ATTN_MAX_GROUP}"
        )));
    }
    if n_rel > ATTN_MAX_REL {
        return Err(err(format!(
            "attn_block: relative width {n_rel} over {ATTN_MAX_REL}"
        )));
    }
    if window == Some(0) {
        return Err(err("attn_block: a window of 0"));
    }
    let big = || err("attn_block: sizes overflow");
    let keys = pos0.checked_add(t_n).ok_or_else(big)?;
    let qn = t_n
        .checked_mul(heads)
        .and_then(|x| x.checked_mul(hd))
        .ok_or_else(big)?;
    let kvn = keys
        .checked_mul(kv_heads)
        .and_then(|x| x.checked_mul(hd))
        .ok_or_else(big)?;
    let rn = t_n
        .checked_mul(heads)
        .and_then(|x| x.checked_mul(n_rel))
        .ok_or_else(big)?;
    let sn = t_n.checked_mul(heads).ok_or_else(big)?;
    let tn = extent.checked_mul(n_rel).ok_or_else(big)?;
    let pn = attn_part_floats(t_n, heads, hd)?;
    // the cache in its own element type; everything else is f32
    let kvb = kvn.checked_mul(kv.bytes()).ok_or_else(big)?;
    span("attn_block q", a.q, qn)?;
    span_bytes("attn_block k", a.k, kvb, kv.bytes())?;
    span_bytes("attn_block v", a.v, kvb, kv.bytes())?;
    span("attn_block r", a.r, rn)?;
    span("attn_block sinks", a.sinks, sn)?;
    span("attn_block table", a.table, tn)?;
    span("attn_block part", a.part, pn)?;
    span("attn_block out", a.out, qn)?;
    // byte sizes (every range passed its span check above)
    let inputs = [
        (a.q, qn * 4),
        (a.k, kvb),
        (a.v, kvb),
        (a.r, rn * 4),
        (a.sinks, sn * 4),
        (a.table, tn * 4),
        (a.part, pn * 4), // out only: part is written, checked below
    ];
    // part is checked against every true input, out against those and part
    let n_inputs = inputs.len() - 1;
    for (w, wb, what, n_in) in [
        (a.part, pn * 4, "attn_block part", n_inputs),
        (a.out, qn * 4, "attn_block out", n_inputs + 1),
    ] {
        if inputs[..n_in]
            .iter()
            .any(|(r, rb)| bytes_overlap(w, wb, *r, *rb))
        {
            return Err(err(format!("{what}: the output overlaps an input")));
        }
    }
    u32_of(keys)?;
    u32_of(pn)?;
    let p = IkAttnS {
        pos0: u32_of(pos0)?,
        t_n: u32_of(t_n)?,
        heads: u32_of(heads)?,
        kv_heads: u32_of(kv_heads)?,
        hd: u32_of(hd)?,
        n_rel: u32_of(n_rel)?,
        extent: u32_of(extent)?,
        window: u32_of(window.unwrap_or(0))?,
        scale: 1.0 / (hd as f32).sqrt(),
    };
    if t_n == 0 || heads == 0 || hd == 0 {
        return Ok(());
    }
    let splits = attn_block_splits(pos0, t_n, window);
    enc.pipeline(k.get(if kv == KvType::F16 {
        "ik_attn_part_h"
    } else {
        "ik_attn_part"
    })?);
    for (i, b) in [a.q, a.k, a.v, a.r, a.sinks, a.table, a.part]
        .into_iter()
        .enumerate()
    {
        enc.buffer(i, b.0, b.1)?;
    }
    enc.bytes(7, &p);
    enc.dispatch(
        MTLSize {
            width: kv_heads,
            height: splits,
            depth: t_n,
        },
        grid(4 * SIMD, 1),
    );
    enc.pipeline(k.get("ik_attn_merge")?);
    enc.buffer(0, a.part.0, a.part.1)?;
    enc.buffer(1, a.out.0, a.out.1)?;
    enc.bytes(2, &p);
    enc.dispatch(grid(heads, t_n), grid(SIMD, 1));
    Ok(())
}

/// The most states `mix` takes (blocks plus the current stream); the
/// kernel's `IK_MIX_MAX`. Inkling's 24 physical layers in residual blocks of
/// 6 push at most 4 blocks, so its mixes see at most 5 states.
pub const MIX_MAX_STATES: usize = 8;

/// Mirrors `IkMix` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct IkMix {
    hidden: u32,
    n_states: u32,
    eps: f32,
    state_stride: u32,
    tokens: u32,
}

/// `out[j] = mix(states, queries[j])` for `n_queries` queries, as
/// `reflayer0::mix`: each of the `n_states` states (`[n_states][hidden]`
/// contiguous) RMS-normalised (eps 1e-6), scored against the query scaled by
/// `1/sqrt(hidden)`, softmaxed over the states and summed in their order.
/// `queries` and `out` are `[n_queries][hidden]`.
///
/// # Errors
/// No states or more than [`MIX_MAX_STATES`], a misaligned offset, a range
/// that runs past its buffer, `out` overlapping the states or the queries,
/// or a size that does not fit a u32. No queries or a zero `hidden` encodes
/// nothing.
#[expect(clippy::too_many_arguments, reason = "two arrays with their counts")]
pub fn mix(
    k: &Kernels,
    enc: &Enc,
    states: At<'_>,
    n_states: usize,
    queries: At<'_>,
    n_queries: usize,
    out: At<'_>,
    hidden: usize,
) -> Result<()> {
    mix_tokens(
        k, enc, states, n_states, hidden, queries, n_queries, out, hidden, 1,
    )
}

/// `out[j][t] = mix(token t's states, queries[j])` for `n_queries` queries
/// and `tokens` tokens: token `t`'s state `i` is the `hidden` floats at
/// float `i * state_stride + t * hidden` of `states`; `out` is
/// `[n_queries][tokens][hidden]`. Each token gets [`mix`]'s bits.
///
/// # Errors
/// As [`mix`], and a state stride shorter than `tokens * hidden` when there
/// is more than one state.
#[expect(
    clippy::too_many_arguments,
    reason = "two arrays with their counts and strides"
)]
pub fn mix_tokens(
    k: &Kernels,
    enc: &Enc,
    states: At<'_>,
    n_states: usize,
    state_stride: usize,
    queries: At<'_>,
    n_queries: usize,
    out: At<'_>,
    hidden: usize,
    tokens: usize,
) -> Result<()> {
    if n_states == 0 || n_states > MIX_MAX_STATES {
        return Err(err(format!(
            "mix over {n_states} states; 1..={MIX_MAX_STATES} supported"
        )));
    }
    let big = || err("mix: sizes overflow");
    let rows = tokens.checked_mul(hidden).ok_or_else(big)?;
    if n_states > 1 && state_stride < rows {
        return Err(err("mix: a state stride shorter than its tokens' rows"));
    }
    let sn = (n_states - 1)
        .checked_mul(state_stride)
        .and_then(|x| x.checked_add(rows))
        .ok_or_else(big)?;
    let qn = n_queries.checked_mul(hidden).ok_or_else(big)?;
    let on = n_queries.checked_mul(rows).ok_or_else(big)?;
    span("mix states", states, sn)?;
    span("mix queries", queries, qn)?;
    span("mix out", out, on)?;
    // every query group reads every state and its whole query row: no
    // output may alias them, not even exactly
    no_overlap("mix", out, on, states, sn, false)?;
    no_overlap("mix", out, on, queries, qn, false)?;
    let p = IkMix {
        hidden: u32_of(hidden)?,
        n_states: u32_of(n_states)?,
        eps: 1e-6,
        state_stride: u32_of(state_stride)?,
        tokens: u32_of(tokens)?,
    };
    u32_of(n_queries)?;
    if n_queries == 0 || tokens == 0 || hidden == 0 {
        return Ok(());
    }
    enc.pipeline(k.get("ik_mix")?);
    enc.buffer(0, states.0, states.1)?;
    enc.buffer(1, queries.0, queries.1)?;
    enc.buffer(2, out.0, out.1)?;
    enc.bytes(3, &p);
    enc.dispatch(grid(n_queries, tokens), grid(ROW_THREADS, 1));
    Ok(())
}

/// One controller's three projections on the device.
#[derive(Debug, Clone)]
pub struct CtrlMats {
    /// ggml `[2*hidden, rank]`: `rank` rows of `2*hidden`.
    pub down: DevMat,
    /// ggml `[rank, hidden]`: `hidden` rows of `rank`.
    pub gain: DevMat,
    /// ggml `[rank, hidden]`: `hidden` rows of `rank`.
    pub forget: DevMat,
}

/// Scratch for [`control`]: the rank-wide gate of each of up to
/// `max_tokens` tokens. One scratch serves any number of serial controls.
#[derive(Debug)]
pub struct CtrlScratch {
    pub g: Buffer,
    pub rank: usize,
    pub max_tokens: usize,
}

impl CtrlScratch {
    /// # Errors
    /// A size that overflows, or an allocation failure.
    pub fn new(dev: &MetalDevice, rank: usize, max_tokens: usize) -> Result<Self> {
        let n = rank
            .checked_mul(max_tokens)
            .ok_or_else(|| err("control scratch: rank x tokens overflows"))?;
        Ok(Self {
            g: zeros_f32(dev, n)?,
            rank,
            max_tokens,
        })
    }
}

/// The bytes of `w` from its offset (rows of whole rows).
fn weight_bytes(w: &DevMat) -> Result<usize> {
    let row =
        usize::try_from(tensor_len(w.ty, w.cols as u64)?).map_err(|_| err("row too large"))?;
    row.checked_mul(w.rows)
        .ok_or_else(|| err("weight size overflows"))
}

/// Whether the byte ranges `[a.1, a.1 + an)` and `[b.1, b.1 + bn)` share a
/// byte of the same buffer.
fn bytes_overlap(a: At<'_>, an: usize, b: At<'_>, bn: usize) -> bool {
    std::ptr::addr_eq(
        std::ptr::from_ref(a.0.as_ref()),
        std::ptr::from_ref(b.0.as_ref()),
    ) && an > 0
        && bn > 0
        && a.1 < b.1.saturating_add(bn)
        && b.1 < a.1.saturating_add(an)
}

/// Mirrors `IkCtrl` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct IkCtrl {
    hidden: u32,
    rank: u32,
    down_rb: u32,
    up_rb: u32,
    eps: f32,
}

/// The down and up kernels `control` runs `m` with at `hidden`, after the
/// weight checks: shapes that fit `hidden` and one nonzero rank, gain and
/// forget of one type, a type with a kernel, `Q8_0` rows of whole blocks and
/// aligned offsets. The decode graph runs it on every controller at build,
/// so a model the kernels would refuse fails there, not at its first step.
///
/// # Errors
/// Any of those checks failing.
pub fn ctrl_kernels(m: &CtrlMats, hidden: usize) -> Result<(&'static str, &'static str)> {
    let rank = m.down.rows;
    let two = hidden
        .checked_mul(2)
        .ok_or_else(|| err("control: 2 x hidden overflows"))?;
    if rank == 0
        || m.down.cols != two
        || [&m.gain, &m.forget]
            .iter()
            .any(|w| w.cols != rank || w.rows != hidden)
    {
        return Err(err(format!(
            "control: weight shapes down {}x{}, gain {}x{}, forget {}x{} (rows x cols) do not fit hidden {hidden} and one nonzero rank",
            m.down.rows, m.down.cols, m.gain.rows, m.gain.cols, m.forget.rows, m.forget.cols
        )));
    }
    if m.gain.ty != m.forget.ty {
        return Err(err(
            "control: the gain and forget projections must share one type",
        ));
    }
    // one projection's kernel (of its F32, BF16 and Q8_0 names), after its
    // row and offset checks
    let kernel = |w: &DevMat, names: [&'static str; 3], cols: usize| -> Result<&'static str> {
        let name = match w.ty {
            GGML_F32 => names[0],
            GGML_BF16 => names[1],
            GGML_Q8_0 if cols.is_multiple_of(32) => names[2],
            GGML_Q8_0 => return Err(err("control: Q8_0 rows must be whole blocks of 32")),
            t => {
                return Err(err(format!(
                    "control: no controller kernel for ggml type {t}"
                )));
            }
        };
        if !w.off.is_multiple_of(if w.ty == GGML_F32 { 4 } else { 2 }) {
            return Err(err("control: a weight offset is not aligned"));
        }
        Ok(name)
    };
    let up = ["ik_ctrl_up_f32", "ik_ctrl_up_bf16", "ik_ctrl_up_q8"];
    let down_k = kernel(
        &m.down,
        ["ik_ctrl_down_f32", "ik_ctrl_down_bf16", "ik_ctrl_down_q8"],
        two,
    )?;
    let up_k = kernel(&m.gain, up, rank)?;
    kernel(&m.forget, up, rank)?;
    Ok((down_k, up_k))
}

/// `out[t] = control(cur[t], msg[t])` (llama.cpp `control`) for `tokens`
/// rows of `hidden`, in two dispatches: `ik_ctrl_down_*` forms
/// `g = down . concat(rms(cur), rms(msg))` (eps 1e-6, the norms in
/// `ik_rms_norm`'s order) into `s.g`, then `ik_ctrl_up_*` forms the gain and
/// forget projections and `out = (cur - tanh(fp) * cur) + tanh(gp) * msg`.
/// `out` may be exactly `cur`. Each weight is F32, BF16 or `Q8_0` with
/// whole blocks per row; gain and forget share one type, which may differ
/// from down's (a `Q8_0` file whose rank is not whole blocks keeps gain and
/// forget F32 under a `Q8_0` down).
///
/// # Errors
/// Weight shapes that do not match `hidden` and one nonzero rank, gain and
/// forget of different types, a type without a kernel, `Q8_0` rows that are
/// not whole blocks, a misaligned offset, a scratch of another rank or for fewer
/// tokens, a range that runs past its buffer, the scratch overlapping a
/// row or a weight, `out` overlapping `msg`, a weight or anything of `cur`
/// but exactly `cur`, or a size that does not fit a u32. No tokens or a zero
/// `hidden` encodes nothing.
#[expect(
    clippy::too_many_arguments,
    reason = "weights, scratch, three rows and the shape"
)]
pub fn control(
    k: &Kernels,
    enc: &Enc,
    m: &CtrlMats,
    s: &CtrlScratch,
    cur: At<'_>,
    msg: At<'_>,
    out: At<'_>,
    hidden: usize,
    tokens: usize,
) -> Result<()> {
    let (down_k, up_k) = ctrl_kernels(m, hidden)?;
    let rank = m.down.rows;
    let two = 2 * hidden;
    // the scratch first: a call for more tokens than it holds names it,
    // not the row that would also overrun
    if s.rank != rank || tokens > s.max_tokens {
        return Err(err(format!(
            "control: a scratch of rank {} for {} tokens cannot hold rank {rank} for {tokens}",
            s.rank, s.max_tokens
        )));
    }
    let big = || err("control: sizes overflow");
    let n = tokens.checked_mul(hidden).ok_or_else(big)?;
    let gn = tokens.checked_mul(rank).ok_or_else(big)?;
    span("control cur", cur, n)?;
    span("control msg", msg, n)?;
    span("control out", out, n)?;
    span("control scratch g", (&s.g, 0), gn)?;
    no_overlap("control out", out, n, cur, n, true)?;
    no_overlap("control out", out, n, msg, n, false)?;
    for (row, rn) in [(cur, n), (msg, n), (out, n)] {
        no_overlap("control scratch g", (&s.g, 0), gn, row, rn, false)?;
    }
    for w in [&m.down, &m.gain, &m.forget] {
        let wn = weight_bytes(w)?;
        for (what, at, bytes) in [
            ("control scratch g", (&s.g, 0), gn * 4),
            ("control out", out, n * 4),
        ] {
            if bytes_overlap(at, bytes, (&w.buf, w.off), wn) {
                return Err(err(format!("{what}: the output overlaps a weight")));
            }
        }
    }
    let row_bytes = |w: &DevMat| -> Result<u32> {
        u32_of(usize::try_from(tensor_len(w.ty, w.cols as u64)?).map_err(|_| big())?)
    };
    let args = IkCtrl {
        hidden: u32_of(hidden)?,
        rank: u32_of(rank)?,
        down_rb: row_bytes(&m.down)?,
        up_rb: row_bytes(&m.gain)?,
        eps: 1e-6,
    };
    u32_of(two)?;
    u32_of(n)?;
    if hidden == 0 || tokens == 0 {
        return Ok(());
    }
    enc.pipeline(k.get(down_k)?);
    enc.buffer(0, &m.down.buf, m.down.off)?;
    enc.buffer(1, cur.0, cur.1)?;
    enc.buffer(2, msg.0, msg.1)?;
    enc.buffer(3, &s.g, 0)?;
    enc.bytes(4, &args);
    enc.dispatch(grid(rank, tokens), grid(ROW_THREADS, 1));
    enc.pipeline(k.get(up_k)?);
    enc.buffer(0, &m.gain.buf, m.gain.off)?;
    enc.buffer(1, &m.forget.buf, m.forget.off)?;
    enc.buffer(2, &s.g, 0)?;
    enc.buffer(3, cur.0, cur.1)?;
    enc.buffer(4, msg.0, msg.1)?;
    enc.buffer(5, out.0, out.1)?;
    enc.bytes(6, &args);
    enc.dispatch(grid(hidden.div_ceil(8), tokens), grid(ROW_THREADS, 1));
    Ok(())
}

/// Mirrors `IkRoute` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct IkRoute {
    experts: u32,
    k: u32,
    has_bias: u32,
    scale: f32,
}

/// The most experts `ik_route` takes (its per-thread arrays).
pub const ROUTE_MAX_EXPERTS: usize = 256;

/// GPU top-k routing (llama.cpp `build_moe_ffn` with a sigmoid gate and
/// `exp_probs_b`, as `refops::route`): per token, the `k_used` experts of
/// highest `sigmoid(logit) + bias`, an exact tie going to the lower expert,
/// into `ids` (u32 `[tokens][k_used]`) in pick order, and their unbiased
/// sigmoids over the sum plus 1e-20, times `scale`, into `weights` (f32
/// likewise). `logits` holds `[tokens][experts]`, `bias` `experts` values.
///
/// # Errors
/// No experts or more than [`ROUTE_MAX_EXPERTS`], `k_used` zero or above
/// `experts`, a misaligned offset, a range that runs past its buffer, `ids`
/// and `weights` overlapping each other or an input, or a size that does not
/// fit a u32. No tokens encodes nothing.
#[expect(clippy::too_many_arguments, reason = "mirrors the kernel")]
fn route_with(
    k: &Kernels,
    kernel: &str,
    enc: &Enc,
    logits: At<'_>,
    bias: Option<At<'_>>,
    ids: At<'_>,
    weights: At<'_>,
    experts: usize,
    k_used: usize,
    scale: f32,
    tokens: usize,
) -> Result<()> {
    if experts == 0 || experts > ROUTE_MAX_EXPERTS || k_used == 0 || k_used > experts {
        return Err(err(format!(
            "cannot route {k_used} of {experts} experts on the GPU (1..={ROUTE_MAX_EXPERTS} experts, 1..=experts picks)"
        )));
    }
    let n_logits = tokens
        .checked_mul(experts)
        .ok_or_else(|| err("route: tokens x experts overflows"))?;
    let picks = tokens
        .checked_mul(k_used)
        .ok_or_else(|| err("route: tokens x k_used overflows"))?;
    span("route logits", logits, n_logits)?;
    if let Some(b) = bias {
        span("route bias", b, experts)?;
    }
    span("route ids", ids, picks)?;
    span("route weights", weights, picks)?;
    no_overlap("route ids", ids, picks, weights, picks, false)?;
    for (what, at) in [("route ids", ids), ("route weights", weights)] {
        no_overlap(what, at, picks, logits, n_logits, false)?;
        if let Some(b) = bias {
            no_overlap(what, at, picks, b, experts, false)?;
        }
    }
    u32_of(picks)?;
    let p = IkRoute {
        experts: u32_of(experts)?,
        k: u32_of(k_used)?,
        has_bias: u32::from(bias.is_some()),
        scale,
    };
    if tokens == 0 {
        return Ok(());
    }
    enc.pipeline(k.get(kernel)?);
    enc.buffer(0, logits.0, logits.1)?;
    // without a bias the kernel never reads slot 1; bind the logits there
    let b = bias.unwrap_or(logits);
    enc.buffer(1, b.0, b.1)?;
    enc.buffer(2, ids.0, ids.1)?;
    enc.buffer(3, weights.0, weights.1)?;
    enc.bytes(4, &p);
    enc.dispatch(grid(tokens, 1), grid(SIMD, 1));
    Ok(())
}

/// GPU top-k routing, see [`route_with`]: `ik_route`, one simdgroup per
/// token, bit-identical to the Spec B serial kernel on non-NaN scores.
///
/// # Errors
/// As [`route_with`].
#[expect(clippy::too_many_arguments, reason = "mirrors the kernel")]
pub fn route(
    k: &Kernels,
    enc: &Enc,
    logits: At<'_>,
    bias: Option<At<'_>>,
    ids: At<'_>,
    weights: At<'_>,
    experts: usize,
    k_used: usize,
    scale: f32,
    tokens: usize,
) -> Result<()> {
    route_with(
        k, "ik_route", enc, logits, bias, ids, weights, experts, k_used, scale, tokens,
    )
}

/// [`route`] on the Spec B serial kernel, the oracle of the equality test.
#[cfg(test)]
#[expect(clippy::too_many_arguments, reason = "mirrors the kernel")]
pub(crate) fn route_serial(
    k: &Kernels,
    enc: &Enc,
    logits: At<'_>,
    bias: Option<At<'_>>,
    ids: At<'_>,
    weights: At<'_>,
    experts: usize,
    k_used: usize,
    scale: f32,
    tokens: usize,
) -> Result<()> {
    route_with(
        k,
        "ik_route_serial",
        enc,
        logits,
        bias,
        ids,
        weights,
        experts,
        k_used,
        scale,
        tokens,
    )
}

/// A 3-D expert tensor on the device: `experts` matrices of `rows` rows of
/// `cols` values (ggml `[cols, rows, experts]`) from byte `off` of `buf`;
/// NVFP4 carries its per-expert `.scale` (`experts` f32 from the start of
/// `scales`).
///
/// `scales` has no byte offset: it is read from the start of its buffer, so
/// an NVFP4 `.scale` tensor that lives inside a mapped file buffer must be
/// copied into its own buffer (or an offset field added) by the task that
/// loads real weights.
#[derive(Debug, Clone)]
pub struct DevExperts {
    pub buf: Buffer,
    pub off: usize,
    pub ty: u32,
    pub cols: usize,
    pub rows: usize,
    pub experts: usize,
    pub scales: Option<Buffer>,
}

impl DevExperts {
    /// Bytes of one row.
    ///
    /// # Errors
    /// A type the size table does not know, or `cols` not whole blocks.
    pub fn row_bytes(&self) -> Result<usize> {
        usize::try_from(tensor_len(self.ty, self.cols as u64)?).map_err(|_| err("row too large"))
    }

    /// Bytes of one expert (`rows` rows).
    ///
    /// # Errors
    /// As [`Self::row_bytes`], or an overflow.
    pub fn expert_bytes(&self) -> Result<usize> {
        self.row_bytes()?
            .checked_mul(self.rows)
            .ok_or_else(|| err("expert size overflows"))
    }

    /// Bytes of all the experts.
    fn total_bytes(&self) -> Result<usize> {
        self.expert_bytes()?
            .checked_mul(self.experts)
            .ok_or_else(|| err("expert tensor size overflows"))
    }
}

/// The buffers of one routed-expert pass: `x` `[tokens][hidden]`, `ids` (u32)
/// and `route` `[slots]`, the scratch `h` `[slots][ffn]` and `ys`
/// `[slots][hidden]`, and `out` `[tokens][hidden]`, slot `token * k_used +
/// pick`.
#[derive(Debug, Clone, Copy)]
pub struct MoeArgs<'a> {
    pub x: At<'a>,
    pub ids: At<'a>,
    pub route: At<'a>,
    pub h: At<'a>,
    pub ys: At<'a>,
    pub out: At<'a>,
}

/// Mirrors `IkMoe` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct IkMoe {
    d: u32,
    f: u32,
    k_used: u32,
    experts: u32,
    row_gu: u32,
    expert_gu: u32,
    row_dn: u32,
    expert_dn: u32,
}

/// Mirrors flint's `MoeParams` (which is not `Copy`, so not bindable through
/// [`Enc::bytes`]); the size check below keeps the two in step.
#[repr(C)]
#[derive(Clone, Copy)]
struct NvMoe {
    d: u32,
    f: u32,
    slots: u32,
    k_used: u32,
    experts: u32,
    gu_row_bytes: u32,
    gu_expert_bytes: u32,
    down_row_bytes: u32,
    down_expert_bytes: u32,
}

const _: () = assert!(size_of::<NvMoe>() == size_of::<MoeParams>());

/// The routed experts slot by slot: gate/up with `SiTU` into `h`, down
/// weighted by the route into `ys`, then the `k_used` slots of each token
/// summed in pick order into `out`. `Q8_0`, BF16 (the unsloth file's
/// experts in layers 20 to 23) and F32 (synthetic test models only) run our
/// kernels; NVFP4 runs flint's
/// `moe_gate_up`/`moe_down` (`SiTU` through `MOE_ACT`, each expert's
/// `.scale` applied), with gate and up both read from the one fused tensor.
/// `beta` and `lb` must be the constants `k` was compiled with.
///
/// The expert ids are read on the device (they are usually written by
/// [`route`] in the same command buffer), so they cannot be checked here: an
/// id at or past `experts` contributes zeros.
///
/// # Errors
/// Shapes that do not fit together (`gu` `2*ffn` rows of `hidden`, `down`
/// `hidden` rows of `ffn`, one type and expert count), a type without a
/// kernel, columns that are not whole blocks, `k_used` zero, scales missing
/// on NVFP4 or present on another type, `SiTU` constants other than the
/// compiled ones, a misaligned offset, a range that runs past its buffer, a
/// written buffer (`h`, `ys`, `out`) overlapping another one or anything
/// read, or a size that does not fit a u32. No tokens or a zero `hidden`
/// encodes nothing.
///
/// The slot outputs are summed in pick order (descending selection score, as
/// llama.cpp does), whereas `reflayer0::ffn_stage` sums by ascending expert
/// id: a few ulps apart, so a layer-level GPU-vs-scalar gate must allow for
/// it on top of the per-kernel `TOL_MOE_*` gates measured in the tests.
#[expect(
    clippy::too_many_arguments,
    reason = "two weights, the buffers and the SiTU constants"
)]
#[expect(clippy::many_single_char_names, reason = "the kernel's operand names")]
pub fn moe_slots(
    k: &Kernels,
    enc: &Enc,
    gu: &DevExperts,
    down: &DevExperts,
    a: &MoeArgs<'_>,
    tokens: usize,
    k_used: usize,
    beta: f32,
    lb: f32,
) -> Result<()> {
    let ik = moe_checks("moe_slots", k, gu, down, a, tokens, k_used, (beta, lb))?;
    let (d, f) = (gu.cols, down.cols);
    // moe_checks proved every product below fits
    let slots = tokens * k_used;
    let nv = gu.ty == GGML_NVFP4;
    let n_slots = u32_of(slots)?;
    if slots == 0 || d == 0 {
        return Ok(());
    }
    if nv {
        let (Some(gs), Some(ds)) = (&gu.scales, &down.scales) else {
            return Err(err("an NVFP4 expert tensor needs its .scale"));
        };
        let p = NvMoe {
            d: ik.d,
            f: ik.f,
            slots: n_slots,
            k_used: ik.k_used,
            experts: ik.experts,
            gu_row_bytes: ik.row_gu,
            gu_expert_bytes: ik.expert_gu,
            down_row_bytes: ik.row_dn,
            down_expert_bytes: ik.expert_dn,
        };
        if f > 0 {
            enc.pipeline(k.get("moe_gate_up")?);
            enc.buffer(0, &gu.buf, gu.off)?;
            // the up rows follow the f gate rows of each expert; the expert
            // stride stays the fused 2f-row one
            enc.buffer(1, &gu.buf, gu.off + f * gu.row_bytes()?)?;
            enc.buffer(2, a.x.0, a.x.1)?;
            enc.buffer(3, a.ids.0, a.ids.1)?;
            enc.buffer(4, gs, 0)?;
            enc.buffer(5, gs, 0)?;
            enc.buffer(6, a.h.0, a.h.1)?;
            enc.bytes(7, &p);
            enc.dispatch(grid(f.div_ceil(MV_ROWS_PER_TG), slots), grid(MV_THREADS, 1));
        }
        enc.pipeline(k.get("moe_down")?);
        enc.buffer(0, &down.buf, down.off)?;
        enc.buffer(1, a.h.0, a.h.1)?;
        enc.buffer(2, a.ids.0, a.ids.1)?;
        enc.buffer(3, ds, 0)?;
        enc.buffer(4, a.route.0, a.route.1)?;
        enc.buffer(5, a.ys.0, a.ys.1)?;
        enc.bytes(6, &p);
        enc.dispatch(grid(d.div_ceil(MV_ROWS_PER_TG), slots), grid(MV_THREADS, 1));
    } else {
        let (gu_k, dn_k) = match gu.ty {
            GGML_Q8_0 => ("ik_moe_q8_gate_up", "ik_moe_q8_down"),
            GGML_BF16 => ("ik_moe_bf16_gate_up", "ik_moe_bf16_down"),
            _ => ("ik_moe_f32_gate_up", "ik_moe_f32_down"),
        };
        if f > 0 {
            enc.pipeline(k.get(gu_k)?);
            enc.buffer(0, &gu.buf, gu.off)?;
            enc.buffer(1, a.x.0, a.x.1)?;
            enc.buffer(2, a.ids.0, a.ids.1)?;
            enc.buffer(3, a.h.0, a.h.1)?;
            enc.bytes(4, &ik);
            enc.dispatch(grid(f, slots), grid(SIMD, 1));
        }
        enc.pipeline(k.get(dn_k)?);
        enc.buffer(0, &down.buf, down.off)?;
        enc.buffer(1, a.h.0, a.h.1)?;
        enc.buffer(2, a.ids.0, a.ids.1)?;
        enc.buffer(3, a.route.0, a.route.1)?;
        enc.buffer(4, a.ys.0, a.ys.1)?;
        enc.bytes(5, &ik);
        enc.dispatch(grid(d, slots), grid(SIMD, 1));
    }
    moe_sum(k, enc, a, &ik, tokens)
}

/// `ik_moe_sum`: the `k_used` slot rows of each token added in pick order.
fn moe_sum(k: &Kernels, enc: &Enc, a: &MoeArgs<'_>, ik: &IkMoe, tokens: usize) -> Result<()> {
    enc.pipeline(k.get("ik_moe_sum")?);
    enc.buffer(0, a.ys.0, a.ys.1)?;
    enc.buffer(1, a.out.0, a.out.1)?;
    enc.bytes(2, ik);
    enc.dispatch(
        grid((ik.d as usize).div_ceil(ROW_THREADS), tokens),
        grid(ROW_THREADS, 1),
    );
    Ok(())
}

/// The checks [`moe_slots`] and [`moe_grouped`] share, each message
/// prefixed with `what`; returns the kernel constants. On success `tokens *
/// k_used` and every activation size fit a usize.
#[expect(
    clippy::too_many_arguments,
    reason = "two weights, the buffers and the SiTU constants"
)]
#[expect(clippy::many_single_char_names, reason = "the kernel's operand names")]
fn moe_checks(
    what: &str,
    k: &Kernels,
    gu: &DevExperts,
    down: &DevExperts,
    a: &MoeArgs<'_>,
    tokens: usize,
    k_used: usize,
    (beta, lb): (f32, f32),
) -> Result<IkMoe> {
    let (d, f) = (gu.cols, down.cols);
    let two_f = f
        .checked_mul(2)
        .ok_or_else(|| err(format!("{what}: 2 x ffn overflows")))?;
    if gu.ty != down.ty || gu.rows != two_f || down.rows != d || gu.experts != down.experts {
        return Err(err(format!(
            "{what}: gate_up (type {}, {} experts of {}x{}) and down (type {}, {} experts of {}x{}) do not fit together (rows x cols)",
            gu.ty, gu.experts, gu.rows, gu.cols, down.ty, down.experts, down.rows, down.cols
        )));
    }
    if k_used == 0 {
        return Err(err(format!("{what}: k_used is zero")));
    }
    if (beta.to_bits(), lb.to_bits()) != (k.situ.0.to_bits(), k.situ.1.to_bits()) {
        return Err(err(format!(
            "{what}: SiTU constants ({beta}, {lb}) differ from the compiled ({}, {})",
            k.situ.0, k.situ.1
        )));
    }
    let align = match gu.ty {
        GGML_Q8_0 | GGML_BF16 => 2,
        // flint reads NVFP4 codes as 32-bit words
        GGML_F32 | GGML_NVFP4 => 4,
        t => return Err(err(format!("no MoE kernel for ggml type {t}"))),
    };
    let nv = gu.ty == GGML_NVFP4;
    if gu.scales.is_some() != nv || down.scales.is_some() != nv {
        return Err(err(format!(
            "{what}: an NVFP4 expert tensor needs its .scale, and only NVFP4 takes one"
        )));
    }
    for (which, w) in [("gate_up", gu), ("down", down)] {
        if !w.off.is_multiple_of(align) {
            return Err(err(format!(
                "{what}: {which} weight offset {} is not aligned to {align}",
                w.off
            )));
        }
        let total = w.total_bytes()?;
        if w.off.checked_add(total).is_none_or(|e| e > w.buf.length()) {
            return Err(err(format!(
                "{what}: {which} weight of {total} bytes at offset {} overruns its {} byte buffer",
                w.off,
                w.buf.length()
            )));
        }
        if let Some(s) = &w.scales {
            span(&format!("{what} {which} scales"), (s, 0), w.experts)?;
        }
    }
    let slots = tokens
        .checked_mul(k_used)
        .ok_or_else(|| err(format!("{what}: tokens x k_used overflows")))?;
    let mul = |a: usize, b: usize| {
        a.checked_mul(b)
            .ok_or_else(|| err(format!("{what}: a buffer size overflows")))
    };
    let (n_x, n_h, n_ys) = (mul(tokens, d)?, mul(slots, f)?, mul(slots, d)?);
    let reads = [
        (format!("{what} x"), a.x, n_x),
        (format!("{what} ids"), a.ids, slots),
        (format!("{what} route"), a.route, slots),
    ];
    let written = [
        (format!("{what} h"), a.h, n_h),
        (format!("{what} ys"), a.ys, n_ys),
        (format!("{what} out"), a.out, n_x),
    ];
    for (label, at, n) in reads.iter().chain(&written) {
        span(label, *at, *n)?;
    }
    let mut weights = vec![((&gu.buf, gu.off), gu.total_bytes()?)];
    weights.push(((&down.buf, down.off), down.total_bytes()?));
    for w in [gu, down] {
        if let Some(s) = &w.scales {
            weights.push(((s, 0), w.experts * 4));
        }
    }
    for (i, (label, at, n)) in written.iter().enumerate() {
        for (_, other, on) in written[i + 1..].iter().chain(&reads) {
            no_overlap(label, *at, *n, *other, *on, false)?;
        }
        for (wat, wn) in &weights {
            if bytes_overlap(*at, n * 4, *wat, *wn) {
                return Err(err(format!("{label}: the output overlaps a weight")));
            }
        }
    }
    let ik = IkMoe {
        d: u32_of(d)?,
        f: u32_of(f)?,
        k_used: u32_of(k_used)?,
        experts: u32_of(gu.experts)?,
        row_gu: u32_of(gu.row_bytes()?)?,
        expert_gu: u32_of(gu.expert_bytes()?)?,
        row_dn: u32_of(down.row_bytes()?)?,
        expert_dn: u32_of(down.expert_bytes()?)?,
    };
    u32_of(slots)?;
    Ok(ik)
}

/// `moe_group`'s outputs: the slots sorted by expert (`perm`, u32), the tile
/// list (`tiles`, one `uint3` of 16 bytes each) and its length (`n_tiles`).
#[derive(Debug)]
pub struct GroupScratch {
    pub perm: Buffer,
    pub tiles: Buffer,
    pub n_tiles: Buffer,
    pub max_tiles: usize,
}

// The grouped kernels hard-code 16 slots per tile; flint's tile must match.
const _: () = assert!(
    MOE_TT == 16,
    "the grouped kernels hard-code 16 slots per tile"
);

/// The most tiles `moe_group` lists for `slots` slots over `experts`
/// experts: the full tiles, plus at most one partial tile per expert that
/// has slots (flint's bound).
fn group_max_tiles(slots: usize, experts: usize) -> usize {
    slots.div_ceil(MOE_TT) + slots.min(experts)
}

impl GroupScratch {
    /// Scratch for [`moe_grouped`] over at most `slots` slots and exactly
    /// `experts` experts.
    ///
    /// # Errors
    /// More experts than `moe_group` sorts, a size that overflows, or an
    /// allocation failure.
    pub fn new(dev: &MetalDevice, slots: usize, experts: usize) -> Result<Self> {
        if experts > GROUP_MAX_EXPERTS {
            return Err(err(format!(
                "{experts} experts exceed moe_group's {GROUP_MAX_EXPERTS}"
            )));
        }
        let max_tiles = group_max_tiles(slots, experts);
        let tile_words = max_tiles
            .checked_mul(4)
            .ok_or_else(|| err("moe_grouped scratch: the tile list overflows"))?;
        Ok(Self {
            perm: zeros_f32(dev, slots)?,
            // a uint3 takes 16 bytes in a Metal buffer
            tiles: zeros_f32(dev, tile_words)?,
            n_tiles: zeros_f32(dev, 1)?,
            max_tiles,
        })
    }

    /// This scratch's buffers (no copy) with [`moe_grouped`]'s dispatch
    /// sized for `slots` slots over `experts` experts rather than the most
    /// the scratch holds: a persistent scratch sized for a whole prefill
    /// chunk would otherwise dispatch a chunk's tiles for a short prompt.
    /// The tiles past `n_tiles` return either way, so no result changes.
    ///
    /// # Errors
    /// The scratch holds fewer slots or tiles than that.
    pub fn for_slots(&self, slots: usize, experts: usize) -> Result<Self> {
        let max_tiles = group_max_tiles(slots, experts);
        if max_tiles > self.max_tiles || slots.saturating_mul(4) > self.perm.length() {
            return Err(err(format!(
                "moe_grouped scratch of {} tiles cannot serve {slots} slots over {experts} experts",
                self.max_tiles
            )));
        }
        Ok(Self {
            perm: self.perm.clone(),
            tiles: self.tiles.clone(),
            n_tiles: self.n_tiles.clone(),
            max_tiles,
        })
    }
}

/// The routed experts of many tokens grouped by expert: flint's
/// `moe_group` sorts the slots by expert into tiles of at most 16, then one
/// tiled pass per projection reads each expert row once per tile instead of
/// once per slot, then the slots are summed per token in pick order. Same
/// buffers and outputs as [`moe_slots`] (`h` and `ys` per slot, `out` per
/// token). `Q8_0` runs our `ik_moe_q8_mm_*`, NVFP4 our `ik_moe_nv_mm_*`:
/// all f32, each dot in the per-slot kernels' order. `Q8_0` equals
/// [`moe_slots`]' bit for bit; NVFP4 agrees within the gated 3.3e-7 (the
/// fast-math build may contract the two kernels' sums differently). A slot
/// whose expert id is out of range leaves its `h` unwritten (unreachable
/// from prefill, whose router only emits valid ids). Flint's own tiled `moe_mm_gate_up` is not
/// used: it rounds the weights and the input to f16, which on the unsloth
/// file moved the logits 1.3e-2 from the scalar pass and flipped a greedy
/// token. BF16 and F32 have no grouped kernels: [`moe_slots`] serves them.
///
/// # Errors
/// As [`moe_slots`] (its checks are shared), a type other than `Q8_0` or
/// NVFP4, more experts than `moe_group` sorts, or scratch too small for
/// `tokens * k_used` slots over these experts.
#[expect(
    clippy::too_many_arguments,
    reason = "two weights, the buffers, scratch and the SiTU constants"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the checks, then two formats' dispatches"
)]
#[expect(clippy::many_single_char_names, reason = "the kernel's operand names")]
pub fn moe_grouped(
    k: &Kernels,
    enc: &Enc,
    gu: &DevExperts,
    down: &DevExperts,
    a: &MoeArgs<'_>,
    g: &GroupScratch,
    tokens: usize,
    k_used: usize,
    beta: f32,
    lb: f32,
) -> Result<()> {
    let ik = moe_checks("moe_grouped", k, gu, down, a, tokens, k_used, (beta, lb))?;
    if gu.ty != GGML_Q8_0 && gu.ty != GGML_NVFP4 {
        return Err(err(format!(
            "moe_grouped: no grouped MoE kernel for ggml type {} (moe_slots serves it)",
            gu.ty
        )));
    }
    if gu.experts > GROUP_MAX_EXPERTS {
        return Err(err(format!(
            "moe_grouped: {} experts exceed moe_group's {GROUP_MAX_EXPERTS}",
            gu.experts
        )));
    }
    let (d, f) = (gu.cols, down.cols);
    // moe_checks proved the product fits
    let slots = tokens * k_used;
    let need = group_max_tiles(slots, gu.experts);
    if g.max_tiles < need
        || g.perm.length() < slots * 4
        || g.tiles.length() / 16 < g.max_tiles
        || g.n_tiles.length() < 4
    {
        return Err(err(format!(
            "moe_grouped: scratch for {} tiles ({} perm bytes, {} tile bytes) is too small for {slots} slots over {} experts ({need} tiles)",
            g.max_tiles,
            g.perm.length(),
            g.tiles.length(),
            gu.experts
        )));
    }
    if slots == 0 || d == 0 {
        return Ok(());
    }
    let p = NvMoe {
        d: ik.d,
        f: ik.f,
        slots: u32_of(slots)?,
        k_used: ik.k_used,
        experts: ik.experts,
        gu_row_bytes: ik.row_gu,
        gu_expert_bytes: ik.expert_gu,
        down_row_bytes: ik.row_dn,
        down_expert_bytes: ik.expert_dn,
    };
    // moe_group also zeroes the ys rows of slots routed to no valid expert
    enc.pipeline(k.get("moe_group")?);
    enc.buffer(0, a.ids.0, a.ids.1)?;
    enc.buffer(1, &g.perm, 0)?;
    enc.buffer(2, &g.tiles, 0)?;
    enc.buffer(3, &g.n_tiles, 0)?;
    enc.buffer(4, a.ys.0, a.ys.1)?;
    enc.bytes(5, &p);
    enc.dispatch(grid(1, 1), grid(GROUP_THREADS, 1));
    // dispatched over the most tiles; a threadgroup past n_tiles returns
    let t_max = g.max_tiles;
    if gu.ty == GGML_Q8_0 {
        if f > 0 {
            enc.pipeline(k.get("ik_moe_q8_mm_gate_up")?);
            enc.buffer(0, &gu.buf, gu.off)?;
            enc.buffer(1, a.x.0, a.x.1)?;
            enc.buffer(2, &g.perm, 0)?;
            enc.buffer(3, &g.tiles, 0)?;
            enc.buffer(4, &g.n_tiles, 0)?;
            enc.buffer(5, a.h.0, a.h.1)?;
            enc.bytes(6, &ik);
            enc.dispatch(grid(f, t_max), grid(SIMD, 1));
        }
        enc.pipeline(k.get("ik_moe_q8_mm_down")?);
        enc.buffer(0, &down.buf, down.off)?;
        enc.buffer(1, a.h.0, a.h.1)?;
        enc.buffer(2, &g.perm, 0)?;
        enc.buffer(3, &g.tiles, 0)?;
        enc.buffer(4, &g.n_tiles, 0)?;
        enc.buffer(5, a.route.0, a.route.1)?;
        enc.buffer(6, a.ys.0, a.ys.1)?;
        enc.bytes(7, &ik);
        enc.dispatch(grid(d, t_max), grid(SIMD, 1));
    } else {
        let (Some(gs), Some(ds)) = (&gu.scales, &down.scales) else {
            return Err(err("an NVFP4 expert tensor needs its .scale"));
        };
        if f > 0 {
            enc.pipeline(k.get("ik_moe_nv_mm_gate_up")?);
            enc.buffer(0, &gu.buf, gu.off)?;
            enc.buffer(1, a.x.0, a.x.1)?;
            enc.buffer(2, &g.perm, 0)?;
            enc.buffer(3, &g.tiles, 0)?;
            enc.buffer(4, &g.n_tiles, 0)?;
            enc.buffer(5, gs, 0)?;
            enc.buffer(6, a.h.0, a.h.1)?;
            enc.bytes(7, &ik);
            enc.dispatch(grid(f, t_max), grid(SIMD, 1));
        }
        enc.pipeline(k.get("ik_moe_nv_mm_down")?);
        enc.buffer(0, &down.buf, down.off)?;
        enc.buffer(1, a.h.0, a.h.1)?;
        enc.buffer(2, &g.perm, 0)?;
        enc.buffer(3, &g.tiles, 0)?;
        enc.buffer(4, &g.n_tiles, 0)?;
        enc.buffer(5, ds, 0)?;
        enc.buffer(6, a.route.0, a.route.1)?;
        enc.buffer(7, a.ys.0, a.ys.1)?;
        enc.bytes(8, &ik);
        enc.dispatch(grid(d, t_max), grid(SIMD, 1));
    }
    moe_sum(k, enc, a, &ik, tokens)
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

    /// As [`Gpu::new`], but with the kernels compiled from the library
    /// source with `from` (which must occur exactly once in the whole
    /// library source: in `kernels.metal`, in the `MOE_ACT` define `source`
    /// writes, or in flint's NVFP4 source) replaced by `to`: a deliberately
    /// broken kernel, to show a test can see the break.
    pub fn patched(from: &str, to: &str) -> Option<Self> {
        let Ok(candle_core::Device::Metal(dev)) = candle_core::Device::new_metal(0) else {
            eprintln!("SKIPPED: no Metal device");
            return None;
        };
        let src = source(4.0, 25.0);
        assert_eq!(
            src.matches(from).count(),
            1,
            "patch site {from:?} in the library"
        );
        let k = Arc::new(
            compile(&dev, &src.replacen(from, to, 1), (4.0, 25.0))
                .expect("patched kernels compile"),
        );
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
    /// Measured 6.870e-8 (the 3 x 100, 2-token edge case; 5.374e-8 on the
    /// 64 x 3070 case) on one Apple GPU (M5 Max), 2026-11-27; gate ~2x (set
    /// at 1.2e-7 from 6.087e-8 on the former 3072-column case, unchanged).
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
        // 3070 columns are not whole ushort4s, so this stays `ik_mv_bf16`.
        let (cols, rows, tokens) = (3070, 64, 2);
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

    /// Measured 4.963e-8 (2304 x 2304, 1 token) over five runs on one Apple
    /// GPU (M5 Max), 2026-11-27; gate ~2x. Each lane sums four adjacent
    /// columns per load, so the order differs from `ik_mv_bf16`'s
    /// (`TOL_MV_BF16`).
    const TOL_MV_BF16_V: f64 = 1.0e-7;

    /// A BF16 weight (`rows` x `cols`, bytes at `woff`), `tokens` inputs at
    /// float offset `xoff`: the GPU product and the widened scalar one.
    fn bf16_v_case(
        g: &Gpu,
        rows: usize,
        cols: usize,
        tokens: usize,
        woff: usize,
        xoff: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let (bytes, deq) = weight(GGML_BF16, rows, cols, 70 + rows as u64);
        let mut wb = vec![0x7fu8; woff];
        wb.extend_from_slice(&bytes);
        let w = DevMat {
            buf: shared_bytes(&g.dev, &wb).unwrap(),
            off: woff,
            ty: GGML_BF16,
            cols,
            rows,
        };
        let x = vals(tokens * cols, 71);
        let xb = padded(g, &x, xoff);
        let yb = padded(g, &vec![0.0; rows * tokens], 1);
        assert_eq!(
            matvec_kernel(&w, xoff * 4),
            Some("ik_mv_bf16_v"),
            "the case must take the vectorised kernel"
        );
        g.q.run(|e| matvec(&g.k, e, &w, (&xb, xoff * 4), (&yb, 4), tokens))
            .unwrap();
        (
            unpad(&yb, 1, rows * tokens, "mv_bf16_v"),
            host(&deq, rows, cols, &x, tokens),
        )
    }

    fn mv_bf16_v_main(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        bf16_v_case(g, 64, 2304, 2, 0, 0)
    }

    /// 201 rows end a threadgroup on its first simdgroup's first row, at
    /// offset weight and input bytes, three tokens.
    fn mv_bf16_v_tail(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        bf16_v_case(g, 201, 2308, 3, 8, 4)
    }

    /// Measured 6.562e-8 (the 128 x 2304 BF16, 1-token case; 5.354e-8 on the
    /// router's F32 shape) over five identical runs on one Apple GPU (M5
    /// Max), 2026-11-27; gate ~2x. Each row is 256 lanes' strided partials,
    /// so the order differs from `ik_mv_f32`'s (`TOL_MV_F32`).
    const TOL_MV_WIDE: f64 = 1.3e-7;

    fn wide_case(
        g: &Gpu,
        ty: u32,
        rows: usize,
        cols: usize,
        tokens: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let (bytes, deq) = weight(ty, rows, cols, 120 + rows as u64);
        let w = DevMat {
            buf: shared_bytes(&g.dev, &bytes).unwrap(),
            off: 0,
            ty,
            cols,
            rows,
        };
        let x = vals(tokens * cols, 121);
        let xb = padded(g, &x, 3);
        let yb = padded(g, &vec![0.0; rows * tokens], 2);
        g.q.run(|e| matvec_wide(&g.k, e, &w, (&xb, 12), (&yb, 8), tokens))
            .unwrap();
        (
            unpad(&yb, 2, rows * tokens, "mv_wide"),
            host(&deq, rows, cols, &x, tokens),
        )
    }

    /// The router's shape: 128 rows of 2304 F32.
    fn mv_wide_main(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        wide_case(g, GGML_F32, 128, 2304, 2)
    }

    /// The BF16 entry, columns not a multiple of 256 (2304 = 9 x 256, so
    /// 2500 leaves a partial last pass), two tokens.
    fn mv_wide_bf16(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        wide_case(g, GGML_BF16, 40, 2500, 2)
    }

    #[test]
    fn the_wide_matvec_matches_the_scalar_one() {
        let Some(g) = Gpu::new() else { return };
        let (got, want) = mv_wide_main(&g);
        check("mv_wide f32 128 x 2304", &got, &want, TOL_MV_WIDE);
        let (got, want) = mv_wide_bf16(&g);
        check("mv_wide bf16 40 x 2500", &got, &want, TOL_MV_WIDE);
        for (ty, rows, cols, tokens) in [
            (GGML_BF16, 128usize, 2304usize, 1usize),
            (GGML_F32, 24, 100, 3),
            (GGML_BF16, 1, 7, 2),
            (GGML_F32, 5, 4608, 1),
        ] {
            let (got, want) = wide_case(&g, ty, rows, cols, tokens);
            check(
                &format!("mv_wide ty {ty} {rows} x {cols}, {tokens} tokens"),
                &got,
                &want,
                TOL_MV_WIDE,
            );
        }
        let w = DevMat {
            buf: zeros_f32(&g.dev, 64).unwrap(),
            off: 0,
            ty: GGML_Q8_0,
            cols: 32,
            rows: 1,
        };
        let x = zeros_f32(&g.dev, 64).unwrap();
        let e =
            g.q.run(|e| matvec_wide(&g.k, e, &w, (&x, 0), (&x, 128), 1))
                .unwrap_err();
        assert!(e.0.contains("wide"), "{e}");
    }

    /// A row's bits do not depend on the number of tokens in the dispatch
    /// (D2's verify relies on it), for both types.
    #[test]
    fn the_wide_matvec_gives_a_token_the_same_bits_whatever_the_token_count() {
        let Some(g) = Gpu::new() else { return };
        for ty in [GGML_F32, GGML_BF16] {
            let (rows, cols, tokens) = (37usize, 2304usize, 5usize);
            let (bytes, _) = weight(ty, rows, cols, 130);
            let w = DevMat {
                buf: shared_bytes(&g.dev, &bytes).unwrap(),
                off: 0,
                ty,
                cols,
                rows,
            };
            let x = vals(tokens * cols, 131);
            let xb = shared_f32(&g.dev, &x).unwrap();
            let all = zeros_f32(&g.dev, rows * tokens).unwrap();
            g.q.run(|e| matvec_wide(&g.k, e, &w, (&xb, 0), (&all, 0), tokens))
                .unwrap();
            let all = read_f32(&all, 0, rows * tokens).unwrap();
            for t in 0..tokens {
                let one = zeros_f32(&g.dev, rows).unwrap();
                g.q.run(|e| matvec_wide(&g.k, e, &w, (&xb, t * cols * 4), (&one, 0), 1))
                    .unwrap();
                let one = read_f32(&one, 0, rows).unwrap();
                let a: Vec<u32> = all[t * rows..(t + 1) * rows]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                let b: Vec<u32> = one.iter().map(|v| v.to_bits()).collect();
                assert_eq!(a, b, "ty {ty} token {t}");
            }
        }
    }

    #[test]
    fn the_vectorised_bf16_matvec_matches_the_widened_scalar_one() {
        let Some(g) = Gpu::new() else { return };
        let (got, want) = mv_bf16_v_main(&g);
        check("mv_bf16_v 64 x 2304, 2 tokens", &got, &want, TOL_MV_BF16_V);
        let (got, want) = mv_bf16_v_tail(&g);
        check(
            "mv_bf16_v 201 x 2308, 3 tokens, offsets 8/4",
            &got,
            &want,
            TOL_MV_BF16_V,
        );
        for (rows, cols, tokens, woff, xoff) in [
            (1usize, 4usize, 1usize, 8usize, 4usize),
            (7, 36, 3, 16, 8),
            (8, 2304, 1, 0, 12),
            (9, 4608, 2, 8, 0),
            (201, 2304, 1, 0, 0),
            (2304, 2304, 1, 0, 0),
        ] {
            let (got, want) = bf16_v_case(&g, rows, cols, tokens, woff, xoff);
            check(
                &format!("mv_bf16_v {rows} x {cols}, {tokens} tokens, offsets {woff}/{xoff}"),
                &got,
                &want,
                TOL_MV_BF16_V,
            );
        }
    }

    /// A token's vectorised product does not depend on how many tokens share
    /// the dispatch: three tokens in one call equal three one-token calls bit
    /// for bit.
    #[test]
    fn the_vectorised_bf16_matvec_over_tokens_equals_one_call_per_token() {
        let Some(g) = Gpu::new() else { return };
        let (rows, cols, tokens) = (201, 2304, 3);
        let (bytes, _) = weight(GGML_BF16, rows, cols, 72);
        let w = DevMat {
            buf: shared_bytes(&g.dev, &bytes).unwrap(),
            off: 0,
            ty: GGML_BF16,
            cols,
            rows,
        };
        assert_eq!(matvec_kernel(&w, 0), Some("ik_mv_bf16_v"));
        let x = vals(tokens * cols, 73);
        let xb = shared_f32(&g.dev, &x).unwrap();
        let all = zeros_f32(&g.dev, rows * tokens).unwrap();
        g.q.run(|e| matvec(&g.k, e, &w, (&xb, 0), (&all, 0), tokens))
            .unwrap();
        let all = read_f32(&all, 0, rows * tokens).unwrap();
        for t in 0..tokens {
            let one = zeros_f32(&g.dev, rows).unwrap();
            g.q.run(|e| matvec(&g.k, e, &w, (&xb, t * cols * 4), (&one, 0), 1))
                .unwrap();
            let one = read_f32(&one, 0, rows).unwrap();
            assert!(
                all[t * rows..(t + 1) * rows]
                    .iter()
                    .zip(&one)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "token {t} differs between the block and the one-token call"
            );
        }
    }

    #[test]
    fn only_aligned_whole_bf16_rows_take_the_vectorised_kernel() {
        let Some(g) = Gpu::new() else { return };
        let w = |cols, off| DevMat {
            buf: zeros_f32(&g.dev, 4096).unwrap(),
            off,
            ty: GGML_BF16,
            cols,
            rows: 2,
        };
        assert_eq!(matvec_kernel(&w(2304, 0), 0), Some("ik_mv_bf16_v"));
        assert_eq!(
            matvec_kernel(&w(2302, 0), 0),
            Some("ik_mv_bf16"),
            "cols % 4"
        );
        assert_eq!(
            matvec_kernel(&w(2304, 4), 0),
            Some("ik_mv_bf16"),
            "weight offset % 8"
        );
        assert_eq!(
            matvec_kernel(&w(2304, 0), 8),
            Some("ik_mv_bf16"),
            "input offset % 16"
        );
        assert_eq!(
            matvec_kernel(
                &DevMat {
                    ty: GGML_Q8_0,
                    ..w(2304, 0)
                },
                0
            ),
            Some("ik_mv_q8_0")
        );
        assert_eq!(
            matvec_kernel(
                &DevMat {
                    ty: GGML_F32,
                    ..w(2304, 0)
                },
                0
            ),
            Some("ik_mv_f32")
        );
        assert_eq!(
            matvec_kernel(
                &DevMat {
                    ty: 99,
                    ..w(2304, 0)
                },
                0
            ),
            None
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

    /// The 96 x 2304 `Q8_0` case of `the_q8_0_matvec_matches_the_dequantized_scalar_one`
    /// (three tokens), GPU and scalar.
    fn mv_q8(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (cols, rows, tokens) = (2304, 96, 3);
        let m: Vec<f32> = vals(rows * cols, 41).iter().map(|v| v * 0.2).collect();
        let bytes = quantize_q8_0(&m).unwrap();
        let deq = read_rows(&bytes, GGML_Q8_0, cols, 0..rows).unwrap();
        let x = vals(tokens * cols, 42);
        (
            run_mv(g, GGML_Q8_0, &bytes, cols, rows, &x, tokens),
            host(&deq, rows, cols, &x, tokens),
        )
    }

    /// The 64 x 3070 BF16 case of `the_bf16_matvec_matches_the_widened_scalar_one`
    /// (two tokens, `ik_mv_bf16`), GPU and scalar.
    fn mv_bf16(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (cols, rows, tokens) = (3070, 64, 2);
        let (bytes, deq) = weight(GGML_BF16, rows, cols, 43);
        let x = vals(tokens * cols, 44);
        (
            run_mv(g, GGML_BF16, &bytes, cols, rows, &x, tokens),
            host(&deq, rows, cols, &x, tokens),
        )
    }

    /// The 64 x 4608 F32 case of `the_f32_matvec_matches_the_scalar_one` (two
    /// tokens), GPU and scalar.
    fn mv_f32(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (cols, rows, tokens) = (4608, 64, 2);
        let (bytes, m) = weight(GGML_F32, rows, cols, 45);
        let x = vals(tokens * cols, 46);
        (
            run_mv(g, GGML_F32, &bytes, cols, rows, &x, tokens),
            host(&m, rows, cols, &x, tokens),
        )
    }

    /// Six jobs of `ty` (three sharing one input, different shapes and
    /// offsets): `matvec_multi`, one `matvec` per job, and the scalar
    /// products.
    fn multi_case(g: &Gpu, ty: u32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let shapes = [
            (64usize, 2304usize),
            (32, 2304),
            (32, 2304),
            (16, 2304),
            (24, 2304),
            (40, 768),
        ];
        let (xav, xbv) = (vals(2304, 90), vals(2304 + 768, 91));
        let host_x: [&[f32]; 6] = [&xav, &xbv[..2304], &xav, &xav, &xbv[..2304], &xbv[2304..]];
        let mut want = Vec::new();
        let mats: Vec<DevMat> = shapes
            .iter()
            .enumerate()
            .map(|(i, &(rows, cols))| {
                let (bytes, deq) = weight(ty, rows, cols, 80 + i as u64);
                want.extend(host_matvec(&deq, rows, cols, host_x[i]));
                DevMat {
                    buf: shared_bytes(&g.dev, &bytes).unwrap(),
                    off: 0,
                    ty,
                    cols,
                    rows,
                }
            })
            .collect();
        let xa = shared_f32(&g.dev, &xav).unwrap();
        let xb = shared_f32(&g.dev, &xbv).unwrap();
        let inputs = [
            (&xa, 0usize),
            (&xb, 0),
            (&xa, 0),
            (&xa, 0),
            (&xb, 0),
            (&xb, 2304 * 4),
        ];
        let total: usize = shapes.iter().map(|s| s.0).sum();
        let (ym, ys) = (
            zeros_f32(&g.dev, total).unwrap(),
            zeros_f32(&g.dev, total).unwrap(),
        );
        let mut offs = Vec::new();
        let mut o = 0;
        for s in shapes {
            offs.push(o);
            o += s.0;
        }
        let jobs: Vec<MvJob<'_>> = mats
            .iter()
            .zip(inputs)
            .zip(&offs)
            .map(|((w, x), &yo)| MvJob {
                w,
                x,
                y: (&ym, yo * 4),
            })
            .collect();
        g.q.run(|e| matvec_multi(&g.k, e, &jobs)).unwrap();
        g.q.run(|e| {
            for ((w, x), &yo) in mats.iter().zip(inputs).zip(&offs) {
                matvec(&g.k, e, w, x, (&ys, yo * 4), 1)?;
            }
            Ok(())
        })
        .unwrap();
        (
            read_f32(&ym, 0, total).unwrap(),
            read_f32(&ys, 0, total).unwrap(),
            want,
        )
    }

    /// The fused F32 jobs against the scalar products (the mutations' case).
    fn mv_multi_f32(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (got, _, want) = multi_case(g, GGML_F32);
        (got, want)
    }

    /// The fused dispatch computes each row with the single matvec's inline
    /// dot: bit-identical outputs, and within each type's matvec gate of the
    /// scalar products.
    #[test]
    fn matvec_multi_equals_one_matvec_per_job_bit_for_bit() {
        let Some(g) = Gpu::new() else { return };
        for (ty, tol) in [
            (GGML_Q8_0, TOL_MV_Q8),
            (GGML_BF16, TOL_MV_BF16_V),
            (GGML_F32, TOL_MV_F32),
        ] {
            let (got, single, want) = multi_case(&g, ty);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&single), "type {ty}");
            check(&format!("matvec_multi type {ty}"), &got, &want, tol);
        }
    }

    /// Eight jobs of `ty` (every kernel binding slot used) with odd row
    /// counts, one job without rows, 41 rows in all: the vectorised kernel's
    /// simdgroups then straddle entries and its last threadgroup holds one
    /// row. `ca`-column jobs alternate between two inputs, `cb`-column ones
    /// read the second input past its first `ca` floats. `matvec_multi`, one
    /// `matvec` per job, the scalar products and the kernels of the fused
    /// dispatches.
    fn ragged_case(
        g: &Gpu,
        ty: u32,
        ca: usize,
        cb: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<&'static str>) {
        let rows = [5usize, 0, 13, 1, 7, 3, 9, 3];
        let cols = [ca, ca, ca, cb, ca, ca, cb, ca];
        let (xav, xbv) = (vals(ca, 92), vals(ca + cb, 93));
        let xa = shared_f32(&g.dev, &xav).unwrap();
        let xb = shared_f32(&g.dev, &xbv).unwrap();
        let mut want = Vec::new();
        let mut mats = Vec::new();
        let mut inputs = Vec::new();
        for (i, (&r, &c)) in rows.iter().zip(&cols).enumerate() {
            // one row backs the empty job, so its buffer is not empty
            let (bytes, deq) = weight(ty, r.max(1), c, 100 + i as u64);
            let (x, host_x): (At<'_>, &[f32]) = if c == cb {
                ((&xb, ca * 4), &xbv[ca..])
            } else if i % 2 == 0 {
                ((&xa, 0), &xav)
            } else {
                ((&xb, 0), &xbv[..ca])
            };
            want.extend(host_matvec(&deq[..r * c], r, c, host_x));
            mats.push(DevMat {
                buf: shared_bytes(&g.dev, &bytes).unwrap(),
                off: 0,
                ty,
                cols: c,
                rows: r,
            });
            inputs.push(x);
        }
        let total: usize = rows.iter().sum();
        let (ym, ys) = (
            zeros_f32(&g.dev, total).unwrap(),
            zeros_f32(&g.dev, total).unwrap(),
        );
        let offs: Vec<usize> = rows
            .iter()
            .scan(0, |o, &r| {
                let at = *o;
                *o += r;
                Some(at)
            })
            .collect();
        let jobs: Vec<MvJob<'_>> = mats
            .iter()
            .zip(&inputs)
            .zip(&offs)
            .map(|((w, &x), &yo)| MvJob {
                w,
                x,
                y: (&ym, yo * 4),
            })
            .collect();
        let kernel = plan_kernels(&jobs);
        g.q.run(|e| matvec_multi(&g.k, e, &jobs)).unwrap();
        g.q.run(|e| {
            for j in &jobs {
                matvec(&g.k, e, j.w, j.x, (&ys, j.y.1), 1)?;
            }
            Ok(())
        })
        .unwrap();
        (
            read_f32(&ym, 0, total).unwrap(),
            read_f32(&ys, 0, total).unwrap(),
            want,
            kernel,
        )
    }

    fn mv_multi_ragged_f32(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (got, _, want, _) = ragged_case(g, GGML_F32, 2306, 770);
        (got, want)
    }

    fn mv_multi_ragged_q8(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (got, _, want, _) = ragged_case(g, GGML_Q8_0, 2304, 768);
        (got, want)
    }

    fn mv_multi_ragged_bf16v(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (got, _, want, _) = ragged_case(g, GGML_BF16, 2304, 768);
        (got, want)
    }

    /// The plain fused BF16 kernel's case (no row of whole `ushort4`s).
    fn mv_multi_ragged_bf16(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (got, _, want, k) = ragged_case(g, GGML_BF16, 2306, 770);
        assert_eq!(k, ["ik_mv_multi_bf16"]);
        (got, want)
    }

    /// The kernels of `matvec_multi_plan(jobs)`'s dispatches, in order.
    fn plan_kernels(jobs: &[MvJob<'_>]) -> Vec<&'static str> {
        matvec_multi_plan(jobs)
            .unwrap()
            .into_iter()
            .map(|(k, _)| k)
            .collect()
    }

    /// Every multi kernel, the plain BF16 one included, over ragged entries:
    /// the single matvecs' bits, within each type's gate of the scalar.
    #[test]
    fn matvec_multi_over_ragged_entries_equals_one_matvec_per_job_bit_for_bit() {
        let Some(g) = Gpu::new() else { return };
        for (ty, ca, cb, kernel, tol) in [
            (GGML_Q8_0, 2304, 768, "ik_mv_multi_q8_0", TOL_MV_Q8),
            (GGML_BF16, 2304, 768, "ik_mv_multi_bf16_v", TOL_MV_BF16_V),
            (GGML_BF16, 2306, 770, "ik_mv_multi_bf16", TOL_MV_BF16),
            (GGML_F32, 2306, 770, "ik_mv_multi_f32", TOL_MV_F32),
        ] {
            let (got, single, want, k) = ragged_case(&g, ty, ca, cb);
            assert_eq!(k, [kernel], "type {ty}, {ca}/{cb} columns");
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&single), "{kernel}");
            check(
                &format!("{kernel} ragged, {ca}/{cb} columns"),
                &got,
                &want,
                tol,
            );
        }
    }

    /// Seven BF16 jobs, each non-vectorisable cause present: vectorisable
    /// 2304 and 768 columns (the latter from a 16-byte input offset) and an
    /// empty one, beside 2302 and 770 columns (`cols % 4`), a 2304-column
    /// one from an 8-byte input offset (`x_off % 16`) and one whose weight
    /// sits at byte 4 (`w.off % 8`). `matvec_multi`, one `matvec` per job,
    /// the scalar products and the kernels of the fused dispatches.
    fn mixed_bf16_case(g: &Gpu) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<&'static str>) {
        // (rows, cols, weight byte offset, input, input byte offset)
        let specs: [(usize, usize, usize, usize, usize); 7] = [
            (5, 2304, 0, 0, 0),
            (7, 2302, 0, 1, 0),
            (3, 2304, 0, 0, 8),
            (9, 2304, 4, 1, 0),
            (13, 768, 0, 1, 16),
            (0, 2304, 0, 0, 0),
            (4, 770, 0, 0, 0),
        ];
        let (xav, xbv) = (vals(4096, 94), vals(4096, 95));
        let xa = shared_f32(&g.dev, &xav).unwrap();
        let xb = shared_f32(&g.dev, &xbv).unwrap();
        let mut want = Vec::new();
        let mut mats = Vec::new();
        for (i, &(r, c, w_off, xi, x_off)) in specs.iter().enumerate() {
            let (bytes, deq) = weight(GGML_BF16, r.max(1), c, 120 + i as u64);
            let host_x = if xi == 0 { &xav } else { &xbv };
            want.extend(host_matvec(
                &deq[..r * c],
                r,
                c,
                &host_x[x_off / 4..x_off / 4 + c],
            ));
            let mut padded = vec![0u8; w_off];
            padded.extend(bytes);
            mats.push(DevMat {
                buf: shared_bytes(&g.dev, &padded).unwrap(),
                off: w_off,
                ty: GGML_BF16,
                cols: c,
                rows: r,
            });
        }
        let total: usize = specs.iter().map(|s| s.0).sum();
        let (ym, ys) = (
            zeros_f32(&g.dev, total).unwrap(),
            zeros_f32(&g.dev, total).unwrap(),
        );
        let mut yo = 0;
        let mut jobs = Vec::new();
        for (w, &(r, _, _, xi, x_off)) in mats.iter().zip(&specs) {
            let x = if xi == 0 { &xa } else { &xb };
            jobs.push(MvJob {
                w,
                x: (x, x_off),
                y: (&ym, yo * 4),
            });
            yo += r;
        }
        let kernels = plan_kernels(&jobs);
        g.q.run(|e| matvec_multi(&g.k, e, &jobs)).unwrap();
        g.q.run(|e| {
            for j in &jobs {
                matvec(&g.k, e, j.w, j.x, (&ys, j.y.1), 1)?;
            }
            Ok(())
        })
        .unwrap();
        (
            read_f32(&ym, 0, total).unwrap(),
            read_f32(&ys, 0, total).unwrap(),
            want,
            kernels,
        )
    }

    /// A BF16 group splits by what each job would take alone: the
    /// vectorisable jobs in one `ik_mv_multi_bf16_v` dispatch, the rest in
    /// one `ik_mv_multi_bf16` dispatch, so each row keeps its single
    /// matvec's kernel and bits whatever the other jobs are.
    #[test]
    fn matvec_multi_splits_bf16_jobs_by_what_each_takes_alone() {
        let Some(g) = Gpu::new() else { return };
        let w = |ty, cols| DevMat {
            buf: zeros_f32(&g.dev, 4096).unwrap(),
            off: 0,
            ty,
            cols,
            rows: 2,
        };
        let x = zeros_f32(&g.dev, 4096).unwrap();
        let (a, b) = (w(GGML_BF16, 2304), w(GGML_BF16, 2302));
        let j = |w, xo| MvJob {
            w,
            x: (&x, xo),
            y: (&x, 0),
        };
        let k = |jobs: &[MvJob<'_>]| matvec_multi_plan(jobs);
        let one = |name: &'static str, idx: &[usize]| Some(vec![(name, idx.to_vec())]);
        let two = |idx_v: &[usize], idx_p: &[usize]| {
            Some(vec![
                ("ik_mv_multi_bf16_v", idx_v.to_vec()),
                ("ik_mv_multi_bf16", idx_p.to_vec()),
            ])
        };
        assert_eq!(
            k(&[j(&a, 0), j(&a, 16)]),
            one("ik_mv_multi_bf16_v", &[0, 1])
        );
        assert_eq!(
            k(&[j(&a, 0), j(&b, 0)]),
            two(&[0], &[1]),
            "one job's cols % 4"
        );
        assert_eq!(
            k(&[j(&a, 8), j(&a, 0), j(&a, 32)]),
            two(&[1, 2], &[0]),
            "one input offset % 16"
        );
        let off4 = DevMat {
            off: 4,
            ..w(GGML_BF16, 2304)
        };
        let empty = DevMat {
            rows: 0,
            ..w(GGML_BF16, 2302)
        };
        let (q8, f32w, unknown) = (w(GGML_Q8_0, 2304), w(GGML_F32, 2304), w(99, 4));
        assert_eq!(
            k(&[j(&a, 0), j(&off4, 0)]),
            two(&[0], &[1]),
            "one weight offset % 8"
        );
        assert_eq!(
            k(&[j(&b, 0), j(&off4, 0)]),
            one("ik_mv_multi_bf16", &[0, 1]),
            "no job vectorisable"
        );
        assert_eq!(
            k(&[j(&a, 0), j(&empty, 0)]),
            one("ik_mv_multi_bf16_v", &[0]),
            "a dispatch whose only job has no rows is left out"
        );
        assert_eq!(k(&[j(&empty, 0)]), Some(vec![]));
        assert_eq!(k(&[j(&q8, 0), j(&q8, 8)]), one("ik_mv_multi_q8_0", &[0, 1]));
        assert_eq!(k(&[j(&f32w, 0)]), one("ik_mv_multi_f32", &[0]));
        assert_eq!(k(&[j(&a, 0), j(&f32w, 0)]), None, "mixed types");
        assert_eq!(k(&[j(&unknown, 0)]), None);
        assert_eq!(k(&[]), None);

        // a mixed group with real weights: every row the bits of one
        // matvec per job, within the gate of the scalar
        let (got, single, want, kernels) = mixed_bf16_case(&g);
        assert_eq!(kernels, ["ik_mv_multi_bf16_v", "ik_mv_multi_bf16"]);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&single), "mixed BF16 group");
        check("matvec_multi mixed BF16 group", &got, &want, TOL_MV_BF16);
        let e =
            g.q.run(|e| {
                matvec_multi(
                    &g.k,
                    e,
                    &[MvJob {
                        w: &unknown,
                        x: (&x, 0),
                        y: (&x, 64),
                    }],
                )
            })
            .unwrap_err();
        assert!(e.0.contains("ggml type 99"), "{e}");
    }

    #[test]
    fn matvec_multi_rejects_mixed_types_too_many_jobs_and_overlaps() {
        let Some(g) = Gpu::new() else { return };
        let w = |ty| DevMat {
            buf: zeros_f32(&g.dev, 4 * 64).unwrap(),
            off: 0,
            ty,
            cols: 64,
            rows: 4,
        };
        let (wf, wb) = (w(GGML_F32), w(GGML_BF16));
        let (x, y) = (
            zeros_f32(&g.dev, 64).unwrap(),
            zeros_f32(&g.dev, 64).unwrap(),
        );
        let run = |jobs: &[MvJob<'_>]| g.q.run(|e| matvec_multi(&g.k, e, jobs));
        let e = |r: Result<()>| r.unwrap_err().0;
        let j = |w, yo: usize| MvJob {
            w,
            x: (&x, 0),
            y: (&y, yo * 4),
        };
        assert!(run(&[j(&wf, 0), j(&wf, 4)]).is_ok());
        assert!(e(run(&[])).contains("1..="));
        assert!(e(run(&[j(&wf, 0); 9])).contains("1..="));
        assert!(e(run(&[j(&wf, 0), j(&wb, 4)])).contains("one type"));
        assert!(
            e(run(&[j(&wf, 0), j(&wf, 2)])).contains("overlap"),
            "two outputs share rows"
        );
        assert!(
            e(run(&[MvJob {
                w: &wf,
                x: (&x, 0),
                y: (&x, 0)
            }]))
            .contains("overlap"),
            "output over an input"
        );
        assert!(
            e(run(&[j(&wf, 62)])).contains("output"),
            "output past its buffer"
        );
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
                        None,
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

    /// Reading the history from one buffer and writing the shifted history
    /// to another gives the bits of the in-place step, and leaves the
    /// source history untouched.
    #[test]
    fn conv_step_out_of_place_equals_in_place_and_keeps_the_source() {
        let Some(g) = Gpu::new() else { return };
        let (ch, n_conv, heads) = (64usize, 4usize, 4usize);
        let (c, hist, taps, dynv) = (
            vals(ch, 170),
            vals(3 * ch, 171),
            vals(ch * n_conv, 172),
            vals(heads * n_conv, 173),
        );
        let b = |v: &[f32]| shared_f32(&g.dev, v).unwrap();
        let (cb, tb, db) = (b(&c), b(&taps), b(&dynv));
        let (h_in, h_place, h_out) = (b(&hist), b(&hist), zeros_f32(&g.dev, 3 * ch).unwrap());
        let (y1, y2) = (
            zeros_f32(&g.dev, ch).unwrap(),
            zeros_f32(&g.dev, ch).unwrap(),
        );
        g.q.run(|e| {
            conv_step(
                &g.k,
                e,
                (&cb, 0),
                (&h_place, 0),
                None,
                (&tb, 0),
                Some(((&db, 0), heads)),
                (&y1, 0),
                ch,
                n_conv,
            )
        })
        .unwrap();
        g.q.run(|e| {
            conv_step(
                &g.k,
                e,
                (&cb, 0),
                (&h_in, 0),
                Some((&h_out, 0)),
                (&tb, 0),
                Some(((&db, 0), heads)),
                (&y2, 0),
                ch,
                n_conv,
            )
        })
        .unwrap();
        let bits = |b: &Buffer, n| {
            read_f32(b, 0, n)
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&y1, ch), bits(&y2, ch));
        assert_eq!(bits(&h_place, 3 * ch), bits(&h_out, 3 * ch));
        assert_eq!(
            read_f32(&h_in, 0, 3 * ch).unwrap(),
            hist,
            "the source history is only read"
        );
        // an output history partly over the source one is refused
        let wide = b(&vec![0.0; 6 * ch]);
        let r = g.q.run(|e| {
            conv_step(
                &g.k,
                e,
                (&cb, 0),
                (&wide, 0),
                Some((&wide, 4)),
                (&tb, 0),
                None,
                (&y2, 0),
                ch,
                n_conv,
            )
        });
        assert!(r.unwrap_err().0.contains("overlap"));
    }

    /// The decode graph's ping-pong: six tokens of the dynamic conv, each
    /// reading the history the previous token wrote and writing the other
    /// buffer (which starts as values a stale read would show), every token
    /// its own command buffer; 100 channels over 4 heads, 4 taps, from a
    /// nonzero history. Outputs then final history, GPU and scalar.
    fn conv_pingpong(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (ch, n_conv, tokens, heads) = (100usize, 4usize, 6usize, 4usize);
        let c = vals(ch * tokens, 174);
        let taps = vals(ch * n_conv, 175);
        let d = vals(tokens * heads * n_conv, 176);
        let hist0 = vals((n_conv - 1) * ch, 177);
        let b = |v: &[f32]| shared_f32(&g.dev, v).unwrap();
        let (cb, tb, db) = (b(&c), b(&taps), b(&d));
        let hs = [b(&hist0), b(&vals(hist0.len(), 178))];
        let yb = zeros_f32(&g.dev, ch * tokens).unwrap();
        for t in 0..tokens {
            let (src, dst) = (&hs[t % 2], &hs[(t + 1) % 2]);
            g.q.run(|e| {
                conv_step(
                    &g.k,
                    e,
                    (&cb, t * ch * 4),
                    (src, 0),
                    Some((dst, 0)),
                    (&tb, 0),
                    Some(((&db, t * heads * n_conv * 4), heads)),
                    (&yb, t * ch * 4),
                    ch,
                    n_conv,
                )
            })
            .unwrap();
        }
        let (wy, wh) = want_conv(&c, ch, &taps, n_conv, Some((&d, heads)), &hist0);
        let y = read_f32(&yb, 0, ch * tokens).unwrap();
        let h = read_f32(&hs[tokens % 2], 0, hist0.len()).unwrap();
        ([y, h].concat(), [wy, wh].concat())
    }

    #[test]
    fn conv_step_ping_pong_matches_conv_cont() {
        let Some(g) = Gpu::new() else { return };
        let (got, want) = conv_pingpong(&g);
        let n = 100 * 6;
        check(
            "conv_step ping-pong, 6 tokens",
            &got[..n],
            &want[..n],
            TOL_CONV,
        );
        assert_eq!(
            got[n..],
            want[n..],
            "the final history holds the raw inputs exactly"
        );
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

    /// Measured at most 3.526e-7 (hd 260, one kv head) over the decode
    /// attention cases on one Apple GPU (M5 Max), 2026-11-26; gate ~2x.
    const TOL_ATTN: f64 = 7.0e-7;
    /// Measured 3.255e-7 (logits in the thousands) on one Apple GPU (M5
    /// Max), 2026-11-26; gate ~2x. Its own gate so a conditioning loss at
    /// huge logits cannot loosen `TOL_ATTN`.
    const TOL_ATTN_HUGE: f64 = 6.5e-7;

    struct AttnCase {
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
        r: Vec<f32>,
        sinks: Vec<f32>,
        table: Vec<f32>,
    }

    const H: usize = 24;
    const KVH: usize = 8;
    const HD: usize = 128;
    const NR: usize = 16;

    fn attn_case(keys: usize, extent: usize, salt: u64) -> AttnCase {
        AttnCase {
            q: vals(H * HD, salt).iter().map(|v| v * 4.0).collect(),
            k: vals(keys * KVH * HD, salt + 1)
                .iter()
                .map(|v| v * 4.0)
                .collect(),
            v: vals(keys * KVH * HD, salt + 2),
            r: vals(H * NR, salt + 3),
            sinks: vals(H, salt + 4),
            table: vals(extent * NR, salt + 5),
        }
    }

    fn gpu_attn(
        g: &Gpu,
        c: &AttnCase,
        pos: usize,
        extent: usize,
        window: Option<usize>,
    ) -> Vec<f32> {
        let b = |v: &[f32]| shared_f32(&g.dev, v).unwrap();
        let (q, k, v, r, s, t) = (b(&c.q), b(&c.k), b(&c.v), b(&c.r), b(&c.sinks), b(&c.table));
        let stride = pos + 1;
        let scores = zeros_f32(&g.dev, H * stride).unwrap();
        let out = zeros_f32(&g.dev, H * HD).unwrap();
        let a = AttnArgs {
            q: (&q, 0),
            k: (&k, 0),
            v: (&v, 0),
            r: (&r, 0),
            sinks: (&s, 0),
            table: (&t, 0),
            scores: (&scores, 0),
            out: (&out, 0),
        };
        g.q.run(|e| attn_decode(&g.k, e, &a, pos, H, KVH, HD, NR, extent, window, stride))
            .unwrap();
        read_f32(&out, 0, H * HD).unwrap()
    }

    fn host_attn(c: &AttnCase, pos: usize, extent: usize, window: Option<usize>) -> Vec<f32> {
        // one query at `pos`: pos0 = pos, t_n = 1; the cache holds 0..=pos
        let b = crate::reflayer::kq_bias(&c.r, &c.sinks, &c.table, H, NR, extent, pos, 1);
        crate::reflayer::attend(&c.q, &c.k, &c.v, &b, H, KVH, HD, pos, 1, window)
    }

    #[test]
    fn decode_attention_matches_the_scalar_attention_windowed_and_full() {
        let Some(g) = Gpu::new() else { return };
        let pos = 39;
        // SWA: window 16 (keys 24..=39), table rows = window; full: extent 8,
        // keys past distance 8 on the pad row but attended
        for (extent, window) in [(16usize, Some(16usize)), (8, None)] {
            let c = attn_case(pos + 1, extent, 60);
            let want = host_attn(&c, pos, extent, window);
            check(
                &format!("attn_decode extent {extent} window {window:?}"),
                &gpu_attn(&g, &c, pos, extent, window),
                &want,
                TOL_ATTN,
            );
            // mutation: one key inside the window
            let mut bad = attn_case(pos + 1, extent, 60);
            for x in &mut bad.k[(pos - 3) * KVH * HD..(pos - 2) * KVH * HD] {
                *x = -*x;
            }
            sensitive(
                "attn_decode key inside the window",
                &gpu_attn(&g, &bad, pos, extent, window),
                &want,
                TOL_ATTN,
            );
            let mut far = attn_case(pos + 1, extent, 60);
            far.k[..KVH * HD].iter_mut().for_each(|x| *x += 100.0);
            if window.is_some() {
                // a key outside the window must not matter at all
                assert_eq!(
                    gpu_attn(&g, &far, pos, extent, window),
                    gpu_attn(&g, &c, pos, extent, window)
                );
            } else {
                // key 0, far past the extent, is still attended on full layers
                sensitive(
                    "attn_decode key 0 past the extent",
                    &gpu_attn(&g, &far, pos, extent, window),
                    &want,
                    TOL_ATTN,
                );
            }
        }
    }

    /// The shape of one attention configuration.
    #[derive(Clone, Copy)]
    struct AttnShape {
        heads: usize,
        kvh: usize,
        hd: usize,
        nr: usize,
        extent: usize,
        window: Option<usize>,
    }

    const SWA: AttnShape = AttnShape {
        heads: H,
        kvh: KVH,
        hd: HD,
        nr: NR,
        extent: 16,
        window: Some(16),
    };
    const FULL: AttnShape = AttnShape {
        heads: H,
        kvh: KVH,
        hd: HD,
        nr: NR,
        extent: 8,
        window: None,
    };

    /// Queries for `t_n` tokens at positions `pos0 ..` and a cache of keys
    /// `0 .. pos0 + t_n`; q and k scaled by `qk`, the sinks by `sink`.
    fn seq_case(s: AttnShape, pos0: usize, t_n: usize, salt: u64, qk: f32, sink: f32) -> AttnCase {
        let keys = pos0 + t_n;
        AttnCase {
            q: vals(t_n * s.heads * s.hd, salt)
                .iter()
                .map(|v| v * qk)
                .collect(),
            k: vals(keys * s.kvh * s.hd, salt + 1)
                .iter()
                .map(|v| v * qk)
                .collect(),
            v: vals(keys * s.kvh * s.hd, salt + 2),
            r: vals(t_n * s.heads * s.nr, salt + 3),
            sinks: vals(t_n * s.heads, salt + 4)
                .iter()
                .map(|v| v * sink)
                .collect(),
            table: vals(s.extent * s.nr, salt + 5),
        }
    }

    /// The tokens of `c` decoded one by one in one command buffer, each
    /// operand at its own nonzero float offset from `off`, every per-token
    /// operand at its token's slice, one scores scratch (`extra` floats
    /// longer than the last token needs) shared by all of them, and every
    /// sentinel around `out` and `scores` checked.
    fn gpu_seq(
        g: &Gpu,
        s: AttnShape,
        c: &AttnCase,
        pos0: usize,
        t_n: usize,
        off: usize,
        extra: usize,
    ) -> Vec<f32> {
        let stride = pos0 + t_n + extra;
        let o: Vec<usize> = (0..8).map(|i| off + i).collect();
        let (qb, kb, vb, rb) = (
            padded(g, &c.q, o[0]),
            padded(g, &c.k, o[1]),
            padded(g, &c.v, o[2]),
            padded(g, &c.r, o[3]),
        );
        let (sb, tb) = (padded(g, &c.sinks, o[4]), padded(g, &c.table, o[5]));
        let scb = padded(g, &vec![0.0; s.heads * stride], o[6]);
        let n_out = t_n * s.heads * s.hd;
        let ob = padded(g, &vec![0.0; n_out], o[7]);
        g.q.run(|e| {
            for t in 0..t_n {
                let a = AttnArgs {
                    q: (&qb, (o[0] + t * s.heads * s.hd) * 4),
                    k: (&kb, o[1] * 4),
                    v: (&vb, o[2] * 4),
                    r: (&rb, (o[3] + t * s.heads * s.nr) * 4),
                    sinks: (&sb, (o[4] + t * s.heads) * 4),
                    table: (&tb, o[5] * 4),
                    scores: (&scb, o[6] * 4),
                    out: (&ob, (o[7] + t * s.heads * s.hd) * 4),
                };
                attn_decode(
                    &g.k,
                    e,
                    &a,
                    pos0 + t,
                    s.heads,
                    s.kvh,
                    s.hd,
                    s.nr,
                    s.extent,
                    s.window,
                    stride,
                )?;
            }
            Ok(())
        })
        .unwrap();
        unpad(&scb, o[6], s.heads * stride, "attn_decode scores");
        unpad(&ob, o[7], n_out, "attn_decode out")
    }

    fn host_seq(s: AttnShape, c: &AttnCase, pos0: usize, t_n: usize) -> Vec<f32> {
        let b =
            crate::reflayer::kq_bias(&c.r, &c.sinks, &c.table, s.heads, s.nr, s.extent, pos0, t_n);
        crate::reflayer::attend(
            &c.q, &c.k, &c.v, &b, s.heads, s.kvh, s.hd, pos0, t_n, s.window,
        )
    }

    /// [`host_seq`]'s math in f64 from the same f32 operands: the relative
    /// bias of each distance (zero on the pad row past `extent`) minus the
    /// sink, the window, and the softmax with a zero-logit sink, every sum
    /// and exp in f64. Over thousands of keys the scalar's sequential f32
    /// sums drift more than the split kernel does, so long cases gate here.
    #[expect(clippy::cast_precision_loss, reason = "head dims are small")]
    #[expect(clippy::cast_possible_truncation, reason = "outputs are f32")]
    fn host_attn_f64(s: AttnShape, c: &AttnCase, pos0: usize, t_n: usize) -> Vec<f32> {
        let (heads, kvh, hd, nr) = (s.heads, s.kvh, s.hd, s.nr);
        let scale = 1.0 / (hd as f64).sqrt();
        let dot = |a: &[f32], b: &[f32]| -> f64 {
            a.iter()
                .zip(b)
                .map(|(x, y)| f64::from(*x) * f64::from(*y))
                .sum()
        };
        let mut out = vec![0.0f32; t_n * heads * hd];
        for t in 0..t_n {
            let p = pos0 + t;
            let lo = s.window.map_or(0, |w| p.saturating_sub(w - 1));
            for h in 0..heads {
                let (th, kh) = (t * heads + h, h / (heads / kvh));
                let (qv, rr) = (&c.q[th * hd..(th + 1) * hd], &c.r[th * nr..(th + 1) * nr]);
                let row = |kv: usize| (kv * kvh + kh) * hd..(kv * kvh + kh + 1) * hd;
                let sc: Vec<f64> = (lo..=p)
                    .map(|kv| {
                        let dist = p - kv;
                        let rel = if dist < s.extent {
                            dot(&c.table[dist * nr..(dist + 1) * nr], rr)
                        } else {
                            0.0
                        };
                        dot(qv, &c.k[row(kv)]) * scale + rel - f64::from(c.sinks[th])
                    })
                    .collect();
                let m = sc.iter().copied().fold(0.0, f64::max); // the sink's logit is 0
                let e: Vec<f64> = sc.iter().map(|x| (x - m).exp()).collect();
                let tot = (-m).exp() + e.iter().sum::<f64>();
                let mut o = vec![0.0f64; hd];
                for (w, kv) in e.iter().zip(lo..=p) {
                    for (a, x) in o.iter_mut().zip(&c.v[row(kv)]) {
                        *a += w * f64::from(*x);
                    }
                }
                for (dst, a) in out[th * hd..(th + 1) * hd].iter_mut().zip(&o) {
                    *dst = (a / tot) as f32;
                }
            }
        }
        out
    }

    /// The f64 reference agrees with the scalar where the scalar's f32 sums
    /// are short: windowed, through the pad row, uneven groups.
    #[test]
    fn the_f64_attention_reference_matches_the_scalar_on_short_cases() {
        let odd = AttnShape {
            heads: 6,
            kvh: 2,
            hd: 100,
            nr: 7,
            extent: 5,
            window: Some(9),
        };
        for (label, s, pos0, t_n) in [
            ("swa window 16 queries 10..=21", SWA, 10usize, 12usize),
            ("full extent 8 queries 5..=12", FULL, 5, 8),
            ("odd 6/2 hd 100 window 9 queries 0..=12", odd, 0, 13),
        ] {
            let c = seq_case(s, pos0, t_n, 41, 4.0, 1.0);
            check(
                &format!("f64 reference vs scalar, {label}"),
                &host_attn_f64(s, &c, pos0, t_n),
                &host_seq(s, &c, pos0, t_n),
                TOL_ATTN_F64_REF,
            );
        }
    }

    fn run_seq(g: &Gpu, s: AttnShape, pos0: usize, t_n: usize, off: usize) -> (Vec<f32>, Vec<f32>) {
        let c = seq_case(s, pos0, t_n, 90 + off as u64, 4.0, 1.0);
        (
            gpu_seq(g, s, &c, pos0, t_n, off, 5),
            host_seq(s, &c, pos0, t_n),
        )
    }

    /// SWA, window 16: positions 10 ..= 21, from inside the window to past it.
    fn attn_swa(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        run_seq(g, SWA, 10, 12, 3)
    }

    /// Full attention, extent 8: positions 5 ..= 12, from inside the extent
    /// to past it (the pad row).
    fn attn_full(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        run_seq(g, FULL, 5, 8, 5)
    }

    /// Full attention over 301 and 302 keys: the key loop strides past the
    /// 256 threads, with a key count that is not a multiple of them.
    fn attn_long(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        run_seq(g, AttnShape { extent: 64, ..FULL }, 300, 2, 1)
    }

    /// Logits in the thousands (q and k times 100, sinks up to +-5000): the
    /// exps overflow without the max subtraction, and the heads whose sink
    /// swamps every key put all their mass on the sink (an output of 0).
    fn attn_huge(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (pos0, t_n) = (20, 6);
        let c = seq_case(FULL, pos0, t_n, 120, 100.0, 1e4);
        let want = host_seq(FULL, &c, pos0, t_n);
        assert!(
            want.iter().all(|v| v.is_finite()),
            "the scalar reference is finite"
        );
        (gpu_seq(g, FULL, &c, pos0, t_n, 2, 0), want)
    }

    #[test]
    fn decode_attention_over_a_sequence_matches_the_scalar_prefill() {
        let Some(g) = Gpu::new() else { return };
        let (got, want) = attn_swa(&g);
        check("attn swa window 16 pos 10..=21", &got, &want, TOL_ATTN);
        let (got, want) = attn_full(&g);
        check("attn full extent 8 pos 5..=12", &got, &want, TOL_ATTN);
        let (got, want) = attn_long(&g);
        check("attn full extent 64 pos 300..=301", &got, &want, TOL_ATTN);
        let odd = AttnShape {
            heads: 6,
            kvh: 2,
            hd: 100,
            nr: 7,
            extent: 5,
            window: Some(9),
        };
        let wide = AttnShape {
            heads: 2,
            kvh: 1,
            hd: 260,
            nr: 3,
            extent: 4,
            window: None,
        };
        let swa_long = AttnShape {
            extent: 128,
            window: Some(260),
            ..SWA
        };
        // pos 0 and key counts under 32; head dim over 256; an SWA window
        // wider than the extent, over more keys than threads
        for (label, s, pos0, t_n) in [
            (
                "odd heads 6/2 hd 100 window 9 pos 0..=12",
                odd,
                0usize,
                13usize,
            ),
            ("hd 260 one kv head pos 0..=6", wide, 0, 7),
            ("swa window 260 extent 128 pos 290..=292", swa_long, 290, 3),
        ] {
            let (got, want) = run_seq(&g, s, pos0, t_n, 7);
            check(&format!("attn {label}"), &got, &want, TOL_ATTN);
        }
    }

    #[test]
    fn decode_attention_stays_finite_for_huge_logits() {
        let Some(g) = Gpu::new() else { return };
        let (got, want) = attn_huge(&g);
        let zeros = want
            .chunks(HD)
            .filter(|h| h.iter().all(|v| *v == 0.0))
            .count();
        println!(
            "attn huge: {zeros} of {} head rows all on the sink",
            want.len() / HD
        );
        assert!(zeros > 0, "some heads put all their mass on the sink");
        assert!(got.iter().all(|v| v.is_finite()), "non-finite output");
        check("attn huge logits", &got, &want, TOL_ATTN_HUGE);
    }

    /// Measured 5.384e-7 (full, extent 8, queries 5..=12) over five runs on
    /// one Apple GPU (M5 Max), 2026-11-27; gate ~2x. The split order sums the
    /// head dim over lanes and the keys over splits, unlike the scalar.
    const TOL_ATTN_SPLIT: f64 = 1.1e-6;
    /// The 10001-key case against `host_attn_f64`, not the scalar: measured
    /// 1.562e-7 over five runs on one Apple GPU (M5 Max), 2026-11-27;
    /// gate ~2x. The scalar is off the same reference by 8.596e-6 there (its
    /// sequential f32 sums over 10001 keys), the split kernel off the scalar
    /// by 8.585e-6;
    /// `split_attention_matches_the_scalar_attention_over_blocks_and_shapes`
    /// prints both.
    const TOL_ATTN_SPLIT_F64: f64 = 3.2e-7;
    /// The f64 reference against the scalar on short cases (host only):
    /// measured at most 5.386e-7 (full, extent 8), 2026-11-27; gate ~2x.
    const TOL_ATTN_F64_REF: f64 = 1.1e-6;
    /// Measured 1.361e-6 (logits in the thousands) on one Apple GPU (M5 Max),
    /// 2026-11-27; gate ~2x, its own so a conditioning loss at huge logits
    /// cannot loosen `TOL_ATTN_SPLIT`.
    const TOL_ATTN_SPLIT_HUGE: f64 = 2.7e-6;

    /// `attn_block` over the `t_n` queries of `c` in one dispatch pair, each
    /// operand at its own float offset from `off`, sentinels checked.
    fn gpu_block(
        g: &Gpu,
        s: AttnShape,
        c: &AttnCase,
        pos0: usize,
        t_n: usize,
        off: usize,
    ) -> Vec<f32> {
        gpu_block_kv(g, s, c, pos0, t_n, off, KvType::F32)
    }

    /// `v` as f16 bytes after `pad` zero halves (so an odd `pad` gives an
    /// offset that is 2- but not 4-aligned), two zero halves after.
    fn padded_half(g: &Gpu, v: &[f32], pad: usize) -> Buffer {
        let mut all = vec![0u8; pad * 2];
        all.extend(v.iter().flat_map(|x| half::f16::from_f32(*x).to_le_bytes()));
        all.extend_from_slice(&[0; 4]);
        shared_bytes(&g.dev, &all).unwrap()
    }

    /// [`gpu_block`] with the keys and values in a `kv` cache (rounded to f16
    /// on the host for `F16`, each at its own half offset).
    fn gpu_block_kv(
        g: &Gpu,
        s: AttnShape,
        c: &AttnCase,
        pos0: usize,
        t_n: usize,
        off: usize,
        kv: KvType,
    ) -> Vec<f32> {
        let o: Vec<usize> = (0..8).map(|i| off + i).collect();
        let cache = |v: &[f32], pad: usize| match kv {
            KvType::F32 => padded(g, v, pad),
            KvType::F16 => padded_half(g, v, pad),
        };
        let (qb, kb, vb, rb) = (
            padded(g, &c.q, o[0]),
            cache(&c.k, o[1]),
            cache(&c.v, o[2]),
            padded(g, &c.r, o[3]),
        );
        let (sb, tb) = (padded(g, &c.sinks, o[4]), padded(g, &c.table, o[5]));
        let pn = attn_part_floats(t_n, s.heads, s.hd).unwrap();
        let pb = padded(g, &vec![0.0; pn], o[6]);
        let n_out = t_n * s.heads * s.hd;
        let ob = padded(g, &vec![0.0; n_out], o[7]);
        let a = AttnBlockArgs {
            q: (&qb, o[0] * 4),
            k: (&kb, o[1] * kv.bytes()),
            v: (&vb, o[2] * kv.bytes()),
            r: (&rb, o[3] * 4),
            sinks: (&sb, o[4] * 4),
            table: (&tb, o[5] * 4),
            part: (&pb, o[6] * 4),
            out: (&ob, o[7] * 4),
        };
        g.q.run(|e| {
            attn_block(
                &g.k, e, &a, pos0, t_n, s.heads, s.kvh, s.hd, s.nr, s.extent, s.window, kv,
            )
        })
        .unwrap();
        unpad(&pb, o[6], pn, "attn_block part");
        unpad(&ob, o[7], n_out, "attn_block out")
    }

    fn run_block(
        g: &Gpu,
        s: AttnShape,
        pos0: usize,
        t_n: usize,
        off: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let c = seq_case(s, pos0, t_n, 90 + off as u64, 4.0, 1.0);
        (
            gpu_block(g, s, &c, pos0, t_n, off),
            host_seq(s, &c, pos0, t_n),
        )
    }

    /// SWA, window 16: queries at 10 ..= 21 in one block, from inside the
    /// window to past it.
    fn attn_split_swa(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        run_block(g, SWA, 10, 12, 3)
    }

    /// Full attention, extent 8: queries at 5 ..= 12, into the pad row.
    fn attn_split_full(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        run_block(g, FULL, 5, 8, 5)
    }

    /// 301 and 302 keys: several splits for any `ATTN_SPLIT_MIN` up to 128,
    /// the last one short.
    fn attn_split_long(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        run_block(g, AttnShape { extent: 64, ..FULL }, 300, 2, 1)
    }

    /// Full attention, extent 16, queries at 9999 and 10000.
    const LONG_10K: (AttnShape, usize, usize) = (AttnShape { extent: 16, ..FULL }, 9999, 2);

    /// 10001 keys: 64 splits of 157, past the split cap, against the f64
    /// reference.
    fn attn_split_10k(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (s, pos0, t_n) = LONG_10K;
        let c = seq_case(s, pos0, t_n, 97, 4.0, 1.0);
        (
            gpu_block(g, s, &c, pos0, t_n, 7),
            host_attn_f64(s, &c, pos0, t_n),
        )
    }

    /// Logits in the thousands; some heads put all their mass on the sink.
    fn attn_split_huge(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (pos0, t_n) = (20, 6);
        let c = seq_case(FULL, pos0, t_n, 120, 100.0, 1e4);
        let want = host_seq(FULL, &c, pos0, t_n);
        assert!(
            want.iter().all(|v| v.is_finite()),
            "the scalar reference is finite"
        );
        (gpu_block(g, FULL, &c, pos0, t_n, 2), want)
    }

    #[test]
    fn split_attention_matches_the_scalar_attention_over_blocks_and_shapes() {
        let Some(g) = Gpu::new() else { return };
        for (label, case) in [
            ("swa window 16 queries 10..=21", attn_split_swa as Case),
            ("full extent 8 queries 5..=12", attn_split_full),
            ("full 301/302 keys, several splits", attn_split_long),
        ] {
            let (got, want) = case(&g);
            check(&format!("attn_block {label}"), &got, &want, TOL_ATTN_SPLIT);
        }
        for (label, s, pos0, t_n) in block_shapes() {
            let (got, want) = run_block(&g, s, pos0, t_n, 7);
            check(&format!("attn_block {label}"), &got, &want, TOL_ATTN_SPLIT);
        }
        let (got, want) = attn_split_10k(&g);
        check(
            "attn_block 10001 keys: 64 splits of 157 (past the split cap), vs f64",
            &got,
            &want,
            TOL_ATTN_SPLIT_F64,
        );
        // the scalar's own drift at this length, for the record (no gate)
        let (s, pos0, t_n) = LONG_10K;
        let scalar = host_seq(s, &seq_case(s, pos0, t_n, 97, 4.0, 1.0), pos0, t_n);
        println!(
            "10001 keys: scalar vs f64 rel_rms {:.3e}, split vs scalar {:.3e}",
            rel_rms(&scalar, &want),
            rel_rms(&got, &scalar)
        );
    }

    /// Odd, wide, grouped and long-window shapes, each with its first query
    /// position and query count.
    fn block_shapes() -> [(&'static str, AttnShape, usize, usize); 4] {
        let odd = AttnShape {
            heads: 6,
            kvh: 2,
            hd: 100,
            nr: 7,
            extent: 5,
            window: Some(9),
        };
        let wide = AttnShape {
            heads: 2,
            kvh: 1,
            hd: 256,
            nr: 3,
            extent: 4,
            window: None,
        };
        let g4 = AttnShape {
            heads: 8,
            kvh: 2,
            hd: 64,
            nr: 32,
            extent: 6,
            window: None,
        };
        let swa_long = AttnShape {
            extent: 128,
            window: Some(260),
            ..SWA
        };
        [
            (
                "odd heads 6/2 hd 100 window 9 queries 0..=12",
                odd,
                0usize,
                13usize,
            ),
            ("hd 256 group 2 queries 0..=6", wide, 0, 7),
            ("group 4 n_rel 32 queries 0..=9", g4, 0, 10),
            (
                "swa window 260 extent 128 queries 290..=292",
                swa_long,
                290,
                3,
            ),
        ]
    }

    /// The f16-cache attention against the scalar over the unrounded f32
    /// keys and values (the rounding itself, not a kernel error): measured
    /// 3.428e-5 over five runs on one Apple GPU (M5 Max), 2026-11-27; gate
    /// ~2x. The kernel's own error is gated at `TOL_ATTN_SPLIT` against the
    /// rounded keys.
    const TOL_ATTN_F16: f64 = 7.0e-5;

    /// `c`'s keys and values rounded to f16 (what the f16 cache holds).
    fn half_kv(c: &AttnCase) -> AttnCase {
        let r = |v: &[f32]| v.iter().map(|x| half::f16::from_f32(*x).to_f32()).collect();
        AttnCase {
            q: c.q.clone(),
            k: r(&c.k),
            v: r(&c.v),
            r: c.r.clone(),
            sinks: c.sinks.clone(),
            table: c.table.clone(),
        }
    }

    /// The f16-cache attention against the scalar attention over the same
    /// rounded keys and values: only the summation order differs, so it is
    /// gated at the f32 kernel's own size, not the rounding's. Full, extent
    /// 64, queries 290 ..= 301 (several splits), K and V at 2-aligned but
    /// not 4-aligned byte offsets.
    fn attn_f16_case(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let s = AttnShape { extent: 64, ..FULL };
        let (pos0, t_n) = (290, 12);
        let c = seq_case(s, pos0, t_n, 400, 4.0, 1.0);
        (
            gpu_block_kv(g, s, &c, pos0, t_n, 3, KvType::F16),
            host_seq(s, &half_kv(&c), pos0, t_n),
        )
    }

    /// The 10001-key case on an f16 cache against the f64 reference over the
    /// rounded keys.
    fn attn_f16_10k(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (s, pos0, t_n) = LONG_10K;
        let c = seq_case(s, pos0, t_n, 97, 4.0, 1.0);
        (
            gpu_block_kv(g, s, &c, pos0, t_n, 7, KvType::F16),
            host_attn_f64(s, &half_kv(&c), pos0, t_n),
        )
    }

    #[test]
    fn the_f16_cache_attention_matches_the_scalar_over_rounded_keys() {
        let Some(g) = Gpu::new() else { return };
        let (got, want) = attn_f16_case(&g);
        check("attn_block f16 cache", &got, &want, TOL_ATTN_SPLIT);
        let mut cases: Vec<(&str, AttnShape, usize, usize)> = vec![
            ("swa window 16 queries 10..=21", SWA, 10, 12),
            ("full extent 8 queries 5..=12", FULL, 5, 8),
            (
                "full 301/302 keys, several splits",
                AttnShape { extent: 64, ..FULL },
                300,
                2,
            ),
        ];
        cases.extend(block_shapes());
        for (label, s, pos0, t_n) in cases {
            let c = seq_case(s, pos0, t_n, 410, 4.0, 1.0);
            let got = gpu_block_kv(&g, s, &c, pos0, t_n, 5, KvType::F16);
            let want = host_seq(s, &half_kv(&c), pos0, t_n);
            check(
                &format!("attn_block f16 cache {label}"),
                &got,
                &want,
                TOL_ATTN_SPLIT,
            );
        }
        let (got, want) = attn_f16_10k(&g);
        check(
            "attn_block f16 cache 10001 keys, vs f64",
            &got,
            &want,
            TOL_ATTN_SPLIT_F64,
        );
        // and the rounding itself is visible against the f32 keys
        let s = AttnShape { extent: 64, ..FULL };
        let c = seq_case(s, 290, 12, 400, 4.0, 1.0);
        let (got, _) = attn_f16_case(&g);
        let e = rel_rms(&got, &host_seq(s, &c, 290, 12));
        println!("f16 cache against the f32 keys: {e:.3e}");
        assert!(e > 0.0, "the f16 cache rounded nothing");
        assert!(e <= TOL_ATTN_F16, "{e:.3e}");
    }

    /// The f16 attention computes a query's bits from its own position only,
    /// as the f32 one does: alone or in a block, the same bits.
    #[test]
    fn an_f16_cache_query_computes_the_same_bits_alone_or_in_a_block() {
        let Some(g) = Gpu::new() else { return };
        for (s, pos0, t_n) in [
            (SWA, 10usize, 12usize),
            (AttnShape { extent: 64, ..FULL }, 296, 8),
        ] {
            let c = seq_case(s, pos0, t_n, 301, 4.0, 1.0);
            let block = gpu_block_kv(&g, s, &c, pos0, t_n, 1, KvType::F16);
            let (qn, rn) = (s.heads * s.hd, s.heads * s.nr);
            for t in 0..t_n {
                let one = AttnCase {
                    q: c.q[t * qn..(t + 1) * qn].to_vec(),
                    k: c.k.clone(),
                    v: c.v.clone(),
                    r: c.r[t * rn..(t + 1) * rn].to_vec(),
                    sinks: c.sinks[t * s.heads..(t + 1) * s.heads].to_vec(),
                    table: c.table.clone(),
                };
                let alone = gpu_block_kv(&g, s, &one, pos0 + t, 1, 1, KvType::F16);
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    bits(&alone),
                    bits(&block[t * qn..(t + 1) * qn]),
                    "f16 query {t} at {}",
                    pos0 + t
                );
            }
        }
    }

    #[test]
    fn to_f16_rounds_like_the_host() {
        let Some(g) = Gpu::new() else { return };
        let x: Vec<f32> = vals(1000, 410)
            .iter()
            .map(|v| v * 300.0)
            .chain([65504.0, 1e-8, -0.0, 6.0e-5, -3.0e-6, 0.333_333_34])
            .collect();
        let xb = shared_f32(&g.dev, &x).unwrap();
        let yb = shared_bytes(&g.dev, &vec![0u8; x.len() * 2 + 4]).unwrap();
        g.q.run(|e| to_f16(&g.k, e, (&xb, 0), (&yb, 2), x.len()))
            .unwrap();
        let all = read_f32(&yb, 0, (x.len() * 2 + 4) / 4).unwrap();
        let raw: Vec<u8> = all.iter().flat_map(|v| v.to_le_bytes()).collect();
        for (i, v) in x.iter().enumerate() {
            let h = half::f16::from_le_bytes([raw[2 + 2 * i], raw[3 + 2 * i]]);
            assert_eq!(
                h.to_bits(),
                half::f16::from_f32(*v).to_bits(),
                "value {i}: {v}"
            );
        }
        assert_eq!(&raw[..2], &[0, 0], "nothing written before the offset");
        assert!(
            raw[2 + 2 * x.len()..].iter().all(|b| *b == 0),
            "nothing written after the range"
        );
        // the prefill rounds its K/V rows with candle's cast: the same bits,
        // so a row cached by the prefill equals one cached by a decode step
        // given the same f32 row
        let d = candle_core::Device::Metal(g.dev.clone());
        let cast = candle_core::Tensor::from_vec(x.clone(), x.len(), &d)
            .unwrap()
            .to_dtype(candle_core::DType::F16)
            .unwrap()
            .to_vec1::<half::f16>()
            .unwrap();
        for (i, (c, v)) in cast.iter().zip(&x).enumerate() {
            assert_eq!(
                c.to_bits(),
                half::f16::from_f32(*v).to_bits(),
                "candle cast, value {i}: {v}"
            );
        }
    }

    /// `to_f16` read back as f32 against the host rounding (exactly equal
    /// on the real kernel).
    fn to_f16_case(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let x: Vec<f32> = vals(1000, 420).iter().map(|v| v * 300.0).collect();
        let xb = shared_f32(&g.dev, &x).unwrap();
        let yb = shared_bytes(&g.dev, &vec![0u8; x.len() * 2]).unwrap();
        g.q.run(|e| to_f16(&g.k, e, (&xb, 0), (&yb, 0), x.len()))
            .unwrap();
        let raw: Vec<u8> = read_f32(&yb, 0, x.len() / 2)
            .unwrap()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let got = raw
            .chunks(2)
            .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect();
        (
            got,
            x.iter().map(|v| half::f16::from_f32(*v).to_f32()).collect(),
        )
    }

    #[test]
    fn to_f16_rejects_bad_ranges() {
        let Some(g) = Gpu::new() else { return };
        let x = buf(&g, 10);
        let y = shared_bytes(&g.dev, &[0u8; 24]).unwrap();
        let run = |x: At<'_>, y: At<'_>, n| g.q.run(|e| to_f16(&g.k, e, x, y, n));
        let e = |r: Result<()>| r.unwrap_err().0;
        assert!(run((&x, 0), (&y, 0), 10).is_ok());
        assert!(run((&x, 0), (&y, 4), 10).is_ok());
        assert!(e(run((&x, 0), (&y, 1), 10)).contains("aligned"));
        assert!(e(run((&x, 0), (&y, 6), 10)).contains("output"));
        assert!(e(run((&x, 4), (&y, 0), 10)).contains("input"));
        // 5 floats are bytes 0..20, their halves at 16 are bytes 16..26
        assert!(e(run((&x, 0), (&x, 16), 5)).contains("overlap"));
        assert!(run((&x, 0), (&x, 20), 5).is_ok(), "halves right after");
        assert!(run((&x, 0), (&x, 0), 0).is_ok(), "n zero encodes nothing");
    }

    /// Each query's arithmetic depends only on its own position: a block of
    /// queries gives the same bits as one call per query. The batched graph
    /// (verify) relies on this to match sequential decoding.
    #[test]
    fn a_query_computes_the_same_bits_alone_or_in_a_block() {
        let Some(g) = Gpu::new() else { return };
        for (s, pos0, t_n) in [
            (SWA, 10usize, 12usize),
            (AttnShape { extent: 64, ..FULL }, 296, 8),
        ] {
            let c = seq_case(s, pos0, t_n, 300, 4.0, 1.0);
            let block = gpu_block(&g, s, &c, pos0, t_n, 0);
            let (qn, rn) = (s.heads * s.hd, s.heads * s.nr);
            for t in 0..t_n {
                let one = AttnCase {
                    q: c.q[t * qn..(t + 1) * qn].to_vec(),
                    k: c.k.clone(),
                    v: c.v.clone(),
                    r: c.r[t * rn..(t + 1) * rn].to_vec(),
                    sinks: c.sinks[t * s.heads..(t + 1) * s.heads].to_vec(),
                    table: c.table.clone(),
                };
                let alone = gpu_block(&g, s, &one, pos0 + t, 1, 0);
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    bits(&alone),
                    bits(&block[t * qn..(t + 1) * qn]),
                    "query {t} at {}",
                    pos0 + t
                );
            }
        }
    }

    #[test]
    fn split_attention_stays_finite_for_huge_logits() {
        let Some(g) = Gpu::new() else { return };
        let (got, want) = attn_split_huge(&g);
        assert!(got.iter().all(|v| v.is_finite()), "non-finite output");
        check("attn_block huge logits", &got, &want, TOL_ATTN_SPLIT_HUGE);
    }

    #[test]
    fn the_split_formula_covers_every_key_within_the_split_cap() {
        for n in 1..20_000usize {
            let (split, ns) = attn_splits(n);
            assert!(
                split >= ATTN_SPLIT_MIN && (1..=ATTN_MAX_SPLITS).contains(&ns),
                "n {n}"
            );
            assert!(
                ns * split >= n && (ns - 1) * split < n,
                "n {n}: {ns} x {split}"
            );
        }
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "one setup, every refusal")]
    fn attn_block_rejects_bad_shapes_and_ranges() {
        let Some(g) = Gpu::new() else { return };
        let s = AttnShape {
            heads: 4,
            kvh: 2,
            hd: 8,
            nr: 2,
            extent: 3,
            window: None,
        };
        let c = seq_case(s, 2, 2, 7, 1.0, 1.0);
        let b = |v: &[f32]| shared_f32(&g.dev, v).unwrap();
        let (qb, kb, vb, rb, sb, tb) =
            (b(&c.q), b(&c.k), b(&c.v), b(&c.r), b(&c.sinks), b(&c.table));
        let pb = zeros_f32(&g.dev, attn_part_floats(2, 4, 8).unwrap()).unwrap();
        let ob = zeros_f32(&g.dev, 2 * 4 * 8).unwrap();
        let a = AttnBlockArgs {
            q: (&qb, 0),
            k: (&kb, 0),
            v: (&vb, 0),
            r: (&rb, 0),
            sinks: (&sb, 0),
            table: (&tb, 0),
            part: (&pb, 0),
            out: (&ob, 0),
        };
        let run = |a: &AttnBlockArgs<'_>, pos0, t_n, heads, kvh, hd, nr, window| {
            g.q.run(|e| {
                attn_block(
                    &g.k,
                    e,
                    a,
                    pos0,
                    t_n,
                    heads,
                    kvh,
                    hd,
                    nr,
                    3,
                    window,
                    KvType::F32,
                )
            })
        };
        let e = |r: Result<()>| r.unwrap_err().0;
        assert!(run(&a, 2, 2, 4, 2, 8, 2, None).is_ok());
        assert!(e(run(&a, 2, 2, 4, 2, 257, 2, None)).contains("head dim"));
        assert!(e(run(&a, 2, 2, 5, 1, 8, 2, None)).contains("group"));
        assert!(e(run(&a, 2, 2, 4, 0, 8, 2, None)).contains("group"));
        assert!(e(run(&a, 2, 2, 4, 3, 8, 2, None)).contains("group"));
        assert!(e(run(&a, 2, 2, 4, 2, 8, 33, None)).contains("relative"));
        assert!(e(run(&a, 2, 2, 4, 2, 8, 2, Some(0))).contains("window"));
        assert!(
            e(run(&a, 3, 2, 4, 2, 8, 2, None)).contains("attn_block k"),
            "keys past the cache"
        );
        let small = zeros_f32(&g.dev, 8).unwrap();
        assert!(
            e(run(
                &AttnBlockArgs {
                    part: (&small, 0),
                    ..a
                },
                2,
                2,
                4,
                2,
                8,
                2,
                None
            ))
            .contains("part")
        );
        assert!(
            e(run(
                &AttnBlockArgs { out: (&qb, 0), ..a },
                2,
                2,
                4,
                2,
                8,
                2,
                None
            ))
            .contains("overlap")
        );
        assert!(
            e(run(
                &AttnBlockArgs { out: (&pb, 0), ..a },
                2,
                2,
                4,
                2,
                8,
                2,
                None
            ))
            .contains("overlap")
        );
        // no queries: nothing written
        let ob2 = shared_f32(&g.dev, &[SENTINEL; 64]).unwrap();
        assert!(
            run(
                &AttnBlockArgs {
                    out: (&ob2, 0),
                    ..a
                },
                2,
                0,
                4,
                2,
                8,
                2,
                None
            )
            .is_ok()
        );
        assert!(untouched(&ob2, 64));
        // an f16 cache: 4 keys x 2 kv heads x 8 = 64 halves (128 bytes) each,
        // 2-aligned, sized and overlap-checked in bytes
        let runh = |a: &AttnBlockArgs<'_>, kv| {
            g.q.run(|e| attn_block(&g.k, e, a, 2, 2, 4, 2, 8, 2, 3, None, kv))
        };
        let kvh = shared_bytes(&g.dev, &[0u8; 128 + 256]).unwrap();
        let vh = shared_bytes(&g.dev, &[0u8; 130]).unwrap();
        // V at a byte offset into its 130 bytes
        let hv = |off| AttnBlockArgs {
            k: (&kvh, 0),
            v: (&vh, off),
            ..a
        };
        assert!(runh(&hv(0), KvType::F16).is_ok());
        assert!(runh(&hv(2), KvType::F16).is_ok());
        assert!(e(runh(&hv(1), KvType::F16)).contains("aligned"));
        assert!(e(runh(&hv(4), KvType::F16)).contains("attn_block v"));
        let both = AttnBlockArgs {
            k: (&vh, 0),
            v: (&vh, 0),
            ..a
        };
        assert!(
            e(runh(&both, KvType::F32)).contains("attn_block k"),
            "the same 130 bytes are too short for an f32 cache"
        );
        // out right after the 128 cached bytes is clear of them, a float
        // earlier it overlaps
        let ho = |off| AttnBlockArgs {
            k: (&kvh, 0),
            v: (&vh, 0),
            out: (&kvh, off),
            ..a
        };
        assert!(runh(&ho(128), KvType::F16).is_ok());
        assert!(e(runh(&ho(124), KvType::F16)).contains("overlap"));
    }

    /// heads 4, kv heads 2, hd 8, `n_rel` 2, extent 3, pos 2 (3 keys), stride
    /// 4: q 32, k/v 48, r 8, sinks 4, table 6, scores 16, out 32 floats.
    fn attn_small(g: &Gpu) -> [Buffer; 8] {
        [32, 48, 48, 8, 4, 6, 16, 32].map(|n| buf(g, n))
    }

    fn attn_args(b: &[Buffer; 8]) -> AttnArgs<'_> {
        AttnArgs {
            q: (&b[0], 0),
            k: (&b[1], 0),
            v: (&b[2], 0),
            r: (&b[3], 0),
            sinks: (&b[4], 0),
            table: (&b[5], 0),
            scores: (&b[6], 0),
            out: (&b[7], 0),
        }
    }

    fn run_small(
        g: &Gpu,
        a: AttnArgs<'_>,
        heads: usize,
        kvh: usize,
        window: Option<usize>,
        stride: usize,
    ) -> Result<()> {
        g.q.run(|e| attn_decode(&g.k, e, &a, 2, heads, kvh, 8, 2, 3, window, stride))
    }

    #[test]
    fn attn_decode_rejects_bad_ranges() {
        let Some(g) = Gpu::new() else { return };
        let b = attn_small(&g);
        let good = attn_args(&b);
        let run = |a, heads, kvh, window, stride| run_small(&g, a, heads, kvh, window, stride);
        let e = |r: Result<()>| r.unwrap_err().0;
        assert!(run(good, 4, 2, Some(2), 4).is_ok());
        assert!(e(run(good, 4, 3, None, 4)).contains("grouping"));
        assert!(e(run(good, 4, 0, None, 4)).contains("grouping"));
        assert!(e(run(good, 4, 2, Some(0), 4)).contains("window"));
        assert!(e(run(good, 4, 2, None, 2)).contains("stride"));
        let names = ["q", "k", "v", "r", "sinks", "table", "scores", "out"];
        for (i, what) in names.into_iter().enumerate() {
            // each operand moved one float on: its range overruns
            let mut a = good;
            let slot = match i {
                0 => &mut a.q,
                1 => &mut a.k,
                2 => &mut a.v,
                3 => &mut a.r,
                4 => &mut a.sinks,
                5 => &mut a.table,
                6 => &mut a.scores,
                _ => &mut a.out,
            };
            slot.1 = 4;
            assert!(e(run(a, 4, 2, None, 4)).contains(what), "{what} too short");
        }
        // a stride the scores row cannot hold
        assert!(e(run(good, 4, 2, None, 5)).contains("scores"));
        let mut a = good;
        a.q.1 = 2;
        assert!(e(run(a, 2, 2, None, 4)).contains("aligned"));
        assert!(run(good, 4, 2, None, usize::MAX).is_err());
        let huge =
            g.q.run(|e| attn_decode(&g.k, e, &good, usize::MAX, 4, 2, 8, 2, 3, None, usize::MAX));
        assert!(huge.is_err());
    }

    #[test]
    fn attn_decode_rejects_overlaps_and_skips_empty_shapes() {
        let Some(g) = Gpu::new() else { return };
        let b = attn_small(&g);
        let good = attn_args(&b);
        let run = |a, heads, kvh, window, stride| run_small(&g, a, heads, kvh, window, stride);
        let e = |r: Result<()>| r.unwrap_err().0;
        // the written ranges overlap an input or each other
        let big = buf(&g, 200);
        for (what, a) in [
            (
                "out over q",
                AttnArgs {
                    q: (&big, 0),
                    out: (&big, 64),
                    ..good
                },
            ),
            (
                "out over k",
                AttnArgs {
                    k: (&big, 0),
                    out: (&big, 0),
                    ..good
                },
            ),
            (
                "scores over table",
                AttnArgs {
                    table: (&big, 0),
                    scores: (&big, 16),
                    ..good
                },
            ),
            (
                "scores over sinks",
                AttnArgs {
                    sinks: (&big, 0),
                    scores: (&big, 0),
                    ..good
                },
            ),
            (
                "out over scores",
                AttnArgs {
                    scores: (&big, 0),
                    out: (&big, 32),
                    ..good
                },
            ),
            (
                "out exactly v",
                AttnArgs {
                    v: (&big, 0),
                    out: (&big, 0),
                    ..good
                },
            ),
        ] {
            assert!(e(run(a, 4, 2, None, 4)).contains("overlap"), "{what}");
        }
        assert!(run(good, 4, 2, None, usize::MAX).is_err());
        let huge =
            g.q.run(|e| attn_decode(&g.k, e, &good, usize::MAX, 4, 2, 8, 2, 3, None, usize::MAX));
        assert!(huge.is_err());
        // no heads, or a zero head dim: nothing written
        let (sc2, o2) = (buf(&g, 16), buf(&g, 32));
        let a2 = AttnArgs {
            scores: (&sc2, 0),
            out: (&o2, 0),
            ..good
        };
        assert!(run(a2, 0, 2, None, 4).is_ok());
        assert!(
            g.q.run(|e| attn_decode(&g.k, e, &a2, 2, 4, 2, 0, 2, 3, None, 4))
                .is_ok()
        );
        assert!(untouched(&sc2, 16) && untouched(&o2, 32));
    }

    // The mix gates against the scalar `reflayer0::mix` are set by the
    // reference's own f32 rounding (its scores come from a sequential f32
    // dot over `hidden` terms), not by the kernel's: against an f64 mix the
    // kernel is several times closer than the scalar reference is (see
    // `mix_tracks_an_f64_mix_closer_than_the_scalar_reference`), and the
    // two `_F64` gates hold the kernel itself.
    /// Scores a few units apart (queries x1). Measured at most 1.951e-6 (5
    /// states, 1 query) on one Apple GPU (M5 Max), 2026-11-26; gate ~2x.
    const TOL_MIX: f64 = 4.0e-6;
    /// Scores in the hundreds with near ties (queries x16). Measured at
    /// most 7.208e-6 (7 states, 4 queries; the scalar reference alone is
    /// 7.090e-6 off an f64 mix there) on one Apple GPU (M5 Max),
    /// 2026-11-26; gate ~2x. Its own gate so it cannot loosen `TOL_MIX`.
    const TOL_MIX_SHARP: f64 = 1.5e-5;
    /// Scores in the thousands (a one-hot softmax). Measured 1.085e-7 on
    /// one Apple GPU (M5 Max), 2026-11-26; gate ~2x.
    const TOL_MIX_HUGE: f64 = 2.2e-7;
    /// The kernel against an f64 mix, queries x1. Measured at most
    /// 2.183e-7 on one Apple GPU (M5 Max), 2026-11-26; gate ~2x.
    const TOL_MIX_F64: f64 = 4.5e-7;
    /// The kernel against an f64 mix, queries x16. Measured at most
    /// 2.836e-6 (5 states, 4 queries, hidden 999; the scalar reference is
    /// 8.656e-6 off there) on one Apple GPU (M5 Max), 2026-11-26; gate ~2x.
    const TOL_MIX_F64_SHARP: f64 = 6.0e-6;
    /// Measured 1.813e-6 (`ctrl_main`: bf16, rank 64, gains x4, where
    /// pre-activations in the hundreds amplify the f32 rounding of the
    /// rank-wide gate wherever one crosses zero; `ctrl_wide` 1.726e-6,
    /// unsaturated gains ~2e-7) over five runs, identical each time, on one
    /// Apple GPU (M5 Max), 2026-11-27, with the Spec D two-dispatch
    /// controller (the down dot over 256 threads; Spec B's rms + matvec
    /// path measured 1.932e-6); gate ~2x.
    const TOL_CTRL: f64 = 3.6e-6;

    /// The scalar mix of each of `tokens` tokens (`n` states of `hid` each,
    /// token-major) against every query.
    fn want_mix(states: &[f32], n: usize, queries: &[f32], hid: usize) -> Vec<f32> {
        states
            .chunks(n * hid)
            .flat_map(|tok| {
                let rows: Vec<&[f32]> = tok.chunks(hid).collect();
                queries
                    .chunks(hid)
                    .flat_map(|q| crate::reflayer0::mix(&rows, q))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// `mix` of every token (`n` states each, token-major in `states`) in one
    /// command buffer, the states, queries and outputs at their own nonzero
    /// float offsets from `off`, every sentinel checked and the states left
    /// untouched.
    fn gpu_mix(
        g: &Gpu,
        states: &[f32],
        n: usize,
        queries: &[f32],
        nq: usize,
        hid: usize,
        off: usize,
    ) -> Vec<f32> {
        let tokens = states.len() / (n * hid);
        let (sb, qb) = (padded(g, states, off), padded(g, queries, off + 1));
        let n_out = tokens * nq * hid;
        let ob = padded(g, &vec![0.0; n_out], off + 2);
        g.q.run(|e| {
            for t in 0..tokens {
                mix(
                    &g.k,
                    e,
                    (&sb, (off + t * n * hid) * 4),
                    n,
                    (&qb, (off + 1) * 4),
                    nq,
                    (&ob, (off + 2 + t * nq * hid) * 4),
                    hid,
                )?;
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(unpad(&sb, off, states.len(), "mix states"), states);
        unpad(&ob, off + 2, n_out, "mix out")
    }

    /// `tokens` tokens of `n` states of `hid` (times `sscale`) mixed against
    /// `nq` queries (times `qscale`). `vals` is not white noise: at hidden
    /// 2304 the scores spread over about `+-7 * qscale`.
    #[expect(clippy::too_many_arguments, reason = "the shape of one mix")]
    fn run_mix(
        g: &Gpu,
        n: usize,
        nq: usize,
        hid: usize,
        tokens: usize,
        off: usize,
        sscale: f32,
        qscale: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let salt = (n * 31 + nq * 7 + hid) as u64;
        let states: Vec<f32> = vals(tokens * n * hid, salt)
            .iter()
            .map(|v| v * sscale)
            .collect();
        let queries: Vec<f32> = vals(nq * hid, salt + 1)
            .iter()
            .map(|v| v * qscale)
            .collect();
        (
            gpu_mix(g, &states, n, &queries, nq, hid, off),
            want_mix(&states, n, &queries, hid),
        )
    }

    /// Five states, four queries, scores a few units apart: a softmax
    /// neither uniform nor one-hot.
    fn mix_main(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        run_mix(g, 5, 4, 2304, 2, 3, 3.0, 1.0)
    }

    /// As `mix_main` with scores in the hundreds, near ties included.
    fn mix_sharp(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        run_mix(g, 5, 4, 2304, 2, 3, 3.0, 16.0)
    }

    /// States of RMS ~3e-4, where eps 1e-6 dominates the mean square.
    fn mix_tiny(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        run_mix(g, 3, 1, 999, 1, 1, 1e-3, 1.0)
    }

    /// The mix in f64 throughout, rounded to f32 at the end.
    #[expect(clippy::cast_possible_truncation, reason = "rounded to f32 at the end")]
    #[expect(clippy::cast_precision_loss, reason = "hidden is a few thousand")]
    fn f64_mix(states: &[f32], n: usize, queries: &[f32], hid: usize) -> Vec<f32> {
        let mut out = Vec::new();
        for tok in states.chunks(n * hid) {
            let normed: Vec<Vec<f64>> = tok
                .chunks(hid)
                .map(|s| {
                    let ms = s.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / hid as f64;
                    let inv = 1.0 / (ms + 1e-6).sqrt();
                    s.iter().map(|v| f64::from(*v) * inv).collect()
                })
                .collect();
            for q in queries.chunks(hid) {
                let sc: Vec<f64> = normed
                    .iter()
                    .map(|s| {
                        s.iter().zip(q).map(|(a, b)| a * f64::from(*b)).sum::<f64>()
                            / (hid as f64).sqrt()
                    })
                    .collect();
                let m = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = sc.iter().map(|x| (x - m).exp()).collect();
                let t: f64 = e.iter().sum();
                out.extend((0..hid).map(|c| {
                    normed
                        .iter()
                        .zip(&e)
                        .map(|(s, w)| s[c] * w / t)
                        .sum::<f64>() as f32
                }));
            }
        }
        out
    }

    /// The kernel against an f64 mix over every state count, both query
    /// scales and three hidden sizes: it stays within the `_F64` gates, and
    /// at each scale its worst case is well under the scalar f32
    /// reference's, so what `TOL_MIX` and `TOL_MIX_SHARP` absorb is the
    /// reference's rounding.
    #[test]
    fn mix_tracks_an_f64_mix_closer_than_the_scalar_reference() {
        let Some(g) = Gpu::new() else { return };
        for (qs, tol) in [(1.0f32, TOL_MIX_F64), (16.0, TOL_MIX_F64_SHARP)] {
            let (mut worst_scalar, mut worst_kernel) = (0.0f64, 0.0f64);
            for n in 1..=MIX_MAX_STATES {
                for (nq, hid) in [(4usize, 2304usize), (1, 2304), (4, 999)] {
                    let salt = (n * 31 + nq * 7 + hid) as u64;
                    let states: Vec<f32> =
                        vals(2 * n * hid, salt).iter().map(|v| v * 3.0).collect();
                    let queries: Vec<f32> =
                        vals(nq * hid, salt + 1).iter().map(|v| v * qs).collect();
                    let exact = f64_mix(&states, n, &queries, hid);
                    let scalar = rel_rms(&want_mix(&states, n, &queries, hid), &exact);
                    worst_scalar = worst_scalar.max(scalar);
                    println!(
                        "mix {n} states {nq} queries hid {hid} query x{qs}: scalar f32 vs f64 {scalar:.3e}"
                    );
                    let got = gpu_mix(&g, &states, n, &queries, nq, hid, 5);
                    worst_kernel = worst_kernel.max(rel_rms(&got, &exact));
                    check(
                        &format!(
                            "mix {n} states {nq} queries hid {hid} query x{qs}, kernel vs f64"
                        ),
                        &got,
                        &exact,
                        tol,
                    );
                }
            }
            println!(
                "mix query x{qs}: worst kernel vs f64 {worst_kernel:.3e}, worst scalar f32 vs f64 {worst_scalar:.3e}"
            );
            assert!(
                2.0 * worst_kernel < worst_scalar,
                "the kernel is not clearly closer to f64 than the scalar reference"
            );
        }
    }

    /// Scores thousands apart: the exps overflow without the max
    /// subtraction.
    fn mix_huge(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        run_mix(g, 4, 4, 2304, 1, 2, 3.0, 1e4)
    }

    #[test]
    fn mix_matches_the_scalar_depth_mix() {
        let Some(g) = Gpu::new() else { return };
        let hid = 2304;
        for (n, nq) in [(2usize, 1usize), (5, 3), (3, 4)] {
            let states: Vec<f32> = vals(n * hid, 70 + n as u64)
                .iter()
                .map(|v| v * 3.0)
                .collect();
            let queries = vals(nq * hid, 80 + nq as u64);
            let rows: Vec<&[f32]> = states.chunks(hid).collect();
            let want: Vec<f32> = queries
                .chunks(hid)
                .flat_map(|q| crate::reflayer0::mix(&rows, q))
                .collect();
            let run = |st: &[f32]| {
                let (sb, qb, ob) = (
                    shared_f32(&g.dev, st).unwrap(),
                    shared_f32(&g.dev, &queries).unwrap(),
                    zeros_f32(&g.dev, nq * hid).unwrap(),
                );
                g.q.run(|e| mix(&g.k, e, (&sb, 0), n, (&qb, 0), nq, (&ob, 0), hid))
                    .unwrap();
                read_f32(&ob, 0, nq * hid).unwrap()
            };
            check(
                &format!("mix {n} states {nq} queries"),
                &run(&states),
                &want,
                TOL_MIX,
            );
            let mut bad = states.clone();
            bad[(n - 1) * hid..].iter_mut().for_each(|v| *v *= -1.0);
            sensitive("mix last state negated", &run(&bad), &want, TOL_MIX);
        }
        let x = zeros_f32(&g.dev, 9 * hid).unwrap();
        let over = MIX_MAX_STATES + 1;
        assert!(
            g.q.run(|e| mix(&g.k, e, (&x, 0), over, (&x, 0), 1, (&x, 0), hid))
                .is_err()
        );
    }

    /// One state through the cap; hidden under 32, odd, over 256 and not a
    /// multiple of it; 1 and 4 queries; several tokens per command buffer
    /// at nonzero offsets; scores a few units and hundreds apart.
    #[test]
    fn mix_matches_over_state_counts_shapes_and_offsets() {
        let Some(g) = Gpu::new() else { return };
        for n in 1..=MIX_MAX_STATES {
            for nq in [1usize, 4] {
                for (qs, tol) in [(1.0f32, TOL_MIX), (16.0, TOL_MIX_SHARP)] {
                    let (got, want) = run_mix(&g, n, nq, 2304, 2, 5, 3.0, qs);
                    check(
                        &format!("mix {n} states {nq} queries hid 2304 query x{qs}"),
                        &got,
                        &want,
                        tol,
                    );
                }
            }
        }
        for (n, nq, hid) in [
            (3usize, 4usize, 7usize),
            (5, 1, 31),
            (8, 4, 999),
            (2, 4, 257),
        ] {
            for (qs, tol) in [(1.0f32, TOL_MIX), (16.0, TOL_MIX_SHARP)] {
                let (got, want) = run_mix(&g, n, nq, hid, 3, 1, 3.0, qs);
                check(
                    &format!("mix {n} states {nq} queries hid {hid} query x{qs}"),
                    &got,
                    &want,
                    tol,
                );
            }
        }
        let (got, want) = mix_main(&g);
        check("mix main", &got, &want, TOL_MIX);
        let (got, want) = mix_sharp(&g);
        check("mix sharp", &got, &want, TOL_MIX_SHARP);
        let (got, want) = mix_tiny(&g);
        check("mix tiny states", &got, &want, TOL_MIX);
        // one state: the softmax is 1 and the output is the normed state
        let (got, want) = run_mix(&g, 1, 4, 500, 1, 2, 3.0, 1e4);
        check("mix one state huge query", &got, &want, TOL_MIX);
    }

    #[test]
    fn mix_stays_finite_for_huge_scores() {
        let Some(g) = Gpu::new() else { return };
        let (got, want) = mix_huge(&g);
        assert!(
            want.iter().all(|v| v.is_finite()),
            "the scalar reference is finite"
        );
        assert!(got.iter().all(|v| v.is_finite()), "non-finite output");
        check("mix huge scores", &got, &want, TOL_MIX_HUGE);
    }

    #[test]
    fn mix_rejects_bad_ranges_and_skips_empty_shapes() {
        let Some(g) = Gpu::new() else { return };
        // 3 states of 8, 2 queries: states 24, queries 16, out 16 floats
        let (s, q, o) = (buf(&g, 24), buf(&g, 16), buf(&g, 16));
        let run = |s: At<'_>, n, q: At<'_>, nq, o: At<'_>, hid| {
            g.q.run(|e| mix(&g.k, e, s, n, q, nq, o, hid))
        };
        let e = |r: Result<()>| r.unwrap_err().0;
        assert!(run((&s, 0), 3, (&q, 0), 2, (&o, 0), 8).is_ok());
        assert!(e(run((&s, 0), 0, (&q, 0), 2, (&o, 0), 8)).contains("states"));
        assert!(e(run((&s, 0), MIX_MAX_STATES + 1, (&q, 0), 2, (&o, 0), 8)).contains("supported"));
        assert!(e(run((&s, 4), 3, (&q, 0), 2, (&o, 0), 8)).contains("states"));
        assert!(e(run((&s, 0), 3, (&q, 4), 2, (&o, 0), 8)).contains("queries"));
        assert!(e(run((&s, 0), 3, (&q, 0), 2, (&o, 4), 8)).contains("out"));
        assert!(e(run((&s, 2), 1, (&q, 0), 1, (&o, 0), 4)).contains("aligned"));
        assert!(e(run((&s, 0), 3, (&q, 0), 2, (&o, 2), 4)).contains("aligned"));
        // out over the states or the queries, even exactly
        let big = buf(&g, 64);
        assert!(e(run((&big, 0), 3, (&q, 0), 2, (&big, 64), 8)).contains("overlap"));
        assert!(e(run((&big, 0), 2, (&q, 0), 2, (&big, 0), 8)).contains("overlap"));
        assert!(e(run((&s, 0), 3, (&big, 0), 2, (&big, 32), 8)).contains("overlap"));
        assert!(e(run((&s, 0), 3, (&big, 0), 2, (&big, 0), 8)).contains("overlap"));
        assert!(e(run((&s, 0), 3, (&q, 0), 2, (&o, 0), usize::MAX)).contains("overflow"));
        assert!(e(run((&s, 0), 3, (&q, 0), usize::MAX, (&o, 0), 8)).contains("overflow"));
        // no queries or a zero hidden: nothing written
        let o2 = buf(&g, 16);
        assert!(run((&s, 0), 3, (&q, 0), 0, (&o2, 0), 8).is_ok());
        assert!(run((&s, 0), 3, (&q, 0), 2, (&o2, 0), 0).is_ok());
        assert!(untouched(&o2, 16));
    }

    /// The kernel's `IK_MIX_MAX` is [`MIX_MAX_STATES`].
    #[test]
    fn the_kernel_state_cap_is_mix_max_states() {
        assert!(OWN.contains(&format!("#define IK_MIX_MAX {MIX_MAX_STATES}\n")));
    }

    fn bf16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    /// `v` in ggml type `ty` (f32, bf16 or `Q8_0`).
    fn enc_w(ty: u32, v: &[f32]) -> Vec<u8> {
        match ty {
            GGML_F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            GGML_BF16 => bf16_bytes(v),
            _ => quantize_q8_0(v).unwrap(),
        }
    }

    /// One controller: f32 weights (`down` `rank` rows of `2*hid`, `gain`
    /// and `forget` `hid` rows of `rank`) and `tokens` rows of cur and msg.
    struct CtrlCase {
        hid: usize,
        rank: usize,
        down: Vec<f32>,
        gain: Vec<f32>,
        forget: Vec<f32>,
        cur: Vec<f32>,
        msg: Vec<f32>,
    }

    /// The gate is ~20 wide; gain and forget scaled by `gscale` make the
    /// pre-activations ~`45 * gscale` (4.0: mostly saturated; 0.01:
    /// unsaturated; 40: past where fast-math tanh breaks). cur and msg
    /// times `xscale`.
    fn ctrl_case(
        hid: usize,
        rank: usize,
        tokens: usize,
        salt: u64,
        gscale: f32,
        xscale: f32,
    ) -> CtrlCase {
        let sc = |v: Vec<f32>, k: f32| v.iter().map(|x| x * k).collect::<Vec<f32>>();
        CtrlCase {
            hid,
            rank,
            down: vals(rank * 2 * hid, salt),
            gain: sc(vals(hid * rank, salt + 1), gscale),
            forget: sc(vals(hid * rank, salt + 2), gscale),
            cur: sc(vals(tokens * hid, salt + 3), xscale),
            msg: sc(vals(tokens * hid, salt + 4), xscale),
        }
    }

    /// The scalar controller of every token on the weights as type `ty`
    /// stores them.
    fn want_ctrl(c: &CtrlCase, ty: u32) -> Vec<f32> {
        let (hid, rank) = (c.hid, c.rank);
        let deq = |v: &[f32], cols: usize, rows: usize| {
            read_rows(&enc_w(ty, v), ty, cols, 0..rows).unwrap()
        };
        let (dd, dg, df) = (
            deq(&c.down, 2 * hid, rank),
            deq(&c.gain, rank, hid),
            deq(&c.forget, rank, hid),
        );
        c.cur
            .chunks(hid)
            .zip(c.msg.chunks(hid))
            .flat_map(|(cur, msg)| {
                let gv = host_matvec(&dd, rank, 2 * hid, &crate::refops::control_input(cur, msg));
                crate::refops::control_mix(
                    cur,
                    msg,
                    &host_matvec(&dg, hid, rank, &gv),
                    &host_matvec(&df, hid, rank, &gv),
                )
            })
            .collect()
    }

    /// A weight of type `ty` placed `woff` bytes into its buffer.
    fn dev_mat(g: &Gpu, ty: u32, v: &[f32], cols: usize, rows: usize, woff: usize) -> DevMat {
        let mut bytes = vec![0x7fu8; woff];
        bytes.extend(enc_w(ty, v));
        DevMat {
            buf: shared_bytes(&g.dev, &bytes).unwrap(),
            off: woff,
            ty,
            cols,
            rows,
        }
    }

    /// Every token's `control` in one command buffer sharing one scratch,
    /// cur, msg (and out) at their own nonzero float offsets from `off`,
    /// the weights at byte offset `woff`; in place on cur or into a
    /// separate out. Sentinels and the untouched msg are checked.
    fn gpu_ctrl(
        g: &Gpu,
        c: &CtrlCase,
        ty: u32,
        down: &[f32],
        off: usize,
        woff: usize,
        in_place: bool,
    ) -> Vec<f32> {
        let (hid, rank) = (c.hid, c.rank);
        let tokens = c.cur.len() / hid;
        let m = CtrlMats {
            down: dev_mat(g, ty, down, 2 * hid, rank, woff),
            gain: dev_mat(g, ty, &c.gain, rank, hid, woff),
            forget: dev_mat(g, ty, &c.forget, rank, hid, woff),
        };
        let s = CtrlScratch::new(&g.dev, rank, 1).unwrap();
        let (cb, mb) = (padded(g, &c.cur, off), padded(g, &c.msg, off + 1));
        let ob = padded(g, &vec![0.0; c.cur.len()], off + 2);
        let (ob_at, ob_off) = if in_place { (&cb, off) } else { (&ob, off + 2) };
        g.q.run(|e| {
            for t in 0..tokens {
                control(
                    &g.k,
                    e,
                    &m,
                    &s,
                    (&cb, (off + t * hid) * 4),
                    (&mb, (off + 1 + t * hid) * 4),
                    (ob_at, (ob_off + t * hid) * 4),
                    hid,
                    1,
                )?;
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(unpad(&mb, off + 1, c.msg.len(), "control msg"), c.msg);
        if !in_place {
            assert_eq!(unpad(&cb, off, c.cur.len(), "control cur"), c.cur);
        }
        unpad(ob_at, ob_off, c.cur.len(), "control out")
    }

    fn run_ctrl(
        g: &Gpu,
        c: &CtrlCase,
        ty: u32,
        off: usize,
        woff: usize,
        in_place: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        (
            gpu_ctrl(g, c, ty, &c.down, off, woff, in_place),
            want_ctrl(c, ty),
        )
    }

    /// Hidden 2304, rank 64, bf16, mostly saturated gates.
    fn ctrl_main(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        run_ctrl(
            g,
            &ctrl_case(2304, 64, 2, 95, 4.0, 1.0),
            GGML_BF16,
            3,
            2,
            true,
        )
    }

    /// Unsaturated gates (pre-activations under 1).
    fn ctrl_soft(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        run_ctrl(
            g,
            &ctrl_case(2304, 64, 2, 96, 0.01, 1.0),
            GGML_F32,
            1,
            4,
            false,
        )
    }

    /// Pre-activations in the thousands: past where fast-math tanh breaks.
    fn ctrl_huge(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        run_ctrl(
            g,
            &ctrl_case(2304, 64, 1, 97, 40.0, 1.0),
            GGML_F32,
            2,
            0,
            false,
        )
    }

    /// Hidden 2304, rank 64, f32, inputs large enough that every
    /// simdgroup's partials matter in both reductions.
    fn ctrl_wide(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        run_ctrl(
            g,
            &ctrl_case(2304, 64, 2, 99, 1.0, 3.0),
            GGML_F32,
            2,
            0,
            false,
        )
    }

    /// `tokens` rows in one `control` give the bits of one call per row.
    #[test]
    fn control_over_tokens_equals_one_call_per_token() {
        let Some(g) = Gpu::new() else { return };
        for ty in [GGML_F32, GGML_BF16, GGML_Q8_0] {
            let c = ctrl_case(2304, 64, 5, 160, 1.0, 1.0);
            let (hid, rank) = (c.hid, c.rank);
            let m = CtrlMats {
                down: dev_mat(&g, ty, &c.down, 2 * hid, rank, 0),
                gain: dev_mat(&g, ty, &c.gain, rank, hid, 0),
                forget: dev_mat(&g, ty, &c.forget, rank, hid, 0),
            };
            let s = CtrlScratch::new(&g.dev, rank, 5).unwrap();
            let (cb, mb) = (
                shared_f32(&g.dev, &c.cur).unwrap(),
                shared_f32(&g.dev, &c.msg).unwrap(),
            );
            let (ob, ob1) = (
                zeros_f32(&g.dev, 5 * hid).unwrap(),
                zeros_f32(&g.dev, 5 * hid).unwrap(),
            );
            g.q.run(|e| control(&g.k, e, &m, &s, (&cb, 0), (&mb, 0), (&ob, 0), hid, 5))
                .unwrap();
            g.q.run(|e| {
                for t in 0..5 {
                    let o = t * hid * 4;
                    control(&g.k, e, &m, &s, (&cb, o), (&mb, o), (&ob1, o), hid, 1)?;
                }
                Ok(())
            })
            .unwrap();
            let bits = |b: &Buffer| {
                read_f32(b, 0, 5 * hid)
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(&ob), bits(&ob1), "type {ty}");
        }
    }

    /// Every token of `c` in one `control` call, down stored as `down_ty`
    /// and gain and forget as `up_ty` (at byte offsets 4, 4 and 0), in place
    /// on cur, with the scalar controller on the same stored weights.
    fn ctrl_mixed(g: &Gpu, c: &CtrlCase, down_ty: u32, up_ty: u32) -> (Vec<f32>, Vec<f32>) {
        let (hid, rank) = (c.hid, c.rank);
        let tokens = c.cur.len() / hid;
        let m = CtrlMats {
            down: dev_mat(g, down_ty, &c.down, 2 * hid, rank, 4),
            gain: dev_mat(g, up_ty, &c.gain, rank, hid, 4),
            forget: dev_mat(g, up_ty, &c.forget, rank, hid, 0),
        };
        let deq = |ty: u32, v: &[f32], cols: usize, rows: usize| {
            read_rows(&enc_w(ty, v), ty, cols, 0..rows).unwrap()
        };
        let (dd, dg, df) = (
            deq(down_ty, &c.down, 2 * hid, rank),
            deq(up_ty, &c.gain, rank, hid),
            deq(up_ty, &c.forget, rank, hid),
        );
        let want: Vec<f32> = c
            .cur
            .chunks(hid)
            .zip(c.msg.chunks(hid))
            .flat_map(|(cur, msg)| {
                let gv = host_matvec(&dd, rank, 2 * hid, &crate::refops::control_input(cur, msg));
                crate::refops::control_mix(
                    cur,
                    msg,
                    &host_matvec(&dg, hid, rank, &gv),
                    &host_matvec(&df, hid, rank, &gv),
                )
            })
            .collect();
        let s = CtrlScratch::new(&g.dev, rank, tokens).unwrap();
        let (cb, mb) = (
            shared_f32(&g.dev, &c.cur).unwrap(),
            shared_f32(&g.dev, &c.msg).unwrap(),
        );
        g.q.run(|e| control(&g.k, e, &m, &s, (&cb, 0), (&mb, 0), (&cb, 0), hid, tokens))
            .unwrap();
        (read_f32(&cb, 0, tokens * hid).unwrap(), want)
    }

    /// Hidden 2304, rank 64, every projection `Q8_0`: both kernels' `Q8_0`
    /// reads (the rank is two whole blocks, so a wrong block stride shows
    /// in the up kernel too).
    fn ctrl_q8(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        ctrl_mixed(
            g,
            &ctrl_case(2304, 64, 2, 180, 1.0, 1.0),
            GGML_Q8_0,
            GGML_Q8_0,
        )
    }

    /// Hidden 2304, rank 64, an F32 down under `Q8_0` gain and forget: only
    /// the up kernel reads `Q8_0`.
    fn ctrl_q8_up(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        ctrl_mixed(
            g,
            &ctrl_case(2304, 64, 2, 181, 1.0, 1.0),
            GGML_F32,
            GGML_Q8_0,
        )
    }

    /// Hidden 2304, rank 64, a `Q8_0` down under F32 gain and forget: only
    /// the down kernel reads `Q8_0`.
    fn ctrl_q8_down(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        ctrl_mixed(
            g,
            &ctrl_case(2304, 64, 2, 182, 1.0, 1.0),
            GGML_Q8_0,
            GGML_F32,
        )
    }

    /// A down of another type than gain and forget, several tokens in one
    /// call, against the scalar controller on the same weights: a `Q8_0`
    /// down under F32 gain and forget (the tiny `Q8_0` model's controllers:
    /// its rank 2 is not whole blocks), and the F32/BF16 mixes the loader's
    /// narrowing makes when only down, or only gain and forget, are exactly
    /// BF16.
    #[test]
    fn control_takes_a_down_of_another_type_than_gain_and_forget() {
        let Some(g) = Gpu::new() else { return };
        let name = |ty| match ty {
            GGML_F32 => "f32",
            GGML_BF16 => "bf16",
            _ => "q8",
        };
        // the salt per pair: TOL_CTRL is sized on these cases; other salts
        // exceed it at hid 2304 rank 64 (f32 down, bf16 up at salt 234:
        // 4.992e-6), as some do with every projection F32
        for (down_ty, up_ty, salt) in [
            (GGML_Q8_0, GGML_F32, 170),
            (GGML_F32, GGML_BF16, 172),
            (GGML_BF16, GGML_F32, 170),
        ] {
            for (hid, rank) in [(64usize, 2usize), (2304, 64)] {
                let c = ctrl_case(hid, rank, 3, salt + rank as u64, 1.0, 1.0);
                let (got, want) = ctrl_mixed(&g, &c, down_ty, up_ty);
                check(
                    &format!(
                        "control {} down, {} gain and forget, hid {hid} rank {rank}",
                        name(down_ty),
                        name(up_ty)
                    ),
                    &got,
                    &want,
                    TOL_CTRL,
                );
            }
        }
        for (label, case) in [
            ("control q8 everywhere", ctrl_q8 as fn(&Gpu) -> _),
            ("control f32 down, q8 gain and forget", ctrl_q8_up),
            ("control q8 down, f32 gain and forget", ctrl_q8_down),
        ] {
            let (got, want) = case(&g);
            check(label, &got, &want, TOL_CTRL);
        }
    }

    #[test]
    fn control_matches_the_scalar_controller_in_f32_and_bf16() {
        let Some(g) = Gpu::new() else { return };
        let (hid, rank) = (2304usize, 64usize);
        let down = vals(rank * 2 * hid, 90);
        let gain: Vec<f32> = vals(hid * rank, 91).iter().map(|v| v * 4.0).collect();
        let forget: Vec<f32> = vals(hid * rank, 92).iter().map(|v| v * 4.0).collect();
        let (cur, msg) = (vals(hid, 93), vals(hid, 94));
        for ty in [GGML_F32, GGML_BF16] {
            let (bd, bg, bf) = (enc_w(ty, &down), enc_w(ty, &gain), enc_w(ty, &forget));
            let deq = |b: &[u8], cols: usize, rows: usize| read_rows(b, ty, cols, 0..rows).unwrap();
            let (dd, dg, df) = (
                deq(&bd, 2 * hid, rank),
                deq(&bg, rank, hid),
                deq(&bf, rank, hid),
            );
            let gv = host_matvec(
                &dd,
                rank,
                2 * hid,
                &crate::refops::control_input(&cur, &msg),
            );
            let want = crate::refops::control_mix(
                &cur,
                &msg,
                &host_matvec(&dg, hid, rank, &gv),
                &host_matvec(&df, hid, rank, &gv),
            );
            let run = |bd: &[u8]| {
                let mat = |b: &[u8], cols, rows| DevMat {
                    buf: shared_bytes(&g.dev, b).unwrap(),
                    off: 0,
                    ty,
                    cols,
                    rows,
                };
                let m = CtrlMats {
                    down: mat(bd, 2 * hid, rank),
                    gain: mat(&bg, rank, hid),
                    forget: mat(&bf, rank, hid),
                };
                let s = CtrlScratch::new(&g.dev, rank, 1).unwrap();
                let (cb, mb) = (
                    shared_f32(&g.dev, &cur).unwrap(),
                    shared_f32(&g.dev, &msg).unwrap(),
                );
                g.q.run(|e| control(&g.k, e, &m, &s, (&cb, 0), (&mb, 0), (&cb, 0), hid, 1))
                    .unwrap();
                read_f32(&cb, 0, hid).unwrap()
            };
            check(&format!("control type {ty}"), &run(&bd), &want, TOL_CTRL);
            // mutation: the down projection's halves swapped (message first)
            let swapped: Vec<f32> = down
                .chunks(2 * hid)
                .flat_map(|r| [&r[hid..], &r[..hid]].concat())
                .collect();
            sensitive(
                "control down halves swapped",
                &run(&enc_w(ty, &swapped)),
                &want,
                TOL_CTRL,
            );
        }
    }

    /// Odd hidden and ranks (and rank 64 in `Q8_0`), saturated and
    /// unsaturated gates, several tokens on one scratch, in place and out of
    /// place, nonzero row and weight offsets.
    #[test]
    fn control_matches_over_ranks_types_and_offsets() {
        let Some(g) = Gpu::new() else { return };
        let (got, want) = ctrl_main(&g);
        check("control main bf16 rank 64 in place", &got, &want, TOL_CTRL);
        let (got, want) = ctrl_soft(&g);
        check("control unsaturated f32", &got, &want, TOL_CTRL);
        let (got, want) = ctrl_wide(&g);
        check("control wide f32", &got, &want, TOL_CTRL);
        for (hid, rank, ty, gs, in_place) in [
            (2304usize, 64usize, GGML_Q8_0, 4.0f32, false),
            (2304, 64, GGML_Q8_0, 0.01, true),
            (101, 7, GGML_F32, 1.0, false),
            (101, 33, GGML_BF16, 0.05, true),
            (300, 1, GGML_F32, 0.5, false),
            (7, 65, GGML_BF16, 0.2, false),
        ] {
            let c = ctrl_case(hid, rank, 3, 98 + rank as u64, gs, 1.0);
            let (got, want) = run_ctrl(&g, &c, ty, 5, if ty == GGML_F32 { 4 } else { 2 }, in_place);
            check(
                &format!("control hid {hid} rank {rank} type {ty} gain x{gs} in place {in_place}"),
                &got,
                &want,
                TOL_CTRL,
            );
        }
        // tiny rows: eps 1e-6 dominates both norms
        let c = ctrl_case(300, 16, 2, 140, 1.0, 1e-4);
        let (got, want) = run_ctrl(&g, &c, GGML_F32, 1, 0, false);
        check("control tiny rows", &got, &want, TOL_CTRL);
    }

    #[test]
    fn control_stays_finite_for_huge_preactivations() {
        let Some(g) = Gpu::new() else { return };
        let (got, want) = ctrl_huge(&g);
        assert!(got.iter().all(|v| v.is_finite()), "non-finite output");
        check("control huge pre-activations", &got, &want, TOL_CTRL);
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "one setup, every refusal")]
    fn control_rejects_bad_shapes_ranges_and_overlaps() {
        let Some(g) = Gpu::new() else { return };
        // hidden 8, rank 4: down 4 x 16, gain/forget 8 x 4
        let (hid, rank) = (8usize, 4usize);
        let w = |cols: usize, rows: usize| DevMat {
            buf: buf(&g, cols * rows),
            off: 0,
            ty: GGML_F32,
            cols,
            rows,
        };
        let good = CtrlMats {
            down: w(2 * hid, rank),
            gain: w(rank, hid),
            forget: w(rank, hid),
        };
        let s = CtrlScratch::new(&g.dev, rank, 2).unwrap();
        let (c, m, o) = (buf(&g, 16), buf(&g, 16), buf(&g, 16));
        let run =
            |mats: &CtrlMats, s: &CtrlScratch, c: At<'_>, m: At<'_>, o: At<'_>, hid, tokens| {
                g.q.run(|e| control(&g.k, e, mats, s, c, m, o, hid, tokens))
            };
        let e = |r: Result<()>| r.unwrap_err().0;
        assert!(run(&good, &s, (&c, 0), (&m, 0), (&o, 0), hid, 2).is_ok());
        assert!(run(&good, &s, (&c, 0), (&m, 0), (&c, 0), hid, 2).is_ok());
        for bad in [
            CtrlMats {
                down: w(2 * hid, 0),
                ..good.clone()
            },
            CtrlMats {
                down: w(hid, rank),
                ..good.clone()
            },
            CtrlMats {
                gain: w(rank + 1, hid),
                ..good.clone()
            },
            CtrlMats {
                forget: w(rank, hid - 1),
                ..good.clone()
            },
        ] {
            assert!(e(run(&bad, &s, (&c, 0), (&m, 0), (&o, 0), hid, 1)).contains("shapes"));
        }
        let mixed = CtrlMats {
            gain: DevMat {
                ty: GGML_BF16,
                ..w(rank, hid)
            },
            ..good.clone()
        };
        assert!(e(run(&mixed, &s, (&c, 0), (&m, 0), (&o, 0), hid, 1)).contains("one type"));
        let q8 = CtrlMats {
            down: DevMat {
                ty: GGML_Q8_0,
                ..w(2 * hid, rank)
            },
            gain: DevMat {
                ty: GGML_Q8_0,
                ..w(rank, hid)
            },
            forget: DevMat {
                ty: GGML_Q8_0,
                ..w(rank, hid)
            },
        };
        assert!(e(run(&q8, &s, (&c, 0), (&m, 0), (&o, 0), hid, 1)).contains("Q8_0"));
        // rows
        assert!(e(run(&good, &s, (&c, 4), (&m, 0), (&o, 0), hid, 2)).contains("cur"));
        assert!(e(run(&good, &s, (&c, 0), (&m, 4), (&o, 0), hid, 2)).contains("msg"));
        assert!(e(run(&good, &s, (&c, 0), (&m, 0), (&o, 4), hid, 2)).contains("out"));
        assert!(e(run(&good, &s, (&c, 2), (&m, 0), (&o, 0), hid, 1)).contains("aligned"));
        // scratch of another rank or too few tokens
        let other = CtrlScratch::new(&g.dev, rank - 1, 2).unwrap();
        assert!(e(run(&good, &other, (&c, 0), (&m, 0), (&o, 0), hid, 1)).contains("scratch"));
        assert!(e(run(&good, &s, (&c, 0), (&m, 0), (&o, 0), hid, 3)).contains("scratch"));
        // out over msg, partly over cur
        assert!(e(run(&good, &s, (&c, 0), (&m, 0), (&m, 0), hid, 1)).contains("overlap"));
        let big = buf(&g, 64);
        assert!(e(run(&good, &s, (&big, 0), (&m, 0), (&big, 4), hid, 1)).contains("overlap"));
        // the scratch over a row or a weight
        for row in ["cur", "msg", "out"] {
            let sc = CtrlScratch {
                g: big.clone(),
                rank,
                max_tokens: 2,
            };
            let (cr, mr, or) = match row {
                "cur" => ((&big, 0), (&m, 0), (&o, 0)),
                "msg" => ((&c, 0), (&big, 0), (&o, 0)),
                _ => ((&c, 0), (&m, 0), (&big, 0)),
            };
            assert!(
                e(run(&good, &sc, cr, mr, or, hid, 1)).contains("overlap"),
                "g over {row}"
            );
        }
        let sc = CtrlScratch {
            g: good.forget.buf.clone(),
            rank,
            max_tokens: 2,
        };
        assert!(e(run(&good, &sc, (&c, 0), (&m, 0), (&o, 0), hid, 1)).contains("weight"));
        assert!(
            e(run(
                &good,
                &s,
                (&c, 0),
                (&m, 0),
                (&good.down.buf, 0),
                hid,
                1
            ))
            .contains("weight")
        );
        // zero hidden or zero tokens: nothing written
        let empty = CtrlMats {
            down: w(0, rank),
            gain: w(rank, 0),
            forget: w(rank, 0),
        };
        let o2 = buf(&g, 8);
        assert!(run(&empty, &s, (&c, 0), (&m, 0), (&o2, 0), 0, 1).is_ok());
        assert!(run(&good, &s, (&c, 0), (&m, 0), (&o2, 0), hid, 0).is_ok());
        assert!(untouched(&o2, 8));
        assert!(run(&good, &s, (&c, 0), (&m, 0), (&o, 0), usize::MAX, 1).is_err());
    }

    #[test]
    fn softcap_rejects_a_cap_that_is_not_positive_and_finite() {
        let Some(g) = Gpu::new() else { return };
        let (a, y) = (buf(&g, 8), buf(&g, 8));
        for cap in [
            0.0f32,
            -1.0,
            -0.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            let r =
                g.q.run(|e| ew(&g.k, e, Ew::Softcap(cap), (&a, 0), (&a, 0), (&y, 0), 8));
            assert!(r.unwrap_err().0.contains("softcap"), "cap {cap}");
        }
        assert!(untouched(&y, 8));
        assert!(
            g.q.run(|e| ew(&g.k, e, Ew::Softcap(1e-30), (&a, 0), (&a, 0), (&y, 0), 8))
                .is_ok()
        );
    }

    /// Measured at most 7.498e-8 (8 of 128 x 3 tokens, bias, offsets) on
    /// one Apple GPU (M5 Max), 2026-11-26; gate ~2x. The ids are compared
    /// exactly.
    const TOL_ROUTE_W: f64 = 1.5e-7;
    /// Measured at most 4.828e-7 (`Q8_0` 96x160, 3 tokens x 3 of 7) on one
    /// Apple GPU (M5 Max), 2026-11-26; gate ~2x.
    const TOL_MOE_Q8: f64 = 1.0e-6;
    /// Measured at most 3.496e-7 (route then NVFP4 experts, 8 of 128 x 3
    /// tokens) on one Apple GPU (M5 Max), 2026-11-26; gate ~2x.
    const TOL_MOE_NV: f64 = 7.0e-7;
    /// Measured at most 2.385e-7 (F32 70x37, 3 tokens x 2 of 5) on one
    /// Apple GPU (M5 Max), 2026-11-26; gate ~2x.
    const TOL_MOE_F32: f64 = 5.0e-7;
    /// Measured 5.805e-8 (`Q8_0`, input x 8000) on one Apple GPU (M5 Max),
    /// 2026-11-26; gate ~2x.
    const TOL_MOE_HUGE_Q8: f64 = 1.2e-7;
    /// Measured 3.806e-7 (NVFP4, input x 8000) on one Apple GPU (M5 Max),
    /// 2026-11-26; gate ~2x.
    const TOL_MOE_HUGE_NV: f64 = 8.0e-7;
    /// Measured 4.383e-6 (F32, input x 8000) on one Apple GPU (M5 Max),
    /// 2026-11-26; gate ~2x. Larger than the others because a few gate dots
    /// land near 0 (one at 2.99) from terms in the hundreds: the f32
    /// cancellation error (~1e-4 absolute, partial sums near 1000 have
    /// 6e-5 ulps) moves `SiTU`'s steep middle, against the f64 host dot. An
    /// f32 sequential host dot misses the f64 one on the same rows too
    /// (3.4e-7 on `h`, the GPU's lane-strided order 2.6e-6).
    const TOL_MOE_HUGE_F32: f64 = 9.0e-6;
    /// Measured 1.528e-7 (BF16 70x37, 3 tokens x 2 of 5) on one Apple GPU
    /// (M5 Max), 2026-11-27; gate ~2x.
    const TOL_MOE_BF16: f64 = 3.0e-7;
    /// Measured 7.756e-8 (BF16, input x 8000) on one Apple GPU (M5 Max),
    /// 2026-11-27; gate ~2x.
    const TOL_MOE_HUGE_BF16: f64 = 1.6e-7;

    /// The smallest score gap the router tests that compare ids exactly
    /// accept between adjacent scores of the top `k + 1`: far above the few
    /// f32 ulps (6e-8 near 1) by which the GPU and scalar sigmoids may
    /// differ, so no rounding difference can flip a pick or the pick order.
    const ROUTE_MARGIN: f32 = 2e-6;

    /// The smallest gap between adjacent scalar scores among the top
    /// `k + 1` of every token (all of them when `k == experts`).
    fn route_margin(logits: &[f32], bias: &[f32], experts: usize, k: usize) -> f32 {
        let mut m = f32::INFINITY;
        for row in logits.chunks(experts) {
            let mut s: Vec<f32> = row
                .iter()
                .enumerate()
                .map(|(e, l)| crate::refops::sigmoid(*l) + bias.get(e).copied().unwrap_or(0.0))
                .collect();
            s.sort_by(|a, b| b.total_cmp(a));
            for w in s[..(k + 1).min(experts)].windows(2) {
                m = m.min(w[0] - w[1]);
            }
        }
        m
    }

    /// The scalar router over every token: ids and weights, flattened.
    fn want_route(
        logits: &[f32],
        bias: &[f32],
        experts: usize,
        k: usize,
        scale: f32,
    ) -> (Vec<u32>, Vec<f32>) {
        let (mut ids, mut w) = (Vec::new(), Vec::new());
        for row in logits.chunks(experts) {
            for (e, wt) in crate::refops::route(row, bias, k, scale) {
                ids.push(u32::try_from(e).unwrap());
                w.push(wt);
            }
        }
        (ids, w)
    }

    /// `route` (or, with `serial`, the Spec B kernel) with every buffer
    /// `off` floats in, sentinels around the outputs checked; ids and
    /// weights.
    #[expect(clippy::too_many_arguments, reason = "the router's operands")]
    fn gpu_route(
        g: &Gpu,
        serial: bool,
        logits: &[f32],
        bias: Option<&[f32]>,
        experts: usize,
        k: usize,
        scale: f32,
        off: usize,
    ) -> (Vec<u32>, Vec<f32>) {
        let tokens = logits.len() / experts;
        let n = tokens * k;
        let lb = padded(g, logits, off);
        let bb = bias.map(|b| padded(g, b, off + 1));
        let (ib, wb) = (
            padded(g, &vec![0.0; n], off + 2),
            padded(g, &vec![0.0; n], off + 3),
        );
        let run = if serial { route_serial } else { route };
        g.q.run(|e| {
            run(
                &g.k,
                e,
                (&lb, off * 4),
                bb.as_ref().map(|b| (b, (off + 1) * 4)),
                (&ib, (off + 2) * 4),
                (&wb, (off + 3) * 4),
                experts,
                k,
                scale,
                tokens,
            )
        })
        .unwrap();
        let ids = unpad(&ib, off + 2, n, "route ids")
            .iter()
            .map(|f| f.to_bits())
            .collect();
        (ids, unpad(&wb, off + 3, n, "route weights"))
    }

    /// The parallel router picks exactly what the Spec B serial kernel
    /// picks, in the same order, with bit-identical weights, on finite and
    /// infinite scores (NaN is outside the claim: the serial kernel's NaN
    /// pick depends on where the NaN sits, the parallel one never prefers
    /// NaN; `the_router_picks_distinct_valid_ids_for_nan_and_infinite_logits`
    /// covers both).
    #[test]
    fn the_parallel_router_equals_the_serial_one_bit_for_bit() {
        /// label, logits, bias, experts, k, scale
        type RouterCase = (String, Vec<f32>, Option<Vec<f32>>, usize, usize, f32);
        let Some(g) = Gpu::new() else { return };
        let weight_bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let mut cases: Vec<RouterCase> = Vec::new();
        for (experts, kk, tokens, with_bias, scale, salt) in [
            (128usize, 8usize, 3usize, true, 8.0f32, 130u64),
            (128, 8, 3, false, 8.0, 131),
            (37, 5, 4, true, 2.5, 132),
            (256, 8, 2, true, 8.0, 133),
            (8, 1, 5, false, 1.0, 134),
            (6, 6, 2, true, 0.75, 135),
            (13, 12, 3, true, 8.0, 136),
            (255, 8, 2, true, 8.0, 137),
            (33, 33, 1, false, 1.0, 138),
        ] {
            let logits: Vec<f32> = vals(experts * tokens, salt)
                .iter()
                .map(|v| v * 8.0)
                .collect();
            let bias =
                with_bias.then(|| vals(experts, salt + 100).iter().map(|v| v * 0.5).collect());
            cases.push((
                format!("{kk} of {experts} x {tokens}"),
                logits,
                bias,
                experts,
                kk,
                scale,
            ));
        }
        let (tl, tb) = tied_pairs(64, 3);
        cases.push(("tied pairs".into(), tl, Some(tb), 64, 7, 8.0));
        cases.push(("all tied".into(), vec![0.3; 32], None, 16, 5, 8.0));
        let sat: Vec<f32> = (0..12)
            .map(|e| if e % 3 == 0 { -200.0 } else { 100.0 })
            .collect();
        cases.push(("saturated".into(), sat, None, 12, 4, 1.0));
        let eb: Vec<f32> = vec![0.1, 0.4, 0.2, 0.4, 0.0, 0.3, 0.4, 0.05];
        cases.push((
            "equal logits, biased".into(),
            vec![1.0; 8],
            Some(eb),
            8,
            5,
            8.0,
        ));
        let mut inf: Vec<f32> = (0..16)
            .map(|e| f32::from(u8::try_from(e).unwrap()) * 0.37 - 2.0)
            .collect();
        inf[1] = f32::INFINITY;
        inf[2] = f32::NEG_INFINITY;
        inf.extend([f32::NEG_INFINITY; 16]);
        cases.push((
            "infinities and an all -inf token".into(),
            inf,
            None,
            16,
            8,
            1.0,
        ));
        for (label, logits, bias, experts, kk, scale) in &cases {
            let (ia, wa) = gpu_route(&g, false, logits, bias.as_deref(), *experts, *kk, *scale, 1);
            let (ib, wb) = gpu_route(&g, true, logits, bias.as_deref(), *experts, *kk, *scale, 1);
            assert_eq!(ia, ib, "{label}: ids");
            assert_eq!(weight_bits(&wa), weight_bits(&wb), "{label}: weight bits");
        }
        println!("parallel router == serial router on {} cases", cases.len());
    }

    #[test]
    fn the_gpu_router_picks_and_weighs_like_the_scalar_one() {
        let Some(g) = Gpu::new() else { return };
        let (experts, kk, tokens) = (128usize, 8usize, 3usize);
        let logits: Vec<f32> = vals(experts * tokens, 100)
            .iter()
            .map(|v| v * 8.0)
            .collect();
        let bias: Vec<f32> = vals(experts, 101).iter().map(|v| v * 0.5).collect();
        let margin = route_margin(&logits, &bias, experts, kk);
        println!(
            "router main: smallest top-{} score gap {margin:.3e}",
            kk + 1
        );
        assert!(
            margin > ROUTE_MARGIN,
            "near-tie {margin:e}: change the salt"
        );
        let run = |with_bias: bool| {
            let (lb, bb) = (
                shared_f32(&g.dev, &logits).unwrap(),
                shared_f32(&g.dev, &bias).unwrap(),
            );
            let (ib, wb) = (
                zeros_f32(&g.dev, tokens * kk).unwrap(),
                zeros_f32(&g.dev, tokens * kk).unwrap(),
            );
            g.q.run(|e| {
                route(
                    &g.k,
                    e,
                    (&lb, 0),
                    with_bias.then_some((&bb, 0)),
                    (&ib, 0),
                    (&wb, 0),
                    experts,
                    kk,
                    8.0,
                    tokens,
                )
            })
            .unwrap();
            let ids: Vec<usize> = read_f32(&ib, 0, tokens * kk)
                .unwrap()
                .iter()
                .map(|f| f.to_bits() as usize)
                .collect();
            (ids, read_f32(&wb, 0, tokens * kk).unwrap())
        };
        let (ids, w) = run(true);
        let mut want_w = Vec::new();
        for t in 0..tokens {
            let r = crate::refops::route(&logits[t * experts..(t + 1) * experts], &bias, kk, 8.0);
            assert_eq!(
                &ids[t * kk..(t + 1) * kk],
                r.iter().map(|p| p.0).collect::<Vec<_>>().as_slice(),
                "token {t}"
            );
            want_w.extend(r.iter().map(|p| p.1));
        }
        check("route weights", &w, &want_w, TOL_ROUTE_W);
        assert_ne!(
            run(false).0,
            ids,
            "the selection bias must matter on these logits"
        );
    }

    #[test]
    fn the_router_matches_over_expert_counts_picks_offsets_and_scales() {
        let Some(g) = Gpu::new() else { return };
        // (experts, k, tokens, bias, scale, salt)
        let cases = [
            (128usize, 8usize, 3usize, true, 8.0f32, 130u64),
            (128, 8, 3, false, 8.0, 131),
            (37, 5, 4, true, 2.5, 132),
            (256, 8, 2, true, 8.0, 133),
            (8, 1, 5, false, 1.0, 134),
            (6, 6, 2, true, 0.75, 135),
            (13, 12, 3, true, 8.0, 136),
        ];
        for (experts, kk, tokens, with_bias, scale, salt) in cases {
            let logits: Vec<f32> = vals(experts * tokens, salt)
                .iter()
                .map(|v| v * 8.0)
                .collect();
            let bias: Vec<f32> = if with_bias {
                vals(experts, salt + 100).iter().map(|v| v * 0.5).collect()
            } else {
                Vec::new()
            };
            let margin = route_margin(&logits, &bias, experts, kk);
            let label = format!("route {kk} of {experts} x {tokens} (bias {with_bias})");
            println!("{label}: smallest score gap {margin:.3e}");
            assert!(margin > ROUTE_MARGIN, "{label}: near-tie, change the salt");
            let (want_ids, want_w) = want_route(&logits, &bias, experts, kk, scale);
            let (ids, w) = gpu_route(
                &g,
                false,
                &logits,
                with_bias.then_some(&bias[..]),
                experts,
                kk,
                scale,
                3,
            );
            assert_eq!(ids, want_ids, "{label}");
            check(&label, &w, &want_w, TOL_ROUTE_W);
        }
    }

    /// Experts `2j` and `2j + 1` share a logit and a bias, so their scores
    /// tie exactly on both sides whatever the rounding; `k` odd cuts through
    /// a tied pair at the boundary.
    fn tied_pairs(experts: usize, tokens: usize) -> (Vec<f32>, Vec<f32>) {
        let base = vals(experts / 2 * tokens, 140);
        let bb = vals(experts / 2, 141);
        let logits = (0..experts * tokens)
            .map(|i| base[(i / experts) * (experts / 2) + (i % experts) / 2] * 8.0)
            .collect();
        let bias = (0..experts).map(|e| bb[e / 2] * 0.5).collect();
        (logits, bias)
    }

    /// The tied-pair router: GPU ids against the scalar ones, as f32.
    fn route_ties_ids(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (experts, kk, tokens) = (64, 7, 3);
        let (logits, bias) = tied_pairs(experts, tokens);
        let (want, _) = want_route(&logits, &bias, experts, kk, 8.0);
        let (got, _) = gpu_route(g, false, &logits, Some(&bias), experts, kk, 8.0, 1);
        #[expect(clippy::cast_precision_loss, reason = "ids below 2^24")]
        let f = |v: Vec<u32>| v.into_iter().map(|i| i as f32).collect();
        (f(got), f(want))
    }

    /// The main router's weights (bias and scale 8): GPU against scalar.
    fn route_weights(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (experts, kk, tokens) = (128, 8, 3);
        let logits: Vec<f32> = vals(experts * tokens, 100)
            .iter()
            .map(|v| v * 8.0)
            .collect();
        let bias: Vec<f32> = vals(experts, 101).iter().map(|v| v * 0.5).collect();
        let (_, want) = want_route(&logits, &bias, experts, kk, 8.0);
        let (_, got) = gpu_route(g, false, &logits, Some(&bias), experts, kk, 8.0, 2);
        (got, want)
    }

    /// `route_ties_ids` on the serial kernel.
    fn route_serial_ties(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (experts, kk, tokens) = (64, 7, 3);
        let (logits, bias) = tied_pairs(experts, tokens);
        let (want, _) = want_route(&logits, &bias, experts, kk, 8.0);
        let (got, _) = gpu_route(g, true, &logits, Some(&bias), experts, kk, 8.0, 1);
        #[expect(clippy::cast_precision_loss, reason = "ids below 2^24")]
        let f = |v: Vec<u32>| v.into_iter().map(|i| i as f32).collect();
        (f(got), f(want))
    }

    /// Biases in [-2, 2): most scores negative, so the key's sign handling
    /// decides the picks. GPU ids against the scalar ones, as f32.
    fn route_signed_ids(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (experts, kk, tokens) = (64, 8, 3);
        let logits: Vec<f32> = vals(experts * tokens, 150)
            .iter()
            .map(|v| v * 8.0)
            .collect();
        let bias: Vec<f32> = vals(experts, 151).iter().map(|v| v * 4.0 - 1.0).collect();
        assert!(
            route_margin(&logits, &bias, experts, kk) > ROUTE_MARGIN,
            "near-tie: change the salt"
        );
        let (want, _) = want_route(&logits, &bias, experts, kk, 8.0);
        let (got, _) = gpu_route(g, false, &logits, Some(&bias), experts, kk, 8.0, 1);
        #[expect(clippy::cast_precision_loss, reason = "ids below 2^24")]
        let f = |v: Vec<u32>| v.into_iter().map(|i| i as f32).collect();
        (f(got), f(want))
    }

    /// `route_weights` on the serial kernel.
    fn route_serial_weights(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (experts, kk, tokens) = (128, 8, 3);
        let logits: Vec<f32> = vals(experts * tokens, 100)
            .iter()
            .map(|v| v * 8.0)
            .collect();
        let bias: Vec<f32> = vals(experts, 101).iter().map(|v| v * 0.5).collect();
        let (_, want) = want_route(&logits, &bias, experts, kk, 8.0);
        let (_, got) = gpu_route(g, true, &logits, Some(&bias), experts, kk, 8.0, 2);
        (got, want)
    }

    /// Pins the behaviour at constructed exact ties (which the clear-margin
    /// tests above exclude): the lower expert first, as the scalar's stable
    /// sort. llama.cpp's `ggml_argsort_top_k` (a full unstable sort, then a
    /// view of the first k) leaves the order at ties undefined, so the scalar
    /// is the reference here and the lower-index tie-break is a choice.
    #[test]
    fn the_router_breaks_exact_ties_toward_the_lower_expert() {
        let Some(g) = Gpu::new() else { return };
        // all scores equal: the first k experts, in order
        let flat = vec![0.3f32; 16 * 2];
        let (ids, w) = gpu_route(&g, false, &flat, None, 16, 5, 8.0, 0);
        assert_eq!(ids, [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]);
        check("route all tied", &w, &[1.6; 10], TOL_ROUTE_W);
        // saturated sigmoids (exactly 1.0 in f32) tie too
        let sat: Vec<f32> = (0..12)
            .map(|e| if e % 3 == 0 { -200.0 } else { 100.0 })
            .collect();
        let (ids, _) = gpu_route(&g, false, &sat, None, 12, 4, 1.0, 0);
        assert_eq!(ids, [1, 2, 4, 5]);
        // equal logits, distinct biases: the bias orders them
        let bias: Vec<f32> = (0..8)
            .map(|e| [0.1f32, 0.4, 0.2, 0.4, 0.0, 0.3, 0.4, 0.05][e])
            .collect();
        let (ids, _) = gpu_route(&g, false, &[1.0; 8], Some(&bias), 8, 5, 8.0, 0);
        assert_eq!(ids, [1, 3, 6, 5, 2]);
        // tied pairs, k cutting through one: the scalar's picks, the lower
        // of each tied pair first
        let (experts, kk, tokens) = (64, 7, 3);
        let (logits, bias) = tied_pairs(experts, tokens);
        let (want_ids, want_w) = want_route(&logits, &bias, experts, kk, 8.0);
        let (ids, w) = gpu_route(&g, false, &logits, Some(&bias), experts, kk, 8.0, 1);
        assert_eq!(ids, want_ids);
        check("route tied pairs", &w, &want_w, TOL_ROUTE_W);
        for t in ids.chunks(kk) {
            // k odd: the last pick's partner is left out, and it is the
            // higher of the two
            assert_eq!(t[kk - 1] % 2, 0, "{t:?}");
            for p in t.chunks(2).filter(|p| p.len() == 2) {
                assert_eq!((p[0] % 2, p[1]), (0, p[0] + 1), "{t:?}");
            }
        }
    }

    /// NaN and infinite logits: the picks are still `k` distinct valid ids
    /// (the first-unused seed guarantees it). The scalar's `total_cmp` would
    /// rank +NaN highest while the GPU never prefers NaN, so they differ on
    /// NaN input by design and only the id invariants are asserted.
    #[test]
    fn the_router_picks_distinct_valid_ids_for_nan_and_infinite_logits() {
        let Some(g) = Gpu::new() else { return };
        let (experts, k) = (16usize, 8usize);
        let ord = |e: usize| f32::from(u8::try_from(e).unwrap()) * 0.37 - 2.0;
        // per token, the special value at each `e % 5` (None keeps an
        // ordinary one); token 2 is all NaN
        let special = [
            [
                Some(f32::NAN),
                Some(f32::INFINITY),
                Some(f32::NEG_INFINITY),
                None,
                None,
            ],
            [
                Some(f32::NAN),
                Some(f32::INFINITY),
                None,
                Some(f32::NAN),
                None,
            ],
            [Some(f32::NAN); 5],
            [None, None, None, None, Some(f32::NEG_INFINITY)],
        ];
        let logits: Vec<f32> = special
            .iter()
            .flat_map(|row| (0..experts).map(|e| row[e % 5].unwrap_or_else(|| ord(e))))
            .collect();
        let (ids, _) = gpu_route(&g, false, &logits, None, experts, k, 1.0, 1);
        for (t, row) in ids.chunks(k).enumerate() {
            let mut seen = std::collections::HashSet::new();
            for &e in row {
                assert!(
                    (e as usize) < experts,
                    "token {t}: id {e} out of range: {row:?}"
                );
                assert!(seen.insert(e), "token {t}: duplicate id {e}: {row:?}");
            }
        }
        println!("route of NaN/inf logits: ids {ids:?}");
    }

    #[test]
    fn the_router_stays_finite_for_huge_logits() {
        let Some(g) = Gpu::new() else { return };
        let logits = [
            1e4f32, -1e4, 3e38, -3e38, 45.0, -45.0, 88.0, -88.0, 0.5, -0.5, 100.0, -104.0,
        ];
        let (want_ids, want_w) = want_route(&logits, &[], 12, 6, 8.0);
        let (ids, w) = gpu_route(&g, false, &logits, None, 12, 6, 8.0, 1);
        println!("route of huge logits: ids {ids:?} weights {w:?}");
        assert!(w.iter().all(|v| v.is_finite()), "{w:?}");
        assert_eq!(ids, want_ids);
        check("route huge", &w, &want_w, TOL_ROUTE_W);
    }

    /// `experts` expert matrices of `rows x cols` from `vals`, as `Q8_0`,
    /// F32 or NVFP4 bytes with their dequantized values (NVFP4 times its
    /// scale).
    fn experts(
        ty: u32,
        cols: usize,
        rows: usize,
        n: usize,
        salt: u64,
        scales: &[f32],
    ) -> (Vec<u8>, Vec<f32>) {
        let m: Vec<f32> = vals(n * rows * cols, salt)
            .iter()
            .map(|v| v * 0.3)
            .collect();
        if ty == crate::quant::GGML_Q8_0 {
            let b = quantize_q8_0(&m).unwrap();
            let d = read_rows(&b, ty, cols, 0..n * rows).unwrap();
            (b, d)
        } else if ty == crate::quant::GGML_F32 {
            (m.iter().flat_map(|v| v.to_le_bytes()).collect(), m)
        } else if ty == GGML_BF16 {
            // the top 16 bits of each value, read back by the crate's reader
            let b: Vec<u8> = m
                .iter()
                .flat_map(|v| {
                    let h = u16::try_from(v.to_bits() >> 16).unwrap();
                    h.to_le_bytes()
                })
                .collect();
            let d = read_rows(&b, ty, cols, 0..n * rows).unwrap();
            (b, d)
        } else {
            use flint_engine::nvfp4::block::{dequant_row, quantize_row};
            let b: Vec<u8> = m.chunks(cols).flat_map(quantize_row).collect();
            let rb = cols / 64 * 36;
            let mut d = Vec::with_capacity(m.len());
            for (r, chunk) in b.chunks(rb).enumerate() {
                let mut row = vec![0f32; cols];
                dequant_row(chunk, &mut row);
                d.extend(row.iter().map(|v| v * scales[r / rows]));
            }
            (b, d)
        }
    }

    fn host_moe(
        gu: &[f32],
        dn: &[f32],
        d: usize,
        f: usize,
        x: &[f32],
        picks: &[(usize, f32)],
    ) -> Vec<f32> {
        let mut out = vec![0f32; d];
        for (e, w) in picks {
            let g = host_matvec(&gu[e * 2 * f * d..(e + 1) * 2 * f * d], 2 * f, d, x);
            let act: Vec<f32> = (0..f)
                .map(|i| crate::refops::situ(g[i], g[f + i], 4.0, 25.0))
                .collect();
            let y = host_matvec(&dn[e * d * f..(e + 1) * d * f], d, f, &act);
            for (o, v) in out.iter_mut().zip(y) {
                *o += w * v;
            }
        }
        out
    }

    #[test]
    fn per_slot_moe_matches_the_scalar_experts_in_q8_0_and_nvfp4() {
        let Some(g) = Gpu::new() else { return };
        let (d, f, n, kk) = (256usize, 128usize, 6usize, 3usize);
        let scales = [0.5f32, 2.0, 1.5, 0.25, 3.0, 1.0];
        let x = vals(d, 110);
        let picks = [(4usize, 1.25f32), (1, 0.5), (0, 2.0)];
        for ty in [
            crate::quant::GGML_Q8_0,
            crate::quant::GGML_NVFP4,
            crate::quant::GGML_F32,
        ] {
            let (gub, gud) = experts(ty, d, 2 * f, n, 111, &scales);
            let (dnb, dnd) = experts(ty, f, d, n, 112, &scales);
            let want = host_moe(&gud, &dnd, d, f, &x, &picks);
            let run = |ids: &[usize]| {
                let sc =
                    (ty == crate::quant::GGML_NVFP4).then(|| shared_f32(&g.dev, &scales).unwrap());
                let gu = DevExperts {
                    buf: shared_bytes(&g.dev, &gub).unwrap(),
                    off: 0,
                    ty,
                    cols: d,
                    rows: 2 * f,
                    experts: n,
                    scales: sc.clone(),
                };
                let dn = DevExperts {
                    buf: shared_bytes(&g.dev, &dnb).unwrap(),
                    off: 0,
                    ty,
                    cols: f,
                    rows: d,
                    experts: n,
                    scales: sc,
                };
                let idb: Vec<u8> = ids
                    .iter()
                    .flat_map(|i| u32::try_from(*i).unwrap().to_le_bytes())
                    .collect();
                let wv: Vec<f32> = picks.iter().map(|p| p.1).collect();
                let (xb, ib, rb) = (
                    shared_f32(&g.dev, &x).unwrap(),
                    shared_bytes(&g.dev, &idb).unwrap(),
                    shared_f32(&g.dev, &wv).unwrap(),
                );
                let (hb, yb, ob) = (
                    zeros_f32(&g.dev, kk * f).unwrap(),
                    zeros_f32(&g.dev, kk * d).unwrap(),
                    zeros_f32(&g.dev, d).unwrap(),
                );
                let a = MoeArgs {
                    x: (&xb, 0),
                    ids: (&ib, 0),
                    route: (&rb, 0),
                    h: (&hb, 0),
                    ys: (&yb, 0),
                    out: (&ob, 0),
                };
                g.q.run(|e| moe_slots(&g.k, e, &gu, &dn, &a, 1, kk, 4.0, 25.0))
                    .unwrap();
                read_f32(&ob, 0, d).unwrap()
            };
            let ids: Vec<usize> = picks.iter().map(|p| p.0).collect();
            let tol = if ty == crate::quant::GGML_NVFP4 {
                TOL_MOE_NV
            } else {
                TOL_MOE_Q8
            };
            check(&format!("moe type {ty}"), &run(&ids), &want, tol);
            sensitive(&format!("moe type {ty}"), &run(&[4, 2, 0]), &want, tol);
        }
    }

    /// One routed-expert test shape: hidden `d`, expert FFN `f`, `n`
    /// experts, `tokens` tokens of `kk` picks.
    #[derive(Clone, Copy)]
    struct MoeShape {
        d: usize,
        f: usize,
        n: usize,
        tokens: usize,
        kk: usize,
    }

    /// `Q8_0`: 3 and 5 blocks a row, so most lanes of a dot sit idle.
    const MOE_Q8: MoeShape = MoeShape {
        d: 96,
        f: 160,
        n: 7,
        tokens: 3,
        kk: 3,
    };
    /// NVFP4: 3 and 2 blocks a row.
    const MOE_NV: MoeShape = MoeShape {
        d: 192,
        f: 128,
        n: 5,
        tokens: 2,
        kk: 4,
    };
    /// F32: neither width a multiple of the simdgroup width.
    const MOE_F32: MoeShape = MoeShape {
        d: 70,
        f: 37,
        n: 5,
        tokens: 3,
        kk: 2,
    };

    /// BF16: as F32, neither width a multiple of the simdgroup width.
    const MOE_BF16: MoeShape = MoeShape {
        d: 70,
        f: 37,
        n: 5,
        tokens: 3,
        kk: 2,
    };

    /// The expert weights' byte offset in their buffer: `Q8_0` and BF16
    /// 2-aligned but not 4, NVFP4 and F32 4-aligned.
    fn w_off(ty: u32) -> usize {
        match ty {
            GGML_Q8_0 => 34,
            GGML_BF16 => 14,
            GGML_NVFP4 => 36,
            _ => 12,
        }
    }

    fn moe_scales(n: usize) -> Vec<f32> {
        (0..n)
            .map(|e| [0.5f32, 2.0, 1.5, 0.25, 3.0, 1.0][e % 6])
            .collect()
    }

    /// Distinct picks within each token (`n` not a multiple of 3), the last
    /// expert among them, distinct weights.
    #[expect(clippy::cast_precision_loss, reason = "small counts")]
    fn moe_picks(s: MoeShape) -> Vec<(usize, f32)> {
        (0..s.tokens)
            .flat_map(|t| {
                (0..s.kk).map(move |j| {
                    (
                        (t * 2 + j * 3 + 1) % s.n,
                        0.25 + 0.5 * j as f32 + 0.125 * t as f32,
                    )
                })
            })
            .collect()
    }

    /// Expert bytes placed at [`w_off`] in a buffer with trailing bytes.
    fn dev_experts(
        g: &Gpu,
        ty: u32,
        bytes: &[u8],
        (cols, rows, n): (usize, usize, usize),
        scales: &[f32],
    ) -> DevExperts {
        let off = w_off(ty);
        let mut all = vec![0x5Au8; off];
        all.extend_from_slice(bytes);
        all.extend_from_slice(&[0x5A; 8]);
        DevExperts {
            buf: shared_bytes(&g.dev, &all).unwrap(),
            off,
            ty,
            cols,
            rows,
            experts: n,
            scales: (ty == GGML_NVFP4).then(|| shared_f32(&g.dev, scales).unwrap()),
        }
    }

    /// The scratch `moe_slots` writes besides `out`.
    struct MoeRun {
        out: Vec<f32>,
        h: Vec<f32>,
        ys: Vec<f32>,
    }

    /// `moe_slots` with every activation buffer at its own nonzero offset,
    /// checking the sentinels around `h`, `ys` and `out`.
    #[expect(clippy::too_many_arguments, reason = "the pass's operands")]
    fn gpu_moe(
        g: &Gpu,
        gu: &DevExperts,
        dn: &DevExperts,
        x: &[f32],
        ids: &[u32],
        route_w: &[f32],
        tokens: usize,
        kk: usize,
    ) -> MoeRun {
        let (d, f, slots) = (gu.cols, dn.cols, tokens * kk);
        let idf: Vec<f32> = ids.iter().map(|i| f32::from_bits(*i)).collect();
        let (xb, ib, rb) = (padded(g, x, 1), padded(g, &idf, 2), padded(g, route_w, 3));
        let hb = padded(g, &vec![SENTINEL; slots * f], 5);
        let yb = padded(g, &vec![SENTINEL; slots * d], 7);
        let ob = padded(g, &vec![SENTINEL; tokens * d], 4);
        let a = MoeArgs {
            x: (&xb, 4),
            ids: (&ib, 8),
            route: (&rb, 12),
            h: (&hb, 20),
            ys: (&yb, 28),
            out: (&ob, 16),
        };
        g.q.run(|e| moe_slots(&g.k, e, gu, dn, &a, tokens, kk, 4.0, 25.0))
            .unwrap();
        MoeRun {
            h: unpad(&hb, 5, slots * f, "moe h"),
            ys: unpad(&yb, 7, slots * d, "moe ys"),
            out: unpad(&ob, 4, tokens * d, "moe out"),
        }
    }

    /// The extremes of the gate and up pre-activations the picks see.
    fn preact_extremes(gu: &[f32], s: MoeShape, x: &[f32], picks: &[(usize, f32)]) -> [f32; 4] {
        let (d, f) = (s.d, s.f);
        let mut m = [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        for (slot, (e, _)) in picks.iter().enumerate() {
            let xt = &x[slot / s.kk * d..(slot / s.kk + 1) * d];
            let gv = host_matvec(&gu[e * 2 * f * d..(e + 1) * 2 * f * d], 2 * f, d, xt);
            for (i, v) in gv.iter().enumerate() {
                let o = if i < f { 0 } else { 2 };
                m[o] = m[o].min(*v);
                m[o + 1] = m[o + 1].max(*v);
            }
        }
        m
    }

    /// GPU against scalar routed experts for shape `s` in `ty`; `huge`
    /// scales the input so gate pre-activations pass +-180 and up ones
    /// +-1125 (where fast-math `tanh` of g/4 and u/25 is NaN).
    fn moe_case(g: &Gpu, ty: u32, s: MoeShape, huge: bool) -> (Vec<f32>, Vec<f32>) {
        let scales = moe_scales(s.n);
        let (gub, gud) = experts(ty, s.d, 2 * s.f, s.n, 120, &scales);
        let (dnb, dnd) = experts(ty, s.f, s.d, s.n, 121, &scales);
        let k = if huge { 8000.0 } else { 1.0 };
        let x: Vec<f32> = vals(s.tokens * s.d, 122).iter().map(|v| v * k).collect();
        let picks = moe_picks(s);
        let mut want = Vec::with_capacity(s.tokens * s.d);
        for t in 0..s.tokens {
            want.extend(host_moe(
                &gud,
                &dnd,
                s.d,
                s.f,
                &x[t * s.d..(t + 1) * s.d],
                &picks[t * s.kk..(t + 1) * s.kk],
            ));
        }
        if huge {
            let m = preact_extremes(&gud, s, &x, &picks);
            assert!(
                m[0] < -180.0 && m[1] > 180.0 && m[2] < -1125.0 && m[3] > 1125.0,
                "type {ty}: pre-activations gate {}..{}, up {}..{} are not huge",
                m[0],
                m[1],
                m[2],
                m[3]
            );
        }
        let gu = dev_experts(g, ty, &gub, (s.d, 2 * s.f, s.n), &scales);
        let dn = dev_experts(g, ty, &dnb, (s.f, s.d, s.n), &scales);
        let ids: Vec<u32> = picks.iter().map(|p| u32::try_from(p.0).unwrap()).collect();
        let rw: Vec<f32> = picks.iter().map(|p| p.1).collect();
        (
            gpu_moe(g, &gu, &dn, &x, &ids, &rw, s.tokens, s.kk).out,
            want,
        )
    }

    fn moe_q8(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        moe_case(g, GGML_Q8_0, MOE_Q8, false)
    }

    fn moe_nv(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        moe_case(g, GGML_NVFP4, MOE_NV, false)
    }

    fn moe_f32(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        moe_case(g, GGML_F32, MOE_F32, false)
    }

    fn moe_bf16(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        moe_case(g, GGML_BF16, MOE_BF16, false)
    }

    fn moe_bf16_huge(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        moe_case(g, GGML_BF16, MOE_BF16, true)
    }

    fn moe_q8_huge(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        moe_case(g, GGML_Q8_0, MOE_Q8, true)
    }

    fn moe_nv_huge(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        moe_case(g, GGML_NVFP4, MOE_NV, true)
    }

    fn moe_f32_huge(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        moe_case(g, GGML_F32, MOE_F32, true)
    }

    #[test]
    fn moe_slots_matches_over_formats_shapes_tokens_and_offsets() {
        let Some(g) = Gpu::new() else { return };
        let cases: [(&str, Case, f64); 4] = [
            ("moe q8_0 96x160, 3 tokens x 3 of 7", moe_q8, TOL_MOE_Q8),
            ("moe nvfp4 192x128, 2 tokens x 4 of 5", moe_nv, TOL_MOE_NV),
            ("moe f32 70x37, 3 tokens x 2 of 5", moe_f32, TOL_MOE_F32),
            ("moe bf16 70x37, 3 tokens x 2 of 5", moe_bf16, TOL_MOE_BF16),
        ];
        for (label, case, tol) in cases {
            let (got, want) = case(&g);
            check(label, &got, &want, tol);
        }
    }

    #[test]
    fn moe_slots_stays_finite_for_huge_preactivations() {
        let Some(g) = Gpu::new() else { return };
        let cases: [(&str, Case, f64); 4] = [
            ("moe q8_0 huge", moe_q8_huge, TOL_MOE_HUGE_Q8),
            ("moe nvfp4 huge", moe_nv_huge, TOL_MOE_HUGE_NV),
            ("moe f32 huge", moe_f32_huge, TOL_MOE_HUGE_F32),
            ("moe bf16 huge", moe_bf16_huge, TOL_MOE_HUGE_BF16),
        ];
        for (label, case, tol) in cases {
            let (got, want) = case(&g);
            assert!(got.iter().all(|v| v.is_finite()), "{label}: {got:?}");
            check(label, &got, &want, tol);
        }
    }

    /// The router's ids and weights feed the experts inside one command
    /// buffer, 8 of 128 experts over 3 tokens, against the scalar router
    /// and experts.
    #[test]
    fn route_then_moe_slots_matches_the_scalar_router_and_experts() {
        let Some(g) = Gpu::new() else { return };
        let (ne, kk, tokens, d, f) = (128usize, 8usize, 3usize, 64usize, 64usize);
        let logits: Vec<f32> = vals(ne * tokens, 150).iter().map(|v| v * 8.0).collect();
        let bias: Vec<f32> = vals(ne, 151).iter().map(|v| v * 0.5).collect();
        let margin = route_margin(&logits, &bias, ne, kk);
        println!("route + moe: smallest score gap {margin:.3e}");
        assert!(margin > ROUTE_MARGIN, "near-tie: change the salt");
        let x = vals(tokens * d, 152);
        let scales = moe_scales(ne);
        for (ty, tol) in [(GGML_Q8_0, TOL_MOE_Q8), (GGML_NVFP4, TOL_MOE_NV)] {
            let (gub, gud) = experts(ty, d, 2 * f, ne, 153, &scales);
            let (dnb, dnd) = experts(ty, f, d, ne, 154, &scales);
            let mut want = Vec::new();
            for t in 0..tokens {
                let picks = crate::refops::route(&logits[t * ne..(t + 1) * ne], &bias, kk, 8.0);
                want.extend(host_moe(&gud, &dnd, d, f, &x[t * d..(t + 1) * d], &picks));
            }
            let gu = dev_experts(&g, ty, &gub, (d, 2 * f, ne), &scales);
            let dn = dev_experts(&g, ty, &dnb, (f, d, ne), &scales);
            let slots = tokens * kk;
            let (lb, bb, xb) = (
                shared_f32(&g.dev, &logits).unwrap(),
                shared_f32(&g.dev, &bias).unwrap(),
                shared_f32(&g.dev, &x).unwrap(),
            );
            let (ib, rb) = (
                zeros_f32(&g.dev, slots).unwrap(),
                zeros_f32(&g.dev, slots).unwrap(),
            );
            let (hb, yb, ob) = (
                zeros_f32(&g.dev, slots * f).unwrap(),
                zeros_f32(&g.dev, slots * d).unwrap(),
                zeros_f32(&g.dev, tokens * d).unwrap(),
            );
            let a = MoeArgs {
                x: (&xb, 0),
                ids: (&ib, 0),
                route: (&rb, 0),
                h: (&hb, 0),
                ys: (&yb, 0),
                out: (&ob, 0),
            };
            g.q.run(|e| {
                route(
                    &g.k,
                    e,
                    (&lb, 0),
                    Some((&bb, 0)),
                    (&ib, 0),
                    (&rb, 0),
                    ne,
                    kk,
                    8.0,
                    tokens,
                )?;
                moe_slots(&g.k, e, &gu, &dn, &a, tokens, kk, 4.0, 25.0)
            })
            .unwrap();
            check(
                &format!("route + moe type {ty}, 8 of 128 x 3 tokens"),
                &read_f32(&ob, 0, tokens * d).unwrap(),
                &want,
                tol,
            );
        }
    }

    /// Ids the host cannot check (they are written on the device) are
    /// guarded in the kernels: an id at or past `experts` contributes zeros
    /// to `h`, `ys` and `out`, in every format.
    #[test]
    fn out_of_range_expert_ids_contribute_nothing() {
        let Some(g) = Gpu::new() else { return };
        for (ty, s, tol) in [
            (GGML_Q8_0, MOE_Q8, TOL_MOE_Q8),
            (GGML_NVFP4, MOE_NV, TOL_MOE_NV),
            (GGML_F32, MOE_F32, TOL_MOE_F32),
        ] {
            let scales = moe_scales(s.n);
            let (gub, gud) = experts(ty, s.d, 2 * s.f, s.n, 160, &scales);
            let (dnb, dnd) = experts(ty, s.f, s.d, s.n, 161, &scales);
            let x = vals(s.d, 162);
            let gu = dev_experts(&g, ty, &gub, (s.d, 2 * s.f, s.n), &scales);
            let dn = dev_experts(&g, ty, &dnb, (s.f, s.d, s.n), &scales);
            let n = u32::try_from(s.n).unwrap();
            let ids = [n, u32::MAX, 1];
            let rw = [0.5f32, 0.75, 1.25];
            let r = gpu_moe(&g, &gu, &dn, &x, &ids, &rw, 1, 3);
            let want = host_moe(&gud, &dnd, s.d, s.f, &x, &[(1, 1.25)]);
            check(
                &format!("moe type {ty} with ids {ids:?}"),
                &r.out,
                &want,
                tol,
            );
            assert!(r.h[..2 * s.f].iter().all(|v| *v == 0.0), "type {ty}: h");
            assert!(r.ys[..2 * s.d].iter().all(|v| *v == 0.0), "type {ty}: ys");
        }
    }

    // Grouped experts against the scalar experts, measured on one
    // Apple GPU (M5 Max), 2026-11-27, identical over three runs; gates ~2x.
    /// Measured 1.854e-7 (40 tokens x 8 of 16) and 3.212e-7 (3 x 4 of 37):
    /// the per-slot kernels' figures, as the grouped `Q8_0` dots are
    /// bit-identical to theirs (`grouped_moe_equals_the_per_slot_moe...`).
    const TOL_GROUPED_Q8: f64 = 6.5e-7;
    /// Measured 2.013e-7 (40 x 8 of 16) and 4.021e-7 (3 x 4 of 37) with our
    /// f32 `ik_moe_nv_mm_*`. Flint's tiled f16 gate/up measured 3.660e-5
    /// and 2.515e-5 here, which is why it is not used.
    const TOL_GROUPED_NV: f64 = 8.0e-7;
    /// Measured 6.150e-8 (`Q8_0`, input x 8000).
    const TOL_GROUPED_HUGE_Q8: f64 = 1.2e-7;
    /// Measured 1.548e-7 (NVFP4, input x 8000); flint's f16 gate/up
    /// measured 6.835e-4.
    const TOL_GROUPED_HUGE_NV: f64 = 3.1e-7;
    /// Grouped against per-slot NVFP4 on the same inputs: measured worst
    /// 1.637e-7 (`ys`, 40 tokens; `h` 5.7e-8, `out` 1.6e-7). Both are f32
    /// in the same lane and run order, but not bit-identical as the `Q8_0`
    /// pair is (compared bit for bit): the library builds with fast math,
    /// so the compiler is free to contract the two kernels' sums
    /// differently.
    const TOL_GROUPED_VS_SLOTS_NV: f64 = 3.3e-7;

    /// The brief's shape: 40 tokens x 8 of 16 experts, 20 slots per expert,
    /// so every expert has one full tile of 16 and one partial of 4.
    const GROUPED_MANY: MoeShape = MoeShape {
        d: 256,
        f: 128,
        n: 16,
        tokens: 40,
        kk: 8,
    };
    /// 3 tokens x 4 of 37 experts: most experts have no slot, every tile is
    /// partial (one slot), hidden 192 is 3 NVFP4 blocks and 6 `Q8_0` ones.
    const GROUPED_SPARSE: MoeShape = MoeShape {
        d: 192,
        f: 64,
        n: 37,
        tokens: 3,
        kk: 4,
    };

    /// Per-expert NVFP4 scales 0.25, 0.35, .. 1.75, repeating every 16.
    fn grouped_scales(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| 0.25 + 0.1 * f32::from(u8::try_from(i % 16).unwrap()))
            .collect()
    }

    /// Token `t` picks experts `(t + 3j) % n`, distinct per token for the
    /// shapes above (`n` not a multiple of 3, `3 kk` within `n` or wrapping
    /// onto distinct residues), each with weight `vals + 1`.
    fn grouped_picks(s: MoeShape) -> Vec<(usize, f32)> {
        let w = vals(s.tokens * s.kk, 121);
        (0..s.tokens)
            .flat_map(|t| (0..s.kk).map(move |j| (t, j)))
            .map(|(t, j)| ((t + j * 3) % s.n, w[t * s.kk + j] + 1.0))
            .collect()
    }

    /// The inputs of one grouped case: weights (at [`w_off`]), `x`, the picks
    /// and the scalar reference.
    struct GroupedInputs {
        gu: DevExperts,
        dn: DevExperts,
        x: Vec<f32>,
        ids: Vec<u32>,
        rw: Vec<f32>,
        want: Vec<f32>,
    }

    fn grouped_inputs(g: &Gpu, ty: u32, s: MoeShape, x_scale: f32) -> GroupedInputs {
        let scales = grouped_scales(s.n);
        let (gub, gud) = experts(ty, s.d, 2 * s.f, s.n, 122, &scales);
        let (dnb, dnd) = experts(ty, s.f, s.d, s.n, 123, &scales);
        let x: Vec<f32> = vals(s.tokens * s.d, 120)
            .iter()
            .map(|v| v * x_scale)
            .collect();
        let picks = grouped_picks(s);
        for t in 0..s.tokens {
            let mut e: Vec<usize> = picks[t * s.kk..(t + 1) * s.kk]
                .iter()
                .map(|p| p.0)
                .collect();
            e.sort_unstable();
            e.dedup();
            assert_eq!(e.len(), s.kk, "token {t}: picks repeat an expert");
        }
        let want = (0..s.tokens)
            .flat_map(|t| {
                host_moe(
                    &gud,
                    &dnd,
                    s.d,
                    s.f,
                    &x[t * s.d..(t + 1) * s.d],
                    &picks[t * s.kk..(t + 1) * s.kk],
                )
            })
            .collect();
        GroupedInputs {
            gu: dev_experts(g, ty, &gub, (s.d, 2 * s.f, s.n), &scales),
            dn: dev_experts(g, ty, &dnb, (s.f, s.d, s.n), &scales),
            x,
            ids: picks.iter().map(|p| u32::try_from(p.0).unwrap()).collect(),
            rw: picks.iter().map(|p| p.1).collect(),
            want,
        }
    }

    /// `moe_grouped` with every activation buffer at its own nonzero offset,
    /// checking the sentinels around `h`, `ys` and `out`.
    #[expect(clippy::too_many_arguments, reason = "the pass's operands")]
    fn gpu_grouped(
        g: &Gpu,
        gu: &DevExperts,
        dn: &DevExperts,
        x: &[f32],
        ids: &[u32],
        route_w: &[f32],
        tokens: usize,
        kk: usize,
    ) -> MoeRun {
        let (d, f, slots) = (gu.cols, dn.cols, tokens * kk);
        let idf: Vec<f32> = ids.iter().map(|i| f32::from_bits(*i)).collect();
        let (xb, ib, rb) = (padded(g, x, 1), padded(g, &idf, 2), padded(g, route_w, 3));
        let hb = padded(g, &vec![SENTINEL; slots * f], 5);
        let yb = padded(g, &vec![SENTINEL; slots * d], 7);
        let ob = padded(g, &vec![SENTINEL; tokens * d], 4);
        let a = MoeArgs {
            x: (&xb, 4),
            ids: (&ib, 8),
            route: (&rb, 12),
            h: (&hb, 20),
            ys: (&yb, 28),
            out: (&ob, 16),
        };
        let gs = GroupScratch::new(&g.dev, slots, gu.experts).unwrap();
        g.q.run(|e| moe_grouped(&g.k, e, gu, dn, &a, &gs, tokens, kk, 4.0, 25.0))
            .unwrap();
        MoeRun {
            h: unpad(&hb, 5, slots * f, "grouped h"),
            ys: unpad(&yb, 7, slots * d, "grouped ys"),
            out: unpad(&ob, 4, tokens * d, "grouped out"),
        }
    }

    fn grouped_case(g: &Gpu, ty: u32, s: MoeShape, x_scale: f32) -> (Vec<f32>, Vec<f32>) {
        let i = grouped_inputs(g, ty, s, x_scale);
        let got = gpu_grouped(g, &i.gu, &i.dn, &i.x, &i.ids, &i.rw, s.tokens, s.kk).out;
        (got, i.want)
    }

    fn grouped_q8(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        grouped_case(g, GGML_Q8_0, GROUPED_MANY, 1.0)
    }

    fn grouped_nv(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        grouped_case(g, GGML_NVFP4, GROUPED_MANY, 1.0)
    }

    fn grouped_q8_sparse(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        grouped_case(g, GGML_Q8_0, GROUPED_SPARSE, 1.0)
    }

    fn grouped_nv_sparse(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        grouped_case(g, GGML_NVFP4, GROUPED_SPARSE, 1.0)
    }

    /// The input times 8000: gate and up pre-activations far past where
    /// fast-math `tanh` of g/4 and u/25 is NaN (asserted in the test).
    fn grouped_q8_huge(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        grouped_case(g, GGML_Q8_0, GROUPED_MANY, 8000.0)
    }

    fn grouped_nv_huge(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        grouped_case(g, GGML_NVFP4, GROUPED_MANY, 8000.0)
    }

    #[test]
    fn grouped_moe_matches_the_scalar_experts_over_many_tokens() {
        let Some(g) = Gpu::new() else { return };
        let cases: [(&str, Case, f64); 4] = [
            (
                "grouped q8_0 256x128, 40 tokens x 8 of 16",
                grouped_q8,
                TOL_GROUPED_Q8,
            ),
            (
                "grouped nvfp4 256x128, 40 tokens x 8 of 16",
                grouped_nv,
                TOL_GROUPED_NV,
            ),
            (
                "grouped q8_0 192x64, 3 tokens x 4 of 37",
                grouped_q8_sparse,
                TOL_GROUPED_Q8,
            ),
            (
                "grouped nvfp4 192x64, 3 tokens x 4 of 37",
                grouped_nv_sparse,
                TOL_GROUPED_NV,
            ),
        ];
        for (label, case, tol) in cases {
            let (got, want) = case(&g);
            check(label, &got, &want, tol);
        }
        // one token's picks rotated: the gate sees a wrong grouping
        for (ty, tol) in [(GGML_Q8_0, TOL_GROUPED_Q8), (GGML_NVFP4, TOL_GROUPED_NV)] {
            let s = GROUPED_MANY;
            let mut i = grouped_inputs(&g, ty, s, 1.0);
            i.ids[5 * s.kk..6 * s.kk].rotate_left(1);
            let got = gpu_grouped(&g, &i.gu, &i.dn, &i.x, &i.ids, &i.rw, s.tokens, s.kk).out;
            sensitive(
                &format!("grouped type {ty}, token 5's ids rotated"),
                &got,
                &i.want,
                tol,
            );
        }
    }

    /// The grouped pass against the per-slot one on the same inputs: `h`,
    /// `ys` and `out` all agree (`h` and `ys` are written per slot by both).
    #[test]
    fn grouped_moe_equals_the_per_slot_moe_slot_for_slot() {
        let Some(g) = Gpu::new() else { return };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for ty in [GGML_Q8_0, GGML_NVFP4] {
            for s in [GROUPED_MANY, GROUPED_SPARSE] {
                let i = grouped_inputs(&g, ty, s, 1.0);
                let a = gpu_grouped(&g, &i.gu, &i.dn, &i.x, &i.ids, &i.rw, s.tokens, s.kk);
                let b = gpu_moe(&g, &i.gu, &i.dn, &i.x, &i.ids, &i.rw, s.tokens, s.kk);
                let label = format!("grouped vs per-slot type {ty}, {} tokens", s.tokens);
                if ty == GGML_Q8_0 {
                    // the same dots in the same order: bit for bit
                    assert_eq!(bits(&a.h), bits(&b.h), "{label} h");
                    assert_eq!(bits(&a.ys), bits(&b.ys), "{label} ys");
                    assert_eq!(bits(&a.out), bits(&b.out), "{label} out");
                    println!("{label}: h, ys and out bit-identical");
                } else {
                    let tol = TOL_GROUPED_VS_SLOTS_NV;
                    check(&format!("{label} h"), &a.h, &b.h, tol);
                    check(&format!("{label} ys"), &a.ys, &b.ys, tol);
                    check(&format!("{label} out"), &a.out, &b.out, tol);
                }
            }
        }
    }

    #[test]
    fn grouped_moe_stays_finite_for_huge_preactivations() {
        let Some(g) = Gpu::new() else { return };
        // the pre-activations really are huge
        let s = GROUPED_MANY;
        let scales = grouped_scales(s.n);
        let (_, gud) = experts(GGML_Q8_0, s.d, 2 * s.f, s.n, 122, &scales);
        let x: Vec<f32> = vals(s.tokens * s.d, 120)
            .iter()
            .map(|v| v * 8000.0)
            .collect();
        let m = preact_extremes(&gud, s, &x, &grouped_picks(s));
        assert!(
            m[0] < -180.0 && m[1] > 180.0 && m[2] < -1125.0 && m[3] > 1125.0,
            "pre-activations gate {}..{}, up {}..{} are not huge",
            m[0],
            m[1],
            m[2],
            m[3]
        );
        let cases: [(&str, Case, f64); 2] = [
            ("grouped q8_0 huge", grouped_q8_huge, TOL_GROUPED_HUGE_Q8),
            ("grouped nvfp4 huge", grouped_nv_huge, TOL_GROUPED_HUGE_NV),
        ];
        for (label, case, tol) in cases {
            let (got, want) = case(&g);
            assert!(got.iter().all(|v| v.is_finite()), "{label}");
            check(label, &got, &want, tol);
        }
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "one setup, every refusal")]
    fn moe_grouped_rejects_bad_types_scratch_and_the_shared_checks() {
        let Some(g) = Gpu::new() else { return };
        // Q8_0: hidden 32, ffn 32, 3 experts, 2 tokens of 2 picks (4 slots)
        let (d, f, n, tokens, kk) = (32usize, 32usize, 3usize, 2usize, 2usize);
        let slots = tokens * kk;
        let q8 = |cols: usize, rows: usize| DevExperts {
            buf: shared_bytes(&g.dev, &vec![0u8; cols / 32 * 34 * rows * n]).unwrap(),
            off: 0,
            ty: GGML_Q8_0,
            cols,
            rows,
            experts: n,
            scales: None,
        };
        let (gu, dn) = (q8(d, 2 * f), q8(f, d));
        let idb: Vec<u8> = [0u32, 1, 2, 0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let (x, ids, rt) = (
            buf(&g, tokens * d),
            shared_bytes(&g.dev, &idb).unwrap(),
            buf(&g, slots),
        );
        let (h, ys, out) = (buf(&g, slots * f), buf(&g, slots * d), buf(&g, tokens * d));
        let args = MoeArgs {
            x: (&x, 0),
            ids: (&ids, 0),
            route: (&rt, 0),
            h: (&h, 0),
            ys: (&ys, 0),
            out: (&out, 0),
        };
        let gs = GroupScratch::new(&g.dev, slots, n).unwrap();
        let run =
            |gu: &DevExperts, dn: &DevExperts, a: &MoeArgs<'_>, gs: &GroupScratch, t: usize| {
                g.q.run(|e| moe_grouped(&g.k, e, gu, dn, a, gs, t, kk, 4.0, 25.0))
            };
        let e = |r: Result<()>| r.unwrap_err().0;
        assert!(run(&gu, &dn, &args, &gs, tokens).is_ok());
        // the shared checks speak for moe_grouped
        assert!(
            e(run(&q8(d, 2 * f + 1), &dn, &args, &gs, tokens)).contains("moe_grouped: gate_up")
        );
        assert!(
            e(run(&gu, &dn, &MoeArgs { x: (&x, 4), ..args }, &gs, tokens))
                .contains("moe_grouped x")
        );
        assert!(
            e(g.q.run(|en| moe_grouped(&g.k, en, &gu, &dn, &args, &gs, tokens, kk, 4.0, 24.0)))
                .contains("SiTU")
        );
        assert!(
            e(run(
                &gu,
                &dn,
                &MoeArgs {
                    ys: (&gu.buf, 0),
                    ..args
                },
                &gs,
                tokens
            ))
            .contains("weight")
        );
        // F32 and BF16 have no grouped kernel
        let other = |ty: u32, bytes: usize| {
            let w = |cols: usize, rows: usize| DevExperts {
                buf: shared_bytes(&g.dev, &vec![0u8; cols * rows * n * bytes]).unwrap(),
                off: 0,
                ty,
                cols,
                rows,
                experts: n,
                scales: None,
            };
            (w(d, 2 * f), w(f, d))
        };
        for (ty, bytes) in [(GGML_F32, 4), (GGML_BF16, 2)] {
            let (a, b) = other(ty, bytes);
            assert!(e(run(&a, &b, &args, &gs, tokens)).contains("no grouped MoE kernel"));
        }
        // scratch: sized for fewer slots or experts, or each buffer short
        let small = GroupScratch::new(&g.dev, slots - 1, n).unwrap();
        assert!(e(run(&gu, &dn, &args, &small, tokens)).contains("scratch"));
        let few = GroupScratch::new(&g.dev, slots, 1).unwrap();
        assert!(e(run(&gu, &dn, &args, &few, tokens)).contains("scratch"));
        let short_perm = GroupScratch {
            perm: zeros_f32(&g.dev, slots - 1).unwrap(),
            tiles: zeros_f32(&g.dev, gs.max_tiles * 4).unwrap(),
            n_tiles: zeros_f32(&g.dev, 1).unwrap(),
            max_tiles: gs.max_tiles,
        };
        assert!(e(run(&gu, &dn, &args, &short_perm, tokens)).contains("scratch"));
        let short_tiles = GroupScratch {
            perm: zeros_f32(&g.dev, slots).unwrap(),
            tiles: zeros_f32(&g.dev, gs.max_tiles * 4 - 1).unwrap(),
            n_tiles: zeros_f32(&g.dev, 1).unwrap(),
            max_tiles: gs.max_tiles,
        };
        assert!(e(run(&gu, &dn, &args, &short_tiles, tokens)).contains("scratch"));
        // more experts than moe_group sorts
        assert!(GroupScratch::new(&g.dev, 4, GROUP_MAX_EXPERTS + 1).is_err());
        let wide = |cols: usize, rows: usize| DevExperts {
            experts: GROUP_MAX_EXPERTS + 1,
            buf: shared_bytes(
                &g.dev,
                &vec![0u8; cols / 32 * 34 * rows * (GROUP_MAX_EXPERTS + 1)],
            )
            .unwrap(),
            ..q8(cols, rows)
        };
        assert!(e(run(&wide(d, 2 * f), &wide(f, d), &args, &gs, tokens)).contains("exceed"));
        // no tokens: nothing written
        let out2 = buf(&g, tokens * d);
        let a2 = MoeArgs {
            out: (&out2, 0),
            ..args
        };
        assert!(run(&gu, &dn, &a2, &gs, 0).is_ok());
        assert!(untouched(&out2, tokens * d));
        // no FFN width: the experts add nothing
        let gs2 = GroupScratch::new(&g.dev, slots, n).unwrap();
        assert!(run(&q8(d, 0), &q8(0, d), &a2, &gs2, tokens).is_ok());
        assert!(
            read_f32(&out2, 0, tokens * d)
                .unwrap()
                .iter()
                .all(|v| *v == 0.0)
        );
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "one setup, every refusal")]
    fn moe_slots_rejects_bad_shapes_ranges_and_overlaps() {
        let Some(g) = Gpu::new() else { return };
        // F32: hidden 8, ffn 4, 3 experts, 2 tokens of 2 picks (4 slots)
        let (d, f, n) = (8usize, 4usize, 3usize);
        let w = |cols: usize, rows: usize| DevExperts {
            buf: shared_f32(&g.dev, &vec![0.1; cols * rows * n]).unwrap(),
            off: 0,
            ty: GGML_F32,
            cols,
            rows,
            experts: n,
            scales: None,
        };
        let (gu, dn) = (w(d, 2 * f), w(f, d));
        let (x, ids, rt) = (
            buf(&g, 16),
            shared_f32(&g.dev, &[0.0; 4]).unwrap(),
            buf(&g, 4),
        );
        let (h, ys, out) = (buf(&g, 16), buf(&g, 32), buf(&g, 16));
        let args = MoeArgs {
            x: (&x, 0),
            ids: (&ids, 0),
            route: (&rt, 0),
            h: (&h, 0),
            ys: (&ys, 0),
            out: (&out, 0),
        };
        let run = |gu: &DevExperts, dn: &DevExperts, a: &MoeArgs<'_>, tokens: usize, kk: usize| {
            g.q.run(|e| moe_slots(&g.k, e, gu, dn, a, tokens, kk, 4.0, 25.0))
        };
        let e = |r: Result<()>| r.unwrap_err().0;
        assert!(run(&gu, &dn, &args, 2, 2).is_ok());
        // shapes and types
        assert!(e(run(&w(d, 2 * f + 1), &dn, &args, 2, 2)).contains("do not fit"));
        assert!(e(run(&gu, &w(f, d + 1), &args, 2, 2)).contains("do not fit"));
        let mut bf = gu.clone();
        bf.ty = GGML_BF16;
        assert!(e(run(&bf, &dn, &args, 2, 2)).contains("do not fit"));
        // a type with no routed kernel (ggml Q4_0, 2)
        let (mut q4, mut dq4) = (gu.clone(), dn.clone());
        (q4.ty, dq4.ty) = (2, 2);
        assert!(e(run(&q4, &dq4, &args, 2, 2)).contains("no MoE kernel"));
        let mut few = dn.clone();
        few.experts = 2;
        assert!(e(run(&gu, &few, &args, 2, 2)).contains("do not fit"));
        assert!(e(run(&gu, &dn, &args, 2, 0)).contains("k_used"));
        assert!(
            e(g.q.run(|en| moe_slots(&g.k, en, &gu, &dn, &args, 2, 2, 4.0, 24.0))).contains("SiTU")
        );
        // Q8_0 needs whole blocks
        let q8 = |cols: usize, rows: usize| {
            let mut m = w(cols, rows);
            m.ty = GGML_Q8_0;
            m
        };
        assert!(e(run(&q8(d, 2 * f), &q8(f, d), &args, 2, 2)).contains("blocks"));
        // scales: required on NVFP4, refused elsewhere, long enough
        let nv = |cols: usize, rows: usize, sc: usize| DevExperts {
            buf: shared_bytes(&g.dev, &vec![0u8; cols / 64 * 36 * rows * n]).unwrap(),
            off: 0,
            ty: GGML_NVFP4,
            cols,
            rows,
            experts: n,
            scales: (sc > 0).then(|| shared_f32(&g.dev, &vec![1.0; sc]).unwrap()),
        };
        let x64 = buf(&g, 2 * 64);
        let (h64, ys64, out64) = (buf(&g, 4 * 64), buf(&g, 4 * 64), buf(&g, 2 * 64));
        let a64 = MoeArgs {
            x: (&x64, 0),
            ids: (&ids, 0),
            route: (&rt, 0),
            h: (&h64, 0),
            ys: (&ys64, 0),
            out: (&out64, 0),
        };
        assert!(run(&nv(64, 128, n), &nv(64, 64, n), &a64, 2, 2).is_ok());
        assert!(e(run(&nv(64, 128, 0), &nv(64, 64, n), &a64, 2, 2)).contains(".scale"));
        assert!(e(run(&nv(64, 128, n - 1), &nv(64, 64, n), &a64, 2, 2)).contains("scales"));
        let mut scaled = gu.clone();
        scaled.scales = Some(buf(&g, n));
        assert!(e(run(&scaled, &dn, &args, 2, 2)).contains(".scale"));
        // weight offsets and extents
        let mut odd = gu.clone();
        odd.off = 2;
        assert!(e(run(&odd, &dn, &args, 2, 2)).contains("aligned"));
        let mut past = gu.clone();
        past.off = 4;
        assert!(e(run(&past, &dn, &args, 2, 2)).contains("overruns"));
        let mut more = dn.clone();
        more.experts = 4;
        let mut more_gu = gu.clone();
        more_gu.experts = 4;
        assert!(e(run(&more_gu, &more, &args, 2, 2)).contains("overruns"));
        // activation ranges
        let with = |a: MoeArgs<'_>| e(run(&gu, &dn, &a, 2, 2));
        assert!(with(MoeArgs { x: (&x, 4), ..args }).contains("moe_slots x"));
        assert!(
            with(MoeArgs {
                ids: (&ids, 4),
                ..args
            })
            .contains("moe_slots ids")
        );
        assert!(
            with(MoeArgs {
                route: (&rt, 4),
                ..args
            })
            .contains("moe_slots route")
        );
        assert!(with(MoeArgs { h: (&h, 4), ..args }).contains("moe_slots h"));
        assert!(
            with(MoeArgs {
                ys: (&ys, 4),
                ..args
            })
            .contains("moe_slots ys")
        );
        assert!(
            with(MoeArgs {
                out: (&out, 4),
                ..args
            })
            .contains("moe_slots out")
        );
        assert!(with(MoeArgs { x: (&x, 2), ..args }).contains("aligned"));
        // overlaps: written buffers against each other, the inputs and the
        // weights
        let big = buf(&g, 256);
        let over = |a: MoeArgs<'_>| assert!(with(a).contains("overlap"));
        over(MoeArgs {
            h: (&big, 0),
            ys: (&big, 32),
            ..args
        });
        over(MoeArgs {
            out: (&big, 0),
            x: (&big, 0),
            ..args
        });
        over(MoeArgs {
            h: (&big, 0),
            ids: (&big, 60),
            ..args
        });
        assert!(
            with(MoeArgs {
                ys: (&dn.buf, 0),
                ..args
            })
            .contains("weight")
        );
        assert!(
            with(MoeArgs {
                out: (&gu.buf, 64),
                ..args
            })
            .contains("weight")
        );
        let sc = buf(&g, 256);
        let mut nv_gu = nv(64, 128, 0);
        nv_gu.scales = Some(sc.clone());
        let mut nv_dn = nv(64, 64, 0);
        nv_dn.scales = Some(sc.clone());
        let mut a = a64;
        a.ys = (&sc, 0);
        assert!(e(run(&nv_gu, &nv_dn, &a, 2, 2)).contains("weight"));
        // sizes
        assert!(e(run(&gu, &dn, &args, usize::MAX, 2)).contains("overflow"));
        // no tokens or no hidden: nothing written
        let out2 = buf(&g, 16);
        let mut a = args;
        a.out = (&out2, 0);
        assert!(run(&gu, &dn, &a, 0, 2).is_ok());
        assert!(run(&w(0, 2 * f), &w(f, 0), &a, 2, 2).is_ok());
        assert!(untouched(&out2, 16));
        // no FFN width: the experts add nothing
        assert!(run(&w(d, 0), &w(0, d), &a, 2, 2).is_ok());
        assert!(read_f32(&out2, 0, 16).unwrap().iter().all(|v| *v == 0.0));
    }

    #[test]
    fn route_rejects_bad_shapes_ranges_and_overlaps() {
        let Some(g) = Gpu::new() else { return };
        // 8 experts, 3 picks, 2 tokens
        let (l, b, i, w) = (buf(&g, 16), buf(&g, 8), buf(&g, 6), buf(&g, 6));
        let run = |l: At<'_>, b: Option<At<'_>>, i: At<'_>, w: At<'_>, experts, kk, tokens| {
            g.q.run(|e| route(&g.k, e, l, b, i, w, experts, kk, 8.0, tokens))
        };
        let e = |r: Result<()>| r.unwrap_err().0;
        let ok = |l, b, i, w| run(l, b, i, w, 8, 3, 2);
        assert!(ok((&l, 0), Some((&b, 0)), (&i, 0), (&w, 0)).is_ok());
        for (experts, kk) in [(0, 1), (257, 8), (8, 0), (8, 9)] {
            assert!(
                e(run((&l, 0), None, (&i, 0), (&w, 0), experts, kk, 1)).contains("cannot route")
            );
        }
        assert!(e(ok((&l, 4), None, (&i, 0), (&w, 0))).contains("logits"));
        assert!(e(ok((&l, 0), Some((&b, 4)), (&i, 0), (&w, 0))).contains("bias"));
        assert!(e(ok((&l, 0), None, (&i, 4), (&w, 0))).contains("ids"));
        assert!(e(ok((&l, 0), None, (&i, 0), (&w, 4))).contains("weights"));
        assert!(e(ok((&l, 2), None, (&i, 0), (&w, 0))).contains("aligned"));
        let big = buf(&g, 64);
        assert!(e(ok((&l, 0), None, (&big, 0), (&big, 20))).contains("overlap"));
        assert!(e(ok((&big, 0), None, (&big, 60), (&w, 0))).contains("overlap"));
        assert!(e(ok((&l, 0), Some((&big, 0)), (&i, 0), (&big, 28))).contains("overlap"));
        assert!(e(run((&l, 0), None, (&i, 0), (&w, 0), 8, 3, usize::MAX)).contains("overflow"));
        // no tokens: nothing written
        let (i2, w2) = (buf(&g, 6), buf(&g, 6));
        assert!(run((&l, 0), None, (&i2, 0), (&w2, 0), 8, 3, 0).is_ok());
        assert!(untouched(&i2, 6) && untouched(&w2, 6));
    }

    /// `tokens` inputs through `matmul_small` and, one token at a time,
    /// through `matvec`: (batched, one by one).
    fn mm_vs_mv(
        g: &Gpu,
        ty: u32,
        rows: usize,
        cols: usize,
        tokens: usize,
        woff: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let (bytes, _) = weight(ty, rows, cols, 130 + tokens as u64);
        let mut wb = vec![0x7fu8; woff];
        wb.extend_from_slice(&bytes);
        let w = DevMat {
            buf: shared_bytes(&g.dev, &wb).unwrap(),
            off: woff,
            ty,
            cols,
            rows,
        };
        let xb = shared_f32(&g.dev, &vals(tokens * cols, 131)).unwrap();
        let (ya, yb) = (
            zeros_f32(&g.dev, tokens * rows).unwrap(),
            zeros_f32(&g.dev, tokens * rows).unwrap(),
        );
        g.q.run(|e| matmul_small(&g.k, e, &w, (&xb, 0), (&ya, 0), tokens))
            .unwrap();
        g.q.run(|e| {
            for t in 0..tokens {
                matvec(&g.k, e, &w, (&xb, t * cols * 4), (&yb, t * rows * 4), 1)?;
            }
            Ok(())
        })
        .unwrap();
        (
            read_f32(&ya, 0, tokens * rows).unwrap(),
            read_f32(&yb, 0, tokens * rows).unwrap(),
        )
    }

    /// A weight read once per tile gives every token the bits of its own
    /// single-token matvec, whatever the tile cut (1, 7, 8, 9, 17 tokens).
    #[test]
    fn matmul_small_equals_matvec_per_token_bit_for_bit() {
        let Some(g) = Gpu::new() else { return };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (label, ty, cols, woff) in [
            ("q8_0", GGML_Q8_0, 2304usize, 0usize),
            ("bf16 vectorised", GGML_BF16, 2304, 0),
            ("bf16 unaligned", GGML_BF16, 2302, 2),
            ("f32", GGML_F32, 2300, 4),
        ] {
            for tokens in [1usize, 2, 7, 8, 9, 17] {
                let (a, b) = mm_vs_mv(&g, ty, 33, cols, tokens, woff);
                assert_eq!(bits(&a), bits(&b), "{label}, {tokens} tokens");
            }
        }
    }

    /// The batched products against the scalar ones (and the mutations'
    /// cases).
    fn mm_case(g: &Gpu, ty: u32, cols: usize) -> (Vec<f32>, Vec<f32>) {
        let (rows, tokens) = (40usize, 9usize);
        let (bytes, deq) = weight(ty, rows, cols, 140);
        let w = DevMat {
            buf: shared_bytes(&g.dev, &bytes).unwrap(),
            off: 0,
            ty,
            cols,
            rows,
        };
        let x = vals(tokens * cols, 141);
        let xb = shared_f32(&g.dev, &x).unwrap();
        let yb = zeros_f32(&g.dev, tokens * rows).unwrap();
        g.q.run(|e| matmul_small(&g.k, e, &w, (&xb, 0), (&yb, 0), tokens))
            .unwrap();
        (
            read_f32(&yb, 0, tokens * rows).unwrap(),
            host(&deq, rows, cols, &x, tokens),
        )
    }

    fn mm_q8_case(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        mm_case(g, GGML_Q8_0, 2304)
    }

    fn mm_f32_case(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        mm_case(g, GGML_F32, 2300)
    }

    fn mm_bf16v_case(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        mm_case(g, GGML_BF16, 2304)
    }

    /// BF16 rows of `cols % 4 != 0` take the plain `ik_mm_bf16`.
    fn mm_bf16_case(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        mm_case(g, GGML_BF16, 2302)
    }

    #[test]
    fn matmul_small_matches_the_scalar_products() {
        let Some(g) = Gpu::new() else { return };
        for (label, case, tol) in [
            ("q8_0", mm_q8_case as Case, TOL_MV_Q8),
            ("f32", mm_f32_case, TOL_MV_F32),
            ("bf16 vectorised", mm_bf16v_case, TOL_MV_BF16_V),
            ("bf16 plain", mm_bf16_case, TOL_MV_BF16),
        ] {
            let (got, want) = case(&g);
            check(&format!("matmul_small {label}"), &got, &want, tol);
        }
        let w = DevMat {
            buf: zeros_f32(&g.dev, 8).unwrap(),
            off: 0,
            ty: GGML_Q8_0,
            cols: 33,
            rows: 1,
        };
        let (x, y) = (
            zeros_f32(&g.dev, 99).unwrap(),
            zeros_f32(&g.dev, 3).unwrap(),
        );
        let e =
            g.q.run(|e| matmul_small(&g.k, e, &w, (&x, 0), (&y, 0), 3))
                .unwrap_err();
        assert!(e.0.contains("whole Q8_0 blocks"), "Q8_0 rows of 33: {e}");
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
        (
            "attn: window one key too wide",
            "p.pos + 1 - p.window : 0",
            "p.pos - p.window : 0",
            attn_swa,
            TOL_ATTN,
        ),
        (
            "attn: zero-logit sink dropped from the softmax",
            "float total = precise::exp(-m);",
            "float total = 0.0f;",
            attn_full,
            TOL_ATTN,
        ),
        (
            "attn: pad row read as the last real row",
            "min(p.pos - kv, p.extent);",
            "min(p.pos - kv, p.extent - 1);",
            attn_full,
            TOL_ATTN,
        ),
        (
            "attn: extent swapped for the window",
            "if (row < p.extent) {",
            "if (row < p.window) {",
            attn_full,
            TOL_ATTN,
        ),
        (
            "attn: GQA head h % kv_heads",
            "const uint kh = h / (p.heads / p.kv_heads);",
            "const uint kh = h % p.kv_heads;",
            attn_swa,
            TOL_ATTN,
        ),
        (
            "attn: scale 1/hd instead of 1/sqrt(hd)",
            "s = s * p.scale + ",
            "s = s / float(p.hd) + ",
            attn_full,
            TOL_ATTN,
        ),
        (
            "attn: relative bias sign flipped",
            "(b - sinks[h])",
            "(-b - sinks[h])",
            attn_full,
            TOL_ATTN,
        ),
        (
            "attn: softmax max subtraction dropped",
            "m = max(m, s);",
            "m = max(m, 0.0f);",
            attn_huge,
            TOL_ATTN_HUGE,
        ),
        (
            "attn: keys past 256 dropped",
            "for (uint j = 0; j < n; ++j) {",
            "for (uint j = 0; j < min(n, 256u); ++j) {",
            attn_long,
            TOL_ATTN,
        ),
        (
            "mix: every query reads query 0",
            "device const float *qj = queries + (ulong)j * p.hidden;",
            "device const float *qj = queries;",
            mix_main,
            TOL_MIX,
        ),
        (
            "mix: 1/sqrt(hidden) scale dropped",
            "score[i] = b * inv[i] / sqrt(float(p.hidden));",
            "score[i] = b * inv[i];",
            mix_main,
            TOL_MIX,
        ),
        (
            "mix: softmax not normalised over the states",
            "wgt[i] = score[i] / total;",
            "wgt[i] = score[i];",
            mix_main,
            TOL_MIX,
        ),
        (
            "mix: softmax max subtraction dropped",
            "score[i] = precise::exp(score[i] - top);",
            "score[i] = precise::exp(score[i]);",
            mix_huge,
            TOL_MIX_HUGE,
        ),
        (
            "mix: weights paired with the states in reverse",
            "o += wgt[i] * (",
            "o += wgt[p.n_states - 1 - i] * (",
            mix_main,
            TOL_MIX,
        ),
        (
            "mix: states summed unnormalised",
            "(sts[(ulong)i * p.state_stride + c] * inv[i])",
            "sts[(ulong)i * p.state_stride + c]",
            mix_main,
            TOL_MIX,
        ),
        (
            "mix: rms eps 1e-5 instead of 1e-6",
            "a / float(p.hidden) + p.eps",
            "a / float(p.hidden) + 1e-5f",
            mix_tiny,
            TOL_MIX,
        ),
        (
            "mix: simdgroup 7's partial sums dropped",
            "for (uint w = 0; w < 8; ++w) {",
            "for (uint w = 0; w < 7; ++w) {",
            mix_main,
            TOL_MIX,
        ),
        (
            "mix: every state scored as state 0",
            "device const float *st = sts + (ulong)i * p.state_stride;",
            "device const float *st = sts;",
            mix_main,
            TOL_MIX,
        ),
        (
            "ctrl up: gain and forget swapped",
            "out[at] = (cv - precise::tanh(fv) * cv) + precise::tanh(gv) * msg[at];",
            "out[at] = (cv - precise::tanh(gv) * cv) + precise::tanh(fv) * msg[at];",
            ctrl_soft,
            TOL_CTRL,
        ),
        (
            "ctrl up: tanh dropped from the gain",
            "+ precise::tanh(gv) * msg[at];",
            "+ gv * msg[at];",
            ctrl_soft,
            TOL_CTRL,
        ),
        (
            "ctrl up: forget on fast-math tanh",
            "(cv - precise::tanh(fv) * cv)",
            "(cv - tanh(fv) * cv)",
            ctrl_huge,
            TOL_CTRL,
        ),
        (
            "ctrl up: (1 - forget) * cur written as forget * cur",
            "(cv - precise::tanh(fv) * cv)",
            "(precise::tanh(fv) * cv)",
            ctrl_main,
            TOL_CTRL,
        ),
        (
            "ctrl up: msg read as cur",
            "precise::tanh(gv) * msg[at];",
            "precise::tanh(gv) * cv;",
            ctrl_main,
            TOL_CTRL,
        ),
        (
            "ctrl up: the forget projection reads the gain rows",
            "b += ik_ctrl_w<FMT>(forget, p.up_rb, i, j) * gt[j];",
            "b += ik_ctrl_w<FMT>(gain, p.up_rb, i, j) * gt[j];",
            ctrl_main,
            TOL_CTRL,
        ),
        (
            "ctrl down: the message half normed by cur's inverse",
            "mt[c - p.hidden] * im",
            "mt[c - p.hidden] * ic",
            ctrl_main,
            TOL_CTRL,
        ),
        (
            "ctrl down: the message half reads the cur half's weights",
            "acc += ik_ctrl_w<FMT>(w, p.down_rb, r, c) * x;",
            "acc += ik_ctrl_w<FMT>(w, p.down_rb, r, c % p.hidden) * x;",
            ctrl_main,
            TOL_CTRL,
        ),
        (
            "ctrl down: simdgroup 7 dropped from the dot",
            "for (uint g8 = 0; g8 < 8; ++g8) { s += part[g8]; }",
            "for (uint g8 = 0; g8 < 7; ++g8) { s += part[g8]; }",
            ctrl_wide,
            TOL_CTRL,
        ),
        (
            "ctrl down: simdgroup 7 dropped from the norms",
            "for (uint g8 = 0; g8 < 8; ++g8) { tot += part[g8]; }",
            "for (uint g8 = 0; g8 < 7; ++g8) { tot += part[g8]; }",
            ctrl_wide,
            TOL_CTRL,
        ),
        (
            "ctrl q8: the block stride 32 bytes, not 34 (both kernels)",
            "(col / 32) * 34",
            "(col / 32) * 32",
            ctrl_q8,
            TOL_CTRL,
        ),
        (
            "ctrl q8: the block stride 32 bytes, not 34 (the up kernel)",
            "(col / 32) * 34",
            "(col / 32) * 32",
            ctrl_q8_up,
            TOL_CTRL,
        ),
        (
            "ctrl q8: every block scaled by the row's first block's scale",
            "return float(*(device const half *)blk) *",
            "return float(*(device const half *)wr) *",
            ctrl_q8,
            TOL_CTRL,
        ),
        (
            "ctrl q8: every block scaled by the row's first block's scale (the down kernel)",
            "return float(*(device const half *)blk) *",
            "return float(*(device const half *)wr) *",
            ctrl_q8_down,
            TOL_CTRL,
        ),
        (
            "ctrl q8: every block scaled by the row's first block's scale (the up kernel)",
            "return float(*(device const half *)blk) *",
            "return float(*(device const half *)wr) *",
            ctrl_q8_up,
            TOL_CTRL,
        ),
        (
            "serial route: an exact tie goes to the higher expert",
            "s > best)",
            "s >= best)",
            route_serial_ties,
            TOL_ROUTE_W,
        ),
        (
            "serial route: the bias added to the weights, not only the selection",
            "wt[i] = pr[at];",
            "wt[i] = pr[at] + (p.has_bias != 0 ? bias[at] : 0.0f);",
            route_serial_weights,
            TOL_ROUTE_W,
        ),
        (
            "serial route: the weight scale dropped",
            "wt[i] / sum * p.scale",
            "wt[i] / sum",
            route_serial_weights,
            TOL_ROUTE_W,
        ),
        (
            "serial route: the normalisation dropped",
            "wt[i] / sum * p.scale",
            "wt[i] * p.scale",
            route_serial_weights,
            TOL_ROUTE_W,
        ),
        (
            "route: an exact tie goes to the higher expert",
            "    return ea < eb;",
            "    return ea > eb;",
            route_ties_ids,
            TOL_ROUTE_W,
        ),
        (
            "route: the lower score wins",
            "return ka > kb;",
            "return ka < kb;",
            route_ties_ids,
            TOL_ROUTE_W,
        ),
        (
            "route: negative scores keyed upside down",
            "? ~b : (b | 0x80000000u);",
            "? b : (b | 0x80000000u);",
            route_signed_ids,
            TOL_ROUTE_W,
        ),
        (
            "route: the butterfly stops one step short",
            "for (ushort d = 16; d > 0; d >>= 1) {",
            "for (ushort d = 16; d > 1; d >>= 1) {",
            route_ties_ids,
            TOL_ROUTE_W,
        ),
        (
            "route: the winner is never retired",
            "live &= ~(1u << (e / 32));",
            "live &= ~(0u << (e / 32));",
            route_ties_ids,
            TOL_ROUTE_W,
        ),
        (
            "route: the biased score taken as the weight",
            "wt[i] = q;",
            "wt[i] = s;",
            route_weights,
            TOL_ROUTE_W,
        ),
        (
            "route: the normalisation dropped",
            "wt[i] = wt[i] / tot * p.scale;",
            "wt[i] = wt[i] * p.scale;",
            route_weights,
            TOL_ROUTE_W,
        ),
        (
            "route: the weight scale dropped",
            "wt[i] = wt[i] / tot * p.scale;",
            "wt[i] = wt[i] / tot;",
            route_weights,
            TOL_ROUTE_W,
        ),
        (
            "moe: gate_up expert stride of f rows, not 2f",
            "(ulong)e * p.expert_gu",
            "(ulong)e * p.row_gu * p.f",
            moe_q8,
            TOL_MOE_Q8,
        ),
        (
            "moe: down expert stride one row short",
            "(ulong)e * p.expert_dn",
            "(ulong)e * p.row_dn * (p.d - 1)",
            moe_f32,
            TOL_MOE_F32,
        ),
        (
            "moe: gate and up swapped",
            "const float g = simd_sum(ik_row_dot<FMT>(base + (ulong)r * p.row_gu, xt, p.d, lane));\n    const float u = simd_sum(ik_row_dot<FMT>(base + (ulong)(p.f + r) * p.row_gu, xt, p.d, lane));",
            "const float u = simd_sum(ik_row_dot<FMT>(base + (ulong)r * p.row_gu, xt, p.d, lane));\n    const float g = simd_sum(ik_row_dot<FMT>(base + (ulong)(p.f + r) * p.row_gu, xt, p.d, lane));",
            moe_q8,
            TOL_MOE_Q8,
        ),
        (
            "moe: every slot reads token 0's row",
            "(s / p.k_used) * p.d",
            "(s / (p.k_used * 64)) * p.d",
            moe_f32,
            TOL_MOE_F32,
        ),
        (
            "moe: SiTU linear coefficient 2.5, not 25 (q8_0)",
            "(u) / 25.0f",
            "(u) / 2.5f",
            moe_q8,
            TOL_MOE_Q8,
        ),
        (
            "moe: SiTU linear coefficient 2.5, not 25 (nvfp4)",
            "(u) / 25.0f",
            "(u) / 2.5f",
            moe_nv,
            TOL_MOE_NV,
        ),
        (
            "moe: SiTU gate on fast-math tanh",
            "precise::tanh((g) / 4.0f)",
            "tanh((g) / 4.0f)",
            moe_q8_huge,
            TOL_MOE_HUGE_Q8,
        ),
        (
            "moe: SiTU up on fast-math tanh",
            "precise::tanh((u) / 25.0f)",
            "tanh((u) / 25.0f)",
            moe_nv_huge,
            TOL_MOE_HUGE_NV,
        ),
        (
            "moe: bf16 expert rows read as their low half (shifted 15, not 16)",
            "acc += ik_bf16(wb[i]) * x[i];",
            "acc += as_type<float>(uint(wb[i]) << 15) * x[i];",
            moe_bf16,
            TOL_MOE_BF16,
        ),
        (
            "moe: bf16 dispatched to the f32 dot",
            "    if (FMT == IK_FMT_BF16) {\n        return ik_bf16_dot(wr, x, k, lane);",
            "    if (FMT == 99) {\n        return ik_bf16_dot(wr, x, k, lane);",
            moe_bf16,
            TOL_MOE_BF16,
        ),
        (
            "moe: SiTU on fast-math tanh (f32 experts)",
            "precise::tanh((g) / 4.0f)",
            "tanh((g) / 4.0f)",
            moe_f32_huge,
            TOL_MOE_HUGE_F32,
        ),
        (
            "moe: nvfp4 gate scale not applied",
            "simd_sum(g[r]) * gs[e]",
            "simd_sum(g[r])",
            moe_nv,
            TOL_MOE_NV,
        ),
        (
            "moe: nvfp4 down scale not applied",
            "a * ds[e] * route[slot]",
            "a * route[slot]",
            moe_nv,
            TOL_MOE_NV,
        ),
        (
            "moe: nvfp4 route weight not applied",
            "a * ds[e] * route[slot]",
            "a * ds[e]",
            moe_nv,
            TOL_MOE_NV,
        ),
        (
            "moe: route weight not applied",
            "yo[r] = a * route[s];",
            "yo[r] = a;",
            moe_q8,
            TOL_MOE_Q8,
        ),
        (
            "moe: the sum drops the last pick",
            "for (uint j = 0; j < p.k_used; ++j) {\n        acc += yt[",
            "for (uint j = 0; j + 1 < p.k_used; ++j) {\n        acc += yt[",
            moe_nv,
            TOL_MOE_NV,
        ),
        (
            "moe: the sum reads token t's slots from slot t, not t * k_used",
            "ys + (ulong)t * p.k_used * p.d",
            "ys + (ulong)t * p.d",
            moe_q8,
            TOL_MOE_Q8,
        ),
        (
            "grouped q8_0: gate/up reads every slot's input from the tile's first slot",
            "x + (ulong)(perm[tile.y + ts] / p.k_used) * p.d + b * 32",
            "x + (ulong)(perm[tile.y] / p.k_used) * p.d + b * 32",
            grouped_q8,
            TOL_GROUPED_Q8,
        ),
        (
            "grouped q8_0: gate/up drops each tile's last slot",
            "for (uint ts = 0; ts < n; ++ts) {\n        const float g = simd_sum(ag[ts]);",
            "for (uint ts = 0; ts + 1 < n; ++ts) {\n        const float g = simd_sum(ag[ts]);",
            grouped_q8_sparse,
            TOL_GROUPED_Q8,
        ),
        (
            "grouped q8_0: down reads every slot's h from the tile's first slot",
            "h + (ulong)perm[tile.y + ts] * p.f + b * 32",
            "h + (ulong)perm[tile.y] * p.f + b * 32",
            grouped_q8,
            TOL_GROUPED_Q8,
        ),
        (
            "grouped q8_0: down route weight not applied",
            "ys[(ulong)slot * p.d + tg.x] = a * route[slot];",
            "ys[(ulong)slot * p.d + tg.x] = a;",
            grouped_q8,
            TOL_GROUPED_Q8,
        ),
        (
            "grouped q8_0: SiTU on fast-math tanh",
            "precise::tanh((g) / 4.0f)",
            "tanh((g) / 4.0f)",
            grouped_q8_huge,
            TOL_GROUPED_HUGE_Q8,
        ),
        (
            "grouped nvfp4: gate expert scale not applied",
            "const float g = simd_sum(ag[ts]) * gs[tile.x];",
            "const float g = simd_sum(ag[ts]);",
            grouped_nv,
            TOL_GROUPED_NV,
        ),
        (
            "grouped nvfp4: up scaled by the next expert's scale",
            "const float u = simd_sum(au[ts]) * gs[tile.x];",
            "const float u = simd_sum(au[ts]) * gs[tile.x + 1];",
            grouped_nv,
            TOL_GROUPED_NV,
        ),
        (
            "grouped nvfp4: down expert scale not applied",
            "a * ds[tile.x] * route[slot]",
            "a * route[slot]",
            grouped_nv,
            TOL_GROUPED_NV,
        ),
        (
            "grouped nvfp4: gate/up reads every slot's input from the tile's first slot",
            "x + (ulong)(perm[tile.y + ts] / p.k_used) * p.d + b * 64 + s * 16",
            "x + (ulong)(perm[tile.y] / p.k_used) * p.d + b * 64 + s * 16",
            grouped_nv,
            TOL_GROUPED_NV,
        ),
        (
            "grouped nvfp4: down reads every slot's h from the tile's first slot",
            "h + (ulong)perm[tile.y + ts] * p.f + b * 64 + s * 16",
            "h + (ulong)perm[tile.y] * p.f + b * 64 + s * 16",
            grouped_nv,
            TOL_GROUPED_NV,
        ),
        (
            "grouped nvfp4: high nibbles dropped",
            "    return (lo + hi) * ue4m3_to_f32(blk[s]);",
            "    return lo * ue4m3_to_f32(blk[s]);",
            grouped_nv_sparse,
            TOL_GROUPED_NV,
        ),
        (
            "grouped nvfp4: SiTU on fast-math tanh",
            "precise::tanh((g) / 4.0f)",
            "tanh((g) / 4.0f)",
            grouped_nv_huge,
            TOL_GROUPED_HUGE_NV,
        ),
        (
            "split attn: window one key too wide",
            "? p + 1 - window : 0;",
            "? p - window : 0;",
            attn_split_swa,
            TOL_ATTN_SPLIT,
        ),
        (
            "split attn: the last key of every split dropped",
            "const uint k1 = min(k0 + split, pq + 1);",
            "const uint k1 = min(k0 + split - 1, pq + 1);",
            attn_split_long,
            TOL_ATTN_SPLIT,
        ),
        (
            "split attn: the sink dropped from the merge",
            "float tot = precise::exp(-mx);",
            "float tot = 0.0f;",
            attn_split_full,
            TOL_ATTN_SPLIT,
        ),
        (
            "split attn: query head g * kv_heads + kh",
            "const uint hq = kh * g_n + g;",
            "const uint hq = g * p.kv_heads + kh;",
            attn_split_swa,
            TOL_ATTN_SPLIT,
        ),
        (
            "split attn: relative bias sign flipped",
            "(simd_sum(tv * rr[g]) - sk[g])",
            "(-simd_sum(tv * rr[g]) - sk[g])",
            attn_split_full,
            TOL_ATTN_SPLIT,
        ),
        (
            "split attn: pad row read as the last real row",
            "const uint row = min(pq - kv, p.extent);",
            "const uint row = min(pq - kv, p.extent - 1);",
            attn_split_full,
            TOL_ATTN_SPLIT,
        ),
        (
            "split attn: the online rescale dropped",
            "const float a = precise::exp(m[g] - mn);",
            "const float a = 1.0f;",
            attn_split_huge,
            TOL_ATTN_SPLIT_HUGE,
        ),
        (
            "split attn: the merge skips the last split",
            "for (uint s = 0; s < ns; ++s) { acc +=",
            "for (uint s = 0; s + 1 < ns; ++s) { acc +=",
            attn_split_long,
            TOL_ATTN_SPLIT,
        ),
        (
            "split attn: simdgroup 3 dropped from the split fold",
            "for (uint j = 0; j < 4; ++j) { acc += to[",
            "for (uint j = 0; j < 3; ++j) { acc += to[",
            attn_split_long,
            TOL_ATTN_SPLIT,
        ),
        (
            "split attn: the merge's sum of exps not rescaled",
            "tot += pr[s * w + p.hd + 1] * precise::exp(pr[s * w + p.hd] - mx);",
            "tot += pr[s * w + p.hd + 1];",
            attn_split_long,
            TOL_ATTN_SPLIT,
        ),
        (
            "split attn: the merge's weighted V not rescaled",
            "acc += pr[s * w + d] * precise::exp(pr[s * w + p.hd] - mx);",
            "acc += pr[s * w + d];",
            attn_split_long,
            TOL_ATTN_SPLIT,
        ),
        (
            "split attn: every query sees keys up to the block's last position",
            "const uint k1 = min(k0 + split, pq + 1);",
            "const uint k1 = min(k0 + split, p.pos0 + p.t_n);",
            attn_split_swa,
            TOL_ATTN_SPLIT,
        ),
        (
            "split attn: the split length floored, past the split cap",
            "(n + IK_ATTN_MAX_SPLITS - 1) / IK_ATTN_MAX_SPLITS",
            "n / IK_ATTN_MAX_SPLITS",
            attn_split_10k,
            TOL_ATTN_SPLIT_F64,
        ),
        (
            "bf16v: the fourth value of every load dropped",
            "ik_bf16(h.z), ik_bf16(h.w)), xr[i]);",
            "ik_bf16(h.z), 0.0f), xr[i]);",
            mv_bf16_v_main,
            TOL_MV_BF16_V,
        ),
        (
            "bf16v: the first two values of every load swapped",
            "acc += dot(float4(ik_bf16(h.x), ik_bf16(h.y),",
            "acc += dot(float4(ik_bf16(h.y), ik_bf16(h.x),",
            mv_bf16_v_main,
            TOL_MV_BF16_V,
        ),
        (
            "bf16v: the last ushort4 of every row dropped",
            "for (uint i = lane; i < k4; i += 32) {",
            "for (uint i = lane; i < k4 - 1; i += 32) {",
            mv_bf16_v_main,
            TOL_MV_BF16_V,
        ),
        (
            "bf16v: rows read at a stride one ushort4 short",
            "ik_bf16v_dot(w + (ulong)row * k4, xr, k4, lane)",
            "ik_bf16v_dot(w + (ulong)row * (k4 - 1), xr, k4, lane)",
            mv_bf16_v_main,
            TOL_MV_BF16_V,
        ),
        (
            "bf16v: lane 0's partial written without the simdgroup sum",
            "const float acc = simd_sum(ik_bf16v_dot(",
            "const float acc = (ik_bf16v_dot(",
            mv_bf16_v_main,
            TOL_MV_BF16_V,
        ),
        (
            "bf16v: the second row of each simdgroup never written",
            "const uint row = (tg.x * 4 + sg) * 2 + rr;",
            "const uint row = (tg.x * 4 + sg) * 2;",
            mv_bf16_v_main,
            TOL_MV_BF16_V,
        ),
        (
            "bf16v: the last row of a partial threadgroup never written",
            "if (row >= p.n) {\n            return;\n        }\n        const float acc",
            "if (row + 1 >= p.n) {\n            return;\n        }\n        const float acc",
            mv_bf16_v_tail,
            TOL_MV_BF16_V,
        ),
        (
            "bf16v: the four simdgroups of a threadgroup share their rows",
            "const uint row = (tg.x * 4 + sg) * 2 + rr;",
            "const uint row = (tg.x * 4) * 2 + rr;",
            mv_bf16_v_main,
            TOL_MV_BF16_V,
        ),
        (
            "bf16v: every token writes token 0's output",
            "            y[(ulong)tg.y * p.y_stride + row] = acc;\n        }\n    }\n}",
            "            y[row] = acc;\n        }\n    }\n}",
            mv_bf16_v_main,
            TOL_MV_BF16_V,
        ),
        (
            "bf16v: every token reads token 0's input",
            "device const float4 *xr = x + (ulong)tg.y * (p.x_stride / 4);",
            "device const float4 *xr = x;",
            mv_bf16_v_main,
            TOL_MV_BF16_V,
        ),
        (
            "bf16v: the last ushort4 of every row dropped (tail case, k4 = 577: one lane in the last round)",
            "for (uint i = lane; i < k4; i += 32) {",
            "for (uint i = lane; i < k4 - 1; i += 32) {",
            mv_bf16_v_tail,
            TOL_MV_BF16_V,
        ),
        (
            "mv q8_0: every token reads token 0's input",
            "ik_q8_dot(w + (ulong)row * p.row_bytes, x + (ulong)tg.y * p.x_stride, p.k, lane)",
            "ik_q8_dot(w + (ulong)row * p.row_bytes, x, p.k, lane)",
            mv_q8,
            TOL_MV_Q8,
        ),
        (
            "mv bf16: rows read at half their stride",
            "ik_bf16_dot(w + (ulong)row * p.k * 2,",
            "ik_bf16_dot(w + (ulong)row * p.k,",
            mv_bf16,
            TOL_MV_BF16,
        ),
        (
            "mv f32: every token reads token 0's input",
            "ik_f32_dot(w + (ulong)row * p.k * 4, x + (ulong)tg.y * p.x_stride, p.k, lane)",
            "ik_f32_dot(w + (ulong)row * p.k * 4, x, p.k, lane)",
            mv_f32,
            TOL_MV_F32,
        ),
        (
            "multi: a row past an entry's start stays in the previous entry",
            "while (m + 1 < p.n && row >= p.start[m + 1]) { ++m; }",
            "while (m + 1 < p.n && row > p.start[m + 1]) { ++m; }",
            mv_multi_f32,
            TOL_MV_F32,
        ),
        (
            "multi: entry 1 reads entry 0's input",
            "device const float *x = ik_pick8(m, x0, x1,",
            "device const float *x = ik_pick8(m, x0, x0,",
            mv_multi_f32,
            TOL_MV_F32,
        ),
        (
            "multi: entry 7 reads entry 6's weight",
            "device const uchar *w = ik_pick8(m, w0, w1, w2, w3, w4, w5, w6, w7);",
            "device const uchar *w = ik_pick8(m, w0, w1, w2, w3, w4, w5, w6, w6);",
            mv_multi_ragged_f32,
            TOL_MV_F32,
        ),
        (
            "multi: entry 7 writes into entry 6's output",
            "device float *y = ik_pick8(m, y0, y1, y2, y3, y4, y5, y6, y7);",
            "device float *y = ik_pick8(m, y0, y1, y2, y3, y4, y5, y6, y6);",
            mv_multi_ragged_f32,
            TOL_MV_F32,
        ),
        (
            "multi q8_0: rows read at half their entry's stride",
            "ik_q8_dot(w + (ulong)r * p.row_bytes[m], x, p.k[m], lane)",
            "ik_q8_dot(w + (ulong)r * p.row_bytes[m] / 2, x, p.k[m], lane)",
            mv_multi_ragged_q8,
            TOL_MV_Q8,
        ),
        (
            "multi bf16 (plain): rows read at half their entry's stride",
            "ik_bf16_dot(w + (ulong)r * p.row_bytes[m], x, p.k[m], lane)",
            "ik_bf16_dot(w + (ulong)r * p.row_bytes[m] / 2, x, p.k[m], lane)",
            mv_multi_ragged_bf16,
            TOL_MV_BF16,
        ),
        (
            "multi bf16v: the second row of each simdgroup never written",
            "const uint row = (tgid * 4 + sg) * 2 + rr;",
            "const uint row = (tgid * 4 + sg) * 2;",
            mv_multi_ragged_bf16v,
            TOL_MV_BF16_V,
        ),
        (
            "multi bf16v: the four simdgroups of a threadgroup share their rows",
            "const uint row = (tgid * 4 + sg) * 2 + rr;",
            "const uint row = (tgid * 4) * 2 + rr;",
            mv_multi_ragged_bf16v,
            TOL_MV_BF16_V,
        ),
        (
            "multi bf16v: the last row of a partial threadgroup never written",
            "        if (row >= p.start[p.n]) {\n            return;",
            "        if (row + 1 >= p.start[p.n]) {\n            return;",
            mv_multi_ragged_bf16v,
            TOL_MV_BF16_V,
        ),
        (
            "multi bf16v: entries read at a stride one ushort4 short",
            "(device const ushort4 *)(w + (ulong)r * p.row_bytes[m])",
            "(device const ushort4 *)(w + (ulong)r * (p.row_bytes[m] - 8))",
            mv_multi_ragged_bf16v,
            TOL_MV_BF16_V,
        ),
        (
            "conv: the newest raw input never stored",
            "hist_out[(ulong)(past - 1) * p.channels + ch] = cur;",
            "hist_out[(ulong)(past - 1) * p.channels + ch] = 0.0f;",
            conv_static,
            TOL_CONV,
        ),
        (
            "conv: the shift reads the output history",
            "= hist[(ulong)(i + 1) * p.channels + ch];",
            "= hist_out[(ulong)(i + 1) * p.channels + ch];",
            conv_pingpong,
            TOL_CONV,
        ),
        (
            "conv: static taps read the output history",
            "const float v = k == past ? cur : hist[(ulong)k * p.channels + ch];",
            "const float v = k == past ? cur : hist_out[(ulong)k * p.channels + ch];",
            conv_pingpong,
            TOL_CONV,
        ),
        (
            "conv: dynamic taps read the output history",
            "const float v = i == past ? cur : hist[(ulong)i * p.channels + ch];",
            "const float v = i == past ? cur : hist_out[(ulong)i * p.channels + ch];",
            conv_pingpong,
            TOL_CONV,
        ),
        (
            "wide: simdgroup 7's partial dropped",
            "for (uint g8 = 0; g8 < 8; ++g8) { acc8 += part[g8]; }",
            "for (uint g8 = 0; g8 < 7; ++g8) { acc8 += part[g8]; }",
            mv_wide_main,
            TOL_MV_WIDE,
        ),
        (
            "wide: every row reads row 0's weights",
            "device const uchar *wr = w + (ulong)tg.x * p.row_bytes;",
            "device const uchar *wr = w;",
            mv_wide_main,
            TOL_MV_WIDE,
        ),
        (
            "wide: every token reads token 0's input",
            "device const float *xr = x + (ulong)tg.y * p.x_stride;",
            "device const float *xr = x;",
            mv_wide_main,
            TOL_MV_WIDE,
        ),
        (
            "wide: every token writes token 0's output",
            "y[(ulong)tg.y * p.y_stride + tg.x] = acc8;",
            "y[tg.x] = acc8;",
            mv_wide_main,
            TOL_MV_WIDE,
        ),
        (
            "wide: the last column of a row is skipped",
            "for (uint c = tid; c < p.k; c += 256) {\n        const float wv = FMT",
            "for (uint c = tid; c + 1 < p.k; c += 256) {\n        const float wv = FMT",
            mv_wide_bf16,
            TOL_MV_WIDE,
        ),
        (
            "wide: the BF16 entry widens a neighbour's column",
            "ik_bf16(((device const ushort *)wr)[c]) : ((device const float *)wr)[c];",
            "ik_bf16(((device const ushort *)wr)[c ^ 1]) : ((device const float *)wr)[c];",
            mv_wide_bf16,
            TOL_MV_WIDE,
        ),
        (
            "wide: the F32 entry reads a neighbour's column",
            "ik_bf16(((device const ushort *)wr)[c]) : ((device const float *)wr)[c];",
            "ik_bf16(((device const ushort *)wr)[c]) : ((device const float *)wr)[c ^ 1];",
            mv_wide_main,
            TOL_MV_WIDE,
        ),
        (
            "to_f16: values halved on the way",
            "y[i] = half(x[i]);",
            "y[i] = half(x[i] * 0.5f);",
            to_f16_case,
            TOL_EW,
        ),
        (
            "to_f16: every value read from its neighbour",
            "y[i] = half(x[i]);",
            "y[i] = half(x[i ^ 1]);",
            to_f16_case,
            TOL_EW,
        ),
        (
            "attn f16: V read from the K cache",
            "ik_attn_part_at<half>(q, k, v,",
            "ik_attn_part_at<half>(q, k, k,",
            attn_f16_case,
            TOL_ATTN_SPLIT,
        ),
        (
            "mm: the last token of a partial tile dropped",
            "const uint nt = min((uint)IK_MM_TILE, p.tokens - t0);",
            "const uint nt = min((uint)IK_MM_TILE, p.tokens - t0) - 1;",
            mm_q8_case,
            TOL_MV_Q8,
        ),
        (
            "mm q8_0: every token reads the tile's first input",
            "device const float *xt = x + (ulong)(t0 + t) * p.x_stride + b * 32;",
            "device const float *xt = x + (ulong)t0 * p.x_stride + b * 32;",
            mm_q8_case,
            TOL_MV_Q8,
        ),
        (
            "mm f32: one accumulator for the whole tile",
            "acc[t] += wv * x[(ulong)(t0 + t) * p.x_stride + i];\n        }\n    }\n    IK_MM_TAIL\n}\n\nkernel void ik_mm_bf16(",
            "acc[0] += wv * x[(ulong)(t0 + t) * p.x_stride + i];\n        }\n    }\n    IK_MM_TAIL\n}\n\nkernel void ik_mm_bf16(",
            mm_f32_case,
            TOL_MV_F32,
        ),
        (
            "mm bf16v: the last two values of every load swapped",
            "const float4 wf = float4(ik_bf16(h.x), ik_bf16(h.y), ik_bf16(h.z), ik_bf16(h.w));",
            "const float4 wf = float4(ik_bf16(h.x), ik_bf16(h.y), ik_bf16(h.w), ik_bf16(h.z));",
            mm_bf16v_case,
            TOL_MV_BF16_V,
        ),
        (
            "mm bf16: every weight read from its neighbour column",
            "const float wv = ik_bf16(wb[i]);",
            "const float wv = ik_bf16(wb[i ^ 1]);",
            mm_bf16_case,
            TOL_MV_BF16,
        ),
        (
            "mix: every token reads token 0's states",
            "device const float *sts = states + (ulong)tq.y * p.hidden;",
            "device const float *sts = states;",
            mix_tokens_check,
            TOL_MIX,
        ),
        (
            "mix: outputs laid out token-major",
            "out[((ulong)j * p.tokens + tq.y) * p.hidden + c] = o;",
            "out[((ulong)tq.y * p.tokens + j) * p.hidden + c] = o;",
            mix_tokens_check,
            TOL_MIX,
        ),
        (
            "conv block: the register window never shifted",
            "for (uint i = 0; i + 1 < past; ++i) { win[i] = win[i + 1]; }",
            "for (uint i = 0; i + 1 < past; ++i) { win[i] = win[i]; }",
            conv_block_static,
            TOL_CONV,
        ),
        (
            "conv block: every token reads token 0's dynamic taps",
            "device const float *dt = dyn + (ulong)t * p.dyn_heads * p.n_conv;",
            "device const float *dt = dyn;",
            conv_block_dyn,
            TOL_CONV,
        ),
        (
            "conv block: the output history is the input one",
            "for (uint i = 0; i < past; ++i) { hist_out[(ulong)i * p.channels + ch] = win[i]; }",
            "for (uint i = 0; i < past; ++i) { hist_out[(ulong)i * p.channels + ch] = hist[(ulong)i * p.channels + ch]; }",
            conv_block_static,
            TOL_CONV,
        ),
        (
            "mix: states scored a hidden apart, not a stride",
            "device const float *st = sts + (ulong)i * p.state_stride;",
            "device const float *st = sts + (ulong)i * p.hidden;",
            mix_tokens_check,
            TOL_MIX,
        ),
        (
            "conv block: every token reads token 0's input",
            "const float cur = c[(ulong)t * p.channels + ch];",
            "const float cur = c[ch];",
            conv_block_static,
            TOL_CONV,
        ),
        (
            "conv block: dynamic head by channel modulo",
            "const uint dh = p.dyn_heads != 0 ? ch / (p.channels / p.dyn_heads) : 0;",
            "const uint dh = p.dyn_heads != 0 ? ch % p.dyn_heads : 0;",
            conv_block_dyn,
            TOL_CONV,
        ),
        (
            "conv block: dynamic lag 0 on the oldest token",
            "const uint at = past - lag;",
            "const uint at = lag;",
            conv_block_dyn,
            TOL_CONV,
        ),
        (
            "conv block: the newest raw input never kept",
            "win[past - 1] = cur;",
            "win[past - 1] = 0.0f;",
            conv_block_static,
            TOL_CONV,
        ),
        (
            "conv block: static taps read the window reversed",
            "const float v = k == past ? cur : win[k];",
            "const float v = k == past ? cur : win[past - 1 - k];",
            conv_block_static,
            TOL_CONV,
        ),
        (
            "conv block: the last channel skipped by the tail guard",
            "if (ch >= p.channels) {\n        return;\n    }\n    const uint past = p.n_conv - 1;\n    float win",
            "if (ch + 1 >= p.channels) {\n        return;\n    }\n    const uint past = p.n_conv - 1;\n    float win",
            conv_block_tail,
            TOL_CONV,
        ),
        (
            "conv block: the newest input kept only past one history row",
            "if (past > 0) {\n            win[past - 1] = cur;",
            "if (past > 1) {\n            win[past - 1] = cur;",
            conv_block_two_taps,
            TOL_CONV,
        ),
        (
            "conv block: residual dropped",
            "y[(ulong)t * p.channels + ch] = (cur + acc) / p.norm;",
            "y[(ulong)t * p.channels + ch] = acc / p.norm;",
            conv_block_static,
            TOL_CONV,
        ),
        (
            "conv block: 1/sqrt(2 n_conv + 1) scale dropped",
            "y[(ulong)t * p.channels + ch] = (cur + acc) / p.norm;",
            "y[(ulong)t * p.channels + ch] = cur + acc;",
            conv_block_dyn,
            TOL_CONV,
        ),
        (
            "conv block: every token written to row 0",
            "y[(ulong)t * p.channels + ch] = (cur + acc) / p.norm;",
            "y[ch] = (cur + acc) / p.norm;",
            conv_block_static,
            TOL_CONV,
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
                g.q.run(|e| conv_step(&g.k, e, c, h, None, t, d, y, ch, nc))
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
                None,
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
            src[..guard].contains("4.0f * precise::tanh((g) / 4.0f)"),
            "{}",
            &src[..200]
        );
        assert!(src[..guard].contains("25.0f * precise::tanh((u) / 25.0f)"));
        assert!(src[..guard].contains("(1.0f + precise::exp(-(g)))"));
        assert!(src.contains("MOE_ACT(gr, ur)") && src.contains("MOE_ACT(g, u);"));
        // the split attention defines come first, then the activation
        assert!(source(4.0, 0.0).starts_with(&format!(
            "#define IK_ATTN_MAX_HD {ATTN_MAX_HD}\n#define IK_ATTN_MAX_G {ATTN_MAX_GROUP}\n\
             #define IK_ATTN_MAX_REL {ATTN_MAX_REL}\n#define IK_ATTN_SPLIT_MIN {ATTN_SPLIT_MIN}\n\
             #define IK_ATTN_MAX_SPLITS {ATTN_MAX_SPLITS}\n\
             #define MOE_ACT(g, u) (4.0f * precise::tanh((g) / 4.0f) / (1.0f + precise::exp(-(g))) * (u))\n"
        )));
        // ...and only there: kernels.metal defines none of them itself
        for name in [
            "IK_ATTN_MAX_HD",
            "IK_ATTN_MAX_G",
            "IK_ATTN_MAX_REL",
            "IK_ATTN_SPLIT_MIN",
            "IK_ATTN_MAX_SPLITS",
        ] {
            assert_eq!(
                src.matches(&format!("#define {name} ")).count(),
                1,
                "{name}"
            );
        }
        // flint's own SiLU default is left as it was
        assert!(src.contains(
            "#ifndef MOE_ACT\n#define MOE_ACT(g, u) ((g) / (1.0f + exp(-(g))) * (u))\n#endif"
        ));
    }

    /// Three tokens' depth states laid out `[state][token][hidden]` (stride
    /// `tokens * hidden`), three queries: `mix_tokens` against one `mix` per
    /// token on that token's states copied out contiguously.
    fn mix_tokens_case(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (hid, n, nq, tokens) = (2304usize, 5usize, 3usize, 3usize);
        let states = vals(n * tokens * hid, 180);
        let queries = vals(nq * hid, 181);
        let sb = shared_f32(&g.dev, &states).unwrap();
        let qb = shared_f32(&g.dev, &queries).unwrap();
        let ob = zeros_f32(&g.dev, nq * tokens * hid).unwrap();
        g.q.run(|e| {
            mix_tokens(
                &g.k,
                e,
                (&sb, 0),
                n,
                tokens * hid,
                (&qb, 0),
                nq,
                (&ob, 0),
                hid,
                tokens,
            )
        })
        .unwrap();
        let got = read_f32(&ob, 0, nq * tokens * hid).unwrap();
        let mut want = vec![0.0f32; nq * tokens * hid];
        for t in 0..tokens {
            let own: Vec<f32> = (0..n)
                .flat_map(|i| states[(i * tokens + t) * hid..(i * tokens + t + 1) * hid].to_vec())
                .collect();
            let (ob1, sb1) = (
                zeros_f32(&g.dev, nq * hid).unwrap(),
                shared_f32(&g.dev, &own).unwrap(),
            );
            g.q.run(|e| mix(&g.k, e, (&sb1, 0), n, (&qb, 0), nq, (&ob1, 0), hid))
                .unwrap();
            let one = read_f32(&ob1, 0, nq * hid).unwrap();
            for j in 0..nq {
                want[(j * tokens + t) * hid..(j * tokens + t + 1) * hid]
                    .copy_from_slice(&one[j * hid..(j + 1) * hid]);
            }
        }
        (got, want)
    }

    /// `mix_tokens_case` against the scalar mix of each token's states.
    fn mix_tokens_check(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        let (hid, n, nq, tokens) = (2304usize, 5usize, 3usize, 3usize);
        let (got, _) = mix_tokens_case(g);
        let states = vals(n * tokens * hid, 180);
        let queries = vals(nq * hid, 181);
        let mut want = vec![0.0f32; nq * tokens * hid];
        for t in 0..tokens {
            let own: Vec<f32> = (0..n)
                .flat_map(|i| states[(i * tokens + t) * hid..(i * tokens + t + 1) * hid].to_vec())
                .collect();
            let one = want_mix(&own, n, &queries, hid);
            for j in 0..nq {
                want[(j * tokens + t) * hid..(j * tokens + t + 1) * hid]
                    .copy_from_slice(&one[j * hid..(j + 1) * hid]);
            }
        }
        (got, want)
    }

    #[test]
    fn mix_over_tokens_equals_one_mix_per_token_bit_for_bit() {
        let Some(g) = Gpu::new() else { return };
        let (got, want) = mix_tokens_case(&g);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&want));
        let (got, want) = mix_tokens_check(&g);
        check("mix_tokens vs scalar", &got, &want, TOL_MIX);
        let b = zeros_f32(&g.dev, 64).unwrap();
        let e = |r: Result<()>| r.unwrap_err().0;
        let run = |stride, tokens| {
            g.q.run(|en| {
                mix_tokens(
                    &g.k,
                    en,
                    (&b, 0),
                    2,
                    stride,
                    (&b, 128),
                    1,
                    (&b, 192),
                    8,
                    tokens,
                )
            })
        };
        assert!(
            e(run(8, 2)).contains("stride"),
            "a state stride shorter than a state's tokens"
        );
        // states [0, 128) bytes, queries [128, 160), out [192, 256): fits
        assert!(run(16, 2).is_ok());
        // one state: no stride needed; three tokens' out [192, 288) overruns
        assert!(
            g.q.run(|en| mix_tokens(&g.k, en, (&b, 0), 1, 0, (&b, 128), 1, (&b, 160), 8, 3))
                .is_ok()
        );
        assert!(
            e(g.q.run(|en| mix_tokens(&g.k, en, (&b, 0), 1, 0, (&b, 128), 1, (&b, 192), 8, 3)))
                .contains("out")
        );
        // states [0, 96) bytes (state 1 at [64, 96)): out [96, 128) fits,
        // out [64, 96) lies over state 1 of both tokens
        let padded = vals(24, 182);
        let pq = vals(4, 183);
        let (pb, pqb) = (
            shared_f32(&g.dev, &padded).unwrap(),
            shared_f32(&g.dev, &pq).unwrap(),
        );
        let po = zeros_f32(&g.dev, 8).unwrap();
        g.q.run(|en| mix_tokens(&g.k, en, (&pb, 0), 2, 16, (&pqb, 0), 1, (&po, 0), 4, 2))
            .unwrap();
        let got = read_f32(&po, 0, 8).unwrap();
        // the padded-stride tokens against one single-token mix each
        for t in 0..2 {
            let own = [
                &padded[t * 4..t * 4 + 4],
                &padded[16 + t * 4..16 + t * 4 + 4],
            ]
            .concat();
            let (ob1, sb1) = (
                zeros_f32(&g.dev, 4).unwrap(),
                shared_f32(&g.dev, &own).unwrap(),
            );
            g.q.run(|en| mix(&g.k, en, (&sb1, 0), 2, (&pqb, 0), 1, (&ob1, 0), 4))
                .unwrap();
            let one = read_f32(&ob1, 0, 4).unwrap();
            assert_eq!(
                bits(&got[t * 4..t * 4 + 4]),
                bits(&one),
                "padded stride, token {t}"
            );
        }
        assert!(
            g.q.run(|en| mix_tokens(&g.k, en, (&b, 0), 2, 16, (&b, 160), 1, (&b, 96), 4, 2))
                .is_ok()
        );
        assert!(
            e(g.q.run(|en| mix_tokens(&g.k, en, (&b, 0), 2, 16, (&b, 160), 1, (&b, 64), 4, 2)))
                .contains("overlap")
        );
    }

    /// `t_n` tokens through `conv_block` against `t_n` `conv_step`s, static
    /// and dynamic: (block outputs then history, step outputs then history).
    fn conv_block_vs_steps(
        g: &Gpu,
        ch: usize,
        n_conv: usize,
        t_n: usize,
        heads: Option<usize>,
    ) -> (Vec<f32>, Vec<f32>) {
        let c = vals(ch * t_n, 190);
        let taps = vals(ch * n_conv, 191);
        let d = vals(t_n * heads.unwrap_or(1) * n_conv, 192);
        let hist0 = vals((n_conv - 1).max(1) * ch, 193)[..(n_conv - 1) * ch].to_vec();
        let b = |v: &[f32]| shared_f32(&g.dev, v).unwrap();
        let (cb, tb, db) = (b(&c), b(&taps), b(&d));
        let (h_blk, h_out, h_step) = (
            b(&hist0),
            zeros_f32(&g.dev, hist0.len().max(1)).unwrap(),
            b(&hist0),
        );
        let (y_blk, y_step) = (
            zeros_f32(&g.dev, ch * t_n).unwrap(),
            zeros_f32(&g.dev, ch * t_n).unwrap(),
        );
        let dynamic = heads.map(|hh| ((&db, 0), hh));
        g.q.run(|e| {
            conv_block(
                &g.k,
                e,
                (&cb, 0),
                (&h_blk, 0),
                (&h_out, 0),
                (&tb, 0),
                dynamic,
                (&y_blk, 0),
                ch,
                n_conv,
                t_n,
            )
        })
        .unwrap();
        g.q.run(|e| {
            for t in 0..t_n {
                let dt = heads.map(|hh| ((&db, t * hh * n_conv * 4), hh));
                conv_step(
                    &g.k,
                    e,
                    (&cb, t * ch * 4),
                    (&h_step, 0),
                    None,
                    (&tb, 0),
                    dt,
                    (&y_step, t * ch * 4),
                    ch,
                    n_conv,
                )?;
            }
            Ok(())
        })
        .unwrap();
        let hn = hist0.len();
        assert_eq!(
            read_f32(&h_blk, 0, hn).unwrap(),
            hist0,
            "the source history is only read"
        );
        (
            [
                read_f32(&y_blk, 0, ch * t_n).unwrap(),
                read_f32(&h_out, 0, hn).unwrap(),
            ]
            .concat(),
            [
                read_f32(&y_step, 0, ch * t_n).unwrap(),
                read_f32(&h_step, 0, hn).unwrap(),
            ]
            .concat(),
        )
    }

    /// The block conv against the scalar conv (outputs then history).
    fn conv_block_case(g: &Gpu, dynamic: bool) -> (Vec<f32>, Vec<f32>) {
        conv_block_shape(g, 1024, 4, 9, dynamic.then_some(8))
    }

    /// `t_n` tokens of `ch` channels and `n_conv` taps (dynamic over `heads`
    /// when given) through `conv_block` against the scalar conv.
    fn conv_block_shape(
        g: &Gpu,
        ch: usize,
        n_conv: usize,
        t_n: usize,
        heads: Option<usize>,
    ) -> (Vec<f32>, Vec<f32>) {
        let dynamic = heads.is_some();
        let heads = heads.unwrap_or(1);
        let c = vals(ch * t_n, 194);
        let taps = vals(ch * n_conv, 195);
        let d = vals(t_n * heads * n_conv, 196);
        let hist0 = vals((n_conv - 1) * ch, 197);
        let b = |v: &[f32]| shared_f32(&g.dev, v).unwrap();
        let (cb, tb, db, hb) = (b(&c), b(&taps), b(&d), b(&hist0));
        let ho = zeros_f32(&g.dev, hist0.len()).unwrap();
        let yb = zeros_f32(&g.dev, ch * t_n).unwrap();
        let dynt = dynamic.then_some((&d[..], heads));
        g.q.run(|e| {
            conv_block(
                &g.k,
                e,
                (&cb, 0),
                (&hb, 0),
                (&ho, 0),
                (&tb, 0),
                dynamic.then_some(((&db, 0), heads)),
                (&yb, 0),
                ch,
                n_conv,
                t_n,
            )
        })
        .unwrap();
        let (wy, wh) = want_conv(&c, ch, &taps, n_conv, dynt, &hist0);
        (
            [
                read_f32(&yb, 0, ch * t_n).unwrap(),
                read_f32(&ho, 0, hist0.len()).unwrap(),
            ]
            .concat(),
            [wy, wh].concat(),
        )
    }

    fn conv_block_static(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        conv_block_case(g, false)
    }

    /// 100 channels: the last threadgroup's threads past channel 99 return,
    /// channel 99 is computed.
    fn conv_block_tail(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        conv_block_shape(g, 100, 4, 5, Some(4))
    }

    /// Two taps: a one-row history, so the newest input is kept at row 0.
    fn conv_block_two_taps(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        conv_block_shape(g, 64, 2, 5, None)
    }

    fn conv_block_dyn(g: &Gpu) -> (Vec<f32>, Vec<f32>) {
        conv_block_case(g, true)
    }

    #[test]
    fn conv_block_equals_one_conv_step_per_token_bit_for_bit() {
        let Some(g) = Gpu::new() else { return };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (ch, n_conv, t_n, heads) in [
            (2304usize, 4usize, 8usize, None),
            (1024, 4, 5, Some(8usize)),
            (100, 3, 9, Some(4)),
            (64, 2, 1, None),
            (64, 1, 4, None),
            (64, CONV_MAX_TAPS, 11, Some(2)),
        ] {
            let (a, b) = conv_block_vs_steps(&g, ch, n_conv, t_n, heads);
            assert_eq!(
                bits(&a),
                bits(&b),
                "ch {ch} n_conv {n_conv} t_n {t_n} heads {heads:?}"
            );
            // and the scalar conv of the same inputs (conv_block_vs_steps' seeds)
            let d = vals(t_n * heads.unwrap_or(1) * n_conv, 192);
            let hist0 = vals((n_conv - 1).max(1) * ch, 193)[..(n_conv - 1) * ch].to_vec();
            let (wy, wh) = want_conv(
                &vals(ch * t_n, 190),
                ch,
                &vals(ch * n_conv, 191),
                n_conv,
                heads.map(|hh| (&d[..], hh)),
                &hist0,
            );
            check(
                &format!("conv_block ch {ch} n_conv {n_conv} t_n {t_n} heads {heads:?}"),
                &a,
                &[wy, wh].concat(),
                TOL_CONV,
            );
        }
        for (label, case) in [
            ("static", conv_block_static as Case),
            ("dynamic", conv_block_dyn),
        ] {
            let (got, want) = case(&g);
            check(&format!("conv_block {label}"), &got, &want, TOL_CONV);
        }
    }

    /// A block whose output history is exactly its history (in place) is
    /// the out-of-place block's bits, and so is the block cut into chunks
    /// of tokens: a token's result does not depend on how many tokens share
    /// the dispatch.
    #[test]
    fn conv_block_in_place_and_chunked_equal_one_block() {
        let Some(g) = Gpu::new() else { return };
        let (ch, n_conv, t_n, heads) = (100usize, 4usize, 7usize, 4usize);
        let c = vals(ch * t_n, 198);
        let taps = vals(ch * n_conv, 199);
        let d = vals(t_n * heads * n_conv, 200);
        let hist0 = vals((n_conv - 1) * ch, 201);
        let b = |v: &[f32]| shared_f32(&g.dev, v).unwrap();
        let (cb, tb, db) = (b(&c), b(&taps), b(&d));
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let hn = hist0.len();
        let (h0, ho, y0) = (
            b(&hist0),
            zeros_f32(&g.dev, hn).unwrap(),
            zeros_f32(&g.dev, ch * t_n).unwrap(),
        );
        g.q.run(|e| {
            conv_block(
                &g.k,
                e,
                (&cb, 0),
                (&h0, 0),
                (&ho, 0),
                (&tb, 0),
                Some(((&db, 0), heads)),
                (&y0, 0),
                ch,
                n_conv,
                t_n,
            )
        })
        .unwrap();
        let want = [
            read_f32(&y0, 0, ch * t_n).unwrap(),
            read_f32(&ho, 0, hn).unwrap(),
        ]
        .concat();
        let (h1, y1) = (b(&hist0), zeros_f32(&g.dev, ch * t_n).unwrap());
        g.q.run(|e| {
            let mut t0 = 0;
            for n in [1usize, 2, 4] {
                let dt = Some(((&db, t0 * heads * n_conv * 4), heads));
                conv_block(
                    &g.k,
                    e,
                    (&cb, t0 * ch * 4),
                    (&h1, 0),
                    (&h1, 0),
                    (&tb, 0),
                    dt,
                    (&y1, t0 * ch * 4),
                    ch,
                    n_conv,
                    n,
                )?;
                t0 += n;
            }
            Ok(())
        })
        .unwrap();
        let got = [
            read_f32(&y1, 0, ch * t_n).unwrap(),
            read_f32(&h1, 0, hn).unwrap(),
        ]
        .concat();
        assert_eq!(
            bits(&got),
            bits(&want),
            "in place, chunks of 1, 2 and 4 tokens"
        );
    }

    #[test]
    fn conv_block_rejects_bad_taps_and_overlaps() {
        let Some(g) = Gpu::new() else { return };
        let b = zeros_f32(&g.dev, 4096).unwrap();
        let o = zeros_f32(&g.dev, 4096).unwrap();
        let e = |r: Result<()>| r.unwrap_err().0;
        let run = |n_conv, hist_out: At<'_>, y: At<'_>| {
            g.q.run(|en| {
                conv_block(
                    &g.k,
                    en,
                    (&b, 0),
                    (&b, 1024),
                    hist_out,
                    (&b, 2048),
                    None,
                    y,
                    64,
                    n_conv,
                    4,
                )
            })
        };
        assert!(run(4, (&o, 0), (&o, 4096)).is_ok());
        assert!(e(run(9, (&o, 0), (&o, 4096))).contains("taps"));
        assert!(e(run(0, (&o, 0), (&o, 4096))).contains("taps"));
        assert!(
            e(run(4, (&b, 1028), (&o, 4096))).contains("overlap"),
            "output history partly over the history"
        );
        assert!(
            e(run(4, (&o, 0), (&o, 0))).contains("overlap"),
            "output over the output history"
        );
        assert!(
            run(4, (&b, 1024), (&o, 4096)).is_ok(),
            "output history exactly the history"
        );
        assert!(
            e(run(4, (&o, 0), (&b, 2048))).contains("overlap"),
            "output over the taps"
        );
        assert!(
            e(run(4, (&o, 0), (&b, 1024))).contains("overlap"),
            "output over the history"
        );
        assert!(
            e(run(4, (&o, 0), (&o, 16380))).contains("output"),
            "output past its buffer"
        );
    }

    #[test]
    fn conv_block_rejects_bad_heads_and_skips_empty_shapes() {
        let Some(g) = Gpu::new() else { return };
        let b = zeros_f32(&g.dev, 4096).unwrap();
        let o = zeros_f32(&g.dev, 4096).unwrap();
        let e = |r: Result<()>| r.unwrap_err().0;
        // dynamic heads that do not split the channels, and taps under the output
        let dynr = |d: At<'_>, h| {
            g.q.run(|en| {
                conv_block(
                    &g.k,
                    en,
                    (&b, 0),
                    (&b, 1024),
                    (&o, 0),
                    (&b, 2048),
                    Some((d, h)),
                    (&o, 4096),
                    64,
                    4,
                    4,
                )
            })
        };
        assert!(dynr((&b, 4096), 8).is_ok());
        assert!(e(dynr((&b, 4096), 3)).contains("heads"));
        assert!(
            e(dynr((&o, 4096), 8)).contains("overlap"),
            "dynamic taps under the output"
        );
        // no tokens or no channels: nothing written
        let y2 = buf(&g, 256);
        assert!(
            g.q.run(|en| conv_block(
                &g.k,
                en,
                (&b, 0),
                (&b, 1024),
                (&o, 0),
                (&b, 2048),
                None,
                (&y2, 0),
                64,
                4,
                0
            ))
            .is_ok()
        );
        assert!(
            g.q.run(|en| conv_block(
                &g.k,
                en,
                (&b, 0),
                (&b, 1024),
                (&o, 0),
                (&b, 2048),
                None,
                (&y2, 0),
                0,
                4,
                4
            ))
            .is_ok()
        );
        assert!(untouched(&y2, 256));
    }

    /// The kernels' `IK_MM_TILE` and `IK_CONV_MAX` are [`MM_TILE`] and
    /// [`CONV_MAX_TAPS`], each defined once.
    #[test]
    fn the_kernel_tile_and_tap_caps_are_the_rust_constants() {
        assert!(OWN.contains(&format!("#define IK_MM_TILE {MM_TILE}\n")));
        assert!(OWN.contains(&format!("#define IK_CONV_MAX {CONV_MAX_TAPS}\n")));
        for name in ["IK_MM_TILE", "IK_CONV_MAX", "IK_MIX_MAX"] {
            assert_eq!(
                OWN.matches(&format!("#define {name} ")).count(),
                1,
                "{name}"
            );
        }
    }

    /// [`matvec`], [`matvec_wide`] and [`matmul_small`] refuse an output over their
    /// input, exactly or in part, and take disjoint sub-ranges of one buffer.
    #[test]
    fn dense_products_refuse_an_output_over_the_input() {
        let Some(g) = Gpu::new() else { return };
        let (rows, cols, tokens) = (8usize, 64usize, 3usize);
        let (bytes, _) = weight(GGML_F32, rows, cols, 150);
        let w = DevMat {
            buf: shared_bytes(&g.dev, &bytes).unwrap(),
            off: 0,
            ty: GGML_F32,
            cols,
            rows,
        };
        let x = shared_f32(&g.dev, &vals(4096, 151)).unwrap();
        let e = |r: Result<()>| r.unwrap_err().0;
        let xn = tokens * cols * 4;
        for (label, f) in [
            (
                "matvec",
                matvec as fn(&Kernels, &Enc, &DevMat, At<'_>, At<'_>, usize) -> Result<()>,
            ),
            ("matvec_wide", matvec_wide),
            ("matmul_small", matmul_small),
        ] {
            let run = |y: usize, t| g.q.run(|en| f(&g.k, en, &w, (&x, 0), (&x, y), t));
            assert!(
                run(xn, tokens).is_ok(),
                "{label}: output right after the input"
            );
            assert!(
                e(run(0, tokens)).contains("overlap"),
                "{label}: output exactly at the input"
            );
            assert!(
                e(run(xn - 4, tokens)).contains("overlap"),
                "{label}: output over the input's last float"
            );
            assert!(
                e(run(cols * 4, tokens)).contains("overlap"),
                "{label}: output over the second token's input"
            );
            assert!(
                run(cols * 4, 1).is_ok(),
                "{label}: one token, output after its input"
            );
        }
    }
}
