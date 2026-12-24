// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Qwen4 inference on Metal, with the vendored `.metal` kernels.
//!
//! The library is assembled from the `.metal` sources in `metal/` (see
//! `build.rs`), compiled with the C's default options and its two default-on
//! drift macros.
//!
//! This is the one module of the crate with `unsafe` code: Objective-C
//! message sends to Metal and raw access to shared-storage buffer contents.

pub mod nemochonk;
pub mod ops;
pub mod profile;
pub mod qwen4;

use crate::{Error, Result};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSDictionary, NSObject, NSString};
use objc2_metal::{
    MTLBarrierScope, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus,
    MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDataType, MTLDevice, MTLDispatchType,
    MTLFunctionConstantValues, MTLGPUFamily, MTLLanguageVersion, MTLLibrary, MTLResourceOptions,
    MTLSize,
};
use std::borrow::Borrow;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

/// The assembled library source (`build.rs`, from the vendored `metal/`).
const SOURCE: &str = include_str!(concat!(env!("OUT_DIR"), "/qwen4_metal_source.metal"));

/// `FC_MUL_MV`: the function-constant index of `FC_mul_mv_nsg`.
const FC_MUL_MV: usize = 600;

/// Whether `ctx` runs on a paravirtual GPU (a macOS VM's "Apple Paravirtual
/// device", as on the CI runners), where Metal results may differ from a real
/// GPU's: Metal tests report a miss there rather than fail. Mirrors
/// `inkling-engine`'s `paravirtual_gpu`.
#[must_use]
pub fn is_paravirtual(ctx: &Context) -> bool {
    is_paravirtual_name(&ctx.device_name())
}

/// Whether a Metal device named `name` is a paravirtual GPU
/// ([`is_paravirtual`] on a context's [`Context::device_name`]).
#[must_use]
pub fn is_paravirtual_name(name: &str) -> bool {
    name.contains("Paravirtual")
}

/// One function-constant value of a specialised pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fc {
    /// `MTLDataTypeBool`.
    Bool(bool),
    /// `MTLDataTypeShort`.
    Short(i16),
    /// `MTLDataTypeInt`.
    Int(i32),
    /// `MTLDataTypeUInt`.
    UInt(u32),
}

/// A pipeline cache key: the function name and its constants.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PipeKey {
    name: String,
    consts: Vec<(usize, Fc)>,
}

/// Borrowed lookup key for [`PipeKey`] so pipeline cache hits never allocate.
trait PipeLookup {
    fn key_parts(&self) -> (&str, &[(usize, Fc)]);
}

impl PipeLookup for PipeKey {
    fn key_parts(&self) -> (&str, &[(usize, Fc)]) {
        (&self.name, &self.consts)
    }
}

struct PipeKeyRef<'a>(&'a str, &'a [(usize, Fc)]);

impl PipeLookup for PipeKeyRef<'_> {
    fn key_parts(&self) -> (&str, &[(usize, Fc)]) {
        (self.0, self.1)
    }
}

impl<'a> Borrow<dyn PipeLookup + 'a> for PipeKey {
    fn borrow(&self) -> &(dyn PipeLookup + 'a) {
        self
    }
}

impl PartialEq for dyn PipeLookup + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.key_parts() == other.key_parts()
    }
}

impl Eq for dyn PipeLookup + '_ {}

impl Hash for dyn PipeLookup + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let (name, consts) = self.key_parts();
        name.hash(state);
        consts.hash(state);
    }
}

fn metal_err(what: &str, e: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!("Metal {what}: {e}"))
}

type Pipe = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// Metal 4 tensor API (`DS4_METAL_HAS_TENSOR=1`) selection policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorApi {
    /// Disabled; legacy `simdgroup_multiply_accumulate` kernels only.
    Off,
    /// Follows the C (`ds4_metal.m` ~2935-2970): enabled on `Metal4` devices
    /// whose name contains `"M5"`, `"M6"`, `"A19"` or `"A20"` unless
    /// `DS4_METAL_DISABLE_METAL4` is set to a true value.
    Auto,
    /// Required; refuses with [`Error::Unsupported`] if the device does not
    /// support `MTLGPUFamily::Metal4`.
    On,
}

/// Options for [`Context::with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextOptions {
    /// Whether to compile ds4's Metal library with `DS4_METAL_HAS_TENSOR=1`.
    pub tensor_api: TensorApi,
}

/// Automatic Metal 4 tensor API rule (`ds4_gpu_detect_metal4_features`,
/// `ds4_metal.m` ~2942-2965): on when the device supports
/// `MTLGPUFamily::Metal4`, `DS4_METAL_DISABLE_METAL4` is not set to a true
/// value, and the device name contains `"M5"`, `"M6"`, `"A19"` or `"A20"`.
#[must_use]
pub fn tensor_api_auto(name: &str, metal4: bool, disabled: bool) -> bool {
    metal4
        && !disabled
        && (name.contains("M5")
            || name.contains("M6")
            || name.contains("A19")
            || name.contains("A20"))
}

/// `ds4_gpu_env_bool(name) > 0` (`ds4_metal.m` ~2684): unset is false;
/// `"0"`/`"false"`/`"no"`/`"off"` (case-insensitive, trimmed) is false;
/// empty or any other value is true.
fn env_bool_true(name: &str) -> bool {
    let Ok(val) = std::env::var(name) else {
        return false;
    };
    let s = val.trim();
    if s.is_empty() {
        return true;
    }
    !(s.eq_ignore_ascii_case("0")
        || s.eq_ignore_ascii_case("false")
        || s.eq_ignore_ascii_case("no")
        || s.eq_ignore_ascii_case("off"))
}

/// Compiles ds4's Metal library with its default drift macros and, when
/// `tensor_api` is true, `DS4_METAL_HAS_TENSOR=1`.
fn compile_library(
    device: &ProtocolObject<dyn MTLDevice>,
    tensor_api: bool,
    lang_v4: bool,
) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>> {
    let options = MTLCompileOptions::new();
    if lang_v4 {
        options.setLanguageVersion(MTLLanguageVersion::Version4_0);
    }
    // ds4_gpu_init: DS4_METAL_HC_STABLE and DS4_METAL_NORM_RSQRT_DISABLE
    // default on; fast math stays at the default (on).
    let one = NSString::from_str("1");
    let k_hc = NSString::from_str("DS4_METAL_HC_STABLE");
    let k_norm = NSString::from_str("DS4_METAL_NORM_RSQRT_DISABLE");
    let k_tensor = NSString::from_str("DS4_METAL_HAS_TENSOR");
    let macros = if tensor_api {
        let keys = [&*k_hc, &*k_norm, &*k_tensor];
        let values: [&NSObject; 3] = [&one, &one, &one];
        NSDictionary::from_slices(&keys, &values)
    } else {
        let keys = [&*k_hc, &*k_norm];
        let values: [&NSObject; 2] = [&one, &one];
        NSDictionary::from_slices(&keys, &values)
    };
    // SAFETY: the dictionary maps NSString keys to NSString values, the
    // types Metal documents for preprocessor macros.
    unsafe { options.setPreprocessorMacros(Some(&macros)) };
    device
        .newLibraryWithSource_options_error(&NSString::from_str(SOURCE), Some(&options))
        .map_err(|e| metal_err("library compile", e))
}

/// One Metal device with ds4's compiled library and a pipeline cache.
#[derive(Debug)]
pub struct Context {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    pipes: Mutex<HashMap<PipeKey, Pipe>>,
    /// Growable scratch for `dense_mm` / `batch_mm_q8` k-split partials.
    dense_partials: Mutex<Option<Arc<Buffer>>>,
    /// Growable scratch for `MoE` NAX half-precision operands (`x`, `mid`, `midr`).
    nax_half_bufs: Mutex<[Option<Arc<Buffer>>; 3]>,
    /// `ds4_gpu_device_is_m5_apple_silicon`, read once from the device name.
    m5: bool,
    /// Whether the library was compiled with `DS4_METAL_HAS_TENSOR=1`.
    tensor_api: bool,
}

impl Context {
    /// The system default device with ds4's library compiled without the
    /// Metal 4 tensor API (`ContextOptions { tensor_api: TensorApi::Off }`),
    /// unchanged for V4.1.
    ///
    /// # Errors
    /// [`Error::Unsupported`] without a Metal device, or when the library
    /// fails to compile.
    pub fn new() -> Result<Arc<Self>> {
        Self::with_options(ContextOptions {
            tensor_api: TensorApi::Off,
        })
    }

    /// The system default device with ds4's library compiled under `options`.
    ///
    /// `TensorApi::Auto` follows the C (`ds4_metal.m` ~2935-2970): enabled when
    /// the device supports `MTLGPUFamily::Metal4`, its name contains `"M5"`,
    /// `"M6"`, `"A19"` or `"A20"`, and `DS4_METAL_DISABLE_METAL4` is not set to
    /// a true value. `TensorApi::On` refuses with [`Error::Unsupported`] when
    /// `MTLGPUFamily::Metal4` is not supported.
    ///
    /// # Errors
    /// [`Error::Unsupported`] without a Metal device, when `TensorApi::On` is
    /// requested without `MTLGPUFamily::Metal4`, or when the library fails to
    /// compile.
    pub fn with_options(options: ContextOptions) -> Result<Arc<Self>> {
        let device = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| Error::Unsupported("no Metal device".into()))?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| Error::Unsupported("no Metal command queue".into()))?;
        let name = device.name().to_string();
        let metal4 = device.supportsFamily(MTLGPUFamily::Metal4);
        let tensor_api = match options.tensor_api {
            TensorApi::Off => false,
            TensorApi::Auto => {
                tensor_api_auto(&name, metal4, env_bool_true("DS4_METAL_DISABLE_METAL4"))
            }
            TensorApi::On => {
                if !metal4 {
                    return Err(Error::Unsupported(format!(
                        "Metal 4 tensor API requested, but {name} does not support MTLGPUFamily::Metal4"
                    )));
                }
                true
            }
        };
        let library = match compile_library(&device, tensor_api, false) {
            Ok(lib) => lib,
            Err(_) if tensor_api => compile_library(&device, true, true)?,
            Err(e) => return Err(e),
        };
        let m5 = is_m5_name(&name);
        Ok(Arc::new(Self {
            device,
            queue,
            library,
            pipes: Mutex::new(HashMap::new()),
            dense_partials: Mutex::new(None),
            nax_half_bufs: Mutex::new([None, None, None]),
            m5,
            tensor_api,
        }))
    }

    /// Whether the Metal 4 tensor API (`DS4_METAL_HAS_TENSOR=1`) is enabled on
    /// this context.
    #[must_use]
    pub fn tensor_api(&self) -> bool {
        self.tensor_api
    }

    /// Whether the device is an Apple M5 (`ds4_gpu_device_is_m5_apple_silicon`,
    /// `ds4_metal.m` ~2795): several of the C's kernel geometries depend on it.
    #[must_use]
    pub fn is_m5(&self) -> bool {
        self.m5
    }

    /// `name`'s pipeline specialised with `consts` (index, value), like the
    /// C's `ds4_gpu_get_*_pipeline` getters; no constants builds it plain.
    fn pipeline(&self, name: &str, consts: &[(usize, Fc)]) -> Result<Pipe> {
        let mut pipes = self
            .pipes
            .lock()
            .map_err(|e| metal_err("pipeline cache", e))?;
        let lookup = PipeKeyRef(name, consts);
        if let Some(p) = pipes.get(&lookup as &dyn PipeLookup) {
            return Ok(p.clone());
        }
        let fname = NSString::from_str(name);
        let values = MTLFunctionConstantValues::new();
        for &(index, fc) in consts {
            let (vb, vs, vi, vu);
            let (ptr, ty) = match fc {
                Fc::Bool(v) => {
                    vb = v;
                    (NonNull::from(&vb).cast(), MTLDataType::Bool)
                }
                Fc::Short(v) => {
                    vs = v;
                    (NonNull::from(&vs).cast(), MTLDataType::Short)
                }
                Fc::Int(v) => {
                    vi = v;
                    (NonNull::from(&vi).cast(), MTLDataType::Int)
                }
                Fc::UInt(v) => {
                    vu = v;
                    (NonNull::from(&vu).cast(), MTLDataType::UInt)
                }
            };
            // SAFETY: `ptr` points at a live local of the Rust type
            // matching `ty` (bool is one byte like Metal's bool); Metal
            // copies the value before returning.
            unsafe { values.setConstantValue_type_atIndex(ptr, ty, index) };
        }
        let function = self
            .library
            .newFunctionWithName_constantValues_error(&fname, &values)
            .map_err(|e| metal_err(name, e))?;
        let pipe = self
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| metal_err(name, e))?;
        pipes.insert(
            PipeKey {
                name: name.to_owned(),
                consts: consts.to_vec(),
            },
            pipe.clone(),
        );
        Ok(pipe)
    }

    /// `maxTotalThreadsPerThreadgroup` of `name` specialised with `consts`.
    ///
    /// # Errors
    /// A missing kernel or a failed pipeline build.
    pub fn max_threads(&self, name: &str, consts: &[(usize, Fc)]) -> Result<usize> {
        Ok(self.pipeline(name, consts)?.maxTotalThreadsPerThreadgroup())
    }

    /// A zeroed shared-storage buffer of at least `bytes` (16 minimum).
    ///
    /// # Errors
    /// When Metal cannot allocate it.
    pub fn buffer(&self, bytes: usize) -> Result<Buffer> {
        let len = bytes.max(16);
        let raw = self
            .device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| metal_err("buffer", format!("cannot allocate {len} bytes")))?;
        let b = Buffer { raw, len };
        b.zero();
        Ok(b)
    }

    /// A shared-storage buffer of at least `bytes` (16 minimum) whose
    /// contents are not touched here: for large caches filled later, so the
    /// pages are committed as they are written rather than up front.
    ///
    /// # Errors
    /// When Metal cannot allocate it.
    pub fn buffer_lazy(&self, bytes: usize) -> Result<Buffer> {
        let len = bytes.max(16);
        let raw = self
            .device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| metal_err("buffer", format!("cannot allocate {len} bytes")))?;
        Ok(Buffer { raw, len })
    }

    /// A buffer holding a copy of `data`.
    ///
    /// # Errors
    /// When Metal cannot allocate it.
    pub fn buffer_from(&self, data: &[u8]) -> Result<Buffer> {
        let b = self.buffer(data.len())?;
        b.put(0, data);
        Ok(b)
    }

    /// A buffer holding `data` as little-endian f32.
    ///
    /// # Errors
    /// When Metal cannot allocate it.
    pub fn buffer_f32(&self, data: &[f32]) -> Result<Buffer> {
        let b = self.buffer(data.len() * 4)?;
        b.write_f32(0, data);
        Ok(b)
    }

    /// The largest single buffer the device allows.
    #[must_use]
    pub fn max_buffer_len(&self) -> usize {
        self.device.maxBufferLength()
    }

    /// `recommendedMaxWorkingSetSize`: the bytes the device can keep
    /// resident without paging, as `ds4_gpu_recommended_working_set_size`.
    #[must_use]
    pub fn recommended_working_set(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize()
    }

    /// `MTLDevice.name` ("Apple M5 Max" here), the string the C's device
    /// tests (`ds4_gpu_device_is_m5_apple_silicon`) read.
    #[must_use]
    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    /// Growable shared scratch buffer for `dense_mm` / `batch_mm_q8` k-split
    /// partials (`qwen4_dense_mm_partials_ensure`, `ds4_metal.m` ~50325).
    pub(crate) fn dense_partials(&self, bytes: usize) -> Result<Arc<Buffer>> {
        let mut slot = self
            .dense_partials
            .lock()
            .map_err(|e| metal_err("dense_partials", e))?;
        if let Some(buf) = slot.as_ref()
            && buf.len() >= bytes
        {
            return Ok(Arc::clone(buf));
        }
        let grow = bytes.max(64 << 20);
        let buf = Arc::new(self.buffer_lazy(grow)?);
        *slot = Some(Arc::clone(&buf));
        Ok(buf)
    }

    /// Growable shared scratch buffer for `MoE` NAX half-precision operands
    /// (`qwen4_nax_scratch`, `ds4_metal.m` ~49925): slot 0 = `x` half,
    /// slot 1 = `mid` half, slot 2 = `mid` half residual.
    pub(crate) fn nax_half_buf(&self, index: usize, bytes: usize) -> Result<Arc<Buffer>> {
        let mut slots = self
            .nax_half_bufs
            .lock()
            .map_err(|e| metal_err("nax_half_bufs", e))?;
        if let Some(buf) = slots[index].as_ref()
            && buf.len() >= bytes
        {
            return Ok(Arc::clone(buf));
        }
        let buf = Arc::new(self.buffer_lazy(bytes)?);
        slots[index] = Some(Arc::clone(&buf));
        Ok(buf)
    }

    /// A new command batch: one command buffer whose compute work shares one
    /// serial encoder, like the C's `ds4_gpu_begin_commands`.
    ///
    /// # Errors
    /// When the queue cannot make a command buffer.
    pub fn batch(&self) -> Result<Batch<'_>> {
        self.batch_with_mode(false)
    }

    /// A batch whose compute encoder is `MTLDispatchType::Concurrent`:
    /// dispatches may overlap until [`Batch::barrier`]
    /// (`memoryBarrierWithScope(Buffers)`), as `flint-engine`'s `decode.rs`
    /// `Enc` does.
    ///
    /// # Errors
    /// When the queue cannot make a command buffer.
    pub fn batch_concurrent(&self) -> Result<Batch<'_>> {
        self.batch_with_mode(true)
    }

    fn batch_with_mode(&self, concurrent: bool) -> Result<Batch<'_>> {
        let cb = self
            .queue
            .commandBuffer()
            .ok_or_else(|| metal_err("command buffer", "none"))?;
        Ok(Batch {
            ctx: self,
            cb,
            enc: None,
            concurrent,
            defer_barrier: false,
            committed: Vec::new(),
            retained: Vec::new(),
        })
    }
}

/// `name` starts with "Apple M5" followed by its end or a space, as
/// `ds4_gpu_device_is_m5_apple_silicon` tests it.
fn is_m5_name(name: &str) -> bool {
    name.strip_prefix("Apple M5")
        .is_some_and(|rest| rest.is_empty() || rest.starts_with(' '))
}

/// A shared-storage Metal buffer.
#[derive(Debug)]
pub struct Buffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    len: usize,
}

// SAFETY: an MTLBuffer is a thread-safe Metal object; its contents are only
// touched through `&self`/`&mut self` methods whose callers serialise CPU
// access with GPU work (a batch is finished before results are read).
unsafe impl Send for Buffer {}
// SAFETY: as above.
unsafe impl Sync for Buffer {}

impl Buffer {
    /// Length in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the buffer is empty (never, buffers hold at least 16 bytes).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The whole buffer as a view.
    #[must_use]
    pub fn all(&self) -> View<'_> {
        View {
            buf: self,
            off: 0,
            bytes: self.len,
        }
    }

    /// `bytes` bytes from byte `off`.
    ///
    /// # Panics
    /// If the range is outside the buffer.
    #[must_use]
    pub fn view(&self, off: usize, bytes: usize) -> View<'_> {
        assert!(off + bytes <= self.len, "view outside the buffer");
        View {
            buf: self,
            off,
            bytes,
        }
    }

    /// `n` f32 values from f32 index `first`.
    #[must_use]
    pub fn f32s(&self, first: usize, n: usize) -> View<'_> {
        self.view(first * 4, n * 4)
    }

    /// Copies `data` into the contents at byte `off`.
    fn put(&self, off: usize, data: &[u8]) {
        assert!(off + data.len() <= self.len, "write outside the buffer");
        // SAFETY: a shared-storage buffer's contents are `len` CPU-visible
        // bytes living as long as the buffer; the range is checked above and
        // `data` cannot alias them (it is a separate borrow). Callers only
        // write between batches, when no command buffer uses the buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                self.raw.contents().as_ptr().cast::<u8>().add(off),
                data.len(),
            );
        }
    }

    /// Copies the contents at byte `off` into `out`.
    fn get(&self, off: usize, out: &mut [u8]) {
        assert!(off + out.len() <= self.len, "read outside the buffer");
        // SAFETY: as in `put`; the range is checked and `out` is a separate
        // borrow. Callers read only after the batch writing it finished.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.raw.contents().as_ptr().cast::<u8>().add(off),
                out.as_mut_ptr(),
                out.len(),
            );
        }
    }

    /// Fills the whole buffer with zeros.
    pub fn zero(&self) {
        // SAFETY: `len` bytes of live CPU-visible contents, written between
        // batches.
        unsafe { std::ptr::write_bytes(self.raw.contents().as_ptr().cast::<u8>(), 0, self.len) };
    }

    /// Writes `data` as f32 from f32 index `first`.
    ///
    /// # Panics
    /// If the range is outside the buffer.
    pub fn write_f32(&self, first: usize, data: &[f32]) {
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `f32` is plain data of 4 little-endian bytes on this target.
            let bytes = unsafe {
                std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
            };
            self.put(first * 4, bytes);
        }
        #[cfg(not(target_endian = "little"))]
        {
            let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.put(first * 4, &bytes);
        }
    }

    /// Writes raw bytes at byte `off`.
    ///
    /// # Panics
    /// If the range is outside the buffer.
    pub fn write(&self, off: usize, data: &[u8]) {
        self.put(off, data);
    }

    /// The bytes `off..off + n`, writable: for reading a file straight in.
    ///
    /// # Panics
    /// If the range is outside the buffer.
    pub fn slice_mut(&mut self, off: usize, n: usize) -> &mut [u8] {
        assert!(off + n <= self.len, "slice outside the buffer");
        // SAFETY: the range is inside the live contents and `&mut self`
        // makes this the only CPU access while the slice lives; callers do
        // this between batches.
        unsafe {
            std::slice::from_raw_parts_mut(self.raw.contents().as_ptr().cast::<u8>().add(off), n)
        }
    }

    /// Writes `data` as i32 from i32 index `first`.
    ///
    /// # Panics
    /// If the range is outside the buffer.
    pub fn write_i32(&self, first: usize, data: &[i32]) {
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `i32` is plain data of 4 little-endian bytes on this target.
            let bytes = unsafe {
                std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
            };
            self.put(first * 4, bytes);
        }
        #[cfg(not(target_endian = "little"))]
        {
            let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.put(first * 4, &bytes);
        }
    }

    /// Zero-copy view of `n` little-endian `f32` values from f32 index `first`
    /// in this shared-storage buffer (between batches only).
    ///
    /// # Panics
    /// If the range is outside the buffer.
    #[cfg(target_endian = "little")]
    #[must_use]
    pub fn as_f32_slice(&self, first: usize, n: usize) -> &[f32] {
        let byte_off = first.checked_mul(4).expect("f32 offset overflow");
        let byte_len = n.checked_mul(4).expect("f32 length overflow");
        assert!(byte_off + byte_len <= self.len, "slice outside the buffer");
        // SAFETY: `MTLBuffer::contents()` is page-aligned (4-byte aligned for
        // f32), the range is inside the live buffer, and callers only read
        // between completed GPU batches.
        unsafe {
            std::slice::from_raw_parts(self.raw.contents().as_ptr().cast::<f32>().add(first), n)
        }
    }

    /// Reads `n` f32 values from f32 index `first`.
    ///
    /// # Panics
    /// If the range is outside the buffer.
    #[must_use]
    pub fn read_f32(&self, first: usize, n: usize) -> Vec<f32> {
        #[cfg(target_endian = "little")]
        {
            self.as_f32_slice(first, n).to_vec()
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut raw = vec![0u8; n * 4];
            self.get(first * 4, &mut raw);
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        }
    }

    /// Whether the f32 values from f32 index `first` have exactly the bits
    /// of `data`, without copying them out.
    ///
    /// # Panics
    /// If the range is outside the buffer.
    #[must_use]
    pub fn same_f32(&self, first: usize, data: &[f32]) -> bool {
        assert!(
            (first + data.len()) * 4 <= self.len,
            "read outside the buffer"
        );
        // SAFETY: the range is inside the live contents, which are page
        // aligned (so f32 aligned at any f32 index); the slice is read only
        // while it lives, between batches, and `data` is a separate borrow.
        let here = unsafe {
            std::slice::from_raw_parts(
                self.raw.contents().as_ptr().cast::<f32>().add(first),
                data.len(),
            )
        };
        here.iter()
            .zip(data)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    }

    /// Reads `n` raw bytes from byte `off`.
    ///
    /// # Panics
    /// If the range is outside the buffer.
    #[must_use]
    pub fn read_bytes(&self, off: usize, n: usize) -> Vec<u8> {
        let mut raw = vec![0u8; n];
        self.get(off, &mut raw);
        raw
    }

    /// Reads `n` i32 values from i32 index `first`.
    ///
    /// # Panics
    /// If the range is outside the buffer.
    #[must_use]
    pub fn read_i32(&self, first: usize, n: usize) -> Vec<i32> {
        let mut raw = vec![0u8; n * 4];
        self.get(first * 4, &mut raw);
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect()
    }
}

/// A byte range of a [`Buffer`]: what the C calls a `ds4_gpu_tensor` view.
#[derive(Debug, Clone, Copy)]
pub struct View<'a> {
    buf: &'a Buffer,
    off: usize,
    bytes: usize,
}

impl<'a> View<'a> {
    /// Size in bytes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The sub-range `bytes` bytes from byte `off` of this view.
    ///
    /// # Panics
    /// If the range is outside the view.
    #[must_use]
    pub fn sub(&self, off: usize, bytes: usize) -> View<'a> {
        assert!(off + bytes <= self.bytes, "sub-view outside the view");
        View {
            buf: self.buf,
            off: self.off + off,
            bytes,
        }
    }

    /// Whether this view and `other` share at least one byte of the same
    /// buffer.
    #[must_use]
    pub fn overlaps(&self, other: &View<'_>) -> bool {
        std::ptr::eq(self.buf, other.buf)
            && self.bytes > 0
            && other.bytes > 0
            && self.off < other.off + other.bytes
            && other.off < self.off + self.bytes
    }

    /// Whether it holds at least `n` f32 values.
    #[must_use]
    pub fn holds_f32(&self, n: usize) -> bool {
        self.bytes >= n * 4
    }

    /// `n` f32 values from f32 index `first` of this view.
    ///
    /// # Panics
    /// If the range is outside the view.
    #[must_use]
    pub fn f32s(&self, first: usize, n: usize) -> View<'a> {
        self.sub(first * 4, n * 4)
    }

    /// Writes `data` at the view's start (between batches only).
    ///
    /// # Panics
    /// If `data` does not fit the view.
    pub fn write_f32(&self, data: &[f32]) {
        assert!(data.len() * 4 <= self.bytes, "write outside the view");
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.buf.put(self.off, &bytes);
    }

    /// Writes `data` at the view's start (between batches only).
    ///
    /// # Panics
    /// If `data` does not fit the view.
    pub fn write_i32(&self, data: &[i32]) {
        assert!(data.len() * 4 <= self.bytes, "write outside the view");
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.buf.put(self.off, &bytes);
    }

    /// Reads `n` f32 values from the view's start (after the batch that
    /// wrote them finished).
    ///
    /// # Panics
    /// If the range is outside the view.
    #[must_use]
    pub fn read_f32(&self, n: usize) -> Vec<f32> {
        assert!(n * 4 <= self.bytes, "read outside the view");
        let mut raw = vec![0u8; n * 4];
        self.buf.get(self.off, &mut raw);
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }
}

type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

/// One command buffer being recorded. Compute work shares one serial
/// encoder; a copy closes it and runs a blit, as `ds4_gpu_tensor_copy` does.
/// [`Batch::flush`] commits the buffer so far and records on into a new one
/// on the same queue; [`Batch::finish`] waits for all of them.
#[derive(Debug)]
pub struct Batch<'c> {
    ctx: &'c Context,
    cb: CommandBuffer,
    enc: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    /// Whether compute encoders use `MTLDispatchType::Concurrent`.
    concurrent: bool,
    /// When true on a concurrent batch, dispatches omit the trailing barrier
    /// so independent kernels can overlap until [`Batch::barrier`].
    defer_barrier: bool,
    /// Buffers committed by `flush`, oldest first, not yet waited for.
    committed: Vec<CommandBuffer>,
    /// Transient shared buffers kept alive until `finish` completes.
    retained: Vec<Arc<Buffer>>,
}

/// Maximum buffer bindings per dispatch (stack-allocated in [`Args`]).
const MAX_ARG_BUFS: usize = 16;
/// Maximum inline value bindings per dispatch (stack-allocated in [`Args`]).
const MAX_ARG_VALS: usize = 2;
/// Inline byte storage for value bindings in [`Args`] (largest pair: 2 x 112 B = 224 B).
const MAX_ARG_BYTES: usize = 256;

/// The buffers, inline bytes and threadgroup memory of one dispatch.
/// Stored inline on the stack so hot decode loops do zero heap allocations
/// per dispatch.
#[derive(Debug)]
pub struct Args<'a> {
    bufs: [Option<(usize, View<'a>)>; MAX_ARG_BUFS],
    n_bufs: usize,
    val_meta: [(usize, usize, usize); MAX_ARG_VALS],
    n_vals: usize,
    val_bytes: [u8; MAX_ARG_BYTES],
    val_used: usize,
    tg_mem: Option<usize>,
}

impl Default for Args<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> Args<'a> {
    /// Empty arguments.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bufs: [None; MAX_ARG_BUFS],
            n_bufs: 0,
            val_meta: [(0, 0, 0); MAX_ARG_VALS],
            n_vals: 0,
            val_bytes: [0u8; MAX_ARG_BYTES],
            val_used: 0,
            tg_mem: None,
        }
    }

    /// Binds `v` at buffer `index`.
    ///
    /// # Panics
    /// If more than 16 buffers are bound to one dispatch.
    #[must_use]
    pub fn buf(mut self, index: usize, v: View<'a>) -> Self {
        assert!(self.n_bufs < MAX_ARG_BUFS, "too many Metal buffer args");
        self.bufs[self.n_bufs] = Some((index, v));
        self.n_bufs += 1;
        self
    }

    /// Inline `value` (a `#[repr(C)]` plain-data struct mirroring the
    /// kernel's) at buffer `index`, like `setBytes`.
    ///
    /// # Panics
    /// If more than 2 inline values or more than 256 inline bytes are bound to
    /// one dispatch.
    #[must_use]
    pub fn val<T: Pod>(mut self, index: usize, value: &T) -> Self {
        let src = value.as_bytes();
        assert!(self.n_vals < MAX_ARG_VALS, "too many Metal value args");
        assert!(
            self.val_used + src.len() <= MAX_ARG_BYTES,
            "Metal inline arg bytes overflow"
        );
        let start = self.val_used;
        self.val_bytes[start..start + src.len()].copy_from_slice(src);
        self.val_meta[self.n_vals] = (index, start, src.len());
        self.n_vals += 1;
        self.val_used += src.len();
        self
    }

    /// Threadgroup memory of `len` bytes at index 0.
    #[must_use]
    pub const fn tg_mem(mut self, len: usize) -> Self {
        self.tg_mem = Some(len);
        self
    }
}

/// Plain data that can be passed to a kernel by value.
pub trait Pod: Copy {
    /// The value's bytes.
    fn as_bytes(&self) -> &[u8];
}

macro_rules! pod {
    ($($t:ty),*) => {$(
        impl $crate::metal::Pod for $t {
            fn as_bytes(&self) -> &[u8] {
                // SAFETY: `$t` is a `#[repr(C)]` (or primitive) type made of
                // integers and floats whose padding is explicit fields, so
                // every byte is initialised; the slice borrows `self`.
                unsafe {
                    std::slice::from_raw_parts(
                        std::ptr::from_ref(self).cast::<u8>(),
                        size_of::<$t>(),
                    )
                }
            }
        }
    )*};
}
pub(crate) use pod;

pod!(u32, i32, u64, [u32; 3], [u32; 4], [u32; 5]);

/// The grid of a dispatch.
#[derive(Debug, Clone, Copy)]
pub enum Grid {
    /// `dispatchThreadgroups:threadsPerThreadgroup:`.
    Groups([usize; 3], [usize; 3]),
    /// `dispatchThreads:threadsPerThreadgroup:`.
    Threads([usize; 3], [usize; 3]),
}

fn size(v: [usize; 3]) -> MTLSize {
    MTLSize {
        width: v[0],
        height: v[1],
        depth: v[2],
    }
}

impl Batch<'_> {
    fn encoder(&mut self) -> Result<&ProtocolObject<dyn MTLComputeCommandEncoder>> {
        if self.enc.is_none() {
            let enc = if self.concurrent {
                self.cb
                    .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            } else {
                self.cb.computeCommandEncoder()
            }
            .ok_or_else(|| metal_err("encoder", "none"))?;
            self.enc = Some(enc);
        }
        Ok(self.enc.as_deref().expect("encoder just initialized"))
    }

    /// Emits `memoryBarrierWithScope(MTLBarrierScope::Buffers)` on a
    /// concurrent batch's active compute encoder; no-op on a serial batch.
    pub fn barrier(&mut self) {
        if self.concurrent
            && let Some(enc) = &self.enc
        {
            enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
    }

    /// Runs `f` with trailing barriers suppressed on a concurrent batch so
    /// independent single-dispatch kernels inside `f` may overlap, then emits
    /// a single [`Batch::barrier`]. On a serial batch, runs `f` unchanged.
    pub(crate) fn overlap<R>(&mut self, f: impl FnOnce(&mut Self) -> Result<R>) -> Result<R> {
        let prev = self.defer_barrier;
        self.defer_barrier = true;
        let res = f(self);
        self.defer_barrier = prev;
        if !prev {
            self.barrier();
        }
        res
    }

    /// Encodes kernel `name` (specialised with `FC_mul_mv_nsg = nsg` when
    /// `nsg` > 0).
    ///
    /// # Errors
    /// A missing kernel or a failed pipeline build.
    pub fn dispatch(&mut self, name: &str, nsg: i16, args: &Args<'_>, grid: Grid) -> Result<()> {
        if nsg > 0 {
            self.dispatch_fc(name, &[(FC_MUL_MV, Fc::Short(nsg))], args, grid)
        } else {
            self.dispatch_fc(name, &[], args, grid)
        }
    }

    /// The context the batch records for.
    #[must_use]
    pub fn context(&self) -> &Context {
        self.ctx
    }

    /// Keeps `buf` alive until this batch finishes.
    pub(crate) fn retain(&mut self, buf: Arc<Buffer>) {
        if !self.retained.iter().any(|b| Arc::ptr_eq(b, &buf)) {
            self.retained.push(buf);
        }
    }

    /// Encodes kernel `name` specialised with the function constants
    /// `consts`.
    ///
    /// # Errors
    /// A missing kernel or a failed pipeline build.
    pub fn dispatch_fc(
        &mut self,
        name: &str,
        consts: &[(usize, Fc)],
        args: &Args<'_>,
        grid: Grid,
    ) -> Result<()> {
        let pipe = self.ctx.pipeline(name, consts)?;
        let threads = match grid {
            Grid::Groups(_, t) | Grid::Threads(_, t) => t[0] * t[1] * t[2],
        };
        if threads > pipe.maxTotalThreadsPerThreadgroup() {
            return Err(metal_err(name, format!("{threads} threads per group")));
        }
        let concurrent = self.concurrent;
        let defer_barrier = self.defer_barrier;
        let enc = self.encoder()?;
        enc.setComputePipelineState(&pipe);
        for &(index, start, len) in &args.val_meta[..args.n_vals] {
            let slice = &args.val_bytes[start..start + len];
            // SAFETY: Metal copies `len` bytes from the live inline buffer
            // before returning.
            unsafe {
                enc.setBytes_length_atIndex(NonNull::from(slice).cast(), len, index);
            }
        }
        for (index, v) in args.bufs[..args.n_bufs].iter().flatten() {
            // SAFETY: the view lies inside its buffer, which the caller keeps
            // alive until the batch has finished (views borrow it).
            unsafe { enc.setBuffer_offset_atIndex(Some(&v.buf.raw), v.off, *index) };
        }
        if let Some(len) = args.tg_mem {
            // SAFETY: a plain size; Metal checks it against the device limit.
            unsafe { enc.setThreadgroupMemoryLength_atIndex(len, 0) };
        }
        match grid {
            Grid::Groups(g, t) => enc.dispatchThreadgroups_threadsPerThreadgroup(size(g), size(t)),
            Grid::Threads(g, t) => enc.dispatchThreads_threadsPerThreadgroup(size(g), size(t)),
        }
        if concurrent && !defer_barrier {
            enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
        Ok(())
    }

    /// Copies `src` into `dst` (equal sizes) on the GPU, ordered after
    /// everything encoded so far.
    ///
    /// # Errors
    /// Mismatched sizes or no blit encoder.
    ///
    /// # Panics
    /// Never: the encoder is ended before it is dropped.
    pub fn copy(&mut self, dst: View<'_>, src: View<'_>) -> Result<()> {
        self.copy_many(&[(dst, src)])
    }

    /// Copies every `(dst, src)` pair (equal sizes) in a single blit encoder,
    /// ordered after everything encoded so far.
    ///
    /// # Errors
    /// Mismatched sizes or no blit encoder.
    ///
    /// # Panics
    /// Never: the encoder is ended before it is dropped.
    pub fn copy_many(&mut self, pairs: &[(View<'_>, View<'_>)]) -> Result<()> {
        for &(dst, src) in pairs {
            if dst.bytes != src.bytes {
                return Err(metal_err("copy", "size mismatch"));
            }
        }
        if pairs.is_empty() {
            return Ok(());
        }
        if let Some(enc) = self.enc.take() {
            enc.endEncoding();
        }
        let blit = self
            .cb
            .blitCommandEncoder()
            .ok_or_else(|| metal_err("blit encoder", "none"))?;
        for &(dst, src) in pairs {
            // SAFETY: both ranges lie inside their live buffers.
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &src.buf.raw,
                    src.off,
                    &dst.buf.raw,
                    dst.off,
                    src.bytes,
                );
            }
        }
        blit.endEncoding();
        Ok(())
    }

    /// Ends the encoder, commits the command buffer without waiting, and
    /// starts a new one on the same queue, as `ds4_gpu_flush_commands`
    /// (`ds4_metal.m` ~9573): the GPU starts on the prefix while the host
    /// encodes the rest. A queue runs its command buffers in commit order,
    /// so work encoded after the flush sees everything before it.
    /// [`Batch::finish`] waits for every buffer.
    ///
    /// # Errors
    /// When the queue cannot make the next command buffer (the committed
    /// prefix is then waited for before returning).
    pub fn flush(&mut self) -> Result<()> {
        if let Some(enc) = self.enc.take() {
            enc.endEncoding();
        }
        let next = self.ctx.queue.commandBuffer();
        self.cb.commit();
        let Some(next) = next else {
            self.cb.waitUntilCompleted();
            for cb in &self.committed {
                cb.waitUntilCompleted();
            }
            return Err(metal_err("command buffer", "none"));
        };
        self.committed.push(std::mem::replace(&mut self.cb, next));
        Ok(())
    }

    /// Commits and waits for everything encoded so far, returning the summed
    /// GPU time in nanoseconds, and opens a fresh command buffer on the same
    /// queue. Used for per-stage kernel profiling (`PLANK_NEMO_TIMING=2`).
    ///
    /// # Errors
    /// When a command buffer fails to allocate or complete.
    pub fn sync_gpu_ns(&mut self) -> Result<u64> {
        if let Some(enc) = self.enc.take() {
            enc.endEncoding();
        }
        let next = self.ctx.queue.commandBuffer();
        self.cb.commit();
        let Some(cb) = next else {
            self.cb.waitUntilCompleted();
            for cb in &self.committed {
                cb.waitUntilCompleted();
            }
            return Err(metal_err("command buffer", "none"));
        };
        let prev = std::mem::replace(&mut self.cb, cb);
        self.committed.push(prev);
        let mut ns = 0u64;
        for cb in self.committed.drain(..) {
            cb.waitUntilCompleted();
            if cb.status() != MTLCommandBufferStatus::Completed {
                return Err(metal_err(
                    "command buffer",
                    cb.error()
                        .map_or_else(|| "failed".to_owned(), |e| e.to_string()),
                ));
            }
            let gpu = cb.GPUEndTime() - cb.GPUStartTime();
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a command buffer's GPU seconds as nanoseconds"
            )]
            let add = (gpu.max(0.0) * 1e9) as u64;
            ns += add;
        }
        Ok(ns)
    }

    /// Commits and waits for this buffer and every buffer [`Batch::flush`]
    /// committed before it.
    ///
    /// # Errors
    /// When a command buffer did not complete.
    pub fn finish(mut self) -> Result<()> {
        if let Some(enc) = self.enc.take() {
            enc.endEncoding();
        }
        let t = profile::start();
        self.cb.commit();
        self.committed.push(self.cb.clone());
        for cb in &self.committed {
            cb.waitUntilCompleted();
        }
        if t.is_some() {
            profile::end(profile::Phase::Wait, t);
            for cb in &self.committed {
                let gpu = cb.GPUEndTime() - cb.GPUStartTime();
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "a command buffer's GPU seconds as nanoseconds"
                )]
                profile::add(profile::Phase::Gpu, (gpu.max(0.0) * 1e9) as u64);
            }
        }
        for cb in &self.committed {
            if cb.status() != MTLCommandBufferStatus::Completed {
                return Err(metal_err(
                    "command buffer",
                    cb.error()
                        .map_or_else(|| "failed".to_owned(), |e| e.to_string()),
                ));
            }
        }
        Ok(())
    }

    /// [`Batch::finish`], returning the GPU's own execution time of every
    /// command buffer of the batch, in nanoseconds (`GPUEndTime -
    /// GPUStartTime`, summed): the `gpu` stage of `PLANK_QWEN4_TIMING`.
    ///
    /// # Errors
    /// As [`Batch::finish`].
    pub fn finish_gpu_ns(mut self) -> Result<u64> {
        if let Some(enc) = self.enc.take() {
            enc.endEncoding();
        }
        self.cb.commit();
        self.committed.push(self.cb.clone());
        let mut ns = 0u64;
        for cb in &self.committed {
            cb.waitUntilCompleted();
            if cb.status() != MTLCommandBufferStatus::Completed {
                return Err(metal_err(
                    "command buffer",
                    cb.error()
                        .map_or_else(|| "failed".to_owned(), |e| e.to_string()),
                ));
            }
            let gpu = cb.GPUEndTime() - cb.GPUStartTime();
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a command buffer's GPU seconds as nanoseconds"
            )]
            let add = (gpu.max(0.0) * 1e9) as u64;
            ns += add;
        }
        Ok(ns)
    }
}
