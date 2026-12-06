use std::ffi::{c_char, c_void, CString};
use std::sync::Arc;

extern "C" {
    fn metal_ctx_create(
        shader_src: *const c_char,
        src_len: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;
    fn metal_ctx_destroy(p: *mut c_void);
    fn metal_ctx_has_nax(p: *mut c_void) -> i32;
    fn metal_recommended_max_working_set(p: *mut c_void) -> u64;
    fn metal_current_allocated_size(p: *mut c_void) -> u64;
    fn metal_pipeline_create(
        p: *mut c_void,
        fn_name: *const c_char,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;
    fn metal_release(obj: *mut c_void);
    fn metal_buffer_new_shared(p: *mut c_void, len: usize) -> *mut c_void;
    fn metal_buffer_new_private(p: *mut c_void, len: usize) -> *mut c_void;
    fn metal_buffer_new_nocopy(p: *mut c_void, ptr: *mut c_void, len: usize) -> *mut c_void;
    fn metal_buffer_contents(buf: *mut c_void) -> *mut c_void;
    fn metal_cmdbuf_create(p: *mut c_void) -> *mut c_void;
    fn metal_encoder_create(cb: *mut c_void) -> *mut c_void;
    fn metal_encoder_set_pso(enc: *mut c_void, pso: *mut c_void);
    fn metal_encoder_set_buffer(enc: *mut c_void, buf: *mut c_void, offset: usize, index: u32);
    fn metal_encoder_set_bytes(enc: *mut c_void, data: *const c_void, len: usize, index: u32);
    fn metal_encoder_set_threadgroup_mem(enc: *mut c_void, len: usize, index: u32);
    fn metal_encoder_dispatch_threadgroups(
        enc: *mut c_void,
        gx: u32,
        gy: u32,
        gz: u32,
        tx: u32,
        ty: u32,
        tz: u32,
    );
    fn metal_encoder_dispatch_threads(
        enc: *mut c_void,
        gx: u32,
        gy: u32,
        gz: u32,
        tx: u32,
        ty: u32,
        tz: u32,
    );
    fn metal_encoder_end(enc: *mut c_void);
    fn metal_cmdbuf_commit_and_wait(cb: *mut c_void, gpu_ms_out: *mut f64);
    fn metal_cmdbuf_commit(cb: *mut c_void);
    fn metal_cmdbuf_wait(cb: *mut c_void, gpu_ms_out: *mut f64);
}

pub struct MetalDevice {
    raw: *mut c_void,
}

unsafe impl Send for MetalDevice {}
unsafe impl Sync for MetalDevice {}

impl MetalDevice {
    pub fn new(shader_src: &str) -> Result<Arc<Self>, String> {
        let mut err_buf = vec![0u8; 4096];
        let raw = unsafe {
            metal_ctx_create(
                shader_src.as_ptr() as *const c_char,
                shader_src.len(),
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len(),
            )
        };
        if raw.is_null() {
            let end = err_buf
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(err_buf.len());
            return Err(String::from_utf8_lossy(&err_buf[..end]).into_owned());
        }
        Ok(Arc::new(Self { raw }))
    }

    pub fn has_nax(&self) -> bool {
        unsafe { metal_ctx_has_nax(self.raw) != 0 }
    }

    pub fn recommended_max_working_set(&self) -> u64 {
        unsafe { metal_recommended_max_working_set(self.raw) }
    }

    pub fn current_allocated_size(&self) -> u64 {
        unsafe { metal_current_allocated_size(self.raw) }
    }

    pub fn pipeline(&self, name: &str) -> Result<Pipeline, String> {
        let cname = CString::new(name).unwrap();
        let mut err_buf = vec![0u8; 2048];
        let raw = unsafe {
            metal_pipeline_create(
                self.raw,
                cname.as_ptr(),
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len(),
            )
        };
        if raw.is_null() {
            let end = err_buf
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(err_buf.len());
            return Err(String::from_utf8_lossy(&err_buf[..end]).into_owned());
        }
        Ok(Pipeline { raw })
    }

    pub fn new_shared_buffer(&self, len: usize) -> Buffer {
        let alloc_len = len.max(16);
        let raw = unsafe { metal_buffer_new_shared(self.raw, alloc_len) };
        assert!(
            !raw.is_null(),
            "Failed to allocate shared Metal buffer of {} bytes",
            alloc_len
        );
        Buffer {
            raw,
            len: alloc_len,
        }
    }

    pub fn new_private_buffer(&self, len: usize) -> Buffer {
        let alloc_len = len.max(16);
        let raw = unsafe { metal_buffer_new_private(self.raw, alloc_len) };
        assert!(
            !raw.is_null(),
            "Failed to allocate private Metal buffer of {} bytes",
            alloc_len
        );
        Buffer {
            raw,
            len: alloc_len,
        }
    }

    /// Safety: `ptr` must be page-aligned and remain valid for the lifetime of the returned Buffer.
    pub unsafe fn new_nocopy_buffer(&self, ptr: *mut c_void, len: usize) -> Result<Buffer, String> {
        let raw = metal_buffer_new_nocopy(self.raw, ptr, len);
        if raw.is_null() {
            return Err(format!(
                "newBufferWithBytesNoCopy failed for ptr={:p} len={}",
                ptr, len
            ));
        }
        Ok(Buffer { raw, len })
    }

    pub fn command_buffer(&self) -> CommandBuffer {
        let raw = unsafe { metal_cmdbuf_create(self.raw) };
        assert!(!raw.is_null(), "Failed to create MTLCommandBuffer");
        CommandBuffer { raw }
    }
}

impl Drop for MetalDevice {
    fn drop(&mut self) {
        unsafe { metal_ctx_destroy(self.raw) };
    }
}

pub struct Pipeline {
    raw: *mut c_void,
}

unsafe impl Send for Pipeline {}
unsafe impl Sync for Pipeline {}

impl Drop for Pipeline {
    fn drop(&mut self) {
        unsafe { metal_release(self.raw) };
    }
}

pub struct Buffer {
    raw: *mut c_void,
    pub len: usize,
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    pub fn as_ptr(&self) -> *const u8 {
        unsafe { metal_buffer_contents(self.raw) as *const u8 }
    }

    pub fn as_mut_ptr(&self) -> *mut u8 {
        unsafe { metal_buffer_contents(self.raw) as *mut u8 }
    }

    pub fn as_slice<T>(&self) -> &[T] {
        let count = self.len / std::mem::size_of::<T>();
        unsafe { std::slice::from_raw_parts(self.as_ptr() as *const T, count) }
    }

    pub fn as_mut_slice<T>(&self) -> &mut [T] {
        let count = self.len / std::mem::size_of::<T>();
        unsafe { std::slice::from_raw_parts_mut(self.as_mut_ptr() as *mut T, count) }
    }

    pub fn zero(&self) {
        unsafe {
            std::ptr::write_bytes(self.as_mut_ptr(), 0, self.len);
        }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe { metal_release(self.raw) };
    }
}

pub struct CommandBuffer {
    raw: *mut c_void,
}

impl CommandBuffer {
    pub fn compute_encoder(&self) -> ComputeEncoder {
        let raw = unsafe { metal_encoder_create(self.raw) };
        assert!(!raw.is_null());
        ComputeEncoder { raw }
    }

    pub fn commit_and_wait(self) -> f64 {
        let mut gpu_ms = 0.0f64;
        unsafe { metal_cmdbuf_commit_and_wait(self.raw, &mut gpu_ms) };
        std::mem::forget(self);
        gpu_ms
    }

    pub fn commit(self) -> PendingCommandBuffer {
        unsafe { metal_cmdbuf_commit(self.raw) };
        let raw = self.raw;
        std::mem::forget(self);
        PendingCommandBuffer { raw }
    }
}

impl Drop for CommandBuffer {
    fn drop(&mut self) {
        unsafe { metal_release(self.raw) };
    }
}

pub struct PendingCommandBuffer {
    raw: *mut c_void,
}

impl PendingCommandBuffer {
    pub fn wait(self) -> f64 {
        let mut gpu_ms = 0.0f64;
        unsafe { metal_cmdbuf_wait(self.raw, &mut gpu_ms) };
        std::mem::forget(self);
        gpu_ms
    }
}

impl Drop for PendingCommandBuffer {
    fn drop(&mut self) {
        unsafe { metal_release(self.raw) };
    }
}

pub struct ComputeEncoder {
    raw: *mut c_void,
}

impl ComputeEncoder {
    #[inline]
    pub fn set_pipeline(&self, pso: &Pipeline) {
        unsafe { metal_encoder_set_pso(self.raw, pso.raw) };
    }

    #[inline]
    pub fn set_buffer(&self, index: u32, buf: &Buffer, offset: usize) {
        unsafe { metal_encoder_set_buffer(self.raw, buf.raw, offset, index) };
    }

    #[inline]
    pub fn set_bytes<T>(&self, index: u32, val: &T) {
        unsafe {
            metal_encoder_set_bytes(
                self.raw,
                val as *const T as *const c_void,
                std::mem::size_of::<T>(),
                index,
            );
        }
    }

    #[inline]
    pub fn set_threadgroup_mem(&self, index: u32, bytes: usize) {
        unsafe { metal_encoder_set_threadgroup_mem(self.raw, bytes, index) };
    }

    #[inline]
    pub fn dispatch_threadgroups(&self, grid: (u32, u32, u32), tg: (u32, u32, u32)) {
        unsafe {
            metal_encoder_dispatch_threadgroups(self.raw, grid.0, grid.1, grid.2, tg.0, tg.1, tg.2);
        }
    }

    #[inline]
    pub fn dispatch_threads(&self, grid: (u32, u32, u32), tg: (u32, u32, u32)) {
        unsafe {
            metal_encoder_dispatch_threads(self.raw, grid.0, grid.1, grid.2, tg.0, tg.1, tg.2);
        }
    }

    pub fn end(self) {
        unsafe { metal_encoder_end(self.raw) };
        std::mem::forget(self);
    }
}

impl Drop for ComputeEncoder {
    fn drop(&mut self) {
        unsafe { metal_encoder_end(self.raw) };
    }
}
