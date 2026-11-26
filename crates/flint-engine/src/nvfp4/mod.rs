//! NVFP4 weights: the block format, and the kernels that multiply by them.

pub mod block;
#[cfg(feature = "candle")]
pub mod cpu;
#[cfg(all(feature = "candle", target_os = "macos"))]
pub(crate) mod metal;
#[cfg(feature = "candle")]
pub mod ops;
#[cfg(feature = "candle")]
pub mod tensor;

/// The NVFP4 Metal kernels for a crate that compiles them into its own
/// library: the shader source, the `MoE` parameter block, the launch
/// constants its dispatches must use, and the whole-file no-copy buffer.
#[cfg(all(feature = "candle", target_os = "macos"))]
pub mod kernels {
    pub use super::metal::{
        GROUP_MAX_EXPERTS, GROUP_THREADS, MM_THREADS, MOE_DN_TN, MOE_GU_TN, MOE_TT, MV_ROWS_PER_TG,
        MV_THREADS, MoeParams, SIMD_WIDTH, SUM_THREADS, file_buffer, shader_source,
    };
}
