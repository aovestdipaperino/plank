// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `#[repr(C)]` argument structs for the Qwen4 Metal kernels, each pinned to
//! its C struct's byte size with a compile-time `assert!`.

use crate::metal::pod;

/// `ds4_metal_args_mul_mv_ext` (`metal/dense.metal` line 52;
/// `ds4_gpu_mul_mv_ext_args`, `ds4_metal.m` ~5525).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MulMvExtArgs {
    pub ne00: i32,
    pub ne01: i32,
    pub ne02: i32,
    pub pad0: i32,
    pub nb00: u64,
    pub nb01: u64,
    pub nb02: u64,
    pub nb03: u64,
    pub ne10: i32,
    pub ne11: i32,
    pub ne12: i32,
    pub pad1: i32,
    pub nb10: u64,
    pub nb11: u64,
    pub nb12: u64,
    pub nb13: u64,
    pub ne0: i32,
    pub ne1: i32,
    pub r2: i16,
    pub r3: i16,
    pub pad2: i32,
}
// ds4_metal_args_mul_mv_ext: 112 bytes with 8-byte alignment.
const _: () = assert!(size_of::<MulMvExtArgs>() == 112);
pod!(MulMvExtArgs);

/// `ds4_metal_args_qwen4_gemv` (`metal/qwen4.metal` line 2702;
/// `ds4_gpu_qwen4_multi_gemv_tensor`, `ds4_metal.m` ~50270).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MultiGemvArgs {
    pub n_tokens: u32,
    pub in_dim: u32,
    pub n_out: u32,
    pub pad0: u32,
    pub out_rows: [u32; 4],
    pub types: [u32; 4],
    pub row_bytes: [u32; 4],
}
// ds4_metal_args_qwen4_gemv: 16 uint32_t fields = 64 bytes.
const _: () = assert!(size_of::<MultiGemvArgs>() == 64);
pod!(MultiGemvArgs);
