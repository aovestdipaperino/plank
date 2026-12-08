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

/// `ds4_metal_args_mul_mm` (`metal/dense.metal` line 35;
/// `ds4_gpu_make_mm_args`, `ds4_metal.m` ~5502).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MulMmArgs {
    pub ne00: i32,
    pub ne02: i32,
    pub nb01: u64,
    pub nb02: u64,
    pub nb03: u64,
    pub ne12: i32,
    pub pad0: i32,
    pub nb10: u64,
    pub nb11: u64,
    pub nb12: u64,
    pub nb13: u64,
    pub ne0: i32,
    pub ne1: i32,
    pub r2: i16,
    pub r3: i16,
    pub pad1: i32,
}
// ds4_metal_args_mul_mm: 88 bytes with 8-byte alignment.
const _: () = assert!(size_of::<MulMmArgs>() == 88);
pod!(MulMmArgs);

/// `ds4_metal_args_qwen4_dense_mm` (`metal/qwen4.metal` line 4514;
/// `ds4_gpu_qwen4_dense_mm_tensor` ~50338, `ds4_gpu_qwen4_batch_mm_q8_tensor`
/// ~50423).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DenseMmArgs {
    pub n_tokens: u32,
    pub in_dim: u32,
    pub out_rows: u32,
    pub weight_type: u32,
    pub row_bytes: u32,
    pub n_split: u32,
    pub pad1: u32,
    pub pad2: u32,
}
// ds4_metal_args_qwen4_dense_mm: 8 uint32_t fields = 32 bytes.
const _: () = assert!(size_of::<DenseMmArgs>() == 32);
pod!(DenseMmArgs);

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

/// `ds4_metal_args_qwen4_hc_norm` (`metal/qwen4.metal` line 32;
/// `ds4_gpu_qwen4_hc_norm_tensor`, `ds4_metal.m` ~48617).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HcNormArgs {
    pub n_tokens: u32,
    pub n_embd: u32,
    pub n_hc: u32,
    pub n_inject: u32,
    pub eps: f32,
    pub pad0: u32,
    pub pad1: u32,
    pub pad2: u32,
}
// ds4_metal_args_qwen4_hc_norm: 8 x 4-byte fields = 32 bytes.
const _: () = assert!(size_of::<HcNormArgs>() == 32);
pod!(HcNormArgs);

/// `ds4_metal_args_qwen4_hc_gate_mix` (`metal/qwen4.metal` line 210;
/// `ds4_gpu_qwen4_hc_gate_mix_tensor`, `ds4_metal.m` ~48662).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HcGateMixArgs {
    pub n_tokens: u32,
    pub n_embd: u32,
    pub n_hc: u32,
    pub n_rank: u32,
}
// ds4_metal_args_qwen4_hc_gate_mix: 4 uint32_t fields = 16 bytes.
const _: () = assert!(size_of::<HcGateMixArgs>() == 16);
pod!(HcGateMixArgs);

/// `ds4_metal_args_qwen4_hc_combine` (`metal/qwen4.metal` line 429;
/// `ds4_gpu_qwen4_hc_combine_tensor`, `ds4_metal.m` ~48697).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HcCombineArgs {
    pub n_tokens: u32,
    pub n_embd: u32,
    pub n_hc: u32,
    pub pad0: u32,
}
// ds4_metal_args_qwen4_hc_combine: 4 uint32_t fields = 16 bytes.
const _: () = assert!(size_of::<HcCombineArgs>() == 16);
pod!(HcCombineArgs);

/// `ds4_metal_args_qwen4_ple_gate` (`metal/qwen4.metal` line 961;
/// `ds4_gpu_qwen4_ple_gate_tensor`, `ds4_metal.m` ~49031).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PleGateArgs {
    pub n_tokens: u32,
    pub n_embd: u32,
    pub n_hc: u32,
    pub eps: f32,
}
// ds4_metal_args_qwen4_ple_gate: 4 x 4-byte fields = 16 bytes.
const _: () = assert!(size_of::<PleGateArgs>() == 16);
pod!(PleGateArgs);

/// `ds4_metal_args_qwen4_ple_conv` (`metal/qwen4.metal` line 1045;
/// `ds4_gpu_qwen4_ple_conv_tensor`, `ds4_metal.m` ~49055).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PleConvArgs {
    pub n_tokens: u32,
    pub n_channels: u32,
    pub conv_kernel: u32,
    pub dilation: u32,
    pub weight_f16: u32,
    pub snap_tok: u32,
    pub snap2_tok: u32,
    pub pad2: u32,
}
// ds4_metal_args_qwen4_ple_conv: 8 uint32_t fields = 32 bytes.
const _: () = assert!(size_of::<PleConvArgs>() == 32);
pod!(PleConvArgs);

/// `ds4_metal_args_qwen4_conv_stream` (`metal/qwen4.metal` line 462;
/// `ds4_gpu_qwen4_conv_stream_tensor`, `ds4_metal.m` ~48722).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ConvStreamArgs {
    pub n_tokens: u32,
    pub n_channels: u32,
    pub conv_kernel: u32,
    pub apply_silu: u32,
}
// ds4_metal_args_qwen4_conv_stream: 4 uint32_t fields = 16 bytes.
const _: () = assert!(size_of::<ConvStreamArgs>() == 16);
pod!(ConvStreamArgs);

/// `ds4_metal_args_qwen4_gdn_prep` (`metal/qwen4.metal` line 641;
/// `ds4_gpu_qwen4_gdn_prep_tensor`, `ds4_metal.m` ~48767).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GdnPrepArgs {
    pub n_tokens: u32,
    pub n_k_head: u32,
    pub n_v_head: u32,
    pub head_dim: u32,
}
// ds4_metal_args_qwen4_gdn_prep: 4 uint32_t fields = 16 bytes.
const _: () = assert!(size_of::<GdnPrepArgs>() == 16);
pod!(GdnPrepArgs);

/// `ds4_metal_args_qwen4_gdn_scan` (`metal/qwen4.metal` line 693;
/// `ds4_gpu_qwen4_gdn_scan_tensor`, `ds4_metal.m` ~48789).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GdnScanArgs {
    pub n_tokens: u32,
    pub n_k_head: u32,
    pub n_v_head: u32,
    pub head_dim: u32,
    pub snap_tok: u32,
    pub snap2_tok: u32,
    pub pad1: u32,
    pub pad2: u32,
}
// ds4_metal_args_qwen4_gdn_scan: 8 uint32_t fields = 32 bytes.
const _: () = assert!(size_of::<GdnScanArgs>() == 32);
pod!(GdnScanArgs);

/// `ds4_metal_args_qwen4_gdn_out` (`metal/qwen4.metal` line 928;
/// `ds4_gpu_qwen4_gdn_out_tensor`, `ds4_metal.m` ~49010).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GdnOutArgs {
    pub n_tokens: u32,
    pub n_head: u32,
    pub head_dim: u32,
    pub eps: f32,
}
// ds4_metal_args_qwen4_gdn_out: 4 x 4-byte fields = 16 bytes.
const _: () = assert!(size_of::<GdnOutArgs>() == 16);
pod!(GdnOutArgs);

/// `ds4_metal_args_qwen4_gdn_front` (`metal/qwen4.metal` line 4903;
/// `ds4_gpu_qwen4_gdn_front_tensor`, `ds4_metal.m` ~50223).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GdnFrontArgs {
    pub n_tokens: u32,
    pub n_k_head: u32,
    pub n_v_head: u32,
    pub head_dim: u32,
    pub conv_kernel: u32,
    pub weight_type: u32,
    pub in_dim: u32,
    pub row_bytes: u32,
    pub snap_tok: u32,
    pub snap2_tok: u32,
    pub pad1: u32,
    pub pad2: u32,
}
// ds4_metal_args_qwen4_gdn_front: 12 uint32_t fields = 48 bytes.
const _: () = assert!(size_of::<GdnFrontArgs>() == 48);
pod!(GdnFrontArgs);

/// `ds4_metal_args_qwen4_attn_prep` (`metal/qwen4.metal` line 1246;
/// `ds4_gpu_qwen4_attn_prep_tensor`, `ds4_metal.m` ~49151).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AttnPrepArgs {
    pub n_tokens: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub head_dim: u32,
    pub n_rot: u32,
    pub n_idx_head: u32,
    pub idx_dim: u32,
    pub pos0: u32,
    pub cache_cap: u32,
    pub rope_base: f32,
    pub eps: f32,
    pub pad0: u32,
    pub rope_mscale: f32,
    pub rope_freq: [f32; 32],
}
// ds4_metal_args_qwen4_attn_prep: 13 scalars + 32 floats = 180 bytes.
const _: () = assert!(size_of::<AttnPrepArgs>() == 180);
pod!(AttnPrepArgs);

/// `ds4_metal_args_qwen4_idx_block` (`metal/qwen4.metal` line 1448;
/// `ds4_gpu_qwen4_idx_block_key_tensor`, `ds4_metal.m` ~49194).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IdxBlockKeyArgs {
    pub block0: u32,
    pub n_blocks: u32,
    pub ratio: u32,
    pub idx_dim: u32,
    pub n_rot: u32,
    pub rope_base: f32,
    pub eps: f32,
    pub pad0: u32,
    pub rope_mscale: f32,
    pub rope_freq: [f32; 32],
}
// ds4_metal_args_qwen4_idx_block: 9 scalars + 32 floats = 164 bytes.
const _: () = assert!(size_of::<IdxBlockKeyArgs>() == 164);
pod!(IdxBlockKeyArgs);

/// `ds4_metal_args_qwen4_idx_score` (`metal/qwen4.metal` line 1523;
/// `ds4_gpu_qwen4_idx_score_tensor`, `ds4_metal.m` ~49216).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IdxScoreArgs {
    pub n_tokens: u32,
    pub n_blocks: u32,
    pub n_idx_head: u32,
    pub idx_dim: u32,
    pub pos0: u32,
    pub ratio: u32,
    pub pad0: u32,
    pub pad1: u32,
}
// ds4_metal_args_qwen4_idx_score: 8 uint32_t fields = 32 bytes.
const _: () = assert!(size_of::<IdxScoreArgs>() == 32);
pod!(IdxScoreArgs);

/// `ds4_metal_args_qwen4_idx_select` (`metal/qwen4.metal` line 1712;
/// `ds4_gpu_qwen4_idx_select_tensor`, `ds4_metal.m` ~49252).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IdxSelectArgs {
    pub n_tokens: u32,
    pub n_blocks: u32,
    pub top_k: u32,
    pub pad0: u32,
}
// ds4_metal_args_qwen4_idx_select: 4 uint32_t fields = 16 bytes.
const _: () = assert!(size_of::<IdxSelectArgs>() == 16);
pod!(IdxSelectArgs);

/// `ds4_metal_args_qwen4_idx_expand` (`metal/qwen4.metal` line 2028;
/// `ds4_gpu_qwen4_idx_expand_tensor`, `ds4_metal.m` ~49283).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IdxExpandArgs {
    pub n_tokens: u32,
    pub n_sel_blocks: u32,
    pub ratio: u32,
    pub pos0: u32,
    pub sel_stride: u32,
    pub pad0: u32,
    pub pad1: u32,
    pub pad2: u32,
}
// ds4_metal_args_qwen4_idx_expand: 8 uint32_t fields = 32 bytes.
const _: () = assert!(size_of::<IdxExpandArgs>() == 32);
pod!(IdxExpandArgs);

/// `ds4_metal_args_qwen4_attn_decode` (`metal/qwen4.metal` line 2090;
/// `ds4_gpu_qwen4_attn_decode_tensor`, `ds4_metal.m` ~49322).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AttnDecodeArgs {
    pub n_tokens: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub head_dim: u32,
    pub pos0: u32,
    pub use_sel: u32,
    pub sel_stride: u32,
    pub scale: f32,
    pub n_splits: u32,
    pub keys_per_split: u32,
    pub pad0: u32,
    pub pad1: u32,
}
// ds4_metal_args_qwen4_attn_decode: 12 x 4-byte fields = 48 bytes.
const _: () = assert!(size_of::<AttnDecodeArgs>() == 48);
pod!(AttnDecodeArgs);

/// `ds4_metal_args_qwen4_router` (`metal/qwen4.metal` line 1102;
/// `ds4_gpu_qwen4_router_topk_tensor`, `ds4_metal.m` ~49097).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RouterTopkArgs {
    pub n_tokens: u32,
    pub n_expert: u32,
    pub n_used: u32,
    pub gate_type: u32,
    pub in_dim: u32,
    pub pad0: u32,
    pub pad1: u32,
    pub pad2: u32,
}
// ds4_metal_args_qwen4_router: 8 uint32_t fields = 32 bytes.
const _: () = assert!(size_of::<RouterTopkArgs>() == 32);
pod!(RouterTopkArgs);

/// `ds4_metal_args_qwen4_moe` (`metal/qwen4.metal` line 2568;
/// `qwen4_moe_args`, `ds4_metal.m` ~48395).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MoeArgs {
    pub n_tokens: u32,
    pub n_slots: u32,
    pub in_dim: u32,
    pub out_rows: u32,
    pub weight_type: u32,
    pub row_bytes: u32,
    pub expert_bytes: u64,
    pub has_shared: u32,
    pub shared_type: u32,
    pub shared_row_bytes: u32,
    pub n_total_expert: u32,
    pub list_cap: u32,
    pub pad0: u32,
}
// ds4_metal_args_qwen4_moe: 6 u32 + 1 u64 + 6 u32 = 56 bytes.
const _: () = assert!(size_of::<MoeArgs>() == 56);
pod!(MoeArgs);

/// `ds4_metal_args_qwen4_moe_reduce` (`metal/qwen4.metal` line 3306;
/// `ds4_gpu_qwen4_moe_reduce_tensor`, `ds4_metal.m` ~49780).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MoeReduceArgs {
    pub n_tokens: u32,
    pub n_slots: u32,
    pub dim: u32,
    pub shared_src: u32,
    pub n_hc: u32,
    pub part_stride: u32,
    pub pad1: u32,
    pub pad2: u32,
}
// ds4_metal_args_qwen4_moe_reduce: 8 uint32_t fields = 32 bytes.
const _: () = assert!(size_of::<MoeReduceArgs>() == 32);
pod!(MoeReduceArgs);

/// `ds4_metal_args_qwen4_moe_mm` (`metal/qwen4.metal` line 3359;
/// `qwen4_moe_mm_args`, `ds4_metal.m` ~48371).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MoeMmArgs {
    pub n_tokens: u32,
    pub n_slots: u32,
    pub n_out: u32,
    pub in_dim: u32,
    pub out_rows: u32,
    pub weight_type: u32,
    pub row_bytes: u32,
    pub list_cap: u32,
    pub expert_bytes: u64,
    pub n_expert: u32,
    pub tiles_per_launch: u32,
    pub tail_base: u32,
    pub expert_major: u32,
}
// ds4_metal_args_qwen4_moe_mm: 8 u32 + 1 u64 + 4 u32 = 56 bytes.
const _: () = assert!(size_of::<MoeMmArgs>() == 56);
pod!(MoeMmArgs);

/// `ds4_metal_args_qwen4_rows_f16` (`metal/qwen4.metal` line 3857;
/// `qwen4_nax_half_operand`, `ds4_metal.m` ~49939).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RowsF16Args {
    pub n4: u32,
}
// ds4_metal_args_qwen4_rows_f16: 1 uint32_t field = 4 bytes.
const _: () = assert!(size_of::<RowsF16Args>() == 4);
pod!(RowsF16Args);

/// `qwen4_argmax_args` (`metal/qwen4.metal` line 4996;
/// `ds4_gpu_qwen4_argmax_tensor`, `ds4_metal.m` ~50168).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ArgmaxArgs {
    pub n: u32,
    pub finish: u32,
}
// qwen4_argmax_args: 2 uint32_t fields = 8 bytes.
const _: () = assert!(size_of::<ArgmaxArgs>() == 8);
pod!(ArgmaxArgs);

/// `ds4_metal_args_mul_mv` (`metal/dense.metal`; `ds4_gpu_qwen4_q8_pair_tensor`,
/// `ds4_metal.m` ~20304).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MulMvArgs {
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
    pub nr0: i32,
    pub r2: i16,
    pub r3: i16,
}
// ds4_metal_args_mul_mv: 112 bytes.
const _: () = assert!(size_of::<MulMvArgs>() == 112);
pod!(MulMvArgs);

/// `ds4_metal_args_dsv4_directional_steering_project` (`metal/dsv4_misc.metal` line 392;
/// `ds4_gpu_directional_steering_project_args`, `ds4_metal.m` ~31324).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DirectionalSteeringProjectArgs {
    pub width: u32,
    pub rows: u32,
    pub layer: u32,
    pub n_threads: u32,
    pub scale: f32,
}
const _: () = assert!(size_of::<DirectionalSteeringProjectArgs>() == 20);
pod!(DirectionalSteeringProjectArgs);

/// `ds4_metal_args_qwen4_mtp_stage` (`metal/qwen4.metal` line 4833;
/// `ds4_gpu_qwen4_mtp_stage_tensor`, `ds4_metal.m` ~50181).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MtpStageArgs {
    pub n_embd: u32,
    pub n_hc: u32,
    pub pad0: u32,
    pub eps: f32,
}
const _: () = assert!(size_of::<MtpStageArgs>() == 16);
pod!(MtpStageArgs);

/// `ds4_metal_args_qwen4_mtp_combine` (`metal/qwen4.metal` line 4883;
/// `ds4_gpu_qwen4_mtp_combine_tensor`, `ds4_metal.m` ~50200).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MtpCombineArgs {
    pub n_embd: u32,
    pub n_hc: u32,
}
const _: () = assert!(size_of::<MtpCombineArgs>() == 8);
pod!(MtpCombineArgs);

/// `qwen4_topk_args` (`metal/topk.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TopkArgs {
    pub n: u32,
    pub k: u32,
    pub finish: u32,
    pub pad: u32,
}
const _: () = assert!(size_of::<TopkArgs>() == 16);
pod!(TopkArgs);
