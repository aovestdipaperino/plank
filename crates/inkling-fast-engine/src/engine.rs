use crate::gguf::{GgmlType, GgufFile, TensorInfo};
use crate::metal::{Buffer, ComputeEncoder, MetalDevice, Pipeline};
use std::sync::Arc;

pub const D: usize = 2304;
pub const N_LAYERS: usize = 24;
pub const N_VISITS: usize = 48;
pub const N_HEADS: usize = 24;
pub const N_KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const Q_DIM: usize = N_HEADS * HEAD_DIM; // 3072
pub const KV_DIM: usize = N_KV_HEADS * HEAD_DIM; // 1024
pub const D_REL: usize = 16;
pub const REL_DIM: usize = N_HEADS * D_REL; // 384
pub const REL_EXTENT: usize = 1024;
pub const SLIDING_WINDOW: usize = 1024;
pub const SLIDING_KV_CAP: usize = 2048; // >= 1024 + 1024 (power-of-two) so batched prefill & verify never clobber in-window KV!
pub const INTER: usize = 1152;
pub const N_EXPERTS: usize = 128;
pub const TOP_K: usize = 8;
pub const VOCAB_PADDED: usize = 201024;
pub const VOCAB_UNPADDED: usize = 200058;
pub const LOOP_START: usize = 6;
pub const LOOP_END: usize = 18;
pub const LOOP_COUNT: usize = 3;
pub const GATE_RANK: usize = 64;

pub const EPS: f32 = 1e-6;
pub const QK_CLIP: f32 = 22.627417;
pub const REL_CLIP: f32 = 8.0;
pub const LOG_FLOOR: f32 = 8192.0;
pub const LOG_ALPHA: f32 = 0.1;
pub const GATE_CAP: f32 = 4.0;
pub const UP_CAP: f32 = 25.0;
pub const ROUTE_SCALE: f32 = 8.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q8Kernel {
    Baseline,
    V1,
}

pub const MAX_PREFILL_BATCH: usize = 1024;

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub max_ctx: usize,
    pub experiment: String,
    pub q8_kernel: Q8Kernel,
    pub attn_v2: bool,
    pub fused_qkv: bool,
    pub fused_small: bool,
    pub loop_f16: bool,
    pub prefill_batch: usize,
    pub fast_verify: bool,
    pub mma_prefill: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            max_ctx: 8192,
            experiment: "exp-16-mma-prefill".to_string(),
            q8_kernel: Q8Kernel::V1,
            attn_v2: true,
            fused_qkv: true,
            fused_small: true,
            loop_f16: true,
            prefill_batch: 128,
            fast_verify: false,
            mma_prefill: true,
        }
    }
}

#[derive(Clone, Copy)]
struct TensorRef {
    offset: usize,
    is_q4: bool,
    is_iq4nl: bool,
}

struct LoopWeights {
    msg_query: TensorRef,
    ctrl_down: [TensorRef; 4],   // q, k, v, ffn (offsets in weights_buf)
    ctrl_forget: [TensorRef; 4], // q, k, v, ffn
    ctrl_gain: [TensorRef; 4],   // q, k, v, ffn
    ctrl_down_f16: [usize; 4],   // offsets in loop_f16_buf
    ctrl_forget_f16: [usize; 4],
    ctrl_gain_f16: [usize; 4],
}

struct LayerWeights {
    is_global: bool,
    is_boundary: bool,
    attn_res_query: Option<TensorRef>,
    in_norm: [TensorRef; 3], // sliding: all 3 point to attn_norm; global: q, k, v norms
    attn_q: TensorRef,
    attn_k: TensorRef,
    attn_v: TensorRef,
    attn_r: TensorRef,
    attn_gate: TensorRef,
    attn_sink: TensorRef,
    attn_o: TensorRef,
    attn_q_clip: TensorRef,
    attn_rel_clip: TensorRef,
    attn_rel_bias: TensorRef,
    attn_k_conv: TensorRef,
    attn_v_conv: TensorRef,
    attn_k_conv_proj: Option<TensorRef>,
    attn_v_conv_proj: Option<TensorRef>,
    attn_post_conv: TensorRef,
    ffn_res_query: TensorRef,
    ffn_norm: TensorRef,
    ffn_gate_inp: TensorRef,
    exp_probs_b: TensorRef,
    ffn_gate_up_exps: TensorRef,
    ffn_down_exps: TensorRef,
    ffn_post_conv: TensorRef,
    loop_w: Option<LoopWeights>,
}

struct Pipelines {
    embed_q8_0_norm: Pipeline,
    rms_norm: Pipeline,
    rms_depth_attn_rms_fused: Pipeline,
    depth_attention: Pipeline,
    loop_gate_prepare_both: Pipeline,
    loop_gate_apply: Pipeline,
    loop_gate_prepare_3way: Pipeline,
    loop_gate_down_3way: Pipeline,
    loop_gate_apply_3way: Pipeline,
    loop_gate_apply_v2: Pipeline,
    loop_gate_down_3way_f16: Pipeline,
    loop_gate_apply_3way_f16: Pipeline,
    loop_gate_apply_v2_f16: Pipeline,
    f16_matvec: Pipeline,
    rms_norm_3way: Pipeline,
    clip_qkr_vnorm_kv_fused: Pipeline,
    short_conv_kv_static: Pipeline,
    short_conv_post_residual: Pipeline,
    f32_matvec: Pipeline,
    q8_0_matvec: Pipeline,
    q8_0_matvec_qkvgrs: Pipeline,
    short_conv_static: Pipeline,
    short_conv_dynamic: Pipeline,
    l2_clip_heads: Pipeline,
    vnorm_and_kv_append: Pipeline,
    inkling2_attn_decode: Pipeline,
    inkling2_attn_splitk_stage1: Pipeline,
    inkling2_attn_splitk_stage2: Pipeline,
    moe_route_top8: Pipeline,
    moe_gate_up_situ: Pipeline,
    moe_down_combine: Pipeline,
    vec_add: Pipeline,
    vec_copy: Pipeline,
    argmax_stage1: Pipeline,
    argmax_stage2: Pipeline,
    // Batched prefill pipelines
    embed_q8_0_norm_batch: Pipeline,
    rms_norm_batch: Pipeline,
    depth_attention_batch: Pipeline,
    q8_0_matmul_batch: Pipeline,
    f32_matmul_batch: Pipeline,
    f16_matmul_batch: Pipeline,
    short_conv_static_batch: Pipeline,
    short_conv_dynamic_batch: Pipeline,
    short_conv_static_par: Pipeline,
    short_conv_dynamic_par: Pipeline,
    short_conv_state_update: Pipeline,
    f32_matmul_mma: Pipeline,
    f16_matmul_mma: Pipeline,
    loop_gate_apply_mma_f16: Pipeline,
    clip_qkr_vnorm_kv_batch: Pipeline,
    inkling2_attn_prefill_batch: Pipeline,
    inkling2_attn_prefill_gqa: Pipeline,
    inkling2_attn_prefill_mma: Pipeline,
    loop_gate_prepare_batch: Pipeline,
    loop_gate_apply_batch_f16: Pipeline,
    moe_route_top8_batch: Pipeline,
    moe_gate_up_situ_batch: Pipeline,
    moe_down_combine_batch: Pipeline,
    moe_group_experts: Pipeline,
    moe_gate_up_situ_grouped: Pipeline,
    moe_down_grouped: Pipeline,
    moe_reduce_8: Pipeline,
    save_tap_batch: Pipeline,
    short_conv_static_verify: Pipeline,
    short_conv_dynamic_verify: Pipeline,
    argmax_batch: Pipeline,
    q8_0_matmul_verify8: Pipeline,
    q8_0_matmul_qkvgrs_verify8: Pipeline,
    q8_0_matmul_qkvgrs_bt4: Pipeline,
    q8_0_matmul_bt5: Pipeline,
    q8_0_matmul_qkvgrs_bt5: Pipeline,
    q8_0_matmul_mma: Pipeline,
    moe_gate_up_situ_mma: Pipeline,
    moe_down_mma: Pipeline,
    inkling2_attn_verify_splitk_s1: Pipeline,
    inkling2_attn_verify_splitk_s2: Pipeline,
    moe_gate_up_situ_q4_0: Pipeline,
    moe_down_combine_q4_0: Pipeline,
    moe_gate_up_situ_grouped_q4_0: Pipeline,
    moe_down_grouped_q4_0: Pipeline,
    moe_gate_up_situ_mma_q4_0: Pipeline,
    moe_down_mma_q4_0: Pipeline,
    logit_softcap: Pipeline,
    q4_0_matvec_v1: Pipeline,
    q4_0_matvec_qkvgrs: Pipeline,
    q4_0_matmul_batch: Pipeline,
    q4_0_matmul_mma: Pipeline,
    moe_gate_up_situ_iq4_nl: Pipeline,
    moe_down_combine_iq4_nl: Pipeline,
    moe_gate_up_situ_grouped_iq4_nl: Pipeline,
    moe_down_grouped_iq4_nl: Pipeline,
    moe_gate_up_situ_mma_iq4_nl: Pipeline,
    moe_down_mma_iq4_nl: Pipeline,
    // Runtime-detected Metal 4 TensorOps (NAX) 64x64x32 prefill pipelines (M5+)
    q8_0_matmul_nax: Option<Pipeline>,
    q4_0_matmul_nax: Option<Pipeline>,
    moe_gate_up_situ_nax: Option<Pipeline>,
    moe_down_nax: Option<Pipeline>,
    moe_gate_up_situ_nax_q4_0: Option<Pipeline>,
    moe_down_nax_q4_0: Option<Pipeline>,
    moe_gate_up_situ_nax_iq4_nl: Option<Pipeline>,
    moe_down_nax_iq4_nl: Option<Pipeline>,
    f32_matmul_nax: Option<Pipeline>,
    f16_matmul_nax: Option<Pipeline>,
    loop_gate_apply_nax_f16: Option<Pipeline>,
    // Multi-slot fanout pipelines
    short_conv_static_slots: Pipeline,
    short_conv_dynamic_slots: Pipeline,
    clip_qkr_vnorm_kv_slots: Pipeline,
    inkling2_attn_slots: Pipeline,
    inkling2_attn_slots_splitk_s1: Pipeline,
}

struct PrefillScratch {
    token_ids: Buffer,      // [B] u32 (shared)
    h: Buffer,              // [B, D]
    normed: Buffer,         // [B, D]
    blocks: Buffer,         // [6, B, D]
    loop_in: Buffer,        // [B, D]
    bank: Buffer,           // [3, B, D]
    bank_partial: Buffer,   // [B, D]
    messages: Buffer,       // [4, B, D]
    attn_in: Buffer,        // [3, B, D]
    qkv_normed: Buffer,     // [3, B, D]
    gate_both: Buffer,      // [B, 2*D]
    gate_st: Buffer,        // [B, 64]
    gate_tmp: Buffer,       // [B, D]
    q: Buffer,              // [B, Q_DIM]
    k: Buffer,              // [B, KV_DIM]
    v: Buffer,              // [B, KV_DIM]
    k_conved: Buffer,       // [B, KV_DIM]
    v_conved: Buffer,       // [B, KV_DIM]
    k_dyn: Buffer,          // [B, 32]
    v_dyn: Buffer,          // [B, 32]
    r: Buffer,              // [B, REL_DIM]
    gate: Buffer,           // [B, Q_DIM]
    sinks: Buffer,          // [B, N_HEADS]
    attn_out: Buffer,       // [B, Q_DIM]
    o_proj: Buffer,         // [B, D]
    o_conved: Buffer,       // [B, D]
    residual: Buffer,       // [B, D]
    res_normed: Buffer,     // [B, D]
    mlp_in: Buffer,         // [B, D]
    mlp_normed: Buffer,     // [B, D]
    router_logits: Buffer,  // [B, 128]
    top_idx: Buffer,        // [B, 8]
    top_weights: Buffer,    // [B, 8]
    moe_act: Buffer,        // [B, 8, INTER]
    moe_out: Buffer,        // [B, D]
    mlp_conved: Buffer,     // [B, D]
    exp_counts: Buffer,     // [128] u32
    exp_offsets: Buffer,    // [128] u32
    sorted_tokens: Buffer,  // [B * 8] u32
    sorted_kslots: Buffer,  // [B * 8] u32
    sorted_weights: Buffer, // [B * 8] f32
    moe_partials: Buffer,   // [B, 8, D] f32
    verify_logits: Buffer,  // [8, VOCAB_UNPADDED] f32
    verify_tokens: Buffer,  // [8] u32 (shared!)
    verify_part_o: Buffer,  // [8, 24, 16, 128] f32
    verify_part_m: Buffer,  // [8, 24, 16] f32
    verify_part_l: Buffer,  // [8, 24, 16] f32
}

struct VisitCache {
    is_sliding: bool,
    k_cache: Buffer, // [cap, 8, 128] half
    v_cache: Buffer, // [cap, 8, 128] half
    k_conv: Buffer,  // [3, 1024] f32
    v_conv: Buffer,  // [3, 1024] f32
    a_conv: Buffer,  // [3, 2304] f32
    m_conv: Buffer,  // [3, 2304] f32
    // Per-prefix conv history for exact speculative rollback (max verify block = 8)
    k_conv_hist: Buffer, // [8, 3, 1024] f32
    v_conv_hist: Buffer, // [8, 3, 1024] f32
    a_conv_hist: Buffer, // [8, 3, 2304] f32
    m_conv_hist: Buffer, // [8, 3, 2304] f32
}

struct Scratch {
    h: Buffer,                // [D] f32
    normed: Buffer,           // [D] f32
    blocks: Buffer,           // [8, D] f32
    loop_in: Buffer,          // [D] f32
    bank: Buffer,             // [4, D] f32
    bank_partial: Buffer,     // [D] f32
    messages: Buffer,         // [4, D] f32
    attn_in: Buffer,          // [3, D] f32
    qkv_normed: Buffer,       // [3, D] f32
    gate_both: Buffer,        // [3, 2*D] f32
    gate_st: Buffer,          // [3, 64] f32
    gate_tmp: Buffer,         // [3, D] f32
    q: Buffer,                // [Q_DIM] f32
    k: Buffer,                // [KV_DIM] f32
    v: Buffer,                // [KV_DIM] f32
    k_conved: Buffer,         // [KV_DIM] f32
    v_conved: Buffer,         // [KV_DIM] f32
    k_dyn: Buffer,            // [32] f32
    v_dyn: Buffer,            // [32] f32
    r: Buffer,                // [REL_DIM] f32
    gate: Buffer,             // [Q_DIM] f32
    sinks: Buffer,            // [N_HEADS] f32
    attn_out: Buffer,         // [Q_DIM] f32
    attn_partial_out: Buffer, // [24, 16, 128] f32
    attn_partial_ml: Buffer,  // [24, 16, 2] f32
    o_proj: Buffer,           // [D] f32
    o_conved: Buffer,         // [D] f32
    residual: Buffer,         // [D] f32
    res_normed: Buffer,       // [D] f32
    mlp_in: Buffer,           // [D] f32
    mlp_normed: Buffer,       // [D] f32
    router_logits: Buffer,    // [128] f32
    top_idx: Buffer,          // [8] u32
    top_weights: Buffer,      // [8] f32
    moe_act: Buffer,          // [8, INTER] f32
    moe_out: Buffer,          // [D] f32
    mlp_conved: Buffer,       // [D] f32
    logits: Buffer,           // [VOCAB_PADDED] f32
    argmax_val: Buffer,       // [256] f32
    argmax_idx: Buffer,       // [256] u32
    out_token: Buffer,        // [1] u32 (shared!)
}

struct FanoutVisitSlots {
    is_sliding: bool,
    k_slots: Buffer, // [n_slots, cap, 8, 128] half
    v_slots: Buffer, // [n_slots, cap, 8, 128] half
    k_conv: Buffer,  // [n_slots, 3, KV_DIM] f32
    v_conv: Buffer,  // [n_slots, 3, KV_DIM] f32
    a_conv: Buffer,  // [n_slots, 3, D] f32
    m_conv: Buffer,  // [n_slots, 3, D] f32
}

pub struct FanoutPool {
    pub n_slots: usize,
    pub prefix_len: usize,
    pub suffix_cap: usize,
    pub suffix_lens: Vec<usize>,
    visits: Vec<FanoutVisitSlots>,
    slot_ids_buf: Buffer, // [max(n_slots, MAX_PREFILL_BATCH)] u32 (shared)
    slot_pos_buf: Buffer, // [max(n_slots, MAX_PREFILL_BATCH)] u32 (shared)
    slot_logits: Buffer,  // [n_slots, VOCAB_UNPADDED] f32 (private)
    slot_tokens: Buffer,  // [n_slots] u32 (shared)
}

pub struct Inkling2Engine {
    pub device: Arc<MetalDevice>,
    pub config: EngineConfig,
    _gguf: GgufFile,
    pub weights_buf: Buffer,
    loop_f16_buf: Buffer,
    pub taps_buf: Buffer, // [max_ctx, 4, D] half (taps at visits 5, 23, 41, 48)
    pub token_embd_off: usize,
    pub token_embd_norm_off: usize,
    pub output_weight_off: usize,
    token_embd: TensorRef,
    token_embd_norm: TensorRef,
    output_res_query: TensorRef,
    output_norm: TensorRef,
    output_weight: TensorRef,
    layers: Vec<LayerWeights>,
    pipelines: Pipelines,
    caches: Vec<VisitCache>,
    scratch: Scratch,
    prefill: PrefillScratch,
    pub pos: usize,
    fanout: Option<FanoutPool>,
}

#[inline]
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7fffff;
    if exp == 0xff {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (frac | 0x800000) >> (1 - new_exp + 13);
        return sign | (m as u16);
    }
    let rounded = frac + 0x1000;
    if (rounded & 0x800000) != 0 {
        let e = new_exp + 1;
        if e >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
}

fn tref(gguf: &GgufFile, name: &str) -> Result<TensorRef, String> {
    let t: &TensorInfo = gguf.tensor(name)?;
    Ok(TensorRef {
        offset: t.file_offset,
        is_q4: t.dtype == GgmlType::Q4_0,
        is_iq4nl: t.dtype == GgmlType::IQ4_NL,
    })
}

pub fn visit_map(v: usize) -> (usize, usize) {
    if v < 6 {
        (v, 0)
    } else if v < 6 + 12 * 3 {
        let rel = v - 6;
        (6 + (rel % 12), rel / 12)
    } else {
        (18 + (v - 42), 0)
    }
}

/// Execution mode for [`Inkling2Engine::forward_batch_ex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchMode {
    /// Batched prefill (B <= 64).
    Prefill {
        compute_last_logits: bool,
        record_taps: bool,
    },
    /// Speculative verify (B <= 8): records conv history for exact rollback,
    /// records all 4 DSpark taps, and computes target greedy predictions for
    /// every token in the batch.
    Verify,
}

impl Inkling2Engine {
    pub fn load(gguf: GgufFile, config: EngineConfig) -> Result<Self, String> {
        let shader_src = include_str!("shaders.metal");
        let device = MetalDevice::new(shader_src)?;

        // Zero-copy Metal buffer over mmap'd GGUF file!
        let weights_buf = unsafe {
            device.new_nocopy_buffer(gguf.mmap_ptr as *mut std::ffi::c_void, gguf.mmap_len)?
        };

        let pipelines = Pipelines {
            embed_q8_0_norm: device.pipeline("embed_q8_0_norm")?,
            rms_norm: device.pipeline("rms_norm")?,
            rms_depth_attn_rms_fused: device.pipeline("rms_depth_attn_rms_fused")?,
            depth_attention: device.pipeline("depth_attention")?,
            loop_gate_prepare_both: device.pipeline("loop_gate_prepare_both")?,
            loop_gate_apply: device.pipeline("loop_gate_apply")?,
            loop_gate_prepare_3way: device.pipeline("loop_gate_prepare_3way")?,
            loop_gate_down_3way: device.pipeline("loop_gate_down_3way")?,
            loop_gate_apply_3way: device.pipeline("loop_gate_apply_3way")?,
            loop_gate_apply_v2: device.pipeline("loop_gate_apply_v2")?,
            loop_gate_down_3way_f16: device.pipeline("loop_gate_down_3way_f16")?,
            loop_gate_apply_3way_f16: device.pipeline("loop_gate_apply_3way_f16")?,
            loop_gate_apply_v2_f16: device.pipeline("loop_gate_apply_v2_f16")?,
            f16_matvec: device.pipeline("f16_matvec")?,
            rms_norm_3way: device.pipeline("rms_norm_3way")?,
            clip_qkr_vnorm_kv_fused: device.pipeline("clip_qkr_vnorm_kv_fused")?,
            short_conv_kv_static: device.pipeline("short_conv_kv_static")?,
            short_conv_post_residual: device.pipeline("short_conv_post_residual")?,
            f32_matvec: device.pipeline("f32_matvec")?,
            q8_0_matvec: device.pipeline(match config.q8_kernel {
                Q8Kernel::Baseline => "q8_0_matvec_baseline",
                Q8Kernel::V1 => "q8_0_matvec_v1",
            })?,
            q8_0_matvec_qkvgrs: device.pipeline("q8_0_matvec_qkvgrs")?,
            short_conv_static: device.pipeline("short_conv_static")?,
            short_conv_dynamic: device.pipeline("short_conv_dynamic")?,
            l2_clip_heads: device.pipeline("l2_clip_heads")?,
            vnorm_and_kv_append: device.pipeline("vnorm_and_kv_append")?,
            inkling2_attn_decode: device.pipeline(if config.attn_v2 {
                "inkling2_attn_decode_v2"
            } else {
                "inkling2_attn_decode"
            })?,
            inkling2_attn_splitk_stage1: device.pipeline("inkling2_attn_splitk_stage1")?,
            inkling2_attn_splitk_stage2: device.pipeline("inkling2_attn_splitk_stage2")?,
            moe_route_top8: device.pipeline("moe_route_top8")?,
            moe_gate_up_situ: device.pipeline(match config.q8_kernel {
                Q8Kernel::Baseline => "moe_gate_up_situ_baseline",
                Q8Kernel::V1 => "moe_gate_up_situ_v1",
            })?,
            moe_down_combine: device.pipeline(match config.q8_kernel {
                Q8Kernel::Baseline => "moe_down_combine_baseline",
                Q8Kernel::V1 => "moe_down_combine_v1",
            })?,
            vec_add: device.pipeline("vec_add")?,
            vec_copy: device.pipeline("vec_copy")?,
            argmax_stage1: device.pipeline("argmax_stage1")?,
            argmax_stage2: device.pipeline("argmax_stage2")?,
            embed_q8_0_norm_batch: device.pipeline("embed_q8_0_norm_batch")?,
            rms_norm_batch: device.pipeline("rms_norm_batch")?,
            depth_attention_batch: device.pipeline("depth_attention_batch")?,
            q8_0_matmul_batch: device.pipeline("q8_0_matmul_batch")?,
            f32_matmul_batch: device.pipeline("f32_matmul_batch")?,
            f16_matmul_batch: device.pipeline("f16_matmul_batch")?,
            short_conv_static_batch: device.pipeline("short_conv_static_batch")?,
            short_conv_dynamic_batch: device.pipeline("short_conv_dynamic_batch")?,
            short_conv_static_par: device.pipeline("short_conv_static_par")?,
            short_conv_dynamic_par: device.pipeline("short_conv_dynamic_par")?,
            short_conv_state_update: device.pipeline("short_conv_state_update")?,
            f32_matmul_mma: device.pipeline("f32_matmul_mma")?,
            f16_matmul_mma: device.pipeline("f16_matmul_mma")?,
            loop_gate_apply_mma_f16: device.pipeline("loop_gate_apply_mma_f16")?,
            clip_qkr_vnorm_kv_batch: device.pipeline("clip_qkr_vnorm_kv_batch")?,
            inkling2_attn_prefill_batch: device.pipeline("inkling2_attn_prefill_batch")?,
            inkling2_attn_prefill_gqa: device.pipeline("inkling2_attn_prefill_gqa")?,
            inkling2_attn_prefill_mma: device.pipeline("inkling2_attn_prefill_mma")?,
            loop_gate_prepare_batch: device.pipeline("loop_gate_prepare_batch")?,
            loop_gate_apply_batch_f16: device.pipeline("loop_gate_apply_batch_f16")?,
            moe_route_top8_batch: device.pipeline("moe_route_top8_batch")?,
            moe_gate_up_situ_batch: device.pipeline("moe_gate_up_situ_batch")?,
            moe_down_combine_batch: device.pipeline("moe_down_combine_batch")?,
            moe_group_experts: device.pipeline("moe_group_experts")?,
            moe_gate_up_situ_grouped: device.pipeline("moe_gate_up_situ_grouped")?,
            moe_down_grouped: device.pipeline("moe_down_grouped")?,
            moe_reduce_8: device.pipeline("moe_reduce_8")?,
            save_tap_batch: device.pipeline("save_tap_batch")?,
            short_conv_static_verify: device.pipeline("short_conv_static_verify")?,
            short_conv_dynamic_verify: device.pipeline("short_conv_dynamic_verify")?,
            argmax_batch: device.pipeline("argmax_batch")?,
            q8_0_matmul_verify8: device.pipeline("q8_0_matmul_verify8")?,
            q8_0_matmul_qkvgrs_verify8: device.pipeline("q8_0_matmul_qkvgrs_verify8")?,
            q8_0_matmul_qkvgrs_bt4: device.pipeline("q8_0_matmul_qkvgrs_bt4")?,
            q8_0_matmul_bt5: device.pipeline("q8_0_matmul_bt5")?,
            q8_0_matmul_qkvgrs_bt5: device.pipeline("q8_0_matmul_qkvgrs_bt5")?,
            q8_0_matmul_mma: device.pipeline("q8_0_matmul_mma")?,
            moe_gate_up_situ_mma: device.pipeline("moe_gate_up_situ_mma")?,
            moe_down_mma: device.pipeline("moe_down_mma")?,
            inkling2_attn_verify_splitk_s1: device.pipeline("inkling2_attn_verify_splitk_s1")?,
            inkling2_attn_verify_splitk_s2: device.pipeline("inkling2_attn_verify_splitk_s2")?,
            moe_gate_up_situ_q4_0: device.pipeline("moe_gate_up_situ_q4_0")?,
            moe_down_combine_q4_0: device.pipeline("moe_down_combine_q4_0")?,
            moe_gate_up_situ_grouped_q4_0: device.pipeline("moe_gate_up_situ_grouped_q4_0")?,
            moe_down_grouped_q4_0: device.pipeline("moe_down_grouped_q4_0")?,
            moe_gate_up_situ_mma_q4_0: device.pipeline("moe_gate_up_situ_mma_q4_0")?,
            moe_down_mma_q4_0: device.pipeline("moe_down_mma_q4_0")?,
            logit_softcap: device.pipeline("logit_softcap")?,
            q4_0_matvec_v1: device.pipeline("q4_0_matvec_v1")?,
            q4_0_matvec_qkvgrs: device.pipeline("q4_0_matvec_qkvgrs")?,
            q4_0_matmul_batch: device.pipeline("q4_0_matmul_batch")?,
            q4_0_matmul_mma: device.pipeline("q4_0_matmul_mma")?,
            moe_gate_up_situ_iq4_nl: device.pipeline("moe_gate_up_situ_iq4_nl")?,
            moe_down_combine_iq4_nl: device.pipeline("moe_down_combine_iq4_nl")?,
            moe_gate_up_situ_grouped_iq4_nl: device.pipeline("moe_gate_up_situ_grouped_iq4_nl")?,
            moe_down_grouped_iq4_nl: device.pipeline("moe_down_grouped_iq4_nl")?,
            moe_gate_up_situ_mma_iq4_nl: device.pipeline("moe_gate_up_situ_mma_iq4_nl")?,
            moe_down_mma_iq4_nl: device.pipeline("moe_down_mma_iq4_nl")?,
            q8_0_matmul_nax: if device.has_nax() {
                device.pipeline("q8_0_matmul_nax").ok()
            } else {
                None
            },
            q4_0_matmul_nax: if device.has_nax() {
                device.pipeline("q4_0_matmul_nax").ok()
            } else {
                None
            },
            moe_gate_up_situ_nax: if device.has_nax() {
                device.pipeline("moe_gate_up_situ_nax").ok()
            } else {
                None
            },
            moe_down_nax: if device.has_nax() {
                device.pipeline("moe_down_nax").ok()
            } else {
                None
            },
            moe_gate_up_situ_nax_q4_0: if device.has_nax() {
                device.pipeline("moe_gate_up_situ_nax_q4_0").ok()
            } else {
                None
            },
            moe_down_nax_q4_0: if device.has_nax() {
                device.pipeline("moe_down_nax_q4_0").ok()
            } else {
                None
            },
            moe_gate_up_situ_nax_iq4_nl: if device.has_nax() {
                device.pipeline("moe_gate_up_situ_nax_iq4_nl").ok()
            } else {
                None
            },
            moe_down_nax_iq4_nl: if device.has_nax() {
                device.pipeline("moe_down_nax_iq4_nl").ok()
            } else {
                None
            },
            f32_matmul_nax: if device.has_nax() {
                device.pipeline("f32_matmul_nax").ok()
            } else {
                None
            },
            f16_matmul_nax: if device.has_nax() {
                device.pipeline("f16_matmul_nax").ok()
            } else {
                None
            },
            loop_gate_apply_nax_f16: if device.has_nax() {
                device.pipeline("loop_gate_apply_nax_f16").ok()
            } else {
                None
            },
            short_conv_static_slots: device.pipeline("short_conv_static_slots")?,
            short_conv_dynamic_slots: device.pipeline("short_conv_dynamic_slots")?,
            clip_qkr_vnorm_kv_slots: device.pipeline("clip_qkr_vnorm_kv_slots")?,
            inkling2_attn_slots: device.pipeline("inkling2_attn_slots")?,
            inkling2_attn_slots_splitk_s1: device.pipeline("inkling2_attn_slots_splitk_s1")?,
        };

        let token_embd = tref(&gguf, "token_embd.weight")?;
        let token_embd_norm = tref(&gguf, "token_embd_norm.weight")?;
        let output_res_query = tref(&gguf, "output_res_query.weight")?;
        let output_norm = tref(&gguf, "output_norm.weight")?;
        let output_weight = tref(&gguf, "output.weight")?;

        // Allocate F16 buffer for 12 looped layers' controller weights:
        // per layer: 4 * (4608*64 + 64*2304 + 64*2304) = 4 * 589,824 = 2,359,296 elems -> 4,718,592 bytes
        // 12 layers -> 56,623,104 bytes (~54 MiB)
        let loop_f16_bytes = if config.loop_f16 {
            12 * 4 * (2 * D * GATE_RANK + 2 * GATE_RANK * D) * 2
        } else {
            64
        };
        let loop_f16_buf = device.new_shared_buffer(loop_f16_bytes);
        let mut loop_f16_cursor: usize = 0;

        let mut layers = Vec::with_capacity(N_LAYERS);
        for l in 0..N_LAYERS {
            let p = format!("blk.{}", l);
            let is_global = l % 6 == 5;
            let is_boundary = l % 6 == 0;
            let attn_res_query = if l > 0 {
                Some(tref(&gguf, &format!("{}.attn_res_query.weight", p))?)
            } else {
                None
            };
            let in_norm = if is_global {
                [
                    tref(&gguf, &format!("{}.attn_q_inp_norm.weight", p))?,
                    tref(&gguf, &format!("{}.attn_k_inp_norm.weight", p))?,
                    tref(&gguf, &format!("{}.attn_v_inp_norm.weight", p))?,
                ]
            } else {
                let n = tref(&gguf, &format!("{}.attn_norm.weight", p))?;
                [n, n, n]
            };
            let (attn_k_conv_proj, attn_v_conv_proj) = if is_global {
                (
                    Some(tref(&gguf, &format!("{}.attn_k_conv_proj.weight", p))?),
                    Some(tref(&gguf, &format!("{}.attn_v_conv_proj.weight", p))?),
                )
            } else {
                (None, None)
            };
            let loop_w = if l >= LOOP_START && l < LOOP_END {
                let ctrl_down = [
                    tref(&gguf, &format!("{}.loop_q_ctrl_down.weight", p))?,
                    tref(&gguf, &format!("{}.loop_k_ctrl_down.weight", p))?,
                    tref(&gguf, &format!("{}.loop_v_ctrl_down.weight", p))?,
                    tref(&gguf, &format!("{}.loop_ffn_ctrl_down.weight", p))?,
                ];
                let ctrl_forget = [
                    tref(&gguf, &format!("{}.loop_q_ctrl_forget.weight", p))?,
                    tref(&gguf, &format!("{}.loop_k_ctrl_forget.weight", p))?,
                    tref(&gguf, &format!("{}.loop_v_ctrl_forget.weight", p))?,
                    tref(&gguf, &format!("{}.loop_ffn_ctrl_forget.weight", p))?,
                ];
                let ctrl_gain = [
                    tref(&gguf, &format!("{}.loop_q_ctrl_gain.weight", p))?,
                    tref(&gguf, &format!("{}.loop_k_ctrl_gain.weight", p))?,
                    tref(&gguf, &format!("{}.loop_v_ctrl_gain.weight", p))?,
                    tref(&gguf, &format!("{}.loop_ffn_ctrl_gain.weight", p))?,
                ];
                let mut ctrl_down_f16 = [0usize; 4];
                let mut ctrl_forget_f16 = [0usize; 4];
                let mut ctrl_gain_f16 = [0usize; 4];
                if config.loop_f16 {
                    let dst_u16 = loop_f16_buf.as_mut_slice::<u16>();
                    let mut copy_f16 = |tr: TensorRef, n_elems: usize| -> usize {
                        let byte_off = loop_f16_cursor;
                        let u16_off = byte_off / 2;
                        let src_f32 = unsafe {
                            std::slice::from_raw_parts(
                                gguf.mmap_ptr.add(tr.offset) as *const f32,
                                n_elems,
                            )
                        };
                        for (i, &val) in src_f32.iter().enumerate() {
                            dst_u16[u16_off + i] = f32_to_f16_bits(val);
                        }
                        loop_f16_cursor += n_elems * 2;
                        byte_off
                    };
                    for k in 0..4 {
                        ctrl_down_f16[k] = copy_f16(ctrl_down[k], 2 * D * GATE_RANK);
                        ctrl_forget_f16[k] = copy_f16(ctrl_forget[k], GATE_RANK * D);
                        ctrl_gain_f16[k] = copy_f16(ctrl_gain[k], GATE_RANK * D);
                    }
                }
                Some(LoopWeights {
                    msg_query: tref(&gguf, &format!("{}.loop_msg_query.weight", p))?,
                    ctrl_down,
                    ctrl_forget,
                    ctrl_gain,
                    ctrl_down_f16,
                    ctrl_forget_f16,
                    ctrl_gain_f16,
                })
            } else {
                None
            };

            layers.push(LayerWeights {
                is_global,
                is_boundary,
                attn_res_query,
                in_norm,
                attn_q: tref(&gguf, &format!("{}.attn_q.weight", p))?,
                attn_k: tref(&gguf, &format!("{}.attn_k.weight", p))?,
                attn_v: tref(&gguf, &format!("{}.attn_v.weight", p))?,
                attn_r: tref(&gguf, &format!("{}.attn_rel.weight", p))?,
                attn_gate: tref(&gguf, &format!("{}.attn_gate.weight", p))?,
                attn_sink: tref(&gguf, &format!("{}.attn_sink_proj.weight", p))?,
                attn_o: tref(&gguf, &format!("{}.attn_output.weight", p))?,
                attn_q_clip: tref(&gguf, &format!("{}.attn_q_clip.weight", p))?,
                attn_rel_clip: tref(&gguf, &format!("{}.attn_rel_clip.weight", p))?,
                attn_rel_bias: tref(&gguf, &format!("{}.attn_rel_bias.weight", p))?,
                attn_k_conv: tref(&gguf, &format!("{}.attn_k_conv.weight", p))?,
                attn_v_conv: tref(&gguf, &format!("{}.attn_v_conv.weight", p))?,
                attn_k_conv_proj,
                attn_v_conv_proj,
                attn_post_conv: tref(&gguf, &format!("{}.attn_post_conv.weight", p))?,
                ffn_res_query: tref(&gguf, &format!("{}.ffn_res_query.weight", p))?,
                ffn_norm: tref(&gguf, &format!("{}.ffn_norm.weight", p))?,
                ffn_gate_inp: tref(&gguf, &format!("{}.ffn_gate_inp.weight", p))?,
                exp_probs_b: tref(&gguf, &format!("{}.exp_probs_b.bias", p))?,
                ffn_gate_up_exps: tref(&gguf, &format!("{}.ffn_gate_up_exps.weight", p))?,
                ffn_down_exps: tref(&gguf, &format!("{}.ffn_down_exps.weight", p))?,
                ffn_post_conv: tref(&gguf, &format!("{}.ffn_post_conv.weight", p))?,
                loop_w,
            });
        }

        // Allocate 48 visit caches (KV in F16, conv states in F32, plus per-prefix conv hist for spec rollback)
        let mut caches = Vec::with_capacity(N_VISITS);
        for v in 0..N_VISITS {
            let (l, _) = visit_map(v);
            let is_sliding = !layers[l].is_global;
            let cap = if is_sliding {
                SLIDING_KV_CAP
            } else {
                config.max_ctx
            };
            let kv_bytes = cap * KV_DIM * 2; // half
            caches.push(VisitCache {
                is_sliding,
                k_cache: device.new_shared_buffer(kv_bytes),
                v_cache: device.new_shared_buffer(kv_bytes),
                k_conv: device.new_shared_buffer(3 * KV_DIM * 4),
                v_conv: device.new_shared_buffer(3 * KV_DIM * 4),
                a_conv: device.new_shared_buffer(3 * D * 4),
                m_conv: device.new_shared_buffer(3 * D * 4),
                k_conv_hist: device.new_private_buffer(8 * 3 * KV_DIM * 4),
                v_conv_hist: device.new_private_buffer(8 * 3 * KV_DIM * 4),
                a_conv_hist: device.new_private_buffer(8 * 3 * D * 4),
                m_conv_hist: device.new_private_buffer(8 * 3 * D * 4),
            });
        }
        let taps_buf = device.new_shared_buffer(config.max_ctx * 4 * D * 2);

        let scratch = Scratch {
            h: device.new_private_buffer(D * 4),
            normed: device.new_private_buffer(D * 4),
            blocks: device.new_private_buffer(8 * D * 4),
            loop_in: device.new_private_buffer(D * 4),
            bank: device.new_private_buffer(4 * D * 4),
            bank_partial: device.new_private_buffer(D * 4),
            messages: device.new_private_buffer(4 * D * 4),
            attn_in: device.new_private_buffer(3 * D * 4),
            qkv_normed: device.new_private_buffer(3 * D * 4),
            gate_both: device.new_private_buffer(3 * 2 * D * 4),
            gate_st: device.new_private_buffer(3 * GATE_RANK * 4),
            gate_tmp: device.new_private_buffer(3 * D * 4),
            q: device.new_private_buffer(Q_DIM * 4),
            k: device.new_private_buffer(KV_DIM * 4),
            v: device.new_private_buffer(KV_DIM * 4),
            k_conved: device.new_private_buffer(KV_DIM * 4),
            v_conved: device.new_private_buffer(KV_DIM * 4),
            k_dyn: device.new_private_buffer(32 * 4),
            v_dyn: device.new_private_buffer(32 * 4),
            r: device.new_private_buffer(REL_DIM * 4),
            gate: device.new_private_buffer(Q_DIM * 4),
            sinks: device.new_private_buffer(N_HEADS * 4),
            attn_out: device.new_private_buffer(Q_DIM * 4),
            attn_partial_out: device.new_private_buffer(N_HEADS * 16 * HEAD_DIM * 4),
            attn_partial_ml: device.new_private_buffer(N_HEADS * 16 * 8),
            o_proj: device.new_private_buffer(D * 4),
            o_conved: device.new_private_buffer(D * 4),
            residual: device.new_private_buffer(D * 4),
            res_normed: device.new_private_buffer(D * 4),
            mlp_in: device.new_private_buffer(D * 4),
            mlp_normed: device.new_private_buffer(D * 4),
            router_logits: device.new_private_buffer(N_EXPERTS * 4),
            top_idx: device.new_private_buffer(TOP_K * 4),
            top_weights: device.new_private_buffer(TOP_K * 4),
            moe_act: device.new_private_buffer(TOP_K * INTER * 4),
            moe_out: device.new_private_buffer(D * 4),
            mlp_conved: device.new_private_buffer(D * 4),
            logits: device.new_shared_buffer(VOCAB_PADDED * 4),
            argmax_val: device.new_private_buffer(256 * 4),
            argmax_idx: device.new_private_buffer(256 * 4),
            out_token: device.new_shared_buffer(16),
        };

        let mb = MAX_PREFILL_BATCH;
        let prefill = PrefillScratch {
            token_ids: device.new_shared_buffer(mb * 4),
            h: device.new_private_buffer(mb * D * 4),
            normed: device.new_private_buffer(mb * D * 4),
            blocks: device.new_private_buffer(6 * mb * D * 4),
            loop_in: device.new_private_buffer(mb * D * 4),
            bank: device.new_private_buffer(3 * mb * D * 4),
            bank_partial: device.new_private_buffer(mb * D * 4),
            messages: device.new_private_buffer(4 * mb * D * 4),
            attn_in: device.new_private_buffer(3 * mb * D * 4),
            qkv_normed: device.new_private_buffer(3 * mb * D * 4),
            gate_both: device.new_private_buffer(mb * 2 * D * 4),
            gate_st: device.new_private_buffer(mb * GATE_RANK * 4),
            gate_tmp: device.new_private_buffer(mb * D * 4),
            q: device.new_private_buffer(mb * Q_DIM * 4),
            k: device.new_private_buffer(mb * KV_DIM * 4),
            v: device.new_private_buffer(mb * KV_DIM * 4),
            k_conved: device.new_private_buffer(mb * KV_DIM * 4),
            v_conved: device.new_private_buffer(mb * KV_DIM * 4),
            k_dyn: device.new_private_buffer(mb * 32 * 4),
            v_dyn: device.new_private_buffer(mb * 32 * 4),
            r: device.new_private_buffer(mb * REL_DIM * 4),
            gate: device.new_private_buffer(mb * Q_DIM * 4),
            sinks: device.new_private_buffer(mb * N_HEADS * 4),
            attn_out: device.new_private_buffer(mb * Q_DIM * 4),
            o_proj: device.new_private_buffer(mb * D * 4),
            o_conved: device.new_private_buffer(mb * D * 4),
            residual: device.new_private_buffer(mb * D * 4),
            res_normed: device.new_private_buffer(mb * D * 4),
            mlp_in: device.new_private_buffer(mb * D * 4),
            mlp_normed: device.new_private_buffer(mb * D * 4),
            router_logits: device.new_private_buffer(mb * N_EXPERTS * 4),
            top_idx: device.new_private_buffer(mb * TOP_K * 4),
            top_weights: device.new_private_buffer(mb * TOP_K * 4),
            moe_act: device.new_private_buffer(mb * TOP_K * INTER * 4),
            moe_out: device.new_private_buffer(mb * D * 4),
            mlp_conved: device.new_private_buffer(mb * D * 4),
            exp_counts: device.new_private_buffer(N_EXPERTS * 4),
            exp_offsets: device.new_private_buffer(N_EXPERTS * 4),
            sorted_tokens: device.new_private_buffer(mb * TOP_K * 4),
            sorted_kslots: device.new_private_buffer(mb * TOP_K * 4),
            sorted_weights: device.new_private_buffer(mb * TOP_K * 4),
            moe_partials: device.new_private_buffer(mb * TOP_K * D * 4),
            verify_logits: device.new_shared_buffer(8 * VOCAB_UNPADDED * 4),
            verify_tokens: device.new_shared_buffer(8 * 4),
            verify_part_o: device.new_private_buffer(8 * N_HEADS * 16 * HEAD_DIM * 4),
            verify_part_m: device.new_private_buffer(8 * N_HEADS * 16 * 4),
            verify_part_l: device.new_private_buffer(8 * N_HEADS * 16 * 4),
        };

        let mut eng = Self {
            device,
            config,
            _gguf: gguf,
            weights_buf,
            loop_f16_buf,
            taps_buf,
            token_embd_off: token_embd.offset,
            token_embd_norm_off: token_embd_norm.offset,
            output_weight_off: output_weight.offset,
            token_embd,
            token_embd_norm,
            output_res_query,
            output_norm,
            output_weight,
            layers,
            pipelines,
            caches,
            scratch,
            prefill,
            pos: 0,
            fanout: None,
        };
        eng.reset_cache();
        Ok(eng)
    }

    pub fn reset_cache(&mut self) {
        self.pos = 0;
        self.fanout = None;
        for c in &self.caches {
            c.k_conv.zero();
            c.v_conv.zero();
            c.a_conv.zero();
            c.m_conv.zero();
        }
    }

    #[inline]
    fn enc_q8_matvec(
        &self,
        enc: &ComputeEncoder,
        w: TensorRef,
        x: &Buffer,
        x_off: usize,
        y: &Buffer,
        y_off: usize,
        n: u32,
        k: u32,
    ) {
        if w.is_q4 {
            enc.set_pipeline(&self.pipelines.q4_0_matvec_v1);
        } else {
            enc.set_pipeline(&self.pipelines.q8_0_matvec);
        }
        enc.set_buffer(0, &self.weights_buf, w.offset);
        enc.set_buffer(1, x, x_off);
        enc.set_buffer(2, y, y_off);
        enc.set_bytes(3, &n);
        enc.set_bytes(4, &k);
        if w.is_q4 {
            enc.dispatch_threadgroups(((n + 7) / 8, 1, 1), (64, 1, 1));
        } else {
            match self.config.q8_kernel {
                Q8Kernel::Baseline => enc.dispatch_threadgroups(((n + 3) / 4, 1, 1), (128, 1, 1)),
                Q8Kernel::V1 => enc.dispatch_threadgroups(((n + 7) / 8, 1, 1), (64, 1, 1)),
            }
        }
    }

    #[inline]
    fn enc_f32_matvec(
        &self,
        enc: &ComputeEncoder,
        w: TensorRef,
        x: &Buffer,
        x_off: usize,
        y: &Buffer,
        y_off: usize,
        n: u32,
        k: u32,
    ) {
        enc.set_pipeline(&self.pipelines.f32_matvec);
        enc.set_buffer(0, &self.weights_buf, w.offset);
        enc.set_buffer(1, x, x_off);
        enc.set_buffer(2, y, y_off);
        enc.set_bytes(3, &n);
        enc.set_bytes(4, &k);
        enc.dispatch_threadgroups(((n + 3) / 4, 1, 1), (128, 1, 1));
    }

    #[inline]
    fn enc_rms_norm(
        &self,
        enc: &ComputeEncoder,
        x: &Buffer,
        x_off: usize,
        w: Option<TensorRef>,
        out: &Buffer,
        out_off: usize,
    ) {
        let dim = D as u32;
        let eps = EPS;
        let has_w: u32 = if w.is_some() { 1 } else { 0 };
        enc.set_pipeline(&self.pipelines.rms_norm);
        enc.set_buffer(0, x, x_off);
        enc.set_buffer(1, &self.weights_buf, w.map(|t| t.offset).unwrap_or(0));
        enc.set_buffer(2, out, out_off);
        enc.set_bytes(3, &dim);
        enc.set_bytes(4, &eps);
        enc.set_bytes(5, &has_w);
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
    }

    #[inline]
    fn enc_depth_attn(
        &self,
        enc: &ComputeEncoder,
        stack: &Buffer,
        live: &Buffer,
        query: TensorRef,
        out: &Buffer,
        n_stack: u32,
        n_queries: u32,
    ) {
        let dim = D as u32;
        enc.set_pipeline(&self.pipelines.depth_attention);
        enc.set_buffer(0, stack, 0);
        enc.set_buffer(1, live, 0);
        enc.set_buffer(2, &self.weights_buf, query.offset);
        enc.set_buffer(3, out, 0);
        enc.set_bytes(4, &n_stack);
        enc.set_bytes(5, &dim);
        enc.dispatch_threadgroups((n_queries, 1, 1), (256, 1, 1));
    }

    #[inline]
    fn enc_message_gate(
        &self,
        enc: &ComputeEncoder,
        lw: &LoopWeights,
        idx: usize,
        h_buf: &Buffer,
        h_off: usize,
        msg_off: usize,
        out_buf: &Buffer,
        out_off: usize,
    ) {
        let dim = D as u32;
        let eps = EPS;
        // 1. Prepare concat(plainNorm(h), plainNorm(msg)) -> gate_both [2*D]
        enc.set_pipeline(&self.pipelines.loop_gate_prepare_both);
        enc.set_buffer(0, h_buf, h_off);
        enc.set_buffer(1, &self.scratch.messages, msg_off);
        enc.set_buffer(2, &self.scratch.gate_both, 0);
        enc.set_bytes(3, &dim);
        enc.set_bytes(4, &eps);
        enc.dispatch_threadgroups((2, 1, 1), (256, 1, 1));

        // 2. st = down @ gate_both -> [64]
        if self.config.loop_f16 {
            let n = GATE_RANK as u32;
            let k = (2 * D) as u32;
            enc.set_pipeline(&self.pipelines.f16_matvec);
            enc.set_buffer(0, &self.loop_f16_buf, lw.ctrl_down_f16[idx]);
            enc.set_buffer(1, &self.scratch.gate_both, 0);
            enc.set_buffer(2, &self.scratch.gate_st, 0);
            enc.set_bytes(3, &n);
            enc.set_bytes(4, &k);
            enc.dispatch_threadgroups(((n + 3) / 4, 1, 1), (128, 1, 1));
        } else {
            self.enc_f32_matvec(
                enc,
                lw.ctrl_down[idx],
                &self.scratch.gate_both,
                0,
                &self.scratch.gate_st,
                0,
                GATE_RANK as u32,
                (2 * D) as u32,
            );
        }

        // 3. out = (1 - tanh(forget @ st)) * h + tanh(gain @ st) * msg
        if self.config.fused_small {
            if self.config.loop_f16 {
                enc.set_pipeline(&self.pipelines.loop_gate_apply_v2_f16);
                enc.set_buffer(0, h_buf, h_off);
                enc.set_buffer(1, &self.scratch.messages, msg_off);
                enc.set_buffer(2, &self.scratch.gate_st, 0);
                enc.set_buffer(3, &self.loop_f16_buf, lw.ctrl_forget_f16[idx]);
                enc.set_buffer(4, &self.loop_f16_buf, lw.ctrl_gain_f16[idx]);
                enc.set_buffer(5, out_buf, out_off);
                enc.set_bytes(6, &dim);
                enc.dispatch_threadgroups(((dim + 255) / 256, 1, 1), (256, 1, 1));
            } else {
                enc.set_pipeline(&self.pipelines.loop_gate_apply_v2);
                enc.set_buffer(0, h_buf, h_off);
                enc.set_buffer(1, &self.scratch.messages, msg_off);
                enc.set_buffer(2, &self.scratch.gate_st, 0);
                enc.set_buffer(3, &self.weights_buf, lw.ctrl_forget[idx].offset);
                enc.set_buffer(4, &self.weights_buf, lw.ctrl_gain[idx].offset);
                enc.set_buffer(5, out_buf, out_off);
                enc.set_bytes(6, &dim);
                enc.dispatch_threadgroups(((dim + 255) / 256, 1, 1), (256, 1, 1));
            }
        } else {
            let rank = GATE_RANK as u32;
            enc.set_pipeline(&self.pipelines.loop_gate_apply);
            enc.set_buffer(0, h_buf, h_off);
            enc.set_buffer(1, &self.scratch.messages, msg_off);
            enc.set_buffer(2, &self.scratch.gate_st, 0);
            enc.set_buffer(3, &self.weights_buf, lw.ctrl_forget[idx].offset);
            enc.set_buffer(4, &self.weights_buf, lw.ctrl_gain[idx].offset);
            enc.set_buffer(5, out_buf, out_off);
            enc.set_bytes(6, &dim);
            enc.set_bytes(7, &rank);
            enc.dispatch_threads((dim, 1, 1), (256, 1, 1));
        }
    }

    #[inline]
    fn enc_vec_copy(
        &self,
        enc: &ComputeEncoder,
        src: &Buffer,
        src_off: usize,
        dst: &Buffer,
        dst_off: usize,
        n: u32,
    ) {
        enc.set_pipeline(&self.pipelines.vec_copy);
        enc.set_buffer(0, src, src_off);
        enc.set_buffer(1, dst, dst_off);
        enc.set_bytes(2, &n);
        enc.dispatch_threads((n, 1, 1), (256, 1, 1));
    }

    #[inline]
    fn enc_vec_add(&self, enc: &ComputeEncoder, a: &Buffer, b: &Buffer, out: &Buffer, n: u32) {
        enc.set_pipeline(&self.pipelines.vec_add);
        enc.set_buffer(0, a, 0);
        enc.set_buffer(1, b, 0);
        enc.set_buffer(2, out, 0);
        enc.set_bytes(3, &n);
        enc.dispatch_threads((n, 1, 1), (256, 1, 1));
    }

    /// Profile a single decode step by splitting into timed command buffers per stage.
    pub fn profile_token(&mut self, token_id: u32) {
        let pos = self.pos as u32;
        let mut t_embed = 0.0;
        let mut t_attn_res = 0.0;
        let mut t_loop_gate = 0.0;
        let mut t_qkv_proj = 0.0;
        let mut t_conv_clip = 0.0;
        let mut t_attn = 0.0;
        let mut t_o_proj = 0.0;
        let mut t_mlp_prep = 0.0;
        let mut t_moe_gu = 0.0;
        let mut t_moe_down = 0.0;
        let mut t_lm_head = 0.0;

        macro_rules! timed {
            ($acc:ident, $body:expr) => {{
                let cb = self.device.command_buffer();
                let enc = cb.compute_encoder();
                $body(&enc);
                enc.end();
                $acc += cb.commit_and_wait();
            }};
        }

        timed!(t_embed, |enc: &ComputeEncoder| {
            let dim = D as u32;
            let eps = EPS;
            enc.set_pipeline(&self.pipelines.embed_q8_0_norm);
            enc.set_buffer(0, &self.weights_buf, self.token_embd.offset);
            enc.set_buffer(1, &self.weights_buf, self.token_embd_norm.offset);
            enc.set_buffer(2, &self.scratch.h, 0);
            enc.set_bytes(3, &token_id);
            enc.set_bytes(4, &dim);
            enc.set_bytes(5, &eps);
            enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
        });

        let mut n_blocks: usize = 0;
        let mut loop_n_blocks: usize = 0;
        let mut n_bank: usize = 0;

        for v in 0..N_VISITS {
            let (l, pass) = visit_map(v);
            let layer = &self.layers[l];
            let cache = &self.caches[v];
            let messaged = pass > 0;
            let qkv_distinct = layer.is_global || messaged;

            timed!(t_attn_res, |enc: &ComputeEncoder| {
                if l == LOOP_START {
                    if pass == 0 {
                        self.enc_vec_copy(
                            enc,
                            &self.scratch.h,
                            0,
                            &self.scratch.loop_in,
                            0,
                            D as u32,
                        );
                        loop_n_blocks = n_blocks;
                    } else {
                        n_bank = n_blocks - (loop_n_blocks + 1);
                        for bi in 0..n_bank {
                            self.enc_vec_copy(
                                enc,
                                &self.scratch.blocks,
                                (loop_n_blocks + 1 + bi) * D * 4,
                                &self.scratch.bank,
                                bi * D * 4,
                                D as u32,
                            );
                        }
                        self.enc_rms_norm(
                            enc,
                            &self.scratch.h,
                            0,
                            None,
                            &self.scratch.bank_partial,
                            0,
                        );
                        self.enc_vec_copy(
                            enc,
                            &self.scratch.loop_in,
                            0,
                            &self.scratch.h,
                            0,
                            D as u32,
                        );
                        n_blocks = loop_n_blocks;
                    }
                }
                self.enc_rms_norm(enc, &self.scratch.h, 0, None, &self.scratch.normed, 0);
                if messaged {
                    let lw = layer.loop_w.as_ref().unwrap();
                    self.enc_depth_attn(
                        enc,
                        &self.scratch.bank,
                        &self.scratch.bank_partial,
                        lw.msg_query,
                        &self.scratch.messages,
                        n_bank as u32,
                        4,
                    );
                }
                if let Some(aq) = layer.attn_res_query {
                    let nq = if layer.is_global { 3 } else { 1 };
                    self.enc_depth_attn(
                        enc,
                        &self.scratch.blocks,
                        &self.scratch.normed,
                        aq,
                        &self.scratch.attn_in,
                        n_blocks as u32,
                        nq,
                    );
                } else {
                    self.enc_vec_copy(enc, &self.scratch.h, 0, &self.scratch.attn_in, 0, D as u32);
                }
            });

            timed!(t_loop_gate, |enc: &ComputeEncoder| {
                if !qkv_distinct {
                    self.enc_rms_norm(
                        enc,
                        &self.scratch.attn_in,
                        0,
                        Some(layer.in_norm[0]),
                        &self.scratch.qkv_normed,
                        0,
                    );
                } else {
                    for i in 0..3 {
                        let src_off = if layer.is_global { i * D * 4 } else { 0 };
                        if messaged {
                            let lw = layer.loop_w.as_ref().unwrap();
                            self.enc_message_gate(
                                enc,
                                lw,
                                i,
                                &self.scratch.attn_in,
                                src_off,
                                i * D * 4,
                                &self.scratch.gate_tmp,
                                0,
                            );
                            self.enc_rms_norm(
                                enc,
                                &self.scratch.gate_tmp,
                                0,
                                Some(layer.in_norm[i]),
                                &self.scratch.qkv_normed,
                                i * D * 4,
                            );
                        } else {
                            self.enc_rms_norm(
                                enc,
                                &self.scratch.attn_in,
                                src_off,
                                Some(layer.in_norm[i]),
                                &self.scratch.qkv_normed,
                                i * D * 4,
                            );
                        }
                    }
                }
            });

            let q_in_off = 0usize;
            let k_in_off = if qkv_distinct { D * 4 } else { 0 };
            let v_in_off = if qkv_distinct { 2 * D * 4 } else { 0 };

            timed!(t_qkv_proj, |enc: &ComputeEncoder| {
                self.enc_q8_matvec(
                    enc,
                    layer.attn_q,
                    &self.scratch.qkv_normed,
                    q_in_off,
                    &self.scratch.q,
                    0,
                    Q_DIM as u32,
                    D as u32,
                );
                self.enc_q8_matvec(
                    enc,
                    layer.attn_k,
                    &self.scratch.qkv_normed,
                    k_in_off,
                    &self.scratch.k,
                    0,
                    KV_DIM as u32,
                    D as u32,
                );
                self.enc_q8_matvec(
                    enc,
                    layer.attn_v,
                    &self.scratch.qkv_normed,
                    v_in_off,
                    &self.scratch.v,
                    0,
                    KV_DIM as u32,
                    D as u32,
                );
                self.enc_q8_matvec(
                    enc,
                    layer.attn_r,
                    &self.scratch.qkv_normed,
                    q_in_off,
                    &self.scratch.r,
                    0,
                    REL_DIM as u32,
                    D as u32,
                );
                self.enc_q8_matvec(
                    enc,
                    layer.attn_gate,
                    &self.scratch.qkv_normed,
                    q_in_off,
                    &self.scratch.gate,
                    0,
                    Q_DIM as u32,
                    D as u32,
                );
                self.enc_q8_matvec(
                    enc,
                    layer.attn_sink,
                    &self.scratch.qkv_normed,
                    q_in_off,
                    &self.scratch.sinks,
                    0,
                    N_HEADS as u32,
                    D as u32,
                );
            });

            timed!(t_conv_clip, |enc: &ComputeEncoder| {
                if !layer.is_global {
                    let c = KV_DIM as u32;
                    enc.set_pipeline(&self.pipelines.short_conv_static);
                    enc.set_buffer(0, &self.scratch.k, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.attn_k_conv.offset);
                    enc.set_buffer(2, &cache.k_conv, 0);
                    enc.set_buffer(3, &self.scratch.k_conved, 0);
                    enc.set_bytes(4, &c);
                    enc.dispatch_threads((c, 1, 1), (256, 1, 1));
                    enc.set_buffer(0, &self.scratch.v, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.attn_v_conv.offset);
                    enc.set_buffer(2, &cache.v_conv, 0);
                    enc.set_buffer(3, &self.scratch.v_conved, 0);
                    enc.set_bytes(4, &c);
                    enc.dispatch_threads((c, 1, 1), (256, 1, 1));
                } else {
                    self.enc_q8_matvec(
                        enc,
                        layer.attn_k_conv_proj.unwrap(),
                        &self.scratch.qkv_normed,
                        k_in_off,
                        &self.scratch.k_dyn,
                        0,
                        32,
                        D as u32,
                    );
                    self.enc_q8_matvec(
                        enc,
                        layer.attn_v_conv_proj.unwrap(),
                        &self.scratch.qkv_normed,
                        v_in_off,
                        &self.scratch.v_dyn,
                        0,
                        32,
                        D as u32,
                    );
                    let c = KV_DIM as u32;
                    let hd = HEAD_DIM as u32;
                    enc.set_pipeline(&self.pipelines.short_conv_dynamic);
                    enc.set_buffer(0, &self.scratch.k, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.attn_k_conv.offset);
                    enc.set_buffer(2, &self.scratch.k_dyn, 0);
                    enc.set_buffer(3, &cache.k_conv, 0);
                    enc.set_buffer(4, &self.scratch.k_conved, 0);
                    enc.set_bytes(5, &c);
                    enc.set_bytes(6, &hd);
                    enc.dispatch_threads((c, 1, 1), (256, 1, 1));
                    enc.set_buffer(0, &self.scratch.v, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.attn_v_conv.offset);
                    enc.set_buffer(2, &self.scratch.v_dyn, 0);
                    enc.set_buffer(3, &cache.v_conv, 0);
                    enc.set_buffer(4, &self.scratch.v_conved, 0);
                    enc.set_bytes(5, &c);
                    enc.set_bytes(6, &hd);
                    enc.dispatch_threads((c, 1, 1), (256, 1, 1));
                }
                let tau: f32 = if layer.is_global {
                    1.0 + LOG_ALPHA * (((pos + 1) as f32 / LOG_FLOOR).max(1.0)).ln()
                } else {
                    1.0
                };
                let hd = HEAD_DIM as u32;
                let th = QK_CLIP;
                let hs: u32 = 1;
                let no_s: u32 = 0;
                let one: f32 = 1.0;
                let dr = D_REL as u32;
                let rth = REL_CLIP;
                enc.set_pipeline(&self.pipelines.l2_clip_heads);
                enc.set_buffer(0, &self.scratch.q, 0);
                enc.set_buffer(1, &self.weights_buf, layer.attn_q_clip.offset);
                enc.set_bytes(2, &hd);
                enc.set_bytes(3, &th);
                enc.set_bytes(4, &tau);
                enc.set_bytes(5, &hs);
                enc.dispatch_threadgroups((N_HEADS as u32, 1, 1), (128, 1, 1));
                enc.set_buffer(0, &self.scratch.k_conved, 0);
                enc.set_buffer(1, &self.weights_buf, 0);
                enc.set_bytes(2, &hd);
                enc.set_bytes(3, &th);
                enc.set_bytes(4, &one);
                enc.set_bytes(5, &no_s);
                enc.dispatch_threadgroups((N_KV_HEADS as u32, 1, 1), (128, 1, 1));
                enc.set_buffer(0, &self.scratch.r, 0);
                enc.set_buffer(1, &self.weights_buf, layer.attn_rel_clip.offset);
                enc.set_bytes(2, &dr);
                enc.set_bytes(3, &rth);
                enc.set_bytes(4, &tau);
                enc.set_bytes(5, &hs);
                enc.dispatch_threadgroups((N_HEADS as u32, 1, 1), (32, 1, 1));
                let slot: u32 = if cache.is_sliding {
                    pos % (SLIDING_KV_CAP as u32)
                } else {
                    pos
                };
                let nkv = N_KV_HEADS as u32;
                let eps = EPS;
                enc.set_pipeline(&self.pipelines.vnorm_and_kv_append);
                enc.set_buffer(0, &self.scratch.k_conved, 0);
                enc.set_buffer(1, &self.scratch.v_conved, 0);
                enc.set_buffer(2, &cache.k_cache, 0);
                enc.set_buffer(3, &cache.v_cache, 0);
                enc.set_bytes(4, &slot);
                enc.set_bytes(5, &nkv);
                enc.set_bytes(6, &hd);
                enc.set_bytes(7, &eps);
                enc.dispatch_threadgroups((nkv, 1, 1), (128, 1, 1));
            });

            timed!(t_attn, |enc: &ComputeEncoder| {
                let is_sl: u32 = if cache.is_sliding { 1 } else { 0 };
                let win = SLIDING_WINDOW as u32;
                let rext = REL_EXTENT as u32;
                enc.set_pipeline(&self.pipelines.inkling2_attn_decode);
                enc.set_buffer(0, &self.scratch.q, 0);
                enc.set_buffer(1, &cache.k_cache, 0);
                enc.set_buffer(2, &cache.v_cache, 0);
                enc.set_buffer(3, &self.scratch.r, 0);
                enc.set_buffer(4, &self.weights_buf, layer.attn_rel_bias.offset);
                enc.set_buffer(5, &self.scratch.sinks, 0);
                enc.set_buffer(6, &self.scratch.gate, 0);
                enc.set_buffer(7, &self.scratch.attn_out, 0);
                enc.set_bytes(8, &pos);
                enc.set_bytes(9, &is_sl);
                enc.set_bytes(10, &win);
                enc.set_bytes(11, &rext);
                let tg = if self.config.attn_v2 { 32 } else { 128 };
                enc.dispatch_threadgroups((N_HEADS as u32, 1, 1), (tg, 1, 1));
            });

            timed!(t_o_proj, |enc: &ComputeEncoder| {
                self.enc_q8_matvec(
                    enc,
                    layer.attn_o,
                    &self.scratch.attn_out,
                    0,
                    &self.scratch.o_proj,
                    0,
                    D as u32,
                    Q_DIM as u32,
                );
                let c = D as u32;
                enc.set_pipeline(&self.pipelines.short_conv_static);
                enc.set_buffer(0, &self.scratch.o_proj, 0);
                enc.set_buffer(1, &self.weights_buf, layer.attn_post_conv.offset);
                enc.set_buffer(2, &cache.a_conv, 0);
                enc.set_buffer(3, &self.scratch.o_conved, 0);
                enc.set_bytes(4, &c);
                enc.dispatch_threads((c, 1, 1), (256, 1, 1));
                if layer.is_boundary {
                    self.enc_vec_copy(
                        enc,
                        &self.scratch.normed,
                        0,
                        &self.scratch.blocks,
                        n_blocks * D * 4,
                        D as u32,
                    );
                    n_blocks += 1;
                    self.enc_vec_copy(
                        enc,
                        &self.scratch.o_conved,
                        0,
                        &self.scratch.residual,
                        0,
                        D as u32,
                    );
                } else {
                    self.enc_vec_add(
                        enc,
                        &self.scratch.h,
                        &self.scratch.o_conved,
                        &self.scratch.residual,
                        D as u32,
                    );
                }
            });

            timed!(t_mlp_prep, |enc: &ComputeEncoder| {
                self.enc_rms_norm(
                    enc,
                    &self.scratch.residual,
                    0,
                    None,
                    &self.scratch.res_normed,
                    0,
                );
                self.enc_depth_attn(
                    enc,
                    &self.scratch.blocks,
                    &self.scratch.res_normed,
                    layer.ffn_res_query,
                    &self.scratch.mlp_in,
                    n_blocks as u32,
                    1,
                );
                if messaged {
                    let lw = layer.loop_w.as_ref().unwrap();
                    self.enc_message_gate(
                        enc,
                        lw,
                        3,
                        &self.scratch.mlp_in,
                        0,
                        3 * D * 4,
                        &self.scratch.gate_tmp,
                        0,
                    );
                    self.enc_rms_norm(
                        enc,
                        &self.scratch.gate_tmp,
                        0,
                        Some(layer.ffn_norm),
                        &self.scratch.mlp_normed,
                        0,
                    );
                } else {
                    self.enc_rms_norm(
                        enc,
                        &self.scratch.mlp_in,
                        0,
                        Some(layer.ffn_norm),
                        &self.scratch.mlp_normed,
                        0,
                    );
                }
                self.enc_f32_matvec(
                    enc,
                    layer.ffn_gate_inp,
                    &self.scratch.mlp_normed,
                    0,
                    &self.scratch.router_logits,
                    0,
                    N_EXPERTS as u32,
                    D as u32,
                );
                let rs = ROUTE_SCALE;
                enc.set_pipeline(&self.pipelines.moe_route_top8);
                enc.set_buffer(0, &self.scratch.router_logits, 0);
                enc.set_buffer(1, &self.weights_buf, layer.exp_probs_b.offset);
                enc.set_buffer(2, &self.scratch.top_idx, 0);
                enc.set_buffer(3, &self.scratch.top_weights, 0);
                enc.set_bytes(4, &rs);
                enc.dispatch_threadgroups((1, 1, 1), (128, 1, 1));
            });

            timed!(t_moe_gu, |enc: &ComputeEncoder| {
                let inter = INTER as u32;
                let k = D as u32;
                let gc = GATE_CAP;
                let uc = UP_CAP;
                if layer.ffn_gate_up_exps.is_iq4nl {
                    enc.set_pipeline(&self.pipelines.moe_gate_up_situ_iq4_nl);
                } else if layer.ffn_gate_up_exps.is_q4 {
                    enc.set_pipeline(&self.pipelines.moe_gate_up_situ_q4_0);
                } else {
                    enc.set_pipeline(&self.pipelines.moe_gate_up_situ);
                }
                enc.set_buffer(0, &self.weights_buf, layer.ffn_gate_up_exps.offset);
                enc.set_buffer(1, &self.scratch.mlp_normed, 0);
                enc.set_buffer(2, &self.scratch.top_idx, 0);
                enc.set_buffer(3, &self.scratch.moe_act, 0);
                enc.set_bytes(4, &inter);
                enc.set_bytes(5, &k);
                enc.set_bytes(6, &gc);
                enc.set_bytes(7, &uc);
                if layer.ffn_gate_up_exps.is_q4 || layer.ffn_gate_up_exps.is_iq4nl {
                    enc.dispatch_threadgroups(((inter + 3) / 4, TOP_K as u32, 1), (64, 1, 1));
                } else {
                    match self.config.q8_kernel {
                        Q8Kernel::Baseline => enc
                            .dispatch_threadgroups(((inter + 3) / 4, TOP_K as u32, 1), (128, 1, 1)),
                        Q8Kernel::V1 => enc
                            .dispatch_threadgroups(((inter + 3) / 4, TOP_K as u32, 1), (64, 1, 1)),
                    }
                }
            });

            timed!(t_moe_down, |enc: &ComputeEncoder| {
                let d = D as u32;
                let inter = INTER as u32;
                if layer.ffn_down_exps.is_iq4nl {
                    enc.set_pipeline(&self.pipelines.moe_down_combine_iq4_nl);
                } else if layer.ffn_down_exps.is_q4 {
                    enc.set_pipeline(&self.pipelines.moe_down_combine_q4_0);
                } else {
                    enc.set_pipeline(&self.pipelines.moe_down_combine);
                }
                enc.set_buffer(0, &self.weights_buf, layer.ffn_down_exps.offset);
                enc.set_buffer(1, &self.scratch.moe_act, 0);
                enc.set_buffer(2, &self.scratch.top_idx, 0);
                enc.set_buffer(3, &self.scratch.top_weights, 0);
                enc.set_buffer(4, &self.scratch.moe_out, 0);
                enc.set_bytes(5, &d);
                enc.set_bytes(6, &inter);
                if layer.ffn_down_exps.is_q4 || layer.ffn_down_exps.is_iq4nl {
                    enc.dispatch_threadgroups(((d + 7) / 8, 1, 1), (64, 1, 1));
                } else {
                    match self.config.q8_kernel {
                        Q8Kernel::Baseline => {
                            enc.dispatch_threadgroups(((d + 3) / 4, 1, 1), (128, 1, 1))
                        }
                        Q8Kernel::V1 => enc.dispatch_threadgroups(((d + 7) / 8, 1, 1), (64, 1, 1)),
                    }
                }
                let c = D as u32;
                enc.set_pipeline(&self.pipelines.short_conv_static);
                enc.set_buffer(0, &self.scratch.moe_out, 0);
                enc.set_buffer(1, &self.weights_buf, layer.ffn_post_conv.offset);
                enc.set_buffer(2, &cache.m_conv, 0);
                enc.set_buffer(3, &self.scratch.mlp_conved, 0);
                enc.set_bytes(4, &c);
                enc.dispatch_threads((c, 1, 1), (256, 1, 1));
                self.enc_vec_add(
                    enc,
                    &self.scratch.residual,
                    &self.scratch.mlp_conved,
                    &self.scratch.h,
                    D as u32,
                );
            });
        }

        timed!(t_lm_head, |enc: &ComputeEncoder| {
            self.enc_rms_norm(enc, &self.scratch.h, 0, None, &self.scratch.normed, 0);
            self.enc_depth_attn(
                enc,
                &self.scratch.blocks,
                &self.scratch.normed,
                self.output_res_query,
                &self.scratch.mlp_in,
                n_blocks as u32,
                1,
            );
            self.enc_rms_norm(
                enc,
                &self.scratch.mlp_in,
                0,
                Some(self.output_norm),
                &self.scratch.mlp_normed,
                0,
            );
            self.enc_q8_matvec(
                enc,
                self.output_weight,
                &self.scratch.mlp_normed,
                0,
                &self.scratch.logits,
                0,
                VOCAB_UNPADDED as u32,
                D as u32,
            );
            let n_vocab = VOCAB_UNPADDED as u32;
            let cap: f32 = 30.0;
            enc.set_pipeline(&self.pipelines.logit_softcap);
            enc.set_buffer(0, &self.scratch.logits, 0);
            enc.set_bytes(1, &n_vocab);
            enc.set_bytes(2, &cap);
            enc.dispatch_threads(((n_vocab + 3) / 4, 1, 1), (256, 1, 1));

            enc.set_pipeline(&self.pipelines.argmax_stage1);
            enc.set_buffer(0, &self.scratch.logits, 0);
            enc.set_buffer(1, &self.scratch.argmax_val, 0);
            enc.set_buffer(2, &self.scratch.argmax_idx, 0);
            enc.set_bytes(3, &n_vocab);
            enc.dispatch_threadgroups((256, 1, 1), (256, 1, 1));
            let cnt = 256u32;
            enc.set_pipeline(&self.pipelines.argmax_stage2);
            enc.set_buffer(0, &self.scratch.argmax_val, 0);
            enc.set_buffer(1, &self.scratch.argmax_idx, 0);
            enc.set_buffer(2, &self.scratch.out_token, 0);
            enc.set_bytes(3, &cnt);
            enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
        });

        self.pos += 1;
        let tot = t_embed
            + t_attn_res
            + t_loop_gate
            + t_qkv_proj
            + t_conv_clip
            + t_attn
            + t_o_proj
            + t_mlp_prep
            + t_moe_gu
            + t_moe_down
            + t_lm_head;
        eprintln!("=== Stage Profile (pos={}, 48 visits) ===", pos);
        eprintln!(
            "  embed:       {:6.2} ms ({:4.1}%)",
            t_embed,
            100.0 * t_embed / tot
        );
        eprintln!(
            "  attn_res:    {:6.2} ms ({:4.1}%)",
            t_attn_res,
            100.0 * t_attn_res / tot
        );
        eprintln!(
            "  loop_gate:   {:6.2} ms ({:4.1}%)",
            t_loop_gate,
            100.0 * t_loop_gate / tot
        );
        eprintln!(
            "  qkv_proj:    {:6.2} ms ({:4.1}%)",
            t_qkv_proj,
            100.0 * t_qkv_proj / tot
        );
        eprintln!(
            "  conv+clip:   {:6.2} ms ({:4.1}%)",
            t_conv_clip,
            100.0 * t_conv_clip / tot
        );
        eprintln!(
            "  attention:   {:6.2} ms ({:4.1}%)",
            t_attn,
            100.0 * t_attn / tot
        );
        eprintln!(
            "  o_proj+conv: {:6.2} ms ({:4.1}%)",
            t_o_proj,
            100.0 * t_o_proj / tot
        );
        eprintln!(
            "  mlp_prep:    {:6.2} ms ({:4.1}%)",
            t_mlp_prep,
            100.0 * t_mlp_prep / tot
        );
        eprintln!(
            "  moe_gu:      {:6.2} ms ({:4.1}%)",
            t_moe_gu,
            100.0 * t_moe_gu / tot
        );
        eprintln!(
            "  moe_down:    {:6.2} ms ({:4.1}%)",
            t_moe_down,
            100.0 * t_moe_down / tot
        );
        eprintln!(
            "  lm_head:     {:6.2} ms ({:4.1}%)",
            t_lm_head,
            100.0 * t_lm_head / tot
        );
        eprintln!("  SUM:         {:6.2} ms", tot);
    }

    /// Encode one token forward pass into a single Metal command buffer.
    /// If `compute_logits` is true, runs LM head + GPU argmax and returns Some(next_token).
    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> (Option<u32>, f64) {
        assert!(
            self.pos < self.config.max_ctx,
            "Context length {} exceeded max_ctx {}",
            self.pos,
            self.config.max_ctx
        );
        let pos = self.pos as u32;
        let cb = self.device.command_buffer();
        let enc = cb.compute_encoder();

        // 1. Embedding + embed_norm -> scratch.h
        {
            let dim = D as u32;
            let eps = EPS;
            enc.set_pipeline(&self.pipelines.embed_q8_0_norm);
            enc.set_buffer(0, &self.weights_buf, self.token_embd.offset);
            enc.set_buffer(1, &self.weights_buf, self.token_embd_norm.offset);
            enc.set_buffer(2, &self.scratch.h, 0);
            enc.set_bytes(3, &token_id);
            enc.set_bytes(4, &dim);
            enc.set_bytes(5, &eps);
            enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
        }

        let mut n_blocks: usize = 0;
        let mut loop_n_blocks: usize = 0;
        let mut n_bank: usize = 0;

        for v in 0..N_VISITS {
            let (l, pass) = visit_map(v);
            let layer = &self.layers[l];
            let cache = &self.caches[v];

            // Loop pass bookkeeping
            if l == LOOP_START {
                if pass == 0 {
                    // Save loop_in = h, loop_n_blocks = n_blocks
                    self.enc_vec_copy(&enc, &self.scratch.h, 0, &self.scratch.loop_in, 0, D as u32);
                    loop_n_blocks = n_blocks;
                } else {
                    // bank = blocks[loop_n_blocks + 1 .. n_blocks]
                    n_bank = n_blocks - (loop_n_blocks + 1);
                    for bi in 0..n_bank {
                        self.enc_vec_copy(
                            &enc,
                            &self.scratch.blocks,
                            (loop_n_blocks + 1 + bi) * D * 4,
                            &self.scratch.bank,
                            bi * D * 4,
                            D as u32,
                        );
                    }
                    // bank_partial = plainNorm(h)
                    self.enc_rms_norm(
                        &enc,
                        &self.scratch.h,
                        0,
                        None,
                        &self.scratch.bank_partial,
                        0,
                    );
                    // Restore h = loop_in, n_blocks = loop_n_blocks
                    self.enc_vec_copy(&enc, &self.scratch.loop_in, 0, &self.scratch.h, 0, D as u32);
                    n_blocks = loop_n_blocks;
                }
            }

            // Record DSpark target taps at visits 5, 23, 41
            match v {
                5 => self.enc_save_tap(&enc, &self.scratch.h, pos, 0, 1),
                23 => self.enc_save_tap(&enc, &self.scratch.h, pos, 1, 1),
                41 => self.enc_save_tap(&enc, &self.scratch.h, pos, 2, 1),
                _ => {}
            }

            // Compute loop messages if pass > 0
            let messaged = pass > 0;
            if messaged {
                let lw = layer.loop_w.as_ref().unwrap();
                self.enc_depth_attn(
                    &enc,
                    &self.scratch.bank,
                    &self.scratch.bank_partial,
                    lw.msg_query,
                    &self.scratch.messages,
                    n_bank as u32,
                    4,
                );
            }

            // Attention input via depth_attention (+ fused plainNorm(h) and optional in_norm!)
            let qkv_distinct = layer.is_global || messaged;
            let mut fused_attn_in_norm = false;
            if self.config.fused_small && layer.attn_res_query.is_some() {
                let aq = layer.attn_res_query.unwrap();
                let nq: u32 = if layer.is_global { 3 } else { 1 };
                let save_live: u32 = if layer.is_boundary { 1 } else { 0 };
                let do_post: u32 = if !qkv_distinct { 1 } else { 0 };
                let dim = D as u32;
                let eps = EPS;
                let ns = n_blocks as u32;
                enc.set_pipeline(&self.pipelines.rms_depth_attn_rms_fused);
                enc.set_buffer(0, &self.scratch.h, 0);
                enc.set_buffer(1, &self.scratch.blocks, 0);
                enc.set_buffer(2, &self.weights_buf, aq.offset);
                enc.set_buffer(3, &self.weights_buf, layer.in_norm[0].offset);
                enc.set_buffer(4, &self.scratch.normed, 0);
                enc.set_buffer(5, &self.scratch.attn_in, 0);
                enc.set_buffer(6, &self.scratch.qkv_normed, 0);
                enc.set_bytes(7, &ns);
                enc.set_bytes(8, &dim);
                enc.set_bytes(9, &eps);
                enc.set_bytes(10, &save_live);
                enc.set_bytes(11, &do_post);
                enc.dispatch_threadgroups((nq, 1, 1), (256, 1, 1));
                if do_post == 1 {
                    fused_attn_in_norm = true;
                }
            } else {
                // Compute normed = plainNorm(h)
                self.enc_rms_norm(&enc, &self.scratch.h, 0, None, &self.scratch.normed, 0);
                if let Some(aq) = layer.attn_res_query {
                    let nq = if layer.is_global { 3 } else { 1 };
                    self.enc_depth_attn(
                        &enc,
                        &self.scratch.blocks,
                        &self.scratch.normed,
                        aq,
                        &self.scratch.attn_in,
                        n_blocks as u32,
                        nq,
                    );
                } else {
                    // Layer 0: attn_in[0] = h
                    self.enc_vec_copy(&enc, &self.scratch.h, 0, &self.scratch.attn_in, 0, D as u32);
                }
            }

            // Apply message gates for Q, K, V if pass > 0, then input RMSNorms
            if !qkv_distinct {
                if !fused_attn_in_norm {
                    // Sliding layer, pass 0: single shared input
                    self.enc_rms_norm(
                        &enc,
                        &self.scratch.attn_in,
                        0,
                        Some(layer.in_norm[0]),
                        &self.scratch.qkv_normed,
                        0,
                    );
                }
            } else if self.config.fused_small {
                let dim = D as u32;
                let eps = EPS;
                if messaged {
                    let lw = layer.loop_w.as_ref().unwrap();
                    let is_g: u32 = if layer.is_global { 1 } else { 0 };
                    enc.set_pipeline(&self.pipelines.loop_gate_prepare_3way);
                    enc.set_buffer(0, &self.scratch.attn_in, 0);
                    enc.set_buffer(1, &self.scratch.messages, 0);
                    enc.set_buffer(2, &self.scratch.gate_both, 0);
                    enc.set_bytes(3, &dim);
                    enc.set_bytes(4, &eps);
                    enc.set_bytes(5, &is_g);
                    enc.dispatch_threadgroups((6, 1, 1), (256, 1, 1));

                    let n_rank = GATE_RANK as u32;
                    let k2 = (2 * D) as u32;
                    if self.config.loop_f16 {
                        enc.set_pipeline(&self.pipelines.loop_gate_down_3way_f16);
                        enc.set_buffer(0, &self.loop_f16_buf, lw.ctrl_down_f16[0]);
                        enc.set_buffer(1, &self.loop_f16_buf, lw.ctrl_down_f16[1]);
                        enc.set_buffer(2, &self.loop_f16_buf, lw.ctrl_down_f16[2]);
                        enc.set_buffer(3, &self.scratch.gate_both, 0);
                        enc.set_buffer(4, &self.scratch.gate_st, 0);
                        enc.set_bytes(5, &n_rank);
                        enc.set_bytes(6, &k2);
                        enc.dispatch_threadgroups(((n_rank + 3) / 4, 3, 1), (128, 1, 1));

                        enc.set_pipeline(&self.pipelines.loop_gate_apply_3way_f16);
                        enc.set_buffer(0, &self.scratch.attn_in, 0);
                        enc.set_buffer(1, &self.scratch.messages, 0);
                        enc.set_buffer(2, &self.scratch.gate_st, 0);
                        enc.set_buffer(3, &self.loop_f16_buf, lw.ctrl_forget_f16[0]);
                        enc.set_buffer(4, &self.loop_f16_buf, lw.ctrl_forget_f16[1]);
                        enc.set_buffer(5, &self.loop_f16_buf, lw.ctrl_forget_f16[2]);
                        enc.set_buffer(6, &self.loop_f16_buf, lw.ctrl_gain_f16[0]);
                        enc.set_buffer(7, &self.loop_f16_buf, lw.ctrl_gain_f16[1]);
                        enc.set_buffer(8, &self.loop_f16_buf, lw.ctrl_gain_f16[2]);
                        enc.set_buffer(9, &self.scratch.gate_tmp, 0);
                        enc.set_bytes(10, &dim);
                        enc.set_bytes(11, &is_g);
                        enc.dispatch_threadgroups(((dim + 255) / 256, 3, 1), (256, 1, 1));
                    } else {
                        enc.set_pipeline(&self.pipelines.loop_gate_down_3way);
                        enc.set_buffer(0, &self.weights_buf, lw.ctrl_down[0].offset);
                        enc.set_buffer(1, &self.weights_buf, lw.ctrl_down[1].offset);
                        enc.set_buffer(2, &self.weights_buf, lw.ctrl_down[2].offset);
                        enc.set_buffer(3, &self.scratch.gate_both, 0);
                        enc.set_buffer(4, &self.scratch.gate_st, 0);
                        enc.set_bytes(5, &n_rank);
                        enc.set_bytes(6, &k2);
                        enc.dispatch_threadgroups(((n_rank + 3) / 4, 3, 1), (128, 1, 1));

                        enc.set_pipeline(&self.pipelines.loop_gate_apply_3way);
                        enc.set_buffer(0, &self.scratch.attn_in, 0);
                        enc.set_buffer(1, &self.scratch.messages, 0);
                        enc.set_buffer(2, &self.scratch.gate_st, 0);
                        enc.set_buffer(3, &self.weights_buf, lw.ctrl_forget[0].offset);
                        enc.set_buffer(4, &self.weights_buf, lw.ctrl_forget[1].offset);
                        enc.set_buffer(5, &self.weights_buf, lw.ctrl_forget[2].offset);
                        enc.set_buffer(6, &self.weights_buf, lw.ctrl_gain[0].offset);
                        enc.set_buffer(7, &self.weights_buf, lw.ctrl_gain[1].offset);
                        enc.set_buffer(8, &self.weights_buf, lw.ctrl_gain[2].offset);
                        enc.set_buffer(9, &self.scratch.gate_tmp, 0);
                        enc.set_bytes(10, &dim);
                        enc.set_bytes(11, &is_g);
                        enc.dispatch_threadgroups(((dim + 255) / 256, 3, 1), (256, 1, 1));
                    }

                    enc.set_pipeline(&self.pipelines.rms_norm_3way);
                    enc.set_buffer(0, &self.scratch.gate_tmp, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.in_norm[0].offset);
                    enc.set_buffer(2, &self.weights_buf, layer.in_norm[1].offset);
                    enc.set_buffer(3, &self.weights_buf, layer.in_norm[2].offset);
                    enc.set_buffer(4, &self.scratch.qkv_normed, 0);
                    enc.set_bytes(5, &dim);
                    enc.set_bytes(6, &eps);
                    enc.dispatch_threadgroups((3, 1, 1), (256, 1, 1));
                } else {
                    // Global layer, pass 0: 3-way RMSNorm in 1 dispatch
                    enc.set_pipeline(&self.pipelines.rms_norm_3way);
                    enc.set_buffer(0, &self.scratch.attn_in, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.in_norm[0].offset);
                    enc.set_buffer(2, &self.weights_buf, layer.in_norm[1].offset);
                    enc.set_buffer(3, &self.weights_buf, layer.in_norm[2].offset);
                    enc.set_buffer(4, &self.scratch.qkv_normed, 0);
                    enc.set_bytes(5, &dim);
                    enc.set_bytes(6, &eps);
                    enc.dispatch_threadgroups((3, 1, 1), (256, 1, 1));
                }
            } else {
                for i in 0..3 {
                    let src_off = if layer.is_global { i * D * 4 } else { 0 };
                    if messaged {
                        let lw = layer.loop_w.as_ref().unwrap();
                        self.enc_message_gate(
                            &enc,
                            lw,
                            i,
                            &self.scratch.attn_in,
                            src_off,
                            i * D * 4,
                            &self.scratch.gate_tmp,
                            0,
                        );
                        self.enc_rms_norm(
                            &enc,
                            &self.scratch.gate_tmp,
                            0,
                            Some(layer.in_norm[i]),
                            &self.scratch.qkv_normed,
                            i * D * 4,
                        );
                    } else {
                        self.enc_rms_norm(
                            &enc,
                            &self.scratch.attn_in,
                            src_off,
                            Some(layer.in_norm[i]),
                            &self.scratch.qkv_normed,
                            i * D * 4,
                        );
                    }
                }
            }

            let q_in_off = 0usize;
            let k_in_off = if qkv_distinct { D * 4 } else { 0 };
            let v_in_off = if qkv_distinct { 2 * D * 4 } else { 0 };

            // Attention projections: Q, K, V, R, Gate, Sink
            if self.config.fused_qkv {
                let k_dim = D as u32;
                if layer.attn_q.is_q4 {
                    enc.set_pipeline(&self.pipelines.q4_0_matvec_qkvgrs);
                } else {
                    enc.set_pipeline(&self.pipelines.q8_0_matvec_qkvgrs);
                }
                enc.set_buffer(0, &self.weights_buf, layer.attn_q.offset);
                enc.set_buffer(1, &self.weights_buf, layer.attn_gate.offset);
                enc.set_buffer(2, &self.weights_buf, layer.attn_r.offset);
                enc.set_buffer(3, &self.weights_buf, layer.attn_sink.offset);
                enc.set_buffer(4, &self.weights_buf, layer.attn_k.offset);
                enc.set_buffer(5, &self.weights_buf, layer.attn_v.offset);
                enc.set_buffer(6, &self.scratch.qkv_normed, q_in_off);
                enc.set_buffer(7, &self.scratch.qkv_normed, k_in_off);
                enc.set_buffer(8, &self.scratch.qkv_normed, v_in_off);
                enc.set_buffer(9, &self.scratch.q, 0);
                enc.set_buffer(10, &self.scratch.gate, 0);
                enc.set_buffer(11, &self.scratch.r, 0);
                enc.set_buffer(12, &self.scratch.sinks, 0);
                enc.set_buffer(13, &self.scratch.k, 0);
                enc.set_buffer(14, &self.scratch.v, 0);
                enc.set_bytes(15, &k_dim);
                enc.dispatch_threadgroups((1075, 1, 1), (64, 1, 1));
            } else {
                self.enc_q8_matvec(
                    &enc,
                    layer.attn_q,
                    &self.scratch.qkv_normed,
                    q_in_off,
                    &self.scratch.q,
                    0,
                    Q_DIM as u32,
                    D as u32,
                );
                self.enc_q8_matvec(
                    &enc,
                    layer.attn_k,
                    &self.scratch.qkv_normed,
                    k_in_off,
                    &self.scratch.k,
                    0,
                    KV_DIM as u32,
                    D as u32,
                );
                self.enc_q8_matvec(
                    &enc,
                    layer.attn_v,
                    &self.scratch.qkv_normed,
                    v_in_off,
                    &self.scratch.v,
                    0,
                    KV_DIM as u32,
                    D as u32,
                );
                self.enc_q8_matvec(
                    &enc,
                    layer.attn_r,
                    &self.scratch.qkv_normed,
                    q_in_off,
                    &self.scratch.r,
                    0,
                    REL_DIM as u32,
                    D as u32,
                );
                self.enc_q8_matvec(
                    &enc,
                    layer.attn_gate,
                    &self.scratch.qkv_normed,
                    q_in_off,
                    &self.scratch.gate,
                    0,
                    Q_DIM as u32,
                    D as u32,
                );
                self.enc_q8_matvec(
                    &enc,
                    layer.attn_sink,
                    &self.scratch.qkv_normed,
                    q_in_off,
                    &self.scratch.sinks,
                    0,
                    N_HEADS as u32,
                    D as u32,
                );
            }

            // Short conv on K and V
            if !layer.is_global {
                if self.config.fused_small {
                    enc.set_pipeline(&self.pipelines.short_conv_kv_static);
                    enc.set_buffer(0, &self.scratch.k, 0);
                    enc.set_buffer(1, &self.scratch.v, 0);
                    enc.set_buffer(2, &self.weights_buf, layer.attn_k_conv.offset);
                    enc.set_buffer(3, &self.weights_buf, layer.attn_v_conv.offset);
                    enc.set_buffer(4, &cache.k_conv, 0);
                    enc.set_buffer(5, &cache.v_conv, 0);
                    enc.set_buffer(6, &self.scratch.k_conved, 0);
                    enc.set_buffer(7, &self.scratch.v_conved, 0);
                    enc.dispatch_threads(((2 * KV_DIM) as u32, 1, 1), (256, 1, 1));
                } else {
                    let c = KV_DIM as u32;
                    enc.set_pipeline(&self.pipelines.short_conv_static);
                    enc.set_buffer(0, &self.scratch.k, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.attn_k_conv.offset);
                    enc.set_buffer(2, &cache.k_conv, 0);
                    enc.set_buffer(3, &self.scratch.k_conved, 0);
                    enc.set_bytes(4, &c);
                    enc.dispatch_threads((c, 1, 1), (256, 1, 1));

                    enc.set_buffer(0, &self.scratch.v, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.attn_v_conv.offset);
                    enc.set_buffer(2, &cache.v_conv, 0);
                    enc.set_buffer(3, &self.scratch.v_conved, 0);
                    enc.set_bytes(4, &c);
                    enc.dispatch_threads((c, 1, 1), (256, 1, 1));
                }
            } else {
                self.enc_q8_matvec(
                    &enc,
                    layer.attn_k_conv_proj.unwrap(),
                    &self.scratch.qkv_normed,
                    k_in_off,
                    &self.scratch.k_dyn,
                    0,
                    32,
                    D as u32,
                );
                self.enc_q8_matvec(
                    &enc,
                    layer.attn_v_conv_proj.unwrap(),
                    &self.scratch.qkv_normed,
                    v_in_off,
                    &self.scratch.v_dyn,
                    0,
                    32,
                    D as u32,
                );
                let c = KV_DIM as u32;
                let hd = HEAD_DIM as u32;
                enc.set_pipeline(&self.pipelines.short_conv_dynamic);
                enc.set_buffer(0, &self.scratch.k, 0);
                enc.set_buffer(1, &self.weights_buf, layer.attn_k_conv.offset);
                enc.set_buffer(2, &self.scratch.k_dyn, 0);
                enc.set_buffer(3, &cache.k_conv, 0);
                enc.set_buffer(4, &self.scratch.k_conved, 0);
                enc.set_bytes(5, &c);
                enc.set_bytes(6, &hd);
                enc.dispatch_threads((c, 1, 1), (256, 1, 1));

                enc.set_buffer(0, &self.scratch.v, 0);
                enc.set_buffer(1, &self.weights_buf, layer.attn_v_conv.offset);
                enc.set_buffer(2, &self.scratch.v_dyn, 0);
                enc.set_buffer(3, &cache.v_conv, 0);
                enc.set_buffer(4, &self.scratch.v_conved, 0);
                enc.set_bytes(5, &c);
                enc.set_bytes(6, &hd);
                enc.dispatch_threads((c, 1, 1), (256, 1, 1));
            }

            // L2 clip Q, K, R + Value plain RMSNorm + KV cache append
            let tau: f32 = if layer.is_global {
                let ratio = ((pos + 1) as f32 / LOG_FLOOR).max(1.0);
                1.0 + LOG_ALPHA * ratio.ln()
            } else {
                1.0
            };
            let slot: u32 = if cache.is_sliding {
                pos % (SLIDING_KV_CAP as u32)
            } else {
                pos
            };
            if self.config.fused_small {
                enc.set_pipeline(&self.pipelines.clip_qkr_vnorm_kv_fused);
                enc.set_buffer(0, &self.scratch.q, 0);
                enc.set_buffer(1, &self.weights_buf, layer.attn_q_clip.offset);
                enc.set_buffer(2, &self.scratch.r, 0);
                enc.set_buffer(3, &self.weights_buf, layer.attn_rel_clip.offset);
                enc.set_buffer(4, &self.scratch.k_conved, 0);
                enc.set_buffer(5, &self.scratch.v_conved, 0);
                enc.set_buffer(6, &cache.k_cache, 0);
                enc.set_buffer(7, &cache.v_cache, 0);
                enc.set_bytes(8, &slot);
                enc.set_bytes(9, &tau);
                enc.dispatch_threadgroups((56, 1, 1), (128, 1, 1));
            } else {
                // Q clip
                let hd = HEAD_DIM as u32;
                let th = QK_CLIP;
                let hs: u32 = 1;
                enc.set_pipeline(&self.pipelines.l2_clip_heads);
                enc.set_buffer(0, &self.scratch.q, 0);
                enc.set_buffer(1, &self.weights_buf, layer.attn_q_clip.offset);
                enc.set_bytes(2, &hd);
                enc.set_bytes(3, &th);
                enc.set_bytes(4, &tau);
                enc.set_bytes(5, &hs);
                enc.dispatch_threadgroups((N_HEADS as u32, 1, 1), (128, 1, 1));

                // K clip (no scale, tau=1)
                let no_s: u32 = 0;
                let one: f32 = 1.0;
                enc.set_buffer(0, &self.scratch.k_conved, 0);
                enc.set_buffer(1, &self.weights_buf, 0);
                enc.set_bytes(2, &hd);
                enc.set_bytes(3, &th);
                enc.set_bytes(4, &one);
                enc.set_bytes(5, &no_s);
                enc.dispatch_threadgroups((N_KV_HEADS as u32, 1, 1), (128, 1, 1));

                // R clip (with rel_clip scale and tau)
                let dr = D_REL as u32;
                let rth = REL_CLIP;
                enc.set_buffer(0, &self.scratch.r, 0);
                enc.set_buffer(1, &self.weights_buf, layer.attn_rel_clip.offset);
                enc.set_bytes(2, &dr);
                enc.set_bytes(3, &rth);
                enc.set_bytes(4, &tau);
                enc.set_bytes(5, &hs);
                enc.dispatch_threadgroups((N_HEADS as u32, 1, 1), (32, 1, 1));

                let nkv = N_KV_HEADS as u32;
                let eps = EPS;
                enc.set_pipeline(&self.pipelines.vnorm_and_kv_append);
                enc.set_buffer(0, &self.scratch.k_conved, 0);
                enc.set_buffer(1, &self.scratch.v_conved, 0);
                enc.set_buffer(2, &cache.k_cache, 0);
                enc.set_buffer(3, &cache.v_cache, 0);
                enc.set_bytes(4, &slot);
                enc.set_bytes(5, &nkv);
                enc.set_bytes(6, &hd);
                enc.set_bytes(7, &eps);
                enc.dispatch_threadgroups((nkv, 1, 1), (128, 1, 1));
            }

            // Attention decode + output gate
            {
                let is_sl: u32 = if cache.is_sliding { 1 } else { 0 };
                let win = SLIDING_WINDOW as u32;
                let rext = REL_EXTENT as u32;
                let kv_len = if cache.is_sliding {
                    (pos + 1).min(win)
                } else {
                    pos + 1
                };
                if self.config.attn_v2 && kv_len >= 128 {
                    let n_splits: u32 = 16;
                    enc.set_pipeline(&self.pipelines.inkling2_attn_splitk_stage1);
                    enc.set_buffer(0, &self.scratch.q, 0);
                    enc.set_buffer(1, &cache.k_cache, 0);
                    enc.set_buffer(2, &cache.v_cache, 0);
                    enc.set_buffer(3, &self.scratch.r, 0);
                    enc.set_buffer(4, &self.weights_buf, layer.attn_rel_bias.offset);
                    enc.set_buffer(5, &self.scratch.sinks, 0);
                    enc.set_buffer(6, &self.scratch.attn_partial_out, 0);
                    enc.set_buffer(7, &self.scratch.attn_partial_ml, 0);
                    enc.set_bytes(8, &pos);
                    enc.set_bytes(9, &is_sl);
                    enc.set_bytes(10, &win);
                    enc.set_bytes(11, &rext);
                    enc.set_bytes(12, &n_splits);
                    enc.dispatch_threadgroups((N_HEADS as u32, n_splits, 1), (32, 1, 1));

                    enc.set_pipeline(&self.pipelines.inkling2_attn_splitk_stage2);
                    enc.set_buffer(0, &self.scratch.attn_partial_out, 0);
                    enc.set_buffer(1, &self.scratch.attn_partial_ml, 0);
                    enc.set_buffer(2, &self.scratch.gate, 0);
                    enc.set_buffer(3, &self.scratch.attn_out, 0);
                    enc.set_bytes(4, &n_splits);
                    enc.dispatch_threadgroups((N_HEADS as u32, 1, 1), (32, 1, 1));
                } else {
                    enc.set_pipeline(&self.pipelines.inkling2_attn_decode);
                    enc.set_buffer(0, &self.scratch.q, 0);
                    enc.set_buffer(1, &cache.k_cache, 0);
                    enc.set_buffer(2, &cache.v_cache, 0);
                    enc.set_buffer(3, &self.scratch.r, 0);
                    enc.set_buffer(4, &self.weights_buf, layer.attn_rel_bias.offset);
                    enc.set_buffer(5, &self.scratch.sinks, 0);
                    enc.set_buffer(6, &self.scratch.gate, 0);
                    enc.set_buffer(7, &self.scratch.attn_out, 0);
                    enc.set_bytes(8, &pos);
                    enc.set_bytes(9, &is_sl);
                    enc.set_bytes(10, &win);
                    enc.set_bytes(11, &rext);
                    let tg = if self.config.attn_v2 { 32 } else { 128 };
                    enc.dispatch_threadgroups((N_HEADS as u32, 1, 1), (tg, 1, 1));
                }
            }

            // O projection + attn_post_conv + residual/boundary
            self.enc_q8_matvec(
                &enc,
                layer.attn_o,
                &self.scratch.attn_out,
                0,
                &self.scratch.o_proj,
                0,
                D as u32,
                Q_DIM as u32,
            );
            if self.config.fused_small {
                let c = D as u32;
                let is_b: u32 = if layer.is_boundary { 1 } else { 0 };
                enc.set_pipeline(&self.pipelines.short_conv_post_residual);
                enc.set_buffer(0, &self.scratch.o_proj, 0);
                enc.set_buffer(1, &self.weights_buf, layer.attn_post_conv.offset);
                enc.set_buffer(2, &cache.a_conv, 0);
                enc.set_buffer(3, &self.scratch.h, 0);
                enc.set_buffer(4, &self.scratch.residual, 0);
                enc.set_buffer(5, &self.scratch.normed, 0);
                enc.set_buffer(6, &self.scratch.blocks, n_blocks * D * 4);
                enc.set_bytes(7, &c);
                enc.set_bytes(8, &is_b);
                enc.dispatch_threads((c, 1, 1), (256, 1, 1));
                if layer.is_boundary {
                    n_blocks += 1;
                }
            } else {
                {
                    let c = D as u32;
                    enc.set_pipeline(&self.pipelines.short_conv_static);
                    enc.set_buffer(0, &self.scratch.o_proj, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.attn_post_conv.offset);
                    enc.set_buffer(2, &cache.a_conv, 0);
                    enc.set_buffer(3, &self.scratch.o_conved, 0);
                    enc.set_bytes(4, &c);
                    enc.dispatch_threads((c, 1, 1), (256, 1, 1));
                }

                // Block boundary or residual add
                if layer.is_boundary {
                    self.enc_vec_copy(
                        &enc,
                        &self.scratch.normed,
                        0,
                        &self.scratch.blocks,
                        n_blocks * D * 4,
                        D as u32,
                    );
                    n_blocks += 1;
                    self.enc_vec_copy(
                        &enc,
                        &self.scratch.o_conved,
                        0,
                        &self.scratch.residual,
                        0,
                        D as u32,
                    );
                } else {
                    self.enc_vec_add(
                        &enc,
                        &self.scratch.h,
                        &self.scratch.o_conved,
                        &self.scratch.residual,
                        D as u32,
                    );
                }
            }

            // MLP input: fused plainNorm(residual) + depth_attention + optional ffn_norm!
            if self.config.fused_small {
                let save_live: u32 = 0;
                let do_post: u32 = if !messaged { 1 } else { 0 };
                let dim = D as u32;
                let eps = EPS;
                let ns = n_blocks as u32;
                enc.set_pipeline(&self.pipelines.rms_depth_attn_rms_fused);
                enc.set_buffer(0, &self.scratch.residual, 0);
                enc.set_buffer(1, &self.scratch.blocks, 0);
                enc.set_buffer(2, &self.weights_buf, layer.ffn_res_query.offset);
                enc.set_buffer(3, &self.weights_buf, layer.ffn_norm.offset);
                enc.set_buffer(4, &self.scratch.res_normed, 0);
                enc.set_buffer(5, &self.scratch.mlp_in, 0);
                enc.set_buffer(6, &self.scratch.mlp_normed, 0);
                enc.set_bytes(7, &ns);
                enc.set_bytes(8, &dim);
                enc.set_bytes(9, &eps);
                enc.set_bytes(10, &save_live);
                enc.set_bytes(11, &do_post);
                enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
                if messaged {
                    let lw = layer.loop_w.as_ref().unwrap();
                    self.enc_message_gate(
                        &enc,
                        lw,
                        3,
                        &self.scratch.mlp_in,
                        0,
                        3 * D * 4,
                        &self.scratch.gate_tmp,
                        0,
                    );
                    self.enc_rms_norm(
                        &enc,
                        &self.scratch.gate_tmp,
                        0,
                        Some(layer.ffn_norm),
                        &self.scratch.mlp_normed,
                        0,
                    );
                }
            } else {
                self.enc_rms_norm(
                    &enc,
                    &self.scratch.residual,
                    0,
                    None,
                    &self.scratch.res_normed,
                    0,
                );
                self.enc_depth_attn(
                    &enc,
                    &self.scratch.blocks,
                    &self.scratch.res_normed,
                    layer.ffn_res_query,
                    &self.scratch.mlp_in,
                    n_blocks as u32,
                    1,
                );
                if messaged {
                    let lw = layer.loop_w.as_ref().unwrap();
                    self.enc_message_gate(
                        &enc,
                        lw,
                        3,
                        &self.scratch.mlp_in,
                        0,
                        3 * D * 4,
                        &self.scratch.gate_tmp,
                        0,
                    );
                    self.enc_rms_norm(
                        &enc,
                        &self.scratch.gate_tmp,
                        0,
                        Some(layer.ffn_norm),
                        &self.scratch.mlp_normed,
                        0,
                    );
                } else {
                    self.enc_rms_norm(
                        &enc,
                        &self.scratch.mlp_in,
                        0,
                        Some(layer.ffn_norm),
                        &self.scratch.mlp_normed,
                        0,
                    );
                }
            }

            // MoE Router
            self.enc_f32_matvec(
                &enc,
                layer.ffn_gate_inp,
                &self.scratch.mlp_normed,
                0,
                &self.scratch.router_logits,
                0,
                N_EXPERTS as u32,
                D as u32,
            );
            {
                let rs = ROUTE_SCALE;
                enc.set_pipeline(&self.pipelines.moe_route_top8);
                enc.set_buffer(0, &self.scratch.router_logits, 0);
                enc.set_buffer(1, &self.weights_buf, layer.exp_probs_b.offset);
                enc.set_buffer(2, &self.scratch.top_idx, 0);
                enc.set_buffer(3, &self.scratch.top_weights, 0);
                enc.set_bytes(4, &rs);
                enc.dispatch_threadgroups((1, 1, 1), (128, 1, 1));
            }

            // MoE Gate+Up+SiTU
            {
                let inter = INTER as u32;
                let k = D as u32;
                let gc = GATE_CAP;
                let uc = UP_CAP;
                if layer.ffn_gate_up_exps.is_iq4nl {
                    enc.set_pipeline(&self.pipelines.moe_gate_up_situ_iq4_nl);
                } else if layer.ffn_gate_up_exps.is_q4 {
                    enc.set_pipeline(&self.pipelines.moe_gate_up_situ_q4_0);
                } else {
                    enc.set_pipeline(&self.pipelines.moe_gate_up_situ);
                }
                enc.set_buffer(0, &self.weights_buf, layer.ffn_gate_up_exps.offset);
                enc.set_buffer(1, &self.scratch.mlp_normed, 0);
                enc.set_buffer(2, &self.scratch.top_idx, 0);
                enc.set_buffer(3, &self.scratch.moe_act, 0);
                enc.set_bytes(4, &inter);
                enc.set_bytes(5, &k);
                enc.set_bytes(6, &gc);
                enc.set_bytes(7, &uc);
                if layer.ffn_gate_up_exps.is_q4 || layer.ffn_gate_up_exps.is_iq4nl {
                    enc.dispatch_threadgroups(((inter + 3) / 4, TOP_K as u32, 1), (64, 1, 1));
                } else {
                    match self.config.q8_kernel {
                        Q8Kernel::Baseline => enc
                            .dispatch_threadgroups(((inter + 3) / 4, TOP_K as u32, 1), (128, 1, 1)),
                        Q8Kernel::V1 => enc
                            .dispatch_threadgroups(((inter + 3) / 4, TOP_K as u32, 1), (64, 1, 1)),
                    }
                }
            }

            // MoE Down + combine
            {
                let d = D as u32;
                let inter = INTER as u32;
                if layer.ffn_down_exps.is_iq4nl {
                    enc.set_pipeline(&self.pipelines.moe_down_combine_iq4_nl);
                } else if layer.ffn_down_exps.is_q4 {
                    enc.set_pipeline(&self.pipelines.moe_down_combine_q4_0);
                } else {
                    enc.set_pipeline(&self.pipelines.moe_down_combine);
                }
                enc.set_buffer(0, &self.weights_buf, layer.ffn_down_exps.offset);
                enc.set_buffer(1, &self.scratch.moe_act, 0);
                enc.set_buffer(2, &self.scratch.top_idx, 0);
                enc.set_buffer(3, &self.scratch.top_weights, 0);
                enc.set_buffer(4, &self.scratch.moe_out, 0);
                enc.set_bytes(5, &d);
                enc.set_bytes(6, &inter);
                if layer.ffn_down_exps.is_q4 || layer.ffn_down_exps.is_iq4nl {
                    enc.dispatch_threadgroups(((d + 7) / 8, 1, 1), (64, 1, 1));
                } else {
                    match self.config.q8_kernel {
                        Q8Kernel::Baseline => {
                            enc.dispatch_threadgroups(((d + 3) / 4, 1, 1), (128, 1, 1))
                        }
                        Q8Kernel::V1 => enc.dispatch_threadgroups(((d + 7) / 8, 1, 1), (64, 1, 1)),
                    }
                }
            }

            // ffn_post_conv + residual add -> h
            if self.config.fused_small {
                let c = D as u32;
                let is_b: u32 = 0;
                enc.set_pipeline(&self.pipelines.short_conv_post_residual);
                enc.set_buffer(0, &self.scratch.moe_out, 0);
                enc.set_buffer(1, &self.weights_buf, layer.ffn_post_conv.offset);
                enc.set_buffer(2, &cache.m_conv, 0);
                enc.set_buffer(3, &self.scratch.residual, 0);
                enc.set_buffer(4, &self.scratch.h, 0);
                enc.set_buffer(5, &self.scratch.normed, 0);
                enc.set_buffer(6, &self.scratch.blocks, 0);
                enc.set_bytes(7, &c);
                enc.set_bytes(8, &is_b);
                enc.dispatch_threads((c, 1, 1), (256, 1, 1));
            } else {
                let c = D as u32;
                enc.set_pipeline(&self.pipelines.short_conv_static);
                enc.set_buffer(0, &self.scratch.moe_out, 0);
                enc.set_buffer(1, &self.weights_buf, layer.ffn_post_conv.offset);
                enc.set_buffer(2, &cache.m_conv, 0);
                enc.set_buffer(3, &self.scratch.mlp_conved, 0);
                enc.set_bytes(4, &c);
                enc.dispatch_threads((c, 1, 1), (256, 1, 1));
                self.enc_vec_add(
                    &enc,
                    &self.scratch.residual,
                    &self.scratch.mlp_conved,
                    &self.scratch.h,
                    D as u32,
                );
            }
        }

        if compute_logits {
            // Final depth attention + output_norm + LM head + GPU argmax
            self.enc_rms_norm(&enc, &self.scratch.h, 0, None, &self.scratch.normed, 0);
            self.enc_depth_attn(
                &enc,
                &self.scratch.blocks,
                &self.scratch.normed,
                self.output_res_query,
                &self.scratch.mlp_in,
                n_blocks as u32,
                1,
            );
            self.enc_rms_norm(
                &enc,
                &self.scratch.mlp_in,
                0,
                Some(self.output_norm),
                &self.scratch.mlp_normed,
                0,
            );
            self.enc_save_tap(&enc, &self.scratch.mlp_normed, pos, 3, 1);
            self.enc_q8_matvec(
                &enc,
                self.output_weight,
                &self.scratch.mlp_normed,
                0,
                &self.scratch.logits,
                0,
                VOCAB_UNPADDED as u32,
                D as u32,
            );

            let n_vocab = VOCAB_UNPADDED as u32;
            let cap: f32 = 30.0;
            enc.set_pipeline(&self.pipelines.logit_softcap);
            enc.set_buffer(0, &self.scratch.logits, 0);
            enc.set_bytes(1, &n_vocab);
            enc.set_bytes(2, &cap);
            enc.dispatch_threads(((n_vocab + 3) / 4, 1, 1), (256, 1, 1));

            enc.set_pipeline(&self.pipelines.argmax_stage1);
            enc.set_buffer(0, &self.scratch.logits, 0);
            enc.set_buffer(1, &self.scratch.argmax_val, 0);
            enc.set_buffer(2, &self.scratch.argmax_idx, 0);
            enc.set_bytes(3, &n_vocab);
            enc.dispatch_threadgroups((256, 1, 1), (256, 1, 1));

            let cnt = 256u32;
            enc.set_pipeline(&self.pipelines.argmax_stage2);
            enc.set_buffer(0, &self.scratch.argmax_val, 0);
            enc.set_buffer(1, &self.scratch.argmax_idx, 0);
            enc.set_buffer(2, &self.scratch.out_token, 0);
            enc.set_bytes(3, &cnt);
            enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
        }

        enc.end();
        let gpu_ms = cb.commit_and_wait();
        self.pos += 1;

        let next = if compute_logits {
            Some(self.scratch.out_token.as_slice::<u32>()[0])
        } else {
            None
        };
        (next, gpu_ms)
    }

    pub fn last_logits(&self) -> Vec<f32> {
        self.scratch.logits.as_slice::<f32>()[..VOCAB_UNPADDED].to_vec()
    }

    pub fn verify_logits_rows(&self, b: usize) -> Vec<Vec<f32>> {
        let all = self.prefill.verify_logits.as_slice::<f32>();
        (0..b)
            .map(|i| all[i * VOCAB_UNPADDED..(i + 1) * VOCAB_UNPADDED].to_vec())
            .collect()
    }

    pub fn verify_logits_slot(&self, slot: usize) -> Vec<f32> {
        let all = self.prefill.verify_logits.as_slice::<f32>();
        all[slot * VOCAB_UNPADDED..(slot + 1) * VOCAB_UNPADDED].to_vec()
    }

    pub fn save_conv_states(&self) -> Vec<Vec<u8>> {
        let mut out = Vec::with_capacity(self.caches.len() * 4);
        for c in &self.caches {
            out.push(c.k_conv.as_slice::<u8>()[..3 * KV_DIM * 4].to_vec());
            out.push(c.v_conv.as_slice::<u8>()[..3 * KV_DIM * 4].to_vec());
            out.push(c.a_conv.as_slice::<u8>()[..3 * D * 4].to_vec());
            out.push(c.m_conv.as_slice::<u8>()[..3 * D * 4].to_vec());
        }
        out
    }

    pub fn restore_conv_states(&self, saved: &[Vec<u8>]) {
        for (i, c) in self.caches.iter().enumerate() {
            c.k_conv.as_mut_slice::<u8>()[..3 * KV_DIM * 4].copy_from_slice(&saved[i * 4]);
            c.v_conv.as_mut_slice::<u8>()[..3 * KV_DIM * 4].copy_from_slice(&saved[i * 4 + 1]);
            c.a_conv.as_mut_slice::<u8>()[..3 * D * 4].copy_from_slice(&saved[i * 4 + 2]);
            c.m_conv.as_mut_slice::<u8>()[..3 * D * 4].copy_from_slice(&saved[i * 4 + 3]);
        }
    }

    /// Serialize live KV caches (sliding ring + global prefix), conv states, and DSpark taps (`IFK1`).
    pub fn snapshot_bytes(&self, tokens: &[i32]) -> Result<Vec<u8>, String> {
        let pos = self.pos;
        if tokens.len() != pos {
            return Err(format!(
                "inkling-fast snapshot: token count {} != engine pos {}",
                tokens.len(),
                pos
            ));
        }
        let conv_kv_bytes = 3 * KV_DIM * 4;
        let conv_d_bytes = 3 * D * 4;
        let taps_bytes = pos * 4 * D * 2;
        let mut total = 8 + pos * 4 + taps_bytes;
        for c in &self.caches {
            let rows = if c.is_sliding {
                pos.min(SLIDING_KV_CAP)
            } else {
                pos
            };
            total += 2 * conv_kv_bytes + 2 * conv_d_bytes + 2 * (rows * KV_DIM * 2);
        }

        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"IFK2");
        out.extend_from_slice(&(pos as u32).to_le_bytes());
        for &t in tokens {
            out.extend_from_slice(&t.to_le_bytes());
        }
        for c in &self.caches {
            out.extend_from_slice(&c.k_conv.as_slice::<u8>()[..conv_kv_bytes]);
            out.extend_from_slice(&c.v_conv.as_slice::<u8>()[..conv_kv_bytes]);
            out.extend_from_slice(&c.a_conv.as_slice::<u8>()[..conv_d_bytes]);
            out.extend_from_slice(&c.m_conv.as_slice::<u8>()[..conv_d_bytes]);
            let rows = if c.is_sliding {
                pos.min(SLIDING_KV_CAP)
            } else {
                pos
            };
            let kv_bytes = rows * KV_DIM * 2;
            out.extend_from_slice(&c.k_cache.as_slice::<u8>()[..kv_bytes]);
            out.extend_from_slice(&c.v_cache.as_slice::<u8>()[..kv_bytes]);
        }
        out.extend_from_slice(&self.taps_buf.as_slice::<u8>()[..taps_bytes]);
        Ok(out)
    }

    /// Restore live KV caches, conv states, and DSpark taps from an `IFK1` snapshot blob.
    pub fn restore_bytes(&mut self, bytes: &[u8]) -> Result<Vec<i32>, String> {
        if bytes.len() < 8 || &bytes[0..4] != b"IFK2" {
            return Err("inkling-fast restore: not an IFK2 snapshot".into());
        }
        let pos = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        if pos > self.config.max_ctx {
            return Err(format!(
                "inkling-fast restore: snapshot pos {pos} exceeds max_ctx {}",
                self.config.max_ctx
            ));
        }
        let conv_kv_bytes = 3 * KV_DIM * 4;
        let conv_d_bytes = 3 * D * 4;
        let taps_bytes = pos * 4 * D * 2;
        let mut expected = 8 + pos * 4 + taps_bytes;
        for c in &self.caches {
            let rows = if c.is_sliding {
                pos.min(SLIDING_KV_CAP)
            } else {
                pos
            };
            expected += 2 * conv_kv_bytes + 2 * conv_d_bytes + 2 * (rows * KV_DIM * 2);
        }
        if bytes.len() != expected {
            return Err(format!(
                "inkling-fast restore: length mismatch (got {}, expected {expected})",
                bytes.len()
            ));
        }

        let mut cur = 8usize;
        let mut tokens = Vec::with_capacity(pos);
        for _ in 0..pos {
            let t =
                i32::from_le_bytes([bytes[cur], bytes[cur + 1], bytes[cur + 2], bytes[cur + 3]]);
            tokens.push(t);
            cur += 4;
        }
        for c in &self.caches {
            c.k_conv.as_mut_slice::<u8>()[..conv_kv_bytes]
                .copy_from_slice(&bytes[cur..cur + conv_kv_bytes]);
            cur += conv_kv_bytes;
            c.v_conv.as_mut_slice::<u8>()[..conv_kv_bytes]
                .copy_from_slice(&bytes[cur..cur + conv_kv_bytes]);
            cur += conv_kv_bytes;
            c.a_conv.as_mut_slice::<u8>()[..conv_d_bytes]
                .copy_from_slice(&bytes[cur..cur + conv_d_bytes]);
            cur += conv_d_bytes;
            c.m_conv.as_mut_slice::<u8>()[..conv_d_bytes]
                .copy_from_slice(&bytes[cur..cur + conv_d_bytes]);
            cur += conv_d_bytes;

            let rows = if c.is_sliding {
                pos.min(SLIDING_KV_CAP)
            } else {
                pos
            };
            let kv_bytes = rows * KV_DIM * 2;
            c.k_cache.as_mut_slice::<u8>()[..kv_bytes].copy_from_slice(&bytes[cur..cur + kv_bytes]);
            cur += kv_bytes;
            c.v_cache.as_mut_slice::<u8>()[..kv_bytes].copy_from_slice(&bytes[cur..cur + kv_bytes]);
            cur += kv_bytes;
        }
        self.taps_buf.as_mut_slice::<u8>()[..taps_bytes]
            .copy_from_slice(&bytes[cur..cur + taps_bytes]);
        self.pos = pos;
        Ok(tokens)
    }

    #[inline]
    fn enc_q8_matmul_batch(
        &self,
        enc: &ComputeEncoder,
        w: TensorRef,
        x: &Buffer,
        x_off: usize,
        y: &Buffer,
        y_off: usize,
        b: u32,
        n: u32,
        k: u32,
    ) {
        if self.config.mma_prefill && b >= 32 {
            let nax_pso = if w.is_q4 {
                self.pipelines.q4_0_matmul_nax.as_ref()
            } else {
                self.pipelines.q8_0_matmul_nax.as_ref()
            };
            if let Some(pso) = nax_pso {
                enc.set_pipeline(pso);
                enc.set_buffer(0, &self.weights_buf, w.offset);
                enc.set_buffer(1, x, x_off);
                enc.set_buffer(2, y, y_off);
                enc.set_bytes(3, &b);
                enc.set_bytes(4, &n);
                enc.set_bytes(5, &k);
                enc.dispatch_threadgroups(((n + 63) / 64, (b + 63) / 64, 1), (128, 1, 1));
                return;
            }
        }
        if self.config.mma_prefill && b >= 16 {
            if w.is_q4 {
                enc.set_pipeline(&self.pipelines.q4_0_matmul_mma);
            } else {
                enc.set_pipeline(&self.pipelines.q8_0_matmul_mma);
            }
            enc.set_buffer(0, &self.weights_buf, w.offset);
            enc.set_buffer(1, x, x_off);
            enc.set_buffer(2, y, y_off);
            enc.set_bytes(3, &b);
            enc.set_bytes(4, &n);
            enc.set_bytes(5, &k);
            enc.dispatch_threadgroups(((n + 31) / 32, (b + 31) / 32, 1), (128, 1, 1));
        } else if !w.is_q4 && self.config.fast_verify && b <= 8 && b > 4 {
            // Single-pass weight read across all 5..=8 verify tokens!
            enc.set_pipeline(&self.pipelines.q8_0_matmul_verify8);
            enc.set_buffer(0, &self.weights_buf, w.offset);
            enc.set_buffer(1, x, x_off);
            enc.set_buffer(2, y, y_off);
            enc.set_bytes(3, &b);
            enc.set_bytes(4, &n);
            enc.set_bytes(5, &k);
            enc.dispatch_threadgroups(((n + 3) / 4, 1, 1), (64, 1, 1));
        } else {
            if w.is_q4 {
                enc.set_pipeline(&self.pipelines.q4_0_matmul_batch);
            } else {
                enc.set_pipeline(&self.pipelines.q8_0_matmul_batch);
            }
            enc.set_buffer(0, &self.weights_buf, w.offset);
            enc.set_buffer(1, x, x_off);
            enc.set_buffer(2, y, y_off);
            enc.set_bytes(3, &b);
            enc.set_bytes(4, &n);
            enc.set_bytes(5, &k);
            enc.dispatch_threadgroups(((n + 7) / 8, (b + 3) / 4, 1), (64, 1, 1));
        }
    }

    #[inline]
    fn enc_rms_norm_batch(
        &self,
        enc: &ComputeEncoder,
        x: &Buffer,
        x_off: usize,
        w: Option<TensorRef>,
        out: &Buffer,
        out_off: usize,
        b: u32,
    ) {
        let dim = D as u32;
        let eps = EPS;
        let has_w: u32 = if w.is_some() { 1 } else { 0 };
        enc.set_pipeline(&self.pipelines.rms_norm_batch);
        enc.set_buffer(0, x, x_off);
        enc.set_buffer(1, &self.weights_buf, w.map(|t| t.offset).unwrap_or(0));
        enc.set_buffer(2, out, out_off);
        enc.set_bytes(3, &dim);
        enc.set_bytes(4, &eps);
        enc.set_bytes(5, &has_w);
        enc.dispatch_threadgroups((b, 1, 1), (256, 1, 1));
    }

    #[inline]
    fn enc_depth_attn_batch(
        &self,
        enc: &ComputeEncoder,
        stack: &Buffer,
        live: &Buffer,
        query: TensorRef,
        out: &Buffer,
        n_stack: u32,
        n_queries: u32,
        b: u32,
    ) {
        let dim = D as u32;
        enc.set_pipeline(&self.pipelines.depth_attention_batch);
        enc.set_buffer(0, stack, 0);
        enc.set_buffer(1, live, 0);
        enc.set_buffer(2, &self.weights_buf, query.offset);
        enc.set_buffer(3, out, 0);
        enc.set_bytes(4, &n_stack);
        enc.set_bytes(5, &b);
        enc.set_bytes(6, &dim);
        enc.dispatch_threadgroups((n_queries, b, 1), (256, 1, 1));
    }

    #[inline]
    fn enc_message_gate_batch(
        &self,
        enc: &ComputeEncoder,
        lw: &LoopWeights,
        idx: usize,
        h_buf: &Buffer,
        h_off: usize,
        msg_off: usize,
        out_buf: &Buffer,
        out_off: usize,
        b: u32,
    ) {
        let dim = D as u32;
        let eps = EPS;
        enc.set_pipeline(&self.pipelines.loop_gate_prepare_batch);
        enc.set_buffer(0, h_buf, h_off);
        enc.set_buffer(1, &self.prefill.messages, msg_off);
        enc.set_buffer(2, &self.prefill.gate_both, 0);
        enc.set_bytes(3, &dim);
        enc.set_bytes(4, &eps);
        enc.dispatch_threadgroups((2, b, 1), (256, 1, 1));

        let n_rank = GATE_RANK as u32;
        let k2 = (2 * D) as u32;
        if self.config.mma_prefill && b >= 32 {
            if let Some(pso) = self.pipelines.f16_matmul_nax.as_ref() {
                enc.set_pipeline(pso);
                enc.set_buffer(0, &self.loop_f16_buf, lw.ctrl_down_f16[idx]);
                enc.set_buffer(1, &self.prefill.gate_both, 0);
                enc.set_buffer(2, &self.prefill.gate_st, 0);
                enc.set_bytes(3, &b);
                enc.set_bytes(4, &n_rank);
                enc.set_bytes(5, &k2);
                enc.dispatch_threadgroups(((n_rank + 63) / 64, (b + 63) / 64, 1), (128, 1, 1));
            } else {
                enc.set_pipeline(&self.pipelines.f16_matmul_mma);
                enc.set_buffer(0, &self.loop_f16_buf, lw.ctrl_down_f16[idx]);
                enc.set_buffer(1, &self.prefill.gate_both, 0);
                enc.set_buffer(2, &self.prefill.gate_st, 0);
                enc.set_bytes(3, &b);
                enc.set_bytes(4, &n_rank);
                enc.set_bytes(5, &k2);
                enc.dispatch_threadgroups(((n_rank + 31) / 32, (b + 31) / 32, 1), (128, 1, 1));
            }
        } else if self.config.mma_prefill && b >= 16 {
            enc.set_pipeline(&self.pipelines.f16_matmul_mma);
            enc.set_buffer(0, &self.loop_f16_buf, lw.ctrl_down_f16[idx]);
            enc.set_buffer(1, &self.prefill.gate_both, 0);
            enc.set_buffer(2, &self.prefill.gate_st, 0);
            enc.set_bytes(3, &b);
            enc.set_bytes(4, &n_rank);
            enc.set_bytes(5, &k2);
            enc.dispatch_threadgroups(((n_rank + 31) / 32, (b + 31) / 32, 1), (128, 1, 1));
        } else {
            enc.set_pipeline(&self.pipelines.f16_matmul_batch);
            enc.set_buffer(0, &self.loop_f16_buf, lw.ctrl_down_f16[idx]);
            enc.set_buffer(1, &self.prefill.gate_both, 0);
            enc.set_buffer(2, &self.prefill.gate_st, 0);
            enc.set_bytes(3, &b);
            enc.set_bytes(4, &n_rank);
            enc.set_bytes(5, &k2);
            enc.dispatch_threadgroups(((n_rank + 3) / 4, b, 1), (128, 1, 1));
        }

        if self.config.mma_prefill && b >= 32 {
            if let Some(pso) = self.pipelines.loop_gate_apply_nax_f16.as_ref() {
                enc.set_pipeline(pso);
                enc.set_buffer(0, h_buf, h_off);
                enc.set_buffer(1, &self.prefill.messages, msg_off);
                enc.set_buffer(2, &self.prefill.gate_st, 0);
                enc.set_buffer(3, &self.loop_f16_buf, lw.ctrl_forget_f16[idx]);
                enc.set_buffer(4, &self.loop_f16_buf, lw.ctrl_gain_f16[idx]);
                enc.set_buffer(5, out_buf, out_off);
                enc.set_bytes(6, &b);
                enc.set_bytes(7, &dim);
                enc.dispatch_threadgroups(((dim + 63) / 64, (b + 63) / 64, 1), (128, 1, 1));
            } else {
                enc.set_pipeline(&self.pipelines.loop_gate_apply_mma_f16);
                enc.set_buffer(0, h_buf, h_off);
                enc.set_buffer(1, &self.prefill.messages, msg_off);
                enc.set_buffer(2, &self.prefill.gate_st, 0);
                enc.set_buffer(3, &self.loop_f16_buf, lw.ctrl_forget_f16[idx]);
                enc.set_buffer(4, &self.loop_f16_buf, lw.ctrl_gain_f16[idx]);
                enc.set_buffer(5, out_buf, out_off);
                enc.set_bytes(6, &b);
                enc.set_bytes(7, &dim);
                enc.dispatch_threadgroups(((dim + 31) / 32, (b + 31) / 32, 1), (128, 1, 1));
            }
        } else if self.config.mma_prefill && b >= 16 {
            enc.set_pipeline(&self.pipelines.loop_gate_apply_mma_f16);
            enc.set_buffer(0, h_buf, h_off);
            enc.set_buffer(1, &self.prefill.messages, msg_off);
            enc.set_buffer(2, &self.prefill.gate_st, 0);
            enc.set_buffer(3, &self.loop_f16_buf, lw.ctrl_forget_f16[idx]);
            enc.set_buffer(4, &self.loop_f16_buf, lw.ctrl_gain_f16[idx]);
            enc.set_buffer(5, out_buf, out_off);
            enc.set_bytes(6, &b);
            enc.set_bytes(7, &dim);
            enc.dispatch_threadgroups(((dim + 31) / 32, (b + 31) / 32, 1), (128, 1, 1));
        } else {
            enc.set_pipeline(&self.pipelines.loop_gate_apply_batch_f16);
            enc.set_buffer(0, h_buf, h_off);
            enc.set_buffer(1, &self.prefill.messages, msg_off);
            enc.set_buffer(2, &self.prefill.gate_st, 0);
            enc.set_buffer(3, &self.loop_f16_buf, lw.ctrl_forget_f16[idx]);
            enc.set_buffer(4, &self.loop_f16_buf, lw.ctrl_gain_f16[idx]);
            enc.set_buffer(5, out_buf, out_off);
            enc.set_bytes(6, &dim);
            enc.dispatch_threadgroups(((dim + 255) / 256, b, 1), (256, 1, 1));
        }
    }

    #[inline]
    fn enc_short_conv_static_batch(
        &self,
        enc: &ComputeEncoder,
        x_buf: &Buffer,
        w_off: usize,
        state_buf: &Buffer,
        out_buf: &Buffer,
        b: u32,
        c: u32,
    ) {
        if b >= 8 {
            enc.set_pipeline(&self.pipelines.short_conv_static_par);
            enc.set_buffer(0, x_buf, 0);
            enc.set_buffer(1, &self.weights_buf, w_off);
            enc.set_buffer(2, state_buf, 0);
            enc.set_buffer(3, out_buf, 0);
            enc.set_bytes(4, &b);
            enc.set_bytes(5, &c);
            enc.dispatch_threadgroups(((c + 255) / 256, b, 1), (256, 1, 1));

            enc.set_pipeline(&self.pipelines.short_conv_state_update);
            enc.set_buffer(0, x_buf, 0);
            enc.set_buffer(1, state_buf, 0);
            enc.set_bytes(2, &b);
            enc.set_bytes(3, &c);
            enc.dispatch_threads((c, 1, 1), (256, 1, 1));
        } else {
            enc.set_pipeline(&self.pipelines.short_conv_static_batch);
            enc.set_buffer(0, x_buf, 0);
            enc.set_buffer(1, &self.weights_buf, w_off);
            enc.set_buffer(2, state_buf, 0);
            enc.set_buffer(3, out_buf, 0);
            enc.set_bytes(4, &b);
            enc.set_bytes(5, &c);
            enc.dispatch_threads((c, 1, 1), (256, 1, 1));
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn enc_short_conv_dynamic_batch(
        &self,
        enc: &ComputeEncoder,
        x_buf: &Buffer,
        w_off: usize,
        dyn_buf: &Buffer,
        state_buf: &Buffer,
        out_buf: &Buffer,
        b: u32,
        c: u32,
        hd: u32,
    ) {
        if b >= 8 {
            enc.set_pipeline(&self.pipelines.short_conv_dynamic_par);
            enc.set_buffer(0, x_buf, 0);
            enc.set_buffer(1, &self.weights_buf, w_off);
            enc.set_buffer(2, dyn_buf, 0);
            enc.set_buffer(3, state_buf, 0);
            enc.set_buffer(4, out_buf, 0);
            enc.set_bytes(5, &b);
            enc.set_bytes(6, &c);
            enc.set_bytes(7, &hd);
            enc.dispatch_threadgroups(((c + 255) / 256, b, 1), (256, 1, 1));

            enc.set_pipeline(&self.pipelines.short_conv_state_update);
            enc.set_buffer(0, x_buf, 0);
            enc.set_buffer(1, state_buf, 0);
            enc.set_bytes(2, &b);
            enc.set_bytes(3, &c);
            enc.dispatch_threads((c, 1, 1), (256, 1, 1));
        } else {
            enc.set_pipeline(&self.pipelines.short_conv_dynamic_batch);
            enc.set_buffer(0, x_buf, 0);
            enc.set_buffer(1, &self.weights_buf, w_off);
            enc.set_buffer(2, dyn_buf, 0);
            enc.set_buffer(3, state_buf, 0);
            enc.set_buffer(4, out_buf, 0);
            enc.set_bytes(5, &b);
            enc.set_bytes(6, &c);
            enc.set_bytes(7, &hd);
            enc.dispatch_threads((c, 1, 1), (256, 1, 1));
        }
    }

    #[inline]
    fn enc_save_tap(
        &self,
        enc: &ComputeEncoder,
        src: &Buffer,
        base_pos: u32,
        tap_idx: u32,
        b: u32,
    ) {
        let d = D as u32;
        enc.set_pipeline(&self.pipelines.save_tap_batch);
        enc.set_buffer(0, src, 0);
        enc.set_buffer(1, &self.taps_buf, 0);
        enc.set_bytes(2, &base_pos);
        enc.set_bytes(3, &tap_idx);
        enc.set_bytes(4, &b);
        enc.set_bytes(5, &d);
        enc.dispatch_threads((b * d, 1, 1), (256, 1, 1));
    }

    /// Unified batched forward pass used by both Prefill (B <= 64) and Speculative Verify (B <= 8).
    pub fn forward_batch_ex(&mut self, tokens: &[u32], mode: BatchMode) -> (Vec<u32>, f64) {
        let (compute_last_logits, record_taps, is_verify) = match mode {
            BatchMode::Prefill {
                compute_last_logits,
                record_taps,
            } => (compute_last_logits, record_taps, false),
            BatchMode::Verify => (false, true, true),
        };
        let b_usize = tokens.len();
        assert!(b_usize >= 1 && b_usize <= MAX_PREFILL_BATCH);
        assert!(self.pos + b_usize <= self.config.max_ctx);
        if is_verify {
            assert!(b_usize <= 8, "Verify block size must be <= 8");
        }
        if !is_verify && !record_taps && (b_usize == 1 || !self.config.loop_f16) {
            let mut out_vec = Vec::new();
            let mut total_ms = 0.0;
            for (i, &t) in tokens.iter().enumerate() {
                let (o, ms) = self.forward_token(t, compute_last_logits && i + 1 == b_usize);
                total_ms += ms;
                if let Some(tok) = o {
                    out_vec.push(tok);
                }
            }
            return (out_vec, total_ms);
        }

        let b = b_usize as u32;
        let base_pos = self.pos as u32;
        let bd = (b_usize * D) as u32;
        let bd_bytes = b_usize * D * 4;
        self.prefill.token_ids.as_mut_slice::<u32>()[..b_usize].copy_from_slice(tokens);

        let cb = self.device.command_buffer();
        let enc = cb.compute_encoder();

        // 1. Embed + norm all B tokens
        {
            let dim = D as u32;
            let eps = EPS;
            enc.set_pipeline(&self.pipelines.embed_q8_0_norm_batch);
            enc.set_buffer(0, &self.weights_buf, self.token_embd.offset);
            enc.set_buffer(1, &self.weights_buf, self.token_embd_norm.offset);
            enc.set_buffer(2, &self.prefill.token_ids, 0);
            enc.set_buffer(3, &self.prefill.h, 0);
            enc.set_bytes(4, &dim);
            enc.set_bytes(5, &eps);
            enc.dispatch_threadgroups((b, 1, 1), (256, 1, 1));
        }

        let mut n_blocks: usize = 0;
        let mut loop_n_blocks: usize = 0;
        let mut n_bank: usize = 0;

        for v in 0..N_VISITS {
            let (l, pass) = visit_map(v);
            let layer = &self.layers[l];
            let cache = &self.caches[v];

            if l == LOOP_START {
                if pass == 0 {
                    self.enc_vec_copy(&enc, &self.prefill.h, 0, &self.prefill.loop_in, 0, bd);
                    loop_n_blocks = n_blocks;
                } else {
                    n_bank = n_blocks - (loop_n_blocks + 1);
                    for bi in 0..n_bank {
                        self.enc_vec_copy(
                            &enc,
                            &self.prefill.blocks,
                            (loop_n_blocks + 1 + bi) * bd_bytes,
                            &self.prefill.bank,
                            bi * bd_bytes,
                            bd,
                        );
                    }
                    self.enc_rms_norm_batch(
                        &enc,
                        &self.prefill.h,
                        0,
                        None,
                        &self.prefill.bank_partial,
                        0,
                        b,
                    );
                    self.enc_vec_copy(&enc, &self.prefill.loop_in, 0, &self.prefill.h, 0, bd);
                    n_blocks = loop_n_blocks;
                }
            }

            // DSpark taps: hidden state entering visits 5, 23, 41
            if record_taps {
                match v {
                    5 => self.enc_save_tap(&enc, &self.prefill.h, base_pos, 0, b),
                    23 => self.enc_save_tap(&enc, &self.prefill.h, base_pos, 1, b),
                    41 => self.enc_save_tap(&enc, &self.prefill.h, base_pos, 2, b),
                    _ => {}
                }
            }

            self.enc_rms_norm_batch(&enc, &self.prefill.h, 0, None, &self.prefill.normed, 0, b);

            let messaged = pass > 0;
            if messaged {
                let lw = layer.loop_w.as_ref().unwrap();
                self.enc_depth_attn_batch(
                    &enc,
                    &self.prefill.bank,
                    &self.prefill.bank_partial,
                    lw.msg_query,
                    &self.prefill.messages,
                    n_bank as u32,
                    4,
                    b,
                );
            }

            let qkv_distinct = layer.is_global || messaged;
            if let Some(aq) = layer.attn_res_query {
                let nq = if layer.is_global { 3 } else { 1 };
                self.enc_depth_attn_batch(
                    &enc,
                    &self.prefill.blocks,
                    &self.prefill.normed,
                    aq,
                    &self.prefill.attn_in,
                    n_blocks as u32,
                    nq,
                    b,
                );
            } else {
                self.enc_vec_copy(&enc, &self.prefill.h, 0, &self.prefill.attn_in, 0, bd);
            }

            if !qkv_distinct {
                self.enc_rms_norm_batch(
                    &enc,
                    &self.prefill.attn_in,
                    0,
                    Some(layer.in_norm[0]),
                    &self.prefill.qkv_normed,
                    0,
                    b,
                );
            } else {
                for i in 0..3 {
                    let src_off = if layer.is_global { i * bd_bytes } else { 0 };
                    if messaged {
                        let lw = layer.loop_w.as_ref().unwrap();
                        self.enc_message_gate_batch(
                            &enc,
                            lw,
                            i,
                            &self.prefill.attn_in,
                            src_off,
                            i * bd_bytes,
                            &self.prefill.gate_tmp,
                            0,
                            b,
                        );
                        self.enc_rms_norm_batch(
                            &enc,
                            &self.prefill.gate_tmp,
                            0,
                            Some(layer.in_norm[i]),
                            &self.prefill.qkv_normed,
                            i * bd_bytes,
                            b,
                        );
                    } else {
                        self.enc_rms_norm_batch(
                            &enc,
                            &self.prefill.attn_in,
                            src_off,
                            Some(layer.in_norm[i]),
                            &self.prefill.qkv_normed,
                            i * bd_bytes,
                            b,
                        );
                    }
                }
            }

            let q_in_off = 0usize;
            let k_in_off = if qkv_distinct { bd_bytes } else { 0 };
            let v_in_off = if qkv_distinct { 2 * bd_bytes } else { 0 };

            if self.config.fast_verify && b <= 8 {
                let k_dim = D as u32;
                enc.set_pipeline(&self.pipelines.q8_0_matmul_qkvgrs_verify8);
                enc.set_buffer(0, &self.weights_buf, layer.attn_q.offset);
                enc.set_buffer(1, &self.weights_buf, layer.attn_gate.offset);
                enc.set_buffer(2, &self.weights_buf, layer.attn_r.offset);
                enc.set_buffer(3, &self.weights_buf, layer.attn_sink.offset);
                enc.set_buffer(4, &self.weights_buf, layer.attn_k.offset);
                enc.set_buffer(5, &self.weights_buf, layer.attn_v.offset);
                enc.set_buffer(6, &self.prefill.qkv_normed, q_in_off);
                enc.set_buffer(7, &self.prefill.qkv_normed, k_in_off);
                enc.set_buffer(8, &self.prefill.qkv_normed, v_in_off);
                enc.set_buffer(9, &self.prefill.q, 0);
                enc.set_buffer(10, &self.prefill.gate, 0);
                enc.set_buffer(11, &self.prefill.r, 0);
                enc.set_buffer(12, &self.prefill.sinks, 0);
                enc.set_buffer(13, &self.prefill.k, 0);
                enc.set_buffer(14, &self.prefill.v, 0);
                enc.set_bytes(15, &b);
                enc.set_bytes(16, &k_dim);
                enc.dispatch_threadgroups((2150, 1, 1), (64, 1, 1));
            } else {
                self.enc_q8_matmul_batch(
                    &enc,
                    layer.attn_q,
                    &self.prefill.qkv_normed,
                    q_in_off,
                    &self.prefill.q,
                    0,
                    b,
                    Q_DIM as u32,
                    D as u32,
                );
                self.enc_q8_matmul_batch(
                    &enc,
                    layer.attn_k,
                    &self.prefill.qkv_normed,
                    k_in_off,
                    &self.prefill.k,
                    0,
                    b,
                    KV_DIM as u32,
                    D as u32,
                );
                self.enc_q8_matmul_batch(
                    &enc,
                    layer.attn_v,
                    &self.prefill.qkv_normed,
                    v_in_off,
                    &self.prefill.v,
                    0,
                    b,
                    KV_DIM as u32,
                    D as u32,
                );
                self.enc_q8_matmul_batch(
                    &enc,
                    layer.attn_r,
                    &self.prefill.qkv_normed,
                    q_in_off,
                    &self.prefill.r,
                    0,
                    b,
                    REL_DIM as u32,
                    D as u32,
                );
                self.enc_q8_matmul_batch(
                    &enc,
                    layer.attn_gate,
                    &self.prefill.qkv_normed,
                    q_in_off,
                    &self.prefill.gate,
                    0,
                    b,
                    Q_DIM as u32,
                    D as u32,
                );
                self.enc_q8_matmul_batch(
                    &enc,
                    layer.attn_sink,
                    &self.prefill.qkv_normed,
                    q_in_off,
                    &self.prefill.sinks,
                    0,
                    b,
                    N_HEADS as u32,
                    D as u32,
                );
            }

            if !layer.is_global {
                let c = KV_DIM as u32;
                if is_verify {
                    enc.set_pipeline(&self.pipelines.short_conv_static_verify);
                    enc.set_buffer(0, &self.prefill.k, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.attn_k_conv.offset);
                    enc.set_buffer(2, &cache.k_conv, 0);
                    enc.set_buffer(3, &cache.k_conv_hist, 0);
                    enc.set_buffer(4, &self.prefill.k_conved, 0);
                    enc.set_bytes(5, &b);
                    enc.set_bytes(6, &c);
                    enc.dispatch_threads((c, 1, 1), (256, 1, 1));
                    enc.set_buffer(0, &self.prefill.v, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.attn_v_conv.offset);
                    enc.set_buffer(2, &cache.v_conv, 0);
                    enc.set_buffer(3, &cache.v_conv_hist, 0);
                    enc.set_buffer(4, &self.prefill.v_conved, 0);
                    enc.set_bytes(5, &b);
                    enc.set_bytes(6, &c);
                    enc.dispatch_threads((c, 1, 1), (256, 1, 1));
                } else {
                    self.enc_short_conv_static_batch(
                        &enc,
                        &self.prefill.k,
                        layer.attn_k_conv.offset,
                        &cache.k_conv,
                        &self.prefill.k_conved,
                        b,
                        c,
                    );
                    self.enc_short_conv_static_batch(
                        &enc,
                        &self.prefill.v,
                        layer.attn_v_conv.offset,
                        &cache.v_conv,
                        &self.prefill.v_conved,
                        b,
                        c,
                    );
                }
            } else {
                self.enc_q8_matmul_batch(
                    &enc,
                    layer.attn_k_conv_proj.unwrap(),
                    &self.prefill.qkv_normed,
                    k_in_off,
                    &self.prefill.k_dyn,
                    0,
                    b,
                    32,
                    D as u32,
                );
                self.enc_q8_matmul_batch(
                    &enc,
                    layer.attn_v_conv_proj.unwrap(),
                    &self.prefill.qkv_normed,
                    v_in_off,
                    &self.prefill.v_dyn,
                    0,
                    b,
                    32,
                    D as u32,
                );
                let c = KV_DIM as u32;
                let hd = HEAD_DIM as u32;
                if is_verify {
                    enc.set_pipeline(&self.pipelines.short_conv_dynamic_verify);
                    enc.set_buffer(0, &self.prefill.k, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.attn_k_conv.offset);
                    enc.set_buffer(2, &self.prefill.k_dyn, 0);
                    enc.set_buffer(3, &cache.k_conv, 0);
                    enc.set_buffer(4, &cache.k_conv_hist, 0);
                    enc.set_buffer(5, &self.prefill.k_conved, 0);
                    enc.set_bytes(6, &b);
                    enc.set_bytes(7, &c);
                    enc.set_bytes(8, &hd);
                    enc.dispatch_threads((c, 1, 1), (256, 1, 1));
                    enc.set_buffer(0, &self.prefill.v, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.attn_v_conv.offset);
                    enc.set_buffer(2, &self.prefill.v_dyn, 0);
                    enc.set_buffer(3, &cache.v_conv, 0);
                    enc.set_buffer(4, &cache.v_conv_hist, 0);
                    enc.set_buffer(5, &self.prefill.v_conved, 0);
                    enc.set_bytes(6, &b);
                    enc.set_bytes(7, &c);
                    enc.set_bytes(8, &hd);
                    enc.dispatch_threads((c, 1, 1), (256, 1, 1));
                } else {
                    self.enc_short_conv_dynamic_batch(
                        &enc,
                        &self.prefill.k,
                        layer.attn_k_conv.offset,
                        &self.prefill.k_dyn,
                        &cache.k_conv,
                        &self.prefill.k_conved,
                        b,
                        c,
                        hd,
                    );
                    self.enc_short_conv_dynamic_batch(
                        &enc,
                        &self.prefill.v,
                        layer.attn_v_conv.offset,
                        &self.prefill.v_dyn,
                        &cache.v_conv,
                        &self.prefill.v_conved,
                        b,
                        c,
                        hd,
                    );
                }
            }

            let is_sl: u32 = if cache.is_sliding { 1 } else { 0 };
            let win = SLIDING_WINDOW as u32;
            let rext = REL_EXTENT as u32;
            {
                enc.set_pipeline(&self.pipelines.clip_qkr_vnorm_kv_batch);
                enc.set_buffer(0, &self.prefill.q, 0);
                enc.set_buffer(1, &self.weights_buf, layer.attn_q_clip.offset);
                enc.set_buffer(2, &self.prefill.r, 0);
                enc.set_buffer(3, &self.weights_buf, layer.attn_rel_clip.offset);
                enc.set_buffer(4, &self.prefill.k_conved, 0);
                enc.set_buffer(5, &self.prefill.v_conved, 0);
                enc.set_buffer(6, &cache.k_cache, 0);
                enc.set_buffer(7, &cache.v_cache, 0);
                enc.set_bytes(8, &base_pos);
                enc.set_bytes(9, &is_sl);
                enc.set_bytes(10, &win);
                enc.dispatch_threadgroups((56, b, 1), (128, 1, 1));
            }

            {
                if b_usize <= 8 && base_pos >= 256 {
                    let n_splits: u32 = 16;
                    enc.set_pipeline(&self.pipelines.inkling2_attn_verify_splitk_s1);
                    enc.set_buffer(0, &self.prefill.q, 0);
                    enc.set_buffer(1, &cache.k_cache, 0);
                    enc.set_buffer(2, &cache.v_cache, 0);
                    enc.set_buffer(3, &self.prefill.r, 0);
                    enc.set_buffer(4, &self.weights_buf, layer.attn_rel_bias.offset);
                    enc.set_buffer(5, &self.prefill.verify_part_o, 0);
                    enc.set_buffer(6, &self.prefill.verify_part_m, 0);
                    enc.set_buffer(7, &self.prefill.verify_part_l, 0);
                    enc.set_bytes(8, &base_pos);
                    enc.set_bytes(9, &is_sl);
                    enc.set_bytes(10, &win);
                    enc.set_bytes(11, &rext);
                    enc.set_bytes(12, &n_splits);
                    enc.dispatch_threadgroups((N_HEADS as u32, b, n_splits), (32, 1, 1));

                    enc.set_pipeline(&self.pipelines.inkling2_attn_verify_splitk_s2);
                    enc.set_buffer(0, &self.prefill.verify_part_o, 0);
                    enc.set_buffer(1, &self.prefill.verify_part_m, 0);
                    enc.set_buffer(2, &self.prefill.verify_part_l, 0);
                    enc.set_buffer(3, &self.prefill.sinks, 0);
                    enc.set_buffer(4, &self.prefill.gate, 0);
                    enc.set_buffer(5, &self.prefill.attn_out, 0);
                    enc.set_bytes(6, &n_splits);
                    enc.dispatch_threadgroups((N_HEADS as u32, b, 1), (32, 1, 1));
                } else if self.config.mma_prefill && b >= 256 {
                    enc.set_pipeline(&self.pipelines.inkling2_attn_prefill_mma);
                    enc.set_buffer(0, &self.prefill.q, 0);
                    enc.set_buffer(1, &cache.k_cache, 0);
                    enc.set_buffer(2, &cache.v_cache, 0);
                    enc.set_buffer(3, &self.prefill.r, 0);
                    enc.set_buffer(4, &self.weights_buf, layer.attn_rel_bias.offset);
                    enc.set_buffer(5, &self.prefill.sinks, 0);
                    enc.set_buffer(6, &self.prefill.gate, 0);
                    enc.set_buffer(7, &self.prefill.attn_out, 0);
                    enc.set_bytes(8, &base_pos);
                    enc.set_bytes(9, &is_sl);
                    enc.set_bytes(10, &win);
                    enc.set_bytes(11, &rext);
                    enc.set_bytes(12, &b);
                    enc.dispatch_threadgroups((N_HEADS as u32, (b + 15) / 16, 1), (128, 1, 1));
                } else if b >= 4 {
                    enc.set_pipeline(&self.pipelines.inkling2_attn_prefill_gqa);
                    enc.set_buffer(0, &self.prefill.q, 0);
                    enc.set_buffer(1, &cache.k_cache, 0);
                    enc.set_buffer(2, &cache.v_cache, 0);
                    enc.set_buffer(3, &self.prefill.r, 0);
                    enc.set_buffer(4, &self.weights_buf, layer.attn_rel_bias.offset);
                    enc.set_buffer(5, &self.prefill.sinks, 0);
                    enc.set_buffer(6, &self.prefill.gate, 0);
                    enc.set_buffer(7, &self.prefill.attn_out, 0);
                    enc.set_bytes(8, &b);
                    enc.set_bytes(9, &base_pos);
                    enc.set_bytes(10, &is_sl);
                    enc.set_bytes(11, &win);
                    enc.set_bytes(12, &rext);
                    enc.dispatch_threadgroups((N_KV_HEADS as u32, (b + 3) / 4, 1), (128, 1, 1));
                } else {
                    enc.set_pipeline(&self.pipelines.inkling2_attn_prefill_batch);
                    enc.set_buffer(0, &self.prefill.q, 0);
                    enc.set_buffer(1, &cache.k_cache, 0);
                    enc.set_buffer(2, &cache.v_cache, 0);
                    enc.set_buffer(3, &self.prefill.r, 0);
                    enc.set_buffer(4, &self.weights_buf, layer.attn_rel_bias.offset);
                    enc.set_buffer(5, &self.prefill.sinks, 0);
                    enc.set_buffer(6, &self.prefill.gate, 0);
                    enc.set_buffer(7, &self.prefill.attn_out, 0);
                    enc.set_bytes(8, &base_pos);
                    enc.set_bytes(9, &is_sl);
                    enc.set_bytes(10, &win);
                    enc.set_bytes(11, &rext);
                    enc.dispatch_threadgroups((N_HEADS as u32, b, 1), (32, 1, 1));
                }
            }

            self.enc_q8_matmul_batch(
                &enc,
                layer.attn_o,
                &self.prefill.attn_out,
                0,
                &self.prefill.o_proj,
                0,
                b,
                D as u32,
                Q_DIM as u32,
            );
            {
                let c = D as u32;
                if is_verify {
                    enc.set_pipeline(&self.pipelines.short_conv_static_verify);
                    enc.set_buffer(0, &self.prefill.o_proj, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.attn_post_conv.offset);
                    enc.set_buffer(2, &cache.a_conv, 0);
                    enc.set_buffer(3, &cache.a_conv_hist, 0);
                    enc.set_buffer(4, &self.prefill.o_conved, 0);
                    enc.set_bytes(5, &b);
                    enc.set_bytes(6, &c);
                    enc.dispatch_threads((c, 1, 1), (256, 1, 1));
                } else {
                    self.enc_short_conv_static_batch(
                        &enc,
                        &self.prefill.o_proj,
                        layer.attn_post_conv.offset,
                        &cache.a_conv,
                        &self.prefill.o_conved,
                        b,
                        c,
                    );
                }
            }
            if layer.is_boundary {
                self.enc_vec_copy(
                    &enc,
                    &self.prefill.normed,
                    0,
                    &self.prefill.blocks,
                    n_blocks * bd_bytes,
                    bd,
                );
                n_blocks += 1;
                self.enc_vec_copy(
                    &enc,
                    &self.prefill.o_conved,
                    0,
                    &self.prefill.residual,
                    0,
                    bd,
                );
            } else {
                self.enc_vec_add(
                    &enc,
                    &self.prefill.h,
                    &self.prefill.o_conved,
                    &self.prefill.residual,
                    bd,
                );
            }

            self.enc_rms_norm_batch(
                &enc,
                &self.prefill.residual,
                0,
                None,
                &self.prefill.res_normed,
                0,
                b,
            );
            self.enc_depth_attn_batch(
                &enc,
                &self.prefill.blocks,
                &self.prefill.res_normed,
                layer.ffn_res_query,
                &self.prefill.mlp_in,
                n_blocks as u32,
                1,
                b,
            );
            if messaged {
                let lw = layer.loop_w.as_ref().unwrap();
                self.enc_message_gate_batch(
                    &enc,
                    lw,
                    3,
                    &self.prefill.mlp_in,
                    0,
                    3 * bd_bytes,
                    &self.prefill.gate_tmp,
                    0,
                    b,
                );
                self.enc_rms_norm_batch(
                    &enc,
                    &self.prefill.gate_tmp,
                    0,
                    Some(layer.ffn_norm),
                    &self.prefill.mlp_normed,
                    0,
                    b,
                );
            } else {
                self.enc_rms_norm_batch(
                    &enc,
                    &self.prefill.mlp_in,
                    0,
                    Some(layer.ffn_norm),
                    &self.prefill.mlp_normed,
                    0,
                    b,
                );
            }

            // Router + Top-8
            {
                let n_exp = N_EXPERTS as u32;
                let k = D as u32;
                if self.config.mma_prefill && b >= 32 {
                    if let Some(pso) = self.pipelines.f32_matmul_nax.as_ref() {
                        enc.set_pipeline(pso);
                        enc.set_buffer(0, &self.weights_buf, layer.ffn_gate_inp.offset);
                        enc.set_buffer(1, &self.prefill.mlp_normed, 0);
                        enc.set_buffer(2, &self.prefill.router_logits, 0);
                        enc.set_bytes(3, &b);
                        enc.set_bytes(4, &n_exp);
                        enc.set_bytes(5, &k);
                        enc.dispatch_threadgroups(
                            ((n_exp + 63) / 64, (b + 63) / 64, 1),
                            (128, 1, 1),
                        );
                    } else {
                        enc.set_pipeline(&self.pipelines.f32_matmul_mma);
                        enc.set_buffer(0, &self.weights_buf, layer.ffn_gate_inp.offset);
                        enc.set_buffer(1, &self.prefill.mlp_normed, 0);
                        enc.set_buffer(2, &self.prefill.router_logits, 0);
                        enc.set_bytes(3, &b);
                        enc.set_bytes(4, &n_exp);
                        enc.set_bytes(5, &k);
                        enc.dispatch_threadgroups(
                            ((n_exp + 31) / 32, (b + 31) / 32, 1),
                            (128, 1, 1),
                        );
                    }
                } else if self.config.mma_prefill && b >= 256 {
                    enc.set_pipeline(&self.pipelines.f32_matmul_mma);
                    enc.set_buffer(0, &self.weights_buf, layer.ffn_gate_inp.offset);
                    enc.set_buffer(1, &self.prefill.mlp_normed, 0);
                    enc.set_buffer(2, &self.prefill.router_logits, 0);
                    enc.set_bytes(3, &b);
                    enc.set_bytes(4, &n_exp);
                    enc.set_bytes(5, &k);
                    enc.dispatch_threadgroups(((n_exp + 31) / 32, (b + 31) / 32, 1), (128, 1, 1));
                } else {
                    enc.set_pipeline(&self.pipelines.f32_matmul_batch);
                    enc.set_buffer(0, &self.weights_buf, layer.ffn_gate_inp.offset);
                    enc.set_buffer(1, &self.prefill.mlp_normed, 0);
                    enc.set_buffer(2, &self.prefill.router_logits, 0);
                    enc.set_bytes(3, &b);
                    enc.set_bytes(4, &n_exp);
                    enc.set_bytes(5, &k);
                    enc.dispatch_threadgroups(((n_exp + 3) / 4, b, 1), (128, 1, 1));
                }

                let rs = ROUTE_SCALE;
                enc.set_pipeline(&self.pipelines.moe_route_top8_batch);
                enc.set_buffer(0, &self.prefill.router_logits, 0);
                enc.set_buffer(1, &self.weights_buf, layer.exp_probs_b.offset);
                enc.set_buffer(2, &self.prefill.top_idx, 0);
                enc.set_buffer(3, &self.prefill.top_weights, 0);
                enc.set_bytes(4, &rs);
                enc.dispatch_threadgroups((b, 1, 1), (128, 1, 1));
            }

            // Expert-Grouped MoE Gate+Up+SiTU & Down+Combine
            {
                enc.set_pipeline(&self.pipelines.moe_group_experts);
                enc.set_buffer(0, &self.prefill.top_idx, 0);
                enc.set_buffer(1, &self.prefill.top_weights, 0);
                enc.set_buffer(2, &self.prefill.exp_counts, 0);
                enc.set_buffer(3, &self.prefill.exp_offsets, 0);
                enc.set_buffer(4, &self.prefill.sorted_tokens, 0);
                enc.set_buffer(5, &self.prefill.sorted_kslots, 0);
                enc.set_buffer(6, &self.prefill.sorted_weights, 0);
                enc.set_bytes(7, &b);
                enc.dispatch_threadgroups((1, 1, 1), (128, 1, 1));

                let inter = INTER as u32;
                let k = D as u32;
                let gc = GATE_CAP;
                let uc = UP_CAP;
                let d = D as u32;
                if self.config.mma_prefill && b >= 64 {
                    let gu_nax = if layer.ffn_gate_up_exps.is_iq4nl {
                        self.pipelines.moe_gate_up_situ_nax_iq4_nl.as_ref()
                    } else if layer.ffn_gate_up_exps.is_q4 {
                        self.pipelines.moe_gate_up_situ_nax_q4_0.as_ref()
                    } else {
                        self.pipelines.moe_gate_up_situ_nax.as_ref()
                    };
                    if let Some(pso) = gu_nax {
                        enc.set_pipeline(pso);
                        enc.set_buffer(0, &self.weights_buf, layer.ffn_gate_up_exps.offset);
                        enc.set_buffer(1, &self.prefill.mlp_normed, 0);
                        enc.set_buffer(2, &self.prefill.exp_counts, 0);
                        enc.set_buffer(3, &self.prefill.exp_offsets, 0);
                        enc.set_buffer(4, &self.prefill.sorted_tokens, 0);
                        enc.set_buffer(5, &self.prefill.sorted_kslots, 0);
                        enc.set_buffer(6, &self.prefill.moe_act, 0);
                        enc.set_bytes(7, &inter);
                        enc.set_bytes(8, &k);
                        enc.set_bytes(9, &gc);
                        enc.set_bytes(10, &uc);
                        enc.dispatch_threadgroups(
                            ((inter + 63) / 64, N_EXPERTS as u32, 1),
                            (128, 1, 1),
                        );
                    } else {
                        if layer.ffn_gate_up_exps.is_iq4nl {
                            enc.set_pipeline(&self.pipelines.moe_gate_up_situ_mma_iq4_nl);
                        } else if layer.ffn_gate_up_exps.is_q4 {
                            enc.set_pipeline(&self.pipelines.moe_gate_up_situ_mma_q4_0);
                        } else {
                            enc.set_pipeline(&self.pipelines.moe_gate_up_situ_mma);
                        }
                        enc.set_buffer(0, &self.weights_buf, layer.ffn_gate_up_exps.offset);
                        enc.set_buffer(1, &self.prefill.mlp_normed, 0);
                        enc.set_buffer(2, &self.prefill.exp_counts, 0);
                        enc.set_buffer(3, &self.prefill.exp_offsets, 0);
                        enc.set_buffer(4, &self.prefill.sorted_tokens, 0);
                        enc.set_buffer(5, &self.prefill.sorted_kslots, 0);
                        enc.set_buffer(6, &self.prefill.moe_act, 0);
                        enc.set_bytes(7, &inter);
                        enc.set_bytes(8, &k);
                        enc.set_bytes(9, &gc);
                        enc.set_bytes(10, &uc);
                        enc.dispatch_threadgroups(
                            ((inter + 31) / 32, N_EXPERTS as u32, 1),
                            (128, 1, 1),
                        );
                    }

                    let dn_nax = if layer.ffn_down_exps.is_iq4nl {
                        self.pipelines.moe_down_nax_iq4_nl.as_ref()
                    } else if layer.ffn_down_exps.is_q4 {
                        self.pipelines.moe_down_nax_q4_0.as_ref()
                    } else {
                        self.pipelines.moe_down_nax.as_ref()
                    };
                    if let Some(pso) = dn_nax {
                        enc.set_pipeline(pso);
                        enc.set_buffer(0, &self.weights_buf, layer.ffn_down_exps.offset);
                        enc.set_buffer(1, &self.prefill.moe_act, 0);
                        enc.set_buffer(2, &self.prefill.exp_counts, 0);
                        enc.set_buffer(3, &self.prefill.exp_offsets, 0);
                        enc.set_buffer(4, &self.prefill.sorted_tokens, 0);
                        enc.set_buffer(5, &self.prefill.sorted_kslots, 0);
                        enc.set_buffer(6, &self.prefill.sorted_weights, 0);
                        enc.set_buffer(7, &self.prefill.moe_partials, 0);
                        enc.set_bytes(8, &d);
                        enc.set_bytes(9, &inter);
                        enc.dispatch_threadgroups(
                            ((d + 63) / 64, N_EXPERTS as u32, 1),
                            (128, 1, 1),
                        );
                    } else {
                        if layer.ffn_down_exps.is_iq4nl {
                            enc.set_pipeline(&self.pipelines.moe_down_mma_iq4_nl);
                        } else if layer.ffn_down_exps.is_q4 {
                            enc.set_pipeline(&self.pipelines.moe_down_mma_q4_0);
                        } else {
                            enc.set_pipeline(&self.pipelines.moe_down_mma);
                        }
                        enc.set_buffer(0, &self.weights_buf, layer.ffn_down_exps.offset);
                        enc.set_buffer(1, &self.prefill.moe_act, 0);
                        enc.set_buffer(2, &self.prefill.exp_counts, 0);
                        enc.set_buffer(3, &self.prefill.exp_offsets, 0);
                        enc.set_buffer(4, &self.prefill.sorted_tokens, 0);
                        enc.set_buffer(5, &self.prefill.sorted_kslots, 0);
                        enc.set_buffer(6, &self.prefill.sorted_weights, 0);
                        enc.set_buffer(7, &self.prefill.moe_partials, 0);
                        enc.set_bytes(8, &d);
                        enc.set_bytes(9, &inter);
                        enc.dispatch_threadgroups(
                            ((d + 31) / 32, N_EXPERTS as u32, 1),
                            (128, 1, 1),
                        );
                    }
                } else {
                    if layer.ffn_gate_up_exps.is_iq4nl {
                        enc.set_pipeline(&self.pipelines.moe_gate_up_situ_grouped_iq4_nl);
                    } else if layer.ffn_gate_up_exps.is_q4 {
                        enc.set_pipeline(&self.pipelines.moe_gate_up_situ_grouped_q4_0);
                    } else {
                        enc.set_pipeline(&self.pipelines.moe_gate_up_situ_grouped);
                    }
                    enc.set_buffer(0, &self.weights_buf, layer.ffn_gate_up_exps.offset);
                    enc.set_buffer(1, &self.prefill.mlp_normed, 0);
                    enc.set_buffer(2, &self.prefill.exp_counts, 0);
                    enc.set_buffer(3, &self.prefill.exp_offsets, 0);
                    enc.set_buffer(4, &self.prefill.sorted_tokens, 0);
                    enc.set_buffer(5, &self.prefill.sorted_kslots, 0);
                    enc.set_buffer(6, &self.prefill.moe_act, 0);
                    enc.set_bytes(7, &inter);
                    enc.set_bytes(8, &k);
                    enc.set_bytes(9, &gc);
                    enc.set_bytes(10, &uc);
                    enc.dispatch_threadgroups(((inter + 3) / 4, N_EXPERTS as u32, 1), (64, 1, 1));

                    if layer.ffn_down_exps.is_iq4nl {
                        enc.set_pipeline(&self.pipelines.moe_down_grouped_iq4_nl);
                    } else if layer.ffn_down_exps.is_q4 {
                        enc.set_pipeline(&self.pipelines.moe_down_grouped_q4_0);
                    } else {
                        enc.set_pipeline(&self.pipelines.moe_down_grouped);
                    }
                    enc.set_buffer(0, &self.weights_buf, layer.ffn_down_exps.offset);
                    enc.set_buffer(1, &self.prefill.moe_act, 0);
                    enc.set_buffer(2, &self.prefill.exp_counts, 0);
                    enc.set_buffer(3, &self.prefill.exp_offsets, 0);
                    enc.set_buffer(4, &self.prefill.sorted_tokens, 0);
                    enc.set_buffer(5, &self.prefill.sorted_kslots, 0);
                    enc.set_buffer(6, &self.prefill.sorted_weights, 0);
                    enc.set_buffer(7, &self.prefill.moe_partials, 0);
                    enc.set_bytes(8, &d);
                    enc.set_bytes(9, &inter);
                    enc.dispatch_threadgroups(((d + 7) / 8, N_EXPERTS as u32, 1), (64, 1, 1));
                }

                enc.set_pipeline(&self.pipelines.moe_reduce_8);
                enc.set_buffer(0, &self.prefill.moe_partials, 0);
                enc.set_buffer(1, &self.prefill.moe_out, 0);
                enc.set_bytes(2, &b);
                enc.set_bytes(3, &d);
                enc.dispatch_threads((b * d, 1, 1), (256, 1, 1));
            }

            // ffn_post_conv + residual add -> h
            {
                let c = D as u32;
                if is_verify {
                    enc.set_pipeline(&self.pipelines.short_conv_static_verify);
                    enc.set_buffer(0, &self.prefill.moe_out, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.ffn_post_conv.offset);
                    enc.set_buffer(2, &cache.m_conv, 0);
                    enc.set_buffer(3, &cache.m_conv_hist, 0);
                    enc.set_buffer(4, &self.prefill.mlp_conved, 0);
                    enc.set_bytes(5, &b);
                    enc.set_bytes(6, &c);
                    enc.dispatch_threads((c, 1, 1), (256, 1, 1));
                } else {
                    self.enc_short_conv_static_batch(
                        &enc,
                        &self.prefill.moe_out,
                        layer.ffn_post_conv.offset,
                        &cache.m_conv,
                        &self.prefill.mlp_conved,
                        b,
                        c,
                    );
                }
            }
            self.enc_vec_add(
                &enc,
                &self.prefill.residual,
                &self.prefill.mlp_conved,
                &self.prefill.h,
                bd,
            );
        }

        if record_taps || is_verify {
            // Compute final depth_attn + output_norm for ALL B tokens (needed for tap 3 & verify!)
            self.enc_rms_norm_batch(&enc, &self.prefill.h, 0, None, &self.prefill.normed, 0, b);
            self.enc_depth_attn_batch(
                &enc,
                &self.prefill.blocks,
                &self.prefill.normed,
                self.output_res_query,
                &self.prefill.mlp_in,
                n_blocks as u32,
                1,
                b,
            );
            self.enc_rms_norm_batch(
                &enc,
                &self.prefill.mlp_in,
                0,
                Some(self.output_norm),
                &self.prefill.mlp_normed,
                0,
                b,
            );
            if record_taps {
                self.enc_save_tap(&enc, &self.prefill.mlp_normed, base_pos, 3, b);
            }
            if is_verify {
                let n_vocab = VOCAB_UNPADDED as u32;
                self.enc_q8_matmul_batch(
                    &enc,
                    self.output_weight,
                    &self.prefill.mlp_normed,
                    0,
                    &self.prefill.verify_logits,
                    0,
                    b,
                    n_vocab,
                    D as u32,
                );
                let total_v = b * n_vocab;
                let cap: f32 = 30.0;
                enc.set_pipeline(&self.pipelines.logit_softcap);
                enc.set_buffer(0, &self.prefill.verify_logits, 0);
                enc.set_bytes(1, &total_v);
                enc.set_bytes(2, &cap);
                enc.dispatch_threads(((total_v + 3) / 4, 1, 1), (256, 1, 1));
                enc.set_pipeline(&self.pipelines.argmax_batch);
                enc.set_buffer(0, &self.prefill.verify_logits, 0);
                enc.set_buffer(1, &self.prefill.verify_tokens, 0);
                enc.set_bytes(2, &n_vocab);
                enc.set_bytes(3, &n_vocab);
                enc.dispatch_threadgroups((b, 1, 1), (256, 1, 1));
            } else if compute_last_logits {
                let last_t = b_usize - 1;
                self.enc_q8_matvec(
                    &enc,
                    self.output_weight,
                    &self.prefill.mlp_normed,
                    last_t * D * 4,
                    &self.scratch.logits,
                    0,
                    VOCAB_UNPADDED as u32,
                    D as u32,
                );
                let n_vocab = VOCAB_UNPADDED as u32;
                let cap: f32 = 30.0;
                enc.set_pipeline(&self.pipelines.logit_softcap);
                enc.set_buffer(0, &self.scratch.logits, 0);
                enc.set_bytes(1, &n_vocab);
                enc.set_bytes(2, &cap);
                enc.dispatch_threads(((n_vocab + 3) / 4, 1, 1), (256, 1, 1));
                enc.set_pipeline(&self.pipelines.argmax_stage1);
                enc.set_buffer(0, &self.scratch.logits, 0);
                enc.set_buffer(1, &self.scratch.argmax_val, 0);
                enc.set_buffer(2, &self.scratch.argmax_idx, 0);
                enc.set_bytes(3, &n_vocab);
                enc.dispatch_threadgroups((256, 1, 1), (256, 1, 1));
                let cnt = 256u32;
                enc.set_pipeline(&self.pipelines.argmax_stage2);
                enc.set_buffer(0, &self.scratch.argmax_val, 0);
                enc.set_buffer(1, &self.scratch.argmax_idx, 0);
                enc.set_buffer(2, &self.scratch.out_token, 0);
                enc.set_bytes(3, &cnt);
                enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
            }
        } else if compute_last_logits {
            let last_t = b_usize - 1;
            self.enc_vec_copy(
                &enc,
                &self.prefill.h,
                last_t * D * 4,
                &self.scratch.h,
                0,
                D as u32,
            );
            for bi in 0..n_blocks {
                self.enc_vec_copy(
                    &enc,
                    &self.prefill.blocks,
                    (bi * b_usize + last_t) * D * 4,
                    &self.scratch.blocks,
                    bi * D * 4,
                    D as u32,
                );
            }
            self.enc_rms_norm(&enc, &self.scratch.h, 0, None, &self.scratch.normed, 0);
            self.enc_depth_attn(
                &enc,
                &self.scratch.blocks,
                &self.scratch.normed,
                self.output_res_query,
                &self.scratch.mlp_in,
                n_blocks as u32,
                1,
            );
            self.enc_rms_norm(
                &enc,
                &self.scratch.mlp_in,
                0,
                Some(self.output_norm),
                &self.scratch.mlp_normed,
                0,
            );
            self.enc_q8_matvec(
                &enc,
                self.output_weight,
                &self.scratch.mlp_normed,
                0,
                &self.scratch.logits,
                0,
                VOCAB_UNPADDED as u32,
                D as u32,
            );

            let n_vocab = VOCAB_UNPADDED as u32;
            let cap: f32 = 30.0;
            enc.set_pipeline(&self.pipelines.logit_softcap);
            enc.set_buffer(0, &self.scratch.logits, 0);
            enc.set_bytes(1, &n_vocab);
            enc.set_bytes(2, &cap);
            enc.dispatch_threads(((n_vocab + 3) / 4, 1, 1), (256, 1, 1));

            enc.set_pipeline(&self.pipelines.argmax_stage1);
            enc.set_buffer(0, &self.scratch.logits, 0);
            enc.set_buffer(1, &self.scratch.argmax_val, 0);
            enc.set_buffer(2, &self.scratch.argmax_idx, 0);
            enc.set_bytes(3, &n_vocab);
            enc.dispatch_threadgroups((256, 1, 1), (256, 1, 1));

            let cnt = 256u32;
            enc.set_pipeline(&self.pipelines.argmax_stage2);
            enc.set_buffer(0, &self.scratch.argmax_val, 0);
            enc.set_buffer(1, &self.scratch.argmax_idx, 0);
            enc.set_buffer(2, &self.scratch.out_token, 0);
            enc.set_bytes(3, &cnt);
            enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
        }

        enc.end();
        let gpu_ms = cb.commit_and_wait();
        self.pos += b_usize;

        let out_tokens = if is_verify {
            self.prefill.verify_tokens.as_slice::<u32>()[..b_usize].to_vec()
        } else if compute_last_logits {
            vec![self.scratch.out_token.as_slice::<u32>()[0]]
        } else {
            Vec::new()
        };
        (out_tokens, gpu_ms)
    }
}

/// Lightweight in-RAM rollback checkpoint covering only the mutable state that
/// gets overwritten after `pos`: the 40 sliding-window K/V ring buffers (~200 MiB)
/// and the 48x4 short-conv states (~4.5 MiB). The 8 global attention KV caches
/// and DSpark `taps_buf` are append-only and stay completely intact up to `pos`.
pub struct SlidingCheckpoint {
    pub pos: usize,
    sliding_kv: Vec<u8>,
    conv_states: Vec<u8>,
}

impl Inkling2Engine {
    pub fn save_sliding_checkpoint(&self) -> SlidingCheckpoint {
        let pos = self.pos;
        let conv_kv_bytes = 3 * KV_DIM * 4;
        let conv_d_bytes = 3 * D * 4;
        let rows = pos.min(SLIDING_KV_CAP);
        let row_bytes = rows * KV_DIM * 2;
        let n_sliding = self.caches.iter().filter(|c| c.is_sliding).count();

        let mut sliding_kv = Vec::with_capacity(n_sliding * 2 * row_bytes);
        let mut conv_states =
            Vec::with_capacity(self.caches.len() * (2 * conv_kv_bytes + 2 * conv_d_bytes));

        for c in &self.caches {
            conv_states.extend_from_slice(&c.k_conv.as_slice::<u8>()[..conv_kv_bytes]);
            conv_states.extend_from_slice(&c.v_conv.as_slice::<u8>()[..conv_kv_bytes]);
            conv_states.extend_from_slice(&c.a_conv.as_slice::<u8>()[..conv_d_bytes]);
            conv_states.extend_from_slice(&c.m_conv.as_slice::<u8>()[..conv_d_bytes]);
            if c.is_sliding {
                sliding_kv.extend_from_slice(&c.k_cache.as_slice::<u8>()[..row_bytes]);
                sliding_kv.extend_from_slice(&c.v_cache.as_slice::<u8>()[..row_bytes]);
            }
        }
        SlidingCheckpoint {
            pos,
            sliding_kv,
            conv_states,
        }
    }

    pub fn restore_sliding_checkpoint(&mut self, cp: &SlidingCheckpoint) {
        let conv_kv_bytes = 3 * KV_DIM * 4;
        let conv_d_bytes = 3 * D * 4;
        let rows = cp.pos.min(SLIDING_KV_CAP);
        let row_bytes = rows * KV_DIM * 2;

        let mut coff = 0usize;
        let mut soff = 0usize;
        for c in &self.caches {
            c.k_conv.as_mut_slice::<u8>()[..conv_kv_bytes]
                .copy_from_slice(&cp.conv_states[coff..coff + conv_kv_bytes]);
            coff += conv_kv_bytes;
            c.v_conv.as_mut_slice::<u8>()[..conv_kv_bytes]
                .copy_from_slice(&cp.conv_states[coff..coff + conv_kv_bytes]);
            coff += conv_kv_bytes;
            c.a_conv.as_mut_slice::<u8>()[..conv_d_bytes]
                .copy_from_slice(&cp.conv_states[coff..coff + conv_d_bytes]);
            coff += conv_d_bytes;
            c.m_conv.as_mut_slice::<u8>()[..conv_d_bytes]
                .copy_from_slice(&cp.conv_states[coff..coff + conv_d_bytes]);
            coff += conv_d_bytes;

            if c.is_sliding {
                c.k_cache.as_mut_slice::<u8>()[..row_bytes]
                    .copy_from_slice(&cp.sliding_kv[soff..soff + row_bytes]);
                soff += row_bytes;
                c.v_cache.as_mut_slice::<u8>()[..row_bytes]
                    .copy_from_slice(&cp.sliding_kv[soff..soff + row_bytes]);
                soff += row_bytes;
            }
        }
        self.pos = cp.pos;
    }
}

impl Inkling2Engine {
    /// Roll back conv states & pos after a speculative verify of `b` tokens where `accepted` (1..=b) were kept!
    pub fn rollback_spec(&mut self, old_pos: usize, accepted: usize, b: usize) {
        self.pos = old_pos + accepted;
        if accepted == b {
            return; // All B tokens accepted! Conv states are already at prefix b-1!
        }
        let keep_idx = accepted - 1;
        let cb = self.device.command_buffer();
        let enc = cb.compute_encoder();
        for c in &self.caches {
            self.enc_vec_copy(
                &enc,
                &c.k_conv_hist,
                keep_idx * 3 * KV_DIM * 4,
                &c.k_conv,
                0,
                (3 * KV_DIM) as u32,
            );
            self.enc_vec_copy(
                &enc,
                &c.v_conv_hist,
                keep_idx * 3 * KV_DIM * 4,
                &c.v_conv,
                0,
                (3 * KV_DIM) as u32,
            );
            self.enc_vec_copy(
                &enc,
                &c.a_conv_hist,
                keep_idx * 3 * D * 4,
                &c.a_conv,
                0,
                (3 * D) as u32,
            );
            self.enc_vec_copy(
                &enc,
                &c.m_conv_hist,
                keep_idx * 3 * D * 4,
                &c.m_conv,
                0,
                (3 * D) as u32,
            );
        }
        enc.end();
        cb.commit_and_wait();
    }

    pub fn prefill_with_taps(&mut self, prompt_ids: &[u32], record_taps: bool) -> (u32, f64) {
        let chunk = self.config.prefill_batch.clamp(1, MAX_PREFILL_BATCH);
        let mut total_ms = 0.0;
        let mut next_tok = 0u32;
        let mut i = 0;
        while i < prompt_ids.len() {
            let end = (i + chunk).min(prompt_ids.len());
            let is_last = end == prompt_ids.len();
            let (out, ms) = self.forward_batch_ex(
                &prompt_ids[i..end],
                BatchMode::Prefill {
                    compute_last_logits: is_last,
                    record_taps,
                },
            );
            total_ms += ms;
            if let Some(&t) = out.first() {
                next_tok = t;
            }
            i = end;
        }
        (next_tok, total_ms)
    }

    pub fn prefill(&mut self, prompt_ids: &[u32]) -> (u32, f64) {
        self.prefill_with_taps(prompt_ids, false)
    }

    // =========================================================================
    // Multi-Slot Fanout API (Single-Session Concurrent Sub-Agents)
    // =========================================================================

    pub fn fork_slots(&mut self, n_slots: usize, suffix_cap: usize) -> f64 {
        assert!(n_slots >= 1 && n_slots <= MAX_PREFILL_BATCH);
        assert!(suffix_cap >= 1);

        let prefix_len = self.pos;
        let mut visits = Vec::with_capacity(N_VISITS);
        for v in 0..N_VISITS {
            let is_sliding = self.caches[v].is_sliding;
            let cap = if is_sliding {
                SLIDING_KV_CAP
            } else {
                suffix_cap
            };
            let kv_bytes = n_slots * cap * KV_DIM * 2;
            visits.push(FanoutVisitSlots {
                is_sliding,
                k_slots: self.device.new_private_buffer(kv_bytes),
                v_slots: self.device.new_private_buffer(kv_bytes),
                k_conv: self.device.new_private_buffer(n_slots * 3 * KV_DIM * 4),
                v_conv: self.device.new_private_buffer(n_slots * 3 * KV_DIM * 4),
                a_conv: self.device.new_private_buffer(n_slots * 3 * D * 4),
                m_conv: self.device.new_private_buffer(n_slots * 3 * D * 4),
            });
        }

        let cb = self.device.command_buffer();
        let enc = cb.compute_encoder();
        let sliding_f32_count = (SLIDING_KV_CAP * KV_DIM / 2) as u32;
        let sliding_slot_bytes = SLIDING_KV_CAP * KV_DIM * 2;
        for v in 0..N_VISITS {
            let parent = &self.caches[v];
            let slot_v = &visits[v];
            for s in 0..n_slots {
                self.enc_vec_copy(
                    &enc,
                    &parent.k_conv,
                    0,
                    &slot_v.k_conv,
                    s * 3 * KV_DIM * 4,
                    (3 * KV_DIM) as u32,
                );
                self.enc_vec_copy(
                    &enc,
                    &parent.v_conv,
                    0,
                    &slot_v.v_conv,
                    s * 3 * KV_DIM * 4,
                    (3 * KV_DIM) as u32,
                );
                self.enc_vec_copy(
                    &enc,
                    &parent.a_conv,
                    0,
                    &slot_v.a_conv,
                    s * 3 * D * 4,
                    (3 * D) as u32,
                );
                self.enc_vec_copy(
                    &enc,
                    &parent.m_conv,
                    0,
                    &slot_v.m_conv,
                    s * 3 * D * 4,
                    (3 * D) as u32,
                );
                if parent.is_sliding {
                    self.enc_vec_copy(
                        &enc,
                        &parent.k_cache,
                        0,
                        &slot_v.k_slots,
                        s * sliding_slot_bytes,
                        sliding_f32_count,
                    );
                    self.enc_vec_copy(
                        &enc,
                        &parent.v_cache,
                        0,
                        &slot_v.v_slots,
                        s * sliding_slot_bytes,
                        sliding_f32_count,
                    );
                }
            }
        }
        enc.end();
        let fork_ms = cb.commit_and_wait();

        let meta_cap = n_slots.max(MAX_PREFILL_BATCH);
        self.fanout = Some(FanoutPool {
            n_slots,
            prefix_len,
            suffix_cap,
            suffix_lens: vec![0; n_slots],
            visits,
            slot_ids_buf: self.device.new_shared_buffer(meta_cap * 4),
            slot_pos_buf: self.device.new_shared_buffer(meta_cap * 4),
            slot_logits: self.device.new_private_buffer(n_slots * VOCAB_UNPADDED * 4),
            slot_tokens: self.device.new_shared_buffer(n_slots * 4),
        });
        fork_ms
    }

    pub fn drop_slots(&mut self) {
        self.fanout = None;
    }

    pub fn prefill_slot(&mut self, slot_id: usize, tokens: &[u32]) -> (u32, f64) {
        assert!(!tokens.is_empty());
        let chunk = self.config.prefill_batch.clamp(1, MAX_PREFILL_BATCH);
        let mut total_ms = 0.0;
        let mut next_tok = 0u32;
        let mut i = 0;
        while i < tokens.len() {
            let end = (i + chunk).min(tokens.len());
            let is_last = end == tokens.len();
            let (out, ms) = self.forward_slots_batch(&tokens[i..end], Some(slot_id), is_last);
            total_ms += ms;
            if let Some(&t) = out.first() {
                next_tok = t;
            }
            i = end;
        }
        (next_tok, total_ms)
    }

    pub fn step_batch(&mut self, active: &[(usize, u32)]) -> (Vec<u32>, f64) {
        assert!(!active.is_empty());
        let tokens: Vec<u32> = active.iter().map(|&(_, t)| t).collect();
        {
            let pool = self
                .fanout
                .as_mut()
                .expect("fork_slots must be called before step_batch");
            assert!(active.len() <= pool.n_slots);
            let sids = pool.slot_ids_buf.as_mut_slice::<u32>();
            let spos = pool.slot_pos_buf.as_mut_slice::<u32>();
            for (i, &(sid, _)) in active.iter().enumerate() {
                assert!(sid < pool.n_slots);
                assert!(pool.suffix_lens[sid] < pool.suffix_cap);
                sids[i] = sid as u32;
                spos[i] = (pool.prefix_len + pool.suffix_lens[sid]) as u32;
            }
        }
        let (out, gpu_ms) = self.forward_slots_batch(&tokens, None, true);
        {
            let pool = self.fanout.as_mut().unwrap();
            for &(sid, _) in active {
                pool.suffix_lens[sid] += 1;
            }
        }
        (out, gpu_ms)
    }

    fn forward_slots_batch(
        &mut self,
        tokens: &[u32],
        single_slot: Option<usize>,
        compute_logits: bool,
    ) -> (Vec<u32>, f64) {
        let b_usize = tokens.len();
        assert!(b_usize >= 1 && b_usize <= MAX_PREFILL_BATCH);

        if let Some(sid) = single_slot {
            let pool = self
                .fanout
                .as_mut()
                .expect("fork_slots must be called before prefill_slot");
            assert!(sid < pool.n_slots);
            assert!(pool.suffix_lens[sid] + b_usize <= pool.suffix_cap);
            let base = pool.prefix_len + pool.suffix_lens[sid];
            let sids = pool.slot_ids_buf.as_mut_slice::<u32>();
            let spos = pool.slot_pos_buf.as_mut_slice::<u32>();
            for t in 0..b_usize {
                sids[t] = sid as u32;
                spos[t] = (base + t) as u32;
            }
        }

        let b = b_usize as u32;
        let bd = (b_usize * D) as u32;
        let bd_bytes = b_usize * D * 4;
        self.prefill.token_ids.as_mut_slice::<u32>()[..b_usize].copy_from_slice(tokens);

        let pool = self.fanout.as_ref().expect("fanout pool must be active");
        let prefix_len_u32 = pool.prefix_len as u32;
        let global_suffix_cap_u32 = pool.suffix_cap as u32;

        let cb = self.device.command_buffer();
        let enc = cb.compute_encoder();

        {
            let dim = D as u32;
            let eps = EPS;
            enc.set_pipeline(&self.pipelines.embed_q8_0_norm_batch);
            enc.set_buffer(0, &self.weights_buf, self.token_embd.offset);
            enc.set_buffer(1, &self.weights_buf, self.token_embd_norm.offset);
            enc.set_buffer(2, &self.prefill.token_ids, 0);
            enc.set_buffer(3, &self.prefill.h, 0);
            enc.set_bytes(4, &dim);
            enc.set_bytes(5, &eps);
            enc.dispatch_threadgroups((b, 1, 1), (256, 1, 1));
        }

        let mut n_blocks: usize = 0;
        let mut loop_n_blocks: usize = 0;
        let mut n_bank: usize = 0;

        for v in 0..N_VISITS {
            let (l, pass) = visit_map(v);
            let layer = &self.layers[l];
            let parent_cache = &self.caches[v];
            let slot_visit = &pool.visits[v];

            if l == LOOP_START {
                if pass == 0 {
                    self.enc_vec_copy(&enc, &self.prefill.h, 0, &self.prefill.loop_in, 0, bd);
                    loop_n_blocks = n_blocks;
                } else {
                    n_bank = n_blocks - (loop_n_blocks + 1);
                    for bi in 0..n_bank {
                        self.enc_vec_copy(
                            &enc,
                            &self.prefill.blocks,
                            (loop_n_blocks + 1 + bi) * bd_bytes,
                            &self.prefill.bank,
                            bi * bd_bytes,
                            bd,
                        );
                    }
                    self.enc_rms_norm_batch(
                        &enc,
                        &self.prefill.h,
                        0,
                        None,
                        &self.prefill.bank_partial,
                        0,
                        b,
                    );
                    self.enc_vec_copy(&enc, &self.prefill.loop_in, 0, &self.prefill.h, 0, bd);
                    n_blocks = loop_n_blocks;
                }
            }

            self.enc_rms_norm_batch(&enc, &self.prefill.h, 0, None, &self.prefill.normed, 0, b);

            let messaged = pass > 0;
            if messaged {
                let lw = layer.loop_w.as_ref().unwrap();
                self.enc_depth_attn_batch(
                    &enc,
                    &self.prefill.bank,
                    &self.prefill.bank_partial,
                    lw.msg_query,
                    &self.prefill.messages,
                    n_bank as u32,
                    4,
                    b,
                );
            }

            let qkv_distinct = layer.is_global || messaged;
            if let Some(aq) = layer.attn_res_query {
                let nq = if layer.is_global { 3 } else { 1 };
                self.enc_depth_attn_batch(
                    &enc,
                    &self.prefill.blocks,
                    &self.prefill.normed,
                    aq,
                    &self.prefill.attn_in,
                    n_blocks as u32,
                    nq,
                    b,
                );
            } else {
                self.enc_vec_copy(&enc, &self.prefill.h, 0, &self.prefill.attn_in, 0, bd);
            }

            if !qkv_distinct {
                self.enc_rms_norm_batch(
                    &enc,
                    &self.prefill.attn_in,
                    0,
                    Some(layer.in_norm[0]),
                    &self.prefill.qkv_normed,
                    0,
                    b,
                );
            } else {
                for i in 0..3 {
                    let src_off = if layer.is_global { i * bd_bytes } else { 0 };
                    if messaged {
                        let lw = layer.loop_w.as_ref().unwrap();
                        self.enc_message_gate_batch(
                            &enc,
                            lw,
                            i,
                            &self.prefill.attn_in,
                            src_off,
                            i * bd_bytes,
                            &self.prefill.gate_tmp,
                            0,
                            b,
                        );
                        self.enc_rms_norm_batch(
                            &enc,
                            &self.prefill.gate_tmp,
                            0,
                            Some(layer.in_norm[i]),
                            &self.prefill.qkv_normed,
                            i * bd_bytes,
                            b,
                        );
                    } else {
                        self.enc_rms_norm_batch(
                            &enc,
                            &self.prefill.attn_in,
                            src_off,
                            Some(layer.in_norm[i]),
                            &self.prefill.qkv_normed,
                            i * bd_bytes,
                            b,
                        );
                    }
                }
            }

            let q_in_off = 0usize;
            let k_in_off = if qkv_distinct { bd_bytes } else { 0 };
            let v_in_off = if qkv_distinct { 2 * bd_bytes } else { 0 };

            self.enc_q8_matmul_batch(
                &enc,
                layer.attn_q,
                &self.prefill.qkv_normed,
                q_in_off,
                &self.prefill.q,
                0,
                b,
                Q_DIM as u32,
                D as u32,
            );
            self.enc_q8_matmul_batch(
                &enc,
                layer.attn_k,
                &self.prefill.qkv_normed,
                k_in_off,
                &self.prefill.k,
                0,
                b,
                KV_DIM as u32,
                D as u32,
            );
            self.enc_q8_matmul_batch(
                &enc,
                layer.attn_v,
                &self.prefill.qkv_normed,
                v_in_off,
                &self.prefill.v,
                0,
                b,
                KV_DIM as u32,
                D as u32,
            );
            self.enc_q8_matmul_batch(
                &enc,
                layer.attn_r,
                &self.prefill.qkv_normed,
                q_in_off,
                &self.prefill.r,
                0,
                b,
                REL_DIM as u32,
                D as u32,
            );
            self.enc_q8_matmul_batch(
                &enc,
                layer.attn_gate,
                &self.prefill.qkv_normed,
                q_in_off,
                &self.prefill.gate,
                0,
                b,
                Q_DIM as u32,
                D as u32,
            );
            self.enc_q8_matmul_batch(
                &enc,
                layer.attn_sink,
                &self.prefill.qkv_normed,
                q_in_off,
                &self.prefill.sinks,
                0,
                b,
                N_HEADS as u32,
                D as u32,
            );

            if !layer.is_global {
                let c = KV_DIM as u32;
                if let Some(sid) = single_slot {
                    let st_off = sid * 3 * KV_DIM * 4;
                    enc.set_pipeline(&self.pipelines.short_conv_static_batch);
                    enc.set_buffer(0, &self.prefill.k, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.attn_k_conv.offset);
                    enc.set_buffer(2, &slot_visit.k_conv, st_off);
                    enc.set_buffer(3, &self.prefill.k_conved, 0);
                    enc.set_bytes(4, &b);
                    enc.set_bytes(5, &c);
                    enc.dispatch_threads((c, 1, 1), (256, 1, 1));
                    enc.set_buffer(0, &self.prefill.v, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.attn_v_conv.offset);
                    enc.set_buffer(2, &slot_visit.v_conv, st_off);
                    enc.set_buffer(3, &self.prefill.v_conved, 0);
                    enc.set_bytes(4, &b);
                    enc.set_bytes(5, &c);
                    enc.dispatch_threads((c, 1, 1), (256, 1, 1));
                } else {
                    enc.set_pipeline(&self.pipelines.short_conv_static_slots);
                    enc.set_buffer(0, &self.prefill.k, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.attn_k_conv.offset);
                    enc.set_buffer(2, &slot_visit.k_conv, 0);
                    enc.set_buffer(3, &self.prefill.k_conved, 0);
                    enc.set_buffer(4, &pool.slot_ids_buf, 0);
                    enc.set_bytes(5, &c);
                    enc.dispatch_threads((c, b, 1), (256, 1, 1));
                    enc.set_buffer(0, &self.prefill.v, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.attn_v_conv.offset);
                    enc.set_buffer(2, &slot_visit.v_conv, 0);
                    enc.set_buffer(3, &self.prefill.v_conved, 0);
                    enc.set_buffer(4, &pool.slot_ids_buf, 0);
                    enc.set_bytes(5, &c);
                    enc.dispatch_threads((c, b, 1), (256, 1, 1));
                }
            } else {
                self.enc_q8_matmul_batch(
                    &enc,
                    layer.attn_k_conv_proj.unwrap(),
                    &self.prefill.qkv_normed,
                    k_in_off,
                    &self.prefill.k_dyn,
                    0,
                    b,
                    32,
                    D as u32,
                );
                self.enc_q8_matmul_batch(
                    &enc,
                    layer.attn_v_conv_proj.unwrap(),
                    &self.prefill.qkv_normed,
                    v_in_off,
                    &self.prefill.v_dyn,
                    0,
                    b,
                    32,
                    D as u32,
                );
                let c = KV_DIM as u32;
                let hd = HEAD_DIM as u32;
                if let Some(sid) = single_slot {
                    let st_off = sid * 3 * KV_DIM * 4;
                    enc.set_pipeline(&self.pipelines.short_conv_dynamic_batch);
                    enc.set_buffer(0, &self.prefill.k, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.attn_k_conv.offset);
                    enc.set_buffer(2, &self.prefill.k_dyn, 0);
                    enc.set_buffer(3, &slot_visit.k_conv, st_off);
                    enc.set_buffer(4, &self.prefill.k_conved, 0);
                    enc.set_bytes(5, &b);
                    enc.set_bytes(6, &c);
                    enc.set_bytes(7, &hd);
                    enc.dispatch_threads((c, 1, 1), (256, 1, 1));
                    enc.set_buffer(0, &self.prefill.v, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.attn_v_conv.offset);
                    enc.set_buffer(2, &self.prefill.v_dyn, 0);
                    enc.set_buffer(3, &slot_visit.v_conv, st_off);
                    enc.set_buffer(4, &self.prefill.v_conved, 0);
                    enc.set_bytes(5, &b);
                    enc.set_bytes(6, &c);
                    enc.set_bytes(7, &hd);
                    enc.dispatch_threads((c, 1, 1), (256, 1, 1));
                } else {
                    enc.set_pipeline(&self.pipelines.short_conv_dynamic_slots);
                    enc.set_buffer(0, &self.prefill.k, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.attn_k_conv.offset);
                    enc.set_buffer(2, &self.prefill.k_dyn, 0);
                    enc.set_buffer(3, &slot_visit.k_conv, 0);
                    enc.set_buffer(4, &self.prefill.k_conved, 0);
                    enc.set_buffer(5, &pool.slot_ids_buf, 0);
                    enc.set_bytes(6, &c);
                    enc.set_bytes(7, &hd);
                    enc.dispatch_threads((c, b, 1), (256, 1, 1));
                    enc.set_buffer(0, &self.prefill.v, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.attn_v_conv.offset);
                    enc.set_buffer(2, &self.prefill.v_dyn, 0);
                    enc.set_buffer(3, &slot_visit.v_conv, 0);
                    enc.set_buffer(4, &self.prefill.v_conved, 0);
                    enc.set_buffer(5, &pool.slot_ids_buf, 0);
                    enc.set_bytes(6, &c);
                    enc.set_bytes(7, &hd);
                    enc.dispatch_threads((c, b, 1), (256, 1, 1));
                }
            }

            let is_sl: u32 = if slot_visit.is_sliding { 1 } else { 0 };
            let cap_u32: u32 = if slot_visit.is_sliding {
                SLIDING_KV_CAP as u32
            } else {
                global_suffix_cap_u32
            };
            let win = SLIDING_WINDOW as u32;
            let rext = REL_EXTENT as u32;

            {
                enc.set_pipeline(&self.pipelines.clip_qkr_vnorm_kv_slots);
                enc.set_buffer(0, &self.prefill.q, 0);
                enc.set_buffer(1, &self.weights_buf, layer.attn_q_clip.offset);
                enc.set_buffer(2, &self.prefill.r, 0);
                enc.set_buffer(3, &self.weights_buf, layer.attn_rel_clip.offset);
                enc.set_buffer(4, &self.prefill.k_conved, 0);
                enc.set_buffer(5, &self.prefill.v_conved, 0);
                enc.set_buffer(6, &slot_visit.k_slots, 0);
                enc.set_buffer(7, &slot_visit.v_slots, 0);
                enc.set_buffer(8, &pool.slot_ids_buf, 0);
                enc.set_buffer(9, &pool.slot_pos_buf, 0);
                enc.set_bytes(10, &prefix_len_u32);
                enc.set_bytes(11, &cap_u32);
                enc.set_bytes(12, &is_sl);
                enc.dispatch_threadgroups((56, b, 1), (128, 1, 1));
            }

            {
                if b_usize <= 8 && pool.prefix_len >= 256 {
                    let n_splits: u32 = 16;
                    enc.set_pipeline(&self.pipelines.inkling2_attn_slots_splitk_s1);
                    enc.set_buffer(0, &self.prefill.q, 0);
                    enc.set_buffer(1, &parent_cache.k_cache, 0);
                    enc.set_buffer(2, &parent_cache.v_cache, 0);
                    enc.set_buffer(3, &slot_visit.k_slots, 0);
                    enc.set_buffer(4, &slot_visit.v_slots, 0);
                    enc.set_buffer(5, &self.prefill.r, 0);
                    enc.set_buffer(6, &self.weights_buf, layer.attn_rel_bias.offset);
                    enc.set_buffer(7, &self.prefill.verify_part_o, 0);
                    enc.set_buffer(8, &self.prefill.verify_part_m, 0);
                    enc.set_buffer(9, &self.prefill.verify_part_l, 0);
                    enc.set_buffer(10, &pool.slot_ids_buf, 0);
                    enc.set_buffer(11, &pool.slot_pos_buf, 0);
                    enc.set_bytes(12, &prefix_len_u32);
                    enc.set_bytes(13, &cap_u32);
                    enc.set_bytes(14, &is_sl);
                    enc.set_bytes(15, &win);
                    enc.set_bytes(16, &rext);
                    enc.set_bytes(17, &n_splits);
                    enc.dispatch_threadgroups((N_HEADS as u32, b, n_splits), (32, 1, 1));

                    enc.set_pipeline(&self.pipelines.inkling2_attn_verify_splitk_s2);
                    enc.set_buffer(0, &self.prefill.verify_part_o, 0);
                    enc.set_buffer(1, &self.prefill.verify_part_m, 0);
                    enc.set_buffer(2, &self.prefill.verify_part_l, 0);
                    enc.set_buffer(3, &self.prefill.sinks, 0);
                    enc.set_buffer(4, &self.prefill.gate, 0);
                    enc.set_buffer(5, &self.prefill.attn_out, 0);
                    enc.set_bytes(6, &n_splits);
                    enc.dispatch_threadgroups((N_HEADS as u32, b, 1), (32, 1, 1));
                } else {
                    enc.set_pipeline(&self.pipelines.inkling2_attn_slots);
                    enc.set_buffer(0, &self.prefill.q, 0);
                    enc.set_buffer(1, &parent_cache.k_cache, 0);
                    enc.set_buffer(2, &parent_cache.v_cache, 0);
                    enc.set_buffer(3, &slot_visit.k_slots, 0);
                    enc.set_buffer(4, &slot_visit.v_slots, 0);
                    enc.set_buffer(5, &self.prefill.r, 0);
                    enc.set_buffer(6, &self.weights_buf, layer.attn_rel_bias.offset);
                    enc.set_buffer(7, &self.prefill.sinks, 0);
                    enc.set_buffer(8, &self.prefill.gate, 0);
                    enc.set_buffer(9, &self.prefill.attn_out, 0);
                    enc.set_buffer(10, &pool.slot_ids_buf, 0);
                    enc.set_buffer(11, &pool.slot_pos_buf, 0);
                    enc.set_bytes(12, &prefix_len_u32);
                    enc.set_bytes(13, &cap_u32);
                    enc.set_bytes(14, &is_sl);
                    enc.set_bytes(15, &win);
                    enc.set_bytes(16, &rext);
                    enc.dispatch_threadgroups((N_HEADS as u32, b, 1), (32, 1, 1));
                }
            }

            self.enc_q8_matmul_batch(
                &enc,
                layer.attn_o,
                &self.prefill.attn_out,
                0,
                &self.prefill.o_proj,
                0,
                b,
                D as u32,
                Q_DIM as u32,
            );
            {
                let c = D as u32;
                if let Some(sid) = single_slot {
                    let st_off = sid * 3 * D * 4;
                    enc.set_pipeline(&self.pipelines.short_conv_static_batch);
                    enc.set_buffer(0, &self.prefill.o_proj, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.attn_post_conv.offset);
                    enc.set_buffer(2, &slot_visit.a_conv, st_off);
                    enc.set_buffer(3, &self.prefill.o_conved, 0);
                    enc.set_bytes(4, &b);
                    enc.set_bytes(5, &c);
                    enc.dispatch_threads((c, 1, 1), (256, 1, 1));
                } else {
                    enc.set_pipeline(&self.pipelines.short_conv_static_slots);
                    enc.set_buffer(0, &self.prefill.o_proj, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.attn_post_conv.offset);
                    enc.set_buffer(2, &slot_visit.a_conv, 0);
                    enc.set_buffer(3, &self.prefill.o_conved, 0);
                    enc.set_buffer(4, &pool.slot_ids_buf, 0);
                    enc.set_bytes(5, &c);
                    enc.dispatch_threads((c, b, 1), (256, 1, 1));
                }
            }
            if layer.is_boundary {
                self.enc_vec_copy(
                    &enc,
                    &self.prefill.normed,
                    0,
                    &self.prefill.blocks,
                    n_blocks * bd_bytes,
                    bd,
                );
                n_blocks += 1;
                self.enc_vec_copy(
                    &enc,
                    &self.prefill.o_conved,
                    0,
                    &self.prefill.residual,
                    0,
                    bd,
                );
            } else {
                self.enc_vec_add(
                    &enc,
                    &self.prefill.h,
                    &self.prefill.o_conved,
                    &self.prefill.residual,
                    bd,
                );
            }

            self.enc_rms_norm_batch(
                &enc,
                &self.prefill.residual,
                0,
                None,
                &self.prefill.res_normed,
                0,
                b,
            );
            self.enc_depth_attn_batch(
                &enc,
                &self.prefill.blocks,
                &self.prefill.res_normed,
                layer.ffn_res_query,
                &self.prefill.mlp_in,
                n_blocks as u32,
                1,
                b,
            );
            if messaged {
                let lw = layer.loop_w.as_ref().unwrap();
                self.enc_message_gate_batch(
                    &enc,
                    lw,
                    3,
                    &self.prefill.mlp_in,
                    0,
                    3 * bd_bytes,
                    &self.prefill.gate_tmp,
                    0,
                    b,
                );
                self.enc_rms_norm_batch(
                    &enc,
                    &self.prefill.gate_tmp,
                    0,
                    Some(layer.ffn_norm),
                    &self.prefill.mlp_normed,
                    0,
                    b,
                );
            } else {
                self.enc_rms_norm_batch(
                    &enc,
                    &self.prefill.mlp_in,
                    0,
                    Some(layer.ffn_norm),
                    &self.prefill.mlp_normed,
                    0,
                    b,
                );
            }

            // Router + Top-8
            {
                let n_exp = N_EXPERTS as u32;
                let k = D as u32;
                enc.set_pipeline(&self.pipelines.f32_matmul_batch);
                enc.set_buffer(0, &self.weights_buf, layer.ffn_gate_inp.offset);
                enc.set_buffer(1, &self.prefill.mlp_normed, 0);
                enc.set_buffer(2, &self.prefill.router_logits, 0);
                enc.set_bytes(3, &b);
                enc.set_bytes(4, &n_exp);
                enc.set_bytes(5, &k);
                enc.dispatch_threadgroups(((n_exp + 3) / 4, b, 1), (128, 1, 1));

                let rs = ROUTE_SCALE;
                enc.set_pipeline(&self.pipelines.moe_route_top8_batch);
                enc.set_buffer(0, &self.prefill.router_logits, 0);
                enc.set_buffer(1, &self.weights_buf, layer.exp_probs_b.offset);
                enc.set_buffer(2, &self.prefill.top_idx, 0);
                enc.set_buffer(3, &self.prefill.top_weights, 0);
                enc.set_bytes(4, &rs);
                enc.dispatch_threadgroups((b, 1, 1), (128, 1, 1));
            }

            // Expert-Grouped MoE (Q8_0 / Q4_0 / IQ4_NL + MMA/NAX)
            {
                enc.set_pipeline(&self.pipelines.moe_group_experts);
                enc.set_buffer(0, &self.prefill.top_idx, 0);
                enc.set_buffer(1, &self.prefill.top_weights, 0);
                enc.set_buffer(2, &self.prefill.exp_counts, 0);
                enc.set_buffer(3, &self.prefill.exp_offsets, 0);
                enc.set_buffer(4, &self.prefill.sorted_tokens, 0);
                enc.set_buffer(5, &self.prefill.sorted_kslots, 0);
                enc.set_buffer(6, &self.prefill.sorted_weights, 0);
                enc.set_bytes(7, &b);
                enc.dispatch_threadgroups((1, 1, 1), (128, 1, 1));

                let inter = INTER as u32;
                let k = D as u32;
                let gc = GATE_CAP;
                let uc = UP_CAP;
                let d = D as u32;
                if self.config.mma_prefill && b >= 64 {
                    let gu_nax = if layer.ffn_gate_up_exps.is_iq4nl {
                        self.pipelines.moe_gate_up_situ_nax_iq4_nl.as_ref()
                    } else if layer.ffn_gate_up_exps.is_q4 {
                        self.pipelines.moe_gate_up_situ_nax_q4_0.as_ref()
                    } else {
                        self.pipelines.moe_gate_up_situ_nax.as_ref()
                    };
                    if let Some(pso) = gu_nax {
                        enc.set_pipeline(pso);
                        enc.set_buffer(0, &self.weights_buf, layer.ffn_gate_up_exps.offset);
                        enc.set_buffer(1, &self.prefill.mlp_normed, 0);
                        enc.set_buffer(2, &self.prefill.exp_counts, 0);
                        enc.set_buffer(3, &self.prefill.exp_offsets, 0);
                        enc.set_buffer(4, &self.prefill.sorted_tokens, 0);
                        enc.set_buffer(5, &self.prefill.sorted_kslots, 0);
                        enc.set_buffer(6, &self.prefill.moe_act, 0);
                        enc.set_bytes(7, &inter);
                        enc.set_bytes(8, &k);
                        enc.set_bytes(9, &gc);
                        enc.set_bytes(10, &uc);
                        enc.dispatch_threadgroups(
                            ((inter + 63) / 64, N_EXPERTS as u32, 1),
                            (128, 1, 1),
                        );
                    } else {
                        if layer.ffn_gate_up_exps.is_iq4nl {
                            enc.set_pipeline(&self.pipelines.moe_gate_up_situ_mma_iq4_nl);
                        } else if layer.ffn_gate_up_exps.is_q4 {
                            enc.set_pipeline(&self.pipelines.moe_gate_up_situ_mma_q4_0);
                        } else {
                            enc.set_pipeline(&self.pipelines.moe_gate_up_situ_mma);
                        }
                        enc.set_buffer(0, &self.weights_buf, layer.ffn_gate_up_exps.offset);
                        enc.set_buffer(1, &self.prefill.mlp_normed, 0);
                        enc.set_buffer(2, &self.prefill.exp_counts, 0);
                        enc.set_buffer(3, &self.prefill.exp_offsets, 0);
                        enc.set_buffer(4, &self.prefill.sorted_tokens, 0);
                        enc.set_buffer(5, &self.prefill.sorted_kslots, 0);
                        enc.set_buffer(6, &self.prefill.moe_act, 0);
                        enc.set_bytes(7, &inter);
                        enc.set_bytes(8, &k);
                        enc.set_bytes(9, &gc);
                        enc.set_bytes(10, &uc);
                        enc.dispatch_threadgroups(
                            ((inter + 31) / 32, N_EXPERTS as u32, 1),
                            (128, 1, 1),
                        );
                    }

                    let dn_nax = if layer.ffn_down_exps.is_iq4nl {
                        self.pipelines.moe_down_nax_iq4_nl.as_ref()
                    } else if layer.ffn_down_exps.is_q4 {
                        self.pipelines.moe_down_nax_q4_0.as_ref()
                    } else {
                        self.pipelines.moe_down_nax.as_ref()
                    };
                    if let Some(pso) = dn_nax {
                        enc.set_pipeline(pso);
                        enc.set_buffer(0, &self.weights_buf, layer.ffn_down_exps.offset);
                        enc.set_buffer(1, &self.prefill.moe_act, 0);
                        enc.set_buffer(2, &self.prefill.exp_counts, 0);
                        enc.set_buffer(3, &self.prefill.exp_offsets, 0);
                        enc.set_buffer(4, &self.prefill.sorted_tokens, 0);
                        enc.set_buffer(5, &self.prefill.sorted_kslots, 0);
                        enc.set_buffer(6, &self.prefill.sorted_weights, 0);
                        enc.set_buffer(7, &self.prefill.moe_partials, 0);
                        enc.set_bytes(8, &d);
                        enc.set_bytes(9, &inter);
                        enc.dispatch_threadgroups(
                            ((d + 63) / 64, N_EXPERTS as u32, 1),
                            (128, 1, 1),
                        );
                    } else {
                        if layer.ffn_down_exps.is_iq4nl {
                            enc.set_pipeline(&self.pipelines.moe_down_mma_iq4_nl);
                        } else if layer.ffn_down_exps.is_q4 {
                            enc.set_pipeline(&self.pipelines.moe_down_mma_q4_0);
                        } else {
                            enc.set_pipeline(&self.pipelines.moe_down_mma);
                        }
                        enc.set_buffer(0, &self.weights_buf, layer.ffn_down_exps.offset);
                        enc.set_buffer(1, &self.prefill.moe_act, 0);
                        enc.set_buffer(2, &self.prefill.exp_counts, 0);
                        enc.set_buffer(3, &self.prefill.exp_offsets, 0);
                        enc.set_buffer(4, &self.prefill.sorted_tokens, 0);
                        enc.set_buffer(5, &self.prefill.sorted_kslots, 0);
                        enc.set_buffer(6, &self.prefill.sorted_weights, 0);
                        enc.set_buffer(7, &self.prefill.moe_partials, 0);
                        enc.set_bytes(8, &d);
                        enc.set_bytes(9, &inter);
                        enc.dispatch_threadgroups(
                            ((d + 31) / 32, N_EXPERTS as u32, 1),
                            (128, 1, 1),
                        );
                    }
                } else {
                    if layer.ffn_gate_up_exps.is_iq4nl {
                        enc.set_pipeline(&self.pipelines.moe_gate_up_situ_grouped_iq4_nl);
                    } else if layer.ffn_gate_up_exps.is_q4 {
                        enc.set_pipeline(&self.pipelines.moe_gate_up_situ_grouped_q4_0);
                    } else {
                        enc.set_pipeline(&self.pipelines.moe_gate_up_situ_grouped);
                    }
                    enc.set_buffer(0, &self.weights_buf, layer.ffn_gate_up_exps.offset);
                    enc.set_buffer(1, &self.prefill.mlp_normed, 0);
                    enc.set_buffer(2, &self.prefill.exp_counts, 0);
                    enc.set_buffer(3, &self.prefill.exp_offsets, 0);
                    enc.set_buffer(4, &self.prefill.sorted_tokens, 0);
                    enc.set_buffer(5, &self.prefill.sorted_kslots, 0);
                    enc.set_buffer(6, &self.prefill.moe_act, 0);
                    enc.set_bytes(7, &inter);
                    enc.set_bytes(8, &k);
                    enc.set_bytes(9, &gc);
                    enc.set_bytes(10, &uc);
                    enc.dispatch_threadgroups(((inter + 3) / 4, N_EXPERTS as u32, 1), (64, 1, 1));

                    if layer.ffn_down_exps.is_iq4nl {
                        enc.set_pipeline(&self.pipelines.moe_down_grouped_iq4_nl);
                    } else if layer.ffn_down_exps.is_q4 {
                        enc.set_pipeline(&self.pipelines.moe_down_grouped_q4_0);
                    } else {
                        enc.set_pipeline(&self.pipelines.moe_down_grouped);
                    }
                    enc.set_buffer(0, &self.weights_buf, layer.ffn_down_exps.offset);
                    enc.set_buffer(1, &self.prefill.moe_act, 0);
                    enc.set_buffer(2, &self.prefill.exp_counts, 0);
                    enc.set_buffer(3, &self.prefill.exp_offsets, 0);
                    enc.set_buffer(4, &self.prefill.sorted_tokens, 0);
                    enc.set_buffer(5, &self.prefill.sorted_kslots, 0);
                    enc.set_buffer(6, &self.prefill.sorted_weights, 0);
                    enc.set_buffer(7, &self.prefill.moe_partials, 0);
                    enc.set_bytes(8, &d);
                    enc.set_bytes(9, &inter);
                    enc.dispatch_threadgroups(((d + 7) / 8, N_EXPERTS as u32, 1), (64, 1, 1));
                }

                enc.set_pipeline(&self.pipelines.moe_reduce_8);
                enc.set_buffer(0, &self.prefill.moe_partials, 0);
                enc.set_buffer(1, &self.prefill.moe_out, 0);
                enc.set_bytes(2, &b);
                enc.set_bytes(3, &d);
                enc.dispatch_threads((b * d, 1, 1), (256, 1, 1));
            }

            {
                let c = D as u32;
                if let Some(sid) = single_slot {
                    let st_off = sid * 3 * D * 4;
                    enc.set_pipeline(&self.pipelines.short_conv_static_batch);
                    enc.set_buffer(0, &self.prefill.moe_out, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.ffn_post_conv.offset);
                    enc.set_buffer(2, &slot_visit.m_conv, st_off);
                    enc.set_buffer(3, &self.prefill.mlp_conved, 0);
                    enc.set_bytes(4, &b);
                    enc.set_bytes(5, &c);
                    enc.dispatch_threads((c, 1, 1), (256, 1, 1));
                } else {
                    enc.set_pipeline(&self.pipelines.short_conv_static_slots);
                    enc.set_buffer(0, &self.prefill.moe_out, 0);
                    enc.set_buffer(1, &self.weights_buf, layer.ffn_post_conv.offset);
                    enc.set_buffer(2, &slot_visit.m_conv, 0);
                    enc.set_buffer(3, &self.prefill.mlp_conved, 0);
                    enc.set_buffer(4, &pool.slot_ids_buf, 0);
                    enc.set_bytes(5, &c);
                    enc.dispatch_threads((c, b, 1), (256, 1, 1));
                }
            }
            self.enc_vec_add(
                &enc,
                &self.prefill.residual,
                &self.prefill.mlp_conved,
                &self.prefill.h,
                bd,
            );
        }

        if compute_logits {
            if single_slot.is_none() {
                self.enc_rms_norm_batch(&enc, &self.prefill.h, 0, None, &self.prefill.normed, 0, b);
                self.enc_depth_attn_batch(
                    &enc,
                    &self.prefill.blocks,
                    &self.prefill.normed,
                    self.output_res_query,
                    &self.prefill.mlp_in,
                    n_blocks as u32,
                    1,
                    b,
                );
                self.enc_rms_norm_batch(
                    &enc,
                    &self.prefill.mlp_in,
                    0,
                    Some(self.output_norm),
                    &self.prefill.mlp_normed,
                    0,
                    b,
                );
                let n_vocab = VOCAB_UNPADDED as u32;
                self.enc_q8_matmul_batch(
                    &enc,
                    self.output_weight,
                    &self.prefill.mlp_normed,
                    0,
                    &pool.slot_logits,
                    0,
                    b,
                    n_vocab,
                    D as u32,
                );
                enc.set_pipeline(&self.pipelines.argmax_batch);
                enc.set_buffer(0, &pool.slot_logits, 0);
                enc.set_buffer(1, &pool.slot_tokens, 0);
                enc.set_bytes(2, &n_vocab);
                enc.set_bytes(3, &n_vocab);
                enc.dispatch_threadgroups((b, 1, 1), (256, 1, 1));
            } else {
                let last_t = b_usize - 1;
                self.enc_vec_copy(
                    &enc,
                    &self.prefill.h,
                    last_t * D * 4,
                    &self.scratch.h,
                    0,
                    D as u32,
                );
                for bi in 0..n_blocks {
                    self.enc_vec_copy(
                        &enc,
                        &self.prefill.blocks,
                        (bi * b_usize + last_t) * D * 4,
                        &self.scratch.blocks,
                        bi * D * 4,
                        D as u32,
                    );
                }
                self.enc_rms_norm(&enc, &self.scratch.h, 0, None, &self.scratch.normed, 0);
                self.enc_depth_attn(
                    &enc,
                    &self.scratch.blocks,
                    &self.scratch.normed,
                    self.output_res_query,
                    &self.scratch.mlp_in,
                    n_blocks as u32,
                    1,
                );
                self.enc_rms_norm(
                    &enc,
                    &self.scratch.mlp_in,
                    0,
                    Some(self.output_norm),
                    &self.scratch.mlp_normed,
                    0,
                );
                self.enc_q8_matvec(
                    &enc,
                    self.output_weight,
                    &self.scratch.mlp_normed,
                    0,
                    &self.scratch.logits,
                    0,
                    VOCAB_UNPADDED as u32,
                    D as u32,
                );

                let n_vocab = VOCAB_UNPADDED as u32;
                enc.set_pipeline(&self.pipelines.argmax_stage1);
                enc.set_buffer(0, &self.scratch.logits, 0);
                enc.set_buffer(1, &self.scratch.argmax_val, 0);
                enc.set_buffer(2, &self.scratch.argmax_idx, 0);
                enc.set_bytes(3, &n_vocab);
                enc.dispatch_threadgroups((256, 1, 1), (256, 1, 1));

                let cnt = 256u32;
                enc.set_pipeline(&self.pipelines.argmax_stage2);
                enc.set_buffer(0, &self.scratch.argmax_val, 0);
                enc.set_buffer(1, &self.scratch.argmax_idx, 0);
                enc.set_buffer(2, &self.scratch.out_token, 0);
                enc.set_bytes(3, &cnt);
                enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
            }
        }

        enc.end();
        let gpu_ms = cb.commit_and_wait();

        if let Some(sid) = single_slot {
            self.fanout.as_mut().unwrap().suffix_lens[sid] += b_usize;
        }

        let out_tokens = if !compute_logits {
            Vec::new()
        } else if single_slot.is_none() {
            self.fanout.as_ref().unwrap().slot_tokens.as_slice::<u32>()[..b_usize].to_vec()
        } else {
            vec![self.scratch.out_token.as_slice::<u32>()[0]]
        };
        (out_tokens, gpu_ms)
    }
}
