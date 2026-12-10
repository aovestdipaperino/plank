// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Qwen4 (`qwen4exp`, Qwen4-35B-A3B) on Metal: the host side of the C's
//! `ds4_gpu_qwen4_*` functions (`ds4_metal.m` ~48565-50640), over the same
//! [`Context`](super::Context) and library as the V4.1 code. The 89 Qwen4
//! kernels are vendored unchanged in `metal/qwen4.metal`.
//!
//! Milestone 4 (4a + 4b) implements the complete Metal decode and batched
//! prefill stack for Qwen4 on Apple Silicon:
//! - Bench harness, bandwidth probe and `PLANK_QWEN4_TIMING` stage profiler
//!   ([`probe`], [`profile`]);
//! - Resident weights with all 256 experts ([`weights`], `19.54 GiB` Q4K /
//!   `34.54 GiB` `Q8_0`) and dense projections across all `T` thresholds
//!   ([`dense`], including Metal 4 `TensorOps` `_nax` / MPP direct-RHS kernels);
//! - Hyper-connection mix/combine and optional `hc_combine_norm` decode fusion
//!   ([`hc`]), plus PLE ([`ple`]);
//! - Gated `DeltaNet` decode and prefill scan ([`gdn`]);
//! - Gated GQA attention with the QSA block indexer, `idx_score_mm_nax` and
//!   `attn_mm_nax` ([`attn`], [`cache`]);
//! - `MoE` (slot, per-row, and tiled token-list `moe_mm_{mid,down}` with NAX
//!   for `Q4_K`) and GPU argmax ([`moe`]);
//! - Batched graph with `DEFAULT_PREFILL_CHUNK = 2048`, `PLANK_QWEN4_DECODE_FUSIONS`
//!   (default off on M5) and `PLANK_QWEN4_FLUSH_LAYER` (default 2 decode / 8
//!   prefill) ([`graph`]);
//! - [`stepper::MetalStepper`] so M3's session runs on the GPU with GPU-blit
//!   checkpoints and cross-backend snapshots.
//!
//! Measured M4 gates on Apple M5 Max (final interleaved C-vs-Rust session,
//! median of 5 runs, `Session<MetalStepper>`, `~552 GB/s` blit probe):
//! - Q4K `prefill 2048`: `2898.20 tok/s` (`100.2%` of C `2892.10`)
//! - Q4K `prefill 8192`: `2838.95 tok/s` (`95.6%` of C `2970.76`)
//! - Q4K `decode 2K`: `91.88 tok/s` (`99.6%` of C `92.29`, `60.0%` of `153.2` ceiling)
//! - Q4K `decode 32K`: `87.65 tok/s` (`103.8%` of C `84.44`, `60.1%` of `146.0` ceiling)
//! - Q8 `decode 2K`: `88.61 tok/s` (`99.9%` of C `88.69`, `66.0%` of `134.2` ceiling)
//!
//! Steering (milestone 8) is not implemented, but the shape it needs is
//! kept: the graph's per-layer loop has one named point after the token mixer
//! writes `blk` (attention or GDN output, before `hc::combine` or
//! `hc::combine_norm_mix`) and one after `moe::step_with_r` writes the active
//! residual stream `cur_r` (`s.r`, or `s.hc_u` when `hc_combine_norm`
//! ping-pongs; `qwen4_graph_apply_steering_attn`/`_ffn`, `ds4.c` ~59995 and
//! ~60024), where a per-layer vector add is inserted; and the steering variant
//! is meant to enter the session's KV key and snapshot signature beside the
//! model identity.

pub mod args;
pub mod attn;
pub mod cache;
pub mod dense;
pub mod gdn;
pub mod graph;
pub mod hc;
pub mod moe;
pub mod mtp;
pub mod ple;
pub mod probe;
pub mod profile;
pub mod stepper;
pub mod weights;

use crate::Result;
use crate::metal::{Buffer, Context};
use crate::qwen4::model::{Model, TensorRef, WType};

/// Qwen4-35B-A3B shape constants used by the Metal graph and scratch sizing
/// (`DS4_SHAPE_QWEN4_A3B`, `ds4.c` ~845; `qwen4_graph_alloc`, `ds4.c` ~59071).
pub(crate) const N_EMBD: usize = 2048;
pub(crate) const N_VOCAB: usize = 248_320;
pub(crate) const N_HC: usize = 4;
pub(crate) const HC_DIM: usize = N_EMBD * N_HC;
pub(crate) const HC_CHUNKS: usize = 8;
pub(crate) const HC_LOWRANK: usize = 256;
pub(crate) const RMS_EPS: f32 = 1.0e-6;
pub(crate) const LIN_K_HEADS: usize = 16;
pub(crate) const LIN_V_HEADS: usize = 32;
pub(crate) const LIN_HEAD_DIM: usize = 128;
pub(crate) const LIN_CONV: usize = 4;
pub(crate) const LIN_CONV_DIM: usize = (2 * LIN_K_HEADS + LIN_V_HEADS) * LIN_HEAD_DIM;
pub(crate) const LIN_V_DIM: usize = LIN_V_HEADS * LIN_HEAD_DIM;
pub(crate) const N_HEAD: usize = 16;
pub(crate) const N_HEAD_KV: usize = 2;
pub(crate) const HEAD_DIM: usize = 256;
pub(crate) const N_ROT: usize = 64;
pub(crate) const ROPE_BASE: f32 = 10_000_000.0;
pub(crate) const Q_DIM: usize = N_HEAD * HEAD_DIM;
pub(crate) const KV_DIM: usize = N_HEAD_KV * HEAD_DIM;
pub(crate) const IDX_HEADS: usize = 4;
pub(crate) const IDX_HEAD_DIM: usize = 128;
pub(crate) const IQ_DIM: usize = IDX_HEADS * IDX_HEAD_DIM;
pub(crate) const IDX_TOP_K: usize = 2048;
pub(crate) const PLE_CONV: usize = 4;
pub(crate) const PLE_NGRAM: usize = 3;
pub(crate) const N_EXPERT: usize = 256;
pub(crate) const N_EXPERT_USED: usize = 8;
pub(crate) const N_FF_EXP: usize = 512;
pub(crate) const ATTN_MAX_SPLITS: usize = 64;

/// `ds4_gpu_qwen4_attn_part_floats` (`ds4_metal.m` ~49304).
pub(crate) const fn attn_part_floats(n_tokens: usize, n_head: usize, head_dim: usize) -> usize {
    n_tokens * n_head * ATTN_MAX_SPLITS * (2 + head_dim)
}

/// Graph transient buffers (`DS4_QWEN4_SCRATCH_FIELDS`, `ds4.c` ~58749, sized
/// as `qwen4_graph_alloc`, `ds4.c` ~59071), plus `logits`, `argmax_idx`, and
/// `argmax_tmp`.
#[derive(Debug)]
pub struct Scratch {
    pub cap_tokens: usize,
    pub ctx_cap: usize,
    pub k_blocks: usize,
    pub n_block_cap: usize,
    pub sel_stride: usize,
    pub r: Buffer,
    pub xn: Buffer,
    pub lo: Buffer,
    pub inj: Buffer,
    pub inj_alt: Buffer,
    pub mixed: Buffer,
    pub blk: Buffer,
    pub qkv: Buffer,
    pub z: Buffer,
    pub ga: Buffer,
    pub gb: Buffer,
    pub lin_o: Buffer,
    pub ple_emb: Buffer,
    pub ple_key: Buffer,
    pub ple_val: Buffer,
    pub ple_gated: Buffer,
    pub ple_normed: Buffer,
    pub qg: Buffer,
    pub kp: Buffer,
    pub vp: Buffer,
    pub iq: Buffer,
    pub ik: Buffer,
    pub q: Buffer,
    pub gate: Buffer,
    pub iqn: Buffer,
    pub attn_o: Buffer,
    pub score: Buffer,
    pub tile_max: Buffer,
    pub sel_blocks: Buffer,
    pub sel_tokens: Buffer,
    pub n_sel: Buffer,
    pub attn_part: Buffer,
    pub router: Buffer,
    pub selected: Buffer,
    pub weights: Buffer,
    pub mid: Buffer,
    pub part: Buffer,
    pub sh_gate_logit: Buffer,
    pub moe_lists: Buffer,
    pub moe_counts: Buffer,
    pub sh_gate: Buffer,
    pub sh_up: Buffer,
    pub sh_mid: Buffer,
    pub sh_out: Buffer,
    pub hc_u: Buffer,
    pub hc_lo_act: Buffer,
    pub logits: Buffer,
    pub argmax_idx: Buffer,
    pub argmax_tmp: Buffer,
    pub topk_tmp: Buffer,
    pub topk_out: Buffer,
    bytes: u64,
}

impl Scratch {
    /// Allocates zeroed shared Metal buffers for up to `cap_tokens` tokens per
    /// forward and `ctx_cap` context positions (`qwen4_graph_alloc`, `ds4.c`
    /// ~59071).
    ///
    /// # Errors
    /// When Metal cannot allocate a buffer.
    pub fn new(ctx: &Context, cap_tokens: usize, ctx_cap: usize) -> Result<Self> {
        let t = cap_tokens.max(1);
        let k_blocks = IDX_TOP_K / 4;
        let n_block_cap = ctx_cap / 4 + 1;
        let sel_stride = k_blocks * 4 + 4;
        let mut total = 0u64;
        let mut alloc = |n_f32: usize| -> Result<Buffer> {
            let b = ctx.buffer(n_f32 * 4)?;
            total += b.len() as u64;
            Ok(b)
        };
        let mut s = Self {
            cap_tokens: t,
            ctx_cap,
            k_blocks,
            n_block_cap,
            sel_stride,
            r: alloc(t * HC_DIM)?,
            xn: alloc(t * HC_DIM)?,
            lo: alloc(t * HC_LOWRANK)?,
            inj: alloc(t * N_HC * HC_CHUNKS * N_HC)?,
            inj_alt: alloc(t * N_HC * HC_CHUNKS * N_HC)?,
            mixed: alloc(t * N_EMBD)?,
            blk: alloc(t * N_EMBD)?,
            qkv: alloc(t * LIN_CONV_DIM)?,
            z: alloc(t * LIN_V_DIM)?,
            ga: alloc(t * LIN_V_HEADS)?,
            gb: alloc(t * LIN_V_HEADS)?,
            lin_o: alloc(t * LIN_V_DIM)?,
            ple_emb: alloc(t * N_EMBD)?,
            ple_key: alloc(t * HC_DIM)?,
            ple_val: alloc(t * N_EMBD)?,
            ple_gated: alloc(t * HC_DIM)?,
            ple_normed: alloc(t * HC_DIM)?,
            qg: alloc(t * 2 * Q_DIM)?,
            kp: alloc(t * KV_DIM)?,
            vp: alloc(t * KV_DIM)?,
            iq: alloc(t * IQ_DIM)?,
            ik: alloc(t * IDX_HEAD_DIM)?,
            attn_part: alloc(attn_part_floats(3, N_HEAD, HEAD_DIM))?,
            q: alloc(t * Q_DIM)?,
            gate: alloc(t * Q_DIM)?,
            iqn: alloc(t * IQ_DIM)?,
            attn_o: alloc(t * Q_DIM)?,
            score: alloc(t * n_block_cap)?,
            tile_max: alloc(t * (n_block_cap / 8 + 1))?,
            sel_blocks: alloc(t * k_blocks)?,
            sel_tokens: alloc(t * sel_stride)?,
            n_sel: alloc(t)?,
            router: alloc(t * N_EXPERT)?,
            selected: alloc(t * N_EXPERT_USED)?,
            weights: alloc(t * N_EXPERT_USED)?,
            mid: alloc(t * (N_EXPERT_USED + 1) * N_FF_EXP)?,
            part: alloc(t * (N_EXPERT_USED + 1) * N_EMBD)?,
            sh_gate_logit: alloc(t)?,
            moe_lists: alloc(N_EXPERT * t)?,
            moe_counts: alloc(N_EXPERT)?,
            sh_gate: alloc(t * N_FF_EXP)?,
            sh_up: alloc(t * N_FF_EXP)?,
            sh_mid: alloc(t * N_FF_EXP)?,
            sh_out: alloc(t * N_EMBD)?,
            hc_u: alloc(t * HC_DIM)?,
            hc_lo_act: alloc(t * HC_LOWRANK)?,
            logits: alloc(N_VOCAB)?,
            argmax_idx: alloc(2)?,
            argmax_tmp: alloc(N_VOCAB.div_ceil(4096) * 2)?,
            topk_tmp: alloc(N_VOCAB.div_ceil(4096) * 64 * 2)?,
            topk_out: alloc(2 * 64 * 2)?,
            bytes: 0,
        };
        s.bytes = total;
        Ok(s)
    }

    /// Total bytes held across all scratch buffers.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// Bytes one T = 1 decode step reads at context `ctx`, from the open model's
/// tensor table: every resident non-expert tensor (hc down/up/inject of the
/// 80 mixes and the output mix, GDN, attention with the BF16 indexer, the
/// F32 router, the shared expert, PLE, `output`), 8/256 of every routed
/// expert tensor, the GDN state read and written (2 x 60 MiB), and per
/// attention layer the f16 K/V rows the step reads (`min(ctx, 2048 + 3)`
/// rows of 2 x 512 halves), the raw indexer keys (`ctx` x 128 f32) and the
/// pooled block keys (`ctx / 4` x 128 f16).
///
/// The bandwidth ceiling is `bytes_per_second / bytes_per_token(ctx)`.
#[must_use]
pub fn bytes_per_token(m: &Model, ctx: usize) -> u64 {
    let cfg = m.config();
    let mut dense = 0u64;
    let mut experts = 0u64;
    let mtp_prefix = format!("blk.{}.", cfg.n_trunk());
    for t in m.metal_resident() {
        if t.name.starts_with(&mtp_prefix) {
            continue;
        }
        if is_expert(t) {
            experts += t.byte_len();
        } else {
            dense += t.byte_len();
        }
    }
    let routed = experts * cfg.n_expert_used as u64 / cfg.n_expert as u64;
    let n_lin = (0..cfg.n_trunk()).filter(|&il| cfg.is_linear(il)).count() as u64;
    let state = n_lin * (cfg.lin_v_heads * cfg.lin_head_dim * cfg.lin_head_dim * 4) as u64;
    let n_attn = cfg.n_trunk() as u64 - n_lin;
    let c = ctx as u64;
    let kv_row = (2 * cfg.n_head_kv * cfg.head_dim * 2) as u64;
    let idx = cfg.idx_head_dim as u64;
    let per_layer = c.min(2048 + 3) * kv_row + c * idx * 4 + c / 4 * idx * 2;
    dense + routed + 2 * state + n_attn * per_layer
}

/// Whether `t` is a routed-expert tensor (`[in, out, n_expert]`).
fn is_expert(t: &TensorRef) -> bool {
    t.dims.len() == 3 && matches!(t.ty, WType::Q4K | WType::Q6K | WType::Q8_0)
}
