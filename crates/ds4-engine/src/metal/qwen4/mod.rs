// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Qwen4 (`qwen4exp`, Qwen4-35B-A3B) on Metal: the host side of the C's
//! `ds4_gpu_qwen4_*` functions (`ds4_metal.m` ~48565-50640), over the same
//! [`Context`](super::Context) and library as the V4.1 code. The 89 Qwen4
//! kernels are vendored unchanged in `metal/qwen4.metal`.
//!
//! Milestone 4a builds it up in this order: the bench harness and the
//! bandwidth probe ([`probe`], [`profile`]); resident weights and the dense
//! matvecs; the hyper-connection mix and PLE; Gated `DeltaNet`; attention
//! with the QSA indexer; the `MoE` and the GPU argmax; the one-batch decode
//! graph; the `MetalStepper` that runs M3's session on the GPU.
//!
//! Steering (milestone 8) is not implemented, but the shape it needs is
//! kept: the graph's per-layer loop will have one named point after the
//! token mixer writes `blk` (attention or GDN output, before the hc
//! combine) and one after the `MoE` reduce writes `R` (the C's
//! `qwen4_graph_apply_steering_attn`/`_ffn`, ds4.c ~59995 and ~60024),
//! where a per-layer vector add is inserted; and the steering variant is
//! meant to enter the session's KV key and snapshot signature beside the
//! model identity.

pub mod args;
pub mod dense;
pub mod probe;
pub mod profile;
pub mod weights;

use crate::qwen4::model::{Model, TensorRef, WType};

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
    for t in m.metal_resident() {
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
    t.dims.len() == 3 && matches!(t.ty, WType::Q4K | WType::Q8_0)
}
