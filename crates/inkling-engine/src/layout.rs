//! Per-layout tensor names. The two GGUF layouts differ only in these names,
//! the ggml types of the big weights and the expert `.scale` tensors.

use crate::config::Layout;

/// Tensors of one physical layer, as far as Spec A reads them. Loop tensors
/// (layers 6..18) are listed so the resolver can check them; layer 0 has none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerTensor {
    /// Sliding-window layers only.
    AttnNorm,
    /// Full-attention layers only, in place of `AttnNorm`.
    AttnQInpNorm,
    AttnKInpNorm,
    AttnVInpNorm,
    /// Full-attention layers only.
    AttnKConvProj,
    AttnVConvProj,
    AttnQ,
    AttnK,
    AttnV,
    AttnOutput,
    AttnGate,
    AttnQClip,
    AttnSinkProj,
    AttnRel,
    AttnRelBias,
    AttnRelClip,
    AttnKConv,
    AttnVConv,
    AttnPostConv,
    /// Absent on layer 0.
    AttnResQuery,
    FfnResQuery,
    FfnNorm,
    FfnGateInp,
    ExpProbsBias,
    FfnGateUpExps,
    FfnDownExps,
    FfnPostConv,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Global {
    TokenEmbd,
    TokenEmbdNorm,
    Output,
    OutputNorm,
    OutputResQuery,
    /// Unsloth only: the Q and FFN message queries of every core layer,
    /// `[hidden, 2 * core]`.
    LoopResQuery,
    /// Unsloth only: the K and V message queries, `[hidden, 2 * core]`.
    LoopKvResQuery,
}

#[must_use]
pub fn global_name(g: Global) -> &'static str {
    match g {
        Global::TokenEmbd => "token_embd.weight",
        Global::TokenEmbdNorm => "token_embd_norm.weight",
        Global::Output => "output.weight",
        Global::OutputNorm => "output_norm.weight",
        Global::OutputResQuery => "output_res_query.weight",
        Global::LoopResQuery => "loop_res_query.weight",
        Global::LoopKvResQuery => "loop_kv_res_query.weight",
    }
}

/// The GGUF tensor name of `t` in `layer`. The layouts share every name that
/// Spec A reads; the loop tensors that differ are named in Spec B.
#[must_use]
pub fn name(_layout: Layout, layer: usize, t: LayerTensor) -> String {
    let leaf = match t {
        LayerTensor::AttnNorm => "attn_norm.weight",
        LayerTensor::AttnQInpNorm => "attn_q_inp_norm.weight",
        LayerTensor::AttnKInpNorm => "attn_k_inp_norm.weight",
        LayerTensor::AttnVInpNorm => "attn_v_inp_norm.weight",
        LayerTensor::AttnKConvProj => "attn_k_conv_proj.weight",
        LayerTensor::AttnVConvProj => "attn_v_conv_proj.weight",
        LayerTensor::AttnQ => "attn_q.weight",
        LayerTensor::AttnK => "attn_k.weight",
        LayerTensor::AttnV => "attn_v.weight",
        LayerTensor::AttnOutput => "attn_output.weight",
        LayerTensor::AttnGate => "attn_gate.weight",
        LayerTensor::AttnQClip => "attn_q_clip.weight",
        LayerTensor::AttnSinkProj => "attn_sink_proj.weight",
        LayerTensor::AttnRel => "attn_rel.weight",
        LayerTensor::AttnRelBias => "attn_rel_bias.weight",
        LayerTensor::AttnRelClip => "attn_rel_clip.weight",
        LayerTensor::AttnKConv => "attn_k_conv.weight",
        LayerTensor::AttnVConv => "attn_v_conv.weight",
        LayerTensor::AttnPostConv => "attn_post_conv.weight",
        LayerTensor::AttnResQuery => "attn_res_query.weight",
        LayerTensor::FfnResQuery => "ffn_res_query.weight",
        LayerTensor::FfnNorm => "ffn_norm.weight",
        LayerTensor::FfnGateInp => "ffn_gate_inp.weight",
        LayerTensor::ExpProbsBias => "exp_probs_b.bias",
        LayerTensor::FfnGateUpExps => "ffn_gate_up_exps.weight",
        LayerTensor::FfnDownExps => "ffn_down_exps.weight",
        LayerTensor::FfnPostConv => "ffn_post_conv.weight",
    };
    format!("blk.{layer}.{leaf}")
}

/// The four message controllers of a looped layer, in llama.cpp's order
/// (`LOOP_CTRL_Q`, `_K`, `_V`, `_FFN`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ctrl {
    Q,
    K,
    V,
    Ffn,
}

impl Ctrl {
    pub const ALL: [Ctrl; 4] = [Ctrl::Q, Ctrl::K, Ctrl::V, Ctrl::Ffn];

    /// The controller's index, the column of mainline's `loop_msg_query`.
    #[must_use]
    pub fn index(self) -> usize {
        match self {
            Ctrl::Q => 0,
            Ctrl::K => 1,
            Ctrl::V => 2,
            Ctrl::Ffn => 3,
        }
    }
}

/// The three low-rank projections of one controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopPart {
    /// `[2*hidden, gate_rank]`.
    Down,
    /// `[gate_rank, hidden]`.
    Gain,
    /// `[gate_rank, hidden]`.
    Forget,
}

impl LoopPart {
    pub const ALL: [LoopPart; 3] = [LoopPart::Down, LoopPart::Gain, LoopPart::Forget];
}

/// The control tensor `part` of controller `c` in core layer `layer`.
/// Mainline: `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}`; unsloth:
/// `loop_{attn,k,v,mlp}_{down,gain,forget}` (same values, verified
/// tensor for tensor in this plan's Facts).
#[must_use]
pub fn loop_ctrl_name(layout: Layout, layer: usize, c: Ctrl, part: LoopPart) -> String {
    let p = match part {
        LoopPart::Down => "down",
        LoopPart::Gain => "gain",
        LoopPart::Forget => "forget",
    };
    match layout {
        Layout::Mainline => {
            let k = match c {
                Ctrl::Q => "q",
                Ctrl::K => "k",
                Ctrl::V => "v",
                Ctrl::Ffn => "ffn",
            };
            format!("blk.{layer}.loop_{k}_ctrl_{p}.weight")
        }
        Layout::Unsloth => {
            let k = match c {
                Ctrl::Q => "attn",
                Ctrl::K => "k",
                Ctrl::V => "v",
                Ctrl::Ffn => "mlp",
            };
            format!("blk.{layer}.loop_{k}_{p}.weight")
        }
    }
}

/// Mainline's per-layer message queries, `[hidden, 4]`.
#[must_use]
pub fn loop_msg_query_name(layer: usize) -> String {
    format!("blk.{layer}.loop_msg_query.weight")
}

/// The per-expert multiplier of an NVFP4 expert tensor (unsloth only).
#[must_use]
pub fn expert_scale_name(layer: usize, t: LayerTensor) -> String {
    name(Layout::Unsloth, layer, t).replace(".weight", ".scale")
}
