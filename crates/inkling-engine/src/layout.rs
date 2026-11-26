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
}

#[must_use]
pub fn global_name(g: Global) -> &'static str {
    match g {
        Global::TokenEmbd => "token_embd.weight",
        Global::TokenEmbdNorm => "token_embd_norm.weight",
        Global::Output => "output.weight",
        Global::OutputNorm => "output_norm.weight",
        Global::OutputResQuery => "output_res_query.weight",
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
