//! The tensor directory of one GGUF, validated against the configuration.

use flint_engine::gguf::{Header, TensorInfo};

use crate::config::{InklingConfig, Layout};
use crate::layout::{
    Ctrl, Global, LayerTensor, LoopPart, expert_scale_name, global_name, loop_ctrl_name,
    loop_msg_query_name, name,
};
use crate::{Result, err};

/// The per-layer tensors every layer holds (layer 0 lacks `AttnResQuery`; see
/// [`layer_tensors`]).
const COMMON_LAYER_TENSORS: &[LayerTensor] = &[
    LayerTensor::AttnQ,
    LayerTensor::AttnK,
    LayerTensor::AttnV,
    LayerTensor::AttnOutput,
    LayerTensor::AttnGate,
    LayerTensor::AttnQClip,
    LayerTensor::AttnSinkProj,
    LayerTensor::AttnRel,
    LayerTensor::AttnRelBias,
    LayerTensor::AttnRelClip,
    LayerTensor::AttnKConv,
    LayerTensor::AttnVConv,
    LayerTensor::AttnPostConv,
    LayerTensor::AttnResQuery,
    LayerTensor::FfnResQuery,
    LayerTensor::FfnNorm,
    LayerTensor::FfnGateInp,
    LayerTensor::ExpProbsBias,
    LayerTensor::FfnGateUpExps,
    LayerTensor::FfnDownExps,
    LayerTensor::FfnPostConv,
];

/// The tensors `layer` holds. A sliding-window layer has `attn_norm`; a
/// full-attention layer has no `attn_norm` but per-projection input norms and
/// two conv projections instead (llama.cpp `inkling2.cpp`, `load_arch_tensors`).
///
/// # Errors
/// `layer` is outside the configuration's `swa` pattern.
pub fn layer_tensors(c: &InklingConfig, layer: usize) -> Result<Vec<LayerTensor>> {
    let swa = is_swa(c, layer)?;
    let mut v: Vec<LayerTensor> = COMMON_LAYER_TENSORS
        .iter()
        .copied()
        .filter(|t| layer != 0 || *t != LayerTensor::AttnResQuery)
        .collect();
    if swa {
        v.push(LayerTensor::AttnNorm);
    } else {
        v.extend([
            LayerTensor::AttnQInpNorm,
            LayerTensor::AttnKInpNorm,
            LayerTensor::AttnVInpNorm,
            LayerTensor::AttnKConvProj,
            LayerTensor::AttnVConvProj,
        ]);
    }
    Ok(v)
}

fn is_swa(c: &InklingConfig, layer: usize) -> Result<bool> {
    c.swa.get(layer).copied().ok_or_else(|| {
        err(format!(
            "layer {layer} is outside the {} layer pattern",
            c.swa.len()
        ))
    })
}

/// The dims (`ne0` first) the GGUF must hold for `t` in `layer`.
///
/// # Errors
/// `layer` is outside the configuration's `swa` pattern.
pub fn expected_dims(c: &InklingConfig, layer: usize, t: LayerTensor) -> Result<Vec<u64>> {
    let swa = is_swa(c, layer)?;
    let d = |v: usize| v as u64;
    let q = c.heads * c.head_dim;
    let kv = c.kv_heads * c.head_dim;
    let extent = if swa {
        c.sliding_window
    } else {
        c.relative_extent
    };
    Ok(match t {
        LayerTensor::AttnNorm
        | LayerTensor::AttnQInpNorm
        | LayerTensor::AttnKInpNorm
        | LayerTensor::AttnVInpNorm
        | LayerTensor::FfnNorm
        | LayerTensor::FfnResQuery => vec![d(c.hidden)],
        LayerTensor::AttnKConvProj | LayerTensor::AttnVConvProj => {
            vec![d(c.hidden), d(c.conv_len * c.kv_heads)]
        }
        LayerTensor::AttnQ | LayerTensor::AttnGate => vec![d(c.hidden), d(q)],
        LayerTensor::AttnK | LayerTensor::AttnV => vec![d(c.hidden), d(kv)],
        LayerTensor::AttnOutput => vec![d(q), d(c.hidden)],
        LayerTensor::AttnQClip => vec![d(c.head_dim), d(c.heads)],
        LayerTensor::AttnSinkProj => vec![d(c.hidden), d(c.heads)],
        LayerTensor::AttnRel => vec![d(c.hidden), d(c.n_relative * c.heads)],
        LayerTensor::AttnRelBias => vec![d(c.n_relative), d(extent)],
        LayerTensor::AttnRelClip => vec![d(c.n_relative), d(c.heads)],
        LayerTensor::AttnKConv | LayerTensor::AttnVConv => vec![d(c.conv_len), d(kv)],
        LayerTensor::AttnPostConv | LayerTensor::FfnPostConv => vec![d(c.conv_len), d(c.hidden)],
        // GGUF drops a trailing size-1 dimension, so the width-1 sliding-window
        // tensor is stored one-dimensional; only full-attention layers keep
        // the `[hidden, 3]` shape.
        LayerTensor::AttnResQuery => {
            if swa {
                vec![d(c.hidden)]
            } else {
                vec![d(c.hidden), 3]
            }
        }
        LayerTensor::FfnGateInp => vec![d(c.hidden), d(c.experts)],
        LayerTensor::ExpProbsBias => vec![d(c.experts)],
        LayerTensor::FfnGateUpExps => vec![d(c.hidden), d(2 * c.expert_ffn), d(c.experts)],
        LayerTensor::FfnDownExps => vec![d(c.expert_ffn), d(c.hidden), d(c.experts)],
    })
}

/// The loop tensors core layer `layer` holds, with their dims, in the
/// file's layout (mainline adds `loop_msg_query`; unsloth's message
/// queries are global, see [`Weights::check`]). Empty outside the core.
#[must_use]
pub fn loop_tensors(c: &InklingConfig, layer: usize) -> Vec<(String, Vec<u64>)> {
    if !(c.loop_start..c.loop_end).contains(&layer) {
        return Vec::new();
    }
    let (h, r) = (c.hidden as u64, c.gate_rank as u64);
    let mut v = Vec::new();
    for ctrl in Ctrl::ALL {
        for part in LoopPart::ALL {
            let dims = match part {
                LoopPart::Down => vec![2 * h, r],
                LoopPart::Gain | LoopPart::Forget => vec![r, h],
            };
            v.push((loop_ctrl_name(c.layout, layer, ctrl, part), dims));
        }
    }
    if c.layout == Layout::Mainline {
        v.push((loop_msg_query_name(layer), vec![h, 4]));
    }
    v
}

/// A validated tensor directory.
#[derive(Debug)]
pub struct Weights {
    pub cfg: InklingConfig,
    header: Header,
}

impl Weights {
    /// Parses the configuration and checks every tensor exists with the right
    /// dims.
    ///
    /// # Errors
    /// The configuration does not read, or a tensor is missing or has other
    /// dims. The message names the first offender.
    pub fn new(header: Header) -> Result<Self> {
        let cfg = InklingConfig::from_header(&header)?;
        let w = Self { cfg, header };
        w.check()?;
        Ok(w)
    }

    fn check(&self) -> Result<()> {
        let c = &self.cfg;
        let globals = [
            (
                Global::TokenEmbd,
                vec![c.hidden as u64, c.vocab_padded as u64],
            ),
            (Global::Output, vec![c.hidden as u64, c.vocab_padded as u64]),
            (Global::TokenEmbdNorm, vec![c.hidden as u64]),
            (Global::OutputNorm, vec![c.hidden as u64]),
            (Global::OutputResQuery, vec![c.hidden as u64]),
        ];
        for (g, dims) in globals {
            let t = self.header.tensor(global_name(g))?;
            if t.dims != dims {
                return Err(err(format!(
                    "tensor {} has dims {:?}, want {dims:?}",
                    t.name, t.dims
                )));
            }
        }
        for layer in 0..c.physical_layers {
            for t in layer_tensors(c, layer)? {
                let info = self.header.tensor(&name(c.layout, layer, t))?;
                let want = expected_dims(c, layer, t)?;
                if info.dims != want {
                    return Err(err(format!(
                        "tensor {} has dims {:?}, want {want:?}",
                        info.name, info.dims
                    )));
                }
            }
        }
        for (n, want) in self.expected_extra() {
            let info = self.header.tensor(&n)?;
            if info.dims != want {
                return Err(err(format!(
                    "tensor {} has dims {:?}, want {want:?}",
                    info.name, info.dims
                )));
            }
        }
        Ok(())
    }

    /// The tensors Spec A's check skipped: loop tensors, unsloth's global
    /// message queries, and the per-expert scales of NVFP4 expert tensors.
    fn expected_extra(&self) -> Vec<(String, Vec<u64>)> {
        let c = &self.cfg;
        let mut v = Vec::new();
        for layer in 0..c.physical_layers {
            v.extend(loop_tensors(c, layer));
            for t in [LayerTensor::FfnGateUpExps, LayerTensor::FfnDownExps] {
                let is_nv = self
                    .header
                    .tensor(&name(c.layout, layer, t))
                    .is_ok_and(|i| i.ggml_type == crate::quant::GGML_NVFP4);
                if is_nv {
                    v.push((expert_scale_name(layer, t), vec![c.experts as u64]));
                }
            }
        }
        if c.layout == Layout::Unsloth {
            let core2 = 2 * (c.loop_end - c.loop_start) as u64;
            for g in [Global::LoopResQuery, Global::LoopKvResQuery] {
                v.push((global_name(g).to_string(), vec![c.hidden as u64, core2]));
            }
        }
        v
    }

    /// Every tensor in the file that no table above maps: the spec's "every
    /// tensor maps or is listed as intentionally unused" check. Empty for
    /// both real files (Task 1's ignored test).
    #[must_use]
    pub fn unmapped(&self) -> Vec<String> {
        let c = &self.cfg;
        let mut known: std::collections::HashSet<String> = [
            Global::TokenEmbd,
            Global::TokenEmbdNorm,
            Global::Output,
            Global::OutputNorm,
            Global::OutputResQuery,
        ]
        .iter()
        .map(|g| global_name(*g).to_string())
        .collect();
        for layer in 0..c.physical_layers {
            if let Ok(ts) = layer_tensors(c, layer) {
                known.extend(ts.into_iter().map(|t| name(c.layout, layer, t)));
            }
        }
        known.extend(self.expected_extra().into_iter().map(|(n, _)| n));
        // `Header::tensors` is a `BTreeMap`, so the names come out sorted
        self.header
            .tensors
            .keys()
            .filter(|n| !known.contains(*n))
            .cloned()
            .collect()
    }

    /// The tensor `t` of `layer`.
    ///
    /// # Errors
    /// The tensor is not in the file (layer 0 has no `AttnResQuery`).
    pub fn info(&self, layer: usize, t: LayerTensor) -> Result<&TensorInfo> {
        Ok(self.header.tensor(&name(self.cfg.layout, layer, t))?)
    }

    /// A global tensor.
    ///
    /// # Errors
    /// The tensor is not in the file.
    pub fn global(&self, g: Global) -> Result<&TensorInfo> {
        Ok(self.header.tensor(global_name(g))?)
    }

    #[must_use]
    pub fn header(&self) -> &Header {
        &self.header
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flint_engine::gguf::{GGML_F32, Header, Value};
    use flint_engine::testgguf::Builder;

    /// A tiny model: only the dims the resolver checks matter, so shrink
    /// everything but keep the relations (heads * `head_dim`, `conv_len`, ...).
    fn tiny_builder() -> Builder {
        let u = |v: u32| Value::U32(v);
        let f = |v: f32| Value::F32(v);
        let mut b = Builder::new()
            .kv("general.architecture", &Value::Str("inkling2_loop".into()))
            .kv("inkling2_loop.block_count", &u(2))
            .kv("inkling2_loop.embedding_length", &u(8))
            .kv(
                "inkling2_loop.attention.head_count",
                &Value::Array(vec![u(2); 2]),
            )
            .kv(
                "inkling2_loop.attention.head_count_kv",
                &Value::Array(vec![u(1); 2]),
            )
            .kv("inkling2_loop.attention.key_length", &u(4))
            .kv("inkling2_loop.expert_count", &u(4))
            .kv("inkling2_loop.expert_used_count", &u(2))
            .kv("inkling2_loop.expert_feed_forward_length", &u(6))
            .kv("inkling2_loop.vocab_size", &u(10))
            .kv("inkling2_loop.vocab_size_unpadded", &u(9))
            .kv("inkling2_loop.attention.layer_norm_rms_epsilon", &f(1e-6))
            .kv("inkling2_loop.attention.qk_clip", &f(22.6))
            .kv("inkling2_loop.attention.relative_clip", &f(8.0))
            .kv("inkling2_loop.attention.relative_length", &u(3))
            .kv("inkling2_loop.attention.relative_extent", &u(5))
            .kv("inkling2_loop.attention.sliding_window", &u(5))
            .kv(
                "inkling2_loop.attention.sliding_window_pattern",
                &Value::Array(vec![Value::Bool(true), Value::Bool(false)]),
            )
            .kv("inkling2_loop.shortconv.l_cache", &u(4))
            .kv("inkling2_loop.attn_res.block_size", &u(1))
            .kv("inkling2_loop.activation.situ_beta", &f(4.0))
            .kv("inkling2_loop.activation.situ_linear_beta", &f(25.0))
            .kv("inkling2_loop.expert_weights_scale", &f(8.0))
            .kv("inkling2_loop.final_logit_softcapping", &f(30.0))
            .kv("inkling2_loop.attention.log_scale_floor", &u(8192))
            .kv("inkling2_loop.attention.log_scale_alpha", &f(0.1))
            .kv("inkling2_loop.loop.start", &u(1))
            .kv("inkling2_loop.loop.end", &u(2))
            .kv("inkling2_loop.loop.count", &u(2))
            .kv("inkling2_loop.loop.gate_rank", &u(2))
            .kv("inkling2_loop.context_length", &u(64))
            .kv("inkling2_loop.feed_forward_length", &u(6));
        let z = |n: usize| vec![0u8; n * 4];
        for g in [Global::TokenEmbd, Global::Output] {
            b = b.tensor(global_name(g), &[8, 10], GGML_F32, &z(80));
        }
        for g in [
            Global::TokenEmbdNorm,
            Global::OutputNorm,
            Global::OutputResQuery,
        ] {
            b = b.tensor(global_name(g), &[8], GGML_F32, &z(8));
        }
        b
    }

    fn with_layers(mut b: Builder, skip: Option<(usize, LayerTensor)>) -> Builder {
        let cfg = InklingConfig::from_header(&Header::parse(&b.clone().bytes()).unwrap()).unwrap();
        for layer in 0..cfg.physical_layers {
            for t in layer_tensors(&cfg, layer).unwrap() {
                if Some((layer, t)) == skip {
                    continue;
                }
                let dims = expected_dims(&cfg, layer, t).unwrap();
                let n = usize::try_from(dims.iter().product::<u64>()).unwrap();
                b = b.tensor(
                    &crate::layout::name(cfg.layout, layer, t),
                    &dims,
                    GGML_F32,
                    &vec![0u8; n * 4],
                );
            }
        }
        b
    }

    #[test]
    fn a_complete_tiny_model_resolves() {
        let b = with_loop(with_layers(tiny_builder(), None));
        let w = Weights::new(Header::parse(&b.bytes()).unwrap()).unwrap();
        assert_eq!(w.cfg.physical_layers, 2);
        let t = w.info(0, LayerTensor::AttnQ).unwrap();
        assert_eq!(t.dims, vec![8, 8]);
    }

    #[test]
    fn a_missing_tensor_is_named() {
        let b = with_layers(tiny_builder(), Some((1, LayerTensor::AttnQ)));
        let e = Weights::new(Header::parse(&b.bytes()).unwrap()).unwrap_err();
        assert!(e.0.contains("blk.1.attn_q.weight"), "{e}");
    }

    #[test]
    fn a_wrong_shape_is_named_with_both_shapes() {
        let mut b = with_layers(tiny_builder(), Some((0, LayerTensor::AttnK)));
        b = b.tensor(
            "blk.0.attn_k.weight",
            &[8, 99],
            GGML_F32,
            &vec![0u8; 8 * 99 * 4],
        );
        let e = Weights::new(Header::parse(&b.bytes()).unwrap()).unwrap_err();
        assert!(
            e.0.contains("blk.0.attn_k.weight") && e.0.contains("99"),
            "{e}"
        );
    }

    #[test]
    fn full_attention_layers_have_input_norms_not_attn_norm_and_sliding_the_reverse() {
        let b = with_loop(with_layers(tiny_builder(), None));
        let w = Weights::new(Header::parse(&b.bytes()).unwrap()).unwrap();
        // tiny model: layer 0 sliding, layer 1 full attention
        assert!(w.info(0, LayerTensor::AttnNorm).is_ok());
        assert!(w.info(0, LayerTensor::AttnQInpNorm).is_err());
        assert!(w.info(0, LayerTensor::AttnKConvProj).is_err());
        assert!(w.info(1, LayerTensor::AttnNorm).is_err());
        for t in [
            LayerTensor::AttnQInpNorm,
            LayerTensor::AttnKInpNorm,
            LayerTensor::AttnVInpNorm,
        ] {
            assert_eq!(w.info(1, t).unwrap().dims, vec![8]);
        }
        assert_eq!(
            w.info(1, LayerTensor::AttnVConvProj).unwrap().dims,
            vec![8, 4]
        );
    }

    #[test]
    fn a_full_attention_layer_missing_its_q_input_norm_is_named() {
        let b = with_layers(tiny_builder(), Some((1, LayerTensor::AttnQInpNorm)));
        let e = Weights::new(Header::parse(&b.bytes()).unwrap()).unwrap_err();
        assert!(e.0.contains("blk.1.attn_q_inp_norm.weight"), "{e}");
    }

    #[test]
    fn layer_zero_has_no_attention_residual_query_but_later_layers_do() {
        let cfg_b = with_loop(with_layers(tiny_builder(), None));
        let w = Weights::new(Header::parse(&cfg_b.bytes()).unwrap()).unwrap();
        assert!(w.info(0, LayerTensor::AttnResQuery).is_err());
        assert!(w.info(1, LayerTensor::AttnResQuery).is_ok());
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "one flat list of pinned literals")]
    fn expected_dims_pin_the_real_model_shapes() {
        use crate::config::{InklingConfig, Layout};

        // Real Inkling-2-Mini hyperparameters, written out as literals so the
        // expectations below do not come from the code under test. Layers
        // 5, 11, 17 and 23 are full attention; the rest use the sliding window.
        let full: [usize; 4] = [5, 11, 17, 23];
        let c = InklingConfig {
            layout: Layout::Mainline,
            physical_layers: 24,
            hidden: 2304,
            heads: 24,
            kv_heads: 8,
            head_dim: 128,
            experts: 128,
            experts_used: 8,
            expert_ffn: 1152,
            vocab_padded: 201_024,
            vocab: 200_058,
            rms_eps: 1e-6,
            qk_clip: 22.6,
            relative_clip: 8.0,
            n_relative: 16,
            relative_extent: 1024,
            sliding_window: 1024,
            swa: (0..24).map(|l| !full.contains(&l)).collect(),
            conv_len: 4,
            attn_res_block: 1,
            situ_beta: 4.0,
            situ_linear_beta: 25.0,
            weights_scale: 8.0,
            softcap: 30.0,
            log_scale_floor: 8192,
            log_scale_alpha: 0.1,
            loop_start: 1,
            loop_end: 2,
            passes: 3,
            gate_rank: 2,
            context_length: 1_048_576,
            slots: 26,
        };

        // Sliding-window layer 6.
        assert_eq!(
            expected_dims(&c, 6, LayerTensor::AttnNorm).unwrap(),
            vec![2304]
        );
        assert_eq!(
            expected_dims(&c, 6, LayerTensor::AttnQ).unwrap(),
            vec![2304, 3072]
        );
        assert_eq!(
            expected_dims(&c, 6, LayerTensor::AttnGate).unwrap(),
            vec![2304, 3072]
        );
        assert_eq!(
            expected_dims(&c, 6, LayerTensor::AttnK).unwrap(),
            vec![2304, 1024]
        );
        assert_eq!(
            expected_dims(&c, 6, LayerTensor::AttnV).unwrap(),
            vec![2304, 1024]
        );
        assert_eq!(
            expected_dims(&c, 6, LayerTensor::AttnOutput).unwrap(),
            vec![3072, 2304]
        );
        assert_eq!(
            expected_dims(&c, 6, LayerTensor::AttnQClip).unwrap(),
            vec![128, 24]
        );
        assert_eq!(
            expected_dims(&c, 6, LayerTensor::AttnSinkProj).unwrap(),
            vec![2304, 24]
        );
        assert_eq!(
            expected_dims(&c, 6, LayerTensor::AttnRel).unwrap(),
            vec![2304, 384]
        );
        assert_eq!(
            expected_dims(&c, 6, LayerTensor::AttnRelBias).unwrap(),
            vec![16, 1024]
        );
        assert_eq!(
            expected_dims(&c, 6, LayerTensor::AttnRelClip).unwrap(),
            vec![16, 24]
        );
        assert_eq!(
            expected_dims(&c, 6, LayerTensor::AttnKConv).unwrap(),
            vec![4, 1024]
        );
        assert_eq!(
            expected_dims(&c, 6, LayerTensor::AttnVConv).unwrap(),
            vec![4, 1024]
        );
        assert_eq!(
            expected_dims(&c, 6, LayerTensor::AttnPostConv).unwrap(),
            vec![4, 2304]
        );
        assert_eq!(
            expected_dims(&c, 6, LayerTensor::FfnPostConv).unwrap(),
            vec![4, 2304]
        );
        assert_eq!(
            expected_dims(&c, 6, LayerTensor::AttnResQuery).unwrap(),
            vec![2304]
        );
        assert_eq!(
            expected_dims(&c, 6, LayerTensor::FfnResQuery).unwrap(),
            vec![2304]
        );
        assert_eq!(
            expected_dims(&c, 6, LayerTensor::FfnNorm).unwrap(),
            vec![2304]
        );
        assert_eq!(
            expected_dims(&c, 6, LayerTensor::FfnGateInp).unwrap(),
            vec![2304, 128]
        );
        assert_eq!(
            expected_dims(&c, 6, LayerTensor::ExpProbsBias).unwrap(),
            vec![128]
        );
        assert_eq!(
            expected_dims(&c, 6, LayerTensor::FfnGateUpExps).unwrap(),
            vec![2304, 2304, 128]
        );
        assert_eq!(
            expected_dims(&c, 6, LayerTensor::FfnDownExps).unwrap(),
            vec![1152, 2304, 128]
        );

        // Full-attention layer 5.
        for t in [
            LayerTensor::AttnQInpNorm,
            LayerTensor::AttnKInpNorm,
            LayerTensor::AttnVInpNorm,
        ] {
            assert_eq!(expected_dims(&c, 5, t).unwrap(), vec![2304]);
        }
        for t in [LayerTensor::AttnKConvProj, LayerTensor::AttnVConvProj] {
            assert_eq!(expected_dims(&c, 5, t).unwrap(), vec![2304, 32]);
        }
        assert_eq!(
            expected_dims(&c, 5, LayerTensor::AttnResQuery).unwrap(),
            vec![2304, 3]
        );
        assert_eq!(
            expected_dims(&c, 5, LayerTensor::AttnRelBias).unwrap(),
            vec![16, 1024]
        );
    }

    #[test]
    fn a_layer_outside_the_pattern_is_an_error_not_a_panic() {
        let b = with_loop(with_layers(tiny_builder(), None));
        let w = Weights::new(Header::parse(&b.bytes()).unwrap()).unwrap();
        assert!(layer_tensors(&w.cfg, 2).is_err());
        assert!(expected_dims(&w.cfg, 99, LayerTensor::AttnQ).is_err());
        let mut short = w.cfg.clone();
        short.swa.truncate(1);
        let e = layer_tensors(&short, 1).unwrap_err();
        assert!(e.0.contains("layer 1"), "{e}");
    }

    /// The tiny builder plus the loop tensors of its one core layer (layer 1)
    /// in the mainline layout.
    fn with_loop(mut b: Builder) -> Builder {
        let cfg = InklingConfig::from_header(&Header::parse(&b.clone().bytes()).unwrap()).unwrap();
        for layer in cfg.loop_start..cfg.loop_end {
            for (n, dims) in loop_tensors(&cfg, layer) {
                let count = usize::try_from(dims.iter().product::<u64>()).unwrap();
                b = b.tensor(&n, &dims, GGML_F32, &vec![0u8; count * 4]);
            }
        }
        b
    }

    #[test]
    fn mainline_loop_tensors_are_checked_and_named_when_missing() {
        let b = with_loop(with_layers(tiny_builder(), None));
        let w = Weights::new(Header::parse(&b.bytes()).unwrap()).unwrap();
        assert!(w.unmapped().is_empty(), "{:?}", w.unmapped());
        // the same model without its loop tensors is refused by name
        let b = with_layers(tiny_builder(), None);
        let e = Weights::new(Header::parse(&b.bytes()).unwrap()).unwrap_err();
        assert!(e.0.contains("blk.1.loop_"), "{e}");
    }

    #[test]
    fn a_stray_tensor_is_reported_as_unmapped() {
        let b = with_loop(with_layers(tiny_builder(), None)).tensor(
            "blk.0.mystery.weight",
            &[8],
            GGML_F32,
            &[0u8; 32],
        );
        let w = Weights::new(Header::parse(&b.bytes()).unwrap()).unwrap();
        assert_eq!(w.unmapped(), vec!["blk.0.mystery.weight".to_string()]);
    }

    #[test]
    fn loop_tensor_names_follow_the_layout() {
        use crate::config::Layout;
        use crate::layout::{Ctrl, LoopPart, loop_ctrl_name};
        assert_eq!(
            loop_ctrl_name(Layout::Mainline, 6, Ctrl::Q, LoopPart::Down),
            "blk.6.loop_q_ctrl_down.weight"
        );
        assert_eq!(
            loop_ctrl_name(Layout::Unsloth, 6, Ctrl::Q, LoopPart::Down),
            "blk.6.loop_attn_down.weight"
        );
        assert_eq!(
            loop_ctrl_name(Layout::Mainline, 17, Ctrl::Ffn, LoopPart::Forget),
            "blk.17.loop_ffn_ctrl_forget.weight"
        );
        assert_eq!(
            loop_ctrl_name(Layout::Unsloth, 17, Ctrl::Ffn, LoopPart::Forget),
            "blk.17.loop_mlp_forget.weight"
        );
        assert_eq!(
            loop_ctrl_name(Layout::Unsloth, 9, Ctrl::V, LoopPart::Gain),
            "blk.9.loop_v_gain.weight"
        );
    }
}
