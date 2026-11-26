//! The tensor directory of one GGUF, validated against the configuration.

use flint_engine::gguf::{Header, TensorInfo};

use crate::config::InklingConfig;
use crate::layout::{Global, LayerTensor, global_name, name};
use crate::{Result, err};

/// Every per-layer tensor the resolver checks.
pub const ALL_LAYER_TENSORS: &[LayerTensor] = &[
    LayerTensor::AttnNorm,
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

/// The dims (`ne0` first) the GGUF must hold for `t` in `layer`.
#[must_use]
pub fn expected_dims(c: &InklingConfig, layer: usize, t: LayerTensor) -> Vec<u64> {
    let d = |v: usize| v as u64;
    let q = c.heads * c.head_dim;
    let kv = c.kv_heads * c.head_dim;
    let extent = if c.swa[layer] {
        c.sliding_window
    } else {
        c.relative_extent
    };
    match t {
        LayerTensor::AttnNorm | LayerTensor::FfnNorm | LayerTensor::FfnResQuery => {
            vec![d(c.hidden)]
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
        LayerTensor::AttnResQuery => vec![d(c.hidden), if c.swa[layer] { 1 } else { 3 }],
        LayerTensor::FfnGateInp => vec![d(c.hidden), d(c.experts)],
        LayerTensor::ExpProbsBias => vec![d(c.experts)],
        LayerTensor::FfnGateUpExps => vec![d(c.hidden), d(2 * c.expert_ffn), d(c.experts)],
        LayerTensor::FfnDownExps => vec![d(c.expert_ffn), d(c.hidden), d(c.experts)],
    }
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
            for t in ALL_LAYER_TENSORS {
                if layer == 0 && *t == LayerTensor::AttnResQuery {
                    continue;
                }
                let info = self.header.tensor(&name(c.layout, layer, *t))?;
                let want = expected_dims(c, layer, *t);
                if info.dims != want {
                    return Err(err(format!(
                        "tensor {} has dims {:?}, want {want:?}",
                        info.name, info.dims
                    )));
                }
            }
        }
        Ok(())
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
            for t in ALL_LAYER_TENSORS {
                if Some((layer, *t)) == skip || (layer == 0 && *t == LayerTensor::AttnResQuery) {
                    continue;
                }
                let dims = expected_dims(&cfg, layer, *t);
                let n = usize::try_from(dims.iter().product::<u64>()).unwrap();
                b = b.tensor(
                    &crate::layout::name(cfg.layout, layer, *t),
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
        let b = with_layers(tiny_builder(), None);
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
    fn layer_zero_has_no_attention_residual_query_but_later_layers_do() {
        let cfg_b = with_layers(tiny_builder(), None);
        let w = Weights::new(Header::parse(&cfg_b.bytes()).unwrap()).unwrap();
        assert!(w.info(0, LayerTensor::AttnResQuery).is_err());
        assert!(w.info(1, LayerTensor::AttnResQuery).is_ok());
    }
}
