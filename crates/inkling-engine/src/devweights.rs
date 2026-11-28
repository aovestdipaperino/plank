//! The model's weights as device references for the decode graph: every
//! tensor bound to flint's whole-file no-copy buffer when Metal accepts one
//! that large (no copy, the pages stay the mapping's), else copied tensor by
//! tensor; NVFP4 scales and unsloth's message queries are small owned
//! buffers.
//!
//! Every tensor's dims are checked against the config before it is bound:
//! on the whole-file buffer the kernels' range checks only see the end of
//! the file, so a tensor of the wrong size would silently read its
//! neighbour.

#![expect(
    clippy::many_single_char_names,
    reason = "b binder, l layout, h hidden, r rank, n name: the brief's names"
)]

use std::sync::Arc;

use candle_core::{DType, MetalDevice, Storage, Tensor};
use candle_metal_kernels::metal::Buffer;
use flint_engine::file::GgufFile;
use flint_engine::nvfp4::kernels::file_buffer;

use crate::config::InklingConfig;
use crate::kernels::{At, CtrlMats, DevExperts, DevMat, shared_bytes, shared_f32};
use crate::layout::{
    Ctrl, Global, LayerTensor, LoopPart, expert_scale_name, global_name, loop_ctrl_name, name,
};
use crate::loops::message_queries;
use crate::quant::{GGML_BF16, GGML_F32, GGML_NVFP4, bf16_exact};
use crate::reflayer0::{GgufSource, WeightSource};
use crate::weights::expected_dims;
use crate::{Result, err};

/// An f32 vector on the device.
#[derive(Debug, Clone)]
pub struct DevVec {
    pub buf: Buffer,
    pub off: usize,
    pub len: usize,
}

impl DevVec {
    #[must_use]
    pub fn at(&self) -> At<'_> {
        (&self.buf, self.off)
    }
}

/// One physical layer on the device.
#[derive(Debug)]
pub struct DevLayer {
    pub swa: bool,
    /// SWA: `attn_norm` three times; full attention: the Q, K, V input norms.
    pub norms: [DevVec; 3],
    pub wq: DevMat,
    pub wk: DevMat,
    pub wv: DevMat,
    pub wo: DevMat,
    pub wgate: DevMat,
    pub wrel: DevMat,
    pub wsink: DevMat,
    pub kconv_proj: Option<DevMat>,
    pub vconv_proj: Option<DevMat>,
    pub q_clip: DevVec,
    pub rel_clip: DevVec,
    pub rel_bias: DevVec,
    pub k_conv: DevVec,
    pub v_conv: DevVec,
    pub post_conv: DevVec,
    pub ffn_post_conv: DevVec,
    pub attn_res_query: Option<DevVec>,
    pub ffn_res_query: DevVec,
    pub ffn_norm: DevVec,
    pub router: DevMat,
    pub exp_bias: Option<DevVec>,
    pub gate_up: DevExperts,
    pub down: DevExperts,
    /// Core layers: the Q, K, V, FFN controllers and the four message
    /// queries `[4][hidden]`.
    pub ctrl: Option<(Vec<CtrlMats>, DevVec)>,
}

/// The whole model on the device.
#[derive(Debug)]
pub struct DevModel {
    pub layers: Vec<DevLayer>,
    pub tok_norm: DevVec,
    pub out_norm: DevVec,
    pub out_res_query: DevVec,
    pub output: DevMat,
    /// Whether the tensors were bound to the whole-file no-copy buffer
    /// (else each was copied into a buffer of its own). The narrowed
    /// controllers ([`Self::ctrl_bf16`]) live in buffers of their own either
    /// way: on mainline's no-copy load that is 144 tensors, ~57 MB resident
    /// on top of the mapped file.
    pub no_copy: bool,
    /// Controller projections narrowed from F32 to BF16 at load (losslessly;
    /// `quant::bf16_exact`; down on its own, gain and forget only together).
    /// "Half the bytes" is per decode step: the candle prefill still reads
    /// the F32 controllers from the file.
    pub ctrl_bf16: usize,
}

struct Binder<'a> {
    file: &'a GgufFile,
    src: GgufSource<'a>,
    dev: &'a MetalDevice,
    whole: Option<Arc<Buffer>>,
    /// Whether [`Self::ctrl_mats`] narrows exactly-BF16 F32 controllers.
    narrow: bool,
}

impl Binder<'_> {
    /// Tensor `n`'s buffer, byte offset and type, after checking its dims
    /// are exactly `want` (`ne0` first).
    fn raw(&self, n: &str, want: &[u64]) -> Result<(Buffer, usize, u32, Vec<usize>)> {
        let (bytes, ty, dims) = self.info(n, want)?;
        let info = self.file.header.tensor(n)?;
        Ok(match &self.whole {
            Some(b) => {
                let off = usize::try_from(info.offset).map_err(|_| err(format!("{n} offset")))?;
                (b.as_ref().clone(), off, ty, dims)
            }
            None => (shared_bytes(self.dev, bytes)?, 0, ty, dims),
        })
    }

    /// Tensor `n`'s bytes, type and dims, after checking the dims are
    /// exactly `want` (`ne0` first).
    fn info(&self, n: &str, want: &[u64]) -> Result<(&[u8], u32, Vec<usize>)> {
        let (bytes, ty, dims) = self.src.info(n)?;
        if dims.len() != want.len() || dims.iter().zip(want).any(|(d, w)| *d as u64 != *w) {
            return Err(err(format!(
                "{n} has dims {dims:?}, the config wants {want:?}"
            )));
        }
        Ok((bytes, ty, dims))
    }

    fn mat(&self, n: &str, want: &[u64]) -> Result<DevMat> {
        let (buf, off, ty, dims) = self.raw(n, want)?;
        let [cols, rows] = dims[..] else {
            return Err(err(format!("{n} is not 2-D: {dims:?}")));
        };
        Ok(DevMat {
            buf,
            off,
            ty,
            cols,
            rows,
        })
    }

    /// Tensor `n` (2-D, dims `want`) narrowed to BF16 bytes, when narrowing
    /// is on, it is F32 and its every value is exactly BF16 (mainline's
    /// controllers); else `None`. Nothing is copied when it is not narrowed.
    fn bf16_of(&self, n: &str, want: &[u64]) -> Result<Option<(Vec<u8>, usize, usize)>> {
        if !self.narrow {
            return Ok(None);
        }
        let (bytes, ty, dims) = self.info(n, want)?;
        let [cols, rows] = dims[..] else {
            return Err(err(format!("{n} is not 2-D: {dims:?}")));
        };
        Ok(if ty == GGML_F32 {
            bf16_exact(bytes).map(|b| (b, cols, rows))
        } else {
            None
        })
    }

    /// A BF16 matrix in a buffer of its own, from [`Self::bf16_of`].
    fn bf16_mat(&self, (b, cols, rows): (Vec<u8>, usize, usize)) -> Result<DevMat> {
        Ok(DevMat {
            buf: shared_bytes(self.dev, &b)?,
            off: 0,
            ty: GGML_BF16,
            cols,
            rows,
        })
    }

    /// One controller's `[down, gain, forget]` projections, as [`Self::mat`]
    /// binds them, except that exactly-BF16 F32 projections are narrowed
    /// into BF16 buffers of their own, half the bytes for the same values:
    /// down on its own (its kernel follows its type), gain and forget
    /// together or not at all (the up kernel reads both as one type).
    /// Returns how many of the three were narrowed.
    fn ctrl_mats(
        &self,
        [down, gain, forget]: [&str; 3],
        hidden: u64,
        rank: u64,
    ) -> Result<(CtrlMats, usize)> {
        let (dw, uw) = ([2 * hidden, rank], [rank, hidden]);
        let (down, nd) = match self.bf16_of(down, &dw)? {
            Some(b) => (self.bf16_mat(b)?, 1),
            None => (self.mat(down, &dw)?, 0),
        };
        let (gain, forget, nu) = match (self.bf16_of(gain, &uw)?, self.bf16_of(forget, &uw)?) {
            (Some(g), Some(f)) => (self.bf16_mat(g)?, self.bf16_mat(f)?, 2),
            _ => (self.mat(gain, &uw)?, self.mat(forget, &uw)?, 0),
        };
        Ok((CtrlMats { down, gain, forget }, nd + nu))
    }

    fn vec(&self, n: &str, want: &[u64]) -> Result<DevVec> {
        let (buf, off, ty, dims) = self.raw(n, want)?;
        if ty != GGML_F32 {
            return Err(err(format!(
                "{n} is ggml type {ty}, the graph reads it as F32"
            )));
        }
        Ok(DevVec {
            buf,
            off,
            len: dims.iter().product(),
        })
    }

    fn experts(&self, cfg: &InklingConfig, layer: usize, t: LayerTensor) -> Result<DevExperts> {
        let n = name(cfg.layout, layer, t);
        let (buf, off, ty, dims) = self.raw(&n, &expected_dims(cfg, layer, t)?)?;
        let [cols, rows, experts] = dims[..] else {
            return Err(err(format!("{n} is not 3-D: {dims:?}")));
        };
        // the kernels read the scales from the start of their buffer, so
        // they are copied out of the file into one of their own
        let scales = if ty == GGML_NVFP4 {
            let s = self.src.f32s(&expert_scale_name(layer, t))?;
            if s.len() != experts {
                return Err(err(format!(
                    "{n}: {} scales for {experts} experts",
                    s.len()
                )));
            }
            Some(shared_f32(self.dev, &s)?)
        } else {
            None
        };
        Ok(DevExperts {
            buf,
            off,
            ty,
            cols,
            rows,
            experts,
            scales,
        })
    }
}

impl DevModel {
    /// Every layer's gate/up, down and selection bias: clones of the bound
    /// references (the same buffers, no copy), for the prefill to share
    /// ([`crate::prefill::PrefillModel::with_experts`]).
    #[must_use]
    pub(crate) fn experts(&self) -> Vec<LayerExperts> {
        self.layers
            .iter()
            .map(|l| (l.gate_up.clone(), l.down.clone(), l.exp_bias.clone()))
            .collect()
    }

    /// Binds every tensor the graph reads, on the whole-file buffer when
    /// Metal accepts one.
    ///
    /// # Errors
    /// A missing tensor, an unexpected type or shape, or a device failure.
    pub fn new(file: &GgufFile, cfg: &InklingConfig, dev: &MetalDevice) -> Result<Self> {
        Self::bind(file, cfg, dev, file_buffer(dev, file.mapped_file())?, true)
    }

    /// [`Self::new`] without narrowing the controllers, for the test that
    /// shows the narrowing changes no bit.
    #[cfg(test)]
    pub(crate) fn new_unnarrowed(
        file: &GgufFile,
        cfg: &InklingConfig,
        dev: &MetalDevice,
    ) -> Result<Self> {
        Self::bind(file, cfg, dev, file_buffer(dev, file.mapped_file())?, false)
    }

    /// [`Self::new`] with every tensor copied into a buffer of its own, the
    /// path a file too large for one Metal buffer takes.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn new_copied(file: &GgufFile, cfg: &InklingConfig, dev: &MetalDevice) -> Result<Self> {
        Self::bind(file, cfg, dev, None, true)
    }

    #[expect(clippy::too_many_lines, reason = "one binding per tensor")]
    fn bind(
        file: &GgufFile,
        cfg: &InklingConfig,
        dev: &MetalDevice,
        whole: Option<Arc<Buffer>>,
        narrow: bool,
    ) -> Result<Self> {
        use LayerTensor as T;
        let no_copy = whole.is_some();
        let b = Binder {
            file,
            src: GgufSource::new(file),
            dev,
            whole,
            narrow,
        };
        let mut ctrl_bf16 = 0usize;
        let l = cfg.layout;
        let (h, r) = (cfg.hidden as u64, cfg.gate_rank as u64);
        let mut layers = Vec::with_capacity(cfg.physical_layers);
        for i in 0..cfg.physical_layers {
            let n = |t| name(l, i, t);
            let dims = |t| expected_dims(cfg, i, t);
            let mat = |t| b.mat(&n(t), &dims(t)?);
            let vec = |t| b.vec(&n(t), &dims(t)?);
            let swa = *cfg
                .swa
                .get(i)
                .ok_or_else(|| err(format!("layer {i} is outside the swa pattern")))?;
            let norms = if swa {
                let w = vec(T::AttnNorm)?;
                [w.clone(), w.clone(), w]
            } else {
                [
                    vec(T::AttnQInpNorm)?,
                    vec(T::AttnKInpNorm)?,
                    vec(T::AttnVInpNorm)?,
                ]
            };
            let ctrl = if (cfg.loop_start..cfg.loop_end).contains(&i) {
                let mut mats = Vec::with_capacity(Ctrl::ALL.len());
                for c in Ctrl::ALL {
                    let names = [LoopPart::Down, LoopPart::Gain, LoopPart::Forget]
                        .map(|p| loop_ctrl_name(l, i, c, p));
                    let (m, narrowed) = b.ctrl_mats(names.each_ref().map(String::as_str), h, r)?;
                    ctrl_bf16 += narrowed;
                    mats.push(m);
                }
                let q = message_queries(cfg, &b.src, i)?.concat();
                if q.len() != 4 * cfg.hidden {
                    return Err(err(format!(
                        "layer {i}: {} message query values, want {}",
                        q.len(),
                        4 * cfg.hidden
                    )));
                }
                let len = q.len();
                Some((
                    mats,
                    DevVec {
                        buf: shared_f32(dev, &q)?,
                        off: 0,
                        len,
                    },
                ))
            } else {
                None
            };
            let has = |t| b.src.has(&n(t));
            layers.push(DevLayer {
                swa,
                norms,
                wq: mat(T::AttnQ)?,
                wk: mat(T::AttnK)?,
                wv: mat(T::AttnV)?,
                wo: mat(T::AttnOutput)?,
                wgate: mat(T::AttnGate)?,
                wrel: mat(T::AttnRel)?,
                wsink: mat(T::AttnSinkProj)?,
                kconv_proj: if swa {
                    None
                } else {
                    Some(mat(T::AttnKConvProj)?)
                },
                vconv_proj: if swa {
                    None
                } else {
                    Some(mat(T::AttnVConvProj)?)
                },
                q_clip: vec(T::AttnQClip)?,
                rel_clip: vec(T::AttnRelClip)?,
                rel_bias: vec(T::AttnRelBias)?,
                k_conv: vec(T::AttnKConv)?,
                v_conv: vec(T::AttnVConv)?,
                post_conv: vec(T::AttnPostConv)?,
                ffn_post_conv: vec(T::FfnPostConv)?,
                attn_res_query: if i == 0 {
                    None
                } else {
                    Some(vec(T::AttnResQuery)?)
                },
                ffn_res_query: vec(T::FfnResQuery)?,
                ffn_norm: vec(T::FfnNorm)?,
                router: mat(T::FfnGateInp)?,
                exp_bias: if has(T::ExpProbsBias) {
                    Some(vec(T::ExpProbsBias)?)
                } else {
                    None
                },
                gate_up: b.experts(cfg, i, T::FfnGateUpExps)?,
                down: b.experts(cfg, i, T::FfnDownExps)?,
                ctrl,
            });
        }
        Ok(Self {
            layers,
            tok_norm: b.vec(global_name(Global::TokenEmbdNorm), &[h])?,
            out_norm: b.vec(global_name(Global::OutputNorm), &[h])?,
            out_res_query: b.vec(global_name(Global::OutputResQuery), &[h])?,
            output: b.mat(global_name(Global::Output), &[h, cfg.vocab_padded as u64])?,
            no_copy,
            ctrl_bf16,
        })
    }
}

/// One layer's routed experts for the prefill: gate/up, down and the
/// selection bias.
pub(crate) type LayerExperts = (DevExperts, DevExperts, Option<DevVec>);

/// Every layer's expert tensors and selection bias, bound as the decode
/// graph binds them: on the whole-file no-copy buffer when Metal accepts
/// one, else copied tensor by tensor (the NVFP4 scales are always copied).
///
/// # Errors
/// As [`DevModel::new`].
pub(crate) fn bind_experts(
    file: &GgufFile,
    cfg: &InklingConfig,
    dev: &MetalDevice,
) -> Result<Vec<LayerExperts>> {
    let b = Binder {
        file,
        src: GgufSource::new(file),
        dev,
        whole: file_buffer(dev, file.mapped_file())?,
        narrow: false,
    };
    (0..cfg.physical_layers)
        .map(|i| {
            let bias = name(cfg.layout, i, LayerTensor::ExpProbsBias);
            Ok((
                b.experts(cfg, i, LayerTensor::FfnGateUpExps)?,
                b.experts(cfg, i, LayerTensor::FfnDownExps)?,
                if b.src.has(&bias) {
                    Some(b.vec(&bias, &expected_dims(cfg, i, LayerTensor::ExpProbsBias)?)?)
                } else {
                    None
                },
            ))
        })
        .collect()
}

/// A contiguous f32 Metal tensor's buffer and the byte offset its data
/// starts at. The caller keeps the tensor alive while the buffer is used.
///
/// # Errors
/// Not f32, not contiguous, or not on Metal.
pub fn tensor_at(t: &Tensor) -> Result<(Buffer, usize)> {
    if t.dtype() != DType::F32 || !t.is_contiguous() {
        return Err(err("decode graph: a state tensor is not contiguous f32"));
    }
    let (store, layout) = t.storage_and_layout();
    let Storage::Metal(m) = &*store else {
        return Err(err("decode graph: a state tensor is not on Metal"));
    };
    Ok((m.buffer().clone(), layout.start_offset() * 4))
}

/// A contiguous f32 or f16 Metal tensor's buffer and the byte offset its
/// data starts at (a K/V cache of either type). The caller keeps the tensor
/// alive while the buffer is used.
///
/// # Errors
/// Another dtype, not contiguous, or not on Metal.
pub(crate) fn tensor_bytes_at(t: &Tensor) -> Result<(Buffer, usize)> {
    let unit = match t.dtype() {
        DType::F32 => 4,
        DType::F16 => 2,
        d => return Err(err(format!("decode graph: a state tensor of dtype {d:?}"))),
    };
    if !t.is_contiguous() {
        return Err(err("decode graph: a state tensor is not contiguous"));
    }
    let (store, layout) = t.storage_and_layout();
    let Storage::Metal(m) = &*store else {
        return Err(err("decode graph: a state tensor is not on Metal"));
    };
    Ok((m.buffer().clone(), layout.start_offset() * unit))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{Ew, Gpu, ew, read_f32, zeros_f32};
    use crate::testmodel::{gguf_bytes, synth_model, tiny_model_cfg};

    #[test]
    fn a_tensor_of_the_wrong_size_is_refused_on_both_binding_paths() {
        let Some(g) = Gpu::new() else { return };
        let c = tiny_model_cfg();
        let good = GgufFile::from_bytes(&gguf_bytes(&c, &synth_model(&c))).unwrap();
        assert!(DevModel::new(&good, &c, &g.dev).unwrap().no_copy);
        assert!(!DevModel::new_copied(&good, &c, &g.dev).unwrap().no_copy);
        // layer 1 (full attention) with one relative-bias row too many, and
        // layer 2's router one expert short: either would read a neighbour
        // on the whole-file buffer
        let rel = name(c.layout, 1, LayerTensor::AttnRelBias);
        let router = name(c.layout, 2, LayerTensor::FfnGateInp);
        for (n, dims) in [
            (&rel, vec![c.n_relative, c.relative_extent + 1]),
            (&router, vec![c.hidden, c.experts - 1]),
        ] {
            let mut s = synth_model(&c);
            s.set(n, &dims, vec![0.1; dims.iter().product()]);
            let file = GgufFile::from_bytes(&gguf_bytes(&c, &s)).unwrap();
            for copied in [false, true] {
                let r = if copied {
                    DevModel::new_copied(&file, &c, &g.dev)
                } else {
                    DevModel::new(&file, &c, &g.dev)
                };
                let e = r.unwrap_err().0;
                assert!(e.contains(n.as_str()) && e.contains("dims"), "{e}");
            }
        }
    }

    #[test]
    fn tensor_at_gives_the_buffer_and_offset_and_refuses_other_tensors() {
        let Some(g) = Gpu::new() else { return };
        let d = candle_core::Device::Metal(g.dev.clone());
        let t = Tensor::arange(0f32, 12.0, &d)
            .unwrap()
            .reshape((3, 4))
            .unwrap();
        let rows = t.narrow(0, 1, 2).unwrap();
        d.synchronize().unwrap();
        for (x, want) in [(&t, 0usize..12), (&rows, 4..12)] {
            let (b, off) = tensor_at(x).unwrap();
            let n = x.elem_count();
            let out = zeros_f32(&g.dev, n).unwrap();
            g.q.run(|e| ew(&g.k, e, Ew::Copy, (&b, off), (&b, off), (&out, 0), n))
                .unwrap();
            let got = read_f32(&out, 0, n).unwrap();
            #[expect(clippy::cast_precision_loss, reason = "small integers")]
            let want: Vec<f32> = want.map(|i| i as f32).collect();
            assert_eq!(got, want);
        }
        assert_eq!(tensor_at(&rows).unwrap().1, 16);
        assert!(tensor_at(&t.t().unwrap()).is_err(), "not contiguous");
        assert!(tensor_at(&t.to_dtype(DType::F16).unwrap()).is_err(), "f16");
        let cpu = Tensor::zeros((2, 2), DType::F32, &candle_core::Device::Cpu).unwrap();
        assert!(tensor_at(&cpu).is_err(), "on the CPU");
    }

    #[test]
    fn tensor_bytes_at_gives_byte_offsets_for_f32_and_f16() {
        let Some(g) = Gpu::new() else { return };
        let d = candle_core::Device::Metal(g.dev.clone());
        let t = Tensor::arange(0f32, 12.0, &d)
            .unwrap()
            .reshape((3, 4))
            .unwrap();
        let h = t.to_dtype(DType::F16).unwrap();
        d.synchronize().unwrap();
        let f_rows = t.narrow(0, 1, 2).unwrap();
        let h_rows = h.narrow(0, 1, 2).unwrap();
        assert_eq!(tensor_bytes_at(&f_rows).unwrap().1, 16);
        assert_eq!(tensor_bytes_at(&h_rows).unwrap().1, 8);
        let (b, off) = tensor_bytes_at(&h_rows).unwrap();
        // the halves at that byte offset are rows 1 and 2
        let raw = read_f32(&b, 0, 6).unwrap();
        let bytes: Vec<u8> = raw.iter().flat_map(|v| v.to_le_bytes()).collect();
        let got: Vec<f32> = bytes[off..off + 16]
            .chunks(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect();
        assert_eq!(got, vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]);
        assert!(tensor_bytes_at(&h.t().unwrap()).is_err(), "not contiguous");
        assert!(
            tensor_bytes_at(&t.to_dtype(DType::BF16).unwrap()).is_err(),
            "bf16"
        );
        let cpu = Tensor::zeros((2, 2), DType::F16, &candle_core::Device::Cpu).unwrap();
        assert!(tensor_bytes_at(&cpu).is_err(), "on the CPU");
    }

    /// A controller the kernels would refuse (gain and forget of two types)
    /// fails when the graph is built, not at its first step.
    #[test]
    fn a_controller_the_kernels_refuse_fails_the_graph_build() {
        use crate::decode::DecodeGraph;
        let Some(g) = Gpu::new() else { return };
        let c = tiny_model_cfg();
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &synth_model(&c))).unwrap();
        assert!(
            DecodeGraph::new(&c, DevModel::new(&file, &c, &g.dev).unwrap(), &g.dev, 32, 1).is_ok()
        );
        let e = DecodeGraph::new(&c, DevModel::new(&file, &c, &g.dev).unwrap(), &g.dev, 32, 0)
            .unwrap_err();
        assert!(format!("{e:?}").contains("at least one token"), "{e:?}");
        let mut m = DevModel::new(&file, &c, &g.dev).unwrap();
        m.layers[c.loop_start].ctrl.as_mut().unwrap().0[1].gain.ty = GGML_BF16;
        let e = DecodeGraph::new(&c, m, &g.dev, 32, 1).unwrap_err();
        assert!(format!("{e:?}").contains("must share one type"), "{e:?}");
    }

    /// A tiny model whose controller weights are exactly BF16 values (as
    /// mainline's F32 controllers are): the loader narrows them, and the
    /// graph's logits are bit-identical to the unnarrowed model's.
    #[test]
    fn narrowed_controllers_decode_bit_for_bit_like_the_f32_ones() {
        use crate::decode::DecodeGraph;
        use crate::prefill::DevState;
        use crate::reflayer0::{GgufSource, embed_rows};
        let Some(g) = Gpu::new() else { return };
        let c = tiny_model_cfg();
        let mut s = synth_model(&c);
        for layer in c.loop_start..c.loop_end {
            for (n, dims) in crate::weights::loop_tensors(&c, layer) {
                if n.contains("ctrl") {
                    let dims: Vec<usize> =
                        dims.iter().map(|d| usize::try_from(*d).unwrap()).collect();
                    let v: Vec<f32> = s.t[&n]
                        .1
                        .iter()
                        .map(|x| f32::from_bits(x.to_bits() & 0xffff_0000))
                        .collect();
                    s.set(&n, &dims, v);
                }
            }
        }
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &s)).unwrap();
        let narrowed = DevModel::new(&file, &c, &g.dev).unwrap();
        assert_eq!(narrowed.ctrl_bf16, 3 * 4 * (c.loop_end - c.loop_start));
        let plain = DevModel::new_unnarrowed(&file, &c, &g.dev).unwrap();
        assert_eq!(plain.ctrl_bf16, 0);
        let cdev = candle_core::Device::Metal(g.dev.clone());
        let run = |m: DevModel| {
            let graph = DecodeGraph::new(&c, m, &g.dev, 32, 1).unwrap();
            let mut st = DevState::new(&c, 32, &cdev).unwrap();
            let src = GgufSource::new(&file);
            (0..12i32)
                .map(|t| {
                    let row = embed_rows(&c, &src, &[t % 10]).unwrap().pop().unwrap();
                    graph
                        .step(&mut st, &row)
                        .unwrap()
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(run(narrowed), run(plain));
        // the synthetic F32 controllers of every other test are not exact:
        // they stay F32
        let file = GgufFile::from_bytes(&gguf_bytes(&c, &synth_model(&c))).unwrap();
        assert_eq!(DevModel::new(&file, &c, &g.dev).unwrap().ctrl_bf16, 0);
    }
}
