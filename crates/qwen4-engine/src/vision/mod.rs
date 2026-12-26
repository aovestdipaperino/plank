// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Native Rust vision encoders (`mmproj` GGUF) for Qwen4 (`qwen3vl_merger`) and
//! `NemoChonk` (`pixtral`). Pure safe Rust, multi-threaded over `std::thread::scope`.

pub mod pixtral;
pub mod qwen4;

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::gguf::Gguf;
use crate::quant::{bf16, f16, f32 as qf32, q8_0};
use crate::{Error, Result};

const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_BF16: u32 = 30;

/// Encoded visual embeddings ready to inject into an LLM prefill pass.
#[derive(Debug, Clone)]
pub struct VisionOutput {
    /// Flat row-major `[token_count × embd_dim]` float embeddings.
    pub data: Vec<f32>,
    /// Number of visual tokens (rows in `data`).
    pub token_count: u32,
    /// Post-merge grid width (for M-RoPE / layout).
    pub grid_width: u32,
    /// Post-merge grid height (for M-RoPE / layout).
    pub grid_height: u32,
    /// Original image width in pixels.
    pub width: u32,
    /// Original image height in pixels.
    pub height: u32,
    /// Resized image width in pixels fed to the `ViT`.
    pub content_width: u32,
    /// Resized image height in pixels fed to the `ViT`.
    pub content_height: u32,
    /// 32-byte deterministic fingerprint of the decoded RGB pixels.
    pub fingerprint: [u8; 32],
}

/// Decoded RGB8 image.
pub(crate) struct RgbImage {
    pub width: usize,
    pub height: usize,
    /// Row-major RGB bytes (`width * height * 3`).
    pub rgb: Vec<u8>,
}

/// Decodes a PNG or JPEG file into RGB8 and computes its 32-byte fingerprint.
pub(crate) fn load_rgb_image(path: &Path) -> Result<(RgbImage, [u8; 32])> {
    let img = image::open(path)
        .map_err(|e| Error::Format(format!("vision: decode {}: {e}", path.display())))?;
    let rgb_img = img.to_rgb8();
    let width = usize::try_from(rgb_img.width()).unwrap_or(0);
    let height = usize::try_from(rgb_img.height()).unwrap_or(0);
    if width == 0 || height == 0 {
        return Err(Error::Format(format!(
            "vision: empty image {}",
            path.display()
        )));
    }
    let rgb = rgb_img.into_raw();
    let fp = fingerprint_rgb(width, height, &rgb);
    Ok((RgbImage { width, height, rgb }, fp))
}

/// Deterministic 32-byte fingerprint of `(width, height, rgb)` using four
/// independent FNV-1a-style 64-bit lanes.
fn fingerprint_rgb(width: usize, height: usize, rgb: &[u8]) -> [u8; 32] {
    let mut s = [
        0xcbf2_9ce4_8422_2325u64 ^ (width as u64),
        0x8422_2325_cbf2_9ce4u64 ^ (height as u64),
        0x9e37_79b9_7f4a_7c15u64 ^ (rgb.len() as u64),
        0xbf58_476d_1ce4_e5b9u64,
    ];
    for (i, chunk) in rgb.chunks(8).enumerate() {
        let mut word = 0u64;
        for (j, &b) in chunk.iter().enumerate() {
            word |= u64::from(b) << (j * 8);
        }
        let lane = i & 3;
        s[lane] ^= word;
        s[lane] = s[lane].wrapping_mul(0x0000_0100_0000_01b3);
    }
    for v in &mut s {
        *v ^= *v >> 30;
        *v = v.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        *v ^= *v >> 27;
        *v = v.wrapping_mul(0x94d0_49bb_1331_11eb);
        *v ^= *v >> 31;
    }
    let mut out = [0u8; 32];
    for (i, v) in s.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
    }
    out
}

/// Cubic Catmull-Rom / `OpenCV` bicubic kernel (`a = -0.75` for `OpenCV` bicubic,
/// `a = -0.5` for PIL bicubic).
fn bicubic_weight(x: f32, a: f32) -> f32 {
    let ax = x.abs();
    if ax <= 1.0 {
        ((a + 2.0) * ax - (a + 3.0)) * ax * ax + 1.0
    } else if ax < 2.0 {
        (((a * ax - 5.0 * a) * ax + 8.0 * a) * ax) - 4.0 * a
    } else {
        0.0
    }
}

/// Resizes an RGB8 image to `(dst_w, dst_h)` using bicubic interpolation and
/// normalizes into planar CHW `f32` (`[3, dst_h, dst_w]`).
/// `a = -0.75` matches `OpenCV` `INTER_CUBIC` (Pixtral); `a = -0.5` matches PIL
/// bicubic (`Qwen3VL`).
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "pixel coordinates fit well within f32/isize"
)]
pub(crate) fn resize_and_normalize_chw(
    img: &RgbImage,
    dst_w: usize,
    dst_h: usize,
    mean: [f32; 3],
    std: [f32; 3],
    cubic_a: f32,
) -> Vec<f32> {
    let src_w = img.width;
    let src_h = img.height;
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;

    // Precompute horizontal taps.
    let mut x_idx = vec![[0usize; 4]; dst_w];
    let mut x_w = vec![[0.0f32; 4]; dst_w];
    for dx in 0..dst_w {
        let sx = (dx as f32 + 0.5) * scale_x - 0.5;
        let ix = sx.floor() as isize;
        let fx = sx - ix as f32;
        let mut sum = 0.0f32;
        for k in 0..4usize {
            let p = (ix + k.cast_signed() - 1).clamp(0, src_w.cast_signed() - 1) as usize;
            let w = bicubic_weight(fx - (k as f32 - 1.0), cubic_a);
            x_idx[dx][k] = p;
            x_w[dx][k] = w;
            sum += w;
        }
        if sum != 0.0 {
            for wt in &mut x_w[dx] {
                *wt /= sum;
            }
        }
    }

    // Horizontal pass into f32 [src_h, dst_w, 3].
    let mut tmp = vec![0.0f32; src_h * dst_w * 3];
    for sy in 0..src_h {
        let row_src = &img.rgb[sy * src_w * 3..(sy + 1) * src_w * 3];
        let row_dst = &mut tmp[sy * dst_w * 3..(sy + 1) * dst_w * 3];
        for dx in 0..dst_w {
            let mut acc_r = 0.0f32;
            let mut acc_g = 0.0f32;
            let mut acc_b = 0.0f32;
            for tap in 0..4 {
                let base = x_idx[dx][tap] * 3;
                let wt = x_w[dx][tap];
                acc_r += f32::from(row_src[base]) * wt;
                acc_g += f32::from(row_src[base + 1]) * wt;
                acc_b += f32::from(row_src[base + 2]) * wt;
            }
            row_dst[dx * 3] = acc_r;
            row_dst[dx * 3 + 1] = acc_g;
            row_dst[dx * 3 + 2] = acc_b;
        }
    }

    // Vertical pass + clamp [0, 255] + normalize -> planar CHW [3, dst_h, dst_w].
    let plane = dst_w * dst_h;
    let mut out = vec![0.0f32; 3 * plane];
    let inv_255 = 1.0f32 / 255.0f32;
    let inv_std = [1.0 / std[0], 1.0 / std[1], 1.0 / std[2]];
    for dy in 0..dst_h {
        let sy = (dy as f32 + 0.5) * scale_y - 0.5;
        let iy = sy.floor() as isize;
        let fy = sy - iy as f32;
        let mut y_idx = [0usize; 4];
        let mut y_w = [0.0f32; 4];
        let mut sum = 0.0f32;
        for k in 0..4usize {
            let p = (iy + k.cast_signed() - 1).clamp(0, src_h.cast_signed() - 1) as usize;
            let w = bicubic_weight(fy - (k as f32 - 1.0), cubic_a);
            y_idx[k] = p;
            y_w[k] = w;
            sum += w;
        }
        if sum != 0.0 {
            for wt in &mut y_w {
                *wt /= sum;
            }
        }
        for dx in 0..dst_w {
            let mut rgb = [0.0f32; 3];
            for k in 0..4 {
                let base = (y_idx[k] * dst_w + dx) * 3;
                let w = y_w[k];
                rgb[0] += tmp[base] * w;
                rgb[1] += tmp[base + 1] * w;
                rgb[2] += tmp[base + 2] * w;
            }
            let pix = dy * dst_w + dx;
            for c in 0..3 {
                let v = (rgb[c].clamp(0.0, 255.0) * inv_255 - mean[c]) * inv_std[c];
                out[c * plane + pix] = v;
            }
        }
    }
    out
}

/// A 2D weight matrix `[out_dim, in_dim]` stored in its native GGUF quantization.
pub(crate) struct Matrix {
    pub in_dim: usize,
    pub out_dim: usize,
    pub ggml_type: u32,
    pub row_bytes: usize,
    pub data: Vec<u8>,
}

impl Matrix {
    pub fn load(g: &Gguf, f: &mut File, name: &str) -> Result<Self> {
        let info = g
            .tensor(name)
            .ok_or_else(|| Error::Format(format!("vision: missing tensor {name}")))?;
        if info.dims.len() < 2 {
            return Err(Error::Format(format!(
                "vision: tensor {name} has <2 dims: {:?}",
                info.dims
            )));
        }
        let in_dim = usize::try_from(info.dims[0])
            .map_err(|_| Error::Format(format!("vision: dim overflow on {name}")))?;
        let out_dim = usize::try_from(info.dims[1])
            .map_err(|_| Error::Format(format!("vision: dim overflow on {name}")))?;
        let row_bytes = row_bytes_for(info.ggml_type, in_dim)?;
        let total = row_bytes
            .checked_mul(out_dim)
            .ok_or_else(|| Error::Format(format!("vision: byte overflow on {name}")))?;
        let mut data = vec![0u8; total];
        f.seek(SeekFrom::Start(g.tensor_abs_offset(info)))?;
        f.read_exact(&mut data)?;
        Ok(Self {
            in_dim,
            out_dim,
            ggml_type: info.ggml_type,
            row_bytes,
            data,
        })
    }

    #[inline]
    fn dot_f32(&self, row: usize, x: &[f32]) -> f32 {
        let bytes = &self.data[row * self.row_bytes..(row + 1) * self.row_bytes];
        match self.ggml_type {
            GGML_TYPE_F32 => qf32::dot_f64(bytes, x),
            GGML_TYPE_F16 => f16::dot_f64(bytes, x),
            GGML_TYPE_BF16 => bf16::dot_f64(bytes, x),
            GGML_TYPE_Q8_0 => q8_0::dot_f64(bytes, x),
            _ => 0.0,
        }
    }

    #[inline]
    fn dot_q8(&self, row: usize, x: &q8_0::Activation) -> f32 {
        let bytes = &self.data[row * self.row_bytes..(row + 1) * self.row_bytes];
        q8_0::dot_row(bytes, x, self.in_dim)
    }
}

fn row_bytes_for(ggml_type: u32, in_dim: usize) -> Result<usize> {
    match ggml_type {
        GGML_TYPE_F32 => Ok(in_dim * 4),
        GGML_TYPE_F16 | GGML_TYPE_BF16 => Ok(in_dim * 2),
        GGML_TYPE_Q8_0 => Ok(q8_0::row_bytes(in_dim)),
        other => Err(Error::Unsupported(format!(
            "vision: unsupported tensor type {other}"
        ))),
    }
}

/// Loads a 1D (or flattened N-D) tensor as `Vec<f32>`.
pub(crate) fn load_f32_vec(g: &Gguf, f: &mut File, name: &str) -> Result<Vec<f32>> {
    let info = g
        .tensor(name)
        .ok_or_else(|| Error::Format(format!("vision: missing tensor {name}")))?;
    let mut ne = 1usize;
    for &d in &info.dims {
        let d = usize::try_from(d)
            .map_err(|_| Error::Format(format!("vision: dim overflow on {name}")))?;
        ne = ne
            .checked_mul(d)
            .ok_or_else(|| Error::Format(format!("vision: ne overflow on {name}")))?;
    }
    let nbytes = match info.ggml_type {
        GGML_TYPE_F32 => ne * 4,
        GGML_TYPE_F16 | GGML_TYPE_BF16 => ne * 2,
        other => {
            return Err(Error::Unsupported(format!(
                "vision: unsupported 1D tensor type {other} on {name}"
            )));
        }
    };
    let mut raw = vec![0u8; nbytes];
    f.seek(SeekFrom::Start(g.tensor_abs_offset(info)))?;
    f.read_exact(&mut raw)?;
    let mut out = vec![0.0f32; ne];
    match info.ggml_type {
        GGML_TYPE_F32 => qf32::dequant_row(&raw, &mut out),
        GGML_TYPE_F16 => f16::dequant_row(&raw, &mut out),
        GGML_TYPE_BF16 => bf16::dequant_row(&raw, &mut out),
        _ => unreachable!(),
    }
    Ok(out)
}

/// Reads an `f32` array metadata key (e.g. `clip.vision.image_mean`).
pub(crate) fn gguf_f32_array(g: &Gguf, key: &str) -> Option<Vec<f32>> {
    use crate::gguf::Value;
    match g.value(key)? {
        Value::F32s(v) => Some(v.clone()),
        _ => None,
    }
}

/// Multi-threaded `out[t, o] = dot(w[o], x[t]) + bias[o]` over `n_tokens` rows.
pub(crate) fn matmul_bias(
    w: &Matrix,
    bias: Option<&[f32]>,
    x: &[f32],
    n_tokens: usize,
) -> Vec<f32> {
    let in_dim = w.in_dim;
    let out_dim = w.out_dim;
    let mut out = vec![0.0f32; n_tokens * out_dim];
    let n_threads = std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .min(n_tokens.max(1));
    let chunk = n_tokens.div_ceil(n_threads);
    let use_q8 = w.ggml_type == GGML_TYPE_Q8_0 && in_dim.is_multiple_of(32);

    std::thread::scope(|s| {
        for (ti, out_chunk) in out.chunks_mut(chunk * out_dim).enumerate() {
            let t0 = ti * chunk;
            let count = out_chunk.len() / out_dim;
            let x_chunk = &x[t0 * in_dim..(t0 + count) * in_dim];
            s.spawn(move || {
                for t in 0..count {
                    let xt = &x_chunk[t * in_dim..(t + 1) * in_dim];
                    let ot = &mut out_chunk[t * out_dim..(t + 1) * out_dim];
                    if use_q8 {
                        let qx = q8_0::Activation::quantize(xt);
                        for (o, dst) in ot.iter_mut().enumerate() {
                            let b = bias.map_or(0.0, |bs| bs[o]);
                            *dst = w.dot_q8(o, &qx) + b;
                        }
                    } else {
                        for (o, dst) in ot.iter_mut().enumerate() {
                            let b = bias.map_or(0.0, |bs| bs[o]);
                            *dst = w.dot_f32(o, xt) + b;
                        }
                    }
                }
            });
        }
    });
    out
}

/// Standard `LayerNorm` over each token row of length `dim`.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "dim is <= 8192 and f64->f32 round-to-nearest is intentional"
)]
pub(crate) fn layer_norm(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    n_tokens: usize,
    dim: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n_tokens * dim];
    let inv_dim = 1.0 / dim as f64;
    for t in 0..n_tokens {
        let row = &x[t * dim..(t + 1) * dim];
        let dst = &mut out[t * dim..(t + 1) * dim];
        let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_dim;
        let var = row
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            * inv_dim;
        let inv_std = (1.0 / (var + f64::from(eps)).sqrt()) as f32;
        let mean32 = mean as f32;
        for i in 0..dim {
            dst[i] = (row[i] - mean32) * inv_std * w[i] + b[i];
        }
    }
    out
}

/// `RMSNorm` over each token row of length `dim`.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "dim is <= 8192 and f64->f32 round-to-nearest is intentional"
)]
pub(crate) fn rms_norm(x: &[f32], w: &[f32], n_tokens: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; n_tokens * dim];
    let inv_dim = 1.0 / dim as f64;
    for t in 0..n_tokens {
        let row = &x[t * dim..(t + 1) * dim];
        let dst = &mut out[t * dim..(t + 1) * dim];
        let ms = row
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            * inv_dim;
        let inv_rms = (1.0 / (ms + f64::from(eps)).sqrt()) as f32;
        for i in 0..dim {
            dst[i] = row[i] * inv_rms * w[i];
        }
    }
    out
}

/// GELU activation (tanh approximation matching `ggml_gelu`).
#[inline]
pub(crate) fn gelu_in_place(x: &mut [f32]) {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEFF: f32 = 0.044_715;
    for v in x.iter_mut() {
        let t = *v;
        *v = 0.5 * t * (1.0 + (SQRT_2_OVER_PI * (t + COEFF * t * t * t)).tanh());
    }
}

/// `SiLU` activation (`x / (1 + exp(-x))`).
#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Full bidirectional multi-head self-attention.
/// `q`, `k`, `v` are laid out as `[n_tokens, n_head, d_head]`.
/// Returns `[n_tokens, n_head * d_head]`.
#[expect(clippy::cast_precision_loss, reason = "d_head <= 256")]
pub(crate) fn bidirectional_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n_tokens: usize,
    n_head: usize,
    d_head: usize,
) -> Vec<f32> {
    let dim = n_head * d_head;
    let scale = 1.0f32 / (d_head as f32).sqrt();
    let mut out = vec![0.0f32; n_tokens * dim];
    let n_threads = std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .min(n_tokens.max(1));
    let chunk = n_tokens.div_ceil(n_threads);

    std::thread::scope(|s| {
        for (ti, out_chunk) in out.chunks_mut(chunk * dim).enumerate() {
            let t0 = ti * chunk;
            let count = out_chunk.len() / dim;
            s.spawn(move || {
                let mut scores = vec![0.0f32; n_tokens];
                for dt in 0..count {
                    let qi = t0 + dt;
                    for h in 0..n_head {
                        let q_off = qi * dim + h * d_head;
                        let qh = &q[q_off..q_off + d_head];
                        let mut max_s = f32::NEG_INFINITY;
                        for (ki, sc) in scores.iter_mut().enumerate() {
                            let k_off = ki * dim + h * d_head;
                            let kh = &k[k_off..k_off + d_head];
                            let mut dot = 0.0f32;
                            for d in 0..d_head {
                                dot += qh[d] * kh[d];
                            }
                            let val = dot * scale;
                            *sc = val;
                            if val > max_s {
                                max_s = val;
                            }
                        }
                        let mut sum = 0.0f32;
                        for sc in &mut scores {
                            *sc = (*sc - max_s).exp();
                            sum += *sc;
                        }
                        let inv_sum = 1.0 / sum;
                        let dst =
                            &mut out_chunk[dt * dim + h * d_head..dt * dim + (h + 1) * d_head];
                        dst.fill(0.0);
                        for (ki, &sc) in scores.iter().enumerate() {
                            let w = sc * inv_sum;
                            let v_off = ki * dim + h * d_head;
                            let vh = &v[v_off..v_off + d_head];
                            for d in 0..d_head {
                                dst[d] += w * vh[d];
                            }
                        }
                    }
                }
            });
        }
    });
    out
}
