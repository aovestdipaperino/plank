// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Pixtral (`clip.projector_type = pixtral`) native Rust vision encoder for
//! `NemoChonk`-Nano (`Mistral 5`).
//!
//! Matches `llama.cpp`'s `mtmd_graph_pixtral` (`tools/mtmd/models/pixtral.cpp`):
//! - `OpenCV` bicubic longest-edge resize (`preproc_image_size = 1540`, aligned
//!   to `patch_size * n_merge = 28`), CLIP mean/std normalization.
//! - Patch `Conv2D` (`v.patch_embd.weight`) + `v.pre_ln.weight` (`RMSNorm`).
//! - `n_layer` (30) `ViT` blocks: `RMSNorm` -> Q/K/V -> interleaved 2D `RoPE` ->
//!   full bidirectional self-attention -> out proj + residual -> `RMSNorm` ->
//!   `SwiGLU` FFN + residual.
//! - Patch merger: `mm.input_norm.weight` (`RMSNorm`) -> 2×2 spatial unfold
//!   (`4 * n_embd = 8192`) -> `mm.patch_merger.weight` (`2048`).
//! - 2-layer GELU projector (`mm.1.weight`, `mm.2.weight`) to `3072`.
//! - Row-end `[IMG_BREAK]` (`v.token_embd.img_break`) inserted after each row
//!   except the last -> `p_x * p_y + p_y - 1` visual tokens.

use std::fs::File;
use std::path::Path;

use crate::gguf::Gguf;
use crate::vision::{
    Matrix, VisionOutput, bidirectional_attention, gelu_in_place, gguf_f32_array, load_f32_vec,
    load_rgb_image, matmul_bias, resize_and_normalize_chw, rms_norm, silu,
};
use crate::{Error, Result};

#[expect(
    clippy::struct_field_names,
    reason = "every tensor in a Pixtral layer is a weight matrix"
)]
struct PixtralLayer {
    ln1_w: Vec<f32>,
    q_w: Matrix,
    k_w: Matrix,
    v_w: Matrix,
    o_w: Matrix,
    ln2_w: Vec<f32>,
    ff_gate_w: Matrix,
    ff_up_w: Matrix,
    ff_down_w: Matrix,
}

/// Loaded Pixtral vision encoder for `NemoChonk`-Nano.
pub struct PixtralVision {
    patch_size: usize,
    n_merge: usize,
    n_embd: usize,
    n_head: usize,
    d_head: usize,
    proj_dim: usize,
    longest_edge: usize,
    eps: f32,
    rope_theta: f32,
    mean: [f32; 3],
    std: [f32; 3],
    patch_w: Vec<f32>,
    pre_ln_w: Vec<f32>,
    layers: Vec<PixtralLayer>,
    mm_input_norm_w: Vec<f32>,
    mm_patch_merger_w: Matrix,
    mm1_w: Matrix,
    mm2_w: Matrix,
    img_break: Vec<f32>,
}

impl std::fmt::Debug for PixtralVision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PixtralVision")
            .field("n_embd", &self.n_embd)
            .field("n_layer", &self.layers.len())
            .field("proj_dim", &self.proj_dim)
            .finish_non_exhaustive()
    }
}

impl PixtralVision {
    /// Opens a Pixtral `mmproj` GGUF (`clip.projector_type = pixtral`).
    ///
    /// # Errors
    /// Returns [`Error`] when the file is unreadable, not a `pixtral`
    /// projector, or missing expected tensors.
    pub fn open(path: &Path) -> Result<Self> {
        let g = Gguf::open(path)?;
        let proj = g.str("clip.projector_type").unwrap_or("");
        if proj != "pixtral" {
            return Err(Error::Format(format!(
                "pixtral vision: expected clip.projector_type=pixtral, got {proj:?}"
            )));
        }
        let patch_size = g.u32("clip.vision.patch_size").unwrap_or(14) as usize;
        let n_merge = g.u32("clip.vision.spatial_merge_size").unwrap_or(2) as usize;
        let n_embd = g.u32("clip.vision.embedding_length").unwrap_or(2048) as usize;
        let n_layer = g.u32("clip.vision.block_count").unwrap_or(30) as usize;
        let n_head = g.u32("clip.vision.attention.head_count").unwrap_or(16) as usize;
        let proj_dim = g.u32("clip.vision.projection_dim").unwrap_or(3072) as usize;
        let longest_edge = g
            .u32("clip.vision.preproc_image_size")
            .or_else(|| g.u32("clip.vision.image_size"))
            .unwrap_or(1540) as usize;
        let eps = g
            .f32("clip.vision.attention.layer_norm_epsilon")
            .unwrap_or(1e-5);
        let rope_theta = g.f32("clip.rope.freq_base").unwrap_or(10_000.0);
        let mean_v = gguf_f32_array(&g, "clip.vision.image_mean")
            .unwrap_or_else(|| vec![0.481_454_67, 0.457_827_5, 0.408_210_73]);
        let std_v = gguf_f32_array(&g, "clip.vision.image_std")
            .unwrap_or_else(|| vec![0.268_629_54, 0.261_302_6, 0.275_777_1]);
        let mean = [mean_v[0], mean_v[1], mean_v[2]];
        let std = [std_v[0], std_v[1], std_v[2]];
        if n_head == 0 || !n_embd.is_multiple_of(n_head) {
            return Err(Error::Format(format!(
                "pixtral vision: invalid n_embd={n_embd} n_head={n_head}"
            )));
        }
        let d_head = n_embd / n_head;

        let mut f = File::open(path)?;
        let patch_w = load_f32_vec(&g, &mut f, "v.patch_embd.weight")?;
        let pre_ln_w = load_f32_vec(&g, &mut f, "v.pre_ln.weight")?;

        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            layers.push(PixtralLayer {
                ln1_w: load_f32_vec(&g, &mut f, &format!("v.blk.{il}.ln1.weight"))?,
                q_w: Matrix::load(&g, &mut f, &format!("v.blk.{il}.attn_q.weight"))?,
                k_w: Matrix::load(&g, &mut f, &format!("v.blk.{il}.attn_k.weight"))?,
                v_w: Matrix::load(&g, &mut f, &format!("v.blk.{il}.attn_v.weight"))?,
                o_w: Matrix::load(&g, &mut f, &format!("v.blk.{il}.attn_out.weight"))?,
                ln2_w: load_f32_vec(&g, &mut f, &format!("v.blk.{il}.ln2.weight"))?,
                ff_gate_w: Matrix::load(&g, &mut f, &format!("v.blk.{il}.ffn_gate.weight"))?,
                ff_up_w: Matrix::load(&g, &mut f, &format!("v.blk.{il}.ffn_up.weight"))?,
                ff_down_w: Matrix::load(&g, &mut f, &format!("v.blk.{il}.ffn_down.weight"))?,
            });
        }

        let mm_input_norm_w = load_f32_vec(&g, &mut f, "mm.input_norm.weight")?;
        let mm_patch_merger_w = Matrix::load(&g, &mut f, "mm.patch_merger.weight")?;
        let mm1_w = Matrix::load(&g, &mut f, "mm.1.weight")?;
        let mm2_w = Matrix::load(&g, &mut f, "mm.2.weight")?;
        let img_break = load_f32_vec(&g, &mut f, "v.token_embd.img_break")?;

        Ok(Self {
            patch_size,
            n_merge,
            n_embd,
            n_head,
            d_head,
            proj_dim,
            longest_edge,
            eps,
            rope_theta,
            mean,
            std,
            patch_w,
            pre_ln_w,
            layers,
            mm_input_norm_w,
            mm_patch_merger_w,
            mm1_w,
            mm2_w,
            img_break,
        })
    }

    /// Output embedding dimension (matches `NemoChonk`-Nano's `n_embd`, 3072).
    #[must_use]
    pub const fn projection_dim(&self) -> usize {
        self.proj_dim
    }

    /// Encodes an image file (PNG/JPEG) into `[token_count × proj_dim]` visual
    /// embeddings (with `[IMG_BREAK]` already interleaved between rows).
    ///
    /// # Errors
    /// Returns [`Error`] if the image cannot be read or decoded.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::too_many_lines,
        reason = "image and grid dimensions fit u32; sequential ViT forward pipeline"
    )]
    pub fn encode_file(&self, path: &Path) -> Result<VisionOutput> {
        let (img, fingerprint) = load_rgb_image(path)?;
        let align = self.patch_size * self.n_merge;
        // Cap longest edge to keep CPU encoding interactive while staying well
        // within Pixtral's native 1540px range.
        let cap_edge = self.longest_edge.min(1008);
        let (dst_w, dst_h) = resize_longest_edge(img.width, img.height, cap_edge, align);
        let chw = resize_and_normalize_chw(&img, dst_w, dst_h, self.mean, self.std, -0.75);

        let nx = dst_w / self.patch_size;
        let ny = dst_h / self.patch_size;
        let n_pos = nx * ny;

        // 1. Patch Conv2D -> [ny * nx, n_embd] + pre RMSNorm.
        let raw = self.patch_embed(&chw, dst_w, dst_h, nx, ny);
        let mut x = rms_norm(&raw, &self.pre_ln_w, n_pos, self.n_embd, self.eps);

        // 2D positions for interleaved 2D RoPE.
        let mut pos_h = Vec::with_capacity(n_pos);
        let mut pos_w = Vec::with_capacity(n_pos);
        for y in 0..ny {
            for x_coord in 0..nx {
                pos_h.push(y);
                pos_w.push(x_coord);
            }
        }

        // 2. 30 ViT layers.
        for layer in &self.layers {
            let norm1 = rms_norm(&x, &layer.ln1_w, n_pos, self.n_embd, self.eps);
            let mut q = matmul_bias(&layer.q_w, None, &norm1, n_pos);
            let mut k = matmul_bias(&layer.k_w, None, &norm1, n_pos);
            let v = matmul_bias(&layer.v_w, None, &norm1, n_pos);

            apply_pixtral_rope_2d(
                &mut q,
                &pos_h,
                &pos_w,
                self.n_head,
                self.d_head,
                self.rope_theta,
            );
            apply_pixtral_rope_2d(
                &mut k,
                &pos_h,
                &pos_w,
                self.n_head,
                self.d_head,
                self.rope_theta,
            );

            let attn = bidirectional_attention(&q, &k, &v, n_pos, self.n_head, self.d_head);
            let proj = matmul_bias(&layer.o_w, None, &attn, n_pos);
            for (dst, &p) in x.iter_mut().zip(&proj) {
                *dst += p;
            }

            let norm2 = rms_norm(&x, &layer.ln2_w, n_pos, self.n_embd, self.eps);
            let mut gate = matmul_bias(&layer.ff_gate_w, None, &norm2, n_pos);
            let up = matmul_bias(&layer.ff_up_w, None, &norm2, n_pos);
            for (g, &u) in gate.iter_mut().zip(&up) {
                *g = silu(*g) * u;
            }
            let down = matmul_bias(&layer.ff_down_w, None, &gate, n_pos);
            for (dst, &d) in x.iter_mut().zip(&down) {
                *dst += d;
            }
        }

        // 3. Patch merger: RMSNorm -> 2x2 unfold (channel-first im2col order:
        //    for each merged cell (ty, tx), for c in 0..n_embd, for dy in 0..2,
        //    for dx in 0..2) -> mm_patch_merger_w.
        let normed = rms_norm(&x, &self.mm_input_norm_w, n_pos, self.n_embd, self.eps);
        let p_x = nx / self.n_merge;
        let p_y = ny / self.n_merge;
        let p_total = p_x * p_y;
        let m2 = self.n_merge * self.n_merge;
        let unfolded_dim = self.n_embd * m2;
        let mut unfolded = vec![0.0f32; p_total * unfolded_dim];
        for ty in 0..p_y {
            for tx in 0..p_x {
                let dst = &mut unfolded[(ty * p_x + tx) * unfolded_dim..][..unfolded_dim];
                for c in 0..self.n_embd {
                    let mut k = c * m2;
                    for dy in 0..self.n_merge {
                        for dx in 0..self.n_merge {
                            let y = ty * self.n_merge + dy;
                            let x_coord = tx * self.n_merge + dx;
                            dst[k] = normed[(y * nx + x_coord) * self.n_embd + c];
                            k += 1;
                        }
                    }
                }
            }
        }
        let merged = matmul_bias(&self.mm_patch_merger_w, None, &unfolded, p_total);

        // 4. LlavaMultiModalProjector: mm1 -> GELU -> mm2.
        let mut h = matmul_bias(&self.mm1_w, None, &merged, p_total);
        gelu_in_place(&mut h);
        let proj = matmul_bias(&self.mm2_w, None, &h, p_total);

        // 5. Interleave [IMG_BREAK] after each row except the last.
        let n_tokens_out = p_total + p_y.saturating_sub(1);
        let mut data = Vec::with_capacity(n_tokens_out * self.proj_dim);
        for row in 0..p_y {
            let start = row * p_x * self.proj_dim;
            let end = (row + 1) * p_x * self.proj_dim;
            data.extend_from_slice(&proj[start..end]);
            if row + 1 < p_y {
                data.extend_from_slice(&self.img_break);
            }
        }

        Ok(VisionOutput {
            data,
            token_count: n_tokens_out as u32,
            grid_width: p_x as u32,
            grid_height: p_y as u32,
            width: img.width as u32,
            height: img.height as u32,
            content_width: dst_w as u32,
            content_height: dst_h as u32,
            fingerprint,
        })
    }

    fn patch_embed(
        &self,
        chw: &[f32],
        dst_w: usize,
        dst_h: usize,
        nx: usize,
        ny: usize,
    ) -> Vec<f32> {
        let ps = self.patch_size;
        let plane = dst_w * dst_h;
        let patch_len = 3 * ps * ps;
        let n_pos = nx * ny;
        let mut out = vec![0.0f32; n_pos * self.n_embd];
        let n_threads = std::thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .min(n_pos.max(1));
        let chunk = n_pos.div_ceil(n_threads);

        std::thread::scope(|s| {
            for (ti, out_chunk) in out.chunks_mut(chunk * self.n_embd).enumerate() {
                let p0 = ti * chunk;
                let count = out_chunk.len() / self.n_embd;
                s.spawn(move || {
                    let mut patch = vec![0.0f32; patch_len];
                    for dp in 0..count {
                        let idx = p0 + dp;
                        let row_grid = idx / nx;
                        let col_grid = idx % nx;
                        let mut k = 0usize;
                        for c in 0..3 {
                            let c_off = c * plane;
                            for dy in 0..ps {
                                let row_off = c_off + (row_grid * ps + dy) * dst_w + col_grid * ps;
                                patch[k..k + ps].copy_from_slice(&chw[row_off..row_off + ps]);
                                k += ps;
                            }
                        }
                        let dst = &mut out_chunk[dp * self.n_embd..(dp + 1) * self.n_embd];
                        for (o, d) in dst.iter_mut().enumerate() {
                            let w_row = &self.patch_w[o * patch_len..(o + 1) * patch_len];
                            let mut acc = 0.0f64;
                            for i in 0..patch_len {
                                acc += f64::from(w_row[i]) * f64::from(patch[i]);
                            }
                            #[expect(clippy::cast_possible_truncation, reason = "f64->f32")]
                            {
                                *d = acc as f32;
                            }
                        }
                    }
                });
            }
        });
        out
    }
}

/// Resizes `(w, h)` so the longest edge is at most `longest_edge` and both
/// edges are positive multiples of `align` (`patch_size * n_merge`), preserving
/// aspect ratio.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "pixel dimensions fit f64 and usize"
)]
fn resize_longest_edge(w: usize, h: usize, longest_edge: usize, align: usize) -> (usize, usize) {
    let max_side = w.max(h);
    let (mut sw, mut sh) = if max_side > longest_edge {
        let ratio = longest_edge as f64 / max_side as f64;
        (
            ((w as f64 * ratio).floor() as usize).max(1),
            ((h as f64 * ratio).floor() as usize).max(1),
        )
    } else {
        (w, h)
    };
    sw = ((sw + align / 2) / align * align)
        .max(align)
        .min(longest_edge / align * align);
    sh = ((sh + align / 2) / align * align)
        .max(align)
        .min(longest_edge / align * align);
    (sw, sh)
}

/// Applies Pixtral's `build_rope_2d(..., interleave_freq = true)` in-place:
/// - First half `[0..d_head/2)` rotated in adjacent pairs `(2i, 2i+1)` using
///   `pos_h` and even frequencies `theta^(-2*(2i)/d_head)`.
/// - Second half `[d_head/2..d_head)` rotated in adjacent pairs `(2i, 2i+1)`
///   using `pos_w` and odd frequencies `theta^(-2*(2i+1)/d_head)`.
#[expect(clippy::cast_precision_loss, reason = "grid coordinates <= 1024")]
fn apply_pixtral_rope_2d(
    x: &mut [f32],
    pos_h: &[usize],
    pos_w: &[usize],
    n_head: usize,
    d_head: usize,
    theta_base: f32,
) {
    let half = d_head / 2;
    let pairs = half / 2;
    let inv_even: Vec<f32> = (0..pairs)
        .map(|i| theta_base.powf(-2.0 * (2 * i) as f32 / (d_head as f32)))
        .collect();
    let inv_odd: Vec<f32> = (0..pairs)
        .map(|i| theta_base.powf(-2.0 * (2 * i + 1) as f32 / (d_head as f32)))
        .collect();
    let dim = n_head * d_head;
    for (t, (&ph, &pw)) in pos_h.iter().zip(pos_w).enumerate() {
        let fh = ph as f32;
        let fw = pw as f32;
        let tok = &mut x[t * dim..(t + 1) * dim];
        for h in 0..n_head {
            let head = &mut tok[h * d_head..(h + 1) * d_head];
            for i in 0..pairs {
                let (sh, ch) = (fh * inv_even[i]).sin_cos();
                let a0 = head[2 * i];
                let a1 = head[2 * i + 1];
                head[2 * i] = a0 * ch - a1 * sh;
                head[2 * i + 1] = a0 * sh + a1 * ch;

                let (sw, cw) = (fw * inv_odd[i]).sin_cos();
                let b0 = head[half + 2 * i];
                let b1 = head[half + 2 * i + 1];
                head[half + 2 * i] = b0 * cw - b1 * sw;
                head[half + 2 * i + 1] = b0 * sw + b1 * cw;
            }
        }
    }
}
