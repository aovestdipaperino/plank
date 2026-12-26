// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Qwen4 (`qwen3vl_merger`) native Rust vision encoder.
//!
//! Matches `llama.cpp`'s `mtmd_graph_qwen3vl` (`tools/mtmd/models/qwen3vl.cpp`):
//! - Bicubic `smart_resize` aligned to `patch_size * n_merge` (`32`), mean/std
//!   normalization (`[0.5, 0.5, 0.5]`).
//! - Patch `Conv2D` (`v.patch_embd.weight + v.patch_embd.weight.1` for still
//!   images) + `v.patch_embd.bias`.
//! - Bilinear (`align_corners=true`) resized `v.position_embd.weight`, both
//!   reordered into `2×2` spatial merge blocks.
//! - `n_layer` (27) `ViT` blocks: `LayerNorm` -> fused QKV -> 2D Vision `RoPE` ->
//!   full bidirectional self-attention -> out proj + residual -> `LayerNorm` ->
//!   GELU MLP + residual.
//! - `v.post_ln`, `2×2` spatial merge (`4 * n_embd`), and 2-layer GELU
//!   projector (`mm.0`, `mm.2`) to `projection_dim` (`2048`).

use std::fs::File;
use std::path::Path;

use crate::gguf::Gguf;
use crate::vision::{
    Matrix, VisionOutput, bidirectional_attention, gelu_in_place, gguf_f32_array, layer_norm,
    load_f32_vec, load_rgb_image, matmul_bias, resize_and_normalize_chw,
};
use crate::{Error, Result};

/// Default pixel budget matching `llama.cpp` `mtmd_image_preprocessor_qwen3vl`:
/// min 65,536 px (256×256 -> 64 visual tokens), max 1,048,576 px (1024×1024 ->
/// 1024 visual tokens) so encoding stays fast and crisp.
const DEFAULT_MIN_PIXELS: usize = 256 * 256;
const DEFAULT_MAX_PIXELS: usize = 1024 * 1024;

struct VitLayer {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    qkv_w: Matrix,
    qkv_b: Vec<f32>,
    o_w: Matrix,
    o_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    ff_up_w: Matrix,
    ff_up_b: Vec<f32>,
    ff_down_w: Matrix,
    ff_down_b: Vec<f32>,
}

/// Loaded Qwen4 (`qwen3vl_merger`) vision encoder.
pub struct Qwen4Vision {
    patch_size: usize,
    n_merge: usize,
    n_embd: usize,
    n_head: usize,
    d_head: usize,
    proj_dim: usize,
    eps: f32,
    mean: [f32; 3],
    std: [f32; 3],
    /// Summed `v.patch_embd.weight + v.patch_embd.weight.1` for still images:
    /// `[n_embd, 3, patch_size, patch_size]`.
    patch_w: Vec<f32>,
    patch_b: Vec<f32>,
    /// Learned 2D position embeddings `[n_per_side * n_per_side, n_embd]`.
    pos_embd: Vec<f32>,
    pos_per_side: usize,
    layers: Vec<VitLayer>,
    post_ln_w: Vec<f32>,
    post_ln_b: Vec<f32>,
    mm0_w: Matrix,
    mm0_b: Vec<f32>,
    mm2_w: Matrix,
    mm2_b: Vec<f32>,
}

impl std::fmt::Debug for Qwen4Vision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4Vision")
            .field("n_embd", &self.n_embd)
            .field("n_layer", &self.layers.len())
            .field("proj_dim", &self.proj_dim)
            .finish_non_exhaustive()
    }
}

impl Qwen4Vision {
    /// Opens a Qwen4 `mmproj` GGUF (`clip.projector_type = qwen3vl_merger`).
    ///
    /// # Errors
    /// Returns [`Error`] when the file is unreadable, not a `qwen3vl_merger`
    /// projector, or missing expected tensors.
    pub fn open(path: &Path) -> Result<Self> {
        let g = Gguf::open(path)?;
        let proj = g.str("clip.projector_type").unwrap_or("");
        if proj != "qwen3vl_merger" {
            return Err(Error::Format(format!(
                "qwen4 vision: expected clip.projector_type=qwen3vl_merger, got {proj:?}"
            )));
        }
        let patch_size = g.u32("clip.vision.patch_size").unwrap_or(16) as usize;
        let n_merge = g.u32("clip.vision.spatial_merge_size").unwrap_or(2) as usize;
        let n_embd = g.u32("clip.vision.embedding_length").unwrap_or(1152) as usize;
        let n_layer = g.u32("clip.vision.block_count").unwrap_or(27) as usize;
        let n_head = g.u32("clip.vision.attention.head_count").unwrap_or(16) as usize;
        let proj_dim = g.u32("clip.vision.projection_dim").unwrap_or(2048) as usize;
        let eps = g
            .f32("clip.vision.attention.layer_norm_epsilon")
            .unwrap_or(1e-6);
        let mean_v = gguf_f32_array(&g, "clip.vision.image_mean").unwrap_or_else(|| vec![0.5; 3]);
        let std_v = gguf_f32_array(&g, "clip.vision.image_std").unwrap_or_else(|| vec![0.5; 3]);
        let mean = [mean_v[0], mean_v[1], mean_v[2]];
        let std = [std_v[0], std_v[1], std_v[2]];
        if n_head == 0 || !n_embd.is_multiple_of(n_head) {
            return Err(Error::Format(format!(
                "qwen4 vision: invalid n_embd={n_embd} n_head={n_head}"
            )));
        }
        let d_head = n_embd / n_head;

        let mut f = File::open(path)?;
        let mut patch_w = load_f32_vec(&g, &mut f, "v.patch_embd.weight")?;
        if g.tensor("v.patch_embd.weight.1").is_some() {
            let patch_w1 = load_f32_vec(&g, &mut f, "v.patch_embd.weight.1")?;
            if patch_w1.len() != patch_w.len() {
                return Err(Error::Format(
                    "qwen4 vision: patch_embd.weight.1 length mismatch".into(),
                ));
            }
            for (a, b) in patch_w.iter_mut().zip(&patch_w1) {
                *a += *b;
            }
        }
        let patch_b = load_f32_vec(&g, &mut f, "v.patch_embd.bias")?;
        let pos_embd = load_f32_vec(&g, &mut f, "v.position_embd.weight")?;
        let n_pos_entries = pos_embd.len() / n_embd;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss,
            reason = "n_pos_entries is 2304 (48*48)"
        )]
        let pos_per_side = (n_pos_entries as f64).sqrt().round() as usize;
        if pos_per_side * pos_per_side != n_pos_entries {
            return Err(Error::Format(format!(
                "qwen4 vision: position_embd count {n_pos_entries} is not a square"
            )));
        }

        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            layers.push(VitLayer {
                ln1_w: load_f32_vec(&g, &mut f, &format!("v.blk.{il}.ln1.weight"))?,
                ln1_b: load_f32_vec(&g, &mut f, &format!("v.blk.{il}.ln1.bias"))?,
                qkv_w: Matrix::load(&g, &mut f, &format!("v.blk.{il}.attn_qkv.weight"))?,
                qkv_b: load_f32_vec(&g, &mut f, &format!("v.blk.{il}.attn_qkv.bias"))?,
                o_w: Matrix::load(&g, &mut f, &format!("v.blk.{il}.attn_out.weight"))?,
                o_b: load_f32_vec(&g, &mut f, &format!("v.blk.{il}.attn_out.bias"))?,
                ln2_w: load_f32_vec(&g, &mut f, &format!("v.blk.{il}.ln2.weight"))?,
                ln2_b: load_f32_vec(&g, &mut f, &format!("v.blk.{il}.ln2.bias"))?,
                ff_up_w: Matrix::load(&g, &mut f, &format!("v.blk.{il}.ffn_up.weight"))?,
                ff_up_b: load_f32_vec(&g, &mut f, &format!("v.blk.{il}.ffn_up.bias"))?,
                ff_down_w: Matrix::load(&g, &mut f, &format!("v.blk.{il}.ffn_down.weight"))?,
                ff_down_b: load_f32_vec(&g, &mut f, &format!("v.blk.{il}.ffn_down.bias"))?,
            });
        }

        let post_ln_w = load_f32_vec(&g, &mut f, "v.post_ln.weight")?;
        let post_ln_b = load_f32_vec(&g, &mut f, "v.post_ln.bias")?;
        let mm0_w = Matrix::load(&g, &mut f, "mm.0.weight")?;
        let mm0_b = load_f32_vec(&g, &mut f, "mm.0.bias")?;
        let mm2_w = Matrix::load(&g, &mut f, "mm.2.weight")?;
        let mm2_b = load_f32_vec(&g, &mut f, "mm.2.bias")?;

        Ok(Self {
            patch_size,
            n_merge,
            n_embd,
            n_head,
            d_head,
            proj_dim,
            eps,
            mean,
            std,
            patch_w,
            patch_b,
            pos_embd,
            pos_per_side,
            layers,
            post_ln_w,
            post_ln_b,
            mm0_w,
            mm0_b,
            mm2_w,
            mm2_b,
        })
    }

    /// Output embedding dimension (matches Qwen4's `n_embd`, 2048).
    #[must_use]
    pub const fn projection_dim(&self) -> usize {
        self.proj_dim
    }

    /// Encodes an image file (PNG/JPEG) into `[token_count × proj_dim]` visual
    /// embeddings.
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
        let factor = self.patch_size * self.n_merge;
        let (dst_w, dst_h) = smart_resize(
            img.width,
            img.height,
            factor,
            DEFAULT_MIN_PIXELS,
            DEFAULT_MAX_PIXELS,
        );
        let chw = resize_and_normalize_chw(&img, dst_w, dst_h, self.mean, self.std, -0.5);

        let nx = dst_w / self.patch_size;
        let ny = dst_h / self.patch_size;
        let grid_w = nx / self.n_merge;
        let grid_h = ny / self.n_merge;
        let n_pos = nx * ny;
        let n_tokens = grid_w * grid_h;

        // 1. Patch Conv2D -> [ny, nx, n_embd], then reorder into 2x2 merge blocks
        //    matching `qwen3vl.cpp` spatial merge order: (ty, tx, dy, dx).
        let raw_patches = self.patch_embed(&chw, dst_w, dst_h, nx, ny);
        let pos_resized = self.resize_pos_embd(nx, ny);
        let mut hidden = vec![0.0f32; n_pos * self.n_embd];
        let mut pos_y = Vec::with_capacity(n_pos);
        let mut pos_x = Vec::with_capacity(n_pos);
        let mut ptr = 0usize;
        for ty in 0..grid_h {
            for tx in 0..grid_w {
                for dy in 0..self.n_merge {
                    for dx in 0..self.n_merge {
                        let y = ty * self.n_merge + dy;
                        let x_coord = tx * self.n_merge + dx;
                        let src_idx = y * nx + x_coord;
                        let patch_src =
                            &raw_patches[src_idx * self.n_embd..(src_idx + 1) * self.n_embd];
                        let pos_src =
                            &pos_resized[src_idx * self.n_embd..(src_idx + 1) * self.n_embd];
                        let dst = &mut hidden[ptr * self.n_embd..(ptr + 1) * self.n_embd];
                        for i in 0..self.n_embd {
                            dst[i] = patch_src[i] + self.patch_b[i] + pos_src[i];
                        }
                        pos_y.push(y);
                        pos_x.push(x_coord);
                        ptr += 1;
                    }
                }
            }
        }

        // 2. 27 ViT layers.
        let mut q_buf = vec![0.0f32; n_pos * self.n_embd];
        let mut k_buf = vec![0.0f32; n_pos * self.n_embd];
        let mut v_buf = vec![0.0f32; n_pos * self.n_embd];
        for layer in &self.layers {
            let norm1 = layer_norm(
                &hidden,
                &layer.ln1_w,
                &layer.ln1_b,
                n_pos,
                self.n_embd,
                self.eps,
            );
            let qkv = matmul_bias(&layer.qkv_w, Some(&layer.qkv_b), &norm1, n_pos);
            for t in 0..n_pos {
                let row = &qkv[t * 3 * self.n_embd..(t + 1) * 3 * self.n_embd];
                q_buf[t * self.n_embd..(t + 1) * self.n_embd].copy_from_slice(&row[..self.n_embd]);
                k_buf[t * self.n_embd..(t + 1) * self.n_embd]
                    .copy_from_slice(&row[self.n_embd..2 * self.n_embd]);
                v_buf[t * self.n_embd..(t + 1) * self.n_embd]
                    .copy_from_slice(&row[2 * self.n_embd..3 * self.n_embd]);
            }
            apply_vision_rope(
                &mut q_buf,
                &pos_y,
                &pos_x,
                self.n_head,
                self.d_head,
                10_000.0,
            );
            apply_vision_rope(
                &mut k_buf,
                &pos_y,
                &pos_x,
                self.n_head,
                self.d_head,
                10_000.0,
            );

            let attn =
                bidirectional_attention(&q_buf, &k_buf, &v_buf, n_pos, self.n_head, self.d_head);
            let proj = matmul_bias(&layer.o_w, Some(&layer.o_b), &attn, n_pos);
            for (dst, &p) in hidden.iter_mut().zip(&proj) {
                *dst += p;
            }

            let norm2 = layer_norm(
                &hidden,
                &layer.ln2_w,
                &layer.ln2_b,
                n_pos,
                self.n_embd,
                self.eps,
            );
            let mut up = matmul_bias(&layer.ff_up_w, Some(&layer.ff_up_b), &norm2, n_pos);
            gelu_in_place(&mut up);
            let down = matmul_bias(&layer.ff_down_w, Some(&layer.ff_down_b), &up, n_pos);
            for (dst, &d) in hidden.iter_mut().zip(&down) {
                *dst += d;
            }
        }

        // 3. Post LayerNorm -> 2x2 merge ([n_tokens, 4 * n_embd]) -> GELU MLP -> [n_tokens, proj_dim].
        let normed = layer_norm(
            &hidden,
            &self.post_ln_w,
            &self.post_ln_b,
            n_pos,
            self.n_embd,
            self.eps,
        );
        let mut merged = matmul_bias(&self.mm0_w, Some(&self.mm0_b), &normed, n_tokens);
        gelu_in_place(&mut merged);
        let data = matmul_bias(&self.mm2_w, Some(&self.mm2_b), &merged, n_tokens);

        Ok(VisionOutput {
            data,
            token_count: n_tokens as u32,
            grid_width: grid_w as u32,
            grid_height: grid_h as u32,
            width: img.width as u32,
            height: img.height as u32,
            content_width: dst_w as u32,
            content_height: dst_h as u32,
            fingerprint,
        })
    }

    /// Computes patch `Conv2D` over planar CHW `chw` (`[3, dst_h, dst_w]`).
    /// Returns `[ny * nx, n_embd]` in row-major `(y, x)` order.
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

    /// Bilinear interpolation (`align_corners = true`) of `self.pos_embd`
    /// (`[pos_per_side, pos_per_side, n_embd]`) to `[ny, nx, n_embd]`.
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "grid coordinates <= 1024"
    )]
    fn resize_pos_embd(&self, nx: usize, ny: usize) -> Vec<f32> {
        let side = self.pos_per_side;
        if nx == side && ny == side {
            return self.pos_embd.clone();
        }
        let dim = self.n_embd;
        let mut out = vec![0.0f32; nx * ny * dim];
        let scale_x = if nx > 1 {
            (side - 1) as f32 / (nx - 1) as f32
        } else {
            0.0
        };
        let scale_y = if ny > 1 {
            (side - 1) as f32 / (ny - 1) as f32
        } else {
            0.0
        };
        for y in 0..ny {
            let fy = y as f32 * scale_y;
            let y0 = (fy.floor() as usize).min(side - 1);
            let y1 = (y0 + 1).min(side - 1);
            let wy = fy - y0 as f32;
            for x in 0..nx {
                let fx = x as f32 * scale_x;
                let x0 = (fx.floor() as usize).min(side - 1);
                let x1 = (x0 + 1).min(side - 1);
                let wx = fx - x0 as f32;

                let w00 = (1.0 - wx) * (1.0 - wy);
                let w01 = wx * (1.0 - wy);
                let w10 = (1.0 - wx) * wy;
                let w11 = wx * wy;

                let p00 = &self.pos_embd[(y0 * side + x0) * dim..][..dim];
                let p01 = &self.pos_embd[(y0 * side + x1) * dim..][..dim];
                let p10 = &self.pos_embd[(y1 * side + x0) * dim..][..dim];
                let p11 = &self.pos_embd[(y1 * side + x1) * dim..][..dim];
                let dst = &mut out[(y * nx + x) * dim..][..dim];
                for i in 0..dim {
                    dst[i] = w00 * p00[i] + w01 * p01[i] + w10 * p10[i] + w11 * p11[i];
                }
            }
        }
        out
    }
}

/// `mtmd_image_preprocessor_qwen3vl::smart_resize` for a single still image.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "pixel dimensions fit f64 and usize"
)]
pub(crate) fn smart_resize(
    width: usize,
    height: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> (usize, usize) {
    let f = factor as f64;
    let h = height as f64;
    let w = width as f64;
    let mut h_bar = ((h / f).round_ties_even() as usize) * factor;
    let mut w_bar = ((w / f).round_ties_even() as usize) * factor;
    if h_bar * w_bar > max_pixels {
        let beta = (h * w / max_pixels as f64).sqrt();
        h_bar = ((h / beta / f).floor() as usize) * factor;
        w_bar = ((w / beta / f).floor() as usize) * factor;
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        h_bar = ((h * beta / f).ceil() as usize) * factor;
        w_bar = ((w * beta / f).ceil() as usize) * factor;
    }
    (w_bar.max(factor), h_bar.max(factor))
}

/// Applies `GGML_ROPE_TYPE_VISION` with `mrope_sections = [d_head/4; 4]` in-place
/// to `x` of shape `[n_pos, n_head, d_head]`.
#[expect(clippy::cast_precision_loss, reason = "grid coordinates <= 1024")]
fn apply_vision_rope(
    x: &mut [f32],
    pos_y: &[usize],
    pos_x: &[usize],
    n_head: usize,
    d_head: usize,
    theta_base: f32,
) {
    let half = d_head / 2; // 36
    let quarter = d_head / 4; // 18
    let inv_freq: Vec<f32> = (0..quarter)
        .map(|i| theta_base.powf(-2.0 * (i as f32) / (half as f32)))
        .collect();
    let dim = n_head * d_head;
    for (t, (&py, &px)) in pos_y.iter().zip(pos_x).enumerate() {
        let fy = py as f32;
        let fx = px as f32;
        let tok = &mut x[t * dim..(t + 1) * dim];
        for h in 0..n_head {
            let head = &mut tok[h * d_head..(h + 1) * d_head];
            for i in 0..quarter {
                let (sy, cy) = (fy * inv_freq[i]).sin_cos();
                let x0 = head[i];
                let x1 = head[i + half];
                head[i] = x0 * cy - x1 * sy;
                head[i + half] = x0 * sy + x1 * cy;

                let (sx, cx) = (fx * inv_freq[i]).sin_cos();
                let y0 = head[quarter + i];
                let y1 = head[quarter + i + half];
                head[quarter + i] = y0 * cx - y1 * sx;
                head[quarter + i + half] = y0 * sx + y1 * cx;
            }
        }
    }
}
