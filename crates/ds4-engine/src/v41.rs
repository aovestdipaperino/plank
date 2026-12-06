// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! CPU transcriptions of the kernels the C's V4.1 decode graph runs
//! (`ds41_graph_step`, ds4.c ~42365, with `metal/dsv41.metal` and the generic
//! Metal kernels it calls).
//!
//! The C has no CPU path for V4.1 (it refuses the CPU backend for it), so the
//! graph is the reference. What it fixes is the math, not the reduction
//! order: dense projections take f32 activations (no `Q8_0`/`Q8_K`
//! activation quantization, unlike the V4 CPU kernels), activations are
//! rounded to BF16 at fixed points, the caches hold FP8/FP4 round trips, and
//! attention reads half-precision Q and KV. Sums here run left to right, so
//! results agree with the GPU to rounding, not bit for bit.

use crate::engram::bf16_round;
use crate::kvquant::{e2m1fn_dequant, e4m3fn_dequant};
use crate::quant::{f16, iq2_xxs, q2_k, read_u16};
use std::sync::OnceLock;

/// `ds4_v41_activation_format`: the rounding `ds4_gpu_dsv41_quantize`
/// applies in place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// Every value to the nearest BF16 (ties to even).
    Bf16,
    /// 32-value blocks, E4M3 values under a power-of-two scale (raw KV).
    Fp8E8m0,
    /// 32-value blocks, E2M1 values under a power-of-two scale (indexer).
    Fp4E8m0,
    /// 16-value blocks, E2M1 values under an E4M3 scale (compressed KV).
    Fp4E4m3,
}

/// `dsv41_pow2_ceil`: the smallest power of two not below a positive `x`.
fn pow2_ceil(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits(
        (bits & 0x7f80_0000)
            + if bits.trailing_zeros() >= 23 {
                0
            } else {
                0x0080_0000
            },
    )
}

/// `kernel_dsv41_quantize` / `kernel_dsv41_bf16_linear` over rows of `width`.
///
/// # Panics
/// If `x` is not whole rows, or a block format's width is not whole blocks.
pub fn quantize(x: &mut [f32], width: usize, format: Format) {
    assert!(width > 0 && x.len().is_multiple_of(width), "whole rows");
    if format == Format::Bf16 {
        for v in x.iter_mut() {
            *v = bf16_round(*v);
        }
        return;
    }
    let block = if format == Format::Fp4E4m3 { 16 } else { 32 };
    assert!(width.is_multiple_of(block), "whole blocks");
    for b in x.chunks_mut(block) {
        let mut amax = 0.0f32;
        for v in b.iter_mut() {
            *v = bf16_round(*v);
            amax = amax.max(v.abs());
        }
        let (scale, fp8) = match format {
            Format::Fp8E8m0 => (pow2_ceil(amax.max(1.0e-4) * (1.0 / 448.0)), true),
            Format::Fp4E8m0 => (pow2_ceil(amax.max(7.052_966e-38) * (1.0 / 6.0)), false),
            Format::Fp4E4m3 | Format::Bf16 => (e4m3fn_dequant(amax.max(0.011_718_75) / 6.0), false),
        };
        for v in b.iter_mut() {
            let q = if fp8 {
                e4m3fn_dequant(v.abs() / scale)
            } else {
                e2m1fn_dequant(v.abs() / scale)
            };
            *v = bf16_round(q.copysign(*v) * scale);
        }
    }
}

/// The 32 `RoPE` frequencies of `ds4_gpu_dsv41_rope_stride`: base 10000 for
/// uncompressed layers, base 160000 with the `YaRN` ramp (factor 16, original
/// context 65536, beta 32 / 1) for compressed ones.
pub(crate) fn frequencies(compressed: bool) -> &'static [f32; 32] {
    static TABLES: OnceLock<[[f32; 32]; 2]> = OnceLock::new();
    let tables = TABLES.get_or_init(|| {
        let mut t = [[0.0f32; 32]; 2];
        for (kind, row) in t.iter_mut().enumerate() {
            let base = if kind == 1 { 160_000.0f32 } else { 10_000.0 };
            let base64 = f64::from(base);
            let low = narrow(
                (64.0 * (65536.0 / (32.0 * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base64.ln()))
                    .floor(),
            );
            let high = narrow(
                (64.0 * (65536.0 / (2.0 * std::f64::consts::PI)).ln() / (2.0 * base64.ln())).ceil(),
            );
            for (i, f) in row.iter_mut().enumerate() {
                let fi = f32::from(u8::try_from(i).expect("lane"));
                let mut v = 1.0 / base.powf(fi / 32.0);
                if kind == 1 {
                    let ramp = ((fi - low) / (high - low)).clamp(0.0, 1.0);
                    let smooth = 1.0 - ramp;
                    v = (v / 16.0) * (1.0 - smooth) + v * smooth;
                }
                *f = v;
            }
        }
        t
    });
    &tables[usize::from(compressed)]
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "the C narrows these doubles to float"
)]
fn narrow(v: f64) -> f32 {
    v as f32
}

#[expect(
    clippy::cast_precision_loss,
    reason = "positions stay below 2^20, exact in f32"
)]
fn pos_f32(pos: u32) -> f32 {
    pos as f32
}

/// `kernel_dsv41_rope`: rotate the last 64 values of each `width` head of
/// `x` at position `pos`, BF16-rounding the results. `inverse` rotates back.
///
/// # Panics
/// If `x` is not whole heads of at least 64 values.
pub fn rope(x: &mut [f32], width: usize, pos: u32, compressed: bool, inverse: bool) {
    assert!(width >= 64 && x.len().is_multiple_of(width), "whole heads");
    let freqs = frequencies(compressed);
    let p = pos_f32(pos);
    for head in x.chunks_mut(width) {
        let tail = &mut head[width - 64..];
        for (lane, &f) in freqs.iter().enumerate() {
            let theta = p * f;
            let c = theta.cos();
            let s = if inverse { -theta.sin() } else { theta.sin() };
            let (re, im) = (tail[2 * lane], tail[2 * lane + 1]);
            tail[2 * lane] = bf16_round(re * c - im * s);
            tail[2 * lane + 1] = bf16_round(re * s + im * c);
        }
    }
}

/// Every `f16` bit pattern as `f32`.
fn f16_table() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| (0..=u16::MAX).map(f16::to_f32).collect())
}

/// Runs `f(row)` for every row of `out` on the available cores. Rows are
/// independent, so the result does not depend on the split.
pub fn par_rows(out: &mut [f32], f: impl Fn(usize) -> f32 + Sync) {
    let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let chunk = out.len().div_ceil(threads).max(64);
    if out.len() <= chunk {
        for (r, o) in out.iter_mut().enumerate() {
            *o = f(r);
        }
        return;
    }
    std::thread::scope(|s| {
        for (i, part) in out.chunks_mut(chunk).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (j, o) in part.iter_mut().enumerate() {
                    *o = f(i * chunk + j);
                }
            });
        }
    });
}

/// A dense weight matrix in its GGUF bytes, one row per output.
#[derive(Debug, Clone, Copy)]
pub enum Weight<'a> {
    F32(&'a [u8]),
    F16(&'a [u8]),
    Q8_0(&'a [u8]),
}

/// `Q8_0` row dot with f32 activations (`kernel_mul_mv_q8_0_f32`): per block
/// `d * sum(q * y)`.
fn dot_q8_0(row: &[u8], x: &[f32], table: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (b, xb) in row.as_chunks::<34>().0.iter().zip(x.as_chunks::<32>().0) {
        let d = table[usize::from(read_u16(b, 0))];
        let mut s = 0.0f32;
        for (&q, &v) in b[2..].iter().zip(xb) {
            s += f32::from(q.cast_signed()) * v;
        }
        acc += d * s;
    }
    acc
}

fn dot_f16(row: &[u8], x: &[f32], table: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (h, &v) in row.as_chunks::<2>().0.iter().zip(x) {
        acc += table[usize::from(u16::from_le_bytes([h[0], h[1]]))] * v;
    }
    acc
}

fn dot_f32(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (w, &v) in row.as_chunks::<4>().0.iter().zip(x) {
        acc += f32::from_le_bytes([w[0], w[1], w[2], w[3]]) * v;
    }
    acc
}

impl Weight<'_> {
    /// Bytes of one row of `in_dim` values.
    #[must_use]
    pub fn row_bytes(&self, in_dim: usize) -> usize {
        match self {
            Weight::F32(_) => in_dim * 4,
            Weight::F16(_) => in_dim * 2,
            Weight::Q8_0(_) => in_dim / 32 * 34,
        }
    }

    /// `out[r] = row_r . x` for `out_dim` rows (`metal_graph_matmul_plain_tensor`).
    ///
    /// # Panics
    /// If the matrix holds fewer than `out_dim` rows of `x.len()` values.
    #[must_use]
    pub fn matvec(&self, x: &[f32], out_dim: usize) -> Vec<f32> {
        let rb = self.row_bytes(x.len());
        let mut out = vec![0.0f32; out_dim];
        let table = f16_table();
        match *self {
            Weight::F32(w) => {
                assert!(w.len() >= rb * out_dim, "f32 rows");
                par_rows(&mut out, |r| dot_f32(&w[r * rb..(r + 1) * rb], x));
            }
            Weight::F16(w) => {
                assert!(w.len() >= rb * out_dim, "f16 rows");
                par_rows(&mut out, |r| dot_f16(&w[r * rb..(r + 1) * rb], x, table));
            }
            Weight::Q8_0(w) => {
                assert!(x.len().is_multiple_of(32), "Q8_0 rows are whole blocks");
                assert!(w.len() >= rb * out_dim, "q8_0 rows");
                par_rows(&mut out, |r| dot_q8_0(&w[r * rb..(r + 1) * rb], x, table));
            }
        }
        out
    }

    /// [`Weight::matvec`] then BF16 rounding (`ds41_matmul` with `round`).
    #[must_use]
    pub fn matvec_bf16(&self, x: &[f32], out_dim: usize) -> Vec<f32> {
        let mut out = self.matvec(x, out_dim);
        quantize(&mut out, out_dim, Format::Bf16);
        out
    }
}

/// `kernel_swiglu_f32`: `silu(min(g, c)) * clamp(u, -c, c)` (no clamp when
/// `c` is 0).
#[must_use]
pub fn swiglu(gate: f32, up: f32, clamp: f32) -> f32 {
    let (mut g, mut u) = (gate, up);
    if clamp > 1.0e-6 {
        g = g.min(clamp);
        u = u.clamp(-clamp, clamp);
    }
    g / (1.0 + (-g).exp()) * u
}

/// One routed expert's weights: `IQ2_XXS` gate and up rows (`n_ff` rows of
/// `n_embd`), `Q2_K` down rows (`n_embd` rows of `n_ff`).
#[derive(Debug, Clone, Copy)]
pub struct Expert<'a> {
    pub gate: &'a [u8],
    pub up: &'a [u8],
    pub down: &'a [u8],
    pub n_ff: usize,
}

/// One routed expert of `ds4_gpu_routed_moe_one_tensor`: the gate and up
/// rows over f32 `x`, the clamped `SwiGLU` scaled by the route `weight`
/// (`kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32`), then the down rows over
/// that f32 intermediate. Adds into `out`.
///
/// # Panics
/// If the expert slices are shorter than their rows.
pub fn routed_expert(out: &mut [f32], x: &[f32], e: Expert<'_>, weight: f32, clamp: f32) {
    let n_embd = x.len();
    let gate_row = n_embd / iq2_xxs::BLOCK_VALUES * iq2_xxs::BLOCK_BYTES;
    let down_row = e.n_ff / q2_k::BLOCK_VALUES * q2_k::BLOCK_BYTES;
    let mut mid = vec![0.0f32; e.n_ff];
    par_rows(&mut mid, |r| {
        let g = iq2_xxs::dot_f32(&e.gate[r * gate_row..(r + 1) * gate_row], x, n_embd);
        let u = iq2_xxs::dot_f32(&e.up[r * gate_row..(r + 1) * gate_row], x, n_embd);
        swiglu(g, u, clamp) * weight
    });
    let mut y = vec![0.0f32; out.len()];
    par_rows(&mut y, |r| {
        q2_k_dot_f32(&e.down[r * down_row..(r + 1) * down_row], &mid)
    });
    for (o, v) in out.iter_mut().zip(y) {
        *o += v;
    }
}

/// `Q2_K` row dot with f32 activations: per 16-value group
/// `d * scale * sum(q * y) - dmin * min * sum(y)`.
fn q2_k_dot_f32(row: &[u8], y: &[f32]) -> f32 {
    let table = f16_table();
    let mut acc = 0.0f32;
    for (b, yb) in row
        .as_chunks::<{ q2_k::BLOCK_BYTES }>()
        .0
        .iter()
        .zip(y.as_chunks::<{ q2_k::BLOCK_VALUES }>().0)
    {
        let d = table[usize::from(read_u16(b, 80))];
        let dmin = table[usize::from(read_u16(b, 82))];
        for (group, yg) in yb.as_chunks::<16>().0.iter().enumerate() {
            let q_base = 16 + 32 * (group / 8) + 16 * (group & 1);
            let shift = ((group / 2) & 3) * 2;
            let sc = b[group];
            let (mut sq, mut sy) = (0.0f32, 0.0f32);
            for (l, &v) in yg.iter().enumerate() {
                sq += f32::from((b[q_base + l] >> shift) & 3) * v;
                sy += v;
            }
            acc += d * f32::from(sc & 0x0f) * sq - dmin * f32::from(sc >> 4) * sy;
        }
    }
    acc
}

/// `ds4_gpu_attention_decode_heads_tensor` for one token: the
/// `flash_attn_ext_vec_f16` kernel reads Q and the K=V rows as half
/// precision, scales each dot by `1/sqrt(head_dim)` and folds each head's
/// learned sink logit into the softmax. Returns `n_head * head_dim` values.
#[must_use]
pub fn attention(q: &[f32], rows: &[f32], sinks: &[f32], head_dim: usize) -> Vec<f32> {
    let q16: Vec<f32> = q.iter().map(|&v| f16::round_trip(v)).collect();
    let rows16: Vec<f32> = rows.iter().map(|&v| f16::round_trip(v)).collect();
    crate::attn::attention_rows(&q16, &rows16, sinks, head_dim)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pow2_ceil_rounds_up_to_a_power_of_two() {
        assert_eq!(pow2_ceil(1.0), 1.0);
        assert_eq!(pow2_ceil(1.5), 2.0);
        assert_eq!(pow2_ceil(0.3), 0.5);
    }

    #[test]
    fn bf16_quantize_is_idempotent() {
        let mut x = vec![1.234_567f32, -3.0e-5, 65_504.1, 0.0];
        quantize(&mut x, 4, Format::Bf16);
        let once = x.clone();
        quantize(&mut x, 4, Format::Bf16);
        assert_eq!(x, once);
    }

    #[test]
    fn fp8_block_keeps_its_largest_value_on_the_grid() {
        let mut x: Vec<f32> = (0..32)
            .map(|i| f32::from(u8::try_from(i).unwrap()) * 0.37)
            .collect();
        quantize(&mut x, 32, Format::Fp8E8m0);
        // 31 * 0.37 -> BF16 11.5; scale 2^-5 makes it 368, between the E4M3
        // neighbours 352 (mantissa 3) and 384 (mantissa 4): a tie, to the even
        // code, so 384 * 2^-5.
        assert_eq!(x[31], 12.0);
        let mut again = x.clone();
        quantize(&mut again, 32, Format::Fp8E8m0);
        assert_eq!(again, x, "a quantized block is a fixed point");
    }

    #[test]
    fn fp4_values_land_on_the_e2m1_grid() {
        let mut x: Vec<f32> = (0..16)
            .map(|i| f32::from(u8::try_from(i).unwrap()) - 8.0)
            .collect();
        quantize(&mut x, 16, Format::Fp4E4m3);
        let mut again = x.clone();
        quantize(&mut again, 16, Format::Fp4E4m3);
        assert_eq!(again, x);
    }

    #[test]
    fn rope_inverse_undoes_rope_up_to_bf16() {
        let mut x: Vec<f32> = (0..128)
            .map(|i| f32::from(u8::try_from(i).unwrap()) / 64.0 - 1.0)
            .collect();
        quantize(&mut x, 128, Format::Bf16);
        let orig = x.clone();
        rope(&mut x, 128, 7, true, false);
        rope(&mut x, 128, 7, true, true);
        for (a, b) in x.iter().zip(&orig) {
            assert!((a - b).abs() < 0.02, "{a} vs {b}");
        }
        assert_eq!(&x[..64], &orig[..64], "only the tail rotates");
    }

    #[test]
    fn swiglu_clamps_gate_above_and_up_both_ways() {
        let big = swiglu(100.0, 100.0, 10.0);
        assert!((big - swiglu(10.0, 10.0, 0.0)).abs() < 1e-5);
        assert!(swiglu(1.0, -100.0, 10.0) < 0.0);
    }

    #[test]
    fn q8_0_matvec_scales_each_block() {
        // One row of 32: scale 0.5 (f16 0x3800), quants 1..=32.
        let mut row = vec![0x00u8, 0x38];
        row.extend((1..=32).map(|q: u8| q));
        let x = vec![1.0f32; 32];
        let out = Weight::Q8_0(&row).matvec(&x, 1);
        assert_eq!(out, vec![0.5 * 528.0]);
    }
}
