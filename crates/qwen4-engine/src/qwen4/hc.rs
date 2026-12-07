// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Hyper-connections of the Qwen4 f32 reference (ds4.c 68ba9aa5):
//! `qwen4_ref_hc_mix` (~68534) and `qwen4_ref_hc_combine` (~68564).

use crate::error::Result;
use crate::quant::f64_to_f32;
use crate::qwen4::model::{HcWeights, Model};
use crate::qwen4::ops::{grouped_rms, sigmoid_stable, silu};
use crate::qwen4::pool::Pool;

/// `n_hc` as the C's `(float)hc` and `(double)hc`.
fn hc_f32(hc: usize) -> f32 {
    f32::from(u16::try_from(hc).expect("stream count fits u16"))
}

/// `qwen4_ref_hc_mix`: grouped RMS of `r` per stream, `down`,
/// `silu(lo / n_hc)`, `up`, then
/// `mixed[d] = (float)((sum_s (double)sigmoid(gate[s*E+d]) * xn[s*E+d]) / n_hc)`;
/// `inj[s] = 2 * sigmoid(inject_logit[s] / n_hc)` when the weights have an
/// inject and `inj` is given.
///
/// # Errors
/// `Error::Io` when a weight cannot be read.
pub fn mix(
    m: &Model,
    pool: &Pool,
    weights: &HcWeights,
    r: &[f32],
    mixed: &mut [f32],
    inj: Option<&mut [f32]>,
) -> Result<()> {
    let cfg = m.config();
    let (embd, hc) = (cfg.n_embd, cfg.n_hc);
    let hcf = hc_f32(hc);
    let norm = m.f32s(&weights.norm)?;
    let mut xn = vec![0.0f32; embd * hc];
    grouped_rms(&mut xn, &r[..embd * hc], Some(&norm), hc, cfg.rms_eps);
    let down = m.rows(&weights.down)?;
    let mut lo = vec![0.0f32; down.rows];
    pool.matvec(&down, &xn, &mut lo);
    for v in &mut lo {
        *v = silu(*v / hcf);
    }
    let up = m.rows(&weights.up)?;
    let mut gate = vec![0.0f32; up.rows];
    pool.matvec(&up, &lo, &mut gate);
    let hcd = f64::from(hcf);
    for (d, out) in mixed[..embd].iter_mut().enumerate() {
        let mut acc = 0.0f64;
        for s in 0..hc {
            let j = s * embd + d;
            acc += f64::from(sigmoid_stable(gate[j])) * f64::from(xn[j]);
        }
        *out = f64_to_f32(acc / hcd);
    }
    if let (Some(iw), Some(inj)) = (&weights.inject, inj) {
        let iw = m.rows(iw)?;
        pool.matvec(&iw, &xn, inj);
        for v in &mut inj[..hc] {
            *v = 2.0 * sigmoid_stable(*v / hcf);
        }
    }
    Ok(())
}

/// `qwen4_ref_hc_combine`: `R[s*E + d] += inj[s] * out[d]`, streams in
/// order. `E` is `out.len()`.
pub fn combine(r: &mut [f32], out: &[f32], inj: &[f32]) {
    let e = out.len();
    for (s, &k) in inj.iter().enumerate() {
        for (dst, &o) in r[s * e..(s + 1) * e].iter_mut().zip(out) {
            *dst += k * o;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combine_adds_each_stream_scaled_by_its_inject() {
        // Two streams of three values: R[s*E + d] += inj[s] * out[d].
        let mut r = vec![1.0f32, 2.0, 3.0, -1.0, 0.5, 0.25];
        let out = [0.5f32, -2.0, 4.0];
        let inj = [2.0f32, 0.25];
        combine(&mut r, &out, &inj);
        let want = [
            1.0 + 2.0 * 0.5,
            2.0 + 2.0 * -2.0,
            3.0 + 2.0 * 4.0,
            -1.0 + 0.25 * 0.5,
            0.5 + 0.25 * -2.0,
            0.25 + 0.25 * 4.0,
        ];
        assert_eq!(
            r.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v: &f32| v.to_bits()).collect::<Vec<_>>()
        );
    }
}
