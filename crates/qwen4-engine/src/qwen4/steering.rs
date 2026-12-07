// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Directional steering for Qwen4 (`qwen4exp`).
//!
//! Mirrors the C oracle (`ds4.c:1040`, `43665-43685`, `59209-59251`): a
//! raw little-endian `f32` matrix of shape `[n_trunk, n_embd]` (40 x 2048 for
//! Qwen4-35B-A3B, MTP layer excluded) applied in-place at two hook points per
//! trunk layer:
//! - post-mixer on `blk` (`attn_scale`, before `hc::combine`), and
//! - post-FFN/`MoE` on the active residual `R` (`ffn_scale`, all 4 streams).
//!
//! Directions are read verbatim with no normalization or clamping at load time.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use crate::error::{Error, Result};

/// Maximum absolute steering scale accepted by the engine (`-100..=100`).
pub const MAX_SCALE: f32 = 100.0;

/// Per-layer directional steering configuration for Qwen4.
#[derive(Debug, Clone, PartialEq)]
pub struct SteeringConfig {
    dirs: Arc<[f32]>,
    n_layers: usize,
    n_embd: usize,
    digest: String,
    attn_scale: f32,
    ffn_scale: f32,
}

impl SteeringConfig {
    /// Reads and validates a raw little-endian `f32` `[n_layers, n_embd]`
    /// steering vector file from disk.
    ///
    /// # Errors
    /// [`Error::Io`] if the file cannot be read; [`Error::Format`] if the file
    /// length does not match `n_layers * n_embd * 4` or either scale is
    /// non-finite or outside `-MAX_SCALE..=MAX_SCALE`.
    pub fn from_file(
        path: &Path,
        n_layers: usize,
        n_embd: usize,
        attn_scale: f32,
        ffn_scale: f32,
    ) -> Result<Self> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes, n_layers, n_embd, attn_scale, ffn_scale)
    }

    /// Parses and validates raw little-endian `f32` `[n_layers, n_embd]` bytes.
    ///
    /// # Errors
    /// [`Error::Format`] if `bytes.len() != n_layers * n_embd * 4`, if either
    /// dimension is zero, or if either scale is out of range.
    pub fn from_bytes(
        bytes: &[u8],
        n_layers: usize,
        n_embd: usize,
        attn_scale: f32,
        ffn_scale: f32,
    ) -> Result<Self> {
        Self::validate_scale(attn_scale)?;
        Self::validate_scale(ffn_scale)?;
        let expected_elems = n_layers
            .checked_mul(n_embd)
            .ok_or_else(|| Error::Format("steering shape overflow".into()))?;
        let expected_bytes = expected_elems
            .checked_mul(4)
            .ok_or_else(|| Error::Format("steering byte length overflow".into()))?;
        if expected_elems == 0 {
            return Err(Error::Format(
                "steering shape must have non-zero layers and width".into(),
            ));
        }
        if bytes.len() != expected_bytes {
            return Err(Error::Format(format!(
                "steering vector has {} bytes, expected {} ({n_layers} x {n_embd} f32)",
                bytes.len(),
                expected_bytes
            )));
        }
        let mut dirs = Vec::with_capacity(expected_elems);
        for &chunk in bytes.as_chunks::<4>().0 {
            dirs.push(f32::from_le_bytes(chunk));
        }
        let digest = short_sha1_hex(bytes);
        Ok(Self {
            dirs: Arc::from(dirs),
            n_layers,
            n_embd,
            digest,
            attn_scale: normalize_zero(attn_scale),
            ffn_scale: normalize_zero(ffn_scale),
        })
    }

    /// Builds a validated configuration from an already-decoded direction matrix
    /// and its 12-char lowercase hex SHA-1 digest.
    ///
    /// # Errors
    /// [`Error::Format`] if `dirs.len() != n_layers * n_embd`, if either
    /// dimension is zero, or if either scale is out of range.
    pub fn from_dirs(
        dirs: Arc<[f32]>,
        n_layers: usize,
        n_embd: usize,
        digest: String,
        attn_scale: f32,
        ffn_scale: f32,
    ) -> Result<Self> {
        Self::validate_scale(attn_scale)?;
        Self::validate_scale(ffn_scale)?;
        let expected_elems = n_layers
            .checked_mul(n_embd)
            .ok_or_else(|| Error::Format("steering shape overflow".into()))?;
        if expected_elems == 0 {
            return Err(Error::Format(
                "steering shape must have non-zero layers and width".into(),
            ));
        }
        if dirs.len() != expected_elems {
            return Err(Error::Format(format!(
                "steering vector has {} floats, expected {} ({n_layers} x {n_embd})",
                dirs.len(),
                expected_elems
            )));
        }
        Ok(Self {
            dirs,
            n_layers,
            n_embd,
            digest,
            attn_scale: normalize_zero(attn_scale),
            ffn_scale: normalize_zero(ffn_scale),
        })
    }

    /// Validates that `scale` is finite and within `-MAX_SCALE..=MAX_SCALE`.
    ///
    /// # Errors
    /// [`Error::Format`] if `scale` is `NaN`, infinite, or outside
    /// `[-100.0, 100.0]`.
    pub fn validate_scale(scale: f32) -> Result<()> {
        if !scale.is_finite() || scale.abs() > MAX_SCALE {
            return Err(Error::Format(format!(
                "steering scale {scale} must be finite and within -{MAX_SCALE}..={MAX_SCALE}"
            )));
        }
        Ok(())
    }

    /// Flattened `[n_layers, n_embd]` direction matrix.
    #[must_use]
    pub fn dirs(&self) -> &[f32] {
        &self.dirs
    }

    /// Direction row for trunk layer `il`.
    ///
    /// # Panics
    /// If `il >= self.n_layers`.
    #[must_use]
    pub fn layer_dir(&self, il: usize) -> &[f32] {
        assert!(
            il < self.n_layers,
            "steering layer {il} out of range 0..{}",
            self.n_layers
        );
        let start = il * self.n_embd;
        &self.dirs[start..start + self.n_embd]
    }

    /// 12-char lowercase hex SHA-1 prefix of the raw direction bytes.
    #[must_use]
    pub fn digest(&self) -> &str {
        &self.digest
    }

    /// Post-mixer attention/GDN projection scale.
    #[must_use]
    pub const fn attn_scale(&self) -> f32 {
        self.attn_scale
    }

    /// Post-FFN/`MoE` residual projection scale.
    #[must_use]
    pub const fn ffn_scale(&self) -> f32 {
        self.ffn_scale
    }

    /// Updates `ffn_scale` in place after validation.
    ///
    /// # Errors
    /// [`Error::Format`] if `scale` is non-finite or outside `-100..=100`.
    pub fn set_ffn_scale(&mut self, scale: f32) -> Result<()> {
        Self::validate_scale(scale)?;
        self.ffn_scale = normalize_zero(scale);
        Ok(())
    }

    /// True when at least one projection scale is non-zero.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.attn_scale != 0.0 || self.ffn_scale != 0.0
    }

    /// Canonical steering variant string for KV keys and snapshot trailers.
    ///
    /// Empty when inactive (`attn_scale == 0.0 && ffn_scale == 0.0`), else
    /// `"steer:<digest12>:ffn=<ffn>:attn=<attn>"`.
    #[must_use]
    pub fn variant(&self) -> String {
        format_variant(&self.digest, self.attn_scale, self.ffn_scale)
    }
}

/// Formats the canonical steering variant string shared by CPU and Metal.
#[must_use]
pub fn format_variant(digest: &str, attn_scale: f32, ffn_scale: f32) -> String {
    let attn = normalize_zero(attn_scale);
    let ffn = normalize_zero(ffn_scale);
    if attn == 0.0 && ffn == 0.0 {
        String::new()
    } else {
        format!("steer:{digest}:ffn={ffn}:attn={attn}")
    }
}

const fn normalize_zero(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

/// Exact C `cpu_directional_steering_project_rows` (`ds4.c:43665-43685`):
/// for each contiguous `dir.len()`-wide row in `x`, computes
/// `dot = sum_i xr[i] * dir[i]` and updates `xr[i] -= (scale * dot) * dir[i]`.
///
/// # Panics
/// If `dir` is non-empty and `x.len()` is not a multiple of `dir.len()`.
pub fn project_rows(x: &mut [f32], dir: &[f32], scale: f32) {
    if scale == 0.0 || dir.is_empty() {
        return;
    }
    let width = dir.len();
    assert!(
        x.len().is_multiple_of(width),
        "project_rows: x length {} is not a multiple of dir width {width}",
        x.len()
    );
    for row in x.chunks_exact_mut(width) {
        let mut dot = 0.0_f32;
        for (&xv, &dv) in row.iter().zip(dir.iter()) {
            dot += xv * dv;
        }
        let coeff = scale * dot;
        for (xv, &dv) in row.iter_mut().zip(dir.iter()) {
            *xv -= coeff * dv;
        }
    }
}

/// Std-only 12-hex-char SHA-1 prefix of `bytes`, matching plank's
/// `session::sha1_hex(&bytes)[..12]` so snapshot trailers and KV tier keys
/// use the exact same digest without adding a crate dependency to `qwen4-engine`.
#[must_use]
pub fn short_sha1_hex(bytes: &[u8]) -> String {
    let digest = sha1(bytes);
    let mut out = String::with_capacity(12);
    for byte in &digest[..6] {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// FIPS 180-4 SHA-1 over `data`.
fn sha1(data: &[u8]) -> [u8; 20] {
    let mut state: [u32; 5] = [
        0x6745_2301,
        0xEFCD_AB89,
        0x98BA_DCFE,
        0x1032_5476,
        0xC3D2_E1F0,
    ];

    let (blocks, rem) = data.as_chunks::<64>();
    for block in blocks {
        sha1_compress(&mut state, block);
    }

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut tail = [0_u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let total = if rem.len() + 1 + 8 <= 64 { 64 } else { 128 };
    tail[total - 8..total].copy_from_slice(&bit_len.to_be_bytes());

    let (tail_blocks, _) = tail[..total].as_chunks::<64>();
    for block in tail_blocks {
        sha1_compress(&mut state, block);
    }

    let mut out = [0_u8; 20];
    for (dst, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(state) {
        *dst = word.to_be_bytes();
    }
    out
}

fn sha1_compress(state: &mut [u32; 5], block: &[u8; 64]) {
    let mut schedule = [0_u32; 80];
    for (word, &bytes) in schedule.iter_mut().zip(block.as_chunks::<4>().0) {
        *word = u32::from_be_bytes(bytes);
    }
    for idx in 16..80 {
        schedule[idx] =
            (schedule[idx - 3] ^ schedule[idx - 8] ^ schedule[idx - 14] ^ schedule[idx - 16])
                .rotate_left(1);
    }

    let [mut va, mut vb, mut vc, mut vd, mut ve] = *state;
    for (round, &wi) in schedule.iter().enumerate() {
        let (mix, constant) = match round {
            0..=19 => ((vb & vc) | ((!vb) & vd), 0x5A82_7999_u32),
            20..=39 => (vb ^ vc ^ vd, 0x6ED9_EBA1_u32),
            40..=59 => ((vb & vc) | (vb & vd) | (vc & vd), 0x8F1B_BCDC_u32),
            _ => (vb ^ vc ^ vd, 0xCA62_C1D6_u32),
        };
        let temp = va
            .rotate_left(5)
            .wrapping_add(mix)
            .wrapping_add(ve)
            .wrapping_add(constant)
            .wrapping_add(wi);
        ve = vd;
        vd = vc;
        vc = vb.rotate_left(30);
        vb = va;
        va = temp;
    }

    state[0] = state[0].wrapping_add(va);
    state[1] = state[1].wrapping_add(vb);
    state[2] = state[2].wrapping_add(vc);
    state[3] = state[3].wrapping_add(vd);
    state[4] = state[4].wrapping_add(ve);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c_project_ref(x: &mut [f32], dir: &[f32], scale: f32) {
        let width = dir.len();
        let rows = x.len() / width;
        for r in 0..rows {
            let xr = &mut x[r * width..(r + 1) * width];
            let mut dot = 0.0_f32;
            for i in 0..width {
                dot += xr[i] * dir[i];
            }
            let coeff = scale * dot;
            for i in 0..width {
                xr[i] -= coeff * dir[i];
            }
        }
    }

    #[test]
    fn project_rows_matches_c_formula() {
        let init = [1.25_f32, -2.5, 0.75, 3.125, -0.5, 4.0, -1.75, 2.25];
        let dir = [0.5_f32, -0.5, 0.5, 0.5];
        for scale in [1.0_f32, 2.0, -0.5, 0.0] {
            let mut got = init;
            let mut want = init;
            project_rows(&mut got, &dir, scale);
            if scale != 0.0 {
                c_project_ref(&mut want, &dir, scale);
            }
            for (g, w) in got.iter().zip(want.iter()) {
                assert_eq!(g.to_bits(), w.to_bits(), "scale={scale}");
            }
        }
    }

    #[test]
    fn from_bytes_validates_exact_length_and_scale_range() {
        let good = vec![0_u8; 2 * 4 * 4];
        assert!(SteeringConfig::from_bytes(&good, 2, 4, 0.0, 1.0).is_ok());
        assert!(SteeringConfig::from_bytes(&good[..good.len() - 4], 2, 4, 0.0, 1.0).is_err());
        assert!(SteeringConfig::from_bytes(&good[..good.len() - 1], 2, 4, 0.0, 1.0).is_err());
        let mut long = good.clone();
        long.extend_from_slice(&[0; 4]);
        assert!(SteeringConfig::from_bytes(&long, 2, 4, 0.0, 1.0).is_err());

        for bad_scale in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 100.5, -100.5] {
            assert!(SteeringConfig::from_bytes(&good, 2, 4, bad_scale, 0.0).is_err());
            assert!(SteeringConfig::from_bytes(&good, 2, 4, 0.0, bad_scale).is_err());
        }
        assert!(SteeringConfig::from_bytes(&good, 2, 4, 100.0, -100.0).is_ok());
    }

    #[test]
    fn variant_is_empty_when_scales_are_zero_and_stable_when_nonzero() {
        // FIPS 180-4 test vectors.
        assert_eq!(short_sha1_hex(b"abc"), "a9993e364706");
        assert_eq!(short_sha1_hex(b""), "da39a3ee5e6b");
        assert_eq!(
            short_sha1_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "84983e441c3b"
        );

        let bytes = [1.0_f32, 0.0, 0.0, 0.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        let digest = short_sha1_hex(&bytes);
        let mut cfg = SteeringConfig::from_bytes(&bytes, 1, 4, 0.0, 0.0).unwrap();
        assert!(!cfg.is_active());
        assert_eq!(cfg.variant(), "");

        cfg.set_ffn_scale(1.5).unwrap();
        assert!(cfg.is_active());
        assert_eq!(cfg.variant(), format!("steer:{digest}:ffn=1.5:attn=0"));

        cfg.set_ffn_scale(-0.0).unwrap();
        assert!(!cfg.is_active());
        assert_eq!(cfg.variant(), "");
    }
}
