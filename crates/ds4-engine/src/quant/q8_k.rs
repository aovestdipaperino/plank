// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `Q8_K` activation blocks (`block_q8_K`, 292 bytes): `f32` scale, 256 `i8`
//! quants, 16 little-endian `i16` sums of 16 quants each.

use super::{lrint_i8, read_f32};

/// Values per block.
pub const BLOCK_VALUES: usize = 256;
/// Bytes per block.
pub const BLOCK_BYTES: usize = 292;

const QS_OFFSET: usize = 4;
const BSUMS_OFFSET: usize = QS_OFFSET + BLOCK_VALUES;

/// `ds4_quantize_row_q8_K`. The scale is `1 / iscale` with
/// `iscale = -127 / max` where `max` is the signed value of largest magnitude
/// (first on ties); an all-zero block is all zeros.
///
/// # Panics
/// If `x.len()` is not a multiple of 256 (the C aborts).
#[must_use]
pub fn quantize_row(x: &[f32]) -> Vec<u8> {
    assert_eq!(x.len() % BLOCK_VALUES, 0, "Q8_K length is not 256 aligned");
    let mut out = vec![0u8; x.len() / BLOCK_VALUES * BLOCK_BYTES];
    let (chunks, _) = x.as_chunks::<BLOCK_VALUES>();
    let (blocks, _) = out.as_chunks_mut::<BLOCK_BYTES>();
    for (chunk, blk) in chunks.iter().zip(blocks) {
        let mut max = 0.0f32;
        let mut amax = 0.0f32;
        for &v in chunk {
            let ax = v.abs();
            if ax > amax {
                amax = ax;
                max = v;
            }
        }
        if amax == 0.0 {
            continue; // d = 0, qs = 0, bsums = 0 already
        }
        let iscale = -127.0f32 / max;
        let mut qs = [0i8; BLOCK_VALUES];
        for (q, &v) in qs.iter_mut().zip(chunk) {
            *q = lrint_i8(iscale * v);
        }
        for (j, group) in qs.as_chunks::<16>().0.iter().enumerate() {
            let sum: i16 = group.iter().map(|&q| i16::from(q)).sum();
            let o = BSUMS_OFFSET + 2 * j;
            blk[o..o + 2].copy_from_slice(&sum.to_le_bytes());
        }
        for (dst, &q) in blk[QS_OFFSET..BSUMS_OFFSET].iter_mut().zip(&qs) {
            *dst = q.cast_unsigned();
        }
        blk[..4].copy_from_slice(&(1.0f32 / iscale).to_le_bytes());
    }
    out
}

/// The scale of block `b` in `blocks`.
#[must_use]
pub fn scale(blocks: &[u8], b: usize) -> f32 {
    read_f32(blocks, b * BLOCK_BYTES)
}

/// The 256 quants of block `b`, as raw bytes (`i8` two's complement).
#[must_use]
pub fn qs(blocks: &[u8], b: usize) -> &[u8] {
    let o = b * BLOCK_BYTES + QS_OFFSET;
    &blocks[o..o + BLOCK_VALUES]
}

/// The 16 group sums of block `b`.
#[must_use]
pub fn bsums(blocks: &[u8], b: usize) -> [i16; 16] {
    let o = b * BLOCK_BYTES + BSUMS_OFFSET;
    std::array::from_fn(|j| i16::from_le_bytes([blocks[o + 2 * j], blocks[o + 2 * j + 1]]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_size_is_292() {
        assert_eq!(BLOCK_BYTES, 4 + 256 + 32);
        assert_eq!(quantize_row(&[0.0; 512]).len(), 584);
    }

    #[test]
    fn zero_block_is_all_zero_bytes() {
        assert!(quantize_row(&[0.0; 256]).iter().all(|&b| b == 0));
    }

    #[test]
    fn largest_magnitude_maps_to_minus_127() {
        let mut x = [0.0f32; 256];
        x[3] = 2.0;
        x[9] = -1.0;
        let b = quantize_row(&x);
        assert_eq!(qs(&b, 0)[3].cast_signed(), -127);
        assert_eq!(scale(&b, 0), -2.0 / 127.0);
        assert_eq!(bsums(&b, 0)[0], -127 + 64);
    }

    #[test]
    fn bsums_are_group_sums() {
        let x: Vec<f32> = (0..256u16).map(|i| f32::from(i) - 100.0).collect();
        let b = quantize_row(&x);
        let q = qs(&b, 0);
        for (j, s) in bsums(&b, 0).iter().enumerate() {
            let want: i16 = q[j * 16..j * 16 + 16]
                .iter()
                .map(|&v| i16::from(v.cast_signed()))
                .sum();
            assert_eq!(*s, want);
        }
    }
}
