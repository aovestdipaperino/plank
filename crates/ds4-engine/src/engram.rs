// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! V4.1 Engram, layers 1 and 14: hashed n-gram lookups into two disk-only
//! tables of FP8 rows, a projection of the looked-up rows, and a gated
//! injection into the hyper-connection state.
//!
//! Ported from `refs/ds4/ds4_engram.c` (layout validation, the rolling n-gram
//! hash, the `e4m3_e8m0_32_row264` row decode with BF16 rounding, positioned
//! row reads) and from the `kernel_dsv41_engram_add` Metal kernel in
//! `refs/ds4/metal/dsv41.metal` (the gate and injection; the C has no CPU
//! version of it, the graph runs it on the GPU).
//!
//! The batching, thread pools and prefetch of the C are scheduling only and
//! are not ported: a row read is a row read, and the output of a batch is the
//! per-row output in token order.

use std::fs::File;
use std::path::Path;

use crate::dense::Dense;
use crate::error::{Error, Result};

/// Layers that carry an Engram table (`DS4_ENGRAM_LAYERS`).
pub const LAYERS: usize = 2;
/// The model layer index of each table: `blk.1` and `blk.14`.
pub const LAYER_IDS: [usize; LAYERS] = [1, 14];
/// N-gram order (`DS4_ENGRAM_NGRAM`): the token and the three before it.
pub const NGRAM: usize = 4;
/// Hash heads per n-gram order (`DS4_ENGRAM_HEADS`).
pub const HEADS: usize = 8;
/// Row lookups per token per layer: orders 2..=4 times [`HEADS`].
pub const COLS: usize = 24;
/// Values per decoded row (`DS4_ENGRAM_DIM`).
pub const DIM: usize = 256;
/// Bytes per stored row: 256 E4M3 codes then 8 E8M0 scales.
pub const ROW_BYTES: usize = 264;
/// History slot with no token (`DS4_ENGRAM_DEAD`).
pub const DEAD: i32 = -1;
/// Hyper-connection streams the injection touches.
pub const N_HC: usize = 4;

/// Whether `il` is one of the Engram layers (`ds41_engram_layer`).
#[must_use]
pub fn is_engram_layer(il: usize) -> bool {
    LAYER_IDS.contains(&il)
}

/// The table index (0 or 1) of an Engram layer.
#[must_use]
pub fn table_index(il: usize) -> Option<usize> {
    LAYER_IDS.iter().position(|&l| l == il)
}

/// The validated hashing parameters (`ds4_engram_layout`). Built only through
/// [`Layout::new`], so every method may assume `ds4_engram_layout_valid`.
#[derive(Debug, Clone)]
pub struct Layout {
    token_map: Vec<u32>,
    compressed_vocab_size: u32,
    pad_id: u32,
    rows: [u32; LAYERS],
    multipliers: [[u64; NGRAM]; LAYERS],
    primes: [[u32; COLS]; LAYERS],
}

impl Layout {
    /// `ds4_engram_layout_valid`, then the layout. `token_map` maps each of the
    /// model's token ids to a compressed id.
    ///
    /// # Errors
    /// [`Error::Format`] when the C would call the layout invalid: an empty or
    /// out-of-range map, a pad id outside the compressed vocabulary, an even or
    /// overflowing multiplier, a prime below 2 or primes that do not sum to the
    /// table's row count.
    pub fn new(
        token_map: Vec<u32>,
        compressed_vocab_size: u32,
        pad_id: u32,
        rows: [u32; LAYERS],
        multipliers: [[u64; NGRAM]; LAYERS],
        primes: [[u32; COLS]; LAYERS],
    ) -> Result<Self> {
        let bad = |what: &str| Err(Error::Format(format!("invalid Engram layout: {what}")));
        if token_map.is_empty()
            || compressed_vocab_size == 0
            || compressed_vocab_size > i32::MAX.unsigned_abs()
            || pad_id >= compressed_vocab_size
        {
            return bad("vocabulary or pad id");
        }
        if token_map.iter().any(|&t| t >= compressed_vocab_size) {
            return bad("token map entry outside the compressed vocabulary");
        }
        for layer in 0..LAYERS {
            let limit = i64::MAX.unsigned_abs() / u64::from(compressed_vocab_size);
            if multipliers[layer].iter().any(|&m| m & 1 == 0 || m > limit) {
                return bad("multiplier");
            }
            if primes[layer].iter().any(|&p| p < 2) {
                return bad("prime below 2");
            }
            let total: u64 = primes[layer].iter().map(|&p| u64::from(p)).sum();
            if total != u64::from(rows[layer]) {
                return bad("primes do not sum to the row count");
            }
        }
        Ok(Self {
            token_map,
            compressed_vocab_size,
            pad_id,
            rows,
            multipliers,
            primes,
        })
    }

    /// Row count of each table.
    #[must_use]
    pub fn rows(&self) -> [u32; LAYERS] {
        self.rows
    }

    /// Number of model token ids the map covers.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.token_map.len()
    }

    /// Size of the compressed vocabulary.
    #[must_use]
    pub fn compressed_vocab_size(&self) -> u32 {
        self.compressed_vocab_size
    }
}

/// The three compressed ids before the current token, newest first
/// (`ds4_engram_history`). Copying it snapshots the whole hash state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct History {
    tail: [i32; NGRAM - 1],
}

impl Default for History {
    /// `ds4_engram_history_reset`: no history.
    fn default() -> Self {
        Self {
            tail: [DEAD; NGRAM - 1],
        }
    }
}

impl History {
    /// The raw slots, newest first.
    #[must_use]
    pub fn tail(&self) -> [i32; NGRAM - 1] {
        self.tail
    }

    /// A history from raw slots (a snapshot restored from a session).
    #[must_use]
    pub fn from_tail(tail: [i32; NGRAM - 1]) -> Self {
        Self { tail }
    }

    /// The history after hashing `tokens` unmasked from an empty history:
    /// the compressed ids of the last three tokens, newest first. This is how
    /// `ds41_load_payload` rebuilds it, since a session payload does not
    /// carry it.
    ///
    /// # Errors
    /// [`Error::Format`] for a token outside the map.
    pub fn after(layout: &Layout, tokens: &[u32]) -> Result<Self> {
        let mut tail = [DEAD; NGRAM - 1];
        for (slot, &t) in tail.iter_mut().zip(tokens.iter().rev()) {
            *slot = usize::try_from(t)
                .ok()
                .and_then(|i| layout.token_map.get(i))
                .and_then(|&id| i32::try_from(id).ok())
                .ok_or_else(|| {
                    Error::Format(format!("Engram history: token {t} outside the map"))
                })?;
        }
        Ok(Self { tail })
    }
}

/// `ds4_engram_hash`: the table rows to read for each token, laid out
/// `[token][layer][column]` (`LAYERS * COLS` ids per token, masked tokens
/// included). A zero mask byte kills every n-gram crossing that position; the
/// caller must suppress the injection there itself. `history` advances by one
/// slot per token and is left untouched on error.
///
/// # Errors
/// [`Error::Format`] for a history slot outside the compressed vocabulary, a
/// token outside the map, or a mask shorter than the tokens.
///
/// # Panics
/// Never for a layout built by [`Layout::new`].
pub fn hash(
    layout: &Layout,
    history: &mut History,
    tokens: &[i32],
    mask: Option<&[u8]>,
) -> Result<Vec<u32>> {
    let bad = |what: &str| Err(Error::Format(format!("Engram hash: {what}")));
    for &t in &history.tail {
        let outside = u32::try_from(t).is_ok_and(|id| id >= layout.compressed_vocab_size);
        if t < DEAD || outside {
            return bad("history slot out of range");
        }
    }
    let mut mapped = Vec::with_capacity(tokens.len());
    for &t in tokens {
        match usize::try_from(t)
            .ok()
            .and_then(|i| layout.token_map.get(i))
        {
            Some(&id) => mapped.push(id),
            None => return bad("token outside the vocabulary"),
        }
    }
    if mask.is_some_and(|m| m.len() < tokens.len()) {
        return bad("mask shorter than the tokens");
    }
    let mut rows = Vec::with_capacity(tokens.len() * LAYERS * COLS);
    for (i, &id) in mapped.iter().enumerate() {
        let current = if mask.is_some_and(|m| m[i] == 0) {
            DEAD
        } else {
            i32::try_from(id).expect("compressed id fits i32")
        };
        let mut ids = [0u32; NGRAM];
        let mut blocked = false;
        for (j, slot) in ids.iter_mut().enumerate() {
            let value = if j == 0 { current } else { history.tail[j - 1] };
            blocked |= value == DEAD;
            *slot = if blocked {
                layout.pad_id
            } else {
                u32::try_from(value).expect("live id is non-negative")
            };
        }
        for layer in 0..LAYERS {
            let mult = &layout.multipliers[layer];
            let mut h = u64::from(ids[0]).wrapping_mul(mult[0]);
            let mut offset = 0u32;
            for j in 1..NGRAM {
                h ^= u64::from(ids[j]).wrapping_mul(mult[j]);
                for head in 0..HEADS {
                    let prime = layout.primes[layer][(j - 1) * HEADS + head];
                    let slot = u32::try_from(h % u64::from(prime)).expect("below a u32 prime");
                    rows.push(slot + offset);
                    offset += prime;
                }
            }
        }
        history.tail.rotate_right(1);
        history.tail[0] = current;
    }
    Ok(rows)
}

/// `e4m3` of `ds4_engram.c`: an FP8 E4M3 code as a float. Exact in f64.
fn e4m3(code: u8) -> f64 {
    let exponent = i32::from((code >> 3) & 15);
    let mantissa = f64::from(code & 7);
    let value = if exponent == 0 {
        mantissa * 2f64.powi(-9)
    } else {
        (8.0 + mantissa) * 2f64.powi(exponent - 10)
    };
    if code & 128 == 0 { value } else { -value }
}

/// Round an f32 bit pattern to BF16, ties to even, keeping f32 storage
/// (`dsv41_bf16`): non-finite patterns pass through untouched.
#[must_use]
pub fn bf16_round(x: f32) -> f32 {
    let mut bits = x.to_bits();
    if bits & 0x7f80_0000 != 0x7f80_0000 {
        bits = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    }
    f32::from_bits(bits & 0xffff_0000)
}

/// One stored row decoded to BF16-rounded floats (`init_engram_bf16` and the
/// inner loop of `ds4_engram_read`): `bf16(ldexpf(e4m3(code), scale - 127))`
/// with the scale of each 32-value group.
///
/// # Errors
/// [`Error::Format`] for an E4M3 NaN code (low seven bits all set), the E8M0
/// NaN scale 255, or a value that overflows BF16: the C fails the whole read
/// with `EDOM` for each.
pub fn decode_row(raw: &[u8; ROW_BYTES], out: &mut [f32; DIM]) -> Result<()> {
    for (j, slot) in out.iter_mut().enumerate() {
        let code = raw[j];
        let scale = raw[DIM + j / 32];
        if code & 127 == 127 || scale == 255 {
            return Err(Error::Format("Engram row holds a NaN code or scale".into()));
        }
        // Both factors are exact in f64, so the product is too; the single
        // narrowing to f32 is the one rounding `ldexpf` performs.
        let value = narrow(e4m3(code) * 2f64.powi(i32::from(scale) - 127));
        let rounded = bf16_round(value);
        if !rounded.is_finite() {
            return Err(Error::Format("Engram row value overflows BF16".into()));
        }
        *slot = rounded;
    }
    Ok(())
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "ldexpf's single rounding to f32, done in f64 where the product is exact"
)]
fn narrow(v: f64) -> f32 {
    v as f32
}

/// Where table rows come from (`ds4_engram_table`'s `pread`).
pub trait RowSource {
    /// Number of rows in the table.
    fn rows(&self) -> u32;

    /// Read row `row` into `buf`. `row` is below [`RowSource::rows`].
    ///
    /// # Errors
    /// [`Error::Io`] when the read fails or the file is short.
    fn read_row(&self, row: u32, buf: &mut [u8; ROW_BYTES]) -> Result<()>;
}

/// A table held in memory, for tests and small models.
#[derive(Debug, Clone, Copy)]
pub struct SliceTable<'a> {
    bytes: &'a [u8],
}

impl<'a> SliceTable<'a> {
    /// A table over `bytes`, a whole number of rows.
    ///
    /// # Errors
    /// [`Error::Format`] when the length is not a multiple of [`ROW_BYTES`].
    pub fn new(bytes: &'a [u8]) -> Result<Self> {
        if !bytes.len().is_multiple_of(ROW_BYTES) {
            return Err(Error::Format("Engram table is not whole rows".into()));
        }
        Ok(Self { bytes })
    }
}

impl RowSource for SliceTable<'_> {
    fn rows(&self) -> u32 {
        u32::try_from(self.bytes.len() / ROW_BYTES).expect("row count fits u32")
    }

    fn read_row(&self, row: u32, buf: &mut [u8; ROW_BYTES]) -> Result<()> {
        let start = row as usize * ROW_BYTES;
        buf.copy_from_slice(&self.bytes[start..start + ROW_BYTES]);
        Ok(())
    }
}

/// A table read from its own file handle at an offset (`ds4_engram_table`):
/// never mapped, never cached, one positioned read per row.
#[cfg(unix)]
#[derive(Debug)]
pub struct FileTable {
    file: File,
    offset: u64,
    rows: u32,
}

#[cfg(unix)]
impl FileTable {
    /// `ds4_engram_table_open`: a regular file holding `rows` rows from
    /// `offset`. The C also turns the page cache off (`F_NOCACHE`); std cannot,
    /// which only changes speed, never a result.
    ///
    /// # Errors
    /// [`Error::Io`] when the file cannot be opened, [`Error::Format`] when it
    /// is not a regular file or too short for the rows.
    pub fn open(path: &Path, offset: u64, rows: u32) -> Result<Self> {
        let bad = |what: &str| Err(Error::Format(format!("Engram table: {what}")));
        let bytes = u64::from(rows) * ROW_BYTES as u64;
        if rows == 0 || i64::try_from(offset).is_err() || bytes > i64::MAX.unsigned_abs() - offset {
            return bad("bad offset or row count");
        }
        let file = File::open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() || offset + bytes > meta.len() {
            return bad("not a regular file or shorter than the rows");
        }
        Ok(Self { file, offset, rows })
    }
}

#[cfg(unix)]
impl RowSource for FileTable {
    fn rows(&self) -> u32 {
        self.rows
    }

    fn read_row(&self, row: u32, buf: &mut [u8; ROW_BYTES]) -> Result<()> {
        use std::os::unix::fs::FileExt;
        let at = self.offset + u64::from(row) * ROW_BYTES as u64;
        self.file.read_exact_at(buf, at)?;
        Ok(())
    }
}

/// `ds4_engram_read`: decode `rows` into `out` (`rows.len() * DIM` floats).
/// Every id is range-checked before the first read, as in the C.
///
/// # Errors
/// [`Error::Format`] for an id outside the table or an undecodable row,
/// [`Error::Io`] for a failed read. `out` is then unspecified.
///
/// # Panics
/// If `out` is not exactly `rows.len() * DIM` long.
pub fn read_rows(source: &impl RowSource, rows: &[u32], out: &mut [f32]) -> Result<()> {
    assert_eq!(out.len(), rows.len() * DIM, "output holds one row per id");
    if rows.iter().any(|&r| r >= source.rows()) {
        return Err(Error::Format("Engram row id outside the table".into()));
    }
    let mut raw = [0u8; ROW_BYTES];
    for (&row, dst) in rows.iter().zip(out.as_chunks_mut::<DIM>().0) {
        source.read_row(row, &mut raw)?;
        decode_row(&raw, dst)?;
    }
    Ok(())
}

/// The [`COLS`] rows of one token and table, packed `[col][DIM]`: what the
/// projection consumes (`g->rows[i]`).
///
/// # Errors
/// As [`read_rows`].
pub fn read_token_rows(source: &impl RowSource, ids: &[u32; COLS]) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; COLS * DIM];
    read_rows(source, ids, &mut out)?;
    Ok(out)
}

/// The two tables' ids for one token out of a [`hash`] result, as
/// `ds4_engram_reader_start` takes them.
///
/// # Panics
/// If `token_ids` is not `LAYERS * COLS` long.
#[must_use]
pub fn split_layers(token_ids: &[u32]) -> [&[u32; COLS]; LAYERS] {
    assert_eq!(token_ids.len(), LAYERS * COLS, "one token's ids");
    let (a, b) = token_ids.split_at(COLS);
    [
        a.try_into().expect("COLS ids"),
        b.try_into().expect("COLS ids"),
    ]
}

/// The weights of one Engram layer, borrowed from the model.
#[derive(Debug, Clone, Copy)]
pub struct Layer<'a> {
    /// `engram_kv`: F16, `(N_HC + 1) * width` rows of `COLS * DIM` values.
    pub kv: &'a [u16],
    /// `engram_q_norm`: F32, `N_HC * width`.
    pub q_norm: &'a [f32],
    /// `engram_k_norm`: F32, `N_HC * width`.
    pub k_norm: &'a [f32],
    /// `n_embd`.
    pub width: usize,
}

impl Layer<'_> {
    /// The projection of one token's looked-up rows: `(N_HC + 1) * width`
    /// values, BF16-rounded (`ds41_matmul` with `round`). Four key streams
    /// followed by the value stream.
    ///
    /// # Panics
    /// If `rows` is not `COLS * DIM` long or the weights are too short.
    #[must_use]
    pub fn project(&self, rows: &[f32]) -> Vec<f32> {
        assert_eq!(rows.len(), COLS * DIM, "one token's rows");
        let mut kv = Dense::F16(self.kv).matvec(rows, (N_HC + 1) * self.width);
        for v in &mut kv {
            *v = bf16_round(*v);
        }
        kv
    }

    /// One token: project `rows`, then inject into `residual` (`N_HC * width`).
    ///
    /// # Panics
    /// As [`Layer::project`] and [`engram_add`].
    pub fn apply(&self, residual: &mut [f32], rows: &[f32], eps: f32) {
        let kv = self.project(rows);
        engram_add(residual, &kv, self.q_norm, self.k_norm, self.width, eps);
    }
}

/// Lanes of the Metal kernel's per-head reduction (one SIMD group).
const LANES: usize = 32;

/// `kernel_dsv41_engram_add` for one token. `residual` is `N_HC * width`,
/// `kv` is `(N_HC + 1) * width` (keys then value). For each stream `h` the gate
/// is `sigmoid(copysign(sqrt(max(|d|, 1e-6)), d))` where `d` is the dot of the
/// stream with `q_norm * k_norm * key`, divided by both RMS values and
/// `sqrt(width)`; then `residual += gate * value`, BF16-rounded.
///
/// The kernel reduces across a 32-lane SIMD group whose summation order the
/// hardware owns; here lane `l` sums elements `l, l + 32, ...` and the lanes are
/// added in order, so results agree with the GPU to rounding, not bit for bit.
///
/// # Panics
/// If a slice is shorter than the kernel reads.
pub fn engram_add(
    residual: &mut [f32],
    kv: &[f32],
    q_norm: &[f32],
    k_norm: &[f32],
    width: usize,
    eps: f32,
) {
    assert!(residual.len() >= N_HC * width, "residual streams");
    assert!(kv.len() >= (N_HC + 1) * width, "kv streams");
    assert!(q_norm.len() >= N_HC * width && k_norm.len() >= N_HC * width);
    let w = f32::from(u16::try_from(width).expect("width fits u16"));
    let value = &kv[N_HC * width..(N_HC + 1) * width];
    for h in 0..N_HC {
        let stream = &mut residual[h * width..(h + 1) * width];
        let key = &kv[h * width..(h + 1) * width];
        let qw = &q_norm[h * width..(h + 1) * width];
        let kw = &k_norm[h * width..(h + 1) * width];
        let (mut h2, mut k2, mut dot) = (0.0f32, 0.0f32, 0.0f32);
        for lane in 0..LANES {
            let (mut lh, mut lk, mut ld) = (0.0f32, 0.0f32, 0.0f32);
            for i in (lane..width).step_by(LANES) {
                let a = stream[i];
                let k = bf16_round(key[i]);
                lh += a * a;
                lk += k * k;
                ld += a * (qw[i] * kw[i]) * k;
            }
            h2 += lh;
            k2 += lk;
            dot += ld;
        }
        let dot =
            dot * (1.0 / (h2 / w + eps).sqrt()) * (1.0 / (k2 / w + eps).sqrt()) * (1.0 / w.sqrt());
        let gate = 1.0 / (1.0 + (-(dot.abs().max(1.0e-6).sqrt().copysign(dot))).exp());
        for (r, &v) in stream.iter_mut().zip(value) {
            *r = bf16_round(*r + gate * bf16_round(v));
        }
    }
}

/// `engram_add` over `rows` tokens (the batched prefill call): token `t` has
/// `residual[t * N_HC * width ..]` and `kv[t * (N_HC + 1) * width ..]`. A zero
/// byte in `mask` leaves that token's residual untouched (image positions).
/// Only the norms and width of `layer` are used.
///
/// # Panics
/// As [`engram_add`], or if `mask` is shorter than `rows`.
pub fn engram_add_rows(
    layer: &Layer,
    residual: &mut [f32],
    kv: &[f32],
    rows: usize,
    mask: Option<&[u8]>,
    eps: f32,
) {
    let width = layer.width;
    let res_stride = N_HC * width;
    let kv_stride = (N_HC + 1) * width;
    for t in 0..rows {
        if mask.is_some_and(|m| m[t] == 0) {
            continue;
        }
        engram_add(
            &mut residual[t * res_stride..(t + 1) * res_stride],
            &kv[t * kv_stride..(t + 1) * kv_stride],
            layer.q_norm,
            layer.k_norm,
            width,
            eps,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_known_codes() {
        assert!((e4m3(0x38) - 1.0).abs() < f64::EPSILON);
        assert!((e4m3(0x7e) - 448.0).abs() < f64::EPSILON);
        assert!((e4m3(0x01) - 2f64.powi(-9)).abs() < f64::EPSILON);
        assert!((e4m3(0xb8) + 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn nan_code_and_scale_are_refused() {
        let mut out = [0.0f32; DIM];
        let mut raw = [0u8; ROW_BYTES];
        raw[3] = 0x7f;
        assert!(decode_row(&raw, &mut out).is_err());
        raw[3] = 0;
        raw[DIM + 2] = 255;
        assert!(decode_row(&raw, &mut out).is_err());
        raw[DIM..].fill(127);
        raw[0] = 0x38;
        decode_row(&raw, &mut out).expect("valid row");
        assert!((out[0] - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn history_default_is_dead() {
        assert_eq!(History::default().tail(), [DEAD; 3]);
    }

    fn small_layout() -> Layout {
        let primes = [[2u32; COLS]; LAYERS];
        let total = u32::try_from(COLS * 2).expect("fits");
        Layout::new(
            vec![5, 3, 9, 1, 7, 2],
            10,
            0,
            [total; LAYERS],
            [[1, 3, 5, 7]; LAYERS],
            primes,
        )
        .expect("layout")
    }

    #[test]
    fn history_after_matches_hashing_the_tokens() {
        let layout = small_layout();
        for n in 0..=5 {
            let tokens: Vec<u32> = (0..n).map(|i| (i * 2 + 1) % 6).collect();
            let mut hashed = History::default();
            let as_i32: Vec<i32> = tokens
                .iter()
                .map(|&t| i32::try_from(t).expect("t"))
                .collect();
            hash(&layout, &mut hashed, &as_i32, None).expect("hash");
            assert_eq!(
                History::after(&layout, &tokens).expect("after"),
                hashed,
                "n={n}"
            );
        }
        assert!(History::after(&layout, &[6]).is_err());
    }
}
