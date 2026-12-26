// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! GGUF container reader: the metadata and the tensor table. Tensor data is
//! never read here; `data_start` and each tensor's `offset` locate it.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};

/// A declared string longer than this is not a real GGUF.
const MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;
/// Metadata entries beyond this are refused.
const MAX_KV: u64 = 1 << 20;
/// Tensors beyond this are refused.
const MAX_TENSORS: u64 = 1 << 20;
/// Array elements beyond this are refused (the `DeepSeek` vocabulary is ~129k).
const MAX_ARRAY: u64 = 1 << 26;
/// Default `general.alignment` when the key is absent.
const DEFAULT_ALIGNMENT: u64 = 32;

/// One metadata value. Arrays the engine reads are kept; the rest are
/// recorded as [`Value::Skipped`] after being walked past.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    /// Raw bytes: GGUF strings are not guaranteed to be valid UTF-8.
    String(Vec<u8>),
    U64(u64),
    I64(i64),
    F64(f64),
    /// An array of strings (the vocabulary and merge tables).
    Strings(Vec<Vec<u8>>),
    /// An array of `u32`.
    U32s(Vec<u32>),
    /// An array of `i32` (`compress_ratios`).
    I32s(Vec<i32>),
    /// An array of `f32` (vision image mean/std).
    F32s(Vec<f32>),
    /// An array of `u64` (the Engram hash multipliers).
    U64s(Vec<u64>),
    /// An array of another scalar type, not kept.
    Skipped {
        elem: u32,
        len: u64,
    },
}

/// One entry of the tensor table.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    /// The ggml type id, as stored.
    pub ggml_type: u32,
    /// Byte offset from the shard's `data_start`.
    pub offset: u64,
    /// Shard file index (`0` for single-file GGUFs).
    pub shard: usize,
}

/// A parsed GGUF header (single file or merged multi-shard split).
#[derive(Debug)]
pub struct Gguf {
    pub version: u32,
    metadata: HashMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    /// Absolute file offset of the first tensor byte in shard 0.
    pub data_start: u64,
    /// Per-shard `data_start` offsets (`shard_starts[0] == data_start`).
    pub shard_starts: Vec<u64>,
    pub alignment: u64,
}

struct Counting<R> {
    inner: R,
    pos: u64,
}

impl<R: Read> Counting<R> {
    fn bytes<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut b = [0u8; N];
        self.inner.read_exact(&mut b)?;
        self.pos += N as u64;
        Ok(b)
    }
    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.bytes::<1>()?[0])
    }
    fn u16(&mut self) -> io::Result<u16> {
        Ok(u16::from_le_bytes(self.bytes()?))
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn skip(&mut self, n: u64) -> io::Result<()> {
        let copied = io::copy(&mut (&mut self.inner).take(n), &mut io::sink())?;
        self.pos += copied;
        if copied == n {
            Ok(())
        } else {
            Err(io::ErrorKind::UnexpectedEof.into())
        }
    }
    fn string(&mut self) -> Result<Vec<u8>> {
        let len = self.u64()?;
        if len > MAX_STRING_BYTES {
            return Err(Error::Format(format!(
                "string length {len} is not plausible"
            )));
        }
        let mut buf = vec![0u8; usize::try_from(len).map_err(|_| Error::Format("length".into()))?];
        self.inner.read_exact(&mut buf)?;
        self.pos += len;
        Ok(buf)
    }
}

/// Width in bytes of a fixed-size scalar type id, `None` for string/array.
fn scalar_width(ty: u32) -> Option<u64> {
    match ty {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn read_value<R: Read>(c: &mut Counting<R>, ty: u32) -> Result<Value> {
    Ok(match ty {
        0 => Value::U8(c.u8()?),
        1 => Value::I8(i8::from_le_bytes([c.u8()?])),
        2 => Value::U16(c.u16()?),
        3 => Value::I16(i16::from_le_bytes(c.u16()?.to_le_bytes())),
        4 => Value::U32(c.u32()?),
        5 => Value::I32(i32::from_le_bytes(c.u32()?.to_le_bytes())),
        6 => Value::F32(f32::from_le_bytes(c.u32()?.to_le_bytes())),
        7 => Value::Bool(c.u8()? != 0),
        8 => Value::String(c.string()?),
        9 => read_array(c, 0)?,
        10 => Value::U64(c.u64()?),
        11 => Value::I64(i64::from_le_bytes(c.u64()?.to_le_bytes())),
        12 => Value::F64(f64::from_le_bytes(c.u64()?.to_le_bytes())),
        other => return Err(Error::Format(format!("unknown value type {other}"))),
    })
}

/// Deepest array nesting the C's `skip_value` accepts.
const MAX_DEPTH: u32 = 8;

/// Walks past one value without keeping it, like the C's `skip_value`.
fn skip_value<R: Read>(c: &mut Counting<R>, ty: u32, depth: u32) -> Result<()> {
    if depth > MAX_DEPTH {
        return Err(Error::Format("metadata array nesting is too deep".into()));
    }
    if let Some(width) = scalar_width(ty) {
        c.skip(width)?;
        return Ok(());
    }
    match ty {
        8 => {
            c.string()?;
        }
        9 => {
            read_array(c, depth)?;
        }
        other => return Err(Error::Format(format!("unknown value type {other}"))),
    }
    Ok(())
}

/// Reads an array at nesting `depth` (0 for a top-level metadata value).
fn read_array<R: Read>(c: &mut Counting<R>, depth: u32) -> Result<Value> {
    let elem = c.u32()?;
    let len = c.u64()?;
    if len > MAX_ARRAY {
        return Err(Error::Format(format!(
            "array length {len} is not plausible"
        )));
    }
    let n = usize::try_from(len).map_err(|_| Error::Format("length".into()))?;
    Ok(match elem {
        8 => {
            let mut v = Vec::with_capacity(n.min(1 << 16));
            for _ in 0..n {
                v.push(c.string()?);
            }
            Value::Strings(v)
        }
        4 => {
            let mut v = Vec::with_capacity(n.min(1 << 16));
            for _ in 0..n {
                v.push(c.u32()?);
            }
            Value::U32s(v)
        }
        5 => {
            let mut v = Vec::with_capacity(n.min(1 << 16));
            for _ in 0..n {
                v.push(i32::from_le_bytes(c.u32()?.to_le_bytes()));
            }
            Value::I32s(v)
        }
        6 => {
            let mut v = Vec::with_capacity(n.min(1 << 16));
            for _ in 0..n {
                v.push(f32::from_bits(c.u32()?));
            }
            Value::F32s(v)
        }
        10 => {
            let mut v = Vec::with_capacity(n.min(1 << 16));
            for _ in 0..n {
                v.push(c.u64()?);
            }
            Value::U64s(v)
        }
        _ => {
            if let Some(width) = scalar_width(elem) {
                c.skip(width * len)?;
            } else if elem == 9 {
                for _ in 0..len {
                    skip_value(c, elem, depth + 1)?;
                }
            } else {
                return Err(Error::Format(format!(
                    "unsupported array element type {elem}"
                )));
            }
            Value::Skipped { elem, len }
        }
    })
}

impl Gguf {
    /// Opens `path` and, if it belongs to a multi-file GGUF split
    /// (`split.count > 1`, standard `llama.cpp` `*-XXXXX-of-YYYYY.gguf`
    /// naming), opens every sibling shard in order `0..count` and merges their
    /// tensor tables. Metadata comes from shard 0.
    ///
    /// Returns the merged [`Gguf`] and the ordered shard paths (`paths[t.shard]`).
    ///
    /// # Errors
    /// [`Error::Io`] if any shard cannot be read, [`Error::Format`] if the
    /// split naming or headers are inconsistent.
    pub fn open_all(path: &Path) -> Result<(Self, Vec<PathBuf>)> {
        let first = Self::open(path)?;
        let count = first.split_count().unwrap_or(1);
        if count <= 1 {
            return Ok((first, vec![path.to_path_buf()]));
        }
        let paths = split_shard_paths(path, count)?;
        let mut merged = if first.split_no() == Some(0) && paths[0] == path {
            first
        } else {
            Self::open(&paths[0])?
        };
        if merged.split_no().unwrap_or(0) != 0 {
            return Err(Error::Format(format!(
                "split shard 0 ({}) declares split.no = {:?}",
                paths[0].display(),
                merged.split_no()
            )));
        }
        for (idx, shard_path) in paths.iter().enumerate().skip(1) {
            let shard = Self::open(shard_path)?;
            if shard.split_count() != Some(count) {
                return Err(Error::Format(format!(
                    "split shard {} declares split.count = {:?}, expected {count}",
                    shard_path.display(),
                    shard.split_count()
                )));
            }
            if shard.split_no().map(|n| n as usize) != Some(idx) {
                return Err(Error::Format(format!(
                    "split shard {} declares split.no = {:?}, expected {idx}",
                    shard_path.display(),
                    shard.split_no()
                )));
            }
            merged.shard_starts.push(shard.data_start);
            for mut t in shard.tensors {
                t.shard = idx;
                merged.tensors.push(t);
            }
        }
        Ok((merged, paths))
    }

    /// Reads the header of the GGUF file at `path`.
    ///
    /// # Errors
    /// [`Error::Io`] if the file cannot be read, [`Error::Format`] if it is
    /// not a GGUF this reader understands.
    pub fn open(path: &Path) -> Result<Self> {
        Self::parse(BufReader::with_capacity(1 << 20, File::open(path)?))
    }

    /// Parses a GGUF header from any reader positioned at the start.
    ///
    /// # Errors
    /// See [`Gguf::open`].
    pub fn parse<R: Read>(reader: R) -> Result<Self> {
        let mut c = Counting {
            inner: reader,
            pos: 0,
        };
        if &c.bytes::<4>()? != b"GGUF" {
            return Err(Error::Format("bad magic".into()));
        }
        let version = c.u32()?;
        if version != 3 {
            return Err(Error::Format(format!(
                "only GGUF v3 is supported, found v{version}"
            )));
        }
        let n_tensors = c.u64()?;
        let n_kv = c.u64()?;
        if n_kv > MAX_KV || n_tensors > MAX_TENSORS {
            return Err(Error::Format("entry counts are not plausible".into()));
        }

        let mut metadata = HashMap::new();
        for _ in 0..n_kv {
            let key = String::from_utf8(c.string()?)
                .map_err(|_| Error::Format("metadata key is not UTF-8".into()))?;
            let ty = c.u32()?;
            let value = read_value(&mut c, ty)?;
            metadata.insert(key, value);
        }

        let mut tensors = Vec::new();
        for _ in 0..n_tensors {
            let name = String::from_utf8(c.string()?)
                .map_err(|_| Error::Format("tensor name is not UTF-8".into()))?;
            let n_dims = c.u32()?;
            if n_dims > 8 {
                return Err(Error::Format(format!("tensor {name} has {n_dims} dims")));
            }
            let mut dims = Vec::new();
            for _ in 0..n_dims {
                dims.push(c.u64()?);
            }
            let ggml_type = c.u32()?;
            let offset = c.u64()?;
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
                shard: 0,
            });
        }

        let alignment = match metadata.get("general.alignment") {
            Some(Value::U32(a)) if *a > 0 => u64::from(*a),
            _ => DEFAULT_ALIGNMENT,
        };
        let data_start = c.pos.div_ceil(alignment) * alignment;
        Ok(Self {
            version,
            metadata,
            tensors,
            data_start,
            shard_starts: vec![data_start],
            alignment,
        })
    }

    /// A string value as UTF-8, `None` if absent, not a string, or not UTF-8.
    #[must_use]
    pub fn str(&self, key: &str) -> Option<&str> {
        match self.metadata.get(key)? {
            Value::String(b) => std::str::from_utf8(b).ok(),
            _ => None,
        }
    }

    /// A `u32` value, `None` if absent or another type.
    #[must_use]
    pub fn u32(&self, key: &str) -> Option<u32> {
        match self.metadata.get(key)? {
            Value::U32(v) => Some(*v),
            _ => None,
        }
    }

    /// An `i32` value, `None` if absent or another type.
    #[must_use]
    pub fn i32(&self, key: &str) -> Option<i32> {
        match self.metadata.get(key)? {
            Value::I32(v) => Some(*v),
            _ => None,
        }
    }

    /// An `f32` value (an `f64` is narrowed), `None` if absent or another type.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "an f64 metadata value narrows to the f32 the model uses"
    )]
    pub fn f32(&self, key: &str) -> Option<f32> {
        match self.metadata.get(key)? {
            Value::F32(v) => Some(*v),
            Value::F64(v) => Some(*v as f32),
            _ => None,
        }
    }

    /// An integer array widened to `u64`: `U64s`, or `U32s`/`I32s` whose
    /// values are all non-negative. `None` if absent, another type, or a
    /// negative entry.
    #[must_use]
    pub fn u64s(&self, key: &str) -> Option<Vec<u64>> {
        match self.metadata.get(key)? {
            Value::U64s(v) => Some(v.clone()),
            Value::U32s(v) => Some(v.iter().map(|&x| u64::from(x)).collect()),
            Value::I32s(v) => v.iter().map(|&x| u64::try_from(x).ok()).collect(),
            _ => None,
        }
    }

    /// A string-array value.
    #[must_use]
    pub fn strings(&self, key: &str) -> Option<&[Vec<u8>]> {
        match self.metadata.get(key)? {
            Value::Strings(v) => Some(v),
            _ => None,
        }
    }

    /// Every metadata key, in no particular order.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.metadata.keys().map(String::as_str)
    }

    /// Any metadata value.
    #[must_use]
    pub fn value(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }

    /// A `u16` or `u32` value widened to `u32`, `None` if absent or another type.
    #[must_use]
    pub fn u16_or_u32(&self, key: &str) -> Option<u32> {
        match self.metadata.get(key)? {
            Value::U16(v) => Some(u32::from(*v)),
            Value::U32(v) => Some(*v),
            _ => None,
        }
    }

    /// Total shard count (`split.count`), when the file is part of a split GGUF.
    #[must_use]
    pub fn split_count(&self) -> Option<u32> {
        self.u16_or_u32("split.count")
    }

    /// Zero-based shard index (`split.no`), when the file is part of a split GGUF.
    #[must_use]
    pub fn split_no(&self) -> Option<u32> {
        self.u16_or_u32("split.no")
    }

    /// Absolute byte offset of `t` within its shard file `t.shard`.
    #[must_use]
    pub fn tensor_abs_offset(&self, t: &TensorInfo) -> u64 {
        self.shard_starts[t.shard] + t.offset
    }

    /// A tensor-table entry by name.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

/// Derives all `count` sibling shard paths from either:
/// - `llama.cpp`-style split naming `<prefix>-XXXXX-of-YYYYY.gguf`, or
/// - plank's managed install naming `<id>.gguf` + `<id>.main-2.gguf`, `<id>.main-3.gguf`, …
fn split_shard_paths(path: &Path, count: u32) -> Result<Vec<PathBuf>> {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| Error::Format("split GGUF path has no UTF-8 filename".into()))?;
    let stem = name.strip_suffix(".gguf").ok_or_else(|| {
        Error::Format(format!(
            "split GGUF filename {name} does not end with .gguf"
        ))
    })?;
    let parent = path.parent().unwrap_or_else(|| Path::new(""));
    if let Some((prefix, rest)) = stem.rsplit_once("-of-") {
        let declared_count: u32 = rest.parse().map_err(|_| {
            Error::Format(format!(
                "split GGUF filename {name} has non-numeric shard count {rest}"
            ))
        })?;
        if declared_count != count {
            return Err(Error::Format(format!(
                "split GGUF filename {name} declares {declared_count} shards, header says {count}"
            )));
        }
        let width = rest.len().max(5);
        let (base, idx_str) = prefix.rsplit_once('-').ok_or_else(|| {
            Error::Format(format!(
                "split GGUF filename {name} does not match *-XXXXX-of-YYYYY.gguf"
            ))
        })?;
        if idx_str.is_empty() || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
            return Err(Error::Format(format!(
                "split GGUF filename {name} has non-numeric shard index {idx_str}"
            )));
        }
        let mut out = Vec::with_capacity(count as usize);
        for i in 1..=count {
            out.push(parent.join(format!("{base}-{i:0width$}-of-{count:0width$}.gguf")));
        }
        return Ok(out);
    }
    // Plank managed layout: `<id>.gguf`, `<id>.main-2.gguf`, `<id>.main-3.gguf`, …
    let base = stem
        .rsplit_once(".main-")
        .filter(|(_, idx)| !idx.is_empty() && idx.bytes().all(|b| b.is_ascii_digit()))
        .map_or(stem, |(b, _)| b);
    let mut out = Vec::with_capacity(count as usize);
    out.push(parent.join(format!("{base}.gguf")));
    for i in 2..=count {
        out.push(parent.join(format!("{base}.main-{i}.gguf")));
    }
    Ok(out)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::testgguf::Builder;

    #[test]
    fn reads_scalars_strings_and_arrays() {
        let bytes = Builder::new()
            .kv_string("general.architecture", "deepseek41")
            .kv_u32("deepseek4.block_count", 43)
            .kv_strings("tokenizer.ggml.tokens", &["a", "b", "ab"])
            .kv_i32s("deepseek4.attention.compress_ratios", &[0, 4, 128])
            .kv_u16s("skipped.array", &[1, 2, 3])
            .kv_u32("after.skipped", 7)
            .build();
        let g = Gguf::parse(&bytes[..]).unwrap();
        assert_eq!(g.version, 3);
        assert_eq!(g.str("general.architecture"), Some("deepseek41"));
        assert_eq!(g.u32("deepseek4.block_count"), Some(43));
        let toks = g.strings("tokenizer.ggml.tokens").unwrap();
        assert_eq!(toks, &[b"a".to_vec(), b"b".to_vec(), b"ab".to_vec()]);
        assert_eq!(
            g.u32("after.skipped"),
            Some(7),
            "skipping must land on the next key"
        );
        assert!(g.str("missing").is_none());
    }

    #[test]
    fn f32_and_widened_u64_arrays() {
        let bytes = Builder::new()
            .kv_f32("eps", 1e-6)
            .kv_u64s("big", &[1, u64::MAX])
            .kv_u32s("mid", &[0, 7])
            .kv_i32s("small", &[0, 4])
            .kv_i32s("negative", &[1, -1])
            .kv_u32("scalar", 3)
            .build();
        let g = Gguf::parse(&bytes[..]).unwrap();
        assert_eq!(g.f32("eps"), Some(1e-6));
        assert_eq!(g.f32("scalar"), None);
        assert_eq!(g.u64s("big"), Some(vec![1, u64::MAX]));
        assert_eq!(g.u64s("mid"), Some(vec![0, 7]));
        assert_eq!(g.u64s("small"), Some(vec![0, 4]));
        assert_eq!(g.u64s("negative"), None);
        assert_eq!(g.u64s("scalar"), None);
        assert_eq!(g.u64s("absent"), None);
    }

    #[test]
    fn tensor_table_and_data_start_are_aligned() {
        let bytes = Builder::new()
            .kv_string("general.architecture", "deepseek4")
            .tensor("token_embd.weight", &[8, 4], 8, 0)
            .tensor("output.weight", &[8, 4], 8, 1024)
            .build();
        let g = Gguf::parse(&bytes[..]).unwrap();
        assert_eq!(g.tensors.len(), 2);
        let t = g.tensor("output.weight").unwrap();
        assert_eq!(t.dims, vec![8, 4]);
        assert_eq!(t.ggml_type, 8);
        assert_eq!(t.offset, 1024);
        assert_eq!(g.alignment, 32);
        assert_eq!(g.data_start % 32, 0);
        assert!(g.data_start >= bytes.len() as u64);
        assert!(g.data_start < bytes.len() as u64 + 32);
    }

    #[test]
    fn custom_alignment_is_honoured() {
        let bytes = Builder::new().kv_u32("general.alignment", 64).build();
        let g = Gguf::parse(&bytes[..]).unwrap();
        assert_eq!(g.alignment, 64);
        assert_eq!(g.data_start % 64, 0);
    }

    #[test]
    fn rejects_bad_magic_and_truncation() {
        assert!(matches!(
            Gguf::parse(&b"NOPE\0\0\0\0"[..]),
            Err(Error::Format(_))
        ));
        let mut bytes = Builder::new().kv_string("k", "value").build();
        bytes.truncate(bytes.len() - 3);
        assert!(Gguf::parse(&bytes[..]).is_err());
    }

    #[test]
    fn refuses_absurd_lengths_without_allocating() {
        // A string whose declared length is 2^60.
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&(1u64 << 60).to_le_bytes());
        assert!(matches!(Gguf::parse(&bytes[..]), Err(Error::Format(_))));
    }

    #[test]
    fn refuses_versions_other_than_3() {
        for v in [1, 2, 4] {
            let bytes = Builder::new().kv_u32("k", 1).build_version(v);
            assert!(
                matches!(Gguf::parse(&bytes[..]), Err(Error::Format(_))),
                "v{v}"
            );
        }
    }

    #[test]
    fn nested_arrays_are_skipped_recursively() {
        // The C accepts array nesting through depth 8 (nine levels).
        let bytes = Builder::new()
            .kv_nested_u16s("nested", 9, &[1, 2, 3])
            .kv_u32("after", 7)
            .build();
        let g = Gguf::parse(&bytes[..]).unwrap();
        assert_eq!(g.u32("after"), Some(7));
        let bytes = Builder::new()
            .kv_nested_u16s("nested", 2, &[])
            .kv_u32("after", 9)
            .build();
        assert_eq!(Gguf::parse(&bytes[..]).unwrap().u32("after"), Some(9));
    }

    #[test]
    fn nesting_beyond_depth_8_is_refused() {
        let bytes = Builder::new().kv_nested_u16s("nested", 10, &[1]).build();
        assert!(matches!(Gguf::parse(&bytes[..]), Err(Error::Format(_))));
    }

    #[test]
    fn open_all_merges_multi_shard_splits() {
        let dir = std::env::temp_dir().join(format!("qwen4_split_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p1 = dir.join("m-00001-of-00003.gguf");
        let p2 = dir.join("m-00002-of-00003.gguf");
        let p3 = dir.join("m-00003-of-00003.gguf");
        let b1 = Builder::new()
            .kv_string("general.architecture", "qwen4exp")
            .kv_u16("split.no", 0)
            .kv_u16("split.count", 3)
            .build();
        let b2 = Builder::new()
            .kv_u16("split.no", 1)
            .kv_u16("split.count", 3)
            .tensor("a.weight", &[32, 4], 8, 0)
            .build();
        let b3 = Builder::new()
            .kv_u16("split.no", 2)
            .kv_u16("split.count", 3)
            .tensor("b.weight", &[32, 2], 12, 64)
            .build();
        std::fs::write(&p1, &b1).unwrap();
        std::fs::write(&p2, &b2).unwrap();
        std::fs::write(&p3, &b3).unwrap();

        // Opening from shard 1 or shard 2 both merge all 3 shards in order.
        for start in [&p1, &p2] {
            let (g, paths) = Gguf::open_all(start).unwrap();
            assert_eq!(paths, vec![p1.clone(), p2.clone(), p3.clone()]);
            assert_eq!(g.str("general.architecture"), Some("qwen4exp"));
            let a = g.tensor("a.weight").unwrap();
            let b = g.tensor("b.weight").unwrap();
            assert_eq!(a.shard, 1);
            assert_eq!(b.shard, 2);
            assert_eq!(g.tensor_abs_offset(a), g.shard_starts[1]);
            assert_eq!(g.tensor_abs_offset(b), g.shard_starts[2] + 64);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_all_merges_plank_managed_shard_layout() {
        let dir =
            std::env::temp_dir().join(format!("qwen4_managed_split_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p1 = dir.join("qwen4fast.gguf");
        let p2 = dir.join("qwen4fast.main-2.gguf");
        let p3 = dir.join("qwen4fast.main-3.gguf");
        let b1 = Builder::new()
            .kv_string("general.architecture", "qwen4exp")
            .kv_u16("split.no", 0)
            .kv_u16("split.count", 3)
            .build();
        let b2 = Builder::new()
            .kv_u16("split.no", 1)
            .kv_u16("split.count", 3)
            .tensor("a.weight", &[32, 4], 8, 0)
            .build();
        let b3 = Builder::new()
            .kv_u16("split.no", 2)
            .kv_u16("split.count", 3)
            .tensor("b.weight", &[32, 2], 12, 64)
            .build();
        std::fs::write(&p1, &b1).unwrap();
        std::fs::write(&p2, &b2).unwrap();
        std::fs::write(&p3, &b3).unwrap();

        let (g, paths) = Gguf::open_all(&p1).unwrap();
        assert_eq!(paths, vec![p1, p2, p3]);
        assert_eq!(g.tensor("a.weight").unwrap().shard, 1);
        assert_eq!(g.tensor("b.weight").unwrap().shard, 2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
