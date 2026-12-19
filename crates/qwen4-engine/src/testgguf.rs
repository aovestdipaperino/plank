// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Builds tiny GGUF byte streams for unit tests, so no model file is needed.

/// Accumulates metadata and tensor entries, then serialises a GGUF v3 header.
#[derive(Default)]
pub(crate) struct Builder {
    kvs: Vec<u8>,
    n_kv: u64,
    tensors: Vec<u8>,
    n_tensors: u64,
}

fn put_str(out: &mut Vec<u8>, s: &[u8]) {
    out.extend_from_slice(&u64::try_from(s.len()).unwrap().to_le_bytes());
    out.extend_from_slice(s);
}

impl Builder {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn key(&mut self, key: &str, ty: u32) {
        put_str(&mut self.kvs, key.as_bytes());
        self.kvs.extend_from_slice(&ty.to_le_bytes());
        self.n_kv += 1;
    }

    pub(crate) fn kv_u16(mut self, key: &str, v: u16) -> Self {
        self.key(key, 2);
        self.kvs.extend_from_slice(&v.to_le_bytes());
        self
    }

    pub(crate) fn kv_u32(mut self, key: &str, v: u32) -> Self {
        self.key(key, 4);
        self.kvs.extend_from_slice(&v.to_le_bytes());
        self
    }

    pub(crate) fn kv_string(mut self, key: &str, v: &str) -> Self {
        self.key(key, 8);
        put_str(&mut self.kvs, v.as_bytes());
        self
    }

    pub(crate) fn kv_strings(mut self, key: &str, vs: &[&str]) -> Self {
        self.key(key, 9);
        self.kvs.extend_from_slice(&8u32.to_le_bytes());
        self.kvs
            .extend_from_slice(&u64::try_from(vs.len()).unwrap().to_le_bytes());
        for v in vs {
            put_str(&mut self.kvs, v.as_bytes());
        }
        self
    }

    pub(crate) fn kv_i32s(mut self, key: &str, vs: &[i32]) -> Self {
        self.key(key, 9);
        self.kvs.extend_from_slice(&5u32.to_le_bytes());
        self.kvs
            .extend_from_slice(&u64::try_from(vs.len()).unwrap().to_le_bytes());
        for v in vs {
            self.kvs.extend_from_slice(&v.to_le_bytes());
        }
        self
    }

    pub(crate) fn kv_f32(mut self, key: &str, v: f32) -> Self {
        self.key(key, 6);
        self.kvs.extend_from_slice(&v.to_le_bytes());
        self
    }

    pub(crate) fn kv_bool(mut self, key: &str, v: bool) -> Self {
        self.key(key, 7);
        self.kvs.push(u8::from(v));
        self
    }

    pub(crate) fn kv_u32s(mut self, key: &str, vs: &[u32]) -> Self {
        self.key(key, 9);
        self.kvs.extend_from_slice(&4u32.to_le_bytes());
        self.kvs
            .extend_from_slice(&u64::try_from(vs.len()).unwrap().to_le_bytes());
        for v in vs {
            self.kvs.extend_from_slice(&v.to_le_bytes());
        }
        self
    }

    pub(crate) fn kv_u64s(mut self, key: &str, vs: &[u64]) -> Self {
        self.key(key, 9);
        self.kvs.extend_from_slice(&10u32.to_le_bytes());
        self.kvs
            .extend_from_slice(&u64::try_from(vs.len()).unwrap().to_le_bytes());
        for v in vs {
            self.kvs.extend_from_slice(&v.to_le_bytes());
        }
        self
    }

    /// An array of u16, which the reader must skip without keeping.
    pub(crate) fn kv_u16s(mut self, key: &str, vs: &[u16]) -> Self {
        self.key(key, 9);
        self.kvs.extend_from_slice(&2u32.to_le_bytes());
        self.kvs
            .extend_from_slice(&u64::try_from(vs.len()).unwrap().to_le_bytes());
        for v in vs {
            self.kvs.extend_from_slice(&v.to_le_bytes());
        }
        self
    }

    /// An array nested `levels` deep (`levels >= 1`): each outer array holds
    /// one inner array, and the innermost holds `vs` as u16.
    pub(crate) fn kv_nested_u16s(mut self, key: &str, levels: usize, vs: &[u16]) -> Self {
        self.key(key, 9);
        for _ in 1..levels {
            self.kvs.extend_from_slice(&9u32.to_le_bytes());
            self.kvs.extend_from_slice(&1u64.to_le_bytes());
        }
        self.kvs.extend_from_slice(&2u32.to_le_bytes());
        self.kvs
            .extend_from_slice(&u64::try_from(vs.len()).unwrap().to_le_bytes());
        for v in vs {
            self.kvs.extend_from_slice(&v.to_le_bytes());
        }
        self
    }

    /// The header with an explicit version number, for refusal tests.
    pub(crate) fn build_version(self, version: u32) -> Vec<u8> {
        let mut out = self.build();
        out[4..8].copy_from_slice(&version.to_le_bytes());
        out
    }

    pub(crate) fn tensor(mut self, name: &str, dims: &[u64], ggml_type: u32, offset: u64) -> Self {
        put_str(&mut self.tensors, name.as_bytes());
        self.tensors
            .extend_from_slice(&u32::try_from(dims.len()).unwrap().to_le_bytes());
        for d in dims {
            self.tensors.extend_from_slice(&d.to_le_bytes());
        }
        self.tensors.extend_from_slice(&ggml_type.to_le_bytes());
        self.tensors.extend_from_slice(&offset.to_le_bytes());
        self.n_tensors += 1;
        self
    }

    /// The header only (no tensor data), with `general.alignment` left to the
    /// default of 32 unless a `kv_u32("general.alignment", ..)` was added.
    pub(crate) fn build(self) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&self.n_tensors.to_le_bytes());
        out.extend_from_slice(&self.n_kv.to_le_bytes());
        out.extend_from_slice(&self.kvs);
        out.extend_from_slice(&self.tensors);
        out
    }
}
