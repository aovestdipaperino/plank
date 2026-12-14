// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Shared helpers of the Qwen4 M2 parity tests: fixture access, the seeded
//! generator the oracle harness (`~/.plank/oracle/qwen4/harness.c`) uses,
//! FNV-1a hashes and the two-class comparison of the numeric policy. A
//! subdirectory module, so cargo does not build it as a test of its own; each
//! parity test declares `mod qwen4_common;`. The `#[test]`s at the bottom use
//! every helper, so no binary that includes the module sees dead code.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use qwen4_engine::qwen4::model::Model;
use serde_json::Value;

fn model_path(var: &str, file: &str) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os(var) {
        let p = PathBuf::from(p);
        return p.exists().then_some(p);
    }
    let home = std::env::var_os("HOME")?;
    let p = PathBuf::from(home).join(".plank/models/qwen4").join(file);
    p.exists().then_some(p)
}

/// `QWEN4_GGUF`, else the default Q4K path, if the file exists.
pub fn q4k_path() -> Option<PathBuf> {
    model_path("QWEN4_GGUF", "Qwen4-35B-A3B-qwen4exp-Q4K.gguf")
}

/// `QWEN4_Q8_GGUF`, else the default `Q8_0` path, if the file exists.
pub fn q8_path() -> Option<PathBuf> {
    model_path("QWEN4_Q8_GGUF", "Qwen4-35B-A3B-qwen4exp-Q8_0.gguf")
}

/// One open `Model` per path per test binary, shared by its tests.
///
/// # Panics
/// If the model cannot be opened.
pub fn shared_model(path: &Path) -> &'static Model {
    static MODELS: OnceLock<Mutex<HashMap<PathBuf, &'static Model>>> = OnceLock::new();
    let mut map = MODELS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .expect("model map");
    map.entry(path.to_path_buf()).or_insert_with(|| {
        let m = Model::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        Box::leak(Box::new(m))
    })
}

/// `tests/fixtures/qwen4/<name>`, parsed.
pub fn fixture(name: &str) -> Value {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/qwen4")
        .join(name);
    let s = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    serde_json::from_str(&s).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// An array of u32 bit patterns as f32 values.
pub fn bits(v: &Value) -> Vec<f32> {
    v.as_array()
        .expect("bits array")
        .iter()
        .map(|b| f32::from_bits(u32::try_from(b.as_u64().expect("u32 bits")).expect("u32")))
        .collect()
}

/// FNV-1a 64 over the little-endian bytes of `values`.
pub fn fnv1a64(values: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in values {
        for b in v.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// The harness's xorshift generator.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    /// A zero seed is replaced, as in the reference.
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// `(float)(next() >> 40) / 8388608.0f - 1.0f`, exact, in [-1, 1).
    #[expect(
        clippy::cast_precision_loss,
        reason = "a 24-bit integer converts to f32 exactly"
    )]
    pub fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 8_388_608.0 - 1.0
    }

    /// `n` values `uniform() * scale`, in index order.
    pub fn fill(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.uniform() * scale).collect()
    }
}

/// `seeded(seed, n, scale)` of the harness.
pub fn seeded(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    Rng::new(seed).fill(n, scale)
}

/// The numeric policy's two classes.
#[derive(Debug, Clone, Copy)]
pub enum Class {
    /// Pure IEEE: bit-identical everywhere.
    Exact,
    /// libm-dependent: bit-identical on macOS, else within 1e-6 relative.
    Libm,
}

/// Outcome of one comparison.
#[derive(Debug)]
pub struct Report {
    pub n: usize,
    pub identical: usize,
    pub worst: f32,
    pub worst_at: usize,
}

impl Report {
    /// The bit-identical fraction, for printing.
    #[expect(clippy::cast_precision_loss, reason = "a printed ratio")]
    pub fn fraction(&self) -> f64 {
        if self.n == 0 {
            1.0
        } else {
            self.identical as f64 / self.n as f64
        }
    }
}

fn libm_ok(r: f32, c: f32) -> bool {
    if cfg!(target_os = "macos") {
        r.to_bits() == c.to_bits()
    } else {
        r.to_bits() == c.to_bits() || (r - c).abs() <= 1e-6 * c.abs().max(1e-3)
    }
}

/// `Exact`: every value bit-identical. `Libm`: bit-identical on macOS, else
/// `|r - c| <= 1e-6 * max(|c|, 1e-3)`. Panics with `name` and the first 8
/// differences.
pub fn compare(name: &str, got: &[f32], want: &[f32], class: Class) -> Report {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let mut rep = Report {
        n: got.len(),
        identical: 0,
        worst: 0.0,
        worst_at: 0,
    };
    let mut bad = Vec::new();
    for (i, (&r, &c)) in got.iter().zip(want).enumerate() {
        if r.to_bits() == c.to_bits() {
            rep.identical += 1;
            continue;
        }
        let d = (r - c).abs();
        if d > rep.worst || d.is_nan() {
            rep.worst = d;
            rep.worst_at = i;
        }
        let ok = match class {
            Class::Exact => false,
            Class::Libm => libm_ok(r, c),
        };
        if !ok && bad.len() < 8 {
            bad.push(format!(
                "[{i}] got {r:e} ({:#010x}) want {c:e} ({:#010x})",
                r.to_bits(),
                c.to_bits()
            ));
        }
    }
    assert!(
        bad.is_empty(),
        "{name}: {} of {} differ ({class:?}); first: {}",
        rep.n - rep.identical,
        rep.n,
        bad.join(", ")
    );
    rep
}

#[test]
fn common_rng_reproduces_the_harness_ids() {
    // The last `ple_step` sequence is 64 ids `next() % 248320` from seed 4000.
    let k = fixture("kernels.json");
    let cases = k["ple_step"]["cases"].as_array().expect("cases");
    let want: Vec<u64> = cases[5]["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(|t| t.as_u64().expect("id"))
        .collect();
    let mut r = Rng::new(4000);
    let got: Vec<u64> = (0..64).map(|_| r.next() % 248_320).collect();
    assert_eq!(got, want);
}

#[test]
fn common_helpers() {
    assert_eq!(fnv1a64(&[]), 0xcbf2_9ce4_8422_2325);
    assert_ne!(fnv1a64(&[0.0]), fnv1a64(&[-0.0]));
    let a = seeded(0, 4, 1.0);
    assert_eq!(a, Rng::new(0x9E37_79B9_7F4A_7C15).fill(4, 1.0));
    assert!(a.iter().all(|v| (-1.0..1.0).contains(v)));
    let v = bits(&serde_json::json!([0x3f80_0000u32, 0x8000_0000u32]));
    assert_eq!(v[0], 1.0);
    let rep = compare("self", &v, &v, Class::Exact);
    assert_eq!((rep.n, rep.identical), (2, 2));
    assert!((rep.fraction() - 1.0).abs() < f64::EPSILON);
    let rep = compare("libm", &[1.0], &[1.0], Class::Libm);
    assert_eq!((rep.worst, rep.worst_at), (0.0, 0));
    println!("models: q4k {:?}, q8 {:?}", q4k_path(), q8_path());
}

#[test]
fn common_shared_model_is_opened_once() {
    for path in [q4k_path(), q8_path()].into_iter().flatten() {
        let a = shared_model(&path);
        assert!(std::ptr::eq(a, shared_model(&path)));
        assert_eq!(a.path(), path);
    }
}
