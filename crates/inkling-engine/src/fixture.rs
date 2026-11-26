//! Activations dumped from llama.cpp, read back for comparison.

use std::collections::BTreeMap;
use std::path::Path;

use crate::{Result, err};

/// One dumped activation.
///
/// `kq_b-0` is laid out `[kv_cells_padded=256, tokens=16, heads=24]` (`ne0`
/// first), but only the first 16 kv entries of each row are live: the other
/// 240 are padding holding a single constant per (token, head), so consumers
/// must slice the first 16 kv entries before comparing.
#[derive(Debug, Clone)]
pub struct FixtureTensor {
    /// `ne0` first, as ggml reports it.
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Fixtures {
    pub tokens: Vec<i32>,
    pub llama_cpp_commit: String,
    tensors: BTreeMap<String, FixtureTensor>,
}

impl Fixtures {
    /// Loads `manifest.json` and the blobs it names from `dir`.
    ///
    /// # Errors
    /// A missing or malformed manifest, a missing blob, or a blob whose size
    /// does not match its dims.
    pub fn load(dir: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(dir.join("manifest.json"))
            .map_err(|e| err(format!("{}: {e}", dir.join("manifest.json").display())))?;
        let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| err(e.to_string()))?;
        let tokens = v["tokens"]
            .as_array()
            .ok_or_else(|| err("manifest has no tokens"))?
            .iter()
            .map(|t| {
                t.as_i64()
                    .and_then(|t| i32::try_from(t).ok())
                    .ok_or_else(|| err("a token is not an integer"))
            })
            .collect::<Result<Vec<_>>>()?;
        let commit = v["llama_cpp_commit"]
            .as_str()
            .ok_or_else(|| err("manifest has no llama_cpp_commit"))?
            .to_string();
        let mut tensors = BTreeMap::new();
        for (name, e) in v["tensors"]
            .as_object()
            .ok_or_else(|| err("manifest has no tensors"))?
        {
            let file = e["file"]
                .as_str()
                .ok_or_else(|| err(format!("{name} has no file")))?;
            let dims: Vec<usize> = e["dims"]
                .as_array()
                .ok_or_else(|| err(format!("{name} has no dims")))?
                .iter()
                .map(|d| {
                    d.as_u64()
                        .and_then(|d| usize::try_from(d).ok())
                        .ok_or_else(|| err("a dim is not an integer"))
                })
                .collect::<Result<_>>()?;
            if file.contains(['/', '\\']) || file.contains("..") {
                return Err(err(format!(
                    "{name}: file {file:?} is not a plain file name"
                )));
            }
            let bytes = std::fs::read(dir.join(file)).map_err(|e| err(format!("{file}: {e}")))?;
            let want = dims
                .iter()
                .try_fold(4usize, |acc, d| acc.checked_mul(*d))
                .ok_or_else(|| err(format!("{name}: dims {dims:?} overflow")))?;
            if bytes.len() != want {
                return Err(err(format!(
                    "{name}: {file} holds {} bytes, dims {dims:?} want {want}",
                    bytes.len()
                )));
            }
            let data = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            tensors.insert(name.clone(), FixtureTensor { dims, data });
        }
        Ok(Self {
            tokens,
            llama_cpp_commit: commit,
            tensors,
        })
    }

    /// A tensor by llama.cpp name, for example `Qcur-0`.
    ///
    /// # Errors
    /// The manifest has no such tensor.
    pub fn tensor(&self, name: &str) -> Result<&FixtureTensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| err(format!("fixtures have no tensor {name}")))
    }
}

/// `||a - b|| / ||b||`, the relative RMS error used by every comparison.
/// Slices of different lengths compare as infinitely far apart, so any
/// threshold rejects them.
#[must_use]
pub fn rel_rms(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    let num: f64 = a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum();
    let den: f64 = b.iter().map(|y| f64::from(*y).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}

/// One greedy step of the generate oracle: the 32 best `(id, logit)` pairs,
/// best first, and the top-1 minus top-2 margin.
#[derive(Debug, Clone, PartialEq)]
pub struct GenStep {
    pub top: Vec<(usize, f32)>,
    pub margin: f32,
}

/// `generate.json`: llama.cpp's 64 greedy tokens after the prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct Generated {
    pub llama_cpp_commit: String,
    pub prompt_tokens: Vec<i32>,
    pub generated: Vec<i32>,
    pub steps: Vec<GenStep>,
}

impl Generated {
    /// # Errors
    /// A missing or malformed file.
    pub fn load(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).map_err(|e| err(format!("{}: {e}", path.display())))?;
        let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| err(e.to_string()))?;
        let ids = |key: &str| -> Result<Vec<i32>> {
            v[key]
                .as_array()
                .ok_or_else(|| err(format!("generate.json has no {key}")))?
                .iter()
                .map(|t| {
                    t.as_i64()
                        .and_then(|t| i32::try_from(t).ok())
                        .ok_or_else(|| err(format!("{key} holds a non-integer")))
                })
                .collect()
        };
        let steps = v["steps"]
            .as_array()
            .ok_or_else(|| err("generate.json has no steps"))?
            .iter()
            .map(|s| {
                let top = s["top"]
                    .as_array()
                    .ok_or_else(|| err("a step has no top"))?
                    .iter()
                    .map(|p| {
                        let id = p[0].as_u64().and_then(|x| usize::try_from(x).ok());
                        #[expect(clippy::cast_possible_truncation, reason = "the logits were f32")]
                        let lg = p[1].as_f64().map(|x| x as f32);
                        id.zip(lg)
                            .ok_or_else(|| err("a top entry is not [id, logit]"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                #[expect(clippy::cast_possible_truncation, reason = "the margin was f32")]
                let margin = s["margin"]
                    .as_f64()
                    .ok_or_else(|| err("a step has no margin"))?
                    as f32;
                Ok(GenStep { top, margin })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            llama_cpp_commit: v["llama_cpp_commit"]
                .as_str()
                .ok_or_else(|| err("generate.json has no llama_cpp_commit"))?
                .to_string(),
            prompt_tokens: ids("prompt_tokens")?,
            generated: ids("generated")?,
            steps,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rel_rms_of_identical_is_zero_and_of_scaled_is_the_scale_minus_one() {
        let b = [1.0f32, -2.0, 3.0];
        assert_eq!(rel_rms(&b, &b), 0.0);
        let a: Vec<f32> = b.iter().map(|x| x * 1.1).collect();
        assert!((rel_rms(&a, &b) - 0.1).abs() < 1e-6);
    }

    struct TempDir(std::path::PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let p =
                std::env::temp_dir().join(format!("inkling-fixture-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn manifest(dir: &TempDir, body: &str) {
        std::fs::write(dir.0.join("manifest.json"), body).unwrap();
    }

    #[test]
    fn loads_a_manifest_and_checks_blob_sizes() {
        let dir = TempDir::new("ok");
        std::fs::write(dir.0.join("a.f32"), [0u8, 0, 128, 63, 0, 0, 0, 64]).unwrap();
        manifest(
            &dir,
            r#"{"llama_cpp_commit":"abc","tokens":[1,2],"tensors":{"a":{"file":"a.f32","dims":[2],"note":"ignored"}}}"#,
        );
        let f = Fixtures::load(&dir.0).unwrap();
        assert_eq!(f.tokens, vec![1, 2]);
        assert_eq!(f.tensor("a").unwrap().data, vec![1.0, 2.0]);
        assert!(f.tensor("b").is_err());
        manifest(
            &dir,
            r#"{"llama_cpp_commit":"abc","tokens":[],"tensors":{"a":{"file":"a.f32","dims":[3]}}}"#,
        );
        assert!(Fixtures::load(&dir.0).unwrap_err().0.contains("want 12"));
    }

    #[test]
    fn a_missing_blob_is_an_error() {
        let dir = TempDir::new("missing");
        manifest(
            &dir,
            r#"{"llama_cpp_commit":"abc","tokens":[],"tensors":{"a":{"file":"gone.f32","dims":[1]}}}"#,
        );
        assert!(Fixtures::load(&dir.0).unwrap_err().0.contains("gone.f32"));
    }

    #[test]
    fn malformed_manifests_are_errors() {
        let dir = TempDir::new("bad");
        manifest(&dir, "{not json");
        assert!(Fixtures::load(&dir.0).is_err());
        manifest(&dir, r#"{"llama_cpp_commit":"abc","tensors":{}}"#);
        assert!(Fixtures::load(&dir.0).unwrap_err().0.contains("tokens"));
        manifest(
            &dir,
            r#"{"llama_cpp_commit":"abc","tokens":[1],"tensors":{"a":{"dims":[1]}}}"#,
        );
        assert!(Fixtures::load(&dir.0).unwrap_err().0.contains("no file"));
    }

    #[test]
    fn an_out_of_range_token_is_an_error() {
        let dir = TempDir::new("token");
        manifest(
            &dir,
            r#"{"llama_cpp_commit":"abc","tokens":[4294967296],"tensors":{}}"#,
        );
        assert!(Fixtures::load(&dir.0).unwrap_err().0.contains("token"));
    }

    #[test]
    fn file_names_with_separators_or_dots_and_overflowing_dims_are_errors() {
        let dir = TempDir::new("paths");
        for file in ["../x.f32", "sub/x.f32", "a..b.f32"] {
            manifest(
                &dir,
                &format!(
                    r#"{{"llama_cpp_commit":"abc","tokens":[],"tensors":{{"a":{{"file":"{file}","dims":[1]}}}}}}"#
                ),
            );
            assert!(
                Fixtures::load(&dir.0)
                    .unwrap_err()
                    .0
                    .contains("plain file name"),
                "{file}"
            );
        }
        std::fs::write(dir.0.join("a.f32"), [0u8; 4]).unwrap();
        manifest(
            &dir,
            r#"{"llama_cpp_commit":"abc","tokens":[],"tensors":{"a":{"file":"a.f32","dims":[18446744073709551615,2]}}}"#,
        );
        assert!(Fixtures::load(&dir.0).unwrap_err().0.contains("overflow"));
    }

    #[test]
    fn rel_rms_of_mismatched_lengths_is_infinite() {
        assert_eq!(rel_rms(&[1.0], &[1.0, 2.0]), f64::INFINITY);
    }
}
