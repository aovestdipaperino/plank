//! The library API B3 wraps: open a model file once, then run sessions on
//! Metal. Every function returns `Result`; bad tokens, a context beyond the
//! cache and short or corrupt files are errors, never panics.
//!
//! # Memory
//!
//! One live session per model is assumed. Each [`InklingModel::session`]
//! builds its own [`MetalBackend`]: the decode graph binds the mapped file
//! without copying, but the candle prefill uploads the dense weights per
//! session (about 0.7 GB for the mainline `Q8_0` file, 1.3 GB for the
//! unsloth file), and the K/V cache of every slot is allocated up front for
//! the whole context asked for: [`kv_bytes`] per position, 393,216 bytes
//! (f32, 48 slots, 8 KV heads of 128) on Inkling-2-Mini, so 50 MB for 128
//! positions, 3.2 GB for 8192 and 412 GB for the trained 1,048,576. Size
//! `ctx` deliberately: a context the device cannot hold is refused before
//! anything is allocated, and the cache never grows (a sequence that
//! reaches `ctx` gets an error). Conv checkpoints add 3.8 MB per 64
//! positions on the host.
//!
//! The cache's element type follows the environment: with
//! `INKLING_KV_F16=1` (read once per process, when the first session is
//! built) every session keeps K and V in f16, and [`kv_bytes`] and the
//! device-fit check count half the bytes (196,608 per position). The f16
//! cache is optional and not the default: it keeps the greedy tokens on the
//! real files but fails the decode router-pick gates (LAYOUTS.md "Optional
//! f16 K/V cache").
//!
//! # Verification
//!
//! `Session::verify` runs up to `VERIFY_MAX` tokens in one batched pass (the
//! block graph) and commits them; the scratch for a block of 8 is allocated
//! with the session (about `8 x` the one-token scratch plus the grouped-MoE
//! lists). No measured figure of that scratch is recorded; the K/V figures
//! above are exact (`kv_bytes`).

use std::path::Path;

use flint_engine::file::GgufFile;

pub use crate::metalbackend::{KvBytes, kv_bytes};
pub use crate::session::VERIFY_MAX;

use crate::config::InklingConfig;
use crate::metalbackend::MetalBackend;
use crate::quant::tensor_len;
use crate::session::Session;
use crate::weights::Weights;
use crate::{Result, err};

/// An opened, validated Inkling-2-Mini GGUF (either layout).
#[derive(Debug)]
pub struct InklingModel {
    file: GgufFile,
    weights: Weights,
}

/// Refuses a file whose tensors do not all lie inside it.
///
/// # Errors
/// The first tensor that ends past the file, or whose size does not compute.
pub fn check_bounds(file: &GgufFile) -> Result<()> {
    let len = file.mapped_file().bytes().len() as u64;
    for t in file.header.tensors.values() {
        let n = t
            .elements()
            .ok_or_else(|| err(format!("tensor {} is too large", t.name)))?;
        let bytes =
            tensor_len(t.ggml_type, n).map_err(|e| err(format!("tensor {}: {e}", t.name)))?;
        let end = t
            .offset
            .checked_add(bytes)
            .ok_or_else(|| err(format!("tensor {} overflows", t.name)))?;
        if end > len {
            return Err(err(format!(
                "tensor {} ends at byte {end}, outside the file of {len} bytes",
                t.name
            )));
        }
    }
    Ok(())
}

impl InklingModel {
    /// Maps and validates `path`.
    ///
    /// # Errors
    /// An unreadable file, another architecture, a missing or misshapen
    /// tensor, or a tensor past the end of the file.
    pub fn open(path: &Path) -> Result<Self> {
        let file = GgufFile::open(path).map_err(|e| err(format!("{}: {e}", path.display())))?;
        let weights = Weights::new(file.header.clone())?;
        check_bounds(&file)?;
        Ok(Self { file, weights })
    }

    #[must_use]
    pub fn config(&self) -> &InklingConfig {
        &self.weights.cfg
    }

    /// The K/V cache a session of `ctx` positions would allocate, of this
    /// process's cache type (f32, or f16 with `INKLING_KV_F16=1`).
    ///
    /// # Errors
    /// A size that overflows.
    pub fn kv_bytes(&self, ctx: usize) -> Result<KvBytes> {
        kv_bytes(&self.weights.cfg, ctx)
    }

    /// A new sequence of at most `ctx` positions on the first Metal device,
    /// its K/V cache f32, or f16 with `INKLING_KV_F16=1` (read once per
    /// process). See the module docs for what it costs.
    ///
    /// # Errors
    /// No Metal device, `ctx` zero or above the trained context, a K/V
    /// cache larger than the device holds, or a device failure.
    pub fn session(&self, ctx: usize) -> Result<Session<MetalBackend<'_>>> {
        Session::new(MetalBackend::new(&self.file, &self.weights.cfg, ctx)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testmodel::{gguf_bytes, synth_model, tiny_model_cfg};

    fn write_tmp(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("inkling-api-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("model.gguf");
        std::fs::write(&p, bytes).unwrap();
        p
    }

    #[test]
    fn open_reads_a_valid_file_and_names_what_is_wrong_with_others() {
        let c = tiny_model_cfg();
        let bytes = gguf_bytes(&c, &synth_model(&c));
        let m = InklingModel::open(&write_tmp("ok", &bytes)).unwrap();
        assert_eq!(m.config(), &c);
        let e = InklingModel::open(Path::new("/nonexistent/inkling.gguf")).unwrap_err();
        assert!(e.0.contains("inkling.gguf"), "{e}");
        let short = &bytes[..bytes.len() - 64];
        let e = InklingModel::open(&write_tmp("short", short)).unwrap_err();
        // check_bounds names the first tensor past the end (GgufFile::open
        // and Weights::new both accept the short file)
        assert!(
            e.0.contains("ends at byte") && e.0.contains("outside the file of"),
            "{e}"
        );
        let e = InklingModel::open(&write_tmp("garbage", b"GGUF not really")).unwrap_err();
        assert!(!e.0.is_empty());
    }

    /// Prints the Metal device the test runs on, or `SKIPPED` and `false`.
    fn metal() -> bool {
        use objc2_metal::MTLDevice;
        if let Ok(candle_core::Device::Metal(d)) = candle_core::Device::new_metal(0) {
            let raw: &objc2::runtime::ProtocolObject<dyn MTLDevice> = d.device().as_ref();
            println!("running on Metal device {}", raw.name());
            true
        } else {
            eprintln!("SKIPPED: no Metal device");
            false
        }
    }

    #[test]
    fn sessions_refuse_impossible_contexts_and_bad_tokens() {
        if !metal() {
            return;
        }
        let c = tiny_model_cfg();
        let m = InklingModel::open(&write_tmp("sess", &gguf_bytes(&c, &synth_model(&c)))).unwrap();
        assert!(m.session(0).is_err());
        assert!(m.session(c.context_length + 1).is_err());
        let mut s = m.session(8).unwrap();
        assert!(
            s.prefill(&[i32::try_from(c.vocab_padded).unwrap()])
                .is_err()
        );
        assert!(s.prefill(&[-1]).is_err());
        assert!(s.prefill(&[0; 9]).is_err());
        s.prefill(&[1, 2, 3]).unwrap();
        assert_eq!(s.pos(), 3);
        assert!(s.truncate(4).is_err());
        s.truncate(1).unwrap();
        assert_eq!(s.logits().map(<[f32]>::len), Some(c.vocab));
    }
}
