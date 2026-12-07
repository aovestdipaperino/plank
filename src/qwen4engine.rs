// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Qwen4-35B-A3B (`general.architecture = "qwen4exp"`) behind [`NativeEngine`],
//! over `crates/ds4-engine`'s `qwen4` module.
//!
//! Runs on Metal on macOS (`MetalStepper`, with Metal 4 NAX tensor ops enabled
//! automatically on M5+ via `TensorApi::Auto`) and on the CPU elsewhere
//! (`CpuStepper`). Set `PLANK_QWEN4_CPU=1` to force the CPU backend anywhere,
//! `PLANK_QWEN4_EXACT=0` to disable `kv_truncates_exactly`, and
//! `DS4_QWEN4_YARN_FACTOR=<f>` (`> 1.0`) to extend the context past 262,144.
//!
//! [`NativeEngine`]: crate::nativeengine::NativeEngine

use std::path::Path;
use std::sync::Arc;

use ds4_engine::gguf::Gguf;
#[cfg(target_os = "macos")]
use ds4_engine::metal::qwen4::{
    graph::{DEFAULT_PREFILL_CHUNK, Graph},
    stepper::MetalStepper,
    weights::Weights,
};
#[cfg(target_os = "macos")]
use ds4_engine::metal::{Context, ContextOptions, TensorApi};
use ds4_engine::qwen4::{
    Config,
    model::Model,
    pool::Pool,
    session::{CpuStepper, Session, SessionConfig},
    state::KvF16,
};
use gemma_engine::Device;

use crate::engine::{EngineError, kv_debug};
use crate::nativeengine::NativeSession;

/// Display name reported by `Engine::model_name` (`ToolSyntax::for_model_name`
/// maps names starting with `"Qwen4"` to `ToolSyntax::Qwen` and `.qwn.kv`).
pub const MODEL_NAME: &str = "Qwen4 35B A3B";

/// Native context cap without `YaRN` (spec: `rope_orig_ctx` = 262,144).
pub const NATIVE_CTX_CAP: usize = 262_144;

/// Bytes of KV per token across the 10 full-attention layers (26,240).
pub const KV_BYTES_PER_TOKEN: usize = KvF16::BYTES_PER_POS * 10;

/// Fixed recurrent state bytes (30 GDN layers + conv + PLE, ~63.1 MiB,
/// rounded to 64 MiB).
pub const RECURRENT_BYTES: u64 = 64 * 1024 * 1024;

/// Default prefill chunk size on the CPU backend.
const CPU_PREFILL_CHUNK: usize = 2048;

pub(crate) fn qwen_err(e: &ds4_engine::Error) -> EngineError {
    EngineError::new(format!("qwen4: {e}"))
}

/// Whether `PLANK_QWEN4_CPU=1` forces the CPU backend.
#[must_use]
pub fn cpu_forced() -> bool {
    std::env::var("PLANK_QWEN4_CPU").is_ok_and(|v| v.trim() == "1")
}

/// Static `YaRN` factor from `DS4_QWEN4_YARN_FACTOR` when finite and `> 1.0`.
#[must_use]
pub fn yarn_factor_from_env() -> Option<f64> {
    let raw = std::env::var("DS4_QWEN4_YARN_FACTOR").ok()?;
    let v = raw.trim().parse::<f64>().ok()?;
    (v.is_finite() && v > 1.0).then_some(v)
}

/// Effective context length for a Qwen4 checkpoint: capped at 262,144 without
/// `YaRN`, scaled by `yarn_factor` (up to `native_ctx`) when `> 1.0`.
#[must_use]
pub fn effective_context_length(native_ctx: u32, yarn_factor: Option<f64>) -> usize {
    let native = native_ctx as usize;
    match yarn_factor {
        Some(f) if f.is_finite() && f > 1.0 => {
            #[expect(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "NATIVE_CTX_CAP is 262144 (exact in f64) and f > 1.0 is finite"
            )]
            let scaled = (NATIVE_CTX_CAP as f64 * f) as usize;
            scaled.min(native)
        }
        _ => native.min(NATIVE_CTX_CAP),
    }
}

/// Gigabytes (2^30 bytes) with one decimal, for refusal messages.
#[expect(clippy::cast_precision_loss, reason = "display-only byte count in GiB")]
fn gb(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / f64::from(1u32 << 30))
}

/// Refusal message when `resident_bytes` plus minimum KV (8K window) plus
/// recurrent state exceed 80% of physical RAM. Returns `None` when RAM is
/// unknown (`0` or `usize::MAX`) or when the model fits.
#[must_use]
pub fn ram_refusal(ram: usize, resident_bytes: u64) -> Option<String> {
    if ram == 0 || ram == usize::MAX {
        return None;
    }
    let min_kv =
        (KV_BYTES_PER_TOKEN as u64).saturating_mul(crate::enginefit::NATIVE_MIN_CTX as u64);
    let min_need = resident_bytes
        .saturating_add(min_kv)
        .saturating_add(RECURRENT_BYTES);
    let budget = (ram as u64).saturating_mul(crate::download::SSD_STREAMING_RAM_PERCENT) / 100;
    if min_need > budget {
        let needed_ram = min_need
            .saturating_mul(100)
            .div_ceil(crate::download::SSD_STREAMING_RAM_PERCENT);
        Some(format!(
            "Qwen4 needs ~{} GB RAM ({} GB resident weights + minimum KV/state), \
             only {} GB available",
            gb(needed_ram),
            gb(resident_bytes),
            gb(ram as u64),
        ))
    } else {
        None
    }
}

/// Header-only probe: returns `(effective_context_length, KV_BYTES_PER_TOKEN)`.
/// Refuses non-A3B checkpoints (e.g. Flash-Next width 2560) immediately.
///
/// # Errors
/// When the file cannot be opened or fails `qwen4::Config::from_gguf`.
pub fn probe(path: &Path) -> Result<(usize, usize), EngineError> {
    let g = Gguf::open(path).map_err(|e| qwen_err(&e))?;
    let cfg = Config::from_gguf(&g).map_err(|e| qwen_err(&e))?;
    Ok((
        effective_context_length(cfg.native_ctx, yarn_factor_from_env()),
        KV_BYTES_PER_TOKEN,
    ))
}

/// Shared opened Qwen4 model (CPU or Metal).
///
/// M8 steering note: add `steering: Option<Arc<SteeringConfig>>` here and pass
/// into `CpuStepper` / `Graph` when opening a session, and into the snapshot
/// signature so steered and unsteered snapshots never mix.
#[derive(Debug)]
pub struct Qwen4Model {
    model: Arc<Model>,
    backend: Qwen4Backend,
    ctx_cap: usize,
    yarn_factor: Option<f64>,
    prefill_chunk: usize,
}

#[derive(Debug)]
enum Qwen4Backend {
    Cpu {
        pool: Arc<Pool>,
    },
    #[cfg(target_os = "macos")]
    Metal {
        ctx: Arc<Context>,
        weights: Arc<Weights>,
    },
}

impl Qwen4Model {
    /// Opens the Qwen4 GGUF at `path`, validates resident RAM fit before
    /// loading weights, and loads resident tensors onto Metal (on macOS unless
    /// `PLANK_QWEN4_CPU=1` or `device` is CPU) or prepares the CPU worker pool.
    ///
    /// # Errors
    /// When the file is not a valid Qwen4 A3B checkpoint, exceeds RAM budget,
    /// or fails to initialize Metal / load weights.
    pub fn open(path: &Path, device: &Device, cap: usize) -> Result<Arc<Self>, EngineError> {
        let model = Arc::new(Model::open(path).map_err(|e| qwen_err(&e))?);
        let resident_bytes: u64 = model.metal_resident().iter().map(|t| t.byte_len()).sum();
        if let Some(msg) = ram_refusal(crate::nativeengine::physical_memory(), resident_bytes) {
            return Err(EngineError::new(msg));
        }
        let yarn_factor = yarn_factor_from_env();
        let effective = effective_context_length(model.config().native_ctx, yarn_factor);
        let ctx_cap = if cap == 0 {
            effective
        } else {
            cap.min(effective).max(1)
        };

        let use_metal = !cpu_forced() && device.is_metal();
        let (backend, prefill_chunk) = Self::init_backend(&model, ctx_cap, use_metal)?;

        Ok(Arc::new(Self {
            model,
            backend,
            ctx_cap,
            yarn_factor,
            prefill_chunk,
        }))
    }

    #[cfg(target_os = "macos")]
    fn init_backend(
        model: &Arc<Model>,
        ctx_cap: usize,
        use_metal: bool,
    ) -> Result<(Qwen4Backend, usize), EngineError> {
        if use_metal {
            let ctx = Context::with_options(ContextOptions {
                tensor_api: TensorApi::Auto,
            })
            .map_err(|e| qwen_err(&e))?;
            let extra = (ctx_cap as u64)
                .saturating_mul(KV_BYTES_PER_TOKEN as u64)
                .saturating_add(RECURRENT_BYTES);
            let weights = Arc::new(Weights::load(&ctx, model, extra).map_err(|e| qwen_err(&e))?);
            Ok((Qwen4Backend::Metal { ctx, weights }, DEFAULT_PREFILL_CHUNK))
        } else {
            Ok((
                Qwen4Backend::Cpu {
                    pool: Arc::new(Pool::new(0)),
                },
                CPU_PREFILL_CHUNK,
            ))
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn init_backend(
        _model: &Arc<Model>,
        _ctx_cap: usize,
        use_metal: bool,
    ) -> Result<(Qwen4Backend, usize), EngineError> {
        if use_metal {
            return Err(EngineError::new(
                "qwen4: Metal is only supported on macOS; use --cpu or PLANK_QWEN4_CPU=1",
            ));
        }
        Ok((
            Qwen4Backend::Cpu {
                pool: Arc::new(Pool::new(0)),
            },
            CPU_PREFILL_CHUNK,
        ))
    }

    /// Maximum context length this opened model can serve.
    #[must_use]
    pub const fn ctx_cap(&self) -> usize {
        self.ctx_cap
    }

    /// Tokens per prefill forward for this backend.
    #[must_use]
    pub const fn prefill_chunk(&self) -> usize {
        self.prefill_chunk
    }

    /// Opens an empty [`Qwen4Session`] with context capacity `ctx`.
    ///
    /// # Errors
    /// When the session or Metal graph buffers cannot be allocated.
    pub fn session(model: &Arc<Self>, ctx: usize) -> Result<Qwen4Session, EngineError> {
        let ctx = ctx.min(model.ctx_cap).max(1);
        match &model.backend {
            Qwen4Backend::Cpu { pool } => {
                let stepper = CpuStepper::new(
                    Arc::clone(&model.model),
                    Arc::clone(pool),
                    model.yarn_factor,
                    ctx,
                );
                let session =
                    Session::new(stepper, SessionConfig::new(ctx)).map_err(|e| qwen_err(&e))?;
                Ok(Qwen4Session::Cpu(Box::new(session)))
            }
            #[cfg(target_os = "macos")]
            Qwen4Backend::Metal {
                ctx: metal_ctx,
                weights,
            } => {
                let cap_tokens = model.prefill_chunk.min(ctx).max(1);
                let graph = Graph::new_with_yarn(
                    Arc::clone(metal_ctx),
                    Arc::clone(weights),
                    Arc::clone(&model.model),
                    ctx,
                    cap_tokens,
                    model.yarn_factor,
                )
                .map_err(|e| qwen_err(&e))?;
                let stepper = MetalStepper::new(graph);
                let mut scfg = SessionConfig::new(ctx);
                scfg.checkpoint_every = cap_tokens;
                let session = Session::new(stepper, scfg).map_err(|e| qwen_err(&e))?;
                Ok(Qwen4Session::Metal(Box::new(session)))
            }
        }
    }
}

/// Live Qwen4 session behind [`NativeSession`].
#[derive(Debug)]
pub enum Qwen4Session {
    Cpu(Box<Session<CpuStepper>>),
    #[cfg(target_os = "macos")]
    Metal(Box<Session<MetalStepper>>),
}

macro_rules! dispatch_session {
    ($self:expr, $s:ident => $body:expr) => {
        match $self {
            Self::Cpu($s) => $body,
            #[cfg(target_os = "macos")]
            Self::Metal($s) => $body,
        }
    };
}

impl NativeSession for Qwen4Session {
    fn tokens(&self) -> &[u32] {
        dispatch_session!(self, s => s.tokens())
    }

    fn ctx(&self) -> usize {
        dispatch_session!(self, s => s.ctx())
    }

    fn reusable(&self, n: usize) -> usize {
        dispatch_session!(self, s => s.reusable(n))
    }

    fn truncate(&mut self, n: usize) -> usize {
        let res = dispatch_session!(self, s => s.truncate(n));
        match res {
            Ok(len) => len,
            Err(e) => {
                kv_debug(|| format!("qwen4 truncate({n}) failed: {e}"));
                self.tokens().len()
            }
        }
    }

    fn prefill(
        &mut self,
        toks: &[u32],
        interrupt: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        dispatch_session!(self, s => s.prefill(toks, interrupt).map_err(|e| qwen_err(&e)))
    }

    fn step(&mut self, tok: u32) -> Result<Vec<f32>, EngineError> {
        dispatch_session!(self, s => s.step(tok).map_err(|e| qwen_err(&e)))
    }

    fn step_greedy(&mut self, tok: u32) -> Result<Option<u32>, EngineError> {
        dispatch_session!(self, s => s.step_greedy(tok).map(Some).map_err(|e| qwen_err(&e)))
    }

    fn snapshot(&self) -> Result<Vec<u8>, EngineError> {
        dispatch_session!(self, s => s.snapshot_kv().map_err(|e| qwen_err(&e)))
    }

    fn restore(&mut self, bytes: &[u8]) -> Result<(), EngineError> {
        dispatch_session!(self, s => s.restore(bytes).map_err(|e| qwen_err(&e)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn kv_bytes_per_token_is_26240() {
        assert_eq!(KV_BYTES_PER_TOKEN, 26_240);
    }

    #[test]
    fn effective_context_caps_at_262k_without_yarn_and_scales_with_yarn() {
        assert_eq!(effective_context_length(1_048_576, None), 262_144);
        assert_eq!(effective_context_length(131_072, None), 131_072);
        assert_eq!(effective_context_length(1_048_576, Some(1.0)), 262_144);
        assert_eq!(effective_context_length(1_048_576, Some(0.5)), 262_144);
        assert_eq!(effective_context_length(1_048_576, Some(f64::NAN)), 262_144);
        assert_eq!(effective_context_length(1_048_576, Some(2.0)), 524_288);
        assert_eq!(effective_context_length(1_048_576, Some(4.0)), 1_048_576);
        assert_eq!(effective_context_length(1_048_576, Some(8.0)), 1_048_576);
    }

    #[test]
    fn ram_refusal_excludes_ngram_table() {
        // Q4K resident weights: ~20.54 GiB; Q8_0 resident weights: ~35.92 GiB.
        let q4k_resident = 22_054_000_000u64;
        let q8_resident = 38_568_000_000u64;

        assert!(ram_refusal(usize::try_from(32 * GIB).unwrap(), q4k_resident).is_none());
        assert!(ram_refusal(usize::try_from(24 * GIB).unwrap(), q4k_resident).is_some());

        assert!(ram_refusal(usize::try_from(48 * GIB).unwrap(), q8_resident).is_none());
        assert!(ram_refusal(usize::try_from(32 * GIB).unwrap(), q8_resident).is_some());

        // Unknown RAM never refuses.
        assert!(ram_refusal(0, q8_resident).is_none());
        assert!(ram_refusal(usize::MAX, q8_resident).is_none());
    }

    /// Minimal GGUF v3 header builder for model-free `probe` tests.
    struct MiniGguf {
        kv: Vec<u8>,
        count: u64,
    }

    impl MiniGguf {
        fn new() -> Self {
            Self {
                kv: Vec::new(),
                count: 0,
            }
        }

        fn put_str(out: &mut Vec<u8>, s: &str) {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }

        fn kv_string(mut self, k: &str, v: &str) -> Self {
            Self::put_str(&mut self.kv, k);
            self.kv.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
            Self::put_str(&mut self.kv, v);
            self.count += 1;
            self
        }

        fn kv_u32(mut self, k: &str, v: u32) -> Self {
            Self::put_str(&mut self.kv, k);
            self.kv.extend_from_slice(&4u32.to_le_bytes()); // GGUF_TYPE_UINT32
            self.kv.extend_from_slice(&v.to_le_bytes());
            self.count += 1;
            self
        }

        fn kv_f32(mut self, k: &str, v: f32) -> Self {
            Self::put_str(&mut self.kv, k);
            self.kv.extend_from_slice(&6u32.to_le_bytes()); // GGUF_TYPE_FLOAT32
            self.kv.extend_from_slice(&v.to_le_bytes());
            self.count += 1;
            self
        }

        fn kv_i32s(mut self, k: &str, vals: &[i32]) -> Self {
            Self::put_str(&mut self.kv, k);
            self.kv.extend_from_slice(&9u32.to_le_bytes()); // GGUF_TYPE_ARRAY
            self.kv.extend_from_slice(&5u32.to_le_bytes()); // GGUF_TYPE_INT32
            self.kv
                .extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals {
                self.kv.extend_from_slice(&v.to_le_bytes());
            }
            self.count += 1;
            self
        }

        fn kv_u64s(mut self, k: &str, vals: &[u64]) -> Self {
            Self::put_str(&mut self.kv, k);
            self.kv.extend_from_slice(&9u32.to_le_bytes()); // GGUF_TYPE_ARRAY
            self.kv.extend_from_slice(&10u32.to_le_bytes()); // GGUF_TYPE_UINT64
            self.kv
                .extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals {
                self.kv.extend_from_slice(&v.to_le_bytes());
            }
            self.count += 1;
            self
        }

        fn kv_empty_strings(mut self, k: &str, n: usize) -> Self {
            Self::put_str(&mut self.kv, k);
            self.kv.extend_from_slice(&9u32.to_le_bytes()); // GGUF_TYPE_ARRAY
            self.kv.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
            self.kv.extend_from_slice(&(n as u64).to_le_bytes());
            self.kv.resize(self.kv.len() + n * 8, 0);
            self.count += 1;
            self
        }

        fn build(self) -> Vec<u8> {
            let mut out = Vec::with_capacity(24 + self.kv.len() + 32);
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&3u32.to_le_bytes()); // version 3
            out.extend_from_slice(&0u64.to_le_bytes()); // n_tensors
            out.extend_from_slice(&self.count.to_le_bytes());
            out.extend_from_slice(&self.kv);
            let pad = (32 - (out.len() % 32)) % 32;
            out.resize(out.len() + pad, 0);
            out
        }
    }

    fn qwen4_header_bytes(n_embd: u32) -> Vec<u8> {
        const OFFSETS: [u64; 16] = [
            0,
            10_000_019,
            20_000_098,
            30_000_201,
            40_000_322,
            50_000_461,
            60_000_602,
            70_000_771,
            80_000_960,
            90_001_183,
            100_001_412,
            110_001_659,
            120_001_912,
            130_002_173,
            140_002_444,
            150_002_747,
        ];
        const VOCAB: [u64; 16] = [
            10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
            10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
            10_000_303, 10_000_339,
        ];
        const MULTIPLIERS: [u64; 3] = [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071];
        let ratios: Vec<i32> = (0..41)
            .map(|il| if il == 40 || (il + 1) % 4 == 0 { 4 } else { 0 })
            .collect();
        let u32s: [(&str, u32); 30] = [
            ("embedding_length", n_embd),
            ("nextn_predict_layers", 1),
            ("block_count", 41),
            ("attention.head_count", 16),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 256),
            ("attention.value_length", 256),
            ("rope.dimension_count", 64),
            ("context_length", 1_048_576),
            ("expert_count", 256),
            ("expert_used_count", 8),
            ("expert_feed_forward_length", 512),
            ("expert_shared_feed_forward_length", 512),
            ("ssm.conv_kernel", 4),
            ("ssm.state_size", 128),
            ("ssm.group_count", 16),
            ("ssm.time_step_rank", 32),
            ("ssm.inner_size", 4096),
            ("full_attention_interval", 4),
            ("hyper_connection.count", 4),
            ("hyper_connection.low_rank", 256),
            ("attention.indexer.head_count", 4),
            ("attention.indexer.key_length", 128),
            ("attention.indexer.top_k", 2048),
            ("ple.ngram_size", 3),
            ("ple.heads_per_ngram", 8),
            ("ple.conv_kernel", 4),
            ("ple.eos_token_id", 248_044),
            ("embedding_length_per_layer_input", 128),
            ("ple.row_dimension", 128),
        ];
        let mut b = MiniGguf::new().kv_string("general.architecture", "qwen4exp");
        for (k, v) in u32s {
            b = b.kv_u32(&format!("qwen4exp.{k}"), v);
        }
        b.kv_f32("qwen4exp.rope.freq_base", 1.0e7)
            .kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1.0e-6)
            .kv_i32s("qwen4exp.attention.compress_ratios", &ratios)
            .kv_i32s("qwen4exp.ple.layers", &[1])
            .kv_u64s("qwen4exp.ple.layer_multipliers", &MULTIPLIERS)
            .kv_u64s("qwen4exp.ple.head_offsets", &OFFSETS)
            .kv_u64s("qwen4exp.ple.head_vocab_sizes", &VOCAB)
            .kv_empty_strings("tokenizer.ggml.tokens", 248_320)
            .build()
    }

    #[test]
    fn probe_refuses_flash_next_and_reports_262k_26240() {
        let dir = std::env::temp_dir().join(format!("plank-qwen4-probe-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let good = dir.join("a3b.gguf");
        let flash = dir.join("flash.gguf");
        std::fs::write(&good, qwen4_header_bytes(2048)).unwrap();
        std::fs::write(&flash, qwen4_header_bytes(2560)).unwrap();

        let (ctx, kv) = probe(&good).unwrap();
        assert_eq!(ctx, 262_144);
        assert_eq!(kv, 26_240);

        let err = probe(&flash).unwrap_err().to_string();
        assert!(
            err.contains("Flash-Next") || err.contains("2560"),
            "unexpected refusal: {err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
