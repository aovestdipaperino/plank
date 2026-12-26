// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Qwen4-35B-A3B (`general.architecture = "qwen4exp"`) behind [`NativeEngine`],
//! over `crates/qwen4-engine`'s `qwen4` module.
//!
//! Runs on Metal on macOS (`MetalStepper`, with Metal 4 NAX tensor ops enabled
//! automatically on M5+ via `TensorApi::Auto`) and on the CPU elsewhere
//! (`CpuStepper`). Set `PLANK_QWEN4_CPU=1` to force the CPU backend anywhere,
//! `PLANK_QWEN4_EXACT=0` to disable `kv_truncates_exactly`, and
//! `DS4_QWEN4_YARN_FACTOR=<f>` (`> 1.0`) to extend the context past 262,144.
//!
//! [`NativeEngine`]: crate::nativeengine::NativeEngine

use std::path::{Path, PathBuf};
use std::sync::Arc;

use gemma_engine::Device;
use gemma_engine::template::{Kind, split_tool_results};
use qwen4_engine::gguf::Gguf;
#[cfg(target_os = "macos")]
use qwen4_engine::metal::qwen4::{
    graph::{DEFAULT_PREFILL_CHUNK, Graph},
    stepper::MetalStepper,
    weights::Weights,
};
#[cfg(target_os = "macos")]
use qwen4_engine::metal::{Context, ContextOptions, TensorApi};
use qwen4_engine::qwen4::{
    Config,
    model::Model,
    pool::Pool,
    session::{CpuStepper, Session, SessionConfig, exact_truncation_from_env},
    state::KvF16,
    steering::SteeringConfig,
};
use qwen4_engine::tokenizer::{ChatFormat, Think, Vocab};
use qwen4_engine::vision::qwen4::Qwen4Vision;

use crate::nativeengine::{NativeFamily, NativeSession};
use engine_api::engine::{EngineError, GenerationOptions, ThinkMode, Utf8Stream, kv_debug};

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

pub(crate) fn qwen_err(e: &qwen4_engine::Error) -> EngineError {
    EngineError::new(format!("qwen4: {e}"))
}

/// Whether `PLANK_QWEN4_CPU=1` forces the CPU backend.
#[must_use]
pub fn cpu_forced() -> bool {
    std::env::var("PLANK_QWEN4_CPU").is_ok_and(|v| v.trim() == "1")
}

/// Chat framing selected by `PLANK_QWEN4_CHAT_FORMAT` (`"template"` ->
/// [`ChatFormat::Template`], anything else or unset -> [`ChatFormat::C`]).
#[must_use]
pub fn chat_format_from_env() -> ChatFormat {
    match std::env::var("PLANK_QWEN4_CHAT_FORMAT") {
        Ok(v) if v.trim().eq_ignore_ascii_case("template") => ChatFormat::Template,
        _ => ChatFormat::C,
    }
}

/// Maps plank's [`ThinkMode`] to `qwen4_engine`'s [`Think`].
#[must_use]
pub const fn think_of(mode: ThinkMode) -> Think {
    match mode {
        ThinkMode::Off => Think::None,
        ThinkMode::Low => Think::Low,
        ThinkMode::Medium => Think::Medium,
        ThinkMode::Max => Think::Max,
        ThinkMode::Level(n) => Think::Level(n),
    }
}

fn sampling_top_k(g: &Gguf) -> Option<usize> {
    g.u32("general.sampling.top_k")
        .or_else(|| {
            g.i32("general.sampling.top_k")
                .and_then(|v| u32::try_from(v).ok())
        })
        .filter(|&k| k > 0)
        .and_then(|k| usize::try_from(k).ok())
}

fn to_u32(ids: &[i32]) -> Vec<u32> {
    ids.iter().map(|&t| u32::try_from(t).unwrap_or(0)).collect()
}

/// Keeps the `k` largest logits (and any tied with the k-th), setting the rest
/// to `-inf`. Greedy picks the maximum anyway, so it is left alone, as is a
/// `k` of 0 or one covering every logit.
pub(crate) fn filter_logits_k(logits: &mut [f32], k: usize, greedy: bool) {
    if greedy || k == 0 || k >= logits.len() {
        return;
    }
    let mut top: Vec<f32> = Vec::with_capacity(k);
    let mut min_pos = 0usize;
    let mut min_val = f32::INFINITY;
    for &l in logits.iter() {
        if l.is_nan() {
            continue;
        }
        if top.len() < k {
            if l < min_val {
                min_val = l;
                min_pos = top.len();
            }
            top.push(l);
        } else if l > min_val {
            top[min_pos] = l;
            min_pos = 0;
            min_val = top[0];
            for (j, &v) in top.iter().enumerate().skip(1) {
                if v < min_val {
                    min_val = v;
                    min_pos = j;
                }
            }
        }
    }
    if top.len() < k {
        return;
    }
    let threshold = min_val;
    for l in logits.iter_mut() {
        if l.total_cmp(&threshold).is_lt() {
            *l = f32::NEG_INFINITY;
        }
    }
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
        (KV_BYTES_PER_TOKEN as u64).saturating_mul(engine_api::native::NATIVE_MIN_CTX as u64);
    let min_need = resident_bytes
        .saturating_add(min_kv)
        .saturating_add(RECURRENT_BYTES);
    let budget = (ram as u64).saturating_mul(engine_api::native::SSD_STREAMING_RAM_PERCENT) / 100;
    if min_need > budget {
        let needed_ram = min_need
            .saturating_mul(100)
            .div_ceil(engine_api::native::SSD_STREAMING_RAM_PERCENT);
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
    let (g, _) = Gguf::open_all(path).map_err(|e| qwen_err(&e))?;
    let cfg = Config::from_gguf(&g).map_err(|e| qwen_err(&e))?;
    Ok((
        effective_context_length(cfg.native_ctx, yarn_factor_from_env()),
        KV_BYTES_PER_TOKEN,
    ))
}

/// Directional steering parameters passed when opening a Qwen4 model.
#[derive(Debug, Clone)]
pub struct SteeringInit {
    /// Raw `[n_trunk, n_embd]` f32 vector file on disk.
    pub file: PathBuf,
    /// Post-mixer attention/GDN steering scale.
    pub attn_scale: f32,
    /// Post-FFN/`MoE` residual steering scale.
    pub ffn_scale: f32,
    /// When `true` (`--dir-steering-from user`), FFN steering is held at `0.0`
    /// during Tier 1-3 warm so prompt checkpoints share keys with unsteered runs.
    pub from_user: bool,
}

#[derive(Debug, Clone)]
struct SteeringSpec {
    config: SteeringConfig,
    from_user: bool,
}

/// Shared opened Qwen4 model (CPU or Metal).
#[derive(Debug)]
pub struct Qwen4Model {
    model: Arc<Model>,
    backend: Qwen4Backend,
    ctx_cap: usize,
    yarn_factor: Option<f64>,
    prefill_chunk: usize,
    steering: Option<SteeringSpec>,
    vision: Option<Arc<Qwen4Vision>>,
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
        Self::open_with_steering(path, device, cap, None)
    }

    /// Like [`Self::open`], loading optional directional steering from `steering`.
    ///
    /// # Errors
    /// As [`Self::open`], plus steering vector validation errors.
    pub fn open_with_steering(
        path: &Path,
        device: &Device,
        cap: usize,
        steering: Option<&SteeringInit>,
    ) -> Result<Arc<Self>, EngineError> {
        Self::open_with_options(path, None, device, cap, steering)
    }

    /// Like [`Self::open_with_steering`], also attaching an optional standalone
    /// MTP sidecar GGUF when the trunk checkpoint has no in-file MTP block.
    ///
    /// # Errors
    /// As [`Self::open_with_steering`], plus MTP sidecar validation errors.
    pub fn open_with_options(
        path: &Path,
        mtp_path: Option<&Path>,
        device: &Device,
        cap: usize,
        steering: Option<&SteeringInit>,
    ) -> Result<Arc<Self>, EngineError> {
        Self::open_with_all_options(path, mtp_path, None, device, cap, steering)
    }

    /// Like [`Self::open_with_options`], also loading an optional Qwen4
    /// `mmproj` vision encoder GGUF (`vision_path`).
    ///
    /// # Errors
    /// As [`Self::open_with_options`], plus vision projector load errors.
    pub fn open_with_all_options(
        path: &Path,
        mtp_path: Option<&Path>,
        vision_path: Option<&Path>,
        device: &Device,
        cap: usize,
        steering: Option<&SteeringInit>,
    ) -> Result<Arc<Self>, EngineError> {
        let model = Arc::new(Model::open_with_mtp(path, mtp_path).map_err(|e| qwen_err(&e))?);
        let resident_bytes: u64 = model.metal_resident().iter().map(|t| t.byte_len()).sum();
        if let Some(msg) = ram_refusal(crate::nativeengine::physical_memory(), resident_bytes) {
            return Err(EngineError::new(msg));
        }
        let steering_spec = match steering {
            Some(init) => {
                let cfg = model.config();
                let sc = SteeringConfig::from_file(
                    &init.file,
                    cfg.n_trunk(),
                    cfg.n_embd,
                    init.attn_scale,
                    init.ffn_scale,
                )
                .map_err(|e| qwen_err(&e))?;
                Some(SteeringSpec {
                    config: sc,
                    from_user: init.from_user,
                })
            }
            None => None,
        };
        let yarn_factor = yarn_factor_from_env();
        let effective = effective_context_length(model.config().native_ctx, yarn_factor);
        let ctx_cap = if cap == 0 {
            effective
        } else {
            cap.min(effective).max(1)
        };

        let use_metal = !cpu_forced() && device.is_metal();
        let (backend, prefill_chunk) = Self::init_backend(&model, ctx_cap, use_metal)?;
        let vision = match vision_path {
            Some(vp) => Some(Arc::new(Qwen4Vision::open(vp).map_err(|e| qwen_err(&e))?)),
            None => None,
        };

        Ok(Arc::new(Self {
            model,
            backend,
            ctx_cap,
            yarn_factor,
            prefill_chunk,
            steering: steering_spec,
            vision,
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
            let kv_per_tok = if model.has_mtp() {
                // 10 trunk attention layers + 1 layer-40 MTP attention cache (2,624 B/tok).
                KV_BYTES_PER_TOKEN + KvF16::BYTES_PER_POS
            } else {
                KV_BYTES_PER_TOKEN
            };
            let recurrent = if model.has_mtp() {
                // Live recurrent state (~63.1 MiB) + O(1) swap-restore snapshot buffers (~63.1 MiB).
                RECURRENT_BYTES.saturating_mul(2)
            } else {
                RECURRENT_BYTES
            };
            let extra = (ctx_cap as u64)
                .saturating_mul(kv_per_tok as u64)
                .saturating_add(recurrent);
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
        let cfg = model.model.config();
        let (n_trunk, n_embd) = (cfg.n_trunk(), cfg.n_embd);
        let initial_sc = model.steering.as_ref().map(|s| s.config.clone());
        let steer_from_user = model.steering.as_ref().is_some_and(|s| s.from_user);
        let steer_loaded = initial_sc.is_some();
        let target_ffn = initial_sc.as_ref().map_or(0.0, SteeringConfig::ffn_scale);

        let inner = match &model.backend {
            Qwen4Backend::Cpu { pool } => {
                let stepper = CpuStepper::new(
                    Arc::clone(&model.model),
                    Arc::clone(pool),
                    model.yarn_factor,
                    ctx,
                )
                .with_steering(initial_sc);
                let session =
                    Session::new(stepper, SessionConfig::new(ctx)).map_err(|e| qwen_err(&e))?;
                Qwen4SessionInner::Cpu(Box::new(session))
            }
            #[cfg(target_os = "macos")]
            Qwen4Backend::Metal {
                ctx: metal_ctx,
                weights,
            } => {
                let cap_tokens = model.prefill_chunk.min(ctx).max(1);
                let mut graph = Graph::new_with_yarn(
                    Arc::clone(metal_ctx),
                    Arc::clone(weights),
                    Arc::clone(&model.model),
                    ctx,
                    cap_tokens,
                    model.yarn_factor,
                )
                .map_err(|e| qwen_err(&e))?;
                if let Some(sc) = &initial_sc {
                    graph.set_steering(Some(sc)).map_err(|e| qwen_err(&e))?;
                }
                let stepper = MetalStepper::new(graph);
                let mut scfg = SessionConfig::new(ctx);
                scfg.checkpoint_every = cap_tokens;
                let session = Session::new(stepper, scfg).map_err(|e| qwen_err(&e))?;
                Qwen4SessionInner::Metal(Box::new(session))
            }
        };
        Ok(Qwen4Session {
            inner,
            n_trunk,
            n_embd,
            steer_from_user,
            steer_held: false,
            steer_loaded,
            target_ffn,
            vision: model.vision.clone(),
        })
    }
}

#[derive(Debug)]
enum Qwen4SessionInner {
    Cpu(Box<Session<CpuStepper>>),
    #[cfg(target_os = "macos")]
    Metal(Box<Session<MetalStepper>>),
}

/// Live Qwen4 session behind [`NativeSession`], carrying directional steering
/// state (`from_user` warm-hold and live target FFN scale).
#[derive(Debug)]
pub struct Qwen4Session {
    inner: Qwen4SessionInner,
    n_trunk: usize,
    n_embd: usize,
    steer_from_user: bool,
    steer_held: bool,
    steer_loaded: bool,
    target_ffn: f32,
    vision: Option<Arc<Qwen4Vision>>,
}

macro_rules! dispatch_session {
    ($self:expr, $s:ident => $body:expr) => {
        match &$self.inner {
            Qwen4SessionInner::Cpu($s) => $body,
            #[cfg(target_os = "macos")]
            Qwen4SessionInner::Metal($s) => $body,
        }
    };
}

macro_rules! dispatch_session_mut {
    ($self:expr, $s:ident => $body:expr) => {
        match &mut $self.inner {
            Qwen4SessionInner::Cpu($s) => $body,
            #[cfg(target_os = "macos")]
            Qwen4SessionInner::Metal($s) => $body,
        }
    };
}

/// Computes the KV tier fingerprint variant for a Qwen4 session: empty when
/// `from_user` defers steering past Tier 1-3 warm, else the session's active
/// steering variant.
#[must_use]
pub(crate) fn kv_variant_for(from_user: bool, session_variant: String) -> String {
    if from_user {
        String::new()
    } else {
        session_variant
    }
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
        let res = dispatch_session_mut!(self, s => s.truncate(n));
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
        dispatch_session_mut!(self, s => s.prefill(toks, interrupt).map_err(|e| qwen_err(&e)))
    }

    fn step(&mut self, tok: u32) -> Result<Vec<f32>, EngineError> {
        dispatch_session_mut!(self, s => s.step(tok).map_err(|e| qwen_err(&e)))
    }

    fn step_greedy(&mut self, tok: u32) -> Result<Option<u32>, EngineError> {
        dispatch_session_mut!(self, s => s.step_greedy(tok).map(Some).map_err(|e| qwen_err(&e)))
    }

    fn step_sample(
        &mut self,
        tok: u32,
        sample: &mut dyn FnMut(&[f32]) -> u32,
    ) -> Result<Option<u32>, EngineError> {
        dispatch_session_mut!(self, s => s.step_with(tok, sample).map(Some).map_err(|e| qwen_err(&e)))
    }

    fn supports_spec(&self) -> bool {
        dispatch_session!(self, s => s.supports_spec())
    }

    fn spec_verify_greedy(
        &mut self,
        token: u32,
        max_k: usize,
    ) -> Result<Option<(Vec<u32>, Vec<u32>)>, EngineError> {
        dispatch_session_mut!(self, s => s.spec_verify_greedy(token, max_k).map_err(|e| qwen_err(&e)))
    }

    fn spec_verify_topk(
        &mut self,
        token: u32,
        max_k: usize,
        topk_k: usize,
    ) -> Result<Option<(Vec<u32>, Vec<u32>)>, EngineError> {
        dispatch_session_mut!(self, s => s.spec_verify_topk(token, max_k, topk_k).map_err(|e| qwen_err(&e)))
    }

    fn spec_verify_slot_logits(&self, slot: usize) -> Option<Vec<f32>> {
        dispatch_session!(self, s => s.spec_verify_slot_logits(slot))
    }

    fn spec_verify_slot_sample(
        &self,
        slot: usize,
        sample: &mut dyn FnMut(&[f32]) -> u32,
    ) -> Option<u32> {
        dispatch_session!(self, s => s.spec_verify_slot_with(slot, sample))
    }

    fn step_topk(&mut self, tok: u32, k: usize) -> Result<Option<Vec<(u32, f32)>>, EngineError> {
        dispatch_session_mut!(self, s => s.step_topk(tok, k).map_err(|e| qwen_err(&e)))
    }

    fn spec_verify_slot_topk(
        &self,
        slot: usize,
        k: usize,
    ) -> Result<Option<Vec<(u32, f32)>>, EngineError> {
        dispatch_session!(self, s => s.spec_verify_slot_topk(slot, k).map_err(|e| qwen_err(&e)))
    }

    fn spec_commit(&mut self, accepted: usize) -> Result<(), EngineError> {
        dispatch_session_mut!(self, s => s.spec_commit(accepted).map_err(|e| qwen_err(&e)))
    }

    fn snapshot(&self) -> Result<Vec<u8>, EngineError> {
        dispatch_session!(self, s => s.snapshot_kv().map_err(|e| qwen_err(&e)))
    }

    fn restore(&mut self, bytes: &[u8]) -> Result<(), EngineError> {
        dispatch_session_mut!(self, s => s.restore(bytes).map_err(|e| qwen_err(&e)))
    }

    fn supports_steering(&self) -> bool {
        true
    }

    fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    fn vision_encode_file(
        &mut self,
        path: &str,
    ) -> Result<engine_api::engine::VisionEmbedding, EngineError> {
        let Some(v) = &self.vision else {
            return Err(EngineError::unsupported());
        };
        let out = v.encode_file(Path::new(path)).map_err(|e| qwen_err(&e))?;
        Ok(engine_api::engine::VisionEmbedding {
            data: out.data,
            token_count: out.token_count,
            layout: 0,
            grid_width: out.grid_width,
            grid_height: out.grid_height,
            width: out.width,
            height: out.height,
            content_width: out.content_width,
            content_height: out.content_height,
            fingerprint: out.fingerprint,
        })
    }

    fn prefill_vision(
        &mut self,
        emb: &engine_api::engine::VisionEmbedding,
        placeholder_tok: u32,
        interrupt: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        if interrupt() {
            return Ok(None);
        }
        let data: Arc<[f32]> = Arc::from(emb.data.as_slice());
        dispatch_session_mut!(self, s => s.prefill_vision(
            data,
            emb.token_count as usize,
            emb.grid_width,
            emb.grid_height,
            placeholder_tok,
            true,
        ))
        .map_err(|e| qwen_err(&e))
    }

    fn kv_variant(&self) -> String {
        kv_variant_for(
            self.steer_from_user,
            dispatch_session!(self, s => s.steering_variant()),
        )
    }

    fn steering_ffn(&self) -> Option<f32> {
        self.steer_loaded.then_some(self.target_ffn)
    }

    fn set_steering_ffn(&mut self, scale: f32) -> Result<(), EngineError> {
        SteeringConfig::validate_scale(scale).map_err(|e| qwen_err(&e))?;
        if !self.steer_loaded {
            return Err(EngineError::new(
                "this engine has no directional steering to set",
            ));
        }
        let scale = if scale == 0.0 { 0.0 } else { scale };
        if !self.steer_held {
            dispatch_session_mut!(self, s => s.set_steering_ffn(scale).map_err(|e| qwen_err(&e)))?;
        }
        self.target_ffn = scale;
        Ok(())
    }

    fn set_steering_direction(&mut self, file: &Path, ffn: f32) -> Result<(), EngineError> {
        let sc = SteeringConfig::from_file(file, self.n_trunk, self.n_embd, 0.0, ffn)
            .map_err(|e| qwen_err(&e))?;
        let dirs: Arc<[f32]> = Arc::from(sc.dirs());
        let digest = sc.digest().to_owned();
        let ffn = if ffn == 0.0 { 0.0 } else { ffn };
        let eff = if self.steer_held { 0.0 } else { ffn };
        dispatch_session_mut!(self, s => s
            .set_steering_direction(dirs, digest, eff)
            .map_err(|e| qwen_err(&e)))?;
        self.steer_loaded = true;
        self.target_ffn = ffn;
        Ok(())
    }

    /// Sub-agent fan-out forks independent slot states from the live
    /// session (`Session::fork_slots`). On by default; `PLANK_QWEN4_FANOUT=0`
    /// sends a fan-out back to serial sub-agents.
    fn supports_batch_fanout(&self) -> bool {
        std::env::var("PLANK_QWEN4_FANOUT").map_or(true, |v| v != "0")
    }

    fn fork_slots(&mut self, n_slots: usize, suffix_cap: usize) -> Result<(), EngineError> {
        dispatch_session_mut!(self, s => s.fork_slots(n_slots, suffix_cap).map_err(|e| qwen_err(&e)))
    }

    fn prefill_slot(&mut self, slot_id: usize, toks: &[u32]) -> Result<u32, EngineError> {
        dispatch_session_mut!(self, s => s.prefill_slot(slot_id, toks).map_err(|e| qwen_err(&e)))
    }

    fn step_batch(&mut self, active: &[(usize, u32)]) -> Result<Vec<u32>, EngineError> {
        dispatch_session_mut!(self, s => s.step_batch(active).map_err(|e| qwen_err(&e)))
    }

    /// A lone slot speculates with the MTP head when the file has one
    /// (`PLANK_QWEN4_FANOUT_MTP=0` keeps it on plain batched steps).
    fn slot_spec_step(&mut self, slot: usize, tok: u32) -> Result<Option<Vec<u32>>, EngineError> {
        if std::env::var("PLANK_QWEN4_FANOUT_MTP").is_ok_and(|v| v == "0") {
            return Ok(None);
        }
        dispatch_session_mut!(self, s => s.slot_spec_step(slot, tok).map(Some).map_err(|e| qwen_err(&e)))
    }

    fn drop_slots(&mut self) {
        dispatch_session_mut!(self, s => s.drop_slots());
    }

    /// Qwen4 slot caches are committed as written, so a slot sized to the
    /// whole context costs only what it holds.
    fn slots_persist(&self) -> bool {
        true
    }

    /// A slot's GDN states and conv histories (about 63 MiB on the A3B
    /// shape, twice with its rollback marks), its working buffers and its
    /// share of the batched driver: 256 MiB, rounded up.
    fn slot_overhead_bytes(&self) -> usize {
        256 << 20
    }

    fn slot_truncate(&mut self, slot: usize, n: usize) -> Result<usize, EngineError> {
        dispatch_session_mut!(self, s => s.slot_truncate(slot, n).map_err(|e| qwen_err(&e)))
    }

    fn retain_slots(&mut self, order: &[usize]) -> Result<(), EngineError> {
        dispatch_session_mut!(self, s => s.retain_slots(order).map_err(|e| qwen_err(&e)))
    }

    fn hold_steering(&mut self, hold: bool) {
        if !self.steer_from_user || !self.steer_loaded || self.steer_held == hold {
            return;
        }
        let eff = if hold { 0.0 } else { self.target_ffn };
        if dispatch_session_mut!(self, s => s.set_steering_ffn(eff)).is_ok() {
            self.steer_held = hold;
        }
    }
}

/// Qwen4's part of [`crate::nativeengine::NativeEngine`]: its vocabulary,
/// reasoning level, GGUF `top_k`, prefill chunk size, and chat framing.
#[derive(Debug)]
pub struct Qwen4Family {
    vocab: Vocab,
    think: ThinkMode,
    top_k: Option<usize>,
    prefill_chunk: usize,
    chat_format: ChatFormat,
}

/// Per-generation stream state for Qwen4.
#[derive(Debug, Default)]
pub struct Qwen4Translator {
    /// Non-empty on the first streamed token when `generation_prefix` already
    /// opened `<think>` for the model.
    pending_think_open: Option<&'static str>,
}

/// Qwen4 behind [`engine_api::engine::Engine`]: one model, one live session, and
/// the token transcript that describes what the session's KV was built from.
pub type Qwen4Engine = crate::nativeengine::NativeEngine<Qwen4Family>;

impl Qwen4Engine {
    /// Opens a Qwen4 GGUF with optional directional steering.
    ///
    /// # Errors
    /// As [`NativeEngine::open`](crate::nativeengine::NativeEngine::open), plus
    /// steering vector validation errors.
    pub fn open_with_steering(
        path: &Path,
        ctx: i32,
        backend: Option<engine_api::Backend>,
        steering: Option<&SteeringInit>,
    ) -> Result<Self, EngineError> {
        Self::open_with_options(path, None, ctx, backend, steering)
    }

    /// Opens a Qwen4 GGUF with optional MTP sidecar and directional steering.
    ///
    /// # Errors
    /// As [`Self::open_with_steering`], plus MTP sidecar validation errors.
    pub fn open_with_options(
        path: &Path,
        mtp_path: Option<&Path>,
        ctx: i32,
        backend: Option<engine_api::Backend>,
        steering: Option<&SteeringInit>,
    ) -> Result<Self, EngineError> {
        Self::open_with_all_options(path, mtp_path, None, ctx, backend, steering)
    }

    /// Opens a Qwen4 GGUF with optional MTP sidecar, vision projector, and
    /// directional steering.
    ///
    /// # Errors
    /// As [`Self::open_with_options`], plus vision projector load errors.
    pub fn open_with_all_options(
        path: &Path,
        mtp_path: Option<&Path>,
        vision_path: Option<&Path>,
        ctx: i32,
        backend: Option<engine_api::Backend>,
        steering: Option<&SteeringInit>,
    ) -> Result<Self, EngineError> {
        Self::open_with(path, ctx, backend, |p, dev, cap| {
            Qwen4Family::open_with_all_options(p, mtp_path, vision_path, dev, cap, steering)
        })
    }
}

impl Qwen4Family {
    /// Opens a Qwen4 model and family state with optional directional steering.
    ///
    /// # Errors
    /// When the GGUF or steering vector fails to load or validate.
    pub fn open_with_steering(
        path: &Path,
        device: &Device,
        cap: usize,
        steering: Option<&SteeringInit>,
    ) -> Result<(Arc<Qwen4Model>, Self), EngineError> {
        Self::open_with_options(path, None, device, cap, steering)
    }

    /// Opens a Qwen4 model and family state with optional MTP sidecar and
    /// directional steering.
    ///
    /// # Errors
    /// When the GGUF, MTP sidecar, or steering vector fails to load or validate.
    pub fn open_with_options(
        path: &Path,
        mtp_path: Option<&Path>,
        device: &Device,
        cap: usize,
        steering: Option<&SteeringInit>,
    ) -> Result<(Arc<Qwen4Model>, Self), EngineError> {
        Self::open_with_all_options(path, mtp_path, None, device, cap, steering)
    }

    /// Opens a Qwen4 model and family state with optional MTP sidecar, vision
    /// projector, and directional steering.
    ///
    /// # Errors
    /// As [`Self::open_with_options`], plus vision projector load errors.
    pub fn open_with_all_options(
        path: &Path,
        mtp_path: Option<&Path>,
        vision_path: Option<&Path>,
        device: &Device,
        cap: usize,
        steering: Option<&SteeringInit>,
    ) -> Result<(Arc<Qwen4Model>, Self), EngineError> {
        let (g, _) = Gguf::open_all(path).map_err(|e| qwen_err(&e))?;
        let chat_format = chat_format_from_env();
        let vocab = Vocab::from_gguf(&g)
            .map_err(|e| qwen_err(&e))?
            .with_chat_format(chat_format);
        let top_k = sampling_top_k(&g);
        let model =
            Qwen4Model::open_with_all_options(path, mtp_path, vision_path, device, cap, steering)?;
        let prefill_chunk = model.prefill_chunk();
        Ok((
            model,
            Self {
                vocab,
                think: ThinkMode::default(),
                top_k,
                prefill_chunk,
                chat_format,
            },
        ))
    }
}

impl NativeFamily for Qwen4Family {
    type Model = Qwen4Model;
    type Session = Qwen4Session;
    type Translator = Qwen4Translator;
    const LABEL: &'static str = "qwen4";
    const SUPPORTS_CUDA: bool = false;

    fn open(
        path: &Path,
        device: &Device,
        cap: usize,
    ) -> Result<(Arc<Self::Model>, Self), EngineError> {
        Self::open_with_steering(path, device, cap, None)
    }

    fn probe(path: &Path) -> Result<(usize, usize), EngineError> {
        probe(path)
    }

    fn kv_bytes_per_token(_model: &Self::Model) -> usize {
        KV_BYTES_PER_TOKEN
    }

    fn context_length(model: &Self::Model) -> usize {
        model.ctx_cap()
    }

    fn session(model: &Arc<Self::Model>, ctx: usize) -> Result<Self::Session, EngineError> {
        Qwen4Model::session(model, ctx)
    }

    fn truncates_exactly(&self) -> bool {
        exact_truncation_from_env()
    }

    fn translator_for(&self, opts: &GenerationOptions) -> Self::Translator {
        let pending_think_open = if opts.continue_reply {
            None
        } else if opts.think_mode.thinks() {
            Some(match self.chat_format {
                ChatFormat::C => "<think>\n",
                ChatFormat::Template => "<think>",
            })
        } else {
            // In Template mode, `split_reasoning` splits past assistant turns at
            // the first `</think>` even without a leading `<think>`. Emitting an
            // empty `<think></think>` prefix on non-thinking replies ensures a
            // reply that mentions literal `</think>` in prose is never split into
            // bogus reasoning when re-rendered from text (M1 hazard 1).
            match self.chat_format {
                ChatFormat::C => None,
                ChatFormat::Template => Some("<think></think>"),
            }
        };
        Qwen4Translator { pending_think_open }
    }

    fn think_changed(&mut self, mode: ThinkMode) {
        self.think = mode;
    }

    fn model_name(&self) -> String {
        MODEL_NAME.to_owned()
    }

    fn bos(&self) -> Option<u32> {
        None
    }

    fn render(
        &self,
        kind: Kind,
        text: &str,
        prev: Option<Kind>,
        _think: bool,
        _trusted_len: usize,
    ) -> Vec<u32> {
        let mut out = Vec::new();
        if prev.is_none() {
            self.vocab.chat_begin(&mut out);
            self.vocab
                .append_think_prefix(&mut out, think_of(self.think));
        }
        match kind {
            Kind::System => self.vocab.append_message(&mut out, "system", text),
            Kind::User => self.vocab.append_message(&mut out, "user", text),
            Kind::ToolResult => {
                let results = split_tool_results(text);
                if results.is_empty() {
                    self.vocab.append_message(&mut out, "user", text);
                } else {
                    for (_name, body) in results {
                        self.vocab.append_message(&mut out, "tool", &body);
                    }
                }
            }
            Kind::Assistant => self.vocab.append_message(&mut out, "assistant", text),
        }
        to_u32(&out)
    }

    fn vision_placeholder_token(&self) -> Option<u32> {
        self.vocab.lookup_token("<|image_pad|>")
    }

    fn render_with_images(
        &self,
        kind: Kind,
        text: &str,
        prev: Option<Kind>,
        think: bool,
        trusted_len: usize,
        image_token_counts: &[usize],
    ) -> Option<(Vec<u32>, Vec<usize>)> {
        let vs = self.vocab.lookup_token("<|vision_start|>")?;
        let pad = self.vocab.lookup_token("<|image_pad|>")?;
        let ve = self.vocab.lookup_token("<|vision_end|>")?;
        let im_end = self.vocab.lookup_token("<|im_end|>")?;
        let base = self.render(kind, text, prev, think, trusted_len);
        // Insert `<|vision_start|><|image_pad|>×N<|vision_end|>` right before
        // the closing `<|im_end|>` (or `</tool_response><|im_end|>`).
        let insert_at = base
            .iter()
            .rposition(|&t| t == im_end)
            .unwrap_or(base.len());
        let mut out = Vec::with_capacity(
            base.len() + image_token_counts.iter().sum::<usize>() + image_token_counts.len() * 2,
        );
        out.extend_from_slice(&base[..insert_at]);
        let mut offsets = Vec::with_capacity(image_token_counts.len());
        for &n in image_token_counts {
            out.push(vs);
            offsets.push(out.len());
            out.extend(std::iter::repeat_n(pad, n));
            out.push(ve);
        }
        out.extend_from_slice(&base[insert_at..]);
        Some((out, offsets))
    }

    fn generation_prefix(&self, _last: Option<Kind>, think: bool) -> Vec<u32> {
        let mode = if think {
            think_of(self.think)
        } else {
            Think::None
        };
        let mut out = Vec::new();
        self.vocab.append_assistant_prefix(&mut out, mode);
        to_u32(&out)
    }

    fn closed_think_reply(&self) -> Option<(String, Vec<u32>)> {
        let mut out = Vec::new();
        match self.chat_format {
            ChatFormat::C => {
                out.extend(self.vocab.tokenize_text("\n\n"));
                out.push(self.vocab.think_end);
                out.extend(self.vocab.tokenize_text("\n\n"));
            }
            ChatFormat::Template => {
                out.push(self.vocab.think_end);
            }
        }
        Some(("<think></think>".to_owned(), to_u32(&out)))
    }

    fn is_stop(&self, id: u32) -> bool {
        i32::try_from(id).is_ok_and(|t| t == self.vocab.im_end || t == self.vocab.endoftext)
    }

    fn count_tokens(&self, text: &str) -> usize {
        self.vocab.tokenize_text(text).len()
    }

    fn translate(&self, tr: &mut Self::Translator, id: u32, utf8: &mut Utf8Stream) -> String {
        let mut out = String::new();
        let id_i32 = i32::try_from(id).unwrap_or(-1);
        if let Some(prefix) = tr.pending_think_open.take()
            && id_i32 != self.vocab.think_start
        {
            out.push_str(prefix);
        }
        let is_control = id_i32 >= 0
            && (id_i32 == self.vocab.think_start
                || id_i32 == self.vocab.think_end
                || id_i32 == self.vocab.tool_call_start
                || id_i32 == self.vocab.tool_call_end
                || id_i32 == self.vocab.tool_response_start
                || id_i32 == self.vocab.tool_response_end);
        if is_control {
            out.push_str(&utf8.flush());
            if let Some(raw) = self.vocab.token_text(id_i32) {
                out.push_str(&String::from_utf8_lossy(raw));
            }
        } else {
            let bytes = self.vocab.token_bytes(id_i32);
            out.push_str(&utf8.push(&bytes));
        }
        out
    }

    fn filter_logits(&self, logits: &mut [f32], greedy: bool) {
        if let Some(k) = self.top_k {
            filter_logits_k(logits, k, greedy);
        }
    }

    fn top_k(&self) -> usize {
        self.top_k.unwrap_or(0)
    }

    fn prefill_chunk(&self, _keys: usize) -> usize {
        self.prefill_chunk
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

        fn kv_i32(mut self, k: &str, v: i32) -> Self {
            Self::put_str(&mut self.kv, k);
            self.kv.extend_from_slice(&5u32.to_le_bytes()); // GGUF_TYPE_INT32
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

    fn synthetic_vocab(fmt: ChatFormat) -> Vocab {
        let mut toks: Vec<Vec<u8>> = [
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
        ]
        .iter()
        .map(|s| s.as_bytes().to_vec())
        .collect();
        for c in (33u8..=126).map(char::from) {
            toks.push(c.to_string().into_bytes());
        }
        toks.push("\u{120}".into()); // space in GPT-2 byte map
        toks.push("\u{10a}".into()); // newline in GPT-2 byte map
        Vocab::from_parts(toks, &[], qwen4_engine::tokenizer::Family::Qwen4)
            .unwrap()
            .with_chat_format(fmt)
    }

    fn test_family(fmt: ChatFormat, think: ThinkMode, top_k: Option<usize>) -> Qwen4Family {
        Qwen4Family {
            vocab: synthetic_vocab(fmt),
            think,
            top_k,
            prefill_chunk: 2048,
            chat_format: fmt,
        }
    }

    fn decode_ids(v: &Vocab, ids: &[u32]) -> String {
        let mut out = String::new();
        for &id in ids {
            let id_i32 = i32::try_from(id).unwrap();
            let bytes = v.token_bytes(id_i32);
            out.push_str(&String::from_utf8_lossy(&bytes));
        }
        out
    }

    #[test]
    fn render_pairs_chat_begin_and_think_prefix_on_first_section() {
        for fmt in [ChatFormat::C, ChatFormat::Template] {
            for mode in ThinkMode::ALL {
                let fam = test_family(fmt, mode, None);
                let got = fam.render(Kind::System, "sys", None, mode.thinks(), 0);
                let mut want = Vec::new();
                fam.vocab.chat_begin(&mut want);
                fam.vocab.append_think_prefix(&mut want, think_of(mode));
                fam.vocab.append_message(&mut want, "system", "sys");
                assert_eq!(got, to_u32(&want), "fmt={fmt:?} mode={mode:?}");

                // Second section must NOT repeat chat_begin or think prefix.
                let got2 = fam.render(Kind::User, "hi", Some(Kind::System), mode.thinks(), 0);
                let mut want2 = Vec::new();
                fam.vocab.append_message(&mut want2, "user", "hi");
                assert_eq!(
                    got2,
                    to_u32(&want2),
                    "second section fmt={fmt:?} mode={mode:?}"
                );
            }
        }
    }

    #[test]
    fn tool_result_renders_in_both_formats() {
        let raw = "<tool_result>Tool result 1 (list):\na.rs\nb.rs\n\
                   Tool result 2 (read):\nhello\n</tool_result>";

        // ChatFormat::C wraps each tool result in a `<tool_response>` user turn.
        let fam_c = test_family(ChatFormat::C, ThinkMode::Medium, None);
        let ids_c = fam_c.render(Kind::ToolResult, raw, Some(Kind::Assistant), true, 0);
        let text_c = decode_ids(&fam_c.vocab, &ids_c);
        assert!(
            text_c.contains(
                "<|im_start|>user\n<tool_response>\na.rs\nb.rs\n</tool_response><|im_end|>\n"
            ),
            "C tool 1: {text_c:?}"
        );
        assert!(
            text_c
                .contains("<|im_start|>user\n<tool_response>\nhello\n</tool_response><|im_end|>\n"),
            "C tool 2: {text_c:?}"
        );

        // ChatFormat::Template emits `<|im_start|>tool\n<body>\n<|im_end|>\n`.
        let fam_t = test_family(ChatFormat::Template, ThinkMode::Medium, None);
        let ids_t = fam_t.render(Kind::ToolResult, raw, Some(Kind::Assistant), true, 0);
        let text_t = decode_ids(&fam_t.vocab, &ids_t);
        assert!(
            text_t.contains("<|im_start|>tool\na.rs\nb.rs\n<|im_end|>\n"),
            "Template tool 1: {text_t:?}"
        );
        assert!(
            text_t.contains("<|im_start|>tool\nhello\n<|im_end|>\n"),
            "Template tool 2: {text_t:?}"
        );

        // Non-numbered `<tool_result>` unwraps its body into a single tool turn.
        let fallback = "<tool_result>Stop hook feedback:\nfix it</tool_result>";
        let ids_fb = fam_c.render(Kind::ToolResult, fallback, Some(Kind::Assistant), true, 0);
        let mut want_fb = Vec::new();
        fam_c
            .vocab
            .append_message(&mut want_fb, "tool", "Stop hook feedback:\nfix it");
        assert_eq!(ids_fb, to_u32(&want_fb));
    }

    #[test]
    fn translator_emits_balanced_think_tags_and_tool_calls() {
        let fam = test_family(ChatFormat::C, ThinkMode::Medium, None);
        let opts = GenerationOptions {
            think_mode: ThinkMode::Medium,
            continue_reply: false,
            ..GenerationOptions::default()
        };
        let mut tr = fam.translator_for(&opts);
        let mut utf8 = Utf8Stream::default();

        // Build token stream: "plan", </think>, <tool_call>, "\n<function=list>\n<parameter=path>\n.\n</parameter>\n</function>\n", </tool_call>
        let mut ids: Vec<i32> = fam.vocab.tokenize_text("plan");
        ids.push(fam.vocab.think_end);
        ids.push(fam.vocab.tool_call_start);
        ids.extend(
            fam.vocab.tokenize_text(
                "\n<function=list>\n<parameter=path>\n.\n</parameter>\n</function>\n",
            ),
        );
        ids.push(fam.vocab.tool_call_end);

        let mut streamed = String::new();
        for id in to_u32(&ids) {
            streamed.push_str(&fam.translate(&mut tr, id, &mut utf8));
        }
        streamed.push_str(&utf8.flush());

        assert!(
            streamed.starts_with("<think>\nplan</think>"),
            "{streamed:?}"
        );

        let after_think = streamed.split_once("</think>").unwrap().1;
        let mut parser = trace_stream::qwen::QwenParser::new();
        parser.feed(after_think);
        parser.finish();
        assert_eq!(parser.error(), None);
        assert_eq!(parser.calls().len(), 1);
        assert_eq!(parser.calls()[0].name, "list");
        assert_eq!(parser.calls()[0].arg_value("path"), Some("."));
    }

    #[test]
    fn closed_think_reply_closes_open_prefix() {
        for fmt in [ChatFormat::C, ChatFormat::Template] {
            let fam = test_family(fmt, ThinkMode::Medium, None);
            let (text, close_ids) = fam.closed_think_reply().unwrap();
            assert_eq!(text, "<think></think>");

            let mut full = fam.generation_prefix(Some(Kind::User), true);
            full.extend_from_slice(&close_ids);
            let rendered = decode_ids(&fam.vocab, &full);
            assert!(rendered.contains("<think>"), "{fmt:?}: {rendered:?}");
            assert!(rendered.contains("</think>"), "{fmt:?}: {rendered:?}");
            let open_pos = rendered.find("<think>").unwrap();
            let close_pos = rendered.find("</think>").unwrap();
            assert!(open_pos < close_pos, "{fmt:?}: {rendered:?}");
        }
    }

    #[test]
    fn is_stop_recognizes_im_end_and_endoftext() {
        let fam = test_family(ChatFormat::C, ThinkMode::Medium, None);
        let im_end = u32::try_from(fam.vocab.im_end).unwrap();
        let eot = u32::try_from(fam.vocab.endoftext).unwrap();
        let think_end = u32::try_from(fam.vocab.think_end).unwrap();
        assert!(fam.is_stop(im_end));
        assert!(fam.is_stop(eot));
        assert!(!fam.is_stop(think_end));
    }

    #[test]
    fn top_k_filters_only_when_not_greedy() {
        let fam = test_family(ChatFormat::C, ThinkMode::Medium, Some(2));
        let orig = [1.0f32, 5.0, 2.0, 4.0, 3.0];

        let mut greedy_logits = orig;
        fam.filter_logits(&mut greedy_logits, true);
        assert_eq!(greedy_logits, orig);

        let mut sampled_logits = orig;
        fam.filter_logits(&mut sampled_logits, false);
        assert_eq!(
            sampled_logits,
            [
                f32::NEG_INFINITY,
                5.0,
                f32::NEG_INFINITY,
                4.0,
                f32::NEG_INFINITY
            ]
        );
    }

    #[test]
    fn sampling_top_k_accepts_i32_and_u32() {
        let dir = std::env::temp_dir().join(format!("plank-topk-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let signed_path = dir.join("i32.gguf");
        let unsigned_path = dir.join("u32.gguf");
        let neg_path = dir.join("neg.gguf");
        std::fs::write(
            &signed_path,
            MiniGguf::new().kv_i32("general.sampling.top_k", 20).build(),
        )
        .unwrap();
        std::fs::write(
            &unsigned_path,
            MiniGguf::new().kv_u32("general.sampling.top_k", 40).build(),
        )
        .unwrap();
        std::fs::write(
            &neg_path,
            MiniGguf::new().kv_i32("general.sampling.top_k", -1).build(),
        )
        .unwrap();
        assert_eq!(sampling_top_k(&Gguf::open(&signed_path).unwrap()), Some(20));
        assert_eq!(
            sampling_top_k(&Gguf::open(&unsigned_path).unwrap()),
            Some(40)
        );
        assert_eq!(sampling_top_k(&Gguf::open(&neg_path).unwrap()), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn template_nothink_reply_mentioning_close_think_does_not_missplit() {
        let fam = test_family(ChatFormat::Template, ThinkMode::Off, None);
        let opts = GenerationOptions {
            think_mode: ThinkMode::Off,
            ..GenerationOptions::default()
        };
        let mut tr = fam.translator_for(&opts);
        let mut utf8 = Utf8Stream::default();

        // Model generates prose mentioning a literal `</think>` token.
        let mut ids = fam.vocab.tokenize_text("The ");
        ids.push(fam.vocab.think_end);
        ids.extend(fam.vocab.tokenize_text(" tag closes."));

        let mut streamed = String::new();
        for id in to_u32(&ids) {
            streamed.push_str(&fam.translate(&mut tr, id, &mut utf8));
        }
        streamed.push_str(&utf8.flush());
        assert_eq!(streamed, "<think></think>The </think> tag closes.");

        // Re-rendering that saved assistant reply in Template mode must keep
        // reasoning empty (`<think></think>`) and preserve `"The "` in the reply.
        let rerendered = fam.render(Kind::Assistant, &streamed, Some(Kind::User), false, 0);
        let ts = u32::try_from(fam.vocab.think_start).unwrap();
        let te = u32::try_from(fam.vocab.think_end).unwrap();
        let open_idx = rerendered.iter().position(|&id| id == ts).unwrap();
        assert_eq!(
            rerendered.get(open_idx + 1),
            Some(&te),
            "reasoning must be empty, got {:?}",
            decode_ids(&fam.vocab, &rerendered)
        );
        let decoded = decode_ids(&fam.vocab, &rerendered);
        assert!(
            decoded.contains("<think></think>The </think> tag closes."),
            "{decoded:?}"
        );
    }

    #[test]
    fn c_format_preserves_assistant_whitespace_on_rerender_while_template_trims() {
        let reply = "<think>\nplan \n</think>\n answer \n";
        let fam_c = test_family(ChatFormat::C, ThinkMode::Medium, None);
        let c_decoded = decode_ids(
            &fam_c.vocab,
            &fam_c.render(Kind::Assistant, reply, Some(Kind::User), true, 0),
        );
        assert!(
            c_decoded.contains("<think>\nplan \n</think>\n answer \n"),
            "{c_decoded:?}"
        );

        let fam_t = test_family(ChatFormat::Template, ThinkMode::Medium, None);
        let t_decoded = decode_ids(
            &fam_t.vocab,
            &fam_t.render(Kind::Assistant, reply, Some(Kind::User), true, 0),
        );
        assert!(
            t_decoded.contains("<think>plan</think>answer"),
            "{t_decoded:?}"
        );
    }

    #[test]
    fn qwen4_session_steering_reports_supported_and_keys_variant() {
        use engine_api::engine::{EchoEngine, Engine};

        // `from_user` defers steering past Tier 1-3 warm so checkpoints share keys
        // with unsteered runs; `from_all` includes the steering variant in the key.
        assert_eq!(
            kv_variant_for(true, "steer:abc123def456:ffn=1.5:attn=0".to_owned()),
            ""
        );
        assert_eq!(
            kv_variant_for(false, "steer:abc123def456:ffn=1.5:attn=0".to_owned()),
            "steer:abc123def456:ffn=1.5:attn=0"
        );
        assert_eq!(kv_variant_for(false, String::new()), "");

        // Non-steering engines default to `supports_steering() == false`.
        let echo = EchoEngine::new(1024);
        assert!(!echo.supports_steering());
        assert_eq!(echo.kv_variant(), "");
        assert_eq!(echo.steering_ffn(), None);
    }

    /// The real model through the whole fan-out life cycle plank drives: a
    /// parent turn (with MTP when the file carries a head), two batched
    /// rounds of two sub-agents, and the parent's next turn. Checks what the
    /// fake session cannot: that the parent's tokens survive the fork, that
    /// round two resumes the slots instead of re-forking, and that the
    /// parent's next turn reuses its own KV. Skipped without `QWEN4_ANY_GGUF`
    /// (any Qwen4 file) or `QWEN4_GGUF`.
    #[test]
    #[expect(clippy::too_many_lines, reason = "one life cycle, read top to bottom")]
    fn a_real_fanout_resumes_its_slots_and_keeps_the_parent() {
        use engine_api::engine::{Engine as _, EngineEvent, GenerationOptions, Prompt, kv_events};
        let Ok(path) = std::env::var("QWEN4_ANY_GGUF").or_else(|_| std::env::var("QWEN4_GGUF"))
        else {
            eprintln!("skipped: QWEN4_ANY_GGUF and QWEN4_GGUF unset");
            return;
        };
        let mut e =
            Qwen4Engine::open_with_steering(Path::new(&path), 8192, None, None).expect("open");
        let opts = GenerationOptions {
            n_predict: 40,
            temperature: 0.0,
            mtp: true,
            ..GenerationOptions::default()
        };
        let mut reply = String::new();
        let parent = "[system]\nYou are a terse coding assistant.\n[user]\nPlan two small tasks, then say done.\n";
        let st = e
            .generate(
                Prompt::Flat(parent),
                &opts,
                &|| false,
                &|| true,
                &mut |ev| {
                    if let EngineEvent::Text(t) = ev {
                        reply.push_str(&t);
                    }
                },
            )
            .expect("parent turn");
        let parent_held = e.session.tokens().len();
        eprintln!(
            "parent: prefilled {}, generated {}, holds {parent_held}",
            st.prefill_tokens, st.generated
        );

        let after_reply = format!("{parent}[assistant]\n{reply}\n");
        let r1: Vec<String> = ["A: list the files", "B: count the lines"]
            .iter()
            .map(|t| format!("{after_reply}[user]\nSub-task {t}. Answer in one sentence.\n"))
            .collect();
        let mark = kv_events().0.len();
        let refs: Vec<&str> = r1.iter().map(String::as_str).collect();
        let out1 = e
            .generate_batch(&refs, &opts, &|| false, &mut |_, _| {})
            .expect("batched")
            .into_iter()
            .map(|r| r.expect("slot").0)
            .collect::<Vec<_>>();
        let ev1: Vec<String> = kv_events()
            .0
            .into_iter()
            .skip(mark)
            .filter(|l| l.contains("fanout"))
            .collect();
        eprintln!("round 1: {ev1:#?}");
        assert!(e.fanout.is_some(), "the slots persist");
        let fork = ev1
            .iter()
            .find(|l| l.contains("fanout fork"))
            .expect("forked");
        let kept: usize = fork.rsplit("kept ").next().unwrap().trim().parse().unwrap();
        assert!(
            kept * 10 >= parent_held * 9,
            "the fork reuses the parent's KV (kept {kept} of {parent_held}): {fork}"
        );

        let r2: Vec<String> = r1
            .iter()
            .zip(&out1)
            .map(|(p, o)| format!("{p}[assistant]\n{o}\n[user]\nTool result: ok.\n"))
            .collect();
        let mark = kv_events().0.len();
        let refs: Vec<&str> = r2.iter().map(String::as_str).collect();
        let out2 = e
            .generate_batch(&refs, &opts, &|| false, &mut |_, _| {})
            .expect("batched")
            .into_iter()
            .map(|r| r.expect("slot").0)
            .collect::<Vec<_>>();
        let ev2: Vec<String> = kv_events()
            .0
            .into_iter()
            .skip(mark)
            .filter(|l| l.contains("fanout"))
            .collect();
        eprintln!("round 2: {ev2:#?}\nreplies: {out2:?}");
        assert!(
            !ev2.iter().any(|l| l.contains("fanout fork")),
            "round 2 resumes, not re-forks"
        );
        for (i, p) in r2.iter().enumerate() {
            let line = ev2
                .iter()
                .find(|l| l.contains(&format!("fanout slot {i}:")))
                .expect("resumed slot");
            let prefills: usize = line
                .rsplit("prefills ")
                .next()
                .unwrap()
                .trim()
                .parse()
                .unwrap();
            let new_text = p.len() - r1[i].len();
            assert!(
                prefills <= new_text,
                "slot {i} prefills only what round 2 added ({prefills} tokens for {new_text} bytes): {line}"
            );
        }

        let next = format!(
            "{after_reply}[user]\nTool result: {} / {}\n",
            out2[0], out2[1]
        );
        let before = e.session.tokens().to_vec();
        let mark = kv_events().0.len();
        let st = e
            .generate(Prompt::Flat(&next), &opts, &|| false, &|| true, &mut |_| {})
            .expect("parent's next turn");
        let ev3: Vec<String> = kv_events().0.into_iter().skip(mark).collect();
        let after = e.session.tokens();
        let shared = before.iter().zip(after).take_while(|(a, b)| a == b).count();
        eprintln!(
            "parent next: held {} before, {shared} survive, {} after ({} generated): {ev3:#?}",
            before.len(),
            after.len(),
            st.generated
        );
        assert!(e.fanout.is_none(), "a plain turn ends the fan-out");
        assert!(
            shared * 10 >= parent_held * 9,
            "the parent's next turn reuses its KV: {shared} of {parent_held} tokens kept"
        );
    }

    /// What a GPU yield inside a streamed fan-out does to the real engine:
    /// a fan-out aborted with both slots mid-reply, the parent's KV saved,
    /// the engine dropped and reopened with that KV restored, then a new
    /// fan-out over one unchanged prompt and one a tool result extended.
    /// The snapshot must restore, the second fan-out must begin (a decline
    /// there fails every sub-agent), its fork must keep the parent's
    /// tokens, and both replies must finish. Skipped without
    /// `QWEN4_ANY_GGUF` or `QWEN4_GGUF`.
    #[test]
    fn a_real_fanout_survives_a_gpu_yield_mid_reply() {
        use engine_api::engine::{Engine as _, EngineEvent, GenerationOptions, Prompt, kv_events};
        let Ok(path) = std::env::var("QWEN4_ANY_GGUF").or_else(|_| std::env::var("QWEN4_GGUF"))
        else {
            eprintln!("skipped: QWEN4_ANY_GGUF and QWEN4_GGUF unset");
            return;
        };
        let open =
            || Qwen4Engine::open_with_steering(Path::new(&path), 8192, None, None).expect("open");
        let opts = GenerationOptions {
            n_predict: 40,
            temperature: 0.0,
            mtp: true,
            ..GenerationOptions::default()
        };
        let mut e = open();
        let parent = "[system]\nYou are a terse coding assistant.\n[user]\nPlan two small tasks, then say done.\n";
        let mut reply = String::new();
        e.generate(
            Prompt::Flat(parent),
            &opts,
            &|| false,
            &|| true,
            &mut |ev| {
                if let EngineEvent::Text(t) = ev {
                    reply.push_str(&t);
                }
            },
        )
        .expect("parent turn");
        let parent_held = e.session.tokens().len();
        let after_reply = format!("{parent}[assistant]\n{reply}\n");
        let prompts: Vec<String> = ["A: list the files", "B: count the lines"]
            .iter()
            .map(|t| format!("{after_reply}[user]\nSub-task {t}. Answer in one sentence.\n"))
            .collect();
        let refs: Vec<&str> = prompts.iter().map(String::as_str).collect();
        e.fanout_begin(&refs, &opts, &|| false, &mut |_, _| {})
            .expect("offered")
            .expect("begun");
        for _ in 0..3 {
            let finished = e.fanout_step(&|| false, &mut |_, _| {}).expect("step");
            assert!(finished.is_empty(), "both slots are still mid-reply");
        }
        e.fanout_end();
        let kv = e
            .get_kv()
            .expect("the parent's KV after the aborted fan-out");
        drop(e);

        let mut e = open();
        e.set_kv(&kv)
            .expect("the snapshot restores on the reopened engine");
        let resumed = [
            prompts[0].clone(),
            format!(
                "{}[assistant]\nI will list them.\n[user]\nTool result: a.rs b.rs\n",
                prompts[1]
            ),
        ];
        let refs: Vec<&str> = resumed.iter().map(String::as_str).collect();
        let mark = kv_events().0.len();
        e.fanout_begin(&refs, &opts, &|| false, &mut |_, _| {})
            .expect("the reopened engine offers the fan-out")
            .expect("begun");
        let fork = kv_events()
            .0
            .into_iter()
            .skip(mark)
            .find(|l| l.contains("fanout fork"))
            .expect("forked");
        let kept: usize = fork.rsplit("kept ").next().unwrap().trim().parse().unwrap();
        assert!(
            kept * 10 >= parent_held * 9,
            "the fork reuses the restored parent (kept {kept} of {parent_held}): {fork}"
        );
        let mut done = [false; 2];
        for _ in 0..200 {
            for (i, (text, _)) in e.fanout_step(&|| false, &mut |_, _| {}).expect("step") {
                assert!(!text.is_empty(), "slot {i} replied");
                done[i] = true;
            }
            if done.iter().all(|&d| d) {
                break;
            }
        }
        e.fanout_end();
        assert_eq!(done, [true, true], "both replies finish");
    }
}
