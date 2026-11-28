// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Safe wrapper around the ds4 C engine implementing [`Engine`].
//!
//! Present only under the `ds4_engine` cfg (macOS + built `refs/ds4` submodule).
//! The transcript arriving from the UI is plain role-tagged text; this wrapper
//! reparses it into ds4 chat-template tokens, prefills a session, and samples.
//!
//! The engine is split into two types (issue #28, `docs/SHARED-ENGINE-DESIGN.md`
//! §3): [`Ds4Model`] owns the immutable weights/tokenizer/Metal queue behind an
//! `Arc`, and [`Ds4Session`] owns one live FFI session (its private KV suffix +
//! cursor) and implements [`Engine`]. Today's single-owner path is a
//! `Ds4Session` over a solely-owned `Ds4Model` — behavior-identical to before
//! the split. The [`crate::host`] shared engine hands out many `Ds4Session`s
//! over one shared `Ds4Model`.

use std::ffi::{CStr, CString};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, Ordering};

use crate::ds4tokens::{self, SectionKey, SpanRole, TokenTranscript, parse_sections};
use crate::engine::{
    Engine, EngineError, EngineEvent, GenerationOptions, GenerationStats, PrefillProgress,
    ThinkMode, kv_debug,
};
use crate::ffi;
use crate::host::{HostSession, ModelHandle};
use crate::snapshot::{RestoreOnDrop, SessionSnapshot};

/// Tokens a single speculative step may commit: the sampled token plus the
/// longest draft block the engine proposes. Matches the C CLI's buffer, which
/// is the ceiling the entry point itself is written against.
const SPEC_ACCEPT_CAP: usize = 17;

/// The token span recorded for an assistant reply: the assistant prefix, the
/// rendered reply, then any `shadow` tokens the engine committed but the pass
/// never rendered, and finally EOS unless the shadow already ended on one.
///
/// Shadow tokens exist because a speculative block is committed to the KV
/// whole while the generate loop may stop part-way through it (a tool stanza
/// closed, EOS, the token budget, a user interrupt). The C agent rewinds the
/// KV to the kept token; on `DeepSeek` `ds4_session_rewind` cannot roll the
/// compressor frontiers back and so marks the checkpoint invalid, which makes
/// the *next* pass re-prefill the whole conversation (a recorded 18k-token
/// session paid that on every tool round). Recording the committed tail here
/// instead keeps the token buffer an exact mirror of the live KV, so the next
/// prompt extends it and prefills only the new message. The cost is at most a
/// draft block of unrendered tokens that the model sees between the stanza
/// close and EOS; with the default one-token draft that is a single token.
fn assistant_span_tokens(prefix: &[i32], reply: &[i32], shadow: &[i32], eos: i32) -> Vec<i32> {
    let mut span = Vec::with_capacity(prefix.len() + reply.len() + shadow.len() + 1);
    span.extend_from_slice(prefix);
    span.extend_from_slice(reply);
    span.extend_from_slice(shadow);
    if span.last() != Some(&eos) {
        span.push(eos);
    }
    span
}

/// The immutable, shareable half of the ds4 engine: weights, tokenizer, and the
/// Metal command queue. Cheap to share read-only, expensive to build, so it
/// lives behind an `Arc` (design §3, §4). Frees the engine on drop; the last
/// `Arc` to drop tears down the Metal context.
#[derive(Debug)]
pub struct Ds4Model {
    engine: *mut ffi::Ds4Engine,
    ctx_size: i32,
    /// Chat-template token overhead of an empty message (`-1` until measured),
    /// subtracted by `count_tokens` so it returns just the text's tokens.
    count_overhead: AtomicI32,
    /// Warm system-prompt KV captured once at host bootstrap; restored into
    /// each freshly spawned shared session so attach never cold-prefills the
    /// system prompt (design §6). `None` for the single-owner path.
    warm: Mutex<Option<SessionSnapshot>>,
    /// The direction the engine hands a session created now, as KV key
    /// material: `None` when no steering vector is loaded. Captured at open,
    /// because the C keeps no accessor for the file or the attention scale,
    /// and replaced by a live `/steer` switch, which the C applies to the
    /// sessions created after it too. A session keeps its own copy
    /// ([`Ds4Session::steering`]): one created before the switch still
    /// steers along the old direction.
    steering: Mutex<Option<SteeringKey>>,
    /// FFN steering scale the engine was opened with. Each session starts here
    /// and may move away from it through `/steer`, so this is the floor the C
    /// gives a freshly created session, not the current setting.
    steering_ffn0: f32,
    /// `--dir-steering-from user`: the FFN edit is held at zero while the
    /// prompt tiers prefill and armed at the start of `generate`.
    steer_from_user: bool,
    /// Whether an assistant turn ends with the EOS token in the C's token
    /// transcript ([`ends_assistant_with_eos`]).
    eos_after_assistant: bool,
}

/// Whether `family`'s assistant turns end with EOS in the C's token
/// transcript: the two DSML families, whose `ds4_chat_append_message` leaves
/// the turn open (the C pushes the EOS itself, after a sampled reply and after
/// each `--prefix-file` assistant turn), and not Qwen, whose template closes
/// its own turns.
fn ends_assistant_with_eos(family: crate::gguf::ModelFamily) -> bool {
    matches!(
        family,
        crate::gguf::ModelFamily::Ds4 | crate::gguf::ModelFamily::Ds41
    )
}

/// Bitwise identity of two steering scales.
///
/// Deliberately exact, not within a tolerance: this value is KV-fingerprint key
/// material, rendered into [`steering_variant`] and hashed. Two scales that a
/// tolerance would call equal produce two different keys and two different KVs,
/// so "close enough" here would mean restoring a checkpoint that does not match.
/// `NaN` cannot reach this — `/steer` rejects it — and `-0.0` is normalized away
/// at the same point, so the two representations of zero never split a key.
fn same_scale(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits()
}

/// What plank hands the C for an FFN scale of zero while a vector is loaded.
///
/// The C uploads the vector to a session's graph only when the *engine's*
/// scales are not both zero at `ds4_session_create`, and a live
/// `ds4_session_set_directional_steering_ffn` writes the engine's scale as
/// well as the session's. A real zero would therefore unload steering for
/// every session created afterwards (`/clear`, a sub-agent, an aside), and a
/// launch at zero could never `/steer` at all. The smallest normal `f32`
/// keeps the vector resident while its edit, `scale * dot` per row, flushes
/// to nothing. Plank reports and keys it as zero ([`from_c_scale`]), so it
/// never reaches the KV key or the user.
const STEER_OFF: f32 = f32::MIN_POSITIVE;

/// The scale the C is given for `scale`: [`STEER_OFF`] in place of zero.
fn c_scale(scale: f32) -> f32 {
    if scale == 0.0 { STEER_OFF } else { scale }
}

/// The scale plank reports for a value read back from the C.
fn from_c_scale(scale: f32) -> f32 {
    if same_scale(scale, STEER_OFF) {
        0.0
    } else {
        scale
    }
}

/// Reads `path` and digests it, so two different vectors at one filename are
/// two different keys. An unreadable file yields `None`: the engine open that
/// follows reports it far better than a cache key could, and a key invented
/// here would outlive the failure.
fn steering_key(path: Option<&std::path::Path>, attn: f32) -> Option<SteeringKey> {
    let path = path?;
    let bytes = std::fs::read(path).ok()?;
    let digest = crate::session::sha1_hex(&bytes);
    Some(SteeringKey {
        digest: digest[..12].to_owned(),
        attn,
    })
}

/// Renders the key material for an edit of `key` at FFN scale `ffn`.
///
/// Empty when nothing is in force — no vector, or every scale at zero — so an
/// unsteered run keys exactly as it did before steering existed and keeps
/// sharing checkpoints with every other unsteered run.
fn steering_variant(key: Option<&SteeringKey>, ffn: f32) -> String {
    match key {
        Some(k) if ffn != 0.0 || k.attn != 0.0 => {
            format!("steer:{}:ffn={ffn}:attn={}", k.digest, k.attn)
        }
        _ => String::new(),
    }
}

/// The identity of a loaded directional-steering edit, for
/// [`Engine::kv_variant`](crate::engine::Engine::kv_variant).
///
/// The vector is identified by a digest of its *bytes*, not its path: rebuilding
/// a direction in place is a different edit under the same filename, and keying
/// on the name would hand the new run the old run's checkpoints.
#[derive(Debug, Clone)]
struct SteeringKey {
    /// Short hex digest of the steering file's contents.
    digest: String,
    /// Attention scale, fixed for the life of the engine.
    attn: f32,
}

// SAFETY: the engine pointer owns read-only weights + the Metal queue and is
// freed only on drop. `Ds4Model` is used single-threaded for `ds4_session_*`
// (all such calls run on the host's one GPU thread, design §5); the tokenizer
// reads (`count_tokens`, `message_tokens`) touch immutable state. The warm
// snapshot is guarded by a `Mutex`. Send+Sync let it live in an `Arc`.
unsafe impl Send for Ds4Model {}
unsafe impl Sync for Ds4Model {}

/// Why the engine was asked to stop.
///
/// One flag could say *that* somebody wants the pass to stop, but not *who* —
/// and the consequences differ completely. A user's Esc ends the turn; a
/// memory-pressure yield frees the session and comes back. Ordered by
/// precedence: a raise never lowers the reason, so an Esc during a yield wins
/// and the resume is abandoned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CancelReason {
    None,
    Pressure,
    User,
}

impl CancelReason {
    fn as_u8(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Pressure => 1,
            Self::User => 2,
        }
    }

    /// Inverse of [`Self::as_u8`], the only thing that ever writes the flag.
    /// Explicitly exhaustive with a loud catch-all: a fourth variant that
    /// forgot this arm must be an obvious panic, never a silent "nobody asked
    /// to stop" that turns a cancel into a truncated answer.
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::None,
            1 => Self::Pressure,
            2 => Self::User,
            other => unreachable!("CancelReason::from_u8 fed a byte no as_u8 emits: {other}"),
        }
    }
}

thread_local! {
    static CANCEL: AtomicU8 = const { AtomicU8::new(0) };
}

/// Raises the cancel flag, keeping whichever reason outranks the other.
fn cancel_request(reason: CancelReason) {
    CANCEL.with(|f| {
        let _ = f.fetch_max(reason.as_u8(), Ordering::SeqCst);
    });
}

/// The current reason, or [`CancelReason::None`].
fn cancel_reason() -> CancelReason {
    CancelReason::from_u8(CANCEL.with(|f| f.load(Ordering::SeqCst)))
}

/// Clears the flag. Every path that reads the reason clears it on entry — the
/// stale-flag bug this fixes is documented at `warm_sync` below.
fn cancel_clear() {
    CANCEL.with(|f| f.store(0, Ordering::SeqCst));
}

/// Raises a memory-pressure cancel on the calling thread.
///
/// The mid-pass yield path. It must be called from the thread running
/// `generate`, because the flag `cancel_cb` reads is thread-local — the sensor
/// thread cannot raise it directly, which is why the front end polls the
/// sensor from inside the interrupt closure instead.
pub fn request_pressure_cancel() {
    cancel_request(CancelReason::Pressure);
}

/// True when the last stop was a memory-pressure yield rather than a user
/// interrupt. The caller uses it to decide whether to end the turn or to free
/// the session and come back.
#[must_use]
pub fn cancelled_by_pressure() -> bool {
    cancel_reason() == CancelReason::Pressure
}

/// Clears the cancel flag from outside the module.
///
/// **Ordering:** callers must free the session *before* calling this.
/// Reversed, a racing turn can start a generation against a session that is
/// about to be freed underneath it.
pub fn clear_cancel() {
    cancel_clear();
}

unsafe extern "C" fn cancel_cb(_ud: *mut std::os::raw::c_void) -> bool {
    cancel_reason() != CancelReason::None
}

/// `DS4_SESSION_SYNC_INTERRUPTED` (ds4.h): `ds4_session_sync` stopped because
/// the cancel callback fired, leaving a valid shorter KV prefix behind.
const SYNC_INTERRUPTED: std::os::raw::c_int = 2;

/// Error text for a sync that reports `SYNC_INTERRUPTED` without any caller
/// having asked for it — a stale cancel flag, not a failed prefill. Only used
/// on the fallthrough, so the message is specific rather than "failed".
fn sync_error(rc: std::os::raw::c_int, err: &[i8], what: &str) -> EngineError {
    if rc == SYNC_INTERRUPTED {
        EngineError::new(format!("{what} interrupted"))
    } else {
        EngineError::new(cstr_message(err, &format!("{what} failed")))
    }
}

/// Bridges ds4's C display-progress callback to the Rust event sink.
///
/// `base` is the count of cached tokens reused from the live KV prefix. The C
/// backend already reports absolute prompt positions, so `base` is the bar's
/// floor and the subtrahend for per-prefill throughput — never an offset added
/// to the reported position (see `PrefillProgress::from_absolute`).
struct ProgressCtx<'a> {
    on_event: &'a mut dyn FnMut(EngineEvent),
    interrupt: &'a dyn Fn() -> bool,
    start: std::time::Instant,
    base: i32,
    total: i32,
}

/// Whether a C progress event reports a prefill position.
///
/// The two hooks plank installs carry different event names — `prefill_chunk`
/// on the chunk hook, `prefill_display` on the display one — and both report an
/// *absolute* prompt position, which is what makes listening to both safe: a
/// duplicate report re-states a position rather than adding to one. Anything
/// else is filtered rather than trusted, because these callbacks are read as
/// positions and a future event with different units would silently drive the
/// prefill bar and its tok/s from the wrong number.
fn is_prefill_event(event: &str) -> bool {
    matches!(event, "prefill_chunk" | "prefill_display")
}

unsafe extern "C" fn progress_cb(
    ud: *mut std::os::raw::c_void,
    event: *const std::os::raw::c_char,
    cur: std::os::raw::c_int,
    _total: std::os::raw::c_int,
) {
    if ud.is_null() {
        return;
    }
    if !event.is_null() {
        // SAFETY: the C passes a static NUL-terminated event name.
        let name = unsafe { std::ffi::CStr::from_ptr(event) };
        if !name.to_str().is_ok_and(is_prefill_event) {
            return;
        }
    }
    // SAFETY: ud is the ProgressCtx pointer we installed for this sync call.
    let ctx = unsafe { &mut *ud.cast::<ProgressCtx>() };
    // Prefill runs inside ds4_session_sync, which only observes the cancel
    // callback's flag; relay the caller's interrupt here so Esc/Ctrl-C can
    // abort prefill, not just token generation.
    if (ctx.interrupt)() {
        cancel_request(CancelReason::User);
    }
    let secs = ctx.start.elapsed().as_secs_f64();
    let progress = PrefillProgress::from_absolute(ctx.base, cur, &mut ctx.total, secs);
    (ctx.on_event)(EngineEvent::Prefill(progress));
}

/// Decode rate measured from the warmup mark to now, or 0 when the pass never
/// reached the mark or produced too little after it to mean anything.
///
/// `mark` is the instant and token count at which the pass crossed
/// [`crate::engine::STEADY_WARMUP_SECS`]; `generated` is the count now.
fn steady_rate(mark: Option<(std::time::Instant, i32)>, generated: i32) -> f64 {
    // The span arithmetic is `rate_since`'s; what is specific to the steady rate
    // is the floor on how much has to have happened after the mark.
    match mark {
        Some((_, tokens_at)) if generated - tokens_at < STEADY_MIN_TOKENS => 0.0,
        mark => crate::engine::rate_since(mark, generated),
    }
}

/// Tokens a pass must produce *after* the warmup before its steady rate is
/// reported. A couple of tokens divided by a sliver of a second is noise.
const STEADY_MIN_TOKENS: i32 = 8;

/// Whether the engine is handed the vision encoder for this model.
///
/// The encoder GGUF is the selected engine's `vision` role (for the default
/// engine, `~/.plank/ds4vision.vision.gguf`) and is downloaded at startup when
/// the model can use it. It is passed only when the C would accept it: `ds4_engine_open`
/// fails outright when `vision_path` is set and the main GGUF is not the pinned
/// Vision-Exp checkpoint ("--vision requires ... the pinned `DeepSeek` V4 Flash
/// Vision-Exp model"), so a language-only or re-quantized `DeepSeek`
/// checkpoint must open with a null path and run text-only. Likewise for a
/// Qwen3.8-Flash-Next model: the DS4 encoder is not a Qwen encoder, and a Qwen
/// run is text-only until a Qwen encoder is wired up (the C branch ships a
/// separate `qwen38-vision` target). Either way the `view_image` tool refuses
/// at call time instead of the open failing.
fn model_supports_vision(family: crate::gguf::ModelFamily, path: &Path) -> bool {
    // Gemma and Flint never open on this engine; listed so neither can ever
    // read as `DeepSeek` here.
    !matches!(
        family,
        crate::gguf::ModelFamily::Qwen
            | crate::gguf::ModelFamily::Gemma
            | crate::gguf::ModelFamily::Flint
            | crate::gguf::ModelFamily::Inkling
    ) && crate::gguf::supports_vision(path)
}

/// Says at open time why the run is text-only, instead of letting the first
/// `view_image` call be the only symptom several turns into a session.
///
/// The engine loads the vision encoder best-effort: a missing or unreadable
/// GGUF leaves it text-only without failing the open, so this is the one place
/// that knows. Each cause gets its own line, because naming the encoder path
/// for a model plank deliberately never passed it to would report a failure to
/// read a file that was never opened.
fn report_text_only(
    family: crate::gguf::ModelFamily,
    model_supports_vision: bool,
    vision_path: Option<&Path>,
) {
    // Gemma and Flint never open on this engine (they are routed to
    // `GemmaEngine` and `FlintEngine`), so there is no DeepSeek encoder story
    // to tell.
    if matches!(
        family,
        crate::gguf::ModelFamily::Gemma
            | crate::gguf::ModelFamily::Flint
            | crate::gguf::ModelFamily::Inkling
    ) {
        return;
    }
    if family == crate::gguf::ModelFamily::Qwen {
        eprintln!("note: Qwen3.8 runs text-only in plank; view_image will be refused");
    } else if !model_supports_vision {
        eprintln!(
            "note: this checkpoint is not the DeepSeek V4 Flash Vision-Exp model, \
             so it runs text-only; view_image will be refused"
        );
    } else if let Some(vision_path) = vision_path {
        eprintln!(
            "warning: vision encoder not loaded from {}; view_image will be refused",
            vision_path.display()
        );
    } else {
        eprintln!(
            "note: no vision encoder is configured for this model (a bare --model path \
             gets none; an engine from engines.json supplies one), so it runs text-only; \
             view_image will be refused"
        );
    }
}

/// The companion files an open passed, labelled for a failure message. Each is
/// `None` when plank deliberately did not pass it, which
/// [`crate::gguf::file_detail`] reports as nothing rather than as absent.
fn companion_notes<'a>(
    mtp: Option<&'a Path>,
    vision: Option<&'a Path>,
) -> [(&'static str, Option<&'a Path>); 2] {
    [("mtp draft model", mtp), ("vision encoder", vision)]
}

/// Decides whether V4.1 expects an empty `system` message ahead of the tools
/// prompt, exactly as `agent_append_system_prompt` pushes one before the
/// rendered-chat tokenization. Gated on a non-empty `trusted` span so the
/// split path (`warm_append_system`, which passes `trusted_len` 0 for the
/// untrusted remainder) cannot emit a second one.
fn wants_empty_system(model_name: &str, trusted: &str) -> bool {
    !trusted.is_empty()
        && crate::sysprompt::ToolSyntax::for_model_name(model_name)
            == crate::sysprompt::ToolSyntax::Dsml41
}

/// Opens the engine, through `ds4_engine_create_with_gpu_config` when
/// `--gpu-vram`/`--gpu-devices` asked for multi-GPU placement (after printing
/// the C's layout line, as `ds4-agent` does), else `ds4_engine_open`.
///
/// # Errors
/// When the GPU options do not parse, or this core cannot place layers.
fn open_engine(
    engine: &mut *mut ffi::Ds4Engine,
    opts: &ffi::Ds4EngineOptions,
    tuning: &crate::config::EngineTuning,
) -> Result<i32, EngineError> {
    if tuning.gpu_placement_requested() {
        let placement =
            ffi::gpu_placement(tuning.gpu_vram.as_deref(), tuning.gpu_devices.as_deref())
                .map_err(EngineError::new)?;
        if let ffi::GpuPlacement::Gpus { config, layout } = placement {
            if !layout.is_empty() {
                eprintln!("plank: {layout}");
            }
            // SAFETY: opts, its CStrings and config outlive the call; engine
            // is a valid out-pointer.
            return Ok(unsafe { ffi::ds4_engine_open_on_gpus(engine, opts, &config) });
        }
    }
    // SAFETY: opts and its CStrings outlive the call; engine is a valid out-ptr.
    Ok(unsafe { ffi::ds4_engine_open(engine, opts) })
}

impl Ds4Model {
    /// Opens a model file with the given backend, context size, and tuning
    /// knobs (`--mtp`, `--ssd-streaming`, steering, ...).
    ///
    /// # Errors
    /// Returns [`EngineError`] if the model fails to load.
    #[allow(clippy::too_many_lines)] // one linear open sequence; each step is commented
    pub fn open(
        model_path: impl AsRef<Path>,
        backend: ffi::Ds4Backend,
        ctx_size: i32,
        n_threads: i32,
        power_percent: i32,
        tuning: &crate::config::EngineTuning,
    ) -> Result<Self, EngineError> {
        ffi::check_backend(backend).map_err(EngineError::new)?;
        local_inference_engine::metal::set_source_env();
        let path = model_path.as_ref();
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| EngineError::new("model path contains a NUL byte"))?;
        let c_opt_path = |p: Option<&Path>, what: &str| -> Result<Option<CString>, EngineError> {
            p.map(|p| {
                CString::new(p.to_string_lossy().as_bytes())
                    .map_err(|_| EngineError::new(format!("{what} path contains a NUL byte")))
            })
            .transpose()
        };
        // Every family the probe can now report is one this build serves; the
        // refusal that used to sit here existed only for Qwen.
        let family = crate::gguf::family_of(path);
        let mtp_path = mtp_companion(family, tuning.mtp_path.as_deref());
        let c_mtp = c_opt_path(mtp_path, "mtp model")?;
        let c_steering = c_opt_path(tuning.dir_steering_file.as_deref(), "dir-steering file")?;
        // The encoder the selected engine declares, passed only to a model
        // that can take one: the engine refuses to open any other checkpoint
        // with an encoder attached, and only on a GPU backend: the CPU path
        // has no encoder and refuses one ("vision requires --metal, --cuda").
        let model_supports_vision =
            backend != ffi::Ds4Backend::Cpu && model_supports_vision(family, path);
        let vision_path = tuning
            .vision_path
            .as_deref()
            .filter(|_| model_supports_vision);
        let c_vision = c_opt_path(vision_path, "vision encoder")?;
        let as_ptr = |c: &Option<CString>| c.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());
        let opts = ffi::Ds4EngineOptions {
            model_path: c_path.as_ptr(),
            mtp_path: as_ptr(&c_mtp),
            vision_path: as_ptr(&c_vision),
            backend,
            n_threads,
            context_size: ctx_size,
            prefill_chunk: tuning.prefill_chunk,
            mtp_draft_tokens: tuning.mtp_draft_tokens,
            mtp_margin: tuning.mtp_margin,
            // Ignored by the engine unless `_set` below is true, in which case
            // it picks its own backend-dependent default. Passing a placeholder
            // beats mirroring a number that upstream retunes.
            dspark_confidence_threshold: tuning.mtp_confidence.unwrap_or(0.0),
            directional_steering_file: as_ptr(&c_steering),
            expert_profile_path: std::ptr::null(),
            directional_steering_attn: tuning.dir_steering_attn,
            // A loaded vector is never opened at zero (see `STEER_OFF`), so
            // a launch that preloads a direction for `/steer` still uploads it.
            directional_steering_ffn: if c_steering.is_some() {
                c_scale(tuning.dir_steering_ffn)
            } else {
                tuning.dir_steering_ffn
            },
            power_percent,
            ssd_streaming_cache_experts: tuning.ssd_streaming_cache_experts,
            ssd_streaming_cache_bytes: tuning.ssd_streaming_cache_bytes,
            ssd_streaming_full_layers: 0,
            ssd_streaming_preload_experts: tuning.ssd_streaming_preload_experts,
            simulate_used_memory_bytes: tuning.simulate_used_memory_bytes,
            warm_weights: tuning.warm_weights,
            quality: tuning.quality,
            // One switch, two mechanisms. `--mtp` means "predict more than
            // one token per step", and the engine option that does it differs
            // by family: DeepSeek speculates from a separate DSpark draft
            // checkpoint (`dspark`), Qwen3.8 from the MTP block inside its own
            // main GGUF (`glm_mtp`, which `qwen4_graph_alloc` reads at open).
            //
            // Gating matters, it is not tidiness: `dspark` with no `mtp_path`
            // is a hard error in the C ("--dspark requires --mtp-model FILE"),
            // and a Qwen run has no `mtp_path` by construction — its companion
            // went to `ple_path`. Leaving both ungated meant Qwen could not
            // load at all with speculation at its default-on.
            glm_mtp: tuning.mtp && family == crate::gguf::ModelFamily::Qwen,
            glm_mtp_timing: false,
            dspark: tuning.mtp && family == crate::gguf::ModelFamily::Ds4,
            dspark_strict: tuning.mtp_strict && family == crate::gguf::ModelFamily::Ds4,
            // Keep the C's default: greedily verified draft commits, not exact
            // stochastic p/q acceptance.
            dspark_exact_sampling: false,
            dspark_confidence_threshold_set: tuning.mtp_confidence.is_some(),
            cuda_tensor_parallel: false,
            ssd_streaming: tuning.ssd_streaming,
            ssd_streaming_cold: tuning.ssd_streaming_cold,
            ssd_streaming_full_layers_set: false,
            inspect_only: false,
            placement_ctx_hint: ctx_size,
            placement_session_count_hint: 0,
            share_session_prefill_workspace: false,
            first_token_test: false,
            metal_graph_test: false,
            load_slice: false,
            load_layer_start: 0,
            load_layer_end: 0,
            load_output: false,
            distributed: ffi::Ds4DistributedOptions::default(),
            tp: ffi::Ds4TpOptions::default(),
        };
        let mut engine: *mut ffi::Ds4Engine = std::ptr::null_mut();
        let rc = open_engine(&mut engine, &opts, tuning)?;
        if rc != 0 || engine.is_null() {
            // Everything the message can establish without the engine lives in
            // `gguf`, which is always compiled and so CI-tested; this side
            // supplies only what is FFI-shaped.
            let vision = vision_path;
            return Err(EngineError::new(crate::gguf::open_failure_detail(
                &crate::gguf::OpenAttempt {
                    path,
                    rc,
                    engine_null: engine.is_null(),
                    family,
                    backend: &format!("{backend:?}"),
                    ctx_size,
                    companions: &companion_notes(mtp_path, vision),
                    metal_kernels_missing: local_inference_engine::metal::kernels_missing(),
                },
            )));
        }
        // SAFETY: `engine` is non-null and valid, checked just above.
        if !unsafe { ffi::ds4_engine_has_vision(engine) } {
            report_text_only(family, model_supports_vision, vision_path);
        }
        Ok(Self {
            engine,
            ctx_size,
            count_overhead: AtomicI32::new(-1),
            warm: Mutex::new(None),
            steering: Mutex::new(steering_key(
                tuning.dir_steering_file.as_deref(),
                tuning.dir_steering_attn,
            )),
            steering_ffn0: tuning.dir_steering_ffn,
            steer_from_user: tuning.dir_steering_from_user,
            eos_after_assistant: ends_assistant_with_eos(family),
        })
    }

    /// Opens a shared model and warms the system-prompt prefix once, capturing
    /// it so [`ModelHandle::spawn`] can restore it into each fresh session
    /// without a cold prefill (design §6). Returns the `Arc` the host holds.
    ///
    /// # Errors
    /// Returns [`EngineError`] if the model fails to load or warm.
    ///
    /// # Panics
    /// Panics if the warm-snapshot mutex is poisoned (a prior panic while it was
    /// held) — impossible during single-threaded bootstrap.
    pub fn open_shared(
        model_path: impl AsRef<Path>,
        backend: ffi::Ds4Backend,
        ctx_size: i32,
        n_threads: i32,
        power_percent: i32,
        tuning: &crate::config::EngineTuning,
        system: &str,
    ) -> Result<Arc<Self>, EngineError> {
        let model = Arc::new(Self::open(
            model_path,
            backend,
            ctx_size,
            n_threads,
            power_percent,
            tuning,
        )?);
        // Warm on a throwaway bootstrap session, then capture its KV.
        let mut boot = Ds4Session::from_model(Arc::clone(&model));
        boot.warm_reset(system)?;
        boot.warm_sync(&mut |_| {})?;
        let session = boot.ensure_session()?;
        let snap = SessionSnapshot::capture(session)?;
        *model.warm.lock().unwrap() = Some(snap);
        Ok(model)
    }

    /// Creates a fresh FFI session over the shared weights with a context
    /// window of `ctx_size` tokens (design §7, v2 per-client sizing). `ctx_size`
    /// is clamped to `[1, self.ctx_size]` so a session never over-books the
    /// model's configured maximum.
    fn create_session(&self, ctx_size: i32) -> Result<*mut ffi::Ds4Session, EngineError> {
        let ctx_size = ctx_size.clamp(1, self.ctx_size.max(1));
        let mut session: *mut ffi::Ds4Session = std::ptr::null_mut();
        // SAFETY: engine valid; session is a valid out-ptr.
        //
        // Wrapped because the C announces its DSpark capture configuration on
        // stderr on every session creation — startup, `/clear`, each aside and
        // sub-agent — which lands in the middle of the user's screen. Only that
        // line is dropped; anything else the call prints still comes through.
        let rc = crate::stderrline::without_ds4_chatter(|| unsafe {
            ffi::ds4_session_create(&raw mut session, self.engine, ctx_size)
        });
        if rc != 0 || session.is_null() {
            return Err(EngineError::new("failed to create session"));
        }
        Ok(session)
    }

    /// The direction a session created now loads ([`Self::steering`]).
    fn current_steering(&self) -> Option<SteeringKey> {
        self.steering
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Model name reported by the engine.
    #[must_use]
    pub fn model_name(&self) -> String {
        // SAFETY: engine is valid; the returned pointer is a static C string.
        let p = unsafe { ffi::ds4_engine_model_name(self.engine) };
        if p.is_null() {
            return String::new();
        }
        // SAFETY: p is a valid NUL-terminated string owned by the engine.
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }

    /// Tokenizes `text` as the content of a single user message, returning the
    /// full templated length (chat begin + role wrapper + content).
    fn templated_len(&self, text: &str) -> Option<i32> {
        let content = CString::new(text).ok()?;
        let mut tokens = Ds4TokensGuard::new();
        // SAFETY: engine and tokens are valid; role/content outlive the calls.
        unsafe {
            ffi::ds4_chat_begin(self.engine, tokens.as_mut_ptr());
            ffi::ds4_chat_append_message(
                self.engine,
                tokens.as_mut_ptr(),
                c"user".as_ptr(),
                content.as_ptr(),
            );
        }
        Some(tokens.len())
    }

    /// Builds chat-template tokens for the system prompt alone (no assistant
    /// prefix), used to warm and checkpoint the KV cache.
    fn build_system_tokens(
        &self,
        system: &str,
        trusted_len: usize,
        think: ThinkMode,
    ) -> Ds4TokensGuard {
        let mut tokens = Ds4TokensGuard::new();
        // SAFETY: engine and tokens are valid for the whole build.
        unsafe { ffi::ds4_chat_begin(self.engine, tokens.as_mut_ptr()) };
        self.append_effort_prefix(&mut tokens, think);
        self.append_system_text(&mut tokens, system, trusted_len);
        tokens
    }

    /// Appends a system prompt, split at `trusted_len` into a control-text
    /// prefix and plain content — the C's `agent_append_system_prompt`.
    ///
    /// The prefix goes through `ds4_tokenize_rendered_chat`, which maps the
    /// literal `｜DSML｜` in the prompt's examples (and `<think>`, and the turn
    /// markers) onto their real vocabulary tokens. The model was trained with
    /// `｜DSML｜` as one atomic token; spelling it out as BPE pieces is what the
    /// model then reproduces, letter by letter, and occasionally corrupts —
    /// `<｜DSinvoke name="bash">` in `repro-1785754509.md`.
    ///
    /// The remainder is deliberately *not* given that treatment. It holds MCP
    /// schemas and `-sys` text, and a `<｜User｜>` in either must stay inert
    /// prose rather than become a real turn boundary. `trusted_len` is clamped
    /// and snapped to a character boundary, so a stale or wrong value can only
    /// ever shrink the trusted span, never leak untrusted bytes into it.
    fn append_system_text(&self, tokens: &mut Ds4TokensGuard, system: &str, trusted_len: usize) {
        let split = (0..=trusted_len.min(system.len()))
            .rev()
            .find(|&i| system.is_char_boundary(i))
            .unwrap_or(0);
        let (trusted, plain) = system.split_at(split);
        if wants_empty_system(&self.model_name(), trusted)
            && let (Ok(role), Ok(empty)) = (CString::new("system"), CString::new(""))
        {
            // SAFETY: engine and tokens valid; strings outlive the call.
            unsafe {
                ffi::ds4_chat_append_message(
                    self.engine,
                    tokens.as_mut_ptr(),
                    role.as_ptr(),
                    empty.as_ptr(),
                );
            }
        }
        if !trusted.is_empty()
            && let Ok(text) = CString::new(trusted)
        {
            // SAFETY: engine and tokens valid; text outlives the call.
            unsafe {
                ffi::ds4_tokenize_rendered_chat(self.engine, text.as_ptr(), tokens.as_mut_ptr());
            }
        }
        if !plain.is_empty()
            && let (Ok(role), Ok(content)) = (CString::new("system"), CString::new(plain))
        {
            // SAFETY: role/content strings outlive the call.
            unsafe {
                ffi::ds4_chat_append_message(
                    self.engine,
                    tokens.as_mut_ptr(),
                    role.as_ptr(),
                    content.as_ptr(),
                );
            }
        }
    }

    /// Chat-template preamble tokens emitted by `ds4_chat_begin` (BOS / opening
    /// template), prepended once ahead of the first message. Folded into the
    /// first span of the token transcript so the buffer is self-contained.
    fn begin_tokens(&self, think: ThinkMode) -> Vec<i32> {
        let mut tokens = Ds4TokensGuard::new();
        // SAFETY: engine and tokens are valid for the call.
        unsafe { ffi::ds4_chat_begin(self.engine, tokens.as_mut_ptr()) };
        self.append_effort_prefix(&mut tokens, think);
        tokens.to_vec()
    }

    /// Appends the level's effort preamble ([`ThinkMode::effort_prefix`]), or
    /// nothing when the level has none.
    ///
    /// The preamble is plain text with no role wrapper, so its position is
    /// load-bearing: immediately after the `ds4_chat_begin` preamble and ahead
    /// of the system message, which is where the C puts it — both in
    /// `encode_chat_prompt` (tokenized straight before the system text) and in
    /// the REPL's `repl_chat_apply_max_prefix` (inserted at transcript index 1,
    /// past the BOS). Folding it into the system *string* instead would place
    /// it after the system role marker and diverge.
    ///
    /// Every level but `Low` goes through the C's own
    /// `ds4_chat_append_think_prefix` — the same call
    /// `agent_worker_build_system_tokens` makes — so the tokens stay
    /// byte-identical to the reference and the family decides the spelling: the
    /// V4 max-effort text, or V4.1's `Reasoning Effort: N` system line. It
    /// appends nothing for the modes that carry no preamble, which is why it is
    /// safe to call unconditionally. `Low`, which the C does not have, is
    /// tokenized here from [`crate::engine::THINK_LOW_PREFIX`] through the same
    /// rendered-chat tokenizer the C symbol uses internally — but only on a
    /// family without a native effort knob
    /// ([`crate::engine::injects_low_preamble`]); on one with a knob the C's
    /// own `Reasoning Effort: 25` line is the whole of what `Low` emits.
    fn append_effort_prefix(&self, tokens: &mut Ds4TokensGuard, think: ThinkMode) {
        if think == ThinkMode::Low {
            // Plank's invented brief-reasoning prose, but only on a family with
            // no effort dial of its own: where the model has one, the
            // `Reasoning Effort: 25` line below says the same thing in the
            // model's own trained vocabulary, and stacking plank prose on top
            // of it is exactly the prompt-mangling this avoids
            // (`engine::injects_low_preamble`).
            if crate::engine::injects_low_preamble(think, &self.model_name()) {
                tokens.push_all(&self.tokenize_rendered(crate::engine::THINK_LOW_PREFIX));
            }
            // `Low` has no dedicated C think mode, so it is `HIGH` at the FFI
            // boundary (`ds4_think`) — and the C's own DeepSeek V4.1 effort
            // text defaults `HIGH` to 75, indistinguishable from `Medium`. Ask
            // for the explicit low effort level instead: on V4.1 this appends
            // `Reasoning Effort: 25 ...` right after plank's own preamble
            // above, restoring `low < medium < max`; on every other family
            // `chat_push_think_prefix`'s family switch has no branch for a
            // plain numeric level (the GLM/DeepSeek41 arms return NULL for it,
            // and the non-effort-text `else` arm only fires for `MAX`), so the
            // call is a byte-for-byte no-op there.
            // SAFETY: engine and tokens are valid for the call.
            unsafe {
                ffi::ds4_chat_append_think_prefix(
                    self.engine,
                    tokens.as_mut_ptr(),
                    ds4_think(ThinkMode::Level(crate::engine::THINK_LOW_EFFORT_LEVEL)),
                );
            }
            return;
        }
        // SAFETY: engine and tokens are valid for the call.
        unsafe {
            ffi::ds4_chat_append_think_prefix(self.engine, tokens.as_mut_ptr(), ds4_think(think));
        }
    }

    /// The chat-template tokens for one message (role wrapper + content),
    /// independent of surrounding context — the ds4 template concatenates
    /// per-message, so a message's tokens are the delta `ds4_chat_append_message`
    /// adds. Isolated here by appending after a `ds4_chat_begin` and returning
    /// only the bytes past the preamble.
    fn message_tokens(&self, role: &str, content: &str) -> Vec<i32> {
        let (Ok(c_role), Ok(c_content)) = (CString::new(role), CString::new(content)) else {
            return Vec::new();
        };
        let mut tokens = Ds4TokensGuard::new();
        // SAFETY: engine/tokens valid; strings outlive the calls.
        unsafe {
            ffi::ds4_chat_begin(self.engine, tokens.as_mut_ptr());
            let base = usize::try_from(tokens.len()).unwrap_or(0);
            ffi::ds4_chat_append_message(
                self.engine,
                tokens.as_mut_ptr(),
                c_role.as_ptr(),
                c_content.as_ptr(),
            );
            tokens.slice_from(base).to_vec()
        }
    }

    /// The chat-template tokens for one multimodal message (role wrapper +
    /// text/image interleaved content), plus the vision span recording where
    /// the image tokens sit relative to the returned delta.
    ///
    /// Mirrors `message_tokens` but calls `ds4_chat_append_multimodal_message`
    /// instead of `ds4_chat_append_message`. `text_parts` has `images.len() + 1`
    /// entries; the image tokens are inserted between consecutive parts. The
    /// role is `"user"` for image-carrying observations (GLM grounds image
    /// tokens in user turns, matching the C agent).
    ///
    /// `None` when the C refuses the message (an invalid embedding, a model
    /// without vision): the failure is logged and the caller tokenizes the
    /// section as plain text instead, so the observation still reaches the
    /// model without its image (upstream `e1711c2`).
    ///
    /// # Panics
    /// Panics if `text_parts.len() != images.len() + 1`.
    fn multimodal_message_tokens(
        &self,
        role: &str,
        text_parts: &[&str],
        images: &[crate::engine::VisionEmbedding],
    ) -> Option<(Vec<i32>, Vec<ffi::Ds4VisionSpan>)> {
        assert_eq!(
            text_parts.len(),
            images.len() + 1,
            "text_parts must have images.len() + 1 entries",
        );
        let c_role = CString::new(role).unwrap_or_default();
        let c_parts: Vec<CString> = text_parts
            .iter()
            .map(|s| CString::new(*s).unwrap_or_default())
            .collect();
        let c_part_ptrs: Vec<*const std::os::raw::c_char> =
            c_parts.iter().map(|c| c.as_ptr()).collect();
        // Build FFI embeddings from the owned data. `ds4_prompt_append_vision`
        // *moves* each `data` pointer into the output span rather than copying
        // the floats, and the span is later released with
        // `ds4_vision_embedding_free` (a plain `free`) — so each embedding must
        // carry its own `malloc`'d copy. Handing it `img.data`'s pointer would
        // have the C free a Rust `Vec` allocation the `Vec` frees too.
        let mut ffi_embeddings: Vec<ffi::Ds4VisionEmbedding> = images
            .iter()
            .map(|img| ffi::Ds4VisionEmbedding {
                data: crate::cbuf::malloc_copy_f32(&img.data),
                token_count: img.token_count,
                layout: img.layout,
                grid_width: img.grid_width,
                grid_height: img.grid_height,
                width: img.width,
                height: img.height,
                content_width: img.content_width,
                content_height: img.content_height,
                fingerprint: img.fingerprint,
            })
            .collect();
        let mut spans: Vec<ffi::Ds4VisionSpan> = (0..images.len())
            .map(|_| ffi::Ds4VisionSpan::default())
            .collect();
        let mut err = [0_i8; 256];
        let mut tokens = Ds4TokensGuard::new();
        // SAFETY: engine/tokens valid; strings outlive the call. Each
        // embedding's `data` is a `malloc`'d buffer this call takes ownership
        // of: on success it is moved into the matching span (and the source
        // zeroed), on failure it stays with `ffi_embeddings`. Either way the
        // sweep below frees exactly what no span owns.
        unsafe {
            ffi::ds4_chat_begin(self.engine, tokens.as_mut_ptr());
            let base = usize::try_from(tokens.len()).unwrap_or(0);
            let rc = ffi::ds4_chat_append_multimodal_message(
                self.engine,
                tokens.as_mut_ptr(),
                c_role.as_ptr(),
                c_part_ptrs.as_ptr(),
                ffi_embeddings.as_mut_ptr(),
                images.len(),
                spans.as_mut_ptr(),
                err.as_mut_ptr(),
                err.len(),
            );
            // Whatever the outcome, no embedding this function still holds is
            // owned by a returned span: success zeroes every entry, and a
            // partial failure moves the already-appended ones back into
            // `ffi_embeddings` and zeroes those spans. Freeing all of them is
            // therefore correct on both paths, and a no-op for zeroed entries.
            for emb in &mut ffi_embeddings {
                ffi::ds4_vision_embedding_free(&raw mut *emb);
            }
            if rc != 0 {
                let delta = tokens.slice_from(base).to_vec();
                // Adjust each span's token_start to be relative to the delta
                // (subtract base), matching how message_tokens returns only the
                // delta past the preamble.
                for span in &mut spans {
                    span.token_start = span
                        .token_start
                        .saturating_sub(u32::try_from(base).unwrap_or(0));
                }
                return Some((delta, spans));
            }
        };
        crate::errlog::log_error(
            "vision",
            &format!(
                "multimodal append failed, image dropped: {}",
                cstr_message(&err, "no detail")
            ),
        );
        None
    }

    /// The tokens for a system message, split at `trusted_len` — the delta
    /// [`Self::append_system_text`] contributes past `prefix` (or the opening
    /// preamble for the first message), isolated the same way
    /// [`Self::message_tokens`] isolates a message's. V4.1 decides whether to
    /// emit a system marker by inspecting the preceding tokens, so tokenizing in
    /// an empty buffer inserts a duplicate after the effort prefix.
    fn system_message_tokens(
        &self,
        prefix: Option<&[i32]>,
        think: ThinkMode,
        system: &str,
        trusted_len: usize,
    ) -> Vec<i32> {
        let mut tokens = Ds4TokensGuard::new();
        if let Some(prefix) = prefix {
            tokens.push_all(prefix);
        } else {
            tokens.push_all(&self.begin_tokens(think));
        }
        let base = usize::try_from(tokens.len()).unwrap_or(0);
        self.append_system_text(&mut tokens, system, trusted_len);
        tokens.slice_from(base).to_vec()
    }

    /// The assistant-prefix tokens for the given think mode (the `<assistant>`
    /// opening the model generates after). Used both to open a live generation
    /// prompt and, captured, as the head of a stored reply span.
    fn assistant_prefix_tokens(&self, think: ThinkMode) -> Vec<i32> {
        let mut tokens = Ds4TokensGuard::new();
        // SAFETY: engine and tokens valid.
        unsafe {
            ffi::ds4_chat_append_assistant_prefix(
                self.engine,
                tokens.as_mut_ptr(),
                ds4_think(think),
            );
        }
        tokens.to_vec()
    }

    /// Raw detokenized bytes for one token. Byte-level BPE splits multi-byte
    /// characters across tokens, so a single token's bytes may not be valid
    /// UTF-8 — decode across tokens with [`Utf8Stream`], never per token.
    fn token_bytes(&self, token: i32) -> Vec<u8> {
        let mut len: usize = 0;
        // SAFETY: engine valid; len is a valid out-ptr.
        let p = unsafe { ffi::ds4_token_text(self.engine, token, &raw mut len) };
        if p.is_null() {
            return Vec::new();
        }
        // SAFETY: p points to len bytes owned by us; we copy then free.
        let bytes = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), len) }.to_vec();
        // SAFETY: p was allocated by ds4_token_text for the caller to free.
        unsafe { libc::free(p.cast()) };
        bytes
    }

    /// Tokenizes already-rendered chat text, so control strings map to their
    /// special tokens (`</think>` becomes one token, not seven pieces).
    /// Empty when `text` contains a NUL.
    fn tokenize_rendered(&self, text: &str) -> Vec<i32> {
        let Ok(c) = CString::new(text) else {
            return Vec::new();
        };
        let mut tokens = Ds4TokensGuard::new();
        // SAFETY: engine and tokens are valid; `c` outlives the call.
        unsafe { ffi::ds4_tokenize_rendered_chat(self.engine, c.as_ptr(), tokens.as_mut_ptr()) };
        tokens.to_vec()
    }

    /// Approximate token count of `text`, excluding chat-template overhead.
    #[must_use]
    pub fn count_tokens(&self, text: &str) -> i32 {
        if self.count_overhead.load(Ordering::Relaxed) < 0 {
            self.count_overhead.store(
                self.templated_len("").unwrap_or(-1).max(-1),
                Ordering::Relaxed,
            );
        }
        let overhead = self.count_overhead.load(Ordering::Relaxed);
        match (overhead, self.templated_len(text)) {
            (o, Some(len)) if o >= 0 => (len - o).max(0),
            // NUL bytes (or a failed overhead probe) fall back to the estimate.
            _ => i32::try_from(text.len() / 4).unwrap_or(i32::MAX),
        }
    }
}

impl Drop for Ds4Model {
    fn drop(&mut self) {
        // SAFETY: engine was opened by us and not yet closed.
        unsafe { ffi::ds4_engine_close(self.engine) };
    }
}

impl ModelHandle for Ds4Model {
    fn spawn(self: Arc<Self>, ctx_size: i32) -> Result<Box<dyn HostSession>, EngineError> {
        // Fresh session over the shared weights, warmed from the captured
        // system-prompt snapshot so attach never cold-prefills it (§6). The
        // host clamps `ctx_size` to the model range; `create_session` re-clamps.
        let session = self.create_session(ctx_size)?;
        if let Some(warm) = self.warm.lock().unwrap().as_ref()
            && let Err(e) = warm.restore(session)
        {
            // SAFETY: session was just created by us and not yet freed.
            unsafe { ffi::ds4_session_free(session) };
            return Err(e);
        }
        let mut inner = Ds4Session {
            model: Arc::clone(&self),
            session,
            transcript: TokenTranscript::new(),
            warm_tokens: Ds4TokensGuard::new(),
            think: ThinkMode::default(),
            trusted_system_len: 0,
            reopened: false,
            steering: self.current_steering(),
            steering_ffn: self.steering_ffn0,
            steer_held: false,
            pending_images: Vec::new(),
            vision_spans: Vec::new(),
            #[cfg(ds4_engine)]
            decide_session: None,
            #[cfg(ds4_engine)]
            decide_letters: Vec::new(),
            #[cfg(ds4_engine)]
            decide_letters_tried: false,
        };
        #[cfg(ds4_engine)]
        inner.init_decide_letters();
        inner.reconcile_steering();
        Ok(Box::new(Ds4HostSession {
            inner,
            pending: None,
            active: None,
        }))
    }

    fn model_name(&self) -> String {
        Ds4Model::model_name(self)
    }

    fn ctx_size(&self) -> i32 {
        self.ctx_size
    }

    fn count_tokens(&self, text: &str) -> i32 {
        Ds4Model::count_tokens(self, text)
    }
}

/// Loaded ds4 session: one live FFI session (its private KV suffix + cursor)
/// over a shared [`Ds4Model`]. Implements [`Engine`] for the single-owner path.
///
/// The session is kept alive across turns so `ds4_session_sync` reuses the
/// cached KV prefix (the constant system prompt and any unchanged earlier
/// turns) and only evaluates the new suffix each turn.
#[derive(Debug)]
pub struct Ds4Session {
    model: Arc<Ds4Model>,
    session: *mut ffi::Ds4Session,
    /// Append-only token transcript — the source of truth for this session's
    /// prompt prefix, mirroring the C's `w->transcript` (issue #58). Each turn
    /// reconciles the UI's rendered transcript against it structurally (keep the
    /// matching span prefix verbatim, retokenize the divergent tail) instead of
    /// re-templating from text. Persisted with the KV in `get_kv`/`set_kv` so a
    /// resumed session keeps full prefix reuse.
    transcript: TokenTranscript,
    /// Cumulative token buffer for an in-progress warm walk (`warm_reset` /
    /// `warm_sync`). Empty outside a walk.
    warm_tokens: Ds4TokensGuard,
    /// Reasoning level for prompts built from here on. Only the levels carrying
    /// an effort preamble ([`ThinkMode::effort_prefix`]) change the prompt
    /// *prefix*, so `set_think_mode` drops the token transcript exactly when the
    /// preamble changes.
    think: ThinkMode,
    /// Byte length of the system prompt's trusted, control-text prefix; see
    /// [`Engine::set_trusted_system_prefix`]. Zero means "tokenize all of it as
    /// plain content", the safe default.
    trusted_system_len: usize,
    /// Whether the last [`build_prompt`](Self::build_prompt) re-opened the
    /// trailing assistant message, so the reply it prompts is recorded as a
    /// continuation of that span rather than with a prefix of its own.
    reopened: bool,
    /// The direction this session's C session was created with or switched
    /// to, as KV key material; `None` when it has no vector.
    steering: Option<SteeringKey>,
    /// FFN directional-steering scale in force for tokens evaluated from here
    /// on, mirrored in Rust because the C exposes it only on a *live* session
    /// and this one is created lazily: a `/steer` before the first prefill has
    /// nowhere to write yet, so it lands here and `ensure_session` applies it.
    steering_ffn: f32,
    /// Whether the C's live FFN scale is currently held at zero for the prompt
    /// prefill (`--dir-steering-from user`). While set, `steering_ffn` above
    /// is the *target* the next `generate` arms, not what the C holds.
    steer_held: bool,
    /// Image embeddings carried by the current transcript, each paired with the
    /// section text it belongs to. Set by [`Engine::set_pending_images`] before
    /// `generate`; consumed by [`reconcile`](Self::reconcile) to append image
    /// tokens via `ds4_chat_append_multimodal_message`.
    pending_images: Vec<(String, crate::engine::VisionImage)>,
    /// Vision spans recording where image tokens sit in the token buffer, filled
    /// by `reconcile` and consumed by `generate` to call
    /// `ds4_session_sync_multimodal`.
    vision_spans: Vec<ffi::Ds4VisionSpan>,
    /// Lazily created session used only for System-1 decisions
    /// (`Engine::decide`). Separate from `session` on purpose: a decision
    /// evaluates a question suffix, and doing that on the live session would
    /// disturb state guarded by the prefix fingerprints and the KV ladder.
    /// `None` until the first decision.
    #[cfg(ds4_engine)]
    decide_session: Option<*mut ffi::Ds4Session>,
    /// The single token each answer letter tokenizes to, in
    /// [`crate::decide::LETTERS`] order. Empty when the family does not give
    /// every letter exactly one token, which switches the whole capability
    /// off. Populated eagerly at construction (`spawn`/`from_model`), not
    /// lazily from inside `decide`, so `supports_decide` — which only reads
    /// this — is accurate before `decide` is ever called (see
    /// `init_decide_letters`).
    #[cfg(ds4_engine)]
    decide_letters: Vec<i32>,
    /// Whether [`Ds4Session::init_decide_letters`] has already probed the
    /// letters, so an unsupported family is not re-tokenized on every call.
    #[cfg(ds4_engine)]
    decide_letters_tried: bool,
}

/// Back-compatible alias: the single-owner engine callers used before the split
/// (design §3 — today's path is a `Ds4Session` over a solely-owned model).
pub type Ds4Engine = Ds4Session;

// SAFETY: the session is used single-threaded (the agent turn loop, or the
// host's one GPU thread). It owns the FFI session and frees it on drop; the
// model is shared read-only behind an `Arc`. Send lets it move into the boxed
// trait object.
unsafe impl Send for Ds4Session {}

impl Ds4Session {
    /// Opens a solely-owned model and returns a session over it — the
    /// single-owner path, behavior-identical to the pre-split engine.
    ///
    /// # Errors
    /// Returns [`EngineError`] if the model fails to load.
    pub fn open(
        model_path: impl AsRef<Path>,
        backend: ffi::Ds4Backend,
        ctx_size: i32,
        n_threads: i32,
        power_percent: i32,
        tuning: &crate::config::EngineTuning,
    ) -> Result<Self, EngineError> {
        let model = Ds4Model::open(
            model_path,
            backend,
            ctx_size,
            n_threads,
            power_percent,
            tuning,
        )?;
        Ok(Self::from_model(Arc::new(model)))
    }

    /// Wraps a shared model in a session whose FFI session is created lazily.
    #[must_use]
    pub fn from_model(model: Arc<Ds4Model>) -> Self {
        let mut session = Self {
            steering: model.current_steering(),
            steering_ffn: model.steering_ffn0,
            steer_held: false,
            model,
            session: std::ptr::null_mut(),
            transcript: TokenTranscript::new(),
            warm_tokens: Ds4TokensGuard::new(),
            think: ThinkMode::default(),
            trusted_system_len: 0,
            reopened: false,
            pending_images: Vec::new(),
            vision_spans: Vec::new(),
            #[cfg(ds4_engine)]
            decide_session: None,
            #[cfg(ds4_engine)]
            decide_letters: Vec::new(),
            #[cfg(ds4_engine)]
            decide_letters_tried: false,
        };
        #[cfg(ds4_engine)]
        session.init_decide_letters();
        session
    }

    /// Forks this session: a sibling over the *same* weights, pre-loaded with
    /// this session's KV and token transcript, which then diverges
    /// independently (`docs/SESSION-CLONE-DESIGN.md` §5).
    ///
    /// This is the local form of the clone primitive. It needs no
    /// [`EngineHost`](crate::host::EngineHost): a `Ds4Session` already holds an
    /// `Arc<Ds4Model>`, so the sibling shares the loaded weights and Metal
    /// queue and costs only its own KV. The interactive agent can therefore
    /// fork its live session directly, without being host-backed.
    ///
    /// Capture is non-destructive — `self` is left exactly as it was, cursor
    /// included — so the caller keeps generating on it. The two sessions share
    /// nothing mutable afterwards.
    ///
    /// Cost is one full KV allocation for the fork's lifetime, plus the
    /// serialize/restore round trip. Callers that fork per aside should drop
    /// the sibling as soon as it has answered.
    ///
    /// # Errors
    /// Returns [`EngineError`] if this session has no live KV to capture, or if
    /// the sibling cannot be created or loaded.
    pub fn fork(&mut self) -> Result<Self, EngineError> {
        let bytes = self
            .capture_bytes()
            .ok_or_else(|| EngineError::new("cannot fork a session with no live KV"))?;
        let mut sibling = Self::from_model(Arc::clone(&self.model));
        sibling.load_bytes(&bytes)?;
        Ok(sibling)
    }

    /// Forks this session into a *sliceable* one: a [`HostSession`] carrying
    /// this session's KV and transcript, ready to hand to
    /// [`SliceRunner`](crate::slice::SliceRunner).
    ///
    /// This is the bridge that lets a plain interactive `Ds4Session` fan out.
    /// [`fork`](Self::fork) gives a sibling that generates all-or-nothing;
    /// wrapping it in [`Ds4HostSession`] gives one that generates in resumable
    /// K-token slices, which is what interleaving several of them requires.
    ///
    /// # Errors
    /// Returns [`EngineError`] if this session has no live KV to capture, or if
    /// the sibling cannot be created or loaded.
    pub fn fork_sliceable(&mut self) -> Result<Box<dyn HostSession>, EngineError> {
        Ok(Box::new(Ds4HostSession {
            inner: self.fork()?,
            pending: None,
            active: None,
        }))
    }

    /// Current absolute cursor position in the live KV, in tokens; 0 when no
    /// FFI session exists yet.
    #[must_use]
    pub fn ctx_tokens(&self) -> i32 {
        if self.session.is_null() {
            return 0;
        }
        // SAFETY: session is non-null here and freed only on drop.
        unsafe { ffi::ds4_session_pos(self.session) }
    }

    /// This session's token transcript — the source of truth for its prompt
    /// prefix. Exposed so callers can assert an operation left it untouched.
    #[must_use]
    pub fn transcript_tokens(&self) -> &[i32] {
        self.transcript.tokens()
    }

    /// The transcript's span index, whose shape must mirror the rendered
    /// transcript's sections (`docs/DOUBLE-BTW.md`).
    #[must_use]
    pub fn transcript_spans(&self) -> &[crate::ds4tokens::Span] {
        self.transcript.spans()
    }

    /// The shared model behind this session, for creating siblings over the
    /// same weights without reloading them.
    #[must_use]
    pub fn model_arc(&self) -> Arc<Ds4Model> {
        Arc::clone(&self.model)
    }

    /// Serializes this session's live KV and token transcript to owned bytes,
    /// or `None` when it has no live session to capture. Non-destructive.
    ///
    /// The transcript rides in front of the KV bytes (the same wrap as
    /// [`get_kv`](Engine::get_kv)) so a session loaded from these bytes keeps
    /// its exact token buffer and prefills only genuinely new tokens.
    fn capture_bytes(&mut self) -> Option<Vec<u8>> {
        if self.session.is_null() {
            return None;
        }
        // Copy out an owned buffer so the engine-owned snapshot is freed here.
        // The returned Vec is Rust's, which is why `load_bytes` must restore it
        // through the non-owning FFI path (FINDINGS double-free).
        let snap = SessionSnapshot::capture(self.session).ok()?;
        let mut out = ds4tokens::encode(&self.transcript);
        out.extend_from_slice(snap.as_bytes());
        Some(out)
    }

    /// Loads bytes produced by [`capture_bytes`](Self::capture_bytes) into this
    /// session, creating its FFI session if needed. The restored KV/cursor and
    /// its captured token transcript supersede whatever this session held.
    ///
    /// # Errors
    /// Returns [`EngineError`] if the session cannot be created or the backend
    /// rejects the payload.
    fn load_bytes(&mut self, bytes: &[u8]) -> Result<(), EngineError> {
        let session = self.ensure_session()?;
        let (transcript, kv) = match ds4tokens::decode(bytes) {
            Some((transcript, off)) => (transcript, &bytes[off..]),
            None => (TokenTranscript::new(), strip_legacy(bytes)),
        };
        // Rust owns `bytes`, so this is the non-owning restore path: the engine
        // must never free our buffer (FINDINGS double-free).
        SessionSnapshot::restore_bytes(session, kv)?;
        self.transcript = transcript;
        Ok(())
    }

    /// Model name reported by the engine.
    #[must_use]
    pub fn model_name(&self) -> String {
        self.model.model_name()
    }

    /// Ensures a live session exists, creating it lazily.
    fn ensure_session(&mut self) -> Result<*mut ffi::Ds4Session, EngineError> {
        if self.session.is_null() {
            // Single-owner path: the session gets the model's full context.
            self.session = self.model.create_session(self.model.ctx_size)?;
            // The C loads the engine's direction at creation, which a switch
            // made through another session may have moved since this one was
            // built.
            self.steering = self.model.current_steering();
            self.reconcile_steering();
            self.hold_steering(true);
        }
        Ok(self.session)
    }

    /// Brings a freshly created C session to the scale this session wants.
    ///
    /// A new session starts at the *engine's* scale, which is the last one
    /// any session set (the setter writes both), not the one the engine was
    /// opened with, and not a `/steer` issued before the session existed.
    /// So the C value is read back and corrected here. A refusal is not
    /// fatal: `steering_ffn` is corrected to whatever the C kept, so the KV
    /// key keeps describing reality.
    fn reconcile_steering(&mut self) {
        if self.session.is_null() || !self.has_steering_vector() {
            return;
        }
        // SAFETY: session is non-null here and freed only on drop.
        let actual =
            from_c_scale(unsafe { ffi::ds4_session_directional_steering_ffn(self.session) });
        if same_scale(actual, self.steering_ffn) {
            return;
        }
        let want = self.steering_ffn;
        self.steering_ffn = actual;
        let _ = self.set_steering_ffn(want);
    }

    /// Holds the live FFN scale at zero (`hold`) or arms it at the target, for
    /// `--dir-steering-from user`. A no-op in every other mode, and when no
    /// vector is loaded. The target stays in `steering_ffn` throughout, so
    /// `/steer` and the footer keep reporting the setting the user chose.
    ///
    /// A refusal from the C leaves the flag as it was, which keeps it true to
    /// what the graph is actually doing.
    fn hold_steering(&mut self, hold: bool) {
        if !self.model.steer_from_user
            || self.session.is_null()
            || self.steer_held == hold
            || !self.has_steering_vector()
        {
            return;
        }
        let scale = c_scale(if hold { 0.0 } else { self.steering_ffn });
        // SAFETY: session is non-null here and freed only on drop.
        let rc = unsafe { ffi::ds4_session_set_directional_steering_ffn(self.session, scale) };
        if rc == 0 {
            self.steer_held = hold;
        }
    }

    /// FFN directional-steering scale in force for the tokens generated next.
    /// Read back from the C whenever a session exists, rather than reported
    /// from the Rust mirror.
    ///
    /// On the GPU path the C answers from `s->graph.directional_steering_ffn_scale`
    /// — the very field each layer's forward pass consults — so this is the
    /// scale that will actually be applied, not plank's belief about it. The
    /// mirror is the fallback for a session that does not exist yet, which is
    /// the one case the C cannot answer for.
    ///
    /// Keeping these two honest matters because the setter writes the scale in
    /// two places: this session's graph *and* the shared engine, where it
    /// becomes the starting scale for sessions created later.
    #[must_use]
    pub fn steering_ffn(&self) -> f32 {
        if self.session.is_null() || self.steer_held {
            return self.steering_ffn;
        }
        // SAFETY: session is non-null here and freed only on drop.
        from_c_scale(unsafe { ffi::ds4_session_directional_steering_ffn(self.session) })
    }

    /// Whether a steering vector is loaded in the graph.
    ///
    /// The C skips loading the vector when both of the engine's scales are
    /// zero, and a later non-zero `ds4_session_set_directional_steering_ffn`
    /// is then refused. Plank never lets the C see a zero FFN scale while a
    /// file is given ([`STEER_OFF`]), so a file passed at open is a vector
    /// loaded in every session, launched at zero or not.
    #[must_use]
    pub fn has_steering_vector(&self) -> bool {
        self.steering.is_some()
    }

    /// Retargets FFN steering for tokens evaluated after this call.
    ///
    /// The KV already built stays as it is — the C changes the scale *without*
    /// rebuilding it, by design — so the live prefix keeps the activations the
    /// old scale produced and only the suffix gets the new one. That mixture is
    /// why the caller must not persist the result as a reusable checkpoint; see
    /// [`Engine::kv_variant`](crate::engine::Engine::kv_variant) and the
    /// `/steer` handler, which drops the ladder for exactly this reason.
    ///
    /// # Errors
    /// Returns [`EngineError`] when the C refuses the change, which it does for
    /// a distributed session.
    pub fn set_steering_ffn(&mut self, scale: f32) -> Result<(), EngineError> {
        if same_scale(self.steering_ffn, scale) {
            return Ok(());
        }
        if self.session.is_null() {
            // No session yet: record it, and `ensure_session` applies it when
            // the C side comes into being.
            self.steering_ffn = scale;
            return Ok(());
        }
        if self.steer_held {
            // The graph is at zero for the prompt prefill; record the new
            // target and let the next `generate` arm it.
            self.steering_ffn = scale;
            return Ok(());
        }
        // SAFETY: session is non-null here and freed only on drop.
        let rc =
            unsafe { ffi::ds4_session_set_directional_steering_ffn(self.session, c_scale(scale)) };
        if rc != 0 {
            // The C prints its reason to stderr and returns a bare non-zero, so
            // the cause is genuinely not knowable here. Name the possibilities
            // instead of picking one: an earlier version asserted "distributed
            // session" and was wrong in the most common case, which is a launch
            // whose scales were both zero and so never loaded the vector.
            return Err(EngineError::new(
                "the engine refused the steering change — the vector was not loaded \
                 at startup, or this is a distributed session (see stderr)",
            ));
        }
        self.steering_ffn = scale;
        Ok(())
    }

    /// Switches this session to the direction in `file` at FFN scale `ffn`,
    /// creating the C session first if it does not exist yet.
    ///
    /// The KV already built stays, as for a scale change, and the attention
    /// scale is the one the engine was opened with. The engine records the
    /// file, so the model's key moves with it: sessions created afterwards
    /// load the new direction and key their KV under it.
    ///
    /// # Errors
    /// Returns [`EngineError`] when the file cannot be read or the C refuses
    /// the switch (a wrongly sized file, a distributed session); the session
    /// keeps the direction it had.
    pub fn set_steering_direction(&mut self, file: &Path, ffn: f32) -> Result<(), EngineError> {
        let attn = self.steering.as_ref().map_or(0.0, |k| k.attn);
        let key = steering_key(Some(file), attn).ok_or_else(|| {
            EngineError::new(format!("cannot read steering vector {}", file.display()))
        })?;
        let c_file = CString::new(file.to_string_lossy().as_bytes())
            .map_err(|_| EngineError::new("steering vector path contains a NUL byte"))?;
        let session = self.ensure_session()?;
        // SAFETY: session is non-null (just ensured) and freed only on drop;
        // c_file outlives the call.
        let rc =
            unsafe { ffi::ds4_session_set_directional_steering_file(session, c_file.as_ptr()) };
        if rc != 0 {
            return Err(EngineError::new(
                "the engine refused the steering direction — a vector of the wrong \
                 size, or a distributed session (see stderr)",
            ));
        }
        *self
            .model
            .steering
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(key.clone());
        self.steering = Some(key);
        // Set the scale even when it equals the mirror: a session that had no
        // vector holds a real zero in the C, where plank keeps `STEER_OFF` so
        // later sessions keep the vector resident. While held for the prompt
        // prefill, the next `generate` arms it instead.
        if !self.steer_held {
            // SAFETY: as above.
            let rc =
                unsafe { ffi::ds4_session_set_directional_steering_ffn(session, c_scale(ffn)) };
            if rc != 0 {
                self.steering_ffn = from_c_scale(unsafe {
                    // SAFETY: as above.
                    ffi::ds4_session_directional_steering_ffn(session)
                });
                return Err(EngineError::new(
                    "the direction switched, but the engine refused its scale (see stderr)",
                ));
            }
        }
        self.steering_ffn = ffn;
        Ok(())
    }

    /// Structurally reconciles the token transcript to the UI's rendered
    /// `transcript` (issue #58): keep the leading spans whose (role, text) key
    /// still matches, drop everything from the first divergence, then retokenize
    /// and append the divergent tail. Deterministic user/system/tool messages
    /// retokenize to the same ids; a re-appended assistant section (compaction,
    /// legacy resume) retokenizes from text and pays one re-prefill at that
    /// point — which the KV was already going to force. This replaces the old
    /// text-splice matching entirely.
    fn reconcile(&mut self, transcript: &str) {
        let sections = parse_sections(transcript);
        let keys: Vec<SectionKey> = sections
            .iter()
            .filter_map(|(role, text)| {
                SpanRole::from_tag(role).map(|role| SectionKey {
                    role,
                    text: text.clone(),
                })
            })
            .collect();
        let keep = self.transcript.common_prefix(&keys);
        kv_debug(|| {
            let mut s = format!(
                "reconcile: {} spans held, {} sections in, kept {}",
                self.transcript.spans().len(),
                keys.len(),
                keep
            );
            // The first divergent span is the whole story: everything from here
            // is retokenized and re-prefilled. Show both sides so a mismatch in
            // invisible characters (trailing whitespace, #64) is diagnosable.
            if keep < keys.len() {
                let k = &keys[keep];
                let _ = write!(
                    s,
                    "\n  diverged at {keep}: incoming {:?} len={} head={:?}",
                    k.role,
                    k.text.len(),
                    k.text.chars().take(60).collect::<String>()
                );
                if let Some(held) = self.transcript.spans().get(keep) {
                    let _ = write!(
                        s,
                        "\n              held     {:?} len={} head={:?}",
                        held.role,
                        held.text.len(),
                        held.text.chars().take(60).collect::<String>()
                    );
                }
            }
            s
        });
        // Vision spans belonging to kept spans stay exactly as they are. They
        // cannot be recreated: for DeepSeek the engine frees the embedding it
        // was handed and replaces it with its own permuted block (sentinel rows
        // interleaved, a different token count), so the only copy of a span's
        // real buffer is the span itself. A kept span's tokens are reused
        // verbatim and do not move, so its offsets stay valid; everything from
        // the divergence on is retokenized and its spans are freed.
        //
        // The one divergence that is not a rewrite: the UI closed a `<think>`
        // the model left open before a tool continuation (`close_open_think`),
        // so the incoming assistant text is the recorded reply plus `</think>`.
        // Retokenizing it from text would produce ids unrelated to the sampled
        // ones and rebuild the whole KV from this span on (a recorded session
        // lost a 56k-token prefix to exactly this). Keep the sampled ids and
        // splice the close in ahead of the recorded EOS instead; the buffer
        // stays a strict extension of the live KV.
        //
        // Decided here, *before* the truncate: `truncate_spans(keep)` leaves
        // exactly `keep` spans, so the held span at index `keep` is gone by the
        // time the splice would look for it — which is how this whole branch
        // once became unreachable, and every guard-stopped pass paid a full
        // re-prefill for one appended `</think>`.
        let close: Option<String> = self.transcript.think_close(&keys, keep).map(str::to_owned);
        // The spliced span is kept, so its tokens (and any vision spans behind
        // them) stay: they do not move and their offsets stay valid.
        let hold = keep + usize::from(close.is_some());
        let kept_tokens = self.transcript.tokens_upto_span(hold);
        self.free_vision_spans_from(u32::try_from(kept_tokens).unwrap_or(0));
        self.transcript.truncate_spans(hold);
        let mut keep = keep;
        if let Some(close) = close {
            let tokens = self.model.tokenize_rendered(&close);
            // SAFETY: engine valid.
            let eos = unsafe { ffi::ds4_token_eos(self.model.engine) };
            let tail = usize::from(self.transcript.tokens().last() == Some(&eos));
            self.transcript.splice_last_span(&close, &tokens, tail);
            kv_debug(|| {
                format!("reconcile: spliced {close:?} into the held assistant span {keep}")
            });
            keep += 1;
        }
        for (role, text) in sections.iter().skip(keep) {
            let Some(span_role) = SpanRole::from_tag(role) else {
                continue;
            };
            // The system section is tokenized with the trusted/plain split, the
            // same way the warm walk builds it. Both paths must produce byte-
            // identical tokens or the KV common-prefix probe stops right after
            // the system prompt and every turn re-prefills the conversation.
            //
            // `vision` collects the spans this message contributes: filled in by
            // the multimodal branch, empty for every other message.
            let mut vision = Vec::new();
            let mut toks = if span_role == SpanRole::System {
                self.model.system_message_tokens(
                    (!self.transcript.is_empty()).then(|| self.transcript.tokens()),
                    self.think,
                    text,
                    self.trusted_system_len,
                )
            } else if let Some(images) = self.take_images_for_section(text) {
                // A section carrying image observations is tokenized with
                // `ds4_chat_append_multimodal_message` (role "user" for GLM
                // image-token grounding), and the vision spans are recorded for
                // `ds4_session_sync_multimodal` below.
                let parts: Vec<&str> = images.0.iter().map(String::as_str).collect();
                match self
                    .model
                    .multimodal_message_tokens("user", &parts, &images.1)
                {
                    Some((delta, spans)) => {
                        vision = spans;
                        delta
                    }
                    // An empty delta would drop the whole tool result from
                    // the model's view while the transcript still holds it;
                    // the text alone keeps the observation and the tokens in
                    // step with the transcript.
                    None => self.model.message_tokens(role, text),
                }
            } else {
                let mut toks = self.model.message_tokens(role, text);
                // An assistant message rebuilt from text (a compaction tail,
                // a session reloaded without its tokens, a prefix turn) ends
                // as a sampled reply does, with EOS; without it the next
                // `<｜User｜>` reads as more of the same assistant turn.
                if span_role == SpanRole::Assistant && self.model.eos_after_assistant {
                    // SAFETY: engine valid.
                    toks.push(unsafe { ffi::ds4_token_eos(self.model.engine) });
                }
                toks
            };
            let mut shift = 0_u32;
            if self.transcript.is_empty() {
                // First message carries the chat-template preamble (BOS/open),
                // which pushes this message's own tokens — image blocks
                // included — down by its length.
                let mut begin = self.model.begin_tokens(self.think);
                shift = u32::try_from(begin.len()).unwrap_or(0);
                begin.extend_from_slice(&toks);
                toks = begin;
            }
            // The token_start the tokenizer reported is relative to this
            // message's own tokens; make it absolute for the sync.
            let base = u32::try_from(self.transcript.tokens().len()).unwrap_or(0);
            for mut span in vision {
                span.token_start = span.token_start.saturating_add(shift).saturating_add(base);
                self.vision_spans.push(span);
            }
            self.transcript.push_span(span_role, 0, text.clone(), &toks);
        }
    }

    /// Finds and removes the image embeddings for a section whose text matches
    /// `section_text`, returning the text parts (split around the image) and
    /// the embeddings. Returns `None` when no pending image matches.
    ///
    /// The section text is split at the `[tool:view_image]` marker: everything
    /// up to and including that line is `part[0]`, the rest is `part[1]`. This
    /// matches how the C agent splits an observation around its image.
    fn take_images_for_section(
        &mut self,
        section_text: &str,
    ) -> Option<(Vec<String>, Vec<crate::engine::VisionEmbedding>)> {
        if self.pending_images.is_empty() {
            return None;
        }
        // The section text in the transcript is the message text, which for a
        // tool result is `<tool_result>...</tool_result>`. The pending image
        // was keyed by `[user]\n{message_text}\n`, so we match on the message
        // text directly.
        let pos = self.pending_images.iter().position(|(key, _)| {
            // The key is `[user]\n{text}\n`; extract the text and compare.
            key.strip_prefix("[user]\n")
                .and_then(|k| k.strip_suffix('\n'))
                .is_some_and(|k| k == section_text)
        });
        // A miss used to be silent, and silence is the worst possible outcome
        // here: the section is tokenized as plain text, the observation still
        // reads "Image observation attached", and the model — told it can see
        // an image it was never given — falls back to shelling out to OCR.
        // `parse_sections` trims each section's trailing whitespace while the
        // key carries the message text verbatim, so any message ending in
        // whitespace misses; log enough to tell that apart from a real absence.
        let Some(pos) = pos else {
            crate::errlog::log_error(
                "vision",
                &format!(
                    "no pending image matched section (len={}, head={:?}); \
                     {} image(s) still pending: the observation will be text-only",
                    section_text.len(),
                    section_text.chars().take(80).collect::<String>(),
                    self.pending_images.len(),
                ),
            );
            return None;
        };
        let (_, img) = self.pending_images.remove(pos);
        // Split the section text at the image boundary: the `[tool:view_image]`
        // line ends with `\n`, and the image follows immediately after. The
        // text after the image starts with `\nImage observation attached`.
        let marker = "\n[tool:view_image] ";
        let (before, after) = if let Some(idx) = section_text.find(marker) {
            // Find the end of the `[tool:view_image] {path}\n` line.
            let line_start = idx + 1; // skip the leading \n
            let line_end = section_text[line_start..]
                .find('\n')
                .map_or(section_text.len(), |n| line_start + n + 1);
            (
                section_text[..line_end].to_string(),
                section_text[line_end..].to_string(),
            )
        } else {
            // Fallback: image at the end, empty trailing part.
            (section_text.to_string(), String::new())
        };
        Some((vec![before, after], vec![img.embedding]))
    }

    /// Releases every live vision span's embedding buffer and empties the
    /// list.
    ///
    /// Each span's `data` is a `malloc`'d buffer this session owns: the engine
    /// allocated it inside `ds4_chat_append_multimodal_message` and moved it
    /// into the span. Dropping the vector alone would leak it, so both
    /// `reconcile` and `Drop` come through here.
    fn free_vision_spans(&mut self) {
        self.free_vision_spans_from(0);
    }

    /// Releases every vision span that starts at or after `token_start`,
    /// keeping the ones below it. Used by `reconcile` to discard exactly the
    /// spans whose tokens are about to be retokenized.
    fn free_vision_spans_from(&mut self, token_start: u32) {
        for span in &mut self.vision_spans {
            if span.token_start < token_start {
                continue;
            }
            // SAFETY: the buffer was allocated by the engine (or by
            // `crate::cbuf`) and is owned by this span; the call is a no-op on a
            // zeroed embedding, and the memset it does prevents a second free.
            unsafe { ffi::ds4_vision_embedding_free(&raw mut span.embedding) };
        }
        self.vision_spans
            .retain(|span| span.token_start < token_start);
    }

    /// How many vision spans this session currently holds — the number of
    /// image blocks actually grounded in the live token buffer.
    ///
    /// Exists for the vision integration test: every other signal that an
    /// image reached the model (the tool observation, the encode result) is
    /// produced before the append, so only this distinguishes "grounded" from
    /// "silently tokenized as text".
    #[must_use]
    pub fn vision_span_count(&self) -> usize {
        self.vision_spans.len()
    }

    /// Reconciles the transcript and builds this turn's live prompt: the token
    /// buffer followed by a fresh assistant prefix for `think` (transient — the
    /// prefix is re-derived every turn and only enters the buffer once its reply
    /// is recorded).
    ///
    /// With `continue_reply` and an assistant message ending the transcript,
    /// that message is re-opened instead: its span becomes `think`'s prefix
    /// plus its text with nothing closing it, and no second prefix follows, so
    /// the model carries on mid-message. Without this, a resumed reply read
    /// to the model as a finished turn followed by a new one, and it restarted
    /// ("The essay was interrupted again…") instead of continuing.
    fn build_prompt(
        &mut self,
        transcript: &str,
        think: ThinkMode,
        continue_reply: bool,
    ) -> Ds4TokensGuard {
        self.reconcile(transcript);
        let reopened = continue_reply && self.reopen_last_reply(think);
        self.reopened = reopened;
        let mut prompt = Ds4TokensGuard::new();
        prompt.push_all(self.transcript.tokens());
        if !reopened {
            prompt.push_all(&self.model.assistant_prefix_tokens(think));
        }
        prompt
    }

    /// Re-tokenizes the trailing assistant span as an open turn under
    /// `think`'s prefix: what the C builds when it resumes inside the same
    /// assistant message (`ds4_chat_append_assistant_prefix` then the
    /// retained text, `e33a5b2`). False, changing nothing, when the
    /// transcript does not end with an assistant message or its text cannot
    /// be split from the template's own opener.
    fn reopen_last_reply(&mut self, think: ThinkMode) -> bool {
        let Some(last) = self.transcript.spans().last() else {
            return false;
        };
        if last.role != SpanRole::Assistant {
            return false;
        }
        let text = last.text.clone();
        // A stored assistant message is the no-reasoning opener plus the text
        // (`ds4_chat_append_message`); the body is what follows that opener.
        let full = self.model.message_tokens("assistant", &text);
        let opener = self.model.assistant_prefix_tokens(ThinkMode::Off);
        let Some(body) = full.strip_prefix(opener.as_slice()) else {
            return false;
        };
        let mut tokens = self.model.assistant_prefix_tokens(think);
        tokens.extend_from_slice(body);
        let keep = self.transcript.spans().len() - 1;
        let kept_tokens = self.transcript.tokens_upto_span(keep);
        self.free_vision_spans_from(u32::try_from(kept_tokens).unwrap_or(0));
        self.transcript.truncate_spans(keep);
        self.transcript
            .push_span(SpanRole::Assistant, think_span_tag(think), text, &tokens);
        true
    }

    /// Appends a just-sampled reply to the token transcript as one assistant
    /// span: the assistant prefix it followed, the sampled ids, and the EOS
    /// (sampled but never evaluated) — exactly the token sequence the next
    /// turn's KV common-prefix probe expects. `text` is the trimmed reply text
    /// used as the span's reconciliation key.
    fn record_reply(
        &mut self,
        text: String,
        reply_tokens: &[i32],
        shadow_tokens: &[i32],
        think: ThinkMode,
        continued: bool,
    ) {
        if reply_tokens.is_empty() && shadow_tokens.is_empty() {
            return;
        }
        // SAFETY: engine valid.
        let eos = unsafe { ffi::ds4_token_eos(self.model.engine) };
        // A continued reply ran under the prefix already in the re-opened
        // span (`reopen_last_reply`), so it records none of its own.
        let prefix = if continued {
            Vec::new()
        } else {
            self.model.assistant_prefix_tokens(think)
        };
        let span = assistant_span_tokens(&prefix, reply_tokens, shadow_tokens, eos);
        // A reply that follows another assistant span *continues* it: the pass
        // was suspended for an in-pass `/btw` and resumed, and the UI splices
        // both halves into one assistant message. Extend rather than append, so
        // the span index matches the single section the next turn reconciles
        // against — appending instead diverges there and re-prefills the whole
        // conversation (`docs/DOUBLE-BTW.md`). The ids appended are the same
        // either way, so the KV is untouched by the choice.
        if self.transcript.last_is_assistant() {
            self.transcript.extend_last_span(&text, &span);
        } else {
            self.transcript
                .push_span(SpanRole::Assistant, think_span_tag(think), text, &span);
        }
    }
}

#[cfg(ds4_engine)]
impl Ds4Session {
    /// Context window for the decision session. The largest state a caller
    /// passes is the memory gate's excerpt, bounded by
    /// `memextract::EXCERPT_MAX_BYTES` (32 KiB), plus a short question
    /// suffix. 16k tokens covers that with room to spare and costs a
    /// fraction of the live session's KV.
    const DECIDE_CTX: i32 = 16_384;

    /// Tokenizes each answer letter and keeps it only if it is exactly one
    /// token. A family that splits any letter turns the capability off
    /// wholesale rather than answering from a partial letter set.
    ///
    /// Called once, from construction (`ModelHandle::spawn` and
    /// `Ds4Session::from_model`), so `supports_decide` is accurate before
    /// `decide` is ever called. Idempotent via `tried` rather than by
    /// re-probing on an empty `decide_letters`: an unsupported family would
    /// otherwise leave `decide_letters` empty forever and re-tokenize all four
    /// letters on every call.
    fn init_decide_letters(&mut self) {
        if self.decide_letters_tried {
            return;
        }
        self.decide_letters_tried = true;
        let mut ids = Vec::with_capacity(crate::decide::LETTERS.len());
        for i in 0..crate::decide::LETTERS.len() {
            let Some(text) = crate::decide::letter_token_text(i) else {
                return;
            };
            let toks = self.model.tokenize_rendered(&text);
            if toks.len() != 1 {
                return; // leaves decide_letters empty: unsupported
            }
            ids.push(toks[0]);
        }
        self.decide_letters = ids;
    }

    /// The decision session, created on first use.
    fn decide_session(&mut self) -> Result<*mut ffi::Ds4Session, EngineError> {
        if let Some(s) = self.decide_session {
            return Ok(s);
        }
        let s = self.model.create_session(Self::DECIDE_CTX)?;
        self.decide_session = Some(s);
        Ok(s)
    }

    /// Frees the decision session and forgets it, so the next decision builds
    /// a fresh one.
    ///
    /// Called when a prefill or eval fails part-way. The C may have cleared
    /// `checkpoint_valid` on that session, and a session kept in that state
    /// would poison every later decision on this engine — the failure would
    /// stop being per-call and become permanent, silently, since nothing
    /// upstream distinguishes "this engine cannot decide" from "this one call
    /// went wrong". Throwing the session away keeps the blast radius at one
    /// call.
    fn discard_decide_session(&mut self) {
        if let Some(s) = self.decide_session.take() {
            // SAFETY: created by `decide_session` and not yet freed; taking it
            // out of the option is what guarantees it is freed only once.
            unsafe { ffi::ds4_session_free(s) };
        }
    }

    /// Prefills `state` plus one question's suffix onto the decision session
    /// in a single `ds4_session_sync`, so the letters are read at the final
    /// position.
    ///
    /// # Multi-question batching, if ever wanted
    ///
    /// Do **not** reintroduce `ds4_session_rewind` between questions. The C's
    /// `ds4_session_rewind` (`refs/ds4/ds4.c:83658`) only sets `state_ok` on
    /// the Qwen4 and GLM paths; every other family — including plank's main
    /// `DeepSeek` target — falls through to `if (!state_ok) s->checkpoint_valid
    /// = false;` (the comment there: "`DeepSeek` compressors cannot be rolled
    /// back by truncating their row counts"). The next `ds4_session_eval` or
    /// `ds4_session_sync` then refuses with "decode requires a synchronized
    /// checkpoint" — so a first question answers correctly and every
    /// subsequent one on the same rewound session fails.
    ///
    /// The sound way to answer several questions about one state is: keep the
    /// state's token vector on the Rust side, and for each question call
    /// `ds4_session_sync` with `state_tokens ++ question_suffix_tokens` (one
    /// sync per question, not a rewind). `sync` reuses the longest common
    /// prefix against whatever the session currently holds, so on a family
    /// where `checkpoint_valid` survives (Qwen4, GLM) each subsequent question
    /// costs only its own suffix tokens, and on `DeepSeek` it costs a full
    /// re-prefill of the state — slower, but always a *correct* answer rather
    /// than a silently wrong one from a corrupted checkpoint.
    fn decide_prefill(
        &mut self,
        s: *mut ffi::Ds4Session,
        state: &str,
        question: &crate::decide::Question,
    ) -> Result<(), EngineError> {
        let mut tokens = Ds4TokensGuard::new();
        tokens.push_all(&self.model.tokenize_rendered(state));
        tokens.push_all(
            &self
                .model
                .tokenize_rendered(&crate::decide::render_question(question)),
        );
        let mut err = [0_i8; 256];
        // SAFETY: session and tokens are valid for the call; err is sized.
        let rc = unsafe { ffi::ds4_session_sync(s, tokens.as_ptr(), err.as_mut_ptr(), err.len()) };
        if rc != 0 {
            return Err(EngineError::new(cstr_message(
                &err,
                "decision state prefill failed",
            )));
        }
        Ok(())
    }

    #[cfg(test)]
    fn raw_session(&self) -> *mut ffi::Ds4Session {
        self.session
    }
}

impl Engine for Ds4Session {
    /// This machine's own weights, which is what the status bar's blinking brain
    /// reports (see [`crate::status::LocalPass`]).
    fn is_local(&self) -> bool {
        true
    }

    /// The directional steering in force right now — the vector's digest and
    /// both scales — so a steered run never restores an unsteered checkpoint,
    /// or one written at another strength.
    fn kv_variant(&self) -> String {
        // The variant keys the prompt tiers. Under `--dir-steering-from user`
        // those are prefilled with the edit held off, so they are unsteered
        // KV: keyed as such, they share checkpoints with every unsteered run.
        if self.model.steer_from_user {
            return String::new();
        }
        steering_variant(self.steering.as_ref(), self.steering_ffn)
    }

    fn steering_ffn(&self) -> Option<f32> {
        // Qualified: a bare `self.steering_ffn` is the *field* (plank's mirror),
        // not the inherent method that reads the live value back out of the C.
        self.has_steering_vector()
            .then(|| Ds4Session::steering_ffn(self))
    }

    fn set_steering_ffn(&mut self, scale: f32) -> Result<(), EngineError> {
        if !self.has_steering_vector() {
            return Err(EngineError::new(
                "no steering vector is loaded; restart with --dir-steering-file FILE",
            ));
        }
        Ds4Session::set_steering_ffn(self, scale)
    }

    fn set_steering_direction(&mut self, file: &Path, ffn: f32) -> Result<(), EngineError> {
        Ds4Session::set_steering_direction(self, file, ffn)
    }

    /// Same tokens `generate` builds (the reconcile is idempotent for an
    /// unchanged transcript, so calling both in a row costs one extra
    /// tokenization and changes nothing), probed against the live checkpoint.
    fn kv_reuse_probe(
        &mut self,
        transcript: &str,
        think: ThinkMode,
    ) -> Option<crate::engine::KvReuse> {
        let tokens = self.build_prompt(transcript, think, false);
        let session = self.ensure_session().ok()?;
        // SAFETY: session and tokens are valid.
        let common = unsafe { ffi::ds4_session_common_prefix(session, tokens.as_ptr()) };
        // SAFETY: session valid.
        let live = unsafe { ffi::ds4_session_pos(session) };
        Some(crate::engine::KvReuse { live, common })
    }

    #[allow(clippy::too_many_lines)]
    fn generate(
        &mut self,
        prompt: crate::engine::Prompt<'_>,
        opts: &GenerationOptions,
        interrupt: &dyn Fn() -> bool,
        greedy: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(EngineEvent),
    ) -> Result<GenerationStats, EngineError> {
        let transcript = prompt.flat();
        // Reconcile the append-only token transcript to the rendered transcript
        // and build this turn's prompt (buffer + a fresh assistant prefix). The
        // token buffer is the source of truth; spans that left the transcript
        // (compaction, rollback, sidechain truncation) are dropped by the
        // common-prefix reconciliation in `build_prompt`.
        let tokens = self.build_prompt(transcript, opts.think_mode, opts.continue_reply);
        let prompt_len = tokens.len();

        // Reuse the live session across turns so its cached KV prefix (the
        // constant system prompt and unchanged earlier turns) is not
        // recomputed. Create it lazily on the first turn.
        let session = self.ensure_session()?;
        if self.model.steer_from_user {
            // The prompt must be in the KV before the edit is armed, or this
            // turn's prefill would steer the system prompt after all. Normally
            // the warm walk has done it and this is a probe; a caller that
            // skipped the walk pays the prefill here, unsteered.
            if self.warm_tokens.len() > 0 {
                self.warm_sync(&mut |_| {})?;
            }
            self.hold_steering(false);
        }

        cancel_clear();
        // SAFETY: session valid; cancel_cb reads a thread-local flag.
        unsafe { ffi::ds4_session_set_cancel(session, Some(cancel_cb), std::ptr::null_mut()) };

        // How many prompt tokens match the live KV, and how many the sync below
        // will actually *keep*. These differ: the engine reuses the live KV only
        // when the prompt extends its end, so a prompt that is a strict prefix
        // of the checkpoint (what `/new` produces) matches fully yet is rebuilt
        // from zero. Reporting `common` there primes the bar as complete and
        // hides the whole rebuild — see `engine::reusable_prefix`.
        // SAFETY: session and tokens are valid.
        let common = unsafe { ffi::ds4_session_common_prefix(session, tokens.as_ptr()) };
        // SAFETY: session valid.
        let pos = unsafe { ffi::ds4_session_pos(session) };
        let cached = crate::engine::reusable_prefix(pos, common);
        kv_debug(|| {
            let mut s = format!(
                "generate: prompt={prompt_len} cached={cached} prefill={} ({:.1}% reused)",
                prompt_len - cached,
                f64::from(cached) * 100.0 / f64::from(prompt_len.max(1))
            );
            if cached != common {
                let _ = write!(
                    s,
                    "\n  full rebuild: prompt is a {common}-token prefix of a {pos}-token \
                     live KV; sync cannot rewrite behind the live end"
                );
            }
            s
        });
        // Prime the progress bar so it reflects the cached prefix immediately.
        on_event(EngineEvent::Prefill(PrefillProgress::primed(
            cached, prompt_len,
        )));

        // Prefill: sync the session to the prompt tokens, streaming progress
        // events so the caller can paint a live progress bar.
        let mut err = [0_i8; 512];
        let mut progress = ProgressCtx {
            on_event,
            interrupt,
            start: std::time::Instant::now(),
            base: cached.clamp(0, prompt_len),
            total: prompt_len,
        };
        let progress_ptr = (&raw mut progress).cast::<std::os::raw::c_void>();
        // SAFETY: session valid; progress_cb reads the ProgressCtx we pass,
        // which outlives the sync call, and the callback is cleared right after.
        unsafe {
            ffi::ds4_session_set_display_progress(session, Some(progress_cb), progress_ptr);
            // Qwen3.8 prefill reports only on the chunk hook.
            ffi::ds4_session_set_progress(session, Some(progress_cb), progress_ptr);
        }
        // SAFETY: session, tokens, and err buffer are valid for the call.
        // When the prompt carries image tokens, use the multimodal sync so the
        // backend knows where image blocks sit (SWA window computation).
        let sync_rc = if self.vision_spans.is_empty() {
            unsafe { ffi::ds4_session_sync(session, tokens.as_ptr(), err.as_mut_ptr(), err.len()) }
        } else {
            unsafe {
                ffi::ds4_session_sync_multimodal(
                    session,
                    tokens.as_ptr(),
                    self.vision_spans.as_ptr(),
                    self.vision_spans.len(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            }
        };
        // SAFETY: session valid; clearing the callback before ProgressCtx dies.
        unsafe { ffi::ds4_session_set_display_progress(session, None, std::ptr::null_mut()) };
        let on_event = progress.on_event;
        if sync_rc != 0 {
            if interrupt() || cancel_reason() != CancelReason::None {
                return Ok(GenerationStats {
                    interrupted: true,
                    ctx_used: prompt_len,
                    ..GenerationStats::default()
                });
            }
            return Err(sync_error(sync_rc, &err, "prompt processing"));
        }

        // SAFETY: session valid.
        let ctx = unsafe { ffi::ds4_session_ctx(session) };
        let pos = unsafe { ffi::ds4_session_pos(session) };
        let (max_tokens, bound) =
            crate::engine::pass_budget(opts.n_predict, ctx - pos, opts.ctx_reserve);

        // SAFETY: engine valid.
        let eos = unsafe { ffi::ds4_token_eos(self.model.engine) };
        let mut rng: u64 = if opts.seed != 0 {
            opts.seed
        } else {
            0x2545_f491_4f6c_dd1d
        };
        let mut generated = 0;
        let mut reply_tokens: Vec<i32> = Vec::new();
        // Tokens the engine committed in a speculative block after the point
        // the walk stopped: in the KV, never rendered. Recorded with the reply
        // so the token buffer mirrors the live KV (see `assistant_span_tokens`).
        let mut shadow_tokens: Vec<i32> = Vec::new();
        let mut reply_text = String::new();
        let mut utf8 = crate::engine::Utf8Stream::default();
        // The local chat template opens `<think>` in the prefill prefix unless
        // thinking is off, so generation starts inside the block with no tag of
        // its own — same rule the stream renderer uses.
        let mut recovery = opts.think_tool_recovery.then(|| {
            crate::engine::ThinkToolRecovery::new(!matches!(
                opts.think_mode,
                crate::engine::ThinkMode::Off
            ))
        });
        let start = std::time::Instant::now();
        // Token count and instant at which this pass crossed the warmup, used
        // to report a decode rate that excludes the unrepresentative opening.
        let mut steady_mark: Option<(std::time::Instant, i32)> = None;

        // Speculative decode verifies drafts by argmax, so it reproduces the
        // sampled stream only when the whole generation is greedy anyway.
        // Same gate the C CLI uses: temperature at or below zero, and a
        // support model that proposes blocks rather than single tokens, plus
        // plank's own `/mtp` switch — which is why temperature 0 with
        // speculation off is a state this engine can be in and the C cannot.
        // `greedy()` flipping per token inside a DSML stanza is irrelevant
        // here — at this temperature both branches sample argmax.
        let draft_block = if opts.mtp && opts.temperature <= 0.0 {
            // SAFETY: engine valid for the life of the model.
            unsafe { ffi::ds4_engine_mtp_draft_tokens(self.model.engine) }
        } else {
            0
        };
        let speculative = draft_block > 1;
        let mut spec = crate::engine::SpecStats::default();

        while generated < max_tokens {
            if steady_mark.is_none()
                && start.elapsed().as_secs_f64() >= crate::engine::STEADY_WARMUP_SECS
            {
                steady_mark = Some((std::time::Instant::now(), generated));
            }
            if interrupt() {
                cancel_request(CancelReason::User);
                break;
            }
            // A burst covers the whole remaining budget: the callback stops it
            // on EOS, on interrupt and at a think-tool recovery point, so there
            // is nothing a shorter cap would make the loop notice sooner. Two
            // tokens is the C's floor — a one-token burst never runs a GPU eval
            // and would leave the logits stale.
            // Greedy (argmax) sampling while the caller says so — inside a
            // DSML stanza — mirroring the C's `worker_sample_with_mode`.
            let g = greedy();
            // SAFETY: session valid; rng is a valid out-ptr.
            let token = unsafe {
                ffi::ds4_session_sample(
                    session,
                    if g { 0.0 } else { opts.temperature },
                    0,
                    if g { 1.0 } else { opts.top_p },
                    if g { 0.0 } else { opts.min_p },
                    &raw mut rng,
                )
            };
            if token == eos {
                break;
            }
            if speculative {
                let mut accepted = [0_i32; SPEC_ACCEPT_CAP];
                let cap = i32::try_from(accepted.len()).unwrap_or(i32::MAX);
                // The C commits every accepted token, EOS included; whatever
                // the walk below drops stays in the KV and is recorded as
                // shadow tokens, or the KV ends past the transcript and the
                // next turn rebuilds from zero (a recorded session
                // re-prefilled 117k tokens this way).
                // SAFETY: session valid; `accepted` is a valid out-buffer of
                // `cap` ints; err buffer valid.
                let n = unsafe {
                    ffi::ds4_session_eval_speculative_argmax(
                        session,
                        token,
                        max_tokens - generated,
                        eos,
                        accepted.as_mut_ptr(),
                        cap,
                        err.as_mut_ptr(),
                        err.len(),
                    )
                };
                if n < 0 {
                    return Err(EngineError::new(cstr_message(&err, "decode failed")));
                }
                // Nothing committed — not even the sampled token — so there is
                // no progress to make and looping again would spin forever.
                if n == 0 {
                    break;
                }
                // `n` is positive here: negative returned above, zero broke.
                let run = &accepted[..usize::try_from(n).unwrap_or(0).min(accepted.len())];
                // Counted before the EOS scan below: the step drafted and
                // verified regardless of whether its run ends the generation,
                // and dropping the last step would flatter the acceptance rate
                // of every turn that stops inside a run.
                spec.steps = spec.steps.saturating_add(1);
                spec.committed = spec.committed.saturating_add(n);
                spec.drafted = spec.drafted.saturating_add(draft_block);
                on_event(EngineEvent::Spec(spec));
                let mut hit_eos = false;
                // The caller asked the pass to stop part-way through this
                // block: a tool stanza reached its stop token, a mid-stream
                // preflight failed, or the user interrupted.
                let mut stopped = false;
                let mut kept: i32 = 0;
                for &t in run {
                    if t == eos {
                        hit_eos = true;
                        break;
                    }
                    let text = utf8.push(self.model.token_bytes(t));
                    reply_tokens.push(t);
                    kept += 1;
                    // Feeds the status bar's expert-routing glyph; see `crate::experts`.
                    crate::status::note_routed_token(t);
                    if !text.is_empty() {
                        reply_text.push_str(&text);
                        on_event(EngineEvent::Text(text));
                    }
                    generated += 1;
                    if generated >= max_tokens {
                        break;
                    }
                    // Polled per token, not per block, mirroring the C
                    // worker's `stop_block` check inside the accepted run
                    // (`ds4_agent.c`): `on_event` above has already handed the
                    // token to the caller's stream renderer, so a stanza that
                    // just closed is visible here. Everything left in the run
                    // is then rewound out of the KV by the call below instead
                    // of being generated for nothing — which is where the
                    // model used to find room to emit a second stanza after
                    // the first was already complete.
                    if interrupt() {
                        stopped = true;
                        break;
                    }
                }
                // The engine committed the whole run; the walk stopped at
                // `kept`. Not rewound: on DeepSeek a rewind invalidates the
                // checkpoint and the next pass re-prefills from token zero.
                // The tail is kept as shadow tokens instead.
                if let Ok(kept) = usize::try_from(kept)
                    && kept < run.len()
                {
                    shadow_tokens.extend_from_slice(&run[kept..]);
                }
                if hit_eos || stopped {
                    break;
                }
            } else {
                // SAFETY: session valid; err buffer valid.
                let eval_rc =
                    unsafe { ffi::ds4_session_eval(session, token, err.as_mut_ptr(), err.len()) };
                if eval_rc != 0 {
                    return Err(EngineError::new(cstr_message(&err, "decode failed")));
                }
                let text = utf8.push(self.model.token_bytes(token));
                reply_tokens.push(token);
                // Feeds the status bar's expert-routing glyph; see `crate::experts`.
                crate::status::note_routed_token(token);
                if !text.is_empty() {
                    reply_text.push_str(&text);
                    on_event(EngineEvent::Text(text));
                }
                generated += 1;
            }

            // Live recovery for a tool call opened inside an unclosed
            // `<think>`: force-feed the close and let the model restart the
            // call on the executable side of it.
            //
            // Under speculation this runs once per accepted block rather than
            // once per token, so it can notice the open a few tokens later
            // than the serial path would. It cannot be checked mid-block: the
            // whole run is already committed to the KV cache by the time it
            // returns, so there is nothing to rewind and the injection has to
            // follow the last accepted token either way.
            if let Some(rec) = recovery.as_mut()
                && rec.should_recover(&reply_text)
            {
                let inject = self
                    .model
                    .tokenize_rendered(crate::engine::THINK_RECOVERY_TEXT);
                // SAFETY: session valid.
                let room = unsafe { ffi::ds4_session_ctx(session) - ffi::ds4_session_pos(session) };
                let n = i32::try_from(inject.len()).unwrap_or(i32::MAX);
                if inject.is_empty() || n >= room || generated + n >= max_tokens {
                    // No budget to recover; leave the stream as generated and
                    // let the turn's parse-time fallback deal with it.
                    rec.skipped(reply_text.len());
                } else {
                    for t in &inject {
                        // SAFETY: session valid; err buffer valid.
                        let rc = unsafe {
                            ffi::ds4_session_eval(session, *t, err.as_mut_ptr(), err.len())
                        };
                        if rc != 0 {
                            return Err(EngineError::new(cstr_message(&err, "decode failed")));
                        }
                        reply_tokens.push(*t);
                        generated += 1;
                    }
                    reply_text.push_str(crate::engine::THINK_RECOVERY_TEXT);
                    on_event(EngineEvent::Text(
                        crate::engine::THINK_RECOVERY_TEXT.to_owned(),
                    ));
                    rec.injected(reply_text.len());
                }
            }
        }
        let tail = utf8.flush();
        if !tail.is_empty() {
            reply_text.push_str(&tail);
            on_event(EngineEvent::Text(tail));
        }

        // Append the sampled reply to the token transcript so the next turn's
        // reconciliation keeps these exact tokens verbatim and the live KV
        // prefix reaches this turn's end. The text is recorded *raw*: a
        // suspended pass's partial may later be extended by its continuation,
        // and the two halves have to concatenate into exactly what the UI
        // renders (`docs/DOUBLE-BTW.md` §4.1). `common_prefix` trims when it
        // compares, so a completed reply still matches its rendered section.
        let continued = self.reopened;
        self.record_reply(
            reply_text,
            &reply_tokens,
            &shadow_tokens,
            opts.think_mode,
            continued,
        );

        let interrupted = interrupt() || cancel_reason() != CancelReason::None;
        let secs = start.elapsed().as_secs_f64();
        // SAFETY: session valid.
        let ctx_used = unsafe { ffi::ds4_session_pos(session) };
        Ok(GenerationStats {
            generated,
            tps: if secs > 0.0 {
                f64::from(generated) / secs
            } else {
                0.0
            },
            steady_tps: steady_rate(steady_mark, generated),
            ctx_used,
            interrupted,
            limit: crate::engine::pass_limit(generated, max_tokens, bound, interrupted),
            usage: None,
            spec,
            prefill_tokens: 0,
            prefill_secs: 0.0,
        })
    }

    fn generate_aside(
        &mut self,
        prompt: &str,
        opts: &GenerationOptions,
        interrupt: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(EngineEvent),
    ) -> Result<GenerationStats, EngineError> {
        // Step 1 (§4.2): freeze the live main-task KV — transcript, partial
        // reply, and cursor — in a snapshot before touching the session.
        let session = self.ensure_session()?;
        let snapshot = SessionSnapshot::capture(session)?;

        // Step 3: restore is unconditional. The guard reloads the snapshot on
        // every exit path (success, `?` error, interrupt) so an aside can
        // never leave the main task's KV corrupted. Declared before the
        // destructive run and after `snapshot` so it drops first, while the
        // snapshot buffer is still alive.
        let _restore = RestoreOnDrop::new(|| {
            let _ = snapshot.restore(session);
        });

        // Step 4: the aside's tokens must not perturb the main context
        // accounting. The token transcript is the only mutable state `generate`
        // mutates; keep it in place so the aside's reconciliation still reuses
        // the shared transcript prefix, and restore this copy afterwards so the
        // aside's own reply (and the truncation its divergent prompt caused)
        // never leaks into the main task's transcript.
        let saved_transcript = self.transcript.clone();

        // Step 2: answer destructively on the same session. `ds4_session_sync`
        // rolls the cursor back to the common prefix with the frozen KV (the
        // transcript; the partial reply diverges) and prefills only the framed
        // question, then samples the answer. Greedy is forced off (a constant
        // `false` sampler mode) and tool-call denial is the caller's concern
        // (it drops `finished().calls`); the engine simply streams Text.
        let result = self.generate(
            crate::engine::Prompt::Flat(prompt),
            opts,
            interrupt,
            &|| false,
            on_event,
        );

        // Restore the main task's transcript regardless of the aside's
        // outcome; the KV itself is restored when `_restore` drops next.
        self.transcript = saved_transcript;
        result
    }

    fn supports_aside(&self) -> bool {
        true
    }

    fn generate_aside_forked(
        &mut self,
        prompt: &str,
        opts: &GenerationOptions,
        interrupt: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(EngineEvent),
    ) -> Result<GenerationStats, EngineError> {
        // The whole aside runs on a sibling session. Compare `generate_aside`
        // above: no snapshot, no `RestoreOnDrop`, no transcript save/restore —
        // all three exist there only because it answers destructively on the
        // live session. Here nothing of `self` is written, so there is nothing
        // to undo, on any exit path.
        //
        // The fork's KV is freed when it drops at the end of this call.
        let mut aside = self.fork()?;
        aside.generate(
            crate::engine::Prompt::Flat(prompt),
            opts,
            interrupt,
            &|| false,
            on_event,
        )
    }

    fn supports_forked_aside(&self) -> bool {
        true
    }

    fn generate_multiplexed(
        &mut self,
        main_prompt: &str,
        aside_prompt: &str,
        opts: &GenerationOptions,
        interrupt: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(crate::engine::AsideStream, EngineEvent),
        on_stream_end: &mut dyn FnMut(crate::engine::AsideStream),
    ) -> Result<(GenerationStats, GenerationStats), EngineError> {
        use crate::engine::AsideStream;
        use crate::slice::{JobId, SliceRunner};

        // Fork first: if the fork is refused there is nothing to undo, and the
        // caller can still fall back to the freeze/answer/resume path.
        let mut aside = Ds4HostSession::from_session(self.fork()?);

        // Lend our own live session to the rotation. It has to be owned by a
        // `Ds4HostSession` to be sliceable, so it moves out and back; the
        // placeholder is never generated on.
        let placeholder = Self::from_model(Arc::clone(&self.model));
        let mut main = Ds4HostSession::from_session(std::mem::replace(self, placeholder));

        // The runner polls an `AtomicBool` per job; bridge the caller's
        // closure onto one shared flag, since an interrupt means "stop the
        // whole thing" here.
        let stop = Arc::new(AtomicBool::new(false));
        let outcomes = {
            let mut runner = SliceRunner::new(crate::host::DEFAULT_SLICE_TOKENS);
            runner.add(
                &mut main,
                main_prompt.to_owned(),
                opts.clone(),
                Arc::clone(&stop),
            );
            // The aside gets the larger share: it is a short question with the
            // user waiting on it, while the main task is background progress.
            runner.add_weighted(
                &mut aside,
                aside_prompt.to_owned(),
                opts.clone(),
                Arc::clone(&stop),
                crate::slice::ASIDE_SLICE_WEIGHT,
            );
            let stream_of = |id: JobId| {
                if id == JobId(0) {
                    AsideStream::Main
                } else {
                    AsideStream::Aside
                }
            };
            runner.run_with(
                &mut |id, ev| {
                    if interrupt() {
                        stop.store(true, Ordering::Relaxed);
                    }
                    on_event(stream_of(id), ev);
                },
                &mut |id| on_stream_end(stream_of(id)),
            )
        };

        // Take the live session back before surfacing any error, so a failed
        // aside never strands the main task in the placeholder.
        *self = main.into_session();

        let mut it = outcomes.into_iter();
        let main_stats = it.next().expect("job 0 was added").result?;
        let aside_stats = it.next().expect("job 1 was added").result?;
        Ok((main_stats, aside_stats))
    }

    fn supports_multiplexing(&self) -> bool {
        true
    }

    fn warm_reset(&mut self, system: &str) -> Result<(), EngineError> {
        self.warm_tokens =
            self.model
                .build_system_tokens(system, self.trusted_system_len, self.think);
        Ok(())
    }

    fn set_trusted_system_prefix(&mut self, len: usize) {
        if self.trusted_system_len == len {
            return;
        }
        // The system prompt's tokens change, so everything cached below them
        // does too. Same reset as a `max` toggle: drop the token transcript and
        // the live KV rather than letting a common-prefix probe walk into
        // tokens that no longer match.
        self.trusted_system_len = len;
        self.transcript = TokenTranscript::new();
        self.warm_tokens = Ds4TokensGuard::new();
        if !self.session.is_null() {
            // SAFETY: session is non-null and owned by us.
            unsafe { ffi::ds4_session_invalidate(self.session) };
        }
    }

    fn set_think_mode(&mut self, mode: ThinkMode) {
        if self.think == mode {
            return;
        }
        // Only a change of effort preamble changes the prompt prefix; `Off` vs
        // `Medium` lives entirely in the per-turn assistant prefix, which is
        // re-derived every turn and never cached. So a level change that keeps
        // the preamble where it is costs nothing.
        let numeric = crate::engine::numeric_thinking_model(&self.model_name());
        let prefix_changed = self.think.effort_prefix(numeric) != mode.effort_prefix(numeric);
        self.think = mode;
        if prefix_changed {
            // The whole token buffer now starts with the wrong prefix. Drop it
            // so the next turn retokenizes from text, and invalidate the live
            // KV — the C's `ds4_session_invalidate` in `repl_chat_apply_max_prefix`.
            self.transcript = TokenTranscript::new();
            self.warm_tokens = Ds4TokensGuard::new();
            if !self.session.is_null() {
                // SAFETY: session is non-null and owned by us.
                unsafe { ffi::ds4_session_invalidate(self.session) };
            }
        }
    }

    fn warm_append(&mut self, text: Option<&str>) -> Result<(), EngineError> {
        if let Some(text) = text {
            let msg = self.model.message_tokens("user", text);
            self.warm_tokens.push_all(&msg);
        }
        Ok(())
    }

    // The two halves of the system prompt already reach the tokenizer as
    // separate calls — `append_system_text` sends the trusted span through
    // `ds4_tokenize_rendered_chat` and the remainder through
    // `ds4_chat_append_message` — so the boundary between them is a hard token
    // boundary no BPE merge can straddle. That is what makes it a legal place
    // to keep a checkpoint.
    fn splits_system_tail(&self) -> bool {
        true
    }

    fn warm_append_system(&mut self, text: &str) -> Result<(), EngineError> {
        // Append in place so V4.1 sees the existing system marker and does not
        // insert another one at the trusted/plain boundary.
        self.model
            .append_system_text(&mut self.warm_tokens, text, 0);
        Ok(())
    }

    fn warm_sync(&mut self, on_event: &mut dyn FnMut(EngineEvent)) -> Result<bool, EngineError> {
        // An interrupted generation leaves the thread-local cancel flag raised
        // and `cancel_cb` still registered on the session; `generate`/`prefill`
        // reset it on entry but this path never did, so the sync below would
        // stop at once with `SYNC_INTERRUPTED` and report a failed prefill.
        cancel_clear();
        let total = self.warm_tokens.len();
        let session = self.ensure_session()?;
        // The prompt tiers prefill unsteered under `--dir-steering-from user`.
        self.hold_steering(true);
        // SAFETY: session and tokens are valid.
        let cached = unsafe { ffi::ds4_session_common_prefix(session, self.warm_tokens.as_ptr()) };
        // SAFETY: session valid.
        let live = unsafe { ffi::ds4_session_pos(session) };
        if cached >= total {
            kv_debug(|| format!("warm: prompt={total} live={live} prefill=0 (already cached)"));
            return Ok(false);
        }
        kv_debug(|| {
            let mut s = format!(
                "warm: prompt={total} cached={cached} prefill={}",
                total - cached
            );
            if cached == 0 && live > 0 {
                let _ = write!(
                    s,
                    "\n  full rebuild: warm prompt shares no prefix with a {live}-token live KV"
                );
            }
            s
        });
        on_event(EngineEvent::Prefill(PrefillProgress::primed(cached, total)));
        let mut progress = ProgressCtx {
            on_event: &mut *on_event,
            interrupt: &|| false,
            start: std::time::Instant::now(),
            base: cached.clamp(0, total),
            total,
        };
        let progress_ptr = (&raw mut progress).cast::<std::os::raw::c_void>();
        // SAFETY: session valid; progress outlives the sync and the callback is
        // cleared right after.
        unsafe {
            ffi::ds4_session_set_display_progress(session, Some(progress_cb), progress_ptr);
            // Qwen3.8 prefill reports only on the chunk hook.
            ffi::ds4_session_set_progress(session, Some(progress_cb), progress_ptr);
        }
        let mut err = [0_i8; 512];
        // SAFETY: session, tokens, and err buffer are valid.
        let rc = unsafe {
            ffi::ds4_session_sync(
                session,
                self.warm_tokens.as_ptr(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        // SAFETY: session valid; clearing before ProgressCtx drops.
        unsafe { ffi::ds4_session_set_display_progress(session, None, std::ptr::null_mut()) };
        if rc != 0 {
            return Err(sync_error(rc, &err, "context prefill"));
        }
        Ok(true)
    }

    fn count_tokens(&self, text: &str) -> i32 {
        self.model.count_tokens(text)
    }

    fn ctx_size(&self) -> i32 {
        self.model.ctx_size
    }

    fn model_name(&self) -> String {
        self.model.model_name()
    }

    fn get_kv(&mut self) -> Option<crate::kvcache::KVCache> {
        if self.session.is_null() {
            return None;
        }
        // Image-conditioned KV must never reach the text-keyed disk cache: the
        // disk payload carries no image identity, so a restore would serve a
        // different image's tokens as a cache hit (C parity: the server's
        // `server_can_store_live_prefix` gate). Refuse capture while the live
        // session holds vision state.
        if !self.vision_spans.is_empty() {
            return None;
        }
        // SAFETY: session is valid (checked above).
        if unsafe { ffi::ds4_session_has_vision_state(self.session) } {
            return None;
        }
        // Reuse the single snapshot primitive (src/snapshot.rs) rather than
        // hand-rolling the FFI: capture owns an engine buffer and frees it on
        // drop; we copy the payload out for the caller to persist. The token
        // transcript rides in the value so a restore reconstructs the exact
        // token buffer the KV was captured with.
        let t0 = std::time::Instant::now();
        let snap = SessionSnapshot::capture(self.session).ok()?;
        let captured = t0.elapsed();
        let bytes = snap.as_bytes().len();
        let t1 = std::time::Instant::now();
        let out = crate::kvcache::KVCache::new(snap.as_bytes().to_vec(), self.transcript.clone());
        let copied = t1.elapsed();
        // Capture is a full copy of the KV prefix out of the backend, so its
        // cost scales with the conversation, not with the turn. Anything that
        // wants to snapshot more often than once a turn has to justify itself
        // against these two numbers.
        kv_debug(|| {
            format!(
                "get_kv: {:.1} MB captured in {:.0} ms (+{:.0} ms to copy out)",
                crate::session::to_mb(bytes as u64),
                captured.as_secs_f64() * 1e3,
                copied.as_secs_f64() * 1e3,
            )
        });
        Some(out)
    }

    fn set_kv(&mut self, cache: &crate::kvcache::KVCache) -> Result<(), EngineError> {
        let session = self.ensure_session()?;
        // Persisted bytes go through the non-owning restore path: the engine
        // copies from a transient struct and never frees it (snapshot.rs,
        // FINDINGS.md).
        let t0 = std::time::Instant::now();
        SessionSnapshot::restore_bytes(session, cache.kv())?;
        // The other half of the trade: restoring here is what a forced rebuild
        // would otherwise pay as a prefill from token zero.
        kv_debug(|| {
            format!(
                "set_kv: {:.1} MB restored in {:.0} ms",
                crate::session::to_mb(cache.kv().len() as u64),
                t0.elapsed().as_secs_f64() * 1e3,
            )
        });
        self.transcript = cache.transcript().clone();
        Ok(())
    }

    fn can_release_gpu(&self) -> bool {
        // Dropping this session closes the model only when no sibling (a fork,
        // a host session) still holds the `Arc`: the last owner's drop is what
        // runs `ds4_engine_close`, which frees the Metal state and the lock.
        Arc::strong_count(&self.model) == 1
    }

    fn release_session(&mut self) -> bool {
        if self.session.is_null() {
            return false;
        }
        // Mirror get_kv's two vision gates exactly: `vision_spans` is plank's
        // own record, the FFI check is the engine's internal one, and either
        // being non-empty means a rebuilt session would re-prefill image
        // token positions with no embeddings behind them — silently
        // ungrounded. Refuse the yield the same way `get_kv` refuses to
        // capture such a session.
        if !self.vision_spans.is_empty() {
            kv_debug(|| "release_session: declined, session holds vision state".to_owned());
            return false;
        }
        // SAFETY: session is non-null (checked above).
        if unsafe { ffi::ds4_session_has_vision_state(self.session) } {
            kv_debug(|| "release_session: declined, engine holds vision state".to_owned());
            return false;
        }
        // SAFETY: session is non-null and owned by this engine; ds4_session_free
        // is the matching destructor for ds4_session_new.
        unsafe { ffi::ds4_session_free(self.session) };
        self.session = std::ptr::null_mut();
        // `warm_tokens` and `vision_spans` describe the live prompt, not the
        // freed native session: they are what the next `warm_sync` resends into
        // whatever session `ensure_session` recreates lazily. Clearing them
        // here would throw away the very transcript this design means to
        // rebuild from, and would leave `warm_sync`'s common-prefix probe
        // comparing against nothing. Only the session handle is destroyed.
        kv_debug(|| "release_session: live KV freed for memory pressure".to_owned());
        true
    }

    // ── Vision ───────────────────────────────────────────────────────────

    fn has_vision(&self) -> bool {
        // SAFETY: engine pointer is valid for the life of the model.
        unsafe { ffi::ds4_engine_has_vision(self.model.engine) }
    }

    fn spec_capable(&self) -> bool {
        // The same reading the draft gate takes: a support model that proposes
        // blocks rather than single tokens. Asking the engine beats trusting
        // the config — `--mtp` is on by default, and a run whose support
        // GGUF never loaded would otherwise claim speculation it cannot do.
        // SAFETY: engine pointer is valid for the life of the model.
        unsafe { ffi::ds4_engine_mtp_draft_tokens(self.model.engine) > 1 }
    }

    fn vision_encode_file(
        &mut self,
        path: &str,
    ) -> Result<crate::engine::VisionEmbedding, EngineError> {
        let c_path =
            CString::new(path).map_err(|_| EngineError::new("image path contains a NUL byte"))?;
        let mut emb = ffi::Ds4VisionEmbedding::default();
        let mut err = [0_i8; 256];
        // SAFETY: engine valid; `emb` is a valid out-ptr; err buffer valid.
        let rc = unsafe {
            ffi::ds4_engine_vision_encode_file(
                self.model.engine,
                c_path.as_ptr(),
                &raw mut emb,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc == 0 {
            return Err(EngineError::new(cstr_message(&err, "view_image failed")));
        }
        // SAFETY: engine valid.
        let n_embd = unsafe { ffi::ds4_engine_embd_dim(self.model.engine) };
        // Every field has to be read *before* the free below:
        // `ds4_vision_embedding_free` memsets the struct, so anything read
        // after it comes back zero — which used to leave `layout` and the
        // token grid at 0 and made the C reject the embedding ("invalid
        // DeepSeek vision embedding layout") on every append.
        let token_count = emb.token_count;
        let layout = emb.layout;
        let grid_width = emb.grid_width;
        let grid_height = emb.grid_height;
        let width = emb.width;
        let height = emb.height;
        let content_width = emb.content_width;
        let content_height = emb.content_height;
        let fingerprint = emb.fingerprint;
        let data = if token_count > 0 && n_embd > 0 && !emb.data.is_null() {
            let len = usize::try_from(token_count)
                .ok()
                .and_then(|t| t.checked_mul(usize::try_from(n_embd).ok()?))
                .unwrap_or(0);
            // SAFETY: the engine allocated `len` floats at `emb.data` on
            // success; copying them out before freeing the C buffer.
            let slice = unsafe { std::slice::from_raw_parts(emb.data, len) };
            let v = slice.to_vec();
            // SAFETY: we own `emb` and must free the C buffer now that we've
            // copied the data out.
            unsafe { ffi::ds4_vision_embedding_free(&raw mut emb) };
            v
        } else {
            // SAFETY: safe to free even a zeroed struct.
            unsafe { ffi::ds4_vision_embedding_free(&raw mut emb) };
            Vec::new()
        };
        Ok(crate::engine::VisionEmbedding {
            data,
            token_count,
            layout,
            grid_width,
            grid_height,
            width,
            height,
            content_width,
            content_height,
            fingerprint,
        })
    }

    fn set_pending_images(&mut self, images: Vec<(String, crate::engine::VisionImage)>) {
        self.pending_images = images;
    }

    #[cfg(ds4_engine)]
    fn supports_decide(&self) -> bool {
        !self.decide_letters.is_empty()
    }

    #[cfg(ds4_engine)]
    fn decide(
        &mut self,
        state: &str,
        question: &crate::decide::Question,
    ) -> Result<crate::decide::RawVerdict, EngineError> {
        if self.decide_letters.is_empty() {
            return Err(EngineError::unsupported());
        }
        // An option list longer than the answer-letter set is a caller/type
        // mismatch, not a model failure — reject it before touching the
        // session so the error names the real problem instead of surfacing
        // as a bogus "logprob read failed" once the loop below runs dry on
        // `decide_letters`.
        if question.options.len() > self.decide_letters.len() {
            return Err(EngineError::new(format!(
                "question has {} options but only {} answer letters are available",
                question.options.len(),
                self.decide_letters.len()
            )));
        }
        let s = self.decide_session()?;
        // Both failure paths below drop the decision session rather than
        // leaving it cached: a part-way prefill or a refused logprob read can
        // leave the C's `checkpoint_valid` clear, and reusing that session
        // would turn one bad call into a permanently broken capability.
        if let Err(e) = self.decide_prefill(s, state, question) {
            self.discard_decide_session();
            return Err(e);
        }

        let mut logprobs = Vec::with_capacity(question.options.len());
        for i in 0..question.options.len() {
            // `decide_letters.len() >= options.len()` was checked above, so
            // this is always `Some`.
            let tok = self.decide_letters[i];
            let mut sc = ffi::Ds4TokenScore::default();
            // SAFETY: session is valid; sc is a valid out-ptr.
            if unsafe { ffi::ds4_session_token_logprob(s, tok, &raw mut sc) } != 1 {
                self.discard_decide_session();
                return Err(EngineError::new("decision logprob read failed"));
            }
            logprobs.push(sc.logprob);
        }

        // How much of the model's probability sat on the letters at all.
        // A question it wanted to answer in prose leaves this near zero,
        // and `score` abstains rather than reading a ranking off noise.
        let letter_mass: f32 = logprobs.iter().map(|lp| lp.exp()).sum();

        // `letter_mass` decides whether the answer is trusted at all, and it
        // is the one quantity no test without a real model can observe: if it
        // routinely lands under `MIN_LETTER_MASS` the gate abstains on
        // everything and is a silent no-op — working exactly as written and
        // achieving nothing. Set `PLANK_DECIDE_DEBUG` to watch it on a real
        // model before trusting a threshold.
        if std::env::var_os("PLANK_DECIDE_DEBUG").is_some() {
            eprintln!(
                "[decide] letter_mass={letter_mass:.4} logprobs={logprobs:?} q={:?}",
                question.text
            );
        }

        Ok(crate::decide::score(
            &logprobs,
            crate::decide::DEFAULT_ABSTAIN_FLOOR,
            letter_mass,
        ))
    }
}

impl Drop for Ds4Session {
    fn drop(&mut self) {
        if !self.session.is_null() {
            // SAFETY: the session was created by us and not yet freed. The
            // model (weights + Metal context) is dropped separately when its
            // Arc refcount reaches zero (design §4).
            unsafe { ffi::ds4_session_free(self.session) };
        }
        #[cfg(ds4_engine)]
        if let Some(d) = self.decide_session.take() {
            // SAFETY: created by `decide_session()` and not yet freed.
            unsafe { ffi::ds4_session_free(d) };
        }
        // Free any vision span embedding buffers still owned by this session.
        self.free_vision_spans();
    }
}

/// Resumable per-generation state for the cooperative scheduler (design §5):
/// captured once the suffix prefill completes, then advanced K tokens at a time.
#[derive(Debug)]
struct GenState {
    opts: GenerationOptions,
    rng: u64,
    eos: i32,
    generated: i32,
    max_tokens: i32,
    /// Which bound set `max_tokens`, for [`GenerationStats::limit`].
    bound: crate::engine::GenLimit,
    reply_tokens: Vec<i32>,
    reply_text: String,
    /// Cross-token UTF-8 carry — see [`Ds4Model::token_bytes`].
    utf8: crate::engine::Utf8Stream,
    start: std::time::Instant,
    /// Token count and instant at which this pass crossed the warmup, for the
    /// steady decode rate. `None` until it does.
    steady_mark: Option<(std::time::Instant, i32)>,
}

/// A [`HostSession`] wrapping a [`Ds4Session`] for the shared engine: it runs
/// generation in resumable K-token slices so the scheduler can interleave many
/// sessions on the one GPU thread (design §5). All calls run on that thread.
#[derive(Debug)]
pub struct Ds4HostSession {
    inner: Ds4Session,
    /// The pending request captured by `begin`; prefilled on the first advance.
    pending: Option<(String, GenerationOptions)>,
    /// Active resumable generation state; `None` before prefill / after finish.
    active: Option<GenState>,
}

impl Ds4HostSession {
    /// Wraps an owned session so it can be driven in resumable K-token slices.
    #[must_use]
    pub fn from_session(inner: Ds4Session) -> Self {
        Self {
            inner,
            pending: None,
            active: None,
        }
    }

    /// Unwraps the session, discarding any slicing state. Used to hand a live
    /// session back to its owner after it has been lent to a
    /// [`SliceRunner`](crate::slice::SliceRunner).
    #[must_use]
    pub fn into_session(self) -> Ds4Session {
        self.inner
    }

    /// Non-preemptible suffix prefill (design §5, §11.8). Builds the prompt,
    /// syncs the session, and returns the initial [`GenState`], or `Err(stats)`
    /// if interrupted during prefill.
    fn prefill(
        &mut self,
        transcript: &str,
        opts: &GenerationOptions,
        interrupt: &AtomicBool,
        on_event: &mut dyn FnMut(EngineEvent),
    ) -> Result<Result<GenState, GenerationStats>, EngineError> {
        // Reconcile the token transcript and build the prompt (see
        // `Ds4Session::build_prompt`) — the token buffer is the source of truth.
        let tokens = self
            .inner
            .build_prompt(transcript, opts.think_mode, opts.continue_reply);
        let prompt_len = tokens.len();
        let session = self.inner.ensure_session()?;

        cancel_clear();
        // SAFETY: session valid; cancel_cb reads a thread-local flag.
        unsafe { ffi::ds4_session_set_cancel(session, Some(cancel_cb), std::ptr::null_mut()) };

        // SAFETY: session and tokens are valid.
        let cached = unsafe { ffi::ds4_session_common_prefix(session, tokens.as_ptr()) };
        on_event(EngineEvent::Prefill(PrefillProgress::primed(
            cached, prompt_len,
        )));

        let poll = || interrupt.load(Ordering::SeqCst);
        let mut err = [0_i8; 512];
        let mut progress = ProgressCtx {
            on_event,
            interrupt: &poll,
            start: std::time::Instant::now(),
            base: cached.clamp(0, prompt_len),
            total: prompt_len,
        };
        let progress_ptr = (&raw mut progress).cast::<std::os::raw::c_void>();
        // SAFETY: session valid; progress outlives the sync; cleared right after.
        unsafe {
            ffi::ds4_session_set_display_progress(session, Some(progress_cb), progress_ptr);
            // Qwen3.8 prefill reports only on the chunk hook.
            ffi::ds4_session_set_progress(session, Some(progress_cb), progress_ptr);
        }
        // SAFETY: session, tokens, and err buffer valid.
        let sync_rc =
            unsafe { ffi::ds4_session_sync(session, tokens.as_ptr(), err.as_mut_ptr(), err.len()) };
        // SAFETY: session valid; clearing before ProgressCtx drops.
        unsafe { ffi::ds4_session_set_display_progress(session, None, std::ptr::null_mut()) };
        if sync_rc != 0 {
            if interrupt.load(Ordering::SeqCst) || cancel_reason() != CancelReason::None {
                return Ok(Err(GenerationStats {
                    interrupted: true,
                    ctx_used: prompt_len,
                    ..GenerationStats::default()
                }));
            }
            return Err(sync_error(sync_rc, &err, "prompt processing"));
        }

        // SAFETY: session valid.
        let ctx = unsafe { ffi::ds4_session_ctx(session) };
        let pos = unsafe { ffi::ds4_session_pos(session) };
        let (max_tokens, bound) =
            crate::engine::pass_budget(opts.n_predict, ctx - pos, opts.ctx_reserve);
        // SAFETY: engine valid.
        let eos = unsafe { ffi::ds4_token_eos(self.inner.model.engine) };
        Ok(Ok(GenState {
            opts: opts.clone(),
            rng: if opts.seed != 0 {
                opts.seed
            } else {
                0x2545_f491_4f6c_dd1d
            },
            eos,
            generated: 0,
            max_tokens,
            bound,
            reply_tokens: Vec::new(),
            reply_text: String::new(),
            utf8: crate::engine::Utf8Stream::default(),
            start: std::time::Instant::now(),
            steady_mark: None,
        }))
    }

    /// Builds the terminal stats and appends the sampled reply to the token
    /// transcript (see [`Ds4Session::record_reply`]).
    fn finalize(&mut self, interrupted: bool) -> GenerationStats {
        let mut st = self
            .active
            .take()
            .expect("finalize called without an active generation");
        let mut reply_text = st.reply_text;
        // An incomplete trailing sequence at end of stream decodes lossily;
        // mid-stream characters were already reassembled by the carry.
        reply_text.push_str(&st.utf8.flush());
        self.inner.record_reply(
            reply_text,
            &st.reply_tokens,
            &[],
            st.opts.think_mode,
            self.inner.reopened,
        );
        let secs = st.start.elapsed().as_secs_f64();
        // SAFETY: session valid (created during prefill).
        let ctx_used = unsafe { ffi::ds4_session_pos(self.inner.session) };
        GenerationStats {
            generated: st.generated,
            tps: if secs > 0.0 {
                f64::from(st.generated) / secs
            } else {
                0.0
            },
            steady_tps: steady_rate(st.steady_mark, st.generated),
            ctx_used,
            interrupted,
            limit: crate::engine::pass_limit(st.generated, st.max_tokens, st.bound, interrupted),
            usage: None,
            // The host-session path does not drive the speculative entry point.
            spec: crate::engine::SpecStats::default(),
            prefill_tokens: 0,
            prefill_secs: 0.0,
        }
    }
}

impl HostSession for Ds4HostSession {
    fn begin(&mut self, transcript: String, opts: GenerationOptions) {
        // Stash the request; prefill runs on the first advance so it happens on
        // the GPU thread (non-preemptible, §5).
        self.pending = Some((transcript, opts));
        self.active = None;
    }

    fn advance(
        &mut self,
        k: usize,
        interrupt: &AtomicBool,
        sink: &mut dyn FnMut(EngineEvent),
    ) -> Result<Option<GenerationStats>, EngineError> {
        // First slice: run the non-preemptible prefill.
        if self.active.is_none() {
            let Some((transcript, opts)) = self.pending.take() else {
                return Ok(Some(GenerationStats::default()));
            };
            match self.prefill(&transcript, &opts, interrupt, sink)? {
                Ok(state) => self.active = Some(state),
                Err(stats) => return Ok(Some(stats)),
            }
        }

        // Produce up to k tokens, ceding after the slice (§5).
        let mut produced = 0usize;
        loop {
            let st = self.active.as_mut().expect("gen present after prefill");
            if interrupt.load(Ordering::SeqCst) {
                cancel_request(CancelReason::User);
                return Ok(Some(self.finalize(true)));
            }
            if st.generated >= st.max_tokens {
                return Ok(Some(self.finalize(false)));
            }
            if produced >= k {
                return Ok(None);
            }
            if st.steady_mark.is_none()
                && st.start.elapsed().as_secs_f64() >= crate::engine::STEADY_WARMUP_SECS
            {
                st.steady_mark = Some((std::time::Instant::now(), st.generated));
            }
            let session = self.inner.session;
            // SAFETY: session valid; rng is a valid out-ptr. Greedy is off in
            // the shared/serve path (server samples per opts).
            let token = unsafe {
                ffi::ds4_session_sample(
                    session,
                    st.opts.temperature,
                    0,
                    st.opts.top_p,
                    st.opts.min_p,
                    &raw mut st.rng,
                )
            };
            if token == st.eos {
                return Ok(Some(self.finalize(false)));
            }
            let mut err = [0_i8; 512];
            // SAFETY: session valid; err buffer valid.
            let eval_rc =
                unsafe { ffi::ds4_session_eval(session, token, err.as_mut_ptr(), err.len()) };
            if eval_rc != 0 {
                self.active = None;
                return Err(EngineError::new(cstr_message(&err, "decode failed")));
            }
            let text = st.utf8.push(self.inner.model.token_bytes(token));
            st.reply_tokens.push(token);
            // Feeds the status bar's expert-routing glyph; see `crate::experts`.
            crate::status::note_routed_token(token);
            if !text.is_empty() {
                st.reply_text.push_str(&text);
                sink(EngineEvent::Text(text));
            }
            st.generated += 1;
            produced += 1;
        }
    }

    fn ctx_tokens(&self) -> i32 {
        if self.inner.session.is_null() {
            return 0;
        }
        // SAFETY: session valid (created in spawn, freed only on drop).
        unsafe { ffi::ds4_session_pos(self.inner.session) }
    }

    fn snapshot_bytes(&mut self) -> Option<Vec<u8>> {
        self.inner.capture_bytes()
    }

    fn restore_bytes(&mut self, bytes: &[u8]) -> Result<(), EngineError> {
        self.inner.load_bytes(bytes)?;
        // The restored KV supersedes any generation this slot had queued.
        self.pending = None;
        self.active = None;
        Ok(())
    }
}

/// Owns a `Ds4Tokens` value and frees its buffer on drop.
#[derive(Debug)]
struct Ds4TokensGuard(ffi::Ds4Tokens);

impl Ds4TokensGuard {
    fn new() -> Self {
        Self(ffi::Ds4Tokens::default())
    }
    fn as_mut_ptr(&mut self) -> *mut ffi::Ds4Tokens {
        &raw mut self.0
    }
    fn as_ptr(&self) -> *const ffi::Ds4Tokens {
        &raw const self.0
    }
    fn len(&self) -> i32 {
        self.0.len
    }

    /// The token ids as a borrowed slice.
    fn as_slice(&self) -> &[i32] {
        let Ok(len) = usize::try_from(self.0.len) else {
            return &[];
        };
        if self.0.v.is_null() || len == 0 {
            return &[];
        }
        // SAFETY: v points to len valid i32s owned by the ds4 token vector.
        unsafe { std::slice::from_raw_parts(self.0.v, len) }
    }

    /// The token ids from `base` onward — used to isolate one message's tokens
    /// past the chat-template preamble.
    fn slice_from(&self, base: usize) -> &[i32] {
        self.as_slice().get(base..).unwrap_or(&[])
    }

    /// Copies the token ids into an owned `Vec`.
    fn to_vec(&self) -> Vec<i32> {
        self.as_slice().to_vec()
    }

    /// Appends every id in `tokens` to the buffer.
    fn push_all(&mut self, tokens: &[i32]) {
        for &t in tokens {
            // SAFETY: self.0 is a valid ds4 token vector.
            unsafe { ffi::ds4_tokens_push(self.as_mut_ptr(), t) };
        }
    }
}

impl Drop for Ds4TokensGuard {
    fn drop(&mut self) {
        // SAFETY: the token buffer was allocated by ds4 and not yet freed.
        unsafe { ffi::ds4_tokens_free(&raw mut self.0) };
    }
}

/// The `--mtp-model` companion, checked against the family of the *main* model.
///
/// The engine cannot be asked which companion it wants: it detects the family
/// while opening, and the path has to be in the options struct before that
/// call. So the family is read from the main model's own GGUF metadata and the
/// companion is warned about here, ahead of `ds4_engine_open`.
///
/// There used to be a second slot, `ple_path`, for the Qwen3.8 n-gram sidecar.
/// Upstream now ships those n-grams inside the Qwen GGUF itself and deleted the
/// field from `ds4_engine_options`, so every family Qwen included fills the one
/// drafter slot or none.
fn mtp_companion(family: crate::gguf::ModelFamily, companion: Option<&Path>) -> Option<&Path> {
    if let Some(c) = companion {
        warn_on_companion_mismatch(family, c);
    }
    companion
}

/// Warns when the `--mtp-model` companion is not the kind this family wants.
///
/// The companion GGUFs name themselves: `deepseek4-dspark` for a `DSpark`
/// draft checkpoint, `qwen4-exp-ple` for a Qwen n-gram sidecar. Passing the
/// wrong one otherwise surfaces as the engine refusing a tensor it cannot
/// find, several hundred lines from the flag that caused it.
///
/// A warning rather than an error: the check is a heuristic on a metadata
/// string, and the engine's own validation is the authority. It must never be
/// what stops a load the engine would have accepted.
fn warn_on_companion_mismatch(family: crate::gguf::ModelFamily, companion: &Path) {
    let Some(arch) = crate::gguf::architecture(companion) else {
        return;
    };
    // DSpark, pipeline execution and non-Metal backends are not implemented
    // for V4.1 (`refs/ds4/docs/MODELS.md`, as of commit bd66c40) — there is no
    // V4.1 drafter architecture to name, real or invented.
    if family == crate::gguf::ModelFamily::Ds41 {
        eprintln!(
            "warning: --mtp {} was given, but DSpark speculative decoding is not implemented for DeepSeek V4.1 Flash",
            companion.display()
        );
        return;
    }
    let expected = match family {
        crate::gguf::ModelFamily::Qwen => "qwen4-exp-ple",
        crate::gguf::ModelFamily::Ds4 | crate::gguf::ModelFamily::Ds41 => "deepseek4-dspark",
        // Gemma and Flint never open on this engine and have no drafter to
        // compare to.
        crate::gguf::ModelFamily::Gemma
        | crate::gguf::ModelFamily::Flint
        | crate::gguf::ModelFamily::Inkling => return,
    };
    if arch != expected {
        eprintln!(
            "warning: --mtp {} reports architecture {arch:?}, but this model wants {expected:?}",
            companion.display()
        );
    }
}

fn cstr_message(buf: &[i8], fallback: &str) -> String {
    if buf.first().copied().unwrap_or(0) == 0 {
        return fallback.to_string();
    }
    // SAFETY: buf is NUL-terminated within its length by the C callee.
    let s = unsafe { CStr::from_ptr(buf.as_ptr()) };
    s.to_string_lossy().into_owned()
}

/// The reasoning discriminant recorded on an assistant span.
///
/// Saturating, because the span field is one byte while a V4.1 effort rides at
/// `1000 + n`: every explicit effort therefore tags as 255, distinct from the
/// three named modes, which keep the C's 0/1/2 as they always had.
fn think_span_tag(think: ThinkMode) -> u8 {
    u8::try_from(ds4_think(think).0).unwrap_or(u8::MAX)
}

/// Maps the engine-agnostic think mode to ds4's.
fn ds4_think(think: ThinkMode) -> ffi::Ds4ThinkMode {
    match think {
        ThinkMode::Off => ffi::Ds4ThinkMode::NONE,
        // `Low` is `HIGH` to the engine — the brevity request lives entirely in
        // the prompt preamble, since the engine has no level below `HIGH`.
        ThinkMode::Low | ThinkMode::Medium => ffi::Ds4ThinkMode::HIGH,
        ThinkMode::Max => ffi::Ds4ThinkMode::MAX,
        // The explicit V4.1 effort, `DS4_THINK_LEVEL_BASE + n`.
        ThinkMode::Level(n) => ffi::Ds4ThinkMode::level(n),
    }
}

/// Skips a legacy `plank-replies-v1` splice-cache header, returning the raw KV
/// snapshot bytes that follow so an old session still restores its KV (the new
/// token transcript starts empty, so the next turn rebuilds it from text — one
/// re-prefill, the C's "rebuilt from text" fallback). Payloads with no magic are
/// already raw KV and pass through unchanged. Kept for one release.
///
/// The legacy layout is: magic, `u32` reply count, then per reply
/// `think:u8 ntok:u32 ntok×i32 text_len:u32 text`. We parse it only to find
/// where the KV begins; the replies themselves are discarded.
fn strip_legacy(bytes: &[u8]) -> &[u8] {
    let Some(rest) = bytes.strip_prefix(ds4tokens::LEGACY_REPLIES_MAGIC) else {
        return bytes;
    };
    let mut pos = 0usize;
    let read_u32 = |pos: &mut usize| -> Option<usize> {
        let b = rest.get(*pos..pos.checked_add(4)?)?;
        *pos += 4;
        Some(u32::from_le_bytes(b.try_into().unwrap()) as usize)
    };
    let skip = |pos: &mut usize, n: usize| -> Option<()> {
        let end = pos.checked_add(n)?;
        if end > rest.len() {
            return None;
        }
        *pos = end;
        Some(())
    };
    let mut parse = || -> Option<usize> {
        let count = read_u32(&mut pos)?;
        for _ in 0..count {
            skip(&mut pos, 1)?; // think
            let ntok = read_u32(&mut pos)?;
            skip(&mut pos, ntok.checked_mul(4)?)?; // token ids
            let text_len = read_u32(&mut pos)?;
            skip(&mut pos, text_len)?; // text
        }
        Some(pos)
    };
    match parse() {
        Some(off) => &rest[off..],
        // Malformed legacy header: fall back to treating the whole payload as
        // raw KV (best effort; a load failure just forces a cold prefill).
        None => bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CancelReason, SteeringKey, cancel_cb, cancel_clear, cancel_reason, cancel_request,
        cancelled_by_pressure, request_pressure_cancel, steering_key, steering_variant,
        wants_empty_system,
    };

    /// The backend the linked core was built for, which the model-gated
    /// tests below open on.
    #[cfg(ds4_engine)]
    fn backend() -> crate::ffi::Ds4Backend {
        crate::ffi::built_backend().expect("a ds4_engine build links a core")
    }

    #[test]
    fn an_inert_steering_setup_keys_like_no_steering_at_all() {
        // Both scales at zero edit nothing, so such a run must keep sharing
        // checkpoints with every ordinary run — including ones launched
        // without the flag at all.
        let key = SteeringKey {
            digest: "abc123".to_owned(),
            attn: 0.0,
        };
        assert_eq!(steering_variant(Some(&key), 0.0), "");
        assert_eq!(steering_variant(None, 0.0), "");
        // And a vector that *is* in force never looks like one that is not.
        assert_ne!(steering_variant(Some(&key), 1.0), "");
    }

    #[test]
    fn the_steering_key_separates_vector_and_both_scales() {
        let a = SteeringKey {
            digest: "aaa".to_owned(),
            attn: 0.0,
        };
        let b = SteeringKey {
            digest: "bbb".to_owned(),
            attn: 0.0,
        };
        let a_attn = SteeringKey {
            digest: "aaa".to_owned(),
            attn: 0.5,
        };
        let base = steering_variant(Some(&a), 1.0);
        assert_eq!(base, steering_variant(Some(&a), 1.0), "stable");
        assert_ne!(base, steering_variant(Some(&b), 1.0), "vector keys it");
        assert_ne!(base, steering_variant(Some(&a), 2.0), "ffn scale keys it");
        assert_ne!(base, steering_variant(Some(&a_attn), 1.0), "attn keys it");
        // Attention alone is still an edit, even with the FFN scale at zero.
        assert_ne!(steering_variant(Some(&a_attn), 0.0), "");
    }

    // Pins the trap a real run walked into: `--dir-steering-file X` with both
    // scales at zero loads no vector, so `/steer` can never switch steering on
    // for that session. Offering it would be offering something that fails.
    #[test]
    fn a_vector_passed_at_zero_scale_counts_as_not_loaded() {
        let key = SteeringKey {
            digest: "abc".to_owned(),
            attn: 0.0,
        };
        let key_attn = SteeringKey {
            digest: "abc".to_owned(),
            attn: 0.5,
        };
        // (ffn0, attn, loaded?) -- loaded iff the C had a reason to read the file.
        for (ffn0, k, want) in [
            (0.0, Some(&key), false),
            (1.0, Some(&key), true),
            (-1.0, Some(&key), true),
            // Attention alone is reason enough, even with the FFN scale at zero.
            (0.0, Some(&key_attn), true),
            (1.0, None, false),
        ] {
            let loaded = k.is_some_and(|k| ffn0 != 0.0 || k.attn != 0.0);
            assert_eq!(loaded, want, "ffn0={ffn0} attn={:?}", k.map(|k| k.attn));
        }
    }

    #[test]
    fn the_steering_key_digests_contents_not_the_path() {
        // Rebuilding a direction in place is a different edit under the same
        // name. Keying on the path would hand the new run the old run's KV.
        let dir = std::env::temp_dir().join(format!("plank-steer-key-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("direction.f32");

        std::fs::write(&path, b"first vector").unwrap();
        let first = steering_key(Some(&path), 0.0).expect("readable file keys");
        std::fs::write(&path, b"second vector").unwrap();
        let second = steering_key(Some(&path), 0.0).expect("readable file keys");
        assert_ne!(
            first.digest, second.digest,
            "same path, rewritten contents: must be a different key"
        );

        // No file at all is no key, and neither is an unreadable one — the
        // engine open reports that far better than a cache key could.
        assert!(steering_key(None, 0.0).is_none());
        assert!(steering_key(Some(&dir.join("absent.f32")), 0.0).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wants_empty_system_for_v41_with_trusted_text() {
        assert!(wants_empty_system("DeepSeek V4.1 Flash", "system text"));
    }

    #[test]
    fn wants_empty_system_false_for_v4() {
        assert!(!wants_empty_system("DeepSeek V4 Flash", "system text"));
    }

    #[test]
    fn wants_empty_system_false_when_trusted_is_empty() {
        assert!(!wants_empty_system("DeepSeek V4.1 Flash", ""));
    }

    #[test]
    fn wants_empty_system_false_for_empty_model_name() {
        assert!(!wants_empty_system("", "system text"));
    }

    #[test]
    fn a_user_interrupt_outranks_a_pressure_yield() {
        cancel_clear();
        cancel_request(CancelReason::Pressure);
        assert_eq!(cancel_reason(), CancelReason::Pressure);
        cancel_request(CancelReason::User);
        assert_eq!(
            cancel_reason(),
            CancelReason::User,
            "Esc during a yield must end the turn, not resume it"
        );
    }

    #[test]
    fn a_pressure_yield_never_downgrades_a_user_interrupt() {
        cancel_clear();
        cancel_request(CancelReason::User);
        cancel_request(CancelReason::Pressure);
        assert_eq!(
            cancel_reason(),
            CancelReason::User,
            "pressure must not turn a killed generation into a resumable one"
        );
    }

    #[test]
    fn clear_resets_to_none() {
        cancel_clear();
        cancel_request(CancelReason::Pressure);
        cancel_clear();
        assert_eq!(cancel_reason(), CancelReason::None);
    }

    #[test]
    fn the_cancel_callback_fires_for_either_reason() {
        for reason in [CancelReason::User, CancelReason::Pressure] {
            cancel_clear();
            cancel_request(reason);
            // SAFETY: cancel_cb only reads a thread-local; the pointer is unused.
            assert!(
                unsafe { cancel_cb(std::ptr::null_mut()) },
                "{reason:?} must stop the engine"
            );
        }
        cancel_clear();
        // SAFETY: as above.
        assert!(!unsafe { cancel_cb(std::ptr::null_mut()) });
    }

    #[test]
    fn pressure_is_reported_only_for_a_pressure_stop() {
        cancel_clear();
        assert!(!cancelled_by_pressure());
        request_pressure_cancel();
        assert!(cancelled_by_pressure());
        cancel_request(CancelReason::User);
        assert!(
            !cancelled_by_pressure(),
            "an Esc during a yield ends the turn; it must not look resumable"
        );
    }
    /// The `--mtp` companion reaches the drafter slot unchanged for every
    /// family plank serves: the warning is advisory, never a filter, so a
    /// companion the heuristic dislikes must still be handed to the engine.
    #[test]
    fn the_companion_always_fills_the_drafter_slot() {
        let c = std::path::Path::new("/models/dspark.gguf");
        for family in [
            crate::gguf::ModelFamily::Ds4,
            crate::gguf::ModelFamily::Ds41,
            crate::gguf::ModelFamily::Qwen,
        ] {
            assert_eq!(super::mtp_companion(family, None), None);
            assert_eq!(super::mtp_companion(family, Some(c)), Some(c));
        }
    }

    /// The filter that keeps a position-based callback honest. Both hooks are
    /// installed, so both names must pass; anything else must not be read as a
    /// prompt position.
    #[test]
    fn only_prefill_events_drive_the_prefill_bar() {
        assert!(is_prefill_event("prefill_chunk"), "the Qwen3.8 hook");
        assert!(
            is_prefill_event("prefill_display"),
            "the DeepSeek graph hook"
        );
        for other in ["", "kv_save", "decode", "prefill", "warmup"] {
            assert!(
                !is_prefill_event(other),
                "{other} is not a prefill position"
            );
        }
    }

    use super::{assistant_span_tokens, is_prefill_event, parse_sections, strip_legacy};

    /// The recorded span mirrors the live KV exactly: prefix, rendered reply,
    /// the committed-but-unrendered tail of a cut speculative block, then one
    /// EOS — never two.
    #[test]
    fn assistant_span_keeps_the_committed_tail_and_ends_on_one_eos() {
        let eos = 1;
        // Whole block kept: prefix + reply + EOS, as before.
        assert_eq!(
            assistant_span_tokens(&[9], &[5, 6], &[], eos),
            vec![9, 5, 6, 1]
        );
        // A tool stanza closed mid-block: the extra committed token rides along.
        assert_eq!(
            assistant_span_tokens(&[9], &[5, 6], &[7], eos),
            vec![9, 5, 6, 7, 1]
        );
        // The engine stopped the block on EOS: it is already the last token.
        assert_eq!(
            assistant_span_tokens(&[9], &[5, 6], &[1], eos),
            vec![9, 5, 6, 1]
        );
        // EOS as the very first accepted token of the reply.
        assert_eq!(assistant_span_tokens(&[9], &[], &[1], eos), vec![9, 1]);
    }

    #[test]
    fn strip_legacy_skips_replies_header_to_kv() {
        // Build a legacy `plank-replies-v1` payload by hand: magic, count=1,
        // then one reply (think, ntok=2, 2×i32, text_len, text), then raw KV.
        let kv = b"raw-engine-kv-bytes";
        let mut legacy = Vec::new();
        legacy.extend_from_slice(crate::ds4tokens::LEGACY_REPLIES_MAGIC);
        legacy.extend_from_slice(&1u32.to_le_bytes()); // count
        legacy.push(1u8); // think
        legacy.extend_from_slice(&2u32.to_le_bytes()); // ntok
        legacy.extend_from_slice(&7i32.to_le_bytes());
        legacy.extend_from_slice(&9i32.to_le_bytes());
        legacy.extend_from_slice(&3u32.to_le_bytes()); // text_len
        legacy.extend_from_slice(b"abc");
        legacy.extend_from_slice(kv);
        assert_eq!(strip_legacy(&legacy), kv);
        // A payload with no legacy magic is already raw KV: pass-through.
        assert_eq!(strip_legacy(kv), kv);
    }

    /// A resumed pass generates twice into one assistant message, and the
    /// rendered transcript holds it as one section — so the transcript must
    /// hold one span, or reconciliation diverges there and the next prompt
    /// stops extending the live KV (`docs/DOUBLE-BTW.md` §3).
    ///
    /// Exercises the span bookkeeping directly, without a model: what matters
    /// is that a second reply extends rather than appends, and that the merged
    /// key is what `parse_sections` will produce from the merged message.
    #[test]
    fn a_resumed_reply_extends_one_assistant_span() {
        use crate::ds4tokens::{SectionKey, SpanRole, TokenTranscript};

        // The suspended pass records its partial, raw (trailing newline and
        // all), then the resumed pass records the continuation.
        let mut t = TokenTranscript::new();
        t.push_span(SpanRole::User, 0, "count to three".into(), &[1, 2]);
        t.push_span(SpanRole::Assistant, 0, "one\ntwo\n".into(), &[3, 4]);
        assert!(t.last_is_assistant(), "the partial is the last span");
        t.extend_last_span("three\n", &[5, 6]);

        assert_eq!(t.spans().len(), 2, "one reply is one span");

        // What the UI renders next turn: the two halves spliced into one
        // message, whose section key `parse_sections` trims at the end.
        let rendered = "[user]\ncount to three\n[assistant]\none\ntwo\nthree\n";
        let sections: Vec<SectionKey> = parse_sections(rendered)
            .into_iter()
            .filter_map(|(role, text)| {
                SpanRole::from_tag(role).map(|role| SectionKey { role, text })
            })
            .collect();
        assert_eq!(
            t.common_prefix(&sections),
            2,
            "the merged span matches the merged section, so nothing is stale"
        );
    }

    // Real-model round-trip proof (BTW-SUSPEND-DESIGN §5.3): snapshot the
    // session mid-reply, run an aside, restore, and assert the main task's
    // continuation is byte-identical to an uninterrupted seeded run — i.e. the
    // snapshot restored the KV losslessly and the aside left it untouched.
    //
    // Requires a loaded model, so it is gated on `ds4_engine` and skips unless
    // PLANK_TEST_MODEL points at a GGUF. It will only run on a Metal box with
    // the `refs/ds4` submodule built.
    // The trusted span of the system prompt must tokenize as *rendered chat*,
    // so the literal `｜DSML｜` in its examples becomes the model's dedicated
    // vocabulary token rather than a spelled-out BPE sequence. Asserted by
    // detokenizing: exactly one token whose text is the whole marker.
    //
    // Requires a loaded model, so it is gated on `ds4_engine` and skips unless
    // PLANK_TEST_MODEL points at a GGUF.
    #[cfg(ds4_engine)]
    #[test]
    fn trusted_system_prefix_emits_the_native_dsml_token() {
        let Some(model) = std::env::var_os("PLANK_TEST_MODEL") else {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            return;
        };
        let tuning = crate::config::EngineTuning::default();
        let engine = super::Ds4Session::open(&model, backend(), 4096, 0, 100, &tuning).unwrap();
        let parts = crate::sysprompt::build_system_prompt_parts("", &[], true);

        let marker = "｜DSML｜".as_bytes();
        let count_marker_tokens = |toks: &[i32]| {
            toks.iter()
                .filter(|&&t| engine.model.token_bytes(t) == marker)
                .count()
        };

        let split = engine.model.system_message_tokens(
            None,
            crate::engine::ThinkMode::Off,
            &parts.text,
            parts.trusted_len,
        );
        let plain =
            engine
                .model
                .system_message_tokens(None, crate::engine::ThinkMode::Off, &parts.text, 0);

        assert!(
            count_marker_tokens(&split) > 0,
            "the trusted span must yield native ｜DSML｜ tokens"
        );
        assert_eq!(
            count_marker_tokens(&plain),
            0,
            "plain BPE spells the marker out; that is the bug this fixes"
        );
        eprintln!(
            "system prompt: {} tokens split vs {} plain ({} native ｜DSML｜ tokens)",
            split.len(),
            plain.len(),
            count_marker_tokens(&split)
        );
        // Collapsing each spelled-out marker into one token can only shorten it.
        assert!(
            split.len() < plain.len(),
            "split={} plain={}",
            split.len(),
            plain.len()
        );
    }

    // A session interrupted *mid-thinking* and resumed must reuse its whole KV.
    //
    // The interrupted assistant span is left with an unclosed `<think>` (the
    // turn did not continue, so no `</think>` is appended), and on resume that
    // span is retokenized from text rather than replayed from sampled ids. If
    // the retokenization diverges by one token, the common-prefix probe stops
    // there and the conversation silently re-prefills — the exact symptom
    // reported against 2.7.9, where the exit path saved no payload at all.
    //
    // Requires a loaded model; skips unless PLANK_TEST_MODEL points at a GGUF.
    #[cfg(ds4_engine)]
    #[test]
    fn resume_mid_thinking_reuses_the_whole_kv() {
        use crate::engine::{Engine, ThinkMode};
        use crate::ffi;

        let Some(model) = std::env::var_os("PLANK_TEST_MODEL") else {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            return;
        };
        let tuning = crate::config::EngineTuning::default();
        let parts = crate::sysprompt::build_system_prompt_parts("", &[], true);
        // The shape an interrupt mid-thinking leaves behind: the last assistant
        // span opens `<think>` and never closes it.
        let transcript = format!(
            "[system]\n{}\n[user]\nrewrite the list\n[assistant]\n<think>Let me look at the \
             current implementation before I change anything",
            parts.text
        );

        // One model, two sessions: the second launch is modelled by a sibling
        // session over the same weights, which is also what keeps this test from
        // mmapping ~87 GB twice.
        let weights = std::sync::Arc::new(
            super::Ds4Model::open(&model, backend(), 8192, 0, 100, &tuning).unwrap(),
        );
        let mut a = super::Ds4Session::from_model(std::sync::Arc::clone(&weights));
        a.set_trusted_system_prefix(parts.trusted_len);

        // Prefill the transcript, then snapshot as the exit path does.
        let toks = a.build_prompt(&transcript, ThinkMode::Medium, false);
        let prompt_len = toks.len();
        let session = a.ensure_session().unwrap();
        let mut err = [0_i8; 512];
        let rc =
            unsafe { ffi::ds4_session_sync(session, toks.as_ptr(), err.as_mut_ptr(), err.len()) };
        assert_eq!(
            rc,
            0,
            "prefill failed: {}",
            super::cstr_message(&err, "sync")
        );
        let cache = a.get_kv().expect("KV snapshot");

        // A fresh launch restores it and rebuilds the same prompt.
        let mut b = super::Ds4Session::from_model(std::sync::Arc::clone(&weights));
        b.set_trusted_system_prefix(parts.trusted_len);
        b.set_kv(&cache).expect("KV restore");

        let toks2 = b.build_prompt(&transcript, ThinkMode::Medium, false);
        assert_eq!(
            toks2.as_slice(),
            toks.as_slice(),
            "the resumed prompt must retokenize to the same ids"
        );
        let session_b = b.ensure_session().unwrap();
        let common = unsafe { ffi::ds4_session_common_prefix(session_b, toks2.as_ptr()) };
        eprintln!("restored: {common}/{prompt_len} tokens reused");
        assert_eq!(
            common, prompt_len,
            "resume must reuse the whole KV: {common}/{prompt_len} tokens matched"
        );

        // Control: without the restore the same prompt reuses nothing, so the
        // assertion above is measuring the payload and not something incidental.
        let mut c = super::Ds4Session::from_model(std::sync::Arc::clone(&weights));
        c.set_trusted_system_prefix(parts.trusted_len);
        let toks3 = c.build_prompt(&transcript, ThinkMode::Medium, false);
        let session_c = c.ensure_session().unwrap();
        let cold = unsafe { ffi::ds4_session_common_prefix(session_c, toks3.as_ptr()) };
        eprintln!("cold:     {cold}/{prompt_len} tokens reused");
        assert_eq!(cold, 0, "a session with no payload starts cold");
    }

    // The warm walk and the per-turn reconcile both tokenize the system prompt.
    // If they ever disagree the KV common-prefix probe stops right after it and
    // every turn re-prefills the whole conversation, silently.
    #[cfg(ds4_engine)]
    #[test]
    fn warm_and_reconcile_tokenize_the_system_prompt_identically() {
        let Some(model) = std::env::var_os("PLANK_TEST_MODEL") else {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            return;
        };
        // Streaming keeps a >RAM model (V4.1 Q2) openable; this test only tokenizes.
        let tuning = crate::config::EngineTuning {
            ssd_streaming: true,
            ..crate::config::EngineTuning::default()
        };
        let mut engine = super::Ds4Session::open(&model, backend(), 4096, 0, 100, &tuning).unwrap();
        let parts = crate::sysprompt::build_system_prompt_parts("Be terse.", &[], true);
        let rendered = format!("[system]\n{}\n", parts.text);

        for think in [
            crate::engine::ThinkMode::Off,
            crate::engine::ThinkMode::Medium,
            crate::engine::ThinkMode::Low,
        ] {
            use crate::engine::Engine;
            engine.set_trusted_system_prefix(parts.trusted_len);
            engine.set_think_mode(think);
            let warm = engine
                .model
                .build_system_tokens(&parts.text, parts.trusted_len, think)
                .to_vec();
            // The split warm walk the tiers actually run: trusted half, then the
            // tail as its own system message (`warm_append_system`).
            let (trusted, tail) = parts.text.split_at(parts.trusted_len);
            engine.warm_reset(trusted).unwrap();
            engine.warm_append_system(tail).unwrap();
            let split = engine.warm_tokens.to_vec();
            // What `reconcile` builds for the first (system) section.
            engine.transcript = super::TokenTranscript::new();
            engine.reconcile(&rendered);
            let turn = engine.transcript.tokens().to_vec();
            assert_eq!(warm, turn, "{think:?}");
            assert_eq!(split, turn, "{think:?} split");
        }
    }

    #[cfg(ds4_engine)]
    #[test]
    fn aside_snapshot_roundtrip_lossless() {
        use crate::engine::{Engine, EngineEvent, GenerationOptions};
        use crate::snapshot::SessionSnapshot;

        let Some(model) = std::env::var_os("PLANK_TEST_MODEL") else {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            return;
        };
        let tuning = crate::config::EngineTuning::default();
        let mut engine = super::Ds4Session::open(&model, backend(), 4096, 0, 100, &tuning).unwrap();

        let opts = GenerationOptions {
            seed: 42,
            n_predict: 24,
            ..GenerationOptions::default()
        };
        let transcript = "[user]\nCount slowly from one to twenty.\n";

        // Establish a real conversation KV first — a valid checkpoint. This is
        // the only state in which an aside can actually fire: `generate_aside`
        // is invoked from the worker *mid-pass*, after the (non-preemptible)
        // prefill, so the session always has a committed KV to snapshot.
        engine
            .generate(
                crate::engine::Prompt::Flat(transcript),
                &opts,
                &|| false,
                &|| false,
                &mut |_| {},
            )
            .unwrap();

        // The lossless invariant this method guarantees (§4.5): after an aside,
        // the session's KV is byte-identical to before it, so resume does zero
        // re-prefill. Capture the frozen state, run an aside, capture again.
        let session = engine.ensure_session().unwrap();
        let before = SessionSnapshot::capture(session)
            .unwrap()
            .as_bytes()
            .to_vec();

        let mut aside = String::new();
        engine
            .generate_aside("[user]\nWhat is 2 plus 2?\n", &opts, &|| false, &mut |e| {
                if let EngineEvent::Text(t) = e {
                    aside.push_str(&t);
                }
            })
            .unwrap();
        assert!(!aside.is_empty(), "aside should have produced text");

        let session = engine.ensure_session().unwrap();
        let after = SessionSnapshot::capture(session)
            .unwrap()
            .as_bytes()
            .to_vec();

        assert_eq!(
            before, after,
            "aside must restore the main-task KV byte-for-byte (zero-drift resume)"
        );
    }

    // Shared-engine attach proofs (design §10). Gated on `ds4_engine` + a real
    // model; inspection-only where no Metal box is available. Verify a freshly
    // attached session generates over the warm prefix, and that two sessions
    // generate independent conversations without KV/output leakage.
    #[cfg(ds4_engine)]
    #[test]
    fn attach_restores_warm_prefix() {
        use crate::host::{EngineHost, HostConfig};
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        let Some(model_path) = std::env::var_os("PLANK_TEST_MODEL") else {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            return;
        };
        let tuning = crate::config::EngineTuning::default();
        let model = super::Ds4Model::open_shared(
            &model_path,
            backend(),
            4096,
            0,
            100,
            &tuning,
            "you are a helpful assistant",
        )
        .unwrap();
        let host = EngineHost::new(model, HostConfig::default());
        let s = host.attach().unwrap();
        // A freshly attached session should generate normally over the warm
        // prefix; the runtime proof (prefill count ≈ suffix only) requires
        // instrumenting prefill token counts on a Metal box.
        let stats = s
            .generate(
                "[user]\nSay hi.\n",
                &crate::engine::GenerationOptions {
                    n_predict: 8,
                    ..Default::default()
                },
                Arc::new(AtomicBool::new(false)),
                &mut |_| {},
            )
            .unwrap();
        assert!(stats.generated > 0);
    }

    // Per-client ctx sizing over the real engine (design §7, v2). Inspection-
    // only without a model: a smaller requested ctx_size must be honored by
    // `ds4_session_create`, surface in host status, and still generate.
    #[cfg(ds4_engine)]
    #[test]
    fn attach_sized_honors_smaller_ctx() {
        use crate::host::{EngineHost, HostConfig};
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        let Some(model_path) = std::env::var_os("PLANK_TEST_MODEL") else {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            return;
        };
        let tuning = crate::config::EngineTuning::default();
        let model = super::Ds4Model::open_shared(
            &model_path,
            backend(),
            4096,
            0,
            100,
            &tuning,
            "you are a helpful assistant",
        )
        .unwrap();
        let host = EngineHost::new(model, HostConfig::default());
        let s = host.attach_sized(Some(1024)).unwrap();
        // The session's configured ctx is surfaced in status as requested.
        let mut sized = false;
        for _ in 0..200 {
            if host.status().sessions.iter().any(|a| a.ctx_size == 1024) {
                sized = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(
            sized,
            "requested per-session ctx_size is honored + reported"
        );
        let stats = s
            .generate(
                "[user]\nSay hi.\n",
                &crate::engine::GenerationOptions {
                    n_predict: 8,
                    ..Default::default()
                },
                Arc::new(AtomicBool::new(false)),
                &mut |_| {},
            )
            .unwrap();
        assert!(stats.generated > 0);
    }

    /// Opens a bare `Ds4Session` (not host-wrapped) over `PLANK_TEST_MODEL`,
    /// for tests that call `Engine` methods directly on it.
    #[cfg(ds4_engine)]
    fn open_test_session(model_path: &std::ffi::OsStr) -> super::Ds4Session {
        // `mtp` defaults to true, and on a DeepSeek model with no companion
        // the C refuses to open at all ("--dspark requires --mtp-model
        // FILE"), so the default tuning cannot load a plain ds4 GGUF.
        // Speculative decoding is irrelevant to a decision — nothing is
        // generated — so turn it off rather than making whoever runs this
        // test supply a draft checkpoint.
        //
        // `PLANK_TEST_SSD_STREAMING=1` additionally turns on SSD streaming,
        // which a model too large for the machine needs to open at all — on a
        // 128 GiB box V4.1 refuses with "needs 155.55 GiB before the expert
        // cache; safe budget 107.52 GiB". Off by default because a model that
        // fits should not pay for streaming.
        let tuning = crate::config::EngineTuning {
            mtp: false,
            ssd_streaming: std::env::var_os("PLANK_TEST_SSD_STREAMING").is_some(),
            ..Default::default()
        };
        let model = super::Ds4Model::open_shared(
            model_path,
            backend(),
            4096,
            0,
            100,
            &tuning,
            "you are a helpful assistant",
        )
        .unwrap();
        super::Ds4Session::from_model(model)
    }

    #[cfg(ds4_engine)]
    #[test]
    fn decide_answers_a_boolean_and_leaves_the_live_session_untouched() {
        use crate::engine::Engine;

        let Some(model_path) = std::env::var_os("PLANK_TEST_MODEL") else {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            return;
        };
        let mut e = open_test_session(&model_path);
        if !e.supports_decide() {
            eprintln!("skipping: answer letters are not single tokens on this family");
            return;
        }
        // Take the live session to a non-trivial position first, so a rewind
        // bug would show up as a changed position rather than a no-op.
        e.warm_reset("You are a helpful assistant.").unwrap();
        e.warm_append(Some("Hello there.")).unwrap();
        e.warm_sync(&mut |_| {}).unwrap();
        // SAFETY: session was just synced above.
        let before_pos = unsafe { crate::ffi::ds4_session_pos(e.raw_session()) };

        let q = crate::decide::Question::boolean(
            "Does the text above state a person's name? Answer yes or no.",
        );
        let out = e
            .decide("The user's name is Enzo and he lives in Milan.", &q)
            .expect("decide must succeed once supported");
        assert!(out.p.is_finite());
        assert!((0.0..=1.0).contains(&out.p));
        // `Question::boolean` puts "yes" at index 0, and the state plainly
        // does state a name. Asserting the answer — not merely that the call
        // returned — is what makes this catch a logprob read taken at the
        // wrong position, which would otherwise look like a healthy but
        // meaningless probability.
        assert!(
            !out.abstained,
            "a plain question about an explicit fact should not abstain"
        );
        assert_eq!(out.index, 0, "expected yes; p was {}", out.p);

        // SAFETY: session is still valid.
        let after_pos = unsafe { crate::ffi::ds4_session_pos(e.raw_session()) };
        assert_eq!(
            before_pos, after_pos,
            "a decision must not move the live session"
        );
    }

    #[cfg(ds4_engine)]
    #[test]
    fn two_separate_decide_calls_both_succeed_and_leave_position_unchanged() {
        use crate::engine::Engine;

        let Some(model_path) = std::env::var_os("PLANK_TEST_MODEL") else {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            return;
        };
        let mut e = open_test_session(&model_path);
        if !e.supports_decide() {
            eprintln!("skipping: answer letters are not single tokens on this family");
            return;
        }
        e.warm_reset("You are a helpful assistant.").unwrap();
        e.warm_append(Some("Hello there.")).unwrap();
        e.warm_sync(&mut |_| {}).unwrap();
        // SAFETY: session was just synced above.
        let before_pos = unsafe { crate::ffi::ds4_session_pos(e.raw_session()) };

        // Two separate `decide` calls on the same session — the single-question
        // API's replacement for the old rewind-between-questions batching,
        // which was unsound on DeepSeek (see the annotation on
        // `Ds4Session::decide_prefill`).
        let travel = e
            .decide(
                "I flew to Rome last week.",
                &crate::decide::Question::boolean("Is the text about travel?"),
            )
            .unwrap();
        let food = e
            .decide(
                "I flew to Rome last week.",
                &crate::decide::Question::boolean("Is the text about food?"),
            )
            .unwrap();
        assert!(travel.p.is_finite());
        assert!(food.p.is_finite());
        // The two questions must produce DIFFERENT answers about the same
        // state. Asserting only that both calls returned would pass even if
        // the second call read a stale distribution left by the first — which
        // is exactly the failure mode the old rewind design had, and the one
        // thing these two calls exist to rule out.
        assert_ne!(
            (travel.index, travel.abstained),
            (food.index, food.abstained),
            "travel={travel:?} food={food:?}: the second call looks stale"
        );

        // SAFETY: session is still valid.
        let after_pos = unsafe { crate::ffi::ds4_session_pos(e.raw_session()) };
        assert_eq!(
            before_pos, after_pos,
            "two decide calls in a row must not move the live session"
        );
    }

    #[cfg(ds4_engine)]
    #[test]
    fn two_sessions_no_cross_contamination() {
        use crate::host::{EngineHost, HostConfig};
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        let Some(model_path) = std::env::var_os("PLANK_TEST_MODEL") else {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            return;
        };
        let tuning = crate::config::EngineTuning::default();
        let model = super::Ds4Model::open_shared(
            &model_path,
            backend(),
            4096,
            0,
            100,
            &tuning,
            "you are a helpful assistant",
        )
        .unwrap();
        let host = EngineHost::new(model, HostConfig::default());
        let a = host.attach().unwrap();
        let b = host.attach().unwrap();
        let opts = crate::engine::GenerationOptions {
            seed: 1,
            n_predict: 16,
            ..Default::default()
        };
        let mut out_a = String::new();
        a.generate(
            "[user]\nName a color.\n",
            &opts,
            Arc::new(AtomicBool::new(false)),
            &mut |e| {
                if let crate::engine::EngineEvent::Text(t) = e {
                    out_a.push_str(&t);
                }
            },
        )
        .unwrap();
        let mut out_b = String::new();
        b.generate(
            "[user]\nName a country.\n",
            &opts,
            Arc::new(AtomicBool::new(false)),
            &mut |e| {
                if let crate::engine::EngineEvent::Text(t) = e {
                    out_b.push_str(&t);
                }
            },
        )
        .unwrap();
        assert!(!out_a.is_empty() && !out_b.is_empty());
    }

    // Idle reclamation on real Metal (design §7): a session generates, goes idle
    // past the threshold so its KV is snapshotted to disk and reclaimed, then
    // restores transparently on the next request and keeps its context.
    #[cfg(ds4_engine)]
    #[test]
    fn idle_reclaim_restores_on_metal() {
        use crate::host::{EngineHost, HostConfig};
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use std::time::Duration;

        let Some(model_path) = std::env::var_os("PLANK_TEST_MODEL") else {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            return;
        };
        let tuning = crate::config::EngineTuning::default();
        let model = super::Ds4Model::open_shared(
            &model_path,
            backend(),
            4096,
            0,
            100,
            &tuning,
            "you are a helpful assistant",
        )
        .unwrap();
        let host = EngineHost::new(
            model,
            HostConfig {
                max_sessions: 2,
                slice_tokens: crate::host::DEFAULT_SLICE_TOKENS,
                idle_reclaim: Some(Duration::from_millis(200)),
                ..HostConfig::default()
            },
        );
        let s = host.attach().unwrap();
        let opts = crate::engine::GenerationOptions {
            n_predict: 8,
            ..Default::default()
        };
        s.generate(
            "[user]\nSay hi.\n",
            &opts,
            Arc::new(AtomicBool::new(false)),
            &mut |_| {},
        )
        .unwrap();

        // Wait for the scheduler to reclaim the idle session to disk.
        let reclaimed = (0..500).any(|_| {
            if host.status().sessions.iter().any(|x| x.reclaimed) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(5));
            false
        });
        assert!(reclaimed, "idle session must be reclaimed to disk");

        // Next request restores the persisted KV and generates normally.
        let stats = s
            .generate(
                "[user]\nSay bye.\n",
                &opts,
                Arc::new(AtomicBool::new(false)),
                &mut |_| {},
            )
            .unwrap();
        assert!(stats.generated > 0, "restored session generates normally");
        assert!(
            host.status().sessions.iter().all(|x| !x.reclaimed),
            "session is resident again after restore"
        );
    }

    // Test-support: run one generation over a solely-owned `Ds4Session` and
    // return how many prompt tokens this turn still had to evaluate — the
    // priming `Prefill` event's `total`, which `PrefillProgress::primed`
    // defines as `prompt_len - cached`.
    //
    // Reuse is therefore visible as a *small* return value, and a full rebuild
    // as one proportional to the prompt. There is no "reused" count to read
    // directly: `primed` reports `done == 0` by construction (a bar must not
    // read 100% before any work has happened — #64 follow-up), so the reuse
    // assertions below are written as comparisons against a control run.
    #[cfg(ds4_engine)]
    fn gen_capture_prefill(
        engine: &mut super::Ds4Session,
        transcript: &str,
        opts: &crate::engine::GenerationOptions,
    ) -> i32 {
        gen_capture_reply(engine, transcript, opts).0
    }

    /// As [`gen_capture_prefill`], plus the generated reply text — needed to
    /// build the *next* turn's transcript the way the agent does, which is the
    /// only construction under which a restored KV is genuinely reusable (see
    /// `rollback_checkpoint_zero_reprefill`).
    fn gen_capture_reply(
        engine: &mut super::Ds4Session,
        transcript: &str,
        opts: &crate::engine::GenerationOptions,
    ) -> (i32, String) {
        use crate::engine::{Engine, EngineEvent, Prompt};
        let mut remaining: Option<i32> = None;
        let mut reply = String::new();
        engine
            .generate(
                Prompt::Flat(transcript),
                opts,
                &|| false,
                &|| false,
                &mut |e| match e {
                    EngineEvent::Prefill(p) if remaining.is_none() => remaining = Some(p.total),
                    EngineEvent::Text(t) => reply.push_str(&t),
                    EngineEvent::Prefill(_) | EngineEvent::Notice(_) | EngineEvent::Spec(_) => {}
                },
            )
            .unwrap();
        (
            remaining.expect("generate always primes a Prefill event"),
            reply,
        )
    }

    // #29 — /checkpoint + /rollback reuses the checkpoint KV. Establish a
    // conversation, capture its KV via the snapshot path (the /checkpoint
    // mechanism), diverge onto a different turn, then restore the checkpoint
    // via `set_kv` (the /rollback mechanism) and prove the next generation
    // reuses the whole restored prefix. Runtime signal: the primed Prefill
    // event's reused count.
    //
    // The resumed turn must continue the conversation the way `rollback_to`
    // does — restoring the transcript *with* its assistant turn alongside the
    // KV — because that is the only shape the engine can reuse. Re-running the
    // bare user transcript instead drops the reply span, leaving a prompt that
    // sits *behind* the restored KV's end; `ds4_session_sync` cannot rewrite
    // behind the live end, so it silently rebuilds (see
    // `engine::reusable_prefix` and the strict-prefix assertion below). This
    // test asserted `np <= 2` on that construction for a long time and passed
    // only because the reused count was computed from
    // `ds4_session_common_prefix`, which reports what *matches*, not what will
    // be *kept*.
    #[cfg(ds4_engine)]
    #[test]
    fn rollback_checkpoint_zero_reprefill() {
        use crate::engine::{Engine, GenerationOptions};
        let Some(model) = std::env::var_os("PLANK_TEST_MODEL") else {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            return;
        };
        let tuning = crate::config::EngineTuning::default();
        let mut engine = super::Ds4Session::open(&model, backend(), 4096, 0, 100, &tuning).unwrap();
        let opts = GenerationOptions {
            seed: 42,
            n_predict: 16,
            ..GenerationOptions::default()
        };

        let transcript1 = "[user]\nName a fruit.\n";
        let transcript2 = "[user]\nName a planet.\n";

        // Establish the checkpoint conversation, then capture its KV.
        let (_, reply1) = gen_capture_reply(&mut engine, transcript1, &opts);
        let checkpoint = engine.get_kv().expect("get_kv yields a checkpoint payload");
        let restored_len =
            i32::try_from(checkpoint.transcript().tokens().len()).expect("token count fits i32");
        assert!(
            restored_len > 0,
            "a checkpoint captured after a turn carries that turn's token buffer"
        );

        // Diverge onto a different single-user turn: only the system prompt is
        // reusable, so this turn does real re-prefill (the control).
        let divergent = gen_capture_prefill(&mut engine, transcript2, &opts);
        assert!(
            divergent > 0,
            "a divergent turn must actually prefill its new suffix (remaining={divergent})"
        );

        // Roll back, then continue as `rollback_to` does: the restored
        // transcript carries the assistant turn, so the next prompt *extends*
        // the restored KV and everything before the new question is reused.
        engine.set_kv(&checkpoint).unwrap();
        let resumed = format!(
            "{transcript1}[assistant]\n{}\n[user]\nName a planet.\n",
            reply1.trim()
        );
        let resumed_remaining = gen_capture_prefill(&mut engine, &resumed, &opts);
        // The resumed prompt is *longer* than the checkpoint — it appends the
        // assistant turn and a new question — yet it evaluates only a handful of
        // tokens. That gap is the reuse: the restored prefix was kept, not
        // rebuilt. (The KV is one token shorter than the token transcript: the
        // reply's EOS is sampled and recorded but never evaluated in
        // `record_reply`, so it is among the tokens this turn pays for.)
        assert!(
            resumed_remaining < restored_len,
            "rollback must reuse the restored prefix: the resumed turn evaluates \
             its new suffix ({resumed_remaining}), not the whole {restored_len}-token \
             checkpoint"
        );

        // The sharp edge, asserted so it cannot regress into a silent rebuild:
        // a prompt that sits *behind* the live KV's end reuses nothing at all,
        // so it pays for every one of its own tokens.
        engine.set_kv(&checkpoint).unwrap();
        let behind = gen_capture_prefill(&mut engine, transcript1, &opts);
        assert!(
            behind > 0,
            "a prompt behind the live KV's end is rebuilt from zero, not reused"
        );
    }

    // #12 — /switch payload resume prefills only the new suffix. Capture a
    // session payload (`get_kv`), drop the engine, open a *fresh* engine,
    // restore the payload, and prove the follow-up generation reuses the whole
    // restored prefix (prior transcript) rather than re-prefilling it.
    //
    // As in `rollback_checkpoint_zero_reprefill`, the resumed turn must continue
    // the conversation — a resumed session's transcript carries its assistant
    // turns — so that the prompt *extends* the restored KV. Re-running the bare
    // user transcript leaves the prompt behind the KV's end, which rebuilds.
    #[cfg(ds4_engine)]
    #[test]
    fn switch_payload_resume_suffix_only() {
        use crate::engine::{Engine, GenerationOptions};
        let Some(model) = std::env::var_os("PLANK_TEST_MODEL") else {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            return;
        };
        let tuning = crate::config::EngineTuning::default();
        let opts = GenerationOptions {
            seed: 42,
            n_predict: 16,
            ..GenerationOptions::default()
        };
        let transcript = "[user]\nName a fruit.\n";

        // Only ONE live engine per process: each engine lives in its own scope
        // so its Metal model is fully dropped before the next one opens.
        let (payload, reply) = {
            let mut a = super::Ds4Session::open(&model, backend(), 4096, 0, 100, &tuning).unwrap();
            let (_, reply) = gen_capture_reply(&mut a, transcript, &opts);
            (a.get_kv().expect("get_kv yields a payload"), reply)
        };
        let restored_len =
            i32::try_from(payload.transcript().tokens().len()).expect("token count fits i32");
        // The turn a resumed session actually runs: prior turn plus a new question.
        let resumed = format!(
            "{transcript}[assistant]\n{}\n[user]\nName a planet.\n",
            reply.trim()
        );

        // Cold-baseline control: a fresh engine with an empty KV must prefill
        // the whole prompt (nothing reused). This calibrates "full re-prefill".
        let cold = {
            let mut c = super::Ds4Session::open(&model, backend(), 4096, 0, 100, &tuning).unwrap();
            gen_capture_prefill(&mut c, &resumed, &opts)
        };

        // Fresh engine: restore the payload and continue. It must reuse the
        // restored prefix instead of re-prefilling it.
        let mut b = super::Ds4Session::open(&model, backend(), 4096, 0, 100, &tuning).unwrap();
        b.set_kv(&payload).unwrap();
        let resumed_remaining = gen_capture_prefill(&mut b, &resumed, &opts);
        // Same prompt, two starting states: the resumed session evaluates only
        // the suffix past the payload, the cold one evaluates the whole thing.
        assert!(
            resumed_remaining < cold,
            "resume ({resumed_remaining}) must re-prefill far less than a cold \
             start ({cold}) over the identical prompt"
        );
        assert!(
            resumed_remaining < restored_len,
            "resume reused the payload prefix rather than rebuilding its \
             {restored_len} tokens (remaining={resumed_remaining})"
        );
    }

    // The one behaviour no spy engine can prove: a generation interrupted by a
    // memory-pressure yield and resumed produces the *same* continuation as an
    // uninterrupted one. The yield deliberately captures no KV payload — it
    // frees the live session outright — so the resumed turn rebuilds its prefix
    // from the transcript alone. If that rebuild ever serves a wrong prefix
    // (an off-by-one retokenization, a stale `warm_tokens`, a checkpoint kept
    // past the free), the continuation diverges and this test catches it; a
    // reuse-count assertion would not, because a wrong prefix can still be
    // "reused" cheaply.
    //
    // Harness copied from `switch_payload_resume_suffix_only`: same
    // `Ds4Session::open` construction, the same seeded `GenerationOptions`,
    // the same scoped one-live-engine-per-process discipline, and
    // `gen_capture_reply` to drive a generation and collect its text.
    //
    // Requires a loaded model; skips unless PLANK_TEST_MODEL points at a GGUF.
    #[cfg(ds4_engine)]
    #[test]
    fn a_pressure_yield_resumes_to_the_same_continuation() {
        use crate::engine::{Engine, GenerationOptions};
        let Some(model) = std::env::var_os("PLANK_TEST_MODEL") else {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            return;
        };
        let tuning = crate::config::EngineTuning::default();
        let opts = GenerationOptions {
            seed: 42,
            n_predict: 16,
            ..GenerationOptions::default()
        };
        let transcript = "[user]\nName a fruit.\n";

        // Only ONE live engine per process: each engine lives in its own scope
        // so its Metal model is fully dropped before the next one opens.

        // Baseline: two turns, uninterrupted.
        let (baseline, resumed_transcript) = {
            let mut a = super::Ds4Session::open(&model, backend(), 4096, 0, 100, &tuning).unwrap();
            let (_, reply1) = gen_capture_reply(&mut a, transcript, &opts);
            let second = format!(
                "{transcript}[assistant]\n{}\n[user]\nName a planet.\n",
                reply1.trim()
            );
            let (_, reply2) = gen_capture_reply(&mut a, &second, &opts);
            (reply2, second)
        };

        // Same two turns, but the session is freed between them exactly as the
        // pressure path frees it: raise the reason, free, *then* clear. The
        // order matters — `clear_cancel` before the free lets a racing turn
        // start against a session about to vanish — and `generate` clears the
        // flag on entry anyway, so a reason raised between passes would be
        // dropped if the free did not already consume it.
        let resumed = {
            let mut b = super::Ds4Session::open(&model, backend(), 4096, 0, 100, &tuning).unwrap();
            let (_, reply1) = gen_capture_reply(&mut b, transcript, &opts);
            assert_eq!(
                resumed_transcript,
                format!(
                    "{transcript}[assistant]\n{}\n[user]\nName a planet.\n",
                    reply1.trim()
                ),
                "the two runs must reach the same second-turn prompt, or the \
                 continuation comparison below proves nothing"
            );

            request_pressure_cancel();
            assert!(cancelled_by_pressure());
            assert!(
                b.release_session(),
                "a text-only session must actually be freed by the yield; a \
                 declined release means there is no yield to resume from"
            );
            super::clear_cancel();
            assert!(!cancelled_by_pressure());

            // No `set_kv` here on purpose: the resume rebuilds from the
            // transcript, which is the whole point of not snapshotting.
            gen_capture_reply(&mut b, &resumed_transcript, &opts).1
        };

        assert_eq!(
            baseline, resumed,
            "a yield must be invisible in the output; a differing continuation \
             means the restore served a wrong prefix"
        );
    }

    // Session cloning on real Metal (docs/SESSION-CLONE-DESIGN.md §5.2). These
    // are the tests that actually decide whether cloning is sound: everything
    // below `EngineHost::attach_clone` is a no-op on `EchoEngine`, so the
    // host-level tests in `host.rs` prove only the plumbing.
    //
    // None of this runs in CI. It compiles there behind `cfg(ds4_engine)` and
    // skips without `PLANK_TEST_MODEL`, so a green CI run is not evidence.
    // Run locally on macOS with a GGUF before trusting the primitive.

    /// P1 + P2 — capture is non-destructive and the clone is faithful. The
    /// source keeps generating normally after being cloned, and the clone
    /// starts from the source's cursor rather than an empty one.
    #[cfg(ds4_engine)]
    #[test]
    fn clone_carries_source_transcript_and_spares_source() {
        use crate::engine::{EngineEvent, GenerationOptions};
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        let Some(host) = clone_test_host(2) else {
            return;
        };
        let a = host.attach().unwrap();
        let opts = GenerationOptions {
            seed: 3,
            n_predict: 12,
            ..GenerationOptions::default()
        };
        let mut reply = String::new();
        a.generate(
            "[user]\nName a fruit.\n",
            &opts,
            Arc::new(AtomicBool::new(false)),
            &mut |e| {
                if let EngineEvent::Text(t) = e {
                    reply.push_str(&t);
                }
            },
        )
        .unwrap();
        assert!(!reply.is_empty(), "the source generates before the clone");

        let b = host.attach_clone(&a).unwrap();

        // Read both cursors from the *same* status snapshot: the scheduler
        // publishes after replying, so comparing across two reads races it.
        let st = poll_host(&host, |s| (s.live_sessions == 2).then(|| s.clone()))
            .expect("the clone attaches alongside A");
        let (source, cloned) = (
            st.sessions.first().expect("A has the older id"),
            st.sessions.last().expect("the clone has the newer id"),
        );
        assert!(source.ctx_tokens > 0, "A holds a real cursor to clone from");
        assert_eq!(
            cloned.ctx_tokens, source.ctx_tokens,
            "the clone holds A's cursor, not a fresh one"
        );
        assert_eq!(
            cloned.ctx_size, source.ctx_size,
            "the clone inherits A's context window"
        );

        // P1: A is undamaged by the capture and keeps generating.
        let mut after = String::new();
        a.generate(
            &format!("[user]\nName a fruit.\n[assistant]\n{reply}\n[user]\nName a planet.\n"),
            &opts,
            Arc::new(AtomicBool::new(false)),
            &mut |e| {
                if let EngineEvent::Text(t) = e {
                    after.push_str(&t);
                }
            },
        )
        .unwrap();
        assert!(!after.is_empty(), "A survives being cloned");
        drop(b);
    }

    /// P3 — the headline. A clone must continue from the source's KV, not
    /// re-prefill it.
    ///
    /// The measurement is `PrefillProgress::total`: the tokens *this pass* has
    /// to evaluate, cached prefix excluded. Reuse therefore shows up as a small
    /// total, and the proof is a direct comparison — the clone and a cold
    /// sibling are given the identical continuation, and the clone must
    /// evaluate far fewer tokens. (`done` cannot serve here: it is rebased to
    /// the cached prefix and starts at 0 by construction.)
    ///
    /// This test also records what the capture cost. Correctness is not enough:
    /// §8 flags capture latency as the risk that decides whether cloning is
    /// usable interactively, and `HostStatus::last_capture` is where that lands.
    #[cfg(ds4_engine)]
    #[test]
    fn clone_avoids_cold_reprefill() {
        use crate::engine::{EngineEvent, GenerationOptions};
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        let Some(host) = clone_test_host(3) else {
            return;
        };
        let a = host.attach().unwrap();
        let opts = GenerationOptions {
            seed: 5,
            n_predict: 12,
            ..GenerationOptions::default()
        };

        let mut reply = String::new();
        a.generate(
            "[user]\nName a fruit.\n",
            &opts,
            Arc::new(AtomicBool::new(false)),
            &mut |e| {
                if let EngineEvent::Text(t) = e {
                    reply.push_str(&t);
                }
            },
        )
        .unwrap();
        assert!(!reply.is_empty(), "the source generates before the clone");
        let continuation =
            format!("[user]\nName a fruit.\n[assistant]\n{reply}\n[user]\nName a planet.\n");

        let b = host.attach_clone(&a).unwrap();
        // `attach_clone` replies from the GPU thread before that thread
        // republishes status, so poll rather than racing it.
        let capture =
            poll_host(&host, |s| s.last_capture).expect("cloning records what the capture cost");
        eprintln!(
            "clone capture: {} bytes in {:?}",
            capture.bytes, capture.elapsed
        );

        let (stats, cloned_total) = prefill_total(&b, &continuation, &opts);
        assert!(stats.generated > 0, "the clone generates normally");

        // Control: a fresh session over the same warm system prompt, given the
        // identical transcript. It has to evaluate the whole conversation.
        let cold = host.attach().unwrap();
        let (_, cold_total) = prefill_total(&cold, &continuation, &opts);

        eprintln!("prefill totals: clone={cloned_total} cold={cold_total}");
        assert!(
            cold_total > 0,
            "the control must prefill something for the comparison to mean anything"
        );
        assert!(
            cloned_total < cold_total,
            "the clone continued A's context instead of re-prefilling it \
             (clone={cloned_total} < cold={cold_total})"
        );
    }

    /// Runs one generation and reports its terminal stats plus the largest
    /// prefill `total` seen — the tokens that pass had to evaluate.
    #[cfg(ds4_engine)]
    fn prefill_total(
        session: &crate::host::SessionHandle,
        transcript: &str,
        opts: &crate::engine::GenerationOptions,
    ) -> (crate::engine::GenerationStats, i32) {
        use crate::engine::EngineEvent;
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        let mut total = 0;
        let stats = session
            .generate(
                transcript,
                opts,
                Arc::new(AtomicBool::new(false)),
                &mut |e| {
                    if let EngineEvent::Prefill(p) = e {
                        total = total.max(p.total);
                    }
                },
            )
            .unwrap();
        (stats, total)
    }

    /// The local fork path, which is the one the interactive agent can actually
    /// use: no `EngineHost`, no scheduler thread, just a `Ds4Session` forking
    /// itself over its own `Arc<Ds4Model>`.
    ///
    /// Proves the same properties as the host-backed clone: the source is
    /// undisturbed (P1), the fork carries its transcript (P2), the fork
    /// continues rather than re-prefilling (P3), and the two diverge without
    /// contaminating each other (P4).
    #[cfg(ds4_engine)]
    #[test]
    fn fork_is_a_local_clone_without_a_host() {
        use crate::engine::GenerationOptions;
        let Some(model) = std::env::var_os("PLANK_TEST_MODEL") else {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            return;
        };
        let tuning = crate::config::EngineTuning::default();
        let mut a = super::Ds4Session::open(&model, backend(), 4096, 0, 100, &tuning).unwrap();
        let opts = GenerationOptions {
            seed: 21,
            n_predict: 16,
            ..GenerationOptions::default()
        };

        let transcript = "[user]\nName a fruit.\n";
        let (_, reply) = gen_capture_reply(&mut a, transcript, &opts);
        assert!(!reply.is_empty(), "the source generates before forking");
        let source_pos = a.ctx_tokens();
        assert!(
            source_pos > 0,
            "the source holds a real cursor to fork from"
        );

        let mut b = a.fork().expect("a live session forks");

        // P1: capture left A's cursor exactly where it was.
        assert_eq!(
            a.ctx_tokens(),
            source_pos,
            "forking must not disturb the source's cursor"
        );
        // P2: B came across at the same position, over the same weights.
        assert_eq!(
            b.ctx_tokens(),
            source_pos,
            "the fork holds A's cursor, not a fresh one"
        );

        let continued = format!("{transcript}[assistant]\n{}\n[user]\n", reply.trim());

        // P3: B continues A's conversation instead of rebuilding it. The cold
        // control is a fresh session over the same model, given the same prompt.
        let b_prompt = format!("{continued}What is the capital of France?\n");
        let b_remaining = gen_capture_prefill(&mut b, &b_prompt, &opts);
        let cold_remaining = {
            let mut c = super::Ds4Session::from_model(a.model_arc());
            gen_capture_prefill(&mut c, &b_prompt, &opts)
        };
        eprintln!("fork prefill: fork={b_remaining} cold={cold_remaining}");
        assert!(
            cold_remaining > 0,
            "the control must prefill something for the comparison to mean anything"
        );
        assert!(
            b_remaining < cold_remaining,
            "the fork continued A's context instead of re-prefilling it \
             (fork={b_remaining} < cold={cold_remaining})"
        );

        // P4: A is unaffected by what B was asked.
        let (_, out_a) = gen_capture_reply(&mut a, &format!("{continued}Name a planet.\n"), &opts);
        assert!(!out_a.is_empty(), "A keeps generating after being forked");
        assert!(
            !out_a.to_lowercase().contains("paris"),
            "B's question must not leak into A: {out_a}"
        );
    }

    /// The aside must *reuse* the main task's KV, not just avoid damaging it.
    /// `drain_btw_inner` frames the question onto the whole rendered
    /// transcript, so the fork's prompt shares everything but the last few
    /// tokens with the KV it was forked from: the aside should prefill the
    /// question and nothing else.
    #[cfg(ds4_engine)]
    #[test]
    fn forked_aside_reuses_the_main_prefix() {
        use crate::engine::{Engine, EngineEvent, GenerationOptions};
        use std::fmt::Write as _;

        let Some(model) = std::env::var_os("PLANK_TEST_MODEL") else {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            return;
        };
        let tuning = crate::config::EngineTuning::default();
        let mut engine = super::Ds4Session::open(&model, backend(), 4096, 0, 100, &tuning).unwrap();
        let opts = GenerationOptions {
            seed: 41,
            n_predict: 16,
            ..GenerationOptions::default()
        };

        // Build a conversation of a few turns, so "reuse the prefix" and
        // "re-prefill everything" are far apart.
        let mut convo = String::new();
        for q in ["Name a fruit.", "Name a color.", "Name a country."] {
            let _ = write!(convo, "[user]\n{q}\n");
            let (_, reply) = gen_capture_reply(&mut engine, &convo, &opts);
            let _ = write!(convo, "[assistant]\n{}\n", reply.trim());
        }

        // Exactly what `drain_btw_inner` builds: the rendered transcript plus
        // the framed question.
        let aside_prompt = format!("{convo}[user]\nWhat is the capital of France?\n");

        let mut aside_remaining = 0;
        engine
            .generate_aside_forked(&aside_prompt, &opts, &|| false, &mut |e| {
                if let EngineEvent::Prefill(p) = e {
                    aside_remaining = aside_remaining.max(p.total);
                }
            })
            .unwrap();

        // Control: the same prompt with no KV to reuse.
        let cold = {
            let mut c = super::Ds4Session::from_model(engine.model_arc());
            gen_capture_prefill(&mut c, &aside_prompt, &opts)
        };
        eprintln!("aside prefill: fork={aside_remaining} cold={cold}");
        assert!(cold > 0, "the control must actually prefill the prompt");
        assert!(
            aside_remaining < cold,
            "the aside must continue the forked KV, not re-prefill the whole \
             conversation (aside={aside_remaining} cold={cold})"
        );
    }

    /// `/btw` without freezing: the main task keeps producing tokens *while*
    /// the aside is answered on a fork, and neither leaks into the other.
    ///
    /// The freeze/answer/resume path emits the main task's tokens strictly
    /// before or after the aside's; this one must interleave them.
    #[cfg(ds4_engine)]
    #[test]
    fn multiplexed_aside_keeps_the_main_task_moving() {
        use crate::engine::{AsideStream, Engine, EngineEvent, GenerationOptions};
        let Some(model) = std::env::var_os("PLANK_TEST_MODEL") else {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            return;
        };
        let tuning = crate::config::EngineTuning::default();
        let mut engine = super::Ds4Session::open(&model, backend(), 4096, 0, 100, &tuning).unwrap();
        let opts = GenerationOptions {
            seed: 81,
            n_predict: 40,
            ..GenerationOptions::default()
        };

        let base = "[user]\nName a fruit.\n";
        let (_, reply) = gen_capture_reply(&mut engine, base, &opts);
        let shared = format!("{base}[assistant]\n{}\n", reply.trim());
        let pos_before = engine.ctx_tokens();

        let mut main_text = String::new();
        let mut aside_text = String::new();
        let mut order: Vec<AsideStream> = Vec::new();
        let (main_stats, aside_stats) = engine
            .generate_multiplexed(
                &format!("{shared}[user]\nCount slowly from one to twenty.\n"),
                &format!("{shared}[user]\nWhat is the capital of France?\n"),
                &opts,
                &|| false,
                &mut |which, ev| {
                    if let EngineEvent::Text(t) = ev {
                        if order.last() != Some(&which) {
                            order.push(which);
                        }
                        match which {
                            AsideStream::Main => main_text.push_str(&t),
                            AsideStream::Aside => aside_text.push_str(&t),
                        }
                    }
                },
                &mut |_| {},
            )
            .unwrap();

        assert!(main_stats.generated > 0, "the main task generated");
        assert!(aside_stats.generated > 0, "the aside generated");
        assert!(!main_text.trim().is_empty() && !aside_text.trim().is_empty());

        // The whole point: the streams hand off to each other repeatedly. A
        // freeze/resume would produce at most two runs.
        eprintln!("stream hand-offs: {}", order.len());
        assert!(
            order.len() > 2,
            "the aside froze the main task instead of interleaving with it \
             (only {} hand-offs)",
            order.len()
        );

        // The aside ran on a fork, so it never entered the main transcript.
        assert!(
            !main_text.to_lowercase().contains("paris"),
            "the aside leaked into the main stream: {main_text}"
        );
        // And the live session advanced past where it started, i.e. the main
        // continuation really ran on it rather than on a copy.
        assert!(
            engine.ctx_tokens() > pos_before,
            "the main task's own KV advanced"
        );
    }

    /// The fan-out this whole line of work is for: one live session forked
    /// several ways, all generating *together* on one thread via
    /// [`SliceRunner`](crate::slice::SliceRunner), each continuing the shared
    /// conversation without re-prefilling it.
    ///
    /// One Metal queue means this is time-slicing, so it does not finish sooner
    /// than running them in series — what it proves is that the streams
    /// genuinely interleave and stay separate.
    #[cfg(ds4_engine)]
    #[test]
    fn forks_interleave_through_the_slice_runner() {
        use crate::engine::{EngineEvent, GenerationOptions};
        use crate::slice::{JobId, SliceRunner};
        use std::collections::HashMap;
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        let Some(model) = std::env::var_os("PLANK_TEST_MODEL") else {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            return;
        };
        let tuning = crate::config::EngineTuning::default();
        let mut engine = super::Ds4Session::open(&model, backend(), 4096, 0, 100, &tuning).unwrap();
        let opts = GenerationOptions {
            seed: 71,
            n_predict: 24,
            ..GenerationOptions::default()
        };

        // A shared conversation for every fork to continue from.
        let base = "[user]\nName a fruit.\n";
        let (_, reply) = gen_capture_reply(&mut engine, base, &opts);
        let shared = format!("{base}[assistant]\n{}\n", reply.trim());

        let questions = [
            "What is the capital of France?",
            "What is the capital of Japan?",
            "What is the capital of Peru?",
        ];
        // The runner borrows, so the forks are owned here for its lifetime.
        let mut forks: Vec<Box<dyn crate::host::HostSession>> = questions
            .iter()
            .map(|_| engine.fork_sliceable().expect("a live session forks"))
            .collect();
        let mut runner = SliceRunner::new(4);
        for (fork, q) in forks.iter_mut().zip(questions) {
            runner.add(
                fork.as_mut(),
                format!("{shared}[user]\n{q}\n"),
                opts.clone(),
                Arc::new(AtomicBool::new(false)),
            );
        }

        let mut text: HashMap<JobId, String> = HashMap::new();
        let mut order: Vec<JobId> = Vec::new();
        let mut prefill: HashMap<JobId, i32> = HashMap::new();
        let outcomes = runner.run(&mut |id, ev| match ev {
            EngineEvent::Text(t) => {
                if order.last() != Some(&id) {
                    order.push(id);
                }
                text.entry(id).or_default().push_str(&t);
            }
            EngineEvent::Prefill(p) => {
                let e = prefill.entry(id).or_default();
                *e = (*e).max(p.total);
            }
            EngineEvent::Notice(_) | EngineEvent::Spec(_) => {}
        });

        assert_eq!(outcomes.len(), 3);
        for o in &outcomes {
            assert!(
                o.result.as_ref().unwrap().generated > 0,
                "job {:?} generated nothing",
                o.id
            );
            assert!(
                !text[&o.id].trim().is_empty(),
                "job {:?} produced no text",
                o.id
            );
            // Each fork continues the shared conversation, so it pays for its
            // own question and not for the transcript.
            eprintln!("job {:?}: prefill={} ", o.id, prefill[&o.id]);
        }

        // Interleaving: the streams hand off to one another repeatedly rather
        // than each running to completion in turn (which would be 3 runs).
        eprintln!("hand-offs: {}", order.len());
        assert!(
            order.len() > questions.len(),
            "the forks ran serially, not interleaved (only {} hand-offs)",
            order.len()
        );

        // And they stayed separate: no fork answered another's question.
        let paris = text
            .values()
            .filter(|t| t.to_lowercase().contains("paris"))
            .count();
        assert!(
            paris <= 1,
            "the forks contaminated each other: {paris} mention Paris"
        );
    }

    /// The headline for `docs/DOUBLE-BTW.md`: a *second* in-pass aside must
    /// still reuse the prefix. The first one worked all along; the second one
    /// re-prefilled the whole conversation, because the resumed pass appended a
    /// second assistant span while the UI renders one merged section.
    ///
    /// Drives the real shape twice over: freeze, aside, resume, freeze again,
    /// aside again.
    #[cfg(ds4_engine)]
    #[test]
    fn a_second_aside_still_reuses_the_prefix() {
        use crate::engine::{Engine, EngineEvent, GenerationOptions};
        use std::cell::Cell;
        use std::fmt::Write as _;

        let Some(model) = std::env::var_os("PLANK_TEST_MODEL") else {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            return;
        };
        let tuning = crate::config::EngineTuning::default();
        let mut engine = super::Ds4Session::open(&model, backend(), 4096, 0, 100, &tuning).unwrap();
        let opts = GenerationOptions {
            seed: 91,
            n_predict: 64,
            ..GenerationOptions::default()
        };

        let base = "[user]\nCount slowly from one to forty.\n";
        // Text the main task has produced so far, spliced into every prompt the
        // way `run_turn` splices it.
        let mut produced = String::new();
        let mut asides = Vec::new();

        for round in 0..2 {
            // Freeze a pass partway, as a preempting `/btw` does.
            let seen = Cell::new(0);
            let mut prompt = base.to_owned();
            if !produced.is_empty() {
                let _ = write!(prompt, "[assistant]\n{produced}");
            }
            engine
                .generate(
                    crate::engine::Prompt::Flat(&prompt),
                    &opts,
                    &|| seen.get() > 6,
                    &|| false,
                    &mut |e| {
                        if let EngineEvent::Text(t) = e {
                            seen.set(seen.get() + 1);
                            produced.push_str(&t);
                        }
                    },
                )
                .unwrap();
            assert!(!produced.is_empty(), "round {round} produced a partial");

            // The aside, framed over the paused reply.
            let aside_prompt =
                format!("{base}[assistant]\n{produced}\n[user]\nWhat is the capital of France?\n");
            let mut remaining = 0;
            engine
                .generate_aside_forked(&aside_prompt, &opts, &|| false, &mut |e| {
                    if let EngineEvent::Prefill(p) = e {
                        remaining = remaining.max(p.total);
                    }
                })
                .unwrap();
            asides.push(remaining);
        }

        eprintln!("aside prefill by round: {asides:?}");

        // The structural invariant, and the one that actually discriminates:
        // two generations into one assistant message are one span, because the
        // rendered transcript holds them as one section. Appending instead is
        // what makes the next reconciliation diverge.
        let assistant_spans = engine
            .transcript_spans()
            .iter()
            .filter(|s| s.role == crate::ds4tokens::SpanRole::Assistant)
            .count();
        assert_eq!(
            assistant_spans, 1,
            "two resumed generations must be one assistant span, not {assistant_spans}"
        );

        // And the cost follows from it: the second aside prefills its question,
        // not the conversation. Held tight deliberately — with the fix both
        // rounds cost the same, and without it the second grew threefold even
        // on this short transcript.
        assert!(
            asides[1] <= asides[0] + 4,
            "the second aside re-prefilled the conversation instead of reusing \
             it (first={}, second={})",
            asides[0],
            asides[1]
        );
    }

    /// An aside answered while a pass is frozen must not rebuild the whole
    /// prompt. The frozen partial reply is live in the KV *and* recorded in the
    /// token transcript, but the aside's prompt does not contain it, so the
    /// aside's prompt is a strict *prefix* of the live KV — and
    /// `ds4_session_sync` cannot rewrite behind the live end, so a naive run
    /// rebuilds from zero (see `rollback_checkpoint_zero_reprefill`).
    ///
    /// Both tiers are measured here, because the fix has to hold for both.
    #[cfg(ds4_engine)]
    #[test]
    fn aside_during_a_frozen_pass_reuses_the_prefix() {
        use crate::engine::{Engine, EngineEvent, GenerationOptions};
        use std::cell::Cell;

        let Some(model) = std::env::var_os("PLANK_TEST_MODEL") else {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            return;
        };
        let tuning = crate::config::EngineTuning::default();
        let opts = GenerationOptions {
            seed: 61,
            n_predict: 64,
            ..GenerationOptions::default()
        };
        let base = "[user]\nCount slowly from one to thirty.\n";

        // One model, two fresh sessions over it — opening a second Ds4Model in
        // the same process is not supported.
        let shared = std::sync::Arc::new(
            super::Ds4Model::open(&model, backend(), 4096, 0, 100, &tuning).unwrap(),
        );

        // `forked` selects the tier. `freeze` decides whether the preceding
        // pass is interrupted (leaving a partial reply live in the KV) or runs
        // to completion — the only difference between the two, so any gap in
        // prefill cost is attributable to the freeze.
        let run = |forked: bool, freeze: bool| -> i32 {
            let mut engine = super::Ds4Session::from_model(std::sync::Arc::clone(&shared));
            let seen = Cell::new(0);
            let mut partial = String::new();
            engine
                .generate(
                    crate::engine::Prompt::Flat(base),
                    &opts,
                    &|| freeze && seen.get() > 6,
                    &|| false,
                    &mut |e| {
                        if let EngineEvent::Text(t) = e {
                            seen.set(seen.get() + 1);
                            partial.push_str(&t);
                        }
                    },
                )
                .unwrap();
            assert!(!partial.is_empty(), "the pass produced a reply");

            // `drain_btw_inner` frames the question onto the rendered
            // transcript *plus* the paused pass's partial reply, so the prompt
            // extends the live KV in both cases. Dropping that splice is the
            // bug this test guards: the partial is live in the KV, and a prompt
            // that omits it lands behind the live end and rebuilds from zero.
            let aside_prompt = format!(
                "{base}[assistant]\n{}\n[user]\nWhat is the capital of France?\n",
                partial.trim()
            );

            let mut remaining = 0;
            let sink = &mut |e: EngineEvent| {
                if let EngineEvent::Prefill(p) = e {
                    remaining = remaining.max(p.total);
                }
            };
            if forked {
                engine
                    .generate_aside_forked(&aside_prompt, &opts, &|| false, sink)
                    .unwrap();
            } else {
                engine
                    .generate_aside(&aside_prompt, &opts, &|| false, sink)
                    .unwrap();
            }
            remaining
        };

        for forked in [false, true] {
            let tier = if forked { "forked" } else { "destructive" };
            let clean = run(forked, false);
            let frozen = run(forked, true);
            eprintln!("{tier} aside: after-clean-pass={clean} after-frozen-pass={frozen}");
            assert!(
                frozen <= clean,
                "{tier}: freezing the pass cost the aside its cache — it \
                 prefilled {frozen} tokens where an unfrozen pass costs \
                 {clean}. The partial reply is live in the KV but absent from \
                 the aside's prompt, so the prompt no longer extends the live \
                 end and ds4_session_sync rebuilds from zero."
            );
        }
    }

    /// The suspend/resume shape `run_turn` actually drives: a pass is frozen
    /// mid-generation (partial reply in the KV, *not* in the token transcript),
    /// an aside is answered, then the pass resumes with the partial spliced
    /// back onto the prompt. The resume must cost nothing — that is the whole
    /// point of freezing rather than re-running.
    #[cfg(ds4_engine)]
    #[test]
    fn forked_aside_does_not_cost_the_resume_its_cache() {
        use crate::engine::{Engine, EngineEvent, GenerationOptions};
        use std::cell::Cell;

        let Some(model) = std::env::var_os("PLANK_TEST_MODEL") else {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            return;
        };
        let tuning = crate::config::EngineTuning::default();
        let mut engine = super::Ds4Session::open(&model, backend(), 4096, 0, 100, &tuning).unwrap();
        let opts = GenerationOptions {
            seed: 51,
            n_predict: 64,
            ..GenerationOptions::default()
        };

        let base = "[user]\nCount slowly from one to twenty.\n";

        // Freeze a pass partway: interrupt after a few text events, exactly as
        // a preempting `/btw` does. The partial stays in the KV; nothing is
        // recorded to the transcript.
        let seen = Cell::new(0);
        let mut partial = String::new();
        engine
            .generate(
                crate::engine::Prompt::Flat(base),
                &opts,
                &|| seen.get() > 6,
                &|| false,
                &mut |e| {
                    if let EngineEvent::Text(t) = e {
                        seen.set(seen.get() + 1);
                        partial.push_str(&t);
                    }
                },
            )
            .unwrap();
        assert!(!partial.is_empty(), "the frozen pass produced a partial");

        // The aside runs while the pass is frozen.
        let mut aside_text = String::new();
        engine
            .generate_aside_forked(
                &format!("{base}[user]\nWhat is the capital of France?\n"),
                &opts,
                &|| false,
                &mut |e| {
                    if let EngineEvent::Text(t) = e {
                        aside_text.push_str(&t);
                    }
                },
            )
            .unwrap();
        assert!(!aside_text.is_empty(), "the aside answers");

        // Resume: `run_turn` re-opens the assistant turn with the partial so
        // the engine splices its exact tokens and continues.
        let resume_prompt = format!("{base}[assistant]\n{partial}");
        let remaining = gen_capture_prefill(&mut engine, &resume_prompt, &opts);
        eprintln!(
            "resume after aside: remaining={remaining} partial_chars={}",
            partial.len()
        );

        // A cold session over the identical resume prompt is the calibration:
        // it has to evaluate the whole thing.
        let cold = {
            let mut c = super::Ds4Session::from_model(engine.model_arc());
            gen_capture_prefill(&mut c, &resume_prompt, &opts)
        };
        eprintln!("resume cold control: {cold}");
        assert!(
            remaining < cold,
            "the aside cost the main pass its cache: resuming re-prefilled \
             {remaining} tokens where a cold start pays {cold}"
        );
    }

    /// §6.4's strongest regression: a forked aside must leave the main session
    /// exactly as it found it — the direct analogue of the invariant
    /// `generate_aside` protects with `RestoreOnDrop`, but held structurally
    /// here because the aside never touches the live session at all.
    #[cfg(ds4_engine)]
    #[test]
    fn forked_aside_leaves_the_main_session_clean() {
        use crate::engine::{Engine, GenerationOptions};
        let Some(model) = std::env::var_os("PLANK_TEST_MODEL") else {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            return;
        };
        let tuning = crate::config::EngineTuning::default();
        let mut engine = super::Ds4Session::open(&model, backend(), 4096, 0, 100, &tuning).unwrap();
        let opts = GenerationOptions {
            seed: 31,
            n_predict: 16,
            ..GenerationOptions::default()
        };

        let transcript = "[user]\nName a fruit.\n";
        let (_, reply) = gen_capture_reply(&mut engine, transcript, &opts);
        let pos_before = engine.ctx_tokens();
        let tokens_before = engine.transcript_tokens().to_vec();

        let mut aside_text = String::new();
        engine
            .generate_aside_forked(
                "[user]\nWhat is the capital of France?\n",
                &opts,
                &|| false,
                &mut |e| {
                    if let crate::engine::EngineEvent::Text(t) = e {
                        aside_text.push_str(&t);
                    }
                },
            )
            .unwrap();
        assert!(!aside_text.is_empty(), "the aside produces an answer");

        assert_eq!(
            engine.ctx_tokens(),
            pos_before,
            "the aside must not move the main cursor"
        );
        assert_eq!(
            engine.transcript_tokens(),
            tokens_before,
            "the aside must not touch the main token transcript"
        );

        // And the main task continues as if nothing happened: its next turn
        // still reuses its own prefix rather than rebuilding.
        let continuation = format!(
            "{transcript}[assistant]\n{}\n[user]\nName a planet.\n",
            reply.trim()
        );
        let remaining = gen_capture_prefill(&mut engine, &continuation, &opts);
        let cold = {
            let mut c = super::Ds4Session::from_model(engine.model_arc());
            gen_capture_prefill(&mut c, &continuation, &opts)
        };
        assert!(
            remaining < cold,
            "the main session's KV survived the aside intact \
             (remaining={remaining} < cold={cold})"
        );
    }

    /// P4 — the two sessions diverge without contaminating each other. B is
    /// asked something A never saw; A's own continuation must not mention it,
    /// and both must keep producing output.
    #[cfg(ds4_engine)]
    #[test]
    fn clone_diverges_independently() {
        use crate::engine::{EngineEvent, GenerationOptions};
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        let Some(host) = clone_test_host(2) else {
            return;
        };
        let a = host.attach().unwrap();
        let opts = GenerationOptions {
            seed: 11,
            n_predict: 16,
            ..GenerationOptions::default()
        };
        let shared = "[user]\nName a fruit.\n";
        let mut reply = String::new();
        a.generate(shared, &opts, Arc::new(AtomicBool::new(false)), &mut |e| {
            if let EngineEvent::Text(t) = e {
                reply.push_str(&t);
            }
        })
        .unwrap();

        let b = host.attach_clone(&a).unwrap();
        let prefix = format!("{shared}[assistant]\n{reply}\n");

        let mut out_b = String::new();
        b.generate(
            &format!("{prefix}[user]\nWhat is the capital of France?\n"),
            &opts,
            Arc::new(AtomicBool::new(false)),
            &mut |e| {
                if let EngineEvent::Text(t) = e {
                    out_b.push_str(&t);
                }
            },
        )
        .unwrap();

        let mut out_a = String::new();
        a.generate(
            &format!("{prefix}[user]\nName a planet.\n"),
            &opts,
            Arc::new(AtomicBool::new(false)),
            &mut |e| {
                if let EngineEvent::Text(t) = e {
                    out_a.push_str(&t);
                }
            },
        )
        .unwrap();

        assert!(!out_a.is_empty() && !out_b.is_empty());
        assert!(
            !out_a.to_lowercase().contains("paris"),
            "B's aside must not leak into A's continuation: {out_a}"
        );
    }

    /// Polls host status until `pick` yields a value, or the budget runs out.
    /// Host commands reply from the GPU thread *before* it republishes status,
    /// so a status read right after `attach_clone` races the publish.
    #[cfg(ds4_engine)]
    fn poll_host<T>(
        host: &crate::host::EngineHost,
        pick: impl Fn(&crate::host::HostStatus) -> Option<T>,
    ) -> Option<T> {
        for _ in 0..500 {
            if let Some(v) = pick(&host.status()) {
                return Some(v);
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        None
    }

    /// Opens a shared model and host for the clone tests, or `None` when no
    /// test model is configured. Metal-only; see the module note above.
    #[cfg(ds4_engine)]
    fn clone_test_host(max_sessions: usize) -> Option<crate::host::EngineHost> {
        use crate::host::{EngineHost, HostConfig};

        let model_path = std::env::var_os("PLANK_TEST_MODEL").or_else(|| {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            None
        })?;
        let tuning = crate::config::EngineTuning::default();
        let model = super::Ds4Model::open_shared(
            &model_path,
            backend(),
            4096,
            0,
            100,
            &tuning,
            "you are a helpful assistant",
        )
        .unwrap();
        Some(EngineHost::new(
            model,
            HostConfig {
                max_sessions,
                slice_tokens: crate::host::DEFAULT_SLICE_TOKENS,
                idle_reclaim: None,
                ..HostConfig::default()
            },
        ))
    }

    // #28 — idle-reclaim restore keeps context without a cold re-prefill. Via
    // the shared EngineHost: attach, generate (recording the system-prompt
    // reuse baseline), force idle reclamation (KV snapshotted to disk + dropped)
    // with a short idle window, then a follow-up *continuation* restores from
    // disk. Proof: the first Prefill event's reused count exceeds the
    // system-prompt baseline, i.e. the session's own context survived the
    // reclaim and was not re-prefilled.
    #[cfg(ds4_engine)]
    #[test]
    fn idle_reclaim_restore_no_cold_reprefill() {
        use crate::engine::{EngineEvent, GenerationOptions};
        use crate::host::{EngineHost, HostConfig};
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use std::time::Duration;

        let Some(model_path) = std::env::var_os("PLANK_TEST_MODEL") else {
            eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
            return;
        };
        let tuning = crate::config::EngineTuning::default();
        let model = super::Ds4Model::open_shared(
            &model_path,
            backend(),
            4096,
            0,
            100,
            &tuning,
            "you are a helpful assistant",
        )
        .unwrap();
        let host = EngineHost::new(
            model,
            HostConfig {
                max_sessions: 2,
                slice_tokens: crate::host::DEFAULT_SLICE_TOKENS,
                idle_reclaim: Some(Duration::from_millis(150)),
                ..HostConfig::default()
            },
        );
        let s = host.attach().unwrap();
        let opts = GenerationOptions {
            seed: 7,
            n_predict: 12,
            ..GenerationOptions::default()
        };

        // First turn: just the reply. The reuse measurement comes later, from
        // `total` — see the cold control below.
        let mut reply1 = String::new();
        s.generate(
            "[user]\nName a fruit.\n",
            &opts,
            Arc::new(AtomicBool::new(false)),
            &mut |e| {
                if let EngineEvent::Text(t) = e {
                    reply1.push_str(&t);
                }
            },
        )
        .unwrap();
        assert!(!reply1.is_empty(), "first turn must produce a reply");

        // Force reclamation to disk (short idle window; wait for the scheduler).
        let reclaimed = (0..600).any(|_| {
            if host.status().sessions.iter().any(|x| x.reclaimed) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(5));
            false
        });
        assert!(reclaimed, "idle session must be reclaimed to disk");

        // Follow-up continuation: after restore from disk, the reused prefix
        // must reach past the system prompt into the prior turn + reply.
        let transcript2 =
            format!("[user]\nName a fruit.\n[assistant]\n{reply1}\n[user]\nName a planet.\n");
        let (stats, restored_total) = prefill_total(&s, &transcript2, &opts);
        assert!(stats.generated > 0, "restored session generates normally");

        // Control: a fresh session over the same warm system prompt, given the
        // identical transcript, has to evaluate the whole conversation.
        let cold = host.attach().unwrap();
        let (_, cold_total) = prefill_total(&cold, &transcript2, &opts);
        assert!(
            cold_total > 0,
            "the control must prefill something for the comparison to mean anything"
        );
        assert!(
            restored_total < cold_total,
            "restore kept context beyond the system prompt: no cold re-prefill \
             (restored={restored_total} < cold={cold_total})"
        );
        drop(cold);
        assert!(
            host.status().sessions.iter().all(|x| !x.reclaimed),
            "session is resident again after restore"
        );
    }
}
