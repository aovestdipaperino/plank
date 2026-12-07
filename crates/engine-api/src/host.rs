//! The traits a shared engine host drives: [`ModelHandle`] for the shared
//! weights and [`HostSession`] for one cooperatively scheduled session.
//!
//! The host itself (the GPU worker thread, admission and reclamation) stays in
//! the agent, which re-exports these from its `host` module; they live here so
//! an engine crate can implement them without depending on the agent.
//! Section numbers (§) refer to `docs/SHARED-ENGINE-DESIGN.md`.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::engine::{EngineError, EngineEvent, GenerationOptions, GenerationStats};

/// Default round-robin slice granularity, in tokens (design §5, K≈8–16).
pub const DEFAULT_SLICE_TOKENS: usize = 12;

/// Fallback estimate of resident KV bytes per context token, used by the
/// KV-bytes admission budget when the model does not supply a better figure
/// (design §7). Deliberately conservative; the real per-token cost depends on
/// the model's layer/head geometry and quant. Only used to *size* admission,
/// never to allocate — over-estimating simply admits fewer sessions.
pub const DEFAULT_KV_BYTES_PER_TOKEN: u64 = 128 * 1024;

/// The shared, immutable model: weights, tokenizer, and the Metal command
/// queue. Held behind an `Arc`; its strong count *is* the refcount the issue
/// asks for — the last drop frees the engine and Metal context (§4).
///
/// [`spawn`](ModelHandle::spawn) creates a fresh session over the shared
/// weights, positioned after the warm system-prompt prefix (§6). It runs on
/// the GPU worker thread, so implementations may freely touch the engine.
pub trait ModelHandle: Send + Sync + 'static {
    /// Creates a fresh session over the shared weights with a context window of
    /// `ctx_size` tokens (design §7, v2 per-client sizing). The host clamps
    /// `ctx_size` to `[1, self.ctx_size()]` before calling, so implementations
    /// may pass it straight to `ds4_session_create`.
    ///
    /// # Errors
    /// Returns [`EngineError`] if the session cannot be created.
    fn spawn(self: Arc<Self>, ctx_size: i32) -> Result<Box<dyn HostSession>, EngineError>;

    /// Human-readable model name for status displays.
    fn model_name(&self) -> String {
        String::new()
    }

    /// Context window size in tokens.
    fn ctx_size(&self) -> i32;

    /// Estimated resident KV bytes per context token, for the KV-bytes
    /// admission budget (design §7). The default is a conservative constant;
    /// a backend that knows its true per-token cost may override it.
    fn kv_bytes_per_token(&self) -> u64 {
        DEFAULT_KV_BYTES_PER_TOKEN
    }

    /// Approximate token count of `text` for context accounting. Reads only the
    /// immutable tokenizer, so it may run off the GPU thread (design §3).
    fn count_tokens(&self, text: &str) -> i32 {
        i32::try_from(text.len() / 4).unwrap_or(i32::MAX)
    }
}

/// A live session driven cooperatively on the GPU worker thread. All methods
/// run on that one thread, so implementations need not be `Send`/`Sync`.
pub trait HostSession {
    /// Begins a new generation over `transcript`; the following
    /// [`advance`](HostSession::advance) calls produce its tokens.
    fn begin(&mut self, transcript: String, opts: GenerationOptions);

    /// Advances the current generation by up to `k` tokens, streaming text via
    /// `sink`. `interrupt` is polled cooperatively.
    ///
    /// Returns `Ok(None)` when more tokens remain (yield to the next session),
    /// `Ok(Some(stats))` when this generation has finished (or was
    /// interrupted), and `Err` on a backend failure. The first call performs
    /// the non-preemptible suffix prefill before producing tokens (§5).
    ///
    /// # Errors
    /// Returns [`EngineError`] on a backend failure.
    fn advance(
        &mut self,
        k: usize,
        interrupt: &AtomicBool,
        sink: &mut dyn FnMut(EngineEvent),
    ) -> Result<Option<GenerationStats>, EngineError>;

    /// Current resident KV size in tokens, for host accounting (design §7).
    /// Reads only local session state on the GPU thread; defaults to 0.
    fn ctx_tokens(&self) -> i32 {
        0
    }

    /// Serializes the session's live KV to owned bytes so its context can be
    /// reclaimed while idle (design §7). Returns `None` when the backend cannot
    /// snapshot, in which case the scheduler leaves the session live (never
    /// reclaims it). Runs on the GPU thread.
    fn snapshot_bytes(&mut self) -> Option<Vec<u8>> {
        None
    }

    /// Restores KV from bytes previously produced by [`snapshot_bytes`], into a
    /// freshly spawned session, on the next request after reclamation. The bytes
    /// were read back from disk, so implementations MUST use the non-owning
    /// `restore_bytes` FFI path (FINDINGS: disk-read snapshots must not be freed
    /// by the engine). Runs on the GPU thread.
    ///
    /// # Errors
    /// Returns [`EngineError`] if the backend rejects the payload.
    fn restore_bytes(&mut self, _bytes: &[u8]) -> Result<(), EngineError> {
        Ok(())
    }
}
