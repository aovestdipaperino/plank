// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! A native-Rust model behind [`Engine`], over a [`NativeSession`]: gemma-engine's
//! shared session for Gemma and Flint, the Inkling engine's owned session for Inkling.
//!
//! The transcript discipline is the ds4 engine's: the rendered transcript is
//! split into sections, the leading sections that match recorded spans keep
//! their tokens verbatim, and only the rest is rendered (with the family's
//! chat template) and tokenized. Unlike the ds4 KV, the native session's is
//! prefix-truncatable, so a prompt that diverges anywhere keeps the KV up to
//! that token and prefills only the remainder. Gemma and Flint drop K/V rows;
//! Inkling restores a conv checkpoint and replays up to 64 tokens, which is
//! within the engine's truncation gates but not bit-exact.
//!
//! What differs between model families (opening the file, the template, the
//! stop ids, the stream translation) sits behind [`NativeFamily`]; the
//! reconcile, the KV and warm walk and the [`Engine`] impl are shared here.

use std::path::Path;
use std::sync::Arc;

use gemma_engine::Device;
use gemma_engine::sample::Sampler;
use gemma_engine::session::Session;
use gemma_engine::template::{self, Kind};

use engine_api::Backend;
use engine_api::ds4tokens::{SectionKey, SpanRole, TokenTranscript, parse_sections};
use engine_api::engine::kv_debug;
use engine_api::engine::{
    AsideStream, Engine, EngineError, EngineEvent, GenerationOptions, GenerationStats, KvReuse,
    PrefillProgress, Prompt, ThinkMode, Utf8Stream,
};
use engine_api::kvcache::KVCache;

/// Tokens a prefill evaluates between progress reports (the session's own
/// chunk size, so each report is one forward): the default of
/// [`NativeFamily::prefill_chunk`].
const PREFILL_CHUNK: usize = 512;

/// The context used when the caller asks for none and the machine's memory
/// is unknown; otherwise [`default_ctx`] sizes it from the RAM.
const DEFAULT_CTX: usize = 32_768;

/// What [`NativeEngine`] needs from a live session: the tokens it holds and
/// the six operations the reconcile, the warm walk and the snapshots use.
/// gemma-engine's [`Session`] is one (Gemma, Flint); a family whose model
/// keeps its own state implements it over that.
pub trait NativeSession: Send + std::fmt::Debug + 'static {
    /// The tokens the session's state was built from.
    fn tokens(&self) -> &[u32];
    /// The most tokens it holds.
    fn ctx(&self) -> usize;
    /// The tokens [`Self::truncate`] would keep for `n`: `min(n, len)`, or
    /// 0 when that prefix can no longer be represented.
    fn reusable(&self, n: usize) -> usize;
    /// Keeps the first `n` tokens and returns how many are left.
    fn truncate(&mut self, n: usize) -> usize;
    /// Evaluates `toks` after the current tokens; `None` when `interrupt`
    /// answered `true` first.
    ///
    /// # Errors
    /// A full context or a model failure.
    fn prefill(
        &mut self,
        toks: &[u32],
        interrupt: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<f32>>, EngineError>;
    /// Evaluates one token and returns its logits.
    ///
    /// # Errors
    /// As [`Self::prefill`].
    fn step(&mut self, tok: u32) -> Result<Vec<f32>, EngineError>;

    /// Optional zero-copy greedy AR step: feeds `tok` and returns the GPU-computed argmax token.
    /// Returns `Ok(None)` if the session does not support GPU-side greedy argmax.
    ///
    /// # Errors
    /// When the backend step fails.
    fn step_greedy(&mut self, _tok: u32) -> Result<Option<u32>, EngineError> {
        Ok(None)
    }
    /// The session as bytes for [`Self::restore`].
    ///
    /// # Errors
    /// When the state cannot be read back.
    fn snapshot(&self) -> Result<Vec<u8>, EngineError>;
    /// Replaces the session with a [`Self::snapshot`]; unchanged on a blob
    /// that does not match.
    ///
    /// # Errors
    /// A blob of another model, format or context.
    fn restore(&mut self, bytes: &[u8]) -> Result<(), EngineError>;

    /// Whether this session has an active speculative drafter (e.g. `DSpark`).
    fn supports_spec(&self) -> bool {
        false
    }

    /// Runs one speculative draft + verify pass starting from `token` (not yet fed).
    /// Returns `Some((drafted_ids, verify_logits_per_slot))` with `verify_logits.len() == drafted.len() + 1`.
    ///
    /// # Errors
    /// When drafting or verification fails.
    #[allow(clippy::type_complexity)]
    fn spec_verify(
        &mut self,
        _token: u32,
        _max_k: usize,
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, EngineError> {
        Ok(None)
    }

    /// Optional zero-copy greedy speculative verify: returns `Some((drafted_ids, target_argmax_ids))`
    /// with `target_argmax_ids.len() == drafted_ids.len() + 1`, avoiding full-vocab logits copies.
    ///
    /// # Errors
    /// When drafting or verification fails.
    #[allow(clippy::type_complexity)]
    fn spec_verify_greedy(
        &mut self,
        _token: u32,
        _max_k: usize,
    ) -> Result<Option<(Vec<u32>, Vec<u32>)>, EngineError> {
        Ok(None)
    }

    /// Like [`Self::spec_verify_greedy`], fusing GPU top-K extraction when
    /// `topk_k > 0` so [`Self::spec_verify_slot_topk`] avoids a second GPU sync.
    ///
    /// # Errors
    /// When drafting or verification fails.
    #[allow(clippy::type_complexity)]
    fn spec_verify_topk(
        &mut self,
        token: u32,
        max_k: usize,
        _topk_k: usize,
    ) -> Result<Option<(Vec<u32>, Vec<u32>)>, EngineError> {
        self.spec_verify_greedy(token, max_k)
    }

    /// Optional zero-copy single-token sampled step: advances by `tok` and
    /// passes the logits slice directly to `sample` without copying the full
    /// vocabulary to a `Vec<f32>`. Returns `Ok(None)` when not implemented.
    ///
    /// # Errors
    /// When the backend step fails.
    fn step_sample(
        &mut self,
        _tok: u32,
        _sample: &mut dyn FnMut(&[f32]) -> u32,
    ) -> Result<Option<u32>, EngineError> {
        Ok(None)
    }

    /// Optional single-slot logit readback (`0..=drafted.len()`) from the last
    /// [`Self::spec_verify_greedy`] call, used to sample the mismatch or bonus token
    /// on non-greedy turns without copying all verify rows.
    fn spec_verify_slot_logits(&self, _slot: usize) -> Option<Vec<f32>> {
        None
    }

    /// Optional zero-copy single-slot sampling from the last
    /// [`Self::spec_verify_greedy`] call.
    fn spec_verify_slot_sample(
        &self,
        _slot: usize,
        _sample: &mut dyn FnMut(&[f32]) -> u32,
    ) -> Option<u32> {
        None
    }

    /// Optional GPU-side top-K AR step: feeds `tok` and returns the top `k`
    /// `(token_id, logit)` pairs computed on the device without touching the
    /// full-vocab logits buffer from the CPU.
    ///
    /// # Errors
    /// When the backend step fails.
    fn step_topk(&mut self, _tok: u32, _k: usize) -> Result<Option<Vec<(u32, f32)>>, EngineError> {
        Ok(None)
    }

    /// Optional GPU-side top-K extraction for verify row `slot` from the last
    /// [`Self::spec_verify_greedy`] call.
    ///
    /// # Errors
    /// When the backend kernel fails.
    fn spec_verify_slot_topk(
        &self,
        _slot: usize,
        _k: usize,
    ) -> Result<Option<Vec<(u32, f32)>>, EngineError> {
        Ok(None)
    }

    /// Commits `accepted` tokens (`1..=drafted.len()+1`) from the last [`Self::spec_verify`] call
    /// and rolls back any rejected suffix.
    ///
    /// # Errors
    /// When committing or rolling back fails.
    fn spec_commit(&mut self, _accepted: usize) -> Result<(), EngineError> {
        Ok(())
    }

    /// Whether this session supports directional steering.
    fn supports_steering(&self) -> bool {
        false
    }

    /// Whether this session has a loaded vision encoder.
    fn has_vision(&self) -> bool {
        false
    }

    /// Encodes an image file (PNG/JPEG) into a [`VisionEmbedding`].
    ///
    /// # Errors
    /// `EngineError::unsupported()` when no vision encoder is loaded, or a
    /// decode/inference failure.
    fn vision_encode_file(
        &mut self,
        _path: &str,
    ) -> Result<engine_api::engine::VisionEmbedding, EngineError> {
        Err(EngineError::unsupported())
    }

    /// Prefills one encoded visual embedding span into the session, returning
    /// the last row's logits or `None` when interrupted.
    ///
    /// # Errors
    /// `EngineError::unsupported()` when unsupported, or a backend failure.
    fn prefill_vision(
        &mut self,
        _emb: &engine_api::engine::VisionEmbedding,
        _placeholder_tok: u32,
        _interrupt: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        Err(EngineError::unsupported())
    }

    /// Activation-edit variant string for KV fingerprinting (empty when none).
    fn kv_variant(&self) -> String {
        String::new()
    }

    /// Active FFN steering scale when a vector is loaded.
    fn steering_ffn(&self) -> Option<f32> {
        None
    }

    /// Updates FFN steering scale live without resetting KV.
    ///
    /// # Errors
    /// When this session does not support steering, has no vector loaded, or
    /// the scale is invalid.
    fn set_steering_ffn(&mut self, _scale: f32) -> Result<(), EngineError> {
        Err(EngineError::new(
            "this engine has no directional steering to set",
        ))
    }

    /// Replaces the steering direction vector and FFN scale live without
    /// resetting KV.
    ///
    /// # Errors
    /// When this session cannot switch direction live or the vector file is invalid.
    fn set_steering_direction(
        &mut self,
        _file: &std::path::Path,
        _ffn: f32,
    ) -> Result<(), EngineError> {
        Err(EngineError::new(
            "this engine cannot switch steering direction live",
        ))
    }

    /// Holds live FFN steering at 0 (`hold = true`) during Tier 1-3 warm or
    /// arms it (`hold = false`) before user-turn prefill/decode
    /// (`--dir-steering-from user`).
    fn hold_steering(&mut self, _hold: bool) {}
    /// Whether this session supports single-session multi-slot batched fanout.
    fn supports_batch_fanout(&self) -> bool {
        false
    }

    /// Forks `n_slots` private suffix slots sharing the current KV prefix `[0..tokens().len())`.
    ///
    /// # Errors
    /// When unsupported or slot allocation fails.
    fn fork_slots(&mut self, _n_slots: usize, _suffix_cap: usize) -> Result<(), EngineError> {
        Err(EngineError::unsupported())
    }

    /// Prefills `toks` into fanout slot `slot_id` and returns its greedy next token.
    ///
    /// # Errors
    /// When unsupported or prefill fails.
    fn prefill_slot(&mut self, _slot_id: usize, _toks: &[u32]) -> Result<u32, EngineError> {
        Err(EngineError::unsupported())
    }

    /// Advances all active fanout slots by 1 token in a single batched GPU pass.
    ///
    /// # Errors
    /// When unsupported or batched decode fails.
    fn step_batch(&mut self, _active: &[(usize, u32)]) -> Result<Vec<u32>, EngineError> {
        Err(EngineError::unsupported())
    }

    /// One step of a slot decoding alone, speculatively when the backend
    /// can: feeds `tok` and returns the greedy continuation, `[next]` or,
    /// when a draft was accepted, `[draft, next]` with the draft already fed.
    /// `None` when the backend has no such step; the caller then uses
    /// [`Self::step_batch`].
    ///
    /// # Errors
    /// A failed step.
    fn slot_spec_step(&mut self, _slot: usize, _tok: u32) -> Result<Option<Vec<u32>>, EngineError> {
        Ok(None)
    }

    /// Releases all temporary fanout slot buffers and returns to single-session mode.
    fn drop_slots(&mut self) {}

    /// Whether fan-out slots can outlive one [`Engine::generate_batch`] call
    /// ([`Self::slot_truncate`], [`Self::retain_slots`]), so a sub-agent's
    /// next round prefills only what its transcript gained. Slots that do
    /// are sized to the whole context, so a backend whose slot buffers are
    /// committed up front should say no.
    fn slots_persist(&self) -> bool {
        false
    }

    /// Cuts slot `slot` back to at most `n` tokens past the fork point and
    /// returns how many it keeps (possibly fewer, down to 0).
    ///
    /// # Errors
    /// When unsupported, or the slot cannot be cut back or forked again.
    fn slot_truncate(&mut self, _slot: usize, _n: usize) -> Result<usize, EngineError> {
        Err(EngineError::unsupported())
    }

    /// Keeps only the slots `order` names, renumbered in that order.
    ///
    /// # Errors
    /// When unsupported or `order` is invalid.
    fn retain_slots(&mut self, _order: &[usize]) -> Result<(), EngineError> {
        Err(EngineError::unsupported())
    }

    /// Bytes one fan-out slot costs beyond its copy of the KV rows: its
    /// recurrent state and working buffers. Counted against the fan-out
    /// memory budget ([`FANOUT_RAM_DIVISOR`]).
    fn slot_overhead_bytes(&self) -> usize {
        0
    }
}

/// A fan-out's slots may hold at most this fraction of the machine's RAM
/// (`1 / FANOUT_RAM_DIVISOR`): each slot copies the forked KV rows, so a wide
/// fan-out at depth is the one thing here whose memory grows with a setting
/// (`agents.maxParallel`). A fan-out past it is refused, and the sub-agents
/// run one at a time instead.
pub const FANOUT_RAM_DIVISOR: usize = 4;

/// What `n` slots forked at `depth` and growing to `depth + suffix` cost.
#[must_use]
pub fn fanout_bytes(
    n: usize,
    depth: usize,
    suffix: usize,
    kv_per_token: usize,
    overhead: usize,
) -> usize {
    n.saturating_mul(
        depth
            .saturating_add(suffix)
            .saturating_mul(kv_per_token)
            .saturating_add(overhead),
    )
}

impl<M> NativeSession for Session<M>
where
    M: gemma_engine::session::SessionModel + Send + Sync + std::fmt::Debug + 'static,
{
    fn tokens(&self) -> &[u32] {
        Session::tokens(self)
    }
    fn ctx(&self) -> usize {
        Session::ctx(self)
    }
    fn reusable(&self, n: usize) -> usize {
        Session::reusable(self, n)
    }
    fn truncate(&mut self, n: usize) -> usize {
        Session::truncate(self, n)
    }
    fn prefill(
        &mut self,
        toks: &[u32],
        interrupt: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        Session::prefill(self, toks, interrupt).map_err(engine_error)
    }
    fn step(&mut self, tok: u32) -> Result<Vec<f32>, EngineError> {
        Session::step(self, tok).map_err(engine_error)
    }
    fn snapshot(&self) -> Result<Vec<u8>, EngineError> {
        Session::snapshot(self).map_err(engine_error)
    }
    fn restore(&mut self, bytes: &[u8]) -> Result<(), EngineError> {
        Session::restore(self, bytes).map_err(engine_error)
    }
}

/// What a model family supplies to [`NativeEngine`].
pub trait NativeFamily: Sized + Send + std::fmt::Debug + 'static {
    /// The opened model the family and its sessions share.
    type Model: Send + Sync + std::fmt::Debug + 'static;
    /// The live session type.
    type Session: NativeSession;
    /// Per-generation stream state turning sampled ids into text.
    type Translator: Default + Send + 'static;
    /// Short tag for `PLANK_KV_DEBUG` lines ("gemma", "flint").
    const LABEL: &'static str;
    /// Whether the family's kernels run on a CUDA device. Flint's NVFP4
    /// kernels exist for Metal and the CPU only.
    const SUPPORTS_CUDA: bool;
    /// Whether the family's kernels run on a Metal device. True for every
    /// family that ships today; a family without them opens on the CPU with
    /// no device chosen, and `--metal` is refused.
    const SUPPORTS_METAL: bool = true;

    /// Opens the model at `path` on `device`, with rotary tables for `cap`
    /// positions.
    ///
    /// # Errors
    /// When the file does not load as this family's model.
    fn open(
        path: &Path,
        device: &Device,
        cap: usize,
    ) -> Result<(Arc<Self::Model>, Self), EngineError>;

    /// Where `model` actually runs (`"metal"`, `"cpu"`), when the family may
    /// choose otherwise than the device it was handed (`NemoChonk` opens on
    /// the CPU on a paravirtual GPU); `None` keeps the device's own name.
    fn device_label(_model: &Self::Model) -> Option<&'static str> {
        None
    }

    /// `(context_length, kv_bytes_per_token)` from the file header alone.
    ///
    /// The first figure is the window a launch with no `-c` would open, which
    /// the shared default then weighs against RAM. Gemma and Flint report the
    /// trained context; Inkling allocates its K/V at open, so it reports a
    /// RAM-sized window (`inklingengine::default_window`, at most 32,768).
    ///
    /// # Errors
    /// When the header does not read as this family's.
    fn probe(path: &Path) -> Result<(usize, usize), EngineError>;

    /// Bytes of KV one token takes.
    fn kv_bytes_per_token(model: &Self::Model) -> usize;

    /// Positions `model` can attend over, after `open` clamped it.
    fn context_length(model: &Self::Model) -> usize;

    /// An empty session of at most `ctx` tokens on `model`.
    ///
    /// # Errors
    /// When the session's state cannot be allocated.
    fn session(model: &Arc<Self::Model>, ctx: usize) -> Result<Self::Session, EngineError>;

    /// Whether a divergence behind the live end does not rebuild from zero,
    /// so the agent can skip fork snapshots and ladder rungs
    /// ([`Engine::kv_truncates_exactly`]). It is read as that, not as
    /// bit-exactness. True for a session that only drops K/V (Gemma, Flint).
    /// Inkling answers true as well although its truncation is a replay of up
    /// to 64 tokens that is not bit-exact, and `PLANK_INKLING_EXACT=0` makes
    /// it false; see `docs/INKLING.md`.
    fn truncates_exactly(&self) -> bool {
        true
    }

    /// Ids recorded after a reply that the model did not write: what closes
    /// a block a cut-short reply left open. They join the reply's span and
    /// are evaluated with the next prompt. None by default.
    fn reply_closing(&self, _tr: &Self::Translator) -> Vec<u32> {
        Vec::new()
    }

    /// The translator a pass under `opts` starts with, for a family whose
    /// stream depends on how the pass was opened (a resumed reply,
    /// `opts.continue_reply`, whose text so far ended inside a block its
    /// recorded ids closed). The default, a fresh translator, ignores `opts`.
    fn translator_for(&self, _opts: &GenerationOptions) -> Self::Translator {
        Self::Translator::default()
    }

    /// Told the reasoning level before the session is invalidated for it,
    /// for a family whose template renders more than on and off.
    fn think_changed(&mut self, _mode: ThinkMode) {}

    /// The model's display name.
    fn model_name(&self) -> String;

    /// BOS for the first span, when the family wants one.
    fn bos(&self) -> Option<u32>;

    /// One section as token ids (classify + render + encode).
    fn render(
        &self,
        kind: Kind,
        text: &str,
        prev: Option<Kind>,
        think: bool,
        trusted_len: usize,
    ) -> Vec<u32>;

    /// Placeholder token id stored in the token transcript for each visual
    /// embedding position (e.g. `<|image_pad|>` on Qwen4, `[IMG]` on `NemoChonk`).
    fn vision_placeholder_token(&self) -> Option<u32> {
        None
    }

    /// Renders a section that carries one or more images (`image_token_counts`
    /// gives each image's visual token count). Returns `(ids, image_offsets)`
    /// where `image_offsets[k]` is the index in `ids` where image `k`'s
    /// `image_token_counts[k]` placeholder tokens start.
    fn render_with_images(
        &self,
        _kind: Kind,
        _text: &str,
        _prev: Option<Kind>,
        _think: bool,
        _trusted_len: usize,
        _image_token_counts: &[usize],
    ) -> Option<(Vec<u32>, Vec<usize>)> {
        None
    }

    /// The ids the reply starts with after `last`.
    fn generation_prefix(&self, last: Option<Kind>, think: bool) -> Vec<u32>;

    /// The text and ids of an already-closed reasoning block, for a family
    /// that cannot switch thinking off in its template: `generate` places
    /// them after the generation prefix on a pass whose mode is
    /// [`ThinkMode::Off`] while the session's is not (the agent's
    /// closed-think recovery after a reasoning-guard stop), and records them
    /// as the reply's opening. `None`, the default, leaves such a pass as it
    /// is.
    fn closed_think_reply(&self) -> Option<(String, Vec<u32>)> {
        None
    }

    /// Whether sampling `id` ends the reply. A stop token is neither recorded
    /// nor evaluated: the next section's rendering supplies it.
    fn is_stop(&self, id: u32) -> bool;

    /// Tokens `text` encodes to as plain text.
    fn count_tokens(&self, text: &str) -> usize;

    /// Text `id` contributes to the stream.
    fn translate(&self, tr: &mut Self::Translator, id: u32, utf8: &mut Utf8Stream) -> String;

    /// Applied to each step's logits before sampling (default: nothing).
    fn filter_logits(&self, _logits: &mut [f32], _greedy: bool) {}

    /// Checkpoint `top_k` cap (`0` = disabled), used by zero-copy sampling.
    fn top_k(&self) -> usize {
        0
    }

    /// Optional token id banned whenever a pass runs with [`ThinkMode::Off`]
    /// (both session-wide `--nothink` and closed-think recovery), for a family
    /// whose model still opens a reasoning block at effort 0 unless that
    /// control token is masked out.
    fn banned_when_nothink(&self) -> Option<u32> {
        None
    }

    /// Tokens per prefill forward when the session holds `keys` positions.
    fn prefill_chunk(&self, _keys: usize) -> usize {
        PREFILL_CHUNK
    }
}

/// The context opened when the caller asks for none (`ctx <= 0`): the model's
/// own `context_length` when its KV passes the half-of-memory refusal in
/// [`NativeEngine::open`]; otherwise the KV a third of `ram` can hold
/// ([`engine_api::NATIVE_KV_RAM_DIVISOR`]), in whole 1024-token steps,
/// never below [`engine_api::NATIVE_MIN_CTX`].
///
/// The cache is f32 and keeps every position, so the window is what decides
/// the memory: 688 KB a token on Gemma 4 12B, 115 KB on E4B, 100 KB on Flint
/// (whose cache is f16).
/// On a 128 GB machine E4B's 131K and Flint's 262K open whole, while the
/// 12B's 131K (90 GB) would be refused, so it gets the third instead, which
/// leaves the weights and the rest of the system room. `ram` of 0 or
/// `usize::MAX` (not measurable) keeps the old 32K.
#[must_use]
pub(crate) fn default_ctx(ram: usize, context_length: usize, kv_bytes_per_token: usize) -> usize {
    let fallback = DEFAULT_CTX.min(context_length);
    if ram == 0 || ram == usize::MAX || kv_bytes_per_token == 0 {
        return fallback;
    }
    if context_length.saturating_mul(kv_bytes_per_token) <= ram / 2 {
        return context_length;
    }
    let fits = ram / engine_api::NATIVE_KV_RAM_DIVISOR / kv_bytes_per_token;
    (fits / 1024 * 1024)
        .max(engine_api::NATIVE_MIN_CTX)
        .min(context_length)
}

/// The engine: one model, one live session, and the token transcript that
/// describes what the session's KV was built from.
#[derive(Debug)]
pub struct NativeEngine<F: NativeFamily> {
    /// The family's tokenizer, template and stream rules.
    pub family: F,
    pub model: Arc<F::Model>,
    pub session: F::Session,
    pub transcript: TokenTranscript,
    /// The template kind of each span, parallel to `transcript.spans()`.
    pub kinds: Vec<Kind>,
    pub(crate) think: ThinkMode,
    pub(crate) trusted_len: usize,
    /// `"metal"` or `"cpu"`: where the model runs.
    pub(crate) device_name: &'static str,
    /// Set by `warm_reset` until the walk's first append or sync: the window
    /// in which `kvtier` restores a tier checkpoint. A restore there keeps the
    /// warm buffer, because the walk goes on to append every tier again —
    /// restored ones included — and taking the checkpoint's own transcript
    /// would hold those tiers twice.
    pub(crate) warm_pending: bool,
    /// Logits from the last prefill-only (`n_predict == 0`) pass, keyed by the
    /// exact session token length. Lets the immediately-following generation
    /// pass (e.g. memory pass `prefill_memory_prompt` -> `run_memory_round_with`)
    /// reuse the logits without truncating 1 token and replaying KV!
    pub(crate) prefill_logits: Option<(usize, Vec<f32>)>,
    /// The fan-out whose slots outlive one [`Engine::generate_batch`] call
    /// ([`NativeSession::slots_persist`]): what the next round must extend to
    /// reuse them. `None` when no slots are live.
    pub(crate) fanout: Option<FanoutTrack>,
    /// The decode state of a fan-out driven step by step
    /// ([`Engine::fanout_begin`]), between its begin and its end.
    pub(crate) run: RunCell,
    /// Images attached to the current transcript via [`Engine::set_pending_images`],
    /// keyed by the exact section string `"[user]\n{text}\n"`.
    pub(crate) pending_images: Vec<(String, engine_api::engine::VisionImage)>,
    /// Per-span visual embeddings, parallel to `kinds` / `transcript.spans()`.
    /// Each entry is `(offset_within_span, VisionEmbedding)`.
    pub(crate) span_images: Vec<Vec<(usize, engine_api::engine::VisionEmbedding)>>,
}

/// A live fan-out across `generate_batch` calls: the tokens the slots were
/// forked after, and per slot the tokens it holds past them (its prompt
/// suffix plus every generated token it was fed).
#[derive(Debug)]
pub(crate) struct FanoutTrack {
    prefix: Vec<u32>,
    held: Vec<Vec<u32>>,
}

/// The decode state of one fan-out: per slot, the token to emit next, its
/// text so far and how many tokens it generated in its current pass.
/// [`Engine::generate_batch`] runs it to the end in one call; the
/// step-driven API ([`Engine::fanout_begin`]) keeps it in
/// [`NativeEngine::run`] between calls, so a slot that finished can be given
/// its next prompt while the others keep decoding.
pub(crate) struct FanoutRun<T> {
    opts: GenerationOptions,
    /// The text a reply opens with when thinking is closed up front.
    opening: String,
    cur_toks: Vec<u32>,
    texts: Vec<String>,
    trs: Vec<T>,
    utf8s: Vec<Utf8Stream>,
    generated: Vec<usize>,
    max_tokens: Vec<usize>,
    done: Vec<bool>,
    /// Finished and already handed back by [`Engine::fanout_step`].
    reported: Vec<bool>,
    /// A token a speculative step already fed, for slot `s`, and the one
    /// after it: emitted next without another step.
    prefed: Vec<Option<u32>>,
    slot_start: Vec<std::time::Instant>,
    start: std::time::Instant,
    /// Decode time and tokens by how many slots stepped together (`0`: a
    /// lone slot's speculative steps), for the KV debug log.
    by_width: std::collections::BTreeMap<usize, (usize, f64)>,
    tokens: usize,
    interrupted: bool,
}

/// [`NativeEngine::run`]'s holder. Type-erased so the engine's derived
/// `Debug` does not ask the family's translator for one; only
/// `FanoutRun<F::Translator>` is ever stored.
#[derive(Default)]
pub(crate) struct RunCell(Option<Box<dyn std::any::Any + Send>>);

impl std::fmt::Debug for RunCell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.is_some() {
            "RunCell(running)"
        } else {
            "RunCell(idle)"
        })
    }
}

impl RunCell {
    fn take<T: 'static>(&mut self) -> Option<FanoutRun<T>> {
        self.0
            .take()
            .and_then(|b| b.downcast::<FanoutRun<T>>().ok())
            .map(|b| *b)
    }

    fn put<T: Send + 'static>(&mut self, run: FanoutRun<T>) {
        self.0 = Some(Box::new(run));
    }

    fn clear(&mut self) {
        self.0 = None;
    }
}

impl<T> std::fmt::Debug for FanoutRun<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FanoutRun")
            .field("generated", &self.generated)
            .field("done", &self.done)
            .field("interrupted", &self.interrupted)
            .finish_non_exhaustive()
    }
}

impl<T> FanoutRun<T> {
    fn all_done(&self) -> bool {
        self.done.iter().all(|&d| d)
    }

    /// Slot `s`'s reply and stats, taking its text.
    fn take_result(&mut self, s: usize) -> (String, GenerationStats) {
        let secs = self.slot_start[s].elapsed().as_secs_f64();
        let generated = count(self.generated[s]);
        let stats = GenerationStats {
            generated,
            tps: if secs > 0.0 {
                f64::from(generated) / secs
            } else {
                0.0
            },
            interrupted: self.interrupted && !self.done[s],
            ..GenerationStats::default()
        };
        (std::mem::take(&mut self.texts[s]), stats)
    }
}

/// What opening a fan-out came to.
enum Opened<T> {
    /// Not here (no batching, slots that would not fit): the caller goes
    /// serial.
    Declined,
    /// Over before decoding: every slot's result, failed or interrupted.
    Done(Vec<Result<(String, GenerationStats), EngineError>>),
    Run(Box<FanoutRun<T>>),
}

/// The span role a template kind is recorded under.
fn role_of(kind: Kind) -> SpanRole {
    match kind {
        Kind::System => SpanRole::System,
        Kind::User | Kind::ToolResult => SpanRole::User,
        Kind::Assistant => SpanRole::Assistant,
    }
}

/// The section tag `template::classify` reads for a span role.
fn tag_of(role: SpanRole) -> &'static str {
    match role {
        SpanRole::System => "system",
        SpanRole::User => "user",
        SpanRole::Assistant => "assistant",
    }
}

fn to_i32(ids: &[u32]) -> Vec<i32> {
    ids.iter()
        .map(|&t| i32::try_from(t).unwrap_or(i32::MAX))
        .collect()
}

#[must_use]
pub fn to_u32(ids: &[i32]) -> Vec<u32> {
    ids.iter().map(|&t| u32::try_from(t).unwrap_or(0)).collect()
}

fn count(n: usize) -> i32 {
    i32::try_from(n).unwrap_or(i32::MAX)
}

fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[must_use]
pub(crate) fn engine_error(e: gemma_engine::Error) -> EngineError {
    EngineError::new(e.0)
}

/// How the template renders: what [`Render::reconcile`] needs besides the
/// transcript it edits.
#[derive(Debug)]
pub(crate) struct Render<'a, F> {
    family: &'a F,
    think: bool,
    trusted_len: usize,
}

impl<'a, F: NativeFamily> Render<'a, F> {
    fn new(family: &'a F, think: ThinkMode, trusted_len: usize) -> Self {
        Self {
            family,
            think: !matches!(think, ThinkMode::Off),
            trusted_len,
        }
    }

    /// Renders one section after `kinds`' last span and appends it.
    fn push(
        &self,
        transcript: &mut TokenTranscript,
        kinds: &mut Vec<Kind>,
        role: &str,
        text: &str,
    ) {
        let prev = kinds.last().copied();
        let kind = template::classify(role, text, prev);
        let mut ids = Vec::new();
        if transcript.spans().is_empty()
            && let Some(bos) = self.family.bos()
        {
            ids.push(bos);
        }
        ids.extend(
            self.family
                .render(kind, text, prev, self.think, self.trusted_len),
        );
        transcript.push_span(role_of(kind), 0, text.to_owned(), &to_i32(&ids));
        kinds.push(kind);
    }

    /// Brings `transcript` in line with the rendered transcript `flat`: the
    /// leading spans whose (role, text) match keep their tokens, the rest are
    /// rendered from text.
    fn reconcile(&self, transcript: &mut TokenTranscript, kinds: &mut Vec<Kind>, flat: &str) {
        let sections = parse_sections(flat);
        let keys: Vec<SectionKey> = sections
            .iter()
            .filter_map(|(role, text)| {
                SpanRole::from_tag(role).map(|role| SectionKey {
                    role,
                    text: text.clone(),
                })
            })
            .collect();
        let keep = transcript.common_prefix(&keys);
        engine_api::engine::kv_debug(|| {
            format!(
                "{} reconcile: {} spans held, {} sections in, kept {keep}",
                F::LABEL,
                transcript.spans().len(),
                keys.len()
            )
        });
        transcript.truncate_spans(keep);
        kinds.truncate(keep);
        for (role, text) in sections.iter().skip(keep) {
            self.push(transcript, kinds, role, text);
        }
    }

    /// The tokens a generation after `kinds`' last span starts with.
    #[must_use]
    pub(crate) fn generation_prefix(&self, kinds: &[Kind]) -> Vec<u32> {
        self.family
            .generation_prefix(kinds.last().copied(), self.think)
    }
}

/// Bytes of RAM on this machine, or `usize::MAX` when it cannot be read (so
/// the KV check never refuses on a failed probe).
#[cfg(target_os = "macos")]
#[must_use]
pub fn physical_memory() -> usize {
    let mut bytes: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: the name is NUL-terminated, `bytes` and `len` are valid out
    // pointers sized for `hw.memsize`'s u64, and no new value is set.
    let rc = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut bytes).cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 {
        usize::try_from(bytes).unwrap_or(usize::MAX)
    } else {
        usize::MAX
    }
}

/// Bytes of RAM on this machine, or `usize::MAX` when it cannot be read.
#[cfg(not(target_os = "macos"))]
#[must_use]
pub fn physical_memory() -> usize {
    crate::sys::physical_memory()
        .and_then(|b| usize::try_from(b).ok())
        .unwrap_or(usize::MAX)
}

/// The devices to try, in order, for a `--metal`/`--cuda`/`--cpu` choice
/// (`None`: none given). An explicit choice is the only candidate, so a
/// missing device is an error rather than a quiet fallback; with none, Metal
/// (macOS, when the family has the kernels), then CUDA (when built in and
/// the family has the kernels), then the CPU.
///
/// # Errors
/// `--cuda` or `--metal` for a family without that backend's kernels.
fn device_order(
    backend: Option<Backend>,
    label: &str,
    supports_cuda: bool,
    supports_metal: bool,
) -> Result<Vec<Backend>, String> {
    Ok(match backend {
        Some(Backend::Cuda) if !supports_cuda => {
            return Err(if supports_metal {
                format!("{label} has no CUDA kernels yet; run it with --cpu (or --metal on macOS)")
            } else {
                format!("{label} has no CUDA kernels yet; run it with --cpu")
            });
        }
        Some(Backend::Metal) if !supports_metal => {
            return Err(format!(
                "{label} has no Metal kernels yet; run it with --cpu"
            ));
        }
        Some(b) => vec![b],
        None => {
            let mut order = Vec::new();
            if cfg!(target_os = "macos") && supports_metal {
                order.push(Backend::Metal);
            }
            if cfg!(feature = "cuda") && supports_cuda {
                order.push(Backend::Cuda);
            }
            order.push(Backend::Cpu);
            order
        }
    })
}

/// Opens one device. candle defines `new_metal`/`new_cuda` in every build and
/// fails them when the backend is not compiled in, so this needs no cfg.
fn open_device(backend: Backend) -> Result<(Device, &'static str), String> {
    match backend {
        Backend::Cpu => Ok((Device::Cpu, "cpu")),
        Backend::Metal => Device::new_metal(0)
            .map(|d| (d, "metal"))
            .map_err(|e| format!("no Metal device: {e}")),
        Backend::Cuda => Device::new_cuda(0).map(|d| (d, "cuda")).map_err(|e| {
            if cfg!(feature = "cuda") {
                format!("no CUDA device: {e}")
            } else {
                "this build has no CUDA support; rebuild with --features cuda".to_string()
            }
        }),
    }
}

/// The first device of [`device_order`] that opens.
fn pick_device<F: NativeFamily>(
    backend: Option<Backend>,
) -> Result<(Device, &'static str), EngineError> {
    let order = device_order(backend, F::LABEL, F::SUPPORTS_CUDA, F::SUPPORTS_METAL)
        .map_err(EngineError::new)?;
    let mut last = String::new();
    for b in order {
        match open_device(b) {
            Ok(found) => return Ok(found),
            Err(e) => last = e,
        }
    }
    Err(EngineError::new(last))
}

impl<F: NativeFamily> NativeEngine<F> {
    /// Opens the family's GGUF at `path` on the device `backend` names, or
    /// the best one this machine has ([`device_order`]), with a `ctx`-token
    /// context, clamped to the model's; a `ctx` of zero or less means
    /// `default_ctx`: sized from the RAM.
    ///
    /// # Errors
    /// When the requested device is missing, the file does not load as this
    /// family's model, or the KV for `ctx` tokens would take more than half
    /// the machine's memory.
    pub fn open(path: &Path, ctx: i32, backend: Option<Backend>) -> Result<Self, EngineError> {
        Self::open_with(path, ctx, backend, F::open)
    }

    /// Like [`Self::open`], but uses `open_fn` to open the family model (e.g.
    /// passing directional-steering options for Qwen4).
    ///
    /// # Errors
    /// As [`Self::open`].
    pub(crate) fn open_with<O>(
        path: &Path,
        ctx: i32,
        backend: Option<Backend>,
        open_fn: O,
    ) -> Result<Self, EngineError>
    where
        O: FnOnce(&Path, &Device, usize) -> Result<(Arc<F::Model>, F), EngineError>,
    {
        let (device, name) = pick_device::<F>(backend)?;
        Self::open_on_with(path, ctx, &device, name, open_fn)
    }

    /// [`NativeEngine::open`] forced onto the CPU, for tests.
    ///
    /// # Errors
    /// As [`NativeEngine::open`].
    #[cfg(any(test, feature = "test-support"))]
    pub fn open_on_cpu(path: &Path, ctx: i32) -> Result<Self, EngineError> {
        Self::open_on_with(path, ctx, &Device::Cpu, "cpu", F::open)
    }

    fn open_on_with<O>(
        path: &Path,
        ctx: i32,
        device: &Device,
        device_name: &'static str,
        open_fn: O,
    ) -> Result<Self, EngineError>
    where
        O: FnOnce(&Path, &Device, usize) -> Result<(Arc<F::Model>, F), EngineError>,
    {
        let cap = if let Some(c) = usize::try_from(ctx).ok().filter(|&c| c > 0) {
            c
        } else {
            let (context_length, kv_bytes_per_token) = F::probe(path)?;
            default_ctx(physical_memory(), context_length, kv_bytes_per_token)
        };
        // Rotary tables are built for the capped context only, which also
        // makes `context_length()` the clamped context.
        let (model, family) = open_fn(path, device, cap)?;
        let device_name = F::device_label(&model).unwrap_or(device_name);
        let ctx = F::context_length(&model);
        let need = F::kv_bytes_per_token(&model).saturating_mul(ctx);
        if need > physical_memory() / 2 {
            return Err(EngineError::new(format!(
                "a {ctx}-token context needs {} GB of KV; lower it with --ctx",
                need.div_ceil(1 << 30)
            )));
        }
        let session = F::session(&model, ctx)?;
        Ok(Self {
            family,
            model,
            session,
            transcript: TokenTranscript::new(),
            kinds: Vec::new(),
            think: ThinkMode::default(),
            trusted_len: 0,
            device_name,
            warm_pending: false,
            prefill_logits: None,
            fanout: None,
            run: RunCell::default(),
            pending_images: Vec::new(),
            span_images: Vec::new(),
        })
    }

    /// Prefills `suffix[from..]` into slot `slot` as up to two spans split at
    /// `body` (where the generation prefix starts), so the slot keeps a
    /// rollback mark at the end of the body; returns the first token.
    ///
    /// # Errors
    /// A failed slot prefill.
    fn prefill_slot_spans(
        &mut self,
        slot: usize,
        suffix: &[u32],
        from: usize,
        body: usize,
    ) -> Result<u32, EngineError> {
        if from < body && body < suffix.len() {
            self.session.prefill_slot(slot, &suffix[from..body])?;
            self.session.prefill_slot(slot, &suffix[body..])
        } else {
            self.session.prefill_slot(slot, &suffix[from..])
        }
    }

    /// Drops any live fan-out slots: they hold copies of the session's state,
    /// so anything that moves the session on its own ends the fan-out.
    fn end_fanout(&mut self) {
        self.run.clear();
        if self.fanout.take().is_some() {
            self.session.drop_slots();
        }
    }

    /// `flat` as a fan-out slot prefills it: the rendered turns, then the
    /// generation prefix (and a closed think, when thinking is off up
    /// front). Also returns where the body ends and that prefix starts.
    fn render_fanout_prompt(
        &self,
        flat: &str,
        closed: Option<&(String, Vec<u32>)>,
    ) -> (Vec<u32>, usize) {
        let mut tx = TokenTranscript::new();
        let mut kinds = Vec::new();
        Render::new(&self.family, self.think, self.trusted_len)
            .reconcile(&mut tx, &mut kinds, flat);
        let prefix =
            Render::new(&self.family, self.think, self.trusted_len).generation_prefix(&kinds);
        let mut full = to_u32(tx.tokens());
        let body = full.len();
        full.extend_from_slice(&prefix);
        if let Some((_, ids)) = closed {
            full.extend_from_slice(ids);
        }
        (full, body)
    }

    /// Forks (or resumes) the slots for `prompts` and prefills them, ready
    /// to decode.
    #[expect(clippy::too_many_lines, reason = "the fork's steps in order")]
    fn fanout_open(
        &mut self,
        prompts: &[&str],
        opts: &GenerationOptions,
        interrupt: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(usize, EngineEvent),
    ) -> Opened<F::Translator> {
        if !self.session.supports_batch_fanout() || prompts.is_empty() {
            return Opened::Declined;
        }
        self.warm_pending = false;
        // A fan-out decodes user-turn text, as `generate` does: release any
        // `--dir-steering-from user` hold before the slots copy the scale.
        self.session.hold_steering(false);
        self.prefill_logits = None;

        let closed = self.closed_think_for(opts);
        let mut full_prompts: Vec<Vec<u32>> = Vec::with_capacity(prompts.len());
        // Where each prompt's generation prefix starts: a slot prefills the
        // body and the prefix as two spans, so it can roll back to the end of
        // the body when the next round renders this turn without the prefix.
        let mut bodies: Vec<usize> = Vec::with_capacity(prompts.len());
        for &flat in prompts {
            let (full, body) = self.render_fanout_prompt(flat, closed.as_ref());
            bodies.push(body);
            full_prompts.push(full);
        }

        let n = full_prompts.len();
        let min_len = full_prompts.iter().map(Vec::len).min().unwrap_or(0);
        if min_len == 0 {
            return Opened::Done(
                (0..n)
                    .map(|_| Err(EngineError::new("empty prompt in generate_batch")))
                    .collect(),
            );
        }
        let max_len = full_prompts.iter().map(Vec::len).max().unwrap_or(0);
        if let Err(e) = self.check_fits(max_len) {
            self.end_fanout();
            let msg = e.to_string();
            return Opened::Done((0..n).map(|_| Err(EngineError::new(msg.clone()))).collect());
        }
        let interrupted_all = || {
            (0..n)
                .map(|_| {
                    Ok((
                        String::new(),
                        GenerationStats {
                            interrupted: true,
                            ..GenerationStats::default()
                        },
                    ))
                })
                .collect()
        };
        let failed_all = |e: &EngineError| {
            let msg = e.to_string();
            (0..n).map(|_| Err(EngineError::new(msg.clone()))).collect()
        };

        let persist = self.session.slots_persist();
        let mut cur_toks = vec![0u32; n];
        let resumed = if persist && !interrupt() {
            match self.resume_fanout(&full_prompts, &bodies, &mut cur_toks) {
                Ok(r) => r,
                Err(e) => {
                    kv_debug(|| format!("{} fanout resume failed: {e}", F::LABEL));
                    self.end_fanout();
                    None
                }
            }
        } else {
            None
        };
        let common = if let Some(p) = resumed {
            p
        } else {
            self.end_fanout();
            let mut common = min_len.saturating_sub(1);
            for ids in &full_prompts[1..] {
                common = common.min(common_prefix(&full_prompts[0], ids));
            }
            // A lone prompt shares nothing with another: fork where the
            // session already agrees with it rather than prefilling the
            // prompt into the session itself.
            if n == 1 {
                common = common.min(common_prefix(self.session.tokens(), &full_prompts[0]));
            }

            // Sync the parent session's KV to the shared prefix [0..common)
            let shared = &full_prompts[0][..common];
            let held = self.session.tokens().len();
            let reused = common_prefix(self.session.tokens(), shared);
            let kept = self.session.truncate(reused);
            kv_debug(|| {
                format!(
                    "{} fanout fork {n} at {common}: session held {held}, reused {reused}, kept {kept}",
                    F::LABEL
                )
            });
            if kept < common {
                let mut pref_cb = |ev| on_event(0, ev);
                match self.prefill(kept, &shared[kept..], interrupt, &mut pref_cb) {
                    Ok(Some(_)) => {}
                    Ok(None) => return Opened::Done(interrupted_all()),
                    Err(e) => return Opened::Done(failed_all(&e)),
                }
            }

            let max_suf_len = full_prompts
                .iter()
                .map(|v| v.len() - common)
                .max()
                .unwrap_or(1);
            // Refused, not failed: `None` sends the block back to serial
            // sub-agents, which share the one live session.
            let need = fanout_bytes(
                n,
                common,
                max_suf_len,
                F::kv_bytes_per_token(&self.model),
                self.session.slot_overhead_bytes(),
            );
            let budget = physical_memory() / FANOUT_RAM_DIVISOR;
            if need > budget {
                kv_debug(|| {
                    format!(
                        "{} fanout of {n} at depth {common} needs {need} bytes, over {budget}: serial",
                        F::LABEL
                    )
                });
                return Opened::Declined;
            }
            let suffix_cap = if persist {
                // Slots that persist hold every later round too: give them the
                // whole window (their caches commit only as written).
                self.session
                    .ctx()
                    .saturating_sub(common)
                    .max(max_suf_len + 16)
            } else {
                let (max_tokens_i32, _) = engine_api::engine::pass_budget(
                    opts.n_predict.min(4096),
                    count(self.session.ctx()) - count(common + max_suf_len),
                    opts.ctx_reserve,
                );
                let max_tokens = usize::try_from(max_tokens_i32.max(0)).unwrap_or(0);
                (max_suf_len + max_tokens + 16).max(256)
            };

            if let Err(e) = self.session.fork_slots(n, suffix_cap) {
                kv_debug(|| format!("{} fanout fork of {n} failed: {e}: serial", F::LABEL));
                self.session.drop_slots();
                return Opened::Declined;
            }
            for s in 0..n {
                if interrupt() {
                    self.session.drop_slots();
                    return Opened::Done(interrupted_all());
                }
                let body = bodies[s].saturating_sub(common);
                match self.prefill_slot_spans(s, &full_prompts[s][common..], 0, body) {
                    Ok(t) => cur_toks[s] = t,
                    Err(e) => {
                        self.session.drop_slots();
                        return Opened::Done(failed_all(&e));
                    }
                }
            }
            if persist {
                self.fanout = Some(FanoutTrack {
                    prefix: full_prompts[0][..common].to_vec(),
                    held: full_prompts.iter().map(|f| f[common..].to_vec()).collect(),
                });
            }
            common
        };

        let max_suf_len = full_prompts
            .iter()
            .map(|v| v.len() - common)
            .max()
            .unwrap_or(1);
        let (max_tokens_i32, _) = engine_api::engine::pass_budget(
            opts.n_predict.min(4096),
            count(self.session.ctx()) - count(common + max_suf_len),
            opts.ctx_reserve,
        );
        let max_tokens = usize::try_from(max_tokens_i32.max(0)).unwrap_or(0);

        let n = full_prompts.len();
        let opening = closed.as_ref().map_or("", |(s, _)| s.as_str()).to_owned();
        let now = std::time::Instant::now();
        Opened::Run(Box::new(FanoutRun {
            opts: opts.clone(),
            texts: (0..n).map(|_| opening.clone()).collect(),
            opening,
            cur_toks,
            trs: (0..n).map(|_| self.family.translator_for(opts)).collect(),
            utf8s: (0..n).map(|_| Utf8Stream::default()).collect(),
            generated: vec![0; n],
            max_tokens: vec![max_tokens; n],
            done: vec![max_tokens == 0; n],
            reported: vec![false; n],
            prefed: vec![None; n],
            slot_start: vec![now; n],
            start: now,
            by_width: std::collections::BTreeMap::new(),
            tokens: 0,
            interrupted: false,
        }))
    }

    /// One step of a fan-out: emits each live slot's current token, retires
    /// the slots that stop or reach their budget, and feeds the rest, in one
    /// batched pass or, for a lone slot, one speculative step.
    ///
    /// # Errors
    /// A failed step; the slots and any persisted fan-out are dropped.
    fn fanout_advance(
        &mut self,
        run: &mut FanoutRun<F::Translator>,
        on_event: &mut dyn FnMut(usize, EngineEvent),
    ) -> Result<(), EngineError> {
        let n = run.done.len();
        let mut active: Vec<(usize, u32)> = Vec::with_capacity(n);
        for s in 0..n {
            if run.done[s] {
                continue;
            }
            let t = run.cur_toks[s];
            if self.family.is_stop(t) {
                run.done[s] = true;
                continue;
            }
            let piece = self.family.translate(&mut run.trs[s], t, &mut run.utf8s[s]);
            if !piece.is_empty() {
                run.texts[s].push_str(&piece);
            }
            // Every generated token with its slot index, so LiveStatus tracks
            // aggregate batched tok/s and debugmirror streams live per slot.
            on_event(s, EngineEvent::Text(piece));
            run.generated[s] += 1;
            run.tokens += 1;
            if run.generated[s] >= run.max_tokens[s] {
                run.done[s] = true;
            } else if let Some(next) = run.prefed[s].take() {
                run.cur_toks[s] = next;
            } else {
                active.push((s, t));
            }
        }
        if active.is_empty() {
            return Ok(());
        }
        // The last slot decoding alone speculates, as a lone generation
        // would, instead of a one-row batched step.
        if active.len() == 1 && run.opts.mtp {
            let (s, t) = active[0];
            let step = std::time::Instant::now();
            match self.session.slot_spec_step(s, t) {
                Ok(Some(out)) if !out.is_empty() => {
                    let entry = run.by_width.entry(0).or_insert((0, 0.0));
                    entry.0 += out.len();
                    entry.1 += step.elapsed().as_secs_f64();
                    if let Some(track) = &mut self.fanout {
                        track.held[s].push(t);
                        if out.len() == 2 {
                            track.held[s].push(out[0]);
                        }
                    }
                    run.cur_toks[s] = out[0];
                    run.prefed[s] = out.get(1).copied();
                    return Ok(());
                }
                Ok(_) => {}
                Err(e) => {
                    self.end_fanout();
                    self.session.drop_slots();
                    return Err(e);
                }
            }
        }
        let step = std::time::Instant::now();
        let stepped = self.session.step_batch(&active);
        let entry = run.by_width.entry(active.len()).or_insert((0, 0.0));
        entry.0 += active.len();
        entry.1 += step.elapsed().as_secs_f64();
        match stepped {
            Ok(preds) => {
                for (idx, &(s, t)) in active.iter().enumerate() {
                    run.cur_toks[s] = preds[idx];
                    if let Some(track) = &mut self.fanout {
                        track.held[s].push(t);
                    }
                }
                Ok(())
            }
            Err(e) => {
                self.end_fanout();
                self.session.drop_slots();
                Err(e)
            }
        }
    }

    /// Ends a fan-out's decoding: persistent slots stay for the next round
    /// unless it was interrupted, the rest go; logs the throughput and
    /// returns every slot's result.
    fn fanout_close(
        &mut self,
        mut run: FanoutRun<F::Translator>,
    ) -> Vec<Result<(String, GenerationStats), EngineError>> {
        if self.fanout.is_none() || run.interrupted {
            self.end_fanout();
            self.session.drop_slots();
        }
        let n = run.done.len();
        let elapsed = run.start.elapsed().as_secs_f64();
        kv_debug(|| {
            let widths: Vec<String> = run
                .by_width
                .iter()
                .rev()
                .map(|(w, (tok, secs))| {
                    let w = if *w == 0 {
                        "1x+mtp".to_owned()
                    } else {
                        format!("{w}x")
                    };
                    format!(
                        "{w}: {tok} tok {secs:.2}s {:.1} tok/s",
                        f64::from(u32::try_from(*tok).unwrap_or(u32::MAX)) / secs.max(1e-9)
                    )
                })
                .collect();
            format!(
                "{} fanout round: {n} slots, {} tok in {elapsed:.2}s = {:.1} tok/s; {}",
                F::LABEL,
                run.tokens,
                f64::from(u32::try_from(run.tokens).unwrap_or(u32::MAX)) / elapsed.max(1e-9),
                widths.join(", ")
            )
        });
        (0..n).map(|s| Ok(run.take_result(s))).collect()
    }

    /// Gives slot `slot` of `run` its next prompt: the slot is cut back to
    /// what it shares with `prompt` (or a mark it can roll back to), the
    /// rest is prefilled, and the slot decodes again from its first token.
    ///
    /// # Errors
    /// No persisted fan-out, a slot out of range, a prompt that no longer
    /// extends the fork prefix, or a failed prefill (the slot is then done).
    fn resume_run_slot(
        &mut self,
        run: &mut FanoutRun<F::Translator>,
        slot: usize,
        prompt: &str,
    ) -> Result<(), EngineError> {
        if slot >= run.done.len() || !run.done[slot] {
            return Err(EngineError::new(format!(
                "fan-out slot {slot} is not waiting for a prompt"
            )));
        }
        let closed = self.closed_think_for(&run.opts);
        let (full, body) = self.render_fanout_prompt(prompt, closed.as_ref());
        let Some(track) = &self.fanout else {
            return Err(EngineError::new("the fan-out's slots are gone"));
        };
        let p = track.prefix.len();
        if full.len() <= p || full[..p] != track.prefix[..] {
            return Err(EngineError::new(
                "the sub-agent's prompt no longer extends its fork",
            ));
        }
        let suffix = &full[p..];
        let shared = common_prefix(&track.held[slot], suffix);
        let kept = self
            .session
            .slot_truncate(slot, shared.min(suffix.len() - 1))?;
        kv_debug(|| {
            format!(
                "{} fanout slot {slot} resumes: holds {kept} of {}, prefills {}",
                F::LABEL,
                suffix.len(),
                suffix.len() - kept
            )
        });
        let first = self.prefill_slot_spans(slot, suffix, kept, body.saturating_sub(p))?;
        if let Some(track) = &mut self.fanout {
            track.held[slot] = suffix.to_vec();
        }
        let (max_tokens, _) = engine_api::engine::pass_budget(
            run.opts.n_predict.min(4096),
            count(self.session.ctx()) - count(full.len()),
            run.opts.ctx_reserve,
        );
        let max_tokens = usize::try_from(max_tokens.max(0)).unwrap_or(0);
        run.cur_toks[slot] = first;
        run.texts[slot].clone_from(&run.opening);
        run.trs[slot] = self.family.translator_for(&run.opts);
        run.utf8s[slot] = Utf8Stream::default();
        run.generated[slot] = 0;
        run.max_tokens[slot] = max_tokens;
        run.done[slot] = max_tokens == 0;
        run.reported[slot] = false;
        run.prefed[slot] = None;
        run.slot_start[slot] = std::time::Instant::now();
        Ok(())
    }

    /// Continues the live fan-out for `prompts` when every one still extends
    /// its fork prefix: each prompt takes the slot whose held tokens share
    /// the longest run with it, the slot is cut back to that run (or to what
    /// it can roll back to), and only the rest is prefilled. Fills `first`
    /// with each slot's first token and returns the prefix length, or
    /// `Ok(None)` when the prompts left the fan-out behind.
    ///
    /// # Errors
    /// A slot that cannot be cut back, forked again or prefilled; the caller
    /// then ends the fan-out.
    fn resume_fanout(
        &mut self,
        prompts: &[Vec<u32>],
        bodies: &[usize],
        first: &mut [u32],
    ) -> Result<Option<usize>, EngineError> {
        let Some(track) = &self.fanout else {
            return Ok(None);
        };
        let p = track.prefix.len();
        if prompts.len() > track.held.len()
            || !prompts
                .iter()
                .all(|f| f.len() > p && f[..p] == track.prefix[..])
        {
            return Ok(None);
        }
        let mut used = vec![false; track.held.len()];
        let mut order = Vec::with_capacity(prompts.len());
        let mut runs = Vec::with_capacity(prompts.len());
        for f in prompts {
            let suffix = &f[p..];
            let (j, run) = track
                .held
                .iter()
                .enumerate()
                .filter(|(j, _)| !used[*j])
                .map(|(j, h)| (j, common_prefix(h, suffix)))
                .max_by_key(|&(j, run)| (run, std::cmp::Reverse(j)))
                .expect("at least as many slots as prompts");
            used[j] = true;
            order.push(j);
            runs.push(run);
        }
        self.session.retain_slots(&order)?;
        let mut held = Vec::with_capacity(prompts.len());
        for (i, f) in prompts.iter().enumerate() {
            let suffix = &f[p..];
            // Keep one token back: its prefill yields the first logits.
            let kept = self
                .session
                .slot_truncate(i, runs[i].min(suffix.len() - 1))?;
            kv_debug(|| {
                format!(
                    "{} fanout slot {i}: holds {kept} of {}, prefills {}",
                    F::LABEL,
                    suffix.len(),
                    suffix.len() - kept
                )
            });
            first[i] = self.prefill_slot_spans(i, suffix, kept, bodies[i].saturating_sub(p))?;
            held.push(suffix.to_vec());
        }
        if let Some(track) = &mut self.fanout {
            track.held = held;
        }
        Ok(Some(p))
    }

    /// Bytes the KV cache takes at the full context this engine opened with:
    /// what the window actually costs in memory, for the startup line.
    #[must_use]
    pub fn kv_bytes_at_ctx(&self) -> usize {
        F::kv_bytes_per_token(&self.model).saturating_mul(self.session.ctx())
    }

    /// Where the model runs: `"metal"` or `"cpu"`.
    #[must_use]
    pub fn device_name(&self) -> &'static str {
        self.device_name
    }

    pub(crate) fn render(&self) -> Render<'_, F> {
        Render::new(&self.family, self.think, self.trusted_len)
    }

    /// Reconciles the token transcript with the rendered transcript `flat`.
    pub fn reconcile(&mut self, flat: &str) {
        if self.pending_images.is_empty() || !self.session.has_vision() {
            Render::new(&self.family, self.think, self.trusted_len).reconcile(
                &mut self.transcript,
                &mut self.kinds,
                flat,
            );
            self.span_images.resize_with(self.kinds.len(), Vec::new);
            return;
        }
        let sections = parse_sections(flat);
        let keys: Vec<SectionKey> = sections
            .iter()
            .filter_map(|(role, text)| {
                SpanRole::from_tag(role).map(|role| SectionKey {
                    role,
                    text: text.clone(),
                })
            })
            .collect();
        // Match pending images to each section in order.
        let mut per_section: Vec<Vec<engine_api::engine::VisionEmbedding>> =
            vec![Vec::new(); sections.len()];
        let mut used = vec![false; self.pending_images.len()];
        for (si, (role, text)) in sections.iter().enumerate() {
            if *role != "user" {
                continue;
            }
            let key = format!("[user]\n{text}\n");
            for (pi, (sec, img)) in self.pending_images.iter().enumerate() {
                if !used[pi] && sec == &key {
                    used[pi] = true;
                    per_section[si].push(img.embedding.clone());
                }
            }
        }
        let mut keep = self.transcript.common_prefix(&keys);
        // Also ensure kept spans carry the exact same image fingerprints.
        for (i, want) in per_section.iter().enumerate().take(keep) {
            let existing = self.span_images.get(i).map_or(&[][..], Vec::as_slice);
            let same =
                existing.len() == want.len() && existing.iter().zip(want).all(|((_, a), b)| a == b);
            if !same {
                keep = i;
                break;
            }
        }
        self.transcript.truncate_spans(keep);
        self.kinds.truncate(keep);
        self.span_images.truncate(keep);
        let render = Render::new(&self.family, self.think, self.trusted_len);
        for (si, (role, text)) in sections.iter().enumerate().skip(keep) {
            let imgs = &per_section[si];
            if imgs.is_empty() {
                render.push(&mut self.transcript, &mut self.kinds, role, text);
                self.span_images.push(Vec::new());
                continue;
            }
            let prev = self.kinds.last().copied();
            let kind = template::classify(role, text, prev);
            let counts: Vec<usize> = imgs.iter().map(|e| e.token_count as usize).collect();
            if let Some((rendered, offsets)) = self.family.render_with_images(
                kind,
                text,
                prev,
                render.think,
                render.trusted_len,
                &counts,
            ) {
                let mut ids = Vec::new();
                let mut bos_shift = 0usize;
                if self.kinds.is_empty()
                    && let Some(bos) = self.family.bos()
                {
                    ids.push(bos);
                    bos_shift = 1;
                }
                ids.extend(rendered);
                self.transcript
                    .push_span(role_of(kind), 0, text.to_owned(), &to_i32(&ids));
                self.kinds.push(kind);
                let entries = offsets
                    .into_iter()
                    .zip(imgs.iter().cloned())
                    .map(|(off, emb)| (off + bos_shift, emb))
                    .collect();
                self.span_images.push(entries);
            } else {
                render.push(&mut self.transcript, &mut self.kinds, role, text);
                self.span_images.push(Vec::new());
            }
        }
    }

    /// Drops every recorded token, for a change that alters the system turn.
    fn invalidate(&mut self) {
        self.session.truncate(0);
        self.transcript = TokenTranscript::new();
        self.kinds.clear();
        self.span_images.clear();
        self.warm_pending = false;
        self.prefill_logits = None;
    }

    /// Prefills `toks` after the session's first `base` tokens (the session
    /// already holds exactly those), reporting progress per chunk. Returns the
    /// last logits, or `None` when interrupted.
    fn prefill(
        &mut self,
        base: usize,
        toks: &[u32],
        interrupt: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(EngineEvent),
    ) -> Result<Option<Vec<f32>>, EngineError> {
        let total_abs = base + toks.len();
        on_event(EngineEvent::Prefill(PrefillProgress::primed(
            count(base),
            count(total_abs),
        )));
        let start = std::time::Instant::now();
        let mut total = count(total_abs);
        let mut last = None;

        // Collect any visual embedding ranges falling inside [base, total_abs).
        let mut vision_ranges: Vec<(usize, engine_api::engine::VisionEmbedding)> = Vec::new();
        if let Some(_ph) = self.family.vision_placeholder_token()
            && self.span_images.iter().any(|v| !v.is_empty())
        {
            let mut span_start = 0usize;
            for (si, span) in self.transcript.spans().iter().enumerate() {
                if let Some(imgs) = self.span_images.get(si) {
                    for (rel_off, emb) in imgs {
                        let abs = span_start + *rel_off;
                        let len = emb.token_count as usize;
                        if abs >= base && abs + len <= total_abs {
                            vision_ranges.push((abs, emb.clone()));
                        }
                    }
                }
                span_start += span.ntokens;
            }
            vision_ranges.sort_by_key(|(abs, _)| *abs);
        }

        if vision_ranges.is_empty() {
            let mut done = 0;
            while done < toks.len() {
                let n = self.family.prefill_chunk(base + done).max(1);
                let chunk = &toks[done..toks.len().min(done + n)];
                done += chunk.len();
                match self.session.prefill(chunk, interrupt)? {
                    Some(l) => last = Some(l),
                    None => return Ok(None),
                }
                on_event(EngineEvent::Prefill(PrefillProgress::from_absolute(
                    count(base),
                    count(self.session.tokens().len()),
                    &mut total,
                    start.elapsed().as_secs_f64(),
                )));
            }
            return Ok(last);
        }

        let placeholder_tok = self.family.vision_placeholder_token().unwrap_or(0);
        let mut cursor = 0usize;
        for (abs_start, emb) in vision_ranges {
            let rel_start = abs_start - base;
            // Prefill preceding text tokens in normal chunks.
            while cursor < rel_start {
                let n = self.family.prefill_chunk(base + cursor).max(1);
                let end = rel_start.min(cursor + n);
                let chunk = &toks[cursor..end];
                cursor = end;
                match self.session.prefill(chunk, interrupt)? {
                    Some(_) => {}
                    None => return Ok(None),
                }
                on_event(EngineEvent::Prefill(PrefillProgress::from_absolute(
                    count(base),
                    count(self.session.tokens().len()),
                    &mut total,
                    start.elapsed().as_secs_f64(),
                )));
            }
            // Prefill the visual embedding span.
            let vlen = emb.token_count as usize;
            match self
                .session
                .prefill_vision(&emb, placeholder_tok, interrupt)?
            {
                Some(l) => last = Some(l),
                None => return Ok(None),
            }
            cursor += vlen;
            on_event(EngineEvent::Prefill(PrefillProgress::from_absolute(
                count(base),
                count(self.session.tokens().len()),
                &mut total,
                start.elapsed().as_secs_f64(),
            )));
        }
        // Prefill any trailing text tokens after the last image.
        while cursor < toks.len() {
            let n = self.family.prefill_chunk(base + cursor).max(1);
            let end = toks.len().min(cursor + n);
            let chunk = &toks[cursor..end];
            cursor = end;
            match self.session.prefill(chunk, interrupt)? {
                Some(l) => last = Some(l),
                None => return Ok(None),
            }
            on_event(EngineEvent::Prefill(PrefillProgress::from_absolute(
                count(base),
                count(self.session.tokens().len()),
                &mut total,
                start.elapsed().as_secs_f64(),
            )));
        }
        Ok(last)
    }

    /// Fails before touching the session when `need` tokens cannot fit.
    fn check_fits(&self, need: usize) -> Result<(), EngineError> {
        if need > self.session.ctx() {
            return Err(EngineError::new(format!(
                "context full: {need} tokens > {}",
                self.session.ctx()
            )));
        }
        Ok(())
    }

    /// Records a sampled reply: the generation prefix it followed and its ids,
    /// as a new assistant span — or as more of the last one when that is
    /// already an assistant reply (a resumed `/btw` pass).
    /// The closed reasoning block a pass under `opts` opens with: only a
    /// recovery pass (`Off` while the session thinks) on a family that has
    /// one, so its reply is the answer.
    fn closed_think_for(&self, opts: &GenerationOptions) -> Option<(String, Vec<u32>)> {
        let recovery = matches!(opts.think_mode, ThinkMode::Off)
            && !matches!(self.think, ThinkMode::Off)
            && !opts.continue_reply;
        recovery.then(|| self.family.closed_think_reply()).flatten()
    }

    fn record_reply(&mut self, text: String, prefix: &[u32], reply: &[u32]) {
        if reply.is_empty() {
            return;
        }
        let mut ids = to_i32(prefix);
        ids.extend(to_i32(reply));
        if self.transcript.last_is_assistant() {
            self.transcript.extend_last_span(&text, &ids);
        } else {
            self.transcript
                .push_span(SpanRole::Assistant, 0, text, &ids);
            self.kinds.push(Kind::Assistant);
            self.span_images.push(Vec::new());
        }
    }
}

impl<F: NativeFamily> Engine for NativeEngine<F> {
    #[allow(clippy::too_many_lines)]
    fn generate(
        &mut self,
        prompt: Prompt<'_>,
        opts: &GenerationOptions,
        interrupt: &dyn Fn() -> bool,
        greedy: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(EngineEvent),
    ) -> Result<GenerationStats, EngineError> {
        self.end_fanout();
        if self.warm_pending {
            self.warm_sync(&mut |_| {})?;
        }
        self.session.hold_steering(false);
        let cached_logits = self.prefill_logits.take();
        self.reconcile(prompt.flat());
        let prefix = self.render().generation_prefix(&self.kinds);
        let closed = self.closed_think_for(opts);
        let mut full = to_u32(self.transcript.tokens());
        full.extend_from_slice(&prefix);
        if let Some((_, ids)) = &closed {
            full.extend_from_slice(ids);
        }
        self.check_fits(full.len())?;

        // Fast-path when a prefill-only pass (`n_predict == 0`, e.g.
        // `prefill_memory_prompt`) just evaluated this exact prompt: reuse its
        // cached logits directly without truncating 1 token and replaying KV.
        let mut common = common_prefix(self.session.tokens(), &full);
        let live = self.session.tokens().len();
        let mut logits = if common == full.len()
            && live == full.len()
            && let Some((pos, cached)) = cached_logits
            && pos == full.len()
        {
            engine_api::engine::kv_debug(|| {
                format!(
                    "{} generate: prompt={} live={live} reused={common} (cached logits)",
                    F::LABEL,
                    full.len()
                )
            });
            cached
        } else {
            // The last prompt token is always evaluated: its logits pick the
            // first reply token.
            if common == full.len() {
                common = common.saturating_sub(1);
            }
            // Below a restored snapshot's sliding window the session empties.
            let common = self.session.truncate(common);
            engine_api::engine::kv_debug(|| {
                format!(
                    "{} generate: prompt={} live={live} reused={common}",
                    F::LABEL,
                    full.len()
                )
            });
            let Some(l) = self.prefill(common, &full[common..], interrupt, on_event)? else {
                return Ok(GenerationStats {
                    interrupted: true,
                    ctx_used: count(self.session.tokens().len()),
                    ..GenerationStats::default()
                });
            };
            l
        };

        if opts.n_predict == 0 {
            self.prefill_logits = Some((full.len(), logits));
            return Ok(GenerationStats {
                ctx_used: count(self.session.tokens().len()),
                ..GenerationStats::default()
            });
        }

        let mut sampler = Sampler::new(if opts.seed != 0 {
            opts.seed
        } else {
            0x2545_f491_4f6c_dd1d
        });
        let mut tr = self.family.translator_for(opts);
        let mut utf8 = Utf8Stream::default();
        // A closed reasoning block is the reply's opening: streamed, recorded.
        let (mut reply_text, mut reply) = closed.unwrap_or_default();
        if !reply_text.is_empty() {
            on_event(EngineEvent::Text(reply_text.clone()));
        }
        let mut interrupted = false;
        let mut generated: i32 = 0;
        let start = std::time::Instant::now();
        let mut steady_mark: Option<(std::time::Instant, i32)> = None;
        let (max_tokens, bound) = engine_api::engine::pass_budget(
            opts.n_predict,
            count(self.session.ctx()) - count(self.session.tokens().len()),
            opts.ctx_reserve,
        );
        let mut spec = engine_api::engine::SpecStats::default();
        let ban = matches!(opts.think_mode, ThinkMode::Off)
            .then(|| self.family.banned_when_nothink())
            .flatten();
        let mut forced_tok: Option<u32> = None;
        while generated < max_tokens {
            if steady_mark.is_none()
                && start.elapsed().as_secs_f64() >= engine_api::engine::STEADY_WARMUP_SECS
            {
                steady_mark = Some((std::time::Instant::now(), generated));
            }
            if interrupt() {
                interrupted = true;
                break;
            }
            let is_greedy = greedy() || opts.temperature == 0.0;
            let t = if let Some(ft) = forced_tok.take() {
                ft
            } else {
                if let Some(id) = ban
                    && let Some(slot) = logits.get_mut(id as usize)
                {
                    *slot = f32::NEG_INFINITY;
                }
                self.family.filter_logits(&mut logits, is_greedy);
                sampler.sample(&logits, opts.temperature, opts.top_p, opts.min_p, is_greedy)
            };
            if self.family.is_stop(t) {
                break;
            }
            let text = self.family.translate(&mut tr, t, &mut utf8);
            if !text.is_empty() {
                reply_text.push_str(&text);
            }
            on_event(EngineEvent::Text(text));
            reply.push(t);
            generated += 1;

            let rem = usize::try_from((max_tokens - generated).max(0)).unwrap_or(0);
            let exact_sampling =
                !is_greedy && std::env::var_os("PLANK_INKLING_EXACT_SAMPLING").is_some();
            if opts.mtp && !exact_sampling && rem > 0 && self.session.supports_spec() {
                let tk = self.family.top_k();
                let verify_topk_k = if !is_greedy && tk > 0 {
                    tk + usize::from(ban.is_some())
                } else {
                    0
                };
                if let Some((drafted, target_toks)) =
                    self.session.spec_verify_topk(t, rem, verify_topk_k)?
                {
                    let cur_k = drafted.len();
                    let mut n_match = 0usize;
                    let mut hit_stop = false;
                    let mut next_slot = cur_k;
                    for (j, &d_tok) in drafted.iter().enumerate() {
                        if generated >= max_tokens {
                            hit_stop = true;
                            break;
                        }
                        if interrupt() {
                            interrupted = true;
                            hit_stop = true;
                            break;
                        }
                        let target_t = target_toks[j];
                        if Some(target_t) == ban {
                            next_slot = j;
                            break;
                        }
                        if target_t == d_tok {
                            if self.family.is_stop(target_t) {
                                hit_stop = true;
                                break;
                            }
                            n_match += 1;
                            let text = self.family.translate(&mut tr, target_t, &mut utf8);
                            if !text.is_empty() {
                                reply_text.push_str(&text);
                            }
                            on_event(EngineEvent::Text(text));
                            reply.push(target_t);
                            generated += 1;
                        } else {
                            next_slot = j;
                            break;
                        }
                    }
                    // On non-greedy turns, or when the chosen token is banned
                    // under `--nothink`, read back the mismatch/bonus slot's
                    // logits before committing so sampling masks the banned id.
                    let bonus_banned = Some(target_toks[next_slot]) == ban;
                    let mut sampled_tok: Option<u32> = None;
                    let mut sampled_next: Option<Vec<f32>> = None;
                    if !hit_stop && (!is_greedy || bonus_banned) {
                        let tk = self.family.top_k();
                        let gpu_k = if is_greedy {
                            1 + usize::from(ban.is_some())
                        } else if tk > 0 {
                            tk + usize::from(ban.is_some())
                        } else {
                            0
                        };
                        if gpu_k > 0
                            && let Some(pairs) =
                                self.session.spec_verify_slot_topk(next_slot, gpu_k)?
                            && !pairs.is_empty()
                        {
                            sampled_tok = Some(sampler.sample_candidates(
                                &pairs,
                                tk,
                                ban,
                                opts.temperature,
                                opts.top_p,
                                opts.min_p,
                                is_greedy,
                            ));
                        }
                        if sampled_tok.is_none() {
                            sampled_tok =
                                self.session.spec_verify_slot_sample(next_slot, &mut |row| {
                                    sampler.sample_top_k(
                                        row,
                                        tk,
                                        ban,
                                        opts.temperature,
                                        opts.top_p,
                                        opts.min_p,
                                        is_greedy,
                                    )
                                });
                        }
                        if sampled_tok.is_none() {
                            sampled_next = self.session.spec_verify_slot_logits(next_slot);
                        }
                    }
                    self.session.spec_commit(n_match + 1)?;
                    spec.steps += 1;
                    spec.drafted += count(cur_k);
                    spec.committed += count(n_match + 1);
                    if hit_stop {
                        break;
                    }
                    if let Some(tok) = sampled_tok {
                        forced_tok = Some(tok);
                    } else if let Some(slot_logits) = sampled_next {
                        logits = slot_logits;
                    } else {
                        forced_tok = Some(target_toks[next_slot]);
                    }
                    continue;
                }
                if is_greedy
                    && let Some((drafted, mut verify_logits)) = self.session.spec_verify(t, rem)?
                {
                    let cur_k = drafted.len();
                    let mut n_match = 0usize;
                    let mut hit_stop = false;
                    for (j, &d_tok) in drafted.iter().enumerate() {
                        if generated >= max_tokens {
                            hit_stop = true;
                            break;
                        }
                        if interrupt() {
                            interrupted = true;
                            hit_stop = true;
                            break;
                        }
                        let is_g = greedy() || opts.temperature == 0.0;
                        if let Some(id) = ban
                            && let Some(slot) = verify_logits[j].get_mut(id as usize)
                        {
                            *slot = f32::NEG_INFINITY;
                        }
                        self.family.filter_logits(&mut verify_logits[j], is_g);
                        let target_t = sampler.sample(
                            &verify_logits[j],
                            opts.temperature,
                            opts.top_p,
                            opts.min_p,
                            is_g,
                        );
                        if target_t == d_tok {
                            if self.family.is_stop(target_t) {
                                hit_stop = true;
                                break;
                            }
                            n_match += 1;
                            let text = self.family.translate(&mut tr, target_t, &mut utf8);
                            if !text.is_empty() {
                                reply_text.push_str(&text);
                            }
                            on_event(EngineEvent::Text(text));
                            reply.push(target_t);
                            generated += 1;
                        } else {
                            forced_tok = Some(target_t);
                            break;
                        }
                    }
                    self.session.spec_commit(n_match + 1)?;
                    spec.steps += 1;
                    spec.drafted += count(cur_k);
                    spec.committed += count(n_match + 1);
                    if hit_stop {
                        break;
                    }
                    if forced_tok.is_none() {
                        logits = verify_logits.swap_remove(cur_k);
                    }
                    continue;
                }
            }
            if is_greedy
                && ban.is_none()
                && let Some(next_t) = self.session.step_greedy(t)?
            {
                forced_tok = Some(next_t);
                continue;
            }
            let tk = self.family.top_k();
            let gpu_k = if is_greedy {
                1 + usize::from(ban.is_some())
            } else if tk > 0 {
                tk + usize::from(ban.is_some())
            } else {
                0
            };
            if gpu_k > 0
                && let Some(pairs) = self.session.step_topk(t, gpu_k)?
                && !pairs.is_empty()
            {
                forced_tok = Some(sampler.sample_candidates(
                    &pairs,
                    tk,
                    ban,
                    opts.temperature,
                    opts.top_p,
                    opts.min_p,
                    is_greedy,
                ));
                continue;
            }
            if let Some(next_t) = self.session.step_sample(t, &mut |row| {
                sampler.sample_top_k(
                    row,
                    tk,
                    ban,
                    opts.temperature,
                    opts.top_p,
                    opts.min_p,
                    is_greedy,
                )
            })? {
                forced_tok = Some(next_t);
                continue;
            }
            logits = self.session.step(t)?;
        }
        let tail = utf8.flush();
        if !tail.is_empty() {
            reply_text.push_str(&tail);
            on_event(EngineEvent::Text(tail));
        }
        // A family's closing ids for a reply cut inside an open block
        // (none for Gemma and Flint): recorded, evaluated with the next prompt.
        reply.extend(self.family.reply_closing(&tr));
        self.record_reply(reply_text, &prefix, &reply);

        let secs = start.elapsed().as_secs_f64();
        let steady_tps = engine_api::engine::rate_since(steady_mark, generated);
        kv_debug(|| {
            format!(
                "{} decode: {generated} tok in {secs:.2}s = {:.1} tok/s, steady {steady_tps:.1}, mtp {}",
                F::LABEL,
                f64::from(generated) / secs.max(1e-9),
                opts.mtp
            )
        });
        Ok(GenerationStats {
            generated,
            tps: if secs > 0.0 {
                f64::from(generated) / secs
            } else {
                0.0
            },
            steady_tps,
            ctx_used: count(self.session.tokens().len()),
            interrupted,
            limit: engine_api::engine::pass_limit(generated, max_tokens, bound, interrupted),
            usage: None,
            spec,
            prefill_tokens: 0,
            prefill_secs: 0.0,
        })
    }

    fn emits_think_tags(&self) -> bool {
        true
    }

    fn spec_capable(&self) -> bool {
        self.session.supports_spec()
    }

    /// The candle KV truncates to the common prefix in `generate`, so fork
    /// snapshots and ladder rungs would only serialise the whole f32 cache
    /// (about 114 KB per token on Gemma E4B) for nothing. A family whose
    /// truncation is not free says no.
    fn kv_truncates_exactly(&self) -> bool {
        self.family.truncates_exactly()
    }

    /// Truncates the session to its common prefix with `transcript`, the
    /// truncation the next `generate` would make, so a snapshot taken before
    /// that turn does not record a sidechain's tail. A restored session keeps
    /// only `window + SNAPSHOT_SLACK` positions per sliding layer, so a tail
    /// longer than the slack would otherwise turn the resumed turn into a
    /// rebuild from zero. Left alone during a warm walk, which owns the
    /// transcript until `warm_sync`.
    fn sync_to_prefix(&mut self, transcript: &str) {
        if self.warm_pending {
            return;
        }
        self.prefill_logits = None;
        self.reconcile(transcript);
        let want = to_u32(self.transcript.tokens());
        let common = common_prefix(self.session.tokens(), &want);
        let kept = self.session.truncate(common);
        engine_api::engine::kv_debug(|| {
            format!(
                "{} sync_to_prefix: transcript={} common={common} kept={kept}",
                F::LABEL,
                want.len()
            )
        });
    }

    /// Reports the reusable prefix as the live end: `live == common`.
    ///
    /// The native KV truncates to any common prefix (Gemma and Flint by
    /// dropping rows, Inkling by a checkpoint restore and a short replay), so
    /// a prompt that diverges behind the live end keeps every token up to the
    /// divergence and prefills only the rest. That is never the rebuild-from-zero shape
    /// `KvReuse::rebuilds_from_zero` describes (the ds4 sync's), which the
    /// agent answers by restoring a ladder rung or fork snapshot and by
    /// skipping prompt suggestions. Reporting the real session length would
    /// buy both for nothing.
    ///
    /// The exception is a session restored from a snapshot, whose sliding
    /// layers hold only their window plus `SNAPSHOT_SLACK`: diverging so far
    /// behind its end that [`Session::reusable`] is 0 empties it, so the probe
    /// reports the real length, the rebuild shape. So does a prompt sharing no
    /// token at all, which keeps nothing on any session.
    fn kv_reuse_probe(&mut self, transcript: &str, _think: ThinkMode) -> Option<KvReuse> {
        let render = self.render();
        let mut tokens = self.transcript.clone();
        let mut kinds = self.kinds.clone();
        render.reconcile(&mut tokens, &mut kinds, transcript);
        let mut full = to_u32(tokens.tokens());
        full.extend(render.generation_prefix(&kinds));
        let common = common_prefix(self.session.tokens(), &full);
        let live = if common > 0 && self.session.reusable(common) == common {
            common
        } else {
            self.session.tokens().len()
        };
        Some(KvReuse {
            live: count(live),
            common: count(common),
        })
    }

    fn set_think_mode(&mut self, mode: ThinkMode) {
        if mode != self.think {
            self.family.think_changed(mode);
            self.think = mode;
            self.invalidate();
        }
    }

    fn set_trusted_system_prefix(&mut self, len: usize) {
        if len != self.trusted_len {
            self.trusted_len = len;
            self.invalidate();
        }
    }

    fn count_tokens(&self, text: &str) -> i32 {
        count(self.family.count_tokens(text))
    }

    fn get_kv(&mut self) -> Option<KVCache> {
        Some(KVCache::new(
            self.session.snapshot().ok()?,
            self.transcript.clone(),
        ))
    }

    /// Restores the session and, outside a warm walk, the transcript the
    /// checkpoint was captured with. Inside one (right after `warm_reset`) the
    /// warm buffer stays: the walk re-appends every tier, and `warm_sync`
    /// matches it against the restored session's own tokens.
    fn set_kv(&mut self, cache: &KVCache) -> Result<(), EngineError> {
        self.end_fanout();
        self.prefill_logits = None;
        self.session.restore(cache.kv())?;
        if self.warm_pending {
            return Ok(());
        }
        self.transcript = cache.transcript().clone();
        self.kinds.clear();
        self.span_images.clear();
        for span in self.transcript.spans() {
            let kind =
                template::classify(tag_of(span.role), &span.text, self.kinds.last().copied());
            self.kinds.push(kind);
            self.span_images.push(Vec::new());
        }
        Ok(())
    }

    fn can_release_gpu(&self) -> bool {
        true
    }

    fn supports_steering(&self) -> bool {
        self.session.supports_steering()
    }

    fn kv_variant(&self) -> String {
        self.session.kv_variant()
    }

    fn steering_ffn(&self) -> Option<f32> {
        self.session.steering_ffn()
    }

    fn set_steering_ffn(&mut self, scale: f32) -> Result<(), EngineError> {
        self.session.set_steering_ffn(scale)
    }

    fn set_steering_direction(
        &mut self,
        file: &std::path::Path,
        ffn: f32,
    ) -> Result<(), EngineError> {
        self.session.set_steering_direction(file, ffn)
    }

    fn supports_aside(&self) -> bool {
        true
    }

    fn generate_aside(
        &mut self,
        prompt: &str,
        opts: &GenerationOptions,
        interrupt: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(EngineEvent),
    ) -> Result<GenerationStats, EngineError> {
        let saved_len = self.session.tokens().len();
        let saved_transcript = self.transcript.clone();
        let saved_kinds = self.kinds.clone();
        // `fanout_open` renders each prompt from an empty transcript; probe the
        // same way so we snapshot whenever `fanout_open` would truncate below
        // `saved_len`.
        let mut probe_tr = TokenTranscript::new();
        let mut probe_kinds = Vec::new();
        Render::new(&self.family, self.think, self.trusted_len).reconcile(
            &mut probe_tr,
            &mut probe_kinds,
            prompt,
        );
        let probe_toks = probe_tr.tokens();
        let extends = probe_toks.len() >= saved_len
            && probe_toks[..saved_len]
                .iter()
                .zip(self.session.tokens())
                .all(|(&a, &b)| u32::try_from(a).ok() == Some(b));
        let snap = if extends { None } else { self.get_kv() };
        let result = self.generate(Prompt::Flat(prompt), opts, interrupt, &|| false, on_event);
        if let Some(kv) = snap {
            let _ = self.set_kv(&kv);
        } else {
            let _ = self.session.truncate(saved_len);
        }
        self.transcript = saved_transcript;
        self.kinds = saved_kinds;
        result
    }

    fn supports_forked_aside(&self) -> bool {
        self.session.supports_batch_fanout()
    }

    fn generate_aside_forked(
        &mut self,
        prompt: &str,
        opts: &GenerationOptions,
        interrupt: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(EngineEvent),
    ) -> Result<GenerationStats, EngineError> {
        if !self.session.supports_batch_fanout() {
            return Err(EngineError::unsupported());
        }
        let saved_len = self.session.tokens().len();
        let saved_transcript = self.transcript.clone();
        let saved_kinds = self.kinds.clone();
        // `fanout_open` renders each prompt from an empty transcript; probe the
        // same way so we snapshot whenever `fanout_open` would truncate below
        // `saved_len`.
        let mut probe_tr = TokenTranscript::new();
        let mut probe_kinds = Vec::new();
        Render::new(&self.family, self.think, self.trusted_len).reconcile(
            &mut probe_tr,
            &mut probe_kinds,
            prompt,
        );
        let probe_toks = probe_tr.tokens();
        let extends = probe_toks.len() >= saved_len
            && probe_toks[..saved_len]
                .iter()
                .zip(self.session.tokens())
                .all(|(&a, &b)| u32::try_from(a).ok() == Some(b));
        let snap = if extends { None } else { self.get_kv() };
        let mut run = match self.fanout_open(&[prompt], opts, interrupt, &mut |_, ev| {
            on_event(ev);
        }) {
            Opened::Declined => {
                if let Some(kv) = snap {
                    let _ = self.set_kv(&kv);
                }
                self.transcript = saved_transcript;
                self.kinds = saved_kinds;
                return Err(EngineError::unsupported());
            }
            Opened::Done(mut results) => {
                self.end_fanout();
                self.session.drop_slots();
                if let Some(kv) = snap {
                    let _ = self.set_kv(&kv);
                } else {
                    let _ = self.session.truncate(saved_len);
                }
                self.transcript = saved_transcript;
                self.kinds = saved_kinds;
                return results
                    .pop()
                    .unwrap_or_else(|| Err(EngineError::new("empty aside")))
                    .map(|(_, stats)| stats);
            }
            Opened::Run(run) => *run,
        };
        let mut step_err = None;
        while !run.all_done() {
            if interrupt() {
                run.interrupted = true;
                break;
            }
            if let Err(e) = self.fanout_advance(&mut run, &mut |_, ev| on_event(ev)) {
                step_err = Some(e);
                break;
            }
        }
        run.interrupted = true;
        let mut results = self.fanout_close(run);
        if let Some(kv) = snap {
            let _ = self.set_kv(&kv);
        } else {
            let _ = self.session.truncate(saved_len);
        }
        self.transcript = saved_transcript;
        self.kinds = saved_kinds;
        if let Some(e) = step_err {
            return Err(e);
        }
        results
            .pop()
            .unwrap_or_else(|| Err(EngineError::new("empty aside")))
            .map(|(_, stats)| stats)
    }

    fn supports_multiplexing(&self) -> bool {
        self.session.supports_batch_fanout()
    }

    #[allow(clippy::too_many_lines)]
    fn generate_multiplexed(
        &mut self,
        main_prompt: &str,
        aside_prompt: &str,
        opts: &GenerationOptions,
        interrupt: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(AsideStream, EngineEvent),
        on_stream_end: &mut dyn FnMut(AsideStream),
    ) -> Result<(GenerationStats, GenerationStats), EngineError> {
        if !self.session.supports_batch_fanout() {
            return Err(EngineError::unsupported());
        }
        let stream_of = |slot: usize| {
            if slot == 0 {
                AsideStream::Main
            } else {
                AsideStream::Aside
            }
        };
        let mut run = match self.fanout_open(
            &[main_prompt, aside_prompt],
            opts,
            interrupt,
            &mut |slot, ev| on_event(stream_of(slot), ev),
        ) {
            Opened::Declined => return Err(EngineError::unsupported()),
            Opened::Done(results) => {
                self.end_fanout();
                self.session.drop_slots();
                on_stream_end(AsideStream::Aside);
                on_stream_end(AsideStream::Main);
                let mut it = results.into_iter();
                let main = it
                    .next()
                    .unwrap_or_else(|| Err(EngineError::new("missing main result")))?
                    .1;
                let aside = it
                    .next()
                    .unwrap_or_else(|| Err(EngineError::new("missing aside result")))?
                    .1;
                return Ok((main, aside));
            }
            Opened::Run(run) => *run,
        };
        let mut main_ended = run.done[0];
        let mut aside_ended = run.done[1];
        if aside_ended {
            on_stream_end(AsideStream::Aside);
        }
        if main_ended {
            on_stream_end(AsideStream::Main);
        }
        while !run.all_done() {
            if interrupt() {
                run.interrupted = true;
                break;
            }
            if let Err(e) =
                self.fanout_advance(&mut run, &mut |slot, ev| on_event(stream_of(slot), ev))
            {
                if !aside_ended {
                    on_stream_end(AsideStream::Aside);
                }
                if !main_ended {
                    on_stream_end(AsideStream::Main);
                }
                return Err(e);
            }
            if !aside_ended && run.done[1] {
                aside_ended = true;
                on_stream_end(AsideStream::Aside);
            }
            if !main_ended && run.done[0] {
                main_ended = true;
                on_stream_end(AsideStream::Main);
            }
        }
        if !aside_ended {
            on_stream_end(AsideStream::Aside);
        }
        if !main_ended {
            on_stream_end(AsideStream::Main);
        }
        // Always drop the temporary 2-slot fork so the next normal pass starts
        // clean with no leftover fanout tracking, without clobbering
        // `run.interrupted` on completed streams.
        self.end_fanout();
        let mut results = self.fanout_close(run).into_iter();
        let main = results
            .next()
            .unwrap_or_else(|| Err(EngineError::new("missing main result")))?
            .1;
        let aside = results
            .next()
            .unwrap_or_else(|| Err(EngineError::new("missing aside result")))?
            .1;
        Ok((main, aside))
    }

    fn supports_batch_fanout(&self) -> bool {
        self.session.supports_batch_fanout()
    }

    #[allow(clippy::too_many_lines)]
    fn generate_batch(
        &mut self,
        prompts: &[&str],
        opts: &GenerationOptions,
        interrupt: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(usize, EngineEvent),
    ) -> Option<Vec<Result<(String, GenerationStats), EngineError>>> {
        let mut run = match self.fanout_open(prompts, opts, interrupt, on_event) {
            Opened::Declined => return None,
            Opened::Done(results) => return Some(results),
            Opened::Run(run) => *run,
        };
        while !run.all_done() {
            if interrupt() {
                run.interrupted = true;
                break;
            }
            if let Err(e) = self.fanout_advance(&mut run, on_event) {
                let msg = e.to_string();
                return Some(
                    (0..prompts.len())
                        .map(|_| Err(EngineError::new(msg.clone())))
                        .collect(),
                );
            }
        }
        Some(self.fanout_close(run))
    }

    fn fanout_begin(
        &mut self,
        prompts: &[&str],
        opts: &GenerationOptions,
        interrupt: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(usize, EngineEvent),
    ) -> Option<Result<(), EngineError>> {
        // A slot is given its next prompt in place, which needs slots that
        // can be cut back and extended.
        if !self.session.supports_batch_fanout() || !self.session.slots_persist() {
            return None;
        }
        match self.fanout_open(prompts, opts, interrupt, on_event) {
            Opened::Declined => None,
            Opened::Done(results) => Some(Err(results
                .into_iter()
                .find_map(Result::err)
                .unwrap_or_else(|| EngineError::new("interrupted")))),
            Opened::Run(run) => {
                self.run.put(*run);
                Some(Ok(()))
            }
        }
    }

    fn fanout_step(
        &mut self,
        interrupt: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(usize, EngineEvent),
    ) -> Result<Vec<engine_api::engine::FinishedSlot>, EngineError> {
        let Some(mut run) = self.run.take::<F::Translator>() else {
            return Err(EngineError::new("no fan-out is running"));
        };
        if interrupt() {
            run.interrupted = true;
            run.done.fill(true);
        } else if !run.all_done() {
            // On failure the slots are gone; so is the run.
            self.fanout_advance(&mut run, on_event)?;
        }
        let mut finished = Vec::new();
        for s in 0..run.done.len() {
            if run.done[s] && !run.reported[s] {
                run.reported[s] = true;
                finished.push((s, run.take_result(s)));
            }
        }
        self.run.put(run);
        Ok(finished)
    }

    fn fanout_resume(&mut self, slot: usize, prompt: &str) -> Result<(), EngineError> {
        let Some(mut run) = self.run.take::<F::Translator>() else {
            return Err(EngineError::new("no fan-out is running"));
        };
        let res = self.resume_run_slot(&mut run, slot, prompt);
        self.run.put(run);
        res
    }

    fn fanout_end(&mut self) {
        if let Some(run) = self.run.take::<F::Translator>() {
            let _ = self.fanout_close(run);
        }
    }

    /// Places the system turn in the transcript. Nothing is prefilled until
    /// [`Engine::warm_sync`], so a checkpoint restored in between is not paid
    /// for twice.
    fn warm_reset(&mut self, system: &str) -> Result<(), EngineError> {
        self.end_fanout();
        self.session.hold_steering(true);
        self.transcript = TokenTranscript::new();
        self.kinds.clear();
        self.span_images.clear();
        self.reconcile(&format!("[system]\n{system}\n"));
        self.warm_pending = true;
        Ok(())
    }

    fn warm_append(&mut self, text: Option<&str>) -> Result<(), EngineError> {
        self.warm_pending = false;
        if let Some(text) = text {
            // Trimmed as `parse_sections` trims, so the span matches the
            // section the next turn's transcript carries.
            Render::new(&self.family, self.think, self.trusted_len).push(
                &mut self.transcript,
                &mut self.kinds,
                "user",
                text.trim_end(),
            );
            self.span_images.push(Vec::new());
        }
        Ok(())
    }

    fn warm_sync(&mut self, on_event: &mut dyn FnMut(EngineEvent)) -> Result<bool, EngineError> {
        self.warm_pending = false;
        self.prefill_logits = None;
        let want = to_u32(self.transcript.tokens());
        self.check_fits(want.len())?;
        let common = common_prefix(self.session.tokens(), &want);
        let common = self.session.truncate(common);
        if common == want.len() {
            return Ok(false);
        }
        self.prefill(common, &want[common..], &|| false, on_event)?;
        Ok(true)
    }

    fn ctx_size(&self) -> i32 {
        count(self.session.ctx())
    }

    fn model_name(&self) -> String {
        self.family.model_name()
    }

    fn is_local(&self) -> bool {
        true
    }

    fn has_vision(&self) -> bool {
        self.session.has_vision()
    }

    fn vision_encode_file(
        &mut self,
        path: &str,
    ) -> Result<engine_api::engine::VisionEmbedding, EngineError> {
        self.session.vision_encode_file(path)
    }

    fn set_pending_images(&mut self, images: Vec<(String, engine_api::engine::VisionImage)>) {
        self.pending_images = images;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: usize = 1 << 30;

    /// With RAM to spare the default is the file's own window; with less,
    /// the KV a third of RAM holds.
    #[test]
    fn the_default_context_reaches_the_files_window() {
        assert_eq!(default_ctx(128 * GIB, 262_144, 100_352), 262_144);
        assert_eq!(default_ctx(16 * GIB, 262_144, 100_352), 56_320);
    }

    /// An explicit choice is the only candidate; with none, the GPU this
    /// build and family can use comes before the CPU.
    #[test]
    fn device_order_honours_an_explicit_backend_and_falls_back_otherwise() {
        assert_eq!(
            device_order(Some(Backend::Cpu), "gemma", true, true),
            Ok(vec![Backend::Cpu])
        );
        assert_eq!(
            device_order(Some(Backend::Cuda), "gemma", true, true),
            Ok(vec![Backend::Cuda])
        );
        let refused = device_order(Some(Backend::Cuda), "flint", false, true).unwrap_err();
        assert!(refused.contains("flint has no CUDA kernels"), "{refused}");

        let auto = device_order(None, "gemma", true, true).unwrap();
        assert_eq!(auto.last(), Some(&Backend::Cpu));
        assert_eq!(auto.contains(&Backend::Metal), cfg!(target_os = "macos"));
        assert_eq!(auto.contains(&Backend::Cuda), cfg!(feature = "cuda"));
        // A family without CUDA kernels never tries the CUDA device.
        let flint = device_order(None, "flint", false, true).unwrap();
        assert!(!flint.contains(&Backend::Cuda));
        assert!(refused.contains("--metal"), "{refused}");
    }

    /// A family without Metal kernels never tries the Metal device, and an
    /// explicit `--metal` (or `--cuda`) is refused naming only `--cpu`.
    #[test]
    fn device_order_skips_metal_for_a_family_without_its_kernels() {
        let auto = device_order(None, "nemo", false, false).unwrap();
        assert_eq!(auto, vec![Backend::Cpu]);
        let metal = device_order(Some(Backend::Metal), "nemo", false, false).unwrap_err();
        assert_eq!(metal, "nemo has no Metal kernels yet; run it with --cpu");
        let cuda = device_order(Some(Backend::Cuda), "nemo", false, false).unwrap_err();
        assert_eq!(cuda, "nemo has no CUDA kernels yet; run it with --cpu");
        assert_eq!(
            device_order(Some(Backend::Cpu), "nemo", false, false),
            Ok(vec![Backend::Cpu])
        );
        // with the kernels, `--metal` is the one candidate
        assert_eq!(
            device_order(Some(Backend::Metal), "gemma", true, true),
            Ok(vec![Backend::Metal])
        );
    }

    /// The CPU always opens; a backend this build lacks names the rebuild.
    #[test]
    fn open_device_reports_a_missing_backend() {
        assert_eq!(open_device(Backend::Cpu).map(|(_, n)| n), Ok("cpu"));
        if !cfg!(feature = "cuda") {
            let e = open_device(Backend::Cuda).map(|(_, n)| n).unwrap_err();
            assert!(e.contains("--features cuda"), "{e}");
        }
        if !cfg!(target_os = "macos") {
            let e = open_device(Backend::Metal).map(|(_, n)| n).unwrap_err();
            assert!(e.starts_with("no Metal device"), "{e}");
        }
    }

    /// A scripted [`NativeSession`] that is not gemma-engine's: byte tokens,
    /// logits one-hot on the next id of `script` (then the stop id 0), and a
    /// `floor` below which a truncation keeps nothing, as a restored sliding
    /// window does.
    #[derive(Debug, Default)]
    struct Fake {
        toks: Vec<u32>,
        floor: usize,
        script: std::collections::VecDeque<u32>,
        /// The length of every prefill call, in order.
        prefills: Vec<usize>,
        /// Fan-out support: off, on, or on with slots that persist.
        fanout: FakeFanout,
        /// Live fan-out slots, with the scripted reply each slot decodes.
        slots: Vec<FakeSlot>,
        /// Per slot, in fork order, the reply it decodes (then stop).
        slot_scripts: Vec<std::collections::VecDeque<u32>>,
        /// Every `fork_slots` call's slot count, and every slot prefill's
        /// `(slot, length)`, in order.
        forks: Vec<usize>,
        slot_prefills: Vec<(usize, usize)>,
        /// What one slot claims to cost beyond its KV copy.
        slot_overhead: usize,
        /// Lone slots take speculative steps that always accept the draft
        /// while the script has one; counted in `spec_steps`.
        slot_spec: bool,
        spec_steps: usize,
    }

    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    enum FakeFanout {
        #[default]
        Off,
        Batch,
        Persist,
    }

    /// One fan-out slot: the tokens it holds past the fork, where its last
    /// prefill ended (its rollback mark), and its remaining reply.
    #[derive(Debug, Default)]
    struct FakeSlot {
        held: Vec<u32>,
        marks: Vec<usize>,
        script: std::collections::VecDeque<u32>,
    }

    impl Fake {
        fn next_logits(&mut self) -> Vec<f32> {
            let mut l = vec![0.0; 128];
            l[self.script.pop_front().unwrap_or(0) as usize] = 1.0;
            l
        }
    }

    impl NativeSession for Fake {
        fn tokens(&self) -> &[u32] {
            &self.toks
        }
        fn ctx(&self) -> usize {
            256
        }
        fn reusable(&self, n: usize) -> usize {
            let n = n.min(self.toks.len());
            if n < self.floor && n < self.toks.len() {
                0
            } else {
                n
            }
        }
        fn truncate(&mut self, n: usize) -> usize {
            let keep = self.reusable(n);
            self.toks.truncate(keep);
            keep
        }
        fn prefill(
            &mut self,
            toks: &[u32],
            interrupt: &dyn Fn() -> bool,
        ) -> Result<Option<Vec<f32>>, EngineError> {
            if self.toks.len() + toks.len() > self.ctx() {
                return Err(EngineError::new("context full"));
            }
            if interrupt() {
                return Ok(None);
            }
            self.toks.extend_from_slice(toks);
            self.prefills.push(toks.len());
            Ok(Some(self.next_logits()))
        }
        fn step(&mut self, tok: u32) -> Result<Vec<f32>, EngineError> {
            self.toks.push(tok);
            Ok(self.next_logits())
        }
        fn snapshot(&self) -> Result<Vec<u8>, EngineError> {
            Ok(self.toks.iter().flat_map(|t| t.to_le_bytes()).collect())
        }
        fn restore(&mut self, bytes: &[u8]) -> Result<(), EngineError> {
            if !bytes.len().is_multiple_of(4) {
                return Err(EngineError::new("not a fake snapshot"));
            }
            self.toks = bytes
                .chunks(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok(())
        }
        fn supports_batch_fanout(&self) -> bool {
            self.fanout != FakeFanout::Off
        }
        fn fork_slots(&mut self, n: usize, _suffix_cap: usize) -> Result<(), EngineError> {
            self.forks.push(n);
            self.slots = (0..n)
                .map(|i| FakeSlot {
                    script: self.slot_scripts.get(i).cloned().unwrap_or_default(),
                    ..FakeSlot::default()
                })
                .collect();
            Ok(())
        }
        fn prefill_slot(&mut self, slot: usize, toks: &[u32]) -> Result<u32, EngineError> {
            self.slot_prefills.push((slot, toks.len()));
            let st = &mut self.slots[slot];
            st.held.extend_from_slice(toks);
            st.marks.push(st.held.len());
            if st.marks.len() > 2 {
                st.marks.remove(0);
            }
            // The reply's next token; feeding it (`step_batch`) consumes it.
            Ok(st.script.front().copied().unwrap_or(0))
        }
        fn slot_spec_step(
            &mut self,
            slot: usize,
            tok: u32,
        ) -> Result<Option<Vec<u32>>, EngineError> {
            if !self.slot_spec {
                return Ok(None);
            }
            self.spec_steps += 1;
            let st = &mut self.slots[slot];
            st.held.push(tok);
            st.script.pop_front();
            let draft = st.script.front().copied().unwrap_or(0);
            if st.script.len() < 2 {
                return Ok(Some(vec![draft]));
            }
            st.held.push(draft);
            st.script.pop_front();
            Ok(Some(vec![draft, st.script.front().copied().unwrap_or(0)]))
        }
        fn step_batch(&mut self, active: &[(usize, u32)]) -> Result<Vec<u32>, EngineError> {
            Ok(active
                .iter()
                .map(|&(s, t)| {
                    let st = &mut self.slots[s];
                    st.held.push(t);
                    st.script.pop_front();
                    st.script.front().copied().unwrap_or(0)
                })
                .collect())
        }
        fn drop_slots(&mut self) {
            self.slots.clear();
        }
        fn slots_persist(&self) -> bool {
            self.fanout == FakeFanout::Persist
        }
        fn slot_overhead_bytes(&self) -> usize {
            self.slot_overhead
        }
        fn slot_truncate(&mut self, slot: usize, n: usize) -> Result<usize, EngineError> {
            let st = &mut self.slots[slot];
            if st.held.len() <= n {
                return Ok(st.held.len());
            }
            st.marks.retain(|&m| m <= n);
            let keep = st.marks.last().copied().unwrap_or(0);
            st.held.truncate(keep);
            Ok(keep)
        }
        fn retain_slots(&mut self, order: &[usize]) -> Result<(), EngineError> {
            let mut old: Vec<Option<FakeSlot>> = std::mem::take(&mut self.slots)
                .into_iter()
                .map(Some)
                .collect();
            self.slots = order.iter().map(|&i| old[i].take().unwrap()).collect();
            Ok(())
        }
    }

    /// A family over [`Fake`] whose three hooks are set per test (`open`
    /// gives the defaults' behaviour); its generation prefix is the id 1.
    #[derive(Debug)]
    struct Fam {
        exact: bool,
        closing: Vec<u32>,
        told: Vec<ThinkMode>,
    }

    impl NativeFamily for Fam {
        type Model = ();
        type Session = Fake;
        type Translator = ();
        const LABEL: &'static str = "test";
        const SUPPORTS_CUDA: bool = false;
        fn open(_: &Path, _: &Device, _: usize) -> Result<(Arc<()>, Self), EngineError> {
            let fam = Self {
                exact: true,
                closing: Vec::new(),
                told: Vec::new(),
            };
            Ok((Arc::new(()), fam))
        }
        fn probe(_: &Path) -> Result<(usize, usize), EngineError> {
            Ok((256, 1))
        }
        fn kv_bytes_per_token((): &()) -> usize {
            1
        }
        fn context_length((): &()) -> usize {
            256
        }
        fn session(_: &Arc<()>, _: usize) -> Result<Fake, EngineError> {
            Ok(Fake::default())
        }
        fn truncates_exactly(&self) -> bool {
            self.exact
        }
        fn reply_closing(&self, (): &()) -> Vec<u32> {
            self.closing.clone()
        }
        fn think_changed(&mut self, mode: ThinkMode) {
            self.told.push(mode);
        }
        fn model_name(&self) -> String {
            String::new()
        }
        fn bos(&self) -> Option<u32> {
            None
        }
        fn render(&self, _: Kind, text: &str, _: Option<Kind>, _: bool, _: usize) -> Vec<u32> {
            text.bytes().map(u32::from).collect()
        }
        fn generation_prefix(&self, _: Option<Kind>, _: bool) -> Vec<u32> {
            vec![1]
        }
        fn is_stop(&self, id: u32) -> bool {
            id == 0
        }
        fn count_tokens(&self, text: &str) -> usize {
            text.len()
        }
        fn translate(&self, (): &mut (), id: u32, _: &mut Utf8Stream) -> String {
            char::from_u32(id).map(String::from).unwrap_or_default()
        }
    }

    const T1: &str = "[system]\nsys\n[user]\nhi\n";

    fn fake() -> NativeEngine<Fam> {
        NativeEngine::<Fam>::open_on_cpu(Path::new("unused"), 256).unwrap()
    }

    /// One greedy pass on `flat` whose reply is `reply`.
    fn pass(e: &mut NativeEngine<Fam>, flat: &str, reply: &str) {
        e.session.script = reply.bytes().map(u32::from).collect();
        let opts = GenerationOptions {
            n_predict: 16,
            temperature: 0.0,
            ..GenerationOptions::default()
        };
        e.generate(Prompt::Flat(flat), &opts, &|| false, &|| true, &mut |_| {})
            .unwrap();
    }

    fn t2() -> String {
        format!("{T1}[assistant]\nok\n[user]\nmore\n")
    }

    /// The defaults of the three hooks are what Gemma and Flint ran before
    /// they existed: exact truncation, nothing appended, nothing told.
    #[test]
    fn the_family_hooks_default_to_the_behaviour_before_them() {
        #[derive(Debug)]
        struct Plain;
        impl NativeFamily for Plain {
            type Model = ();
            type Session = Fake;
            type Translator = ();
            const LABEL: &'static str = "plain";
            const SUPPORTS_CUDA: bool = false;
            fn open(_: &Path, _: &Device, _: usize) -> Result<(Arc<()>, Self), EngineError> {
                Ok((Arc::new(()), Self))
            }
            fn probe(_: &Path) -> Result<(usize, usize), EngineError> {
                Ok((8, 1))
            }
            fn kv_bytes_per_token((): &()) -> usize {
                1
            }
            fn context_length((): &()) -> usize {
                8
            }
            fn session(_: &Arc<()>, _: usize) -> Result<Fake, EngineError> {
                Ok(Fake::default())
            }
            fn model_name(&self) -> String {
                String::new()
            }
            fn bos(&self) -> Option<u32> {
                None
            }
            fn render(&self, _: Kind, text: &str, _: Option<Kind>, _: bool, _: usize) -> Vec<u32> {
                text.bytes().map(u32::from).collect()
            }
            fn generation_prefix(&self, _: Option<Kind>, _: bool) -> Vec<u32> {
                Vec::new()
            }
            fn is_stop(&self, _: u32) -> bool {
                true
            }
            fn count_tokens(&self, text: &str) -> usize {
                text.len()
            }
            fn translate(&self, (): &mut (), _: u32, _: &mut Utf8Stream) -> String {
                String::new()
            }
        }
        let mut e = NativeEngine::<Plain>::open_on_cpu(Path::new("unused"), 8).unwrap();
        assert!(e.kv_truncates_exactly());
        assert!(Plain.reply_closing(&()).is_empty());
        e.warm_reset("ab").unwrap();
        assert!(e.warm_sync(&mut |_| {}).unwrap());
        assert_eq!(e.session.tokens(), &[97, 98]);
        e.set_think_mode(ThinkMode::Off); // invalidates through the trait
        assert!(e.session.tokens().is_empty());
        // A pass that stops at once records no reply and appends nothing.
        let opts = GenerationOptions::default();
        e.generate(
            Prompt::Flat("[system]\nab\n"),
            &opts,
            &|| false,
            &|| true,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(to_u32(e.transcript.tokens()), [97, 98]);
    }

    /// The reply is recorded as the session evaluated it, and the next turn
    /// keeps the whole session and prefills only its own suffix.
    #[test]
    fn the_shared_loop_reuses_the_common_prefix_of_any_session() {
        let mut e = fake();
        pass(&mut e, T1, "ok");
        assert_eq!(to_u32(e.transcript.tokens()), e.session.tokens());
        let live = e.session.tokens().len();
        let probe = e.kv_reuse_probe(&t2(), ThinkMode::Medium).unwrap();
        assert_eq!((probe.live, probe.common), (count(live), count(live)));
        pass(&mut e, &t2(), "");
        // "more" and the generation prefix.
        assert_eq!(e.session.prefills.last(), Some(&5));
        // An empty reply records nothing; the session holds its prefix.
        let mut want = to_u32(e.transcript.tokens());
        want.push(1);
        assert_eq!(want, e.session.tokens());

        // A prompt that diverges inside the user turn keeps up to the byte.
        let before = e.session.tokens().to_vec();
        pass(&mut e, "[system]\nsys\n[user]\nhx\n", "");
        let full = to_u32(e.transcript.tokens());
        let common = common_prefix(&before, &full);
        assert_eq!(common, "sysh".len());
        assert_eq!(e.session.prefills.last(), Some(&(full.len() + 1 - common)));
    }

    /// A transcript with no `[system]` section (the bare chat harness sends
    /// none) opens on the user turn, the adapter appends the generation
    /// prefix itself, and a second turn reuses the whole first one.
    #[test]
    fn a_transcript_without_a_system_section_generates_and_reuses_its_prefix() {
        let mut e = fake();
        let turn1 = "[user]\nhi\n";
        pass(&mut e, turn1, "ok");
        // Nothing precedes the user text: no system span, no marker bytes.
        assert_eq!(e.transcript.spans().len(), 2);
        assert_eq!(to_u32(e.transcript.tokens()), e.session.tokens());
        assert_eq!(&e.session.tokens()[..2], &[104, 105]);
        assert_eq!(e.session.tokens()[2], 1, "the generation prefix follows");
        let live = e.session.tokens().len();

        let turn2 = format!("{turn1}[assistant]\nok\n[user]\nmore\n");
        let probe = e.kv_reuse_probe(&turn2, ThinkMode::Medium).unwrap();
        assert_eq!((probe.live, probe.common), (count(live), count(live)));
        pass(&mut e, &turn2, "");
        // "more" and the generation prefix, nothing of the first turn.
        assert_eq!(e.session.prefills.last(), Some(&5));
    }

    /// A truncation that keeps less than asked (a session past its window)
    /// is what the loop continues from, and the probe reports the rebuild.
    #[test]
    fn the_loop_continues_from_what_truncate_kept() {
        let mut e = fake();
        pass(&mut e, T1, "ok");
        e.session.floor = 1000;
        let other = "[system]\nsys\n[user]\nhx\n";
        let live = e.session.tokens().len();
        let probe = e.kv_reuse_probe(other, ThinkMode::Medium).unwrap();
        assert_eq!(probe.live, count(live));
        assert!(probe.common > 0 && probe.common < probe.live);

        e.sync_to_prefix(other);
        assert!(e.session.tokens().is_empty());
        pass(&mut e, &t2(), "");
        let full = to_u32(e.transcript.tokens()).len() + 1;
        assert_eq!(e.session.prefills.last(), Some(&full));

        e.warm_reset("sys").unwrap();
        e.warm_append(Some("hy")).unwrap();
        assert!(e.warm_sync(&mut |_| {}).unwrap());
        assert_eq!(to_u32(e.transcript.tokens()), e.session.tokens());
        assert_eq!(e.session.prefills.last(), Some(&"syshy".len()));
    }

    /// `get_kv`/`set_kv` round-trip the session and its transcript through
    /// the trait; inside a warm walk the warm buffer stays, and a blob the
    /// session refuses changes nothing.
    #[test]
    fn snapshots_round_trip_through_the_session_trait() {
        let mut e = fake();
        pass(&mut e, T1, "ok");
        let cache = e.get_kv().unwrap();
        let (toks, transcript) = (e.session.tokens().to_vec(), e.transcript.clone());
        pass(&mut e, &t2(), "z");
        assert_ne!(e.session.tokens(), toks);

        e.set_kv(&cache).unwrap();
        assert_eq!(e.session.tokens(), toks);
        assert_eq!(e.transcript, transcript);
        assert_eq!(e.kinds.last(), Some(&Kind::Assistant));

        let bad = KVCache::new(vec![1, 2, 3], TokenTranscript::new());
        assert!(e.set_kv(&bad).is_err());
        assert_eq!(e.session.tokens(), toks);

        e.warm_reset("sys").unwrap();
        e.set_kv(&cache).unwrap();
        assert_eq!(e.session.tokens(), toks);
        assert_eq!(to_u32(e.transcript.tokens()), b"sys".map(u32::from));
    }

    /// A family whose truncation is not free says so, and the loop runs on.
    #[test]
    fn a_family_whose_truncation_is_not_free_says_so() {
        let mut e = fake();
        e.family.exact = false;
        assert!(!e.kv_truncates_exactly());
        pass(&mut e, T1, "ok");
        pass(&mut e, &t2(), "");
        assert_eq!(e.session.prefills.last(), Some(&5));
        // An empty reply records nothing; the session holds its prefix.
        let mut want = to_u32(e.transcript.tokens());
        want.push(1);
        assert_eq!(want, e.session.tokens());
    }

    /// Closing ids join the reply's span but not the session; the next
    /// prompt keeps the whole session and evaluates them first.
    #[test]
    fn closing_ids_are_recorded_and_evaluated_with_the_next_prompt() {
        let mut e = fake();
        e.family.closing = vec![u32::from(b'!')];
        pass(&mut e, T1, "ok");
        let live = e.session.tokens().to_vec();
        let recorded = to_u32(e.transcript.tokens());
        assert_eq!(recorded[..live.len()], live[..]);
        assert_eq!(recorded[live.len()..], [u32::from(b'!')]);

        let probe = e.kv_reuse_probe(&t2(), ThinkMode::Medium).unwrap();
        assert_eq!(
            (probe.live, probe.common),
            (count(live.len()), count(live.len()))
        );
        pass(&mut e, &t2(), "");
        // "!", "more" and the generation prefix.
        assert_eq!(e.session.prefills.last(), Some(&6));
        assert_eq!(e.session.tokens()[live.len()], u32::from(b'!'));
    }

    /// The translator of each pass comes from the family, which sees the
    /// pass's options; a family that does not override the hook (Gemma,
    /// Flint) gets a fresh one whatever they are.
    #[test]
    fn each_pass_starts_with_the_translator_the_family_gives_for_its_options() {
        #[derive(Debug)]
        struct Resumer;
        impl NativeFamily for Resumer {
            type Model = ();
            type Session = Fake;
            /// Whether the pass was a resumed one.
            type Translator = bool;
            const LABEL: &'static str = "resumer";
            const SUPPORTS_CUDA: bool = false;
            fn open(_: &Path, _: &Device, _: usize) -> Result<(Arc<()>, Self), EngineError> {
                Ok((Arc::new(()), Self))
            }
            fn probe(_: &Path) -> Result<(usize, usize), EngineError> {
                Ok((256, 1))
            }
            fn kv_bytes_per_token((): &()) -> usize {
                1
            }
            fn context_length((): &()) -> usize {
                256
            }
            fn session(_: &Arc<()>, _: usize) -> Result<Fake, EngineError> {
                Ok(Fake::default())
            }
            fn translator_for(&self, opts: &GenerationOptions) -> bool {
                opts.continue_reply
            }
            fn model_name(&self) -> String {
                String::new()
            }
            fn bos(&self) -> Option<u32> {
                None
            }
            fn render(&self, _: Kind, text: &str, _: Option<Kind>, _: bool, _: usize) -> Vec<u32> {
                text.bytes().map(u32::from).collect()
            }
            fn generation_prefix(&self, _: Option<Kind>, _: bool) -> Vec<u32> {
                Vec::new()
            }
            fn is_stop(&self, id: u32) -> bool {
                id == 0
            }
            fn count_tokens(&self, text: &str) -> usize {
                text.len()
            }
            /// Writes `^` before the first token of a resumed pass.
            fn translate(&self, resumed: &mut bool, id: u32, _: &mut Utf8Stream) -> String {
                let c = char::from_u32(id).map(String::from).unwrap_or_default();
                if std::mem::take(resumed) {
                    format!("^{c}")
                } else {
                    c
                }
            }
        }
        let mut e = NativeEngine::<Resumer>::open_on_cpu(Path::new("unused"), 256).unwrap();
        let stream = |e: &mut NativeEngine<Resumer>, flat: &str, continue_reply: bool| {
            e.session.script = b"ok".iter().copied().map(u32::from).collect();
            let opts = GenerationOptions {
                n_predict: 16,
                temperature: 0.0,
                continue_reply,
                ..GenerationOptions::default()
            };
            let mut text = String::new();
            e.generate(Prompt::Flat(flat), &opts, &|| false, &|| true, &mut |ev| {
                if let EngineEvent::Text(t) = ev {
                    text.push_str(&t);
                }
            })
            .unwrap();
            text
        };
        assert_eq!(stream(&mut e, T1, false), "ok");
        let flat = format!("{T1}[assistant]\nok\n");
        assert_eq!(stream(&mut e, &flat, true), "^ok");
        let last = e.transcript.spans().last().unwrap();
        assert_eq!(last.text, "ok^ok", "the resumed pass extends the span");
        // the default ignores the options
        let opts = GenerationOptions {
            continue_reply: true,
            ..GenerationOptions::default()
        };
        fake().family.translator_for(&opts); // `()`: nothing to carry
    }

    /// The family hears of a reasoning change once, before the session is
    /// dropped for it, and not of a repeat.
    #[test]
    fn the_family_is_told_of_a_think_change_only_when_it_changes() {
        let mut e = fake();
        pass(&mut e, T1, "ok");
        e.set_think_mode(ThinkMode::default());
        assert!(e.family.told.is_empty());
        assert!(!e.session.tokens().is_empty());
        e.set_think_mode(ThinkMode::Off);
        e.set_think_mode(ThinkMode::Off);
        assert_eq!(e.family.told, [ThinkMode::Off]);
        assert!(e.session.tokens().is_empty() && e.transcript.is_empty());
    }

    #[derive(Debug, Default)]
    struct SteerSession {
        inner: Fake,
        held: bool,
        hold_calls: Vec<bool>,
        prefill_held_states: Vec<bool>,
        ffn: Option<f32>,
        variant: String,
        dir_calls: Vec<(std::path::PathBuf, f32)>,
    }

    impl NativeSession for SteerSession {
        fn tokens(&self) -> &[u32] {
            self.inner.tokens()
        }
        fn ctx(&self) -> usize {
            self.inner.ctx()
        }
        fn reusable(&self, n: usize) -> usize {
            self.inner.reusable(n)
        }
        fn truncate(&mut self, n: usize) -> usize {
            self.inner.truncate(n)
        }
        fn prefill(
            &mut self,
            toks: &[u32],
            interrupt: &dyn Fn() -> bool,
        ) -> Result<Option<Vec<f32>>, EngineError> {
            self.prefill_held_states.push(self.held);
            self.inner.prefill(toks, interrupt)
        }
        fn step(&mut self, tok: u32) -> Result<Vec<f32>, EngineError> {
            self.inner.step(tok)
        }
        fn snapshot(&self) -> Result<Vec<u8>, EngineError> {
            self.inner.snapshot()
        }
        fn restore(&mut self, bytes: &[u8]) -> Result<(), EngineError> {
            self.inner.restore(bytes)
        }
        fn supports_steering(&self) -> bool {
            true
        }
        fn kv_variant(&self) -> String {
            self.variant.clone()
        }
        fn steering_ffn(&self) -> Option<f32> {
            self.ffn
        }
        fn set_steering_ffn(&mut self, scale: f32) -> Result<(), EngineError> {
            self.ffn = Some(scale);
            self.variant = format!("steer:mock:ffn={scale}:attn=0");
            Ok(())
        }
        fn set_steering_direction(
            &mut self,
            file: &std::path::Path,
            ffn: f32,
        ) -> Result<(), EngineError> {
            self.dir_calls.push((file.to_path_buf(), ffn));
            self.ffn = Some(ffn);
            self.variant = format!("steer:new:ffn={ffn}:attn=0");
            Ok(())
        }
        fn hold_steering(&mut self, hold: bool) {
            self.held = hold;
            self.hold_calls.push(hold);
        }
    }

    #[derive(Debug)]
    struct SteerFamily;

    impl NativeFamily for SteerFamily {
        type Model = ();
        type Session = SteerSession;
        type Translator = ();
        const LABEL: &'static str = "steer-mock";
        const SUPPORTS_CUDA: bool = false;
        fn open(_: &Path, _: &Device, _: usize) -> Result<(Arc<()>, Self), EngineError> {
            Ok((Arc::new(()), Self))
        }
        fn probe(_: &Path) -> Result<(usize, usize), EngineError> {
            Ok((256, 1))
        }
        fn kv_bytes_per_token((): &()) -> usize {
            1
        }
        fn context_length((): &()) -> usize {
            256
        }
        fn session(_: &Arc<()>, _: usize) -> Result<SteerSession, EngineError> {
            Ok(SteerSession {
                ffn: Some(1.5),
                variant: "steer:init:ffn=1.5:attn=0".to_owned(),
                ..SteerSession::default()
            })
        }
        fn model_name(&self) -> String {
            "steer-mock".to_owned()
        }
        fn bos(&self) -> Option<u32> {
            None
        }
        fn render(&self, _: Kind, text: &str, _: Option<Kind>, _: bool, _: usize) -> Vec<u32> {
            text.bytes().map(u32::from).collect()
        }
        fn generation_prefix(&self, _: Option<Kind>, _: bool) -> Vec<u32> {
            vec![1]
        }
        fn is_stop(&self, id: u32) -> bool {
            id == 0
        }
        fn count_tokens(&self, text: &str) -> usize {
            text.len()
        }
        fn translate(&self, (): &mut (), id: u32, _: &mut Utf8Stream) -> String {
            char::from_u32(id).map(String::from).unwrap_or_default()
        }
    }

    #[test]
    fn native_engine_delegates_steering_and_honors_from_user_hold() {
        // Default NativeSession does not support steering.
        let plain = fake();
        assert!(!plain.supports_steering());
        assert_eq!(plain.kv_variant(), "");
        assert_eq!(plain.steering_ffn(), None);

        let mut e = NativeEngine::<SteerFamily>::open_on_cpu(Path::new("unused"), 256).unwrap();
        assert!(e.supports_steering());
        assert_eq!(e.steering_ffn(), Some(1.5));
        assert_eq!(e.kv_variant(), "steer:init:ffn=1.5:attn=0");

        e.set_steering_ffn(2.0).unwrap();
        assert_eq!(e.steering_ffn(), Some(2.0));
        assert_eq!(e.kv_variant(), "steer:mock:ffn=2:attn=0");

        e.set_steering_direction(Path::new("/tmp/v.f32"), 0.5)
            .unwrap();
        assert_eq!(e.steering_ffn(), Some(0.5));
        assert_eq!(e.kv_variant(), "steer:new:ffn=0.5:attn=0");
        assert_eq!(
            e.session.dir_calls,
            vec![(std::path::PathBuf::from("/tmp/v.f32"), 0.5)]
        );

        // warm_reset holds steering; generate flushes pending warm while held,
        // then releases hold before user-turn prefill/decode.
        e.warm_reset("sys").unwrap();
        assert_eq!(e.session.hold_calls, vec![true]);
        e.session.inner.script = b"ok".iter().copied().map(u32::from).collect();
        let opts = GenerationOptions {
            n_predict: 8,
            temperature: 0.0,
            ..GenerationOptions::default()
        };
        e.generate(Prompt::Flat(T1), &opts, &|| false, &|| true, &mut |_| {})
            .unwrap();
        assert_eq!(e.session.hold_calls, vec![true, false]);
        assert_eq!(
            e.session.prefill_held_states,
            vec![true, false],
            "warm_sync must prefill while held, user turn after releasing hold"
        );
    }

    /// `banned_when_nothink` masks the configured token id to `-inf` on
    /// `ThinkMode::Off` passes (so a model that tries to emit it falls back to
    /// the next-highest logit) and leaves it untouched when thinking is on.
    #[test]
    fn banned_when_nothink_masks_token_only_when_off() {
        #[derive(Debug)]
        struct BanFake {
            ban: u32,
        }
        impl NativeFamily for BanFake {
            type Model = ();
            type Session = Fake;
            type Translator = ();
            const LABEL: &'static str = "ban-fake";
            const SUPPORTS_CUDA: bool = false;
            fn open(_: &Path, _: &Device, _: usize) -> Result<(Arc<()>, Self), EngineError> {
                Ok((
                    Arc::new(()),
                    Self {
                        ban: u32::from(b'T'),
                    },
                ))
            }
            fn probe(_: &Path) -> Result<(usize, usize), EngineError> {
                Ok((8, 64))
            }
            fn context_length((): &()) -> usize {
                256
            }
            fn kv_bytes_per_token((): &()) -> usize {
                64
            }
            fn session(_: &Arc<()>, _: usize) -> Result<Fake, EngineError> {
                Ok(Fake::default())
            }
            fn model_name(&self) -> String {
                String::new()
            }
            fn bos(&self) -> Option<u32> {
                None
            }
            fn render(&self, _: Kind, text: &str, _: Option<Kind>, _: bool, _: usize) -> Vec<u32> {
                text.bytes().map(u32::from).collect()
            }
            fn generation_prefix(&self, _: Option<Kind>, _: bool) -> Vec<u32> {
                Vec::new()
            }
            fn is_stop(&self, id: u32) -> bool {
                id == 0
            }
            fn count_tokens(&self, text: &str) -> usize {
                text.len()
            }
            fn translate(&self, (): &mut (), id: u32, _: &mut Utf8Stream) -> String {
                char::from_u32(id).map(String::from).unwrap_or_default()
            }
            fn banned_when_nothink(&self) -> Option<u32> {
                Some(self.ban)
            }
        }
        let mut e = NativeEngine::<BanFake>::open_on_cpu(Path::new("unused"), 256).unwrap();
        // When thinking is on, the scripted 'T' token is emitted as usual.
        e.session.script = vec![u32::from(b'T'), 0].into();
        let mut out_on = String::new();
        e.generate(
            Prompt::Flat(T1),
            &GenerationOptions {
                n_predict: 4,
                temperature: 0.0,
                think_mode: ThinkMode::Medium,
                ..GenerationOptions::default()
            },
            &|| false,
            &|| true,
            &mut |ev| {
                if let EngineEvent::Text(t) = ev {
                    out_on.push_str(&t);
                }
            },
        )
        .unwrap();
        assert_eq!(out_on, "T");

        // When thinking is Off, 'T' is masked to -inf so it is never emitted.
        e.set_think_mode(ThinkMode::Off);
        e.session.script = vec![u32::from(b'T'), 0].into();
        let mut out_off = String::new();
        e.generate(
            Prompt::Flat(T1),
            &GenerationOptions {
                n_predict: 4,
                temperature: 0.0,
                think_mode: ThinkMode::Off,
                ..GenerationOptions::default()
            },
            &|| false,
            &|| true,
            &mut |ev| {
                if let EngineEvent::Text(t) = ev {
                    out_off.push_str(&t);
                }
            },
        )
        .unwrap();
        assert!(
            !out_off.contains('T'),
            "banned token must not be sampled under ThinkMode::Off, got {out_off:?}"
        );
    }

    /// Two sub-agent prompts over one shared transcript, then the same two
    /// with a tool round each: what `run_batched_fanout` sends on its first
    /// and second rounds.
    fn fanout_rounds() -> ([String; 2], [String; 2]) {
        let base = format!("{T1}[assistant]\ncalls\n");
        let r1 = [
            format!("{base}[user]\ntask A\n"),
            format!("{base}[user]\ntask B\n"),
        ];
        let r2 = [
            format!("{}[assistant]\nxy\n[user]\nresult A\n", r1[0]),
            format!("{}[assistant]\nz\n[user]\nresult B\n", r1[1]),
        ];
        (r1, r2)
    }

    /// `scripts[i]` is the reply of the slot forked `i`-th, or, for a live
    /// fan-out, of live slot `i` before the engine matches prompts to slots.
    fn batch(e: &mut NativeEngine<Fam>, prompts: &[String], scripts: &[&str]) -> Vec<String> {
        e.session.slot_scripts = scripts
            .iter()
            .map(|r| r.bytes().map(u32::from).collect())
            .collect();
        for (st, r) in e.session.slots.iter_mut().zip(scripts) {
            st.script = r.bytes().map(u32::from).collect();
        }
        let opts = GenerationOptions {
            n_predict: 16,
            temperature: 0.0,
            ..GenerationOptions::default()
        };
        let refs: Vec<&str> = prompts.iter().map(String::as_str).collect();
        e.generate_batch(&refs, &opts, &|| false, &mut |_, _| {})
            .expect("batch supported")
            .into_iter()
            .map(|r| r.expect("slot ok").0)
            .collect()
    }

    /// Without persistence every round forks afresh and prefills each
    /// sub-agent's whole suffix again.
    #[test]
    fn a_fanout_without_persistence_reforks_every_round() {
        let mut e = fake();
        e.session.fanout = FakeFanout::Batch;
        let (r1, r2) = fanout_rounds();
        assert_eq!(batch(&mut e, &r1, &["xy", "z"]), ["xy", "z"]);
        assert!(e.session.slots.is_empty(), "slots dropped after the round");
        batch(&mut e, &r2, &["a", "b"]);
        assert_eq!(e.session.forks, [2, 2]);
    }

    /// With persistence the second round reuses each slot, matched by its
    /// content, and prefills only what the slot's transcript gained.
    #[test]
    fn a_persistent_fanout_prefills_only_each_rounds_new_tokens() {
        let mut e = fake();
        e.session.fanout = FakeFanout::Persist;
        let (r1, r2) = fanout_rounds();
        assert_eq!(batch(&mut e, &r1, &["xy", "z"]), ["xy", "z"]);
        assert_eq!(e.session.slots.len(), 2, "slots kept for the next round");
        // Each slot's first-round prompt suffix (prefilled as body, then
        // generation prefix).
        let mut first = [0usize; 2];
        for &(slot, len) in &e.session.slot_prefills {
            first[slot] += len;
        }
        assert_eq!(e.session.slot_prefills.len(), 4, "two spans per slot");
        e.session.slot_prefills.clear();
        // Out of order: the engine must match prompts to slots by content.
        // The scripts follow the live slots (A's, then B's), so B's prompt,
        // sent first, must come back with B's slot's reply.
        let swapped = [r2[1].clone(), r2[0].clone()];
        assert_eq!(batch(&mut e, &swapped, &["a", "b"]), ["b", "a"]);
        assert_eq!(e.session.forks, [2], "no second fork");
        // Each slot now holds exactly its prompt suffix plus what it was fed.
        let prefix = e.fanout.as_ref().expect("still live").prefix.len();
        let want = |p: &str| {
            let mut tx = TokenTranscript::new();
            let mut kinds = Vec::new();
            Render::new(&e.family, e.think, e.trusted_len).reconcile(&mut tx, &mut kinds, p);
            let mut t = to_u32(tx.tokens());
            t.extend(Render::new(&e.family, e.think, e.trusted_len).generation_prefix(&kinds));
            t[prefix..].to_vec()
        };
        let fed = |r: &str| -> Vec<u32> { r.bytes().map(u32::from).collect() };
        let mut b = want(&swapped[0]);
        b.extend(fed("b"));
        assert_eq!(e.session.slots[0].held, b);
        // Slot `i` serves prompt `i`, first-round slot `1 - i`: it kept at
        // least that round's whole prompt and prefilled only the rest.
        for &(slot, len) in &e.session.slot_prefills {
            let kept = want(&swapped[slot]).len() - len;
            assert!(
                kept >= first[1 - slot],
                "slot {slot} kept {kept} of a first prompt of {}",
                first[1 - slot]
            );
        }

        // A plain generation ends the fan-out and frees its slots.
        pass(&mut e, T1, "k");
        assert!(e.fanout.is_none() && e.session.slots.is_empty());
    }

    /// A round whose prompts no longer extend the fork prefix forks afresh.
    #[test]
    fn a_persistent_fanout_reforks_when_the_shared_prefix_changes() {
        let mut e = fake();
        e.session.fanout = FakeFanout::Persist;
        let (r1, _) = fanout_rounds();
        batch(&mut e, &r1, &["xy", "z"]);
        let other = [
            "[system]\nsys\n[user]\nelse\n[user]\ntask A\n".to_owned(),
            "[system]\nsys\n[user]\nelse\n[user]\ntask B\n".to_owned(),
        ];
        batch(&mut e, &other, &["a", "b"]);
        assert_eq!(e.session.forks, [2, 2]);
    }

    /// A fan-out whose slots would not fit the memory budget is declined
    /// (`None`, so the caller runs the sub-agents serially) before any fork.
    #[test]
    fn a_fanout_over_the_memory_budget_is_declined_before_forking() {
        let mut e = fake();
        e.session.fanout = FakeFanout::Persist;
        e.session.slot_overhead = physical_memory() / FANOUT_RAM_DIVISOR / 2 + 1;
        let (r1, _) = fanout_rounds();
        let refs: Vec<&str> = r1.iter().map(String::as_str).collect();
        let opts = GenerationOptions::default();
        assert!(
            e.generate_batch(&refs, &opts, &|| false, &mut |_, _| {})
                .is_none()
        );
        assert!(e.session.forks.is_empty() && e.fanout.is_none());
        // Half that fits.
        e.session.slot_overhead /= 2;
        assert!(
            e.generate_batch(&refs, &opts, &|| false, &mut |_, _| {})
                .is_some()
        );
    }

    #[test]
    fn fanout_bytes_counts_every_slots_rows_and_overhead() {
        assert_eq!(fanout_bytes(3, 100, 20, 10, 7), 3 * (120 * 10 + 7));
        assert_eq!(
            fanout_bytes(usize::MAX, 1, 1, 1, 1),
            usize::MAX,
            "saturates"
        );
    }

    /// The last slot decoding alone takes speculative steps when the turn
    /// asks for MTP: two tokens per step where a draft is accepted, the
    /// same replies, and the slot's held tokens still exactly what it fed.
    #[test]
    fn a_lone_slot_speculates_and_keeps_its_tokens() {
        let mut e = fake();
        e.session.fanout = FakeFanout::Persist;
        e.session.slot_spec = true;
        let (r1, _) = fanout_rounds();
        let refs: Vec<&str> = r1.iter().map(String::as_str).collect();
        e.session.slot_scripts = ["ab", "cdefghij"]
            .iter()
            .map(|r| r.bytes().map(u32::from).collect())
            .collect();
        let opts = GenerationOptions {
            n_predict: 16,
            temperature: 0.0,
            mtp: true,
            ..GenerationOptions::default()
        };
        let out: Vec<String> = e
            .generate_batch(&refs, &opts, &|| false, &mut |_, _| {})
            .expect("batched")
            .into_iter()
            .map(|r| r.expect("slot").0)
            .collect();
        assert_eq!(out[0], "ab");
        assert_eq!(out[1], "cdefghij");
        assert!(
            e.session.spec_steps > 0 && e.session.spec_steps < 6,
            "{}",
            e.session.spec_steps
        );
        let track = e.fanout.as_ref().expect("persisted");
        for (s, slot) in e.session.slots.iter().enumerate() {
            assert_eq!(
                track.held[s], slot.held,
                "slot {s}: tracked tokens are the fed ones"
            );
        }
    }

    /// A fan-out driven step by step: the short sub-agent finishes first,
    /// is given its next prompt while the long one is still decoding, and
    /// prefills only its new turn; both decode their scripts in full and the
    /// tracked tokens stay exactly what each slot was fed.
    #[test]
    fn a_stepped_fanout_resumes_a_finished_slot_while_another_decodes() {
        let mut e = fake();
        e.session.fanout = FakeFanout::Persist;
        let (r1, _) = fanout_rounds();
        let refs: Vec<&str> = r1.iter().map(String::as_str).collect();
        e.session.slot_scripts = ["xy", "abcdefghij"]
            .iter()
            .map(|r| r.bytes().map(u32::from).collect())
            .collect();
        let opts = GenerationOptions {
            n_predict: 32,
            temperature: 0.0,
            ..GenerationOptions::default()
        };
        e.fanout_begin(&refs, &opts, &|| false, &mut |_, _| {})
            .expect("supported")
            .expect("began");
        let mut replies: Vec<Vec<String>> = vec![Vec::new(), Vec::new()];
        let mut resumed_while_b_decoded = false;
        let mut steps = 0;
        while replies[0].len() < 2 || replies[1].is_empty() {
            steps += 1;
            assert!(steps < 100, "the fan-out never finished: {replies:?}");
            for (s, (text, _)) in e.fanout_step(&|| false, &mut |_, _| {}).expect("step") {
                replies[s].push(text.clone());
                if s == 0 && replies[0].len() == 1 {
                    resumed_while_b_decoded = replies[1].is_empty();
                    e.session.slots[0].script = "pq".bytes().map(u32::from).collect();
                    e.session.slot_prefills.clear();
                    let next = format!("{}[assistant]\n{text}\n[user]\nresult A\n", r1[0]);
                    e.fanout_resume(0, &next).expect("resume");
                    let prefilled: usize = e.session.slot_prefills.iter().map(|p| p.1).sum();
                    assert!(
                        prefilled <= "[user]\nresult A\n".len() + 4,
                        "only the new turn is prefilled ({prefilled})"
                    );
                }
            }
        }
        e.fanout_end();
        assert_eq!(replies[0], ["xy", "pq"]);
        assert_eq!(replies[1], ["abcdefghij"]);
        assert!(
            resumed_while_b_decoded,
            "slot 0 resumed before slot 1 finished"
        );
        assert_eq!(e.session.forks, [2], "one fork for the whole fan-out");
        let track = e.fanout.as_ref().expect("persisted");
        for (s, slot) in e.session.slots.iter().enumerate() {
            assert_eq!(
                track.held[s], slot.held,
                "slot {s}: tracked tokens are the fed ones"
            );
        }
        assert!(e.fanout_step(&|| false, &mut |_, _| {}).is_err(), "ended");
    }

    #[test]
    fn generate_multiplexed_streams_main_and_aside_concurrently_and_ends_aside_early() {
        let mut e = fake();
        e.session.fanout = FakeFanout::Persist;
        assert!(e.supports_aside());
        assert!(e.supports_forked_aside());
        assert!(e.supports_multiplexing());

        let main_prompt = "[system]\nsys\n[user]\nhello\n[assistant]\npart";
        let aside_prompt = "[system]\nsys\n[user]\nhello\n[assistant]\npart\n[user]\nbtw?\n";
        // Main decodes 6 tokens, aside decodes 2 tokens: aside must finish and
        // fire `on_stream_end(Aside)` before main finishes.
        e.session.slot_scripts = ["abcdef", "xy"]
            .iter()
            .map(|r| r.bytes().map(u32::from).collect())
            .collect();
        let opts = GenerationOptions {
            n_predict: 32,
            temperature: 0.0,
            ..GenerationOptions::default()
        };
        let main_out = std::cell::RefCell::new(String::new());
        let mut aside_out = String::new();
        let mut end_order: Vec<(AsideStream, usize)> = Vec::new();
        let (main_stats, aside_stats) = e
            .generate_multiplexed(
                main_prompt,
                aside_prompt,
                &opts,
                &|| false,
                &mut |which, ev| {
                    if let EngineEvent::Text(t) = ev {
                        match which {
                            AsideStream::Main => main_out.borrow_mut().push_str(&t),
                            AsideStream::Aside => aside_out.push_str(&t),
                        }
                    }
                },
                &mut |which| {
                    end_order.push((which, main_out.borrow().len()));
                },
            )
            .expect("multiplexed");

        let main_out = main_out.into_inner();
        assert_eq!(main_out, "abcdef");
        assert_eq!(aside_out, "xy");
        assert_eq!(main_stats.generated, 6);
        assert_eq!(aside_stats.generated, 2);
        assert!(!main_stats.interrupted);
        assert!(!aside_stats.interrupted);
        assert_eq!(end_order.len(), 2);
        assert_eq!(end_order[0].0, AsideStream::Aside);
        assert!(
            end_order[0].1 < main_out.len(),
            "aside ended before main finished: {end_order:?}"
        );
        assert_eq!(end_order[1].0, AsideStream::Main);
        assert!(
            e.fanout.is_none(),
            "temporary multiplex slots are dropped afterwards"
        );
    }

    #[test]
    fn generate_aside_forked_leaves_live_session_untouched() {
        let mut e = fake();
        e.session.fanout = FakeFanout::Persist;
        let base_prompt = "[system]\nsys\n[user]\nhello\n";
        let opts = GenerationOptions {
            n_predict: 4,
            temperature: 0.0,
            ..GenerationOptions::default()
        };
        e.session.script = "ok".bytes().map(u32::from).collect();
        e.generate(
            Prompt::Flat(base_prompt),
            &opts,
            &|| false,
            &|| false,
            &mut |_| {},
        )
        .expect("base turn");
        let saved_tokens = e.session.tokens().to_vec();

        let aside_prompt = "[system]\nsys\n[user]\nhello\n[assistant]\nok\n[user]\nbtw?\n";
        e.session.slot_scripts = vec!["ans".bytes().map(u32::from).collect()];
        let mut aside_out = String::new();
        e.generate_aside_forked(aside_prompt, &opts, &|| false, &mut |ev| {
            if let EngineEvent::Text(t) = ev {
                aside_out.push_str(&t);
            }
        })
        .expect("forked aside");

        assert_eq!(aside_out, "ans");
        assert_eq!(e.session.tokens(), saved_tokens.as_slice());
    }
}
