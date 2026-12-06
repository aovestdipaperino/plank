// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `DeepSeek` V4.1 Flash on the pure-Rust ds4 engine (`crates/ds4-engine`),
//! behind [`Engine`]. Built with the default `ds4-rust` feature, it is the
//! engine `main.rs` opens for every V4.1 GGUF; any other `DeepSeek`, Qwen or
//! GLM model is refused there as not supported by the Rust engine.
//!
//! The token discipline is the C path's, rebuilt over the Rust tokenizer's
//! chat builders ([`Vocab::append_message`] and friends are ports of the C's
//! `ds4_chat_*`): the rendered transcript is split into sections, the
//! leading spans whose text still matches keep their ids, and the rest is
//! tokenized the way `Ds4Session::reconcile` does it, so a prompt built here
//! is the prompt the C would have built. The session differs: the Rust
//! [`Session`] keeps an undo journal, so a prompt that diverges behind the
//! live end is rewound exactly instead of rebuilt from zero
//! ([`Engine::kv_truncates_exactly`] is true), as long as the journal reaches
//! back that far. Its snapshots use the C's payload layout, so `.kv_raw`
//! blobs move between the two engines.
//!
//! v1 has no MTP, vision, steering, asides or `decide`; those keep the
//! trait's defaults (unsupported / `None`).

use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

use ds4_engine::model::{DEFAULT_CACHE_BYTES, Model};
use ds4_engine::session::{Session, Stepper};
use ds4_engine::tokenizer::{Family, Think, Vocab};

use crate::ds4tokens::{SectionKey, SpanRole, TokenTranscript, parse_sections};
use crate::engine::{
    Engine, EngineError, EngineEvent, GenerationOptions, GenerationStats, KvReuse, PrefillProgress,
    Prompt, ThinkMode, Utf8Stream, kv_debug,
};
use crate::kvcache::KVCache;

/// The name the C reports for this checkpoint (`DS4_MODEL_SHAPE_NAME`). Tool
/// syntax, numeric thinking and the empty-system rule all key on it, and the
/// KV cache files with it, so it must be the C's string exactly.
pub const MODEL_NAME: &str = "DeepSeek V4.1 Flash";

/// Undo-journal depth: how many steps a divergence may sit behind the live
/// end and still be rewound instead of re-prefilled from zero. About 92 KiB a
/// step, so this is about 184 MiB at most.
const UNDO_STEPS: usize = 2048;

/// The C's default sampler seed (`ds4engine.rs` uses the same).
const DEFAULT_SEED: u64 = 0x2545_f491_4f6c_dd1d;

/// A [`Stepper`] the engine can share and move between threads.
type SharedStepper = Arc<dyn Stepper + Send + Sync>;

/// Where the decode steps run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    /// The CPU forward pass (`forward::step`), about 1 s a token.
    Cpu,
    /// ds4's Metal kernels (`ds4_engine::metal::stepper::GpuStepper`).
    Metal,
}

impl Device {
    /// The label of the "model ready" line.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Metal => "metal",
        }
    }
}

#[cfg(target_os = "macos")]
/// Bytes of one routed expert of V4.1 (gate and up `IQ2_XXS`, down `Q2_K`), the
/// size of one slot of the Metal expert cache.
const EXPERT_SLOT_BYTES: u64 = 9_953_280;

#[cfg(target_os = "macos")]
/// Expert slots when `PLANK_DS4_RUST_EXPERT_SLOTS` is unset: a third of the
/// RAM, between 256 and 4096 slots (about 2.5 to 41 GB). 4096 is what the
/// M4 speed runs used on a 128 GiB machine; the slab is committed lazily, so
/// slots never filled cost nothing.
fn default_expert_slots(ram: Option<u64>) -> usize {
    let slots = ram.map_or(1024, |r| r / 3 / EXPERT_SLOT_BYTES);
    usize::try_from(slots.clamp(256, 4096)).unwrap_or(4096)
}

#[cfg(target_os = "macos")]
fn expert_slots() -> usize {
    std::env::var("PLANK_DS4_RUST_EXPERT_SLOTS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .filter(|&n: &usize| n >= 6)
        .unwrap_or_else(|| default_expert_slots(crate::download::total_ram_bytes()))
}

/// Whether `PLANK_DS4_RUST_CPU=1` forces the CPU stepper.
fn cpu_forced() -> bool {
    std::env::var("PLANK_DS4_RUST_CPU").is_ok_and(|v| v.trim() == "1")
}

/// The device to try first for a `--cpu`/`--metal`/`--cuda` choice (`None`
/// when no flag was given) and `PLANK_DS4_RUST_CPU` (`force_cpu`), which
/// overrides every flag; `Err` for a backend this engine does not have.
fn wanted_device(
    backend: Option<crate::config::Backend>,
    force_cpu: bool,
) -> Result<Device, EngineError> {
    use crate::config::Backend;
    if force_cpu {
        return Ok(Device::Cpu);
    }
    match backend {
        Some(Backend::Cuda) => Err(EngineError::new(
            "the pure-Rust ds4 engine has no CUDA backend (use --metal or --cpu)",
        )),
        Some(Backend::Cpu) => Ok(Device::Cpu),
        Some(Backend::Metal) => Ok(Device::Metal),
        None => Ok(if cfg!(target_os = "macos") {
            Device::Metal
        } else {
            Device::Cpu
        }),
    }
}

/// The Metal stepper over `model`, sized for `ctx` tokens.
#[cfg(target_os = "macos")]
fn metal_stepper(model: &Arc<Model>, ctx: u32) -> Result<SharedStepper, EngineError> {
    use ds4_engine::metal::stepper::{DEFAULT_CHUNK, GpuStepper};
    let slots = expert_slots();
    // Batched prefill chunk: `PLANK_DS4_RUST_CHUNK` (1 turns it off).
    let chunk = std::env::var("PLANK_DS4_RUST_CHUNK")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(DEFAULT_CHUNK);
    let gpu = GpuStepper::new(Arc::clone(model), ctx, slots)
        .map_err(|e| err(&e))?
        .with_chunk(chunk);
    kv_debug(|| format!("ds4-rust: Metal stepper, {slots} expert slots, prefill chunk {chunk}"));
    Ok(Arc::new(gpu))
}

#[cfg(not(target_os = "macos"))]
fn metal_stepper(_model: &Arc<Model>, _ctx: u32) -> Result<SharedStepper, EngineError> {
    Err(EngineError::new("Metal needs macOS"))
}

/// The model the session steps through, opaque to `Debug`.
struct StepperHandle(SharedStepper);

impl std::fmt::Debug for StepperHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Stepper")
    }
}

fn err(e: &ds4_engine::Error) -> EngineError {
    EngineError::new(e.to_string())
}

fn count(n: usize) -> i32 {
    i32::try_from(n).unwrap_or(i32::MAX)
}

fn to_u32(ids: &[i32]) -> Vec<u32> {
    ids.iter().map(|&t| u32::try_from(t).unwrap_or(0)).collect()
}

/// The engine-agnostic think mode as the C's (`ds4engine::ds4_think`):
/// `Low` is `HIGH` to the engine, its brevity lives in the prompt preamble.
fn think_of(think: ThinkMode) -> Think {
    match think {
        ThinkMode::Off => Think::None,
        ThinkMode::Low | ThinkMode::Medium => Think::High,
        ThinkMode::Max => Think::Max,
        ThinkMode::Level(n) => Think::Level(n),
    }
}

/// The span's think tag: the C's mode integer, saturated to a byte
/// (`ds4engine::think_span_tag`).
fn think_span_tag(think: ThinkMode) -> u8 {
    match think_of(think) {
        Think::None => 0,
        Think::High | Think::Low | Think::Medium => 1,
        Think::Max => 2,
        Think::Level(_) => u8::MAX,
    }
}

/// Whether V4.1 expects an empty `system` message ahead of the trusted tools
/// prompt (`ds4engine::wants_empty_system`).
fn wants_empty_system(trusted: &str) -> bool {
    !trusted.is_empty()
        && crate::sysprompt::ToolSyntax::for_model_name(MODEL_NAME)
            == crate::sysprompt::ToolSyntax::Dsml41
}

/// The recorded span of a reply: prefix, ids, then EOS
/// (`ds4engine::assistant_span_tokens` without speculative shadow ids).
fn assistant_span_tokens(prefix: &[i32], reply: &[i32], eos: i32) -> Vec<i32> {
    let mut span = Vec::with_capacity(prefix.len() + reply.len() + 1);
    span.extend_from_slice(prefix);
    span.extend_from_slice(reply);
    if span.last() != Some(&eos) {
        span.push(eos);
    }
    span
}

/// The C's sampler RNG (`sample_rng_next`, xorshift64*).
fn rng_next(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = 0x9e37_79b9_7f4a_7c15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

/// Uniform in `[0, 1)` from 24 bits (`sample_rng_f32`).
fn rng_f32(state: &mut u64) -> f32 {
    let bits = u32::try_from((rng_next(state) >> 40) & 0xff_ffff).unwrap_or(0);
    // 24 bits are exact in an f32 mantissa; the u16 halves keep the cast lossless.
    let hi = f32::from(u16::try_from(bits >> 8).unwrap_or(0));
    let lo = f32::from(u8::try_from(bits & 0xff).unwrap_or(0));
    hi.mul_add(256.0, lo) / 16_777_216.0
}

/// The first index of the largest finite logit; 0 when none is finite.
fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    u32::try_from(best).unwrap_or(0)
}

/// The C's full-vocabulary sampler (`sample_top_p_min_p` with `top_k` 0):
/// argmax at a temperature of zero or less; otherwise the softmax of
/// `logits / temperature` drops tokens below `min_p` times the top
/// probability, keeps the most likely prefix whose share of the whole mass
/// reaches `top_p`, and draws from what is left.
fn sample(logits: &[f32], temperature: f32, top_p: f32, min_p: f32, rng: &mut u64) -> u32 {
    if temperature <= 0.0 {
        return argmax(logits);
    }
    let top_p = if top_p <= 0.0 || top_p > 1.0 {
        1.0
    } else {
        top_p
    };
    let min_p = min_p.max(0.0);
    let best = argmax(logits);
    let Some(&max) = logits.get(best as usize).filter(|v| v.is_finite()) else {
        return best;
    };
    let mut total = 0.0_f32;
    let mut cand: Vec<(u32, f32, f32)> = Vec::new();
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        let p = ((v - max) / temperature).exp();
        total += p;
        if p >= min_p {
            cand.push((u32::try_from(i).unwrap_or(0), v, p));
        }
    }
    if total <= 0.0 || !total.is_finite() || cand.is_empty() {
        return best;
    }
    if top_p < 1.0 {
        cand.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut mass = 0.0_f32;
        let mut keep = 0;
        for c in &cand {
            mass += c.2;
            keep += 1;
            if mass / total >= top_p {
                break;
            }
        }
        cand.truncate(keep);
    }
    let kept: f32 = cand.iter().map(|c| c.2).sum();
    let mut r = rng_f32(rng) * kept;
    for c in &cand {
        r -= c.2;
        if r <= 0.0 {
            return c.0;
        }
    }
    cand.last().map_or(best, |c| c.0)
}

/// The prompt side: the vocabulary and the token transcript the live KV was
/// built from, with the C path's rules for turning rendered sections into ids.
/// Model-free, so the reconcile is tested with a tiny vocabulary.
#[derive(Debug)]
struct Chat {
    vocab: Vocab,
    transcript: TokenTranscript,
    /// Reasoning level for the prompt prefix ([`Engine::set_think_mode`]).
    think: ThinkMode,
    /// The trusted, control-text span of the system prompt.
    trusted_len: usize,
    /// Whether the last [`Self::build_prompt`] re-opened the trailing
    /// assistant span (`Ds4Session::reopened`).
    reopened: bool,
}

impl Chat {
    fn new(vocab: Vocab) -> Self {
        Self {
            vocab,
            transcript: TokenTranscript::new(),
            think: ThinkMode::default(),
            trusted_len: 0,
            reopened: false,
        }
    }

    fn eos(&self) -> i32 {
        self.vocab.eos()
    }

    /// `ds4_tokenize_rendered_chat`.
    fn tokenize_rendered(&self, text: &str) -> Vec<i32> {
        self.vocab.tokenize_rendered_chat(text)
    }

    /// The level's effort preamble (`Ds4Model::append_effort_prefix`).
    fn append_effort_prefix(&self, out: &mut Vec<i32>, think: ThinkMode) {
        if think == ThinkMode::Low {
            if crate::engine::injects_low_preamble(think, MODEL_NAME) {
                out.extend(self.tokenize_rendered(crate::engine::THINK_LOW_PREFIX));
            }
            self.vocab
                .append_think_prefix(out, Think::Level(crate::engine::THINK_LOW_EFFORT_LEVEL));
            return;
        }
        self.vocab.append_think_prefix(out, think_of(think));
    }

    /// `ds4_chat_begin` plus the effort preamble (`Ds4Model::begin_tokens`).
    fn begin_tokens(&self, think: ThinkMode) -> Vec<i32> {
        let mut out = Vec::new();
        self.vocab.chat_begin(&mut out);
        self.append_effort_prefix(&mut out, think);
        out
    }

    /// The system prompt split at `trusted_len` (`Ds4Model::append_system_text`):
    /// the trusted prefix as rendered chat, the rest as a plain system message.
    fn append_system_text(&self, out: &mut Vec<i32>, system: &str, trusted_len: usize) {
        let split = (0..=trusted_len.min(system.len()))
            .rev()
            .find(|&i| system.is_char_boundary(i))
            .unwrap_or(0);
        let (trusted, plain) = system.split_at(split);
        if wants_empty_system(trusted) {
            self.vocab.append_message(out, "system", "");
        }
        if !trusted.is_empty() {
            out.extend(self.tokenize_rendered(trusted));
        }
        if !plain.is_empty() {
            self.vocab.append_message(out, "system", plain);
        }
    }

    /// The warm walk's system tokens (`Ds4Model::build_system_tokens`).
    fn system_tokens(&self, system: &str) -> Vec<i32> {
        let mut out = self.begin_tokens(self.think);
        self.append_system_text(&mut out, system, self.trusted_len);
        out
    }

    /// A system message's delta past `prefix`, or past the opening preamble
    /// when it comes first (`Ds4Model::system_message_tokens`).
    fn system_message_tokens(&self, prefix: Option<&[i32]>, system: &str) -> Vec<i32> {
        let mut out = prefix.map_or_else(|| self.begin_tokens(self.think), <[i32]>::to_vec);
        let base = out.len();
        self.append_system_text(&mut out, system, self.trusted_len);
        out.split_off(base)
    }

    /// One message's delta (`Ds4Model::message_tokens`).
    fn message_tokens(&self, role: &str, content: &str) -> Vec<i32> {
        let mut out = Vec::new();
        self.vocab.chat_begin(&mut out);
        let base = out.len();
        self.vocab.append_message(&mut out, role, content);
        out.split_off(base)
    }

    /// `ds4_chat_append_assistant_prefix`.
    fn assistant_prefix(&self, think: ThinkMode) -> Vec<i32> {
        let mut out = Vec::new();
        self.vocab
            .append_assistant_prefix(&mut out, think_of(think));
        out
    }

    /// Drops the recorded tokens, for a change of the prompt prefix.
    fn invalidate(&mut self) {
        self.transcript = TokenTranscript::new();
        self.reopened = false;
    }

    /// `Ds4Session::reconcile` without vision: keep the spans whose text still
    /// matches, splice a `</think>` the UI closed into the held reply, and
    /// tokenize the rest.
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
                "ds4-rust reconcile: {} spans held, {} sections in, kept {keep}",
                self.transcript.spans().len(),
                keys.len(),
            );
            if let Some(k) = keys.get(keep) {
                let _ = write!(
                    s,
                    "\n  diverged at {keep}: incoming {:?} len={}",
                    k.role,
                    k.text.len()
                );
            }
            s
        });
        let close: Option<String> = self.transcript.think_close(&keys, keep).map(str::to_owned);
        self.transcript
            .truncate_spans(keep + usize::from(close.is_some()));
        let mut keep = keep;
        if let Some(close) = close {
            let tokens = self.tokenize_rendered(&close);
            let tail = usize::from(self.transcript.tokens().last() == Some(&self.eos()));
            self.transcript.splice_last_span(&close, &tokens, tail);
            keep += 1;
        }
        for (role, text) in sections.iter().skip(keep) {
            let Some(span_role) = SpanRole::from_tag(role) else {
                continue;
            };
            let mut toks = if span_role == SpanRole::System {
                self.system_message_tokens(
                    (!self.transcript.is_empty()).then(|| self.transcript.tokens()),
                    text,
                )
            } else {
                let mut toks = self.message_tokens(role, text);
                // A reply rebuilt from text ends as a sampled one does, with
                // EOS (`eos_after_assistant` holds for both DSML families).
                if span_role == SpanRole::Assistant {
                    toks.push(self.eos());
                }
                toks
            };
            if self.transcript.is_empty() {
                let mut begin = self.begin_tokens(self.think);
                begin.append(&mut toks);
                toks = begin;
            }
            self.transcript.push_span(span_role, 0, text.clone(), &toks);
        }
    }

    /// Re-opens the trailing assistant span under `think`'s prefix
    /// (`Ds4Session::reopen_last_reply`).
    fn reopen_last_reply(&mut self, think: ThinkMode) -> bool {
        let Some(last) = self.transcript.spans().last() else {
            return false;
        };
        if last.role != SpanRole::Assistant {
            return false;
        }
        let text = last.text.clone();
        let full = self.message_tokens("assistant", &text);
        let opener = self.assistant_prefix(ThinkMode::Off);
        let Some(body) = full.strip_prefix(opener.as_slice()) else {
            return false;
        };
        let mut tokens = self.assistant_prefix(think);
        tokens.extend_from_slice(body);
        let keep = self.transcript.spans().len() - 1;
        self.transcript.truncate_spans(keep);
        self.transcript
            .push_span(SpanRole::Assistant, think_span_tag(think), text, &tokens);
        true
    }

    /// This turn's prompt: the reconciled transcript and a fresh assistant
    /// prefix, or the re-opened last reply (`Ds4Session::build_prompt`).
    fn build_prompt(
        &mut self,
        transcript: &str,
        think: ThinkMode,
        continue_reply: bool,
    ) -> Vec<i32> {
        self.reconcile(transcript);
        self.reopened = continue_reply && self.reopen_last_reply(think);
        let mut prompt = self.transcript.tokens().to_vec();
        if !self.reopened {
            prompt.extend(self.assistant_prefix(think));
        }
        prompt
    }

    /// Records a sampled reply as one assistant span ending on EOS, or as
    /// more of the last one (`Ds4Session::record_reply`).
    fn record_reply(&mut self, text: String, reply: &[i32], think: ThinkMode, continued: bool) {
        if reply.is_empty() {
            return;
        }
        let prefix = if continued {
            Vec::new()
        } else {
            self.assistant_prefix(think)
        };
        let span = assistant_span_tokens(&prefix, reply, self.eos());
        if self.transcript.last_is_assistant() {
            self.transcript.extend_last_span(&text, &span);
        } else {
            self.transcript
                .push_span(SpanRole::Assistant, think_span_tag(think), text, &span);
        }
    }
}

/// The decode loop's running state, so `generate` stays readable.
#[derive(Debug, Default)]
struct Reply {
    tokens: Vec<i32>,
    text: String,
    generated: i32,
}

/// `DeepSeek` V4.1 on the pure-Rust engine: one model, one live session.
#[derive(Debug)]
pub struct Ds4RustEngine {
    model: StepperHandle,
    device: Device,
    chat: Chat,
    session: Session,
    /// The cumulative tokens of an in-progress warm walk.
    warm_tokens: Vec<i32>,
}

impl Ds4RustEngine {
    /// Opens a `DeepSeek` V4.1 GGUF with a context of `ctx` tokens on the
    /// default device: Metal on macOS unless `PLANK_DS4_RUST_CPU=1`, else
    /// the CPU. See [`Self::open_on`].
    ///
    /// # Errors
    /// When the file is not a V4.1 model this engine can load.
    pub fn open(path: &Path, ctx: u32) -> Result<Self, EngineError> {
        Self::open_on(path, ctx, None).map(|(engine, _)| engine)
    }

    /// Opens a `DeepSeek` V4.1 GGUF with a context of `ctx` tokens for a
    /// `--cpu`/`--metal`/`--cuda` choice (`None` when none was given).
    ///
    /// `PLANK_DS4_RUST_CPU=1` forces the CPU whatever the flag. Without a
    /// flag it decodes on Metal on macOS, and falls back to the CPU when the Metal
    /// stepper cannot open, returning the reason as a notice for the caller
    /// to show. `--metal` that cannot open is an error, and so is `--cuda`.
    ///
    /// # Errors
    /// When the file is not a V4.1 model this engine can load, or the
    /// requested backend is unavailable.
    pub fn open_on(
        path: &Path,
        ctx: u32,
        backend: Option<crate::config::Backend>,
    ) -> Result<(Self, Option<String>), EngineError> {
        let want = wanted_device(backend, cpu_forced())?;
        let gguf = ds4_engine::gguf::Gguf::open(path).map_err(|e| err(&e))?;
        let vocab = Vocab::from_gguf(&gguf).map_err(|e| err(&e))?;
        drop(gguf);
        if vocab.family() != Family::DeepSeek41 {
            return Err(EngineError::new(
                "the pure-Rust ds4 engine runs DeepSeek V4.1 only",
            ));
        }
        let model = Arc::new(Model::open(path, DEFAULT_CACHE_BYTES).map_err(|e| err(&e))?);
        let mut notice = None;
        if want == Device::Metal {
            match metal_stepper(&model, ctx) {
                Ok(gpu) => {
                    let mut engine = Self::with_stepper(gpu, vocab, ctx);
                    engine.device = Device::Metal;
                    return Ok((engine, None));
                }
                Err(e) if backend.is_some() => {
                    return Err(EngineError::new(format!("Metal stepper: {e}")));
                }
                Err(e) => {
                    notice = Some(format!(
                        "the Metal stepper did not open ({e}); decoding on the CPU, about 1 s a token"
                    ));
                }
            }
        }
        Ok((Self::with_stepper(model, vocab, ctx), notice))
    }

    /// An engine over any [`Stepper`]: the real model, or a scripted one.
    /// Reports [`Device::Cpu`].
    #[must_use]
    pub fn with_stepper(model: SharedStepper, vocab: Vocab, ctx: u32) -> Self {
        Self {
            model: StepperHandle(model),
            device: Device::Cpu,
            chat: Chat::new(vocab),
            session: Session::new(ctx).with_undo_steps(UNDO_STEPS),
            warm_tokens: Vec::new(),
        }
    }

    /// Where the decode steps run.
    #[must_use]
    pub fn device(&self) -> Device {
        self.device
    }

    /// The tokens the live session holds.
    #[must_use]
    pub fn session_tokens(&self) -> &[u32] {
        self.session.tokens()
    }

    /// The tokens a warm walk in progress would prefill (after
    /// `warm_reset` and `warm_append`), for probes that drive a stepper
    /// directly over plank's real prompt.
    #[must_use]
    pub fn warm_token_ids(&self) -> Vec<u32> {
        to_u32(&self.warm_tokens)
    }

    /// Drops the recorded tokens and the live KV.
    fn invalidate(&mut self) {
        self.chat.invalidate();
        self.warm_tokens.clear();
        self.session.reset();
    }

    /// Steps one token.
    fn step(&mut self, token: u32) -> Result<(), EngineError> {
        self.session
            .append(self.model.0.as_ref(), &[token])
            .map_err(|e| err(&e))
    }

    /// Rewinds the session to `n` tokens when the journal reaches that far
    /// (one replayed step included); otherwise leaves it, so the caller
    /// re-prefills with progress instead of the session doing it silently.
    fn rewind_to(&mut self, n: usize) -> Result<bool, EngineError> {
        let pos = self.session.pos();
        if n >= pos {
            return Ok(true);
        }
        if n == 0 {
            self.session.reset();
            return Ok(true);
        }
        if pos - n < self.session.undo_depth() {
            let r = self
                .session
                .truncate(self.model.0.as_ref(), n)
                .map_err(|e| err(&e))?;
            kv_debug(|| format!("ds4-rust: rewound {pos} -> {n} ({r:?})"));
            return Ok(true);
        }
        Ok(false)
    }

    /// Makes the session hold exactly `tokens`, keeping the common prefix
    /// (rewound through the journal) and evaluating the rest with progress,
    /// one token at a time or, on a stepper with a batched path, a chunk at
    /// a time. Returns `false` when `interrupt` stopped it.
    fn prefill_to(
        &mut self,
        tokens: &[u32],
        interrupt: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(EngineEvent),
    ) -> Result<bool, EngineError> {
        if tokens.len() > self.session.ctx() as usize {
            return Err(EngineError::new(format!(
                "context full: {} tokens > {}",
                tokens.len(),
                self.session.ctx()
            )));
        }
        let common = self.session.common_prefix(tokens);
        let pos = self.session.pos();
        if common < pos || (common == pos && common == tokens.len() && pos > 0) {
            // Keep a token to re-decode when nothing follows the prefix: the
            // logits of earlier positions are not stored.
            let target = if common < tokens.len() {
                common
            } else {
                common.saturating_sub(1)
            };
            if common < pos && !self.rewind_to(target)? {
                kv_debug(|| {
                    format!(
                        "ds4-rust: divergence at {common} behind a {pos}-token KV is past the journal; rebuilding"
                    )
                });
                self.session.reset();
            }
        }
        if tokens.is_empty() {
            self.session.reset();
            return Ok(true);
        }
        let base = self.session.pos();
        kv_debug(|| {
            format!(
                "ds4-rust prefill: prompt={} cached={base} prefill={}",
                tokens.len(),
                tokens.len() - base
            )
        });
        on_event(EngineEvent::Prefill(PrefillProgress::primed(
            count(base),
            count(tokens.len()),
        )));
        let start = std::time::Instant::now();
        let mut total = count(tokens.len());
        // A stepper with a batched path (Metal) takes the prompt a chunk at
        // a time; the interrupt and the progress follow the chunks.
        let chunk = self.model.0.chunk().max(1);
        for part in tokens[base..].chunks(chunk) {
            if interrupt() {
                return Ok(false);
            }
            self.session
                .append(self.model.0.as_ref(), part)
                .map_err(|e| err(&e))?;
            on_event(EngineEvent::Prefill(PrefillProgress::from_absolute(
                count(base),
                count(self.session.pos()),
                &mut total,
                start.elapsed().as_secs_f64(),
            )));
        }
        Ok(true)
    }

    /// Evaluates the think-close recovery text when the reply opened a tool
    /// call inside an unclosed `<think>` (the C path's live recovery).
    fn recover(
        &mut self,
        rec: &mut crate::engine::ThinkToolRecovery,
        reply: &mut Reply,
        max_tokens: i32,
        on_event: &mut dyn FnMut(EngineEvent),
    ) -> Result<(), EngineError> {
        if !rec.should_recover(&reply.text) {
            return Ok(());
        }
        let inject = self
            .chat
            .tokenize_rendered(crate::engine::THINK_RECOVERY_TEXT);
        let room = self.session.ctx() as usize - self.session.pos();
        let n = count(inject.len());
        if inject.is_empty() || inject.len() >= room || reply.generated + n >= max_tokens {
            rec.skipped(reply.text.len());
            return Ok(());
        }
        for &t in &inject {
            self.step(u32::try_from(t).unwrap_or(0))?;
            reply.tokens.push(t);
            reply.generated += 1;
        }
        reply.text.push_str(crate::engine::THINK_RECOVERY_TEXT);
        on_event(EngineEvent::Text(
            crate::engine::THINK_RECOVERY_TEXT.to_owned(),
        ));
        rec.injected(reply.text.len());
        Ok(())
    }

    /// Samples and evaluates up to `max_tokens` tokens after the prompt.
    fn decode(
        &mut self,
        opts: &GenerationOptions,
        max_tokens: i32,
        interrupt: &dyn Fn() -> bool,
        greedy: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(EngineEvent),
    ) -> Result<(Reply, Option<(std::time::Instant, i32)>), EngineError> {
        let eos = self.chat.eos();
        let mut rng = if opts.seed == 0 {
            DEFAULT_SEED
        } else {
            opts.seed
        };
        let mut reply = Reply::default();
        let mut utf8 = Utf8Stream::default();
        let mut recovery = opts.think_tool_recovery.then(|| {
            crate::engine::ThinkToolRecovery::new(!matches!(opts.think_mode, ThinkMode::Off))
        });
        let start = std::time::Instant::now();
        let mut steady: Option<(std::time::Instant, i32)> = None;
        while reply.generated < max_tokens {
            if steady.is_none()
                && start.elapsed().as_secs_f64() >= crate::engine::STEADY_WARMUP_SECS
            {
                steady = Some((std::time::Instant::now(), reply.generated));
            }
            if interrupt() {
                break;
            }
            let Some(logits) = self.session.logits() else {
                break;
            };
            let token = if greedy() {
                argmax(logits)
            } else {
                sample(logits, opts.temperature, opts.top_p, opts.min_p, &mut rng)
            };
            let id = i32::try_from(token).unwrap_or(i32::MAX);
            if id == eos {
                break;
            }
            self.step(token)?;
            reply.tokens.push(id);
            reply.generated += 1;
            let text = utf8.push(self.chat.vocab.token_bytes(id));
            if !text.is_empty() {
                reply.text.push_str(&text);
                on_event(EngineEvent::Text(text));
            }
            if let Some(rec) = recovery.as_mut() {
                self.recover(rec, &mut reply, max_tokens, on_event)?;
            }
        }
        let tail = utf8.flush();
        if !tail.is_empty() {
            reply.text.push_str(&tail);
            on_event(EngineEvent::Text(tail));
        }
        Ok((reply, steady))
    }
}

/// The decode rate past the warmup, or 0 when the pass never got there.
fn steady_rate(mark: Option<(std::time::Instant, i32)>, generated: i32) -> f64 {
    let Some((at, before)) = mark else {
        return 0.0;
    };
    let secs = at.elapsed().as_secs_f64();
    let n = generated - before;
    if secs > 0.0 && n > 0 {
        f64::from(n) / secs
    } else {
        0.0
    }
}

impl Engine for Ds4RustEngine {
    fn is_local(&self) -> bool {
        true
    }

    /// The journal rewinds a divergence exactly, so the agent skips fork
    /// snapshots and ladder rungs. Past the journal's depth (or below a
    /// `set_kv` point, whose journal is empty) the session rebuilds from
    /// zero, which a fork snapshot would have avoided: a sidechain longer
    /// than [`UNDO_STEPS`] costs a full re-prefill of the main conversation.
    fn kv_truncates_exactly(&self) -> bool {
        true
    }

    fn sync_to_prefix(&mut self, transcript: &str) {
        self.chat.reconcile(transcript);
        let tokens = to_u32(self.chat.transcript.tokens());
        let common = self.session.common_prefix(&tokens);
        if common < self.session.pos() {
            // Past the journal this leaves the tail; the next `generate`
            // rebuilds with progress instead of blocking here.
            if let Err(e) = self.rewind_to(common) {
                kv_debug(|| format!("ds4-rust sync_to_prefix: {e}"));
                self.session.reset();
            }
        }
    }

    fn kv_reuse_probe(&mut self, transcript: &str, think: ThinkMode) -> Option<KvReuse> {
        let prompt = to_u32(&self.chat.build_prompt(transcript, think, false));
        let common = self.session.common_prefix(&prompt);
        let pos = self.session.pos();
        let live = if common < pos && pos - common < self.session.undo_depth() {
            common
        } else {
            pos
        };
        Some(KvReuse {
            live: count(live),
            common: count(common),
        })
    }

    fn set_think_mode(&mut self, mode: ThinkMode) {
        if self.chat.think == mode {
            return;
        }
        let numeric = crate::engine::numeric_thinking_model(MODEL_NAME);
        let changed = self.chat.think.effort_prefix(numeric) != mode.effort_prefix(numeric);
        self.chat.think = mode;
        if changed {
            self.invalidate();
        }
    }

    fn set_trusted_system_prefix(&mut self, len: usize) {
        if self.chat.trusted_len == len {
            return;
        }
        self.chat.trusted_len = len;
        self.invalidate();
    }

    fn generate(
        &mut self,
        prompt: Prompt<'_>,
        opts: &GenerationOptions,
        interrupt: &dyn Fn() -> bool,
        greedy: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(EngineEvent),
    ) -> Result<GenerationStats, EngineError> {
        let tokens = self
            .chat
            .build_prompt(prompt.flat(), opts.think_mode, opts.continue_reply);
        let tokens = to_u32(&tokens);
        if !self.prefill_to(&tokens, interrupt, on_event)? {
            return Ok(GenerationStats {
                interrupted: true,
                ctx_used: count(tokens.len()),
                ..GenerationStats::default()
            });
        }
        let ctx = count(self.session.ctx() as usize);
        let (max_tokens, bound) = crate::engine::pass_budget(
            opts.n_predict,
            ctx - count(self.session.pos()),
            opts.ctx_reserve,
        );
        let start = std::time::Instant::now();
        let (reply, steady) = self.decode(opts, max_tokens, interrupt, greedy, on_event)?;
        let continued = self.chat.reopened;
        self.chat
            .record_reply(reply.text, &reply.tokens, opts.think_mode, continued);
        let interrupted = interrupt();
        let secs = start.elapsed().as_secs_f64();
        Ok(GenerationStats {
            generated: reply.generated,
            tps: if secs > 0.0 {
                f64::from(reply.generated) / secs
            } else {
                0.0
            },
            steady_tps: steady_rate(steady, reply.generated),
            ctx_used: count(self.session.pos()),
            interrupted,
            limit: crate::engine::pass_limit(reply.generated, max_tokens, bound, interrupted),
            usage: None,
            spec: crate::engine::SpecStats::default(),
            // Local engines report prefill through the event stream.
            prefill_tokens: 0,
            prefill_secs: 0.0,
        })
    }

    fn warm_reset(&mut self, system: &str) -> Result<(), EngineError> {
        self.warm_tokens = self.chat.system_tokens(system);
        Ok(())
    }

    fn warm_append(&mut self, text: Option<&str>) -> Result<(), EngineError> {
        if let Some(text) = text {
            let msg = self.chat.message_tokens("user", text);
            self.warm_tokens.extend(msg);
        }
        Ok(())
    }

    /// The trusted span and the plain remainder are tokenized by separate
    /// calls, so their boundary is a hard token boundary.
    fn splits_system_tail(&self) -> bool {
        true
    }

    fn warm_append_system(&mut self, text: &str) -> Result<(), EngineError> {
        let mut tokens = std::mem::take(&mut self.warm_tokens);
        self.chat.append_system_text(&mut tokens, text, 0);
        self.warm_tokens = tokens;
        Ok(())
    }

    fn warm_sync(&mut self, on_event: &mut dyn FnMut(EngineEvent)) -> Result<bool, EngineError> {
        let warm = to_u32(&self.warm_tokens);
        if self.session.common_prefix(&warm) >= warm.len() {
            kv_debug(|| {
                format!(
                    "ds4-rust warm: prompt={} live={} prefill=0 (already cached)",
                    warm.len(),
                    self.session.pos()
                )
            });
            return Ok(false);
        }
        // `warm_sync` takes no interrupt, so this polls the process-wide one
        // a Ctrl-C (and the TUI's Esc) raises. A stopped walk is an error,
        // not `Ok(false)`: the tier walk would otherwise checkpoint the
        // partial prefix under the tier's key. The flag is left raised for
        // the front end, which ends the launch.
        if self.prefill_to(&warm, &crate::interrupt::pending, on_event)? {
            Ok(true)
        } else {
            Err(EngineError::new("context prefill interrupted"))
        }
    }

    fn count_tokens(&self, text: &str) -> i32 {
        count(self.chat.vocab.tokenize_text(text).len())
    }

    fn ctx_size(&self) -> i32 {
        count(self.session.ctx() as usize)
    }

    fn model_name(&self) -> String {
        MODEL_NAME.to_owned()
    }

    fn get_kv(&mut self) -> Option<KVCache> {
        if self.session.pos() == 0 {
            return None;
        }
        let bytes = self.session.snapshot().ok()?;
        Some(KVCache::new(bytes, self.chat.transcript.clone()))
    }

    fn set_kv(&mut self, cache: &KVCache) -> Result<(), EngineError> {
        self.session
            .restore(self.model.0.as_ref(), cache.kv())
            .map_err(|e| err(&e))?;
        self.chat.transcript = cache.transcript().clone();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds4_engine::engram::History;
    use ds4_engine::forward::State;
    use ds4_engine::model::shape::N_VOCAB;

    /// A vocabulary with every V4.1 marker, the letters and the GPT-2 space,
    /// and no merges, so each character is one token.
    fn tiny() -> Vocab {
        let mut toks: Vec<String> = [
            "<｜begin▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "<think>",
            "</think>",
            "｜DSML｜",
            "<｜System｜>",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        for c in "abcdefghijklmnopqrstuvwxyz\u{120}\u{10a}".chars() {
            toks.push(c.to_string());
        }
        let toks: Vec<Vec<u8>> = toks.into_iter().map(String::into_bytes).collect();
        Vocab::from_parts(toks, &[], Family::DeepSeek41).expect("tiny vocab")
    }

    /// A stepper that answers a fixed script of next tokens and counts its
    /// steps. It never touches the state, which a stepper outside the crate
    /// cannot (the fields are crate-private), so snapshots are not tested
    /// through it.
    struct Scripted {
        next: Vec<u32>,
        steps: std::sync::atomic::AtomicUsize,
    }

    impl Scripted {
        fn new(next: Vec<u32>) -> Arc<Self> {
            Arc::new(Self {
                next,
                steps: std::sync::atomic::AtomicUsize::new(0),
            })
        }
        fn steps(&self) -> usize {
            self.steps.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    impl Stepper for Scripted {
        fn step(&self, _state: &mut State, _token: u32) -> ds4_engine::Result<Vec<f32>> {
            let n = self
                .steps
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut logits = vec![0.0; N_VOCAB];
            let pick = self.next.get(n).or(self.next.last()).copied().unwrap_or(1);
            logits[pick as usize] = 10.0;
            Ok(logits)
        }
        fn history(&self, _tokens: &[u32]) -> ds4_engine::Result<History> {
            Ok(History::default())
        }
    }

    /// An engine over `script`, with the prompt prefix at `Off` so the tiny
    /// vocabulary needs no effort-preamble characters.
    fn engine(script: &Arc<Scripted>) -> Ds4RustEngine {
        let stepper: SharedStepper = script.clone();
        let mut e = Ds4RustEngine::with_stepper(stepper, tiny(), 4096);
        e.set_think_mode(ThinkMode::Off);
        e
    }

    fn opts(n: i32) -> GenerationOptions {
        GenerationOptions {
            n_predict: n,
            temperature: 0.0,
            think_mode: ThinkMode::Off,
            think_tool_recovery: false,
            ..GenerationOptions::default()
        }
    }

    fn run(e: &mut Ds4RustEngine, transcript: &str, n: i32) -> (GenerationStats, String) {
        let mut text = String::new();
        let stats = e
            .generate(
                Prompt::Flat(transcript),
                &opts(n),
                &|| false,
                &|| true,
                &mut |ev| {
                    if let EngineEvent::Text(t) = ev {
                        text.push_str(&t);
                    }
                },
            )
            .expect("generate");
        (stats, text)
    }

    /// The id of a single-character token in [`tiny`].
    fn id(c: char) -> u32 {
        let v = tiny();
        let ids = v.tokenize_text(&c.to_string());
        u32::try_from(ids[0]).expect("id")
    }

    #[test]
    fn the_first_prompt_is_the_c_chat_layout() {
        let script = Scripted::new(vec![1]);
        let mut e = engine(&script);
        run(&mut e, "[user]\nab\n", 4);
        let v = tiny();
        let want: Vec<u32> = to_u32(&[v.bos, v.user])
            .into_iter()
            .chain([id('a'), id('b')])
            .chain(to_u32(&[v.assistant, v.think_end]))
            .collect();
        assert_eq!(e.session_tokens(), want.as_slice());
    }

    #[test]
    fn a_reply_is_recorded_and_the_next_turn_only_extends() {
        // The prompt is six tokens (BOS, User, a, b, Assistant, </think>); the
        // model then says "c", "d" and EOS.
        let mut steps = vec![0_u32; 5];
        steps.extend([id('c'), id('d'), 1]);
        let script = Scripted::new(steps);
        let mut e = engine(&script);
        let (stats, text) = run(&mut e, "[user]\nab\n", 16);
        assert_eq!(text, "cd");
        assert_eq!(stats.generated, 2);
        let after_first = script.steps();
        assert_eq!(after_first, 6 + 2, "prompt plus the two reply tokens");
        // The next turn renders the reply and a new user message: everything
        // recorded is kept, so only the EOS, the new message and the
        // assistant prefix are evaluated.
        run(&mut e, "[user]\nab\n[assistant]\ncd\n[user]\ne\n", 0);
        assert_eq!(script.steps() - after_first, 1 + 2 + 2);
        assert_eq!(e.chat.transcript.spans().len(), 3);
        assert_eq!(
            e.chat.transcript.tokens().last().copied(),
            Some(i32::try_from(id('e')).unwrap())
        );
    }

    #[test]
    fn a_divergence_behind_the_live_end_rewinds_through_the_journal() {
        let script = Scripted::new(vec![1]);
        let mut e = engine(&script);
        run(&mut e, "[user]\nabcdef\n", 0);
        let before = script.steps();
        // Same first span length, different last letter: diverges 3 tokens
        // behind the live end (the 'f', the assistant prefix).
        run(&mut e, "[user]\nabcdeg\n", 0);
        let replayed = script.steps() - before;
        // Rewind to the divergence (1 re-decoded step) plus 'g' and the
        // two-token assistant prefix; never a rebuild from zero.
        assert_eq!(replayed, 1 + 1 + 2);
        assert_eq!(e.session_tokens().len(), 1 + 1 + 6 + 2);
    }

    #[test]
    fn warm_and_reconcile_tokenize_the_system_prompt_identically() {
        // `warm_sync` polls the process-wide interrupt flag.
        let _guard = crate::interrupt::test_guard();
        let script = Scripted::new(vec![1]);
        let mut e = engine(&script);
        let system = "abc｜DSML｜def";
        // Through the closing bar of the marker: "abc" plus the 10-byte marker.
        e.set_trusted_system_prefix(13);
        e.warm_reset(system).unwrap();
        e.warm_append(Some("gh")).unwrap();
        assert!(e.warm_sync(&mut |_| {}).unwrap());
        let warm = e.session_tokens().to_vec();
        // The trusted span holds the DSML marker as its one vocabulary token.
        let v = tiny();
        assert!(warm.contains(&u32::try_from(v.dsml).unwrap()));
        let steps = script.steps();
        run(&mut e, "[system]\nabc｜DSML｜def\n[user]\ngh\n", 0);
        assert_eq!(&e.session_tokens()[..warm.len()], warm.as_slice());
        assert_eq!(
            script.steps() - steps,
            2,
            "only the assistant prefix is new"
        );
        assert!(!e.warm_sync(&mut |_| {}).unwrap(), "already cached");
    }

    /// The V4.1 markers plus every printable ASCII byte (space as the GPT-2
    /// `Ġ`, newline as `Ċ`), so the effort preamble tokenizes.
    fn ascii() -> Vocab {
        let mut toks: Vec<String> = [
            "<｜begin▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "<think>",
            "</think>",
            "｜DSML｜",
            "<｜System｜>",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        toks.extend(['\u{120}', '\u{10a}'].iter().map(char::to_string));
        toks.extend((b'!'..=b'~').map(|b| char::from(b).to_string()));
        let toks: Vec<Vec<u8>> = toks.into_iter().map(String::into_bytes).collect();
        Vocab::from_parts(toks, &[], Family::DeepSeek41).expect("ascii vocab")
    }

    #[test]
    fn the_default_think_level_warms_and_reconciles_identically() {
        // `warm_sync` polls the process-wide interrupt flag.
        let _guard = crate::interrupt::test_guard();
        let script = Scripted::new(vec![1]);
        let stepper: SharedStepper = script.clone();
        // No `set_think_mode`: the launch default, Medium, whose V4.1 effort
        // line opens the prompt ahead of the system text.
        let mut e = Ds4RustEngine::with_stepper(stepper, ascii(), 8192);
        let system = "You are plank.｜DSML｜ tools follow. Plain tail.";
        e.set_trusted_system_prefix("You are plank.｜DSML｜".len());
        e.warm_reset(system).unwrap();
        e.warm_append(Some("context")).unwrap();
        assert!(e.warm_sync(&mut |_| {}).unwrap());
        let warm = e.session_tokens().to_vec();
        let v = ascii();
        // One system marker only: the effort line's, reused by the system text.
        let system_id = u32::try_from(v.system).unwrap();
        assert_eq!(warm.iter().filter(|&&t| t == system_id).count(), 1);
        let steps = script.steps();
        let mut o = opts(0);
        o.think_mode = ThinkMode::Medium;
        e.generate(
            Prompt::Flat(&format!("[system]\n{system}\n[user]\ncontext\n")),
            &o,
            &|| false,
            &|| true,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(&e.session_tokens()[..warm.len()], warm.as_slice());
        assert_eq!(
            script.steps() - steps,
            2,
            "only the assistant prefix is new"
        );
    }

    #[test]
    fn a_ui_closed_think_is_spliced_ahead_of_the_eos() {
        let mut steps = vec![0_u32; 5];
        steps.extend([id('c'), 1]);
        let script = Scripted::new(steps);
        let mut e = engine(&script);
        let mut o = opts(8);
        o.think_mode = ThinkMode::Medium;
        e.generate(
            Prompt::Flat("[user]\nab\n"),
            &o,
            &|| false,
            &|| true,
            &mut |_| {},
        )
        .unwrap();
        let held = e.chat.transcript.tokens().to_vec();
        e.chat.reconcile("[user]\nab\n[assistant]\nc</think>\n");
        let v = tiny();
        let now = e.chat.transcript.tokens();
        assert_eq!(&now[..held.len() - 1], &held[..held.len() - 1]);
        assert_eq!(now[held.len() - 1], v.think_end);
        assert_eq!(now.last().copied(), Some(v.eos));
    }

    #[test]
    fn interrupting_the_prefill_reports_an_interrupted_pass() {
        let script = Scripted::new(vec![1]);
        let mut e = engine(&script);
        let stats = e
            .generate(
                Prompt::Flat("[user]\nab\n"),
                &opts(4),
                &|| true,
                &|| true,
                &mut |_| {},
            )
            .unwrap();
        assert!(stats.interrupted);
        assert_eq!(script.steps(), 0);
    }

    #[test]
    fn sync_to_prefix_drops_a_sidechain_tail() {
        let script = Scripted::new(vec![1]);
        let mut e = engine(&script);
        run(&mut e, "[user]\nab\n", 0);
        run(&mut e, "[user]\nab\n[assistant]\nc\n[user]\nde\n", 0);
        let long = e.session_tokens().len();
        e.sync_to_prefix("[user]\nab\n");
        assert!(e.session_tokens().len() < long);
        assert_eq!(e.session_tokens().len(), e.chat.transcript.tokens().len());
    }

    #[test]
    fn the_sampler_is_argmax_at_zero_temperature_and_respects_min_p() {
        let mut rng = DEFAULT_SEED;
        let logits = [0.0, 3.0, 3.0, -1.0];
        assert_eq!(sample(&logits, 0.0, 1.0, 0.0, &mut rng), 1, "first max");
        // min_p 0.5 keeps only the two tied leaders.
        for _ in 0..64 {
            let t = sample(&logits, 1.0, 1.0, 0.5, &mut rng);
            assert!(t == 1 || t == 2, "{t}");
        }
        // A tiny top_p keeps the single best (lowest id among ties).
        for _ in 0..16 {
            assert_eq!(sample(&logits, 1.0, 0.01, 0.0, &mut rng), 1);
        }
    }

    #[test]
    fn think_level_changes_only_reset_on_a_new_preamble() {
        let script = Scripted::new(vec![1]);
        let mut e = engine(&script);
        run(&mut e, "[user]\nab\n", 0);
        // On V4.1 Medium carries the `Reasoning Effort: 75` preamble, so
        // leaving Off moves the prompt prefix and drops the KV.
        e.set_think_mode(ThinkMode::Medium);
        assert!(e.session_tokens().is_empty());
        assert!(e.chat.transcript.is_empty());
    }

    #[test]
    fn an_interrupt_stops_the_warm_prefill_with_an_error() {
        let _guard = crate::interrupt::test_guard();
        let script = Scripted::new(vec![1]);
        let mut e = engine(&script);
        e.warm_reset("abc").unwrap();
        crate::interrupt::clear();
        crate::interrupt::request();
        let r = e.warm_sync(&mut |_| {});
        crate::interrupt::clear();
        assert!(r.is_err(), "a stopped walk must not read as cached");
        assert_eq!(script.steps(), 0);
        // Without the flag the same walk runs to the end.
        assert!(e.warm_sync(&mut |_| {}).unwrap());
        assert!(script.steps() > 0);
    }

    #[test]
    fn the_device_follows_the_flags() {
        use crate::config::Backend;
        let default = if cfg!(target_os = "macos") {
            Device::Metal
        } else {
            Device::Cpu
        };
        assert_eq!(wanted_device(None, false).unwrap(), default);
        assert_eq!(wanted_device(None, true).unwrap(), Device::Cpu);
        assert_eq!(
            wanted_device(Some(Backend::Cpu), false).unwrap(),
            Device::Cpu
        );
        // PLANK_DS4_RUST_CPU=1 forces the CPU over any flag.
        assert_eq!(
            wanted_device(Some(Backend::Metal), true).unwrap(),
            Device::Cpu
        );
        assert!(wanted_device(Some(Backend::Cuda), false).is_err());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn expert_slots_take_a_third_of_the_ram_within_bounds() {
        const GIB: u64 = 1 << 30;
        assert_eq!(default_expert_slots(Some(128 * GIB)), 4096);
        assert_eq!(default_expert_slots(Some(96 * GIB)), 3452);
        assert_eq!(default_expert_slots(Some(8 * GIB)), 287);
        assert_eq!(default_expert_slots(Some(GIB)), 256);
        assert_eq!(default_expert_slots(None), 1024);
    }

    #[test]
    fn model_name_matches_the_c_shape_name() {
        assert_eq!(
            crate::sysprompt::ToolSyntax::for_model_name(MODEL_NAME),
            crate::sysprompt::ToolSyntax::Dsml41
        );
    }
}
