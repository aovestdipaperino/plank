// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Inference engine abstraction.
//!
//! The C agent calls directly into the ds4 engine. Plank keeps that surface
//! behind a narrow trait so the UX layer works against any backend; a stub
//! echo engine makes the agent runnable end-to-end without a model.

use std::borrow::Cow;
use std::fmt::Debug;

/// Reasoning level requested for a generation, mirroring `ds4_think_mode`.
///
/// The engine has exactly three states — the C's `DS4_THINK_NONE` / `_HIGH` /
/// `_MAX` — and plank long exposed only the first two (an `Auto` and an `On`
/// that both mapped to `HIGH`). Today's levels are richer than the engine's
/// because the top and bottom of the range are *prompt* levels, not engine
/// levels: `Max` and `Low` are both `HIGH` at the FFI boundary, distinguished
/// by an effort preamble prepended ahead of the system prompt (see
/// [`effort_prefix`]).
///
/// `Low` is a plank extension with no C counterpart — [`THINK_LOW_PREFIX`] is
/// text plank invented, unlike [`THINK_MAX_PREFIX`], which `tests/c_parity.rs`
/// holds byte-equal to the C. Treat its effect as unverified: the model has no
/// trained response to it.
///
/// [`effort_prefix`]: ThinkMode::effort_prefix
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThinkMode {
    /// Suppress thinking: the assistant prefix opens with `</think>`.
    Off,
    /// Ordinary thinking plus the brief-reasoning preamble in
    /// [`THINK_LOW_PREFIX`]. A plank extension, not a C level. On `DeepSeek`
    /// V4.1 this is followed by a `Reasoning Effort: 25` system line
    /// ([`THINK_LOW_EFFORT_LEVEL`]), so `low` stays strictly below `medium`'s
    /// (V4.1-only, implicit) effort of 75 instead of leaving the model's
    /// numeric effort unspecified; every other family sees only the preamble.
    Low,
    /// Ordinary thinking (the C's `DS4_THINK_HIGH`). The default.
    #[default]
    Medium,
    /// Ordinary thinking plus the reasoning-effort preamble, prepended ahead of
    /// the system prompt. Needs a context of at least [`THINK_MAX_MIN_CONTEXT`].
    Max,
    /// An explicit numeric reasoning effort, `1..=100`, which only `DeepSeek`
    /// V4.1 understands (the C's `DS4_THINK_LEVEL_BASE + level`). The engine
    /// turns it into the `Reasoning Effort: N` system line
    /// [`deepseek41_effort_text`] mirrors; on any other model family a level is
    /// rejected rather than silently ignored.
    Level(u8),
}

impl ThinkMode {
    /// Every level, in increasing order of effort. Lets callers and tests
    /// enumerate the levels without restating them (and so without silently
    /// missing one that is added later).
    pub const ALL: [Self; 4] = [Self::Off, Self::Low, Self::Medium, Self::Max];

    /// The level's name, matching the C's `ds4_think_mode_name` for the two
    /// shared levels and naming `Medium` as the user types it to [`parse`].
    ///
    /// [`parse`]: ThinkMode::parse
    #[must_use]
    pub fn name(self) -> Cow<'static, str> {
        match self {
            Self::Off => Cow::Borrowed("off"),
            Self::Low => Cow::Borrowed("low"),
            Self::Medium => Cow::Borrowed("medium"),
            Self::Max => Cow::Borrowed("max"),
            // Owned, and distinct per level: this is KV-fingerprint key
            // material, so two efforts that named themselves alike would share
            // a cache built at the other's prompt.
            Self::Level(n) => {
                debug_assert!(n > 0, "Level(0) is incoherent — it means Off, not a level");
                Cow::Owned(n.to_string())
            }
        }
    }

    /// The level's name abbreviated to a fixed three columns: `off`, `low`,
    /// `med`, `max`, or a right-aligned number (`  7`, ` 25`, `100`) for an
    /// explicit numeric level.
    ///
    /// For the status footer, where every level must occupy the same width — a
    /// segment that grows and shrinks as the level changes shifts everything to
    /// its right. Prose contexts (`/think`, `/repro`) use [`name`] instead, and
    /// the KV fingerprint keys on [`name`] so this stays a display concern.
    ///
    /// [`name`]: ThinkMode::name
    #[must_use]
    pub fn short_name(self) -> Cow<'static, str> {
        match self {
            Self::Off => Cow::Borrowed("off"),
            Self::Low => Cow::Borrowed("low"),
            Self::Medium => Cow::Borrowed("med"),
            Self::Max => Cow::Borrowed("max"),
            // Right-aligned so the segment stays exactly three columns wide at
            // every level (`  7`, ` 25`, `100`); `parse` trims, so what the
            // footer shows still parses back.
            Self::Level(n) => {
                debug_assert!(n > 0, "Level(0) is incoherent — it means Off, not a level");
                Cow::Owned(format!("{n:>3}"))
            }
        }
    }

    /// Parses a level typed by the user, case-insensitively. `high` and `none`
    /// are accepted as the C's names for `Medium` and `Off`, and `med` because
    /// that is the spelling the status footer shows.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "no" => Some(Self::Off),
            "low" | "brief" => Some(Self::Low),
            "medium" | "med" | "high" | "on" => Some(Self::Medium),
            "max" | "maximum" => Some(Self::Max),
            // A numeric effort, mirroring the C's `ds4_think_mode_parse_level`:
            // digits only, `0..=100`. Zero is not a level — the C's effort text
            // is empty there — so it means `Off`, and a sign or any other
            // character is not a number at all.
            s if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) => match s.parse::<u16>() {
                Ok(0) => Some(Self::Off),
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "guarded to 1..=100 by the arm"
                )]
                Ok(n) if n <= 100 => Some(Self::Level(n as u8)),
                _ => None,
            },
            _ => None,
        }
    }

    /// Whether the assistant prefix opens a thinking block at this level
    /// (the C's `ds4_think_mode_enabled`).
    #[must_use]
    pub fn thinks(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// The effort preamble this level prepends ahead of the system prompt, or
    /// `None` when it prepends nothing.
    ///
    /// This is the single answer to "does the prompt *prefix* depend on the
    /// level", which is what decides whether a level change invalidates the
    /// token transcript and KV. `Off` and `Medium` differ only in the per-turn
    /// assistant prefix, which is re-derived every turn and never cached, so
    /// both return `None` and moving between them is free.
    ///
    /// Family-aware, exactly as [`for_display`] is, because what is emitted
    /// depends on the family: on a numeric-thinking model the *only* thing any
    /// level puts ahead of the system prompt is the C's `Reasoning Effort: N`
    /// line ([`effort_level`]), so plank's own `low` prose and the V4 `max`
    /// text are never emitted there ([`injects_low_preamble`]). Reporting them
    /// anyway would claim a prefix change between `low` and `/think 25` (which
    /// emit identical bytes) and make the `/think` context-room guard charge
    /// for prose it will not send. `numeric_family` is
    /// [`numeric_thinking_model`] of the live model name.
    ///
    /// [`for_display`]: ThinkMode::for_display
    /// [`effort_level`]: ThinkMode::effort_level
    #[must_use]
    pub fn effort_prefix(self, numeric_family: bool) -> Option<Cow<'static, str>> {
        if numeric_family {
            // The whole preamble on this family is the numeric line, for every
            // level; `Off` is thinking-disabled and carries none.
            return self
                .effort_level()
                .map(|n| Cow::Owned(deepseek41_effort_text(n)));
        }
        match self {
            Self::Off | Self::Medium => None,
            Self::Low => Some(Cow::Borrowed(THINK_LOW_PREFIX)),
            Self::Max => Some(Cow::Borrowed(THINK_MAX_PREFIX)),
            // Distinct per level, because moving between two efforts moves the
            // prompt prefix exactly as moving between two named levels does.
            // The tokens themselves come from the C on a V4.1 engine; this is
            // the change-detection key.
            Self::Level(n) => {
                debug_assert!(
                    n > 0,
                    "Level(0) is incoherent — the C returns NULL (no prefix) for it, not a level"
                );
                Some(Cow::Owned(deepseek41_effort_text(n)))
            }
        }
    }

    /// The numeric reasoning effort this level actually puts in force on a
    /// numeric-thinking family, or `None` for [`Off`], which disables thinking
    /// rather than asking for zero effort — a distinct state, not effort 0.
    ///
    /// [`Off`]: ThinkMode::Off
    #[must_use]
    pub fn effort_level(self) -> Option<u8> {
        match self {
            Self::Off => None,
            Self::Low => Some(THINK_LOW_EFFORT_LEVEL),
            Self::Medium => Some(V41_MEDIUM_EFFORT),
            Self::Max => Some(V41_MAX_EFFORT),
            Self::Level(n) => Some(n),
        }
    }

    /// The level as the status footer should *show* it: unchanged on an
    /// ordinary family, and the numeric effort in force ([`effort_level`]) on
    /// one with a native effort knob, where `low`/`med`/`max` are only plank's
    /// names for 25/75/100 and the number is what the model is actually told.
    ///
    /// Display only. [`name`] is KV-fingerprint key material and must keep one
    /// distinct name per state, so this deliberately does not touch it — the
    /// mapped value is handed to [`short_name`], which keeps its fixed three
    /// columns for a number just as for a word.
    ///
    /// [`effort_level`]: ThinkMode::effort_level
    /// [`name`]: ThinkMode::name
    /// [`short_name`]: ThinkMode::short_name
    #[must_use]
    pub fn for_display(self, numeric_family: bool) -> Self {
        if !numeric_family {
            return self;
        }
        match self.effort_level() {
            Some(n) => Self::Level(n),
            // `Off` is thinking-disabled, not effort zero: it stays `off`.
            None => self,
        }
    }
}

/// The `Reasoning Effort: N` system line a numeric level carries on `DeepSeek`
/// V4.1, byte-for-byte the C's `ds4_deepseek41_reasoning_effort_text`
/// (`refs/ds4/ds4.c`).
///
/// On a real V4.1 engine the tokens come from the C itself
/// (`ds4_chat_append_think_prefix`); this copy exists so a level has a prefix
/// to compare and a text to show without a model loaded.
/// The numeric reasoning effort `ThinkMode::Low` asks for on `DeepSeek` V4.1,
/// via the same `Reasoning Effort: N` system line a `/think 25` session would
/// get. Upstream's own example of an explicit low setting
/// (`--think-level 25`, `refs/ds4/docs/MODELS.md`), used here so `low` sits
/// strictly below `medium`'s 75 instead of being unspecified (V4.1 defaults
/// its `HIGH` mode, which `Low` maps to at the FFI boundary, to the same 75 as
/// `Medium`). On every other model family this number is inert: those
/// families' `chat_push_think_prefix` branches ignore a plain numeric level.
pub const THINK_LOW_EFFORT_LEVEL: u8 = 25;

#[must_use]
pub fn deepseek41_effort_text(level: u8) -> String {
    format!(
        "Reasoning Effort: {level} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
    )
}

/// The C's rejection of a numeric reasoning effort on a model that has no such
/// knob: `ds4_agent.c`'s message word for word, minus its `ds4-agent: ` prefix,
/// because plank's error path prefixes `plank: ` itself.
pub const THINK_LEVEL_REQUIRES_V41: &str = "--think-level requires a DeepSeek V4.1 model";

/// The single answer to "does this model have a native numeric reasoning-effort
/// knob?" — today that is `DeepSeek` V4.1 and nothing else.
///
/// Every decision that turns on the numeric-effort family goes through here,
/// rather than each site re-deriving it from [`trace_stream::syntax::ToolSyntax`]:
/// refusing `/think <n>` elsewhere ([`think_level_unsupported`]), showing the
/// effort number in the footer ([`ThinkMode::for_display`]), and suppressing
/// plank's own reasoning prose ([`injects_low_preamble`]). One predicate, so a
/// future family that gains the knob is added in exactly one place.
#[must_use]
pub fn numeric_thinking_model(model_name: &str) -> bool {
    trace_stream::syntax::ToolSyntax::for_model_name(model_name)
        == trace_stream::syntax::ToolSyntax::Dsml41
}

/// Whether `mode` is a numeric level the named model cannot honour, in which
/// case the caller must refuse rather than silently fall back to `HIGH`.
#[must_use]
pub fn think_level_unsupported(mode: ThinkMode, model_name: &str) -> bool {
    matches!(mode, ThinkMode::Level(_)) && !numeric_thinking_model(model_name)
}

/// Whether plank's own [`THINK_LOW_PREFIX`] prose should be injected ahead of
/// the system prompt for `mode` on the named model.
///
/// On a numeric-thinking family the model has a real effort dial, and the C
/// already emits `Reasoning Effort: 25` for `Low` ([`THINK_LOW_EFFORT_LEVEL`])
/// — so plank injecting *additional* invented prose on top would mangle a
/// prompt the model was trained on to say something it already says better.
/// Only families with no such dial get the preamble.
#[must_use]
pub fn injects_low_preamble(mode: ThinkMode, model_name: &str) -> bool {
    mode == ThinkMode::Low && !numeric_thinking_model(model_name)
}

/// The numeric effort `DeepSeek` V4.1 applies for the C's `HIGH` mode, which
/// [`ThinkMode::Medium`] maps to (`ds4_deepseek41_reasoning_effort_text`,
/// `refs/ds4/ds4.c`).
pub const V41_MEDIUM_EFFORT: u8 = 75;

/// The numeric effort `DeepSeek` V4.1 applies for the C's `MAX` mode, which
/// [`ThinkMode::Max`] maps to.
pub const V41_MAX_EFFORT: u8 = 100;

/// The reasoning-effort preamble `Max` prepends ahead of the system prompt,
/// byte-for-byte the C's `DS4_REASONING_EFFORT_MAX_PREFIX` (`refs/ds4/ds4.c`).
/// Checked against the C source by `tests/c_parity.rs`.
pub const THINK_MAX_PREFIX: &str = concat!(
    "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n",
    "You MUST be very thorough in your thinking and comprehensively decompose the problem to \
     resolve the root cause, rigorously stress-testing your logic against all potential paths, \
     edge cases, and adversarial scenarios.\n",
    "Explicitly write out your entire deliberation process, documenting every intermediate step, \
     considered alternative, and rejected hypothesis to ensure absolutely no assumption is left \
     unchecked.\n\n",
);

/// The brief-reasoning preamble [`ThinkMode::Low`] prepends ahead of the system
/// prompt, in the same position and by the same mechanism as
/// [`THINK_MAX_PREFIX`].
///
/// **Unlike every other model-facing string in plank, this one has no C
/// counterpart** — it is not in `refs/ds4`, so `tests/c_parity.rs` cannot check
/// it and the model was not trained on it. It is a prompt-level experiment: the
/// engine has no reasoning dial below `DS4_THINK_HIGH`, so asking for brevity in
/// text is the only lever available. Expect the model to sometimes ignore it.
/// If it proves ineffective, delete the level rather than escalating the wording.
pub const THINK_LOW_PREFIX: &str = concat!(
    "Reasoning Effort: Low. Think only as much as this task actually requires.\n",
    "Keep your deliberation short and direct: establish what is being asked, settle on an \
     approach, and act. Do not restate the problem back to yourself, enumerate alternatives you \
     have already rejected, or re-verify steps that are not in doubt.\n",
    "If a problem turns out to be genuinely hard, think for as long as it needs — this is a floor \
     on brevity, not a ceiling on care.\n\n",
);

/// Smallest context [`ThinkMode::Max`] is allowed at, the C's
/// `DS4_THINK_MAX_MIN_CONTEXT`. The model guidance recommends think-max only with at
/// least a 384K-token window; below it the preamble asks for a reasoning budget
/// the context is not meant to hold, so `/think max` is refused rather than
/// silently downgraded (the C downgrades instead — see
/// `ds4_think_mode_for_context`).
pub const THINK_MAX_MIN_CONTEXT: i32 = 393_216;

/// Sampling and length options for one generation pass.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone)]
pub struct GenerationOptions {
    /// Maximum tokens to generate; negative means unlimited.
    pub n_predict: i32,
    /// Context window size in tokens.
    pub ctx_size: i32,
    /// Sampling temperature.
    pub temperature: f32,
    /// Nucleus sampling threshold.
    pub top_p: f32,
    /// Minimum-probability sampling threshold.
    pub min_p: f32,
    /// RNG seed.
    pub seed: u64,
    /// Reasoning mode.
    pub think_mode: ThinkMode,
    /// Whether speculative decoding may run this pass (`--mtp`,
    /// `/mtp on|off`).
    ///
    /// Seeded from `engine.mtp` at startup and flipped by `/mtp`. The
    /// engine still needs a loaded support model and a temperature of 0 to
    /// speculate — this is the third condition, and the only one the user can
    /// change without restarting.
    pub mtp: bool,
    /// Recover from a tool call the model starts inside an unclosed `<think>`
    /// by force-feeding `</think>` and letting it continue (the C server's
    /// `chat_think_tool_recovery`).
    ///
    /// Off by default because it only makes sense where an in-think stanza is
    /// otherwise wasted: the caller enables it when in-think tool calls are
    /// prohibited, and leaves it off when they are dispatched as-is.
    pub think_tool_recovery: bool,
    /// Tokens to leave free at the end of the window: the pass stops this far
    /// short of it and reports [`GenLimit::Context`], so the caller still has
    /// room to compact. Zero (the default) generates to the window's last
    /// token, as before.
    pub ctx_reserve: i32,
    /// Continue the assistant message that ends the prompt rather than open
    /// a new one after it: the pass extends that message's text, under the
    /// assistant prefix `think_mode` selects. Set when a reply the window cut
    /// off resumes after compaction. An engine that cannot re-open a message
    /// ignores it and answers in a new one.
    pub continue_reply: bool,
}

impl Default for GenerationOptions {
    fn default() -> Self {
        Self {
            n_predict: -1,
            ctx_size: 0,
            temperature: 0.6,
            top_p: 0.95,
            min_p: 0.0,
            seed: 0,
            think_mode: ThinkMode::Medium,
            mtp: true,
            think_tool_recovery: false,
            ctx_reserve: 0,
            continue_reply: false,
        }
    }
}

/// The bound that ended a pass which ran out of tokens instead of stopping.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenLimit {
    /// `n_predict`, the caller's output budget.
    Predict,
    /// The context window, less [`GenerationOptions::ctx_reserve`].
    Context,
}

/// The token budget for a pass with `room` tokens left in the window, and
/// which bound sets it.
///
/// The window keeps one token spare, as every engine always has, plus
/// `reserve`. `n_predict` wins a tie: a pass that fills the caller's budget
/// exactly is the caller's limit, not the window's (the C's
/// `context_limited = generation_room < max_tokens`).
#[must_use]
pub fn pass_budget(n_predict: i32, room: i32, reserve: i32) -> (i32, GenLimit) {
    let window = (room - 1 - reserve.max(0)).max(0);
    if (0..=window).contains(&n_predict) {
        (n_predict, GenLimit::Predict)
    } else {
        (window, GenLimit::Context)
    }
}

/// The [`GenerationStats::limit`] of a pass that generated `generated` of a
/// `max` budget set by `bound`: `Some` only when it used the whole budget and
/// was not interrupted. An EOS is never counted, so a reply that ends exactly
/// on its last budgeted token still reads as stopped, not limited.
#[must_use]
pub fn pass_limit(
    generated: i32,
    max: i32,
    bound: GenLimit,
    interrupted: bool,
) -> Option<GenLimit> {
    (!interrupted && generated >= max).then_some(bound)
}

/// Progress reported by the engine while prefilling a prompt.
///
/// Both counts are relative to the cached prefix: they describe *this pass's*
/// work, not the absolute position in the prompt. A turn that reuses 8000
/// cached tokens and prefills 200 new ones reports `total == 200`, so the bar
/// spans `[0, 200]` and matches the throughput figure beside it.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, Default)]
pub struct PrefillProgress {
    /// Tokens prefilled so far in this pass (cached prefix excluded).
    pub done: i32,
    /// Total tokens this pass must prefill (cached prefix excluded).
    pub total: i32,
    /// Prefill throughput in tokens per second.
    pub tps: f64,
}

impl PrefillProgress {
    /// Build progress from an *absolute* engine position.
    ///
    /// The ds4 backend reports `cur` as the absolute position within the
    /// prompt — the cached prefix (`base`) is already included (see
    /// `ds4_cli.c:251`, which subtracts it). So `base` is a floor for the bar
    /// and the subtrahend for per-prefill throughput, never an offset to add.
    /// Both reported counts are then rebased to `base`, so the bar spans only
    /// the tokens this pass actually evaluates.
    ///
    /// `total` is taken by mutable reference and stays *absolute* because the
    /// backend can genuinely re-evaluate a few tokens the common-prefix probe
    /// counted as cached; on overshoot the estimated total grows with ~5%
    /// headroom so the bar keeps advancing instead of parking at 100%.
    /// Reaching `total` exactly is a completed prefill, not an overshoot.
    pub fn from_absolute(base: i32, cur: i32, total: &mut i32, elapsed_secs: f64) -> Self {
        let floor = base.max(0).min((*total).max(0));
        let abs_done = cur.max(floor);
        if abs_done > *total {
            *total = abs_done + ((*total) / 20).max(1);
        }
        // Only the tokens actually evaluated in this pass count toward tok/s —
        // and toward the bar.
        let done = abs_done - floor;
        let tps = if elapsed_secs > 0.0 {
            f64::from(done) / elapsed_secs
        } else {
            0.0
        };
        Self {
            done,
            total: *total - floor,
            tps,
        }
    }

    /// The priming event emitted before a turn's sync, reporting how much of
    /// the prompt the live KV already holds.
    ///
    /// `cached` and `total` are absolute prompt counts; the event reports the
    /// remainder, so a partially cached prompt starts at `done == 0` out of
    /// the tokens still to prefill — the bar must not read 100% before any
    /// work has happened. A *fully* cached prompt is the opposite case: there
    /// is no work to do, so it reports an empty (already complete) range.
    /// Clamping that one short instead would freeze the bar at 99.99% for the
    /// whole time-to-first-token with no further event ever arriving to
    /// correct it, which reads as a hung prefill (#64 follow-up).
    #[must_use]
    pub fn primed(cached: i32, total: i32) -> Self {
        let total = total.max(0);
        let remaining = (total - cached.clamp(0, total)).max(0);
        Self {
            done: 0,
            total: remaining,
            tps: 0.0,
        }
    }

    /// Whether this progress reports a finished prefill — i.e. the engine is
    /// now sampling, not prefilling. Drives the status line so a fully cached
    /// turn does not claim to be "prefilling" while it waits for the first
    /// token.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.done >= self.total
    }
}

/// How many prompt tokens the engine will *actually* reuse, given the matching
/// prefix length `common` and the live checkpoint length `pos`.
///
/// `ds4_session_common_prefix` answers "how many leading tokens match?", which
/// is **not** the same as "how many will be kept". `ds4_session_sync` reuses the
/// live KV only when the prompt *extends* the live end
/// (`prompt_len >= pos && starts_with(prompt, checkpoint)`); anything else takes
/// the reset branch and re-prefills from zero. The C is explicit about why:
/// "Extending exactly at the live end is safe; rewriting behind it is not an
/// in-place operation" — the backend still holds raw SWA rows, compressed KV
/// rows, indexer rows, and compressor frontiers for the old suffix, and a token
/// count cannot roll those back.
///
/// The case that matters is a prompt that is a strict *prefix* of the live
/// checkpoint, which `/new` and `/clear` produce: a fresh session's rendered
/// transcript is a prefix of the one it replaced. There `common` equals the full
/// prompt length while the engine silently rebuilds everything, so reporting
/// `common` primes the progress bar as complete and the ensuing multi-thousand
/// token prefill runs with no feedback at all — a hung-looking stall.
///
/// `common == pos` is the whole test: it implies both that every live token
/// matched (so `starts_with` holds) and that `prompt_len >= pos`.
#[must_use]
pub fn reusable_prefix(pos: i32, common: i32) -> i32 {
    if pos > 0 && common == pos { pos } else { 0 }
}

/// What a local engine's live KV would do with the next prompt, as reported by
/// [`Engine::kv_reuse_probe`] before the generation is issued.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvReuse {
    /// Tokens in the live checkpoint (`ds4_session_pos`).
    pub live: i32,
    /// Leading prompt tokens that match the live checkpoint
    /// (`ds4_session_common_prefix`).
    pub common: i32,
}

impl KvReuse {
    /// True when the prompt diverges *behind* the live end, so the engine's
    /// sync would rebuild from token zero (see [`reusable_prefix`]) even though
    /// the first `common` tokens are still a valid prefix. This is the case a
    /// ladder rung below `common` can rescue.
    #[must_use]
    pub fn rebuilds_from_zero(self) -> bool {
        self.common > 0 && reusable_prefix(self.live, self.common) == 0
    }
}

/// Records a line in the KV event log that `/repro` dumps carry, and appends
/// it to the file named by `PLANK_KV_DEBUG`, if set.
///
/// KV prefix reuse is the one part of the engine whose failures are silent and
/// expensive: a mismatch costs a full re-prefill and looks exactly like "the
/// model is slow today". The closure is only called when the variable is set,
/// so this costs an env lookup per turn otherwise. Diagnostic only — nothing
/// reads these files back.
///
/// Lives here rather than in the cfg-gated `ds4engine` because the KV ladder
/// (capture, selection, restore) is decided in always-compiled code and is
/// exactly as silent when it goes wrong.
pub fn kv_debug(f: impl FnOnce() -> String) {
    use std::io::Write as _;
    let line = f();
    if let Ok(path) = std::env::var("PLANK_KV_DEBUG")
        && let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
    {
        let _ = writeln!(file, "{line}");
    }
    let mut events = KV_EVENTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if events.lines.len() >= KV_EVENTS_KEPT {
        events.lines.remove(KV_EVENTS_HEAD);
        events.elided += 1;
    }
    events.lines.push_back(line);
}

/// Lines of the in-memory KV event log kept for `/repro` dumps: the first
/// [`KV_EVENTS_HEAD`] (the warm-up before the first turn) and the most recent
/// ones after them. The middle is dropped and counted.
pub const KV_EVENTS_HEAD: usize = 40;
const KV_EVENTS_KEPT: usize = 400;

struct KvEvents {
    lines: std::collections::VecDeque<String>,
    elided: usize,
}

static KV_EVENTS: std::sync::Mutex<KvEvents> = std::sync::Mutex::new(KvEvents {
    lines: std::collections::VecDeque::new(),
    elided: 0,
});

/// The recorded KV event lines, oldest first, and how many middle lines were
/// dropped to keep the log bounded.
#[must_use]
pub fn kv_events() -> (Vec<String>, usize) {
    let events = KV_EVENTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    (events.lines.iter().cloned().collect(), events.elided)
}

/// Which of two interleaved streams an event belongs to, so a front-end can
/// route the main task and a concurrent aside to different places.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsideStream {
    /// The main task's continuation.
    Main,
    /// The `/btw` aside running beside it on a fork.
    Aside,
}

/// Role of a structured chat message handed to a provider engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatRole {
    /// System / developer instructions.
    System,
    /// A human turn.
    User,
    /// A model turn.
    Assistant,
    /// A tool observation fed back to the model.
    Tool,
}

/// A tool call reconstructed from an assistant turn, carrying the synthetic
/// provider-native id that pairs it to its later tool-result message (§4.4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallRef {
    /// Provider tool-call id (`tool_call_id` for `OpenAI`, `tool_use.id` for
    /// Anthropic). Threaded through so multi-turn tool conversations are
    /// well-formed per each API's schema.
    pub id: String,
    /// Tool name as chosen by the model.
    pub name: String,
    /// Arguments as a compact JSON **object** string (never a bare scalar).
    pub arguments: String,
}

/// One structured message for a provider engine (§4.4).
#[derive(Debug, Clone)]
pub struct ChatMessage {
    /// Speaker role.
    pub role: ChatRole,
    /// Message text.
    pub content: String,
    /// For [`ChatRole::Tool`] messages: the provider tool-call id being
    /// answered, when one is available.
    pub tool_call_id: Option<String>,
    /// For [`ChatRole::Assistant`] messages: the tool calls this turn issued,
    /// each with the id its matching tool-result message echoes. Empty for
    /// turns that made no tool call.
    pub tool_calls: Vec<ToolCallRef>,
}

impl ChatMessage {
    /// Convenience constructor with no tool-call id and no tool calls.
    #[must_use]
    pub fn new(role: ChatRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            tool_call_id: None,
            tool_calls: Vec::new(),
        }
    }
}

/// A machine-readable tool definition for a provider engine (§4.3/§4.4).
#[derive(Debug, Clone)]
pub struct ToolSpec {
    /// Tool name (matches plank's dispatch table).
    pub name: String,
    /// Human-readable description sent to the provider.
    pub description: String,
    /// JSON Schema (an object schema) for the tool parameters.
    pub parameters: serde_json::Value,
}

/// Structured turn input for provider engines that set
/// [`Engine::wants_structured`]. Borrows the caller's owned buffers.
#[derive(Debug, Clone, Copy)]
pub struct StructuredTurn<'a> {
    /// The provider system prompt (never the DS4 byte-parity prompt, §4.4).
    pub system: &'a str,
    /// Conversation messages in order.
    pub messages: &'a [ChatMessage],
    /// Tool registry offered to the provider.
    pub tools: &'a [ToolSpec],
    /// The flat rendered transcript, as a fallback for engines that ignore
    /// structure (keeps [`Prompt::flat`] total).
    pub rendered: &'a str,
}

/// Speculative-decoding progress for one generation pass (`--mtp`).
///
/// Counted per speculative step, where a step drafts `draft_block` tokens and
/// commits the target model's own sampled token plus however many drafted ones
/// survived verification. All three counters are cumulative for the pass, so a
/// live readout and the end-of-turn figure are the same numbers at different
/// times.
///
/// Zeroed when speculation is off (no support model, or a temperature above 0
/// where the C does not speculate), which is what [`active`](Self::active)
/// tests: the front-ends hide the segment entirely rather than showing `1.0x`
/// for a run that never drafted anything.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SpecStats {
    /// Speculative steps taken.
    ///
    /// `i32` like every other token count here: these are per-pass counters
    /// bounded by `n_predict`, and the narrower type converts to `f64`
    /// losslessly, so the rates below need no lossy cast.
    pub steps: i32,
    /// Tokens committed across those steps (sampled + accepted drafts).
    pub committed: i32,
    /// Draft *capacity* offered across those steps: the support model's block
    /// size once per step, including steps where it proposed less than a full
    /// block or nothing at all. See [`block_fill`](Self::block_fill).
    pub drafted: i32,
}

impl SpecStats {
    /// True once a pass has actually speculated.
    #[must_use]
    pub fn active(&self) -> bool {
        self.steps > 0
    }

    /// Mean tokens committed per speculative step.
    ///
    /// 1.0 means every draft was rejected and each step committed only the
    /// token the target model sampled itself, i.e. no gain over plain decode.
    ///
    /// **This is not a wall-clock speedup.** A speculative step costs strictly
    /// more than a plain decode step — the draft proposal plus a batched
    /// verify — so 1.5 tokens per step is only a win if a verify of a block is
    /// cheaper than decoding that block one token at a time. On Metal it is
    /// not: measured end to end, `--mtp` decodes *slower* than plain decode
    /// while this figure reads well above 1.0. Report it with a per-step unit,
    /// never as `Nx`.
    #[must_use]
    pub fn tokens_per_step(&self) -> f64 {
        if self.steps > 0 {
            f64::from(self.committed) / f64::from(self.steps)
        } else {
            0.0
        }
    }

    /// Share of the offered draft *capacity* that survived verification,
    /// 0.0-1.0.
    ///
    /// The sampled token is not a draft, so it is excluded from both sides:
    /// this is `(committed - steps) / drafted`. Note that [`drafted`] counts
    /// the block size the support model *could* propose, not what it actually
    /// proposed on each step — the accept-run entry point does not report the
    /// draft length, and the C often proposes a shorter block or declines
    /// outright at its confidence gate. So this is a lower bound on the true
    /// acceptance rate, not the figure comparable with llama.cpp's: on a run
    /// where the engine's own counters said 67%, this reads 10%.
    ///
    /// [`drafted`]: Self::drafted
    #[must_use]
    pub fn block_fill(&self) -> f64 {
        if self.drafted > 0 {
            (f64::from(self.committed - self.steps) / f64::from(self.drafted)).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// Engine input, widened for provider backends (design §4.4).
///
/// Local engines ([`EchoEngine`], the ds4 engine, the remote ds4 client) only
/// ever read [`Prompt::Flat`] — the exact `render_transcript` bytes, preserving
/// byte parity. Provider engines read [`Prompt::Structured`].
#[derive(Debug, Clone, Copy)]
pub enum Prompt<'a> {
    /// The flattened transcript text, as historically passed to `generate`.
    Flat(&'a str),
    /// Structured messages + tool registry for a provider backend.
    Structured(&'a StructuredTurn<'a>),
}

impl<'a> Prompt<'a> {
    /// The flat transcript bytes, regardless of variant. For a structured turn
    /// this is the pre-rendered fallback string.
    #[must_use]
    pub fn flat(&self) -> &'a str {
        match self {
            Prompt::Flat(s) => s,
            Prompt::Structured(t) => t.rendered,
        }
    }
}

/// Events streamed by [`Engine::generate`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone)]
pub enum EngineEvent {
    /// Prefill progress update.
    Prefill(PrefillProgress),
    /// A piece of generated text (may split UTF-8 across pieces).
    Text(String),
    /// A human-facing note the front-end should surface alongside progress
    /// (e.g. why the system-prompt cache is being rebuilt). May be multi-line.
    Notice(String),
    /// Cumulative speculative-decoding counters, emitted per step while
    /// `--mtp` is speculating. Front-ends that do not show them ignore it.
    Spec(SpecStats),
}

/// Per-pass token accounting reported by an online provider. Local engines do
/// not populate this (there is no billed usage to report); providers fill it
/// from the API's `usage` block so the agent can tally `/usage` across a session.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TokenUsage {
    /// Prompt tokens billed this pass (for Anthropic, the *uncached* remainder;
    /// the cache figures below are reported separately).
    pub input_tokens: i32,
    /// Completion tokens generated this pass.
    pub output_tokens: i32,
    /// Prompt tokens served from the provider's cache this pass (0 when the
    /// provider does not report caching, e.g. OpenAI-compatible gateways).
    pub cache_read_tokens: i32,
    /// Prompt tokens written to the provider's cache this pass (0 when none).
    pub cache_write_tokens: i32,
}

impl TokenUsage {
    /// Accumulates another pass's usage into this running total.
    pub fn add(&mut self, other: TokenUsage) {
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.cache_read_tokens = self
            .cache_read_tokens
            .saturating_add(other.cache_read_tokens);
        self.cache_write_tokens = self
            .cache_write_tokens
            .saturating_add(other.cache_write_tokens);
    }
}

/// Seconds a phase must run before its rate is treated as representative.
///
/// Shared by generation (measured in the engine loop) and prefill (measured
/// from the progress event stream) so both mean the same thing by "steady".
pub const STEADY_WARMUP_SECS: f64 = 2.0;

/// Tokens produced *after* `mark` over the time since it, or 0 when there is no
/// mark yet or nothing has been produced since.
///
/// The mark is `(instant, count)` at the moment a phase genuinely began — for
/// decoding, the first token out. Rates measured from anything earlier fold the
/// phases together: a live figure anchored at the start of a `generate` call
/// divides the token count by decode time *plus* prefill time *plus* the
/// time-to-first-token, which reads far below the real decode rate on a long
/// prompt and only creeps up as the pass runs.
///
/// One token is no rate, so a mark's own token does not count toward its
/// numerator: `count - count_at` tokens over the span they actually took.
#[must_use]
pub fn rate_since(mark: Option<(std::time::Instant, i32)>, count: i32) -> f64 {
    let Some((at, count_at)) = mark else {
        return 0.0;
    };
    let secs = at.elapsed().as_secs_f64();
    let tokens = count - count_at;
    if secs <= 0.0 || tokens <= 0 {
        return 0.0;
    }
    f64::from(tokens) / secs
}

/// Outcome of a generation pass.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Default)]
pub struct GenerationStats {
    /// Number of tokens generated.
    pub generated: i32,
    /// Generation throughput in tokens per second.
    pub tps: f64,
    /// Generation throughput measured only after the pass has been running for
    /// [`STEADY_WARMUP_SECS`], or 0 when it never got that far.
    ///
    /// The opening of a pass is not representative — the first token pays
    /// one-time GPU costs — so [`tps`](Self::tps) understates a long run. This
    /// is the rate to quote as "how fast does this model decode"; `tps` remains
    /// the honest wall-clock rate for the pass as a whole.
    pub steady_tps: f64,
    /// Prompt tokens prefilled this pass and the wall-clock seconds they took.
    ///
    /// Only online providers populate these: their prefill happens server-side
    /// inside the time-to-first-token, so it never surfaces as local prefill
    /// progress events. Local engines leave them at 0 and report prefill
    /// through the event stream instead.
    pub prefill_tokens: i32,
    pub prefill_secs: f64,
    /// Context tokens in use after the pass.
    pub ctx_used: i32,
    /// True when generation stopped because of an interrupt.
    pub interrupted: bool,
    /// Which budget ran out, when the pass ended on one rather than on an
    /// end-of-sequence token or an interrupt. Always `None` from the remote
    /// engines, which cannot tell.
    pub limit: Option<GenLimit>,
    /// Billed token usage for this pass, when the engine is an online provider.
    pub usage: Option<TokenUsage>,
    /// Speculative-decoding counters for this pass; zeroed when speculation
    /// was off, so the front-ends can keep showing the last speculating turn's
    /// figures rather than blanking on a turn that did not speculate.
    pub spec: SpecStats,
}

/// Engine error with a human-readable message.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug)]
pub struct EngineError {
    message: String,
    /// True when the backend does not implement the requested operation, so
    /// the caller can fall back rather than treat it as a hard failure.
    unsupported: bool,
    /// True when the engine's process died under the call and was replaced:
    /// the call's work is lost and the live session is empty (a cold
    /// session) on the next call.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "std::ops::Not::not")
    )]
    crashed: bool,
}

impl EngineError {
    /// Creates an error from any message.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            unsupported: false,
            crashed: false,
        }
    }

    /// An error for a call that lost its engine process (see
    /// [`Self::is_crashed`]).
    #[must_use]
    pub fn crashed(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            unsupported: false,
            crashed: true,
        }
    }

    /// Whether the engine process crashed under this call. A respawned
    /// engine starts from an empty session, so the caller treats the next
    /// call as one on a cold session.
    #[must_use]
    pub fn is_crashed(&self) -> bool {
        self.crashed
    }

    /// Marks an operation the engine does not implement (e.g. an engine
    /// without [`Engine::generate_aside`]); callers fall back instead of
    /// surfacing it as a failure.
    #[must_use]
    pub fn unsupported() -> Self {
        Self {
            message: "operation not supported by this engine".to_string(),
            unsupported: true,
            crashed: false,
        }
    }

    /// Whether this error signals an unimplemented operation.
    #[must_use]
    pub fn is_unsupported(&self) -> bool {
        self.unsupported
    }
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for EngineError {}

/// Narrow inference surface the agent runs against.
///
/// The transcript is plain text with the chat template already applied by the
/// caller; the engine streams events and returns final stats. `interrupt`
/// is polled between tokens so Ctrl-C can stop a generation promptly.
pub trait Engine: Debug + Send {
    /// Runs one generation pass over `transcript`, streaming events.
    ///
    /// `greedy` is polled before each token sample; while it returns true the
    /// engine samples argmax (temperature 0) regardless of `opts`, mirroring
    /// the C's `worker_sample_with_mode`. The caller derives it from the
    /// streaming parser state so tool-call stanzas are sampled deterministically.
    ///
    /// # Errors
    /// Returns [`EngineError`] when the backend fails.
    fn generate(
        &mut self,
        prompt: Prompt<'_>,
        opts: &GenerationOptions,
        interrupt: &dyn Fn() -> bool,
        greedy: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(EngineEvent),
    ) -> Result<GenerationStats, EngineError>;

    /// Whether this engine wants a [`Prompt::Structured`] input (a provider
    /// backend) rather than the flat rendered transcript. Local engines return
    /// `false`, so the agent keeps passing `Prompt::Flat` and byte parity holds.
    fn wants_structured(&self) -> bool {
        false
    }

    /// Whether the stream this engine emits carries its own `<think>` opener.
    ///
    /// The ds4 prompt ends inside an open `<think>`, so the renderer has to be
    /// told a pass starts there. An engine whose model opens its own thought
    /// block mid-stream (Gemma's `<|channel>`, translated to `<think>`) says
    /// yes, and the pass then starts in visible text.
    fn emits_think_tags(&self) -> bool {
        false
    }

    /// Whether the next `generate` truncates the live KV to the longest
    /// common token prefix on its own, keeping everything before a
    /// divergence and prefilling only the rest.
    ///
    /// The ds4 session is extend-only: a prompt diverging behind its live end
    /// rebuilds from zero, which is what fork snapshots (`get_kv` before a
    /// sidechain, `set_kv` after) and ladder rungs exist to avoid. An engine
    /// that says yes (Gemma) gains nothing from either and pays a full KV
    /// serialisation for each, so the agent skips both. `false` keeps the
    /// snapshot discipline exactly as it is.
    fn kv_truncates_exactly(&self) -> bool {
        false
    }

    /// Drops whatever the live KV holds past its common prefix with the
    /// rendered `transcript`, without prefilling anything.
    ///
    /// Called when a sidechain ends, and after `/btw`, on an engine that
    /// [`kv_truncates_exactly`](Self::kv_truncates_exactly), which takes no
    /// fork snapshot to restore: without it the session keeps the sidechain's
    /// tail until the next `generate`, and a snapshot captured in between
    /// (exit, `/checkpoint`) records that tail, which a restored Gemma session
    /// cannot truncate back through. The default does nothing.
    fn sync_to_prefix(&mut self, _transcript: &str) {}

    /// Reports how the live KV lines up with the prompt the next `generate`
    /// call will build from `transcript`, without generating anything.
    ///
    /// The agent uses it to catch a prompt that diverges *behind* the live end
    /// — the one shape `ds4_session_sync` cannot extend and instead rebuilds
    /// from zero — and to restore a ladder rung below the divergence first, so
    /// the rebuild prefills only the genuine remainder. Engines that hold no
    /// local KV return `None` and the agent does nothing.
    fn kv_reuse_probe(&mut self, _transcript: &str, _think: ThinkMode) -> Option<KvReuse> {
        None
    }

    /// Sets the reasoning level for every prompt built from now on.
    ///
    /// [`ThinkMode::Max`] prepends [`THINK_MAX_PREFIX`] ahead of the system
    /// prompt, so changing the level changes the token prefix and every cached
    /// KV prefix below it. An engine that caches tokens must drop them here —
    /// the C does the same via `ds4_session_invalidate` when `/think max`
    /// toggles the prefix in and out of the transcript.
    ///
    /// The level still travels per-generation in
    /// [`GenerationOptions::think_mode`], which drives the assistant prefix;
    /// this call is only about the prefix that sits *above* the transcript.
    /// Engines that build no prompt of their own ignore it.
    fn set_think_mode(&mut self, _mode: ThinkMode) {}

    /// Byte length of the leading span of the system prompt that is trusted
    /// control text (`sysprompt::SplitSystemPrompt::trusted_len`).
    ///
    /// A local engine tokenizes that span as *rendered chat*, so the literal
    /// `｜DSML｜` in the prompt's examples becomes the model's dedicated DSML
    /// vocabulary token instead of a spelled-out BPE sequence — what the model
    /// was trained to read, and to emit. The remainder (MCP schemas, `-sys`
    /// text) stays plain content so it cannot forge control tokens.
    ///
    /// Set once before the first prompt is built, and again whenever the system
    /// prompt is rebuilt. Engines that do not tokenize locally ignore it.
    fn set_trusted_system_prefix(&mut self, _len: usize) {}

    /// Answers a one-shot, tool-free prompt without disturbing the live
    /// generation state, then restores it exactly. Returns the aside's stats;
    /// its text is streamed via `on_event` as [`EngineEvent::Text`].
    ///
    /// Intended for a mid-generation `/btw` aside: the engine snapshots the
    /// frozen main-task KV, answers `prompt` destructively on the same
    /// session (greedy off, tool-call stanzas ignored by the caller), then
    /// restores the snapshot so the main task resumes with zero re-prefill.
    /// Restore is unconditional — an interrupted or failed aside still leaves
    /// the main session valid.
    ///
    /// # Errors
    /// The default implementation returns [`EngineError::unsupported`] so
    /// [`EchoEngine`] and remote engines need no change; callers detect it and
    /// fall back to the boundary-scheduled queue. Real engines return
    /// [`EngineError`] on a backend failure.
    fn generate_aside(
        &mut self,
        _prompt: &str,
        _opts: &GenerationOptions,
        _interrupt: &dyn Fn() -> bool,
        _on_event: &mut dyn FnMut(EngineEvent),
    ) -> Result<GenerationStats, EngineError> {
        Err(EngineError::unsupported())
    }

    /// Whether [`generate_aside`](Self::generate_aside) is really implemented
    /// (vs. the default `unsupported` stub). The worker checks this before a
    /// mid-generation `/btw` suspend so it can fall back to the boundary queue
    /// synchronously, without a throwaway aside call. Default `false`.
    fn supports_aside(&self) -> bool {
        false
    }

    /// Answers one `question` against `state` without generating any tokens.
    ///
    /// One question per call, deliberately: an earlier design answered several
    /// questions off one prefilled state by rewinding between them, which is
    /// unsound on plank's main model family (see the annotation on
    /// `Ds4Session::decide` for why). A
    /// caller with several questions about one state issues several calls; the
    /// state's tokens are unchanged between them so a real implementation can
    /// still reuse the common prefix.
    ///
    /// Implementations must not disturb the live turn session: the real one
    /// runs on a dedicated decision session, because branching the live
    /// session would rewind state guarded by the prefix fingerprints and the
    /// KV ladder (`docs/KV-CACHE.md`).
    ///
    /// # Errors
    /// The default implementation always returns [`EngineError::unsupported`].
    /// A real implementation returns [`EngineError`] on a backend failure.
    fn decide(
        &mut self,
        _state: &str,
        _question: &crate::decide::Question,
    ) -> Result<crate::decide::RawVerdict, EngineError> {
        Err(EngineError::unsupported())
    }

    /// Whether [`decide`](Self::decide) can answer on this engine. False when
    /// there is no model, or when the answer letters do not tokenize to a
    /// single token on the loaded family. Callers must fall back to their
    /// pre-existing behaviour rather than treating false as a "no" answer.
    fn supports_decide(&self) -> bool {
        false
    }

    /// Answers a one-shot, tool-free prompt on a *forked* session, leaving this
    /// one completely untouched (`docs/SESSION-CLONE-DESIGN.md` §6.1).
    ///
    /// This is the non-destructive tier above [`generate_aside`]. Where that
    /// one answers on the live session and relies on an unconditional restore
    /// to undo the damage, this forks the session first, so the main task's KV,
    /// cursor and transcript are never written to at all — an interrupted or
    /// failed aside cannot corrupt them, because it never touched them.
    ///
    /// The cost is a second full KV for the aside's lifetime. Callers gate it
    /// accordingly; the three tiers (fork, destructive-with-restore, boundary
    /// queue) each degrade cleanly into the next.
    ///
    /// # Errors
    /// The default implementation returns [`EngineError::unsupported`] so
    /// [`EchoEngine`] and remote engines fall through to [`generate_aside`].
    /// Real engines return [`EngineError`] on a backend failure, including a
    /// refusal to allocate the fork.
    fn generate_aside_forked(
        &mut self,
        _prompt: &str,
        _opts: &GenerationOptions,
        _interrupt: &dyn Fn() -> bool,
        _on_event: &mut dyn FnMut(EngineEvent),
    ) -> Result<GenerationStats, EngineError> {
        Err(EngineError::unsupported())
    }

    /// Whether [`generate_aside_forked`](Self::generate_aside_forked) is really
    /// implemented. Checked before an aside so the caller can pick the tier
    /// without a throwaway call. Default `false`.
    fn supports_forked_aside(&self) -> bool {
        false
    }

    /// Continues the main task **and** answers an aside at the same time,
    /// interleaving both at token granularity on this thread
    /// (`docs/SESSION-CLONE-DESIGN.md` §6.2).
    ///
    /// The main generation runs on the live session; the aside runs on a fork,
    /// so neither can disturb the other. Events are tagged
    /// [`AsideStream`](crate::engine::AsideStream) so a caller can route the
    /// aside to a side panel while the main task keeps flowing to the main log.
    /// Returns `(main, aside)` stats.
    ///
    /// One Metal queue means this is time-slicing: the main task does not
    /// finish sooner than it would have. What changes is that it does not
    /// *stop* — the alternative is freezing it for the whole aside.
    ///
    /// # Errors
    /// The default implementation returns [`EngineError::unsupported`] so
    /// callers fall back to the freeze/answer/resume path. Real engines return
    /// [`EngineError`] on a backend failure, including a refused fork.
    /// `on_stream_end` fires as soon as one of the two finishes, rather than
    /// when the call returns. An aside is usually done in a slice or two while
    /// the main task still has hundreds of tokens to run; without this its
    /// answer would sit unterminated on screen for the rest of the turn.
    fn generate_multiplexed(
        &mut self,
        _main_prompt: &str,
        _aside_prompt: &str,
        _opts: &GenerationOptions,
        _interrupt: &dyn Fn() -> bool,
        _on_event: &mut dyn FnMut(AsideStream, EngineEvent),
        _on_stream_end: &mut dyn FnMut(AsideStream),
    ) -> Result<(GenerationStats, GenerationStats), EngineError> {
        Err(EngineError::unsupported())
    }

    /// Whether [`generate_multiplexed`](Self::generate_multiplexed) is really
    /// implemented. Default `false`.
    fn supports_multiplexing(&self) -> bool {
        false
    }

    /// Whether [`generate_batch`](Self::generate_batch) can decode multiple
    /// sub-agent prompts in a single batched GPU pass over a shared prefix.
    fn supports_batch_fanout(&self) -> bool {
        false
    }

    /// Generates replies for `prompts` concurrently in a single batched GPU
    /// pass over their longest common token prefix. `on_event` receives
    /// `(slot_index, event)` for live prefill progress, aggregate batched
    /// tok/s speed updates, and per-slot debug mirror streaming.
    fn generate_batch(
        &mut self,
        _prompts: &[&str],
        _opts: &GenerationOptions,
        _interrupt: &dyn Fn() -> bool,
        _on_event: &mut dyn FnMut(usize, EngineEvent),
    ) -> Option<Vec<Result<(String, GenerationStats), EngineError>>> {
        None
    }

    /// Approximate token count of `text` for context accounting.
    fn count_tokens(&self, text: &str) -> i32 {
        // ~4 bytes per token is the usual rough estimate.
        i32::try_from(text.len() / 4).unwrap_or(i32::MAX)
    }

    /// Captures the live session KV, or `None` when the engine has no snapshot
    /// support (the stub echo engine, remote engines) or no live session yet.
    ///
    /// The returned cache carries the token transcript the KV was captured
    /// with, so a later [`set_kv`](Self::set_kv) resumes with the exact token
    /// buffer rather than rebuilding from text and re-prefilling.
    fn get_kv(&mut self) -> Option<crate::kvcache::KVCache> {
        None
    }

    /// Restores session KV previously captured by [`get_kv`](Self::get_kv).
    ///
    /// # Errors
    /// Returns [`EngineError`] when the engine cannot restore KV state. The
    /// default reports lack of support rather than pretending to restore.
    fn set_kv(&mut self, _cache: &crate::kvcache::KVCache) -> Result<(), EngineError> {
        Err(EngineError::new("engine does not support KV snapshots"))
    }

    /// Writes the engine's KV to `path` signed with `signature`.
    ///
    /// `Ok(true)` means written; `Ok(false)` means the engine holds no KV to
    /// save. The default routes through [`get_kv`](Self::get_kv) and the
    /// existing on-disk format, so a remote engine can override it to write
    /// on its own side of a process boundary.
    ///
    /// # Errors
    /// Returns [`EngineError`] when the file cannot be written.
    fn kv_save_to(&mut self, path: &std::path::Path, signature: &str) -> Result<bool, EngineError> {
        let Some(cache) = self.get_kv() else {
            return Ok(false);
        };
        cache
            .persist(path, signature)
            .map_err(|e| EngineError::new(format!("writing KV to {}: {e}", path.display())))?;
        Ok(true)
    }

    /// Loads `path` if its embedded signature equals `signature` and restores
    /// it through [`set_kv`](Self::set_kv).
    ///
    /// `Ok(true)` means restored; `Ok(false)` is a miss (absent, stale or
    /// corrupt file) and means prefill instead.
    ///
    /// # Errors
    /// Returns [`EngineError`] when the file was valid but the engine refused
    /// to restore it.
    fn kv_load_from(
        &mut self,
        path: &std::path::Path,
        signature: &str,
    ) -> Result<bool, EngineError> {
        let Some(cache) = crate::kvcache::KVCache::from_file(path, signature) else {
            return Ok(false);
        };
        self.set_kv(&cache)?;
        Ok(true)
    }

    /// Frees the live KV session, keeping the model open.
    ///
    /// The yield path for memory pressure: the session is anonymous and partly
    /// wired, so the kernel cannot reclaim it, while the GGUF weights are
    /// file-backed and reclaimed for free. Closing the engine would therefore
    /// trade a large certain cost for almost no gain.
    ///
    /// Must not allocate — it is called precisely when the system has no
    /// memory — and must leave the engine usable: the next `warm_sync` or
    /// `generate` recreates the session lazily.
    ///
    /// An engine may decline: it returns `true` only when the session was
    /// actually released, and `false` when it refused (for instance because
    /// the session holds state that cannot be rebuilt from text alone). A
    /// caller must not assume memory was returned.
    ///
    /// Engines holding no local KV do nothing and release nothing.
    fn release_session(&mut self) -> bool {
        false
    }

    /// Whether dropping this engine frees the GPU it occupies: the model's
    /// Metal memory and the process's model lock (`docs/ARCHITECTURE.md`,
    /// "GPU yield").
    ///
    /// The agent asks this before unloading the model so a child command can
    /// have the GPU. A local engine answers `true` only when it is the sole
    /// owner of its loaded model, since a model another session still shares
    /// stays mapped when this one goes. Engines that run nothing on this
    /// machine's GPU (the echo stub, providers, remote hosts) keep the default
    /// `false`, and the agent then leaves the command's result alone.
    fn can_release_gpu(&self) -> bool {
        false
    }

    /// An opaque description of any **activation edit** this engine applies on
    /// top of the model's own weights, used as KV-fingerprint key material
    /// (`kvtier::system_fingerprint`).
    ///
    /// Empty — the default — means "the weights alone decide the activations",
    /// which is true of every backend that does not edit the residual stream.
    /// The local engine returns a descriptor of its directional steering when
    /// a vector is loaded, because the same tokens under two steering settings
    /// prefill two different KVs, and a checkpoint keyed on the text alone
    /// would be restored under the wrong one and extended as if it matched.
    ///
    /// Must be stable for as long as the edit is: it is compared, never parsed,
    /// so any encoding works provided equal edits give equal strings.
    fn kv_variant(&self) -> String {
        String::new()
    }

    /// The FFN directional-steering scale in force, or `None` when this engine
    /// has no steering vector loaded and the setting is therefore meaningless.
    ///
    /// `Some(0.0)` is a real answer: a vector is loaded but currently inert.
    fn steering_ffn(&self) -> Option<f32> {
        None
    }

    /// Retargets FFN steering for the tokens generated from here on.
    ///
    /// Only the suffix is affected — the KV already built keeps the activations
    /// the previous scale produced — so a caller that changes this mid-session
    /// owns a prefix and a suffix that disagree, and must not leave a
    /// checkpoint behind that claims otherwise.
    ///
    /// # Errors
    /// Returns [`EngineError`] for an engine with no vector loaded, and for one
    /// that cannot retarget live.
    fn set_steering_ffn(&mut self, _scale: f32) -> Result<(), EngineError> {
        Err(EngineError::new(
            "this engine has no directional steering to set",
        ))
    }

    /// Steers along the vector in `file` at FFN scale `ffn` from here on,
    /// replacing whatever direction was loaded.
    ///
    /// The same contract as [`Engine::set_steering_ffn`]: only the suffix is
    /// affected, so the caller must drop any checkpoint that would claim the
    /// whole prefix was built under the new direction.
    ///
    /// # Errors
    /// Returns [`EngineError`] for an engine that cannot switch direction
    /// live; the caller falls back to reopening the model on it.
    fn set_steering_direction(
        &mut self,
        _file: &std::path::Path,
        _ffn: f32,
    ) -> Result<(), EngineError> {
        Err(EngineError::new(
            "this engine cannot switch steering direction live",
        ))
    }

    /// Whether this is the stand-in a GPU-yield cycle leaves in a slot whose
    /// model it unloaded (`gpuyield::UnloadedEngine`). The retry after a
    /// failed reload looks for it, wherever the slot has moved since, rather
    /// than remembering a position that a sidechain unwinding invalidates.
    fn is_gpu_placeholder(&self) -> bool {
        false
    }

    /// Begins a warm walk: resets the cumulative warm token buffer to the
    /// system prompt's tokens. No prefill happens yet.
    ///
    /// # Errors
    /// Returns [`EngineError`] when the backend cannot open a session.
    fn warm_reset(&mut self, _system: &str) -> Result<(), EngineError> {
        Ok(())
    }

    /// Appends `text` to the cumulative warm token buffer as one user message
    /// (nothing when `None`, for the system tier, whose tokens [`warm_reset`]
    /// already placed). Does **not** prefill.
    ///
    /// This must be called for *every* tier of the walk, including tiers whose
    /// KV was already restored from disk and therefore need no sync: the buffer
    /// has to describe the whole restored prefix, or the next sync would hand
    /// the backend a token buffer missing the intermediate tiers and discard
    /// the restored KV.
    ///
    /// Each tier is its own message, so a tier boundary is a clean
    /// chat-template message boundary and a snapshot taken there is a genuinely
    /// reproducible token prefix — never a mid-message split whose tokenization
    /// could shift under BPE merges. No trailing assistant prefix is appended,
    /// so the cached prefix ends exactly at the last tier and the first turn's
    /// common-prefix accounting is unperturbed (#63).
    ///
    /// [`warm_reset`]: Engine::warm_reset
    ///
    /// # Errors
    /// Returns [`EngineError`] when the backend cannot tokenize the text.
    fn warm_append(&mut self, _text: Option<&str>) -> Result<(), EngineError> {
        Ok(())
    }

    /// Whether this engine can hold a checkpoint boundary *inside* the system
    /// prompt, between its trusted control-text span and the untrusted
    /// remainder (`sysprompt::SplitSystemPrompt::trusted_len`).
    ///
    /// Off by default, and the tier planner emits no system-tail tier unless an
    /// engine says yes, so every other backend keeps the single undivided
    /// system tier it has always had.
    ///
    /// The boundary is only safe where the two halves already reach the
    /// tokenizer as separate calls — otherwise it would be a mid-message split
    /// whose tokenization could shift under BPE merges, which
    /// [`Engine::warm_append`] forbids for exactly that reason.
    fn splits_system_tail(&self) -> bool {
        false
    }

    /// Appends the system prompt's untrusted remainder to the warm buffer as a
    /// `system`-role message — the tail half of the split
    /// [`splits_system_tail`](Engine::splits_system_tail) describes.
    ///
    /// The default is the user-role append, which is wrong for a role-aware
    /// backend and harmless for the rest: no engine reaches it without first
    /// declaring the split, and the ones that never declare it are handed no
    /// tail tier to append.
    ///
    /// # Errors
    /// Returns [`EngineError`] when the backend fails to tokenize.
    fn warm_append_system(&mut self, text: &str) -> Result<(), EngineError> {
        self.warm_append(Some(text))
    }

    /// Prefills the session up to the cumulative warm buffer's end. Returns
    /// `true` when a prefill actually ran.
    ///
    /// # Errors
    /// Returns [`EngineError`] when the backend fails to prefill.
    fn warm_sync(&mut self, _on_event: &mut dyn FnMut(EngineEvent)) -> Result<bool, EngineError> {
        Ok(false)
    }

    /// Context window size in tokens.
    fn ctx_size(&self) -> i32;

    /// Human-readable model name for status displays; empty when unknown.
    fn model_name(&self) -> String {
        String::new()
    }

    /// How many sub-agent sidechains may generate against this engine at once.
    ///
    /// The default of 1 is the honest answer for every KV-backed engine: one
    /// live session means two concurrent sidechains would interleave and
    /// corrupt the shared prefix. A stateless engine — HTTP to a provider — has
    /// no such constraint and overrides this.
    ///
    /// The value is a *capability*, not a budget: the user's
    /// `agents.maxParallel` is minimised against it, so a local engine forces
    /// serial dispatch no matter what the setting says.
    ///
    /// Routing local sidechains through `EngineHost` sessions
    /// (which already do admission and round-robin scheduling) would let a
    /// KV-backed engine report more than 1; that is the seam for parallel local
    /// sub-agents, which remains future work.
    fn max_parallel(&self) -> usize {
        1
    }

    /// Whether this engine runs the model on this machine's own weights.
    ///
    /// Drives the status bar's blinking brain, so the operator can see *which*
    /// engine is working — the point being a `provider: local` sub-agent under a
    /// remote main agent, where nothing else on screen distinguishes the two.
    /// False by default: a provider or a remote host is somebody else's GPU.
    fn is_local(&self) -> bool {
        false
    }

    // ── Vision ───────────────────────────────────────────────────────────

    /// Whether this engine has a loaded vision encoder (`--vision FILE`).
    ///
    /// The `view_image` tool is advertised unconditionally in the frozen prompt
    /// (C parity), but only served when this returns `true`. Without a vision
    /// encoder, `view_image` returns the C's refusal string at call time.
    fn has_vision(&self) -> bool {
        false
    }

    /// Whether this engine has a loaded `DSpark` support model, so
    /// speculative decoding is available at all.
    ///
    /// `/mtp on` refuses when this is false: the draft support is chosen at
    /// startup (`--mtp`, `--mtp-model`) and cannot be loaded into a running
    /// engine, so promising speculation here would be a lie the footer then
    /// repeats.
    fn spec_capable(&self) -> bool {
        false
    }

    /// Encodes an image file into a [`VisionEmbedding`] the engine can append
    /// to the token transcript via [`set_pending_images`](Self::set_pending_images).
    ///
    /// # Errors
    /// Returns [`EngineError`] when the engine has no vision encoder or the
    /// image cannot be decoded. The default implementation reports lack of
    /// support, so [`EchoEngine`] and remote engines need no change.
    fn vision_encode_file(&mut self, _path: &str) -> Result<VisionEmbedding, EngineError> {
        Err(EngineError::unsupported())
    }

    /// Hands the engine the image embeddings carried by the current transcript,
    /// each paired with the section text it belongs to, so the engine can append
    /// image tokens via `ds4_chat_append_multimodal_message` during the next
    /// [`generate`](Self::generate) call.
    ///
    /// Called before every `generate` that follows a `view_image` tool result.
    /// Engines that do not support vision ignore it.
    fn set_pending_images(&mut self, _images: Vec<(String, VisionImage)>) {}
}

/// An encoded image ready to append to the token transcript.
///
/// Owned, FFI-free counterpart of the C `ds4_vision_embedding`. The float
/// `data` is a flat `[token_count × embd_dim]` row-major layout; the rest is
/// metadata the chat template needs to place the image tokens.
///
/// Identity is by `fingerprint` (a 32-byte hash of the decoded pixels), matching
/// the C's `ds4_session_vision_state_matches` — two embeddings with the same
/// fingerprint are the same image regardless of quantization drift in `data`.
#[derive(Debug, Clone)]
pub struct VisionEmbedding {
    /// Flat embedding vectors, `[token_count × embd_dim]` row-major.
    pub data: Vec<f32>,
    /// Number of visual tokens (rows in `data`).
    pub token_count: u32,
    /// Layout enum (GLM vs `DeepSeek` image token arrangement).
    pub layout: u32,
    /// Token grid dimensions the chat template uses to interleave image tokens.
    pub grid_width: u32,
    pub grid_height: u32,
    /// Original image dimensions.
    pub width: u32,
    pub height: u32,
    /// Content dimensions before padding.
    pub content_width: u32,
    pub content_height: u32,
    /// 32-byte fingerprint of the decoded pixels (the C's identity key).
    pub fingerprint: [u8; 32],
}

impl PartialEq for VisionEmbedding {
    fn eq(&self, other: &Self) -> bool {
        self.fingerprint == other.fingerprint
    }
}

impl Eq for VisionEmbedding {}

/// An image file's encoding paired with its path, carried by [`Message`].
#[derive(Debug, Clone)]
pub struct VisionImage {
    /// The path the model spelled in the `view_image` call.
    pub path: String,
    /// The encoded embedding.
    pub embedding: VisionEmbedding,
}

impl PartialEq for VisionImage {
    fn eq(&self, other: &Self) -> bool {
        self.path == other.path && self.embedding == other.embedding
    }
}

impl Eq for VisionImage {}

/// Text force-fed to close an unclosed `<think>` before the model retries a
/// tool call. Matches the C server's injection byte for byte.
pub const THINK_RECOVERY_TEXT: &str = "</think>\n\n";

/// Decides when a generation loop should force-close an unclosed `<think>`
/// because the model started a tool call inside it.
///
/// Port of the policy half of `chat_think_tool_recovery`. Waiting for a
/// `</think>` that never comes stalls the turn: the stanza is never scanned as
/// executable and gets dropped at parse time. Rather than rewrite sampled
/// context, recover *forward* — feed `</think>` plus a blank line and let the
/// model continue. Measured on the real model, that position predicts a fresh
/// stanza opening so strongly that the call restarts cleanly on the executable
/// side of the close. Re-emitting the stanza opening as well is
/// counterproductive: with the dangling opening right before the close and a
/// forced copy right after it, the model reads the call as already made and
/// ends the turn. The dangling opening stays harmlessly inside reasoning.
///
/// The caller owns the actual injection (tokenizing and evaluating
/// [`THINK_RECOVERY_TEXT`], and checking it has the budget to do so); this type
/// only tracks think state and answers [`should_recover`](Self::should_recover).
#[derive(Debug)]
pub struct ThinkToolRecovery {
    inside: bool,
    /// Offset into the accumulated text where the next scan starts. Held back
    /// by [`trace_stream::dsml::TOOL_START_SCAN_HOLD`] so an opening split across
    /// future tokens is still seen from its first byte.
    scan_from: usize,
}

impl ThinkToolRecovery {
    /// Starts a tracker. `inside` is whether the prompt's assistant prefix
    /// already opened a thinking block.
    #[must_use]
    pub fn new(inside: bool) -> Self {
        Self {
            inside,
            scan_from: 0,
        }
    }

    /// True when the model is currently inside an unclosed `<think>`.
    #[must_use]
    pub fn inside_think(&self) -> bool {
        self.inside
    }

    /// Re-examines the accumulated reply and reports whether to inject now.
    ///
    /// Call after every decoded token with the whole reply so far; detection
    /// works on accumulated text, so the marker's tokenization does not matter.
    /// A lone `<` or a partial marker leaves decoding untouched.
    pub fn should_recover(&mut self, text: &str) -> bool {
        // `</think>` anywhere in the reply ends the block, including one the
        // model closed on its own after we decided to wait.
        if self.inside && text.contains("</think>") {
            self.inside = false;
        } else if !self.inside && text.contains("<think>") {
            // A block reopened after a close (or opened mid-reply under
            // ThinkMode::Auto) counts again.
            self.inside = !text
                .rsplit("<think>")
                .next()
                .unwrap_or("")
                .contains("</think>");
        }
        if !self.inside {
            return false;
        }
        let scan_from = self.scan_from.min(text.len());
        // Never split a UTF-8 character: the markers are multi-byte.
        let scan_from = (0..=scan_from)
            .rev()
            .find(|i| text.is_char_boundary(*i))
            .unwrap_or(0);
        if trace_stream::dsml::find_tool_start(&text[scan_from..]).is_none() {
            self.scan_from = text
                .len()
                .saturating_sub(trace_stream::dsml::TOOL_START_SCAN_HOLD);
            return false;
        }
        true
    }

    /// Records a completed injection: thinking is closed and the scan resumes
    /// past the marker that triggered it. `text_len` is the length of the
    /// accumulated reply *including* the appended [`THINK_RECOVERY_TEXT`].
    pub fn injected(&mut self, text_len: usize) {
        self.scan_from = text_len;
        self.inside = false;
    }

    /// Records that the caller could not recover here (no context or token
    /// budget). The stream is left as generated for the parse-time fallback;
    /// skipping past the marker stops the scan retrying it every token.
    pub fn skipped(&mut self, text_len: usize) {
        self.scan_from = text_len;
    }
}

/// Incremental UTF-8 decoder for byte-level token streams.
///
/// Byte-level BPE tokenizers split multi-byte characters (emoji, CJK) across
/// tokens; decoding each token independently mangles them into replacement
/// characters. [`push`](Self::push) emits only the complete prefix and carries
/// an unfinished trailing sequence (at most 3 bytes) into the next call;
/// [`flush`](Self::flush) drains whatever remains — lossily — at end of stream.
#[derive(Debug, Default)]
pub struct Utf8Stream {
    carry: Vec<u8>,
}

impl Utf8Stream {
    /// Appends `bytes` and returns the decoded complete prefix.
    ///
    /// Genuinely invalid sequences decode to U+FFFD; only a *possibly
    /// incomplete* trailing sequence is withheld for the next call.
    pub fn push(&mut self, bytes: impl AsRef<[u8]>) -> String {
        self.carry.extend_from_slice(bytes.as_ref());
        let keep = Self::incomplete_tail_len(&self.carry);
        let split = self.carry.len() - keep;
        let out = String::from_utf8_lossy(&self.carry[..split]).into_owned();
        self.carry.drain(..split);
        out
    }

    /// Decodes any carried bytes lossily and resets the stream.
    pub fn flush(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.carry).into_owned();
        self.carry.clear();
        out
    }

    /// Length of a trailing byte run that could still become a valid UTF-8
    /// sequence once more bytes arrive; 0 when the tail is complete or
    /// already irrecoverably invalid.
    fn incomplete_tail_len(bytes: &[u8]) -> usize {
        // A lead byte sits at most 3 bytes from the end of an incomplete
        // sequence (a 4-byte sequence missing its last byte).
        let scan = bytes.len().min(3);
        for dist in 1..=scan {
            let b = bytes[bytes.len() - dist];
            if b & 0xC0 == 0x80 {
                continue; // continuation byte — keep looking for the lead
            }
            let expected = match b {
                0xC0..=0xDF => 2,
                0xE0..=0xEF => 3,
                0xF0..=0xF7 => 4,
                _ => 1, // ASCII or invalid lead: nothing to wait for
            };
            return if expected > dist { dist } else { 0 };
        }
        0
    }
}

/// Stub engine that echoes a canned reply; keeps the agent runnable without a model.
#[derive(Debug, Default)]
pub struct EchoEngine {
    ctx_size: i32,
    /// Verdicts `decide` hands back, oldest first. Empty means the capability
    /// is off, which is the default: a test that wants decisions scripts them.
    scripted_decisions: std::collections::VecDeque<crate::decide::RawVerdict>,
    /// Every state `decide` was asked about, in order, for assertions.
    decisions_asked: Vec<String>,
    /// FFN steering scale, when a test has given this engine a vector to
    /// pretend it loaded. `None` — the default — is an engine with no steering
    /// at all, which is what every backend but the local one really is.
    steering_ffn: Option<f32>,
    /// Set when [`Engine::set_steering_ffn`] should fail, standing in for the
    /// C's refusal on a distributed session.
    steering_refuses: bool,
}

impl EchoEngine {
    /// Creates an echo engine with the given context size.
    #[must_use]
    pub fn new(ctx_size: i32) -> Self {
        Self {
            ctx_size,
            scripted_decisions: std::collections::VecDeque::default(),
            decisions_asked: Vec::default(),
            steering_ffn: None,
            steering_refuses: false,
        }
    }

    /// Gives this engine a loaded steering vector at `scale`, so the `/steer`
    /// paths are exercised without a model.
    pub fn script_steering(&mut self, scale: f32) {
        self.steering_ffn = Some(scale);
    }

    /// Makes the next [`Engine::set_steering_ffn`] fail, as the C does for a
    /// distributed session.
    pub fn script_steering_refusal(&mut self) {
        self.steering_refuses = true;
    }

    /// Queues the verdicts `decide` will return, one per question asked.
    /// Scripting any verdict turns [`Engine::supports_decide`] on.
    pub fn script_decisions(&mut self, verdicts: Vec<crate::decide::RawVerdict>) {
        self.scripted_decisions = verdicts.into();
    }

    /// The states `decide` was asked about, in call order.
    #[must_use]
    pub fn decisions_asked(&self) -> Vec<String> {
        self.decisions_asked.clone()
    }
}

impl Engine for EchoEngine {
    fn steering_ffn(&self) -> Option<f32> {
        self.steering_ffn
    }

    fn set_steering_ffn(&mut self, scale: f32) -> Result<(), EngineError> {
        if self.steering_ffn.is_none() {
            return Err(EngineError::new(
                "this engine has no directional steering to set",
            ));
        }
        if self.steering_refuses {
            return Err(EngineError::new("the engine refused the steering change"));
        }
        self.steering_ffn = Some(scale);
        Ok(())
    }

    /// Accepts any direction while not scripted to refuse, so the live
    /// `/steer` switch is exercised without a model.
    fn set_steering_direction(
        &mut self,
        _file: &std::path::Path,
        ffn: f32,
    ) -> Result<(), EngineError> {
        if self.steering_refuses {
            return Err(EngineError::new("the engine refused the steering change"));
        }
        self.steering_ffn = Some(ffn);
        Ok(())
    }

    /// Mirrors the local engine's encoding closely enough that a test can tell
    /// two settings apart; the echo engine edits no activations of its own.
    fn kv_variant(&self) -> String {
        match self.steering_ffn {
            Some(ffn) if ffn != 0.0 => format!("steer:echo:ffn={ffn}:attn=0"),
            _ => String::new(),
        }
    }

    fn generate(
        &mut self,
        prompt: Prompt<'_>,
        _opts: &GenerationOptions,
        interrupt: &dyn Fn() -> bool,
        _greedy: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(EngineEvent),
    ) -> Result<GenerationStats, EngineError> {
        let transcript = prompt.flat();
        // Simulate a short prefill so the live progress bar is exercised even
        // without a real model.
        let total = self.count_tokens(transcript).max(1);
        for step in 1..=8 {
            if interrupt() {
                return Ok(GenerationStats {
                    interrupted: true,
                    ..GenerationStats::default()
                });
            }
            on_event(EngineEvent::Prefill(PrefillProgress {
                done: total * step / 8,
                total,
                tps: 0.0,
            }));
        }
        // The 🦀 straddles the 8-byte chunk boundary below, keeping the
        // stub honest about split multi-byte characters.
        let reply = format!(
            "(echo engine 🦀) no model loaded; transcript is {} bytes\n",
            transcript.len()
        );
        // Chunk at byte boundaries like a byte-level tokenizer would, carrying
        // split multi-byte characters across chunks via `Utf8Stream`.
        let mut utf8 = Utf8Stream::default();
        for piece in reply.as_bytes().chunks(8) {
            if interrupt() {
                return Ok(GenerationStats {
                    interrupted: true,
                    ..GenerationStats::default()
                });
            }
            let text = utf8.push(piece);
            if !text.is_empty() {
                on_event(EngineEvent::Text(text));
            }
        }
        let tail = utf8.flush();
        if !tail.is_empty() {
            on_event(EngineEvent::Text(tail));
        }
        Ok(GenerationStats {
            // Not a locally measured decode, so no steady rate.
            steady_tps: 0.0,
            generated: self.count_tokens(&reply),
            tps: 0.0,
            ctx_used: self.count_tokens(transcript),
            interrupted: false,
            limit: None,
            spec: SpecStats::default(),
            usage: None,
            prefill_tokens: 0,
            prefill_secs: 0.0,
        })
    }

    fn ctx_size(&self) -> i32 {
        self.ctx_size
    }

    fn decide(
        &mut self,
        state: &str,
        _question: &crate::decide::Question,
    ) -> Result<crate::decide::RawVerdict, EngineError> {
        if self.scripted_decisions.is_empty() {
            return Err(EngineError::unsupported());
        }
        self.decisions_asked.push(state.to_string());
        // An exhausted script is a test-authoring bug, so it fails loudly.
        // Silently repeating the last verdict would let a test pass while
        // asserting nothing.
        self.scripted_decisions
            .pop_front()
            .ok_or_else(|| EngineError::new("echo decision script exhausted"))
    }

    fn supports_decide(&self) -> bool {
        !self.scripted_decisions.is_empty()
    }
}

#[cfg(test)]
mod spec_stats_tests {
    use super::SpecStats;

    #[test]
    fn speedup_and_acceptance_exclude_the_sampled_token() {
        // 10 steps, block of 4: 10 sampled tokens are the target model's own,
        // so of 30 committed only 20 came from the 40 drafted.
        let s = SpecStats {
            steps: 10,
            committed: 30,
            drafted: 40,
        };
        assert!(
            (s.tokens_per_step() - 3.0).abs() < 1e-9,
            "{}",
            s.tokens_per_step()
        );
        assert!((s.block_fill() - 0.5).abs() < 1e-9, "{}", s.block_fill());
    }

    #[test]
    fn every_draft_rejected_reads_as_no_gain_not_as_zero() {
        // Each step commits only the sampled token: speculation bought nothing,
        // but decoding still happened, so it is 1.0 per step rather than 0.
        let s = SpecStats {
            steps: 8,
            committed: 8,
            drafted: 32,
        };
        assert!((s.tokens_per_step() - 1.0).abs() < 1e-9);
        assert!(s.block_fill().abs() < 1e-9);
        assert!(s.active(), "a pass that speculated is active even at 1.0x");
    }

    #[test]
    fn a_pass_that_never_speculated_is_inactive_and_reports_nothing() {
        let s = SpecStats::default();
        assert!(!s.active());
        // Not NaN: the front-ends format these before checking `active` in
        // some paths, and a division by zero would print "NaNx".
        assert!(s.tokens_per_step().abs() < f64::EPSILON);
        assert!(s.block_fill().abs() < f64::EPSILON);
    }

    #[test]
    fn acceptance_is_clamped_when_a_run_is_cut_short() {
        // The last step of a turn can be truncated by the token budget, so it
        // may commit against fewer drafted tokens than the block size implies.
        // The ratio must stay a percentage rather than exceeding 100%.
        let s = SpecStats {
            steps: 1,
            committed: 9,
            drafted: 4,
        };
        assert!((s.block_fill() - 1.0).abs() < 1e-9, "{}", s.block_fill());
    }
}

#[cfg(test)]
mod tests {
    use super::{
        EchoEngine, Engine, EngineError, EngineEvent, GenLimit, GenerationOptions, PrefillProgress,
        THINK_LOW_EFFORT_LEVEL, THINK_LOW_PREFIX, THINK_MAX_PREFIX, ThinkMode, ThinkToolRecovery,
        Utf8Stream, V41_MAX_EFFORT, V41_MEDIUM_EFFORT, deepseek41_effort_text,
        injects_low_preamble, numeric_thinking_model, pass_budget, pass_limit, reusable_prefix,
        think_level_unsupported,
    };

    #[cfg(feature = "serde")]
    #[test]
    fn wire_types_round_trip_through_json() {
        let opts = GenerationOptions {
            think_mode: ThinkMode::Level(25),
            ..GenerationOptions::default()
        };
        let back: GenerationOptions =
            serde_json::from_str(&serde_json::to_string(&opts).unwrap()).unwrap();
        assert_eq!(back.think_mode, ThinkMode::Level(25));
        assert_eq!(back.n_predict, opts.n_predict);

        let ev = EngineEvent::Text("héllo".to_owned());
        let back: EngineEvent = serde_json::from_str(&serde_json::to_string(&ev).unwrap()).unwrap();
        assert!(matches!(back, EngineEvent::Text(ref t) if t == "héllo"));

        let err = EngineError::unsupported();
        let back: EngineError =
            serde_json::from_str(&serde_json::to_string(&err).unwrap()).unwrap();
        assert!(back.is_unsupported());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn stats_types_round_trip_through_json() {
        let stats = super::GenerationStats {
            generated: 7,
            limit: Some(GenLimit::Context),
            usage: Some(super::TokenUsage {
                input_tokens: 1,
                output_tokens: 2,
                cache_read_tokens: 3,
                cache_write_tokens: 4,
            }),
            ..super::GenerationStats::default()
        };
        let back: super::GenerationStats =
            serde_json::from_str(&serde_json::to_string(&stats).unwrap()).unwrap();
        assert_eq!(back.generated, 7);
        assert_eq!(back.limit, Some(GenLimit::Context));
        assert_eq!(back.usage, stats.usage);

        let kv = super::KvReuse {
            live: 10,
            common: 4,
        };
        let back: super::KvReuse =
            serde_json::from_str(&serde_json::to_string(&kv).unwrap()).unwrap();
        assert_eq!((back.live, back.common), (10, 4));
    }

    #[test]
    fn pass_budget_keeps_one_token_spare_plus_the_reserve() {
        // Unlimited output: the window decides, short by one and the reserve.
        assert_eq!(pass_budget(-1, 1000, 0), (999, GenLimit::Context));
        assert_eq!(pass_budget(-1, 1000, 300), (699, GenLimit::Context));
        // The caller's budget wins while it fits, ties included.
        assert_eq!(pass_budget(500, 1000, 300), (500, GenLimit::Predict));
        assert_eq!(pass_budget(699, 1000, 300), (699, GenLimit::Predict));
        assert_eq!(pass_budget(700, 1000, 300), (699, GenLimit::Context));
        // A window already inside the reserve leaves nothing, never less.
        assert_eq!(pass_budget(-1, 100, 300), (0, GenLimit::Context));
        assert_eq!(pass_budget(0, 1000, 0), (0, GenLimit::Predict));
    }

    #[test]
    fn pass_limit_is_only_a_used_up_budget() {
        assert_eq!(
            pass_limit(699, 699, GenLimit::Context, false),
            Some(GenLimit::Context)
        );
        assert_eq!(
            pass_limit(500, 500, GenLimit::Predict, false),
            Some(GenLimit::Predict)
        );
        // An EOS before the last token, or an interrupt, is no limit.
        assert_eq!(pass_limit(698, 699, GenLimit::Context, false), None);
        assert_eq!(pass_limit(699, 699, GenLimit::Context, true), None);
    }

    #[test]
    fn an_engine_without_the_capability_reports_it_and_errors() {
        let mut e = EchoEngine::new(4096);
        assert!(!e.supports_decide(), "unscripted echo has no decisions");
        let q = crate::decide::Question::boolean("worth it?");
        let err = e.decide("some state", &q).unwrap_err();
        assert!(err.is_unsupported());
    }

    #[test]
    fn a_scripted_echo_returns_its_verdicts_in_order_and_records_the_state() {
        let yes = crate::decide::RawVerdict {
            index: 0,
            p: 0.9,
            runner_up: Some((1, 0.1)),
            abstained: false,
            letter_mass: 0.0,
        };
        let no = crate::decide::RawVerdict {
            index: 1,
            p: 0.8,
            runner_up: Some((0, 0.2)),
            abstained: false,
            letter_mass: 0.0,
        };
        let mut e = EchoEngine::new(4096);
        e.script_decisions(vec![yes, no]);
        assert!(e.supports_decide());

        let q = crate::decide::Question::boolean("worth it?");
        let first = e.decide("state one", &q).unwrap();
        assert_eq!(first.index, 0);

        let second = e.decide("state two", &q).unwrap();
        assert_eq!(second.index, 1);

        assert_eq!(e.decisions_asked(), vec!["state one", "state two"]);
    }

    #[test]
    fn a_scripted_echo_runs_dry_rather_than_repeating_its_last_answer() {
        let yes = crate::decide::RawVerdict {
            index: 0,
            p: 0.9,
            runner_up: None,
            abstained: false,
            letter_mass: 0.0,
        };
        let mut e = EchoEngine::new(4096);
        e.script_decisions(vec![yes]);
        let q = crate::decide::Question::boolean("worth it?");
        assert!(e.decide("a", &q).is_ok());
        assert!(
            e.decide("b", &q).is_err(),
            "an exhausted script must fail loudly, not answer from memory"
        );
    }

    #[test]
    fn a_scripted_echo_answers_two_separate_calls() {
        let v = crate::decide::RawVerdict {
            index: 0,
            p: 0.9,
            runner_up: None,
            abstained: false,
            letter_mass: 0.0,
        };
        let mut e = EchoEngine::new(4096);
        e.script_decisions(vec![v, v]);
        let q = crate::decide::Question::boolean("worth it?");
        let first = e.decide("state", &q).unwrap();
        let second = e.decide("state", &q).unwrap();
        assert_eq!(first.index, 0);
        assert_eq!(second.index, 0);
        assert_eq!(e.decisions_asked().len(), 2, "one prefill per question");
    }

    /// A model name the family resolver reads as `DeepSeek` V4.1 — the one
    /// family with a native numeric reasoning-effort knob.
    const V41: &str = "DeepSeek V4.1 Flash";
    /// A model name from a family with no such knob.
    const V4: &str = "DeepSeek V4 Flash";

    // A KV-backed engine holds one live session, so concurrent sidechains on it
    // would interleave and corrupt the shared prefix. 1 is the honest default.
    #[test]
    fn echo_engine_is_serial_by_default() {
        assert_eq!(EchoEngine::new(4096).max_parallel(), 1);
    }

    // The default is ordinary thinking, the level plank has always run at.
    #[test]
    fn rate_since_measures_only_the_span_after_the_mark() {
        use std::time::{Duration, Instant};
        // No mark: the phase has not started, so there is no rate to report.
        assert!((super::rate_since(None, 10) - 0.0).abs() < f64::EPSILON);
        // The mark's own token is not in the numerator — one token is no rate.
        let at = Instant::now()
            .checked_sub(Duration::from_secs(1))
            .expect("a second before now");
        assert!((super::rate_since(Some((at, 1)), 1) - 0.0).abs() < f64::EPSILON);
        // Nine tokens in the second since the mark.
        let r = super::rate_since(Some((at, 1)), 10);
        assert!((r - 9.0).abs() < 0.5, "got {r}");
        // A backwards count cannot produce a negative rate.
        assert!((super::rate_since(Some((at, 10)), 4) - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn think_mode_defaults_to_medium() {
        assert_eq!(ThinkMode::default(), ThinkMode::Medium);
        assert_eq!(GenerationOptions::default().think_mode, ThinkMode::Medium);
    }

    // The footer's segment must not change width with the level.
    #[test]
    fn think_mode_short_names_are_a_fixed_width() {
        let names: Vec<String> = ThinkMode::ALL
            .iter()
            .map(|l| l.short_name().into_owned())
            .collect();
        assert!(
            names.iter().all(|n| n.chars().count() == 3),
            "{names:?} must all be three columns wide"
        );
        // And each still parses back, since it is what the user sees and copies.
        for level in ThinkMode::ALL {
            assert_eq!(ThinkMode::parse(&level.short_name()), Some(level));
        }
    }

    #[test]
    fn think_mode_round_trips_through_its_name() {
        for level in ThinkMode::ALL {
            assert_eq!(ThinkMode::parse(&level.name()), Some(level), "{level:?}");
        }
    }

    // The numeric effort V4.1 adds, with the C's own bounds: digits only,
    // `0..=100`, and zero is `off` rather than a level (the C's effort text is
    // empty at zero).
    #[test]
    fn numeric_levels_parse_and_bound() {
        assert_eq!(ThinkMode::parse("25"), Some(ThinkMode::Level(25)));
        assert_eq!(ThinkMode::parse("0"), Some(ThinkMode::Off));
        assert_eq!(ThinkMode::parse("1"), Some(ThinkMode::Level(1)));
        assert_eq!(ThinkMode::parse("100"), Some(ThinkMode::Level(100)));
        assert_eq!(ThinkMode::parse(" 42 "), Some(ThinkMode::Level(42)));
        assert_eq!(ThinkMode::parse("101"), None);
        assert_eq!(ThinkMode::parse("-1"), None);
        assert_eq!(ThinkMode::parse("+5"), None);
        assert_eq!(ThinkMode::parse("1e2"), None);
        assert_eq!(ThinkMode::parse("99999999999999999999"), None);
        // The named levels keep working.
        assert_eq!(ThinkMode::parse("max"), Some(ThinkMode::Max));
    }

    // `name` is KV-fingerprint key material (`kvtier::system_fingerprint`,
    // `session`), so two efforts that named themselves alike would let a cache
    // built at one be reused at the other: the wrong prompt, silently.
    #[test]
    fn each_level_names_itself_distinctly_for_the_fingerprint() {
        let mut seen = std::collections::HashSet::new();
        for n in 1..=100u8 {
            assert!(seen.insert(ThinkMode::Level(n).name().to_string()), "{n}");
        }
        for m in ThinkMode::ALL {
            assert!(seen.insert(m.name().to_string()), "{m:?} collides");
        }
    }

    // And the same for the prefix, which is what decides whether a level change
    // costs a re-prefill.
    #[test]
    fn each_level_carries_a_distinct_effort_prefix() {
        let mut seen = std::collections::HashSet::new();
        for n in 1..=100u8 {
            let prefix = ThinkMode::Level(n)
                .effort_prefix(false)
                .expect("a numeric level always carries one");
            assert!(seen.insert(prefix.into_owned()), "{n}");
        }
        assert!(seen.insert(THINK_LOW_PREFIX.to_owned()));
        assert!(seen.insert(THINK_MAX_PREFIX.to_owned()));
    }

    // Right-aligned, so the footer's segment is three columns at every effort,
    // and still parses back because `parse` trims.
    #[test]
    fn numeric_short_names_stay_three_columns() {
        for n in 1..=100u8 {
            let short = ThinkMode::Level(n).short_name();
            assert_eq!(short.chars().count(), 3, "{n}: {short:?}");
            assert_eq!(ThinkMode::parse(&short), Some(ThinkMode::Level(n)));
        }
    }

    // A level thinks, like every mode but `off`.
    #[test]
    fn numeric_levels_think() {
        assert!(ThinkMode::Level(1).thinks());
        assert!(ThinkMode::Level(100).thinks());
    }

    // On DeepSeek V4.1 the C maps `Medium` (its `HIGH`) to 75 and `Max` to 100
    // (`ds4_deepseek41_reasoning_effort_text`, `refs/ds4/ds4.c:41934-41935`);
    // `append_effort_prefix` (`src/ds4engine.rs`) asks for
    // `THINK_LOW_EFFORT_LEVEL` on `Low` for the same reason. Effort must
    // strictly increase off < low < medium < max, never leaving `low`
    // unspecified (which would make it indistinguishable from — or worse,
    // higher than — `medium`).
    #[test]
    fn v41_effort_ordering_is_strictly_increasing() {
        const {
            assert!(THINK_LOW_EFFORT_LEVEL > 0, "0 means Off, not a low effort");
            assert!(
                THINK_LOW_EFFORT_LEVEL < V41_MEDIUM_EFFORT,
                "low must sit below medium"
            );
            assert!(
                V41_MEDIUM_EFFORT < V41_MAX_EFFORT,
                "medium must sit below max"
            );
        }
    }

    // The effort line mirrors `ds4_deepseek41_reasoning_effort_text`.
    #[test]
    fn the_effort_text_matches_the_c_format() {
        assert_eq!(
            deepseek41_effort_text(25),
            "Reasoning Effort: 25 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        );
    }

    // On a numeric-thinking family `low` IS `/think 25`: plank injects no prose
    // of its own there, so the two emit the same bytes and moving between them
    // must not be reported as a prefix change (which would cost a re-prefill).
    #[test]
    fn low_and_level_25_share_a_prefix_on_a_numeric_family() {
        let numeric = numeric_thinking_model(V41);
        assert!(numeric);
        assert_eq!(
            ThinkMode::Low.effort_prefix(numeric),
            ThinkMode::Level(THINK_LOW_EFFORT_LEVEL).effort_prefix(numeric),
        );
        // And on a family without the knob they genuinely differ: there `low`
        // really does emit plank's prose.
        assert_ne!(
            ThinkMode::Low.effort_prefix(false),
            ThinkMode::Level(THINK_LOW_EFFORT_LEVEL).effort_prefix(false),
        );
    }

    // The `/think` context-room guard sizes the preamble it is about to emit.
    // On a numeric family that is the one `Reasoning Effort:` line, not plank's
    // ~97-token prose — charging for the prose can wrongly refuse a level
    // change that would have fit.
    #[test]
    fn a_numeric_family_reports_no_phantom_prose_tokens() {
        let reported = ThinkMode::Low
            .effort_prefix(true)
            .expect("low carries the numeric line");
        assert_eq!(reported, deepseek41_effort_text(THINK_LOW_EFFORT_LEVEL));
        assert!(
            !reported.contains(THINK_LOW_PREFIX),
            "plank's prose must not be counted on a numeric family"
        );
        // Same for `max`, whose V4 prose is likewise never emitted there.
        assert_eq!(
            ThinkMode::Max.effort_prefix(true).as_deref(),
            Some(deepseek41_effort_text(V41_MAX_EFFORT).as_str())
        );
        // `Off` disables thinking outright, so it carries no line at all.
        assert_eq!(ThinkMode::Off.effort_prefix(true), None);
    }

    // A numeric effort is a V4.1 knob; the named levels are everyone's.
    #[test]
    fn only_a_numeric_level_is_refused_off_v41() {
        assert!(think_level_unsupported(
            ThinkMode::Level(50),
            "DeepSeek V4 Flash"
        ));
        assert!(!think_level_unsupported(
            ThinkMode::Level(50),
            "DeepSeek V4.1 Flash"
        ));
        for m in ThinkMode::ALL {
            assert!(!think_level_unsupported(m, "DeepSeek V4 Flash"), "{m:?}");
        }
    }

    // One predicate answers "does this family have a native effort knob", and
    // every feature that turns on it goes through that one predicate.
    #[test]
    fn one_predicate_identifies_the_numeric_thinking_family() {
        assert!(numeric_thinking_model(V41));
        assert!(!numeric_thinking_model(V4));
        assert!(!numeric_thinking_model("Qwen3 Coder"));
        // `think_level_unsupported` is now a thin wrapper over it, so the two
        // can never disagree about which family is which.
        for n in [1u8, 25, 75, 100] {
            assert!(!think_level_unsupported(ThinkMode::Level(n), V41));
            assert!(think_level_unsupported(ThinkMode::Level(n), V4));
        }
    }

    // CHANGE 1: on a numeric-thinking family the footer shows the effort
    // number actually in force; elsewhere it shows plank's name unchanged.
    #[test]
    fn the_footer_shows_the_effort_number_on_a_numeric_family() {
        let short = |m: ThinkMode, model: &str| {
            m.for_display(numeric_thinking_model(model))
                .short_name()
                .into_owned()
        };
        // V4.1: the numbers the model is actually told.
        assert_eq!(short(ThinkMode::Low, V41), " 25");
        assert_eq!(short(ThinkMode::Medium, V41), " 75");
        assert_eq!(short(ThinkMode::Max, V41), "100");
        assert_eq!(short(ThinkMode::Level(7), V41), "  7");
        // Thinking-disabled is a distinct state, not effort zero.
        assert_eq!(short(ThinkMode::Off, V41), "off");
        // Every other family is untouched.
        assert_eq!(short(ThinkMode::Off, V4), "off");
        assert_eq!(short(ThinkMode::Low, V4), "low");
        assert_eq!(short(ThinkMode::Medium, V4), "med");
        assert_eq!(short(ThinkMode::Max, V4), "max");
    }

    // The footer segment must not change width as the level changes, on
    // EITHER family — a segment that grows shifts everything to its right.
    #[test]
    fn the_think_segment_is_three_columns_on_both_families() {
        let mut modes: Vec<ThinkMode> = ThinkMode::ALL.to_vec();
        modes.extend((1..=100u8).map(ThinkMode::Level));
        for m in modes {
            for numeric in [false, true] {
                let short = m.for_display(numeric).short_name();
                assert_eq!(
                    short.chars().count(),
                    3,
                    "{m:?} numeric={numeric}: {short:?}"
                );
            }
        }
    }

    // Display only: mapping for the footer must never reach `name()`, which
    // keys the KV fingerprint and must stay distinct per state.
    #[test]
    fn for_display_does_not_disturb_the_fingerprint_names() {
        for m in ThinkMode::ALL {
            assert_eq!(m.name(), m.name(), "name is pure");
        }
        // `low` and `Level(25)` render alike on V4.1 but remain distinct
        // states with distinct cache keys.
        assert_ne!(ThinkMode::Low.name(), ThinkMode::Level(25).name());
        assert_eq!(
            ThinkMode::Low.for_display(true).short_name(),
            ThinkMode::Level(25).short_name()
        );
    }

    // The efforts the display maps to are the efforts the engine puts in
    // force, in strictly increasing order.
    #[test]
    fn effort_level_reports_what_is_in_force() {
        assert_eq!(ThinkMode::Off.effort_level(), None);
        assert_eq!(ThinkMode::Low.effort_level(), Some(THINK_LOW_EFFORT_LEVEL));
        assert_eq!(ThinkMode::Medium.effort_level(), Some(V41_MEDIUM_EFFORT));
        assert_eq!(ThinkMode::Max.effort_level(), Some(V41_MAX_EFFORT));
        assert_eq!(ThinkMode::Level(42).effort_level(), Some(42));
    }

    // CHANGE 2: plank's invented brief-reasoning prose is injected only where
    // the model has no effort dial of its own. On V4.1 the C's
    // `Reasoning Effort: 25` line is the whole of what `low` emits.
    #[test]
    fn the_low_preamble_is_suppressed_on_a_numeric_family() {
        assert!(!injects_low_preamble(ThinkMode::Low, V41));
        assert!(injects_low_preamble(ThinkMode::Low, V4));
        assert!(injects_low_preamble(ThinkMode::Low, "Qwen3 Coder"));
        // No other level ever carried it, on any family.
        for m in [ThinkMode::Off, ThinkMode::Medium, ThinkMode::Max] {
            assert!(!injects_low_preamble(m, V4), "{m:?}");
            assert!(!injects_low_preamble(m, V41), "{m:?}");
        }
        for n in [1u8, 25, 100] {
            assert!(!injects_low_preamble(ThinkMode::Level(n), V41));
        }
    }

    // The C's own names for the two levels it shares with us, plus the casing
    // and spacing a user actually types.
    #[test]
    fn think_mode_parses_the_c_names_and_sloppy_input() {
        assert_eq!(ThinkMode::parse("none"), Some(ThinkMode::Off));
        assert_eq!(ThinkMode::parse("high"), Some(ThinkMode::Medium));
        assert_eq!(ThinkMode::parse("  MAX "), Some(ThinkMode::Max));
        assert_eq!(ThinkMode::parse("Medium"), Some(ThinkMode::Medium));
        assert_eq!(ThinkMode::parse("more"), None);
        assert_eq!(ThinkMode::parse(""), None);
    }

    // Only `off` suppresses the thinking block; `max` and `low` think like
    // `medium` and differ only by the effort preamble on top.
    #[test]
    fn only_off_suppresses_thinking() {
        assert!(!ThinkMode::Off.thinks());
        assert!(ThinkMode::Low.thinks());
        assert!(ThinkMode::Medium.thinks());
        assert!(ThinkMode::Max.thinks());
    }

    // `low` is spelled the way the user types it, and does not collide with the
    // C's `high`/`none` aliases.
    #[test]
    fn think_mode_parses_low() {
        assert_eq!(ThinkMode::parse("low"), Some(ThinkMode::Low));
        assert_eq!(ThinkMode::parse(" BRIEF "), Some(ThinkMode::Low));
        assert_eq!(ThinkMode::Low.name(), "low");
        assert_eq!(ThinkMode::Low.short_name(), "low");
    }

    // The prefix is what decides KV invalidation, so exactly the two preamble
    // levels must report one, and the two preambles must differ.
    #[test]
    fn only_low_and_max_carry_an_effort_prefix() {
        assert_eq!(ThinkMode::Off.effort_prefix(false), None);
        assert_eq!(ThinkMode::Medium.effort_prefix(false), None);
        assert_eq!(
            ThinkMode::Low.effort_prefix(false).as_deref(),
            Some(THINK_LOW_PREFIX)
        );
        assert_eq!(
            ThinkMode::Max.effort_prefix(false).as_deref(),
            Some(THINK_MAX_PREFIX)
        );
        assert_ne!(THINK_LOW_PREFIX, THINK_MAX_PREFIX);
    }

    // Off↔Medium is free (no prefix moves); every other pair costs a re-prefill.
    // This is the property `set_think_mode` and `/think` both key on.
    #[test]
    fn effort_prefix_identifies_the_free_level_changes() {
        let changed = |a: ThinkMode, b: ThinkMode| a.effort_prefix(false) != b.effort_prefix(false);
        assert!(!changed(ThinkMode::Off, ThinkMode::Medium));
        assert!(changed(ThinkMode::Medium, ThinkMode::Low));
        assert!(changed(ThinkMode::Low, ThinkMode::Max));
        assert!(changed(ThinkMode::Off, ThinkMode::Low));
    }

    // The preamble must be plain text with no role wrapper or DSML control
    // string: it is tokenized as rendered chat and sits ahead of the system
    // message, so a stray marker would land outside any role.
    #[test]
    fn think_low_prefix_is_bare_prose() {
        assert!(!THINK_LOW_PREFIX.contains('｜'), "no DSML control markers");
        assert!(!THINK_LOW_PREFIX.contains("<think>"));
        assert!(
            THINK_LOW_PREFIX.ends_with("\n\n"),
            "must separate itself from the system prompt that follows"
        );
        // No indentation leaked in from the source literal's continuations.
        assert!(
            !THINK_LOW_PREFIX.lines().any(|l| l.starts_with(' ')),
            "leading whitespace in model-facing text: {THINK_LOW_PREFIX:?}"
        );
    }

    // The trigger: a complete stanza opening while thinking is still open.
    #[test]
    fn think_recovery_fires_on_a_stanza_opened_inside_think() {
        let mut r = ThinkToolRecovery::new(true);
        assert!(!r.should_recover("let me check the file"));
        assert!(r.should_recover(
            "let me check the file<｜DSML｜tool_calls><｜DSML｜invoke name=\"read\">"
        ));
    }

    // A partial marker must not force a close: the C explicitly keeps decoding
    // until the opening is complete.
    #[test]
    fn think_recovery_ignores_partial_markers() {
        let mut r = ThinkToolRecovery::new(true);
        assert!(!r.should_recover("thinking <"));
        assert!(!r.should_recover("thinking <｜DSML｜tool_call"));
        assert!(!r.should_recover("thinking <｜DSML｜invoke name=\"read\">"));
    }

    // Detection is on accumulated text, so an opening split across tokens is
    // still seen — the scan window is held back past the longest opening.
    #[test]
    fn think_recovery_sees_an_opening_split_across_tokens() {
        let mut r = ThinkToolRecovery::new(true);
        let mut text = String::new();
        let full = format!("{}<｜DSML｜tool_calls>", "reasoning ".repeat(40));
        let mut fired = false;
        for c in full.chars() {
            text.push(c);
            if r.should_recover(&text) {
                fired = true;
                break;
            }
        }
        assert!(fired, "the opening must be detected across many pushes");
        assert_eq!(
            text, full,
            "it must fire exactly when the opening completes"
        );
    }

    // Outside thinking there is nothing to recover: a normal stanza is already
    // on the executable side.
    #[test]
    fn think_recovery_is_inert_outside_think() {
        let mut r = ThinkToolRecovery::new(false);
        assert!(!r.should_recover("<｜DSML｜tool_calls>"));

        let mut closed = ThinkToolRecovery::new(true);
        assert!(!closed.should_recover("done</think>"));
        assert!(!closed.inside_think());
        assert!(!closed.should_recover("done</think><｜DSML｜tool_calls>"));
    }

    // After an injection thinking is closed, so a stanza that continues past
    // the forced close does not trigger a second one.
    #[test]
    fn think_recovery_does_not_re_fire_after_injecting() {
        let mut r = ThinkToolRecovery::new(true);
        let mut text = "hmm<｜DSML｜tool_calls>".to_owned();
        assert!(r.should_recover(&text));
        text.push_str(super::THINK_RECOVERY_TEXT);
        r.injected(text.len());
        assert!(!r.inside_think());
        text.push_str("<｜DSML｜tool_calls><｜DSML｜invoke name=\"read\">");
        assert!(!r.should_recover(&text));
    }

    // No budget to recover: the marker is skipped rather than retried on every
    // subsequent token, and thinking stays open for the parse-time fallback.
    #[test]
    fn think_recovery_skip_does_not_retry_the_same_marker() {
        let mut r = ThinkToolRecovery::new(true);
        let text = "hmm<｜DSML｜tool_calls>".to_owned();
        assert!(r.should_recover(&text));
        r.skipped(text.len());
        assert!(r.inside_think(), "thinking is still open");
        assert!(!r.should_recover(&text), "the same marker must not re-fire");
    }

    // The markers are multi-byte, so the held-back scan window must never be
    // cut mid-character.
    #[test]
    fn think_recovery_scan_window_respects_char_boundaries() {
        let mut r = ThinkToolRecovery::new(true);
        let mut text = String::new();
        for _ in 0..200 {
            text.push('｜');
            assert!(!r.should_recover(&text));
        }
    }

    // Cold prefill: nothing cached, so the absolute position is the progress
    // and throughput counts every token.
    #[test]
    fn prefill_progress_cold_tracks_absolute_position() {
        let mut total = 100;
        for cur in 0..=99 {
            let p = PrefillProgress::from_absolute(0, cur, &mut total, 1.0);
            assert_eq!(p.done, cur);
            assert_eq!(p.total, 100);
            assert!((p.tps - f64::from(cur)).abs() < 1e-9);
        }
    }

    // Regression for #74: with a warm KV the reported position already
    // includes the cached prefix, so it must not be added again — `done` stays
    // inside [base, total] and tok/s reflects only this pass.
    #[test]
    fn prefill_progress_warm_does_not_double_count_base() {
        let base = 8000;
        let mut total = 8200;
        for cur in base..=8200 {
            let p = PrefillProgress::from_absolute(base, cur, &mut total, 2.0);
            assert!(p.done >= 0, "done {} below zero", p.done);
            assert!(p.done <= 200, "done {} overshoots total", p.done);
            assert_eq!(p.total, 200, "the bar spans only the new tokens");
            let expected = f64::from(cur - base) / 2.0;
            assert!((p.tps - expected).abs() < 1e-9);
        }
    }

    // A priming callback can report a position below the cached base; the bar
    // must clamp to the floor rather than go backwards or negative.
    #[test]
    fn prefill_progress_clamps_below_base() {
        let mut total = 500;
        let p = PrefillProgress::from_absolute(300, 120, &mut total, 1.0);
        assert_eq!(p.done, 0);
        assert!((p.tps - 0.0).abs() < 1e-9);
        assert_eq!(p.total, 200);
    }

    // Genuine overshoot (the backend re-evaluates tokens the common-prefix
    // probe counted as cached) still grows the estimated total with headroom.
    #[test]
    fn prefill_progress_grows_total_on_overshoot() {
        let mut total = 100;
        let p = PrefillProgress::from_absolute(0, 100, &mut total, 1.0);
        assert_eq!(p.done, 100);
        assert_eq!(p.total, 100, "reaching total exactly is completion");
        let p = PrefillProgress::from_absolute(0, 101, &mut total, 1.0);
        assert_eq!(p.done, 101);
        assert_eq!(p.total, 106);
        assert_eq!(total, 106);
    }

    /// Regression (#64 follow-up): with the tier cache working, a turn whose
    /// prompt is entirely in KV is the *normal* case, not a rare one. The
    /// priming event is then the only prefill event of the turn — nothing
    /// follows it, because there is nothing to prefill. Reporting it one token
    /// short leaves the status bar parked at 99.99% for the whole
    /// time-to-first-token, which is indistinguishable from a hang.
    // A prompt that is a strict PREFIX of the live checkpoint — what `/new` and
    // `/clear` produce — reuses NOTHING: `ds4_session_sync` cannot rewrite
    // behind the live end, so it resets and re-prefills. Reporting the matching
    // prefix here is what made a ~20s rebuild look like "100% reused" with a
    // progress bar primed as complete.
    #[test]
    fn a_prompt_shorter_than_the_live_kv_reuses_nothing() {
        // /new: 2509-token fresh prompt, 2760 tokens live, all 2509 match.
        assert_eq!(
            reusable_prefix(2760, 2509),
            0,
            "a strict prefix of the live KV is rebuilt from zero, not reused"
        );
        // The bar must therefore NOT prime as complete for that turn.
        assert!(!PrefillProgress::primed(reusable_prefix(2760, 2509), 2509).is_complete());
    }

    #[test]
    fn a_prompt_extending_the_live_kv_reuses_the_whole_checkpoint() {
        // The normal turn: live KV is 2810, prompt is 2818, all 2810 match.
        assert_eq!(reusable_prefix(2810, 2810), 2810);
        // A divergence behind the live end also rebuilds: 2653 of 2760 matched.
        assert_eq!(
            reusable_prefix(2760, 2653),
            0,
            "diverging before the live end forces a full rebuild"
        );
        // No live checkpoint at all.
        assert_eq!(reusable_prefix(0, 0), 0);
    }

    #[test]
    fn a_fully_cached_prompt_primes_as_complete() {
        let p = PrefillProgress::primed(13121, 13121);
        assert_eq!(p.done, 0, "nothing to prefill: report it finished");
        assert_eq!(p.total, 0);
        assert!(p.is_complete());

        // Over-cached (the KV holds more than this prompt) is still complete.
        assert!(PrefillProgress::primed(20000, 13121).is_complete());
    }

    #[test]
    fn a_partially_cached_prompt_primes_short_of_complete() {
        let p = PrefillProgress::primed(13110, 13121);
        assert_eq!(p.done, 0);
        assert_eq!(p.total, 11, "only the uncached remainder is on the bar");
        assert!(
            !p.is_complete(),
            "real work remains; the bar must not read 100%"
        );

        // A cold prompt primes at zero and is only complete if there is
        // genuinely nothing to do.
        let cold = PrefillProgress::primed(0, 13121);
        assert_eq!(cold.done, 0);
        assert_eq!(cold.total, 13121);
        assert!(!cold.is_complete());
        assert!(PrefillProgress::primed(0, 0).is_complete());
    }

    // Feeds a 🦀 (4 UTF-8 bytes) split the way a byte-level tokenizer emits
    // it: each fragment alone is invalid UTF-8 and must be carried, not
    // lossy-decoded into replacement chars (the "???" bug).
    #[test]
    fn utf8_stream_reassembles_split_emoji() {
        let crab = "🦀".as_bytes(); // F0 9F A6 80
        for split in 1..crab.len() {
            let mut s = Utf8Stream::default();
            let first = s.push(&crab[..split]);
            let second = s.push(&crab[split..]);
            assert_eq!(format!("{first}{second}"), "🦀", "split at {split}");
            assert_eq!(s.flush(), "");
        }
    }

    #[test]
    fn utf8_stream_passes_ascii_through() {
        let mut s = Utf8Stream::default();
        assert_eq!(s.push(b"hello "), "hello ");
        assert_eq!(s.push("🦀!".as_bytes()), "🦀!");
        assert_eq!(s.flush(), "");
    }

    // Genuinely invalid bytes must not stall the stream waiting for a
    // continuation that never comes.
    #[test]
    fn utf8_stream_lossy_on_invalid_bytes() {
        let mut s = Utf8Stream::default();
        assert_eq!(s.push([0x80, 0x80]), "\u{FFFD}\u{FFFD}");
        // A truncated sequence still pending at end of stream flushes lossily.
        assert_eq!(s.push([0xF0, 0x9F]), "");
        assert_eq!(s.flush(), "\u{FFFD}");
    }

    // The echo stub chunks its reply at 8-byte boundaries; emoji spanning a
    // boundary must survive intact in the streamed events.
    #[test]
    fn echo_engine_streams_emoji_intact() {
        let mut engine = EchoEngine::new(4096);
        let mut streamed = String::new();
        engine
            .generate(
                super::Prompt::Flat("[user]\nhi\n"),
                &GenerationOptions::default(),
                &|| false,
                &|| false,
                &mut |e| {
                    if let EngineEvent::Text(t) = e {
                        streamed.push_str(&t);
                    }
                },
            )
            .expect("echo generate");
        assert!(streamed.contains('🦀'), "emoji mangled: {streamed:?}");
        assert!(!streamed.contains('\u{FFFD}'), "lossy bytes: {streamed:?}");
    }

    // The tier-warm capability is opt-in: engines without a KV to prefill
    // (EchoEngine, remote/provider) must inherit the no-op default so both
    // front-end warm paths degrade cleanly (issues #63, #64).
    #[test]
    fn echo_engine_reports_no_kv_support_and_warms_as_a_no_op() {
        let mut e = EchoEngine::new(4096);
        assert!(e.get_kv().is_none(), "the stub engine has no KV to capture");
        assert!(e.set_kv(&crate::kvcache::KVCache::default()).is_err());
        // Warming must still run end-to-end against the stub: no prefill, no error.
        e.warm_reset("SYSTEM").unwrap();
        e.warm_append(Some("tier text")).unwrap();
        assert!(!e.warm_sync(&mut |_| {}).unwrap());
    }

    #[test]
    fn unsupported_error_flag() {
        assert!(EngineError::unsupported().is_unsupported());
        assert!(!EngineError::new("boom").is_unsupported());
    }

    // An engine without a real `generate_aside` (EchoEngine, remote engines)
    // returns `unsupported`, which the worker uses to fall back to the
    // boundary-scheduled queue rather than treating it as a failure.
    #[test]
    fn aside_unsupported_falls_back() {
        let mut engine = EchoEngine::new(4096);
        let transcript = "[user]\nmain task\n".to_string();
        let mut events = Vec::new();
        let err = engine
            .generate_aside(
                "[user]\nbtw question\n",
                &GenerationOptions::default(),
                &|| false,
                &mut |e| events.push(e),
            )
            .expect_err("EchoEngine has no aside support");
        assert!(
            err.is_unsupported(),
            "must signal a fallback, not a failure"
        );
        assert!(events.is_empty(), "the default impl streams nothing");
        // The caller's transcript is untouched — the aside never ran.
        assert_eq!(transcript, "[user]\nmain task\n");
    }

    // ── Vision ───────────────────────────────────────────────────────────

    fn dummy_embedding(fingerprint: [u8; 32]) -> super::VisionEmbedding {
        super::VisionEmbedding {
            data: vec![0.0; 4],
            token_count: 1,
            layout: 0,
            grid_width: 1,
            grid_height: 1,
            width: 8,
            height: 8,
            content_width: 8,
            content_height: 8,
            fingerprint,
        }
    }

    #[test]
    fn echo_engine_has_no_vision_by_default() {
        let engine = EchoEngine::new(4096);
        assert!(!engine.has_vision());
    }

    #[test]
    fn echo_engine_vision_encode_returns_unsupported() {
        let mut engine = EchoEngine::new(4096);
        let err = engine
            .vision_encode_file("/tmp/test.png")
            .expect_err("must fail");
        assert!(err.is_unsupported());
    }

    #[test]
    fn vision_embedding_equality_is_by_fingerprint() {
        let a = dummy_embedding([1; 32]);
        let b = dummy_embedding([1; 32]);
        let c = dummy_embedding([2; 32]);
        assert_eq!(a, b, "same fingerprint => equal");
        assert_ne!(a, c, "different fingerprint => not equal");
    }

    #[test]
    fn vision_image_equality_includes_path() {
        let emb = dummy_embedding([1; 32]);
        let a = super::VisionImage {
            path: "a.png".to_string(),
            embedding: emb.clone(),
        };
        let b = super::VisionImage {
            path: "a.png".to_string(),
            embedding: emb.clone(),
        };
        let c = super::VisionImage {
            path: "b.png".to_string(),
            embedding: emb,
        };
        assert_eq!(a, b, "same path + embedding => equal");
        assert_ne!(a, c, "different path => not equal");
    }

    /// Scripted engine holding a fixed KV, recording what `set_kv` receives.
    #[derive(Debug, Default)]
    struct KvEngine {
        cache: Option<crate::kvcache::KVCache>,
        restored: Vec<Vec<u8>>,
        refuse: bool,
    }

    impl Engine for KvEngine {
        fn generate(
            &mut self,
            _prompt: super::Prompt<'_>,
            _opts: &GenerationOptions,
            _interrupt: &dyn Fn() -> bool,
            _greedy: &dyn Fn() -> bool,
            _on_event: &mut dyn FnMut(EngineEvent),
        ) -> Result<super::GenerationStats, EngineError> {
            Err(EngineError::unsupported())
        }

        fn ctx_size(&self) -> i32 {
            0
        }

        fn get_kv(&mut self) -> Option<crate::kvcache::KVCache> {
            self.cache.clone()
        }

        fn set_kv(&mut self, cache: &crate::kvcache::KVCache) -> Result<(), EngineError> {
            if self.refuse {
                return Err(EngineError::new("engine refused the KV"));
            }
            self.restored.push(cache.kv().to_vec());
            Ok(())
        }
    }

    fn kv_cache() -> crate::kvcache::KVCache {
        crate::kvcache::KVCache::new(
            vec![1, 2, 3, 4, 5],
            crate::ds4tokens::TokenTranscript::new(),
        )
    }

    fn kv_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("plank-kv-api-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn kv_save_to_writes_a_file_that_decodes_under_the_signature() {
        let dir = kv_dir("save");
        let path = dir.join("a.kv_raw");
        let mut e = KvEngine {
            cache: Some(kv_cache()),
            ..KvEngine::default()
        };
        assert!(e.kv_save_to(&path, "sig").unwrap());
        let back = crate::kvcache::KVCache::from_file(&path, "sig").expect("decodes");
        assert_eq!(back.encode("sig"), kv_cache().encode("sig"));
        assert!(crate::kvcache::KVCache::from_file(&path, "other").is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn kv_save_to_reports_false_when_the_engine_has_no_kv() {
        let dir = kv_dir("nokv");
        let path = dir.join("a.kv_raw");
        let mut e = KvEngine::default();
        assert!(!e.kv_save_to(&path, "sig").unwrap());
        assert!(!path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn kv_load_from_restores_a_matching_file() {
        let dir = kv_dir("load");
        let path = dir.join("a.kv_raw");
        kv_cache().persist(&path, "sig").unwrap();
        let mut e = KvEngine::default();
        assert!(e.kv_load_from(&path, "sig").unwrap());
        assert_eq!(e.restored, vec![vec![1, 2, 3, 4, 5]]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn kv_load_from_is_a_miss_on_signature_mismatch_absent_and_corrupt_files() {
        let dir = kv_dir("miss");
        let good = dir.join("good.kv_raw");
        kv_cache().persist(&good, "sig").unwrap();
        let corrupt = dir.join("corrupt.kv_raw");
        std::fs::write(&corrupt, b"garbage with no structure").unwrap();
        let mut e = KvEngine::default();
        assert!(!e.kv_load_from(&good, "other").unwrap());
        assert!(!e.kv_load_from(&dir.join("absent.kv_raw"), "sig").unwrap());
        assert!(!e.kv_load_from(&corrupt, "sig").unwrap());
        assert!(e.restored.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn kv_load_from_surfaces_an_engine_refusal() {
        let dir = kv_dir("refuse");
        let path = dir.join("a.kv_raw");
        kv_cache().persist(&path, "sig").unwrap();
        let mut e = KvEngine {
            refuse: true,
            ..KvEngine::default()
        };
        let err = e.kv_load_from(&path, "sig").unwrap_err();
        assert!(err.to_string().contains("refused"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod kv_event_log_tests {
    use super::{KV_EVENTS_HEAD, KV_EVENTS_KEPT, kv_debug, kv_events};

    #[test]
    fn kv_debug_records_a_line_with_no_env_var_set() {
        let probe = "kv-event-probe-7f3a: prefill=12345";
        kv_debug(|| probe.to_owned());
        let (lines, _) = kv_events();
        assert!(
            lines.iter().any(|l| l == probe),
            "probe missing from the log"
        );
    }

    #[test]
    fn the_log_keeps_the_head_and_the_tail_and_counts_the_middle() {
        // Enough events to overflow the bound, whatever other tests recorded.
        for i in 0..KV_EVENTS_KEPT + 10 {
            kv_debug(|| format!("kv-overflow-probe-{i}"));
        }
        let (lines, elided) = kv_events();
        assert!(lines.len() <= KV_EVENTS_KEPT);
        assert!(elided >= 10);
        assert!(lines.len() > KV_EVENTS_HEAD);
    }
}
