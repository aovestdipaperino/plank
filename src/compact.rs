// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Context compaction: reclaim context in escalating steps.
//!
//! Cheapest first: **microcompact** clears the bodies of old tool results
//! (keeping the newest few) without any model round-trip. When that is not
//! enough, full compaction asks the model for durable task state and rebuilds
//! the live transcript as: system prompt + summary + recent verbatim tail +
//! a budgeted re-injection of recently read files. Port of the "Context
//! Compaction" section of `ds4_agent.c`, adapted from token transcripts to
//! text messages, with the layered strategy from the reference agent.

use crate::session::{Message, Role};

/// Compact once used context reaches this percentage of the window.
pub const COMPACT_SOFT_PERCENT: i32 = 85;
/// Also compact when fewer than this many tokens remain free.
pub const COMPACT_MIN_FREE_TOKENS: i32 = 8192;
/// The verbatim tail keeps at most `ctx / TAIL_DIVISOR` tokens.
pub const COMPACT_TAIL_DIVISOR: i32 = 8;
/// Hard cap on the verbatim tail, in tokens.
pub const COMPACT_TAIL_CAP_TOKENS: i32 = 8192;
/// Most tokens the summary pass may write (the C's
/// `AGENT_COMPACT_SUMMARY_MAX_TOKENS`).
pub const COMPACT_SUMMARY_MAX_TOKENS: i32 = 4096;
/// Room set aside for the compaction request itself in [`compact_reserve`].
///
/// The C tokenizes its request to size the reserve; plank's request is a
/// fixed ~450-token text, and an estimate keeps the reserve a pure function
/// of the window that [`should_compact`] and [`compaction_trigger_used`] can
/// share. Nothing depends on it being exact: [`summary_prefix_len`] measures
/// the real request before the summary pass runs.
pub const COMPACT_REQUEST_ALLOWANCE: i32 = 1024;
/// Minimum tokens one micro-compaction pass reclaims, oldest results first.
///
/// A pass used to keep the newest three results and clear everything else in
/// one sweep, however much or little that was. The repro that motivated the
/// pressure floor also showed the sweep itself was the problem: a 13-chunk
/// read of a plan file lost its first ten chunks before the model reached the
/// end. A pass now clears the *oldest* clearable results until it has
/// reclaimed a token budget ([`microcompact_delete_budget`], at least this
/// many), and stops. Recent work survives for as long as the window allows.
pub const MICROCOMPACT_DELETE_TOKENS: i32 = 16_384;
/// Tool-result bodies at or below this many bytes are not worth clearing.
pub const MICROCOMPACT_MIN_BYTES: usize = 256;
/// Replacement body for tool results cleared by microcompact.
pub const MICROCOMPACT_STUB: &str =
    "[old tool result cleared to reclaim context; rerun the tool if the output is needed again]";
/// An opportunistic end-of-turn microcompact only fires when it would reclaim
/// at least this many bytes: pruning mid-session rewrites transcript text in
/// place, which invalidates the KV prefix from that point, so an eager pass
/// that reclaims little costs more than it saves.
pub const MICROCOMPACT_OPPORTUNISTIC_MIN_BYTES: usize = 4096;
/// Bytes a pass must reclaim per token it forces back through prefill.
///
/// Prefill measured at ~88 tok/s against a buffered write at GB/s, so a token
/// re-prefilled is far more expensive than a byte reclaimed; this floor is
/// deliberately conservative rather than tuned.
pub const MICROCOMPACT_BYTES_PER_TOKEN_FLOOR: f64 = 2.0;

/// The floor [`microcompact_floor`] relaxes *to* at the full-compaction
/// trigger. Deliberately not zero: see that function.
pub const MICROCOMPACT_FLOOR_EPSILON: f64 = 0.05;
/// Percentage of the context window that must be in use before an
/// opportunistic micro-compaction is considered at all.
///
/// The bytes-per-token gate below measures the *KV* cost of a pass and nothing
/// else: with a fresh rung covering the whole transcript the re-prefill is
/// near zero, so the gate accepted a pass after every tool-heavy turn in a 1M
/// window that was 7% full. The model then saw every file it had just read
/// replaced by a stub, re-read the same files, lost them again, and cycled for
/// two hours without a single edit. Clearing tool output also destroys the
/// information the model is working from, and that cost is only worth paying
/// when the window is genuinely short.
pub const MICROCOMPACT_PRESSURE_PERCENT: i32 = 75;
/// Maximum files re-injected after a full compaction.
pub const REINJECT_MAX_FILES: usize = 5;
/// Hard cap on the post-compaction re-injection budget, in tokens.
pub const REINJECT_CAP_TOKENS: i32 = 50_000;

/// The indices of tool-result bodies microcompact may clear, oldest first.
/// Never candidates: anything under [`MICROCOMPACT_MIN_BYTES`], image-bearing
/// results, anything belonging to the current task (a tool result that
/// follows the last `# Task list` injection is part of the active work), and
/// the current tool-call batch — every tool result after the last assistant
/// message that precedes a tool result. That last rule covers two promises at
/// once: a result the model has not yet had a turn to act on is never cleared,
/// and the results of the batch it just ran are never cleared as a set.
fn clear_set(transcript: &[Message]) -> Vec<usize> {
    // Match the exact `TaskList::inject_block` prefix, not just any message
    // that contains "# Task list": a tool result that reads a Markdown file
    // with that heading would otherwise shield every later tool result from
    // micro-compaction. The injection is always a User message starting with
    // either "# Task list\n\nYour current tasks" (no goal) or "Current goal: "
    // (goal first, then the task list).
    let task_inject = transcript.iter().rposition(|m| {
        m.role == Role::User
            && (m.text.starts_with("# Task list\n\nYour current tasks")
                || m.text.starts_with("Current goal: "))
    });
    let idx: Vec<usize> = transcript
        .iter()
        .enumerate()
        .filter(|(_, m)| {
            m.role == Role::User
                && m.text.starts_with("<tool_result>")
                && m.text.len() > MICROCOMPACT_MIN_BYTES
                // Image-bearing tool results are exempt: the image tokens
                // cannot be stubbed, and clearing the text would orphan them
                // from their observation context (C parity).
                && m.images.is_empty()
        })
        .map(|(i, _)| i)
        .collect();
    // The current batch starts after the last assistant message that has any
    // tool result after it; results before that assistant turn have been seen
    // and acted on (the model produced a turn after reading them).
    let batch_start = idx.last().and_then(|&last| {
        transcript[..last]
            .iter()
            .rposition(|m| m.role == Role::Assistant)
    });
    idx.into_iter()
        .filter(|&i| {
            let is_task = task_inject.is_some_and(|t| i > t);
            let is_current_batch = batch_start.is_none_or(|b| i > b);
            !is_task && !is_current_batch
        })
        .collect()
}

/// Tokens a pass must reclaim at `ctx_used`/`ctx_size`: enough to bring the
/// window back under [`MICROCOMPACT_PRESSURE_PERCENT`], and never less than
/// [`MICROCOMPACT_DELETE_TOKENS`].
#[must_use]
pub fn microcompact_delete_budget(ctx_size: i32, ctx_used: i32) -> i32 {
    let threshold = i64::from(ctx_size.max(0)) * i64::from(MICROCOMPACT_PRESSURE_PERCENT) / 100;
    let excess = i64::from(ctx_used) - threshold;
    i32::try_from(excess)
        .unwrap_or(i32::MAX)
        .max(MICROCOMPACT_DELETE_TOKENS)
}

/// Bytes a microcompact would reclaim, without clearing anything. Used to gate
/// the opportunistic end-of-turn pass on [`MICROCOMPACT_OPPORTUNISTIC_MIN_BYTES`].
#[must_use]
pub fn microcompact_reclaimable(transcript: &[Message]) -> usize {
    clear_set(transcript)
        .iter()
        .map(|&i| transcript[i].text.len())
        .sum()
}

/// Tokens the pass [`microcompact`] would run with `budget_tokens` gives back,
/// counted without clearing anything. Same loop, same stop rule, so the number
/// is exactly what the pass reclaims.
pub fn microcompact_plan_tokens(
    transcript: &[Message],
    budget_tokens: i32,
    count_tokens: &mut dyn FnMut(&str) -> i32,
) -> i32 {
    let stub = format!("<tool_result>{MICROCOMPACT_STUB}</tool_result>");
    let stub_tokens = count_tokens(&stub);
    let mut reclaimed = 0i32;
    for i in clear_set(transcript) {
        if reclaimed >= budget_tokens {
            break;
        }
        let body = count_tokens(&transcript[i].text);
        reclaimed = reclaimed.saturating_add((body - stub_tokens).max(0));
    }
    reclaimed
}

/// Share of the transcript's tokens a micro-compaction pass must give back,
/// by how far back its first edit sits.
///
/// `age` is the fraction of the transcript's tokens from the edit to the end,
/// so `0.0` is the newest message. Bands are half-open: an age exactly on a
/// cut-off belongs to the band that starts there. The newest tenth is expensive
/// because it rewrites what the model is still working from; the far end is
/// expensive because it rebuilds almost the whole prefix. The band in between
/// needs no return at all.
#[must_use]
pub fn give_back_threshold(age: f64) -> f64 {
    if age < GIVE_BACK_NEWEST_BAND {
        GIVE_BACK_NEWEST
    } else if age < GIVE_BACK_MIDDLE_BAND {
        GIVE_BACK_MIDDLE_NONE
    } else if age < GIVE_BACK_FAR_BAND {
        GIVE_BACK_FAR
    } else {
        GIVE_BACK_OLDEST
    }
}

/// Edits within this fraction of the transcript from the end are the newest band.
pub const GIVE_BACK_NEWEST_BAND: f64 = 0.10;
/// Edits from the newest band up to this fraction back are the middle band.
pub const GIVE_BACK_MIDDLE_BAND: f64 = 0.30;
/// Edits from the middle band up to this fraction back are the far band.
pub const GIVE_BACK_FAR_BAND: f64 = 0.50;
/// Give-back share for the newest band.
pub const GIVE_BACK_NEWEST: f64 = 0.20;
/// Give-back share for the middle band: none.
pub const GIVE_BACK_MIDDLE_NONE: f64 = 0.0;
/// Give-back share for the far band.
pub const GIVE_BACK_FAR: f64 = 0.05;
/// Give-back share for the oldest band.
pub const GIVE_BACK_OLDEST: f64 = 0.10;

/// The earliest transcript index [`microcompact`] would rewrite, or `None`
/// when it would clear nothing.
///
/// This is the KV divergence point: rewriting a body in place makes every
/// token from here on diverge from the live KV, and `ds4_session_sync` cannot
/// rewrite behind its live end, so the whole prefix is otherwise rebuilt from
/// zero. The agent uses this to pick a snapshot rung at or below the edit.
#[must_use]
pub fn microcompact_first_index(transcript: &[Message]) -> Option<usize> {
    clear_set(transcript).into_iter().min()
}

/// The used-token level at which [`should_compact`] starts returning true.
///
/// Both of that function's conditions expressed as one threshold, so the
/// opportunistic gate and the full-compaction decision cannot disagree about
/// where "pressure" is.
#[must_use]
pub fn compaction_trigger_used(ctx_size: i32) -> i32 {
    if ctx_size <= 0 {
        return 0;
    }
    let soft = (ctx_size * COMPACT_SOFT_PERCENT) / 100;
    soft.min(ctx_size - free_threshold(ctx_size)).max(0)
}

/// The free-token level at or below which [`should_compact`] fires: the fixed
/// [`COMPACT_MIN_FREE_TOKENS`], capped at a quarter of a small window, but
/// never below the room compaction itself needs ([`compact_reserve`] plus the
/// C's 128-token margin, `agent_worker_should_compact`).
fn free_threshold(ctx_size: i32) -> i32 {
    COMPACT_MIN_FREE_TOKENS
        .min(ctx_size / 4)
        .max(compact_reserve(ctx_size) + 128)
}

/// The most the summary pass may write in a `ctx_size` window: an eighth of
/// it, between 256 and [`COMPACT_SUMMARY_MAX_TOKENS`]
/// (`agent_compact_summary_budget`).
#[must_use]
pub fn summary_budget(ctx_size: i32) -> i32 {
    (ctx_size / 8).clamp(256, COMPACT_SUMMARY_MAX_TOKENS)
}

/// Tokens a generation pass leaves free at the end of the window, so that a
/// conversation which fills it can still be summarized: the request, the
/// summary, and the C's 64-token margin (`agent_compact_reserve_tokens`).
#[must_use]
pub fn compact_reserve(ctx_size: i32) -> i32 {
    COMPACT_REQUEST_ALLOWANCE + 64 + summary_budget(ctx_size)
}

/// How many leading messages the summary pass can read: the largest `n` for
/// which `fits(n)` holds, `fits` being "the first `n` messages, the request
/// and [`summary_budget`] fit the window", which only gets harder as `n`
/// grows.
///
/// Almost always every message fits and this costs one call. A conversation
/// already at the window's edge (a restored session, a pass that ran to the
/// reserve) is bisected instead, and everything past the returned prefix is
/// kept verbatim rather than summarized (`e33a5b2`). `0` means not even the
/// system prompt leaves room.
pub fn summary_prefix_len(len: usize, fits: &mut dyn FnMut(usize) -> bool) -> usize {
    if fits(len) {
        return len;
    }
    // Invariant: fits(lo) holds or lo == 0; fits(hi) fails.
    let (mut lo, mut hi) = (0, len);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// The bytes-per-token floor an opportunistic pass must clear at this level of
/// context pressure.
///
/// Flat [`MICROCOMPACT_BYTES_PER_TOKEN_FLOOR`] up to the pressure threshold
/// ([`MICROCOMPACT_PRESSURE_PERCENT`], where a pass first becomes admissible),
/// then a clamped linear relaxation down to
/// [`MICROCOMPACT_FLOOR_EPSILON`] at the trigger itself: at that point full
/// compaction is imminent and will rebuild the KV anyway, so a cheap pass must
/// never be the blocker.
///
/// The floor bottoms out at a small epsilon rather than at zero, which would
/// mean "accept any pass at all". The opportunistic pass runs at the *end* of a
/// turn while `should_compact` is consulted at the *start* of the next, so a
/// pass barely clearing [`MICROCOMPACT_OPPORTUNISTIC_MIN_BYTES`] could spend a
/// `set_kv` and an in-place rewrite moments before a full compaction discards
/// the ladder and rebuilds anyway. The waste was bounded but pointless. The
/// epsilon keeps every property the function had: strict at low pressure,
/// monotone non-increasing in pressure, monotone in bytes and tokens through
/// [`microcompact_is_worth_it`], and far too small to be the blocker at high
/// pressure.
#[must_use]
pub fn microcompact_floor(ctx_size: i32, ctx_used: i32) -> f64 {
    let trigger = compaction_trigger_used(ctx_size);
    if trigger <= 0 || ctx_used <= 0 {
        return MICROCOMPACT_BYTES_PER_TOKEN_FLOOR;
    }
    if ctx_used >= trigger {
        return MICROCOMPACT_FLOOR_EPSILON;
    }
    // Relaxation begins where the pressure threshold admits a pass at all;
    // below it the gate refuses outright and the floor is moot.
    let relax_start = (ctx_size * MICROCOMPACT_PRESSURE_PERCENT) / 100;
    if ctx_used <= relax_start || relax_start >= trigger {
        return MICROCOMPACT_BYTES_PER_TOKEN_FLOOR;
    }
    let span = f64::from(trigger - relax_start);
    let remaining = f64::from(trigger - ctx_used) / span;
    MICROCOMPACT_FLOOR_EPSILON
        + (MICROCOMPACT_BYTES_PER_TOKEN_FLOOR - MICROCOMPACT_FLOOR_EPSILON) * remaining
}

/// History of the bytes-per-token gate: the first version compared bytes against a flat threshold and could not see the
/// token cost at all: one measured pass reclaimed ~12 KB and paid ~14,000
/// tokens, because rewriting a body in place forces a rebuild from zero. The
/// second was token-denominated but pressure-blind: a measured 1.16 bytes per
/// token is a bad trade at 2% of the window and an obviously good one at 80%,
/// where the alternative is a full compaction (a model round-trip plus a total
/// rebuild). The floor therefore relaxes as pressure rises — see
/// [`microcompact_floor`].
/// Whether the window is full enough for an opportunistic pass to be worth
/// its information cost: at least [`MICROCOMPACT_PRESSURE_PERCENT`] of
/// `ctx_size` is in use. Below this, no pass fires regardless of how cheap
/// the KV side of it looks.
#[must_use]
pub fn microcompact_pressure_reached(ctx_size: i32, ctx_used: i32) -> bool {
    if ctx_size <= 0 || ctx_used <= 0 {
        return false;
    }
    i64::from(ctx_used) * 100 >= i64::from(ctx_size) * i64::from(MICROCOMPACT_PRESSURE_PERCENT)
}

/// Whether clearing `reclaimable` bytes justifies `reprefill_tokens` of
/// prefill, at the context pressure `ctx_used`/`ctx_size` describes.
///
/// Two conditions, both required. First, [`microcompact_pressure_reached`]:
/// below [`MICROCOMPACT_PRESSURE_PERCENT`] of the window the answer is no,
/// whatever the KV arithmetic says, because clearing results the model is
/// still working from costs more than context it does not yet need. Second,
/// the bytes-per-token trade described below.
#[must_use]
pub fn microcompact_is_worth_it(
    reclaimable: usize,
    reprefill_tokens: i32,
    ctx_size: i32,
    ctx_used: i32,
) -> bool {
    if !microcompact_pressure_reached(ctx_size, ctx_used) {
        return false;
    }
    if reprefill_tokens <= 0 {
        return true;
    }
    let reclaimable = u32::try_from(reclaimable).unwrap_or(u32::MAX);
    f64::from(reclaimable) / f64::from(reprefill_tokens) >= microcompact_floor(ctx_size, ctx_used)
}

/// Clears the bodies of old tool results in place, oldest first, until at
/// least `budget_tokens` (as measured by `count_tokens`) have been reclaimed
/// or no candidate is left; returns `(cleared, bytes_reclaimed)`. The
/// candidates are those of [`clear_set`]: never the current batch, the current
/// task's results, small or image-bearing results.
///
/// This is the cheap first step of compaction: no model round-trip, and the
/// conversation flow (user turns, assistant turns, tool-call structure) is
/// preserved — only bulky, stale tool output is dropped. Clearing an early
/// message invalidates the KV prefix from that point, but so would a full
/// compaction, and this one costs zero generated tokens.
pub fn microcompact(
    transcript: &mut [Message],
    budget_tokens: i32,
    count_tokens: &mut dyn FnMut(&str) -> i32,
) -> (usize, usize) {
    let stub = format!("<tool_result>{MICROCOMPACT_STUB}</tool_result>");
    let stub_tokens = count_tokens(&stub);
    let mut bytes = 0usize;
    let mut cleared = 0usize;
    let mut reclaimed = 0i32;
    for i in clear_set(transcript) {
        if reclaimed >= budget_tokens {
            break;
        }
        let body = std::mem::replace(&mut transcript[i].text, stub.clone());
        bytes += body.len();
        reclaimed = reclaimed.saturating_add((count_tokens(&body) - stub_tokens).max(0));
        cleared += 1;
    }
    (cleared, bytes)
}

/// The tool result that alone takes more than half of a `ctx_size` window,
/// the largest when several do, or `None`.
///
/// The backstop for a result that reached the transcript too big to fit: one
/// from a session saved before the spill threshold followed the context, or
/// from any path the threshold does not see. Micro-compaction cannot help with
/// it (it clears *older* results and keeps the recent tail), and a summary
/// pass cannot run while one message is larger than the window, so the caller
/// spills this one in place instead. Image-bearing results are exempt, as in
/// micro-compaction: their image tokens cannot follow the text out.
pub fn oversized_result(
    transcript: &[Message],
    ctx_size: i32,
    count_tokens: &mut dyn FnMut(&str) -> i32,
) -> Option<usize> {
    let half = ctx_size / 2;
    transcript
        .iter()
        .enumerate()
        .filter(|(_, m)| {
            m.role == Role::User && m.text.starts_with("<tool_result>") && m.images.is_empty()
        })
        .map(|(i, m)| (i, count_tokens(&m.text)))
        .filter(|&(_, tokens)| tokens > half)
        .max_by_key(|&(_, tokens)| tokens)
        .map(|(i, _)| i)
}

/// [`microcompact`] with no budget: every candidate is cleared. Tests and
/// callers that want the old sweep behaviour.
pub fn microcompact_all(transcript: &mut [Message]) -> (usize, usize) {
    microcompact(transcript, i32::MAX, &mut |s| {
        i32::try_from(s.len()).unwrap_or(i32::MAX)
    })
}

/// Token budget for the post-compaction file re-injection.
#[must_use]
pub fn reinject_budget(ctx_size: i32) -> i32 {
    (ctx_size / 8).clamp(0, REINJECT_CAP_TOKENS)
}

/// Builds the post-compaction re-injection block: current contents of the
/// most recently read files (newest first), up to [`REINJECT_MAX_FILES`]
/// files and `budget` tokens. Files that no longer exist or would exceed the
/// remaining budget are skipped. Returns `None` when nothing fits.
pub fn build_reinjection(
    recent_reads: &[std::path::PathBuf],
    budget: i32,
    count_tokens: &mut dyn FnMut(&str) -> i32,
) -> Option<String> {
    let mut out = String::from(
        "<tool_result>Post-compaction context re-injection: current contents of recently read files.\n",
    );
    let mut remaining = budget;
    let mut included = 0;
    for path in recent_reads.iter().rev() {
        if included == REINJECT_MAX_FILES || remaining <= 0 {
            break;
        }
        let Ok(content) = std::fs::read_to_string(path) else {
            continue;
        };
        let section = format!("\n=== {} ===\n{content}\n", path.display());
        let cost = count_tokens(&section);
        if cost > remaining {
            continue;
        }
        remaining -= cost;
        out.push_str(&section);
        included += 1;
    }
    if included == 0 {
        return None;
    }
    out.push_str("</tool_result>");
    Some(out)
}

/// Decides when to compact before a turn or a large tool result.
///
/// The fixed free-token threshold is capped proportionally for smaller
/// contexts so tiny-context runs still compact rather than fail.
#[must_use]
pub fn should_compact(ctx_size: i32, ctx_used: i32) -> bool {
    if ctx_size <= 0 || ctx_used <= 0 {
        return false;
    }
    if ctx_used >= (ctx_size * COMPACT_SOFT_PERCENT) / 100 {
        return true;
    }
    ctx_size - ctx_used <= free_threshold(ctx_size)
}

/// Where to split a reply the window cut off, so that only its end is
/// re-opened after compaction: the earliest point, at the start of a word or
/// line, from which the rest counts at most `budget` tokens. Everything before
/// it joins the transcript for the summary to read, as the C summarizes into
/// an open assistant message (`e33a5b2`); re-opening the whole reply would
/// leave no room, since a reply that runs into the window is most of it.
///
/// `0` when the whole reply already fits, and `text.len()` when not even its
/// last word does.
pub fn resume_split(text: &str, budget: i32, count: &mut dyn FnMut(&str) -> i32) -> usize {
    if count(text) <= budget {
        return 0;
    }
    // Candidate cut points: just after each whitespace, so the kept fragment
    // starts a word. Ascending, and the suffix only shrinks along them.
    let cuts: Vec<usize> = text
        .char_indices()
        .filter(|&(_, c)| c.is_whitespace())
        .map(|(i, c)| i + c.len_utf8())
        .collect();
    // The first cut whose suffix fits: fits is false then true along `cuts`.
    let (mut lo, mut hi) = (0, cuts.len());
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if count(&text[cuts[mid]..]) <= budget {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    cuts.get(lo).copied().unwrap_or(text.len())
}

/// Token budget for the verbatim tail kept after compaction.
#[must_use]
pub fn tail_budget(ctx_size: i32) -> i32 {
    (ctx_size / COMPACT_TAIL_DIVISOR).clamp(1, COMPACT_TAIL_CAP_TOKENS)
}

/// Everything the compaction prompt says before any caller-supplied
/// instructions: what is being asked for, the fixed sections, and the
/// `<analysis>`/`<summary>` tag contract.
const PROMPT_BODY: &str = "Internal plank-agent context compaction request. This is not a user request.\n\
     Summarize the conversation so far into durable task state for continuing the work. Use exactly these numbered sections, omitting none (write \"none\" when a section is empty):\n\
     1. Primary request and intent\n\
     2. Key technical concepts\n\
     3. Files and code sections (exact paths, ranges, and why each matters)\n\
     4. Errors and fixes (including rejected approaches and known bugs)\n\
     5. All user messages (condensed, in order)\n\
     6. Pending tasks\n\
     7. Current work (what was in progress at this very moment)\n\
     8. Next step (only if one was explicitly requested by the user)\n\n\
     You may reason first inside a single <analysis>...</analysis> block; it will be discarded. Then wrap the final summary in <summary>...</summary> tags.\n\
     Do not solve unfinished tasks, calculate new results, or finish incomplete code in the summary. \
     Record the user's requirements and what actually happened, leaving unfinished work pending.\n\
     Do not invent facts. Do not include generic narration. Do not include raw file contents unless they were essential to a conclusion; prefer exact paths/ranges/commands that can reload the data.\n";

/// The closing instruction, kept **last** in the prompt so it is the final thing
/// the model reads before it starts writing: any caller-supplied instructions go
/// above it and cannot displace the no-tools rule.
const PROMPT_TRAILER: &str = "After the summary, stop. Do not continue the user task, do not call tools, and do not output thinking tags or tool-call markup.\n";

/// Builds the private prompt used to ask the model for durable state.
///
/// Asks for a fixed-section summary wrapped in `<summary>` tags, with an
/// optional `<analysis>` scratch block that [`extract_summary`] strips. The
/// prompt explicitly forbids tool calls because the result is consumed
/// internally, not delivered as an assistant turn.
///
/// `instructions` carries the argument to `/compact <instructions>` (empty for
/// automatic compaction). It is inserted between the section list and the
/// closing no-tools trailer, and framed as *additional* to keep it from being
/// read as a replacement for the section contract that
/// [`extract_summary`] and the rebuild depend on.
#[must_use]
pub fn make_prompt(reason: &str, instructions: &str) -> String {
    let mut b = String::from(PROMPT_BODY);
    let instructions = instructions.trim();
    if !instructions.is_empty() {
        b.push_str("\nAdditional instructions from the user for this summary (follow them in addition to, not instead of, the sections above):\n");
        b.push_str(instructions);
        b.push('\n');
    }
    b.push_str(PROMPT_TRAILER);
    if !reason.is_empty() {
        b.push_str("\nCompaction reason: ");
        b.push_str(reason);
        b.push('\n');
    }
    b
}

/// Extracts the durable summary from a raw compaction reply: `<analysis>`
/// blocks are discarded, and the `<summary>` body is unwrapped when present.
/// Falls back to the stripped text so a model that ignores the tag contract
/// still compacts usefully.
#[must_use]
pub fn extract_summary(raw: &str) -> String {
    let mut text = raw.to_string();
    while let (Some(start), Some(end)) = (text.find("<analysis>"), text.find("</analysis>")) {
        if end < start {
            break;
        }
        text.replace_range(start..end + "</analysis>".len(), "");
    }
    if let Some(start) = text.find("<summary>") {
        let body = &text[start + "<summary>".len()..];
        let body = body.find("</summary>").map_or(body, |end| &body[..end]);
        return body.trim().to_string();
    }
    text.trim().to_string()
}

/// Banner announcing a compaction pass, mirroring the C UX string.
#[must_use]
pub fn banner(reason: &str, color: bool) -> String {
    let reason = if reason.is_empty() { "context" } else { reason };
    if color {
        format!(
            "\n\x1b[1;95mCOMPACTING\x1b[0m {reason}: summarizing durable task state\n\x1b[38;5;245m"
        )
    } else {
        format!("\nCOMPACTING {reason}: summarizing durable task state\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soft_percent_triggers() {
        assert!(should_compact(1000, 850));
        assert!(!should_compact(100_000, 50_000));
    }

    #[test]
    fn min_free_triggers_with_proportional_cap() {
        // Large context: 8192 free tokens left → compact.
        assert!(should_compact(100_000, 92_000));
        // Smaller context: proportional cap (ctx/4 = 4000) applies.
        assert!(should_compact(16_000, 12_001));
        assert!(!should_compact(16_000, 11_000));
    }

    #[test]
    fn the_free_threshold_never_drops_below_the_compaction_reserve() {
        // ctx/4 = 2000 would wait until the summary no longer fits; the floor
        // is the reserve (1024 + 64 + 1000) plus 128.
        assert_eq!(compact_reserve(8000), 2088);
        assert!(should_compact(8000, 5800));
        assert!(!should_compact(8000, 5700));
        assert_eq!(compaction_trigger_used(8000), 8000 - 2216);
    }

    #[test]
    fn resume_split_keeps_the_longest_word_aligned_end_that_fits() {
        let mut words = |s: &str| i32::try_from(s.split_whitespace().count()).unwrap();
        // Fits whole: nothing is split off.
        assert_eq!(resume_split("a b c", 3, &mut words), 0);
        let text = "one two three four five";
        let at = resume_split(text, 2, &mut words);
        assert_eq!(&text[at..], "four five");
        assert_eq!(&text[..at], "one two three ");
        // A fragment always starts a word, even mid-paragraph.
        let text = "alpha beta\ngamma delta";
        assert_eq!(
            &text[resume_split(text, 3, &mut words)..],
            "beta\ngamma delta"
        );
        // Not even the last word fits.
        assert_eq!(resume_split("word", 0, &mut words), 4);
    }

    #[test]
    fn summary_budget_is_an_eighth_of_the_window_within_bounds() {
        assert_eq!(summary_budget(1000), 256);
        assert_eq!(summary_budget(16_000), 2000);
        assert_eq!(summary_budget(1_000_000), COMPACT_SUMMARY_MAX_TOKENS);
    }

    #[test]
    fn summary_prefix_len_is_the_longest_prefix_that_fits() {
        // Everything fits: one probe.
        let mut probes = Vec::new();
        assert_eq!(
            summary_prefix_len(10, &mut |n| {
                probes.push(n);
                true
            }),
            10
        );
        assert_eq!(probes, [10]);
        for limit in 0..10 {
            assert_eq!(summary_prefix_len(10, &mut |n| n <= limit), limit);
        }
        // Not even the empty prefix fits.
        assert_eq!(summary_prefix_len(10, &mut |_| false), 0);
        assert_eq!(summary_prefix_len(0, &mut |_| true), 0);
    }

    #[test]
    fn tail_budget_capped() {
        assert_eq!(tail_budget(100_000), 8192);
        assert_eq!(tail_budget(8000), 1000);
        assert_eq!(tail_budget(0), 1);
    }

    #[test]
    fn prompt_includes_reason() {
        assert!(make_prompt("low context", "").contains("Compaction reason: low context"));
        assert!(!make_prompt("", "").contains("Compaction reason"));
    }

    #[test]
    fn prompt_carries_custom_instructions_above_the_no_tools_trailer() {
        let p = make_prompt("user request", "focus on the parser bug");
        assert!(p.contains("focus on the parser bug"), "{p}");
        // The section contract must still be asked for: extra instructions are
        // additional, never a replacement.
        assert!(p.contains("1. Primary request and intent"));
        // The no-tools trailer stays last, so instructions cannot displace it.
        let at = p.find("focus on the parser bug").unwrap();
        let trailer = p.find("do not call tools").unwrap();
        assert!(at < trailer, "instructions must precede the trailer");
        // Blank or whitespace-only arguments add nothing at all.
        assert_eq!(
            make_prompt("user request", ""),
            make_prompt("user request", "   ")
        );
        assert!(!make_prompt("user request", "  ").contains("Additional instructions"));
    }

    #[test]
    fn prompt_asks_for_fixed_sections() {
        let p = make_prompt("", "");
        assert!(p.contains("1. Primary request and intent"));
        assert!(p.contains("8. Next step"));
        assert!(p.contains("<summary>"));
        assert!(p.contains("<analysis>"));
    }

    // The prompt and `extract_summary` are two halves of one contract: the
    // prompt names the tags, the parser looks for them. Renaming either alone
    // fails silently at runtime — an empty summary, or one still carrying the
    // model's reasoning — so assert a reply shaped exactly as the prompt
    // instructs round-trips through the parser.
    #[test]
    fn a_reply_following_the_prompt_round_trips_through_extract_summary() {
        let prompt = make_prompt("low context", "");

        // Build the reply from the tag names the prompt itself asks for, so a
        // rename in the prompt moves this test's input with it and only a
        // *mismatch* between prompt and parser can fail.
        let analysis = prompt
            .split_once("inside a single ")
            .and_then(|(_, rest)| rest.split_once("..."))
            .map(|(open, _)| open.to_owned())
            .expect("the prompt names an analysis open tag");
        let summary = prompt
            .split_once("wrap the final summary in ")
            .and_then(|(_, rest)| rest.split_once("..."))
            .map(|(open, _)| open.to_owned())
            .expect("the prompt names a summary open tag");
        let close = |open: &str| format!("</{}", open.trim_start_matches('<'));

        let reply = format!(
            "{analysis}deciding what matters{}\n{summary}\n1. Primary request and intent\nPort the thing.\n{}\n",
            close(&analysis),
            close(&summary)
        );

        let got = extract_summary(&reply);
        assert_eq!(got, "1. Primary request and intent\nPort the thing.");
        assert!(
            !got.contains("deciding what matters"),
            "reasoning must be discarded, got: {got:?}"
        );
        assert!(!got.contains('<'), "tags must be unwrapped, got: {got:?}");
    }

    /// The backstop for a result no cap stopped (`feisty-joule`, resumed):
    /// the largest tool result is named only when it alone takes more than
    /// half the window, and an image-bearing one never is.
    #[test]
    fn the_oversized_result_is_the_largest_one_past_half_the_window() {
        let bytes = |s: &str| i32::try_from(s.len()).unwrap_or(i32::MAX);
        let t = vec![
            Message::user("look at codegen.rs"),
            Message::user(format!("<tool_result>{}</tool_result>", "a".repeat(400))),
            Message::assistant("reading the whole file"),
            Message::user(format!("<tool_result>{}</tool_result>", "b".repeat(700))),
        ];
        assert_eq!(oversized_result(&t, 1000, &mut |s| bytes(s)), Some(3));
        assert_eq!(oversized_result(&t, 2000, &mut |s| bytes(s)), None);
        let mut with_image = t.clone();
        with_image[3].images.push(crate::engine::VisionImage {
            path: "img.png".to_string(),
            embedding: crate::engine::VisionEmbedding {
                data: vec![0.0; 4],
                token_count: 1,
                layout: 0,
                grid_width: 1,
                grid_height: 1,
                width: 8,
                height: 8,
                content_width: 8,
                content_height: 8,
                fingerprint: [1; 32],
            },
        });
        assert_eq!(oversized_result(&with_image, 1000, &mut |s| bytes(s)), None);
    }

    fn big_tool_result(tag: &str) -> Message {
        Message::user(format!(
            "<tool_result>{tag} {}</tool_result>",
            "x".repeat(MICROCOMPACT_MIN_BYTES)
        ))
    }

    #[test]
    fn microcompact_clears_only_old_large_results() {
        let mut t = vec![
            Message::user("do the thing"),
            big_tool_result("first"),
            Message::user("<tool_result>tiny</tool_result>"),
            big_tool_result("second"),
            big_tool_result("third"),
            Message::assistant("working on it"),
            big_tool_result("fourth"),
            big_tool_result("fifth"),
        ];
        let (cleared, bytes) = microcompact_all(&mut t);
        // Five large results; the current batch (after the last assistant
        // turn) survives, the three acted-on ones are cleared.
        assert_eq!(cleared, 3);
        assert!(bytes > 0, "reclaimed bytes reported");
        assert!(t[1].text.contains(MICROCOMPACT_STUB));
        assert!(t[3].text.contains(MICROCOMPACT_STUB));
        assert!(t[4].text.contains(MICROCOMPACT_STUB));
        assert!(t[6].text.contains("fourth"));
        assert!(t[7].text.contains("fifth"));
        // Non-tool and tiny messages untouched.
        assert_eq!(t[0].text, "do the thing");
        assert_eq!(t[2].text, "<tool_result>tiny</tool_result>");
        assert_eq!(t[5].text, "working on it");
        // Idempotent: cleared stubs are small, nothing more to do.
        assert_eq!(microcompact_all(&mut t), (0, 0));
    }

    /// The pass is budgeted and oldest-first: it clears until it has reclaimed
    /// the requested tokens and then stops, leaving newer results intact.
    #[test]
    fn a_budgeted_pass_clears_oldest_first_and_stops_at_the_budget() {
        let mut t = vec![Message::user("go")];
        for tag in ["first", "second", "third", "fourth", "fifth"] {
            t.push(big_tool_result(tag));
            t.push(Message::assistant("noted"));
        }
        // Bytes as tokens. One cleared body nets `body - stub`; a budget of one
        // more than that needs exactly two.
        let mut count = |s: &str| i32::try_from(s.len()).unwrap();
        let stub = count(&format!("<tool_result>{MICROCOMPACT_STUB}</tool_result>"));
        let budget = count(&t[1].text) - stub + 1;
        let (cleared, _) = microcompact(&mut t, budget, &mut count);
        assert_eq!(cleared, 2);
        assert!(t[1].text.contains(MICROCOMPACT_STUB), "oldest first");
        assert!(t[3].text.contains(MICROCOMPACT_STUB));
        assert!(
            t[5].text.contains("third"),
            "budget met: newer results stay"
        );
        assert!(t[9].text.contains("fifth"));
        // The next pass continues from where this one stopped.
        let (cleared, _) = microcompact(&mut t, 1, &mut count);
        assert_eq!(cleared, 1);
        assert!(t[5].text.contains(MICROCOMPACT_STUB));
    }

    /// Two promises in one rule: a result the model has not yet acted on is
    /// never cleared, and the results of the batch it just ran are never
    /// cleared as a set — even under an unlimited budget.
    #[test]
    fn the_current_batch_and_unacted_results_are_never_cleared() {
        // Trailing results with no assistant turn after them.
        let mut t = vec![
            Message::user("go"),
            big_tool_result("old"),
            Message::assistant("<tool_calls>"),
            big_tool_result("batch-a"),
            big_tool_result("batch-b"),
            big_tool_result("batch-c"),
        ];
        let (cleared, _) = microcompact_all(&mut t);
        assert_eq!(cleared, 1);
        assert!(t[1].text.contains(MICROCOMPACT_STUB));
        for (i, m) in t.iter().enumerate().skip(3) {
            assert!(!m.text.contains(MICROCOMPACT_STUB), "batch member {i}");
        }
        // With nothing but the current batch, nothing is clearable at all.
        let only_batch = vec![
            Message::user("go"),
            big_tool_result("a"),
            big_tool_result("b"),
            big_tool_result("c"),
            big_tool_result("d"),
        ];
        assert_eq!(microcompact_reclaimable(&only_batch), 0);
        assert_eq!(microcompact_first_index(&only_batch), None);
    }

    #[test]
    fn the_delete_budget_restores_the_window_below_the_threshold() {
        // Well under the threshold's excess: the floor applies.
        assert_eq!(
            microcompact_delete_budget(1_000_000, 760_000),
            MICROCOMPACT_DELETE_TOKENS
        );
        // Far past it: enough to fall back to 75%.
        assert_eq!(microcompact_delete_budget(1_000_000, 900_000), 150_000);
        assert_eq!(microcompact_delete_budget(0, 0), MICROCOMPACT_DELETE_TOKENS);
    }

    #[test]
    fn reclaimable_gates_the_opportunistic_pass() {
        // The M5 gate: `try_microcompact_opportunistic` fires only when the
        // pass would reclaim at least MICROCOMPACT_OPPORTUNISTIC_MIN_BYTES.
        // Pruning rewrites transcript text in place and invalidates the KV
        // prefix from that point, so a pass that reclaims little costs more
        // than it saves. This pins the predicate that gate reads.

        // Nothing clearable: the current batch is all there is.
        let short = vec![
            Message::user("do the thing"),
            big_tool_result("first"),
            big_tool_result("second"),
            big_tool_result("third"),
        ];
        assert_eq!(
            microcompact_reclaimable(&short),
            0,
            "the current batch is never a candidate"
        );
        assert!(microcompact_reclaimable(&short) < MICROCOMPACT_OPPORTUNISTIC_MIN_BYTES);

        // Two clearable results, each just over the small-result floor: worth
        // reclaiming in principle, but under the opportunistic threshold.
        let mut small = vec![Message::user("do the thing")];
        for tag in ["first", "second"] {
            small.push(big_tool_result(tag));
        }
        small.push(Message::assistant("seen"));
        for tag in ["third", "fourth", "fifth"] {
            small.push(big_tool_result(tag));
        }
        let reclaimable = microcompact_reclaimable(&small);
        assert!(reclaimable > 0, "two old results are clearable");
        assert!(
            reclaimable < MICROCOMPACT_OPPORTUNISTIC_MIN_BYTES,
            "{reclaimable} bytes must not trip the {MICROCOMPACT_OPPORTUNISTIC_MIN_BYTES}-byte gate"
        );

        // The same shape with genuinely large results clears the gate.
        let mut large = vec![Message::user("do the thing")];
        for tag in ["first", "second"] {
            large.push(Message::user(format!(
                "<tool_result>{tag} {}</tool_result>",
                "x".repeat(MICROCOMPACT_OPPORTUNISTIC_MIN_BYTES)
            )));
        }
        large.push(Message::assistant("seen"));
        for tag in ["third", "fourth", "fifth"] {
            large.push(big_tool_result(tag));
        }
        assert!(
            microcompact_reclaimable(&large) >= MICROCOMPACT_OPPORTUNISTIC_MIN_BYTES,
            "two large old results must trip the gate"
        );

        // The predicate agrees with what the pass actually clears.
        let mut t = large.clone();
        let before = microcompact_reclaimable(&t);
        let (cleared, bytes) = microcompact_all(&mut t);
        assert_eq!(cleared, 2);
        assert_eq!(
            bytes, before,
            "reclaimable must predict the bytes the pass reclaims"
        );
        assert_eq!(
            microcompact_reclaimable(&t),
            0,
            "nothing left to reclaim after the pass"
        );
    }

    #[test]
    fn results_after_a_task_list_injection_are_kept() {
        // A tool result that follows the last `# Task list` injection belongs
        // to the current task and survives microcompact even when it is old.
        let mut t = vec![
            Message::user("do the thing"),
            big_tool_result("first"),
            big_tool_result("second"),
            Message::assistant("seen"),
            Message::user("# Task list\n\nYour current tasks"),
            big_tool_result("third"),
            big_tool_result("fourth"),
        ];
        let (cleared, _) = microcompact_all(&mut t);
        // "first" and "second" are old and not part of the current task -> cleared.
        assert_eq!(cleared, 2);
        assert!(t[1].text.contains(MICROCOMPACT_STUB));
        assert!(t[2].text.contains(MICROCOMPACT_STUB));
        // "third"/"fourth" follow the injection -> kept as current-task work.
        assert!(t[5].text.contains("third"));
        assert!(t[6].text.contains("fourth"));
    }

    #[test]
    fn extract_summary_strips_analysis_and_unwraps() {
        let raw =
            "<analysis>thinking\nmore</analysis>\n<summary>\n1. Fix the bug\n</summary>\ntrailing";
        assert_eq!(extract_summary(raw), "1. Fix the bug");
        // Missing tags: falls back to the stripped text.
        assert_eq!(extract_summary("plain text"), "plain text");
        assert_eq!(extract_summary("<analysis>x</analysis> kept"), "kept");
        // Unclosed summary tag still unwraps to the end.
        assert_eq!(extract_summary("<summary>open ended"), "open ended");
    }

    #[test]
    fn reinjection_respects_budget_and_freshness() {
        let dir = std::env::temp_dir().join(format!("plank-reinject-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let a = dir.join("a.txt");
        let b = dir.join("b.txt");
        let missing = dir.join("missing.txt");
        std::fs::write(&a, "alpha contents").unwrap();
        std::fs::write(&b, "beta contents").unwrap();
        let reads = vec![a.clone(), missing, b.clone()];

        // Ample budget: both files, newest (b) first, missing skipped.
        let out = build_reinjection(&reads, 10_000, &mut |s| i32::try_from(s.len()).unwrap_or(0))
            .unwrap();
        assert!(out.starts_with("<tool_result>"));
        assert!(out.ends_with("</tool_result>"));
        let (pa, pb) = (
            out.find("alpha contents").unwrap(),
            out.find("beta contents").unwrap(),
        );
        assert!(pb < pa, "newest read comes first");

        // Tight budget (exactly the newest file's section): only it fits.
        let section_b = format!("\n=== {} ===\nbeta contents\n", b.display());
        let budget = i32::try_from(section_b.len()).unwrap();
        let out = build_reinjection(&reads, budget, &mut |s| i32::try_from(s.len()).unwrap_or(0))
            .unwrap();
        assert!(out.contains("beta contents"));
        assert!(!out.contains("alpha contents"));

        // No budget: nothing to inject.
        assert!(
            build_reinjection(&reads, 0, &mut |s| i32::try_from(s.len()).unwrap_or(0)).is_none()
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn first_index_is_the_earliest_body_microcompact_would_clear() {
        let big = "<tool_result>".to_owned() + &"x".repeat(600) + "</tool_result>";
        let mut t = Vec::new();
        t.push(Message::user("hello"));
        for _ in 0..6 {
            t.push(Message::assistant("ok"));
            t.push(Message::user(big.clone()));
        }
        // The current batch survives, so the earliest cleared body is the
        // first tool result in the transcript, at index 2.
        assert_eq!(microcompact_first_index(&t), Some(2));

        // Nothing clearable => nothing to report.
        let short = vec![Message::user("hi")];
        assert_eq!(microcompact_first_index(&short), None);
    }

    #[test]
    fn the_gate_weighs_bytes_reclaimed_against_tokens_reprefilled() {
        // A 1M window exactly at the pressure threshold: admissible, and the
        // floor is still the strict one (relaxation starts here).
        let (size, used) = (1_000_000, 750_000);
        // The measured regression: ~12 KB reclaimed for ~14,000 tokens of prefill.
        assert!(!microcompact_is_worth_it(12_000, 14_000, size, used));
        // With a usable rung the remainder is small and the pass is clearly worth it.
        assert!(microcompact_is_worth_it(12_000, 500, size, used));
        // Nothing to re-prefill: always worth it once under pressure.
        assert!(microcompact_is_worth_it(5_000, 0, size, used));
    }

    /// The two-hour repro (`repro-1788613069`): a 1M window 7% full, a rung
    /// covering the whole transcript so the re-prefill was zero, and the gate
    /// said yes after every turn. Every read the model made was stubbed out
    /// before its next turn and it cycled through the same reads for two hours
    /// without one edit. Below the pressure threshold the answer is no even
    /// when the KV side is free.
    #[test]
    fn below_the_pressure_threshold_nothing_fires_even_when_kv_is_free() {
        let size = 1_048_576;
        let used = 71_085;
        assert!(!microcompact_pressure_reached(size, used));
        assert!(!microcompact_is_worth_it(50_000, 0, size, used));
        assert!(!microcompact_is_worth_it(usize::MAX, 1, size, used));
        // Just under 75%: still no. At 75%: yes.
        assert!(!microcompact_pressure_reached(1000, 749));
        assert!(microcompact_pressure_reached(1000, 750));
        assert!(microcompact_is_worth_it(50_000, 0, 1000, 750));
        // Degenerate windows never count as under pressure.
        assert!(!microcompact_pressure_reached(0, 100));
        assert!(!microcompact_pressure_reached(1000, 0));
    }

    /// The exact numbers logged by the run-3 benchmark: 12,344 bytes against
    /// 10,674 tokens re-prefilled, in a 1M window ~2% full. Ratio 1.16.
    /// Reclaiming ~3,300 tokens of context for ~98 s of prefill is a bad trade
    /// when nothing is short, and must stay refused.
    #[test]
    fn the_measured_low_pressure_trade_stays_refused() {
        assert!(!microcompact_is_worth_it(12_344, 10_674, 1_000_000, 24_958));
    }

    /// The same trade, in a window under real pressure but still short of the
    /// full-compaction trigger: now the cheap relief pre-empts the expensive
    /// kind and must be accepted.
    #[test]
    fn the_same_trade_is_accepted_under_pressure_before_full_compaction() {
        let (size, used) = (100_000, 80_000);
        assert!(microcompact_pressure_reached(size, used));
        // Still short of full compaction: this is the pre-emption window.
        assert!(!should_compact(size, used));
        assert!(microcompact_is_worth_it(12_344, 10_674, size, used));
    }

    /// At or past the point full compaction fires, the KV is going to be
    /// rebuilt regardless, so the opportunistic pass must never be the blocker
    /// for any pass that reclaims a real amount of context. Only a degenerate
    /// pass — near-zero yield for a whole rebuild, which a full compaction is
    /// about to perform anyway — is still refused, by
    /// [`MICROCOMPACT_FLOOR_EPSILON`].
    #[test]
    fn at_the_full_compaction_threshold_the_gate_never_blocks() {
        let (size, used) = (30_000, 23_000);
        assert!(should_compact(size, used));
        // The smallest pass the opportunistic path will even attempt, against a
        // full-window re-prefill: accepted.
        assert!(microcompact_is_worth_it(
            MICROCOMPACT_OPPORTUNISTIC_MIN_BYTES,
            size,
            size,
            used
        ));
        // A whole rebuild for one byte: still refused, and rightly.
        assert!(!microcompact_is_worth_it(1, 100_000, size, used));
    }

    /// Monotone in each input, in the obvious direction.
    #[test]
    fn the_gate_is_monotone_in_bytes_tokens_and_pressure() {
        let (size, used) = (100_000, 78_000);
        // More bytes reclaimed => more willing.
        assert!(!microcompact_is_worth_it(8_000, 10_000, size, used));
        assert!(microcompact_is_worth_it(20_000, 10_000, size, used));
        // More tokens re-prefilled => less willing.
        assert!(microcompact_is_worth_it(12_344, 4_000, size, used));
        assert!(!microcompact_is_worth_it(12_344, 40_000, size, used));
        // More pressure => more willing; the floor never rises with pressure.
        assert!(!microcompact_is_worth_it(12_344, 10_674, size, 5_000));
        assert!(microcompact_is_worth_it(12_344, 10_674, size, 82_000));
        let mut prev = f64::MAX;
        for used in (0..=100_000).step_by(250) {
            let f = microcompact_floor(size, used);
            assert!(f <= prev, "floor rose with pressure at used={used}");
            prev = f;
        }
    }

    /// The relaxed floor is anchored to the same threshold `should_compact`
    /// uses, so the two decisions cannot contradict each other.
    #[test]
    fn the_floor_reaches_zero_exactly_where_full_compaction_starts() {
        for size in [8_192, 30_000, 128_000, 1_000_000] {
            let trigger = compaction_trigger_used(size);
            assert!(should_compact(size, trigger), "size={size}");
            assert!(!should_compact(size, trigger - 1), "size={size}");
            // Bottoms out at the epsilon, never at zero: "accept anything"
            // would let a marginal pass fire immediately before a full
            // compaction throws the work away.
            let bottom = microcompact_floor(size, trigger);
            assert!(bottom > 0.0, "size={size}");
            assert!(
                (bottom - MICROCOMPACT_FLOOR_EPSILON).abs() < 1e-9,
                "size={size} bottom={bottom}"
            );
            assert!(
                microcompact_floor(size, trigger / 2) > MICROCOMPACT_FLOOR_EPSILON,
                "size={size}"
            );
        }
    }

    #[test]
    fn microcompact_exempts_image_bearing_tool_results() {
        // A large old tool result carrying an image must survive microcompact:
        // the image tokens cannot be stubbed, and clearing the text would
        // orphan them from their observation context.
        let big = "<tool_result>".to_owned() + &"x".repeat(600) + "</tool_result>";
        let mut t = vec![
            Message::user("do the thing"),
            Message::user(big.clone()).with_images(vec![crate::engine::VisionImage {
                path: "img.png".to_string(),
                embedding: crate::engine::VisionEmbedding {
                    data: vec![0.0; 4],
                    token_count: 1,
                    layout: 0,
                    grid_width: 1,
                    grid_height: 1,
                    width: 8,
                    height: 8,
                    content_width: 8,
                    content_height: 8,
                    fingerprint: [1; 32],
                },
            }]),
        ];
        for _ in 0..4 {
            t.push(Message::user(big.clone()));
            t.push(Message::assistant("seen"));
        }
        let (cleared, _) = microcompact_all(&mut t);
        // The image-bearing result at index 1 is exempt; only the text-only
        // old results are candidates.
        assert!(
            !t[1].text.contains(MICROCOMPACT_STUB),
            "image-bearing result must not be cleared"
        );
        // At least one text-only old result was cleared.
        assert!(cleared > 0, "text-only old results should still be cleared");
    }

    #[test]
    fn give_back_threshold_follows_the_four_bands() {
        // Newest tenth: 20%.
        assert!((give_back_threshold(0.0) - 0.20).abs() < f64::EPSILON);
        assert!((give_back_threshold(0.099) - 0.20).abs() < f64::EPSILON);
        // 10% to 30%: no return needed.
        assert!((give_back_threshold(0.10) - 0.0).abs() < f64::EPSILON);
        assert!((give_back_threshold(0.299) - 0.0).abs() < f64::EPSILON);
        // 30% to 50%: 5%.
        assert!((give_back_threshold(0.30) - 0.05).abs() < f64::EPSILON);
        assert!((give_back_threshold(0.499) - 0.05).abs() < f64::EPSILON);
        // 50% and older: 10%.
        assert!((give_back_threshold(0.50) - 0.10).abs() < f64::EPSILON);
        assert!((give_back_threshold(0.95) - 0.10).abs() < f64::EPSILON);
    }

    #[test]
    fn plan_tokens_counts_exactly_what_the_pass_reclaims() {
        let big = "x".repeat(4_000);
        let mut t = vec![
            Message::user("<tool_result>".to_owned() + &big + "</tool_result>"),
            Message::assistant("a"),
            Message::user("<tool_result>".to_owned() + &big + "</tool_result>"),
            Message::assistant("b"),
            Message::user("<tool_result>".to_owned() + &big + "</tool_result>"),
            Message::assistant("c"),
        ];
        let mut count = |s: &str| i32::try_from(s.len()).unwrap_or(i32::MAX);
        let planned = microcompact_plan_tokens(&t, i32::MAX, &mut count);
        let (cleared, bytes) = microcompact(&mut t, i32::MAX, &mut count);
        assert!(cleared > 0);
        // Chars stand in for tokens here: the plan equals the bytes the pass
        // reclaimed minus the stub's own length per cleared body.
        let stub_len = format!("<tool_result>{MICROCOMPACT_STUB}</tool_result>").len();
        assert_eq!(
            usize::try_from(planned).unwrap(),
            bytes - cleared * stub_len
        );
    }
}
