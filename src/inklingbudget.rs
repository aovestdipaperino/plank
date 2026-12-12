//! Inkling's memory budget, shared by the engine and the engine menu.
//!
//! The arithmetic lives in `crates/native-engine` (the leaf crate the engine
//! plugin links) and is re-exported here, so `crate::inklingbudget::*` paths
//! are unchanged. What stays in this file reads plank's compaction rules
//! (`compact.rs`), which belong to the root: [`prompt_problem`] and the
//! session-start warning built on it.

pub(crate) use native_engine::inklingbudget::*;

/// Why a window of `ctx` tokens cannot work for a system prompt (with its
/// session-start context) of `prompt` tokens by plank's compaction rules, or
/// `None` when it can.
///
/// Two things must hold, both read from `compact.rs`. A short message beside
/// the prompt must be admitted (`Agent::refuse_oversized_prompt` keeps
/// `compact_reserve(ctx) + 128` free), or every prompt is refused. And a
/// worst-case full compaction (the system prompt, a full summary and a full
/// verbatim tail) must land below the compaction trigger, or every turn
/// compacts again.
pub(crate) fn prompt_problem(ctx: i32, prompt: i32) -> Option<&'static str> {
    use crate::compact::{compact_reserve, compaction_trigger_used, summary_budget, tail_budget};
    /// `hi` and its user-turn markers, with room to spare.
    const SHORT_MESSAGE: i32 = 16;
    if prompt.saturating_add(SHORT_MESSAGE) >= ctx - compact_reserve(ctx) - 128 {
        return Some("every prompt will be refused as too large");
    }
    if prompt + summary_budget(ctx) + tail_budget(ctx) >= compaction_trigger_used(ctx) {
        return Some(
            "a compaction cannot get back under its own trigger, so turns will keep compacting",
        );
    }
    None
}

/// The smallest window step (a multiple of 1,024) from `from` up in which a
/// `prompt`-token system prompt has no [`prompt_problem`], or `None` below
/// `limit`.
pub(crate) fn smallest_usable_step(prompt: i32, from: i32, limit: i32) -> Option<i32> {
    let start = (from.max(1024) + 1023) / 1024 * 1024;
    (start..=limit)
        .step_by(1024)
        .find(|&c| prompt_problem(c, prompt).is_none())
}

/// What to tell an Inkling session at start when its real system prompt
/// (tools prompt plus the folder's `AGENTS.md`, git status and memory) of
/// `prompt` tokens does not work in its `ctx`-token window, or `None` when
/// it does. [`MIN_WINDOW`] is sized for the prompt of an empty folder
/// ([`TOOLS_PROMPT_TOKENS`]); a folder's own context comes on top, and the
/// engine cannot see it when it opens.
pub(crate) fn session_start_warning(ctx: i32, prompt: i32) -> Option<String> {
    let problem = prompt_problem(ctx, prompt)?;
    let fix = smallest_usable_step(prompt, ctx + 1, 1 << 20).map_or_else(
        || "a shorter AGENTS.md or memory".to_owned(),
        |c| format!("-c {c} or more (if RAM allows it), or a shorter AGENTS.md or memory"),
    );
    Some(format!(
        "warning: the system prompt and session context take {prompt} tokens of Inkling's \
         {ctx}-token window: {problem}; use {fix}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The session-start check: the empty-folder prompt fits the floor, a
    /// folder's context on top can make every turn compact or every prompt
    /// refused, and the warning names the smallest step that works.
    #[test]
    fn the_session_start_warning_follows_the_real_prompt() {
        let floor = i32::try_from(MIN_WINDOW).unwrap();
        let prompt = i32::try_from(TOOLS_PROMPT_TOKENS).unwrap();
        assert_eq!(session_start_warning(floor, prompt), None);
        // The default window of a 48 GiB Mac on the Unsloth file: the most
        // prompt it settles under is 7,679 tokens, 1,258 above the empty
        // folder's.
        assert_eq!(session_start_warning(15_360, 7_679), None);
        let settles = session_start_warning(15_360, 7_680).expect("warned");
        assert_eq!(
            settles,
            "warning: the system prompt and session context take 7680 tokens of Inkling's \
             15360-token window: a compaction cannot get back under its own trigger, so turns \
             will keep compacting; use -c 16384 or more (if RAM allows it), or a shorter \
             AGENTS.md or memory"
        );
        let refused = session_start_warning(floor, 11_000).expect("warned");
        assert!(
            refused.contains("every prompt will be refused as too large"),
            "{refused}"
        );
        assert_eq!(smallest_usable_step(prompt, 1, 1 << 20), Some(floor));
    }

    /// Whether a `ctx`-token window can hold a system prompt of `prompt`
    /// tokens by plank's own compaction rules ([`prompt_problem`]).
    fn usable(ctx: i32, prompt: i32) -> bool {
        prompt_problem(ctx, prompt).is_none()
    }

    /// The smallest window in which a `prompt`-token system prompt is
    /// [`usable`]. The eighths and quarters round down, so a window a few
    /// tokens past it can fail again; every window step from the next one
    /// up to the cap is usable.
    fn usable_minimum(prompt: i32) -> i32 {
        let cap = 32_768;
        let min = (1..=cap)
            .find(|&c| usable(c, prompt))
            .expect("usable below the cap");
        let next_step = (min + 1023) / 1024 * 1024;
        assert!(
            (next_step..=cap).step_by(1024).all(|c| usable(c, prompt)),
            "every step from {next_step} is usable"
        );
        min
    }

    /// The floor is the smallest window step in which the tools system
    /// prompt is usable: not below it (the 8,192 floor admitted no prompt at
    /// all), and not a step above it, so it cannot drift either way while
    /// the compaction rules or the counted prompt change.
    #[test]
    fn the_floor_is_the_smallest_usable_window_step() {
        let prompt = i32::try_from(TOOLS_PROMPT_TOKENS).unwrap();
        let floor = i32::try_from(MIN_WINDOW).unwrap();
        let min = usable_minimum(prompt);
        assert_eq!(min, 12_839, "the exact usable minimum");
        assert_eq!(floor % 1024, 0, "a whole window step");
        assert!(floor >= min, "floor {floor} below the usable minimum {min}");
        assert!(floor - 1024 < min, "floor {floor} a step above {min}");
        assert!(!usable(8_192, prompt), "the old floor");
    }

    /// The tools system prompt Inkling gets is no longer than when
    /// [`TOOLS_PROMPT_TOKENS`] was counted. When this fails the prompt grew:
    /// count it again on the real file (`tools/inkling_smoke.sh`, the
    /// `live=` of the generate line in the `PLANK_KV_DEBUG` log), update
    /// [`TOOLS_PROMPT_TOKENS`] and the bytes here, and let
    /// `the_floor_is_the_smallest_usable_window_step` say whether
    /// [`MIN_WINDOW`] must move.
    #[test]
    fn the_tools_prompt_has_not_grown_since_it_was_counted() {
        // The prompt reads `settings::active()` (commit signing); the defaults
        // are what the count was taken with.
        let _settings = crate::settings::install_for_test(crate::settings::Settings::default());
        for suspend in [true, false] {
            let text = crate::sysprompt::build_system_prompt_parts_with_wasm(
                "",
                &[],
                &[],
                crate::sysprompt::ToolSyntax::Inkling,
                suspend,
            )
            .text;
            assert!(
                text.len() <= COUNTED_PROMPT_BYTES,
                "the Inkling tools prompt is {} bytes (gpu suspend note {suspend}), {} more \
                 than when it was counted as {TOOLS_PROMPT_TOKENS} tokens",
                text.len(),
                text.len() - COUNTED_PROMPT_BYTES
            );
        }
    }

    /// The bytes of the Inkling tools prompt, with the GPU suspend note,
    /// when [`TOOLS_PROMPT_TOKENS`] was counted (21,053), plus the 123 bytes
    /// of `FLINT_NO_DRAFT_LINE` that every Inkling prompt now carries and the
    /// 140 bytes of the `agent` tool's "same response" sentence; about 60
    /// tokens together, well inside the floor's 473-token margin over the
    /// usable minimum.
    const COUNTED_PROMPT_BYTES: usize = 21_316;
}
