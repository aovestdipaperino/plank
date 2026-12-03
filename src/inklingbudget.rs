//! Inkling's memory budget: how many positions a machine holds beside the
//! model file, and the RAM a window needs.
//!
//! Pure arithmetic, compiled in every build, because two callers share it:
//! `inklingengine` (feature `inkling`) sizes its default window and refuses
//! an open with it, and `enginefit` dims the engine menu's Inkling rows with
//! the same predicate, in builds without the engine too. Sharing the
//! predicate, not a copy of its constants, is what keeps the menu from
//! offering a machine the open then refuses. It also holds the compaction
//! arithmetic the floor is derived from ([`prompt_problem`]), which the agent
//! reads at session start to warn when a folder's real system prompt does
//! not fit the window ([`session_start_warning`]).

/// Tokens of the system prompt plank sends Inkling with its tools on and the
/// session-start context of an empty folder: the tools prompt
/// (`sysprompt::ToolSyntax::Inkling`), the cwd and date lines, no git status,
/// no `AGENTS.md`, no memory. Measured on both files (one tokenizer) through
/// the release binary: every launch's generate line read `live=6421`
/// (`tools/inkling_smoke.sh`, `PLANK_KV_DEBUG`). A real folder adds its
/// `AGENTS.md`, git status and memory on top.
///
/// The lib tests cannot tokenize without the model, so
/// `the_tools_prompt_has_not_grown_since_it_was_counted` pins the prompt's
/// byte length instead: when the prompt grows, re-count this.
pub(crate) const TOOLS_PROMPT_TOKENS: u64 = 6_421;

/// The smallest window Inkling opens, in tokens: the smallest multiple of
/// the 1,024-token window step in which [`TOOLS_PROMPT_TOKENS`] is usable.
///
/// Usable means two things, both read from plank's compaction rules
/// (`compact.rs`). A prompt is admitted only when it and the system prompt
/// leave `compact_reserve(ctx) + 128` free (`Agent::refuse_oversized_prompt`),
/// which 8,192 failed: 5,952 tokens admitted against 6,421 of system prompt,
/// so every prompt was refused. And a full compaction must land back below
/// its own trigger (`compaction_trigger_used`), or every turn compacts again:
/// what survives one is the system prompt, a summary of at most
/// `summary_budget(ctx)` and a verbatim tail of at most `tail_budget(ctx)`,
/// each an eighth of the window here, against a trigger at three quarters of
/// it. That needs a window of about twice the system prompt: 12,839 tokens
/// at least (computed from those functions by
/// `the_floor_is_the_smallest_usable_window_step`); 13,312 is the step above.
/// At it the first compaction fires after about 3,563 tokens of conversation
/// and a worst-case compaction lands 235 tokens under the trigger.
///
/// The floor sets the least RAM Inkling runs in: 43.9 GiB on the Unsloth
/// file and 49.0 GiB on mainline, with the two snapshot copies counted
/// ([`SNAPSHOT_COPIES`]). So a 48 GiB Mac runs the Unsloth file and is
/// refused the mainline one; at the old 8,192 floor it opened mainline into
/// a session that refused every prompt.
pub(crate) const MIN_WINDOW: u64 = 13_312;

/// Why Inkling refuses to open a `window`-token session of a model trained
/// on `trained` tokens, or `None` when the window is at least [`MIN_WINDOW`]
/// (or the whole trained context, when that is shorter).
///
/// The one text both refusals print: the engine's at open and the launch's
/// before a managed engine is downloaded
/// (`enginefit::inkling_refusal_before_download`), so a `-c` that is too
/// small never downloads a model, never maps one, and never opens a session
/// that then refuses every prompt.
pub(crate) fn window_refusal(window: u64, trained: u64) -> Option<String> {
    let floor = MIN_WINDOW.min(trained).max(1);
    (window < floor).then(|| {
        format!(
            "a {window}-token window is too small for Inkling: its tools system prompt is about \
             {TOOLS_PROMPT_TOKENS} tokens and compaction needs room beside it; use -c {floor} or \
             more, or leave -c out"
        )
    })
}

/// The dense weights the candle prefill uploads per session (1.3 GB on the
/// Unsloth file, 0.7 GB on mainline), rounded up.
pub(crate) const DENSE_UPLOAD_BYTES: u64 = 1_400_000_000;

/// The share of RAM the resident state may take: the mapped file, the
/// [`DENSE_UPLOAD_BYTES`] and the K/V plus checkpoints of every position.
///
/// All of it is GPU memory, and Metal caps a process's GPU working set at
/// the device's `recommendedMaxWorkingSetSize`, about two thirds of RAM on
/// the smaller Apple Silicon machines and three quarters on the larger ones.
/// The engine's own check (`metalbackend::check_kv_fits`) compares the K/V
/// alone against it, so a window sized from a larger share of RAM opens and
/// then pages or fails on the GPU. 70% sits between the two caps; the
/// constant is used instead of a query because the default window is sized
/// before any Metal device exists.
pub(crate) const RESIDENT_RAM_PERCENT: u64 = 70;

/// The share of RAM the resident state plus [`SNAPSHOT_COPIES`] snapshots of
/// a full window may take ([`snapshot_bytes`]).
///
/// `Engine::get_kv` copies the whole live state into one `Vec<u8>`
/// (`OwnedSession::snapshot`), 453,124 bytes a position on the real shape,
/// beside the resident copy. With the exactness flag on (the default) it is
/// not taken for fork snapshots, ladder rungs or memory prefills, but it is
/// at every turn end that moved the transcript (`Agent::save_payload_if_dirty`
/// writes the session payload), at exit, `/save`, a checkpoint, a rollback
/// and a GPU yield, so a long session pays it every turn. 90% leaves the
/// system a tenth of RAM during the copies.
pub(crate) const SNAPSHOT_PEAK_RAM_PERCENT: u64 = 90;

/// How many snapshots of the session are in memory at once at the peak.
///
/// Writing one makes two: `KVCache::persist` serializes the captured bytes
/// into a second buffer (`KVCache::encode`) before writing it, while the
/// capture is still held. Reading one back makes two too: `KVCache::from_file`
/// reads the file and `decode` copies its K/V out of it. Both are the shared
/// cache code every engine uses, so the budget counts the two copies rather
/// than changing how the cache is written.
pub(crate) const SNAPSHOT_COPIES: u64 = 2;

/// A snapshot's bytes beside each position's state: its token id.
const SNAPSHOT_TOKEN_BYTES: u64 = 4;

/// A snapshot's fixed bytes on the real shape (header, signature and the
/// recurrent state that does not grow with the window): the engine's own
/// measured figure (`inkling_engine::SNAPSHOT_FIXED_BYTES`, which the
/// `inkling` build asserts this equals), the mainline file's; the Unsloth
/// file's is one byte less (its layout name in the signature). A literal
/// here because this module is compiled in builds without the engine.
pub(crate) const SNAPSHOT_FIXED_BYTES: u64 = 8_468_766;

/// The bytes of a snapshot of `positions` positions of `per_position` bytes.
pub(crate) fn snapshot_bytes(positions: u64, per_position: u64) -> u64 {
    positions
        .saturating_mul(per_position.saturating_add(SNAPSHOT_TOKEN_BYTES))
        .saturating_add(SNAPSHOT_FIXED_BYTES)
}

/// The most positions `ram` holds beside the file: the resident state within
/// [`RESIDENT_RAM_PERCENT`], and the resident state plus [`SNAPSHOT_COPIES`]
/// snapshots of every position within [`SNAPSHOT_PEAK_RAM_PERCENT`].
pub(crate) fn positions_that_fit(ram: u64, file_len: u64, per_position: u64) -> u64 {
    if per_position == 0 {
        return u64::MAX;
    }
    let base = file_len.saturating_add(DENSE_UPLOAD_BYTES);
    let resident = (ram / 100 * RESIDENT_RAM_PERCENT).saturating_sub(base) / per_position;
    let peak = (ram / 100 * SNAPSHOT_PEAK_RAM_PERCENT)
        .saturating_sub(base.saturating_add(SNAPSHOT_COPIES * snapshot_bytes(0, per_position)))
        / per_position.saturating_add(
            SNAPSHOT_COPIES.saturating_mul(per_position.saturating_add(SNAPSHOT_TOKEN_BYTES)),
        );
    resident.min(peak)
}

/// The resident bytes and the peak bytes (resident plus [`SNAPSHOT_COPIES`]
/// snapshots) of a `window`-position session of a `file_len`-byte model.
pub(crate) fn resident_and_peak(file_len: u64, per_position: u64, window: u64) -> (u64, u64) {
    let resident = file_len
        .saturating_add(DENSE_UPLOAD_BYTES)
        .saturating_add(window.saturating_mul(per_position));
    let peak = resident
        .saturating_add(SNAPSHOT_COPIES.saturating_mul(snapshot_bytes(window, per_position)));
    (resident, peak)
}

/// The RAM a `window`-position session of a `file_len`-byte model needs, or
/// `None` when `ram` already holds it ([`positions_that_fit`]). The figure
/// is the least RAM that passes both shares; whether `ram` passes is decided
/// by [`positions_that_fit`] alone, so the engine's refusal and the menu's
/// dimming can never disagree at the boundary.
pub(crate) fn ram_shortfall(
    ram: u64,
    file_len: u64,
    per_position: u64,
    window: u64,
) -> Option<u64> {
    if positions_that_fit(ram, file_len, per_position) >= window {
        return None;
    }
    let (resident, peak) = resident_and_peak(file_len, per_position, window);
    Some(
        resident
            .div_ceil(RESIDENT_RAM_PERCENT)
            .max(peak.div_ceil(SNAPSHOT_PEAK_RAM_PERCENT))
            .saturating_mul(100),
    )
}

/// Gibibytes with one decimal, for [`memory_refusal`]: rounded up for what
/// is needed (`up`), so a figure never reads as smaller than the rule, and
/// down for what the machine has.
#[allow(clippy::cast_precision_loss)]
fn gib(bytes: u64, up: bool) -> String {
    let tenths = bytes as f64 * 10.0 / f64::from(1u32 << 30);
    let tenths = if up { tenths.ceil() } else { tenths.floor() };
    format!("{:.1}", tenths / 10.0)
}

/// Why a `window`-position session of a `file_len`-byte model does not fit
/// in `ram`, or `None` when it does ([`ram_shortfall`]). `ram` of 0 or
/// `u64::MAX` (unknown) never refuses.
///
/// The one text every memory refusal prints: the engine's at open
/// ([`open_refusal`], from the file's real size) and the launch's before a
/// managed engine is downloaded (`enginefit::inkling_refusal_before_download`,
/// from the catalog's size), so a small Mac reads the same sentence whether
/// or not the file is there.
pub(crate) fn memory_refusal(
    ram: u64,
    file_len: u64,
    per_position: u64,
    window: u64,
) -> Option<String> {
    if ram == 0 || ram == u64::MAX {
        return None;
    }
    let need = ram_shortfall(ram, file_len, per_position, window)?;
    Some(format!(
        "Inkling needs {} GiB of RAM for a {window}-token window: the {} GiB file, the {} GiB \
         dense upload and {} GiB of K/V and checkpoints within {RESIDENT_RAM_PERCENT}% of RAM, \
         and with them {SNAPSHOT_COPIES} copies of a {} GiB session snapshot (a turn end saves \
         one) within {SNAPSHOT_PEAK_RAM_PERCENT}%; this Mac has {} GiB",
        gib(need, true),
        gib(file_len, true),
        gib(DENSE_UPLOAD_BYTES, true),
        gib(window.saturating_mul(per_position), true),
        gib(snapshot_bytes(window, per_position), true),
        gib(ram, false)
    ))
}

/// Why Inkling refuses to open a session asked for `cap` positions of a model
/// trained on `trained` (the window it opens is the smaller of the two), or
/// `None` when it opens: a window below the floor ([`window_refusal`]), then
/// a window the RAM cannot hold ([`memory_refusal`]).
///
/// The engine calls this at open with the file's size and `trained` from its
/// header, and the launch before a managed download with the catalog's size
/// and no trained context (`u64::MAX`), so an explicit `-c` above what fits
/// is refused, with the same text, before anything is downloaded or mapped.
/// With no `-c`, `cap` is the default window, which fits wherever the floor
/// does, so only a machine below the floor is refused.
pub(crate) fn open_refusal(
    ram: u64,
    file_len: u64,
    per_position: u64,
    cap: u64,
    trained: u64,
) -> Option<String> {
    window_refusal(cap, trained)
        .or_else(|| memory_refusal(ram, file_len, per_position, cap.min(trained)))
}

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

    const GIB: u64 = 1 << 30;
    const PER: u64 = 453_120;

    /// The snapshot figure matches the PLIK layout of the real shape, and
    /// the peak counts two copies of it beside the resident state.
    #[test]
    fn a_full_window_snapshot_is_counted_at_its_real_size_twice() {
        assert_eq!(snapshot_bytes(1, PER), 453_124 + 8_468_766);
        assert_eq!(snapshot_bytes(32_768, PER), 14_856_435_998);
        let (resident, peak) = resident_and_peak(22_867_451_616, PER, 32_768);
        assert_eq!(resident, 22_867_451_616 + 1_400_000_000 + 32_768 * PER);
        assert_eq!(peak, resident + 2 * 14_856_435_998);
    }

    /// The RAM the floor needs on each shipped file, the figure the docs
    /// and the menu tests quote (43.9 and 49.0 GiB), and which share binds.
    #[test]
    fn the_floor_needs_43_9_and_49_0_gib() {
        for (file, want) in [(22_867_451_616_u64, 43.9), (27_820_099_264, 49.0)] {
            let need = ram_shortfall(0, file, PER, MIN_WINDOW).expect("short");
            #[allow(clippy::cast_precision_loss)]
            let got = (need as f64 / GIB as f64 * 10.0).ceil() / 10.0;
            assert!((got - want).abs() < 1e-9, "{file}: {got}");
            let (resident, peak) = resident_and_peak(file, PER, MIN_WINDOW);
            assert!(
                peak.div_ceil(SNAPSHOT_PEAK_RAM_PERCENT) > resident.div_ceil(RESIDENT_RAM_PERCENT),
                "the snapshot peak binds at the floor"
            );
        }
    }

    /// An explicit window above what fits is refused with the memory text
    /// at that window, not at the floor: 48 GiB holds 15,360 positions of
    /// the Unsloth file, not 32,768. The trained context caps the window
    /// checked, and a window below the floor is refused first, as too small.
    #[test]
    fn an_explicit_window_is_checked_at_its_own_size() {
        let (ram, file) = (48 * GIB, 22_867_451_616_u64);
        assert_eq!(open_refusal(ram, file, PER, 15_360, 1 << 20), None);
        let why = open_refusal(ram, file, PER, 32_768, 1 << 20).expect("refused");
        assert_eq!(Some(why.clone()), memory_refusal(ram, file, PER, 32_768));
        assert!(why.contains("for a 32768-token window"), "{why}");
        assert_eq!(
            open_refusal(ram, file, PER, 32_768, 15_360),
            None,
            "trained"
        );
        assert_eq!(
            open_refusal(ram, file, PER, 8_192, 1 << 20),
            window_refusal(8_192, 1 << 20)
        );
    }

    /// The memory refusal names the binding rule, rounds what is needed up
    /// and what there is down, and counts in GiB.
    #[test]
    fn the_memory_refusal_text() {
        assert_eq!(
            memory_refusal(24 * GIB, 22_867_451_616, PER, MIN_WINDOW).as_deref(),
            Some(
                "Inkling needs 43.9 GiB of RAM for a 13312-token window: the 21.3 GiB file, the \
                 1.4 GiB dense upload and 5.7 GiB of K/V and checkpoints within 70% of RAM, and \
                 with them 2 copies of a 5.7 GiB session snapshot (a turn end saves one) within \
                 90%; this Mac has 24.0 GiB"
            )
        );
        // a machine a hair under 48 GiB says 47.9, never 48.0
        let why = memory_refusal(48 * GIB - 1, 27_820_099_264, PER, MIN_WINDOW).unwrap();
        assert!(why.ends_with("this Mac has 47.9 GiB"), "{why}");
    }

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

    /// Just below the RAM it names a window is short, at it the window fits.
    #[test]
    fn the_named_ram_is_the_boundary() {
        for file in [22_867_451_616_u64, 27_820_099_264] {
            let need = ram_shortfall(16 * GIB, file, PER, MIN_WINDOW).expect("short");
            assert!(
                ram_shortfall(need, file, PER, MIN_WINDOW).is_none(),
                "{file}"
            );
            assert!(
                ram_shortfall(need - 1, file, PER, MIN_WINDOW).is_some(),
                "{file}"
            );
        }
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
    /// of `FLINT_NO_DRAFT_LINE` that every Inkling prompt now carries; about
    /// 30 tokens, well inside the floor's margin over the usable minimum.
    const COUNTED_PROMPT_BYTES: usize = 21_176;

    /// A window below the floor is refused with the text both refusals
    /// print; the floor itself, a larger window and a model trained on
    /// less are not.
    #[test]
    fn a_window_below_the_floor_is_refused() {
        assert_eq!(
            window_refusal(8_192, 1 << 20).as_deref(),
            Some(
                "a 8192-token window is too small for Inkling: its tools system prompt is about \
                 6421 tokens and compaction needs room beside it; use -c 13312 or more, or leave \
                 -c out"
            )
        );
        assert!(window_refusal(13_311, u64::MAX).is_some());
        assert_eq!(window_refusal(13_312, u64::MAX), None);
        assert_eq!(window_refusal(32_768, 1 << 20), None);
        assert_eq!(window_refusal(4_096, 4_096), None, "trained on 4,096");
        assert!(window_refusal(4_095, 4_096).is_some());
    }
}
