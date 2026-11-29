//! Inkling's memory budget: how many positions a machine holds beside the
//! model file, and the RAM a window needs.
//!
//! Pure arithmetic, compiled in every build, because two callers share it:
//! `inklingengine` (feature `inkling`) sizes its default window and refuses
//! an open with it, and `enginefit` dims the engine menu's Inkling rows with
//! the same predicate, in builds without the engine too. Sharing the
//! predicate, not a copy of its constants, is what keeps the menu from
//! offering a machine the open then refuses.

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
/// No Apple Silicon RAM size sits between the 36 GiB that is refused and
/// the 48 GiB that holds 14,336 positions of the mainline file, so the raise
/// from 8,192 changes no real machine's verdict.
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

/// The share of RAM the resident state plus one snapshot of a full window
/// may take ([`snapshot_bytes`]).
///
/// `Engine::get_kv` copies the whole live state into one `Vec<u8>`
/// (`OwnedSession::snapshot`), 453,124 bytes a position on the real shape,
/// beside the resident copy. With the exactness flag on (the default) it is
/// not taken for fork snapshots, ladder rungs or memory prefills, but it is
/// at every turn end that moved the transcript (the session payload), at
/// exit, `/save`, a checkpoint, a rollback and a GPU yield, so a full window
/// pays it every turn. Under [`RESIDENT_RAM_PERCENT`] alone the peak reaches
/// 96.6% of RAM where 32,768 positions first fit (52 GiB on the Unsloth
/// file: 39.12 GB resident + 14.86 GB snapshot of 55.88 GB); 90% leaves the
/// system a tenth of RAM during the copy.
pub(crate) const SNAPSHOT_PEAK_RAM_PERCENT: u64 = 90;

/// A snapshot's bytes beside each position's state: its token id.
const SNAPSHOT_TOKEN_BYTES: u64 = 4;

/// A snapshot's fixed bytes on the real shape (header and the recurrent
/// state that does not grow with the window).
const SNAPSHOT_FIXED_BYTES: u64 = 8_468_696;

/// The bytes of a snapshot of `positions` positions of `per_position` bytes.
pub(crate) fn snapshot_bytes(positions: u64, per_position: u64) -> u64 {
    positions
        .saturating_mul(per_position.saturating_add(SNAPSHOT_TOKEN_BYTES))
        .saturating_add(SNAPSHOT_FIXED_BYTES)
}

/// The most positions `ram` holds beside the file: the resident state within
/// [`RESIDENT_RAM_PERCENT`], and the resident state plus a snapshot of every
/// position within [`SNAPSHOT_PEAK_RAM_PERCENT`].
pub(crate) fn positions_that_fit(ram: u64, file_len: u64, per_position: u64) -> u64 {
    if per_position == 0 {
        return u64::MAX;
    }
    let base = file_len.saturating_add(DENSE_UPLOAD_BYTES);
    let resident = (ram / 100 * RESIDENT_RAM_PERCENT).saturating_sub(base) / per_position;
    let peak = (ram / 100 * SNAPSHOT_PEAK_RAM_PERCENT)
        .saturating_sub(base.saturating_add(snapshot_bytes(0, per_position)))
        / per_position
            .saturating_mul(2)
            .saturating_add(SNAPSHOT_TOKEN_BYTES);
    resident.min(peak)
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
    let resident = file_len
        .saturating_add(DENSE_UPLOAD_BYTES)
        .saturating_add(window.saturating_mul(per_position));
    let peak = resident.saturating_add(snapshot_bytes(window, per_position));
    Some(
        resident
            .div_ceil(RESIDENT_RAM_PERCENT)
            .max(peak.div_ceil(SNAPSHOT_PEAK_RAM_PERCENT))
            .saturating_mul(100),
    )
}

/// Gigabytes (2^30 bytes) with one decimal, for [`memory_refusal`].
#[allow(clippy::cast_precision_loss)]
fn gb(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / f64::from(1u32 << 30))
}

/// Why a `window`-position session of a `file_len`-byte model does not fit
/// in `ram`, or `None` when it does ([`ram_shortfall`]). `ram` of 0 or
/// `u64::MAX` (unknown) never refuses.
///
/// The one text both refusals print: the engine's at open
/// (`inklingengine::memory_refusal`, from the file's real size) and the
/// launch's before a managed engine is downloaded
/// (`enginefit::inkling_refusal_before_download`, from the catalog's size),
/// so a small Mac reads the same sentence whether or not the file is there.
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
        "Inkling needs {} GB of RAM for a {window}-token window ({} GB file, {} GB dense \
         upload, {} GB of K/V, kept within {RESIDENT_RAM_PERCENT}% of RAM); this Mac has {} GB",
        gb(need),
        gb(file_len),
        gb(DENSE_UPLOAD_BYTES),
        gb(window.saturating_mul(per_position)),
        gb(ram)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    const PER: u64 = 453_120;

    /// The snapshot figure matches the PLIK layout of the real shape.
    #[test]
    fn a_full_window_snapshot_is_counted_at_its_real_size() {
        assert_eq!(snapshot_bytes(1, PER), 453_124 + 8_468_696);
        assert_eq!(snapshot_bytes(32_768, PER), 14_856_435_928);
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
    /// tokens by plank's own compaction rules: a short message beside it is
    /// admitted (`Agent::refuse_oversized_prompt`), and a worst-case full
    /// compaction (the system prompt, a full summary and a full verbatim
    /// tail) lands below the compaction trigger.
    fn usable(ctx: i32, prompt: i32) -> bool {
        use crate::compact::{
            compact_reserve, compaction_trigger_used, summary_budget, tail_budget,
        };
        /// `hi` and its user-turn markers, with room to spare.
        const SHORT_MESSAGE: i32 = 16;
        let admitted = prompt + SHORT_MESSAGE < ctx - compact_reserve(ctx) - 128;
        let settles =
            prompt + summary_budget(ctx) + tail_budget(ctx) < compaction_trigger_used(ctx);
        admitted && settles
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
                false,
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
    /// when [`TOOLS_PROMPT_TOKENS`] was counted.
    const COUNTED_PROMPT_BYTES: usize = 21_053;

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
