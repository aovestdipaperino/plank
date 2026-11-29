//! Inkling's memory budget: how many positions a machine holds beside the
//! model file, and the RAM a window needs.
//!
//! Pure arithmetic, compiled in every build, because two callers share it:
//! `inklingengine` (feature `inkling`) sizes its default window and refuses
//! an open with it, and `enginefit` dims the engine menu's Inkling rows with
//! the same predicate, in builds without the engine too. Sharing the
//! predicate, not a copy of its constants, is what keeps the menu from
//! offering a machine the open then refuses.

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
            let need = ram_shortfall(16 * GIB, file, PER, 8_192).expect("short");
            assert!(ram_shortfall(need, file, PER, 8_192).is_none(), "{file}");
            assert!(
                ram_shortfall(need - 1, file, PER, 8_192).is_some(),
                "{file}"
            );
        }
    }
}
