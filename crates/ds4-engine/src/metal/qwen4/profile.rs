// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Where a Qwen4 Metal forward's time goes: the stages of the C's
//! `DS4_QWEN4_TIMING` (ds4.c ~59923-60070), behind `PLANK_QWEN4_TIMING`.
//!
//! Level 0 (unset, `0` or anything unparsable) is off: one relaxed load per
//! probe point. Level 1 times each forward call's host staging, encode, GPU
//! and read; level 2 also ends the batch after each stage group of a
//! prefill call and attributes the wall time to `ple`, `hc_attn`, `gdn`,
//! `attn`, `hc_ffn` and `moe`; level 3 does that for single-token decode
//! calls. Levels 2 and 3 insert syncs, so their totals are for shares, not
//! for tok/s (the bench refuses to record them). Values above 3 read as 3,
//! as the C clamps.
//!
//! Counters are process-wide nanoseconds; [`snapshot`] reads them,
//! [`reset`] zeroes them, [`line`] formats milliseconds per call.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// A timed stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Host staging: embedding rows, positions, PLE n-gram rows.
    Stage,
    /// Encoding the command batch.
    Encode,
    /// The command buffers' own GPU time.
    Gpu,
    /// Reading logits or the argmax back.
    Read,
    /// The PLE block (level 2/3).
    Ple,
    /// The attention-side hc mix (level 2/3).
    HcAttn,
    /// Gated `DeltaNet` layers (level 2/3).
    Gdn,
    /// Attention layers (level 2/3).
    Attn,
    /// The FFN-side hc combine and mix (level 2/3).
    HcFfn,
    /// The `MoE` (level 2/3).
    Moe,
}

/// Stages, in [`snapshot`] order.
pub const STAGES: usize = 10;

/// The stage names, in [`snapshot`] order.
pub const NAMES: [&str; STAGES] = [
    "stage", "encode", "gpu", "read", "ple", "hc_attn", "gdn", "attn", "hc_ffn", "moe",
];

fn index(s: Stage) -> usize {
    match s {
        Stage::Stage => 0,
        Stage::Encode => 1,
        Stage::Gpu => 2,
        Stage::Read => 3,
        Stage::Ple => 4,
        Stage::HcAttn => 5,
        Stage::Gdn => 6,
        Stage::Attn => 7,
        Stage::HcFfn => 8,
        Stage::Moe => 9,
    }
}

static NS: [AtomicU64; STAGES] = [const { AtomicU64::new(0) }; STAGES];

/// The level a `PLANK_QWEN4_TIMING` value selects: `None` (unset) and
/// anything that is not a number are 0, numbers above 3 are 3.
#[must_use]
pub fn parse_level(v: Option<&str>) -> u8 {
    v.and_then(|s| s.trim().parse::<u64>().ok())
        .map_or(0, |n| u8::try_from(n.min(3)).unwrap_or(3))
}

/// The timing level (`PLANK_QWEN4_TIMING`, read once).
#[must_use]
pub fn level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| parse_level(std::env::var("PLANK_QWEN4_TIMING").ok().as_deref()))
}

/// Adds `ns` nanoseconds to `s` (nothing at level 0).
pub fn add(s: Stage, ns: u64) {
    if level() > 0 {
        NS[index(s)].fetch_add(ns, Ordering::Relaxed);
    }
}

/// The counters now, nanoseconds per stage in [`NAMES`] order.
#[must_use]
pub fn snapshot() -> [u64; STAGES] {
    std::array::from_fn(|i| NS[i].load(Ordering::Relaxed))
}

/// Zeroes every counter.
pub fn reset() {
    for c in &NS {
        c.store(0, Ordering::Relaxed);
    }
}

/// `ns` as milliseconds per call over `per_calls` calls, every stage named:
/// `stage 0.120 encode 1.500 gpu 9.000 read 0.010 ple 0.000 ...`. The
/// forward prefixes it with `qwen4 forward(T=<t>) avg ms: `, the C's line.
#[must_use]
pub fn format_line(ns: &[u64; STAGES], per_calls: u64) -> String {
    let per = per_calls.max(1);
    NAMES
        .iter()
        .zip(ns)
        .map(|(n, &v)| {
            #[expect(
                clippy::cast_precision_loss,
                reason = "diagnostic milliseconds; exact to well past any run"
            )]
            let ms = v as f64 / 1e6 / per as f64;
            format!("{n} {ms:.3}")
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// [`format_line`] of the current counters.
#[must_use]
pub fn line(per_calls: u64) -> String {
    format_line(&snapshot(), per_calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_parsing() {
        assert_eq!(parse_level(None), 0);
        assert_eq!(parse_level(Some("0")), 0);
        assert_eq!(parse_level(Some("1")), 1);
        assert_eq!(parse_level(Some("2")), 2);
        assert_eq!(parse_level(Some("3")), 3);
        assert_eq!(parse_level(Some(" 2 ")), 2);
        assert_eq!(parse_level(Some("9")), 3);
        assert_eq!(parse_level(Some("yes")), 0);
        assert_eq!(parse_level(Some("")), 0);
        assert_eq!(parse_level(Some("-1")), 0);
    }

    #[test]
    fn line_format() {
        let mut ns = [0u64; STAGES];
        ns[0] = 2_000_000; // 2 ms over 4 calls
        ns[2] = 40_000_000;
        ns[9] = 1_200_000;
        assert_eq!(
            format_line(&ns, 4),
            "stage 0.500 encode 0.000 gpu 10.000 read 0.000 ple 0.000 hc_attn 0.000 \
             gdn 0.000 attn 0.000 hc_ffn 0.000 moe 0.300"
        );
        assert_eq!(format_line(&ns, 0), format_line(&ns, 1));
    }
}
