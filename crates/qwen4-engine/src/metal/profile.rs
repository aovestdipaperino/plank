// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Where a Metal step's wall time goes, for diagnosis only: process-wide
//! counters that stay off (one relaxed load per probe point) unless
//! `DS4_METAL_PROFILE=1` is set when the first probe runs.
//!
//! [`snapshot`] reads them; [`reset`] zeroes them. Times are nanoseconds.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// A phase of a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// `Batch::finish`: commit plus the wait for completion (wall).
    Wait,
    /// The GPU's own execution time of the committed command buffers.
    Gpu,
    /// Expert reads from the file into slots.
    ExpertRead,
    /// Engram table rows and the token embedding (host reads).
    Engram,
    /// `Caches::holds` plus any whole-state upload.
    Holds,
    /// The indexer scores read back and ranked on the host.
    Pick,
    /// Router logits read back and the experts chosen on the host.
    Route,
    /// `Caches::download_step`.
    Download,
    /// A whole step (or a whole chunk).
    Step,
}

const PHASES: usize = 9;

fn index(p: Phase) -> usize {
    match p {
        Phase::Wait => 0,
        Phase::Gpu => 1,
        Phase::ExpertRead => 2,
        Phase::Engram => 3,
        Phase::Holds => 4,
        Phase::Pick => 5,
        Phase::Route => 6,
        Phase::Download => 7,
        Phase::Step => 8,
    }
}

/// The phase names, in [`Snapshot::ns`] order.
pub const NAMES: [&str; PHASES] = [
    "wait",
    "gpu",
    "expert_read",
    "engram",
    "holds",
    "pick",
    "route",
    "download",
    "step",
];

static NS: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
static COUNT: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];

/// Whether profiling is on (`DS4_METAL_PROFILE=1`, read once).
#[must_use]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_METAL_PROFILE").is_ok_and(|v| v.trim() == "1"))
}

/// Adds `ns` nanoseconds and one occurrence to `p`.
pub fn add(p: Phase, ns: u64) {
    if enabled() {
        NS[index(p)].fetch_add(ns, Ordering::Relaxed);
        COUNT[index(p)].fetch_add(1, Ordering::Relaxed);
    }
}

/// A started timer for `p`, `None` when profiling is off.
#[must_use]
pub fn start() -> Option<Instant> {
    enabled().then(Instant::now)
}

/// Ends a timer from [`start`] into `p`.
pub fn end(p: Phase, t: Option<Instant>) {
    if let Some(t) = t {
        add(p, u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
    }
}

/// The counters at one moment.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Snapshot {
    /// Nanoseconds per phase, in [`NAMES`] order.
    pub ns: [u64; PHASES],
    /// Occurrences per phase.
    pub count: [u64; PHASES],
}

impl Snapshot {
    /// `self - earlier`, phase by phase.
    #[must_use]
    pub fn since(&self, earlier: &Self) -> Self {
        Self {
            ns: std::array::from_fn(|i| self.ns[i].saturating_sub(earlier.ns[i])),
            count: std::array::from_fn(|i| self.count[i].saturating_sub(earlier.count[i])),
        }
    }

    /// One line: each phase's milliseconds (and count) per `per` steps.
    #[must_use]
    pub fn line(&self, per: u64) -> String {
        let per = per.max(1);
        NAMES
            .iter()
            .enumerate()
            .map(|(i, n)| {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "diagnostic milliseconds; exact to well past any run"
                )]
                let ms = self.ns[i] as f64 / 1e6 / per as f64;
                format!("{n}={ms:.2}ms/{}", self.count[i] / per)
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// The counters now.
#[must_use]
pub fn snapshot() -> Snapshot {
    Snapshot {
        ns: std::array::from_fn(|i| NS[i].load(Ordering::Relaxed)),
        count: std::array::from_fn(|i| COUNT[i].load(Ordering::Relaxed)),
    }
}

/// Zeroes every counter.
pub fn reset() {
    for c in NS.iter().chain(&COUNT) {
        c.store(0, Ordering::Relaxed);
    }
}
