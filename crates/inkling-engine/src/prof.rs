//! Optional timing instrumentation for profiling, off by default.
//!
//! `INKLING_PROF` selects a mode, read once per process:
//!
//! - unset (or any other value): off. Every hook is one load of a cached
//!   value and nothing is recorded, so the engine behaves exactly as without
//!   this module.
//! - `time`: wall and GPU time of every `kernels::Queue::run` (encode, commit
//!   to completion, `GPUStartTime`..`GPUEndTime`), the decode step's own
//!   phases, and the prefill's host syncs, without changing what runs.
//! - `kernels`: as `time`, and every dispatch of a `Queue::run` gets its own
//!   compute encoder with GPU timestamps sampled at its start and end
//!   (Apple GPUs sample only at stage boundaries), so each kernel's GPU time
//!   is recorded under the current scope. The extra encoders add GPU time of
//!   their own: compare the sum with a `time` run.
//! - `sections`: the prefill synchronizes the device at every section
//!   boundary of a layer and charges the time to that section (this adds
//!   syncs, so the total is slower than an unsectioned run).
//!
//! [`report`] returns and clears what was recorded.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// What the instrumentation records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Time,
    Kernels,
    Sections,
}

/// The mode from `INKLING_PROF`, read on the first call.
#[must_use]
pub(crate) fn mode() -> Mode {
    static M: OnceLock<Mode> = OnceLock::new();
    *M.get_or_init(|| match std::env::var("INKLING_PROF").as_deref() {
        Ok("time") => Mode::Time,
        Ok("kernels") => Mode::Kernels,
        Ok("sections") => Mode::Sections,
        _ => Mode::Off,
    })
}

/// Whether anything is recorded.
#[must_use]
pub fn on() -> bool {
    mode() != Mode::Off
}

thread_local! {
    static SCOPE: Cell<&'static str> = const { Cell::new("-") };
    static KERNEL: Cell<&'static str> = const { Cell::new("-") };
}

#[cfg_attr(
    not(all(feature = "candle", target_os = "macos")),
    allow(dead_code, reason = "only the macOS Metal path calls it")
)]
/// Names the work that follows on this thread (a no-op when off).
pub(crate) fn set_scope(s: &'static str) {
    if on() {
        SCOPE.with(|c| c.set(s));
    }
}

#[cfg_attr(
    not(all(feature = "candle", target_os = "macos")),
    allow(dead_code, reason = "only the macOS Metal path calls it")
)]
/// The current scope.
#[must_use]
pub(crate) fn scope() -> &'static str {
    SCOPE.with(Cell::get)
}

#[cfg_attr(
    not(all(feature = "candle", target_os = "macos")),
    allow(dead_code, reason = "only the macOS Metal path calls it")
)]
/// Records the kernel whose pipeline was just looked up (a no-op when off).
pub(crate) fn set_kernel(k: &'static str) {
    if on() {
        KERNEL.with(|c| c.set(k));
    }
}

#[cfg_attr(
    not(all(feature = "candle", target_os = "macos")),
    allow(dead_code, reason = "only the macOS Metal path calls it")
)]
/// The last kernel looked up on this thread.
#[must_use]
pub(crate) fn kernel() -> &'static str {
    KERNEL.with(Cell::get)
}

/// A count and a total in nanoseconds.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Acc {
    pub n: u64,
    pub ns: f64,
}

static ACC: Mutex<BTreeMap<(String, String), Acc>> = Mutex::new(BTreeMap::new());

/// Adds one event of `ns` nanoseconds under `(group, name)`.
pub(crate) fn add(group: &str, name: &str, ns: f64) {
    if let Ok(mut m) = ACC.lock() {
        let e = m.entry((group.to_string(), name.to_string())).or_default();
        e.n += 1;
        e.ns += ns;
    }
}

/// Nanoseconds since `t`.
#[must_use]
pub(crate) fn since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e9
}

/// Everything recorded, as `group name count total_ms mean_us` lines, and
/// clears it.
#[must_use]
pub fn report() -> String {
    let Ok(mut m) = ACC.lock() else {
        return String::new();
    };
    let mut s = String::new();
    for ((g, n), a) in m.iter() {
        #[expect(clippy::cast_precision_loss, reason = "event counts")]
        let mean = a.ns / 1e3 / a.n.max(1) as f64;
        let _ = writeln!(
            s,
            "{g:24} {n:28} {:8} {:12.3} ms {:10.2} us",
            a.n,
            a.ns / 1e6,
            mean
        );
    }
    m.clear();
    s
}

/// Charges the time between marks to named sections, synchronizing with
/// `sync` at every mark in [`Mode::Sections`]; free in every other mode.
#[derive(Debug)]
pub(crate) struct Lap {
    t: Option<Instant>,
    group: &'static str,
}

impl Lap {
    /// Starts at the current instant, after `sync` in [`Mode::Sections`].
    ///
    /// # Errors
    /// `sync` fails.
    pub(crate) fn new<E>(
        group: &'static str,
        sync: impl FnOnce() -> Result<(), E>,
    ) -> Result<Self, E> {
        if mode() == Mode::Sections {
            sync()?;
            Ok(Self {
                t: Some(Instant::now()),
                group,
            })
        } else {
            Ok(Self { t: None, group })
        }
    }

    /// Charges the time since the last mark to `name`, after `sync`.
    ///
    /// # Errors
    /// `sync` fails.
    pub(crate) fn mark<E>(
        &mut self,
        name: &str,
        sync: impl FnOnce() -> Result<(), E>,
    ) -> Result<(), E> {
        if let Some(t) = self.t {
            sync()?;
            add(self.group, name, since(t));
            self.t = Some(Instant::now());
        }
        Ok(())
    }
}
