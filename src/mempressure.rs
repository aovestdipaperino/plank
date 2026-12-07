// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Memory-pressure sensing and the hysteresis that turns raw kernel levels
//! into yield/resume decisions.
//!
//! plank yields because *another* application is thrashing the machine: the
//! live KV session is anonymous and partly Metal-wired, so the kernel cannot
//! reclaim it, unlike the file-backed GGUF weights. Freeing the session is the
//! only memory plank can return that the kernel could not have taken itself.
//!
//! The decisions are asymmetric on purpose. Yielding is urgent, so it happens
//! on the first `Critical`. Resuming is expensive — it costs a re-prefill — so
//! it waits for a sustained `Normal`, and a minimum interval between yields
//! stops a re-prefill that re-triggers pressure from becoming a livelock.

/// Seconds of `Critical` required before yielding. Zero: the whole point is to
/// return wired memory to a thrashing system as fast as possible.
pub const YIELD_DWELL_SECS: u64 = 0;

/// Seconds of continuous `Normal` required before re-acquiring the session.
/// Long, because resuming costs a re-prefill and a premature resume pays it
/// twice.
pub const RESUME_DWELL_SECS: u64 = 30;

/// Minimum seconds between two yields. The livelock guard: a resume's own
/// re-prefill can re-trigger pressure, and yielding again immediately would
/// spend the session cycling instead of working. Being killed by the OOM
/// killer is preferable to an hour of re-prefilling in a loop.
pub const MIN_YIELD_INTERVAL_SECS: u64 = 120;

/// Kernel memory-pressure level, mirroring the dispatch source's three states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PressureLevel {
    Normal,
    Warn,
    Critical,
}

/// What the policy layer should do about the level just observed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// Nothing to do.
    Hold,
    /// Drop pure cache (ladder rungs). Invisible: costs only a deeper
    /// re-prefill later, which may never happen.
    ShedCache,
    /// Stop at a token boundary and free the live session.
    Yield,
    /// Re-acquire the session and restore from disk.
    Resume,
}

/// Phase of [`Hysteresis`]: either holding a live session (`Active`) or
/// yielded back to the OS (`Yielded`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PressurePhase {
    Active {
        /// True once cache has been shed for the current non-`Normal` episode.
        shed: bool,
        /// When the current run of `Critical` began.
        critical_since: Option<u64>,
    },
    Yielded {
        /// When the current run of `Normal` began.
        normal_since: Option<u64>,
    },
}

/// Turns a stream of raw levels into decisions, applying both dwells and the
/// minimum-interval guard.
///
/// Time is passed in rather than read, so the whole state machine is testable
/// with a mock clock and carries no platform dependency.
///
/// [`Self::observe`] never enters `Yielded` optimistically: it stamps
/// `last_yield` (so declined/suppressed attempts still respect the livelock
/// guard) and returns [`Decision::Yield`], and the caller transitions to
/// `Yielded` via [`Self::commit_yield`] only after actually freeing the
/// session. That makes the "phantom yield" state unrepresentable.
#[derive(Debug)]
pub struct Hysteresis {
    phase: PressurePhase,
    /// Timestamp of the last yield attempt (committed or declined), for the
    /// minimum-interval guard.
    last_yield: Option<u64>,
}

impl Default for Hysteresis {
    fn default() -> Self {
        Self::new()
    }
}

impl Hysteresis {
    #[must_use]
    pub fn new() -> Self {
        Self {
            phase: PressurePhase::Active {
                shed: false,
                critical_since: None,
            },
            last_yield: None,
        }
    }

    /// True while plank has given its session back to the system.
    #[must_use]
    pub fn is_yielded(&self) -> bool {
        matches!(self.phase, PressurePhase::Yielded { .. })
    }

    /// Whether [`MIN_YIELD_INTERVAL_SECS`] has elapsed since the last yield.
    ///
    /// The livelock guard has exactly one home, and this is it. [`Self::observe`]
    /// applies it to a turn-boundary yield; the mid-pass yield path never
    /// reaches `observe`, so it asks here instead. Without that the guard
    /// protects only half the paths that can yield, and sustained `Critical`
    /// makes every turn pay a full re-prefill that is cancelled at its first
    /// token — `warm_sync` is uncancellable by pressure, so the whole rebuild
    /// is paid before the cancel can be seen.
    #[must_use]
    pub fn yield_allowed_at(&self, now_secs: u64) -> bool {
        self.last_yield
            .is_none_or(|last| now_secs.saturating_sub(last) >= MIN_YIELD_INTERVAL_SECS)
    }

    /// Records that the session has been rebuilt, ending the yielded state.
    ///
    /// The yielded state ends when the KV is live again, not when `Normal` has
    /// dwelled: the first `generate` after a yield re-acquires the session, so
    /// anything still claiming "yielded" past that point is lying to the footer
    /// and suppressing the next episode's yield. `last_yield` is deliberately
    /// kept — the guard window measures yields, not resumes.
    pub fn note_resumed(&mut self) {
        self.phase = PressurePhase::Active {
            shed: false,
            critical_since: None,
        };
    }

    /// Commits a yield once the caller has actually released the session
    /// (whether decided by [`Self::observe`] or raised mid-pass by the cancel
    /// callback).
    pub fn commit_yield(&mut self, now_secs: u64) {
        self.phase = PressurePhase::Yielded { normal_since: None };
        self.last_yield = Some(now_secs);
    }

    /// Observes one level reading and returns the action it implies.
    pub fn observe(&mut self, level: PressureLevel, now_secs: u64) -> Decision {
        let yield_allowed = self.yield_allowed_at(now_secs);
        match &mut self.phase {
            PressurePhase::Yielded { normal_since } => match level {
                PressureLevel::Normal => {
                    let since = *normal_since.get_or_insert(now_secs);
                    if now_secs.saturating_sub(since) > RESUME_DWELL_SECS {
                        self.phase = PressurePhase::Active {
                            shed: false,
                            critical_since: None,
                        };
                        Decision::Resume
                    } else {
                        Decision::Hold
                    }
                }
                // Any non-Normal level clears a resume dwell in progress. The
                // clock restarts from the next observed Normal, not from this
                // reading: already given back everything there is to give.
                PressureLevel::Warn | PressureLevel::Critical => {
                    *normal_since = None;
                    Decision::Hold
                }
            },
            PressurePhase::Active {
                shed,
                critical_since,
            } => match level {
                PressureLevel::Normal => {
                    *shed = false;
                    *critical_since = None;
                    Decision::Hold
                }
                PressureLevel::Warn => {
                    *critical_since = None;
                    if *shed {
                        Decision::Hold
                    } else {
                        *shed = true;
                        Decision::ShedCache
                    }
                }
                PressureLevel::Critical => {
                    let since = *critical_since.get_or_insert(now_secs);
                    // YIELD_DWELL_SECS is 0 by design (see its doc comment), so
                    // this is always false today; kept so a future non-zero
                    // dwell needs no other change here.
                    #[allow(clippy::absurd_extreme_comparisons)]
                    if now_secs.saturating_sub(since) < YIELD_DWELL_SECS {
                        return Decision::Hold;
                    }
                    if !yield_allowed {
                        return Decision::Hold;
                    }
                    // Stay Active until the caller confirms with `commit_yield`,
                    // but stamp `last_yield` and `shed` now so a declined or
                    // suppressed yield still respects the livelock guard.
                    *shed = true;
                    *critical_since = None;
                    self.last_yield = Some(now_secs);
                    Decision::Yield
                }
            },
        }
    }
}

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

impl PressureLevel {
    fn as_u8(self) -> u8 {
        match self {
            Self::Normal => 0,
            Self::Warn => 1,
            Self::Critical => 2,
        }
    }

    /// Inverse of [`Self::as_u8`], which is the only thing that ever writes the
    /// atomic. The catch-all is `unreachable!` rather than a default so that a
    /// fourth variant is caught loudly here instead of degrading silently into
    /// "no pressure" — the one direction of this mapping that is unsafe to get
    /// wrong.
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Normal,
            1 => Self::Warn,
            2 => Self::Critical,
            other => unreachable!("PressureLevel::from_u8 fed a byte no as_u8 emits: {other}"),
        }
    }
}

/// Publishes the kernel's current memory-pressure level.
///
/// On macOS a `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` source writes the atomic
/// from its own queue. On Linux and Windows one shared thread polls the RAM
/// still available ([`poll`]) and writes the level each time it changes.
/// Where neither applies (and in unit tests off macOS, which must not depend
/// on the host's real memory) the atomic stays at `Normal`, so every consumer
/// behaves as though the machine were never under pressure.
#[derive(Debug, Clone)]
pub struct PressureSensor {
    level: Arc<AtomicU8>,
}

impl PressureSensor {
    /// Starts the sensor. Safe to call more than once; each call installs its
    /// own source, and plank installs exactly one at startup.
    #[must_use]
    pub fn start() -> Self {
        let level = Arc::new(AtomicU8::new(PressureLevel::Normal.as_u8()));
        #[cfg(target_os = "macos")]
        macos::install(&level);
        #[cfg(all(any(target_os = "linux", windows), not(test)))]
        poll::subscribe(&level);
        Self { level }
    }

    /// The most recent level the kernel reported.
    #[must_use]
    pub fn level(&self) -> PressureLevel {
        PressureLevel::from_u8(self.level.load(Ordering::SeqCst))
    }

    /// Drives the level directly, for tests and for `--force-pressure`-style
    /// manual exercise. Never called by the dispatch source.
    #[doc(hidden)]
    pub fn set_for_test(&self, level: PressureLevel) {
        self.level.store(level.as_u8(), Ordering::SeqCst);
    }
}

/// The polled sensor for systems with no pressure notification of their own.
///
/// macOS's levels come from the kernel's own reclaim state. Here they are
/// derived from the share of RAM still available, which on Linux already
/// counts reclaimable page cache, so the mapped GGUF weights do not read as
/// pressure.
pub mod poll {
    use super::PressureLevel;

    /// Available RAM, in percent of physical RAM, at or below which the level
    /// is `Warn`.
    pub const WARN_PERCENT: u64 = 10;

    /// Available RAM, in percent of physical RAM, at or below which the level
    /// is `Critical`.
    pub const CRITICAL_PERCENT: u64 = 5;

    /// The level for `available` bytes free out of `total`.
    #[must_use]
    pub fn level_for(available: u64, total: u64) -> PressureLevel {
        if total == 0 {
            return PressureLevel::Normal;
        }
        let percent = u128::from(available) * 100 / u128::from(total);
        if percent <= u128::from(CRITICAL_PERCENT) {
            PressureLevel::Critical
        } else if percent <= u128::from(WARN_PERCENT) {
            PressureLevel::Warn
        } else {
            PressureLevel::Normal
        }
    }

    #[cfg(all(any(target_os = "linux", windows), not(test)))]
    pub(super) use live::subscribe;

    #[cfg(all(any(target_os = "linux", windows), not(test)))]
    mod live {
        use super::super::{Arc, AtomicU8, Ordering, PressureLevel};
        use std::sync::{Mutex, Weak};
        use std::time::Duration;

        /// How often the thread reads available RAM.
        const PERIOD: Duration = Duration::from_secs(2);

        /// Every live sensor's level, and the level last polled.
        static SUBSCRIBERS: Mutex<(Vec<Weak<AtomicU8>>, Option<PressureLevel>)> =
            Mutex::new((Vec::new(), None));

        fn read() -> Option<PressureLevel> {
            let total = crate::platform::physical_memory()?;
            let available = crate::platform::available_memory()?;
            Some(super::level_for(available, total))
        }

        /// Adds `level` to the sensors the polling thread writes, starting the
        /// thread on first use. Edge-triggered like the macOS source: a sensor
        /// is written when the polled level changes, not on every poll.
        pub(in super::super) fn subscribe(level: &Arc<AtomicU8>) {
            static STARTED: std::sync::Once = std::sync::Once::new();
            let Ok(mut subs) = SUBSCRIBERS.lock() else {
                return;
            };
            if let Some(now) = subs.1 {
                level.store(now.as_u8(), Ordering::SeqCst);
            }
            subs.0.push(Arc::downgrade(level));
            STARTED.call_once(|| {
                if read().is_none() {
                    crate::engine::kv_debug(|| {
                        "mempressure: available RAM is unreadable; memory-pressure yielding is disabled for this run".to_owned()
                    });
                    return;
                }
                std::thread::spawn(run);
            });
        }

        fn run() {
            loop {
                if let Some(now) = read()
                    && let Ok(mut subs) = SUBSCRIBERS.lock()
                    && subs.1 != Some(now)
                {
                    subs.1 = Some(now);
                    subs.0.retain(|w| match w.upgrade() {
                        Some(level) => {
                            level.store(now.as_u8(), Ordering::SeqCst);
                            true
                        }
                        None => false,
                    });
                }
                std::thread::sleep(PERIOD);
            }
        }
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use super::{Arc, AtomicU8, Ordering, PressureLevel};
    use std::ffi::c_void;

    // libdispatch is part of libSystem, which every Rust binary already links
    // on macOS, so these need no build.rs change.
    const DISPATCH_MEMORYPRESSURE_NORMAL: usize = 0x01;
    const DISPATCH_MEMORYPRESSURE_WARN: usize = 0x02;
    const DISPATCH_MEMORYPRESSURE_CRITICAL: usize = 0x04;

    unsafe extern "C" {
        #[link_name = "_dispatch_source_type_memorypressure"]
        static SOURCE_TYPE_MEMORYPRESSURE: c_void;

        fn dispatch_source_create(
            ty: *const c_void,
            handle: usize,
            mask: usize,
            queue: *mut c_void,
        ) -> *mut c_void;
        fn dispatch_source_set_event_handler_f(
            source: *mut c_void,
            handler: Option<unsafe extern "C" fn(*mut c_void)>,
        );
        fn dispatch_set_context(object: *mut c_void, context: *mut c_void);
        fn dispatch_source_get_data(source: *mut c_void) -> usize;
        fn dispatch_resume(object: *mut c_void);
        fn dispatch_get_global_queue(identifier: isize, flags: usize) -> *mut c_void;
    }

    /// Leaked on purpose: the source lives for the process, and the handler
    /// dereferences this pointer from libdispatch's queue at arbitrary times.
    /// A drop would be a use-after-free with no upside — plank has exactly one
    /// sensor and it is meant to outlive every turn.
    ///
    /// SAFETY: `Ctx` holds a raw `*mut c_void` and is handed to libdispatch,
    /// which dereferences it from its own queue — a cross-thread transfer of a
    /// raw pointer, and the one unsound-if-wrong thing in this module. It is
    /// sound because of the construction order in [`install`], which is the
    /// order libdispatch documents:
    ///   1. `dispatch_source_create` returns the source *suspended*: no handler
    ///      can run yet, so nothing can observe a half-built `Ctx`.
    ///   2. The `Ctx` is fully initialised (both fields, including the source
    ///      pointer it will later read) *before* `dispatch_set_context`, so the
    ///      store that publishes it happens-after the initialisation.
    ///   3. The handler is installed only after the context, so the first call
    ///      that can possibly read `ctx` already sees the published pointer.
    ///   4. `dispatch_resume` is last: the source only starts firing once all of
    ///      the above is in place.
    ///   5. The `Ctx` is leaked and never mutated afterwards — the only interior
    ///      state is the `AtomicU8` behind the `Arc` — so the handler can hold a
    ///      shared reference from any thread for the life of the process with no
    ///      aliasing, no drop, and no data race.
    struct Ctx {
        level: Arc<AtomicU8>,
        source: *mut c_void,
    }

    unsafe extern "C" fn on_event(ud: *mut c_void) {
        // SAFETY: ud is the leaked Ctx we installed with dispatch_set_context.
        let ctx = unsafe { &*ud.cast::<Ctx>() };
        // SAFETY: source is the live dispatch source that invoked us.
        let data = unsafe { dispatch_source_get_data(ctx.source) };
        let level = if data & DISPATCH_MEMORYPRESSURE_CRITICAL != 0 {
            PressureLevel::Critical
        } else if data & DISPATCH_MEMORYPRESSURE_WARN != 0 {
            PressureLevel::Warn
        } else {
            PressureLevel::Normal
        };
        ctx.level.store(level.as_u8(), Ordering::SeqCst);
    }

    pub(super) fn install(level: &Arc<AtomicU8>) {
        let mask = DISPATCH_MEMORYPRESSURE_NORMAL
            | DISPATCH_MEMORYPRESSURE_WARN
            | DISPATCH_MEMORYPRESSURE_CRITICAL;
        // SAFETY: all four calls are the documented libdispatch construction
        // sequence; the queue is a global queue that always exists, and the
        // context outlives the source because it is leaked.
        unsafe {
            let queue = dispatch_get_global_queue(0, 0);
            let source = dispatch_source_create(
                std::ptr::addr_of!(SOURCE_TYPE_MEMORYPRESSURE),
                0,
                mask,
                queue,
            );
            if source.is_null() {
                // No sensor means plank never yields, which is the old
                // behaviour. Not worth failing startup over — but say so, or an
                // absent sensor is indistinguishable from a permanently quiet
                // machine for the rest of the run.
                crate::engine::kv_debug(|| {
                    "mempressure: dispatch_source_create returned null; memory-pressure yielding is disabled for this run".to_owned()
                });
                return;
            }
            let ctx = Box::into_raw(Box::new(Ctx {
                level: Arc::clone(level),
                source,
            }));
            dispatch_set_context(source, ctx.cast::<c_void>());
            dispatch_source_set_event_handler_f(source, Some(on_event));
            dispatch_resume(source);
        }
    }
}

/// The memory-pressure cancel flag `ui.rs` raises before a yield and reads
/// after the stop. No engine reads it today (the C engine that did is gone),
/// but the flag keeps its per-thread semantics, so the front end's
/// pressure-stop bookkeeping behaves the same either way.
mod cancel {
    use std::cell::Cell;

    thread_local! {
        /// Whether a memory-pressure cancel is raised on this thread.
        static PRESSURE: Cell<bool> = const { Cell::new(false) };
    }

    /// Raises a memory-pressure cancel on the calling thread.
    pub fn request_pressure_cancel() {
        PRESSURE.with(|f| f.set(true));
    }

    /// True when the last stop was a memory-pressure yield.
    #[must_use]
    pub fn cancelled_by_pressure() -> bool {
        PRESSURE.with(Cell::get)
    }

    /// Clears the cancel flag.
    pub fn clear_cancel() {
        PRESSURE.with(|f| f.set(false));
    }
}

pub use cancel::{cancelled_by_pressure, clear_cancel, request_pressure_cancel};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polled_levels_follow_the_available_share() {
        let gib = 1u64 << 30;
        assert_eq!(poll::level_for(50 * gib, 100 * gib), PressureLevel::Normal);
        assert_eq!(poll::level_for(11 * gib, 100 * gib), PressureLevel::Normal);
        assert_eq!(poll::level_for(10 * gib, 100 * gib), PressureLevel::Warn);
        assert_eq!(poll::level_for(6 * gib, 100 * gib), PressureLevel::Warn);
        assert_eq!(poll::level_for(5 * gib, 100 * gib), PressureLevel::Critical);
        assert_eq!(poll::level_for(0, 100 * gib), PressureLevel::Critical);
        assert_eq!(poll::level_for(0, 0), PressureLevel::Normal);
    }

    #[test]
    fn critical_yields_immediately() {
        let mut h = Hysteresis::new();
        assert_eq!(h.observe(PressureLevel::Normal, 0), Decision::Hold);
        assert_eq!(
            h.observe(PressureLevel::Critical, 1),
            Decision::Yield,
            "yielding is the urgent direction; it must not wait on a dwell"
        );
    }

    #[test]
    fn warn_sheds_cache_without_yielding() {
        let mut h = Hysteresis::new();
        assert_eq!(h.observe(PressureLevel::Warn, 0), Decision::ShedCache);
        assert_eq!(
            h.observe(PressureLevel::Warn, 1),
            Decision::Hold,
            "shedding is edge-triggered: there is nothing left to drop"
        );
    }

    #[test]
    fn resume_waits_for_the_full_dwell() {
        let mut h = Hysteresis::new();
        assert_eq!(h.observe(PressureLevel::Critical, 0), Decision::Yield);
        h.commit_yield(0);
        assert_eq!(
            h.observe(PressureLevel::Normal, 1),
            Decision::Hold,
            "the first Normal only starts the clock; it proves nothing yet"
        );
        assert_eq!(
            h.observe(PressureLevel::Normal, 1 + RESUME_DWELL_SECS),
            Decision::Hold,
            "the dwell is measured from the first Normal, and is exclusive"
        );
        assert_eq!(
            h.observe(PressureLevel::Normal, 2 + RESUME_DWELL_SECS),
            Decision::Resume
        );
    }

    #[test]
    fn a_dip_back_to_critical_restarts_the_resume_dwell() {
        let mut h = Hysteresis::new();
        assert_eq!(h.observe(PressureLevel::Critical, 0), Decision::Yield);
        h.commit_yield(0);
        h.observe(PressureLevel::Normal, 1);
        assert_eq!(
            h.observe(PressureLevel::Critical, 2),
            Decision::Hold,
            "already yielded: a second Critical has nothing to free"
        );
        assert_eq!(
            h.observe(PressureLevel::Normal, 2 + RESUME_DWELL_SECS),
            Decision::Hold,
            "the dwell restarts at the dip, so it has not elapsed yet"
        );
        assert_eq!(
            h.observe(PressureLevel::Normal, 3 + 2 * RESUME_DWELL_SECS),
            Decision::Resume
        );
    }

    #[test]
    fn a_flap_produces_exactly_one_yield() {
        let mut h = Hysteresis::new();
        let mut yields = 0;
        for (t, level) in [
            (0, PressureLevel::Warn),
            (1, PressureLevel::Critical),
            (2, PressureLevel::Warn),
            (3, PressureLevel::Critical),
            (4, PressureLevel::Warn),
            (5, PressureLevel::Critical),
        ] {
            if h.observe(level, t) == Decision::Yield {
                h.commit_yield(t);
                yields += 1;
            }
        }
        assert_eq!(yields, 1, "a flap must not yield once per spike");
    }

    #[test]
    fn an_external_yield_is_reconciled() {
        let mut h = Hysteresis::new();
        // A mid-generation yield happens through the cancel callback, not
        // through observe(); the state machine has to be told.
        h.commit_yield(0);
        assert!(h.is_yielded());
        assert_eq!(
            h.observe(PressureLevel::Critical, 1),
            Decision::Hold,
            "already yielded: there is nothing left to free"
        );
        assert_eq!(
            h.observe(PressureLevel::Normal, 2 + RESUME_DWELL_SECS),
            Decision::Hold,
            "the first Normal after the dip only starts the clock"
        );
        assert_eq!(
            h.observe(PressureLevel::Normal, 3 + 2 * RESUME_DWELL_SECS),
            Decision::Resume,
            "a mid-pass yield must still get its matching resume"
        );
    }

    #[test]
    fn min_interval_suppresses_a_second_yield() {
        let mut h = Hysteresis::new();
        assert_eq!(h.observe(PressureLevel::Critical, 0), Decision::Yield);
        h.commit_yield(0);
        // Resume needs two Normals spanning the dwell, then go critical again
        // well inside the guard window.
        assert_eq!(
            h.observe(PressureLevel::Normal, 1 + RESUME_DWELL_SECS),
            Decision::Hold
        );
        assert_eq!(
            h.observe(PressureLevel::Normal, 2 + 2 * RESUME_DWELL_SECS),
            Decision::Resume
        );
        assert_eq!(
            h.observe(PressureLevel::Critical, 3 + 2 * RESUME_DWELL_SECS),
            Decision::Hold,
            "a re-prefill that re-triggers pressure must not yield again at once"
        );
        assert_eq!(
            h.observe(PressureLevel::Critical, 1 + MIN_YIELD_INTERVAL_SECS),
            Decision::Yield,
            "past the guard window, pressure is actionable again"
        );
    }

    #[test]
    fn an_uncommitted_yield_stays_active_and_can_be_retried() {
        let mut h = Hysteresis::new();
        assert_eq!(h.observe(PressureLevel::Critical, 0), Decision::Yield);
        assert!(
            !h.is_yielded(),
            "observe never commits Yielded without commit_yield"
        );
        assert_eq!(
            h.observe(PressureLevel::Critical, 1),
            Decision::Hold,
            "an uncommitted yield still respects the min-interval guard"
        );
        assert_eq!(
            h.observe(PressureLevel::Critical, 1 + MIN_YIELD_INTERVAL_SECS),
            Decision::Yield,
            "past the guard window, pressure is actionable again"
        );
    }

    #[test]
    fn a_single_normal_reading_never_resumes() {
        let mut h = Hysteresis::new();
        assert_eq!(h.observe(PressureLevel::Critical, 0), Decision::Yield);
        h.commit_yield(0);
        assert_eq!(
            h.observe(PressureLevel::Normal, 10_000),
            Decision::Hold,
            "one sample proves time passed, not that the machine was quiet"
        );
    }

    #[test]
    fn a_fresh_sensor_reports_normal() {
        let s = PressureSensor::start();
        assert_eq!(
            s.level(),
            PressureLevel::Normal,
            "no reading yet must never look like pressure"
        );
    }

    #[test]
    fn the_sensor_round_trips_every_level() {
        let s = PressureSensor::start();
        for level in [
            PressureLevel::Warn,
            PressureLevel::Critical,
            PressureLevel::Normal,
        ] {
            s.set_for_test(level);
            assert_eq!(s.level(), level);
        }
    }
}
