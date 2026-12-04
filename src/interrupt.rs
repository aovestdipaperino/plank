// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! SIGINT handling: Ctrl-C interrupts a generation instead of killing plank.
//!
//! Port of `agent_sigint_handler`: a signal-async-safe flag the generation
//! loop polls between tokens. At the prompt, Ctrl-C is handled by the line
//! editor instead.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

static SIGINT_PENDING: AtomicBool = AtomicBool::new(false);

/// Every SIGINT since startup, so a launch watcher can tell presses apart
/// even when something else clears [`SIGINT_PENDING`] in between.
static SIGINT_COUNT: AtomicU32 = AtomicU32::new(0);

extern "C" fn handle_sigint(_sig: libc::c_int) {
    // Only atomic operations: async-signal-safe.
    SIGINT_COUNT.fetch_add(1, Ordering::SeqCst);
    SIGINT_PENDING.store(true, Ordering::SeqCst);
}

/// How long after a first Ctrl-C during launch a second one still quits.
pub const LAUNCH_QUIT_WINDOW: Duration = Duration::from_secs(2);

/// Milliseconds since [`launch_epoch`] until which the "press again" hint is
/// showing; 0 when it is not.
static HINT_UNTIL_MS: AtomicU64 = AtomicU64::new(0);

fn launch_epoch() -> Instant {
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

fn ms_since_epoch() -> u64 {
    u64::try_from(launch_epoch().elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// True while the first Ctrl-C of a launch is waiting for its second, for a
/// screen to say so.
#[must_use]
pub fn launch_hint_active() -> bool {
    ms_since_epoch() < HINT_UNTIL_MS.load(Ordering::Relaxed)
}

/// Watches for a double Ctrl-C while plank launches, until dropped.
///
/// Launching has no event loop to read Ctrl-C: the model loads before any
/// screen exists, where the handler only raises a flag nobody polls, and the
/// warm screen blocks inside the engine's prefill. So a thread counts the
/// presses instead. The first calls `on_first` (and raises
/// [`launch_hint_active`]), a second within [`LAUNCH_QUIT_WINDOW`] calls
/// `on_quit`, which must leave the process. Neither press reaches the first
/// turn as an interrupt: the pending flag is cleared as they are seen.
#[derive(Debug)]
pub struct LaunchGuard {
    stop: Arc<AtomicBool>,
}

impl Drop for LaunchGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        HINT_UNTIL_MS.store(0, Ordering::Relaxed);
        clear();
    }
}

/// Starts watching; see [`LaunchGuard`].
#[must_use]
pub fn guard_launch(on_first: fn(), on_quit: fn()) -> LaunchGuard {
    let stop = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&stop);
    let mut seen = SIGINT_COUNT.load(Ordering::SeqCst);
    std::thread::spawn(move || {
        let mut first: Option<Instant> = None;
        while !flag.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(25));
            let count = SIGINT_COUNT.load(Ordering::SeqCst);
            if count == seen {
                if first.is_some_and(|t| t.elapsed() > LAUNCH_QUIT_WINDOW) {
                    first = None;
                }
                continue;
            }
            let presses = count.wrapping_sub(seen);
            seen = count;
            clear();
            if presses >= 2 || first.is_some_and(|t| t.elapsed() <= LAUNCH_QUIT_WINDOW) {
                on_quit();
                return;
            }
            first = Some(Instant::now());
            let until =
                ms_since_epoch() + u64::try_from(LAUNCH_QUIT_WINDOW.as_millis()).unwrap_or(0);
            HINT_UNTIL_MS.store(until, Ordering::Relaxed);
            on_first();
        }
    });
    LaunchGuard { stop }
}

/// Turns the terminal's signal keys (Ctrl-C raising SIGINT) on or off for
/// stdin. Raw mode switches them off, and a launch with no event loop wants
/// them back, so that Ctrl-C reaches [`guard_launch`]. A no-op off a terminal.
#[cfg(unix)]
pub fn set_signal_keys(on: bool) {
    // SAFETY: tcgetattr/tcsetattr on fd 0 with a zeroed termios they fill in;
    // a failure (not a terminal) leaves everything as it was.
    unsafe {
        let mut t: libc::termios = std::mem::zeroed();
        if libc::tcgetattr(0, &raw mut t) != 0 {
            return;
        }
        if on {
            t.c_lflag |= libc::ISIG;
        } else {
            t.c_lflag &= !libc::ISIG;
        }
        libc::tcsetattr(0, libc::TCSANOW, &raw const t);
    }
}

/// No signal keys to switch off this platform.
#[cfg(not(unix))]
pub fn set_signal_keys(_on: bool) {}

/// Installs the SIGINT handler; call once at startup.
pub fn install() {
    // Inkling's truncation replay polls the same flag, from inside the leaf
    // crate that cannot name this module.
    #[cfg(feature = "inkling")]
    native_engine::inklingengine::set_interrupt_poll(pending);
    // The ds4 engine reports its decoded tokens, its errors and its open
    // failures through hooks, so it needs no path back into this crate.
    engine_api::hooks::set_routed_token_hook(crate::status::note_routed_token);
    engine_api::hooks::set_error_log_hook(crate::errlog::log_error);
    engine_api::hooks::set_open_failure_detail_hook(crate::gguf::open_failure_detail);
    // SAFETY: handle_sigint only performs an atomic store, which is
    // async-signal-safe; libc::signal itself has no other preconditions.
    unsafe {
        libc::signal(
            libc::SIGINT,
            handle_sigint as *const () as libc::sighandler_t,
        );
    }
}

/// Raises the interrupt flag from something other than a signal.
///
/// The TUI reads keys itself, so an `Esc` pressed during a long command has to
/// reach the generation loop by the same route Ctrl-C takes — the loop polls
/// one flag, and it should not care which of the two set it.
pub fn request() {
    SIGINT_PENDING.store(true, Ordering::SeqCst);
}

/// True when a Ctrl-C arrived since the last [`clear`].
#[must_use]
pub fn pending() -> bool {
    SIGINT_PENDING.load(Ordering::SeqCst)
}

/// Clears the pending flag, returning whether it was set.
pub fn clear() -> bool {
    SIGINT_PENDING.swap(false, Ordering::SeqCst)
}

/// Serializes tests that raise [`request`] to simulate an interrupt: the flag
/// is one process-wide atomic, so two such tests running concurrently (the
/// default under `cargo test`) could otherwise see each other's flag. Callers
/// hold the guard for the whole time the flag may be set, and should still
/// [`clear`] it before dropping the guard so the next test starts clean.
///
/// Tests that merely *read* the flag need it too: a memory-pass test asks
/// `pending()` and sees "interrupted" if another test has raised it at that
/// moment. The guard is reentrant on a thread, so a helper that takes it and a
/// test body that takes it as well cannot deadlock each other.
#[cfg(test)]
pub(crate) fn test_guard() -> TestGuard {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let outermost = TEST_GUARD_DEPTH.with(|d| {
        d.set(d.get() + 1);
        d.get() == 1
    });
    TestGuard {
        _lock: outermost.then(|| {
            LOCK.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        }),
    }
}

#[cfg(test)]
thread_local! {
    /// How many [`TestGuard`]s this thread holds, so only the outermost takes
    /// the process-wide lock.
    static TEST_GUARD_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// What [`test_guard`] returns: holds the process-wide lock on the outermost
/// acquisition for a thread and nothing on a nested one.
#[cfg(test)]
pub(crate) struct TestGuard {
    _lock: Option<std::sync::MutexGuard<'static, ()>>,
}

#[cfg(test)]
impl Drop for TestGuard {
    fn drop(&mut self) {
        TEST_GUARD_DEPTH.with(|d| d.set(d.get() - 1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_raises_the_same_flag_as_a_signal() {
        let _guard = test_guard();
        clear();
        assert!(!pending());
        request();
        assert!(pending(), "an Esc must look like a Ctrl-C to the poller");
        clear();
    }

    #[test]
    fn flag_roundtrip() {
        let _guard = test_guard();
        SIGINT_PENDING.store(true, std::sync::atomic::Ordering::SeqCst);
        assert!(pending());
        assert!(clear());
        assert!(!pending());
        assert!(!clear());
    }

    static FIRST: AtomicBool = AtomicBool::new(false);
    static QUIT: AtomicBool = AtomicBool::new(false);

    fn wait_for(flag: &AtomicBool) -> bool {
        for _ in 0..80 {
            if flag.load(Ordering::SeqCst) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        false
    }

    #[test]
    fn a_second_launch_ctrl_c_quits_and_the_first_only_hints() {
        let _guard = test_guard();
        FIRST.store(false, Ordering::SeqCst);
        QUIT.store(false, Ordering::SeqCst);
        let watch = guard_launch(
            || FIRST.store(true, Ordering::SeqCst),
            || QUIT.store(true, Ordering::SeqCst),
        );
        handle_sigint(libc::SIGINT);
        assert!(wait_for(&FIRST), "the first press hints");
        assert!(launch_hint_active());
        assert!(
            !QUIT.load(Ordering::SeqCst),
            "the first press must not quit"
        );
        assert!(!pending(), "a launch press is not a turn interrupt");
        handle_sigint(libc::SIGINT);
        assert!(wait_for(&QUIT), "the second press quits");
        drop(watch);
        assert!(!launch_hint_active());
        clear();
    }
}
