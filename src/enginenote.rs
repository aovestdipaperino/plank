// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! One-line notes from a hosted engine (a plugin respawned after a crash).
//!
//! The note is raised from inside a generate call, where the front end's
//! output log is out of reach. Off the TUI it goes to stderr, dimmed; while
//! the TUI owns the terminal a raw stderr write would paint over the
//! frame, so the line waits here and the TUI's loop moves it into its
//! output log (`drain`) the next time it comes round, which is when the turn
//! that raised it has returned.

use std::sync::Mutex;

/// Most notes kept while the TUI is up; the oldest go first. A plugin that
/// keeps crashing is capped by its respawn limit long before this.
const MAX_PENDING: usize = 16;

static PENDING: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Shows `line`: dimmed on stderr, or queued for the TUI while it is up.
pub fn post(line: &str) {
    post_with(line, crate::stderrline::tui_active(), &PENDING);
}

fn post_with(line: &str, tui: bool, queue: &Mutex<Vec<String>>) {
    if !tui {
        eprintln!("\x1b[2m{line}\x1b[0m");
        return;
    }
    let mut q = queue
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if q.len() == MAX_PENDING {
        q.remove(0);
    }
    q.push(line.to_owned());
}

/// The queued notes, oldest first, leaving the queue empty.
#[must_use]
pub fn drain() -> Vec<String> {
    drain_from(&PENDING)
}

fn drain_from(queue: &Mutex<Vec<String>>) -> Vec<String> {
    std::mem::take(
        &mut *queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_note_raised_under_the_tui_waits_and_drains_once_in_order() {
        let q = Mutex::new(Vec::new());
        post_with("one", true, &q);
        post_with("two", true, &q);
        assert_eq!(drain_from(&q), ["one", "two"]);
        assert!(drain_from(&q).is_empty());
    }

    #[test]
    fn a_note_off_the_tui_is_not_queued() {
        let q = Mutex::new(Vec::new());
        post_with("loose", false, &q);
        assert!(drain_from(&q).is_empty());
    }

    #[test]
    fn the_queue_drops_the_oldest_past_its_cap() {
        let q = Mutex::new(Vec::new());
        for i in 0..MAX_PENDING + 3 {
            post_with(&i.to_string(), true, &q);
        }
        let got = drain_from(&q);
        assert_eq!(got.len(), MAX_PENDING);
        assert_eq!(got[0], "3");
    }
}
