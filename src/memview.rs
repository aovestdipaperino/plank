// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The memory pass's conversation, kept for the footer's `✍️` panel.
//!
//! The extraction pass (`Agent::process_memory_job`) is housekeeping, so
//! nothing it generates reaches the scrollback. What it says still has to be
//! readable on demand: clicking the footer's [`crate::status::MEMORY_MARK`],
//! or pressing Ctrl+B, opens a panel over this buffer. The pass streams into
//! it through [`ViewSink`], which `sub_sink_render_sink` hands out in place of
//! the null sink while the pass runs.
//!
//! Process-wide for the reason the `/toks` samples are: the pass runs on a
//! worker thread, and both the busy loop and the idle loop show the panel.
//! Only the latest pass is kept; each [`begin`] replaces the last one.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::viz::RenderSink;

/// The latest pass, as the panel shows it.
#[derive(Debug, Default)]
struct View {
    /// Bumped on every change, so a panel re-renders only when it is stale.
    seq: u64,
    /// The task the pass was handed: the extraction instructions, plus the
    /// conversation excerpt when the live session had moved on.
    task: String,
    /// Reasoning the model produced inside `<think>`.
    think: String,
    /// The reply proper: the verdict array.
    reply: String,
    /// How the pass ended; `None` while it runs or before any has run.
    outcome: Option<String>,
    /// Whether a pass is generating right now.
    running: bool,
    /// Whether any pass has started this process.
    started: bool,
}

#[cfg_attr(test, allow(dead_code))]
static VIEW: Mutex<View> = Mutex::new(View {
    seq: 0,
    task: String::new(),
    think: String::new(),
    reply: String::new(),
    outcome: None,
    running: false,
    started: false,
});

/// Set by Ctrl+B while a pass runs: stop it, and hold the queue until the
/// next turn instead of restarting at the next idle moment.
static HOLD: AtomicBool = AtomicBool::new(false);

#[cfg(not(test))]
fn with_view<R>(f: impl FnOnce(&mut View) -> R) -> R {
    // A poisoned lock only means a panic elsewhere mid-update; the text is
    // still worth showing.
    let mut g = VIEW
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    f(&mut g)
}

// Per thread under test: the lib tests run many memory passes in parallel,
// and a test that reads back what its own pass wrote must not see another's.
// A test's pass runs on its own thread.
#[cfg(test)]
thread_local! {
    static TEST_VIEW: std::cell::RefCell<View> = std::cell::RefCell::new(View::default());
}

#[cfg(test)]
fn with_view<R>(f: impl FnOnce(&mut View) -> R) -> R {
    TEST_VIEW.with(|v| f(&mut v.borrow_mut()))
}

/// Starts a new pass over `task`, replacing whatever the last one said.
pub fn begin(task: &str) {
    with_view(|v| {
        task.clone_into(&mut v.task);
        v.think.clear();
        v.reply.clear();
        v.outcome = None;
        v.running = true;
        v.started = true;
        v.seq = v.seq.wrapping_add(1);
    });
}

/// Records how the pass ended. Safe to call when no pass is running.
pub fn finish(outcome: impl Into<String>) {
    let outcome = outcome.into();
    with_view(|v| {
        v.running = false;
        v.outcome = Some(outcome);
        v.seq = v.seq.wrapping_add(1);
    });
}

/// Whether a pass is generating right now.
#[must_use]
pub fn is_running() -> bool {
    with_view(|v| v.running)
}

/// Changes whenever the view does, for cheap staleness checks.
#[must_use]
pub fn seq() -> u64 {
    with_view(|v| v.seq)
}

/// Asks the running pass to stop and the queue to wait for the next turn.
pub fn request_hold() {
    HOLD.store(true, Ordering::Relaxed);
}

/// Whether a hold was requested and not yet taken.
#[must_use]
pub fn hold_requested() -> bool {
    HOLD.load(Ordering::Relaxed)
}

/// Takes a pending hold request, clearing it.
#[must_use]
pub fn take_hold() -> bool {
    HOLD.swap(false, Ordering::Relaxed)
}

/// Wraps every line of `text` in `code`, so a style survives the panel's
/// line-by-line ANSI parsing.
fn styled_lines(out: &mut String, text: &str, code: &str) {
    for line in text.trim_end().lines() {
        out.push_str(code);
        out.push_str(line);
        out.push_str("\x1b[0m\n");
    }
}

/// The panel's text: the task, the reasoning, the reply and the outcome.
#[must_use]
pub fn render() -> String {
    with_view(|v| render_view(v))
}

fn render_view(v: &View) -> String {
    if !v.started {
        return "No memory pass has run in this session yet.\n\n\
                The pass runs at an idle moment after a turn; its conversation \
                shows here while it reads and after it ends."
            .to_owned();
    }
    let mut out = String::with_capacity(v.task.len() + v.think.len() + v.reply.len() + 256);
    out.push_str("\x1b[1mTask\x1b[0m\n");
    styled_lines(&mut out, &v.task, "\x1b[2m");
    if !v.think.trim().is_empty() {
        out.push_str("\n\x1b[1mThinking\x1b[0m\n");
        styled_lines(&mut out, &v.think, "\x1b[2;3m");
    }
    out.push_str("\n\x1b[1mReply\x1b[0m\n");
    if v.reply.trim().is_empty() {
        out.push_str(if v.running { "…\n" } else { "(none)\n" });
    } else {
        out.push_str(v.reply.trim_end());
        out.push('\n');
    }
    out.push('\n');
    match (&v.outcome, v.running) {
        (_, true) => out.push_str("\x1b[33mtaking notes… (Ctrl+B stops)\x1b[0m\n"),
        (Some(o), false) => {
            out.push_str("\x1b[36m");
            out.push_str(o);
            out.push_str("\x1b[0m\n");
        }
        (None, false) => {}
    }
    out
}

/// Streams the running pass into the view. Text arriving after [`finish`]
/// is dropped, so a late chunk cannot reopen a closed pass.
#[derive(Debug)]
pub struct ViewSink;

impl RenderSink for ViewSink {
    fn visible_text(&mut self, text: &str) {
        with_view(|v| {
            if v.running {
                v.reply.push_str(text);
                v.seq = v.seq.wrapping_add(1);
            }
        });
    }

    fn think_text(&mut self, text: &str) {
        with_view(|v| {
            if v.running {
                v.think.push_str(text);
                v.seq = v.seq.wrapping_add(1);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(task: &str) -> View {
        View {
            task: task.to_owned(),
            running: true,
            started: true,
            ..View::default()
        }
    }

    #[test]
    fn an_unstarted_view_says_no_pass_has_run() {
        assert!(render_view(&View::default()).contains("No memory pass has run"));
    }

    #[test]
    fn a_running_view_shows_task_thinking_reply_and_the_stop_hint() {
        let mut v = view("Extract memories.\nReply with JSON.");
        v.think.push_str("the user prefers tabs");
        v.reply.push_str("[{\"op\":\"ADD\"}]");
        let text = render_view(&v);
        let task = text.find("\x1b[1mTask").unwrap();
        let think = text.find("\x1b[1mThinking").unwrap();
        let reply = text.find("\x1b[1mReply").unwrap();
        assert!(task < think && think < reply, "{text}");
        assert!(text.contains("\x1b[2mReply with JSON.\x1b[0m\n"), "{text}");
        assert!(text.contains("[{\"op\":\"ADD\"}]"), "{text}");
        assert!(text.contains("Ctrl+B stops"), "{text}");
    }

    #[test]
    fn a_finished_view_shows_its_outcome_and_no_stop_hint() {
        let mut v = view("t");
        v.running = false;
        v.outcome = Some("memory completed in 3s".to_owned());
        let text = render_view(&v);
        assert!(text.contains("memory completed in 3s"), "{text}");
        assert!(!text.contains("Ctrl+B stops"), "{text}");
        assert!(text.contains("(none)"), "an empty reply says so: {text}");
        assert!(
            !text.contains("Thinking"),
            "no empty thinking section: {text}"
        );
    }
}
