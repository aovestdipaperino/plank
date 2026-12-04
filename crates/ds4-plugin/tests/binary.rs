// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The built `ds4-plugin` binary's exits that need no model: the stub of a
//! build without the C engine, and, with it, the command-line refusal and the
//! model-lock probe, which must answer before any open.
//!
//! Every run points `DS4_LOCK_FILE` at a temp file of its own and names a
//! model that does not exist, so a probe bug can never reach the real lock
//! (a live plank holds it) or load a model.

// With the engine but off macOS (refused at runtime) none of these tests run.
#![cfg_attr(all(ds4_engine, not(target_os = "macos")), allow(dead_code))]

use std::path::PathBuf;
use std::process::{Command, Output};

fn plugin(args: &[&str], lock: &std::path::Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ds4-plugin"))
        .args(args)
        .env("DS4_LOCK_FILE", lock)
        .output()
        .expect("ds4-plugin could not run")
}

fn temp_lock(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("ds4-plugin-{tag}-{}.lock", std::process::id()));
    std::fs::remove_file(&p).ok();
    p
}

const NO_MODEL: &str = "/nonexistent/ds4-plugin-test-model.gguf";

#[cfg(not(ds4_engine))]
#[test]
fn a_build_without_the_engine_says_so_and_exits_2_before_reading_anything() {
    let lock = temp_lock("stub");
    // Even a command line that would not parse: nothing is read.
    for args in [&[NO_MODEL][..], &["--bogus"], &[]] {
        let out = plugin(args, &lock);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert_eq!(
            String::from_utf8_lossy(&out.stderr),
            "ds4-plugin: built without the ds4 engine\n"
        );
        assert!(out.stdout.is_empty());
    }
    assert!(!lock.exists(), "the stub touched the lock file");
}

#[cfg(all(ds4_engine, target_os = "macos"))]
#[test]
fn a_bad_command_line_exits_2_with_the_usage() {
    let lock = temp_lock("usage");
    let out = plugin(&[NO_MODEL, "--bogus"], &lock);
    assert_eq!(out.status.code(), Some(2));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.starts_with("ds4-plugin: unknown option --bogus\nusage: ds4-plugin "),
        "{err}"
    );
    let out = plugin(&[NO_MODEL, "--temp", "0"], &lock);
    assert_eq!(out.status.code(), Some(2));
    assert!(out.stdout.is_empty());
}

#[cfg(all(ds4_engine, target_os = "macos"))]
#[test]
fn a_held_model_lock_exits_3_before_the_open() {
    let lock = temp_lock("held");
    let holder = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&lock)
        .unwrap();
    // `File::try_lock` is `flock(LOCK_EX | LOCK_NB)`, the lock the engine takes.
    holder.try_lock().expect("test setup should take the lock");
    std::fs::write(&lock, format!("{}\n", std::process::id())).unwrap();
    // The model does not exist: reaching the file check or the open would
    // exit 1, so a 3 shows the probe ran first.
    let out = plugin(&[NO_MODEL], &lock);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(3), "{err}");
    assert!(
        err.starts_with(&format!(
            "ds4-plugin: another plank (ds4) instance is already running (PID {}).",
            std::process::id()
        )),
        "{err}"
    );
    assert!(out.stdout.is_empty());
    drop(holder);
    std::fs::remove_file(&lock).ok();
}

#[cfg(all(ds4_engine, target_os = "macos"))]
#[test]
fn a_free_lock_goes_on_to_refuse_a_missing_model_without_opening_it() {
    let lock = temp_lock("free");
    let out = plugin(&[NO_MODEL], &lock);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(
        err.contains(&format!(
            "ds4-plugin: the model file {NO_MODEL} cannot be read"
        )),
        "{err}"
    );
    assert!(!err.contains("loading model"), "{err}");
    std::fs::remove_file(&lock).ok();
}
