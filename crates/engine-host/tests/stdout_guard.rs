//! `take_protocol_stdout` redirects fd 1 for the whole process, so the real
//! check runs in a child: this test binary re-executes itself with
//! `ENGINE_HOST_GUARD_CHILD` set, which turns `guard_child` into the code
//! under test.
#![cfg(unix)]

use std::io::{Read as _, Write as _};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const MARKER: &str = "PROTOCOL-MARKER";
const CHILD_ENV: &str = "ENGINE_HOST_GUARD_CHILD";

/// Runs only as the re-executed child; a no-op in a normal test run.
#[test]
fn guard_child() {
    if std::env::var_os(CHILD_ENV).is_none() {
        return;
    }
    let mut out = engine_host::take_protocol_stdout();
    println!("stray");
    out.write_all(MARKER.as_bytes()).unwrap();
    out.flush().unwrap();
    // A detached child that must not inherit the protocol descriptor.
    Command::new("sh")
        .args(["-c", "sleep 5"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    std::process::exit(0);
}

#[test]
fn protocol_stdout_is_separate_and_close_on_exec() {
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "guard_child", "--nocapture"])
        .env(CHILD_ENV, "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdout = child.stdout.take().unwrap();
    let mut stderr = child.stderr.take().unwrap();
    let err_thread = std::thread::spawn(move || {
        let mut s = String::new();
        stderr.read_to_string(&mut s).unwrap();
        s
    });
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut s = String::new();
        stdout.read_to_string(&mut s).unwrap();
        let _ = tx.send(s);
    });

    let start = Instant::now();
    let out = rx
        .recv_timeout(Duration::from_secs(4))
        .expect("stdout never reached EOF: the protocol descriptor leaked into a spawned child");
    // Well below the 5 s sleeper, with room for a loaded machine.
    assert!(start.elapsed() < Duration::from_secs(4));
    child.wait().unwrap();
    let err = err_thread.join().unwrap_or_default();

    assert!(out.contains(MARKER), "marker missing from stdout: {out:?}");
    assert!(
        !out.contains("stray"),
        "stray print leaked to stdout: {out:?}"
    );
    assert!(
        err.contains("stray"),
        "stray print missing from stderr: {err:?}"
    );
}
