// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The real `ds4-plugin` binary on a real checkpoint, driven by
//! [`PluginEngine`] over its stdio: the engine conformance suite, a KV handle
//! round trip, a clean shutdown and a respawn after a kill.
//!
//! Every test is `#[ignore]`d: it loads a model and takes the machine's model
//! lock (`/tmp/ds4.lock`, or `DS4_LOCK_FILE`), which a running plank holds, so
//! run it by hand with plank closed:
//!
//! ```sh
//! PLANK_TEST_DS4_MODEL=~/.plank/ds4flash.gguf \
//!   cargo test --offline -p ds4-plugin --test hosted_ds4 -- --ignored --test-threads=1
//! ```
//!
//! - `PLANK_TEST_DS4_MODEL` (required): the checkpoint. Without it each test
//!   fails with a message saying so.
//! - `PLANK_TEST_DS4_SSD` (optional, any value): passes
//!   `--tuning-json '{"ssd_streaming":true}'`. A bare V4.1 checkpoint is far
//!   larger than the RAM budget of even a 128 GiB Mac, and plank turns SSD
//!   streaming on for it by itself; the plugin leaves that decision to its
//!   caller, so this test must say it.
//! - `PLANK_TEST_DS4_SYNTAX` (optional): the tool-call syntax id the
//!   checkpoint speaks, `dsml41` by default (`dsml` for V4, `qwen` for Qwen).
//!   The client refuses a plugin whose handshake names another.
//!
//! What the checkpoint is decides some capabilities (vision needs a vision
//! projector, decide needs the answer letters to tokenise), so those are taken
//! from the handshake and only checked for consistency; the ones the engine
//! always has (asides, multiplexing, handles) are asserted outright.

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use engine_api::engine::{
    Engine, EngineEvent, GenerationOptions, GenerationStats, Prompt, ThinkMode,
};
use engine_api::gguf;
use engine_client::PluginEngine;
use engine_conformance::{Expect, ExpectedCaps, run};
use trace_stream::syntax::ToolSyntax;

const CTX: i32 = 8192;
/// A real checkpoint takes minutes to map and warm.
const LOAD_TIMEOUT: Duration = Duration::from_mins(20);

/// One model lock per machine: the tests of this file run one at a time even
/// when the harness starts them on several threads.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn model() -> PathBuf {
    let path = std::env::var_os("PLANK_TEST_DS4_MODEL")
        .map(PathBuf::from)
        .expect("set PLANK_TEST_DS4_MODEL to the checkpoint to test");
    assert!(path.is_file(), "{} is not a file", path.display());
    path
}

fn syntax() -> String {
    std::env::var("PLANK_TEST_DS4_SYNTAX").unwrap_or_else(|_| "dsml41".to_owned())
}

fn command() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_ds4-plugin"));
    cmd.arg(model()).args(["--ctx", &CTX.to_string()]);
    if std::env::var_os("PLANK_TEST_DS4_SSD").is_some() {
        cmd.args(["--tuning-json", r#"{"ssd_streaming":true}"#]);
    }
    cmd
}

/// A plugin process behind [`PluginEngine::spawn_command`], failing after
/// [`LOAD_TIMEOUT`] instead of hanging when the handshake never ends.
fn spawn() -> PluginEngine {
    let cmd = command();
    let syntax = syntax();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(PluginEngine::spawn_command(cmd, &syntax));
    });
    rx.recv_timeout(LOAD_TIMEOUT)
        .expect("ds4-plugin never completed the handshake")
        .unwrap()
}

fn opts() -> GenerationOptions {
    GenerationOptions {
        n_predict: 8,
        ctx_size: CTX,
        temperature: 0.0,
        think_mode: ThinkMode::Off,
        ..GenerationOptions::default()
    }
}

fn say(e: &mut dyn Engine, flat: &str) -> (String, GenerationStats) {
    let mut text = String::new();
    let stats = e
        .generate(
            Prompt::Flat(flat),
            &opts(),
            &|| false,
            &|| false,
            &mut |ev| {
                if let EngineEvent::Text(t) = ev {
                    text.push_str(&t);
                }
            },
        )
        .unwrap();
    (text, stats)
}

const SYSTEM: &str = "You are a terse assistant.";
const T1: &str = "[system]\nYou are a terse assistant.\n[user]\nSay hello.\n";
const T2: &str = "[system]\nYou are a terse assistant.\n[user]\nName a colour.\n";

#[test]
#[ignore = "needs PLANK_TEST_DS4_MODEL and the model lock"]
fn ds4_plugin_passes_the_conformance_suite() {
    let _guard = serial();
    let mut wire = spawn();

    // Always true of Ds4Engine, whatever the checkpoint.
    assert!(wire.supports_aside());
    assert!(wire.supports_forked_aside());
    assert!(wire.supports_multiplexing());
    assert!(wire.supports_handles());
    assert!(wire.ctx_size() > 0);
    // Checkpoint-dependent: consistency with the file, not a fixed value.
    assert!(
        !wire.has_vision() || gguf::supports_vision(&model()),
        "vision advertised for a checkpoint that cannot take it"
    );
    let name = wire.model_name();
    assert!(!name.is_empty());
    assert_eq!(
        ToolSyntax::for_model_name(&name).id(),
        syntax(),
        "the checkpoint {name:?} does not speak the syntax the test expects \
         (set PLANK_TEST_DS4_SYNTAX)"
    );

    let expect = Expect {
        kv_by_path: true,
        caps: ExpectedCaps::of(&wire),
    };
    let report = run(&mut wire, &expect);
    drop(wire);
    assert!(report.ok(), "{report:#?}");
    for must in ["caps", "aside", "forked_aside", "multiplexed", "handles"] {
        assert!(
            report.passed.contains(&must),
            "{must} did not run: {report:#?}"
        );
    }
}

/// A snapshot taken mid-session restores the session it captured: the same
/// greedy tokens follow from the same point after a detour.
#[test]
#[ignore = "needs PLANK_TEST_DS4_MODEL and the model lock"]
fn a_handle_restores_the_point_it_captured() {
    let _guard = serial();
    let mut wire = spawn();
    wire.warm_reset(SYSTEM).unwrap();
    say(&mut wire, T1);
    let h = wire.snapshot_handle().unwrap();

    let (first, first_stats) = say(&mut wire, T2);
    assert!(first_stats.generated > 0, "nothing was generated");
    // A detour that moves the session off the snapshot.
    say(&mut wire, T1);

    wire.restore_handle(h).unwrap();
    let (again, again_stats) = say(&mut wire, T2);
    assert_eq!(again, first);
    assert_eq!(again_stats.generated, first_stats.generated);

    wire.drop_handle(h);
    assert!(wire.restore_handle(h).is_err(), "a dropped handle restored");
}

/// Dropping the client (Shutdown on the request pipe) ends the process on its
/// own, with success, and frees the model lock for the next process.
#[test]
#[ignore = "needs PLANK_TEST_DS4_MODEL and the model lock"]
fn dropping_the_client_ends_the_plugin_with_success() {
    let _guard = serial();
    let mut child = command()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let (stdin, stdout) = (child.stdin.take().unwrap(), child.stdout.take().unwrap());
    let (tx, rx) = mpsc::channel();
    let syntax = syntax();
    std::thread::spawn(move || {
        let _ = tx.send(PluginEngine::from_streams(stdout, stdin, &syntax));
    });
    let engine = rx
        .recv_timeout(LOAD_TIMEOUT)
        .expect("ds4-plugin never completed the handshake")
        .unwrap();
    assert!(engine.count_tokens("hello") > 0);
    drop(engine);
    let deadline = Instant::now() + Duration::from_secs(120);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("ds4-plugin did not exit within two minutes of Shutdown");
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(status.success(), "{status:?}");
}

/// A plugin killed between calls costs the next call (a crash error), then one
/// respawn (which reopens the model and retakes the lock the dead process
/// released), one note line, and the same answers on the fresh process.
#[cfg(unix)]
#[test]
#[ignore = "needs PLANK_TEST_DS4_MODEL and the model lock"]
fn a_killed_plugin_is_respawned_once_and_answers_again() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

    let _guard = serial();
    let pid = Arc::new(AtomicU32::new(0));
    let spawns = Arc::new(AtomicUsize::new(0));
    let notes = Arc::new(Mutex::new(Vec::<String>::new()));
    let (p, sp, n) = (pid.clone(), spawns.clone(), notes.clone());
    let spawn_fn: engine_client::SpawnFn = Box::new(move || {
        let link = engine_client::Link::from_command(command())?;
        p.store(link.pid().unwrap(), Ordering::SeqCst);
        sp.fetch_add(1, Ordering::SeqCst);
        Ok(link)
    });
    let note: engine_client::CrashNote = Box::new(move |l| n.lock().unwrap().push(l.to_owned()));
    let syntax = syntax();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(PluginEngine::with_respawn(spawn_fn, &syntax, note));
    });
    let mut e = rx
        .recv_timeout(LOAD_TIMEOUT)
        .expect("ds4-plugin never completed the handshake")
        .unwrap();
    let (first, _) = say(&mut e, T1);
    let old = pid.load(Ordering::SeqCst);
    // SAFETY: SIGKILL to the child this test spawned.
    assert_eq!(
        unsafe { libc::kill(libc::pid_t::try_from(old).unwrap(), libc::SIGKILL) },
        0
    );
    let err = e
        .generate(Prompt::Flat(T1), &opts(), &|| false, &|| false, &mut |_| {})
        .unwrap_err();
    assert!(err.is_crashed(), "{err}");
    assert_eq!(spawns.load(Ordering::SeqCst), 2);
    assert_ne!(pid.load(Ordering::SeqCst), old, "a new process");
    assert_eq!(*notes.lock().unwrap(), ["engine plugin restarted"]);
    let (again, _) = say(&mut e, T1);
    assert_eq!(again, first);
    assert_eq!(spawns.load(Ordering::SeqCst), 2);
}
