//! A real child process: `plank --engine-host echo` answers the protocol.

use std::path::PathBuf;
use std::process::Command;
use std::sync::mpsc;
use std::time::Duration;

use plank::engine::{Engine, EngineEvent, GenerationOptions, Prompt};
use plank::pluginengine::PluginEngine;
use trace_stream::syntax::ToolSyntax;

fn plank() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_plank"))
}

/// A scratch `HOME` with its `.plank` already present, so the child never
/// falls back to the shared home or touches the developer's real one.
fn scratch_home(tag: &str) -> PathBuf {
    let home =
        std::env::temp_dir().join(format!("plank-plugin-engine-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(home.join(".plank")).unwrap();
    home
}

#[test]
fn the_echo_host_handshakes_and_counts_tokens() {
    let home = scratch_home("echo");
    let mut cmd = Command::new(plank());
    cmd.args(["--engine-host", "echo"])
        .env("HOME", &home)
        .env_remove("PLANK_ENGINE_HOST");
    let mut engine = PluginEngine::spawn_command(cmd, ToolSyntax::Dsml41.id()).unwrap();
    assert!(engine.count_tokens("hello world") > 0);
    assert_eq!(engine.ctx_size(), 8192);
    // `count_tokens` falls back to an estimate on a dead link, so a full
    // generation is what proves the child serves past the handshake.
    let mut text = String::new();
    engine
        .generate(
            Prompt::Flat("hello world"),
            &GenerationOptions::default(),
            &|| false,
            &|| false,
            &mut |ev| {
                if let EngineEvent::Text(t) = ev {
                    text.push_str(&t);
                }
            },
        )
        .unwrap();
    assert_eq!(
        text,
        "(echo engine 🦀) no model loaded; transcript is 11 bytes\n"
    );
    drop(engine);
    let _ = std::fs::remove_dir_all(&home);
}

/// Spawns `cmd`, failing after `limit` instead of hanging when the child
/// never completes the handshake.
fn spawn_within(cmd: Command, syntax: &'static str, limit: Duration) -> PluginEngine {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(PluginEngine::spawn_command(cmd, syntax));
    });
    rx.recv_timeout(limit)
        .expect("the engine host never completed the handshake")
        .unwrap()
}

/// The normal startup, then the seam: with `--fake-gpu` (no model, no gate,
/// no download, in every build) the host builds its engine as a launch
/// would and serves it, with startup chatter kept off the protocol stream.
#[test]
fn a_normal_launch_after_engine_host_serves_its_local_engine() {
    let home = scratch_home("fake");
    let mut cmd = Command::new(plank());
    cmd.args(["--engine-host", "--fake-gpu", "-c", "4096"])
        .current_dir(&home)
        .env("HOME", &home)
        .env_remove("PLANK_ENGINE_HOST");
    // The fake engine reports the catalog default's name in its own
    // namespace, and the host announces the dialect that name selects.
    let name = format!("ds4vision{}", plank::fakegpu::NAMESPACE_SUFFIX);
    let syntax = ToolSyntax::for_model_name(&name).id();
    let engine = spawn_within(cmd, syntax, Duration::from_secs(60));
    assert_eq!(engine.model_name(), name);
    assert_eq!(engine.ctx_size(), 4096);
    drop(engine);
    let _ = std::fs::remove_dir_all(&home);
}
