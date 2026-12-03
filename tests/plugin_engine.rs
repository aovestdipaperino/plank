//! A real child process: `plank --engine-host echo` answers the protocol.

use std::path::PathBuf;
use std::process::Command;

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
