//! The real `flint-plugin` binary, on a tiny Flint GGUF, passes the engine
//! conformance suite over its stdio.

use std::path::PathBuf;
use std::process::Command;
use std::sync::mpsc;
use std::time::Duration;

use engine_api::Backend;
use engine_client::PluginEngine;
use engine_conformance::{Expect, ExpectedCaps, run};
use flint_engine::testgguf::{FLINT_MARKERS, tiny_flint_builder, tiny_flint_config, tiny_vocab};
use native_engine::flintengine::FlintEngine;
use trace_stream::syntax::ToolSyntax;

const CTX: i32 = 128;
/// The seed `hosted_flint` uses: greedy replies win by a clear logit gap.
const SEED: u64 = 54;

#[test]
fn flint_plugin_passes_the_conformance_suite() {
    let dir = std::env::temp_dir().join(format!("flint-plugin-conformance-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("home").join(".plank")).unwrap();
    let b = tiny_vocab(
        tiny_flint_builder(
            &tiny_flint_config(256),
            256 + FLINT_MARKERS.len(),
            0.5,
            SEED,
        ),
        &FLINT_MARKERS,
    );
    let model = dir.join("tiny.gguf");
    std::fs::write(&model, b.bytes()).unwrap();

    let direct = FlintEngine::open(&model, CTX, Some(Backend::Cpu)).unwrap();
    let mut cmd = Command::new(PathBuf::from(env!("CARGO_BIN_EXE_flint-plugin")));
    cmd.arg(&model)
        .args(["--ctx", &CTX.to_string(), "--cpu"])
        .current_dir(&dir)
        .env("HOME", dir.join("home"));
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(PluginEngine::spawn_command(cmd, ToolSyntax::Flint.id()));
    });
    let mut wire = rx
        .recv_timeout(Duration::from_secs(60))
        .expect("flint-plugin never completed the handshake")
        .unwrap();

    let expect = Expect {
        kv_by_path: true,
        caps: ExpectedCaps::of(&direct),
    };
    let report = run(&mut wire, &expect);
    drop(wire);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(report.ok(), "{report:#?}");
    assert_eq!(report.passed.len(), 7, "{report:#?}");
}
