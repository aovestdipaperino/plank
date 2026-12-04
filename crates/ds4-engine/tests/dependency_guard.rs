//! `ds4-engine` must not link the plank root crate, the engine-plugin host and
//! client, or `native-engine`: the `ds4-plugin` binary built on it stays small
//! and the root depends on it, never the other way round.
//!
//! The check reads the normal (non-dev) dependency edges only, so a test-only
//! dependency never trips it. It runs `cargo tree`, which resolves the graph
//! without compiling, so it passes with or without the C engine
//! (`PLANK_NO_DS4`). `local-inference-engine` and `trace-stream` are
//! deliberately not banned: the first is how the C engine is linked, the
//! second a dependency of `engine-api`.

use std::process::Command;

const BANNED: [&str; 4] = ["plank", "engine-host", "engine-client", "native-engine"];

fn banned_in_tree() -> Vec<String> {
    let out = Command::new(env!("CARGO"))
        .args([
            "tree",
            "--offline",
            "-p",
            "ds4-engine",
            "-e",
            "normal",
            "--prefix",
            "none",
        ])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .expect("cargo tree could not run");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "cargo tree failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        stdout.lines().any(|l| l.starts_with("ds4-engine ")),
        "cargo tree did not list ds4-engine itself:\n{stdout}"
    );
    stdout
        .lines()
        .filter(|l| BANNED.contains(&l.split_whitespace().next().unwrap_or("")))
        .map(str::to_owned)
        .collect()
}

#[test]
fn no_forbidden_crate_is_a_normal_dependency() {
    let banned = banned_in_tree();
    assert!(banned.is_empty(), "forbidden dependencies: {banned:?}");
}
