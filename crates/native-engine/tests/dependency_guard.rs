//! `native-engine` must not link the plank root crate, the C engine, or the
//! engine-plugin host and client: a plugin binary built on it stays small and
//! the root depends on it, never the other way round.
//!
//! The check reads the normal (non-dev) dependency edges only, so a test-only
//! dependency never trips it. `trace-stream` is deliberately not banned: it is
//! a normal dependency of `engine-api`, which native-engine builds on, so it
//! is always present.

use std::process::Command;

const BANNED: [&str; 4] = [
    "plank",
    "local-inference-engine",
    "engine-host",
    "engine-client",
];

fn banned_in_tree(features: Option<&str>) -> Vec<String> {
    let mut cmd = Command::new(env!("CARGO"));
    cmd.args([
        "tree",
        "-p",
        "native-engine",
        "-e",
        "normal",
        "--prefix",
        "none",
    ]);
    if let Some(f) = features {
        cmd.args(["--features", f]);
    }
    let out = cmd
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
        stdout.lines().any(|l| l.starts_with("native-engine ")),
        "cargo tree did not list native-engine itself:\n{stdout}"
    );
    stdout
        .lines()
        .filter(|l| {
            let name = l.split_whitespace().next().unwrap_or("");
            BANNED.contains(&name)
        })
        .map(str::to_owned)
        .collect()
}

#[test]
fn no_features_pulls_in_no_forbidden_crate() {
    let banned = banned_in_tree(None);
    assert!(banned.is_empty(), "forbidden dependencies: {banned:?}");
}

#[test]
fn every_family_feature_pulls_in_no_forbidden_crate() {
    let banned = banned_in_tree(Some("inkling,flint,gemma"));
    assert!(banned.is_empty(), "forbidden dependencies: {banned:?}");
}
