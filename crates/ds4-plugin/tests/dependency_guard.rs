//! `ds4-plugin` must not link the plank root crate: a downloaded ds4 plugin is
//! a binary of its own, built on `ds4-engine`, `engine-host`, `engine-api` and
//! `trace-stream`. Unlike `flint-plugin` it does link the C engine
//! (`local-inference-engine`), which is the point of it, so that crate is not
//! banned. `engine-client` and `native-engine` are: the plugin is a host, not
//! a client, and runs no native family.
//!
//! The check reads the normal (non-dev) dependency edges only, so a test-only
//! dependency never trips it. It runs `cargo tree`, which resolves the graph
//! without compiling, so it passes with or without the C engine
//! (`PLANK_NO_DS4`).

use std::process::Command;

const BANNED: [&str; 3] = ["plank", "engine-client", "native-engine"];

#[test]
fn no_forbidden_crate_is_a_normal_dependency() {
    let out = Command::new(env!("CARGO"))
        .args([
            "tree",
            "--offline",
            "-p",
            "ds4-plugin",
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
        stdout.lines().any(|l| l.starts_with("ds4-plugin ")),
        "cargo tree did not list ds4-plugin itself:\n{stdout}"
    );
    let banned: Vec<&str> = stdout
        .lines()
        .filter(|l| BANNED.contains(&l.split_whitespace().next().unwrap_or("")))
        .collect();
    assert!(banned.is_empty(), "forbidden dependencies: {banned:?}");
}
