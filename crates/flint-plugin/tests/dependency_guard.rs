//! `flint-plugin` must not link the plank root crate or the C engine: a
//! downloaded Flint plugin is a small binary of its own.

use std::process::Command;

#[test]
fn the_normal_dependency_graph_holds_neither_plank_nor_the_c_engine() {
    let out = Command::new(env!("CARGO"))
        .args([
            "tree",
            "-p",
            "flint-plugin",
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
        stdout.lines().any(|l| l.starts_with("flint-plugin ")),
        "cargo tree did not list flint-plugin itself:\n{stdout}"
    );
    let banned: Vec<&str> = stdout
        .lines()
        .filter(|l| l.starts_with("plank ") || l.starts_with("local-inference-engine "))
        .collect();
    assert!(banned.is_empty(), "forbidden dependencies: {banned:?}");
}
