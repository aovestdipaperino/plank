// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! With the `metal` feature on macOS, assembles the Metal library source from
//! the kernels vendored in `metal/` (copied unchanged from the ds4 C engine at
//! `refs/ds4` commit 68ba9aa5, MIT, see `metal/LICENSE`): `prelude.metal`
//! (ds4's `ds4_gpu_source` string), then every kernel file in the C's order,
//! each behind the C's `// appended metal/<name>` line, then the non-vendored
//! `topk.metal` and `nemochonk.metal` the same way. The result goes to
//! `$OUT_DIR/qwen4_metal_source.metal`, and sets cfg `qwen4_metal_src`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// `required_sources` of the C's `ds4_gpu_full_source`, in order, then the
/// files written here and not vendored: `topk.metal` and `nemochonk.metal`
/// (the `NemoChonk` kernels, every symbol prefixed `nemo_`/`kernel_nemo_`).
const SOURCES: &[&str] = &[
    "flash_attn.metal",
    "dense.metal",
    "moe.metal",
    "dsv4_misc.metal",
    "cpy.metal",
    "glu.metal",
    "qwen4.metal",
    "topk.metal",
    "nemochonk.metal",
];

fn main() {
    println!("cargo::rustc-check-cfg=cfg(qwen4_metal_src)");
    if env::var_os("CARGO_FEATURE_METAL").is_none()
        || env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos")
    {
        return;
    }
    let dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("manifest dir")).join("metal");
    let read = |name: &str| {
        let path = dir.join(name);
        println!("cargo::rerun-if-changed={}", path.display());
        fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read the vendored Metal source {}: {e}", path.display()))
    };
    let mut out = read("prelude.metal");
    for name in SOURCES {
        out.push_str("\n// appended metal/");
        out.push_str(name);
        out.push('\n');
        out.push_str(&read(name));
        out.push('\n');
    }
    let dest =
        Path::new(&env::var_os("OUT_DIR").expect("out dir")).join("qwen4_metal_source.metal");
    fs::write(&dest, out).expect("write the Metal source");
    println!("cargo::rustc-cfg=qwen4_metal_src");
}
