// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! With the `metal` feature on macOS, assembles the Metal library source from
//! the kernels vendored in `metal/` (copied unchanged from the ds4 C engine at
//! `refs/ds4` commit 68ba9aa5, MIT, see `metal/LICENSE`): `prelude.metal`
//! (ds4's `ds4_gpu_source` string), then every kernel file in the C's order,
//! each behind the C's `// appended metal/<name>` line. The result is
//! byte-identical to what the C's `ds4_gpu_full_source` compiled, goes to
//! `$OUT_DIR/ds4_metal_source.metal`, and sets cfg `ds4_metal_src`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// `required_sources` of the C's `ds4_gpu_full_source`, in order.
const SOURCES: &[&str] = &[
    "flash_attn.metal",
    "dense.metal",
    "glm53_bf16.metal",
    "glm53_vision.metal",
    "deepseek4_vision.metal",
    "glm53_kda.metal",
    "moe.metal",
    "dsv4_hc.metal",
    "unary.metal",
    "dsv4_kv.metal",
    "dsv41.metal",
    "dsv4_rope.metal",
    "dsv4_misc.metal",
    "argsort.metal",
    "cpy.metal",
    "concat.metal",
    "get_rows.metal",
    "sum_rows.metal",
    "softmax.metal",
    "repeat.metal",
    "glu.metal",
    "norm.metal",
    "bin.metal",
    "set_rows.metal",
    "qwen4.metal",
    "qwen4_vision.metal",
];

fn main() {
    println!("cargo::rustc-check-cfg=cfg(ds4_metal_src)");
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
    let dest = Path::new(&env::var_os("OUT_DIR").expect("out dir")).join("ds4_metal_source.metal");
    fs::write(&dest, out).expect("write the Metal source");
    println!("cargo::rustc-cfg=ds4_metal_src");
}
