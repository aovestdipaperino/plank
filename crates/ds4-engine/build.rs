// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! With the `metal` feature on macOS, assembles ds4's Metal library source the
//! way `ds4_gpu_full_source` (`refs/ds4/ds4_metal.m`) does: the `ds4_gpu_source`
//! prelude string, then every kernel file in the C's order, each behind the
//! C's `// appended <path>` line. The files are copied unchanged. The result
//! goes to `$OUT_DIR/ds4_metal_source.metal` and cfg `ds4_metal_src` is set;
//! without the sources (no `refs/ds4` submodule and no `DS4_SRC`) nothing is
//! written and the crate's Metal context reports the library as unavailable.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// `required_sources` of `ds4_gpu_full_source`, in order.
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
    println!("cargo::rerun-if-env-changed=DS4_SRC");
    if env::var_os("CARGO_FEATURE_METAL").is_none()
        || env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos")
    {
        return;
    }
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("manifest dir"));
    let src = env::var_os("DS4_SRC").map_or_else(|| manifest.join("../../refs/ds4"), PathBuf::from);
    let objc = src.join("ds4_metal.m");
    println!("cargo::rerun-if-changed={}", objc.display());
    let Ok(m) = fs::read_to_string(&objc) else {
        println!(
            "cargo::warning=ds4 Metal sources not found at {}",
            src.display()
        );
        return;
    };
    let Some(prelude) = prelude(&m) else {
        println!(
            "cargo::warning=no ds4_gpu_source prelude in {}",
            objc.display()
        );
        return;
    };
    let mut out = prelude;
    for name in SOURCES {
        let path = src.join("metal").join(name);
        println!("cargo::rerun-if-changed={}", path.display());
        let Ok(text) = fs::read_to_string(&path) else {
            println!("cargo::warning=missing ds4 Metal source {}", path.display());
            return;
        };
        out.push_str("\n// appended metal/");
        out.push_str(name);
        out.push('\n');
        out.push_str(&text);
        out.push('\n');
    }
    let dest = Path::new(&env::var_os("OUT_DIR").expect("out dir")).join("ds4_metal_source.metal");
    fs::write(&dest, out).expect("write the Metal source");
    println!("cargo::rustc-cfg=ds4_metal_src");
}

/// The value of `static const char *ds4_gpu_source = "..." "...";`: the
/// adjacent string literals concatenated and unescaped.
fn prelude(m: &str) -> Option<String> {
    let start = m.find("static const char *ds4_gpu_source =")?;
    let mut out = String::new();
    for line in m[start..].lines().skip(1) {
        let line = line.trim();
        let body = line.strip_suffix(';').unwrap_or(line);
        let body = body.strip_prefix('"')?.strip_suffix('"')?;
        unescape(body, &mut out)?;
        if line.ends_with(';') {
            return Some(out);
        }
    }
    None
}

/// Appends the C string-literal body `s` to `out`, resolving the escapes the
/// prelude uses.
fn unescape(s: &str, out: &mut String) -> Option<()> {
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next()? {
            'n' => out.push('\n'),
            't' => out.push('\t'),
            '"' => out.push('"'),
            '\\' => out.push('\\'),
            '\'' => out.push('\''),
            _ => return None,
        }
    }
    Some(())
}
