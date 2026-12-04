// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Sets the `ds4_engine` cfg when `crates/local-inference-engine` compiled the C
//! engine, exactly as `ds4-engine`'s and plank's own `build.rs` do.
//!
//! That crate's build script reports the outcome through its `links = "ds4core"`
//! metadata as `DEP_DS4CORE_ENGINE`, which cargo hands only to the build
//! scripts of *direct* dependents: that is why this crate depends on
//! `local-inference-engine` itself. Its cfg, `ds4-engine`'s and plank's are
//! derived from the same build and can never disagree with what was linked.

fn main() {
    println!("cargo:rustc-check-cfg=cfg(ds4_engine)");
    // Read by the engine crate's build script; listed here as well so this
    // crate's cfg is re-derived in the same build that toggles it.
    println!("cargo:rerun-if-env-changed=PLANK_NO_DS4");
    if std::env::var_os("DEP_DS4CORE_ENGINE").is_some() {
        println!("cargo:rustc-cfg=ds4_engine");
    }
}
