// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

use std::path::PathBuf;

/// `$NEMOCHONK_GGUF`, else the default install; `None` (and a note) when absent.
pub fn gguf() -> Option<PathBuf> {
    let p = std::env::var_os("NEMOCHONK_GGUF")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|h| {
                PathBuf::from(h)
                    .join(".plank/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf")
            })
        })?;
    if p.exists() {
        Some(p)
    } else {
        eprintln!("skipped: no NemoChonk GGUF at {}", p.display());
        None
    }
}
