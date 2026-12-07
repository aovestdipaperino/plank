// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Prints a GGUF's scalar metadata and a summary of its tensor table.
//!
//! Usage: `cargo run -p qwen4-engine --example gguf_dump -- <model.gguf> [--tensors]`

use std::collections::BTreeMap;
use std::path::Path;

use qwen4_engine::gguf::{Gguf, Value};

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!("usage: gguf_dump <model.gguf> [--tensors]");
        std::process::exit(2);
    };
    let all = args.any(|a| a == "--tensors");
    let g = Gguf::open(Path::new(&path)).expect("open gguf");
    println!(
        "version {} alignment {} data_start {}",
        g.version, g.alignment, g.data_start
    );
    let mut keys: Vec<_> = g.keys().collect();
    keys.sort_unstable();
    for k in keys {
        match g.value(k) {
            Some(Value::Strings(v)) => println!("{k} = [{} strings]", v.len()),
            Some(Value::String(b)) => {
                println!("{k} = {:?}", String::from_utf8_lossy(&b[..b.len().min(80)]));
            }
            Some(Value::I32s(v)) => println!("{k} = i32s {v:?}"),
            Some(Value::U32s(v)) => println!("{k} = u32s {:?}", &v[..v.len().min(64)]),
            Some(other) => println!("{k} = {other:?}"),
            None => {}
        }
    }
    let mut by_type: BTreeMap<u32, (usize, u64)> = BTreeMap::new();
    for t in &g.tensors {
        let n: u64 = t.dims.iter().product();
        let e = by_type.entry(t.ggml_type).or_default();
        e.0 += 1;
        e.1 += n;
    }
    println!("{} tensors", g.tensors.len());
    for (ty, (count, elems)) in &by_type {
        println!("  ggml type {ty}: {count} tensors, {elems} elements");
    }
    if all {
        for t in &g.tensors {
            println!(
                "{} {:?} type {} off {}",
                t.name, t.dims, t.ggml_type, t.offset
            );
        }
    }
}
