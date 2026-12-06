// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Replays `fixtures/engram.json` (written by `tools/ds4-kernel-oracle engram`)
//! against `ds4_engine::engram`. No C is needed at test time.
//!
//! The layout check, n-gram hash and row decode are the real `ds4_engram.c`
//! functions and are compared exactly. The gate and injection have no CPU code
//! in the C (the graph runs `kernel_dsv41_engram_add` on the GPU), so their
//! fixture is a transcription of the Metal kernel with the SIMD-group sum made
//! explicit as lane partial sums; the Rust reproduces that order, and on the
//! development host every case is in fact bit-exact. The tolerance below only
//! covers another libm's `expf`: one BF16 step of the output magnitude.

use std::sync::OnceLock;

use ds4_engine::engram::{self, History, Layer, Layout, RowSource, SliceTable};
use serde_json::Value;

fn fixtures() -> &'static Value {
    static F: OnceLock<Value> = OnceLock::new();
    F.get_or_init(|| {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/engram.json");
        serde_json::from_str(&std::fs::read_to_string(path).expect("engram.json")).expect("json")
    })
}

fn cases(family: &str) -> &'static Vec<Value> {
    fixtures()["families"][family]["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("family {family}"))
}

fn hex(v: &Value) -> Vec<u8> {
    let s = v.as_str().expect("hex string");
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex"))
        .collect()
}

fn f32_hex(v: &Value) -> Vec<f32> {
    hex(v)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn u16s_le(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

fn list<T>(v: &Value, f: impl Fn(&Value) -> T) -> Vec<T> {
    v.as_array().expect("array").iter().map(f).collect()
}

fn u32s(v: &Value) -> Vec<u32> {
    list(v, |x| u32::try_from(x.as_u64().expect("u32")).expect("u32"))
}

fn i32s(v: &Value) -> Vec<i32> {
    list(v, |x| i32::try_from(x.as_i64().expect("i32")).expect("i32"))
}

fn u32_of(v: &Value) -> u32 {
    u32::try_from(v.as_u64().expect("u32")).expect("u32")
}

fn usize_of(v: &Value) -> usize {
    usize::try_from(v.as_u64().expect("usize")).expect("usize")
}

fn report(family: &str, matched: usize, total: usize) {
    eprintln!("{family}: {matched}/{total} cases match");
    assert_eq!(matched, total, "{family}");
}

fn layout_of(c: &Value) -> ds4_engine::Result<Layout> {
    let mult = list(&c["multipliers"], |x| x.as_u64().expect("u64"));
    let primes = u32s(&c["primes"]);
    let rows = u32s(&c["rows"]);
    Layout::new(
        u32s(&c["token_map"]),
        u32_of(&c["compressed_vocab_size"]),
        u32_of(&c["pad_id"]),
        [rows[0], rows[1]],
        [
            mult[..4].try_into().expect("4"),
            mult[4..].try_into().expect("4"),
        ],
        [
            primes[..24].try_into().expect("24"),
            primes[24..].try_into().expect("24"),
        ],
    )
}

fn tail_of(v: &Value) -> [i32; 3] {
    i32s(v).try_into().expect("three slots")
}

#[test]
fn layout_validity_matches_c() {
    let cs = cases("layout_valid");
    let mut ok = 0;
    for c in cs {
        let want = c["valid"].as_bool().expect("bool");
        if layout_of(c).is_ok() == want {
            ok += 1;
        } else {
            eprintln!("verdict differs for {}", c["kind"]);
        }
    }
    report("layout_valid", ok, cs.len());
}

#[test]
fn hash_matches_c_exactly() {
    let cs = cases("hash");
    let mut ok = 0;
    for c in cs {
        let layout = layout_of(c).expect("valid layout");
        let tokens = i32s(&c["tokens"]);
        let mask: Option<Vec<u8>> = c["mask"].as_array().map(|a| {
            a.iter()
                .map(|x| u8::try_from(x.as_u64().expect("u8")).expect("u8"))
                .collect()
        });
        let mut history = History::from_tail(tail_of(&c["start_tail"]));
        if c["kind"] == "rejected" {
            let before = history;
            let got = engram::hash(&layout, &mut history, &tokens, None);
            if got.is_ok() == c["ok"].as_bool().expect("bool")
                && history == before
                && history.tail() == tail_of(&c["end_tail"])
            {
                ok += 1;
            } else {
                eprintln!("rejection differs");
            }
            continue;
        }
        let mut rows = Vec::new();
        let mut done = 0;
        for n in list(&c["chunks"], usize_of) {
            let m = mask.as_deref().map(|m| &m[done..done + n]);
            rows.extend(
                engram::hash(&layout, &mut history, &tokens[done..done + n], m).expect("hash"),
            );
            done += n;
        }
        if rows == u32s(&c["rows_out"]) && history.tail() == tail_of(&c["end_tail"]) {
            ok += 1;
        } else {
            eprintln!("hash differs: {}", c["kind"]);
        }
    }
    report("hash", ok, cs.len());
}

/// Read each row on its own the way the fixture did, comparing verdict and bits.
fn check_rows(c: &Value) -> bool {
    let table = hex(&c["table"]);
    let table = SliceTable::new(&table).expect("whole rows");
    let results = c["results"].as_array().expect("results");
    assert_eq!(results.len(), table.rows() as usize);
    let mut all = true;
    for (r, want) in results.iter().enumerate() {
        let id = u32::try_from(r).expect("row");
        let mut out = vec![0.0f32; engram::DIM];
        let got = engram::read_rows(&table, &[id], &mut out);
        let same = if want["ok"].as_bool().expect("bool") {
            got.is_ok()
                && out
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(f32_hex(&want["out"]).iter().map(|v| v.to_bits()))
        } else {
            got.is_err()
        };
        if !same {
            eprintln!("row {r} differs ({})", c["kind"]);
        }
        all &= same;
    }
    all
}

#[test]
fn row_decode_matches_c_exactly() {
    let cs = cases("row_read");
    let mut ok = 0;
    for c in cs {
        let good = if c["kind"] == "random" {
            let table = hex(&c["table"]);
            let table = SliceTable::new(&table).expect("rows");
            let ids = u32s(&c["ids"]);
            let want = f32_hex(&c["batch_out"]);
            let mut got = Vec::new();
            for token in ids.as_chunks::<{ engram::COLS }>().0 {
                got.extend(engram::read_token_rows(&table, token).expect("read"));
            }
            got.iter()
                .map(|v| v.to_bits())
                .eq(want.iter().map(|v| v.to_bits()))
        } else {
            check_rows(c)
        };
        if good {
            ok += 1;
        }
    }
    report("row_read", ok, cs.len());
}

#[cfg(unix)]
#[test]
fn file_table_reads_the_same_rows_at_an_offset() {
    use std::io::Write;
    let c = cases("row_read")
        .iter()
        .find(|c| c["kind"] == "random")
        .expect("random case");
    let table = hex(&c["table"]);
    let offset = u64::from(u32_of(&c["offset"]));
    let rows = u32_of(&c["rows"]);
    let path = std::env::temp_dir().join(format!("ds4-engram-test-{}", std::process::id()));
    let mut file = std::fs::File::create(&path).expect("create");
    file.write_all(&vec![0xA5; usize::try_from(offset).expect("offset")])
        .expect("pad");
    file.write_all(&table).expect("table");
    drop(file);
    let from_file = engram::FileTable::open(&path, offset, rows).expect("open");
    let in_memory = SliceTable::new(&table).expect("rows");
    let ids: Vec<u32> = (0..rows).rev().collect();
    let mut a = vec![0.0f32; ids.len() * engram::DIM];
    let mut b = a.clone();
    engram::read_rows(&from_file, &ids, &mut a).expect("file read");
    engram::read_rows(&in_memory, &ids, &mut b).expect("memory read");
    assert_eq!(a, b);
    assert!(
        engram::FileTable::open(&path, offset + 1, rows).is_err(),
        "one byte too far"
    );
    assert!(engram::read_rows(&from_file, &[rows], &mut vec![0.0; engram::DIM]).is_err());
    std::fs::remove_file(&path).expect("cleanup");
}

fn bf16_step(x: f32) -> f32 {
    x.abs() / 128.0
}

#[test]
fn engram_add_matches_the_kernel_transcription() {
    let cs = cases("engram_add");
    let mut ok = 0;
    let mut exact = 0;
    for c in cs {
        let width = usize_of(&c["width"]);
        let rows = usize_of(&c["rows"]);
        let eps = f32::from_bits(u32_of(&c["eps"]));
        let mask: Option<Vec<u8>> = c["mask"].as_array().map(|a| {
            a.iter()
                .map(|x| u8::try_from(x.as_u64().expect("u8")).expect("u8"))
                .collect()
        });
        let mut residual = f32_hex(&c["residual"]);
        let original = residual.clone();
        let (qn, kn) = (f32_hex(&c["q_norm"]), f32_hex(&c["k_norm"]));
        let layer = Layer {
            kv: &[],
            q_norm: &qn,
            k_norm: &kn,
            width,
        };
        engram::engram_add_rows(
            &layer,
            &mut residual,
            &f32_hex(&c["kv"]),
            rows,
            mask.as_deref(),
            eps,
        );
        let want = f32_hex(&c["result"]);
        if residual
            .iter()
            .zip(&want)
            .all(|(g, w)| (g - w).abs() <= bf16_step(*w).max(1e-6))
        {
            ok += 1;
        }
        if residual
            .iter()
            .map(|v| v.to_bits())
            .eq(want.iter().map(|v| v.to_bits()))
        {
            exact += 1;
        }
        if let Some(m) = &mask {
            for (t, &keep) in m.iter().enumerate() {
                let span = t * 4 * width..(t + 1) * 4 * width;
                assert_eq!(
                    keep == 0,
                    residual[span.clone()] == original[span],
                    "masked rows stay put"
                );
            }
        }
    }
    eprintln!("engram_add: {exact}/{} bit-exact", cs.len());
    report("engram_add", ok, cs.len());
}

#[test]
fn pipeline_matches_c_end_to_end() {
    let cs = cases("pipeline");
    let mut ok = 0;
    for c in cs {
        let layout = layout_of(c).expect("layout");
        let width = usize_of(&c["width"]);
        let eps = f32::from_bits(u32_of(&c["eps"]));
        let tokens = i32s(&c["tokens"]);
        let mask: Vec<u8> = list(&c["mask"], |x| {
            u8::try_from(x.as_u64().expect("u8")).expect("u8")
        });
        let ids =
            engram::hash(&layout, &mut History::default(), &tokens, Some(&mask)).expect("hash");
        let tab = [hex(&c["table0"]), hex(&c["table1"])];
        let tables = [
            SliceTable::new(&tab[0]).expect("rows"),
            SliceTable::new(&tab[1]).expect("rows"),
        ];
        let kv = u16s_le(&hex(&c["kv_weight"]));
        let (qn, kn) = (f32_hex(&c["q_norm"]), f32_hex(&c["k_norm"]));
        let layer = Layer {
            kv: &kv,
            q_norm: &qn,
            k_norm: &kn,
            width,
        };
        let residual = f32_hex(&c["residual"]);
        let want = f32_hex(&c["result"]);
        let mut good = true;
        for t in 0..tokens.len() {
            let per_layer = engram::split_layers(&ids[t * 48..(t + 1) * 48]);
            for (table, source) in tables.iter().enumerate() {
                let rows = engram::read_token_rows(source, per_layer[table]).expect("read");
                let mut res = residual[t * 4 * width..(t + 1) * 4 * width].to_vec();
                layer.apply(&mut res, &rows, eps);
                let at = (t * 2 + table) * 4 * width;
                let expect = &want[at..at + 4 * width];
                good &= res
                    .iter()
                    .zip(expect)
                    .all(|(g, w)| (g - w).abs() <= bf16_step(*w).max(1e-6));
            }
        }
        if good {
            ok += 1;
        }
    }
    report("pipeline", ok, cs.len());
}
