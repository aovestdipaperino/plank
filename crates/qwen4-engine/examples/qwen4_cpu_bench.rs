// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Decode speed of the Qwen4 CPU forward pass (`qwen4::forward`).
//!
//! ```sh
//! cargo run -p qwen4-engine --release --example qwen4_cpu_bench -- \
//!     [--model PATH] [--threads N] [--tokens N] [--ctx N] [--check]
//! ```
//!
//! Opens the model and preloads its resident weights (timed apart), builds a
//! `--ctx`-token prefix (default 64) by repeated `Forward::token`, runs 4
//! warm-up tokens, then times `--tokens` (default 32) decode tokens. Prints
//! the median and p90 seconds per token, the thread count, the resident GiB
//! and the process RSS, and appends one JSON line to
//! `~/.plank/bench/qwen4-cpu.jsonl` (outside the repository).
//!
//! `--threads 0` (the default) uses every core; `PLANK_QWEN4_THREADS`
//! overrides the default. `--check` also replays the same tokens on a
//! 1-thread pool and reports whether the last token's logits are
//! bit-identical.

use std::io::Write as _;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use qwen4_engine::qwen4::forward::{Forward, NoHooks, RefState};
use qwen4_engine::qwen4::model::Model;
use qwen4_engine::qwen4::pool::Pool;

struct Args {
    model: PathBuf,
    threads: usize,
    tokens: usize,
    ctx: usize,
    check: bool,
}

fn usage() -> ! {
    eprintln!(
        "usage: qwen4_cpu_bench [--model PATH] [--threads N] [--tokens N] [--ctx N] [--check]"
    );
    std::process::exit(2)
}

fn parse() -> Args {
    let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
    let mut a = Args {
        model: std::env::var_os("QWEN4_GGUF").map_or_else(
            || home.join(".plank/models/qwen4/Qwen4-35B-A3B-qwen4exp-Q4K.gguf"),
            PathBuf::from,
        ),
        threads: std::env::var("PLANK_QWEN4_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0),
        tokens: 32,
        ctx: 64,
        check: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        if flag == "--check" {
            a.check = true;
            continue;
        }
        let v = it.next().unwrap_or_else(|| usage());
        let num = || v.parse::<usize>().unwrap_or_else(|_| usage());
        match flag.as_str() {
            "--model" => a.model = PathBuf::from(&v),
            "--threads" => a.threads = num(),
            "--tokens" => a.tokens = num(),
            "--ctx" => a.ctx = num(),
            _ => usage(),
        }
    }
    a
}

/// A fixed, plausible token stream: the ids cycle through a text-like range.
fn token_at(i: usize) -> u32 {
    const IDS: [u32; 16] = [
        1032, 328, 5188, 19, 834, 1, 198, 9419, 11, 1814, 0, 1049, 579, 220, 17, 13,
    ];
    IDS[i % IDS.len()]
}

/// Runs `ctx + 4 + tokens` tokens; returns the timed per-token seconds and
/// the last logits.
fn run(m: &Model, pool: &Pool, a: &Args) -> (Vec<f64>, Vec<f32>) {
    let cfg = m.config();
    let fwd = Forward::new(m, pool, None);
    let mut st = RefState::new(cfg);
    let mut logits = vec![0.0f32; cfg.n_vocab];
    let t0 = Instant::now();
    for i in 0..a.ctx {
        fwd.token(&mut st, token_at(i), Some(&mut logits), None, &mut NoHooks)
            .expect("prefix token");
    }
    eprintln!(
        "prefix: {} tokens in {:.1} s",
        a.ctx,
        t0.elapsed().as_secs_f64()
    );
    for i in 0..4 {
        fwd.token(
            &mut st,
            token_at(a.ctx + i),
            Some(&mut logits),
            None,
            &mut NoHooks,
        )
        .expect("warm-up token");
    }
    let mut secs = Vec::with_capacity(a.tokens);
    for i in 0..a.tokens {
        let t = Instant::now();
        fwd.token(
            &mut st,
            token_at(a.ctx + 4 + i),
            Some(&mut logits),
            None,
            &mut NoHooks,
        )
        .expect("decode token");
        secs.push(t.elapsed().as_secs_f64());
    }
    (secs, logits)
}

fn percentile(sorted: &[f64], p: usize) -> f64 {
    sorted[(sorted.len() * p / 100).min(sorted.len() - 1)]
}

/// The process RSS in GiB, read through `ps` (std only).
fn rss_gib() -> Option<f64> {
    let out = Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output()
        .ok()?;
    let kib: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
    Some(kib / 1024.0 / 1024.0)
}

fn git_commit() -> String {
    Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map_or_else(|| "unknown".to_owned(), |s| s.trim().to_owned())
}

/// The strict C's seconds per token, from the committed fixture.
fn c_strict_s() -> String {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4/logits.json");
    std::fs::read_to_string(p)
        .ok()
        .and_then(|s| {
            let key = "\"c_seconds_per_token\":";
            let at = s.find(key)? + key.len();
            let rest = &s[at..];
            let end = rest.find([',', '}'])?;
            Some(rest[..end].trim().to_owned())
        })
        .unwrap_or_else(|| "null".to_owned())
}

#[expect(clippy::cast_precision_loss, reason = "printed GiB")]
fn gib(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1u32 << 30)
}

fn main() {
    let a = parse();
    let t0 = Instant::now();
    let m = Model::open(&a.model).unwrap_or_else(|e| {
        eprintln!("{}: {e}", a.model.display());
        std::process::exit(1)
    });
    m.preload().expect("preload");
    println!(
        "load: {:.1} s, {:.2} GiB resident",
        t0.elapsed().as_secs_f64(),
        gib(m.resident_bytes())
    );
    let pool = Pool::new(a.threads);
    let (mut secs, logits) = run(&m, &pool, &a);
    secs.sort_by(f64::total_cmp);
    let (median, p90) = (percentile(&secs, 50), percentile(&secs, 90));
    let rss = rss_gib();
    println!(
        "threads {} ctx {} tokens {}: median {median:.3} s/token ({:.2} tok/s), p90 {p90:.3} s, rss {}",
        pool.threads(),
        a.ctx,
        a.tokens,
        1.0 / median,
        rss.map_or_else(|| "?".to_owned(), |g| format!("{g:.2} GiB"))
    );
    if a.check {
        let one = Pool::new(1);
        let (_, single) = run(&m, &one, &a);
        let same = single
            .iter()
            .zip(&logits)
            .all(|(x, y)| x.to_bits() == y.to_bits());
        println!(
            "check: last-token logits at 1 and {} threads {}",
            pool.threads(),
            if same { "bit-identical" } else { "DIFFER" }
        );
        if !same {
            std::process::exit(1);
        }
    }
    let line = format!(
        "{{\"date\":{},\"commit\":\"{}\",\"file\":\"{}\",\"threads\":{},\"ctx\":{},\"median_s\":{median},\"p90_s\":{p90},\"c_strict_s\":{}}}\n",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()),
        git_commit(),
        a.model
            .file_name()
            .map_or_else(String::new, |f| f.to_string_lossy().into_owned()),
        pool.threads(),
        a.ctx,
        c_strict_s(),
    );
    let dir = PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".plank/bench");
    if std::fs::create_dir_all(&dir).is_ok()
        && let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("qwen4-cpu.jsonl"))
    {
        let _ = f.write_all(line.as_bytes());
    }
}
