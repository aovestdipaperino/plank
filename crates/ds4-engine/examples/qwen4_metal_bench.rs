// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The Qwen4 Metal bench: the bandwidth probe now, decode and prefill speed
//! once the graph exists (M4a Task 8, M4b).
//!
//! ```sh
//! cargo run -p ds4-engine --release --features metal --example qwen4_metal_bench -- --probe
//! cargo run -p ds4-engine --release --features metal --example qwen4_metal_bench -- \
//!     [--model PATH] --decode --ctx N [--tokens 128] [--runs 5]
//! cargo run -p ds4-engine --release --features metal --example qwen4_metal_bench -- \
//!     [--model PATH] --prefill N [--chunk C] [--runs 5]
//! ```
//!
//! `--probe` copies 4 GiB with a Metal blit (`Batch::copy`, two warm-ups,
//! ten timed runs, GPU clocks) and reports GB/s = 2 x bytes / median seconds.
//! With the model (`--model`, else `QWEN4_GGUF`, else the Q4K path) it also
//! prints the bytes one decode step reads at 2K and 32K, from the tensor
//! table (`metal::qwen4::bytes_per_token`), and the bandwidth ceiling at each.
//!
//! Before measuring, `ioreg`'s GPU "Device Utilization %" must be 5 or less;
//! otherwise it prints `GPU busy (N%): close other GPU users (a running
//! plank) and retry` and exits 2 without writing the ledger. With
//! `PLANK_QWEN4_TIMING` at 2 or 3 (syncs inside the step) it measures but
//! does not write the ledger. One JSON line per run is appended to
//! `~/.plank/bench/qwen4-metal.jsonl` (outside the repository).

#[cfg(all(feature = "metal", target_os = "macos"))]
mod bench {
    use std::fmt::Write as _;
    use std::io::Write as _;
    use std::path::PathBuf;
    use std::process::Command;

    use ds4_engine::metal::Context;
    use ds4_engine::metal::qwen4::{bytes_per_token, probe, profile};
    use ds4_engine::qwen4::model::Model;

    /// The spec's decode byte count at 32K on the Q4K file (spec 4.2).
    const SPEC_BYTES: f64 = 3.6e9;
    const PROBE_BYTES: usize = 4 << 30;

    enum Mode {
        Probe,
        Decode,
        Prefill,
    }

    struct Args {
        model: PathBuf,
        mode: Mode,
    }

    fn usage() -> ! {
        eprintln!(
            "usage: qwen4_metal_bench --probe\n       \
             qwen4_metal_bench [--model PATH] --decode --ctx N [--tokens 128] [--runs 5]\n       \
             qwen4_metal_bench [--model PATH] --prefill N [--chunk C] [--runs 5]"
        );
        std::process::exit(2)
    }

    fn parse() -> Args {
        let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
        let mut model = std::env::var_os("QWEN4_GGUF").map_or_else(
            || home.join(".plank/models/qwen4/Qwen4-35B-A3B-qwen4exp-Q4K.gguf"),
            PathBuf::from,
        );
        let mut mode = None;
        let mut it = std::env::args().skip(1);
        while let Some(a) = it.next() {
            match a.as_str() {
                "--probe" => mode = Some(Mode::Probe),
                "--decode" => mode = Some(Mode::Decode),
                "--prefill" => {
                    it.next().unwrap_or_else(|| usage());
                    mode = Some(Mode::Prefill);
                }
                "--model" => model = PathBuf::from(it.next().unwrap_or_else(|| usage())),
                "--ctx" | "--tokens" | "--runs" | "--chunk" => {
                    it.next()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or_else(|| usage());
                }
                _ => usage(),
            }
        }
        Args {
            model,
            mode: mode.unwrap_or_else(|| usage()),
        }
    }

    /// `ioreg`'s accelerator "Device Utilization %", `None` if unreadable.
    fn gpu_utilization() -> Option<u32> {
        let out = Command::new("ioreg")
            .args(["-r", "-d", "1", "-c", "IOAccelerator"])
            .output()
            .ok()?;
        let s = String::from_utf8_lossy(&out.stdout);
        let key = "\"Device Utilization %\"=";
        let at = s.find(key)? + key.len();
        let digits: String = s[at..].chars().take_while(char::is_ascii_digit).collect();
        digits.parse().ok()
    }

    /// Exits 2 unless the GPU is idle (5% or less).
    fn require_idle_gpu() {
        match gpu_utilization() {
            Some(u) if u <= 5 => {}
            Some(u) => {
                eprintln!("GPU busy ({u}%): close other GPU users (a running plank) and retry");
                std::process::exit(2)
            }
            None => {
                eprintln!("GPU busy (unknown%): ioreg gave no utilization; not measuring");
                std::process::exit(2)
            }
        }
    }

    fn git_commit() -> String {
        Command::new("git")
            .args(["rev-parse", "--short", "HEAD"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map_or_else(|| "unknown".to_owned(), |s| s.trim().to_owned())
    }

    fn file_name(p: &std::path::Path) -> String {
        p.file_name()
            .map_or_else(String::new, |f| f.to_string_lossy().into_owned())
    }

    fn append_ledger(line: &str) {
        if profile::level() >= 2 {
            eprintln!("PLANK_QWEN4_TIMING >= 2 inserts syncs: not writing the ledger");
            return;
        }
        let dir = PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".plank/bench");
        if std::fs::create_dir_all(&dir).is_ok()
            && let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(dir.join("qwen4-metal.jsonl"))
        {
            let _ = f.write_all(line.as_bytes());
        }
    }

    fn now() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs())
    }

    #[expect(clippy::cast_precision_loss, reason = "printed byte counts")]
    fn probe_run(a: &Args) {
        require_idle_gpu();
        let ctx = Context::new().unwrap_or_else(|e| {
            eprintln!("Metal: {e}");
            std::process::exit(1)
        });
        println!(
            "device {}, recommended working set {:.1} GiB",
            ctx.device_name(),
            ctx.recommended_working_set() as f64 / f64::from(1u32 << 30)
        );
        let bw = probe::bandwidth(&ctx, PROBE_BYTES, 2, 10).unwrap_or_else(|e| {
            eprintln!("probe: {e}");
            std::process::exit(1)
        });
        let mut s = bw.seconds.clone();
        s.sort_by(f64::total_cmp);
        println!(
            "probe: {} GiB copy, GPU seconds min {:.4} median {:.4} max {:.4}: {:.1} GB/s",
            bw.bytes >> 30,
            s[0],
            s[s.len() / 2],
            s[s.len() - 1],
            bw.gbs
        );
        let mut extra = String::new();
        if a.model.exists() {
            let m = Model::open(&a.model).unwrap_or_else(|e| {
                eprintln!("{}: {e}", a.model.display());
                std::process::exit(1)
            });
            for c in [2048usize, 32768] {
                let b = bytes_per_token(&m, c);
                let ceiling = bw.gbs * 1e9 / b as f64;
                println!(
                    "ctx {c}: {b} bytes per decode token ({:.3} GB), ceiling {ceiling:.1} tok/s",
                    b as f64 / 1e9
                );
                let _ = write!(
                    extra,
                    ",\"bytes_per_token_{c}\":{b},\"ceiling_tps_{c}\":{ceiling:.2}"
                );
                if c == 32768 && file_name(&a.model).contains("Q4K") {
                    let off = (b as f64 - SPEC_BYTES).abs() / SPEC_BYTES;
                    if off > 0.10 {
                        println!(
                            "STOP: {:.3} GB at 32K is {:.1}% off the spec's 3.6 GB",
                            b as f64 / 1e9,
                            off * 100.0
                        );
                    }
                }
            }
        } else {
            println!("no model at {}: ceilings not computed", a.model.display());
        }
        append_ledger(&format!(
            "{{\"date\":{},\"commit\":\"{}\",\"file\":\"{}\",\"case\":\"probe\",\"runs\":{},\"bw_gbs\":{:.2}{extra},\"timing_level\":{}}}\n",
            now(),
            git_commit(),
            file_name(&a.model),
            bw.seconds.len(),
            bw.gbs,
            profile::level()
        ));
    }

    pub fn main() {
        let a = parse();
        match a.mode {
            Mode::Probe => probe_run(&a),
            Mode::Decode => {
                eprintln!("--decode: not available before M4a Task 8");
                std::process::exit(1)
            }
            Mode::Prefill => {
                eprintln!("--prefill: not available before M4b");
                std::process::exit(1)
            }
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn main() {
    bench::main();
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
fn main() {
    eprintln!("qwen4_metal_bench needs --features metal on macOS");
    std::process::exit(1)
}
