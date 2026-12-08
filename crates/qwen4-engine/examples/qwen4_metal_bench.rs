// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The Qwen4 Metal bench: the bandwidth probe (`--probe`), decode speed
//! (`--decode`, M4a Task 8), and prefill speed (`--prefill`, M4b).
//!
//! ```sh
//! cargo run -p qwen4-engine --release --features metal --example qwen4_metal_bench -- --probe
//! cargo run -p qwen4-engine --release --features metal --example qwen4_metal_bench -- \
//!     [--model PATH] --decode --ctx N [--tokens 128] [--runs 5]
//! cargo run -p qwen4-engine --release --features metal --example qwen4_metal_bench -- \
//!     [--model PATH] --prefill N [--chunk C] [--runs 5]
//! ```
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
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::Arc;
    use std::time::Instant;

    use qwen4_engine::gguf::Gguf;
    use qwen4_engine::metal::qwen4::graph::{DEFAULT_PREFILL_CHUNK, Graph, Out};
    use qwen4_engine::metal::qwen4::stepper::MetalStepper;
    use qwen4_engine::metal::qwen4::weights::Weights;
    use qwen4_engine::metal::qwen4::{bytes_per_token, probe, profile};
    use qwen4_engine::metal::{Context, ContextOptions, TensorApi};
    use qwen4_engine::qwen4::model::Model;
    use qwen4_engine::qwen4::session::{Session, SessionConfig, argmax};
    use qwen4_engine::tokenizer::{ChatFormat, Think, Vocab};
    use serde_json::Value;

    /// The spec's decode byte count at 32K on the Q4K file (spec 4.2).
    const SPEC_BYTES: f64 = 3.6e9;
    const PROBE_BYTES: usize = 4 << 30;

    enum Mode {
        Probe,
        Decode,
        Prefill,
        Mtp,
    }

    struct Args {
        model: PathBuf,
        mtp_model: Option<PathBuf>,
        mode: Mode,
        ctx: usize,
        prefill: usize,
        chunk: usize,
        tokens: usize,
        runs: usize,
        sleep_secs: u64,
        no_diag: bool,
        draft_rows: Option<usize>,
    }

    fn usage() -> ! {
        eprintln!(
            "usage: qwen4_metal_bench --probe\n       \
             qwen4_metal_bench [--model PATH] --decode --ctx N [--chunk C] [--tokens 128] [--runs 5] [--sleep S] [--no-diag]\n       \
             qwen4_metal_bench [--model PATH] --prefill N [--chunk C] [--runs 5] [--sleep S] [--no-diag]\n       \
             qwen4_metal_bench [--model PATH] --mtp [--tokens 128] [--runs 5] [--draft-rows N]"
        );
        std::process::exit(2)
    }

    fn parse() -> Args {
        let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
        let mut model = std::env::var_os("QWEN4_GGUF").map_or_else(
            || home.join(".plank/models/qwen4/Qwen4-35B-A3B-qwen4exp-Q4K.gguf"),
            PathBuf::from,
        );
        let mut mtp_model = std::env::var_os("QWEN4_MTP_GGUF").map(PathBuf::from);
        let mut mode = None;
        let mut ctx = 2048usize;
        let mut prefill = 2048usize;
        let mut chunk = DEFAULT_PREFILL_CHUNK;
        let mut tokens = 128usize;
        let mut runs = 5usize;
        let mut sleep_secs = 0u64;
        let mut no_diag = false;
        let mut draft_rows = None;
        let mut it = std::env::args().skip(1);
        while let Some(a) = it.next() {
            match a.as_str() {
                "--probe" => mode = Some(Mode::Probe),
                "--decode" => mode = Some(Mode::Decode),
                "--mtp" => mode = Some(Mode::Mtp),
                "--draft-rows" => {
                    draft_rows = Some(
                        it.next()
                            .and_then(|v| v.parse::<usize>().ok())
                            .unwrap_or_else(|| usage()),
                    );
                }
                "--prefill" => {
                    prefill = it
                        .next()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or_else(|| usage());
                    mode = Some(Mode::Prefill);
                }
                "--model" => model = PathBuf::from(it.next().unwrap_or_else(|| usage())),
                "--mtp-model" => {
                    mtp_model = Some(PathBuf::from(it.next().unwrap_or_else(|| usage())));
                }
                "--ctx" => {
                    ctx = it
                        .next()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or_else(|| usage());
                }
                "--tokens" => {
                    tokens = it
                        .next()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or_else(|| usage());
                }
                "--runs" => {
                    runs = it
                        .next()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or_else(|| usage());
                }
                "--chunk" => {
                    chunk = it
                        .next()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or_else(|| usage());
                }
                "--sleep" => {
                    sleep_secs = it
                        .next()
                        .and_then(|v| v.parse::<u64>().ok())
                        .unwrap_or_else(|| usage());
                }
                "--no-diag" => no_diag = true,
                _ => usage(),
            }
        }
        Args {
            model,
            mtp_model,
            mode: mode.unwrap_or_else(|| usage()),
            ctx: ctx.max(1),
            prefill: prefill.max(1),
            chunk: chunk.max(1),
            tokens: tokens.max(1),
            runs: runs.max(1),
            sleep_secs,
            no_diag,
            draft_rows,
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

    fn file_name(p: &Path) -> String {
        p.file_name()
            .map_or_else(String::new, |f| f.to_string_lossy().into_owned())
    }

    fn file_tag(p: &Path) -> &'static str {
        if file_name(p).contains("Q8") {
            "Q8"
        } else {
            "Q4K"
        }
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

    fn load_prompt_tokens(model_path: &Path, need: usize) -> Vec<u32> {
        let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
        let roots = [
            home.join(".cache/plank-qwen4-oracle/ds4-68ba9aa5-metal/tests"),
            home.join(".cache/plank-qwen4-oracle/ds4-68ba9aa5-strict/tests"),
        ];
        let mut text = String::new();
        for root in &roots {
            let story = root.join("long_context_story_prompt.txt");
            let sec = root.join("long_context_security_prompt.txt");
            if story.exists() && sec.exists() {
                text.push_str(&std::fs::read_to_string(&story).unwrap_or_else(|e| {
                    eprintln!("{}: {e}", story.display());
                    std::process::exit(1)
                }));
                text.push_str(&std::fs::read_to_string(&sec).unwrap_or_else(|e| {
                    eprintln!("{}: {e}", sec.display());
                    std::process::exit(1)
                }));
                break;
            }
        }
        if text.is_empty() {
            eprintln!("prompt files not found under ~/.cache/plank-qwen4-oracle/");
            std::process::exit(1);
        }
        let (g, _) = Gguf::open_all(model_path).unwrap_or_else(|e| {
            eprintln!("{}: {e}", model_path.display());
            std::process::exit(1)
        });
        let vocab = Vocab::from_gguf(&g).unwrap_or_else(|e| {
            eprintln!("vocab: {e}");
            std::process::exit(1)
        });
        let raw = vocab.tokenize_text(&text);
        if raw.len() < need {
            eprintln!(
                "prompt tokenized to {} tokens, need at least {need}",
                raw.len()
            );
            std::process::exit(1);
        }
        raw[..need]
            .iter()
            .map(|&t| u32::try_from(t).expect("non-negative token id"))
            .collect()
    }

    /// Reads the C Metal baseline median from `~/.plank/bench/qwen4-c-metal.jsonl`
    /// for `(file_tag, case_name, field)` with default env `{}` and optional
    /// `prefill_chunk` filter.
    fn c_baseline_median_field(
        file_tag: &str,
        case_name: &str,
        field: &str,
        chunk_filter: Option<u64>,
    ) -> Option<f64> {
        let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
        let path = home.join(".plank/bench/qwen4-c-metal.jsonl");
        let content = std::fs::read_to_string(path).ok()?;
        let mut vals = Vec::new();
        for line in content.lines() {
            let Ok(v) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            if v["file"].as_str() == Some(file_tag)
                && v["case"].as_str() == Some(case_name)
                && v["env"].as_object().is_some_and(serde_json::Map::is_empty)
                && chunk_filter.is_none_or(|c| v["prefill_chunk"].as_u64() == Some(c))
                && let Some(tps) = v[field].as_f64()
            {
                vals.push(tps);
            }
        }
        if vals.is_empty() {
            return None;
        }
        vals.sort_by(f64::total_cmp);
        Some(vals[vals.len() / 2])
    }

    fn c_baseline_median(file_tag: &str, case_name: &str) -> Option<f64> {
        c_baseline_median_field(file_tag, case_name, "gen_steady_tps", None)
    }

    fn never() -> bool {
        false
    }

    fn format_edge_ids(ids: &[u32]) -> (Vec<u32>, Vec<u32>) {
        let head = ids[..ids.len().min(8)].to_vec();
        let tail = ids[ids.len().saturating_sub(8)..].to_vec();
        (head, tail)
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
            let m = Model::open_with_mtp(&a.model, a.mtp_model.as_deref()).unwrap_or_else(|e| {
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

    fn p90(sorted: &[f64]) -> f64 {
        let idx = (sorted.len() * 90)
            .div_ceil(100)
            .saturating_sub(1)
            .min(sorted.len() - 1);
        sorted[idx]
    }

    fn format_c_and_graph_json(
        c_tps: Option<f64>,
        pct_c: Option<f64>,
        graph_field: &str,
        graph_tps: Option<f64>,
    ) -> (String, String) {
        let c_json = match (c_tps, pct_c) {
            (Some(c_val), Some(pc)) => format!(",\"c_tps\":{c_val:.2},\"pct_c\":{pc:.2}"),
            _ => ",\"c_tps\":null,\"pct_c\":null".to_owned(),
        };
        let g_json = match graph_tps {
            Some(g) => format!(",\"{graph_field}\":{g:.2}"),
            None => format!(",\"{graph_field}\":null"),
        };
        (c_json, g_json)
    }

    fn decode_run(args: &Args) {
        require_idle_gpu();
        let ctx = or_die(
            Context::with_options(ContextOptions {
                tensor_api: TensorApi::Auto,
            }),
            "Metal",
        );
        let bw = or_die(probe::bandwidth(&ctx, PROBE_BYTES, 2, 10), "probe");
        let model = Arc::new(or_die(
            Model::open_with_mtp(&args.model, args.mtp_model.as_deref()),
            "Model::open_with_mtp",
        ));
        let prompt = load_prompt_tokens(&args.model, args.ctx);
        let (head8, tail8) = format_edge_ids(&prompt);
        println!(
            "prompt: {} tokens, first8={head8:?}, last8={tail8:?}, tensor_api={}",
            prompt.len(),
            ctx.tensor_api()
        );
        let weights = Arc::new(or_die(Weights::load(&ctx, &model, 0), "Weights::load"));
        let ctx_cap = args.ctx + args.tokens + 16;
        let graph = or_die(
            Graph::new(
                Arc::clone(&ctx),
                Arc::clone(&weights),
                Arc::clone(&model),
                ctx_cap,
                args.chunk,
            ),
            "Graph::new",
        );
        let sess_cfg = SessionConfig {
            ctx: ctx_cap,
            checkpoint_every: args.chunk,
            checkpoints: 8,
        };
        let mut sess = or_die(
            Session::new(MetalStepper::new(graph), sess_cfg),
            "Session::new",
        );

        let mut tps = Vec::with_capacity(args.runs);
        for run in 0..args.runs {
            if run > 0 && args.sleep_secs > 0 {
                std::thread::sleep(std::time::Duration::from_secs(args.sleep_secs));
            }
            let (steady_rate, first_ms) =
                time_decode_session(&mut sess, &prompt, args.chunk, args.tokens);
            eprintln!(
                "session run {}/{}: steady {steady_rate:.2} tok/s (first {first_ms:.2} ms, {} tokens at ctx {})",
                run + 1,
                args.runs,
                args.tokens,
                args.ctx
            );
            tps.push(steady_rate);
        }
        drop(sess);

        let graph_diag_tps = (!args.no_diag).then(|| {
            let mut diag_graph = or_die(
                Graph::new(ctx, weights, Arc::clone(&model), ctx_cap, args.chunk),
                "Graph::new diag",
            );
            let (g_rate, g_first) = time_decode_graph(&mut diag_graph, &prompt, args.tokens);
            eprintln!(
                "graph-only diag: steady {g_rate:.2} tok/s (first {g_first:.2} ms, {} tokens at ctx {})",
                args.tokens, args.ctx
            );
            g_rate
        });

        report_decode(
            args,
            &model,
            bw.gbs,
            &mut tps,
            graph_diag_tps,
            &head8,
            &tail8,
        );
    }

    #[expect(clippy::cast_precision_loss, reason = "tok/s reporting")]
    fn report_decode(
        args: &Args,
        model: &Model,
        bw_gbs: f64,
        tps: &mut [f64],
        graph_diag_tps: Option<f64>,
        head8: &[u32],
        tail8: &[u32],
    ) {
        let median_tps = median(tps);
        let p90_tps = p90(tps);
        let ceiling_tps = bw_gbs * 1e9 / bytes_per_token(model, args.ctx) as f64;
        let pct_ceiling = 100.0 * median_tps / ceiling_tps;
        let case_name = match args.ctx {
            2048 => "decode2k".to_owned(),
            32768 => "decode32k".to_owned(),
            other => format!("decode{other}"),
        };
        let c_tps = c_baseline_median(file_tag(&args.model), &case_name);
        let pct_c = c_tps.map(|val| 100.0 * median_tps / val);

        print!(
            "decode ctx={} chunk={} tokens={} runs={}: session median {median_tps:.2} tok/s (p90 {p90_tps:.2})",
            args.ctx, args.chunk, args.tokens, args.runs
        );
        if let Some(g_rate) = graph_diag_tps {
            print!(" | graph-only {g_rate:.2} tok/s");
        }
        print!(" | bw {bw_gbs:.1} GB/s, ceiling {ceiling_tps:.1} tok/s ({pct_ceiling:.1}%)");
        if let (Some(c_val), Some(pc)) = (c_tps, pct_c) {
            println!(" | C {c_val:.2} tok/s ({pc:.1}%)");
        } else {
            println!(" | C n/a");
        }

        let (c_json, g_json) = format_c_and_graph_json(c_tps, pct_c, "graph_tps", graph_diag_tps);
        append_ledger(&format!(
            "{{\"date\":{},\"commit\":\"{}\",\"file\":\"{}\",\"case\":\"{case_name}\",\
             \"ctx\":{},\"chunk\":{},\"runs\":{},\"median_tps\":{median_tps:.2},\
             \"p90_tps\":{p90_tps:.2}{g_json},\"bw_gbs\":{bw_gbs:.2},\"ceiling_tps\":{ceiling_tps:.2},\
             \"pct_ceiling\":{pct_ceiling:.2}{c_json},\"first8\":{head8:?},\"last8\":{tail8:?},\
             \"timing_level\":{}}}\n",
            now(),
            git_commit(),
            file_name(&args.model),
            args.ctx,
            args.chunk,
            args.runs,
            profile::level()
        ));
    }

    #[expect(clippy::cast_precision_loss, reason = "tok/s")]
    fn time_decode_session(
        sess: &mut Session<MetalStepper>,
        prompt: &[u32],
        chunk: usize,
        tokens: usize,
    ) -> (f64, f64) {
        or_die(sess.truncate(0), "truncate(0)");
        let mut start = 0;
        let mut last_logits = None;
        while start < prompt.len() {
            let end = (start + chunk).min(prompt.len());
            last_logits = or_die(
                sess.prefill(&prompt[start..end], &never),
                "Session::prefill",
            );
            start = end;
        }
        let mut next = argmax(last_logits.as_deref().expect("prefill returned logits"));

        let t0 = Instant::now();
        next = or_die(sess.step_greedy(next), "Session::step_greedy");
        let first_ms = t0.elapsed().as_secs_f64() * 1e3;
        if tokens <= 1 {
            return (1e3 / first_ms.max(1e-9), first_ms);
        }
        let steady_n = tokens - 1;
        let t_steady = Instant::now();
        for _ in 0..steady_n {
            next = or_die(sess.step_greedy(next), "Session::step_greedy");
        }
        let steady_tps = steady_n as f64 / t_steady.elapsed().as_secs_f64();
        (steady_tps, first_ms)
    }

    #[expect(clippy::cast_precision_loss, reason = "tok/s")]
    fn time_decode_graph(graph: &mut Graph, prompt: &[u32], tokens: usize) -> (f64, f64) {
        graph.reset();
        let ctx = prompt.len();
        let cap = graph.cap_tokens();
        let mut start = 0;
        let mut next = 0u32;
        while start < ctx {
            let end = (start + cap).min(ctx);
            let out = if end == ctx {
                Out::Argmax(&mut next)
            } else {
                Out::None
            };
            or_die(graph.forward(&prompt[start..end], out), "Graph::forward");
            start = end;
        }

        let t0 = Instant::now();
        let mut out = 0u32;
        or_die(graph.forward(&[next], Out::Argmax(&mut out)), "decode");
        next = out;
        let first_ms = t0.elapsed().as_secs_f64() * 1e3;
        if tokens <= 1 {
            return (1e3 / first_ms.max(1e-9), first_ms);
        }
        let steady_n = tokens - 1;
        let t_steady = Instant::now();
        for _ in 0..steady_n {
            let mut o = 0u32;
            or_die(graph.forward(&[next], Out::Argmax(&mut o)), "decode");
            next = o;
        }
        let steady_tps = steady_n as f64 / t_steady.elapsed().as_secs_f64();
        (steady_tps, first_ms)
    }

    #[expect(clippy::cast_precision_loss, reason = "tok/s")]
    fn time_prefill_session(
        sess: &mut Session<MetalStepper>,
        prompt: &[u32],
        chunk: usize,
        runs: usize,
        sleep_secs: u64,
    ) -> (Vec<f64>, Vec<f64>, usize) {
        let mut sess_tps = Vec::with_capacity(runs);
        let mut replay_ms = Vec::with_capacity(runs);
        let mut last_replayed = 0usize;
        for run in 0..runs {
            if run > 0 && sleep_secs > 0 {
                std::thread::sleep(std::time::Duration::from_secs(sleep_secs));
            }
            sess.truncate(0).unwrap_or_else(|e| {
                eprintln!("truncate(0): {e}");
                std::process::exit(1)
            });
            let t0 = Instant::now();
            let mut start = 0;
            while start < prompt.len() {
                let end = (start + chunk).min(prompt.len());
                sess.prefill(&prompt[start..end], &never)
                    .unwrap_or_else(|e| {
                        eprintln!("Session::prefill: {e}");
                        std::process::exit(1)
                    });
                start = end;
            }
            let rate = prompt.len() as f64 / t0.elapsed().as_secs_f64();

            // Worst-case truncate replay right after a full chunk.
            let t_rep = Instant::now();
            sess.truncate(prompt.len() - 1).unwrap_or_else(|e| {
                eprintln!("truncate(depth-1): {e}");
                std::process::exit(1)
            });
            let rep_ms = t_rep.elapsed().as_secs_f64() * 1e3;
            last_replayed = sess.last_replay();
            eprintln!(
                "session run {}/{runs}: {rate:.2} tok/s ({} tok, chunk {chunk}) | truncate(-1) replay {last_replayed} tok in {rep_ms:.1} ms",
                run + 1,
                prompt.len()
            );
            sess_tps.push(rate);
            replay_ms.push(rep_ms);
        }
        (sess_tps, replay_ms, last_replayed)
    }

    #[expect(clippy::cast_precision_loss, reason = "tok/s")]
    fn time_prefill_graph(
        graph: &mut Graph,
        prompt: &[u32],
        n_vocab: usize,
        chunk: usize,
        runs: usize,
    ) -> Vec<f64> {
        let mut graph_tps = Vec::with_capacity(runs);
        let mut logits = vec![0.0f32; n_vocab];
        for run in 0..runs {
            graph.reset();
            let t0 = Instant::now();
            let mut start = 0;
            while start < prompt.len() {
                let end = (start + chunk).min(prompt.len());
                let out = if end == prompt.len() {
                    Out::Last(&mut logits)
                } else {
                    Out::None
                };
                graph.forward(&prompt[start..end], out).unwrap_or_else(|e| {
                    eprintln!("Graph::forward: {e}");
                    std::process::exit(1)
                });
                start = end;
            }
            let rate = prompt.len() as f64 / t0.elapsed().as_secs_f64();
            eprintln!(
                "graph-only run {}/{runs}: {rate:.2} tok/s ({} tok, chunk {chunk})",
                run + 1,
                prompt.len()
            );
            graph_tps.push(rate);
        }
        graph_tps
    }

    fn or_die<T, E: std::fmt::Display>(res: Result<T, E>, what: &str) -> T {
        res.unwrap_or_else(|e| {
            eprintln!("{what}: {e}");
            std::process::exit(1)
        })
    }

    #[expect(clippy::cast_precision_loss, reason = "tok/s and GiB reporting")]
    fn prefill_run(args: &Args) {
        require_idle_gpu();
        let ctx = or_die(
            Context::with_options(ContextOptions {
                tensor_api: TensorApi::Auto,
            }),
            "Metal",
        );
        let model = Arc::new(or_die(
            Model::open_with_mtp(&args.model, args.mtp_model.as_deref()),
            "Model::open_with_mtp",
        ));
        let prompt = load_prompt_tokens(&args.model, args.prefill);
        let (head8, tail8) = format_edge_ids(&prompt);
        println!(
            "prompt: {} tokens, first8={head8:?}, last8={tail8:?}, tensor_api={}",
            prompt.len(),
            ctx.tensor_api()
        );
        let weights = Arc::new(or_die(Weights::load(&ctx, &model, 0), "Weights::load"));
        let ctx_cap = args.prefill + 16;
        let graph = or_die(
            Graph::new(
                Arc::clone(&ctx),
                Arc::clone(&weights),
                Arc::clone(&model),
                ctx_cap,
                args.chunk,
            ),
            "Graph::new",
        );
        let scratch_bytes = graph.scratch_bytes();
        let sess_cfg = SessionConfig {
            ctx: ctx_cap,
            checkpoint_every: args.chunk,
            checkpoints: 8,
        };
        let mut sess = or_die(
            Session::new(MetalStepper::new(graph), sess_cfg),
            "Session::new",
        );

        let (mut sess_tps, mut replay_ms, last_replayed) =
            time_prefill_session(&mut sess, &prompt, args.chunk, args.runs, args.sleep_secs);
        drop(sess);

        let median_graph_tps = (!args.no_diag).then(|| {
            let mut diag_graph = or_die(
                Graph::new(ctx, weights, Arc::clone(&model), ctx_cap, args.chunk),
                "Graph::new diag",
            );
            let mut graph_tps = time_prefill_graph(
                &mut diag_graph,
                &prompt,
                model.config().n_vocab,
                args.chunk,
                1,
            );
            median(&mut graph_tps)
        });

        let median_tps = median(&mut sess_tps);
        let p90_tps = p90(&sess_tps);
        let median_replay_ms = median(&mut replay_ms);
        let scratch_gib = scratch_bytes as f64 / f64::from(1u32 << 30);

        let case_name = format!("prefill{}", args.prefill);
        let c_tps =
            c_baseline_median_field(file_tag(&args.model), &case_name, "prefill_tps", Some(0));
        let pct_c = c_tps.map(|val| 100.0 * median_tps / val);

        print!(
            "prefill n={} chunk={} runs={}: session median {median_tps:.2} tok/s (p90 {p90_tps:.2})",
            args.prefill, args.chunk, args.runs
        );
        if let Some(g) = median_graph_tps {
            print!(" | graph-only {g:.2} tok/s");
        }
        print!(
            " | scratch {scratch_bytes} B ({scratch_gib:.3} GiB) \
             | truncate(-1) replay {last_replayed} tok in {median_replay_ms:.1} ms",
        );
        if let (Some(c_val), Some(pc)) = (c_tps, pct_c) {
            println!(" | C {c_val:.2} tok/s ({pc:.1}%)");
        } else {
            println!(" | C n/a");
        }

        let (c_json, g_json) =
            format_c_and_graph_json(c_tps, pct_c, "graph_median_tps", median_graph_tps);
        append_ledger(&format!(
            "{{\"date\":{},\"commit\":\"{}\",\"file\":\"{}\",\"case\":\"{case_name}\",\
             \"ctx\":{},\"chunk\":{},\"runs\":{},\"median_tps\":{median_tps:.2},\
             \"p90_tps\":{p90_tps:.2}{g_json},\
             \"scratch_bytes\":{scratch_bytes},\"replay_tokens\":{last_replayed},\
             \"replay_ms\":{median_replay_ms:.2},\"first8\":{head8:?},\"last8\":{tail8:?}\
             {c_json},\"timing_level\":{}}}\n",
            now(),
            git_commit(),
            file_name(&args.model),
            args.prefill,
            args.chunk,
            args.runs,
            profile::level()
        ));
    }

    fn median(vals: &mut [f64]) -> f64 {
        vals.sort_by(f64::total_cmp);
        vals[vals.len() / 2]
    }

    const MTP_PROMPTS: [(&str, &str); 6] = [
        (
            "code",
            "Write a Rust implementation of binary search on a sorted slice with doc comments and unit tests.",
        ),
        (
            "prose",
            "Explain how copy-on-write filesystems like APFS and ZFS handle snapshots and why cloning large files is nearly instantaneous.",
        ),
        (
            "math",
            "Prove by induction that the sum of the first n odd positive integers equals n squared, and then derive the closed form for the sum of squares.",
        ),
        (
            "json",
            "Emit a JSON object describing a CI pipeline with four stages (fmt, clippy, unit_tests, release_build), each having commands, timeout_secs, and depends_on fields.",
        ),
        (
            "rust_edit",
            "Refactor a Rust function that reads a UTF-8 config file and parses key=value pairs into a HashMap so it returns a typed error enum without unwrap or expect.",
        ),
        (
            "qa",
            "Compare TCP congestion control algorithms Reno, CUBIC, and BBR in terms of loss detection, bandwidth probing, and latency under bufferbloat.",
        ),
    ];

    #[expect(
        clippy::cast_precision_loss,
        reason = "benchmark throughput and ratio statistics in f64"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "self-contained interleaved 6-prompt MTP benchmark harness"
    )]
    fn mtp_run(args: &Args) {
        require_idle_gpu();
        let ctx = Context::with_options(ContextOptions {
            tensor_api: TensorApi::Auto,
        })
        .unwrap_or_else(|e| {
            eprintln!("Metal context: {e}");
            std::process::exit(1)
        });
        let (g_hdr, _) = Gguf::open_all(&args.model).unwrap_or_else(|e| {
            eprintln!("{}: {e}", args.model.display());
            std::process::exit(1)
        });
        let vocab = Vocab::from_gguf(&g_hdr)
            .unwrap_or_else(|e| {
                eprintln!("vocab: {e}");
                std::process::exit(1)
            })
            .with_chat_format(ChatFormat::C);
        let model = Arc::new(
            Model::open_with_mtp(&args.model, args.mtp_model.as_deref()).unwrap_or_else(|e| {
                eprintln!("{}: {e}", args.model.display());
                std::process::exit(1)
            }),
        );
        if !model.has_mtp() {
            eprintln!("model {} has no MTP block (blk.40)", args.model.display());
            std::process::exit(1);
        }
        let weights = Arc::new(Weights::load(&ctx, &model, 0).unwrap_or_else(|e| {
            eprintln!("weights: {e}");
            std::process::exit(1)
        }));

        let prompts: Vec<(&str, Vec<u32>)> = MTP_PROMPTS
            .iter()
            .map(|&(name, user)| {
                let ids = vocab
                    .encode_chat_prompt("You are a concise technical assistant.", user, Think::None)
                    .expect("encode_chat_prompt");
                let u32s: Vec<u32> = ids
                    .into_iter()
                    .map(|t| u32::try_from(t).expect("non-negative token id"))
                    .collect();
                (name, u32s)
            })
            .collect();

        let max_prompt = prompts.iter().map(|(_, p)| p.len()).max().unwrap_or(0);
        let ctx_cap = (max_prompt + args.tokens + 32).max(512);
        let scfg = SessionConfig {
            ctx: ctx_cap,
            checkpoint_every: 512,
            checkpoints: 4,
        };
        let mut graph = Graph::new(
            Arc::clone(&ctx),
            Arc::clone(&weights),
            Arc::clone(&model),
            ctx_cap,
            256,
        )
        .unwrap_or_else(|e| {
            eprintln!("Graph::new: {e}");
            std::process::exit(1)
        });
        graph.set_mtp_draft_rows(args.draft_rows);
        let eff_draft_rows = graph.effective_mtp_draft_rows();
        let mut sess = Session::new(MetalStepper::new(graph), scfg).unwrap_or_else(|e| {
            eprintln!("Session::new: {e}");
            std::process::exit(1)
        });

        let n_prompts = prompts.len();
        let mut plain_tps_per_prompt = vec![Vec::with_capacity(args.runs); n_prompts];
        let mut mtp_tps_per_prompt = vec![Vec::with_capacity(args.runs); n_prompts];
        let mut plain_total_tps = Vec::with_capacity(args.runs);
        let mut mtp_total_tps = Vec::with_capacity(args.runs);
        let mut exact_matches = 0usize;
        let mut total_steps = 0usize;
        let mut total_accepted = 0usize;
        let mut total_committed = 0usize;

        for run in 0..args.runs {
            let mut run_plain_secs = 0.0f64;
            let mut run_mtp_secs = 0.0f64;
            let mut run_plain_toks = 0usize;
            let mut run_mtp_toks = 0usize;

            for (pi, (name, prompt)) in prompts.iter().enumerate() {
                // 1. Plain greedy decode
                sess.truncate(0).expect("reset for plain");
                let p_logits = sess
                    .prefill(prompt, &|| false)
                    .expect("plain prefill")
                    .expect("logits");
                let first_tok = argmax(&p_logits);
                let mut plain_gen = Vec::with_capacity(args.tokens);
                let mut cur = first_tok;
                let t0 = Instant::now();
                for _ in 0..args.tokens {
                    plain_gen.push(cur);
                    if plain_gen.len() == args.tokens {
                        break;
                    }
                    cur = sess.step_greedy(cur).expect("step_greedy");
                }
                let dt_plain = t0.elapsed().as_secs_f64();
                let gen_steps = args.tokens.saturating_sub(1);
                plain_tps_per_prompt[pi].push(gen_steps as f64 / dt_plain);
                run_plain_secs += dt_plain;
                run_plain_toks += gen_steps;

                // 2. Interleaved MTP greedy decode
                sess.truncate(0).expect("reset for mtp");
                let s_logits = sess
                    .prefill(prompt, &|| false)
                    .expect("mtp prefill")
                    .expect("logits");
                assert_eq!(argmax(&s_logits), first_tok, "prefill argmax mismatch");
                let mut mtp_gen = Vec::with_capacity(args.tokens);
                let mut cur = first_tok;
                let mut steps = 0usize;
                let mut accepted = 0usize;
                let mut committed = 0usize;
                let t1 = Instant::now();
                while mtp_gen.len() < args.tokens {
                    mtp_gen.push(cur);
                    if mtp_gen.len() == args.tokens {
                        break;
                    }
                    if let Some((drafts, targets)) =
                        sess.spec_verify_greedy(cur, 1).expect("spec_verify_greedy")
                    {
                        steps += 1;
                        let draft = drafts[0];
                        if targets[0] == draft && mtp_gen.len() < args.tokens {
                            sess.spec_commit(2).expect("spec_commit(2)");
                            accepted += 1;
                            committed += 2;
                            mtp_gen.push(draft);
                            cur = targets[1];
                        } else {
                            sess.spec_commit(1).expect("spec_commit(1)");
                            committed += 1;
                            cur = targets[0];
                        }
                    } else {
                        cur = sess.step_greedy(cur).expect("fallback step_greedy");
                    }
                }
                let dt_mtp = t1.elapsed().as_secs_f64();
                mtp_tps_per_prompt[pi].push(gen_steps as f64 / dt_mtp);
                run_mtp_secs += dt_mtp;
                run_mtp_toks += gen_steps;

                if mtp_gen != plain_gen {
                    let first_diff = mtp_gen
                        .iter()
                        .zip(&plain_gen)
                        .position(|(a, b)| a != b)
                        .unwrap_or(0);
                    eprintln!(
                        "FAIL: MTP greedy mismatch on prompt '{name}' run {run} at token {first_diff}: \
                         mtp={} plain={}",
                        mtp_gen[first_diff], plain_gen[first_diff]
                    );
                    std::process::exit(1);
                }
                if run == 0 {
                    exact_matches += 1;
                }
                total_steps += steps;
                total_accepted += accepted;
                total_committed += committed;
            }
            plain_total_tps.push(run_plain_toks as f64 / run_plain_secs);
            mtp_total_tps.push(run_mtp_toks as f64 / run_mtp_secs);
        }

        println!(
            "mtp bench ({}, draft_rows={eff_draft_rows}, tokens={}, runs={}, exact={exact_matches}/{n_prompts}):",
            file_tag(&args.model),
            args.tokens,
            args.runs
        );
        for (pi, (name, _)) in prompts.iter().enumerate() {
            let p_med = median(&mut plain_tps_per_prompt[pi]);
            let m_med = median(&mut mtp_tps_per_prompt[pi]);
            println!(
                "  {name:<10} plain {p_med:6.2} tok/s | mtp {m_med:6.2} tok/s | speedup {:.3}x",
                m_med / p_med
            );
        }
        let overall_plain = median(&mut plain_total_tps);
        let overall_mtp = median(&mut mtp_total_tps);
        let speedup = overall_mtp / overall_plain;
        let accept_rate = if total_steps > 0 {
            100.0 * total_accepted as f64 / total_steps as f64
        } else {
            0.0
        };
        let mean_committed = if total_steps > 0 {
            total_committed as f64 / total_steps as f64
        } else {
            0.0
        };
        println!(
            "OVERALL median: plain {overall_plain:.2} tok/s | mtp {overall_mtp:.2} tok/s | \
             speedup {speedup:.3}x | accept {accept_rate:.1}% | tok/cycle {mean_committed:.3} | \
             exact {exact_matches}/{n_prompts}"
        );

        append_ledger(&format!(
            "{{\"date\":{},\"commit\":\"{}\",\"file\":\"{}\",\"case\":\"mtp\",\
             \"draft_rows\":{eff_draft_rows},\"tokens\":{},\"runs\":{},\
             \"plain_tps\":{overall_plain:.2},\"mtp_tps\":{overall_mtp:.2},\
             \"speedup\":{speedup:.4},\"accept_pct\":{accept_rate:.2},\
             \"tok_per_cycle\":{mean_committed:.4},\"exact\":{exact_matches},\
             \"prompts\":{n_prompts}}}\n",
            now(),
            git_commit(),
            file_name(&args.model),
            args.tokens,
            args.runs,
        ));
    }

    pub fn main() {
        let a = parse();
        match a.mode {
            Mode::Probe => probe_run(&a),
            Mode::Decode => decode_run(&a),
            Mode::Prefill => prefill_run(&a),
            Mode::Mtp => mtp_run(&a),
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
