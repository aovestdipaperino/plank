//! A real child process: `plank --engine-host echo` answers the protocol.

use std::path::PathBuf;
use std::process::Command;
use std::sync::mpsc;
use std::time::Duration;

use plank::engine::{Engine, EngineEvent, GenerationOptions, Prompt};
use plank::pluginengine::PluginEngine;
use trace_stream::syntax::ToolSyntax;

fn plank() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_plank"))
}

/// A scratch `HOME` with its `.plank` already present, so the child never
/// falls back to the shared home or touches the developer's real one.
fn scratch_home(tag: &str) -> PathBuf {
    let home =
        std::env::temp_dir().join(format!("plank-plugin-engine-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(home.join(".plank")).unwrap();
    home
}

#[test]
fn the_echo_host_handshakes_and_counts_tokens() {
    let home = scratch_home("echo");
    let mut cmd = Command::new(plank());
    cmd.args(["--engine-host", "echo"])
        .env("HOME", &home)
        .env_remove("PLANK_ENGINE_HOST");
    let mut engine = PluginEngine::spawn_command(cmd, ToolSyntax::Dsml41.id()).unwrap();
    assert!(engine.count_tokens("hello world") > 0);
    assert_eq!(engine.ctx_size(), 8192);
    // `count_tokens` falls back to an estimate on a dead link, so a full
    // generation is what proves the child serves past the handshake.
    let mut text = String::new();
    engine
        .generate(
            Prompt::Flat("hello world"),
            &GenerationOptions::default(),
            &|| false,
            &|| false,
            &mut |ev| {
                if let EngineEvent::Text(t) = ev {
                    text.push_str(&t);
                }
            },
        )
        .unwrap();
    assert_eq!(
        text,
        "(echo engine 🦀) no model loaded; transcript is 11 bytes\n"
    );
    drop(engine);
    let _ = std::fs::remove_dir_all(&home);
}

/// The real host exits on `Shutdown` by itself: a respawning engine's drop
/// returns well inside its kill bound with the process reaped, and so can
/// release the GPU and be reopened.
#[cfg(unix)]
#[test]
fn dropping_a_respawning_engine_lets_the_real_host_exit_and_reaps_it() {
    let home = scratch_home("drop");
    let pids = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let (p, h) = (pids.clone(), home.clone());
    let engine = PluginEngine::with_respawn(
        Box::new(move || {
            let mut cmd = Command::new(plank());
            cmd.args(["--engine-host", "echo"])
                .env("HOME", &h)
                .env_remove("PLANK_ENGINE_HOST");
            let link = plank::pluginengine::Link::from_command(cmd)?;
            p.lock().unwrap().extend(link.pid());
            Ok(link)
        }),
        ToolSyntax::Dsml41.id(),
        Box::new(|_| {}),
    )
    .unwrap();
    assert!(engine.can_release_gpu());
    let pid = libc::pid_t::try_from(pids.lock().unwrap()[0]).unwrap();
    let started = std::time::Instant::now();
    drop(engine);
    let took = started.elapsed();
    assert!(
        took < Duration::from_secs(5),
        "killed at the bound: {took:?}"
    );
    // SAFETY: signal 0 only checks that the pid exists.
    assert_eq!(unsafe { libc::kill(pid, 0) }, -1, "host reaped");
    assert_eq!(pids.lock().unwrap().len(), 1, "drop never respawns");
    let _ = std::fs::remove_dir_all(&home);
}

/// Spawns `cmd`, failing after `limit` instead of hanging when the child
/// never completes the handshake.
fn spawn_within(cmd: Command, syntax: &'static str, limit: Duration) -> PluginEngine {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(PluginEngine::spawn_command(cmd, syntax));
    });
    rx.recv_timeout(limit)
        .expect("the engine host never completed the handshake")
        .unwrap()
}

/// The normal startup, then the seam: with `--fake-gpu` (no model, no gate,
/// no download, in every build) the host builds its engine as a launch
/// would and serves it, with startup chatter kept off the protocol stream.
#[test]
fn a_normal_launch_after_engine_host_serves_its_local_engine() {
    let home = scratch_home("fake");
    let mut cmd = Command::new(plank());
    cmd.args(["--engine-host", "--fake-gpu", "-c", "4096"])
        .current_dir(&home)
        .env("HOME", &home)
        .env_remove("PLANK_ENGINE_HOST");
    // The fake engine reports the catalog default's name in its own
    // namespace, and the host announces the dialect that name selects.
    let name = format!("ds4vision{}", plank::fakegpu::NAMESPACE_SUFFIX);
    let syntax = ToolSyntax::for_model_name(&name).id();
    let engine = spawn_within(cmd, syntax, Duration::from_secs(60));
    assert_eq!(engine.model_name(), name);
    assert_eq!(engine.ctx_size(), 4096);
    drop(engine);
    let _ = std::fs::remove_dir_all(&home);
}

/// A real native Gemma engine, opened twice from one tiny GGUF, answers the
/// same way direct and behind `serve` + [`PluginEngine`] over pipes.
#[cfg(feature = "gemma")]
mod gemma_differential {
    use std::io::pipe;
    use std::path::{Path, PathBuf};

    use engine_host::{HostInfo, serve};
    use plank::config::Backend;
    use plank::engine::{
        Engine, EngineEvent, GenerationOptions, GenerationStats, Prompt, ThinkMode,
    };
    use plank::gemmaengine::GemmaEngine;
    use plank::pluginengine::PluginEngine;
    use trace_stream::syntax::ToolSyntax;

    const CTX: i32 = 256;

    /// `open_on_cpu` is test-only inside the crate, so an integration test
    /// asks `open` for the CPU explicitly.
    fn open(path: &Path) -> GemmaEngine {
        GemmaEngine::open(path, CTX, Some(Backend::Cpu)).unwrap()
    }

    /// A fresh engine opened from `path` on a host thread, behind pipes.
    fn piped(path: &Path) -> PluginEngine {
        let (req_r, req_w) = pipe().unwrap();
        let (resp_r, resp_w) = pipe().unwrap();
        let path = path.to_path_buf();
        let info = HostInfo {
            plugin: "gemma".into(),
            version: "0".into(),
            syntax_id: ToolSyntax::Gemma.id().into(),
        };
        std::thread::spawn(move || {
            let mut e = open(&path);
            let _ = serve(&mut e, &info, req_r, resp_w);
        });
        PluginEngine::from_streams(resp_r, req_w, ToolSyntax::Gemma.id()).unwrap()
    }

    fn opts() -> GenerationOptions {
        GenerationOptions {
            n_predict: 16,
            ctx_size: CTX,
            temperature: 0.0,
            think_mode: ThinkMode::Off,
            ..GenerationOptions::default()
        }
    }

    fn run(e: &mut dyn Engine, flat: &str) -> (String, GenerationStats) {
        let mut text = String::new();
        let stats = e
            .generate(
                Prompt::Flat(flat),
                &opts(),
                &|| false,
                &|| false,
                &mut |ev| {
                    if let EngineEvent::Text(t) = ev {
                        text.push_str(&t);
                    }
                },
            )
            .unwrap();
        (text, stats)
    }

    #[test]
    fn a_real_gemma_engine_behaves_identically_direct_and_piped() {
        let path: PathBuf = std::env::temp_dir().join(format!(
            "plank-plugin-engine-gemma-{}.gguf",
            std::process::id()
        ));
        gemma_engine::testgguf::write_tiny(&path, &gemma_engine::testgguf::TinyConfig::default())
            .unwrap();
        let mut direct = open(&path);
        let mut wire = piped(&path);

        for s in ["hello world", "fn main() {}", "café ☕ 日本語"] {
            assert_eq!(wire.count_tokens(s), direct.count_tokens(s), "{s:?}");
        }

        let t1 = "[system]\nsys\n[user]\nhello\n";
        let (want1, want1_stats) = run(&mut direct, t1);
        let (got1, got1_stats) = run(&mut wire, t1);
        assert!(
            want1_stats.generated > 0,
            "the direct engine generated nothing"
        );
        assert_eq!(got1, want1);
        assert_eq!(got1_stats.generated, want1_stats.generated);

        let t2 = format!("{t1}[assistant]\n{want1}\n[user]\nmore\n");
        let want_probe = direct.kv_reuse_probe(&t2, ThinkMode::Off);
        assert!(want_probe.is_some_and(|p| p.common > 0), "{want_probe:?}");
        assert_eq!(wire.kv_reuse_probe(&t2, ThinkMode::Off), want_probe);

        let blob = wire.get_kv().expect("the piped engine returned no KV");
        let mut fresh = piped(&path);
        fresh.set_kv(&blob).unwrap();
        // A restored KV is what makes the fresh engine reuse the prefix; a
        // fresh engine without it would still generate the same greedy text.
        assert_eq!(fresh.kv_reuse_probe(&t2, ThinkMode::Off), want_probe);
        let (want2, want2_stats) = run(&mut direct, &t2);
        let (got2, got2_stats) = run(&mut fresh, &t2);
        assert_eq!(got2, want2);
        assert_eq!(got2_stats.generated, want2_stats.generated);

        assert_eq!(wire.kv_truncates_exactly(), direct.kv_truncates_exactly());
        assert_eq!(wire.emits_think_tags(), direct.emits_think_tags());

        drop(wire);
        drop(fresh);
        let _ = std::fs::remove_file(&path);
    }

    /// Durable KV by path: the hosted engine writes and reads the file at
    /// core's path itself, and the result matches the direct engine's.
    #[test]
    fn a_hosted_gemma_saves_and_loads_kv_by_path() {
        use plank::kvcache::KVCache;

        const SIG: &str = "plank-plugin-engine-test-sig";
        let dir =
            std::env::temp_dir().join(format!("plank-plugin-engine-kvpath-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        gemma_engine::testgguf::write_tiny(&path, &gemma_engine::testgguf::TinyConfig::default())
            .unwrap();
        let direct_file = dir.join("direct.kv_raw");
        let wire_file = dir.join("wire.kv_raw");

        let mut direct = open(&path);
        let mut wire = piped(&path);

        let t1 = "[system]\nsys\n[user]\nhello\n";
        let (want1, _) = run(&mut direct, t1);
        let (got1, _) = run(&mut wire, t1);
        assert_eq!(got1, want1);

        assert!(direct.kv_save_to(&direct_file, SIG).unwrap());
        assert!(wire.kv_save_to(&wire_file, SIG).unwrap());
        let want_cache = KVCache::from_file(&direct_file, SIG).expect("direct file decodes");
        let got_cache = KVCache::from_file(&wire_file, SIG).expect("piped file decodes");
        assert!(
            !want_cache.transcript().tokens().is_empty(),
            "the saved KV holds no tokens"
        );
        assert_eq!(got_cache.encode(SIG), want_cache.encode(SIG));

        let t2 = format!("{t1}[assistant]\n{want1}\n[user]\nmore\n");
        let want_probe = direct.kv_reuse_probe(&t2, ThinkMode::Off);
        assert!(want_probe.is_some_and(|p| p.common > 0), "{want_probe:?}");

        let mut fresh = piped(&path);
        // A wrong signature is a miss through the pipe, and loads nothing.
        assert!(!fresh.kv_load_from(&direct_file, "wrong-sig").unwrap());
        assert_ne!(fresh.kv_reuse_probe(&t2, ThinkMode::Off), want_probe);

        assert!(fresh.kv_load_from(&direct_file, SIG).unwrap());
        assert_eq!(fresh.kv_reuse_probe(&t2, ThinkMode::Off), want_probe);
        let (want2, want2_stats) = run(&mut direct, &t2);
        let (got2, got2_stats) = run(&mut fresh, &t2);
        assert_eq!(got2, want2);
        assert_eq!(got2_stats.generated, want2_stats.generated);

        drop(wire);
        drop(fresh);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
