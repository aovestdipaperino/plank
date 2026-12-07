//! The `flint-plugin` binary, driven by [`PluginEngine`] over its stdio,
//! answers exactly as the in-process [`FlintEngine`] on the same file.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use engine_api::Backend;
use engine_api::engine::{
    Engine, EngineEvent, GenerationOptions, GenerationStats, Prompt, ThinkMode,
};
use engine_api::kvcache::KVCache;
use engine_client::PluginEngine;
use flint_engine::config::FlintConfig;
use flint_engine::testgguf::{FLINT_MARKERS, tiny_flint_builder, tiny_flint_config, tiny_vocab};
use native_engine::flintengine::FlintEngine;
use trace_stream::syntax::ToolSyntax;

const CTX: i32 = 128;
const SIG: &str = "flint-plugin-test-sig";

/// The seed native-engine's Flint tests use: its greedy reply to a short
/// turn wins every step by a clear logit gap, so CPU float noise between
/// two processes cannot flip a token.
const SEED: u64 = 54;

fn plugin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_flint-plugin"))
}

/// `flint-engine`'s test config with a 256-token window.
fn config() -> FlintConfig {
    tiny_flint_config(256)
}

/// A scratch directory holding the tiny Flint GGUF and a `home/.plank`, so
/// the child never touches the developer's real home.
struct Scratch {
    dir: PathBuf,
}

impl Scratch {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("flint-plugin-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("home").join(".plank")).unwrap();
        let b = tiny_vocab(
            tiny_flint_builder(&config(), 256 + FLINT_MARKERS.len(), 0.5, SEED),
            &FLINT_MARKERS,
        );
        std::fs::write(dir.join("tiny.gguf"), b.bytes()).unwrap();
        Self { dir }
    }

    fn model(&self) -> PathBuf {
        self.dir.join("tiny.gguf")
    }

    fn command(&self) -> Command {
        let mut cmd = Command::new(plugin());
        cmd.arg(self.model())
            .args(["--ctx", &CTX.to_string(), "--cpu"])
            .current_dir(&self.dir)
            .env("HOME", self.dir.join("home"));
        cmd
    }

    /// A plugin process behind [`PluginEngine::spawn_command`], failing
    /// after a minute instead of hanging when the handshake never ends.
    fn spawn(&self) -> PluginEngine {
        let cmd = self.command();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(PluginEngine::spawn_command(cmd, ToolSyntax::Flint.id()));
        });
        rx.recv_timeout(Duration::from_secs(60))
            .expect("flint-plugin never completed the handshake")
            .unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn direct(path: &Path) -> FlintEngine {
    FlintEngine::open(path, CTX, Some(Backend::Cpu)).unwrap()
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

const T1: &str = "[system]\nsys\n[user]\nhello\n";

#[test]
fn the_direct_engine_is_deterministic_at_temperature_zero() {
    let s = Scratch::new("determinism");
    let (a, a_stats) = run(&mut direct(&s.model()), T1);
    let (b, b_stats) = run(&mut direct(&s.model()), T1);
    assert!(a_stats.generated > 0, "the direct engine generated nothing");
    assert_eq!(a, b);
    assert_eq!(a_stats.generated, b_stats.generated);
}

#[test]
fn the_plugin_process_behaves_like_the_direct_engine() {
    let s = Scratch::new("differential");
    let mut want = direct(&s.model());
    let mut wire = s.spawn();

    for t in ["hello world", "fn main() {}", "café ☕ 日本語"] {
        assert_eq!(wire.count_tokens(t), want.count_tokens(t), "{t:?}");
    }
    assert_eq!(wire.kv_truncates_exactly(), want.kv_truncates_exactly());
    assert_eq!(wire.emits_think_tags(), want.emits_think_tags());
    assert_eq!(wire.ctx_size(), want.ctx_size());

    let (want1, want1_stats) = run(&mut want, T1);
    let (got1, got1_stats) = run(&mut wire, T1);
    assert!(
        want1_stats.generated > 0,
        "the direct engine generated nothing"
    );
    assert_eq!(got1, want1);
    assert_eq!(got1_stats.generated, want1_stats.generated);

    // Durable KV by path: the plugin writes the file itself.
    let kv_file = s.dir.join("wire.kv_raw");
    assert!(wire.kv_save_to(&kv_file, SIG).unwrap());
    assert_same_saved_kv(&s, &kv_file, &mut want, "after the first turn");

    let t2 = format!("{T1}[assistant]\n{want1}\n[user]\nmore\n");
    let want_probe = want.kv_reuse_probe(&t2, ThinkMode::Off);
    assert!(want_probe.is_some_and(|p| p.common > 0), "{want_probe:?}");

    // A fresh process reuses nothing until the file is loaded; greedy text
    // alone would match without the KV, so the probe is what proves the load.
    let mut fresh = s.spawn();
    assert_ne!(fresh.kv_reuse_probe(&t2, ThinkMode::Off), want_probe);
    assert!(fresh.kv_load_from(&kv_file, SIG).unwrap());
    assert_eq!(fresh.kv_reuse_probe(&t2, ThinkMode::Off), want_probe);

    let (want2, want2_stats) = run(&mut want, &t2);
    let (got2, got2_stats) = run(&mut fresh, &t2);
    assert_eq!(got2, want2);
    assert_eq!(got2_stats.generated, want2_stats.generated);

    let kv_file2 = s.dir.join("fresh.kv_raw");
    assert!(fresh.kv_save_to(&kv_file2, SIG).unwrap());
    assert_same_saved_kv(&s, &kv_file2, &mut want, "after the second turn");
}

/// The plugin's saved KV at `wire_file` against the direct engine's, saved
/// now: the same transcript token ids and the same KV bytes. The bytes are
/// equal on this CPU path because both processes run the same code on the
/// same file and greedy decode chose the same tokens.
fn assert_same_saved_kv(s: &Scratch, wire_file: &Path, want: &mut FlintEngine, when: &str) {
    let want_file = s.dir.join("direct.kv_raw");
    assert!(want.kv_save_to(&want_file, SIG).unwrap(), "{when}");
    let got = KVCache::from_file(wire_file, SIG).expect("the plugin's KV file decodes");
    let exp = KVCache::from_file(&want_file, SIG).expect("the direct KV file decodes");
    assert!(
        !got.transcript().tokens().is_empty(),
        "the saved KV holds no tokens {when}"
    );
    assert_eq!(
        got.transcript().tokens(),
        exp.transcript().tokens(),
        "transcript tokens {when}"
    );
    assert_eq!(got.kv().len(), exp.kv().len(), "KV length {when}");
    assert!(got.kv() == exp.kv(), "KV bytes differ {when}");
}

/// Dropping the client (Shutdown on the request pipe) ends the process on
/// its own, with success. The child is spawned here rather than through
/// `spawn_command`, whose `Drop` kills it, so its own exit is observable.
#[test]
fn dropping_the_client_ends_the_plugin_with_success() {
    let s = Scratch::new("drop");
    let mut child = s
        .command()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let (stdin, stdout) = (child.stdin.take().unwrap(), child.stdout.take().unwrap());
    let engine = PluginEngine::from_streams(stdout, stdin, ToolSyntax::Flint.id()).unwrap();
    assert!(engine.count_tokens("hello") > 0);
    drop(engine);
    assert!(wait_within(&mut child, Duration::from_secs(30)).success());
    assert_reaped(&child);
}

/// A client that hangs up without a word (EOF on stdin) ends the process
/// with success too.
#[test]
fn a_client_hang_up_ends_the_plugin_with_success() {
    let s = Scratch::new("hangup");
    let mut child = s
        .command()
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    drop(child.stdin.take());
    assert!(wait_within(&mut child, Duration::from_secs(60)).success());
    assert_reaped(&child);
}

/// A model that cannot be opened is reported on stderr with a failure
/// status, and nothing reaches the protocol stream.
#[test]
fn a_missing_model_fails_without_writing_the_protocol_stream() {
    let s = Scratch::new("missing");
    let out = Command::new(plugin())
        .arg(s.dir.join("absent.gguf"))
        .args(["--cpu"])
        .env("HOME", s.dir.join("home"))
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(out.stdout.is_empty(), "{:?}", out.stdout);
    assert!(!out.stderr.is_empty());
}

/// A backend this build cannot run is refused with status 2 and one line,
/// before the model is opened (the file does not even exist here).
#[cfg(not(feature = "cuda"))]
#[test]
fn an_unavailable_backend_is_refused_before_the_model_opens() {
    let s = Scratch::new("nocuda");
    let out = Command::new(plugin())
        .arg(s.dir.join("absent.gguf"))
        .arg("--cuda")
        .env("HOME", s.dir.join("home"))
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(out.stdout.is_empty(), "{:?}", out.stdout);
    assert_eq!(
        String::from_utf8_lossy(&out.stderr).trim(),
        "flint-plugin: --cuda is not available in this build"
    );
}

#[test]
fn bad_arguments_fail_with_usage() {
    for args in [
        &[][..],
        &["a.gguf", "--ctx"][..],
        &["a.gguf", "--bogus"][..],
    ] {
        let out = Command::new(plugin())
            .args(args)
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert!(out.stdout.is_empty(), "{args:?}");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("usage"),
            "{args:?}"
        );
    }
}

/// `--chat` runs the bare harness on the real tiny model: two stdin turns
/// give two stdout replies, with the stats lines (and no protocol frames) on
/// stderr, and a `/quit` ends the process with success.
#[test]
fn chat_mode_answers_two_turns_without_the_protocol() {
    let scratch = Scratch::new("chat");
    let mut child = scratch
        .command()
        .args(["--chat", "--temp", "0", "--max-tokens", "6"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        use std::io::Write as _;
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(b"hi\n\nthere\n/quit\n").unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "{:?}", out.status);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    // The tiny model may end a turn at once, so only the second reply is
    // known to carry text.
    assert!(stdout.trim().len() > 1, "{stdout:?}");
    let stats = stderr.lines().filter(|l| l.starts_with('[')).count();
    assert_eq!(stats, 2, "{stderr}");
    assert!(!stderr.contains("> "), "no prompt marker off a terminal");
    assert!(!stdout.contains("tokens,"), "stats stay off stdout");
}

fn wait_within(child: &mut std::process::Child, limit: Duration) -> std::process::ExitStatus {
    let deadline = Instant::now() + limit;
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            return status;
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("flint-plugin did not exit within {limit:?}");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Reaped, not a zombie: the pid no longer exists at all.
#[cfg(unix)]
fn assert_reaped(child: &std::process::Child) {
    assert_pid_reaped(child.id());
}

/// [`assert_reaped`] for a pid whose `Child` the client owns.
#[cfg(unix)]
fn assert_pid_reaped(pid: u32) {
    let pid = libc::pid_t::try_from(pid).unwrap();
    // SAFETY: signal 0 only checks that the pid exists.
    assert_eq!(unsafe { libc::kill(pid, 0) }, -1, "child reaped");
}

#[cfg(not(unix))]
fn assert_reaped(_child: &std::process::Child) {}

/// A plugin killed between calls costs the next call (a crash error), then
/// one respawn, one note line, and the same answers on the fresh process.
#[cfg(unix)]
#[test]
fn a_killed_plugin_is_respawned_once_and_answers_again() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

    let s = Scratch::new("respawn");
    let pid = Arc::new(AtomicU32::new(0));
    let spawns = Arc::new(AtomicUsize::new(0));
    let notes = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let (p, sp, n) = (pid.clone(), spawns.clone(), notes.clone());
    let dir = s.dir.clone();
    let model = s.model();
    let spawn: engine_client::SpawnFn = Box::new(move || {
        let mut cmd = Command::new(plugin());
        cmd.arg(&model)
            .args(["--ctx", &CTX.to_string(), "--cpu"])
            .current_dir(&dir)
            .env("HOME", dir.join("home"));
        let link = engine_client::Link::from_command(cmd)?;
        p.store(link.pid().unwrap(), Ordering::SeqCst);
        sp.fetch_add(1, Ordering::SeqCst);
        Ok(link)
    });
    let note: engine_client::CrashNote = Box::new(move |l| n.lock().unwrap().push(l.into()));
    let mut e = PluginEngine::with_respawn(spawn, ToolSyntax::Flint.id(), note).unwrap();
    let (first, _) = run(&mut e, T1);
    let old = pid.load(Ordering::SeqCst);
    // SAFETY: SIGKILL to the child this test spawned.
    assert_eq!(
        unsafe { libc::kill(libc::pid_t::try_from(old).unwrap(), libc::SIGKILL) },
        0
    );
    let err = e
        .generate(Prompt::Flat(T1), &opts(), &|| false, &|| false, &mut |_| {})
        .unwrap_err();
    assert!(err.is_crashed(), "{err}");
    assert_eq!(spawns.load(Ordering::SeqCst), 2);
    assert_ne!(pid.load(Ordering::SeqCst), old, "a new process");
    assert_pid_reaped(old);
    assert_eq!(*notes.lock().unwrap(), ["engine plugin restarted"]);
    let (again, _) = run(&mut e, T1);
    assert_eq!(again, first);
    assert_eq!(spawns.load(Ordering::SeqCst), 2);
    assert_eq!(notes.lock().unwrap().len(), 1);
}
