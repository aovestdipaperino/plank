//! `flint-plugin <model.gguf> [--ctx N] [--cpu|--metal|--cuda] [--chat [--temp F]
//! [--max-tokens N]]`: opens native-engine's [`FlintEngine`] on `model.gguf`
//! and serves it over the engine plugin protocol on stdin/stdout. Stderr is
//! the log.
//!
//! With `--chat` the binary does not speak the protocol: it is a bare chat
//! harness with no system prompt (`engine_host::chat`), one line of stdin per
//! user turn, the reply streamed to stdout, a stats line per turn on stderr,
//! and a `> ` prompt on stderr when stdin is a terminal. Ctrl-C stops the
//! current reply; a second one exits. `--temp` and `--max-tokens` set the
//! sampling temperature and the per-reply token budget, and only exist in
//! this mode.
//!
//! With no `--ctx` the engine sizes its window from the RAM, up to the
//! file's own (`nativeengine::default_ctx`), as a plank launch without `-c`
//! does. Without a backend flag the device is chosen as plank chooses it
//! (Metal on macOS, else the CPU). The three flags are mutually exclusive,
//! and one this build cannot run exits with status 2 before the model is
//! opened, rather than silently falling back to the CPU.

use std::path::PathBuf;
use std::process::ExitCode;

use engine_api::Backend;
use engine_api::engine::{Engine as _, GenerationOptions};
use engine_host::HostInfo;
use engine_host::chat::{ChatSettings, Flat};
use native_engine::flintengine::FlintEngine;
use trace_stream::syntax::ToolSyntax;

const USAGE: &str = "usage: flint-plugin <model.gguf> [--ctx N] [--cpu|--metal|--cuda] \
[--chat [--temp F] [--max-tokens N]]";

/// What the command line asks for.
#[derive(Debug, PartialEq)]
struct Args {
    model: PathBuf,
    /// `0` lets the engine size the window.
    ctx: i32,
    backend: Option<Backend>,
    /// Run the bare chat harness instead of serving the protocol.
    chat: bool,
    /// `--temp`, chat only.
    temp: Option<f32>,
    /// `--max-tokens`, chat only.
    max_tokens: Option<i32>,
}

/// The flag that selects `backend`.
fn flag_of(backend: Backend) -> &'static str {
    match backend {
        Backend::Cpu => "--cpu",
        Backend::Metal => "--metal",
        Backend::Cuda => "--cuda",
    }
}

/// Records the backend flag `flag`, refusing a second one.
fn set_backend(
    slot: &mut Option<(&'static str, Backend)>,
    flag: &'static str,
    backend: Backend,
) -> Result<(), String> {
    if let Some((first, _)) = slot {
        return Err(format!("{first} and {flag} are mutually exclusive"));
    }
    *slot = Some((flag, backend));
    Ok(())
}

/// Whether this build can run `backend`.
fn backend_available(backend: Backend) -> bool {
    match backend {
        Backend::Cpu => true,
        Backend::Metal => cfg!(target_os = "macos"),
        Backend::Cuda => cfg!(feature = "cuda"),
    }
}

fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut model = None;
    let mut ctx = 0;
    let mut backend = None;
    let mut chat = false;
    let mut temp = None;
    let mut max_tokens = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--cpu" => set_backend(&mut backend, "--cpu", Backend::Cpu)?,
            "--metal" => set_backend(&mut backend, "--metal", Backend::Metal)?,
            "--cuda" => set_backend(&mut backend, "--cuda", Backend::Cuda)?,
            "--chat" => chat = true,
            "--temp" => {
                let v = it.next().ok_or("--temp needs a value")?;
                temp = Some(
                    v.parse::<f32>()
                        .ok()
                        .filter(|t| t.is_finite() && *t >= 0.0)
                        .ok_or_else(|| format!("--temp: not a temperature: {v}"))?,
                );
            }
            "--max-tokens" => {
                let v = it.next().ok_or("--max-tokens needs a value")?;
                max_tokens = Some(
                    v.parse::<i32>()
                        .ok()
                        .filter(|&n| n > 0)
                        .ok_or_else(|| format!("--max-tokens: not a positive count: {v}"))?,
                );
            }
            "--ctx" => {
                let v = it.next().ok_or("--ctx needs a value")?;
                ctx = v
                    .parse::<i32>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("--ctx: not a positive token count: {v}"))?;
            }
            other if other.starts_with('-') => return Err(format!("unknown option {other}")),
            other if model.is_none() => model = Some(PathBuf::from(other)),
            other => return Err(format!("unexpected argument {other}")),
        }
    }
    if !chat && (temp.is_some() || max_tokens.is_some()) {
        return Err("--temp and --max-tokens need --chat".to_owned());
    }
    Ok(Args {
        model: model.ok_or("no model given")?,
        ctx,
        backend: backend.map(|(_, b)| b),
        chat,
        temp,
        max_tokens,
    })
}

/// The bare chat harness: stdin lines in, replies on stdout, stats on stderr.
fn run_chat(engine: &mut FlintEngine, args: &Args) -> ExitCode {
    use std::io::IsTerminal as _;
    let mut options = GenerationOptions::default();
    if let Some(t) = args.temp {
        options.temperature = t;
    }
    if let Some(n) = args.max_tokens {
        options.n_predict = n;
    }
    let stdin = std::io::stdin();
    let settings = ChatSettings {
        options,
        interrupt: engine_host::chat::install_ctrl_c(),
        prompt: stdin.is_terminal().then_some("> "),
    };
    match engine_host::chat::chat(
        engine,
        &Flat,
        stdin.lock(),
        std::io::stdout().lock(),
        std::io::stderr().lock(),
        &settings,
    ) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("flint-plugin: chat: {e}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let cli: Vec<String> = std::env::args().skip(1).collect();
    let args = match parse_args(&cli) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("flint-plugin: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    if let Some(b) = args.backend.filter(|&b| !backend_available(b)) {
        eprintln!(
            "flint-plugin: {} is not available in this build",
            flag_of(b)
        );
        return ExitCode::from(2);
    }
    // Before anything can print: from here on stray stdout goes to stderr and
    // only the returned writer reaches the protocol stream. Chat mode owns
    // stdout itself, so it never takes it.
    let out = (!args.chat).then(engine_host::take_protocol_stdout);
    eprintln!("flint-plugin: loading model {}...", args.model.display());
    let mut engine = match FlintEngine::open(&args.model, args.ctx, args.backend) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("flint-plugin: {e}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!(
        "flint-plugin: model ready: {} ({}, {} tokens of context)",
        engine.model_name(),
        engine.device_name(),
        engine.ctx_size()
    );
    let Some(out) = out else {
        return run_chat(&mut engine, &args);
    };
    let info = HostInfo {
        plugin: "flint".to_owned(),
        version: env!("CARGO_PKG_VERSION").to_owned(),
        syntax_id: ToolSyntax::Flint.id().to_owned(),
    };
    // `serve` returns `Ok` on Shutdown and on EOF: a client hang-up is a
    // normal end.
    match engine_host::serve(&mut engine, &info, std::io::stdin(), out) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("flint-plugin: engine host: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Args, String> {
        parse_args(&args.iter().map(|&s| s.to_owned()).collect::<Vec<_>>())
    }

    #[test]
    fn defaults_let_the_engine_size_the_window_and_pick_the_device() {
        assert_eq!(
            parse(&["m.gguf"]),
            Ok(Args {
                model: PathBuf::from("m.gguf"),
                ctx: 0,
                backend: None,
                chat: false,
                temp: None,
                max_tokens: None
            })
        );
    }

    #[test]
    fn ctx_and_cpu_are_honoured_in_any_order() {
        let want = Ok(Args {
            model: PathBuf::from("m.gguf"),
            ctx: 4096,
            backend: Some(Backend::Cpu),
            chat: false,
            temp: None,
            max_tokens: None,
        });
        assert_eq!(parse(&["m.gguf", "--ctx", "4096", "--cpu"]), want);
        assert_eq!(parse(&["--cpu", "--ctx", "4096", "m.gguf"]), want);
    }

    #[test]
    fn bad_command_lines_are_refused() {
        assert!(parse(&[]).is_err());
        assert!(parse(&["m.gguf", "--ctx"]).is_err());
        assert!(parse(&["m.gguf", "--ctx", "0"]).is_err());
        assert!(parse(&["m.gguf", "--ctx", "x"]).is_err());
        assert!(parse(&["m.gguf", "--bogus"]).is_err());
        assert!(parse(&["a.gguf", "b.gguf"]).is_err());
    }

    #[test]
    fn metal_and_cuda_flags_pick_their_backends() {
        assert_eq!(
            parse(&["m.gguf", "--metal"]).unwrap().backend,
            Some(Backend::Metal)
        );
        assert_eq!(
            parse(&["--cuda", "m.gguf"]).unwrap().backend,
            Some(Backend::Cuda)
        );
    }

    #[test]
    fn two_backend_flags_are_mutually_exclusive() {
        assert_eq!(
            parse(&["m.gguf", "--cpu", "--metal"]),
            Err("--cpu and --metal are mutually exclusive".to_owned())
        );
        assert_eq!(
            parse(&["m.gguf", "--metal", "--cuda"]),
            Err("--metal and --cuda are mutually exclusive".to_owned())
        );
        assert!(parse(&["m.gguf", "--cpu", "--cpu"]).is_err());
    }

    #[test]
    fn chat_is_accepted_with_the_other_flags_and_off_by_default() {
        assert!(!parse(&["m.gguf", "--cpu", "--ctx", "512"]).unwrap().chat);
        let a = parse(&["--chat", "m.gguf", "--ctx", "512", "--metal"]).unwrap();
        assert!(a.chat);
        assert_eq!((a.ctx, a.backend), (512, Some(Backend::Metal)));
        assert_eq!((a.temp, a.max_tokens), (None, None));
    }

    #[test]
    fn temp_and_max_tokens_are_chat_only_and_validated() {
        let a = parse(&["m.gguf", "--chat", "--temp", "0", "--max-tokens", "64"]).unwrap();
        assert_eq!((a.temp, a.max_tokens), (Some(0.0), Some(64)));
        assert!(parse(&["m.gguf", "--temp", "0.5"]).is_err());
        assert!(parse(&["m.gguf", "--max-tokens", "8"]).is_err());
        assert!(parse(&["m.gguf", "--chat", "--temp", "-1"]).is_err());
        assert!(parse(&["m.gguf", "--chat", "--temp", "x"]).is_err());
        assert!(parse(&["m.gguf", "--chat", "--max-tokens", "0"]).is_err());
        assert!(parse(&["m.gguf", "--chat", "--temp"]).is_err());
    }

    #[test]
    fn availability_follows_the_build() {
        assert!(backend_available(Backend::Cpu));
        assert_eq!(backend_available(Backend::Metal), cfg!(target_os = "macos"));
        assert_eq!(backend_available(Backend::Cuda), cfg!(feature = "cuda"));
    }
}
