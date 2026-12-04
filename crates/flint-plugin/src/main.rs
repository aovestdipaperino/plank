//! `flint-plugin <model.gguf> [--ctx N] [--cpu|--metal|--cuda]`: opens native-engine's
//! [`FlintEngine`] on `model.gguf` and serves it over the engine plugin
//! protocol on stdin/stdout. Stderr is the log.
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
use engine_api::engine::Engine as _;
use engine_host::HostInfo;
use native_engine::flintengine::FlintEngine;
use trace_stream::syntax::ToolSyntax;

const USAGE: &str = "usage: flint-plugin <model.gguf> [--ctx N] [--cpu|--metal|--cuda]";

/// What the command line asks for.
#[derive(Debug, PartialEq, Eq)]
struct Args {
    model: PathBuf,
    /// `0` lets the engine size the window.
    ctx: i32,
    backend: Option<Backend>,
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
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--cpu" => set_backend(&mut backend, "--cpu", Backend::Cpu)?,
            "--metal" => set_backend(&mut backend, "--metal", Backend::Metal)?,
            "--cuda" => set_backend(&mut backend, "--cuda", Backend::Cuda)?,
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
    Ok(Args {
        model: model.ok_or("no model given")?,
        ctx,
        backend: backend.map(|(_, b)| b),
    })
}

fn main() -> ExitCode {
    // First, before anything can print: from here on stray stdout goes to
    // stderr and only the returned writer reaches the protocol stream.
    let out = engine_host::take_protocol_stdout();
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
                backend: None
            })
        );
    }

    #[test]
    fn ctx_and_cpu_are_honoured_in_any_order() {
        let want = Ok(Args {
            model: PathBuf::from("m.gguf"),
            ctx: 4096,
            backend: Some(Backend::Cpu),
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
    fn availability_follows_the_build() {
        assert!(backend_available(Backend::Cpu));
        assert_eq!(backend_available(Backend::Metal), cfg!(target_os = "macos"));
        assert_eq!(backend_available(Backend::Cuda), cfg!(feature = "cuda"));
    }
}
