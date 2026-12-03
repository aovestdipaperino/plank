//! `flint-plugin <model.gguf> [--ctx N] [--cpu]`: opens native-engine's
//! [`FlintEngine`] on `model.gguf` and serves it over the engine plugin
//! protocol on stdin/stdout. Stderr is the log.
//!
//! With no `--ctx` the engine sizes its window from the RAM, up to the
//! file's own (`nativeengine::default_ctx`), as a plank launch without `-c`
//! does. Without `--cpu` the device is chosen as plank chooses it (Metal on
//! macOS, else the CPU).

use std::path::PathBuf;
use std::process::ExitCode;

use engine_api::Backend;
use engine_api::engine::Engine as _;
use engine_host::HostInfo;
use native_engine::flintengine::FlintEngine;
use trace_stream::syntax::ToolSyntax;

const USAGE: &str = "usage: flint-plugin <model.gguf> [--ctx N] [--cpu]";

/// What the command line asks for.
#[derive(Debug, PartialEq, Eq)]
struct Args {
    model: PathBuf,
    /// `0` lets the engine size the window.
    ctx: i32,
    backend: Option<Backend>,
}

fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut model = None;
    let mut ctx = 0;
    let mut backend = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--cpu" => backend = Some(Backend::Cpu),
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
        backend,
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
        assert!(parse(&["m.gguf", "--metal"]).is_err());
        assert!(parse(&["a.gguf", "b.gguf"]).is_err());
    }
}
