// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! `ds4-plugin <model.gguf> [--ctx N] [--threads N] [--power P] [--mtp PATH]
//! [--vision PATH] [--tuning-json JSON] [--chat [--max-tokens N] [--temp F]]`:
//! opens `ds4-engine`'s `Ds4Engine` (the ds4 C engine: `DeepSeek` V4/V4.1 Flash
//! or Qwen) on `model.gguf` and serves it over the engine plugin protocol on
//! stdin/stdout. Stderr is the log, the C engine's included.
//!
//! The open is plank's own (`make_local_engine` in the root): the same backend
//! and context rules, the same companion rules short of downloading anything,
//! the same model-lock probe (exit status 3 when another process holds it),
//! and the same single retry without a `DSpark` companion plank chose itself,
//! which here means one that came in through `--tuning-json` rather than
//! `--mtp`. The core's RAM refusal is not repeated: the core keeps it.
//! `--tuning-json` carries a whole `EngineTuning` for every knob without a flag
//! of its own; `--mtp` and `--vision` override its fields.
//!
//! With `--chat` the binary does not speak the protocol: it is the bare chat
//! harness `flint-plugin --chat` is (`engine_host::chat`), with no system
//! prompt. `--temp` and `--max-tokens` only exist in that mode.
//!
//! Metal on macOS only. Built without the C engine (`PLANK_NO_DS4=1`, no
//! `refs/ds4`, another platform) the binary says so and exits with status 2
//! before reading anything.

use std::process::ExitCode;

#[cfg(any(ds4_engine, test))]
mod cli;

#[cfg(not(ds4_engine))]
fn main() -> ExitCode {
    eprintln!("ds4-plugin: built without the ds4 engine");
    ExitCode::from(2)
}

#[cfg(ds4_engine)]
fn main() -> ExitCode {
    let cli_args: Vec<String> = std::env::args().skip(1).collect();
    let args = match cli::parse_args(&cli_args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("ds4-plugin: {e}\n{}", cli::USAGE);
            return ExitCode::from(2);
        }
    };
    match engine::run(args) {
        Ok(code) => code,
        Err((code, msg)) => {
            eprintln!("ds4-plugin: {msg}");
            code
        }
    }
}

/// The open, the serve and the chat: everything that needs the C engine.
#[cfg(ds4_engine)]
mod engine {
    use std::process::ExitCode;

    use ds4_engine::ds4engine::Ds4Engine;
    use engine_api::engine::{Engine as _, GenerationOptions};
    use engine_api::tuning::EngineTuning;
    use engine_host::HostInfo;
    use engine_host::chat::{ChatSettings, Flat};
    use local_inference_engine::ffi::Ds4Backend;

    use crate::cli::{self, Args};

    /// A failure: the exit status and the message for stderr.
    type Failure = (ExitCode, String);

    fn usage_error(msg: String) -> Failure {
        (ExitCode::from(2), msg)
    }

    fn failure(msg: String) -> Failure {
        (ExitCode::FAILURE, msg)
    }

    pub(crate) fn run(mut args: Args) -> Result<ExitCode, Failure> {
        let backend =
            cli::ds4_backend(&args.tuning, cfg!(target_os = "macos")).map_err(usage_error)?;
        // Only one process can hold the model; fail fast with a clear message
        // instead of deep inside the engine. Probed, not kept: the engine
        // takes the lock itself at open.
        cli::probe_model_lock(&cli::lock_path(std::env::var_os("DS4_LOCK_FILE")))
            .map_err(|e| (ExitCode::from(3), e))?;
        let family = engine_api::gguf::family_of(&args.model);
        let (ctx_size, ctx_note) = cli::ctx_size(args.ctx, |d| {
            engine_api::gguf::default_ctx_size(&args.model, d)
        });
        if let Some(note) = ctx_note {
            eprintln!("ds4-plugin: {note}");
        }
        let supports_vision = engine_api::gguf::supports_vision(&args.model);
        for note in
            cli::prepare_tuning(family, supports_vision, &mut args.tuning).map_err(usage_error)?
        {
            eprintln!("{note}");
        }
        // The C `exit`s on a file it cannot open; refuse it here instead.
        let mut files = vec![("model", args.model.as_path())];
        if let Some(p) = &args.tuning.mtp_path {
            files.push(("DSpark draft model", p.as_path()));
        }
        if let Some(p) = &args.tuning.vision_path {
            files.push(("vision encoder", p.as_path()));
        }
        cli::check_model_files(files).map_err(failure)?;
        // Before anything can print: from here on stray stdout (the C's
        // included) goes to stderr and only the returned writer reaches the
        // protocol stream. Chat mode owns stdout itself, so it never takes it.
        let out = (!args.chat).then(engine_host::take_protocol_stdout);
        eprintln!("ds4-plugin: loading model {}...", args.model.display());
        let mut engine = open(&args, backend, ctx_size).map_err(failure)?;
        let name = engine.model_name();
        eprintln!(
            "ds4-plugin: model ready: {name} ({}, {} tokens of context)",
            backend.label(),
            engine.ctx_size()
        );
        let Some(out) = out else {
            return Ok(run_chat(&mut engine, &args));
        };
        let info = HostInfo {
            plugin: "ds4".to_owned(),
            version: env!("CARGO_PKG_VERSION").to_owned(),
            syntax_id: cli::syntax_id(&name).to_owned(),
        };
        // `serve` returns `Ok` on Shutdown and on EOF: a client hang-up is a
        // normal end.
        engine_host::serve(&mut engine, &info, std::io::stdin(), out)
            .map(|()| ExitCode::SUCCESS)
            .map_err(|e| failure(format!("engine host: {e}")))
    }

    /// `Ds4Engine::open`, retried once without a `DSpark` companion the caller
    /// did not name (`EngineTuning::without_auto_companion`), as plank's
    /// `make_local_engine` does: the C refuses a checkpoint outright when the
    /// draft model does not match it.
    fn open(args: &Args, backend: Ds4Backend, ctx_size: i32) -> Result<Ds4Engine, String> {
        let open_with = |tuning: &EngineTuning| {
            Ds4Engine::open(
                &args.model,
                backend,
                ctx_size,
                args.threads,
                args.power,
                tuning,
            )
        };
        let first = match open_with(&args.tuning) {
            Ok(engine) => return Ok(engine),
            Err(e) => e.to_string(),
        };
        let Some(solo) = args.tuning.without_auto_companion() else {
            return Err(first);
        };
        eprintln!(
            "note: speculative decoding disabled (the DSpark draft model is not compatible with this checkpoint)"
        );
        open_with(&solo).map_err(|second| {
            format!(
                "{first}\n(retried without the DSpark draft model, which also failed: {second})"
            )
        })
    }

    /// The bare chat harness: stdin lines in, replies on stdout, stats on
    /// stderr. The transcript is `Flat`'s `[user]`/`[assistant]` text, the
    /// role-tagged shape `Ds4Session` parses (`ds4tokens::parse_sections`).
    fn run_chat(engine: &mut Ds4Engine, args: &Args) -> ExitCode {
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
                eprintln!("ds4-plugin: chat: {e}");
                ExitCode::FAILURE
            }
        }
    }
}
