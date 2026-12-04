//! A bare chat loop over any [`Engine`]: the quick test harness behind an
//! engine binary's `--chat`.
//!
//! There is no system prompt and no agent. [`chat`] reads one line per user
//! turn, grows a flat transcript that begins with the first user turn, asks
//! the engine to continue it, streams the reply to `out`, and appends the
//! reply so the next turn extends the same token prefix (the engine reuses
//! its KV for everything already there). One stats line per turn goes to
//! `err`, so `out` stays clean for piping.
//!
//! The transcript shape is a [`TurnFormat`]. [`Flat`], the default, is the
//! shape the native families parse (`[user]` and `[assistant]` header
//! lines); the engine appends the assistant opening itself when a transcript
//! ends on a user turn, so none is written here before generating.

use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};

use engine_api::engine::{Engine, EngineEvent, GenerationOptions, GenerationStats, Prompt};

/// How one turn is written into the flat transcript.
pub trait TurnFormat {
    /// A short name for diagnostics.
    fn name(&self) -> &str;
    /// The transcript text of a user turn.
    fn user(&self, text: &str) -> String;
    /// The transcript text of a finished assistant reply.
    fn assistant(&self, text: &str) -> String;
}

/// The native families' flat transcript: `[user]\n{text}\n` and
/// `[assistant]\n{reply}\n`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Flat;

impl TurnFormat for Flat {
    fn name(&self) -> &'static str {
        "flat"
    }
    fn user(&self, text: &str) -> String {
        format!("[user]\n{text}\n")
    }
    fn assistant(&self, text: &str) -> String {
        format!("[assistant]\n{text}\n")
    }
}

/// What [`chat`] needs besides the engine and the streams.
#[derive(Debug)]
pub struct ChatSettings<'a> {
    /// Sampling and budget for every turn.
    pub options: GenerationOptions,
    /// Set by the caller (a Ctrl-C handler) to stop the current generation.
    /// [`chat`] clears it when a generation starts and again when it ends.
    pub interrupt: &'a AtomicBool,
    /// Written to `err` before each read (a terminal prompt), when set.
    pub prompt: Option<&'a str>,
}

/// Runs the loop until `input` ends or a `/quit` line.
///
/// A blank line is skipped. An interrupted generation keeps what it
/// produced as the reply and returns to the prompt; an engine error is
/// reported on `err`, the turn is dropped, and the loop goes on.
///
/// # Errors
/// Returns the I/O error of reading `input` or writing `out` or `err`.
pub fn chat(
    engine: &mut dyn Engine,
    format: &dyn TurnFormat,
    mut input: impl BufRead,
    mut out: impl Write,
    mut err: impl Write,
    settings: &ChatSettings<'_>,
) -> io::Result<()> {
    let mut transcript = String::new();
    let mut line = String::new();
    loop {
        if let Some(p) = settings.prompt {
            err.write_all(p.as_bytes())?;
            err.flush()?;
        }
        line.clear();
        if input.read_line(&mut line)? == 0 {
            return Ok(());
        }
        let text = line.trim();
        if text == "/quit" {
            return Ok(());
        }
        if text.is_empty() {
            continue;
        }
        let before = transcript.len();
        transcript.push_str(&format.user(text));
        match turn(engine, &transcript, &mut out, settings) {
            Ok((reply, stats, prefilled)) => {
                let reply = reply.trim_end();
                if !reply.is_empty() {
                    transcript.push_str(&format.assistant(reply));
                }
                writeln!(err, "{}", stats_line(&stats, prefilled))?;
            }
            Err(TurnError::Engine(e)) => {
                transcript.truncate(before);
                writeln!(err, "error: {e}")?;
            }
            Err(TurnError::Io(e)) => return Err(e),
        }
        err.flush()?;
    }
}

enum TurnError {
    Engine(engine_api::engine::EngineError),
    Io(io::Error),
}

/// One generation over `transcript`: the reply, its stats and the tokens
/// the engine reported prefilling.
fn turn(
    engine: &mut dyn Engine,
    transcript: &str,
    out: &mut impl Write,
    settings: &ChatSettings<'_>,
) -> Result<(String, GenerationStats, i32), TurnError> {
    settings.interrupt.store(false, Ordering::SeqCst);
    let interrupt = || settings.interrupt.load(Ordering::SeqCst);
    let mut reply = String::new();
    let mut prefilled = 0;
    let mut io_err = None;
    let result = engine.generate(
        Prompt::Flat(transcript),
        &settings.options,
        &interrupt,
        &|| false,
        &mut |ev| match ev {
            EngineEvent::Text(t) => {
                if io_err.is_none()
                    && let Err(e) = out.write_all(t.as_bytes()).and_then(|()| out.flush())
                {
                    io_err = Some(e);
                }
                reply.push_str(&t);
            }
            EngineEvent::Prefill(p) => prefilled = p.total,
            EngineEvent::Notice(_) | EngineEvent::Spec(_) => {}
        },
    );
    settings.interrupt.store(false, Ordering::SeqCst);
    if let Some(e) = io_err {
        return Err(TurnError::Io(e));
    }
    let stats = result.map_err(TurnError::Engine)?;
    if !reply.ends_with('\n') {
        out.write_all(b"\n")
            .and_then(|()| out.flush())
            .map_err(TurnError::Io)?;
    }
    Ok((reply, stats, prefilled))
}

/// The one-line summary written to `err` after a turn.
fn stats_line(stats: &GenerationStats, prefilled: i32) -> String {
    use std::fmt::Write as _;
    let mut s = format!("[{} tokens", stats.generated);
    if stats.tps > 0.0 {
        let _ = write!(s, ", {:.1} tok/s", stats.tps);
    }
    let _ = write!(s, ", prefilled {prefilled}, ctx {}", stats.ctx_used);
    if stats.interrupted {
        s.push_str(", interrupted");
    }
    s.push(']');
    s
}

/// The flag [`install_ctrl_c`] sets.
static CTRL_C: AtomicBool = AtomicBool::new(false);

/// Installs a Ctrl-C handler and returns the flag it sets. The first
/// Ctrl-C raises the flag (which [`chat`] reads as "stop this generation");
/// a second one before [`chat`] has cleared it exits with status 130.
///
/// A no-op that returns the (never set) flag off Unix.
#[must_use]
pub fn install_ctrl_c() -> &'static AtomicBool {
    #[cfg(unix)]
    {
        extern "C" fn on_sigint(_: libc::c_int) {
            if CTRL_C.swap(true, Ordering::SeqCst) {
                // SAFETY: `_exit` is async-signal-safe.
                unsafe { libc::_exit(130) };
            }
        }
        // SAFETY: the handler only touches an atomic and calls `_exit`, both
        // async-signal-safe; the sigaction struct is zeroed then filled.
        unsafe {
            let mut act: libc::sigaction = std::mem::zeroed();
            act.sa_sigaction = on_sigint as extern "C" fn(libc::c_int) as usize;
            libc::sigemptyset(&raw mut act.sa_mask);
            libc::sigaction(libc::SIGINT, &raw const act, std::ptr::null_mut());
        }
    }
    &CTRL_C
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_api::engine::EngineError;
    use std::io::Cursor;

    /// Replies from a script, one entry per `generate`, and records the
    /// flat prompt of each.
    #[derive(Debug)]
    struct Scripted {
        replies: Vec<Result<&'static [&'static str], &'static str>>,
        prompts: Vec<String>,
        /// Raise this flag mid-reply (and stop on it) in the given turn.
        interrupt_turn: Option<usize>,
    }

    impl Scripted {
        fn new(replies: Vec<Result<&'static [&'static str], &'static str>>) -> Self {
            Self {
                replies,
                prompts: Vec::new(),
                interrupt_turn: None,
            }
        }
    }

    impl Engine for Scripted {
        fn generate(
            &mut self,
            prompt: Prompt<'_>,
            _o: &GenerationOptions,
            interrupt: &dyn Fn() -> bool,
            _g: &dyn Fn() -> bool,
            on_event: &mut dyn FnMut(EngineEvent),
        ) -> Result<GenerationStats, EngineError> {
            let turn = self.prompts.len();
            self.prompts.push(prompt.flat().to_owned());
            let pieces = self.replies.remove(0).map_err(EngineError::new)?;
            on_event(EngineEvent::Prefill(engine_api::engine::PrefillProgress {
                done: 7,
                total: 7,
                tps: 100.0,
            }));
            let mut generated = 0;
            for p in pieces {
                if self.interrupt_turn == Some(turn) && generated == 1 {
                    // The caller's flag is what `interrupt` reads.
                    assert!(interrupt(), "the flag reaches the engine");
                    return Ok(GenerationStats {
                        generated,
                        interrupted: true,
                        ..GenerationStats::default()
                    });
                }
                on_event(EngineEvent::Text((*p).to_owned()));
                generated += 1;
            }
            Ok(GenerationStats {
                generated,
                tps: 12.5,
                ctx_used: 40,
                ..GenerationStats::default()
            })
        }
        fn ctx_size(&self) -> i32 {
            4096
        }
    }

    struct Raise<'a>(&'a AtomicBool, Vec<u8>, bool);
    impl Write for Raise<'_> {
        fn write(&mut self, b: &[u8]) -> io::Result<usize> {
            if !self.2 {
                self.2 = true;
                self.0.store(true, Ordering::SeqCst);
            }
            self.1.extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    struct Run {
        out: String,
        err: String,
        prompts: Vec<String>,
    }

    fn run(engine: &mut Scripted, input: &str, flag: &AtomicBool) -> Run {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let settings = ChatSettings {
            options: GenerationOptions::default(),
            interrupt: flag,
            prompt: None,
        };
        chat(
            engine,
            &Flat,
            Cursor::new(input.to_owned()),
            &mut out,
            &mut err,
            &settings,
        )
        .unwrap();
        Run {
            out: String::from_utf8(out).unwrap(),
            err: String::from_utf8(err).unwrap(),
            prompts: engine.prompts.clone(),
        }
    }

    #[test]
    fn two_turns_stream_text_and_extend_one_prefix_with_no_system() {
        let mut e = Scripted::new(vec![Ok(&["Hel", "lo"]), Ok(&["Fine"])]);
        let r = run(&mut e, "hi\n\nhow are you\n", &AtomicBool::new(false));
        assert_eq!(r.out, "Hello\nFine\n");
        let turn1 = "[user]\nhi\n";
        assert_eq!(r.prompts[0], turn1);
        assert_eq!(
            r.prompts[1],
            format!("{turn1}[assistant]\nHello\n[user]\nhow are you\n")
        );
        assert!(r.prompts.iter().all(|p| !p.contains("[system]")));
    }

    #[test]
    fn quit_and_eof_stop_cleanly() {
        let mut e = Scripted::new(vec![Ok(&["a"]), Ok(&["b"])]);
        let r = run(&mut e, "one\n/quit\ntwo\n", &AtomicBool::new(false));
        assert_eq!(r.prompts.len(), 1);
        assert_eq!(r.out, "a\n");
        let mut e = Scripted::new(vec![Ok(&["a"])]);
        let r = run(&mut e, "one", &AtomicBool::new(false));
        assert_eq!(r.prompts, ["[user]\none\n"]);
    }

    #[test]
    fn an_interrupted_generation_returns_to_the_prompt() {
        let flag = AtomicBool::new(false);
        let mut e = Scripted::new(vec![Ok(&["par", "tial", "more"]), Ok(&["next"])]);
        e.interrupt_turn = Some(0);
        // The engine sees the flag because the caller raised it: simulate
        // the handler by raising it from the first text piece's sink.
        let flag_ref = &flag;
        let mut out = Raise(flag_ref, Vec::new(), false);
        let mut err = Vec::new();
        let settings = ChatSettings {
            options: GenerationOptions::default(),
            interrupt: &flag,
            prompt: None,
        };
        chat(
            &mut e,
            &Flat,
            Cursor::new("first\nsecond\n"),
            &mut out,
            &mut err,
            &settings,
        )
        .unwrap();
        // Both turns ran: the loop did not end on the interrupt.
        assert_eq!(e.prompts.len(), 2);
        // What was streamed before the stop is the reply the next turn sees.
        assert_eq!(
            e.prompts[1],
            "[user]\nfirst\n[assistant]\npar\n[user]\nsecond\n"
        );
        let err = String::from_utf8(err).unwrap();
        assert!(err.contains("interrupted"), "{err}");
        assert!(!flag.load(Ordering::SeqCst), "cleared after the turn");
    }

    #[test]
    fn stats_go_to_err_and_never_to_out() {
        let mut e = Scripted::new(vec![Ok(&["x"])]);
        let r = run(&mut e, "q\n", &AtomicBool::new(false));
        assert_eq!(r.out, "x\n");
        assert_eq!(r.err, "[1 tokens, 12.5 tok/s, prefilled 7, ctx 40]\n");
    }

    #[test]
    fn an_engine_error_drops_the_turn_and_the_loop_goes_on() {
        let mut e = Scripted::new(vec![Err("boom"), Ok(&["ok"])]);
        let r = run(&mut e, "one\ntwo\n", &AtomicBool::new(false));
        assert!(r.err.contains("error: boom"));
        assert_eq!(r.prompts[1], "[user]\ntwo\n");
        assert_eq!(r.out, "ok\n");
    }

    #[test]
    fn the_prompt_marker_goes_to_err() {
        let mut e = Scripted::new(vec![Ok(&["x"])]);
        let flag = AtomicBool::new(false);
        let mut out = Vec::new();
        let mut err = Vec::new();
        let settings = ChatSettings {
            options: GenerationOptions::default(),
            interrupt: &flag,
            prompt: Some("> "),
        };
        chat(
            &mut e,
            &Flat,
            Cursor::new("q\n"),
            &mut out,
            &mut err,
            &settings,
        )
        .unwrap();
        assert_eq!(out, b"x\n");
        assert!(String::from_utf8(err).unwrap().starts_with("> [1 tokens"));
    }
}
