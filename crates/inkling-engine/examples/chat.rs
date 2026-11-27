//! A small interactive chat with an Inkling-2-Mini GGUF on Metal, printing
//! prefill and decode speed after every reply. See LAYOUTS.md, "Chat
//! example".
//! `cargo run --release -p inkling-engine --features candle --example chat -- <model.gguf> [options]`

#[cfg(all(feature = "candle", target_os = "macos"))]
mod app {
    use std::io::{BufRead, IsTerminal, Write};
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    use flint_engine::Sampler;
    use flint_engine::file::GgufFile;
    use inkling_engine::chat::{ChatIds, Effort, Kind, Piece, ReplyReader, Utf8Buf, render_turn};
    use inkling_engine::metalbackend::MetalBackend;
    use inkling_engine::tokenizer::InklingTokenizer;
    use inkling_engine::{InklingModel, Session};

    const USAGE: &str = "\
usage: chat <model.gguf> [options]

Chat with an Inkling-2-Mini GGUF (mainline Q8_0 or Unsloth UD-Q8_K_XL) on
the first Metal device. Type a prompt and press Enter; /reset starts a new
conversation, /quit (or end of input) leaves and prints a session summary.

options:
  --ctx N        context positions (default 8192). The K/V cache is
                 allocated up front at 393,216 bytes per position (3.2 GB
                 for 8192, 12.9 GB for 32768), plus about 3.8 MB of conv
                 checkpoints per 64 positions on the host and the dense
                 weights the prefill uploads (about 0.7 GB mainline, 1.3 GB
                 Unsloth). A context the device cannot hold is refused.
  --max-new N    stop a reply after N generated tokens (default 1024)
  --effort E     thinking effort the chat template announces: none,
                 minimal, low, medium, high, xhigh, max (default none,
                 level 0; the template's own default is high, 0.9). The
                 model writes a reasoning block at every level, a longer
                 one at higher levels
  --hide-thinking  do not print reasoning blocks
  --system TEXT  a system message ahead of the first turn
  --temp T       sampling temperature (default 0: greedy)
  --top-k K      keep the K most likely tokens when sampling (default 0: all)
  --top-p P      nucleus filter when sampling (default 1)
  --seed S       sampler seed (default 0)
  --bench        no chat: run one fixed prompt, print the reply and the
                 figures, and exit (works piped)
  --prompt TEXT  the prompt --bench runs instead of the built-in one";

    const BENCH_PROMPT: &str =
        "Explain in three short paragraphs why the sky is blue during the day and red at sunset.";

    struct Opts {
        path: PathBuf,
        ctx: usize,
        max_new: usize,
        effort: Effort,
        hide_thinking: bool,
        system: Option<String>,
        temp: f32,
        top_k: usize,
        top_p: f32,
        seed: u64,
        bench: bool,
        prompt: Option<String>,
    }

    fn num<T: std::str::FromStr>(flag: &str, v: Option<String>) -> Result<T, String> {
        let v = v.ok_or_else(|| format!("{flag} needs a value"))?;
        v.parse()
            .map_err(|_| format!("{flag}: `{v}` is not a valid number"))
    }

    fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Option<Opts>, String> {
        let mut args = args.into_iter();
        let mut path = None;
        let mut o = Opts {
            path: PathBuf::new(),
            ctx: 8192,
            max_new: 1024,
            effort: Effort::None,
            hide_thinking: false,
            system: None,
            temp: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
            bench: false,
            prompt: None,
        };
        while let Some(a) = args.next() {
            match a.as_str() {
                "-h" | "--help" => return Ok(None),
                "--ctx" => o.ctx = num(&a, args.next())?,
                "--max-new" => o.max_new = num(&a, args.next())?,
                "--temp" => o.temp = num(&a, args.next())?,
                "--top-k" => o.top_k = num(&a, args.next())?,
                "--top-p" => o.top_p = num(&a, args.next())?,
                "--seed" => o.seed = num(&a, args.next())?,
                "--effort" => {
                    let v = args.next().ok_or("--effort needs a value")?;
                    o.effort = Effort::parse(&v).ok_or_else(|| {
                        format!("--effort: `{v}` is not one of {}", Effort::NAMES.join(", "))
                    })?;
                }
                "--system" => o.system = Some(args.next().ok_or("--system needs a value")?),
                "--prompt" => o.prompt = Some(args.next().ok_or("--prompt needs a value")?),
                "--hide-thinking" => o.hide_thinking = true,
                "--bench" => o.bench = true,
                s if s.starts_with('-') => return Err(format!("unknown option {s}")),
                _ if path.is_none() => path = Some(PathBuf::from(a)),
                _ => return Err(format!("unexpected argument {a}")),
            }
        }
        o.path = path.ok_or("no model file given")?;
        if o.ctx == 0 || o.max_new == 0 {
            return Err("--ctx and --max-new must be positive".into());
        }
        if !(o.top_p > 0.0 && o.top_p <= 1.0) || o.temp.is_nan() {
            return Err("--top-p must be in (0, 1] and --temp a number".into());
        }
        Ok(Some(o))
    }

    #[expect(clippy::cast_precision_loss, reason = "token counts and byte sizes")]
    fn per_s(n: usize, s: f64) -> f64 {
        if s > 0.0 { n as f64 / s } else { 0.0 }
    }

    #[expect(clippy::cast_precision_loss, reason = "byte sizes")]
    fn gb(b: u64) -> f64 {
        b as f64 / 1e9
    }

    /// One reply's figures.
    #[derive(Default, Clone, Copy)]
    struct Figures {
        /// Tokens fed by the turn's prefill: the previous reply's closing
        /// tokens, the turn's template markers and the user's text.
        prefilled: usize,
        prefill_s: f64,
        /// Tokens sampled, the final end token included.
        generated: usize,
        /// `decode_step` calls (each sampled token but an end token is fed).
        steps: usize,
        decode_s: f64,
        /// From the turn's submission (before tokenizing) to the first
        /// generated token: tokenize + prefill + one sample.
        ttft_s: f64,
    }

    impl Figures {
        fn add(&mut self, o: &Self) {
            self.prefilled += o.prefilled;
            self.prefill_s += o.prefill_s;
            self.generated += o.generated;
            self.steps += o.steps;
            self.decode_s += o.decode_s;
            self.ttft_s += o.ttft_s;
        }
    }

    /// Prints a reply as it streams: answer text plain, reasoning dim on a
    /// terminal or between `[thinking]` markers when piped, control tokens
    /// never.
    struct Printer {
        tty: bool,
        hide_thinking: bool,
        cur: Option<Kind>,
        utf8: Utf8Buf,
    }

    impl Printer {
        fn show(&mut self, kind: Kind, bytes: &[u8]) {
            if kind == Kind::Control {
                return;
            }
            if self.cur != Some(kind) {
                self.end_block();
                if kind == Kind::Thinking && !self.hide_thinking {
                    print!("{}", if self.tty { "\x1b[2m" } else { "[thinking]" });
                }
                self.cur = Some(kind);
            }
            let text = self.utf8.push(bytes);
            if kind != Kind::Thinking || !self.hide_thinking {
                print!("{text}");
            }
            let _ = std::io::stdout().flush();
        }

        fn end_block(&mut self) {
            let rest = self.utf8.flush();
            let thinking = self.cur == Some(Kind::Thinking);
            if !(thinking && self.hide_thinking) {
                print!("{rest}");
            }
            if thinking && !self.hide_thinking {
                println!("{}", if self.tty { "\x1b[0m" } else { "[/thinking]" });
            }
            self.cur = None;
        }
    }

    struct Chat<'m> {
        model: &'m InklingModel,
        tok: InklingTokenizer,
        ids: ChatIds,
        opts: Opts,
        sess: Option<Session<MetalBackend<'m>>>,
        /// Tokens the next prefill starts with: the end of the last reply
        /// that was sampled or implied but not fed.
        pending: Vec<i32>,
        first: bool,
        sampler: Sampler,
        total: Figures,
        turns: usize,
    }

    fn id32(t: u32) -> Result<i32, String> {
        i32::try_from(t).map_err(|_| format!("token {t} does not fit i32"))
    }

    impl<'m> Chat<'m> {
        fn session(&mut self) -> Result<&mut Session<MetalBackend<'m>>, String> {
            if self.sess.is_none() {
                let mut s = self.model.session(self.opts.ctx).map_err(|e| e.0)?;
                warm_up(&mut s, self.ids.end_message, self.opts.ctx)?;
                self.sess = Some(s);
            }
            self.sess.as_mut().ok_or_else(|| "no session".to_string())
        }

        /// Drops the session (its K/V cache freed first) and starts over.
        fn reset(&mut self) -> Result<(), String> {
            self.sess = None;
            self.pending.clear();
            self.first = true;
            self.session().map(|_| ())
        }

        /// After an engine error: a broken session is replaced, since it
        /// refuses every later call.
        fn recover(&mut self, e: &str) -> String {
            if self.sess.as_ref().and_then(|s| s.broken()).is_some() {
                match self.reset() {
                    Ok(()) => format!("{e} (the session was broken; started a new conversation)"),
                    Err(r) => format!("{e} (the session was broken and a new one failed: {r})"),
                }
            } else {
                e.to_string()
            }
        }

        fn encode_turn(&self, user: &str) -> Result<Vec<i32>, String> {
            let mut out = self.pending.clone();
            let pieces = render_turn(
                self.first,
                self.opts.system.as_deref(),
                self.opts.effort,
                user,
            );
            for p in pieces {
                match p {
                    Piece::Control(s) => out.push(id32(
                        self.tok
                            .control_id(s)
                            .ok_or_else(|| format!("the vocabulary lacks {s}"))?,
                    )?),
                    Piece::Text(t) => {
                        for t in self.tok.encode(&t) {
                            out.push(id32(t)?);
                        }
                    }
                }
            }
            Ok(out)
        }

        fn pick(&mut self, logits: &[f32]) -> u32 {
            let (temp, k) = (self.opts.temp, self.opts.top_k);
            if temp > 0.0 && k > 0 && k < logits.len() {
                let mut sorted = logits.to_vec();
                sorted.sort_unstable_by(|a, b| b.total_cmp(a));
                let cut = sorted[k - 1];
                let masked: Vec<f32> = logits
                    .iter()
                    .map(|&l| if l >= cut { l } else { f32::NEG_INFINITY })
                    .collect();
                return self
                    .sampler
                    .sample(&masked, temp, self.opts.top_p, 0.0, false);
            }
            self.sampler
                .sample(logits, temp, self.opts.top_p, 0.0, temp <= 0.0)
        }

        /// Runs one user turn: prefill, then decode until an end token,
        /// `--max-new` or a full context.
        fn turn(&mut self, user: &str) -> Result<(), String> {
            let t0 = Instant::now();
            let toks = self.encode_turn(user)?;
            let ctx = self.opts.ctx;
            let pos = self.session()?.pos();
            if pos + toks.len() + 1 > ctx {
                return Err(format!(
                    "this turn needs {} positions and {} of {ctx} are left; /reset to start over",
                    toks.len() + 1,
                    ctx - pos
                ));
            }
            let tp = Instant::now();
            let prefilled = self.session()?.prefill(&toks).map(<[f32]>::to_vec);
            let mut logits = prefilled.map_err(|e| self.recover(&e.0))?;
            let mut f = Figures {
                prefilled: toks.len(),
                prefill_s: tp.elapsed().as_secs_f64(),
                ..Figures::default()
            };
            self.pending.clear();
            self.first = false;
            let mut reader = ReplyReader::new(self.ids);
            let mut printer = Printer {
                tty: std::io::stdout().is_terminal(),
                hide_thinking: self.opts.hide_thinking,
                cur: None,
                utf8: Utf8Buf::default(),
            };
            let td = Instant::now();
            let mut failure = None;
            let stop = loop {
                let t = self.pick(&logits);
                f.generated += 1;
                if f.generated == 1 {
                    f.ttft_s = t0.elapsed().as_secs_f64();
                }
                if t == self.ids.end_sampling {
                    self.pending = vec![id32(t)?];
                    break "end of turn";
                }
                if self.ids.is_stop(t) {
                    self.pending = closing(&reader)?;
                    break "end of text";
                }
                printer.show(
                    reader.push(t, self.tok.is_control(t)),
                    &self.tok.token_bytes(t),
                );
                let at = self.session()?.pos();
                let limit = if f.generated >= self.opts.max_new {
                    Some("--max-new reached")
                } else if at + 4 > ctx {
                    // feeding `t` must leave room for the closing tokens a
                    // later cut would add: `t`, `<|end_message|>` and the end
                    Some("context full")
                } else {
                    None
                };
                if let Some(why) = limit {
                    self.pending = [vec![id32(t)?], closing(&reader)?].concat();
                    break why;
                }
                let step = self.session()?.decode_step(id32(t)?).map(<[f32]>::to_vec);
                match step {
                    Ok(l) => {
                        f.steps += 1;
                        logits = l;
                    }
                    Err(e) => {
                        self.pending = [vec![id32(t)?], closing(&reader)?].concat();
                        failure = Some(e.0);
                        break "engine error";
                    }
                }
            };
            f.decode_s = td.elapsed().as_secs_f64();
            printer.end_block();
            println!();
            let filled = self.session()?.pos() + self.pending.len();
            report(&f, stop, filled, ctx);
            self.total.add(&f);
            self.turns += 1;
            match failure {
                Some(e) => Err(self.recover(&e)),
                None => Ok(()),
            }
        }
    }

    /// Runs a session's first forward calls once (a two-token prefill and a
    /// decode step, then back to empty), so their one-time costs (first
    /// touches of the mapped weights, the prefill's weight upload, kernel
    /// pipelines) stay out of the first reply's figures.
    fn warm_up(s: &mut Session<MetalBackend<'_>>, token: u32, ctx: usize) -> Result<(), String> {
        if ctx < 3 {
            return Ok(());
        }
        let t = id32(token)?;
        let t0 = Instant::now();
        s.prefill(&[t, t]).map_err(|e| e.0)?;
        s.decode_step(t).map_err(|e| e.0)?;
        s.truncate(0).map_err(|e| e.0)?;
        println!(
            "[warm-up: first prefill and decode step took {:.1} s]",
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }

    fn closing(r: &ReplyReader) -> Result<Vec<i32>, String> {
        r.closing().into_iter().map(id32).collect()
    }

    fn report(f: &Figures, stop: &str, used: usize, ctx: usize) {
        println!(
            "[prefill {} tok in {:.3} s = {:.1} tok/s | first token after {:.3} s | \
generated {} tok, {} decode steps in {:.3} s = {:.2} tok/s | stop: {stop} | context {used}/{ctx}]",
            f.prefilled,
            f.prefill_s,
            per_s(f.prefilled, f.prefill_s),
            f.ttft_s,
            f.generated,
            f.steps,
            f.decode_s,
            per_s(f.steps, f.decode_s),
        );
    }

    fn summary(c: &Chat<'_>) {
        let t = &c.total;
        let mean_ttft = if c.turns > 0 {
            t.ttft_s / f64::from(u32::try_from(c.turns).unwrap_or(u32::MAX))
        } else {
            0.0
        };
        println!(
            "session: {} turns | prefill {} tok in {:.3} s = {:.1} tok/s | \
generated {} tok, {} decode steps in {:.3} s = {:.2} tok/s | mean first token {:.3} s",
            c.turns,
            t.prefilled,
            t.prefill_s,
            per_s(t.prefilled, t.prefill_s),
            t.generated,
            t.steps,
            t.decode_s,
            per_s(t.steps, t.decode_s),
            mean_ttft,
        );
    }

    fn run(opts: Opts) -> Result<(), String> {
        let t0 = Instant::now();
        // flint's open error names the path already
        let header = GgufFile::open(&opts.path)
            .map_err(|e| e.to_string())?
            .header;
        let tok = InklingTokenizer::from_header(&header).map_err(|e| e.0)?;
        drop(header);
        let ids = ChatIds::resolve(|s| tok.control_id(s))?;
        let model = InklingModel::open(Path::new(&opts.path)).map_err(|e| e.0)?;
        let kv = model.kv_bytes(opts.ctx).map_err(|e| e.0)?;
        let mut chat = Chat {
            model: &model,
            tok,
            ids,
            sampler: Sampler::new(opts.seed),
            opts,
            sess: None,
            pending: Vec::new(),
            first: true,
            total: Figures::default(),
            turns: 0,
        };
        let c = model.config();
        println!(
            "{} ({:?} layout, {} tokens) opened in {:.1} s; context {} positions, K/V cache {:.2} GB",
            chat.opts.path.display(),
            c.layout,
            chat.tok.vocab_size(),
            t0.elapsed().as_secs_f64(),
            chat.opts.ctx,
            gb(kv.total),
        );
        chat.session()?;
        if chat.opts.bench {
            let p = chat
                .opts
                .prompt
                .clone()
                .unwrap_or_else(|| BENCH_PROMPT.into());
            println!("> {p}");
            chat.turn(&p)?;
            return Ok(());
        }
        let stdin = std::io::stdin();
        let interactive = stdin.is_terminal();
        if interactive {
            println!("type a prompt; /reset starts over, /quit leaves");
        }
        let mut lines = stdin.lock().lines();
        loop {
            if interactive {
                print!("> ");
                let _ = std::io::stdout().flush();
            }
            let Some(line) = lines.next() else { break };
            let line = line.map_err(|e| format!("reading stdin: {e}"))?;
            let line = line.trim();
            if !interactive {
                println!("> {line}");
            }
            match line {
                "" => {}
                "/quit" | "/exit" => break,
                "/reset" => match chat.reset() {
                    Ok(()) => println!("[new conversation]"),
                    Err(e) => eprintln!("error: {e}"),
                },
                _ => {
                    if let Err(e) = chat.turn(line) {
                        eprintln!("error: {e}");
                    }
                }
            }
        }
        summary(&chat);
        Ok(())
    }

    pub fn main() -> std::process::ExitCode {
        match parse_args(std::env::args().skip(1)) {
            Ok(None) => {
                println!("{USAGE}");
                std::process::ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("{e}\n\n{USAGE}");
                std::process::ExitCode::from(2)
            }
            Ok(Some(o)) => match run(o) {
                Ok(()) => std::process::ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::ExitCode::FAILURE
                }
            },
        }
    }
}

#[cfg(all(feature = "candle", target_os = "macos"))]
fn main() -> std::process::ExitCode {
    app::main()
}

#[cfg(not(all(feature = "candle", target_os = "macos")))]
fn main() {
    eprintln!("chat needs macOS and --features candle");
}
