//! Serves any [`Engine`] over the plank engine plugin protocol.
//!
//! [`serve`] owns one engine and answers [`Request`]s read from `r` with
//! [`Response`]s written to `w`. Generation ids start at 1; 0 is reserved (a
//! `WarmSync` tags its events with it, and 0 doubles as "no cancel yet").

pub mod chat;

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{SystemTime, UNIX_EPOCH};

use engine_api::engine::{
    Engine, EngineError, EngineEvent, GenerationOptions, Prompt, VisionEmbedding, VisionImage,
};
use engine_api::kvcache::KVCache;
use engine_protocol::PROTOCOL_VERSION;
use engine_protocol::frame::{Kind, MAX_FRAME, read_frame, read_json, write_frame, write_json};
use engine_protocol::msg::{Caps, Hello, KV_SIGNATURE, Request, Response};
use trace_stream::syntax::ToolSyntax;
use trace_stream::viz::{RenderSink, StreamRenderer};

/// Who this host says it is in the handshake.
#[derive(Debug, Clone)]
pub struct HostInfo {
    /// Plugin name.
    pub plugin: String,
    /// Plugin version.
    pub version: String,
    /// The tool-call dialect id; the client refuses one it does not know.
    /// One of `dsml`, `dsml41`, `qwen`, `gemma`, `flint`, `inkling`.
    pub syntax_id: String,
}

/// What the reader thread hands the main loop.
enum Incoming {
    Req(Request),
    /// A `SetKv` request together with the raw frame that follows it.
    SetKv(Vec<u8>),
    /// The stream broke the protocol; `serve` returns this error.
    Fatal(io::Error),
    Eof,
}

/// The renderer only exists to track greedy sampling, so it renders nowhere
/// and, unlike `CollectSink`, retains nothing however long the generation.
struct NoSink;

impl RenderSink for NoSink {
    fn visible_text(&mut self, _text: &str) {}
    fn think_text(&mut self, _text: &str) {}
}

fn caps_of(engine: &dyn Engine) -> Caps {
    Caps {
        wants_structured: engine.wants_structured(),
        emits_think_tags: engine.emits_think_tags(),
        kv_truncates_exactly: engine.kv_truncates_exactly(),
        splits_system_tail: engine.splits_system_tail(),
        ctx_size: engine.ctx_size(),
        model_name: engine.model_name(),
        is_local: engine.is_local(),
        has_vision: engine.has_vision(),
        spec_capable: engine.spec_capable(),
        supports_aside: engine.supports_aside(),
        supports_decide: engine.supports_decide(),
        supports_forked_aside: engine.supports_forked_aside(),
        supports_multiplexing: engine.supports_multiplexing(),
        supports_batch_fanout: engine.supports_batch_fanout(),
        supports_handles: engine.supports_handles(),
        steering_ffn: engine.steering_ffn(),
        kv_variant: engine.kv_variant(),
        max_parallel: engine.max_parallel(),
    }
}

fn send(w: &mut impl Write, r: &Response) -> io::Result<()> {
    write_json(w, r)
}

fn ack(r: Result<(), EngineError>) -> Response {
    match r {
        Ok(()) => Response::Ack,
        Err(error) => Response::Failed { id: None, error },
    }
}

/// What the serving thread keeps for the client between requests: encoded
/// image embeddings, which never cross the pipe, only their ids do.
struct HostState {
    embeddings: HashMap<u64, VisionEmbedding>,
    next_embedding: u64,
}

impl HostState {
    fn new() -> Self {
        // Seeded from the clock so a replacement process does not reissue the
        // ids of the one it replaced, which would make a stale id name a
        // different image instead of none.
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        Self {
            embeddings: HashMap::new(),
            next_embedding: (u64::try_from(nanos).unwrap_or(0) & !0xFFFF) | 1,
        }
    }
}

/// State the reader thread and the main loop share.
struct Shared {
    /// Id of the most recent `Cancel`; 0 means none. It holds only the latest
    /// id, so the client must serialize generations: a `Cancel` for one
    /// generation overwritten by another's before the first runs is lost.
    /// Ids are unique and increase, so a stale cancel never matches a later
    /// generation and no reset is needed. Storing on read (not on dequeue) is what lets a
    /// `Cancel` that arrives before its `Generate` has started still stop it.
    cancelled_id: AtomicU64,
    /// The request pipe closed or broke: the client is gone.
    closed: AtomicBool,
}

fn reader_loop(mut r: impl Read, tx: &mpsc::Sender<Incoming>, shared: &Shared) {
    loop {
        let msg = match read_json::<Request>(&mut r) {
            Ok(Some(Request::Cancel { id })) => {
                shared.cancelled_id.store(id, Ordering::Relaxed);
                continue;
            }
            Ok(Some(Request::SetKv)) => match read_frame(&mut r) {
                Ok(Some((Kind::Raw, bytes))) => Incoming::SetKv(bytes),
                Ok(Some((kind, _))) => Incoming::Fatal(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("expected a raw frame after SetKv, got {kind:?}"),
                )),
                _ => Incoming::Eof,
            },
            Ok(Some(req)) => Incoming::Req(req),
            Ok(None) | Err(_) => Incoming::Eof,
        };
        let stop = matches!(msg, Incoming::Eof | Incoming::Fatal(_));
        if stop {
            shared.closed.store(true, Ordering::Relaxed);
        }
        if tx.send(msg).is_err() || stop {
            return;
        }
    }
}

/// Serves `engine` until `Shutdown` or EOF on `r`.
///
/// Writes `Hello` then `Ready` first, then answers requests. A reader thread
/// owns `r` so a `Cancel` is seen while a generation runs; it is left behind
/// (blocked in a read) when `serve` returns, and ends when the pipe closes.
///
/// # Errors
/// `InvalidInput` for an unknown `info.syntax_id`; otherwise the first write
/// error on `w`.
pub fn serve<R, W>(engine: &mut dyn Engine, info: &HostInfo, r: R, w: W) -> io::Result<()>
where
    R: Read + Send + 'static,
    W: Write,
{
    serve_limited(engine, info, r, w, MAX_FRAME as usize)
}

/// [`serve`] with the largest KV blob it will send made explicit, so a test
/// can exercise the over-limit path without a 2 GiB allocation.
fn serve_limited<R, W>(
    engine: &mut dyn Engine,
    info: &HostInfo,
    r: R,
    mut w: W,
    max_kv: usize,
) -> io::Result<()>
where
    R: Read + Send + 'static,
    W: Write,
{
    let syntax = ToolSyntax::from_id(&info.syntax_id).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("unknown tool syntax id {:?}", info.syntax_id),
        )
    })?;
    send(
        &mut w,
        &Response::Hello(Hello {
            protocol: PROTOCOL_VERSION,
            plugin: info.plugin.clone(),
            version: info.version.clone(),
            syntax_id: info.syntax_id.clone(),
            trace_stream_version: trace_stream::VERSION.to_string(),
        }),
    )?;
    send(&mut w, &Response::Ready(caps_of(engine)))?;

    let shared = Arc::new(Shared {
        cancelled_id: AtomicU64::new(0),
        closed: AtomicBool::new(false),
    });
    let mut state = HostState::new();
    let (tx, rx) = mpsc::channel();
    {
        let shared = Arc::clone(&shared);
        std::thread::spawn(move || reader_loop(r, &tx, &shared));
    }

    while let Ok(incoming) = rx.recv() {
        match incoming {
            Incoming::Eof | Incoming::Req(Request::Shutdown) => return Ok(()),
            Incoming::Fatal(e) => return Err(e),
            Incoming::SetKv(bytes) => {
                let reply = match KVCache::decode(&bytes, KV_SIGNATURE) {
                    None => Response::Failed {
                        id: None,
                        error: EngineError::new("kv blob rejected"),
                    },
                    Some(c) => ack(engine.set_kv(&c)),
                };
                send(&mut w, &reply)?;
            }
            Incoming::Req(req) => handle(engine, syntax, &shared, &mut state, req, &mut w, max_kv)?,
        }
    }
    Ok(())
}

fn handle(
    engine: &mut dyn Engine,
    syntax: ToolSyntax,
    shared: &Shared,
    state: &mut HostState,
    req: Request,
    w: &mut impl Write,
    max_kv: usize,
) -> io::Result<()> {
    let reply = match req {
        Request::Generate { id: 0, .. }
        | Request::GenerateAside { id: 0, .. }
        | Request::GenerateAsideForked { id: 0, .. }
        | Request::GenerateBatch { id: 0, .. }
        | Request::GenerateMultiplexed { id: 0, .. } => Response::Failed {
            id: Some(0),
            error: EngineError::new("generation id 0 is reserved"),
        },
        Request::Generate { id, prompt, opts } => {
            return generate(engine, syntax, shared, id, &prompt, &opts, w);
        }
        Request::GenerateAside { id, prompt, opts } => {
            return aside(engine, shared, id, &prompt, &opts, false, w);
        }
        Request::GenerateAsideForked { id, prompt, opts } => {
            return aside(engine, shared, id, &prompt, &opts, true, w);
        }
        Request::GenerateBatch { id, prompts, opts } => {
            return batch(engine, shared, id, &prompts, &opts, w);
        }
        Request::GenerateMultiplexed {
            id,
            main_prompt,
            aside_prompt,
            opts,
        } => {
            return multiplexed(engine, shared, id, (&main_prompt, &aside_prompt), &opts, w);
        }
        Request::Decide { state, question } => match engine.decide(&state, &question) {
            Ok(v) => Response::Verdict(v),
            Err(error) => Response::Failed { id: None, error },
        },
        Request::CountTokens { text } => Response::Count(engine.count_tokens(&text)),
        Request::WarmReset { system } => ack(engine.warm_reset(&system)),
        Request::WarmAppend { text } => ack(engine.warm_append(text.as_deref())),
        Request::WarmAppendSystem { text } => ack(engine.warm_append_system(&text)),
        Request::WarmSync => {
            let mut write_err = None;
            let r = engine.warm_sync(&mut |event| {
                if write_err.is_none()
                    && let Err(e) = send(w, &Response::Event { id: 0, event })
                {
                    write_err = Some(e);
                }
            });
            if let Some(e) = write_err {
                return Err(e);
            }
            match r {
                Ok(b) => Response::Bool(b),
                Err(error) => Response::Failed { id: None, error },
            }
        }
        Request::SyncToPrefix { transcript } => {
            engine.sync_to_prefix(&transcript);
            Response::Ack
        }
        Request::KvReuseProbe { transcript, think } => {
            Response::Probe(engine.kv_reuse_probe(&transcript, think))
        }
        Request::SetThinkMode { mode } => {
            engine.set_think_mode(mode);
            Response::Ack
        }
        Request::SetTrustedSystemPrefix { len } => {
            engine.set_trusted_system_prefix(len);
            Response::Ack
        }
        Request::GetKv => {
            // Encode before announcing: `write_frame` refuses a payload over
            // the frame limit, and by then `KvFollows` would already be sent
            // and the error would take the host down. An over-limit blob is
            // answered as "no snapshot" instead.
            return match engine
                .get_kv()
                .map(|c| c.encode(KV_SIGNATURE))
                .filter(|blob| blob.len() <= max_kv)
            {
                Some(blob) => {
                    send(w, &Response::KvFollows)?;
                    write_frame(w, Kind::Raw, &blob)
                }
                None => send(w, &Response::NoKv),
            };
        }
        req @ (Request::SetSteeringFfn { .. }
        | Request::SetSteeringDirection { .. }
        | Request::VisionEncodeFile { .. }
        | Request::SetPendingImages { .. }
        | Request::SnapshotKv
        | Request::RestoreKv { .. }
        | Request::DropKv { .. }
        | Request::ResetAndLoad { .. }
        | Request::SaveKv { .. }
        | Request::LoadKv { .. }) => session_ext(engine, state, req),
        Request::ReleaseSession => Response::Bool(engine.release_session()),
        // Consumed by the reader thread (Cancel, SetKv) or by `serve` (Shutdown).
        Request::Cancel { .. } | Request::SetKv | Request::Shutdown => return Ok(()),
    };
    send(w, &reply)
}

/// The steering, vision, KV-handle and KV-by-path requests: short, one reply
/// each, split out of `handle` to keep it readable.
fn session_ext(engine: &mut dyn Engine, state: &mut HostState, req: Request) -> Response {
    match req {
        Request::SetSteeringFfn { scale } => ack(engine.set_steering_ffn(scale)),
        Request::SetSteeringDirection { file, ffn } => {
            ack(engine.set_steering_direction(std::path::Path::new(&file), ffn))
        }
        Request::VisionEncodeFile { path } => match engine.vision_encode_file(&path) {
            Ok(embedding) => {
                let id = state.next_embedding;
                state.next_embedding = id.wrapping_add(1);
                let tokens = usize::try_from(embedding.token_count).unwrap_or(usize::MAX);
                state.embeddings.insert(id, embedding);
                Response::Vision { id, tokens }
            }
            Err(error) => Response::Failed { id: None, error },
        },
        Request::SetPendingImages { images } => {
            // All or nothing: a half-installed set would place the wrong
            // images under the right sections.
            let resolved: Result<Vec<_>, _> = images
                .into_iter()
                .map(|(section, id)| {
                    state
                        .embeddings
                        .get(&id)
                        .map(|e| {
                            (
                                section,
                                VisionImage {
                                    path: String::new(),
                                    embedding: e.clone(),
                                },
                            )
                        })
                        .ok_or(id)
                })
                .collect();
            match resolved {
                Ok(list) => {
                    engine.set_pending_images(list);
                    Response::Ack
                }
                Err(id) => Response::Failed {
                    id: None,
                    error: EngineError::new(format!("unknown image embedding {id}")),
                },
            }
        }
        Request::SnapshotKv => match engine.snapshot_handle() {
            Ok(h) => Response::Handle(h),
            Err(error) => Response::Failed { id: None, error },
        },
        Request::RestoreKv { handle } => ack(engine.restore_handle(handle)),
        Request::DropKv { handle } => {
            engine.drop_handle(handle);
            Response::Ack
        }
        Request::ResetAndLoad { system, handle } => {
            ack(engine.reset_and_load_handle(&system, handle))
        }
        // By path the bytes never cross the pipe, so `max_kv` does not apply.
        Request::SaveKv { path, signature } => {
            match engine.kv_save_to(std::path::Path::new(&path), &signature) {
                Ok(saved) => Response::Saved(saved),
                Err(error) => Response::Failed { id: None, error },
            }
        }
        Request::LoadKv { path, signature } => {
            match engine.kv_load_from(std::path::Path::new(&path), &signature) {
                Ok(loaded) => Response::Loaded(loaded),
                Err(error) => Response::Failed { id: None, error },
            }
        }
        other => unreachable!("not a session extension request: {other:?}"),
    }
}

fn generate(
    engine: &mut dyn Engine,
    syntax: ToolSyntax,
    shared: &Shared,
    id: u64,
    prompt: &str,
    opts: &GenerationOptions,
    w: &mut impl Write,
) -> io::Result<()> {
    // The host-side greedy tracker mirrors how src/ui.rs configures the
    // renderer for a pass, restricted to what depends on the engine:
    // - dialect: `syntax` (ui: `with_syntax(sink, tool_syntax())`).
    // - freeze on error: on, as every ui.rs pass sets it.
    // - starts inside `<think>`: ui's `pass_opens_in_think` is deliberately
    //   absent: with permissive thinking tool calls `begin_in_think` is not
    //   observable through greedy sampling, so calling it would be dead code.
    // - tool calls inside thinking: always dispatched; the renderer has no
    //   switch for it any more.
    // Left at the renderer default on purpose: `set_tool_names` (only feeds
    // the pseudo-tool detector, never greedy), `set_preflight` (edit
    // validation is a plank-side tool concern and stops generation there),
    // `set_show_*`/`set_think_status` (display only, and the sink is `NoSink`),
    // `set_replay`, `set_gemma_opener`, `set_flint_sniffing` (ui leaves them
    // alone because it always knows the dialect).
    let mut renderer = StreamRenderer::with_syntax(NoSink, syntax);
    renderer.set_freeze_on_error(true);

    let greedy = AtomicBool::new(false);
    let write_failed = AtomicBool::new(false);
    let mut write_err: Option<io::Error> = None;
    let result = engine.generate(
        Prompt::Flat(prompt),
        opts,
        &|| {
            shared.cancelled_id.load(Ordering::Relaxed) == id
                || shared.closed.load(Ordering::Relaxed)
                || write_failed.load(Ordering::Relaxed)
        },
        &|| greedy.load(Ordering::Relaxed),
        &mut |event| {
            if let EngineEvent::Text(t) = &event {
                renderer.push(t);
                greedy.store(renderer.wants_greedy_sampling(), Ordering::Relaxed);
            }
            if write_err.is_none()
                && let Err(e) = send(w, &Response::Event { id, event })
            {
                write_failed.store(true, Ordering::Relaxed);
                write_err = Some(e);
            }
        },
    );
    if let Some(e) = write_err {
        return Err(e);
    }
    match result {
        Ok(stats) => send(w, &Response::Done { id, stats }),
        Err(error) => send(
            w,
            &Response::Failed {
                id: Some(id),
                error,
            },
        ),
    }
}

/// Runs an aside (`forked` picks the non-destructive tier) on the serving
/// thread, streaming its events and honouring `Cancel` like [`generate`]. An
/// aside is tool-free, so there is no renderer and no greedy tracking.
fn aside(
    engine: &mut dyn Engine,
    shared: &Shared,
    id: u64,
    prompt: &str,
    opts: &GenerationOptions,
    forked: bool,
    w: &mut impl Write,
) -> io::Result<()> {
    let write_failed = AtomicBool::new(false);
    let mut write_err: Option<io::Error> = None;
    let interrupt = || {
        shared.cancelled_id.load(Ordering::Relaxed) == id
            || shared.closed.load(Ordering::Relaxed)
            || write_failed.load(Ordering::Relaxed)
    };
    let mut on_event = |event| {
        if write_err.is_none()
            && let Err(e) = send(w, &Response::Event { id, event })
        {
            write_failed.store(true, Ordering::Relaxed);
            write_err = Some(e);
        }
    };
    let result = if forked {
        engine.generate_aside_forked(prompt, opts, &interrupt, &mut on_event)
    } else {
        engine.generate_aside(prompt, opts, &interrupt, &mut on_event)
    };
    if let Some(e) = write_err {
        return Err(e);
    }
    match result {
        Ok(stats) => send(w, &Response::Done { id, stats }),
        Err(error) => send(
            w,
            &Response::Failed {
                id: Some(id),
                error,
            },
        ),
    }
}

/// Runs a batch on the serving thread, tagging each event with its slot and
/// honouring `Cancel`. The engine's `None` (no batch support) is answered with
/// `unsupported` under the request's id.
fn batch(
    engine: &mut dyn Engine,
    shared: &Shared,
    id: u64,
    prompts: &[String],
    opts: &GenerationOptions,
    w: &mut impl Write,
) -> io::Result<()> {
    let write_failed = AtomicBool::new(false);
    let mut write_err: Option<io::Error> = None;
    let interrupt = || {
        shared.cancelled_id.load(Ordering::Relaxed) == id
            || shared.closed.load(Ordering::Relaxed)
            || write_failed.load(Ordering::Relaxed)
    };
    let mut on_event = |slot, event| {
        if write_err.is_none()
            && let Err(e) = send(w, &Response::SlotEvent { id, slot, event })
        {
            write_failed.store(true, Ordering::Relaxed);
            write_err = Some(e);
        }
    };
    let refs: Vec<&str> = prompts.iter().map(String::as_str).collect();
    let result = engine.generate_batch(&refs, opts, &interrupt, &mut on_event);
    if let Some(e) = write_err {
        return Err(e);
    }
    match result {
        Some(results) => send(w, &Response::BatchDone { id, results }),
        None => send(
            w,
            &Response::Failed {
                id: Some(id),
                error: EngineError::unsupported(),
            },
        ),
    }
}

/// Runs the main task and an aside interleaved on the serving thread. Each
/// event is tagged with its stream in the frame, a `StreamEnd` goes out the
/// moment a stream finishes (so before `MultiDone`), and `Cancel` interrupts
/// both.
fn multiplexed(
    engine: &mut dyn Engine,
    shared: &Shared,
    id: u64,
    (main_prompt, aside_prompt): (&str, &str),
    opts: &GenerationOptions,
    w: &mut impl Write,
) -> io::Result<()> {
    let write_failed = AtomicBool::new(false);
    let w = std::cell::RefCell::new(w);
    let write_err: std::cell::RefCell<Option<io::Error>> = std::cell::RefCell::new(None);
    let relay = |resp: Response| {
        if write_err.borrow().is_none()
            && let Err(e) = send(&mut **w.borrow_mut(), &resp)
        {
            write_failed.store(true, Ordering::Relaxed);
            *write_err.borrow_mut() = Some(e);
        }
    };
    let interrupt = || {
        shared.cancelled_id.load(Ordering::Relaxed) == id
            || shared.closed.load(Ordering::Relaxed)
            || write_failed.load(Ordering::Relaxed)
    };
    let result = engine.generate_multiplexed(
        main_prompt,
        aside_prompt,
        opts,
        &interrupt,
        &mut |stream, event| relay(Response::StreamEvent { id, stream, event }),
        &mut |stream| relay(Response::StreamEnd { id, stream }),
    );
    if let Some(e) = write_err.into_inner() {
        return Err(e);
    }
    let w = w.into_inner();
    match result {
        Ok((main, aside)) => send(w, &Response::MultiDone { id, main, aside }),
        Err(error) => send(
            w,
            &Response::Failed {
                id: Some(id),
                error,
            },
        ),
    }
}

/// Takes fd 1 for the engine protocol and points fd 1 at stderr, so anything
/// the startup or the engine prints to stdout cannot corrupt a frame. The
/// protocol descriptor is close-on-exec, so a child this host spawns (the
/// detached model downloader) cannot hold the pipe open.
#[must_use]
pub fn take_protocol_stdout() -> Box<dyn std::io::Write> {
    #[cfg(unix)]
    {
        use std::os::fd::FromRawFd as _;
        // SAFETY: fcntl/dup2 on process-owned descriptors; `fd` is fresh and
        // owned by the `File` from here on.
        unsafe {
            let fd = libc::fcntl(libc::STDOUT_FILENO, libc::F_DUPFD_CLOEXEC, 0);
            if fd >= 0 && libc::dup2(libc::STDERR_FILENO, libc::STDOUT_FILENO) >= 0 {
                return Box::new(std::fs::File::from_raw_fd(fd));
            }
            if fd >= 0 {
                libc::close(fd);
            }
        }
    }
    Box::new(std::io::stdout())
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_api::ds4tokens::TokenTranscript;
    use engine_api::engine::{
        AsideStream, EchoEngine, Engine, EngineError, EngineEvent, GenerationOptions,
        GenerationStats, KvReuse, Prompt, ThinkMode,
    };
    use engine_api::kvcache::KVCache;
    use engine_protocol::frame::{Kind, read_frame, read_json, write_frame, write_json};
    use engine_protocol::msg::{KV_SIGNATURE, Request, Response};
    use std::io::{PipeReader, PipeWriter, pipe};
    use std::sync::mpsc;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    const TIMEOUT: Duration = Duration::from_secs(10);

    type FrameResult = std::io::Result<Option<(Kind, Vec<u8>)>>;

    /// Emits text until `interrupt()` says stop.
    #[derive(Debug)]
    struct SpinEngine;
    impl Engine for SpinEngine {
        fn generate(
            &mut self,
            _p: Prompt<'_>,
            _o: &GenerationOptions,
            interrupt: &dyn Fn() -> bool,
            _g: &dyn Fn() -> bool,
            on_event: &mut dyn FnMut(EngineEvent),
        ) -> Result<GenerationStats, EngineError> {
            while !interrupt() {
                on_event(EngineEvent::Text("x".into()));
                std::thread::sleep(Duration::from_millis(2));
            }
            Ok(GenerationStats {
                interrupted: true,
                ..GenerationStats::default()
            })
        }
        fn ctx_size(&self) -> i32 {
            4096
        }
    }

    /// Fails every generation.
    #[derive(Debug)]
    struct FailEngine;
    impl Engine for FailEngine {
        fn generate(
            &mut self,
            _p: Prompt<'_>,
            _o: &GenerationOptions,
            _i: &dyn Fn() -> bool,
            _g: &dyn Fn() -> bool,
            _e: &mut dyn FnMut(EngineEvent),
        ) -> Result<GenerationStats, EngineError> {
            Err(EngineError::new("boom"))
        }
        fn ctx_size(&self) -> i32 {
            1
        }
    }

    /// Records every non-generate call and answers with fixed values.
    #[derive(Debug)]
    struct ScriptEngine {
        log: Arc<Mutex<Vec<String>>>,
        kv: Option<KVCache>,
    }
    impl ScriptEngine {
        fn note(&self, s: String) {
            self.log.lock().unwrap().push(s);
        }
    }
    impl Engine for ScriptEngine {
        fn generate(
            &mut self,
            _p: Prompt<'_>,
            _o: &GenerationOptions,
            _i: &dyn Fn() -> bool,
            _g: &dyn Fn() -> bool,
            _e: &mut dyn FnMut(EngineEvent),
        ) -> Result<GenerationStats, EngineError> {
            Ok(GenerationStats::default())
        }
        fn ctx_size(&self) -> i32 {
            8192
        }
        fn warm_reset(&mut self, system: &str) -> Result<(), EngineError> {
            self.note(format!("warm_reset {system}"));
            Ok(())
        }
        fn warm_append(&mut self, text: Option<&str>) -> Result<(), EngineError> {
            self.note(format!("warm_append {text:?}"));
            if text == Some("fail") {
                return Err(EngineError::new("append refused"));
            }
            Ok(())
        }
        fn warm_append_system(&mut self, text: &str) -> Result<(), EngineError> {
            self.note(format!("warm_append_system {text}"));
            Ok(())
        }
        fn warm_sync(
            &mut self,
            on_event: &mut dyn FnMut(EngineEvent),
        ) -> Result<bool, EngineError> {
            on_event(EngineEvent::Notice("syncing".into()));
            on_event(EngineEvent::Notice("synced".into()));
            Ok(true)
        }
        fn sync_to_prefix(&mut self, transcript: &str) {
            self.note(format!("sync_to_prefix {transcript}"));
        }
        fn kv_reuse_probe(&mut self, transcript: &str, think: ThinkMode) -> Option<KvReuse> {
            self.note(format!("probe {transcript} {}", think.name()));
            Some(KvReuse { live: 9, common: 4 })
        }
        fn set_think_mode(&mut self, mode: ThinkMode) {
            self.note(format!("think {}", mode.name()));
        }
        fn set_trusted_system_prefix(&mut self, len: usize) {
            self.note(format!("trusted {len}"));
        }
        fn release_session(&mut self) -> bool {
            self.note("release".into());
            true
        }
        fn get_kv(&mut self) -> Option<KVCache> {
            self.kv.clone()
        }
        fn set_kv(&mut self, cache: &KVCache) -> Result<(), EngineError> {
            if cache.kv() == b"refuse" {
                return Err(EngineError::new("engine refused kv"));
            }
            self.note(format!("set_kv {}", cache.kv().len()));
            Ok(())
        }
    }

    /// Emits fixed chunks and records what the engine's `greedy()` poll
    /// answered before the first and after each one.
    #[derive(Debug)]
    struct GreedyProbe {
        chunks: Vec<String>,
        seen: Arc<Mutex<Vec<bool>>>,
    }
    impl Engine for GreedyProbe {
        fn generate(
            &mut self,
            _p: Prompt<'_>,
            _o: &GenerationOptions,
            _i: &dyn Fn() -> bool,
            greedy: &dyn Fn() -> bool,
            on_event: &mut dyn FnMut(EngineEvent),
        ) -> Result<GenerationStats, EngineError> {
            let mut s = self.seen.lock().unwrap();
            s.push(greedy());
            for c in &self.chunks {
                on_event(EngineEvent::Text(c.clone()));
                s.push(greedy());
            }
            Ok(GenerationStats::default())
        }
        fn ctx_size(&self) -> i32 {
            1
        }
    }

    /// The opening of a dsml41 tool-call stanza, up to a structural point.
    const OPEN: &str =
        "<\u{ff5c}DSML\u{ff5c} calls>\n<\u{ff5c}DSML\u{ff5c} invoke name=\"read\">\n";
    /// A complete dsml41 stanza.
    const STANZA: &str = concat!(
        "<\u{ff5c}DSML\u{ff5c} calls>\n<\u{ff5c}DSML\u{ff5c} invoke name=\"read\">\n",
        "<\u{ff5c}DSML\u{ff5c} parameter name=\"path\">a</\u{ff5c}DSML\u{ff5c} parameter\u{ff5c}>\n",
        "</\u{ff5c}DSML\u{ff5c} invoke\u{ff5c}>\n</\u{ff5c}DSML\u{ff5c} calls\u{ff5c}>"
    );

    /// Runs one generation of `chunks` with `think_mode` and returns the greedy
    /// trace the engine observed.
    fn greedy_trace(chunks: &[&str], think_mode: ThinkMode) -> Vec<bool> {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut c = start(Box::new(GreedyProbe {
            chunks: chunks.iter().map(ToString::to_string).collect(),
            seen: seen.clone(),
        }));
        c.handshake();
        c.send(&Request::Generate {
            id: 1,
            prompt: "p".into(),
            opts: GenerationOptions {
                think_mode,
                ..GenerationOptions::default()
            },
        });
        let (_, last) = c.drain();
        assert!(matches!(last, Response::Done { id: 1, .. }));
        c.finish();
        seen.lock().unwrap().clone()
    }

    fn info() -> HostInfo {
        HostInfo {
            plugin: "test".into(),
            version: "0".into(),
            syntax_id: "dsml41".into(),
        }
    }

    /// Starts `serve` on a thread; returns the client's request writer, a
    /// response channel fed by a reader thread (so a test never blocks forever
    /// on a pipe), and the serve thread.
    struct Client {
        tx: PipeWriter,
        rx: mpsc::Receiver<FrameResult>,
        want: mpsc::Sender<()>,
        h: std::thread::JoinHandle<std::io::Result<()>>,
    }

    fn start_with(mut engine: Box<dyn Engine>, info: HostInfo) -> Client {
        let (req_r, req_w) = pipe().unwrap();
        let (resp_r, resp_w) = pipe().unwrap();
        let h = std::thread::spawn(move || serve(&mut *engine, &info, req_r, resp_w));
        let (out, rx) = mpsc::channel();
        let (want, wanted) = mpsc::channel();
        std::thread::spawn(move || reader(resp_r, &out, &wanted));
        Client {
            tx: req_w,
            rx,
            want,
            h,
        }
    }

    /// Reads one frame per `want` token, so frames are read strictly on demand
    /// (a raw frame must be read as a raw frame, not as JSON).
    fn reader(mut r: PipeReader, out: &mpsc::Sender<FrameResult>, wanted: &mpsc::Receiver<()>) {
        while wanted.recv().is_ok() {
            if out.send(read_frame(&mut r)).is_err() {
                return;
            }
        }
    }

    fn start(engine: Box<dyn Engine>) -> Client {
        start_with(engine, info())
    }

    impl Client {
        fn frame(&self) -> (Kind, Vec<u8>) {
            self.want.send(()).unwrap();
            self.rx
                .recv_timeout(TIMEOUT)
                .expect("timed out waiting for a frame")
                .unwrap()
                .expect("host closed the pipe")
        }
        fn resp(&self) -> Response {
            let (kind, bytes) = self.frame();
            assert_eq!(kind, Kind::Json);
            // Re-frame so the shared JSON reader decodes it.
            let mut framed = Vec::new();
            write_frame(&mut framed, Kind::Json, &bytes).unwrap();
            read_json(&mut std::io::Cursor::new(framed))
                .unwrap()
                .unwrap()
        }
        fn handshake(&self) {
            assert!(matches!(self.resp(), Response::Hello(_)));
            assert!(matches!(self.resp(), Response::Ready(_)));
        }
        fn send(&mut self, r: &Request) {
            write_json(&mut self.tx, r).unwrap();
        }
        fn finish(mut self) {
            write_json(&mut self.tx, &Request::Shutdown).unwrap();
            self.h.join().unwrap().unwrap();
        }
        /// Reads until `Done`/`Failed`, returning the concatenated text and the
        /// terminating response.
        fn drain(&self) -> (String, Response) {
            let mut text = String::new();
            // Per-frame timeouts alone never fire while a runaway generation
            // keeps streaming, so the whole drain has a deadline too.
            let start = std::time::Instant::now();
            loop {
                assert!(start.elapsed() < TIMEOUT, "generation never finished");
                match self.resp() {
                    Response::Event {
                        event: EngineEvent::Text(t),
                        ..
                    } => text.push_str(&t),
                    Response::Event { .. } => {}
                    last @ (Response::Done { .. } | Response::Failed { .. }) => {
                        return (text, last);
                    }
                    other => panic!("unexpected {other:?}"),
                }
            }
        }
    }

    fn generate(id: u64) -> Request {
        Request::Generate {
            id,
            prompt: "p".into(),
            opts: GenerationOptions::default(),
        }
    }

    #[test]
    fn the_handshake_comes_first_and_carries_capabilities() {
        let c = start(Box::new(EchoEngine::new(4096)));
        let hello = c.resp();
        assert!(matches!(hello, Response::Hello(ref x)
            if x.protocol == engine_protocol::PROTOCOL_VERSION
                && x.syntax_id == "dsml41"
                && x.plugin == "test"
                && x.version == "0"
                && x.trace_stream_version == trace_stream::VERSION));
        let ready = c.resp();
        assert!(matches!(ready, Response::Ready(ref caps) if caps.ctx_size == 4096));
        c.finish();
    }

    /// Answers each capability with a non-default value. Exactly one boolean
    /// is true, the one `hot` names, so a swapped or dropped field in
    /// `caps_of` shows up as the wrong slot lighting. The other fields carry
    /// distinct non-default values.
    #[derive(Debug)]
    struct CapsEngine {
        hot: usize,
    }
    impl Engine for CapsEngine {
        fn generate(
            &mut self,
            _p: Prompt<'_>,
            _o: &GenerationOptions,
            _i: &dyn Fn() -> bool,
            _g: &dyn Fn() -> bool,
            _e: &mut dyn FnMut(EngineEvent),
        ) -> Result<GenerationStats, EngineError> {
            Ok(GenerationStats::default())
        }
        fn ctx_size(&self) -> i32 {
            12345
        }
        fn wants_structured(&self) -> bool {
            self.hot == 0
        }
        fn emits_think_tags(&self) -> bool {
            self.hot == 1
        }
        fn kv_truncates_exactly(&self) -> bool {
            self.hot == 2
        }
        fn splits_system_tail(&self) -> bool {
            self.hot == 3
        }
        fn is_local(&self) -> bool {
            self.hot == 4
        }
        fn has_vision(&self) -> bool {
            self.hot == 5
        }
        fn spec_capable(&self) -> bool {
            self.hot == 6
        }
        fn supports_aside(&self) -> bool {
            self.hot == 7
        }
        fn supports_decide(&self) -> bool {
            self.hot == 8
        }
        fn supports_forked_aside(&self) -> bool {
            self.hot == 9
        }
        fn supports_multiplexing(&self) -> bool {
            self.hot == 10
        }
        fn supports_batch_fanout(&self) -> bool {
            self.hot == 11
        }
        fn model_name(&self) -> String {
            "caps-model".into()
        }
        fn kv_variant(&self) -> String {
            "caps-variant".into()
        }
        fn max_parallel(&self) -> usize {
            7
        }
    }

    #[test]
    fn caps_are_read_from_the_engine() {
        for hot in 0..12 {
            let c = start(Box::new(CapsEngine { hot }));
            let _ = c.resp();
            let Response::Ready(caps) = c.resp() else {
                panic!("expected Ready")
            };
            assert_eq!(caps.ctx_size, 12345);
            assert_eq!(caps.model_name, "caps-model");
            assert_eq!(caps.kv_variant, "caps-variant");
            assert_eq!(caps.max_parallel, 7);
            // Field order matches the engine's accessor index above.
            let flags = [
                caps.wants_structured,
                caps.emits_think_tags,
                caps.kv_truncates_exactly,
                caps.splits_system_tail,
                caps.is_local,
                caps.has_vision,
                caps.spec_capable,
                caps.supports_aside,
                caps.supports_decide,
                caps.supports_forked_aside,
                caps.supports_multiplexing,
                caps.supports_batch_fanout,
            ];
            assert!(!caps.supports_handles);
            let mut want = [false; 12];
            want[hot] = true;
            assert_eq!(flags, want, "hot = {hot}");
            c.finish();
        }
    }

    #[test]
    fn an_unknown_syntax_id_is_refused_before_the_handshake() {
        let (req_r, _req_w) = pipe().unwrap();
        let (_resp_r, resp_w) = pipe().unwrap();
        let mut engine = EchoEngine::new(1);
        let bad = HostInfo {
            syntax_id: "nope".into(),
            ..info()
        };
        let err = serve(&mut engine, &bad, req_r, resp_w).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }

    #[test]
    fn count_tokens_answers_like_the_engine() {
        let direct = EchoEngine::new(4096).count_tokens("hello world");
        let mut c = start(Box::new(EchoEngine::new(4096)));
        c.handshake();
        c.send(&Request::CountTokens {
            text: "hello world".into(),
        });
        assert!(matches!(c.resp(), Response::Count(n) if n == direct));
        c.finish();
    }

    #[test]
    fn a_generation_streams_what_the_engine_emits() {
        let mut direct = String::new();
        let mut direct_events = 0;
        let want = EchoEngine::new(4096)
            .generate(
                Prompt::Flat("p"),
                &GenerationOptions::default(),
                &|| false,
                &|| false,
                &mut |ev| {
                    direct_events += 1;
                    if let EngineEvent::Text(t) = ev {
                        direct.push_str(&t);
                    }
                },
            )
            .unwrap();
        let mut c = start(Box::new(EchoEngine::new(4096)));
        c.handshake();
        c.send(&generate(3));
        let mut text = String::new();
        let mut events = 0;
        let stats = loop {
            match c.resp() {
                Response::Event { id: 3, event } => {
                    events += 1;
                    if let EngineEvent::Text(t) = event {
                        text.push_str(&t);
                    }
                }
                Response::Done { id: 3, stats } => break stats,
                other => panic!("unexpected {other:?}"),
            }
        };
        assert_eq!(text, direct);
        assert_eq!(events, direct_events);
        assert!(!text.is_empty());
        assert_eq!(stats.generated, want.generated);
        assert_eq!(stats.ctx_used, want.ctx_used);
        c.finish();
    }

    #[test]
    fn a_generation_error_is_reported_with_its_id_and_serving_continues() {
        let mut c = start(Box::new(FailEngine));
        c.handshake();
        c.send(&generate(5));
        assert!(
            matches!(c.resp(), Response::Failed { id: Some(5), ref error } if error.to_string().contains("boom"))
        );
        c.send(&Request::CountTokens {
            text: "abcd".into(),
        });
        assert!(matches!(c.resp(), Response::Count(_)));
        c.finish();
    }

    #[test]
    fn a_cancel_stops_a_running_generation() {
        let mut c = start(Box::new(SpinEngine));
        c.handshake();
        c.send(&generate(7));
        // Wait for the first event so the generation is certainly running.
        assert!(matches!(c.resp(), Response::Event { id: 7, .. }));
        c.send(&Request::Cancel { id: 7 });
        let (_, last) = c.drain();
        assert!(matches!(last, Response::Done { id: 7, ref stats } if stats.interrupted));
        c.finish();
    }

    #[test]
    fn a_cancel_that_races_ahead_of_the_generation_still_stops_it() {
        let mut c = start(Box::new(SpinEngine));
        c.handshake();
        // Back to back, no wait: the reader sees the Cancel while Generate is
        // still queued for the main loop.
        c.send(&generate(1));
        c.send(&Request::Cancel { id: 1 });
        let (_, last) = c.drain();
        assert!(matches!(last, Response::Done { id: 1, ref stats } if stats.interrupted));
        c.finish();
    }

    #[test]
    fn a_stale_cancel_does_not_stop_another_generation() {
        let mut c = start(Box::new(SpinEngine));
        c.handshake();
        c.send(&Request::Cancel { id: 99 });
        c.send(&generate(2));
        // The generation keeps emitting events well past the stale cancel.
        for _ in 0..25 {
            assert!(matches!(c.resp(), Response::Event { id: 2, .. }));
        }
        c.send(&Request::Cancel { id: 2 });
        let (_, last) = c.drain();
        assert!(matches!(last, Response::Done { id: 2, ref stats } if stats.interrupted));
        c.finish();
    }

    #[test]
    fn a_dead_client_ends_serve_cleanly() {
        let c = start(Box::new(EchoEngine::new(4096)));
        let _ = c.resp();
        drop(c.tx); // EOF on the request pipe
        c.h.join().unwrap().unwrap();
    }

    #[test]
    fn a_dead_client_stops_a_running_generation() {
        let mut c = start(Box::new(SpinEngine));
        c.handshake();
        c.send(&generate(4));
        assert!(matches!(c.resp(), Response::Event { id: 4, .. }));
        // The client vanishes mid-generation: EOF on requests and no reader of
        // responses. serve must come back rather than spin forever.
        drop(c.tx);
        drop(c.rx);
        drop(c.want);
        let (done_tx, done_rx) = mpsc::channel();
        let h = c.h;
        std::thread::spawn(move || {
            let _ = done_tx.send(h.join());
        });
        // The response write error ends serve with that error (contract 7).
        let result = done_rx
            .recv_timeout(TIMEOUT)
            .expect("serve hung after the client died")
            .unwrap();
        assert_eq!(result.unwrap_err().kind(), std::io::ErrorKind::BrokenPipe);
    }

    #[test]
    fn eof_on_requests_interrupts_a_running_generation() {
        let mut c = start(Box::new(SpinEngine));
        c.handshake();
        c.send(&generate(4));
        assert!(matches!(c.resp(), Response::Event { id: 4, .. }));
        // The client stops sending but still reads: the generation must end
        // on its own, with the Done the client can still receive.
        drop(std::mem::replace(&mut c.tx, pipe().unwrap().1));
        let (_, last) = c.drain();
        assert!(matches!(last, Response::Done { id: 4, ref stats } if stats.interrupted));
        c.h.join().unwrap().unwrap();
    }

    #[test]
    fn warm_requests_reach_the_engine_and_are_acknowledged() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut c = start(Box::new(ScriptEngine {
            log: log.clone(),
            kv: None,
        }));
        c.handshake();
        for r in [
            Request::WarmReset {
                system: "sys".into(),
            },
            Request::WarmAppend {
                text: Some("a".into()),
            },
            Request::WarmAppend { text: None },
            Request::WarmAppendSystem {
                text: "tail".into(),
            },
            Request::SyncToPrefix {
                transcript: "tr".into(),
            },
            Request::SetThinkMode {
                mode: ThinkMode::Max,
            },
            Request::SetTrustedSystemPrefix { len: 12 },
        ] {
            c.send(&r);
            assert!(matches!(c.resp(), Response::Ack), "for {r:?}");
        }
        c.finish();
        let log = log.lock().unwrap().clone();
        assert_eq!(
            log,
            [
                "warm_reset sys",
                "warm_append Some(\"a\")",
                "warm_append None",
                "warm_append_system tail",
                "sync_to_prefix tr",
                format!("think {}", ThinkMode::Max.name()).as_str(),
                "trusted 12",
            ]
        );
    }

    #[test]
    fn a_failing_warm_call_answers_failed_without_an_id() {
        let mut c = start(Box::new(ScriptEngine {
            log: Arc::default(),
            kv: None,
        }));
        c.handshake();
        c.send(&Request::WarmAppend {
            text: Some("fail".into()),
        });
        assert!(
            matches!(c.resp(), Response::Failed { id: None, ref error } if error.to_string().contains("append refused"))
        );
        c.finish();
    }

    #[test]
    fn warm_sync_forwards_events_under_id_zero_then_the_bool() {
        let mut c = start(Box::new(ScriptEngine {
            log: Arc::default(),
            kv: None,
        }));
        c.handshake();
        c.send(&Request::WarmSync);
        assert!(
            matches!(c.resp(), Response::Event { id: 0, event: EngineEvent::Notice(ref n) } if n == "syncing")
        );
        assert!(
            matches!(c.resp(), Response::Event { id: 0, event: EngineEvent::Notice(ref n) } if n == "synced")
        );
        assert!(matches!(c.resp(), Response::Bool(true)));
        c.finish();
    }

    #[test]
    fn the_probe_and_release_answer_with_the_engines_values() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut c = start(Box::new(ScriptEngine {
            log: log.clone(),
            kv: None,
        }));
        c.handshake();
        c.send(&Request::KvReuseProbe {
            transcript: "t".into(),
            think: ThinkMode::Off,
        });
        assert!(matches!(
            c.resp(),
            Response::Probe(Some(KvReuse { live: 9, common: 4 }))
        ));
        c.send(&Request::ReleaseSession);
        assert!(matches!(c.resp(), Response::Bool(true)));
        c.finish();
        assert!(
            log.lock()
                .unwrap()
                .iter()
                .any(|l| l.starts_with("probe t "))
        );
    }

    #[test]
    fn the_probe_is_none_when_the_engine_has_no_session() {
        let mut c = start(Box::new(EchoEngine::new(4096)));
        c.handshake();
        c.send(&Request::KvReuseProbe {
            transcript: "t".into(),
            think: ThinkMode::Off,
        });
        assert!(matches!(c.resp(), Response::Probe(None)));
        c.finish();
    }

    fn cache(bytes: &[u8]) -> KVCache {
        KVCache::new(bytes.to_vec(), TokenTranscript::new())
    }

    #[test]
    fn get_kv_sends_the_blob_as_a_raw_frame() {
        let kv = cache(b"kv-bytes");
        let mut c = start(Box::new(ScriptEngine {
            log: Arc::default(),
            kv: Some(kv.clone()),
        }));
        c.handshake();
        c.send(&Request::GetKv);
        assert!(matches!(c.resp(), Response::KvFollows));
        let (kind, bytes) = c.frame();
        assert_eq!(kind, Kind::Raw);
        assert_eq!(bytes, kv.encode(KV_SIGNATURE));
        assert_eq!(
            KVCache::decode(&bytes, KV_SIGNATURE).unwrap().kv(),
            b"kv-bytes"
        );
        c.finish();
    }

    #[test]
    fn get_kv_over_the_frame_limit_answers_no_kv_and_keeps_serving() {
        let big = cache(&[7u8; 64]);
        let mut engine = ScriptEngine {
            log: Arc::default(),
            kv: Some(big),
        };
        let (req_r, req_w) = pipe().unwrap();
        let (resp_r, resp_w) = pipe().unwrap();
        let h = std::thread::spawn(move || serve_limited(&mut engine, &info(), req_r, resp_w, 16));
        let (out, rx) = mpsc::channel();
        let (want, wanted) = mpsc::channel();
        std::thread::spawn(move || reader(resp_r, &out, &wanted));
        let mut c = Client {
            tx: req_w,
            rx,
            want,
            h,
        };
        c.handshake();
        c.send(&Request::GetKv);
        assert!(matches!(c.resp(), Response::NoKv));
        // The host is still alive and answering.
        c.send(&Request::CountTokens { text: "x".into() });
        assert!(matches!(c.resp(), Response::Count(_)));
        c.finish();
    }

    #[test]
    fn get_kv_without_a_snapshot_says_so() {
        let mut c = start(Box::new(EchoEngine::new(4096)));
        c.handshake();
        c.send(&Request::GetKv);
        assert!(matches!(c.resp(), Response::NoKv));
        c.finish();
    }

    #[test]
    fn set_kv_reads_the_raw_frame_and_installs_it() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut c = start(Box::new(ScriptEngine {
            log: log.clone(),
            kv: None,
        }));
        c.handshake();
        c.send(&Request::SetKv);
        write_frame(&mut c.tx, Kind::Raw, &cache(b"12345").encode(KV_SIGNATURE)).unwrap();
        assert!(matches!(c.resp(), Response::Ack));
        // The stream is still in sync after the raw frame.
        c.send(&Request::CountTokens { text: "x".into() });
        assert!(matches!(c.resp(), Response::Count(_)));
        c.finish();
        assert_eq!(*log.lock().unwrap(), ["set_kv 5"]);
    }

    #[test]
    fn set_kv_rejects_a_blob_with_the_wrong_signature() {
        let mut c = start(Box::new(ScriptEngine {
            log: Arc::default(),
            kv: None,
        }));
        c.handshake();
        c.send(&Request::SetKv);
        write_frame(
            &mut c.tx,
            Kind::Raw,
            &cache(b"12345").encode("someone-else"),
        )
        .unwrap();
        assert!(
            matches!(c.resp(), Response::Failed { id: None, ref error } if error.to_string().contains("kv blob rejected"))
        );
        c.finish();
    }

    #[test]
    fn set_kv_reports_an_engine_refusal() {
        let mut c = start(Box::new(ScriptEngine {
            log: Arc::default(),
            kv: None,
        }));
        c.handshake();
        c.send(&Request::SetKv);
        write_frame(&mut c.tx, Kind::Raw, &cache(b"refuse").encode(KV_SIGNATURE)).unwrap();
        assert!(
            matches!(c.resp(), Response::Failed { id: None, ref error } if error.to_string().contains("engine refused kv"))
        );
        c.finish();
    }

    fn kv_tmp(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("plank-host-kv-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn path_str(p: &std::path::Path) -> String {
        p.to_str().unwrap().to_owned()
    }

    #[test]
    fn save_kv_writes_the_file_without_a_raw_frame() {
        let dir = kv_tmp("save");
        let path = dir.join("a.kv_raw");
        let kv = cache(b"kv-bytes");
        let mut c = start(Box::new(ScriptEngine {
            log: Arc::default(),
            kv: Some(kv.clone()),
        }));
        c.handshake();
        c.send(&Request::SaveKv {
            path: path_str(&path),
            signature: KV_SIGNATURE.into(),
        });
        assert!(matches!(c.resp(), Response::Saved(true)));
        // No stray frame: the next reply is the count, not a raw blob.
        c.send(&Request::CountTokens { text: "x".into() });
        assert!(matches!(c.resp(), Response::Count(_)));
        c.finish();
        let back = KVCache::from_file(&path, KV_SIGNATURE).expect("decodes under the signature");
        assert_eq!(back.kv(), b"kv-bytes");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_kv_without_a_snapshot_is_saved_false() {
        let dir = kv_tmp("savenone");
        let path = dir.join("a.kv_raw");
        let mut c = start(Box::new(ScriptEngine {
            log: Arc::default(),
            kv: None,
        }));
        c.handshake();
        c.send(&Request::SaveKv {
            path: path_str(&path),
            signature: KV_SIGNATURE.into(),
        });
        assert!(matches!(c.resp(), Response::Saved(false)));
        c.finish();
        assert!(!path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_kv_restores_from_the_file() {
        let dir = kv_tmp("load");
        let path = dir.join("a.kv_raw");
        cache(b"12345").persist(&path, KV_SIGNATURE).unwrap();
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut c = start(Box::new(ScriptEngine {
            log: log.clone(),
            kv: None,
        }));
        c.handshake();
        c.send(&Request::LoadKv {
            path: path_str(&path),
            signature: KV_SIGNATURE.into(),
        });
        assert!(matches!(c.resp(), Response::Loaded(true)));
        c.finish();
        assert_eq!(*log.lock().unwrap(), ["set_kv 5"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_kv_miss_is_loaded_false() {
        let dir = kv_tmp("miss");
        let path = dir.join("a.kv_raw");
        cache(b"12345").persist(&path, KV_SIGNATURE).unwrap();
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut c = start(Box::new(ScriptEngine {
            log: log.clone(),
            kv: None,
        }));
        c.handshake();
        c.send(&Request::LoadKv {
            path: path_str(&path),
            signature: "someone-else".into(),
        });
        assert!(matches!(c.resp(), Response::Loaded(false)));
        c.send(&Request::LoadKv {
            path: path_str(&dir.join("absent.kv_raw")),
            signature: KV_SIGNATURE.into(),
        });
        assert!(matches!(c.resp(), Response::Loaded(false)));
        c.finish();
        assert!(log.lock().unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_engine_refusal_is_failed_not_a_dead_host() {
        let dir = kv_tmp("refuse");
        let path = dir.join("a.kv_raw");
        cache(b"refuse").persist(&path, KV_SIGNATURE).unwrap();
        let mut c = start(Box::new(ScriptEngine {
            log: Arc::default(),
            kv: None,
        }));
        c.handshake();
        c.send(&Request::LoadKv {
            path: path_str(&path),
            signature: KV_SIGNATURE.into(),
        });
        assert!(
            matches!(c.resp(), Response::Failed { id: None, ref error } if error.to_string().contains("engine refused kv"))
        );
        c.send(&Request::CountTokens { text: "x".into() });
        assert!(matches!(c.resp(), Response::Count(_)));
        c.finish();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_blob_over_the_frame_limit_still_saves_by_path() {
        let dir = kv_tmp("big");
        let path = dir.join("a.kv_raw");
        let big = cache(&[7u8; 64]);
        let mut engine = ScriptEngine {
            log: Arc::default(),
            kv: Some(big),
        };
        let (req_r, req_w) = pipe().unwrap();
        let (resp_r, resp_w) = pipe().unwrap();
        let h = std::thread::spawn(move || serve_limited(&mut engine, &info(), req_r, resp_w, 16));
        let (out, rx) = mpsc::channel();
        let (want, wanted) = mpsc::channel();
        std::thread::spawn(move || reader(resp_r, &out, &wanted));
        let mut c = Client {
            tx: req_w,
            rx,
            want,
            h,
        };
        c.handshake();
        // By value it cannot travel...
        c.send(&Request::GetKv);
        assert!(matches!(c.resp(), Response::NoKv));
        // ...by path the same blob saves, because the bytes never cross the pipe.
        c.send(&Request::SaveKv {
            path: path_str(&path),
            signature: KV_SIGNATURE.into(),
        });
        assert!(matches!(c.resp(), Response::Saved(true)));
        c.finish();
        let back = KVCache::from_file(&path, KV_SIGNATURE).expect("decodes");
        assert_eq!(back.kv(), &[7u8; 64][..]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `warm_sync` emits one notice and then fails.
    #[derive(Debug)]
    struct SyncFailEngine;
    impl Engine for SyncFailEngine {
        fn generate(
            &mut self,
            _p: Prompt<'_>,
            _o: &GenerationOptions,
            _i: &dyn Fn() -> bool,
            _g: &dyn Fn() -> bool,
            _e: &mut dyn FnMut(EngineEvent),
        ) -> Result<GenerationStats, EngineError> {
            Ok(GenerationStats::default())
        }
        fn ctx_size(&self) -> i32 {
            1
        }
        fn warm_sync(
            &mut self,
            on_event: &mut dyn FnMut(EngineEvent),
        ) -> Result<bool, EngineError> {
            on_event(EngineEvent::Notice("syncing".into()));
            Err(EngineError::new("sync broke"))
        }
    }

    /// Fails any write whose bytes contain `needle`.
    struct FailOn {
        needle: &'static [u8],
        inner: PipeWriter,
    }
    impl Write for FailOn {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if buf.windows(self.needle.len()).any(|w| w == self.needle) {
                return Err(std::io::Error::other("injected write failure"));
            }
            self.inner.write(buf)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.inner.flush()
        }
    }

    #[test]
    fn a_failing_warm_sync_forwards_events_then_failed_without_an_id() {
        let mut c = start(Box::new(SyncFailEngine));
        c.handshake();
        c.send(&Request::WarmSync);
        assert!(matches!(
            c.resp(),
            Response::Event { id: 0, event: EngineEvent::Notice(ref n) } if n == "syncing"
        ));
        assert!(
            matches!(c.resp(), Response::Failed { id: None, ref error } if error.to_string().contains("sync broke"))
        );
        // Serving continues after the failure.
        c.send(&Request::CountTokens { text: "x".into() });
        assert!(matches!(c.resp(), Response::Count(_)));
        c.finish();
    }

    #[test]
    fn a_write_error_during_warm_sync_ends_serve_with_that_error() {
        let (req_r, mut req_w) = pipe().unwrap();
        let (_resp_r, resp_w) = pipe().unwrap();
        let h = std::thread::spawn(move || {
            let mut engine = ScriptEngine {
                log: Arc::default(),
                kv: None,
            };
            let w = FailOn {
                needle: b"syncing",
                inner: resp_w,
            };
            serve(&mut engine, &info(), req_r, w)
        });
        write_json(&mut req_w, &Request::WarmSync).unwrap();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(h.join());
        });
        let err = rx
            .recv_timeout(TIMEOUT)
            .expect("serve hung")
            .unwrap()
            .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::Other);
        assert!(err.to_string().contains("injected"));
    }

    #[test]
    fn generate_with_the_reserved_id_zero_is_refused() {
        let mut c = start(Box::new(SpinEngine));
        c.handshake();
        c.send(&generate(0));
        assert!(
            matches!(c.resp(), Response::Failed { id: Some(0), ref error } if error.to_string().contains("reserved"))
        );
        // The engine never ran and serving continues.
        c.send(&Request::CountTokens { text: "x".into() });
        assert!(matches!(c.resp(), Response::Count(_)));
        c.finish();
    }

    #[test]
    fn a_non_raw_frame_after_set_kv_ends_serve_with_invalid_data() {
        let mut c = start(Box::new(ScriptEngine {
            log: Arc::default(),
            kv: None,
        }));
        c.handshake();
        c.send(&Request::SetKv);
        // A JSON frame where the raw blob must follow.
        c.send(&Request::CountTokens { text: "x".into() });
        let (tx, rx) = mpsc::channel();
        let h = c.h;
        std::thread::spawn(move || {
            let _ = tx.send(h.join());
        });
        let err = rx
            .recv_timeout(TIMEOUT)
            .expect("serve hung")
            .unwrap()
            .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("SetKv"), "{err}");
    }

    #[test]
    fn greedy_is_derived_host_side_from_the_stream() {
        // Before any text, and after plain prose: sampled normally. Inside a
        // tool-call stanza's structural markup: argmax. After the stanza is
        // complete: normal again.
        assert_eq!(
            greedy_trace(&["plain prose ", OPEN], ThinkMode::Off),
            [false, false, true]
        );
        assert_eq!(greedy_trace(&[STANZA], ThinkMode::Off), [false, false]);
    }

    #[test]
    fn tool_calls_inside_thinking_are_tracked_permissively() {
        // A stanza completes inside `<think>`, then thinking closes and a new
        // stanza opens. A stanza inside thinking is dispatched as-is, so the
        // second is not reported as greedy after the first. The host never calls
        // `begin_in_think`: with permissive parsing it is not observable
        // through greedy, so the stream is tracked the same either way.
        let chunks = [OPEN, "x", STANZA, "</think>\nhi ", OPEN];
        assert_eq!(
            greedy_trace(&chunks, ThinkMode::Max),
            [false, true, true, false, false, false]
        );
    }

    /// Aside tiers that spin until interrupted, and a decide that answers or
    /// fails on the state; `generate` is a short fixed reply.
    #[derive(Debug)]
    struct AsideEngine;
    impl Engine for AsideEngine {
        fn generate(
            &mut self,
            _p: Prompt<'_>,
            _o: &GenerationOptions,
            _i: &dyn Fn() -> bool,
            _g: &dyn Fn() -> bool,
            on_event: &mut dyn FnMut(EngineEvent),
        ) -> Result<GenerationStats, EngineError> {
            on_event(EngineEvent::Text("main".into()));
            Ok(GenerationStats {
                generated: 1,
                ..GenerationStats::default()
            })
        }
        fn ctx_size(&self) -> i32 {
            1
        }
        fn generate_aside(
            &mut self,
            prompt: &str,
            _o: &GenerationOptions,
            interrupt: &dyn Fn() -> bool,
            on_event: &mut dyn FnMut(EngineEvent),
        ) -> Result<GenerationStats, EngineError> {
            if prompt == "fail" {
                return Err(EngineError::new("aside refused"));
            }
            if prompt == "spin" {
                while !interrupt() {
                    on_event(EngineEvent::Text("x".into()));
                    std::thread::sleep(Duration::from_millis(2));
                }
                return Ok(GenerationStats {
                    interrupted: true,
                    ..GenerationStats::default()
                });
            }
            on_event(EngineEvent::Text("aside:".into()));
            on_event(EngineEvent::Text(prompt.into()));
            Ok(GenerationStats {
                generated: 2,
                ..GenerationStats::default()
            })
        }
        fn generate_aside_forked(
            &mut self,
            prompt: &str,
            _o: &GenerationOptions,
            _i: &dyn Fn() -> bool,
            on_event: &mut dyn FnMut(EngineEvent),
        ) -> Result<GenerationStats, EngineError> {
            on_event(EngineEvent::Text(format!("forked:{prompt}")));
            Ok(GenerationStats {
                generated: 3,
                ..GenerationStats::default()
            })
        }
        fn decide(
            &mut self,
            state: &str,
            question: &engine_api::decide::Question,
        ) -> Result<engine_api::decide::RawVerdict, EngineError> {
            if state == "bad" {
                return Err(EngineError::new("decide refused"));
            }
            Ok(engine_api::decide::RawVerdict {
                index: question.options.len() - 1,
                p: 0.75,
                runner_up: Some((0, 0.125)),
                abstained: false,
                letter_mass: 0.5,
            })
        }
    }

    fn aside_req(id: u64, prompt: &str, forked: bool) -> Request {
        let (prompt, opts) = (prompt.into(), GenerationOptions::default());
        if forked {
            Request::GenerateAsideForked { id, prompt, opts }
        } else {
            Request::GenerateAside { id, prompt, opts }
        }
    }

    #[test]
    fn both_aside_tiers_stream_their_events_and_finish_with_stats() {
        let mut c = start(Box::new(AsideEngine));
        c.handshake();
        c.send(&aside_req(4, "hi", false));
        let (text, last) = c.drain();
        assert_eq!(text, "aside:hi");
        assert!(matches!(last, Response::Done { id: 4, ref stats } if stats.generated == 2));
        c.send(&aside_req(5, "hi", true));
        let (text, last) = c.drain();
        assert_eq!(text, "forked:hi");
        assert!(matches!(last, Response::Done { id: 5, ref stats } if stats.generated == 3));
        c.finish();
    }

    #[test]
    fn an_aside_error_carries_its_id_and_serving_continues() {
        let mut c = start(Box::new(AsideEngine));
        c.handshake();
        c.send(&aside_req(6, "fail", false));
        assert!(
            matches!(c.resp(), Response::Failed { id: Some(6), ref error } if error.to_string().contains("aside refused"))
        );
        c.send(&Request::CountTokens { text: "x".into() });
        assert!(matches!(c.resp(), Response::Count(_)));
        c.finish();
    }

    #[test]
    fn an_unsupported_engine_answers_an_aside_with_unsupported_under_its_id() {
        let mut c = start(Box::new(EchoEngine::new(4096)));
        c.handshake();
        c.send(&aside_req(2, "x", false));
        assert!(
            matches!(c.resp(), Response::Failed { id: Some(2), ref error } if error.is_unsupported())
        );
        c.finish();
    }

    #[test]
    fn a_cancel_stops_an_aside_and_the_next_generation_runs() {
        let mut c = start(Box::new(AsideEngine));
        c.handshake();
        c.send(&aside_req(8, "spin", false));
        assert!(matches!(c.resp(), Response::Event { id: 8, .. }));
        c.send(&Request::Cancel { id: 8 });
        let (_, last) = c.drain();
        assert!(matches!(last, Response::Done { id: 8, ref stats } if stats.interrupted));
        c.send(&generate(9));
        let (text, last) = c.drain();
        assert_eq!(text, "main");
        assert!(matches!(last, Response::Done { id: 9, .. }));
        c.finish();
    }

    #[test]
    fn an_aside_with_the_reserved_id_is_refused() {
        let mut c = start(Box::new(AsideEngine));
        c.handshake();
        c.send(&aside_req(0, "x", true));
        assert!(matches!(c.resp(), Response::Failed { id: Some(0), .. }));
        c.finish();
    }

    #[test]
    fn decide_answers_with_the_engines_verdict_or_its_error() {
        use engine_api::decide::Question;
        let mut c = start(Box::new(AsideEngine));
        c.handshake();
        c.send(&Request::Decide {
            state: "ok".into(),
            question: Question::choice("q", &["a", "b", "c"]),
        });
        assert!(matches!(c.resp(), Response::Verdict(v)
            if v.index == 2 && (v.p - 0.75).abs() < f32::EPSILON && v.runner_up == Some((0, 0.125))));
        c.send(&Request::Decide {
            state: "bad".into(),
            question: Question::boolean("q"),
        });
        assert!(
            matches!(c.resp(), Response::Failed { id: None, ref error } if error.to_string().contains("decide refused"))
        );
        c.send(&Request::CountTokens { text: "x".into() });
        assert!(matches!(c.resp(), Response::Count(_)));
        c.finish();
    }

    /// Batch and multiplexed runs: interleaved tagged events, an aside that
    /// ends first, a per-slot error, and a main prompt `spin` that runs until
    /// interrupted.
    #[derive(Debug)]
    struct MultiEngine;
    impl Engine for MultiEngine {
        fn generate(
            &mut self,
            _p: Prompt<'_>,
            _o: &GenerationOptions,
            _i: &dyn Fn() -> bool,
            _g: &dyn Fn() -> bool,
            on_event: &mut dyn FnMut(EngineEvent),
        ) -> Result<GenerationStats, EngineError> {
            on_event(EngineEvent::Text("main".into()));
            Ok(GenerationStats::default())
        }
        fn ctx_size(&self) -> i32 {
            1
        }
        fn supports_multiplexing(&self) -> bool {
            true
        }
        fn supports_batch_fanout(&self) -> bool {
            true
        }
        fn generate_multiplexed(
            &mut self,
            main_prompt: &str,
            _aside_prompt: &str,
            _o: &GenerationOptions,
            interrupt: &dyn Fn() -> bool,
            on_event: &mut dyn FnMut(AsideStream, EngineEvent),
            on_stream_end: &mut dyn FnMut(AsideStream),
        ) -> Result<(GenerationStats, GenerationStats), EngineError> {
            if main_prompt == "spin" {
                while !interrupt() {
                    on_event(AsideStream::Main, EngineEvent::Text("m".into()));
                    std::thread::sleep(Duration::from_millis(2));
                }
                let s = |generated| GenerationStats {
                    generated,
                    interrupted: true,
                    ..GenerationStats::default()
                };
                return Ok((s(7), s(8)));
            }
            on_event(AsideStream::Main, EngineEvent::Text("m1".into()));
            on_event(AsideStream::Aside, EngineEvent::Text("a1".into()));
            on_stream_end(AsideStream::Aside);
            on_event(AsideStream::Main, EngineEvent::Text("m2".into()));
            on_stream_end(AsideStream::Main);
            let s = |generated| GenerationStats {
                generated,
                ..GenerationStats::default()
            };
            Ok((s(2), s(1)))
        }
        fn generate_batch(
            &mut self,
            prompts: &[&str],
            _o: &GenerationOptions,
            _i: &dyn Fn() -> bool,
            on_event: &mut dyn FnMut(usize, EngineEvent),
        ) -> Option<Vec<Result<(String, GenerationStats), EngineError>>> {
            for (slot, p) in prompts.iter().enumerate().rev() {
                on_event(slot, EngineEvent::Text((*p).into()));
            }
            Some(
                prompts
                    .iter()
                    .map(|p| {
                        if *p == "bad" {
                            Err(EngineError::new("slot refused"))
                        } else {
                            Ok((format!("r:{p}"), GenerationStats::default()))
                        }
                    })
                    .collect(),
            )
        }
    }

    fn multi_req(id: u64, main: &str) -> Request {
        Request::GenerateMultiplexed {
            id,
            main_prompt: main.into(),
            aside_prompt: "side".into(),
            opts: GenerationOptions::default(),
        }
    }

    #[test]
    fn multiplexed_events_carry_their_stream_and_the_aside_ends_before_multidone() {
        let mut c = start(Box::new(MultiEngine));
        c.handshake();
        c.send(&multi_req(3, "go"));
        let mut seen = Vec::new();
        loop {
            match c.resp() {
                Response::StreamEvent {
                    id: 3,
                    stream,
                    event: EngineEvent::Text(t),
                } => seen.push(format!("{stream:?}:{t}")),
                Response::StreamEnd { id: 3, stream } => seen.push(format!("end {stream:?}")),
                Response::MultiDone { id: 3, main, aside } => {
                    assert_eq!((main.generated, aside.generated), (2, 1));
                    break;
                }
                other => panic!("unexpected {other:?}"),
            }
        }
        assert_eq!(
            seen,
            ["Main:m1", "Aside:a1", "end Aside", "Main:m2", "end Main"]
        );
        c.finish();
    }

    #[test]
    fn a_cancel_stops_a_multiplexed_run_and_returns_both_stats() {
        let mut c = start(Box::new(MultiEngine));
        c.handshake();
        c.send(&multi_req(6, "spin"));
        assert!(matches!(c.resp(), Response::StreamEvent { id: 6, .. }));
        c.send(&Request::Cancel { id: 6 });
        loop {
            match c.resp() {
                Response::StreamEvent { .. } => {}
                Response::MultiDone { id: 6, main, aside } => {
                    assert!(main.interrupted && aside.interrupted);
                    assert_eq!((main.generated, aside.generated), (7, 8));
                    break;
                }
                other => panic!("unexpected {other:?}"),
            }
        }
        c.send(&generate(7));
        let (text, last) = c.drain();
        assert_eq!(text, "main");
        assert!(matches!(last, Response::Done { id: 7, .. }));
        c.finish();
    }

    #[test]
    fn a_batch_tags_slots_and_answers_one_result_per_prompt_in_order() {
        let mut c = start(Box::new(MultiEngine));
        c.handshake();
        c.send(&Request::GenerateBatch {
            id: 2,
            prompts: vec!["x".into(), "bad".into(), "z".into()],
            opts: GenerationOptions::default(),
        });
        let mut slots = Vec::new();
        let results = loop {
            match c.resp() {
                Response::SlotEvent {
                    id: 2,
                    slot,
                    event: EngineEvent::Text(t),
                } => slots.push((slot, t)),
                Response::BatchDone { id: 2, results } => break results,
                other => panic!("unexpected {other:?}"),
            }
        };
        assert_eq!(
            slots,
            [(2, "z".to_string()), (1, "bad".into()), (0, "x".into())]
        );
        assert_eq!(results.len(), 3);
        assert!(matches!(&results[0], Ok((t, _)) if t == "r:x"));
        assert!(matches!(&results[1], Err(e) if e.to_string().contains("slot refused")));
        assert!(matches!(&results[2], Ok((t, _)) if t == "r:z"));
        c.finish();
    }

    #[test]
    fn an_unsupported_engine_answers_batch_and_multiplexed_with_unsupported() {
        let mut c = start(Box::new(EchoEngine::new(4096)));
        c.handshake();
        c.send(&Request::GenerateBatch {
            id: 2,
            prompts: vec!["x".into()],
            opts: GenerationOptions::default(),
        });
        assert!(
            matches!(c.resp(), Response::Failed { id: Some(2), ref error } if error.is_unsupported())
        );
        c.send(&multi_req(3, "go"));
        assert!(
            matches!(c.resp(), Response::Failed { id: Some(3), ref error } if error.is_unsupported())
        );
        c.send(&Request::GenerateBatch {
            id: 0,
            prompts: vec![],
            opts: GenerationOptions::default(),
        });
        assert!(matches!(c.resp(), Response::Failed { id: Some(0), .. }));
        c.finish();
    }

    /// A session that is a counter and a system prompt, with handles, steering
    /// and vision; `kv_reuse_probe` reads the state back (`live` is the
    /// counter, `common` the system length).
    #[derive(Debug, Default)]
    struct StateEngine {
        n: u64,
        system: String,
        snaps: std::collections::HashMap<u64, (u64, String)>,
        next: u64,
        steering: Option<f32>,
        vision_log: Arc<Mutex<Vec<String>>>,
    }
    impl Engine for StateEngine {
        fn generate(
            &mut self,
            _p: Prompt<'_>,
            _o: &GenerationOptions,
            _i: &dyn Fn() -> bool,
            _g: &dyn Fn() -> bool,
            _e: &mut dyn FnMut(EngineEvent),
        ) -> Result<GenerationStats, EngineError> {
            Ok(GenerationStats::default())
        }
        fn ctx_size(&self) -> i32 {
            1
        }
        fn warm_reset(&mut self, system: &str) -> Result<(), EngineError> {
            self.n = 0;
            self.system = system.to_string();
            Ok(())
        }
        fn warm_append(&mut self, _text: Option<&str>) -> Result<(), EngineError> {
            self.n += 1;
            Ok(())
        }
        fn kv_reuse_probe(&mut self, _t: &str, _k: ThinkMode) -> Option<KvReuse> {
            Some(KvReuse {
                live: i32::try_from(self.n).unwrap(),
                common: i32::try_from(self.system.len()).unwrap(),
            })
        }
        fn supports_handles(&self) -> bool {
            true
        }
        fn snapshot_handle(&mut self) -> Result<u64, EngineError> {
            self.next += 1;
            self.snaps.insert(self.next, (self.n, self.system.clone()));
            Ok(self.next)
        }
        fn restore_handle(&mut self, handle: u64) -> Result<(), EngineError> {
            let (n, system) = self
                .snaps
                .get(&handle)
                .cloned()
                .ok_or_else(|| EngineError::new("unknown handle"))?;
            self.n = n;
            self.system = system;
            Ok(())
        }
        fn drop_handle(&mut self, handle: u64) {
            self.snaps.remove(&handle);
        }
        fn steering_ffn(&self) -> Option<f32> {
            self.steering
        }
        fn set_steering_ffn(&mut self, scale: f32) -> Result<(), EngineError> {
            if scale < 0.0 {
                return Err(EngineError::new("negative scale"));
            }
            self.steering = Some(scale);
            Ok(())
        }
        fn set_steering_direction(
            &mut self,
            file: &std::path::Path,
            ffn: f32,
        ) -> Result<(), EngineError> {
            if !file.to_string_lossy().ends_with(".vec") {
                return Err(EngineError::new("not a vector file"));
            }
            self.steering = Some(ffn);
            Ok(())
        }
        fn has_vision(&self) -> bool {
            true
        }
        fn vision_encode_file(
            &mut self,
            path: &str,
        ) -> Result<engine_api::engine::VisionEmbedding, EngineError> {
            if path.rsplit('.').next() == Some("bad") {
                return Err(EngineError::new("cannot decode image"));
            }
            let mut e = engine_api::engine::VisionEmbedding::opaque(0, 9);
            e.fingerprint = [u8::try_from(path.len()).unwrap(); 32];
            Ok(e)
        }
        fn set_pending_images(&mut self, images: Vec<(String, engine_api::engine::VisionImage)>) {
            let mut log = self.vision_log.lock().unwrap();
            for (section, img) in images {
                log.push(format!("{section}:{}", img.embedding.token_count));
            }
        }
    }

    fn probe(c: &mut Client) -> (i32, i32) {
        c.send(&Request::KvReuseProbe {
            transcript: String::new(),
            think: ThinkMode::default(),
        });
        match c.resp() {
            Response::Probe(Some(k)) => (k.live, k.common),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn caps_report_handles_and_steering_from_the_engine() {
        let e = StateEngine {
            steering: Some(0.25),
            ..StateEngine::default()
        };
        let c = start(Box::new(e));
        assert!(matches!(c.resp(), Response::Hello(_)));
        match c.resp() {
            Response::Ready(caps) => {
                assert!(caps.supports_handles);
                assert_eq!(caps.steering_ffn, Some(0.25));
            }
            other => panic!("unexpected {other:?}"),
        }
        c.finish();
        let c = start(Box::new(EchoEngine::new(4096)));
        assert!(matches!(c.resp(), Response::Hello(_)));
        match c.resp() {
            Response::Ready(caps) => {
                assert!(!caps.supports_handles);
                assert_eq!(caps.steering_ffn, None);
            }
            other => panic!("unexpected {other:?}"),
        }
        c.finish();
    }

    #[test]
    fn steering_setters_answer_ack_or_the_engines_refusal() {
        let mut c = start(Box::new(StateEngine::default()));
        c.handshake();
        c.send(&Request::SetSteeringFfn { scale: 1.5 });
        assert!(matches!(c.resp(), Response::Ack));
        c.send(&Request::SetSteeringFfn { scale: -1.0 });
        assert!(
            matches!(c.resp(), Response::Failed { ref error, .. } if error.to_string().contains("negative"))
        );
        c.send(&Request::SetSteeringDirection {
            file: "/x/a.vec".into(),
            ffn: 2.0,
        });
        assert!(matches!(c.resp(), Response::Ack));
        c.send(&Request::SetSteeringDirection {
            file: "/x/a.txt".into(),
            ffn: 2.0,
        });
        assert!(
            matches!(c.resp(), Response::Failed { ref error, .. } if error.to_string().contains("not a vector"))
        );
        c.finish();
    }

    #[test]
    fn steering_on_an_engine_without_it_is_refused() {
        let mut c = start(Box::new(EchoEngine::new(4096)));
        c.handshake();
        c.send(&Request::SetSteeringFfn { scale: 1.0 });
        assert!(matches!(c.resp(), Response::Failed { .. }));
        c.finish();
    }

    #[test]
    fn vision_encode_returns_an_id_and_pending_images_accept_it_but_not_a_stranger() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut c = start(Box::new(StateEngine {
            vision_log: log.clone(),
            ..StateEngine::default()
        }));
        c.handshake();
        c.send(&Request::VisionEncodeFile {
            path: "/a.png".into(),
        });
        let Response::Vision { id, tokens } = c.resp() else {
            panic!("expected Vision")
        };
        assert_eq!(tokens, 9);
        c.send(&Request::VisionEncodeFile {
            path: "/b.bad".into(),
        });
        assert!(matches!(c.resp(), Response::Failed { .. }));
        c.send(&Request::SetPendingImages {
            images: vec![("sec".into(), id)],
        });
        assert!(matches!(c.resp(), Response::Ack));
        assert_eq!(*log.lock().unwrap(), vec!["sec:9".to_string()]);
        c.send(&Request::SetPendingImages {
            images: vec![("sec".into(), id), ("other".into(), id ^ 0xFFFF_0000)],
        });
        assert!(
            matches!(c.resp(), Response::Failed { ref error, .. } if error.to_string().contains("unknown image"))
        );
        assert_eq!(
            log.lock().unwrap().len(),
            1,
            "a refused set installs nothing"
        );
        c.finish();
    }

    #[test]
    fn snapshot_mutate_restore_returns_the_session_to_the_snapshot() {
        let mut c = start(Box::new(StateEngine::default()));
        c.handshake();
        c.send(&Request::WarmReset {
            system: "abc".into(),
        });
        assert!(matches!(c.resp(), Response::Ack));
        c.send(&Request::WarmAppend { text: None });
        assert!(matches!(c.resp(), Response::Ack));
        c.send(&Request::SnapshotKv);
        let Response::Handle(h) = c.resp() else {
            panic!("expected Handle")
        };
        for _ in 0..3 {
            c.send(&Request::WarmAppend { text: None });
            assert!(matches!(c.resp(), Response::Ack));
        }
        assert_eq!(probe(&mut c), (4, 3));
        c.send(&Request::RestoreKv { handle: h });
        assert!(matches!(c.resp(), Response::Ack));
        assert_eq!(probe(&mut c), (1, 3));
        c.finish();
    }

    #[test]
    fn reset_and_load_leaves_exactly_the_restored_state_and_the_new_system() {
        let mut c = start(Box::new(StateEngine::default()));
        c.handshake();
        c.send(&Request::WarmReset {
            system: "abc".into(),
        });
        c.resp();
        c.send(&Request::WarmAppend { text: None });
        c.resp();
        c.send(&Request::SnapshotKv);
        let Response::Handle(h) = c.resp() else {
            panic!("expected Handle")
        };
        c.send(&Request::WarmAppend { text: None });
        c.resp();
        c.send(&Request::ResetAndLoad {
            system: "new-system".into(),
            handle: h,
        });
        assert!(matches!(c.resp(), Response::Ack));
        // The restored snapshot carries its own counter and system.
        assert_eq!(probe(&mut c), (1, 3));
        c.send(&Request::ResetAndLoad {
            system: "x".into(),
            handle: 999,
        });
        assert!(matches!(c.resp(), Response::Failed { .. }));
        c.finish();
    }

    #[test]
    fn a_dropped_handle_cannot_be_restored_and_handles_are_unsupported_by_default() {
        let mut c = start(Box::new(StateEngine::default()));
        c.handshake();
        c.send(&Request::SnapshotKv);
        let Response::Handle(h) = c.resp() else {
            panic!("expected Handle")
        };
        c.send(&Request::DropKv { handle: h });
        assert!(matches!(c.resp(), Response::Ack));
        c.send(&Request::RestoreKv { handle: h });
        assert!(matches!(c.resp(), Response::Failed { .. }));
        c.finish();

        let mut c = start(Box::new(EchoEngine::new(4096)));
        c.handshake();
        c.send(&Request::SnapshotKv);
        assert!(matches!(c.resp(), Response::Failed { ref error, .. } if error.is_unsupported()));
        c.finish();
    }
}
