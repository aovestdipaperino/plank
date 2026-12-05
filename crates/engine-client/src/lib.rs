//! [`PluginEngine`]: an [`Engine`] whose inference runs in another process,
//! reached over the engine plugin protocol (`crates/engine-protocol`) on a
//! pair of byte streams, normally a child's stdin and stdout.
//!
//! One request is in flight at a time: the connection sits behind a `Mutex`
//! because `count_tokens(&self, ..)` must write a request and read its reply,
//! and every other call locks it too. That also serializes generations, which
//! the host relies on (it remembers only the latest cancelled id). Generation
//! ids start at 1; the host reserves 0 for `WarmSync` events.
//!
//! A [`PluginEngine::with_respawn`] engine replaces a crashed plugin, at
//! most [`MAX_RESPAWNS`] times in its life and never twice in a row without
//! a completed request in between; see that function. A respawn that only an
//! error-less call (`count_tokens`, `sync_to_prefix`, ...) met is reported
//! by the next `warm_*`, KV or `set_kv` call, once, as a crashed error; the
//! next `generate` just runs, cold, on the fresh process.
//!
//! The `greedy` argument of `generate` is ignored: the host derives greedy
//! sampling itself from the stream, so nothing about it crosses the pipe.

use std::collections::HashSet;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use engine_api::decide::{Question, RawVerdict};
use engine_api::engine::{
    AsideStream, Engine, EngineError, EngineEvent, GenerationOptions, GenerationStats, KvReuse,
    Prompt, ThinkMode, VisionEmbedding, VisionImage,
};
use engine_api::kvcache::KVCache;
use engine_protocol::PROTOCOL_VERSION;
use engine_protocol::frame::{Kind, MAX_FRAME, read_frame, read_json, write_frame, write_json};
use engine_protocol::msg::{Caps, Hello, KV_SIGNATURE, Request, Response};

/// Respawns allowed over an engine's lifetime.
const MAX_RESPAWNS: usize = 3;

/// A handle core sees is `(epoch << HANDLE_EPOCH_SHIFT) | plugin_id`: the
/// plugin numbers its handles from scratch in every process, so the epoch
/// (bumped at each respawn) keeps a stale handle from matching a fresh one.
const HANDLE_EPOCH_SHIFT: u32 = 48;
const HANDLE_ID_MASK: u64 = (1 << HANDLE_EPOCH_SHIFT) - 1;
/// The epoch has the 16 bits above the id.
const HANDLE_EPOCH_MASK: u64 = (1 << (64 - HANDLE_EPOCH_SHIFT)) - 1;

/// The next epoch, unique across every `PluginEngine` in the process, so a
/// handle from an engine that was dropped (a GPU-yield reopen builds a new
/// one) can never name a fresh engine's state. Starts at 1.
fn next_epoch() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed) & HANDLE_EPOCH_MASK
}

/// How often `generate` polls `interrupt()` while no message arrives.
const POLL: Duration = Duration::from_millis(25);

/// How long dropping a [`PluginEngine`] waits for its plugin to exit after
/// `Shutdown` and the close of its stdin, before killing it. A model's
/// teardown takes a moment; a plugin that hangs must not hang plank's exit.
pub const DROP_WAIT: Duration = Duration::from_secs(10);

/// How often that wait polls the child.
const DROP_POLL: Duration = Duration::from_millis(10);

/// What the reader thread hands the caller.
enum Msg {
    Resp(Response),
    /// The raw frame that follows a `Response::KvFollows`.
    Kv(Vec<u8>),
    /// The response stream ended or broke; the reader has stopped.
    Closed(String),
}

/// The request side of the connection plus the reader thread's channel.
struct Conn {
    writer: Box<dyn Write + Send>,
    rx: Receiver<Msg>,
    next_id: u64,
    /// Whether this connection was built with respawn, which stays true
    /// after the engine gives up so its errors keep reporting a crash.
    was_respawnable: bool,
    /// Why the connection is gone, once it is; every later call reports it.
    dead: Option<String>,
    /// The process behind the streams, killed and reaped when replaced.
    child: Option<Child>,
    /// How to replace a crashed process; `None` without respawn, or once
    /// the engine has failed for good.
    respawn: Option<Respawn>,
    /// A respawn happened that no fallible call has reported yet (a call
    /// without an error channel met the crash). The next fallible call
    /// returns a crashed error once, so the core learns the session is gone.
    unreported: bool,
    /// The last think mode sent, replayed on a replacement process.
    think: Option<ThinkMode>,
    /// The last trusted system prefix length sent, replayed likewise.
    trusted_prefix: Option<usize>,
    /// The last steering direction set (file, FFN scale), replayed likewise.
    steer_dir: Option<(String, f32)>,
    /// The last FFN steering scale set, replayed after the direction.
    steer_ffn: Option<f32>,
    /// Handles the current process issued and has not been told to drop.
    /// A respawn empties it: a handle names state in the dead process.
    handles: HashSet<u64>,
    /// How many times the process was replaced; the high bits of every
    /// handle handed out.
    epoch: u64,
}

impl Conn {
    /// The handle core sees for a plugin-issued number.
    fn wrap_handle(&self, id: u64) -> Result<u64, EngineError> {
        if id > HANDLE_ID_MASK {
            return Err(EngineError::new(
                "the plugin issued a handle that does not fit 48 bits",
            ));
        }
        Ok((self.epoch << HANDLE_EPOCH_SHIFT) | id)
    }

    /// The plugin-side number of a handle core holds, or `None` when it
    /// belongs to an earlier process or is not live.
    fn live_handle(&self, handle: u64) -> Option<u64> {
        let id = handle & HANDLE_ID_MASK;
        (handle >> HANDLE_EPOCH_SHIFT == self.epoch && self.handles.contains(&id)).then_some(id)
    }
}

/// The two ends of a connection to a plugin process, as a spawn closure
/// hands them over.
pub struct Link {
    reader: Box<dyn Read + Send>,
    writer: Box<dyn Write + Send>,
    child: Option<Child>,
}

impl std::fmt::Debug for Link {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Link")
            .field("child", &self.child.as_ref().map(Child::id))
            .finish_non_exhaustive()
    }
}

impl Link {
    /// The child's process id, when the link owns a child.
    #[must_use]
    pub fn pid(&self) -> Option<u32> {
        self.child.as_ref().map(Child::id)
    }

    /// A link over `r` (the plugin's responses) and `w` (its requests), with
    /// no child process to manage.
    pub fn from_streams<R, W>(r: R, w: W) -> Self
    where
        R: Read + Send + 'static,
        W: Write + Send + 'static,
    {
        Self {
            reader: Box::new(r),
            writer: Box::new(w),
            child: None,
        }
    }

    /// Starts `cmd` with piped stdin and stdout, as
    /// [`PluginEngine::spawn_command`] does; the child is reaped with the
    /// link's connection (see the engine's drop).
    ///
    /// # Errors
    /// The program cannot be started or its pipes were not created.
    pub fn from_command(mut cmd: Command) -> Result<Self, EngineError> {
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| {
                EngineError::new(format!(
                    "cannot start engine plugin {}: {e}",
                    Path::new(cmd.get_program()).display()
                ))
            })?;
        let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(EngineError::new("engine plugin pipes were not created"));
        };
        Ok(Self {
            reader: Box::new(stdout),
            writer: Box::new(stdin),
            child: Some(child),
        })
    }
}

/// Yields a fresh [`Link`] each time it is called.
pub type SpawnFn = Box<dyn Fn() -> Result<Link, EngineError> + Send + Sync>;

/// Called with the one line to show when a crashed plugin was replaced.
pub type CrashNote = Box<dyn Fn(&str) + Send + Sync>;

/// The line [`CrashNote`] gets after a respawn.
pub const RESTART_NOTE: &str = "engine plugin restarted";

struct Respawn {
    spawn: SpawnFn,
    expect_syntax: String,
    note: CrashNote,
    /// The first handshake's capabilities, which a replacement must match.
    caps: Option<Caps>,
    /// Respawns done so far, against [`MAX_RESPAWNS`].
    done: usize,
    /// The current process crashed or was started without having answered
    /// anything yet; another crash in that state is a crash loop, so the
    /// engine fails for good instead of respawning again.
    unproven: bool,
}

/// The capabilities a respawned plugin must keep: the ones `PluginEngine`
/// answers from the first handshake.
fn same_caps(a: &Caps, b: &Caps) -> bool {
    a.ctx_size == b.ctx_size
        && a.wants_structured == b.wants_structured
        && a.emits_think_tags == b.emits_think_tags
        && a.kv_truncates_exactly == b.kv_truncates_exactly
        && a.splits_system_tail == b.splits_system_tail
        && a.kv_variant == b.kv_variant
        && a.has_vision == b.has_vision
        && a.supports_handles == b.supports_handles
        && a.steering_ffn.is_some() == b.steering_ffn.is_some()
}

fn kill_and_reap(child: &mut Option<Child>) {
    if let Some(mut c) = child.take() {
        let _ = c.kill();
        let _ = c.wait();
    }
}

/// Waits up to `bound` for `child` to exit on its own, polling `try_wait`,
/// then kills and reaps it. Either way it is reaped when this returns.
fn reap_within(child: &mut Option<Child>, bound: Duration) {
    let Some(c) = child.as_mut() else {
        return;
    };
    let deadline = Instant::now() + bound;
    loop {
        match c.try_wait() {
            Ok(Some(_)) => {
                *child = None;
                return;
            }
            Ok(None) if Instant::now() < deadline => std::thread::sleep(DROP_POLL),
            // Timed out, or the status cannot be read: kill to be sure.
            _ => break,
        }
    }
    kill_and_reap(child);
}

fn exited(why: &str) -> EngineError {
    EngineError::new(format!("engine plugin exited: {why}"))
}

fn unexpected(what: &str, resp: &Response) -> EngineError {
    EngineError::new(format!(
        "engine plugin sent an unexpected reply to {what}: {resp:?}"
    ))
}

/// The wire carries paths as strings, and a lossy conversion would name a
/// different file than the caller meant, so a non-UTF-8 path is refused.
fn utf8_kv_path(path: &Path) -> Result<String, EngineError> {
    path.to_str().map(str::to_owned).ok_or_else(|| {
        EngineError::new(format!(
            "kv path {} is not valid UTF-8 and cannot be sent to the engine plugin",
            path.display()
        ))
    })
}

impl Conn {
    /// The exit error: marked as a crash once the engine can respawn, and
    /// also after it has given up (that is a crash that stayed fatal).
    fn exit_err(&self, why: &str, extra: &str) -> EngineError {
        let message = format!("engine plugin exited: {why}{extra}");
        if self.was_respawnable {
            EngineError::crashed(message)
        } else {
            EngineError::new(message)
        }
    }

    fn fail(&mut self, why: String) -> EngineError {
        if self.dead.is_some() {
            return self.exit_err(&why, "");
        }
        // `None` is a respawn that worked: the connection is alive again.
        let failed = self.try_respawn();
        let err = self.exit_err(&why, failed.as_deref().unwrap_or_default());
        if failed.is_some() {
            self.dead = Some(why);
        }
        err
    }

    /// Replaces the dead process once, if allowed. `None` when it was; else
    /// the text to append to the call's error.
    fn try_respawn(&mut self) -> Option<String> {
        let Some(mut rs) = self.respawn.take() else {
            return Some(String::new());
        };
        kill_and_reap(&mut self.child);
        if rs.done >= MAX_RESPAWNS {
            return Some(format!(
                "; not restarted again: {MAX_RESPAWNS} restarts already used"
            ));
        }
        if rs.unproven {
            return Some("; not restarted again: the last restart crashed at once".into());
        }
        match (rs.spawn)().and_then(|link| connect(link, &rs.expect_syntax)) {
            Ok((mut fresh, caps, _)) if rs.caps.as_ref().is_some_and(|c| !same_caps(c, &caps)) => {
                kill_and_reap(&mut fresh.child);
                Some("; restart failed: the new plugin reports different capabilities".into())
            }
            Ok((mut fresh, _, _)) => {
                // Configuration the core sent once at setup is not session
                // work: put it back before any request is served.
                let replay = self
                    .think
                    .map(|mode| Request::SetThinkMode { mode })
                    .into_iter()
                    .chain(
                        self.trusted_prefix
                            .map(|len| Request::SetTrustedSystemPrefix { len }),
                    )
                    .chain(
                        self.steer_dir
                            .clone()
                            .map(|(file, ffn)| Request::SetSteeringDirection { file, ffn }),
                    )
                    .chain(
                        self.steer_ffn
                            .map(|scale| Request::SetSteeringFfn { scale }),
                    );
                for req in replay {
                    if !matches!(fresh.call(&req), Ok(Response::Ack)) {
                        kill_and_reap(&mut fresh.child);
                        return Some(
                            "; restart failed: the new plugin refused the replayed settings".into(),
                        );
                    }
                }
                // Dropping the old receiver ends the old reader thread at
                // its next send, so none of its frames reach the new link.
                self.writer = fresh.writer;
                self.rx = fresh.rx;
                self.child = fresh.child;
                self.handles.clear();
                self.epoch = next_epoch();
                rs.unproven = true;
                rs.done += 1;
                self.unreported = true;
                (rs.note)(RESTART_NOTE);
                self.respawn = Some(rs);
                None
            }
            Err(e) => Some(format!("; restart failed: {e}")),
        }
    }

    /// Fails once with a crashed error if a respawn has gone unreported.
    fn take_unreported(&mut self) -> Result<(), EngineError> {
        if std::mem::take(&mut self.unreported) {
            return Err(EngineError::crashed(
                "engine plugin exited and was restarted since the last call; its session is empty",
            ));
        }
        Ok(())
    }

    /// Clears the unreported mark when `r` is itself the crash report.
    fn reported<T>(&mut self, r: Result<T, EngineError>) -> Result<T, EngineError> {
        if r.as_ref().is_err_and(EngineError::is_crashed) {
            self.unreported = false;
        }
        r
    }

    /// The current process completed a request: it is proven.
    fn mark_alive(&mut self) {
        if let Some(rs) = &mut self.respawn {
            rs.unproven = false;
        }
    }

    fn check_alive(&self) -> Result<(), EngineError> {
        self.dead
            .as_deref()
            .map_or(Ok(()), |why| Err(self.exit_err(why, "")))
    }

    fn send(&mut self, req: &Request) -> Result<(), EngineError> {
        self.check_alive()?;
        write_json(&mut self.writer, req).map_err(|e| self.fail(format!("write failed: {e}")))
    }

    /// The next message; `Closed` and a gone reader become the exit error.
    fn recv(&mut self) -> Result<Msg, EngineError> {
        self.check_alive()?;
        match self.rx.recv() {
            Ok(Msg::Closed(why)) => Err(self.fail(why)),
            Ok(m) => Ok(m),
            Err(_) => Err(self.fail("connection closed".into())),
        }
    }

    /// The next response that is not leftover generation traffic.
    fn reply(&mut self) -> Result<Response, EngineError> {
        loop {
            match self.recv()? {
                Msg::Resp(Response::Event { .. } | Response::Done { .. }) => {}
                Msg::Resp(Response::Failed { error, .. }) => return Err(error),
                Msg::Resp(r) => {
                    self.mark_alive();
                    return Ok(r);
                }
                Msg::Kv(_) => {
                    return Err(self.fail("a raw frame arrived without KvFollows".into()));
                }
                Msg::Closed(_) => unreachable!("recv maps Closed to an error"),
            }
        }
    }

    fn call(&mut self, req: &Request) -> Result<Response, EngineError> {
        self.send(req)?;
        self.reply()
    }
}

fn reader_loop(mut r: impl Read, tx: &mpsc::Sender<Msg>) {
    loop {
        let msg = match read_json::<Response>(&mut r) {
            Ok(Some(Response::KvFollows)) => {
                if tx.send(Msg::Resp(Response::KvFollows)).is_err() {
                    return;
                }
                match read_frame(&mut r) {
                    Ok(Some((Kind::Raw, bytes))) => Msg::Kv(bytes),
                    Ok(Some((kind, _))) => Msg::Closed(format!(
                        "expected a raw frame after KvFollows, got {kind:?}"
                    )),
                    Ok(None) => Msg::Closed("end of stream before the KV frame".into()),
                    Err(e) => Msg::Closed(format!("read failed: {e}")),
                }
            }
            Ok(Some(r)) => Msg::Resp(r),
            Ok(None) => Msg::Closed("end of stream".into()),
            Err(e) => Msg::Closed(format!("read failed: {e}")),
        };
        let stop = matches!(msg, Msg::Closed(_));
        if tx.send(msg).is_err() || stop {
            return;
        }
    }
}

/// Reads one handshake message; EOF and errors are the exit error.
fn handshake_msg(r: &mut impl Read) -> Result<Response, EngineError> {
    match read_json::<Response>(r) {
        Ok(Some(Response::Failed { error, .. })) => Err(error),
        Ok(Some(resp)) => Ok(resp),
        Ok(None) => Err(exited("end of stream during the handshake")),
        Err(e) => Err(exited(&format!("handshake read failed: {e}"))),
    }
}

fn check_hello(hello: &Hello, expect_syntax: &str) -> Result<(), EngineError> {
    if hello.protocol != PROTOCOL_VERSION {
        return Err(EngineError::new(format!(
            "engine plugin {} speaks protocol {}, plank speaks {PROTOCOL_VERSION}",
            hello.plugin, hello.protocol
        )));
    }
    if hello.syntax_id != expect_syntax {
        return Err(EngineError::new(format!(
            "engine plugin {} speaks tool syntax {:?}, expected {expect_syntax:?}",
            hello.plugin, hello.syntax_id
        )));
    }
    if hello.trace_stream_version != trace_stream::VERSION {
        return Err(EngineError::new(format!(
            "engine plugin {} was built against trace-stream {}, plank has {}",
            hello.plugin,
            hello.trace_stream_version,
            trace_stream::VERSION
        )));
    }
    Ok(())
}

/// The file, under the plank home, that a plank-spawned engine host's stderr
/// is appended to.
pub const ENGINE_HOST_LOG: &str = "engine-host.log";

/// Opens [`ENGINE_HOST_LOG`] under `plank_home` for appending, creating the
/// directory and the file as needed.
///
/// # Errors
/// The directory cannot be created or the file cannot be opened.
pub fn engine_host_log_in(plank_home: &Path) -> std::io::Result<std::fs::File> {
    std::fs::create_dir_all(plank_home)?;
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(plank_home.join(ENGINE_HOST_LOG))
}

/// An [`Engine`] served by another process over the engine plugin protocol.
pub struct PluginEngine {
    conn: Mutex<Conn>,
    caps: Caps,
    plugin: String,
    /// The FFN steering scale in force, kept outside `conn` so the `&self`
    /// getter never waits behind a running generation.
    steering: Mutex<Option<f32>>,
    /// Built with a respawn factory ([`Self::with_respawn`]): such an engine
    /// can be dropped to free the GPU and built again the same way. Outside
    /// `conn` so asking never waits behind a generation.
    releasable: bool,
    /// How long `drop` waits for the plugin to exit before killing it.
    drop_wait: Duration,
}

impl std::fmt::Debug for PluginEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PluginEngine")
            .field("plugin", &self.plugin)
            .field("ctx_size", &self.caps.ctx_size)
            .finish_non_exhaustive()
    }
}

/// Reads the handshake from `link`, kills its child if that fails, and
/// starts the reader thread.
fn connect(mut link: Link, expect_syntax: &str) -> Result<(Conn, Caps, String), EngineError> {
    let shake = (|| {
        let hello = match handshake_msg(&mut link.reader)? {
            Response::Hello(h) => h,
            other => return Err(unexpected("the handshake", &other)),
        };
        check_hello(&hello, expect_syntax)?;
        let caps = match handshake_msg(&mut link.reader)? {
            Response::Ready(c) => c,
            other => return Err(unexpected("the handshake", &other)),
        };
        Ok((hello.plugin, caps))
    })();
    let (plugin, caps) = match shake {
        Ok(v) => v,
        Err(e) => {
            kill_and_reap(&mut link.child);
            return Err(e);
        }
    };
    let (tx, rx) = mpsc::channel();
    let reader = link.reader;
    std::thread::spawn(move || reader_loop(reader, &tx));
    let conn = Conn {
        writer: link.writer,
        rx,
        next_id: 1,
        was_respawnable: false,
        dead: None,
        child: link.child,
        respawn: None,
        unreported: false,
        think: None,
        trusted_prefix: None,
        steer_dir: None,
        steer_ffn: None,
        handles: HashSet::new(),
        epoch: next_epoch(),
    };
    Ok((conn, caps, plugin))
}

impl PluginEngine {
    /// Connects over `r` (the plugin's responses) and `w` (its requests):
    /// reads `Hello` and `Ready`, then hands `r` to a reader thread.
    ///
    /// # Errors
    /// A protocol version other than [`PROTOCOL_VERSION`], a `syntax_id`
    /// other than `expect_syntax`, a `trace_stream_version` other than
    /// [`trace_stream::VERSION`], a plugin that fails or exits during the
    /// handshake, or one that sends anything but `Hello` then `Ready`.
    pub fn from_streams<R, W>(r: R, w: W, expect_syntax: &str) -> Result<Self, EngineError>
    where
        R: Read + Send + 'static,
        W: Write + Send + 'static,
    {
        Self::from_link(Link::from_streams(r, w), expect_syntax, None)
    }

    fn from_link(
        link: Link,
        expect_syntax: &str,
        respawn: Option<Respawn>,
    ) -> Result<Self, EngineError> {
        let (mut conn, caps, plugin) = connect(link, expect_syntax)?;
        let releasable = respawn.is_some();
        conn.was_respawnable = releasable;
        conn.respawn = respawn;
        if let Some(rs) = &mut conn.respawn {
            rs.caps = Some(caps.clone());
        }
        Ok(Self {
            conn: Mutex::new(conn),
            steering: Mutex::new(caps.steering_ffn),
            caps,
            plugin,
            releasable,
            drop_wait: DROP_WAIT,
        })
    }

    /// An engine that replaces its plugin process when it crashes. `spawn`
    /// yields the first connection now and a fresh one after each crash;
    /// every one is handshaken the same way (`expect_syntax`, the
    /// trace-stream version).
    ///
    /// When a request meets a broken pipe or EOF, the dead process is
    /// killed, `spawn` is called once and its handshake redone, `crash_note`
    /// gets [`RESTART_NOTE`], and the failed call returns an error for which
    /// [`EngineError::is_crashed`] is true; nothing is replayed. The next
    /// call runs on the fresh process, whose session is empty; the last
    /// think mode and trusted system prefix are replayed onto it first. A
    /// respawn only an error-less call met is reported once by the next
    /// `warm_*` or KV call, while `generate` simply runs cold. A crash before the fresh process has
    /// answered anything, or a `spawn` or handshake that fails, leaves the
    /// engine failed for good: every call reports a crash and nothing is
    /// spawned again. A clean shutdown at drop never respawns.
    ///
    /// Only an engine built here answers `true` to
    /// [`Engine::can_release_gpu`]: dropping it ends the process, and
    /// building it again through the same kind of factory brings it back.
    ///
    /// # Errors
    /// As [`Self::from_streams`] for the first connection, or its `spawn`.
    pub fn with_respawn(
        spawn: SpawnFn,
        expect_syntax: &str,
        crash_note: CrashNote,
    ) -> Result<Self, EngineError> {
        let link = spawn()?;
        let respawn = Respawn {
            spawn,
            expect_syntax: expect_syntax.to_string(),
            note: crash_note,
            caps: None,
            done: 0,
            unproven: false,
        };
        Self::from_link(link, expect_syntax, Some(respawn))
    }

    /// Starts `program` with piped stdin and stdout and connects to it. The
    /// child is killed and reaped here when the handshake fails. When the
    /// engine drops it is sent `Shutdown` and its stdin is closed, and the drop
    /// waits up to [`DROP_WAIT`] for it to exit before killing it; either way
    /// it is reaped by the time the drop returns.
    ///
    /// # Errors
    /// The program cannot be started, or [`Self::from_streams`] fails.
    pub fn spawn(
        program: &Path,
        args: &[String],
        expect_syntax: &str,
    ) -> Result<Self, EngineError> {
        let mut cmd = Command::new(program);
        cmd.args(args);
        Self::spawn_command(cmd, expect_syntax)
    }

    /// [`Self::spawn`] over a caller-built `cmd`, whose stderr, environment,
    /// working directory and process group are left as the caller set them;
    /// stdin and stdout are always replaced by the protocol pipes.
    ///
    /// # Errors
    /// As [`Self::spawn`].
    pub fn spawn_command(cmd: Command, expect_syntax: &str) -> Result<Self, EngineError> {
        Self::from_link(Link::from_command(cmd)?, expect_syntax, None)
    }

    fn lock(&self) -> Result<MutexGuard<'_, Conn>, EngineError> {
        self.conn
            .lock()
            .map_err(|_| EngineError::new("engine plugin connection poisoned"))
    }

    /// One request and its reply.
    fn call(&self, req: &Request) -> Result<Response, EngineError> {
        self.lock()?.call(req)
    }

    /// [`Self::call`] for a caller that passes the error on: a respawn no
    /// call has reported yet is reported first, once, before anything is
    /// sent (not used by `generate`, which proceeds cold).
    fn call_fallible(&self, req: &Request) -> Result<Response, EngineError> {
        let mut conn = self.lock()?;
        conn.take_unreported()?;
        let r = conn.call(req);
        conn.reported(r)
    }

    /// [`Self::call_ack`] for callers that drop the error.
    fn call_ack_quiet(&self, what: &str, req: &Request) -> Result<(), EngineError> {
        match self.call(req)? {
            Response::Ack => Ok(()),
            other => Err(unexpected(what, &other)),
        }
    }

    /// Sends the request `make(id)` builds and feeds each response to `on`
    /// until it returns `Some`, sending a `Cancel` once `interrupt` fires. A
    /// `Failed` for this id (or none) ends the call with its error. Shared by
    /// every generation-shaped request: they all answer under the request's
    /// own id and differ only in which responses they use.
    fn drive<T>(
        &self,
        make: impl FnOnce(u64) -> Request,
        interrupt: &dyn Fn() -> bool,
        mut on: impl FnMut(u64, Response) -> Option<T>,
    ) -> Result<T, EngineError> {
        let mut conn = self.lock()?;
        // A respawn that only an error-less call met is not worth failing a
        // generation for: the request carries the whole prompt and the fresh
        // process prefills it cold, so serve it and clear the mark.
        conn.unreported = false;
        let r = (|conn: &mut Conn| -> Result<T, EngineError> {
            let id = conn.next_id;
            conn.next_id += 1;
            conn.send(&make(id))?;
            let mut cancelled = false;
            loop {
                conn.check_alive()?;
                match conn.rx.recv_timeout(POLL) {
                    Ok(Msg::Resp(Response::Failed { id: x, error }))
                        if x.is_none_or(|x| x == id) =>
                    {
                        return Err(error);
                    }
                    Ok(Msg::Resp(resp)) => {
                        if let Some(v) = on(id, resp) {
                            conn.mark_alive();
                            return Ok(v);
                        }
                    }
                    Ok(Msg::Closed(why)) => return Err(conn.fail(why)),
                    Ok(Msg::Kv(_)) => {
                        return Err(conn.fail("a raw frame arrived without KvFollows".into()));
                    }
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => {
                        return Err(conn.fail("connection closed".into()));
                    }
                }
                if !cancelled && interrupt() {
                    cancelled = true;
                    conn.send(&Request::Cancel { id })?;
                }
            }
        })(&mut conn);
        conn.reported(r)
    }

    /// Sends the request `make(id)` builds and relays its events until `Done`
    /// or `Failed`. Shared by `generate` and the two aside tiers: all three
    /// answer with `Event`/`Done`/`Failed` under the request's own id.
    fn stream(
        &self,
        make: impl FnOnce(u64) -> Request,
        interrupt: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(EngineEvent),
    ) -> Result<GenerationStats, EngineError> {
        self.drive(make, interrupt, |id, resp| match resp {
            Response::Event { id: x, event } if x == id => {
                on_event(event);
                None
            }
            Response::Done { id: x, stats } if x == id => Some(stats),
            _ => None,
        })
    }

    /// A request answered with `Ack`.
    fn call_ack(&self, what: &str, req: &Request) -> Result<(), EngineError> {
        match self.call_fallible(req)? {
            Response::Ack => Ok(()),
            other => Err(unexpected(what, &other)),
        }
    }
}

impl Drop for PluginEngine {
    fn drop(&mut self) {
        let conn = match self.conn.get_mut() {
            Ok(c) => c,
            Err(poisoned) => poisoned.into_inner(),
        };
        // A Shutdown that meets a dead plugin must not start another one.
        conn.respawn = None;
        let _ = conn.send(&Request::Shutdown);
        // Closing its stdin says it again: a host that missed the Shutdown
        // ends at EOF.
        conn.writer = Box::new(std::io::sink());
        // The plugin frees the GPU and its model lock only as it exits, and
        // a GPU-yield cycle reopens right after this drop: wait for the exit
        // (bounded, then kill) rather than kill at once mid-teardown.
        reap_within(&mut conn.child, self.drop_wait);
    }
}

impl Engine for PluginEngine {
    fn generate(
        &mut self,
        prompt: Prompt<'_>,
        opts: &GenerationOptions,
        interrupt: &dyn Fn() -> bool,
        _greedy: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(EngineEvent),
    ) -> Result<GenerationStats, EngineError> {
        let Prompt::Flat(text) = prompt else {
            return Err(EngineError::new(
                "structured prompts are not supported by plugin engines",
            ));
        };
        self.stream(
            |id| Request::Generate {
                id,
                prompt: text.to_string(),
                opts: opts.clone(),
            },
            interrupt,
            on_event,
        )
    }

    fn generate_aside(
        &mut self,
        prompt: &str,
        opts: &GenerationOptions,
        interrupt: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(EngineEvent),
    ) -> Result<GenerationStats, EngineError> {
        if !self.caps.supports_aside {
            return Err(EngineError::unsupported());
        }
        self.stream(
            |id| Request::GenerateAside {
                id,
                prompt: prompt.to_string(),
                opts: opts.clone(),
            },
            interrupt,
            on_event,
        )
    }

    fn generate_aside_forked(
        &mut self,
        prompt: &str,
        opts: &GenerationOptions,
        interrupt: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(EngineEvent),
    ) -> Result<GenerationStats, EngineError> {
        if !self.caps.supports_forked_aside {
            return Err(EngineError::unsupported());
        }
        self.stream(
            |id| Request::GenerateAsideForked {
                id,
                prompt: prompt.to_string(),
                opts: opts.clone(),
            },
            interrupt,
            on_event,
        )
    }

    fn generate_multiplexed(
        &mut self,
        main_prompt: &str,
        aside_prompt: &str,
        opts: &GenerationOptions,
        interrupt: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(AsideStream, EngineEvent),
        on_stream_end: &mut dyn FnMut(AsideStream),
    ) -> Result<(GenerationStats, GenerationStats), EngineError> {
        if !self.caps.supports_multiplexing {
            return Err(EngineError::unsupported());
        }
        self.drive(
            |id| Request::GenerateMultiplexed {
                id,
                main_prompt: main_prompt.to_string(),
                aside_prompt: aside_prompt.to_string(),
                opts: opts.clone(),
            },
            interrupt,
            |id, resp| match resp {
                Response::StreamEvent {
                    id: x,
                    stream,
                    event,
                } if x == id => {
                    on_event(stream, event);
                    None
                }
                Response::StreamEnd { id: x, stream } if x == id => {
                    on_stream_end(stream);
                    None
                }
                Response::MultiDone {
                    id: x, main, aside, ..
                } if x == id => Some((main, aside)),
                _ => None,
            },
        )
    }

    fn generate_batch(
        &mut self,
        prompts: &[&str],
        opts: &GenerationOptions,
        interrupt: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(usize, EngineEvent),
    ) -> Option<Vec<Result<(String, GenerationStats), EngineError>>> {
        if !self.caps.supports_batch_fanout {
            return None;
        }
        let r = self.drive(
            |id| Request::GenerateBatch {
                id,
                prompts: prompts.iter().map(|p| (*p).to_string()).collect(),
                opts: opts.clone(),
            },
            interrupt,
            |id, resp| match resp {
                Response::SlotEvent { id: x, slot, event } if x == id => {
                    on_event(slot, event);
                    None
                }
                Response::BatchDone { id: x, results } if x == id => Some(results),
                _ => None,
            },
        );
        match r {
            Ok(results) => Some(results),
            // The host cannot batch after all: the caller falls back.
            Err(e) if e.is_unsupported() => None,
            // A failed link or request fails every slot the same way.
            Err(e) => Some(
                prompts
                    .iter()
                    .map(|_| Err(EngineError::new(e.to_string())))
                    .collect(),
            ),
        }
    }

    fn decide(&mut self, state: &str, question: &Question) -> Result<RawVerdict, EngineError> {
        if !self.caps.supports_decide {
            return Err(EngineError::unsupported());
        }
        match self.call_fallible(&Request::Decide {
            state: state.to_string(),
            question: question.clone(),
        })? {
            Response::Verdict(v) => Ok(v),
            other => Err(unexpected("Decide", &other)),
        }
    }

    fn count_tokens(&self, text: &str) -> i32 {
        let req = Request::CountTokens {
            text: text.to_string(),
        };
        match self.call(&req) {
            Ok(Response::Count(n)) => n,
            // No error channel here: estimate, and let the next `&mut` call
            // surface a broken connection.
            _ => i32::try_from(text.len() / 4).unwrap_or(i32::MAX),
        }
    }

    fn warm_reset(&mut self, system: &str) -> Result<(), EngineError> {
        self.call_ack(
            "WarmReset",
            &Request::WarmReset {
                system: system.to_string(),
            },
        )
    }

    fn warm_append(&mut self, text: Option<&str>) -> Result<(), EngineError> {
        self.call_ack(
            "WarmAppend",
            &Request::WarmAppend {
                text: text.map(str::to_string),
            },
        )
    }

    fn warm_append_system(&mut self, text: &str) -> Result<(), EngineError> {
        self.call_ack(
            "WarmAppendSystem",
            &Request::WarmAppendSystem {
                text: text.to_string(),
            },
        )
    }

    /// The host streams the sync's events as `Event { id: 0 }` before the
    /// final `Bool`, so this cannot use the plain request/reply path.
    fn warm_sync(&mut self, on_event: &mut dyn FnMut(EngineEvent)) -> Result<bool, EngineError> {
        let mut conn = self.lock()?;
        conn.take_unreported()?;
        let r = (|conn: &mut Conn| -> Result<bool, EngineError> {
            conn.send(&Request::WarmSync)?;
            loop {
                match conn.recv()? {
                    Msg::Resp(Response::Event { id: 0, event }) => on_event(event),
                    Msg::Resp(Response::Bool(b)) => {
                        conn.mark_alive();
                        return Ok(b);
                    }
                    Msg::Resp(Response::Failed { error, .. }) => return Err(error),
                    Msg::Resp(Response::Event { .. } | Response::Done { .. }) => {}
                    Msg::Resp(other) => return Err(unexpected("WarmSync", &other)),
                    Msg::Kv(_) => {
                        return Err(conn.fail("a raw frame arrived without KvFollows".into()));
                    }
                    Msg::Closed(_) => unreachable!("recv maps Closed to an error"),
                }
            }
        })(&mut conn);
        conn.reported(r)
    }

    // The next four have no error channel: a failure is dropped here and the
    // next fallible call reports a broken connection.
    fn sync_to_prefix(&mut self, transcript: &str) {
        let _ = self.call_ack_quiet(
            "SyncToPrefix",
            &Request::SyncToPrefix {
                transcript: transcript.to_string(),
            },
        );
    }

    fn kv_reuse_probe(&mut self, transcript: &str, think: ThinkMode) -> Option<KvReuse> {
        let req = Request::KvReuseProbe {
            transcript: transcript.to_string(),
            think,
        };
        match self.call(&req) {
            Ok(Response::Probe(p)) => p,
            _ => None,
        }
    }

    fn set_think_mode(&mut self, mode: ThinkMode) {
        if let Ok(mut conn) = self.lock() {
            conn.think = Some(mode);
        }
        let _ = self.call_ack_quiet("SetThinkMode", &Request::SetThinkMode { mode });
    }

    fn set_trusted_system_prefix(&mut self, len: usize) {
        if let Ok(mut conn) = self.lock() {
            conn.trusted_prefix = Some(len);
        }
        let _ = self.call_ack_quiet(
            "SetTrustedSystemPrefix",
            &Request::SetTrustedSystemPrefix { len },
        );
    }

    fn get_kv(&mut self) -> Option<KVCache> {
        let mut conn = self.lock().ok()?;
        match conn.call(&Request::GetKv).ok()? {
            Response::KvFollows => match conn.recv().ok()? {
                Msg::Kv(bytes) => KVCache::decode(&bytes, KV_SIGNATURE),
                _ => None,
            },
            _ => None,
        }
    }

    fn set_kv(&mut self, cache: &KVCache) -> Result<(), EngineError> {
        let blob = cache.encode(KV_SIGNATURE);
        // A `SetKv` without its raw frame ends the host's connection, so a
        // blob the frame cannot carry is refused before anything is written.
        if u32::try_from(blob.len()).map_or(true, |n| n > MAX_FRAME) {
            return Err(EngineError::new(
                "KV snapshot too large for the engine pipe",
            ));
        }
        let mut conn = self.lock()?;
        conn.take_unreported()?;
        let r = (|conn: &mut Conn| -> Result<(), EngineError> {
            conn.send(&Request::SetKv)?;
            if let Err(e) = write_frame(&mut conn.writer, Kind::Raw, &blob) {
                return Err(conn.fail(format!("write failed: {e}")));
            }
            match conn.reply()? {
                Response::Ack => Ok(()),
                other => Err(unexpected("SetKv", &other)),
            }
        })(&mut conn);
        conn.reported(r)
    }

    /// By path: the host's engine does the file IO, so no raw frame crosses
    /// the pipe and the frame limit does not apply.
    fn kv_save_to(&mut self, path: &Path, signature: &str) -> Result<bool, EngineError> {
        let path = utf8_kv_path(path)?;
        match self.call_fallible(&Request::SaveKv {
            path,
            signature: signature.to_string(),
        })? {
            Response::Saved(saved) => Ok(saved),
            other => Err(unexpected("SaveKv", &other)),
        }
    }

    fn kv_load_from(&mut self, path: &Path, signature: &str) -> Result<bool, EngineError> {
        let path = utf8_kv_path(path)?;
        match self.call_fallible(&Request::LoadKv {
            path,
            signature: signature.to_string(),
        })? {
            Response::Loaded(loaded) => Ok(loaded),
            other => Err(unexpected("LoadKv", &other)),
        }
    }

    /// True only for an engine built with a respawn factory: dropping it
    /// ends the plugin process (`Drop` waits for the exit), which frees the
    /// GPU and the model lock, and the same factory can start it again.
    fn can_release_gpu(&self) -> bool {
        self.releasable
    }

    /// The KV is the plugin's: `SaveKv`/`LoadKv` keep it off the pipe.
    fn saves_kv_by_path(&self) -> bool {
        true
    }

    fn release_session(&mut self) -> bool {
        matches!(
            self.call(&Request::ReleaseSession),
            Ok(Response::Bool(true))
        )
    }

    fn wants_structured(&self) -> bool {
        self.caps.wants_structured
    }

    fn emits_think_tags(&self) -> bool {
        self.caps.emits_think_tags
    }

    fn kv_truncates_exactly(&self) -> bool {
        self.caps.kv_truncates_exactly
    }

    fn splits_system_tail(&self) -> bool {
        self.caps.splits_system_tail
    }

    fn ctx_size(&self) -> i32 {
        self.caps.ctx_size
    }

    fn model_name(&self) -> String {
        self.caps.model_name.clone()
    }

    fn is_local(&self) -> bool {
        self.caps.is_local
    }

    fn has_vision(&self) -> bool {
        self.caps.has_vision
    }

    fn spec_capable(&self) -> bool {
        self.caps.spec_capable
    }

    fn supports_aside(&self) -> bool {
        self.caps.supports_aside
    }

    fn supports_decide(&self) -> bool {
        self.caps.supports_decide
    }

    fn supports_forked_aside(&self) -> bool {
        self.caps.supports_forked_aside
    }

    fn supports_multiplexing(&self) -> bool {
        self.caps.supports_multiplexing
    }

    fn supports_batch_fanout(&self) -> bool {
        self.caps.supports_batch_fanout
    }

    fn kv_variant(&self) -> String {
        self.caps.kv_variant.clone()
    }

    fn steering_ffn(&self) -> Option<f32> {
        self.steering.lock().map_or(self.caps.steering_ffn, |s| *s)
    }

    fn set_steering_ffn(&mut self, scale: f32) -> Result<(), EngineError> {
        if self.caps.steering_ffn.is_none() {
            return Err(EngineError::new(
                "this engine has no directional steering to set",
            ));
        }
        self.call_ack("SetSteeringFfn", &Request::SetSteeringFfn { scale })?;
        if let Ok(mut conn) = self.lock() {
            conn.steer_ffn = Some(scale);
        }
        if let Ok(mut s) = self.steering.lock() {
            *s = Some(scale);
        }
        Ok(())
    }

    fn set_steering_direction(&mut self, file: &Path, ffn: f32) -> Result<(), EngineError> {
        if self.caps.steering_ffn.is_none() {
            return Err(EngineError::new(
                "this engine cannot switch steering direction live",
            ));
        }
        let file = utf8_kv_path(file)?;
        self.call_ack(
            "SetSteeringDirection",
            &Request::SetSteeringDirection {
                file: file.clone(),
                ffn,
            },
        )?;
        if let Ok(mut conn) = self.lock() {
            conn.steer_dir = Some((file, ffn));
            // The direction carries its own scale; an earlier scale-only
            // retarget no longer applies.
            conn.steer_ffn = None;
        }
        if let Ok(mut s) = self.steering.lock() {
            *s = Some(ffn);
        }
        Ok(())
    }

    fn vision_encode_file(&mut self, path: &str) -> Result<VisionEmbedding, EngineError> {
        if !self.caps.has_vision {
            return Err(EngineError::unsupported());
        }
        match self.call_fallible(&Request::VisionEncodeFile {
            path: path.to_string(),
        })? {
            Response::Vision { id, tokens } => Ok(VisionEmbedding::opaque(
                id,
                u32::try_from(tokens).unwrap_or(u32::MAX),
            )),
            other => Err(unexpected("VisionEncodeFile", &other)),
        }
    }

    fn set_pending_images(&mut self, images: Vec<(String, VisionImage)>) {
        if !self.caps.has_vision {
            return;
        }
        // An embedding that did not come from this plugin has no id to send;
        // it cannot be placed, so it is left out like a refused one.
        let images: Vec<(String, u64)> = images
            .into_iter()
            .filter_map(|(section, img)| img.embedding.opaque_id().map(|id| (section, id)))
            .collect();
        let _ = self.call_ack_quiet("SetPendingImages", &Request::SetPendingImages { images });
    }

    fn supports_handles(&self) -> bool {
        self.caps.supports_handles
    }

    fn snapshot_handle(&mut self) -> Result<u64, EngineError> {
        if !self.caps.supports_handles {
            return Err(EngineError::unsupported());
        }
        let mut conn = self.lock()?;
        conn.take_unreported()?;
        let r = match conn.call(&Request::SnapshotKv) {
            Ok(Response::Handle(h)) => match conn.wrap_handle(h) {
                Ok(wrapped) => {
                    conn.handles.insert(h);
                    Ok(wrapped)
                }
                Err(e) => {
                    // Not storable on our side: free it on the plugin's.
                    let _ = conn.call(&Request::DropKv { handle: h });
                    Err(e)
                }
            },
            Ok(other) => Err(unexpected("SnapshotKv", &other)),
            Err(e) => Err(e),
        };
        conn.reported(r)
    }

    fn restore_handle(&mut self, handle: u64) -> Result<(), EngineError> {
        if !self.caps.supports_handles {
            return Err(EngineError::unsupported());
        }
        let mut conn = self.lock()?;
        let Some(handle) = conn.live_handle(handle) else {
            // A respawn reports itself through this error: the caller falls
            // back to its durable snapshot, so there is nothing left to tell.
            conn.unreported = false;
            return Err(EngineError::new("handle lost"));
        };
        let r = match conn.call(&Request::RestoreKv { handle }) {
            Ok(Response::Ack) => Ok(()),
            Ok(other) => Err(unexpected("RestoreKv", &other)),
            Err(e) => Err(e),
        };
        conn.reported(r)
    }

    fn drop_handle(&mut self, handle: u64) {
        let Ok(mut conn) = self.lock() else { return };
        if let Some(id) = conn.live_handle(handle) {
            conn.handles.remove(&id);
            let _ = conn.call(&Request::DropKv { handle: id });
        }
    }

    fn reset_and_load_handle(&mut self, system: &str, handle: u64) -> Result<(), EngineError> {
        if !self.caps.supports_handles {
            return Err(EngineError::unsupported());
        }
        let mut conn = self.lock()?;
        let Some(handle) = conn.live_handle(handle) else {
            conn.unreported = false;
            return Err(EngineError::new("handle lost"));
        };
        let r = match conn.call(&Request::ResetAndLoad {
            system: system.to_string(),
            handle,
        }) {
            Ok(Response::Ack) => Ok(()),
            Ok(other) => Err(unexpected("ResetAndLoad", &other)),
            Err(e) => Err(e),
        };
        conn.reported(r)
    }

    fn max_parallel(&self) -> usize {
        self.caps.max_parallel
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_api::engine::{EchoEngine, GenerationOptions, Prompt};
    use engine_host::{HostInfo, serve};
    use std::io::pipe;

    fn connect(syntax: &str, expect: &str) -> Result<PluginEngine, EngineError> {
        let (req_r, req_w) = pipe().unwrap();
        let (resp_r, resp_w) = pipe().unwrap();
        let info = HostInfo {
            plugin: "echo".into(),
            version: "0".into(),
            syntax_id: syntax.into(),
        };
        std::thread::spawn(move || {
            let mut e = EchoEngine::new(4096);
            let _ = serve(&mut e, &info, req_r, resp_w);
        });
        PluginEngine::from_streams(resp_r, req_w, expect)
    }

    #[test]
    fn a_matching_handshake_connects_and_reports_capabilities() {
        let e = connect("dsml41", "dsml41").unwrap();
        assert_eq!(e.ctx_size(), 4096);
    }

    #[test]
    fn a_syntax_mismatch_is_refused_by_name() {
        let err = connect("gemma", "dsml41").unwrap_err();
        assert!(err.to_string().contains("gemma"), "{err}");
    }

    #[test]
    fn generate_streams_events_and_returns_stats_like_the_direct_engine() {
        let opts = GenerationOptions::default();
        let mut direct = EchoEngine::new(4096);
        let mut want = String::new();
        let want_stats = direct
            .generate(
                Prompt::Flat("hello"),
                &opts,
                &|| false,
                &|| false,
                &mut |ev| {
                    if let EngineEvent::Text(t) = ev {
                        want.push_str(&t);
                    }
                },
            )
            .unwrap();
        let mut piped = connect("dsml41", "dsml41").unwrap();
        let mut got = String::new();
        let got_stats = piped
            .generate(
                Prompt::Flat("hello"),
                &opts,
                &|| false,
                &|| false,
                &mut |ev| {
                    if let EngineEvent::Text(t) = ev {
                        got.push_str(&t);
                    }
                },
            )
            .unwrap();
        assert_eq!(got, want);
        assert_eq!(got_stats.generated, want_stats.generated);
    }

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
                std::thread::sleep(std::time::Duration::from_millis(2));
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

    #[test]
    fn an_interrupt_during_generation_sends_a_cancel() {
        let (req_r, req_w) = pipe().unwrap();
        let (resp_r, resp_w) = pipe().unwrap();
        let info = HostInfo {
            plugin: "spin".into(),
            version: "0".into(),
            syntax_id: "dsml41".into(),
        };
        std::thread::spawn(move || {
            let mut e = SpinEngine;
            let _ = serve(&mut e, &info, req_r, resp_w);
        });
        let mut piped = PluginEngine::from_streams(resp_r, req_w, "dsml41").unwrap();
        let stop = std::sync::atomic::AtomicBool::new(false);
        let mut seen = 0usize;
        let stats = piped
            .generate(
                Prompt::Flat("p"),
                &GenerationOptions::default(),
                &|| stop.load(std::sync::atomic::Ordering::Relaxed),
                &|| false,
                &mut |_| {
                    seen += 1;
                    if seen == 3 {
                        stop.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                },
            )
            .unwrap();
        assert!(stats.interrupted);
        assert!(seen >= 3);
    }

    #[test]
    fn a_structured_prompt_is_rejected_without_touching_the_pipe() {
        use engine_api::engine::{ChatMessage, ChatRole, StructuredTurn};
        let mut piped = connect("dsml41", "dsml41").unwrap();
        let messages = [ChatMessage {
            role: ChatRole::User,
            content: "hi".into(),
            tool_call_id: None,
            tool_calls: Vec::new(),
        }];
        let turn = StructuredTurn {
            system: "",
            messages: &messages,
            tools: &[],
            rendered: "",
        };
        let err = piped
            .generate(
                Prompt::Structured(&turn),
                &GenerationOptions::default(),
                &|| false,
                &|| false,
                &mut |_| {},
            )
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("structured prompts are not supported"),
            "{err}"
        );
        // The connection is still usable afterwards.
        assert!(piped.count_tokens("still alive") > 0);
    }

    /// Records every non-generate call, answers with fixed values, and keeps
    /// whatever KV it is given.
    #[derive(Debug)]
    struct ScriptEngine {
        log: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
        kv: Option<engine_api::kvcache::KVCache>,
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
        fn model_name(&self) -> String {
            "Script 1".into()
        }
        fn kv_variant(&self) -> String {
            "script-kv".into()
        }
        fn max_parallel(&self) -> usize {
            3
        }
        fn emits_think_tags(&self) -> bool {
            true
        }
        fn kv_truncates_exactly(&self) -> bool {
            true
        }
        fn splits_system_tail(&self) -> bool {
            true
        }
        fn is_local(&self) -> bool {
            true
        }
        fn has_vision(&self) -> bool {
            true
        }
        fn spec_capable(&self) -> bool {
            true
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
        fn get_kv(&mut self) -> Option<engine_api::kvcache::KVCache> {
            self.note("get_kv".into());
            self.kv.clone()
        }
        fn kv_save_to(&mut self, path: &Path, signature: &str) -> Result<bool, EngineError> {
            self.note(format!("kv_save_to {signature}"));
            let Some(cache) = self.kv.clone() else {
                return Ok(false);
            };
            cache
                .persist(path, signature)
                .map_err(|e| EngineError::new(format!("disk: {e}")))?;
            Ok(true)
        }
        fn kv_load_from(&mut self, path: &Path, signature: &str) -> Result<bool, EngineError> {
            self.note(format!("kv_load_from {signature}"));
            let Some(cache) = engine_api::kvcache::KVCache::from_file(path, signature) else {
                return Ok(false);
            };
            if cache.kv() == b"refuse" {
                return Err(EngineError::new("engine refused kv"));
            }
            self.kv = Some(cache);
            Ok(true)
        }
        fn set_kv(&mut self, cache: &engine_api::kvcache::KVCache) -> Result<(), EngineError> {
            self.note("set_kv".into());
            if cache.kv() == b"refuse" {
                return Err(EngineError::new("engine refused kv"));
            }
            self.kv = Some(cache.clone());
            Ok(())
        }
    }

    type Log = std::sync::Arc<std::sync::Mutex<Vec<String>>>;

    fn connect_script() -> (PluginEngine, Log) {
        let log = Log::default();
        let (req_r, req_w) = pipe().unwrap();
        let (resp_r, resp_w) = pipe().unwrap();
        let info = HostInfo {
            plugin: "script".into(),
            version: "0".into(),
            syntax_id: "dsml41".into(),
        };
        let mut e = ScriptEngine {
            log: log.clone(),
            kv: None,
        };
        std::thread::spawn(move || {
            let _ = serve(&mut e, &info, req_r, resp_w);
        });
        (
            PluginEngine::from_streams(resp_r, req_w, "dsml41").unwrap(),
            log,
        )
    }

    #[test]
    fn warm_and_setting_calls_reach_the_engine_in_order() {
        let (mut e, log) = connect_script();
        e.warm_reset("sys").unwrap();
        e.warm_append(Some("more")).unwrap();
        e.warm_append(None).unwrap();
        e.warm_append_system("tail").unwrap();
        e.sync_to_prefix("tr");
        e.set_think_mode(ThinkMode::Max);
        e.set_trusted_system_prefix(12);
        assert!(e.release_session());
        assert_eq!(
            *log.lock().unwrap(),
            [
                "warm_reset sys".to_string(),
                "warm_append Some(\"more\")".into(),
                "warm_append None".into(),
                "warm_append_system tail".into(),
                "sync_to_prefix tr".into(),
                format!("think {}", ThinkMode::Max.name()),
                "trusted 12".into(),
                "release".into(),
            ]
        );
    }

    #[test]
    fn an_engine_error_comes_back_as_that_error_and_the_link_survives() {
        let (mut e, _) = connect_script();
        let err = e.warm_append(Some("fail")).unwrap_err();
        assert_eq!(err.to_string(), "append refused");
        e.warm_reset("again").unwrap();
    }

    #[test]
    fn warm_sync_forwards_its_events_and_returns_the_engines_answer() {
        let (mut e, _) = connect_script();
        let mut seen = Vec::new();
        let synced = e
            .warm_sync(&mut |ev| {
                if let EngineEvent::Notice(n) = ev {
                    seen.push(n);
                }
            })
            .unwrap();
        assert!(synced);
        assert_eq!(seen, ["syncing", "synced"]);
        // The next reply is not mistaken for a leftover sync message.
        assert_eq!(
            e.count_tokens("abcd efgh"),
            EchoEngine::new(1).count_tokens("abcd efgh")
        );
    }

    #[test]
    fn the_reuse_probe_returns_the_engines_answer() {
        let (mut e, log) = connect_script();
        assert_eq!(
            e.kv_reuse_probe("t", ThinkMode::Low),
            Some(KvReuse { live: 9, common: 4 })
        );
        assert_eq!(
            *log.lock().unwrap(),
            [format!("probe t {}", ThinkMode::Low.name())]
        );
    }

    #[test]
    fn kv_round_trips_through_the_pipe() {
        use engine_api::ds4tokens::{SpanRole, TokenTranscript};
        use engine_api::kvcache::KVCache;
        let (mut e, _) = connect_script();
        assert!(e.get_kv().is_none());
        let mut tr = TokenTranscript::new();
        tr.push_span(SpanRole::User, 0, "hi".into(), &[5, 6, 7]);
        e.set_kv(&KVCache::new(b"kv bytes".to_vec(), tr.clone()))
            .unwrap();
        let back = e.get_kv().unwrap();
        assert_eq!(back.kv(), b"kv bytes");
        assert_eq!(back.transcript(), &tr);
        let err = e
            .set_kv(&KVCache::new(b"refuse".to_vec(), TokenTranscript::new()))
            .unwrap_err();
        assert_eq!(err.to_string(), "engine refused kv");
        // Still in step: the next KV read is the one stored before.
        assert_eq!(e.get_kv().unwrap().kv(), b"kv bytes");
    }

    fn kv_tmp(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("plank-pe-kv-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sample_cache(payload: Vec<u8>) -> KVCache {
        use engine_api::ds4tokens::{SpanRole, TokenTranscript};
        let mut tr = TokenTranscript::new();
        tr.push_span(SpanRole::User, 0, "hi".into(), &[5, 6, 7]);
        KVCache::new(payload, tr)
    }

    #[test]
    fn kv_save_to_and_kv_load_from_round_trip_through_a_host() {
        let dir = kv_tmp("rt");
        let path = dir.join("a.kv_raw");
        let (mut a, alog) = connect_script();
        a.set_kv(&sample_cache(b"kv bytes".to_vec())).unwrap();
        alog.lock().unwrap().clear();
        assert!(a.kv_save_to(&path, "sig").unwrap());
        // The host got SaveKv (so the engine's kv_save_to ran), not GetKv.
        assert_eq!(*alog.lock().unwrap(), ["kv_save_to sig".to_string()]);

        let (mut b, blog) = connect_script();
        assert!(b.kv_load_from(&path, "sig").unwrap());
        assert_eq!(*blog.lock().unwrap(), ["kv_load_from sig".to_string()]);
        let back = b.get_kv().unwrap();
        assert_eq!(back.kv(), b"kv bytes");
        assert_eq!(back.transcript(), sample_cache(Vec::new()).transcript());
        // A wrong signature is a miss, not an error; no KV is a false save.
        assert!(!b.kv_load_from(&path, "other").unwrap());
        let (mut c, _) = connect_script();
        assert!(!c.kv_save_to(&dir.join("none.kv_raw"), "sig").unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_host_failure_surfaces_as_an_error() {
        let dir = kv_tmp("fail");
        let path = dir.join("r.kv_raw");
        sample_cache(b"refuse".to_vec())
            .persist(&path, "sig")
            .unwrap();
        let (mut e, _) = connect_script();
        let err = e.kv_load_from(&path, "sig").unwrap_err();
        assert_eq!(err.to_string(), "engine refused kv");
        // Saving beneath a regular file fails on the host's IO.
        e.set_kv(&sample_cache(b"ok".to_vec())).unwrap();
        let err = e.kv_save_to(&path.join("x.kv_raw"), "sig").unwrap_err();
        assert!(err.to_string().starts_with("disk:"), "{err}");
        // The link is still in step.
        assert_eq!(e.get_kv().unwrap().kv(), b"ok");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn a_non_utf8_kv_path_is_refused_before_the_host_sees_it() {
        use std::os::unix::ffi::OsStrExt;
        let bad = Path::new(std::ffi::OsStr::from_bytes(b"/tmp/bad\xff.kv_raw"));
        let (mut e, _) = connect_script();
        let err = e.kv_save_to(bad, "sig").unwrap_err();
        assert!(err.to_string().contains("bad"), "{err}");
        let err = e.kv_load_from(bad, "sig").unwrap_err();
        assert!(err.to_string().contains("bad"), "{err}");
        // Nothing was sent, so the link is still in step.
        e.set_kv(&sample_cache(b"ok".to_vec())).unwrap();
        assert_eq!(e.get_kv().unwrap().kv(), b"ok");
    }

    struct Counting<T>(T, std::sync::Arc<std::sync::atomic::AtomicUsize>);
    impl<T: Read> Read for Counting<T> {
        fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
            let n = self.0.read(b)?;
            self.1.fetch_add(n, std::sync::atomic::Ordering::SeqCst);
            Ok(n)
        }
    }
    impl<T: Write> Write for Counting<T> {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            let n = self.0.write(b)?;
            self.1.fetch_add(n, std::sync::atomic::Ordering::SeqCst);
            Ok(n)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.0.flush()
        }
    }

    #[test]
    fn kv_save_to_does_not_send_a_raw_frame() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let dir = kv_tmp("raw");
        let path = dir.join("big.kv_raw");
        let bytes = std::sync::Arc::new(AtomicUsize::new(0));
        let (req_r, req_w) = pipe().unwrap();
        let (resp_r, resp_w) = pipe().unwrap();
        let info = HostInfo {
            plugin: "script".into(),
            version: "0".into(),
            syntax_id: "dsml41".into(),
        };
        let mut eng = ScriptEngine {
            log: Log::default(),
            kv: Some(sample_cache(vec![7u8; 256 * 1024])),
        };
        std::thread::spawn(move || {
            let _ = serve(&mut eng, &info, req_r, resp_w);
        });
        let mut e = PluginEngine::from_streams(
            Counting(resp_r, bytes.clone()),
            Counting(req_w, bytes.clone()),
            "dsml41",
        )
        .unwrap();
        let before = bytes.load(Ordering::SeqCst);
        assert!(e.kv_save_to(&path, "sig").unwrap());
        let used = bytes.load(Ordering::SeqCst) - before;
        // One small request and one small reply; the 256 KiB blob stayed on disk.
        assert!(used < 1024, "{used} bytes crossed the pipe");
        assert!(std::fs::metadata(&path).unwrap().len() > 256 * 1024);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Capabilities with every field away from the trait's default.
    fn odd_caps() -> Caps {
        Caps {
            wants_structured: true,
            emits_think_tags: true,
            kv_truncates_exactly: true,
            splits_system_tail: true,
            ctx_size: 1234,
            model_name: "fake".into(),
            is_local: true,
            has_vision: true,
            spec_capable: true,
            supports_aside: true,
            supports_decide: true,
            supports_forked_aside: true,
            supports_multiplexing: true,
            supports_batch_fanout: true,
            supports_handles: true,
            steering_ffn: Some(0.5),
            kv_variant: "fake-kv".into(),
            max_parallel: 5,
        }
    }

    /// The host ends of a fake plugin's pipes, kept open by the test.
    struct FakeHost {
        resp_w: std::io::PipeWriter,
        req_r: std::io::PipeReader,
    }

    /// Writes `hello` then `Ready(odd_caps())` and connects to it.
    fn fake_host(hello: Hello) -> (Result<PluginEngine, EngineError>, FakeHost) {
        let (resp_r, mut resp_w) = pipe().unwrap();
        let (req_r, req_w) = pipe().unwrap();
        write_json(&mut resp_w, &Response::Hello(hello)).unwrap();
        write_json(&mut resp_w, &Response::Ready(odd_caps())).unwrap();
        let e = PluginEngine::from_streams(resp_r, req_w, "dsml41");
        (e, FakeHost { resp_w, req_r })
    }

    /// Both aside tiers and `decide`, scripted; `generate` answers "main".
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
            Ok(GenerationStats::default())
        }
        fn ctx_size(&self) -> i32 {
            1
        }
        fn supports_aside(&self) -> bool {
            true
        }
        fn supports_forked_aside(&self) -> bool {
            true
        }
        fn supports_decide(&self) -> bool {
            true
        }
        fn generate_aside(
            &mut self,
            prompt: &str,
            _o: &GenerationOptions,
            interrupt: &dyn Fn() -> bool,
            on_event: &mut dyn FnMut(EngineEvent),
        ) -> Result<GenerationStats, EngineError> {
            if prompt == "spin" {
                while !interrupt() {
                    on_event(EngineEvent::Text("x".into()));
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                return Ok(GenerationStats {
                    interrupted: true,
                    ..GenerationStats::default()
                });
            }
            on_event(EngineEvent::Text(format!("aside:{prompt}")));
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
        fn decide(&mut self, state: &str, q: &Question) -> Result<RawVerdict, EngineError> {
            if state == "bad" {
                return Err(EngineError::new("decide refused"));
            }
            Ok(RawVerdict {
                index: q.options.len() - 1,
                p: 0.75,
                runner_up: Some((0, 0.125)),
                abstained: true,
                letter_mass: 0.5,
            })
        }
    }

    fn connect_aside() -> PluginEngine {
        let (req_r, req_w) = pipe().unwrap();
        let (resp_r, resp_w) = pipe().unwrap();
        let info = HostInfo {
            plugin: "aside".into(),
            version: "0".into(),
            syntax_id: "dsml41".into(),
        };
        std::thread::spawn(move || {
            let _ = serve(&mut AsideEngine, &info, req_r, resp_w);
        });
        PluginEngine::from_streams(resp_r, req_w, "dsml41").unwrap()
    }

    fn run_aside(
        e: &mut PluginEngine,
        prompt: &str,
        forked: bool,
    ) -> Result<(String, GenerationStats), EngineError> {
        let mut text = String::new();
        let mut on = |ev| {
            if let EngineEvent::Text(t) = ev {
                text.push_str(&t);
            }
        };
        let o = GenerationOptions::default();
        let r = if forked {
            e.generate_aside_forked(prompt, &o, &|| false, &mut on)
        } else {
            e.generate_aside(prompt, &o, &|| false, &mut on)
        };
        r.map(|s| (text, s))
    }

    #[test]
    fn an_aside_streams_its_text_and_returns_stats_on_both_tiers() {
        let mut e = connect_aside();
        assert!(e.supports_aside() && e.supports_forked_aside() && e.supports_decide());
        let (t, s) = run_aside(&mut e, "hi", false).unwrap();
        assert_eq!((t.as_str(), s.generated), ("aside:hi", 2));
        let (t, s) = run_aside(&mut e, "hi", true).unwrap();
        assert_eq!((t.as_str(), s.generated), ("forked:hi", 3));
    }

    #[test]
    fn cancelling_an_aside_returns_and_the_next_generate_works() {
        let mut e = connect_aside();
        let stop = std::sync::atomic::AtomicBool::new(false);
        let mut seen = 0usize;
        let stats = e
            .generate_aside(
                "spin",
                &GenerationOptions::default(),
                &|| stop.load(std::sync::atomic::Ordering::Relaxed),
                &mut |_| {
                    seen += 1;
                    if seen == 3 {
                        stop.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                },
            )
            .unwrap();
        assert!(stats.interrupted && seen >= 3);
        let mut text = String::new();
        e.generate(
            Prompt::Flat("p"),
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
        assert_eq!(text, "main");
    }

    #[test]
    fn an_unsupported_plugin_gets_unsupported_without_a_request_on_the_wire() {
        let (resp_r, mut resp_w) = pipe().unwrap();
        let (mut req_r, req_w) = pipe().unwrap();
        let mut caps = odd_caps();
        caps.supports_aside = false;
        caps.supports_forked_aside = false;
        caps.supports_decide = false;
        write_json(&mut resp_w, &Response::Hello(hello())).unwrap();
        write_json(&mut resp_w, &Response::Ready(caps)).unwrap();
        let mut e = PluginEngine::from_streams(resp_r, req_w, "dsml41").unwrap();
        assert!(!e.supports_aside() && !e.supports_forked_aside() && !e.supports_decide());
        assert!(run_aside(&mut e, "x", false).unwrap_err().is_unsupported());
        assert!(run_aside(&mut e, "x", true).unwrap_err().is_unsupported());
        let d = e.decide("s", &Question::boolean("q"));
        assert!(d.unwrap_err().is_unsupported());
        // Dropping sends Shutdown: it must be the first and only frame.
        drop(e);
        let first: Option<Request> = read_json(&mut req_r).unwrap();
        assert!(matches!(first, Some(Request::Shutdown)), "{first:?}");
    }

    #[test]
    fn decide_returns_the_verdict_and_maps_an_engine_error_back() {
        let mut e = connect_aside();
        let v = e
            .decide("ok", &Question::choice("q", &["a", "b", "c"]))
            .unwrap();
        assert_eq!(
            v,
            RawVerdict {
                index: 2,
                p: 0.75,
                runner_up: Some((0, 0.125)),
                abstained: true,
                letter_mass: 0.5,
            }
        );
        let err = e.decide("bad", &Question::boolean("q")).unwrap_err();
        assert!(err.to_string().contains("decide refused"), "{err}");
        assert!(!err.is_unsupported());
        // The link survives the error.
        assert_eq!(e.count_tokens("x"), e.count_tokens("x"));
    }

    #[test]
    fn every_capability_getter_reports_the_hosts_caps() {
        let (e, _host) = fake_host(hello());
        let e = e.unwrap();
        assert!(e.wants_structured());
        assert!(e.emits_think_tags());
        assert!(e.kv_truncates_exactly());
        assert!(e.splits_system_tail());
        assert_eq!(e.ctx_size(), 1234);
        assert_eq!(e.model_name(), "fake");
        assert!(e.is_local());
        assert!(e.spec_capable());
        assert!(e.has_vision());
        assert!(e.supports_handles());
        assert_eq!(e.steering_ffn(), Some(0.5));
        assert!(e.supports_aside());
        assert!(e.supports_decide());
        assert!(e.supports_forked_aside());
        assert!(e.supports_multiplexing());
        assert!(e.supports_batch_fanout());
        assert_eq!(e.kv_variant(), "fake-kv");
        assert_eq!(e.max_parallel(), 5);
        assert!(!e.can_release_gpu());
    }

    fn hello() -> Hello {
        Hello {
            protocol: PROTOCOL_VERSION,
            plugin: "fake".into(),
            version: "0".into(),
            syntax_id: "dsml41".into(),
            trace_stream_version: trace_stream::VERSION.into(),
        }
    }

    #[test]
    fn a_v2_hello_is_refused() {
        let err = fake_host(Hello {
            protocol: 2,
            ..hello()
        })
        .0
        .unwrap_err();
        assert!(err.to_string().contains("speaks protocol 2"), "{err}");
    }

    /// Claims multiplexing only, so a swapped flag would show.
    #[derive(Debug)]
    struct MuxEngine;
    impl Engine for MuxEngine {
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
            64
        }
        fn supports_multiplexing(&self) -> bool {
            true
        }
    }

    #[test]
    fn a_hosted_engine_claiming_multiplexing_shows_through_the_client() {
        let (req_r, req_w) = pipe().unwrap();
        let (resp_r, resp_w) = pipe().unwrap();
        let info = HostInfo {
            plugin: "mux".into(),
            version: "0".into(),
            syntax_id: "dsml41".into(),
        };
        std::thread::spawn(move || {
            let _ = serve(&mut MuxEngine, &info, req_r, resp_w);
        });
        let e = PluginEngine::from_streams(resp_r, req_w, "dsml41").unwrap();
        assert!(e.supports_multiplexing());
        assert!(!e.supports_forked_aside());
        assert!(!e.supports_batch_fanout());
    }

    #[test]
    fn a_protocol_or_trace_stream_mismatch_is_refused() {
        let err = fake_host(Hello {
            protocol: PROTOCOL_VERSION + 1,
            ..hello()
        })
        .0
        .unwrap_err();
        assert!(err.to_string().contains("protocol"), "{err}");
        let err = fake_host(Hello {
            trace_stream_version: "0.0.0-other".into(),
            ..hello()
        })
        .0
        .unwrap_err();
        assert!(err.to_string().contains("0.0.0-other"), "{err}");
    }

    #[test]
    fn a_plugin_that_exits_fails_the_next_call_and_count_tokens_estimates() {
        let (e, host) = fake_host(hello());
        drop(host);
        let mut e = e.unwrap();
        assert_eq!(e.count_tokens("12345678"), 2);
        let err = e
            .generate(
                Prompt::Flat("p"),
                &GenerationOptions::default(),
                &|| false,
                &|| false,
                &mut |_| {},
            )
            .unwrap_err();
        assert!(err.to_string().contains("engine plugin exited"), "{err}");
        let err = e.warm_reset("s").unwrap_err();
        assert!(err.to_string().contains("engine plugin exited"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn spawn_reports_a_missing_program_and_a_child_that_exits_without_a_hello() {
        let err =
            PluginEngine::spawn(Path::new("/nonexistent/plank-plugin"), &[], "dsml41").unwrap_err();
        assert!(
            err.to_string().contains("cannot start engine plugin"),
            "{err}"
        );
        let err = PluginEngine::spawn(
            Path::new("/bin/sh"),
            &["-c".into(), "exit 3".into()],
            "dsml41",
        )
        .unwrap_err();
        assert!(err.to_string().contains("engine plugin exited"), "{err}");
    }

    #[test]
    fn a_plugin_that_hangs_up_mid_generation_ends_it_with_an_error() {
        let (
            e,
            FakeHost {
                mut resp_w,
                mut req_r,
            },
        ) = fake_host(hello());
        let mut e = e.unwrap();
        // The host reads the Generate, streams one event, then closes its
        // response side while still holding the request side open, so the
        // failure can only arrive through the reader thread.
        let host = std::thread::spawn(move || {
            let req: Request = read_json(&mut req_r).unwrap().unwrap();
            let Request::Generate { id, .. } = req else {
                panic!("expected Generate, got {req:?}");
            };
            let event = EngineEvent::Text("partial".into());
            write_json(&mut resp_w, &Response::Event { id, event }).unwrap();
            drop(resp_w);
            req_r
        });
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut got = String::new();
            let r = e.generate(
                Prompt::Flat("p"),
                &GenerationOptions::default(),
                &|| false,
                &|| false,
                &mut |ev| {
                    if let EngineEvent::Text(t) = ev {
                        got.push_str(&t);
                    }
                },
            );
            let _ = tx.send((r.map(|_| ()).map_err(|e| e.to_string()), got));
        });
        let (r, got) = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("generate hung after the plugin hung up");
        assert_eq!(got, "partial");
        let err = r.unwrap_err();
        assert!(err.contains("engine plugin exited"), "{err}");
        let _req_r = host.join().unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_spawned_plugin_connects_and_is_reaped_on_drop() {
        let mut hs = Vec::new();
        write_json(&mut hs, &Response::Hello(hello())).unwrap();
        write_json(&mut hs, &Response::Ready(odd_caps())).unwrap();
        let file = std::env::temp_dir().join(format!(
            "plank-pluginengine-handshake-{}.bin",
            std::process::id()
        ));
        std::fs::write(&file, &hs).unwrap();
        // Replays the handshake, then swallows requests until killed.
        let args = [
            "-c".to_string(),
            "cat \"$0\"; exec cat >/dev/null".to_string(),
            file.display().to_string(),
        ];
        let e = PluginEngine::spawn(Path::new("/bin/sh"), &args, "dsml41").unwrap();
        let _ = std::fs::remove_file(&file);
        assert_eq!(e.ctx_size(), 1234);
        let pid =
            libc::pid_t::try_from(e.conn.lock().unwrap().child.as_ref().unwrap().id()).unwrap();
        // SAFETY: signal 0 only checks that the pid exists.
        assert_eq!(unsafe { libc::kill(pid, 0) }, 0, "child running");
        drop(e);
        // Reaped, not a zombie: the pid no longer exists at all.
        // SAFETY: as above.
        assert_eq!(unsafe { libc::kill(pid, 0) }, -1, "child reaped");
    }

    /// The handshake a fake plugin replays, written to a file for `/bin/sh`.
    #[cfg(unix)]
    fn handshake_file(tag: &str) -> std::path::PathBuf {
        let mut hs = Vec::new();
        write_json(&mut hs, &Response::Hello(hello())).unwrap();
        write_json(&mut hs, &Response::Ready(odd_caps())).unwrap();
        let file = std::env::temp_dir().join(format!(
            "plank-pluginengine-{tag}-{}.bin",
            std::process::id()
        ));
        std::fs::write(&file, &hs).unwrap();
        file
    }

    #[cfg(unix)]
    fn pid_alive(pid: u32) -> bool {
        let pid = libc::pid_t::try_from(pid).unwrap();
        // SAFETY: signal 0 only checks that the pid exists.
        unsafe { libc::kill(pid, 0) == 0 }
    }

    #[cfg(unix)]
    #[test]
    fn drop_waits_for_a_plugin_that_exits_on_its_own_instead_of_killing_it() {
        let file = handshake_file("graceful");
        let marker = file.with_extension("exited");
        let _ = std::fs::remove_file(&marker);
        // Swallows requests until stdin closes, then leaves a mark: only a
        // child that was allowed to finish writes it.
        let args = [
            "-c".to_string(),
            "cat \"$0\"; cat >/dev/null; echo ok > \"$1\"".to_string(),
            file.display().to_string(),
            marker.display().to_string(),
        ];
        let e = PluginEngine::spawn(Path::new("/bin/sh"), &args, "dsml41").unwrap();
        let pid = e.conn.lock().unwrap().child.as_ref().unwrap().id();
        let started = std::time::Instant::now();
        drop(e);
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "waited for the bound"
        );
        assert_eq!(
            std::fs::read_to_string(&marker).ok().as_deref(),
            Some("ok\n"),
            "the child was killed instead of exiting"
        );
        assert!(!pid_alive(pid), "child reaped");
        let _ = std::fs::remove_file(&file);
        let _ = std::fs::remove_file(&marker);
    }

    #[cfg(unix)]
    #[test]
    fn a_plugin_that_ignores_shutdown_is_killed_after_the_bound() {
        let file = handshake_file("stubborn");
        let args = [
            "-c".to_string(),
            "cat \"$0\"; exec sleep 600".to_string(),
            file.display().to_string(),
        ];
        let mut e = PluginEngine::spawn(Path::new("/bin/sh"), &args, "dsml41").unwrap();
        let _ = std::fs::remove_file(&file);
        e.drop_wait = Duration::from_millis(300);
        let pid = e.conn.lock().unwrap().child.as_ref().unwrap().id();
        let started = std::time::Instant::now();
        drop(e);
        let took = started.elapsed();
        assert!(took >= Duration::from_millis(300), "killed early: {took:?}");
        assert!(took < Duration::from_secs(5), "hung: {took:?}");
        assert!(!pid_alive(pid), "child killed and reaped");
    }

    #[cfg(unix)]
    #[test]
    fn a_respawning_engine_reaps_its_child_on_drop_and_can_release_the_gpu() {
        let file = handshake_file("respawn-drop");
        let spawns = Arc::new(AtomicUsize::new(0));
        let pids = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (s, p, f) = (spawns.clone(), pids.clone(), file.clone());
        let e = PluginEngine::with_respawn(
            Box::new(move || {
                s.fetch_add(1, Ordering::SeqCst);
                let mut cmd = Command::new("/bin/sh");
                cmd.args([
                    "-c",
                    "cat \"$0\"; exec cat >/dev/null",
                    &f.display().to_string(),
                ]);
                let link = Link::from_command(cmd)?;
                p.lock().unwrap().extend(link.pid());
                Ok(link)
            }),
            "dsml41",
            Box::new(|_| {}),
        )
        .unwrap();
        assert!(e.can_release_gpu(), "built with a respawn factory");
        let pid = pids.lock().unwrap()[0];
        assert!(pid_alive(pid));
        drop(e);
        assert!(!pid_alive(pid), "child reaped when drop returns");
        assert_eq!(spawns.load(Ordering::SeqCst), 1, "drop never respawns");
        let _ = std::fs::remove_file(&file);
    }

    #[cfg(unix)]
    #[test]
    fn only_a_respawning_engine_can_release_the_gpu() {
        let file = handshake_file("no-respawn");
        let args = [
            "-c".to_string(),
            "cat \"$0\"; exec cat >/dev/null".to_string(),
            file.display().to_string(),
        ];
        let e = PluginEngine::spawn(Path::new("/bin/sh"), &args, "dsml41").unwrap();
        assert!(!e.can_release_gpu(), "spawn has no way back");
        drop(e);
        let mut cmd = Command::new("/bin/sh");
        cmd.args(&args);
        let e = PluginEngine::spawn_command(cmd, "dsml41").unwrap();
        assert!(!e.can_release_gpu(), "spawn_command has no way back");
        drop(e);
        let _ = std::fs::remove_file(&file);
        let mut r = rig(vec![Life::Echo]);
        assert!(r.engine.take().unwrap().can_release_gpu());
    }

    #[test]
    fn a_plugin_engine_moves_its_kv_by_path() {
        let (e, _host) = fake_host(hello());
        assert!(e.unwrap().saves_kv_by_path());
        assert!(!EchoEngine::new(64).saves_kv_by_path());
    }

    #[test]
    fn the_host_log_is_created_under_the_home_and_appended_to() {
        use std::io::Write as _;
        let home = std::env::temp_dir().join(format!(
            "plank-pluginengine-log-{}/nested/.plank",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&home);
        engine_host_log_in(&home)
            .unwrap()
            .write_all(b"first\n")
            .unwrap();
        engine_host_log_in(&home)
            .unwrap()
            .write_all(b"second\n")
            .unwrap();
        let log = home.join(ENGINE_HOST_LOG);
        assert_eq!(std::fs::read_to_string(&log).unwrap(), "first\nsecond\n");
        let _ = std::fs::remove_dir_all(home.parent().unwrap().parent().unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn spawn_command_sends_the_child_stderr_where_the_command_says() {
        let mut hs = Vec::new();
        write_json(&mut hs, &Response::Hello(hello())).unwrap();
        write_json(&mut hs, &Response::Ready(odd_caps())).unwrap();
        let dir =
            std::env::temp_dir().join(format!("plank-pluginengine-stderr-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("handshake.bin");
        std::fs::write(&file, &hs).unwrap();
        let log = engine_host_log_in(&dir).unwrap();
        let mut cmd = Command::new("/bin/sh");
        cmd.args([
            "-c",
            "echo 'host noise' >&2; cat \"$0\"; exec cat >/dev/null",
            &file.display().to_string(),
        ])
        .stderr(log);
        let e = PluginEngine::spawn_command(cmd, "dsml41").unwrap();
        assert_eq!(e.ctx_size(), 1234);
        drop(e);
        let logged = std::fs::read_to_string(dir.join(ENGINE_HOST_LOG)).unwrap();
        assert_eq!(logged, "host noise\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---- crash respawn ----

    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// What the nth process behind a respawning engine does.
    #[derive(Clone, Copy)]
    enum Life {
        /// Handshakes, then serves the echo engine until shut down.
        Echo,
        /// Handshakes, then serves the spin engine.
        Spin,
        /// Handshakes, answers `ok` requests, then dies on the next one
        /// after streaming `partial` text for a `Generate`.
        DiesAfter { ok: usize },
        /// Handshakes, then dies without reading a request.
        DiesIdle,
        /// The spawn itself fails.
        NoSpawn,
    }

    /// The capabilities an `EchoEngine` host announces, so a dying host can
    /// be replaced by a live one without a capabilities mismatch.
    fn echo_caps() -> Caps {
        let (req_r, _req_w) = pipe().unwrap();
        let (mut resp_r, resp_w) = pipe().unwrap();
        let info = HostInfo {
            plugin: "life".into(),
            version: "0".into(),
            syntax_id: "dsml41".into(),
        };
        std::thread::spawn(move || {
            let mut e = EchoEngine::new(4096);
            let _ = serve(&mut e, &info, req_r, resp_w);
        });
        let _hello: Option<Response> = read_json(&mut resp_r).unwrap();
        match read_json(&mut resp_r).unwrap() {
            Some(Response::Ready(c)) => c,
            other => panic!("expected Ready, got {other:?}"),
        }
    }

    fn host_for(life: Life) -> std::io::Result<Link> {
        let (req_r, req_w) = pipe()?;
        let (resp_r, mut resp_w) = pipe()?;
        let info = HostInfo {
            plugin: "life".into(),
            version: "0".into(),
            syntax_id: "dsml41".into(),
        };
        match life {
            Life::NoSpawn => return Err(std::io::Error::other("no such plugin")),
            Life::Echo => {
                std::thread::spawn(move || {
                    let mut e = EchoEngine::new(4096);
                    let _ = serve(&mut e, &info, req_r, resp_w);
                });
            }
            Life::Spin => {
                std::thread::spawn(move || {
                    let mut e = SpinEngine;
                    let _ = serve(&mut e, &info, req_r, resp_w);
                });
            }
            Life::DiesIdle | Life::DiesAfter { .. } => {
                let ok = if let Life::DiesAfter { ok } = life {
                    ok
                } else {
                    0
                };
                write_json(&mut resp_w, &Response::Hello(hello())).unwrap();
                write_json(&mut resp_w, &Response::Ready(echo_caps())).unwrap();
                std::thread::spawn(move || {
                    let mut req_r = req_r;
                    if matches!(life, Life::DiesIdle) {
                        return;
                    }
                    for _ in 0..ok {
                        let _: Option<Request> = read_json(&mut req_r).unwrap();
                        write_json(&mut resp_w, &Response::Ack).unwrap();
                    }
                    if let Ok(Some(Request::Generate { id, .. })) = read_json(&mut req_r) {
                        let event = EngineEvent::Text("partial".into());
                        let _ = write_json(&mut resp_w, &Response::Event { id, event });
                    }
                });
            }
        }
        Ok(Link::from_streams(resp_r, req_w))
    }

    struct Rig {
        spawns: Arc<AtomicUsize>,
        notes: Arc<std::sync::Mutex<Vec<String>>>,
        engine: Option<PluginEngine>,
    }

    /// An engine whose nth process lives `lives[n]`; a spawn past the end of
    /// the script is `Echo`.
    fn rig(lives: Vec<Life>) -> Rig {
        let spawns = Arc::new(AtomicUsize::new(0));
        let notes = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (s, n) = (spawns.clone(), notes.clone());
        let engine = PluginEngine::with_respawn(
            Box::new(move || {
                let i = s.fetch_add(1, Ordering::SeqCst);
                let life = lives.get(i).copied().unwrap_or(Life::Echo);
                host_for(life)
                    .map_err(|e| EngineError::new(format!("cannot start engine plugin: {e}")))
            }),
            "dsml41",
            Box::new(move |line| n.lock().unwrap().push(line.to_string())),
        );
        Rig {
            spawns,
            notes,
            engine: Some(engine.unwrap()),
        }
    }

    fn gen_text(e: &mut PluginEngine) -> Result<String, EngineError> {
        let mut got = String::new();
        e.generate(
            Prompt::Flat("hello"),
            &GenerationOptions::default(),
            &|| false,
            &|| false,
            &mut |ev| {
                if let EngineEvent::Text(t) = ev {
                    got.push_str(&t);
                }
            },
        )
        .map(|_| got)
    }

    #[test]
    fn a_crash_mid_generate_is_a_crashed_error_then_the_next_call_works() {
        let mut r = rig(vec![Life::DiesAfter { ok: 0 }, Life::Echo]);
        let mut e = r.engine.take().unwrap();
        let err = gen_text(&mut e).unwrap_err();
        assert!(err.is_crashed(), "{err}");
        assert!(err.to_string().contains("engine plugin exited"), "{err}");
        assert_eq!(r.spawns.load(Ordering::SeqCst), 2);
        assert_eq!(*r.notes.lock().unwrap(), ["engine plugin restarted"]);
        let mut direct = EchoEngine::new(4096);
        let mut want = String::new();
        direct
            .generate(
                Prompt::Flat("hello"),
                &GenerationOptions::default(),
                &|| false,
                &|| false,
                &mut |ev| {
                    if let EngineEvent::Text(t) = ev {
                        want.push_str(&t);
                    }
                },
            )
            .unwrap();
        assert_eq!(gen_text(&mut e).unwrap(), want);
        assert_eq!(r.spawns.load(Ordering::SeqCst), 2);
        assert_eq!(r.notes.lock().unwrap().len(), 1);
    }

    #[test]
    fn a_crash_in_a_plain_request_is_crashed_and_the_session_starts_empty() {
        let mut r = rig(vec![Life::DiesAfter { ok: 0 }, Life::Echo]);
        let mut e = r.engine.take().unwrap();
        let err = e.warm_reset("sys").unwrap_err();
        assert!(err.is_crashed(), "{err}");
        // The fresh process holds no KV and no live session.
        assert!(e.get_kv().is_none());
        assert_eq!(
            e.kv_load_from(Path::new("/nonexistent/x.kv_raw"), "sig")
                .ok(),
            Some(false)
        );
    }

    #[test]
    fn a_second_crash_before_any_success_is_permanent() {
        let mut r = rig(vec![
            Life::DiesAfter { ok: 0 },
            Life::DiesAfter { ok: 0 },
            Life::Echo,
        ]);
        let mut e = r.engine.take().unwrap();
        assert!(gen_text(&mut e).unwrap_err().is_crashed());
        assert!(gen_text(&mut e).unwrap_err().is_crashed());
        assert!(gen_text(&mut e).unwrap_err().is_crashed());
        assert!(e.warm_reset("s").unwrap_err().is_crashed());
        assert_eq!(r.spawns.load(Ordering::SeqCst), 2, "no third spawn");
        assert_eq!(r.notes.lock().unwrap().len(), 1);
    }

    #[test]
    fn a_crash_after_a_success_on_the_fresh_process_respawns_again() {
        let mut r = rig(vec![
            Life::DiesAfter { ok: 0 },
            Life::DiesAfter { ok: 1 },
            Life::Echo,
        ]);
        let mut e = r.engine.take().unwrap();
        assert!(gen_text(&mut e).unwrap_err().is_crashed());
        e.warm_reset("s").unwrap();
        assert!(gen_text(&mut e).unwrap_err().is_crashed());
        assert_eq!(r.spawns.load(Ordering::SeqCst), 3);
        assert_eq!(r.notes.lock().unwrap().len(), 2);
        assert!(gen_text(&mut e).is_ok());
    }

    #[test]
    fn a_failed_respawn_leaves_the_engine_failed_for_good() {
        let mut r = rig(vec![Life::DiesAfter { ok: 0 }, Life::NoSpawn, Life::Echo]);
        let mut e = r.engine.take().unwrap();
        let err = gen_text(&mut e).unwrap_err();
        assert!(err.is_crashed(), "{err}");
        assert!(err.to_string().contains("restart failed"), "{err}");
        assert!(gen_text(&mut e).unwrap_err().is_crashed());
        assert_eq!(r.spawns.load(Ordering::SeqCst), 2);
        assert!(r.notes.lock().unwrap().is_empty());
    }

    #[test]
    fn dropping_the_engine_never_respawns() {
        let mut r = rig(vec![Life::DiesIdle, Life::Echo]);
        let e = r.engine.take().unwrap();
        // Let the dead host's EOF reach the reader so the Shutdown write
        // at drop fails.
        std::thread::sleep(Duration::from_millis(100));
        drop(e);
        assert_eq!(r.spawns.load(Ordering::SeqCst), 1);
        assert!(r.notes.lock().unwrap().is_empty());
    }

    #[test]
    fn interrupt_still_cancels_a_generation_on_the_respawned_process() {
        let mut r = rig(vec![Life::DiesAfter { ok: 0 }, Life::Spin]);
        let mut e = r.engine.take().unwrap();
        assert!(gen_text(&mut e).unwrap_err().is_crashed());
        let stop = std::sync::atomic::AtomicBool::new(false);
        let mut seen = 0usize;
        let stats = e
            .generate(
                Prompt::Flat("p"),
                &GenerationOptions::default(),
                &|| stop.load(Ordering::Relaxed),
                &|| false,
                &mut |_| {
                    seen += 1;
                    if seen == 3 {
                        stop.store(true, Ordering::Relaxed);
                    }
                },
            )
            .unwrap();
        assert!(stats.interrupted);
    }

    #[test]
    fn an_engine_without_respawn_reports_a_plain_error() {
        let (e, FakeHost { resp_w, req_r }) = fake_host(hello());
        let mut e = e.unwrap();
        drop(resp_w);
        drop(req_r);
        let err = e.warm_reset("s").unwrap_err();
        assert!(!err.is_crashed(), "{err}");
    }

    #[test]
    fn a_crash_hit_by_an_errorless_call_is_followed_by_a_generate_that_runs_cold() {
        let mut r = rig(vec![Life::DiesAfter { ok: 0 }, Life::Echo]);
        let mut e = r.engine.take().unwrap();
        // count_tokens has no error channel: it estimates and moves on.
        assert!(e.count_tokens("hello world") > 0);
        assert_eq!(r.spawns.load(Ordering::SeqCst), 2);
        // A generate proceeds cold on the fresh process instead of failing.
        assert!(gen_text(&mut e).is_ok());
        assert!(gen_text(&mut e).is_ok());
        assert_eq!(r.spawns.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn a_crash_hit_by_an_errorless_call_is_reported_once_by_the_next_warm_call() {
        let mut r = rig(vec![Life::DiesAfter { ok: 0 }, Life::Echo]);
        let mut e = r.engine.take().unwrap();
        assert!(e.count_tokens("hello world") > 0);
        let err = e.warm_reset("s").unwrap_err();
        assert!(err.is_crashed(), "{err}");
        e.warm_reset("s").unwrap();
        assert_eq!(r.spawns.load(Ordering::SeqCst), 2);
    }

    /// Handshakes, then records every request it reads into `log`, acking
    /// all but `Generate`, which it hangs up on when `die`.
    fn logging_host(log: Arc<std::sync::Mutex<Vec<Request>>>, die: bool) -> std::io::Result<Link> {
        let (req_r, req_w) = pipe()?;
        let (resp_r, mut resp_w) = pipe()?;
        write_json(&mut resp_w, &Response::Hello(hello())).unwrap();
        write_json(&mut resp_w, &Response::Ready(echo_caps())).unwrap();
        std::thread::spawn(move || {
            let mut req_r = req_r;
            while let Ok(Some(req)) = read_json::<Request>(&mut req_r) {
                let is_gen = matches!(req, Request::Generate { .. });
                log.lock().unwrap().push(req);
                if is_gen && die {
                    return;
                }
                let _ = write_json(&mut resp_w, &Response::Ack);
            }
        });
        Ok(Link::from_streams(resp_r, req_w))
    }

    #[test]
    fn think_mode_and_trusted_prefix_are_replayed_after_a_respawn() {
        let log = Arc::new(std::sync::Mutex::new(Vec::new()));
        let n = Arc::new(AtomicUsize::new(0));
        let (l2, n2) = (log.clone(), n.clone());
        let mut e = PluginEngine::with_respawn(
            Box::new(move || {
                let k = n2.fetch_add(1, Ordering::SeqCst);
                logging_host(l2.clone(), k == 0).map_err(|e| EngineError::new(e.to_string()))
            }),
            "dsml41",
            Box::new(|_| {}),
        )
        .unwrap();
        e.set_think_mode(ThinkMode::Max);
        e.set_think_mode(ThinkMode::Off);
        e.set_trusted_system_prefix(42);
        assert!(gen_text(&mut e).unwrap_err().is_crashed());
        e.warm_reset("s").unwrap();
        let log = log.lock().unwrap();
        let tail: Vec<_> = log.iter().skip(4).collect();
        assert!(
            matches!(
                tail[0],
                Request::SetThinkMode {
                    mode: ThinkMode::Off
                }
            ),
            "{tail:?}"
        );
        assert!(
            matches!(tail[1], Request::SetTrustedSystemPrefix { len: 42 }),
            "{tail:?}"
        );
        assert!(matches!(tail[2], Request::WarmReset { .. }), "{tail:?}");
    }

    #[test]
    fn a_crash_reported_by_its_own_call_is_not_reported_again() {
        let mut r = rig(vec![Life::DiesAfter { ok: 0 }, Life::Echo]);
        let mut e = r.engine.take().unwrap();
        assert!(gen_text(&mut e).unwrap_err().is_crashed());
        e.warm_reset("s").unwrap();
    }

    #[test]
    fn respawns_are_capped_per_engine_lifetime() {
        let lives = vec![Life::DiesAfter { ok: 1 }; 6];
        let mut r = rig(lives);
        let mut e = r.engine.take().unwrap();
        for _ in 0..MAX_RESPAWNS {
            e.warm_reset("s").unwrap();
            assert!(gen_text(&mut e).unwrap_err().is_crashed());
        }
        assert_eq!(r.spawns.load(Ordering::SeqCst), 1 + MAX_RESPAWNS);
        e.warm_reset("s").unwrap();
        let err = gen_text(&mut e).unwrap_err();
        assert!(err.is_crashed(), "{err}");
        assert!(e.warm_reset("s").unwrap_err().is_crashed());
        assert_eq!(r.spawns.load(Ordering::SeqCst), 1 + MAX_RESPAWNS);
        assert_eq!(r.notes.lock().unwrap().len(), MAX_RESPAWNS);
    }

    /// Handshakes with `ctx` as the window, reads one request, records a
    /// Generate's id and hangs up (or, with `answer`, completes it).
    fn id_host(
        ctx: i32,
        ids: Arc<std::sync::Mutex<Vec<u64>>>,
        answer: bool,
    ) -> std::io::Result<Link> {
        let (req_r, req_w) = pipe()?;
        let (resp_r, mut resp_w) = pipe()?;
        write_json(&mut resp_w, &Response::Hello(hello())).unwrap();
        write_json(
            &mut resp_w,
            &Response::Ready(Caps {
                ctx_size: ctx,
                ..odd_caps()
            }),
        )
        .unwrap();
        std::thread::spawn(move || {
            let mut req_r = req_r;
            if let Ok(Some(Request::Generate { id, .. })) = read_json(&mut req_r) {
                ids.lock().unwrap().push(id);
                if answer {
                    let stats = GenerationStats::default();
                    let _ = write_json(&mut resp_w, &Response::Done { id, stats });
                    let _ = read_json::<Request>(&mut req_r);
                }
            }
        });
        Ok(Link::from_streams(resp_r, req_w))
    }

    #[test]
    fn generation_ids_keep_counting_across_a_respawn() {
        let ids = Arc::new(std::sync::Mutex::new(Vec::new()));
        let n = Arc::new(AtomicUsize::new(0));
        let (i2, n2) = (ids.clone(), n.clone());
        let mut e = PluginEngine::with_respawn(
            Box::new(move || {
                let k = n2.fetch_add(1, Ordering::SeqCst);
                id_host(1234, i2.clone(), k > 0).map_err(|e| EngineError::new(e.to_string()))
            }),
            "dsml41",
            Box::new(|_| {}),
        )
        .unwrap();
        assert!(gen_text(&mut e).unwrap_err().is_crashed());
        gen_text(&mut e).unwrap();
        assert_eq!(*ids.lock().unwrap(), [1, 2]);
    }

    #[test]
    fn a_respawned_plugin_with_different_capabilities_is_a_failed_restart() {
        let ids = Arc::new(std::sync::Mutex::new(Vec::new()));
        let n = Arc::new(AtomicUsize::new(0));
        let notes = Arc::new(AtomicUsize::new(0));
        let (n2, notes2) = (n.clone(), notes.clone());
        let mut e = PluginEngine::with_respawn(
            Box::new(move || {
                let k = n2.fetch_add(1, Ordering::SeqCst);
                let ctx = if k == 0 { 1234 } else { 99 };
                id_host(ctx, ids.clone(), true).map_err(|e| EngineError::new(e.to_string()))
            }),
            "dsml41",
            Box::new(move |_| {
                notes2.fetch_add(1, Ordering::SeqCst);
            }),
        )
        .unwrap();
        let err = e.warm_reset("s").unwrap_err();
        assert!(err.is_crashed(), "{err}");
        assert!(err.to_string().contains("capabilities"), "{err}");
        assert_eq!(notes.load(Ordering::SeqCst), 0);
        assert_eq!(e.ctx_size(), 1234);
        assert!(e.warm_reset("s").unwrap_err().is_crashed());
        assert_eq!(n.load(Ordering::SeqCst), 2);
    }

    /// Batch and multiplexed runs, scripted; `spin` as main prompt runs until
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
            _a: &str,
            _o: &GenerationOptions,
            interrupt: &dyn Fn() -> bool,
            on_event: &mut dyn FnMut(AsideStream, EngineEvent),
            on_stream_end: &mut dyn FnMut(AsideStream),
        ) -> Result<(GenerationStats, GenerationStats), EngineError> {
            let s = |generated, interrupted| GenerationStats {
                generated,
                interrupted,
                ..GenerationStats::default()
            };
            if main_prompt == "spin" {
                while !interrupt() {
                    on_event(AsideStream::Main, EngineEvent::Text("m".into()));
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                return Ok((s(7, true), s(8, true)));
            }
            on_event(AsideStream::Main, EngineEvent::Text("m1".into()));
            on_event(AsideStream::Aside, EngineEvent::Text("a1".into()));
            on_stream_end(AsideStream::Aside);
            on_event(AsideStream::Main, EngineEvent::Text("m2".into()));
            on_stream_end(AsideStream::Main);
            Ok((s(2, false), s(1, false)))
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

    fn connect_multi() -> PluginEngine {
        let (req_r, req_w) = pipe().unwrap();
        let (resp_r, resp_w) = pipe().unwrap();
        let info = HostInfo {
            plugin: "multi".into(),
            version: "0".into(),
            syntax_id: "dsml41".into(),
        };
        std::thread::spawn(move || {
            let _ = serve(&mut MultiEngine, &info, req_r, resp_w);
        });
        PluginEngine::from_streams(resp_r, req_w, "dsml41").unwrap()
    }

    fn run_multi(
        e: &mut PluginEngine,
        main: &str,
        interrupt: &dyn Fn() -> bool,
    ) -> (Vec<String>, (GenerationStats, GenerationStats)) {
        let log = std::cell::RefCell::new(Vec::new());
        let stats = e
            .generate_multiplexed(
                main,
                "side",
                &GenerationOptions::default(),
                interrupt,
                &mut |s, ev| {
                    if let EngineEvent::Text(t) = ev {
                        log.borrow_mut().push(format!("{s:?}:{t}"));
                    }
                },
                &mut |s| log.borrow_mut().push(format!("end {s:?}")),
            )
            .unwrap();
        (log.into_inner(), stats)
    }

    #[test]
    fn multiplexed_events_reach_the_callbacks_tagged_and_in_order() {
        let mut e = connect_multi();
        assert!(e.supports_multiplexing() && e.supports_batch_fanout());
        let (log, (main, aside)) = run_multi(&mut e, "go", &|| false);
        assert_eq!(
            log,
            ["Main:m1", "Aside:a1", "end Aside", "Main:m2", "end Main"]
        );
        assert_eq!((main.generated, aside.generated), (2, 1));
    }

    #[test]
    fn cancelling_a_multiplexed_run_returns_both_stats() {
        let mut e = connect_multi();
        let stop = std::sync::atomic::AtomicBool::new(false);
        let mut seen = 0usize;
        let stats = e
            .generate_multiplexed(
                "spin",
                "side",
                &GenerationOptions::default(),
                &|| stop.load(std::sync::atomic::Ordering::Relaxed),
                &mut |_, _| {
                    seen += 1;
                    if seen == 3 {
                        stop.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                },
                &mut |_| {},
            )
            .unwrap();
        assert!(stats.0.interrupted && stats.1.interrupted);
        assert_eq!((stats.0.generated, stats.1.generated), (7, 8));
        // The link survives.
        let (log, _) = run_multi(&mut e, "go", &|| false);
        assert_eq!(log.len(), 5);
    }

    #[test]
    fn a_batch_gives_one_result_per_prompt_in_order_with_slot_events() {
        let mut e = connect_multi();
        let mut slots = Vec::new();
        let r = e
            .generate_batch(
                &["x", "bad", "z"],
                &GenerationOptions::default(),
                &|| false,
                &mut |slot, ev| {
                    if let EngineEvent::Text(t) = ev {
                        slots.push((slot, t));
                    }
                },
            )
            .expect("supported");
        assert_eq!(
            slots,
            [(2, "z".to_string()), (1, "bad".into()), (0, "x".into())]
        );
        assert_eq!(r.len(), 3);
        assert!(matches!(&r[0], Ok((t, _)) if t == "r:x"));
        assert!(matches!(&r[1], Err(err) if err.to_string().contains("slot refused")));
        assert!(matches!(&r[2], Ok((t, _)) if t == "r:z"));
    }

    #[test]
    fn a_plugin_without_batch_or_multiplexing_gets_none_and_unsupported_on_an_empty_wire() {
        let (resp_r, mut resp_w) = pipe().unwrap();
        let (mut req_r, req_w) = pipe().unwrap();
        let mut caps = odd_caps();
        caps.supports_multiplexing = false;
        caps.supports_batch_fanout = false;
        write_json(&mut resp_w, &Response::Hello(hello())).unwrap();
        write_json(&mut resp_w, &Response::Ready(caps)).unwrap();
        let mut e = PluginEngine::from_streams(resp_r, req_w, "dsml41").unwrap();
        assert!(!e.supports_multiplexing() && !e.supports_batch_fanout());
        let o = GenerationOptions::default();
        assert!(
            e.generate_batch(&["x"], &o, &|| false, &mut |_, _| {})
                .is_none()
        );
        let r = e.generate_multiplexed("m", "a", &o, &|| false, &mut |_, _| {}, &mut |_| {});
        assert!(r.unwrap_err().is_unsupported());
        drop(e);
        let first: Option<Request> = read_json(&mut req_r).unwrap();
        assert!(matches!(first, Some(Request::Shutdown)), "{first:?}");
    }

    /// A session that is a counter and a system prompt, with handles,
    /// steering and vision. A panic in `count_tokens("die")` kills the host
    /// thread, which the client sees as a crash.
    #[derive(Debug, Default)]
    struct HandleEngine {
        n: u32,
        system: String,
        snaps: std::collections::HashMap<u64, (u32, String)>,
        next: u64,
        steering: Option<f32>,
        pending: Arc<std::sync::Mutex<Vec<String>>>,
    }
    impl Engine for HandleEngine {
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
            4096
        }
        fn count_tokens(&self, text: &str) -> i32 {
            assert!(text != "die", "scripted crash");
            1
        }
        fn warm_reset(&mut self, system: &str) -> Result<(), EngineError> {
            self.n = 0;
            self.system = system.to_string();
            Ok(())
        }
        fn warm_append(&mut self, _t: Option<&str>) -> Result<(), EngineError> {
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
        fn set_steering_direction(&mut self, file: &Path, ffn: f32) -> Result<(), EngineError> {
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
            let mut e = VisionEmbedding::opaque(0, 9);
            e.fingerprint = [u8::try_from(path.len()).unwrap(); 32];
            Ok(e)
        }
        fn set_pending_images(&mut self, images: Vec<(String, VisionImage)>) {
            let mut p = self.pending.lock().unwrap();
            p.extend(images.into_iter().map(|(s, _)| s));
        }
    }

    fn handle_host() -> std::io::Result<Link> {
        let (req_r, req_w) = pipe()?;
        let (resp_r, resp_w) = pipe()?;
        let info = HostInfo {
            plugin: "handles".into(),
            version: "0".into(),
            syntax_id: "dsml41".into(),
        };
        std::thread::spawn(move || {
            let mut e = HandleEngine {
                steering: Some(1.0),
                ..HandleEngine::default()
            };
            let _ = serve(&mut e, &info, req_r, resp_w);
        });
        Ok(Link::from_streams(resp_r, req_w))
    }

    fn handle_engine() -> PluginEngine {
        PluginEngine::with_respawn(
            Box::new(|| handle_host().map_err(|e| EngineError::new(format!("cannot start: {e}")))),
            "dsml41",
            Box::new(|_| {}),
        )
        .unwrap()
    }

    fn state(e: &mut PluginEngine) -> (i32, i32) {
        let k = e.kv_reuse_probe("", ThinkMode::default()).unwrap();
        (k.live, k.common)
    }

    #[test]
    fn steering_setters_round_trip_and_their_result_maps_back() {
        let mut e = handle_engine();
        assert_eq!(e.steering_ffn(), Some(1.0));
        e.set_steering_ffn(2.5).unwrap();
        assert_eq!(e.steering_ffn(), Some(2.5));
        let err = e.set_steering_ffn(-1.0).unwrap_err();
        assert!(err.to_string().contains("negative scale"), "{err}");
        assert_eq!(e.steering_ffn(), Some(2.5), "a refusal changes nothing");
        e.set_steering_direction(Path::new("/x/a.vec"), 3.0)
            .unwrap();
        assert_eq!(e.steering_ffn(), Some(3.0));
        let err = e
            .set_steering_direction(Path::new("/x/a.txt"), 4.0)
            .unwrap_err();
        assert!(err.to_string().contains("not a vector"), "{err}");
    }

    #[test]
    fn steering_on_a_plugin_without_it_sends_nothing() {
        let (req_r, req_w) = pipe().unwrap();
        let (resp_r, resp_w) = pipe().unwrap();
        let info = HostInfo {
            plugin: "echo".into(),
            version: "0".into(),
            syntax_id: "dsml41".into(),
        };
        std::thread::spawn(move || {
            let mut e = EchoEngine::new(4096);
            let _ = serve(&mut e, &info, req_r, resp_w);
        });
        let mut e = PluginEngine::from_streams(resp_r, req_w, "dsml41").unwrap();
        assert_eq!(e.steering_ffn(), None);
        assert!(e.set_steering_ffn(1.0).is_err());
        assert!(e.set_steering_direction(Path::new("/a.vec"), 1.0).is_err());
        assert!(!e.has_vision());
        assert!(e.vision_encode_file("/a.png").unwrap_err().is_unsupported());
        assert!(!e.supports_handles());
        assert!(e.snapshot_handle().unwrap_err().is_unsupported());
        assert!(e.restore_handle(1).unwrap_err().is_unsupported());
        assert!(
            e.reset_and_load_handle("s", 1)
                .unwrap_err()
                .is_unsupported()
        );
        // Still in step: nothing stray was sent.
        assert!(e.count_tokens("abcd") >= 1);
    }

    #[test]
    fn vision_encode_gives_an_opaque_embedding_and_pending_images_resolve_by_id() {
        let mut e = handle_engine();
        assert!(e.has_vision());
        let emb = e.vision_encode_file("/a.png").unwrap();
        assert_eq!(emb.token_count, 9);
        assert!(emb.data.is_empty(), "embedding bytes never cross the pipe");
        assert!(emb.opaque_id().is_some());
        assert!(e.vision_encode_file("/a.bad").is_err());
        let img = VisionImage {
            path: "/a.png".into(),
            embedding: emb,
        };
        e.set_pending_images(vec![("[user]\nhi\n".into(), img.clone())]);
        // An embedding the plugin never issued is refused by the host, which
        // leaves the earlier set in place (observed through the next call).
        let stranger = VisionImage {
            path: "/z.png".into(),
            embedding: VisionEmbedding::opaque(12345, 1),
        };
        e.set_pending_images(vec![("[user]\nbye\n".into(), stranger)]);
        // A non-opaque embedding has no id and is dropped client-side.
        let local = VisionImage {
            path: "/l.png".into(),
            embedding: VisionEmbedding {
                data: vec![0.0],
                token_count: 1,
                layout: 0,
                grid_width: 0,
                grid_height: 0,
                width: 0,
                height: 0,
                content_width: 0,
                content_height: 0,
                fingerprint: [3; 32],
            },
        };
        e.set_pending_images(vec![("[user]\nlocal\n".into(), local)]);
        assert!(e.count_tokens("x") >= 1, "the link is still in step");
    }

    #[test]
    fn snapshot_mutate_restore_returns_the_session_to_the_snapshot() {
        let mut e = handle_engine();
        assert!(e.supports_handles());
        e.warm_reset("abc").unwrap();
        e.warm_append(None).unwrap();
        let h = e.snapshot_handle().unwrap();
        for _ in 0..3 {
            e.warm_append(None).unwrap();
        }
        assert_eq!(state(&mut e), (4, 3));
        e.restore_handle(h).unwrap();
        assert_eq!(state(&mut e), (1, 3));
    }

    #[test]
    fn reset_and_load_is_one_request_and_leaves_the_restored_state() {
        let mut e = handle_engine();
        e.warm_reset("abc").unwrap();
        e.warm_append(None).unwrap();
        let h = e.snapshot_handle().unwrap();
        e.warm_append(None).unwrap();
        e.reset_and_load_handle("new-system", h).unwrap();
        assert_eq!(state(&mut e), (1, 3));
        // The host refuses an id it never issued with one Failed, not a hang.
        let (req_r, req_w) = pipe().unwrap();
        let (resp_r, mut resp_w) = pipe().unwrap();
        write_json(&mut resp_w, &Response::Hello(hello())).unwrap();
        write_json(&mut resp_w, &Response::Ready(odd_caps())).unwrap();
        let mut e2 = PluginEngine::from_streams(resp_r, req_w, "dsml41").unwrap();
        // The handle was never issued here, so it is lost without a request.
        assert_eq!(
            e2.reset_and_load_handle("s", 77).unwrap_err().to_string(),
            "handle lost"
        );
        let mut req_r = req_r;
        drop(e2);
        // Only the Shutdown from drop is on the wire: no ResetAndLoad was sent.
        assert!(matches!(
            read_json::<Request>(&mut req_r).unwrap(),
            Some(Request::Shutdown) | None
        ));
    }

    #[test]
    fn a_dropped_handle_cannot_be_restored() {
        let mut e = handle_engine();
        let h = e.snapshot_handle().unwrap();
        e.drop_handle(h);
        let err = e.restore_handle(h).unwrap_err();
        assert_eq!(err.to_string(), "handle lost");
        // Dropping an unknown handle is harmless.
        e.drop_handle(999);
    }

    #[test]
    fn after_a_respawn_an_old_handle_is_lost_and_a_fresh_snapshot_works() {
        let mut e = handle_engine();
        e.warm_reset("abc").unwrap();
        let old = e.snapshot_handle().unwrap();
        // Kill the plugin: the panic ends its serving thread and the pipes.
        let _ = e.count_tokens("die");
        // The respawned process has an empty session; a call that can report
        // an error learns of the crash (or the lost handle) first.
        let err = e.restore_handle(old).unwrap_err();
        assert_eq!(err.to_string(), "handle lost");
        // The replacement issues a handle of its own, which works. Its
        // numbering restarts, so the old number may even coincide; the old one
        // stays lost because the client forgot it at the respawn.
        e.warm_reset("xyz").unwrap();
        e.warm_append(None).unwrap();
        let fresh = e.snapshot_handle().unwrap();
        e.warm_append(None).unwrap();
        e.restore_handle(fresh).unwrap();
        assert_eq!(state(&mut e), (1, 3));
    }

    #[test]
    fn a_second_engine_never_honours_the_first_ones_handle() {
        // A GPU-yield reopen builds a fresh `PluginEngine`; its epoch must
        // differ so the dropped engine's handle is lost, not aliased.
        let mut a = handle_engine();
        a.warm_reset("abc").unwrap();
        let ha = a.snapshot_handle().unwrap();
        let mut b = handle_engine();
        b.warm_reset("abc").unwrap();
        let hb = b.snapshot_handle().unwrap();
        assert_eq!(ha & HANDLE_ID_MASK, hb & HANDLE_ID_MASK);
        assert_ne!(ha, hb);
        assert_eq!(b.restore_handle(ha).unwrap_err().to_string(), "handle lost");
        b.restore_handle(hb).unwrap();
    }

    #[test]
    fn a_reissued_plugin_number_does_not_revive_a_stale_handle() {
        let mut e = handle_engine();
        e.warm_reset("abc").unwrap();
        let h1 = e.snapshot_handle().unwrap();
        let _ = e.count_tokens("die");
        // The first fallible call reports the crash once.
        assert!(e.warm_reset("xyz").unwrap_err().is_crashed());
        // The replacement numbers from 1 again, so its first handle carries
        // the same plugin-side number as h1 under a newer epoch.
        e.warm_reset("xyz").unwrap();
        let h2 = e.snapshot_handle().unwrap();
        assert_ne!(h1, h2, "the epoch tells them apart");
        assert_eq!(h1 & HANDLE_ID_MASK, h2 & HANDLE_ID_MASK);
        assert_eq!(e.restore_handle(h1).unwrap_err().to_string(), "handle lost");
        assert_eq!(
            e.reset_and_load_handle("s", h1).unwrap_err().to_string(),
            "handle lost"
        );
        e.drop_handle(h1);
        e.restore_handle(h2).unwrap();
    }
}
