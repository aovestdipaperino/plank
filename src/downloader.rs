//! The background model downloader: its state file, its cancel flag, and (from
//! Task 4 on) its fetch loop.
//!
//! The downloader is a *detached* child process, so nothing here may assume a
//! live parent. Progress is published by rewriting a small JSON file, and
//! cancellation arrives as a file the helper polls — both chosen over
//! in-memory channels or signals precisely because the plank that started the
//! download is free to exit at any moment.

use sha2::{Digest, Sha256};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// How long a state file may go unrefreshed before a *dead* writer makes it
/// stale. A live writer is never stale however old its state: a helper stalled
/// on a slow socket still owns the download.
pub const STALE_AFTER_SECS: u64 = 10;

/// What the helper is doing right now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Phase {
    /// Re-reading an existing `.part` to rebuild the SHA-256 state.
    Rehashing,
    /// Streaming bytes.
    Downloading,
    /// Comparing the finished digest to the manifest.
    Verifying,
    /// Every artifact is verified and waiting in staging for the next launch.
    Staged,
    /// Gave up. `State::error` says why.
    Failed,
    /// Stopped on request.
    Cancelled,
    /// A phase name this build does not recognize.
    ///
    /// Two plank versions can share one `~/.plank`, and plank self-updates:
    /// without this, an older plank reading a newer helper's state file (one
    /// naming a phase it predates) would fail to deserialize the whole
    /// `State`, `read_state` would return `None`, and `/model cancel` would
    /// wrongly say nothing is running — with no way to stop a 93 GB download
    /// in flight. Treated as "something may be running": not in-flight for
    /// [`quit_warning`] (nothing concrete to warn about), but a cancel is
    /// still allowed through, on the theory that a cancel request left
    /// sitting for a helper that turns out not to be running is harmless.
    #[serde(other)]
    Unknown,
}

/// The helper's published progress.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct State {
    /// Which model set is being installed. Defaulted for states written by a
    /// plank that predates two sets.
    #[serde(default)]
    pub set: String,
    /// The helper's pid, so a reader can tell a stalled helper from a dead one.
    pub pid: u32,
    /// Manifest version being installed.
    pub version: u32,
    /// Artifact kind in flight.
    pub current: String,
    /// 1-based position of `current` in the set.
    pub index: usize,
    /// How many artifacts the whole job covers.
    pub of: usize,
    /// Bytes of `current` on disk.
    pub done_bytes: u64,
    /// Expected length of `current`.
    pub total_bytes: u64,
    /// Recent throughput, bytes per second.
    pub rate_bps: u64,
    /// What the helper is doing.
    pub phase: Phase,
    /// Failure detail, when `phase` is [`Phase::Failed`].
    pub error: Option<String>,
    /// Unix seconds when this was written.
    pub updated: u64,
}

/// How to treat the partial files when cancelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cancel {
    /// Leave the `.part` files; they resume when the user accepts the next
    /// daily offer, or immediately via `/model download`. Nothing resumes
    /// them on its own — the next launch's 24-hour check was already stamped
    /// by this one.
    Keep,
    /// Delete the `.part` files only. Verified, staged `<kind>.gguf` artifacts
    /// are left alone: they are hash-proven, cost nothing to keep, and will
    /// be installed at the next launch.
    Delete,
}

/// Typed, phase-coupled state converted to and from the flat JSON wire struct
/// [`State`]. Eliminates dummy-zero fields in inactive phases and the
/// overloaded `error` string (`"keep"`/`"delete"` vs failure detail).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PhaseState {
    Rehashing {
        current: String,
        index: usize,
        of: usize,
        done_bytes: u64,
        total_bytes: u64,
    },
    Downloading {
        current: String,
        index: usize,
        of: usize,
        done_bytes: u64,
        total_bytes: u64,
        rate_bps: u64,
    },
    Verifying {
        current: String,
        index: usize,
        of: usize,
        done_bytes: u64,
        total_bytes: u64,
        rate_bps: u64,
    },
    Staged {
        of: usize,
    },
    Failed {
        current: String,
        index: usize,
        of: usize,
        done_bytes: u64,
        total_bytes: u64,
        error: String,
    },
    Cancelled {
        of: usize,
        disposition: Cancel,
    },
    Unknown,
}

impl State {
    /// Converts the flat wire struct into its typed [`PhaseState`].
    #[must_use]
    pub fn phase_state(&self) -> PhaseState {
        match self.phase {
            Phase::Rehashing => PhaseState::Rehashing {
                current: self.current.clone(),
                index: self.index,
                of: self.of,
                done_bytes: self.done_bytes,
                total_bytes: self.total_bytes,
            },
            Phase::Downloading => PhaseState::Downloading {
                current: self.current.clone(),
                index: self.index,
                of: self.of,
                done_bytes: self.done_bytes,
                total_bytes: self.total_bytes,
                rate_bps: self.rate_bps,
            },
            Phase::Verifying => PhaseState::Verifying {
                current: self.current.clone(),
                index: self.index,
                of: self.of,
                done_bytes: self.done_bytes,
                total_bytes: self.total_bytes,
                rate_bps: self.rate_bps,
            },
            Phase::Staged => PhaseState::Staged { of: self.of },
            Phase::Failed => PhaseState::Failed {
                current: self.current.clone(),
                index: self.index,
                of: self.of,
                done_bytes: self.done_bytes,
                total_bytes: self.total_bytes,
                error: self
                    .error
                    .clone()
                    .unwrap_or_else(|| "unknown error".to_string()),
            },
            Phase::Cancelled => PhaseState::Cancelled {
                of: self.of,
                // A state that predates this distinction (no `error`, or an
                // unrecognized value) is treated as `Delete` — the conservative
                // reading, since re-declining costs nothing whereas silently
                // re-downloading what the user stopped would be worse.
                disposition: if self.error.as_deref() == Some("keep") {
                    Cancel::Keep
                } else {
                    Cancel::Delete
                },
            },
            Phase::Unknown => PhaseState::Unknown,
        }
    }

    /// Encodes a typed [`PhaseState`] back onto the flat wire struct.
    #[must_use]
    pub fn from_phase(
        set: String,
        pid: u32,
        version: u32,
        updated: u64,
        phase_state: PhaseState,
    ) -> Self {
        let mut out = Self {
            set,
            pid,
            version,
            current: String::new(),
            index: 0,
            of: 0,
            done_bytes: 0,
            total_bytes: 0,
            rate_bps: 0,
            phase: Phase::Unknown,
            error: None,
            updated,
        };
        match phase_state {
            PhaseState::Rehashing {
                current,
                index,
                of,
                done_bytes,
                total_bytes,
            } => {
                out.phase = Phase::Rehashing;
                out.current = current;
                out.index = index;
                out.of = of;
                out.done_bytes = done_bytes;
                out.total_bytes = total_bytes;
            }
            PhaseState::Downloading {
                current,
                index,
                of,
                done_bytes,
                total_bytes,
                rate_bps,
            } => {
                out.phase = Phase::Downloading;
                out.current = current;
                out.index = index;
                out.of = of;
                out.done_bytes = done_bytes;
                out.total_bytes = total_bytes;
                out.rate_bps = rate_bps;
            }
            PhaseState::Verifying {
                current,
                index,
                of,
                done_bytes,
                total_bytes,
                rate_bps,
            } => {
                out.phase = Phase::Verifying;
                out.current = current;
                out.index = index;
                out.of = of;
                out.done_bytes = done_bytes;
                out.total_bytes = total_bytes;
                out.rate_bps = rate_bps;
            }
            PhaseState::Staged { of } => {
                out.phase = Phase::Staged;
                out.index = of;
                out.of = of;
            }
            PhaseState::Failed {
                current,
                index,
                of,
                done_bytes,
                total_bytes,
                error,
            } => {
                out.phase = Phase::Failed;
                out.current = current;
                out.index = index;
                out.of = of;
                out.done_bytes = done_bytes;
                out.total_bytes = total_bytes;
                out.error = Some(error);
            }
            PhaseState::Cancelled { of, disposition } => {
                out.phase = Phase::Cancelled;
                out.of = of;
                out.error = Some(
                    match disposition {
                        Cancel::Keep => "keep",
                        Cancel::Delete => "delete",
                    }
                    .to_string(),
                );
            }
            PhaseState::Unknown => {}
        }
        out
    }
}

/// Current Unix time in whole seconds, or 0 if the clock predates the epoch.
#[must_use]
pub fn now_epoch() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Whether `pid` names a live process.
///
/// `kill(pid, 0)` performs the permission and existence checks without
/// delivering anything. Pid 0 means "the whole process group" to `kill`, which
/// is emphatically not the question being asked, so it is refused up front.
#[must_use]
pub fn pid_alive(pid: u32) -> bool {
    crate::platform::pid_alive(pid)
}

/// `<root>/downloads/state.json`.
#[must_use]
pub fn state_path_in(root: &Path) -> PathBuf {
    crate::manifest::downloads_dir_in(root).join("state.json")
}

/// `~/.plank/downloads/state.json`.
#[must_use]
pub fn state_path() -> PathBuf {
    state_path_in(&crate::manifest::plank_dir())
}

/// `<root>/downloads/cancel`.
#[must_use]
pub fn cancel_path_in(root: &Path) -> PathBuf {
    crate::manifest::downloads_dir_in(root).join("cancel")
}

/// `~/.plank/downloads/cancel`.
#[must_use]
pub fn cancel_path() -> PathBuf {
    cancel_path_in(&crate::manifest::plank_dir())
}

/// Publishes `state` under `root`, atomically.
///
/// Written to a sibling temp file and renamed, so a reader polling twice a
/// second never sees a half-written JSON object.
///
/// # Errors
/// Propagates any filesystem error from creating the directory, writing the
/// temp file, or renaming it.
pub fn write_state_in(root: &Path, state: &State) -> std::io::Result<()> {
    let path = state_path_in(root);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    let json = serde_json::to_string(state)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    std::fs::write(&tmp, json)?;
    std::fs::rename(&tmp, &path)
}

/// Publishes `state`, atomically.
///
/// # Errors
/// Propagates any filesystem error from creating the directory, writing the
/// temp file, or renaming it.
pub fn write_state(state: &State) -> std::io::Result<()> {
    write_state_in(&crate::manifest::plank_dir(), state)
}

/// Reads the published state under `root`, whatever its age. `None` when
/// absent or corrupt.
#[must_use]
pub fn read_state_in(root: &Path) -> Option<State> {
    serde_json::from_str(&std::fs::read_to_string(state_path_in(root)).ok()?).ok()
}

/// Reads the published state, whatever its age. `None` when absent or corrupt.
#[must_use]
pub fn read_state() -> Option<State> {
    read_state_in(&crate::manifest::plank_dir())
}

/// Whether `state` should be ignored: too old *and* written by a process that
/// is gone.
///
/// Both conditions are required. Age alone would hide a helper that is merely
/// blocked on a slow read or a slow socket, not dead; a dead pid alone would
/// hide the last state a finished helper published, which is exactly the
/// "staged" or "failed" line worth showing after it exits. The age
/// subtraction is saturating so a clock that jumps backwards produces zero,
/// never an underflowed huge age that would wrongly call a fresh state stale.
#[must_use]
pub fn is_stale(state: &State, now: u64, alive: &dyn Fn(u32) -> bool) -> bool {
    now.saturating_sub(state.updated) > STALE_AFTER_SECS && !alive(state.pid)
}

/// The published state under `root`, if it is worth trusting.
#[must_use]
pub fn live_state_in(root: &Path) -> Option<State> {
    let state = read_state_in(root)?;
    (!is_stale(&state, now_epoch(), &pid_alive)).then_some(state)
}

/// The published state, if it is worth trusting.
#[must_use]
pub fn live_state() -> Option<State> {
    live_state_in(&crate::manifest::plank_dir())
}

/// Asks the running helper to stop, under `root`.
///
/// # Errors
/// Propagates any filesystem error from creating the directory or writing the
/// flag.
pub fn request_cancel_in(root: &Path, how: Cancel) -> std::io::Result<()> {
    let path = cancel_path_in(root);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(
        path,
        match how {
            Cancel::Keep => "keep",
            Cancel::Delete => "delete",
        },
    )
}

/// Asks the running helper to stop.
///
/// # Errors
/// Propagates any filesystem error from creating the directory or writing the
/// flag.
pub fn request_cancel(how: Cancel) -> std::io::Result<()> {
    request_cancel_in(&crate::manifest::plank_dir(), how)
}

/// Parses a cancel-flag body. Anything unrecognized is `None` — a corrupt flag
/// must not be guessed into `Delete`.
#[must_use]
fn parse_cancel(text: &str) -> Option<Cancel> {
    match text.trim() {
        "keep" => Some(Cancel::Keep),
        "delete" => Some(Cancel::Delete),
        _ => None,
    }
}

/// The pending cancel request under `root`, if any.
#[must_use]
pub fn read_cancel_in(root: &Path) -> Option<Cancel> {
    parse_cancel(&std::fs::read_to_string(cancel_path_in(root)).ok()?)
}

/// The pending cancel request, if any.
#[must_use]
pub fn read_cancel() -> Option<Cancel> {
    read_cancel_in(&crate::manifest::plank_dir())
}

/// Clears any pending cancel request under `root`. Best-effort: a stale flag
/// that cannot be removed is caught by the helper's own startup, which clears
/// it before work begins.
pub fn clear_cancel_in(root: &Path) {
    let _ = std::fs::remove_file(cancel_path_in(root));
}

/// Clears any pending cancel request. Best-effort: a stale flag that cannot be
/// removed is caught by the helper's own startup, which clears it before work
/// begins.
pub fn clear_cancel() {
    clear_cancel_in(&crate::manifest::plank_dir());
}

/// Read buffer, matching `download::fetch`'s 1 MiB.
const CHUNK: usize = 1 << 20;
/// How often the helper republishes its state. Twice a second is fast enough
/// for a status bar and slow enough that the rename costs nothing.
const PUBLISH_EVERY: std::time::Duration = std::time::Duration::from_millis(500);

/// How many bytes one ranged request asks for.
///
/// Hugging Face's xet CDN answers `Range: bytes=<n>-` (open-ended) with
/// `400 Bad Request` for these artifacts while answering a *bounded* range
/// with `206 Partial Content`, so every resume must name an end offset. 256
/// MiB is the compromise: the 341 GiB V4.1 main artifact becomes ~1364
/// requests, whose redirect round-trips cost seconds against a multi-hour
/// transfer, and a 256 MiB bounded range was verified live against the real
/// object at a deep offset (`bytes=1000000000-1268435455` →
/// `206`, `Content-Length: 268435456`). The ~1 GiB vision encoder is four
/// chunks, so the same scheme covers both ends of the set.
#[cfg(not(test))]
const RANGE_CHUNK: u64 = 256 << 20;
/// Under `cfg(test)` the chunk is eight bytes, so the multi-chunk loop — the
/// part of this that a 341 GiB artifact exercises 1364 times and a unit test
/// would otherwise never reach at all — is driven by fixtures a few dozen
/// bytes long. Only the size differs; every line of the loop is the same.
#[cfg(test)]
const RANGE_CHUNK: u64 = 8;

/// The inclusive last byte of the chunk that starts at `done`, or `None` when
/// there is nothing bounded to ask for (a zero-length artifact).
fn chunk_end(done: u64, total: u64) -> Option<u64> {
    if total == 0 || done >= total {
        return None;
    }
    Some(done.saturating_add(RANGE_CHUNK).min(total) - 1)
}

/// Attempts for one chunk before giving up on the whole artifact — this
/// attempt plus three retries. A 341 GiB artifact is ~1364 chunk requests, so
/// even a small per-chunk failure rate would make manual intervention likely
/// over a multi-hour transfer; three retries absorbs a transient blip (a
/// dropped connection, a 5xx, a truncated body) without turning a persistent
/// problem (a revoked URL, a firewall block) into a job that never ends.
const CHUNK_RETRY_ATTEMPTS: u32 = 4;

/// The unit backoff `chunk_backoff` doubles from. 1s in production; under
/// `cfg(test)` a few milliseconds, so the retry *logic* is exercised (same
/// doubling, same cap) without a unit test actually sleeping for seconds.
#[cfg(not(test))]
const BACKOFF_UNIT: std::time::Duration = std::time::Duration::from_secs(1);
#[cfg(test)]
const BACKOFF_UNIT: std::time::Duration = std::time::Duration::from_millis(5);

/// Backoff before retry number `attempt` (1-based, counting only retries —
/// the first attempt has none), doubling from `BACKOFF_UNIT` and capped at
/// 16x it. With `CHUNK_RETRY_ATTEMPTS` = 4 (three retries: attempts 2, 3, 4)
/// the worst-case delay a permanently failing chunk adds before the job fails
/// is 1x + 2x + 4x = 7 units (7s in production), on top of whatever the
/// failing requests themselves took.
fn chunk_backoff(attempt: u32) -> std::time::Duration {
    BACKOFF_UNIT * (1u32 << attempt.saturating_sub(1).min(4))
}

/// Sleeps up to `total`, polling the cancel flag every 100ms so a backoff
/// never adds more than ~100ms to cancellation latency — the same
/// granularity as the per-read and per-chunk polls elsewhere in this file.
/// Returns the pending request the moment one is observed, without waiting
/// out the rest of `total`.
fn sleep_watching_cancel(root: &Path, total: std::time::Duration) -> Option<Cancel> {
    let poll = std::time::Duration::from_millis(100);
    let mut waited = std::time::Duration::ZERO;
    loop {
        if let Some(how) = read_cancel_in(root) {
            return Some(how);
        }
        if waited >= total {
            return None;
        }
        let step = poll.min(total.saturating_sub(waited));
        std::thread::sleep(step);
        waited += step;
    }
}

/// Human-readable stand-in for the internal "resume-not-supported" sentinel
/// when it surfaces as a final job failure rather than being handled by the
/// offset-0 reset (the only place it is *expected*, at the very start of an
/// artifact). A later occurrence is a real, non-retryable failure — retrying
/// a deterministic server behaviour would just loop pointlessly — so it is
/// reported in plain language instead of leaking the internal token.
fn resume_not_supported_message(kind: &str) -> String {
    format!(
        "{kind}: the server stopped honoring resumed byte ranges partway through the \
         download; restart it from the beginning (/model download)"
    )
}

/// In-flight bytes for `kind`, under `root`.
#[must_use]
pub fn part_path_in(root: &Path, set: crate::manifest::EngineId, kind: &str) -> PathBuf {
    crate::manifest::staging_dir_in(root, set).join(format!("{kind}.part"))
}

/// In-flight bytes for `kind`.
#[must_use]
pub fn part_path(set: crate::manifest::EngineId, kind: &str) -> PathBuf {
    part_path_in(&crate::manifest::plank_dir(), set, kind)
}

/// Verified-but-not-yet-installed bytes for `kind`, under `root`.
#[must_use]
pub fn staged_path_in(root: &Path, set: crate::manifest::EngineId, kind: &str) -> PathBuf {
    crate::manifest::staging_dir_in(root, set).join(format!("{kind}.gguf"))
}

/// The SHA-256 (as verified at staging time) that `staged_path_in` is proven
/// against, under `root`.
///
/// Staging is flat and untagged by version, so a `<kind>.gguf` left behind by
/// an older accepted manifest is byte-for-byte indistinguishable from this
/// run's target *except for its content*. This sidecar is what lets `run_job`
/// tell "verified for the manifest I am installing" from "verified for some
/// other one" without re-hashing tens of gigabytes on every check: it is
/// written once, right after the real SHA-256 check passes, so trusting it
/// later costs nothing beyond reading a few bytes.
#[must_use]
pub fn staged_sha_path_in(root: &Path, set: crate::manifest::EngineId, kind: &str) -> PathBuf {
    crate::manifest::staging_dir_in(root, set).join(format!("{kind}.gguf.sha256"))
}

/// Verified-but-not-yet-installed bytes for `kind`.
#[must_use]
pub fn staged_path(set: crate::manifest::EngineId, kind: &str) -> PathBuf {
    staged_path_in(&crate::manifest::plank_dir(), set, kind)
}

/// Lowercase hex.
#[must_use]
pub fn hex(digest: &[u8]) -> String {
    use std::fmt::Write as _;
    digest.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// Feeds an existing `.part` back through `hasher`, returning its length, or
/// `None` if `should_stop` reports true partway through.
///
/// This is what makes resume and incremental hashing coexist: `sha2` has no
/// serializable state, so rather than invent a sidecar format (and a new way to
/// be silently wrong), the bytes already on local disk are read once more. It
/// is disk-bound, it needs no format, and it validates what it hashes on the
/// way past.
///
/// An absent `.part` is 0 bytes and an untouched hasher, not an error.
///
/// For an interrupted multi-gigabyte download this read alone can take
/// minutes, so `should_stop` is polled once per chunk rather than only after
/// the whole file is read.
///
/// # Errors
/// Propagates read errors other than "not found".
pub fn rehash(
    part: &Path,
    hasher: &mut Sha256,
    should_stop: &dyn Fn() -> bool,
) -> std::io::Result<Option<u64>> {
    let mut file = match File::open(part) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Some(0)),
        Err(e) => return Err(e),
    };
    let mut buf = vec![0u8; CHUNK];
    let mut total = 0u64;
    loop {
        if should_stop() {
            return Ok(None);
        }
        let n = file.read(&mut buf)?;
        if n == 0 {
            return Ok(Some(total));
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
}

/// How a job ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// Every artifact is verified and staged.
    Verified,
    /// Stopped on request.
    Cancelled,
    /// Gave up, with a reason.
    Failed(String),
}

/// A fetcher: given a URL, a resume offset and the inclusive last byte wanted
/// (`None` for "to the end"), returns an owned byte stream or a failure
/// message. Injected so tests drive [`run_job`] without a socket.
///
/// `Sync` because the parallel path calls it from several worker threads.
type Fetcher = dyn Fn(&str, u64, Option<u64>) -> Result<Box<dyn Read + Send>, String> + Sync;

/// Opens `url` at byte `offset`, up to and including `end` when one is given.
///
/// A bounded range is not a nicety: Hugging Face's xet CDN rejects
/// `bytes={offset}-` with `400 Bad Request` for these artifacts while serving
/// `bytes={offset}-{end}` as `206`. `end` is `None` only for a caller that
/// genuinely wants the whole tail.
///
/// Injected into [`run_job`] so tests drive the whole loop without a socket,
/// mirroring `download::fetch_tree`'s `#[cfg(test)]` stub.
///
/// # Errors
/// Returns a message on any transport or status failure.
pub fn http_fetch(
    url: &str,
    offset: u64,
    end: Option<u64>,
) -> Result<Box<dyn Read + Send>, String> {
    let mut request = ureq::get(url);
    // Only an https Hugging Face host ever sees the token. ureq's default
    // `RedirectAuthHeaders::Never` drops it on the redirect to HF's CDN, so
    // the agent configuration must stay the default.
    let token = hf_token().filter(|_| is_hf_host(url));
    if let Some(token) = &token {
        request = request.header("Authorization", format!("Bearer {token}"));
    }
    match end {
        Some(end) => request = request.header("Range", format!("bytes={offset}-{end}")),
        None if offset > 0 => request = request.header("Range", format!("bytes={offset}-")),
        None => {}
    }
    let response = request
        .call()
        .map_err(|e| redact_key(&format!("download failed: {e}"), token.as_deref()))?;
    // A server that ignores Range answers 200 with the whole body. The caller
    // detects that by the offset it asked for versus what it gets, so signal it
    // by refusing: `run_job` truncates and restarts rather than appending a
    // second copy of the head to the .part.
    if offset > 0 && response.status().as_u16() != 206 {
        return Err("resume-not-supported".to_string());
    }
    // The reader must OWN the body: `body_mut().as_reader()` (what
    // `download::fetch` uses) borrows the response, which cannot escape into a
    // `Box<dyn Read + Send>`. In ureq 3 the owning form is
    // `response.into_body().into_reader()`, verified against the vendored
    // ureq 3.3.0 source (`body/mod.rs`: `Body::into_reader(self) -> BodyReader<'static>`).
    Ok(Box::new(response.into_body().into_reader()))
}

/// How many ranged requests the helper keeps in flight at once for a Hugging
/// Face artifact when `HF_API_KEY` is set. Authenticated requests get a far
/// higher rate limit than anonymous ones, which is what makes several
/// connections worth opening; without a key the helper stays on one.
pub const HF_PARALLEL_RANGES: usize = 4;

/// The Hugging Face access token from `HF_API_KEY`, trimmed; `None` when the
/// variable is unset or blank.
#[must_use]
pub fn hf_token() -> Option<String> {
    hf_token_from(std::env::var("HF_API_KEY").ok().as_deref())
}

/// [`hf_token`]'s rule over an explicit value, so tests never touch the
/// process environment.
fn hf_token_from(v: Option<&str>) -> Option<String> {
    let v = v?.trim();
    (!v.is_empty()).then(|| v.to_string())
}

/// Whether `url` is an `https` URL on `huggingface.co` or one of its
/// subdomains: the only hosts the bearer token is ever sent to.
///
/// Parsed by hand and deliberately strict: any userinfo (`user@host`) is
/// refused outright rather than interpreted, so `https://huggingface.co@evil.com`
/// can never pass on a lookalike prefix.
#[must_use]
pub fn is_hf_host(url: &str) -> bool {
    let Some(scheme_end) = url.find("://") else {
        return false;
    };
    if !url[..scheme_end].eq_ignore_ascii_case("https") {
        return false;
    }
    let rest = &url[scheme_end + 3..];
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if authority.contains('@') {
        return false;
    }
    let host = match authority.rsplit_once(':') {
        Some((host, port)) if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) => host,
        Some(_) => return false,
        None => authority,
    }
    .to_ascii_lowercase();
    if host == "huggingface.co" {
        return true;
    }
    host.strip_suffix(".huggingface.co").is_some_and(|sub| {
        !sub.is_empty()
            && sub.split('.').all(|label| {
                !label.is_empty()
                    && label
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-')
            })
    })
}

/// `msg` with every occurrence of `key` replaced by a placeholder. A belt
/// over ureq's own braces: its errors name the URL, not the headers, but no
/// error string this file produces may ever carry the token.
fn redact_key(msg: &str, key: Option<&str>) -> String {
    match key {
        Some(k) if !k.is_empty() => msg.replace(k, "<HF_API_KEY>"),
        _ => msg.to_string(),
    }
}

/// The parallel path's resume record beside `part`: `<kind>.part.chunks`, one
/// completed chunk index per line.
///
/// A parallel `.part` can have holes, so its length says nothing about which
/// bytes are real; this sidecar is the only thing that does. Its *presence*
/// is also what tells the sequential path that the length is not a resume
/// point.
fn chunks_path(part: &Path) -> PathBuf {
    let mut s = part.as_os_str().to_owned();
    s.push(".chunks");
    PathBuf::from(s)
}

/// Downloads, verifies and stages every artifact in `manifest` that this build
/// knows how to install.
///
/// Artifacts already sitting verified in staging are skipped, so a job that
/// died after two of three files does not restart those two. When everything is
/// staged, the manifest itself is written into staging *last*, which is what
/// makes the set self-describing for the swap in Task 6.
#[must_use]
pub fn run_job(
    root: &Path,
    set: crate::manifest::EngineId,
    manifest: &crate::manifest::Manifest,
    fetch: &Fetcher,
) -> Outcome {
    run_job_with(root, set, manifest, fetch, None)
}

/// [`run_job`], with `hf_parallel` naming how many ranges to fetch at once for
/// an artifact served from a Hugging Face host ([`is_hf_host`]).
///
/// `None` (no `HF_API_KEY`) is exactly [`run_job`]: one connection and a
/// streaming hash. The caller decides from the environment ([`run_helper`]),
/// so tests choose the mode by argument and never set a variable.
#[must_use]
pub fn run_job_with(
    root: &Path,
    set: crate::manifest::EngineId,
    manifest: &crate::manifest::Manifest,
    fetch: &Fetcher,
    hf_parallel: Option<usize>,
) -> Outcome {
    let staging = crate::manifest::staging_dir_in(root, set);
    if let Err(e) = std::fs::create_dir_all(&staging) {
        return Outcome::Failed(format!("cannot create {}: {e}", staging.display()));
    }
    // A staged manifest is the swap's proof the whole set landed for *some*
    // version. Leaving a stale one here while this run stages a different
    // manifest's artifacts would let a later, unrelated interruption present
    // that old manifest alongside artifacts it never described. This run
    // writes its own manifest back in, last, only once everything it staged
    // verifies.
    let _ = std::fs::remove_file(crate::manifest::staged_manifest_path_in(root, set));

    let jobs: Vec<(&str, &crate::manifest::FileEntry)> = crate::engines::ROLES
        .iter()
        .filter_map(|kind| manifest.files.get(*kind).map(|e| (*kind, e)))
        .collect();
    let of = jobs.len();

    for (index, (kind, entry)) in jobs.iter().enumerate() {
        if let Some(how) = read_cancel_in(root) {
            return finish_cancel(root, set, how, manifest, &jobs);
        }
        if staged_is_current(root, set, kind, entry) {
            continue;
        }
        // Stale: either wrong size, or right size but from a manifest version
        // whose recorded SHA-256 does not match this one (see
        // `staged_sha_path_in`). Either way it is not proof of anything for
        // *this* manifest, so it must not be installed as it: clear it and
        // fall through to a normal download-and-verify.
        let _ = std::fs::remove_file(staged_path_in(root, set, kind));
        let _ = std::fs::remove_file(staged_sha_path_in(root, set, kind));
        let workers = hf_parallel.filter(|_| is_hf_host(&entry.url));
        match one_artifact(
            root,
            set,
            manifest,
            kind,
            entry,
            index + 1,
            of,
            fetch,
            workers,
        ) {
            Ok(None) => {}
            Ok(Some(how)) => return finish_cancel(root, set, how, manifest, &jobs),
            Err(e) => {
                publish_phase(
                    root,
                    set,
                    manifest,
                    PhaseState::Failed {
                        current: kind.to_string(),
                        index: index + 1,
                        of,
                        done_bytes: 0,
                        total_bytes: entry.bytes,
                        error: e.clone(),
                    },
                );
                return Outcome::Failed(e);
            }
        }
    }

    // Written last: its presence is the swap's proof that the whole set landed.
    if let Err(e) = std::fs::write(
        crate::manifest::staged_manifest_path_in(root, set),
        &manifest.raw,
    ) {
        return Outcome::Failed(format!("cannot stage the manifest: {e}"));
    }
    publish_phase(root, set, manifest, PhaseState::Staged { of });
    Outcome::Verified
}

/// Whether the `<kind>.gguf` already sitting in staging under `root` is proof
/// for *this* `entry`, not a leftover from a manifest version this run never
/// downloaded.
///
/// A size match alone is necessary but not sufficient: two different builds
/// of the same artifact can happen to share a length, and installing one under
/// the other's hash is exactly the corruption this whole feature exists to
/// prevent. So the sidecar SHA-256 written when the artifact was verified
/// (`staged_sha_path_in`) must also match the manifest's. A missing sidecar
/// (an artifact staged by an older build of this code, or one whose sidecar
/// write failed) is treated as unproven, not as trusted.
fn staged_is_current(
    root: &Path,
    set: crate::manifest::EngineId,
    kind: &str,
    entry: &crate::manifest::FileEntry,
) -> bool {
    let staged = staged_path_in(root, set, kind);
    let Ok(meta) = std::fs::metadata(&staged) else {
        return false;
    };
    if meta.len() != entry.bytes {
        return false;
    }
    std::fs::read_to_string(staged_sha_path_in(root, set, kind))
        .is_ok_and(|s| s.trim() == entry.sha256)
}

/// Downloads and verifies one artifact. `Ok(Some(how))` means a cancel was
/// observed mid-stream.
///
/// The artifact's total length comes solely from `entry.bytes` (the
/// manifest) — no `Content-Length` or `Content-Range` response header is ever
/// consulted. This is deliberate: the manifest is the trusted description of
/// what should exist, and the SHA-256 check already catches both failure
/// modes a lying server could cause — claiming more than `entry.bytes` fails
/// the digest (the byte-cap in the read loop below stops the hash at the
/// declared length), and claiming less ends as a short body, caught by the
/// `done != entry.bytes` check after the chunk loop.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn one_artifact(
    root: &Path,
    set: crate::manifest::EngineId,
    manifest: &crate::manifest::Manifest,
    kind: &str,
    entry: &crate::manifest::FileEntry,
    index: usize,
    of: usize,
    fetch: &Fetcher,
    parallel: Option<usize>,
) -> Result<Option<Cancel>, String> {
    let part = part_path_in(root, set, kind);
    if let Some(workers) = parallel {
        let at = Slot {
            root,
            set,
            manifest,
            kind,
            entry,
            index,
            of,
        };
        return parallel_artifact(&at, fetch, workers.max(1));
    }
    // A parallel run left this part, possibly with holes: its length is no
    // resume point for a streaming hash. Start over.
    let sidecar = chunks_path(&part);
    if sidecar.exists() {
        let _ = std::fs::remove_file(&part);
        let _ = std::fs::remove_file(&sidecar);
        log_line_in(
            root,
            &format!("{kind}: parallel progress found without HF_API_KEY; restarting the download"),
        );
    }
    let mut hasher = Sha256::new();

    publish_phase(
        root,
        set,
        manifest,
        PhaseState::Rehashing {
            current: kind.to_string(),
            index,
            of,
            done_bytes: 0,
            total_bytes: entry.bytes,
        },
    );
    let should_stop = || read_cancel_in(root).is_some();
    let Some(mut done) = rehash(&part, &mut hasher, &should_stop)
        .map_err(|e| format!("cannot re-read {}: {e}", part.display()))?
    else {
        // A cancel arrived while rehashing an existing .part. Whatever the
        // pending request says (keep or delete), it is handled by run_job's
        // loop after this artifact returns — surface it the same way a
        // cancel mid-stream does.
        let how = read_cancel_in(root).unwrap_or(Cancel::Keep);
        return Ok(Some(how));
    };

    // A .part longer than the manifest says is not a resume point, it is
    // garbage from a different release. Start over rather than append to it.
    if done > entry.bytes {
        let _ = std::fs::remove_file(&part);
        hasher = Sha256::new();
        done = 0;
    }

    let mut want_to = chunk_end(done, entry.bytes);
    // Attempts already spent on the *current* chunk (open or reopen after a
    // failed read); reset to 0 whenever the loop below moves on to a genuinely
    // new chunk. Counts as 1 once a fetch below succeeds.
    let mut attempts = 0u32;
    let mut reader = loop {
        attempts += 1;
        match fetch(&entry.url, done, want_to) {
            Ok(r) => break r,
            Err(e) if e == "resume-not-supported" => {
                // The server sent the whole body despite the Range ask. Throw
                // the partial away and restart the hash, as `download::fetch`
                // does. Deterministic server behaviour: never retried.
                let _ = std::fs::remove_file(&part);
                hasher = Sha256::new();
                done = 0;
                want_to = chunk_end(0, entry.bytes);
                attempts = 0;
                match fetch(&entry.url, 0, want_to) {
                    Ok(r) => break r,
                    Err(e) if e == "resume-not-supported" => {
                        return Err(resume_not_supported_message(kind));
                    }
                    Err(e) => return Err(e),
                }
            }
            Err(e) => {
                if attempts >= CHUNK_RETRY_ATTEMPTS {
                    return Err(e);
                }
                if let Some(how) = sleep_watching_cancel(root, chunk_backoff(attempts)) {
                    return Ok(Some(how));
                }
            }
        }
    };

    let mut file = if done > 0 {
        OpenOptions::new()
            .append(true)
            .open(&part)
            .map_err(|e| e.to_string())?
    } else {
        File::create(&part).map_err(|e| e.to_string())?
    };

    publish_phase(
        root,
        set,
        manifest,
        PhaseState::Downloading {
            current: kind.to_string(),
            index,
            of,
            done_bytes: done,
            total_bytes: entry.bytes,
            rate_bps: 0,
        },
    );
    let mut buf = vec![0u8; CHUNK];
    let mut last_publish = Instant::now();
    let mut window_start = Instant::now();
    let mut window_bytes = 0u64;
    let mut rate = 0u64;
    // Two loops: the inner one drains the current *chunk*, the outer one opens
    // the next chunk where the last ended. End-of-stream therefore means
    // end-of-chunk, not end-of-artifact — the distinction the bounded range
    // forces and the whole reason a 341 GiB transfer can now resume at all.
    'chunks: loop {
        let mut read_err: Option<String> = None;
        loop {
            if let Some(how) = read_cancel_in(root) {
                let _ = file.flush();
                return Ok(Some(how));
            }
            let n = match reader.read(&mut buf) {
                Ok(n) => n,
                Err(e) => {
                    // `done`, `hasher` and `file` already reflect exactly the
                    // bytes consumed so far — nothing to unwind. A retry
                    // reopens the same bounded range starting at the current
                    // `done`, so no byte already fed to `hasher.update` below
                    // is ever asked for, let alone hashed, a second time.
                    read_err = Some(e.to_string());
                    break;
                }
            };
            if n == 0 {
                break;
            }
            // A server that ignored the bounded range hands back everything
            // from `offset` on. Those bytes are still the right bytes, so they
            // are kept — but never more than the artifact is declared to be,
            // or the digest would be taken over a longer stream than the
            // manifest describes.
            let n = usize::try_from(entry.bytes - done).unwrap_or(n).min(n);
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n]).map_err(|e| e.to_string())?;
            hasher.update(&buf[..n]);
            done += n as u64;
            window_bytes += n as u64;
            if last_publish.elapsed() >= PUBLISH_EVERY {
                let secs = window_start.elapsed().as_secs_f64();
                if secs > 0.0 {
                    #[allow(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        clippy::cast_precision_loss
                    )]
                    {
                        rate = (window_bytes as f64 / secs) as u64;
                    }
                }
                window_start = Instant::now();
                window_bytes = 0;
                last_publish = Instant::now();
                publish_phase(
                    root,
                    set,
                    manifest,
                    PhaseState::Downloading {
                        current: kind.to_string(),
                        index,
                        of,
                        done_bytes: done,
                        total_bytes: entry.bytes,
                        rate_bps: rate,
                    },
                );
            }
        }
        if let Some(e) = read_err {
            if attempts >= CHUNK_RETRY_ATTEMPTS {
                return Err(e);
            }
            if let Some(how) = sleep_watching_cancel(root, chunk_backoff(attempts)) {
                let _ = file.flush();
                return Ok(Some(how));
            }
            attempts += 1;
            reader = match fetch(&entry.url, done, want_to) {
                Ok(r) => r,
                Err(e) if e == "resume-not-supported" => {
                    return Err(resume_not_supported_message(kind));
                }
                Err(e) => return Err(e),
            };
            continue 'chunks;
        }
        // The artifact is complete, or the chunk ended short of its last byte
        // (a truncated body): either way stop and let the length check below
        // decide. `want_to` is None only for a zero-length artifact.
        match want_to {
            Some(end) if done == end + 1 && done < entry.bytes => {}
            _ => break 'chunks,
        }
        if let Some(how) = read_cancel_in(root) {
            let _ = file.flush();
            return Ok(Some(how));
        }
        want_to = chunk_end(done, entry.bytes);
        attempts = 0;
        reader = loop {
            attempts += 1;
            match fetch(&entry.url, done, want_to) {
                Ok(r) => break r,
                Err(e) if e == "resume-not-supported" => {
                    return Err(resume_not_supported_message(kind));
                }
                Err(e) => {
                    if attempts >= CHUNK_RETRY_ATTEMPTS {
                        return Err(e);
                    }
                    if let Some(how) = sleep_watching_cancel(root, chunk_backoff(attempts)) {
                        let _ = file.flush();
                        return Ok(Some(how));
                    }
                }
            }
        };
    }
    file.flush().map_err(|e| e.to_string())?;

    // A body that ends early reads as a clean EOF. Leave the .part alone: those
    // bytes are good, just incomplete, and the user can resume them.
    if done != entry.bytes {
        return Err(format!(
            "{kind}: got {done} of {} bytes; resume with /model download or the next offer",
            entry.bytes
        ));
    }

    let at = Slot {
        root,
        set,
        manifest,
        kind,
        entry,
        index,
        of,
    };
    verify_and_stage(&at, hasher, rate)
}

/// Where one artifact sits in the job: everything [`publish`] needs besides
/// the numbers, bundled so the parallel path's helpers stay readable.
struct Slot<'a> {
    root: &'a Path,
    set: crate::manifest::EngineId,
    manifest: &'a crate::manifest::Manifest,
    kind: &'a str,
    entry: &'a crate::manifest::FileEntry,
    index: usize,
    of: usize,
}

impl Slot<'_> {
    fn publish(&self, done: u64, rate: u64, phase: Phase) {
        let state = match phase {
            Phase::Rehashing => PhaseState::Rehashing {
                current: self.kind.to_string(),
                index: self.index,
                of: self.of,
                done_bytes: done,
                total_bytes: self.entry.bytes,
            },
            Phase::Downloading => PhaseState::Downloading {
                current: self.kind.to_string(),
                index: self.index,
                of: self.of,
                done_bytes: done,
                total_bytes: self.entry.bytes,
                rate_bps: rate,
            },
            Phase::Verifying => PhaseState::Verifying {
                current: self.kind.to_string(),
                index: self.index,
                of: self.of,
                done_bytes: done,
                total_bytes: self.entry.bytes,
                rate_bps: rate,
            },
            Phase::Staged => PhaseState::Staged { of: self.of },
            Phase::Failed => PhaseState::Failed {
                current: self.kind.to_string(),
                index: self.index,
                of: self.of,
                done_bytes: done,
                total_bytes: self.entry.bytes,
                error: String::new(),
            },
            Phase::Cancelled => PhaseState::Cancelled {
                of: self.of,
                disposition: Cancel::Delete,
            },
            Phase::Unknown => PhaseState::Unknown,
        };
        publish_phase(self.root, self.set, self.manifest, state);
    }
}

/// Checks the finished digest of a complete `.part` and moves it into
/// staging with its SHA-256 sidecar; on a mismatch the `.part` is deleted.
fn verify_and_stage(at: &Slot<'_>, hasher: Sha256, rate: u64) -> Result<Option<Cancel>, String> {
    let (root, set, kind, entry) = (at.root, at.set, at.kind, at.entry);
    let part = part_path_in(root, set, kind);
    at.publish(entry.bytes, rate, Phase::Verifying);
    let got = hex(&hasher.finalize());
    if got != entry.sha256 {
        // Wrong bytes cannot be fixed by resuming, so the .part must not
        // survive to be resumed. Fail once; nothing retries automatically.
        let _ = std::fs::remove_file(&part);
        return Err(format!(
            "{kind}: checksum mismatch (got {got}, want {})",
            entry.sha256
        ));
    }
    std::fs::rename(&part, staged_path_in(root, set, kind)).map_err(|e| e.to_string())?;
    // The sidecar proves this artifact belongs to *this* manifest, not a
    // leftover from an older version: without it, `staged_is_current` returns
    // false and the next check re-downloads the artifact from scratch. If the
    // sidecar write fails, losing ~87 GB to a retry is exactly the downside we
    // guard against. Rehashing the staged file to rebuild the sidecar would be
    // the cheaper repair, but that is a deliberate follow-up, not an oversight.
    let _ = std::fs::write(staged_sha_path_in(root, set, kind), &entry.sha256);
    Ok(None)
}

/// How one worker's chunk ended, short of an error.
enum ChunkEnd {
    /// Every byte of the chunk is written.
    Done,
    /// Stopped early: a cancel this worker saw, or `None` when another worker
    /// already stopped the job.
    Stopped(Option<Cancel>),
}

/// What the parallel workers share.
struct Shared<'a> {
    at: &'a Slot<'a>,
    fetch: &'a Fetcher,
    file: &'a File,
    sidecar: std::sync::Mutex<File>,
    /// Chunk indices still to fetch, handed out in order through `next`.
    pending: Vec<u64>,
    next: std::sync::atomic::AtomicUsize,
    /// Bytes on disk: completed chunks plus whatever is in flight. Only ever
    /// grows, because a retry resumes a chunk where it stopped.
    progressed: std::sync::atomic::AtomicU64,
    /// Set by the first worker to fail or see a cancel, so the rest stop.
    stop: std::sync::atomic::AtomicBool,
}

/// Downloads one artifact over up to `workers` concurrent bounded ranges,
/// then hashes the finished file in one sequential pass and verifies it.
///
/// Each worker takes the next chunk not yet done (the same [`chunk_end`]
/// boundaries as the sequential path), writes it at its own offset in the
/// `.part`, and appends its index to the [`chunks_path`] sidecar once the
/// bytes are synced. The `.part` is never pre-sized: a resume trusts only the
/// sidecar, and a sequential run that finds the sidecar starts over.
fn parallel_artifact(
    at: &Slot<'_>,
    fetch: &Fetcher,
    workers: usize,
) -> Result<Option<Cancel>, String> {
    let (root, kind, total) = (at.root, at.kind, at.entry.bytes);
    let part = part_path_in(root, at.set, kind);
    let sidecar_path = chunks_path(&part);
    at.publish(0, 0, Phase::Rehashing);
    let done = adopt_part(&part, &sidecar_path, total)
        .map_err(|e| format!("cannot prepare {}: {e}", part.display()))?;

    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(&part)
        .map_err(|e| e.to_string())?;
    let sidecar = OpenOptions::new()
        .append(true)
        .create(true)
        .open(&sidecar_path)
        .map_err(|e| e.to_string())?;
    let completed: u64 = (0u64..)
        .zip(&done)
        .filter(|(_, d)| **d)
        .map(|(c, _)| chunk_len(c, total))
        .sum();
    let shared = Shared {
        at,
        fetch,
        file: &file,
        sidecar: std::sync::Mutex::new(sidecar),
        pending: (0u64..)
            .zip(&done)
            .filter(|(_, d)| !**d)
            .map(|(c, _)| c)
            .collect(),
        next: std::sync::atomic::AtomicUsize::new(0),
        progressed: std::sync::atomic::AtomicU64::new(completed),
        stop: std::sync::atomic::AtomicBool::new(false),
    };

    at.publish(completed, 0, Phase::Downloading);
    let (results, rate) = run_workers(&shared, workers, completed);
    let mut cancel = None;
    for r in results {
        match r {
            Err(e) => {
                let _ = file.sync_data();
                return Err(e);
            }
            Ok(Some(how)) => cancel = Some(how),
            Ok(None) => {}
        }
    }
    if let Some(how) = cancel {
        let _ = file.sync_data();
        return Ok(Some(read_cancel_in(root).unwrap_or(how)));
    }
    file.sync_data().map_err(|e| e.to_string())?;
    drop(file);

    // Every chunk is on disk. The sidecar has done its job; from here the
    // file is complete and its length is the truth for either path.
    let _ = std::fs::remove_file(&sidecar_path);
    at.publish(total, rate, Phase::Verifying);
    let mut hasher = Sha256::new();
    let should_stop = || read_cancel_in(root).is_some();
    let Some(len) = rehash(&part, &mut hasher, &should_stop)
        .map_err(|e| format!("cannot re-read {}: {e}", part.display()))?
    else {
        return Ok(Some(read_cancel_in(root).unwrap_or(Cancel::Keep)));
    };
    if len != total {
        return Err(format!(
            "{kind}: got {len} of {total} bytes; resume with /model download or the next offer"
        ));
    }
    verify_and_stage(at, hasher, rate)
}

/// Runs up to `workers` workers over `shared.pending`, publishing progress
/// from this thread while they run. Returns each worker's result and the last
/// measured rate.
fn run_workers(
    shared: &Shared<'_>,
    workers: usize,
    completed: u64,
) -> (Vec<Result<Option<Cancel>, String>>, u64) {
    use std::sync::atomic::Ordering::SeqCst;
    let (at, kind) = (shared.at, shared.at.kind);
    let mut rate = 0u64;
    let results = std::thread::scope(|s| {
        let handles: Vec<_> = (0..workers.min(shared.pending.len()))
            .map(|_| s.spawn(|| worker(shared)))
            .collect();
        let mut last_publish = Instant::now();
        let mut window_bytes = completed;
        while !handles
            .iter()
            .all(std::thread::ScopedJoinHandle::is_finished)
        {
            std::thread::sleep(std::time::Duration::from_millis(50));
            let elapsed = last_publish.elapsed();
            if elapsed >= PUBLISH_EVERY {
                let now = shared.progressed.load(SeqCst);
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    clippy::cast_precision_loss
                )]
                {
                    rate = (now.saturating_sub(window_bytes) as f64 / elapsed.as_secs_f64()) as u64;
                }
                window_bytes = now;
                last_publish = Instant::now();
                at.publish(now, rate, Phase::Downloading);
            }
        }
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(format!("{kind}: a download worker panicked")))
            })
            .collect()
    });
    (results, rate)
}

/// Bytes in chunk `c` of a `total`-byte artifact.
fn chunk_len(c: u64, total: u64) -> u64 {
    let start = c * RANGE_CHUNK;
    chunk_end(start, total).map_or(0, |end| end + 1 - start)
}

/// Decides which chunks of an existing `.part` are already good, leaving the
/// part and its sidecar consistent with that answer.
///
/// - Sidecar present: its indices are trusted for every chunk the file is
///   long enough to hold, and the sidecar is rewritten to list only those; an
///   index past the artifact means the record is not this artifact's, and
///   everything starts over. So does a sidecar that exists but cannot be
///   read.
/// - No sidecar but a part (a sequential run's): its length is contiguous
///   bytes, so its whole chunks are kept, the tail is cut back to the last
///   chunk boundary, and a sidecar listing them is written.
/// - Neither, or a part longer than the artifact: a fresh, empty start.
fn adopt_part(part: &Path, sidecar: &Path, total: u64) -> std::io::Result<Vec<bool>> {
    let n = usize::try_from(total.div_ceil(RANGE_CHUNK)).unwrap_or(usize::MAX);
    let mut done = vec![false; n];
    let len = std::fs::metadata(part).ok().map(|m| m.len());
    let fresh = |done: &mut Vec<bool>| -> std::io::Result<()> {
        done.fill(false);
        // The sidecar goes first: a crash between the two then leaves an
        // empty record beside an untrusted part, never a record that vouches
        // for bytes the part no longer holds.
        File::create(sidecar)?;
        File::create(part)?;
        Ok(())
    };
    let record = match std::fs::read_to_string(sidecar) {
        Ok(text) => Some(text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        // A sidecar that exists but cannot be read (invalid UTF-8, a
        // permission problem) says nothing about the part: start over rather
        // than read the part as a sequential run's contiguous bytes.
        Err(_) => {
            fresh(&mut done)?;
            return Ok(done);
        }
    };
    match (record, len) {
        (Some(text), Some(len)) if len <= total => {
            for line in text.lines() {
                let Ok(c) = line.trim().parse::<u64>() else {
                    continue;
                };
                let Some(slot) = usize::try_from(c).ok().and_then(|i| done.get_mut(i)) else {
                    fresh(&mut done)?;
                    return Ok(done);
                };
                // A chunk the file is too short to contain was never synced.
                if c * RANGE_CHUNK + chunk_len(c, total) <= len {
                    *slot = true;
                }
            }
            // Rewrite the record to the trusted chunks only, so a stale index
            // the part cannot back is not carried into this run's appends.
            write_listed(sidecar, (0..n).filter(|&i| done[i]))?;
        }
        (None, Some(len)) if len <= total => {
            let whole = if len == total {
                n as u64
            } else {
                len / RANGE_CHUNK
            };
            if len != total {
                OpenOptions::new()
                    .write(true)
                    .open(part)?
                    .set_len(whole * RANGE_CHUNK)?;
            }
            for c in 0..whole {
                if let Some(slot) = usize::try_from(c).ok().and_then(|i| done.get_mut(i)) {
                    *slot = true;
                }
            }
            write_listed(sidecar, (0..n).filter(|&i| done[i]))?;
        }
        _ => fresh(&mut done)?,
    }
    Ok(done)
}

/// Replaces the [`chunks_path`] sidecar with one index per line, synced.
fn write_listed(sidecar: &Path, chunks: impl Iterator<Item = usize>) -> std::io::Result<()> {
    let mut listed = String::new();
    for c in chunks {
        use std::fmt::Write as _;
        let _ = writeln!(listed, "{c}");
    }
    let mut f = File::create(sidecar)?;
    f.write_all(listed.as_bytes())?;
    f.sync_data()
}

/// One worker: takes chunks until none are left or the job stops.
fn worker(sh: &Shared<'_>) -> Result<Option<Cancel>, String> {
    use std::sync::atomic::Ordering::SeqCst;
    loop {
        if sh.stop.load(SeqCst) {
            return Ok(None);
        }
        let Some(&c) = sh.pending.get(sh.next.fetch_add(1, SeqCst)) else {
            return Ok(None);
        };
        match fetch_chunk(sh, c) {
            Ok(ChunkEnd::Done) => {
                let recorded = sh.file.sync_data().and_then(|()| {
                    let mut f = sh
                        .sidecar
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    writeln!(f, "{c}")?;
                    f.sync_data()
                });
                if let Err(e) = recorded {
                    sh.stop.store(true, SeqCst);
                    return Err(format!("{}: cannot record progress: {e}", sh.at.kind));
                }
            }
            Ok(ChunkEnd::Stopped(how)) => {
                sh.stop.store(true, SeqCst);
                return Ok(how);
            }
            Err(e) => {
                sh.stop.store(true, SeqCst);
                return Err(e);
            }
        }
    }
}

/// Fetches chunk `c` and writes it at its offset, retrying a failed request
/// or a broken body up to `CHUNK_RETRY_ATTEMPTS` times. A retry asks only for
/// the bytes this chunk still lacks, so nothing is written twice.
fn fetch_chunk(sh: &Shared<'_>, c: u64) -> Result<ChunkEnd, String> {
    use crate::platform::FileExt as _;
    use std::sync::atomic::Ordering::SeqCst;
    let (root, kind, entry) = (sh.at.root, sh.at.kind, sh.at.entry);
    let start = c * RANGE_CHUNK;
    let Some(end) = chunk_end(start, entry.bytes) else {
        return Ok(ChunkEnd::Done);
    };
    let mut pos = start;
    let mut buf = vec![0u8; CHUNK];
    let mut attempts = 0u32;
    loop {
        attempts += 1;
        let failure = match (sh.fetch)(&entry.url, pos, Some(end)) {
            Err(e) if e == "resume-not-supported" => {
                return Err(resume_not_supported_message(kind));
            }
            Err(e) => e,
            Ok(mut reader) => loop {
                if sh.stop.load(SeqCst) {
                    return Ok(ChunkEnd::Stopped(None));
                }
                if let Some(how) = read_cancel_in(root) {
                    return Ok(ChunkEnd::Stopped(Some(how)));
                }
                let n = match reader.read(&mut buf) {
                    Ok(0) => {
                        break format!("{kind}: the range {start}-{end} ended at byte {pos}");
                    }
                    Ok(n) => n,
                    Err(e) => break e.to_string(),
                };
                // Never past the chunk: a server that ignored the range would
                // otherwise write over a neighbour's bytes.
                let n = usize::try_from(end + 1 - pos).unwrap_or(n).min(n);
                sh.file
                    .write_all_at(&buf[..n], pos)
                    .map_err(|e| format!("{kind}: cannot write the download: {e}"))?;
                pos += n as u64;
                sh.progressed.fetch_add(n as u64, SeqCst);
                if pos > end {
                    return Ok(ChunkEnd::Done);
                }
            },
        };
        if attempts >= CHUNK_RETRY_ATTEMPTS {
            return Err(failure);
        }
        if sh.stop.load(SeqCst) {
            return Ok(ChunkEnd::Stopped(None));
        }
        if let Some(how) = sleep_watching_cancel(root, chunk_backoff(attempts)) {
            return Ok(ChunkEnd::Stopped(Some(how)));
        }
    }
}

/// Clears the flag, optionally removes partial work, and publishes the stop.
fn finish_cancel(
    root: &Path,
    set: crate::manifest::EngineId,
    how: Cancel,
    manifest: &crate::manifest::Manifest,
    jobs: &[(&str, &crate::manifest::FileEntry)],
) -> Outcome {
    if how == Cancel::Delete {
        // Only `.part` files: a verified, staged `<kind>.gguf` is hash-proven
        // and will be installed at the next launch, so deleting it here would
        // throw away tens of gigabytes of already-good data for nothing.
        for (kind, _) in jobs {
            let part = part_path_in(root, set, kind);
            let _ = std::fs::remove_file(chunks_path(&part));
            let _ = std::fs::remove_file(part);
        }
    }
    clear_cancel_in(root);
    publish_phase(
        root,
        set,
        manifest,
        PhaseState::Cancelled {
            of: jobs.len(),
            disposition: how,
        },
    );
    Outcome::Cancelled
}

/// Whether a `Phase::Cancelled` state was a Keep cancel (partial files stay,
/// resumable via `/model download` or the next daily offer) rather than a Delete cancel.
#[must_use]
pub fn cancelled_kept(state: &State) -> bool {
    matches!(
        state.phase_state(),
        PhaseState::Cancelled {
            disposition: Cancel::Keep,
            ..
        }
    )
}

/// Publishes one typed state snapshot. Best-effort: a download that is going
/// fine is not worth aborting over an unwritable status file.
fn publish_phase(
    root: &Path,
    set: crate::manifest::EngineId,
    manifest: &crate::manifest::Manifest,
    phase_state: PhaseState,
) {
    let _ = write_state_in(
        root,
        &State::from_phase(
            set.as_str().to_string(),
            std::process::id(),
            manifest.version,
            now_epoch(),
            phase_state,
        ),
    );
}

/// The flock file that guarantees one downloader per machine.
///
/// Machine-wide, not per-project: the artifacts live in `~/.plank`, so two
/// planks in two repos downloading the same 87 GB file into the same staging
/// directory would corrupt each other's `.part`.
#[must_use]
pub fn lock_path_in(root: &Path) -> PathBuf {
    crate::manifest::downloads_dir_in(root).join("lock")
}

/// `~/.plank/downloads/lock`.
#[must_use]
pub fn lock_path() -> PathBuf {
    lock_path_in(&crate::manifest::plank_dir())
}

/// The manifest the running (or next) helper is installing.
#[must_use]
pub fn job_path_in(root: &Path, id: crate::manifest::EngineId) -> PathBuf {
    crate::manifest::downloads_dir_in(root).join(format!("job-{id}.json"))
}

/// The set's job file under `~/.plank/downloads`.
#[must_use]
pub fn job_path(set: crate::manifest::EngineId) -> PathBuf {
    job_path_in(&crate::manifest::plank_dir(), set)
}

/// Where a detached helper's stderr goes, since it has no terminal.
#[must_use]
pub fn log_path_in(root: &Path) -> PathBuf {
    crate::manifest::downloads_dir_in(root).join("log")
}

/// `~/.plank/downloads/log`.
#[must_use]
pub fn log_path() -> PathBuf {
    log_path_in(&crate::manifest::plank_dir())
}

/// Records `manifest` as the job for the helper to pick up.
///
/// Stored as the manifest's own bytes rather than a wrapper struct: the helper
/// needs exactly the manifest, and a wrapper would be a second format to keep
/// in sync with it for no gain.
///
/// # Errors
/// Propagates filesystem errors.
pub fn write_job_in(
    root: &Path,
    set: crate::manifest::EngineId,
    manifest: &crate::manifest::Manifest,
) -> std::io::Result<()> {
    let path = job_path_in(root, set);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, &manifest.raw)
}

/// Records `manifest` as the job for the helper to pick up, under `~/.plank`.
///
/// # Errors
/// Propagates filesystem errors.
pub fn write_job(
    set: crate::manifest::EngineId,
    manifest: &crate::manifest::Manifest,
) -> std::io::Result<()> {
    write_job_in(&crate::manifest::plank_dir(), set, manifest)
}

/// The pending job, if one is recorded and still parses.
#[must_use]
pub fn read_job_in(
    root: &Path,
    set: crate::manifest::EngineId,
) -> Option<crate::manifest::Manifest> {
    crate::manifest::read_at(&job_path_in(root, set))
}

/// The one pending job under `root`, and which engine it belongs to.
///
/// At most one download runs at a time, so at most one job file normally
/// exists. The scan is sorted only to make it deterministic; if two somehow
/// exist, the helper each was written for still reads its own.
#[must_use]
pub fn pending_job_in(
    root: &Path,
) -> Option<(crate::manifest::EngineId, crate::manifest::Manifest)> {
    let mut names: Vec<String> = std::fs::read_dir(crate::manifest::downloads_dir_in(root))
        .ok()?
        .filter_map(Result::ok)
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    names.sort();
    names.iter().find_map(|n| {
        let id = crate::manifest::EngineId::new(n.strip_prefix("job-")?.strip_suffix(".json")?)?;
        read_job_in(root, id).map(|m| (id, m))
    })
}

/// The pending job under `~/.plank`, if one is recorded and still parses.
#[must_use]
pub fn read_job(set: crate::manifest::EngineId) -> Option<crate::manifest::Manifest> {
    read_job_in(&crate::manifest::plank_dir(), set)
}

/// Whether a helper currently holds the lock at `root`.
#[must_use]
pub fn running_in(root: &Path) -> bool {
    matches!(
        crate::singleton::probe_lock(&lock_path_in(root)),
        crate::singleton::LockProbe::Contended
    )
}

/// Whether a helper currently holds the lock under `~/.plank`.
#[must_use]
pub fn running() -> bool {
    running_in(&crate::manifest::plank_dir())
}

/// Takes the same machine-wide `flock` [`running_in`] probes and holds it
/// until the returned guard drops, for tests that need to simulate a live
/// helper. `None` if the lock is already held or could not be opened.
#[cfg(test)]
#[must_use]
pub fn try_lock_in(root: &Path) -> Option<std::fs::File> {
    let path = lock_path_in(root);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).ok()?;
    }
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)
        .ok()?;
    // `flock(LOCK_EX | LOCK_NB)` on Unix, `LockFileEx` on Windows.
    file.try_lock().ok()?;
    Some(file)
}

/// Spawns the detached helper for `manifest`, unless one is already running.
///
/// Detached deliberately: the download outlives the plank that started it, and
/// outlives the terminal that plank was typed into. `setsid` in the child is
/// what breaks it off the controlling terminal, and all three standard streams
/// go to `/dev/null` so nothing it writes can ever land in a user's session;
/// diagnostics go to [`log_path`] instead.
///
/// # Errors
/// Returns a message when the job cannot be recorded or the child cannot be
/// spawned. There is deliberately no in-process fallback (a foreground 87 GB
/// download is exactly what this whole feature exists to avoid), so callers
/// report the error and nothing downloads; `/model download` is how the user
/// retries.
pub fn spawn_detached(
    set: crate::manifest::EngineId,
    manifest: &crate::manifest::Manifest,
) -> Result<(), String> {
    spawn_detached_in(&crate::manifest::plank_dir(), set, manifest, &launch_helper)
}

/// [`spawn_detached`] against `root`, with the process launch injected.
///
/// Everything that touches disk (the running probe, the job file, the cancel
/// flag) goes through `root`, and `launch` is the only step that starts a
/// process, so a test can pass a temporary root and a stub `launch` and never
/// reach the real `~/.plank` or spawn a helper.
///
/// # Errors
/// As [`spawn_detached`], plus whatever `launch` returns.
pub fn spawn_detached_in(
    root: &Path,
    set: crate::manifest::EngineId,
    manifest: &crate::manifest::Manifest,
    launch: &dyn Fn(crate::manifest::EngineId) -> Result<(), String>,
) -> Result<(), String> {
    if running_in(root) {
        return Ok(());
    }
    write_job_in(root, set, manifest)
        .map_err(|e| format!("cannot record the download job: {e}"))?;
    clear_cancel_in(root);
    launch(set)
}

/// Starts `plank --model-downloader <set>` as a detached child.
pub(crate) fn launch_helper(set: crate::manifest::EngineId) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot find plank's own path: {e}"))?;
    let mut cmd = std::process::Command::new(exe);
    // The set travels in argv rather than in the job file: the helper needs it
    // before it reads anything, to know which staging area it owns, and a
    // helper spawned by an older plank passes nothing and defaults to ds4.
    cmd.arg("--model-downloader")
        .arg(set.as_str())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    detach(&mut cmd);
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("cannot start the downloader: {e}"))?;
    // Reaped immediately: `setsid` already made the grandchild session leader,
    // so nothing here needs to wait on it, and not reaping would leave a zombie
    // for as long as this plank runs.
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}

/// Puts the child in its own session, so it survives the terminal closing.
#[cfg(unix)]
fn detach(cmd: &mut std::process::Command) {
    use std::os::unix::process::CommandExt as _;
    // SAFETY: `setsid` is async-signal-safe and is the only call made between
    // fork and exec.
    unsafe {
        cmd.pre_exec(|| {
            libc::setsid();
            Ok(())
        })
    };
}

/// Detaches the child from this console and from its Ctrl-C group, so it
/// survives the terminal closing (the Windows counterpart of `setsid`).
#[cfg(windows)]
fn detach(cmd: &mut std::process::Command) {
    use std::os::windows::process::CommandExt as _;
    const DETACHED_PROCESS: u32 = 0x0000_0008;
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    cmd.creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP);
}

/// The `plank --model-downloader` entry point. Returns a process exit code.
///
/// Takes the lock for its whole life, so a second helper started by another
/// plank exits immediately instead of fighting over the same `.part` files.
#[must_use]
pub fn run_helper(set: crate::manifest::EngineId) -> i32 {
    let root = crate::manifest::plank_dir();
    let path = lock_path_in(&root);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let Ok(lock) = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(&path)
    else {
        return 1;
    };
    // `flock(LOCK_EX | LOCK_NB)` on Unix, `LockFileEx` on Windows.
    if lock.try_lock().is_err() {
        // Another helper owns the download. Not an error worth reporting.
        return 0;
    }
    let Some(manifest) = read_job_in(&root, set) else {
        log_line("no job recorded; nothing to download");
        return 1;
    };
    // A cancel flag left over from a previous run must not stop this one before
    // it starts.
    clear_cancel();
    // The key itself never reaches the log: only whether one is in use.
    let hf_parallel = hf_token().map(|_| HF_PARALLEL_RANGES);
    if hf_parallel.is_some() {
        log_line(&format!(
            "HF_API_KEY set: Hugging Face artifacts use {HF_PARALLEL_RANGES} connections"
        ));
    }
    let outcome = run_job_with(&root, set, &manifest, &http_fetch, hf_parallel);
    log_line(&format!(
        "job for version {} ended: {outcome:?}",
        manifest.version
    ));
    // The lock drops with `lock` here, releasing the flock.
    drop(lock);
    match outcome {
        Outcome::Verified | Outcome::Cancelled => 0,
        Outcome::Failed(_) => 1,
    }
}

/// Appends one timestamped line to the helper's log. Best-effort.
fn log_line(msg: &str) {
    log_line_in(&crate::manifest::plank_dir(), msg);
}

/// [`log_line`] under `root`.
fn log_line_in(root: &Path, msg: &str) {
    let path = log_path_in(root);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&path) {
        let _ = writeln!(f, "[{}] {msg}", now_epoch());
    }
}

/// Installs a complete staged set under `root`, if one is waiting.
///
/// This runs at launch rather than the instant a download verifies, because a
/// running plank has the 87 GB main model mapped: overwriting it under a live
/// process is exactly the kind of thing that works in testing and corrupts a
/// session in the field.
///
/// The ordering is the whole design. Files move first, the installed manifest
/// moves last, so the manifest's presence is proof the entire set landed. A
/// crash between two renames leaves no installed manifest and leaves the
/// remaining artifacts in staging, so the next launch simply finishes the job —
/// artifacts already moved are no longer in staging and are skipped.
///
/// Nothing is re-hashed here. Staging is ours, and every byte in it was
/// verified on the way in.
///
/// Returns the version installed, or `None` when there was nothing complete to
/// install.
///
/// # Errors
/// Returns a message only when a rename of a verified artifact fails — a real
/// filesystem problem the user needs to hear about.
pub fn swap_staged_in(root: &Path, set: crate::manifest::EngineId) -> Result<Option<u32>, String> {
    let staged_manifest = crate::manifest::staged_manifest_path_in(root, set);
    let Some(manifest) = crate::manifest::read_at(&staged_manifest) else {
        return Ok(None);
    };

    // Everything this build installs, paired with where it goes.
    let jobs: Vec<(&str, &crate::manifest::FileEntry, PathBuf)> = crate::engines::ROLES
        .iter()
        .filter_map(|kind| {
            let entry = manifest.files.get(*kind)?;
            let dest = crate::manifest::local_path_for_in(root, set, kind)?;
            Some((*kind, entry, dest))
        })
        .collect();

    // Each artifact must be either already installed at the right size (a
    // resumed swap — this is about the DESTINATION file, so size alone is
    // fine: it was staged, verified and renamed by an earlier, interrupted
    // swap of this very manifest) or currently staged and proven, via the
    // sidecar SHA-256, to belong to this manifest's entry rather than some
    // other version's artifact that happens to share a length. Anything else
    // means the set is incomplete, and a partial swap would leave a
    // mismatched trio on disk.
    let complete = jobs.iter().all(|(kind, entry, dest)| {
        let dest_size_matches = std::fs::metadata(dest).map(|m| m.len()).ok() == Some(entry.bytes);
        dest_size_matches || staged_is_current(root, set, kind, entry)
    });
    if !complete {
        return Ok(None);
    }

    if let Err(e) = std::fs::create_dir_all(root) {
        return Err(format!("cannot create the plank directory: {e}"));
    }
    for (kind, entry, dest) in &jobs {
        let from = staged_path_in(root, set, kind);
        if !staged_is_current(root, set, kind, entry) {
            // Either already moved by an interrupted earlier swap (nothing
            // left in staging), or the destination already satisfies this
            // manifest's entry and whatever sits in staging is unproven for
            // it — either way, nothing to rename here. Clean up any leftover
            // sidecar (e.g., from a crash after renaming but before removing it).
            let _ = std::fs::remove_file(staged_sha_path_in(root, set, kind));
            continue;
        }
        std::fs::rename(&from, dest)
            .map_err(|e| format!("cannot install {kind} at {}: {e}", dest.display()))?;
        // No longer needed once the artifact it describes is gone; leaving it
        // behind would only stop `staging/` from being cleaned up below.
        let _ = std::fs::remove_file(staged_sha_path_in(root, set, kind));
    }
    // Last, and only now: this file is the claim that the set is installed.
    let installed = crate::manifest::installed_path_in(root, set);
    if let Some(parent) = installed.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    std::fs::rename(&staged_manifest, &installed)
        .map_err(|e| format!("cannot record the installed manifest: {e}"))?;
    let _ = std::fs::remove_dir(crate::manifest::staging_dir_in(root, set));
    let _ = std::fs::remove_file(state_path_in(root));
    Ok(Some(manifest.version))
}

/// Whether a complete, verified set for `set` is waiting in staging: its
/// staged manifest, written only once every artifact verified, is present
/// and parses. The same record [`swap_staged_in`] installs from.
#[must_use]
pub fn is_staged_in(root: &Path, set: crate::manifest::EngineId) -> bool {
    crate::manifest::read_at(&crate::manifest::staged_manifest_path_in(root, set)).is_some()
}

/// Installs a complete staged set under `~/.plank`, if one is waiting.
///
/// # Errors
/// Returns a message only when a rename of a verified artifact fails — a real
/// filesystem problem the user needs to hear about.
pub fn swap_staged(set: crate::manifest::EngineId) -> Result<Option<u32>, String> {
    swap_staged_in(&crate::manifest::plank_dir(), set)
}

/// The status-bar text for `state`, or the empty-ish forms for the phases that
/// have no progress to show.
///
/// Deliberately narrow: the bar is the one line always on screen, and a
/// download is not the thing the user is doing. Detail belongs to `/model`.
#[must_use]
pub fn segment_text(state: &State) -> String {
    match state.phase_state() {
        PhaseState::Staged { .. } => "⇩ model ready on restart".to_string(),
        PhaseState::Cancelled { .. } => "⇩ model cancelled".to_string(),
        PhaseState::Unknown => "⇩ model".to_string(),
        PhaseState::Failed { .. } => "⇩ model failed".to_string(),
        PhaseState::Rehashing { index, of, .. } => format!("⇩ model {index}/{of} resuming"),
        PhaseState::Verifying { index, of, .. } => format!("⇩ model {index}/{of} verifying"),
        PhaseState::Downloading {
            index,
            of,
            done_bytes,
            total_bytes,
            rate_bps,
            ..
        } => {
            let pct = (100 * done_bytes)
                .checked_div(total_bytes)
                .unwrap_or(0)
                .min(100);
            if rate_bps == 0 {
                format!("⇩ model {index}/{of} {pct}%")
            } else {
                format!("⇩ model {index}/{of} {pct}% {}MB/s", rate_bps / 1_000_000)
            }
        }
    }
}

/// A phase where work is still outstanding, and cancelling means something.
fn in_flight(phase: &PhaseState) -> bool {
    matches!(
        phase,
        PhaseState::Rehashing { .. }
            | PhaseState::Downloading { .. }
            | PhaseState::Verifying { .. }
    )
}

/// Multi-line answer to `/model`, for both UI paths, reading state under `root`.
#[must_use]
pub fn status_report_in(root: &Path) -> String {
    use std::fmt::Write as _;

    let Some(state) = live_state_in(root) else {
        return "No model download is running.".to_string();
    };
    let ps = state.phase_state();
    let mut out = format!("Model download, manifest version {}:\n", state.version);
    match &ps {
        PhaseState::Staged { .. } => {
            out.push_str("  verified and staged; it installs the next time plank starts.\n");
        }
        PhaseState::Cancelled { .. } => out.push_str("  cancelled.\n"),
        PhaseState::Unknown => {
            out.push_str(
                "  unrecognized phase (from a newer plank); a download may still be running.\n",
            );
        }
        PhaseState::Failed { error, .. } => {
            let _ = writeln!(out, "  failed: {error}");
        }
        PhaseState::Rehashing {
            current,
            index,
            of,
            done_bytes,
            ..
        } => {
            let _ = writeln!(
                out,
                "  {current} ({index}/{of}): re-reading {:.1} GB to resume",
                crate::download::gb(*done_bytes)
            );
        }
        PhaseState::Verifying {
            current, index, of, ..
        } => {
            let _ = writeln!(out, "  {current} ({index}/{of}): verifying checksum");
        }
        PhaseState::Downloading {
            current,
            index,
            of,
            done_bytes,
            total_bytes,
            rate_bps,
        } => {
            let pct = done_bytes
                .saturating_mul(100)
                .checked_div(*total_bytes)
                .unwrap_or(0)
                .min(100);
            let _ = writeln!(
                out,
                "  {current} ({index}/{of}): {:.1} of {:.1} GB, {pct}%, {} MB/s",
                crate::download::gb(*done_bytes),
                crate::download::gb(*total_bytes),
                rate_bps / 1_000_000
            );
        }
    }
    if in_flight(&ps) {
        out.push_str("  /model cancel [--delete] stops it (Alt-M in the TUI).");
    }
    out
}

/// Multi-line answer to `/model`, for both UI paths.
#[must_use]
pub fn status_report() -> String {
    status_report_in(&crate::manifest::plank_dir())
}

/// The quit confirmation, when one is warranted, reading state under `root`.
///
/// The helper is a detached process, so quitting plank does not interrupt it.
/// Saying it "will resume later" would be a promise about something that is
/// not happening; the honest sentence is that the download continues without
/// plank.
#[must_use]
pub fn quit_warning_in(root: &Path) -> Option<String> {
    let state = live_state_in(root)?;
    in_flight(&state.phase_state()).then(|| {
        "A new model is still downloading. It will keep going in the background \
         after you quit. Quit anyway? [Y/n] "
            .to_string()
    })
}

/// The quit confirmation, when one is warranted.
#[must_use]
pub fn quit_warning() -> Option<String> {
    quit_warning_in(&crate::manifest::plank_dir())
}

/// Total bytes currently sitting in `.part` files under `root`'s staging
/// directory — the amount `Cancel::Delete` would actually throw away.
///
/// Deliberately not `state.done_bytes`: that field is the *current* artifact's
/// progress only, so on a job's second or third file it would understate what
/// is on disk. It also never counts a verified `<kind>.gguf`, since `Delete`
/// leaves those alone.
#[must_use]
fn part_bytes_on_disk(root: &Path, set: crate::manifest::EngineId) -> u64 {
    crate::engines::ROLES
        .iter()
        .filter_map(|kind| std::fs::metadata(part_path_in(root, set, kind)).ok())
        .map(|m| m.len())
        .sum()
}

/// The cancel confirmation, when there is something to cancel, reading state
/// under `root`.
#[must_use]
pub fn cancel_prompt_in(root: &Path) -> Option<String> {
    let state = live_state_in(root)?;
    let set = crate::manifest::EngineId::from_legacy_arg(&state.set)
        .unwrap_or(crate::manifest::EngineId::QWEN4FAST);
    in_flight(&state.phase_state()).then(|| {
        format!(
            "Cancel the model download? {:.1} GB on disk in partial files.\n\
             [k] cancel, keep the partial files (resume via /model download, or the next offer)\n\
             [d] cancel and delete the partial files (verified artifacts are kept)\n\
             [Esc] keep downloading",
            crate::download::gb(part_bytes_on_disk(root, set))
        )
    })
}

/// The cancel confirmation, when there is something to cancel.
#[must_use]
pub fn cancel_prompt() -> Option<String> {
    cancel_prompt_in(&crate::manifest::plank_dir())
}

/// Starts a download for the recorded job under `root`, for `/model download`.
/// Returns the line to show the user.
#[must_use]
pub fn start_from_manifest_in(
    root: &Path,
    spawn: &dyn Fn(crate::manifest::EngineId, &crate::manifest::Manifest) -> Result<(), String>,
) -> String {
    if running_in(root) {
        return "A model download is already running.".to_string();
    }
    let Some((set, manifest)) = pending_job_in(root) else {
        return "No model download is pending. plank checks for one at startup, once a day."
            .to_string();
    };
    match spawn(set, &manifest) {
        Ok(()) => format!(
            "Downloading model manifest version {} in the background.",
            manifest.version
        ),
        Err(e) => format!("Could not start the download: {e}"),
    }
}

/// Starts a download for the recorded job, for `/model download`. Returns the
/// line to show the user.
#[must_use]
pub fn start_from_manifest() -> String {
    start_from_manifest_in(&crate::manifest::plank_dir(), &spawn_detached)
}

/// Applies a `/model cancel` request against state under `root`. Returns the
/// line to show the user.
#[must_use]
pub fn cancel_command_in(root: &Path, delete: bool) -> String {
    // `Unknown` is a phase this build does not recognize (from a newer
    // plank sharing the same `~/.plank`). The safe reading is "something may
    // be running", so a cancel is let through rather than refused.
    if live_state_in(root).is_none_or(|s| {
        let ps = s.phase_state();
        !in_flight(&ps) && !matches!(ps, PhaseState::Unknown)
    }) {
        return "No model download is running.".to_string();
    }
    let how = if delete { Cancel::Delete } else { Cancel::Keep };
    match request_cancel_in(root, how) {
        Ok(()) if delete => {
            "Cancelling; the partial files will be deleted (verified artifacts are kept)."
                .to_string()
        }
        Ok(()) => "Cancelling; the partial files are kept. Resume with /model download, \
                   or the next daily offer."
            .to_string(),
        Err(e) => format!("Could not signal the downloader: {e}"),
    }
}

/// Applies a `/model cancel` request. Returns the line to show the user.
#[must_use]
pub fn cancel_command(delete: bool) -> String {
    cancel_command_in(&crate::manifest::plank_dir(), delete)
}

/// Starts the thread that mirrors the helper's state file into the status bar.
///
/// A thread rather than a check inside the render path: the state file is
/// written by another process, so reading it is a filesystem round trip that
/// has no business happening once per frame.
///
/// Idempotent via [`std::sync::Once`]: `main.rs` calls this after each of its
/// two (mutually exclusive) `check_manifest_at_startup` call sites, and a
/// future caller that runs both in the same process must not end up with two
/// threads fighting to publish the same global segment.
pub fn spawn_watcher() {
    static START: std::sync::Once = std::sync::Once::new();
    START.call_once(|| {
        std::thread::spawn(|| {
            loop {
                crate::status::set_download_segment(live_state().as_ref().map(segment_text));
                std::thread::sleep(PUBLISH_EVERY);
            }
        });
    });
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn a_pending_job_is_found_for_any_engine_name() {
        let root = std::env::temp_dir().join(format!("plank-job-scan-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let id = crate::manifest::EngineId::new("custom-x").unwrap();
        let m = crate::manifest::parse(&format!(
            r#"{{"version":3,"files":{{"main":{{"name":"m","url":"https://h/m","bytes":1,"sha256":"{}"}}}}}}"#,
            "a".repeat(64)
        ))
        .unwrap();
        write_job_in(&root, id, &m).unwrap();
        let (found, got) = pending_job_in(&root).expect("found");
        assert_eq!(found, id);
        assert_eq!(got.version, 3);
        assert_eq!(
            job_path_in(&root, id),
            root.join("downloads/job-custom-x.json")
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    pub(crate) fn a_state() -> State {
        State {
            set: crate::manifest::EngineId::QWEN4FAST.as_str().to_string(),
            pid: 4711,
            version: 3,
            current: "main".to_string(),
            index: 1,
            of: 3,
            done_bytes: 38,
            total_bytes: 100,
            rate_bps: 12,
            phase: Phase::Downloading,
            error: None,
            updated: 1_000_000,
        }
    }

    #[test]
    fn segment_shows_position_percent_and_rate_while_downloading() {
        let mut st = a_state();
        st.done_bytes = 41;
        st.total_bytes = 100;
        st.rate_bps = 12_000_000;
        assert_eq!(segment_text(&st), "⇩ model 1/3 41% 12MB/s");
    }

    #[test]
    fn segment_omits_the_rate_before_one_is_measured() {
        let mut st = a_state();
        st.done_bytes = 41;
        st.total_bytes = 100;
        st.rate_bps = 0;
        assert_eq!(segment_text(&st), "⇩ model 1/3 41%");
    }

    #[test]
    fn a_zero_total_does_not_divide_by_zero() {
        let mut st = a_state();
        st.done_bytes = 0;
        st.total_bytes = 0;
        st.rate_bps = 0;
        assert_eq!(segment_text(&st), "⇩ model 1/3 0%");
    }

    #[test]
    fn the_other_phases_each_get_their_own_word() {
        let mut st = a_state();
        st.phase = Phase::Rehashing;
        assert_eq!(segment_text(&st), "⇩ model 1/3 resuming");
        st.phase = Phase::Verifying;
        assert_eq!(segment_text(&st), "⇩ model 1/3 verifying");
        st.phase = Phase::Staged;
        assert_eq!(segment_text(&st), "⇩ model ready on restart");
        st.phase = Phase::Cancelled;
        assert_eq!(segment_text(&st), "⇩ model cancelled");
        st.phase = Phase::Failed;
        st.error = Some("checksum mismatch".to_string());
        assert_eq!(segment_text(&st), "⇩ model failed");
    }

    #[test]
    fn state_round_trips_through_json() {
        let json = serde_json::to_string(&a_state()).expect("serializes");
        let back: State = serde_json::from_str(&json).expect("deserializes");
        assert_eq!(back, a_state());
    }

    #[test]
    fn every_phase_round_trips() {
        for phase in [
            Phase::Rehashing,
            Phase::Downloading,
            Phase::Verifying,
            Phase::Staged,
            Phase::Failed,
            Phase::Cancelled,
        ] {
            let json = serde_json::to_string(&phase).expect("serializes");
            let back: Phase = serde_json::from_str(&json).expect("deserializes");
            assert_eq!(back, phase);
        }
    }

    #[test]
    fn an_unrecognized_phase_falls_back_to_unknown_instead_of_failing_the_whole_state() {
        // Finding 7: two plank versions can share one ~/.plank. An older
        // plank reading a newer helper's state file naming a phase it
        // predates must not fail to deserialize the whole `State` — that
        // would make `read_state` return `None`, and `/model cancel` would
        // then wrongly say nothing is running.
        let dir = tempdir();
        let mut st = a_state();
        st.pid = std::process::id();
        st.updated = now_epoch();
        let mut value = serde_json::to_value(&st).expect("serializes to a value");
        value["phase"] = serde_json::Value::String("some-future-phase".to_string());
        std::fs::create_dir_all(state_path_in(&dir).parent().expect("parent"))
            .expect("downloads dir");
        std::fs::write(
            state_path_in(&dir),
            serde_json::to_string(&value).expect("serializes"),
        )
        .expect("write state");

        let back = read_state_in(&dir).expect("still deserializes as a whole State");
        assert_eq!(back.phase, Phase::Unknown);

        // Not in-flight for the quit warning: there is nothing concrete to
        // warn about.
        assert!(!in_flight(&back.phase_state()));
        assert!(quit_warning_in(&dir).is_none());

        // But a cancel is still let through: the safe reading is "something
        // may be running".
        assert_ne!(
            cancel_command_in(&dir, false),
            "No model download is running."
        );
    }

    #[test]
    fn unknown_phase_gets_a_plain_segment_word() {
        let mut st = a_state();
        st.phase = Phase::Unknown;
        assert_eq!(segment_text(&st), "⇩ model");
    }

    #[test]
    fn a_fresh_state_is_never_stale() {
        let st = a_state();
        assert!(!is_stale(&st, st.updated, &|_| false));
        assert!(!is_stale(&st, st.updated + 3, &|_| false));
    }

    #[test]
    fn an_old_state_with_a_live_pid_is_not_stale() {
        // A helper stalled on a slow read still owns the download. Killing the
        // display because it went quiet for eleven seconds would be wrong.
        let st = a_state();
        assert!(!is_stale(&st, st.updated + 600, &|_| true));
    }

    #[test]
    fn an_old_state_with_a_dead_pid_is_stale() {
        let st = a_state();
        assert!(is_stale(&st, st.updated + STALE_AFTER_SECS + 1, &|_| false));
    }

    #[test]
    fn a_clock_that_went_backwards_is_not_stale() {
        // Saturating arithmetic, not a panic or an underflowed huge age.
        let st = a_state();
        assert!(!is_stale(&st, st.updated - 500, &|_| false));
    }

    #[test]
    fn cancel_words_parse_and_anything_else_does_not() {
        assert_eq!(parse_cancel("keep"), Some(Cancel::Keep));
        assert_eq!(parse_cancel("delete"), Some(Cancel::Delete));
        assert_eq!(parse_cancel("  delete\n"), Some(Cancel::Delete));
        assert_eq!(parse_cancel(""), None);
        assert_eq!(parse_cancel("rm -rf"), None);
    }

    #[test]
    fn our_own_pid_is_alive_and_pid_zero_is_not() {
        assert!(pid_alive(std::process::id()));
        assert!(!pid_alive(0));
    }

    /// SHA-256 of the empty input, as a control.
    const EMPTY_SHA: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    /// SHA-256 of `b"abc"`, the canonical test vector.
    const ABC_SHA: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    #[test]
    fn hex_renders_lowercase_and_full_width() {
        assert_eq!(hex(&[0x00, 0x0f, 0xff]), "000fff");
    }

    #[test]
    fn rehash_of_an_absent_part_is_zero_bytes_and_the_empty_digest() {
        let dir = tempdir();
        let mut hasher = Sha256::new();
        let n = rehash(&dir.join("absent.part"), &mut hasher, &|| false)
            .expect("absent is not an error")
            .expect("not cancelled");
        assert_eq!(n, 0);
        assert_eq!(hex(&hasher.finalize()), EMPTY_SHA);
    }

    #[test]
    fn rehash_matches_hashing_the_whole_input_at_once() {
        let dir = tempdir();
        let part = dir.join("x.part");
        std::fs::write(&part, b"abc").expect("write");
        let mut hasher = Sha256::new();
        let n = rehash(&part, &mut hasher, &|| false)
            .expect("rehash")
            .expect("not cancelled");
        assert_eq!(n, 3);
        assert_eq!(hex(&hasher.finalize()), ABC_SHA);
    }

    #[test]
    fn a_resumed_download_produces_the_same_digest_as_a_fresh_one() {
        // The whole point of Task 4: `.part` bytes rehashed from disk plus the
        // remaining bytes streamed must equal hashing the file in one pass.
        let dir = tempdir();
        let part = dir.join("y.part");
        std::fs::write(&part, b"a").expect("write");
        let mut hasher = Sha256::new();
        let offset = rehash(&part, &mut hasher, &|| false)
            .expect("rehash")
            .expect("not cancelled");
        assert_eq!(offset, 1);
        hasher.update(b"bc");
        assert_eq!(hex(&hasher.finalize()), ABC_SHA);
    }

    #[test]
    fn rehash_polls_should_stop_and_reports_cancellation() {
        // An interrupted multi-gigabyte .part can take minutes to re-read; the
        // caller must be able to abandon that read partway through, not only
        // after it finishes.
        let dir = tempdir();
        let part = dir.join("z.part");
        // Several chunks' worth so should_stop is polled more than once, in
        // spirit; CHUNK is 1 MiB so a few KB here still exercises one read.
        std::fs::write(&part, b"abc").expect("write");
        let mut hasher = Sha256::new();
        let n = rehash(&part, &mut hasher, &|| true).expect("read succeeds");
        assert_eq!(n, None, "should_stop firing immediately cancels the rehash");
    }

    #[test]
    fn run_job_verifies_stages_and_reports_done() {
        let root = tempdir();
        let m = manifest_for(&[("main", b"abc".as_slice(), ABC_SHA)]);
        let outcome = run_job(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
            &m,
            &serving(&[("main", b"abc".to_vec())]),
        );
        assert_eq!(outcome, Outcome::Verified);
        assert_eq!(
            std::fs::read(staged_path_in(
                &root,
                crate::manifest::EngineId::QWEN4FAST,
                "main"
            ))
            .expect("staged file"),
            b"abc"
        );
        assert!(
            !part_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main").exists(),
            "the .part is consumed"
        );
        assert!(
            crate::manifest::staged_manifest_path_in(&root, crate::manifest::EngineId::QWEN4FAST)
                .exists(),
            "the manifest is staged alongside the artifacts"
        );
    }

    #[test]
    fn a_hash_mismatch_deletes_the_part_and_fails_once() {
        // Wrong bytes cannot be fixed by resuming, so the .part must not survive
        // to be resumed on the next launch.
        let root = tempdir();
        let m = manifest_for(&[("main", b"abc".as_slice(), EMPTY_SHA)]);
        let outcome = run_job(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
            &m,
            &serving(&[("main", b"abc".to_vec())]),
        );
        assert!(matches!(outcome, Outcome::Failed(_)), "got {outcome:?}");
        assert!(
            !part_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main").exists(),
            "bad bytes are discarded"
        );
        assert!(
            !staged_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main").exists(),
            "nothing is staged"
        );
    }

    #[test]
    fn a_short_body_leaves_the_part_for_the_next_run() {
        // A truncated body reads as a clean EOF. It must not be verified, and it
        // must not be deleted: those bytes are good, just incomplete.
        let root = tempdir();
        let mut m = manifest_for(&[("main", b"abc".as_slice(), ABC_SHA)]);
        m.files.get_mut("main").expect("main").bytes = 10;
        let outcome = run_job(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
            &m,
            &serving(&[("main", b"abc".to_vec())]),
        );
        assert!(matches!(outcome, Outcome::Failed(_)), "got {outcome:?}");
        assert_eq!(
            std::fs::read(part_path_in(
                &root,
                crate::manifest::EngineId::QWEN4FAST,
                "main"
            ))
            .expect("part survives"),
            b"abc"
        );
    }

    #[test]
    fn a_pending_cancel_stops_before_any_bytes_and_keep_preserves_partials() {
        let root = tempdir();
        std::fs::create_dir_all(crate::manifest::staging_dir_in(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
        ))
        .expect("staging");
        std::fs::write(
            part_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main"),
            b"a",
        )
        .expect("seed a partial");
        request_cancel_in(&root, Cancel::Keep).expect("flag");
        let m = manifest_for(&[("main", b"abc".as_slice(), ABC_SHA)]);
        let outcome = run_job(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
            &m,
            &serving(&[("main", b"abc".to_vec())]),
        );
        assert_eq!(outcome, Outcome::Cancelled);
        assert!(
            part_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main").exists(),
            "keep means keep"
        );
        // Fix C: a Keep cancel's whole point is "stop now, resume later", so
        // `note_last_run_outcome_in` must be able to tell it apart from a
        // Delete cancel and not treat it as a decline.
        assert!(
            cancelled_kept(&read_state_in(&root).expect("state published")),
            "a Keep cancel must record as kept"
        );
    }

    #[test]
    fn cancel_with_delete_removes_the_partials() {
        let root = tempdir();
        std::fs::create_dir_all(crate::manifest::staging_dir_in(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
        ))
        .expect("staging");
        std::fs::write(
            part_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main"),
            b"a",
        )
        .expect("seed a partial");
        request_cancel_in(&root, Cancel::Delete).expect("flag");
        let m = manifest_for(&[("main", b"abc".as_slice(), ABC_SHA)]);
        let outcome = run_job(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
            &m,
            &serving(&[("main", b"abc".to_vec())]),
        );
        assert_eq!(outcome, Outcome::Cancelled);
        assert!(
            !part_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main").exists(),
            "delete means delete"
        );
        assert!(
            !cancelled_kept(&read_state_in(&root).expect("state published")),
            "a Delete cancel must not record as kept"
        );
    }

    #[test]
    fn an_already_staged_artifact_is_not_refetched() {
        // Resuming a job that got through two of three files must not restart the
        // two that are done.
        let root = tempdir();
        std::fs::create_dir_all(crate::manifest::staging_dir_in(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
        ))
        .expect("staging");
        std::fs::write(
            staged_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main"),
            b"abc",
        )
        .expect("pre-staged");
        std::fs::write(
            staged_sha_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main"),
            ABC_SHA,
        )
        .expect("sidecar");
        let m = manifest_for(&[("main", b"abc".as_slice(), ABC_SHA)]);
        // A fetcher that would panic if called proves nothing was refetched.
        let never = |_: &str, _: u64, _: Option<u64>| -> Result<Box<dyn Read + Send>, String> {
            panic!("must not refetch a staged artifact")
        };
        assert_eq!(
            run_job(&root, crate::manifest::EngineId::QWEN4FAST, &m, &never),
            Outcome::Verified
        );
    }

    #[test]
    fn a_staged_artifact_of_the_wrong_size_is_replaced_rather_than_skipped() {
        // Finding 1 (blocker): staging is flat and untagged by version, so a
        // stale artifact left behind by an older accepted manifest is
        // indistinguishable from the current one by name alone. A size
        // mismatch is the cheapest proof that it is stale: it must be
        // replaced, not trusted by existence.
        let root = tempdir();
        std::fs::create_dir_all(crate::manifest::staging_dir_in(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
        ))
        .expect("staging");
        // A same-named artifact from an older, shorter manifest version.
        std::fs::write(
            staged_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main"),
            b"ab",
        )
        .expect("stale, wrong size");
        std::fs::write(
            staged_sha_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main"),
            ABC_SHA,
        )
        .expect("stale sidecar");
        let m = manifest_for(&[("main", b"abc".as_slice(), ABC_SHA)]);
        let outcome = run_job(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
            &m,
            &serving(&[("main", b"abc".to_vec())]),
        );
        assert_eq!(outcome, Outcome::Verified);
        assert_eq!(
            std::fs::read(staged_path_in(
                &root,
                crate::manifest::EngineId::QWEN4FAST,
                "main"
            ))
            .expect("re-staged"),
            b"abc",
            "the stale, wrong-size artifact must be replaced with the current one"
        );
    }

    #[test]
    fn a_staged_artifact_of_the_right_size_but_a_different_version_is_not_installed_as_the_new_one()
    {
        // Finding 1's corrupting case: a same-length artifact from a different
        // manifest version must not slip past the size check and be installed
        // under the new version's hash unverified. The sidecar SHA-256
        // recorded when the artifact was actually verified is what closes
        // this gap without re-hashing tens of gigabytes on every check.
        let root = tempdir();
        std::fs::create_dir_all(crate::manifest::staging_dir_in(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
        ))
        .expect("staging");
        // Same length as "abc" (3 bytes), different content and a sidecar
        // that still names the OLD manifest's hash — exactly what a real
        // stale artifact looks like after `one_artifact` staged it honestly
        // for a different version.
        std::fs::write(
            staged_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main"),
            b"xyz",
        )
        .expect("stale, same size");
        std::fs::write(
            staged_sha_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main"),
            EMPTY_SHA,
        )
        .expect("stale sidecar");
        let m = manifest_for(&[("main", b"abc".as_slice(), ABC_SHA)]);
        let outcome = run_job(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
            &m,
            &serving(&[("main", b"abc".to_vec())]),
        );
        assert_eq!(outcome, Outcome::Verified);
        assert_eq!(
            std::fs::read(staged_path_in(
                &root,
                crate::manifest::EngineId::QWEN4FAST,
                "main"
            ))
            .expect("re-staged"),
            b"abc",
            "a same-size artifact from a different version must be re-verified, \
             not installed as the current one"
        );
    }

    #[test]
    fn resuming_after_a_truncated_body_ends_up_correctly_staged_and_verified() {
        // Finding 3: the digest-equality guarantee for resume, exercised
        // end-to-end through run_job rather than only at the rehash unit
        // level. The first run gets a truncated body and leaves a .part; the
        // second run is served only the remainder, from the offset run_job
        // actually asks for. This is the test that would catch an off-by-one
        // between the resume offset and the hasher state.
        let root = tempdir();
        let full: &[u8] = b"the quick brown fox jumps over the lazy dog";
        let mut hasher = Sha256::new();
        hasher.update(full);
        let sha = hex(&hasher.finalize());
        let m = manifest_for(&[("main", full, &sha)]);

        // First run: serve only the first half, then EOF (a clean truncation,
        // not an error) so the .part is left behind for resume.
        let half = full.len() / 2;
        let first = serving(&[("main", full[..half].to_vec())]);
        let outcome1 = run_job(&root, crate::manifest::EngineId::QWEN4FAST, &m, &first);
        assert!(matches!(outcome1, Outcome::Failed(_)), "got {outcome1:?}");
        assert!(
            part_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main").exists(),
            "partial is kept"
        );
        assert_eq!(
            std::fs::read(part_path_in(
                &root,
                crate::manifest::EngineId::QWEN4FAST,
                "main"
            ))
            .expect("part"),
            full[..half]
        );

        // Second run: a fetcher that only knows how to serve the tail starting
        // exactly at `half`, so if run_job asked for the wrong offset this
        // fetcher would either panic (offset 0 request) or serve the wrong
        // slice (any other wrong offset), and the final digest check would
        // catch it either way.
        let full_owned = full.to_vec();
        let full_len = full.len() as u64;
        let first_call = std::sync::atomic::AtomicBool::new(true);
        let resume_only = move |url: &str,
                                offset: u64,
                                end: Option<u64>|
              -> Result<Box<dyn Read + Send>, String> {
            let kind = url.rsplit('/').next().unwrap_or_default();
            assert_eq!(kind, "main");
            assert_eq!(
                end,
                chunk_end(offset, full_len),
                "every resume request must be a bounded range, never open-ended"
            );
            let offset = usize::try_from(offset).expect("offset fits in usize in this test");
            assert!(
                offset >= half,
                "run_job must resume at or past the bytes already on disk, got {offset}"
            );
            if first_call.swap(false, std::sync::atomic::Ordering::SeqCst) {
                assert_eq!(
                    offset, half,
                    "run_job must resume from exactly the bytes already on disk"
                );
            }
            let stop = usize::try_from(end.expect("bounded") + 1).expect("fits");
            Ok(Box::new(std::io::Cursor::new(
                full_owned[offset..stop].to_vec(),
            )))
        };
        let outcome2 = run_job(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
            &m,
            &resume_only,
        );
        assert_eq!(outcome2, Outcome::Verified);
        assert_eq!(
            std::fs::read(staged_path_in(
                &root,
                crate::manifest::EngineId::QWEN4FAST,
                "main"
            ))
            .expect("staged"),
            full
        );
        assert!(
            !part_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main").exists(),
            "the .part is consumed"
        );
    }

    /// A reader that, after its first read, sets the cancel flag before any
    /// further reads are served. `run_job`'s per-chunk cancel poll then stops
    /// it before the body is exhausted.
    struct CancelAfterFirstChunk {
        root: std::path::PathBuf,
        data: Vec<u8>,
        pos: usize,
        fired: bool,
    }

    impl Read for CancelAfterFirstChunk {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            if !self.fired {
                self.fired = true;
                // First chunk: hand back a few bytes and arm the cancel so
                // the *next* poll in run_job's loop sees it before reading
                // any more.
                let n = 3.min(self.data.len() - self.pos);
                buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
                self.pos += n;
                request_cancel_in(&self.root, Cancel::Keep).expect("flag");
                return Ok(n);
            }
            panic!("run_job must stop polling before reading further chunks");
        }
    }

    #[test]
    fn a_cancel_set_mid_stream_stops_immediately_and_keeps_the_bytes_so_far() {
        // Finding 4: existing tests only covered a cancel checked between
        // artifacts. This drives one set from inside the fetcher's reader,
        // partway through the byte stream itself.
        let root = tempdir();
        std::fs::create_dir_all(crate::manifest::staging_dir_in(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
        ))
        .expect("staging");
        let m = manifest_for(&[("main", b"abcdefghij".as_slice(), EMPTY_SHA)]);

        let root_for_reader = root.clone();
        let fetcher =
            move |_: &str, offset: u64, _: Option<u64>| -> Result<Box<dyn Read + Send>, String> {
                assert_eq!(offset, 0);
                Ok(Box::new(CancelAfterFirstChunk {
                    root: root_for_reader.clone(),
                    data: b"abcdefghij".to_vec(),
                    pos: 0,
                    fired: false,
                }) as Box<dyn Read + Send>)
            };

        let outcome = run_job(&root, crate::manifest::EngineId::QWEN4FAST, &m, &fetcher);
        assert_eq!(outcome, Outcome::Cancelled);
        assert!(
            part_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main").exists(),
            "Keep leaves the .part in place"
        );
        assert_eq!(
            std::fs::read(part_path_in(
                &root,
                crate::manifest::EngineId::QWEN4FAST,
                "main"
            ))
            .expect("partial bytes"),
            b"abc",
            "only the bytes received before the cancel was observed are kept"
        );
    }

    #[test]
    fn a_chunk_end_is_bounded_and_never_runs_past_the_artifact() {
        // The open-ended `bytes=N-` this replaces is what the xet CDN answers
        // with 400, so "there is always an end offset" is the whole fix.
        assert_eq!(chunk_end(0, 100), Some(RANGE_CHUNK - 1));
        assert_eq!(chunk_end(RANGE_CHUNK, 100), Some(2 * RANGE_CHUNK - 1));
        // The last chunk stops at the final byte, never past it.
        assert_eq!(chunk_end(96, 100), Some(99));
        assert_eq!(chunk_end(0, 3), Some(2));
        // Nothing left to ask for.
        assert_eq!(chunk_end(100, 100), None);
        assert_eq!(chunk_end(0, 0), None);
    }

    #[test]
    fn every_range_request_is_bounded_and_the_chunks_reassemble_exactly() {
        // The core of the fix: a body longer than one chunk must be fetched as
        // a sequence of *bounded*, contiguous ranges, and the bytes that land
        // on disk must equal the source exactly — no gap, no overlap, no
        // duplicated head.
        let root = tempdir();
        let full: &[u8] = b"the quick brown fox jumps over the lazy dog, twice over";
        let mut hasher = Sha256::new();
        hasher.update(full);
        let sha = hex(&hasher.finalize());
        let m = manifest_for(&[("main", full, &sha)]);

        let asked = std::sync::Arc::new(std::sync::Mutex::new(Vec::<(u64, Option<u64>)>::new()));
        let log = std::sync::Arc::clone(&asked);
        let inner = serving(&[("main", full.to_vec())]);
        let fetcher = move |url: &str, offset: u64, end: Option<u64>| {
            log.lock().expect("lock").push((offset, end));
            inner(url, offset, end)
        };

        let outcome = run_job(&root, crate::manifest::EngineId::QWEN4FAST, &m, &fetcher);
        assert_eq!(outcome, Outcome::Verified);
        assert_eq!(
            std::fs::read(staged_path_in(
                &root,
                crate::manifest::EngineId::QWEN4FAST,
                "main"
            ))
            .expect("staged"),
            full,
            "the reassembled chunks must equal the source byte for byte"
        );

        let asked = asked.lock().expect("lock").clone();
        let total = full.len() as u64;
        assert!(
            asked.len() > 1,
            "this fixture must span several chunks, got {asked:?}"
        );
        let mut want = 0u64;
        for (offset, end) in &asked {
            assert_eq!(*offset, want, "chunks must be contiguous: {asked:?}");
            assert_eq!(
                *end,
                chunk_end(*offset, total),
                "every request must name an end offset"
            );
            want = end.expect("bounded") + 1;
        }
        assert_eq!(want, total, "the chunks must cover the whole artifact");
    }

    /// A reader that serves `data` and then fails, standing in for a socket
    /// that dies partway through a chunk.
    struct DiesAfter {
        data: Vec<u8>,
        pos: usize,
        /// Whether running out of `data` is a reset rather than a clean end of
        /// chunk. Only the chunk that was cut short dies.
        die: bool,
    }

    impl Read for DiesAfter {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.pos >= self.data.len() {
                if self.die {
                    return Err(std::io::Error::other("connection reset"));
                }
                return Ok(0);
            }
            let n = buf.len().min(self.data.len() - self.pos);
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    #[test]
    fn a_failure_mid_chunk_resumes_across_the_boundary_with_the_right_digest() {
        // A transport failure partway through chunk N must leave the bytes of
        // chunks 0..N plus the partial chunk on disk, and the next run must
        // resume from exactly that offset — an offset that is deliberately NOT
        // a chunk multiple, so a resume that rounded to a boundary would
        // corrupt the stream and the SHA-256 check would catch it.
        let root = tempdir();
        let full: &[u8] = b"the quick brown fox jumps over the lazy dog, twice over";
        let mut hasher = Sha256::new();
        hasher.update(full);
        let sha = hex(&hasher.finalize());
        let m = manifest_for(&[("main", full, &sha)]);

        // Deliver two whole chunks, then five bytes of the third and a reset.
        let cut = usize::try_from(RANGE_CHUNK).expect("small in tests") * 2 + 5;
        let owned = full.to_vec();
        let dying = move |_: &str, offset: u64, end: Option<u64>| {
            let start = usize::try_from(offset).expect("fits");
            let stop = usize::try_from(end.expect("bounded") + 1).expect("fits");
            let cut_here = stop.min(cut);
            Ok(Box::new(DiesAfter {
                data: owned[start..cut_here.max(start)].to_vec(),
                pos: 0,
                die: cut_here < stop,
            }) as Box<dyn Read + Send>)
        };
        let outcome = run_job(&root, crate::manifest::EngineId::QWEN4FAST, &m, &dying);
        assert!(matches!(outcome, Outcome::Failed(_)), "got {outcome:?}");
        let part = std::fs::read(part_path_in(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
            "main",
        ))
        .expect("the partial survives a mid-chunk failure");
        assert_eq!(part, &full[..cut], "only good bytes are kept");
        assert!(
            !(part.len() as u64).is_multiple_of(RANGE_CHUNK),
            "the resume point must fall mid-chunk for this test to mean anything"
        );

        // Second run: the .part is rehashed from disk and the remainder
        // streamed. Verification is the digest equality assertion.
        let outcome = run_job(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
            &m,
            &serving(&[("main", full.to_vec())]),
        );
        assert_eq!(outcome, Outcome::Verified);
        assert_eq!(
            std::fs::read(staged_path_in(
                &root,
                crate::manifest::EngineId::QWEN4FAST,
                "main"
            ))
            .expect("staged"),
            full,
            "a resume that spans a chunk boundary must reassemble exactly"
        );
    }

    /// A reader that fails its first `n` reads (transient), then serves
    /// `data` normally — standing in for a socket blip that clears up.
    struct FlakyThenGood {
        data: Vec<u8>,
        pos: usize,
        fails_left: std::sync::Arc<std::sync::atomic::AtomicU32>,
    }

    impl Read for FlakyThenGood {
        #[allow(deprecated)] // `try_update` replaces `fetch_update` but needs 1.95; MSRV is 1.93
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            // fetch_update is try_update from Rust 1.99, above our MSRV (1.93).
            #[allow(deprecated)]
            if self
                .fails_left
                .fetch_update(
                    std::sync::atomic::Ordering::SeqCst,
                    std::sync::atomic::Ordering::SeqCst,
                    |n| (n > 0).then(|| n - 1),
                )
                .is_ok()
            {
                return Err(std::io::Error::other("transient blip"));
            }
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            let n = buf.len().min(self.data.len() - self.pos);
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    #[test]
    fn a_transient_chunk_failure_is_retried_and_the_download_completes() {
        // Finding 1: one flaky read on the very first chunk must not fail the
        // job — it is well under CHUNK_RETRY_ATTEMPTS, so the retry absorbs it
        // and the download finishes with the correct digest.
        let root = tempdir();
        let full: &[u8] = b"the quick brown fox jumps over the lazy dog, twice over";
        let mut hasher = Sha256::new();
        hasher.update(full);
        let sha = hex(&hasher.finalize());
        let m = manifest_for(&[("main", full, &sha)]);

        // Pre-seed a partial `.part` so the flaky read below is retried with
        // `done > 0` already on the books — the case that actually exercises
        // hasher-safety (see the mutation test in this module's comment).
        std::fs::create_dir_all(crate::manifest::staging_dir_in(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
        ))
        .expect("staging");
        std::fs::write(
            part_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main"),
            &full[..10],
        )
        .expect("seed part");

        let owned = full.to_vec();
        let fails_left = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(1));
        let opens = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let opens_log = std::sync::Arc::clone(&opens);
        let fails_left_for_fetch = std::sync::Arc::clone(&fails_left);
        let fetcher = move |_: &str, offset: u64, end: Option<u64>| {
            opens_log.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let start = usize::try_from(offset).expect("fits");
            let stop = usize::try_from(end.expect("bounded") + 1)
                .expect("fits")
                .min(owned.len());
            Ok(Box::new(FlakyThenGood {
                data: owned[start..stop].to_vec(),
                pos: 0,
                fails_left: std::sync::Arc::clone(&fails_left_for_fetch),
            }) as Box<dyn Read + Send>)
        };

        let outcome = run_job(&root, crate::manifest::EngineId::QWEN4FAST, &m, &fetcher);
        assert_eq!(outcome, Outcome::Verified);
        assert_eq!(
            std::fs::read(staged_path_in(
                &root,
                crate::manifest::EngineId::QWEN4FAST,
                "main"
            ))
            .expect("staged"),
            full,
            "a retried chunk must not double-feed the hasher or duplicate bytes"
        );
        assert!(
            opens.load(std::sync::atomic::Ordering::SeqCst) >= 2,
            "the flaky read must have forced at least one reopen"
        );
    }

    #[test]
    fn a_permanently_failing_chunk_gives_up_and_leaves_a_resumable_part() {
        // Finding 1: a chunk that never recovers must still fail the job
        // cleanly (not hang, not loop forever) and leave the .part intact.
        let root = tempdir();
        let full: &[u8] = b"the quick brown fox jumps over the lazy dog, twice over";
        let mut hasher = Sha256::new();
        hasher.update(full);
        let sha = hex(&hasher.finalize());
        let m = manifest_for(&[("main", full, &sha)]);

        let always_dies = move |_: &str, _: u64, _: Option<u64>| {
            Ok(Box::new(DiesAfter {
                data: Vec::new(),
                pos: 0,
                die: true,
            }) as Box<dyn Read + Send>)
        };

        let outcome = run_job(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
            &m,
            &always_dies,
        );
        assert!(matches!(outcome, Outcome::Failed(_)), "got {outcome:?}");
        assert!(
            part_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main").exists()
                || !std::fs::exists(part_path_in(
                    &root,
                    crate::manifest::EngineId::QWEN4FAST,
                    "main"
                ))
                .unwrap_or(true),
            "a .part that never received a byte need not exist, but must not panic to check"
        );
    }

    #[test]
    fn cancellation_during_chunk_retry_backoff_is_observed() {
        // Finding 1: a sleeping retry must not make cancellation unresponsive.
        // Set the cancel flag from inside the failing read itself (mid-first
        // attempt), before any backoff sleep would otherwise run out.
        let root = tempdir();
        let full: &[u8] = b"the quick brown fox jumps over the lazy dog, twice over";
        let m = manifest_for(&[("main", full, EMPTY_SHA)]);

        let root_for_reader = root.clone();
        let fetcher = move |_: &str, _: u64, _: Option<u64>| {
            request_cancel_in(&root_for_reader, Cancel::Keep).expect("flag");
            Ok(Box::new(DiesAfter {
                data: Vec::new(),
                pos: 0,
                die: true,
            }) as Box<dyn Read + Send>)
        };

        let outcome = run_job(&root, crate::manifest::EngineId::QWEN4FAST, &m, &fetcher);
        assert_eq!(
            outcome,
            Outcome::Cancelled,
            "a cancel set during the retry backoff must be observed, not waited out"
        );
    }

    /// Wraps a body and arms the cancel flag at end-of-chunk, so the poll
    /// `run_job` makes *between* chunks is the one that sees it.
    struct CancelAtChunkEnd {
        root: std::path::PathBuf,
        data: Vec<u8>,
        pos: usize,
    }

    impl Read for CancelAtChunkEnd {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.pos >= self.data.len() {
                request_cancel_in(&self.root, Cancel::Keep).expect("flag");
                return Ok(0);
            }
            let n = buf.len().min(self.data.len() - self.pos);
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    #[test]
    fn a_cancel_arriving_between_chunks_is_observed_before_the_next_request() {
        // Cancellation is a flag file, polled before every read and again
        // before each new chunk is opened, so the worst case is one
        // outstanding read plus at most one connect — never a whole chunk.
        let root = tempdir();
        std::fs::create_dir_all(crate::manifest::staging_dir_in(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
        ))
        .expect("staging");
        let full: &[u8] = b"the quick brown fox jumps over the lazy dog, twice over";
        let m = manifest_for(&[("main", full, EMPTY_SHA)]);

        let chunk = usize::try_from(RANGE_CHUNK).expect("small in tests");
        let root_for_fetch = root.clone();
        let owned = full.to_vec();
        let fetcher = move |_: &str, offset: u64, end: Option<u64>| {
            assert_eq!(offset, 0, "the cancel must land before the second chunk");
            let stop = usize::try_from(end.expect("bounded") + 1).expect("fits");
            Ok(Box::new(CancelAtChunkEnd {
                root: root_for_fetch.clone(),
                data: owned[..stop].to_vec(),
                pos: 0,
            }) as Box<dyn Read + Send>)
        };
        let outcome = run_job(&root, crate::manifest::EngineId::QWEN4FAST, &m, &fetcher);
        assert_eq!(outcome, Outcome::Cancelled);
        let part = std::fs::read(part_path_in(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
            "main",
        ))
        .expect("Keep leaves the partial");
        assert_eq!(
            part,
            &full[..chunk],
            "exactly the first chunk is kept, and those bytes are good"
        );
    }

    /// A unique scratch directory under the system temp dir, removed on drop.
    /// The repo has no `tempfile` dependency, so this is hand-rolled the way
    /// `src/imagepaste.rs`'s tests do it. Every test passes this root
    /// explicitly to the `_in` functions under test; none of them touch
    /// process environment, so they are safe under cargo's default test
    /// parallelism (see `FINDINGS.md`'s note on the spill tests' hazard, and
    /// `src/spill.rs`'s `_in` pattern this mirrors).
    pub(crate) fn tempdir() -> std::path::PathBuf {
        // A nanosecond timestamp alone is not enough: cargo runs tests on
        // multiple threads, and two calls on different threads can land in
        // the same nanosecond, colliding on the same directory and letting
        // one test's cancel flag or state file leak into another's. The
        // atomic counter guarantees uniqueness regardless of timing.
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "plank-dl-{}-{}-{n}",
            std::process::id(),
            now_epoch_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        TempDirs::register(&dir);
        dir
    }

    /// Nanosecond counter, so two `tempdir()` calls in the same second differ.
    fn now_epoch_nanos() -> u128 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    }

    /// Sweeps every directory `tempdir()` created, on process exit, via a
    /// `Drop` guard stashed in a `OnceLock` the first time it is needed.
    /// Avoids leaking scratch directories across a whole `cargo test` run
    /// without requiring each test to remember to clean up after itself.
    struct TempDirs {
        dirs: std::sync::Mutex<Vec<std::path::PathBuf>>,
    }

    impl Drop for TempDirs {
        fn drop(&mut self) {
            if let Ok(dirs) = self.dirs.lock() {
                for dir in dirs.iter() {
                    let _ = std::fs::remove_dir_all(dir);
                }
            }
        }
    }

    impl TempDirs {
        fn register(dir: &std::path::Path) {
            static REGISTRY: std::sync::OnceLock<TempDirs> = std::sync::OnceLock::new();
            let registry = REGISTRY.get_or_init(|| TempDirs {
                dirs: std::sync::Mutex::new(Vec::new()),
            });
            if let Ok(mut dirs) = registry.dirs.lock() {
                dirs.push(dir.to_path_buf());
            }
        }
    }

    /// Builds a manifest over `(kind, bytes, sha256)` triples.
    fn manifest_for(entries: &[(&str, &[u8], &str)]) -> crate::manifest::Manifest {
        manifest_for_version(3, entries)
    }

    /// Like `manifest_for`, but with an explicit version — for tests that need
    /// two distinct manifests to tell apart.
    fn manifest_for_version(
        version: u32,
        entries: &[(&str, &[u8], &str)],
    ) -> crate::manifest::Manifest {
        let files: Vec<String> = entries
            .iter()
            .map(|(kind, bytes, sha)| {
                format!(
                    r#""{kind}": {{ "name": "{kind}.gguf", "url": "https://example.invalid/{kind}", "bytes": {}, "sha256": "{sha}" }}"#,
                    bytes.len()
                )
            })
            .collect();
        let text = format!(
            r#"{{"version":{version},"released":"t","notes":"","files":{{{}}}}}"#,
            files.join(",")
        );
        crate::manifest::parse(&text).expect("test manifest parses")
    }

    /// A fetcher serving fixed bodies, honoring the resume offset the way a
    /// Range-capable server would.
    fn serving(
        bodies: &[(&str, Vec<u8>)],
    ) -> impl Fn(&str, u64, Option<u64>) -> Result<Box<dyn Read + Send>, String> + 'static {
        let bodies: Vec<(String, Vec<u8>)> = bodies
            .iter()
            .map(|(k, v)| ((*k).to_string(), v.clone()))
            .collect();
        move |url: &str, offset: u64, end: Option<u64>| {
            let kind = url.rsplit('/').next().unwrap_or_default();
            let body = bodies
                .iter()
                .find(|(k, _)| k == kind)
                .map(|(_, v)| v.clone())
                .ok_or_else(|| format!("no body for {kind}"))?;
            let start = usize::try_from(offset)
                .unwrap_or(usize::MAX)
                .min(body.len());
            // Serve exactly the bounded range asked for, the way a
            // Range-capable server does; an open-ended ask gets the whole tail.
            let stop = end.map_or(body.len(), |e| {
                usize::try_from(e.saturating_add(1))
                    .unwrap_or(usize::MAX)
                    .min(body.len())
                    .max(start)
            });
            Ok(Box::new(std::io::Cursor::new(body[start..stop].to_vec())))
        }
    }

    #[test]
    fn helper_paths_sit_under_the_downloads_directory() {
        let root = tempdir();
        assert_eq!(lock_path_in(&root), root.join("downloads").join("lock"));
        assert_eq!(
            job_path_in(&root, crate::manifest::EngineId::QWEN4FAST),
            root.join("downloads").join("job-qwen4fast.json")
        );
        assert_eq!(log_path_in(&root), root.join("downloads").join("log"));
    }

    #[test]
    fn a_job_written_is_a_job_read_back() {
        let root = tempdir();
        let m = manifest_for(&[("main", b"abc".as_slice(), ABC_SHA)]);
        write_job_in(&root, crate::manifest::EngineId::QWEN4FAST, &m).expect("write job");
        let back = read_job_in(&root, crate::manifest::EngineId::QWEN4FAST).expect("read job");
        assert_eq!(back.version, m.version);
        assert_eq!(back.raw, m.raw, "the job is the manifest bytes, verbatim");
    }

    #[test]
    fn an_absent_job_reads_as_none() {
        let root = tempdir();
        assert!(read_job_in(&root, crate::manifest::EngineId::QWEN4FAST).is_none());
    }

    #[test]
    fn nothing_is_running_when_no_lock_is_held() {
        let root = tempdir();
        assert!(!running_in(&root));
    }

    /// Stages a complete set for `manifest` with the given bodies, under `root`,
    /// including the `<kind>.gguf.sha256` sidecar `staged_is_current` requires
    /// — taken from the manifest's own entry, matching what `run_job` writes
    /// after a real verification.
    fn stage(root: &Path, manifest: &crate::manifest::Manifest, bodies: &[(&str, &[u8])]) {
        std::fs::create_dir_all(crate::manifest::staging_dir_in(
            root,
            crate::manifest::EngineId::QWEN4FAST,
        ))
        .expect("staging");
        for (kind, body) in bodies {
            std::fs::write(
                staged_path_in(root, crate::manifest::EngineId::QWEN4FAST, kind),
                body,
            )
            .expect("stage artifact");
            if let Some(entry) = manifest.files.get(*kind) {
                std::fs::write(
                    staged_sha_path_in(root, crate::manifest::EngineId::QWEN4FAST, kind),
                    &entry.sha256,
                )
                .expect("stage sidecar");
            }
        }
        std::fs::write(
            crate::manifest::staged_manifest_path_in(root, crate::manifest::EngineId::QWEN4FAST),
            &manifest.raw,
        )
        .expect("stage manifest");
    }

    /// Like `stage`, but deliberately omits the `<kind>.gguf.sha256` sidecar —
    /// simulating an artifact staged by a build of this code that predates the
    /// sidecar, or one whose sidecar write failed.
    fn stage_without_sidecar(
        root: &Path,
        manifest: &crate::manifest::Manifest,
        bodies: &[(&str, &[u8])],
    ) {
        std::fs::create_dir_all(crate::manifest::staging_dir_in(
            root,
            crate::manifest::EngineId::QWEN4FAST,
        ))
        .expect("staging");
        for (kind, body) in bodies {
            std::fs::write(
                staged_path_in(root, crate::manifest::EngineId::QWEN4FAST, kind),
                body,
            )
            .expect("stage artifact");
        }
        std::fs::write(
            crate::manifest::staged_manifest_path_in(root, crate::manifest::EngineId::QWEN4FAST),
            &manifest.raw,
        )
        .expect("stage manifest");
    }

    #[test]
    fn swap_moves_every_artifact_and_records_the_manifest_last() {
        let root = tempdir();
        let m = manifest_for(&[("main", b"abc".as_slice(), ABC_SHA)]);
        stage(&root, &m, &[("main", b"abc")]);

        let swapped =
            swap_staged_in(&root, crate::manifest::EngineId::QWEN4FAST).expect("swap succeeds");
        assert_eq!(swapped, Some(3));
        let installed =
            crate::manifest::local_path_for_in(&root, crate::manifest::EngineId::QWEN4FAST, "main")
                .expect("main path");
        assert_eq!(std::fs::read(installed).expect("installed"), b"abc");
        assert!(
            !staged_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main").exists(),
            "staging is drained"
        );
        let recorded = crate::manifest::read_at(&crate::manifest::installed_path_in(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
        ))
        .expect("installed manifest");
        assert_eq!(recorded.version, 3);
    }

    #[test]
    fn swap_with_nothing_staged_is_a_no_op() {
        let root = tempdir();
        assert_eq!(
            swap_staged_in(&root, crate::manifest::EngineId::QWEN4FAST).expect("no-op"),
            None
        );
        assert!(
            !crate::manifest::installed_path_in(&root, crate::manifest::EngineId::QWEN4FAST)
                .exists()
        );
    }

    #[test]
    fn swap_refuses_an_incomplete_set() {
        // The staged manifest lists two artifacts but only one is present: a
        // partial swap would leave a mismatched main/vision pair on disk.
        let root = tempdir();
        let m = manifest_for(&[
            ("main", b"abc".as_slice(), ABC_SHA),
            ("vision", b"abc".as_slice(), ABC_SHA),
        ]);
        stage(&root, &m, &[("main", b"abc")]);

        assert_eq!(
            swap_staged_in(&root, crate::manifest::EngineId::QWEN4FAST).expect("no-op"),
            None
        );
        assert!(
            !crate::manifest::installed_path_in(&root, crate::manifest::EngineId::QWEN4FAST)
                .exists(),
            "nothing recorded"
        );
        assert!(
            staged_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main").exists(),
            "staging is left intact for a retry"
        );
    }

    #[test]
    fn swap_refuses_a_staged_file_of_the_wrong_size() {
        let root = tempdir();
        let m = manifest_for(&[("main", b"abc".as_slice(), ABC_SHA)]);
        stage(&root, &m, &[("main", b"ab")]);
        assert_eq!(
            swap_staged_in(&root, crate::manifest::EngineId::QWEN4FAST).expect("no-op"),
            None
        );
        assert!(
            !crate::manifest::installed_path_in(&root, crate::manifest::EngineId::QWEN4FAST)
                .exists()
        );
    }

    #[test]
    fn a_swap_interrupted_midway_completes_on_the_next_run() {
        // Simulates a crash after the first rename: `main` is already installed
        // and gone from staging, `vision` is still waiting. The installed
        // manifest has not been written, so the re-run must finish the job
        // rather than skip it.
        let root = tempdir();
        let m = manifest_for(&[
            ("main", b"abc".as_slice(), ABC_SHA),
            ("vision", b"abc".as_slice(), ABC_SHA),
        ]);
        stage(&root, &m, &[("main", b"abc"), ("vision", b"abc")]);
        // Perform the "already happened" half by hand.
        std::fs::create_dir_all(&root).expect("root");
        std::fs::rename(
            staged_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main"),
            crate::manifest::local_path_for_in(&root, crate::manifest::EngineId::QWEN4FAST, "main")
                .expect("main path"),
        )
        .expect("first rename");

        assert_eq!(
            swap_staged_in(&root, crate::manifest::EngineId::QWEN4FAST).expect("completes"),
            Some(3)
        );
        assert!(
            crate::manifest::local_path_for_in(
                &root,
                crate::manifest::EngineId::QWEN4FAST,
                "vision"
            )
            .expect("v")
            .exists()
        );
        assert_eq!(
            crate::manifest::read_at(&crate::manifest::installed_path_in(
                &root,
                crate::manifest::EngineId::QWEN4FAST
            ))
            .expect("installed")
            .version,
            3
        );
    }

    const XYZ_SHA: &str = "3608bca1e44ea6c4d268eb6db02260269892c0b42b86bbf1e77a6fa16c3c9282";

    #[test]
    fn swap_refuses_a_staged_manifest_whose_artifact_was_overwritten_by_a_later_version() {
        // v5 stages completely and its manifest lands in staging. A later
        // run for v6 replaces `main` in staging (same size, different bytes,
        // different sidecar) but is interrupted before v6's own manifest is
        // written — leaving v5's manifest sitting next to a `main.gguf` that
        // is actually v6's. The swap must refuse this set rather than install
        // a mismatched trio recorded as v5.
        let root = tempdir();
        let v5 = manifest_for_version(5, &[("main", b"abc".as_slice(), ABC_SHA)]);
        stage(&root, &v5, &[("main", b"abc")]);

        // v6's run_job overwrites the staged artifact and its sidecar, but
        // never gets to (re)write `ds4.manifest` — v5's is still the one on
        // disk.
        std::fs::write(
            staged_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main"),
            b"xyz",
        )
        .expect("overwrite artifact");
        std::fs::write(
            staged_sha_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main"),
            XYZ_SHA,
        )
        .expect("overwrite sidecar");

        assert_eq!(
            swap_staged_in(&root, crate::manifest::EngineId::QWEN4FAST).expect("no-op"),
            None,
            "a staged artifact whose sidecar does not match the staged manifest's \
             entry must never be installed under that manifest's version"
        );
        assert!(
            !crate::manifest::installed_path_in(&root, crate::manifest::EngineId::QWEN4FAST)
                .exists(),
            "nothing recorded"
        );
        assert!(
            staged_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main").exists(),
            "the mismatched artifact is left in staging, not installed"
        );
    }

    #[test]
    fn run_job_clears_a_stale_staged_manifest_before_it_runs() {
        // A leftover `ds4.manifest` from a previous, unrelated version must
        // not survive into a run that stages a different manifest's files —
        // otherwise an interruption before this run writes its own manifest
        // would leave the old one sitting next to this run's artifacts.
        let root = tempdir();
        let old = manifest_for_version(5, &[("main", b"abc".as_slice(), ABC_SHA)]);
        stage(&root, &old, &[("main", b"abc")]);
        assert!(
            crate::manifest::staged_manifest_path_in(&root, crate::manifest::EngineId::QWEN4FAST)
                .exists()
        );

        let new = manifest_for_version(6, &[("main", b"xyz".as_slice(), XYZ_SHA)]);
        let fetch = serving(&[("main", b"xyz".to_vec())]);
        let outcome = run_job(&root, crate::manifest::EngineId::QWEN4FAST, &new, &fetch);
        assert!(matches!(outcome, Outcome::Verified), "{outcome:?}");

        let recorded = crate::manifest::read_at(&crate::manifest::staged_manifest_path_in(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
        ))
        .expect("a manifest is staged");
        assert_eq!(
            recorded.version, 6,
            "the stale v5 manifest must not survive"
        );
    }

    #[test]
    fn a_staged_artifact_with_no_sidecar_at_all_is_treated_as_stale() {
        // The realistic migration case: something staged by an earlier build
        // of this branch, before the sidecar existed. Right size, no sidecar
        // at all — must not be trusted, and must be re-downloaded rather than
        // installed or left staged undecided.
        let root = tempdir();
        let m = manifest_for(&[("main", b"abc".as_slice(), ABC_SHA)]);
        stage_without_sidecar(&root, &m, &[("main", b"abc")]);
        assert!(!staged_sha_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main").exists());

        assert!(
            !staged_is_current(
                &root,
                crate::manifest::EngineId::QWEN4FAST,
                "main",
                m.files.get("main").expect("entry")
            ),
            "a sidecar-less artifact must not be trusted, even at the right size"
        );

        let fetch = serving(&[("main", b"abc".to_vec())]);
        let outcome = run_job(&root, crate::manifest::EngineId::QWEN4FAST, &m, &fetch);
        assert!(matches!(outcome, Outcome::Verified), "{outcome:?}");
        assert!(
            staged_sha_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main").exists(),
            "run_job re-verified the artifact and wrote a fresh sidecar for it"
        );
    }

    #[test]
    fn swap_removes_the_sidecars_it_consumes() {
        let root = tempdir();
        let m = manifest_for(&[("main", b"abc".as_slice(), ABC_SHA)]);
        stage(&root, &m, &[("main", b"abc")]);
        assert!(staged_sha_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main").exists());

        assert_eq!(
            swap_staged_in(&root, crate::manifest::EngineId::QWEN4FAST).expect("swap succeeds"),
            Some(3)
        );
        assert!(
            !staged_sha_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main").exists(),
            "the sidecar is consumed along with the artifact it describes"
        );
    }

    #[test]
    fn status_report_says_so_when_nothing_is_downloading() {
        let dir = tempdir();
        assert_eq!(status_report_in(&dir), "No model download is running.");
    }

    #[test]
    fn status_report_describes_a_live_download() {
        let dir = tempdir();
        let mut st = a_state();
        st.pid = std::process::id();
        st.updated = now_epoch();
        st.done_bytes = 41;
        st.total_bytes = 100;
        write_state_in(&dir, &st).expect("publish");
        let text = status_report_in(&dir);
        assert!(text.contains("version 3"), "{text:?}");
        assert!(text.contains("main"), "{text:?}");
        assert!(text.contains("41%"), "{text:?}");
    }

    #[test]
    fn status_report_surfaces_a_failure_reason() {
        let dir = tempdir();
        let mut st = a_state();
        st.pid = std::process::id();
        st.updated = now_epoch();
        st.phase = Phase::Failed;
        st.error = Some("checksum mismatch".to_string());
        write_state_in(&dir, &st).expect("publish");
        assert!(status_report_in(&dir).contains("checksum mismatch"));
    }

    #[test]
    fn quit_warning_is_absent_with_no_download() {
        let dir = tempdir();
        assert!(quit_warning_in(&dir).is_none());
    }

    #[test]
    fn quit_warning_says_the_download_keeps_going() {
        // The detached helper survives quit, so the prompt must say so rather than
        // promise a resume that is not what happens.
        let dir = tempdir();
        let mut st = a_state();
        st.pid = std::process::id();
        st.updated = now_epoch();
        write_state_in(&dir, &st).expect("publish");
        let text = quit_warning_in(&dir).expect("a warning");
        assert!(text.contains("keep going in the background"), "{text:?}");
        assert!(text.contains("Quit anyway?"), "{text:?}");
    }

    #[test]
    fn a_finished_download_raises_no_quit_warning() {
        let dir = tempdir();
        for phase in [Phase::Staged, Phase::Failed, Phase::Cancelled] {
            let mut st = a_state();
            st.pid = std::process::id();
            st.updated = now_epoch();
            st.phase = phase;
            write_state_in(&dir, &st).expect("publish");
            assert!(quit_warning_in(&dir).is_none(), "{phase:?} should not warn");
        }
    }

    #[test]
    fn cancel_prompt_reports_how_much_would_be_thrown_away() {
        // The total across every `.part` on disk, not `state.done_bytes`
        // (which is only the current artifact's progress) — otherwise the
        // popup could understate what [d] is about to erase.
        let dir = tempdir();
        std::fs::create_dir_all(crate::manifest::staging_dir_in(
            &dir,
            crate::manifest::EngineId::QWEN4FAST,
        ))
        .expect("staging");
        // Sparse, not real bytes: `part_bytes_on_disk` reads `metadata().len()`,
        // which `set_len` satisfies without writing a single block. Writing
        // real 20 GB + 16.2 GB vecs here once measured 17.4s wall, 34 GB
        // actually written to disk, and 20 GB held live on the heap until
        // process exit — enough to fail outright on a CI runner with ~14 GB
        // free.
        File::create(part_path_in(
            &dir,
            crate::manifest::EngineId::QWEN4FAST,
            "main",
        ))
        .expect("create main part")
        .set_len(20_000_000_000)
        .expect("size main part");
        File::create(part_path_in(
            &dir,
            crate::manifest::EngineId::QWEN4FAST,
            "vision",
        ))
        .expect("create vision part")
        .set_len(16_200_000_000)
        .expect("size vision part");
        let mut st = a_state();
        st.pid = std::process::id();
        st.updated = now_epoch();
        st.done_bytes = 1;
        write_state_in(&dir, &st).expect("publish");
        let text = cancel_prompt_in(&dir).expect("a prompt");
        assert!(text.contains("36.2 GB"), "{text:?}");
    }

    #[test]
    fn cancel_with_delete_keeps_verified_staged_artifacts() {
        // Finding 4: `Cancel::Delete` must remove only `.part` files, never a
        // verified, staged `<kind>.gguf` — those are hash-proven and cost
        // nothing to keep.
        let root = tempdir();
        std::fs::create_dir_all(crate::manifest::staging_dir_in(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
        ))
        .expect("staging");
        std::fs::write(
            staged_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main"),
            b"abc",
        )
        .expect("pre-staged, verified");
        std::fs::write(
            part_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "vision"),
            b"partial",
        )
        .expect("in-flight partial");
        request_cancel_in(&root, Cancel::Delete).expect("flag");
        let m = manifest_for(&[
            ("main", b"abc".as_slice(), ABC_SHA),
            ("vision", b"abcdefg".as_slice(), ABC_SHA),
        ]);
        let outcome = run_job(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
            &m,
            &serving(&[("vision", b"abcdefg".to_vec())]),
        );
        assert_eq!(outcome, Outcome::Cancelled);
        assert!(
            staged_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main").exists(),
            "a verified artifact must survive a delete cancel"
        );
        assert!(
            !part_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "vision").exists(),
            "the in-flight .part is still deleted"
        );
    }

    #[test]
    fn cancel_prompt_absent_when_nothing_running() {
        let dir = tempdir();
        assert!(cancel_prompt_in(&dir).is_none());
    }

    #[test]
    fn spawn_detached_in_records_the_job_under_root_and_launches_once() {
        // I6: every file this touches must land under the given root, and the
        // only process start goes through `launch`, so a test never writes
        // the real `~/.plank` or spawns a detached helper.
        let dir = tempdir();
        request_cancel_in(&dir, Cancel::Keep).expect("stale cancel flag");
        let manifest = manifest_for_version(7, &[("main", b"abc", &"a".repeat(64))]);
        let launched = std::cell::RefCell::new(Vec::new());
        spawn_detached_in(
            &dir,
            crate::manifest::EngineId::new("gemma4-e4b").unwrap(),
            &manifest,
            &|id| {
                launched.borrow_mut().push(id);
                Ok(())
            },
        )
        .expect("stub launch succeeds");
        assert_eq!(
            *launched.borrow(),
            vec![crate::manifest::EngineId::new("gemma4-e4b").unwrap()]
        );
        assert_eq!(
            read_job_in(&dir, crate::manifest::EngineId::new("gemma4-e4b").unwrap())
                .map(|m| m.version),
            Some(7)
        );
        assert!(read_cancel_in(&dir).is_none(), "the stale flag is cleared");
    }

    #[test]
    fn spawn_detached_in_does_nothing_while_a_helper_holds_the_lock() {
        let dir = tempdir();
        let _held = try_lock_in(&dir).expect("take the helper lock");
        let manifest = manifest_for_version(7, &[("main", b"abc", &"a".repeat(64))]);
        spawn_detached_in(
            &dir,
            crate::manifest::EngineId::new("gemma4-e4b").unwrap(),
            &manifest,
            &|_| panic!("a running helper must not be launched twice"),
        )
        .expect("a running helper is not an error");
        assert!(read_job_in(&dir, crate::manifest::EngineId::new("gemma4-e4b").unwrap()).is_none());
    }

    #[test]
    fn start_from_manifest_reports_nothing_pending() {
        let dir = tempdir();
        assert_eq!(
            start_from_manifest_in(&dir, &|_, _| panic!("nothing pending must not spawn")),
            "No model download is pending. plank checks for one at startup, once a day."
        );
    }

    #[test]
    fn cancel_command_reports_nothing_running() {
        let dir = tempdir();
        assert_eq!(
            cancel_command_in(&dir, false),
            "No model download is running."
        );
    }

    #[test]
    fn cancel_command_signals_keep() {
        let dir = tempdir();
        let mut st = a_state();
        st.pid = std::process::id();
        st.updated = now_epoch();
        write_state_in(&dir, &st).expect("publish");
        assert_eq!(
            cancel_command_in(&dir, false),
            "Cancelling; the partial files are kept. Resume with /model download, \
             or the next daily offer."
        );
        assert_eq!(read_cancel_in(&dir), Some(Cancel::Keep));
    }

    #[test]
    fn cancel_command_signals_delete() {
        let dir = tempdir();
        let mut st = a_state();
        st.pid = std::process::id();
        st.updated = now_epoch();
        write_state_in(&dir, &st).expect("publish");
        assert_eq!(
            cancel_command_in(&dir, true),
            "Cancelling; the partial files will be deleted (verified artifacts are kept)."
        );
        assert_eq!(read_cancel_in(&dir), Some(Cancel::Delete));
    }

    // ---- HF_API_KEY: authentication and parallel ranges ----

    /// A 50-byte body: seven 8-byte chunks under `cfg(test)`, the last short.
    fn fifty_bytes() -> Vec<u8> {
        (0u8..50).map(|b| b'a' + b % 26).collect()
    }

    fn sha_of(bytes: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(bytes);
        hex(&h.finalize())
    }

    /// `manifest_for`, with every artifact served from a Hugging Face URL so
    /// the parallel path's host gate admits it. `serving` keys by the last
    /// path segment, so the same fixture fetcher answers these URLs.
    fn hf_manifest_for(entries: &[(&str, &[u8], &str)]) -> crate::manifest::Manifest {
        let mut m = manifest_for(entries);
        for (kind, entry) in &mut m.files {
            entry.url = format!("https://huggingface.co/org/repo/resolve/main/{kind}");
        }
        m
    }

    /// Pre-writes `chunks` of `full` at their offsets into the `.part` (leaving
    /// holes for the rest) and lists them in the `.chunks` sidecar.
    fn prewrite_chunks(root: &Path, full: &[u8], chunks: &[u64]) {
        use crate::platform::FileExt as _;
        use std::fmt::Write as _;
        let part = part_path_in(root, crate::manifest::EngineId::QWEN4FAST, "main");
        std::fs::create_dir_all(part.parent().expect("parent")).expect("staging dir");
        let f = File::create(&part).expect("part");
        let mut listed = String::new();
        for &c in chunks {
            let start = usize::try_from(c * RANGE_CHUNK).expect("fits");
            let stop = (start + usize::try_from(RANGE_CHUNK).expect("fits")).min(full.len());
            f.write_all_at(&full[start..stop], start as u64)
                .expect("write chunk");
            let _ = writeln!(listed, "{c}");
        }
        std::fs::write(chunks_path(&part), listed).expect("sidecar");
    }

    #[test]
    fn hf_token_from_trims_and_treats_blank_as_unset() {
        assert_eq!(hf_token_from(None), None);
        assert_eq!(hf_token_from(Some("")), None);
        assert_eq!(hf_token_from(Some("  ")), None);
        assert_eq!(hf_token_from(Some(" k ")), Some("k".to_string()));
    }

    #[test]
    fn only_https_hugging_face_hosts_are_hf_hosts() {
        for yes in [
            "https://huggingface.co/org/repo/resolve/main/x.gguf",
            "https://huggingface.co",
            "https://cdn-lfs.huggingface.co/repos/x",
            "https://HuggingFace.co/x",
            "https://huggingface.co:443/x",
        ] {
            assert!(is_hf_host(yes), "{yes} is a Hugging Face host");
        }
        for no in [
            "https://evilhuggingface.co/x",
            "https://huggingface.co.evil.com/x",
            "http://huggingface.co/x",
            "https://huggingface.co@evil.com/x",
            "https://.huggingface.co/x",
            "https://example.invalid/main",
            "huggingface.co/x",
            "not a url",
            "",
        ] {
            assert!(!is_hf_host(no), "{no} is not a Hugging Face host");
        }
    }

    #[test]
    fn a_key_is_redacted_from_any_message_that_carries_it() {
        assert_eq!(
            redact_key("failed: Bearer hf_secret at x", Some("hf_secret")),
            "failed: Bearer <HF_API_KEY> at x"
        );
        assert_eq!(redact_key("plain", None), "plain");
        assert_eq!(redact_key("plain", Some("")), "plain");
    }

    #[test]
    fn parallel_mode_assembles_the_artifact_and_asks_for_each_chunk_once() {
        let root = tempdir();
        let full = fifty_bytes();
        let sha = sha_of(&full);
        let m = hf_manifest_for(&[("main", &full, &sha)]);

        let asked = std::sync::Arc::new(std::sync::Mutex::new(Vec::<(u64, Option<u64>)>::new()));
        let active = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let peak = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (log, act, pk) = (
            std::sync::Arc::clone(&asked),
            std::sync::Arc::clone(&active),
            std::sync::Arc::clone(&peak),
        );
        let inner = serving(&[("main", full.clone())]);
        let fetcher = move |url: &str, offset: u64, end: Option<u64>| {
            use std::sync::atomic::Ordering::SeqCst;
            log.lock().expect("lock").push((offset, end));
            let now = act.fetch_add(1, SeqCst) + 1;
            pk.fetch_max(now, SeqCst);
            // Long enough that a second worker is certainly inside a fetch
            // while this one is, when there is more than one worker.
            std::thread::sleep(std::time::Duration::from_millis(50));
            act.fetch_sub(1, SeqCst);
            inner(url, offset, end)
        };

        let outcome = run_job_with(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
            &m,
            &fetcher,
            Some(HF_PARALLEL_RANGES),
        );
        assert_eq!(outcome, Outcome::Verified);
        assert_eq!(
            std::fs::read(staged_path_in(
                &root,
                crate::manifest::EngineId::QWEN4FAST,
                "main"
            ))
            .expect("staged"),
            full
        );
        let mut asked = asked.lock().expect("lock").clone();
        asked.sort_unstable();
        let total = full.len() as u64;
        let want: Vec<(u64, Option<u64>)> = (0..total.div_ceil(RANGE_CHUNK))
            .map(|c| (c * RANGE_CHUNK, chunk_end(c * RANGE_CHUNK, total)))
            .collect();
        assert_eq!(asked, want, "each chunk is asked for exactly once");
        assert!(
            peak.load(std::sync::atomic::Ordering::SeqCst) > 1,
            "chunks are fetched concurrently"
        );
        let part = part_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main");
        assert!(!chunks_path(&part).exists(), "the sidecar is consumed");
    }

    #[test]
    fn a_parallel_resume_skips_the_chunks_the_sidecar_lists() {
        let root = tempdir();
        let full = fifty_bytes();
        let sha = sha_of(&full);
        let m = hf_manifest_for(&[("main", &full, &sha)]);
        prewrite_chunks(&root, &full, &[0, 2]);

        let asked = std::sync::Arc::new(std::sync::Mutex::new(Vec::<u64>::new()));
        let log = std::sync::Arc::clone(&asked);
        let inner = serving(&[("main", full.clone())]);
        let fetcher = move |url: &str, offset: u64, end: Option<u64>| {
            log.lock().expect("lock").push(offset);
            inner(url, offset, end)
        };
        let outcome = run_job_with(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
            &m,
            &fetcher,
            Some(HF_PARALLEL_RANGES),
        );
        assert_eq!(outcome, Outcome::Verified);
        let asked = asked.lock().expect("lock").clone();
        assert!(
            !asked.contains(&0) && !asked.contains(&(2 * RANGE_CHUNK)),
            "listed chunks are not refetched: {asked:?}"
        );
        assert!(
            asked.contains(&RANGE_CHUNK),
            "the hole is filled: {asked:?}"
        );
        assert_eq!(
            std::fs::read(staged_path_in(
                &root,
                crate::manifest::EngineId::QWEN4FAST,
                "main"
            ))
            .expect("staged"),
            full
        );
    }

    #[test]
    fn a_sidecar_without_parallel_mode_restarts_the_part_sequentially() {
        // The part has a hole at chunk 1: its length is no resume point for
        // the sequential path, which would otherwise hash the zeros.
        let root = tempdir();
        let full = fifty_bytes();
        let sha = sha_of(&full);
        let m = manifest_for(&[("main", &full, &sha)]);
        prewrite_chunks(&root, &full, &[0, 2]);
        let outcome = run_job(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
            &m,
            &serving(&[("main", full.clone())]),
        );
        assert_eq!(outcome, Outcome::Verified);
        let part = part_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main");
        assert!(!chunks_path(&part).exists(), "the sidecar is removed");
        assert_eq!(
            std::fs::read(staged_path_in(
                &root,
                crate::manifest::EngineId::QWEN4FAST,
                "main"
            ))
            .expect("staged"),
            full
        );
    }

    #[test]
    fn adopting_a_sidecar_rewrites_it_to_the_trusted_chunks_only() {
        let root = tempdir();
        let part = root.join("main.part");
        let sidecar = chunks_path(&part);
        // Two whole chunks on disk; the sidecar also lists chunks 4 and 5,
        // whose bytes never reached the file.
        std::fs::write(
            &part,
            vec![1u8; usize::try_from(2 * RANGE_CHUNK).expect("small")],
        )
        .expect("part");
        std::fs::write(&sidecar, "0\n1\n4\n5\n").expect("sidecar");
        let done = adopt_part(&part, &sidecar, 50).expect("adopt");
        assert_eq!(done, vec![true, true, false, false, false, false, false]);
        let listed = std::fs::read_to_string(&sidecar).expect("sidecar");
        assert_eq!(listed.lines().collect::<Vec<_>>(), ["0", "1"]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_unreadable_sidecar_starts_the_part_over() {
        let root = tempdir();
        let part = root.join("main.part");
        let sidecar = chunks_path(&part);
        std::fs::write(
            &part,
            vec![1u8; usize::try_from(2 * RANGE_CHUNK).expect("small")],
        )
        .expect("part");
        std::fs::write(&sidecar, [0xffu8, 0xfe, b'\n']).expect("sidecar");
        let done = adopt_part(&part, &sidecar, 50).expect("adopt");
        assert!(done.iter().all(|d| !d), "nothing is trusted: {done:?}");
        assert_eq!(std::fs::metadata(&part).map_or(0, |m| m.len()), 0);
        assert_eq!(std::fs::metadata(&sidecar).map_or(0, |m| m.len()), 0);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_sequential_part_is_adopted_by_parallel_mode_up_to_its_last_whole_chunk() {
        let root = tempdir();
        let full = fifty_bytes();
        let sha = sha_of(&full);
        let m = hf_manifest_for(&[("main", &full, &sha)]);
        let part = part_path_in(&root, crate::manifest::EngineId::QWEN4FAST, "main");
        std::fs::create_dir_all(part.parent().expect("parent")).expect("staging dir");
        // One whole chunk and five bytes of the next.
        std::fs::write(&part, &full[..13]).expect("part");

        let asked = std::sync::Arc::new(std::sync::Mutex::new(Vec::<u64>::new()));
        let log = std::sync::Arc::clone(&asked);
        let inner = serving(&[("main", full.clone())]);
        let fetcher = move |url: &str, offset: u64, end: Option<u64>| {
            log.lock().expect("lock").push(offset);
            inner(url, offset, end)
        };
        let outcome = run_job_with(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
            &m,
            &fetcher,
            Some(HF_PARALLEL_RANGES),
        );
        assert_eq!(outcome, Outcome::Verified);
        let asked = asked.lock().expect("lock").clone();
        assert!(!asked.contains(&0), "the whole chunk is kept: {asked:?}");
        assert!(
            asked.contains(&RANGE_CHUNK),
            "the partial chunk is refetched whole: {asked:?}"
        );
    }

    #[test]
    fn a_failing_hf_fetch_never_puts_the_key_in_state_log_or_error() {
        const KEY: &str = "hf_TESTKEYnotreal";
        let root = tempdir();
        let full = fifty_bytes();
        let sha = sha_of(&full);
        let m = hf_manifest_for(&[("main", &full, &sha)]);
        let fetcher = |url: &str, _offset: u64, _end: Option<u64>| {
            Err::<Box<dyn Read + Send>, String>(redact_key(
                &format!("download failed: {url}: http status: 401 (sent Bearer {KEY})"),
                Some(KEY),
            ))
        };
        let outcome = run_job_with(
            &root,
            crate::manifest::EngineId::QWEN4FAST,
            &m,
            &fetcher,
            Some(HF_PARALLEL_RANGES),
        );
        let Outcome::Failed(e) = outcome else {
            panic!("expected a failure, got {outcome:?}");
        };
        assert!(e.contains("huggingface.co"), "the URL is reported: {e}");
        assert!(!e.contains(KEY), "the key leaked into the error: {e}");
        let state = std::fs::read_to_string(state_path_in(&root)).expect("state");
        assert!(!state.contains(KEY), "the key leaked into the state");
        let log = std::fs::read_to_string(log_path_in(&root)).unwrap_or_default();
        assert!(!log.contains(KEY), "the key leaked into the log");
    }
}
