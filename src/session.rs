// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Agent session persistence, listing, and history rendering.
//!
//! Port of the ds4 agent sections "Agent KV Store And Session Persistence"
//! and "Session Listing, History Rendering, And Completion". The C agent
//! persists engine KV state plus a rendered token transcript in one file;
//! plank persists the text transcript as the session file and keeps the
//! engine KV state in a fingerprinted `<name>.kv_raw` sidecar (a
//! [`crate::kvcache::KVCache`] keyed by [`KvKey::Session`]), while keeping the
//! same user-visible behavior: sessions
//! live under `~/.plank/kvcache` as `<name>.kv` files. A session id is a
//! memorable `adjective-celebrity` name minted on first save (e.g.
//! `deadly-einstein`), disambiguated with a short guid on the rare filename
//! collision; legacy `<40-hex>.kv` files from earlier versions still load and
//! list, and older payload-less sessions load fine (the sidecar is a pure
//! cache). Titles derive from the first user prompt, listings sort most recent
//! first, and history replay uses the exact `User:` / `Assistant:` /
//! `Tool result:` headers of the C agent.
//!
//! # On-disk format
//!
//! A session file is line-oriented UTF-8 with length-prefixed bodies:
//!
//! ```text
//! plank-session 1
//! created <unix-seconds>
//! used <unix-seconds>
//! title <byte-len>
//! <title bytes>
//! msg <user|assistant> <byte-len> [<unix-seconds>]
//! <message bytes>
//! ...
//! node <id> <parent-id|-> <user|assistant> <byte-len> [<unix-seconds>]
//! <message bytes>
//! ...
//! cwd <byte-len>
//! <project directory bytes>
//! meta <tag-byte-len> <last-prompt-byte-len>
//! <tag bytes>
//! <last prompt bytes>
//! ```
//!
//! Length prefixes make message bodies unambiguous regardless of content.
//! The trailing `meta` record duplicates listing metadata (tag, clipped last
//! user prompt) at the end of the file so `list()` can read it with a
//! bounded tail read instead of parsing the whole transcript; files written
//! before it existed simply lack the record.
//!
//! The trailing timestamp on a `msg`/`node` record is the wall-clock second
//! the message was appended, added for `/insights` (response times, activity
//! by hour, overlapping-session detection). It is optional in both directions:
//! records written before it existed parse with a zero timestamp, and a
//! message with a zero timestamp is written without the field, so a session
//! that never carried stamps stays byte-identical. The `cwd` record is the
//! same kind of optional addition, recording the project directory the session
//! ran in (which the transcript itself does not state).
//!
//! The `msg` records are the session tree's *active branch*; the optional
//! `node` records describe the off-path branches left by `/fork` and `/clone`
//! (issue #65), numbering the active branch `0..n` and continuing from there.
//! A linear session writes no `node` records at all, and a file without them
//! loads as a single-branch tree — that is what keeps every pre-branching
//! session readable.

use std::error::Error;
use std::fmt::{self, Write as _};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Default number of user turns replayed by history rendering.
pub const HISTORY_DEFAULT_TURNS: usize = 3;
/// Maximum user turns history rendering will replay.
pub const HISTORY_MAX_TURNS: usize = 200;

const HISTORY_USER_MAX_LINES: usize = 24;
const HISTORY_USER_MAX_BYTES: usize = 6000;
const HISTORY_ASSISTANT_MAX_LINES: usize = 80;
const HISTORY_ASSISTANT_MAX_BYTES: usize = 12000;
const HISTORY_TOOL_MAX_LINES: usize = 12;
const HISTORY_TOOL_MAX_BYTES: usize = 3000;

const MAGIC: &str = "plank-session 1";
/// Transcript extension for a `DeepSeek` session.
const DS4_FILE_EXT: &str = ".ds4.kv";
/// Transcript extension for a Qwen session.
const QWEN_FILE_EXT: &str = ".qwn.kv";
/// Transcript extension for a Gemma 4 session.
const GEMMA_FILE_EXT: &str = ".gemma.kv";
/// Transcript extension for a Flint session.
const FLINT_FILE_EXT: &str = ".flint.kv";
/// Transcript extension for an Inkling session.
const INKLING_FILE_EXT: &str = ".inkling.kv";
/// Transcript extension for a `DeepSeek` V4.1 session.
///
/// Note it is not a suffix of, nor suffixed by, [`DS4_FILE_EXT`]: `.ds4.kv`
/// and `.ds41.kv` differ before the final `.kv`, so the plain `ends_with`
/// matching everything here does keeps the two families apart.
const DS41_FILE_EXT: &str = ".ds41.kv";
/// The untagged extension every transcript used before the families split.
///
/// Migrated to [`DS4_FILE_EXT`] on first launch; nothing writes it any more.
const LEGACY_FILE_EXT: &str = ".kv";

/// The live model family, for the transcript extension.
///
/// Process-global, like the footer's copy in `status`, and for the same
/// reason: a `SessionStore` is opened from places that hold no engine handle
/// (the `/kvcache` browser, the insights reader), and threading a family
/// through every one of them to name a file extension is not worth it.
/// A tag rather than a flag: this was a `FAMILY_IS_QWEN` bool until V4.1
/// arrived, and a third family no longer fits in a yes/no. `0` is the unset
/// value an untouched static holds, so it has to stay `Ds4` — every transcript
/// written before the families split was a `DeepSeek` one.
static FAMILY_TAG: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(FAMILY_TAG_DS4);

const FAMILY_TAG_DS4: u8 = 0;
const FAMILY_TAG_QWEN: u8 = 1;
const FAMILY_TAG_DS41: u8 = 2;
const FAMILY_TAG_GEMMA: u8 = 3;
const FAMILY_TAG_FLINT: u8 = 4;
const FAMILY_TAG_INKLING: u8 = 5;

/// The [`FAMILY_TAG`] value stored for `family`.
fn family_tag(family: crate::gguf::ModelFamily) -> u8 {
    match family {
        crate::gguf::ModelFamily::Ds4 => FAMILY_TAG_DS4,
        crate::gguf::ModelFamily::Qwen => FAMILY_TAG_QWEN,
        crate::gguf::ModelFamily::Ds41 => FAMILY_TAG_DS41,
        crate::gguf::ModelFamily::Gemma => FAMILY_TAG_GEMMA,
        crate::gguf::ModelFamily::Flint => FAMILY_TAG_FLINT,
        crate::gguf::ModelFamily::Inkling => FAMILY_TAG_INKLING,
    }
}

/// The family a stored [`FAMILY_TAG`] value names.
fn family_from_tag(tag: u8) -> crate::gguf::ModelFamily {
    match tag {
        FAMILY_TAG_QWEN => crate::gguf::ModelFamily::Qwen,
        FAMILY_TAG_DS41 => crate::gguf::ModelFamily::Ds41,
        FAMILY_TAG_GEMMA => crate::gguf::ModelFamily::Gemma,
        FAMILY_TAG_FLINT => crate::gguf::ModelFamily::Flint,
        FAMILY_TAG_INKLING => crate::gguf::ModelFamily::Inkling,
        // Including any value never stored: unset and unknown both read as the
        // pre-split family, never as a wrong one.
        _ => crate::gguf::ModelFamily::Ds4,
    }
}

/// Records the live model family. Called once at startup, before any store is
/// opened; unset means `Ds4`, which is what every transcript written before
/// the families split was.
pub fn set_family(family: crate::gguf::ModelFamily) {
    FAMILY_TAG.store(family_tag(family), std::sync::atomic::Ordering::Relaxed);
}

/// The live model family.
#[must_use]
pub fn family() -> crate::gguf::ModelFamily {
    family_from_tag(FAMILY_TAG.load(std::sync::atomic::Ordering::Relaxed))
}

/// The live family's transcript extension.
#[must_use]
fn current_ext() -> &'static str {
    family_ext(family())
}

/// Transcript extension for a model of this family.
///
/// The families share one directory and are told apart here. The tag sits
/// *before* the extension so a name still ends in `.kv`, and the id remains
/// the part before the first dot — `validate_name` rejects `.`, so a tag can
/// never be mistaken for part of an id.
#[must_use]
pub fn family_ext(family: crate::gguf::ModelFamily) -> &'static str {
    match family {
        crate::gguf::ModelFamily::Ds4 => DS4_FILE_EXT,
        crate::gguf::ModelFamily::Qwen => QWEN_FILE_EXT,
        crate::gguf::ModelFamily::Ds41 => DS41_FILE_EXT,
        crate::gguf::ModelFamily::Gemma => GEMMA_FILE_EXT,
        crate::gguf::ModelFamily::Flint => FLINT_FILE_EXT,
        crate::gguf::ModelFamily::Inkling => INKLING_FILE_EXT,
    }
}
/// Extension of the engine KV payload written beside a transcript.
///
/// The C agent stores the engine payload inside the same `.kv` file as the
/// rendered text; plank's v1 transcript format predates payloads and must
/// keep loading, so the payload lives in a sidecar instead. The sidecar is a
/// rebuildable cache: its signature is a fingerprint tying it to the exact
/// model, system prompt, and rendered transcript, and a mismatch means the
/// payload is ignored and rebuilt by prefill — never trusted (see
/// [`payload_fingerprint`] and [`SessionStore::kv_load`]).
///
/// It shares one extension with the Tier 1 and Tier 2 checkpoints, distinct
/// from the transcripts' [`FILE_EXT`]: every KV body in the cache is a
/// `.kv_raw`, so one scan finds them all and no glob confuses a checkpoint for
/// a transcript.
const PAYLOAD_EXT: &str = crate::kvmeta::BLOB_EXT;

/// Extension the engine KV payload used before the `.kv_raw` unification.
/// Referenced only by [`SessionStore::migrate_legacy_blobs`].
const LEGACY_PAYLOAD_EXT: &str = ".payload";

/// Marker recording that [`SessionStore::migrate_legacy_blobs`] has run. Its
/// presence, not its contents, is the signal.
const MIGRATION_MARKER: &str = ".kvformat-2";

/// Error raised by session store operations.
///
/// Wraps both I/O failures and user-level failures (bad prefix, ambiguous
/// prefix, corrupt file) with a human-readable message matching the C
/// agent's wording where one exists.
pub struct SessionError {
    message: String,
    source: Option<io::Error>,
}

impl SessionError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            source: None,
        }
    }
}

impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl fmt::Debug for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionError")
            .field("message", &self.message)
            .field("source", &self.source)
            .finish()
    }
}

impl Error for SessionError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        self.source.as_ref().map(|e| e as &(dyn Error + 'static))
    }
}

impl From<io::Error> for SessionError {
    fn from(e: io::Error) -> Self {
        Self {
            message: e.to_string(),
            source: Some(e),
        }
    }
}

/// Result alias for session store operations.
pub type Result<T> = std::result::Result<T, SessionError>;

/// Speaker of one transcript message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// A human (or tool-result pseudo-user) turn.
    User,
    /// A model turn.
    Assistant,
}

impl Role {
    fn tag(self) -> &'static str {
        match self {
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }
}

/// One role-tagged message in a session transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    /// Who produced the message.
    pub role: Role,
    /// Raw message text.
    pub text: String,
    /// Wall-clock second the message was appended, or 0 when unknown (every
    /// message loaded from a file written before timestamps existed, and every
    /// message built outside [`Session::push`]). Consumed by
    /// [`crate::insights`]; a zero is written to disk as an absent field.
    pub at: u64,
    /// Image embeddings carried by this message (empty for text-only turns).
    /// Populated when a `view_image` tool result is appended; the engine
    /// appends the image tokens alongside the text during `reconcile`.
    pub images: Vec<crate::engine::VisionImage>,
}

impl Message {
    /// Creates a user message with no timestamp.
    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            text: text.into(),
            at: 0,
            images: Vec::new(),
        }
    }

    /// Creates an assistant message with no timestamp.
    pub fn assistant(text: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            text: text.into(),
            at: 0,
            images: Vec::new(),
        }
    }

    /// Stamps the message with a wall-clock second, replacing any existing one.
    #[must_use]
    pub fn at(mut self, at: u64) -> Self {
        self.at = at;
        self
    }

    /// Attaches image embeddings to this message, for a `view_image` tool
    /// result the engine must append as multimodal tokens.
    #[must_use]
    pub fn with_images(mut self, images: Vec<crate::engine::VisionImage>) -> Self {
        self.images = images;
        self
    }

    /// Tool results are stored as user turns; detect them like the C agent.
    pub(crate) fn is_tool_user(&self) -> bool {
        let t = self.text.trim();
        t.starts_with("<tool_result>") || t.starts_with("Tool:") || t.starts_with("Tool result")
    }

    /// True for the session-start context blocks plank injects itself (agent
    /// instructions, persistent memory, the sub-agent roster, git status, the
    /// date), and the `/hints` notes (`crate::hints::is_note`). They are user
    /// turns as far as the model is concerned, but nobody typed them, so
    /// replaying a session must not show them back, and no listing or title
    /// may take one for the user's prompt.
    pub(crate) fn is_session_context(&self) -> bool {
        self.role == Role::User
            && (crate::context::is_session_context(&self.text) || crate::hints::is_note(&self.text))
    }

    /// Strips a `<tool_result>` wrapper, returning the inner payload.
    pub(crate) fn tool_result_payload(&self) -> &str {
        let t = self.text.trim();
        if let Some(inner) = t.strip_prefix("<tool_result>") {
            inner.strip_suffix("</tool_result>").unwrap_or(inner)
        } else {
            t
        }
    }
}

/// A resumable conversation session.
///
/// The id is a memorable `adjective-celebrity` name minted on first save;
/// resaving keeps the same file name while the transcript evolves.
#[derive(Debug, Clone)]
pub struct Session {
    /// Memorable `adjective-celebrity` id (or a legacy 40-hex id). Minted when
    /// the session starts (see [`SessionStore::mint_id`]) so the name can be
    /// shown while the conversation is still in flight; empty only for a
    /// session built without a store.
    pub id: String,
    /// Title derived from the first user prompt (or set explicitly).
    pub title: String,
    /// Creation time in unix seconds; 0 until the first save.
    pub created_at: u64,
    /// User-assigned tag shown in listings (`/tag`); empty when unset.
    pub tag: String,
    /// Project directory the session ran in; empty when unknown (sessions
    /// saved before the field existed). Recorded for `/insights`, which groups
    /// work by project and cannot recover the path from the transcript.
    pub cwd: String,
    /// Alternating role-tagged messages: the *active branch* of the session
    /// tree (issue #65). Every existing caller keeps treating this as the
    /// whole conversation.
    pub transcript: Vec<Message>,
    /// Off-path nodes of the session tree — the branches `/fork` and `/clone`
    /// left behind ([`crate::branch`]). Empty for a linear session, in which
    /// case nothing extra is written and the file stays byte-identical to one
    /// written before branching existed.
    pub branches: Vec<crate::branch::OffNode>,
    /// Model-visible task list (issue #35), persisted next to the transcript so
    /// it survives compaction, `/resume`, and checkpoint rollback.
    pub tasks: crate::tasks::TaskList,
    /// Durable goal state (M7): the objective, iteration counter and status,
    /// persisted so `/resume` and compaction know what the session is for.
    /// `None` when no goal is set. The field is the durable fact; the kickoff
    /// message in the transcript is the record of what was shown.
    pub goal: Option<crate::goal::GoalState>,
    /// Rendering settings in effect at the last save (`ui.showThinking`,
    /// `ui.showToolCalls`). Recorded so a saved session says what its user
    /// was looking at; the transcript cannot. `None` when never recorded
    /// (files written before the field existed), in which case nothing is
    /// written and such a file re-saves byte-identically.
    pub render: Option<RenderState>,
    /// True when the transcript has unsaved changes.
    pub dirty: bool,
    /// The profile this session was written under, from the `profile` record.
    /// `None` for a plain plank session and for every file written before
    /// profiles existed.
    pub profile: Option<String>,
    /// Scripted turns rendered between the system prompt and
    /// [`transcript`](Self::transcript) ([`crate::prefix`]). Never written to
    /// disk and never compacted: the agent sets it from the run's prefix on
    /// every session it starts or loads, so a resumed session conditions on
    /// whatever prefix this run was given.
    pub prefix: Vec<Message>,
}

/// The rendering switches that decide what a user sees of a pass: whether the
/// model's thinking is shown and whether tool-call banners are. Carried on the
/// session file (`render` record) and the `/repro` header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderState {
    /// `ui.showThinking`.
    pub show_thinking: bool,
    /// `ui.showToolCalls`.
    pub show_tool_calls: bool,
}

impl RenderState {
    /// The switches currently in effect, from the active settings.
    #[must_use]
    pub fn active() -> Self {
        let ui = &crate::settings::active().ui;
        Self {
            show_thinking: ui.show_thinking,
            show_tool_calls: ui.show_tool_calls,
        }
    }

    /// The `render` record's body: the two flags in a fixed order, so the
    /// reader can be strict.
    fn record(self) -> String {
        format!(
            "showThinking={} showToolCalls={}",
            self.show_thinking, self.show_tool_calls
        )
    }

    /// Describes how `self` (the settings a session was saved with) differs
    /// from `now` (the settings in effect), as a human-readable list. `None`
    /// when they match. Used to warn after a resume has replayed history under
    /// the saved settings, so the user knows the window is not showing what a
    /// new pass would show.
    #[must_use]
    pub fn diff_note(self, now: Self) -> Option<String> {
        let mut parts = Vec::new();
        if self.show_thinking != now.show_thinking {
            parts.push(format!(
                "showThinking {} \u{2192} {}",
                self.show_thinking, now.show_thinking
            ));
        }
        if self.show_tool_calls != now.show_tool_calls {
            parts.push(format!(
                "showToolCalls {} \u{2192} {}",
                self.show_tool_calls, now.show_tool_calls
            ));
        }
        if parts.is_empty() {
            return None;
        }
        Some(format!(
            "[history above was replayed with the settings this session was saved with; they differ from the current ones: {}]",
            parts.join(", ")
        ))
    }

    /// Parses a `render` record body written by [`RenderState::record`].
    fn parse(body: &str) -> Option<Self> {
        let (think, tools) = body.trim().split_once(' ')?;
        let flag = |s: &str, key: &str| -> Option<bool> {
            match s.strip_prefix(key)?.strip_prefix('=')? {
                "true" => Some(true),
                "false" => Some(false),
                _ => None,
            }
        };
        Some(Self {
            show_thinking: flag(think, "showThinking")?,
            show_tool_calls: flag(tools, "showToolCalls")?,
        })
    }
}

impl Session {
    /// Creates an empty, unsaved session.
    #[must_use]
    pub fn new() -> Self {
        Self {
            id: String::new(),
            title: String::new(),
            created_at: 0,
            tag: String::new(),
            cwd: String::new(),
            transcript: Vec::new(),
            branches: Vec::new(),
            tasks: crate::tasks::TaskList::new(),
            goal: None,
            render: None,
            dirty: false,
            profile: None,
            prefix: Vec::new(),
        }
    }

    /// True once the session exists on disk — either saved at least once or
    /// loaded from a file. `created_at` is the marker: [`SessionStore::save`]
    /// stamps it and a load carries it in, while the id alone says nothing
    /// (it is minted at session start, before anything is written).
    #[must_use]
    pub fn is_persisted(&self) -> bool {
        self.created_at != 0
    }

    /// Appends a message and marks the session dirty.
    ///
    /// An unstamped message is stamped with the current second here: `push` is
    /// the one path every live turn takes, so stamping at the door keeps the
    /// timing data `/insights` needs without every call site knowing about it.
    /// Messages built by compaction or branch surgery keep whatever stamp they
    /// carry.
    pub fn push(&mut self, mut message: Message) {
        if message.at == 0 {
            message.at = unix_now();
        }
        self.transcript.push(message);
        self.dirty = true;
    }

    /// The session as a tree: the active branch plus the off-path nodes.
    #[must_use]
    pub fn tree(&self) -> crate::branch::BranchTree {
        crate::branch::BranchTree::from_parts(&self.transcript, &self.branches)
    }

    /// Replaces the transcript and off-path nodes from a tree, marking the
    /// session dirty. The active branch becomes the live transcript.
    pub fn set_tree(&mut self, tree: &crate::branch::BranchTree) {
        let (path, off) = tree.into_parts();
        self.transcript = path;
        self.branches = off;
        self.dirty = true;
    }

    /// Drops every off-path branch.
    ///
    /// Branch parents are transcript indices, so a wholesale transcript
    /// rewrite (compaction) invalidates them; the branches are dropped rather
    /// than left pointing at the wrong messages.
    pub fn clear_branches(&mut self) {
        self.branches.clear();
    }

    /// Total transcript size in bytes (listing shows this instead of tokens).
    #[must_use]
    pub fn transcript_bytes(&self) -> u64 {
        self.transcript.iter().map(|m| m.text.len() as u64).sum()
    }
}

impl Default for Session {
    fn default() -> Self {
        Self::new()
    }
}

/// Lightweight listing record for one saved session.
#[derive(Debug, Clone, Default)]
pub struct SessionEntry {
    /// Session id (memorable name, or a legacy 40-hex id).
    pub id: String,
    /// Session title (possibly clipped by the caller for display).
    pub title: String,
    /// Creation time in unix seconds.
    pub created_at: u64,
    /// Last save time in unix seconds.
    pub last_used: u64,
    /// Size of the session file in bytes.
    pub file_size: u64,
    /// User-assigned tag; empty when unset.
    pub tag: String,
    /// Clipped last user prompt; empty for pre-meta files.
    pub last_prompt: String,
    /// Project directory the session ran in; empty for pre-`/insights` files
    /// (the field predates the record). Used to scope `/resume` to the
    /// current project.
    pub cwd: String,
    /// Size of the engine KV payload sidecar in bytes; 0 when stripped or
    /// never saved (the C lists `payload_bytes == 0` as "stripped").
    pub payload_bytes: u64,
    /// Full path of the session file.
    pub path: PathBuf,
}

/// Identifies one persisted KV cache: its signature plus whatever scope the
/// signature alone cannot supply.
///
/// The project variant carries its own directory because two projects can hold
/// the same `fp2` only by coincidence of identical context — they must still
/// not share a file, and GC sweeps per project directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvKey {
    /// Tier 1: model + system prompt. `sysprompt-<fp>.kv_raw`, shared across projects.
    System { fp: String },
    /// Tier 2: project-stable context. `<project-key>/project-<fp>.kv_raw`.
    Project { dir: PathBuf, fp: String },
    /// A saved conversation's KV payload. `<id>.kv_raw`.
    ///
    /// Path and signature differ here: the file is named after the session id
    /// (stable across resaves), but it is only trusted when its stored
    /// signature equals `fp` — the [`payload_fingerprint`] over model, system
    /// prompt, and rendered transcript. Keying on the id alone would make a
    /// payload captured under a different model or system prompt a hit.
    Session { id: String, fp: String },
    /// One rung of a session's KV snapshot ladder. `<id>.rung-<n>.kv_raw`.
    ///
    /// Same trust rule as [`KvKey::Session`]: named by session id and slot so
    /// it can be found and replaced, but only used when its stored signature
    /// equals `fp`. A rung captured under a different model, system prompt, or
    /// transcript prefix reads back as a miss and is rebuilt.
    Rung {
        /// Session this rung belongs to.
        id: String,
        /// Slot number within the ladder.
        index: usize,
        /// Payload fingerprint the blob must carry to be trusted.
        fp: String,
    },
}

impl KvKey {
    /// The signature this key is stored under — the value a loaded file must
    /// carry for the load to be trusted.
    #[must_use]
    pub fn signature(&self) -> &str {
        match self {
            Self::System { fp }
            | Self::Project { fp, .. }
            | Self::Session { fp, .. }
            | Self::Rung { fp, .. } => fp,
        }
    }
}

/// Directory-backed store of saved sessions.
#[derive(Debug, Clone)]
pub struct SessionStore {
    dir: PathBuf,
}

impl SessionStore {
    /// Opens (creating if needed) a session store at `dir`.
    ///
    /// # Errors
    ///
    /// Returns an error if the directory cannot be created.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)
            .map_err(|_| SessionError::new(format!("failed to create {}", dir.display())))?;
        Ok(Self { dir })
    }

    /// Default cache directory: `$HOME/.plank/kvcache` (`.` if HOME unset).
    ///
    /// One directory for every model. The families are told apart by the
    /// transcript extension ([`family_ext`]) rather than by living in separate
    /// trees, so `/resume` and the GC both stay a single-directory scan.
    #[must_use]
    pub fn default_dir() -> PathBuf {
        let home = std::env::var_os("HOME")
            .filter(|h| !h.is_empty())
            .map_or_else(|| PathBuf::from("."), PathBuf::from);
        crate::home::plank_home_in(home).join("kvcache")
    }

    /// Directory this store persists sessions in.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Path a session with this id is (or would be) written to. Callers use it
    /// to ask whether a name is taken — `/rename` before it reassigns one.
    #[must_use]
    pub fn path_for_id(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}{}", current_ext()))
    }

    /// Path of the engine KV payload sidecar for a session id.
    #[must_use]
    pub fn payload_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}{PAYLOAD_EXT}"))
    }

    /// Path of one ladder rung's blob. Named by session id and slot so a
    /// refresh overwrites in place rather than accumulating files.
    #[must_use]
    pub fn rung_path(&self, id: &str, index: usize) -> PathBuf {
        self.dir.join(format!("{id}.rung-{index}.kv_raw"))
    }

    /// Deletes every ladder rung blob and sidecar for `id`, returning how many
    /// blobs were removed. Rungs are a live-session accelerator, not history:
    /// the saved payload is what a later `/resume` restores from.
    ///
    /// Enumerates the store directory rather than probing `0..LADDER_MAX_RUNGS`:
    /// [`crate::kvladder::KvLadder::push`] names slots from a MONOTONIC
    /// counter, so a session's fourth capture is `rung-3` and a long session's
    /// three live rungs all have indices past the ladder's width. A fixed-range
    /// probe found none of them and left gigabytes on disk.
    ///
    /// The prefix is `{id}.rung-`, which the session's own payload (`{id}.kv_raw`)
    /// cannot match, and the suffix pins the blob extension so a sibling session
    /// id that merely starts with `{id}` is excluded too (`{id}-two.rung-3.kv_raw`
    /// does not begin with `{id}.rung-`). Best-effort throughout: a failed
    /// delete must never fail an exit or a `/strip`.
    #[must_use]
    pub fn remove_rungs(&self, id: &str) -> usize {
        let prefix = format!("{id}.rung-");
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return 0;
        };
        entries
            .filter_map(std::result::Result::ok)
            .filter(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with(&prefix) && n.ends_with(crate::kvmeta::BLOB_EXT))
            })
            .filter(|e| {
                let path = e.path();
                let _ = fs::remove_file(crate::kvmeta::sidecar_path(&path));
                fs::remove_file(&path).is_ok()
            })
            .count()
    }

    /// Size in bytes of a session's KV payload sidecar; 0 when absent.
    #[must_use]
    pub fn payload_bytes(&self, id: &str) -> u64 {
        fs::metadata(self.payload_path(id)).map_or(0, |m| m.len())
    }

    /// Every KV blob in the cache, with its metadata.
    ///
    /// Scans the cache root and one level of per-project subdirectories for
    /// `*.kv_raw` bodies. A body with no readable sidecar yields
    /// [`crate::kvmeta::KvMeta::synthesized`] from its size and mtime, so an
    /// externally dropped or partially migrated file still shows in `/kvcache`
    /// and can still be deleted from there.
    #[must_use]
    pub fn kv_nodes(&self) -> Vec<crate::kvmeta::KvMeta> {
        self.kv_blob_nodes()
            .into_iter()
            .map(|(_, meta)| meta)
            .collect()
    }

    /// Every KV blob body in the cache paired with its metadata, in one walk.
    ///
    /// The single scan every caller shares, so index *i* of the returned vector
    /// always names path *i*. That pairing is the only sound way to identify a
    /// blob: a fingerprint does not identify a file. Two bodies may carry the
    /// same fingerprint (a root `sysprompt-X.kv_raw` beside a
    /// `<proj>/project-X.kv_raw`), and a [`KvKey::Session`] sidecar records the
    /// *payload* fingerprint, which never equals the `<id>` in its file name.
    /// Round-tripping a node through its fingerprint to find its path therefore
    /// either fails or, worse, finds a different body.
    #[must_use]
    pub fn kv_blob_nodes(&self) -> Vec<(PathBuf, crate::kvmeta::KvMeta)> {
        self.kv_blob_paths()
            .into_iter()
            .map(|(path, fp)| {
                let meta = Self::kv_node_at(&path, &fp);
                (path, meta)
            })
            .filter(|(_, meta)| blob_family(meta) == family())
            .collect()
    }

    /// The node for one blob body: its sidecar when readable, else one
    /// synthesized from the file name, size and mtime.
    fn kv_node_at(path: &Path, fp: &str) -> crate::kvmeta::KvMeta {
        crate::kvmeta::load(path).unwrap_or_else(|| {
            let md = fs::metadata(path).ok();
            let bytes = md.as_ref().map_or(0, std::fs::Metadata::len);
            let mtime = md
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_secs());
            let name = path
                .file_name()
                .and_then(std::ffi::OsStr::to_str)
                .unwrap_or_default();
            let role = if name.starts_with(SYSPROMPT_PREFIX) {
                crate::kvmeta::KvRole::System
            } else if name.starts_with(&format!("{PROJECT_STEM}-")) {
                crate::kvmeta::KvRole::Project
            } else if name.contains(".rung-") {
                // A rung is `{id}.rung-{N}.kv_raw`; the session payload
                // `{id}.kv_raw` never contains `.rung-`, so this cannot
                // misclassify a plain session body. A missing or stale
                // sidecar is exactly the crash-orphan case the rung
                // backstop TTL and first-to-evict ordering exist for
                // (see `RUNG_BACKSTOP_SECS`); falling through to
                // `Session` here would give an orphaned rung the 14-day
                // session TTL and sort it last under the byte budget
                // instead of first.
                crate::kvmeta::KvRole::Rung
            } else {
                crate::kvmeta::KvRole::Session
            };
            crate::kvmeta::KvMeta::synthesized(role, fp, bytes, mtime)
        })
    }

    /// Every KV blob body in the cache, as `(path, fingerprint)`.
    ///
    /// The scan behind [`kv_nodes`](Self::kv_nodes), kept separate because a
    /// sweep needs the path it must unlink alongside the fingerprint the plan
    /// names. Covers the cache root and one level of per-project
    /// subdirectories — never deeper.
    ///
    /// **Sorted by path.** `read_dir` yields filesystem-hash order, which made
    /// `/kvcache`'s row order and the phase-2 budget tie-break reproducible only
    /// by accident; sorting makes both deterministic. Callers still must not
    /// treat an index as a durable handle across two scans — a concurrent unlink
    /// shifts every later position, which is why a mutation carries the expected
    /// fingerprint and re-checks it.
    #[must_use]
    pub fn kv_blob_paths(&self) -> Vec<(PathBuf, String)> {
        fn scan(dir: &Path, out: &mut Vec<(PathBuf, String)>, recurse: bool) {
            let Ok(entries) = fs::read_dir(dir) else {
                return;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if entry.file_type().is_ok_and(|t| t.is_dir()) {
                    if recurse {
                        scan(&path, out, false);
                    }
                    continue;
                }
                let name = entry.file_name();
                let Some(name) = name.to_str() else { continue };
                let Some(stem) = name.strip_suffix(PAYLOAD_EXT) else {
                    continue;
                };
                let fp = stem
                    .strip_prefix(SYSPROMPT_PREFIX)
                    .or_else(|| stem.strip_prefix(&format!("{PROJECT_STEM}-")))
                    .unwrap_or(stem);
                out.push((path, fp.to_owned()));
            }
        }
        let mut out = Vec::new();
        scan(&self.dir, &mut out, true);
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    /// Project-scope subdirectory for Tier 2+ checkpoints: `<dir>/<project-key>/`
    /// (issue #60). Callers create it lazily before writing a project checkpoint.
    #[must_use]
    pub fn project_dir(&self, project: &Path) -> PathBuf {
        self.dir.join(project_key(project))
    }

    /// Path of the Tier 2 project-stable KV checkpoint for `project` at the
    /// chained fingerprint `fp2`: `<dir>/<project-key>/project-<fp2>.kv_raw`. Shared
    /// by all sessions of the project and read by every new session (issue #60).
    #[must_use]
    pub fn project_checkpoint_path(&self, project: &Path, fp2: &str) -> PathBuf {
        self.project_dir(project).join(project_checkpoint_name(fp2))
    }

    /// Deletes every blob [`crate::kvgc::plan_sweep`] condemns, returning the
    /// bytes reclaimed.
    ///
    /// Best-effort: a failed unlink is skipped and its bytes are not counted,
    /// and the next launch retries. Both the body and its sidecar go.
    ///
    /// Each verdict is re-checked against the disk immediately before the
    /// unlink, so a body a sibling process rewrote while this sweep was
    /// planning is left alone rather than deleted under a sidecar that has
    /// since been replaced.
    ///
    /// `active` is the set of fingerprints this launch is using, across *every*
    /// engine it holds: a provider main agent beside a `provider: local`
    /// sub-agent has two Tier 1 fingerprints, and passing only one of them is
    /// what used to delete the other's checkpoint on every launch.
    #[must_use]
    pub fn sweep(&self, active: &[&str], policy: &crate::kvgc::SweepPolicy, now: u64) -> u64 {
        let mut freed = self.sweep_orphan_temps(now);
        // One paired walk: node `i` is the metadata of path `i`, so a verdict
        // names exactly one file. Matching on fingerprints instead would delete
        // a kept body that merely shares a doomed one's fingerprint — a root
        // `sysprompt-X` and a `<proj>/project-X`, say.
        let scan = self.kv_blob_nodes();
        let nodes: Vec<crate::kvmeta::KvMeta> = scan.iter().map(|(_, m)| m.clone()).collect();
        let plan = crate::kvgc::plan_sweep(&nodes, active, policy, now);
        for i in plan.doomed {
            let Some((path, seen)) = scan.get(i) else {
                continue;
            };
            // A sibling process persisting a multi-hundred-megabyte body spans
            // the whole window between the scan above and this unlink, so the
            // file under an expired sidecar may already have been replaced by a
            // fresh one. Re-read the node and skip anything that moved: the
            // verdict was computed about bytes that are no longer there. The
            // fingerprint is part of that identity check too — a replacement
            // blob at the same path with an identical size, `last_used` and
            // `pinned` flag but a different fingerprint is a different body,
            // not the one the verdict was about.
            let fp = seen.fingerprint.as_str();
            let fresh = Self::kv_node_at(path, fp);
            if fresh.last_used != seen.last_used
                || fresh.bytes != seen.bytes
                || fresh.pinned != seen.pinned
                || fresh.fingerprint != seen.fingerprint
            {
                continue;
            }
            let size = fs::metadata(path).map_or(0, |m| m.len());
            if fs::remove_file(path).is_ok() {
                freed = freed.saturating_add(size);
                // The sidecar must go with the body, or the next scan reports a
                // phantom node.
                let _ = fs::remove_file(crate::kvmeta::sidecar_path(path));
            }
        }
        freed
    }

    /// Deletes `*.tmp.<pid>` staging files no live write can still be using,
    /// returning the bytes reclaimed.
    ///
    /// Every durable write in the cache stages into `<final>.tmp.<pid>` and
    /// renames. A crash (or a kill) between the two leaves the staging file
    /// behind, and nothing ever came back for it: the scans all filter these
    /// names out — deliberately, since a temp file is not a blob — so they were
    /// invisible to the sweep while still costing the disk a full session
    /// payload each, which runs to hundreds of megabytes.
    ///
    /// Two guards keep this from eating a *live* write. The current process's
    /// own staging files are never touched, and neither is anything younger
    /// than [`TEMP_ORPHAN_TTL`] — a sibling plank persisting a large blob holds
    /// its temp file open for seconds, and a pid is not enough to tell that
    /// sibling from a dead process whose pid has since been recycled. Age is
    /// the honest signal; a slow write simply survives to the next launch.
    fn sweep_orphan_temps(&self, now: u64) -> u64 {
        fn scan(dir: &Path, out: &mut Vec<PathBuf>, recurse: bool) {
            let Ok(entries) = fs::read_dir(dir) else {
                return;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if entry.file_type().is_ok_and(|t| t.is_dir()) {
                    if recurse {
                        scan(&path, out, false);
                    }
                    continue;
                }
                let name = entry.file_name();
                let Some(name) = name.to_str() else { continue };
                // `<something>.tmp.<digits>`, and only that shape: a user file
                // that merely contains ".tmp." is not ours to delete.
                let Some((_, pid)) = name.rsplit_once(".tmp.") else {
                    continue;
                };
                let Ok(pid) = pid.parse::<u32>() else {
                    continue;
                };
                if pid == std::process::id() {
                    continue;
                }
                out.push(path);
            }
        }
        let mut temps = Vec::new();
        scan(&self.dir, &mut temps, true);
        let mut freed = 0u64;
        for path in temps {
            let Ok(meta) = fs::metadata(&path) else {
                continue;
            };
            let age = meta
                .modified()
                .ok()
                .and_then(|m| m.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| now.saturating_sub(d.as_secs()));
            if age < TEMP_ORPHAN_TTL {
                continue;
            }
            let size = meta.len();
            if fs::remove_file(&path).is_ok() {
                freed = freed.saturating_add(size);
            }
        }
        freed
    }

    /// The system-prompt text the live family's last Tier 1 checkpoint was
    /// built from, or `None` when that family has written no sidecar yet
    /// (first run, a cleared cache, or a family whose note predates the
    /// per-family split). Used only to explain a Tier 1 miss — never to
    /// validate a cache.
    ///
    /// Reading only the live family's note is the point: see
    /// [`sysprompt_note_name`].
    #[must_use]
    pub fn system_prompt_note(&self) -> Option<String> {
        fs::read_to_string(self.dir.join(sysprompt_note_name(family()))).ok()
    }

    /// Records `system` as the prompt text behind the live family's current
    /// Tier 1 checkpoint.
    ///
    /// # Errors
    /// Returns the underlying [`io::Error`] when the write fails. Best-effort:
    /// losing the sidecar costs only the explanation on the next miss.
    pub fn store_system_prompt_note(&self, system: &str) -> io::Result<()> {
        fs::write(self.dir.join(sysprompt_note_name(family())), system)
    }

    /// Filesystem location backing a [`KvKey`].
    ///
    /// Public so a diagnostic can name the exact file it looked for: "no
    /// checkpoint" is only actionable if you can go and see whether it is
    /// there.
    #[must_use]
    pub fn kv_path(&self, key: &KvKey) -> PathBuf {
        match key {
            KvKey::System { fp } => self.dir.join(sysprompt_checkpoint_name(fp)),
            KvKey::Project { dir, fp } => self.project_checkpoint_path(dir, fp),
            KvKey::Session { id, .. } => self.payload_path(id),
            KvKey::Rung { id, index, .. } => self.rung_path(id, *index),
        }
    }

    /// Loads the cache stored under `key`, or `None` on any miss — absent,
    /// stale, corrupt, or written by an older format version.
    ///
    /// A hit bumps the sidecar's `hits` and `last_used`, which is what the TTL
    /// sweep and `/kvcache` read. That refresh is best-effort and strictly
    /// downstream of the load decision: the signature inside the body is still
    /// the only thing that decides whether these bytes may be used.
    #[must_use]
    pub fn kv_load(&self, key: &KvKey) -> Option<crate::kvcache::KVCache> {
        let path = self.kv_path(key);
        let cache = crate::kvcache::KVCache::from_file(&path, key.signature())?;
        count_hit(&path);
        Some(cache)
    }

    /// Has `engine` restore the cache stored under `key` straight from its
    /// file, so the bytes never pass through this process.
    ///
    /// The path-backed twin of [`kv_load`](Self::kv_load): the engine checks
    /// the blob's embedded signature against `key.signature()`, and only a
    /// restore (`Ok(true)`) counts as a hit in the sidecar. `Ok(false)` is a
    /// miss (absent, stale, corrupt) and means prefill instead.
    ///
    /// # Errors
    /// Returns the engine's [`EngineError`](crate::engine::EngineError) when
    /// the file was valid but the engine refused it, or could not read it.
    pub fn kv_load_engine(
        &self,
        engine: &mut dyn crate::engine::Engine,
        key: &KvKey,
    ) -> std::result::Result<bool, crate::engine::EngineError> {
        let path = self.kv_path(key);
        let restored = engine.kv_load_from(&path, key.signature())?;
        if restored {
            count_hit(&path);
        }
        Ok(restored)
    }

    /// Has `engine` write its KV under `key` itself, then records the same
    /// sidecar [`kv_store_labeled`](Self::kv_store_labeled) would.
    ///
    /// `Ok(false)` means the engine held no KV: nothing is written, and no
    /// sidecar either. On an engine error the existing sidecar is left alone,
    /// since the body it describes may still be the old, good one.
    ///
    /// # Errors
    /// Returns the engine's failure as an [`io::Error`] of kind
    /// [`io::ErrorKind::Other`], carrying its message.
    pub fn kv_save_engine(
        &self,
        engine: &mut dyn crate::engine::Engine,
        key: &KvKey,
        parent: Option<&str>,
        model: &str,
        label: &crate::kvmeta::KvLabel,
    ) -> io::Result<bool> {
        let path = self.kv_path(key);
        let wrote = engine
            .kv_save_to(&path, key.signature())
            .map_err(|e| io::Error::other(e.to_string()))?;
        if wrote {
            write_meta(&path, key, parent, model, label);
        }
        Ok(wrote)
    }

    /// Persists `cache` under `key` with no lineage or label recorded.
    ///
    /// Prefer [`kv_store_labeled`](Self::kv_store_labeled): a blob stored this
    /// way shows in `/kvcache` as an unattributed root. This form exists for
    /// callers that genuinely have nothing to say about the blob.
    ///
    /// # Errors
    /// Returns the underlying [`io::Error`] when the write fails. Callers treat
    /// a failure as best-effort: the live session is correct either way and
    /// only the next launch pays.
    pub fn kv_store(&self, key: &KvKey, cache: &crate::kvcache::KVCache) -> io::Result<()> {
        self.kv_store_labeled(key, cache, None, "", &crate::kvmeta::KvLabel::Unknown)
    }

    /// Persists `cache` under `key` and records its lineage and display label.
    ///
    /// `parent` is the fingerprint of the blob this one extends — `None` only
    /// for a Tier 1 system checkpoint. An existing sidecar's `created` and
    /// `pinned` survive a rewrite: re-persisting the same fingerprint is a
    /// refresh, not a new blob, and silently unpinning one would be a nasty
    /// surprise.
    ///
    /// # Errors
    /// Returns the underlying [`io::Error`] when the body write fails. A failed
    /// *sidecar* write is swallowed: metadata is advisory and must never turn a
    /// good store into an error.
    pub fn kv_store_labeled(
        &self,
        key: &KvKey,
        cache: &crate::kvcache::KVCache,
        parent: Option<&str>,
        model: &str,
        label: &crate::kvmeta::KvLabel,
    ) -> io::Result<()> {
        let path = self.kv_path(key);
        cache.persist(&path, key.signature())?;
        write_meta(&path, key, parent, model, label);
        Ok(())
    }

    /// Deletes every pre-`.kv_raw` KV body once, returning the bytes reclaimed.
    ///
    /// Returns `None` when the marker file shows migration already ran, so the
    /// caller knows to stay silent. The old format carried no lineage and no
    /// usage history, and synthesizing either would produce a `/kvcache` tree
    /// that looks authoritative while being invented — so the blobs go and the
    /// tiers rebuild on demand.
    ///
    /// **Transcripts are never touched.** Only `<id>.payload`,
    /// `sysprompt-*.kv`, the legacy bare `sysprompt.kv`, `<proj>/project-*.kv`,
    /// and the diagnostic prompt note are removed; every `<id>.kv` survives, so
    /// resuming a session works and pays a single re-prefill.
    ///
    /// Best-effort throughout: an unlink that fails is skipped and its bytes
    /// are not counted, and the marker is still written — a second sweep would
    /// find the same undeletable file.
    ///
    /// The returned tally means "cache bytes reclaimed": the diagnostic
    /// prompt note is deleted too, but its bytes are deliberately excluded
    /// from the count.
    #[must_use]
    pub fn migrate_legacy_blobs(&self) -> Option<u64> {
        let marker = self.dir.join(MIGRATION_MARKER);
        if marker.exists() {
            return None;
        }
        let mut reclaimed = 0u64;
        let legacy_sysprompt = format!("{SYSPROMPT_STEM}{LEGACY_FILE_EXT}");
        let mut sweep = |dir: &Path, stems: &[&str]| {
            let Ok(entries) = fs::read_dir(dir) else {
                return;
            };
            for entry in entries.flatten() {
                let name = entry.file_name();
                let Some(name) = name.to_str() else { continue };
                if !entry.file_type().is_ok_and(|t| t.is_file()) {
                    continue;
                }
                if is_sysprompt_note(name) {
                    // Deleted but deliberately not counted: it's a tiny
                    // diagnostic sidecar, not cache, and the tally means
                    // cache bytes reclaimed.
                    let _ = fs::remove_file(entry.path());
                    continue;
                }
                let doomed = name == legacy_sysprompt
                    || name.ends_with(LEGACY_PAYLOAD_EXT)
                    || (name.ends_with(LEGACY_FILE_EXT)
                        && stems.iter().any(|s| name.starts_with(s)));
                if !doomed {
                    continue;
                }
                let size = entry.metadata().map_or(0, |m| m.len());
                if fs::remove_file(entry.path()).is_ok() {
                    reclaimed = reclaimed.saturating_add(size);
                }
            }
        };
        sweep(&self.dir, &[SYSPROMPT_PREFIX]);
        // Project checkpoints live one level down, one directory per project.
        if let Ok(entries) = fs::read_dir(&self.dir) {
            for entry in entries.flatten() {
                if entry.file_type().is_ok_and(|t| t.is_dir()) {
                    sweep(&entry.path(), &[PROJECT_STEM]);
                }
            }
        }
        let _ = fs::write(&marker, b"2\n");
        Some(reclaimed)
    }

    /// Renames untagged `<id>.kv` transcripts to `<id>.ds4.kv`, once.
    ///
    /// Every transcript written before the families split was a `DeepSeek`
    /// one, so the tag is not a guess. Returns how many were renamed.
    ///
    /// Deliberately **not** recursive. Transcripts only ever live at the top
    /// level; the subdirectories are per-project checkpoint trees full of
    /// `project-<fp>.kv_raw` blobs, and walking them would be scanning
    /// hundreds of large-file directories at every launch to find nothing.
    /// A file already carrying a family tag is skipped, which is what makes
    /// this idempotent without a marker file — a second launch simply finds
    /// nothing left to rename.
    ///
    /// A rename that cannot happen (a name already taken, a permission
    /// problem) is left alone and not counted, so the transcript stays
    /// readable under its old name rather than disappearing.
    #[must_use]
    pub fn migrate_untagged_transcripts(&self) -> usize {
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return 0;
        };
        let mut renamed = 0;
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            let Some(stem) = name.strip_suffix(LEGACY_FILE_EXT) else {
                continue;
            };
            // `.ds4.kv`, `.qwn.kv` and `.ds41.kv` all end in `.kv`, so the tagged files
            // reach here too; their "stem" still carries the tag, and a stem
            // containing a dot is never a valid id.
            if !is_valid_id_prefix(stem) {
                continue;
            }
            let to = self.dir.join(format!("{stem}{DS4_FILE_EXT}"));
            if to.exists() {
                continue;
            }
            if fs::rename(entry.path(), &to).is_ok() {
                renamed += 1;
            }
        }
        renamed
    }

    /// Runs [`Self::migrate_legacy_blobs`] only when `dir` already exists,
    /// returning the bytes reclaimed (`Some(0)` or more) or `None`.
    ///
    /// `SessionStore::open` does a `create_dir_all`, which would create the
    /// cache directory as a side effect on a brand-new install — and a
    /// freshly created directory with no version marker is exactly what
    /// `upgrade::classify` reads as a major version change, so a first-ever
    /// launch would wrongly announce "cleared the image cache". Gating on
    /// the directory already existing keeps a fresh install a true no-op:
    /// nothing is created, nothing is opened, nothing is migrated.
    #[must_use]
    pub fn migrate_kvcache_if_present(dir: &Path) -> Option<u64> {
        if !dir.is_dir() {
            return None;
        }
        let store = Self::open(dir).ok()?;
        let renamed = store.migrate_untagged_transcripts();
        if renamed > 0 {
            eprintln!("kvcache: tagged {renamed} existing transcripts as .ds4.kv");
        }
        store.migrate_legacy_blobs()
    }

    /// Strips the engine KV payload from the session matching the hex
    /// prefix, preserving its transcript (`/strip`). Returns the full id and
    /// whether a payload sidecar actually existed; stripping an already
    /// stripped session succeeds, like the C's rewrite-with-zero-payload.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid, ambiguous, or unmatched prefix, or
    /// if the payload file cannot be removed.
    pub fn strip(&self, prefix: impl AsRef<str>) -> Result<(String, bool)> {
        let (id, _path) = self.find(prefix.as_ref())?;
        let payload = self.payload_path(&id);
        let had_payload = payload.exists();
        if had_payload {
            fs::remove_file(&payload)?;
            let _ = fs::remove_file(crate::kvmeta::sidecar_path(&payload));
        }
        let _ = self.remove_rungs(&id);
        Ok((id, had_payload))
    }

    /// Mints a fresh memorable `adjective-celebrity` session name (e.g.
    /// `deadly-einstein`), unused by any file in the store.
    ///
    /// On a collision the name is *reclaimed* when the session holding it has
    /// already outlived the session TTL — the GC was going to delete it on some
    /// later launch anyway, and taking the name now keeps the id memorable.
    /// Only when the occupant is still live does a short guid get appended,
    /// which is the ugly outcome the larger pools and this reclaim exist to
    /// make rare.
    ///
    /// Called when a session starts, so its name can be shown in the UI long
    /// before the transcript is written.
    #[must_use]
    pub fn mint_id(&self) -> String {
        let base = crate::names::session_slug();
        if !self.path_for_id(&base).exists() || self.reclaim_expired(&base) {
            return base;
        }
        let mut id = format!("{base}-{}", crate::names::guid8());
        while self.path_for_id(&id).exists() {
            id = format!("{base}-{}", crate::names::guid8());
        }
        id
    }

    /// Deletes the session holding `id` when it is past the session TTL,
    /// freeing the name. Returns whether the name is now free.
    ///
    /// Judged by the transcript's own mtime rather than by a sidecar, because
    /// the transcript is the thing being replaced and it is the one file that
    /// always exists. A file whose age cannot be read is treated as live: the
    /// cost of guessing wrong is a deleted conversation, and the cost of being
    /// cautious is a guid suffix.
    fn reclaim_expired(&self, id: &str) -> bool {
        let ttl = crate::kvgc::SweepPolicy::from_settings(&crate::settings::active().kvcache)
            .session_ttl_secs();
        // A zero TTL means "collect immediately", which must not turn minting
        // a name into deleting whatever session was most recently saved.
        if ttl == 0 {
            return false;
        }
        let path = self.path_for_id(id);
        let Some(age) = fs::metadata(&path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok())
        else {
            return false;
        };
        if age.as_secs() < ttl {
            return false;
        }
        // The blobs go with it, the same pairing `sweep` maintains: a payload
        // left behind would be keyed to a transcript that no longer exists.
        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(self.payload_path(id));
        let _ = fs::remove_file(crate::kvmeta::sidecar_path(&self.payload_path(id)));
        !path.exists()
    }

    /// Saves the session, assigning title, creation time, and id if missing.
    ///
    /// The file is written atomically (temp file + rename). On success the
    /// dirty flag clears and the stable 40-hex id is returned.
    ///
    /// # Errors
    ///
    /// Returns "nothing to save" for a transcript with no user turn, or an
    /// I/O error if the file cannot be written.
    #[allow(clippy::too_many_lines)]
    pub fn save(&self, session: &mut Session) -> Result<String> {
        if !session.transcript.iter().any(|m| m.role == Role::User) {
            return Err(SessionError::new("nothing to save"));
        }
        // C parity: "sessions containing images cannot be saved yet". The
        // transcript format carries no image identity, so a restored session
        // would serve a different image's tokens as a cache hit.
        if session.transcript.iter().any(|m| !m.images.is_empty()) {
            return Err(SessionError::new(
                "sessions containing images cannot be saved yet",
            ));
        }
        fs::create_dir_all(&self.dir)
            .map_err(|_| SessionError::new(format!("failed to create {}", self.dir.display())))?;

        if session.title.is_empty() {
            session.title = title_from_transcript(&session.transcript, 0);
        }
        let now = unix_now();
        if session.created_at == 0 {
            session.created_at = now;
        }
        // Normally the name was already minted at session start; a session
        // built without a store still gets one here, on its first save.
        // Re-saving an already-named session keeps its name (overwrite).
        if session.id.is_empty() {
            session.id = self.mint_id();
        }
        let id = session.id.clone();

        let mut body = Vec::new();
        let _ = writeln!(body, "{MAGIC}");
        let _ = writeln!(body, "created {}", session.created_at);
        let _ = writeln!(body, "used {now}");
        let _ = writeln!(body, "title {}", session.title.len());
        body.extend_from_slice(session.title.as_bytes());
        body.push(b'\n');
        for m in &session.transcript {
            let _ = writeln!(body, "msg {} {}{}", m.role.tag(), m.text.len(), stamp(m.at));
            body.extend_from_slice(m.text.as_bytes());
            body.push(b'\n');
        }
        // Session-tree records (issue #65): the active branch is already
        // written above as plain `msg` records, so only the off-path nodes
        // need describing. Omitted entirely for a linear session, keeping
        // pre-branching files byte-identical.
        let branches = crate::branch::canonicalize(&session.transcript, &session.branches);
        for n in &branches {
            let parent = n.parent.map_or_else(|| "-".to_owned(), |p| p.to_string());
            let _ = writeln!(
                body,
                "node {} {parent} {} {}{}",
                n.id,
                n.message.role.tag(),
                n.message.text.len(),
                stamp(n.message.at)
            );
            body.extend_from_slice(n.message.text.as_bytes());
            body.push(b'\n');
        }
        session.branches = branches;
        // Task list records (issue #35): omitted entirely when the list is
        // empty so pre-feature files stay byte-identical.
        if !session.tasks.is_empty() {
            let _ = writeln!(body, "tasks {}", session.tasks.next_id());
            for t in session.tasks.tasks() {
                let af = t.active_form.as_deref().unwrap_or("");
                let _ = writeln!(
                    body,
                    "task {} {} {} {}",
                    t.id,
                    t.status.as_str(),
                    t.subject.len(),
                    af.len()
                );
                body.extend_from_slice(t.subject.as_bytes());
                body.push(b'\n');
                body.extend_from_slice(af.as_bytes());
                body.push(b'\n');
            }
        }
        // Durable goal state (M7): omitted entirely when no goal is set, so
        // pre-goal files stay byte-identical.
        if let Some(g) = &session.goal {
            let _ = writeln!(
                body,
                "goal {} {} {} {}",
                g.objective.len(),
                g.max_iters,
                g.iter,
                g.status.tag()
            );
            body.extend_from_slice(g.objective.as_bytes());
            body.push(b'\n');
        }
        // Rendering switches at save time; omitted when never recorded so an
        // older file round-trips byte-identically. Written before `cwd`
        // because the listing reader expects `cwd` directly above `meta`.
        if let Some(render) = session.render {
            let record = render.record();
            let _ = writeln!(body, "render {}", record.len());
            body.extend_from_slice(record.as_bytes());
            body.push(b'\n');
        }
        // Which profile wrote this transcript (absent for a plain run, and in
        // every file written before profiles existed). Written before `cwd`,
        // not after, so `cwd` stays the record directly above `meta` —
        // `parse_cwd_before_meta`'s fast listing path depends on that.
        if let Some(profile) = &session.profile {
            let _ = writeln!(body, "profile {}", profile.len());
            body.extend_from_slice(profile.as_bytes());
            body.push(b'\n');
        }
        // Project directory (issue: `/insights`): omitted when unset so a
        // session saved by an older build round-trips byte-identically.
        if !session.cwd.is_empty() {
            let _ = writeln!(body, "cwd {}", session.cwd.len());
            body.extend_from_slice(session.cwd.as_bytes());
            body.push(b'\n');
        }
        let last_prompt = last_prompt_of(&session.transcript);
        let _ = writeln!(body, "meta {} {}", session.tag.len(), last_prompt.len());
        body.extend_from_slice(session.tag.as_bytes());
        body.push(b'\n');
        body.extend_from_slice(last_prompt.as_bytes());
        body.push(b'\n');

        let path = self.path_for_id(&id);
        let tmp = self
            .dir
            .join(format!("{id}{}.tmp.{}", current_ext(), std::process::id()));
        // Write, fsync, then rename: a rename over the old transcript is only
        // atomic on disk once the new bytes are durable, otherwise a crash can
        // leave the name pointing at an empty or half-written file.
        let written = fs::File::create(&tmp).and_then(|mut f| {
            f.write_all(&body)?;
            f.sync_all()
        });
        if let Err(e) = written.and_then(|()| fs::rename(&tmp, &path)) {
            let _ = fs::remove_file(&tmp);
            return Err(e.into());
        }
        session.id.clone_from(&id);
        session.dirty = false;
        Ok(id)
    }

    /// Re-derives every saved session's title from its transcript, rewriting
    /// only the ones whose stored title is now wrong.
    ///
    /// A one-shot repair for sessions titled before
    /// [`title_from_transcript`] learned to skip the injected session-start
    /// context — those all read `Agent instructions: …`, which names the
    /// project rather than the conversation.
    ///
    /// The title record is spliced in place rather than going through
    /// [`SessionStore::save`], which would stamp `used` with the current time
    /// and flatten every session's age to "just now" — the very field the
    /// picker sorts on.
    ///
    /// Returns each rewritten session as `(id, new title)`. Unreadable files
    /// are skipped, not reported: a repair pass is no place to start failing
    /// over a session that was already unloadable.
    ///
    /// # Errors
    ///
    /// Returns an error if the cache directory cannot be read.
    pub fn retitle_all(&self) -> Result<Vec<(String, String)>> {
        let mut changed = Vec::new();
        for (id, path) in self.session_files()? {
            let Ok(session) = read_session_file(&path) else {
                continue;
            };
            let title = title_from_transcript(&session.transcript, 0);
            let Ok(body) = fs::read(&path) else { continue };
            let Some(spliced) = replace_title_record(&body, &title) else {
                continue;
            };
            let tmp = self
                .dir
                .join(format!("{id}{}.tmp.{}", current_ext(), std::process::id()));
            fs::write(&tmp, &spliced)?;
            if let Err(e) = fs::rename(&tmp, &path) {
                let _ = fs::remove_file(&tmp);
                return Err(e.into());
            }
            changed.push((id, title));
        }
        Ok(changed)
    }

    /// Loads the session whose id matches the given hex prefix.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid or ambiguous prefix, no match, or a
    /// corrupt session file.
    pub fn load(&self, prefix: impl AsRef<str>) -> Result<Session> {
        let (id, path) = self.find(prefix.as_ref())?;
        let mut session = read_session_file(&path)?;
        // The filename is the identity; the memorable name (or a legacy sha)
        // is authoritative, with no separate content cross-check.
        session.id = id;
        Ok(session)
    }

    /// [`load`](Self::load), refusing a session that belongs to a different
    /// profile.
    ///
    /// The transcript was written against a different system prompt and a
    /// different tool set; continuing it under another identity would leave
    /// the model unaware of what it can do, in a way no error would surface.
    ///
    /// # Errors
    /// The same errors as [`load`](Self::load), plus a mismatch between the
    /// session's profile and `profile`.
    pub fn load_for_profile(
        &self,
        prefix: impl AsRef<str>,
        profile: Option<&str>,
    ) -> Result<Session> {
        let session = self.load(prefix)?;
        if session.profile.as_deref() != profile {
            let owner = session.profile.as_deref().unwrap_or("plank");
            let now = profile.unwrap_or("plank");
            return Err(SessionError::new(format!(
                "session belongs to profile {owner}; this run is {now}"
            )));
        }
        Ok(session)
    }

    /// Deletes the session matching the hex prefix, returning its full id.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid, ambiguous, or unmatched prefix, or
    /// if the file cannot be removed.
    pub fn delete(&self, prefix: impl AsRef<str>) -> Result<String> {
        let (id, path) = self.find(prefix.as_ref())?;
        fs::remove_file(&path)?;
        // The payload sidecar is a cache keyed to the transcript; it goes too,
        // and so does every ladder rung — hundreds of MB each, and keyed to a
        // transcript that no longer exists.
        let payload = self.payload_path(&id);
        let _ = fs::remove_file(&payload);
        let _ = fs::remove_file(crate::kvmeta::sidecar_path(&payload));
        let _ = self.remove_rungs(&id);
        Ok(id)
    }

    /// Deletes every saved session, transcript and KV payload alike, and
    /// returns how many went.
    ///
    /// Behind the `/resume` picker's two-press `Ctrl+W`. Deliberately not
    /// touching anything else under the cache root: the shared system-prompt
    /// and project checkpoints are not sessions, and rebuilding them would
    /// cost a full prefill on the next launch for no reason.
    ///
    /// A session that will not delete stops the pass rather than being
    /// skipped, so the count returned is never a lie about what is left.
    ///
    /// # Errors
    ///
    /// Returns an error if the cache directory cannot be read, or if any
    /// session file cannot be removed.
    pub fn delete_all(&self) -> Result<usize> {
        let mut gone = 0;
        for (id, path) in self.session_files()? {
            fs::remove_file(&path)?;
            let payload = self.payload_path(&id);
            let _ = fs::remove_file(&payload);
            let _ = fs::remove_file(crate::kvmeta::sidecar_path(&payload));
            let _ = self.remove_rungs(&id);
            gone += 1;
        }
        Ok(gone)
    }

    /// Renames a saved session, moving its transcript and KV payload sidecar.
    ///
    /// A session's identity *is* its filename ([`SessionStore::load`] takes
    /// `id` from the stem), so this is a pure file move with no in-file
    /// rewrite. The payload travels along: its embedded signature is over
    /// model, system prompt and rendered transcript — never the id — so it
    /// stays trustworthy under the new name.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid, ambiguous or unmatched `prefix`, for a
    /// `new_name` that [`validate_name`] rejects, for a name that already
    /// names a different saved session (renaming would destroy it), or if the
    /// move fails.
    pub fn rename(&self, prefix: &str, new_name: &str) -> Result<String> {
        // Ids are canonically lowercase: `session_files` lowercases every file
        // stem when deriving an id, so `find`/`list`/`load` only ever report
        // lowercase ids. Canonicalizing here means the same-name check, the
        // destination path, and the returned value all agree with what the
        // store will report on the very next lookup — otherwise a mixed-case
        // `new_name` would hand the caller an id the store never produces
        // again, and a case-only rename would false-collide with itself on
        // case-insensitive filesystems (e.g. macOS APFS).
        let name = validate_name(new_name)
            .map_err(SessionError::new)?
            .to_ascii_lowercase();
        let (old, path) = self.find(prefix)?;
        if name == old {
            return Ok(old);
        }
        let dest = self.path_for_id(&name);
        if dest.exists() {
            return Err(SessionError::new(format!(
                "a session named {name} is already saved"
            )));
        }
        fs::rename(&path, &dest)?;
        // Best-effort for the cache sidecars: a session with no saved payload is
        // ordinary, and a payload left behind is only a wasted blob the GC
        // sweeps, never a wrong answer — the signature check would reject it.
        let old_payload = self.payload_path(&old);
        let new_payload = self.payload_path(&name);
        let _ = fs::rename(&old_payload, &new_payload);
        let _ = fs::rename(
            crate::kvmeta::sidecar_path(&old_payload),
            crate::kvmeta::sidecar_path(&new_payload),
        );
        // Ladder rungs do not travel: they are process-scoped accelerators for
        // the *live* session (see `remove_rungs`), keyed on the old id by the
        // in-memory ladder that captured them. Under the new name nothing would
        // ever look them up again, so they would only sit on disk until the GC
        // found them. A live session renaming itself discards its ladder too
        // (`Agent::rename_session`), so no reader is left pointing at them.
        let _ = self.remove_rungs(&old);
        Ok(name)
    }

    /// Resolves a hex prefix to exactly one saved session id and path.
    ///
    /// # Errors
    ///
    /// Uses the C agent's wording: "invalid session SHA prefix",
    /// "no saved session matches ...", "session prefix ... is ambiguous".
    pub fn find(&self, prefix: &str) -> Result<(String, PathBuf)> {
        if !is_valid_id_prefix(prefix) {
            return Err(SessionError::new("invalid session name"));
        }
        let want = prefix.to_ascii_lowercase();
        let mut matched: Option<(String, PathBuf)> = None;
        for (id, path) in self.session_files()? {
            if !id.starts_with(&want) {
                continue;
            }
            if matched.is_some() {
                return Err(SessionError::new(format!(
                    "session prefix {prefix} is ambiguous"
                )));
            }
            matched = Some((id, path));
        }
        matched.ok_or_else(|| SessionError::new(format!("no saved session matches {prefix}")))
    }

    /// Lists saved sessions, most recently used first.
    ///
    /// Ties break on ascending id, matching the C agent. Unreadable files
    /// are listed with the title "(unreadable session)".
    ///
    /// # Errors
    ///
    /// Returns an error if the cache directory cannot be read.
    pub fn list(&self) -> Result<Vec<SessionEntry>> {
        let mut entries = Vec::new();
        for (id, path) in self.session_files()? {
            let file_size = fs::metadata(&path).map_or(0, |m| m.len());
            let payload_bytes = self.payload_bytes(&id);
            // Listing metadata comes from bounded head + tail reads; the
            // transcript itself is never parsed here.
            let entry = match read_head_meta(&path) {
                Some((created_at, last_used, title)) => {
                    let (tag, last_prompt, cwd) = read_meta_tail(&path).unwrap_or_default();
                    SessionEntry {
                        id,
                        title,
                        created_at,
                        last_used,
                        file_size,
                        tag,
                        last_prompt,
                        cwd,
                        payload_bytes,
                        path,
                    }
                }
                None => SessionEntry {
                    id,
                    title: "(unreadable session)".to_owned(),
                    created_at: 0,
                    last_used: 0,
                    file_size,
                    tag: String::new(),
                    last_prompt: String::new(),
                    cwd: String::new(),
                    payload_bytes,
                    path,
                },
            };
            entries.push(entry);
        }
        entries.sort_by(|a, b| {
            let ta = if a.last_used != 0 {
                a.last_used
            } else {
                a.created_at
            };
            let tb = if b.last_used != 0 {
                b.last_used
            } else {
                b.created_at
            };
            tb.cmp(&ta).then_with(|| a.id.cmp(&b.id))
        });
        Ok(entries)
    }

    /// Session ids (sorted by recent use) whose id starts with `prefix`.
    ///
    /// Backs tab completion for `/switch`; an empty prefix matches all.
    ///
    /// # Errors
    ///
    /// Returns an error if the cache directory cannot be read.
    pub fn complete(&self, prefix: &str) -> Result<Vec<String>> {
        if !prefix.is_empty() && !is_valid_id_prefix(prefix) {
            return Ok(Vec::new());
        }
        let want = prefix.to_ascii_lowercase();
        Ok(self
            .list()?
            .into_iter()
            .filter(|e| e.id.starts_with(&want))
            .map(|e| e.id)
            .collect())
    }

    /// Enumerates `<name>.kv` session files: memorable `adjective-celebrity`
    /// names, plus legacy `<40-hex>.kv` ids. Temp files (`*.kv.tmp.*`, which
    /// don't end in `.kv`) are skipped.
    fn session_files(&self) -> Result<Vec<(String, PathBuf)>> {
        let mut out = Vec::new();
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            let Some(stem) = name.strip_suffix(current_ext()) else {
                continue;
            };
            // The `sysprompt` guard is belt-and-braces against a legacy file:
            // no checkpoint ends in `.kv` any more (bodies are `.kv_raw`), and
            // `migrate_legacy_blobs` unlinks the old ones on first launch, so
            // this can only fire on a blob that survived the migration.
            if stem.starts_with(SYSPROMPT_STEM) || !is_valid_id_prefix(stem) {
                continue;
            }
            out.push((stem.to_ascii_lowercase(), entry.path()));
        }
        Ok(out)
    }
}

/// The family a blob was captured under.
///
/// The two families share one cache directory, so the sweep would otherwise
/// see the other family's blobs as inactive — none of their fingerprints are
/// in this launch's `active` set — and evict them under the shared byte
/// budget. Every model's checkpoints would then be destroyed by the next
/// launch of the other, which is the whole cost the tag exists to avoid.
///
/// Judged from the model name the sidecar recorded at capture time. An empty
/// or unreadable model reads as `Ds4`, matching the `.kv` to `.ds4.kv`
/// migration: anything written before the split was a `DeepSeek` blob.
fn blob_family(meta: &crate::kvmeta::KvMeta) -> crate::gguf::ModelFamily {
    crate::gguf::ModelFamily::from(trace_stream::syntax::ToolSyntax::for_model_name(
        &meta.model,
    ))
}

/// How long a `*.tmp.<pid>` staging file must sit untouched before
/// [`SessionStore::sweep`] treats it as crash debris rather than an in-flight
/// write. An hour is far past the slowest real persist (a multi-hundred-megabyte
/// KV blob) and far short of leaving the debris around for a second launch.
const TEMP_ORPHAN_TTL: u64 = 3600;

/// File-stem prefix of the system-prompt KV checkpoints, which share the
/// cache dir with session files but are not sessions. Names the legacy bare
/// `sysprompt.kv` that [`SessionStore::migrate_legacy_blobs`] removes.
const SYSPROMPT_STEM: &str = "sysprompt";

/// File-name prefix of a content-keyed system-prompt checkpoint,
/// `sysprompt-<fp1>.kv_raw`.
const SYSPROMPT_PREFIX: &str = "sysprompt-";

/// Shared prefix of the sidecars holding the system-prompt text behind the
/// most recent Tier 1 checkpoint, one per model family.
///
/// Deliberately *not* keyed by `fp1` — a changed prompt yields a different
/// key, so the point of these files is to be findable after the fingerprint
/// has already moved. The name ends in `.prompt`, not `.kv_raw`, so
/// [`SessionStore::sweep`] never sees one as a blob.
const SYSPROMPT_NOTE_PREFIX: &str = "sysprompt-last";

/// Suffix of a system-prompt note, after the family tag.
const SYSPROMPT_NOTE_SUFFIX: &str = ".prompt";

/// The pre-family note name, written by builds before the note was split per
/// family. Swept like the tagged ones and never read: it cannot be attributed
/// to a family, which is the whole reason the split exists.
const LEGACY_SYSPROMPT_NOTE_NAME: &str = "sysprompt-last.prompt";

/// Whether `name` is a system-prompt note sidecar of any family, including the
/// untagged legacy one.
fn is_sysprompt_note(name: &str) -> bool {
    name == LEGACY_SYSPROMPT_NOTE_NAME
        || (name.starts_with(SYSPROMPT_NOTE_PREFIX) && name.ends_with(SYSPROMPT_NOTE_SUFFIX))
}

/// Note filename for one model family: `sysprompt-last.<family>.prompt`.
///
/// The families share one cache directory, so an untagged note is whichever
/// family launched last. Diffing a `DeepSeek` prompt against a note left by a
/// Qwen run explains a Tier 1 miss with a Qwen-to-DSML diff that has nothing
/// to do with why the checkpoint missed — a confidently wrong diagnosis
/// exactly when families are being alternated.
fn sysprompt_note_name(family: crate::gguf::ModelFamily) -> String {
    let tag = family_ext(family).trim_end_matches(LEGACY_FILE_EXT);
    format!("{SYSPROMPT_NOTE_PREFIX}{tag}{SYSPROMPT_NOTE_SUFFIX}")
}

/// File-stem prefix of the Tier 2 project-stable KV checkpoints (issue #60):
/// `project-<fp2>.kv_raw`, living under the per-project subdirectory.
const PROJECT_STEM: &str = "project";

/// Project-scope subdirectory name under `kvcache/`: 12 hex of `sha1(project
/// path)`. Tier 2+ checkpoints live under here so they are *project-scoped*,
/// while Tier 1 (`sysprompt-*.kv_raw`) stays model-global at the cache root and is
/// shared across every project (issue #60).
#[must_use]
pub fn project_key(project_dir: &Path) -> String {
    let hash = sha1_hex(project_dir.to_string_lossy().as_bytes());
    hash[..12].to_string()
}

/// Chains a child tier's fingerprint onto its parent's: `sha1(parent ‖ NUL ‖
/// material)`.
///
/// This generalizes the system-prompt checkpoint key (`model ‖ NUL ‖ system`,
/// [`crate::ds4engine`]) to an N-tier volatility hierarchy: each tier embeds its
/// parent's fingerprint, so validation walks the chain top-down and the first
/// mismatch at tier N rebuilds N and everything below it while tiers `1..N`
/// stay reusable verbatim. Pure and order-deterministic (issue #60).
///
/// Example chain: `fp1 = sha(model ‖ system)` (Tier 1),
/// `fp2 = tier_fingerprint(fp1, stable-context-hash ‖ local-tool-defs)` (Tier 2),
/// `fp4 = tier_fingerprint(fp2, transcript)` (Tier 4). Tier 3 is prefill-only
/// and never keyed.
#[must_use]
pub fn tier_fingerprint(parent_fp: &str, material: &[u8]) -> String {
    let mut data = parent_fp.as_bytes().to_vec();
    data.push(0);
    data.extend_from_slice(material);
    sha1_hex(&data)
}

/// File name of a Tier 2 project-stable checkpoint keyed by its chained
/// fingerprint `fp2`: `project-<fp2>.kv_raw`. One file per (project, AGENTS.md
/// revision); shared by every session of the project (issue #60).
#[must_use]
pub fn project_checkpoint_name(fp2: &str) -> String {
    format!("{PROJECT_STEM}-{fp2}{PAYLOAD_EXT}")
}

/// Records the sidecar for a KV body just written at `path` under `key`.
///
/// An existing sidecar's `created`, `hits` and `pinned` survive: rewriting
/// the same fingerprint is a refresh, not a new blob. Best-effort: metadata
/// is advisory, so a failed sidecar write is swallowed.
fn write_meta(
    path: &Path,
    key: &KvKey,
    parent: Option<&str>,
    model: &str,
    label: &crate::kvmeta::KvLabel,
) {
    let now = crate::kvmeta::now_secs();
    let prior = crate::kvmeta::load(path);
    let meta = crate::kvmeta::KvMeta {
        version: crate::kvmeta::META_VERSION,
        role: kv_role(key),
        fingerprint: key.signature().to_owned(),
        parent: parent.map(ToOwned::to_owned),
        model: model.to_owned(),
        created: prior.as_ref().map_or(now, |p| p.created),
        last_used: now,
        hits: prior.as_ref().map_or(0, |p| p.hits),
        bytes: fs::metadata(path).map_or(0, |m| m.len()),
        pinned: prior.as_ref().is_some_and(|p| p.pinned),
        label: label.clone(),
    };
    let _ = crate::kvmeta::store(path, &meta);
}

/// Bumps the sidecar's `hits` and `last_used` after a successful load.
///
/// Best-effort and strictly downstream of the load decision: a missing or
/// unreadable sidecar is left as it is.
fn count_hit(path: &Path) {
    if let Some(mut meta) = crate::kvmeta::load(path) {
        meta.hits = meta.hits.saturating_add(1);
        meta.last_used = crate::kvmeta::now_secs();
        let _ = crate::kvmeta::store(path, &meta);
    }
}

/// The metadata role a [`KvKey`] variant corresponds to.
#[must_use]
pub fn kv_role(key: &KvKey) -> crate::kvmeta::KvRole {
    match key {
        KvKey::System { .. } => crate::kvmeta::KvRole::System,
        KvKey::Project { .. } => crate::kvmeta::KvRole::Project,
        KvKey::Session { .. } => crate::kvmeta::KvRole::Session,
        KvKey::Rung { .. } => crate::kvmeta::KvRole::Rung,
    }
}

/// File name of the Tier 1 system-prompt checkpoint keyed by its fingerprint
/// `fp1`: `sysprompt-<fp1>.kv_raw`. Model-global, at the cache root.
#[must_use]
pub fn sysprompt_checkpoint_name(fp1: &str) -> String {
    format!("{SYSPROMPT_PREFIX}{fp1}{PAYLOAD_EXT}")
}

/// Whether `s` is a valid session id (or lookup prefix): non-empty, at most 80
/// chars, ASCII alphanumeric or `-`. Covers both memorable names and legacy
/// 40-hex ids.
#[must_use]
pub fn is_valid_id_prefix(s: &str) -> bool {
    !s.is_empty() && s.len() <= 80 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

/// Display handle for a session id: the full memorable `adjective-celebrity`
/// name, or the first 8 chars of a legacy 40-hex id (which resume still
/// accepts as a prefix).
#[must_use]
pub fn display_id(id: &str) -> &str {
    if id.len() == 40 && id.bytes().all(|b| b.is_ascii_hexdigit()) {
        &id[..8]
    } else {
        id
    }
}

/// Longest session name accepted from a user. Names are filenames (plus the
/// `.kv`/`.kv_raw`/`.json` suffixes), and a name this long is already far past
/// being readable in a listing.
pub const NAME_MAX: usize = 64;

/// Validates a user-supplied session name, returning it trimmed.
///
/// A name becomes a filename in the store, so it is held to exactly the
/// grammar [`is_valid_id_prefix`] lists by: ASCII letters, digits and `-`,
/// within [`NAME_MAX`] bytes, and not starting with the reserved `sysprompt`
/// stem that [`SessionStore::session_files`] skips. Anything looser would let
/// a rename succeed and then hide the session from every listing. Everything
/// else — path separators above all — is rejected rather than sanitized, so
/// the name the user sees is exactly the name they typed.
///
/// # Errors
///
/// Returns a message suitable for showing the user.
pub fn validate_name(name: &str) -> std::result::Result<&str, String> {
    let name = name.trim();
    if name.is_empty() {
        return Err("a session name cannot be empty".to_owned());
    }
    if name.len() > NAME_MAX {
        return Err(format!(
            "a session name cannot exceed {NAME_MAX} characters"
        ));
    }
    if let Some(bad) = name
        .chars()
        .find(|c| !(c.is_ascii_alphanumeric() || *c == '-'))
    {
        return Err(format!(
            "'{bad}' is not allowed in a session name (use letters, digits or '-')"
        ));
    }
    if name.to_ascii_lowercase().starts_with(SYSPROMPT_STEM) {
        return Err(format!(
            "a session name cannot start with '{SYSPROMPT_STEM}' (reserved for cache files)"
        ));
    }
    debug_assert!(is_valid_id_prefix(name));
    Ok(name)
}

/// The largest char boundary of `s` that is `<= i` (clamped to `s.len()`).
#[must_use]
pub(crate) fn floor_char_boundary(s: &str, i: usize) -> usize {
    let mut i = i.min(s.len());
    while !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// The smallest char boundary of `s` that is `>= i` (clamped to `s.len()`).
#[must_use]
pub(crate) fn ceil_char_boundary(s: &str, i: usize) -> usize {
    let mut i = i.min(s.len());
    while !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

/// Renders the session list the way the C agent prints `/sessions`.
///
/// Each entry shows the 8-char id, title, then an indented age/size line;
/// a trailing help line explains `/switch` and `/del`. `now` is unix
/// seconds; `color` enables the C agent's ANSI styling.
#[must_use]
pub fn render_session_list(entries: &[SessionEntry], now: u64, color: bool) -> String {
    if entries.is_empty() {
        return "no saved sessions\n".to_owned();
    }
    let (sha_on, title_on, help_on, dim, reset) = if color {
        (
            "\x1b[1;96m",
            "\x1b[1;97m",
            "\x1b[97m",
            "\x1b[90m",
            "\x1b[0m",
        )
    } else {
        ("", "", "", "", "")
    };
    let mut out = String::new();
    for e in entries {
        let when = if e.last_used != 0 {
            e.last_used
        } else {
            e.created_at
        };
        let age = format_age(when, now);
        let short = display_id(&e.id);
        let tag = if e.tag.is_empty() {
            String::new()
        } else {
            format!(" {dim}[{}{reset}{dim}]{reset}", e.tag)
        };
        let _ = writeln!(
            out,
            "{sha_on}{short}{reset} {dim}>{reset} {title_on}{}{reset}{tag}",
            e.title
        );
        if !e.last_prompt.is_empty() {
            let _ = writeln!(out, "         {dim}> last: {}{reset}", e.last_prompt);
        }
        // Payload presence mirrors the C listing: a zero-byte payload reads
        // as ", stripped"; otherwise the sidecar's size is shown.
        let payload = if e.payload_bytes == 0 {
            ", stripped".to_owned()
        } else {
            format!(", KV {:.2} MB", to_mb(e.payload_bytes))
        };
        let _ = writeln!(
            out,
            "         {dim}> {age}, {:.2} MB{payload}{reset}\n",
            to_mb(e.file_size)
        );
    }
    let _ = writeln!(
        out,
        "{help_on}Use /switch <id> to select a session, /del <id> to remove, /strip <id> to strip KV cache.{reset}"
    );
    out
}

#[allow(clippy::cast_precision_loss)]
pub(crate) fn to_mb(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

/// Formats an age like the C agent: "42s ago", "3m ago", "5h ago", "2d ago".
#[must_use]
pub fn format_age(when: u64, now: u64) -> String {
    let age = if when != 0 && now > when {
        now - when
    } else {
        0
    };
    if age < 60 {
        format!("{age}s ago")
    } else if age < 3600 {
        format!("{}m ago", age / 60)
    } else if age < 86400 {
        format!("{}h ago", age / 3600)
    } else {
        format!("{}d ago", age / 86400)
    }
}

/// Derives a session title from the first user message of a transcript.
///
/// Whitespace is collapsed, the result is clipped to `max_bytes` with a
/// `...` suffix (0 means unlimited), and the placeholders
/// "(no user prompt)" / "(empty user prompt)" match the C agent.
///
/// The session-start context blocks are stored as user turns but were typed by
/// nobody, so they are skipped: titling every session after the injected
/// agent-instructions block names the project, not the conversation, and made
/// the `/resume` picker a wall of identical rows. Only when the transcript is
/// nothing *but* scaffolding does the first block stand in, since a title of
/// "(no user prompt)" would say even less.
#[must_use]
pub fn title_from_transcript(transcript: &[Message], max_bytes: usize) -> String {
    let mut users = transcript.iter().filter(|m| m.role == Role::User);
    let Some(first) = users
        .clone()
        .find(|m| !crate::context::is_session_context(&m.text))
        .or_else(|| users.next())
    else {
        return "(no user prompt)".to_owned();
    };
    title_from_span(&first.text, max_bytes, "(empty user prompt)")
}

/// Normalizes arbitrary prompt text into a single-line title.
fn title_from_span(text: &str, max_bytes: usize, empty_title: &str) -> String {
    let limited = max_bytes != 0;
    let max_bytes = if limited { max_bytes.max(4) } else { 0 };
    let mut out = String::new();
    let mut pending_space = false;
    let mut truncated = false;
    for ch in text.trim().chars() {
        if ch.is_whitespace() {
            pending_space = !out.is_empty();
            continue;
        }
        if pending_space && (!limited || out.len() + 4 < max_bytes) {
            out.push(' ');
            pending_space = false;
        }
        if limited && out.len() + 4 > max_bytes {
            truncated = true;
            break;
        }
        out.push(ch);
    }
    if truncated {
        out.push_str("...");
    }
    if out.is_empty() {
        empty_title.to_owned()
    } else {
        out
    }
}

/// Clips an already-normalized title to a display budget with `...`.
#[must_use]
pub fn title_clip(title: &str, max_bytes: usize) -> String {
    if max_bytes == 0 || title.len() <= max_bytes {
        return title.to_owned();
    }
    let budget = max_bytes.max(4) - 3;
    let mut cut = budget.min(title.len());
    while cut > 0 && !title.is_char_boundary(cut) {
        cut -= 1;
    }
    format!("{}...", &title[..cut])
}

/// Computes the stable session id: SHA-1 of `title || created_at` (LE u64).
#[must_use]
pub fn session_identity_sha(title: &str, created_at: u64) -> String {
    let mut bytes = Vec::with_capacity(title.len() + 8);
    bytes.extend_from_slice(title.as_bytes());
    bytes.extend_from_slice(&created_at.to_le_bytes());
    sha1_hex(&bytes)
}

/// Fingerprint tying an engine KV payload to the exact model, system prompt,
/// and rendered transcript it was snapshotted from.
///
/// This is the repo's KV discipline rule applied to per-session payloads:
/// a payload is only a cache of prefilling `transcript_render`, so any
/// difference in model, system prompt, or transcript text (including a
/// resave after more turns) makes it stale, and a stale payload is rebuilt
/// by prefill, never trusted. NUL separators keep the fields unambiguous.
///
/// `think` and `trusted_len` are here for the reason the text fields cannot
/// cover: both change the *tokens* the prompt prefills to while leaving every
/// byte of `system` and `transcript_render` identical. Every non-default
/// `think` puts something ahead of the system prompt, and *what* it puts there
/// depends on the model family as well as the mode: on `DeepSeek` V4 both
/// `Max` and `Low` prepend a prose reasoning-effort preamble, while on V4.1 the
/// preamble is suppressed in favour of the C's numeric `Reasoning Effort: N`
/// line, which every level including `Low` and `Max` maps onto. `trusted_len`
/// decides how much
/// of the prompt is tokenized as rendered chat (native `｜DSML｜` versus
/// spelled-out BPE pieces). Without them a payload written before either
/// changed — including one written by a build with a different tokenization
/// split — passes the staleness gate and is restored over a KV it does not
/// match. That is the one failure mode this fingerprint exists to prevent.
#[must_use]
pub fn payload_fingerprint(
    model: &str,
    system: &str,
    transcript_render: &str,
    think: crate::engine::ThinkMode,
    trusted_len: usize,
) -> String {
    let mut data = Vec::with_capacity(model.len() + system.len() + transcript_render.len() + 4);
    data.extend_from_slice(model.as_bytes());
    data.push(0);
    data.extend_from_slice(think.name().as_bytes());
    data.push(0);
    data.extend_from_slice(trusted_len.to_string().as_bytes());
    data.push(0);
    data.extend_from_slice(system.as_bytes());
    data.push(0);
    data.extend_from_slice(transcript_render.as_bytes());
    sha1_hex(&data)
}

/// Selects the transcript index at which recent-history replay should begin,
/// showing the last `user_turns` human turns. Returns `(start, tool_only)`
/// where `tool_only` means no human turn was found and the window falls back to
/// raw user (tool-result) messages. `None` when there is nothing to replay.
#[must_use]
pub fn history_window(transcript: &[Message], user_turns: usize) -> Option<(usize, bool)> {
    if user_turns == 0 {
        return None;
    }
    let user_turns = user_turns.min(HISTORY_MAX_TURNS);

    // Session-start context is not a turn anybody took, so it neither counts
    // as a human turn nor anchors the window — otherwise a short session's
    // whole replay is the git status and the agent instructions.
    let human_idx: Vec<usize> = transcript
        .iter()
        .enumerate()
        .filter(|(_, m)| m.role == Role::User && !m.is_tool_user() && !m.is_session_context())
        .map(|(i, _)| i)
        .collect();
    let all_user_idx: Vec<usize> = transcript
        .iter()
        .enumerate()
        .filter(|(_, m)| m.role == Role::User && !m.is_session_context())
        .map(|(i, _)| i)
        .collect();

    if let Some(&i) = human_idx
        .len()
        .checked_sub(user_turns)
        .and_then(|k| human_idx.get(k))
        .or(human_idx.first())
    {
        Some((i, false))
    } else if let Some(&i) = all_user_idx
        .len()
        .checked_sub(user_turns)
        .and_then(|k| all_user_idx.get(k))
        .or(all_user_idx.first())
    {
        // Include the assistant turn that produced the leading tool result,
        // so replay shows the call and not just its output.
        let mut start = i;
        if let Some(j) = i.checked_sub(1)
            && transcript[j].role == Role::Assistant
        {
            start = j;
        }
        Some((start, true))
    } else {
        None
    }
}

/// Renders replayed history for a transcript like the C agent's `/history`.
///
/// Shows the last `user_turns` human turns (clamped to
/// [`HISTORY_MAX_TURNS`]) with `User:` / `Assistant:` / `Tool result:`
/// headers, per-section tail truncation, and the `--- session history ---`
/// framing. Tool-result pseudo-user turns are skipped when counting human
/// turns; a transcript tail of only tool turns falls back to recent
/// tool/assistant events. `color` enables the C agent's ANSI styling.
#[must_use]
pub fn render_history(transcript: &[Message], user_turns: usize, color: bool) -> String {
    if user_turns == 0 {
        return String::new();
    }

    let Some((start, tool_only)) = history_window(transcript, user_turns) else {
        return "\n(no user history)\n".to_owned();
    };

    let mut out = String::new();
    if color {
        out.push_str("\n\x1b[90m");
    } else {
        out.push('\n');
    }
    if tool_only {
        out.push_str("--- session history: recent tool/assistant events ---\n");
    } else {
        let _ = writeln!(
            out,
            "--- session history: last {user_turns} user turn{} ---",
            if user_turns == 1 { "" } else { "s" }
        );
    }
    if color {
        out.push_str("\x1b[0m");
    }

    for m in &transcript[start..] {
        // Never replayed: see `history_window`.
        if m.is_session_context() {
            continue;
        }
        let text = m.text.trim();
        match m.role {
            Role::User if m.is_tool_user() => {
                if color {
                    out.push_str("\x1b[90mTool result:\n");
                } else {
                    out.push_str("Tool result:\n");
                }
                push_limited(
                    &mut out,
                    m.tool_result_payload(),
                    HISTORY_TOOL_MAX_LINES,
                    HISTORY_TOOL_MAX_BYTES,
                );
                if color {
                    out.push_str("\x1b[0m");
                }
            }
            Role::User => {
                if color {
                    out.push_str("\x1b[1;32mUser:\x1b[0m\n");
                } else {
                    out.push_str("User:\n");
                }
                push_limited(
                    &mut out,
                    text,
                    HISTORY_USER_MAX_LINES,
                    HISTORY_USER_MAX_BYTES,
                );
            }
            Role::Assistant => {
                if text.is_empty() {
                    continue;
                }
                if color {
                    out.push_str("\x1b[1;37mAssistant:\x1b[0m\n");
                } else {
                    out.push_str("Assistant:\n");
                }
                push_limited(
                    &mut out,
                    text,
                    HISTORY_ASSISTANT_MAX_LINES,
                    HISTORY_ASSISTANT_MAX_BYTES,
                );
            }
        }
    }

    if color {
        out.push_str("\x1b[90m--- end history ---\x1b[0m\n");
    } else {
        out.push_str("--- end history ---\n");
    }
    out
}

/// Appends `text` to `out`, keeping only a bounded tail like the C agent.
fn push_limited(out: &mut String, text: &str, max_lines: usize, max_bytes: usize) {
    let (tail, truncated) = tail_start(text, max_lines, max_bytes);
    if truncated {
        out.push_str("\n... earlier history truncated; showing tail ...\n");
    }
    out.push_str(tail);
    if !tail.is_empty() && !tail.ends_with('\n') {
        out.push('\n');
    }
}

/// Finds the start of the last `max_lines` lines / `max_bytes` bytes.
fn tail_start(text: &str, max_lines: usize, max_bytes: usize) -> (&str, bool) {
    if text.is_empty() {
        return (text, false);
    }
    let bytes = text.as_bytes();
    let mut truncated = false;
    let mut start = 0usize;
    if max_bytes != 0 && bytes.len() > max_bytes {
        start = bytes.len() - max_bytes;
        truncated = true;
    }
    if max_lines > 0 {
        let mut scan = bytes.len();
        if scan > 0 && bytes[scan - 1] == b'\n' {
            scan -= 1;
        }
        let mut lines = 0usize;
        let mut line_start = 0usize;
        while scan > 0 {
            scan -= 1;
            if bytes[scan] == b'\n' {
                lines += 1;
                if lines == max_lines {
                    line_start = scan + 1;
                    break;
                }
            }
        }
        if line_start > 0 {
            truncated = true;
        }
        if line_start > start {
            start = line_start;
        }
    }
    while start < bytes.len() && !text.is_char_boundary(start) {
        start += 1;
    }
    (&text[start..], truncated)
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Reads (created, last-used, title) with a bounded head read; `None` when
/// the header is malformed. Titles longer than the read window are clipped —
/// acceptable for listings, which clip for display anyway.
fn read_head_meta(path: &Path) -> Option<(u64, u64, String)> {
    const HEAD_BYTES: usize = 8 * 1024;
    let mut buf = vec![0u8; HEAD_BYTES];
    let mut f = fs::File::open(path).ok()?;
    let mut n = 0;
    while n < buf.len() {
        match f.read(&mut buf[n..]) {
            Ok(0) => break,
            Ok(read) => n += read,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => return None,
        }
    }
    let buf = &buf[..n];
    let mut lines = buf.split(|&b| b == b'\n');
    if lines.next().map(String::from_utf8_lossy).as_deref() != Some(MAGIC) {
        return None;
    }
    let field = |lines: &mut std::slice::Split<'_, u8, _>, prefix: &str| -> Option<u64> {
        let line = String::from_utf8_lossy(lines.next()?).into_owned();
        line.strip_prefix(prefix)?.trim().parse().ok()
    };
    let created = field(&mut lines, "created ")?;
    let used = field(&mut lines, "used ")?;
    let title_len = usize::try_from(field(&mut lines, "title ")?).ok()?;
    // Offset of the title body: the four header lines plus their newlines.
    let offset = buf
        .split_inclusive(|&b| b == b'\n')
        .take(4)
        .map(<[u8]>::len)
        .sum::<usize>();
    let end = offset.checked_add(title_len)?.min(buf.len());
    let title = String::from_utf8_lossy(buf.get(offset..end)?).into_owned();
    Some((created, used, title))
}

/// Rewrites a session file's `title` record, leaving every other byte — the
/// `created`/`used` stamps above it and the whole transcript below — alone.
///
/// Returns `None` when the header is not the four lines this format promises,
/// or when the title is already the one asked for: the caller writes nothing in
/// either case, so an unparseable file is left exactly as it was found.
fn replace_title_record(body: &[u8], title: &str) -> Option<Vec<u8>> {
    let mut lines = body.split(|&b| b == b'\n');
    if lines.next().map(String::from_utf8_lossy).as_deref() != Some(MAGIC) {
        return None;
    }
    lines.next()?; // created
    lines.next()?; // used
    let len: usize = String::from_utf8_lossy(lines.next()?)
        .strip_prefix("title ")?
        .trim()
        .parse()
        .ok()?;
    // The four header lines, newlines included, are the offset of the title
    // body; the record ends `len` bytes later, before its own newline.
    let start: usize = body
        .split_inclusive(|&b| b == b'\n')
        .take(4)
        .map(<[u8]>::len)
        .sum();
    let end = start.checked_add(len)?;
    if end >= body.len() || body[end] != b'\n' {
        return None;
    }
    if &body[start..end] == title.as_bytes() {
        return None;
    }
    let head_end = start - (len_line(len).len() + 1);
    let mut out = Vec::with_capacity(body.len() + title.len());
    out.extend_from_slice(&body[..head_end]);
    out.extend_from_slice(len_line(title.len()).as_bytes());
    out.push(b'\n');
    out.extend_from_slice(title.as_bytes());
    out.extend_from_slice(&body[end..]);
    Some(out)
}

/// The `title <len>` header line for a title of `len` bytes.
fn len_line(len: usize) -> String {
    format!("title {len}")
}

/// Renders the optional trailing timestamp of a `msg`/`node` header: a
/// space-prefixed second, or nothing at all for the unstamped messages that
/// every pre-timestamp session file is made of.
fn stamp(at: u64) -> String {
    if at == 0 {
        String::new()
    } else {
        format!(" {at}")
    }
}

fn corrupt() -> SessionError {
    SessionError::new("invalid session file")
}

/// Reads a length-prefixed record body of `len` bytes plus its terminating
/// newline, advancing `pos`.
fn take_body(data: &[u8], pos: &mut usize, len: usize) -> Result<String> {
    // `len` came out of the file: a corrupt header can declare anything up to
    // `usize::MAX`, so every step is checked rather than trusted to fit.
    let end = pos.checked_add(len).ok_or_else(corrupt)?;
    let body = data.get(*pos..end).ok_or_else(corrupt)?;
    if data.get(end) != Some(&b'\n') {
        return Err(corrupt());
    }
    let s = String::from_utf8(body.to_vec()).map_err(|_| corrupt())?;
    *pos = end + 1;
    Ok(s)
}

/// Parses one `node <id> <parent|-> <role> <len>` record (the off-path nodes
/// of the session tree, issue #65) and its body.
fn parse_node_record(
    header_rest: &str,
    data: &[u8],
    pos: &mut usize,
) -> Result<crate::branch::OffNode> {
    let mut it = header_rest.split(' ');
    let id: usize = it.next().and_then(|v| v.parse().ok()).ok_or_else(corrupt)?;
    let parent = match it.next().ok_or_else(corrupt)? {
        "-" => None,
        v => Some(v.parse::<usize>().map_err(|_| corrupt())?),
    };
    let role = match it.next().ok_or_else(corrupt)? {
        "user" => Role::User,
        "assistant" => Role::Assistant,
        _ => return Err(corrupt()),
    };
    let len: usize = it.next().and_then(|v| v.parse().ok()).ok_or_else(corrupt)?;
    // Optional trailing timestamp; absent in every pre-`/insights` file.
    let at: u64 = it.next().and_then(|v| v.parse().ok()).unwrap_or(0);
    let text = take_body(data, pos, len)?;
    Ok(crate::branch::OffNode {
        id,
        parent,
        message: Message {
            role,
            text,
            at,
            images: Vec::new(),
        },
    })
}

/// Parses the on-disk session format documented in the module docs.
// A line-oriented parser; the length is not complexity.
#[allow(clippy::too_many_lines)]
fn read_session_file(path: &Path) -> Result<Session> {
    let data = fs::read(path)?;
    let mut pos = 0usize;

    let line = |data: &[u8], pos: &mut usize| -> Option<String> {
        let rest = &data[*pos..];
        let nl = rest.iter().position(|&b| b == b'\n')?;
        let s = String::from_utf8_lossy(&rest[..nl]).into_owned();
        *pos += nl + 1;
        Some(s)
    };

    if line(&data, &mut pos).ok_or_else(corrupt)? != MAGIC {
        return Err(corrupt());
    }
    let created_at: u64 = line(&data, &mut pos)
        .and_then(|l| l.strip_prefix("created ").map(str::to_owned))
        .and_then(|v| v.parse().ok())
        .ok_or_else(corrupt)?;
    let _used = line(&data, &mut pos)
        .filter(|l| l.starts_with("used "))
        .ok_or_else(corrupt)?;
    let title_len: usize = line(&data, &mut pos)
        .and_then(|l| l.strip_prefix("title ").map(str::to_owned))
        .and_then(|v| v.parse().ok())
        .ok_or_else(corrupt)?;
    let take = take_body;
    let title = take(&data, &mut pos, title_len)?;

    let mut transcript = Vec::new();
    let mut tag = String::new();
    let mut cwd = String::new();
    let mut tasks: Vec<crate::tasks::Task> = Vec::new();
    let mut tasks_next_id: u32 = 0;
    let mut branches: Vec<crate::branch::OffNode> = Vec::new();
    let mut goal: Option<crate::goal::GoalState> = None;
    let mut render: Option<RenderState> = None;
    let mut profile: Option<String> = None;
    while pos < data.len() {
        let header = line(&data, &mut pos).ok_or_else(corrupt)?;
        // Session-tree off-path nodes (issue #65); absent in linear sessions
        // and in every file written before branching existed.
        if let Some(rest) = header.strip_prefix("node ") {
            branches.push(parse_node_record(rest, &data, &mut pos)?);
            continue;
        }
        // Task list records (issue #35): a `tasks <next_id>` marker followed by
        // one `task <id> <status> <subject-len> <active-form-len>` record per
        // task. Files written before the feature simply lack them.
        if let Some(rest) = header.strip_prefix("tasks ") {
            tasks_next_id = rest.trim().parse().map_err(|_| corrupt())?;
            continue;
        }
        if let Some(rest) = header.strip_prefix("task ") {
            let mut it = rest.split(' ');
            let id: u32 = it.next().and_then(|v| v.parse().ok()).ok_or_else(corrupt)?;
            let status = it.next().ok_or_else(corrupt)?;
            let status = crate::tasks::TaskStatus::parse(status).ok_or_else(corrupt)?;
            let subj_len: usize = it.next().and_then(|v| v.parse().ok()).ok_or_else(corrupt)?;
            let af_len: usize = it.next().and_then(|v| v.parse().ok()).ok_or_else(corrupt)?;
            let subject = take(&data, &mut pos, subj_len)?;
            let active = take(&data, &mut pos, af_len)?;
            tasks.push(crate::tasks::Task {
                id,
                subject,
                status,
                active_form: if active.is_empty() {
                    None
                } else {
                    Some(active)
                },
            });
            continue;
        }
        // The profile the session was written under; absent in plain sessions
        // and in every pre-profile file.
        if let Some(rest) = header.strip_prefix("profile ") {
            let len: usize = rest.trim().parse().map_err(|_| corrupt())?;
            profile = Some(take(&data, &mut pos, len)?);
            continue;
        }
        // Project directory the session ran in; absent in pre-`/insights`
        // files and whenever the agent had no path to record.
        if let Some(rest) = header.strip_prefix("cwd ") {
            let len: usize = rest.trim().parse().map_err(|_| corrupt())?;
            cwd = take(&data, &mut pos, len)?;
            continue;
        }
        // Rendering switches at save time; absent in older files.
        if let Some(rest) = header.strip_prefix("render ") {
            let len: usize = rest.trim().parse().map_err(|_| corrupt())?;
            let body = take(&data, &mut pos, len)?;
            render = Some(RenderState::parse(&body).ok_or_else(corrupt)?);
            continue;
        }
        // Durable goal state (M7); absent in pre-goal files.
        if let Some(rest) = header.strip_prefix("goal ") {
            let mut it = rest.split(' ');
            let obj_len: usize = it.next().and_then(|v| v.parse().ok()).ok_or_else(corrupt)?;
            let max_iters: usize = it.next().and_then(|v| v.parse().ok()).ok_or_else(corrupt)?;
            let iter: usize = it.next().and_then(|v| v.parse().ok()).ok_or_else(corrupt)?;
            let status = it.next().ok_or_else(corrupt)?;
            let status = crate::goal::GoalStatus::parse(status).ok_or_else(corrupt)?;
            let objective = take(&data, &mut pos, obj_len)?;
            goal = Some(crate::goal::GoalState {
                objective,
                max_iters,
                iter,
                status,
            });
            continue;
        }
        // Trailing metadata record: tag + clipped last prompt (derived, so
        // only the tag is carried into the session).
        if let Some(rest) = header.strip_prefix("meta ") {
            let (tag_len, last_len) = rest.split_once(' ').ok_or_else(corrupt)?;
            let tag_len: usize = tag_len.parse().map_err(|_| corrupt())?;
            let last_len: usize = last_len.parse().map_err(|_| corrupt())?;
            tag = take(&data, &mut pos, tag_len)?;
            let _last = take(&data, &mut pos, last_len)?;
            continue;
        }
        let rest = header.strip_prefix("msg ").ok_or_else(corrupt)?;
        let mut it = rest.split(' ');
        let role = match it.next().ok_or_else(corrupt)? {
            "user" => Role::User,
            "assistant" => Role::Assistant,
            _ => return Err(corrupt()),
        };
        let len: usize = it.next().and_then(|v| v.parse().ok()).ok_or_else(corrupt)?;
        // Optional trailing timestamp; absent in every pre-`/insights` file.
        let at: u64 = it.next().and_then(|v| v.parse().ok()).unwrap_or(0);
        let text = take(&data, &mut pos, len)?;
        transcript.push(Message {
            role,
            text,
            at,
            images: Vec::new(),
        });
    }

    // Off-path nodes are a cache of structure, never trusted blindly: any
    // node whose parent did not survive is dropped with its descendants.
    let branches = crate::branch::canonicalize(&transcript, &branches);
    Ok(Session {
        id: String::new(),
        title,
        created_at,
        tag,
        cwd,
        transcript,
        branches,
        tasks: crate::tasks::TaskList::from_parts(tasks, tasks_next_id),
        goal,
        render,
        dirty: false,
        profile,
        prefix: Vec::new(),
    })
}

/// Clipped, single-line form of the newest real (non-tool-result) user
/// prompt, for the listing metadata trailer.
fn last_prompt_of(transcript: &[Message]) -> String {
    let text = transcript
        .iter()
        .rev()
        .find(|m| m.role == Role::User && !m.is_tool_user() && !m.is_session_context())
        .map(|m| m.text.as_str())
        .unwrap_or_default();
    let first_line = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
    title_clip(first_line.trim(), 120)
}

/// Reads the trailing `meta` record with a bounded tail read; `None` for
/// files predating the record (or when validation fails).
///
/// Returns `(tag, last_prompt, cwd)`: the `cwd` is extracted from the
/// `cwd <len>` record that sits immediately before `meta` when present, so
/// `/resume` can scope its listing to the current project without a second
/// tail read or a full parse.
///
/// Message bodies can contain `\nmeta ` lines, so candidates are scanned
/// from the end and accepted only when their declared lengths land exactly
/// on end-of-file.
fn read_meta_tail(path: &Path) -> Option<(String, String, String)> {
    const TAIL_BYTES: u64 = 8 * 1024;
    let mut f = fs::File::open(path).ok()?;
    let file_len = f.metadata().ok()?.len();
    let start = file_len.saturating_sub(TAIL_BYTES);
    let mut buf = Vec::new();
    {
        use std::io::Seek as _;
        f.seek(io::SeekFrom::Start(start)).ok()?;
        f.read_to_end(&mut buf).ok()?;
    }
    let mut search_end = buf.len();
    while let Some(at) = buf[..search_end].windows(5).rposition(|w| w == b"meta ") {
        // A candidate at buffer offset 0 is only a real line start when the
        // read began at the file start.
        let line_start = if at == 0 {
            start == 0
        } else {
            buf[at - 1] == b'\n'
        };
        if line_start && let Some((tag, last)) = parse_meta_at(&buf, at) {
            let cwd = parse_cwd_before_meta(&buf, at).unwrap_or_default();
            return Some((tag, last, cwd));
        }
        if at == 0 {
            break;
        }
        search_end = at;
    }
    None
}

/// Extracts the `cwd` record that sits immediately before the `meta` record at
/// `meta_at` in `buf`. Returns `None` when no `cwd` record is present — the
/// session predates the field or was saved without a project path.
///
/// The `cwd` record is the last record written before `meta`, so it is the two
/// lines directly above it: `cwd <len>` then the path body. The body is a
/// filesystem path (no newlines), and the declared length is checked against
/// the actual body length so a transcript body that happens to end with
/// `cwd <n>` cannot fool the reader.
fn parse_cwd_before_meta(buf: &[u8], meta_at: usize) -> Option<String> {
    if meta_at == 0 {
        return None;
    }
    let pre = std::str::from_utf8(buf.get(..meta_at)?).ok()?;
    // `pre` ends with the newline that precedes `meta`. Strip it, then split
    // off the last two lines: the cwd body and the `cwd <len>` header above it.
    let trimmed = pre.strip_suffix('\n')?;
    let (rest, body_line) = trimmed.rsplit_once('\n')?;
    let (_before, header_line) = rest.rsplit_once('\n').unwrap_or(("", rest));
    let len: usize = header_line.strip_prefix("cwd ")?.trim().parse().ok()?;
    (body_line.len() == len).then(|| body_line.to_owned())
}

/// Parses a `meta` record starting at `at`, requiring it to end exactly at
/// the end of `buf` (which is the end of the file).
fn parse_meta_at(buf: &[u8], at: usize) -> Option<(String, String)> {
    let rest = buf.get(at..)?;
    let nl = rest.iter().position(|&b| b == b'\n')?;
    let header = std::str::from_utf8(&rest[..nl]).ok()?;
    let (tag_len, last_len) = header.strip_prefix("meta ")?.split_once(' ')?;
    let (tag_len, last_len): (usize, usize) = (tag_len.parse().ok()?, last_len.parse().ok()?);
    let body = rest.get(nl + 1..)?;
    // Both lengths are file-supplied; the sum is checked so a corrupt record
    // cannot overflow into a bogus match or an out-of-range index.
    let last_start = tag_len.checked_add(1)?;
    let last_end = last_start.checked_add(last_len)?;
    if body.len() != last_end.checked_add(1)? {
        return None;
    }
    if *body.get(tag_len)? != b'\n' || *body.get(last_end)? != b'\n' {
        return None;
    }
    let tag = std::str::from_utf8(body.get(..tag_len)?).ok()?.to_string();
    let last = std::str::from_utf8(body.get(last_start..last_end)?)
        .ok()?
        .to_string();
    Some((tag, last))
}

/// Renders the `/resume` picker: the most recent sessions, numbered, each led by
/// its name, then its title, tag, age and last prompt. `entries` must already be
/// sorted most recent first (as [`SessionStore::list`] returns them).
///
/// The name leads because it is what the user types to pick the session (and,
/// since it is minted at session start, what they were watching on the prompt
/// rule all along); the number is a shorthand for the rows on screen right now.
#[must_use]
pub fn render_resume_list(entries: &[SessionEntry], now: u64, color: bool, limit: usize) -> String {
    if entries.is_empty() {
        return "no saved sessions to resume\n".to_owned();
    }
    let (num_on, name_on, title_on, help_on, dim, reset) = if color {
        (
            "\x1b[1;96m",
            "\x1b[1;96m",
            "\x1b[1;97m",
            "\x1b[97m",
            "\x1b[90m",
            "\x1b[0m",
        )
    } else {
        ("", "", "", "", "", "")
    };
    let mut out = String::new();
    for (i, e) in entries.iter().take(limit).enumerate() {
        let when = if e.last_used != 0 {
            e.last_used
        } else {
            e.created_at
        };
        let tag = if e.tag.is_empty() {
            String::new()
        } else {
            format!(" {dim}[{}]{reset}", e.tag)
        };
        let _ = writeln!(
            out,
            "{num_on}{:>2}.{reset} {name_on}{}{reset}{tag} {dim}({}){reset}",
            i + 1,
            display_id(&e.id),
            format_age(when, now)
        );
        let _ = writeln!(out, "     {title_on}{}{reset}", e.title);
        if !e.last_prompt.is_empty() {
            let _ = writeln!(out, "     {dim}last: {}{reset}", e.last_prompt);
        }
    }
    let _ = writeln!(
        out,
        "{help_on}Use /resume <name> (or a number from this list) to continue a session.{reset}"
    );
    out
}

/// Hex-encoded SHA-1 of `data` (std-only implementation).
#[must_use]
#[allow(clippy::many_single_char_names)]
pub fn sha1_hex(data: &[u8]) -> String {
    let mut h: [u32; 5] = [
        0x6745_2301,
        0xEFCD_AB89,
        0x98BA_DCFE,
        0x1032_5476,
        0xC3D2_E1F0,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    // `as_chunks` rather than `chunks_exact`: the compiler knows the chunk is
    // exactly 64 (or 4) bytes, so indexing inside needs no bounds check and
    // `from_be_bytes` takes the array directly. Rust 1.98's
    // `chunks_exact_to_as_chunks` lint asks for this.
    let (blocks, _) = msg.as_chunks::<64>();
    for block in blocks {
        let mut w = [0u32; 80];
        let (words, _) = block.as_chunks::<4>();
        for (i, word) in words.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h[0], h[1], h[2], h[3], h[4]);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | (!b & d), 0x5A82_7999),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let tmp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = tmp;
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
    }

    let mut out = String::with_capacity(40);
    for word in h {
        let _ = write!(out, "{word:08x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checked through the pure tag mapping rather than `set_family`, which
    /// flips a process-wide static every parallel session test reads its
    /// transcript extension from.
    #[test]
    fn gemma_transcripts_have_their_own_extension() {
        use crate::gguf::ModelFamily;
        assert_eq!(family_ext(ModelFamily::Gemma), ".gemma.kv");
        assert_eq!(
            family_from_tag(family_tag(ModelFamily::Gemma)),
            ModelFamily::Gemma
        );
        for f in [ModelFamily::Ds4, ModelFamily::Qwen, ModelFamily::Ds41] {
            assert_ne!(family_tag(f), family_tag(ModelFamily::Gemma));
            assert_ne!(family_ext(f), family_ext(ModelFamily::Gemma));
        }
    }

    /// Flint is tag 4: tags 0 to 3 are already persisted for the other
    /// families and must keep their meaning.
    #[test]
    fn flint_transcripts_have_their_own_extension() {
        use crate::gguf::ModelFamily;
        assert_eq!(family_ext(ModelFamily::Flint), ".flint.kv");
        assert_eq!(family_tag(ModelFamily::Flint), 4);
        assert_eq!(
            family_from_tag(family_tag(ModelFamily::Flint)),
            ModelFamily::Flint
        );
        for f in [
            ModelFamily::Ds4,
            ModelFamily::Qwen,
            ModelFamily::Ds41,
            ModelFamily::Gemma,
        ] {
            assert_ne!(family_tag(f), family_tag(ModelFamily::Flint));
            assert_ne!(family_ext(f), family_ext(ModelFamily::Flint));
        }
    }

    /// Inkling is tag 5: tags 0 to 4 are already persisted for the other
    /// families and must keep their meaning.
    #[test]
    fn inkling_transcripts_have_their_own_extension_and_tag() {
        use crate::gguf::ModelFamily;
        assert_eq!(family_ext(ModelFamily::Inkling), ".inkling.kv");
        assert_eq!(family_tag(ModelFamily::Inkling), 5);
        assert_eq!(
            family_from_tag(family_tag(ModelFamily::Inkling)),
            ModelFamily::Inkling
        );
        for f in [
            ModelFamily::Ds4,
            ModelFamily::Qwen,
            ModelFamily::Ds41,
            ModelFamily::Gemma,
            ModelFamily::Flint,
        ] {
            assert_ne!(family_tag(f), family_tag(ModelFamily::Inkling));
            assert_ne!(family_ext(f), family_ext(ModelFamily::Inkling));
        }
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("plank-session-test-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    /// A fresh on-disk store for one test, tagged by a counter so parallel
    /// tests never collide. Returns the directory alongside the store so
    /// callers can inspect files directly if needed.
    fn temp_store() -> (PathBuf, SessionStore) {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = temp_dir(&format!("profile-{n}"));
        let store = SessionStore::open(&dir).unwrap();
        (dir, store)
    }

    /// The repair pass for sessions titled before the context blocks were
    /// skipped. What it must *not* touch is the point: `used` drives the
    /// picker's recency order, so a pass that re-stamped it would shuffle
    /// every session to the top of the list.
    #[test]
    fn retitle_all_fixes_scaffolding_titles_without_disturbing_the_rest() {
        let dir = temp_dir("retitle");
        let store = SessionStore::open(&dir).unwrap();
        let mut s = Session::new();
        s.push(Message::user("Agent instructions:\n\nread CLAUDE.md"));
        s.push(Message::user("fix the failing test"));
        s.push(Message::assistant("done"));
        s.tag = "wip".to_owned();
        let id = store.save(&mut s).unwrap();
        // Force the pre-fix title back onto the file, as an older build wrote it.
        let path = store.path_for_id(&id);
        let body = fs::read(&path).unwrap();
        fs::write(
            &path,
            replace_title_record(&body, "Agent instructions: read CLAUDE.md").unwrap(),
        )
        .unwrap();
        let before = store.list().unwrap().into_iter().next().unwrap();

        let changed = store.retitle_all().unwrap();
        assert_eq!(changed.len(), 1, "one session rewritten");
        assert_eq!(changed[0].1, "fix the failing test");

        let after = store.list().unwrap().into_iter().next().unwrap();
        assert_eq!(after.title, "fix the failing test");
        assert_eq!(after.created_at, before.created_at, "creation time kept");
        assert_eq!(after.last_used, before.last_used, "recency kept");
        assert_eq!(after.tag, "wip");
        assert_eq!(after.last_prompt, before.last_prompt);
        // The transcript itself round-trips, off-path records and all.
        let loaded = store.load(&id).unwrap();
        assert_eq!(loaded.transcript.len(), 3);
        assert_eq!(loaded.transcript[2].text, "done");

        // Second pass: nothing left to do, and nothing rewritten.
        assert_eq!(
            store.retitle_all().unwrap(),
            [] as [(std::string::String, std::string::String); 0]
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// Behind the picker's `Ctrl+W`. What it must leave alone is the point:
    /// the shared checkpoints are not sessions, and dropping them would cost a
    /// full prefill on the next launch for nothing.
    #[test]
    fn delete_all_takes_the_sessions_and_leaves_the_checkpoints() {
        let dir = temp_dir("wipe");
        let store = SessionStore::open(&dir).unwrap();
        for text in ["one", "two", "three"] {
            let mut s = Session::new();
            s.push(Message::user(text));
            let id = store.save(&mut s).unwrap();
            // A payload sidecar rides along with each and must go with it.
            fs::write(store.payload_path(&id), vec![0u8; 16]).unwrap();
        }
        fs::write(dir.join("sysprompt-a19f.kv_raw"), vec![0u8; 8]).unwrap();
        assert_eq!(store.list().unwrap().len(), 3);

        assert_eq!(store.delete_all().unwrap(), 3);
        assert!(store.list().unwrap().is_empty(), "every session gone");
        assert!(
            !dir.join("one.kv_raw").exists(),
            "payload sidecars went with them"
        );
        assert!(
            dir.join("sysprompt-a19f.kv_raw").exists(),
            "the shared system-prompt checkpoint survives"
        );
        // A second wipe on an empty store is a no-op, not an error.
        assert_eq!(store.delete_all().unwrap(), 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn kv_nodes_finds_blobs_in_the_root_and_in_project_dirs() {
        let dir = std::env::temp_dir().join(format!("plank-kvnodes-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = SessionStore::open(&dir).unwrap();
        let proj = dir.join("abc123def456");
        std::fs::create_dir_all(&proj).unwrap();
        std::fs::write(dir.join("sysprompt-a19f.kv_raw"), vec![0u8; 100]).unwrap();
        std::fs::write(proj.join("project-7c02.kv_raw"), vec![0u8; 50]).unwrap();
        std::fs::write(dir.join("cheeky-bell.kv_raw"), vec![0u8; 200]).unwrap();
        // Neither a transcript nor an in-flight temp file is a node.
        std::fs::write(dir.join("cheeky-bell.ds4.kv"), b"plank-session 1\n").unwrap();
        std::fs::write(dir.join("cheeky-bell.kv_raw.tmp.99"), b"x").unwrap();

        let mut nodes = store.kv_nodes();
        nodes.sort_by(|a, b| a.fingerprint.cmp(&b.fingerprint));
        let got: Vec<(&str, &str, u64)> = nodes
            .iter()
            .map(|m| (m.role.as_str(), m.fingerprint.as_str(), m.bytes))
            .collect();
        assert_eq!(
            got,
            vec![
                ("project", "7c02", 50),
                ("system", "a19f", 100),
                ("session", "cheeky-bell", 200),
            ],
            "one node per .kv_raw body, role and fingerprint inferred from the name"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_rung_with_no_sidecar_still_classifies_as_rung() {
        // The crash-orphan case: a process killed mid-session leaves a
        // `.rung-N.kv_raw` body with no sidecar (or a stale one from an
        // older `META_VERSION`). `kv_node_at` must still recognise it as
        // `KvRole::Rung` from its file name alone, so it gets the 1-day
        // rung backstop TTL and evicts before a session payload rather
        // than inheriting the 14-day session TTL and sorting last.
        let dir = temp_dir("rung-no-sidecar");
        let store = SessionStore::open(&dir).unwrap();
        std::fs::write(store.rung_path("zany-turing", 3), vec![0u8; 300]).unwrap();
        // No sidecar written for the rung: this is the exact scenario a
        // crash or a `META_VERSION` bump leaves behind.

        let nodes = store.kv_nodes();
        assert_eq!(nodes.len(), 1);
        assert_eq!(
            nodes[0].role,
            crate::kvmeta::KvRole::Rung,
            "a sidecar-less rung must classify as Rung, not fall through to Session"
        );

        // It must also win the TTL and eviction-order consequences that
        // follow from that role: rung TTL, not session TTL, and
        // evict_rank first, not last, under the byte budget.
        let policy = crate::kvgc::SweepPolicy {
            ttl_session_secs: 14 * 86_400,
            ttl_tier_secs: 14 * 86_400,
            ttl_rung_secs: 86_400,
            max_bytes: 300, // exactly the session payload's size: evicting the rung alone must satisfy it
        };
        let mut older_session = crate::kvmeta::KvMeta::synthesized(
            crate::kvmeta::KvRole::Session,
            "cheeky-bell",
            300,
            0,
        );
        older_session.last_used = 0;
        let mut rung_node = nodes[0].clone();
        rung_node.last_used = 1_000; // more recently touched than the session payload
        let plan = crate::kvgc::plan_sweep(&[older_session, rung_node], &[], &policy, 2_000);
        assert_eq!(
            plan.doomed,
            vec![1],
            "the rung must be evicted ahead of the older session payload, not after it"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The two families share one cache directory, so their notes must not
    /// share one filename: an untagged note is whichever family launched last,
    /// and diffing against it explains a DS4-family miss with a Qwen diff.
    #[test]
    fn the_system_prompt_note_is_named_per_family() {
        let ds4 = sysprompt_note_name(crate::gguf::ModelFamily::Ds4);
        let qwen = sysprompt_note_name(crate::gguf::ModelFamily::Qwen);
        assert_eq!(ds4, "sysprompt-last.ds4.prompt");
        assert_eq!(qwen, "sysprompt-last.qwn.prompt");
        assert_ne!(ds4, qwen, "one family's note must never shadow the other's");

        // Every spelling is swept, so switching families cannot leave the
        // other's note behind as cache the tally never accounts for — and the
        // untagged legacy name is swept too, since it can never be attributed.
        assert!(is_sysprompt_note(&ds4));
        assert!(is_sysprompt_note(&qwen));
        assert!(is_sysprompt_note(LEGACY_SYSPROMPT_NOTE_NAME));
        // A checkpoint blob is not a note: `.kv_raw` must keep reaching the
        // byte-budget tally rather than being deleted as a diagnostic.
        assert!(!is_sysprompt_note("sysprompt-a19f.kv_raw"));
        assert!(!is_sysprompt_note("cheeky-bell.ds4.kv"));
    }

    /// A note written under one family is invisible to the other, so the miss
    /// explanation either diffs against that family's own last prompt or says
    /// nothing at all. Saying nothing beats saying something false.
    #[test]
    fn a_note_from_one_family_is_not_read_by_the_other() {
        let dir = std::env::temp_dir().join(format!("plank-spnote-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = SessionStore::open(&dir).unwrap();
        std::fs::write(
            dir.join(sysprompt_note_name(crate::gguf::ModelFamily::Qwen)),
            "the qwen prompt",
        )
        .unwrap();
        // The live family is DeepSeek by default, so the Qwen note is not it.
        assert_eq!(family(), crate::gguf::ModelFamily::Ds4);
        assert_eq!(store.system_prompt_note(), None);

        store.store_system_prompt_note("the ds4 prompt").unwrap();
        assert_eq!(
            store.system_prompt_note().as_deref(),
            Some("the ds4 prompt")
        );
        assert_eq!(
            std::fs::read_to_string(dir.join(sysprompt_note_name(crate::gguf::ModelFamily::Qwen)))
                .unwrap(),
            "the qwen prompt",
            "writing one family's note must not clobber the other's"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn migration_wipes_old_blobs_and_keeps_every_transcript() {
        let dir = std::env::temp_dir().join(format!("plank-migrate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = SessionStore::open(&dir).unwrap();
        let proj = dir.join("abc123def456");
        std::fs::create_dir_all(&proj).unwrap();

        // The four old blob species, the note, and one transcript.
        std::fs::write(dir.join("sysprompt-a19f.kv"), vec![0u8; 100]).unwrap();
        std::fs::write(dir.join("sysprompt.kv"), vec![0u8; 10]).unwrap();
        std::fs::write(dir.join("cheeky-bell.payload"), vec![0u8; 200]).unwrap();
        std::fs::write(proj.join("project-7c02.kv"), vec![0u8; 50]).unwrap();
        std::fs::write(dir.join("sysprompt-last.prompt"), b"old prompt").unwrap();
        std::fs::write(dir.join("cheeky-bell.ds4.kv"), b"plank-session 1\n").unwrap();

        // Nested one level below the project directory: the sweep must not
        // recurse into it, so this legacy-named file must survive untouched.
        let nested = proj.join("nested");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(nested.join("project-dead.kv"), vec![0u8; 999]).unwrap();

        let reclaimed = store.migrate_legacy_blobs().expect("migration runs once");
        assert_eq!(reclaimed, 360, "100 + 10 + 200 + 50");

        assert!(!dir.join("sysprompt-a19f.kv").exists());
        assert!(!dir.join("sysprompt.kv").exists());
        assert!(!dir.join("cheeky-bell.payload").exists());
        assert!(!proj.join("project-7c02.kv").exists());
        assert!(!dir.join("sysprompt-last.prompt").exists());
        assert!(
            dir.join("cheeky-bell.ds4.kv").exists(),
            "transcripts must survive: resuming pays one re-prefill, it does not lose the conversation"
        );
        assert!(
            nested.join("project-dead.kv").exists(),
            "the sweep descends exactly one directory level, never arbitrarily deep"
        );

        assert!(
            store.migrate_legacy_blobs().is_none(),
            "second run is a no-op"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn migration_does_not_touch_new_format_blobs() {
        let dir = std::env::temp_dir().join(format!("plank-migrate-new-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = SessionStore::open(&dir).unwrap();
        std::fs::write(dir.join("sysprompt-a19f.kv_raw"), vec![0u8; 100]).unwrap();
        std::fs::write(dir.join("sysprompt-a19f.json"), b"{}").unwrap();
        assert_eq!(store.migrate_legacy_blobs(), Some(0));
        assert!(dir.join("sysprompt-a19f.kv_raw").exists());
        assert!(dir.join("sysprompt-a19f.json").exists());
        assert!(
            store.migrate_legacy_blobs().is_none(),
            "marker is written even when nothing was deleted"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn migrate_kvcache_if_present_is_a_true_no_op_on_a_fresh_install() {
        let dir = std::env::temp_dir().join(format!("plank-migrate-absent-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(!dir.exists());
        assert_eq!(SessionStore::migrate_kvcache_if_present(&dir), None);
        assert!(
            !dir.exists(),
            "a fresh install must not have its cache directory created by the migration gate"
        );
    }

    #[test]
    fn blob_names_use_kv_raw_and_never_collide_with_transcripts() {
        assert_eq!(sysprompt_checkpoint_name("a19f"), "sysprompt-a19f.kv_raw");
        assert_eq!(project_checkpoint_name("7c02"), "project-7c02.kv_raw");
        // The whole point of the split: no blob name ends in the transcript
        // extension, so a `*.kv` glob can never sweep up a checkpoint.
        for n in [
            sysprompt_checkpoint_name("a19f"),
            project_checkpoint_name("7c02"),
        ] {
            assert!(
                !n.ends_with(current_ext()),
                "{n} must not look like a transcript"
            );
        }
        let store = SessionStore::open(
            std::env::temp_dir().join(format!("plank-blobname-{}", std::process::id())),
        )
        .unwrap();
        assert!(
            store
                .payload_path("cheeky-bell")
                .to_string_lossy()
                .ends_with("cheeky-bell.kv_raw")
        );
        let _ = std::fs::remove_dir_all(store.dir());
    }

    /// A session file exactly as plank wrote them before branching existed
    /// (issue #65): magic, header, `msg` records, `meta` trailer — and no
    /// `node` records at all.
    const LEGACY_SESSION: &[u8] = b"plank-session 1\n\
created 1700000000\n\
used 1700000100\n\
title 5\n\
hello\n\
msg user 5\n\
hello\n\
msg assistant 2\n\
hi\n\
meta 3 5\n\
wip\n\
hello\n";

    #[test]
    fn a_pre_branching_session_file_loads_as_a_single_branch_tree() {
        let dir = temp_dir("legacyload");
        let store = SessionStore::open(&dir).unwrap();
        fs::write(dir.join("old-session.ds4.kv"), LEGACY_SESSION).unwrap();

        let s = store.load("old-session").unwrap();
        assert_eq!(s.title, "hello");
        assert_eq!(s.created_at, 1_700_000_000);
        assert_eq!(s.tag, "wip");
        assert_eq!(s.transcript.len(), 2);
        assert_eq!(s.transcript[0], Message::user("hello"));
        assert_eq!(s.transcript[1], Message::assistant("hi"));
        // The hard backward-compat requirement: no branches on disk, and the
        // linear transcript reads back as a one-branch tree whose active path
        // is the whole transcript.
        assert_eq!(s.branches, [] as [crate::branch::OffNode; 0]);
        let tree = s.tree();
        assert_eq!(tree.branch_count(), 1);
        assert_eq!(tree.len(), 2);
        assert_eq!(tree.active_messages(), s.transcript);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_linear_session_writes_no_node_records() {
        let dir = temp_dir("linearbytes");
        let store = SessionStore::open(&dir).unwrap();
        let mut s = Session::new();
        s.push(Message::user("hello"));
        s.push(Message::assistant("hi"));
        let id = store.save(&mut s).unwrap();
        let bytes = fs::read(dir.join(format!("{id}.ds4.kv"))).unwrap();
        let text = String::from_utf8(bytes).unwrap();
        assert!(!text.contains("\nnode "), "{text}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_forked_session_round_trips_its_branches() {
        let dir = temp_dir("forkroundtrip");
        let store = SessionStore::open(&dir).unwrap();
        let mut s = Session::new();
        s.push(Message::user("first"));
        s.push(Message::assistant("a1"));
        s.push(Message::user("second"));
        s.push(Message::assistant("a2"));

        let mut tree = s.tree();
        tree.fork_at(2).unwrap();
        tree.append(Message::user("second-prime"));
        s.set_tree(&tree);
        assert_eq!(s.transcript.len(), 3);
        assert_eq!(s.branches.len(), 2);
        let id = store.save(&mut s).unwrap();

        let back = store.load(&id).unwrap();
        assert_eq!(back.transcript, s.transcript);
        assert_eq!(back.branches, s.branches);
        let tree = back.tree();
        assert_eq!(tree.branch_count(), 2);
        assert_eq!(tree.len(), 5);
        // The old branch is still reachable and still ends with "a2".
        let old_tip = tree
            .leaves()
            .into_iter()
            .find(|&n| tree.node(n).unwrap().message.text == "a2");
        assert!(old_tip.is_some(), "the forked-away branch must survive");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_corrupt_node_record_is_rejected_like_any_other_record() {
        let dir = temp_dir("badnode");
        let store = SessionStore::open(&dir).unwrap();
        fs::write(
            dir.join("bad-session.ds4.kv"),
            b"plank-session 1\ncreated 1\nused 2\ntitle 2\nhi\nmsg user 2\nhi\nnode 2 - bogus 1\nx\n",
        )
        .unwrap();
        assert!(store.load("bad-session").is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    /// A header that declares a body longer than the file — or `usize::MAX`,
    /// which overflows naive `pos + len` arithmetic — is an error, not a panic.
    /// `read_head_meta` runs on every file during `list()`, so one corrupt
    /// file must not take the whole listing down.
    #[test]
    fn absurd_or_truncated_lengths_are_corrupt_not_panics() {
        let dir = temp_dir("badlen");
        let store = SessionStore::open(&dir).unwrap();
        let huge = format!("{}", usize::MAX);
        let files: [(&str, Vec<u8>); 5] = [
            (
                "huge-title.kv",
                format!("plank-session 1\ncreated 1\nused 2\ntitle {huge}\nhi\n").into_bytes(),
            ),
            (
                "huge-msg.kv",
                format!("plank-session 1\ncreated 1\nused 2\ntitle 2\nhi\nmsg user {huge}\nhi\n")
                    .into_bytes(),
            ),
            (
                "huge-meta.kv",
                format!(
                    "plank-session 1\ncreated 1\nused 2\ntitle 2\nhi\nmsg user 2\nhi\nmeta {huge} {huge}\nt\np\n"
                )
                .into_bytes(),
            ),
            (
                "short-msg.kv",
                b"plank-session 1\ncreated 1\nused 2\ntitle 2\nhi\nmsg user 50\nhi\n".to_vec(),
            ),
            (
                "short-title.kv",
                b"plank-session 1\ncreated 1\nused 2\ntitle 50\nhi".to_vec(),
            ),
        ];
        for (name, bytes) in &files {
            fs::write(dir.join(name), bytes).unwrap();
        }
        for (name, _) in &files {
            let id = name.strip_suffix(".kv").unwrap();
            assert!(store.load(id).is_err(), "{name} must fail to load");
            // Must not panic; a declared length past the header window is a
            // malformed header, not a clipped title.
            let head = read_head_meta(&dir.join(name));
            if *name == "huge-title.kv" {
                assert!(head.is_none());
            }
        }
        // Listing walks every header and must survive all of them.
        let _ = store.list().unwrap();
        assert!(parse_meta_at(b"meta 18446744073709551615 1\nx\ny\n", 0).is_none());
        assert!(parse_meta_at(b"meta 3 18446744073709551615\nx\ny\n", 0).is_none());
        let mut pos = 0;
        assert!(take_body(b"hi\n", &mut pos, usize::MAX).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn char_boundary_helpers_snap_to_the_nearest_boundary() {
        let s = "ab\u{2014}cd"; // em dash is 3 bytes at 2..5
        assert_eq!(floor_char_boundary(s, 3), 2);
        assert_eq!(floor_char_boundary(s, 4), 2);
        assert_eq!(floor_char_boundary(s, 5), 5);
        assert_eq!(floor_char_boundary(s, 99), s.len());
        assert_eq!(ceil_char_boundary(s, 3), 5);
        assert_eq!(ceil_char_boundary(s, 4), 5);
        assert_eq!(ceil_char_boundary(s, 2), 2);
        assert_eq!(ceil_char_boundary(s, 99), s.len());
        assert_eq!(floor_char_boundary("", 5), 0);
        assert_eq!(ceil_char_boundary("", 5), 0);
    }

    #[test]
    fn node_records_with_dangling_parents_are_dropped_on_load() {
        let dir = temp_dir("danglingnode");
        let store = SessionStore::open(&dir).unwrap();
        fs::write(
            dir.join("dangle-session.ds4.kv"),
            b"plank-session 1\ncreated 1\nused 2\ntitle 2\nhi\nmsg user 2\nhi\nnode 9 7 user 4\nlost\n",
        )
        .unwrap();
        let s = store.load("dangle-session").unwrap();
        assert_eq!(s.transcript.len(), 1);
        assert!(s.branches.is_empty(), "{:?}", s.branches);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn per_project_sysprompt_checkpoints_are_not_listed_as_sessions() {
        let dir = temp_dir("syspromptskip");
        let store = SessionStore::open(&dir).unwrap();
        let mut s = Session::new();
        s.push(Message::user("hi"));
        store.save(&mut s).unwrap();
        fs::write(dir.join("sysprompt.kv"), b"legacy").unwrap();
        fs::write(dir.join("sysprompt-0123456789ab.ds4.kv"), b"kv").unwrap();
        let entries = store.list().unwrap();
        assert_eq!(entries.len(), 1, "checkpoints must be skipped: {entries:?}");
        assert_eq!(entries[0].id, s.id);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tier_fingerprint_chains_and_is_sensitive() {
        // fp1 stands in for the Tier 1 (sysprompt) key.
        let fp1 = sha1_hex(b"model\0system");
        let fp2 = tier_fingerprint(&fp1, b"agents-hash");
        // Deterministic.
        assert_eq!(fp2, tier_fingerprint(&fp1, b"agents-hash"));
        // A changed parent invalidates the child (chain property).
        let fp1b = sha1_hex(b"model\0other-system");
        assert_ne!(fp2, tier_fingerprint(&fp1b, b"agents-hash"));
        // A changed material invalidates the child.
        assert_ne!(fp2, tier_fingerprint(&fp1, b"agents-hash-2"));
        // The NUL separator prevents boundary collisions (parent+material
        // regrouping must not alias).
        assert_ne!(
            tier_fingerprint("ab", b"c"),
            tier_fingerprint("a", b"bc"),
            "NUL separator must make the boundary unambiguous"
        );
    }

    #[test]
    fn tier_which_change_invalidates() {
        // Simulate the volatility hierarchy: fp1 (Tier1) → fp2 (Tier2) → fp4
        // (Tier4). Assert exactly which tiers a given change rebuilds.
        let sys = "model\0system";
        let stable = b"agents-set".as_slice();
        let transcript = b"turns".as_slice();

        let build = |sys: &str, stable: &[u8], transcript: &[u8]| {
            let fp1 = sha1_hex(sys.as_bytes());
            let fp2 = tier_fingerprint(&fp1, stable);
            let fp4 = tier_fingerprint(&fp2, transcript);
            (fp1, fp2, fp4)
        };

        let (fp1, fp2, fp4) = build(sys, stable, transcript);

        // Volatile-only change (Tier 3, not keyed) leaves the whole chain valid:
        // nothing is rebuilt — this is the whole point of the reorder.
        assert_eq!(
            (fp1.clone(), fp2.clone(), fp4.clone()),
            build(sys, stable, transcript)
        );

        // Changing AGENTS.md (Tier 2 material) rebuilds Tier 2 and Tier 4,
        // but Tier 1 is reused verbatim.
        let (n1, n2, n4) = build(sys, b"agents-set-v2", transcript);
        assert_eq!(n1, fp1, "Tier 1 must survive an AGENTS.md change");
        assert_ne!(n2, fp2, "Tier 2 must rebuild on AGENTS.md change");
        assert_ne!(n4, fp4, "Tier 4 must rebuild below a rebuilt Tier 2");

        // Changing the system prompt (Tier 1) cascades to every tier below.
        let (m1, m2, m4) = build("model\0new-system", stable, transcript);
        assert_ne!(m1, fp1);
        assert_ne!(m2, fp2);
        assert_ne!(m4, fp4);
    }

    #[test]
    fn project_scoped_layout_paths() {
        let dir = temp_dir("proj-layout");
        let store = SessionStore::open(&dir).unwrap();
        let project = Path::new("/some/project");

        // Tier 2 lives under a per-project subdir; Tier 1 stays at the root.
        let pdir = store.project_dir(project);
        assert_eq!(pdir, dir.join(project_key(project)));
        assert_ne!(project_key(project), project_key(Path::new("/other")));

        let fp2 = "deadbeefcafe0000";
        let cp = store.project_checkpoint_path(project, fp2);
        assert!(cp.starts_with(&pdir));
        assert_eq!(
            cp.file_name().unwrap().to_string_lossy(),
            format!("project-{fp2}{PAYLOAD_EXT}")
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn project_checkpoints_are_not_listed_as_sessions() {
        // Tier 2 files live in a subdir, so the flat session listing (which does
        // not recurse) never mistakes them for sessions.
        let dir = temp_dir("proj-skip");
        let store = SessionStore::open(&dir).unwrap();
        let mut s = Session::new();
        s.push(Message::user("hi"));
        store.save(&mut s).unwrap();
        let project = Path::new("/proj/x");
        let pdir = store.project_dir(project);
        fs::create_dir_all(&pdir).unwrap();
        fs::write(store.project_checkpoint_path(project, "abc123"), b"kv").unwrap();
        let entries = store.list().unwrap();
        assert_eq!(
            entries.len(),
            1,
            "project checkpoints must be skipped: {entries:?}"
        );
        assert_eq!(entries[0].id, s.id);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Orphaned staging files are the one thing the sweep collects that is not
    /// a blob. Both guards are exercised: a live process's own temp file and a
    /// young one are left alone, because neither is distinguishable from a
    /// write still in flight.
    #[test]
    fn sweep_collects_abandoned_staging_files_but_spares_live_ones() {
        let dir = temp_dir("tmp-orphans");
        let store = SessionStore::open(&dir).unwrap();
        let project = Path::new("/proj/tmp");
        fs::create_dir_all(store.project_dir(project)).unwrap();

        let now = crate::kvmeta::now_secs();
        let orphan = dir.join("cheeky-bell.kv_raw.tmp.4242");
        let nested = store
            .project_dir(project)
            .join("project-p1.kv_raw.tmp.4242");
        let mine = dir.join(format!("mine.kv_raw.tmp.{}", std::process::id()));
        let not_ours = dir.join("notes.tmp.txt");
        for p in [&orphan, &nested, &mine, &not_ours] {
            fs::write(p, b"12345").unwrap();
        }

        let policy = crate::kvgc::SweepPolicy {
            ttl_session_secs: 14 * 86_400,
            ttl_tier_secs: 30 * 86_400,
            ttl_rung_secs: 14 * 86_400,
            max_bytes: 0,
        };
        // `now` an hour and a bit on: everything written just now reads as past
        // the TTL, so only the pid guard can spare anything.
        assert_eq!(
            store.sweep(&[], &policy, now + TEMP_ORPHAN_TTL + 60),
            10,
            "both abandoned staging files, root and project dir"
        );
        assert!(!orphan.exists());
        assert!(!nested.exists());
        assert!(
            mine.exists(),
            "this process's own staging file is in flight"
        );
        assert!(not_ours.exists(), "`.tmp.<not-a-pid>` is not our debris");

        // A second sweep at the true clock: this staging file is seconds old,
        // so it is indistinguishable from a sibling plank mid-persist and
        // survives.
        let young = dir.join("young.kv_raw.tmp.4243");
        fs::write(&young, b"12345").unwrap();
        assert_eq!(store.sweep(&[], &policy, now), 0);
        assert!(
            young.exists(),
            "a young staging file may still be in flight"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// Ported from `gc_keeps_only_the_current_system_checkpoint`: the sweep
    /// still collects a superseded Tier 1 checkpoint and still spares the live
    /// one. What changed is *why* a checkpoint dies — expiry rather than
    /// fingerprint inequality — so the clock is wound past the tier TTL to make
    /// the superseded ones collectable.
    /// Just past the configured session TTL, so the test tracks the policy
    /// rather than a hardcoded age that a settings change would silently
    /// invalidate.
    fn past_session_ttl() -> std::time::Duration {
        let ttl = crate::kvgc::SweepPolicy::from_settings(&crate::settings::active().kvcache)
            .session_ttl_secs();
        std::time::Duration::from_secs(ttl.saturating_add(60))
    }

    /// Backdates a file's mtime, which is what `reclaim_expired` reads.
    fn set_file_mtime(path: &Path, when: std::time::SystemTime) {
        fs::OpenOptions::new()
            .write(true)
            .open(path)
            .and_then(|f| f.set_modified(when))
            .expect("set mtime");
    }

    /// A colliding name held by a session past the TTL is reclaimed, which
    /// keeps the id memorable instead of growing a guid suffix.
    #[test]
    fn a_collision_reclaims_an_expired_session() {
        let dir = temp_dir("reclaim-expired");
        let store = SessionStore::open(&dir).unwrap();
        let taken = store.path_for_id("deadly-einstein");
        fs::write(&taken, b"plank-session 1\n").unwrap();
        fs::write(store.payload_path("deadly-einstein"), b"blob").unwrap();

        // Older than the session TTL, so the GC would collect it anyway.
        let long_ago = std::time::SystemTime::now() - past_session_ttl();
        set_file_mtime(&taken, long_ago);

        assert!(store.reclaim_expired("deadly-einstein"));
        assert!(!taken.exists(), "the expired transcript is gone");
        assert!(
            !store.payload_path("deadly-einstein").exists(),
            "its payload goes with it, or the blob outlives its transcript"
        );
    }

    /// The opposite case, and the one that matters: a live session must never
    /// be deleted to free a name. Losing a conversation to make an id prettier
    /// is not a trade worth making.
    #[test]
    fn a_collision_never_touches_a_live_session() {
        let dir = temp_dir("reclaim-live");
        let store = SessionStore::open(&dir).unwrap();
        let taken = store.path_for_id("deadly-einstein");
        fs::write(&taken, b"plank-session 1\n").unwrap();

        assert!(!store.reclaim_expired("deadly-einstein"));
        assert!(taken.exists(), "a fresh session survives");

        // And a transcript whose age cannot be read is treated as live.
        assert!(!store.reclaim_expired("no-such-session"));
    }

    /// The families share one directory and are told apart by the extension,
    /// so the two must never produce the same name for one id.
    #[test]
    fn the_families_tag_their_transcripts_differently() {
        use crate::gguf::ModelFamily;
        assert_eq!(family_ext(ModelFamily::Ds4), ".ds4.kv");
        assert_eq!(family_ext(ModelFamily::Qwen), ".qwn.kv");
        assert_ne!(family_ext(ModelFamily::Ds4), family_ext(ModelFamily::Qwen));
        // Both still end in `.kv`, so anything matching on that keeps working.
        for f in [ModelFamily::Ds4, ModelFamily::Qwen, ModelFamily::Ds41] {
            assert!(family_ext(f).ends_with(LEGACY_FILE_EXT));
        }
    }

    /// V4.1 shares the cache directory with V4, and `.ds41.kv` also ends in
    /// `.kv` — the one arrangement where a sloppy suffix match would let one
    /// family read the other's transcripts.
    #[test]
    fn ds41_has_its_own_transcript_extension() {
        use crate::gguf::ModelFamily;
        assert_eq!(family_ext(ModelFamily::Ds41), ".ds41.kv");
        // `.ds4.kv` must not match a `.ds41.kv` name by suffix.
        assert!(!"wily-curie.ds41.kv".ends_with(family_ext(ModelFamily::Ds4)));
        assert!(!"wily-curie.ds4.kv".ends_with(family_ext(ModelFamily::Ds41)));
        assert_eq!(
            sysprompt_note_name(ModelFamily::Ds41),
            "sysprompt-last.ds41.prompt"
        );
    }

    /// Untagged transcripts are renamed once, at the top level only.
    #[test]
    fn the_migration_tags_untagged_transcripts_without_recursing() {
        let dir = temp_dir("tag-migrate");
        let store = SessionStore::open(&dir).unwrap();
        fs::write(dir.join("cheeky-bell.kv"), b"plank-session 1\n").unwrap();
        fs::write(dir.join("zippy-kennedy.kv"), b"plank-session 1\n").unwrap();
        // Already tagged: must be left exactly as it is.
        fs::write(dir.join("wily-curie.qwn.kv"), b"plank-session 1\n").unwrap();
        // Also already tagged, and the family whose transcripts the
        // untagged-rename path must never mistake for the legacy `.kv`
        // extension it targets.
        fs::write(dir.join("plucky-turing.ds41.kv"), b"plank-session 1\n").unwrap();
        // A per-project checkpoint tree. Transcripts never live here, and
        // walking it at every launch would be scanning for nothing.
        let proj = dir.join("abcdef123456");
        fs::create_dir_all(&proj).unwrap();
        fs::write(proj.join("project-7c02.kv"), b"blob").unwrap();

        assert_eq!(store.migrate_untagged_transcripts(), 2);
        assert!(dir.join("cheeky-bell.ds4.kv").exists());
        assert!(dir.join("zippy-kennedy.ds4.kv").exists());
        assert!(
            !dir.join("cheeky-bell.kv").exists(),
            "untagged name is gone"
        );
        assert!(
            dir.join("wily-curie.qwn.kv").exists(),
            "tagged file untouched"
        );
        assert!(
            dir.join("plucky-turing.ds41.kv").exists(),
            "ds41-tagged file untouched"
        );
        assert!(
            proj.join("project-7c02.kv").exists(),
            "the subdirectory must not be walked"
        );

        // Idempotent with no marker file: a second launch finds nothing left.
        assert_eq!(store.migrate_untagged_transcripts(), 0);
    }

    /// A rename that cannot happen must leave the transcript readable under
    /// its old name rather than losing it.
    #[test]
    fn a_blocked_rename_keeps_the_original() {
        let dir = temp_dir("tag-collide");
        let store = SessionStore::open(&dir).unwrap();
        fs::write(dir.join("cheeky-bell.kv"), b"old\n").unwrap();
        fs::write(dir.join("cheeky-bell.ds4.kv"), b"new\n").unwrap();
        assert_eq!(store.migrate_untagged_transcripts(), 0);
        assert!(dir.join("cheeky-bell.ds4.kv").exists(), "original kept");
        assert_eq!(
            fs::read_to_string(dir.join("cheeky-bell.ds4.kv")).unwrap(),
            "new\n",
            "the tagged file was not overwritten"
        );
    }

    /// One directory, but the sweep must still only consider its own
    /// family's blobs — otherwise each launch evicts the other model's
    /// checkpoints under the shared byte budget, which is exactly what the
    /// tag prevents. Kept a pure check on the metadata rather than a test that
    /// flips the process-global family, which parallel tests read.
    #[test]
    fn a_blobs_family_comes_from_the_model_it_was_captured_under() {
        use crate::gguf::ModelFamily;
        use crate::kvmeta::{KvMeta, KvRole};
        let with_model = |m: &str| KvMeta {
            model: m.into(),
            ..KvMeta::synthesized(KvRole::Session, "fp", 1, 0)
        };
        assert_eq!(
            blob_family(&with_model("Qwen3.8 Flash Next")),
            ModelFamily::Qwen
        );
        assert_eq!(
            blob_family(&with_model("DeepSeek V4 Flash")),
            ModelFamily::Ds4
        );
        // Unknown or absent reads as ds4, matching the `.kv` -> `.ds4.kv`
        // migration: anything written before the split was DeepSeek.
        assert_eq!(blob_family(&with_model("")), ModelFamily::Ds4);
    }

    #[test]
    fn sweep_collects_superseded_system_checkpoints_and_spares_the_live_ones() {
        let dir = temp_dir("sys-gc");
        let store = SessionStore::open(&dir).unwrap();

        for fp in ["aaa", "bbb", "ccc"] {
            fs::write(dir.join(sysprompt_checkpoint_name(fp)), b"fp\nkv").unwrap();
        }
        // Neighbours in the same root that must survive: a session transcript
        // and a non-blob file in a project subdir. The temp write below is the
        // one exception — see the orphan tally.
        let mut s = Session::new();
        s.push(Message::user("hi"));
        store.save(&mut s).unwrap();
        let payload = store.payload_path(&s.id);
        fs::write(&payload, b"payload").unwrap();
        // A *production-shaped* sidecar: a session node's fingerprint is its
        // payload fingerprint, which never equals the `<id>` in its file name.
        // Without this the node was synthesized from the path, its fingerprint
        // coincided with the id, and the "payload is active" assertion below
        // passed for the wrong reason.
        let payload_fp = payload_fingerprint(
            "model-a",
            "sys",
            "[user]\nhi\n",
            crate::engine::ThinkMode::Medium,
            0,
        );
        assert_ne!(payload_fp, s.id);
        crate::kvmeta::store(
            &payload,
            &crate::kvmeta::KvMeta::synthesized(crate::kvmeta::KvRole::Session, &payload_fp, 7, 0),
        )
        .unwrap();
        let tmp = dir.join(format!("{}.tmp.4242", sysprompt_checkpoint_name("ddd")));
        fs::write(&tmp, b"in flight").unwrap();
        let project = Path::new("/proj/sys");
        fs::create_dir_all(store.project_dir(project)).unwrap();
        // A Tier 2 checkpoint under its own fingerprint, deliberately *not*
        // "aaa": sharing a Tier 1 blob's fingerprint would leave its fate
        // ambiguous between policy and a fingerprint collision.
        let proj_cp = store.project_checkpoint_path(project, "p1");
        fs::write(&proj_cp, b"fp\nkv").unwrap();
        let stray = store.project_dir(project).join("notes.txt");
        fs::write(&stray, b"keep me").unwrap();

        let policy = crate::kvgc::SweepPolicy {
            ttl_session_secs: 14 * 86_400,
            ttl_tier_secs: 30 * 86_400,
            ttl_rung_secs: 14 * 86_400,
            max_bytes: 0,
        };
        // Two Tier 1 fingerprints are live, not one: a session can hold two
        // engines — a provider main agent beside a `provider: local` sub-agent —
        // and each has its own. Keeping only one deleted the other's every
        // launch. The current session's own payload is live too.
        let future = crate::kvmeta::now_secs() + 400 * 86_400;
        let active = ["bbb", "ccc", payload_fp.as_str()];
        // Exactly the two expired, inactive bodies: `sysprompt-aaa` and the
        // Tier 2 `project-p1`, five bytes of `"fp\nkv"` each — plus the nine
        // bytes of the abandoned `.tmp.4242` staging file, which at 400 days
        // old is crash debris by any reading. An exact tally also pins that
        // nothing else was collected.
        assert_eq!(store.sweep(&active, &policy, future), 10 + 9);
        assert!(dir.join(sysprompt_checkpoint_name("bbb")).exists());
        assert!(dir.join(sysprompt_checkpoint_name("ccc")).exists());
        assert!(!dir.join(sysprompt_checkpoint_name("aaa")).exists());
        // New policy, stated explicitly: one sweep now covers project
        // directories too, and this checkpoint is decided by rule 4 — not
        // pinned, not active, no surviving child, and 400 days past the 30-day
        // tier TTL — so it is collected.
        assert!(
            !proj_cp.exists(),
            "an expired, inactive Tier 2 checkpoint is collected by rule 4"
        );
        assert!(payload.exists(), "the live session's payload is active");
        assert!(
            store.path_for_id(&s.id).exists(),
            "transcripts are not blobs"
        );
        assert!(
            !tmp.exists(),
            "a long-abandoned staging file is collected as orphan debris"
        );
        assert!(
            stray.exists(),
            "a non-blob file in a project dir is untouched"
        );

        // Idempotent, and harmless when there is nothing to collect.
        assert_eq!(store.sweep(&active, &policy, future), 0);
        let empty = temp_dir("sys-gc-empty");
        let empty_store = SessionStore::open(&empty).unwrap();
        assert_eq!(empty_store.sweep(&["bbb"], &policy, future), 0);
        // An empty active set is a full sweep of everything expired, not a
        // no-op: the caller decides what is live.
        // Everything left: the two formerly-active Tier 1 bodies at five bytes
        // each plus the session payload at seven.
        assert_eq!(store.sweep(&[], &policy, future), 17);
        assert!(!dir.join(sysprompt_checkpoint_name("bbb")).exists());
        assert!(!dir.join(sysprompt_checkpoint_name("ccc")).exists());
        assert!(!payload.exists());
        assert!(store.path_for_id(&s.id).exists());
        let _ = fs::remove_dir_all(&empty);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Ported from `gc_keeps_only_the_current_project_checkpoint`: superseded
    /// Tier 2 checkpoints are collected, the live one survives, and a
    /// neighbouring project's files are unaffected. The sweep is no longer
    /// scoped to one project directory, so the neighbour survives by being
    /// listed as active rather than by being out of scope.
    #[test]
    fn sweep_collects_superseded_project_checkpoints() {
        let dir = temp_dir("proj-gc");
        let store = SessionStore::open(&dir).unwrap();
        let project = Path::new("/proj/gc");
        let other = Path::new("/proj/other");
        fs::create_dir_all(store.project_dir(project)).unwrap();
        fs::create_dir_all(store.project_dir(other)).unwrap();

        for fp in ["aaa", "bbb", "ccc"] {
            fs::write(store.project_checkpoint_path(project, fp), b"fp\nkv").unwrap();
        }
        fs::write(store.project_checkpoint_path(other, "ddd"), b"fp\nkv").unwrap();
        let stray = store.project_dir(project).join("notes.txt");
        fs::write(&stray, b"keep me").unwrap();

        let policy = crate::kvgc::SweepPolicy {
            ttl_session_secs: 14 * 86_400,
            ttl_tier_secs: 30 * 86_400,
            ttl_rung_secs: 14 * 86_400,
            max_bytes: 0,
        };
        let future = crate::kvmeta::now_secs() + 400 * 86_400;
        assert_eq!(
            store.sweep(&["bbb", "ddd"], &policy, future),
            10,
            "aaa + ccc"
        );
        assert!(store.project_checkpoint_path(project, "bbb").exists());
        assert!(!store.project_checkpoint_path(project, "aaa").exists());
        assert!(!store.project_checkpoint_path(project, "ccc").exists());
        assert!(store.project_checkpoint_path(other, "ddd").exists());
        assert!(stray.exists());

        // Idempotent, and harmless for a cache with nothing collectable.
        assert_eq!(store.sweep(&["bbb", "ddd"], &policy, future), 0);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Two bodies can share one fingerprint: a root `sysprompt-<fp>.kv_raw` and
    /// a `<proj>/project-<fp>.kv_raw`. The verdict must follow the path, not the
    /// fingerprint — a fingerprint-keyed delete took the kept namesake with the
    /// doomed one.
    #[test]
    fn sweep_does_not_delete_a_kept_body_sharing_a_doomed_ones_fingerprint() {
        let dir = temp_dir("sweep-dup-fp");
        let store = SessionStore::open(&dir).unwrap();
        let project = Path::new("/proj/dup");
        fs::create_dir_all(store.project_dir(project)).unwrap();

        // Same fingerprint, two bodies. The root one is expired (sidecar with
        // `last_used = 0`); the project one is pinned, so only its own sidecar
        // can save it.
        let expired = dir.join(sysprompt_checkpoint_name("dup"));
        fs::write(&expired, b"fp\nkv").unwrap();
        crate::kvmeta::store(
            &expired,
            &crate::kvmeta::KvMeta::synthesized(crate::kvmeta::KvRole::System, "dup", 5, 0),
        )
        .unwrap();
        let pinned_path = store.project_checkpoint_path(project, "dup");
        fs::write(&pinned_path, b"fp\nkv").unwrap();
        let mut pinned =
            crate::kvmeta::KvMeta::synthesized(crate::kvmeta::KvRole::Project, "dup", 5, 0);
        pinned.pinned = true;
        crate::kvmeta::store(&pinned_path, &pinned).unwrap();

        let policy = crate::kvgc::SweepPolicy {
            ttl_session_secs: 14 * 86_400,
            ttl_tier_secs: 30 * 86_400,
            ttl_rung_secs: 14 * 86_400,
            max_bytes: 0,
        };
        let future = crate::kvmeta::now_secs() + 400 * 86_400;
        assert_eq!(
            store.sweep(&[], &policy, future),
            5,
            "only the expired body"
        );
        assert!(!expired.exists(), "the expired body goes");
        assert!(pinned_path.exists(), "the pinned namesake survives");
        assert!(crate::kvmeta::sidecar_path(&pinned_path).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    /// A blob's sidecar goes with it; a phantom node otherwise survives every
    /// later scan, since `kv_nodes` reads sidecars as well as bodies.
    #[test]
    fn sweep_takes_the_sidecar_with_the_body() {
        let dir = temp_dir("sweep-sidecar");
        let store = SessionStore::open(&dir).unwrap();
        let blob = dir.join(sysprompt_checkpoint_name("aaa"));
        fs::write(&blob, b"fp\nkv").unwrap();
        let meta = crate::kvmeta::KvMeta::synthesized(crate::kvmeta::KvRole::System, "aaa", 5, 0);
        crate::kvmeta::store(&blob, &meta).unwrap();
        let policy = crate::kvgc::SweepPolicy {
            ttl_session_secs: 0,
            ttl_tier_secs: 0,
            ttl_rung_secs: 0,
            max_bytes: 0,
        };
        assert_eq!(store.sweep(&[], &policy, crate::kvmeta::now_secs()), 5);
        assert!(!blob.exists());
        assert!(!crate::kvmeta::sidecar_path(&blob).exists());
        assert!(store.kv_nodes().is_empty(), "no phantom node remains");
        let _ = fs::remove_dir_all(&dir);
    }

    /// The converse trust direction. Every other test corrupts the *sidecar* and
    /// checks the body still loads; this one leaves a perfectly agreeing sidecar
    /// in place and checks a bad body still does not. Metadata is advisory in
    /// both directions: the signature inside the body is the sole trust input.
    #[test]
    fn a_sidecar_that_agrees_with_a_bad_body_does_not_make_it_loadable() {
        let dir = temp_dir("sidecar-trust-converse");
        let store = SessionStore::open(&dir).unwrap();
        let key = KvKey::System { fp: "a".repeat(40) };
        let cache = crate::kvcache::KVCache::new(
            vec![1, 2, 3, 4],
            crate::ds4tokens::TokenTranscript::new(),
        );
        store
            .kv_store_labeled(&key, &cache, None, "m", &crate::kvmeta::KvLabel::Unknown)
            .unwrap();
        let path = store.kv_path(&key);
        assert!(store.kv_load(&key).is_some(), "the good body loads");

        // 1. Truncated body, sidecar untouched and still describing it.
        let good = fs::read(&path).unwrap();
        let nl = good.iter().position(|&b| b == b'\n').unwrap();
        fs::write(&path, &good[..=nl]).unwrap();
        assert_eq!(
            crate::kvmeta::load(&path).expect("a sidecar").fingerprint,
            *key.signature(),
            "the sidecar still agrees with the body's name"
        );
        assert!(
            store.kv_load(&key).is_none(),
            "a truncated body is not loadable however good its sidecar"
        );

        // 2. A body carrying a different signature, under a sidecar still naming
        // the right fingerprint.
        let other = crate::kvcache::KVCache::new(vec![9], crate::ds4tokens::TokenTranscript::new());
        fs::write(&path, other.encode("not-the-signature")).unwrap();
        assert_eq!(
            crate::kvmeta::load(&path).expect("a sidecar").fingerprint,
            *key.signature()
        );
        assert!(
            store.kv_load(&key).is_none(),
            "the body's own signature is the sole trust input"
        );
        // The blob still lists, because listing is advisory too: a blob you
        // cannot see is a blob you cannot delete.
        assert_eq!(store.kv_nodes().len(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Two processes on one cache directory, modelled as two threads: one
    /// storing bodies while the other sweeps. Whatever the interleaving, a
    /// surviving body must never be left beside a sidecar describing a different
    /// blob — the sidecar's fingerprint must still be the signature the body
    /// itself carries.
    #[test]
    fn a_concurrent_store_and_sweep_never_pair_a_body_with_a_foreign_sidecar() {
        let dir = temp_dir("kv-interleave");
        let store = SessionStore::open(&dir).unwrap();
        // `KvKey::Session`, deliberately: a session body's signature is the
        // payload fingerprint, which never equals the `<id>` its file is named
        // after. With `KvKey::System` the two coincide, so a body left with *no*
        // sidecar still satisfied `from_file(path, synthesized_fp)` — the sweep
        // unlinking the sidecar of a body the other thread had just rewritten
        // passed silently, which is the only interesting outcome here.
        let ids: Vec<String> = (0..40u32).map(|i| format!("session-{i:02}")).collect();
        let fps: Vec<String> = (0..40u32).map(|i| format!("{:040x}", i + 1_000)).collect();
        for (id, fp) in ids.iter().zip(&fps) {
            assert_ne!(id, fp, "the signature must differ from the file stem");
        }
        std::thread::scope(|sc| {
            sc.spawn(|| {
                for (id, fp) in ids.iter().zip(&fps) {
                    let key = KvKey::Session {
                        id: id.clone(),
                        fp: fp.clone(),
                    };
                    let cache = crate::kvcache::KVCache::new(
                        vec![7u8; 512],
                        crate::ds4tokens::TokenTranscript::new(),
                    );
                    let _ = store.kv_store_labeled(
                        &key,
                        &cache,
                        None,
                        "m",
                        &crate::kvmeta::KvLabel::Unknown,
                    );
                }
            });
            sc.spawn(|| {
                // A zero TTL and a clock far in the future: every body the other
                // thread writes is immediately collectable, so the two threads
                // race over the same paths for the whole run.
                let policy = crate::kvgc::SweepPolicy {
                    ttl_session_secs: 0,
                    ttl_tier_secs: 0,
                    ttl_rung_secs: 0,
                    max_bytes: 0,
                };
                let future = crate::kvmeta::now_secs() + 400 * 86_400;
                for _ in 0..40 {
                    let _ = store.sweep(&[], &policy, future);
                }
            });
        });
        let survivors = store.kv_blob_nodes();
        for (path, meta) in &survivors {
            // A surviving body must still have its own sidecar. Each id is stored
            // exactly once, so a body the sweep unlinked never comes back — a
            // body present with its sidecar gone therefore means the sweep took
            // the sidecar of a body that outlived it.
            assert!(
                crate::kvmeta::sidecar_path(path).exists(),
                "{} outlived its sidecar",
                path.display()
            );
            assert_eq!(
                meta.fingerprint,
                crate::kvmeta::load(path).expect("a sidecar").fingerprint,
                "{} is nodes-scanned under a synthesized fingerprint",
                path.display()
            );
            assert!(
                crate::kvcache::KVCache::from_file(path, &meta.fingerprint).is_some(),
                "{} does not match the sidecar beside it",
                path.display()
            );
        }
        // How many bodies survive the race is timing-dependent, so nothing is
        // asserted about the count. That these bodies were genuinely sweepable —
        // i.e. the assertions above were not vacuously ranging over blobs no
        // sweep would ever have touched — is checked deterministically, single
        // threaded, after the joins.
        let policy = crate::kvgc::SweepPolicy {
            ttl_session_secs: 0,
            ttl_tier_secs: 0,
            ttl_rung_secs: 0,
            max_bytes: 0,
        };
        let future = crate::kvmeta::now_secs() + 400 * 86_400;
        let _ = store.sweep(&[], &policy, future);
        assert!(
            store.kv_blob_nodes().is_empty(),
            "every body in this fixture is collectable"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sha1_known_vectors() {
        assert_eq!(sha1_hex(b""), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
        assert_eq!(sha1_hex(b"abc"), "a9993e364706816aba3e25717850c26c9cd0d89d");
        // Both of the above are one padded block, so they exercise none of the
        // block loop. A session id is the hash of a transcript and is routinely
        // kilobytes, so the multi-block path is the one that actually runs.
        // 56 bytes is the standard vector that pads into a *second* block.
        assert_eq!(
            sha1_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
        );
        // And four blocks, cross-checked against `shasum -a 1`.
        assert_eq!(
            sha1_hex(&[b'a'; 200]),
            "e61cfffe0d9195a525fc6cf06ca2d77119c24a40"
        );
    }

    #[test]
    fn save_load_round_trip() {
        let dir = temp_dir("roundtrip");
        let store = SessionStore::open(&dir).unwrap();
        let mut s = Session::new();
        s.push(Message::user("Hello there,\nplease help me."));
        s.push(Message::assistant("Sure, I can help.\n"));
        assert!(s.dirty);
        let id = store.save(&mut s).unwrap();
        // A memorable `adjective-celebrity` name is minted on first save.
        assert!(is_valid_id_prefix(&id));
        assert!(id.contains('-'), "expected adjective-celebrity: {id}");
        assert!(!s.dirty);
        assert_eq!(s.title, "Hello there, please help me.");
        assert_eq!(s.id, id);

        // Loadable by full name and by prefix.
        let loaded = store.load(&id).unwrap();
        assert_eq!(loaded.id, id);
        let by_prefix = store.load(id.split_once('-').unwrap().0).unwrap();
        assert_eq!(by_prefix.id, id);
        assert_eq!(loaded.title, s.title);
        assert_eq!(loaded.created_at, s.created_at);
        assert_eq!(loaded.transcript, s.transcript);
        assert!(!loaded.dirty);

        // Resave keeps the same identity (overwrites the same file).
        s.push(Message::user("follow-up"));
        assert_eq!(store.save(&mut s).unwrap(), id);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn task_list_round_trips_through_save_and_load() {
        use crate::tasks::TaskStatus;
        let dir = temp_dir("tasks");
        let store = SessionStore::open(&dir).unwrap();
        let mut s = Session::new();
        s.push(Message::user("plan the work"));
        s.push(Message::assistant("Planning.\n"));
        s.tasks.add("read the spec", None);
        s.tasks
            .add("write the parser", Some("Writing the parser".to_string()));
        // A subject with a newline and a fake record header, to prove the
        // length-prefixed encoding is robust.
        s.tasks
            .add("subject with\ntask 9 pending 1 2\nembedded", None);
        s.tasks
            .update(1, Some(TaskStatus::Completed), None, None)
            .unwrap();
        s.tasks
            .update(2, Some(TaskStatus::InProgress), None, None)
            .unwrap();
        let id = store.save(&mut s).unwrap();

        let loaded = store.load(&id).unwrap();
        assert_eq!(loaded.tasks, s.tasks);
        assert_eq!(loaded.tasks.tasks().len(), 3);
        assert_eq!(loaded.tasks.get(1).unwrap().status, TaskStatus::Completed);
        assert_eq!(
            loaded.tasks.get(2).unwrap().active_form.as_deref(),
            Some("Writing the parser")
        );
        assert_eq!(loaded.tasks.next_id(), s.tasks.next_id());
        // The transcript and tag survive alongside the task list.
        assert_eq!(loaded.transcript, s.transcript);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn goal_round_trips_through_save_and_load() {
        use crate::goal::{GoalState, GoalStatus};
        let dir = temp_dir("goal");
        let store = SessionStore::open(&dir).unwrap();
        let mut s = Session::new();
        s.push(Message::user("work towards a goal"));
        s.goal = Some(GoalState {
            objective: "ship the feature".to_string(),
            max_iters: 5,
            iter: 2,
            status: GoalStatus::Active,
        });
        let id = store.save(&mut s).unwrap();
        let loaded = store.load(&id).unwrap();
        assert_eq!(loaded.goal, s.goal);
        assert_eq!(loaded.goal.as_ref().unwrap().objective, "ship the feature");
        assert_eq!(loaded.goal.as_ref().unwrap().iter, 2);
        assert_eq!(loaded.goal.as_ref().unwrap().status, GoalStatus::Active);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_pre_goal_file_loads_with_goal_none_and_resaves_byte_identically() {
        let dir = temp_dir("pregool");
        let store = SessionStore::open(&dir).unwrap();
        let mut s = Session::new();
        s.push(Message::user("no goal here"));
        let id = store.save(&mut s).unwrap();
        let loaded = store.load(&id).unwrap();
        assert!(loaded.goal.is_none(), "pre-goal file loads with goal: None");
        // Resaving with no goal set must not add a goal record: the file stays
        // byte-identical, so older files are untouched by the new field.
        let before = fs::read(store.path_for_id(&id)).unwrap();
        let mut again = loaded;
        assert_eq!(store.save(&mut again).unwrap(), id);
        let after = fs::read(store.path_for_id(&id)).unwrap();
        assert_eq!(before, after, "no goal set: resave is byte-identical");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sessions_without_a_task_list_stay_byte_identical() {
        let dir = temp_dir("notasks");
        let store = SessionStore::open(&dir).unwrap();
        let mut s = Session::new();
        s.push(Message::user("hi"));
        s.push(Message::assistant("hello"));
        let id = store.save(&mut s).unwrap();
        let raw = fs::read_to_string(store.path_for_id(&id)).unwrap();
        assert!(
            !raw.contains("\ntasks "),
            "empty list writes no task records"
        );
        let loaded = store.load(&id).unwrap();
        assert!(loaded.tasks.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn meta_trailer_round_trips_and_lists_without_full_parse() {
        let dir = temp_dir("meta");
        let store = SessionStore::open(&dir).unwrap();
        let mut s = Session::new();
        s.push(Message::user("Fix the flaky test in ci.rs"));
        s.push(Message::assistant("Looking.\n"));
        // Adversarial body: contains a fake meta record that must not be
        // picked up by the tail reader (it does not end at EOF).
        s.push(Message::user(
            "<tool_result>\nmeta 3 4\nabc\nwxyz\n</tool_result>",
        ));
        s.push(Message::assistant("Done."));
        "wip".clone_into(&mut s.tag);
        let id = store.save(&mut s).unwrap();

        // Tail reader finds the real trailer.
        let path = store.path_for_id(&id);
        let (tag, last, cwd) = read_meta_tail(&path).unwrap();
        assert_eq!(tag, "wip");
        assert_eq!(last, "Fix the flaky test in ci.rs");
        // No cwd was set on this session, so the tail reader reports empty.
        assert_eq!(cwd, "");

        // Head reader agrees with the full parse.
        let (created, _used, title) = read_head_meta(&path).unwrap();
        assert_eq!(created, s.created_at);
        assert_eq!(title, s.title);

        // Loading round-trips the tag and the exact transcript.
        let loaded = store.load(&id[..8]).unwrap();
        assert_eq!(loaded.tag, "wip");
        assert_eq!(loaded.transcript, s.transcript);

        // Listing carries the new metadata.
        let entries = store.list().unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].tag, "wip");
        assert_eq!(entries[0].last_prompt, "Fix the flaky test in ci.rs");

        // Pre-meta files (no trailer) still list, with empty metadata.
        let raw = fs::read_to_string(&path).unwrap();
        let stripped = raw[..=raw.rfind("\nmeta ").unwrap()].to_string();
        fs::write(&path, stripped).unwrap();
        let entries = store.list().unwrap();
        assert_eq!(entries[0].tag, "");
        assert_eq!(entries[0].last_prompt, "");
        assert_eq!(entries[0].title, s.title);
        assert!(store.load(&id[..8]).is_ok());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn list_carries_the_project_cwd_from_the_tail() {
        let dir = temp_dir("cwd");
        let store = SessionStore::open(&dir).unwrap();

        // A session with a project directory recorded.
        let mut a = Session::new();
        a.cwd = "/home/enzo/plank".to_string();
        a.push(Message::user("ship the feature"));
        let id_a = store.save(&mut a).unwrap();

        // A session without one (legacy / pre-`/insights`).
        let mut b = Session::new();
        b.push(Message::user("older work"));
        let id_b = store.save(&mut b).unwrap();

        // The tail reader extracts the cwd that sits before `meta`.
        let path_a = store.path_for_id(&id_a);
        let (_tag, _last, cwd) = read_meta_tail(&path_a).unwrap();
        assert_eq!(cwd, "/home/enzo/plank");

        let path_b = store.path_for_id(&id_b);
        let (_tag, _last, cwd_b) = read_meta_tail(&path_b).unwrap();
        assert_eq!(cwd_b, "");

        // `list` surfaces the same cwd on the entry.
        let entries = store.list().unwrap();
        let ea = entries.iter().find(|e| e.id == id_a).unwrap();
        assert_eq!(ea.cwd, "/home/enzo/plank");
        let eb = entries.iter().find(|e| e.id == id_b).unwrap();
        assert_eq!(eb.cwd, "");

        let _ = fs::remove_dir_all(&dir);
    }

    /// Session-start scaffolding is context for the model, never conversation to
    /// replay: it neither anchors the history window nor renders.
    #[test]
    fn replayed_history_skips_session_start_context() {
        let git = "This is the git status at the start of the conversation.\n\nbranch: main";
        let transcript = vec![
            Message::user("Agent instructions:\n\n# CLAUDE.md\nbe careful"),
            Message::user(format!("{git}\n\nToday's date is 2026-08-10.")),
            Message::user("fix the resume replay"),
            Message::assistant("done"),
        ];
        // Two human turns requested, one real one available: the window starts
        // at the real turn rather than sliding back over the scaffolding.
        assert_eq!(history_window(&transcript, 2), Some((2, false)));
        let out = render_history(&transcript, 6, false);
        assert!(out.contains("fix the resume replay"), "got: {out}");
        assert!(
            !out.contains("CLAUDE.md"),
            "agent instructions leaked: {out}"
        );
        assert!(!out.contains("git status"), "git status leaked: {out}");
        assert!(!out.contains("Today's date"), "date leaked: {out}");

        // Scaffolding only: nothing to replay at all.
        assert_eq!(history_window(&transcript[..2], 6), None);
        assert_eq!(
            render_history(&transcript[..2], 6, false),
            "\n(no user history)\n"
        );
    }

    #[test]
    fn resume_list_leads_with_the_name_then_the_title() {
        let entries = vec![SessionEntry {
            id: "deadly-einstein".to_string(),
            title: "Fix CI".to_string(),
            created_at: 100,
            last_used: 100,
            file_size: 2048,
            tag: "wip".to_string(),
            last_prompt: "rerun the tests".to_string(),
            cwd: String::new(),
            payload_bytes: 0,
            path: PathBuf::new(),
        }];
        let out = render_resume_list(&entries, 100, false, 10);
        assert!(out.contains(" 1. deadly-einstein [wip]"), "got: {out}");
        assert!(out.contains("     Fix CI"), "got: {out}");
        assert!(out.contains("last: rerun the tests"), "got: {out}");
        assert!(out.contains("Use /resume <name>"), "got: {out}");
        // A legacy 40-hex id still shows the way it always did.
        let mut legacy = entries.clone();
        legacy[0].id = "a".repeat(40);
        let out = render_resume_list(&legacy, 100, false, 10);
        assert!(out.contains(" 1. aaaaaaaa [wip]"), "got: {out}");
        assert_eq!(
            render_resume_list(&[], 0, false, 10),
            "no saved sessions to resume\n"
        );
    }

    #[test]
    fn list_ordering_most_recent_first() {
        let dir = temp_dir("list");
        let store = SessionStore::open(&dir).unwrap();
        let mut ids = Vec::new();
        for (i, title) in ["first", "second", "third"].iter().enumerate() {
            let mut s = Session::new();
            s.push(Message::user(*title));
            s.created_at = 1000 + i as u64;
            ids.push(store.save(&mut s).unwrap());
        }
        // Force distinct last_used ordering by rewriting the "used" header.
        for (i, id) in ids.iter().enumerate() {
            let path = dir.join(format!("{id}.ds4.kv"));
            let text = fs::read_to_string(&path).unwrap();
            let text = text
                .lines()
                .map(|l| {
                    if l.starts_with("used ") {
                        format!("used {}", 2000 + i as u64)
                    } else {
                        l.to_owned()
                    }
                })
                .collect::<Vec<_>>()
                .join("\n")
                + "\n";
            fs::write(&path, text).unwrap();
        }
        let listed = store.list().unwrap();
        assert_eq!(listed.len(), 3);
        assert_eq!(listed[0].title, "third");
        assert_eq!(listed[1].title, "second");
        assert_eq!(listed[2].title, "first");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn delete_and_prefix_errors() {
        let dir = temp_dir("delete");
        let store = SessionStore::open(&dir).unwrap();
        let mut s = Session::new();
        s.push(Message::user("delete me"));
        let id = store.save(&mut s).unwrap();

        // A prefix with illegal characters is rejected outright.
        assert_eq!(
            store.find("bad name").unwrap_err().to_string(),
            "invalid session name"
        );
        // A well-formed prefix that matches nothing.
        assert_eq!(
            store.find("nomatch").unwrap_err().to_string(),
            "no saved session matches nomatch"
        );
        assert_eq!(store.delete(&id).unwrap(), id);
        assert!(store.list().unwrap().is_empty());
        assert!(store.load(&id).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rename_moves_the_session_file_and_its_payload() {
        let dir = temp_dir("store-rename");
        let store = SessionStore::open(&dir).unwrap();
        let mut s = Session::new();
        s.id = "old-name".to_owned();
        s.push(Message::user("hello"));
        store.save(&mut s).unwrap();
        // A payload sidecar and its metadata sit beside the transcript.
        fs::write(store.payload_path("old-name"), b"payload").unwrap();
        fs::write(
            crate::kvmeta::sidecar_path(&store.payload_path("old-name")),
            b"{}",
        )
        .unwrap();

        let id = store.rename("old-name", "new-name").unwrap();
        assert_eq!(id, "new-name");
        assert!(
            !store.path_for_id("old-name").exists(),
            "old transcript gone"
        );
        assert!(
            store.path_for_id("new-name").exists(),
            "new transcript there"
        );
        assert!(store.payload_path("new-name").exists(), "payload followed");
        assert!(
            crate::kvmeta::sidecar_path(&store.payload_path("new-name")).exists(),
            "sidecar followed"
        );
        // The identity is the filename, so the loaded session reports the new name.
        assert_eq!(store.load("new-name").unwrap().id, "new-name");
        let _ = fs::remove_dir_all(&dir);
    }

    /// Rungs are keyed on the session id and looked up only by the live
    /// ladder, so a rename leaves nothing under the old name and copies
    /// nothing to the new one; `delete` and `delete_all` take them with the
    /// transcript.
    #[test]
    fn rename_and_delete_take_the_ladder_rungs_with_the_session() {
        let dir = temp_dir("store-rung-housekeeping");
        let store = SessionStore::open(&dir).unwrap();
        let plant_rungs = |id: &str| {
            for i in [0, 7] {
                let rung = store.rung_path(id, i);
                fs::write(&rung, b"kv").unwrap();
                fs::write(crate::kvmeta::sidecar_path(&rung), b"{}").unwrap();
            }
        };
        let rung_files = |prefix: &str| -> Vec<String> {
            let mut v: Vec<String> = fs::read_dir(&dir)
                .unwrap()
                .filter_map(std::result::Result::ok)
                .filter_map(|e| e.file_name().to_str().map(str::to_owned))
                .filter(|n| n.starts_with(&format!("{prefix}.rung-")))
                .collect();
            v.sort();
            v
        };

        let mut s = Session::new();
        s.id = "old-name".to_owned();
        s.push(Message::user("hello"));
        store.save(&mut s).unwrap();
        plant_rungs("old-name");
        assert_eq!(
            rung_files("old-name").len(),
            4,
            "blobs and sidecars planted"
        );

        assert_eq!(store.rename("old-name", "new-name").unwrap(), "new-name");
        assert!(
            rung_files("old-name").is_empty(),
            "no `<old>.rung-*` survives"
        );
        assert!(
            rung_files("new-name").is_empty(),
            "and none is minted under the new id"
        );

        // `delete` takes the rungs of the session it removes and no other's.
        plant_rungs("new-name");
        let mut other = Session::new();
        other.id = "other".to_owned();
        other.push(Message::user("hi"));
        store.save(&mut other).unwrap();
        plant_rungs("other");
        store.delete("new-name").unwrap();
        assert_eq!(rung_files("new-name"), [] as [std::string::String; 0]);
        assert_eq!(
            rung_files("other").len(),
            4,
            "a sibling's rungs are untouched"
        );

        // `delete_all` sweeps the rest.
        assert_eq!(store.delete_all().unwrap(), 1);
        assert_eq!(rung_files("other"), [] as [std::string::String; 0]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rename_refuses_an_invalid_or_taken_name() {
        let dir = temp_dir("store-rename-refuse");
        let store = SessionStore::open(&dir).unwrap();
        let mut a = Session::new();
        a.id = "one".to_owned();
        a.push(Message::user("a"));
        store.save(&mut a).unwrap();
        let mut b = Session::new();
        b.id = "two".to_owned();
        b.push(Message::user("b"));
        store.save(&mut b).unwrap();

        // A name that already names a saved session is refused, and nothing moves:
        // silently clobbering `two` would destroy a transcript.
        assert!(store.rename("one", "two").is_err());
        assert!(store.path_for_id("one").exists());
        assert!(store.path_for_id("two").exists());
        // `validate_name`'s rules still apply.
        assert!(store.rename("one", "").is_err());
        assert!(store.rename("one", "has spaces").is_err());
        // Renaming to its own name is a no-op success, not an "already taken" error.
        assert_eq!(store.rename("one", "one").unwrap(), "one");
        let _ = fs::remove_dir_all(&dir);
    }

    /// A rename the store accepts must produce a session the store still lists:
    /// `validate_name` and `session_files` have to speak the same grammar.
    #[test]
    fn a_renamed_session_is_always_listed() {
        let dir = temp_dir("store-rename-listed");
        let store = SessionStore::open(&dir).unwrap();
        let mut s = Session::new();
        s.id = "one".to_owned();
        s.push(Message::user("a"));
        store.save(&mut s).unwrap();

        let name = store.rename("one", "Parser-Hunt-2").unwrap();
        let listed: Vec<String> = store.list().unwrap().into_iter().map(|e| e.id).collect();
        assert!(listed.contains(&name), "{name} missing from {listed:?}");

        for bad in ["my_notes", "v1.2", "sysprompt-foo"] {
            assert!(store.rename(&name, bad).is_err(), "{bad} must be refused");
        }
        let listed: Vec<String> = store.list().unwrap().into_iter().map(|e| e.id).collect();
        assert_eq!(listed, vec![name]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rename_to_a_case_variant_of_the_same_name_is_a_no_op_success() {
        let dir = temp_dir("store-rename-case-noop");
        let store = SessionStore::open(&dir).unwrap();
        let mut s = Session::new();
        s.id = "one".to_owned();
        s.push(Message::user("hello"));
        store.save(&mut s).unwrap();

        // On a case-insensitive filesystem, "One" and "one" are the same
        // underlying file: `dest.exists()` must not fire against the very
        // session being renamed. Reverting the lowercase canonicalization
        // makes this return the "already saved" error instead.
        let id = store.rename("one", "One").unwrap();
        assert_eq!(id, "one");
        assert_eq!(store.load("one").unwrap().id, "one");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rename_to_a_mixed_case_name_returns_the_lowercase_id() {
        let dir = temp_dir("store-rename-mixed-case");
        let store = SessionStore::open(&dir).unwrap();
        let mut s = Session::new();
        s.id = "one".to_owned();
        s.push(Message::user("hello"));
        store.save(&mut s).unwrap();

        // The returned id must be exactly what `find`/`list` report next,
        // since `session_files` lowercases every stem. Reverting the
        // canonicalization makes this return "New-Case" while `find` and
        // `list` report "new-case", failing the equality checks below.
        let id = store.rename("one", "New-Case").unwrap();
        assert_eq!(id, "new-case");
        let (found_id, _) = store.find("new").unwrap();
        assert_eq!(found_id, id);
        let listed_ids: Vec<String> = store.list().unwrap().into_iter().map(|e| e.id).collect();
        assert!(listed_ids.contains(&id));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pre_timestamp_files_load_and_resave_byte_identically() {
        // The `msg` timestamp and the `cwd` record are optional in both
        // directions: a file written before `/insights` existed must load,
        // and re-saving it unchanged must not rewrite the format underneath
        // a user still running an older build.
        let dir = temp_dir("legacy-format");
        let store = SessionStore::open(&dir).unwrap();
        let legacy = concat!(
            "plank-session 1\n",
            "created 1000\n",
            "used 2000\n",
            "title 5\n",
            "hello\n",
            "msg user 2\n",
            "hi\n",
            "msg assistant 3\n",
            "yes\n",
            "meta 0 2\n",
            "\n",
            "hi\n",
        );
        let path = dir.join("legacy-one.ds4.kv");
        fs::write(&path, legacy).unwrap();

        let mut loaded = store.load("legacy-one").unwrap();
        assert_eq!(loaded.transcript.len(), 2);
        assert_eq!(loaded.title, "hello");
        // No stamps and no project: absent fields read as absent, not as bad
        // data.
        assert!(loaded.transcript.iter().all(|m| m.at == 0));
        assert_eq!(loaded.cwd, "");
        assert!(loaded.render.is_none());

        store.save(&mut loaded).unwrap();
        let rewritten = fs::read_to_string(&path).unwrap();
        // `used` is stamped fresh on every save; everything else must match.
        let strip_used = |s: &str| -> String {
            s.lines()
                .filter(|l| !l.starts_with("used "))
                .collect::<Vec<_>>()
                .join("\n")
        };
        assert_eq!(strip_used(&rewritten), strip_used(legacy));

        // A stamped message and a recorded project do get written.
        loaded.transcript[0].at = 1_500;
        loaded.cwd = "/work".to_owned();
        store.save(&mut loaded).unwrap();
        let stamped = fs::read_to_string(&path).unwrap();
        assert!(stamped.contains("msg user 2 1500\n"), "{stamped}");
        assert!(stamped.contains("cwd 5\n/work\n"), "{stamped}");
        // And come back out again.
        let again = store.load("legacy-one").unwrap();
        assert_eq!(again.transcript[0].at, 1_500);
        assert_eq!(again.transcript[1].at, 0);
        assert_eq!(again.cwd, "/work");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn render_diff_note_lists_only_the_flags_that_changed() {
        let saved = RenderState {
            show_thinking: true,
            show_tool_calls: false,
        };
        assert!(saved.diff_note(saved).is_none());
        let note = saved
            .diff_note(RenderState {
                show_thinking: false,
                show_tool_calls: false,
            })
            .expect("thinking differs");
        assert!(note.contains("showThinking true \u{2192} false"), "{note}");
        assert!(!note.contains("showToolCalls"), "{note}");
        let both = saved
            .diff_note(RenderState {
                show_thinking: false,
                show_tool_calls: true,
            })
            .expect("both differ");
        assert!(both.contains("showThinking"), "{both}");
        assert!(both.contains("showToolCalls false \u{2192} true"), "{both}");
    }

    #[test]
    fn render_switches_round_trip_and_sit_above_cwd() {
        let dir = temp_dir("render-record");
        let store = SessionStore::open(&dir).unwrap();
        let mut s = Session::new();
        s.push(Message::user("hi"));
        s.push(Message::assistant("yo"));
        s.cwd = "/work".to_owned();
        s.render = Some(RenderState {
            show_thinking: true,
            show_tool_calls: false,
        });
        let id = store.save(&mut s).unwrap();
        let text = fs::read_to_string(store.path_for_id(&id)).unwrap();
        assert!(
            text.contains("render 37\nshowThinking=true showToolCalls=false\ncwd 5\n/work\nmeta "),
            "{text}"
        );
        let loaded = store.load(&id).unwrap();
        assert_eq!(loaded.render, s.render);
        // The listing reader still finds `cwd` directly above `meta`.
        let (_tag, _last, cwd) = read_meta_tail(&store.path_for_id(&id)).unwrap();
        assert_eq!(cwd, "/work");

        // A malformed record is corruption, not a silent default.
        let bad = text.replace("showThinking=true", "showThinking=yes!");
        fs::write(dir.join("bad-render.ds4.kv"), bad).unwrap();
        assert!(store.load("bad-render").is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn payload_round_trip_and_stale_rejection() {
        use crate::ds4tokens::TokenTranscript;
        use crate::kvcache::KVCache;

        let dir = temp_dir("payload");
        let store = SessionStore::open(&dir).unwrap();
        let med = crate::engine::ThinkMode::Medium;
        let fp = payload_fingerprint("model-a", "sys", "[user]\nhi\n", med, 0);
        let key = |fp: &str| KvKey::Session {
            id: "x".to_owned(),
            fp: fp.to_owned(),
        };
        let cache = KVCache::new(b"\x00\x01snapshot\nbytes".to_vec(), TokenTranscript::new());
        store.kv_store(&key(&fp), &cache).unwrap();
        assert_eq!(
            store.kv_load(&key(&fp)).map(|c| c.kv().to_vec()),
            Some(b"\x00\x01snapshot\nbytes".to_vec())
        );
        // Any drift in model, system prompt, or transcript is stale — and so is
        // drift in the reasoning level or the tokenization split, neither of
        // which shows up in any of the text fields.
        for stale in [
            payload_fingerprint("model-b", "sys", "[user]\nhi\n", med, 0),
            payload_fingerprint("model-a", "sys2", "[user]\nhi\n", med, 0),
            payload_fingerprint("model-a", "sys", "[user]\nhi\n[assistant]\nyo\n", med, 0),
            payload_fingerprint(
                "model-a",
                "sys",
                "[user]\nhi\n",
                crate::engine::ThinkMode::Max,
                0,
            ),
            payload_fingerprint("model-a", "sys", "[user]\nhi\n", med, 3),
        ] {
            assert_ne!(stale, fp);
            assert!(store.kv_load(&key(&stale)).is_none());
        }
        // Missing file and headerless garbage are also rejected.
        assert!(
            store
                .kv_load(&KvKey::Session {
                    id: "missing".to_owned(),
                    fp: fp.clone(),
                })
                .is_none()
        );
        fs::write(store.payload_path("x"), b"no newline header").unwrap();
        assert!(store.kv_load(&key(&fp)).is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn strip_removes_payload_and_delete_cleans_up() {
        let dir = temp_dir("strip");
        let store = SessionStore::open(&dir).unwrap();
        let mut s = Session::new();
        s.push(Message::user("strip me"));
        let id = store.save(&mut s).unwrap();

        // No payload yet: listing shows stripped, strip still succeeds.
        assert_eq!(store.payload_bytes(&id), 0);
        assert_eq!(store.strip(&id[..8]).unwrap(), (id.clone(), false));

        let put_payload = |bytes: &[u8]| {
            store
                .kv_store(
                    &KvKey::Session {
                        id: id.clone(),
                        fp: "fp".to_owned(),
                    },
                    &crate::kvcache::KVCache::new(
                        bytes.to_vec(),
                        crate::ds4tokens::TokenTranscript::new(),
                    ),
                )
                .unwrap();
        };

        put_payload(b"payload-bytes");
        assert!(store.payload_bytes(&id) > 0);
        assert!(store.list().unwrap()[0].payload_bytes > 0);
        // Payload sidecars must not be listed or matched as sessions.
        assert_eq!(store.list().unwrap().len(), 1);

        assert_eq!(store.strip(&id[..8]).unwrap(), (id.clone(), true));
        assert_eq!(store.payload_bytes(&id), 0);
        assert!(
            store.load(&id[..8]).is_ok(),
            "transcript must survive strip"
        );

        assert!(store.strip("ffffffff").is_err());

        put_payload(b"again");
        store.delete(&id[..8]).unwrap();
        assert!(!store.payload_path(&id).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_preminted_name_survives_the_first_save() {
        let dir = temp_dir("premint");
        let store = SessionStore::open(&dir).unwrap();

        // What `new_agent` does at launch: name the session before a word of it
        // exists, then save it later under exactly that name.
        let id = store.mint_id();
        assert!(id.contains('-'), "memorable slug, got {id:?}");
        assert!(!store.path_for_id(&id).exists());

        let mut s = Session::new();
        s.id = id.clone();
        assert!(!s.is_persisted(), "unsaved despite having a name");
        s.push(Message::user("hi"));
        assert_eq!(store.save(&mut s).unwrap(), id);
        assert!(s.is_persisted());
        assert_eq!(store.load(&id).unwrap().id, id);

        // And a minted name never collides with one already on disk.
        assert_ne!(store.mint_id(), id);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn session_names_are_validated_not_sanitized() {
        assert_eq!(validate_name("  parser-hunt  ").unwrap(), "parser-hunt");
        assert_eq!(validate_name("v29-final").unwrap(), "v29-final");
        // `_` and `.` are refused because `session_files` (via
        // `is_valid_id_prefix`) never lists a stem containing them: a session
        // renamed to such a name would save fine and then vanish from every
        // listing. The two grammars have to agree.
        for bad in [
            "",
            "   ",
            ".hidden",
            "..",
            "a/b",
            "a\\b",
            "why not",
            "caf\u{e9}",
            "my_notes",
            "v1.2",
            "sysprompt-foo",
            "sysprompt",
        ] {
            assert!(validate_name(bad).is_err(), "{bad:?} must be refused");
        }
        assert!(validate_name(&"a".repeat(NAME_MAX)).is_ok());
        assert!(validate_name(&"a".repeat(NAME_MAX + 1)).is_err());
    }

    #[test]
    fn title_derivation() {
        assert_eq!(title_from_transcript(&[], 0), "(no user prompt)");
        assert_eq!(
            title_from_transcript(&[Message::user("   \n\t ")], 0),
            "(empty user prompt)"
        );
        assert_eq!(
            title_from_transcript(&[Message::user("  fix   the\nbug  now ")], 0),
            "fix the bug now"
        );
        let long = title_from_transcript(&[Message::user("abcdefghijklmnop")], 10);
        assert!(long.ends_with("..."));
        assert!(long.len() <= 10);
        assert_eq!(title_clip("short", 40), "short");
        assert_eq!(title_clip("abcdefghij", 8), "abcde...");
    }

    /// Session-start context is a user turn nobody typed: titling by it names
    /// every session in a project the same thing.
    #[test]
    fn a_title_skips_the_injected_session_context() {
        let scaffolding = Message::user("Agent instructions:\n\nread CLAUDE.md");
        assert_eq!(
            title_from_transcript(&[scaffolding.clone(), Message::user("fix the bug")], 0),
            "fix the bug"
        );
        // Nothing but scaffolding still has to say *something*, and the block
        // itself beats "(no user prompt)".
        assert!(
            title_from_transcript(&[scaffolding], 0).starts_with("Agent instructions:"),
            "a context-only session falls back to the block"
        );
    }

    #[test]
    fn history_rendering_snapshot() {
        let transcript = vec![
            Message::user("first question"),
            Message::assistant("first answer"),
            Message::user("second question"),
            Message::user("<tool_result>tool output here</tool_result>"),
            Message::assistant("second answer"),
        ];
        let got = render_history(&transcript, 2, false);
        let want = "\n--- session history: last 2 user turns ---\n\
                    User:\nfirst question\n\
                    Assistant:\nfirst answer\n\
                    User:\nsecond question\n\
                    Tool result:\ntool output here\n\
                    Assistant:\nsecond answer\n\
                    --- end history ---\n";
        assert_eq!(got, want);

        assert_eq!(
            render_history(&transcript, 1, false),
            "\n--- session history: last 1 user turn ---\n\
             User:\nsecond question\n\
             Tool result:\ntool output here\n\
             Assistant:\nsecond answer\n\
             --- end history ---\n"
        );
        assert_eq!(render_history(&[], 3, false), "\n(no user history)\n");

        // Tool-only tail falls back to tool/assistant events and includes
        // the assistant turn that produced the tool result.
        let tool_only = vec![
            Message::assistant("calling tool"),
            Message::user("<tool_result>ok</tool_result>"),
        ];
        let got = render_history(&tool_only, 3, false);
        assert!(got.starts_with("\n--- session history: recent tool/assistant events ---\n"));
        assert!(got.contains("Assistant:\ncalling tool\n"));
        assert!(got.contains("Tool result:\nok\n"));
    }

    #[test]
    fn history_truncates_long_sections() {
        let long = (0..200).fold(String::new(), |mut s, i| {
            use std::fmt::Write as _;
            let _ = writeln!(s, "line {i}");
            s
        });
        let transcript = vec![Message::user(long)];
        let got = render_history(&transcript, 1, false);
        assert!(got.contains("... earlier history truncated; showing tail ..."));
        assert!(got.contains("line 199"));
        assert!(!got.contains("line 100\n"));
    }

    #[test]
    fn age_and_list_render() {
        assert_eq!(format_age(90, 100), "10s ago");
        assert_eq!(format_age(100, 400), "5m ago");
        assert_eq!(format_age(0, 100), "0s ago");
        assert_eq!(format_age(100, 100 + 7200), "2h ago");
        assert_eq!(format_age(100, 100 + 200_000), "2d ago");

        let entries = vec![SessionEntry {
            id: "aabbccddeeff00112233445566778899aabbccdd".to_owned(),
            title: "demo session".to_owned(),
            created_at: 100,
            last_used: 100,
            file_size: 2048,
            tag: String::new(),
            last_prompt: String::new(),
            cwd: String::new(),
            payload_bytes: 0,
            path: PathBuf::from("/x"),
        }];
        let mut entries = entries;
        let out = render_session_list(&entries, 160, false);
        assert!(out.starts_with("aabbccdd > demo session\n"));
        assert!(out.contains("> 1m ago, 0.00 MB, stripped"));
        assert!(out.ends_with(
            "Use /switch <id> to select a session, /del <id> to remove, /strip <id> to strip KV cache.\n"
        ));
        entries[0].payload_bytes = 3 * 1024 * 1024;
        let out = render_session_list(&entries, 160, false);
        assert!(out.contains("> 1m ago, 0.00 MB, KV 3.00 MB"), "got: {out}");
        assert_eq!(render_session_list(&[], 0, false), "no saved sessions\n");
    }

    #[test]
    fn identity_is_stable_and_title_time_dependent() {
        let a = session_identity_sha("hello", 42);
        let b = session_identity_sha("hello", 42);
        let c = session_identity_sha("hello", 43);
        let d = session_identity_sha("hallo", 42);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d);
    }

    #[test]
    fn kv_store_and_load_roundtrip_per_key_kind() {
        use crate::ds4tokens::TokenTranscript;
        use crate::kvcache::KVCache;

        let dir = std::env::temp_dir().join(format!("plank-kvkey-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = SessionStore::open(&dir).unwrap();
        let project = std::path::PathBuf::from("/tmp/some-project");

        let keys = [
            KvKey::System { fp: "fp1".into() },
            KvKey::Project {
                dir: project.clone(),
                fp: "fp2".into(),
            },
            KvKey::Session {
                id: "abc123".into(),
                fp: "fp3".into(),
            },
        ];
        for (i, key) in keys.iter().enumerate() {
            let i = u8::try_from(i).expect("index fits in u8");
            let cache = KVCache::new(vec![i; 4], TokenTranscript::new());
            store.kv_store(key, &cache).unwrap();
            let back = store.kv_load(key).expect("stored key loads back");
            assert_eq!(back.kv(), &[i; 4], "key {i} roundtrips");
        }

        // A key that was never written is a miss, not an error.
        assert!(
            store
                .kv_load(&KvKey::System { fp: "other".into() })
                .is_none()
        );
        // A different project dir is a different namespace, even at the same fp.
        assert!(
            store
                .kv_load(&KvKey::Project {
                    dir: "/tmp/elsewhere".into(),
                    fp: "fp2".into()
                })
                .is_none(),
            "project checkpoints must not collide across projects"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn storing_writes_a_sidecar_and_loading_counts_the_hit() {
        use crate::kvcache::KVCache;
        let dir = std::env::temp_dir().join(format!("plank-kvmeta-io-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = SessionStore::open(&dir).unwrap();
        let key = KvKey::System { fp: "a19f".into() };
        let cache = KVCache::new(vec![1, 2, 3], crate::ds4tokens::TokenTranscript::new());

        store
            .kv_store_labeled(
                &key,
                &cache,
                None,
                "test-model",
                &crate::kvmeta::KvLabel::System {
                    think_mode: "max".into(),
                    trusted_len: 12,
                    global_mcp: vec!["tokensave".into()],
                },
            )
            .unwrap();

        let meta = crate::kvmeta::load(&store.kv_path(&key)).expect("sidecar written");
        assert_eq!(meta.fingerprint, "a19f");
        assert_eq!(meta.model, "test-model");
        assert_eq!(
            meta.bytes,
            std::fs::metadata(store.kv_path(&key)).unwrap().len()
        );
        assert_eq!(meta.hits, 0, "storing is not a hit");
        assert!(meta.parent.is_none());

        assert!(store.kv_load(&key).is_some());
        assert_eq!(
            crate::kvmeta::load(&store.kv_path(&key)).unwrap().hits,
            1,
            "a successful load is a hit"
        );

        // A miss must not invent a sidecar or touch counters.
        assert!(
            store
                .kv_load(&KvKey::System { fp: "beef".into() })
                .is_none()
        );
        assert_eq!(crate::kvmeta::load(&store.kv_path(&key)).unwrap().hits, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_corrupt_sidecar_never_blocks_a_good_blob() {
        use crate::kvcache::KVCache;
        let dir = std::env::temp_dir().join(format!("plank-kvmeta-bad-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = SessionStore::open(&dir).unwrap();
        let key = KvKey::System { fp: "a19f".into() };
        store
            .kv_store(
                &key,
                &KVCache::new(vec![9], crate::ds4tokens::TokenTranscript::new()),
            )
            .unwrap();
        std::fs::write(
            crate::kvmeta::sidecar_path(&store.kv_path(&key)),
            b"garbage",
        )
        .unwrap();
        assert!(
            store.kv_load(&key).is_some(),
            "the signature in the body is the only trust input"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_rung_is_named_by_session_and_slot_and_signed_by_fingerprint() {
        let dir = temp_dir("rung");
        let store = SessionStore::open(&dir).unwrap();
        let key = KvKey::Rung {
            id: "zany-turing".to_owned(),
            index: 2,
            fp: "deadbeef".to_owned(),
        };
        assert_eq!(key.signature(), "deadbeef");
        assert_eq!(store.kv_path(&key), store.rung_path("zany-turing", 2));
        assert!(
            store
                .kv_path(&key)
                .to_string_lossy()
                .ends_with("zany-turing.rung-2.kv_raw")
        );
        assert_eq!(kv_role(&key), crate::kvmeta::KvRole::Rung);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn removing_rungs_clears_every_slot_and_its_sidecar() {
        let dir = temp_dir("remove-rungs");
        let store = SessionStore::open(&dir).unwrap();
        // Slot numbers come from `KvLadder`'s MONOTONIC counter, not from
        // `0..LADDER_MAX_RUNGS`: a session's fourth capture is `rung-3`, its
        // fifth `rung-4`. In the long sessions this feature targets every live
        // rung has an index well past the ladder's width, so the sweep must
        // enumerate the directory rather than probe a fixed range.
        let indices = [3usize, 7, 12];
        for i in indices {
            std::fs::write(store.rung_path("zany-turing", i), b"blob").unwrap();
            std::fs::write(
                store.rung_path("zany-turing", i).with_extension("json"),
                b"{}",
            )
            .unwrap();
        }
        // Neither another session's rungs nor this session's own payload may be
        // caught by the prefix match.
        std::fs::write(store.rung_path("zany-turing-two", 3), b"other").unwrap();
        std::fs::write(store.payload_path("zany-turing"), b"payload").unwrap();

        assert_eq!(store.remove_rungs("zany-turing"), indices.len());
        for i in indices {
            assert!(!store.rung_path("zany-turing", i).exists());
            assert!(
                !store
                    .rung_path("zany-turing", i)
                    .with_extension("json")
                    .exists()
            );
        }
        assert!(store.rung_path("zany-turing-two", 3).exists());
        assert!(store.payload_path("zany-turing").exists());
        // A second sweep finds nothing left.
        assert_eq!(store.remove_rungs("zany-turing"), 0);
    }

    #[test]
    fn kv_role_maps_each_key_variant() {
        use crate::kvmeta::KvRole;
        assert_eq!(kv_role(&KvKey::System { fp: "a".into() }), KvRole::System);
        assert_eq!(
            kv_role(&KvKey::Project {
                dir: PathBuf::from("/p"),
                fp: "b".into()
            }),
            KvRole::Project
        );
        assert_eq!(
            kv_role(&KvKey::Session {
                id: "i".into(),
                fp: "c".into()
            }),
            KvRole::Session
        );
        assert_eq!(
            kv_role(&KvKey::Rung {
                id: "i".into(),
                index: 0,
                fp: "d".into()
            }),
            KvRole::Rung
        );
    }

    #[test]
    fn save_refuses_sessions_containing_images() {
        let dir = temp_dir("save-images");
        let store = SessionStore::open(&dir).unwrap();
        let mut s = Session::new();
        s.push(Message::user("hello"));
        s.push(
            Message::user("<tool_result>img</tool_result>").with_images(vec![
                crate::engine::VisionImage {
                    path: "img.png".to_string(),
                    embedding: crate::engine::VisionEmbedding {
                        data: vec![0.0; 4],
                        token_count: 1,
                        layout: 0,
                        grid_width: 1,
                        grid_height: 1,
                        width: 8,
                        height: 8,
                        content_width: 8,
                        content_height: 8,
                        fingerprint: [1; 32],
                    },
                },
            ]),
        );
        let err = store.save(&mut s).expect_err("must refuse");
        assert!(
            err.to_string().contains("images cannot be saved"),
            "wrong error: {err}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_profile_round_trips_through_the_transcript_file() {
        let (tmp, store) = temp_store();
        let _ = &tmp;
        let mut s = Session::new();
        s.push(Message::user("hi"));
        s.profile = Some("hal".to_string());
        let id = store.save(&mut s).expect("saves");
        let back = store.load(&id).expect("loads");
        assert_eq!(back.profile.as_deref(), Some("hal"));
    }

    #[test]
    fn a_session_saved_without_a_profile_loads_with_none() {
        let (tmp, store) = temp_store();
        let _ = &tmp;
        let mut s = Session::new();
        s.push(Message::user("hi"));
        let id = store.save(&mut s).expect("saves");
        assert_eq!(store.load(&id).expect("loads").profile, None);
    }

    #[test]
    fn resuming_under_a_different_profile_is_refused() {
        let (tmp, store) = temp_store();
        let _ = &tmp;
        let mut s = Session::new();
        s.push(Message::user("hi"));
        s.profile = Some("hal".to_string());
        let id = store.save(&mut s).expect("saves");

        let err = store
            .load_for_profile(&id, Some("chatbgt"))
            .expect_err("must refuse");
        assert!(
            err.to_string().contains("hal"),
            "the message names the owner"
        );

        let err = store.load_for_profile(&id, None).expect_err("must refuse");
        assert!(err.to_string().contains("hal"));

        store
            .load_for_profile(&id, Some("hal"))
            .expect("the right profile loads it");
    }

    #[test]
    fn a_plain_session_is_refused_under_a_profile() {
        let (tmp, store) = temp_store();
        let _ = &tmp;
        let mut s = Session::new();
        s.push(Message::user("hi"));
        let id = store.save(&mut s).expect("saves");
        assert!(store.load_for_profile(&id, Some("hal")).is_err());
        store
            .load_for_profile(&id, None)
            .expect("plain loads plain");
    }

    /// Scripted engine for the path-backed store helpers: it holds an
    /// optional KV, records what it restores, and can refuse either way.
    #[derive(Debug, Default)]
    struct PathKvEngine {
        cache: Option<crate::kvcache::KVCache>,
        restored: Vec<Vec<u8>>,
        refuse_load: bool,
        fail_save: bool,
        saw_signatures: Vec<String>,
    }

    impl crate::engine::Engine for PathKvEngine {
        fn generate(
            &mut self,
            _prompt: crate::engine::Prompt<'_>,
            _opts: &crate::engine::GenerationOptions,
            _interrupt: &dyn Fn() -> bool,
            _greedy: &dyn Fn() -> bool,
            _on_event: &mut dyn FnMut(crate::engine::EngineEvent),
        ) -> std::result::Result<crate::engine::GenerationStats, crate::engine::EngineError>
        {
            Err(crate::engine::EngineError::unsupported())
        }

        fn ctx_size(&self) -> i32 {
            0
        }

        fn get_kv(&mut self) -> Option<crate::kvcache::KVCache> {
            self.cache.clone()
        }

        fn set_kv(
            &mut self,
            cache: &crate::kvcache::KVCache,
        ) -> std::result::Result<(), crate::engine::EngineError> {
            if self.refuse_load {
                return Err(crate::engine::EngineError::new("engine refused the KV"));
            }
            self.restored.push(cache.kv().to_vec());
            Ok(())
        }

        fn kv_save_to(
            &mut self,
            path: &Path,
            signature: &str,
        ) -> std::result::Result<bool, crate::engine::EngineError> {
            self.saw_signatures.push(signature.to_owned());
            if self.fail_save {
                return Err(crate::engine::EngineError::new("disk on fire"));
            }
            let Some(cache) = self.get_kv() else {
                return Ok(false);
            };
            cache
                .persist(path, signature)
                .map_err(|e| crate::engine::EngineError::new(e.to_string()))?;
            Ok(true)
        }

        fn kv_load_from(
            &mut self,
            path: &Path,
            signature: &str,
        ) -> std::result::Result<bool, crate::engine::EngineError> {
            self.saw_signatures.push(signature.to_owned());
            let Some(cache) = crate::kvcache::KVCache::from_file(path, signature) else {
                return Ok(false);
            };
            self.set_kv(&cache)?;
            Ok(true)
        }
    }

    fn path_kv_cache() -> crate::kvcache::KVCache {
        crate::kvcache::KVCache::new(vec![7, 7, 8, 9], crate::ds4tokens::TokenTranscript::new())
    }

    fn session_label() -> crate::kvmeta::KvLabel {
        crate::kvmeta::KvLabel::System {
            think_mode: "max".into(),
            trusted_len: 3,
            global_mcp: vec!["tokensave".into()],
        }
    }

    #[test]
    fn kv_save_engine_writes_the_same_body_and_sidecar_as_kv_store_labeled() {
        let (dir_a, by_value) = temp_store();
        let (dir_b, by_path) = temp_store();
        let key = KvKey::Session {
            id: "brave-turing".into(),
            fp: "f00d".into(),
        };
        let cache = path_kv_cache();
        by_value
            .kv_store_labeled(&key, &cache, Some("pa"), "m1", &session_label())
            .unwrap();
        let mut engine = PathKvEngine {
            cache: Some(cache),
            ..PathKvEngine::default()
        };
        let wrote = by_path
            .kv_save_engine(&mut engine, &key, Some("pa"), "m1", &session_label())
            .unwrap();
        assert!(wrote, "an engine holding KV reports a write");
        assert_eq!(engine.saw_signatures, vec!["f00d".to_owned()]);

        let pa = by_value.kv_path(&key);
        let pb = by_path.kv_path(&key);
        assert_eq!(fs::read(&pa).unwrap(), fs::read(&pb).unwrap(), "same body");
        let ma = crate::kvmeta::load(&pa).expect("by-value sidecar");
        let mut mb = crate::kvmeta::load(&pb).expect("by-path sidecar");
        // Only the clock may differ between the two writes.
        mb.created = ma.created;
        mb.last_used = ma.last_used;
        assert_eq!(ma, mb, "same sidecar");
        assert_eq!(mb.parent.as_deref(), Some("pa"));
        assert_eq!(mb.bytes, fs::metadata(&pb).unwrap().len());
        let _ = fs::remove_dir_all(&dir_a);
        let _ = fs::remove_dir_all(&dir_b);
    }

    #[test]
    fn kv_save_engine_preserves_created_pinned_and_hits_across_a_rewrite() {
        let (dir, store) = temp_store();
        let key = KvKey::System { fp: "cafe".into() };
        let mut engine = PathKvEngine {
            cache: Some(path_kv_cache()),
            ..PathKvEngine::default()
        };
        assert!(
            store
                .kv_save_engine(&mut engine, &key, None, "m", &session_label())
                .unwrap()
        );
        let path = store.kv_path(&key);
        let mut meta = crate::kvmeta::load(&path).unwrap();
        meta.created = 5;
        meta.pinned = true;
        meta.hits = 7;
        crate::kvmeta::store(&path, &meta).unwrap();

        assert!(
            store
                .kv_save_engine(&mut engine, &key, None, "m2", &session_label())
                .unwrap()
        );
        let after = crate::kvmeta::load(&path).unwrap();
        assert_eq!(after.created, 5, "created survives a rewrite");
        assert!(after.pinned, "pinned survives a rewrite");
        assert_eq!(after.hits, 7, "hits survive a rewrite");
        assert_eq!(after.model, "m2");
        assert_eq!(after.label, session_label());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn kv_save_engine_without_kv_leaves_no_file_and_no_sidecar() {
        let (dir, store) = temp_store();
        let key = KvKey::System { fp: "none".into() };
        let mut engine = PathKvEngine::default();
        let wrote = store
            .kv_save_engine(&mut engine, &key, None, "m", &session_label())
            .unwrap();
        assert!(!wrote);
        let path = store.kv_path(&key);
        assert!(!path.exists(), "no body");
        assert!(!crate::kvmeta::sidecar_path(&path).exists(), "no sidecar");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn kv_save_engine_failure_is_an_io_error_and_leaves_the_sidecar_alone() {
        let (dir, store) = temp_store();
        let key = KvKey::System { fp: "beef".into() };
        store
            .kv_store_labeled(&key, &path_kv_cache(), None, "old", &session_label())
            .unwrap();
        let side = crate::kvmeta::sidecar_path(&store.kv_path(&key));
        let before = fs::read(&side).unwrap();
        let mut engine = PathKvEngine {
            cache: Some(path_kv_cache()),
            fail_save: true,
            ..PathKvEngine::default()
        };
        let err = store
            .kv_save_engine(&mut engine, &key, None, "new", &session_label())
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Other);
        assert!(err.to_string().contains("disk on fire"), "{err}");
        assert_eq!(fs::read(&side).unwrap(), before, "sidecar untouched");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn kv_load_engine_counts_a_hit_and_not_a_miss() {
        let (dir, store) = temp_store();
        let key = KvKey::Session {
            id: "calm-curie".into(),
            fp: "aaaa".into(),
        };
        store
            .kv_store_labeled(&key, &path_kv_cache(), None, "m", &session_label())
            .unwrap();
        let path = store.kv_path(&key);
        let mut meta = crate::kvmeta::load(&path).unwrap();
        meta.last_used = 1;
        crate::kvmeta::store(&path, &meta).unwrap();

        let mut engine = PathKvEngine::default();
        assert!(store.kv_load_engine(&mut engine, &key).unwrap());
        assert_eq!(engine.restored, vec![vec![7, 7, 8, 9]]);
        assert_eq!(engine.saw_signatures, vec!["aaaa".to_owned()]);
        let hit = crate::kvmeta::load(&path).unwrap();
        assert_eq!(hit.hits, 1, "a hit is counted");
        assert!(hit.last_used > 1, "a hit refreshes last_used");

        // Same path, other signature: a stale payload is a miss.
        let stale = KvKey::Session {
            id: "calm-curie".into(),
            fp: "bbbb".into(),
        };
        assert_eq!(store.kv_path(&stale), path);
        assert!(!store.kv_load_engine(&mut engine, &stale).unwrap());
        // Absent file: a miss, and no sidecar is invented.
        let absent = KvKey::System { fp: "zzzz".into() };
        assert!(!store.kv_load_engine(&mut engine, &absent).unwrap());
        assert!(!crate::kvmeta::sidecar_path(&store.kv_path(&absent)).exists());

        assert_eq!(engine.restored.len(), 1, "misses restore nothing");
        let after = crate::kvmeta::load(&path).unwrap();
        assert_eq!(after.hits, 1, "misses do not count");
        assert_eq!(after.last_used, hit.last_used);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn kv_load_engine_surfaces_a_refusal_without_counting_a_hit() {
        let (dir, store) = temp_store();
        let key = KvKey::System { fp: "dead".into() };
        store
            .kv_store_labeled(&key, &path_kv_cache(), None, "m", &session_label())
            .unwrap();
        let mut engine = PathKvEngine {
            refuse_load: true,
            ..PathKvEngine::default()
        };
        let err = store.kv_load_engine(&mut engine, &key).unwrap_err();
        assert!(err.to_string().contains("refused"), "{err}");
        assert_eq!(crate::kvmeta::load(&store.kv_path(&key)).unwrap().hits, 0);
        let _ = fs::remove_dir_all(&dir);
    }
}
