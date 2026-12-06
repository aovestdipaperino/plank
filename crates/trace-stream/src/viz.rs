// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Streaming tool-call visualization.
//!
//! Sits between raw model output and the terminal: it detects the DSML
//! tool-call marker in plain text and inside `<think>` blocks, suppresses the
//! raw DSML markup from display, and instead paints compact, human-friendly
//! tool banners ("$ command", "Reading file 1:500...", streamed diff lines
//! with `- `/`+ ` prefixes). Executable tool calls are still parsed by
//! [`crate::dsml::DsmlParser`]; this module only rewrites the terminal
//! projection, never the transcript.
//!
//! Port of `agent_tool_visualizer`, `agent_dsml_marker_detector`, and
//! `agent_stream_renderer` from `ds4_agent.c`.

use crate::dsml::{
    DsmlParser, DsmlState, MARKER_NAMES, ToolCall, bare_close_at, bare_close_partial, bare_open_is,
    tag_prefix_len, tag_prefix_partial,
};
use crate::flint::{FlintParser, START as FLINT_START};
use crate::gemma::{GemmaParser, START as GEMMA_START};
use crate::qwen::QwenParser;
use crate::render::ThinkCodeSpan;
use crate::syntax::{DsmlTags, ToolSyntax};

/// Told to the model when it emitted a tool call inside `<think>`.
///
/// Lives here rather than in plank's system prompt module because the stream
/// renderer is what detects the violation. `plank::sysprompt` re-exports it,
/// and `tests/wire_parity.rs` locks its text against fixtures recorded from the C reference.
pub const IN_THINK_PROHIBITION: &str =
    "Tool calls are not allowed inside <think></think>; finish thinking before emitting DSML.";

/// Tree glyphs for the tool-call banner.
///
/// Each tool line sits two columns under the `🛠️ tool_calls` root, and its
/// parameter branches sit two further columns in, so the banner reads as a
/// three-level tree: stanza, tool, parameter.
///
/// Every parameter branch is `├─`; the last one is never `└─`. Values stream
/// in byte by byte, and nothing tells this renderer a parameter was the final
/// one until the invoke's close tag arrives — long after the connector was
/// painted and flushed. A uniform connector is the only shape that stays
/// honest without buffering the whole call, which is the one thing a
/// streaming renderer must not do.
const TREE_BRANCH: &str = "    ├─ ";
/// Continuation rail under a branch, for a value spanning several lines.
/// Same column count as [`TREE_BRANCH`], so the rail sits directly under the
/// branch glyph it continues.
const TREE_RAIL: &str = "    │  ";
/// Indent of a tool line under the `🛠️ tool_calls` root.
const TOOL_INDENT: &str = "  ";

/// The emoji that heads a tool's line in the banner, so a glance at the tree
/// tells the kind of call before the name is read. Unknown tools (WASM
/// components, provider-specific extras) fall back to the generic wrench.
fn tool_emoji(name: &str) -> &'static str {
    match name {
        "read" | "more" => "📖",
        "write" => "📝",
        "edit" => "✏️",
        "search" => "🔍",
        "glob" => "🔎",
        "list" => "📂",
        "bash" => "💻",
        "bash_status" => "⏳",
        "bash_stop" => "⏹️",
        "run_code" => "🧪",
        "google_search" | "visit_page" => "🌐",
        "view_image" => "🖼️",
        "skill" => "🎓",
        "task" => "✅",
        "ask" => "❓",
        "recall" | "remember" | "forget" => "🧠",
        "compact" => "🗜️",
        "EnterPlanMode" | "ExitPlanMode" => "📋",
        "EnterWorktree" | "ExitWorktree" => "🌳",
        n if n.starts_with("mcp") => "🔌",
        _ => "🔧",
    }
}

/// The Qwen parameter close tag, with the newline the syntax puts before it.
///
/// Held as one unit so that newline is recognized as syntax and never reaches
/// the banner as a trailing blank line.
const QWEN_PARAM_CLOSE: &[u8] = b"\n</parameter>";

/// [`parameter_close_tail`] for the Qwen dialect, which has exactly one
/// spelling and so needs only a prefix test.
fn qwen_param_close_tail(tail: &[u8], complete: &mut bool) -> bool {
    if tail.len() > QWEN_PARAM_CLOSE.len() || QWEN_PARAM_CLOSE[..tail.len()] != *tail {
        return false;
    }
    *complete = tail.len() == QWEN_PARAM_CLOSE.len();
    true
}

/// The Qwen dialect's one and only stanza opener.
///
/// Unlike the DSML openers it carries no marker token, so it is also a string
/// a model can plausibly write in prose. It is still matched here, because the
/// alternative — telling the renderer which dialect to expect — is not
/// available to every caller: `plank-console` is handed bytes off a socket
/// with no model name attached.
const QWEN_START: &[u8] = b"<tool_call>";

/// The dialect a matched stanza opener names.
///
/// `ToolSyntax` cannot carry this: it is the DSML *tag table* selector, total
/// over `dsml_tags`, and shared with plank's model-selection and system-prompt
/// code. Qwen is not DSML-shaped and has no tag table, so it is a dialect the
/// renderer adopts, not a `ToolSyntax` variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dialect {
    Dsml(ToolSyntax),
    Qwen,
    Gemma,
    Flint,
}
const DSML_BAR: &[u8] = "｜".as_bytes();

const THINK_OPEN: &[u8] = b"<think>";
const THINK_CLOSE: &[u8] = b"</think>";

/// Longest status line taken from hidden thinking, in characters; a first
/// "sentence" that runs past this is cut at a word boundary with an ellipsis.
const THINK_STATUS_CAP: usize = 160;

/// How many body lines the banners-off `write` preview shows before it
/// collapses the rest behind a single `…` line. The `└ N lines` summary still
/// reports the true total.
const WRITE_PREVIEW_MAX_LINES: usize = 5;

/// The first sentence of `text`: up to and including the first `.`, `!` or
/// `?` that is followed by whitespace, or up to the first newline, whichever
/// comes first. `None` while no such boundary has arrived and `force` is
/// false (more text may still come); with `force`, whatever is there. Anything
/// past [`THINK_STATUS_CAP`] characters is a sentence for this purpose too,
/// cut at the last space before the cap.
fn first_sentence(text: &str, force: bool) -> Option<String> {
    let mut chars = text.char_indices().peekable();
    let mut count = 0usize;
    while let Some((i, c)) = chars.next() {
        if c == '\n' {
            return Some(text[..i].trim_end().to_owned());
        }
        if matches!(c, '.' | '!' | '?') {
            match chars.peek() {
                Some(&(_, next)) if next.is_whitespace() => {
                    return Some(text[..i + c.len_utf8()].to_owned());
                }
                _ => {}
            }
        }
        count += 1;
        if count >= THINK_STATUS_CAP {
            let head = &text[..i + c.len_utf8()];
            let cut = head.rfind(' ').filter(|&at| at > 0).unwrap_or(head.len());
            return Some(format!("{}…", head[..cut].trim_end()));
        }
    }
    force.then(|| text.trim_end().to_owned())
}

/// Whether the opt-out env var permits logging. Split out from
/// [`tool_error_logging_enabled`] so the decision is testable: the
/// `cfg!(test)` half of that gate is always true inside a test binary.
fn logging_enabled_for(opt_out: Option<&std::ffi::OsStr>) -> bool {
    opt_out.is_none_or(|v| v != "1")
}

/// Whether tool-call errors are appended to `~/.plank/tool-call-errors.log`.
///
/// Off under this crate's `cargo test`, off in a dependent's test build
/// (which enables the `no-tool-error-log` feature from its
/// dev-dependencies), and off in a spawned binary when
/// `PLANK_NO_TOOL_ERROR_LOG=1` is set — the e2e harness sets it so fixture
/// stanzas (`echo plank-e2e`) never enter the developer's real log.
fn tool_error_logging_enabled() -> bool {
    if cfg!(test) || cfg!(feature = "no-tool-error-log") {
        return false;
    }
    logging_enabled_for(std::env::var_os("PLANK_NO_TOOL_ERROR_LOG").as_deref())
}

/// Best-effort append of a rejected tool call to `$HOME/.plank/tool-call-errors.log`.
///
/// Records the rejection reason plus the raw DSML stanza the model emitted so a
/// rejected tool call can be inspected after the fact. Always on; any IO error
/// (missing HOME, unwritable dir, …) is silently swallowed so the parse path is
/// never affected.
fn log_tool_error(reason: &str, raw: &[u8]) {
    use std::io::Write;

    if !tool_error_logging_enabled() {
        return;
    }

    let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) else {
        return;
    };
    let dir = std::path::PathBuf::from(home).join(".plank");
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let snippet = String::from_utf8_lossy(raw);
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("tool-call-errors.log"))
    {
        // Ignore write failures; logging must never break parsing.
        let record = format!("[{secs}] {reason}\n---\n{snippet}\n===\n");
        let _ = f.write_all(record.as_bytes());
    }
}

/// Destination for rendered output; the UI layer routes this to its renderer.
///
/// The stream renderer never emits raw DSML through this trait: DSML bytes are
/// replaced by tool banners, which always arrive via
/// [`visible_text`](Self::visible_text).
///
/// This trait is also the animation boundary. Motion is Ratatui-only: the
/// Ratatui sink drives `plank`'s animation module effects (throbber, shimmer, pulse,
/// flash, stall-fade) off the shared 20 Hz clock, while the plain-stdout and
/// `--ui console` sinks render the static/reduced-motion form. The stream
/// renderer feeds bytes through here without knowing which sink animates, so the
/// plain path stays untouched.
pub trait RenderSink {
    /// Receives ordinary visible output.
    fn visible_text(&mut self, text: &str);
    /// Receives text produced inside a `<think>` block.
    fn think_text(&mut self, text: &str);
    /// Receives tool banner output (never markdown); defaults to visible.
    fn tool_text(&mut self, text: &str) {
        self.visible_text(text);
    }
    /// Receives error banners (e.g. `[invalid tool call: ...]`); sinks should
    /// style these red. Defaults to tool text.
    fn error_text(&mut self, text: &str) {
        self.tool_text(text);
    }

    /// Sets, updates, or clears a transient single-line status that replaces
    /// itself in place — used for the live `… N lines` counter of a collapsed
    /// `write` preview. `Some(text)` shows/replaces the line; `None` removes
    /// it (the caller then emits the permanent summary through the normal text
    /// channel). Sinks that cannot rewrite a line leave this as the default
    /// no-op: they simply skip the live tick and still receive the final
    /// summary as ordinary text.
    fn preview_status(&mut self, _text: Option<&str>) {}
}

impl RenderSink for Box<dyn RenderSink> {
    fn visible_text(&mut self, text: &str) {
        (**self).visible_text(text);
    }
    fn think_text(&mut self, text: &str) {
        (**self).think_text(text);
    }
    fn tool_text(&mut self, text: &str) {
        (**self).tool_text(text);
    }
    fn error_text(&mut self, text: &str) {
        (**self).error_text(text);
    }
    fn preview_status(&mut self, text: Option<&str>) {
        (**self).preview_status(text);
    }
}

/// The `Send` flavour, for a sink that has to cross into a scoped thread — a
/// parallel sub-agent fan-out drives several generations at once, each writing
/// through its own sink.
impl RenderSink for Box<dyn RenderSink + Send> {
    fn visible_text(&mut self, text: &str) {
        (**self).visible_text(text);
    }
    fn think_text(&mut self, text: &str) {
        (**self).think_text(text);
    }
    fn tool_text(&mut self, text: &str) {
        (**self).tool_text(text);
    }
    fn error_text(&mut self, text: &str) {
        (**self).error_text(text);
    }
    fn preview_status(&mut self, text: Option<&str>) {
        (**self).preview_status(text);
    }
}

/// A sink that accumulates everything it is given into a shared buffer.
///
/// Used by the parallel fan-out: the sub-agent pane holds one label and one log,
/// so N concurrent sidechains streaming live would interleave into unreadable
/// output. Each slot collects here instead and is flushed as one labelled block
/// when it finishes.
#[derive(Debug, Clone, Default)]
pub struct CollectSink(pub std::sync::Arc<std::sync::Mutex<String>>);

impl CollectSink {
    /// Takes the collected text, leaving the buffer empty.
    #[must_use]
    pub fn take(&self) -> String {
        let mut guard = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::take(&mut *guard)
    }

    fn push(&mut self, text: &str) {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push_str(text);
    }
}

impl RenderSink for CollectSink {
    fn visible_text(&mut self, text: &str) {
        self.push(text);
    }
    // Thinking is deliberately dropped: the pane shows a finished report, and a
    // sub-agent's reasoning is not what the reader came for.
    fn think_text(&mut self, _text: &str) {}
    fn tool_text(&mut self, text: &str) {
        self.push(text);
    }
}

/// Kind of tool parameter, used to select the streaming display style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum ParamKind {
    #[default]
    Normal,
    Path,
    Content,
    DiffOld,
    DiffNew,
    BashCommand,
}

fn param_kind_for(tool: &str, param: &str) -> ParamKind {
    match (tool, param) {
        ("bash", "command") => ParamKind::BashCommand,
        ("edit", "old") => ParamKind::DiffOld,
        ("edit", "new") => ParamKind::DiffNew,
        (_, "path" | "file" | "filename") => ParamKind::Path,
        (_, "content" | "text") => ParamKind::Content,
        _ => ParamKind::Normal,
    }
}

/// Renders `path` relative to `base` when it sits inside it; otherwise returns
/// `path` unchanged. Used to shorten the `write` preview header for files in
/// the working tree while leaving out-of-tree paths absolute.
fn repo_relative(path: &str, base: &std::path::Path) -> String {
    let p = std::path::Path::new(path);
    match p.strip_prefix(base) {
        Ok(rel) if rel.as_os_str().is_empty() => path.to_string(),
        Ok(rel) => rel.to_string_lossy().into_owned(),
        Err(_) => path.to_string(),
    }
}

fn diff_prefix(kind: ParamKind) -> Option<&'static str> {
    match kind {
        ParamKind::DiffOld => Some("- "),
        ParamKind::DiffNew => Some("+ "),
        _ => None,
    }
}

fn parse_bool_default(s: &str, default: bool) -> bool {
    if s.is_empty() {
        return default;
    }
    if s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("yes") || s == "1" {
        return true;
    }
    if s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("no") || s == "0" {
        return false;
    }
    default
}

/// Extracts a `name="value"` attribute from a tag, if present.
fn parse_attr(tag: &str, name: &str) -> Option<String> {
    let pat = format!("{name}=\"");
    let start = tag.find(&pat)? + pat.len();
    let end = tag[start..].find('"')? + start;
    Some(tag[start..end].to_string())
}

/// Recognizes a streamed parameter close tag prefix.
///
/// Returns true while `tail` could still become (or already is) a full
/// `</｜DSML｜parameter...>` close tag; sets `complete` when the tail is a
/// full close tag ending exactly at the last byte. `name` is the dialect's
/// parameter tag name (V4.1 spells it with a leading space), so no spelling is
/// fixed here.
fn parameter_close_tail(tail: &[u8], name: &str, complete: &mut bool) -> bool {
    *complete = false;
    if tag_prefix_partial(tail, true, name) {
        return true;
    }
    let Some(mut i) = tag_prefix_len(tail, true, name) else {
        return false;
    };
    while i < tail.len() && tail[i].is_ascii_whitespace() {
        i += 1;
    }
    if i < tail.len() && tail.len() - i <= DSML_BAR.len() && DSML_BAR.starts_with(&tail[i..]) {
        return true;
    }
    if tail[i..].starts_with(DSML_BAR) {
        i += DSML_BAR.len();
    }
    while i < tail.len() {
        if tail[i] == b'>' {
            *complete = i == tail.len() - 1;
            return *complete;
        }
        if !tail[i].is_ascii_whitespace() {
            return false;
        }
        i += 1;
    }
    true
}

/// Matches a growing tail against the accepted DSML start forms.
///
/// Port of `agent_stream_dsml_start_match` (`refs/ds4/ds4_agent.c`), which
/// builds its `canonical` / `missing_bar` / `invoke` / `invoke_missing_bar`
/// candidates from the dialect's spellings. `tags` supplies those spellings so
/// V4 and V4.1 share one detector and neither can grow a hand-typed literal.
///
/// Returns true while `tail` is a prefix of any accepted opening form; sets
/// `complete` when a form matched fully, `implicit_invoke` when the form was a
/// direct invoke opener without the outer wrapper, and `matched` to the
/// dialect the form belongs to (meaningful only once `complete`).
///
/// Every dialect is tried, because a stream does not announce which one it
/// speaks: the debug console renders bytes off a socket with no model name,
/// and a replayed transcript may hold either. The dialect the opener matched
/// is then adopted for the whole stanza, so every tag after it is read in one
/// dialect and none of the inner matching loosens.
fn dsml_start_match(
    tail: &[u8],
    complete: &mut bool,
    implicit_invoke: &mut bool,
    matched: &mut ToolSyntax,
) -> bool {
    for syntax in ToolSyntax::ALL {
        // `ALL` is the DSML dialects; Qwen has no tag table and reaches the
        // parser through `Dialect::Qwen`, adopted from its own opener below.
        let Some(tags) = syntax.dsml_tags() else {
            continue;
        };
        if dsml_start_match_one(tail, tags, complete, implicit_invoke) {
            *matched = syntax;
            return true;
        }
    }
    false
}

/// [`dsml_start_match`] widened to every dialect, DSML, Qwen, Gemma and
/// Flint alike.
///
/// The Gemma arm is tried only when `gemma` is set, i.e. the renderer was
/// built for Gemma: DSML and Qwen streams adopt each other's openers, but a
/// literal `<|tool_call>` in a `DeepSeek` or Qwen stream is text, not a call.
///
/// Flint spells its opener `<tool_call>`, exactly as Qwen does, so the two
/// arms are exclusive on `flint`: a renderer built for Flint reads that
/// opener as Flint and never as Qwen, and any other renderer never reads it
/// as Flint.
///
/// DSML is tried first and Qwen only if no DSML form is even a prefix. The two
/// openers share no spelling, so the order is not load-bearing for
/// correctness; DSML leads because it is the default and by far the more
/// common stream.
///
/// Qwen and Gemma each have exactly one opener and no implicit-invoke form to
/// stand in for it, so their arms are plain prefix tests. Neither opener is a
/// prefix of the other (`<tool_call>` / `<|tool_call>`), so at most one arm
/// can match a given tail.
fn start_match_any(
    tail: &[u8],
    gemma: bool,
    flint: bool,
    complete: &mut bool,
    implicit_invoke: &mut bool,
    matched: &mut Dialect,
) -> bool {
    let mut syntax = ToolSyntax::default();
    if dsml_start_match(tail, complete, implicit_invoke, &mut syntax) {
        *matched = Dialect::Dsml(syntax);
        return true;
    }
    if flint {
        if tail.len() <= FLINT_START.len() && FLINT_START[..tail.len()] == *tail {
            *implicit_invoke = false;
            *complete = tail == FLINT_START;
            *matched = Dialect::Flint;
            return true;
        }
    } else if tail.len() <= QWEN_START.len() && QWEN_START[..tail.len()] == *tail {
        *implicit_invoke = false;
        *complete = tail == QWEN_START;
        *matched = Dialect::Qwen;
        return true;
    }
    if gemma && tail.len() <= GEMMA_START.len() && GEMMA_START[..tail.len()] == *tail {
        *implicit_invoke = false;
        *complete = tail == GEMMA_START;
        *matched = Dialect::Gemma;
        return true;
    }
    false
}

/// [`dsml_start_match`] against one dialect's spellings.
fn dsml_start_match_one(
    tail: &[u8],
    tags: DsmlTags,
    complete: &mut bool,
    implicit_invoke: &mut bool,
) -> bool {
    *complete = false;
    *implicit_invoke = false;
    // Each marker contributes the canonical form and the dropped-leading-bar
    // typo, for both the wrapper and the bare invoke opener. The wrapper also
    // accepts a trailing `｜` before `>` — the closing tags always tolerated it,
    // and post-update weights emit it on the opener too.
    let (calls, invoke) = (tags.calls_name, tags.invoke_name);
    let forms = MARKER_NAMES.iter().flat_map(|m| {
        [
            (format!("<｜{m}｜{calls}>"), false),
            (format!("<｜{m}｜{calls}｜>"), false),
            (format!("<{m}｜{calls}>"), false),
            (format!("<{m}｜{calls}｜>"), false),
            (format!("<｜{m}｜{invoke}"), true),
            (format!("<{m}｜{invoke}"), true),
        ]
    });
    for (form, implicit) in forms {
        let form = form.as_bytes();
        if tail.len() <= form.len() && form[..tail.len()] == *tail {
            *complete = tail.len() == form.len();
            *implicit_invoke = implicit;
            return true;
        }
    }
    false
}

/// Sliding-tail detector for DSML-looking control markers in loose text.
///
/// This helper intentionally has no policy: inside `<think>` a hit means
/// "tool call attempted too early", while in normal output it means malformed
/// DSML the model should see as a tool error.
#[derive(Debug, Default)]
struct MarkerDetector {
    tail: Vec<u8>,
}

impl MarkerDetector {
    const CAP: usize = 32;
    fn feed(&mut self, c: u8) -> bool {
        if self.tail.len() == Self::CAP {
            self.tail.remove(0);
        }
        self.tail.push(c);
        MARKER_NAMES.iter().any(|m| {
            [
                format!("｜{m}｜"),
                format!("|{m}|"),
                format!("<{m}｜"),
                format!("</{m}｜"),
            ]
            .iter()
            .any(|n| self.tail.ends_with(n.as_bytes()))
        })
    }
}

/// Generic tool-call wrappers models fall back to when a tool name is
/// unfamiliar. Matched regardless of the configured tool list.
const GENERIC_PSEUDO_OPENERS: [&str; 3] = ["<tool_call>", "<function_call>", "<invoke "];

/// Detects invented, non-DSML tool-call markup: a bare `<name>` opening a line
/// where `name` is a registered tool, or one of the generic wrappers above.
///
/// Anchored at line start (the tail resets on newline) so prose mentioning
/// `<task>` mid-sentence never matches, and disarmed inside fenced code
/// blocks, where the model is showing markup rather than emitting it. Every
/// byte of the stream is fed to the fence tracker, including thinking, so a
/// fence's open/close parity survives a `<think>`/`</think>` boundary; only
/// tag matching (and thus reporting) is skipped while thinking.
#[derive(Debug, Default)]
struct PseudoToolDetector {
    /// Bytes since the last newline, capped.
    line: Vec<u8>,
    /// Inside a triple-backtick fenced block, where markup is shown rather
    /// than called.
    in_fence: bool,
    /// Names of tools that are actually registered this session.
    tool_names: Vec<String>,
    /// One report per stream is enough; the turn ends after it.
    fired: bool,
}

impl PseudoToolDetector {
    const CAP: usize = 96;

    fn set_tool_names(&mut self, names: Vec<String>) {
        self.tool_names = names;
    }

    /// Clears the line-start anchor. `</think>` is a hard boundary for the
    /// answer region even though no `\n` byte crosses it, so without this the
    /// tail of a thinking line (never cleared, since tag matching — not line
    /// tracking — is what's skipped while thinking) would still be glued
    /// onto the first line of the answer and defeat the line-start anchor.
    fn reset_line(&mut self) {
        self.line.clear();
    }

    /// Feeds one byte; returns the matched line when the byte *completes* a
    /// line that is nothing but a pseudo-tool-call opening.
    ///
    /// Matching deliberately waits for the end of the line. Firing at the `>`
    /// would misjudge `<read> is how you spell it`, and since a stream error
    /// freezes output that fabricated diagnosis would also discard the rest of
    /// a legitimate answer. A stream that ends mid-line is matched by
    /// [`Self::finish_line`].
    ///
    /// `in_think` still runs the byte through the fence tracker — a fence
    /// opened inside `<think>` must flip `in_fence` there so that its
    /// matching closer in the answer region is recognized as a *closer*,
    /// not mistaken for a fresh opener that would silence the detector for
    /// the rest of the stream (issue #51's reproduction: a fence opened in
    /// thinking and closed just after `</think>`, right before a pseudo-tool
    /// block). Only the tag-matching/report path is skipped while thinking.
    fn feed(&mut self, c: u8, in_think: bool) -> Option<String> {
        if c == b'\n' {
            let hit = self.match_line(in_think);
            if self.line.starts_with(b"```") {
                // Parity is tracked unconditionally, even while `in_think`,
                // but the trade-off cuts both ways. It's what makes the
                // thinking-then-answer fence in the doc comment above work.
                // The flip side: a fence opened in `<think>` and never closed
                // there leaves `in_fence` true for the rest of the stream,
                // silently disarming detection for the whole answer region.
                // Resetting `in_fence` at `</think>` would fix that case but
                // reopen the one this exists for, so the choice stands.
                self.in_fence = !self.in_fence;
            }
            self.line.clear();
            return hit;
        }
        if self.line.len() < Self::CAP {
            self.line.push(c);
        }
        None
    }

    /// Matches the line held at end of stream, where no `\n` will arrive.
    fn finish_line(&mut self, in_think: bool) -> Option<String> {
        let hit = self.match_line(in_think);
        self.line.clear();
        hit
    }

    /// Tests the completed line, returning it when it is nothing but an
    /// invented tool-call opening.
    fn match_line(&mut self, in_think: bool) -> Option<String> {
        if in_think || self.fired || self.in_fence {
            return None;
        }
        // Only a tag *alone* on the line counts; surrounding whitespace is
        // allowed, prose after the tag is not.
        let trimmed = self.line.trim_ascii();
        if !trimmed.starts_with(b"<") {
            return None;
        }
        let text = std::str::from_utf8(trimmed).ok()?;
        let matched = GENERIC_PSEUDO_OPENERS.iter().any(|opener| {
            // `<invoke ` carries attributes, so it matches any single tag
            // opening with it; the others must be the whole line.
            if opener.ends_with(' ') {
                text.starts_with(*opener) && is_lone_tag(text)
            } else {
                text == *opener
            }
        }) || text
            .strip_prefix('<')
            .and_then(|t| t.strip_suffix('>'))
            .is_some_and(|inner| {
                // Plus the prefix arm plank's `dispatch` ends with: every
                // `mcp__server__tool` name routes to the MCP bridge, and those
                // names are discovered per server at runtime, so no static
                // table can list them. Without this an invented `<mcp__x__y>`
                // block was not tool-shaped to the detector and the turn ended
                // with no call and no error for the model to correct from.
                inner.starts_with("mcp__") || self.tool_names.iter().any(|n| inner == n)
            });
        if !matched {
            return None;
        }
        self.fired = true;
        Some(text.to_string())
    }
}

/// True when `text` is a single `<...>` tag and nothing else.
fn is_lone_tag(text: &str) -> bool {
    text.ends_with('>') && !text[..text.len() - 1].contains('>')
}

/// Scanner state mirroring the DSML parser for display purposes only.
#[derive(Debug, Default)]
enum DsmlScan {
    /// Between tags; whitespace is skipped, `<` opens a tag.
    #[default]
    Between,
    /// Accumulating a structural tag until `>`.
    Tag(Vec<u8>),
    /// Inside a parameter value.
    Value,
}

/// Per-tool-call display state (port of `agent_tool_visualizer`).
// The bool flags mirror the C state machine one-to-one; collapsing them into
// enums would obscure the correspondence with the reference implementation.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Default)]
struct ToolViz {
    active: bool,
    /// Whether the `🛠️ tool_calls` root line has been painted. Emitted at the
    /// first invoke rather than at the stanza opener, so a stanza that turns
    /// out to be malformed reports its error without a stray header above it.
    root_emitted: bool,
    tool_announced: bool,
    param_active: bool,
    at_line_start: bool,
    param_kind: ParamKind,
    tool_name: String,
    param_name: String,
    param_end_tail: Vec<u8>,
    /// The open parameter was spelled without the DSML marker, so its bare
    /// `</parameter>` ends the value here exactly as it does in the parser
    /// (`dsml::bare_open_is`).
    param_bare: bool,
    /// Qwen puts a newline between `<parameter=…>` and the value, and another
    /// before `</parameter>`; both are syntax, not content (`QwenParser`
    /// strips them from the parsed value). This suppresses the leading one so
    /// the banner does not open every parameter with a blank rail line.
    qwen_pending_lf: bool,
    /// Flint arguments already replayed into the banner for the current
    /// call (see `scan_flint_byte`).
    args_shown: usize,
    read_style: bool,
    read_prefix_rendered: bool,
    read_line_rendered: bool,
    read_path: String,
    read_start: String,
    read_max: String,
    read_whole: String,
    code_param_active: bool,
    /// Destination captured from a `write` call's path param, for the dim
    /// content-preview header.
    write_path: String,
    /// True when the current `write` streamed its `content` before its `path`,
    /// so the preview header could not name the file. The `└ N lines` summary
    /// is then held back to the end of the invoke, where the path is known,
    /// and carries it.
    write_pathless: bool,
    /// The held-back summary line count for a `write_pathless` preview.
    write_pending_summary: Option<usize>,
    /// True when the current `write` targets a file that does not yet exist:
    /// only then does the content stream as a dim preview (an overwrite is left
    /// to the post-edit diff card).
    write_is_create: bool,
    /// Content lines seen so far for the current create preview: full,
    /// newline-terminated lines. `write_partial_line` covers a final line
    /// with no trailing newline. Together they form the `└ N lines` summary.
    write_content_newlines: usize,
    /// True when the create body has emitted bytes on the current line that
    /// are not yet newline-terminated (a trailing partial line to count).
    write_partial_line: bool,
    /// True once the collapsed preview has emitted its `…` line, so the
    /// remaining body bytes are suppressed (they are still counted for the
    /// `└ N lines` summary). Only the banners-off preview collapses.
    write_truncated: bool,
}

impl ToolViz {
    const END_TAIL_CAP: usize = 64;
}

/// Snapshot of stream results after generation ends.
///
/// Returned by [`StreamRenderer::finished`].
#[derive(Debug, Clone, Copy)]
pub struct Finished<'a> {
    /// Executable tool calls completed by the DSML parser, in stream order.
    pub calls: &'a [ToolCall],
    /// Error message from malformed or misplaced DSML, if any.
    pub error: Option<&'a str>,
    /// True when a DSML marker was seen inside a `<think>` block.
    pub dsml_in_think: bool,
    /// True when a tool call was rejected for being inside `<think>`, so
    /// [`Self::error`] is about placement rather than syntax. Callers word the
    /// model-facing message from this — telling it the DSML was invalid when
    /// it was merely misplaced is a wild goose chase.
    pub in_think_rejected: bool,
    /// True when the stream ended with a `<think>` block still open — the model
    /// emitted a tool call mid-thought and stopped for the dispatch. The caller
    /// closes the block in the transcript before appending the tool result.
    pub ended_in_think: bool,
}

/// Streaming display state machine for assistant output.
///
/// Feed model text with [`push`](Self::push) and call
/// [`finish`](Self::finish) once when the stream ends. Ordinary prose passes
/// through to the sink; raw DSML is hidden and replaced by tool banners.
/// Partial `<｜DSML｜` prefixes are held back until disambiguated, then either
/// consumed (real tool call) or flushed verbatim (false alarm).
///
/// # Examples
///
/// ```no_run
/// use trace_stream::viz::{RenderSink, StreamRenderer};
///
/// struct Stdout;
/// impl RenderSink for Stdout {
///     fn visible_text(&mut self, t: &str) { print!("{t}"); }
///     fn think_text(&mut self, t: &str) { eprint!("{t}"); }
/// }
///
/// let mut sr = StreamRenderer::new(Stdout);
/// sr.push("Hello ");
/// sr.push("world");
/// sr.finish();
/// assert!(sr.finished().calls.is_empty());
/// ```
/// The active tool-call parser, one variant per dialect.
///
/// An enum rather than a trait object: the renderer needs a handful of small
/// accessors and no extensibility, and keeping it concrete means the DSML path
/// compiles to what it did before Qwen existed.
#[derive(Debug)]
enum Parser {
    Dsml(DsmlParser),
    Qwen(QwenParser),
    Gemma(GemmaParser),
    Flint(FlintParser),
}

impl Parser {
    /// A DSML parser for `syntax`.
    ///
    /// One parser type, two tag tables: the dialect must be handed through, or
    /// a V4.1 stanza reaches a parser scanning for V4 tags and every call is
    /// silently dropped.
    fn dsml(syntax: ToolSyntax) -> Self {
        Self::Dsml(DsmlParser::with_syntax(syntax))
    }

    fn state(&self) -> DsmlState {
        match self {
            Self::Dsml(p) => p.state(),
            Self::Qwen(p) => p.state(),
            Self::Gemma(p) => p.state(),
            Self::Flint(p) => p.state(),
        }
    }

    fn error(&self) -> &str {
        match self {
            Self::Dsml(p) => p.error(),
            // The DSML parser always has a message at `Error`; this one keeps
            // the same contract through a default rather than an unwrap.
            Self::Qwen(p) => p.error().unwrap_or("malformed Qwen tool call"),
            Self::Gemma(p) => p.error().unwrap_or("malformed Gemma tool call"),
            Self::Flint(p) => p.error().unwrap_or("malformed Flint tool call"),
        }
    }

    fn raw(&self) -> &[u8] {
        match self {
            Self::Dsml(p) => p.raw(),
            Self::Qwen(p) => p.raw(),
            Self::Gemma(p) => p.raw(),
            Self::Flint(p) => p.raw(),
        }
    }

    fn calls(&self) -> &[ToolCall] {
        match self {
            Self::Dsml(p) => p.calls(),
            Self::Qwen(p) => p.calls(),
            Self::Gemma(p) => p.calls(),
            Self::Flint(p) => p.calls(),
        }
    }

    fn pending_call(&self) -> Option<ToolCall> {
        match self {
            Self::Dsml(p) => p.pending_call(),
            Self::Qwen(p) => p.pending_call(),
            Self::Gemma(p) => p.pending_call(),
            Self::Flint(p) => p.pending_call(),
        }
    }

    fn param_close_prefix(&self) -> bool {
        match self {
            Self::Dsml(p) => p.param_close_prefix(),
            Self::Qwen(p) => p.param_close_prefix(),
            Self::Gemma(p) => p.param_close_prefix(),
            Self::Flint(p) => p.param_close_prefix(),
        }
    }

    fn feed(&mut self, bytes: impl AsRef<[u8]>) {
        match self {
            Self::Dsml(p) => p.feed(bytes),
            Self::Qwen(p) => p.feed(bytes),
            Self::Gemma(p) => p.feed(bytes),
            Self::Flint(p) => p.feed(bytes),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Dsml(p) => p.reset(),
            Self::Qwen(p) => p.reset(),
            Self::Gemma(p) => p.reset(),
            Self::Flint(p) => p.reset(),
        }
    }

    /// End of generation. Only the Qwen, Gemma and Flint dialects need
    /// telling: none has a terminator that ends a *run* of stanzas (see
    /// `QwenParser::finish`, `GemmaParser::finish`, `FlintParser::finish`).
    fn finish(&mut self) {
        match self {
            Self::Dsml(_) => {}
            Self::Qwen(p) => p.finish(),
            Self::Gemma(p) => p.finish(),
            Self::Flint(p) => p.finish(),
        }
    }

    /// Whether a Qwen, Gemma or Flint run has just closed a stanza and is
    /// waiting to learn if another follows (see
    /// `QwenParser::awaits_another_stanza`).
    fn awaits_another_stanza(&self) -> bool {
        match self {
            Self::Dsml(_) => false,
            Self::Qwen(p) => p.awaits_another_stanza(),
            Self::Gemma(p) => p.awaits_another_stanza(),
            Self::Flint(p) => p.awaits_another_stanza(),
        }
    }

    /// True when this parser reads the Qwen dialect.
    fn is_qwen(&self) -> bool {
        matches!(self, Self::Qwen(_))
    }

    /// True when this parser reads the Gemma dialect.
    fn is_gemma(&self) -> bool {
        matches!(self, Self::Gemma(_))
    }

    /// True when this parser reads the Flint dialect.
    fn is_flint(&self) -> bool {
        matches!(self, Self::Flint(_))
    }

    /// True when this parser reads a dialect with no DSML tag table.
    fn is_non_dsml(&self) -> bool {
        !matches!(self, Self::Dsml(_))
    }

    /// The canonical opener of the non-DSML dialect this parser reads, if any.
    fn non_dsml_start(&self) -> Option<&'static [u8]> {
        match self {
            Self::Dsml(_) => None,
            Self::Qwen(_) => Some(QWEN_START),
            Self::Gemma(_) => Some(GEMMA_START),
            Self::Flint(_) => Some(FLINT_START),
        }
    }

    /// The DSML dialect this parser is reading in, if it is a DSML parser.
    ///
    /// `None` for Qwen, Gemma and Flint, which are not DSML-shaped and have
    /// no tag table.
    fn dsml_syntax(&self) -> Option<ToolSyntax> {
        match self {
            Self::Dsml(p) => Some(p.syntax()),
            Self::Qwen(_) | Self::Gemma(_) | Self::Flint(_) => None,
        }
    }
}

// See ToolViz: the flags deliberately mirror the C state machine.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug)]
pub struct StreamRenderer<S> {
    sink: S,
    syntax: ToolSyntax,
    /// Whether the renderer recognizes Gemma's `<|tool_call>` opener: true
    /// when built for Gemma, or when a consumer that cannot know the dialect
    /// opts in ([`StreamRenderer::set_gemma_opener`]). Unlike `syntax`, it
    /// does not follow DSML adoption: a DSML or Qwen stream that spells the
    /// Gemma opener is quoting it, and must stream it as text.
    gemma_opener: bool,
    /// Whether `<tool_call>` opens a Flint stanza rather than a Qwen one:
    /// true only when built for Flint. The two dialects spell the opener
    /// identically, so this decides which one a stream adopts, and it never
    /// changes after construction.
    flint_opener: bool,
    /// Whether a Qwen stanza that fails at the byte after `<tool_call>` (no
    /// `<function=`) is re-read as Flint: for a consumer that cannot know the
    /// dialect and opts in ([`StreamRenderer::set_flint_sniffing`]).
    flint_sniffing: bool,
    parser: Parser,
    viz: ToolViz,
    scan: DsmlScan,
    in_think: bool,
    /// Inline code spans in the current thought; a `</think>` inside one is
    /// quoted text, not the control token.
    think_span: ThinkCodeSpan,
    dsml_active: bool,
    dsml_ignored: bool,
    /// Held-back bytes that may begin `<think>` / `</think>`.
    pending: Vec<u8>,
    /// Held-back bytes that may begin a DSML opening marker.
    dsml_start_tail: Vec<u8>,
    /// Set by [`Self::finish`]: the stream ended inside a tool-call stanza,
    /// or holding back the start of one. See [`Self::ended_mid_stanza`].
    ended_mid_stanza: bool,
    plain_dsml: MarkerDetector,
    think_dsml: MarkerDetector,
    /// Detects invented pseudo-tool markup (issue #51) in the answer region.
    pseudo_tool: PseudoToolDetector,
    dsml_in_think: bool,
    dsml_in_think_reported: bool,
    /// A `</think>` was consumed as parameter-value *content* while a stanza
    /// was open (see [`Self::think_close_is_control`]). Cleared when that
    /// stanza parses clean; if it instead dies malformed or is cut off, the
    /// token was almost certainly the real control token and
    /// [`Self::resolve_swallowed_think_close`] un-sticks `in_think`.
    think_close_swallowed: bool,
    /// A tool call was discarded *because* it sat inside `<think>`.
    ///
    /// Distinct from [`Self::dsml_in_think`], which only means the marker was
    /// seen there — that is also true when `engine.thinkingToolCalls` is on
    /// and the call was dispatched. Only this one means the model asked for a
    /// tool and got nothing, so only this one is worth telling it about.
    in_think_rejected: bool,
    /// The stream error came from the pseudo-tool detector, which by
    /// construction only fires in the answer region. It must outrank the
    /// in-think prohibition in [`Self::finished`]: the model's mistake was
    /// inventing markup after `</think>`, not calling a tool inside it.
    pseudo_tool_fired: bool,
    post_think_gap: bool,
    /// Error from DSML markup outside a valid stanza. Freezes further output
    /// only when [`Self::set_freeze_on_error`] opted in.
    stream_error: Option<String>,
    /// Whether an error freezes all further output (default false). See
    /// [`Self::set_freeze_on_error`].
    freeze_on_error: bool,
    last_output_newline: bool,
    /// Calls snapshotted at parser `Done`, surviving later parser resets.
    calls: Vec<ToolCall>,
    /// A stanza reached its stop token and was accepted (not discarded for
    /// sitting inside `<think>`). See [`StreamRenderer::tool_stanza_complete`].
    stanza_complete: bool,
    /// UTF-8 carry buffers so multi-byte characters split across pushes are
    /// never emitted partially.
    vis_carry: Vec<u8>,
    think_carry: Vec<u8>,
    /// Mid-stream tool preflight hook and its first failure, mirroring the
    /// C's `agent_stream_preflight_closed_param`: an `edit` call's `old`
    /// selector is validated the moment that parameter closes, so a doomed
    /// edit stops generation before `new` is streamed.
    preflight: Preflight,
    preflight_error: Option<String>,
    /// When false, tool-call visualization (banners, params, read/diff lines)
    /// is dropped — the DSML is still parsed and hidden, just not shown. Gated
    /// by `ui.showToolCalls`; defaults true so tests and callers that don't set
    /// it keep the banners. See [`StreamRenderer::set_show_tool_calls`].
    show_tool_calls: bool,
    /// When false, thinking text is parsed (so `<think>`/`</think>` still drive
    /// state) but never emitted to the sink. Gated by `ui.showThinking`;
    /// defaults true. See [`StreamRenderer::set_show_thinking`].
    show_thinking: bool,
    /// When true and thinking is hidden, the first sentence of each `<think>`
    /// block is still emitted, once, as a dim status line. See
    /// [`StreamRenderer::set_think_status`].
    think_status: bool,
    /// Hidden thinking bytes held back while waiting for the first sentence
    /// of the current block to complete.
    think_status_peek: Vec<u8>,
    /// Whether the current block's status line has been emitted (or given up
    /// on), so a block yields at most one line.
    think_status_done: bool,
    /// When false, the dim content preview a `write` of a new file streams is
    /// dropped too. Independent of `show_tool_calls` (the preview is normally
    /// kept even with banners off); defaults true. See
    /// [`StreamRenderer::set_show_write_preview`].
    show_write_preview: bool,
    /// When true, a DSML stanza opened inside `<think>` is parsed and dispatched
    /// like any other. Defaults **false**, which is strict `refs/ds4` parity:
    /// the stanza is discarded with a `[tool call ignored: ...]` notice.
    /// Production wires this from `engine.thinkingToolCalls`, which defaults
    /// off too, so callers and tests keep the C behavior unless they opt in.
    thinking_tool_calls: bool,
    /// When true, this renderer is replaying text that was already streamed
    /// (and diagnosed) once before, from a stored transcript. The pseudo-tool
    /// detector is a new addition on top of an existing replay path that
    /// discards `finished()`, so any error it raises can never reach the
    /// model; it would only double-log to disk and truncate the replayed
    /// text. Defaults false. See [`StreamRenderer::set_replay`].
    replay: bool,
}

/// Hook validating a partially-parsed tool call mid-stream.
type PreflightFn = Box<dyn FnMut(&ToolCall) -> Result<(), String>>;

#[derive(Default)]
struct Preflight(Option<PreflightFn>);

impl std::fmt::Debug for Preflight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.is_some() {
            "Preflight(set)"
        } else {
            "Preflight(unset)"
        })
    }
}

const DSML_START_TAIL_CAP: usize = 64;

impl<S: RenderSink> StreamRenderer<S> {
    /// Creates a renderer that writes rendered output to `sink`.
    pub fn new(sink: S) -> Self {
        Self::with_syntax(sink, ToolSyntax::Dsml)
    }

    /// Same, for a model that speaks a different tool-call dialect.
    #[must_use]
    pub fn with_syntax(sink: S, syntax: ToolSyntax) -> Self {
        Self {
            sink,
            syntax,
            gemma_opener: syntax == ToolSyntax::Gemma,
            flint_opener: matches!(syntax, ToolSyntax::Flint | ToolSyntax::Inkling),
            flint_sniffing: false,
            parser: Parser::dsml(syntax),
            viz: ToolViz::default(),
            scan: DsmlScan::Between,
            in_think: false,
            think_span: ThinkCodeSpan::default(),
            freeze_on_error: false,
            dsml_active: false,
            dsml_ignored: false,
            pending: Vec::new(),
            dsml_start_tail: Vec::new(),
            ended_mid_stanza: false,
            plain_dsml: MarkerDetector::default(),
            think_dsml: MarkerDetector::default(),
            pseudo_tool: PseudoToolDetector::default(),
            dsml_in_think: false,
            dsml_in_think_reported: false,
            think_close_swallowed: false,
            in_think_rejected: false,
            pseudo_tool_fired: false,
            post_think_gap: false,
            stream_error: None,
            last_output_newline: true,
            calls: Vec::new(),
            stanza_complete: false,
            vis_carry: Vec::new(),
            think_carry: Vec::new(),
            preflight: Preflight(None),
            preflight_error: None,
            show_tool_calls: true,
            show_thinking: true,
            think_status: false,
            think_status_peek: Vec::new(),
            think_status_done: false,
            show_write_preview: true,
            thinking_tool_calls: false,
            replay: false,
        }
    }

    /// Sets whether this renderer is replaying already-diagnosed text from a
    /// stored transcript (default false). Replayed text was already streamed
    /// and diagnosed the first time it was produced, so re-reporting it here
    /// would both double-log to `~/.plank/tool-call-errors.log` and truncate
    /// the rest of the replayed message via `stream_error`. Wire this at the
    /// replay construction site only; live generation must leave it false.
    pub fn set_replay(&mut self, replay: bool) {
        self.replay = replay;
    }

    /// Sets the tool names the pseudo-tool detector recognizes (default none).
    ///
    /// Production wires this from the live registry; with an empty list only
    /// the generic wrappers (`<tool_call>`, `<function_call>`, `<invoke `) are
    /// matched, which is what unit tests and echo paths get.
    pub fn set_tool_names(&mut self, names: Vec<String>) {
        self.pseudo_tool.set_tool_names(names);
    }

    /// Sets whether Gemma's `<|tool_call>` opener starts a call (default:
    /// only for a renderer built with [`ToolSyntax::Gemma`]).
    ///
    /// For a consumer that renders a stream without knowing which model
    /// wrote it, such as a debug console: with this on, a Gemma stanza is
    /// adopted at its opener the way DSML and Qwen stanzas already are. The
    /// price is that a DSML or Qwen stream quoting `<|tool_call>` in prose is
    /// read as a call. plank always knows the dialect and must leave it alone.
    pub fn set_gemma_opener(&mut self, on: bool) {
        self.gemma_opener = on;
    }

    /// Sets whether a `<tool_call>` stanza that is not Qwen is read as Flint
    /// (default false).
    ///
    /// Flint and Qwen spell the opener the same; a renderer that does not
    /// know which model wrote the stream (a debug console) adopts Qwen, and
    /// with this on, a stanza whose next bytes are not `<function=` restarts
    /// as Flint over the same bytes instead of failing as a malformed Qwen
    /// call. plank always knows the dialect and must leave it alone: on, a
    /// DSML model's stray `<tool_call>` text could parse as a Flint call.
    pub fn set_flint_sniffing(&mut self, on: bool) {
        self.flint_sniffing = on;
    }

    /// Sets whether tool-call visualization is shown (default true). Production
    /// wires this from `ui.showToolCalls`; when false the DSML is still parsed
    /// and hidden but no banner, param, read, or diff line is emitted.
    pub fn set_show_tool_calls(&mut self, show: bool) {
        self.show_tool_calls = show;
    }

    /// Sets whether thinking text is displayed (default true). Production wires
    /// this from `ui.showThinking`; when false the model still produces its
    /// thinking (and `<think>` tags still drive parser state) but none of it is
    /// emitted to the sink.
    pub fn set_show_thinking(&mut self, show: bool) {
        self.show_thinking = show;
    }

    /// Sets whether hidden thinking still yields a one-line status (default
    /// false). Only meaningful with `set_show_thinking(false)`: the first
    /// sentence of each `<think>` block — up to the first `.`, `!` or `?`
    /// followed by whitespace, or the first newline, capped at
    /// [`THINK_STATUS_CAP`] characters — is emitted once through
    /// [`RenderSink::visible_text`] as soon as it completes, so it is styled
    /// like an answer (bullet, indent, normal color) rather than as dim
    /// thinking: it stands in for the answer the user is not seeing. The
    /// model's own
    /// opening thought after a tool result is the best status line there is
    /// ("The test still fails on the second case."), and it costs no prompt
    /// text and no extra generation.
    pub fn set_think_status(&mut self, on: bool) {
        self.think_status = on;
    }

    /// Sets whether a new-file `write` streams its content as a dim preview
    /// (default true). `/init` turns it off together with the banners so the
    /// generated AGENTS.md draft never scrolls past.
    pub fn set_show_write_preview(&mut self, show: bool) {
        self.show_write_preview = show;
    }

    /// Sets whether a DSML error freezes all further output (default false).
    ///
    /// Opt-in, and deliberately so: freezing is only correct for a renderer
    /// whose life is one generation pass. plank builds one per pass, so the
    /// freeze keeps raw tool-call markup off the user's screen for the rest of
    /// a doomed stanza and ends with the pass. A renderer that outlives a pass
    /// -- the debug-console mirror keeps one per *connection*, fed a raw byte
    /// tee with no pass boundaries in it -- would instead discard every byte of
    /// every later pass, and the console window went dead after the first bad
    /// stanza while plank itself recovered normally. Defaulting to false means
    /// a consumer gets the safe behaviour without knowing this flag exists; the
    /// one consumer that wants the freeze asks for it.
    ///
    /// Independent of error *reporting*: [`Self::finished`]'s `error` is set
    /// either way.
    pub fn set_freeze_on_error(&mut self, freeze: bool) {
        self.freeze_on_error = freeze;
    }

    /// Sets whether tool calls emitted inside `<think></think>` are dispatched
    /// (default false = strict C parity). Production wires this from
    /// `engine.thinkingToolCalls`. When false an in-think stanza is discarded
    /// with a `[tool call ignored: ...]` notice, exactly as the C agent does.
    pub fn set_thinking_tool_calls(&mut self, allow: bool) {
        self.thinking_tool_calls = allow;
    }

    /// Installs the mid-stream preflight hook: called with the pending call
    /// each time an `edit` invoke's `old` parameter closes. A returned error
    /// records [`preflight_error`](Self::preflight_error); the caller is
    /// expected to stop generation and feed the error back to the model.
    pub fn set_preflight(&mut self, f: impl FnMut(&ToolCall) -> Result<(), String> + 'static) {
        self.preflight = Preflight(Some(Box::new(f)));
    }

    /// The first mid-stream preflight failure, if any (model-facing text).
    #[must_use]
    pub fn preflight_error(&self) -> Option<&str> {
        self.preflight_error.as_deref()
    }

    /// Records a failure raised outside the renderer, on the same channel a
    /// preflight failure uses, so the caller's existing "stop the engine and
    /// feed the error back to the model" path handles it. The first failure
    /// wins; later ones are ignored. Used by the turn loop's repetition guard.
    pub fn fail_preflight(&mut self, err: impl Into<String>) {
        if self.preflight_error.is_none() {
            self.preflight_error = Some(err.into());
        }
    }

    /// Starts the stream already inside a `<think>` block.
    ///
    /// Use when the chat template opened thinking in the prefill prefix, so the
    /// model streams thinking content before any `</think>` and without an
    /// opening tag of its own.
    pub fn begin_in_think(&mut self) {
        self.in_think = true;
        self.think_span.reset();
        self.think_status_reset();
    }

    /// Whether the stream is currently inside a `<think>` block.
    ///
    /// Read live, mid-generation, so the status bar can say the model is
    /// reasoning rather than answering; it is not a parse result and says
    /// nothing about whether the block will close cleanly.
    #[must_use]
    pub fn in_think(&self) -> bool {
        self.in_think
    }

    /// Feeds one streamed chunk of model output.
    pub fn push(&mut self, text: impl AsRef<str>) {
        self.stream_text(text.as_ref().as_bytes(), false);
    }

    /// Signals end of stream, flushing held-back bytes and open banners.
    ///
    /// An interrupted tool call is closed with a `[tool call interrupted]`
    /// status line; DSML seen inside thinking is reported as ignored.
    pub fn finish(&mut self) {
        // Read before the settle below erases it, as the C reads its
        // `partial_tool` before compacting (`worker_run_turn`). A one-byte
        // tail is a lone `<`, far likelier prose than a marker.
        self.ended_mid_stanza = self.dsml_active
            || self.dsml_start_tail.len() > 1
            || matches!(
                self.parser.state(),
                DsmlState::Structural | DsmlState::ParamValue
            );
        // A stanza still open at end of generation is settled before the
        // flush below, which would otherwise report it as interrupted. End of
        // generation is also what *completes* a Qwen stanza, so the parser is
        // told first.
        //
        // Guarded on a stanza still being open: both terminal arms of
        // `settle_parser_state` clear `dsml_active`, and the Done arm
        // *accumulates* into `self.calls`, so settling an already-settled
        // stanza here would dispatch every one of its calls twice.
        if self.dsml_active {
            self.parser.finish();
            self.settle_parser_state();
        }
        self.stream_text(b"", true);
        self.flush_carry();
        self.flush_pseudo_tool();
        // A block cut off before its first sentence ended still shows what
        // there was of it.
        self.think_status_flush(true);
    }

    /// The tool-call dialect this renderer was built for.
    ///
    /// Callers that shape the model-visible error for a failed pass need it,
    /// and reading it back off the renderer beats threading it separately —
    /// the renderer is already the thing that knows.
    #[must_use]
    pub fn syntax(&self) -> ToolSyntax {
        self.syntax
    }

    /// Results after the stream ends: completed calls and error state.
    ///
    /// A stream that ends mid-stanza (parser still structural or inside a
    /// parameter value) reports `incomplete DSML tool call`, like the C's
    /// worker loop; callers must check user interruption first, since an
    /// interrupted stanza is not a model error.
    #[must_use]
    pub fn finished(&self) -> Finished<'_> {
        // A call inside `<think>` is *misplaced*, not malformed, and that is
        // what the model needs to hear: the parser's own verdict on the
        // discarded stanza ("incomplete DSML tool call", say) would send it
        // rewriting syntax that was never wrong. `dsml_ignored` covers a
        // stanza still open when the stream ended; `in_think_rejected` covers
        // one that completed and was thrown away. Mirrors the C worker loop
        // (`ds4_agent.c:7853`), which likewise overwrites the parse error.
        //
        // The one exception is a pseudo-tool hit: it can only be raised in the
        // answer region, after `</think>`, so overwriting it with the
        // prohibition would tell the model to move a call it never made there.
        // A stanza leaked from thinking *and* invented markup in the answer is
        // exactly the reported case, and the answer-region mistake is the one
        // the model must fix.
        let in_think = (self.in_think_rejected || self.dsml_ignored) && !self.pseudo_tool_fired;
        let error = self
            .stream_error
            .as_deref()
            .filter(|_| !in_think)
            .or_else(|| in_think.then_some(IN_THINK_PROHIBITION))
            .or_else(|| (self.parser.state() == DsmlState::Error).then(|| self.parser.error()))
            .or_else(|| {
                matches!(
                    self.parser.state(),
                    DsmlState::Structural | DsmlState::ParamValue
                )
                // Named for the dialect in force: telling a Qwen model its
                // "DSML" was incomplete, and handing it DSML to copy, is not a
                // hypothetical — it is what a recorded session did.
                .then_some(if self.parser.is_non_dsml() {
                    "incomplete tool call"
                } else {
                    "incomplete DSML tool call"
                })
            });
        Finished {
            calls: &self.calls,
            error,
            dsml_in_think: self.dsml_in_think,
            in_think_rejected: in_think,
            ended_in_think: self.in_think,
        }
    }

    /// True while the sampler should run greedy (argmax), mirroring
    /// `agent_stream_wants_greedy_sampling`: inside a tool-call stanza's
    /// structural markup, while a parameter close tag is streaming, or once
    /// the start detector holds a DSML-shaped prefix longer than one byte.
    /// Derived purely from per-round parser state, so EOS, errors, or the
    /// next turn can never leave sampling stuck greedy.
    #[must_use]
    pub fn wants_greedy_sampling(&self) -> bool {
        if matches!(self.parser.state(), DsmlState::Error | DsmlState::Done) {
            return false;
        }
        // A single '<' is too common in prose/code to justify forcing argmax;
        // a longer held-back prefix is specifically DSML-shaped.
        if self.dsml_start_tail.len() > 1 {
            return true;
        }
        if !self.dsml_active {
            return false;
        }
        match self.parser.state() {
            DsmlState::Structural => true,
            DsmlState::ParamValue => self.parser.param_close_prefix(),
            _ => false,
        }
    }

    /// True when the stream ended inside a tool-call stanza, or holding back
    /// what looked like the start of one, as of [`Self::finish`].
    ///
    /// A pass cut off by the context window in that state produced no call
    /// that ran, only partial arguments; the caller drops them rather than
    /// reporting a malformed call (upstream ds4 `e33a5b2`).
    #[must_use]
    pub fn ended_mid_stanza(&self) -> bool {
        self.ended_mid_stanza
    }

    /// True once a tool-call stanza has reached its stop token and been
    /// accepted, mirroring the C worker's `stop_block` at `AGENT_DSML_DONE`
    /// (`ds4_agent.c`): the turn's useful output is over, so the caller stops
    /// the pass rather than letting the model sample past a call it already
    /// finished. Everything after the close is waste at best — in ~0.6% of
    /// recorded stanzas the model went on to emit a *second* block, whose
    /// calls then had nowhere to go.
    ///
    /// False for a stanza discarded for sitting inside `<think>`: the model
    /// gets an error and has to try again, so the pass must run on.
    #[must_use]
    pub fn tool_stanza_complete(&self) -> bool {
        self.stanza_complete
    }

    /// Borrows the underlying sink.
    pub fn sink(&self) -> &S {
        &self.sink
    }

    /// Mutable access to the sink, for callers that must drain it mid-stream.
    pub fn sink_mut(&mut self) -> &mut S {
        &mut self.sink
    }

    /// Consumes the renderer, returning the sink.
    pub fn into_sink(self) -> S {
        self.sink
    }

    // ---- output helpers -------------------------------------------------

    fn flush_stream(sink_write: impl FnOnce(&mut S, &str), sink: &mut S, carry: &mut Vec<u8>) {
        if carry.is_empty() {
            return;
        }
        match std::str::from_utf8(carry) {
            Ok(s) => {
                sink_write(sink, s);
                carry.clear();
            }
            Err(e) if e.error_len().is_none() && e.valid_up_to() > 0 => {
                let tail = carry.split_off(e.valid_up_to());
                // The prefix is valid UTF-8 by construction.
                sink_write(sink, std::str::from_utf8(carry).unwrap_or_default());
                *carry = tail;
            }
            Err(e) if e.error_len().is_none() => {}
            Err(_) => {
                let s = String::from_utf8_lossy(carry).into_owned();
                sink_write(sink, &s);
                carry.clear();
            }
        }
    }

    fn emit_visible_bytes(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        // Tool-call visualization goes through the tool_text channel (that is
        // what `self.viz.active` selects below). When banners are off, drop it
        // entirely — parsing and DSML hiding are unaffected.
        if self.viz.active && !self.show_tool_calls {
            return;
        }
        self.last_output_newline = bytes.last() == Some(&b'\n');
        self.vis_carry.extend_from_slice(bytes);
        let write = if self.viz.active {
            S::tool_text as fn(&mut S, &str)
        } else {
            S::visible_text
        };
        Self::flush_stream(write, &mut self.sink, &mut self.vis_carry);
    }

    /// A new `<think>` block: its status line is not out yet.
    fn think_status_reset(&mut self) {
        self.think_status_peek.clear();
        self.think_status_done = false;
    }

    /// Emits the current block's status line if its first sentence is
    /// complete (or `force`, at block end or stream end), then marks the block
    /// done so it never emits twice.
    fn think_status_flush(&mut self, force: bool) {
        if !self.think_status || self.think_status_done || self.show_thinking {
            return;
        }
        let text = String::from_utf8_lossy(&self.think_status_peek);
        let Some(line) = first_sentence(text.trim_start(), force) else {
            return;
        };
        self.think_status_done = true;
        self.think_status_peek.clear();
        if line.is_empty() {
            return;
        }
        self.viz_newline_if_open();
        // Bold, so the line reads as a title over the answer that follows
        // rather than as a stray first paragraph of it. Visible text is
        // markdown on every front end, so the emphasis is spelled as such.
        self.sink.visible_text(&format!("**{line}**\n"));
        self.last_output_newline = true;
    }

    fn emit_think_bytes(&mut self, bytes: &[u8]) {
        if !self.show_thinking {
            if self.think_status && !self.think_status_done {
                self.think_status_peek.extend_from_slice(bytes);
                self.think_status_flush(false);
            }
            return;
        }
        self.think_carry.extend_from_slice(bytes);
        Self::flush_stream(S::think_text, &mut self.sink, &mut self.think_carry);
    }

    /// Emits `write`-preview bytes in the thinking (dim) color. Independent of
    /// `show_tool_calls` and `show_thinking`, so a write's content is always
    /// visible as a dim preview of what is being saved — unless
    /// `show_write_preview` is off.
    fn emit_preview_bytes(&mut self, bytes: &[u8]) {
        if bytes.is_empty() || !self.show_write_preview {
            return;
        }
        self.last_output_newline = bytes.last() == Some(&b'\n');
        self.think_carry.extend_from_slice(bytes);
        Self::flush_stream(S::think_text, &mut self.sink, &mut self.think_carry);
    }

    fn viz_preview_puts(&mut self, s: &str) {
        self.emit_preview_bytes(s.as_bytes());
    }

    /// True while streaming the `write` tool's content body, which renders as a
    /// dim preview rather than through the normal (banner-gated) channel.
    fn viz_is_write_preview(&self) -> bool {
        self.viz.tool_name == "write" && self.viz.param_kind == ParamKind::Content
    }

    fn flush_carry(&mut self) {
        for (write, carry) in [
            (S::visible_text as fn(&mut S, &str), &mut self.vis_carry),
            (S::think_text, &mut self.think_carry),
        ] {
            if !carry.is_empty() {
                let s = String::from_utf8_lossy(carry).into_owned();
                write(&mut self.sink, &s);
                carry.clear();
            }
        }
    }

    /// Routes one ordinary output byte to the visible or think stream.
    fn write_char(&mut self, c: u8) {
        if self.in_think {
            self.emit_think_bytes(&[c]);
        } else {
            self.emit_visible_bytes(&[c]);
        }
    }

    fn viz_puts(&mut self, s: &str) {
        self.emit_visible_bytes(s.as_bytes());
    }

    /// Emits an error banner through the sink's red-styled channel.
    fn viz_error_puts(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        self.last_output_newline = s.ends_with('\n');
        self.sink.error_text(s);
    }

    fn viz_newline_if_open(&mut self) {
        if !self.last_output_newline {
            self.viz_puts("\n");
        }
    }

    // ---- tool visualizer -------------------------------------------------

    fn viz_start(&mut self) {
        let line_open = !self.last_output_newline;
        self.viz = ToolViz {
            active: true,
            at_line_start: true,
            ..ToolViz::default()
        };
        self.scan = DsmlScan::Between;
        if line_open {
            self.viz_puts("\n");
        }
    }

    /// Starts a tool line under the root: indent, then the tool's emoji.
    fn viz_line_prefix(&mut self) {
        self.viz_newline_if_open();
        let emoji = tool_emoji(&self.viz.tool_name);
        self.viz_puts(&format!("{TOOL_INDENT}{emoji} "));
        self.viz.at_line_start = false;
    }

    fn viz_tool(&mut self, name: &str) {
        if self.viz.tool_announced && self.viz.tool_name == name {
            return;
        }
        if self.viz.tool_announced {
            self.viz_newline_if_open();
        }
        self.viz.tool_name = name.to_string();
        self.viz.tool_announced = true;
        self.viz.read_style = name == "read";
        if !self.viz.root_emitted {
            self.viz.root_emitted = true;
            self.viz_newline_if_open();
            self.viz_puts("🛠️ tool_calls\n");
            self.viz.at_line_start = true;
        }
        self.viz_line_prefix();
        if self.viz.read_style {
            self.viz_puts("read\n");
            self.viz_puts(TREE_BRANCH);
            self.viz_puts("Reading ");
            self.viz.read_prefix_rendered = true;
            return;
        }
        let owned = name.to_string();
        self.viz_puts(&owned);
        self.viz_puts("\n");
        self.viz.at_line_start = true;
    }

    fn viz_read_value_byte(&mut self, c: u8) {
        let field = match self.viz.param_name.as_str() {
            "path" => &mut self.viz.read_path,
            "start_line" => &mut self.viz.read_start,
            "max_lines" => &mut self.viz.read_max,
            "whole" => &mut self.viz.read_whole,
            _ => return,
        };
        field.push(c as char);
        if self.viz.param_name == "path" && self.viz.read_prefix_rendered {
            self.emit_visible_bytes(&[c]);
        }
    }

    /// Renders the one-line read banner, e.g. "Reading src/x.rs 1:500...".
    fn viz_render_read(&mut self) {
        if !self.viz.read_style || self.viz.read_line_rendered {
            return;
        }
        if !self.viz.read_prefix_rendered {
            self.viz_line_prefix();
            self.viz_puts("read\n");
            self.viz_puts(TREE_BRANCH);
            self.viz_puts("Reading ");
            let path = if self.viz.read_path.is_empty() {
                "<unknown>".to_string()
            } else {
                self.viz.read_path.clone()
            };
            self.viz_puts(&path);
        } else if self.viz.read_path.is_empty() {
            self.viz_puts("<unknown>");
        }
        let whole = parse_bool_default(&self.viz.read_whole, false);
        let range = if whole && (self.viz.read_start.is_empty() || self.viz.read_start == "1") {
            " (whole file)".to_string()
        } else if whole {
            format!(" {}:EOF", self.viz.read_start)
        } else {
            let start = if self.viz.read_start.is_empty() {
                "1"
            } else {
                &self.viz.read_start
            };
            let max = if self.viz.read_max.is_empty() {
                "500"
            } else {
                &self.viz.read_max
            };
            format!(" {start}:{max}")
        };
        self.viz_puts(&range);
        self.viz_puts("...\n");
        self.viz.read_line_rendered = true;
    }

    fn viz_param_is_code_body(&self) -> bool {
        match self.viz.tool_name.as_str() {
            "write" => self.viz.param_kind == ParamKind::Content,
            "edit" => matches!(
                self.viz.param_kind,
                ParamKind::DiffOld | ParamKind::DiffNew | ParamKind::Content
            ),
            _ => false,
        }
    }

    /// Emits the diff line prefix ("- " / "+ ") at the start of a code line.
    fn viz_code_prefix(&mut self) {
        if !self.viz.at_line_start {
            return;
        }
        if !self.viz_is_write_preview() {
            self.viz_puts(TREE_RAIL);
            self.viz.at_line_start = false;
        }
        if let Some(prefix) = diff_prefix(self.viz.param_kind) {
            self.viz_puts(prefix);
            self.viz.at_line_start = false;
        }
    }

    fn viz_code_begin(&mut self) {
        self.viz.code_param_active = true;
        if matches!(self.viz.param_kind, ParamKind::DiffOld | ParamKind::DiffNew) {
            self.viz_code_prefix();
        }
    }

    fn viz_code_end(&mut self) {
        if !self.viz.code_param_active {
            return;
        }
        self.viz.code_param_active = false;
        self.viz.at_line_start = true;
    }

    fn viz_code_byte(&mut self, c: u8) {
        // A new file's body streams as a dim preview; an overwrite's body is
        // dropped here (the post-edit diff card shows it).
        if self.viz_is_write_preview() {
            if self.viz.write_is_create {
                if self.show_tool_calls {
                    // Banners on: the 🛠️ banner is the header, so stream the
                    // whole body flush as before.
                    self.emit_preview_bytes(&[c]);
                } else {
                    // Banners off: the `● Writing …` header owns this block, so
                    // indent the body two columns and collapse it after
                    // `WRITE_PREVIEW_MAX_LINES` lines behind a single `…`.
                    self.viz_write_preview_body_byte(c);
                }
                if c == b'\n' {
                    self.viz.write_content_newlines += 1;
                    self.viz.write_partial_line = false;
                    // Past the cap, tick the live counter after each full line.
                    if self.viz.write_truncated && !self.show_tool_calls {
                        self.viz_write_preview_tick();
                    }
                } else {
                    self.viz.write_partial_line = true;
                }
            }
            self.viz.at_line_start = c == b'\n';
            return;
        }
        self.viz_code_prefix();
        self.emit_visible_bytes(&[c]);
        self.viz.at_line_start = c == b'\n';
    }

    /// Emits one body byte of the banners-off `write` preview: the first
    /// [`WRITE_PREVIEW_MAX_LINES`] lines are shown indented two columns; once
    /// the body runs past that, a live `… N lines` line stands in for the rest
    /// and further bytes are dropped (the caller still counts them, both for
    /// the live tick and the final summary).
    fn viz_write_preview_body_byte(&mut self, c: u8) {
        if self.viz.write_truncated {
            return;
        }
        if self.viz.write_content_newlines >= WRITE_PREVIEW_MAX_LINES {
            // We have entered the first line past the cap: collapse the rest
            // behind the live counter, which the caller updates per line.
            self.viz.write_truncated = true;
            self.viz_write_preview_tick();
            return;
        }
        if self.viz.at_line_start && c != b'\n' {
            self.viz_preview_puts("  ");
        }
        self.emit_preview_bytes(&[c]);
    }

    /// Updates the collapsed preview's live `… N lines` line in place, where
    /// `N` is the number of body lines seen so far. Sinks that cannot rewrite a
    /// line ignore it.
    fn viz_write_preview_tick(&mut self) {
        // Gated with the rest of the preview: `/init` turns the whole preview
        // off, and the transient line must go with it.
        if !self.show_write_preview {
            return;
        }
        let n = self.viz.write_content_newlines;
        let unit = if n == 1 { "line" } else { "lines" };
        self.flush_carry();
        self.sink.preview_status(Some(&format!("  … {n} {unit}")));
    }

    fn viz_param_begin(&mut self, name: &str) {
        self.viz.param_name = name.to_string();
        self.viz.param_kind = param_kind_for(&self.viz.tool_name, name);
        self.viz.param_active = true;
        self.viz.param_end_tail.clear();
        self.viz.param_bare = false;

        if self.viz.read_style {
            return;
        }
        match self.viz.param_kind {
            ParamKind::DiffOld | ParamKind::DiffNew => {
                self.viz_newline_if_open();
                self.viz_puts(&format!("{TREE_BRANCH}{name} ─\n"));
                self.viz.at_line_start = true;
                self.viz_code_begin();
            }
            ParamKind::Content => {
                self.viz_newline_if_open();
                if self.viz.tool_name == "write" {
                    // Stream the content as a dim preview only for a new file;
                    // an overwrite is shown by the post-edit diff card instead.
                    self.viz.write_is_create = !std::path::Path::new(&self.viz.write_path).exists();
                    // A dim header names the file for the content preview. Only
                    // when the banner is off, else the banner already shows it.
                    if self.viz.write_is_create && !self.show_tool_calls {
                        // The path param usually precedes content. When the
                        // model orders them the other way the destination is
                        // simply not known yet: say "Writing" and let the
                        // closing summary name the file, never a placeholder.
                        if self.viz.write_path.is_empty() {
                            self.viz.write_pathless = true;
                            self.viz_preview_puts("● Writing\n");
                        } else {
                            let path = if let Ok(cwd) = std::env::current_dir() {
                                repo_relative(&self.viz.write_path, &cwd)
                            } else {
                                self.viz.write_path.clone()
                            };
                            self.viz_preview_puts(&format!("● Writing {path}\n"));
                        }
                    }
                } else {
                    self.viz_puts(&format!("{TREE_BRANCH}{name} ─\n"));
                }
                self.viz.at_line_start = true;
                if self.viz_param_is_code_body() {
                    self.viz_code_begin();
                }
            }
            ParamKind::BashCommand | ParamKind::Normal | ParamKind::Path => {
                self.viz_newline_if_open();
                self.viz_puts(&format!("{TREE_BRANCH}{name} ─ "));
                self.viz.at_line_start = false;
            }
        }
    }

    fn viz_param_end(&mut self) {
        // A create's content just finished: append the line-count summary on
        // the same dim preview channel, on its own line.
        if self.viz.tool_name == "write"
            && self.viz.param_kind == ParamKind::Content
            && self.viz.write_is_create
        {
            let n = self.viz.write_content_newlines + usize::from(self.viz.write_partial_line);
            let unit = if n == 1 { "line" } else { "lines" };
            if self.viz.write_truncated {
                // The collapsed body had a live `… N lines` line. Drop it and
                // land the permanent `└ N lines` summary in its place. Gated
                // with the preview: `/init` shows neither, so there is no
                // transient line to clear.
                if self.show_write_preview {
                    self.flush_carry();
                    self.sink.preview_status(None);
                }
            } else if !self.viz.at_line_start {
                self.viz_preview_puts("\n");
            }
            if self.viz.write_pathless {
                // The path is still unstreamed: hold the summary for the end
                // of the invoke, where it can name the file.
                self.viz.write_pending_summary = Some(n);
            } else {
                self.viz_preview_puts(&format!("  └ {n} {unit}\n"));
            }
        }
        self.viz.param_end_tail.clear();
        if self.viz.code_param_active {
            self.viz_code_end();
        }
        if !self.viz.read_style {
            self.viz_newline_if_open();
            self.viz.at_line_start = true;
        }
        self.viz.param_active = false;
        self.viz.param_name.clear();
        self.scan = DsmlScan::Between;
    }

    fn viz_param_raw_byte(&mut self, c: u8) {
        if self.viz.read_style {
            self.viz_read_value_byte(c);
            return;
        }
        if self.viz.code_param_active {
            self.viz_code_byte(c);
            return;
        }
        if matches!(self.viz.param_kind, ParamKind::DiffOld | ParamKind::DiffNew) {
            self.viz_code_begin();
            self.viz_code_byte(c);
            return;
        }
        // Capture the write destination for the content-preview header.
        if self.viz.tool_name == "write" && self.viz.param_kind == ParamKind::Path {
            self.viz.write_path.push(c as char);
        }
        if self.viz.at_line_start && c != b'\n' {
            self.viz_puts(TREE_RAIL);
        }
        self.emit_visible_bytes(&[c]);
        self.viz.at_line_start = c == b'\n';
    }

    /// Streams one parameter value byte, hiding partial close-tag tails.
    ///
    /// The visualizer must not wait for the whole parameter: large write/edit
    /// contents should show progress while still detecting the closing tag.
    fn viz_param_value_byte(&mut self, c: u8) {
        let qwen = self.parser.is_qwen();
        // The newline that opens a Qwen value is syntax; drop exactly one.
        if qwen && self.viz.qwen_pending_lf {
            self.viz.qwen_pending_lf = false;
            if c == b'\n' {
                return;
            }
        }
        // Qwen's close tag is preceded by a newline that is syntax too, so the
        // hold has to start one byte earlier than DSML's bare `<`.
        let holds = if qwen { c == b'\n' } else { c == b'<' };
        if !self.viz.param_end_tail.is_empty() || holds {
            if self.viz.param_end_tail.len() == ToolViz::END_TAIL_CAP {
                let held = std::mem::take(&mut self.viz.param_end_tail);
                for b in held {
                    self.viz_param_raw_byte(b);
                }
                if !holds {
                    self.viz_param_raw_byte(c);
                    return;
                }
            }
            self.viz.param_end_tail.push(c);
            let mut complete = false;
            let is_close_tail = if qwen {
                qwen_param_close_tail(&self.viz.param_end_tail, &mut complete)
            } else {
                // Only the DSML branch has tag names to match; asking for them
                // on a Qwen stanza is what used to reach `dsml_tag_names` with
                // `ToolSyntax::Qwen` and abort the render.
                let (_, param_name) = self.dsml_tag_names();
                let tail = &self.viz.param_end_tail;
                parameter_close_tail(tail, param_name, &mut complete)
                    || (self.viz.param_bare && {
                        complete = bare_close_at(tail, param_name) == Some(tail.len());
                        complete || bare_close_partial(tail, param_name)
                    })
            };
            if is_close_tail {
                if complete {
                    self.viz_param_end();
                }
                return;
            }
            let held = std::mem::take(&mut self.viz.param_end_tail);
            for b in held {
                self.viz_param_raw_byte(b);
            }
            return;
        }
        self.viz_param_raw_byte(c);
    }

    /// Called when an invoke closes: flush the read banner, reset announce.
    fn viz_invoke_end(&mut self) {
        if !self.viz.tool_announced || self.viz.param_active {
            return;
        }
        self.viz_render_read();
        self.viz_newline_if_open();
        self.viz.read_style = false;
        self.viz.read_prefix_rendered = false;
        self.viz.read_line_rendered = false;
        self.viz.read_path.clear();
        self.viz.read_start.clear();
        self.viz.read_max.clear();
        self.viz.read_whole.clear();
        self.viz.write_content_newlines = 0;
        self.viz.write_partial_line = false;
        self.viz.write_truncated = false;
        if let Some(n) = self.viz.write_pending_summary.take() {
            let unit = if n == 1 { "line" } else { "lines" };
            let path = if self.viz.write_path.is_empty() {
                String::new()
            } else if let Ok(cwd) = std::env::current_dir() {
                repo_relative(&self.viz.write_path, &cwd)
            } else {
                self.viz.write_path.clone()
            };
            if path.is_empty() {
                self.viz_preview_puts(&format!("  └ {n} {unit}\n"));
            } else {
                self.viz_preview_puts(&format!("  └ {n} {unit} · {path}\n"));
            }
        }
        self.viz.write_pathless = false;
        self.viz.write_path.clear();
        self.viz.tool_announced = false;
    }

    fn viz_finish(&mut self, status: Option<&str>) {
        if !self.viz.active {
            return;
        }
        if self.viz.param_active {
            self.viz_param_end();
        }
        if status.is_none() {
            self.viz_render_read();
        }
        if let Some(status) = status {
            self.viz_newline_if_open();
            let owned = status.to_string();
            self.viz_error_puts(&owned);
        }
        self.viz_newline_if_open();
        self.viz.active = false;
    }

    /// Suppresses the rejected stanza's on-screen rendering: only the red
    /// `[invalid tool call: ...]` banner (which names the offending tag) is
    /// shown, never the raw DSML bytes. The full raw output still reaches the
    /// transcript, so failures stay debuggable there.
    fn viz_drop_invalid_dsml(&mut self) {
        if !self.viz.active {
            return;
        }
        if self.viz.param_active {
            self.viz.param_active = false;
            self.viz.param_end_tail.clear();
            self.viz.param_name.clear();
        }
        self.viz_newline_if_open();
    }

    // ---- DSML scanning ----------------------------------------------------

    /// Mirrors parser progress into the visualizer from the raw byte stream.
    fn scan_dsml_byte(&mut self, c: u8) {
        if self.parser.is_gemma() {
            self.scan_gemma_byte(c);
            return;
        }
        if self.parser.is_flint() {
            self.scan_flint_byte(c);
            return;
        }
        match &mut self.scan {
            DsmlScan::Between => {
                if c == b'<' {
                    self.scan = DsmlScan::Tag(vec![c]);
                }
            }
            DsmlScan::Tag(tag) => {
                tag.push(c);
                if c == b'>' {
                    let tag = std::mem::take(tag);
                    self.scan = DsmlScan::Between;
                    self.scan_dsml_tag(&tag);
                }
            }
            DsmlScan::Value => self.viz_param_value_byte(c),
        }
    }

    /// The Gemma dialect's display scan.
    ///
    /// Gemma has no inner tags to scan: the name sits between `call:` and
    /// `{`, and values are delimited by `<|"|>` rather than tagged. So the
    /// banner is driven off the parser instead — the tool line when the `{`
    /// that ends the name arrives (named by `pending_call`), and the
    /// parameters, replayed through the same `viz_param_*` path the other
    /// dialects stream through, once the stanza closes and its values are
    /// final. Values therefore appear at stanza close rather than live.
    ///
    /// A stanza whose rendering started late — opened inside `<think>`, shown
    /// once `</think>` arrived — may have passed its `{` unseen, so a close
    /// with no banner yet announces the tool from the finished call.
    fn scan_gemma_byte(&mut self, c: u8) {
        let done = self.parser.state() == DsmlState::Done;
        if !self.viz.tool_announced {
            if c == b'{'
                && let Some(call) = self.parser.pending_call()
            {
                self.viz_tool(&call.name);
            } else if done && let Some(call) = self.parser.calls().last() {
                let name = call.name.clone();
                self.viz_tool(&name);
            }
        }
        if !done {
            return;
        }
        if let Some(call) = self.parser.calls().last().cloned() {
            for arg in &call.args {
                self.viz_param_begin(&arg.name);
                for &b in arg.value.as_bytes() {
                    self.viz_param_raw_byte(b);
                }
                self.viz_param_end();
            }
        }
        self.viz_invoke_end();
    }

    /// The Flint dialect's display scan.
    ///
    /// Flint's tags are fixed (`<arg_key>`, `<arg_value>`) and its values are
    /// raw, so like Gemma's scan this one is driven off the parser rather
    /// than off tags. Every tag ends in `>`, and only a `>` can settle
    /// something new: the `<arg_key>` that makes the tool name final, or the
    /// `</arg_value>` that completes an argument. On each one the banner
    /// catches up with what `pending_call` reports — the tool line, then each
    /// argument not yet shown, replayed through the same `viz_param_*` path
    /// the other dialects stream through. Arguments therefore appear as each
    /// one completes rather than byte by byte.
    ///
    /// A stanza whose rendering started late (opened inside `<think>`, shown
    /// once `</think>` arrived) catches up the same way at its next `>`.
    fn scan_flint_byte(&mut self, c: u8) {
        let done = self.parser.state() == DsmlState::Done;
        if c != b'>' && !done {
            return;
        }
        let call = if done {
            self.parser.calls().last().cloned()
        } else {
            self.parser.pending_call()
        };
        let Some(call) = call else {
            return;
        };
        if !self.viz.tool_announced {
            self.viz_tool(&call.name);
            self.viz.args_shown = 0;
        }
        for arg in call.args.iter().skip(self.viz.args_shown) {
            self.viz_param_begin(&arg.name);
            for &b in arg.value.as_bytes() {
                self.viz_param_raw_byte(b);
            }
            self.viz_param_end();
        }
        self.viz.args_shown = call.args.len();
        if done {
            self.viz_invoke_end();
        }
    }

    /// The dialect's inner tag names for the display scan.
    ///
    /// V4 and V4.1 spell `invoke` and `parameter` differently (V4.1 carries a
    /// leading space), and the banner scan matches them by name.
    fn dsml_tag_names(&self) -> (&'static str, &'static str) {
        let tags = self.dsml_tags_or_v4();
        (tags.invoke_name, tags.param_name)
    }

    /// This renderer's DSML tag table, falling back to V4's.
    ///
    /// Every caller sits behind an `is_qwen` check, so the fallback is
    /// unreachable by construction — but `ToolSyntax::Qwen` became reachable
    /// here the moment the model family started selecting the dialect, and
    /// these paths are driven by model bytes. A wrong banner is recoverable;
    /// aborting the render mid-stanza is not, so this cannot be an `expect`.
    fn dsml_tags_or_v4(&self) -> crate::syntax::DsmlTags {
        self.syntax.dsml_tags().unwrap_or_else(|| {
            ToolSyntax::Dsml
                .dsml_tags()
                .expect("Dsml is a DSML dialect")
        })
    }

    /// The Qwen dialect's display scan.
    ///
    /// Its tags carry the name in the tag itself (`<function=read>`) rather
    /// than in a `name` attribute, so none of the DSML tag matching applies.
    fn scan_qwen_tag(&mut self, tag: &str) {
        let Some(body) = tag.strip_prefix('<').and_then(|t| t.strip_suffix('>')) else {
            return;
        };
        if body == "/function" {
            self.viz_invoke_end();
        } else if let Some(name) = body.strip_prefix("function=") {
            self.viz_tool(name);
        } else if let Some(name) = body.strip_prefix("parameter=") {
            self.viz_param_begin(name);
            self.viz.qwen_pending_lf = true;
            self.scan = DsmlScan::Value;
        }
        // `<tool_call>` and `</tool_call>` bound the stanza and have no banner
        // of their own; anything else is malformed, and the strict parser is
        // what reports it.
    }

    fn scan_dsml_tag(&mut self, tag: &[u8]) {
        let tag = String::from_utf8_lossy(tag).into_owned();
        if self.parser.is_qwen() {
            self.scan_qwen_tag(&tag);
            return;
        }
        let b = tag.as_bytes();
        let (invoke_name, param_name) = self.dsml_tag_names();
        // The marker-less spellings sit beside the marked ones because the
        // parser accepts them inside an open stanza (`dsml::bare_open_is`);
        // without them here a decayed call would run with no banner.
        if tag_prefix_len(b, true, invoke_name).is_some() || bare_close_at(b, invoke_name).is_some()
        {
            self.viz_invoke_end();
        } else if tag_prefix_len(b, false, invoke_name).is_some() || bare_open_is(&tag, invoke_name)
        {
            let name = parse_attr(&tag, "name").unwrap_or_else(|| "tool".to_string());
            self.viz_tool(&name);
        } else if (tag_prefix_len(b, false, param_name).is_some() || bare_open_is(&tag, param_name))
            && let Some(name) = parse_attr(&tag, "name")
        {
            self.viz_param_begin(&name);
            self.viz.param_bare = bare_open_is(&tag, param_name);
            self.scan = DsmlScan::Value;
        } else if parse_attr(&tag, "name").is_none()
            && let Some(elem) = crate::dsml::element_name(&tag)
        {
            // The two shorthand forms the parser accepts, told apart the same
            // way it tells them apart: before an invoke is open a bare element
            // names the tool, inside one it names a parameter. `tool_announced`
            // is this side's copy of the parser's "an invoke is open".
            // Without mirroring it here a shorthand call runs with no banner,
            // or with its tool name rendered as a parameter.
            if self.viz.tool_announced {
                self.viz_param_begin(&elem);
                self.scan = DsmlScan::Value;
            } else {
                self.viz_tool(&elem);
            }
        }
        // Anything else is malformed; the strict parser reports it.
    }

    fn feed_dsml_byte(&mut self, c: u8) {
        let was_param = self.parser.state() == DsmlState::ParamValue;
        self.parser.feed([c]);
        self.sniff_flint();
        if !self.dsml_ignored {
            self.scan_dsml_byte(c);
            if was_param && self.parser.state() != DsmlState::ParamValue {
                self.preflight_closed_param();
            }
        }
        self.settle_parser_state();
    }

    /// With [`Self::flint_sniffing`] on, turns a Qwen parse that has just
    /// failed after the shared `<tool_call>` opener into a Flint parse of
    /// the same bytes, when those bytes are a valid Flint prefix.
    fn sniff_flint(&mut self) {
        if !self.flint_sniffing
            || !self.parser.is_qwen()
            || self.parser.state() != DsmlState::Error
            || !self.parser.raw().starts_with(FLINT_START)
        {
            return;
        }
        let mut flint = FlintParser::new();
        flint.feed(self.parser.raw());
        if flint.state() != DsmlState::Error {
            self.parser = Parser::Flint(flint);
        }
    }

    /// Acts on a terminal parser state: banner, verdict, and collected calls.
    ///
    /// Split out of [`Self::feed_dsml_byte`] because a stanza can reach a
    /// terminal state at two moments, and the dialects differ on which. DSML
    /// lands on `Done` on the byte that closes its stanza; the Qwen dialect has
    /// no terminator that ends a run of stanzas, so it is [`Self::finish`] that
    /// settles it at end of generation (see `QwenParser::finish`). Both routes
    /// have to do this same work, or a Qwen call would parse cleanly and then
    /// never be collected. Idempotent, because `finish` calls it after the byte
    /// loop already may have.
    fn settle_parser_state(&mut self) {
        match self.parser.state() {
            DsmlState::Done => {
                // The stanza parsed clean, so a `</think>` inside it really was
                // payload text: leave `in_think` as it stands (the placement
                // verdict below depends on it) and drop the pending question.
                self.think_close_swallowed = false;
                if self.rejects_in_think() {
                    // A discarded in-think stanza must never surface as an
                    // executable call: this parser instance is shared across
                    // the whole stream, so leaving `self.calls` unset here
                    // (rather than syncing it from the parser, which parsed
                    // the ignored stanza too) keeps a prior real call intact
                    // and never lets the ignored one leak into dispatch.
                    self.reject_in_think_stanza(
                        "tool calling is not allowed inside <think></think>",
                    );
                } else {
                    // Accumulated, not assigned: the parser is reset when a
                    // later stanza opens (see `start_dsml`), so an assignment
                    // would drop the first stanza's calls on the floor the
                    // moment a second one arrived.
                    self.calls.extend_from_slice(self.parser.calls());
                    self.stanza_complete = true;
                    self.viz_finish(None);
                    self.dsml_active = false;
                }
            }
            DsmlState::Error => {
                // Before the placement verdict: a stanza that swallowed a
                // `</think>` and then failed to parse was not inside thinking
                // when it died, so it must not be reported as if it were.
                self.resolve_swallowed_think_close();
                if self.rejects_in_think() {
                    self.reject_in_think_stanza("malformed tool call inside <think></think>");
                } else {
                    let err = if self.parser.error().is_empty() {
                        "parse error"
                    } else {
                        self.parser.error()
                    }
                    .to_owned();
                    log_tool_error(&err, self.parser.raw());
                    let status = format!("[invalid tool call: {err}]\n");
                    // Held on the renderer rather than left to be read back off
                    // the parser in `finished`, because a later stanza resets
                    // the parser (`start_dsml`) and the verdict has to survive
                    // that. `finished` already prefers `stream_error`, and the
                    // text is the same, so what callers see is unchanged.
                    if self.stream_error.is_none() {
                        self.stream_error = Some(err);
                    }
                    self.viz_drop_invalid_dsml();
                    self.viz_finish(Some(&status));
                    self.dsml_active = false;
                }
            }
            _ => {}
        }
    }

    /// Preflights an `edit` call as soon as its `old` parameter closes,
    /// mirroring `agent_stream_preflight_closed_param`: a selector that
    /// already fails to match means the pass is doomed, so record the error
    /// before the model wastes tokens streaming `new`.
    fn preflight_closed_param(&mut self) {
        if self.preflight_error.is_some() {
            return;
        }
        let Preflight(Some(check)) = &mut self.preflight else {
            return;
        };
        let Some(call) = self.parser.pending_call() else {
            return;
        };
        if call.name != "edit" || call.args.last().is_none_or(|a| a.name != "old") {
            return;
        }
        if let Err(err) = check(&call) {
            self.preflight_error = Some(format!(
                "edit old selector failed before new was generated: {err}"
            ));
        }
    }

    /// Starts a DSML block; the parser is seeded with canonical bytes so all
    /// later parsing stays strict even when a typo form was accepted.
    ///
    /// A stanza opening inside `<think>` is always *tracked* — whether it is
    /// allowed is decided at its stop token by [`Self::rejects_in_think`], not
    /// here. It is not *rendered* yet, though: until it leaves the thinking
    /// block it may still turn out to be the model quoting syntax, and a
    /// banner for a call that never happens is worse than a late one. Rendering
    /// starts if and when `</think>` arrives with the stanza still open.
    /// Whether the held tail is a prefix of *any* dialect's stanza opener.
    ///
    /// DSML accepts a spread of spellings (marker typos, a trailing bar, a
    /// bare invoke standing in for the wrapper); Qwen has exactly one opener.
    fn start_match(
        &self,
        complete: &mut bool,
        implicit_invoke: &mut bool,
        matched: &mut Dialect,
    ) -> bool {
        // Every DSML dialect answers `dsml_tags`, and the candidate openers
        // are built from that table — no spelling is named here, so a new
        // dialect cannot silently miss this site.
        start_match_any(
            &self.dsml_start_tail,
            self.gemma_opener,
            self.flint_opener,
            complete,
            implicit_invoke,
            matched,
        )
    }

    /// Adopts the dialect a completed stanza opener named.
    ///
    /// Swapping the parser is only done when the dialect actually changes: the
    /// parser accumulates nothing across stanzas that `self.calls` does not
    /// already hold, but replacing it needlessly would throw away a `reset`
    /// that [`Self::start_dsml`] is about to make anyway.
    fn adopt(&mut self, dialect: Dialect) {
        match dialect {
            Dialect::Dsml(syntax) => {
                self.syntax = syntax;
                if self.parser.is_non_dsml() || self.parser.dsml_syntax() != Some(syntax) {
                    self.parser = Parser::dsml(syntax);
                }
            }
            Dialect::Qwen => {
                if !self.parser.is_qwen() {
                    self.parser = Parser::Qwen(QwenParser::new());
                }
            }
            Dialect::Gemma => {
                if !self.parser.is_gemma() {
                    self.parser = Parser::Gemma(GemmaParser::new());
                }
            }
            Dialect::Flint => {
                if !self.parser.is_flint() {
                    self.parser = Parser::Flint(FlintParser::new());
                }
            }
        }
    }

    fn start_dsml(&mut self) {
        // `DsmlParser::feed` is a no-op once the parser is `Done` or `Error`,
        // so a renderer that outlives one stanza went permanently deaf without
        // this reset — and two of them do outlive it: the debug console keeps
        // one renderer per *connection*, and transcript replay streams a whole
        // message through one. The second stanza's bytes then reached a deaf
        // parser, `dsml_active` cleared on the very first one, and the rest
        // streamed out as raw markup that tripped the loose-marker validator:
        // `[invalid tool call: DSML markup outside a valid tool_calls block]`
        // about a stanza that was in fact flawless, with its calls silently
        // dropped. Completed calls are accumulated in `self.calls`, which is
        // what makes resetting the parser here safe (see its field docs); a
        // parse error is hoisted into `stream_error` at the point it is
        // reported, so resetting cannot lose the verdict either.
        if matches!(self.parser.state(), DsmlState::Done | DsmlState::Error) {
            self.parser.reset();
        }
        // The opener may have named a dialect other than the one the parser
        // was built for — a console fed off a socket starts on the V4 default
        // and learns what it is reading from the first stanza. `adopt` has
        // already rebuilt the parser when that happened; this guard catches
        // the one route that does not go through it, a parser seeded by a
        // caller. Rebuilding is only ever a no-op or a fresh `Search` parser,
        // since this runs before any of the stanza's own bytes reach it.
        if !self.parser.is_non_dsml() && self.parser.dsml_syntax() != Some(self.syntax) {
            self.parser = Parser::dsml(self.syntax);
        }
        self.dsml_active = true;
        self.dsml_ignored = self.rejects_in_think();
        if self.in_think {
            self.dsml_in_think = true;
        }
        self.dsml_start_tail.clear();
        self.post_think_gap = false;
        // The parser has its own opener scan, and it is fed the *canonical*
        // spelling rather than whichever accepted variant the model wrote.
        if let Some(start) = self.parser.non_dsml_start() {
            self.parser.feed(start);
        } else {
            self.parser.feed(self.dsml_tags_or_v4().start.as_bytes());
        }
        self.scan = DsmlScan::Between;
        if !self.dsml_ignored {
            self.viz_start();
        }
    }

    /// Whether the stanza reaching its stop token right now must be discarded
    /// for sitting inside `<think>`.
    ///
    /// Judged at the **stop token**, against the think state at that moment —
    /// never at the opening marker. A model reasoning about DSML syntax writes
    /// an opening marker mid-thought all the time, and often goes on to close
    /// the thinking block and emit the real call (`repro-1785754509.md`).
    /// Deciding at the opening threw that correct call away and told the model
    /// to stop doing something it had not done, which reliably sent it into a
    /// rewrite loop. An opening marker is only ever a *candidate*; the model has
    /// not called a tool until the stanza closes.
    fn rejects_in_think(&self) -> bool {
        self.in_think && !self.thinking_tool_calls
    }

    /// Rejects the stanza that just closed (or was cut off) inside thinking.
    /// The banner it already streamed is closed off first, the way an invalid
    /// stanza's is: rendering is optimistic because acceptance is not known
    /// until the stop token.
    fn reject_in_think_stanza(&mut self, msg: &str) {
        self.dsml_ignored = true;
        self.viz_drop_invalid_dsml();
        self.finish_ignored_dsml(msg);
    }

    /// Whether a `</think>` at the current position is a control token rather
    /// than stanza content.
    ///
    /// Outside a stanza it always is. Inside one it is, *except* within a
    /// parameter value: a `write` or `edit` payload may legitimately contain
    /// the literal text `</think>` (this repo's own sources and docs do), and
    /// swallowing it there would silently corrupt what gets written.
    fn think_close_is_control(&self) -> bool {
        !self.dsml_active || self.parser.state() != DsmlState::ParamValue
    }

    /// Settles a `</think>` that was swallowed as parameter-value content by a
    /// stanza that then failed to parse (or never finished).
    ///
    /// Treating it as content is right for a stanza that *completes* — a
    /// `write` payload may legitimately contain the literal text. But when the
    /// stanza dies malformed or the stream ends mid-flight, there is no payload
    /// to protect and the far likelier reading is that it was the control token
    /// all along. Without this the swallowed token left `in_think` stuck true,
    /// so every remaining byte of the answer was rendered as thinking, hidden
    /// from the visible transcript, and `ended_in_think` was reported wrongly.
    fn resolve_swallowed_think_close(&mut self) {
        if !std::mem::take(&mut self.think_close_swallowed) || !self.in_think {
            return;
        }
        self.in_think = false;
        self.think_status_flush(true);
        // Same boundary bookkeeping as the control path in `stream_text`: the
        // answer region starts here even though no `\n` byte crossed it.
        self.pseudo_tool.reset_line();
        self.plain_dsml = MarkerDetector::default();
        // And the same un-holding of the stanza: it opened inside thinking, so
        // its banner was held back pending the placement verdict. Thinking is
        // over, so the call is real — render what there is of it rather than
        // reporting it as a call made inside a thought.
        if self.dsml_active && self.dsml_ignored {
            self.dsml_ignored = false;
            self.viz_start();
        }
    }

    fn finish_ignored_dsml(&mut self, msg: &str) {
        // The parser buffer is often already drained by the time a rejection
        // lands, which left the most frequent failure in the log recorded with
        // an empty payload. Fall back to the held opener bytes so every entry
        // carries some evidence of what was rejected.
        let raw = if self.parser.raw().is_empty() {
            self.dsml_start_tail.clone()
        } else {
            self.parser.raw().to_vec()
        };
        log_tool_error(msg, &raw);
        self.resolve_swallowed_think_close();
        self.dsml_in_think = true;
        self.in_think_rejected = true;
        self.dsml_in_think_reported = true;
        self.viz_newline_if_open();
        let line = format!("[tool call ignored: {msg}]\n");
        self.viz_error_puts(&line);
        self.parser.reset();
        self.dsml_active = false;
        self.dsml_ignored = false;
    }

    fn malformed_dsml(&mut self, msg: &str) {
        if self.stream_error.is_some() {
            return;
        }
        self.stream_error = Some(msg.to_string());
        log_tool_error(msg, self.parser.raw());
        self.viz_newline_if_open();
        let line = format!("[invalid tool call: {msg}]\n");
        self.viz_error_puts(&line);
    }

    fn pseudo_tool_call(&mut self, opener: &str) {
        self.pseudo_tool_fired = true;
        self.malformed_dsml(&format!(
            "{opener} is not a tool call; tools are invoked with the DSML syntax in the system prompt"
        ));
    }

    fn output_frozen(&self) -> bool {
        self.freeze_on_error
            && (self.stream_error.is_some() || self.parser.state() == DsmlState::Error)
    }

    fn note_thinking_dsml_byte(&mut self, c: u8) {
        if !self.in_think || self.dsml_in_think {
            return;
        }
        if self.think_dsml.feed(c) {
            self.dsml_in_think = true;
        }
    }

    fn note_plain_dsml_byte(&mut self, c: u8) {
        // Gated on `in_think_rejected`, NOT on `dsml_in_think`. Both are sticky,
        // but they mean different things: `dsml_in_think` is set the moment
        // DSML-*shaped* bytes appear inside `<think>`, which is what a model
        // reasoning about the syntax does, and letting that disable the plain
        // validator for the rest of the stream meant one quoted marker in
        // thinking bought the model silent impunity for genuinely malformed
        // markup in its answer. `in_think_rejected` means a stanza was actually
        // rejected and the model already has a tool error in hand, so a second
        // report would be noise.
        if self.output_frozen() || self.dsml_active || self.in_think || self.in_think_rejected {
            return;
        }
        if self.plain_dsml.feed(c) {
            self.malformed_dsml("DSML markup outside a valid tool_calls block");
        }
    }

    fn note_pseudo_tool_byte(&mut self, c: u8) {
        // Deliberately NOT gated on `dsml_in_think`: that flag is sticky for
        // the whole stream, so a generation in which the model tried DSML
        // inside <think> and then fell back to `<task>` XML in its answer —
        // the exact issue #51 scenario — would go unreported.
        //
        // NOT gated on `in_think` either: the byte still has to reach the
        // detector's fence tracker so a fence opened inside thinking keeps
        // correct open/close parity across the `</think>` boundary (see
        // `PseudoToolDetector::feed`). `in_think` is passed through instead
        // so tag matching, and thus reporting, is still skipped while
        // thinking.
        if self.output_frozen() || self.dsml_active || self.replay {
            return;
        }
        if let Some(opener) = self.pseudo_tool.feed(c, self.in_think) {
            self.pseudo_tool_call(&opener);
        }
    }

    /// Matches the last line at end of stream: a hallucinated tag as the final
    /// line, with no trailing newline, is still a hallucinated call.
    fn flush_pseudo_tool(&mut self) {
        if self.output_frozen() || self.dsml_active || self.replay {
            return;
        }
        if let Some(opener) = self.pseudo_tool.finish_line(self.in_think) {
            self.pseudo_tool_call(&opener);
        }
    }

    fn flush_start_tail(&mut self) {
        if self.dsml_start_tail.is_empty() {
            return;
        }
        self.post_think_gap = false;
        let held = std::mem::take(&mut self.dsml_start_tail);
        for b in held {
            self.write_char(b);
            self.note_plain_dsml_byte(b);
            self.note_pseudo_tool_byte(b);
            if self.output_frozen() {
                break;
            }
        }
    }

    /// Routes an ordinary byte to rendering or into the DSML start detector.
    ///
    /// The detector must hold short prefixes because the model can split
    /// `<｜DSML｜tool_calls>` across arbitrary tokens.
    fn normal_byte(&mut self, c: u8) {
        if self.output_frozen() {
            return;
        }
        self.note_thinking_dsml_byte(c);

        // Swallow the visual whitespace gap the model emits right after
        // `</think>`; normal rendering resumes at the first non-space byte.
        // Upstream `bd66c40` added `!sr->dsml_start_len` here: whitespace is
        // only a visual gap while no opener is half-matched. Without it a
        // space arriving mid-opener was eaten, and the partial match then
        // leaked as raw markup.
        if self.post_think_gap
            && self.dsml_start_tail.is_empty()
            && matches!(c, b' ' | b'\t' | b'\r' | b'\n')
        {
            return;
        }

        if !self.dsml_start_tail.is_empty() || c == b'<' {
            if self.dsml_start_tail.len() < DSML_START_TAIL_CAP {
                self.dsml_start_tail.push(c);
            }
            let (mut complete, mut implicit_invoke) = (false, false);
            let mut matched = Dialect::Dsml(self.syntax);
            if self.start_match(&mut complete, &mut implicit_invoke, &mut matched) {
                if complete {
                    // The opener names the dialect; everything downstream —
                    // the parser's tag table, the banner scan, the wording of
                    // a tool error — reads `self.syntax`, so adopting it here
                    // is the whole of V4.1 support on this side. Qwen is
                    // adopted the same way, and additionally swaps in its own
                    // parser, since it is not DSML-shaped.
                    self.adopt(matched);
                    // Parity mode discards an in-think stanza; otherwise it is
                    // an ordinary tool call that happens to sit inside a thought.
                    self.start_dsml();
                    if implicit_invoke {
                        // Same rule as the opener: replay the dialect's own
                        // canonical invoke, not the bytes the model wrote.
                        let invoke = self.dsml_tags_or_v4().invoke;
                        for &b in invoke.as_bytes() {
                            self.feed_dsml_byte(b);
                        }
                    }
                }
                return;
            }
            // The mismatching byte may itself start a new marker: flush all
            // but the trailing '<' and keep matching from there.
            if self.dsml_start_tail.len() > 1 && self.dsml_start_tail.last() == Some(&b'<') {
                self.post_think_gap = false;
                let held = std::mem::take(&mut self.dsml_start_tail);
                for &b in &held[..held.len() - 1] {
                    self.write_char(b);
                    self.note_plain_dsml_byte(b);
                    self.note_pseudo_tool_byte(b);
                    if self.output_frozen() {
                        return;
                    }
                }
                self.dsml_start_tail.push(b'<');
                return;
            }
            self.flush_start_tail();
            return;
        }

        self.post_think_gap = false;
        self.write_char(c);
        self.note_plain_dsml_byte(c);
        self.note_pseudo_tool_byte(c);
    }

    /// The single streaming display state machine for assistant output.
    fn stream_text(&mut self, text: &[u8], finish: bool) {
        let mut buf = std::mem::take(&mut self.pending);
        buf.extend_from_slice(text);

        let mut i = 0;
        while i < buf.len() {
            let rem = &buf[i..];
            if self.dsml_active
                && self.parser.awaits_another_stanza()
                && !matches!(rem[0], b' ' | b'\t' | b'\r' | b'\n')
            {
                // A Qwen run has no terminator: it ends at the first byte that
                // cannot open another `<tool_call>`. Hold a partial opener
                // until it decides, then settle the run *before* that byte, so
                // it is read as what it is — often a `<think>` — instead of
                // being swallowed into the stanza just closed. A whole opener
                // goes in at once: fed a byte at a time, its tail would no
                // longer look like one to this check.
                let start = self.parser.non_dsml_start().unwrap_or(QWEN_START);
                if rem.starts_with(start) {
                    for &b in start {
                        self.feed_dsml_byte(b);
                    }
                    i += start.len();
                    continue;
                }
                if !finish && is_partial_prefix(rem, start) {
                    self.pending = rem.to_vec();
                    break;
                }
                self.parser.finish();
                self.settle_parser_state();
                continue;
            }
            let quoted = self.in_think && !self.dsml_active && self.think_span.quoted();
            if !self.dsml_active && !quoted && rem.starts_with(THINK_OPEN) {
                self.flush_start_tail();
                self.post_think_gap = false;
                self.in_think = true;
                self.think_span.reset();
                self.think_status_reset();
                // The plain-DSML tail is not fed while thinking, so bytes from
                // before the block must not glue onto bytes from after it and
                // spell a marker that was never written.
                self.plain_dsml = MarkerDetector::default();
                i += THINK_OPEN.len();
                continue;
            }
            if !quoted && rem.starts_with(THINK_CLOSE) && self.think_close_is_control() {
                if self.dsml_active {
                    // The model closed its thought part-way through a stanza.
                    // `</think>` is a control token, never stanza content, so
                    // it is consumed without reaching the parser and the call
                    // carries on — now outside thinking, so its stop token
                    // will accept it. The call is real after all, so start
                    // rendering it if the opener was held back.
                    self.in_think = false;
                    self.think_status_flush(true);
                    if self.dsml_ignored {
                        self.dsml_ignored = false;
                        self.viz_start();
                    }
                } else {
                    self.flush_start_tail();
                    self.in_think = false;
                    self.think_status_flush(true);
                    self.pseudo_tool.reset_line();
                    self.viz_newline_if_open();
                    self.emit_visible_bytes(b"\n");
                    self.post_think_gap = true;
                }
                self.plain_dsml = MarkerDetector::default();
                i += THINK_CLOSE.len();
                continue;
            }
            if !quoted && rem.starts_with(THINK_CLOSE) {
                // Not a control token here (the branch above owns that case):
                // it is inside a parameter value and is about to be fed to the
                // parser as content. Remember it, in case the stanza never
                // completes — see `resolve_swallowed_think_close`.
                self.think_close_swallowed = true;
            }
            if !finish
                && !quoted
                && rem[0] == b'<'
                && self.think_close_is_control()
                && (is_partial_prefix(rem, THINK_OPEN) || is_partial_prefix(rem, THINK_CLOSE))
            {
                self.pending = rem.to_vec();
                break;
            }

            let c = rem[0];
            if self.dsml_active {
                self.feed_dsml_byte(c);
            } else {
                if self.in_think {
                    self.think_span.feed(c);
                }
                // In-think bytes still flow through the DSML start detector so
                // an accidental in-think tool stanza is suppressed cleanly.
                self.normal_byte(c);
            }
            i += 1;
        }

        if finish {
            self.flush_start_tail();
            self.post_think_gap = false;
            if self.dsml_active {
                // A stanza cut off after swallowing a `</think>` never got to
                // prove the token was payload text, so it is settled as the
                // control token it most likely was — before the placement
                // verdict below reads `in_think`.
                self.resolve_swallowed_think_close();
                if self.rejects_in_think() {
                    // Cut off mid-stanza and still inside thinking: the model
                    // never left the block, so the placement rule applies.
                    self.reject_in_think_stanza(
                        "tool calling is not allowed inside <think></think>",
                    );
                } else {
                    self.viz_finish(Some(if self.preflight_error.is_some() {
                        "[tool call stopped: edit old selector failed]\n"
                    } else {
                        "[tool call interrupted]\n"
                    }));
                    self.dsml_active = false;
                }
            }
            // Deliberately nothing here for `dsml_in_think` alone. That flag is
            // set by `note_thinking_dsml_byte` the moment DSML-shaped bytes
            // appear inside `<think>`, which happens whenever the model reasons
            // *about* the syntax — quoting a marker is not calling a tool. It
            // used to raise the prohibition at finish, so a model explaining its
            // own tool-call format got a tool error back and rewrote correct
            // syntax. Only a stanza that reaches its stop token (or is cut off
            // mid-flight) is a call, and both are handled above.
        }
    }
}

fn is_partial_prefix(bytes: &[u8], prefix: &[u8]) -> bool {
    bytes.len() < prefix.len() && prefix[..bytes.len()] == *bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Default)]
    struct Cap {
        visible: String,
        think: String,
        errors: String,
        /// Each `preview_status(Some(_))` value, in order; a `None` pushes the
        /// literal marker `"<cleared>"` so tests can see the finalize.
        preview: Vec<String>,
    }

    impl RenderSink for Cap {
        fn visible_text(&mut self, text: &str) {
            self.visible.push_str(text);
        }
        fn error_text(&mut self, text: &str) {
            self.errors.push_str(text);
            self.visible.push_str(text);
        }
        fn think_text(&mut self, text: &str) {
            self.think.push_str(text);
        }
        fn preview_status(&mut self, text: Option<&str>) {
            self.preview
                .push(text.map_or_else(|| "<cleared>".to_string(), str::to_string));
        }
    }

    fn run_chunked(text: &str) -> StreamRenderer<Cap> {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push(text);
        sr.finish();
        sr
    }

    /// The decayed stanza from `repro-1790964046` reaches dispatch through
    /// the renderer, not only through the bare parser.
    #[test]
    fn a_bare_inner_tag_stanza_finishes_as_a_call() {
        let sr = run_chunked(
            "</think>\n\n<｜DSML｜tool_calls>\n<invoke name=\"bash\">\n<parameter name=\"command\">ls</parameter>\n</invoke>\n</tool_calls>",
        );
        let f = sr.finished();
        assert_eq!(f.error, None);
        assert_eq!(f.calls.len(), 1);
        assert_eq!(f.calls[0].arg_value("command"), Some("ls"));
        let shown = &sr.sink().visible;
        assert!(shown.contains("bash"), "the call has its banner: {shown:?}");
        assert!(
            !shown.contains("</parameter>"),
            "the bare closer is syntax: {shown:?}"
        );
    }

    fn pseudo_tool_renderer() -> StreamRenderer<Cap> {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.set_tool_names(vec!["task".to_string(), "read".to_string()]);
        sr
    }

    /// `dispatch` routes any `mcp__server__tool` name to the MCP bridge via a
    /// prefix arm, so the detector must treat that shape as tool-shaped too —
    /// the names are discovered per server and no static table can hold them.
    #[test]
    fn invented_mcp_block_is_reported() {
        let mut sr = pseudo_tool_renderer();
        sr.push("<think>planning</think>");
        sr.push("<mcp__tokensave__tokensave_search>\nquery: \"Settings\"\n");
        sr.finish();
        assert!(
            sr.finished().error.is_some(),
            "invented mcp call produced no error for the model to correct from"
        );
    }

    // Issue #51: the model invents <task> XML for tools it was not trained on.
    // Nothing recognized it, so the turn ended with no tool call and no error and
    // the model retried forever.
    #[test]
    fn pseudo_tool_block_after_think_is_reported() {
        let mut sr = pseudo_tool_renderer();
        sr.push("<think>planning</think>");
        sr.push("<task>\ntask_context: \"add headers\"\n</task>");
        sr.finish();
        assert!(
            sr.finished().error.is_some(),
            "hallucinated call produced no error for the model to correct from"
        );
    }

    // While thinking, the model muses about markup; firing there would punish it
    // for reasoning. Only the answer region counts.
    #[test]
    fn pseudo_tool_block_inside_think_is_ignored() {
        let mut sr = pseudo_tool_renderer();
        sr.push("<think>\n<task>\n</task>\n</think>");
        sr.push("done");
        sr.finish();
        assert!(sr.finished().error.is_none());
    }

    // A fence opened inside <think> IS observed by the detector: every byte
    // reaches the fence tracker, and only tag matching is gated on `!in_think`.
    // That is what makes its matching close in the answer region read as a
    // close rather than a fresh opener that would silence the detector for the
    // rest of the stream. Issue #51 case: the model tries DSML-like
    // markup inside thinking, then falls back to `<task>` XML in its answer.
    #[test]
    fn stray_fence_close_leaking_from_think_does_not_disarm_the_detector() {
        let mut sr = pseudo_tool_renderer();
        sr.push("<think>```rust\nfoo\n</think>```\n<task>\nx\n</task>");
        sr.finish();
        assert!(
            sr.finished().error.is_some(),
            "a fence opened inside <think> disarmed the detector for the rest of the stream"
        );
    }

    // Discussing the markup in prose or code is not attempting to call it.
    #[test]
    fn pseudo_tool_name_in_prose_or_fence_is_ignored() {
        let mut sr = pseudo_tool_renderer();
        sr.push("the <task> element is XML, not DSML\n");
        sr.push("```xml\n<task>\n</task>\n```\n");
        sr.finish();
        assert!(sr.finished().error.is_none());
    }

    // A pseudo-tool hit happens by construction in the ANSWER region, after
    // `</think>`. Reporting the in-think prohibition instead tells the model to
    // move a call it never made, which is the misdiagnosis this detector exists
    // to end.
    #[test]
    fn pseudo_tool_error_wins_over_the_in_think_prohibition() {
        let mut sr = pseudo_tool_renderer();
        sr.push(concat!(
            "<think><｜DSML｜tool_calls><｜DSML｜invoke name=\"bash\">",
            "</｜DSML｜invoke｜></｜DSML｜tool_calls｜></think>\n",
            "<task>\nx\n</task>",
        ));
        sr.finish();
        let fin = sr.finished();
        assert_eq!(
            fin.error,
            Some(
                "<task> is not a tool call; tools are invoked with the DSML syntax in the system prompt"
            ),
            "pseudo-tool hit must not be masked by the in-think prohibition"
        );
        assert!(
            !fin.in_think_rejected,
            "in-think framing would wrap the answer-region error in the wrong advice"
        );
    }

    // The other direction: a genuinely leaked in-think stanza with no
    // pseudo-tool hit still reports the prohibition.
    #[test]
    fn leaked_in_think_stanza_alone_still_reports_the_prohibition() {
        let mut sr = pseudo_tool_renderer();
        sr.push(concat!(
            "<think><｜DSML｜tool_calls><｜DSML｜invoke name=\"bash\">",
            "</｜DSML｜invoke｜></｜DSML｜tool_calls｜></think>\n",
            "all done\n",
        ));
        sr.finish();
        let fin = sr.finished();
        assert_eq!(fin.error, Some(IN_THINK_PROHIBITION));
        assert!(fin.in_think_rejected);
    }

    // A line that opens with a tool tag and then continues in prose is prose:
    // firing there both fabricates a tool error and truncates a legitimate
    // answer, because a stream error freezes output.
    #[test]
    fn prose_continuing_after_a_tool_tag_does_not_fire() {
        let mut sr = pseudo_tool_renderer();
        sr.push("<read> is how you spell it, unlike the others.\nand more text\n");
        sr.finish();
        assert!(sr.finished().error.is_none(), "{:?}", sr.finished().error);
        assert!(
            sr.sink().visible.contains("and more text"),
            "answer truncated: {:?}",
            sr.sink().visible
        );
    }

    // A line that is nothing but the tag is still a hallucinated call.
    #[test]
    fn bare_tool_tag_on_its_own_line_fires() {
        let mut sr = pseudo_tool_renderer();
        sr.push("here goes\n<read>\npath: /tmp/x\n</read>\n");
        sr.finish();
        assert!(sr.finished().error.is_some());
    }

    // ... including when the stream ends without a trailing newline.
    #[test]
    fn bare_tool_tag_as_final_line_without_newline_fires() {
        let mut sr = pseudo_tool_renderer();
        sr.push("here goes\n<task>");
        sr.finish();
        assert_eq!(
            sr.finished().error,
            Some(
                "<task> is not a tool call; tools are invoked with the DSML syntax in the system prompt"
            )
        );
    }

    // The model-facing text names the line it actually saw.
    #[test]
    fn pseudo_tool_message_quotes_the_matched_line() {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push("<invoke name=\"bash\">\n");
        sr.finish();
        assert_eq!(
            sr.finished().error,
            Some(
                "<invoke name=\"bash\"> is not a tool call; tools are invoked with the DSML syntax in the system prompt"
            )
        );
    }

    // Generic wrappers are matched with no tool list configured at all.
    #[test]
    fn generic_tool_call_wrapper_is_reported() {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push("<tool_call>\n{\"name\": \"read\"}\n</tool_call>");
        sr.finish();
        assert!(sr.finished().error.is_some());
    }

    // Replaying stored transcript text must not produce new diagnostics: the
    // text was already diagnosed when it was first produced.
    #[test]
    fn pseudo_tool_block_is_not_reported_during_replay() {
        let mut sr = pseudo_tool_renderer();
        sr.set_replay(true);
        sr.push("<task>\ntask_context: \"add headers\"\n</task>");
        sr.finish();
        assert!(sr.finished().error.is_none());
    }

    // A real DSML call must never be mistaken for a hallucination.
    #[test]
    fn real_dsml_call_is_untouched_by_the_pseudo_detector() {
        let mut sr = pseudo_tool_renderer();
        sr.push(
            "<｜DSML｜tool_calls><｜DSML｜invoke name=\"read\">\
             <｜DSML｜parameter name=\"path\" string=\"true\">/tmp/x</｜DSML｜parameter｜>\
             </｜DSML｜invoke｜></｜DSML｜tool_calls｜>",
        );
        sr.finish();
        let fin = sr.finished();
        assert!(fin.error.is_none(), "error: {:?}", fin.error);
        assert_eq!(fin.calls.len(), 1);
        assert_eq!(fin.calls[0].name, "read");
    }

    #[test]
    fn write_content_previews_dim_even_with_banners_off() {
        let stanza = concat!(
            "<｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"write\">",
            "<｜DSML｜parameter name=\"path\">src/foo.rs</｜DSML｜parameter>",
            "<｜DSML｜parameter name=\"content\">fn main() {}\n</｜DSML｜parameter>",
            "</｜DSML｜invoke>",
            "</｜DSML｜tool_calls>",
        );
        // Banners off (default): the content still previews, on the think
        // (dim) channel, with a header naming the file — nothing in visible.
        let mut sr = StreamRenderer::new(Cap::default());
        sr.set_show_tool_calls(false);
        sr.push(stanza);
        sr.finish();
        let think = &sr.sink().think;
        assert!(think.contains("Writing src/foo.rs"), "header: {think:?}");
        assert!(think.contains("fn main() {}"), "content preview: {think:?}");
        assert!(
            !sr.sink().visible.contains("fn main()"),
            "content not on the visible channel: {:?}",
            sr.sink().visible
        );
        assert_eq!(sr.finished().calls.len(), 1, "call still parsed");
    }

    fn write_summary_for(path: &str, content: &str) -> String {
        let stanza = format!(
            concat!(
                "<｜DSML｜tool_calls>",
                "<｜DSML｜invoke name=\"write\">",
                "<｜DSML｜parameter name=\"path\">{}</｜DSML｜parameter>",
                "<｜DSML｜parameter name=\"content\">{}</｜DSML｜parameter>",
                "</｜DSML｜invoke>",
                "</｜DSML｜tool_calls>",
            ),
            path, content,
        );
        let mut sr = StreamRenderer::new(Cap::default());
        sr.set_show_tool_calls(false); // banners-off preview path (dim channel)
        sr.push(&stanza);
        sr.finish();
        sr.sink().think.clone()
    }

    /// A `write` that streams `content` before `path` must never print the
    /// literal `<file>`: the header says only "Writing" and the closing
    /// summary names the file once the path has been streamed.
    #[test]
    fn write_preview_with_content_before_path_names_the_file_in_the_summary() {
        let stanza = concat!(
            "<｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"write\">",
            "<｜DSML｜parameter name=\"content\">one\ntwo\n</｜DSML｜parameter>",
            "<｜DSML｜parameter name=\"path\">src/late_path.rs</｜DSML｜parameter>",
            "</｜DSML｜invoke>",
            "</｜DSML｜tool_calls>",
        );
        let mut sr = StreamRenderer::new(Cap::default());
        sr.set_show_tool_calls(false);
        sr.push(stanza);
        sr.finish();
        let think = sr.sink().think.clone();
        assert!(!think.contains("<file>"), "no placeholder: {think:?}");
        assert!(think.contains("● Writing\n"), "bare header: {think:?}");
        assert!(
            think.contains("└ 2 lines · src/late_path.rs"),
            "summary names the file: {think:?}"
        );
    }

    #[test]
    fn write_summary_counts_multiple_lines() {
        // Three content lines, each newline-terminated.
        let think = write_summary_for("src/new_a.rs", "one\ntwo\nthree\n");
        assert!(think.contains("└ 3 lines"), "summary: {think:?}");
    }

    #[test]
    fn write_summary_is_singular_for_one_line() {
        let think = write_summary_for("src/new_b.rs", "only\n");
        assert!(think.contains("└ 1 line"), "summary: {think:?}");
        assert!(!think.contains("└ 1 lines"), "singular grammar: {think:?}");
    }

    #[test]
    fn write_summary_counts_trailing_partial_line() {
        // No trailing newline: the last partial line still counts.
        let think = write_summary_for("src/new_c.rs", "a\nb");
        assert!(think.contains("└ 2 lines"), "summary: {think:?}");
    }

    #[test]
    fn write_summary_is_zero_for_empty_body() {
        let think = write_summary_for("src/new_d.rs", "");
        assert!(think.contains("└ 0 lines"), "summary: {think:?}");
    }

    #[test]
    fn write_summary_absent_for_overwrite() {
        // Cargo.toml exists relative to the crate dir -> treated as an overwrite.
        let think = write_summary_for("Cargo.toml", "whatever\n");
        assert!(!think.contains("└"), "no summary for overwrite: {think:?}");
    }

    #[test]
    fn write_preview_has_bullet_header_and_indented_block() {
        let think = write_summary_for("src/bullet_new.rs", "one\n");
        assert!(
            think.contains("● Writing src/bullet_new.rs"),
            "bullet header: {think:?}"
        );
        assert!(
            think.contains("  one"),
            "body indented two columns: {think:?}"
        );
        assert!(think.contains("  └ 1 line"), "indented summary: {think:?}");
    }

    #[test]
    fn write_preview_collapses_the_body_past_the_cap() {
        // Seven lines, cap is five: the first five show, the rest collapse
        // behind the live `… N lines` counter, and the final summary lands the
        // true total. Drive it directly so the preview ticks are observable.
        let stanza = concat!(
            "<｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"write\">",
            "<｜DSML｜parameter name=\"path\">src/collapse_new.rs</｜DSML｜parameter>",
            "<｜DSML｜parameter name=\"content\">l1\nl2\nl3\nl4\nl5\nl6\nl7\n</｜DSML｜parameter>",
            "</｜DSML｜invoke>",
            "</｜DSML｜tool_calls>",
        );
        let mut sr = StreamRenderer::new(Cap::default());
        sr.set_show_tool_calls(false);
        sr.push(stanza);
        sr.finish();
        let think = &sr.sink().think;
        assert!(
            think.contains("  l1")
                && think.contains("  l2")
                && think.contains("  l3")
                && think.contains("  l4")
                && think.contains("  l5"),
            "first five lines shown: {think:?}"
        );
        assert!(
            !think.contains("l6") && !think.contains("l7"),
            "lines past the cap are collapsed: {think:?}"
        );
        // The live counter ticked as lines 6 and 7 streamed, then was cleared.
        let preview = &sr.sink().preview;
        assert!(
            preview.iter().any(|p| p == "  … 5 lines"),
            "counter starts at the cap: {preview:?}"
        );
        assert!(
            preview.iter().any(|p| p == "  … 7 lines"),
            "counter ticks to the true total: {preview:?}"
        );
        assert_eq!(
            preview.last().map(String::as_str),
            Some("<cleared>"),
            "the live line is cleared at close: {preview:?}"
        );
        assert!(
            think.contains("  └ 7 lines"),
            "permanent summary reports the true total: {think:?}"
        );
        assert!(
            !think.contains("  …"),
            "no static ellipsis in the text channel: {think:?}"
        );
    }

    #[test]
    fn write_preview_does_not_collapse_at_the_cap() {
        // Exactly three lines: all shown, no ellipsis.
        let think = write_summary_for("src/exact_new.rs", "a\nb\nc\n");
        assert!(!think.contains('…'), "no ellipsis at the cap: {think:?}");
        assert!(think.contains("  └ 3 lines"), "summary: {think:?}");
    }

    #[test]
    fn write_preview_state_resets_between_invokes_in_one_stanza() {
        // Two `write` creates in a single stanza: the second invoke's summary
        // must not be inflated by the first invoke's line count, and its
        // header must not be a concatenation of both paths.
        let stanza = concat!(
            "<｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"write\">",
            "<｜DSML｜parameter name=\"path\">src/multi_a.rs</｜DSML｜parameter>",
            "<｜DSML｜parameter name=\"content\">a\nb\n</｜DSML｜parameter>",
            "</｜DSML｜invoke>",
            "<｜DSML｜invoke name=\"write\">",
            "<｜DSML｜parameter name=\"path\">src/multi_b.rs</｜DSML｜parameter>",
            "<｜DSML｜parameter name=\"content\">x\n</｜DSML｜parameter>",
            "</｜DSML｜invoke>",
            "</｜DSML｜tool_calls>",
        );
        let mut sr = StreamRenderer::new(Cap::default());
        sr.set_show_tool_calls(false);
        sr.push(stanza);
        sr.finish();
        let think = &sr.sink().think;
        assert!(think.contains("└ 2 lines"), "first summary: {think:?}");
        assert!(think.contains("└ 1 line"), "second summary: {think:?}");
        assert!(!think.contains("└ 3 lines"), "inflated summary: {think:?}");
        assert!(
            think.contains("Writing src/multi_b.rs"),
            "second header: {think:?}"
        );
        assert!(
            !think.contains("multi_asrc"),
            "concatenated path leaked: {think:?}"
        );
    }

    /// With banners on the tree names the tool (`  📝 write`) rather than a
    /// verb; the `Writing <path>` phrasing survives only in the banners-off
    /// preview header, which `write_preview_header_*` covers.
    #[test]
    fn write_banner_names_the_tool_when_banners_on() {
        let stanza = concat!(
            "<｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"write\">",
            "<｜DSML｜parameter name=\"path\">src/foo.rs</｜DSML｜parameter>",
            "<｜DSML｜parameter name=\"content\">fn main() {}\n</｜DSML｜parameter>",
            "</｜DSML｜invoke>",
            "</｜DSML｜tool_calls>",
        );
        let mut sr = StreamRenderer::new(Cap::default());
        // Banners on (default): the tree node names the tool.
        sr.push(stanza);
        sr.finish();
        assert!(
            sr.sink()
                .visible
                .contains("  📝 write\n    ├─ path ─ src/foo.rs"),
            "banner node: {:?}",
            sr.sink().visible
        );
    }

    #[test]
    fn show_write_preview_false_drops_the_content_preview_entirely() {
        let stanza = concat!(
            "<｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"write\">",
            "<｜DSML｜parameter name=\"path\">src/foo.rs</｜DSML｜parameter>",
            // A long body: past the cap it would tick the live counter unless
            // that too is gated off with the rest of the preview.
            "<｜DSML｜parameter name=\"content\">l1\nl2\nl3\nl4\nl5\nl6\nl7\n</｜DSML｜parameter>",
            "</｜DSML｜invoke>",
            "</｜DSML｜tool_calls>",
        );
        // The /init wiring: banners and preview both off. Nothing reaches any
        // channel, but the call is still parsed so the file still gets written.
        let mut sr = StreamRenderer::new(Cap::default());
        sr.set_show_tool_calls(false);
        sr.set_show_write_preview(false);
        sr.push(stanza);
        sr.finish();
        assert!(sr.sink().think.is_empty(), "think: {:?}", sr.sink().think);
        assert!(
            !sr.sink().visible.contains("l1"),
            "visible: {:?}",
            sr.sink().visible
        );
        assert!(
            sr.sink().preview.is_empty(),
            "no live counter when the preview is off: {:?}",
            sr.sink().preview
        );
        assert_eq!(sr.finished().calls.len(), 1, "call still parsed");
    }

    #[test]
    fn show_tool_calls_false_suppresses_the_banner_but_keeps_visible_text() {
        let stanza = concat!(
            "answer before. ",
            "<｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"bash\">",
            "<｜DSML｜parameter name=\"command\">ls -la</｜DSML｜parameter>",
            "</｜DSML｜invoke>",
            "</｜DSML｜tool_calls>",
        );
        // Default: banner shows.
        let shown = run_chunked(stanza);
        assert!(
            shown.sink().visible.contains("🛠️"),
            "{:?}",
            shown.sink().visible
        );

        // Gated off: no banner, no `ls -la`, but the model's prose survives and
        // the tool call is still parsed (so it would still execute).
        let mut sr = StreamRenderer::new(Cap::default());
        sr.set_show_tool_calls(false);
        sr.push(stanza);
        sr.finish();
        let vis = &sr.sink().visible;
        assert!(vis.contains("answer before."), "prose kept: {vis:?}");
        assert!(!vis.contains("🛠️"), "banner suppressed: {vis:?}");
        assert!(!vis.contains("ls -la"), "params suppressed: {vis:?}");
        assert_eq!(sr.finished().calls.len(), 1, "call still parsed");
    }

    #[test]
    fn show_thinking_false_suppresses_thinking_but_keeps_visible_text() {
        let text = "<think>secret reasoning</think>visible answer";

        // Default: thinking is emitted to the think channel.
        let shown = run_chunked(text);
        assert_eq!(shown.sink().think, "secret reasoning");
        assert_eq!(shown.sink().visible.trim(), "visible answer");

        // Gated off: nothing on the think channel, prose unaffected (a leading
        // post-think separator newline may remain).
        let mut sr = StreamRenderer::new(Cap::default());
        sr.set_show_thinking(false);
        sr.push(text);
        sr.finish();
        assert_eq!(sr.sink().think, "", "thinking suppressed");
        assert_eq!(sr.sink().visible.trim(), "visible answer", "prose kept");
    }

    #[test]
    fn first_sentence_stops_at_a_terminator_or_newline_and_waits_otherwise() {
        assert_eq!(
            first_sentence("Tests pass. Now the docs.", false).as_deref(),
            Some("Tests pass.")
        );
        assert_eq!(
            first_sentence("Version 1.5 is fine? Yes", false).as_deref(),
            Some("Version 1.5 is fine?")
        );
        assert_eq!(
            first_sentence("Need to check group.rs\nthen", false).as_deref(),
            Some("Need to check group.rs")
        );
        assert_eq!(first_sentence("still going", false), None);
        assert_eq!(
            first_sentence("still going", true).as_deref(),
            Some("still going")
        );
        let long = "word ".repeat(60);
        let cut = first_sentence(&long, false).unwrap();
        assert!(
            cut.ends_with('…') && cut.chars().count() <= THINK_STATUS_CAP + 1,
            "{cut}"
        );
    }

    #[test]
    fn hidden_thinking_yields_one_status_line_per_block_when_asked() {
        let text =
            "<think>The read shows the trait is missing idle. I will add it.</think>\nAnswer";
        // Off by default: hidden thinking stays hidden.
        let mut quiet = StreamRenderer::new(Cap::default());
        quiet.set_show_thinking(false);
        quiet.push(text);
        quiet.finish();
        assert_eq!(quiet.sink().think, "");

        // On: exactly the first sentence, once, as ordinary visible output
        // (so the TUI gives it the same bullet and indent as an answer) in
        // markdown bold so it reads as a title, then the answer as usual.
        // Nothing reaches the dim thinking channel.
        let mut sr = StreamRenderer::new(Cap::default());
        sr.set_show_thinking(false);
        sr.set_think_status(true);
        for ch in text.chars() {
            sr.push(ch.to_string());
        }
        sr.finish();
        assert_eq!(sr.sink().think, "");
        assert_eq!(
            sr.sink().visible,
            "**The read shows the trait is missing idle.**\n\nAnswer"
        );

        // A block that ends before any terminator shows what it had.
        let mut cut = StreamRenderer::new(Cap::default());
        cut.set_show_thinking(false);
        cut.set_think_status(true);
        cut.begin_in_think();
        cut.push("Checking the fixture");
        cut.finish();
        assert_eq!(cut.sink().think, "");
        assert_eq!(cut.sink().visible, "**Checking the fixture**\n");

        // With thinking shown, the status peek is inert: the full text streams.
        let mut shown = StreamRenderer::new(Cap::default());
        shown.set_think_status(true);
        shown.push(text);
        shown.finish();
        assert_eq!(
            shown.sink().think,
            "The read shows the trait is missing idle. I will add it."
        );
    }

    fn run_charwise(text: &str) -> StreamRenderer<Cap> {
        let mut sr = StreamRenderer::new(Cap::default());
        for ch in text.chars() {
            sr.push(ch.to_string());
        }
        sr.finish();
        sr
    }

    const BASH_STANZA: &str = concat!(
        "<｜DSML｜tool_calls>",
        "<｜DSML｜invoke name=\"bash\">",
        "<｜DSML｜parameter name=\"command\">ls -la</｜DSML｜parameter｜>",
        "</｜DSML｜invoke｜>",
        "</｜DSML｜tool_calls｜>",
    );

    #[test]
    fn begin_in_think_routes_thinking_then_answer() {
        // The chat template opens <think> in the prefill prefix, so generation
        // streams thinking first and closes with a real </think> token.
        let mut sr = StreamRenderer::new(Cap::default());
        sr.begin_in_think();
        sr.push("weighing options</think>Final answer.");
        sr.finish();
        assert!(sr.sink().think.contains("weighing options"));
        assert!(sr.sink().visible.contains("Final answer."));
        assert!(!sr.sink().visible.contains("weighing options"));
        assert!(!sr.sink().visible.contains("think"));
    }

    #[test]
    fn provider_explicit_think_tags_route_correctly() {
        // Provider engines do NOT begin_in_think: their translator emits its own
        // <think>/</think> tags around reasoning. A turn that opens, reasons, and
        // closes must route cleanly, and — the regression that turned visible
        // output gray — a turn with NO reasoning must stay fully visible.
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push("<think>reasoning here</think>");
        sr.push("visible answer");
        sr.finish();
        assert!(sr.sink().think.contains("reasoning here"));
        assert!(!sr.sink().think.contains("visible answer"));
        assert!(sr.sink().visible.contains("visible answer"));

        // No reasoning at all: content is emitted directly and stays visible
        // (with begin_in_think this would have been misclassified as thinking).
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push("just an answer, no thinking");
        sr.finish();
        assert_eq!(sr.sink().visible, "just an answer, no thinking");
        assert_eq!(sr.sink().think, "");
    }

    /// Repro `~/.plank/repro/repro-1785161356.md`: mid-session the model wrote
    /// `<｜SSML｜…>` for the whole stanza. Every other byte was correct, but the
    /// call parsed as nothing, printed raw, and the turn ended with no tool
    /// error — so the model could not even retry. `MARKER_NAMES` accepts SSML
    /// as an alias; the stanza must dispatch exactly like the DSML spelling.
    #[test]
    fn ssml_misspelling_is_accepted_as_an_alias() {
        let text = concat!(
            "Let me look at the documents module.\n",
            "<｜SSML｜tool_calls>\n",
            "<｜SSML｜invoke name=\"bash\">\n",
            "<｜SSML｜parameter name=\"command\" string=\"true\">cat documents.rs",
            "</｜SSML｜parameter>\n",
            "</｜SSML｜invoke>\n",
            "</｜SSML｜tool_calls>",
        );
        for sr in [run_chunked(text), run_charwise(text)] {
            let vis = &sr.sink().visible;
            assert!(
                vis.contains("  💻 bash\n    ├─ command ─ cat documents.rs"),
                "{vis:?}"
            );
            assert!(!vis.contains("SSML"), "{vis:?}");
            let fin = sr.finished();
            assert_eq!(fin.calls.len(), 1);
            assert_eq!(fin.calls[0].name, "bash");
            assert_eq!(fin.calls[0].arg_value("command"), Some("cat documents.rs"));
            assert!(fin.error.is_none(), "{:?}", fin.error);
        }
    }

    /// The alias is per-tag, not per-stanza: the drift is a sampling slip on a
    /// spelled-out marker, so it can hit one tag and not the next.
    #[test]
    fn dsml_and_ssml_tags_mix_within_one_stanza() {
        let text = concat!(
            "<｜DSML｜tool_calls>",
            "<｜SSML｜invoke name=\"bash\">",
            "<｜DSML｜parameter name=\"command\">ls -la</｜SSML｜parameter>",
            "</｜DSML｜invoke>",
            "</｜SSML｜tool_calls>",
        );
        for sr in [run_chunked(text), run_charwise(text)] {
            let fin = sr.finished();
            assert_eq!(fin.calls.len(), 1);
            assert_eq!(fin.calls[0].arg_value("command"), Some("ls -la"));
            assert!(fin.error.is_none(), "{:?}", fin.error);
        }
    }

    /// The alias must not widen to any four letters: only the one misspelling
    /// the model actually produces is recovered, so unrelated markup in prose
    /// still passes through as text rather than becoming a tool call.
    #[test]
    fn unrelated_marker_names_are_still_plain_text() {
        let text = "<｜XSML｜tool_calls><｜XSML｜invoke name=\"bash\">";
        for sr in [run_chunked(text), run_charwise(text)] {
            assert!(sr.finished().calls.is_empty());
            assert_eq!(sr.sink().visible, text);
        }
    }

    #[test]
    fn prose_passes_through() {
        for sr in [run_chunked("Hello, world."), run_charwise("Hello, world.")] {
            assert_eq!(sr.sink().visible, "Hello, world.");
            assert_eq!(sr.sink().think, "");
            assert!(sr.finished().calls.is_empty());
            assert!(sr.finished().error.is_none());
        }
    }

    #[test]
    fn bash_stanza_hides_dsml_and_shows_banner() {
        let text = format!("Let me look.\n{BASH_STANZA}");
        for sr in [run_chunked(&text), run_charwise(&text)] {
            let vis = &sr.sink().visible;
            assert!(vis.starts_with("Let me look.\n"), "{vis:?}");
            assert!(
                vis.contains("  💻 bash\n    ├─ command ─ ls -la"),
                "{vis:?}"
            );
            assert!(!vis.contains("DSML"), "{vis:?}");
            let fin = sr.finished();
            assert_eq!(fin.calls.len(), 1);
            assert_eq!(fin.calls[0].name, "bash");
            assert_eq!(fin.calls[0].arg_value("command"), Some("ls -la"));
            assert!(fin.error.is_none());
        }
    }

    #[test]
    fn read_banner_shows_path_and_range() {
        let stanza = concat!(
            "<｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"read\">",
            "<｜DSML｜parameter name=\"path\" string=\"true\">src/main.rs</｜DSML｜parameter｜>",
            "</｜DSML｜invoke｜>",
            "</｜DSML｜tool_calls｜>",
        );
        for sr in [run_chunked(stanza), run_charwise(stanza)] {
            let vis = &sr.sink().visible;
            assert!(
                vis.contains("  📖 read\n    ├─ Reading src/main.rs 1:500...\n"),
                "{vis:?}"
            );
            assert!(!vis.contains("DSML"), "{vis:?}");
        }
    }

    #[test]
    fn read_banner_whole_file() {
        let stanza = concat!(
            "<｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"read\">",
            "<｜DSML｜parameter name=\"path\" string=\"true\">a.c</｜DSML｜parameter｜>",
            "<｜DSML｜parameter name=\"whole\">true</｜DSML｜parameter｜>",
            "</｜DSML｜invoke｜>",
            "</｜DSML｜tool_calls｜>",
        );
        let sr = run_chunked(stanza);
        assert!(
            sr.sink()
                .visible
                .contains("  📖 read\n    ├─ Reading a.c (whole file)...\n"),
            "{:?}",
            sr.sink().visible
        );
    }

    #[test]
    fn edit_diff_uses_minus_plus_prefixes() {
        let stanza = concat!(
            "<｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"edit\">",
            "<｜DSML｜parameter name=\"path\" string=\"true\">a.rs</｜DSML｜parameter｜>",
            "<｜DSML｜parameter name=\"old\">let a = 1;</｜DSML｜parameter｜>",
            "<｜DSML｜parameter name=\"new\">let a = 2;</｜DSML｜parameter｜>",
            "</｜DSML｜invoke｜>",
            "</｜DSML｜tool_calls｜>",
        );
        for sr in [run_chunked(stanza), run_charwise(stanza)] {
            let vis = &sr.sink().visible;
            assert!(vis.contains("  ✏️ edit\n    ├─ path ─ a.rs"), "{vis:?}");
            assert!(vis.contains("- let a = 1;"), "{vis:?}");
            assert!(vis.contains("+ let a = 2;"), "{vis:?}");
            assert!(!vis.contains("DSML"), "{vis:?}");
            assert_eq!(sr.finished().calls[0].arg_value("new"), Some("let a = 2;"));
        }
    }

    #[test]
    fn partial_marker_false_alarm_is_flushed() {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push("<｜DSM");
        // Nothing shown while the prefix is still ambiguous.
        assert_eq!(sr.sink().visible, "");
        sr.push("ok");
        sr.finish();
        assert_eq!(sr.sink().visible, "<｜DSMok");
        assert!(sr.finished().error.is_none());
    }

    #[test]
    fn partial_marker_flushed_at_stream_end() {
        // A held-back prefix containing a complete loose marker is flushed at
        // end of stream and then flagged by the plain-marker detector, exactly
        // as in the C reference.
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push("done <｜DSML｜tool_c");
        sr.finish();
        assert!(
            sr.sink().visible.starts_with("done <｜DSML｜"),
            "{:?}",
            sr.sink().visible
        );
        assert!(
            sr.sink().visible.contains("[invalid tool call: "),
            "{:?}",
            sr.sink().visible
        );
    }

    #[test]
    fn think_text_routes_to_think_sink() {
        let sr = run_chunked("<think>pondering</think>Answer.");
        assert_eq!(sr.sink().think, "pondering");
        assert!(
            sr.sink().visible.ends_with("Answer."),
            "{:?}",
            sr.sink().visible
        );
        assert!(!sr.sink().visible.contains("pondering"));
    }

    #[test]
    fn think_tag_split_across_pushes() {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push("<th");
        sr.push("ink>hidden</th");
        sr.push("ink>shown");
        sr.finish();
        assert_eq!(sr.sink().think, "hidden");
        assert!(
            sr.sink().visible.ends_with("shown"),
            "{:?}",
            sr.sink().visible
        );
    }

    #[test]
    fn dsml_inside_think_is_ignored_and_reported() {
        let text = format!("<think>{BASH_STANZA}</think>ok");
        for sr in [run_chunked(&text), run_charwise(&text)] {
            let fin = sr.finished();
            assert!(fin.dsml_in_think);
            // An ignored stanza must never surface as an executable call:
            // if `feed_dsml_byte`'s `Done` arm ever syncs `self.calls` before
            // checking `dsml_ignored` again, this call would leak through and
            // the turn loop would dispatch it despite the "ignored" notice.
            assert!(fin.calls.is_empty(), "{:?}", fin.calls);
            assert!(
                sr.sink().visible.contains(
                    "[tool call ignored: tool calling is not allowed inside <think></think>]"
                ),
                "{:?}",
                sr.sink().visible
            );
            assert!(!sr.sink().think.contains("DSML"), "{:?}", sr.sink().think);
        }
    }

    fn run_allowing_in_think(text: &str) -> StreamRenderer<Cap> {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.set_thinking_tool_calls(true);
        sr.push(text);
        sr.finish();
        sr
    }

    fn run_allowing_in_think_charwise(text: &str) -> StreamRenderer<Cap> {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.set_thinking_tool_calls(true);
        for ch in text.chars() {
            sr.push(ch.to_string());
        }
        sr.finish();
        sr
    }

    /// The model stopped mid-stanza inside `<think>`: the parser's own verdict
    /// would be "incomplete DSML tool call", which is true and useless — the
    /// markup was cut off only because the call had no business being there.
    /// The reported error is the placement rule.
    #[test]
    fn an_unfinished_in_think_stanza_reports_placement_not_syntax() {
        let mut sr = StreamRenderer::new(Cap::default());
        // Opens a stanza inside thinking and stops: no closing tags.
        sr.push("<think>let me look<｜DSML｜tool_calls><｜DSML｜invoke name=\"bash\">");
        sr.finish();
        let fin = sr.finished();
        assert!(fin.calls.is_empty(), "{:?}", fin.calls);
        assert!(fin.in_think_rejected, "rejected for placement");
        assert_eq!(fin.error, Some(IN_THINK_PROHIBITION));
        assert!(fin.ended_in_think);
    }

    /// The verdict belongs at the stanza's *stop* token, not its opening.
    ///
    /// From `repro-1785754509.md`: the model was reasoning about the correct
    /// syntax, wrote an opening `<｜DSML｜tool_calls>` as part of that thought,
    /// then closed the thinking block and emitted the real call. Judging at the
    /// opening threw the whole (correct, post-`</think>`) call away and told
    /// the model to stop calling tools inside thinking — which it had not done.
    #[test]
    fn a_stanza_opened_in_think_but_closed_after_it_is_dispatched() {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push("<think>the correct format is:\n\n<｜DSML｜tool_calls>\n</think>\n\n");
        sr.push("<｜DSML｜invoke name=\"bash\">");
        sr.push("<｜DSML｜parameter name=\"command\">ls -la</｜DSML｜parameter｜>");
        sr.push("</｜DSML｜invoke｜></｜DSML｜tool_calls｜>");
        sr.finish();
        let fin = sr.finished();
        assert_eq!(fin.calls.len(), 1, "{:?}", fin.calls);
        assert_eq!(fin.calls[0].arg_value("command"), Some("ls -la"));
        assert!(!fin.in_think_rejected, "the call closed outside thinking");
        assert!(fin.error.is_none(), "{:?}", fin.error);
        assert!(
            !sr.sink().visible.contains("[tool call ignored:"),
            "{:?}",
            sr.sink().visible
        );
    }

    /// Merely *mentioning* the markup while reasoning is not a tool call and
    /// must not poison the turn: with no stanza and no stop token there is
    /// nothing to block. The marker detector alone used to raise the
    /// prohibition at finish, so a model recalling its own syntax mid-thought
    /// got a tool error back and went off rewriting correct markup.
    #[test]
    fn dsml_mentioned_while_thinking_without_a_stop_token_is_not_rejected() {
        for text in [
            // A parameter line quoted mid-thought: DSML-shaped, but not an
            // opener, so no stanza is ever tracked.
            "<think>each arg is <｜DSML｜parameter name=\"x\" string=\"true\">v</｜DSML｜parameter｜>              inside the invoke</think>the answer",
            // A bare closing tag, the other half of the same recollection.
            "<think>and it ends with </｜DSML｜tool_calls｜> of course</think>the answer",
        ] {
            let sr = run_chunked(text);
            let fin = sr.finished();
            assert!(fin.calls.is_empty(), "{:?}", fin.calls);
            assert!(!fin.in_think_rejected, "nothing completed; {text}");
            assert_eq!(fin.error, None, "{text}");
            // The marker was still *seen* in thinking, which is reported as
            // information; it just is not an error any more.
            assert!(fin.dsml_in_think, "{text}");
            assert!(sr.sink().visible.contains("the answer"), "{text}");
        }
    }

    /// `</think>` is only a control token where it cannot be data. Inside a
    /// parameter value it is payload — this repo's own sources and docs contain
    /// the literal text — so it must reach the parser untouched. Swallowing it
    /// there would silently corrupt every file written about thinking blocks.
    #[test]
    fn think_close_inside_a_parameter_value_is_payload_not_a_control_token() {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push("<think>writing it up</think>");
        sr.push("<｜DSML｜tool_calls><｜DSML｜invoke name=\"write\">");
        sr.push("<｜DSML｜parameter name=\"content\">close it with </think> when done");
        sr.push("</｜DSML｜parameter｜></｜DSML｜invoke｜></｜DSML｜tool_calls｜>");
        sr.finish();
        let fin = sr.finished();
        assert_eq!(fin.calls.len(), 1, "{:?}", fin.calls);
        assert_eq!(
            fin.calls[0].arg_value("content"),
            Some("close it with </think> when done")
        );
        assert!(fin.error.is_none(), "{:?}", fin.error);
    }

    /// A thought that quotes the tag in backticks is talking about it, not
    /// ending: the quoted `</think>` stays thinking text and the block closes
    /// at the real token. Fed a byte at a time too, since the span state has
    /// to survive a tag held back across chunks.
    #[test]
    fn think_close_quoted_in_backticks_inside_think_is_text() {
        let text = "<think>the parser handles `</think>` inside values.\nmore</think>answer";
        for chunked in [false, true] {
            let mut sr = StreamRenderer::new(Cap::default());
            if chunked {
                for ch in text.chars() {
                    sr.push(ch.to_string());
                }
            } else {
                sr.push(text);
            }
            sr.finish();
            let cap = sr.sink();
            assert!(
                cap.think
                    .contains("handles `</think>` inside values.\nmore"),
                "chunked={chunked}: {:?}",
                cap.think
            );
            assert!(!cap.visible.contains("inside"), "{:?}", cap.visible);
            assert!(cap.visible.contains("answer"), "{:?}", cap.visible);
        }
    }

    /// An unmatched backtick cannot hold the thought open past its line: the
    /// span ends at the newline, so the real `</think>` still closes it.
    #[test]
    fn unmatched_backtick_in_think_does_not_swallow_the_close() {
        let sr = run_chunked("<think>a stray ` here\n</think>answer");
        assert!(
            sr.sink().visible.contains("answer"),
            "{:?}",
            sr.sink().visible
        );
        assert!(
            !sr.sink().think.contains("</think>"),
            "{:?}",
            sr.sink().think
        );
    }

    /// A stanza that both opens and closes inside thinking is still rejected —
    /// that is the trained rule — and it renders no banner on the way, since it
    /// never became a real call.
    #[test]
    fn a_stanza_wholly_inside_think_is_rejected_without_a_banner() {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push(format!("<think>thinking{BASH_STANZA}</think>done"));
        sr.finish();
        let fin = sr.finished();
        assert!(fin.calls.is_empty(), "{:?}", fin.calls);
        assert!(fin.in_think_rejected);
        assert_eq!(fin.error, Some(IN_THINK_PROHIBITION));
        assert!(
            !sr.sink().visible.contains("🛠️"),
            "no banner for a call that never happened: {:?}",
            sr.sink().visible
        );
    }

    /// A shorthand invoke (`<｜DSML｜edit>`) dispatches, so it must also draw a
    /// banner naming the tool — a call that runs invisibly is worse than one
    /// that is refused.
    #[test]
    fn shorthand_invoke_renders_a_banner() {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push("<｜DSML｜tool_calls><｜DSML｜bash>");
        sr.push("<｜DSML｜parameter name=\"command\" string=\"true\">ls -la</｜DSML｜parameter｜>");
        sr.push("</｜DSML｜invoke｜></｜DSML｜tool_calls｜>");
        sr.finish();
        let fin = sr.finished();
        assert_eq!(fin.calls.len(), 1, "{:?}", fin.calls);
        assert_eq!(fin.calls[0].name, "bash");
        assert!(
            sr.sink()
                .visible
                .contains("  💻 bash\n    ├─ command ─ ls -la"),
            "{:?}",
            sr.sink().visible
        );
        assert!(
            !sr.sink().visible.contains("DSML"),
            "{:?}",
            sr.sink().visible
        );
    }

    /// The parameter shorthand renders under its own name too — the same
    /// mirroring, one level down.
    #[test]
    fn shorthand_parameter_renders_under_its_element_name() {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push("<｜DSML｜tool_calls><｜DSML｜invoke name=\"bash\">");
        sr.push("<｜DSML｜command string=\"true\">ls -la</｜DSML｜invoke>");
        sr.push("</｜DSML｜invoke｜></｜DSML｜tool_calls｜>");
        sr.finish();
        let fin = sr.finished();
        assert_eq!(fin.calls.len(), 1, "{:?}", fin.calls);
        assert_eq!(fin.calls[0].arg_value("command"), Some("ls -la"));
        assert!(
            sr.sink()
                .visible
                .contains("  💻 bash\n    ├─ command ─ ls -la"),
            "{:?}",
            sr.sink().visible
        );
    }

    /// A completed stanza inside `<think>` reports the same placement error,
    /// rather than falling through to whatever the parser concluded.
    #[test]
    fn a_completed_in_think_stanza_reports_placement() {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push(format!("<think>thinking{BASH_STANZA}"));
        sr.finish();
        let fin = sr.finished();
        assert!(fin.calls.is_empty(), "the call must not be dispatched");
        assert!(fin.in_think_rejected);
        assert_eq!(fin.error, Some(IN_THINK_PROHIBITION));
    }

    /// With `engine.thinkingToolCalls` on, an in-think call is dispatched and
    /// there is nothing to report: the placement error must not leak into the
    /// allow path just because the marker was seen inside thinking.
    #[test]
    fn allowing_in_think_calls_reports_no_placement_error() {
        let text = format!("<think>{BASH_STANZA}</think>ok");
        let sr = run_allowing_in_think(&text);
        let fin = sr.finished();
        assert_eq!(fin.calls.len(), 1);
        assert!(!fin.in_think_rejected, "nothing was rejected");
        assert!(fin.error.is_none(), "{:?}", fin.error);
        assert!(fin.dsml_in_think, "the marker was still seen in thinking");
    }

    #[test]
    fn dsml_inside_think_is_executed_when_allowed() {
        let text = format!("<think>{BASH_STANZA}</think>ok");
        for sr in [
            run_allowing_in_think(&text),
            run_allowing_in_think_charwise(&text),
        ] {
            let fin = sr.finished();
            assert_eq!(fin.calls.len(), 1, "{:?}", fin.calls);
            assert_eq!(fin.calls[0].name, "bash");
            assert_eq!(fin.calls[0].arg_value("command"), Some("ls -la"));
            assert!(fin.error.is_none(), "{:?}", fin.error);
            assert!(
                !sr.sink().visible.contains("[tool call ignored:"),
                "{:?}",
                sr.sink().visible
            );
            // The banner renders like any other tool call, and raw DSML never
            // reaches either sink.
            assert!(
                sr.sink()
                    .visible
                    .contains("  💻 bash\n    ├─ command ─ ls -la"),
                "{:?}",
                sr.sink().visible
            );
            assert!(
                !sr.sink().visible.contains("DSML"),
                "{:?}",
                sr.sink().visible
            );
            assert!(!sr.sink().think.contains("DSML"), "{:?}", sr.sink().think);
        }
    }

    #[test]
    fn ended_in_think_reports_an_open_block() {
        // A stanza fired mid-thought: the stream ends with <think> still open.
        let sr = run_allowing_in_think(&format!("<think>let me look{BASH_STANZA}"));
        assert!(sr.finished().ended_in_think);

        // A closed block, and a stream that never thought at all, both report
        // false.
        let closed = run_allowing_in_think(&format!("<think>done</think>{BASH_STANZA}"));
        assert!(!closed.finished().ended_in_think);
        assert!(!run_chunked("plain answer").finished().ended_in_think);

        // A stanza inside a think block that then closes: the DSML marker
        // sets `dsml_active` mid-block, but `</think>` still arrives before
        // the stream ends, so the block is not open at finish.
        let stanza_then_close =
            run_allowing_in_think(&format!("<think>a{BASH_STANZA}</think>tail"));
        assert!(!stanza_then_close.finished().ended_in_think);
    }

    #[test]
    fn interrupted_stanza_reports_status() {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push("<｜DSML｜tool_calls><｜DSML｜invoke name=\"bash\">");
        sr.push("<｜DSML｜parameter name=\"command\">sleep 1");
        sr.finish();
        let vis = &sr.sink().visible;
        assert!(
            vis.contains("  💻 bash\n    ├─ command ─ sleep 1"),
            "{vis:?}"
        );
        assert!(vis.contains("[tool call interrupted]\n"), "{vis:?}");
        assert!(sr.finished().calls.is_empty());
    }

    #[test]
    fn incomplete_stanza_reports_incomplete_error() {
        let sr = run_chunked(concat!(
            "<｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"bash\">",
            "<｜DSML｜parameter name=\"command\">ls",
        ));
        assert_eq!(sr.finished().error, Some("incomplete DSML tool call"));
        assert!(sr.finished().calls.is_empty());
    }

    #[test]
    fn ended_mid_stanza_marks_only_a_stream_cut_inside_a_call() {
        let cut = run_chunked(concat!(
            "<｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"bash\">",
            "<｜DSML｜parameter name=\"command\">ls",
        ));
        assert!(cut.ended_mid_stanza());
        // Holding back a DSML-shaped marker counts; a lone `<` does not.
        assert!(run_chunked("about to call <｜DS").ended_mid_stanza());
        assert!(!run_chunked("if a <").ended_mid_stanza());
        assert!(!run_chunked("plain prose").ended_mid_stanza());
        let done = run_chunked(concat!(
            "<｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"bash\">",
            "<｜DSML｜parameter name=\"command\" string=\"true\">ls</｜DSML｜parameter>",
            "</｜DSML｜invoke>",
            "</｜DSML｜tool_calls>",
        ));
        assert!(!done.ended_mid_stanza());
        assert_eq!(done.finished().calls.len(), 1);
    }

    #[test]
    fn greedy_sampling_tracks_dsml_state() {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push("hello ");
        assert!(!sr.wants_greedy_sampling(), "prose");
        sr.push("<｜DS");
        assert!(sr.wants_greedy_sampling(), "DSML-shaped held prefix");
        sr.push("ML｜tool_calls><｜DSML｜invoke name=\"bash\">");
        assert!(sr.wants_greedy_sampling(), "structural markup");
        sr.push("<｜DSML｜parameter name=\"command\">ls -la");
        assert!(!sr.wants_greedy_sampling(), "free-form parameter value");
        sr.push("</｜DSML｜parameter");
        assert!(sr.wants_greedy_sampling(), "close tag streaming");
        sr.push("｜></｜DSML｜invoke｜></｜DSML｜tool_calls｜>");
        assert!(!sr.wants_greedy_sampling(), "stanza done");
    }

    #[test]
    fn edit_old_preflight_failure_is_reported_midstream() {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.set_preflight(|call| {
            assert_eq!(call.name, "edit");
            assert_eq!(call.arg_value("path"), Some("src/a.rs"));
            Err("old text is not a unique match".to_string())
        });
        sr.push(concat!(
            "<｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"edit\">",
            "<｜DSML｜parameter name=\"path\">src/a.rs</｜DSML｜parameter｜>",
            "<｜DSML｜parameter name=\"old\">nope</｜DSML｜parameter｜>",
        ));
        // The failure is recorded the moment `old` closes, before `new`.
        assert_eq!(
            sr.preflight_error(),
            Some(
                "edit old selector failed before new was generated: \
                 old text is not a unique match"
            )
        );
        sr.finish();
        assert!(
            sr.sink()
                .errors
                .contains("[tool call stopped: edit old selector failed]"),
            "{:?}",
            sr.sink().errors
        );
    }

    #[test]
    fn edit_old_preflight_pass_leaves_stream_clean() {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.set_preflight(|_| Ok(()));
        sr.push(concat!(
            "<｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"edit\">",
            "<｜DSML｜parameter name=\"path\">src/a.rs</｜DSML｜parameter｜>",
            "<｜DSML｜parameter name=\"old\">a</｜DSML｜parameter｜>",
            "<｜DSML｜parameter name=\"new\">b</｜DSML｜parameter｜>",
            "</｜DSML｜invoke｜>",
            "</｜DSML｜tool_calls｜>",
        ));
        sr.finish();
        assert!(sr.preflight_error().is_none());
        assert_eq!(sr.finished().calls.len(), 1);
        assert!(sr.finished().error.is_none());
    }

    #[test]
    fn malformed_stanza_suppresses_raw_and_reports_error() {
        let sr = run_chunked("<｜DSML｜tool_calls><b>");
        let vis = &sr.sink().visible;
        // The banner names the offending tag through the error channel...
        assert!(
            sr.sink()
                .errors
                .contains("[invalid tool call: unexpected DSML tag: <b>]"),
            "{:?}",
            sr.sink().errors
        );
        // ...but the raw stanza bytes never reach the screen.
        assert!(!vis.contains("tool_calls"), "{vis:?}");
        assert!(sr.finished().error.is_some());
    }

    /// A long-lived renderer -- the debug-console mirror, which keeps one
    /// renderer per connection rather than one per generation pass -- must not
    /// be killed by a DSML error. plank's own renderer is built fresh per pass,
    /// so freezing output there is scoped and correct; the console's spans the
    /// whole session, so the same freeze silently discarded every byte of every
    /// later pass and the window went dead after the first bad stanza. Freezing
    /// is therefore opt-in: the consumer that wants it asks for it.
    #[test]
    fn a_dsml_error_does_not_freeze_a_renderer_that_did_not_opt_in() {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push("junk \u{ff5c}DSML\u{ff5c} junk");
        // What the next pass over the same connection looks like to the console.
        sr.push("<think>reconsidering</think>Here is the corrected answer.");
        sr.finish();
        let vis = &sr.sink().visible;
        assert!(
            vis.contains("[invalid tool call: DSML markup outside a valid tool_calls block]"),
            "the error line must still render: {vis:?}"
        );
        assert!(
            vis.contains("Here is the corrected answer."),
            "output after the error must still render: {vis:?}"
        );
        // The error is still reported -- only the output freeze is opt-in.
        assert_eq!(
            sr.finished().error,
            Some("DSML markup outside a valid tool_calls block")
        );
    }

    /// The freeze itself, opted in, still works: this is what plank relies on
    /// so raw tool-call markup never spills to the user after a bad stanza.
    #[test]
    fn an_opted_in_renderer_still_freezes_on_a_dsml_error() {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.set_freeze_on_error(true);
        sr.push("junk \u{ff5c}DSML\u{ff5c} junk");
        sr.push("<think>reconsidering</think>Here is the corrected answer.");
        sr.finish();
        let vis = &sr.sink().visible;
        assert!(
            !vis.contains("Here is the corrected answer."),
            "frozen output must stay frozen: {vis:?}"
        );
    }

    #[test]
    fn loose_dsml_marker_is_flagged() {
        let sr = run_chunked("junk ｜DSML｜ junk");
        assert!(
            sr.sink()
                .visible
                .contains("[invalid tool call: DSML markup outside a valid tool_calls block]"),
            "{:?}",
            sr.sink().visible
        );
        assert_eq!(
            sr.finished().error,
            Some("DSML markup outside a valid tool_calls block")
        );
    }

    /// The model quoting a DSML marker while thinking used to set the sticky
    /// `dsml_in_think` flag, which disabled the loose-marker validator for the
    /// whole rest of the stream — so genuinely malformed markup in the answer
    /// went unreported and the turn ended with nothing for the model to correct.
    #[test]
    fn a_quoted_marker_in_think_does_not_disarm_the_loose_marker_validator() {
        let sr = run_chunked("<think>the ｜DSML｜ marker opens a call</think>junk ｜DSML｜ junk");
        assert_eq!(
            sr.finished().error,
            Some("DSML markup outside a valid tool_calls block"),
            "{:?}",
            sr.sink().visible
        );
    }

    /// A `</think>` inside a parameter value is consumed as content so a
    /// payload containing that literal text is not corrupted. When the stanza
    /// never completes, the token was the real control token: `in_think` must
    /// not stay stuck, or the stream is reported as having ended mid-thought
    /// and the cut-off call is misdiagnosed as an in-think placement error.
    #[test]
    fn a_think_close_swallowed_by_an_unfinished_stanza_still_ends_thinking() {
        let sr = run_chunked(concat!(
            "<think>",
            "<｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"write\">",
            "<｜DSML｜parameter name=\"content\">x</think>",
        ));
        let fin = sr.finished();
        assert!(!fin.ended_in_think, "in_think stayed stuck after </think>");
        assert!(
            !fin.in_think_rejected,
            "a call cut off after thinking closed is not an in-think call"
        );
        assert!(
            sr.sink().visible.contains("[tool call interrupted]"),
            "{:?}",
            sr.sink()
        );
    }

    /// The mirror case: a stanza that *completes* proves the `</think>` in its
    /// payload was content, so thinking is still open and the payload keeps the
    /// literal text.
    #[test]
    fn a_think_close_inside_a_valid_payload_stays_payload_text() {
        let sr = run_chunked(concat!(
            "<think>",
            "<｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"bash\">",
            "<｜DSML｜parameter name=\"command\">echo </think></｜DSML｜parameter｜>",
            "</｜DSML｜invoke｜>",
            "</｜DSML｜tool_calls｜>",
        ));
        let fin = sr.finished();
        assert!(fin.ended_in_think, "the thinking block never closed");
        assert_eq!(fin.calls.len(), 0, "an in-think stanza is not dispatched");
    }

    /// The banner renders as a tree: a stanza root, one `🔧` node per invoke,
    /// and a `├─` branch per parameter with long values indented under a rail.
    #[test]
    fn tree_banner_shape() {
        let stanza = concat!(
            "<｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"glob\">",
            "<｜DSML｜parameter name=\"pattern\">src/settings.rs</｜DSML｜parameter>",
            "</｜DSML｜invoke>",
            "<｜DSML｜invoke name=\"mcp__tokensave__tokensave_search\">",
            "<｜DSML｜parameter name=\"query\">Settings</｜DSML｜parameter>",
            "<｜DSML｜parameter name=\"limit\">15</｜DSML｜parameter>",
            "</｜DSML｜invoke>",
            "<｜DSML｜invoke name=\"bash\">",
            "<｜DSML｜parameter name=\"command\">cargo test\ncargo build</｜DSML｜parameter>",
            "</｜DSML｜invoke>",
            "</｜DSML｜tool_calls｜>",
        );
        let want = concat!(
            "🛠️ tool_calls\n",
            "  🔎 glob\n",
            "    ├─ pattern ─ src/settings.rs\n",
            "  🔌 mcp__tokensave__tokensave_search\n",
            "    ├─ query ─ Settings\n",
            "    ├─ limit ─ 15\n",
            "  💻 bash\n",
            "    ├─ command ─ cargo test\n",
            "    │  cargo build\n",
        );
        for sr in [run_chunked(stanza), run_charwise(stanza)] {
            assert_eq!(sr.sink().visible, want);
        }
    }

    #[test]
    fn implicit_invoke_opener_is_accepted() {
        let stanza = concat!(
            "<｜DSML｜invoke name=\"bash\">",
            "<｜DSML｜parameter name=\"command\">pwd</｜DSML｜parameter｜>",
            "</｜DSML｜invoke｜>",
            "</｜DSML｜tool_calls｜>",
        );
        for sr in [run_chunked(stanza), run_charwise(stanza)] {
            assert!(
                sr.sink()
                    .visible
                    .contains("  💻 bash\n    ├─ command ─ pwd"),
                "{:?}",
                sr.sink().visible
            );
            let fin = sr.finished();
            assert_eq!(fin.calls.len(), 1);
            assert_eq!(fin.calls[0].arg_value("command"), Some("pwd"));
        }
    }

    /// Regression for the repro captured after a weights update: every turn
    /// opened with `<｜DSML｜tool_calls｜>`, which matched no opener form, so the
    /// stanza streamed as prose and the inner `<｜DSML｜invoke` tripped the
    /// loose-marker detector instead of dispatching the tool.
    #[test]
    fn opener_with_trailing_bar_is_accepted() {
        let stanza = concat!(
            "<｜DSML｜tool_calls｜>",
            "<｜DSML｜invoke name=\"bash\">",
            "<｜DSML｜parameter name=\"command\" string=\"true\">pwd</｜DSML｜parameter｜>",
            "</｜DSML｜invoke｜>",
            "</｜DSML｜tool_calls｜>",
        );
        for sr in [run_chunked(stanza), run_charwise(stanza)] {
            let fin = sr.finished();
            assert_eq!(fin.error, None);
            assert_eq!(fin.calls.len(), 1);
            assert_eq!(fin.calls[0].name, "bash");
            assert_eq!(fin.calls[0].arg_value("command"), Some("pwd"));
        }
    }

    /// Second recorded repro: the parameter written as its own element, closed
    /// with `</｜DSML｜invoke>`. Rejecting it cost three turns and ended with the
    /// model breaking the think gate, so the shorthand dispatches instead.
    #[test]
    fn shorthand_parameter_element_dispatches() {
        let stanza = concat!(
            "<｜DSML｜tool_calls｜>",
            "<｜DSML｜invoke name=\"bash\">",
            "<｜DSML｜command string=\"true\">ls</｜DSML｜invoke>",
            "</｜DSML｜invoke>",
            "</｜DSML｜tool_calls｜>",
        );
        for sr in [run_chunked(stanza), run_charwise(stanza)] {
            let fin = sr.finished();
            assert_eq!(fin.error, None);
            assert_eq!(fin.calls.len(), 1);
            assert_eq!(fin.calls[0].name, "bash");
            assert_eq!(fin.calls[0].arg_value("command"), Some("ls"));
        }
    }

    #[test]
    fn write_content_streams_without_label() {
        let stanza = concat!(
            "<｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"write\">",
            "<｜DSML｜parameter name=\"path\" string=\"true\">x.txt</｜DSML｜parameter｜>",
            "<｜DSML｜parameter name=\"content\">line one\nline two</｜DSML｜parameter｜>",
            "</｜DSML｜invoke｜>",
            "</｜DSML｜tool_calls｜>",
        );
        for sr in [run_chunked(stanza), run_charwise(stanza)] {
            let vis = &sr.sink().visible;
            assert!(vis.contains("  📝 write\n    ├─ path ─ x.txt"), "{vis:?}");
            // The content now previews on the dim (think) channel, not visible.
            assert!(!vis.contains("line one"), "{vis:?}");
            assert!(
                sr.sink().think.contains("line one\nline two"),
                "{:?}",
                sr.sink().think
            );
            assert!(!vis.contains("content:"), "{vis:?}");
            assert!(!vis.contains("DSML"), "{vis:?}");
        }
    }

    #[test]
    fn post_think_whitespace_gap_is_swallowed() {
        let sr = run_chunked("<think>x</think>\n\n  Answer");
        assert!(
            sr.sink().visible.ends_with("Answer"),
            "{:?}",
            sr.sink().visible
        );
        assert!(!sr.sink().visible.contains("\n\n  Answer"));
    }

    #[test]
    fn charwise_and_chunked_agree() {
        let text = format!("hi <not dsml> there\n{BASH_STANZA}");
        let a = run_chunked(&text);
        let b = run_charwise(&text);
        assert_eq!(a.sink().visible, b.sink().visible);
        assert_eq!(a.finished().calls, b.finished().calls);
    }

    #[test]
    fn tool_error_logging_honors_the_opt_out_env_var() {
        use std::ffi::OsStr;
        // The e2e harness sets this when spawning the binary so fixture stanzas
        // never enter the developer's real ~/.plank log, where they previously
        // outnumbered genuine model failures four to one.
        assert!(!super::logging_enabled_for(Some(OsStr::new("1"))));
        assert!(super::logging_enabled_for(None));
        // Only an exact "1" disables it; anything else is not an opt-out.
        assert!(super::logging_enabled_for(Some(OsStr::new("0"))));
    }
    /// One `StreamRenderer` must be able to parse more than one stanza.
    /// `DsmlParser::feed` no-ops at `Done`, so before the reset in
    /// `start_dsml` the *second* stanza dissolved: its calls were dropped and
    /// its raw markup streamed to the screen, where the loose-marker validator
    /// blamed the model for "DSML markup outside a valid `tool_calls` block" —
    /// a stanza that was byte-perfect. Two renderers outlive a single stanza
    /// (the debug-console mirror, one per connection, and transcript replay),
    /// and the model itself emits a second block after the first close in
    /// roughly 0.6% of recorded stanzas.
    #[test]
    fn a_second_stanza_in_one_renderer_still_parses() {
        let stanza = |name: &str, path: &str| {
            format!(
                "<\u{ff5c}DSML\u{ff5c}tool_calls>\n<\u{ff5c}DSML\u{ff5c}invoke name=\"{name}\">\n\
                 <\u{ff5c}DSML\u{ff5c}parameter name=\"path\" string=\"true\">{path}</\u{ff5c}DSML\u{ff5c}parameter>\n\
                 </\u{ff5c}DSML\u{ff5c}invoke>\n</\u{ff5c}DSML\u{ff5c}tool_calls>"
            )
        };
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push(format!(
            "<think>a</think>first.\n\n{}",
            stanza("read", "A.md")
        ));
        sr.push(format!(
            "<think>b</think>second.\n\n{}",
            stanza("read", "B.md")
        ));
        sr.finish();
        let vis = &sr.sink().visible;
        assert_eq!(sr.finished().error, None, "{vis:?}");
        let calls = sr.finished().calls.to_vec();
        assert_eq!(calls.len(), 2, "both stanzas must dispatch: {calls:?}");
        assert_eq!(calls[0].args[0].value, "A.md");
        assert_eq!(calls[1].args[0].value, "B.md");
        // And none of the second stanza's markup leaked to the screen. The
        // check is against the marker spelling, not the bare word: the tree
        // banner's own root line reads "🛠️ tool_calls".
        assert!(!vis.contains("｜tool_calls"), "{vis:?}");
        assert!(!vis.contains("parameter name="), "{vis:?}");
    }

    /// A parse error must survive the parser reset a later stanza performs,
    /// which is why it is hoisted onto the renderer when it is reported.
    #[test]
    fn a_parse_error_survives_a_later_stanza_reset() {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push("<think>a</think><\u{ff5c}DSML\u{ff5c}tool_calls><b>");
        sr.push(
            "<\u{ff5c}DSML\u{ff5c}tool_calls>\n<\u{ff5c}DSML\u{ff5c}invoke name=\"read\">\n\
             <\u{ff5c}DSML\u{ff5c}parameter name=\"path\" string=\"true\">A.md</\u{ff5c}DSML\u{ff5c}parameter>\n\
             </\u{ff5c}DSML\u{ff5c}invoke>\n</\u{ff5c}DSML\u{ff5c}tool_calls>",
        );
        sr.finish();
        assert_eq!(
            sr.finished().error,
            Some("unexpected DSML tag: <b>"),
            "{:?}",
            sr.sink().visible
        );
    }

    /// The pass-stopping signal the agent reads: set at an accepted stop
    /// token, and never by a stanza thrown away for sitting inside `<think>`,
    /// which the model still has to retry.
    #[test]
    fn tool_stanza_complete_tracks_an_accepted_stop_token() {
        let stanza = "<\u{ff5c}DSML\u{ff5c}tool_calls>\n<\u{ff5c}DSML\u{ff5c}invoke name=\"read\">\n\
                      <\u{ff5c}DSML\u{ff5c}parameter name=\"path\" string=\"true\">A.md</\u{ff5c}DSML\u{ff5c}parameter>\n\
                      </\u{ff5c}DSML\u{ff5c}invoke>\n</\u{ff5c}DSML\u{ff5c}tool_calls>";
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push("<think>still reasoning.");
        assert!(!sr.tool_stanza_complete());
        sr.push(format!("</think>ok\n\n{stanza}"));
        assert!(sr.tool_stanza_complete());

        // Strict parity mode: the same stanza inside thinking is discarded, so
        // the pass must run on rather than stop on it.
        let mut in_think = StreamRenderer::new(Cap::default());
        in_think.push(format!("<think>{stanza}"));
        in_think.finish();
        assert!(
            !in_think.tool_stanza_complete(),
            "{:?}",
            in_think.sink().visible
        );
    }

    #[test]
    fn repo_relative_strips_base_prefix() {
        let base = std::path::Path::new("/Users/x/proj");
        assert_eq!(
            repo_relative("/Users/x/proj/src/foo.rs", base),
            "src/foo.rs"
        );
    }

    #[test]
    fn repo_relative_leaves_outside_paths_absolute() {
        let base = std::path::Path::new("/Users/x/proj");
        assert_eq!(
            repo_relative("/tmp/other/main.rs", base),
            "/tmp/other/main.rs"
        );
    }

    #[test]
    fn repo_relative_passes_through_already_relative() {
        let base = std::path::Path::new("/Users/x/proj");
        assert_eq!(repo_relative("src/foo.rs", base), "src/foo.rs");
    }

    #[test]
    fn repo_relative_handles_base_itself() {
        let base = std::path::Path::new("/Users/x/proj");
        // The base dir with a trailing slash strips to empty -> keep the path.
        assert_eq!(repo_relative("/Users/x/proj", base), "/Users/x/proj");
    }
}

#[cfg(test)]
mod dialect_tests {
    use super::*;
    use crate::syntax::ToolSyntax;

    /// Minimal capturing sink. Banners and errors land in `visible` too, so a
    /// single string shows what the terminal would have seen.
    #[derive(Debug, Default)]
    struct Cap {
        visible: String,
    }

    impl RenderSink for Cap {
        fn visible_text(&mut self, text: &str) {
            self.visible.push_str(text);
        }
        fn think_text(&mut self, _text: &str) {}
    }

    /// Markup from the retired Qwen dialect. Kept as a sample of foreign
    /// XML-ish tool markup that no dialect plank speaks may react to.
    const FOREIGN_CALL: &str = "<tool_call>\n<function=read>\n<parameter=path>\nsrc/a.rs\n</parameter>\n</function>\n</tool_call>";

    fn run(text: &str) -> StreamRenderer<Cap> {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push(text);
        sr.finish();
        sr
    }

    /// Ordinary prose that merely contains a `<` must stream through
    /// untouched — the start detector holds from `<`.
    #[test]
    fn prose_with_angle_brackets_is_untouched() {
        let sr = run("use a < b and Vec<String> here.");
        let done = sr.finished();
        assert!(done.calls.is_empty());
        // Checked explicitly: this test passed all the way through the loop
        // bug, because it only ever looked at `calls`. A phantom "incomplete
        // tool call" here is fed back to a model that did nothing wrong.
        assert_eq!(done.error, None, "no phantom error");
        assert!(
            sr.sink.visible.contains("Vec<String>"),
            "prose intact: {}",
            sr.sink.visible
        );
    }

    /// The same thing with no angle bracket anywhere: the plainest possible
    /// answer, which is what every turn after a tool result looks like.
    #[test]
    fn a_plain_answer_reports_no_error() {
        let sr = run("probe.txt contains one line: hello from plank.");
        let done = sr.finished();
        assert!(done.calls.is_empty());
        assert_eq!(done.error, None);
    }

    /// `<tool_call>` markup is the Qwen dialect, and is adopted as such from
    /// any starting dialect.
    ///
    /// This reverses what mainline asserted while Qwen was retired: the same
    /// bytes were then the canonical *foreign* markup, and the pseudo-tool
    /// detector told the model to use DSML instead. The two readings cannot
    /// coexist — it is one stanza — and dispatching it is the one that serves
    /// a caller who cannot know the model, which is the case this dialect was
    /// restored for. The cost is that a `DeepSeek` model which mistakenly
    /// writes Qwen markup now has its call run rather than being corrected.
    #[test]
    fn foreign_xml_markup_is_read_as_the_qwen_dialect() {
        for syntax in [ToolSyntax::Dsml, ToolSyntax::Dsml41] {
            let mut sr = StreamRenderer::with_syntax(Cap::default(), syntax);
            sr.push(FOREIGN_CALL);
            sr.finish();
            let done = sr.finished();
            assert_eq!(done.error, None, "{syntax:?}: a clean stanza");
            assert_eq!(done.calls.len(), 1, "{syntax:?}: dispatched");
            assert_eq!(done.calls[0].name, "read");
        }
    }

    /// V4.1 speaks the same DSML shape with a leading space and a shorter
    /// outer tag name. Fed one byte at a time, the detector must still find
    /// the opener and hide every scrap of markup from the sink.
    #[test]
    fn v41_stream_detects_a_stanza_and_hides_its_markup() {
        let mut sr = StreamRenderer::with_syntax(Cap::default(), ToolSyntax::Dsml41);
        let text = concat!(
            "before\n",
            "<\u{ff5c}DSML\u{ff5c} calls>\n",
            "<\u{ff5c}DSML\u{ff5c} invoke name=\"read\">\n",
            "<\u{ff5c}DSML\u{ff5c} parameter name=\"path\" string=\"true\">src/a.rs",
            "</\u{ff5c}DSML\u{ff5c} parameter>\n",
            "</\u{ff5c}DSML\u{ff5c} invoke>\n",
            "</\u{ff5c}DSML\u{ff5c} calls>"
        );
        let mut buf = [0u8; 4];
        for ch in text.chars() {
            sr.push(&*ch.encode_utf8(&mut buf));
        }
        sr.finish();
        let calls = sr.finished().calls;
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read");
        assert!(
            !sr.sink().visible.contains("DSML"),
            "markup leaked to the sink: {:?}",
            sr.sink().visible
        );
        // The banner is painted by the display scan, which matches the inner
        // tags by name; with V4 names it silently paints nothing at all.
        let visible = &sr.sink().visible;
        assert!(visible.contains("read"), "no tool banner: {visible:?}");
        assert!(
            visible.contains("src/a.rs"),
            "no parameter value: {visible:?}"
        );
    }

    /// A renderer that was never told which model it is reading picks the
    /// dialect up from the opener. This is the case every consumer without a
    /// model name is in — the debug console renders bytes off a socket, and a
    /// replayed transcript may hold either dialect — and before the opener
    /// carried the answer, a V4.1 stanza reaching a default renderer streamed
    /// out as raw markup with its calls dropped.
    #[test]
    fn a_default_renderer_adopts_the_dialect_its_opener_names() {
        for syntax in ToolSyntax::ALL {
            let tags = syntax
                .dsml_tags()
                .expect("ToolSyntax::ALL lists only DSML dialects");
            let bar = "\u{ff5c}";
            let mut sr = StreamRenderer::new(Cap::default());
            sr.push(format!(
                "{start}\n{invoke} name=\"read\">\n\
                 <{bar}DSML{bar}{param} name=\"path\" string=\"true\">src/a.rs\
                 </{bar}DSML{bar}{param}>\n\
                 </{bar}DSML{bar}{inv}>\n\
                 </{bar}DSML{bar}{calls}>",
                start = tags.start,
                invoke = tags.invoke,
                param = tags.param_name,
                inv = tags.invoke_name,
                calls = tags.calls_name,
            ));
            sr.finish();
            let calls = sr.finished().calls;
            assert_eq!(calls.len(), 1, "{syntax:?}: {:?}", sr.sink().visible);
            assert_eq!(calls[0].name, "read");
            assert_eq!(calls[0].arg_value("path"), Some("src/a.rs"));
            assert_eq!(sr.syntax(), syntax, "{syntax:?}: dialect adopted");
            assert!(
                !sr.sink().visible.contains("DSML"),
                "{syntax:?}: markup leaked: {:?}",
                sr.sink().visible
            );
        }
    }

    /// One renderer outlives one stanza — the debug console keeps one per
    /// connection, and transcript replay streams a whole message through one —
    /// so the dialect is re-read at every opener rather than latched at the
    /// first. A V4 stanza following a V4.1 one must still parse.
    #[test]
    fn each_stanza_is_read_in_the_dialect_of_its_own_opener() {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push(concat!(
            "<\u{ff5c}DSML\u{ff5c} calls>\n",
            "<\u{ff5c}DSML\u{ff5c} invoke name=\"read\">\n",
            "<\u{ff5c}DSML\u{ff5c} parameter name=\"path\" string=\"true\">a",
            "</\u{ff5c}DSML\u{ff5c} parameter>\n",
            "</\u{ff5c}DSML\u{ff5c} invoke>\n",
            "</\u{ff5c}DSML\u{ff5c} calls>"
        ));
        sr.push("between\n");
        sr.push(concat!(
            "<\u{ff5c}DSML\u{ff5c}tool_calls>\n",
            "<\u{ff5c}DSML\u{ff5c}invoke name=\"list\">\n",
            "<\u{ff5c}DSML\u{ff5c}parameter name=\"path\" string=\"true\">b",
            "</\u{ff5c}DSML\u{ff5c}parameter>\n",
            "</\u{ff5c}DSML\u{ff5c}invoke>\n",
            "</\u{ff5c}DSML\u{ff5c}tool_calls>"
        ));
        sr.finish();
        let calls = sr.finished().calls;
        let names: Vec<&str> = calls.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["read", "list"], "{:?}", sr.sink().visible);
        assert_eq!(calls[1].arg_value("path"), Some("b"));
    }

    /// The C accepts a bare invoke opener as an implicit `calls` wrapper
    /// (`agent_stream_normal_byte`); the replayed canonical invoke must be the
    /// dialect's, not V4's.
    #[test]
    fn v41_implicit_invoke_without_the_outer_wrapper_still_calls() {
        let mut sr = StreamRenderer::with_syntax(Cap::default(), ToolSyntax::Dsml41);
        sr.push(concat!(
            "<\u{ff5c}DSML\u{ff5c} invoke name=\"read\">\n",
            "<\u{ff5c}DSML\u{ff5c} parameter name=\"path\" string=\"true\">x",
            "</\u{ff5c}DSML\u{ff5c} parameter>\n",
            "</\u{ff5c}DSML\u{ff5c} invoke>\n",
            "</\u{ff5c}DSML\u{ff5c} calls>"
        ));
        sr.finish();
        assert_eq!(sr.finished().calls.len(), 1);
    }

    /// Upstream `bd66c40` added `&& !sr->dsml_start_len` to the post-thinking
    /// whitespace suppressor, so a partially matched opener is no longer eaten.
    /// It is a real fix and applies to the V4 path too.
    ///
    /// The gap suppressor exists to hide the blank lines `DeepSeek` emits after
    /// `</think>`. While an opener is half-matched those bytes are not a gap:
    /// swallowing one silently spliced two non-adjacent runs into a "complete"
    /// opener, fabricating a stanza the model never wrote. With the guard the
    /// whitespace survives, the bogus opener is abandoned, and the held bytes
    /// are flushed verbatim instead of vanishing.
    #[test]
    fn post_think_gap_does_not_swallow_a_started_opener() {
        for syntax in [ToolSyntax::Dsml, ToolSyntax::Dsml41] {
            let tags = syntax
                .dsml_tags()
                .expect("ToolSyntax::ALL lists only DSML dialects");
            let mut sr = StreamRenderer::with_syntax(Cap::default(), syntax);
            sr.push("<think>reasoning</think>");
            sr.push(&tags.start[..tags.start.len() - 1]);
            sr.push(" ");
            sr.push(&tags.start[tags.start.len() - 1..]);
            sr.finish();
            assert!(
                sr.sink().visible.contains(&format!("{} ", tags.calls_name)),
                "{syntax:?}: the gap ate a byte of a half-matched opener: {:?}",
                sr.sink().visible
            );
            assert!(
                sr.finished().calls.is_empty(),
                "{syntax:?}: fabricated a stanza across the gap"
            );
        }
    }
}

#[cfg(test)]
mod qwen_dialect_tests {
    use super::*;

    /// Minimal capturing sink. Banners and errors land in `visible` too, so a
    /// single string shows what the terminal would have seen.
    #[derive(Debug, Default)]
    struct Cap {
        visible: String,
        think: String,
    }

    impl RenderSink for Cap {
        fn visible_text(&mut self, text: &str) {
            self.visible.push_str(text);
        }
        fn think_text(&mut self, text: &str) {
            self.think.push_str(text);
        }
    }

    const CALL: &str = "<tool_call>\n<function=read>\n<parameter=path>\nsrc/a.rs\n</parameter>\n</function>\n</tool_call>";

    /// A plain renderer, told nothing about the model: the stanza opener is
    /// what names the dialect, exactly as it does for the two DSML dialects.
    fn run(text: &str) -> StreamRenderer<Cap> {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.push(text);
        sr.finish();
        sr
    }

    /// A renderer built from the *model family* — `ToolSyntax::Qwen`, not just
    /// a Qwen stanza arriving at an untold renderer — must render a parameter
    /// value to completion.
    ///
    /// This is where the two Qwen efforts met. The dialect layer kept Qwen in
    /// its own `Dialect` enum, so `self.syntax` could never be `Qwen` and the
    /// display scan reached for a DSML tag table unconditionally. Once the
    /// model family started selecting the dialect that became reachable and
    /// aborted the render mid-stanza. Every unit test still passed; only
    /// loading the model caught it, which is why this one exists.
    #[test]
    fn a_family_selected_qwen_renderer_completes_a_parameter_value() {
        let mut sr = StreamRenderer::with_syntax(Cap::default(), ToolSyntax::Qwen);
        sr.push(CALL);
        sr.finish();
        let done = sr.finished();
        assert_eq!(done.calls.len(), 1, "{:?}", sr.sink().visible);
        assert_eq!(done.calls[0].name, "read");
        assert_eq!(done.calls[0].arg_value("path"), Some("src/a.rs"));
        assert_eq!(done.error, None);
    }

    #[test]
    fn a_gemma_stanza_is_parsed_into_a_call() {
        let mut sr = StreamRenderer::with_syntax(Cap::default(), ToolSyntax::Gemma);
        sr.push("Let me look.\n<|tool_call>call:read{path:<|\"|>Cargo.toml<|\"|>}<tool_call|>");
        sr.finish();
        let done = sr.finished();
        assert_eq!(done.calls.len(), 1, "{:?}", sr.sink().visible);
        assert_eq!(done.calls[0].name, "read");
        assert_eq!(done.calls[0].arg_value("path"), Some("Cargo.toml"));
        assert_eq!(done.error, None);
    }

    /// The display side of a Gemma stanza: a banner naming the tool and its
    /// path, and none of the dialect's raw markup.
    #[test]
    fn a_gemma_stanza_renders_a_banner_not_markup() {
        let mut sr = StreamRenderer::with_syntax(Cap::default(), ToolSyntax::Gemma);
        sr.push("<|tool_call>call:read{path:<|\"|>Cargo.toml<|\"|>}<tool_call|>");
        sr.finish();
        let shown = &sr.sink().visible;
        assert!(shown.contains("Reading Cargo.toml"), "{shown:?}");
        assert!(!shown.contains("<|tool_call>"), "{shown:?}");
        assert!(!shown.contains("<|\"|>"), "{shown:?}");
    }

    /// Two stanzas in one pass both reach dispatch.
    #[test]
    fn two_gemma_stanzas_both_become_calls() {
        let mut sr = StreamRenderer::with_syntax(Cap::default(), ToolSyntax::Gemma);
        sr.push(concat!(
            "<|tool_call>call:read{path:<|\"|>a.rs<|\"|>}<tool_call|>",
            "<|tool_call>call:bash{command:<|\"|>ls<|\"|>}<tool_call|>",
        ));
        sr.finish();
        let done = sr.finished();
        assert_eq!(done.error, None, "{:?}", sr.sink().visible);
        let names: Vec<_> = done.calls.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["read", "bash"]);
        assert!(sr.parser.is_gemma());
    }

    /// Unlike DSML and Qwen, which adopt each other's openers, the Gemma
    /// opener is recognized only by a renderer built for Gemma. A `DeepSeek`
    /// or Qwen stream that spells it is quoting it: no call, no error, and
    /// the bytes stream through as text.
    #[test]
    fn a_dsml_or_qwen_renderer_streams_a_gemma_opener_as_text() {
        let text = "see <|tool_call>call:x{}<tool_call|> here";
        for syntax in [ToolSyntax::Dsml, ToolSyntax::Dsml41, ToolSyntax::Qwen] {
            let mut sr = StreamRenderer::with_syntax(Cap::default(), syntax);
            sr.push(text);
            sr.finish();
            let done = sr.finished();
            assert!(done.calls.is_empty(), "{syntax:?}: {:?}", done.calls);
            assert_eq!(done.error, None, "{syntax:?}");
            assert_eq!(sr.sink().visible, text, "{syntax:?}: verbatim");
        }
    }

    /// An untold renderer (the debug console) reads `<tool_call>` as Qwen; a
    /// Flint stanza then fails there, unless Flint sniffing is on, which
    /// re-reads it as Flint. A real Qwen stanza still parses as Qwen.
    #[test]
    fn an_untold_renderer_sniffs_flint_after_the_shared_opener() {
        const FLINT: &str =
            "<tool_call>bash<arg_key>command</arg_key><arg_value>pwd && ls</arg_value></tool_call>";
        let mut plain = StreamRenderer::new(Cap::default());
        plain.push("<think>plan</think>");
        plain.push(FLINT);
        plain.finish();
        assert!(
            plain
                .finished()
                .error
                .is_some_and(|e| e.contains("<function=")),
            "without sniffing it reads as a malformed Qwen call"
        );

        let mut sr = StreamRenderer::new(Cap::default());
        sr.set_flint_sniffing(true);
        sr.push("<think>plan</think>");
        sr.push(FLINT);
        sr.finish();
        let done = sr.finished();
        assert_eq!(done.error, None, "{:?}", sr.sink().visible);
        assert_eq!(done.calls.len(), 1);
        assert_eq!(done.calls[0].name, "bash");
        assert_eq!(done.calls[0].args[0].value, "pwd && ls");

        let mut qwen = StreamRenderer::new(Cap::default());
        qwen.set_flint_sniffing(true);
        qwen.push("<think>plan</think>");
        qwen.push("<tool_call>\n<function=read>\n<parameter=path>\nsrc/a.rs\n</parameter>\n</function>\n</tool_call>");
        qwen.finish();
        let done = qwen.finished();
        assert_eq!(done.error, None, "{:?}", qwen.sink().visible);
        assert_eq!(done.calls[0].name, "read");
    }

    /// A renderer that cannot know its dialect (the debug console) opts in to
    /// the Gemma opener and then adopts it at the stanza, as it adopts DSML
    /// and Qwen; a DSML stanza after it still parses as DSML.
    #[test]
    fn an_opted_in_untold_renderer_adopts_gemma_then_dsml() {
        let mut sr = StreamRenderer::new(Cap::default());
        sr.set_gemma_opener(true);
        sr.push("<think>plan</think>");
        sr.push("<|tool_call>call:read{path:<|\"|>a.rs<|\"|>,max_lines:20}<tool_call|>");
        sr.finish();
        let done = sr.finished();
        assert_eq!(done.error, None, "{:?}", sr.sink().visible);
        let names: Vec<_> = done.calls.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["read"]);
        assert!(
            !sr.sink().visible.contains("<|\"|>"),
            "{:?}",
            sr.sink().visible
        );

        let mut sr = StreamRenderer::new(Cap::default());
        sr.set_gemma_opener(true);
        sr.push(concat!(
            "<|tool_call>call:read{path:<|\"|>a.rs<|\"|>}<tool_call|>",
            "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"bash\">\n",
            "<｜DSML｜parameter name=\"command\" string=\"true\">ls</｜DSML｜parameter>\n",
            "</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
        ));
        sr.finish();
        let done = sr.finished();
        assert_eq!(done.error, None, "{:?}", sr.sink().visible);
        let names: Vec<_> = done.calls.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["read", "bash"]);
    }

    const FLINT_CALL: &str = "<tool_call>read<arg_key>path</arg_key><arg_value>Cargo.toml</arg_value><arg_key>max_lines</arg_key><arg_value>20</arg_value></tool_call>";

    /// A renderer built for Flint reads `<tool_call>` as a Flint stanza: one
    /// call with typed arguments, and a banner naming the tool rather than
    /// the dialect's raw markup.
    #[test]
    fn a_flint_stanza_is_parsed_into_a_call_with_a_banner() {
        let mut sr = StreamRenderer::with_syntax(Cap::default(), ToolSyntax::Flint);
        sr.push("Let me look.\n");
        sr.push(FLINT_CALL);
        sr.finish();
        let done = sr.finished();
        assert_eq!(done.error, None, "{:?}", sr.sink().visible);
        assert_eq!(done.calls.len(), 1, "{:?}", sr.sink().visible);
        let call = &done.calls[0];
        assert_eq!(call.name, "read");
        assert_eq!(call.arg_value("path"), Some("Cargo.toml"));
        assert!(!call.args[1].is_string, "20 is JSON");
        assert!(sr.parser.is_flint());
        let shown = &sr.sink().visible;
        assert!(shown.contains("Reading Cargo.toml"), "{shown:?}");
        assert!(!shown.contains("<arg_key>"), "{shown:?}");
        assert!(!shown.contains("<tool_call>"), "{shown:?}");
    }

    /// Inkling streams as Flint's text stanza, so its renderer parses the
    /// same call the Flint renderer does.
    #[test]
    fn an_inkling_stanza_is_parsed_like_a_flint_one() {
        let mut sr = StreamRenderer::with_syntax(Cap::default(), ToolSyntax::Inkling);
        sr.push("Let me look.\n");
        sr.push(FLINT_CALL);
        sr.finish();
        let done = sr.finished();
        assert_eq!(done.error, None, "{:?}", sr.sink().visible);
        assert_eq!(done.calls.len(), 1, "{:?}", sr.sink().visible);
        let call = &done.calls[0];
        assert_eq!(call.name, "read");
        assert_eq!(call.arg_value("path"), Some("Cargo.toml"));
        assert!(!call.args[1].is_string, "20 is JSON");
        assert!(sr.parser.is_flint());
    }

    /// The banner names a non-read tool and shows each argument.
    #[test]
    fn a_flint_banner_shows_the_tool_and_its_arguments() {
        let mut sr = StreamRenderer::with_syntax(Cap::default(), ToolSyntax::Flint);
        // Byte at a time, the way a model streams it.
        let call =
            "<tool_call>bash<arg_key>command</arg_key><arg_value>ls -la</arg_value></tool_call>";
        for i in 0..call.len() {
            sr.push(&call[i..=i]);
        }
        sr.finish();
        let done = sr.finished();
        assert_eq!(done.error, None, "{:?}", sr.sink().visible);
        assert_eq!(done.calls.len(), 1);
        let shown = &sr.sink().visible;
        assert!(shown.contains("bash"), "{shown:?}");
        assert!(shown.contains("ls -la"), "{shown:?}");
        assert!(!shown.contains("<arg_value>"), "{shown:?}");
    }

    /// Two Flint stanzas in one pass both reach dispatch.
    #[test]
    fn two_flint_stanzas_both_become_calls() {
        let mut sr = StreamRenderer::with_syntax(Cap::default(), ToolSyntax::Flint);
        sr.push(concat!(
            "<tool_call>read<arg_key>path</arg_key><arg_value>a.rs</arg_value></tool_call>\n",
            "<tool_call>bash<arg_key>command</arg_key><arg_value>ls</arg_value></tool_call>",
        ));
        sr.finish();
        let done = sr.finished();
        assert_eq!(done.error, None, "{:?}", sr.sink().visible);
        let names: Vec<_> = done.calls.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["read", "bash"]);
    }

    /// Flint and Qwen spell the same opener. A renderer built for any other
    /// dialect never adopts Flint: the same bytes reach the Qwen parser,
    /// which rejects the shape, so no Flint call comes out.
    #[test]
    fn a_non_flint_renderer_never_adopts_flint() {
        for syntax in [
            ToolSyntax::Qwen,
            ToolSyntax::Dsml,
            ToolSyntax::Dsml41,
            ToolSyntax::Gemma,
        ] {
            let mut sr = StreamRenderer::with_syntax(Cap::default(), syntax);
            sr.push(FLINT_CALL);
            sr.finish();
            let done = sr.finished();
            assert!(done.calls.is_empty(), "{syntax:?}: {:?}", done.calls);
            assert!(done.error.is_some(), "{syntax:?}: Qwen rejects the shape");
            assert!(!sr.parser.is_flint(), "{syntax:?}");
        }
    }

    /// A thinking block before the call still streams as thinking, and the
    /// call after it still parses.
    #[test]
    fn a_flint_call_after_thinking_keeps_the_thought() {
        let mut sr = StreamRenderer::with_syntax(Cap::default(), ToolSyntax::Flint);
        sr.push("<think>check the manifest</think>");
        sr.push(FLINT_CALL);
        sr.finish();
        let done = sr.finished();
        assert_eq!(done.error, None, "{:?}", sr.sink().visible);
        assert_eq!(done.calls.len(), 1);
        assert!(
            sr.sink().think.contains("check the manifest"),
            "{:?}",
            sr.sink().think
        );
        assert!(!sr.sink().visible.contains("check the manifest"));
    }

    /// A literal `</think>` inside a Flint value is payload, not the control
    /// token, as it is for the other dialects.
    #[test]
    fn a_think_close_inside_a_flint_value_is_payload() {
        let mut sr = StreamRenderer::with_syntax(Cap::default(), ToolSyntax::Flint);
        sr.push("<tool_call>write<arg_key>path</arg_key><arg_value>a.md</arg_value><arg_key>content</arg_key><arg_value>x </think> y</arg_value></tool_call>");
        sr.finish();
        let done = sr.finished();
        assert_eq!(done.error, None, "{:?}", sr.sink().visible);
        assert_eq!(done.calls[0].arg_value("content"), Some("x </think> y"));
    }

    /// The end-to-end shape this whole port exists for: a Qwen stanza reaches
    /// dispatch as a call instead of the "invalid DSML tool call" a real
    /// session got four times in a row.
    #[test]
    fn a_qwen_stanza_becomes_a_dispatchable_call() {
        let sr = run(CALL);
        let done = sr.finished();
        assert_eq!(done.error, None, "no stream error");
        assert_eq!(done.calls.len(), 1);
        assert_eq!(done.calls[0].name, "read");
        assert_eq!(done.calls[0].arg_value("path"), Some("src/a.rs"));
    }

    /// The stanza is markup, not prose: none of it may reach the terminal.
    #[test]
    fn the_stanza_is_not_echoed_as_visible_text() {
        let sr = run(&format!("Reading it now.\n{CALL}"));
        assert!(
            sr.sink.visible.contains("Reading it now."),
            "prose survives"
        );
        assert!(
            !sr.sink.visible.contains("<function="),
            "markup hidden: {}",
            sr.sink.visible
        );
        assert!(
            !sr.sink.visible.contains("<parameter="),
            "markup hidden: {}",
            sr.sink.visible
        );
    }

    /// `finish` settles the stanza, and `settle_parser_state` *accumulates*
    /// into `calls` — so a dialect whose stanza settles mid-stream must not be
    /// settled again at end of generation. Two calls here would mean every
    /// tool ran twice.
    #[test]
    fn calls_are_not_collected_twice_by_finish() {
        let sr = run(CALL);
        assert_eq!(sr.finished().calls.len(), 1, "settled exactly once");
    }

    #[test]
    fn two_stanzas_in_one_generation_both_dispatch() {
        let sr = run(&format!("{CALL}\n{CALL}"));
        assert_eq!(sr.finished().calls.len(), 2);
    }

    /// A malformed stanza has to come back as a retryable tool error, not be
    /// silently dropped.
    #[test]
    fn a_malformed_qwen_stanza_reports_an_error() {
        let sr = run("<tool_call>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>");
        let done = sr.finished();
        assert!(done.calls.is_empty());
        assert!(
            done.error.is_some_and(|e| e.contains("<function=")),
            "expected a function-tag error"
        );
    }

    /// Ordinary prose that merely contains a `<` must stream through
    /// untouched — the start detector holds from `<` for both dialects.
    #[test]
    fn prose_with_angle_brackets_is_untouched() {
        let sr = run("use a < b and Vec<String> here.");
        let done = sr.finished();
        assert!(done.calls.is_empty());
        // Checked explicitly: this test passed all the way through the loop
        // bug, because it only ever looked at `calls`. A phantom "incomplete
        // tool call" here is fed back to a model that did nothing wrong.
        assert_eq!(done.error, None, "no phantom error");
        assert!(
            sr.sink.visible.contains("Vec<String>"),
            "prose intact: {}",
            sr.sink.visible
        );
    }

    /// The same thing with no angle bracket anywhere: the plainest possible
    /// answer, which is what every turn after a tool result looks like.
    #[test]
    fn a_plain_answer_reports_no_error() {
        let sr = run("probe.txt contains one line: hello from plank.");
        let done = sr.finished();
        assert!(done.calls.is_empty());
        assert_eq!(done.error, None);
    }

    /// The banner, not just the parsed call.
    ///
    /// The display scan is a separate pass from the parser, keyed on the
    /// dialect's own tag spellings — `<function=read>` carries its name in the
    /// tag, where DSML uses a `name` attribute. Porting the parser alone left
    /// a Qwen stanza parsing perfectly and rendering *nothing*: swallowed as
    /// markup, with no banner behind it. That is invisible to any test that
    /// only looks at `calls`, and it is the whole of what a renderer-only
    /// caller like `plank-console` sees, so it is asserted here directly.
    #[test]
    fn a_qwen_stanza_renders_a_banner() {
        let sr = run(CALL);
        let out = &sr.sink.visible;
        assert!(out.contains("read"), "the banner names the tool: {out:?}");
        assert!(out.contains("src/a.rs"), "and the value: {out:?}");
    }

    /// Qwen wraps every value in newlines that belong to the syntax, not the
    /// value (`QwenParser` strips them). They must not reach the banner as
    /// blank lines either.
    #[test]
    fn the_syntax_newlines_around_a_value_are_not_rendered() {
        let sr = run(
            "<tool_call>\n<function=write>\n<parameter=path>\nsrc/new.rs\n</parameter>\n</function>\n</tool_call>",
        );
        let out = &sr.sink.visible;
        assert!(out.contains("src/new.rs"), "the value renders: {out:?}");
        assert!(
            !out.contains("\n\nsrc/new.rs") && !out.contains("src/new.rs\n\n"),
            "no blank line from the syntax newlines: {out:?}"
        );
    }

    /// The console is handed bytes off a socket with no model name attached,
    /// so a renderer built with no dialect named still has to read a Qwen
    /// stanza. `<tool_call>` is the opener that says so.
    #[test]
    fn a_default_renderer_adopts_the_qwen_dialect() {
        let sr = run(CALL);
        assert!(sr.parser.is_qwen(), "the opener named the dialect");
        assert_eq!(sr.finished().calls.len(), 1);
    }

    /// Adoption is per stream, not per process: a DSML stanza before a Qwen
    /// one must not leave the renderer stuck, and neither must the reverse.
    /// One connection is one renderer, and a session outlives a stanza.
    #[test]
    fn the_two_dialect_families_can_follow_each_other() {
        const DSML: &str = "<｜DSML｜tool_calls>\n\
            <｜DSML｜invoke name=\"read\">\n\
            <｜DSML｜parameter name=\"path\" string=\"true\">src/b.rs</｜DSML｜parameter>\n\
            </｜DSML｜invoke>\n\
            </｜DSML｜tool_calls>";
        let sr = run(&format!("{DSML}\nthen\n{CALL}"));
        let done = sr.finished();
        assert_eq!(done.error, None, "clean stanzas in both dialects");
        assert_eq!(done.calls.len(), 2, "both dispatched: {:?}", done.calls);
        assert_eq!(done.calls[0].arg_value("path"), Some("src/b.rs"));
        assert_eq!(done.calls[1].arg_value("path"), Some("src/a.rs"));
    }

    /// The cost of an opener with no marker token: a model writing about the
    /// syntax in prose trips the detector. Worth pinning as known behaviour
    /// rather than discovering it in a session.
    #[test]
    fn a_literal_tool_call_tag_in_prose_is_read_as_an_opener() {
        let sr = run("The model emits <tool_call> to begin.");
        assert!(
            sr.finished().error.is_some(),
            "a bare opener with no stanza behind it is reported, not silent"
        );
    }

    /// Streams `chunks` through a fresh renderer, one `push` per chunk.
    fn run_chunks<'a>(chunks: impl IntoIterator<Item = &'a str>) -> StreamRenderer<Cap> {
        let mut sr = StreamRenderer::new(Cap::default());
        for chunk in chunks {
            sr.push(chunk);
        }
        sr.finish();
        sr
    }

    /// After `</tool_call>` the parser waits to see whether a second stanza
    /// follows, so the bytes that answer "no" arrive while the stanza is still
    /// open. A `<think>` there used to be split down the middle: `<th` was
    /// taken as a candidate `<tool_call>` and swallowed into the stanza, and
    /// `ink>` leaked out as visible text in front of the thought.
    fn assert_think_after_call(sr: &StreamRenderer<Cap>) {
        let done = sr.finished();
        assert_eq!(done.calls.len(), 1, "{:?}", sr.sink.visible);
        assert_eq!(done.error, None);
        assert!(
            !sr.sink.visible.contains("ink>") && !sr.sink.visible.contains("<th"),
            "think tag leaked: {:?}",
            sr.sink.visible
        );
        assert!(
            sr.sink.think.contains("I'll run mex"),
            "thought rendered as thinking: {:?}",
            sr.sink.think
        );
        assert!(
            sr.sink.visible.contains("Now uploading"),
            "{:?}",
            sr.sink.visible
        );
    }

    const THINK_AFTER: &str = "<think>I'll run mex</think>Now uploading";

    #[test]
    fn a_think_right_after_a_call_is_not_split() {
        let text = format!("{CALL}{THINK_AFTER}");
        assert_think_after_call(&run(&text));
    }

    #[test]
    fn a_think_right_after_a_call_is_not_split_across_chunks() {
        let text = format!("{CALL}{THINK_AFTER}");
        let cut = CALL.len() + "<th".len();
        assert_think_after_call(&run_chunks([&text[..cut], &text[cut..]]));
    }

    #[test]
    fn a_think_right_after_a_call_is_not_split_byte_by_byte() {
        let text = format!("{CALL}\n{THINK_AFTER}");
        let bytes: Vec<String> = text.chars().map(String::from).collect();
        assert_think_after_call(&run_chunks(bytes.iter().map(String::as_str)));
    }

    /// Prose that shares a longer prefix with `<tool_call>` than `<think>`
    /// does is held until it diverges, then shown whole.
    #[test]
    fn prose_resembling_a_second_opener_survives_byte_by_byte() {
        let text = format!("{CALL}<tool_cab>");
        let bytes: Vec<String> = text.chars().map(String::from).collect();
        let sr = run_chunks(bytes.iter().map(String::as_str));
        assert_eq!(sr.finished().calls.len(), 1);
        assert!(
            sr.sink.visible.contains("<tool_cab>"),
            "{:?}",
            sr.sink.visible
        );
    }
}
