// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Ratatui-based full-screen interactive UI.
//!
//! Uses the alternate screen buffer so every terminal — including block-based
//! ones like Warp that reflow normal output — treats plank as a proper TUI and
//! renders it cleanly. Replaces the hand-rolled raw-mode editor, scroll
//! regions, and in-place redraws.
//!
//! This module holds the presentational pieces: the styled scrollback log and
//! the per-frame layout. The interactive event loop lives in [`crate::ui`].

use ratatui::Frame;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Layout, Position, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use ratatui_markdown::ThemeConfig;
use ratatui_markdown::highlight::{HighlightHooks, TreeSitterHighlighter};
use ratatui_markdown::markdown::{MarkdownBlock, MarkdownRenderer};

use crate::viz::RenderSink;

/// Minimum wall-clock gap between markdown re-renders of a streaming segment.
/// Bounds highlighting cost to a fixed cadence regardless of token rate (see
/// [`OutputLog::md_render_throttled`]); ~10 renders/sec keeps live syntax
/// highlighting smooth without re-highlighting every token.
const MD_RENDER_MIN_GAP: Duration = Duration::from_millis(100);

/// Style for ordinary assistant/visible output.
fn visible_style() -> Style {
    Style::default()
}

/// Barely-visible gray, italic, for thinking text.
/// Theme green, for the note that a `!` command finished.
#[must_use]
pub fn done_style() -> Style {
    Style::default().fg(theme_accent())
}

/// Theme red, for the note that a `!` command finished *unsuccessfully*: a
/// non-zero exit must not read as a green "done." (issue: misleading status).
#[must_use]
pub fn failed_style() -> Style {
    Style::default().fg(Color::Red)
}

/// Bold grey, for the turn's closing "Planked for …" line: present enough to
/// find when scrolling back to a turn boundary, quiet enough not to compete
/// with the model's own output.
#[must_use]
pub fn turn_footer_style() -> Style {
    Style::default()
        .fg(Color::Indexed(245))
        .add_modifier(Modifier::BOLD)
}

/// Formats a turn's wall-clock duration as `Xh YYm ZZs`.
///
/// Every unit is always shown, hours unpadded and the rest to two digits, so
/// the line has one shape and consecutive turns align when scrolling back.
#[must_use]
pub fn fmt_turn_duration(d: std::time::Duration) -> String {
    let secs = d.as_secs();
    format!(
        "{}h {:02}m {:02}s",
        secs / 3600,
        (secs % 3600) / 60,
        secs % 60
    )
}

/// The turn's closing line: a marker, and how long the turn took.
#[must_use]
pub fn turn_footer(d: std::time::Duration) -> String {
    format!("\u{273b} Planked for {}", fmt_turn_duration(d))
}

fn think_style() -> Style {
    Style::default()
        .fg(Color::Indexed(238))
        .add_modifier(Modifier::ITALIC)
}

/// Bold red for error banners, matching the C renderer's `\x1b[1;31m`.
fn error_style() -> Style {
    Style::default().fg(Color::Red).add_modifier(Modifier::BOLD)
}

/// Scrollback of styled lines plus the line currently being streamed.
///
/// Implements [`RenderSink`] so the viz stream renderer appends directly:
/// visible output rendered as markdown (via `ratatui-markdown`, including
/// code-block syntax highlighting), thinking and tool text in gray/plain.
/// Header marker `ratatui-markdown` opens a fenced code block with (`╭─ lang`).
const CODE_HEADER_MARK: char = '╭';
/// Footer marker that closes a fenced code block (`╰─`).
const CODE_FOOTER_MARK: char = '╰';
/// The `│ ` gutter each code body line carries; stripped to recover the source.
const CODE_BODY_GUTTER: &str = "│ ";
/// Clickable control appended to a code block's header, next to the language.
const CODE_COPY_LABEL: &str = " ⧉ copy";

/// A rendered fenced code block: its logical `lines` range, the raw code it
/// holds (`│ ` gutter stripped, trailing whitespace trimmed, WYSIWYG), and the
/// inclusive screen columns of the header's `⧉ copy` control.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeBlockRegion {
    /// Logical index (into `lines`) of the `╭` header row.
    pub header: usize,
    /// Inclusive screen-column span of the header's copy control.
    pub copy_cols: (u16, u16),
    /// Block contents, one body line per row, ready for the clipboard.
    pub code: String,
}

/// Concatenates a line's span contents into its plain text.
fn line_text(line: &Line<'_>) -> String {
    line.spans.iter().map(|s| s.content.as_ref()).collect()
}

/// Appends the `⧉ copy` control to every code-block header in `lines[from..]`
/// and returns the regions found there (with absolute `lines` indices). A block
/// runs from a `╭` header to its `╰` footer. Each region's copied text is the
/// verbatim source from `raw_codes` (the Nth `╭` header pairs with the Nth
/// entry, both in document order); if that pairing is unavailable it falls back
/// to the rendered body rows with the `│ ` gutter stripped — which may include
/// soft-wrap breaks, so it is a last resort only.
/// Renders `src` as markdown, appends the rows to `lines`, and returns the
/// code-block registry entries for what was appended.
///
/// `start` must be `lines.len()`: it is the index the appended rows begin at,
/// which is what [`annotate_code_blocks`] scans from. Shared by the streaming
/// re-render ([`OutputLog::md_render`]) and the one-shot
/// [`OutputLog::push_markdown`], so a document pushed whole is styled exactly
/// like one that arrived a token at a time.
/// The one process-wide tree-sitter highlighter.
///
/// Building a `TreeSitterHighlighter` compiles nothing by itself, but every
/// grammar it goes on to configure is cached inside it, so the markdown code
/// fences ([`render_markdown_at`]) and the diff cards
/// ([`highlight_diff_rows`]) deliberately share one instance rather than each
/// constructing their own.
fn highlighter() -> Arc<TreeSitterHighlighter> {
    static HIGHLIGHTER: OnceLock<Arc<TreeSitterHighlighter>> = OnceLock::new();
    HIGHLIGHTER
        .get_or_init(|| Arc::new(TreeSitterHighlighter::new()))
        .clone()
}

/// The width assistant markdown is rendered at: the terminal's, less the
/// two columns reserved for the output gutter.
fn markdown_width() -> usize {
    ratatui::crossterm::terminal::size()
        .map_or(80, |(w, _)| w as usize)
        .saturating_sub(usize::from(OUTPUT_GUTTER_WIDTH))
        .max(20)
}

/// The markdown renderer for text `width` columns wide, with syntax
/// highlighting.
fn markdown_renderer(width: usize) -> MarkdownRenderer {
    MarkdownRenderer::new(width)
        .with_render_hooks(Box::new(HighlightHooks::new(highlighter(), width)))
}

/// Renders `src` at `width` (see [`markdown_width`]) onto `lines` from
/// `start`, gutter included, returning its code blocks.
fn render_markdown_at(
    lines: &mut Vec<Line<'static>>,
    start: usize,
    src: &str,
    width: usize,
) -> Vec<CodeBlockRegion> {
    let md = markdown_renderer(width);
    let blocks = md.parse(src);
    // The verbatim source of each top-level code block, in document order.
    // Copying must use this, not the rendered rows: the renderer soft-wraps
    // long lines to the width, and reading those wrapped rows back would
    // turn every wrap point into a spurious newline. Blockquoted code blocks
    // are excluded here just as they are skipped by `annotate_code_blocks`
    // (their headers carry a gutter prefix), so the two lists stay aligned.
    let raw_codes: Vec<&str> = blocks
        .iter()
        .filter_map(|b| match b {
            MarkdownBlock::CodeBlock { code, .. } => Some(code.as_str()),
            _ => None,
        })
        .collect();
    lines.extend(md.render(&blocks, &ThemeConfig::new()));
    let mut regions = annotate_code_blocks(lines, start, &raw_codes);
    // The output gutter: a `●` on the first rendered row, two spaces under it
    // on every other, so each assistant output reads as one hanging block
    // (the Claude Code look). Applied after annotation so the header scan
    // still sees the `╭` mark in column zero; the copy columns move with it.
    // Blank rows stay blank: an indent there is invisible trailing whitespace
    // that would only pollute a mouse selection.
    add_gutter(&mut lines[start..], true);
    for r in &mut regions {
        r.copy_cols.0 = r.copy_cols.0.saturating_add(OUTPUT_GUTTER_WIDTH);
        r.copy_cols.1 = r.copy_cols.1.saturating_add(OUTPUT_GUTTER_WIDTH);
    }
    regions
}

/// Puts the output gutter on rendered markdown rows: [`OUTPUT_BULLET`] on
/// the first when `bullet` (the start of an output block), [`OUTPUT_INDENT`]
/// on every other row that is not blank.
fn add_gutter(lines: &mut [Line<'static>], bullet: bool) {
    for (i, line) in lines.iter_mut().enumerate() {
        let first = i == 0 && bullet;
        let blank = line.spans.iter().all(|s| s.content.trim().is_empty());
        if !first && blank {
            continue;
        }
        let gutter = if first { OUTPUT_BULLET } else { OUTPUT_INDENT };
        line.spans
            .insert(0, Span::styled(gutter, output_bullet_style()));
    }
}

/// One rendered markdown segment of an [`OutputLog`]: its source and where it
/// landed, kept so the tail of the log can be rendered again narrower, around
/// the `/buddy` ([`OutputLog::wrap_around`]), rather than re-wrapping rows
/// that were wrapped for the full width.
#[derive(Debug)]
struct MdSegment {
    /// `lines[start..end]` hold the rendered segment.
    start: usize,
    end: usize,
    src: String,
    /// The width it was rendered at ([`markdown_width`]).
    width: usize,
    /// Its blocks cut where a narrow column may begin, with the lines each
    /// group took at `width`; `None` when those do not add up to the
    /// segment, which is then re-wrapped like any other line. Computed once.
    groups: std::cell::OnceCell<Option<Vec<MdGroup>>>,
    /// The groups rendered at a narrow width, without the gutter, and that
    /// width: one narrow width is in use at a time.
    narrow: std::cell::RefCell<Option<(usize, Vec<Vec<Line<'static>>>)>>,
}

/// A run of top-level blocks that renders the same alone as in its segment:
/// one block, or a whole list, whose items look at one another.
#[derive(Debug)]
struct MdGroup {
    blocks: Vec<MarkdownBlock>,
    lines: usize,
}

/// `blocks` rendered at `width` with code-block headers annotated, as
/// [`render_markdown_at`] renders them, without the gutter.
fn render_blocks(blocks: &[MarkdownBlock], width: usize) -> Vec<Line<'static>> {
    let raw_codes: Vec<&str> = blocks
        .iter()
        .filter_map(|b| match b {
            MarkdownBlock::CodeBlock { code, .. } => Some(code.as_str()),
            _ => None,
        })
        .collect();
    let mut lines = markdown_renderer(width).render(blocks, &ThemeConfig::new());
    annotate_code_blocks(&mut lines, 0, &raw_codes);
    lines
}

impl MdSegment {
    fn new(start: usize, end: usize, src: &str, width: usize) -> Self {
        Self {
            start,
            end,
            src: src.to_owned(),
            width,
            groups: std::cell::OnceCell::new(),
            narrow: std::cell::RefCell::new(None),
        }
    }

    /// See [`MdSegment::groups`].
    fn groups(&self) -> Option<&[MdGroup]> {
        self.groups
            .get_or_init(|| {
                let mut groups: Vec<MdGroup> = Vec::new();
                for block in markdown_renderer(self.width).parse(&self.src) {
                    let list = matches!(block, MarkdownBlock::ListItem(..));
                    match groups.last_mut() {
                        Some(g)
                            if list
                                && matches!(g.blocks.last(), Some(MarkdownBlock::ListItem(..))) =>
                        {
                            g.blocks.push(block);
                        }
                        _ => groups.push(MdGroup {
                            blocks: vec![block],
                            lines: 0,
                        }),
                    }
                }
                for g in &mut groups {
                    g.lines = render_blocks(&g.blocks, self.width).len();
                }
                let total: usize = groups.iter().map(|g| g.lines).sum();
                (total == self.end - self.start).then_some(groups)
            })
            .as_deref()
    }

    /// Group `g` rendered `width` columns wide, gutter included; the first
    /// group's first row carries the bullet.
    fn narrow_group(&self, groups: &[MdGroup], g: usize, width: usize) -> Vec<Line<'static>> {
        let mut cache = self.narrow.borrow_mut();
        if cache.as_ref().is_none_or(|(w, _)| *w != width) {
            let text = width
                .saturating_sub(usize::from(OUTPUT_GUTTER_WIDTH))
                .max(1);
            let rendered = groups
                .iter()
                .map(|g| render_blocks(&g.blocks, text))
                .collect();
            *cache = Some((width, rendered));
        }
        let mut lines = cache.as_ref().map_or_else(Vec::new, |(_, r)| r[g].clone());
        add_gutter(&mut lines, g == 0);
        lines
    }
}

/// First-row marker of every assistant output block.
const OUTPUT_BULLET: &str = "\u{25cf} ";
/// Continuation indent under [`OUTPUT_BULLET`], the same width.
const OUTPUT_INDENT: &str = "  ";
/// Display width of [`OUTPUT_BULLET`] / [`OUTPUT_INDENT`].
const OUTPUT_GUTTER_WIDTH: u16 = 2;

fn output_bullet_style() -> Style {
    Style::default().fg(Color::White)
}

fn annotate_code_blocks(
    lines: &mut [Line<'static>],
    from: usize,
    raw_codes: &[&str],
) -> Vec<CodeBlockRegion> {
    let mut regions = Vec::new();
    let mut i = from;
    while i < lines.len() {
        let header_text = line_text(&lines[i]);
        if !header_text.starts_with(CODE_HEADER_MARK) {
            i += 1;
            continue;
        }
        let header = i;
        let mut code_lines: Vec<String> = Vec::new();
        let mut j = i + 1;
        while j < lines.len() {
            let body = line_text(&lines[j]);
            if body.starts_with(CODE_FOOTER_MARK) {
                break;
            }
            let stripped = body.strip_prefix(CODE_BODY_GUTTER).unwrap_or(&body);
            code_lines.push(stripped.trim_end().to_owned());
            j += 1;
        }
        let start_col = u16::try_from(UnicodeWidthStr::width(header_text.as_str())).unwrap_or(0);
        let end_col = start_col
            .saturating_add(u16::try_from(UnicodeWidthStr::width(CODE_COPY_LABEL)).unwrap_or(0));
        lines[header].spans.push(Span::styled(
            CODE_COPY_LABEL.to_owned(),
            Style::default()
                .fg(Color::Indexed(245))
                .add_modifier(Modifier::DIM),
        ));
        let code = raw_codes.get(regions.len()).map_or_else(
            || code_lines.join("\n"),
            |raw| raw.trim_end_matches('\n').to_owned(),
        );
        regions.push(CodeBlockRegion {
            header,
            copy_cols: (start_col, end_col.saturating_sub(1)),
            code,
        });
        // Resume past the footer (or at EOF for a still-streaming block).
        i = j + 1;
    }
    regions
}

/// A sub-agent's in-flight pass, as the worker's status snapshots report it.
/// Mirrors the fields [`crate::status::progress_segment`] draws for the main
/// turn, so a roster row and the progress line say the same thing about the same
/// pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiveTokens {
    Prefill { done: i32, total: i32 },
    Generating { generated: i32 },
}

/// Lifecycle of one sub-agent run: either still running (with optional live
/// pass counters) or finished with a frozen completion timestamp.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunStatus {
    Running { live: Option<LiveTokens> },
    Finished { ended_ms: u64 },
}

impl Default for RunStatus {
    fn default() -> Self {
        Self::Finished { ended_ms: 0 }
    }
}

/// One sub-agent run: its own [`OutputLog`] and scroll state (so switching
/// between runs never disturbs another's position), plus the live telemetry the
/// roster row reports — what it is doing, how long it has been at it, and what
/// it has spent.
#[derive(Debug, Default)]
pub struct AgentRun {
    /// The sub-agent's rendered output.
    pub log: OutputLog,
    /// Scroll/follow state for `log`, independent of every other pane's.
    pub view: OutputView,
    /// Display label — the agent definition's name, as the roster shows it.
    pub label: String,
    /// What the agent was asked to do, already reduced to a single line. This is
    /// what the roster row reports beside the name.
    pub task: String,
    /// Monotonic milliseconds ([`crate::anim::clock_ms`]) when the run started.
    pub started_ms: u64,
    /// Whether this run is still in flight (with optional live pass counters)
    /// or finished (with its frozen end timestamp).
    pub status: RunStatus,
    /// Tokens ingested and generated over this run's **completed** passes.
    pub prefill: u64,
    pub generated: u64,
}

impl AgentRun {
    /// Whether this run is still in flight.
    #[must_use]
    pub fn is_running(&self) -> bool {
        matches!(self.status, RunStatus::Running { .. })
    }

    /// Whether this run's roster row has outlived [`ROSTER_LINGER_MS`] at `now`
    /// (monotonic ms). A run still in flight never expires, however long it
    /// takes.
    #[must_use]
    pub fn row_expired(&self, now: u64) -> bool {
        matches!(
            self.status,
            RunStatus::Finished { ended_ms } if now.saturating_sub(ended_ms) >= ROSTER_LINGER_MS
        )
    }

    /// Wall-clock milliseconds the run has been going, or took: live against
    /// `now` while running, frozen at `ended_ms` once finished.
    #[must_use]
    pub fn elapsed_ms(&self, now: u64) -> u64 {
        let end = match self.status {
            RunStatus::Running { .. } => now,
            RunStatus::Finished { ended_ms } => ended_ms,
        };
        end.saturating_sub(self.started_ms)
    }

    /// The run's token column: `↑ done/total tokens` while a pass prefills,
    /// otherwise `↓ n tokens` counting everything generated so far — completed
    /// passes plus the one in flight. Empty before anything has been counted.
    ///
    /// Prefill is shown only *during* prefill because that is the phase where
    /// the number is the progress indicator; once tokens start coming out, what
    /// the run has produced is the interesting figure.
    #[must_use]
    pub fn tokens_text(&self) -> String {
        if let RunStatus::Running { live: Some(live) } = self.status {
            return match live {
                LiveTokens::Prefill { done, total } if total > 0 => format!(
                    "↑ {}/{} tokens",
                    crate::status::format_ctx_size(done.min(total)),
                    crate::status::format_ctx_size(total)
                ),
                LiveTokens::Prefill { .. } => fmt_tokens(self.generated),
                LiveTokens::Generating { generated } => {
                    let total = self
                        .generated
                        .saturating_add(u64::try_from(generated).unwrap_or(0));
                    fmt_tokens(total)
                }
            };
        }
        fmt_tokens(self.generated)
    }
}

/// Which row the roster cursor addresses: `main` or a sub-agent run index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RosterTarget {
    #[default]
    Main,
    Run(usize),
}

impl RosterTarget {
    fn cursor_index(self) -> usize {
        match self {
            Self::Main => 0,
            Self::Run(i) => i + 1,
        }
    }

    fn shift_after_remove(self, removed: usize) -> Self {
        match self {
            Self::Main => Self::Main,
            Self::Run(i) if i == removed => Self::Main,
            Self::Run(i) if i > removed => Self::Run(i - 1),
            Self::Run(i) => Self::Run(i),
        }
    }
}

/// Coupled focus, cursor, and expansion state of [`SubPane`]: an expanded pane
/// always names a concrete run index, making `active && cursor == 0`
/// unrepresentable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RosterFocus {
    /// Cursor hidden and main transcript shown; remembers the last target so
    /// the first `←` reveals the cursor where it rested.
    Idle(RosterTarget),
    /// Cursor visible on `target`, main transcript shown.
    Selecting(RosterTarget),
    /// `run`'s output is expanded over the main transcript; cursor is visible
    /// iff `selecting` is true.
    Expanded { run: usize, selecting: bool },
}

impl Default for RosterFocus {
    fn default() -> Self {
        Self::Idle(RosterTarget::Main)
    }
}

impl RosterFocus {
    fn target(self) -> RosterTarget {
        match self {
            Self::Idle(t) | Self::Selecting(t) => t,
            Self::Expanded { run, .. } => RosterTarget::Run(run),
        }
    }

    fn is_selecting(self) -> bool {
        matches!(
            self,
            Self::Selecting(_)
                | Self::Expanded {
                    selecting: true,
                    ..
                }
        )
    }

    fn expanded_run(self) -> Option<usize> {
        match self {
            Self::Expanded { run, .. } => Some(run),
            Self::Idle(_) | Self::Selecting(_) => None,
        }
    }
}

/// How many runs the roster keeps. Older *finished* runs are dropped once the
/// list is full; a running one is never evicted, because its buffer is still
/// being written to. Eight is well past what fits on screen while still letting
/// the user look back at the earlier agents of a fan-out.
const ROSTER_MAX: usize = 8;

/// How long a finished run's row stays on the roster after it ends. The roster
/// is a readout of what is happening *now*: a completed agent is worth a moment
/// on screen so the user sees it land and what it cost, and then it is history
/// the transcript already records. Without this, a fan-out left eight dead rows
/// pinned under the status bar, and a pane left expanded over the transcript sat
/// there for the rest of the session.
pub const ROSTER_LINGER_MS: u64 = 60_000;

/// The sub-agent roster: every run of the session (capped at [`ROSTER_MAX`]),
/// the cursor the user moves over it, and whether the selected run's output is
/// expanded over the main transcript.
///
/// Replaces the former single last-run-only pane: a fan-out puts several agents
/// in flight, and each needs its own buffer for their output to stay separable.
#[derive(Debug, Default)]
pub struct SubPane {
    /// Every run, oldest first — the order the roster draws them in.
    pub runs: Vec<AgentRun>,
    /// Index into `runs` of the run streaming right now, or the most recent one.
    /// Sub-agent output events carry no agent id, and the worker serialises
    /// them (one `SubStart` … `SubEnd` bracket at a time, even within a
    /// lockstep fan-out round), so "the current run" is enough to route them.
    current: Option<usize>,
    /// Coupled focus, cursor, and expansion state.
    pub focus: RosterFocus,
    /// Set while a `/subagent` turn is in flight: the turn's own render events
    /// are applied to the current run's log instead of the main transcript.
    pub adopt_turn: bool,
}

impl SubPane {
    /// Whether a sub-agent run's output is expanded over the main transcript.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.focus.expanded_run().is_some()
    }

    /// Whether the roster cursor is currently visible/focused.
    #[must_use]
    pub fn is_selecting(&self) -> bool {
        self.focus.is_selecting()
    }

    /// Expanded run index, if any.
    #[must_use]
    pub fn expanded_run(&self) -> Option<usize> {
        self.focus.expanded_run()
    }

    /// Cursor index (`0` = `main`, `n` = `runs[n - 1]`).
    #[must_use]
    pub fn cursor_index(&self) -> usize {
        self.focus.target().cursor_index()
    }

    /// Starts a run at `now` (monotonic ms), appending a roster row and making
    /// it the current one. A repeat `begin` for a label that is still running
    /// resumes that row rather than opening a second one for the same agent:
    /// a lockstep fan-out re-brackets each slot once per round.
    pub fn begin(&mut self, label: String, task: &str, now: u64) {
        if let Some(i) = self
            .runs
            .iter()
            .position(|r| r.is_running() && r.label == label)
        {
            self.current = Some(i);
            return;
        }
        // Make room by dropping the oldest finished run. A running one is still
        // being written to, so it is never evicted.
        if self.runs.len() >= ROSTER_MAX
            && let Some(i) = self.runs.iter().position(|r| !r.is_running())
        {
            self.runs.remove(i);
            // The focus and current index address rows by position, so both
            // shift with the removal.
            self.current = self.current.and_then(|c| {
                if self.runs.is_empty() {
                    None
                } else {
                    Some(c.saturating_sub(usize::from(i <= c)))
                }
            });
            self.focus = match self.focus {
                RosterFocus::Idle(t) => RosterFocus::Idle(t.shift_after_remove(i)),
                RosterFocus::Selecting(t) => RosterFocus::Selecting(t.shift_after_remove(i)),
                RosterFocus::Expanded { run, selecting } => {
                    match RosterTarget::Run(run).shift_after_remove(i) {
                        RosterTarget::Main => {
                            if selecting {
                                RosterFocus::Selecting(RosterTarget::Main)
                            } else {
                                RosterFocus::Idle(RosterTarget::Main)
                            }
                        }
                        RosterTarget::Run(new_run) => RosterFocus::Expanded {
                            run: new_run,
                            selecting,
                        },
                    }
                }
            };
        }
        self.runs.push(AgentRun {
            label,
            task: one_line(task),
            started_ms: now,
            status: RunStatus::Running { live: None },
            ..AgentRun::default()
        });
        self.current = Some(self.runs.len() - 1);
    }

    /// Ends the current run at `now`, leaving its buffer readable.
    pub fn end(&mut self, now: u64) {
        if let Some(run) = self.current.and_then(|i| self.runs.get_mut(i)) {
            run.status = RunStatus::Finished { ended_ms: now };
        }
    }

    /// Adds one pass's tally to a run's spend: to the row `label` names when the
    /// emitter knew it, otherwise to the current run.
    ///
    /// A named row that has already finished is not credited — the tally would
    /// belong to a later run of the same agent, and a frozen row reporting a
    /// climbing cost reads as a bug.
    pub fn add_tokens(&mut self, label: Option<&str>, prefill: u64, generated: u64) {
        let target = match label {
            Some(label) => self
                .runs
                .iter_mut()
                .find(|r| r.is_running() && r.label == label),
            None => self.current.and_then(|i| self.runs.get_mut(i)),
        };
        if let Some(run) = target {
            run.prefill = run.prefill.saturating_add(prefill);
            run.generated = run.generated.saturating_add(generated);
            // The pass whose counters `live` was tracking is the one just folded
            // in, so dropping it here is what keeps the two from double-counting.
            if let RunStatus::Running { live } = &mut run.status {
                *live = None;
            }
        }
    }

    /// Tracks the in-flight pass from a worker status snapshot.
    ///
    /// Applied only when exactly one run is going: the status line describes
    /// whichever pass the engine is running, and a fan-out has several in flight
    /// at once, so there would be no honest row to attribute it to. A fan-out's
    /// rows are fed by their own per-pass [`Self::add_tokens`] instead.
    pub fn note_status(&mut self, st: &crate::status::Status) {
        let live = match st.phase {
            crate::status::WorkerPhase::Prefill { done, total, .. } => {
                LiveTokens::Prefill { done, total }
            }
            crate::status::WorkerPhase::Generating { generated, .. } => {
                LiveTokens::Generating { generated }
            }
            // Any other state is between passes: leave the last figures up
            // rather than blanking the column for a frame.
            _ => return,
        };
        let mut running = self.runs.iter_mut().filter(|r| r.is_running());
        if let (Some(run), None) = (running.next(), running.next()) {
            run.status = RunStatus::Running { live: Some(live) };
        }
    }

    /// The current run's log, for the output events addressed to it. `None`
    /// before any run has started, in which case the caller falls back to the
    /// main transcript rather than dropping the output.
    pub fn current_log_mut(&mut self) -> Option<&mut OutputLog> {
        self.current
            .and_then(|i| self.runs.get_mut(i))
            .map(|r| &mut r.log)
    }

    /// The run the cursor sits on, or `None` on the `main` row.
    #[must_use]
    pub fn selected(&self) -> Option<&AgentRun> {
        match self.focus.target() {
            RosterTarget::Main => None,
            RosterTarget::Run(i) => self.runs.get(i),
        }
    }

    /// Label of the run the pane would show: the selected one, falling back to
    /// the current one when the cursor rests on `main`.
    #[must_use]
    pub fn label(&self) -> Option<&str> {
        self.selected()
            .or_else(|| self.current.and_then(|i| self.runs.get(i)))
            .map(|r| r.label.as_str())
    }

    /// Whether any sub-agent is running right now.
    #[must_use]
    pub fn running(&self) -> bool {
        self.runs.iter().any(AgentRun::is_running)
    }

    /// Handles a `SubStart` from the worker. A nested `agent` tool call made by
    /// the model *inside* a `/subagent` turn also emits `SubStart`; honouring it
    /// would clear the outer run's output, steal its label, and (through the
    /// matching `SubEnd`) mark the still-streaming outer run as finished. While
    /// `adopt_turn` is set the outer run owns the pane, so the nested lifecycle
    /// is ignored and its output simply continues into the same buffer.
    pub fn on_sub_start(&mut self, label: String, task: &str, now: u64) {
        if self.adopt_turn {
            return;
        }
        self.begin(label, task, now);
    }

    /// Handles a `SubEnd` from the worker; the counterpart of
    /// [`Self::on_sub_start`] and ignored for the same reason.
    pub fn on_sub_end(&mut self, now: u64) {
        if self.adopt_turn {
            return;
        }
        self.end(now);
    }

    /// Drops everything the pane holds. Used by the session-resetting commands
    /// (`/clear`, `/new`, `/resume`, `/switch`): a pane left over from the old
    /// session would keep drawing (and, while expanded, would swallow the newly
    /// cleared main log) as if it belonged to the new one.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// The log the user is currently looking at: this pane's while it is on
    /// screen, otherwise `main`. Single decision point for input routing, so a
    /// selection or hit test never reads the pane that is not displayed.
    #[must_use]
    pub fn active_log<'a>(&'a self, main: &'a OutputLog) -> &'a OutputLog {
        match self.focus.expanded_run().and_then(|i| self.runs.get(i)) {
            Some(run) => &run.log,
            None => main,
        }
    }

    /// The scroll state the visible pane owns — the mutable counterpart of
    /// [`Self::active_log`]. Every scroll/follow gesture goes through this so
    /// the hidden pane's position is never disturbed.
    pub fn active_view<'a>(&'a mut self, main: &'a mut OutputView) -> &'a mut OutputView {
        match self.focus.expanded_run() {
            Some(i) => match self.runs.get_mut(i) {
                Some(run) => &mut run.view,
                None => main,
            },
            None => main,
        }
    }

    /// Moves the roster cursor by `delta` rows (negative is up, toward `main`),
    /// entering selection mode. Returns `false` (changing nothing) when the
    /// roster has no row to select at `now` — no sub-agent has run, or every
    /// finished one has already left it.
    pub fn move_cursor(&mut self, delta: isize, now: u64) -> bool {
        let visible = self.visible_runs(now);
        if visible.is_empty() {
            return false;
        }
        // Row positions the cursor may take: `main`, then each drawn run.
        let mut stops: Vec<RosterTarget> = vec![RosterTarget::Main];
        stops.extend(visible.iter().map(|&i| RosterTarget::Run(i)));
        let from = self.focus.target();
        let at = stops.iter().position(|&t| t == from).unwrap_or(0);
        // First `←` only reveals the cursor where it already rests; it does not
        // also jump a row, or the roster would twitch under the user's hand.
        let to = if self.focus.is_selecting() {
            let last = isize::try_from(stops.len() - 1).unwrap_or(isize::MAX);
            let want = isize::try_from(at).unwrap_or(0) + delta;
            usize::try_from(want.clamp(0, last)).unwrap_or(0)
        } else {
            at
        };
        let next_target = stops[to];
        self.focus = match (self.focus, next_target) {
            (RosterFocus::Expanded { run, .. }, RosterTarget::Run(t)) if t == run => {
                RosterFocus::Expanded {
                    run,
                    selecting: true,
                }
            }
            (_, t) => RosterFocus::Selecting(t),
        };
        true
    }

    /// Expands the selected run's output over the transcript. Returns `false`
    /// on the `main` row (nothing to expand) — the caller leaves the key to
    /// whatever handles it next.
    pub fn expand(&mut self) -> bool {
        let RosterTarget::Run(run) = self.focus.target() else {
            return false;
        };
        if run >= self.runs.len() {
            return false;
        }
        self.focus = RosterFocus::Expanded {
            run,
            selecting: self.focus.is_selecting(),
        };
        true
    }

    /// Leaves the roster: collapses back to the transcript and hides the cursor.
    /// Returns whether anything changed, so `Esc` falls through when it did not.
    pub fn collapse(&mut self) -> bool {
        match self.focus {
            RosterFocus::Idle(_) => false,
            RosterFocus::Selecting(t) => {
                self.focus = RosterFocus::Idle(t);
                true
            }
            RosterFocus::Expanded { run, .. } => {
                self.focus = RosterFocus::Idle(RosterTarget::Run(run));
                true
            }
        }
    }

    /// Handles a mouse click on a roster row: `run` is the run the clicked row
    /// belongs to, or `None` for the `main` row. Moves the cursor there and, on
    /// a sub-agent row, expands its output — a click is select-and-open in one
    /// gesture; on `main` the transcript comes back. Returns `false` (changing
    /// nothing) when `run` names no run.
    pub fn click_run(&mut self, run: Option<usize>) -> bool {
        if run.is_some_and(|i| i >= self.runs.len()) {
            return false;
        }
        self.focus = match run {
            Some(i) => RosterFocus::Expanded {
                run: i,
                selecting: true,
            },
            None => RosterFocus::Selecting(RosterTarget::Main),
        };
        true
    }

    /// Tab: moves focus between the prompt and the roster. Entering the roster
    /// reveals its cursor; leaving it hides the cursor but keeps an expanded
    /// pane on screen, so the user can type while watching an agent. Returns
    /// `false` when the roster has no row at `now`, so there is nothing to
    /// focus.
    pub fn toggle_focus(&mut self, now: u64) -> bool {
        if self.visible_runs(now).is_empty() {
            return false;
        }
        self.focus = match self.focus {
            RosterFocus::Idle(t) => RosterFocus::Selecting(t),
            RosterFocus::Selecting(t) => RosterFocus::Idle(t),
            RosterFocus::Expanded { run, selecting } => RosterFocus::Expanded {
                run,
                selecting: !selecting,
            },
        };
        true
    }

    /// Re-pins every run's view to its newest output. Called when the user acts
    /// on the main conversation, so a run they had scrolled back through is not
    /// still frozen mid-buffer the next time they look at it.
    pub fn follow_all(&mut self) {
        for run in &mut self.runs {
            run.view.follow_bottom();
        }
    }

    /// Run indices the roster draws at `now` (monotonic ms), in row order:
    /// drawn row `n + 1` is `visible_runs(now)[n]`, row `0` being `main`.
    #[must_use]
    pub fn visible_runs(&self, now: u64) -> Vec<usize> {
        let exempt = self.focus.is_selecting().then(|| self.focus.target());
        (0..self.runs.len())
            .filter(|&i| !self.runs[i].row_expired(now) || exempt == Some(RosterTarget::Run(i)))
            .collect()
    }

    /// Retires the roster state for a frame drawn at `now`: when the row the
    /// cursor sits on is no longer shown, the cursor returns to `main` and any
    /// expanded pane collapses.
    pub fn expire_rows(&mut self, now: u64) {
        match self.focus {
            RosterFocus::Selecting(RosterTarget::Main) => {
                if self.runs.iter().all(|r| r.row_expired(now)) {
                    self.focus = RosterFocus::Idle(RosterTarget::Main);
                }
            }
            RosterFocus::Selecting(RosterTarget::Run(_))
            | RosterFocus::Expanded {
                selecting: true, ..
            }
            | RosterFocus::Idle(RosterTarget::Main) => {}
            RosterFocus::Idle(RosterTarget::Run(i))
            | RosterFocus::Expanded {
                run: i,
                selecting: false,
            } => {
                if self.runs.get(i).is_some_and(|run| run.row_expired(now)) {
                    self.focus = RosterFocus::Idle(RosterTarget::Main);
                }
            }
        }
    }

    /// Snapshots the roster for drawing at `now` (monotonic ms).
    #[must_use]
    pub fn roster_view(&self, now: u64) -> RosterView {
        let visible = self.visible_runs(now);
        if visible.is_empty() {
            return RosterView::default();
        }
        let selecting = self.focus.is_selecting();
        let target = self.focus.target();
        let expanded = self.focus.expanded_run();
        let mut rows = vec![RosterRow {
            label: "main".to_owned(),
            running: true,
            cursor: selecting && target == RosterTarget::Main,
            expanded: expanded.is_none(),
            run: None,
            ..RosterRow::default()
        }];
        rows.extend(visible.iter().map(|&i| {
            let run = &self.runs[i];
            RosterRow {
                label: run.label.clone(),
                activity: run.task.clone(),
                running: run.is_running(),
                elapsed: fmt_elapsed(run.elapsed_ms(now)),
                tokens: run.tokens_text(),
                cursor: selecting && target == RosterTarget::Run(i),
                expanded: expanded == Some(i),
                run: Some(i),
            }
        }));
        RosterView { rows }
    }
}

/// One drawn roster row. `main` is row zero and carries only a label; the
/// sub-agent rows below it carry the live telemetry.
#[derive(Debug, Default, Clone)]
pub struct RosterRow {
    /// Agent name, or `main` for the transcript row.
    pub label: String,
    /// The newest line the agent emitted, shown beside its name.
    pub activity: String,
    /// Whether it is still working — decides the bullet and the emphasis.
    pub running: bool,
    /// Pre-formatted wall clock, e.g. `3m 28s`; empty on the `main` row.
    pub elapsed: String,
    /// Pre-formatted spend, e.g. `↓ 51.9k tokens`; empty on the `main` row.
    pub tokens: String,
    /// Whether the roster cursor rests here.
    pub cursor: bool,
    /// Whether this row's output is the one expanded over the transcript.
    pub expanded: bool,
    /// Index into [`SubPane::runs`] this row draws, or `None` for the `main`
    /// row. Rows are a filtered view of `runs` (see
    /// [`SubPane::visible_runs`]), so a drawn row's position is *not* its run's
    /// index; this is what a click resolves through.
    pub run: Option<usize>,
}

/// The roster as the draw pass sees it: rows, or empty before any sub-agent has
/// run (in which case the roster occupies no screen rows at all).
#[derive(Debug, Default, Clone)]
pub struct RosterView {
    /// `main` first, then every run oldest-first.
    pub rows: Vec<RosterRow>,
}

impl RosterView {
    /// Screen rows the roster needs: a blank separator plus one row each, or
    /// zero when there is nothing to show.
    #[must_use]
    pub fn height(&self) -> u16 {
        if self.rows.is_empty() {
            return 0;
        }
        u16::try_from(self.rows.len())
            .unwrap_or(u16::MAX)
            .saturating_add(1)
    }
}

/// Collapses a delegated task to the single line a roster row can hold: every
/// run of whitespace (newlines included) becomes one space, and the result is
/// trimmed. A task is often a paragraph; the row shows its beginning and the
/// renderer elides the rest to the width available.
#[must_use]
fn one_line(task: &str) -> String {
    task.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The clock the roster times runs against: milliseconds since the shared
/// epoch, ignoring reduced motion. [`crate::anim::clock_ms`] would return `None`
/// there and freeze every row's elapsed time at zero — reduced motion is about
/// animation, not about withholding how long an agent has been working.
#[must_use]
pub fn roster_clock_ms() -> u64 {
    crate::anim::epoch_ms()
}

/// Formats a run's duration the way the roster reports it: `47s`, `3m 28s`,
/// `1h 4m`. Delegates to [`crate::status::format_elapsed`] so a roster row and
/// the status bar never disagree about how to write a duration.
#[must_use]
fn fmt_elapsed(ms: u64) -> String {
    #[allow(clippy::cast_precision_loss)] // Display only, to whole seconds.
    crate::status::format_elapsed(ms as f64 / 1000.0)
}

/// Formats a run's token tally, on the status bar's own scale
/// ([`crate::status::format_ctx_size`]): `999`, `51.9k`, `2M`. Empty when
/// nothing has been spent yet, which reads as nothing rather than as `↓ 0`.
#[must_use]
fn fmt_tokens(tokens: u64) -> String {
    if tokens == 0 {
        return String::new();
    }
    let n = i32::try_from(tokens).unwrap_or(i32::MAX);
    format!("↓ {} tokens", crate::status::format_ctx_size(n))
}

/// The one-shot dim line pushed into the main transcript when a sub-agent run
/// starts. Single source of the wording so the `/subagent` command, the model's
/// `agent` tool, and anything replaying the transcript all say the same thing.
#[must_use]
pub fn subagent_signpost(label: &str) -> String {
    format!("[sub-agent: {label} — ← for agents]")
}

/// The dim line pushed into the main transcript when several sub-agents run
/// concurrently; the plural counterpart of [`subagent_signpost`].
#[must_use]
pub fn subagents_signpost(labels: &[&str]) -> String {
    format!("[sub-agents: {} — ← for agents]", labels.join(", "))
}

/// Metadata for one attached image shown in a collapsible [`OutputLog`] media
/// banner (`▸ 📎 1 media attached (clipboard, 43 KB, image/png)  (ctrl+o to expand)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaAttachmentInfo {
    /// Short origin (`"clipboard"` or file basename).
    pub source: String,
    /// Raw byte length of the image.
    pub size_bytes: u64,
    /// Detected MIME type (e.g. `"image/png"`).
    pub media_type: String,
    /// Pixel dimensions when known.
    pub dimensions: Option<(u32, u32)>,
    /// Cached file path displayed when expanded.
    pub path: String,
}

impl From<&crate::imagepaste::PastedImage> for MediaAttachmentInfo {
    fn from(img: &crate::imagepaste::PastedImage) -> Self {
        Self {
            source: img.source_label(),
            size_bytes: img.size_bytes,
            media_type: img.media_type.to_owned(),
            dimensions: img.dimensions,
            path: img.path.display().to_string(),
        }
    }
}

/// One collapsible media-attachment summary block embedded in [`OutputLog::lines`].
#[derive(Debug, Clone)]
struct AttachmentBlock {
    /// Range `start..end` in `OutputLog::lines` currently occupied by this block.
    start: usize,
    end: usize,
    items: Vec<MediaAttachmentInfo>,
    expanded: bool,
    /// True until the prompt is submitted or cleared, so subsequent pastes
    /// coalesce into this single banner (`1 media attached` -> `2 media attached`).
    open: bool,
}

impl AttachmentBlock {
    fn render(&self) -> Vec<Line<'static>> {
        let count = self.items.len();
        let arrow = if self.expanded {
            "\u{25be}"
        } else {
            "\u{25b8}"
        };
        let hint = if self.expanded {
            "(ctrl+o to collapse)"
        } else {
            "(ctrl+o to expand)"
        };
        let header = if count == 1 {
            let item = &self.items[0];
            format!(
                "{arrow} \u{1f4ce} 1 media attached ({}, {}, {})  {hint}",
                item.source,
                crate::imagepaste::format_size(item.size_bytes),
                item.media_type,
            )
        } else {
            format!("{arrow} \u{1f4ce} {count} media attached  {hint}")
        };
        let mut out = Vec::with_capacity(if self.expanded { 1 + count } else { 1 });
        out.push(Line::from(Span::raw(header)));
        if self.expanded {
            for (i, item) in self.items.iter().enumerate() {
                let dims = item
                    .dimensions
                    .map_or(String::new(), |(w, h)| format!(", {w}x{h}"));
                let detail = format!(
                    "  #{} {} ({}, {}{dims}) \u{2014} {}",
                    i + 1,
                    item.source,
                    crate::imagepaste::format_size(item.size_bytes),
                    item.media_type,
                    item.path,
                );
                out.push(Line::from(Span::styled(detail, think_style())));
            }
        }
        out
    }
}

/// Streaming markdown segment state inside [`OutputLog`].
#[derive(Debug, Default)]
enum MdStream {
    #[default]
    Idle,
    Streaming {
        /// Index in `lines` where the rendered form starts.
        start: usize,
        /// Raw markdown accumulated so far.
        buf: String,
        /// Wall-clock of the last markdown re-render, for throttling.
        last_render: Option<Instant>,
        /// Whether tokens have been appended since the last render.
        dirty: bool,
    },
}

#[derive(Debug, Default)]
pub struct OutputLog {
    lines: Vec<Line<'static>>,
    /// Wrapped-row heights for a prefix of `lines` at width `width`, so a
    /// frame need not re-wrap the whole conversation to learn where the
    /// viewport starts. Rebuilt from scratch when the width changes, extended
    /// lazily as lines are appended, and cut back by
    /// [`invalidate_rows_from`](OutputLog::invalidate_rows_from) wherever
    /// `lines` is truncated. `RefCell` because rendering takes `&self`.
    row_cache: std::cell::RefCell<RowCache>,
    /// Rendered fenced code blocks, each carrying its raw text and the screen
    /// columns of its header's `⧉ copy` control, so a click on that control
    /// copies the block verbatim. Rebuilt alongside `lines` in `md_render`.
    code_blocks: Vec<CodeBlockRegion>,
    /// Collapsible media-attachment summary blocks embedded in `lines`.
    attachment_blocks: Vec<AttachmentBlock>,
    current: Vec<Span<'static>>,
    /// Active streaming markdown segment, if any.
    md: MdStream,
    /// Every markdown segment rendered into `lines`, the streaming one
    /// included, in order; cut back wherever `lines` is truncated.
    md_segments: Vec<MdSegment>,
    /// Count of actual re-renders performed — test-only observability that the
    /// throttle collapses a token burst into few renders, not one per token.
    #[cfg(test)]
    renders: usize,
    /// Transient progress line pinned below the scrollback (throbber + verb +
    /// stats), shown while the worker runs so activity stays visible even when
    /// no text is streaming. Not part of the persistent `lines`; cleared when
    /// the turn ends.
    progress: Option<Line<'static>>,
    /// Prompts typed while the worker is busy, rendered indented below
    /// `progress` until a tool round drains them into the conversation. FIFO,
    /// and deliberately not part of the persistent `lines`: a queued prompt is
    /// not in the conversation yet, and the status line it sits under is the
    /// boundary that says so.
    pending: std::collections::VecDeque<String>,
    /// True while a transient live preview line (a collapsed `write`'s
    /// `… N lines` counter) is the last committed line, so the next update pops
    /// it before pushing the replacement. See [`apply_preview_status`].
    preview_open: bool,
}

/// A followed log laid out around a box in the pane's bottom rows
/// ([`OutputLog::wrap_around`]).
#[derive(Debug)]
pub struct WrapAround {
    /// Full-width rows of the lines above the narrow column.
    above: usize,
    /// Rows the narrow column takes.
    below: usize,
    /// The last lines of the log, to wrap at the narrow width.
    column: Text<'static>,
}

/// Cached wrapped-row heights for [`OutputLog::lines`]; see the field.
#[derive(Debug, Default)]
struct RowCache {
    width: u16,
    rows: Vec<usize>,
}

/// Wrapped rows one logical line occupies at `width`. Ratatui wraps each line
/// independently, so a whole-text row count is the sum of these.
fn line_rows(line: &Line<'static>, width: u16) -> usize {
    Paragraph::new(Text::from(line.clone()))
        .wrap(Wrap { trim: false })
        .line_count(width)
}

impl OutputLog {
    /// Creates an empty log.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn append(&mut self, text: &str, style: Style) {
        for (i, part) in text.split('\n').enumerate() {
            if i > 0 {
                self.newline();
            }
            if !part.is_empty() {
                self.current.push(Span::styled(part.to_string(), style));
            }
        }
    }

    fn newline(&mut self) {
        self.lines
            .push(Line::from(std::mem::take(&mut self.current)));
    }

    /// Ends the streaming markdown segment; later appends start a new one.
    /// Flushes any throttle-deferred render first so the committed lines hold
    /// the complete segment before the buffer is dropped.
    fn md_close(&mut self) {
        self.flush_md();
        self.md = MdStream::Idle;
    }

    /// Re-renders the streaming segment at most once per [`MD_RENDER_MIN_GAP`].
    fn md_render_throttled(&mut self) {
        let due = match &self.md {
            MdStream::Idle => return,
            MdStream::Streaming { last_render, .. } => {
                last_render.is_none_or(|t| t.elapsed() >= MD_RENDER_MIN_GAP)
            }
        };
        if due {
            self.md_render();
        } else if let MdStream::Streaming { dirty, .. } = &mut self.md {
            *dirty = true;
        }
    }

    /// Re-renders a throttle-deferred segment once the gap has elapsed, on the
    /// draw clock rather than on the arrival of the next token.
    pub(crate) fn md_tick(&mut self) {
        if matches!(self.md, MdStream::Streaming { dirty: true, .. }) {
            self.md_render_throttled();
        }
    }

    /// Forces a render when the throttle has deferred appended tokens, so a
    /// segment boundary (tool/think text, end of turn, checkpoint) always
    /// commits the full buffer. No-op when nothing is pending.
    fn flush_md(&mut self) {
        if matches!(self.md, MdStream::Streaming { dirty: true, .. }) {
            self.md_render();
        }
    }

    /// Re-renders the whole in-progress markdown segment in place.
    fn md_render(&mut self) {
        let (start, md_buf) = match &mut self.md {
            MdStream::Idle => return,
            MdStream::Streaming { start, buf, .. } => (*start, std::mem::take(buf)),
        };
        self.invalidate_rows_from(start);
        self.lines.truncate(start);
        let width = markdown_width();
        let regions = render_markdown_at(&mut self.lines, start, &md_buf, width);
        self.md_segments.retain(|s| s.end <= start);
        self.attachment_blocks.retain(|b| b.end <= start);
        self.md_segments
            .push(MdSegment::new(start, self.lines.len(), &md_buf, width));
        // Rebuild the code-block registry for the re-rendered segment; blocks
        // in committed earlier segments keep their (stable) indices.
        self.code_blocks.retain(|r| r.header < start);
        self.code_blocks.extend(regions);
        self.md = MdStream::Streaming {
            start,
            buf: md_buf,
            last_render: Some(Instant::now()),
            dirty: false,
        };
        #[cfg(test)]
        {
            self.renders += 1;
        }
    }

    /// Appends a fully-styled standalone line (e.g. the user echo).
    pub fn push_spans(&mut self, spans: Vec<Span<'static>>) {
        self.retire_preview();
        self.md_close();
        if !self.current.is_empty() {
            self.newline();
        }
        self.lines.push(Line::from(spans));
    }

    /// Appends a complete markdown document, rendered the same way streamed
    /// assistant text is.
    ///
    /// For text a tool hands over whole rather than a token at a time — the
    /// plan under `ExitPlanMode`. It is committed immediately, not left in the
    /// streaming buffer, so a later segment cannot re-render or truncate it.
    pub fn push_markdown(&mut self, src: &str) {
        self.retire_preview();
        self.md_close();
        self.end_line();
        let start = self.lines.len();
        let width = markdown_width();
        let regions = render_markdown_at(&mut self.lines, start, src, width);
        self.md_segments
            .push(MdSegment::new(start, self.lines.len(), src, width));
        self.code_blocks.extend(regions);
    }

    /// Appends the echo of a submitted prompt, keeping the user's own line
    /// breaks (see [`user_echo_lines`]).
    pub fn push_user_echo(&mut self, text: &str) {
        self.retire_preview();
        self.md_close();
        if !self.current.is_empty() {
            self.newline();
        }
        self.lines.extend(user_echo_lines(text));
    }

    /// Appends the two-row notice that a skill was loaded by a slash command:
    /// a green `●` bullet with `Skill(<name>)`, then an indented
    /// `└ Successfully loaded skill` under it.
    pub fn push_skill_loaded(&mut self, name: &str) {
        self.retire_preview();
        self.md_close();
        self.end_line();
        self.lines.push(Line::from(vec![
            Span::styled(OUTPUT_BULLET, Style::default().fg(theme_accent())),
            Span::styled("Skill", Style::default().add_modifier(Modifier::BOLD)),
            Span::raw(format!("({name})")),
        ]));
        self.lines.push(Line::from(vec![
            Span::raw(OUTPUT_INDENT),
            Span::styled("\u{2514} Successfully loaded skill", think_style()),
        ]));
        self.lines.push(Line::default());
    }

    /// Appends a plain system line, one log line per `\n`-separated line.
    pub fn push_plain(&mut self, text: impl Into<String>) {
        self.push_split(&text.into(), Style::default());
    }

    /// Pushes `text` as one log line per line. A `Line` holding a `\n` renders
    /// it as nothing — wrapping breaks only on width — so a multi-line message
    /// pushed whole runs together (`/steer`'s listing did). One trailing
    /// newline is dropped rather than turned into a blank line.
    fn push_split(&mut self, text: &str, style: Style) {
        let text = text.strip_suffix('\n').unwrap_or(text);
        for line in text.split('\n') {
            self.push_spans(vec![Span::styled(line.to_owned(), style)]);
        }
    }

    /// Number of committed lines, not counting an in-progress streamed line.
    /// A read-only peek for callers (like tests) that just need to observe
    /// whether the log grew, without the side effects [`checkpoint`] has
    /// (flushing markdown, ending the current line).
    #[must_use]
    pub fn line_count(&self) -> usize {
        self.lines.len()
    }

    /// Appends a line in the thinking gray, for tool and debug output.
    pub fn push_dim(&mut self, text: impl Into<String>) {
        self.push_split(&text.into(), think_style());
    }

    /// Appends a line in red, for a failure the user needs to notice.
    pub fn push_error(&mut self, text: impl Into<String>) {
        self.push_split(&text.into(), Style::default().fg(Color::Red));
    }

    /// Appends ANSI-colored text, one log line per input line.
    pub fn push_ansi(&mut self, text: &str) {
        self.retire_preview();
        self.md_close();
        self.end_line();
        self.lines.extend(ansi_to_lines(text));
    }

    /// Removes the most recent completed line (e.g. a transient status note).
    pub fn pop_line(&mut self) {
        self.md_close();
        self.invalidate_rows_from(self.lines.len().saturating_sub(1));
        self.lines.pop();
        let len = self.lines.len();
        self.md_segments.retain(|s| s.end <= len);
        self.attachment_blocks.retain(|b| b.end <= len);
    }

    /// Drops the transient live preview line if one is the last committed line.
    /// Every out-of-stream push (a user echo, a `/context` report, a skill
    /// notice) goes through here first: otherwise the next counter tick would
    /// pop the pushed line instead of the counter, leaving a stale count above
    /// a fresh one and losing the pushed line.
    fn retire_preview(&mut self) {
        if self.preview_open {
            self.pop_line();
            self.preview_open = false;
        }
    }

    /// Sets, updates, or clears the transient live preview line — the collapsed
    /// `write` counter (`… N lines`). `Some(text)` replaces it in place (pops
    /// the old one, pushes the new dim line); `None` removes it, so the caller
    /// can then append the permanent `└ N lines` summary as ordinary text.
    pub fn apply_preview_status(&mut self, text: Option<&str>) {
        self.retire_preview();
        if let Some(text) = text {
            self.push_dim(text.to_string());
            self.preview_open = true;
        }
    }

    /// Ensures the streamed output ends on a fresh line. Flushes any
    /// throttle-deferred markdown render first so the turn's final tokens are
    /// committed (the worker sends `EndLine` at the end of every segment).
    pub fn end_line(&mut self) {
        self.flush_md();
        if !self.current.is_empty() {
            self.newline();
        }
    }

    /// Snapshots the current committed line count, for [`truncate_to`]. Ends
    /// any in-progress line first so the checkpoint sits on a line boundary.
    pub fn checkpoint(&mut self) -> usize {
        self.md_close();
        self.end_line();
        self.lines.len()
    }

    /// Rolls the log back to a [`checkpoint`](Self::checkpoint), discarding
    /// every line appended since (used to drop a preempted generation pass).
    pub fn truncate_to(&mut self, len: usize) {
        self.md_close();
        self.current.clear();
        self.invalidate_rows_from(len);
        self.lines.truncate(len);
        self.code_blocks.retain(|r| r.header < len);
        self.md_segments.retain(|s| s.end <= len);
        self.attachment_blocks.retain(|b| b.end <= len);
        // A rollback may have discarded the transient preview line; forget it
        // so a later update does not pop an unrelated line.
        self.preview_open = false;
    }

    /// Appends `info` to the currently open media-attachment banner (updating
    /// it in place so `1 media attached (...)` becomes `2 media attached`), or
    /// pushes a new collapsed banner if none is open.
    pub fn push_media_attachment(&mut self, info: MediaAttachmentInfo) {
        self.retire_preview();
        self.md_close();
        self.end_line();
        if let Some(idx) = self.attachment_blocks.iter().rposition(|b| b.open) {
            self.attachment_blocks[idx].items.push(info);
            self.splice_attachment_block(idx);
        } else {
            let start = self.lines.len();
            let block = AttachmentBlock {
                start,
                end: start,
                items: vec![info],
                expanded: false,
                open: true,
            };
            self.attachment_blocks.push(block);
            let idx = self.attachment_blocks.len() - 1;
            self.splice_attachment_block(idx);
        }
    }

    /// Marks any open media-attachment banner as closed (submitted), keeping
    /// it in the scrollback so `ctrl+o` can still expand or collapse it while
    /// future pastes start a fresh banner.
    pub fn close_media_attachments(&mut self) {
        for block in &mut self.attachment_blocks {
            block.open = false;
        }
    }

    /// Removes the currently open media-attachment banner (when pending
    /// attachments are cleared before submitting).
    pub fn remove_open_media_attachments(&mut self) {
        let Some(idx) = self.attachment_blocks.iter().rposition(|b| b.open) else {
            return;
        };
        let block = self.attachment_blocks.remove(idx);
        self.replace_line_range(block.start, block.end, Vec::new(), idx);
    }

    /// Toggles the expanded/collapsed state of the most recent media-attachment
    /// banner in the log (`ctrl+o`). Returns `true` if a banner was toggled.
    pub fn toggle_media_attachments(&mut self) -> bool {
        let Some(idx) = self.attachment_blocks.len().checked_sub(1) else {
            return false;
        };
        self.attachment_blocks[idx].expanded = !self.attachment_blocks[idx].expanded;
        self.splice_attachment_block(idx);
        true
    }

    fn splice_attachment_block(&mut self, idx: usize) {
        let rendered = self.attachment_blocks[idx].render();
        let start = self.attachment_blocks[idx].start;
        let end = self.attachment_blocks[idx].end;
        let new_end = start + rendered.len();
        self.attachment_blocks[idx].end = new_end;
        self.replace_line_range(start, end, rendered, idx + 1);
    }

    fn replace_line_range(
        &mut self,
        start: usize,
        end: usize,
        replacement: Vec<Line<'static>>,
        shift_blocks_from: usize,
    ) {
        let old_len = end - start;
        let new_len = replacement.len();
        self.invalidate_rows_from(start);
        self.lines.splice(start..end, replacement);
        if new_len == old_len {
            return;
        }
        let shift = |pos: usize| -> usize {
            if new_len >= old_len {
                pos + (new_len - old_len)
            } else {
                pos - (old_len - new_len)
            }
        };
        for block in &mut self.attachment_blocks[shift_blocks_from..] {
            block.start = shift(block.start);
            block.end = shift(block.end);
        }
        for cb in &mut self.code_blocks {
            if cb.header >= end {
                cb.header = shift(cb.header);
            }
        }
        for seg in &mut self.md_segments {
            if seg.start >= end {
                seg.start = shift(seg.start);
                seg.end = shift(seg.end);
            }
        }
        if let MdStream::Streaming { start, .. } = &mut self.md
            && *start >= end
        {
            *start = shift(*start);
        }
    }

    /// Drops every line, code block, and in-flight streaming state, returning
    /// the log to its freshly-constructed form. Used by `/clear` and `/new`, so
    /// the screen reflects the fresh session rather than the old conversation.
    pub fn clear(&mut self) {
        *self = Self::new();
    }

    /// Sets (or clears) the transient progress line pinned below the output.
    pub fn set_progress(&mut self, line: Option<Line<'static>>) {
        self.progress = line;
    }

    /// Shows `text` as a queued prompt below the pinned progress line.
    pub fn push_pending(&mut self, text: &str) {
        self.pending.push_back(text.to_owned());
    }

    /// Moves the oldest queued prompt into the scrollback as a committed user
    /// echo — the prompt joining the conversation. A no-op when none is
    /// queued, which is what an interrupted turn's drain looks like.
    pub fn commit_pending(&mut self) {
        if let Some(text) = self.pending.pop_front() {
            self.push_user_echo(&text);
        }
    }

    /// Drops cached row heights for `lines[from..]`, which are about to change.
    /// Every truncation of `lines` must call this: a stale entry would leave
    /// the viewport scrolled to the wrong row.
    fn invalidate_rows_from(&mut self, from: usize) {
        let cache = self.row_cache.get_mut();
        if cache.rows.len() > from {
            cache.rows.truncate(from);
        }
    }

    /// Brings the row-height cache up to date with `lines` at `width`.
    fn ensure_rows(&self, width: u16) {
        let mut cache = self.row_cache.borrow_mut();
        if cache.width != width {
            cache.width = width;
            cache.rows.clear();
        }
        for line in &self.lines[cache.rows.len().min(self.lines.len())..] {
            let rows = line_rows(line, width);
            cache.rows.push(rows);
        }
    }

    /// The uncommitted lines rendered after `lines`: the in-progress streamed
    /// line, the pinned progress line, and the queued prompts indented below
    /// it. Not cached — they change every frame, and there are few of them.
    fn tail_lines(&self) -> Vec<Line<'static>> {
        let mut tail = Vec::new();
        if !self.current.is_empty() {
            tail.push(Line::from(self.current.clone()));
        }
        if let Some(progress) = &self.progress {
            tail.push(progress.clone());
        }
        for text in &self.pending {
            tail.extend(pending_lines(text));
        }
        tail
    }

    /// Total wrapped rows the log occupies at `width`, from the cache — the
    /// scroll clamp needs this every frame, and re-wrapping the whole
    /// conversation for it made frame cost grow with session length.
    #[must_use]
    pub fn total_rows(&self, width: u16) -> usize {
        let width = width.max(1);
        self.ensure_rows(width);
        let committed: usize = self.row_cache.borrow().rows.iter().sum();
        committed
            + self
                .tail_lines()
                .iter()
                .map(|l| line_rows(l, width))
                .sum::<usize>()
    }

    /// The text to render when the first visible wrapped row is `top` in a
    /// pane `height` rows tall, with the residual row offset into its first
    /// logical line — the cached counterpart of [`window_rows`], cloning only
    /// the lines the pane can actually show instead of the whole log.
    ///
    /// Bounded at both ends on purpose. Skipping the lines above `top` is what
    /// keeps the residual inside ratatui's `u16` scroll; stopping at the
    /// bottom of the pane is what keeps a frame's cost independent of how much
    /// conversation sits *below* the viewport, which is the scrolled-back case
    /// (following the tail already clones almost nothing).
    #[must_use]
    pub fn window(&self, width: u16, top: usize, height: u16) -> (Text<'static>, u16) {
        let width = width.max(1);
        self.ensure_rows(width);
        let tail = self.tail_lines();
        let tail_rows: Vec<usize> = tail.iter().map(|l| line_rows(l, width)).collect();
        let mut skipped = 0usize;
        let mut skip = 0usize;
        let mut keep = 0usize;
        {
            let cache = self.row_cache.borrow();
            let rows = || cache.rows.iter().chain(tail_rows.iter());
            for r in rows() {
                if skipped + r > top {
                    break;
                }
                skipped += r;
                skip += 1;
            }
            // The first kept line starts `residual` rows above the pane, so
            // covering the pane takes `residual + height` rows of it.
            let need = (top - skipped).saturating_add(usize::from(height));
            let mut covered = 0usize;
            for r in rows().skip(skip) {
                if covered >= need {
                    break;
                }
                covered += r;
                keep += 1;
            }
        }
        let mut lines: Vec<Line<'static>> = Vec::new();
        if skip < self.lines.len() {
            let end = self.lines.len().min(skip + keep);
            lines.extend_from_slice(&self.lines[skip..end]);
            lines.extend(tail.into_iter().take(keep - (end - skip)));
        } else {
            lines.extend(tail.into_iter().skip(skip - self.lines.len()).take(keep));
        }
        (
            Text::from(lines),
            u16::try_from(top - skipped).unwrap_or(u16::MAX),
        )
    }

    /// The tail of the log, following the newest output in a pane `height`
    /// rows tall, laid out so that its bottom `strip` rows hold only text
    /// `narrow` columns wide: the last lines move into a narrow column, as
    /// many as it takes for every full-width row above them to end before the
    /// strip. That is what lets the `/buddy` stand in the strip, right of
    /// the column, without covering text.
    ///
    /// Markdown output moves a block (or a whole list) at a time and is
    /// rendered again at the narrow width, since its rows were wrapped for the
    /// full one and re-wrapping them would break both the lines and the
    /// gutter. Any other line is re-wrapped as it is.
    #[must_use]
    pub fn wrap_around(&self, width: u16, narrow: u16, height: u16, strip: u16) -> WrapAround {
        let (width, narrow) = (width.max(1), narrow.max(1));
        let pane = usize::from(height);
        let limit = pane.saturating_sub(usize::from(strip));
        // The last full-width row ends here: under the narrow column when the
        // two fill the pane (it follows the bottom), else under the
        // full-width text itself (the pane starts at the top).
        let fits = |above: usize, below: usize| {
            let end = if above + below >= pane {
                pane.saturating_sub(below)
            } else {
                above
            };
            end <= limit
        };
        let tail = self.tail_lines();
        let mut above = self.total_rows(width);
        let mut below = 0usize;
        // Pieces of the column, last first.
        let mut pieces: Vec<Vec<Line<'static>>> = Vec::new();
        let mut k = self.lines.len() + tail.len();
        'outer: while !fits(above, below) && k > 0 {
            if let Some(seg) = self.md_segments.iter().find(|s| s.end == k && s.start < k)
                && let Some(groups) = seg.groups()
            {
                for g in (0..groups.len()).rev() {
                    let from = k - groups[g].lines;
                    let rows: usize = self.lines[from..k]
                        .iter()
                        .map(|l| line_rows(l, width))
                        .sum();
                    above = above.saturating_sub(rows);
                    let piece = seg.narrow_group(groups, g, usize::from(narrow));
                    below += piece.iter().map(|l| line_rows(l, narrow)).sum::<usize>();
                    pieces.push(piece);
                    k = from;
                    if fits(above, below) {
                        break 'outer;
                    }
                }
                continue;
            }
            k -= 1;
            let line = self
                .lines
                .get(k)
                .unwrap_or_else(|| &tail[k - self.lines.len()]);
            above = above.saturating_sub(line_rows(line, width));
            below += line_rows(line, narrow);
            pieces.push(vec![line.clone()]);
        }
        let column: Vec<Line<'static>> = pieces.into_iter().rev().flatten().collect();
        WrapAround {
            above,
            below,
            column: Text::from(column),
        }
    }

    /// Renders the log (including the in-progress line, any pinned progress
    /// line, and any queued prompts below it) as ratatui text.
    #[must_use]
    pub fn to_text(&self) -> Text<'static> {
        let mut lines = self.lines.clone();
        lines.extend(self.tail_lines());
        Text::from(lines)
    }

    /// Maps a click at output-area cell (`col`, `row`) — with the log scrolled
    /// so its first visible wrapped row is `top` and wrapped at `width` — to the
    /// raw text of a code block, when the click lands on that block's header
    /// `⧉ copy` control. `None` otherwise.
    #[must_use]
    pub fn code_copy_at(&self, width: u16, top: usize, col: u16, row: u16) -> Option<String> {
        if self.code_blocks.is_empty() {
            return None;
        }
        let width = width.max(1);
        let target = top.checked_add(row as usize)?;
        let mut acc = 0usize;
        for (idx, line) in self.lines.iter().enumerate() {
            // Each logical line wraps independently (Wrap { trim: false }), so
            // its screen height matches how `render_output` lays it out.
            let height = Paragraph::new(Text::from(line.clone()))
                .wrap(Wrap { trim: false })
                .line_count(width)
                .max(1);
            if target < acc + height {
                // The header sits on the block's first wrapped row.
                if target != acc {
                    return None;
                }
                return self
                    .code_blocks
                    .iter()
                    .find(|r| r.header == idx && col >= r.copy_cols.0 && col <= r.copy_cols.1)
                    .map(|r| r.code.clone());
            }
            acc += height;
        }
        None
    }
}

impl RenderSink for OutputLog {
    fn visible_text(&mut self, text: &str) {
        // A generation's visible text almost always opens with a newline —
        // the model separates the answer from the think block it just closed,
        // and the plain renderer swallows that because it is already sitting
        // at column zero. Here it would commit a blank row above every
        // answer, so a segment's leading newlines are dropped: the blank line
        // between the last output and this one is `end_line`'s job, not the
        // model's.
        let is_empty_buf = match &self.md {
            MdStream::Idle => true,
            MdStream::Streaming { buf, .. } => buf.is_empty(),
        };
        let text = if is_empty_buf {
            text.trim_start_matches('\n')
        } else {
            text
        };
        if text.is_empty() {
            return;
        }
        match &mut self.md {
            MdStream::Idle => {
                self.end_line();
                self.md = MdStream::Streaming {
                    start: self.lines.len(),
                    buf: text.to_owned(),
                    last_render: None,
                    dirty: true,
                };
            }
            MdStream::Streaming { buf, dirty, .. } => {
                buf.push_str(text);
                *dirty = true;
            }
        }
        self.md_render_throttled();
    }
    fn think_text(&mut self, text: &str) {
        self.md_close();
        self.append(text, think_style());
    }
    fn tool_text(&mut self, text: &str) {
        self.md_close();
        self.append(text, visible_style());
    }
    fn error_text(&mut self, text: &str) {
        self.md_close();
        self.append(text, error_style());
    }
    fn preview_status(&mut self, text: Option<&str>) {
        self.apply_preview_status(text);
    }
}

/// Converts true-color ANSI art (from `logo-art`) into styled ratatui lines.
///
/// Understands the SGR subset the crate emits: `38;2;r;g;b` / `48;2;r;g;b`
/// truecolor, `39`/`49` defaults, and `\x1b[m` reset. Other bytes are text.
#[must_use]
pub fn ansi_to_lines(art: &str) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut run = String::new();
    let mut style = Style::default();
    let mut chars = art.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\x1b' if chars.peek() == Some(&'[') => {
                chars.next(); // consume '['
                let mut params = String::new();
                for pc in chars.by_ref() {
                    if pc == 'm' {
                        break;
                    }
                    params.push(pc);
                }
                if !run.is_empty() {
                    spans.push(Span::styled(std::mem::take(&mut run), style));
                }
                style = apply_sgr(style, &params);
            }
            '\n' => {
                if !run.is_empty() {
                    spans.push(Span::styled(std::mem::take(&mut run), style));
                }
                lines.push(Line::from(std::mem::take(&mut spans)));
            }
            other => run.push(other),
        }
    }
    if !run.is_empty() {
        spans.push(Span::styled(run, style));
    }
    if !spans.is_empty() {
        lines.push(Line::from(spans));
    }
    lines
}

/// Applies one SGR parameter string to a style (truecolor, 256-color, and
/// fg/bg reset only).
fn apply_sgr(mut style: Style, params: &str) -> Style {
    if params.is_empty() {
        return Style::default();
    }
    let parts: Vec<&str> = params.split(';').collect();
    let rgb = |i: usize| -> Color {
        let c = |k: usize| parts.get(k).and_then(|s| s.parse::<u8>().ok()).unwrap_or(0);
        Color::Rgb(c(i), c(i + 1), c(i + 2))
    };
    let mut i = 0;
    while i < parts.len() {
        match parts[i] {
            "" | "0" => {
                style = Style::default();
                i += 1;
            }
            "39" => {
                style = style.fg(Color::Reset);
                i += 1;
            }
            "49" => {
                style = style.bg(Color::Reset);
                i += 1;
            }
            "38" if parts.get(i + 1) == Some(&"2") => {
                style = style.fg(rgb(i + 2));
                i += 5;
            }
            "48" if parts.get(i + 1) == Some(&"2") => {
                style = style.bg(rgb(i + 2));
                i += 5;
            }
            "38" if parts.get(i + 1) == Some(&"5") => {
                if let Some(n) = parts.get(i + 2).and_then(|s| s.parse::<u8>().ok()) {
                    style = style.fg(Color::Indexed(n));
                }
                i += 3;
            }
            "48" if parts.get(i + 1) == Some(&"5") => {
                if let Some(n) = parts.get(i + 2).and_then(|s| s.parse::<u8>().ok()) {
                    style = style.bg(Color::Indexed(n));
                }
                i += 3;
            }
            _ => i += 1,
        }
    }
    style
}

/// Builds the styled user echo for a submitted prompt, one [`Line`] per line
/// the user typed.
///
/// One line per input line rather than one span holding the whole prompt: a
/// `\n` inside a [`Span`] is not a line break to Ratatui, it is a stray control
/// character, so a multi-line prompt built that way is echoed back as a single
/// run-on line.
///
/// Only the first line carries the red `*` bullet; the rest are indented two
/// columns so the block hangs under it and reads as one prompt rather than as
/// several. `\r\n` is folded to `\n` (bracketed paste from some terminals), and
/// the empty prompt still yields a single bullet line so the echo never
/// silently disappears.
#[must_use]
pub fn user_echo_lines(text: &str) -> Vec<Line<'static>> {
    let bullet = Style::default().fg(Color::Red).add_modifier(Modifier::BOLD);
    let body = Style::default()
        .fg(Color::White)
        .add_modifier(Modifier::BOLD);
    text.replace("\r\n", "\n")
        .split('\n')
        .enumerate()
        .map(|(i, line)| {
            Line::from(vec![
                Span::styled(if i == 0 { "* " } else { "  " }, bullet),
                Span::styled(line.to_string(), body),
            ])
        })
        .collect()
}

/// The indent that marks a prompt as still queued: it sits below the status
/// reporter line, two columns in from the committed conversation above it.
const PENDING_INDENT: &str = "  ";

/// A queued prompt's rows: exactly the rows [`user_echo_lines`] will commit,
/// shifted right by [`PENDING_INDENT`]. Dequeuing is then a pure change of
/// position — the same text, the same style, two columns left.
fn pending_lines(text: &str) -> Vec<Line<'static>> {
    user_echo_lines(text)
        .into_iter()
        .map(|line| {
            let mut spans = vec![Span::raw(PENDING_INDENT)];
            spans.extend(line.spans);
            Line::from(spans)
        })
        .collect()
}

/// A mouse selection over screen cells, in reading order: inclusive
/// `(x, y)` start and end positions.
pub type Selection = ((u16, u16), (u16, u16));

/// Orders two drag endpoints into reading order (top-to-bottom, then
/// left-to-right), returning a normalized [`Selection`].
#[must_use]
pub fn normalize_selection(a: (u16, u16), b: (u16, u16)) -> Selection {
    if (a.1, a.0) <= (b.1, b.0) {
        (a, b)
    } else {
        (b, a)
    }
}

/// Column bounds (inclusive) the selection covers on screen row `y`, clamped
/// to `area`; `None` when the row is outside the selection or the area.
fn selection_row_bounds(sel: Selection, area: Rect, y: u16) -> Option<(u16, u16)> {
    let ((sx, sy), (ex, ey)) = sel;
    if y < sy || y > ey || y < area.top() || y >= area.bottom() {
        return None;
    }
    let x0 = if y == sy { sx } else { area.left() };
    let x1 = if y == ey {
        ex
    } else {
        area.right().saturating_sub(1)
    };
    let x0 = x0.max(area.left());
    let x1 = x1.min(area.right().saturating_sub(1));
    (x0 <= x1).then_some((x0, x1))
}

/// Paints the selection as reversed video over the rendered cells.
pub fn highlight_selection(buf: &mut Buffer, area: Rect, sel: Selection) {
    for y in area.top()..area.bottom() {
        if let Some((x0, x1)) = selection_row_bounds(sel, area, y) {
            let row = Rect::new(x0, y, x1 - x0 + 1, 1);
            buf.set_style(row, Style::default().add_modifier(Modifier::REVERSED));
        }
    }
}

/// Extracts the selected text from the rendered screen buffer, one line per
/// screen row with trailing whitespace trimmed (WYSIWYG copy).
#[must_use]
pub fn selection_text(buf: &Buffer, area: Rect, sel: Selection) -> String {
    let mut out = Vec::new();
    for y in area.top()..area.bottom() {
        let Some((x0, x1)) = selection_row_bounds(sel, area, y) else {
            continue;
        };
        let mut line = String::new();
        for x in x0..=x1 {
            if let Some(cell) = buf.cell(ratatui::layout::Position::new(x, y)) {
                line.push_str(cell.symbol());
            }
        }
        out.push(line.trim_end().to_owned());
    }
    out.join("\n")
}

/// A drag selection stored in content space: an inclusive `(x, row)` start and
/// end where `row` is the absolute wrapped-line index (independent of scroll),
/// so the selection tracks the text as the viewport scrolls.
pub type ContentSelection = ((u16, usize), (u16, usize));

/// Orders two content-space endpoints into reading order (top-to-bottom, then
/// left-to-right).
fn order_content(sel: ContentSelection) -> ContentSelection {
    let (a, b) = sel;
    if (a.1, a.0) <= (b.1, b.0) {
        (a, b)
    } else {
        (b, a)
    }
}

/// Projects a [`ContentSelection`] onto the visible output area given the
/// current scroll `top` (in wrapped rows) and the area `height`. Endpoints
/// above or below the viewport clamp to its edges as full-width boundary rows,
/// so a selection larger than one screen still highlights its visible portion.
/// Returns `None` when the whole selection is off-screen. Screen rows are
/// relative to the area's top (the output area starts at row 0).
#[must_use]
pub fn selection_screen(sel: ContentSelection, top: usize, height: u16) -> Option<Selection> {
    let ((sx, sy), (ex, ey)) = order_content(sel);
    let bottom = top + height as usize; // exclusive
    if ey < top || sy >= bottom {
        return None;
    }
    // Above the viewport: start at the top-left, so row 0 selects from the left.
    let start = if sy < top {
        (0, 0)
    } else {
        (sx, u16::try_from(sy - top).unwrap_or(u16::MAX))
    };
    // Below the viewport: end at the bottom-right. `selection_row_bounds` clips
    // the column to the area, so `u16::MAX` is a safe "to end of row" sentinel.
    let end = if ey >= bottom {
        (u16::MAX, height.saturating_sub(1))
    } else {
        (ex, u16::try_from(ey - top).unwrap_or(u16::MAX))
    };
    Some((start, end))
}

/// A left-button gesture over the output pane, in content space.
///
/// Owned by both the idle loop and the mid-turn loop — selecting transcript
/// text must work while the model is generating, and the two paths would
/// otherwise drift — so the press/drag/release decisions live here rather than
/// in either event match.
#[derive(Debug, Default, Clone, Copy)]
pub struct DragSelect {
    sel: Option<ContentSelection>,
}

/// What a left-button release turned out to be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Release {
    /// The pointer moved: `sel` is the text to copy.
    Drag(ContentSelection),
    /// Press and release on one cell — a click at this content-space `(x, row)`.
    Click((u16, usize)),
    /// No gesture was in progress (the press belonged to another surface).
    None,
}

impl DragSelect {
    /// Starts a gesture at screen cell (`col`, `row`) with the pane scrolled to
    /// `top`, anchoring it to the content row so it stays on its text as output
    /// streams in underneath.
    pub fn press(&mut self, top: usize, col: u16, row: u16) {
        let at = (col, top.saturating_add(usize::from(row)));
        self.sel = Some((at, at));
    }

    /// Abandons any gesture: the press belonged to another surface (the prompt,
    /// a roster row, the jump hint).
    pub fn cancel(&mut self) {
        self.sel = None;
    }

    /// Extends a gesture in progress; a no-op when none is.
    pub fn drag(&mut self, top: usize, col: u16, row: u16) {
        if let Some((_, end)) = &mut self.sel {
            *end = (col, top.saturating_add(usize::from(row)));
        }
    }

    /// Ends the gesture, classifying it.
    pub fn release(&mut self) -> Release {
        match self.sel.take() {
            Some((a, b)) if a != b => Release::Drag((a, b)),
            Some((a, _)) => Release::Click(a),
            None => Release::None,
        }
    }

    /// The selection to highlight on this frame, if any.
    #[must_use]
    pub fn current(self) -> Option<ContentSelection> {
        self.sel
    }
}

/// Extracts the selected text for a [`ContentSelection`] by rendering just the
/// selected wrapped-row range into an off-screen buffer (reusing ratatui's own
/// wrapping) and reading it back — so a selection spanning more than the
/// visible viewport still copies in full. `width` is the wrapped output width.
#[must_use]
pub fn selection_text_content(log: &OutputLog, width: u16, sel: ContentSelection) -> String {
    use ratatui::widgets::Widget as _;
    let width = width.max(1);
    let ((sx, sy), (ex, ey)) = order_content(sel);
    let total = log.total_rows(width);
    if total == 0 || sy >= total {
        return String::new();
    }
    let ey = ey.min(total - 1);
    let height = u16::try_from(ey - sy + 1).unwrap_or(u16::MAX);
    let rect = Rect::new(0, 0, width, height);
    let mut buf = Buffer::empty(rect);
    let (text, scroll) = log.window(width, sy, height);
    Paragraph::new(text)
        .wrap(Wrap { trim: false })
        .scroll((scroll, 0))
        .render(rect, &mut buf);
    // Rebase into the buffer's own space (its row 0 is content row `sy`).
    let local: Selection = ((sx, 0), (ex, height.saturating_sub(1)));
    selection_text(&buf, rect, local)
}

/// The naive reference for [`OutputLog::window`]: drops the logical lines of
/// `text` that wrap entirely above row `top`, and
/// returns the remaining text with the residual row offset into its first
/// line. `Paragraph::scroll` takes a `u16`, so handing it the absolute row
/// froze the pane once a session passed 65 535 wrapped rows (and
/// `area.height + scroll.y` overflowed inside ratatui); after windowing, the
/// residual is below the first kept line's own row count.
/// Kept as a test-only reference: rendering itself uses the cache, and these
/// two must never disagree (`row_cache_matches_a_full_rewrap_after_edits`).
#[cfg(test)]
fn window_rows(
    mut text: Text<'static>,
    width: u16,
    top: usize,
    height: u16,
) -> (Text<'static>, u16) {
    let measure = |line: &Line<'static>| {
        Paragraph::new(Text::from(line.clone()))
            .wrap(Wrap { trim: false })
            .line_count(width)
    };
    let mut skipped_rows = 0usize;
    let mut skip = 0usize;
    for line in &text.lines {
        let rows = measure(line);
        if skipped_rows + rows > top {
            break;
        }
        skipped_rows += rows;
        skip += 1;
    }
    text.lines.drain(..skip);
    let need = (top - skipped_rows).saturating_add(usize::from(height));
    let mut covered = 0usize;
    let mut keep = 0usize;
    for line in &text.lines {
        if covered >= need {
            break;
        }
        covered += measure(line);
        keep += 1;
    }
    text.lines.truncate(keep);
    (text, u16::try_from(top - skipped_rows).unwrap_or(u16::MAX))
}

/// Minimal standard base64 (with padding) for the OSC 52 payload.
pub(crate) fn base64(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b1 = *chunk.get(1).unwrap_or(&0);
        let b2 = *chunk.get(2).unwrap_or(&0);
        let n = (u32::from(chunk[0]) << 16) | (u32::from(b1) << 8) | u32::from(b2);
        out.push(TABLE[(n >> 18) as usize & 63] as char);
        out.push(TABLE[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            TABLE[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

/// Copies `text` to the system clipboard: the local clipboard tool
/// (`crate::platform::desktop::copy_text`), plus an OSC 52 escape so it also
/// works over SSH in terminals that support it. Best-effort on both paths.
pub fn copy_to_clipboard(text: &str) {
    use std::io::Write as _;
    crate::platform::desktop::copy_text(text);
    let mut out = std::io::stdout();
    let _ = write!(out, "\x1b]52;c;{}\x1b\\", base64(text.as_bytes()));
    let _ = out.flush();
}

/// Reads the system clipboard as text, for an explicit Ctrl-V.
///
/// The local clipboard tool only, with no OSC 52 counterpart: reading the
/// clipboard back over an escape sequence needs a terminal reply, which would
/// mean draining the event stream mid-keypress. Over SSH the terminal's own
/// paste (which arrives as a bracketed
/// [`ratatui::crossterm::event::Event::Paste`]) is the working path, and it is
/// already handled.
///
/// Returns `None` when the clipboard is empty or holds no text — an image, for
/// instance, which the paste handler routes to `crate::imagepaste` instead.
#[must_use]
pub fn paste_from_clipboard() -> Option<String> {
    crate::platform::desktop::paste_text()
}

/// Scroll state of the output log viewport.
///
/// While [`OutputView::Following`] is active the view tracks the bottom of the
/// log (the streaming default). Scrolling back transitions to
/// [`OutputView::Scrolled`], pinning the viewport at wrapped-line offset `top`
/// with an optional clickable jump-to-bottom hint rect; `draw` clamps `top` in
/// place and re-enters `Following` once the view reaches the bottom again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputView {
    /// Tracking the newest output; `last_top` is the top row drawn on the last frame.
    Following { last_top: usize },
    /// Pinned at wrapped-line offset `top`, with the screen rect of the
    /// jump-to-bottom hint drawn on the last frame (if any).
    Scrolled {
        top: usize,
        jump_hint_rect: Option<Rect>,
    },
}

impl Default for OutputView {
    fn default() -> Self {
        Self::Following { last_top: 0 }
    }
}

impl OutputView {
    /// First wrapped log line shown on the last frame.
    #[must_use]
    pub const fn top(self) -> usize {
        match self {
            Self::Following { last_top } => last_top,
            Self::Scrolled { top, .. } => top,
        }
    }

    /// True when the view tracks the newest output.
    #[must_use]
    pub const fn is_following(self) -> bool {
        matches!(self, Self::Following { .. })
    }

    /// Screen rect of the jump-to-bottom hint drawn on the last frame, if any.
    #[must_use]
    pub const fn jump_hint_rect(self) -> Option<Rect> {
        match self {
            Self::Following { .. } => None,
            Self::Scrolled { jump_hint_rect, .. } => jump_hint_rect,
        }
    }

    /// Re-pins the view to the bottom of the log.
    pub fn follow_bottom(&mut self) {
        *self = Self::Following {
            last_top: self.top(),
        };
    }

    /// Pins the viewport at wrapped-line offset `top`.
    pub fn scroll_to(&mut self, top: usize) {
        *self = Self::Scrolled {
            top,
            jump_hint_rect: None,
        };
    }

    /// Scrolls by `delta` wrapped lines relative to the current top.
    pub fn scroll_by(&mut self, delta: isize) {
        self.scroll_to(self.top().saturating_add_signed(delta));
    }
}

/// Theme accent, used for the prompt separator rule and panel accents.
///
/// The active profile's `accent` when it declares one, else the built-in
/// green. Resolved once: a profile never changes mid-process.
fn theme_accent() -> Color {
    static ACCENT: std::sync::OnceLock<Color> = std::sync::OnceLock::new();
    *ACCENT.get_or_init(
        || match crate::profile::active().and_then(|a| a.spec.accent) {
            Some(crate::profile::Accent::Indexed(i)) => Color::Indexed(i),
            Some(crate::profile::Accent::Rgb(r, g, b)) => Color::Rgb(r, g, b),
            None => Color::Indexed(114),
        },
    )
}

/// How the running profile paints the status verb.
///
/// The active profile's `accent`/`secondary` pair when it declares either, else
/// `None` for the built-in [`crate::status::SHIMMER_RAMP`] over the default
/// accent. Resolved once, like [`theme_accent`]: a profile never changes
/// mid-process.
fn theme_shimmer() -> Option<crate::profile::Shimmer> {
    static SHIMMER: std::sync::OnceLock<Option<crate::profile::Shimmer>> =
        std::sync::OnceLock::new();
    *SHIMMER.get_or_init(|| {
        let spec = crate::profile::active().map(|a| a.spec.clone())?;
        crate::profile::shimmer_ramp(spec.accent, spec.secondary)
    })
}

/// A cheap, cloneable snapshot of the task list for rendering (issue #35): the
/// status-bar counter plus the strip rows. Sent worker→UI over
/// [`crate::worker::UiEvent::Tasks`] and passed straight into [`draw`], so
/// neither thread needs to reach into session state during a frame.
#[derive(Debug, Clone, Default)]
pub struct TaskView {
    completed: usize,
    total: usize,
    /// `(text, is_active)` rows for the contextual strip, already capped.
    rows: Vec<(String, bool)>,
    /// The full `/tasks` text, so a click on the footer's counter can open
    /// the list mid-turn, when the UI thread has no session to render it from.
    report: String,
}

impl From<&crate::tasks::TaskList> for TaskView {
    fn from(list: &crate::tasks::TaskList) -> Self {
        Self::with_goal(list, None)
    }
}

impl TaskView {
    /// A view whose `/tasks` report also carries the durable goal, exactly as
    /// the typed `/tasks` renders it.
    #[must_use]
    pub fn with_goal(list: &crate::tasks::TaskList, goal: Option<&crate::goal::GoalState>) -> Self {
        let (completed, total) = list.counter().unwrap_or((0, 0));
        Self {
            completed,
            total,
            rows: list.strip_rows(),
            report: list.render_list(goal),
        }
    }

    /// The `/tasks` text for the panel the footer's counter opens.
    #[must_use]
    pub fn report(&self) -> &str {
        &self.report
    }

    /// `(completed, total)` for the status-bar counter, or `None` when empty.
    #[must_use]
    pub fn counter(&self) -> Option<(usize, usize)> {
        if self.total == 0 {
            None
        } else {
            Some((self.completed, self.total))
        }
    }

    /// True when the list is non-empty and fully completed (counter goes dim).
    #[must_use]
    pub fn all_done(&self) -> bool {
        self.total > 0 && self.completed == self.total
    }

    /// Strip rows above the separator rule, `(text, is_active)`, already capped
    /// at three by [`crate::tasks::TaskList::strip_rows`].
    #[must_use]
    pub fn strip_rows(&self) -> &[(String, bool)] {
        &self.rows
    }
}

/// Splits `area` into `(output, input, status)` rows, giving the input
/// `input_rows` rows. When `has_prompt`, a
/// one-row green rule is inserted just above the input line (and drawn here),
/// separating the scrollback from the resting prompt; while the agent is busy
/// (no prompt) the rule is omitted.
fn frame_rows(
    frame: &mut Frame,
    area: Rect,
    has_prompt: bool,
    input_rows: u16,
    tasks: &TaskView,
    roster: &RosterView,
) -> (Rect, Rect, Rect) {
    // The task strip (issue #35) sits directly above the rule; it appears only
    // at rest (with a prompt) and only when a task is in flight, capped at
    // three rows so it never crowds the scrollback.
    let strip = if has_prompt { tasks.strip_rows() } else { &[] };
    let strip_rows = u16::try_from(strip.len()).unwrap_or(0);
    // Reserve a third status row for an own-line tip, but only while the agent
    // works (no resting prompt to shift). `status_bar_lines` renders under the
    // same predicate, so height and content agree.
    let status_rows = if tip_on_own_line(!has_prompt, anim_tick_ms()) {
        STATUS_ROWS + 1
    } else {
        STATUS_ROWS
    };
    let FrameGeom {
        output,
        input,
        status,
        rule_top,
        rule_bottom,
        strip: strip_area,
        roster: roster_area,
    } = frame_geom(
        area,
        has_prompt,
        input_rows,
        strip_rows,
        roster.height(),
        status_rows,
    );
    // Draw-site instrumentation for `--ui-remote`. This is the one place both
    // `draw` and `draw_btw_split` funnel through, so the frame is reset and
    // the structural regions published here; `render_input` and `render_popup`
    // append their own regions later in the same pass.
    crate::uiremote::begin_frame();
    if crate::uiremote::recording_enabled() {
        crate::uiremote::region("root", area, &[]);
        crate::uiremote::region("output", output, &[]);
        crate::uiremote::region("status", status, &[]);
    }
    if let Some(strip_area) = strip_area {
        render_task_strip(frame, strip_area, strip);
    }
    set_roster_rect(roster_area);
    set_roster_rows(if roster_area.is_some() {
        &roster.rows
    } else {
        &[]
    });
    if let Some(roster_area) = roster_area {
        if crate::uiremote::recording_enabled() {
            crate::uiremote::region("roster", roster_area, &[]);
        }
        render_agent_roster(frame, roster_area, roster);
    }
    // Both rules bracket the resting prompt (above and below the input).
    for rule in [rule_top, rule_bottom].into_iter().flatten() {
        let text = "─".repeat(rule.width as usize);
        frame.render_widget(
            Paragraph::new(Span::styled(text, Style::default().fg(theme_accent()))),
            rule,
        );
    }
    // Drawn over the rules, so they need the rules painted first: the session
    // name on the rule above the prompt, the transient figures on the one
    // below it.
    if let Some(rule) = rule_top {
        render_session_name(frame, rule);
    }
    if let Some(rule) = rule_bottom {
        render_perf_text(frame, rule);
    }
    set_rule_bottom_rect(rule_bottom);
    if let Ok(mut slot) = OUTPUT_RECT.lock() {
        *slot = output;
    }
    (output, input, status)
}

/// Where the last drawn frame put the output pane, for overlays drawn after
/// it in the same frame ([`last_output_rect`]).
static OUTPUT_RECT: std::sync::Mutex<Rect> = std::sync::Mutex::new(Rect::ZERO);

/// The output pane of the frame being drawn, once `draw` or
/// `draw_btw_split` has laid it out: what the idle repaint stands the
/// `/buddy` on.
pub fn last_output_rect() -> Rect {
    OUTPUT_RECT.lock().map_or(Rect::ZERO, |r| *r)
}

/// Where the last drawn frame put the rule below the prompt, for
/// [`repaint_rule_bottom`]. `None` when the frame had no prompt.
static RULE_BOTTOM_RECT: std::sync::Mutex<Option<Rect>> = std::sync::Mutex::new(None);

fn set_rule_bottom_rect(rect: Option<Rect>) {
    if let Ok(mut slot) = RULE_BOTTOM_RECT.lock() {
        *slot = rect;
    }
}

/// Rewrites the rule below the prompt straight to the terminal, every cell,
/// bypassing the frame diff. Called once the figures label has been cleared
/// (`set_perf_text("")`): a glyph the terminal draws wider than ratatui
/// measures leaves a cell the diff believes unchanged and the terminal shows
/// blank — a notch where the label was — and a full `Terminal::clear` fixes
/// it at the price of a whole-screen flicker. This repaints the one row the
/// artefact can be on. The buffer already holds a plain rule for the row, so
/// the next frame's diff agrees with what is now on screen; the cursor is
/// repositioned by that frame as every frame does.
pub fn repaint_rule_bottom(terminal: &mut ratatui::DefaultTerminal) {
    use ratatui::crossterm::style::{Color as CColor, ResetColor, SetForegroundColor};
    use ratatui::crossterm::{cursor::MoveTo, queue, style::Print};
    use std::io::Write as _;
    let Some(rule) = RULE_BOTTOM_RECT.lock().ok().and_then(|r| *r) else {
        return;
    };
    if let Ok(mut last) = LAST_RULE_ROW.lock() {
        *last = None;
    }
    let backend = terminal.backend_mut();
    let _ = queue!(
        backend,
        MoveTo(rule.x, rule.y),
        SetForegroundColor(match theme_accent() {
            Color::Rgb(r, g, b) => CColor::Rgb { r, g, b },
            Color::Indexed(i) => CColor::AnsiValue(i),
            _ => CColor::AnsiValue(114),
        }),
        Print("─".repeat(rule.width as usize)),
        ResetColor
    );
    let _ = backend.flush();
}

/// One drawn row: its origin and each visible cell's symbol and foreground,
/// wide symbols once, in order.
pub type RuleRow = (u16, u16, Vec<(String, Color)>);

/// The rule below the prompt as the frame just drawn holds it, for
/// [`repaint_rule_if_changed`]. `None` without a rule, or when anything but
/// plain coloured text covers it (an overlay with a background or a
/// modifier), which the plain rewrite would not reproduce.
#[must_use]
pub fn rule_bottom_cells(buf: &Buffer) -> Option<RuleRow> {
    let rule = RULE_BOTTOM_RECT.lock().ok().and_then(|r| *r)?;
    row_cells(buf, rule)
}

/// The visible cells of the one-row `rule` in `buf` (see
/// [`rule_bottom_cells`]).
fn row_cells(buf: &Buffer, rule: Rect) -> Option<RuleRow> {
    let area = buf.area;
    if rule.y < area.y || rule.y >= area.bottom() || rule.right() > area.right() {
        return None;
    }
    let mut cells = Vec::with_capacity(rule.width as usize);
    let mut x = rule.x;
    while x < rule.right() {
        let cell = &buf[(x, rule.y)];
        if cell.bg != Color::Reset || !cell.modifier.is_empty() {
            return None;
        }
        if cell.diff_option == ratatui::buffer::CellDiffOption::Skip {
            x += 1;
            continue;
        }
        let sym = cell.symbol();
        cells.push((sym.to_owned(), cell.fg));
        x += u16::try_from(sym.width().max(1)).unwrap_or(1);
    }
    Some((rule.x, rule.y, cells))
}

/// The row [`repaint_rule_if_changed`] last wrote, so an unchanged row is
/// left to the frame diff.
static LAST_RULE_ROW: std::sync::Mutex<Option<RuleRow>> = std::sync::Mutex::new(None);

/// Rewrites the rule below the prompt straight to the terminal, the whole
/// row in one run, whenever the frame changed it — in practice whenever the
/// figures on it move.
///
/// The frame diff writes only the cells it believes changed, at the columns
/// ratatui measured. Once the terminal and ratatui disagree about a cell on
/// this row (a glyph drawn wider than measured, a wide glyph half
/// overwritten as the right-aligned label shifts), later digit updates land
/// on the wrong cells and the figures read `7213 t/s` for `72.1`. Writing
/// the whole row from its first column puts every cell back where the
/// terminal itself lays it out, in the same frame.
pub fn repaint_rule_if_changed(terminal: &mut ratatui::DefaultTerminal, row: Option<RuleRow>) {
    use ratatui::crossterm::style::{Print, ResetColor, SetForegroundColor};
    use ratatui::crossterm::{cursor::MoveTo, queue};
    use std::io::Write as _;
    let Some(row) = row else {
        return;
    };
    let Ok(mut last) = LAST_RULE_ROW.lock() else {
        return;
    };
    if last.as_ref() == Some(&row) {
        return;
    }
    let backend = terminal.backend_mut();
    let _ = queue!(backend, MoveTo(row.0, row.1));
    let mut fg = None;
    for (sym, color) in &row.2 {
        if fg != Some(*color) {
            let _ = queue!(backend, SetForegroundColor(crossterm_color(*color)));
            fg = Some(*color);
        }
        let _ = queue!(backend, Print(sym));
    }
    let _ = queue!(backend, ResetColor);
    let _ = backend.flush();
    *last = Some(row);
}

/// What every front end runs once a frame is on screen: the Warp logo
/// placement ([`crate::logo::after_draw`]) and [`settle_text_emoji`].
pub fn after_draw(buf: &Buffer) {
    crate::logo::after_draw(buf);
    settle_text_emoji(buf);
}

/// Whether `symbol` is a text-style character turned emoji by U+FE0F
/// (`✈️`, `❄️`, `☕️`): ratatui counts two columns for it, and terminals
/// disagree — many advance the cursor by one.
fn is_text_emoji(symbol: &str) -> bool {
    let mut chars = symbol.chars();
    matches!(
        (chars.next(), chars.next(), chars.next()),
        (Some(base), Some('\u{fe0f}'), None) if base.width() == Some(1)
    )
}

/// The text-style emoji [`settle_text_emoji`] settled last frame, so an
/// unchanged screen costs nothing.
static SETTLED_EMOJI: std::sync::Mutex<Vec<(u16, u16, String)>> = std::sync::Mutex::new(Vec::new());

/// Clears the cell to the right of each text-style emoji, then redraws the
/// emoji over it.
///
/// Ratatui counts `✈️` as two columns and never writes the second, which it
/// takes for the glyph's right half. A terminal that advances one column
/// for it keeps whatever that cell last held, so a spinner verb reads
/// `Traveling ✈️……` and its clock `3m522s`. Writing a space there first and
/// the emoji after is right either way: a terminal that draws the emoji two
/// wide covers the space, one that draws it one wide is left with a blank.
/// The cursor and colours are saved and restored around the writes, so the
/// frame's own cursor stays where ratatui put it.
pub fn settle_text_emoji(buf: &Buffer) {
    use ratatui::crossterm::style::{Print, SetBackgroundColor, SetForegroundColor};
    use ratatui::crossterm::{cursor::MoveTo, queue};
    let area = buf.area;
    let mut found = Vec::new();
    for y in area.top()..area.bottom() {
        for x in area.left()..area.right().saturating_sub(1) {
            let sym = buf[(x, y)].symbol();
            if is_text_emoji(sym) {
                found.push((x, y, sym.to_owned()));
            }
        }
    }
    let Ok(mut last) = SETTLED_EMOJI.lock() else {
        return;
    };
    if *last == found {
        return;
    }
    let mut seq: Vec<u8> = b"\x1b7".to_vec();
    for (x, y, sym) in &found {
        let here = &buf[(*x, *y)];
        let right = &buf[(*x + 1, *y)];
        let _ = queue!(
            seq,
            MoveTo(*x + 1, *y),
            SetBackgroundColor(crossterm_color(right.bg)),
            Print(' '),
            MoveTo(*x, *y),
            SetForegroundColor(crossterm_color(here.fg)),
            SetBackgroundColor(crossterm_color(here.bg)),
            Print(sym)
        );
    }
    seq.extend_from_slice(b"\x1b8");
    if !found.is_empty() {
        let _ = crate::buddy::write_to_terminal(&String::from_utf8_lossy(&seq));
    }
    *last = found;
}

/// `color` for a raw crossterm write.
fn crossterm_color(color: Color) -> ratatui::crossterm::style::Color {
    use ratatui::crossterm::style::Color as C;
    match color {
        Color::Reset => C::Reset,
        Color::Black => C::Black,
        Color::Red => C::DarkRed,
        Color::Green => C::DarkGreen,
        Color::Yellow => C::DarkYellow,
        Color::Blue => C::DarkBlue,
        Color::Magenta => C::DarkMagenta,
        Color::Cyan => C::DarkCyan,
        Color::Gray => C::Grey,
        Color::DarkGray => C::DarkGrey,
        Color::LightRed => C::Red,
        Color::LightGreen => C::Green,
        Color::LightYellow => C::Yellow,
        Color::LightBlue => C::Blue,
        Color::LightMagenta => C::Magenta,
        Color::LightCyan => C::Cyan,
        Color::White => C::White,
        Color::Rgb(r, g, b) => C::Rgb { r, g, b },
        Color::Indexed(i) => C::AnsiValue(i),
    }
}

/// Columns of bare rule kept to the right of the session name, so the label
/// reads as sitting on the line rather than running off its end.
const SESSION_NAME_GAP: u16 = 2;

/// Shortest run of rule left of the session name; below this the label is
/// dropped rather than swallowing the whole line on a narrow terminal.
const SESSION_NAME_MIN_RULE: u16 = 8;

/// Floats the session name at the right end of the rule above the prompt, so the
/// name the transcript will be saved under is visible from the first frame
/// instead of only being announced on exit.
fn render_session_name(frame: &mut Frame, rule: Rect) {
    let name = session_name();
    render_rule_label(frame, rule, &name, "session_name", "name");
}

/// Floats the transient performance figures (`status::perf_segment`) at the
/// right end of the rule *below* the prompt: prefill and generation rates,
/// the MTP per-step figures. They change many times a second, so they live
/// here rather than in the footer, which is what lets the footer hold still.
fn render_perf_text(frame: &mut Frame, rule: Rect) {
    let text = perf_text();
    render_rule_label(frame, rule, &text, "perf", "text");
}

/// Floats `text` at the right end of `rule`, in a gap cut into the rule, with
/// [`SESSION_NAME_GAP`] columns of rule to its right; dropped entirely when
/// fewer than [`SESSION_NAME_MIN_RULE`] columns of rule would be left of it,
/// so a narrow terminal keeps its line rather than losing it to a label.
/// `region` and `field` name the UI-tree region for remote inspection.
fn render_rule_label(frame: &mut Frame, rule: Rect, text: &str, region: &str, field: &str) {
    if text.is_empty() {
        return;
    }
    // Spaces on both sides: the label sits in a gap in the rule, not on top of it.
    let label = format!(" {text} ");
    let w = u16::try_from(crate::status::visible_width(&label)).unwrap_or(u16::MAX);
    if rule.width < w.saturating_add(SESSION_NAME_GAP + SESSION_NAME_MIN_RULE) {
        return;
    }
    let area = Rect::new(rule.right() - SESSION_NAME_GAP - w, rule.y, w, 1);
    crate::uiremote::region(
        region,
        area,
        &[(field, crate::tools::mcp::Json::Str(text.to_owned()))],
    );
    frame.render_widget(
        Paragraph::new(Span::styled(
            label,
            Style::default().fg(Color::Indexed(245)),
        )),
        area,
    );
}

/// The transient figures the next frame floats on the rule below the prompt.
/// A process global for the same reason as [`SESSION_NAME`].
static PERF_TEXT: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// Publishes the transient figures for later frames to draw; empty clears.
pub fn set_perf_text(text: &str) {
    if let Ok(mut slot) = PERF_TEXT.lock()
        && *slot != text
    {
        slot.clear();
        slot.push_str(text);
    }
}

/// The published transient figures, empty when none.
#[must_use]
pub fn perf_text() -> String {
    PERF_TEXT.lock().map(|s| s.clone()).unwrap_or_default()
}

/// The session name the next frame will float on the rule above the prompt.
///
/// A process global rather than a `draw` parameter: every one of `draw`'s call
/// sites would otherwise have to thread it through, including the ones that
/// repaint from inside a slow command with no session in reach.
static SESSION_NAME: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// Publishes the current session's name for later frames to draw.
pub fn set_session_name(name: &str) {
    if let Ok(mut slot) = SESSION_NAME.lock()
        && *slot != name
    {
        slot.clear();
        slot.push_str(name);
    }
}

/// The published session name, empty when none has been set.
#[must_use]
pub fn session_name() -> String {
    SESSION_NAME.lock().map(|s| s.clone()).unwrap_or_default()
}

/// Draws the contextual task strip: the active task in the theme green the rule
/// uses, pending tasks in the `Indexed(238)` gray thinking text uses.
fn render_task_strip(frame: &mut Frame, area: Rect, rows: &[(String, bool)]) {
    for (i, (text, is_active)) in rows.iter().enumerate() {
        let Some(y) = area.y.checked_add(u16::try_from(i).unwrap_or(u16::MAX)) else {
            break;
        };
        if y >= area.bottom() {
            break;
        }
        let style = if *is_active {
            Style::default().fg(theme_accent())
        } else {
            Style::default().fg(Color::Indexed(238))
        };
        let marker = if *is_active { "▸ " } else { "  " };
        let row = Rect::new(area.x, y, area.width, 1);
        frame.render_widget(
            Paragraph::new(Span::styled(format!("{marker}{text}"), style)),
            row,
        );
    }
}

/// Widest the task column is allowed to get, whatever the terminal's width. Set
/// so a row stays scannable at a glance — long enough to recognise which job is
/// which, short enough that the eye still finds the name and the tally.
const TASK_MAX_COLS: u16 = 44;

/// Draws the sub-agent roster below the status bar: one row per agent, `main`
/// first, each with a state bullet, its name, the task it was given, and —
/// right-aligned — how long it has run and what it has spent.
///
/// `area`'s first row is left blank, separating the roster from the status bar
/// the way the task strip is separated from the rule above it.
fn render_agent_roster(frame: &mut Frame, area: Rect, roster: &RosterView) {
    let dim = Style::default().fg(Color::Indexed(245));
    for (i, row) in roster.rows.iter().enumerate() {
        // +1 for the blank separator row.
        let Some(y) = area
            .y
            .checked_add(u16::try_from(i.saturating_add(1)).unwrap_or(u16::MAX))
        else {
            break;
        };
        if y >= area.bottom() {
            break;
        }
        let line = Rect::new(area.x, y, area.width, 1);
        let mut name = Style::default().fg(Color::Indexed(252));
        if row.running {
            name = name.add_modifier(Modifier::BOLD);
        }
        // Yellow marks the agent whose output is on screen; green is reserved
        // for the filled bullet of a finished run, so the two never compete.
        if row.expanded {
            name = name.fg(Color::Yellow);
        }
        let mut spans = vec![
            Span::styled(
                if row.cursor { "› " } else { "  " },
                Style::default().fg(theme_accent()),
            ),
            Span::styled(
                if row.running { "○ " } else { "● " },
                if row.running {
                    name
                } else {
                    Style::default().fg(theme_accent())
                },
            ),
            Span::styled(row.label.clone(), name),
        ];
        // The right-hand tally, and how much room the activity has left once
        // it is reserved. Both are dropped on a narrow terminal rather than
        // wrapped: the roster is strictly one row per agent.
        // Elapsed alone is still worth showing: a local engine reports its token
        // count only once a pass completes, and suppressing the whole tally until
        // then left the row looking like it carried no telemetry at all.
        let tally = match (row.elapsed.as_str(), row.tokens.as_str()) {
            ("", t) => t.to_owned(),
            (e, "") => e.to_owned(),
            (e, t) => format!("{e} · {t}"),
        };
        let tally_width = u16::try_from(tally.chars().count()).unwrap_or(u16::MAX);
        let used = u16::try_from(
            spans
                .iter()
                .map(|s| s.content.chars().count())
                .sum::<usize>(),
        )
        .unwrap_or(u16::MAX);
        // Leave a two-column gutter between the task and the tally, and cap the
        // task at [`TASK_MAX_COLS`] however much room is left: a task is prose,
        // and letting it run to the edge turns the roster into a wall of text
        // rather than a glance.
        let room = area
            .width
            .saturating_sub(used)
            .saturating_sub(tally_width)
            .saturating_sub(4)
            .min(TASK_MAX_COLS);
        if !row.activity.is_empty() && room > 0 {
            let mut activity: String = row.activity.chars().take(room as usize).collect();
            if activity.chars().count() < row.activity.chars().count() {
                activity.pop();
                activity.push('…');
            }
            spans.push(Span::raw("  "));
            spans.push(Span::styled(activity, if row.running { name } else { dim }));
        }
        frame.render_widget(Paragraph::new(Line::from(spans)), line);
        if !tally.is_empty() && area.width > tally_width {
            frame.render_widget(
                Paragraph::new(Span::styled(
                    tally,
                    if row.running {
                        dim.add_modifier(Modifier::BOLD)
                    } else {
                        dim
                    },
                )),
                Rect::new(area.right() - tally_width, y, tally_width, 1),
            );
        }
    }
}

/// Pure geometry behind [`frame_rows`]: returns
/// `(output, input, status, rule_top, rule_bottom, strip)`. The rules bracket
/// the resting prompt (one above, one below) and are present only when
/// `has_prompt`; `strip` only when `strip_rows > 0`.
///
/// Split out so layout can be computed (and tested) without a `Frame`.
/// Rows the status bar occupies: the directory/branch row plus the volatile row
/// (see [`status_bar_lines`]). Named so the layout and the renderer cannot
/// disagree about the height.
const STATUS_ROWS: u16 = 2;

fn frame_geom(
    area: Rect,
    has_prompt: bool,
    input_rows: u16,
    strip_rows: u16,
    roster_rows: u16,
    status_rows: u16,
) -> FrameGeom {
    // The roster sits below everything, and it never shrinks the scrollback to
    // nothing: on a short terminal it gives its rows back to the output.
    let roster_rows = roster_rows.min(
        area.height
            .saturating_sub(status_rows.saturating_add(input_rows).saturating_add(3)),
    );
    if has_prompt {
        let r = Layout::vertical([
            Constraint::Min(1),              // output
            Constraint::Length(strip_rows),  // task strip (0 when idle-empty)
            Constraint::Length(1),           // top rule
            Constraint::Length(input_rows),  // input
            Constraint::Length(1),           // bottom rule
            Constraint::Length(status_rows), // status (2 rows, +1 for an own-line tip: see status_bar_lines)
            Constraint::Length(roster_rows), // sub-agent roster (0 until one runs)
        ])
        .split(area);
        FrameGeom {
            output: r[0],
            input: r[3],
            status: r[5],
            rule_top: Some(r[2]),
            rule_bottom: Some(r[4]),
            strip: (strip_rows > 0).then(|| r[1]),
            roster: (roster_rows > 0).then(|| r[6]),
        }
    } else {
        let r = Layout::vertical([
            Constraint::Min(1),
            Constraint::Length(1),
            Constraint::Length(status_rows),
            Constraint::Length(roster_rows),
        ])
        .split(area);
        FrameGeom {
            output: r[0],
            input: r[1],
            status: r[2],
            rule_top: None,
            rule_bottom: None,
            strip: None,
            roster: (roster_rows > 0).then(|| r[3]),
        }
    }
}

/// The rows [`frame_geom`] carves `area` into. A struct rather than a tuple
/// because there are now seven of them and a positional `.4` at the call site
/// says nothing about which row it is.
struct FrameGeom {
    output: Rect,
    input: Rect,
    status: Rect,
    /// Present only with a resting prompt: the rules bracketing it.
    rule_top: Option<Rect>,
    rule_bottom: Option<Rect>,
    /// Present only when non-empty.
    strip: Option<Rect>,
    roster: Option<Rect>,
}

/// Splits the resting-prompt input into styled spans so a valid command is
/// highlighted live as the user types: a known `/command` token in theme green,
/// and the shell-escape marker colored by where its output goes. Anything else
/// stays default-styled.
///
/// Validity mirrors dispatch: the green highlight appears only when the whole
/// line parses as a known command ([`crate::config::slash_command_known`]), so
/// partial (`/hel`) and unknown (`/nope`) inputs stay plain until complete.
///
/// `/subagent:<name>` splits further — see [`subagent_spans`] — because the
/// command being known says nothing about the name being known.
fn input_spans(input: &str) -> Vec<Span<'static>> {
    mark_image_placeholders(input_spans_bare(input))
}

/// Re-inks every `[Image #n]` token cyan inside otherwise-unstyled spans, so an
/// attached image reads as a reference rather than as typed text. Styled spans
/// (a command token, a shell marker) are left as they are.
fn mark_image_placeholders(spans: Vec<Span<'static>>) -> Vec<Span<'static>> {
    let tag = Style::default().fg(Color::Cyan);
    let mut out = Vec::with_capacity(spans.len());
    for span in spans {
        if span.style != Style::default() {
            out.push(span);
            continue;
        }
        let text = span.content.as_ref();
        let mut at = 0;
        for (start, end, _) in crate::imagepaste::placeholders(text) {
            if start > at {
                out.push(Span::raw(text[at..start].to_string()));
            }
            out.push(Span::styled(text[start..end].to_string(), tag));
            at = end;
        }
        if at < text.len() {
            out.push(Span::raw(text[at..].to_string()));
        }
    }
    out
}

fn input_spans_bare(input: &str) -> Vec<Span<'static>> {
    // Shell escape: the marker is colored by consequence, which is the one
    // thing the two forms differ in and the one thing that is invisible once
    // typed. Red `!` feeds the command and its output to the model as history;
    // green `!!` keeps it between the user and the shell. Only the marker is
    // colored — any non-empty command is "valid", so the text after it stays
    // plain.
    if let Some(rest) = input.strip_prefix('!') {
        let (marker, color, rest) = match rest.strip_prefix('!') {
            Some(rest) => ("!!", theme_accent(), rest),
            None => ("!", Color::Red, rest),
        };
        let mut spans = vec![Span::styled(marker.to_string(), Style::default().fg(color))];
        if !rest.is_empty() {
            spans.push(Span::raw(rest.to_string()));
        }
        return spans;
    }
    // Slash command: highlight the leading command token green, but only when
    // the line as a whole is a known command invocation.
    if input.starts_with('/') && crate::config::slash_command_known(input) {
        let token_len = input.find(char::is_whitespace).unwrap_or(input.len());
        let (cmd, rest) = input.split_at(token_len);
        let mut spans = subagent_spans(cmd).unwrap_or_else(|| {
            vec![Span::styled(
                cmd.to_string(),
                Style::default().fg(theme_accent()),
            )]
        });
        if !rest.is_empty() {
            spans.push(Span::raw(rest.to_string()));
        }
        return spans;
    }
    vec![Span::raw(input.to_string())]
}

/// Splits a `/subagent:<name>` token into a green `/subagent` and a `:<name>`
/// coloured by whether that definition exists — green when it resolves, red
/// when it does not.
///
/// `None` for any other command, so the caller falls back to colouring the
/// whole token green. The point is to answer "did I spell it right?" while the
/// line is still being typed: dispatch rejects an unknown name outright, and
/// finding that out after pressing Enter is finding out too late.
fn subagent_spans(cmd: &str) -> Option<Vec<Span<'static>>> {
    let name = crate::agents::command_name(cmd)?;
    let color = if crate::agents::is_known(name) {
        theme_accent()
    } else {
        Color::Red
    };
    Some(vec![
        Span::styled(
            crate::agents::SUBAGENT_COMMAND.to_string(),
            Style::default().fg(theme_accent()),
        ),
        Span::styled(format!(":{name}"), Style::default().fg(color)),
    ])
}

/// Computes the popup rect: it floats up from the top edge of the input,
/// overlaying the output pane, so it never reaches the status bar. When fewer
/// rows fit above the input than requested it shrinks rather than moving down.
///
/// The bottom row deliberately overlays the green separator rule drawn by
/// [`frame_rows`]: the popup then sits flush against the prompt it is completing
/// (leaving a blank gap instead reads as a detached, floating box), and the rule
/// is redrawn the moment the popup closes.
#[must_use]
pub fn popup_rect(output: Rect, input: Rect, rows: u16) -> Rect {
    let space_above = input.y.saturating_sub(output.y);
    let h = rows
        .min(space_above)
        .min(output.height)
        .min(u16::try_from(crate::complete::max_rows()).unwrap_or(u16::MAX));
    if h == output.height && output.height < space_above {
        // The output pane itself is the limiting factor (a tall multi-line
        // input has squeezed it down): anchor to its top rather than
        // floating with a gap between the popup and the input above it.
        Rect::new(output.x, output.y, output.width, h)
    } else {
        Rect::new(output.x, input.y.saturating_sub(h), output.width, h)
    }
}

/// A dismissable report pinned to the bottom of the output pane: a bordered
/// box holding the rendered text of a read-only slash command (`/usage`).
///
/// Reports like these are *status*, not conversation. Pushing them into the
/// scrollback interleaves them with the model's output, where they scroll away
/// and stay there forever; a panel keeps the report in one place, lets it
/// scroll on its own, and disappears on Esc without leaving a trace in the log.
#[derive(Debug)]
pub struct ReportPanel {
    /// Shown in the border title, before the ` · Esc closes ` hint; the
    /// `[■]` close box sits left of it, on the frame's top-left corner.
    title: String,
    /// The raw report text, kept so a refreshing panel can tell what it was
    /// showing before the refresh.
    text: String,
    /// The report text, parsed once into styled lines.
    log: OutputLog,
    view: OutputView,
}

impl ReportPanel {
    /// Builds a panel from a rendered, possibly ANSI-colored report.
    #[must_use]
    pub fn new(title: impl Into<String>, report: &str) -> Self {
        let mut log = OutputLog::new();
        log.push_ansi(report);
        Self {
            title: title.into(),
            text: report.to_string(),
            log,
            // Reports read top-down, so start at the top instead of following
            // the tail the way a streaming log does.
            view: OutputView::Scrolled {
                top: 0,
                jump_hint_rect: None,
            },
        }
    }

    /// The panel's title, as given to [`ReportPanel::new`].
    #[must_use]
    pub fn title(&self) -> &str {
        &self.title
    }

    /// Replaces the report text, keeping the scroll position where the new
    /// text allows. For panels that refresh while open (`/jobs`).
    pub fn set_text(&mut self, report: &str) {
        let mut log = OutputLog::new();
        log.push_ansi(report);
        self.log = log;
        self.text = report.to_string();
    }

    /// Appends one plain line of text to the report, for panels that stream
    /// while open (a `!`/`!!` shell escape's live output). The panel keeps
    /// its scroll position: `draw` follows the tail when the view is at the
    /// bottom and stays pinned when the user has scrolled up.
    pub fn push_line(&mut self, text: &str) {
        self.log.push_plain(text);
        self.text.push_str(text);
        self.text.push('\n');
    }

    /// Makes the panel follow its tail, for streaming panels that should show
    /// new output as it arrives rather than the report's top.
    pub fn follow_tail(&mut self) {
        self.view.follow_bottom();
    }

    /// Appends one fully-styled line to the report (e.g. the closing outcome
    /// line of a `!`/`!!` escape).
    pub fn push_spans(&mut self, spans: Vec<Span<'static>>) {
        self.log.push_spans(spans);
    }

    /// The raw report text currently shown.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Scrolls the report by `delta` rows (negative scrolls up).
    pub fn scroll(&mut self, delta: isize) {
        self.view.scroll_by(delta);
    }
}

/// Rows the report panel occupies, borders included: as tall as its content
/// needs, but never more than half the frame — the conversation above it stays
/// readable, which is the whole reason for not dumping the report into it.
fn report_rows(content_rows: usize, output_height: u16) -> u16 {
    let content = u16::try_from(content_rows).unwrap_or(u16::MAX);
    content
        .saturating_add(2)
        .min((output_height / 2).max(3))
        .min(output_height)
}

/// Draws the report panel flush against the top of the input, over the output
/// pane — the same anchoring as [`draw_popup`], for the same reason.
///
/// `input_text` must be the prompt text passed to the draw call (`None` when
/// that frame had no resting prompt), so the anchor matches the input's height.
pub fn draw_report(
    frame: &mut Frame,
    input_text: Option<&str>,
    panel: &mut ReportPanel,
    roster_rows: u16,
) {
    use ratatui::widgets::{Block, Borders, Clear};

    let area = frame.area();
    let tw = input_text_width(area.width);
    let g = frame_geom(
        area,
        input_text.is_some(),
        input_text.map_or(1, |t| input_height(t, tw)),
        0,
        roster_rows,
        STATUS_ROWS,
    );
    if g.output.height < 3 {
        return;
    }
    let rows = report_rows(panel.log.total_rows(g.output.width), g.output.height);
    let rect = Rect::new(
        g.output.x,
        g.input.y.saturating_sub(rows).max(g.output.y),
        g.output.width,
        rows,
    );
    if crate::uiremote::recording_enabled() {
        crate::uiremote::region("report", rect, &[]);
    }
    frame.render_widget(Clear, rect);
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::Indexed(238)))
        .title(Span::styled(
            // Leading room for the `[■]` close box drawn over the corner below.
            format!("    {} · Esc closes ", panel.title),
            Style::default()
                .fg(theme_accent())
                .add_modifier(Modifier::BOLD),
        ));
    let inner = block.inner(rect);
    frame.render_widget(block, rect);
    render_output(frame, inner, &panel.log, &mut panel.view, None);
    // The Turbo Vision close box: `[■]` in the top-left corner of the frame,
    // over the border, where a click dismisses the panel the way Esc does.
    let close = Rect::new(rect.x + 1, rect.y, 3, 1);
    if close.right() < rect.right() {
        let buf = frame.buffer_mut();
        for (x, ch) in (close.left()..close.right()).zip(REPORT_CLOSE_BOX) {
            let cell = &mut buf[(x, close.y)];
            cell.set_symbol(ch);
            cell.set_style(
                Style::default()
                    .fg(theme_accent())
                    .add_modifier(Modifier::BOLD),
            );
        }
        set_report_close_rect(Some(close));
    } else {
        set_report_close_rect(None);
    }
}

/// The glyphs of the report panel's close box, one per cell.
const REPORT_CLOSE_BOX: [&str; 3] = ["[", "■", "]"];

/// Screen rect the report panel's close box last occupied. It is never
/// cleared when the panel goes away, because the only callers check that a
/// panel is open first: a click on the box's old cells with no panel drawn
/// there is just a click on the log.
static REPORT_CLOSE_RECT: std::sync::Mutex<Option<Rect>> = std::sync::Mutex::new(None);

fn set_report_close_rect(rect: Option<Rect>) {
    if let Ok(mut slot) = REPORT_CLOSE_RECT.lock() {
        *slot = rect;
    }
}

/// Whether a click at (`column`, `row`) landed on the report panel's close
/// box. Meaningful only while a [`ReportPanel`] is open: the rect is the one
/// from the last frame that drew a panel.
#[must_use]
pub fn report_close_click(column: u16, row: u16) -> bool {
    REPORT_CLOSE_RECT
        .lock()
        .ok()
        .and_then(|r| *r)
        .is_some_and(|r| r.contains(ratatui::layout::Position::new(column, row)))
}

/// Draws the `@` suggestion popup over the output pane.
///
/// Clears the region first so the scrollback underneath does not bleed
/// through; the selected row is highlighted in the theme green.
/// Trims `text` to `budget` display columns, dropping characters from the
/// *left* and marking the cut with `…`.
///
/// Completion rows are paths, so the informative end is the basename. Clipping
/// on the right (ratatui's default) hides exactly the part the user is reading
/// — see issue #42.
fn elide_left(text: &str, budget: usize) -> String {
    use unicode_width::UnicodeWidthStr;
    if text.width() <= budget {
        return text.to_string();
    }
    if budget <= 1 {
        return "…".repeat(budget);
    }
    // Take characters from the end until the ellipsis plus the tail fills the
    // budget; a wide character that would overflow simply stops the loop.
    let mut tail = String::new();
    for c in text.chars().rev() {
        let mut next = String::from(c);
        next.push_str(&tail);
        if next.width() + 1 > budget {
            break;
        }
        tail = next;
    }
    format!("…{tail}")
}

fn render_popup(frame: &mut Frame, area: Rect, popup: &crate::complete::Popup) {
    use ratatui::widgets::{Clear, List, ListItem, ListState, StatefulWidget};
    if area.height == 0 || popup.rows().is_empty() {
        return;
    }
    if crate::uiremote::recording_enabled() {
        crate::uiremote::region(
            "popup",
            area,
            &[
                (
                    "rows",
                    crate::tools::mcp::Json::Num(f64::from(
                        u32::try_from(popup.rows().len()).unwrap_or(u32::MAX),
                    )),
                ),
                (
                    "selected",
                    crate::tools::mcp::Json::Num(f64::from(
                        u32::try_from(popup.selected()).unwrap_or(u32::MAX),
                    )),
                ),
            ],
        );
    }
    frame.render_widget(Clear, area);
    let items: Vec<ListItem> = popup
        .rows()
        .iter()
        .map(|m| {
            let marker = match m.kind {
                crate::complete::Kind::Dir => "/",
                crate::complete::Kind::Resource => "@",
                crate::complete::Kind::File => " ",
            };
            // The highlight symbol ("> ") and the kind marker plus its space
            // each eat two columns of every row.
            let budget = usize::from(area.width).saturating_sub(4);
            ListItem::new(Span::raw(format!(
                "{marker} {}",
                elide_left(&m.text, budget)
            )))
        })
        .collect();
    let list = List::new(items)
        .highlight_style(Style::default().fg(theme_accent()))
        .highlight_symbol("> ");
    let mut state = ListState::default();
    state.select(Some(popup.selected()));
    StatefulWidget::render(list, area, frame.buffer_mut(), &mut state);
}

/// Draws the `@` popup over the frame just rendered by [`draw`] or
/// [`draw_btw_split`], recomputing the same layout those use so the popup lands
/// directly above the input line.
///
/// `input_text` must be the same prompt text passed to the draw call, so the
/// input's height (and therefore the popup's anchor) matches.
pub fn draw_popup(
    frame: &mut Frame,
    input_text: &str,
    popup: &crate::complete::Popup,
    roster_rows: u16,
) {
    let tw = input_text_width(frame.area().width);
    let g = frame_geom(
        frame.area(),
        true,
        input_height(input_text, tw),
        0,
        roster_rows,
        STATUS_ROWS,
    );
    let rows = u16::try_from(popup.rows().len()).unwrap_or(u16::MAX);
    render_popup(frame, popup_rect(g.output, g.input, rows), popup);
}

/// Splits a slash-menu row into its command column width and the description
/// budget left over, given the total `width` a row has to work with.
///
/// The command column is sized to the widest label actually on screen (so the
/// descriptions line up as one block) but never takes more than half the row —
/// one long `argument_hint` must not squeeze every description out of view.
#[must_use]
fn slash_columns(labels: &[String], width: usize) -> (usize, usize) {
    use unicode_width::UnicodeWidthStr;
    let widest = labels.iter().map(|l| l.width()).max().unwrap_or(0);
    let cmd = widest.min(width / 2);
    // Two spaces separate the columns.
    (cmd, width.saturating_sub(cmd + 2))
}

/// Draws the `/` command menu: the command (with its argument hint) on the
/// left, its one-line description dimmed on the right, and the source tag for
/// skills and templates after that.
fn render_slash_menu(frame: &mut Frame, area: Rect, menu: &crate::slashmenu::SlashMenu) {
    use ratatui::widgets::{Clear, List, ListItem, ListState, StatefulWidget};
    let rows = menu.rows();
    if area.height == 0 || rows.is_empty() {
        return;
    }
    if crate::uiremote::recording_enabled() {
        crate::uiremote::region(
            "slashmenu",
            area,
            &[
                (
                    "rows",
                    crate::tools::mcp::Json::Num(f64::from(
                        u32::try_from(rows.len()).unwrap_or(u32::MAX),
                    )),
                ),
                (
                    "selected",
                    crate::tools::mcp::Json::Num(f64::from(
                        u32::try_from(menu.selected()).unwrap_or(u32::MAX),
                    )),
                ),
            ],
        );
    }
    frame.render_widget(Clear, area);
    let labels: Vec<String> = rows.iter().map(|e| e.label()).collect();
    // The highlight symbol ("> ") eats two columns of every row.
    let (cmd_w, desc_w) = slash_columns(&labels, usize::from(area.width).saturating_sub(2));
    let items: Vec<ListItem> = rows
        .iter()
        .zip(&labels)
        .map(|(e, label)| {
            let tag = e.source.tag();
            let desc = if tag.is_empty() {
                e.desc.clone()
            } else {
                format!("{} · {tag}", e.desc)
            };
            // Yellow marks a plugin-contributed command. The `wasm` tag says
            // the same thing, but it sits at the end of the line and is the
            // first thing elided on a narrow terminal — the colour survives.
            let name_color = if e.source.is_plugin() {
                Color::Yellow
            } else {
                theme_accent()
            };
            ListItem::new(Line::from(vec![
                Span::styled(
                    format!("{:<cmd_w$}", elide_right(label, cmd_w)),
                    Style::default().fg(name_color),
                ),
                Span::raw("  "),
                Span::styled(
                    elide_right(&desc, desc_w),
                    Style::default().fg(Color::Indexed(245)),
                ),
            ]))
        })
        .collect();
    let list = List::new(items)
        .highlight_style(Style::default().add_modifier(Modifier::REVERSED))
        .highlight_symbol("> ");
    let mut state = ListState::default();
    state.select(Some(menu.selected()));
    StatefulWidget::render(list, area, frame.buffer_mut(), &mut state);
}

/// Trims `text` to `budget` display columns from the *right*, marking the cut
/// with `…`. Mirror of [`elide_left`], for text whose informative end is the
/// start (command names, prose descriptions).
fn elide_right(text: &str, budget: usize) -> String {
    use unicode_width::UnicodeWidthStr;
    if text.width() <= budget {
        return text.to_string();
    }
    if budget <= 1 {
        return "…".repeat(budget);
    }
    let mut head = String::new();
    for c in text.chars() {
        if head.width() + char_width(c) + 1 > budget {
            break;
        }
        head.push(c);
    }
    format!("{head}…")
}

/// Draws the `/` menu over the frame just rendered, anchored above the input
/// exactly like [`draw_popup`].
pub fn draw_slash_menu(
    frame: &mut Frame,
    input_text: &str,
    menu: &crate::slashmenu::SlashMenu,
    roster_rows: u16,
) {
    let tw = input_text_width(frame.area().width);
    let g = frame_geom(
        frame.area(),
        true,
        input_height(input_text, tw),
        0,
        roster_rows,
        STATUS_ROWS,
    );
    let rows = u16::try_from(menu.rows().len()).unwrap_or(u16::MAX);
    render_slash_menu(frame, popup_rect(g.output, g.input, rows), menu);
}

/// Display width of the prompt glyph (`🪵> `), the left indent shared by every
/// input row.
fn prompt_width() -> u16 {
    u16::try_from(UnicodeWidthStr::width(crate::status::prompt_text())).unwrap_or(0)
}

/// Columns available for the wrapped input text at the given frame width.
fn input_text_width(frame_width: u16) -> u16 {
    frame_width.saturating_sub(prompt_width()).max(1)
}

/// Display width of a char, treating control chars as zero.
fn char_width(c: char) -> usize {
    unicode_width::UnicodeWidthChar::width(c).unwrap_or(0)
}

/// Start offsets (in chars) of each visual segment when wrapping `chars` at
/// `width` cells: a word wrap that breaks at the last space before an overflow,
/// or hard-breaks a token too long to fit. Always starts with `0`.
fn wrap_offsets(chars: &[char], width: usize) -> Vec<usize> {
    let width = width.max(1);
    let mut starts = vec![0usize];
    let mut seg_start = 0usize;
    let mut col = 0usize;
    let mut last_space: Option<usize> = None;
    let mut i = 0usize;
    while i < chars.len() {
        let w = char_width(chars[i]);
        if col + w > width && i > seg_start {
            let brk = match last_space {
                Some(s) if s + 1 > seg_start => s + 1,
                _ => i,
            };
            starts.push(brk);
            seg_start = brk;
            col = chars[seg_start..i].iter().copied().map(char_width).sum();
            last_space = (seg_start..i).rev().find(|&k| chars[k] == ' ');
            continue;
        }
        if chars[i] == ' ' {
            last_space = Some(i);
        }
        col += w;
        i += 1;
    }
    starts
}

/// Number of visual rows the prompt needs for `input` wrapped at `width` cells
/// — one per wrapped segment across all logical (newline-separated) lines.
#[must_use]
pub fn input_height(input: &str, width: u16) -> u16 {
    let width = width as usize;
    let rows: usize = input
        .split('\n')
        .map(|line| wrap_offsets(&line.chars().collect::<Vec<_>>(), width).len())
        .sum();
    u16::try_from(rows.max(1)).unwrap_or(u16::MAX)
}

/// Coalesces styled cells into spans, merging runs of the same style.
fn cells_to_spans(cells: &[(char, Style)]) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let mut run = String::new();
    let mut run_style: Option<Style> = None;
    for &(c, st) in cells {
        if run_style == Some(st) {
            run.push(c);
        } else {
            if let Some(s) = run_style {
                spans.push(Span::styled(std::mem::take(&mut run), s));
            }
            run.push(c);
            run_style = Some(st);
        }
    }
    if let (Some(s), false) = (run_style, run.is_empty()) {
        spans.push(Span::styled(run, s));
    }
    spans
}

/// Word-wraps `input` into styled visual rows and locates the cursor's visual
/// `(row, col)` for the char index `cursor_char`. Line 0 keeps its
/// command/`!` highlighting; continuation lines render plain.
///
/// `sel` is the selected char range (half-open, in char indices over the whole
/// input), painted as reversed video on top of whatever styling a cell already
/// had — the same treatment [`highlight_selection`] gives the output pane, so
/// selections read identically wherever they are made.
fn wrap_input(
    input: &str,
    width: u16,
    cursor_char: usize,
    sel: Option<(usize, usize)>,
) -> (Vec<Line<'static>>, u16, u16) {
    let width = (width as usize).max(1);
    let mut lines: Vec<Line<'static>> = Vec::new();
    let (mut cur_row, mut cur_col) = (0u16, 0u16);
    let mut base = 0usize; // input char index at the start of the logical line
    for (li, logical) in input.split('\n').enumerate() {
        let mut styled: Vec<(char, Style)> = if li == 0 {
            input_spans(logical)
                .into_iter()
                .flat_map(|s| {
                    let st = s.style;
                    s.content.chars().map(move |c| (c, st)).collect::<Vec<_>>()
                })
                .collect()
        } else {
            logical.chars().map(|c| (c, Style::default())).collect()
        };
        if let Some((lo, hi)) = sel {
            for (k, (_, st)) in styled.iter_mut().enumerate() {
                if (lo..hi).contains(&(base + k)) {
                    *st = st.add_modifier(Modifier::REVERSED);
                }
            }
        }
        let chars: Vec<char> = styled.iter().map(|&(c, _)| c).collect();
        let offsets = wrap_offsets(&chars, width);
        let len = chars.len();
        for (si, &start) in offsets.iter().enumerate() {
            let end = offsets.get(si + 1).copied().unwrap_or(len);
            let is_last = si + 1 == offsets.len();
            // The cursor sits in this segment when its index falls within
            // [start, end) — or exactly at `end` on the final segment (line end).
            if cursor_char >= base + start
                && (cursor_char < base + end || (is_last && cursor_char <= base + end))
            {
                cur_row = u16::try_from(lines.len()).unwrap_or(u16::MAX);
                let off = cursor_char - (base + start);
                let w: usize = chars[start..start + off]
                    .iter()
                    .copied()
                    .map(char_width)
                    .sum();
                cur_col = u16::try_from(w).unwrap_or(u16::MAX);
            }
            lines.push(Line::from(cells_to_spans(&styled[start..end])));
        }
        base += len + 1; // +1 for the consumed newline
    }
    (lines, cur_row, cur_col)
}

/// The prompt's text plus where the cursor and any selection sit inside it.
///
/// Bundled rather than passed as three parallel arguments so a caller cannot
/// hand [`draw`] a cursor or a selection belonging to different text than the
/// one it renders.
#[derive(Debug, Clone, Copy)]
pub struct InputState<'a> {
    /// The prompt text being edited.
    pub text: &'a str,
    /// Cursor position as a char index into `text`.
    pub cursor: usize,
    /// Selected char range (half-open), when one is active.
    pub sel: Option<(usize, usize)>,
    /// Ghost text shown dim after the cursor: the prompt suggestion, when
    /// one is offered and the buffer is empty. Never drawn over typed text.
    pub ghost: Option<&'a str>,
}

impl<'a> InputState<'a> {
    /// A plain cursor-only state, for callers with nothing selected.
    #[must_use]
    pub fn new(text: &'a str, cursor: usize) -> Self {
        Self {
            text,
            cursor,
            sel: None,
            ghost: None,
        }
    }
}

/// Screen rect the prompt text last occupied — everything right of the prompt
/// glyph, which is the region [`input_hit`] maps clicks over.
///
/// Recorded at render time rather than recomputed, because the input's position
/// depends on the task strip's height, which the mouse handler does not
/// otherwise know. `None` until a prompt has been drawn (and while the agent is
/// busy with the prompt hidden), which is exactly when a click cannot land in
/// it anyway.
static INPUT_TEXT_RECT: std::sync::Mutex<Option<Rect>> = std::sync::Mutex::new(None);

/// The footer's jobs segment (`⧗ N jobs`) from the last drawn frame, for
/// mouse hit-testing; `None` when no jobs were running on that frame.
static JOBS_RECT: std::sync::Mutex<Option<Rect>> = std::sync::Mutex::new(None);

/// The footer's ctx gauge (`ctx N%`) from the last drawn frame, for mouse
/// hit-testing; `None` when the row it was drawn on held no gauge.
static CTX_RECT: std::sync::Mutex<Option<Rect>> = std::sync::Mutex::new(None);

/// The footer's task counter (`✓ Tasks: N/M`) from the last drawn frame, for
/// mouse hit-testing; `None` when the task list was empty on that frame.
static TASKS_RECT: std::sync::Mutex<Option<Rect>> = std::sync::Mutex::new(None);

/// Whether a click at (`column`, `row`) landed on the footer's task counter.
#[must_use]
pub fn tasks_click(column: u16, row: u16) -> bool {
    TASKS_RECT
        .lock()
        .ok()
        .and_then(|r| *r)
        .is_some_and(|r| r.contains(ratatui::layout::Position::new(column, row)))
}

/// Screen rect the footer's throughput segment last occupied, so a click on
/// the chart glyph can be mapped to it.
static TOKS_RECT: std::sync::Mutex<Option<Rect>> = std::sync::Mutex::new(None);

/// Screen rect the footer's repro shutter last occupied, so a click on the
/// camera can be mapped to it.
static CAMERA_RECT: std::sync::Mutex<Option<Rect>> = std::sync::Mutex::new(None);

/// Screen rect the footer's think segment last occupied, so a click on the
/// brain can be mapped to it.
static THINK_RECT: std::sync::Mutex<Option<Rect>> = std::sync::Mutex::new(None);

/// Whether a click at (`column`, `row`) landed on the footer's jobs segment.
#[must_use]
pub fn jobs_click(column: u16, row: u16) -> bool {
    JOBS_RECT
        .lock()
        .ok()
        .and_then(|r| *r)
        .is_some_and(|r| r.contains(ratatui::layout::Position::new(column, row)))
}

/// Whether a click at (`column`, `row`) landed on the footer's chart glyph
/// (the throughput segment).
#[must_use]
pub fn toks_click(column: u16, row: u16) -> bool {
    TOKS_RECT
        .lock()
        .ok()
        .and_then(|r| *r)
        .is_some_and(|r| r.contains(ratatui::layout::Position::new(column, row)))
}

/// Whether a click at (`column`, `row`) landed on the footer's repro shutter
/// (the camera glyph in the dir prefix).
#[must_use]
pub fn camera_click(column: u16, row: u16) -> bool {
    CAMERA_RECT
        .lock()
        .ok()
        .and_then(|r| *r)
        .is_some_and(|r| r.contains(ratatui::layout::Position::new(column, row)))
}

/// Whether a click at (`column`, `row`) landed on the footer's brain (the
/// think segment).
#[must_use]
pub fn think_click(column: u16, row: u16) -> bool {
    THINK_RECT
        .lock()
        .ok()
        .and_then(|r| *r)
        .is_some_and(|r| r.contains(ratatui::layout::Position::new(column, row)))
}

/// Screen rect the footer's memory pass marks last occupied, so a click on
/// a `✍️` can open the memory panel.
static MEMORY_RECT: std::sync::Mutex<Option<Rect>> = std::sync::Mutex::new(None);

/// Whether a click at (`column`, `row`) landed on the footer's memory pass
/// segment (its `✍️` marks).
#[must_use]
pub fn memory_click(column: u16, row: u16) -> bool {
    MEMORY_RECT
        .lock()
        .ok()
        .and_then(|r| *r)
        .is_some_and(|r| r.contains(ratatui::layout::Position::new(column, row)))
}

/// Whether a click at (`column`, `row`) landed on the footer's ctx gauge.
#[must_use]
pub fn ctx_click(column: u16, row: u16) -> bool {
    CTX_RECT
        .lock()
        .ok()
        .and_then(|r| *r)
        .is_some_and(|r| r.contains(ratatui::layout::Position::new(column, row)))
}

/// The cells of row `y` of `area`, as the segment scanners read them.
fn status_row_cells(buf: &ratatui::buffer::Buffer, area: Rect, y: u16) -> Vec<&str> {
    (area.left()..area.right())
        .map(|x| buf.cell((x, y)).map_or("", |c| c.symbol()))
        .collect()
}

/// Widens `anchor` to the whole ` | `-separated run of cells it sits in,
/// returning the inclusive `(start, end)` indices. Shared by the jobs and ctx
/// hit boxes: scanning the drawn buffer rather than the source text means each
/// box follows whatever elision and styling the bar applied.
fn segment_bounds(cells: &[&str], anchor: usize) -> (usize, usize) {
    let is_sep = |i: usize| {
        i + 2 < cells.len() && cells[i] == " " && cells[i + 1] == "|" && cells[i + 2] == " "
    };
    let mut start = anchor;
    while start > 0 && !(start >= 3 && is_sep(start - 3)) {
        start -= 1;
    }
    let mut end = anchor;
    while end + 1 < cells.len() && !is_sep(end + 1) {
        end += 1;
    }
    (start, end)
}

/// Finds the task counter in the status rows just drawn into `buf` and records
/// its rect. The anchor is the literal `Tasks:` so a path or branch name that
/// merely contains `tasks` cannot claim the hit box; the segment bounds are the
/// ` | ` separators around it, as for the jobs segment. Called after every
/// status render, so a frame drawn with an empty list forgets the rect.
pub fn record_tasks_rect(buf: &ratatui::buffer::Buffer, area: Rect) {
    const ANCHOR: [&str; 6] = ["T", "a", "s", "k", "s", ":"];
    let mut found = None;
    for y in area.top()..area.bottom() {
        let cells = status_row_cells(buf, area, y);
        let Some(anchor) =
            (0..cells.len()).find(|&i| cells.get(i..i + ANCHOR.len()) == Some(&ANCHOR[..]))
        else {
            continue;
        };
        let (start, end) = segment_bounds(&cells, anchor);
        let x = area.left() + u16::try_from(start).unwrap_or(0);
        let w = u16::try_from(end - start + 1).unwrap_or(1);
        found = Some(Rect::new(x, y, w, 1));
        break;
    }
    if let Ok(mut g) = TASKS_RECT.lock() {
        *g = found;
    }
}

/// Finds the ctx gauge in the status rows just drawn into `buf` and records its
/// rect. The anchor is the literal `ctx ` followed by digits and `%`, rather
/// than a bare `ctx`, so a working directory or branch name containing those
/// three letters cannot claim the hit box. Called after every status render, so
/// a frame drawn without a gauge forgets the rect.
pub fn record_ctx_rect(buf: &ratatui::buffer::Buffer, area: Rect) {
    let mut found = None;
    for y in area.top()..area.bottom() {
        let cells = status_row_cells(buf, area, y);
        // The gauge reads `ctx ` then at least one digit then `%`; scan for the
        // first index where the whole shape matches.
        let anchor = (0..cells.len()).find(|&i| {
            if cells.get(i..i + 4) != Some(&["c", "t", "x", " "][..]) {
                return false;
            }
            let mut j = i + 4;
            while cells
                .get(j)
                .is_some_and(|c| c.chars().all(char::is_numeric) && !c.is_empty())
            {
                j += 1;
            }
            j > i + 4 && cells.get(j) == Some(&"%")
        });
        let Some(anchor) = anchor else { continue };
        let (start, end) = segment_bounds(&cells, anchor);
        let x = area.left() + u16::try_from(start).unwrap_or(0);
        let w = u16::try_from(end - start + 1).unwrap_or(1);
        found = Some(Rect::new(x, y, w, 1));
        break;
    }
    if let Ok(mut g) = CTX_RECT.lock() {
        *g = found;
    }
}

/// Finds the jobs segment in the status rows just drawn into `buf` and records
/// its rect. The segment is the run of cells between the ` | ` separators
/// around [`crate::status::JOBS_MARK`]; scanning the buffer rather than the
/// source text means the hit box follows whatever elision and styling the bar
/// applied. Called after every status render so a frame without the mark
/// forgets the rect.
pub fn record_jobs_rect(buf: &ratatui::buffer::Buffer, area: Rect) {
    let mut found = None;
    for y in area.top()..area.bottom() {
        let cells = status_row_cells(buf, area, y);
        let Some(mark) = cells.iter().position(|c| *c == crate::status::JOBS_MARK) else {
            continue;
        };
        let (start, end) = segment_bounds(&cells, mark);
        let x = area.left() + u16::try_from(start).unwrap_or(0);
        let w = u16::try_from(end - start + 1).unwrap_or(1);
        found = Some(Rect::new(x, y, w, 1));
        break;
    }
    if let Ok(mut g) = JOBS_RECT.lock() {
        *g = found;
    }
}

/// Finds the throughput segment in the status rows just drawn into `buf` and
/// records its rect, exactly as [`record_jobs_rect`] does for the jobs segment:
/// the anchor is [`crate::status::TOKS_MARK`] and the box is the run between
/// the ` | ` separators around it. Called after every status render so a frame
/// drawn without the glyph forgets the rect.
pub fn record_toks_rect(buf: &ratatui::buffer::Buffer, area: Rect) {
    let mut found = None;
    for y in area.top()..area.bottom() {
        let cells = status_row_cells(buf, area, y);
        let Some(mark) = cells.iter().position(|c| *c == crate::status::TOKS_MARK) else {
            continue;
        };
        let (start, end) = segment_bounds(&cells, mark);
        let x = area.left() + u16::try_from(start).unwrap_or(0);
        let w = u16::try_from(end - start + 1).unwrap_or(1);
        found = Some(Rect::new(x, y, w, 1));
        break;
    }
    if let Ok(mut g) = TOKS_RECT.lock() {
        *g = found;
    }
}

/// Finds the memory pass segment in the status rows just drawn into `buf`
/// and records its rect, exactly as [`record_toks_rect`] does for the chart
/// glyph: the anchor is [`crate::status::MEMORY_MARK`] and the box is the run
/// between the ` | ` separators around it, so every mark of a `✍️✍️` is in
/// it. Called after every status render so a frame without the mark forgets
/// the rect.
pub fn record_memory_rect(buf: &ratatui::buffer::Buffer, area: Rect) {
    let mut found = None;
    for y in area.top()..area.bottom() {
        let cells = status_row_cells(buf, area, y);
        let Some(mark) = cells.iter().position(|c| *c == crate::status::MEMORY_MARK) else {
            continue;
        };
        let (start, end) = segment_bounds(&cells, mark);
        let x = area.left() + u16::try_from(start).unwrap_or(0);
        let w = u16::try_from(end - start + 1).unwrap_or(1);
        found = Some(Rect::new(x, y, w, 1));
        break;
    }
    if let Ok(mut g) = MEMORY_RECT.lock() {
        *g = found;
    }
}

/// Finds the repro shutter in the status rows just drawn into `buf` and
/// records its rect, exactly as [`record_toks_rect`] does for the chart glyph:
/// the anchor is [`crate::status::CAMERA_MARK`] and the box is the run between
/// the ` | ` separators around it. Called after every status render so a frame
/// drawn without the glyph forgets the rect.
pub fn record_camera_rect(buf: &ratatui::buffer::Buffer, area: Rect) {
    let mut found = None;
    for y in area.top()..area.bottom() {
        let cells = status_row_cells(buf, area, y);
        let Some(mark) = cells.iter().position(|c| *c == crate::status::CAMERA_MARK) else {
            continue;
        };
        let (start, end) = segment_bounds(&cells, mark);
        let x = area.left() + u16::try_from(start).unwrap_or(0);
        let w = u16::try_from(end - start + 1).unwrap_or(1);
        found = Some(Rect::new(x, y, w, 1));
        break;
    }
    if let Ok(mut g) = CAMERA_RECT.lock() {
        *g = found;
    }
}

/// Finds the think segment in the status rows just drawn into `buf` and
/// records its rect, exactly as [`record_camera_rect`] does for the shutter:
/// the anchor is [`crate::status::THINK_MARK`] and the box is the run between
/// the ` | ` separators around it, so the hit box follows whatever elision and
/// styling the bar applied — which is the point, since the segments left of the
/// brain (the path, the branch, the git stat) change width from frame to frame
/// and a column computed from the source text would drift. Called after every
/// status render so a frame drawn without the brain forgets the rect.
///
/// The box is the whole `🧠 med` segment, not the two columns of the glyph, for
/// the reason every other footer control is segment-wide: the level beside the
/// brain is the same control's label, and a two-column target in a status bar
/// is a target users miss.
pub fn record_think_rect(buf: &ratatui::buffer::Buffer, area: Rect) {
    let mut found = None;
    for y in area.top()..area.bottom() {
        let cells = status_row_cells(buf, area, y);
        let Some(mark) = cells.iter().position(|c| *c == crate::status::THINK_MARK) else {
            continue;
        };
        let (start, end) = segment_bounds(&cells, mark);
        let x = area.left() + u16::try_from(start).unwrap_or(0);
        let w = u16::try_from(end - start + 1).unwrap_or(1);
        found = Some(Rect::new(x, y, w, 1));
        break;
    }
    if let Ok(mut g) = THINK_RECT.lock() {
        *g = found;
    }
}

/// The prompt text rect from the last drawn frame, for mouse hit-testing.
#[must_use]
pub fn last_input_rect() -> Option<Rect> {
    INPUT_TEXT_RECT.lock().ok().and_then(|r| *r)
}

/// Records (or, with `None`, forgets) the prompt's text rect. Forgetting it is
/// what keeps a click from steering an invisible cursor on a frame drawn
/// without a prompt.
fn set_input_rect(rect: Option<Rect>) {
    if let Ok(mut slot) = INPUT_TEXT_RECT.lock() {
        *slot = rect;
    }
}

/// Screen rect the sub-agent roster last occupied (separator row included), so
/// a click can be mapped to a roster row. `None` while no roster is drawn.
static ROSTER_RECT: std::sync::Mutex<Option<Rect>> = std::sync::Mutex::new(None);

/// The roster rect from the last drawn frame, for mouse hit-testing.
#[must_use]
pub fn last_roster_rect() -> Option<Rect> {
    ROSTER_RECT.lock().ok().and_then(|r| *r)
}

/// Records (or, with `None`, forgets) where the roster was drawn.
fn set_roster_rect(rect: Option<Rect>) {
    if let Ok(mut slot) = ROSTER_RECT.lock() {
        *slot = rect;
    }
}

/// The run behind each roster row of the last drawn frame, in row order
/// (`None` for the `main` row). Rows are a filtered view of
/// [`SubPane::runs`] — a finished row expires out of the roster after
/// [`ROSTER_LINGER_MS`] — so a click cannot infer its run from the row's
/// position, and re-deriving the filter at click time could disagree with the
/// frame the user actually clicked on (a row may expire in between). Recording
/// what was drawn removes the race.
static ROSTER_ROWS: std::sync::Mutex<Vec<Option<usize>>> = std::sync::Mutex::new(Vec::new());

/// Records the row→run mapping of the frame just drawn.
fn set_roster_rows(rows: &[RosterRow]) {
    if let Ok(mut slot) = ROSTER_ROWS.lock() {
        slot.clear();
        slot.extend(rows.iter().map(|r| r.run));
    }
}

/// Maps a click to the run whose roster row it landed on: `Some(None)` for the
/// `main` row, `Some(Some(i))` for `runs[i]`, and `None` when the click missed
/// the roster entirely. Resolved against the last drawn frame, so it agrees
/// with what the user was looking at.
#[must_use]
pub fn roster_click(column: u16, row: u16) -> Option<Option<usize>> {
    let rect = last_roster_rect()?;
    let rows = ROSTER_ROWS.lock().ok()?;
    let i = roster_row_at(rect, rows.len(), column, row)?;
    rows.get(i).copied()
}

/// Maps a screen cell to a roster row index (`0` is `main`) given the rect the
/// roster was drawn in. The rect's first row is the blank separator, so it maps
/// to nothing; `rows` is how many rows were drawn, so the blank space below a
/// short roster maps to nothing either.
#[must_use]
pub fn roster_row_at(rect: Rect, rows: usize, column: u16, row: u16) -> Option<usize> {
    if !rect.contains(Position::new(column, row)) {
        return None;
    }
    let i = usize::from(row.checked_sub(rect.y)?.checked_sub(1)?);
    (i < rows).then_some(i)
}

/// Maps a screen cell to a char index into `input`, using the same word wrap
/// [`wrap_input`] draws with.
///
/// Returns `None` only when the *row* misses the prompt entirely — the column
/// is clamped into `area`, so a click on the prompt glyph left of the text
/// lands at the start of its row and one past the end of a row lands at that
/// row's end. Dragging off either edge therefore selects to the boundary
/// instead of doing nothing.
#[must_use]
pub fn input_hit(area: Rect, input: &str, col: u16, row: u16) -> Option<usize> {
    if area.width == 0 || area.height == 0 || row < area.y || row >= area.bottom() {
        return None;
    }
    let width = usize::from(area.width).max(1);
    let target = usize::from(row - area.y);
    let want_col = usize::from(col.clamp(area.x, area.right().saturating_sub(1)) - area.x);
    let mut visual = 0usize;
    let mut base = 0usize;
    let mut last_end = 0usize;
    for logical in input.split('\n') {
        let chars: Vec<char> = logical.chars().collect();
        let offsets = wrap_offsets(&chars, width);
        for (si, &start) in offsets.iter().enumerate() {
            let end = offsets.get(si + 1).copied().unwrap_or(chars.len());
            if visual == target {
                // Walk the row's cells until the click column is covered; a
                // wide char claims the columns it spans.
                let mut w = 0usize;
                for (k, c) in chars[start..end].iter().enumerate() {
                    let cw = char_width(*c).max(1);
                    if want_col < w + cw {
                        return Some(base + start + k);
                    }
                    w += cw;
                }
                return Some(base + end);
            }
            visual += 1;
            last_end = base + end;
        }
        base += chars.len() + 1; // +1 for the consumed newline
    }
    // Below the last drawn row: clamp to the end of the text.
    Some(last_end)
}

/// Draws the prompt glyph and the word-wrapped input text into `input_area`,
/// placing the terminal cursor for `state.cursor` and reversing `state.sel`.
///
/// The text is indented under the prompt and wraps to the next row instead of
/// scrolling horizontally.
fn render_input(frame: &mut Frame, input_area: Rect, state: InputState<'_>) {
    let input = state.text;
    // The input region carries its text, so a harness can assert on what is
    // typed without decoding the ANSI snapshot. It is registered here rather
    // than in `frame_rows` because only this function sees the text; while the
    // agent is busy no prompt is drawn and no `input` region appears.
    if crate::uiremote::recording_enabled() {
        crate::uiremote::region(
            "input",
            input_area,
            &[("text", crate::tools::mcp::Json::Str(input.to_string()))],
        );
    }
    let prompt_span = Span::styled(
        crate::status::prompt_text(),
        Style::default().fg(Color::Cyan),
    );
    let pw = prompt_width();
    frame.render_widget(
        Paragraph::new(Line::from(vec![prompt_span])),
        Rect {
            height: 1,
            ..input_area
        },
    );

    let text_area = Rect {
        x: input_area.x + pw,
        y: input_area.y,
        width: input_area.width.saturating_sub(pw),
        height: input_area.height,
    };
    set_input_rect(Some(text_area));
    let (lines, cur_row, cur_col) = wrap_input(input, text_area.width, state.cursor, state.sel);
    // The ghost is drawn only over an empty buffer, and the check lives here
    // rather than at the call site on purpose: this is the last point before
    // the pixels, so no earlier mistake can paint a suggestion over something
    // the user typed.
    let lines = match state.ghost {
        Some(ghost) if input.is_empty() && !ghost.is_empty() => {
            vec![Line::from(Span::styled(
                ghost.to_owned(),
                Style::default()
                    .fg(Color::Indexed(245))
                    .add_modifier(Modifier::DIM),
            ))]
        }
        _ => lines,
    };
    frame.render_widget(Paragraph::new(lines), text_area);

    let caret = Position::new(
        (text_area.x + cur_col).min(input_area.right().saturating_sub(1)),
        input_area.y + cur_row.min(input_area.height.saturating_sub(1)),
    );
    // A post-pass over the text just drawn, and the ordering is not a style
    // preference: `render` reads the cell to get the glyph's colour, so it can
    // re-ink it instead of erasing it under the block, and the glyph's width,
    // so a double-width CJK character gets both of its cells. Block shape,
    // automatic ink and no blink are the crate's defaults and exactly what
    // plank wants — a colour meant to be read at a glance should not make you
    // wait for it.
    let report = nano_cursor::Cursor::new(crate::cursor::state().color()).render(
        text_area,
        frame.buffer_mut(),
        caret,
        Instant::now(),
    );
    // No `set_cursor_position`, so ratatui emits `Hide` and plank's own block
    // is the only cursor on screen. The hidden one still has to be *moved*
    // there, which `crate::cursor::place` does once the frame is flushed.
    crate::cursor::set_caret(Some(report.position));
    // ratatui 0.29 keeps `Frame::cursor_position` private with no getter, so
    // the snapshot's cursor field is recorded here, at the one site that
    // decides the caret, rather than read back off the frame.
    if crate::uiremote::recording_enabled() {
        crate::uiremote::set_cursor(report.position.x, report.position.y);
    }
}

/// Renders a git-style diff card for a changed file into the output log: a
/// bold `Update(path)` / `Create(path)` header, an added/removed summary, then
/// `@@` hunks with red-background removals and green-background additions.
pub fn render_diff_card(log: &mut OutputLog, p: &crate::tools::diff::EditPreview) {
    use crate::tools::diff::{DiffRow, gutter, human_size, plural};
    let verb = if p.created { "Create" } else { "Update" };
    let mut head = vec![
        Span::styled("● ", Style::default().fg(theme_accent())),
        Span::styled(
            format!("{verb}({})", p.path),
            Style::default().add_modifier(Modifier::BOLD),
        ),
    ];
    if let Some(bytes) = p.bytes {
        head.push(Span::styled(
            format!(" · {}", human_size(bytes)),
            Style::default().fg(Color::Indexed(240)),
        ));
    }
    log.push_spans(head);

    let dim = Style::default().fg(Color::Indexed(240));
    log.push_spans(vec![Span::styled(
        format!(
            "  └ Added {} {}, removed {} {}",
            p.added,
            plural(p.added),
            p.removed,
            plural(p.removed)
        ),
        dim,
    )]);

    let del = Style::default()
        .bg(Color::Indexed(52))
        .fg(Color::Indexed(224));
    let add = Style::default()
        .bg(Color::Indexed(22))
        .fg(Color::Indexed(194));
    // Emphasis for the changed span of a word-diffed pair: brighter bg + bold so
    // the surrounding common text (base bg) recedes. Mirrors `EditPreview::to_ansi`.
    let del_emph = Style::default()
        .bg(Color::Indexed(88))
        .fg(Color::Indexed(231))
        .add_modifier(Modifier::BOLD);
    let add_emph = Style::default()
        .bg(Color::Indexed(28))
        .fg(Color::Indexed(231))
        .add_modifier(Modifier::BOLD);
    // Syntax colours for the code text of every row, computed once for the
    // whole card (see `highlight_diff_rows`); empty when the file's extension
    // names no grammar we have, which leaves the flat rendering below intact.
    let syntax = highlight_diff_rows(p).unwrap_or_default();
    let syntax_for = |i: usize| syntax.get(i).map_or(&[][..], Vec::as_slice);
    for (i, row) in p.rows.iter().enumerate() {
        match row {
            DiffRow::Hunk {
                old_start,
                old_len,
                new_start,
                new_len,
            } => log.push_spans(vec![Span::styled(
                format!("  @@ -{old_start},{old_len} +{new_start},{new_len} @@"),
                Style::default().fg(Color::Indexed(44)),
            )]),
            DiffRow::Context { text, .. } => log.push_spans(diff_line_spans(
                &format!("{}   ", gutter(row.gutter())),
                text,
                None,
                syntax_for(i),
                RowStyles {
                    prefix: dim,
                    base: Style::default(),
                    emph: Style::default(),
                    tone: Tone::Context,
                },
            )),
            DiffRow::Del { text, segments, .. } => log.push_spans(diff_line_spans(
                &format!("{} - ", gutter(row.gutter())),
                text,
                segments.as_deref(),
                syntax_for(i),
                RowStyles {
                    prefix: del,
                    base: del,
                    emph: del_emph,
                    tone: Tone::Del,
                },
            )),
            DiffRow::Add { text, segments, .. } => log.push_spans(diff_line_spans(
                &format!("{} + ", gutter(row.gutter())),
                text,
                segments.as_deref(),
                syntax_for(i),
                RowStyles {
                    prefix: add,
                    base: add,
                    emph: add_emph,
                    tone: Tone::Add,
                },
            )),
            DiffRow::Elision(n) => {
                log.push_spans(vec![Span::styled(format!("      ⋯ {n} more lines ⋯"), dim)]);
            }
        }
    }
    log.push_spans(vec![]);
}

/// Which side of the diff a run of code sits on, and so which background its
/// syntax colour has to survive. See [`tone_fg`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tone {
    /// Over the added background (green, index 22/28): lifted.
    Add,
    /// Over the removed background (red, index 52/88): muted.
    Del,
    /// No diff background at all: the colour is used as the highlighter gave it.
    Context,
}

/// The three style layers one diff row is painted with, plus which diff
/// background its syntax colours must survive.
#[derive(Clone, Copy)]
struct RowStyles {
    /// Style for the gutter + sigil, which is never syntax-coloured.
    prefix: Style,
    /// The row's diff background and default foreground.
    base: Style,
    /// Background/modifier for a word-diff changed run.
    emph: Style,
    tone: Tone,
}

/// One syntax-coloured run of a row: a byte range into that row's `text` and
/// the style the highlighter gave it.
type SyntaxRun = (usize, usize, Style);

/// The grammar name for a path, or `None` when we would be guessing.
///
/// Keyed off the extension only, and mapped to the names
/// `ratatui_markdown`'s matcher accepts. An extension that is not listed
/// returns `None` and the card renders exactly as it did before syntax
/// highlighting existed: a wrong grammar looks worse than no grammar.
fn diff_lang(path: &str) -> Option<&'static str> {
    let ext = std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())?
        .to_ascii_lowercase();
    let lang = match ext.as_str() {
        "rs" => "rust",
        "py" | "pyi" => "python",
        "go" => "go",
        "java" => "java",
        "js" | "mjs" | "cjs" | "jsx" => "javascript",
        "ts" | "mts" | "cts" => "typescript",
        "tsx" => "tsx",
        "c" | "h" => "c",
        "cc" | "cpp" | "cxx" | "hpp" | "hh" | "hxx" => "cpp",
        "cs" => "csharp",
        "sh" | "bash" | "zsh" => "bash",
        "rb" => "ruby",
        "swift" => "swift",
        "php" => "php",
        "scala" | "sc" => "scala",
        "kt" | "kts" => "kotlin",
        "lua" => "lua",
        "hs" => "haskell",
        "ex" | "exs" => "elixir",
        "yaml" | "yml" => "yaml",
        "dart" => "dart",
        "zig" => "zig",
        "ml" | "mli" => "ocaml",
        "nix" => "nix",
        "html" | "htm" => "html",
        "css" | "scss" | "less" => "css",
        "xml" | "svg" | "xsd" => "xml",
        "json" => "json",
        "toml" => "toml",
        "sol" => "solidity",
        "patch" | "diff" => "diff",
        "ps1" | "psm1" => "powershell",
        "m" | "mm" => "objc",
        "cmake" => "cmake",
        "proto" => "proto",
        "r" => "r",
        _ => return None,
    };
    Some(lang)
}

/// Syntax runs for every row of a diff card, indexed by row.
///
/// Highlighting each line on its own mis-colours anything that spans lines — a
/// block comment, a multi-line string, a nested brace — so each *side* of each
/// hunk is reassembled into one buffer and highlighted whole:
///
/// * the old-side buffer is that hunk's context + removed lines, in order;
/// * the new-side buffer is that hunk's context + added lines, in order.
///
/// Each buffer is therefore a verbatim slice of one real version of the file,
/// which is what makes multi-line constructs come out right. The byte ranges
/// the highlighter returns are mapped back by remembering where each row
/// started in its buffer and clipping the runs to that window.
///
/// Buffers are cut at every `@@` header and every elision marker, because
/// across those the text is *not* contiguous and splicing it would invent
/// syntax that is not in the file. Within such a buffer the leading context is
/// still genuinely missing (a hunk can begin inside a function body, or inside
/// a block comment); tree-sitter error-recovers, so the damage is bounded to
/// that hunk and usually invisible — an unterminated construct at a hunk's top
/// edge is the one case that can still colour oddly, and it cannot be fixed
/// without reading the whole file, which the card does not have.
///
/// Returns `None` when the path names no grammar, so the caller keeps the
/// previous flat rendering.
fn highlight_diff_rows(p: &crate::tools::diff::EditPreview) -> Option<Vec<Vec<SyntaxRun>>> {
    use crate::tools::diff::DiffRow;
    use ratatui_markdown::highlight::CodeHighlighter;

    let lang = diff_lang(&p.path)?;
    let hl = highlighter();
    let mut out: Vec<Vec<SyntaxRun>> = vec![Vec::new(); p.rows.len()];

    // One contiguous run of code rows; flushed at each structural row.
    let mut old_side: Vec<(usize, &str)> = Vec::new();
    let mut new_side: Vec<(usize, &str)> = Vec::new();
    let flush = |old: &mut Vec<(usize, &str)>,
                 new: &mut Vec<(usize, &str)>,
                 out: &mut Vec<Vec<SyntaxRun>>| {
        for side in [&*old, &*new] {
            if side.is_empty() {
                continue;
            }
            let mut buf = String::new();
            // (row index, byte offset of the row's text in `buf`).
            let mut spots: Vec<(usize, usize)> = Vec::with_capacity(side.len());
            for (idx, text) in side {
                spots.push((*idx, buf.len()));
                buf.push_str(text);
                buf.push('\n');
            }
            let segs = hl.highlight(lang, &buf);
            if segs.is_empty() {
                continue;
            }
            // Both lists are sorted by start offset, so one pass over the
            // segments per row suffices; `cursor` never walks backwards.
            let mut cursor = 0usize;
            for (i, (idx, off)) in spots.iter().enumerate() {
                let len = side[i].1.len();
                let end = off + len;
                while cursor < segs.len() && segs[cursor].end <= *off {
                    cursor += 1;
                }
                let mut runs = Vec::new();
                let mut scan = cursor;
                while scan < segs.len() && segs[scan].start < end {
                    let s = segs[scan].start.max(*off) - off;
                    let e = segs[scan].end.min(end) - off;
                    if s < e {
                        runs.push((s, e, segs[scan].style));
                    }
                    scan += 1;
                }
                out[*idx] = runs;
            }
        }
        old.clear();
        new.clear();
    };

    for (i, row) in p.rows.iter().enumerate() {
        match row {
            DiffRow::Context { text, .. } => {
                old_side.push((i, text));
                new_side.push((i, text));
            }
            DiffRow::Del { text, .. } => old_side.push((i, text)),
            DiffRow::Add { text, .. } => new_side.push((i, text)),
            DiffRow::Hunk { .. } | DiffRow::Elision(_) => {
                flush(&mut old_side, &mut new_side, &mut out);
            }
        }
    }
    flush(&mut old_side, &mut new_side, &mut out);
    Some(out)
}

/// Adapts one syntax colour to the diff background it will be painted on.
///
/// The fork's code palette was picked for a plain terminal background, where a
/// dark comment grey or a green string reads fine; over the card's saturated
/// red (index 52/88) and green (22/28) several of those colours either vanish
/// or fight the background. Each colour is resolved to RGB and then:
///
/// * **Add** — blended 22% toward white and floored at 0.55 relative
///   luminance, so every token clears the green ground;
/// * **Del** — blended 30% toward the removal red and clamped into
///   0.34…0.72 luminance, which keeps the tokens distinguishable but visibly
///   *muted* next to the added side, as the reference screenshots show;
/// * **Context** — left exactly as the highlighter gave it, since no diff
///   background is painted there.
///
/// The result is quantised back to the xterm 6×6×6 cube so the card stays in
/// the same indexed palette as its backgrounds and the gutter.
fn tone_fg(c: Color, tone: Tone) -> Color {
    if tone == Tone::Context {
        return c;
    }
    let Some([r, g, b]) = color_rgb(c) else {
        return c;
    };
    let (mut r, mut g, mut b) = (f32::from(r), f32::from(g), f32::from(b));
    let mix = |v: &mut f32, target: f32, t: f32| *v += (target - *v) * t;
    match tone {
        Tone::Add => {
            for v in [&mut r, &mut g, &mut b] {
                mix(v, 255.0, 0.22);
            }
            lift(&mut r, &mut g, &mut b, 0.55);
        }
        Tone::Del => {
            // 0x5f0000 is xterm index 52, the removal background.
            mix(&mut r, 95.0, 0.30);
            mix(&mut g, 0.0, 0.30);
            mix(&mut b, 0.0, 0.30);
            lift(&mut r, &mut g, &mut b, 0.34);
            damp(&mut r, &mut g, &mut b, 0.72);
        }
        Tone::Context => unreachable!(),
    }
    Color::Indexed(crate::anim::cube_index(r, g, b))
}

/// Relative luminance of a 0…255 RGB triple, normalised to 0…1.
fn luminance(r: f32, g: f32, b: f32) -> f32 {
    (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
}

/// Blends toward white until the triple reaches `min` luminance.
fn lift(r: &mut f32, g: &mut f32, b: &mut f32, min: f32) {
    let lum = luminance(*r, *g, *b);
    if lum >= min || lum >= 1.0 {
        return;
    }
    let t = (min - lum) / (1.0 - lum);
    for v in [r, g, b] {
        *v += (255.0 - *v) * t;
    }
}

/// Scales the triple down until it is no brighter than `max` luminance.
fn damp(r: &mut f32, g: &mut f32, b: &mut f32, max: f32) {
    let lum = luminance(*r, *g, *b);
    if lum <= max || lum <= 0.0 {
        return;
    }
    let t = max / lum;
    for v in [r, g, b] {
        *v *= t;
    }
}

/// RGB for the colours the highlighter can hand back: the 16 ANSI names, the
/// 256-colour palette, and literal RGB. `None` for `Reset`, which has no fixed
/// value and is passed through untouched.
fn color_rgb(c: Color) -> Option<[u8; 3]> {
    let named = |i: u8| -> [u8; 3] {
        // The xterm defaults for indices 0..16.
        const ANSI: [[u8; 3]; 16] = [
            [0, 0, 0],
            [205, 0, 0],
            [0, 205, 0],
            [205, 205, 0],
            [0, 0, 238],
            [205, 0, 205],
            [0, 205, 205],
            [229, 229, 229],
            [127, 127, 127],
            [255, 0, 0],
            [0, 255, 0],
            [255, 255, 0],
            [92, 92, 255],
            [255, 0, 255],
            [0, 255, 255],
            [255, 255, 255],
        ];
        ANSI[i as usize & 15]
    };
    let idx = match c {
        Color::Reset => return None,
        Color::Rgb(r, g, b) => return Some([r, g, b]),
        Color::Black => 0,
        Color::Red => 1,
        Color::Green => 2,
        Color::Yellow => 3,
        Color::Blue => 4,
        Color::Magenta => 5,
        Color::Cyan => 6,
        Color::Gray => 7,
        Color::DarkGray => 8,
        Color::LightRed => 9,
        Color::LightGreen => 10,
        Color::LightYellow => 11,
        Color::LightBlue => 12,
        Color::LightMagenta => 13,
        Color::LightCyan => 14,
        Color::White => 15,
        Color::Indexed(i) => i,
    };
    if idx < 16 {
        return Some(named(idx));
    }
    if idx < 232 {
        const LEVELS: [u8; 6] = [0, 95, 135, 175, 215, 255];
        let i = idx - 16;
        return Some([
            LEVELS[(i / 36) as usize],
            LEVELS[((i / 6) % 6) as usize],
            LEVELS[(i % 6) as usize],
        ]);
    }
    let v = 8 + (idx - 232) * 10;
    Some([v, v, v])
}

/// Builds the styled spans for one diff row, composing three layers.
///
/// * **Background** comes from the diff: `base` (red for a removal, green for
///   an addition, nothing for context) on every cell of the row, so the row
///   still reads as one continuous stripe.
/// * **Foreground** comes from `syntax` — byte ranges into `text`, toned for
///   this row's [`Tone`] — wherever the highlighter had an opinion; elsewhere
///   the layer's own foreground stands.
/// * **Word-diff emphasis** *modulates* rather than overwrites: a changed run
///   keeps its syntax colour and takes `emph`'s brighter background and bold,
///   so all three layers are legible at once. Letting `emph` repaint the
///   foreground white, as it used to, would erase the syntax colour exactly on
///   the bytes the reader most wants to see.
///
/// The `prefix` (gutter and `+`/`-` sigil) is never syntax-coloured: it is not
/// code, and colouring it would make the sigil column jitter between rows.
/// Only the `syntax` argument is new; with an empty `syntax` this produces
/// byte-for-byte the spans it produced before highlighting existed.
fn diff_line_spans(
    prefix: &str,
    text: &str,
    segments: Option<&[crate::tools::diff::Segment]>,
    syntax: &[SyntaxRun],
    st: RowStyles,
) -> Vec<Span<'static>> {
    use crate::tools::diff::SegKind;
    let RowStyles {
        prefix: prefix_style,
        base,
        emph,
        tone,
    } = st;
    if syntax.is_empty() {
        // Unchanged flat rendering.
        return match segments {
            Some(segs) => {
                let mut spans = vec![Span::styled(prefix.to_string(), prefix_style)];
                for seg in segs {
                    let style = match seg.kind {
                        SegKind::Removed | SegKind::Added => emph,
                        SegKind::Common => base,
                    };
                    spans.push(Span::styled(seg.text.clone(), style));
                }
                spans
            }
            None => vec![
                Span::styled(prefix.to_string(), prefix_style),
                Span::styled(text.to_string(), base),
            ],
        };
    }

    // Every boundary either layer introduces, so each emitted span is covered
    // by exactly one word-diff segment and at most one syntax run.
    let mut cuts: Vec<usize> = vec![0, text.len()];
    if let Some(segs) = segments {
        let mut at = 0usize;
        for seg in segs {
            at += seg.text.len();
            cuts.push(at.min(text.len()));
        }
    }
    for (s, e, _) in syntax {
        cuts.push((*s).min(text.len()));
        cuts.push((*e).min(text.len()));
    }
    cuts.sort_unstable();
    cuts.dedup();

    let word_style = |at: usize| -> Style {
        let Some(segs) = segments else { return base };
        let mut start = 0usize;
        for seg in segs {
            let end = start + seg.text.len();
            if at < end {
                return match seg.kind {
                    SegKind::Removed | SegKind::Added => emph,
                    SegKind::Common => base,
                };
            }
            start = end;
        }
        base
    };

    let mut spans = vec![Span::styled(prefix.to_string(), prefix_style)];
    for w in cuts.windows(2) {
        let (s, e) = (w[0], w[1]);
        if s >= e {
            continue;
        }
        let mut style = word_style(s);
        if let Some((_, _, syn)) = syntax.iter().find(|(rs, re, _)| *rs <= s && s < *re) {
            if let Some(fg) = syn.fg {
                style = style.fg(tone_fg(fg, tone));
            }
            // Only italics carry over: bold is the word-diff emphasis signal
            // here, and letting a keyword claim it would blur the two.
            style = style.add_modifier(syn.add_modifier & Modifier::ITALIC);
        }
        spans.push(Span::styled(text[s..e].to_string(), style));
    }
    spans
}

/// One checklist row of the launch screen, its label padded to `label_width`.
fn warm_row_line(r: &crate::warmscreen::Row, label_width: usize) -> Line<'static> {
    use crate::warmscreen::RowState;

    let pad = " ".repeat(label_width - r.label.chars().count());
    match r.state {
        RowState::Done => Line::from(vec![
            Span::styled("✓ ", Style::default().fg(Color::Green)),
            Span::raw(format!("{}{pad}", r.label)),
        ]),
        RowState::Active { done, total, tps } => {
            let total = total.max(1);
            let done = done.clamp(0, total);
            let pct = u16::try_from(i64::from(done) * 100 / i64::from(total)).unwrap_or(100);
            let bar = crate::status::progress_bar(done, total, tps, false);
            let eta = crate::status::prefill_eta(done, total, tps)
                .map(|eta| format!("  ~{eta} left"))
                .unwrap_or_default();
            Line::from(vec![
                Span::styled(
                    "▸ ",
                    Style::default()
                        .fg(warm_accent())
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("{}{pad}", r.label),
                    Style::default()
                        .fg(warm_accent())
                        .add_modifier(Modifier::BOLD),
                ),
                Span::raw(format!("  {bar}  {pct}%{eta}")),
            ])
        }
        RowState::Waiting => Line::from(vec![
            Span::styled("· ", Style::default().fg(Color::Indexed(240))),
            Span::styled(
                format!("{}{pad}", r.label),
                Style::default().fg(Color::Indexed(240)),
            ),
            Span::styled(
                format!("  {}  0%", crate::status::progress_bar(0, 1, 0.0, false)),
                Style::default().fg(Color::Indexed(240)),
            ),
        ]),
    }
}

/// The launch screen's highlight: the running profile's `accent` when it
/// declares one, else the yellow the screen has always used.
fn warm_accent() -> Color {
    match crate::profile::active().and_then(|a| a.spec.accent) {
        Some(_) => theme_accent(),
        None => Color::Yellow,
    }
}

/// Columns a launch checklist row may take beyond its label at the widest:
/// marker, 32-cell bar, `99999t/s`, `100%` and `~99h 59m left`. Held back so
/// nothing beside the list moves as they change length.
const WARM_LIST_RESERVE: usize = 72;

/// Minimal pre-UI screen shown while the KV cache is (re)built at launch: a
/// centered checklist with one row per cache tier, all visible from the first
/// frame. A cached or finished tier shows a checkmark, the tier prefilling
/// shows its live bar, and a tier still to come shows an empty bar, so the user
/// can see how many prefills are ahead. The full UI is withheld until warming
/// finishes. `notice` is the rebuild reason, drawn under the list.
pub fn draw_warm(frame: &mut Frame, screen: &crate::warmscreen::WarmScreen, notice: Option<&str>) {
    static LOGO: std::sync::OnceLock<Vec<Line<'static>>> = std::sync::OnceLock::new();
    let label_width = screen
        .rows()
        .iter()
        .map(|r| r.label.chars().count())
        .max()
        .unwrap_or(0);
    let lines: Vec<Line> = screen
        .rows()
        .iter()
        .map(|r| warm_row_line(r, label_width))
        .collect();
    // The same logo the banner shows, kitty picture included: chosen once
    // since the screen redraws often, its transmit sequence sent on that first
    // draw, ahead of the frame that flushes the cells showing it.
    let logo = LOGO.get_or_init(|| {
        let logo = crate::logo::active_logo(crate::logo::DEFAULT_WIDTH);
        if let Some(seq) = &logo.transmit {
            let _ = crate::buddy::write_to_terminal(seq);
        }
        ansi_to_lines(&logo.art)
    });
    let logo_height = u16::try_from(logo.len()).unwrap_or(u16::MAX);
    let logo_width = u16::try_from(logo.iter().map(Line::width).max().unwrap_or(0)).unwrap_or(0);
    let list_height = u16::try_from(lines.len()).unwrap_or(u16::MAX);
    let count = list_height.max(logo_height);
    let list_width =
        u16::try_from(lines.iter().map(Line::width).max().unwrap_or(0)).unwrap_or(u16::MAX);
    let gap: u16 = if logo_width > 0 { 3 } else { 0 };
    // Every position comes from the list's widest possible row, never from
    // the live one: the bar, tok/sec, percentage and time left change length
    // from frame to frame, and anything centred on them would slide. The
    // list hangs off the logo's right edge, left-aligned.
    let reserved = u16::try_from(label_width + WARM_LIST_RESERVE).unwrap_or(u16::MAX);
    let width = logo_width.saturating_add(gap).saturating_add(reserved);
    let area = frame.area();
    let rows = Layout::vertical([
        Constraint::Percentage(40),
        Constraint::Length(2),
        Constraint::Length(count),
        Constraint::Min(0),
    ])
    .split(area);
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            "Preparing context caches…",
            Style::default()
                .fg(warm_accent())
                .add_modifier(Modifier::BOLD),
        )))
        .centered(),
        rows[1],
    );
    // Ctrl-C does not quit on the first press; say what does.
    if crate::interrupt::launch_hint_active() && rows[1].height > 1 {
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                "Press Ctrl-C again to quit.",
                Style::default().fg(Color::Indexed(240)),
            )))
            .centered(),
            Rect {
                y: rows[1].y + 1,
                height: 1,
                ..rows[1]
            },
        );
    }
    // The logo is shown only where the widest possible row fits beside it, so
    // it appears or goes with a resize alone, never with the progress text.
    let needed = width;
    let left = rows[2].x + rows[2].width.saturating_sub(width) / 2;
    // The narrower of logo and list is centred against the taller one.
    let centred = |h: u16| rows[2].y + count.saturating_sub(h) / 2;
    if logo_width > 0 && rows[2].width >= needed {
        let logo_area = Rect {
            x: left,
            y: centred(logo_height),
            width: logo_width,
            height: logo_height.min(rows[2].height),
        };
        frame.render_widget(Paragraph::new(Text::from(logo.clone())), logo_area);
    }
    let list_x = if logo_width > 0 && rows[2].width >= needed {
        left + logo_width + gap
    } else {
        rows[2].x + rows[2].width.saturating_sub(reserved) / 2
    };
    let list = Rect {
        x: list_x,
        y: centred(list_height),
        width: list_width.min(rows[2].right().saturating_sub(list_x)),
        height: list_height.min(rows[2].height),
    };
    frame.render_widget(Paragraph::new(Text::from(lines)), list);
    if let Some(notice) = notice {
        draw_warm_notice(frame, notice, rows[3]);
    }
}

/// Reason for the rebuild (cache missing / prompt changed + diff), drawn into
/// `area` below the progress bar.
fn draw_warm_notice(frame: &mut Frame, notice: &str, area: Rect) {
    // First line (the reason) is centered yellow; diff rows below use the
    // same red/green backgrounds as the code-diff cards (del bg 52 / fg 224,
    // add bg 22 / fg 194) so a `-`/`+` diff reads the same everywhere. The
    // elision summary is dimmed.
    let lines: Vec<Line> = notice
        .lines()
        .enumerate()
        .map(|(i, l)| {
            if i == 0 {
                return Line::from(Span::styled(
                    l.to_owned(),
                    Style::default()
                        .fg(warm_accent())
                        .add_modifier(Modifier::BOLD),
                ))
                .centered();
            }
            let style = if l.starts_with("- ") {
                Style::default()
                    .bg(Color::Indexed(52))
                    .fg(Color::Indexed(224))
            } else if l.starts_with("+ ") {
                Style::default()
                    .bg(Color::Indexed(22))
                    .fg(Color::Indexed(194))
            } else {
                Style::default().fg(Color::Indexed(240))
            };
            Line::from(Span::styled(l.to_owned(), style))
        })
        .collect();
    frame.render_widget(Paragraph::new(Text::from(lines)), area);
}

/// The rectangle a centered modal paints into: `lines` rows plus a border, at
/// most `max_width` wide, clamped so it can never spill outside `area`.
///
/// The clamps run in this order deliberately: the `max(20)`/`max(3)` floors
/// keep the box usable on an ordinary terminal, but the trailing `min` against
/// the frame has the last word — ratatui's `render_widget` does not intersect
/// with the viewport, so a rect wider than the frame panics on the first write.
#[must_use]
fn modal_rect(area: Rect, lines: usize, max_width: u16) -> Rect {
    let width = max_width
        .min(area.width.saturating_sub(4))
        .max(20)
        .min(area.width);
    let height = u16::try_from(lines + 2)
        .unwrap_or(u16::MAX)
        .min(area.height.saturating_sub(2))
        .max(3)
        .min(area.height);
    Rect {
        x: area.x + (area.width.saturating_sub(width)) / 2,
        y: area.y + (area.height.saturating_sub(height)) / 2,
        width,
        height,
    }
}

/// The modal rectangle [`draw_config`] paints into.
#[must_use]
fn config_rect(area: Rect, lines: usize) -> Rect {
    modal_rect(area, lines, 66)
}

/// Draws the interactive `/config` editor as a centered modal overlay.
///
/// Rows come from [`crate::configform::ConfigForm::rows`]: section headers are
/// dimmed, the selected field is reversed, and a field being edited shows its
/// live buffer with a caret. A footer carries the key hints and any error.
pub fn draw_config(frame: &mut Frame, form: &crate::configform::ConfigForm) {
    let rows = form.rows();
    let mut lines: Vec<Line<'static>> = Vec::with_capacity(rows.len() + 2);
    for row in &rows {
        if row.header {
            lines.push(Line::from(Span::styled(
                format!("[{}]", row.label),
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            )));
            continue;
        }
        let marker = if row.selected { "▸ " } else { "  " };
        let value = if row.editing {
            format!("{}▏", row.value)
        } else {
            row.value.clone()
        };
        let label = format!("{marker}{:<24} {}", row.label, value);
        let style = if row.selected {
            Style::default().add_modifier(Modifier::REVERSED)
        } else {
            Style::default()
        };
        lines.push(Line::from(Span::styled(label, style)));
    }
    lines.push(Line::from(""));
    let footer = match form.status() {
        Some(err) => Span::styled(
            format!("  ! {err}"),
            Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
        ),
        None if form.editing() => Span::styled(
            "  type value · ⏎ commit · Esc cancel edit",
            Style::default().fg(Color::DarkGray),
        ),
        None => Span::styled(
            "  ↑↓ move · ⏎/Space edit·toggle · Ctrl-S save & close · Esc/q cancel",
            Style::default().fg(Color::DarkGray),
        ),
    };
    lines.push(Line::from(footer));

    let rect = config_rect(frame.area(), lines.len());
    let block = Block::default()
        .borders(Borders::ALL)
        .title(" config → ./.plank/settings.json ")
        .title_style(Style::default().add_modifier(Modifier::BOLD));
    frame.render_widget(Clear, rect);
    frame.render_widget(Paragraph::new(Text::from(lines)).block(block), rect);
}

/// The modal rectangle `draw_kvcache` paints into: `lines` rows plus a border,
/// centered in `area` and clamped so it never spills outside a small terminal.
///
/// Pulled out of the draw call so the clamping is testable on its own.
#[must_use]
fn kvcache_rect(area: Rect, lines: usize) -> Rect {
    modal_rect(area, lines, 84)
}

/// Draws the `/kvcache` lineage tree as a centered modal overlay.
///
/// Rows come from [`crate::kvpane::KvPane::rows`]: indentation encodes depth,
/// the selected row is reversed, and pinned and expired markers ride on the
/// right. A footer carries the totals and the key hints.
pub fn draw_kvcache(frame: &mut Frame, pane: &crate::kvpane::KvPane) {
    let rows = pane.rows();
    let mut lines: Vec<Line<'static>> = Vec::with_capacity(rows.len() + 3);
    // Where the selected row's own label landed among the rendered lines. A row
    // can contribute two lines, so the window below has to be measured in lines
    // rather than row indices or it drifts by one per expanded detail.
    let mut selected_line = 0usize;
    for row in &rows {
        if row.selected {
            selected_line = lines.len();
        }
        let indent = "  ".repeat(row.depth);
        let marker = match (row.has_children, row.expanded) {
            (true, true) => "▾ ",
            (true, false) => "▸ ",
            (false, _) => "  ",
        };
        let left = format!("{indent}{marker}{}", row.label);
        let style = if row.selected {
            Style::default().add_modifier(Modifier::REVERSED)
        } else {
            Style::default()
        };
        lines.push(Line::from(vec![
            Span::styled(left, style),
            Span::raw("  "),
            Span::styled(row.right.clone(), Style::default().fg(Color::DarkGray)),
        ]));
        if !row.detail.is_empty() {
            lines.push(Line::from(Span::styled(
                format!("{indent}    {}", row.detail),
                Style::default().fg(Color::DarkGray),
            )));
        }
    }
    // The blank line, the footer and the hints always show; only the tree
    // scrolls, so they are built separately and appended after the window.
    let mut tail: Vec<Line<'static>> = Vec::with_capacity(3);
    tail.push(Line::from(""));
    tail.push(Line::from(Span::styled(
        format!("  {}", pane.footer()),
        Style::default().fg(Color::Cyan),
    )));
    // A pending delete replaces the hints with the question it is waiting on,
    // so `d` never leaves the user guessing what the pane wants next.
    let hints = if pane.pending_delete() {
        "  delete this entry? y to confirm, any other key cancels"
    } else {
        "  ↑↓ move · ←→ fold · p pin · d delete · g sweep · Esc close"
    };
    tail.push(Line::from(Span::styled(
        hints,
        Style::default().fg(Color::DarkGray),
    )));

    let rect = kvcache_rect(frame.area(), lines.len() + tail.len());
    // `Paragraph` clips rather than scrolls, so without a window the cursor
    // could sit on an invisible row — and `d`/`y` would then delete a blob the
    // user cannot see. Slide the tree so the selected row is always drawn.
    let inner = usize::from(rect.height.saturating_sub(2));
    let room = inner.saturating_sub(tail.len());
    let mut shown = if room == 0 {
        // No room for the tree at all: keep the footer and hints, which are the
        // only lines that still say something useful at this size. The blank
        // separator has to go with the tree it was separating, or it spends the
        // one or two lines that are left and `Paragraph`, which clips from the
        // bottom, drops the hints instead.
        tail.remove(0);
        Vec::new()
    } else if lines.len() <= room {
        lines
    } else {
        let start = (selected_line + 1)
            .saturating_sub(room)
            .min(lines.len() - room);
        lines.split_off(start).into_iter().take(room).collect()
    };
    shown.append(&mut tail);
    let block = Block::default()
        .borders(Borders::ALL)
        .title(" kv cache ")
        .title_style(Style::default().add_modifier(Modifier::BOLD));
    frame.render_widget(Clear, rect);
    frame.render_widget(Paragraph::new(Text::from(shown)).block(block), rect);
}

/// Accent for the `/resume` picker: its rule, its header and its selected row.
const RESUME_ACCENT: Color = Color::Indexed(105);
/// Every list line opens with a two-column gutter, so the cursor caret and the
/// scroll arrows can be written into it after the window is chosen without
/// re-laying out the line.
const RESUME_GUTTER: &str = "  ";

/// Renders the picker's sessions into display lines.
///
/// Returns the lines, the index at which each session's block starts, and the
/// line the selected session's own name landed on. The starts are what let the
/// window snap to a session boundary instead of slicing a row in half.
fn resume_list_lines(
    pane: &crate::resumepane::ResumePane,
) -> (Vec<Line<'static>>, Vec<usize>, usize) {
    let rows = pane.rows();
    let mut lines: Vec<Line<'static>> = Vec::with_capacity(rows.len() * 3);
    let mut starts: Vec<usize> = Vec::with_capacity(rows.len());
    let mut selected_line = 0usize;
    for (i, row) in rows.iter().enumerate() {
        // A blank line between sessions, never before the first or after the
        // last: the padding is the separator, so a trailing one would only
        // spend a line the list could have shown a session on.
        if i > 0 {
            lines.push(Line::from(Span::raw(RESUME_GUTTER)));
        }
        starts.push(lines.len());
        if row.selected {
            selected_line = lines.len();
        }
        let name = if row.selected {
            Style::default()
                .fg(RESUME_ACCENT)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default()
        };
        lines.push(Line::from(vec![
            Span::styled(
                if row.selected { "❯ " } else { RESUME_GUTTER },
                Style::default().fg(RESUME_ACCENT),
            ),
            Span::styled(row.label.clone(), name),
        ]));
        let dim = Style::default().fg(Color::DarkGray);
        lines.push(Line::from(vec![
            Span::raw(RESUME_GUTTER),
            Span::styled(row.detail.clone(), dim),
        ]));
        for extra in &row.extra {
            lines.push(Line::from(vec![
                Span::raw(RESUME_GUTTER),
                Span::styled(extra.clone(), dim),
            ]));
        }
    }
    (lines, starts, selected_line)
}

/// Slides `lines` so the selected session is on screen, snapping the top to a
/// session boundary and marking the cut ends with arrows.
///
/// Windowing at a boundary matters for more than looks: the top line of the
/// view carries the "there is more above" arrow, and an arrow on the tail of
/// some other session's detail would point at the wrong thing.
fn resume_window(
    mut lines: Vec<Line<'static>>,
    starts: &[usize],
    selected_line: usize,
    room: usize,
) -> Vec<Line<'static>> {
    let total = lines.len();
    if room == 0 {
        return Vec::new();
    }
    if total <= room {
        return lines;
    }
    // Aim to sit the selection around the middle of the view rather than at its
    // top: pinning it to the top would scroll the entire list on every single
    // Down press, and there would never be a session visible above the cursor.
    let target = selected_line.saturating_sub(room / 2);
    let before = |limit: usize| starts.iter().copied().rfind(|&s| s <= limit).unwrap_or(0);
    let start = before(target).min(total - room);
    // …but visibility wins over centering: at the end of the list the clamp
    // above can push the top past the selection, so fall back to the last
    // boundary that still leaves the selected line inside the window.
    let start = if selected_line.saturating_sub(start) < room && start <= selected_line {
        start
    } else {
        starts
            .iter()
            .copied()
            .rfind(|&s| s <= selected_line && selected_line - s < room)
            .unwrap_or(0)
            .min(total - room)
    };
    let end = start + room;
    let mut shown: Vec<Line<'static>> = lines.split_off(start).into_iter().take(room).collect();
    let arrow = Style::default().fg(Color::DarkGray);
    // The arrows replace the gutter, never the cursor caret: the caret is the
    // one mark that says which session Enter would resume.
    let mut mark = |line: usize, glyph: &'static str| {
        if line != selected_line
            && let Some(span) = shown
                .get_mut(line - start)
                .and_then(|l| l.spans.first_mut())
        {
            *span = Span::styled(glyph, arrow);
        }
    };
    if start > 0 {
        mark(start, "↑ ");
    }
    // The down arrow rides the last *session name* in view rather than the last
    // line, which is usually a dim detail line and reads as a stray glyph.
    if end < total
        && let Some(&last) = starts.iter().rfind(|&&s| s >= start && s < end)
    {
        mark(last, "↓ ");
    }
    shown
}

/// Draws the picker's header: the words in the accent, the count beside them
/// in gray, so `(3 of 48)` reads as a position rather than part of the title.
fn draw_resume_header(frame: &mut Frame, rect: Rect, pane: &crate::resumepane::ResumePane) {
    let header = pane.header();
    let (title, count) = header.split_once(" (").unwrap_or((header.as_str(), ""));
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(
                title.to_owned(),
                Style::default()
                    .fg(RESUME_ACCENT)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                if count.is_empty() {
                    String::new()
                } else {
                    format!(" ({count}")
                },
                Style::default().fg(Color::DarkGray),
            ),
        ])),
        rect,
    );
}

/// Draws the picker's text field.
///
/// One field, two jobs: it becomes the rename box while a rename is open — and
/// says so, in the accent and with a title — so the pane never shows two places
/// the keys being typed could be going.
fn draw_resume_field(frame: &mut Frame, rect: Rect, pane: &crate::resumepane::ResumePane) {
    let renaming = pane.rename_buffer().is_some();
    let text = pane.rename_buffer().unwrap_or_else(|| pane.query());
    let dim = Style::default().fg(Color::DarkGray);
    let field = if text.is_empty() && !renaming {
        Line::from(Span::styled("⌕ Search…", dim))
    } else {
        Line::from(vec![
            Span::styled(if renaming { "✎ " } else { "⌕ " }, dim),
            Span::raw(text.to_owned()),
            Span::styled("▏", Style::default().fg(RESUME_ACCENT)),
        ])
    };
    let style = if renaming {
        Style::default().fg(RESUME_ACCENT)
    } else {
        dim
    };
    frame.render_widget(
        Paragraph::new(field).block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(style)
                .title(if renaming { " rename " } else { "" })
                .title_style(style),
        ),
        rect,
    );
}

/// Draws the `/resume` session picker as a panel anchored above the status bar.
///
/// Chrome, top to bottom: an accent rule, the `Resume session (n of m)` header,
/// a boxed search field (which doubles as the rename field), the project label,
/// the session list, and the key hints. Everything but the list is fixed, so
/// the list is the only thing that scrolls — [`resume_window`] slides it.
pub fn draw_resume(frame: &mut Frame, pane: &crate::resumepane::ResumePane) {
    let area = frame.area();
    let (lines, starts, selected_line) = resume_list_lines(pane);
    let scope_rows = u16::from(!pane.scope().is_empty());
    // Rule, header, gap, the three rows of the search box, the scope label, a
    // gap, and two lines of hints — everything the list does not get.
    let chrome = 1 + 1 + 1 + 3 + scope_rows + 1 + 3;
    // `max(1)`: an empty result set still needs the one line that says so.
    let want = u16::try_from(lines.len().max(1))
        .unwrap_or(u16::MAX)
        .saturating_add(chrome);
    // The status bar owns the last row; the panel takes what it needs of the rest.
    let avail = area.height.saturating_sub(1);
    let height = want.min(avail);
    if height == 0 {
        return;
    }
    let panel = Rect {
        x: area.x,
        y: area.y + avail - height,
        width: area.width,
        height,
    };
    frame.render_widget(Clear, panel);
    frame.render_widget(
        Block::default()
            .borders(Borders::TOP)
            .border_style(Style::default().fg(RESUME_ACCENT)),
        panel,
    );
    // Inset from the rule and the terminal edges; `saturating_sub` keeps a very
    // narrow terminal from producing a wider-than-frame rect, which panics.
    let body = Rect {
        x: panel.x + 2,
        y: panel.y + 1,
        width: panel.width.saturating_sub(4),
        height: panel.height.saturating_sub(1),
    };
    let r = Layout::vertical([
        Constraint::Length(1),          // header
        Constraint::Length(1),          // gap
        Constraint::Length(3),          // search box
        Constraint::Length(scope_rows), // project label
        Constraint::Length(1),          // gap
        Constraint::Min(0),             // session list
        Constraint::Length(3),          // blank line, then two of hints
    ])
    .split(body);

    draw_resume_header(frame, r[0], pane);
    draw_resume_field(frame, r[2], pane);

    if scope_rows == 1 {
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                format!("{RESUME_GUTTER}{}", pane.scope()),
                Style::default().fg(Color::Gray),
            ))),
            r[3],
        );
    }

    // An empty result set says so where the list would have been, rather than
    // leaving a blank panel that looks like a failure to draw.
    if pane.is_empty() {
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                format!("{RESUME_GUTTER}no session matches"),
                Style::default().fg(Color::DarkGray),
            ))),
            r[5],
        );
    } else {
        let shown = resume_window(lines, &starts, selected_line, usize::from(r[5].height));
        frame.render_widget(Paragraph::new(Text::from(shown)), r[5]);
    }

    frame.render_widget(
        Paragraph::new(Text::from(vec![
            Line::from(""),
            Line::from(Span::styled(
                format!("{RESUME_GUTTER}{}", pane.footer()),
                Style::default().fg(Color::DarkGray),
            )),
        ]))
        .wrap(Wrap { trim: false }),
        r[6],
    );
}

/// How far a veiled cell's color is pulled toward black.
const VEIL_KEEP: f32 = 0.32;

/// Pushes everything already drawn in `area` back into the background, so an
/// overlay painted on top reads as the foreground layer.
///
/// RGB colors are scaled; the palette colors (named and indexed) have no
/// numeric brightness to scale, so they collapse to one dim gray. Backgrounds
/// and attributes are dropped outright — a leftover highlight or bold run would
/// punch straight back through the veil.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // scaling a u8 down stays in u8
fn veil(buf: &mut Buffer, area: Rect) {
    const DIM: Color = Color::Indexed(236);
    for y in area.top()..area.bottom() {
        for x in area.left()..area.right() {
            let Some(cell) = buf.cell_mut(Position::new(x, y)) else {
                continue;
            };
            // `Color::Reset` is the common case — ordinary output carries the
            // terminal's default foreground — and it must dim like the rest,
            // or most of the screen would shine straight through the veil.
            let fg = match cell.fg {
                Color::Rgb(r, g, b) => Color::Rgb(
                    (f32::from(r) * VEIL_KEEP) as u8,
                    (f32::from(g) * VEIL_KEEP) as u8,
                    (f32::from(b) * VEIL_KEEP) as u8,
                ),
                _ => DIM,
            };
            cell.set_style(Style::reset().fg(fg));
        }
    }
}

/// Lays out the arcade's bottom line: status and key hints on the left, the
/// exit hint pinned to the right edge.
///
/// A full status line runs past 80 columns, and plain truncation would cut off
/// exactly the part that says how to get out. So the exit hint is placed first
/// and the status is trimmed to whatever is left over.
fn arcade_footer_line(arcade: &crate::arcade::Arcade, width: u16) -> String {
    let exit = crate::arcade::Arcade::EXIT_HINT;
    let width = usize::from(width);
    if width <= exit.width() + 2 {
        // Too narrow for both: the exit hint is the one that must survive.
        return exit.chars().take(width).collect();
    }
    let room = width - exit.width() - 2;
    let mut left = String::new();
    for ch in arcade.footer().chars() {
        if left.width() + ch.width().unwrap_or(0) > room {
            break;
        }
        left.push(ch);
    }
    let pad = width - exit.width() - left.width();
    format!("{left}{}{exit}", " ".repeat(pad))
}

/// Draws an open arcade easter egg (`/stars`, `/pelota`) over the whole frame.
///
/// The arcade hands back a flat list of [`crate::arcade::Glyph`]s in area
/// coordinates; this paints them straight into the buffer rather than building
/// `Line`s, because the content is sparse — a starfield touches a few hundred
/// cells out of several thousand. The bottom row is reserved for the hint line
/// and any centered banner is stamped over the middle.
/// Maps a crossterm mouse event onto the frame ABI's `MouseEvent`.
///
/// `None` for the kinds a component has no use for (non-left buttons, and
/// button-up of a button it never saw pressed), so an author's handler is not
/// woken for noise. Coordinates are clamped into the frame: a drag that leaves
/// the window still reports a position on its edge, which is what a paddle
/// wants. Kinds are strings for the same reason key names are — the ABI must
/// not pin plank to crossterm's enum ordering.
#[must_use]
pub fn frame_mouse_event(
    m: &ratatui::crossterm::event::MouseEvent,
    w: u16,
    h: u16,
) -> Option<crate::wasmreg::FrameMouse> {
    use ratatui::crossterm::event::{MouseButton, MouseEventKind};
    let kind = match m.kind {
        MouseEventKind::Down(MouseButton::Left) => "down",
        MouseEventKind::Up(MouseButton::Left) => "up",
        MouseEventKind::Drag(MouseButton::Left) => "drag",
        MouseEventKind::Moved => "move",
        MouseEventKind::ScrollUp => "scroll_up",
        MouseEventKind::ScrollDown => "scroll_down",
        _ => return None,
    };
    Some(crate::wasmreg::FrameMouse {
        kind,
        x: m.column.min(w.saturating_sub(1)),
        y: m.row.min(h.saturating_sub(1)),
        w,
        h,
    })
}

/// The name a WASM `frame` component sees for a key press.
///
/// Lower-case, spelled out for anything that is not a bare character, with
/// modifiers prefixed (`ctrl-c`, `shift-tab`). A component matches on strings
/// rather than on a numeric code so the ABI does not pin plank to crossterm's
/// enum ordering, which is exactly the kind of thing that shifts under a
/// dependency bump and silently remaps every game's controls.
#[must_use]
pub fn key_code_name(key: ratatui::crossterm::event::KeyEvent) -> String {
    use ratatui::crossterm::event::{KeyCode, KeyModifiers};

    let base = match key.code {
        KeyCode::Char(c) => c.to_lowercase().to_string(),
        KeyCode::Left => "left".to_string(),
        KeyCode::Right => "right".to_string(),
        KeyCode::Up => "up".to_string(),
        KeyCode::Down => "down".to_string(),
        KeyCode::Enter => "enter".to_string(),
        KeyCode::Esc => "escape".to_string(),
        KeyCode::Backspace => "backspace".to_string(),
        KeyCode::Tab => "tab".to_string(),
        KeyCode::BackTab => "backtab".to_string(),
        KeyCode::Delete => "delete".to_string(),
        KeyCode::Home => "home".to_string(),
        KeyCode::End => "end".to_string(),
        KeyCode::PageUp => "pageup".to_string(),
        KeyCode::PageDown => "pagedown".to_string(),
        KeyCode::F(n) => format!("f{n}"),
        other => format!("{other:?}").to_lowercase(),
    };
    let mut out = String::new();
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        out.push_str("ctrl-");
    }
    if key.modifiers.contains(KeyModifiers::ALT) {
        out.push_str("alt-");
    }
    // Shift is reported only for keys where it is not already in the
    // character: `shift-a` would be a lie when the char arrives as `A`.
    if key.modifiers.contains(KeyModifiers::SHIFT) && !matches!(key.code, KeyCode::Char(_)) {
        out.push_str("shift-");
    }
    out.push_str(&base);
    out
}

/// The character a key types, case kept, for the `text` field of a frame's
/// key payload. `None` for named keys and for Ctrl/Alt chords, which type
/// nothing. `code` lowercases on purpose (games match on it); an editor needs
/// this instead.
#[must_use]
pub fn key_text(key: ratatui::crossterm::event::KeyEvent) -> Option<char> {
    use ratatui::crossterm::event::{KeyCode, KeyModifiers};
    match key.code {
        KeyCode::Char(c)
            if !key
                .modifiers
                .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
        {
            Some(c)
        }
        _ => None,
    }
}

/// Draws an open WASM `frame` component, on the same terms as the built-in
/// faces: veiled over the live UI, or on a real black ground.
///
/// Shares [`draw_arcade`]'s ground-painting rather than reimplementing it —
/// the veil and the explicit RGB black are hard-won (see that function), and a
/// component must not get a different-looking screen than a built-in face for
/// no reason. What it adds is the two things the packed wire format carries
/// that `arcade::Glyph` does not: bold, and an optional background color.
pub fn draw_wasm_frame(frame: &mut Frame, open: &crate::wasmreg::OpenFrame) {
    // A frame drawn on its own (outside the idle repaint) covers the prompt
    // the buddy stands on.
    crate::buddy::hide();
    let area = frame.area();
    paint_frame_ground(frame, area, open.veiled);
    if area.height < 2 {
        return;
    }
    // The bottom row stays with the UI, exactly as the arcade leaves it.
    let play = Rect {
        height: area.height - 1,
        ..area
    };

    let buf = frame.buffer_mut();
    for (i, g) in open.last.glyphs.iter().enumerate() {
        // A component draws in its own coordinates and may be a frame behind a
        // resize, so anything outside the current area is dropped rather than
        // clamped: clamping would pile a whole edge of glyphs into one column.
        if g.x >= play.width || g.y >= play.height {
            continue;
        }
        let (x, y) = (play.x + g.x, play.y + g.y);
        let Some(cell) = buf.cell_mut(Position::new(x, y)) else {
            continue;
        };
        let (r, gr, b) = g.color;
        cell.set_char(g.ch).set_fg(Color::Rgb(r, gr, b));
        if open.last.bold.get(i).copied().unwrap_or(false) {
            cell.set_style(cell.style().add_modifier(Modifier::BOLD));
        }
        if let Some(Some((br, bg, bb))) = open.last.bg.get(i) {
            cell.set_bg(Color::Rgb(*br, *bg, *bb));
        }
    }
}

/// Paints the ground an occupying surface draws onto: the veil over the live
/// UI, or a real black.
fn paint_frame_ground(frame: &mut Frame, area: Rect, translucent: bool) {
    if translucent {
        // No Clear: the frame already holds the live UI, and the glyphs land in
        // the gaps between its characters. Pushing everything underneath down
        // to a dim gray is what sells the layer — see `Arcade::translucent` for
        // why this, and not alpha, is how a terminal does translucency.
        veil(frame.buffer_mut(), area);
    } else {
        frame.render_widget(Clear, area);
        // An explicit RGB triple, not `Color::Black`: that is ANSI index 0,
        // which themes remap freely and most render as a dark grey — the
        // starfield came up on grey. Night sky wants a real black.
        frame.render_widget(
            Block::default().style(Style::default().bg(Color::Rgb(0, 0, 0))),
            area,
        );
    }
}

pub fn draw_arcade(frame: &mut Frame, arcade: &crate::arcade::Arcade) {
    let area = frame.area();
    paint_frame_ground(frame, area, arcade.translucent);
    if area.height < 2 {
        return;
    }
    let play = Rect {
        height: area.height - 1,
        ..area
    };

    let buf = frame.buffer_mut();
    for g in arcade.glyphs(play.width, play.height) {
        let (x, y) = (play.x + g.x, play.y + g.y);
        if let Some(cell) = buf.cell_mut(Position::new(x, y)) {
            let (r, gr, b) = g.color;
            cell.set_char(g.ch).set_fg(Color::Rgb(r, gr, b));
        }
    }

    if let Some(text) = arcade.banner(play.width, play.height) {
        let width = u16::try_from(text.width()).unwrap_or(u16::MAX);
        let rect = Rect {
            x: play.x + play.width.saturating_sub(width + 2) / 2,
            y: play.y + play.height / 2,
            width: (width + 2).min(play.width),
            height: 1,
        };
        frame.render_widget(Clear, rect);
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                format!(" {text} "),
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Rgb(255, 214, 120))
                    .add_modifier(Modifier::BOLD),
            ))),
            rect,
        );
    }

    // The screensaver has no controls to hint at — any key puts the UI back —
    // so it gets the whole screen, stars and nothing else.
    if arcade.is_screensaver() {
        return;
    }

    let footer = Rect {
        y: area.y + area.height - 1,
        height: 1,
        ..area
    };
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            arcade_footer_line(arcade, footer.width),
            Style::default().fg(Color::Indexed(245)),
        ))),
        footer,
    );
}

/// Draws one frame: output log, input line, and status bar.
///
/// `input` carries the prompt text with its cursor and selection.
/// `input` is `None` while the agent is busy (prefill/generation): the prompt
/// line renders empty and the cursor stays hidden until input is accepted again.
/// `view` is the scroll state; it is clamped in place to the scrollable range
/// and a jump-to-bottom hint is shown while it is pinned above the bottom.
/// `sub_label` names the sub-agent whose pane is being shown, adding the frame
/// title and the `ctrl+o: back to main` hint; `None` draws the main transcript.
#[allow(clippy::too_many_arguments)]
pub fn draw(
    frame: &mut Frame,
    log: &OutputLog,
    input: Option<InputState<'_>>,
    status: &str,
    view: &mut OutputView,
    selection: Option<ContentSelection>,
    tasks: &TaskView,
    sub_label: Option<&str>,
    roster: &RosterView,
) {
    let area = frame.area();
    let tw = input_text_width(area.width);
    let (output, input_row, status_row) = frame_rows(
        frame,
        area,
        input.is_some(),
        input.map_or(1, |s| input_height(s.text, tw)),
        tasks,
        roster,
    );

    render_output(frame, output, log, view, selection);
    // `Some` only while the sub-agent pane is the one on screen; the main
    // transcript draws exactly as before.
    if let Some(label) = sub_label {
        draw_sub_header(frame, output, label);
    }

    // Input line: hidden entirely (no prompt, no cursor) while the agent is busy.
    if let Some(input) = input {
        render_input(frame, input_row, input);
    } else {
        // No prompt on this frame: forget its rect so a stray click cannot
        // steer a cursor that is not on screen, and forget the caret so
        // `cursor::place` does not move the real one to a stale position.
        // The buddy stands on the rule above the prompt, so it goes too
        // (frames with a prompt are the idle repaint's to judge).
        set_input_rect(None);
        crate::cursor::set_caret(None);
        crate::buddy::hide();
    }

    // Status bar, reverse-styled across the full width, with a magenta bar.
    let status_style = Style::default()
        .bg(Color::Indexed(238))
        .fg(Color::Indexed(252));
    frame.render_widget(
        Paragraph::new(status_bar_lines(
            &with_remote_marker(status),
            anim_tick_ms(),
            status_style,
            tasks,
            input.is_none(),
        ))
        .style(status_style),
        status_row,
    );
    record_jobs_rect(frame.buffer_mut(), status_row);
    record_ctx_rect(frame.buffer_mut(), status_row);
    record_tasks_rect(frame.buffer_mut(), status_row);
    record_toks_rect(frame.buffer_mut(), status_row);
    record_camera_rect(frame.buffer_mut(), status_row);
    record_think_rect(frame.buffer_mut(), status_row);
    record_memory_rect(frame.buffer_mut(), status_row);
}

/// Draws one frame while an `ask` question (issue #34) is up: the output log
/// on top, the interactive question panel in the input region, and the status
/// bar below it. The panel is sized from the option count so it never overlaps
/// the status bar, and it coexists with the same layout the resting prompt uses.
pub fn draw_ask(
    frame: &mut Frame,
    log: &OutputLog,
    req: &crate::tools::ask::AskRequest,
    state: &crate::tools::ask::AskState,
    status: &str,
    view: &mut OutputView,
    tasks: &TaskView,
) {
    let area = frame.area();
    let panel_rows = crate::tools::ask::panel_rows(
        crate::tools::ask::question_lines(&req.question).len(),
        crate::tools::ask::rows(req).len(),
    )
    // Never let the panel eat the whole screen: leave at least one output row.
    .min(area.height.saturating_sub(2));
    let r = Layout::vertical([
        Constraint::Min(1),             // output
        Constraint::Length(panel_rows), // question panel
        Constraint::Length(1),          // status
    ])
    .split(area);
    render_output(frame, r[0], log, view, None);
    render_ask_panel(frame, r[1], req, state);

    let status_style = Style::default()
        .bg(Color::Indexed(238))
        .fg(Color::Indexed(252));
    frame.render_widget(
        Paragraph::new(status_bar_lines(
            &with_remote_marker(status),
            anim_tick_ms(),
            status_style,
            tasks,
            false,
        ))
        .style(status_style),
        r[2],
    );
    record_jobs_rect(frame.buffer_mut(), r[2]);
    record_ctx_rect(frame.buffer_mut(), r[2]);
    record_tasks_rect(frame.buffer_mut(), r[2]);
    record_toks_rect(frame.buffer_mut(), r[2]);
    record_camera_rect(frame.buffer_mut(), r[2]);
    record_think_rect(frame.buffer_mut(), r[2]);
    record_memory_rect(frame.buffer_mut(), r[2]);
}

/// Renders the question panel: a header chip and question, then the options as a
/// selectable list (arrow keys move, Enter accepts, Space toggles in multi
/// mode), and a key-hint footer. The highlighted row is reverse-styled; ticked
/// multi-select rows carry a checkbox.
fn render_ask_panel(
    frame: &mut Frame,
    area: Rect,
    req: &crate::tools::ask::AskRequest,
    state: &crate::tools::ask::AskState,
) {
    let mut lines: Vec<Line<'static>> = Vec::new();
    let bold = Style::default().add_modifier(Modifier::BOLD);
    // The header chip rides on the first question line; the rest are indented
    // to clear it, so a multi-line question reads as a block under the chip
    // rather than being flattened into one run-on line.
    let chip = format!(" {} ", req.header);
    let indent = " ".repeat(chip.chars().count() + 2);
    for (i, q) in crate::tools::ask::question_lines(&req.question)
        .into_iter()
        .enumerate()
    {
        let head = if i == 0 {
            Span::styled(
                chip.clone(),
                Style::default()
                    .bg(theme_accent())
                    .fg(Color::Black)
                    .add_modifier(Modifier::BOLD),
            )
        } else {
            Span::raw(indent.clone())
        };
        let mut spans = vec![head];
        if i == 0 {
            spans.push(Span::raw("  "));
        }
        spans.push(Span::styled(q.to_string(), bold));
        lines.push(Line::from(spans));
    }
    lines.push(Line::raw(String::new()));
    for (i, opt) in crate::tools::ask::rows(req).iter().enumerate() {
        let is_cursor = i == state.cursor;
        let ticked = state.selected.get(i).copied().unwrap_or(false);
        // The chat escape hatch is not tickable, so it keeps the single-select
        // cursor marker even in a multi-select panel.
        let marker = if req.multi && !state.is_chat_row(i) {
            if ticked { "[x] " } else { "[ ] " }
        } else if is_cursor {
            "> "
        } else {
            "  "
        };
        let mut style = Style::default();
        if is_cursor {
            style = style.fg(theme_accent()).add_modifier(Modifier::BOLD);
        }
        let mut spans = vec![Span::styled(format!("{marker}{}", opt.label), style)];
        if !opt.description.is_empty() {
            spans.push(Span::styled(
                format!("  — {}", opt.description),
                Style::default().fg(Color::Indexed(245)),
            ));
        }
        lines.push(Line::from(spans));
    }
    let hint = if req.multi {
        "↑/↓ move · Space toggle · Enter accept · Esc decline"
    } else {
        "↑/↓ move · Enter accept · Esc decline"
    };
    lines.push(Line::from(Span::styled(
        hint.to_string(),
        Style::default().fg(Color::Indexed(238)),
    )));
    frame.render_widget(Paragraph::new(lines), area);
}

/// Renders a scrollback log into `area`, clamping `view` to the scrollable
/// range and following the newest output unless the user has scrolled back.
fn render_output(
    frame: &mut Frame,
    area: Rect,
    log: &OutputLog,
    view: &mut OutputView,
    selection: Option<ContentSelection>,
) {
    let width = area.width.max(1);
    // Exact wrapped-line count from ratatui itself (a char-packing estimate
    // undercounts word-wrapped rows, leaving the view unable to reach the
    // bottom), but summed from the log's per-line cache: measuring the whole
    // text every frame made frame cost — and so mouse-drag latency — grow
    // with the length of the conversation.
    let total = log.total_rows(width);
    let max_top = total.saturating_sub(area.height as usize);
    let top = match *view {
        OutputView::Following { .. } => {
            *view = OutputView::Following { last_top: max_top };
            max_top
        }
        OutputView::Scrolled { top, .. } if top >= max_top => {
            *view = OutputView::Following { last_top: max_top };
            max_top
        }
        OutputView::Scrolled { top, .. } => top,
    };
    let following = view.is_following();
    // Following the tail with nothing selected, the text makes room for the
    // buddy and claims the box; otherwise the buddy sits the frame out.
    // Scrolled back the rows beside it hold arbitrary text, and a selection
    // maps screen rows to content rows assuming one width throughout.
    let room = crate::buddy::room_wanted(last_output_rect())
        .filter(|_| following && selection.is_none())
        .filter(|&at| render_around(frame, area, log, at));
    if let Some(at) = room {
        crate::buddy::claim(at);
    } else {
        // Skip whole lines above the viewport so the `u16` scroll stays small.
        let (text, scroll) = log.window(width, top, area.height);
        let para = Paragraph::new(text)
            .wrap(Wrap { trim: false })
            .scroll((scroll, 0));
        frame.render_widget(para, area);
    }
    if let OutputView::Scrolled { jump_hint_rect, .. } = view {
        *jump_hint_rect = draw_jump_hint(frame, area);
    }
    // Project the content-space selection onto the (post-clamp) viewport.
    if let Some(sel) = selection.and_then(|s| selection_screen(s, top, area.height)) {
        highlight_selection(frame.buffer_mut(), area, sel);
    }
}

/// Narrowest column [`render_around`] wraps text into beside the buddy; a
/// pane that would leave less does not make room, and the buddy sits out.
const AROUND_MIN_COLS: u16 = 16;

/// Renders the tail of `log` into `area` so that no text lands in `at`, a box
/// standing on the bottom of `area`: the rows beside it wrap at the columns
/// left of it, less a column of space. `false`, with nothing drawn, when the
/// box is not where that works or leaves too narrow a column.
fn render_around(frame: &mut Frame, area: Rect, log: &OutputLog, at: Rect) -> bool {
    let inside = at.left() > area.left()
        && at.right() <= area.right()
        && at.top() >= area.top()
        && at.bottom() == area.bottom();
    let narrow = at.left().saturating_sub(area.left() + 1);
    if !inside || narrow < AROUND_MIN_COLS {
        return false;
    }
    let width = area.width.max(1);
    let wrapped = log.wrap_around(width, narrow, area.height, at.height);
    let pane = usize::from(area.height);
    // Bottom-anchored once the text fills the pane, as `render_output`
    // follows it; top-anchored, with the column right under the rest, before.
    let (above_rows, column_rows) = if wrapped.above + wrapped.below >= pane {
        let column = wrapped.below.min(pane);
        (pane - column, column)
    } else {
        (wrapped.above, wrapped.below)
    };
    let to_u16 = |n: usize| u16::try_from(n).unwrap_or(u16::MAX);
    if above_rows > 0 {
        let rows = to_u16(above_rows);
        let (text, scroll) = log.window(width, wrapped.above - above_rows, rows);
        frame.render_widget(
            Paragraph::new(text)
                .wrap(Wrap { trim: false })
                .scroll((scroll, 0)),
            Rect::new(area.x, area.y, width, rows),
        );
    }
    if column_rows > 0 {
        frame.render_widget(
            Paragraph::new(wrapped.column)
                .wrap(Wrap { trim: false })
                .scroll((to_u16(wrapped.below - column_rows), 0)),
            Rect::new(
                area.x,
                area.y + to_u16(above_rows),
                narrow,
                to_u16(column_rows),
            ),
        );
    }
    true
}

/// Draws one frame with the output area split into two columns: the main
/// conversation (60%) on the left and the live `/btw` side answer (40%) on
/// the right, separated by a labelled left border. The input line and status
/// bar span the full width below, as in [`draw`]. Used while a `/btw` panel
/// is active; pressing Esc cancels the side answer and returns to [`draw`].
#[allow(clippy::too_many_arguments)]
pub fn draw_btw_split(
    frame: &mut Frame,
    log: &OutputLog,
    btw_log: &OutputLog,
    btw_view: &mut OutputView,
    input: Option<InputState<'_>>,
    status: &str,
    view: &mut OutputView,
    tasks: &TaskView,
    roster: &RosterView,
) {
    use ratatui::widgets::{Block, Borders};

    let area = frame.area();
    let tw = input_text_width(area.width);
    let (output, input_row, status_row) = frame_rows(
        frame,
        area,
        input.is_some(),
        input.map_or(1, |s| input_height(s.text, tw)),
        tasks,
        roster,
    );
    let cols =
        Layout::horizontal([Constraint::Percentage(60), Constraint::Percentage(40)]).split(output);

    render_output(frame, cols[0], log, view, None);

    // The btw panel: a left border acts as the vertical separator and carries
    // a "btw · Esc closes" title; the answer streams inside.
    let block = Block::default()
        .borders(Borders::LEFT)
        .border_style(Style::default().fg(Color::Indexed(238)))
        .title(Span::styled(
            " btw · Esc closes ",
            Style::default()
                .fg(theme_accent())
                .add_modifier(Modifier::BOLD),
        ));
    let inner = block.inner(cols[1]);
    frame.render_widget(block, cols[1]);
    render_output(frame, inner, btw_log, btw_view, None);

    // Input line and status bar span the full width, identical to `draw`.
    if let Some(input) = input {
        render_input(frame, input_row, input);
    } else {
        // No prompt on this frame: forget its rect so a stray click cannot
        // steer a cursor that is not on screen, and forget the caret so
        // `cursor::place` does not move the real one to a stale position.
        // The buddy stands on the rule above the prompt, so it goes too
        // (frames with a prompt are the idle repaint's to judge).
        set_input_rect(None);
        crate::cursor::set_caret(None);
        crate::buddy::hide();
    }
    let status_style = Style::default()
        .bg(Color::Indexed(238))
        .fg(Color::Indexed(252));
    frame.render_widget(
        Paragraph::new(status_bar_lines(
            &with_remote_marker(status),
            anim_tick_ms(),
            status_style,
            tasks,
            input.is_none(),
        ))
        .style(status_style),
        status_row,
    );
    record_jobs_rect(frame.buffer_mut(), status_row);
    record_ctx_rect(frame.buffer_mut(), status_row);
    record_tasks_rect(frame.buffer_mut(), status_row);
    record_toks_rect(frame.buffer_mut(), status_row);
    record_camera_rect(frame.buffer_mut(), status_row);
    record_think_rect(frame.buffer_mut(), status_row);
    record_memory_rect(frame.buffer_mut(), status_row);
}

/// Overlays the sub-agent pane's identity on the output area's top row: the
/// frame title `[sub-agent: <label>]` on the left and the `ctrl+o: back to
/// main` hint on the right. Drawn as an overlay (like [`draw_jump_hint`])
/// rather than as a bordered block so the output area keeps its geometry —
/// scroll math and mouse hit-testing map screen rows to content rows directly,
/// and a consumed border row would shift both by one. Persistent while the
/// pane is on screen, so a user who has scrolled past the one-shot signpost
/// can still see the way back.
fn draw_sub_header(frame: &mut Frame, area: Rect, label: &str) {
    const HINT: &str = " Esc: back to main ";
    if area.height == 0 {
        return;
    }
    let title = format!(" [sub-agent: {label}] ");
    let title_width = u16::try_from(title.chars().count()).unwrap_or(u16::MAX);
    let bar = Style::default()
        .bg(Color::Indexed(238))
        .fg(Color::Indexed(252));
    if area.width >= title_width {
        frame.render_widget(
            Paragraph::new(Span::styled(
                title,
                bar.fg(theme_accent()).add_modifier(Modifier::BOLD),
            )),
            Rect::new(area.x, area.y, title_width, 1),
        );
    }
    let hint_width = u16::try_from(HINT.chars().count()).unwrap_or(u16::MAX);
    // Only when both fit side by side: a truncated hint reads as noise.
    if area.width >= title_width.saturating_add(hint_width) {
        frame.render_widget(
            Paragraph::new(Span::styled(HINT, bar)),
            Rect::new(area.right() - hint_width, area.y, hint_width, 1),
        );
    }
}

/// Overlays the jump-to-bottom affordance on the output area's bottom-right
/// corner while the view is pinned above the newest output. Returns the screen
/// rect it drew (so the mouse handler can make it clickable), or `None` when
/// the area is too small to show the hint.
fn draw_jump_hint(frame: &mut Frame, area: Rect) -> Option<Rect> {
    const HINT: &str = " ↓ End/click: jump to bottom ";
    let hint_width = u16::try_from(HINT.chars().count()).unwrap_or(u16::MAX);
    if area.width < hint_width || area.height == 0 {
        return None;
    }
    let rect = Rect::new(area.right() - hint_width, area.bottom() - 1, hint_width, 1);
    let style = Style::default()
        .bg(Color::Indexed(238))
        .fg(Color::Indexed(252))
        .add_modifier(Modifier::BOLD);
    frame.render_widget(Paragraph::new(Span::styled(HINT, style)), rect);
    Some(rect)
}

/// Milliseconds off the shared 20 Hz animation clock, driving the shimmer
/// sweep. Returns `0` (a frozen, static render) when reduced motion is active,
/// so every effect collapses to its fallback from one branch point.
fn anim_tick_ms() -> u64 {
    crate::anim::clock_ms().unwrap_or(0)
}

/// Pushes the accent word with a shimmer: a graded highlight sweeps across the
/// word over a cycle of word width + 20 columns, so the highlight rests
/// off-text between sweeps.
///
/// Which way it travels and how fast come from `anim`, not from this function:
/// [`crate::anim::VerbAnim::Sweep`] carries the direction and the milliseconds
/// per column, so the prefill verb can run fast and left-to-right while
/// generation keeps the slower right-to-left sweep.
///
/// Each column inside the window takes its own shade from
/// [`crate::status::SHIMMER_RAMP`] by distance from the center — brightest in
/// the middle, easing back into the theme color at the edges — so the sweep
/// looks like light travelling over the word rather than a white block sliding
/// along it.
fn push_shimmered(
    spans: &mut Vec<Span<'static>>,
    word: &str,
    tick_ms: u64,
    theme: Style,
    shimmer: Option<crate::profile::Shimmer>,
    anim: crate::anim::VerbAnim,
) {
    // Without a profile the word rests in the theme accent and the built-in
    // ramp sweeps it. With one, the word rests in the profile's `secondary`
    // and its accent is what travels, so the resting style changes too — the
    // sweep is the accent moving over the secondary, not the other way round.
    let (ramp, theme) = match shimmer {
        None => (crate::status::SHIMMER_RAMP, theme),
        Some(s) => (
            s.ramp,
            theme.fg(Color::Indexed(crate::anim::cube_index_rgb(s.rest))),
        ),
    };
    // The flash paints every column alike, so it never builds a window and
    // never walks the ramp: it interpolates the resting colour toward the
    // ramp's brightest shade and pushes the word as one span.
    if let crate::anim::VerbAnim::Flash { period_ms } = anim {
        let rest = shimmer.map_or_else(
            || crate::anim::indexed_to_rgb(crate::status::THEME_COLOR),
            |s| s.rest,
        );
        let bright = crate::anim::indexed_to_rgb(ramp[ramp.len() - 1]);
        // The shared clock reports 0 under reduced motion, and a sine sits at
        // its midpoint there: a permanently half-lit verb rather than a still
        // one. So the flag is checked here rather than inferred from the tick.
        let c = if crate::anim::reduced_motion() {
            rest
        } else {
            crate::anim::flash_color(rest, bright, tick_ms, period_ms)
        };
        spans.push(Span::styled(
            word.to_string(),
            theme.fg(Color::Indexed(crate::anim::cube_index_rgb(c))),
        ));
        return;
    }

    // A sweep's resting position clears the text by `SWEEP_HALF` (1) column,
    // but this highlight is `ramp.len() - 1` (2) columns wide either side, so a
    // frozen clock parks it *touching* the word and leaves an edge character
    // tinted. Reduced motion therefore renders flat here too, the same as the
    // flash arm above, rather than relying on the rest position to be clear.
    if crate::anim::reduced_motion() {
        spans.push(Span::styled(word.to_string(), theme));
        return;
    }

    let crate::anim::VerbAnim::Sweep { reverse, step_ms } = anim else {
        // The flash returned above; this makes the arm structurally impossible
        // rather than guarding it with a sentinel the loop would overflow on.
        return;
    };
    let half = i64::try_from(ramp.len().saturating_sub(1)).unwrap_or(0);
    // The sweep walks display columns, one grapheme at a time: stepping by
    // `char` would split an emoji's variation selector or ZWJ sequence across
    // two differently styled spans, which the terminal then draws as broken
    // glyphs, and would count a wide emoji as one column instead of two.
    let width = unicode_width::UnicodeWidthStr::width(word);
    // `sweep_window` supplies only the centre and the direction. Its own
    // `SWEEP_HALF` is 1, while the highlight here is as wide as the ramp is
    // deep (`ramp.len() - 1`, i.e. 2 either side), so the window's extent is
    // recovered from its centre rather than used directly, and
    // `sweep_contains` is deliberately not called.
    let (lo, hi) = crate::anim::sweep_window(width, tick_ms, step_ms, 20, reverse);
    let center = i64::midpoint(lo, hi);
    // One shade per column, then coalesce equal-styled neighbours so a sweep
    // costs a handful of spans rather than one per character.
    let mut runs: Vec<(String, Style)> = Vec::new();
    let mut next_col = 0usize;
    for g in unicode_segmentation::UnicodeSegmentation::graphemes(word, true) {
        let col = i64::try_from(next_col).unwrap_or(i64::MAX);
        next_col += unicode_width::UnicodeWidthStr::width(g);
        let dist = (col - center).abs();
        let style = if dist <= half {
            // dist 0 is the center, which takes the last (brightest) shade.
            let idx = ramp.len() - 1 - usize::try_from(dist).unwrap_or(0);
            theme.fg(Color::Indexed(ramp[idx]))
        } else {
            theme
        };
        match runs.last_mut() {
            Some((text, prev)) if *prev == style => text.push_str(g),
            _ => runs.push((g.to_string(), style)),
        }
    }
    for (text, style) in runs {
        spans.push(Span::styled(text, style));
    }
}

/// Pushes spans for `seg`, painting the accent word — `prefill` before the
/// bar, or the trailing-`…` spinner verb — in the theme color with the
/// shimmer animation sweeping across it.
/// Themes the leading directory segment across the status bar's two rows.
/// `prefix` looks like `"<path> | "` or `"<path> ⎇ <branch> | <origin> | "`; the
/// path and branch go to `first` (row one) in the theme green with the powerline
/// glyph plain, and the engine origin heads `spans` (row two).
fn push_dir_prefix(
    first: &mut Vec<Span<'static>>,
    spans: &mut Vec<Span<'static>>,
    prefix: &str,
    base: Style,
    theme: Style,
) {
    let glyph = crate::status::POWERLINE_BRANCH;
    // Trailing " | " separator that hands off to the "ctx …" body.
    let (segment, sep) = prefix
        .rfind(" | ")
        .map_or((prefix, ""), |i| (&prefix[..i], &prefix[i..]));
    // The engine origin is its own bar-separated segment after the path/branch,
    // and stays plain so it never reads as part of the branch name. Peel it here
    // for the same reason the think segment is peeled: `rfind` above lands on the
    // separator *before* the origin, not the one before the body.
    let origin = crate::status::engine_origin_label();
    let (segment, origin) = match segment.strip_suffix(origin.as_str()) {
        Some(head) => {
            let head = head.trim_end();
            let head = head.strip_suffix('|').map_or(head, str::trim_end);
            if head.is_empty() {
                ("", origin.clone())
            } else {
                (head, format!(" | {origin}"))
            }
        }
        None => (segment, String::new()),
    };
    // The shutter is the last segment of row one, between the tree it snapshots
    // and the origin already peeled above. Peel it so it keeps the bar's own
    // style instead of being painted as part of the branch or the git stat.
    let camera = crate::status::CAMERA_MARK;
    let (segment, shutter) = match segment.trim_end().strip_suffix(camera) {
        Some(head) => {
            let head = head.trim_end();
            (head.strip_suffix('|').map_or(head, str::trim_end), camera)
        }
        None => (segment, ""),
    };
    if let Some(gi) = segment.find(glyph) {
        let path = segment[..gi].trim_end();
        let tail = segment[gi + glyph.len_utf8()..].trim();
        // The git stat segment trails the branch; peel it so its counts keep
        // their own colors instead of being painted as part of the name.
        let mark = crate::status::GIT_STAT_MARK;
        let (branch, stat) = match tail.find(mark) {
            Some(si) => {
                // Drop the bar-separator itself: it is pushed back below in the
                // plain style, like the powerline glyph before it.
                let head = tail[..si].trim_end();
                (
                    head.strip_suffix('|').map_or(head, str::trim_end),
                    tail[si..].trim(),
                )
            }
            None => (tail, ""),
        };
        first.push(Span::styled(path.to_string(), theme));
        first.push(Span::styled(format!(" {glyph} "), base));
        first.push(Span::styled(branch.to_string(), theme));
        if !stat.is_empty() {
            first.push(Span::styled(" | ".to_string(), base));
            push_git_stat(first, stat, base);
        }
    } else if !segment.trim_end().is_empty() {
        first.push(Span::styled(segment.trim_end().to_string(), theme));
    }
    if !shutter.is_empty() {
        if !first.is_empty() {
            first.push(Span::styled(" | ".to_string(), base));
        }
        first.push(Span::styled(shutter.to_string(), base));
    }
    // The origin heads the *second* row rather than trailing the first: row one
    // answers "which tree am I in", and only that, so it stays readable at a
    // glance while everything volatile lives below it.
    if !origin.is_empty() {
        spans.push(Span::styled(
            origin.trim_start_matches(" | ").to_owned(),
            base,
        ));
    }
    let _ = sep;
    if !spans.is_empty() {
        spans.push(Span::styled(" | ".to_string(), base));
    }
}

/// Pushes the git stat segment (`📄 3 · +12 -4`) with the added count in mint
/// and the deleted count in magenta; the glyph, file count and center dot stay
/// in the bar's own style.
fn push_git_stat(spans: &mut Vec<Span<'static>>, stat: &str, base: Style) {
    let add = base
        .fg(Color::Indexed(crate::status::GIT_ADD_COLOR))
        .add_modifier(Modifier::BOLD);
    let del = base
        .fg(Color::Indexed(crate::status::GIT_DEL_COLOR))
        .add_modifier(Modifier::BOLD);
    for (i, word) in stat.split(' ').enumerate() {
        if i > 0 {
            spans.push(Span::styled(" ".to_string(), base));
        }
        let style = match word.chars().next() {
            Some('+') => add,
            Some('-') => del,
            _ => base,
        };
        spans.push(Span::styled(word.to_string(), style));
    }
}

/// Styles the plain progress text (`⠹ Verb… (stats)`) as a standalone output
/// line: the spinner verb shimmers in the theme green, the rest stays default.
/// Used to render the progress on a line below the output.
#[must_use]
pub fn progress_line(text: &str) -> Line<'static> {
    let base = Style::default();
    let theme = base.fg(theme_accent()).add_modifier(Modifier::BOLD);
    let mut spans = Vec::new();
    let anim = crate::status::verb_anim(crate::status::current_verb_phase());
    push_accented(&mut spans, text, anim_tick_ms(), base, theme, anim);
    Line::from(spans)
}

fn push_accented(
    spans: &mut Vec<Span<'static>>,
    seg: &str,
    tick_ms: u64,
    base: Style,
    theme: Style,
    anim: crate::anim::VerbAnim,
) {
    let range = seg
        .find("prefill")
        .map(|i| (i, i + "prefill".len()))
        .or_else(|| {
            seg.find('…')
                .map(|e| (verb_start(&seg[..e]), e + '…'.len_utf8()))
        });
    if let Some((start, end)) = range {
        spans.push(Span::styled(seg[..start].to_string(), base));
        push_shimmered(
            spans,
            &seg[start..end],
            tick_ms,
            theme,
            theme_shimmer(),
            anim,
        );
        spans.push(Span::styled(seg[end..].to_string(), base));
    } else {
        spans.push(Span::styled(seg.to_string(), base));
    }
}

/// Byte offset where the spinner verb begins in `head`, the text before its
/// `…`. The verb follows the throbber glyph and a space, and may itself hold
/// spaces or emoji ("Weighing souls…"), so the start is anchored on the
/// throbber rather than on the last space. Without a throbber there is no
/// such anchor, so it keeps the old one-word rule: the text after the last
/// space.
fn verb_start(head: &str) -> usize {
    if let Some((i, ch)) = head
        .char_indices()
        .rev()
        .find(|(_, c)| crate::anim::THROBBER_FRAMES.contains(c))
    {
        let after = i + ch.len_utf8();
        return after + usize::from(head[after..].starts_with(' '));
    }
    head.rfind(' ').map_or(0, |i| i + 1)
}

/// Appends a visible marker to the status text while `--ui-remote` is active.
///
/// A session that can be typed into from outside must say so on screen.
fn with_remote_marker(status: &str) -> std::borrow::Cow<'_, str> {
    if crate::uiremote::recording_enabled() {
        std::borrow::Cow::Owned(format!("{status} | remote"))
    } else {
        std::borrow::Cow::Borrowed(status)
    }
}

/// The compaction progress line, shown in place of the throbber/spinner-verb
/// segment pinned below the output while a compaction pass runs. Same slot, same
/// role: it is what the turn is doing right now.
#[must_use]
pub fn compact_progress_line(frac: f64) -> Line<'static> {
    Line::from(compact_slot_spans(frac, anim_tick_ms(), Style::default()))
}

/// Builds the compaction indicator: a flashing `compacting` label, then the
/// bar, then the percentage.
///
/// Only the *label* flashes. The bar and the percentage hold steady, because a
/// blinking progress bar reads as a glitch rather than as progress — and both
/// keep a fixed width, so the line does not reflow as the bar fills.
fn compact_slot_spans(frac: f64, tick_ms: u64, base: Style) -> Vec<Span<'static>> {
    let (filled, empty, pct) = crate::status::compact_bar(frac);
    let dim = base.fg(Color::Indexed(240));
    vec![
        Span::styled(
            "compacting ".to_string(),
            if crate::status::tool_blink_on(tick_ms) {
                base.fg(Color::Yellow).add_modifier(Modifier::BOLD)
            } else {
                dim
            },
        ),
        Span::styled(filled, base.add_modifier(Modifier::BOLD)),
        Span::styled(empty, dim),
        Span::styled(format!(" {pct}%"), base.add_modifier(Modifier::BOLD)),
    ]
}

/// Builds the status bar's two rows, coloring the progress bar's filled arrows
/// and the accent word (operation name or spinner verb) in the theme color.
///
/// Row one is the working directory and git branch, and nothing else: the answer
/// to "which tree am I in" holds still while the rest of the bar churns. Row two
/// carries everything volatile — engine origin, think level, context gauge,
/// progress or state, task counter, power suffix, remote marker — in the order
/// the single-row bar used.
///
/// The bar segment lives between `[` and `]`; `▶` cells render in the theme
/// color (military green) and `·` cells a dim gray.
/// Whether the rotating tip should render on its own indented line below the
/// status bar rather than in the tail slot. Only while the agent is working
/// (`input_hidden`), so the extra row never pushes a resting prompt around; and
/// only when nothing else owns the tail (no running tool, no flash) and a tip
/// is actually within its visibility window. `frame_rows` and
/// [`status_bar_lines`] both consult this so the reserved height and the
/// rendered lines agree.
fn tip_on_own_line(input_hidden: bool, tick_ms: u64) -> bool {
    input_hidden
        && crate::status::tool_activity().is_none()
        && crate::status::flash_tip().is_none()
        && !crate::status::rotating_tip(tick_ms).is_empty()
}

/// The status bar's two rows. The verb's animation follows the phase of the
/// most recent [`crate::status::prefill_label`] call.
///
/// The phase is read here and passed down rather than read deeper in, so
/// [`status_bar_lines_with`] stays a pure function of its arguments and the
/// tests never touch the global.
fn status_bar_lines(
    text: &str,
    tick_ms: u64,
    base: Style,
    tasks: &TaskView,
    input_hidden: bool,
) -> Vec<Line<'static>> {
    let anim = crate::status::verb_anim(crate::status::current_verb_phase());
    status_bar_lines_with(text, tick_ms, base, tasks, input_hidden, anim)
}

fn status_bar_lines_with(
    text: &str,
    tick_ms: u64,
    base: Style,
    tasks: &TaskView,
    input_hidden: bool,
    anim: crate::anim::VerbAnim,
) -> Vec<Line<'static>> {
    let theme = base
        .fg(Color::Indexed(crate::status::THEME_COLOR))
        .add_modifier(Modifier::BOLD);
    let mut spans = Vec::new();
    let mut first = Vec::new();
    // Peel the leading "<path> ⎇ <branch> | " directory segment onto row one and
    // theme the path and branch green; the powerline glyph and separators stay
    // plain.
    //
    // The boundary is the think segment when present, else the ctx gauge. It
    // cannot be the ctx gauge unconditionally: `push_dir_prefix` splits on the
    // *last* " | " it finds, so leaving "🧠 medium | " inside the prefix slice
    // would make the branch read "main | 🧠 medium".
    let think_mark = crate::status::THINK_MARK;
    let boundary = text
        .find(think_mark)
        .or_else(|| text.find("ctx "))
        .filter(|&i| i > 0);
    let mut text = if let Some(idx) = boundary {
        push_dir_prefix(&mut first, &mut spans, &text[..idx], base, theme);
        &text[idx..]
    } else {
        text
    };
    // The think segment is its own span: plain, like the ctx gauge and power
    // suffix it sits beside, and kept away from `push_accented`'s verb shimmer.
    // The brain is static: the expert-routing glyph that used to replace it
    // while the local engine worked now leads the window title instead, so the
    // bar holds still and the animation lives in one place.
    if text.starts_with(think_mark)
        && let Some(i) = text.find(" | ")
    {
        let segment = &text[..i];
        let rest = segment.strip_prefix(think_mark).unwrap_or(segment);
        // The level name is temperature-colored (`crate::status::think_color`).
        // The level is read back out of the rendered footer rather than threaded
        // in: `ThinkMode::parse` accepts the footer's own three-column spelling
        // for exactly this kind of round-trip. An unparseable segment (a level
        // this build does not know) simply stays plain.
        let level = crate::engine::ThinkMode::parse(rest).map_or(base, |m| {
            base.fg(Color::Indexed(crate::status::think_color(m)))
        });
        spans.push(Span::styled(think_mark.to_string(), base));
        spans.push(Span::styled(rest.to_string(), level));
        spans.push(Span::styled(" | ".to_string(), base));
        text = &text[i + " | ".len()..];
    }
    let text = text;
    let bar = text
        .find('[')
        .and_then(|open| text[open..].find(']').map(|i| (open, open + i)));
    if let Some((open, close)) = bar {
        push_accented(&mut spans, &text[..=open], tick_ms, base, theme, anim);
        for ch in text[open + 1..close].chars() {
            let style = match ch {
                '▶' => theme,
                '·' => base.fg(Color::Indexed(240)),
                _ => base,
            };
            spans.push(Span::styled(ch.to_string(), style));
        }
        spans.push(Span::styled(text[close..].to_string(), base));
    } else {
        push_accented(&mut spans, text, tick_ms, base, theme, anim);
    }
    // Task counter (issue #35): appended to the bracketed status region, themed
    // green while work is in flight and dim gray once the list is complete. An
    // empty list adds nothing.
    if let Some((done, total)) = tasks.counter() {
        let counter_style = if tasks.all_done() {
            base.fg(Color::Indexed(240))
        } else {
            theme
        };
        spans.push(Span::styled(" | ".to_string(), base));
        spans.push(Span::styled(
            format!("✓ Tasks: {done}/{total}"),
            counter_style,
        ));
    }
    // Tail notification slot. A running tool owns it for the whole run (no
    // timed window), shimmering off the animation clock, so nothing else shows
    // there until the tool finishes. Otherwise a transient "flash" (e.g. a copy
    // confirmation) takes over for its window; otherwise the rotating yellow
    // tip shows, changing every few seconds off the animation clock. On a
    // narrow terminal the line truncates and drops whichever tip is last.
    // Its own cell, ahead of the tool label: a spill happens *during* a tool
    // call, so anything that shares the tip's slot would be hidden behind the
    // running-tool label for exactly as long as it had to be visible.
    if let Some(mark) = crate::status::spill_segment() {
        spans.push(Span::styled(" | ".to_string(), base));
        spans.push(Span::styled(
            mark.to_string(),
            base.add_modifier(Modifier::BOLD),
        ));
    }
    if let Some(running) = crate::status::tool_activity() {
        spans.push(Span::styled(" | ".to_string(), base));
        if crate::status::tool_blink_on(tick_ms) {
            // The running-tool label is not the verb: it keeps the ordinary
            // sweep whatever the verb is doing.
            push_shimmered(
                &mut spans,
                &running,
                tick_ms,
                theme,
                theme_shimmer(),
                crate::anim::VerbAnim::Sweep {
                    reverse: false,
                    step_ms: crate::anim::SWEEP_SLOW_MS,
                },
            );
        } else {
            // Off half of the blink: same glyphs at the same width, dimmed, so
            // the label pulses without the line jittering around it.
            spans.push(Span::styled(running, base.fg(Color::Indexed(240))));
        }
    } else if let Some(flash) = crate::status::flash_tip() {
        spans.push(Span::styled(" | ".to_string(), base));
        spans.push(Span::styled(
            flash,
            base.fg(Color::Green).add_modifier(Modifier::BOLD),
        ));
    }
    // The rotating tip: appended to the tail at rest, or returned as its own
    // indented line while the agent works.
    let tip_line = place_rotating_tip(&mut spans, base, tick_ms, input_hidden);
    let mut lines = vec![Line::from(first), Line::from(spans)];
    if let Some(tip_line) = tip_line {
        lines.push(tip_line);
    }
    lines
}

/// Places the rotating tip. At rest it is pushed onto `spans` (the status
/// tail); while the agent works (`input_hidden`) it is returned as its own
/// indented `└` line below the progress row, matching the `└` continuations
/// used elsewhere. Yellow-bold either way. Returns `None` when a running tool
/// or a flash owns the tail, or no tip is within its visibility window.
fn place_rotating_tip(
    spans: &mut Vec<Span<'static>>,
    base: Style,
    tick_ms: u64,
    input_hidden: bool,
) -> Option<Line<'static>> {
    if crate::status::tool_activity().is_some() || crate::status::flash_tip().is_some() {
        return None;
    }
    let tip = crate::status::rotating_tip(tick_ms);
    if tip.is_empty() {
        return None;
    }
    let tip_span = Span::styled(
        format!("💡 {tip}"),
        base.fg(Color::Yellow).add_modifier(Modifier::BOLD),
    );
    if input_hidden {
        return Some(Line::from(vec![
            Span::styled("  └ ".to_string(), base.fg(Color::Indexed(240))),
            tip_span,
        ]));
    }
    spans.push(Span::styled(" | ".to_string(), base));
    spans.push(tip_span);
    None
}

#[cfg(test)]
mod tests {
    use super::SubPane;
    use unicode_width::UnicodeWidthStr;

    #[test]
    fn key_text_keeps_case_and_skips_chords_and_named_keys() {
        use super::{key_code_name, key_text};
        use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
        let k = |code, m| KeyEvent::new(code, m);
        assert_eq!(
            key_text(k(KeyCode::Char('A'), KeyModifiers::SHIFT)),
            Some('A')
        );
        assert_eq!(
            key_text(k(KeyCode::Char('a'), KeyModifiers::NONE)),
            Some('a')
        );
        assert_eq!(
            key_text(k(KeyCode::Char(' '), KeyModifiers::NONE)),
            Some(' ')
        );
        assert_eq!(key_text(k(KeyCode::Char('s'), KeyModifiers::CONTROL)), None);
        assert_eq!(key_text(k(KeyCode::Char('x'), KeyModifiers::ALT)), None);
        assert_eq!(key_text(k(KeyCode::Enter, KeyModifiers::NONE)), None);
        // The code stays exactly as before: games match on it.
        assert_eq!(
            key_code_name(k(KeyCode::Char('A'), KeyModifiers::SHIFT)),
            "a"
        );
    }

    /// The click box for the footer's jobs segment is the run between the
    /// ` | ` separators around the mark, and a frame without the mark clears it.
    #[test]
    fn jobs_rect_spans_the_segment_between_separators() {
        use ratatui::buffer::Buffer;
        use ratatui::layout::Rect;
        let area = Rect::new(0, 0, 40, 1);
        let text = "ctx 12% | ⧗ 2 jobs | idle";
        let mut buf = Buffer::empty(area);
        buf.set_string(0, 0, text, ratatui::style::Style::default());
        super::record_jobs_rect(&buf, area);
        // "ctx 12% | " is 10 cells; the segment "⧗ 2 jobs" is 8 cells.
        assert!(super::jobs_click(10, 0));
        assert!(super::jobs_click(17, 0));
        assert!(!super::jobs_click(9, 0), "the separator is not the segment");
        assert!(!super::jobs_click(18, 0));
        assert!(!super::jobs_click(12, 1), "wrong row");
        let quiet = Buffer::empty(area);
        super::record_jobs_rect(&quiet, area);
        assert!(!super::jobs_click(10, 0), "no mark, no hit box");
    }

    /// The chart glyph gets its own segment-wide click box, so a press
    /// anywhere in the throughput segment opens `/toks`.
    #[test]
    fn toks_rect_spans_the_chart_segment() {
        use ratatui::buffer::Buffer;
        use ratatui::layout::Rect;
        let area = Rect::new(0, 0, 40, 1);
        let text = format!("ctx 12% | {} | idle", crate::status::toks_segment());
        let mut buf = Buffer::empty(area);
        buf.set_string(0, 0, &text, ratatui::style::Style::default());
        super::record_toks_rect(&buf, area);
        // "ctx 12% | " is 10 cells; the wide glyph spans the next two.
        assert!(super::toks_click(10, 0), "the glyph itself");
        assert!(!super::toks_click(9, 0), "the separator is not the segment");
        assert!(!super::toks_click(12, 0), "past the segment");
        assert!(!super::toks_click(10, 1), "wrong row");
        let quiet = Buffer::empty(area);
        super::record_toks_rect(&quiet, area);
        assert!(!super::toks_click(10, 0), "no glyph, no hit box");
    }

    /// The memory marks get a segment-wide click box, so a press on any
    /// `✍️` opens the memory panel.
    #[test]
    fn memory_rect_spans_the_memory_segment() {
        use ratatui::buffer::Buffer;
        use ratatui::layout::Rect;
        let area = Rect::new(0, 0, 40, 1);
        let marks = crate::status::MEMORY_MARK.repeat(2);
        let text = format!("ctx 12% | {marks} | idle");
        let mut buf = Buffer::empty(area);
        buf.set_string(0, 0, &text, ratatui::style::Style::default());
        super::record_memory_rect(&buf, area);
        // "ctx 12% | " is 10 cells; each mark is one grapheme.
        assert!(super::memory_click(10, 0), "the first mark");
        assert!(
            !super::memory_click(9, 0),
            "the separator is not the segment"
        );
        assert!(!super::memory_click(10, 1), "wrong row");
        let quiet = Buffer::empty(area);
        super::record_memory_rect(&quiet, area);
        assert!(!super::memory_click(10, 0), "no mark, no hit box");
    }

    /// The camera gets its own segment-wide click box on the dir-prefix row,
    /// so a press on the shutter writes a `/repro`.
    #[test]
    fn camera_rect_spans_the_shutter_segment() {
        use ratatui::buffer::Buffer;
        use ratatui::layout::Rect;
        let area = Rect::new(0, 0, 40, 1);
        let text = format!("~/p \u{e0a0} main | {} | ds4", crate::status::CAMERA_MARK);
        let mut buf = Buffer::empty(area);
        buf.set_string(0, 0, &text, ratatui::style::Style::default());
        super::record_camera_rect(&buf, area);
        // "~/p \u{e0a0} main | " is 13 cells; the wide glyph spans the next two.
        assert!(super::camera_click(13, 0), "the glyph itself");
        assert!(
            !super::camera_click(12, 0),
            "the separator is not the segment"
        );
        assert!(!super::camera_click(15, 0), "past the segment");
        assert!(!super::camera_click(13, 1), "wrong row");
        let quiet = Buffer::empty(area);
        super::record_camera_rect(&quiet, area);
        assert!(!super::camera_click(13, 0), "no glyph, no hit box");
    }

    /// `THINK_RECT` is one process-wide slot, so the two tests that record
    /// into it must not overlap.
    static THINK_RECT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// The brain gets its own segment-wide click box, so a press anywhere in
    /// the think segment flips `showThinking`.
    #[test]
    fn think_rect_spans_the_brain_segment() {
        use ratatui::buffer::Buffer;
        use ratatui::layout::Rect;
        let _g = THINK_RECT_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let area = Rect::new(0, 0, 40, 1);
        let text = format!("~/p | {} med | ctx 12%", crate::status::THINK_MARK);
        let mut buf = Buffer::empty(area);
        buf.set_string(0, 0, &text, ratatui::style::Style::default());
        super::record_think_rect(&buf, area);
        // "~/p | " is 6 cells; the wide glyph spans the next two, then " med".
        assert!(super::think_click(6, 0), "the glyph itself");
        assert!(super::think_click(10, 0), "through the level label");
        assert!(
            !super::think_click(5, 0),
            "the separator is not the segment"
        );
        assert!(!super::think_click(12, 0), "past the segment");
        assert!(!super::think_click(6, 1), "wrong row");
        let quiet = Buffer::empty(area);
        super::record_think_rect(&quiet, area);
        assert!(!super::think_click(6, 0), "no glyph, no hit box");
    }

    /// The case a column computed from the source text gets wrong: everything
    /// left of the brain changes width (a longer path, a git stat segment, a
    /// different think level), and the hit box still lands on the brain
    /// because it is read back out of the drawn buffer.
    #[test]
    fn think_rect_follows_the_segments_left_of_it() {
        use ratatui::buffer::Buffer;
        use ratatui::layout::Rect;
        let _g = THINK_RECT_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let area = Rect::new(0, 0, 60, 1);
        for (prefix, level) in [
            ("~/p | ", "med"),
            ("~/plank \u{e0a0} main | ", "hi"),
            (
                &format!(
                    "~/plank \u{e0a0} main | {} 3 | ",
                    crate::status::GIT_STAT_MARK
                ),
                "off",
            ),
        ] {
            let mut buf = Buffer::empty(area);
            let text = format!("{prefix}{} {level} | ctx 12%", crate::status::THINK_MARK);
            buf.set_string(0, 0, &text, ratatui::style::Style::default());
            super::record_think_rect(&buf, area);
            // Where the brain actually landed, measured the way the bar
            // measures: display columns, so the wide glyphs in the prefix
            // count for two.
            let at = u16::try_from(crate::status::visible_width(prefix)).unwrap();
            assert!(super::think_click(at, 0), "brain at {at} for {text:?}");
            assert!(
                super::think_click(at + u16::try_from(level.len()).unwrap() + 2, 0),
                "level end for {text:?}"
            );
            assert!(
                !super::think_click(at.saturating_sub(1), 0),
                "the separator before the brain for {text:?}"
            );
            assert!(
                !super::think_click(at + u16::try_from(level.len()).unwrap() + 3, 0),
                "the separator after the level for {text:?}"
            );
        }
    }

    /// The ctx gauge gets the same segment-wide click box, and its anchor is
    /// the whole `ctx <digits>%` shape: a directory or branch name that merely
    /// contains the three letters must not claim the box.
    #[test]
    fn ctx_rect_spans_the_gauge_and_ignores_lookalike_text() {
        use ratatui::buffer::Buffer;
        use ratatui::layout::Rect;
        let area = Rect::new(0, 0, 40, 1);
        // The leading `ctx ` here is followed by a letter, not a digit.
        let text = "my ctx dir | ctx 12% | idle";
        let mut buf = Buffer::empty(area);
        buf.set_string(0, 0, text, ratatui::style::Style::default());
        super::record_ctx_rect(&buf, area);
        assert!(super::ctx_click(13, 0), "the gauge itself");
        assert!(super::ctx_click(19, 0), "through the percent sign");
        assert!(
            !super::ctx_click(5, 0),
            "the lookalike text must not be the hit box"
        );
        assert!(!super::ctx_click(12, 0), "the separator is not the segment");
        assert!(!super::ctx_click(20, 0));
        assert!(!super::ctx_click(13, 1), "wrong row");
        let quiet = Buffer::empty(area);
        super::record_ctx_rect(&quiet, area);
        assert!(!super::ctx_click(13, 0), "no gauge, no hit box");
    }

    /// The task counter gets the same segment-wide click box, anchored on the
    /// literal `Tasks:` so a directory named after tasks cannot claim it, and
    /// forgotten on a frame whose list is empty.
    #[test]
    fn tasks_rect_spans_the_counter_and_ignores_lookalike_text() {
        use ratatui::buffer::Buffer;
        use ratatui::layout::Rect;
        let area = Rect::new(0, 0, 40, 1);
        let text = "my tasks | idle | ✓ Tasks: 4/8 | tip";
        let mut buf = Buffer::empty(area);
        buf.set_string(0, 0, text, ratatui::style::Style::default());
        super::record_tasks_rect(&buf, area);
        assert!(super::tasks_click(18, 0), "the check mark");
        assert!(super::tasks_click(22, 0), "the label");
        assert!(super::tasks_click(29, 0), "through the tally");
        assert!(
            !super::tasks_click(3, 0),
            "the lookalike text is not the box"
        );
        assert!(
            !super::tasks_click(17, 0),
            "the separator is not the segment"
        );
        assert!(!super::tasks_click(30, 0));
        assert!(!super::tasks_click(22, 1), "wrong row");
        let quiet = Buffer::empty(area);
        super::record_tasks_rect(&quiet, area);
        assert!(!super::tasks_click(22, 0), "no counter, no hit box");
    }

    /// A `Line` renders an embedded `\n` as nothing, so a multi-line system
    /// message (the bare `/steer` listing) must become one log line per line.
    #[test]
    fn a_multi_line_system_message_keeps_its_line_breaks() {
        use super::{Line, OutputLog};
        let mut log = OutputLog::new();
        log.push_plain("steering: off\ndirections for this model:\n    abliterated\n");
        log.push_dim("a\nb");
        let rows: Vec<String> = log.to_text().lines.iter().map(Line::to_string).collect();
        assert_eq!(
            rows,
            vec![
                "steering: off",
                "directions for this model:",
                "    abliterated",
                "a",
                "b"
            ]
        );
    }

    /// A failed turn's error is the one log line that must not read as
    /// ordinary output.
    #[test]
    fn an_error_line_is_red() {
        use super::{Color, OutputLog};
        let mut log = OutputLog::new();
        log.push_error("plank: provider request failed (HTTP 429): slow down");
        let text = log.to_text();
        let span = &text.lines[0].spans[0];
        assert_eq!(span.style.fg, Some(Color::Red));
        assert!(span.content.contains("HTTP 429"));
    }

    #[test]
    fn a_skill_load_shows_a_green_bullet_and_an_indented_status() {
        use super::{Line, OutputLog, theme_accent};
        let mut log = OutputLog::new();
        log.push_skill_loaded("superpowers:brainstorming");
        let rows: Vec<String> = log.to_text().lines.iter().map(Line::to_string).collect();
        assert_eq!(
            rows,
            vec![
                "● Skill(superpowers:brainstorming)",
                "  └ Successfully loaded skill",
                "",
            ]
        );
        assert_eq!(log.lines[0].spans[0].style.fg, Some(theme_accent()));
    }

    #[test]
    fn continuation_rows_hang_two_columns_under_the_bullet() {
        use super::{Line, OutputLog};
        use crate::viz::RenderSink;
        let mut log = OutputLog::new();
        log.visible_text("one\n\ntwo");
        log.flush_md();
        let rows: Vec<String> = log.to_text().lines.iter().map(Line::to_string).collect();
        assert_eq!(rows[0], "● one", "{rows:?}");
        assert!(rows.iter().skip(1).any(|r| r == "  two"), "{rows:?}");
        assert!(
            rows.iter().any(String::is_empty),
            "blank rows carry no indent: {rows:?}"
        );
    }

    #[test]
    fn a_generation_does_not_open_with_a_blank_row() {
        use super::{Line, OutputLog};
        use crate::viz::RenderSink;
        // The observed bug: every generation after a prefill committed an
        // empty line above its first word, because the model opens its answer
        // with the newline that ended its thinking.
        let rows = |log: &OutputLog| -> Vec<String> {
            log.to_text().lines.iter().map(Line::to_string).collect()
        };
        let mut log = OutputLog::new();
        log.push_plain("previous line");
        log.visible_text("\n\nHello");
        log.visible_text(" world");
        log.flush_md();
        assert_eq!(rows(&log), vec!["previous line", "● Hello world"]);

        // Newlines *within* a segment are the model's paragraphing and stay.
        let mut log = OutputLog::new();
        log.visible_text("one\n\ntwo");
        log.flush_md();
        let r = rows(&log);
        assert!(r.len() > 1 && r[0] == "● one", "{r:?}");

        // A chunk that is nothing but newlines opens no segment at all.
        let mut log = OutputLog::new();
        log.visible_text("\n");
        log.flush_md();
        assert_eq!(log.to_text().lines, [] as [ratatui::prelude::Line<'_>; 0]);
    }

    #[test]
    fn frame_mouse_events_map_and_clamp() {
        use ratatui::crossterm::event::{KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
        let ev = |kind, column, row| MouseEvent {
            kind,
            column,
            row,
            modifiers: KeyModifiers::NONE,
        };

        let m = super::frame_mouse_event(&ev(MouseEventKind::Moved, 5, 3), 40, 12).unwrap();
        assert_eq!((m.kind, m.x, m.y, m.w, m.h), ("move", 5, 3, 40, 12));

        for (kind, name) in [
            (MouseEventKind::Down(MouseButton::Left), "down"),
            (MouseEventKind::Up(MouseButton::Left), "up"),
            (MouseEventKind::Drag(MouseButton::Left), "drag"),
            (MouseEventKind::ScrollUp, "scroll_up"),
            (MouseEventKind::ScrollDown, "scroll_down"),
        ] {
            let m = super::frame_mouse_event(&ev(kind, 1, 1), 40, 12).unwrap();
            assert_eq!(m.kind, name);
        }

        // Noise a component has no use for is dropped rather than delivered.
        assert!(
            super::frame_mouse_event(&ev(MouseEventKind::Down(MouseButton::Right), 1, 1), 40, 12)
                .is_none()
        );

        // A drag that left the window reports the edge: a paddle tracking the
        // pointer must not be handed a coordinate outside its own frame.
        let m =
            super::frame_mouse_event(&ev(MouseEventKind::Drag(MouseButton::Left), 99, 99), 40, 12)
                .unwrap();
        assert_eq!((m.x, m.y), (39, 11));
    }

    #[test]
    fn a_run_opens_a_row_and_selection_needs_one() {
        let mut pane = SubPane::default();
        // Nothing has run yet: there is nothing to select.
        assert!(!pane.move_cursor(-1, 0));
        assert!(!pane.is_active());

        pane.begin("research".to_string(), "", 0);
        assert_eq!(pane.label(), Some("research"));
        assert!(pane.running());
        pane.current_log_mut().unwrap().push_plain("first output");
        let after_first = pane.runs[0].log.line_count();
        assert!(after_first > 0);

        pane.end(1);
        assert!(!pane.running());
        // The finished run stays readable.
        assert_eq!(pane.runs[0].log.line_count(), after_first);

        // A second run gets its own row and its own empty buffer; the first is
        // still there to go back to (the point of the roster).
        pane.begin("other".to_string(), "", 2);
        assert_eq!(pane.runs.len(), 2);
        assert_eq!(pane.runs[1].log.line_count(), 0);
        assert_eq!(pane.label(), Some("other"));
        assert_eq!(pane.runs[0].log.line_count(), after_first);
    }

    #[test]
    fn each_run_gets_a_fresh_scroll_view_of_its_own() {
        let mut pane = SubPane::default();
        pane.begin("first".to_string(), "", 0);
        pane.current_log_mut().unwrap().push_plain("a long run");
        // The user scrolled up through the first run's output.
        pane.runs[0].view.scroll_to(42);

        // The new run starts at the top in follow mode, and does not inherit
        // the position the user left the previous one at.
        pane.begin("second".to_string(), "", 1);
        assert_eq!(pane.runs[1].view.top(), 0);
        assert!(pane.runs[1].view.is_following());
        assert_eq!(pane.runs[0].view.top(), 42, "the first run keeps its place");
    }

    #[test]
    fn sub_start_and_end_never_clobber_an_adopted_run() {
        // A `/subagent` turn owns the pane (`adopt_turn`). The model inside it
        // may still call the `agent` tool, which emits SubStart/SubEnd; those
        // must not clear the buffer, steal the label, or mark the outer run
        // finished while it is still streaming.
        let mut pane = SubPane::default();
        pane.begin("reviewer".to_string(), "", 0);
        pane.adopt_turn = true;
        pane.current_log_mut().unwrap().push_plain("outer output");
        let before = pane.runs[0].log.line_count();

        pane.on_sub_start("nested".to_string(), "", 100);
        assert_eq!(pane.runs.len(), 1, "no row opened for the nested call");
        assert_eq!(pane.label(), Some("reviewer"), "label kept");
        assert_eq!(pane.runs[0].log.line_count(), before, "buffer not cleared");
        assert!(pane.running(), "outer run still running");

        pane.current_log_mut().unwrap().push_plain("more output");
        pane.on_sub_end(200);
        assert!(pane.running(), "inner SubEnd must not end the outer run");
        assert_eq!(pane.runs[0].log.line_count(), before + 1);

        // Outside an adopted run the events do their normal work: a *new* agent
        // gets its own row, and its own buffer, beside the first.
        pane.adopt_turn = false;
        pane.on_sub_start("nested".to_string(), "", 300);
        assert_eq!(pane.runs.len(), 2);
        assert_eq!(pane.label(), Some("nested"));
        assert_eq!(pane.runs[1].log.line_count(), 0, "its own empty buffer");
        assert_eq!(
            pane.runs[0].log.line_count(),
            before + 1,
            "the earlier run's output survives a later run"
        );
        pane.on_sub_end(400);
        assert!(!pane.runs[1].is_running());
    }

    #[test]
    fn a_repeat_sub_start_resumes_the_running_row_it_names() {
        // A lockstep fan-out re-brackets each slot once per round. A second
        // SubStart for a still-running agent must resume its row, not open a
        // duplicate — otherwise a three-round fan-out shows nine agents.
        let mut pane = SubPane::default();
        pane.begin("alpha".to_string(), "", 0);
        pane.begin("beta".to_string(), "", 0);
        pane.begin("alpha".to_string(), "", 500);
        assert_eq!(pane.runs.len(), 2, "no duplicate row for alpha");
        assert_eq!(pane.label(), Some("alpha"), "and it is the current run");
        assert_eq!(pane.runs[0].started_ms, 0, "the original start time stands");

        // Once it has finished, the same name is a genuinely new run.
        pane.end(600);
        pane.begin("alpha".to_string(), "", 700);
        assert_eq!(pane.runs.len(), 3);
    }

    #[test]
    fn the_roster_caps_its_rows_and_never_evicts_a_running_one() {
        let mut pane = SubPane::default();
        // One long-lived run, then enough short ones to overflow the cap.
        pane.begin("keeper".to_string(), "", 0);
        for i in 0..ROSTER_MAX + 3 {
            pane.begin(format!("short{i}"), "", 0);
            pane.end(1);
        }
        assert_eq!(pane.runs.len(), ROSTER_MAX);
        assert_eq!(
            pane.runs.iter().filter(|r| r.label == "keeper").count(),
            1,
            "the still-running row survives every eviction"
        );
        assert!(
            pane.runs
                .iter()
                .any(|r| r.label == format!("short{}", ROSTER_MAX + 2)),
            "the newest run is kept"
        );
    }

    #[test]
    fn tokens_are_credited_to_the_row_they_name() {
        let mut pane = SubPane::default();
        pane.begin("alpha".to_string(), "", 0);
        pane.begin("beta".to_string(), "", 0);
        // `beta` is current, so an unnamed tally lands there.
        pane.add_tokens(None, 0, 10);
        pane.add_tokens(Some("alpha"), 0, 40);
        assert_eq!(pane.runs[0].generated, 40);
        assert_eq!(pane.runs[1].generated, 10);

        // A finished row is not credited: the tally belongs to a later run.
        pane.runs[0].status = RunStatus::Finished { ended_ms: 0 };
        pane.add_tokens(Some("alpha"), 0, 999);
        assert_eq!(pane.runs[0].generated, 40);
    }

    #[test]
    fn a_finished_row_freezes_its_elapsed_time() {
        let mut pane = SubPane::default();
        pane.begin("alpha".to_string(), "", 1_000);
        assert_eq!(pane.runs[0].elapsed_ms(4_000), 3_000, "live while running");
        pane.end(5_000);
        assert_eq!(
            pane.runs[0].elapsed_ms(9_999),
            4_000,
            "frozen at what it took"
        );
    }

    #[test]
    fn draw_warm_lists_every_tier_with_check_bar_or_empty_bar() {
        use crate::kvtier::{StageEvent, StageState, TierKind, WarmStage};
        use crate::warmscreen::WarmScreen;
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let plan = vec![
            WarmStage {
                kind: TierKind::System,
                state: StageState::Cached,
            },
            WarmStage {
                kind: TierKind::ProjectStable,
                state: StageState::Pending,
            },
            WarmStage {
                kind: TierKind::SessionVolatile,
                state: StageState::Pending,
            },
        ];
        let mut screen = WarmScreen::from_plan(&plan);
        screen.stage(StageEvent::Start(TierKind::ProjectStable));
        screen.progress(33, 100, 874.0);

        let mut term = Terminal::new(TestBackend::new(80, 16)).unwrap();
        term.draw(|f| draw_warm(f, &screen, None)).unwrap();
        let buf = term.backend().buffer().clone();
        let lines: Vec<String> = (0..buf.area.height)
            .map(|y| {
                (0..buf.area.width)
                    .map(|x| buf[(x, y)].symbol().to_owned())
                    .collect::<String>()
            })
            .collect();
        let row = |needle: &str| {
            lines
                .iter()
                .find(|l| l.contains(needle))
                .unwrap_or_else(|| panic!("no row for {needle}: {lines:#?}"))
                .clone()
        };
        assert!(row("System prompt").contains('✓'));
        let active = row("Project context");
        assert!(
            active.contains("33%") && active.contains("874t/s"),
            "{active}"
        );
        let waiting = row("Session context");
        assert!(waiting.contains('[') && waiting.contains("0%"), "{waiting}");
        assert!(!waiting.contains('✓'));
    }

    #[test]
    fn sub_pane_header_shows_the_label_and_the_way_back() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        fn render(sub_label: Option<&str>) -> String {
            let mut log = OutputLog::new();
            log.push_plain("sub output");
            let mut view = OutputView::default();
            let mut term = Terminal::new(TestBackend::new(60, 8)).unwrap();
            term.draw(|f| {
                draw(
                    f,
                    &log,
                    Some(InputState::new("", 0)),
                    "idle",
                    &mut view,
                    None,
                    &TaskView::default(),
                    sub_label,
                    &RosterView::default(),
                );
            })
            .unwrap();
            let buf = term.backend().buffer().clone();
            (0..buf.area.height)
                .map(|y| {
                    (0..buf.area.width)
                        .map(|x| buf[(x, y)].symbol())
                        .collect::<String>()
                })
                .collect::<Vec<_>>()
                .join("\n")
        }

        let _guard = crate::cursor::TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let with = render(Some("research"));
        assert!(with.contains("[sub-agent: research]"), "{with}");
        assert!(with.contains("Esc: back to main"), "{with}");

        // The main transcript is untouched: no title, no hint, and the output
        // text still starts on the very first row.
        let without = render(None);
        assert!(!without.contains("sub-agent"), "{without}");
        assert!(!without.contains("back to main"), "{without}");
        assert!(without.starts_with("sub output"), "{without}");
    }

    #[test]
    fn reset_drops_everything_the_old_session_left_behind() {
        let mut pane = SubPane::default();
        pane.begin("research".to_string(), "", 0);
        pane.current_log_mut().unwrap().push_plain("old output");
        pane.adopt_turn = true;
        assert!(pane.move_cursor(-1, 0));
        assert!(pane.move_cursor(1, 0));
        assert!(pane.expand());
        assert!(pane.is_active());

        pane.reset();
        assert!(pane.runs.is_empty());
        assert!(pane.label().is_none());
        assert!(
            !pane.is_active(),
            "a hidden pane must not swallow the new session"
        );
        assert!(!pane.is_selecting());
        assert!(!pane.running());
        assert!(!pane.adopt_turn);
        // Nothing to select again, exactly as at launch.
        assert!(!pane.move_cursor(-1, 0));
        assert!(!pane.expand());
    }

    #[test]
    fn the_roster_cursor_walks_the_rows_and_bounds_at_both_ends() {
        let mut pane = SubPane::default();
        pane.begin("alpha".to_string(), "", 0);
        pane.begin("beta".to_string(), "", 0);

        // The first `←` only reveals the cursor where it rests, without moving.
        assert!(pane.move_cursor(-1, 0));
        assert!(pane.is_selecting());
        assert_eq!(pane.cursor_index(), 0, "starts on the `main` row");

        pane.move_cursor(1, 0);
        assert_eq!(pane.cursor_index(), 1);
        pane.move_cursor(1, 0);
        assert_eq!(pane.cursor_index(), 2);
        pane.move_cursor(1, 0);
        assert_eq!(pane.cursor_index(), 2, "clamped at the last agent");
        pane.move_cursor(-1, 0);
        pane.move_cursor(-1, 0);
        pane.move_cursor(-1, 0);
        assert_eq!(pane.cursor_index(), 0, "clamped at `main`");
    }

    #[test]
    fn moving_off_an_expanded_row_collapses_it() {
        // The cursor and what is on screen must never disagree: walking away
        // from an expanded agent puts the transcript back.
        let mut pane = SubPane::default();
        pane.begin("alpha".to_string(), "", 0);
        pane.move_cursor(-1, 0);
        pane.move_cursor(1, 0);
        assert!(pane.expand());
        assert!(pane.is_active());

        pane.move_cursor(-1, 0);
        assert!(!pane.is_active(), "collapsed by moving to another row");

        // `main` has nothing to expand, and Esc leaves the roster entirely.
        assert!(!pane.expand());
        assert!(pane.collapse());
        assert!(!pane.is_selecting());
        assert!(!pane.collapse(), "already out: Esc falls through");
    }

    #[test]
    fn the_roster_draws_below_the_status_bar_with_bullets_and_a_tally() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let _guard = crate::cursor::TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let mut pane = SubPane::default();
        pane.begin(
            "general-purpose".to_string(),
            "Committing malformed_dsml fix",
            0,
        );
        pane.add_tokens(None, 0, 51_900);
        pane.end(208_000);
        pane.begin(
            "general-purpose".to_string(),
            "Discovering existing viz.rs commit",
            208_000,
        );
        pane.add_tokens(None, 0, 39_900);
        // Inside the finished row's linger window, so both rows are drawn.
        let roster = pane.roster_view(250_000);

        let mut log = OutputLog::new();
        log.push_plain("transcript");
        let mut view = OutputView::default();
        let mut term = Terminal::new(TestBackend::new(90, 12)).unwrap();
        term.draw(|f| {
            draw(
                f,
                &log,
                Some(InputState::new("", 0)),
                "idle",
                &mut view,
                None,
                &TaskView::default(),
                None,
                &roster,
            );
        })
        .unwrap();
        let buf = term.backend().buffer().clone();
        let rows: Vec<String> = (0..buf.area.height)
            .map(|y| {
                (0..buf.area.width)
                    .map(|x| buf[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect();
        let screen = rows.join("\n");

        // The roster is the bottom of the frame, in order, below the status bar.
        let row_of = |needle: &str| {
            rows.iter()
                .position(|r| r.contains(needle))
                .unwrap_or_else(|| panic!("{needle:?} not on screen:\n{screen}"))
        };
        assert!(
            row_of("idle") < row_of("main"),
            "roster below the status bar"
        );
        assert!(row_of("main") < row_of("Committing malformed_dsml fix"));
        assert!(row_of("Committing malformed_dsml fix") < row_of("Discovering"));

        // Finished runs take the filled (green) bullet, the live one the hollow.
        assert!(rows[row_of("Committing")].contains('●'), "{screen}");
        assert!(rows[row_of("Discovering")].contains('○'), "{screen}");
        // And each carries its own right-aligned tally.
        assert!(rows[row_of("Committing")].contains("3m 28s · ↓ 51.9k tokens"));
        assert!(rows[row_of("Discovering")].contains("42s · ↓ 39.9k tokens"));
        assert!(
            rows[row_of("Committing")].trim_end().ends_with("tokens"),
            "the tally is flush right: {:?}",
            rows[row_of("Committing")]
        );
    }

    #[test]
    fn a_long_activity_line_is_truncated_rather_than_overrunning_the_tally() {
        let _guard = crate::cursor::TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut pane = SubPane::default();
        pane.begin("agent".to_string(), &"x".repeat(400), 0);
        pane.add_tokens(None, 0, 1_000);
        let roster = pane.roster_view(5_000);

        let mut term = ratatui::Terminal::new(ratatui::backend::TestBackend::new(60, 10)).unwrap();
        let log = OutputLog::new();
        let mut view = OutputView::default();
        term.draw(|f| {
            draw(
                f,
                &log,
                Some(InputState::new("", 0)),
                "idle",
                &mut view,
                None,
                &TaskView::default(),
                None,
                &roster,
            );
        })
        .unwrap();
        let buf = term.backend().buffer().clone();
        let row = (0..buf.area.height)
            .map(|y| {
                (0..buf.area.width)
                    .map(|x| buf[(x, y)].symbol())
                    .collect::<String>()
            })
            .find(|r| r.contains("agent"))
            .expect("the agent row is drawn");
        assert!(row.contains('…'), "activity elided: {row:?}");
        assert!(row.contains("↓ 1k tokens"), "the tally still fits: {row:?}");
    }

    #[test]
    fn the_roster_is_empty_until_an_agent_runs_and_then_leads_with_main() {
        let mut pane = SubPane::default();
        assert!(pane.roster_view(0).rows.is_empty());
        assert_eq!(pane.roster_view(0).height(), 0, "no rows, no screen space");

        pane.begin("research".to_string(), "Committing the fix", 1_000);
        pane.add_tokens(None, 0, 51_900);
        let roster = pane.roster_view(209_000);
        let labels: Vec<&str> = roster.rows.iter().map(|r| r.label.as_str()).collect();
        assert_eq!(labels, ["main", "research"]);
        assert_eq!(roster.height(), 3, "two rows plus the separator");
        let row = &roster.rows[1];
        assert!(row.running);
        assert_eq!(row.activity, "Committing the fix");
        assert_eq!(row.elapsed, "3m 28s");
        assert_eq!(row.tokens, "↓ 51.9k tokens");
        // The `main` row carries no telemetry of its own.
        assert_eq!(roster.rows[0].elapsed, "");
        assert_eq!(roster.rows[0].tokens, "");
    }

    /// `main` is the live transcript, never a finished run: it must not wear the
    /// green "done" bullet, and while no sub-agent pane is expanded it is the
    /// row whose output is on screen, so it takes the highlight the expanded
    /// row otherwise takes.
    #[test]
    fn the_main_row_is_live_and_highlighted_while_the_transcript_is_shown() {
        let mut pane = SubPane::default();
        pane.begin("research".to_string(), "Committing the fix", 1_000);
        let main = pane.roster_view(2_000).rows[0].clone();
        assert!(main.running, "main is never drawn as finished");
        assert!(main.expanded, "the transcript is what is on screen");

        // Expanding the sub-agent hands the highlight over to it.
        assert!(pane.move_cursor(0, 0));
        assert!(pane.move_cursor(1, 0));
        assert!(pane.expand());
        let rows = pane.roster_view(2_000).rows;
        assert!(!rows[0].expanded);
        assert!(rows[1].expanded);

        // Selecting main again (or clicking it) brings the transcript back.
        assert!(pane.click_run(None));
        let rows = pane.roster_view(2_000).rows;
        assert!(rows[0].cursor);
        assert!(rows[0].expanded);
        assert!(!rows[1].expanded);
    }

    #[test]
    fn a_row_reports_its_task_and_never_the_output_streaming_into_it() {
        // Regression: the row used to show the newest line of the agent's own
        // output, which lands mid-statement on whatever the model is writing
        // (`vals =`). A row summarises the job it was given.
        let mut pane = SubPane::default();
        pane.begin("sub-agent".to_string(), "convert 38 to Roman numerals", 0);
        pane.current_log_mut()
            .unwrap()
            .push_plain("let vals = [1000, 900, 500];");
        let row = &pane.roster_view(1_000).rows[1];
        assert_eq!(row.activity, "convert 38 to Roman numerals");
        assert!(!row.activity.contains("vals"), "not the streamed output");
    }

    #[test]
    fn a_long_task_is_capped_even_when_the_terminal_has_room_to_spare() {
        // A task is prose. On a wide terminal there is room to print all of it,
        // and doing so turned the roster into a wall of text — so the column is
        // capped at TASK_MAX_COLS regardless of the width available.
        const TASK: &str = "Find the largest (longest) Roman numeral string when \
            counting from 1 to 50 inclusive. Write out your reasoning.";
        let _guard = crate::cursor::TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut pane = SubPane::default();
        pane.begin("sub-agent".to_string(), TASK, 0);
        let roster = pane.roster_view(27_000);

        let mut term = ratatui::Terminal::new(ratatui::backend::TestBackend::new(200, 10)).unwrap();
        let log = OutputLog::new();
        let mut view = OutputView::default();
        term.draw(|f| {
            draw(
                f,
                &log,
                Some(InputState::new("", 0)),
                "idle",
                &mut view,
                None,
                &TaskView::default(),
                None,
                &roster,
            );
        })
        .unwrap();
        let buf = term.backend().buffer().clone();
        let row = (0..buf.area.height)
            .map(|y| {
                (0..buf.area.width)
                    .map(|x| buf[(x, y)].symbol())
                    .collect::<String>()
            })
            .find(|r| r.contains("sub-agent"))
            .expect("the agent row is drawn");

        assert!(row.contains('…'), "elided: {row:?}");
        assert!(
            !row.contains("counting from"),
            "cut well before the width allows: {row:?}"
        );
        // The task occupies at most TASK_MAX_COLS columns between the name and
        // the tally, however wide the terminal is.
        let task = row
            .split_once("sub-agent")
            .map(|(_, rest)| rest.trim())
            .and_then(|rest| rest.split_once('…'))
            .map(|(task, _)| task.trim())
            .expect("the task column is present");
        assert!(
            task.chars().count() < TASK_MAX_COLS as usize,
            "{} columns is over the cap: {task:?}",
            task.chars().count()
        );
        assert!(row.trim_end().ends_with("27s"), "the tally still lands");
    }

    #[test]
    fn a_multi_line_task_is_flattened_to_the_one_line_a_row_holds() {
        assert_eq!(one_line("  review the diff  "), "review the diff");
        assert_eq!(
            one_line("review the diff\n\nand report\tback"),
            "review the diff and report back",
            "a paragraph task cannot be allowed to break the row"
        );
        assert_eq!(one_line(""), "");
    }

    #[test]
    fn a_click_selects_and_opens_a_row_and_main_brings_the_transcript_back() {
        let mut pane = SubPane::default();
        assert!(pane.click_run(None), "the `main` row is always clickable");
        pane.begin("alpha".to_string(), "", 0);
        pane.begin("beta".to_string(), "", 0);
        assert!(pane.click_run(Some(1)));
        assert!(pane.is_selecting() && pane.is_active() && pane.cursor_index() == 2);
        assert_eq!(pane.selected().map(|r| r.label.as_str()), Some("beta"));
        assert!(pane.click_run(None));
        assert!(pane.is_selecting() && !pane.is_active() && pane.cursor_index() == 0);
        assert!(!pane.click_run(Some(2)), "past the last run");
        assert_eq!(pane.cursor_index(), 0);
    }

    #[test]
    fn tab_moves_focus_in_and_out_of_the_roster_keeping_the_pane_open() {
        let mut pane = SubPane::default();
        assert!(!pane.toggle_focus(0), "nothing to focus before any run");
        pane.begin("alpha".to_string(), "", 0);
        assert!(pane.toggle_focus(0));
        assert!(pane.is_selecting());
        pane.focus = RosterFocus::Selecting(RosterTarget::Run(0));
        assert!(pane.expand());
        assert!(pane.toggle_focus(0));
        assert!(!pane.is_selecting(), "focus is back on the prompt");
        assert!(pane.is_active(), "the expanded pane stays on screen");
        assert!(pane.toggle_focus(0));
        assert!(pane.is_selecting() && pane.is_active());
    }

    #[test]
    fn roster_hit_test_skips_the_separator_and_the_blank_tail() {
        let rect = Rect::new(0, 20, 80, 5); // separator + up to 4 rows
        assert_eq!(roster_row_at(rect, 3, 10, 20), None, "separator row");
        assert_eq!(roster_row_at(rect, 3, 10, 21), Some(0), "main");
        assert_eq!(roster_row_at(rect, 3, 79, 23), Some(2));
        assert_eq!(roster_row_at(rect, 3, 10, 24), None, "no row drawn there");
        assert_eq!(roster_row_at(rect, 3, 10, 19), None, "above the roster");
        assert_eq!(roster_row_at(rect, 3, 80, 21), None, "right of the roster");
    }

    #[test]
    fn the_roster_goes_away_a_minute_after_the_last_agent_is_done() {
        let mut pane = SubPane::default();
        pane.begin("alpha".to_string(), "", 0);
        pane.begin("beta".to_string(), "", 0);
        assert_eq!(pane.roster_view(5_000).rows.len(), 3, "main plus two");

        // One finishing is not enough — the other is still working.
        pane.current = Some(0);
        pane.end(5_000);
        assert_eq!(pane.roster_view(5_000).rows.len(), 3);

        pane.current = Some(1);
        pane.end(6_000);
        assert_eq!(
            pane.roster_view(9_000).rows.len(),
            3,
            "both rows linger a moment so the user sees them land"
        );

        let late = 6_000 + ROSTER_LINGER_MS;
        assert!(
            pane.roster_view(late).rows.is_empty(),
            "the last row expiring takes the roster with it"
        );
        assert_eq!(pane.roster_view(late).height(), 0, "and its screen rows");
    }

    #[test]
    fn entering_the_roster_does_not_bring_expired_rows_back() {
        // Gone is gone: `←` after the linger finds nothing, and Tab has nothing
        // to focus. Completed agents used to reappear the moment the user
        // reached into the roster, which was the pile the linger exists to
        // clear.
        let mut pane = SubPane::default();
        pane.begin("alpha".to_string(), "", 0);
        pane.end(1_000);
        let late = 1_000 + ROSTER_LINGER_MS;
        assert_eq!(pane.roster_view(2_000).rows.len(), 2, "a moment to land");
        assert!(pane.roster_view(late).rows.is_empty(), "then it expires");

        assert!(!pane.move_cursor(-1, late), "nothing left to select");
        assert!(!pane.is_selecting());
        assert!(pane.roster_view(late).rows.is_empty());
        assert!(!pane.toggle_focus(late), "and nothing to focus");

        // Inside the linger it is still there to enter and expand.
        assert!(pane.move_cursor(-1, 2_000));
        pane.move_cursor(1, 2_000);
        assert!(pane.expand());
        pane.toggle_focus(2_000);
        assert_eq!(
            pane.roster_view(2_000).rows.len(),
            2,
            "an expanded row stays on screen even with the cursor hidden"
        );
        pane.collapse();
        assert!(pane.roster_view(late).rows.is_empty(), "Esc puts it away");
    }

    #[test]
    fn the_cursor_steps_over_expired_rows() {
        // With alpha gone, `↓` from `main` lands on beta, never on the hidden
        // run in between.
        let mut pane = SubPane::default();
        pane.begin("alpha".to_string(), "", 0);
        pane.begin("beta".to_string(), "", 0);
        pane.begin("gamma".to_string(), "", 0);
        pane.current = Some(0);
        pane.end(1_000);
        let late = 1_000 + ROSTER_LINGER_MS;
        assert!(pane.move_cursor(-1, late));
        assert_eq!(pane.cursor_index(), 0);
        pane.move_cursor(1, late);
        assert_eq!(
            pane.cursor_index(),
            2,
            "beta: alpha's row is not there to stop on"
        );
        pane.move_cursor(1, late);
        assert_eq!(pane.cursor_index(), 3, "gamma");
        pane.move_cursor(1, late);
        assert_eq!(pane.cursor_index(), 3, "clamped at the last drawn row");
        pane.move_cursor(-1, late);
        pane.move_cursor(-1, late);
        assert_eq!(
            pane.cursor_index(),
            0,
            "back on `main`, skipping alpha again"
        );
        assert_eq!(pane.roster_view(late).rows.len(), 3, "main, beta, gamma");
    }

    #[test]
    fn a_finished_row_leaves_the_roster_a_minute_after_it_ended() {
        // The roster is a readout of what is happening now, so a completed
        // agent must not sit on it for the rest of the session while its
        // siblings work.
        let mut pane = SubPane::default();
        pane.begin("alpha".to_string(), "", 0);
        pane.begin("beta".to_string(), "", 0);
        pane.current = Some(0);
        pane.end(1_000);

        assert_eq!(pane.roster_view(2_000).rows.len(), 3, "still fresh");
        assert_eq!(
            pane.roster_view(1_000 + ROSTER_LINGER_MS - 1).rows.len(),
            3,
            "just inside the minute"
        );

        let rows = pane.roster_view(1_000 + ROSTER_LINGER_MS).rows;
        assert_eq!(rows.len(), 2, "alpha's row expired; beta still works");
        assert_eq!(rows[1].label, "beta");
        assert_eq!(
            rows[1].run,
            Some(1),
            "and the row it drew still names its own run, not its position"
        );
        assert_eq!(
            pane.runs.len(),
            2,
            "the run itself is kept: its output is why it was delegated"
        );
    }

    #[test]
    fn a_cursor_left_on_main_does_not_pin_finished_rows_forever() {
        // Sitting on `main` is not reading a run. A click on the `main` row —
        // or a `←` never followed by `Esc` — used to leave `selecting` set,
        // which exempted every row from the linger and left completed agents on
        // the roster for the rest of the session.
        let mut pane = SubPane::default();
        pane.begin("alpha".to_string(), "", 0);
        pane.begin("beta".to_string(), "", 0);
        pane.current = Some(1);
        pane.end(1_000);
        pane.current = Some(0);
        pane.end(1_000);
        assert!(pane.click_run(None), "the user clicks back to `main`");
        assert!(pane.is_selecting());

        let mid = 1_000 + ROSTER_LINGER_MS - 1;
        pane.expire_rows(mid);
        assert!(pane.is_selecting(), "still inside the linger");
        assert_eq!(pane.roster_view(mid).rows.len(), 3);

        let late = 1_000 + ROSTER_LINGER_MS;
        pane.expire_rows(late);
        assert!(
            !pane.is_selecting(),
            "nothing left to read: the roster retires"
        );
        assert!(
            pane.roster_view(late).rows.is_empty(),
            "only `main` would be left, so the whole panel goes"
        );
    }

    #[test]
    fn a_cursor_on_a_row_still_holds_the_roster_open() {
        // The exemption the linger owes a reader: a row must not vanish from
        // under the cursor mid-read, however long ago it finished.
        let mut pane = SubPane::default();
        pane.begin("alpha".to_string(), "", 0);
        pane.end(1_000);
        assert!(pane.click_run(Some(0)));

        let late = 1_000 + ROSTER_LINGER_MS;
        pane.expire_rows(late);
        assert!(pane.is_selecting() && pane.is_active() && pane.cursor_index() == 1);
        assert_eq!(pane.roster_view(late).rows.len(), 2);
    }

    #[test]
    fn the_panel_goes_away_when_the_last_row_expires() {
        // An expanded pane with focus back on the prompt is the case that
        // would otherwise cover the transcript for the rest of the session:
        // the user is typing, not reading.
        let mut pane = SubPane::default();
        pane.begin("alpha".to_string(), "", 0);
        pane.end(1_000);
        assert!(pane.click_run(Some(0)));
        pane.toggle_focus(2_000);
        assert_eq!(pane.roster_view(2_000).rows.len(), 2, "up while it lasts");

        let late = 1_000 + ROSTER_LINGER_MS;
        pane.expire_rows(late);
        assert!(!pane.is_active(), "the transcript is back on screen");
        assert_eq!(pane.cursor_index(), 0);
        assert!(
            pane.roster_view(late).rows.is_empty(),
            "only `main` would be left, so the whole panel goes"
        );
        assert_eq!(pane.roster_view(late).height(), 0);
        assert!(
            !pane.move_cursor(-1, late),
            "and `←` does not bring it back"
        );
    }

    #[test]
    fn a_row_being_read_never_expires_from_under_the_cursor() {
        // Only the row under the cursor is exempt from the linger: it must not
        // vanish mid-read, but its finished siblings go on schedule.
        let mut pane = SubPane::default();
        pane.begin("alpha".to_string(), "", 0);
        pane.begin("beta".to_string(), "", 0);
        pane.current = Some(0);
        pane.end(1_000);
        pane.current = Some(1);
        pane.end(1_000);
        pane.move_cursor(-1, 2_000);
        pane.move_cursor(1, 2_000);
        assert_eq!(pane.cursor_index(), 1, "on alpha");

        let late = 1_000 + ROSTER_LINGER_MS;
        pane.expire_rows(late);
        assert_eq!(pane.cursor_index(), 1, "still on alpha");
        let rows = pane.roster_view(late).rows;
        assert_eq!(rows.len(), 2, "main and alpha: beta left on schedule");
        assert_eq!(rows[1].label, "alpha");

        // Stepping off alpha releases it too.
        pane.move_cursor(-1, late);
        assert_eq!(pane.cursor_index(), 0);
        pane.expire_rows(late);
        assert!(
            !pane.is_selecting(),
            "nothing left to read: the roster retires"
        );
        assert!(pane.roster_view(late).rows.is_empty());
    }

    #[test]
    fn an_expired_expanded_row_hands_the_screen_back_to_the_transcript() {
        // Two finished runs, the first expanded with focus on the prompt. Its
        // row going must not silently promote its neighbour's output into the
        // pane the user was looking at.
        let mut pane = SubPane::default();
        pane.begin("alpha".to_string(), "", 0);
        pane.begin("beta".to_string(), "", 0);
        pane.current = Some(0);
        pane.end(1_000);
        let late = 1_000 + ROSTER_LINGER_MS;
        pane.current = Some(1);
        pane.end(late);
        assert!(pane.click_run(Some(0)));
        pane.toggle_focus(2_000);

        pane.expire_rows(late);
        assert!(
            !pane.is_active(),
            "the row being shown is gone, so the transcript comes back"
        );
        assert_eq!(pane.cursor_index(), 0);
        let rows = pane.roster_view(late).rows;
        assert_eq!(rows.len(), 2, "alpha expired, beta is still fresh");
        assert_eq!(rows[1].label, "beta");
        assert_eq!(rows[1].run, Some(1));
    }

    #[test]
    fn a_click_resolves_through_the_rows_the_frame_actually_drew() {
        // With an expired row hidden, drawn row 1 is *not* run 0. A click that
        // assumed the row's position was its run index opened the wrong
        // agent's output.
        let _guard = crate::cursor::TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut pane = SubPane::default();
        pane.begin("alpha".to_string(), "a", 0);
        pane.begin("beta".to_string(), "b", 0);
        pane.current = Some(0);
        pane.end(1_000);
        let late = 1_000 + ROSTER_LINGER_MS;
        let roster = pane.roster_view(late);
        assert_eq!(roster.rows.len(), 2, "main plus beta");

        let log = OutputLog::new();
        let mut view = OutputView::default();
        let mut term = ratatui::Terminal::new(ratatui::backend::TestBackend::new(80, 12)).unwrap();
        term.draw(|f| {
            draw(
                f,
                &log,
                Some(InputState::new("", 0)),
                "idle",
                &mut view,
                None,
                &TaskView::default(),
                None,
                &roster,
            );
        })
        .unwrap();

        let rect = last_roster_rect().expect("a roster rect");
        // Row 0 of the rect is the blank separator.
        assert_eq!(roster_click(rect.x, rect.y), None, "the separator");
        assert_eq!(roster_click(rect.x, rect.y + 1), Some(None), "`main`");
        assert_eq!(
            roster_click(rect.x, rect.y + 2),
            Some(Some(1)),
            "the second drawn row is run 1, not run 0"
        );
        assert_eq!(
            roster_click(rect.x, rect.y + 3),
            None,
            "no row was drawn there"
        );

        assert!(pane.click_run(Some(1)));
        assert_eq!(pane.selected().map(|r| r.label.as_str()), Some("beta"));
    }

    #[test]
    fn a_row_counts_the_pass_in_flight_and_hands_over_when_it_completes() {
        use crate::status::{Status, WorkerPhase};

        // A local pass reports nothing until it finishes, which for a long one
        // is minutes of a blank column. The row tracks the worker's status
        // snapshots meanwhile — the same source the main progress line uses.
        let mut pane = SubPane::default();
        pane.begin("sub-agent".to_string(), "count", 0);
        assert_eq!(pane.runs[0].tokens_text(), "", "nothing counted yet");

        pane.note_status(&Status {
            phase: WorkerPhase::Prefill {
                done: 8,
                total: 422,
                tps: 0.0,
                label: 0,
                elapsed_secs: 0.0,
                looping: false,
            },
            ..Status::default()
        });
        assert_eq!(pane.runs[0].tokens_text(), "↑ 8/422 tokens");

        pane.note_status(&Status {
            phase: WorkerPhase::Generating {
                generated: 266,
                tps: 0.0,
                label: 0,
                elapsed_secs: 0.0,
                thinking: false,
                greedy_sampling: false,
                looping: false,
            },
            ..Status::default()
        });
        assert_eq!(pane.runs[0].tokens_text(), "↓ 266 tokens");

        // The completed pass folds in, and the live figures it was tracking are
        // dropped in the same breath so the two cannot double-count.
        pane.add_tokens(None, 422, 266);
        assert!(matches!(
            pane.runs[0].status,
            RunStatus::Running { live: None }
        ));
        assert_eq!(pane.runs[0].tokens_text(), "↓ 266 tokens");

        // A second pass counts on top of the first.
        pane.note_status(&Status {
            phase: WorkerPhase::Generating {
                generated: 100,
                tps: 0.0,
                label: 0,
                elapsed_secs: 0.0,
                thinking: false,
                greedy_sampling: false,
                looping: false,
            },
            ..Status::default()
        });
        assert_eq!(pane.runs[0].tokens_text(), "↓ 366 tokens");

        // Once the run ends, only what it actually completed is reported.
        pane.end(1_000);
        assert_eq!(pane.runs[0].tokens_text(), "↓ 266 tokens");
    }

    #[test]
    fn a_fanouts_rows_ignore_the_status_line_they_cannot_own() {
        use crate::status::{Status, WorkerPhase};

        // The snapshot describes one pass; with several agents in flight there
        // is no honest row to attribute it to, so a fan-out's rows are fed only
        // by their own per-pass tallies.
        let mut pane = SubPane::default();
        pane.begin("alpha".to_string(), "a", 0);
        pane.begin("beta".to_string(), "b", 0);
        pane.note_status(&Status {
            phase: WorkerPhase::Generating {
                generated: 999,
                tps: 0.0,
                label: 0,
                elapsed_secs: 0.0,
                thinking: false,
                greedy_sampling: false,
                looping: false,
            },
            ..Status::default()
        });
        assert!(
            pane.runs
                .iter()
                .all(|r| matches!(r.status, RunStatus::Running { live: None })),
            "not attributed"
        );

        pane.add_tokens(Some("alpha"), 10, 40);
        assert_eq!(pane.runs[0].tokens_text(), "↓ 40 tokens");
        assert_eq!(pane.runs[1].tokens_text(), "");
    }

    #[test]
    fn a_row_shows_its_elapsed_time_before_any_tokens_are_counted() {
        let _guard = crate::cursor::TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // A local engine reports a pass's tokens only when the pass completes.
        // Until then the row still has something true to say.
        let mut pane = SubPane::default();
        pane.begin("alpha".to_string(), "", 0);
        let row = &pane.roster_view(12_000).rows[1];
        assert_eq!(row.elapsed, "12s");
        assert_eq!(row.tokens, "");

        let mut term = ratatui::Terminal::new(ratatui::backend::TestBackend::new(60, 10)).unwrap();
        let log = OutputLog::new();
        let mut view = OutputView::default();
        let roster = pane.roster_view(12_000);
        term.draw(|f| {
            draw(
                f,
                &log,
                Some(InputState::new("", 0)),
                "idle",
                &mut view,
                None,
                &TaskView::default(),
                None,
                &roster,
            );
        })
        .unwrap();
        let buf = term.backend().buffer().clone();
        let row = (0..buf.area.height)
            .map(|y| {
                (0..buf.area.width)
                    .map(|x| buf[(x, y)].symbol())
                    .collect::<String>()
            })
            .find(|r| r.contains("alpha"))
            .expect("the agent row is drawn");
        assert!(
            row.trim_end().ends_with("12s"),
            "elapsed is shown on its own: {row:?}"
        );
    }

    #[test]
    fn the_roster_cursor_is_hidden_until_the_user_reaches_for_it() {
        let mut pane = SubPane::default();
        pane.begin("alpha".to_string(), "", 0);
        assert!(
            pane.roster_view(0).rows.iter().all(|r| !r.cursor),
            "a quiet status readout until `←` is pressed"
        );
        pane.move_cursor(-1, 0);
        assert!(pane.roster_view(0).rows[0].cursor, "on `main` first");
    }

    #[test]
    fn elapsed_and_tokens_are_formatted_for_a_glance() {
        assert_eq!(fmt_elapsed(0), "0s");
        assert_eq!(fmt_elapsed(47_400), "47s");
        assert_eq!(fmt_elapsed(208_000), "3m 28s");
        assert_eq!(fmt_elapsed(3_840_000), "1h 4m");
        assert_eq!(fmt_tokens(0), "", "nothing spent yet reads as nothing");
        assert_eq!(fmt_tokens(999), "↓ 999 tokens");
        assert_eq!(fmt_tokens(51_900), "↓ 51.9k tokens");
        assert_eq!(fmt_tokens(2_000_000), "↓ 2M tokens");
    }

    #[test]
    fn sub_pane_active_log_and_view_follow_which_pane_is_on_screen() {
        let mut main_log = super::OutputLog::new();
        main_log.push_plain("main transcript");
        let mut main_view = super::OutputView::Following { last_top: 7 };

        let mut pane = SubPane::default();
        pane.begin("research".to_string(), "", 0);
        pane.runs[0].log.push_plain("sub output");
        pane.runs[0].log.push_plain("sub output two");
        pane.runs[0].view.scroll_to(3);

        // Not expanded: everything routes to the main pane, unchanged.
        assert_eq!(pane.active_log(&main_log).line_count(), 1);
        assert_eq!(pane.active_view(&mut main_view).top(), 7);

        pane.move_cursor(-1, 0);
        pane.move_cursor(1, 0);
        assert!(pane.expand());
        assert_eq!(pane.active_log(&main_log).line_count(), 2);
        let v = pane.active_view(&mut main_view);
        assert_eq!(v.top(), 3);
        // Scrolling the visible pane leaves the hidden one alone.
        v.scroll_to(9);
        assert_eq!(pane.runs[0].view.top(), 9);
        assert_eq!(main_view.top(), 7);
    }

    /// Issue #72: `/clear` and `/new` must wipe the TUI scrollback, including
    /// an unfinished streaming line, a pinned progress line, and the code-block
    /// registry that backs click-to-copy.
    #[test]
    fn clear_empties_the_output_log() {
        use crate::viz::RenderSink;
        let mut log = super::OutputLog::new();
        log.push_plain("older conversation");
        log.visible_text("```rust\nfn main() {}\n```\nstreaming tail");
        log.set_progress(Some(ratatui::text::Line::from("working…")));
        assert_ne!(log.to_text().lines, [] as [ratatui::prelude::Line<'_>; 0]);

        log.clear();

        assert!(log.to_text().lines.is_empty(), "{:?}", log.to_text());
        assert!(log.code_copy_at(80, 0, 0, 0).is_none());
        assert_eq!(log.checkpoint(), 0);
    }

    #[test]
    fn elide_left_keeps_the_basename_visible() {
        let long = "deeply/nested/directory/structure/for/testing/a-very-long-filename.txt";
        let out = super::elide_left(long, 20);
        assert!(out.starts_with('…'), "{out:?}");
        assert!(out.ends_with("filename.txt"), "{out:?}");
        assert!(out.width() <= 20, "{out:?} is {} wide", out.width());
    }

    #[test]
    fn elide_left_leaves_a_fitting_path_alone() {
        assert_eq!(super::elide_left("src/ui.rs", 20), "src/ui.rs");
        assert_eq!(super::elide_left("src/ui.rs", 9), "src/ui.rs");
    }

    #[test]
    fn elide_left_never_exceeds_the_budget_with_wide_characters() {
        // A wide character that cannot fit beside the ellipsis must be
        // dropped, not half-drawn.
        for budget in 0..12 {
            let out = super::elide_left("世界世界世界", budget);
            assert!(
                out.width() <= budget,
                "budget {budget}: {out:?} is {} wide",
                out.width()
            );
        }
    }

    use super::*;

    /// `(content, fg)` pairs for each span, for terse assertions.
    fn parts(input: &str) -> Vec<(String, Option<Color>)> {
        input_spans(input)
            .into_iter()
            .map(|s| (s.content.into_owned(), s.style.fg))
            .collect()
    }

    #[test]
    fn compact_progress_line_flashes_the_label_but_holds_the_bar_steady() {
        let base = Style::default();
        let lit = crate::status::TOOL_BLINK_MS / 4; // lit half of the blink
        let dark = crate::status::TOOL_BLINK_MS * 3 / 4; // dark half
        let spans = compact_slot_spans(0.21, lit, base);
        let text: String = spans.iter().map(|s| s.content.as_ref()).collect();
        assert!(text.starts_with("compacting "), "{text}");
        assert!(text.ends_with(" 21%"), "{text}");
        assert_eq!(spans[0].style.fg, Some(Color::Yellow), "label lit");
        // Bar cells: filled + empty always add up to the full width.
        assert_eq!(
            spans[1].content.chars().count() + spans[2].content.chars().count(),
            crate::status::COMPACT_BAR_WIDTH
        );
        assert!(spans[1].content.chars().all(|c| c == '▰'));
        assert!(spans[2].content.chars().all(|c| c == '▱'));

        // Off half of the blink: the label dims, everything else is unchanged
        // (same glyphs, same width), so the line does not jitter.
        let off = compact_slot_spans(0.21, dark, base);
        assert_eq!(off[0].style.fg, Some(Color::Indexed(240)), "label dimmed");
        let off_text: String = off.iter().map(|s| s.content.as_ref()).collect();
        assert_eq!(off_text, text);
    }

    #[test]
    fn input_spans_highlights_known_slash_command_green() {
        // A bare known command: whole token green.
        assert_eq!(
            parts("/help"),
            vec![("/help".to_owned(), Some(theme_accent()))]
        );
        // Known command with args: only the token is green, the rest plain.
        assert_eq!(
            parts("/btw what is this"),
            vec![
                ("/btw".to_owned(), Some(theme_accent())),
                (" what is this".to_owned(), None),
            ]
        );
        assert_eq!(
            parts("/checkpoint before-refactor"),
            vec![
                ("/checkpoint".to_owned(), Some(theme_accent())),
                (" before-refactor".to_owned(), None),
            ]
        );
    }

    #[test]
    fn input_spans_leaves_partial_or_unknown_slash_plain() {
        // Partial (not yet a full command) and unknown stay default-styled.
        assert_eq!(parts("/hel"), vec![("/hel".to_owned(), None)]);
        assert_eq!(parts("/nope"), vec![("/nope".to_owned(), None)]);
        // A no-arg command given args is not a valid invocation: no highlight.
        assert_eq!(parts("/help me"), vec![("/help me".to_owned(), None)]);
    }

    #[test]
    fn input_spans_colors_the_subagent_name_by_whether_it_exists() {
        // The roster is a process-global; these names are distinctive enough
        // not to collide with anything a concurrent test would publish.
        crate::agents::set_roster_for_test(&["spanreviewer"]);

        // A name that resolves: both halves green.
        assert_eq!(
            parts("/subagent:spanreviewer check the diff"),
            vec![
                ("/subagent".to_owned(), Some(theme_accent())),
                (":spanreviewer".to_owned(), Some(theme_accent())),
                (" check the diff".to_owned(), None),
            ]
        );
        // A name that does not: the command stays green, the name goes red —
        // the command *is* valid, it is the name that is wrong.
        assert_eq!(
            parts("/subagent:nosuchagent check the diff"),
            vec![
                ("/subagent".to_owned(), Some(theme_accent())),
                (":nosuchagent".to_owned(), Some(Color::Red)),
                (" check the diff".to_owned(), None),
            ]
        );
        // The name is coloured while the task is still unwritten, which is the
        // whole point: the answer arrives before Enter, not after.
        assert_eq!(
            parts("/subagent:nosuchagent"),
            vec![
                ("/subagent".to_owned(), Some(theme_accent())),
                (":nosuchagent".to_owned(), Some(Color::Red)),
            ]
        );
        // The bare form has no name to judge and stays one green token.
        assert_eq!(
            parts("/subagent check the diff"),
            vec![
                ("/subagent".to_owned(), Some(theme_accent())),
                (" check the diff".to_owned(), None),
            ]
        );
    }

    /// Scrolling a report panel moves the report, which is what the `!!`
    /// output panel needs: the wheel and the arrows reach `ReportPanel::scroll`
    /// only while the panel is open, and before this was wired up they moved
    /// the output log hidden *behind* the panel instead, so nothing visible
    /// changed and the panel looked like it could not scroll at all.
    #[test]
    fn scrolling_a_report_panel_moves_the_report() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        use std::fmt::Write as _;
        let mut long = String::new();
        for i in 0..80 {
            let _ = writeln!(long, "row {i}");
        }
        let mut panel = ReportPanel::new("!! seq 1 80", &long);

        let first_row = |panel: &mut ReportPanel| -> String {
            let mut term = Terminal::new(TestBackend::new(40, 24)).unwrap();
            term.draw(|f| {
                draw(
                    f,
                    &OutputLog::new(),
                    Some(InputState::new("", 0)),
                    "idle",
                    &mut OutputView::default(),
                    None,
                    &TaskView::default(),
                    None,
                    &RosterView::default(),
                );
                draw_report(f, Some(""), panel, 0);
            })
            .unwrap();
            let buf = term.backend().buffer().clone();
            let rows: Vec<String> = (0..24)
                .map(|y| (0..40).map(|x| buf[(x, y)].symbol().to_owned()).collect())
                .collect();
            let top = rows
                .iter()
                .position(|r| r.contains("Esc closes"))
                .expect("the panel title is drawn");
            rows[top + 1].clone()
        };

        // It opens at the top of the report.
        let opened = first_row(&mut panel);
        assert!(opened.contains("row 0"), "opened at {opened:?}");

        // Scrolling down shows later rows...
        panel.scroll(5);
        let scrolled = first_row(&mut panel);
        assert!(
            !scrolled.contains("row 0"),
            "the panel did not scroll: still {scrolled:?}"
        );

        // ...and scrolling back up returns to the start.
        panel.scroll(-5);
        let back = first_row(&mut panel);
        assert!(back.contains("row 0"), "did not scroll back: {back:?}");
    }

    /// A panel that streams while open (`!`/`!!` output) grows by appended
    /// lines, keeps its scroll position, and shows the newest line when
    /// following the tail.
    #[test]
    fn report_panel_streams_appended_lines() {
        let mut panel = ReportPanel::new("! echo hi", "$ echo hi\n");
        panel.follow_tail();
        panel.push_line("hi");
        panel.push_line("there");
        assert!(panel.text().contains("hi\nthere"), "{}", panel.text());
        // Following the tail shows the newest line.
        assert!(panel.view.is_following());
        // Scrolling up pins the view; appending keeps the pinned position.
        panel.scroll(-3);
        panel.push_line("more");
        assert!(!panel.view.is_following(), "a scrolled panel stays put");
    }

    /// A `/usage`-style report lands in a bordered panel above the prompt
    /// rather than in the scrollback, is titled with its Esc hint, and never
    /// takes more than half the screen even when the report is long.
    #[test]
    fn report_panel_sits_above_the_prompt_and_is_capped() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        use std::fmt::Write as _;
        let mut long = String::new();
        for i in 0..80 {
            let _ = writeln!(long, "row {i}");
        }
        let mut panel = ReportPanel::new("usage", &long);
        let mut term = Terminal::new(TestBackend::new(40, 24)).unwrap();
        term.draw(|f| {
            draw(
                f,
                &OutputLog::new(),
                Some(InputState::new("", 0)),
                "idle",
                &mut OutputView::default(),
                None,
                &TaskView::default(),
                None,
                &RosterView::default(),
            );
            draw_report(f, Some(""), &mut panel, 0);
        })
        .unwrap();
        let buf = term.backend().buffer().clone();
        let rows: Vec<String> = (0..24)
            .map(|y| (0..40).map(|x| buf[(x, y)].symbol().to_owned()).collect())
            .collect();
        let top = rows
            .iter()
            .position(|r| r.contains("usage \u{b7} Esc closes"))
            .expect("the panel title is drawn");
        let bottom = rows
            .iter()
            .rposition(|r| r.starts_with('\u{2514}'))
            .expect("the panel is closed by a bottom border");
        // Capped at half the frame, and flush against the prompt above it.
        assert!(bottom - top < 12, "panel spans rows {top}..={bottom}");
        // The bottom border overlays the prompt's top rule, so the panel sits
        // flush against the input line — the same anchoring as the `@` popup.
        assert!(
            rows[bottom + 1].contains('>'),
            "the prompt follows the panel: {:?}",
            rows[bottom + 1]
        );
        // The report reads from its first line, not from its tail.
        assert!(rows[top + 1].contains("row 0"), "got {:?}", rows[top + 1]);
        // The Turbo Vision close box sits on the top-left corner of the frame,
        // and a click on any of its three cells is the close gesture; one cell
        // to the right of it (the title) is not.
        assert!(
            rows[top].starts_with("\u{250c}[\u{25a0}]"),
            "close box on the top border: {:?}",
            rows[top]
        );
        let y = u16::try_from(top).unwrap();
        assert!(report_close_click(1, y));
        assert!(report_close_click(3, y));
        assert!(!report_close_click(0, y));
        assert!(!report_close_click(4, y));
        assert!(!report_close_click(2, y + 1));
    }

    /// A streaming `!`/`!!` panel draws while the escape runs, when the frame
    /// has no resting prompt (`draw_bang_frame` passes `None`). The panel must
    /// still render above the status bar, with its close box and title.
    #[test]
    fn report_panel_draws_without_a_prompt() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let mut panel = ReportPanel::new("! echo hi", "$ echo hi\nstreamed line\n");
        let mut term = Terminal::new(TestBackend::new(40, 24)).unwrap();
        term.draw(|f| {
            draw(
                f,
                &OutputLog::new(),
                None,
                "! echo hi (3s, Esc to stop)",
                &mut OutputView::default(),
                None,
                &TaskView::default(),
                None,
                &RosterView::default(),
            );
            draw_report(f, None, &mut panel, 0);
        })
        .unwrap();
        let buf = term.backend().buffer().clone();
        let rows: Vec<String> = (0..24)
            .map(|y| (0..40).map(|x| buf[(x, y)].symbol().to_owned()).collect())
            .collect();
        let top = rows
            .iter()
            .position(|r| r.contains("! echo hi \u{b7} Esc closes"))
            .expect("the panel title is drawn");
        // The streamed line is visible in the panel, below the `$ cmd` header.
        assert!(
            rows[top + 1..].iter().any(|r| r.contains("streamed line")),
            "got {:?}",
            &rows[top + 1..]
        );
        // The close box is present for dismissing with a click.
        let y = u16::try_from(top).unwrap();
        assert!(report_close_click(1, y));
    }

    /// The colours that actually reach the screen for `input`, as
    /// `(char, fg)` for the drawn input row.
    ///
    /// Goes through `render_input` and a real ratatui backend rather than
    /// calling `input_spans` directly: the span-to-cell path in `wrap_input`
    /// is exactly where a style can be dropped without any unit test noticing.
    fn drawn_input_colors(input: &str) -> Vec<(char, Color)> {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let mut term = Terminal::new(TestBackend::new(60, 1)).unwrap();
        term.draw(|f| {
            render_input(f, Rect::new(0, 0, 60, 1), InputState::new(input, 0));
        })
        .unwrap();
        let buf = term.backend().buffer().clone();
        (0..60)
            .map(|x| {
                let cell = &buf[(x, 0)];
                (cell.symbol().chars().next().unwrap_or(' '), cell.fg)
            })
            .collect()
    }

    /// Draws the input row with `ghost` offered and returns its text, so a
    /// test can assert on what actually reached the cells rather than on the
    /// branch that chose them.
    fn drawn_input_with_ghost(input: &str, ghost: &str) -> String {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let mut term = Terminal::new(TestBackend::new(60, 1)).unwrap();
        term.draw(|f| {
            let mut state = InputState::new(input, input.chars().count());
            state.ghost = Some(ghost);
            render_input(f, Rect::new(0, 0, 60, 1), state);
        })
        .unwrap();
        let buf = term.backend().buffer().clone();
        (0..60)
            .map(|x| buf[(x, 0)].symbol().to_owned())
            .collect::<String>()
            .trim_end()
            .to_owned()
    }

    #[test]
    fn ghost_text_is_drawn_only_over_an_empty_prompt() {
        assert!(
            drawn_input_with_ghost("", "run the tests").contains("run the tests"),
            "an empty prompt shows the suggestion"
        );
        let typed = drawn_input_with_ghost("hello", "run the tests");
        assert!(typed.contains("hello"));
        assert!(
            !typed.contains("run the tests"),
            "typed text is never painted over"
        );
    }

    /// The full styled cells of the drawn input row, as
    /// `(symbol, fg, bg)`, with the caret at char index `cursor`.
    ///
    /// Goes through `render_input` and a real ratatui backend for the same
    /// reason `drawn_input_colors` does, plus one more: the cursor is a
    /// post-pass that *reads* the cells the text left behind, so it cannot be
    /// tested without them actually being there.
    ///
    /// `via_backend` picks where the cells are read from. `true` reads them
    /// back off `TestBackend` after the draw, which is the only way to prove
    /// styling actually reached a backend rather than just the in-memory
    /// frame. `false` captures the buffer from inside the draw closure,
    /// before ratatui's `Buffer::diff` runs — required for a double-width
    /// glyph's *trailing* cell, whose style-only change `diff` never emits to
    /// the backend (real terminals paint the whole glyph from one SGR
    /// sequence at the leading cell, so that cell's own background is never
    /// sent). A caller that only inspects the leading cell should pass
    /// `true`; the double-width test needs `false`.
    fn drawn_input_cells(
        input: &str,
        cursor: usize,
        via_backend: bool,
    ) -> Vec<(String, Color, Color)> {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let mut term = Terminal::new(TestBackend::new(60, 1)).unwrap();
        let mut captured: Option<ratatui::buffer::Buffer> = None;
        term.draw(|f| {
            render_input(f, Rect::new(0, 0, 60, 1), InputState::new(input, cursor));
            captured = Some(f.buffer_mut().clone());
        })
        .unwrap();
        let buf = if via_backend {
            term.backend().buffer().clone()
        } else {
            captured.expect("draw closure always runs")
        };
        (0..60)
            .map(|x| {
                let cell = &buf[(x, 0)];
                (cell.symbol().to_string(), cell.fg, cell.bg)
            })
            .collect()
    }

    /// The cell the caret sits on for `input` with the caret at `cursor`,
    /// read back off the backend after the draw — proving the styling
    /// actually reached it.
    fn caret_cell(input: &str, cursor: usize) -> (String, Color, Color) {
        let cells = drawn_input_cells(input, cursor, true);
        let at = crate::cursor::caret().expect("a prompt frame records its caret");
        cells[at.x as usize].clone()
    }

    #[test]
    fn the_caret_wears_the_phase_colour() {
        let _guard = crate::cursor::TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::cursor::set(crate::cursor::State::Idle);
        let (_, _, idle_bg) = caret_cell("hello", 0);
        assert_eq!(idle_bg, crate::cursor::IDLE_COLOR);

        crate::cursor::set(crate::cursor::State::Busy);
        let (_, _, busy_bg) = caret_cell("hello", 0);
        assert_eq!(busy_bg, crate::cursor::BUSY_COLOR);

        crate::cursor::set(crate::cursor::State::Idle);
    }

    #[test]
    fn the_glyph_under_the_caret_is_re_inked_not_erased() {
        let _guard = crate::cursor::TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::cursor::set(crate::cursor::State::Idle);
        // A green block over green text would erase the character. `Ink::Auto`
        // has to push the glyph away from the cursor colour to keep it legible.
        let (symbol, fg, bg) = caret_cell("hello", 0);
        assert_eq!(symbol, "h");
        assert_ne!(fg, bg);
    }

    #[test]
    fn a_double_width_glyph_gets_both_of_its_cells() {
        let _guard = crate::cursor::TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::cursor::set(crate::cursor::State::Idle);
        // Painting one half of a wide glyph slices it down the middle.
        let cells = drawn_input_cells("日本", 0, false);
        let at = crate::cursor::caret()
            .expect("a prompt frame records its caret")
            .x as usize;
        assert_eq!(cells[at].2, crate::cursor::IDLE_COLOR);
        assert_eq!(cells[at + 1].2, crate::cursor::IDLE_COLOR);
    }

    #[test]
    fn a_frame_with_no_prompt_clears_the_caret() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let _guard = crate::cursor::TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Otherwise `cursor::place` would move the real cursor to a position
        // from an older frame, dropping the IME window somewhere stale.
        crate::cursor::set_caret(Some(Position::new(9, 9)));
        let mut term = Terminal::new(TestBackend::new(60, 10)).unwrap();
        let log = OutputLog::new();
        let mut view = OutputView::default();
        term.draw(|f| {
            draw(
                f,
                &log,
                None,
                "",
                &mut view,
                None,
                &TaskView::default(),
                None,
                &RosterView::default(),
            );
        })
        .unwrap();
        assert_eq!(crate::cursor::caret(), None);
    }

    #[test]
    fn the_subagent_name_reaches_the_screen_in_its_colour() {
        let _guard = crate::cursor::TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::agents::set_roster_for_test(&["drawnreviewer"]);

        // The colour of the `r` in `:drawnreviewer` is the whole question:
        // green when the definition exists, red when it does not.
        let known = drawn_input_colors("/subagent:drawnreviewer check the diff");
        let unknown = drawn_input_colors("/subagent:nosuchagent check the diff");
        let name_cell = |cells: &[(char, Color)], name: &str| -> Color {
            let text: String = cells.iter().map(|&(c, _)| c).collect();
            let at = text.find(name).expect("the name is drawn");
            cells[at].1
        };
        assert_eq!(name_cell(&known, "drawnreviewer"), theme_accent());
        assert_eq!(name_cell(&unknown, "nosuchagent"), Color::Red);
        // The command half stays green in both cases: the command is valid
        // either way, and only the name is in question.
        assert_eq!(name_cell(&known, "subagent"), theme_accent());
        assert_eq!(name_cell(&unknown, "subagent"), theme_accent());
        // The task text is not coloured at all.
        assert_eq!(name_cell(&known, "check"), Color::Reset);
    }

    #[test]
    fn a_known_command_reaches_the_screen_green() {
        let _guard = crate::cursor::TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // The plain case, drawn rather than computed — this is what catches a
        // regression between `input_spans` and the terminal.
        let cells = drawn_input_colors("/btw what is this");
        let text: String = cells.iter().map(|&(c, _)| c).collect();
        let at = text.find("/btw").expect("the command is drawn");
        assert_eq!(cells[at].1, theme_accent(), "drawn as: {text:?}");
    }

    #[test]
    fn input_spans_colors_only_the_bang_red() {
        assert_eq!(
            parts("!ls -la"),
            vec![
                ("!".to_owned(), Some(Color::Red)),
                ("ls -la".to_owned(), None),
            ]
        );
        // A lone `!` still colors the marker.
        assert_eq!(parts("!"), vec![("!".to_owned(), Some(Color::Red))]);
    }

    #[test]
    fn input_spans_inks_image_placeholders_cyan() {
        let spans = input_spans("look at [Image #1] and [Image #2]");
        let tagged: Vec<&str> = spans
            .iter()
            .filter(|s| s.style.fg == Some(Color::Cyan))
            .map(|s| s.content.as_ref())
            .collect();
        assert_eq!(tagged, vec!["[Image #1]", "[Image #2]"]);
        let text: String = spans.iter().map(|s| s.content.as_ref()).collect();
        assert_eq!(text, "look at [Image #1] and [Image #2]", "nothing lost");
    }

    #[test]
    fn input_spans_plain_text_is_unstyled() {
        assert_eq!(parts("hello world"), vec![("hello world".to_owned(), None)]);
    }

    #[test]
    fn input_height_counts_newlines_and_wrapped_rows() {
        // Wide enough to never wrap: one row per logical line.
        assert_eq!(input_height("", 80), 1);
        assert_eq!(input_height("one line", 80), 1);
        assert_eq!(input_height("two\nlines", 80), 2);
        // A trailing newline opens a new (empty) row to type on.
        assert_eq!(input_height("trailing\n", 80), 2);
        // Narrow width wraps a long line onto extra rows.
        assert_eq!(input_height("abcdefghij", 4), 3); // 4+4+2
        assert_eq!(input_height("aaaa\nbbbbbb", 5), 3); // 1 + 2
    }

    #[test]
    fn word_wrap_breaks_at_spaces_and_maps_the_cursor() {
        // "hello world" at width 8 wraps after "hello " → "hello ", "world".
        let (lines, row, col) = wrap_input("hello world", 8, 11, None);
        assert_eq!(lines.len(), 2);
        let row0: String = lines[0].spans.iter().map(|s| s.content.as_ref()).collect();
        assert_eq!(row0, "hello ");
        // Cursor at end (char 11) lands on the second row after "world".
        assert_eq!((row, col), (1, 5));
    }

    #[test]
    fn word_wrap_hard_breaks_a_too_long_token() {
        // No spaces: a hard break at the width boundary.
        let (lines, _, _) = wrap_input("abcdefgh", 4, 0, None);
        let texts: Vec<String> = lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect();
        assert_eq!(texts, vec!["abcd".to_string(), "efgh".to_string()]);
    }

    /// Every cell the selection covers is reversed, and nothing outside it is —
    /// including across a wrap, where the range is expressed over the whole
    /// input but applied per visual row.
    #[test]
    fn a_selection_reverses_exactly_its_own_cells() {
        let reversed = |line: &Line<'static>| -> String {
            line.spans
                .iter()
                .filter(|s| s.style.add_modifier.contains(Modifier::REVERSED))
                .map(|s| s.content.as_ref())
                .collect()
        };
        // "hello world" wraps after "hello " at width 8; select "lo wo".
        let (lines, _, _) = wrap_input("hello world", 8, 0, Some((3, 8)));
        assert_eq!(reversed(&lines[0]), "lo ");
        assert_eq!(reversed(&lines[1]), "wo");
        // Without a selection nothing is reversed at all.
        let (plain, _, _) = wrap_input("hello world", 8, 0, None);
        assert_eq!(reversed(&plain[0]), "");
        assert_eq!(reversed(&plain[1]), "");
    }

    /// The selection highlight rides on top of the command highlighting rather
    /// than replacing it: a selected `/help` stays green *and* reverses.
    #[test]
    fn a_selection_over_a_command_keeps_the_command_colour() {
        let (lines, _, _) = wrap_input("/help", 20, 0, Some((0, 5)));
        for span in &lines[0].spans {
            assert!(span.style.add_modifier.contains(Modifier::REVERSED));
            assert_eq!(span.style.fg, Some(theme_accent()));
        }
    }

    #[test]
    fn a_click_maps_to_the_char_under_it() {
        let area = Rect::new(4, 10, 8, 2);
        // Row 0 is "hello ", row 1 is "world".
        assert_eq!(input_hit(area, "hello world", 4, 10), Some(0));
        assert_eq!(input_hit(area, "hello world", 8, 10), Some(4));
        assert_eq!(input_hit(area, "hello world", 6, 11), Some(8));
    }

    #[test]
    fn a_click_past_a_row_lands_on_its_end_and_off_the_prompt_misses() {
        let area = Rect::new(4, 10, 8, 2);
        // Right of the text on row 0: the end of that wrapped segment.
        assert_eq!(input_hit(area, "hello world", 11, 10), Some(6));
        // Left of the text area (on the prompt glyph): the row's start.
        assert_eq!(input_hit(area, "hello world", 0, 11), Some(6));
        // A different row entirely: not the prompt.
        assert_eq!(input_hit(area, "hello world", 6, 3), None);
        assert_eq!(input_hit(area, "hello world", 6, 12), None);
    }

    #[test]
    fn a_click_below_the_last_row_clamps_to_the_end_of_the_text() {
        // A three-row area holding one row of text: the spare rows clamp.
        let area = Rect::new(0, 0, 10, 3);
        assert_eq!(input_hit(area, "abc", 0, 2), Some(3));
    }

    #[test]
    fn a_click_lands_on_a_wide_char_rather_than_between_its_columns() {
        let area = Rect::new(0, 0, 10, 1);
        // "a漢b": 漢 occupies columns 1 and 2.
        assert_eq!(input_hit(area, "a漢b", 1, 0), Some(1));
        assert_eq!(input_hit(area, "a漢b", 2, 0), Some(1));
        assert_eq!(input_hit(area, "a漢b", 3, 0), Some(2));
    }

    #[test]
    fn the_slash_menu_columns_never_starve_the_descriptions() {
        let short = vec!["/new".to_string(), "/help".to_string()];
        let (cmd, desc) = slash_columns(&short, 40);
        assert_eq!(cmd, 5, "sized to the widest label");
        assert_eq!(desc, 33);
        // A label wider than half the row is capped rather than taking it all.
        let long = vec!["/verylongcommand [with args]".to_string()];
        let (cmd, desc) = slash_columns(&long, 40);
        assert_eq!(cmd, 20);
        assert_eq!(desc, 18);
    }

    #[test]
    fn eliding_right_keeps_the_start_and_marks_the_cut() {
        assert_eq!(elide_right("abcdef", 10), "abcdef");
        assert_eq!(elide_right("abcdef", 4), "abc…");
        assert_eq!(elide_right("abcdef", 1), "…");
        assert_eq!(elide_right("abcdef", 0), "");
    }

    #[test]
    fn the_slash_menu_draws_the_command_and_its_description() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let _guard = crate::cursor::TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let menu = crate::slashmenu::SlashMenu::new(
            vec![crate::slashmenu::Entry {
                name: "/compact".into(),
                args: "[instructions]".into(),
                desc: "summarize the transcript".into(),
                source: crate::slashmenu::Source::Builtin,
            }],
            "",
        );
        let mut term = Terminal::new(TestBackend::new(60, 6)).unwrap();
        term.draw(|f| {
            draw(
                f,
                &OutputLog::new(),
                Some(InputState::new("/comp", 5)),
                "idle",
                &mut OutputView::default(),
                None,
                &TaskView::default(),
                None,
                &RosterView::default(),
            );
            draw_slash_menu(f, "/comp", &menu, 0);
        })
        .unwrap();
        let text: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect();
        assert!(text.contains("/compact"), "{text}");
        assert!(text.contains("summarize the transcript"), "{text}");
    }

    #[test]
    fn ansi_to_lines_parses_truecolor_cells() {
        // Two cells (bg red '▄', bg green ' ') then newline.
        let art = "\x1b[48;2;255;0;0m▄\x1b[48;2;0;255;0m \x1b[m\n";
        let lines = ansi_to_lines(art);
        assert_eq!(lines.len(), 1);
        let spans = &lines[0].spans;
        assert_eq!(spans[0].content.as_ref(), "▄");
        assert_eq!(spans[0].style.bg, Some(Color::Rgb(255, 0, 0)));
        assert_eq!(spans[1].style.bg, Some(Color::Rgb(0, 255, 0)));
    }

    #[test]
    fn ansi_to_lines_parses_256_color() {
        let art = "\x1b[38;5;105m⛁\x1b[0m \x1b[48;5;44mx\x1b[m\n";
        let lines = ansi_to_lines(art);
        assert_eq!(lines.len(), 1);
        let spans = &lines[0].spans;
        assert_eq!(spans[0].content.as_ref(), "⛁");
        assert_eq!(spans[0].style.fg, Some(Color::Indexed(105)));
        assert_eq!(spans.last().unwrap().style.bg, Some(Color::Indexed(44)));
    }

    #[test]
    fn append_splits_on_newlines() {
        let mut log = OutputLog::new();
        log.visible_text("hello\nworld");
        log.end_line();
        // "hello" and "world" become two lines.
        assert_eq!(log.lines.len(), 2);
    }

    #[test]
    fn selection_screen_projects_and_clamps() {
        // Fully visible: rows shift down by `top`, columns untouched.
        assert_eq!(
            selection_screen(((2, 5), (4, 7)), 3, 10),
            Some(((2, 2), (4, 4)))
        );
        // Start above the viewport clamps to the top-left (full first row).
        assert_eq!(
            selection_screen(((1, 1), (3, 8)), 5, 10),
            Some(((0, 0), (3, 3)))
        );
        // End below the viewport clamps to the bottom-right sentinel.
        assert_eq!(
            selection_screen(((2, 5), (9, 30)), 0, 10),
            Some(((2, 5), (u16::MAX, 9)))
        );
        // Endpoints given out of order are normalized.
        assert_eq!(
            selection_screen(((4, 7), (2, 5)), 3, 10),
            Some(((2, 2), (4, 4)))
        );
        // Entirely above or below the viewport yields nothing.
        assert_eq!(selection_screen(((0, 0), (2, 2)), 10, 5), None);
        assert_eq!(selection_screen(((0, 20), (2, 22)), 0, 10), None);
    }

    #[test]
    fn a_drag_selects_in_content_space_and_a_click_stays_a_click() {
        let mut d = DragSelect::default();
        assert_eq!(d.release(), Release::None);
        // Rows are anchored to the scrolled content, not the screen.
        d.press(120, 4, 2);
        assert_eq!(d.current(), Some(((4, 122), (4, 122))));
        d.drag(120, 9, 5);
        assert_eq!(d.current(), Some(((4, 122), (9, 125))));
        // A scroll between press and drag moves the endpoint with the text.
        d.drag(130, 9, 5);
        assert_eq!(d.release(), Release::Drag(((4, 122), (9, 135))));
        // Released state is empty: nothing stays highlighted after the copy.
        assert_eq!(d.current(), None);

        // Press and release on one cell is a click, not an empty selection —
        // that is what the code-block `⧉ copy` control is hit by.
        d.press(10, 3, 1);
        d.drag(10, 3, 1);
        assert_eq!(d.release(), Release::Click((3, 11)));

        // A press claimed by another surface abandons the gesture, and a drag
        // with no press in progress changes nothing.
        d.press(0, 1, 1);
        d.cancel();
        d.drag(0, 5, 5);
        assert_eq!(d.current(), None);
        assert_eq!(d.release(), Release::None);
    }

    /// `window` must hand back only the lines the pane can show. Cloning
    /// every line below the viewport made a scrolled-back frame cost grow
    /// with the length of the conversation.
    #[test]
    fn window_stops_at_the_bottom_of_the_viewport() {
        use ratatui::widgets::Widget as _;
        let mut log = OutputLog::new();
        for i in 0..500 {
            log.push_plain(format!("line {i:03}"));
        }
        let width = 20;
        let height = 10u16;
        let top = 100;
        let (text, scroll) = log.window(width, top, height);
        assert!(
            text.lines.len() <= usize::from(height) + 1,
            "{} lines cloned for a {height}-row pane",
            text.lines.len()
        );
        // ...and the pane paints exactly what the unbounded window painted.
        let rect = Rect::new(0, 0, width, height);
        let paint = |text: Text<'static>, scroll: u16| {
            let mut buf = Buffer::empty(rect);
            Paragraph::new(text)
                .wrap(Wrap { trim: false })
                .scroll((scroll, 0))
                .render(rect, &mut buf);
            buf
        };
        let (full, full_scroll) = window_rows(log.to_text(), width, top, u16::MAX);
        assert_eq!(paint(text, scroll), paint(full, full_scroll));
    }

    #[test]
    fn row_cache_matches_a_full_rewrap_after_edits() {
        // The cached row heights must agree with measuring the whole text,
        // through every path that truncates `lines` — a stale entry would
        // scroll the pane to the wrong row.
        let full = |log: &OutputLog, width: u16| {
            Paragraph::new(log.to_text())
                .wrap(Wrap { trim: false })
                .line_count(width)
        };
        let width = 24;
        let mut log = OutputLog::new();
        for i in 0..40 {
            log.push_plain(format!(
                "line {i} with enough words in it to wrap at this width"
            ));
        }
        // A queued prompt in the pending region is part of `to_text()` too —
        // exercise it here so the row cache is pinned against the indented
        // region's rewrap across every width and truncation below, not just
        // the fixed-width assertions elsewhere.
        log.push_pending("a long queued prompt that wraps at this width");
        let check = |log: &OutputLog| {
            assert_eq!(log.total_rows(width), full(log, width));
            for top in [0usize, 1, 5, 37, full(log, width).saturating_sub(1)] {
                // Several pane heights, including one taller than the log, so
                // the bound is exercised where it bites and where it does not.
                for height in [0u16, 1, 7, 200] {
                    assert_eq!(
                        log.window(width, top, height),
                        window_rows(log.to_text(), width, top, height),
                        "top {top}, height {height}"
                    );
                }
            }
        };
        check(&log);
        // A different width rebuilds the cache rather than reusing it.
        assert_eq!(log.total_rows(60), full(&log, 60));
        check(&log);
        // Truncations: rollback, a popped line, and a streaming markdown
        // re-render (which rewrites the tail of `lines` in place).
        log.truncate_to(20);
        check(&log);
        log.push_plain("after the rollback, a longer line that wraps more than once here");
        log.pop_line();
        check(&log);
        RenderSink::visible_text(&mut log, "**bold** and some more streamed text that wraps");
        log.end_line();
        check(&log);
        RenderSink::visible_text(
            &mut log,
            " — and a continuation re-rendering the same segment",
        );
        log.end_line();
        check(&log);
        // The in-progress line and the pinned progress line count too.
        RenderSink::visible_text(&mut log, "tail without a newline");
        log.set_progress(Some(Line::from("working…")));
        check(&log);
    }

    #[test]
    fn selection_text_content_reads_across_rows() {
        let mut log = OutputLog::new();
        log.push_plain("hello");
        log.push_plain("world");
        log.push_plain("foobar");

        // A multi-row selection: full first/middle rows, partial last row.
        assert_eq!(
            selection_text_content(&log, 20, ((0, 0), (4, 2))),
            "hello\nworld\nfooba"
        );
        // A single-row partial selection.
        assert_eq!(selection_text_content(&log, 20, ((1, 0), (3, 0))), "ell");
        // A row past the end clamps rather than panicking.
        assert_eq!(
            selection_text_content(&log, 20, ((0, 0), (4, 99))),
            "hello\nworld\nfooba"
        );
    }

    /// Past 65 535 wrapped rows the absolute scroll no longer fits ratatui's
    /// `u16`; windowing must leave a residual below the pane height and keep
    /// the newest line in the rendered text.
    #[test]
    fn window_rows_keeps_residual_scroll_below_pane_height() {
        let mut log = OutputLog::new();
        for i in 0..35_000 {
            // Each line word-wraps to three rows at width 10.
            log.push_plain(format!("row {i:05} second half"));
        }
        let width = 10;
        let height = 30usize;
        let total = Paragraph::new(log.to_text())
            .wrap(Wrap { trim: false })
            .line_count(width);
        assert!(total >= 70_000, "log has {total} rows");
        let top = total - height;
        let (text, residual) = window_rows(log.to_text(), width, top, u16::MAX);
        assert!(usize::from(residual) < height, "residual {residual}");
        let last = text.lines.last().map(ToString::to_string);
        assert_eq!(last.as_deref(), Some("row 34999 second half"));
        // The window starts exactly `top` rows in: the remaining rows minus the
        // residual fill the pane.
        let remaining = Paragraph::new(text)
            .wrap(Wrap { trim: false })
            .line_count(width);
        assert_eq!(remaining - usize::from(residual), height);

        // Content selection past the `u16` boundary still reads the right rows.
        let sel = selection_text_content(&log, width, ((0, top), (9, top)));
        // 105 000 rows of 3 per line: row `top` opens line 34990.
        assert!(sel.starts_with("row 34990"), "{sel:?}");
    }

    #[test]
    fn frame_geom_survives_oversized_input_rows() {
        let area = Rect::new(0, 0, 80, 24);
        let geom = frame_geom(area, true, u16::MAX, 0, 3, STATUS_ROWS);
        assert!(geom.output.height <= area.height);
    }

    #[test]
    fn think_and_visible_are_styled_differently() {
        let mut log = OutputLog::new();
        log.think_text("pondering");
        log.end_line();
        let spans = &log.lines[0];
        assert_eq!(spans.spans[0].style.fg, Some(Color::Indexed(238)));
    }

    #[test]
    fn progress_line_is_pinned_below_output_and_clears() {
        let mut log = OutputLog::new();
        log.visible_text("answer");
        log.end_line();
        let base = log.to_text().lines.len();

        // Pinned progress adds one trailing line without touching scrollback.
        log.set_progress(Some(super::progress_line(
            "⠹ Cooking… (2s · ↓ 5 tokens · 4.0 t/s)",
        )));
        let with = log.to_text();
        assert_eq!(with.lines.len(), base + 1);
        let last = with.lines.last().unwrap();
        let text: String = last.spans.iter().map(|s| s.content.as_ref()).collect();
        assert!(text.contains("Cooking…"), "{text}");

        // Clearing removes it again.
        log.set_progress(None);
        assert_eq!(log.to_text().lines.len(), base);
    }

    /// A queued prompt is not in the conversation yet, so it renders below the
    /// status reporter line, indented two columns in from the committed
    /// conversation above it.
    #[test]
    fn queued_prompt_renders_indented_below_the_progress_line() {
        let mut log = OutputLog::new();
        log.push_plain("older conversation");
        log.set_progress(Some(super::progress_line(
            "⠹ Cooking… (2s · ↓ 5 tokens · 4.0 t/s)",
        )));
        log.push_pending("fix the parser\nand the lexer");

        let text = log.to_text();
        let rows: Vec<String> = text.lines.iter().map(line_text).collect();
        // scrollback, then the progress line, then the two indented rows.
        assert_eq!(rows.len(), 4, "{rows:?}");
        assert!(rows[1].contains("Cooking…"), "{rows:?}");
        assert_eq!(rows[2], "  * fix the parser");
        assert_eq!(rows[3], "    and the lexer");
    }

    /// Dequeuing is a change of position, not of style: the same rows land in
    /// the scrollback above the progress line, without the indent.
    #[test]
    fn commit_pending_moves_the_front_prompt_into_the_scrollback() {
        let mut log = OutputLog::new();
        log.push_pending("first");
        log.push_pending("second");

        log.commit_pending();

        let committed: Vec<String> = log.lines.iter().map(line_text).collect();
        assert_eq!(committed, ["* first"], "{committed:?}");
        let rows: Vec<String> = log.to_text().lines.iter().map(line_text).collect();
        assert_eq!(rows, ["* first", "  * second"], "{rows:?}");

        log.commit_pending();
        let rows: Vec<String> = log.to_text().lines.iter().map(line_text).collect();
        assert_eq!(rows, ["* first", "* second"], "{rows:?}");
    }

    /// A queued line the worker never drained (an interrupted turn) leaves the
    /// UI calling `commit_pending` with nothing to commit.
    #[test]
    fn commit_pending_with_nothing_queued_is_a_no_op() {
        let mut log = OutputLog::new();
        log.push_plain("only line");
        log.commit_pending();
        let rows: Vec<String> = log.to_text().lines.iter().map(line_text).collect();
        assert_eq!(rows, ["only line"], "{rows:?}");
    }

    /// The scroll clamp reads `total_rows` every frame; pending rows are on
    /// screen, so they have to be in that count or the viewport clips them.
    #[test]
    fn pending_rows_count_toward_total_rows() {
        let mut log = OutputLog::new();
        log.push_plain("older conversation");
        let base = log.total_rows(80);
        log.push_pending("fix the parser\nand the lexer");
        assert_eq!(log.total_rows(80), base + 2);
    }

    /// The text `render_around` puts in a `width` x `height` pane around `at`,
    /// one string per row, and whether it drew at all.
    fn drawn_around(log: &OutputLog, width: u16, height: u16, at: Rect) -> (bool, Vec<String>) {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let mut term = Terminal::new(TestBackend::new(width, height)).unwrap();
        let mut drew = false;
        term.draw(|f| {
            let area = f.area();
            drew = render_around(f, area, log, at);
        })
        .unwrap();
        let buf = term.backend().buffer();
        let rows = (0..height)
            .map(|y| (0..width).map(|x| buf[(x, y)].symbol()).collect())
            .collect();
        (drew, rows)
    }

    #[test]
    fn text_wraps_beside_the_buddy_and_never_under_it() {
        let mut log = OutputLog::new();
        for i in 0..30 {
            log.push_plain(format!("{i:02} {}", "word ".repeat(10)));
        }
        let at = Rect::new(34, 10, 24, 10);
        let (drew, rows) = drawn_around(&log, 60, 20, at);
        assert!(drew);
        for (y, row) in rows.iter().enumerate() {
            let right: String = row.chars().skip(usize::from(at.left()) - 1).collect();
            if y >= usize::from(at.top()) {
                assert!(
                    right.trim().is_empty(),
                    "row {y} reaches the buddy: {row:?}"
                );
            }
        }
        // Still following: the newest line is on screen, wrapped narrow.
        assert!(rows.iter().any(|r| r.starts_with("29 word")), "{rows:#?}");
        // The rows above the box use the full width.
        assert!(
            rows[..usize::from(at.top())]
                .iter()
                .any(|r| r.trim_end().len() > 40)
        );
    }

    #[test]
    fn a_short_log_starts_at_the_top_and_keeps_the_box_clear() {
        let mut log = OutputLog::new();
        for i in 0..12 {
            log.push_plain(format!("{i:02} {}", "word ".repeat(10)));
        }
        let at = Rect::new(34, 10, 24, 10);
        let (drew, rows) = drawn_around(&log, 60, 20, at);
        assert!(drew);
        assert!(rows[0].starts_with("00 word"), "{rows:#?}");
        for row in &rows[usize::from(at.top())..] {
            assert!(
                row[usize::from(at.left()) - 1..].trim().is_empty(),
                "{row:?}"
            );
        }
        assert!(rows.iter().any(|r| r.starts_with("11 word")), "{rows:#?}");
    }

    #[test]
    fn markdown_beside_the_buddy_is_rendered_narrow_with_its_gutter() {
        use crate::viz::RenderSink;
        let mut log = OutputLog::new();
        let para = "parola ".repeat(40);
        log.visible_text(&format!(
            "{para}\n\n{para}\n\n{para}\n\n- uno {para}\n- due"
        ));
        log.end_line();
        assert!(
            log.md_segments[0].groups().is_some(),
            "the groups render to the segment's own lines"
        );
        let at = Rect::new(70, 10, 24, 10);
        let (drew, rows) = drawn_around(&log, 96, 20, at);
        assert!(drew);
        for (y, row) in rows.iter().enumerate() {
            if row.trim().is_empty() {
                continue;
            }
            // Every row of the answer hangs under the bullet: nothing starts
            // in column zero, as a re-wrapped full-width row would.
            assert!(
                row.starts_with("  ") || row.starts_with('\u{25cf}'),
                "row {y} lost the gutter: {row:?}\n{rows:#?}"
            );
            if y >= usize::from(at.top()) {
                assert!(
                    row[usize::from(at.left()) - 1..].trim().is_empty(),
                    "{row:?}"
                );
            }
        }
        assert!(rows.iter().any(|r| r.contains("due")), "{rows:#?}");
    }

    #[test]
    fn a_segment_dropped_by_a_rollback_is_not_rendered_again() {
        use crate::viz::RenderSink;
        let mut log = OutputLog::new();
        let mark = log.checkpoint();
        log.visible_text(&"gone ".repeat(60));
        log.end_line();
        log.truncate_to(mark);
        log.push_plain("kept");
        let at = Rect::new(34, 10, 24, 10);
        let (_, rows) = drawn_around(&log, 60, 20, at);
        assert!(rows.iter().all(|r| !r.contains("gone")), "{rows:#?}");
    }

    #[test]
    fn too_narrow_a_column_makes_no_room() {
        let mut log = OutputLog::new();
        log.push_plain("hello");
        let (drew, _) = drawn_around(&log, 30, 20, Rect::new(4, 10, 24, 10));
        assert!(!drew);
    }

    #[test]
    fn jump_hint_rect_tracks_follow_state() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let mut log = OutputLog::new();
        for i in 0..50 {
            log.visible_text(&format!("line {i}"));
            log.end_line();
        }
        // Scrolled up (not following): the hint is drawn and its rect recorded
        // at the bottom-right of the area, so the mouse handler can hit-test it.
        let mut view = OutputView::Scrolled {
            top: 0,
            jump_hint_rect: None,
        };
        let mut term = Terminal::new(TestBackend::new(40, 6)).unwrap();
        term.draw(|f| {
            let area = f.area();
            render_output(f, area, &log, &mut view, None);
        })
        .unwrap();
        let r = view
            .jump_hint_rect()
            .expect("hint rect set while scrolled up");
        assert_eq!(r.y, 5, "hint on the bottom row");
        assert_eq!(r.x + r.width, 40, "hint flush to the right edge");
        assert_eq!(r.height, 1);

        // Following the bottom: no hint, rect cleared.
        view.follow_bottom();
        term.draw(|f| {
            let area = f.area();
            render_output(f, area, &log, &mut view, None);
        })
        .unwrap();
        assert!(
            view.jump_hint_rect().is_none(),
            "hint hidden while following the newest output"
        );
    }

    #[test]
    fn md_tick_commits_a_deferred_tail_while_the_stream_is_quiet() {
        let mut log = OutputLog::new();
        // A burst faster than the throttle: the tail defers.
        for t in ["document ", "the ", "`force` ", "parameter."] {
            log.visible_text(t);
        }
        let joined = |log: &OutputLog| -> String {
            log.lines
                .iter()
                .flat_map(|l| &l.spans)
                .map(|s| s.content.as_ref())
                .collect()
        };
        assert!(
            matches!(log.md, MdStream::Streaming { dirty: true, .. }),
            "the burst must leave a deferred tail"
        );
        assert!(
            !joined(&log).contains("parameter."),
            "precondition: the tail is not committed yet"
        );
        // The stream goes quiet (the model opened a tool stanza) and the gap
        // elapses. The draw clock, not the next token, must commit the tail.
        if let MdStream::Streaming { last_render, .. } = &mut log.md {
            *last_render = Instant::now().checked_sub(MD_RENDER_MIN_GAP * 2);
        }
        log.md_tick();
        assert!(
            matches!(log.md, MdStream::Streaming { dirty: false, .. }),
            "md_tick clears the dirty flag when due"
        );
        assert!(
            joined(&log).contains("parameter."),
            "md_tick must commit the deferred tail: {:?}",
            joined(&log)
        );
    }

    #[test]
    fn visible_text_renders_markdown_emphasis() {
        let mut log = OutputLog::new();
        log.visible_text("some **bold** words");
        let spans = &log.lines[0].spans;
        assert!(
            spans
                .iter()
                .any(|s| s.content.as_ref() == "bold"
                    && s.style.add_modifier.contains(Modifier::BOLD))
        );
    }

    #[test]
    fn visible_text_highlights_code_blocks() {
        let mut log = OutputLog::new();
        log.visible_text("```rust\nfn main() {}\n```\n");
        // Real highlighting produces multiple distinct colors (keyword vs
        // identifier), not one flat code color.
        let mut colors: Vec<String> = log
            .lines
            .iter()
            .flat_map(|l| &l.spans)
            .filter_map(|s| s.style.fg.map(|c| format!("{c:?}")))
            .collect();
        colors.sort_unstable();
        colors.dedup();
        assert!(
            colors.len() >= 2,
            "expected multi-color highlighted code: {:?}",
            log.lines
        );
    }

    #[test]
    fn streaming_bursts_are_throttled_but_flush_completely() {
        // Regression: a code block used to be re-highlighted on every streamed
        // token — the markdown crate recompiles a tree-sitter query per render,
        // so an N-token block cost N expensive renders and wedged the TUI.
        // A same-segment burst must collapse to few renders, and a boundary
        // (EndLine) must still commit every token.
        let mut log = OutputLog::new();
        let toks = [
            "```rust\n",
            "fn ",
            "main",
            "() ",
            "{\n",
            "    let x = 1;\n",
            "}\n",
            "```\n",
        ];
        for t in toks {
            log.visible_text(t);
        }
        // The whole burst runs in far under MD_RENDER_MIN_GAP, so only the
        // first token renders eagerly; the rest defer behind the throttle.
        assert!(
            log.renders < toks.len(),
            "expected throttled renders, got {} for {} tokens",
            log.renders,
            toks.len()
        );
        assert!(
            matches!(log.md, MdStream::Streaming { dirty: true, .. }),
            "deferred tokens should leave the buffer dirty"
        );

        // The end-of-segment flush commits the full, highlighted block.
        log.end_line();
        assert!(
            !matches!(log.md, MdStream::Streaming { dirty: true, .. }),
            "flush clears the dirty flag"
        );
        let joined: String = log
            .lines
            .iter()
            .flat_map(|l| &l.spans)
            .map(|s| s.content.as_ref())
            .collect();
        assert!(
            joined.contains("let x = 1;"),
            "final render must contain every streamed token: {joined:?}"
        );
    }

    #[test]
    fn code_block_records_region_and_copy_control() {
        let mut log = OutputLog::new();
        log.visible_text("```rust\nfn main() {}\nlet x = 1;\n```\n");
        assert_eq!(log.code_blocks.len(), 1, "one block recorded");
        let region = &log.code_blocks[0];
        // The raw code round-trips with the `│ ` gutter stripped.
        assert_eq!(region.code, "fn main() {}\nlet x = 1;");
        // The header carries the `⧉ copy` control after the language label.
        let header = line_text(&log.lines[region.header]);
        assert!(header.starts_with("● ╭"), "header: {header:?}");
        assert!(header.contains("rust"), "header: {header:?}");
        assert!(header.contains("copy"), "header: {header:?}");
    }

    #[test]
    fn code_copy_preserves_long_lines_across_soft_wrap() {
        // A single source line longer than the (test-default 80) render width
        // is soft-wrapped into several rendered rows. Copying must yield the
        // original one line, not the wrapped rows joined by newlines.
        let mut log = OutputLog::new();
        let source = "x".repeat(200);
        log.visible_text(&format!("```bash\n{source}\n```\n"));
        assert_eq!(log.code_blocks.len(), 1, "one block recorded");
        assert_eq!(log.code_blocks[0].code, source);
        assert!(
            !log.code_blocks[0].code.contains('\n'),
            "soft-wrap must not introduce newlines"
        );
    }

    #[test]
    fn code_copy_at_hits_control_and_misses_elsewhere() {
        let mut log = OutputLog::new();
        log.visible_text("```rust\nfn main() {}\n```\n");
        let region = log.code_blocks[0].clone();
        let (c0, c1) = region.copy_cols;

        // A click inside the control's columns on the header row copies it.
        assert_eq!(
            log.code_copy_at(80, 0, c0, 0).as_deref(),
            Some("fn main() {}")
        );
        assert_eq!(
            log.code_copy_at(80, 0, c1, 0).as_deref(),
            Some("fn main() {}")
        );
        // The language label (column 0) is not the control.
        assert_eq!(log.code_copy_at(80, 0, 0, 0), None);
        // Just past the control is a miss.
        assert_eq!(log.code_copy_at(80, 0, c1 + 1, 0), None);
        // A body row is not the header.
        assert_eq!(log.code_copy_at(80, 0, c0, 1), None);
    }

    #[test]
    fn code_copy_at_respects_scroll_offset() {
        let mut log = OutputLog::new();
        // Push a plain line, then a code block; scrolling shifts the header up.
        log.visible_text("intro line\n\n```sh\necho hi\n```\n");
        let region = log.code_blocks[0].clone();
        let header_row = region.header;
        let (c0, _) = region.copy_cols;
        // With the header scrolled to the top visible row, the click lands.
        assert_eq!(
            log.code_copy_at(80, header_row, c0, 0).as_deref(),
            Some("echo hi")
        );
    }

    #[test]
    fn tool_text_is_plain_and_closes_markdown_segment() {
        let mut log = OutputLog::new();
        log.visible_text("**a**");
        log.tool_text("\n$ ls **not markdown**\n");
        log.visible_text("**b**");
        // The banner line keeps its literal asterisks.
        assert!(
            log.lines
                .iter()
                .flat_map(|l| &l.spans)
                .any(|s| s.content.contains("**not markdown**"))
        );
        // The second segment re-renders independently as bold "b".
        assert!(
            log.lines
                .iter()
                .flat_map(|l| &l.spans)
                .any(|s| s.content.as_ref() == "b"
                    && s.style.add_modifier.contains(Modifier::BOLD))
        );
    }

    fn task_view_with(entries: &[(&str, crate::tasks::TaskStatus)]) -> TaskView {
        let mut list = crate::tasks::TaskList::new();
        for (subject, status) in entries {
            let id = list.add(*subject, None);
            list.update(id, Some(*status), None, None).unwrap();
        }
        TaskView::from(&list)
    }

    /// Both status rows flattened into one span list, for assertions about
    /// content rather than placement.
    fn status_spans(text: &str, tick_ms: u64, base: Style, tasks: &TaskView) -> Vec<Span<'static>> {
        status_spans_as(
            text,
            tick_ms,
            base,
            tasks,
            crate::anim::VerbAnim::Sweep {
                reverse: false,
                step_ms: crate::anim::SWEEP_SLOW_MS,
            },
        )
    }

    fn status_spans_as(
        text: &str,
        tick_ms: u64,
        base: Style,
        tasks: &TaskView,
        anim: crate::anim::VerbAnim,
    ) -> Vec<Span<'static>> {
        status_bar_lines_with(text, tick_ms, base, tasks, false, anim)
            .into_iter()
            .flat_map(|l| l.spans)
            .collect()
    }

    /// `status_bar_lines` with the slow sweep pinned, so no test reads the
    /// process-global verb phase.
    fn status_bar_lines_pinned(
        text: &str,
        tick_ms: u64,
        base: Style,
        tasks: &TaskView,
        input_hidden: bool,
    ) -> Vec<Line<'static>> {
        status_bar_lines_with(
            text,
            tick_ms,
            base,
            tasks,
            input_hidden,
            crate::anim::VerbAnim::Sweep {
                reverse: false,
                step_ms: crate::anim::SWEEP_SLOW_MS,
            },
        )
    }

    #[test]
    fn status_bar_counter_is_themed_in_flight_and_dim_when_done() {
        use crate::tasks::TaskStatus::{Completed, InProgress};
        let base = Style::default();
        // An empty list adds no task counter to the status bar (the
        // "✓ Tasks: n/n"
        // segment); rotating tips may still contribute other spans.
        let empty = status_spans("idle", 0, base, &TaskView::default());
        assert!(!empty.iter().any(|s| s.content.contains('✓')));

        // In flight: the counter carries the theme color.
        let theme = Color::Indexed(crate::status::THEME_COLOR);
        let tv = task_view_with(&[("a", Completed), ("b", InProgress)]);
        let line = status_spans("idle", 0, base, &tv);
        let counter = line
            .iter()
            .find(|s| s.content.contains("1/2"))
            .expect("counter span present");
        assert_eq!(counter.style.fg, Some(theme));

        // Fully complete: the counter goes dim gray, not theme.
        let tv = task_view_with(&[("a", Completed)]);
        let line = status_spans("idle", 0, base, &tv);
        let counter = line.iter().find(|s| s.content.contains("1/1")).unwrap();
        assert_eq!(counter.style.fg, Some(Color::Indexed(240)));
    }

    /// The shutter is the last segment of row one, and stays plain: peeled off
    /// like the origin, so neither the branch nor the git stat absorbs it.
    #[test]
    fn status_bar_keeps_the_shutter_out_of_the_branch() {
        let base = Style::default();
        let theme = Color::Indexed(crate::status::THEME_COLOR);
        let glyph = crate::status::POWERLINE_BRANCH;
        let camera = crate::status::CAMERA_MARK;
        let origin = crate::status::engine_origin_label();
        let text = format!("~/Code/plank {glyph} main | {camera} | {origin} | ctx 12% | idle");
        let rows = status_bar_lines_pinned(&text, 0, base, &TaskView::default(), false);
        let first: Vec<_> = rows[0].spans.iter().collect();

        let branch = first
            .iter()
            .find(|s| s.content == "main")
            .expect("branch span ends at the branch");
        assert_eq!(branch.style.fg, Some(theme));

        let shutter = first
            .iter()
            .find(|s| s.content == camera)
            .expect("the shutter is its own span on row one");
        assert_eq!(shutter.style.fg, None, "plain, like the separators");
    }

    /// With the think segment present, the branch must still end at the branch:
    /// `push_dir_prefix` splits on the *last* " | ", so if the segment were left
    /// inside the prefix slice the branch would read "main | 🧠 medium".
    #[test]
    fn status_bar_keeps_the_think_segment_out_of_the_branch() {
        let base = Style::default();
        let theme = Color::Indexed(crate::status::THEME_COLOR);
        let glyph = crate::status::POWERLINE_BRANCH;
        let mark = crate::status::THINK_MARK;
        let text = format!("~/Code/plank {glyph} main | {mark} max | ctx 12% | idle");
        let line = status_spans(&text, 0, base, &TaskView::default());

        let branch = line
            .iter()
            .find(|s| s.content == "main")
            .expect("branch span ends at the branch");
        assert_eq!(branch.style.fg, Some(theme));

        // The mark renders as its own span, plain like the ctx gauge, and only
        // once. The level rides in the span after it, temperature-colored — red
        // here, `max` being the hottest level.
        let think: Vec<_> = line.iter().filter(|s| s.content.contains(mark)).collect();
        assert_eq!(think.len(), 1, "{line:?}");
        assert_eq!(think[0].content, mark);
        assert_eq!(think[0].style.fg, None, "plain, like the ctx gauge");
        let level = line
            .iter()
            .find(|s| s.content.contains("max"))
            .expect("level span present");
        assert_eq!(
            level.style.fg,
            Some(Color::Indexed(crate::status::think_color(
                crate::engine::ThinkMode::Max
            ))),
            "the level is temperature-colored"
        );

        // Nothing is dropped: the rendered spans still spell the input.
        let joined: String = line.iter().map(|s| s.content.as_ref()).collect();
        assert!(
            joined.contains(&format!("{mark} max | ctx 12%")),
            "{joined}"
        );
    }

    /// The shell-escape marker is colored by *consequence*, which is the one
    /// thing the two forms differ in and the one thing invisible once typed:
    /// red `!` feeds the command and its output to the model, green `!!` keeps
    /// it between the user and the shell. Only the marker is colored.
    #[test]
    fn the_bang_marker_is_colored_by_where_its_output_goes() {
        let colored = |input: &str| -> Vec<(String, Option<Color>)> {
            input_spans(input)
                .into_iter()
                .map(|s| (s.content.to_string(), s.style.fg))
                .collect()
        };

        assert_eq!(
            colored("!ls -la"),
            vec![
                ("!".to_string(), Some(Color::Red)),
                ("ls -la".to_string(), None),
            ],
            "a single bang reaches the model, so it is the loud one"
        );
        assert_eq!(
            colored("!!ls -la"),
            vec![
                ("!!".to_string(), Some(theme_accent())),
                ("ls -la".to_string(), None),
            ],
            "a double bang stays local"
        );
        // Bare markers still color, so the cue appears on the first keystroke.
        assert_eq!(colored("!"), vec![("!".to_string(), Some(Color::Red))]);
        assert_eq!(
            colored("!!"),
            vec![("!!".to_string(), Some(theme_accent()))]
        );
    }

    /// The turn footer always shows all three units, so consecutive turns line
    /// up when scrolling back through a session.
    #[test]
    fn the_turn_footer_reads_as_one_shape() {
        use std::time::Duration;
        assert_eq!(fmt_turn_duration(Duration::from_secs(0)), "0h 00m 00s");
        assert_eq!(fmt_turn_duration(Duration::from_secs(9)), "0h 00m 09s");
        assert_eq!(fmt_turn_duration(Duration::from_secs(247)), "0h 04m 07s");
        assert_eq!(fmt_turn_duration(Duration::from_secs(3729)), "1h 02m 09s");
        assert_eq!(fmt_turn_duration(Duration::from_hours(24)), "24h 00m 00s");
        assert_eq!(
            turn_footer(Duration::from_secs(3729)),
            "\u{273b} Planked for 1h 02m 09s"
        );
        // Bold grey: findable at a turn boundary without competing with output.
        let st = turn_footer_style();
        assert_eq!(st.fg, Some(Color::Indexed(245)));
        assert!(st.add_modifier.contains(Modifier::BOLD));
    }

    /// The plug renders through the same path as any other tip: same 💡 prefix,
    /// same yellow-bold styling, same slot. "Shows like one" is the point — an
    /// advertisement that looked different would read as an advertisement.
    #[test]
    fn the_promo_tip_renders_exactly_like_a_tip() {
        let base = Style::default();
        let text = format!("~/x | {} med | ctx 12% | idle", crate::status::THINK_MARK);
        let tip_spans = |rotation: u64| -> Vec<(String, Option<Color>, bool)> {
            let tick = crate::status::TIP_ROTATE_MS * rotation;
            status_bar_lines_pinned(&text, tick, base, &TaskView::default(), false)
                .into_iter()
                .flat_map(|l| l.spans)
                .filter(|s| s.content.contains('💡'))
                .map(|s| {
                    (
                        s.content.to_string(),
                        s.style.fg,
                        s.style.add_modifier.contains(Modifier::BOLD),
                    )
                })
                .collect()
        };

        let ordinary = tip_spans(1);
        let promo = tip_spans(crate::status::PROMO_EVERY);
        assert_eq!(ordinary.len(), 1, "an ordinary rotation shows one tip");
        assert_eq!(promo.len(), 1, "so does the promo rotation");
        assert!(promo[0].0.contains("free-tokens"), "{}", promo[0].0);
        assert_eq!(
            (promo[0].1, promo[0].2),
            (ordinary[0].1, ordinary[0].2),
            "same colour and weight as a real tip"
        );
        assert!(promo[0].0.starts_with("💡 "), "same prefix: {}", promo[0].0);
    }

    /// While the agent works (input hidden), a visible tip drops onto its own
    /// indented `└` line below the progress row, keeping its yellow-bold
    /// styling, and is not also shown in the tail.
    #[test]
    fn a_tip_drops_to_its_own_line_while_the_agent_works() {
        crate::status::clear_flash_tip();
        let base = Style::default();
        let text = format!("~/x | {} med | ctx 12% | idle", crate::status::THINK_MARK);
        // tick 0 sits inside the tip's visibility window.
        let rows = status_bar_lines_pinned(&text, 0, base, &TaskView::default(), true);
        assert_eq!(rows.len(), 3, "a busy tip takes a third row: {rows:?}");
        let tip_row: String = rows[2].spans.iter().map(|s| s.content.as_ref()).collect();
        assert!(
            tip_row.starts_with("  └ "),
            "indented connector: {tip_row:?}"
        );
        assert!(tip_row.contains("💡 "), "keeps the tip glyph: {tip_row:?}");
        let tail_row: String = rows[1].spans.iter().map(|s| s.content.as_ref()).collect();
        assert!(
            !tail_row.contains('💡'),
            "not duplicated in the tail: {tail_row:?}"
        );
        let tip_span = rows[2]
            .spans
            .iter()
            .find(|s| s.content.contains('💡'))
            .expect("tip span");
        assert_eq!(tip_span.style.fg, Some(Color::Yellow), "coloring preserved");
        assert!(tip_span.style.add_modifier.contains(Modifier::BOLD));
    }

    /// At rest (input shown) the tip stays in the tail slot, so the status bar
    /// keeps its two rows and no third row shifts the prompt.
    #[test]
    fn a_tip_stays_in_the_tail_when_idle() {
        crate::status::clear_flash_tip();
        let base = Style::default();
        let text = format!("~/x | {} med | ctx 12% | idle", crate::status::THINK_MARK);
        let rows = status_bar_lines_pinned(&text, 0, base, &TaskView::default(), false);
        assert_eq!(rows.len(), 2, "idle keeps two rows: {rows:?}");
        let tail_row: String = rows[1].spans.iter().map(|s| s.content.as_ref()).collect();
        assert!(
            tail_row.contains('💡'),
            "tip in the tail when idle: {tail_row:?}"
        );
    }

    /// The live preview counter rewrites a single line in place, and finalizing
    /// it drops the transient so the permanent summary lands cleanly.
    #[test]
    fn preview_status_rewrites_one_line_in_place() {
        let mut log = OutputLog::new();
        log.push_dim("● Writing x.rs");
        log.apply_preview_status(Some("  … 5 lines"));
        log.apply_preview_status(Some("  … 6 lines"));
        log.apply_preview_status(Some("  … 7 lines"));
        let rows: Vec<String> = log.to_text().lines.iter().map(Line::to_string).collect();
        assert_eq!(
            rows.iter().filter(|r| r.contains('…')).count(),
            1,
            "only one transient line at a time: {rows:?}"
        );
        assert!(
            rows.iter().any(|r| r == "  … 7 lines"),
            "shows the latest count: {rows:?}"
        );
        assert!(
            rows.iter().any(|r| r == "● Writing x.rs"),
            "header untouched: {rows:?}"
        );
        // Finalize: transient dropped, permanent summary appended in its place.
        log.apply_preview_status(None);
        log.think_text("  └ 7 lines\n");
        let rows: Vec<String> = log.to_text().lines.iter().map(Line::to_string).collect();
        assert!(
            !rows.iter().any(|r| r.contains('…')),
            "transient dropped: {rows:?}"
        );
        assert!(
            rows.iter().any(|r| r.contains("└ 7 lines")),
            "permanent summary present: {rows:?}"
        );
    }

    /// A line pushed from outside the stream (the echo of a `/usage` typed
    /// mid-write) retires the transient counter first, so the next tick does not
    /// pop the echo and leave a stale counter above a fresh one.
    #[test]
    fn preview_status_survives_an_interleaved_push() {
        let mut log = OutputLog::new();
        log.push_dim("● Writing x.rs");
        log.apply_preview_status(Some("  … 85 lines"));
        log.push_user_echo("/usage");
        log.apply_preview_status(Some("  … 167 lines"));
        let rows: Vec<String> = log.to_text().lines.iter().map(Line::to_string).collect();
        assert_eq!(
            rows.iter().filter(|r| r.contains('…')).count(),
            1,
            "only one transient line at a time: {rows:?}"
        );
        assert!(
            rows.iter().any(|r| r.contains("/usage")),
            "echo kept: {rows:?}"
        );
        assert_eq!(
            rows.last().map(String::as_str),
            Some("  … 167 lines"),
            "{rows:?}"
        );
    }

    /// A fenced code block that opens on the line directly after a paragraph —
    /// no blank line between, which `CommonMark` §4.5 allows and which is how
    /// prose normally introduces a code sample — must still render *after* that
    /// paragraph.
    ///
    /// `ratatui-markdown` 0.3.6 parsed the block ahead of the paragraph, so an
    /// assistant message showed its code sample above the line introducing it.
    /// Fixed in the pinned fork; this pins the behaviour plank depends on, so a
    /// future dependency bump that regresses it fails here rather than on
    /// screen.
    #[test]
    fn a_fence_after_a_paragraph_renders_below_it() {
        let mut log = OutputLog::new();
        // Through the real streaming sink, the way a turn feeds it.
        crate::viz::RenderSink::visible_text(&mut log, "Run it with:\n```sh\ncd local\n```\n");
        log.end_line();

        let rows: Vec<String> = log
            .to_text()
            .lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.to_string()).collect())
            .collect();
        let intro = rows
            .iter()
            .position(|r| r.contains("Run it with:"))
            .unwrap_or_else(|| panic!("intro line missing: {rows:?}"));
        let code = rows
            .iter()
            .position(|r| r.contains("cd local"))
            .unwrap_or_else(|| panic!("code line missing: {rows:?}"));
        assert!(
            intro < code,
            "paragraph must precede its code block: {rows:?}"
        );
    }

    /// The think segment holds the static brain, local pass or not: the
    /// expert-routing animation now leads the window title instead, so the bar
    /// never swaps the glyph out from under the reader.
    #[test]
    fn the_think_segment_keeps_the_static_brain() {
        let base = Style::default();
        let mark = crate::status::THINK_MARK;
        let text = format!("~/x | {mark} med | ctx 12% | generating");
        let rows = || -> Vec<String> {
            status_bar_lines_pinned(&text, 0, base, &TaskView::default(), false)
                .into_iter()
                .map(|l| l.spans.iter().map(|sp| sp.content.to_string()).collect())
                .collect()
        };
        let brain_showing = || rows().iter().any(|r| r.contains(mark));

        assert!(!crate::status::local_pass_active());
        assert!(brain_showing(), "the brain at idle");

        {
            let _guard = crate::status::LocalPass::begin();
            assert!(crate::status::local_pass_active());
            let frames: std::collections::HashSet<Vec<String>> = (0..8u64)
                .map(|step| {
                    crate::status::set_local_pass_ms(step * crate::status::EXPERT_FRAME_MS);
                    rows()
                })
                .collect();
            assert_eq!(frames.len(), 1, "the segment must not animate: {frames:?}");
            assert!(brain_showing(), "still the brain during a local pass");
        }

        assert!(!crate::status::local_pass_active());
        assert!(brain_showing());
    }

    /// The bar is two rows: row one is the directory and branch and nothing
    /// else, row two opens with the engine origin and carries everything
    /// volatile. The origin moved rows deliberately — row one has to hold still
    /// while the rest churns — so pin where each piece lands.
    /// The git stat segment stays on row one with the location it describes,
    /// and its counts keep their own colors rather than reading as branch name.
    #[test]
    fn git_stat_counts_are_colored_on_the_location_row() {
        let base = Style::default();
        let glyph = crate::status::POWERLINE_BRANCH;
        let mark = crate::status::GIT_STAT_MARK;
        let _guard = crate::status::origin_test_guard();
        let origin = crate::status::engine_origin_label();
        let text =
            format!("~/Code/plank {glyph} main | {mark} 3 · +12 -4 | {origin} | ctx 12% | idle");
        let rows = status_bar_lines_pinned(&text, 0, base, &TaskView::default(), false);
        let row: String = rows[0].spans.iter().map(|s| s.content.as_ref()).collect();
        assert_eq!(
            row,
            format!("~/Code/plank {glyph} main | {mark} 3 · +12 -4")
        );

        let span = |t: &str| {
            rows[0]
                .spans
                .iter()
                .find(|s| s.content == t)
                .unwrap_or_else(|| panic!("span {t}"))
                .style
        };
        // The branch name stops at the glyph: the counts are not part of it.
        assert_eq!(
            span("main").fg,
            Some(Color::Indexed(crate::status::THEME_COLOR))
        );
        assert_eq!(
            span("+12").fg,
            Some(Color::Indexed(crate::status::GIT_ADD_COLOR))
        );
        assert_eq!(
            span("-4").fg,
            Some(Color::Indexed(crate::status::GIT_DEL_COLOR))
        );
        assert_eq!(span("3").fg, None);
    }

    #[test]
    fn status_bar_splits_location_from_everything_volatile() {
        let base = Style::default();
        let theme = Color::Indexed(crate::status::THEME_COLOR);
        let glyph = crate::status::POWERLINE_BRANCH;
        let _guard = crate::status::origin_test_guard();
        let origin = crate::status::engine_origin_label();
        let text = format!("~/Code/plank {glyph} main | {origin} | ctx 12% | idle");
        let rows = status_bar_lines_pinned(&text, 0, base, &TaskView::default(), false);
        assert_eq!(rows.len(), 2, "two rows");

        let row =
            |i: usize| -> String { rows[i].spans.iter().map(|s| s.content.as_ref()).collect() };

        // Row one: the location, themed, with the glyph plain — and no origin,
        // no gauge, no state.
        assert_eq!(row(0), format!("~/Code/plank {glyph} main"));
        let branch = rows[0]
            .spans
            .iter()
            .find(|s| s.content == "main")
            .expect("branch span");
        assert_eq!(branch.style.fg, Some(theme));
        assert!(
            !row(0).contains(origin.as_str()),
            "origin is not on row one: {}",
            row(0)
        );
        assert!(!row(0).contains("ctx "), "no gauge on row one: {}", row(0));

        // Row two: origin first, then the rest, in the old order.
        assert!(
            row(1).starts_with(&format!("{origin} | ctx 12%")),
            "row two: {}",
            row(1)
        );
        let shown = rows[1]
            .spans
            .iter()
            .find(|s| s.content.contains(origin.as_str()))
            .expect("origin span");
        assert_eq!(shown.style.fg, None, "plain, like the ctx gauge");
    }

    #[test]
    fn status_bar_themes_path_and_branch_but_not_the_powerline_glyph() {
        let base = Style::default();
        let theme = Color::Indexed(crate::status::THEME_COLOR);
        let glyph = crate::status::POWERLINE_BRANCH;
        let text = format!("~/Code/plank {glyph} main | ctx 12% | idle");
        let line = status_spans(&text, 0, base, &TaskView::default());

        let path = line
            .iter()
            .find(|s| s.content == "~/Code/plank")
            .expect("path span");
        assert_eq!(path.style.fg, Some(theme));

        let branch = line
            .iter()
            .find(|s| s.content == "main")
            .expect("branch span");
        assert_eq!(branch.style.fg, Some(theme));

        // The powerline glyph is not themed green.
        let glyph_span = line
            .iter()
            .find(|s| s.content.contains(glyph))
            .expect("glyph span");
        assert_ne!(glyph_span.style.fg, Some(theme));
    }

    /// Renders the two rows into a real buffer, since passing geometry is not
    /// the same as looking right: row one must carry the location and row two
    /// the gauge and state, with nothing bleeding across.
    #[test]
    fn status_rows_render_location_above_state() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let glyph = crate::status::POWERLINE_BRANCH;
        let _guard = crate::status::origin_test_guard();
        let origin = crate::status::engine_origin_label();
        let text = format!("~/Code/plank {glyph} main | {origin} | ctx 12% | idle");
        let mut term = Terminal::new(TestBackend::new(70, 2)).unwrap();
        term.draw(|f| {
            let rows =
                status_bar_lines_pinned(&text, 0, Style::default(), &TaskView::default(), false);
            f.render_widget(ratatui::widgets::Paragraph::new(rows), f.area());
        })
        .unwrap();
        let buf = term.backend().buffer();
        let row = |y: u16| -> String {
            (0..buf.area.width)
                .map(|x| buf[(x, y)].symbol())
                .collect::<String>()
                .trim_end()
                .to_string()
        };
        assert_eq!(row(0), format!("~/Code/plank {glyph} main"));
        // Compared in pieces rather than against `origin` verbatim: the origin
        // carries the local engine's ⚡ power badge, and ⚡ (U+26A1) has
        // Emoji_Presentation, so the buffer holds it as one wide cell plus a
        // blank continuation. Reading cells back therefore yields a space the
        // source string does not contain.
        //
        // `starts_with`: the tail notification slot (a rotating tip, or a
        // running tool's label) also lives on row two, after the state.
        let head = origin.split('⚡').next().unwrap_or_default();
        assert!(row(1).starts_with(head), "row two: {}", row(1));
        assert!(row(1).contains("| ctx 12% | idle"), "row two: {}", row(1));
    }

    #[test]
    fn frame_geom_reserves_strip_rows_only_when_present() {
        let area = Rect::new(0, 0, 80, 24);
        // No strip: the top rule sits directly above the input, the bottom
        // rule directly below it (above the status bar).
        let g0 = frame_geom(area, true, 1, 0, 0, STATUS_ROWS);
        let (out0, in0, st0, rule0, rule_bot0, strip0) = (
            g0.output,
            g0.input,
            g0.status,
            g0.rule_top,
            g0.rule_bottom,
            g0.strip,
        );
        assert!(strip0.is_none());
        // The status bar is two rows: location above, everything volatile below.
        // The literal, not `STATUS_ROWS` — comparing the layout against the
        // constant that produced it asserts nothing.
        assert_eq!(st0.height, 2, "status bar is two rows");
        assert_eq!(st0.bottom(), area.bottom(), "and it sits at the bottom");
        let rule0 = rule0.unwrap();
        let rule_bot0 = rule_bot0.expect("bottom rule present");
        assert_eq!(rule0.y + 1, in0.y, "top rule directly above input");
        assert_eq!(
            in0.bottom(),
            rule_bot0.y,
            "bottom rule directly below input"
        );
        assert_eq!(
            rule_bot0.bottom(),
            st0.y,
            "bottom rule directly above status"
        );
        // Three strip rows: reserved between the output and the rule, and the
        // output pane shrinks by exactly three rows.
        let g3 = frame_geom(area, true, 1, 3, 0, STATUS_ROWS);
        let (out3, rule3, strip3) = (g3.output, g3.rule_top, g3.strip);
        let strip3 = strip3.expect("strip present");
        let rule3 = rule3.expect("rule present");
        assert_eq!(strip3.height, 3);
        assert_eq!(out3.height + 3, out0.height);
        assert_eq!(strip3.y, out3.bottom());
        assert_eq!(rule3.y, strip3.bottom());
        // The rule/input/status band is fixed at the bottom; the strip is
        // absorbed by shrinking the output, so the rule row does not move.
        assert_eq!(rule3.y, rule0.y);
    }

    #[test]
    fn verb_shimmer_sweeps_across_the_word() {
        let base = Style::default();
        // Any shade of the ramp counts as highlighted: the window is graded, so
        // no single color covers the whole highlight any more.
        let shades: Vec<Color> = crate::status::SHIMMER_RAMP
            .iter()
            .map(|&i| Color::Indexed(i))
            .collect();
        // Collect the shimmer segment text at each step of one full cycle.
        let text = "◆ Pondering… 3s";
        let mut highlights = Vec::new();
        for step in 0..40u64 {
            let line = status_spans(
                text,
                step * crate::status::SHIMMER_STEP_MS,
                base,
                &TaskView::default(),
            );
            let hit: String = line
                .iter()
                .filter(|s| s.style.fg.is_some_and(|c| shades.contains(&c)))
                .map(|s| s.content.as_ref())
                .collect();
            highlights.push(hit);
        }
        // The highlight moves: several distinct segments appear, including
        // off-text (empty) phases and at least one mid-word slice.
        highlights.sort_unstable();
        highlights.dedup();
        assert!(highlights.len() > 3, "static shimmer: {highlights:?}");
        assert!(highlights.iter().any(String::is_empty));
        assert!(highlights.iter().any(|h| h.contains("nde")));
    }

    // The highlight is a gradient, not a flat block: when it sits fully on the
    // word, every shade of the ramp is on screen at once and the brightest one
    // is in the middle. A regression to a single flat color (white or otherwise)
    // fails here even though the sweep would still animate.
    #[test]
    fn verb_shimmer_is_graded_not_a_flat_block() {
        let base = Style::default();
        let ramp = crate::status::SHIMMER_RAMP;
        let text = "◆ Pondering… 3s";
        let brightest = Color::Indexed(ramp[ramp.len() - 1]);
        let dimmest = Color::Indexed(ramp[0]);
        let lines: Vec<_> = (0..40u64)
            .map(|step| {
                status_spans(
                    text,
                    step * crate::status::SHIMMER_STEP_MS,
                    base,
                    &TaskView::default(),
                )
            })
            .collect();

        // Mid-sweep the window sits wholly inside the word, and there the bright
        // center is flanked by the dimmest shade on *both* sides. (At the ends of
        // the travel the window overhangs the word, so only part of the ramp is
        // on screen — which is why this looks for the interior step.)
        let flanked = lines.iter().any(|line| {
            let first = line.iter().position(|s| s.style.fg == Some(dimmest));
            let bright = line.iter().position(|s| s.style.fg == Some(brightest));
            let last = line.iter().rposition(|s| s.style.fg == Some(dimmest));
            match (first, bright, last) {
                (Some(f), Some(b), Some(l)) => f < b && b < l,
                _ => false,
            }
        });
        assert!(
            flanked,
            "no step showed a bright center flanked by dimmer shades; \
             the highlight is not graded"
        );

        // And no pure white at any point in the cycle.
        for line in &lines {
            assert!(
                !line.iter().any(|s| {
                    s.style.fg == Some(Color::Indexed(231)) || s.style.fg == Some(Color::White)
                }),
                "the shimmer uses shades of the theme hue, never pure white"
            );
        }
    }

    #[test]
    fn user_echo_is_bold() {
        let lines = user_echo_lines("hi");
        assert!(
            lines[0]
                .spans
                .iter()
                .all(|s| s.style.add_modifier.contains(Modifier::BOLD))
        );
    }

    /// Text of a line, gutter included.
    fn line_text(line: &Line<'_>) -> String {
        line.spans.iter().map(|s| s.content.as_ref()).collect()
    }

    #[test]
    fn user_echo_keeps_the_line_breaks_the_user_typed() {
        // A `\n` inside one Span renders as a control character, not a break,
        // so a multi-line prompt has to become several lines here or it is
        // echoed back as one run-on line.
        let lines = user_echo_lines("first\nsecond\n\nfourth");
        let text: Vec<String> = lines.iter().map(line_text).collect();
        assert_eq!(text, ["* first", "  second", "  ", "  fourth"]);
        assert!(lines.iter().all(|l| l.spans.len() == 2));
    }

    #[test]
    fn user_echo_folds_crlf_and_never_vanishes() {
        assert_eq!(
            user_echo_lines("a\r\nb")
                .iter()
                .map(line_text)
                .collect::<Vec<_>>(),
            ["* a", "  b"]
        );
        // An empty prompt still leaves a bullet behind rather than nothing.
        assert_eq!(
            user_echo_lines("")
                .iter()
                .map(line_text)
                .collect::<Vec<_>>(),
            ["* "]
        );
    }

    #[test]
    fn push_user_echo_lands_every_line_in_the_log() {
        let mut log = OutputLog::default();
        log.push_user_echo("one\ntwo");
        let text: Vec<String> = log.lines.iter().map(line_text).collect();
        assert_eq!(text, ["* one", "  two"]);
    }

    /// Row index of the input line (the prompt), found by its cyan prompt glyph.
    fn input_row(buf: &Buffer) -> Option<u16> {
        let prompt = crate::status::prompt_text();
        let head = prompt.chars().next()?;
        (0..buf.area.height).find(|&y| {
            let cell = &buf[(0, y)];
            cell.symbol().starts_with(head) && cell.style().fg == Some(Color::Cyan)
        })
    }

    #[test]
    fn ask_panel_draws_the_chat_escape_hatch_row() {
        use crate::tools::ask::{AskOption, AskRequest, AskState, CHAT_LABEL};
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let req = AskRequest {
            question: "Which one?".to_string(),
            header: "Pick".to_string(),
            options: vec![
                AskOption {
                    label: "Alpha".to_string(),
                    description: String::new(),
                },
                AskOption {
                    label: "Beta".to_string(),
                    description: String::new(),
                },
            ],
            multi: true,
            allow_chat: true,
        };
        let state = AskState::for_request(&req);
        let log = OutputLog::new();
        let mut view = OutputView::default();
        let mut term = Terminal::new(TestBackend::new(70, 12)).unwrap();
        term.draw(|f| {
            draw_ask(
                f,
                &log,
                &req,
                &state,
                "idle",
                &mut view,
                &TaskView::default(),
            );
        })
        .unwrap();
        let buf = term.backend().buffer();
        let rows: Vec<String> = (0..buf.area.height)
            .map(|y| {
                (0..buf.area.width)
                    .map(|x| buf[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect();
        let chat = rows
            .iter()
            .find(|r| r.contains(CHAT_LABEL))
            .unwrap_or_else(|| panic!("chat row missing: {rows:#?}"));
        // Not a checkbox: it is a decision, not a tickable option.
        assert!(!chat.contains("[ ]"), "{chat}");
        assert!(rows.iter().any(|r| r.contains("[ ] Alpha")), "{rows:#?}");
    }

    #[test]
    fn ask_panel_keeps_a_multi_line_question_on_separate_rows() {
        use crate::tools::ask::{AskOption, AskRequest, AskState};
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let req = AskRequest {
            question: "Approve?\nalpha line\nbeta line".to_string(),
            header: "Plan".to_string(),
            options: vec![AskOption {
                label: "Approve".to_string(),
                description: String::new(),
            }],
            multi: false,
            allow_chat: false,
        };
        let state = AskState::new(req.options.len(), req.multi);
        let mut log = OutputLog::new();
        let mut view = OutputView::default();
        let mut term = Terminal::new(TestBackend::new(60, 12)).unwrap();
        term.draw(|f| {
            draw_ask(
                f,
                &log,
                &req,
                &state,
                "idle",
                &mut view,
                &TaskView::default(),
            );
        })
        .unwrap();
        let buf = term.backend().buffer();
        let rows: Vec<String> = (0..buf.area.height)
            .map(|y| {
                (0..buf.area.width)
                    .map(|x| buf[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect();
        // Each question line gets its own row rather than being run together.
        let row_of = |needle: &str| rows.iter().position(|r| r.contains(needle));
        let (a, b, c) = (
            row_of("Approve?").expect("first question line"),
            row_of("alpha line").expect("second question line"),
            row_of("beta line").expect("third question line"),
        );
        assert_eq!((b, c), (a + 1, a + 2));
        // And the options are still on screen, not pushed off by the question.
        assert!(row_of("> Approve").is_some_and(|r| r > c));
        // Suppress the unused-mut warning on a log nothing writes to.
        log.end_line();
    }

    #[test]
    fn draw_publishes_the_frame_regions_for_ui_remote() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let _guard = crate::cursor::TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let _guard = crate::uiremote::TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::uiremote::set_recording(true);
        let mut log = OutputLog::new();
        log.push_plain("some output");
        let mut view = OutputView::default();
        let mut term = Terminal::new(TestBackend::new(24, 8)).unwrap();
        term.draw(|f| {
            draw(
                f,
                &log,
                Some(InputState::new("hi", 2)),
                "idle",
                &mut view,
                None,
                &TaskView::default(),
                None,
                &RosterView::default(),
            );
        })
        .unwrap();
        let tree = crate::uiremote::frame_tree();
        crate::uiremote::set_recording(false);

        // One top-level region (`root`, the whole frame) with the rest nested
        // inside it, so the shape a harness sees is a single object.
        assert!(tree.starts_with(r#"{"name":"root""#), "{tree}");
        for name in ["output", "input", "status"] {
            assert!(tree.contains(&format!(r#""name":"{name}""#)), "{tree}");
        }
        assert!(tree.contains(r#""text":"hi""#), "{tree}");
    }

    #[test]
    fn status_bar_marks_an_active_remote_session() {
        let _guard = crate::uiremote::TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::uiremote::set_recording(false);
        assert_eq!(with_remote_marker("idle"), "idle");
        crate::uiremote::set_recording(true);
        assert_eq!(with_remote_marker("idle"), "idle | remote");
        crate::uiremote::set_recording(false);
    }

    #[test]
    fn session_name_floats_right_on_the_rule_above_the_prompt() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let _guard = crate::cursor::TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let log = OutputLog::new();
        let mut view = OutputView::default();
        let row_at = |buf: &ratatui::buffer::Buffer, y: u16| -> String {
            (0..buf.area.width)
                .map(|x| buf[(x, y)].symbol())
                .collect::<String>()
        };
        let render = |w: u16, view: &mut OutputView| {
            let mut term = Terminal::new(TestBackend::new(w, 8)).unwrap();
            term.draw(|f| {
                draw(
                    f,
                    &log,
                    Some(InputState::new("hi", 2)),
                    "idle",
                    view,
                    None,
                    &TaskView::default(),
                    None,
                    &RosterView::default(),
                );
            })
            .unwrap();
            let buf = term.backend().buffer();
            let y = input_row(buf).expect("prompt row present") - 1;
            row_at(buf, y)
        };

        set_session_name("deadly-einstein");
        let rule = render(40, &mut view);
        assert!(
            rule.ends_with("─ deadly-einstein ──"),
            "name floats right with a two-column tail of rule: {rule:?}"
        );
        assert!(rule.starts_with("──────"), "rule still leads: {rule:?}");

        // Too narrow to keep a readable run of rule: the label is dropped
        // rather than eating the whole line.
        let narrow = render(20, &mut view);
        assert_eq!(narrow, "─".repeat(20), "no room for the name");

        set_session_name("");
        let bare = render(40, &mut view);
        assert_eq!(bare, "─".repeat(40), "no name published, plain rule");
    }

    #[test]
    fn perf_text_floats_right_on_the_rule_below_the_prompt() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let _guard = crate::cursor::TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let log = OutputLog::new();
        let mut view = OutputView::default();
        let row_at = |buf: &ratatui::buffer::Buffer, y: u16| -> String {
            (0..buf.area.width)
                .map(|x| buf[(x, y)].symbol())
                .collect::<String>()
        };
        let render = |w: u16, view: &mut OutputView| {
            let mut term = Terminal::new(TestBackend::new(w, 8)).unwrap();
            term.draw(|f| {
                draw(
                    f,
                    &log,
                    Some(InputState::new("hi", 2)),
                    "ctx 0%",
                    view,
                    None,
                    &TaskView::default(),
                    None,
                    &RosterView::default(),
                );
            })
            .unwrap();
            let buf = term.backend().buffer();
            let y = input_row(buf).expect("prompt row present") + 1;
            row_at(buf, y)
        };

        set_perf_text("↓ 237 tokens · 20.7 t/s");
        let rule = render(60, &mut view);
        assert!(
            rule.ends_with("─ ↓ 237 tokens · 20.7 t/s ──"),
            "figures float right with a two-column tail of rule: {rule:?}"
        );
        assert!(rule.starts_with("──────"), "rule still leads: {rule:?}");

        let narrow = render(20, &mut view);
        assert_eq!(narrow, "─".repeat(20), "no room for the figures");

        set_perf_text("");
        let bare = render(60, &mut view);
        assert_eq!(bare, "─".repeat(60), "nothing published, plain rule");
    }

    #[test]
    fn green_rule_separates_output_from_the_visible_prompt() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let _guard = crate::cursor::TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let mut log = OutputLog::new();
        log.push_plain("some output");
        let mut view = OutputView::default();

        // Prompt visible: a green ─ rule sits on the row directly above input.
        let mut term = Terminal::new(TestBackend::new(24, 8)).unwrap();
        term.draw(|f| {
            draw(
                f,
                &log,
                Some(InputState::new("hi", 2)),
                "idle",
                &mut view,
                None,
                &TaskView::default(),
                None,
                &RosterView::default(),
            );
        })
        .unwrap();
        let buf = term.backend().buffer();
        let prompt_y = input_row(buf).expect("prompt row present");
        let rule_y = prompt_y - 1;
        let rule = &buf[(0, rule_y)];
        assert_eq!(rule.symbol(), "─");
        assert_eq!(rule.style().fg, Some(theme_accent()));

        // Prompt hidden (agent busy): no rule — the row above the (empty)
        // input line is ordinary output, never the green ─.
        let mut term = Terminal::new(TestBackend::new(24, 8)).unwrap();
        term.draw(|f| {
            draw(
                f,
                &log,
                None,
                "generating",
                &mut view,
                None,
                &TaskView::default(),
                None,
                &RosterView::default(),
            );
        })
        .unwrap();
        let buf = term.backend().buffer();
        let has_rule = (0..buf.area.height).any(|y| {
            let c = &buf[(0, y)];
            c.symbol() == "─" && c.style().fg == Some(theme_accent())
        });
        assert!(!has_rule, "no separator while the prompt is hidden");
    }

    #[test]
    fn multiline_input_renders_every_row_and_places_the_cursor() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let _guard = crate::cursor::TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let log = OutputLog::new();
        let mut view = OutputView::default();
        let mut term = Terminal::new(TestBackend::new(24, 8)).unwrap();
        // Cursor sits at the end of the second line ("bb").
        term.draw(|f| {
            draw(
                f,
                &log,
                Some(InputState::new("aa\nbb", 5)),
                "idle",
                &mut view,
                None,
                &TaskView::default(),
                None,
                &RosterView::default(),
            );
        })
        .unwrap();

        let buf = term.backend().buffer();
        let prompt_y = input_row(buf).expect("prompt row present");
        let row = |y: u16| -> String {
            (0..buf.area.width)
                .map(|x| buf[(x, y)].symbol())
                .collect::<String>()
        };
        assert!(
            row(prompt_y).contains("aa"),
            "first line: {}",
            row(prompt_y)
        );
        assert!(
            row(prompt_y + 1).contains("bb"),
            "second line: {}",
            row(prompt_y + 1)
        );
        // The status bar was pushed down to make room; the cursor is on row 2
        // of the input, indented past the prompt. `render_input` no longer
        // calls `frame.set_cursor_position` — the caret is a painted cell,
        // recorded in `crate::cursor` instead of the real terminal cursor.
        let (cx, cy) = crate::cursor::caret()
            .expect("a prompt frame records its caret")
            .into();
        assert_eq!(cy, prompt_y + 1);
        let prompt_width = u16::try_from(Span::raw(crate::status::prompt_text()).width()).unwrap();
        assert_eq!(cx, prompt_width + 2);
    }

    #[test]
    fn popup_sits_above_the_input_and_never_touches_the_status_bar() {
        // 24-row screen: output 0..20, input 21, status 23.
        let output = Rect::new(0, 0, 80, 20);
        let input = Rect::new(0, 21, 80, 1);
        let r = popup_rect(output, input, 5);
        assert_eq!(r.height, 5);
        assert_eq!(r.y + r.height, input.y, "bottom edge meets the input top");
        assert!(r.y >= output.y);
    }

    #[test]
    fn popup_shrinks_rather_than_moving_down_when_space_is_tight() {
        // Only 2 rows of output above a tall multi-line input.
        let output = Rect::new(0, 0, 80, 2);
        let input = Rect::new(0, 3, 80, 6);
        let r = popup_rect(output, input, 15);
        assert_eq!(r.height, 2, "clamped to the output pane");
        assert_eq!(r.y, output.y);
        assert!(r.y + r.height <= input.y);
    }

    #[test]
    fn popup_is_empty_when_no_rows_fit() {
        let output = Rect::new(0, 0, 80, 0);
        let input = Rect::new(0, 0, 80, 1);
        assert_eq!(popup_rect(output, input, 5).height, 0);
    }

    #[test]
    fn popup_geometry_matches_the_real_frame_layout() {
        // Drive popup_rect with the actual frame_geom split rather than
        // hand-made rects, for a one-row and a tall multi-row input.
        for (input_text, rows) in [("@src", 5u16), ("a\nb\nc\n@src", 15)] {
            let screen = Rect::new(0, 0, 80, 24);
            let g = frame_geom(
                screen,
                true,
                input_height(input_text, 78),
                0,
                0,
                STATUS_ROWS,
            );
            let (output, input, status, rule) = (g.output, g.input, g.status, g.rule_top);
            let rule = rule.expect("prompt showing means a rule row");
            let r = popup_rect(output, input, rows);
            assert!(r.y >= output.y, "popup starts inside the output pane");
            assert!(
                r.y + r.height <= input.y,
                "popup never reaches the input line"
            );
            assert!(
                r.y + r.height <= status.y,
                "popup never touches the status bar"
            );
            // Deliberate: the bottom-anchored popup overlays the separator rule
            // (see popup_rect docs); it must never spill past it.
            assert!(r.y + r.height <= rule.y + 1);
            assert!(r.height > 0, "some rows fit on a 24-row screen");
        }
    }

    #[test]
    fn popup_never_exceeds_the_row_cap() {
        let output = Rect::new(0, 0, 80, 40);
        let input = Rect::new(0, 41, 80, 1);
        let r = popup_rect(
            output,
            input,
            u16::try_from(crate::complete::max_rows()).unwrap(),
        );
        assert_eq!(r.height, 15);
    }

    /// An arcade with `cmd` on screen.
    fn opened(cmd: &str) -> crate::arcade::Arcade {
        let mut a = crate::arcade::Arcade::new();
        assert!(a.open(cmd, false, 7), "{cmd} did not open");
        a
    }

    /// An arcade showing the screensaver.
    ///
    /// The face is asked for rather than left to `ui.screensaverFace`: a test
    /// that silently drew a different face would be worse than no test. The
    /// rain is the only built-in face left — the others are plugins now — so
    /// it is what these tests draw.
    fn screensaver() -> crate::arcade::Arcade {
        let mut a = crate::arcade::Arcade::new();
        a.open_screensaver_as(crate::arcade::ScreensaverFace::Matrix, 7);
        // The rain fades in per column, so a fresh field is nearly empty and a
        // test about coverage would measure the wrong thing.
        for _ in 0..40 {
            a.step(50);
        }
        a
    }

    /// The screensaver paints its own background, and it has to be a real
    /// black. `Color::Black` is ANSI index 0, which terminal themes are free to
    /// remap — most render it as a dark grey — so the starfield came up on grey
    /// instead of black. Only an explicit RGB triple is actually black.
    #[test]
    fn the_screensaver_background_is_true_black() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let arcade = screensaver();
        let mut term = Terminal::new(TestBackend::new(80, 24)).unwrap();
        term.draw(|f| draw_arcade(f, &arcade)).unwrap();
        let buf = term.backend().buffer().clone();

        // Every cell of the play area, star or gap, sits on the same black.
        for y in 0..23 {
            for x in 0..80 {
                let cell = buf.cell(Position::new(x, y)).unwrap();
                assert_eq!(
                    cell.bg,
                    Color::Rgb(0, 0, 0),
                    "cell ({x},{y}) is not true black: {:?}",
                    cell.bg
                );
            }
        }
    }

    /// Draws one arcade frame and returns it as plain rows of text.
    fn arcade_frame(arcade: &crate::arcade::Arcade, w: u16, h: u16) -> Vec<String> {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let mut term = Terminal::new(TestBackend::new(w, h)).unwrap();
        term.draw(|f| draw_arcade(f, arcade)).unwrap();
        let buf = term.backend().buffer().clone();
        (0..h)
            .map(|y| {
                (0..w)
                    .map(|x| buf.cell(Position::new(x, y)).unwrap().symbol())
                    .collect::<String>()
                    .trim_end()
                    .to_owned()
            })
            .collect()
    }

    #[test]
    fn arcade_draws_the_pelota_field_and_scoreboard() {
        let rows = arcade_frame(&opened("/pelota"), 80, 26);
        let field = rows.join("\n");
        assert!(field.contains('█'), "paddles missing:\n{field}");
        assert!(field.contains('●'), "ball missing:\n{field}");
        assert!(field.contains('─'), "walls missing:\n{field}");
        // The scoreboard owns the bottom row, outside the playing field.
        let footer = rows.last().unwrap();
        assert!(footer.contains("level 1/5"), "footer was {footer:?}");
        assert!(footer.contains("you 0 — 0 cpu"), "footer was {footer:?}");
    }

    #[test]
    fn arcade_tells_you_when_the_terminal_is_too_small() {
        let rows = arcade_frame(&opened("/pelota"), 20, 6);
        let field = rows.join("\n");
        assert!(!field.contains('█'), "field drawn anyway:\n{field}");
        assert!(field.contains("terminale"), "no explanation:\n{field}");
    }

    /// The generic blitter draws what a component painted, carries the two
    /// attributes the packed format adds over `arcade::Glyph`, and — the part
    /// that matters — drops glyphs outside the current area instead of
    /// clamping them, since a component may be a frame behind a resize.
    #[test]
    fn a_wasm_frame_draws_its_glyphs_and_clips_to_the_area() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let glyph = |x, y, ch| crate::arcade::Glyph {
            x,
            y,
            ch,
            color: (10, 200, 30),
        };
        let open = crate::wasmreg::OpenFrame {
            id: "dev.plank.test".to_string(),
            screensaver: false,
            veiled: false,
            last: crate::wasmglyph::GlyphFrame {
                w: 80,
                h: 23,
                glyphs: vec![glyph(0, 0, 'A'), glyph(3, 1, 'B'), glyph(200, 5, 'X')],
                bold: vec![true, false, false],
                bg: vec![None, Some((5, 6, 7)), None],
            },
        };
        let mut term = Terminal::new(TestBackend::new(80, 24)).unwrap();
        term.draw(|f| draw_wasm_frame(f, &open)).unwrap();
        let buf = term.backend().buffer().clone();

        let cell = |x, y| buf.cell(Position::new(x, y)).unwrap().clone();
        assert_eq!(cell(0, 0).symbol(), "A");
        assert_eq!(cell(0, 0).fg, Color::Rgb(10, 200, 30));
        assert!(
            cell(0, 0).style().add_modifier.contains(Modifier::BOLD),
            "the bold flag did not reach the cell"
        );
        assert_eq!(cell(3, 1).symbol(), "B");
        assert_eq!(cell(3, 1).bg, Color::Rgb(5, 6, 7), "background colour");
        assert_eq!(
            cell(0, 0).bg,
            Color::Rgb(0, 0, 0),
            "a glyph without a background keeps the frame's own ground"
        );
        // The out-of-area glyph was dropped, not folded onto the last column:
        // clamping would pile a whole edge into one cell after a resize.
        assert_eq!(cell(79, 5).symbol(), " ");
    }

    /// A veiled component leaves the transcript readable underneath, exactly
    /// as a veiled arcade face does — they share the ground painter, and this
    /// is what pins that they keep sharing it.
    #[test]
    fn a_veiled_wasm_frame_leaves_the_ui_visible_underneath() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let mut log = OutputLog::new();
        for i in 0..40 {
            log.visible_text(&format!("output line {i} still readable"));
            log.end_line();
        }
        let draw = |veiled: bool| {
            let open = crate::wasmreg::OpenFrame {
                id: "dev.plank.test".to_string(),
                screensaver: false,
                veiled,
                last: crate::wasmglyph::GlyphFrame::default(),
            };
            let mut view = OutputView::default();
            let mut term = Terminal::new(TestBackend::new(80, 24)).unwrap();
            term.draw(|f| {
                render_output(f, f.area(), &log, &mut view, None);
                draw_wasm_frame(f, &open);
            })
            .unwrap();
            term.backend().buffer().clone()
        };

        let text_of = |buf: &ratatui::buffer::Buffer| {
            (0..24)
                .map(|y| {
                    (0..80)
                        .map(|x| buf.cell(Position::new(x, y)).unwrap().symbol().to_string())
                        .collect::<String>()
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        assert!(
            text_of(&draw(true)).contains("still readable"),
            "a veiled frame hid the transcript"
        );
        assert!(
            !text_of(&draw(false)).contains("still readable"),
            "an opaque frame left the transcript showing"
        );
    }

    /// The translucent layer is the one piece with no equivalent elsewhere in
    /// the UI, so it is worth pinning: text underneath must survive, and it
    /// must come back dimmed rather than at full brightness.
    #[test]
    fn a_veiled_arcade_leaves_the_ui_visible_underneath() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let mut log = OutputLog::new();
        for i in 0..40 {
            log.visible_text(&format!("output line {i} still readable"));
            log.end_line();
        }
        // A *game*, not the screensaver: translucency is what happens when a
        // game opens over a running turn, and the rain — the only built-in
        // face left — paints nearly every cell, so it would hide the
        // transcript whatever the veil did. Breakout is sparse, which is the
        // property this test is really about.
        let draw = |translucent: bool| {
            let mut arcade = opened("/breakout");
            arcade.translucent = translucent;
            let mut view = OutputView::default();
            let mut term = Terminal::new(TestBackend::new(80, 24)).unwrap();
            term.draw(|f| {
                render_output(f, f.area(), &log, &mut view, None);
                draw_arcade(f, &arcade);
            })
            .unwrap();
            term.backend().buffer().clone()
        };

        let veiled = draw(true);
        let opaque = draw(false);
        let text_of = |buf: &Buffer| {
            (0..24)
                .map(|y| {
                    (0..80)
                        .map(|x| buf.cell(Position::new(x, y)).unwrap().symbol())
                        .collect::<String>()
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        assert!(
            text_of(&veiled).contains("still readable"),
            "the veil erased the output underneath"
        );
        assert!(
            !text_of(&opaque).contains("still readable"),
            "the opaque layer let output through"
        );
        // Nothing underneath keeps the terminal's default foreground: every
        // cell the veil touched was pushed back, or it would outshine the sky.
        let bright = (0..23)
            .flat_map(|y| (0..80).map(move |x| (x, y)))
            .filter(|&(x, y)| {
                let cell = veiled.cell(Position::new(x, y)).unwrap();
                cell.symbol() != " " && cell.fg == Color::Reset
            })
            .count();
        assert_eq!(bright, 0, "{bright} cells shone through the veil");
    }

    /// The exit hint is the one thing on screen that must never be squeezed
    /// out — without it a full-screen takeover has no visible way back.
    #[test]
    fn the_exit_hint_survives_any_terminal_width() {
        let exit = crate::arcade::Arcade::EXIT_HINT;
        for cmd in crate::arcade::Arcade::COMMANDS {
            let mut a = opened(cmd);
            a.translucent = true;
            for width in [8u16, 12, 20, 40, 80, 200] {
                let line = arcade_footer_line(&a, width);
                assert!(
                    line.width() <= usize::from(width),
                    "{cmd} at {width}: line is {} wide",
                    line.width()
                );
                if usize::from(width) > exit.width() + 2 {
                    assert!(
                        line.ends_with(exit),
                        "{cmd} at {width}: lost the exit hint in {line:?}"
                    );
                }
            }
            // With room to spare the status is there too, not just the exit.
            let wide = arcade_footer_line(&a, 200);
            assert!(wide.trim_start().starts_with(|c: char| c != ' '));
            assert_eq!(wide.width(), 200);
        }
    }

    #[test]
    fn the_screensaver_covers_the_whole_frame() {
        let rows = arcade_frame(&screensaver(), 80, 24);
        // The screensaver has no footer, so every row is drawable; the field
        // should reach the top and the bottom, not clump in a band.
        let painted: Vec<usize> = rows
            .iter()
            .enumerate()
            .filter(|(_, r)| !r.trim().is_empty())
            .map(|(i, _)| i)
            .collect();
        assert!(painted.len() > 10, "only {} rows drawn", painted.len());
        assert!(painted[0] < 4, "nothing near the top: {painted:?}");
        assert!(painted[painted.len() - 1] > 18, "nothing near the bottom");
        assert!(
            !rows
                .iter()
                .any(|r| r.contains("speed") || r.contains("quit")),
            "the screensaver must not offer the games' controls: {rows:?}"
        );
    }

    /// A day in seconds, for the `/kvcache` modal tests.
    const KV_DAY: u64 = 86_400;

    /// One freshly-used node for the `/kvcache` modal tests.
    fn kv_meta(
        role: crate::kvmeta::KvRole,
        fp: &str,
        parent: Option<&str>,
    ) -> crate::kvmeta::KvMeta {
        crate::kvmeta::KvMeta {
            version: crate::kvmeta::META_VERSION,
            role,
            fingerprint: fp.to_owned(),
            parent: parent.map(ToOwned::to_owned),
            model: "m".into(),
            created: 0,
            last_used: 1_000 * KV_DAY,
            hits: 1,
            bytes: 4096,
            pinned: false,
            label: crate::kvmeta::KvLabel::Unknown,
        }
    }

    /// A pane over a two-node lineage, for the `/kvcache` modal tests.
    fn kv_test_pane() -> crate::kvpane::KvPane {
        const DAY: u64 = KV_DAY;
        crate::kvpane::KvPane::new(
            crate::kvtree::build(vec![
                kv_meta(crate::kvmeta::KvRole::System, "a19f", None),
                kv_meta(crate::kvmeta::KvRole::Session, "7c02", Some("a19f")),
            ]),
            crate::kvgc::SweepPolicy {
                ttl_session_secs: 14 * DAY,
                ttl_tier_secs: 30 * DAY,
                ttl_rung_secs: 14 * DAY,
                max_bytes: 0,
            },
            Vec::new(),
            1_000 * DAY,
        )
    }

    #[test]
    fn the_kvcache_modal_fits_inside_a_small_terminal() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        // The same clamping `draw_config` relies on: on a 24x8 terminal the
        // modal must stay inside the frame rather than panicking in ratatui's
        // Rect math.
        let pane = kv_test_pane();
        let mut term = Terminal::new(TestBackend::new(24, 8)).unwrap();
        term.draw(|f| draw_kvcache(f, &pane)).unwrap();

        // A terminal narrower than the modal's floor used to produce a rect
        // *larger* than the frame — ratatui does not intersect with the
        // viewport, so `Clear` then indexed out of bounds and aborted the TUI.
        let mut tiny = Terminal::new(TestBackend::new(10, 5)).unwrap();
        tiny.draw(|f| draw_kvcache(f, &pane)).unwrap();

        // Too short for even one tree line: the footer and the key hints are the
        // last things to go, so the blank separator must be dropped rather than
        // spending one of the two remaining lines. With the separator kept, this
        // frame drew a blank line and the footer and lost the `Esc close` hint.
        let mut squat = Terminal::new(TestBackend::new(90, 6)).unwrap();
        squat.draw(|f| draw_kvcache(f, &pane)).unwrap();
        let buf = squat.backend().buffer().clone();
        let text: String = (0..buf.area.height)
            .map(|y| {
                (0..buf.area.width)
                    .map(|x| buf[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("reclaimable"), "{text}");
        assert!(text.contains("Esc close"), "{text}");

        // And the geometry itself: whatever the frame size, the rect fits
        // inside it. The 24x8 + 40-lines case also pins the height clamp.
        for (w, h) in [(4u16, 1u16), (10, 5), (24, 8), (120, 40)] {
            let area = Rect::new(0, 0, w, h);
            for lines in [1usize, 40] {
                for rect in [kvcache_rect(area, lines), config_rect(area, lines)] {
                    assert!(rect.width <= area.width, "{w}x{h} lines {lines}: {rect:?}");
                    assert!(
                        rect.height <= area.height,
                        "{w}x{h} lines {lines}: {rect:?}"
                    );
                    assert!(rect.right() <= area.right(), "{w}x{h}: {rect:?}");
                    assert!(rect.bottom() <= area.bottom(), "{w}x{h}: {rect:?}");
                }
            }
        }
    }

    #[test]
    fn the_kvcache_modal_scrolls_the_selected_row_into_view() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

        // A chain far taller than the terminal: without windowing the cursor
        // would rest on a clipped row, and `d`/`y` would delete an unseen blob.
        //
        // Every session node carries a `Session` label, so every row emits a
        // second detail line. That is the point: the window is measured in
        // *lines*, not rows, so a fixture whose rows are one line each never
        // exercises the arithmetic this test exists to protect.
        let mut metas = vec![kv_meta(crate::kvmeta::KvRole::System, "root", None)];
        for i in 0..30u32 {
            let fp = format!("blob{i:02}");
            let parent = if i == 0 {
                "root".to_owned()
            } else {
                format!("blob{:02}", i - 1)
            };
            let mut m = kv_meta(crate::kvmeta::KvRole::Session, &fp, Some(&parent));
            m.label = crate::kvmeta::KvLabel::Session {
                name: format!("sess{i:02}"),
                title: format!("a title for row {i:02}"),
            };
            metas.push(m);
        }
        let rows_total = metas.len();
        let build = || {
            crate::kvpane::KvPane::new(
                crate::kvtree::build(metas.clone()),
                crate::kvgc::SweepPolicy {
                    ttl_session_secs: 14 * KV_DAY,
                    ttl_tier_secs: 30 * KV_DAY,
                    ttl_rung_secs: 14 * KV_DAY,
                    max_bytes: 0,
                },
                Vec::new(),
                1_000 * KV_DAY,
            )
        };

        // The cursor at the top, the middle and the bottom, on a roomy frame and
        // on one barely taller than the footer.
        for down in [0usize, rows_total / 2, rows_total - 1] {
            let mut pane = build();
            for _ in 0..down {
                pane.handle_key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
            }
            let rows = pane.rows();
            let want = rows
                .iter()
                .find(|r| r.selected)
                .map(|r| r.label.clone())
                .expect("some row is always selected");

            for (w, h) in [(90u16, 14u16), (90, 8)] {
                let mut term = Terminal::new(TestBackend::new(w, h)).unwrap();
                term.draw(|f| draw_kvcache(f, &pane)).unwrap();
                let buf = term.backend().buffer().clone();
                let line_at = |y: u16| -> String {
                    (0..buf.area.width)
                        .map(|x| buf[(x, y)].symbol())
                        .collect::<String>()
                };
                // Find the row the *terminal* is highlighting, not the row the
                // pane thinks is selected: asserting the text is merely present
                // would pass while the highlight sat on a different line.
                let reversed: Vec<String> = (0..buf.area.height)
                    .filter(|&y| {
                        (0..buf.area.width)
                            .any(|x| buf[(x, y)].modifier.contains(Modifier::REVERSED))
                    })
                    .map(line_at)
                    .collect();
                assert_eq!(
                    reversed.len(),
                    1,
                    "exactly one drawn row is highlighted at {w}x{h}, down {down}: {reversed:?}"
                );
                assert!(
                    reversed[0].contains(want.trim()),
                    "the highlighted row must be the selected one at {w}x{h}, down {down}: want {want:?}, got {:?}",
                    reversed[0]
                );
            }
        }

        // ...and the window really did scroll, plus the footer and hints survive
        // it, on the frame with room for both.
        let mut pane = build();
        for _ in 0..25 {
            pane.handle_key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        }
        let mut term = Terminal::new(TestBackend::new(90, 14)).unwrap();
        term.draw(|f| draw_kvcache(f, &pane)).unwrap();
        let buf = term.backend().buffer().clone();
        let text: String = (0..buf.area.height)
            .map(|y| {
                (0..buf.area.width)
                    .map(|x| buf[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            !text.contains(" root"),
            "the top of the tree should have scrolled away: {text}"
        );
        assert!(text.contains("reclaimable"), "{text}");
        assert!(text.contains("Esc close"), "{text}");
    }

    #[test]
    fn the_kvcache_modal_draws_the_tree_and_its_footer() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let pane = kv_test_pane();
        let mut term = Terminal::new(TestBackend::new(90, 14)).unwrap();
        term.draw(|f| draw_kvcache(f, &pane)).unwrap();
        let buf = term.backend().buffer().clone();
        let text: String = (0..buf.area.height)
            .map(|y| {
                (0..buf.area.width)
                    .map(|x| buf[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("kv cache"), "{text}");
        assert!(text.contains("system"), "{text}");
        assert!(text.contains("session"), "{text}");
        assert!(text.contains("reclaimable"), "{text}");
        assert!(text.contains("Esc close"), "{text}");
    }

    /// Saved sessions for the `/resume` picker tests, most-recent first.
    fn resume_test_pane(n: usize) -> crate::resumepane::ResumePane {
        let entries = (0..n)
            .map(|i| crate::session::SessionEntry {
                id: format!("session-{i}"),
                title: format!("Session number {i}"),
                created_at: 900 - i as u64,
                last_used: 900 - i as u64,
                file_size: 1024 * (i as u64 + 1),
                tag: String::new(),
                last_prompt: String::new(),
                cwd: String::new(),
                payload_bytes: 0,
                path: std::path::PathBuf::from(format!("/tmp/session-{i}.kv")),
            })
            .collect();
        crate::resumepane::ResumePane::new(entries, 1000).with_scope("plank")
    }

    /// Renders `pane` at `w`x`h` and returns the frame as text.
    fn resume_frame(pane: &crate::resumepane::ResumePane, w: u16, h: u16) -> String {
        let mut term = ratatui::Terminal::new(ratatui::backend::TestBackend::new(w, h)).unwrap();
        term.draw(|f| draw_resume(f, pane)).unwrap();
        let buf = term.backend().buffer().clone();
        (0..buf.area.height)
            .map(|y| {
                (0..buf.area.width)
                    .map(|x| buf[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn the_resume_picker_draws_its_header_search_box_scope_and_hints() {
        let text = resume_frame(&resume_test_pane(3), 90, 24);
        assert!(text.contains("Resume session (1 of 3)"), "{text}");
        assert!(text.contains("Search…"), "{text}");
        assert!(text.contains("plank"), "the project label: {text}");
        assert!(text.contains("Session number 0"), "{text}");
        assert!(text.contains("❯ Session number 0"), "the cursor: {text}");
        assert!(text.contains("Space to preview"), "{text}");
        // The panel is anchored to the bottom, leaving the status row free.
        let last = text.lines().next_back().unwrap_or_default().trim();
        assert!(last.is_empty(), "the status row was painted over: {text}");
    }

    #[test]
    fn typing_shows_the_query_and_an_empty_result_says_so() {
        let mut pane = resume_test_pane(3);
        for c in "zzz".chars() {
            pane.handle_key(ratatui::crossterm::event::KeyEvent::new(
                ratatui::crossterm::event::KeyCode::Char(c),
                ratatui::crossterm::event::KeyModifiers::NONE,
            ));
        }
        let text = resume_frame(&pane, 90, 24);
        assert!(text.contains("zzz"), "{text}");
        assert!(!text.contains("Search…"), "placeholder gone: {text}");
        assert!(text.contains("no session matches"), "{text}");
        assert!(text.contains("Resume session (0 of 0)"), "{text}");
    }

    /// The bug this guards: with more sessions than rows, the selected one has
    /// to stay on screen — Enter resumes it, and it must be the one being read.
    #[test]
    fn a_long_listing_scrolls_to_keep_the_selection_visible() {
        let mut pane = resume_test_pane(40);
        for _ in 0..12 {
            pane.handle_key(ratatui::crossterm::event::KeyEvent::new(
                ratatui::crossterm::event::KeyCode::Down,
                ratatui::crossterm::event::KeyModifiers::NONE,
            ));
        }
        let text = resume_frame(&pane, 90, 24);
        assert!(text.contains("❯ Session number 12"), "{text}");
        assert!(
            !text.contains("Session number 0\n"),
            "scrolled away: {text}"
        );
        assert!(text.contains('↑'), "more above: {text}");
        assert!(text.contains('↓'), "more below: {text}");
    }

    /// Small terminals: ratatui does not clip rects for you, so a panel taller
    /// or wider than the frame aborts the TUI rather than looking wrong.
    #[test]
    fn the_resume_picker_survives_a_tiny_terminal() {
        for (w, h) in [(4u16, 1u16), (10, 3), (24, 8), (200, 60)] {
            resume_frame(&resume_test_pane(6), w, h);
        }
    }

    /// An armed wipe has to say what it is about to take, in the panel, before
    /// the second press: the hint line is the only warning there is.
    #[test]
    fn an_armed_wipe_names_the_damage_in_the_hints() {
        let mut pane = resume_test_pane(6);
        pane.handle_key(ratatui::crossterm::event::KeyEvent::new(
            ratatui::crossterm::event::KeyCode::Char('w'),
            ratatui::crossterm::event::KeyModifiers::CONTROL,
        ));
        let text = resume_frame(&pane, 100, 24);
        assert!(text.contains("ALL 6 saved sessions"), "{text}");
        assert!(text.contains("any other key cancels"), "{text}");
    }

    #[test]
    fn a_rename_takes_over_the_search_box() {
        let mut pane = resume_test_pane(3);
        pane.handle_key(ratatui::crossterm::event::KeyEvent::new(
            ratatui::crossterm::event::KeyCode::Char('r'),
            ratatui::crossterm::event::KeyModifiers::CONTROL,
        ));
        let text = resume_frame(&pane, 90, 24);
        assert!(text.contains("rename"), "{text}");
        assert!(text.contains("session-0"), "prefilled with the id: {text}");
        assert!(text.contains("Enter to rename"), "{text}");
    }

    // A multi-word or emoji verb shimmers whole: the range is anchored on the
    // throbber, not on the last space, so "Weighing" is not left plain.
    #[test]
    fn multi_word_verb_is_accented_whole() {
        let base = Style::default();
        let theme = base.fg(theme_accent()).add_modifier(Modifier::BOLD);
        let anim = crate::anim::VerbAnim::Sweep {
            reverse: false,
            step_ms: crate::anim::SWEEP_SLOW_MS,
        };
        for verb in [
            "Weighing souls…",
            "🔥 Stoking the fire…",
            "Brewing ☕️ coffee…",
        ] {
            let t = crate::anim::THROBBER_FRAMES[0];
            let seg = format!("ctx 3% | {t} {verb} (14s)");
            let mut spans = Vec::new();
            push_accented(&mut spans, &seg, 0, base, theme, anim);
            let plain: String = spans
                .iter()
                .filter(|s| s.style == base)
                .map(|s| s.content.as_ref())
                .collect();
            assert_eq!(plain, format!("ctx 3% | {t}  (14s)"), "{verb}");
        }
    }

    // Stepping the sweep by `char` split emoji clusters (VS16, ZWJ) across
    // spans; every span boundary must now fall on a grapheme boundary.
    #[test]
    fn shimmer_never_splits_a_grapheme() {
        use unicode_segmentation::UnicodeSegmentation;
        let theme = Style::default().fg(theme_accent());
        let word = "Brewing ☕️ 👩‍💻 coffee…";
        let anim = crate::anim::VerbAnim::Sweep {
            reverse: false,
            step_ms: 1,
        };
        let cycle = u64::try_from(unicode_width::UnicodeWidthStr::width(word)).unwrap() + 20;
        for tick in 0..cycle {
            let mut spans = Vec::new();
            push_shimmered(&mut spans, word, tick, theme, None, anim);
            for s in &spans {
                let rejoined: String = s.content.graphemes(true).collect();
                assert_eq!(rejoined, s.content);
                assert!(
                    word.graphemes(true).any(|g| s.content.starts_with(g)),
                    "span {:?} starts mid-grapheme at tick {tick}",
                    s.content
                );
            }
        }
    }

    // Prefill sweeps the other way from generation. Tracking the brightest
    // column's position over successive ticks is what distinguishes them: a
    // regression that ignores `reverse` leaves both walking the same way.
    #[test]
    fn prefill_sweeps_the_opposite_way_from_generation() {
        let base = Style::default();
        let theme = base.fg(theme_accent()).add_modifier(Modifier::BOLD);
        let brightest =
            Color::Indexed(crate::status::SHIMMER_RAMP[crate::status::SHIMMER_RAMP.len() - 1]);
        let word = "Pondering…";
        // One full cycle, so the centre never wraps back within the sample.
        let cycle = u64::try_from(word.chars().count()).unwrap() + 20;

        // The column the bright centre sits on at each step of one sweep,
        // skipping the steps where it rests off-text.
        let centres = |anim: crate::anim::VerbAnim, step_ms: u64| -> Vec<usize> {
            (0..cycle)
                .filter_map(|step| {
                    let mut spans = Vec::new();
                    push_shimmered(&mut spans, word, step * step_ms, theme, None, anim);
                    let mut col = 0usize;
                    for s in &spans {
                        if s.style.fg == Some(brightest) {
                            return Some(col);
                        }
                        col += s.content.chars().count();
                    }
                    None
                })
                .collect()
        };

        let fast = centres(
            crate::anim::VerbAnim::Sweep {
                reverse: true,
                step_ms: crate::anim::SWEEP_FAST_MS,
            },
            crate::anim::SWEEP_FAST_MS,
        );
        let slow = centres(
            crate::anim::VerbAnim::Sweep {
                reverse: false,
                step_ms: crate::anim::SWEEP_SLOW_MS,
            },
            crate::anim::SWEEP_SLOW_MS,
        );

        assert!(
            fast.len() > 2,
            "prefill sweep never crossed the word: {fast:?}"
        );
        assert!(
            slow.len() > 2,
            "generation sweep never crossed the word: {slow:?}"
        );
        // Left-to-right: the centre's column increases. Right-to-left: it decreases.
        assert!(
            fast.windows(2).all(|w| w[0] <= w[1]),
            "prefill should sweep left-to-right: {fast:?}"
        );
        assert!(
            slow.windows(2).all(|w| w[0] >= w[1]),
            "generation should sweep right-to-left: {slow:?}"
        );
        assert!(fast.first() < fast.last() && slow.first() > slow.last());
    }

    // During a tool dispatch the verb does not sweep: every column takes the
    // same colour and the whole word pulses together. A regression to the
    // sweep shows up here as more than one distinct foreground on the word.
    // Reduced motion must leave the verb completely still. The sweep's resting
    // position is only one column clear of the text while the highlight is two
    // columns wide either side, so a frozen clock would otherwise leave the
    // word's first or last character permanently tinted: a stuck highlight
    // rather than a still word, and exactly what someone who turns motion off
    // is trying to get rid of.
    #[test]
    fn a_frozen_sweep_leaves_the_word_completely_flat() {
        let _motion = crate::anim::reduced_motion_test_guard();
        let base = Style::default();
        let theme = base.add_modifier(Modifier::BOLD);
        crate::anim::set_reduced_motion(true);
        for anim in [
            crate::anim::VerbAnim::Sweep {
                reverse: false,
                step_ms: crate::anim::SWEEP_SLOW_MS,
            },
            crate::anim::VerbAnim::Sweep {
                reverse: true,
                step_ms: crate::anim::SWEEP_FAST_MS,
            },
        ] {
            let mut spans = Vec::new();
            push_shimmered(&mut spans, "Pondering", 0, theme, None, anim);
            assert_eq!(
                spans.len(),
                1,
                "a still verb is one span, not a word with a tinted edge: {spans:?}"
            );
            for shade in crate::status::SHIMMER_RAMP {
                assert_ne!(
                    spans[0].style.fg,
                    Some(Color::Indexed(shade)),
                    "the frozen verb is wearing a sweep shade"
                );
            }
        }
    }

    #[test]
    fn verb_flash_paints_the_whole_word_one_colour() {
        let _guard = crate::anim::reduced_motion_test_guard();
        let base = Style::default();
        let theme = base.fg(theme_accent()).add_modifier(Modifier::BOLD);
        let flash = crate::anim::VerbAnim::Flash {
            period_ms: crate::anim::FLASH_PERIOD_MS,
        };
        let mut seen = Vec::new();
        for step in 0..40u64 {
            let mut spans = Vec::new();
            push_shimmered(&mut spans, "Chiseling…", step * 50, theme, None, flash);
            assert_eq!(
                spans.len(),
                1,
                "the flash is one span, not a graded sweep: {spans:?}"
            );
            assert_eq!(spans[0].content.as_ref(), "Chiseling…");
            seen.push(spans[0].style.fg);
        }
        // It is a pulse, not a static colour: several distinct shades appear
        // over one period.
        seen.sort_by_key(|c| format!("{c:?}"));
        seen.dedup();
        assert!(seen.len() > 3, "the flash does not pulse: {seen:?}");
    }

    // The flash stays inside the theme's own hue, exactly as the sweep does.
    #[test]
    fn verb_flash_never_goes_pure_white() {
        let _guard = crate::anim::reduced_motion_test_guard();
        let base = Style::default();
        let theme = base.fg(theme_accent()).add_modifier(Modifier::BOLD);
        let flash = crate::anim::VerbAnim::Flash {
            period_ms: crate::anim::FLASH_PERIOD_MS,
        };
        for step in 0..40u64 {
            let mut spans = Vec::new();
            push_shimmered(&mut spans, "Chiseling…", step * 50, theme, None, flash);
            let fg = spans[0].style.fg;
            assert_ne!(fg, Some(Color::Indexed(231)));
            assert_ne!(fg, Some(Color::White));
        }
    }

    // Reduced motion freezes the clock to 0, where a sine sits at its midpoint.
    // A half-lit verb is not a still one, so the flash arm checks the flag
    // itself and renders the resting colour.
    // A profile's flash must use the profile's own colours, not the built-in
    // olive. This is the branch the ordering inside `push_shimmered` exists to
    // protect: the ramp and the resting style are resolved before the flash
    // returns, so a flash under a profile pulses `rest` toward that profile's
    // brightest shade. Resolving them after the return would leave this
    // rendering in the default hue with no other test noticing.
    #[test]
    fn a_profile_flash_pulses_in_the_profile_colours() {
        let _motion = crate::anim::reduced_motion_test_guard();
        let base = Style::default();
        let theme = base.add_modifier(Modifier::BOLD);
        let rest: crate::anim::Rgb = (0x80, 0x00, 0x40); // nothing like the olive
        let shimmer = crate::profile::Shimmer {
            rest,
            ramp: [0xa0, 0xc0, 0xe0],
        };
        let flash = crate::anim::VerbAnim::Flash {
            period_ms: crate::anim::FLASH_PERIOD_MS,
        };

        // At rest (reduced motion) the word sits in the profile's own resting
        // colour, not the theme's.
        crate::anim::set_reduced_motion(true);
        let mut spans = Vec::new();
        push_shimmered(&mut spans, "Chiseling…", 0, theme, Some(shimmer), flash);
        crate::anim::set_reduced_motion(false);
        assert_eq!(spans.len(), 1);
        assert_eq!(
            spans[0].style.fg,
            Some(Color::Indexed(crate::anim::cube_index_rgb(rest))),
            "a profile's flash must rest in the profile's own colour"
        );

        // And while it pulses it never falls back to the built-in theme colour.
        for step in 0..40u64 {
            let mut spans = Vec::new();
            push_shimmered(
                &mut spans,
                "Chiseling…",
                step * 50,
                theme,
                Some(shimmer),
                flash,
            );
            assert_ne!(
                spans[0].style.fg,
                Some(Color::Indexed(crate::status::THEME_COLOR)),
                "the profile flash fell back to the built-in theme colour"
            );
        }
    }

    #[test]
    fn verb_flash_is_flat_at_rest_under_reduced_motion() {
        let _guard = crate::anim::reduced_motion_test_guard();
        let base = Style::default();
        let theme = base.fg(theme_accent()).add_modifier(Modifier::BOLD);
        let flash = crate::anim::VerbAnim::Flash {
            period_ms: crate::anim::FLASH_PERIOD_MS,
        };
        crate::anim::set_reduced_motion(true);
        let mut spans = Vec::new();
        push_shimmered(&mut spans, "Chiseling…", 0, theme, None, flash);
        crate::anim::set_reduced_motion(false);
        assert_eq!(spans.len(), 1);
        assert_eq!(
            spans[0].style.fg,
            Some(Color::Indexed(crate::status::THEME_COLOR)),
            "reduced motion must render the resting colour, not a half-lit sine"
        );
    }
}

#[cfg(test)]
mod diff_highlight_tests {
    use super::{OutputLog, Tone, diff_lang, render_diff_card, tone_fg};
    use crate::tools::diff::edit_preview;
    use ratatui::style::{Color, Modifier};
    use ratatui::text::Line;

    /// Every span of every row of the card, as (text, style).
    fn card(path: &str, old: &str, new: &str) -> Vec<Line<'static>> {
        let mut log = OutputLog::new();
        render_diff_card(&mut log, &edit_preview(path, old, new, false));
        log.lines.clone()
    }

    /// The row whose joined text contains `needle`.
    fn row<'a>(lines: &'a [Line<'static>], needle: &str) -> &'a Line<'static> {
        lines
            .iter()
            .find(|l| {
                l.spans
                    .iter()
                    .map(|s| s.content.as_ref())
                    .collect::<String>()
                    .contains(needle)
            })
            .unwrap_or_else(|| panic!("no row containing {needle:?}"))
    }

    fn fg_of(line: &Line<'static>, token: &str) -> Option<Color> {
        line.spans
            .iter()
            .find(|s| s.content.as_ref() == token)
            .unwrap_or_else(|| panic!("no span exactly {token:?}"))
            .style
            .fg
    }

    /// A Rust diff colours keywords, strings and comments differently, and
    /// every cell of a changed row still carries the diff background.
    #[test]
    fn rust_rows_are_highlighted_over_the_diff_background() {
        let old = "fn main() {\n    let x = 1;\n}\n";
        let new = "fn main() {\n    // note\n    let x = \"hi\";\n}\n";
        let lines = card("src/lib.rs", old, new);

        let string_row = row(&lines, "\"hi\"");
        let comment_row = row(&lines, "// note");
        let kw = fg_of(string_row, "let").expect("keyword coloured");
        let st = fg_of(string_row, "\"hi\"").expect("string coloured");
        let cm = fg_of(comment_row, "// note").expect("comment coloured");
        assert_ne!(kw, st, "keyword and string must differ");
        assert_ne!(kw, cm, "keyword and comment must differ");
        assert_ne!(st, cm, "string and comment must differ");
        // The comment keeps its italic, and the addition background survives
        // under every span of the row including the gutter.
        assert!(
            comment_row
                .spans
                .iter()
                .find(|s| s.content.as_ref() == "// note")
                .unwrap()
                .style
                .add_modifier
                .contains(Modifier::ITALIC)
        );
        for span in &comment_row.spans {
            assert_eq!(
                span.style.bg,
                Some(Color::Indexed(22)),
                "added background lost under {:?}",
                span.content
            );
        }
    }

    /// An extension that names no grammar falls back to the flat rendering:
    /// one uniform foreground over the diff background, no syntax at all.
    #[test]
    fn unknown_extension_falls_back_to_flat_rendering() {
        assert_eq!(diff_lang("notes.wobble"), None);
        assert_eq!(diff_lang("Makefile"), None);
        let lines = card("notes.wobble", "fn main() {}\n", "fn other() {}\n");
        let added = row(&lines, "fn other");
        for span in &added.spans {
            assert_eq!(span.style.bg, Some(Color::Indexed(22)));
            assert_eq!(
                span.style.fg,
                Some(Color::Indexed(194)),
                "flat rows keep the single card foreground"
            );
        }
    }

    /// The gutter, the `+`/`-` sigils and the `@@` headers are never
    /// syntax-coloured.
    #[test]
    fn gutter_and_hunk_headers_are_never_syntax_coloured() {
        let lines = card("src/lib.rs", "fn main() {}\n", "fn other() {}\n");
        let hunk = row(&lines, "@@");
        assert_eq!(hunk.spans.len(), 1);
        assert_eq!(hunk.spans[0].style.fg, Some(Color::Indexed(44)));
        let added = row(&lines, "fn other");
        let first = &added.spans[0];
        assert!(
            first.content.contains('+'),
            "first span is the gutter + sigil, got {:?}",
            first.content
        );
        assert_eq!(
            first.style.fg,
            Some(Color::Indexed(194)),
            "the gutter keeps the card foreground"
        );
    }

    /// A block comment spanning several added lines is coloured consistently
    /// on every one of them — the case line-by-line highlighting gets wrong.
    #[test]
    fn multi_line_comment_is_coloured_on_every_row() {
        let old = "fn main() {}\n";
        let new = "/* one\n   two\n   three */\nfn main() {}\n";
        let lines = card("src/lib.rs", old, new);
        // The comment is one tree-sitter node, so it arrives as a single run
        // split across rows; each row's slice must carry the same colour.
        let a = row(&lines, "/* one");
        let b = row(&lines, "   two");
        let c = row(&lines, "three */");
        let grab = |l: &Line<'static>| l.spans.last().unwrap().style.fg;
        assert_eq!(grab(a), grab(b), "rows 1 and 2 of the comment differ");
        assert_eq!(grab(b), grab(c), "rows 2 and 3 of the comment differ");
        assert!(grab(a).is_some(), "the comment is coloured at all");
        // …and it is not the row's plain foreground.
        assert_ne!(grab(a), Some(Color::Indexed(194)));
    }

    /// Word-diff emphasis survives on a row that is also syntax-highlighted:
    /// the changed run keeps the syntax foreground but takes the brighter
    /// background and bold.
    #[test]
    fn word_diff_emphasis_survives_highlighting() {
        let old = "let alpha = 1;\n";
        let new = "let bravo = 1;\n";
        let lines = card("src/lib.rs", old, new);
        let added = row(&lines, "bravo");
        let emph: Vec<_> = added
            .spans
            .iter()
            .filter(|s| s.style.bg == Some(Color::Indexed(28)))
            .collect();
        assert!(!emph.is_empty(), "no emphasised run on the added row");
        assert!(
            emph.iter()
                .all(|s| s.style.add_modifier.contains(Modifier::BOLD)),
            "emphasis lost its bold"
        );
        let removed = row(&lines, "alpha");
        assert!(
            removed
                .spans
                .iter()
                .any(|s| s.style.bg == Some(Color::Indexed(88))),
            "no emphasised run on the removed row"
        );
    }

    /// Toning lifts colours over the added background and mutes them over the
    /// removed one, so the two sides read differently — and context rows are
    /// left exactly as the highlighter gave them.
    #[test]
    fn toning_lifts_additions_and_mutes_removals() {
        let lum = |c: Color| {
            let [r, g, b] = super::color_rgb(c).expect("resolvable");
            super::luminance(f32::from(r), f32::from(g), f32::from(b))
        };
        for c in [Color::Magenta, Color::Cyan, Color::DarkGray, Color::Green] {
            let a = tone_fg(c, Tone::Add);
            let d = tone_fg(c, Tone::Del);
            assert_ne!(a, d, "{c:?} must differ between the two sides");
            assert!(lum(a) >= 0.5, "{c:?} too dark for the green background");
            assert!(lum(d) <= 0.75, "{c:?} too hot for the red background");
            assert!(lum(a) > lum(d), "{c:?}: additions must read brighter");
            assert_eq!(tone_fg(c, Tone::Context), c, "context is untouched");
        }
        assert_eq!(
            tone_fg(Color::Reset, Tone::Add),
            Color::Reset,
            "Reset has no fixed value to tone"
        );
    }

    /// Extension mapping covers the common languages and never guesses.
    #[test]
    fn language_detection_maps_known_extensions() {
        for (path, lang) in [
            ("src/tui.rs", "rust"),
            ("a/b/main.PY", "python"),
            ("x.tsx", "tsx"),
            ("x.hpp", "cpp"),
            ("deploy.sh", "bash"),
            ("Cargo.toml", "toml"),
        ] {
            assert_eq!(diff_lang(path), Some(lang), "{path}");
        }
        for path in ["README", "data.bin", "x.unknownext", ""] {
            assert_eq!(diff_lang(path), None, "{path}");
        }
    }

    /// Ignoring styles, a highlighted card shows exactly the same characters
    /// as a flat one: highlighting splits spans, it never edits text.
    #[test]
    fn highlighting_changes_no_text() {
        let old = "fn main() {\n    let x = 1;\n}\n";
        let new = "fn main() {\n    let x = 2;\n}\n";
        let flat = card("notes.wobble", old, new);
        let lit = card("src/lib.rs", old, new);
        let flatten = |ls: &[Line<'static>]| {
            ls.iter()
                .map(|l| {
                    l.spans
                        .iter()
                        .map(|s| s.content.as_ref())
                        .collect::<String>()
                })
                .collect::<Vec<_>>()
        };
        let (mut a, mut b) = (flatten(&flat), flatten(&lit));
        // Only the header names the path, which differs by construction.
        a.remove(0);
        b.remove(0);
        assert_eq!(a, b);
    }

    fn sample_media(source: &str, size_bytes: u64, path: &str) -> crate::tui::MediaAttachmentInfo {
        crate::tui::MediaAttachmentInfo {
            source: source.to_owned(),
            size_bytes,
            media_type: "image/png".to_owned(),
            dimensions: Some((472, 458)),
            path: path.to_owned(),
        }
    }

    #[test]
    fn media_attachment_banner_formats_single_and_multiple_and_toggles() {
        use crate::tui::{OutputLog, line_text};
        let mut log = OutputLog::new();
        log.push_media_attachment(sample_media("clipboard", 43 * 1024, "/tmp/cache/aaa.png"));
        assert_eq!(log.lines.len(), 1);
        assert_eq!(
            line_text(&log.lines[0]),
            "▸ 📎 1 media attached (clipboard, 43 KB, image/png)  (ctrl+o to expand)"
        );

        // Expanding shows the header with ▾ + collapse hint and one detail row.
        assert!(log.toggle_media_attachments());
        assert_eq!(log.lines.len(), 2);
        assert_eq!(
            line_text(&log.lines[0]),
            "▾ 📎 1 media attached (clipboard, 43 KB, image/png)  (ctrl+o to collapse)"
        );
        assert!(line_text(&log.lines[1]).contains("/tmp/cache/aaa.png"));
        assert!(line_text(&log.lines[1]).contains("472x458"));

        // Collapsing restores the single line.
        assert!(log.toggle_media_attachments());
        assert_eq!(log.lines.len(), 1);
        assert_eq!(
            line_text(&log.lines[0]),
            "▸ 📎 1 media attached (clipboard, 43 KB, image/png)  (ctrl+o to expand)"
        );

        // A second paste coalesces into the same open banner.
        log.push_media_attachment(sample_media("shot.png", 128 * 1024, "/tmp/cache/bbb.png"));
        assert_eq!(log.lines.len(), 1);
        assert_eq!(
            line_text(&log.lines[0]),
            "▸ 📎 2 media attached  (ctrl+o to expand)"
        );

        // Expanding 2 attachments shows both detail lines.
        assert!(log.toggle_media_attachments());
        assert_eq!(log.lines.len(), 3);
        assert_eq!(
            line_text(&log.lines[0]),
            "▾ 📎 2 media attached  (ctrl+o to collapse)"
        );
        assert!(line_text(&log.lines[1]).contains("#1 clipboard"));
        assert!(line_text(&log.lines[2]).contains("#2 shot.png"));
    }

    #[test]
    fn media_attachment_close_and_remove_and_shift_subsequent_lines() {
        use crate::tui::{OutputLog, line_text};
        let mut log = OutputLog::new();
        log.push_media_attachment(sample_media("clipboard", 43 * 1024, "/tmp/a.png"));
        log.close_media_attachments();
        log.push_plain("after");
        assert_eq!(log.lines.len(), 2);

        // Toggling a closed banner still works and preserves lines after it.
        assert!(log.toggle_media_attachments());
        assert_eq!(log.lines.len(), 3);
        assert_eq!(line_text(&log.lines[2]), "after");

        // A new paste starts a fresh banner rather than merging into the closed one.
        log.push_media_attachment(sample_media("photo.png", 10 * 1024, "/tmp/b.png"));
        assert_eq!(log.lines.len(), 4);
        assert_eq!(
            line_text(&log.lines[3]),
            "▸ 📎 1 media attached (photo.png, 10 KB, image/png)  (ctrl+o to expand)"
        );

        // Removing the open banner drops only the newly opened one.
        log.remove_open_media_attachments();
        assert_eq!(log.lines.len(), 3);
        assert_eq!(line_text(&log.lines[2]), "after");
    }
}

#[cfg(test)]
mod rule_row_tests {
    use super::*;

    fn rule_with_label(label: &str) -> (Buffer, Rect) {
        let rule = Rect::new(0, 0, 30, 1);
        let mut buf = Buffer::empty(rule);
        buf.set_string(
            0,
            0,
            "─".repeat(30),
            Style::default().fg(Color::Indexed(114)),
        );
        let w = u16::try_from(label.width()).unwrap();
        buf.set_string(
            30 - 2 - w,
            0,
            label,
            Style::default().fg(Color::Indexed(245)),
        );
        (buf, rule)
    }

    /// The rewrite reproduces the row cell for cell: the label's text in
    /// order (dot included) and the rule around it, a wide glyph once.
    #[test]
    fn a_rule_row_reads_back_as_drawn() {
        let (buf, rule) = rule_with_label(" ✨ 72.1 t/s ");
        let (x, y, cells) = row_cells(&buf, rule).expect("a plain row");
        assert_eq!((x, y), (0, 0));
        let text: String = cells.iter().map(|(s, _)| s.as_str()).collect();
        assert!(text.contains(" ✨ 72.1 t/s "), "{text}");
        let columns: usize = cells.iter().map(|(s, _)| s.width().max(1)).sum();
        assert_eq!(columns, 30, "the row covers the rule exactly: {text}");
        assert_eq!(cells[0].1, Color::Indexed(114));
    }

    /// An overlay with a background on the row is not a plain rule; the
    /// rewrite leaves it to the frame diff.
    #[test]
    fn an_overlay_on_the_rule_is_left_alone() {
        let (mut buf, rule) = rule_with_label(" 72.1 t/s ");
        buf.set_string(3, 0, "menu", Style::default().bg(Color::Indexed(236)));
        assert!(row_cells(&buf, rule).is_none());
    }
}

#[cfg(test)]
mod text_emoji_tests {
    use super::*;

    /// Only a one-column character made emoji by U+FE0F is settled: an emoji
    /// that is two columns on its own, or a plain character, is not.
    #[test]
    fn text_emoji_are_the_selector_forms_only() {
        assert!(is_text_emoji("✈\u{fe0f}"));
        assert!(is_text_emoji("❄\u{fe0f}"));
        assert!(!is_text_emoji("✨"));
        assert!(!is_text_emoji("🧠"));
        assert!(!is_text_emoji("✈"));
        assert!(!is_text_emoji("a"));
    }
}
