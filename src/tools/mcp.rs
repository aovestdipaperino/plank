// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! MCP client: external tools from stdio and Streamable HTTP MCP servers.
//!
//! Port of the "MCP Client" section of `ds4_agent.c` (mcp-support branch).
//! Servers listed in a `.mcp.json` file are either spawned as long-lived
//! subprocesses speaking newline-delimited JSON-RPC 2.0 on stdin/stdout (the
//! MCP stdio transport, `"command"` entries) or reached over the Streamable
//! HTTP transport (`"url"` entries): each JSON-RPC message is one POST, and
//! the reply comes back as plain JSON or as a short SSE stream; a server-
//! assigned `Mcp-Session-Id` is echoed on every subsequent request. The
//! client is intentionally synchronous: one tool call blocks the worker for
//! one round trip, exactly like every other tool.
//!
//! Tool names are namespaced `mcp__<server>__<tool>` so they never collide
//! across servers or with native tools. Tools listed in a server's
//! `primaryTools` get their full JSON schema in the system prompt; the rest
//! appear in a compact directory and are described on demand via the
//! `mcp_describe` tool.

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

use crate::call::ToolCall;
use crate::grid::{GridStaging, WriteBack};
use crate::platform::CommandExt as _;

/// Timeout for one MCP request round trip, in seconds.
///
/// From `mcp.timeoutSecs`; see [`crate::settings`]. A server that ignores a
/// request burns this whole budget and is then marked dead, dropping all of
/// its tools, so a slow-starting server is a reason to raise it.
fn mcp_timeout_sec() -> u64 {
    crate::settings::active().mcp.timeout_secs
}

/// Bytes of a stdio server's stderr kept for diagnostics.
///
/// Enough for a startup error or a panic line; a chatty server that logs to
/// stderr forever must not grow this without bound.
const STDERR_TAIL_CAP: usize = 4096;

// ============================================================================
// Minimal JSON value (port of agent_json)
// ============================================================================

/// A parsed JSON value, mirroring the C `agent_json` tree.
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON number (always stored as f64, like the C port).
    Num(f64),
    /// JSON string.
    Str(String),
    /// JSON array.
    Arr(Vec<Json>),
    /// JSON object with insertion-ordered keys.
    Obj(Vec<(String, Json)>),
}

impl Json {
    /// Looks up an object member by key.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(members) => members.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Returns the string value of an object member, or the default.
    #[must_use]
    pub fn str_or<'a>(&'a self, key: &str, def: &'a str) -> &'a str {
        match self.get(key) {
            Some(Json::Str(s)) => s,
            _ => def,
        }
    }
}

/// Deepest array/object nesting the parser accepts. Every level is one
/// recursive `parse_value` frame, so an unbounded `[[[[...` from a misbehaving
/// server would otherwise overflow the stack.
const JSON_MAX_DEPTH: usize = 256;

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    /// Current array/object nesting depth, bounded by [`JSON_MAX_DEPTH`].
    depth: usize,
}

impl JsonParser<'_> {
    fn peek(&self) -> u8 {
        *self.bytes.get(self.pos).unwrap_or(&0)
    }

    fn bump(&mut self) -> u8 {
        let c = self.peek();
        if c != 0 {
            self.pos += 1;
        }
        c
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), b' ' | b'\t' | b'\n' | b'\r') {
            self.pos += 1;
        }
    }

    fn eat(&mut self, lit: &str) -> bool {
        if self.bytes[self.pos..].starts_with(lit.as_bytes()) {
            self.pos += lit.len();
            true
        } else {
            false
        }
    }

    fn parse_string_raw(&mut self) -> Option<String> {
        if self.bump() != b'"' {
            return None;
        }
        let mut out = String::new();
        loop {
            match self.bump() {
                0 => return None,
                b'"' => return Some(out),
                b'\\' => match self.bump() {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{8}'),
                    b'f' => out.push('\u{c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let mut cp: u32 = 0;
                        for _ in 0..4 {
                            let h = self.bump();
                            cp = (cp << 4)
                                | u32::from(match h {
                                    b'0'..=b'9' => h - b'0',
                                    b'a'..=b'f' => h - b'a' + 10,
                                    b'A'..=b'F' => h - b'A' + 10,
                                    _ => return None,
                                });
                        }
                        // Like the C port, only the basic multilingual plane is
                        // handled; unpaired surrogates fall back to U+FFFD.
                        out.push(char::from_u32(cp).unwrap_or('\u{fffd}'));
                    }
                    _ => return None,
                },
                c => {
                    // Raw bytes pass through; multi-byte UTF-8 is copied as-is.
                    let start = self.pos - 1;
                    let len = utf8_len(c);
                    let end = (start + len).min(self.bytes.len());
                    out.push_str(&String::from_utf8_lossy(&self.bytes[start..end]));
                    self.pos = end;
                }
            }
        }
    }

    fn parse_value(&mut self) -> Option<Json> {
        self.skip_ws();
        match self.peek() {
            b'"' => self.parse_string_raw().map(Json::Str),
            b'n' if self.eat("null") => Some(Json::Null),
            b't' if self.eat("true") => Some(Json::Bool(true)),
            b'f' if self.eat("false") => Some(Json::Bool(false)),
            b'-' | b'0'..=b'9' => {
                let start = self.pos;
                if self.peek() == b'-' {
                    self.pos += 1;
                }
                while matches!(self.peek(), b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-') {
                    self.pos += 1;
                }
                let text = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
                text.parse::<f64>().ok().map(Json::Num)
            }
            b'[' => {
                self.pos += 1;
                self.depth += 1;
                if self.depth > JSON_MAX_DEPTH {
                    return None;
                }
                let mut items = Vec::new();
                self.skip_ws();
                if self.peek() == b']' {
                    self.pos += 1;
                    self.depth -= 1;
                    return Some(Json::Arr(items));
                }
                loop {
                    items.push(self.parse_value()?);
                    self.skip_ws();
                    match self.bump() {
                        b',' => {}
                        b']' => {
                            self.depth -= 1;
                            return Some(Json::Arr(items));
                        }
                        _ => return None,
                    }
                }
            }
            b'{' => {
                self.pos += 1;
                self.depth += 1;
                if self.depth > JSON_MAX_DEPTH {
                    return None;
                }
                let mut members = Vec::new();
                self.skip_ws();
                if self.peek() == b'}' {
                    self.pos += 1;
                    self.depth -= 1;
                    return Some(Json::Obj(members));
                }
                loop {
                    self.skip_ws();
                    let key = self.parse_string_raw()?;
                    self.skip_ws();
                    if self.bump() != b':' {
                        return None;
                    }
                    let val = self.parse_value()?;
                    members.push((key, val));
                    self.skip_ws();
                    match self.bump() {
                        b',' => {}
                        b'}' => {
                            self.depth -= 1;
                            return Some(Json::Obj(members));
                        }
                        _ => return None,
                    }
                }
            }
            _ => None,
        }
    }
}

const fn utf8_len(first: u8) -> usize {
    match first {
        0xC0..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF7 => 4,
        _ => 1,
    }
}

/// Parses one complete JSON document; `None` on any syntax error.
#[must_use]
pub fn json_parse(text: &str) -> Option<Json> {
    JsonParser {
        bytes: text.as_bytes(),
        pos: 0,
        depth: 0,
    }
    .parse_value()
}

/// Appends `s` as a JSON string literal (quotes and escapes included).
pub fn json_escape(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Serializes a [`Json`] value back to compact JSON text.
///
/// Used to re-embed `inputSchema` in the tools prompt, mirroring
/// `agent_json_write`.
pub fn json_write(out: &mut String, v: &Json) {
    match v {
        Json::Null => out.push_str("null"),
        Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Json::Num(n) => {
            #[allow(clippy::float_cmp)] // exact integrality check, like the C port
            if n.round() == *n && n.abs() < 1e15 {
                let _ = write!(out, "{n:.0}");
            } else {
                let _ = write!(out, "{n}");
            }
        }
        Json::Str(s) => json_escape(out, s),
        Json::Arr(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                json_write(out, item);
            }
            out.push(']');
        }
        Json::Obj(members) => {
            out.push('{');
            for (i, (k, val)) in members.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                json_escape(out, k);
                out.push(':');
                json_write(out, val);
            }
            out.push('}');
        }
    }
}

// ============================================================================
// MCP server process and protocol
// ============================================================================

/// One tool advertised by an MCP server.
#[derive(Debug, Clone)]
pub struct McpTool {
    /// Tool name as advertised by the server (un-namespaced).
    pub name: String,
    /// Tool description from `tools/list`.
    pub description: String,
    /// Raw compact JSON text of `inputSchema`; a default object if absent.
    pub schema_json: String,
    /// Full schema in the system prompt vs directory entry.
    pub primary: bool,
}

/// A resource advertised by an MCP server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpResource {
    /// The resource URI, used verbatim in the `{server}:{uri}` token.
    pub uri: String,
    /// Human-readable label; empty when the server gave none.
    pub name: String,
    /// MIME type; empty when the server gave none.
    pub mime: String,
}

/// Extracts the `resources` array from a `resources/list` result.
fn parse_resources(root: &Json) -> Vec<McpResource> {
    let Some(Json::Arr(list)) = root.get("resources") else {
        return Vec::new();
    };
    list.iter()
        .filter_map(|r| {
            let uri = r.str_or("uri", "");
            if uri.is_empty() {
                return None;
            }
            Some(McpResource {
                uri: uri.to_string(),
                name: r.str_or("name", "").to_string(),
                mime: r.str_or("mimeType", "").to_string(),
            })
        })
        .collect()
}

/// Builds `{server}:{uri}` completion candidates for one server's resources.
fn resource_candidates_from(
    server: &str,
    resources: &[McpResource],
) -> Vec<crate::complete::Candidate> {
    resources
        .iter()
        .map(|r| crate::complete::Candidate {
            text: format!("{server}:{}", r.uri),
            kind: crate::complete::Kind::Resource,
            demoted: false,
        })
        .collect()
}

/// Collects completion candidates for every live server's resources.
#[must_use]
pub fn resource_candidates(servers: &[McpServer]) -> Vec<crate::complete::Candidate> {
    servers
        .iter()
        .filter(|s| s.alive())
        .flat_map(|s| resource_candidates_from(&s.name, s.resources()))
        .collect()
}

/// Config for one server parsed from `.mcp.json`, before it is started.
#[derive(Debug, Clone)]
pub struct McpServerConfig {
    /// Server name (the key in `mcpServers`); never contains `__`.
    pub name: String,
    /// Executable to spawn (stdio transport). Empty when `url` is set.
    pub command: String,
    /// Argv tail.
    pub args: Vec<String>,
    /// Extra environment `(key, value)` pairs.
    pub env: Vec<(String, String)>,
    /// Endpoint for the Streamable HTTP transport (`"type": "http"` entries).
    /// Empty for stdio servers.
    pub url: String,
    /// Extra HTTP headers `(name, value)` sent with every request (e.g. an
    /// `Authorization` bearer token). HTTP transport only.
    pub headers: Vec<(String, String)>,
    /// Tool names granted a full schema in the prompt; `None` = all primary.
    pub primary_tools: Option<Vec<String>>,
}

/// Liveness of a stdio MCP server's subprocess.
enum StdioConn {
    Alive(StdioTransport),
    Dead { error: String },
}

/// The wire a server is reached over: a spawned subprocess speaking
/// newline-delimited JSON-RPC (stdio), a Streamable HTTP endpoint where
/// each request is one POST answered with JSON or a short SSE stream, or an
/// offline cached-advertisement shadow.
enum ServerLink {
    Stdio {
        /// Config kept so a dead stdio server can be restarted ([`McpServer::revive`]).
        config: McpServerConfig,
        conn: StdioConn,
    },
    Http(HttpTransport),
    /// No wire at all: a server whose advertisement was restored from cache
    /// because it failed to start. Rendered into the prompt like any other
    /// server so Tier 1 stays byte-stable; every request fails immediately.
    Offline,
}

struct StdioTransport {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
    rbuf: Vec<u8>,
    /// Tail of the server's stderr, drained by a reader thread.
    ///
    /// A server that dies during startup usually explains why on stderr (a
    /// missing index, a bad flag, a panic). Discarding it left every such
    /// death indistinguishable from a timeout, so keep the last
    /// [`STDERR_TAIL_CAP`] bytes to quote back in the error.
    stderr_tail: std::sync::Arc<std::sync::Mutex<String>>,
}

impl Drop for StdioTransport {
    fn drop(&mut self) {
        // Mirror agent_mcp_server_close: SIGTERM, up to 1s grace, then SIGKILL.
        // Runs both on server drop and whenever a failed stdio server
        // transitions to `StdioConn::Dead`, so a timed-out subprocess never
        // outlives plank or lingers as a zombie.
        crate::tools::bash::kill_process_group(&mut self.child);
    }
}

struct HttpTransport {
    url: String,
    headers: Vec<(String, String)>,
    /// `Mcp-Session-Id` echoed back on every request once the server assigns
    /// one on `initialize` (Streamable HTTP session binding).
    session_id: Option<String>,
    agent: ureq::Agent,
}

/// A live MCP server connection with its advertised tools.
pub struct McpServer {
    /// Server name used in `mcp__<server>__<tool>`.
    pub name: String,
    /// Tools advertised at handshake time.
    pub tools: Vec<McpTool>,
    /// Free-text usage instructions from the initialize response; empty when
    /// the server provided none.
    pub instructions: String,
    /// Resources advertised at handshake time.
    resources: Vec<McpResource>,
    link: ServerLink,
    next_id: i64,
}

impl std::fmt::Debug for McpServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpServer")
            .field("name", &self.name)
            .field("alive", &self.alive())
            .field("tools", &self.tools.len())
            .finish_non_exhaustive()
    }
}

impl McpServer {
    /// Connects to the server: spawns the subprocess for a `command` config
    /// (stdin/stdout piped, stderr dropped), or sets up a Streamable HTTP
    /// client for a `url` config. No I/O happens for HTTP until
    /// [`handshake`](Self::handshake).
    ///
    /// # Errors
    /// Returns a message when the executable cannot be started.
    pub fn spawn(cfg: &McpServerConfig) -> Result<Self, String> {
        let link = if cfg.url.is_empty() {
            let mut child = Command::new(&cfg.command)
                .args(&cfg.args)
                .envs(cfg.env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                // stderr is piped, not inherited: it must never interleave
                // with the UI, but it is the only place a server explains its
                // own death, so a thread drains it into `stderr_tail`.
                .stderr(Stdio::piped())
                .spawn_tree()
                .map_err(|e| format!("failed to start {}: {e}", cfg.command))?;
            let stdin = child.stdin.take().ok_or("no stdin pipe")?;
            let stdout = child.stdout.take().ok_or("no stdout pipe")?;
            let stderr_tail = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
            if let Some(mut err) = child.stderr.take() {
                let sink = std::sync::Arc::clone(&stderr_tail);
                // Detached: it ends at EOF when the child's stderr closes.
                std::thread::spawn(move || {
                    let mut chunk = [0u8; 1024];
                    loop {
                        let Ok(n) = std::io::Read::read(&mut err, &mut chunk) else {
                            return;
                        };
                        if n == 0 {
                            return;
                        }
                        let Ok(mut tail) = sink.lock() else { return };
                        tail.push_str(&String::from_utf8_lossy(&chunk[..n]));
                        // Keep the tail, dropping whole chars off the front:
                        // the newest lines are the ones worth reporting.
                        if tail.len() > STDERR_TAIL_CAP {
                            let cut = tail.len() - STDERR_TAIL_CAP;
                            let cut = (cut..tail.len())
                                .find(|i| tail.is_char_boundary(*i))
                                .unwrap_or(tail.len());
                            tail.drain(..cut);
                        }
                    }
                });
            }
            ServerLink::Stdio {
                config: cfg.clone(),
                conn: StdioConn::Alive(StdioTransport {
                    child,
                    stdin,
                    stdout,
                    rbuf: Vec::new(),
                    stderr_tail,
                }),
            }
        } else {
            let agent: ureq::Agent = ureq::Agent::config_builder()
                .timeout_global(Some(Duration::from_secs(mcp_timeout_sec())))
                .build()
                .into();
            ServerLink::Http(HttpTransport {
                url: cfg.url.clone(),
                headers: cfg.headers.clone(),
                session_id: None,
                agent,
            })
        };
        Ok(Self {
            name: cfg.name.clone(),
            tools: Vec::new(),
            instructions: String::new(),
            resources: Vec::new(),
            link,
            next_id: 0,
        })
    }

    /// Starts a stdio server that stopped answering again, in place: a fresh
    /// process and a fresh handshake, the old one killed by its drop.
    ///
    /// Without this, one slow request left a server dead for the rest of the
    /// session while its process kept running, and every later call got the
    /// generic "not available" with no way back.
    ///
    /// # Errors
    /// A message naming the server, why it stopped, and why the restart
    /// failed; or that it cannot be restarted (HTTP, offline shadow).
    fn revive(&mut self) -> Result<(), String> {
        let ServerLink::Stdio {
            config,
            conn: StdioConn::Dead { error },
        } = &self.link
        else {
            return Err(format!("mcp server {} is not running", self.name));
        };
        let cfg = config.clone();
        let why = error.clone();
        match spawn_and_handshake(&cfg) {
            Ok(fresh) => {
                *self = fresh;
                Ok(())
            }
            Err(e) => Err(format!(
                "mcp server {} stopped responding ({why}); restarting it failed: {e}",
                self.name
            )),
        }
    }

    /// Builds a server that renders into the prompt from a cached
    /// advertisement but has no transport.
    ///
    /// Used when a globally-configured server fails to start: dropping it would
    /// change the system prompt text and invalidate the Tier 1 KV snapshot, so
    /// its last-known-good advertisement stands in and its tools report the
    /// server as not running when called.
    #[must_use]
    pub fn offline(rec: &crate::tools::mcp_advert::AdvertRecord) -> Self {
        Self {
            name: rec.server.clone(),
            tools: rec.tools.clone(),
            instructions: rec.instructions.clone(),
            resources: rec.resources.clone(),
            link: ServerLink::Offline,
            next_id: 0,
        }
    }

    /// True when this server is a cached-advertisement stand-in with no wire.
    #[must_use]
    pub fn is_offline(&self) -> bool {
        matches!(self.link, ServerLink::Offline)
    }

    /// Snapshots everything this server contributes to the system prompt.
    #[must_use]
    pub fn advert_record(&self) -> crate::tools::mcp_advert::AdvertRecord {
        crate::tools::mcp_advert::AdvertRecord {
            server: self.name.clone(),
            instructions: self.instructions.clone(),
            tools: self.tools.clone(),
            resources: self.resources.clone(),
        }
    }

    /// True when the transport has not failed.
    #[must_use]
    pub fn alive(&self) -> bool {
        matches!(
            self.link,
            ServerLink::Stdio {
                conn: StdioConn::Alive(_),
                ..
            } | ServerLink::Http(_)
        )
    }

    /// Resources advertised at handshake time.
    #[must_use]
    pub fn resources(&self) -> &[McpResource] {
        &self.resources
    }

    /// Sends a JSON-RPC request and waits for the matching reply.
    ///
    /// Notifications and replies to older calls are discarded. Returns the
    /// `result` value on success.
    ///
    /// # Errors
    /// Returns a message on transport failure or a JSON-RPC `error` reply.
    fn request(&mut self, method: &str, params_json: &str) -> Result<Json, String> {
        // Bound before the match: the match mutably borrows `self.link`,
        // so `self.name` is not readable inside an arm.
        let name = self.name.clone();
        self.next_id += 1;
        let id = self.next_id;
        let mut req = format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"method\":");
        json_escape(&mut req, method);
        req.push_str(",\"params\":");
        req.push_str(params_json);
        req.push('}');
        match &mut self.link {
            ServerLink::Stdio { conn, .. } => match conn {
                StdioConn::Alive(t) => {
                    let resp = t.round_trip(&req, id);
                    if let Err(e) = &resp {
                        *conn = StdioConn::Dead { error: e.clone() };
                    }
                    resp
                }
                StdioConn::Dead { error } => Err(error.clone()),
            },
            ServerLink::Http(t) => t.round_trip(&req, Some(id)),
            ServerLink::Offline => Err(offline_error(&name)),
        }
    }

    fn notify(&mut self, method: &str) -> bool {
        let body = format!("{{\"jsonrpc\":\"2.0\",\"method\":\"{method}\",\"params\":{{}}}}");
        match &mut self.link {
            ServerLink::Stdio { conn, .. } => match conn {
                StdioConn::Alive(t) => {
                    let ok = t.write_line(&body);
                    if !ok {
                        *conn = StdioConn::Dead {
                            error: "it stopped responding".to_string(),
                        };
                    }
                    ok
                }
                StdioConn::Dead { .. } => false,
            },
            // Streamable HTTP: a notification is a plain POST the server
            // acknowledges with 202 Accepted; any reply body is ignored.
            ServerLink::Http(t) => t.round_trip(&body, None).is_ok(),
            ServerLink::Offline => false,
        }
    }

    /// Full startup handshake: initialize, initialized, `tools/list`.
    ///
    /// # Errors
    /// Returns a message on any protocol failure; the caller drops the server
    /// rather than exposing broken tools to the model.
    pub fn handshake(&mut self, primary_tools: Option<&[String]>) -> Result<(), String> {
        let init_params = "{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{},\
             \"clientInfo\":{\"name\":\"plank\",\"version\":\"1.0\"}}";
        let init_result = self.request("initialize", init_params)?;
        // Servers may declare free-text usage guidance for their tools; it is
        // injected into the system prompt alongside the schemas.
        self.instructions = init_result.str_or("instructions", "").trim().to_string();
        if !self.notify("notifications/initialized") {
            return Err("failed to send notifications/initialized".to_string());
        }
        let result = self.request("tools/list", "{}")?;
        if let Some(Json::Arr(tools)) = result.get("tools") {
            for t in tools {
                let Some(Json::Str(name)) = t.get("name") else {
                    continue;
                };
                let primary = primary_tools.is_none_or(|list| list.iter().any(|p| p == name));
                let mut schema_json = String::new();
                match t.get("inputSchema") {
                    Some(schema) => json_write(&mut schema_json, schema),
                    None => schema_json.push_str("{\"type\":\"object\",\"properties\":{}}"),
                }
                self.tools.push(McpTool {
                    name: name.clone(),
                    description: t.str_or("description", "").to_string(),
                    schema_json,
                    primary,
                });
            }
        }
        // Servers may return `tools/list` in a nondeterministic order (e.g. from
        // an unordered map). Sort by name so the rendered schemas — and hence the
        // fingerprinted system-prompt KV snapshot (`sysprompt.kv`) — are byte-stable
        // across launches; otherwise the snapshot rebuilds on nearly every start.
        self.tools.sort_by(|a, b| a.name.cmp(&b.name));
        // Resources are optional. Only ask a server that advertised the
        // capability: one that silently ignores unknown methods (rather than
        // replying -32601) would stall the whole handshake for
        // the whole request timeout and then be marked dead, costing us all of its
        // tools for a mere completion nicety.
        let advertises_resources = init_result
            .get("capabilities")
            .and_then(|c| c.get("resources"))
            .is_some();
        if advertises_resources && let Ok(res) = self.request("resources/list", "{}") {
            self.resources = parse_resources(&res);
        }
        Ok(())
    }

    fn find_tool(&self, name: &str) -> Option<&McpTool> {
        self.tools.iter().find(|t| t.name == name)
    }
}

impl StdioTransport {
    /// Explains a failed read: whether the child died (with its status and
    /// whatever it said on stderr) or simply never answered in time.
    ///
    /// `initialize` failing because a server exits on startup and a server
    /// that ignores requests are very different problems, and the operator
    /// can only act on the difference if the message states it.
    fn failure_reason(&mut self) -> String {
        // EOF on stdout races the child's exit: the pipe closes before
        // `waitpid` reports a status, so an immediate `try_wait` says "still
        // running" for a server that has already died and the message would
        // wrongly blame the timeout. Give the exit a brief grace period.
        let grace = Instant::now() + Duration::from_millis(250);
        let exited = loop {
            match self.child.try_wait() {
                Ok(Some(status)) => break Some(status),
                Ok(None) if Instant::now() < grace => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                // Still running past the grace period, or unknowable.
                _ => break None,
            }
        };
        let tail = self
            .stderr_tail
            .lock()
            .map(|t| t.trim().to_string())
            .unwrap_or_default();
        let mut msg = match exited {
            Some(status) => match status.code() {
                Some(code) => format!("server exited with status {code}"),
                None => "server was killed by a signal".to_string(),
            },
            None => format!("no response within {}s", mcp_timeout_sec()),
        };
        if !tail.is_empty() {
            // Last line first: a startup error is usually the final thing
            // written before the process gives up.
            let last = tail.lines().next_back().unwrap_or(&tail);
            let _ = write!(msg, ": {last}");
        }
        msg
    }

    /// Reads one newline-delimited message, blocking up to `deadline`.
    ///
    /// Returns `None` on timeout, EOF, or error (the caller marks the server
    /// dead).
    fn read_line(&mut self, deadline: Instant) -> Option<String> {
        loop {
            if let Some(nl) = self.rbuf.iter().position(|&b| b == b'\n') {
                let line = String::from_utf8_lossy(&self.rbuf[..nl]).into_owned();
                self.rbuf.drain(..=nl);
                return Some(line);
            }
            let remaining = deadline.checked_duration_since(Instant::now())?;
            if !crate::platform::wait_readable(&self.stdout, remaining) {
                return None;
            }
            let mut chunk = [0u8; 4096];
            let n = std::io::Read::read(&mut self.stdout, &mut chunk).unwrap_or(0);
            if n == 0 {
                return None;
            }
            self.rbuf.extend_from_slice(&chunk[..n]);
        }
    }

    fn write_line(&mut self, line: &str) -> bool {
        self.stdin
            .write_all(line.as_bytes())
            .and_then(|()| self.stdin.write_all(b"\n"))
            .and_then(|()| self.stdin.flush())
            .is_ok()
    }

    /// Writes one request and reads replies until the one matching `id`.
    fn round_trip(&mut self, req: &str, id: i64) -> Result<Json, String> {
        if !self.write_line(req) {
            return Err("failed to write to server".to_string());
        }
        // The deadline covers the whole exchange, not each line: a server
        // that streams notifications forever must still answer in time.
        let deadline = Instant::now() + Duration::from_secs(mcp_timeout_sec());
        loop {
            let Some(line) = self.read_line(deadline) else {
                return Err(self.failure_reason());
            };
            // Ignore unparsable/log lines on stdout.
            let Some(resp) = json_parse(&line) else {
                continue;
            };
            if let Some(result) = extract_reply(&resp, id)? {
                return Ok(result);
            }
        }
    }
}

/// If `resp` is the reply to request `id`, returns its `result`
/// (`Ok(Some(..))`) or propagates its `error` (`Err`). Notifications and
/// replies to other ids yield `Ok(None)` so the caller keeps reading.
fn extract_reply(resp: &Json, id: i64) -> Result<Option<Json>, String> {
    #[allow(clippy::cast_possible_truncation)]
    let matches_id = matches!(resp.get("id"), Some(Json::Num(n)) if *n as i64 == id);
    if !matches_id {
        return Ok(None); // a notification or a reply to an older call
    }
    if let Some(error) = resp.get("error") {
        return Err(error.str_or("message", "MCP error").to_string());
    }
    Ok(Some(resp.get("result").cloned().unwrap_or(Json::Null)))
}

impl HttpTransport {
    /// One Streamable HTTP exchange: POST the JSON-RPC message, then decode
    /// the reply as plain JSON or as a short SSE stream, whichever the server
    /// chose. `id` is `None` for notifications (expects 202 Accepted, ignores
    /// any body).
    fn round_trip(&mut self, body: &str, id: Option<i64>) -> Result<Json, String> {
        let mut req = self
            .agent
            .post(&self.url)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json, text/event-stream");
        for (k, v) in &self.headers {
            req = req.header(k.as_str(), v.as_str());
        }
        if let Some(sid) = &self.session_id {
            req = req.header("Mcp-Session-Id", sid.as_str());
        }
        let mut resp = req.send(body).map_err(|e| format!("http: {e}"))?;
        // The server may assign a session on `initialize`; echo it back on
        // every later request so it can correlate the session.
        if let Some(sid) = resp
            .headers()
            .get("mcp-session-id")
            .and_then(|v| v.to_str().ok())
        {
            self.session_id = Some(sid.to_string());
        }
        let Some(id) = id else {
            return Ok(Json::Null); // notification: 2xx is all we need
        };
        let content_type = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        if content_type.starts_with("text/event-stream") {
            // The reply arrives as SSE events; the matching JSON-RPC response
            // is one of them (the server may interleave notifications).
            let mut found: Option<Result<Json, String>> = None;
            let reader = resp.body_mut().as_reader();
            crate::remote::read_sse(reader, |data| {
                let Some(msg) = json_parse(data) else {
                    return true;
                };
                match extract_reply(&msg, id) {
                    Ok(None) => true,
                    Ok(Some(result)) => {
                        found = Some(Ok(result));
                        false
                    }
                    Err(e) => {
                        found = Some(Err(e));
                        false
                    }
                }
            })
            .map_err(|e| format!("http stream: {e}"))?;
            return found.unwrap_or_else(|| Err("no response in event stream".to_string()));
        }
        let text = resp
            .body_mut()
            .read_to_string()
            .map_err(|e| format!("http body: {e}"))?;
        let msg = json_parse(&text).ok_or("invalid JSON response")?;
        match extract_reply(&msg, id)? {
            Some(result) => Ok(result),
            None => Err("response id mismatch".to_string()),
        }
    }
}

// ============================================================================
// Config loading
// ============================================================================

/// Parses `.mcp.json`, distinguishing "no config" from "no servers".
///
/// Returns `None` when the file cannot be read or does not parse as JSON, and
/// `Some` (possibly empty) when it does. Pruning the advertisement cache
/// depends on that distinction: an unreadable config must never be mistaken
/// for a config in which every server was deleted. Server names containing
/// `__` are rejected up front: tool names are advertised as
/// `mcp__<server>__<tool>` and split at the first `__` on dispatch, so such a
/// name could never be routed back.
#[must_use]
pub fn config_load_checked(path: &Path) -> Option<Vec<McpServerConfig>> {
    config_load_reporting(path).map(|(configs, _)| configs)
}

/// Parses `.mcp.json`, reporting *why* each dropped entry was dropped.
///
/// Same parse and same acceptance rules as [`config_load_checked`], but
/// instead of only printing a rejection to stderr it also returns one
/// human-readable rejection string per dropped entry (server name plus the
/// real reason it was rejected), so a second caller can turn those into its
/// own warnings without re-parsing the file. `None` has the same meaning as
/// in `config_load_checked`: the file could not be read or did not parse as
/// JSON.
#[must_use]
pub fn config_load_reporting(path: &Path) -> Option<(Vec<McpServerConfig>, Vec<String>)> {
    let text = std::fs::read_to_string(path).ok()?;
    let Some(root) = json_parse(&text) else {
        eprintln!(
            "plank: {}: invalid JSON, ignoring MCP config",
            path.display()
        );
        return None;
    };
    let mut out = Vec::new();
    let mut rejected = Vec::new();
    let Some(Json::Obj(servers)) = root.get("mcpServers") else {
        return Some((out, rejected));
    };
    for (name, sv) in servers {
        let command = sv.str_or("command", "");
        let url = sv.str_or("url", "");
        if command.is_empty() && url.is_empty() {
            eprintln!("plank: MCP server \"{name}\" has no command or url, skipping");
            rejected.push(format!(
                "server '{name}' has no command or url and was rejected"
            ));
            continue;
        }
        if name.contains("__") {
            eprintln!("plank: MCP server name \"{name}\" must not contain \"__\", skipping");
            rejected.push(format!("server '{name}' contains '__' and was rejected"));
            continue;
        }
        let mut cfg = McpServerConfig {
            name: name.clone(),
            command: command.to_string(),
            args: Vec::new(),
            env: Vec::new(),
            url: url.to_string(),
            headers: Vec::new(),
            primary_tools: None,
        };
        if let Some(Json::Arr(args)) = sv.get("args") {
            for a in args {
                if let Json::Str(s) = a {
                    cfg.args.push(s.clone());
                }
            }
        }
        if let Some(Json::Obj(env)) = sv.get("env") {
            for (k, v) in env {
                if let Json::Str(s) = v {
                    cfg.env.push((k.clone(), s.clone()));
                }
            }
        }
        if let Some(Json::Obj(headers)) = sv.get("headers") {
            for (k, v) in headers {
                if let Json::Str(s) = v {
                    cfg.headers.push((k.clone(), s.clone()));
                }
            }
        }
        // Optional prompt-size control: tools named here get their full
        // schema in the system prompt; the rest only appear in a compact
        // directory and are described on demand via mcp_describe. An empty
        // list means every tool is directory-only.
        if let Some(Json::Arr(primary)) = sv.get("primaryTools") {
            cfg.primary_tools = Some(
                primary
                    .iter()
                    .filter_map(|p| match p {
                        Json::Str(s) => Some(s.clone()),
                        _ => None,
                    })
                    .collect(),
            );
        }
        out.push(cfg);
    }
    Some((out, rejected))
}

/// Parses `.mcp.json`, treating an absent or invalid file as "no servers".
#[must_use]
pub fn config_load(path: &Path) -> Vec<McpServerConfig> {
    config_load_checked(path).unwrap_or_default()
}

/// Global MCP config location: `.mcp.json` inside plank's home directory.
///
/// `~/.plank` is the same directory the model and kv-cache live in.
#[must_use]
pub fn global_config_path() -> Option<std::path::PathBuf> {
    let home = std::env::var_os("HOME")?;
    Some(crate::home::plank_home_in(&home).join(".mcp.json"))
}

/// Every server name declared in the global `~/.plank/.mcp.json`.
///
/// `None` when that file is missing or unreadable, which callers must treat as
/// "unknown" rather than "empty" — pruning is skipped in that case so a
/// transient read failure cannot delete valid advertisement records.
#[must_use]
pub fn global_config_names() -> Option<Vec<String>> {
    let path = global_config_path()?;
    Some(
        config_load_checked(&path)?
            .into_iter()
            .map(|c| c.name)
            .collect(),
    )
}

/// Merges the global and local MCP configs, local overriding by server name.
///
/// Hierarchical like Claude Code's user vs project scope: servers from
/// `~/.plank/.mcp.json` apply everywhere, and a same-named entry in the local
/// file (`./.mcp.json`, or the `--mcp-config` path when given) replaces the
/// global definition entirely. Servers only named locally are added.
#[must_use]
pub fn config_load_hierarchy(local_path: Option<&Path>) -> Vec<McpServerConfig> {
    let global = match global_config_path() {
        Some(path) => config_load(&path),
        None => Vec::new(),
    };
    hierarchy_from_global(global, local_path)
}

/// [`config_load_hierarchy`] with the global config supplied by the caller.
///
/// Exists so [`load_and_start`] can read `~/.plank/.mcp.json` exactly once and
/// derive the eligible-names set, the prune keep-list and the merged hierarchy
/// from that single read: re-reading risked an asymmetric failure where the
/// first read failed and a later one succeeded, silently stripping every global
/// server of its record refresh and its shadow.
fn hierarchy_from_global(
    global: Vec<McpServerConfig>,
    local_path: Option<&Path>,
) -> Vec<McpServerConfig> {
    let default = Path::new(".mcp.json");
    let local = config_load(local_path.unwrap_or(default));
    merge_configs(global, local)
}

/// Overlays plugin-contributed servers onto the global config, then the local
/// config onto that, so precedence runs global < plugins < local.
fn hierarchy_with_plugins(
    global: Vec<McpServerConfig>,
    plugin: Vec<McpServerConfig>,
    local: Vec<McpServerConfig>,
) -> Vec<McpServerConfig> {
    merge_configs(merge_configs(global, plugin), local)
}

/// Overlays `local` server configs onto `global`, matching by server name.
fn merge_configs(
    global: Vec<McpServerConfig>,
    local: Vec<McpServerConfig>,
) -> Vec<McpServerConfig> {
    let mut merged = global;
    for entry in local {
        match merged.iter_mut().find(|m| m.name == entry.name) {
            Some(slot) => *slot = entry,
            None => merged.push(entry),
        }
    }
    merged
}

/// Names of the servers defined in the **local** (project) MCP config only.
///
/// Scope decides which KV tier a server's tool definitions key (issue #60):
/// global servers belong to Tier 1 (already inside the system prompt
/// fingerprint, shared across every project), while project-local ones must key
/// Tier 2 instead — folding them into Tier 1 would fork the expensive
/// system-prompt tier per project and destroy the cross-project sharing that is
/// the whole point of it.
#[must_use]
pub fn local_server_names(local_path: Option<&Path>) -> Vec<String> {
    let default = Path::new(".mcp.json");
    config_load(local_path.unwrap_or(default))
        .into_iter()
        .map(|c| c.name)
        .collect()
}

/// Tool definitions of the locally-defined servers, as `(server, [(tool,
/// schema)])` ready for [`crate::kvtier::tool_defs_material`] to canonicalize
/// into Tier 2 key material. A locally-named server that failed to start
/// contributes nothing, which is correct: it also contributed no tool schemas
/// to the prompt.
#[must_use]
pub fn local_tool_defs(
    servers: &[McpServer],
    local_names: &[String],
) -> Vec<(String, Vec<(String, String)>)> {
    servers
        .iter()
        .filter(|s| local_names.iter().any(|n| n == &s.name))
        .map(|s| {
            let tools = s
                .tools
                .iter()
                .map(|t| (t.name.clone(), t.schema_json.clone()))
                .collect();
            (s.name.clone(), tools)
        })
        .collect()
}

/// Names of global servers eligible for an advertisement record: declared in
/// `~/.plank/.mcp.json` and not overridden by, or defined in, the local config.
///
/// A local entry shadowing a global name resolves to the local definition in
/// [`merge_configs`], so that server is local for this session and keys Tier 2
/// rather than Tier 1.
#[must_use]
pub fn global_eligible_names(local_path: Option<&Path>) -> Vec<String> {
    let local = local_server_names(local_path);
    global_config_names()
        .unwrap_or_default()
        .into_iter()
        .filter(|n| !local.iter().any(|l| l == n))
        .collect()
}

/// Loads the config hierarchy, spawns and handshakes each server.
///
/// Mirrors `agent_mcp_load_and_start`, with one addition: a global server that
/// cannot start is replaced by an offline shadow built from its cached
/// advertisement, so the system prompt — and hence the Tier 1 KV snapshot —
/// stays byte-identical across a flap. `path` overrides the local config
/// location; the global `~/.plank/.mcp.json` always applies underneath (see
/// [`config_load_hierarchy`]). `plugins` contributes servers that sit between
/// the global and local configs (see [`crate::plugins::mcp_servers`]).
///
/// Returns the started servers alongside the plugin-contribution warnings
/// [`crate::plugins::mcp_servers`] raised — a rejected or renamed plugin server
/// is invisible otherwise, so the caller is expected to surface them.
#[must_use]
pub fn load_and_start(
    path: Option<&Path>,
    plugins: &crate::plugins::PluginSet,
) -> (Vec<McpServer>, Vec<String>) {
    // Read once: the eligible-names set, the prune keep-list and the merged
    // hierarchy all derive from this single `Option`, so they cannot disagree
    // about whether the global config was readable.
    let global = global_config_path().and_then(|p| config_load_checked(&p));
    let global_names: Option<Vec<String>> = global
        .as_ref()
        .map(|cfgs| cfgs.iter().map(|c| c.name.clone()).collect());

    let local = local_server_names(path);
    let eligible: Vec<String> = global_names
        .clone()
        .unwrap_or_default()
        .into_iter()
        .filter(|n| !local.iter().any(|l| l == n))
        .collect();

    let root = crate::tools::mcp_advert::default_root();
    if let Some(root) = root.as_deref() {
        prune_records(root, global_names.as_deref());
    }
    let default = Path::new(".mcp.json");
    let local_configs = config_load(path.unwrap_or(default));
    let (plugin_servers, warnings) = crate::plugins::mcp_servers(plugins);
    let mut start = spawn_and_handshake;
    let servers = start_servers_with(
        hierarchy_with_plugins(global.unwrap_or_default(), plugin_servers, local_configs),
        &eligible,
        root.as_deref(),
        &mut start,
    );
    (servers, warnings)
}

/// Prunes advertisement records for servers no longer in the global config.
///
/// `keep` is `None` when that config is missing or unparsable, and then this
/// no-ops: "unknown" must never be mistaken for "every server was deleted", or
/// a transient read failure would delete valid records.
fn prune_records(root: &Path, keep: Option<&[String]>) {
    if let Some(keep) = keep {
        crate::tools::mcp_advert::prune(root, keep);
    }
}

/// Spawns a server and completes its handshake.
///
/// Shared by [`load_and_start`] and the tests' `start_servers` helper so both
/// exercise the same startup path: duplicating it would let a change here go
/// unnoticed by every test that starts a server.
fn spawn_and_handshake(cfg: &McpServerConfig) -> Result<McpServer, String> {
    let mut s = McpServer::spawn(cfg)?;
    s.handshake(cfg.primary_tools.as_deref())?;
    Ok(s)
}

/// Starts each configured server, substituting a cached advertisement for a
/// failed global one.
///
/// `start` is injected so tests can simulate handshake failures without a real
/// subprocess. A shadow is pushed at the failing config's own index, never
/// appended: `append_tool_schemas` iterates in order, so position is part of
/// the prompt bytes.
/// The stderr line for a server replaced by its cached advertisement.
///
/// A function rather than an inline `eprintln!` so a test can pin the rendered
/// text: it is the one place the user learns that the listed tools will refuse.
fn shadow_notice(name: &str, err: &str) -> String {
    format!(
        "plank: MCP server \"{name}\" unavailable: {err} — using cached tool \
         definitions; its tools will report the server as down if called"
    )
}

fn start_servers_with(
    configs: Vec<McpServerConfig>,
    global_eligible: &[String],
    advert_root: Option<&Path>,
    start: &mut dyn FnMut(&McpServerConfig) -> Result<McpServer, String>,
) -> Vec<McpServer> {
    let mut servers = Vec::new();
    for cfg in configs {
        let eligible = global_eligible.iter().any(|n| n == &cfg.name);
        match start(&cfg) {
            Ok(s) => {
                if eligible && let Some(root) = advert_root {
                    // Best-effort: a record that cannot be written just means
                    // no shadow is available on the next flap.
                    let _ = crate::tools::mcp_advert::save(root, &s.advert_record());
                }
                servers.push(s);
            }
            Err(err) => {
                let cached = if eligible {
                    advert_root.and_then(|root| crate::tools::mcp_advert::load(root, &cfg.name))
                } else {
                    None
                };
                match cached {
                    Some(rec) => {
                        // The user is told the consequence they can act on: the
                        // tools stay listed but will refuse. Why we do it — the
                        // prompt bytes, and hence the Tier 1 snapshot, stay put
                        // — is internal detail and goes to the error log.
                        eprintln!("{}", shadow_notice(&cfg.name, &err));
                        crate::errlog::log_error(
                            "mcp",
                            &format!(
                                "server \"{}\" failed to start ({err}); substituted its cached \
                                 advertisement so the system prompt is byte-identical and the \
                                 Tier 1 system-prompt KV cache stays valid",
                                cfg.name
                            ),
                        );
                        servers.push(McpServer::offline(&rec));
                    }
                    None => {
                        eprintln!("plank: MCP server \"{}\" unavailable: {err}", cfg.name);
                    }
                }
            }
        }
    }
    servers
}

// ============================================================================
// Prompt rendering
// ============================================================================

fn append_one_schema(out: &mut String, server_name: &str, t: &McpTool) {
    out.push_str("{\n  \"type\": \"function\",\n  \"function\": {\n    \"name\": \"mcp__");
    out.push_str(server_name);
    out.push_str("__");
    out.push_str(&t.name);
    out.push_str("\",\n    \"description\": ");
    json_escape(out, &t.description);
    out.push_str(",\n    \"parameters\": ");
    out.push_str(&t.schema_json);
    out.push_str("\n  }\n}\n\n");
}

/// Trims a description to its first line for the directory, capped at 120
/// characters, so a secondary tool costs roughly one prompt line.
fn append_short_description(out: &mut String, desc: &str) {
    let first_line = desc.split('\n').next().unwrap_or("");
    let max = 120;
    let cut: String = first_line.chars().take(max).collect();
    let truncated = cut.len() < desc.len();
    out.push_str(&cut);
    if truncated {
        out.push_str("...");
    }
}

/// One directory line per non-primary tool: `- mcp__server__tool: short desc`.
///
/// Shared by the text path's `### MCP Tool Directory` block and the provider
/// path's `mcp_call` description, so the two cannot drift into advertising
/// different tool sets. Empty when every tool is primary.
#[must_use]
pub fn directory_listing(servers: &[McpServer]) -> String {
    let mut out = String::new();
    for s in servers {
        for t in &s.tools {
            if t.primary {
                continue;
            }
            let _ = write!(out, "- mcp__{}__{}: ", s.name, t.name);
            append_short_description(&mut out, &t.description);
            out.push('\n');
        }
    }
    out
}

/// Renders MCP tools for the system prompt.
///
/// Primary tools get their full function-call JSON schema like the native
/// tools; secondary tools only get a one-line directory entry, and the model
/// fetches their schema on demand with `mcp_describe`.
pub fn append_tool_schemas(out: &mut String, servers: &[McpServer]) {
    for s in servers {
        for t in &s.tools {
            if t.primary {
                append_one_schema(out, &s.name, t);
            }
        }
    }

    let have_secondary = servers.iter().any(|s| s.tools.iter().any(|t| !t.primary));
    if !have_secondary {
        return;
    }

    out.push_str(
        "### MCP Tool Directory\n\n\
         These additional tools exist but their parameter schemas are not \
         loaded. Before the first use of one, call mcp_describe with its full \
         name to get the schema:\n\n\
         {\n\
         \x20 \"type\": \"function\",\n\
         \x20 \"function\": {\n\
         \x20   \"name\": \"mcp_describe\",\n\
         \x20   \"description\": \"Return the full parameter schema of directory MCP tools. Accepts one or more space-separated tool names.\",\n\
         \x20   \"parameters\": {\n\
         \x20     \"type\": \"object\",\n\
         \x20     \"properties\": {\n\
         \x20       \"tools\": {\"type\": \"string\"}\n\
         \x20     },\n\
         \x20     \"required\": [\"tools\"]\n\
         \x20   }\n\
         \x20 }\n\
         }\n\n\
         Directory:\n",
    );
    out.push_str(&directory_listing(servers));
    out.push('\n');
}

/// Appends the `# MCP Server Instructions` block: one `## <server>` section
/// per connected server that provided a non-empty `instructions` field in
/// its initialize response. Emits nothing when no server did.
/// Appends the `mcp_list_resources` / `mcp_read_resource` schemas, but only
/// when some server advertises resources.
///
/// Gating on presence keeps the tools out of every prompt when nothing
/// publishes resources, and keeps `build_tools_prompt(&[])` — the parity and
/// fixture path — byte-unchanged.
pub fn append_resource_tool_schemas(out: &mut String, servers: &[McpServer]) {
    // Deliberately NOT gated on `alive`: a server that flapped is represented
    // by an offline shadow carrying its cached resources, and dropping these
    // two schemas would move `fp1` — the exact Tier 1 miss the advertisement
    // cache exists to prevent. `build_tools_prompt(&[])` is still unaffected,
    // so the parity fixtures do not move.
    let any = servers.iter().any(|s| !s.resources().is_empty());
    if !any {
        return;
    }
    out.push_str(
        "\n{\n\
         \x20 \"type\": \"function\",\n\
         \x20 \"function\": {\n\
         \x20   \"name\": \"mcp_list_resources\",\n\
         \x20   \"description\": \"List resources published by connected MCP servers, as {server}:{uri}. Optional 'server' filters to one server.\",\n\
         \x20   \"parameters\": {\n\
         \x20     \"type\": \"object\",\n\
         \x20     \"properties\": {\n\
         \x20       \"server\": {\"type\": \"string\"}\n\
         \x20     }\n\
         \x20   }\n\
         \x20 }\n\
         }\n\
         {\n\
         \x20 \"type\": \"function\",\n\
         \x20 \"function\": {\n\
         \x20   \"name\": \"mcp_read_resource\",\n\
         \x20   \"description\": \"Read one MCP resource's contents. Both 'server' and 'uri' are required (as listed by mcp_list_resources). Text inlines; binary reports type and size.\",\n\
         \x20   \"parameters\": {\n\
         \x20     \"type\": \"object\",\n\
         \x20     \"properties\": {\n\
         \x20       \"server\": {\"type\": \"string\"},\n\
         \x20       \"uri\": {\"type\": \"string\"}\n\
         \x20     },\n\
         \x20     \"required\": [\"server\", \"uri\"]\n\
         \x20   }\n\
         \x20 }\n\
         }\n",
    );
}

pub fn append_server_instructions(out: &mut String, servers: &[McpServer]) {
    let mut wrote_header = false;
    for s in servers {
        if s.instructions.is_empty() {
            continue;
        }
        if !wrote_header {
            out.push_str("\n# MCP Server Instructions\n\n");
            wrote_header = true;
        }
        let _ = writeln!(out, "## {}\n{}\n", s.name, s.instructions);
    }
}

// ============================================================================
// Tool dispatch
// ============================================================================

/// Converts DSML call arguments into a JSON `arguments` object.
///
/// Per the tools-prompt contract, `string=true` args are raw text needing
/// JSON escaping and `string=false` args are already-valid JSON literals
/// (numbers, booleans, objects, arrays) that are emitted verbatim.
#[must_use]
pub fn args_to_json(call: &ToolCall) -> String {
    let mut out = String::from("{");
    for (i, arg) in call.args.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        json_escape(&mut out, &arg.name);
        out.push(':');
        if arg.is_string {
            json_escape(&mut out, &arg.value);
        } else if arg.value.is_empty() {
            out.push_str("null");
        } else {
            out.push_str(&arg.value);
        }
    }
    out.push('}');
    out
}

/// What one MCP tool call produced: the text the model sees, and the grids
/// it asked plank to open, which the model never sees.
#[derive(Debug, Default)]
pub struct McpOutput {
    /// The flattened tool result, in tool-result framing.
    pub text: String,
    /// `plank-frame://` resources removed from the result, in content order.
    pub stagings: Vec<GridStaging>,
    /// The call failed or the result carried `isError`; `text` then starts
    /// with `Tool error: `. Decided from the result, never from the text, so
    /// a successful reply that happens to read "Tool error: ..." stays one.
    pub is_error: bool,
}

impl McpOutput {
    /// A failed call: the text is the model-facing `Tool error: ` message.
    fn error(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            stagings: Vec::new(),
            is_error: true,
        }
    }
}

/// The note that replaces a `plank-frame://` resource plank cannot use.
const MALFORMED_FRAME_NOTE: &str = "grid not opened: malformed plank-frame resource\n";

/// Flattens a `tools/call` result's `content[]` into plain text, removing
/// `plank-frame://` resources and returning them as stagings.
///
/// An item is a staging when its `type` is `resource`, its `resource.uri`
/// starts with [`crate::grid::FRAME_SCHEME`] and its `resource.text` is a
/// string. The write-back target is read from the resource's `_meta`, else
/// from the result's. A staging whose URI does not parse or which names no
/// complete write-back is dropped and leaves a note in the text instead, so
/// the model can tell the user. Every other item is handled as before: its
/// top-level `text`, if any, is appended.
fn append_content_staged(out: &mut String, server: &str, result: &Json) -> Vec<GridStaging> {
    let mut stagings = Vec::new();
    let Some(Json::Arr(content)) = result.get("content") else {
        return stagings;
    };
    for item in content {
        if let Some((uri, csv, meta)) = frame_resource(item) {
            match staging_from(server, uri, csv, meta.or_else(|| result.get("_meta"))) {
                Some(staging) => stagings.push(staging),
                None => out.push_str(MALFORMED_FRAME_NOTE),
            }
            continue;
        }
        let Some(Json::Str(text)) = item.get("text") else {
            continue;
        };
        out.push_str(text);
        if !text.ends_with('\n') {
            out.push('\n');
        }
    }
    stagings
}

/// The URI, CSV text and `_meta` of a qualifying `plank-frame://` resource
/// item, or `None` for any other item.
fn frame_resource(item: &Json) -> Option<(&str, &str, Option<&Json>)> {
    if !matches!(item.get("type"), Some(Json::Str(t)) if t == "resource") {
        return None;
    }
    let resource = item.get("resource")?;
    let Some(Json::Str(uri)) = resource.get("uri") else {
        return None;
    };
    if !uri.starts_with(crate::grid::FRAME_SCHEME) {
        return None;
    }
    let Some(Json::Str(csv)) = resource.get("text") else {
        return None;
    };
    Some((uri, csv, resource.get("_meta")))
}

/// Builds a staging from a qualifying resource, `None` when its URI or its
/// write-back (`meta.writeBack.{tool,table,grid}`, all strings) is malformed.
fn staging_from(server: &str, uri: &str, csv: &str, meta: Option<&Json>) -> Option<GridStaging> {
    let (component, file) = crate::grid::parse_frame_uri(uri)?;
    let write_back = meta?.get("writeBack")?;
    let field = |key: &str| match write_back.get(key) {
        Some(Json::Str(v)) => Some(v.clone()),
        _ => None,
    };
    Some(GridStaging {
        server: server.to_string(),
        component: component.to_string(),
        file: file.to_string(),
        csv: csv.to_string(),
        write_back: WriteBack {
            tool: field("tool")?,
            table: field("table")?,
            grid: field("grid")?,
        },
    })
}

fn split_name(full_name: &str) -> Option<(&str, &str)> {
    let rest = full_name.strip_prefix("mcp__")?;
    let sep = rest.find("__")?;
    Some((&rest[..sep], &rest[sep + 2..]))
}

/// The error a call against a cached-advertisement server reports.
///
/// Phrased as a transient server problem, not a bad tool name: the model's
/// recovery differs — a dead server means report it or work around it, an
/// unknown tool means the name was wrong.
fn offline_error(server: &str) -> String {
    format!(
        "MCP server \"{server}\" is not running (it failed to start this session). \
         Its tools are unavailable."
    )
}

/// [`offline_error`] in tool-result framing.
///
/// Three dispatch entry points report a shadow this way (`mcp__*` calls,
/// `mcp_read_resource`, `mcp_list_resources`); sharing the framing keeps the
/// three from drifting apart.
fn offline_tool_error(server: &str) -> String {
    format!("Tool error: {}\n", offline_error(server))
}

/// Executes one `mcp__<server>__<tool>` call, mirroring `agent_tool_mcp_call`.
///
/// Any grid stagings in the result come back beside the text; the caller
/// keeps them for the frame side ([`crate::grid`]).
pub fn tool_mcp_call(servers: &mut [McpServer], call: &ToolCall) -> McpOutput {
    invoke_mcp_tool(servers, &call.name, &args_to_json(call))
}

/// `mcp_call`: invokes any MCP tool named in the arguments.
///
/// The provider (OpenAI-compatible) path advertises only *primary* tools as
/// native function specs, and a strict gateway — or llama.cpp's grammar-
/// constrained tool calling — will not let the model emit a function name that
/// was never declared. Without this escape hatch, narrowing the declared set
/// would make every directory tool unreachable rather than merely unschema'd.
/// The text path needs no equivalent: there the model writes DSML, which is
/// free text and can name any tool.
#[must_use]
pub fn tool_mcp_invoke(servers: &mut [McpServer], call: &ToolCall) -> McpOutput {
    let Some(name) = call.arg_value("name").filter(|n| !n.is_empty()) else {
        return McpOutput::error("Tool error: mcp_call requires name\n");
    };
    // Absent arguments is a legitimate no-parameter call, not an error.
    let args = call.arg_value("arguments").unwrap_or("").trim().to_string();
    let args = if args.is_empty() { "{}" } else { args.as_str() };
    // The payload must be a JSON object: forwarding a scalar or an array would
    // produce a `tools/call` the server rejects with a schema error that reads
    // as the tool's fault rather than the caller's.
    if !json_parse(args).is_some_and(|v| matches!(v, Json::Obj(_))) {
        return McpOutput::error("Tool error: mcp_call arguments must be a JSON object\n");
    }
    invoke_mcp_tool(servers, name, args)
}

/// The server named `name`, restarted first if it stopped answering.
///
/// `Ok(None)` when no server has that name. An offline shadow is returned
/// as is, so the caller can answer that it is down.
fn usable_server<'a>(
    servers: &'a mut [McpServer],
    name: &str,
) -> Result<Option<&'a mut McpServer>, String> {
    let Some(server) = servers.iter_mut().find(|s| s.name == name) else {
        return Ok(None);
    };
    if matches!(
        server.link,
        ServerLink::Stdio {
            conn: StdioConn::Dead { .. },
            ..
        }
    ) {
        server.revive()?;
    }
    Ok(Some(server))
}

/// Shared body of [`tool_mcp_call`] and [`tool_mcp_invoke`]: routes one
/// `mcp__<server>__<tool>` name plus an already-encoded JSON argument object.
fn invoke_mcp_tool(servers: &mut [McpServer], full_name: &str, arguments: &str) -> McpOutput {
    let Some((server_name, tool_name)) = split_name(full_name) else {
        return McpOutput::error(
            "Tool error: malformed mcp tool name, expected mcp__server__tool\n",
        );
    };
    invoke_on(
        servers,
        server_name,
        tool_name,
        arguments,
        Advertised::Required,
    )
}

/// Calls `tool` on the server named `server` for plank itself, not for the
/// model: the grid write-back once an editor closes on an edited grid,
/// still inside the tool call that staged it (`tools::grid_observation`).
///
/// The same request path as a model's `mcp__*` call (restart of a stopped
/// server, the offline check, the flattening) minus the advertised-tool
/// check: a server may hide its write-back tool from `tools/list` so the
/// model never sees it, and plank must still reach it. `Ok` is the result's
/// text; a tool error (`isError`) or a failure to call is `Err`, without the
/// `Tool error: ` prefix. A grid the reply stages is ignored: a write-back
/// is not a request to open another frame.
///
/// # Errors
/// The server is unknown or down, the request failed, or the tool reported
/// an error (which covers a tool the server does not have at all).
pub fn call_tool_direct(
    servers: &mut [McpServer],
    server: &str,
    tool: &str,
    args_json: &str,
) -> Result<String, String> {
    let McpOutput {
        text,
        stagings: _,
        is_error,
    } = invoke_on(servers, server, tool, args_json, Advertised::NotRequired);
    if is_error {
        let err = text.strip_prefix("Tool error: ").unwrap_or(&text);
        Err(err.trim_end().to_string())
    } else {
        Ok(text.trim_end().to_string())
    }
}

/// Whether [`invoke_on`] insists the tool is one the server lists.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Advertised {
    /// A model's call: an unlisted name is a hallucination, refused before
    /// anything reaches the server.
    Required,
    /// plank's own call: the tool may be deliberately hidden from the model.
    NotRequired,
}

/// Body of [`invoke_mcp_tool`] once the name is split, shared with
/// [`call_tool_direct`].
fn invoke_on(
    servers: &mut [McpServer],
    server_name: &str,
    tool_name: &str,
    arguments: &str,
    advertised: Advertised,
) -> McpOutput {
    // An offline shadow matches too: its tools are advertised in the prompt, so
    // a call must be answered with "the server is down" rather than the generic
    // unavailable message reserved for a name that is not configured at all.
    let server = match usable_server(servers, server_name) {
        Ok(Some(server)) => server,
        Ok(None) => return McpOutput::error("Tool error: mcp server not available\n"),
        Err(e) => return McpOutput::error(format!("Tool error: {e}\n")),
    };
    // Checked before the tool lookup: a shadow's tool list is only as fresh as
    // its last handshake, so "the server is down" is both the more accurate and
    // the more actionable fact.
    if server.is_offline() {
        return McpOutput::error(offline_tool_error(&server.name));
    }
    if advertised == Advertised::Required && server.find_tool(tool_name).is_none() {
        return McpOutput::error(format!(
            "Tool error: unknown mcp tool: mcp__{server_name}__{tool_name}\n"
        ));
    }

    let mut params = String::from("{\"name\":");
    json_escape(&mut params, tool_name);
    params.push_str(",\"arguments\":");
    params.push_str(arguments);
    params.push('}');

    let result = match server.request("tools/call", &params) {
        Ok(result) => result,
        Err(err) => return McpOutput::error(format!("Tool error: mcp call failed: {err}\n")),
    };

    let mut out = String::new();
    let is_error = matches!(result.get("isError"), Some(Json::Bool(true)));
    if is_error {
        out.push_str("Tool error: ");
    }
    let stagings = append_content_staged(&mut out, &server.name, &result);
    if out.is_empty() {
        out.push_str("(no output)\n");
    }
    McpOutput {
        text: out,
        stagings,
        is_error,
    }
}

/// `mcp_describe`: returns the full schema of directory (secondary) tools.
///
/// Mirrors `agent_tool_mcp_describe` so the model can invoke directory tools
/// without carrying every schema in the system prompt.
#[must_use]
pub fn tool_mcp_describe(servers: &[McpServer], call: &ToolCall) -> String {
    let Some(names) = call.arg_value("tools").filter(|n| !n.is_empty()) else {
        return "Tool error: mcp_describe requires tools\n".to_string();
    };

    let mut out = String::new();
    let mut found = 0usize;
    for name in names
        .split([' ', '\t', '\n', ','])
        .filter(|n| !n.is_empty())
    {
        let resolved = split_name(name).and_then(|(server_name, tool_name)| {
            servers
                .iter()
                .find(|s| s.name == server_name)
                .and_then(|s| s.find_tool(tool_name).map(|t| (s, t)))
        });
        match resolved {
            Some((s, t)) => {
                append_one_schema(&mut out, &s.name, t);
                found += 1;
            }
            None => {
                let _ = writeln!(out, "Tool error: unknown mcp tool: {name}");
            }
        }
    }
    if found == 0 && out.is_empty() {
        out.push_str("Tool error: mcp_describe found no tool names\n");
    }
    out
}

/// Size cap for one `mcp_read_resource` result, matching the file tools'
/// spirit of never flooding the context.
const RESOURCE_READ_CAP: usize = 64 * 1024;

/// `mcp_list_resources`: lists resources advertised by connected servers.
///
/// With no `server` argument, lists across every live server, tagging each
/// row with its server. Empty (a server advertising no resources) is a clear
/// message, not a tool error (issue #33).
#[must_use]
pub fn tool_mcp_list_resources(servers: &[McpServer], call: &ToolCall) -> String {
    let filter = call.arg_value("server").filter(|s| !s.is_empty());
    if let Some(name) = filter {
        let Some(server) = servers.iter().find(|s| s.name == name) else {
            return format!("Tool error: unknown mcp server: {name}\n");
        };
        // A shadow holds its last handshake's resource list, so reporting "no
        // resources" would be a lie; report the server as down instead.
        if server.is_offline() {
            return offline_tool_error(&server.name);
        }
    }
    let mut out = String::new();
    let mut count = 0usize;
    for server in servers.iter().filter(|s| s.alive()) {
        if filter.is_some_and(|f| f != server.name) {
            continue;
        }
        for r in server.resources() {
            count += 1;
            let _ = write!(out, "{}:{}", server.name, r.uri);
            if !r.name.is_empty() {
                let _ = write!(out, "  ({})", r.name);
            }
            if !r.mime.is_empty() {
                let _ = write!(out, "  [{}]", r.mime);
            }
            out.push('\n');
        }
    }
    if count == 0 {
        return match filter {
            Some(name) => format!("mcp_list_resources: {name} advertises no resources\n"),
            None => {
                "mcp_list_resources: no resources advertised by any connected server\n".to_string()
            }
        };
    }
    out
}

/// `mcp_read_resource`: reads one resource's contents by `server` and `uri`.
///
/// Text contents inline (capped); binary contents report MIME type and byte
/// size rather than dumping bytes into the context (issue #33).
#[must_use]
pub fn tool_mcp_read_resource(servers: &mut [McpServer], call: &ToolCall) -> String {
    let Some(server_name) = call.arg_value("server").filter(|s| !s.is_empty()) else {
        return "Tool error: mcp_read_resource requires server\n".to_string();
    };
    let Some(uri) = call.arg_value("uri").filter(|s| !s.is_empty()) else {
        return "Tool error: mcp_read_resource requires uri\n".to_string();
    };
    // Matches an offline shadow as well, so a cached resource URI reports the
    // server as down rather than the generic unavailable message that a wholly
    // unconfigured name earns.
    let server = match usable_server(servers, server_name) {
        Ok(Some(server)) => server,
        Ok(None) => return format!("Tool error: mcp server not available: {server_name}\n"),
        Err(e) => return format!("Tool error: {e}\n"),
    };
    if server.is_offline() {
        return offline_tool_error(&server.name);
    }

    let mut params = String::from("{\"uri\":");
    json_escape(&mut params, uri);
    params.push('}');
    let result = match server.request("resources/read", &params) {
        Ok(r) => r,
        Err(err) => return format!("Tool error: mcp_read_resource failed: {err}\n"),
    };
    let Some(Json::Arr(contents)) = result.get("contents") else {
        return format!("Tool error: no such resource: {server_name}:{uri}\n");
    };
    if contents.is_empty() {
        return format!("Tool error: no such resource: {server_name}:{uri}\n");
    }
    let mut out = String::new();
    for item in contents {
        if let Some(Json::Str(text)) = item.get("text") {
            out.push_str(text);
            if !text.ends_with('\n') {
                out.push('\n');
            }
        } else if let Some(Json::Str(blob)) = item.get("blob") {
            let mime = item.str_or("mimeType", "application/octet-stream");
            // base64 decodes to 3 bytes per 4 chars, minus padding.
            let approx = blob.trim_end_matches('=').len() * 3 / 4;
            let _ = writeln!(
                out,
                "[binary resource: {mime}, ~{approx} bytes, not inlined]"
            );
        }
    }
    if out.is_empty() {
        return format!("Tool error: resource had no readable contents: {server_name}:{uri}\n");
    }
    if out.len() > RESOURCE_READ_CAP {
        let mut end = RESOURCE_READ_CAP;
        while !out.is_char_boundary(end) {
            end -= 1;
        }
        out.truncate(end);
        out.push_str("\n... resource truncated at 64 KiB ...\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::call::ToolArg;

    #[test]
    fn json_parse_refuses_pathological_nesting_without_overflowing() {
        // 10_000 nested arrays: must come back `None` from the depth guard, not
        // blow the stack. Run on a thread with the default test-thread stack
        // (2 MiB) so the check is independent of how the harness is invoked.
        let deep = "[".repeat(10_000);
        let handle = std::thread::Builder::new()
            .stack_size(2 * 1024 * 1024)
            .spawn(move || json_parse(&deep).is_none())
            .unwrap();
        assert!(handle.join().expect("parser thread must not crash"));
        // Objects hit the same guard.
        let deep_obj = "{\"a\":".repeat(10_000);
        assert!(json_parse(&deep_obj).is_none());
        // Nesting under the limit still parses, and the depth is released on
        // the way back out so siblings do not accumulate it.
        let ok = format!("{}{}", "[".repeat(200), "]".repeat(200));
        assert!(json_parse(&ok).is_some());
        let siblings = format!("[{}]", vec!["[[]]"; 300].join(","));
        assert!(json_parse(&siblings).is_some());
    }

    fn write_temp_config(contents: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "plank_mcp_test_{}_{}.json",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, contents).expect("write test config");
        path
    }

    /// The pre-shadow `start_servers` behaviour: spawn + handshake, drop
    /// failures, consult no advertisement store. Kept as a test helper so the
    /// existing startup tests stay unchanged.
    fn start_servers(configs: Vec<McpServerConfig>) -> Vec<McpServer> {
        let mut start = spawn_and_handshake;
        start_servers_with(configs, &[], None, &mut start)
    }

    /// A minimal stdio MCP server in `sh`. It answers the handshake and one
    /// tool, `ping`. The first `tools/call` of the first run hangs; every run
    /// after `marker` exists answers at once. With `die_after_first` a run
    /// that finds the marker exits immediately instead, so a restart fails.
    fn flaky_server(
        name: &str,
        marker: &std::path::Path,
        die_after_first: bool,
    ) -> McpServerConfig {
        let script = r#"
marker="$1"; die="$2"
if [ -e "$marker" ] && [ "$die" = 1 ]; then exit 1; fi
first=0; [ -e "$marker" ] || first=1
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*) printf '{"jsonrpc":"2.0","id":%s,"result":{"capabilities":{}}}\n' "$id" ;;
    *'"method":"tools/list"'*) printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"ping"}]}}\n' "$id" ;;
    *'"method":"tools/call"'*)
      if [ "$first" = 1 ]; then : > "$marker"; sleep 30; fi
      printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"pong"}]}}\n' "$id" ;;
  esac
done
"#;
        McpServerConfig {
            name: name.to_string(),
            command: "/bin/sh".to_string(),
            args: vec![
                "-c".to_string(),
                script.to_string(),
                "sh".to_string(),
                marker.to_string_lossy().into_owned(),
                if die_after_first { "1" } else { "0" }.to_string(),
            ],
            env: Vec::new(),
            url: String::new(),
            headers: Vec::new(),
            primary_tools: None,
        }
    }

    fn one_second_mcp_timeout() -> crate::settings::TestSettingsGuard {
        let mut s = crate::settings::Settings::default();
        s.mcp.timeout_secs = 1;
        crate::settings::install_for_test(s)
    }

    #[test]
    fn a_server_that_timed_out_is_restarted_on_the_next_call() {
        let _timeout = one_second_mcp_timeout();
        let marker = advert_temp_root("flaky-restart").join("hung-once");
        let mut servers = start_servers(vec![flaky_server("flaky", &marker, false)]);
        assert_eq!(servers.len(), 1, "the handshake succeeds");
        let first = invoke_mcp_tool(&mut servers, "mcp__flaky__ping", "{}").text;
        assert!(first.contains("no response within 1s"), "{first}");
        let second = invoke_mcp_tool(&mut servers, "mcp__flaky__ping", "{}").text;
        assert_eq!(
            second, "pong\n",
            "the next call restarts the server and succeeds"
        );
    }

    #[test]
    fn a_failed_restart_names_the_server_and_both_reasons() {
        let _timeout = one_second_mcp_timeout();
        let marker = advert_temp_root("flaky-dies").join("hung-once");
        let mut servers = start_servers(vec![flaky_server("flaky", &marker, true)]);
        let _ = invoke_mcp_tool(&mut servers, "mcp__flaky__ping", "{}");
        let second = invoke_mcp_tool(&mut servers, "mcp__flaky__ping", "{}").text;
        assert!(second.contains("flaky"), "{second}");
        assert!(second.contains("no response within 1s"), "{second}");
        assert!(second.contains("restarting it failed"), "{second}");
        assert!(!second.contains("not available"), "{second}");
    }

    fn cfg_named(name: &str) -> McpServerConfig {
        McpServerConfig {
            name: name.to_string(),
            command: "cat".to_string(),
            args: Vec::new(),
            env: Vec::new(),
            url: String::new(),
            headers: Vec::new(),
            primary_tools: None,
        }
    }

    fn advert_temp_root(tag: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "plank_advert_start_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).expect("create root");
        root
    }

    /// A named server, one primary tool, for ordering assertions.
    fn one_tool_server(name: &str) -> McpServer {
        let mut s = McpServer::spawn(&cfg_named(name)).expect("spawn cat");
        s.tools = vec![McpTool {
            name: "t".to_string(),
            description: "Tool.".to_string(),
            schema_json: "{\"type\":\"object\",\"properties\":{}}".to_string(),
            primary: true,
        }];
        s
    }

    // Position is part of the prompt bytes: `append_tool_schemas` iterates
    // `servers` in order, so a shadow appended at the end instead of
    // substituted in place produces a reordered prompt that hits no cache
    // while looking like it worked.
    #[test]
    fn a_shadow_takes_the_failed_servers_place_in_order() {
        let root = advert_temp_root("order");
        for name in ["a", "b", "c"] {
            assert!(crate::tools::mcp_advert::save(
                &root,
                &one_tool_server(name).advert_record()
            ));
        }
        let names = ["a".to_string(), "b".to_string(), "c".to_string()];
        let configs: Vec<McpServerConfig> = names.iter().map(|n| cfg_named(n)).collect();

        let mut all_live = |c: &McpServerConfig| Ok(one_tool_server(&c.name));
        let live = start_servers_with(configs.clone(), &names, Some(&root), &mut all_live);
        let mut live_prompt = String::new();
        append_tool_schemas(&mut live_prompt, &live);

        // "b" fails; its cached advertisement must appear where "b" was.
        let mut b_fails = |c: &McpServerConfig| {
            if c.name == "b" {
                Err("boom".to_string())
            } else {
                Ok(one_tool_server(&c.name))
            }
        };
        let flapped = start_servers_with(configs, &names, Some(&root), &mut b_fails);
        assert_eq!(
            flapped.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(),
            ["a", "b", "c"]
        );
        assert!(flapped[1].is_offline());
        let mut flapped_prompt = String::new();
        append_tool_schemas(&mut flapped_prompt, &flapped);
        assert_eq!(flapped_prompt, live_prompt);
        std::fs::remove_dir_all(root).ok();
    }

    // The composition test. `an_offline_shadow_renders_byte_identically_to_the
    // _live_server` covers a hand-built shadow's rendering, and
    // `a_shadow_takes_the_failed_servers_place_in_order` covers ordering out of
    // the real startup path — each a fragment. This one drives the whole path
    // end to end through the real advertisement store: a first all-live launch
    // saves the records, a second launch fails the middle server, and the
    // claim the feature actually makes — the *system prompt's* fingerprint does
    // not move — is asserted, along with the provider registry's size, which is
    // what catches the structured table drifting from the prompt text.
    #[test]
    fn a_flapped_global_server_leaves_the_system_prompt_fingerprint_unmoved() {
        let root = advert_temp_root("fp1");
        let names = ["a".to_string(), "b".to_string(), "c".to_string()];
        let configs: Vec<McpServerConfig> = names.iter().map(|n| cfg_named(n)).collect();

        let mut all_live = |c: &McpServerConfig| Ok(one_tool_server(&c.name));
        let live = start_servers_with(configs.clone(), &names, Some(&root), &mut all_live);

        // The middle server fails, so this run must load the record the first
        // run saved to fill the gap.
        let mut b_fails = |c: &McpServerConfig| {
            if c.name == "b" {
                Err("boom".to_string())
            } else {
                Ok(one_tool_server(&c.name))
            }
        };
        let flapped = start_servers_with(configs, &names, Some(&root), &mut b_fails);
        assert!(flapped[1].is_offline(), "the middle slot holds a shadow");

        let live_prompt = crate::sysprompt::build_tools_prompt(&live, false);
        let flapped_prompt = crate::sysprompt::build_tools_prompt(&flapped, false);
        assert_eq!(flapped_prompt, live_prompt);
        assert_eq!(
            crate::kvtier::system_fingerprint(
                "m",
                &flapped_prompt,
                crate::engine::ThinkMode::default(),
                0,
                "",
            ),
            crate::kvtier::system_fingerprint(
                "m",
                &live_prompt,
                crate::engine::ThinkMode::default(),
                0,
                "",
            ),
            "fp1 must not move across a flap"
        );
        assert_eq!(
            crate::sysprompt::provider_tool_registry(&flapped).len(),
            crate::sysprompt::provider_tool_registry(&live).len(),
            "the structured registry must advertise exactly what the prompt does"
        );
        std::fs::remove_dir_all(root).ok();
    }

    // The user-facing line must disclose the consequence (the tools stay listed
    // but refuse), not the prompt-cache rationale, which belongs in the error
    // log. Pinned because a `\`-continued literal silently eats the following
    // line's indentation.
    #[test]
    fn the_shadow_notice_discloses_the_consequence_not_the_cache() {
        let msg = shadow_notice("foo", "spawn failed");
        assert_eq!(
            msg,
            "plank: MCP server \"foo\" unavailable: spawn failed — using cached tool definitions; its tools will report the server as down if called"
        );
        assert!(!msg.contains("  "), "no doubled spaces: {msg:?}");
    }

    // `None` means the global config could not be read, which must never be
    // mistaken for "every server was deleted".
    #[test]
    fn pruning_records_is_skipped_when_the_global_config_is_unreadable() {
        let root = advert_temp_root("prune");
        assert!(crate::tools::mcp_advert::save(
            &root,
            &one_tool_server("keep").advert_record()
        ));

        prune_records(&root, None);
        assert!(
            crate::tools::mcp_advert::load(&root, "keep").is_some(),
            "an unreadable global config must prune nothing"
        );

        prune_records(&root, Some(&[]));
        assert!(
            crate::tools::mcp_advert::load(&root, "keep").is_none(),
            "an empty but readable config really does mean every server is gone"
        );
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn a_successful_handshake_refreshes_the_record_for_global_servers_only() {
        let root = advert_temp_root("refresh");
        let mut ok = |c: &McpServerConfig| Ok(one_tool_server(&c.name));
        start_servers_with(
            vec![cfg_named("glob"), cfg_named("loc")],
            &["glob".to_string()],
            Some(&root),
            &mut ok,
        );
        assert!(
            crate::tools::mcp_advert::load(&root, "glob").is_some(),
            "a global server records its advertisement"
        );
        assert!(
            crate::tools::mcp_advert::load(&root, "loc").is_none(),
            "a local server must never get a record"
        );
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn a_failure_without_a_usable_record_is_dropped_as_before() {
        let root = advert_temp_root("norecord");
        let mut fails = |_: &McpServerConfig| Err("boom".to_string());

        // Global-eligible but never recorded: nothing to stand in with.
        let out = start_servers_with(
            vec![cfg_named("glob")],
            &["glob".to_string()],
            Some(&root),
            &mut fails,
        );
        assert!(out.is_empty());

        // Recorded, but the server is not global-eligible (it is local, or is a
        // local entry shadowing a global name): the record is not consulted.
        assert!(crate::tools::mcp_advert::save(
            &root,
            &one_tool_server("loc").advert_record()
        ));
        let out = start_servers_with(vec![cfg_named("loc")], &[], Some(&root), &mut fails);
        assert!(out.is_empty(), "local servers get no shadow");
        std::fs::remove_dir_all(root).ok();
    }

    // A local entry shadowing a global name resolves to the local definition in
    // `merge_configs`, so that server is local for the session and must not be
    // global-eligible.
    #[test]
    fn a_locally_shadowed_global_name_is_not_global_eligible() {
        let local = write_temp_config(
            "{\"mcpServers\":{\"shared\":{\"command\":\"local-cmd\"},\
             \"only_local\":{\"command\":\"l\"}}}",
        );
        let eligible = global_eligible_names(Some(&local));
        assert!(!eligible.iter().any(|n| n == "shared"));
        assert!(!eligible.iter().any(|n| n == "only_local"));
        std::fs::remove_file(local).ok();
    }

    /// Builds an in-memory two-tool server (one primary, one directory-only)
    /// for prompt-rendering and `mcp_describe` tests; the subprocess is inert.
    fn make_split_server() -> McpServer {
        let cfg = McpServerConfig {
            name: "demo".to_string(),
            command: "cat".to_string(),
            args: Vec::new(),
            env: Vec::new(),
            url: String::new(),
            headers: Vec::new(),
            primary_tools: None,
        };
        let mut s = McpServer::spawn(&cfg).expect("spawn cat");
        s.tools = vec![
            McpTool {
                name: "alpha".to_string(),
                description: "Primary tool.".to_string(),
                schema_json: "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}}}"
                    .to_string(),
                primary: true,
            },
            McpTool {
                name: "omega".to_string(),
                description: "Secondary tool.\nSecond line not shown.".to_string(),
                schema_json: "{\"type\":\"object\",\"properties\":{\"o\":{\"type\":\"number\"}}}"
                    .to_string(),
                primary: false,
            },
        ];
        s
    }

    #[test]
    fn json_round_trip() {
        let text = "{\"name\":\"echo\",\"description\":\"say hi\",\"n\":3,\"ok\":true,\
                    \"tags\":[\"a\",\"b\"],\"nested\":{\"x\":1}}";
        let v = json_parse(text).expect("parse");
        assert_eq!(v.str_or("name", ""), "echo");
        assert_eq!(v.get("n"), Some(&Json::Num(3.0)));
        assert_eq!(v.get("ok"), Some(&Json::Bool(true)));
        let Some(Json::Arr(tags)) = v.get("tags") else {
            panic!("tags not an array")
        };
        assert_eq!(tags[1], Json::Str("b".to_string()));
        let x = v.get("nested").and_then(|n| n.get("x"));
        assert_eq!(x, Some(&Json::Num(1.0)));
    }

    #[test]
    fn json_escape_round_trips_through_writer() {
        let mut out = String::new();
        json_escape(&mut out, "line\n\"quoted\"\ttab");
        let v = json_parse(&out).expect("parse");
        assert_eq!(v, Json::Str("line\n\"quoted\"\ttab".to_string()));
    }

    #[test]
    fn json_write_re_emits_schema() {
        let schema = "{\"type\":\"object\",\"properties\":{\"q\":{\"type\":\"string\"}}}";
        let v = json_parse(schema).expect("parse");
        let mut out = String::new();
        json_write(&mut out, &v);
        let v2 = json_parse(&out).expect("reparse");
        let q = v2.get("properties").and_then(|p| p.get("q"));
        assert_eq!(q.map(|q| q.str_or("type", "")), Some("string"));
    }

    #[test]
    fn args_to_json_mixes_string_and_raw() {
        let call = ToolCall {
            name: "mcp__demo__x".to_string(),
            args: vec![
                ToolArg {
                    name: "query".to_string(),
                    value: "hello \"world\"".to_string(),
                    is_string: true,
                },
                ToolArg {
                    name: "limit".to_string(),
                    value: "5".to_string(),
                    is_string: false,
                },
            ],
        };
        let json = args_to_json(&call);
        let v = json_parse(&json).expect("parse");
        assert_eq!(v.str_or("query", ""), "hello \"world\"");
        assert_eq!(v.get("limit"), Some(&Json::Num(5.0)));
    }

    #[test]
    fn config_load_parses_servers() {
        let path = write_temp_config(
            "{\"mcpServers\":{\"demo\":{\"command\":\"echo\",\"args\":[\"hi\"],\
             \"env\":{\"FOO\":\"bar\"}}}}",
        );
        let list = config_load(&path);
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name, "demo");
        assert_eq!(list[0].command, "echo");
        assert_eq!(list[0].args, vec!["hi".to_string()]);
        assert_eq!(list[0].env, vec![("FOO".to_string(), "bar".to_string())]);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn config_load_checked_separates_absent_from_empty() {
        // Absent file: None, so callers can tell "no config" from "no servers".
        assert!(config_load_checked(Path::new("/tmp/plank_mcp_absent_xyz.json")).is_none());

        // Invalid JSON: also None — a transient truncated write must not read
        // as "the user deleted every server".
        let bad = write_temp_config("{not json");
        assert!(config_load_checked(&bad).is_none());
        std::fs::remove_file(bad).ok();

        // Present and valid but with no servers: Some(empty).
        let empty = write_temp_config("{\"mcpServers\":{}}");
        assert_eq!(config_load_checked(&empty).map(|v| v.len()), Some(0));
        std::fs::remove_file(empty).ok();

        // Present with servers: Some, and config_load still agrees with it.
        let full = write_temp_config("{\"mcpServers\":{\"demo\":{\"command\":\"cat\"}}}");
        let checked = config_load_checked(&full).expect("some");
        assert_eq!(checked.len(), 1);
        assert_eq!(checked[0].name, "demo");
        assert_eq!(config_load(&full).len(), 1);
        std::fs::remove_file(full).ok();
    }

    #[test]
    fn config_load_missing_file_is_not_an_error() {
        let list = config_load(Path::new("/tmp/plank_mcp_test_does_not_exist.json"));
        assert!(list.is_empty());
    }

    #[test]
    fn config_load_rejects_double_underscore_names() {
        let path = write_temp_config("{\"mcpServers\":{\"bad__name\":{\"command\":\"echo\"}}}");
        assert!(config_load(&path).is_empty());
        std::fs::remove_file(path).ok();
    }

    // Tier 2 key material: only *locally* defined servers may key the
    // project tier; a global server must stay in Tier 1 so the expensive
    // system-prompt tier keeps being shared across projects (issues #60, #64).
    #[test]
    fn local_tool_defs_cover_only_locally_defined_servers() {
        let local = write_temp_config("{\"mcpServers\":{\"demo\":{\"command\":\"cat\"}}}");
        let names = local_server_names(Some(&local));
        assert_eq!(names, vec!["demo".to_string()]);

        let servers = vec![make_split_server()];
        let defs = local_tool_defs(&servers, &names);
        assert_eq!(defs.len(), 1);
        assert_eq!(defs[0].0, "demo");
        let tools: Vec<&str> = defs[0].1.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(tools, ["alpha", "omega"]);
        // Schemas are part of the material, so a schema change invalidates.
        assert!(defs[0].1[0].1.contains("\"a\""));

        // The same server known only globally contributes nothing to Tier 2.
        assert_eq!(
            local_tool_defs(&servers, &[]),
            [] as [(
                std::string::String,
                std::vec::Vec<(std::string::String, std::string::String)>
            ); 0]
        );
        let material = crate::kvtier::tool_defs_material(&defs);
        assert!(material.starts_with("demo/alpha\u{1}"), "{material:?}");
        std::fs::remove_file(local).ok();
    }

    #[test]
    fn hierarchy_local_overrides_global_by_server_name() {
        let global = write_temp_config(
            "{\"mcpServers\":{\"shared\":{\"command\":\"global-cmd\"},\
             \"only_global\":{\"command\":\"g\"}}}",
        );
        let local = write_temp_config(
            "{\"mcpServers\":{\"shared\":{\"command\":\"local-cmd\"},\
             \"only_local\":{\"command\":\"l\"}}}",
        );
        let merged = merge_configs(config_load(&global), config_load(&local));
        let by_name = |n: &str| {
            merged
                .iter()
                .find(|c| c.name == n)
                .map(|c| c.command.clone())
        };
        assert_eq!(by_name("shared").as_deref(), Some("local-cmd"));
        assert_eq!(by_name("only_global").as_deref(), Some("g"));
        assert_eq!(by_name("only_local").as_deref(), Some("l"));
        std::fs::remove_file(global).ok();
        std::fs::remove_file(local).ok();
    }

    #[test]
    fn config_load_parses_primary_tools() {
        let path = write_temp_config(
            "{\"mcpServers\":{\"demo\":{\"command\":\"echo\",\
             \"primaryTools\":[\"alpha\",\"beta\"]}}}",
        );
        let list = config_load(&path);
        assert_eq!(
            list[0].primary_tools,
            Some(vec!["alpha".to_string(), "beta".to_string()])
        );
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn config_load_parses_http_servers() {
        let path = write_temp_config(
            "{\"mcpServers\":{\"web\":{\"type\":\"http\",\"url\":\"http://127.0.0.1:9/mcp\",\
             \"headers\":{\"Authorization\":\"Bearer tok\"}},\
             \"empty\":{}}}",
        );
        let list = config_load(&path);
        std::fs::remove_file(&path).ok();
        // The entry with neither command nor url is skipped.
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name, "web");
        assert_eq!(list[0].url, "http://127.0.0.1:9/mcp");
        assert_eq!(list[0].command, "");
        assert_eq!(
            list[0].headers,
            vec![("Authorization".to_string(), "Bearer tok".to_string())]
        );
    }

    /// A minimal single-threaded Streamable HTTP MCP server on a loopback
    /// port: answers initialize (assigning a session id) and tools/list as
    /// plain JSON, notifications with 202, and tools/call as an SSE stream
    /// with a leading notification event before the reply — exercising both
    /// response encodings and the session echo.
    fn spawn_scripted_http_server() -> (String, std::thread::JoinHandle<Vec<String>>) {
        use std::io::{BufRead, BufReader, Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let url = format!("http://{}/mcp", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            let mut seen_sessions = Vec::new();
            // initialize, notifications/initialized, tools/list, tools/call.
            for _ in 0..4 {
                let (stream, _) = listener.accept().expect("accept");
                let mut reader = BufReader::new(stream);
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let mut content_len = 0usize;
                let mut session = String::new();
                loop {
                    let mut h = String::new();
                    reader.read_line(&mut h).unwrap();
                    let h = h.trim_end().to_string();
                    if h.is_empty() {
                        break;
                    }
                    let lower = h.to_ascii_lowercase();
                    if let Some(v) = lower.strip_prefix("content-length:") {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
                    if let Some(v) = lower.strip_prefix("mcp-session-id:") {
                        session = v.trim().to_string();
                    }
                }
                seen_sessions.push(session);
                let mut body = vec![0u8; content_len];
                reader.read_exact(&mut body).unwrap();
                let body = String::from_utf8_lossy(&body).into_owned();
                let id = body
                    .split("\"id\":")
                    .nth(1)
                    .and_then(|s| s.split([',', '}']).next())
                    .unwrap_or("0")
                    .trim()
                    .to_string();
                let mut stream = reader.into_inner();
                let respond = |stream: &mut std::net::TcpStream,
                               ct: &str,
                               extra: &str,
                               body: &str| {
                    let msg = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: {ct}\r\n{extra}content-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    stream.write_all(msg.as_bytes()).unwrap();
                };
                if body.contains("\"initialize\"") {
                    respond(
                        &mut stream,
                        "application/json",
                        "mcp-session-id: sess-42\r\n",
                        &format!(
                            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"protocolVersion\":\"2024-11-05\",\"instructions\":\"Be brief.\"}}}}"
                        ),
                    );
                } else if body.contains("\"notifications/initialized\"") {
                    stream
                        .write_all(b"HTTP/1.1 202 Accepted\r\ncontent-length: 0\r\nconnection: close\r\n\r\n")
                        .unwrap();
                } else if body.contains("\"tools/list\"") {
                    respond(
                        &mut stream,
                        "application/json",
                        "",
                        &format!(
                            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"tools\":[{{\"name\":\"echo\",\"description\":\"Echo.\",\"inputSchema\":{{\"type\":\"object\"}}}}]}}}}"
                        ),
                    );
                } else {
                    // tools/call: SSE with an interleaved notification first.
                    let sse = format!(
                        "data: {{\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\",\"params\":{{}}}}\n\n\
                         data: {{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"echoed: hi\"}}]}}}}\n\n"
                    );
                    respond(&mut stream, "text/event-stream", "", &sse);
                }
            }
            seen_sessions
        });
        (url, handle)
    }

    #[test]
    fn end_to_end_against_scripted_http_server() {
        let (url, handle) = spawn_scripted_http_server();
        let cfg = McpServerConfig {
            name: "web".to_string(),
            command: String::new(),
            args: Vec::new(),
            env: Vec::new(),
            url,
            headers: Vec::new(),
            primary_tools: None,
        };
        let mut servers = start_servers(vec![cfg]);
        assert_eq!(servers.len(), 1, "http server should handshake");
        assert_eq!(servers[0].tools.len(), 1);
        assert_eq!(servers[0].tools[0].name, "echo");
        assert_eq!(servers[0].instructions, "Be brief.");

        let call = ToolCall {
            name: "mcp__web__echo".to_string(),
            args: vec![ToolArg {
                name: "text".to_string(),
                value: "hi".to_string(),
                is_string: true,
            }],
        };
        let out = tool_mcp_call(&mut servers, &call).text;
        assert_eq!(out, "echoed: hi\n");

        let sessions = handle.join().expect("server thread");
        // No session before initialize assigns one; echoed on every request after.
        assert_eq!(sessions[0], "");
        assert!(
            sessions[1..].iter().all(|s| s == "sess-42"),
            "session id must be echoed: {sessions:?}"
        );
    }

    #[test]
    fn json_string_larger_than_128kb_survives_round_trip() {
        let n = 200 * 1024;
        let big = "a".repeat(n);
        let mut escaped = String::new();
        json_escape(&mut escaped, &big);
        let v = json_parse(&escaped).expect("parse");
        assert_eq!(v, Json::Str(big));
    }

    #[test]
    fn tool_schemas_split_primary_and_directory() {
        let s = make_split_server();
        let mut out = String::new();
        append_tool_schemas(&mut out, std::slice::from_ref(&s));

        assert!(out.contains("\"name\": \"mcp__demo__alpha\""));
        assert!(out.contains("MCP Tool Directory"));
        assert!(out.contains("\"name\": \"mcp_describe\""));
        assert!(out.contains("- mcp__demo__omega: Secondary tool...."));
        // The secondary tool's schema and description tail stay out.
        assert!(!out.contains("\"name\": \"mcp__demo__omega\""));
        assert!(!out.contains("Second line"));
    }

    #[test]
    fn describe_returns_directory_tool_schema() {
        let s = make_split_server();
        let servers = [s];
        let call = ToolCall {
            name: "mcp_describe".to_string(),
            args: vec![ToolArg {
                name: "tools".to_string(),
                value: "mcp__demo__omega mcp__demo__nope".to_string(),
                is_string: true,
            }],
        };
        let out = tool_mcp_describe(&servers, &call);
        assert!(out.contains("\"name\": \"mcp__demo__omega\""));
        assert!(out.contains("\"o\":{\"type\":\"number\"}"));
        assert!(out.contains("unknown mcp tool: mcp__demo__nope"));
    }

    #[test]
    fn calling_a_shadow_reports_the_server_as_not_running() {
        let live = make_split_server();
        let mut servers = vec![McpServer::offline(&live.advert_record())];
        let call = ToolCall {
            name: "mcp__demo__alpha".to_string(),
            args: Vec::new(),
        };
        let out = tool_mcp_call(&mut servers, &call).text;
        assert!(out.contains("is not running"), "{out}");
        assert!(out.contains("demo"), "must name the server: {out}");
        assert!(
            !out.contains("unknown mcp tool"),
            "must not read as a hallucinated tool name: {out}"
        );

        // An unlisted tool on an offline server also reports the server: the
        // server being down is the more useful fact, and its tool list is only
        // as fresh as the last handshake.
        let bogus = ToolCall {
            name: "mcp__demo__nope".to_string(),
            args: Vec::new(),
        };
        assert!(
            tool_mcp_call(&mut servers, &bogus)
                .text
                .contains("is not running")
        );

        // A server that is not present at all keeps the old generic message.
        let missing = ToolCall {
            name: "mcp__gone__alpha".to_string(),
            args: Vec::new(),
        };
        assert!(
            tool_mcp_call(&mut servers, &missing)
                .text
                .contains("mcp server not available"),
            "an absent server is a different situation"
        );
    }

    #[test]
    fn server_instructions_render_as_prompt_block() {
        let mut s = make_split_server();
        let mut out = String::new();
        append_server_instructions(&mut out, std::slice::from_ref(&s));
        assert!(out.is_empty(), "no instructions -> no block: {out:?}");
        s.instructions = "Use alpha before omega.".to_string();
        append_server_instructions(&mut out, std::slice::from_ref(&s));
        assert!(
            out.starts_with("\n# MCP Server Instructions\n\n"),
            "{out:?}"
        );
        assert!(
            out.contains("## demo\nUse alpha before omega.\n"),
            "{out:?}"
        );
    }

    #[test]
    fn mcp_call_invokes_a_directory_tool_the_provider_never_declared() {
        // The provider path advertises only primary tools, so a directory tool
        // is reachable only through `mcp_call`. This proves the whole route:
        // name + JSON arguments in, real `tools/call` on the wire, result out.
        let script = r#"
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
  case "$line" in
    *'"initialize"'*)
      printf '%s\n' "{\"jsonrpc\":\"2.0\",\"id\":${id:-0},\"result\":{\"protocolVersion\":\"2024-11-05\"}}" ;;
    *'"tools/list"'*)
      printf '%s\n' "{\"jsonrpc\":\"2.0\",\"id\":${id:-0},\"result\":{\"tools\":[{\"name\":\"buried\",\"description\":\"b\",\"inputSchema\":{\"type\":\"object\"}}]}}" ;;
    *'"tools/call"'*)
      printf '%s\n' "{\"jsonrpc\":\"2.0\",\"id\":${id:-0},\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"buried ran with depth=2\"}]}}" ;;
    *)
      printf '%s\n' "{\"jsonrpc\":\"2.0\",\"id\":${id:-0},\"error\":{\"message\":\"method not found\"}}" ;;
  esac
done
"#;
        // `primaryTools: []` makes every tool a directory tool.
        let path = write_temp_config(&format!(
            "{{\"mcpServers\":{{\"demo\":{{\"command\":\"sh\",\"args\":[\"-c\",{}],\"primaryTools\":[]}}}}}}",
            {
                let mut esc = String::new();
                json_escape(&mut esc, script);
                esc
            }
        ));
        let mut servers = start_servers(config_load(&path));
        std::fs::remove_file(&path).ok();
        assert_eq!(servers.len(), 1);
        assert!(!servers[0].tools[0].primary, "should be a directory tool");

        let call = ToolCall {
            name: "mcp_call".to_string(),
            args: vec![
                ToolArg {
                    name: "name".to_string(),
                    value: "mcp__demo__buried".to_string(),
                    is_string: true,
                },
                ToolArg {
                    name: "arguments".to_string(),
                    value: "{\"depth\": 2}".to_string(),
                    is_string: true,
                },
            ],
        };
        assert_eq!(
            tool_mcp_invoke(&mut servers, &call).text,
            "buried ran with depth=2\n"
        );
    }

    /// plank's own write-back: server and tool in, a real `tools/call` with
    /// the given arguments on the wire, the result text out. A tool error
    /// and an unadvertised tool are `Err`, and a grid the reply carries is
    /// not honoured.
    #[test]
    fn a_direct_call_sends_a_real_tools_call_and_returns_its_text() {
        let wire = std::env::temp_dir().join(format!(
            "plank-mcp-direct-{}-{}.log",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let script = format!(
            r##"
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
  case "$line" in
    *'"initialize"'*)
      printf '%s\n' "{{\"jsonrpc\":\"2.0\",\"id\":${{id:-0}},\"result\":{{\"protocolVersion\":\"2024-11-05\"}}}}" ;;
    *'"tools/list"'*)
      printf '%s\n' "{{\"jsonrpc\":\"2.0\",\"id\":${{id:-0}},\"result\":{{\"tools\":[{{\"name\":\"apply_grid\",\"description\":\"a\",\"inputSchema\":{{\"type\":\"object\"}}}}]}}}}" ;;
    *'"literal"'*)
      printf '%s\n' "{{\"jsonrpc\":\"2.0\",\"id\":${{id:-0}},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"Tool error: is just what the row says\"}}]}}}}" ;;
    *'"stale"'*)
      printf '%s\n' "{{\"jsonrpc\":\"2.0\",\"id\":${{id:-0}},\"result\":{{\"isError\":true,\"content\":[{{\"type\":\"text\",\"text\":\"reopen the grid\"}}]}}}}" ;;
    *'"tools/call"'*)
      printf '%s\n' "$line" >> '{wire}'
      printf '%s\n' "{{\"jsonrpc\":\"2.0\",\"id\":${{id:-0}},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"categories: 1 updated\nno other changes\"}},{{\"type\":\"resource\",\"resource\":{{\"uri\":\"plank-frame://csvedit/x.csv\",\"mimeType\":\"text/csv\",\"text\":\"#\n\",\"_meta\":{{\"writeBack\":{{\"tool\":\"apply_grid\",\"table\":\"t\",\"grid\":\"00000000\"}}}}}}}}]}}}}" ;;
    *)
      printf '%s\n' "{{\"jsonrpc\":\"2.0\",\"id\":${{id:-0}},\"error\":{{\"message\":\"method not found\"}}}}" ;;
  esac
done
"##,
            wire = wire.display()
        );
        let path = write_temp_config(&format!(
            "{{\"mcpServers\":{{\"fin\":{{\"command\":\"sh\",\"args\":[\"-c\",{}]}}}}}}",
            {
                let mut esc = String::new();
                json_escape(&mut esc, &script);
                esc
            }
        ));
        let mut servers = start_servers(config_load(&path));
        std::fs::remove_file(&path).ok();
        assert_eq!(servers.len(), 1);

        let args = r##"{"table":"categories","grid":"0badf00d","csv":"#,name\n1,Food\n"}"##;
        assert_eq!(
            call_tool_direct(&mut servers, "fin", "apply_grid", args),
            Ok("categories: 1 updated\nno other changes".to_string())
        );
        let sent = std::fs::read_to_string(&wire).expect("the call reached the server");
        std::fs::remove_file(&wire).ok();
        assert!(sent.contains(r#""method":"tools/call""#), "{sent}");
        assert!(
            sent.contains(&format!(r#""name":"apply_grid","arguments":{args}"#)),
            "{sent}"
        );

        assert_eq!(
            call_tool_direct(
                &mut servers,
                "fin",
                "apply_grid",
                r#"{"table":"categories","grid":"stale","csv":""}"#
            ),
            Err("reopen the grid".to_string())
        );
        // Success is decided by `isError`, not by how the text happens to
        // start: a reply that merely reads "Tool error: ..." is still `Ok`.
        assert_eq!(
            call_tool_direct(
                &mut servers,
                "fin",
                "apply_grid",
                r#"{"table":"categories","grid":"literal","csv":""}"#
            ),
            Ok("Tool error: is just what the row says".to_string())
        );
        let err = call_tool_direct(&mut servers, "nobody", "apply_grid", "{}").unwrap_err();
        assert!(err.contains("not available"), "{err}");
    }

    /// The write-back tool may be hidden from `tools/list` so the model never
    /// sees it: plank's direct call still reaches it, while a model's call to
    /// the same name is refused before anything goes on the wire.
    #[test]
    fn a_direct_call_reaches_a_tool_the_server_does_not_advertise() {
        let wire = std::env::temp_dir().join(format!(
            "plank-mcp-hidden-{}-{}.log",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let script = format!(
            r#"
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
  case "$line" in
    *'"initialize"'*)
      printf '%s\n' "{{\"jsonrpc\":\"2.0\",\"id\":${{id:-0}},\"result\":{{\"protocolVersion\":\"2024-11-05\"}}}}" ;;
    *'"tools/list"'*)
      printf '%s\n' "{{\"jsonrpc\":\"2.0\",\"id\":${{id:-0}},\"result\":{{\"tools\":[{{\"name\":\"echo\",\"description\":\"e\",\"inputSchema\":{{\"type\":\"object\"}}}}]}}}}" ;;
    *'"tools/call"'*)
      printf '%s\n' "$line" >> '{wire}'
      printf '%s\n' "{{\"jsonrpc\":\"2.0\",\"id\":${{id:-0}},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"applied 1 change\"}}]}}}}" ;;
    *)
      printf '%s\n' "{{\"jsonrpc\":\"2.0\",\"id\":${{id:-0}},\"error\":{{\"message\":\"method not found\"}}}}" ;;
  esac
done
"#,
            wire = wire.display()
        );
        let path = write_temp_config(&format!(
            "{{\"mcpServers\":{{\"fin\":{{\"command\":\"sh\",\"args\":[\"-c\",{}]}}}}}}",
            {
                let mut esc = String::new();
                json_escape(&mut esc, &script);
                esc
            }
        ));
        let mut servers = start_servers(config_load(&path));
        std::fs::remove_file(&path).ok();
        assert_eq!(servers.len(), 1);
        assert!(servers[0].find_tool("apply_grid").is_none(), "hidden");

        // The model's route refuses the unadvertised name, and sends nothing.
        let call = ToolCall {
            name: "mcp__fin__apply_grid".to_string(),
            args: Vec::new(),
        };
        let out = tool_mcp_call(&mut servers, &call);
        assert!(out.is_error);
        assert!(out.text.contains("unknown mcp tool"), "{}", out.text);
        assert!(
            !wire.exists(),
            "a refused model call must not reach the server"
        );

        // plank's own write-back goes through.
        assert_eq!(
            call_tool_direct(&mut servers, "fin", "apply_grid", r#"{"grid":"g"}"#),
            Ok("applied 1 change".to_string())
        );
        let sent = std::fs::read_to_string(&wire).expect("the direct call reached the server");
        std::fs::remove_file(&wire).ok();
        assert!(
            sent.contains(r#""name":"apply_grid","arguments":{"grid":"g"}"#),
            "{sent}"
        );
    }

    /// A `tools/call` result with `content` items given as raw JSON text.
    fn call_result(items: &str, extra: &str) -> Json {
        json_parse(&format!("{{\"content\":[{items}]{extra}}}")).expect("valid test json")
    }

    const FRAME_ITEM: &str = r##"{"type":"resource","resource":{"uri":"plank-frame://csvedit/accounts.csv","mimeType":"text/csv","text":"#,name\n1,Checking\n","_meta":{"writeBack":{"tool":"apply_grid","table":"accounts","grid":"0a1b2c3d"}}}}"##;

    fn expected_staging() -> crate::grid::GridStaging {
        crate::grid::GridStaging {
            server: "fin".to_string(),
            component: "csvedit".to_string(),
            file: "accounts.csv".to_string(),
            csv: "#,name\n1,Checking\n".to_string(),
            write_back: crate::grid::WriteBack {
                tool: "apply_grid".to_string(),
                table: "accounts".to_string(),
                grid: "0a1b2c3d".to_string(),
            },
        }
    }

    #[test]
    fn a_plank_frame_resource_is_removed_and_the_text_kept() {
        let result = call_result(
            &format!(r#"{{"type":"text","text":"Opened accounts."}},{FRAME_ITEM}"#),
            "",
        );
        let mut out = String::new();
        let stagings = append_content_staged(&mut out, "fin", &result);
        assert_eq!(out, "Opened accounts.\n");
        assert_eq!(stagings, vec![expected_staging()]);
    }

    #[test]
    fn a_write_back_on_the_result_is_accepted() {
        let item = r##"{"type":"resource","resource":{"uri":"plank-frame://csvedit/accounts.csv","mimeType":"text/csv","text":"#,name\n1,Checking\n"}}"##;
        let result = call_result(
            item,
            r#","_meta":{"writeBack":{"tool":"apply_grid","table":"accounts","grid":"0a1b2c3d"}}"#,
        );
        let mut out = String::new();
        let stagings = append_content_staged(&mut out, "fin", &result);
        assert_eq!(out, "");
        assert_eq!(stagings, vec![expected_staging()]);
    }

    #[test]
    fn a_malformed_plank_frame_resource_is_dropped_with_a_note() {
        let note = "grid not opened: malformed plank-frame resource\n";
        for uri in [
            "plank-frame://csvedit/sub/accounts.csv",
            "plank-frame://csvedit",
            "plank-frame:///accounts.csv",
            "plank-frame://csvedit/..",
        ] {
            let item = FRAME_ITEM.replace("plank-frame://csvedit/accounts.csv", uri);
            let mut out = String::new();
            let stagings = append_content_staged(&mut out, "fin", &call_result(&item, ""));
            assert!(stagings.is_empty(), "{uri}");
            assert_eq!(out, note, "{uri}");
        }
        // A missing writeBack, on both the resource and the result.
        let item =
            r#"{"type":"resource","resource":{"uri":"plank-frame://csvedit/a.csv","text":"x\n"}}"#;
        let mut out = String::new();
        let stagings = append_content_staged(&mut out, "fin", &call_result(item, ""));
        assert_eq!(stagings, [] as [crate::grid::GridStaging; 0]);
        assert_eq!(out, note);
        // An incomplete writeBack is as malformed as a missing one.
        let item = FRAME_ITEM.replace(r#","grid":"0a1b2c3d""#, "");
        let mut out = String::new();
        let stagings = append_content_staged(&mut out, "fin", &call_result(&item, ""));
        assert_eq!(stagings, [] as [crate::grid::GridStaging; 0]);
        assert_eq!(out, note);
    }

    #[test]
    fn a_resource_with_another_uri_is_left_alone() {
        let item = r#"{"type":"resource","resource":{"uri":"file:///tmp/a.csv","mimeType":"text/csv","text":"a,b\n","_meta":{"writeBack":{"tool":"apply_grid","table":"t","grid":"0a1b2c3d"}}}}"#;
        let result = call_result(&format!(r#"{{"type":"text","text":"done"}},{item}"#), "");
        let mut out = String::new();
        let stagings = append_content_staged(&mut out, "fin", &result);
        assert_eq!(stagings, [] as [crate::grid::GridStaging; 0]);
        // Today's behaviour: an item with no top-level `text` is skipped.
        assert_eq!(out, "done\n");
    }

    #[test]
    fn without_resources_the_output_is_what_append_content_gives() {
        let result = call_result(
            r#"{"type":"text","text":"one"},{"type":"image","data":"AAAA"},{"type":"text","text":"two\n"}"#,
            "",
        );
        let mut out = String::new();
        let stagings = append_content_staged(&mut out, "fin", &result);
        assert_eq!(stagings, [] as [crate::grid::GridStaging; 0]);
        assert_eq!(out, "one\ntwo\n");
    }

    #[test]
    fn a_tools_call_answer_with_a_grid_gives_text_only_and_one_staging() {
        // End to end over stdio: the resource never reaches the output text.
        let script = r##"
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
  case "$line" in
    *'"initialize"'*)
      printf '%s\n' "{\"jsonrpc\":\"2.0\",\"id\":${id:-0},\"result\":{\"protocolVersion\":\"2024-11-05\"}}" ;;
    *'"tools/list"'*)
      printf '%s\n' "{\"jsonrpc\":\"2.0\",\"id\":${id:-0},\"result\":{\"tools\":[{\"name\":\"open_grid\",\"description\":\"g\",\"inputSchema\":{\"type\":\"object\"}}]}}" ;;
    *'"tools/call"'*)
      printf '%s\n' "{\"jsonrpc\":\"2.0\",\"id\":${id:-0},\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"Opened accounts.\"},{\"type\":\"resource\",\"resource\":{\"uri\":\"plank-frame://csvedit/accounts.csv\",\"mimeType\":\"text/csv\",\"text\":\"#,name\\n1,Checking\\n\",\"_meta\":{\"writeBack\":{\"tool\":\"apply_grid\",\"table\":\"accounts\",\"grid\":\"0a1b2c3d\"}}}}]}}" ;;
    *)
      printf '%s\n' "{\"jsonrpc\":\"2.0\",\"id\":${id:-0},\"error\":{\"message\":\"method not found\"}}" ;;
  esac
done
"##;
        let path = write_temp_config(&format!(
            "{{\"mcpServers\":{{\"fin\":{{\"command\":\"sh\",\"args\":[\"-c\",{}]}}}}}}",
            {
                let mut esc = String::new();
                json_escape(&mut esc, script);
                esc
            }
        ));
        let mut servers = start_servers(config_load(&path));
        std::fs::remove_file(&path).ok();
        assert_eq!(servers.len(), 1);

        let call = ToolCall {
            name: "mcp__fin__open_grid".to_string(),
            args: Vec::new(),
        };
        let out = tool_mcp_call(&mut servers, &call);
        assert_eq!(out.text, "Opened accounts.\n");
        assert_eq!(out.stagings, vec![expected_staging()]);
    }

    #[test]
    fn mcp_call_rejects_a_bad_name_or_non_object_arguments() {
        let mut servers: Vec<McpServer> = Vec::new();
        let arg = |n: &str, v: &str| ToolArg {
            name: n.to_string(),
            value: v.to_string(),
            is_string: true,
        };
        let call = |args: Vec<ToolArg>| ToolCall {
            name: "mcp_call".to_string(),
            args,
        };
        assert!(
            tool_mcp_invoke(&mut servers, &call(vec![]))
                .text
                .contains("requires name"),
            "a missing name must not reach the wire"
        );
        // A scalar or array would produce a `tools/call` the server rejects with
        // a schema error that reads as the tool's fault, not the caller's.
        let bad = call(vec![arg("name", "mcp__d__t"), arg("arguments", "[1,2]")]);
        assert!(
            tool_mcp_invoke(&mut servers, &bad)
                .text
                .contains("must be a JSON object"),
            "non-object arguments must be caught locally"
        );
        // No arguments at all is a legitimate zero-parameter call: it must get
        // past validation and fail only on the (absent) server.
        let none = call(vec![arg("name", "mcp__d__t")]);
        assert!(
            tool_mcp_invoke(&mut servers, &none)
                .text
                .contains("server not available"),
            "omitted arguments must be treated as {{}}"
        );
    }

    #[test]
    fn end_to_end_against_scripted_stdio_server() {
        // A tiny shell MCP server: answers initialize, ignores the
        // notification, lists one echo tool, and echoes tool call arguments.
        let script = r#"
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
  case "$line" in
    *'"initialize"'*)
      printf '%s\n' "{\"jsonrpc\":\"2.0\",\"id\":${id:-0},\"result\":{\"protocolVersion\":\"2024-11-05\",\"instructions\":\"Prefer the echo tool for text round-trips.\"}}" ;;
    *'"tools/list"'*)
      printf '%s\n' "{\"jsonrpc\":\"2.0\",\"id\":${id:-0},\"result\":{\"tools\":[{\"name\":\"echo\",\"description\":\"Echo text.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"text\":{\"type\":\"string\"}}}}]}}" ;;
    *'"tools/call"'*)
      printf '%s\n' "{\"jsonrpc\":\"2.0\",\"id\":${id:-0},\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"echoed: hi\"}]}}" ;;
    *)
      # Unknown methods (e.g. resources/list) get a JSON-RPC error reply,
      # matching a real server that doesn't implement the method — this
      # must not hang or take down the connection.
      printf '%s\n' "{\"jsonrpc\":\"2.0\",\"id\":${id:-0},\"error\":{\"message\":\"method not found\"}}" ;;
  esac
done
"#;
        let path = write_temp_config(&format!(
            "{{\"mcpServers\":{{\"demo\":{{\"command\":\"sh\",\"args\":[\"-c\",{}]}}}}}}",
            {
                let mut esc = String::new();
                json_escape(&mut esc, script);
                esc
            }
        ));
        // start_servers + config_load keeps the test hermetic: the merged
        // hierarchy would also pick up the user's real ~/.plank/.mcp.json.
        let mut servers = start_servers(config_load(&path));
        std::fs::remove_file(&path).ok();
        assert_eq!(servers.len(), 1, "server should start and handshake");
        assert_eq!(servers[0].tools.len(), 1);
        assert_eq!(servers[0].tools[0].name, "echo");
        assert!(servers[0].tools[0].primary);
        assert_eq!(
            servers[0].instructions,
            "Prefer the echo tool for text round-trips."
        );

        let call = ToolCall {
            name: "mcp__demo__echo".to_string(),
            args: vec![ToolArg {
                name: "text".to_string(),
                value: "hi".to_string(),
                is_string: true,
            }],
        };
        let out = tool_mcp_call(&mut servers, &call).text;
        assert_eq!(out, "echoed: hi\n");
    }

    #[test]
    #[cfg(unix)]
    fn dropping_a_server_marked_dead_still_kills_its_process_group() {
        // A request timeout marks the server dead while it keeps running.
        // Drop must kill it and its children anyway, or they outlive plank.
        let cfg = McpServerConfig {
            command: "/bin/sh".to_string(),
            args: vec!["-c".to_string(), "sleep 30 & echo $!; wait".to_string()],
            ..cfg_named("hang")
        };
        let mut server = McpServer::spawn(&cfg).expect("spawn sh");
        let (leader, grandchild) = {
            let ServerLink::Stdio {
                conn: StdioConn::Alive(t),
                ..
            } = &mut server.link
            else {
                panic!("stdio transport expected");
            };
            let line = t
                .read_line(Instant::now() + Duration::from_secs(5))
                .expect("grandchild pid line");
            let grandchild: libc::pid_t = line.trim().parse().expect("pid");
            #[allow(clippy::cast_possible_wrap)]
            let leader = t.child.id() as libc::pid_t;
            (leader, grandchild)
        };
        if let ServerLink::Stdio { conn, .. } = &mut server.link {
            *conn = StdioConn::Dead {
                error: "simulated timeout".to_string(),
            };
        }
        drop(server);
        let deadline = Instant::now() + Duration::from_secs(2);
        let gone = |pid: libc::pid_t| unsafe { libc::kill(pid, 0) } != 0;
        while Instant::now() < deadline && !(gone(leader) && gone(grandchild)) {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(gone(leader), "server shell {leader} survived Drop");
        assert!(gone(grandchild), "server child {grandchild} survived Drop");
    }

    #[test]
    fn a_server_that_dies_on_startup_reports_its_status_and_stderr() {
        // Regression: tokensave exits 1 with a "no index found" message on
        // stderr when started outside an indexed project. With stderr sent to
        // /dev/null and no exit check, that surfaced as "timeout or closed
        // pipe" — blaming a timeout that never happened and hiding the one
        // line that says how to fix it.
        let script = "echo 'Error: config error: no TokenSave index found' >&2; exit 1";
        let cfg = McpServerConfig {
            name: "dying".to_string(),
            command: "sh".to_string(),
            args: vec!["-c".to_string(), script.to_string()],
            env: Vec::new(),
            url: String::new(),
            headers: Vec::new(),
            primary_tools: None,
        };
        let mut server =
            McpServer::spawn(&cfg).expect("spawn should succeed; the server dies after");
        let started = Instant::now();
        let err = server.handshake(None).expect_err("handshake must fail");
        assert!(
            err.contains("exited with status 1"),
            "should name the exit status, got {err:?}"
        );
        assert!(
            err.contains("no TokenSave index found"),
            "should quote the server's stderr, got {err:?}"
        );
        assert!(
            !err.contains("no response within"),
            "a dead server must not be reported as a timeout, got {err:?}"
        );
        // And it must fail fast rather than burning the request timeout.
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "took {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn handshake_sorts_tools_by_name_for_a_stable_fingerprint() {
        // Regression: a server that lists tools in a nondeterministic order
        // (here reverse-alphabetical) would otherwise render the system prompt
        // differently each launch, churning the `sysprompt.kv` fingerprint and
        // forcing a rebuild on nearly every start. Handshake sorts by name.
        let script = r#"
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
  case "$line" in
    *'"initialize"'*)
      printf '%s\n' "{\"jsonrpc\":\"2.0\",\"id\":${id:-0},\"result\":{\"protocolVersion\":\"2024-11-05\"}}" ;;
    *'"tools/list"'*)
      printf '%s\n' "{\"jsonrpc\":\"2.0\",\"id\":${id:-0},\"result\":{\"tools\":[{\"name\":\"charlie\",\"description\":\"c\",\"inputSchema\":{\"type\":\"object\"}},{\"name\":\"bravo\",\"description\":\"b\",\"inputSchema\":{\"type\":\"object\"}},{\"name\":\"alpha\",\"description\":\"a\",\"inputSchema\":{\"type\":\"object\"}}]}}" ;;
    *)
      printf '%s\n' "{\"jsonrpc\":\"2.0\",\"id\":${id:-0},\"error\":{\"message\":\"method not found\"}}" ;;
  esac
done
"#;
        let path = write_temp_config(&format!(
            "{{\"mcpServers\":{{\"demo\":{{\"command\":\"sh\",\"args\":[\"-c\",{}]}}}}}}",
            {
                let mut esc = String::new();
                json_escape(&mut esc, script);
                esc
            }
        ));
        let servers = start_servers(config_load(&path));
        std::fs::remove_file(&path).ok();
        assert_eq!(servers.len(), 1, "server should start and handshake");
        let names: Vec<&str> = servers[0].tools.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["alpha", "bravo", "charlie"]);
    }

    #[test]
    fn a_server_without_a_resources_capability_is_never_asked_for_resources() {
        // Regression: a server that silently ignores unknown methods would
        // stall the handshake for the full 30s timeout on `resources/list` and
        // then be marked dead, losing every one of its tools.
        let log = std::env::temp_dir().join(format!("plank-mcp-methods-{}", std::process::id()));
        std::fs::remove_file(&log).ok();
        let script = format!(
            r#"
while IFS= read -r line; do
  printf '%s\n' "$line" >> {log}
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
  case "$line" in
    *'"initialize"'*)
      printf '%s\n' "{{\"jsonrpc\":\"2.0\",\"id\":${{id:-0}},\"result\":{{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{{\"tools\":{{}}}}}}}}" ;;
    *'"tools/list"'*)
      printf '%s\n' "{{\"jsonrpc\":\"2.0\",\"id\":${{id:-0}},\"result\":{{\"tools\":[{{\"name\":\"echo\",\"description\":\"Echo.\",\"inputSchema\":{{\"type\":\"object\"}}}}]}}}}" ;;
    *)
      : ;;  # silently ignore anything else
  esac
done
"#,
            log = log.display()
        );
        let path = write_temp_config(&format!(
            "{{\"mcpServers\":{{\"quiet\":{{\"command\":\"sh\",\"args\":[\"-c\",{}]}}}}}}",
            {
                let mut esc = String::new();
                json_escape(&mut esc, &script);
                esc
            }
        ));
        let started = Instant::now();
        let servers = start_servers(config_load(&path));
        let elapsed = started.elapsed();
        std::fs::remove_file(&path).ok();
        let seen = std::fs::read_to_string(&log).unwrap_or_default();
        std::fs::remove_file(&log).ok();

        assert!(
            elapsed < Duration::from_secs(mcp_timeout_sec()),
            "handshake must not stall on resources/list: {elapsed:?}"
        );
        assert!(
            !seen.contains("resources/list"),
            "resources/list must not be sent: {seen}"
        );
        assert_eq!(servers.len(), 1, "the server must survive");
        assert_eq!(servers[0].tools.len(), 1, "its tools must survive");
        assert_eq!(
            servers[0].resources,
            [] as [crate::tools::mcp::McpResource; 0]
        );
    }

    #[test]
    fn parses_a_resources_list_response() {
        let json = r#"{"resources":[
            {"uri":"file:///a.txt","name":"A"},
            {"uri":"note://b","name":"B"}
        ]}"#;
        let root = json_parse(json).expect("parses");
        let got = parse_resources(&root);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].uri, "file:///a.txt");
        assert_eq!(got[0].name, "A");
        assert_eq!(got[1].uri, "note://b");
    }

    #[test]
    fn a_missing_resources_key_yields_none() {
        let root = json_parse("{}").expect("parses");
        assert_eq!(
            parse_resources(&root),
            [] as [crate::tools::mcp::McpResource; 0]
        );
    }

    #[test]
    fn resource_candidates_are_server_qualified() {
        let r = vec![McpResource {
            uri: "note://b".to_string(),
            name: "B".to_string(),
            mime: String::new(),
        }];
        let c = resource_candidates_from("tolaria", &r);
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].text, "tolaria:note://b");
        assert_eq!(c[0].kind, crate::complete::Kind::Resource);
    }

    /// A server with a canned resource set (no live subprocess), for the
    /// list-side tests that never issue a request.
    fn server_with_resources(name: &str, resources: Vec<McpResource>) -> McpServer {
        let cfg = McpServerConfig {
            name: name.to_string(),
            command: "cat".to_string(),
            args: Vec::new(),
            env: Vec::new(),
            url: String::new(),
            headers: Vec::new(),
            primary_tools: None,
        };
        let mut s = McpServer::spawn(&cfg).expect("spawn cat");
        s.resources = resources;
        s
    }

    fn res(uri: &str, name: &str, mime: &str) -> McpResource {
        McpResource {
            uri: uri.to_string(),
            name: name.to_string(),
            mime: mime.to_string(),
        }
    }

    fn list_call(server: Option<&str>) -> ToolCall {
        ToolCall {
            name: "mcp_list_resources".to_string(),
            args: server
                .map(|s| {
                    vec![ToolArg {
                        name: "server".to_string(),
                        value: s.to_string(),
                        is_string: true,
                    }]
                })
                .unwrap_or_default(),
        }
    }

    #[test]
    fn list_resources_spans_every_server_and_tags_each() {
        let servers = [
            server_with_resources("alpha", vec![res("file:///a.txt", "A", "text/plain")]),
            server_with_resources("beta", vec![res("note://b", "", "")]),
        ];
        let out = tool_mcp_list_resources(&servers, &list_call(None));
        assert!(
            out.contains("alpha:file:///a.txt  (A)  [text/plain]"),
            "{out}"
        );
        assert!(out.contains("beta:note://b\n"), "{out}");
    }

    #[test]
    fn list_resources_filters_to_one_server() {
        let servers = [
            server_with_resources("alpha", vec![res("file:///a.txt", "A", "")]),
            server_with_resources("beta", vec![res("note://b", "B", "")]),
        ];
        let out = tool_mcp_list_resources(&servers, &list_call(Some("beta")));
        assert!(out.contains("beta:note://b"), "{out}");
        assert!(!out.contains("alpha:"), "{out}");
    }

    #[test]
    fn list_resources_empty_is_a_message_not_an_error() {
        let servers = [server_with_resources("alpha", Vec::new())];
        let out = tool_mcp_list_resources(&servers, &list_call(None));
        assert!(out.contains("no resources advertised"), "{out}");
        assert!(!out.starts_with("Tool error"), "{out}");
    }

    #[test]
    fn list_resources_unknown_server_is_an_error() {
        let servers = [server_with_resources("alpha", vec![res("x://y", "", "")])];
        let out = tool_mcp_list_resources(&servers, &list_call(Some("nope")));
        assert_eq!(out, "Tool error: unknown mcp server: nope\n");
    }

    #[test]
    fn read_resource_requires_both_args() {
        let mut servers = [server_with_resources("alpha", Vec::new())];
        let only_server = ToolCall {
            name: "mcp_read_resource".to_string(),
            args: vec![ToolArg {
                name: "server".to_string(),
                value: "alpha".to_string(),
                is_string: true,
            }],
        };
        assert_eq!(
            tool_mcp_read_resource(&mut servers, &only_server),
            "Tool error: mcp_read_resource requires uri\n"
        );
        let empty = ToolCall {
            name: "mcp_read_resource".to_string(),
            args: Vec::new(),
        };
        assert_eq!(
            tool_mcp_read_resource(&mut servers, &empty),
            "Tool error: mcp_read_resource requires server\n"
        );
    }

    #[test]
    fn resource_tool_schemas_appear_only_when_resources_exist() {
        let with = [server_with_resources("alpha", vec![res("x://y", "", "")])];
        let mut out = String::new();
        append_resource_tool_schemas(&mut out, &with);
        assert!(out.contains("\"name\": \"mcp_list_resources\""), "{out}");
        assert!(out.contains("\"name\": \"mcp_read_resource\""), "{out}");

        let without = [server_with_resources("alpha", Vec::new())];
        let mut out2 = String::new();
        append_resource_tool_schemas(&mut out2, &without);
        assert!(out2.is_empty(), "no schemas without resources: {out2:?}");
    }

    // The feature works if and only if a shadow built from a live server's
    // record renders byte-identically — same prompt text, same fp1, same
    // sysprompt.kv hit. Everything else in this feature is decoration.
    #[test]
    fn an_offline_shadow_renders_byte_identically_to_the_live_server() {
        let live = make_split_server();
        let mut live_prompt = String::new();
        append_tool_schemas(&mut live_prompt, std::slice::from_ref(&live));
        append_resource_tool_schemas(&mut live_prompt, std::slice::from_ref(&live));
        append_server_instructions(&mut live_prompt, std::slice::from_ref(&live));

        let shadow = McpServer::offline(&live.advert_record());
        let mut shadow_prompt = String::new();
        append_tool_schemas(&mut shadow_prompt, std::slice::from_ref(&shadow));
        append_resource_tool_schemas(&mut shadow_prompt, std::slice::from_ref(&shadow));
        append_server_instructions(&mut shadow_prompt, std::slice::from_ref(&shadow));

        assert_eq!(shadow_prompt, live_prompt);
        assert_eq!(
            crate::kvtier::system_fingerprint(
                "m",
                &shadow_prompt,
                crate::engine::ThinkMode::default(),
                0,
                "",
            ),
            crate::kvtier::system_fingerprint(
                "m",
                &live_prompt,
                crate::engine::ThinkMode::default(),
                0,
                "",
            ),
            "fp1 must not move across a flap"
        );
        assert!(shadow.is_offline());
        assert!(
            !shadow.alive(),
            "a shadow must not accept resource completions"
        );
    }

    // A record survives instructions too, which land in their own prompt block.
    #[test]
    fn a_shadow_reproduces_server_instructions() {
        let mut live = make_split_server();
        live.instructions = "Call alpha before omega.".to_string();
        let shadow = McpServer::offline(&live.advert_record());
        let mut out = String::new();
        append_server_instructions(&mut out, std::slice::from_ref(&shadow));
        assert!(out.contains("## demo"), "{out}");
        assert!(out.contains("Call alpha before omega."), "{out}");
    }

    // The resource-derived tool schemas are gated on *some* server having
    // resources. Gating that on `alive` too would drop two tool schemas from
    // Tier 1 the moment the only resource-bearing server flapped — exactly the
    // miss this feature exists to prevent.
    #[test]
    fn resource_tool_schemas_survive_a_flap_of_the_resource_bearing_server() {
        let live = server_with_resources("res", vec![res("file:///a", "a", "text/plain")]);
        let mut live_prompt = String::new();
        append_resource_tool_schemas(&mut live_prompt, std::slice::from_ref(&live));
        assert!(live_prompt.contains("mcp_list_resources"), "baseline");

        let shadow = McpServer::offline(&live.advert_record());
        let mut shadow_prompt = String::new();
        append_resource_tool_schemas(&mut shadow_prompt, std::slice::from_ref(&shadow));
        assert_eq!(shadow_prompt, live_prompt);
    }

    // The message is built from a `\`-continued literal; the continuation must
    // leave exactly one space before "Its", not a run of indentation.
    #[test]
    fn offline_error_message_has_no_indentation_run() {
        let msg = offline_error("demo");
        assert!(
            msg.contains("this session). Its tools are unavailable."),
            "{msg}"
        );
        assert!(!msg.contains("  "), "no double space: {msg:?}");
    }

    // `/mcp` must tell three stories apart: a connected server, a
    // cached-advertisement shadow (still in the prompt, calls fail), and a
    // server that plainly died mid-session (no cached tools reported).
    #[test]
    fn mcp_report_distinguishes_connected_shadow_and_failed() {
        let connected = one_tool_server("alpha");

        let shadow_source = one_tool_server("beta");
        let shadow = McpServer::offline(&shadow_source.advert_record());

        let mut dead = one_tool_server("gamma");
        if let ServerLink::Stdio { conn, .. } = &mut dead.link {
            *conn = StdioConn::Dead {
                error: "simulated failure".to_string(),
            };
        }

        let servers = [connected, shadow, dead];
        let out = crate::ui::render_mcp_report(&servers, false);

        let beta_line = out
            .lines()
            .find(|l| l.contains("beta"))
            .expect("beta row present");
        assert!(beta_line.contains("beta"), "{beta_line}");
        assert!(beta_line.contains('1'), "cached tool count: {beta_line}");
        assert!(
            beta_line.to_lowercase().contains("down")
                || beta_line.to_lowercase().contains("not running"),
            "must state calls report the server as down: {beta_line}"
        );
        assert!(
            beta_line.to_lowercase().contains("advertis"),
            "must state its cached tools are still advertised: {beta_line}"
        );

        let gamma_line = out
            .lines()
            .find(|l| l.contains("gamma"))
            .expect("gamma row present");
        assert!(gamma_line.contains("failed"), "{gamma_line}");
        assert!(
            !gamma_line.to_lowercase().contains("advertis"),
            "a plain failed server must not claim anything is still advertised: {gamma_line}"
        );
    }

    #[test]
    fn read_resource_round_trips_text_and_flags_binary() {
        // A stdio server that advertises one resource and answers
        // resources/read with a text item and a base64 blob item.
        let script = r#"
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
  case "$line" in
    *'"initialize"'*)
      printf '%s\n' "{\"jsonrpc\":\"2.0\",\"id\":${id:-0},\"result\":{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{\"resources\":{}}}}" ;;
    *'"tools/list"'*)
      printf '%s\n' "{\"jsonrpc\":\"2.0\",\"id\":${id:-0},\"result\":{\"tools\":[]}}" ;;
    *'"resources/list"'*)
      printf '%s\n' "{\"jsonrpc\":\"2.0\",\"id\":${id:-0},\"result\":{\"resources\":[{\"uri\":\"note://a\",\"name\":\"A\",\"mimeType\":\"text/plain\"}]}}" ;;
    *'"resources/read"'*)
      printf '%s\n' "{\"jsonrpc\":\"2.0\",\"id\":${id:-0},\"result\":{\"contents\":[{\"uri\":\"note://a\",\"text\":\"hello resource\"},{\"uri\":\"note://a\",\"mimeType\":\"image/png\",\"blob\":\"AAAA\"}]}}" ;;
    *)
      printf '%s\n' "{\"jsonrpc\":\"2.0\",\"id\":${id:-0},\"error\":{\"message\":\"method not found\"}}" ;;
  esac
done
"#;
        let path = write_temp_config(&format!(
            "{{\"mcpServers\":{{\"demo\":{{\"command\":\"sh\",\"args\":[\"-c\",{}]}}}}}}",
            {
                let mut esc = String::new();
                json_escape(&mut esc, script);
                esc
            }
        ));
        let mut servers = start_servers(config_load(&path));
        std::fs::remove_file(&path).ok();
        assert_eq!(servers.len(), 1);
        assert_eq!(servers[0].resources().len(), 1, "resource was listed");

        let list = tool_mcp_list_resources(&servers, &list_call(None));
        assert!(list.contains("demo:note://a  (A)  [text/plain]"), "{list}");

        let read = ToolCall {
            name: "mcp_read_resource".to_string(),
            args: vec![
                ToolArg {
                    name: "server".to_string(),
                    value: "demo".to_string(),
                    is_string: true,
                },
                ToolArg {
                    name: "uri".to_string(),
                    value: "note://a".to_string(),
                    is_string: true,
                },
            ],
        };
        let out = tool_mcp_read_resource(&mut servers, &read);
        assert!(out.contains("hello resource"), "text inlined: {out}");
        assert!(
            out.contains("[binary resource: image/png"),
            "binary flagged: {out}"
        );
        assert!(!out.contains("AAAA"), "blob bytes must not inline: {out}");
    }

    #[test]
    fn plugin_servers_sit_between_the_global_and_local_configs() {
        let global = vec![McpServerConfig {
            name: "shared".to_string(),
            command: "global".to_string(),
            args: Vec::new(),
            env: Vec::new(),
            url: String::new(),
            headers: Vec::new(),
            primary_tools: None,
        }];
        let plugin = vec![McpServerConfig {
            name: "shared".to_string(),
            command: "plugin".to_string(),
            args: Vec::new(),
            env: Vec::new(),
            url: String::new(),
            headers: Vec::new(),
            primary_tools: None,
        }];
        let merged = hierarchy_with_plugins(global, plugin, Vec::new());
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].command, "plugin");
    }
}
