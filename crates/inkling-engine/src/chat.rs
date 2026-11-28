//! The text-only slice of Inkling-2's chat template (`tokenizer.chat_template`
//! in both GGUFs), with no Jinja engine, plus a reader for the blocks the
//! model writes back.
//!
//! What the template renders, for messages without tools or images:
//!
//! - each system message: `<|message_system|><|content_text|>TEXT<|end_message|>`;
//! - before the first non-system message, once, the effort message
//!   `<|message_system|><|content_text|>Thinking effort level: N<|end_message|>`
//!   (`N` from its `effort_map`, `0` for `none`; the template's default is
//!   0.9);
//! - each user message: `<|message_user|><|content_text|>TEXT<|end_message|>`;
//! - each assistant message: its blocks, then `<|content_model_end_sampling|>`.
//!
//! The template has no generation prompt: the model opens its own reply with
//! `<|message_model|>` and writes a list of blocks, each closed by
//! `<|end_message|>` (`<|content_thinking|>` for reasoning,
//! `<|content_text|>` for the answer), and ends the turn with
//! `<|content_model_end_sampling|>`, the file's eos/eot id. llama.cpp
//! (`common/parsers/inkling.cpp`) reads replies the same way and also stops
//! at `<|endoftext|>`.
//!
//! A multi-turn chat that keeps its KV renders the history as written:
//! the reply's own blocks (thinking included) stay, followed by the end
//! token, which is what the template renders for an assistant message that
//! carries `reasoning_content`.

/// Opens a user message.
pub const MESSAGE_USER: &str = "<|message_user|>";
/// Opens one block of the model's reply.
pub const MESSAGE_MODEL: &str = "<|message_model|>";
/// Opens a system message.
pub const MESSAGE_SYSTEM: &str = "<|message_system|>";
/// Opens a tool result (unused by the text-only turns here).
pub const MESSAGE_TOOL: &str = "<|message_tool|>";
/// Marks a block's content as plain text.
pub const CONTENT_TEXT: &str = "<|content_text|>";
/// Marks a block's content as reasoning.
pub const CONTENT_THINKING: &str = "<|content_thinking|>";
/// Marks a block's content as XML (the tool declarations).
pub const CONTENT_XML: &str = "<|content_xml|>";
/// Marks a block's content as a tool call's JSON.
pub const CONTENT_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
/// Closes one message or block.
pub const END_MESSAGE: &str = "<|end_message|>";
/// Ends the model's turn (the file's eos and eot id).
pub const END_SAMPLING: &str = "<|content_model_end_sampling|>";
/// End of text; llama.cpp also stops generation here.
pub const END_OF_TEXT: &str = "<|endoftext|>";

/// One rendered piece: a control token by its spelling, or plain text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    Control(&'static str),
    Text(String),
}

/// The template's `reasoning_effort` names and the literal each renders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl Effort {
    /// The accepted names, lowest effort first.
    pub const NAMES: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

    /// Parses one of [`Self::NAMES`].
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim() {
            "none" => Self::None,
            "minimal" => Self::Minimal,
            "low" => Self::Low,
            "medium" => Self::Medium,
            "high" => Self::High,
            "xhigh" => Self::XHigh,
            "max" => Self::Max,
            _ => return None,
        })
    }

    /// The number as the template prints it (`{{ num }}` of a Python float,
    /// `0` for zero).
    #[must_use]
    pub fn literal(self) -> &'static str {
        match self {
            Self::None => "0",
            Self::Minimal => "0.1",
            Self::Low => "0.2",
            Self::Medium => "0.7",
            Self::High => "0.9",
            Self::XHigh | Self::Max => "0.99",
        }
    }
}

fn message(role: &'static str, text: &str) -> [Piece; 4] {
    [
        Piece::Control(role),
        Piece::Control(CONTENT_TEXT),
        Piece::Text(text.to_string()),
        Piece::Control(END_MESSAGE),
    ]
}

/// A system message: `<|message_system|><|content_text|>TEXT<|end_message|>`.
#[must_use]
pub fn system_message(text: &str) -> Vec<Piece> {
    message(MESSAGE_SYSTEM, text).into()
}

/// A user message: `<|message_user|><|content_text|>TEXT<|end_message|>`.
#[must_use]
pub fn user_message(text: &str) -> Vec<Piece> {
    message(MESSAGE_USER, text).into()
}

/// The effort message the template writes once, before the first
/// non-system message.
#[must_use]
pub fn effort_message(effort: Effort) -> Vec<Piece> {
    system_message(&format!("Thinking effort level: {}", effort.literal()))
}

/// The tools message: `specs_json` is the template's sorted, compact JSON
/// array of the tool specs. It is taken as already canonical JSON and written
/// verbatim; [`tool_declare_value`] builds it from `Value`s.
#[must_use]
pub fn tool_declare(specs_json: &str) -> Vec<Piece> {
    vec![
        Piece::Control(MESSAGE_SYSTEM),
        Piece::Text("tool_declare".to_string()),
        Piece::Control(CONTENT_XML),
        Piece::Text(specs_json.to_string()),
        Piece::Control(END_MESSAGE),
    ]
}

/// A tool result: the tool's name in the header, then the text. The template
/// takes the name from the message's `name`, else from the assistant tool
/// call whose id matches the message's `tool_call_id` (an id is only a way to
/// look the name up; callers here pass names). With no name at all the header
/// is just `<|message_tool|>`, which this writes for an empty `name`.
#[must_use]
pub fn tool_message(name: &str, text: &str) -> Vec<Piece> {
    vec![
        Piece::Control(MESSAGE_TOOL),
        Piece::Text(name.to_string()),
        Piece::Control(CONTENT_TEXT),
        Piece::Text(text.to_string()),
        Piece::Control(END_MESSAGE),
    ]
}

fn model_block(marker: &'static str, text: &str) -> Vec<Piece> {
    vec![
        Piece::Control(MESSAGE_MODEL),
        Piece::Control(marker),
        Piece::Text(text.to_string()),
        Piece::Control(END_MESSAGE),
    ]
}

/// A reasoning block of the model's reply. An empty `text` still writes an
/// empty block, whereas the template skips an empty `reasoning_content`;
/// [`assistant_message`] applies that rule.
#[must_use]
pub fn thinking_block(text: &str) -> Vec<Piece> {
    model_block(CONTENT_THINKING, text)
}

/// An answer block of the model's reply. An empty `text` still writes an
/// empty block, whereas the template skips an empty answer when the message
/// has tool calls or reasoning; [`assistant_message`] applies that rule.
#[must_use]
pub fn text_block(text: &str) -> Vec<Piece> {
    model_block(CONTENT_TEXT, text)
}

/// The JSON of a tool call, as the template writes it:
/// `{"name":NAME,"args":{K:V,...}}`. `NAME` and each `K` are JSON-quoted;
/// each `V` is already-rendered JSON text, written verbatim. The pairs are
/// sorted by key in byte order. Takes already canonical JSON for each `V`
/// (see [`canonical_json`]; a string value must carry its quotes); prefer
/// [`tool_call_json_value`].
#[must_use]
pub fn tool_call_json(name: &str, args: &[(String, String)]) -> String {
    let quote = |s: &str| serde_json::to_string(s).unwrap_or_default();
    let mut sorted: Vec<&(String, String)> = args.iter().collect();
    sorted.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    let mut out = format!("{{\"name\":{},\"args\":{{", quote(name));
    for (i, (k, v)) in sorted.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&quote(k));
        out.push(':');
        out.push_str(v);
    }
    out.push_str("}}");
    out
}

/// A tool call of the model's reply: the name in the header, then the JSON.
/// The values are taken as already canonical JSON, as in [`tool_call_json`].
#[must_use]
pub fn tool_call_block(name: &str, args: &[(String, String)]) -> Vec<Piece> {
    vec![
        Piece::Control(MESSAGE_MODEL),
        Piece::Text(name.to_string()),
        Piece::Control(CONTENT_INVOKE_TOOL_JSON),
        Piece::Text(tool_call_json(name, args)),
        Piece::Control(END_MESSAGE),
    ]
}

use std::fmt::Write as _;

fn write_json_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Python's `repr(float)` for a finite `f`: the shortest round-trip digits,
/// positional for decimal exponents in `-4..16`, else `d[.ddd]e+XX`
/// (at least two exponent digits), and a `.0` on a whole number.
fn python_float(f: f64) -> String {
    let sci = format!("{:e}", f.abs());
    let (mant, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let digits: String = mant.chars().filter(char::is_ascii_digit).collect();
    let mut out = String::new();
    if f.is_sign_negative() {
        out.push('-');
    }
    if !(-4..16).contains(&exp) {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let _ = write!(out, "e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs());
    } else if exp >= 0 {
        let int_len = exp.unsigned_abs() as usize + 1;
        if digits.len() <= int_len {
            out.push_str(&digits);
            out.push_str(&"0".repeat(int_len - digits.len()));
            out.push_str(".0");
        } else {
            out.push_str(&digits[..int_len]);
            out.push('.');
            out.push_str(&digits[int_len..]);
        }
    } else {
        out.push_str("0.");
        out.push_str(&"0".repeat((exp.unsigned_abs() - 1) as usize));
        out.push_str(&digits);
    }
    out
}

fn write_canonical(v: &serde_json::Value, out: &mut String) {
    use serde_json::Value;
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = n.as_f64().filter(|f| f.is_finite()) {
                out.push_str(&python_float(f));
            } else {
                out.push_str("null");
            }
        }
        Value::String(s) => write_json_string(s, out),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(x, out);
            }
            out.push(']');
        }
        Value::Object(m) => {
            // sorted here, never trusting the map's own order
            let mut entries: Vec<(&String, &Value)> = m.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            out.push('{');
            for (i, (k, x)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json_string(k, out);
                out.push(':');
                write_canonical(x, out);
            }
            out.push('}');
        }
    }
}

/// The canonical JSON the template writes for tool data: object keys sorted
/// by code point at every depth, separators `,` and `:` with no spaces,
/// non-ASCII text as is (`ensure_ascii=false`; `<>&'` untouched too), and
/// string escapes as Python's `json` writes them (`\"`, `\\`, `\n`, `\r`,
/// `\t`, `\b`, `\f`, other C0 controls as lowercase `\u00xx`). Integers print
/// as integers; other numbers as Python's `repr(float)`
/// (`0.5`, `1.0`, `1e+20`, `1e-05`). The serializer sorts keys itself, so
/// `serde_json`'s `preserve_order` feature cannot change the output.
#[must_use]
pub fn canonical_json(v: &serde_json::Value) -> String {
    let mut out = String::new();
    write_canonical(v, &mut out);
    out
}

/// A tool call's JSON, `{"name":NAME,"args":{...}}`, in the canonical form.
///
/// # Errors
/// `args` is not an object (the template rejects string arguments).
pub fn tool_call_json_value(name: &str, args: &serde_json::Value) -> Result<String, String> {
    let Some(map) = args.as_object() else {
        return Err("tool call arguments must be an object".to_string());
    };
    let mut out = String::from("{\"name\":");
    write_json_string(name, &mut out);
    out.push_str(",\"args\":");
    write_canonical(&serde_json::Value::Object(map.clone()), &mut out);
    out.push('}');
    Ok(out)
}

fn truthy(v: &serde_json::Value) -> bool {
    use serde_json::Value;
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// The compact JSON array of tool specs the template declares. Each tool is
/// `{"type":..,"function":{name,description,parameters}}` or the flat
/// `{name,description,parameters}`; the defaults are the template's: type
/// `function`, description `""`, parameters `{}` (when absent or empty). Keys
/// are sorted at every depth.
///
/// # Errors
/// A tool without a string `name`.
pub fn tool_specs_json(tools: &[serde_json::Value]) -> Result<String, String> {
    use serde_json::{Map, Value};
    let mut specs = Vec::with_capacity(tools.len());
    for tool in tools {
        let f = tool.get("function").unwrap_or(tool);
        let pick = |v: Option<&Value>, default: Value| match v {
            Some(v) if truthy(v) => v.clone(),
            _ => default,
        };
        let name = f
            .get("name")
            .filter(|n| n.is_string())
            .ok_or_else(|| "a tool needs a string name".to_string())?;
        let mut m = Map::new();
        m.insert("description".into(), pick(f.get("description"), "".into()));
        m.insert("name".into(), name.clone());
        m.insert(
            "parameters".into(),
            pick(f.get("parameters"), Value::Object(Map::new())),
        );
        m.insert("type".into(), pick(tool.get("type"), "function".into()));
        specs.push(Value::Object(m));
    }
    Ok(canonical_json(&Value::Array(specs)))
}

/// The tools message built from tool values: [`tool_declare`] over
/// [`tool_specs_json`].
///
/// # Errors
/// As [`tool_specs_json`].
pub fn tool_declare_value(tools: &[serde_json::Value]) -> Result<Vec<Piece>, String> {
    Ok(tool_declare(&tool_specs_json(tools)?))
}

/// One assistant message, as the template renders it. `name` is the
/// message's optional `name`: it follows `<|message_model|>` in the thinking
/// and answer blocks (tool-call blocks carry the call's own name) and must
/// equal every call's name. In order: a thinking block when `reasoning` is
/// non-empty; the answer block when `text` is given, unless it is empty and
/// the message has tool calls or reasoning (`None` writes none); one block
/// per call, `<|message_model|>NAME<|content_invoke_tool_json|>JSON`; then a
/// single `<|content_model_end_sampling|>` for the message. Tool-call ids
/// play no part here: a tool result names its tool directly.
///
/// # Errors
/// A call whose arguments are not an object, or whose name differs from a
/// non-empty `name`.
pub fn assistant_message(
    name: Option<&str>,
    reasoning: Option<&str>,
    text: Option<&str>,
    calls: &[(String, serde_json::Value)],
) -> Result<Vec<Piece>, String> {
    let name = name.filter(|n| !n.is_empty());
    let header = |marker: &'static str, body: &str| {
        let mut v = vec![Piece::Control(MESSAGE_MODEL)];
        if let Some(n) = name {
            v.push(Piece::Text(n.to_string()));
        }
        v.push(Piece::Control(marker));
        v.push(Piece::Text(body.to_string()));
        v.push(Piece::Control(END_MESSAGE));
        v
    };
    let reasoning = reasoning.filter(|r| !r.is_empty());
    let mut out = Vec::new();
    if let Some(r) = reasoning {
        out.extend(header(CONTENT_THINKING, r));
    }
    if let Some(t) = text.filter(|t| !t.is_empty() || (calls.is_empty() && reasoning.is_none())) {
        out.extend(header(CONTENT_TEXT, t));
    }
    for (call, args) in calls {
        if name.is_some_and(|n| n != call) {
            return Err(format!(
                "assistant name does not match its tool call {call}"
            ));
        }
        out.extend([
            Piece::Control(MESSAGE_MODEL),
            Piece::Text(call.clone()),
            Piece::Control(CONTENT_INVOKE_TOOL_JSON),
            Piece::Text(tool_call_json_value(call, args)?),
            Piece::Control(END_MESSAGE),
        ]);
    }
    out.push(Piece::Control(END_SAMPLING));
    Ok(out)
}

/// The pieces one user turn adds. The first turn of a conversation carries
/// the optional system message and the effort message ahead of the user
/// message; later turns are the user message alone.
#[must_use]
pub fn render_turn(first: bool, system: Option<&str>, effort: Effort, user: &str) -> Vec<Piece> {
    let mut out = Vec::new();
    if first {
        if let Some(s) = system {
            out.extend(system_message(s));
        }
        out.extend(effort_message(effort));
    }
    out.extend(user_message(user));
    out
}

/// What a generated token belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A control token (headers, content markers, block ends): never shown.
    Control,
    /// Text of a `<|content_thinking|>` block.
    Thinking,
    /// Text of a `<|content_text|>` block.
    Answer,
    /// Any other text: a tool name after the header, tool JSON, or text
    /// outside a block.
    Other,
}

/// Where the reader stands in the model's reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum At {
    /// Between blocks (the reply's start included).
    Between,
    /// After a header, before its content marker.
    Header,
    Thinking,
    Answer,
    /// Inside a block of another content type.
    OtherBlock,
    /// After an end token.
    Done,
}

/// The control ids the reader and the turn renderer need.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChatIds {
    pub message_model: u32,
    pub content_text: u32,
    pub content_thinking: u32,
    pub end_message: u32,
    pub end_sampling: u32,
    pub end_of_text: u32,
}

impl ChatIds {
    /// Looks every marker up with `id`, naming the first one missing.
    ///
    /// # Errors
    /// A marker the vocabulary lacks.
    pub fn resolve(id: impl Fn(&str) -> Option<u32>) -> Result<Self, String> {
        let get = |s: &str| id(s).ok_or_else(|| format!("the vocabulary lacks {s}"));
        Ok(Self {
            message_model: get(MESSAGE_MODEL)?,
            content_text: get(CONTENT_TEXT)?,
            content_thinking: get(CONTENT_THINKING)?,
            end_message: get(END_MESSAGE)?,
            end_sampling: get(END_SAMPLING)?,
            end_of_text: get(END_OF_TEXT)?,
        })
    }

    /// Whether generation stops at `id`.
    #[must_use]
    pub fn is_stop(&self, id: u32) -> bool {
        id == self.end_sampling || id == self.end_of_text
    }
}

/// Reads a reply one token at a time and classifies each token.
#[derive(Debug, Clone)]
pub struct ReplyReader {
    ids: ChatIds,
    at: At,
}

impl ReplyReader {
    /// A reader at the start of a reply.
    #[must_use]
    pub fn new(ids: ChatIds) -> Self {
        Self {
            ids,
            at: At::Between,
        }
    }

    /// Classifies `id`; `control` says whether the vocabulary marks it as
    /// control text.
    pub fn push(&mut self, id: u32, control: bool) -> Kind {
        let ids = self.ids;
        if !control {
            return match self.at {
                At::Thinking => Kind::Thinking,
                At::Answer => Kind::Answer,
                _ => Kind::Other,
            };
        }
        self.at = if id == ids.message_model {
            At::Header
        } else if id == ids.content_thinking {
            At::Thinking
        } else if id == ids.content_text {
            At::Answer
        } else if id == ids.end_message {
            At::Between
        } else if ids.is_stop(id) {
            At::Done
        } else if self.at == At::Header {
            // another content marker (tool JSON, tool text, ...)
            At::OtherBlock
        } else {
            self.at
        };
        Kind::Control
    }

    /// Whether the reader is between `<|message_model|>` and its content
    /// marker, where a tool name is written.
    #[must_use]
    pub fn in_header(&self) -> bool {
        self.at == At::Header
    }

    /// Whether a block is open (a header or content not yet closed).
    #[must_use]
    pub fn in_block(&self) -> bool {
        matches!(
            self.at,
            At::Header | At::Thinking | At::Answer | At::OtherBlock
        )
    }

    /// The tokens that must follow what was read so far for the history to
    /// read as a finished assistant message: `<|end_message|>` when a block
    /// is open, then `<|content_model_end_sampling|>`. For a reply cut short
    /// (a token limit, a full context, `<|endoftext|>`).
    #[must_use]
    pub fn closing(&self) -> Vec<u32> {
        let mut out = Vec::new();
        if self.in_block() {
            out.push(self.ids.end_message);
        }
        out.push(self.ids.end_sampling);
        out
    }
}

/// Collects bytes and hands out the longest valid UTF-8 prefix, keeping an
/// unfinished trailing sequence for the next call.
#[derive(Debug, Default, Clone)]
pub struct Utf8Buf {
    buf: Vec<u8>,
}

impl Utf8Buf {
    /// Appends `bytes` and returns the text that is complete. Invalid bytes
    /// (not a prefix of any character) come out as U+FFFD.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.buf.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.buf) {
                Ok(s) => {
                    out.push_str(s);
                    self.buf.clear();
                    return out;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.buf[..good]).unwrap_or_default());
                    match e.error_len() {
                        // an unfinished sequence at the end: wait for more
                        None => {
                            self.buf.drain(..good);
                            return out;
                        }
                        Some(bad) => {
                            out.push('\u{FFFD}');
                            self.buf.drain(..good + bad);
                        }
                    }
                }
            }
        }
    }

    /// Whatever is left, lossily.
    pub fn flush(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.buf).into_owned();
        self.buf.clear();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDS: ChatIds = ChatIds {
        message_model: 1,
        content_text: 2,
        content_thinking: 3,
        end_message: 4,
        end_sampling: 5,
        end_of_text: 6,
    };

    fn spell(p: &[Piece]) -> String {
        p.iter()
            .map(|p| match p {
                Piece::Control(s) => (*s).to_string(),
                Piece::Text(t) => t.clone(),
            })
            .collect()
    }

    #[test]
    fn first_turn_carries_system_and_effort_then_user() {
        let p = render_turn(true, Some("Be brief."), Effort::High, "Hi");
        assert_eq!(
            spell(&p),
            "<|message_system|><|content_text|>Be brief.<|end_message|>\
<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
<|message_user|><|content_text|>Hi<|end_message|>"
        );
        assert_eq!(p[2], Piece::Text("Be brief.".into()));
        let p = render_turn(true, None, Effort::None, "Hi");
        assert_eq!(
            spell(&p),
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>\
<|message_user|><|content_text|>Hi<|end_message|>"
        );
    }

    #[test]
    fn later_turns_are_the_user_message_alone() {
        let p = render_turn(false, Some("ignored"), Effort::Max, "again <|end_message|>");
        assert_eq!(p.len(), 4);
        // user text stays one plain piece, control spellings and all
        assert_eq!(p[2], Piece::Text("again <|end_message|>".into()));
        assert_eq!(p[0], Piece::Control(MESSAGE_USER));
    }

    #[test]
    fn effort_names_map_to_the_template_literals() {
        let lit: Vec<&str> = Effort::NAMES
            .iter()
            .map(|n| Effort::parse(n).unwrap().literal())
            .collect();
        assert_eq!(lit, ["0", "0.1", "0.2", "0.7", "0.9", "0.99", "0.99"]);
        assert_eq!(Effort::parse("0.5"), None);
    }

    #[test]
    fn reader_classifies_thinking_and_answer_blocks() {
        let mut r = ReplyReader::new(IDS);
        let seq = [
            (1, true, Kind::Control),
            (3, true, Kind::Control),
            (100, false, Kind::Thinking),
            (4, true, Kind::Control),
            (1, true, Kind::Control),
            (2, true, Kind::Control),
            (101, false, Kind::Answer),
            (102, false, Kind::Answer),
        ];
        for (id, control, want) in seq {
            assert_eq!(r.push(id, control), want, "token {id}");
        }
        assert!(r.in_block());
        assert_eq!(r.closing(), vec![4, 5]);
        assert_eq!(r.push(4, true), Kind::Control);
        assert!(!r.in_block());
        assert_eq!(r.closing(), vec![5]);
        assert!(IDS.is_stop(5) && IDS.is_stop(6) && !IDS.is_stop(4));
    }

    #[test]
    fn reader_marks_tool_names_and_other_blocks_as_other() {
        let mut r = ReplyReader::new(IDS);
        assert_eq!(r.push(1, true), Kind::Control);
        assert_eq!(r.push(200, false), Kind::Other); // a tool name
        assert_eq!(r.push(99, true), Kind::Control); // <|content_invoke_tool_json|>
        assert_eq!(r.push(201, false), Kind::Other);
        assert!(r.in_block());
    }

    #[test]
    fn resolve_names_the_missing_marker() {
        let e = ChatIds::resolve(|s| (s != END_SAMPLING).then_some(7)).unwrap_err();
        assert!(e.contains(END_SAMPLING), "{e}");
    }

    #[test]
    fn the_tools_message_and_a_tool_result_read_as_the_template_writes_them() {
        assert_eq!(
            spell(&tool_declare(
                r#"[{"description":"d","name":"n","parameters":{},"type":"function"}]"#
            )),
            r#"<|message_system|>tool_declare<|content_xml|>[{"description":"d","name":"n","parameters":{},"type":"function"}]<|end_message|>"#
        );
        assert_eq!(
            spell(&tool_message("read", "file body")),
            "<|message_tool|>read<|content_text|>file body<|end_message|>"
        );
    }

    #[test]
    fn a_tool_call_block_sorts_its_arguments_and_quotes_only_names() {
        let args = vec![
            ("path".to_string(), r#""src/a.rs""#.to_string()),
            ("limit".to_string(), "20".to_string()),
            ("Z".to_string(), r#"{"k":[1,2]}"#.to_string()),
        ];
        assert_eq!(
            tool_call_json("read", &args),
            r#"{"name":"read","args":{"Z":{"k":[1,2]},"limit":20,"path":"src/a.rs"}}"#
        );
        assert_eq!(tool_call_json("x", &[]), r#"{"name":"x","args":{}}"#);
        assert_eq!(
            spell(&tool_call_block("x", &[])),
            r#"<|message_model|>x<|content_invoke_tool_json|>{"name":"x","args":{}}<|end_message|>"#
        );
        // a name or key with a quote is escaped as JSON
        assert_eq!(
            tool_call_json("a\"b", &[("k\n".to_string(), "null".to_string())]),
            r#"{"name":"a\"b","args":{"k\n":null}}"#
        );
    }

    #[test]
    fn the_blocks_of_a_reply_and_the_reader_s_header_state() {
        assert_eq!(
            spell(&thinking_block("hm")),
            "<|message_model|><|content_thinking|>hm<|end_message|>"
        );
        assert_eq!(
            spell(&text_block("hi")),
            "<|message_model|><|content_text|>hi<|end_message|>"
        );
        let mut r = ReplyReader::new(IDS);
        assert!(!r.in_header());
        r.push(IDS.message_model, true);
        assert!(r.in_header());
        assert_eq!(r.push(7, false), Kind::Other); // a tool name
        assert!(r.in_header());
        r.push(999, true); // another content marker
        assert!(!r.in_header() && r.in_block());
    }

    #[test]
    fn render_turn_is_unchanged_by_the_new_builders() {
        let p = render_turn(true, Some("sys"), Effort::Low, "hi");
        assert_eq!(
            spell(&p),
            "<|message_system|><|content_text|>sys<|end_message|>\
<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>\
<|message_user|><|content_text|>hi<|end_message|>"
        );
    }

    #[test]
    fn canonical_json_sorts_nests_and_escapes_like_python() {
        use serde_json::json;
        let v = json!({"b":{"z":[1,{"y":null,"a":true}],"a":false},"a":"x"});
        assert_eq!(
            canonical_json(&v),
            r#"{"a":"x","b":{"a":false,"z":[1,{"a":true,"y":null}]}}"#
        );
        // unicode as is, <>&' untouched, controls escaped, 0x7f not
        let s = json!("é€😀 <>&' \"q\" \\ \n\t\r\u{8}\u{c}\u{1}\u{1f}\u{7f}/");
        assert_eq!(
            canonical_json(&s),
            "\"é€😀 <>&' \\\"q\\\" \\\\ \\n\\t\\r\\b\\f\\u0001\\u001f\u{7f}/\""
        );
        // keys sort by code point (uppercase before lowercase, then non-ASCII)
        assert_eq!(
            canonical_json(&json!({"é":1,"b":2,"B":3})),
            r#"{"B":3,"b":2,"é":1}"#
        );
    }

    #[test]
    fn canonical_json_numbers_follow_python_repr() {
        use serde_json::json;
        let v = json!([
            0,
            -7,
            18_446_744_073_709_551_615_u64,
            0.5,
            -1.25,
            1.0,
            100.0,
            1e15,
            1e16,
            1e20,
            1.5e-7,
            0.0001,
            0.00001,
            123_456.789,
            true,
            false,
            null,
            -0.0
        ]);
        assert_eq!(
            canonical_json(&v),
            "[0,-7,18446744073709551615,0.5,-1.25,1.0,100.0,1000000000000000.0,1e+16,\
1e+20,1.5e-07,0.0001,1e-05,123456.789,true,false,null,-0.0]"
        );
    }

    #[test]
    fn canonical_json_does_not_depend_on_insertion_order() {
        use serde_json::{Map, Value};
        let mut a = Map::new();
        a.insert("x".into(), Value::from(1));
        a.insert("m".into(), Value::from(2));
        let mut b = Map::new();
        b.insert("m".into(), Value::from(2));
        b.insert("x".into(), Value::from(1));
        assert_eq!(
            canonical_json(&Value::Object(a)),
            canonical_json(&Value::Object(b))
        );
    }

    #[test]
    fn tool_call_json_value_is_canonical_and_wants_an_object() {
        use serde_json::json;
        assert_eq!(
            tool_call_json_value(
                "read",
                &json!({"path":"a/é.rs","opts":{"b":1,"a":[0.5]},"limit":20})
            )
            .unwrap(),
            r#"{"name":"read","args":{"limit":20,"opts":{"a":[0.5],"b":1},"path":"a/é.rs"}}"#
        );
        assert_eq!(
            tool_call_json_value("x", &json!({})).unwrap(),
            r#"{"name":"x","args":{}}"#
        );
        assert!(tool_call_json_value("x", &json!("{}")).is_err());
        assert!(tool_call_json_value("x", &json!([1])).is_err());
    }

    #[test]
    fn tool_declare_value_applies_the_templates_defaults() {
        use serde_json::json;
        let tools = [
            json!({"type":"function","function":{"name":"read","description":"Read it",
                "parameters":{"type":"object","properties":{"path":{"type":"string"},"n":{"type":"integer"}}}}}),
            json!({"name":"bare"}),
        ];
        assert_eq!(
            spell(&tool_declare_value(&tools).unwrap()),
            concat!(
                "<|message_system|>tool_declare<|content_xml|>",
                r#"[{"description":"Read it","name":"read","parameters":{"properties":{"n":{"type":"integer"},"path":{"type":"string"}},"type":"object"},"type":"function"},"#,
                r#"{"description":"","name":"bare","parameters":{},"type":"function"}]"#,
                "<|end_message|>"
            )
        );
        assert!(tool_specs_json(&[json!({"description":"no name"})]).is_err());
    }

    #[test]
    fn assistant_messages_follow_the_templates_rules() {
        use serde_json::json;
        let call = |n: &str, a: serde_json::Value| (n.to_string(), a);
        let m = |name, r, t, c: &[(String, serde_json::Value)]| {
            spell(&assistant_message(name, r, t, c).unwrap())
        };
        let end = "<|content_model_end_sampling|>";
        assert_eq!(
            m(None, None, Some("hi"), &[]),
            format!("<|message_model|><|content_text|>hi<|end_message|>{end}")
        );
        assert_eq!(
            m(None, Some("hm"), Some("hi"), &[]),
            format!(
                "<|message_model|><|content_thinking|>hm<|end_message|>\
<|message_model|><|content_text|>hi<|end_message|>{end}"
            )
        );
        let c1 = call("read", json!({"path":"a"}));
        let c2 = call("ls", json!({}));
        let c1j = r#"<|message_model|>read<|content_invoke_tool_json|>{"name":"read","args":{"path":"a"}}<|end_message|>"#;
        let c2j = r#"<|message_model|>ls<|content_invoke_tool_json|>{"name":"ls","args":{}}<|end_message|>"#;
        // an empty answer next to a call is skipped
        assert_eq!(
            m(None, None, Some(""), std::slice::from_ref(&c1)),
            format!("{c1j}{end}")
        );
        assert_eq!(
            m(None, None, None, std::slice::from_ref(&c1)),
            format!("{c1j}{end}")
        );
        assert_eq!(
            m(None, None, Some("go"), &[c1.clone(), c2.clone()]),
            format!("<|message_model|><|content_text|>go<|end_message|>{c1j}{c2j}{end}")
        );
        assert_eq!(
            m(None, Some("why"), None, std::slice::from_ref(&c1)),
            format!("<|message_model|><|content_thinking|>why<|end_message|>{c1j}{end}")
        );
        // empty reasoning is skipped; an empty answer with reasoning too
        assert_eq!(
            m(None, Some(""), Some("hi"), &[]),
            m(None, None, Some("hi"), &[])
        );
        assert_eq!(
            m(None, Some("r"), Some(""), &[]),
            format!("<|message_model|><|content_thinking|>r<|end_message|>{end}")
        );
        // an empty answer alone is still written
        assert_eq!(
            m(None, None, Some(""), &[]),
            format!("<|message_model|><|content_text|><|end_message|>{end}")
        );
        // a name follows <|message_model|> in answer blocks and must match the calls
        assert_eq!(
            m(Some("read"), None, Some("x"), std::slice::from_ref(&c1)),
            format!("<|message_model|>read<|content_text|>x<|end_message|>{c1j}{end}")
        );
        assert!(assistant_message(Some("other"), None, None, &[c1]).is_err());
        assert!(assistant_message(None, None, None, &[call("x", json!("{}"))]).is_err());
    }

    #[test]
    fn a_tool_message_without_a_name_has_a_bare_header() {
        assert_eq!(
            spell(&tool_message("", "out")),
            "<|message_tool|><|content_text|>out<|end_message|>"
        );
    }

    #[test]
    fn utf8_buf_waits_for_whole_characters() {
        let mut b = Utf8Buf::default();
        let e = "é".as_bytes();
        assert_eq!(b.push(&[b'a', e[0]]), "a");
        assert_eq!(b.push(&e[1..]), "é");
        assert_eq!(b.push(&[0xff, b'x']), "\u{FFFD}x");
        assert_eq!(b.push(&[0xe6]), "");
        assert_eq!(b.flush(), "\u{FFFD}");
    }
}
