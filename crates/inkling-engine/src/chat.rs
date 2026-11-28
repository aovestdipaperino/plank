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
/// array of the tool specs.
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

/// A tool result: the tool's name in the header, then the text.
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

/// A reasoning block of the model's reply.
#[must_use]
pub fn thinking_block(text: &str) -> Vec<Piece> {
    model_block(CONTENT_THINKING, text)
}

/// An answer block of the model's reply.
#[must_use]
pub fn text_block(text: &str) -> Vec<Piece> {
    model_block(CONTENT_TEXT, text)
}

/// The JSON of a tool call, as the template writes it:
/// `{"name":NAME,"args":{K:V,...}}`. `NAME` and each `K` are JSON-quoted;
/// each `V` is already-rendered JSON text, written verbatim. The pairs are
/// sorted by key in byte order.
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
