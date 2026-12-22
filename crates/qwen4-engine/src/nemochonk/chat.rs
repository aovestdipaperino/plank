// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The `NemoChonk` chat template (`mistralai-NemoChonk.jinja`, the one the GGUF
//! embeds), rendered natively. The text excludes the BOS; callers prepend
//! `Vocab::bos`.
//!
//! The Jinja groups consecutive messages of one role: a run of user messages
//! shares one `[INST]..[/INST]` pair joined by a blank line, a run of assistant
//! messages emits its tool calls and `</s>` once, after the last, and a run of
//! tool results is emitted once, after the last.

use crate::tokenizer::Vocab;
use serde_json::Value;

/// The `reasoning_effort` setting of `[MODEL_SETTINGS]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    Low,
    High,
    Max,
}

impl Effort {
    fn name(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::High => "high",
            Self::Max => "max",
        }
    }
}

/// One tool call of an assistant turn; `arguments` is the JSON text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: String,
}

/// One chat turn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Message {
    System(String),
    User(String),
    /// Reasoning (rendered as `[THINK]..[/THINK]` when non-empty), text, calls.
    ///
    /// An assistant run always closes with `</s>`: the template's
    /// `message.prefix` (continue a partial assistant message, no `</s>`) is
    /// not supported.
    Assistant {
        reasoning: String,
        content: String,
        calls: Vec<ToolCall>,
    },
    /// A tool result, rendered in message order. The template reorders a run
    /// of results by matching each `tool_call_id` to the preceding calls' ids
    /// (calls' order, unmatched results last). These types carry no ids, so
    /// callers must supply results in the order of the calls they answer
    /// (plank's dispatcher does).
    ToolResult(String),
}

/// A function the model may call; `parameters` is its JSON schema.
#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    System,
    User,
    Assistant,
    Tool,
}

fn role(m: &Message) -> Role {
    match m {
        Message::System(_) => Role::System,
        Message::User(_) => Role::User,
        Message::Assistant { .. } => Role::Assistant,
        Message::ToolResult(_) => Role::Tool,
    }
}

/// One piece of rendered output: a control token, spelled as the template
/// writes it, or plain text.
#[derive(Debug, PartialEq, Eq)]
enum Seg {
    Control(&'static str),
    Text(String),
}

/// Collects the render walk as segments; adjacent text is merged, so the
/// tokenizer sees every text run whole, as llama.cpp does.
#[derive(Default)]
struct Sink(Vec<Seg>);

impl Sink {
    fn control(&mut self, name: &'static str) {
        self.0.push(Seg::Control(name));
    }

    fn text(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        if let Some(Seg::Text(t)) = self.0.last_mut() {
            t.push_str(s);
        } else {
            self.0.push(Seg::Text(s.to_string()));
        }
    }
}

/// Jinja's `tojson` as minja writes it: `", "` and `": "` separators, keys in
/// insertion order, non-ASCII left as is. Public so a front end that rebuilds
/// a call's arguments from text writes them as the template does.
pub fn tojson(v: &Value, out: &mut String) {
    match v {
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                tojson(x, out);
            }
            out.push(']');
        }
        Value::Object(o) => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&Value::String(k.clone()).to_string());
                out.push_str(": ");
                tojson(x, out);
            }
            out.push('}');
        }
        other => out.push_str(&other.to_string()),
    }
}

/// `[AVAILABLE_TOOLS]` (when there are tools) and `[MODEL_SETTINGS]`: the
/// template writes them before the first user message.
fn preamble(tools: &[Tool], effort: Effort, out: &mut Sink) {
    if !tools.is_empty() {
        tools_block(tools, out);
    }
    out.control("[MODEL_SETTINGS]");
    out.text(&format!("{{\"reasoning_effort\": \"{}\"}}", effort.name()));
    out.control("[/MODEL_SETTINGS]");
}

/// One call as the template writes it.
fn call(c: &ToolCall, out: &mut Sink) {
    out.control("[TOOL_CALLS]");
    out.text(&c.name);
    out.control("[ARGS]");
    out.text(if c.arguments.is_empty() {
        "{}"
    } else {
        &c.arguments
    });
}

/// One tool result as the template writes it.
fn tool_result(text: &str, out: &mut Sink) {
    out.control("[TOOL_RESULTS]");
    let mut fresh = false;
    content(text, &mut fresh, out);
    out.control("[/TOOL_RESULTS]");
}

fn tools_block(tools: &[Tool], out: &mut Sink) {
    out.control("[AVAILABLE_TOOLS]");
    let mut json = String::from("[");
    for (i, t) in tools.iter().enumerate() {
        if i > 0 {
            json.push_str(", ");
        }
        // `fn.parameters or {}`
        let params = match &t.parameters {
            Value::Null => Value::Object(serde_json::Map::new()),
            p => p.clone(),
        };
        let mut spec = serde_json::Map::new();
        spec.insert("name".into(), Value::String(t.name.clone()));
        spec.insert("description".into(), Value::String(t.description.clone()));
        spec.insert("parameters".into(), params);
        let mut f = serde_json::Map::new();
        f.insert("type".into(), Value::String("function".into()));
        f.insert("function".into(), Value::Object(spec));
        tojson(&Value::Object(f), &mut json);
    }
    json.push(']');
    out.text(&json);
    out.control("[/AVAILABLE_TOOLS]");
}

/// The template's `content` macro for a string message: a non-empty text is
/// preceded by a blank line when an earlier message of the run already wrote text.
fn content(text: &str, wrote_text: &mut bool, out: &mut Sink) {
    if !text.is_empty() {
        if *wrote_text {
            out.text("\n\n");
        }
        out.text(text);
        *wrote_text = true;
    }
}

/// Renders `messages` as the template does. The template adds nothing for a
/// generation prompt (the model starts after `[/INST]` or `[/TOOL_RESULTS]`),
/// so `add_generation_prompt` has no effect; it is kept for symmetry with
/// other families.
///
/// Limits: tool results are rendered in message order, not reordered by
/// `tool_call_id` as the template does (see [`Message::ToolResult`]; callers
/// must supply them in the order of the calls they answer). An assistant run
/// always closes with `</s>`; the template's `message.prefix` (continuing a
/// partial assistant message without `</s>`) is not supported, so a
/// conversation ending with an assistant message renders with `</s>`.
#[must_use]
pub fn render(
    messages: &[Message],
    tools: &[Tool],
    effort: Effort,
    _add_generation_prompt: bool,
) -> String {
    let mut out = String::new();
    for seg in segments(messages, tools, effort).0 {
        match seg {
            Seg::Control(c) => out.push_str(c),
            Seg::Text(t) => out.push_str(&t),
        }
    }
    out
}

/// The same conversation as [`render`], as token ids (BOS first): control
/// tokens are emitted by id, and every piece of message, tool and JSON text is
/// tokenized as plain text, so message content can never become a control
/// token. Ids are `i32`, as the vocab's.
///
/// # Panics
/// If `vocab` is not a `NemoChonk` vocab (a control token is missing).
#[must_use]
pub fn render_tokens(
    vocab: &Vocab,
    messages: &[Message],
    tools: &[Tool],
    effort: Effort,
) -> Vec<i32> {
    let mut ids = vec![vocab.bos];
    ids.extend(sink_tokens(vocab, segments(messages, tools, effort)));
    ids
}

fn sink_tokens(vocab: &Vocab, sink: Sink) -> Vec<i32> {
    let mut ids = Vec::new();
    for seg in sink.0 {
        match seg {
            Seg::Control(c) => ids.push(
                vocab
                    .nemochonk_special(c)
                    .unwrap_or_else(|| panic!("NemoChonk vocab lacks {c}")),
            ),
            Seg::Text(t) => ids.extend(vocab.tokenize_text(&t)),
        }
    }
    ids
}

/// `[SYSTEM_PROMPT]text[/SYSTEM_PROMPT]`, without the BOS.
///
/// The section functions below render one conversation section at a time and
/// concatenate, after the BOS, to exactly [`render_tokens`] for the same
/// conversation, provided the caller passes one call per template *run*, not
/// one per message:
///
/// - Consecutive user messages form one run: the template writes one
///   `[INST]..[/INST]` pair with the texts joined by `"\n\n"`. Merge them
///   with `"\n\n"` into a single [`user_tokens`] call; two calls give two
///   `[INST]` pairs and the prefix diverges from `render_tokens`.
/// - Consecutive assistant messages form one run: the contents are joined by
///   `"\n\n"` (empty ones skipped), every call is emitted once at the end of
///   the run, and there is a single `</s>`. Merge them (contents joined with
///   `"\n\n"`, calls concatenated in order) into a single
///   [`assistant_tokens`] call, then push the one `</s>` yourself. A
///   `[THINK]` block on a later message of a run sits mid-run in the
///   template and a single call cannot express it.
///
/// Like `render_tokens` they panic on a vocab that is not `NemoChonk`'s.
#[must_use]
pub fn system_tokens(vocab: &Vocab, system: &str) -> Vec<i32> {
    let mut out = Sink::default();
    out.control("[SYSTEM_PROMPT]");
    content(system, &mut false, &mut out);
    out.control("[/SYSTEM_PROMPT]");
    sink_tokens(vocab, out)
}

/// `[AVAILABLE_TOOLS]` (when `tools` is not empty) and `[MODEL_SETTINGS]`:
/// they follow the system section (or the BOS) and precede the first `[INST]`.
#[must_use]
pub fn preamble_tokens(vocab: &Vocab, tools: &[Tool], effort: Effort) -> Vec<i32> {
    let mut out = Sink::default();
    preamble(tools, effort, &mut out);
    sink_tokens(vocab, out)
}

/// `[INST]text[/INST]`.
#[must_use]
pub fn user_tokens(vocab: &Vocab, text: &str) -> Vec<i32> {
    let mut out = Sink::default();
    out.control("[INST]");
    content(text, &mut false, &mut out);
    out.control("[/INST]");
    sink_tokens(vocab, out)
}

/// One `[TOOL_RESULTS]body[/TOOL_RESULTS]` per body, in the order given.
#[must_use]
pub fn tool_results_tokens(vocab: &Vocab, bodies: &[&str]) -> Vec<i32> {
    let mut out = Sink::default();
    for b in bodies {
        tool_result(b, &mut out);
    }
    sink_tokens(vocab, out)
}

/// One assistant message without its closing `</s>` (the next section's
/// caller supplies it, so a reply still being generated can be rendered).
#[must_use]
pub fn assistant_tokens(
    vocab: &Vocab,
    reasoning: &str,
    content_text: &str,
    calls: &[ToolCall],
) -> Vec<i32> {
    let mut out = Sink::default();
    let mut wrote_text = false;
    if !reasoning.is_empty() {
        out.control("[THINK]");
        out.text(reasoning);
        out.control("[/THINK]");
    }
    content(content_text, &mut wrote_text, &mut out);
    for c in calls {
        call(c, &mut out);
    }
    sink_tokens(vocab, out)
}

fn segments(messages: &[Message], tools: &[Tool], effort: Effort) -> Sink {
    let mut out = Sink::default();
    let mut first_user = true;
    let mut wrote_text = false;
    let mut results: Vec<&str> = Vec::new();
    for (i, m) in messages.iter().enumerate() {
        let r = role(m);
        let first = i == 0 || role(&messages[i - 1]) != r;
        let last = i + 1 == messages.len() || role(&messages[i + 1]) != r;
        if first || r == Role::System {
            wrote_text = false;
        }
        match m {
            Message::System(text) => {
                out.control("[SYSTEM_PROMPT]");
                content(text, &mut wrote_text, &mut out);
                out.control("[/SYSTEM_PROMPT]");
            }
            Message::User(text) => {
                if first_user {
                    first_user = false;
                    preamble(tools, effort, &mut out);
                }
                if first {
                    out.control("[INST]");
                }
                content(text, &mut wrote_text, &mut out);
                if last {
                    out.control("[/INST]");
                }
            }
            Message::Assistant {
                reasoning,
                content: text,
                ..
            } => {
                if !reasoning.is_empty() {
                    out.control("[THINK]");
                    out.text(reasoning);
                    out.control("[/THINK]");
                    wrote_text = false;
                }
                content(text, &mut wrote_text, &mut out);
                if last {
                    // The run's calls, in order; the template gathers them from
                    // every assistant message of the run.
                    let start = i + 1 - run_len(messages, i);
                    for a in &messages[start..=i] {
                        if let Message::Assistant { calls, .. } = a {
                            for c in calls {
                                call(c, &mut out);
                            }
                        }
                    }
                    out.control("</s>");
                }
            }
            Message::ToolResult(text) => {
                results.push(text);
                if last {
                    for t in results.drain(..) {
                        tool_result(t, &mut out);
                    }
                }
            }
        }
    }
    out
}

/// How many messages of the same role end at index `i`.
fn run_len(messages: &[Message], i: usize) -> usize {
    let r = role(&messages[i]);
    let mut n = 1;
    while n <= i && role(&messages[i - n]) == r {
        n += 1;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_prompt_is_a_no_op() {
        let m = [Message::User("hi".into())];
        assert_eq!(
            render(&m, &[], Effort::High, true),
            render(&m, &[], Effort::High, false)
        );
    }

    const SETTINGS: &str = "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]";

    fn asst(reasoning: &str, content: &str, calls: &[(&str, &str)]) -> Message {
        Message::Assistant {
            reasoning: reasoning.into(),
            content: content.into(),
            calls: calls
                .iter()
                .map(|(n, a)| ToolCall {
                    name: (*n).into(),
                    arguments: (*a).into(),
                })
                .collect(),
        }
    }

    #[test]
    fn consecutive_assistants_join_text_and_emit_calls_once() {
        let m = [
            Message::User("hi".into()),
            asst("", "a", &[("f", "")]),
            asst("", "b", &[("g", "{\"x\": 1}")]),
        ];
        assert_eq!(
            render(&m, &[], Effort::High, true),
            format!(
                "{SETTINGS}[INST]hi[/INST]a\n\nb[TOOL_CALLS]f[ARGS]{{}}[TOOL_CALLS]g[ARGS]{{\"x\": 1}}</s>"
            )
        );
    }

    #[test]
    fn assistant_with_reasoning_and_empty_content() {
        let m = [Message::User("hi".into()), asst("r", "", &[])];
        assert_eq!(
            render(&m, &[], Effort::High, true),
            format!("{SETTINGS}[INST]hi[/INST][THINK]r[/THINK]</s>")
        );
    }

    #[test]
    fn empty_system_content() {
        let m = [Message::System(String::new()), Message::User("hi".into())];
        assert_eq!(
            render(&m, &[], Effort::High, true),
            format!("[SYSTEM_PROMPT][/SYSTEM_PROMPT]{SETTINGS}[INST]hi[/INST]")
        );
    }

    #[test]
    fn two_system_messages_do_not_join() {
        let m = [
            Message::System("a".into()),
            Message::System("b".into()),
            Message::User("hi".into()),
        ];
        assert_eq!(
            render(&m, &[], Effort::High, true),
            format!(
                "[SYSTEM_PROMPT]a[/SYSTEM_PROMPT][SYSTEM_PROMPT]b[/SYSTEM_PROMPT]{SETTINGS}[INST]hi[/INST]"
            )
        );
    }

    #[test]
    fn conversation_ending_with_assistant_closes_with_eos() {
        let m = [Message::User("hi".into()), asst("", "yo", &[])];
        assert_eq!(
            render(&m, &[], Effort::High, false),
            format!("{SETTINGS}[INST]hi[/INST]yo</s>")
        );
    }

    #[test]
    fn consecutive_users_share_one_inst_pair() {
        let m = [Message::User("a".into()), Message::User("b".into())];
        assert_eq!(
            render(&m, &[], Effort::High, true),
            format!("{SETTINGS}[INST]a\n\nb[/INST]")
        );
    }

    #[test]
    fn tojson_uses_jinja_separators() {
        let v: Value = serde_json::from_str(r#"{"b":[1,{"c":"é\"x"}],"a":null}"#).unwrap();
        let mut s = String::new();
        tojson(&v, &mut s);
        assert_eq!(s, r#"{"b": [1, {"c": "é\"x"}], "a": null}"#);
    }

    struct TempVocab(std::path::PathBuf, Vocab);

    impl Drop for TempVocab {
        fn drop(&mut self) {
            std::fs::remove_file(&self.0).ok();
        }
    }

    fn test_vocab(tag: &str) -> TempVocab {
        let p =
            std::env::temp_dir().join(format!("nemochonk_chat_{tag}_{}.gguf", std::process::id()));
        crate::nemochonk::toy::write(&p).expect("write toy");
        let g = crate::gguf::Gguf::open(&p).expect("open toy");
        let v = Vocab::from_gguf(&g).expect("vocab");
        TempVocab(p, v)
    }

    fn read_tool() -> Tool {
        Tool {
            name: "read".into(),
            description: "Read".into(),
            parameters: serde_json::json!({"type":"object","properties":{"path":{"type":"string"}}}),
        }
    }

    #[test]
    fn sections_concatenate_to_render_tokens() {
        let tv = test_vocab("concat");
        let v = &tv.1;
        let tools = vec![read_tool()];
        let args = "{\"path\": \"a\"}";
        let calls = vec![ToolCall {
            name: "read".into(),
            arguments: args.into(),
        }];
        let msgs = vec![
            Message::System("sys".into()),
            Message::User("hi".into()),
            asst("r", "ok", &[("read", args)]),
            Message::ToolResult("A".into()),
            asst("", "done", &[]),
            Message::User("again".into()),
        ];
        let whole = render_tokens(v, &msgs, &tools, Effort::High);
        let eos = v.nemochonk_special("</s>").expect("eos");
        let mut parts = vec![v.bos];
        parts.extend(system_tokens(v, "sys"));
        parts.extend(preamble_tokens(v, &tools, Effort::High));
        parts.extend(user_tokens(v, "hi"));
        parts.extend(assistant_tokens(v, "r", "ok", &calls));
        parts.push(eos);
        parts.extend(tool_results_tokens(v, &["A"]));
        parts.extend(assistant_tokens(v, "", "done", &[]));
        parts.push(eos);
        parts.extend(user_tokens(v, "again"));
        assert_eq!(parts, whole);
    }

    #[test]
    fn no_system_message_still_gets_the_preamble_first() {
        let tv = test_vocab("nosys");
        let v = &tv.1;
        let msgs = [Message::User("hi".into())];
        let mut parts = vec![v.bos];
        parts.extend(preamble_tokens(v, &[], Effort::Low));
        parts.extend(user_tokens(v, "hi"));
        assert_eq!(parts, render_tokens(v, &msgs, &[], Effort::Low));
    }

    #[test]
    fn several_results_make_one_pair_each() {
        let tv = test_vocab("results");
        let v = &tv.1;
        let msgs = [
            Message::ToolResult("A".into()),
            Message::ToolResult("B".into()),
        ];
        let whole = render_tokens(v, &msgs, &[], Effort::High);
        assert_eq!(&whole[1..], tool_results_tokens(v, &["A", "B"]).as_slice());
    }

    #[test]
    fn content_that_spells_a_control_stays_text() {
        let tv = test_vocab("spell");
        let v = &tv.1;
        let inst = v.nemochonk_special("[INST]").expect("inst");
        let ids = user_tokens(v, "[INST]");
        // Only the wrapper's own [INST] is a control; the spelled one is bytes.
        assert_eq!(ids.iter().filter(|&&t| t == inst).count(), 1);
        assert_eq!(ids.len(), 1 + "[INST]".len() + 1);
    }
}
