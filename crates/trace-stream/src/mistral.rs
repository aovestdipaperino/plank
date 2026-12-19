// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Incremental parser for the Mistral-family tool-call syntax.
//!
//! The model writes `[TOOL_CALLS]NAME[ARGS]{json-object}`, repeating the whole
//! stanza for each further call. The object is located by brace balance that
//! respects JSON strings and escapes, then read by a small strict JSON reader
//! (this crate takes no `serde_json` dependency). Each top-level key becomes
//! one [`ToolArg`]: a string value is unescaped and typed as a string, any
//! other value keeps its raw JSON text. Shares [`ToolCall`]/[`ToolArg`] and
//! the state enum with [`crate::call`], as the other dialect parsers do.

use crate::call::{ParseState, ToolArg, ToolCall};

pub const START: &[u8] = b"[TOOL_CALLS]";
pub const ARGS: &[u8] = b"[ARGS]";

/// Deepest nesting of arrays and objects the value reader accepts.
const MAX_DEPTH: usize = 64;

/// Incremental parser for one or more Mistral tool-call stanzas.
///
/// Fed bytes *starting at* `[TOOL_CALLS]` (the renderer detects the opener)
/// and re-derives its result from the accumulated buffer on every
/// [`feed`](Self::feed), so a stream split at any byte boundary parses
/// identically to one fed whole.
#[derive(Debug, Default)]
pub struct MistralParser {
    state: ParseState,
    raw: Vec<u8>,
    /// Offset in `raw` where the stanza not yet folded into `calls` starts.
    stanza_start: usize,
    calls: Vec<ToolCall>,
    error: Option<String>,
    /// Set once a stanza closes, while it is still open whether another
    /// `[TOOL_CALLS]` follows.
    after_call: bool,
    /// Set once the run can never produce more calls.
    finished: bool,
}

enum Stanza {
    /// More bytes are needed; the flag is true once inside the JSON object.
    Incomplete {
        name: Option<String>,
        in_json: bool,
    },
    /// A whole stanza and the number of bytes it consumed.
    Complete(ToolCall, usize),
    Malformed(String),
}

impl MistralParser {
    /// A parser waiting for the first byte.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Parser progress. [`ParseState::ParamValue`] while inside the JSON
    /// object, so a literal `</think>` there stays payload.
    #[must_use]
    pub fn state(&self) -> ParseState {
        self.state
    }

    /// The parsed calls, in stream order.
    #[must_use]
    pub fn calls(&self) -> &[ToolCall] {
        &self.calls
    }

    /// The error message, once [`ParseState::Error`] is reached.
    #[must_use]
    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    /// Raw bytes fed so far, for diagnostics.
    #[must_use]
    pub fn raw(&self) -> &[u8] {
        &self.raw
    }

    /// Snapshot of the call being streamed: its name (no arguments yet) once
    /// `[ARGS]` follows it. Owned, as [`crate::flint::FlintParser`]'s is.
    #[must_use]
    pub fn pending_call(&self) -> Option<ToolCall> {
        if self.after_call || self.finished {
            return None;
        }
        match parse_stanza(&self.raw[self.stanza_start..]) {
            Stanza::Incomplete {
                name: Some(name), ..
            } => Some(ToolCall {
                name,
                args: Vec::new(),
            }),
            _ => None,
        }
    }

    /// True after a stanza closed, while another may still follow.
    #[must_use]
    pub fn awaits_another_stanza(&self) -> bool {
        self.after_call && !self.finished
    }

    /// Resets to a fresh parser, discarding all results.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Feeds streamed bytes. Safe to call a byte at a time; a no-op once
    /// [`ParseState::Error`] or the run has finished.
    pub fn feed(&mut self, bytes: impl AsRef<[u8]>) {
        if matches!(self.state, ParseState::Error) || self.finished {
            return;
        }
        self.raw.extend_from_slice(bytes.as_ref());
        self.advance();
    }

    /// Marks the generation finished: a stanza still open can never complete,
    /// so it is reported as an error rather than left waiting.
    pub fn finish(&mut self) {
        if self.finished || matches!(self.state, ParseState::Error) {
            return;
        }
        self.finished = true;
        let rest = &self.raw[self.stanza_start..];
        let pending = !rest.iter().all(u8::is_ascii_whitespace);
        if pending && !self.after_call {
            let msg = match parse_stanza(rest) {
                Stanza::Malformed(m) => m,
                _ => "unclosed tool call".to_owned(),
            };
            self.fail(msg);
        } else if !self.calls.is_empty() {
            self.state = ParseState::Done;
        }
    }

    fn fail(&mut self, msg: String) {
        self.state = ParseState::Error;
        self.error = Some(msg);
    }

    fn advance(&mut self) {
        loop {
            let rest = &self.raw[self.stanza_start..];
            if self.after_call {
                let skip = rest.iter().take_while(|b| b.is_ascii_whitespace()).count();
                let tail = &rest[skip..];
                if tail.is_empty() || is_partial_prefix(tail, START) {
                    return;
                }
                if !tail.starts_with(START) {
                    // Text after the calls ends the run; the renderer owns it.
                    self.after_call = false;
                    self.finished = true;
                    self.state = ParseState::Done;
                    return;
                }
                self.stanza_start += skip;
                self.after_call = false;
                continue;
            }
            match parse_stanza(rest) {
                Stanza::Incomplete { in_json, .. } => {
                    self.state = if in_json {
                        ParseState::ParamValue
                    } else {
                        ParseState::Structural
                    };
                    return;
                }
                Stanza::Malformed(m) => {
                    self.fail(m);
                    return;
                }
                Stanza::Complete(call, used) => {
                    self.calls.push(call);
                    self.stanza_start += used;
                    self.after_call = true;
                    self.state = ParseState::Done;
                }
            }
        }
    }
}

/// Whether `s` is a non-empty proper prefix of `pat`.
fn is_partial_prefix(s: &[u8], pat: &[u8]) -> bool {
    !s.is_empty() && s.len() < pat.len() && pat.starts_with(s)
}

fn is_name_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'-')
}

/// Parses one stanza from the start of `s`, which begins at `[TOOL_CALLS]`.
fn parse_stanza(s: &[u8]) -> Stanza {
    let wait = |name: Option<String>, in_json: bool| Stanza::Incomplete { name, in_json };
    if !s.starts_with(START) {
        return if START.starts_with(s) {
            wait(None, false)
        } else {
            Stanza::Malformed("expected [TOOL_CALLS]".to_owned())
        };
    }
    let body = &s[START.len()..];
    let name_len = body.iter().take_while(|&&b| is_name_byte(b)).count();
    let after = &body[name_len..];
    if after.is_empty() {
        return wait(None, false);
    }
    if !after.starts_with(ARGS) {
        if is_partial_prefix(after, ARGS) {
            return wait(None, false);
        }
        return Stanza::Malformed("bad tool name".to_owned());
    }
    if name_len == 0 {
        return Stanza::Malformed("bad tool name".to_owned());
    }
    let name = String::from_utf8_lossy(&body[..name_len]).into_owned();
    let json = &after[ARGS.len()..];
    let lead = json.iter().take_while(|b| b.is_ascii_whitespace()).count();
    let obj = &json[lead..];
    match obj.first() {
        None => return wait(Some(name), false),
        Some(b'{') => {}
        Some(_) => return Stanza::Malformed("tool arguments are not a JSON object".to_owned()),
    }
    let Some(end) = object_end(obj) else {
        return wait(Some(name), true);
    };
    match parse_object(&obj[..end]) {
        Ok(args) => Stanza::Complete(
            ToolCall { name, args },
            START.len() + name_len + ARGS.len() + lead + end,
        ),
        Err(m) => Stanza::Malformed(m),
    }
}

/// Length of the object at the start of `s` (which begins with `{`), by brace
/// balance that skips strings and their escapes; `None` while unclosed.
fn object_end(s: &[u8]) -> Option<usize> {
    let (mut depth, mut in_str, mut esc) = (0usize, false, false);
    for (i, &b) in s.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
    }
    None
}

fn skip_ws(s: &[u8], mut i: usize) -> usize {
    while i < s.len() && s[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

/// Reads a whole JSON object into one argument per top-level key.
fn parse_object(s: &[u8]) -> Result<Vec<ToolArg>, String> {
    let bad = |what: &str| format!("malformed tool arguments: {what}");
    let mut args: Vec<ToolArg> = Vec::new();
    let mut i = skip_ws(s, 1);
    if s.get(i) == Some(&b'}') {
        return Ok(args);
    }
    loop {
        if s.get(i) != Some(&b'"') {
            return Err(bad("expected a key"));
        }
        let (key, next) = read_string(s, i)?;
        i = skip_ws(s, next);
        if s.get(i) != Some(&b':') {
            return Err(bad("expected ':'"));
        }
        i = skip_ws(s, i + 1);
        let end = skip_value(s, i, 0)?;
        if args.iter().any(|a| a.name == key) {
            return Err(format!("argument {key} given twice"));
        }
        if s[i] == b'"' {
            let (value, _) = read_string(s, i)?;
            args.push(ToolArg {
                name: key,
                value,
                is_string: true,
            });
        } else {
            args.push(ToolArg {
                name: key,
                value: String::from_utf8_lossy(&s[i..end]).into_owned(),
                is_string: false,
            });
        }
        i = skip_ws(s, end);
        match s.get(i) {
            Some(b',') => i = skip_ws(s, i + 1),
            Some(b'}') if i + 1 == s.len() => return Ok(args),
            _ => return Err(bad("expected ',' or '}'")),
        }
    }
}

/// Index just past the JSON value starting at `i`, validating it.
fn skip_value(s: &[u8], i: usize, depth: usize) -> Result<usize, String> {
    let bad = |what: &str| format!("malformed tool arguments: {what}");
    if depth > MAX_DEPTH {
        return Err(bad("nested too deep"));
    }
    match s.get(i) {
        Some(b'"') => read_string(s, i).map(|(_, n)| n),
        Some(b'{') => {
            let mut j = skip_ws(s, i + 1);
            if s.get(j) == Some(&b'}') {
                return Ok(j + 1);
            }
            loop {
                if s.get(j) != Some(&b'"') {
                    return Err(bad("expected a key"));
                }
                j = skip_ws(s, read_string(s, j)?.1);
                if s.get(j) != Some(&b':') {
                    return Err(bad("expected ':'"));
                }
                j = skip_ws(s, skip_value(s, skip_ws(s, j + 1), depth + 1)?);
                match s.get(j) {
                    Some(b',') => j = skip_ws(s, j + 1),
                    Some(b'}') => return Ok(j + 1),
                    _ => return Err(bad("expected ',' or '}'")),
                }
            }
        }
        Some(b'[') => {
            let mut j = skip_ws(s, i + 1);
            if s.get(j) == Some(&b']') {
                return Ok(j + 1);
            }
            loop {
                j = skip_ws(s, skip_value(s, j, depth + 1)?);
                match s.get(j) {
                    Some(b',') => j = skip_ws(s, j + 1),
                    Some(b']') => return Ok(j + 1),
                    _ => return Err(bad("expected ',' or ']'")),
                }
            }
        }
        Some(b't') if s[i..].starts_with(b"true") => Ok(i + 4),
        Some(b'f') if s[i..].starts_with(b"false") => Ok(i + 5),
        Some(b'n') if s[i..].starts_with(b"null") => Ok(i + 4),
        Some(b'-' | b'0'..=b'9') => skip_number(s, i),
        _ => Err(bad("expected a value")),
    }
}

fn skip_number(s: &[u8], mut i: usize) -> Result<usize, String> {
    let bad = || "malformed tool arguments: bad number".to_owned();
    let digits = |s: &[u8], mut i: usize| {
        let start = i;
        while i < s.len() && s[i].is_ascii_digit() {
            i += 1;
        }
        (i, i > start)
    };
    if s.get(i) == Some(&b'-') {
        i += 1;
    }
    if s.get(i) == Some(&b'0') {
        i += 1;
    } else {
        let (n, ok) = digits(s, i);
        if !ok {
            return Err(bad());
        }
        i = n;
    }
    if s.get(i) == Some(&b'.') {
        let (n, ok) = digits(s, i + 1);
        if !ok {
            return Err(bad());
        }
        i = n;
    }
    if matches!(s.get(i), Some(b'e' | b'E')) {
        i += 1;
        if matches!(s.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        let (n, ok) = digits(s, i);
        if !ok {
            return Err(bad());
        }
        i = n;
    }
    Ok(i)
}

fn hex4(s: &[u8], at: usize) -> Option<u32> {
    let h = s.get(at..at + 4)?;
    u32::from_str_radix(std::str::from_utf8(h).ok()?, 16).ok()
}

/// Reads the JSON string at `i` (a `"`), returning its text and the index
/// just past the closing quote.
fn read_string(src: &[u8], at: usize) -> Result<(String, usize), String> {
    let bad = |what: &str| format!("malformed tool arguments: {what}");
    let mut out: Vec<u8> = Vec::new();
    let mut pos = at + 1;
    loop {
        let Some(&byte) = src.get(pos) else {
            return Err(bad("unterminated string"));
        };
        match byte {
            b'"' => {
                let text = String::from_utf8(out).map_err(|_| bad("invalid UTF-8"))?;
                return Ok((text, pos + 1));
            }
            b'\\' => {
                let Some(&esc) = src.get(pos + 1) else {
                    return Err(bad("unterminated string"));
                };
                pos += 2;
                let simple = match esc {
                    b'"' | b'\\' | b'/' => Some(esc),
                    b'b' => Some(8),
                    b'f' => Some(12),
                    b'n' => Some(b'\n'),
                    b'r' => Some(b'\r'),
                    b't' => Some(b'\t'),
                    _ => None,
                };
                if let Some(ch1) = simple {
                    out.push(ch1);
                    continue;
                }
                if esc != b'u' {
                    return Err(bad("bad escape"));
                }
                let mut cp = hex4(src, pos).ok_or_else(|| bad("bad \\u escape"))?;
                pos += 4;
                if (0xD800..0xDC00).contains(&cp) {
                    let low = (src.get(pos) == Some(&b'\\') && src.get(pos + 1) == Some(&b'u'))
                        .then(|| hex4(src, pos + 2))
                        .flatten()
                        .filter(|low| (0xDC00..0xE000).contains(low))
                        .ok_or_else(|| bad("lone surrogate"))?;
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                    pos += 6;
                }
                let ch = char::from_u32(cp).ok_or_else(|| bad("lone surrogate"))?;
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
            0..=0x1f => return Err(bad("control character in string")),
            _ => {
                out.push(byte);
                pos += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed_all(s: &str) -> MistralParser {
        let mut p = MistralParser::new();
        p.feed(s);
        p.finish();
        p
    }

    const TWO: &str = "[TOOL_CALLS]a[ARGS]{}[TOOL_CALLS]b[ARGS]{\"x\":1}";

    #[test]
    fn one_call_parses() {
        let p = feed_all(r#"[TOOL_CALLS]read_file[ARGS]{"path": "a.rs", "limit": 5}"#);
        assert_eq!(p.state(), ParseState::Done);
        let c = &p.calls()[0];
        assert_eq!(c.name, "read_file");
        assert_eq!(c.args[0].name, "path");
        assert_eq!(c.args[0].value, "a.rs");
        assert!(c.args[0].is_string);
        assert_eq!(c.args[1].value, "5");
        assert!(!c.args[1].is_string);
    }

    #[test]
    fn two_calls_in_a_row() {
        let p = feed_all(TWO);
        assert_eq!(p.state(), ParseState::Done);
        assert_eq!(p.calls().len(), 2);
        assert_eq!(p.calls()[0].name, "a");
        assert!(p.calls()[0].args.is_empty());
        assert_eq!(p.calls()[1].arg_value("x"), Some("1"));
    }

    #[test]
    fn braces_inside_strings_do_not_close() {
        let p = feed_all(r#"[TOOL_CALLS]a[ARGS]{"s": "}{\"", "t": "[TOOL_CALLS]b[ARGS]{}"}"#);
        assert_eq!(p.state(), ParseState::Done, "{:?}", p.error());
        assert_eq!(p.calls().len(), 1);
        assert_eq!(p.calls()[0].arg_value("s"), Some("}{\""));
        assert_eq!(p.calls()[0].arg_value("t"), Some("[TOOL_CALLS]b[ARGS]{}"));
    }

    #[test]
    fn byte_by_byte_feed_matches_whole_feed() {
        let whole = feed_all(TWO);
        let mut p = MistralParser::new();
        for b in TWO.bytes() {
            p.feed([b]);
        }
        p.finish();
        assert_eq!(p.calls(), whole.calls());
        assert_eq!(p.state(), whole.state());
    }

    #[test]
    fn awaits_another_stanza_after_a_complete_object() {
        let mut p = MistralParser::new();
        p.feed("[TOOL_CALLS]a[ARGS]{}");
        assert!(p.awaits_another_stanza());
        p.finish();
        assert!(!p.awaits_another_stanza());
    }

    #[test]
    fn unclosed_object_at_finish_is_an_error() {
        let p = feed_all("[TOOL_CALLS]a[ARGS]{\"x\": 1");
        assert_eq!(p.state(), ParseState::Error);
        assert!(p.calls().is_empty());
    }

    #[test]
    fn text_after_calls_ends_the_run() {
        let p = feed_all("[TOOL_CALLS]a[ARGS]{}\nok");
        assert_eq!(p.state(), ParseState::Done);
        assert_eq!(p.calls().len(), 1);
    }

    #[test]
    fn array_args_are_an_error() {
        let p = feed_all("[TOOL_CALLS]a[ARGS][1]");
        assert_eq!(p.state(), ParseState::Error);
        assert!(p.calls().is_empty());
    }

    #[test]
    fn bad_name_is_an_error() {
        for s in [
            "[TOOL_CALLS]a b[ARGS]{}",
            "[TOOL_CALLS][ARGS]{}",
            "[TOOL_CALLS]a{}",
        ] {
            let p = feed_all(s);
            assert_eq!(p.state(), ParseState::Error, "{s}");
            assert_eq!(p.error(), Some("bad tool name"), "{s}");
            assert!(p.calls().is_empty());
        }
    }

    #[test]
    fn missing_args_marker_at_finish_is_an_error() {
        let p = feed_all("[TOOL_CALLS]a");
        assert_eq!(p.state(), ParseState::Error);
    }

    #[test]
    fn malformed_json_is_an_error_not_a_panic() {
        for s in [
            "[TOOL_CALLS]a[ARGS]{\"x\": }",
            "[TOOL_CALLS]a[ARGS]{x: 1}",
            "[TOOL_CALLS]a[ARGS]{\"x\": 1,}",
            "[TOOL_CALLS]a[ARGS]{\"x\": 01}",
            "[TOOL_CALLS]a[ARGS]{\"x\": \"\\q\"}",
            "[TOOL_CALLS]a[ARGS]{\"x\": 1, \"x\": 2}",
            "[TOOL_CALLS]a[ARGS]}",
            "[TOOL_CALLS]a[ARGS]{\"x\": \"\\ud800\"}",
        ] {
            let p = feed_all(s);
            assert_eq!(p.state(), ParseState::Error, "{s}");
            assert!(p.calls().is_empty(), "{s}");
        }
    }

    #[test]
    fn values_keep_their_types_and_escapes() {
        let p = feed_all(
            r#"[TOOL_CALLS]e[ARGS]{"s": "a\nb\u00e9\ud83d\ude00", "o": {"k": [1, "}"]}, "l": [1, 2], "b": true, "n": null, "f": -1.5e3}"#,
        );
        assert_eq!(p.state(), ParseState::Done, "{:?}", p.error());
        let c = &p.calls()[0];
        assert_eq!(c.arg_value("s"), Some("a\nb\u{e9}\u{1f600}"));
        assert_eq!(c.arg_value("o"), Some(r#"{"k": [1, "}"]}"#));
        assert!(!c.args[1].is_string);
        assert_eq!(c.arg_value("l"), Some("[1, 2]"));
        assert_eq!(c.arg_value("b"), Some("true"));
        assert_eq!(c.arg_value("n"), Some("null"));
        assert_eq!(c.arg_value("f"), Some("-1.5e3"));
    }

    #[test]
    fn pending_call_exposes_the_name_once_args_follow() {
        let mut p = MistralParser::new();
        p.feed("[TOOL_CALLS]rea");
        assert!(p.pending_call().is_none());
        p.feed("d[ARGS]{\"path\": \"a");
        assert_eq!(p.pending_call().map(|c| c.name), Some("read".to_owned()));
        assert_eq!(p.state(), ParseState::ParamValue);
    }

    #[test]
    fn every_split_gives_the_same_result() {
        let whole = feed_all(TWO);
        for cut in 1..TWO.len() {
            let mut p = MistralParser::new();
            p.feed(&TWO.as_bytes()[..cut]);
            p.feed(&TWO.as_bytes()[cut..]);
            p.finish();
            assert_eq!(p.calls(), whole.calls(), "cut at {cut}");
        }
    }
}
