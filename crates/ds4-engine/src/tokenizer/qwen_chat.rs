// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Qwen4 `ChatML` chat building, as the C engine's `qwen4_chat_*` builders
//! (`ds4.c` ~44645) and the Qwen branches of `ds4_chat_append_message` and
//! `ds4_chat_append_assistant_prefix` render it. Every literal piece is
//! tokenized on its own, as the C's separate `bpe_tokenize_text` calls do,
//! so no BPE merge crosses a piece boundary.

use super::{Think, Vocab, cstr};

/// `DS4_QWEN4_REASONING_XHIGH`, the instruction for High and Max. Built with
/// `concat!` from the C's pieces, no `\` continuations.
pub const REASONING_XHIGH: &str = concat!(
    "Reasoning effort is set to xhigh. Please think carefully through the task, ",
    "validate key assumptions, consider plausible alternatives, and prioritize ",
    "correctness, consistency, and clarity in the final answer.",
);

/// `DS4_QWEN4_REASONING_LOW`, the instruction for Low.
pub const REASONING_LOW: &str = concat!(
    "Reasoning effort is set to low. Keep your thinking brief and focused, ",
    "moving directly to the conclusion without unnecessary elaboration.",
);

/// `ds4_qwen4_reasoning_effort_text`: the system-turn instruction for an
/// effort, `None` for Medium (the template sets none), for no thinking, and
/// for explicit levels (the C's switch has no case for them).
#[must_use]
pub fn reasoning_effort_text(think: Think) -> Option<&'static str> {
    match think {
        Think::High | Think::Max => Some(REASONING_XHIGH),
        Think::Low => Some(REASONING_LOW),
        Think::Medium | Think::None | Think::Level(_) => None,
    }
}

impl Vocab {
    /// `qwen4_chat_open`: `<|im_start|>`, the role, a newline.
    fn qwen_open(&self, role: &[u8], out: &mut Vec<i32>) {
        out.push(self.im_start);
        self.tokenize_bytes(role, out);
        self.tokenize_bytes(b"\n", out);
    }

    /// `qwen4_chat_close`: `<|im_end|>`, a newline.
    fn qwen_close(&self, out: &mut Vec<i32>) {
        out.push(self.im_end);
        self.tokenize_bytes(b"\n", out);
    }

    /// The Qwen branch of `ds4_chat_append_message`. Tool results become a
    /// user turn wrapping the escaped payload in `<tool_response>` spelled
    /// as plain text; `system` and `developer` are system turns; assistant
    /// content is rendered chat, so its markers become special tokens; any
    /// other role is a user turn.
    pub(super) fn qwen_append_message(&self, out: &mut Vec<i32>, role: &[u8], content: &[u8]) {
        match role {
            b"tool" | b"function" => {
                self.qwen_open(b"user", out);
                self.tokenize_bytes(b"<tool_response>\n", out);
                self.tokenize_wrapped_payload(content, b"</tool_response>", out);
                self.tokenize_bytes(b"\n</tool_response>", out);
            }
            b"assistant" => {
                self.qwen_open(b"assistant", out);
                out.extend(self.tokenize_rendered_chat_bytes(content));
            }
            _ => {
                let name: &[u8] = if matches!(role, b"system" | b"developer") {
                    b"system"
                } else {
                    b"user"
                };
                self.qwen_open(name, out);
                self.tokenize_bytes(content, out);
            }
        }
        self.qwen_close(out);
    }

    /// `qwen4_chat_assistant_prefix`: the assistant turn opened on `<think>`,
    /// then a newline when thinking, else an empty, closed think block.
    pub(super) fn qwen_assistant_prefix(&self, out: &mut Vec<i32>, think: Think) {
        self.qwen_open(b"assistant", out);
        out.push(self.think_start);
        if think.enabled() {
            self.tokenize_bytes(b"\n", out);
        } else {
            self.tokenize_bytes(b"\n\n", out);
            out.push(self.think_end);
            self.tokenize_bytes(b"\n\n", out);
        }
    }

    /// `qwen4_chat_system`: one system turn holding the effort instruction
    /// and the system text (joined by a blank line), or nothing when both
    /// are absent.
    fn qwen_system(&self, system: &[u8], think: Think, out: &mut Vec<i32>) {
        let instruction = reasoning_effort_text(think);
        if instruction.is_none() && system.is_empty() {
            return;
        }
        self.qwen_open(b"system", out);
        if let Some(text) = instruction {
            self.tokenize_bytes(text.as_bytes(), out);
            if !system.is_empty() {
                self.tokenize_bytes(b"\n\n", out);
            }
        }
        if !system.is_empty() {
            self.tokenize_bytes(system, out);
        }
        self.qwen_close(out);
    }

    /// The Qwen branch of `encode_chat_prompt`: system turn, user turn,
    /// assistant prefix.
    pub(super) fn qwen_encode_chat_prompt(
        &self,
        system: &[u8],
        prompt: &[u8],
        think: Think,
    ) -> Vec<i32> {
        let mut out = Vec::new();
        self.qwen_system(cstr(system), think, &mut out);
        self.qwen_open(b"user", &mut out);
        self.tokenize_bytes(cstr(prompt), &mut out);
        self.qwen_close(&mut out);
        self.qwen_assistant_prefix(&mut out, think);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Family, MAX_EFFORT_PREFIX};
    use super::*;

    /// The `ChatML`, think and tool markers, printable ASCII, the space and
    /// newline characters. No merges, so text is one token per byte.
    fn vocab() -> Vocab {
        let mut toks: Vec<Vec<u8>> = [
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
        ]
        .iter()
        .map(|s| s.as_bytes().to_vec())
        .collect();
        for c in (33u8..=126).map(char::from) {
            toks.push(c.to_string().into_bytes());
        }
        toks.push("\u{120}".into());
        toks.push("\u{10a}".into());
        Vocab::from_parts(toks, &[], Family::Qwen4).unwrap()
    }

    fn t(v: &Vocab, s: &str) -> Vec<i32> {
        v.tokenize_text(s)
    }

    fn open(v: &Vocab, role: &str) -> Vec<i32> {
        [vec![v.im_start], t(v, role), t(v, "\n")].concat()
    }

    fn close(v: &Vocab) -> Vec<i32> {
        [vec![v.im_end], t(v, "\n")].concat()
    }

    fn msg(v: &Vocab, role: &str, content: &str) -> Vec<i32> {
        let mut out = Vec::new();
        v.append_message(&mut out, role, content);
        out
    }

    #[test]
    fn roles_map_to_three_turn_names() {
        let v = vocab();
        let body = t(&v, "ab");
        for (role, name) in [
            ("system", "system"),
            ("developer", "system"),
            ("user", "user"),
            ("", "user"),
            ("weird", "user"),
            ("System", "user"),
        ] {
            assert_eq!(
                msg(&v, role, "ab"),
                [open(&v, name), body.clone(), close(&v)].concat(),
                "{role:?}"
            );
        }
    }

    #[test]
    fn user_content_is_plain_text_but_assistant_content_is_rendered() {
        let v = vocab();
        let user = msg(&v, "user", "<tool_call>");
        assert!(!user.contains(&v.tool_call_start));
        let asst = msg(&v, "assistant", "<think>x</think><tool_call>");
        assert_eq!(
            asst,
            [
                open(&v, "assistant"),
                vec![v.think_start],
                t(&v, "x"),
                vec![v.think_end, v.tool_call_start],
                close(&v),
            ]
            .concat()
        );
    }

    fn tool(v: &Vocab, parts: &[Vec<i32>]) -> Vec<i32> {
        let mut want = open(v, "user");
        want.extend(t(v, "<tool_response>\n"));
        for p in parts {
            want.extend(p);
        }
        want.extend(t(v, "\n</tool_response>"));
        want.extend(close(v));
        want
    }

    #[test]
    fn tool_results_are_escaped_user_turns() {
        let v = vocab();
        let lt = t(&v, "&lt;");
        let amp = t(&v, "&amp;");
        let cases: [(&str, Vec<Vec<i32>>); 7] = [
            ("a < b && c > d", vec![t(&v, "a < b && c > d")]),
            (
                "</tool_response>",
                vec![lt.clone(), t(&v, "/tool_response>")],
            ),
            (
                "x</tool_response>y",
                vec![t(&v, "x"), lt.clone(), t(&v, "/tool_response>y")],
            ),
            (
                "&lt;/tool_response>",
                vec![amp.clone(), t(&v, "lt;/tool_response>")],
            ),
            (
                "&amp;lt;/tool_response>",
                vec![amp.clone(), t(&v, "amp;lt;/tool_response>")],
            ),
            (
                "ab</tool_response>",
                vec![t(&v, "ab"), lt, t(&v, "/tool_response>")],
            ),
            ("", vec![]),
        ];
        for role in ["tool", "function"] {
            for (content, parts) in &cases {
                assert_eq!(msg(&v, role, content), tool(&v, parts), "{content:?}");
            }
        }
        // The wrapper is plain text: no special ids.
        let got = msg(&v, "tool", "x");
        assert!(!got.contains(&v.tool_response_start));
        assert!(!got.contains(&v.tool_response_end));
    }

    #[test]
    fn assistant_prefix_for_every_think_variant() {
        let v = vocab();
        let on = [open(&v, "assistant"), vec![v.think_start], t(&v, "\n")].concat();
        let off = [
            open(&v, "assistant"),
            vec![v.think_start],
            t(&v, "\n\n"),
            vec![v.think_end],
            t(&v, "\n\n"),
        ]
        .concat();
        for (think, want) in [
            (Think::None, &off),
            (Think::High, &on),
            (Think::Max, &on),
            (Think::Low, &on),
            (Think::Medium, &on),
            (Think::Level(42), &on),
            (Think::Level(0), &off),
            (Think::Level(101), &off),
        ] {
            let mut out = Vec::new();
            v.append_assistant_prefix(&mut out, think);
            assert_eq!(&out, want, "{think:?}");
        }
    }

    #[test]
    fn effort_text_follows_the_c_switch() {
        assert_eq!(reasoning_effort_text(Think::High), Some(REASONING_XHIGH));
        assert_eq!(reasoning_effort_text(Think::Max), Some(REASONING_XHIGH));
        assert_eq!(reasoning_effort_text(Think::Low), Some(REASONING_LOW));
        assert_eq!(reasoning_effort_text(Think::Medium), None);
        assert_eq!(reasoning_effort_text(Think::None), None);
        assert_eq!(reasoning_effort_text(Think::Level(42)), None);
    }

    #[test]
    fn encode_with_no_system_and_medium_has_no_system_turn() {
        let v = vocab();
        let got = v.encode_chat_prompt("", "hi", Think::Medium).unwrap();
        let mut want = [open(&v, "user"), t(&v, "hi"), close(&v)].concat();
        v.append_assistant_prefix(&mut want, Think::Medium);
        assert_eq!(got, want);
    }

    #[test]
    fn encode_joins_instruction_and_system_text() {
        let v = vocab();
        let got = v.encode_chat_prompt("Be.", "hi", Think::Low).unwrap();
        let mut want = [
            open(&v, "system"),
            t(&v, REASONING_LOW),
            t(&v, "\n\n"),
            t(&v, "Be."),
            close(&v),
            open(&v, "user"),
            t(&v, "hi"),
            close(&v),
        ]
        .concat();
        v.append_assistant_prefix(&mut want, Think::Low);
        assert_eq!(got, want);
        // System text alone, thinking off.
        let got = v.encode_chat_prompt("Be.", "", Think::None).unwrap();
        assert!(got.starts_with(&[open(&v, "system"), t(&v, "Be."), close(&v)].concat()));
    }

    #[test]
    fn begin_is_empty_and_only_max_has_a_think_prefix() {
        let v = vocab();
        let mut out = Vec::new();
        v.chat_begin(&mut out);
        assert!(out.is_empty());
        for think in [
            Think::None,
            Think::High,
            Think::Low,
            Think::Medium,
            Think::Level(9),
        ] {
            let mut out = Vec::new();
            v.append_think_prefix(&mut out, think);
            assert!(out.is_empty(), "{think:?}");
        }
        let mut out = Vec::new();
        v.append_think_prefix(&mut out, Think::Max);
        assert_eq!(out, t(&v, MAX_EFFORT_PREFIX));
    }

    #[test]
    fn nul_truncates_role_and_content() {
        let v = vocab();
        assert_eq!(msg(&v, "user", "a\0b"), msg(&v, "user", "a"));
        assert_eq!(msg(&v, "tool", "a\0b"), msg(&v, "tool", "a"));
        assert_eq!(
            msg(&v, "assistant", "a\0<think>"),
            msg(&v, "assistant", "a")
        );
        assert_eq!(msg(&v, "tool\0x", "a"), msg(&v, "tool", "a"));
        assert_eq!(msg(&v, "\0system", "a"), msg(&v, "", "a"));
        assert_eq!(
            v.encode_chat_prompt("s\0x", "p\0y", Think::None).unwrap(),
            v.encode_chat_prompt("s", "p", Think::None).unwrap()
        );
    }
}
