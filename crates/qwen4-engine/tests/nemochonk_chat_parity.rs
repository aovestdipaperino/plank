// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The native chat renderer against `/apply-template` of llama-server running
//! the GGUF's own template (`tools/nemochonk_fixtures.sh chat`). Needs no GGUF.

use qwen4_engine::nemochonk::chat::{Effort, Message, Tool, ToolCall, render};
use serde_json::Value;

fn text(v: &Value) -> String {
    v.as_str().unwrap_or_default().to_string()
}

fn messages(v: &Value) -> Vec<Message> {
    v.as_array()
        .expect("messages")
        .iter()
        .map(|m| match m["role"].as_str().expect("role") {
            "system" => Message::System(text(&m["content"])),
            "user" => Message::User(text(&m["content"])),
            "tool" => Message::ToolResult(text(&m["content"])),
            "assistant" => Message::Assistant {
                reasoning: text(&m["reasoning_content"]),
                content: text(&m["content"]),
                calls: m["tool_calls"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .map(|c| ToolCall {
                                name: text(&c["function"]["name"]),
                                arguments: text(&c["function"]["arguments"]),
                            })
                            .collect()
                    })
                    .unwrap_or_default(),
            },
            other => panic!("role {other}"),
        })
        .collect()
}

fn tools(v: &Value) -> Vec<Tool> {
    v.as_array()
        .expect("tools")
        .iter()
        .map(|t| Tool {
            name: text(&t["function"]["name"]),
            description: text(&t["function"]["description"]),
            parameters: t["function"]["parameters"].clone(),
        })
        .collect()
}

fn effort(v: &Value) -> Effort {
    match v.as_str().expect("effort") {
        "low" => Effort::Low,
        "high" => Effort::High,
        "max" => Effort::Max,
        other => panic!("effort {other}"),
    }
}

#[test]
fn render_matches_the_gguf_template() {
    let cases: Vec<Value> =
        serde_json::from_str(include_str!("fixtures/nemochonk/chat.json")).expect("fixture");
    assert_eq!(cases.len(), 6, "fixture case count");
    for (i, c) in cases.iter().enumerate() {
        let prompt = c["prompt"].as_str().expect("prompt");
        assert!(!prompt.is_empty(), "case {i}");
        let want = prompt.strip_prefix("<s>").unwrap_or(prompt);
        let got = render(
            &messages(&c["messages"]),
            &tools(&c["tools"]),
            effort(&c["effort"]),
            true,
        );
        assert_eq!(got, want, "case {i}");
    }
}
