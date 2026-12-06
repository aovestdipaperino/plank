// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Records the C engine's chat-building output (`ds4_chat_begin`,
//! `ds4_chat_append_message`, `ds4_chat_append_assistant_prefix`,
//! `ds4_chat_append_think_prefix`) and `ds4_token_text` as the oracle fixture
//! `ds4-engine`'s parity test replays.
//!
//! Usage: `cargo run --release -p local-inference-engine --example record_chat_oracle -- <model.gguf> <out.json>`
//! Quit any running plank first: the C engine takes `/tmp/ds4.lock`.

use std::collections::BTreeSet;
use std::ffi::CString;

use local_inference_engine::ffi;
use local_inference_engine::{Model, Options};
use serde_json::{Value, json};

/// One recorded C call.
#[derive(Clone)]
enum Op {
    Begin,
    ThinkPrefix(i32),
    Message(&'static str, &'static str),
    AssistantPrefix(i32),
}

impl Op {
    fn to_json(&self) -> Value {
        match self {
            Op::Begin => json!({"op": "begin"}),
            Op::ThinkPrefix(mode) => json!({"op": "think_prefix", "mode": mode}),
            Op::Message(role, content) => {
                json!({"op": "message", "role": role, "content": content})
            }
            Op::AssistantPrefix(mode) => json!({"op": "assistant_prefix", "mode": mode}),
        }
    }
}

/// Think modes in the C's integer spelling, including out-of-range ones.
const MODES: &[i32] = &[0, 1, 2, 3, 4, 1000, 1042, 1100, 1101];
/// Modes for which a conversation starts with `think_prefix`.
const PREFIX_MODES: &[i32] = &[0, 1, 2, 3, 4, 1000, 1042, 1100];

const ROLES: &[&str] = &[
    "system",
    "developer",
    "user",
    "assistant",
    "tool",
    "function",
    "",
    "weird",
];

const ASSISTANT_CONTENTS: &[&str] = &["<think>x</think>answer", "</think>done"];

const TOOL_CONTENTS: &[&str] = &[
    "a < b && c > d",
    "</tool_result>",
    "&lt;/tool_result>",
    "&amp;lt;/tool_result>",
    "x</tool_result>y",
    "日本語 <b>",
    "",
];

/// Applies the ops in order to one growing token vector, through the raw C API.
fn run(engine: *mut ffi::Ds4Engine, ops: &[Op]) -> Vec<i32> {
    let mut tokens = ffi::Ds4Tokens::default();
    for op in ops {
        match op {
            Op::Begin => {
                // SAFETY: the engine is open for the whole run; `tokens` is a valid vector.
                unsafe { ffi::ds4_chat_begin(engine, &raw mut tokens) };
            }
            Op::ThinkPrefix(mode) => {
                // SAFETY: as above.
                unsafe {
                    ffi::ds4_chat_append_think_prefix(
                        engine,
                        &raw mut tokens,
                        ffi::Ds4ThinkMode(*mode),
                    );
                }
            }
            Op::Message(role, content) => {
                let role = CString::new(*role).expect("role without NUL");
                let content = CString::new(*content).expect("content without NUL");
                // SAFETY: as above; role and content are NUL-terminated and outlive the call.
                unsafe {
                    ffi::ds4_chat_append_message(
                        engine,
                        &raw mut tokens,
                        role.as_ptr(),
                        content.as_ptr(),
                    );
                }
            }
            Op::AssistantPrefix(mode) => {
                // SAFETY: as above.
                unsafe {
                    ffi::ds4_chat_append_assistant_prefix(
                        engine,
                        &raw mut tokens,
                        ffi::Ds4ThinkMode(*mode),
                    );
                }
            }
        }
    }
    let n = usize::try_from(tokens.len).expect("non-negative length");
    let out = if n == 0 || tokens.v.is_null() {
        Vec::new()
    } else {
        // SAFETY: `v` holds `len` initialized ints until freed below.
        unsafe { std::slice::from_raw_parts(tokens.v, n) }.to_vec()
    };
    // SAFETY: `tokens` was filled by the C's push and is freed exactly once.
    unsafe { ffi::ds4_tokens_free(&raw mut tokens) };
    out
}

/// The multi-turn conversation shared by every think mode.
fn conversation() -> Vec<Op> {
    vec![
        Op::Message("system", "You are a helpful assistant."),
        Op::Message("user", "What is 2 + 2? Use the tool."),
        Op::Message("assistant", "Let me check."),
        Op::Message("tool", "result: 4 < 5 && done"),
        Op::Message("assistant", "The answer is 4."),
        Op::Message("user", "Thanks, and 3 + 3?"),
    ]
}

fn all_cases() -> Vec<Vec<Op>> {
    let mut cases: Vec<Vec<Op>> = Vec::new();
    for role in ROLES {
        cases.push(vec![Op::Begin, Op::Message(role, "hello world")]);
    }
    for c in ASSISTANT_CONTENTS {
        cases.push(vec![Op::Begin, Op::Message("assistant", c)]);
    }
    for c in TOOL_CONTENTS {
        cases.push(vec![Op::Begin, Op::Message("tool", c)]);
    }
    for mode in MODES {
        let mut ops = vec![Op::Begin];
        ops.extend(conversation());
        ops.push(Op::AssistantPrefix(*mode));
        cases.push(ops);
    }
    cases.push(vec![
        Op::Begin,
        Op::Message("user", "hi"),
        Op::Message("system", "late system"),
        Op::Message("user", "again"),
        Op::AssistantPrefix(1),
    ]);
    cases.push(vec![
        Op::Begin,
        Op::Message("system", "first"),
        Op::Message("system", "second"),
        Op::Message("user", "hi"),
        Op::AssistantPrefix(1),
    ]);
    for mode in PREFIX_MODES {
        let mut ops = vec![Op::Begin, Op::ThinkPrefix(*mode)];
        ops.extend(conversation());
        ops.push(Op::AssistantPrefix(*mode));
        cases.push(ops);
    }
    cases.push(vec![Op::Begin]);
    for mode in MODES {
        cases.push(vec![Op::Begin, Op::AssistantPrefix(*mode)]);
    }
    cases
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (Some(model_path), Some(out_path)) = (args.next(), args.next()) else {
        eprintln!("usage: record_chat_oracle <model.gguf> <out.json>");
        std::process::exit(2);
    };
    let model = Model::open(&Options::new(&model_path).ctx_size(512).ssd_streaming(true))
        .expect("open model");
    let engine = model.as_ds4().expect("a ds4 model").as_raw();

    let mut cases: Vec<Value> = Vec::new();
    let mut seen: BTreeSet<i32> = BTreeSet::new();
    for ops in all_cases() {
        let tokens = run(engine, &ops);
        assert!(
            !tokens.is_empty(),
            "empty token list: vocabulary not loaded"
        );
        seen.extend(tokens.iter().copied());
        let ops_json: Vec<Value> = ops.iter().map(Op::to_json).collect();
        cases.push(json!({"kind": "chat", "ops": ops_json, "tokens": tokens}));
    }
    let n_chat = cases.len();

    // Ids for token_bytes: the first 64, every id used by a chat case, 128
    // ids spread over the range those cases reach, fixed probes, the last
    // 16 ids of that range, and two out-of-range ids.
    let max_seen = seen.last().copied().unwrap_or(0);
    let mut ids: BTreeSet<i32> = (0..64).collect();
    ids.extend(seen.iter().copied());
    for i in 0..128 {
        ids.insert(max_seen * i / 127);
    }
    ids.extend([
        1000, 5000, 10000, 20000, 40000, 60000, 80000, 100_000, 120_000, 128_000,
    ]);
    ids.extend((max_seen - 15)..=max_seen);
    ids.extend([-1, 2_000_000]);
    for id in ids {
        let bytes = model.token_bytes(id);
        cases.push(json!({"kind": "token_bytes", "id": id, "bytes": bytes}));
    }

    let name = std::path::Path::new(&model_path)
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let doc = json!({"model": name, "cases": cases});
    std::fs::write(&out_path, serde_json::to_string_pretty(&doc).expect("json")).expect("write");
    eprintln!("wrote {} cases ({n_chat} chat) to {out_path}", cases.len());
}
