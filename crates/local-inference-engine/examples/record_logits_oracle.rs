// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Records the C engine's next-token logits for a few short prompts, as the
//! oracle fixture `ds4-engine`'s logits parity test replays.
//!
//! Every position goes through the C's single-token decode step
//! (`ds41_graph_step`): the first token is synced alone, the rest are fed with
//! `eval`, so no batched prefill kernel is involved. The C refuses V4.1 on its
//! CPU backend, so the recording runs on the graph backend (Metal here) with
//! SSD streaming, because the model does not fit in RAM.
//!
//! Usage: `cargo run --release -p local-inference-engine --example record_logits_oracle -- <model.gguf> <out.json> [raw-dump-dir]`
//! With a dump directory, the full logit vector of every position is also
//! written there as little-endian f32 (`<case>-<pos>.f32`), for measuring.
//! Quit any running plank first: the C engine takes `/tmp/ds4.lock`.

use local_inference_engine::{Model, Options, Session, Think, ffi};
use serde_json::{Value, json};
use std::sync::Arc;

/// How many of the highest logits are kept per position.
const TOP: usize = 64;

/// Longest prompt recorded, in tokens.
const MAX_TOKENS: usize = 6;

enum Prompt {
    Chat(&'static str),
    Rendered(&'static str),
}

const PROMPTS: &[Prompt] = &[
    Prompt::Chat("Hello"),
    Prompt::Rendered("<｜begin▁of▁sentence｜>The quick brown fox"),
    Prompt::Rendered("<｜begin▁of▁sentence｜>1, 2, 3,"),
];

fn logits(session: &Session) -> Vec<f32> {
    let raw = session.as_ds4().expect("ds4 session").as_raw();
    let mut out = vec![0f32; 1 << 18];
    let cap = i32::try_from(out.len()).expect("cap");
    // SAFETY: the session is live and `out` holds `cap` floats.
    let n = unsafe { ffi::ds4_session_copy_logits(raw, out.as_mut_ptr(), cap) };
    assert!(n > 0, "copy_logits failed");
    out.truncate(usize::try_from(n).expect("n"));
    out
}

fn top(logits: &[f32]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    idx.truncate(TOP);
    idx
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (Some(model_path), Some(out_path)) = (args.next(), args.next()) else {
        eprintln!("usage: record_logits_oracle <model.gguf> <out.json> [raw-dump-dir]");
        std::process::exit(2);
    };
    let dump = args.next();
    let model = Arc::new(
        Model::open(&Options::new(&model_path).ctx_size(512).ssd_streaming(true))
            .expect("open model"),
    );

    let mut cases: Vec<Value> = Vec::new();
    for (ci, prompt) in PROMPTS.iter().enumerate() {
        let (kind, text, mut tokens) = match prompt {
            Prompt::Chat(p) => (
                "chat",
                *p,
                model.encode_chat("", p, Think::Off).expect("chat"),
            ),
            Prompt::Rendered(t) => (
                "rendered",
                *t,
                model.tokenize_rendered(t).expect("tokenize"),
            ),
        };
        tokens.truncate(MAX_TOKENS);
        let mut session = Session::new(&model, 512).expect("session");
        let mut positions: Vec<Value> = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            let t0 = std::time::Instant::now();
            if pos == 0 {
                session.sync(&tokens[..1]).expect("sync");
            } else {
                session.eval(tok).expect("eval");
            }
            let l = logits(&session);
            let best = top(&l);
            eprintln!(
                "case {ci} pos {pos} token {tok}: argmax {} ({:.4}) in {:.1}s",
                best[0],
                l[best[0]],
                t0.elapsed().as_secs_f64()
            );
            if let Some(dir) = &dump {
                let bytes: Vec<u8> = l.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(format!("{dir}/{ci}-{pos}.f32"), bytes).expect("dump");
            }
            let entries: Vec<Value> = best.iter().map(|&i| json!([i, l[i].to_bits()])).collect();
            positions.push(json!({"argmax": best[0], "top": entries}));
        }
        cases.push(json!({"kind": kind, "text": text, "tokens": tokens, "positions": positions}));
    }

    let name = std::path::Path::new(&model_path)
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let doc = json!({
        "model": name,
        "backend": "metal",
        "path": "ds41_graph_step per token (sync of token 0, then eval)",
        "top": TOP,
        "cases": cases,
    });
    std::fs::write(&out_path, serde_json::to_string(&doc).expect("json")).expect("write");
    eprintln!("wrote {} cases to {out_path}", cases.len());
}
