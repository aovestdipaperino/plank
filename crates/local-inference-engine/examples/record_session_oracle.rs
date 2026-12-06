// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Records C V4.1 session payloads and the logits that follow them, as the
//! oracle `ds4-engine`'s session parity test replays.
//!
//! The prompt is case 2 of `logits_oracle.json` (`<BOS>1, 2, 3,`, six
//! tokens), whose per-position expert choices that fixture already carries,
//! so the Rust side can pin its routing. Every token goes through the C's
//! single-token decode step (sync of token 0, then `eval`), as in
//! `record_logits_oracle`. The payload is saved at positions 4 (even: no
//! pending pool input) and 5 (odd: the pending input of position 4 is
//! stored), then token 5 is decoded and its logits recorded. As checks on
//! the C itself, the recorder also loads each payload into a fresh session,
//! decodes the next token, and records whether the result matches the
//! uninterrupted run bit for bit (logits, and for the pos-4 payload the
//! pos-5 payload it leads to).
//!
//! Usage: `cargo run --release -p local-inference-engine --example record_session_oracle -- <model.gguf> <out-dir>`
//! writes `<out-dir>/session_c_pos4.bin`, `session_c_pos5.bin` and
//! `session_oracle.json`. Quit any running plank first: the C engine takes
//! `/tmp/ds4.lock`.

use local_inference_engine::{Model, Options, Session, ffi};
use serde_json::{Value, json};
use std::sync::Arc;

const TOKENS: [i32; 6] = [0, 19, 14, 223, 20, 14];
const CTX: i32 = 512;
const TOP: usize = 64;

fn raw(session: &Session) -> *mut ffi::Ds4Session {
    session.as_ds4().expect("ds4 session").as_raw()
}

fn logits(session: &Session) -> Vec<f32> {
    let mut out = vec![0f32; 1 << 18];
    let cap = i32::try_from(out.len()).expect("cap");
    // SAFETY: the session is live and `out` holds `cap` floats.
    let n = unsafe { ffi::ds4_session_copy_logits(raw(session), out.as_mut_ptr(), cap) };
    assert!(n > 0, "copy_logits failed");
    out.truncate(usize::try_from(n).expect("n"));
    out
}

fn save(session: &Session) -> Vec<u8> {
    let mut snap = ffi::Ds4SessionSnapshot::default();
    let mut err = [0i8; 512];
    // SAFETY: the session is live; `snap` starts empty and is freed below.
    let rc = unsafe {
        ffi::ds4_session_save_snapshot(raw(session), &raw mut snap, err.as_mut_ptr(), err.len())
    };
    assert_eq!(rc, 0, "save_snapshot failed");
    let len = usize::try_from(snap.len).expect("len");
    // SAFETY: on success `snap.ptr` holds `snap.len` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(snap.ptr, len) }.to_vec();
    // SAFETY: `snap` came from `ds4_session_save_snapshot`.
    unsafe { ffi::ds4_session_snapshot_free(&raw mut snap) };
    bytes
}

fn load(session: &Session, blob: &[u8]) {
    let snap = ffi::Ds4SessionSnapshot {
        ptr: blob.as_ptr().cast_mut(),
        len: blob.len() as u64,
        cap: blob.len() as u64,
    };
    let mut err = [0i8; 512];
    // SAFETY: the session is live; the load only reads `blob` and does not
    // keep or free the pointer.
    let rc = unsafe {
        ffi::ds4_session_load_snapshot(raw(session), &raw const snap, err.as_mut_ptr(), err.len())
    };
    assert_eq!(rc, 0, "load_snapshot failed");
}

fn top(logits: &[f32]) -> Value {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    idx.truncate(TOP);
    json!({
        "argmax": idx[0],
        "top": idx.iter().map(|&i| json!([i, logits[i].to_bits()])).collect::<Vec<_>>(),
    })
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (Some(model_path), Some(out_dir)) = (args.next(), args.next()) else {
        eprintln!("usage: record_session_oracle <model.gguf> <out-dir>");
        std::process::exit(2);
    };
    let model = Arc::new(
        Model::open(&Options::new(&model_path).ctx_size(CTX).ssd_streaming(true))
            .expect("open model"),
    );

    // The uninterrupted run, saving at positions 4 and 5.
    let mut session = Session::new(&model, CTX).expect("session");
    session.sync(&TOKENS[..1]).expect("sync");
    for &t in &TOKENS[1..4] {
        session.eval(t).expect("eval");
    }
    let blob4 = save(&session);
    session.eval(TOKENS[4]).expect("eval");
    let logits4 = logits(&session);
    let blob5 = save(&session);
    session.eval(TOKENS[5]).expect("eval");
    let logits5 = logits(&session);
    eprintln!("pos4 {} bytes, pos5 {} bytes", blob4.len(), blob5.len());

    // Restore checks on the C itself.
    let from5 = Session::new(&model, CTX).expect("session");
    load(&from5, &blob5);
    let mut from5 = from5;
    from5.eval(TOKENS[5]).expect("eval");
    let restored5 = logits(&from5);
    drop(from5);

    let from4 = Session::new(&model, CTX).expect("session");
    load(&from4, &blob4);
    let mut from4 = from4;
    from4.eval(TOKENS[4]).expect("eval");
    let restored4 = logits(&from4);
    let resaved5 = save(&from4);
    drop(from4);

    let checks = json!({
        "restore5_then_eval_logits_bit_equal": bits_equal(&restored5, &logits5),
        "restore4_then_eval_logits_bit_equal": bits_equal(&restored4, &logits4),
        "restore4_then_eval_payload_bit_equal": resaved5 == blob5,
    });
    eprintln!("{checks}");

    let dir = std::path::Path::new(&out_dir);
    std::fs::write(dir.join("session_c_pos4.bin"), &blob4).expect("write");
    std::fs::write(dir.join("session_c_pos5.bin"), &blob5).expect("write");
    let name = std::path::Path::new(&model_path)
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let doc = json!({
        "model": name,
        "backend": "metal",
        "ctx": CTX,
        "path": "ds41_graph_step per token (sync of token 0, then eval); ds4_session_save_snapshot",
        "tokens": TOKENS,
        "payloads": {"session_c_pos4.bin": 4, "session_c_pos5.bin": 5},
        "next": {
            "after_pos4": top(&logits4),
            "after_pos5": top(&logits5),
        },
        "c_checks": checks,
    });
    std::fs::write(
        dir.join("session_oracle.json"),
        serde_json::to_string(&doc).expect("json"),
    )
    .expect("write");
    eprintln!("wrote {}", dir.display());
}
