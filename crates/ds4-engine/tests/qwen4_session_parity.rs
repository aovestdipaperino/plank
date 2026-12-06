// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The Qwen4 CPU session (M3) on the real model: the session state against
//! M2's bit-exact `RefState`, checkpoints, truncation by replay, snapshots.
//! The oracle is the Rust CPU path itself: session operations must be
//! bit-identical to the fresh run of the same span list they stand for.
//! Model-gated: each test passes with a message when the GGUF is absent.

mod qwen4_common;

use std::sync::{Arc, OnceLock};

use ds4_engine::qwen4::forward::{Forward, NoHooks, RefState};
use ds4_engine::qwen4::model::Model;
use ds4_engine::qwen4::pool::Pool;
use ds4_engine::qwen4::session::{CpuStepper, Stepper};
use ds4_engine::qwen4::state::State;
use qwen4_common::{fixture, q4k_path};
use serde_json::Value;

/// One pool per test binary, at the machine's thread count.
fn pool() -> &'static Arc<Pool> {
    static POOL: OnceLock<Arc<Pool>> = OnceLock::new();
    POOL.get_or_init(|| Arc::new(Pool::new(0)))
}

/// The Q4K model, opened once per binary; `None` (with a message) when the
/// file is absent.
fn model(test: &str) -> Option<Arc<Model>> {
    static MODEL: OnceLock<Option<Arc<Model>>> = OnceLock::new();
    let m = MODEL
        .get_or_init(|| {
            let p = q4k_path()?;
            Some(Arc::new(Model::open(&p).expect("open the Q4K model")))
        })
        .clone();
    if m.is_none() {
        println!("{test}: Q4K GGUF absent, skipped");
    }
    m
}

fn logits_fixture() -> &'static Value {
    static F: OnceLock<Value> = OnceLock::new();
    F.get_or_init(|| fixture("logits.json"))
}

/// The ids of the Q4K short case `name`.
fn case_ids(name: &str) -> Vec<u32> {
    let case = logits_fixture()["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|c| c["name"] == name && c["file"] == "Q4K")
        .unwrap_or_else(|| panic!("case {name}"));
    case["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(|t| u32::try_from(t.as_u64().expect("id")).expect("u32"))
        .collect()
}

#[test]
fn token_session_matches_ref_state_before_attention() {
    let Some(m) = model("token_session_matches_ref_state_before_attention") else {
        return;
    };
    let cfg = m.config();
    let hc_dim = cfg.hc_dim();
    let first_attn = (0..cfg.n_trunk())
        .find(|&il| !cfg.is_linear(il))
        .expect("an attention layer");
    assert_eq!(first_attn, 3);
    let fwd = Forward::new(&m, pool(), None);
    let (mut rs, mut st) = (RefState::new(cfg), State::new(cfg));
    for (pos, &t) in case_ids("chat")[..16].iter().enumerate() {
        let mut want = vec![0.0f32; cfg.n_trunk() * hc_dim];
        let mut got = vec![0.0f32; cfg.n_trunk() * hc_dim];
        fwd.token(&mut rs, t, None, Some(&mut want), &mut NoHooks)
            .expect("reference token");
        fwd.token_session_streams(&mut st, t, &mut got)
            .expect("session token");
        let n = first_attn * hc_dim;
        let same = got[..n]
            .iter()
            .zip(&want[..n])
            .all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same, "pos {pos}: streams before layer {first_attn} differ");
    }
    assert_eq!(st.len(), 16);
    assert_eq!(st.ple, rs.ple);
    assert_eq!(st.pos3, rs.pos3);
    println!("16 positions: layers 0..{first_attn} bit-identical to RefState");
}

#[test]
fn cpu_stepper_checkpoint_restores_bits() {
    let Some(m) = model("cpu_stepper_checkpoint_restores_bits") else {
        return;
    };
    let ids = case_ids("chat");
    let mut s = CpuStepper::new(Arc::clone(&m), Arc::clone(pool()), None, 64);
    s.forward(&ids[..8], false).expect("span 1");
    let c = s.save_ckpt().expect("checkpoint");
    assert_eq!(CpuStepper::ckpt_depth(&c), 8);
    assert_eq!(s.ckpt_bytes(), c.bytes());
    let first = s
        .forward(&ids[8..20], true)
        .expect("span 2")
        .expect("logits");
    s.restore_ckpt(&c).expect("restore");
    assert_eq!(s.len(), 8);
    let again = s
        .forward(&ids[8..20], true)
        .expect("replay")
        .expect("logits");
    assert!(
        first
            .iter()
            .zip(&again)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "logits after restore differ"
    );
    println!("checkpoint at 8 restored: logits at 19 bit-identical");
}
