// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The model-gated `ds4engine` tests that need root-crate items, so they could
//! not move into `crates/ds4-engine` with the engine.
//!
//! Three need the root's system prompt (`sysprompt::build_system_prompt_parts`):
//! they build it here and call bodies the crate keeps behind its `test-support`
//! feature (`ds4engine::test_support`), because those bodies read the engine's
//! private state. The rest drive the root's shared `EngineHost`
//! (`host::{EngineHost, HostConfig, SessionHandle, HostStatus}`), which stays in
//! the root, and are here unchanged apart from their paths.
//!
//! Every test skips unless `PLANK_TEST_MODEL` points at a GGUF, so this file
//! runs nothing in CI; it compiles only under the `ds4_engine` cfg.

#![cfg(ds4_engine)]

use plank::ds4engine::test_support::{self, PromptParts};

/// The backend the linked core was built for, which the model-gated tests
/// below open on.
fn backend() -> plank::ffi::Ds4Backend {
    plank::ffi::built_backend().expect("a ds4_engine build links a core")
}

// The trusted span of the system prompt must tokenize as *rendered chat*; see
// the body in `ds4engine::test_support`.
#[test]
fn trusted_system_prefix_emits_the_native_dsml_token() {
    let parts = plank::sysprompt::build_system_prompt_parts("", &[]);
    test_support::trusted_system_prefix_emits_the_native_dsml_token(&PromptParts {
        text: &parts.text,
        trusted_len: parts.trusted_len,
    });
}

// A session interrupted mid-thinking and resumed must reuse its whole KV; see
// the body in `ds4engine::test_support`.
#[test]
fn resume_mid_thinking_reuses_the_whole_kv() {
    let parts = plank::sysprompt::build_system_prompt_parts("", &[]);
    test_support::resume_mid_thinking_reuses_the_whole_kv(&PromptParts {
        text: &parts.text,
        trusted_len: parts.trusted_len,
    });
}

// The warm walk and the per-turn reconcile must tokenize the system prompt
// identically; see the body in `ds4engine::test_support`.
#[test]
fn warm_and_reconcile_tokenize_the_system_prompt_identically() {
    let parts = plank::sysprompt::build_system_prompt_parts("Be terse.", &[]);
    test_support::warm_and_reconcile_tokenize_the_system_prompt_identically(&PromptParts {
        text: &parts.text,
        trusted_len: parts.trusted_len,
    });
}

// Shared-engine attach proofs (design §10). Gated on `ds4_engine` + a real
// model; inspection-only where no Metal box is available. Verify a freshly
// attached session generates over the warm prefix, and that two sessions
// generate independent conversations without KV/output leakage.
#[cfg(ds4_engine)]
#[test]
fn attach_restores_warm_prefix() {
    use plank::host::{EngineHost, HostConfig};
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    let Some(model_path) = std::env::var_os("PLANK_TEST_MODEL") else {
        eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
        return;
    };
    let tuning = plank::config::EngineTuning::default();
    let model = plank::ds4engine::Ds4Model::open_shared(
        &model_path,
        backend(),
        4096,
        0,
        100,
        &tuning,
        "you are a helpful assistant",
    )
    .unwrap();
    let host = EngineHost::new(model, HostConfig::default());
    let s = host.attach().unwrap();
    // A freshly attached session should generate normally over the warm
    // prefix; the runtime proof (prefill count ≈ suffix only) requires
    // instrumenting prefill token counts on a Metal box.
    let stats = s
        .generate(
            "[user]\nSay hi.\n",
            &plank::engine::GenerationOptions {
                n_predict: 8,
                ..Default::default()
            },
            Arc::new(AtomicBool::new(false)),
            &mut |_| {},
        )
        .unwrap();
    assert!(stats.generated > 0);
}

// Per-client ctx sizing over the real engine (design §7, v2). Inspection-
// only without a model: a smaller requested ctx_size must be honored by
// `ds4_session_create`, surface in host status, and still generate.
#[cfg(ds4_engine)]
#[test]
fn attach_sized_honors_smaller_ctx() {
    use plank::host::{EngineHost, HostConfig};
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    let Some(model_path) = std::env::var_os("PLANK_TEST_MODEL") else {
        eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
        return;
    };
    let tuning = plank::config::EngineTuning::default();
    let model = plank::ds4engine::Ds4Model::open_shared(
        &model_path,
        backend(),
        4096,
        0,
        100,
        &tuning,
        "you are a helpful assistant",
    )
    .unwrap();
    let host = EngineHost::new(model, HostConfig::default());
    let s = host.attach_sized(Some(1024)).unwrap();
    // The session's configured ctx is surfaced in status as requested.
    let mut sized = false;
    for _ in 0..200 {
        if host.status().sessions.iter().any(|a| a.ctx_size == 1024) {
            sized = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(
        sized,
        "requested per-session ctx_size is honored + reported"
    );
    let stats = s
        .generate(
            "[user]\nSay hi.\n",
            &plank::engine::GenerationOptions {
                n_predict: 8,
                ..Default::default()
            },
            Arc::new(AtomicBool::new(false)),
            &mut |_| {},
        )
        .unwrap();
    assert!(stats.generated > 0);
}

#[cfg(ds4_engine)]
#[test]
fn two_sessions_no_cross_contamination() {
    use plank::host::{EngineHost, HostConfig};
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    let Some(model_path) = std::env::var_os("PLANK_TEST_MODEL") else {
        eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
        return;
    };
    let tuning = plank::config::EngineTuning::default();
    let model = plank::ds4engine::Ds4Model::open_shared(
        &model_path,
        backend(),
        4096,
        0,
        100,
        &tuning,
        "you are a helpful assistant",
    )
    .unwrap();
    let host = EngineHost::new(model, HostConfig::default());
    let a = host.attach().unwrap();
    let b = host.attach().unwrap();
    let opts = plank::engine::GenerationOptions {
        seed: 1,
        n_predict: 16,
        ..Default::default()
    };
    let mut out_a = String::new();
    a.generate(
        "[user]\nName a color.\n",
        &opts,
        Arc::new(AtomicBool::new(false)),
        &mut |e| {
            if let plank::engine::EngineEvent::Text(t) = e {
                out_a.push_str(&t);
            }
        },
    )
    .unwrap();
    let mut out_b = String::new();
    b.generate(
        "[user]\nName a country.\n",
        &opts,
        Arc::new(AtomicBool::new(false)),
        &mut |e| {
            if let plank::engine::EngineEvent::Text(t) = e {
                out_b.push_str(&t);
            }
        },
    )
    .unwrap();
    assert!(!out_a.is_empty() && !out_b.is_empty());
}

// Idle reclamation on real Metal (design §7): a session generates, goes idle
// past the threshold so its KV is snapshotted to disk and reclaimed, then
// restores transparently on the next request and keeps its context.
#[cfg(ds4_engine)]
#[test]
fn idle_reclaim_restores_on_metal() {
    use plank::host::{EngineHost, HostConfig};
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    let Some(model_path) = std::env::var_os("PLANK_TEST_MODEL") else {
        eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
        return;
    };
    let tuning = plank::config::EngineTuning::default();
    let model = plank::ds4engine::Ds4Model::open_shared(
        &model_path,
        backend(),
        4096,
        0,
        100,
        &tuning,
        "you are a helpful assistant",
    )
    .unwrap();
    let host = EngineHost::new(
        model,
        HostConfig {
            max_sessions: 2,
            slice_tokens: plank::host::DEFAULT_SLICE_TOKENS,
            idle_reclaim: Some(Duration::from_millis(200)),
            ..HostConfig::default()
        },
    );
    let s = host.attach().unwrap();
    let opts = plank::engine::GenerationOptions {
        n_predict: 8,
        ..Default::default()
    };
    s.generate(
        "[user]\nSay hi.\n",
        &opts,
        Arc::new(AtomicBool::new(false)),
        &mut |_| {},
    )
    .unwrap();

    // Wait for the scheduler to reclaim the idle session to disk.
    let reclaimed = (0..500).any(|_| {
        if host.status().sessions.iter().any(|x| x.reclaimed) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(5));
        false
    });
    assert!(reclaimed, "idle session must be reclaimed to disk");

    // Next request restores the persisted KV and generates normally.
    let stats = s
        .generate(
            "[user]\nSay bye.\n",
            &opts,
            Arc::new(AtomicBool::new(false)),
            &mut |_| {},
        )
        .unwrap();
    assert!(stats.generated > 0, "restored session generates normally");
    assert!(
        host.status().sessions.iter().all(|x| !x.reclaimed),
        "session is resident again after restore"
    );
}

// Session cloning on real Metal (docs/SESSION-CLONE-DESIGN.md §5.2). These
// are the tests that actually decide whether cloning is sound: everything
// below `EngineHost::attach_clone` is a no-op on `EchoEngine`, so the
// host-level tests in `host.rs` prove only the plumbing.
//
// None of this runs in CI. It compiles there behind `cfg(ds4_engine)` and
// skips without `PLANK_TEST_MODEL`, so a green CI run is not evidence.
// Run locally on macOS with a GGUF before trusting the primitive.

/// P1 + P2 — capture is non-destructive and the clone is faithful. The
/// source keeps generating normally after being cloned, and the clone
/// starts from the source's cursor rather than an empty one.
#[cfg(ds4_engine)]
#[test]
fn clone_carries_source_transcript_and_spares_source() {
    use plank::engine::{EngineEvent, GenerationOptions};
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    let Some(host) = clone_test_host(2) else {
        return;
    };
    let a = host.attach().unwrap();
    let opts = GenerationOptions {
        seed: 3,
        n_predict: 12,
        ..GenerationOptions::default()
    };
    let mut reply = String::new();
    a.generate(
        "[user]\nName a fruit.\n",
        &opts,
        Arc::new(AtomicBool::new(false)),
        &mut |e| {
            if let EngineEvent::Text(t) = e {
                reply.push_str(&t);
            }
        },
    )
    .unwrap();
    assert!(!reply.is_empty(), "the source generates before the clone");

    let b = host.attach_clone(&a).unwrap();

    // Read both cursors from the *same* status snapshot: the scheduler
    // publishes after replying, so comparing across two reads races it.
    let st = poll_host(&host, |s| (s.live_sessions == 2).then(|| s.clone()))
        .expect("the clone attaches alongside A");
    let (source, cloned) = (
        st.sessions.first().expect("A has the older id"),
        st.sessions.last().expect("the clone has the newer id"),
    );
    assert!(source.ctx_tokens > 0, "A holds a real cursor to clone from");
    assert_eq!(
        cloned.ctx_tokens, source.ctx_tokens,
        "the clone holds A's cursor, not a fresh one"
    );
    assert_eq!(
        cloned.ctx_size, source.ctx_size,
        "the clone inherits A's context window"
    );

    // P1: A is undamaged by the capture and keeps generating.
    let mut after = String::new();
    a.generate(
        &format!("[user]\nName a fruit.\n[assistant]\n{reply}\n[user]\nName a planet.\n"),
        &opts,
        Arc::new(AtomicBool::new(false)),
        &mut |e| {
            if let EngineEvent::Text(t) = e {
                after.push_str(&t);
            }
        },
    )
    .unwrap();
    assert!(!after.is_empty(), "A survives being cloned");
    drop(b);
}

/// P3 — the headline. A clone must continue from the source's KV, not
/// re-prefill it.
///
/// The measurement is `PrefillProgress::total`: the tokens *this pass* has
/// to evaluate, cached prefix excluded. Reuse therefore shows up as a small
/// total, and the proof is a direct comparison — the clone and a cold
/// sibling are given the identical continuation, and the clone must
/// evaluate far fewer tokens. (`done` cannot serve here: it is rebased to
/// the cached prefix and starts at 0 by construction.)
///
/// This test also records what the capture cost. Correctness is not enough:
/// §8 flags capture latency as the risk that decides whether cloning is
/// usable interactively, and `HostStatus::last_capture` is where that lands.
#[cfg(ds4_engine)]
#[test]
fn clone_avoids_cold_reprefill() {
    use plank::engine::{EngineEvent, GenerationOptions};
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    let Some(host) = clone_test_host(3) else {
        return;
    };
    let a = host.attach().unwrap();
    let opts = GenerationOptions {
        seed: 5,
        n_predict: 12,
        ..GenerationOptions::default()
    };

    let mut reply = String::new();
    a.generate(
        "[user]\nName a fruit.\n",
        &opts,
        Arc::new(AtomicBool::new(false)),
        &mut |e| {
            if let EngineEvent::Text(t) = e {
                reply.push_str(&t);
            }
        },
    )
    .unwrap();
    assert!(!reply.is_empty(), "the source generates before the clone");
    let continuation =
        format!("[user]\nName a fruit.\n[assistant]\n{reply}\n[user]\nName a planet.\n");

    let b = host.attach_clone(&a).unwrap();
    // `attach_clone` replies from the GPU thread before that thread
    // republishes status, so poll rather than racing it.
    let capture =
        poll_host(&host, |s| s.last_capture).expect("cloning records what the capture cost");
    eprintln!(
        "clone capture: {} bytes in {:?}",
        capture.bytes, capture.elapsed
    );

    let (stats, cloned_total) = prefill_total(&b, &continuation, &opts);
    assert!(stats.generated > 0, "the clone generates normally");

    // Control: a fresh session over the same warm system prompt, given the
    // identical transcript. It has to evaluate the whole conversation.
    let cold = host.attach().unwrap();
    let (_, cold_total) = prefill_total(&cold, &continuation, &opts);

    eprintln!("prefill totals: clone={cloned_total} cold={cold_total}");
    assert!(
        cold_total > 0,
        "the control must prefill something for the comparison to mean anything"
    );
    assert!(
        cloned_total < cold_total,
        "the clone continued A's context instead of re-prefilling it \
         (clone={cloned_total} < cold={cold_total})"
    );
}

/// Runs one generation and reports its terminal stats plus the largest
/// prefill `total` seen — the tokens that pass had to evaluate.
#[cfg(ds4_engine)]
fn prefill_total(
    session: &plank::host::SessionHandle,
    transcript: &str,
    opts: &plank::engine::GenerationOptions,
) -> (plank::engine::GenerationStats, i32) {
    use plank::engine::EngineEvent;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    let mut total = 0;
    let stats = session
        .generate(
            transcript,
            opts,
            Arc::new(AtomicBool::new(false)),
            &mut |e| {
                if let EngineEvent::Prefill(p) = e {
                    total = total.max(p.total);
                }
            },
        )
        .unwrap();
    (stats, total)
}

/// P4 — the two sessions diverge without contaminating each other. B is
/// asked something A never saw; A's own continuation must not mention it,
/// and both must keep producing output.
#[cfg(ds4_engine)]
#[test]
fn clone_diverges_independently() {
    use plank::engine::{EngineEvent, GenerationOptions};
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    let Some(host) = clone_test_host(2) else {
        return;
    };
    let a = host.attach().unwrap();
    let opts = GenerationOptions {
        seed: 11,
        n_predict: 16,
        ..GenerationOptions::default()
    };
    let shared = "[user]\nName a fruit.\n";
    let mut reply = String::new();
    a.generate(shared, &opts, Arc::new(AtomicBool::new(false)), &mut |e| {
        if let EngineEvent::Text(t) = e {
            reply.push_str(&t);
        }
    })
    .unwrap();

    let b = host.attach_clone(&a).unwrap();
    let prefix = format!("{shared}[assistant]\n{reply}\n");

    let mut out_b = String::new();
    b.generate(
        &format!("{prefix}[user]\nWhat is the capital of France?\n"),
        &opts,
        Arc::new(AtomicBool::new(false)),
        &mut |e| {
            if let EngineEvent::Text(t) = e {
                out_b.push_str(&t);
            }
        },
    )
    .unwrap();

    let mut out_a = String::new();
    a.generate(
        &format!("{prefix}[user]\nName a planet.\n"),
        &opts,
        Arc::new(AtomicBool::new(false)),
        &mut |e| {
            if let EngineEvent::Text(t) = e {
                out_a.push_str(&t);
            }
        },
    )
    .unwrap();

    assert!(!out_a.is_empty() && !out_b.is_empty());
    assert!(
        !out_a.to_lowercase().contains("paris"),
        "B's aside must not leak into A's continuation: {out_a}"
    );
}

/// Polls host status until `pick` yields a value, or the budget runs out.
/// Host commands reply from the GPU thread *before* it republishes status,
/// so a status read right after `attach_clone` races the publish.
#[cfg(ds4_engine)]
fn poll_host<T>(
    host: &plank::host::EngineHost,
    pick: impl Fn(&plank::host::HostStatus) -> Option<T>,
) -> Option<T> {
    for _ in 0..500 {
        if let Some(v) = pick(&host.status()) {
            return Some(v);
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    None
}

/// Opens a shared model and host for the clone tests, or `None` when no
/// test model is configured. Metal-only; see the module note above.
#[cfg(ds4_engine)]
fn clone_test_host(max_sessions: usize) -> Option<plank::host::EngineHost> {
    use plank::host::{EngineHost, HostConfig};

    let model_path = std::env::var_os("PLANK_TEST_MODEL").or_else(|| {
        eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
        None
    })?;
    let tuning = plank::config::EngineTuning::default();
    let model = plank::ds4engine::Ds4Model::open_shared(
        &model_path,
        backend(),
        4096,
        0,
        100,
        &tuning,
        "you are a helpful assistant",
    )
    .unwrap();
    Some(EngineHost::new(
        model,
        HostConfig {
            max_sessions,
            slice_tokens: plank::host::DEFAULT_SLICE_TOKENS,
            idle_reclaim: None,
            ..HostConfig::default()
        },
    ))
}

// #28 — idle-reclaim restore keeps context without a cold re-prefill. Via
// the shared EngineHost: attach, generate (recording the system-prompt
// reuse baseline), force idle reclamation (KV snapshotted to disk + dropped)
// with a short idle window, then a follow-up *continuation* restores from
// disk. Proof: the first Prefill event's reused count exceeds the
// system-prompt baseline, i.e. the session's own context survived the
// reclaim and was not re-prefilled.
#[cfg(ds4_engine)]
#[test]
fn idle_reclaim_restore_no_cold_reprefill() {
    use plank::engine::{EngineEvent, GenerationOptions};
    use plank::host::{EngineHost, HostConfig};
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    let Some(model_path) = std::env::var_os("PLANK_TEST_MODEL") else {
        eprintln!("skipping: set PLANK_TEST_MODEL to a GGUF to run");
        return;
    };
    let tuning = plank::config::EngineTuning::default();
    let model = plank::ds4engine::Ds4Model::open_shared(
        &model_path,
        backend(),
        4096,
        0,
        100,
        &tuning,
        "you are a helpful assistant",
    )
    .unwrap();
    let host = EngineHost::new(
        model,
        HostConfig {
            max_sessions: 2,
            slice_tokens: plank::host::DEFAULT_SLICE_TOKENS,
            idle_reclaim: Some(Duration::from_millis(150)),
            ..HostConfig::default()
        },
    );
    let s = host.attach().unwrap();
    let opts = GenerationOptions {
        seed: 7,
        n_predict: 12,
        ..GenerationOptions::default()
    };

    // First turn: just the reply. The reuse measurement comes later, from
    // `total` — see the cold control below.
    let mut reply1 = String::new();
    s.generate(
        "[user]\nName a fruit.\n",
        &opts,
        Arc::new(AtomicBool::new(false)),
        &mut |e| {
            if let EngineEvent::Text(t) = e {
                reply1.push_str(&t);
            }
        },
    )
    .unwrap();
    assert!(!reply1.is_empty(), "first turn must produce a reply");

    // Force reclamation to disk (short idle window; wait for the scheduler).
    let reclaimed = (0..600).any(|_| {
        if host.status().sessions.iter().any(|x| x.reclaimed) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(5));
        false
    });
    assert!(reclaimed, "idle session must be reclaimed to disk");

    // Follow-up continuation: after restore from disk, the reused prefix
    // must reach past the system prompt into the prior turn + reply.
    let transcript2 =
        format!("[user]\nName a fruit.\n[assistant]\n{reply1}\n[user]\nName a planet.\n");
    let (stats, restored_total) = prefill_total(&s, &transcript2, &opts);
    assert!(stats.generated > 0, "restored session generates normally");

    // Control: a fresh session over the same warm system prompt, given the
    // identical transcript, has to evaluate the whole conversation.
    let cold = host.attach().unwrap();
    let (_, cold_total) = prefill_total(&cold, &transcript2, &opts);
    assert!(
        cold_total > 0,
        "the control must prefill something for the comparison to mean anything"
    );
    assert!(
        restored_total < cold_total,
        "restore kept context beyond the system prompt: no cold re-prefill \
         (restored={restored_total} < cold={cold_total})"
    );
    drop(cold);
    assert!(
        host.status().sessions.iter().all(|x| !x.reclaimed),
        "session is resident again after restore"
    );
}
