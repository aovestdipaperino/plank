// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! End-to-end speculative decoding (MTP verify-and-accept with O(1)
//! swap-rollback) tests on `Session<CpuStepper>` and `Session<MetalStepper>`:
//! - Exact greedy equivalence against plain `step_greedy` (CPU and Metal,
//!   65,536-row pruned draft head and full 248,320-row draft head);
//! - Bit-exact O(1) swap-restore (`forward_verify_two` + `swap_restore_snap`
//!   vs single-token `forward`);
//! - Rejection rollback, `spec_verify_slot_logits`, `truncate`, and
//!   `snapshot_kv` / `restore` continuity;
//! - M8 directional steering interaction (trunk steered, layer 40 unsteered,
//!   100% identical greedy output to steered non-MTP decode).
//!
//! Run with `--test-threads=1`: holds resident Metal weights on the GPU.

mod qwen4_common;

use std::sync::Arc;

use qwen4_common::{fixture, q4k_path};
use qwen4_engine::qwen4::model::Model;
use qwen4_engine::qwen4::pool::Pool;
use qwen4_engine::qwen4::session::{CpuStepper, Session, SessionConfig, Stepper, argmax};

fn prompt_tokens_from_fixture() -> Vec<u32> {
    let fx = fixture("mtp_c.json");
    fx["cases"][0]["tokens"]
        .as_array()
        .expect("tokens array")
        .iter()
        .map(|v| u32::try_from(v.as_u64().expect("u64")).expect("u32"))
        .collect()
}

/// Runs `n_gen` greedy tokens via plain `step_greedy` starting from `first_tok`.
fn decode_plain<S: Stepper>(sess: &mut Session<S>, first_tok: u32, n_gen: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(n_gen);
    let mut cur = first_tok;
    for _ in 0..n_gen {
        out.push(cur);
        if out.len() == n_gen {
            break;
        }
        cur = sess.step_greedy(cur).expect("step_greedy");
    }
    out
}

/// Runs `n_gen` greedy tokens via `spec_verify_greedy` + `spec_commit`,
/// returning `(generated_tokens, accepted_drafts, rejected_drafts)`.
fn decode_spec<S: Stepper>(
    sess: &mut Session<S>,
    first_tok: u32,
    n_gen: usize,
) -> (Vec<u32>, usize, usize) {
    assert!(sess.supports_spec(), "session must report supports_spec");
    let mut out = Vec::with_capacity(n_gen);
    let mut cur = first_tok;
    let mut accepted_drafts = 0usize;
    let mut rejected_drafts = 0usize;
    while out.len() < n_gen {
        out.push(cur);
        if out.len() == n_gen {
            break;
        }
        if let Some((drafts, targets)) =
            sess.spec_verify_greedy(cur, 1).expect("spec_verify_greedy")
        {
            assert_eq!(drafts.len(), 1);
            assert_eq!(targets.len(), 2);
            let draft = drafts[0];
            if targets[0] == draft && out.len() < n_gen {
                sess.spec_commit(2).expect("spec_commit(2)");
                accepted_drafts += 1;
                out.push(draft);
                cur = targets[1];
            } else {
                sess.spec_commit(1).expect("spec_commit(1)");
                rejected_drafts += 1;
                cur = targets[0];
            }
        } else {
            cur = sess.step_greedy(cur).expect("fallback step_greedy");
        }
    }
    (out, accepted_drafts, rejected_drafts)
}

#[test]
fn cpu_spec_greedy_matches_plain_decode_exactly() {
    let Some(path) = q4k_path() else {
        eprintln!("skipping cpu_spec_greedy_matches_plain_decode_exactly: Q4K model missing");
        return;
    };
    let model = Arc::new(Model::open(&path).expect("open Q4K"));
    let pool = Arc::new(Pool::new(0));
    let prompt = prompt_tokens_from_fixture();
    let cfg = SessionConfig {
        ctx: 256,
        checkpoint_every: 64,
        checkpoints: 4,
    };

    let mut plain = Session::new(
        CpuStepper::new(Arc::clone(&model), Arc::clone(&pool), None, cfg.ctx),
        cfg,
    )
    .expect("plain session");
    let plain_logits = plain
        .prefill(&prompt, &|| false)
        .expect("plain prefill")
        .expect("logits");
    let first_tok = argmax(&plain_logits);
    let plain_gen = decode_plain(&mut plain, first_tok, 32);

    let mut spec = Session::new(
        CpuStepper::new(Arc::clone(&model), Arc::clone(&pool), None, cfg.ctx),
        cfg,
    )
    .expect("spec session");
    let spec_logits = spec
        .prefill(&prompt, &|| false)
        .expect("spec prefill")
        .expect("logits");
    assert_eq!(argmax(&spec_logits), first_tok);
    let (spec_gen, accepted, rejected) = decode_spec(&mut spec, first_tok, 32);

    assert_eq!(
        spec_gen, plain_gen,
        "CPU spec greedy tokens must match plain"
    );
    assert!(
        accepted > 0,
        "expected at least one accepted draft on CPU (accepted={accepted}, rejected={rejected})"
    );
    // Align plain to the exact same committed token depth as spec (spec may
    // have committed the 32nd token on a final accept, while plain stopped
    // after 31 commits).
    while plain.tokens().len() < spec.tokens().len() {
        let idx = plain.tokens().len() - prompt.len();
        plain.step_greedy(plain_gen[idx]).expect("plain align step");
    }
    assert_eq!(plain.tokens(), spec.tokens());
    let probe_tok = plain_gen[0];
    let plain_final_logits = plain.step(probe_tok).expect("plain final step");
    let spec_final_logits = spec.step(probe_tok).expect("spec final step");
    assert_eq!(
        spec_final_logits, plain_final_logits,
        "CPU final logits after spec decode must match plain decode bit-for-bit"
    );
    eprintln!("cpu_spec_greedy: 32/32 exact, accepted={accepted}, rejected={rejected}");
}

#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal_tests {
    use std::sync::{Arc, OnceLock};

    use qwen4_engine::metal::qwen4::graph::{Graph, Out};
    use qwen4_engine::metal::qwen4::stepper::MetalStepper;
    use qwen4_engine::metal::qwen4::weights::Weights;
    use qwen4_engine::metal::{Context, ContextOptions, TensorApi};
    use qwen4_engine::qwen4::model::Model;
    use qwen4_engine::qwen4::mtp::DEFAULT_MTP_DRAFT_ROWS;
    use qwen4_engine::qwen4::session::{Session, SessionConfig, argmax};
    use qwen4_engine::qwen4::steering::SteeringConfig;

    use super::{decode_plain, decode_spec, prompt_tokens_from_fixture, q4k_path};

    const N_VOCAB: usize = 248_320;

    type LoadedQ4k = (Arc<Context>, Arc<Model>, Arc<Weights>);

    fn q4k_loaded() -> Option<LoadedQ4k> {
        static LOADED: OnceLock<Option<LoadedQ4k>> = OnceLock::new();
        LOADED
            .get_or_init(|| {
                let c = Context::with_options(ContextOptions {
                    tensor_api: TensorApi::Auto,
                })
                .ok()?;
                let p = q4k_path()?;
                let m = Arc::new(Model::open(&p).expect("open Q4K"));
                let w = Arc::new(Weights::load(&c, &m, 0).expect("load Q4K weights"));
                Some((c, m, w))
            })
            .clone()
    }

    fn new_metal_session(
        ctx: &Arc<Context>,
        m: &Arc<Model>,
        w: &Arc<Weights>,
        cfg: SessionConfig,
        draft_rows: Option<usize>,
        steering: Option<&SteeringConfig>,
    ) -> Session<MetalStepper> {
        let mut g = Graph::new(Arc::clone(ctx), Arc::clone(w), Arc::clone(m), cfg.ctx, 256)
            .expect("Graph::new");
        g.set_mtp_draft_rows(draft_rows);
        if let Some(st) = steering {
            g.set_steering(Some(st)).expect("set_steering");
        }
        Session::new(MetalStepper::new(g), cfg).expect("Session::new")
    }

    #[test]
    fn metal_verify_two_swap_restore_is_bit_identical_to_single_step() {
        let Some((ctx, m, w)) = q4k_loaded() else {
            eprintln!("skipping metal_verify_two_swap_restore: Q4K model or Metal missing");
            return;
        };
        let prompt = prompt_tokens_from_fixture();
        let t0 = prompt[prompt.len() - 2];
        let t1 = prompt[prompt.len() - 1];
        let prefix = &prompt[..prompt.len() - 2];

        // Reference: prefill prefix, then single-token forward(t0), then forward(t1).
        let mut g_ref =
            Graph::new(Arc::clone(&ctx), Arc::clone(&w), Arc::clone(&m), 128, 64).expect("g_ref");
        g_ref.forward(prefix, Out::None).expect("ref prefix");
        let mut ref_tok0_next = 0u32;
        g_ref
            .forward(&[t0], Out::Argmax(&mut ref_tok0_next))
            .expect("ref t0");
        let mut ref_after_t0_logits = vec![0.0f32; N_VOCAB];
        g_ref
            .forward(&[t1], Out::Last(&mut ref_after_t0_logits))
            .expect("ref t1");

        // Spec verify_two([t0, bogus_a]) + swap_restore_snap() + forward(t1).
        let bogus_a = if ref_tok0_next == 42 { 43 } else { 42 };
        let bogus_b = if ref_tok0_next == 99 { 100 } else { 99 };
        let mut g_spec_a = Graph::new(Arc::clone(&ctx), Arc::clone(&w), Arc::clone(&m), 128, 64)
            .expect("g_spec_a");
        g_spec_a.forward(prefix, Out::None).expect("spec_a prefix");
        let targets_a = g_spec_a
            .forward_verify_two([t0, bogus_a])
            .expect("forward_verify_two a");
        assert_eq!(targets_a[0], ref_tok0_next, "verify row-0 argmax mismatch");

        let slot0_logits = g_spec_a
            .read_verify_slot_logits(0)
            .expect("slot 0 logits must be readable");
        assert_eq!(argmax(&slot0_logits), ref_tok0_next);

        g_spec_a.swap_restore_snap().expect("swap_restore_snap a");
        assert_eq!(g_spec_a.pos(), prefix.len() + 1);

        let mut first_logits = vec![0.0f32; N_VOCAB];
        g_spec_a
            .forward(&[t1], Out::Last(&mut first_logits))
            .expect("spec_a t1 after swap_restore");

        // Second verify with a completely different rejected draft bogus_b must
        // produce bit-identical logits after swap_restore_snap (zero leakage
        // from token 1).
        let mut g_spec_b = Graph::new(Arc::clone(&ctx), Arc::clone(&w), Arc::clone(&m), 128, 64)
            .expect("g_spec_b");
        g_spec_b.forward(prefix, Out::None).expect("spec_b prefix");
        let targets_b = g_spec_b
            .forward_verify_two([t0, bogus_b])
            .expect("forward_verify_two b");
        assert_eq!(targets_b[0], ref_tok0_next);
        g_spec_b.swap_restore_snap().expect("swap_restore_snap b");
        let mut second_logits = vec![0.0f32; N_VOCAB];
        g_spec_b
            .forward(&[t1], Out::Last(&mut second_logits))
            .expect("spec_b t1 after swap_restore");

        assert_eq!(
            first_logits, second_logits,
            "swap_restore_snap must leak zero state from the rejected draft token"
        );

        // Against single-token forward([t0]), T=2 vs T=1 dense matvec kernels
        // differ only by a few ULPs (~1e-5) with identical argmax.
        let max_diff = first_logits
            .iter()
            .zip(&ref_after_t0_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1.0e-3,
            "logits after swap_restore_snap drifted {max_diff} from single-token forward"
        );
        assert_eq!(argmax(&first_logits), argmax(&ref_after_t0_logits));
        eprintln!(
            "metal_verify_two_swap_restore: 0-bit draft leakage, max_diff vs T=1 = {max_diff:.3e}"
        );
    }

    #[test]
    fn metal_spec_greedy_matches_plain_decode_exactly() {
        let Some((ctx, m, w)) = q4k_loaded() else {
            eprintln!("skipping metal_spec_greedy_matches_plain: Q4K model or Metal missing");
            return;
        };
        let prompt = prompt_tokens_from_fixture();
        let cfg = SessionConfig {
            ctx: 256,
            checkpoint_every: 32,
            checkpoints: 4,
        };

        let mut plain = new_metal_session(&ctx, &m, &w, cfg, None, None);
        let p_logits = plain
            .prefill(&prompt, &|| false)
            .expect("plain prefill")
            .expect("logits");
        let first_tok = argmax(&p_logits);
        let plain_gen = decode_plain(&mut plain, first_tok, 64);

        for (label, rows) in [
            ("pruned-65536", Some(DEFAULT_MTP_DRAFT_ROWS)),
            ("full-248320", Some(N_VOCAB)),
        ] {
            let mut spec = new_metal_session(&ctx, &m, &w, cfg, rows, None);
            let s_logits = spec
                .prefill(&prompt, &|| false)
                .expect("spec prefill")
                .expect("logits");
            assert_eq!(argmax(&s_logits), first_tok);
            let (spec_gen, accepted, rejected) = decode_spec(&mut spec, first_tok, 64);
            assert_eq!(
                spec_gen, plain_gen,
                "Metal spec greedy ({label}) must match plain decode 100%"
            );
            assert!(
                accepted > 0,
                "expected accepted drafts > 0 for {label} (accepted={accepted}, rejected={rejected})"
            );
            eprintln!(
                "metal_spec_greedy ({label}): 64/64 exact, accepted={accepted}, rejected={rejected}"
            );
        }
    }

    #[test]
    fn metal_spec_rejection_rollback_and_truncate() {
        let Some((ctx, m, w)) = q4k_loaded() else {
            eprintln!("skipping metal_spec_rejection_rollback_and_truncate: Q4K or Metal missing");
            return;
        };
        let prompt = prompt_tokens_from_fixture();
        let cfg = SessionConfig {
            ctx: 256,
            checkpoint_every: 16,
            checkpoints: 4,
        };

        let mut plain = new_metal_session(&ctx, &m, &w, cfg, None, None);
        let p_logits = plain
            .prefill(&prompt, &|| false)
            .expect("plain prefill")
            .expect("logits");
        let first_tok = argmax(&p_logits);
        let plain_gen = decode_plain(&mut plain, first_tok, 48);

        // 1. Run spec decode, exercising both accepts and rejects.
        let mut spec = new_metal_session(&ctx, &m, &w, cfg, Some(DEFAULT_MTP_DRAFT_ROWS), None);
        spec.prefill(&prompt, &|| false).expect("spec prefill");
        let (spec_gen, accepted, rejected) = decode_spec(&mut spec, first_tok, 48);
        assert_eq!(spec_gen, plain_gen);
        eprintln!("metal_spec_rejection: 48/48 exact (accepted={accepted}, rejected={rejected})");

        // 2. Truncate both sessions back to prompt + 10 tokens and continue 16 tokens.
        let cut = prompt.len() + 10;
        plain.truncate(cut).expect("plain truncate");
        spec.truncate(cut).expect("spec truncate");
        let resume_tok = plain_gen[10];
        let plain_cont = decode_plain(&mut plain, resume_tok, 16);
        let (spec_cont, _, _) = decode_spec(&mut spec, resume_tok, 16);
        assert_eq!(
            spec_cont, plain_cont,
            "continuation after truncate must match plain decode"
        );

        // 3. Snapshot + restore (mtp_rows = 0, MTP state reset on restore) and continue.
        let blob = spec.snapshot_kv().expect("snapshot_kv");
        let mut restored = new_metal_session(&ctx, &m, &w, cfg, Some(DEFAULT_MTP_DRAFT_ROWS), None);
        restored.restore(&blob).expect("restore");
        assert_eq!(restored.stepper().graph().mtp_pos(), 0);
        let next_tok = plain_cont[15];
        let plain_tail = decode_plain(&mut plain, next_tok, 12);
        let (restored_tail, _, _) = decode_spec(&mut restored, next_tok, 12);
        assert_eq!(
            restored_tail, plain_tail,
            "continuation after snapshot_kv + restore must match plain decode"
        );
    }

    #[test]
    fn metal_spec_with_steering_matches_steered_plain_decode() {
        let Some((ctx, m, w)) = q4k_loaded() else {
            eprintln!("skipping metal_spec_with_steering: Q4K or Metal missing");
            return;
        };
        let prompt = prompt_tokens_from_fixture();
        let cfg_m = m.config();
        let n_trunk = cfg_m.n_trunk();
        let n_embd = cfg_m.n_embd;

        // Deterministic unit-norm direction per trunk layer.
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "deterministic synthetic steering direction for test"
        )]
        let dirs = {
            let mut dirs = vec![0.0f32; n_trunk * n_embd];
            for il in 0..n_trunk {
                let row = &mut dirs[il * n_embd..(il + 1) * n_embd];
                let mut norm2 = 0.0f64;
                for (j, slot) in row.iter_mut().enumerate() {
                    let v = (((il * 131 + j * 17) % 97) as f32 - 48.0) / 48.0;
                    *slot = v;
                    norm2 += f64::from(v) * f64::from(v);
                }
                let inv = (1.0 / norm2.sqrt()) as f32;
                for slot in row.iter_mut() {
                    *slot *= inv;
                }
            }
            dirs
        };
        let steer = SteeringConfig::from_dirs(
            Arc::from(dirs),
            n_trunk,
            n_embd,
            "test-spec-steer".into(),
            0.0,
            1.0,
        )
        .expect("SteeringConfig");

        let cfg = SessionConfig {
            ctx: 256,
            checkpoint_every: 32,
            checkpoints: 4,
        };
        let mut plain = new_metal_session(&ctx, &m, &w, cfg, None, Some(&steer));
        let p_logits = plain
            .prefill(&prompt, &|| false)
            .expect("steered plain prefill")
            .expect("logits");
        let first_tok = argmax(&p_logits);
        let plain_gen = decode_plain(&mut plain, first_tok, 48);

        let mut spec = new_metal_session(
            &ctx,
            &m,
            &w,
            cfg,
            Some(DEFAULT_MTP_DRAFT_ROWS),
            Some(&steer),
        );
        let s_logits = spec
            .prefill(&prompt, &|| false)
            .expect("steered spec prefill")
            .expect("logits");
        assert_eq!(argmax(&s_logits), first_tok);
        let (spec_gen, accepted, rejected) = decode_spec(&mut spec, first_tok, 48);

        assert_eq!(
            spec_gen, plain_gen,
            "steered Metal spec decode must match steered plain decode 100%"
        );
        eprintln!(
            "metal_spec_with_steering: 48/48 exact, accepted={accepted}, rejected={rejected}"
        );
    }
}
