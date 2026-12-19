// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The Gemma and Flint families live in this crate, each behind its feature,
//! so an engine plugin can link them without the plank root.

#[cfg(feature = "gemma")]
#[test]
fn gemma_engine_resolves() {
    let none: Option<native_engine::gemmaengine::GemmaEngine> = None;
    assert!(none.is_none());
}

#[cfg(feature = "flint")]
#[test]
fn flint_engine_resolves() {
    let none: Option<native_engine::flintengine::FlintEngine> = None;
    assert!(none.is_none());
}

/// `NemoChonk` on the CPU stepper, through `NativeEngine`, on the toy GGUF
/// (byte tokens, real control ids), plus one ignored run on the real model.
#[cfg(feature = "nemochonk")]
mod nemochonk {
    use std::cell::Cell;
    use std::path::{Path, PathBuf};

    use engine_api::Backend;
    use engine_api::engine::{Engine, EngineEvent, GenerationOptions, Prompt, ThinkMode};
    use native_engine::nativeengine::NativeSession;
    use native_engine::nemochonkengine::{self, METAL_REFUSAL, NemoEngine};
    use qwen4_engine::nemochonk::toy::{self, ToyDims};
    use qwen4_engine::qwen4::payload::{self, Shape};

    /// The toy at `n_ctx` 512 in a temp file unique to the test, removed on
    /// drop.
    struct Toy(PathBuf);

    impl Toy {
        fn new(tag: &str) -> Self {
            let p = std::env::temp_dir().join(format!(
                "plank-nemochonk-{tag}-{}-{:?}.gguf",
                std::process::id(),
                std::thread::current().id()
            ));
            let dims = ToyDims {
                n_ctx: 512,
                ..ToyDims::default()
            };
            toy::write_with(&p, &dims).expect("write toy");
            Self(p)
        }

        fn path(&self) -> &Path {
            &self.0
        }

        /// A fresh engine on the toy, reasoning off (the passes run off too,
        /// so none is the closed-think recovery).
        fn engine(&self) -> NemoEngine {
            let mut e = nemochonkengine::open(self.path(), 512, None).expect("open toy");
            e.set_think_mode(ThinkMode::Off);
            e
        }
    }

    impl Drop for Toy {
        fn drop(&mut self) {
            std::fs::remove_file(&self.0).ok();
        }
    }

    fn opts(n: i32) -> GenerationOptions {
        GenerationOptions {
            n_predict: n,
            ctx_size: 512,
            temperature: 0.0,
            think_mode: ThinkMode::Off,
            mtp: false,
            ..GenerationOptions::default()
        }
    }

    fn run(e: &mut NemoEngine, flat: &str, n: i32) -> String {
        let mut text = String::new();
        e.generate(
            Prompt::Flat(flat),
            &opts(n),
            &|| false,
            &|| true,
            &mut |ev| {
                if let EngineEvent::Text(t) = ev {
                    text.push_str(&t);
                }
            },
        )
        .expect("generate");
        text
    }

    fn assert_finite(l: &[f32]) {
        assert!(l.iter().all(|x| x.is_finite()), "non-finite logits");
    }

    /// The transcript's ids as the session's `u32`s.
    fn transcript_ids(e: &NemoEngine) -> Vec<u32> {
        e.transcript
            .tokens()
            .iter()
            .map(|&t| u32::try_from(t).expect("id"))
            .collect()
    }

    const T1: &str = "[system]\nBe brief.\n[user]\nhi there\n";

    #[test]
    fn nemochonk_toy_generates_and_reuses_the_prefix() {
        let toy = Toy::new("reuse");
        let mut e = toy.engine();
        assert_eq!(e.model_name(), "NemoChonk toy");
        assert!(e.kv_truncates_exactly());
        let reply = run(&mut e, T1, 6);
        let live = e.session.tokens().len();
        assert!(live > 0);
        assert_eq!(transcript_ids(&e), e.session.tokens());
        let t2 = format!("{T1}[assistant]\n{reply}\n[user]\nmore\n");
        let probe = e.kv_reuse_probe(&t2, ThinkMode::Off).expect("probe");
        assert!(probe.common > 0, "{probe:?}");
        assert!(!probe.rebuilds_from_zero(), "{probe:?}");
        let before = e.session.tokens()[..usize::try_from(probe.common).unwrap()].to_vec();
        run(&mut e, &t2, 4);
        assert_eq!(
            &e.session.tokens()[..before.len()],
            &before[..],
            "the reused prefix was kept"
        );
        assert!(
            e.session.last_replay() <= 64,
            "a cut replays at most one checkpoint interval, not the prompt ({})",
            e.session.last_replay()
        );
    }

    #[test]
    fn nemochonk_toy_truncate_is_exact() {
        let toy = Toy::new("trunc");
        let mut e = toy.engine();
        run(&mut e, T1, 8);
        let toks = e.session.tokens().to_vec();
        assert!(toks.len() > 40, "{}", toks.len());
        for k in [toks.len() - 3, 37, 5] {
            assert_eq!(e.session.truncate(k), k);
            let got = e.session.step(toks[k]).expect("step after cut");
            let mut fresh = toy.engine();
            fresh
                .session
                .prefill(&toks[..k], &|| false)
                .expect("fresh prefill");
            let want = fresh.session.step(toks[k]).expect("fresh step");
            assert_finite(&want);
            assert!(
                got.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "logits after a cut to {k} differ from a fresh run"
            );
        }
    }

    #[test]
    fn nemochonk_toy_snapshot_restores_bit_exact() {
        let toy = Toy::new("snap");
        let mut a = toy.engine();
        run(&mut a, T1, 6);
        let kv = a.get_kv().expect("snapshot");
        let mut b = toy.engine();
        b.set_kv(&kv).expect("restore");
        assert_eq!(b.session.tokens(), a.session.tokens());
        assert_eq!(transcript_ids(&b), transcript_ids(&a));
        let next = 38 + u32::from(b'x');
        let la = a.session.step(next).expect("step a");
        let lb = b.session.step(next).expect("step b");
        assert_finite(&la);
        assert!(
            la.iter().zip(&lb).all(|(x, y)| x.to_bits() == y.to_bits()),
            "restored logits differ"
        );
        // and the restored engine reuses the whole prefix on the next turn
        let probe = b.kv_reuse_probe(T1, ThinkMode::Off).expect("probe");
        assert!(probe.common > 0 && !probe.rebuilds_from_zero(), "{probe:?}");
    }

    #[test]
    fn nemochonk_refuses_metal_until_plan4() {
        let toy = Toy::new("metal");
        let err = nemochonkengine::open(toy.path(), 512, Some(Backend::Metal))
            .expect_err("metal refused");
        assert_eq!(err.to_string(), METAL_REFUSAL);
        assert!(nemochonkengine::open(toy.path(), 512, Some(Backend::Cuda)).is_err());
        let cpu = nemochonkengine::open(toy.path(), 512, Some(Backend::Cpu)).expect("cpu");
        assert!(cpu.is_local());
        // the shared Metal-first default never reaches a Metal path
        if cfg!(target_os = "macos") {
            let err = NemoEngine::open(toy.path(), 512, None).expect_err("metal device");
            assert_eq!(err.to_string(), METAL_REFUSAL);
        }
    }

    #[test]
    fn a_qwen4_snapshot_does_not_restore_into_nemochonk() {
        let toy = Toy::new("qwen4snap");
        let mut e = toy.engine();
        run(&mut e, T1, 4);
        let mut blob = e.session.snapshot().expect("snapshot");
        let rows = u32::try_from(e.session.tokens().len()).unwrap();
        let header = payload::header_for(&Shape::QWEN4, 512, 0, rows);
        for (i, w) in header.iter().enumerate() {
            blob[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let before = e.session.tokens().to_vec();
        assert!(e.session.restore(&blob).is_err());
        assert_eq!(
            e.session.tokens(),
            &before[..],
            "a refused restore changes nothing"
        );
        // only the tag differs from a good blob, and that alone is refused
        let mut tagged = e.session.snapshot().expect("snapshot");
        tagged[48..52].copy_from_slice(&payload::PAYLOAD_TAG.to_le_bytes());
        assert!(e.session.restore(&tagged).is_err());
        run(&mut e, T1, 2);
    }

    /// A pass interrupted right after its prefill writes nothing, so no
    /// reply is recorded; the next turn, with or without an empty assistant
    /// section, reuses the prompt and keeps transcript and KV in step.
    #[test]
    fn an_empty_reply_keeps_the_transcript_and_the_kv_consistent() {
        let toy = Toy::new("empty");
        for empty_assistant in [false, true] {
            let mut e = toy.engine();
            let done = Cell::new(false);
            let stats = e
                .generate(
                    Prompt::Flat(T1),
                    &opts(8),
                    &|| done.get(),
                    &|| true,
                    &mut |ev| match ev {
                        EngineEvent::Prefill(p) if p.total > 0 && p.done == p.total => {
                            done.set(true);
                        }
                        EngineEvent::Text(t) => assert!(t.is_empty(), "wrote {t:?}"),
                        _ => {}
                    },
                )
                .expect("generate");
            assert!(stats.interrupted);
            assert_eq!(stats.generated, 0);
            let live = e.session.tokens().len();
            assert_eq!(transcript_ids(&e), e.session.tokens());
            let t2 = if empty_assistant {
                format!("{T1}[assistant]\n\n[user]\nagain\n")
            } else {
                format!("{T1}[user]\nagain\n")
            };
            let probe = e.kv_reuse_probe(&t2, ThinkMode::Off).expect("probe");
            assert_eq!(
                (probe.live, probe.common),
                (i32::try_from(live).unwrap(), i32::try_from(live).unwrap()),
                "empty_assistant={empty_assistant}"
            );
            run(&mut e, &t2, 4);
            let ids = transcript_ids(&e);
            let held = e.session.tokens();
            assert!(held.len() > live);
            assert_eq!(
                &ids[..held.len().min(ids.len())],
                &held[..held.len().min(ids.len())]
            );
        }
    }

    /// `$NEMOCHONK_GGUF`, else the default install.
    fn real_gguf() -> Option<PathBuf> {
        let p = std::env::var_os("NEMOCHONK_GGUF")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|h| {
                    PathBuf::from(h)
                        .join(".plank/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf")
                })
            })?;
        p.exists().then_some(p)
    }

    #[test]
    #[ignore = "long: opens the 53 GB NemoChonk GGUF"]
    fn nemochonk_real_says_paris() {
        let Some(path) = real_gguf() else {
            println!("skipped: no NemoChonk GGUF");
            return;
        };
        let t = std::time::Instant::now();
        let mut e = nemochonkengine::open(&path, 2048, None).expect("open");
        // Low effort with reasoning allowed: under `Off` `[THINK]` is banned
        // and the model, which still wants to reason, opens with
        // `[TOOL_CALLS]` and writes its reasoning as prose instead.
        e.set_think_mode(ThinkMode::Low);
        println!(
            "open: {:.1}s ({}); checkpoint {} MiB, {} kept",
            t.elapsed().as_secs_f64(),
            e.model_name(),
            e.session.ckpt_bytes() >> 20,
            e.session.checkpoint_budget()
        );
        let flat =
            "[system]\nAnswer in one short sentence.\n[user]\nWhat is the capital of France?\n";
        let mut text = String::new();
        let mut prefill = (0, 0.0);
        let t = std::time::Instant::now();
        let stats = e
            .generate(
                Prompt::Flat(flat),
                &GenerationOptions {
                    think_mode: ThinkMode::Low,
                    ..opts(256)
                },
                &|| false,
                &|| true,
                &mut |ev| match ev {
                    EngineEvent::Text(s) => {
                        print!("{s}");
                        text.push_str(&s);
                    }
                    EngineEvent::Prefill(p) => prefill = (p.total, p.tps),
                    _ => {}
                },
            )
            .expect("generate");
        println!();
        println!(
            "prompt {} tokens at {:.2} tok/s; {} generated at {:.2} tok/s; pass {:.1}s",
            prefill.0,
            prefill.1,
            stats.generated,
            stats.tps,
            t.elapsed().as_secs_f64()
        );
        assert!(text.contains("Paris"), "{text:?}");
    }
}
