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

/// `NemoChonk` on its default device (Metal on a Mac with a real GPU, else
/// the CPU stepper), through `NativeEngine`, on the toy GGUF
/// (byte tokens, real control ids), plus one ignored run on the real model.
#[cfg(feature = "nemochonk")]
mod nemochonk {
    use std::cell::Cell;
    use std::path::{Path, PathBuf};

    use engine_api::Backend;
    use engine_api::engine::{Engine, EngineEvent, GenerationOptions, Prompt, ThinkMode};
    use native_engine::nativeengine::NativeSession;
    use native_engine::nemochonkengine::{self, NemoEngine};
    use qwen4_engine::nemochonk::toy::{self, ToyDims, ToyShape};
    use qwen4_engine::qwen4::payload::{self, Shape};

    /// The toy at `n_ctx` 512 in a temp file unique to the test, removed on
    /// drop.
    struct Toy(PathBuf);

    impl Toy {
        /// The small toy, which only the CPU runs.
        fn new(tag: &str) -> Self {
            Self::with_shape(tag, ToyShape::SMALL)
        }

        /// The toy at the Metal widths (attention heads of 256), which both
        /// backends run, with the indexer's top-k at 16 (Task 8's Metal toy).
        fn metal(tag: &str) -> Self {
            Self::with_shape(&format!("{tag}-metal"), ToyShape::METAL)
        }

        fn with_shape(tag: &str, shape: ToyShape) -> Self {
            let p = std::env::temp_dir().join(format!(
                "plank-nemochonk-{tag}-{}-{:?}.gguf",
                std::process::id(),
                std::thread::current().id()
            ));
            let dims = ToyDims {
                n_ctx: 512,
                shape,
                idx_top_k: if shape == ToyShape::METAL { 16 } else { 4 },
                ..ToyDims::default()
            };
            toy::write_with(&p, &dims).expect("write toy");
            Self(p)
        }

        fn path(&self) -> &Path {
            &self.0
        }

        /// A fresh engine on the toy on the CPU, reasoning off (the passes
        /// run off too, so none is the closed-think recovery). The tests
        /// that use it pin the CPU's bit-exactness: a cut equals a fresh
        /// run whatever the span boundaries, which Metal's chunked
        /// kernels do not promise.
        fn engine(&self) -> NemoEngine {
            let mut e = NemoEngine::open(self.path(), 512, Some(Backend::Cpu)).expect("open toy");
            e.set_think_mode(ThinkMode::Off);
            e
        }

        /// A fresh engine on the default device, reasoning off.
        fn default_engine(&self) -> NemoEngine {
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
            "the cut restored a nearby checkpoint rather than replaying the prompt ({})",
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

    /// Whether this machine has a real (not paravirtual) Metal GPU, where
    /// the family opens on Metal by default.
    fn real_gpu() -> bool {
        #[cfg(target_os = "macos")]
        {
            qwen4_engine::metal::Context::new()
                .is_ok_and(|c| !qwen4_engine::metal::is_paravirtual(&c))
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    /// With no device chosen the generic opener (the root's
    /// `make_native_engine`, the GPU-yield reopen) puts the family on Metal
    /// on a Mac with a real GPU, on the CPU otherwise; `--cpu` is honoured
    /// and `--cuda` refused naming `--cpu` and `--metal`.
    #[test]
    fn nemochonk_toy_runs_on_metal_by_default() {
        let toy = Toy::metal("default");
        let err = NemoEngine::open(toy.path(), 512, Some(Backend::Cuda)).expect_err("cuda");
        assert_eq!(
            err.to_string(),
            "nemo has no CUDA kernels yet; run it with --cpu (or --metal on macOS)"
        );
        let cpu = NemoEngine::open(toy.path(), 512, Some(Backend::Cpu)).expect("cpu");
        assert!(cpu.is_local());
        assert_eq!(cpu.device_name(), "cpu");
        assert!(!cpu.session.on_metal());
        let want = if real_gpu() { "metal" } else { "cpu" };
        if want == "cpu" {
            println!("no real Metal GPU here: the default device is the CPU");
        }
        let mut auto = toy.default_engine();
        assert_eq!(auto.device_name(), want);
        assert_eq!(auto.session.on_metal(), want == "metal");
        let alias = nemochonkengine::open(toy.path(), 512, None).expect("alias");
        assert_eq!(alias.device_name(), want);
        // it generates, and an explicit --metal is the same engine
        let text = run(&mut auto, T1, 6);
        assert!(auto.session.tokens().len() > 6, "{text:?}");
        if want == "metal" {
            let m = NemoEngine::open(toy.path(), 512, Some(Backend::Metal)).expect("metal");
            assert_eq!(m.device_name(), "metal");
        }
    }

    /// A snapshot taken on the CPU restores into a Metal session (the
    /// payload is shared; K/V round to f16 on install), and the next step
    /// agrees with the CPU's within the Metal tolerance, with the same
    /// argmax.
    #[test]
    fn cpu_snapshot_restores_on_metal() {
        if !real_gpu() {
            println!("skipped: no real Metal GPU");
            return;
        }
        let toy = Toy::metal("cpu2metal");
        let mut cpu = toy.engine();
        run(&mut cpu, T1, 6);
        let kv = cpu.get_kv().expect("snapshot");
        let mut gpu = toy.default_engine();
        assert_eq!(gpu.device_name(), "metal");
        gpu.set_kv(&kv).expect("restore on metal");
        assert_eq!(gpu.session.tokens(), cpu.session.tokens());
        assert_eq!(transcript_ids(&gpu), transcript_ids(&cpu));
        let next = 38 + u32::from(b'x');
        let lc = cpu.session.step(next).expect("cpu step");
        let lg = gpu.session.step(next).expect("metal step");
        assert_close(&lc, &lg, 0);
        // and the restored engine reuses the whole prefix on the next turn
        let probe = gpu.kv_reuse_probe(T1, ThinkMode::Off).expect("probe");
        assert!(probe.common > 0 && !probe.rebuilds_from_zero(), "{probe:?}");
    }

    /// On Metal a cut restores a checkpoint and replays the recorded spans:
    /// the next step agrees with a CPU run of the same tokens within the
    /// Metal tolerance, with the same argmax, as an uncut Metal run of the
    /// same tokens does. (Bit-exactness against a fresh
    /// run is the CPU's alone: Metal's results depend on the span
    /// boundaries.)
    #[test]
    fn a_cut_on_metal_agrees_with_the_cpu() {
        if !real_gpu() {
            println!("skipped: no real Metal GPU");
            return;
        }
        let toy = Toy::metal("trunc");
        let mut e = toy.default_engine();
        assert_eq!(e.device_name(), "metal");
        run(&mut e, T1, 8);
        let toks = e.session.tokens().to_vec();
        for k in [toks.len() - 3, 37, 5] {
            assert_eq!(e.session.truncate(k), k);
            let got = e.session.step(toks[k]).expect("step after cut");
            let mut cpu = toy.engine();
            cpu.session
                .prefill(&toks[..k], &|| false)
                .expect("cpu prefill");
            let want = cpu.session.step(toks[k]).expect("cpu step");
            assert_close(&want, &got, k);
            // an uncut Metal run of the same tokens is as close: the cut
            // adds nothing to the backends' baseline difference (measured
            // equal on every cut here)
            let mut fresh = toy.default_engine();
            fresh
                .session
                .prefill(&toks[..k], &|| false)
                .expect("metal prefill");
            let base = fresh.session.step(toks[k]).expect("metal step");
            assert_close(&want, &base, k);
        }
    }

    fn assert_close(want: &[f32], got: &[f32], k: usize) {
        assert_finite(got);
        let argmax = |l: &[f32]| {
            l.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
        };
        assert_eq!(argmax(want), argmax(got), "argmax differs at {k}");
        let scale = want.iter().fold(0f32, |m, x| m.max(x.abs())).max(1.0);
        let worst = want
            .iter()
            .zip(got)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        // f16 K/V and chunked kernels: about 1e-4 of the scale on the Metal
        // toy (indexer top-k 16, as Task 8's); at top-k 4 an f16 rounding
        // flipped an indexer pick and even an uncut run differed by 4e-3
        assert!(
            worst <= 1e-3 * scale,
            "worst {worst} of scale {scale} at {k}"
        );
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
    /// section, reuses the whole recorded prompt and keeps transcript and KV
    /// in step.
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
            // Under `--nothink` the generation prefix, a closed
            // `[THINK][/THINK]`, was prefilled with the prompt, but an empty
            // reply records nothing, so the session holds those two ids past
            // the transcript; the next pass cuts them like any unrecorded
            // tail.
            let held = transcript_ids(&e);
            let ids = e.family.ids();
            assert_eq!(
                e.session.tokens(),
                &[held.clone(), vec![ids.think, ids.think_end]].concat()[..]
            );
            let live = held.len();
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

    /// The agent's closed-think recovery: the session reasons, the pass runs
    /// `Off`. The reply opens with the family's `<think></think>` (text and
    /// ids), exactly one `[THINK]` (no `--nothink` prefix on top), and the
    /// transcript stays the session's tokens.
    #[test]
    fn the_closed_think_recovery_opens_with_one_closed_block() {
        let toy = Toy::new("recovery");
        let mut e = NemoEngine::open(toy.path(), 512, Some(Backend::Cpu)).expect("open toy");
        e.set_think_mode(ThinkMode::Medium);
        let text = run(&mut e, T1, 6);
        assert!(text.starts_with("<think></think>"), "{text:?}");
        let ids = e.family.ids();
        let span = last_span_ids(&e);
        assert_eq!(&span[..2], &[ids.think, ids.think_end], "{span:?}");
        assert_eq!(span.iter().filter(|&&i| i == ids.think).count(), 1);
        assert_eq!(transcript_ids(&e), e.session.tokens());
    }

    /// A reply recorded under session-wide `--nothink` (prefix ids plus the
    /// sampled ones, text without the block) renders back from its text
    /// with the block in place, so a rebuild reuses the span. The toy's
    /// random weights sample arbitrary bytes, whose text (with U+FFFD for a
    /// broken sequence) need not tokenize back to them, so the reply ids are
    /// compared exactly only when the text round-trips; the unit test
    /// `a_nothink_reply_renders_back_to_the_prefix_and_its_ids` covers the
    /// exact case on chosen ids.
    #[test]
    fn a_nothink_reply_rerenders_to_its_recorded_ids() {
        let toy = Toy::new("rerender");
        let mut a = toy.engine();
        let reply = run(&mut a, T1, 6);
        assert!(
            !reply.is_empty() && !reply.starts_with("<think>"),
            "{reply:?}"
        );
        let ids = a.family.ids();
        let recorded = transcript_ids(&a);
        assert_eq!(recorded, a.session.tokens());
        let span = last_span_ids(&a);
        assert_eq!(&span[..2], &[ids.think, ids.think_end]);
        let prompt = &recorded[..recorded.len() - span.len()];
        // a fresh engine renders the same conversation from text alone
        let mut b = toy.engine();
        b.reconcile(&format!("{T1}[assistant]\n{reply}\n"));
        let rebuilt = transcript_ids(&b);
        let text_ids: Vec<u32> = b
            .family
            .vocab()
            .tokenize_text(&reply)
            .into_iter()
            .map(|t| u32::try_from(t).expect("id"))
            .collect();
        assert_eq!(
            rebuilt,
            [prompt, &[ids.think, ids.think_end][..], &text_ids].concat(),
            "{reply:?}"
        );
        if text_ids == span[2..] {
            assert_eq!(rebuilt, recorded, "{reply:?}");
        }
    }

    /// A snapshot restored into a new engine holds one checkpoint, at its
    /// own depth; a cut below it replays from zero and gives the state of a
    /// fresh run, bit for bit.
    #[test]
    fn a_cut_below_a_restored_snapshot_is_exact() {
        let toy = Toy::new("snapcut");
        let mut a = toy.engine();
        run(&mut a, T1, 8);
        let toks = a.session.tokens().to_vec();
        let kv = a.get_kv().expect("snapshot");
        let mut b = toy.engine();
        b.set_kv(&kv).expect("restore");
        assert_eq!(b.session.tokens(), &toks[..]);
        let k = toks.len() / 2;
        assert_eq!(b.session.truncate(k), k);
        assert_eq!(b.session.last_replay(), k, "replayed from zero");
        let got = b.session.step(toks[k]).expect("step after cut");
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
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "logits after a cut below the restored depth differ from a fresh run"
        );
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

    /// The ids of the transcript's last span.
    fn last_span_ids(e: &NemoEngine) -> Vec<u32> {
        let n = e.transcript.spans().last().map_or(0, |s| s.ntokens);
        let ids = transcript_ids(e);
        ids[ids.len() - n..].to_vec()
    }

    /// Opens the real model with the session at `session`, asks for the
    /// capital of France in a pass at `pass`, and returns the engine and the
    /// streamed text; `None` without the file.
    fn real_paris(session: ThinkMode, pass: ThinkMode, n: i32) -> Option<(NemoEngine, String)> {
        let Some(path) = real_gguf() else {
            println!("skipped: no NemoChonk GGUF");
            return None;
        };
        let t = std::time::Instant::now();
        let mut e = nemochonkengine::open(&path, 2048, None).expect("open");
        e.set_think_mode(session);
        println!(
            "open: {:.1}s ({}, {}); checkpoint {} MiB, {} kept",
            t.elapsed().as_secs_f64(),
            e.model_name(),
            e.device_name(),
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
                    think_mode: pass,
                    ..opts(n)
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
        Some((e, text))
    }

    /// Low effort with reasoning on: the model reasons briefly in
    /// `[THINK]`, then answers.
    #[test]
    #[ignore = "long: opens the 53 GB NemoChonk GGUF"]
    fn nemochonk_real_says_paris() {
        let Some((_, text)) = real_paris(ThinkMode::Low, ThinkMode::Low, 256) else {
            return;
        };
        assert!(text.contains("Paris"), "{text:?}");
    }

    /// `--nothink`: the reply opens with a closed `[THINK][/THINK]` the
    /// generation prefix supplies (not streamed, so the visible text has no
    /// `<think>` at all), and the model answers directly: "Paris", no tool
    /// call stanza and no reasoning block in the text. The recorded span
    /// starts with the closed block.
    #[test]
    #[ignore = "long: opens the 53 GB NemoChonk GGUF"]
    fn nemochonk_real_nothink_says_paris() {
        let Some((e, text)) = real_paris(ThinkMode::Off, ThinkMode::Off, 64) else {
            return;
        };
        assert!(text.contains("Paris"), "{text:?}");
        assert!(!text.contains("[TOOL_CALLS]"), "{text:?}");
        assert!(!text.contains("<think>"), "{text:?}");
        let ids = e.family.ids();
        assert_eq!(&last_span_ids(&e)[..2], &[ids.think, ids.think_end]);
        assert_eq!(transcript_ids(&e), e.session.tokens());
    }

    /// The real model on its default device (Metal here): a greedy reply,
    /// then two cuts that restore a checkpoint and replay. A shallow cut
    /// inside the reply, re-stepped over the recorded ids, and a deep cut
    /// halfway into the prompt, prefilled back up to the reply and re-stepped,
    /// must both reproduce every recorded greedy token.
    #[test]
    #[ignore = "long: opens the 53 GB NemoChonk GGUF"]
    fn nemochonk_real_cut_reproduces_the_greedy_reply() {
        let Some((mut e, text)) = real_paris(ThinkMode::Low, ThinkMode::Low, 48) else {
            return;
        };
        println!("device {}; reply {text:?}", e.device_name());
        let toks = e.session.tokens().to_vec();
        let reply = last_span_ids(&e).len();
        assert!(reply >= 12, "reply of {reply} ids");
        let start = toks.len() - reply;
        let argmax = |l: &[f32]| {
            u32::try_from(
                l.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
                    .unwrap(),
            )
            .unwrap()
        };
        // shallow: inside the reply
        let k = toks.len() - 10;
        assert_eq!(e.session.truncate(k), k);
        println!("shallow cut to {k} replayed {}", e.session.last_replay());
        for i in k..toks.len() - 1 {
            let l = e.session.step(toks[i]).expect("step");
            assert_eq!(argmax(&l), toks[i + 1], "shallow cut: token {}", i + 1);
        }
        // deep: halfway into the prompt
        let k = start / 2;
        assert_eq!(e.session.truncate(k), k);
        println!("deep cut to {k} replayed {}", e.session.last_replay());
        let l = e
            .session
            .prefill(&toks[k..start], &|| false)
            .expect("prefill")
            .expect("logits");
        assert_eq!(argmax(&l), toks[start], "deep cut: first reply token");
        for i in start..toks.len() - 1 {
            let l = e.session.step(toks[i]).expect("step");
            assert_eq!(argmax(&l), toks[i + 1], "deep cut: token {}", i + 1);
        }
    }
}
