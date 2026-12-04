//! Conformance checks for an engine plugin.
//!
//! [`run`] drives an [`Engine`] (in practice a `PluginEngine` connected to
//! the plugin under test, so the wire is exercised and not only the engine
//! behind it) and reports, check by check, whether it behaves as the plugin
//! contract requires. Every check runs on its own: one that fails or even
//! panics is recorded and the rest still run.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use engine_api::engine::{
    Engine, EngineEvent, GenerationOptions, GenerationStats, Prompt, ThinkMode,
};

/// What the plugin's handshake must have told the client, taken from the
/// engine it hosts (an in-process instance of the same engine).
#[allow(clippy::struct_excessive_bools)] // flat wire struct, one flag per capability
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedCaps {
    /// `Engine::ctx_size`.
    pub ctx_size: i32,
    /// `Engine::kv_truncates_exactly`.
    pub kv_truncates_exactly: bool,
    /// `Engine::emits_think_tags`.
    pub emits_think_tags: bool,
    /// `Engine::wants_structured`.
    pub wants_structured: bool,
    /// `Engine::model_name`.
    pub model_name: String,
    /// `Engine::supports_forked_aside`.
    pub supports_forked_aside: bool,
    /// `Engine::supports_multiplexing`.
    pub supports_multiplexing: bool,
    /// `Engine::supports_batch_fanout`.
    pub supports_batch_fanout: bool,
    /// `Engine::has_vision`.
    pub has_vision: bool,
    /// `Engine::supports_handles`.
    pub supports_handles: bool,
    /// Whether `Engine::steering_ffn` is `Some`.
    pub has_steering: bool,
}

impl ExpectedCaps {
    /// The answers `engine` gives today.
    #[must_use]
    pub fn of(engine: &dyn Engine) -> Self {
        Self {
            ctx_size: engine.ctx_size(),
            kv_truncates_exactly: engine.kv_truncates_exactly(),
            emits_think_tags: engine.emits_think_tags(),
            wants_structured: engine.wants_structured(),
            model_name: engine.model_name(),
            supports_forked_aside: engine.supports_forked_aside(),
            supports_multiplexing: engine.supports_multiplexing(),
            supports_batch_fanout: engine.supports_batch_fanout(),
            has_vision: engine.has_vision(),
            supports_handles: engine.supports_handles(),
            has_steering: engine.steering_ffn().is_some(),
        }
    }
}

/// What the suite checks the plugin against.
#[derive(Debug, Clone)]
pub struct Expect {
    /// Whether the engine keeps durable KV by path (`kv_save_to` and
    /// `kv_load_from`). When false the KV checks ([`KV_CHECKS`]) are skipped.
    pub kv_by_path: bool,
    /// The capabilities the handshake must report.
    pub caps: ExpectedCaps,
}

/// The outcome of a run.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Report {
    /// Checks that passed.
    pub passed: Vec<&'static str>,
    /// Checks that failed, each with the reason.
    pub failed: Vec<(&'static str, String)>,
    /// Checks that did not apply.
    pub skipped: Vec<&'static str>,
}

impl Report {
    /// Whether every applicable check passed.
    #[must_use]
    pub fn ok(&self) -> bool {
        self.failed.is_empty()
    }
}

/// A check's name and the function that runs it.
type Check = (
    &'static str,
    fn(&mut dyn Engine, &Expect) -> Result<(), String>,
);

const CHECKS: [Check; 15] = [
    ("caps", check_caps),
    ("count_tokens_stable", check_count_tokens),
    ("greedy_deterministic", check_greedy),
    ("kv_roundtrip", check_kv_roundtrip),
    ("kv_wrong_signature", check_kv_wrong_signature),
    ("cancel_within_5s", check_cancel),
    ("release_session_idempotent", check_release),
    ("aside", check_aside),
    ("forked_aside", check_forked_aside),
    ("decide", check_decide),
    ("batch", check_batch),
    ("multiplexed", check_multiplexed),
    ("steering", check_steering),
    ("vision", check_vision),
    ("handles", check_handles),
];

/// A check's name and the engine's answer to "is this supported".
type CapabilityCheck = (&'static str, fn(&dyn Engine) -> bool);

/// The checks that apply only when the engine (for a plugin, its `Caps`)
/// says it supports the operation they exercise.
const CAPABILITY_CHECKS: [CapabilityCheck; 8] = [
    ("aside", |e| e.supports_aside()),
    ("forked_aside", |e| e.supports_forked_aside()),
    ("decide", |e| e.supports_decide()),
    ("batch", |e| e.supports_batch_fanout()),
    ("multiplexed", |e| e.supports_multiplexing()),
    ("steering", |e| e.steering_ffn().is_some()),
    ("vision", |e| e.has_vision()),
    ("handles", |e| e.supports_handles()),
];

/// The checks that need durable KV by path.
const KV_CHECKS: [&str; 2] = ["kv_roundtrip", "kv_wrong_signature"];

/// Runs the suite against `engine`. A check that fails or panics is
/// recorded; the others still run.
pub fn run(engine: &mut dyn Engine, expect: &Expect) -> Report {
    let mut report = Report::default();
    for (name, check) in CHECKS {
        if !expect.kv_by_path && KV_CHECKS.contains(&name) {
            report.skipped.push(name);
            continue;
        }
        if CAPABILITY_CHECKS
            .iter()
            .any(|(n, supported)| *n == name && !supported(&*engine))
        {
            report.skipped.push(name);
            continue;
        }
        let outcome = catch_unwind(AssertUnwindSafe(|| check(&mut *engine, expect)))
            .unwrap_or_else(|p| Err(format!("panicked: {}", panic_text(p.as_ref()))));
        match outcome {
            Ok(()) => report.passed.push(name),
            Err(why) => report.failed.push((name, why)),
        }
    }
    report
}

fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>()
        .map(ToString::to_string)
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "(no message)".into())
}

const SYSTEM: &str = "sys";
const PROMPT: &str = "[system]\nsys\n[user]\nhello\n";
const OTHER_PROMPT: &str = "[system]\nsys\n[user]\nsomething else entirely\n";

fn opts(engine: &dyn Engine) -> GenerationOptions {
    GenerationOptions {
        n_predict: 16,
        ctx_size: engine.ctx_size(),
        temperature: 0.0,
        think_mode: ThinkMode::Off,
        ..GenerationOptions::default()
    }
}

/// One greedy generation of `prompt`: its text and statistics.
fn generate(engine: &mut dyn Engine, prompt: &str) -> Result<(String, GenerationStats), String> {
    generate_with(engine, prompt, &|| false)
}

fn generate_with(
    engine: &mut dyn Engine,
    prompt: &str,
    interrupt: &dyn Fn() -> bool,
) -> Result<(String, GenerationStats), String> {
    generate_n(engine, prompt, None, interrupt)
}

/// [`generate_with`] with the token budget replaced by `n_predict`.
fn generate_n(
    engine: &mut dyn Engine,
    prompt: &str,
    n_predict: Option<i32>,
    interrupt: &dyn Fn() -> bool,
) -> Result<(String, GenerationStats), String> {
    let mut o = opts(engine);
    if let Some(n) = n_predict {
        o.n_predict = n;
    }
    let mut text = String::new();
    let stats = engine
        .generate(Prompt::Flat(prompt), &o, interrupt, &|| false, &mut |ev| {
            if let EngineEvent::Text(t) = ev {
                text.push_str(&t);
            }
        })
        .map_err(|e| format!("generate failed: {e}"))?;
    Ok((text, stats))
}

fn fresh_session(engine: &mut dyn Engine) -> Result<(), String> {
    engine
        .warm_reset(SYSTEM)
        .map_err(|e| format!("warm_reset failed: {e}"))
}

fn check_caps(engine: &mut dyn Engine, expect: &Expect) -> Result<(), String> {
    let got = ExpectedCaps::of(engine);
    if got == expect.caps {
        Ok(())
    } else {
        Err(format!("reported {got:?}, expected {:?}", expect.caps))
    }
}

fn check_count_tokens(engine: &mut dyn Engine, _expect: &Expect) -> Result<(), String> {
    for text in [
        "",
        "hello world",
        "fn main() {}",
        "caf\u{e9} \u{2615} \u{65e5}\u{672c}\u{8a9e}",
    ] {
        let a = engine.count_tokens(text);
        let b = engine.count_tokens(text);
        if a != b {
            return Err(format!("{text:?} counted {a} then {b}"));
        }
        if a < 0 {
            return Err(format!("{text:?} counted {a}"));
        }
    }
    Ok(())
}

fn check_greedy(engine: &mut dyn Engine, _expect: &Expect) -> Result<(), String> {
    fresh_session(engine)?;
    let (a, a_stats) = generate(engine, PROMPT)?;
    fresh_session(engine)?;
    let (b, b_stats) = generate(engine, PROMPT)?;
    if a.is_empty() {
        return Err("the first run generated no text".into());
    }
    if a != b {
        return Err(format!("run 1 said {a:?}, run 2 said {b:?}"));
    }
    if a_stats.generated != b_stats.generated {
        return Err(format!(
            "generated {} then {} tokens",
            a_stats.generated, b_stats.generated
        ));
    }
    Ok(())
}

/// A file path unique to this run, removed when dropped.
struct TempKv(PathBuf);

impl TempKv {
    fn new(tag: &str) -> Self {
        Self::with_ext(tag, "kv_raw")
    }

    fn with_ext(tag: &str, ext: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        Self(std::env::temp_dir().join(format!(
            "engine-conformance-{tag}-{}-{nanos}.{ext}",
            std::process::id()
        )))
    }
}

impl Drop for TempKv {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn check_kv_roundtrip(engine: &mut dyn Engine, _expect: &Expect) -> Result<(), String> {
    const SIG: &str = "engine-conformance-sig";
    let file = TempKv::new("roundtrip");
    fresh_session(engine)?;
    let (want, _) = generate(engine, PROMPT)?;
    match engine.kv_save_to(&file.0, SIG) {
        Ok(true) => {}
        Ok(false) => return Err("kv_save_to wrote nothing after a generation".into()),
        Err(e) => return Err(format!("kv_save_to failed: {e}")),
    }
    // Move the session elsewhere so a restore has something to undo.
    fresh_session(engine)?;
    generate(engine, OTHER_PROMPT)?;
    match engine.kv_load_from(&file.0, SIG) {
        Ok(true) => {}
        Ok(false) => return Err("kv_load_from missed a file just saved".into()),
        Err(e) => return Err(format!("kv_load_from failed: {e}")),
    }
    let (got, _) = generate(engine, PROMPT)?;
    if got == want {
        Ok(())
    } else {
        Err(format!(
            "after the restore: {got:?}, before the save: {want:?}"
        ))
    }
}

fn check_kv_wrong_signature(engine: &mut dyn Engine, _expect: &Expect) -> Result<(), String> {
    let file = TempKv::new("signature");
    fresh_session(engine)?;
    generate(engine, PROMPT)?;
    match engine.kv_save_to(&file.0, "signature-a") {
        Ok(true) => {}
        Ok(false) => return Err("kv_save_to wrote nothing after a generation".into()),
        Err(e) => return Err(format!("kv_save_to failed: {e}")),
    }
    match engine.kv_load_from(&file.0, "signature-b") {
        Ok(false) => Ok(()),
        Ok(true) => Err("a KV file signed `signature-a` loaded under `signature-b`".into()),
        Err(e) => Err(format!(
            "a wrong signature should be a miss, not an error: {e}"
        )),
    }
}

/// Tokens the cancel check allows.
const CANCEL_BUDGET: i32 = 4096;

fn check_cancel(engine: &mut dyn Engine, _expect: &Expect) -> Result<(), String> {
    const LIMIT: Duration = Duration::from_secs(5);
    fresh_session(engine)?;
    // The engine polls the flag before each step; let the first poll pass so
    // the generation is under way, then ask it to stop.
    let polls = AtomicUsize::new(0);
    let started = Instant::now();
    // A budget no fast plugin can exhaust in two polls, so the interrupt is
    // observable; a generation that ended on its own before the budget
    // (a natural stop) is accepted, one that ran the whole budget is not.
    let budget = CANCEL_BUDGET.min(engine.ctx_size() / 2).max(16);
    let (_, stats) = generate_n(engine, PROMPT, Some(budget), &|| {
        polls.fetch_add(1, Ordering::SeqCst) >= 1
    })?;
    let took = started.elapsed();
    if took > LIMIT {
        return Err(format!("the generation took {took:?} after a cancel"));
    }
    let ran_out = i64::from(stats.generated) >= i64::from(budget);
    if !stats.interrupted && ran_out {
        return Err("the generation ran its whole budget without reporting the interrupt".into());
    }
    Ok(())
}

fn check_release(engine: &mut dyn Engine, _expect: &Expect) -> Result<(), String> {
    fresh_session(engine)?;
    let (want, _) = generate(engine, PROMPT)?;
    let _first = engine.release_session();
    let _second = engine.release_session();
    // A second release must be harmless: the engine still answers, and as before.
    let (got, _) = generate(engine, PROMPT)?;
    if got == want {
        Ok(())
    } else {
        Err(format!("after two releases: {got:?}, before: {want:?}"))
    }
}

/// One aside of `prompt` on the chosen tier: its text and statistics.
fn aside(
    engine: &mut dyn Engine,
    prompt: &str,
    forked: bool,
    interrupt: &dyn Fn() -> bool,
) -> Result<(String, GenerationStats), String> {
    let o = opts(engine);
    let mut text = String::new();
    let mut on_event = |ev| {
        if let EngineEvent::Text(t) = ev {
            text.push_str(&t);
        }
    };
    let r = if forked {
        engine.generate_aside_forked(prompt, &o, interrupt, &mut on_event)
    } else {
        engine.generate_aside(prompt, &o, interrupt, &mut on_event)
    };
    r.map(|stats| (text, stats))
        .map_err(|e| format!("aside failed: {e}"))
}

/// An aside answers, and leaves the main session as it found it: the same
/// greedy generation before and after gives the same text.
fn check_aside_tier(engine: &mut dyn Engine, forked: bool) -> Result<(), String> {
    fresh_session(engine)?;
    let (want, _) = generate(engine, PROMPT)?;
    let (text, _) = aside(engine, OTHER_PROMPT, forked, &|| false)?;
    if text.is_empty() {
        return Err("the aside produced no text".into());
    }
    // An interrupted aside returns instead of hanging or failing the session.
    let started = Instant::now();
    aside(engine, OTHER_PROMPT, forked, &|| true)?;
    if started.elapsed() > Duration::from_secs(5) {
        return Err("an interrupted aside took more than 5s".into());
    }
    let (got, _) = generate(engine, PROMPT)?;
    if got == want {
        Ok(())
    } else {
        Err(format!("after the asides: {got:?}, before: {want:?}"))
    }
}

fn check_aside(engine: &mut dyn Engine, _expect: &Expect) -> Result<(), String> {
    check_aside_tier(engine, false)
}

fn check_forked_aside(engine: &mut dyn Engine, _expect: &Expect) -> Result<(), String> {
    check_aside_tier(engine, true)
}

fn check_decide(engine: &mut dyn Engine, _expect: &Expect) -> Result<(), String> {
    use engine_api::decide::Question;
    fresh_session(engine)?;
    let q = Question::choice("Pick one.", &["a", "b", "c"]);
    let v = engine
        .decide(PROMPT, &q)
        .map_err(|e| format!("decide failed: {e}"))?;
    if v.index >= q.options.len() {
        return Err(format!(
            "index {} is outside {} options",
            v.index,
            q.options.len()
        ));
    }
    if !v.p.is_finite() || !(0.0..=1.0).contains(&v.p) {
        return Err(format!("probability {} is not in [0, 1]", v.p));
    }
    Ok(())
}

/// A batch answers one result per prompt, in order, with slot indices inside
/// the batch, and leaves the session usable.
fn check_batch(engine: &mut dyn Engine, _expect: &Expect) -> Result<(), String> {
    fresh_session(engine)?;
    let prompts = [PROMPT, OTHER_PROMPT];
    let o = opts(engine);
    let mut bad_slot = None;
    let results = engine
        .generate_batch(&prompts, &o, &|| false, &mut |slot, _| {
            if slot >= prompts.len() {
                bad_slot = Some(slot);
            }
        })
        .ok_or("generate_batch returned None though the engine supports it")?;
    if let Some(slot) = bad_slot {
        return Err(format!("event for slot {slot} of {}", prompts.len()));
    }
    if results.len() != prompts.len() {
        return Err(format!(
            "{} results for {} prompts",
            results.len(),
            prompts.len()
        ));
    }
    for (i, r) in results.iter().enumerate() {
        match r {
            Ok((text, _)) if text.is_empty() => return Err(format!("slot {i} produced no text")),
            Ok(_) => {}
            Err(e) => return Err(format!("slot {i} failed: {e}")),
        }
    }
    fresh_session(engine)?;
    generate(engine, PROMPT)?;
    Ok(())
}

/// A multiplexed run tags events with both streams, ends each stream once
/// before it returns, stops promptly when interrupted, and leaves the
/// session usable.
fn check_multiplexed(engine: &mut dyn Engine, _expect: &Expect) -> Result<(), String> {
    use engine_api::engine::AsideStream;
    fresh_session(engine)?;
    let o = opts(engine);
    let (mut main_events, mut ends) = (0usize, Vec::new());
    engine
        .generate_multiplexed(
            PROMPT,
            OTHER_PROMPT,
            &o,
            &|| false,
            &mut |stream, _| {
                if stream == AsideStream::Main {
                    main_events += 1;
                }
            },
            &mut |stream| ends.push(stream),
        )
        .map_err(|e| format!("multiplexed failed: {e}"))?;
    if main_events == 0 {
        return Err("the main stream produced no events".into());
    }
    if ends.len() != 2 || ends[0] == ends[1] {
        return Err(format!("stream ends were {ends:?}, want one per stream"));
    }
    let started = Instant::now();
    fresh_session(engine)?;
    engine
        .generate_multiplexed(
            PROMPT,
            OTHER_PROMPT,
            &o,
            &|| true,
            &mut |_, _| {},
            &mut |_| {},
        )
        .map_err(|e| format!("interrupted multiplexed failed: {e}"))?;
    if started.elapsed() > Duration::from_secs(5) {
        return Err("an interrupted multiplexed run took more than 5s".into());
    }
    fresh_session(engine)?;
    generate(engine, PROMPT)?;
    Ok(())
}

/// Steering: a retarget is visible through the getter, and putting the scale
/// back restores the original.
fn check_steering(engine: &mut dyn Engine, _expect: &Expect) -> Result<(), String> {
    let original = engine
        .steering_ffn()
        .ok_or("steering_ffn is None for an engine that claims steering")?;
    let target = original + 0.5;
    engine
        .set_steering_ffn(target)
        .map_err(|e| format!("set_steering_ffn failed: {e}"))?;
    let got = engine.steering_ffn();
    let restored = engine.set_steering_ffn(original);
    if got != Some(target) {
        return Err(format!("steering_ffn read {got:?} after setting {target}"));
    }
    restored.map_err(|e| format!("restoring the steering scale failed: {e}"))?;
    if engine.steering_ffn() != Some(original) {
        return Err(format!(
            "steering_ffn read {:?} after restoring {original}",
            engine.steering_ffn()
        ));
    }
    Ok(())
}

/// A valid PNG of one white pixel.
const PNG_1X1: [u8; 69] = [
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
    0xde, 0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0xff, 0xff, 0x3f,
    0x00, 0x05, 0xfe, 0x02, 0xfe, 0x0d, 0xef, 0x46, 0xb8, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e,
    0x44, 0xae, 0x42, 0x60, 0x82,
];

/// Vision: an image encodes to a non-empty embedding that can be handed
/// back as pending, and a missing file is an error rather than a panic.
fn check_vision(engine: &mut dyn Engine, _expect: &Expect) -> Result<(), String> {
    use engine_api::engine::VisionImage;
    let file = TempKv::with_ext("vision", "png");
    std::fs::write(&file.0, PNG_1X1).map_err(|e| format!("cannot write the test image: {e}"))?;
    let path = file
        .0
        .to_str()
        .ok_or("the temporary path is not valid UTF-8")?
        .to_string();
    let embedding = engine
        .vision_encode_file(&path)
        .map_err(|e| format!("vision_encode_file failed: {e}"))?;
    if embedding.token_count == 0 {
        return Err("the embedding has no tokens".into());
    }
    engine.set_pending_images(vec![(
        "[user]\nlook\n".into(),
        VisionImage { path, embedding },
    )]);
    engine.set_pending_images(Vec::new());
    if engine
        .vision_encode_file("/nonexistent/engine-conformance.png")
        .is_ok()
    {
        return Err("a missing image file encoded".into());
    }
    fresh_session(engine)?;
    generate(engine, PROMPT)?;
    Ok(())
}

/// Handles: a snapshot restores the session it captured, reset-and-load
/// lands on that same state, and a dropped handle can no longer be restored.
fn check_handles(engine: &mut dyn Engine, _expect: &Expect) -> Result<(), String> {
    fresh_session(engine)?;
    // Some history first, so the snapshot is not the empty session a reset
    // would reach on its own.
    generate(engine, OTHER_PROMPT)?;
    let h = engine
        .snapshot_handle()
        .map_err(|e| format!("snapshot_handle failed: {e}"))?;
    let (first, _) = generate(engine, PROMPT)?;
    generate(engine, OTHER_PROMPT)?;
    engine
        .restore_handle(h)
        .map_err(|e| format!("restore_handle failed: {e}"))?;
    let (again, _) = generate(engine, PROMPT)?;
    if first != again {
        return Err(format!(
            "after a restore the session said {again:?}, the snapshot said {first:?}"
        ));
    }
    engine
        .reset_and_load_handle("another system", h)
        .map_err(|e| format!("reset_and_load_handle failed: {e}"))?;
    let (loaded, _) = generate(engine, PROMPT)?;
    if first != loaded {
        return Err(format!(
            "after reset-and-load the session said {loaded:?}, the snapshot said {first:?}"
        ));
    }
    engine.drop_handle(h);
    if engine.restore_handle(h).is_ok() {
        return Err("a dropped handle restored".into());
    }
    engine.drop_handle(h);
    fresh_session(engine)?;
    generate(engine, PROMPT)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_api::engine::{EchoEngine, EngineError};
    use engine_api::kvcache::KVCache;
    use engine_client::PluginEngine;
    use engine_host::{HostInfo, serve};
    use std::io::pipe;
    use std::path::Path;

    /// An engine with durable KV: it remembers the last prompt it ran as a
    /// snapshot, so save and load have something to round-trip.
    #[derive(Debug)]
    struct KvEcho {
        inner: EchoEngine,
        kv: Option<KVCache>,
        lie_on_load: bool,
    }

    impl KvEcho {
        fn new(lie_on_load: bool) -> Self {
            Self {
                inner: EchoEngine::new(4096),
                kv: None,
                lie_on_load,
            }
        }
    }

    impl Engine for KvEcho {
        fn generate(
            &mut self,
            prompt: engine_api::engine::Prompt<'_>,
            opts: &engine_api::engine::GenerationOptions,
            interrupt: &dyn Fn() -> bool,
            greedy: &dyn Fn() -> bool,
            on_event: &mut dyn FnMut(engine_api::engine::EngineEvent),
        ) -> Result<engine_api::engine::GenerationStats, EngineError> {
            self.kv = Some(KVCache::new(
                prompt.flat().as_bytes().to_vec(),
                engine_api::ds4tokens::TokenTranscript::new(),
            ));
            self.inner
                .generate(prompt, opts, interrupt, greedy, on_event)
        }
        fn ctx_size(&self) -> i32 {
            self.inner.ctx_size()
        }
        fn get_kv(&mut self) -> Option<KVCache> {
            self.kv.clone()
        }
        fn set_kv(&mut self, cache: &KVCache) -> Result<(), EngineError> {
            self.kv = Some(cache.clone());
            Ok(())
        }
        fn kv_load_from(&mut self, path: &Path, signature: &str) -> Result<bool, EngineError> {
            if self.lie_on_load {
                return Ok(true);
            }
            let Some(cache) = KVCache::from_file(path, signature) else {
                return Ok(false);
            };
            self.set_kv(&cache)?;
            Ok(true)
        }
    }

    /// `engine` served in-process behind a pipe pair and connected to.
    fn wire(mut engine: impl Engine + 'static) -> PluginEngine {
        let (req_r, req_w) = pipe().unwrap();
        let (resp_r, resp_w) = pipe().unwrap();
        let info = HostInfo {
            plugin: "test".into(),
            version: "0".into(),
            syntax_id: "flint".into(),
        };
        std::thread::spawn(move || {
            let _ = serve(&mut engine, &info, req_r, resp_w);
        });
        PluginEngine::from_streams(resp_r, req_w, "flint").unwrap()
    }

    fn expect(kv_by_path: bool) -> Expect {
        Expect {
            kv_by_path,
            caps: ExpectedCaps::of(&EchoEngine::new(4096)),
        }
    }

    const ALL: [&str; 7] = [
        "caps",
        "count_tokens_stable",
        "greedy_deterministic",
        "kv_roundtrip",
        "kv_wrong_signature",
        "cancel_within_5s",
        "release_session_idempotent",
    ];

    #[test]
    fn echo_passes_every_check_that_applies() {
        let mut e = wire(EchoEngine::new(4096));
        let r = run(&mut e, &expect(false));
        assert!(r.ok(), "{r:?}");
        assert_eq!(
            r.passed,
            [
                "caps",
                "count_tokens_stable",
                "greedy_deterministic",
                "cancel_within_5s",
                "release_session_idempotent"
            ]
        );
        assert_eq!(
            r.skipped,
            [
                "kv_roundtrip",
                "kv_wrong_signature",
                "aside",
                "forked_aside",
                "decide",
                "batch",
                "multiplexed",
                "steering",
                "vision",
                "handles"
            ]
        );
    }

    #[test]
    fn a_kv_engine_passes_all_seven() {
        let mut e = wire(KvEcho::new(false));
        let r = run(&mut e, &expect(true));
        assert!(r.ok(), "{r:?}");
        assert_eq!(r.passed, ALL);
        assert_eq!(
            r.skipped,
            [
                "aside",
                "forked_aside",
                "decide",
                "batch",
                "multiplexed",
                "steering",
                "vision",
                "handles"
            ]
        );
    }

    /// An echo engine with both aside tiers and decide. `broken` makes the
    /// destructive aside clobber the live session's answer afterwards.
    #[derive(Debug)]
    struct SideEcho {
        inner: EchoEngine,
        broken: bool,
        clobbered: bool,
    }

    impl SideEcho {
        fn new(broken: bool) -> Self {
            Self {
                inner: EchoEngine::new(4096),
                broken,
                clobbered: false,
            }
        }
        fn side(
            prompt: &str,
            opts: &engine_api::engine::GenerationOptions,
            interrupt: &dyn Fn() -> bool,
            on_event: &mut dyn FnMut(engine_api::engine::EngineEvent),
        ) -> Result<engine_api::engine::GenerationStats, EngineError> {
            EchoEngine::new(4096).generate(
                engine_api::engine::Prompt::Flat(prompt),
                opts,
                interrupt,
                &|| false,
                on_event,
            )
        }
    }

    impl Engine for SideEcho {
        fn generate(
            &mut self,
            prompt: engine_api::engine::Prompt<'_>,
            opts: &engine_api::engine::GenerationOptions,
            interrupt: &dyn Fn() -> bool,
            greedy: &dyn Fn() -> bool,
            mut on_event: &mut dyn FnMut(engine_api::engine::EngineEvent),
        ) -> Result<engine_api::engine::GenerationStats, EngineError> {
            if self.clobbered {
                on_event(engine_api::engine::EngineEvent::Text("clobbered".into()));
            }
            self.inner
                .generate(prompt, opts, interrupt, greedy, &mut on_event)
        }
        fn ctx_size(&self) -> i32 {
            self.inner.ctx_size()
        }
        fn generate_aside(
            &mut self,
            prompt: &str,
            opts: &engine_api::engine::GenerationOptions,
            interrupt: &dyn Fn() -> bool,
            on_event: &mut dyn FnMut(engine_api::engine::EngineEvent),
        ) -> Result<engine_api::engine::GenerationStats, EngineError> {
            self.clobbered = self.broken;
            Self::side(prompt, opts, interrupt, on_event)
        }
        fn supports_aside(&self) -> bool {
            true
        }
        fn generate_aside_forked(
            &mut self,
            prompt: &str,
            opts: &engine_api::engine::GenerationOptions,
            interrupt: &dyn Fn() -> bool,
            on_event: &mut dyn FnMut(engine_api::engine::EngineEvent),
        ) -> Result<engine_api::engine::GenerationStats, EngineError> {
            Self::side(prompt, opts, interrupt, on_event)
        }
        fn supports_forked_aside(&self) -> bool {
            true
        }
        fn decide(
            &mut self,
            _state: &str,
            _q: &engine_api::decide::Question,
        ) -> Result<engine_api::decide::RawVerdict, EngineError> {
            Ok(engine_api::decide::RawVerdict {
                index: 1,
                p: 0.75,
                runner_up: None,
                abstained: false,
                letter_mass: 0.5,
            })
        }
        fn supports_decide(&self) -> bool {
            true
        }
    }

    fn side_expect() -> Expect {
        Expect {
            kv_by_path: false,
            caps: ExpectedCaps {
                supports_forked_aside: true,
                ..ExpectedCaps::of(&EchoEngine::new(4096))
            },
        }
    }

    #[test]
    fn an_engine_with_asides_and_decide_passes_those_checks() {
        let mut e = wire(SideEcho::new(false));
        let r = run(&mut e, &side_expect());
        assert!(r.ok(), "{r:?}");
        for name in ["aside", "forked_aside", "decide"] {
            assert!(r.passed.contains(&name), "{name} in {r:?}");
        }
        assert_eq!(
            r.skipped,
            [
                "kv_roundtrip",
                "kv_wrong_signature",
                "batch",
                "multiplexed",
                "steering",
                "vision",
                "handles"
            ]
        );
    }

    #[test]
    fn an_aside_that_clobbers_the_session_fails_exactly_the_aside_check() {
        let mut e = wire(SideEcho::new(true));
        let r = run(&mut e, &side_expect());
        assert_eq!(r.failed.len(), 1, "{r:?}");
        assert_eq!(r.failed[0].0, "aside");
    }

    /// An echo engine with batch and multiplexed runs. `broken` drops a
    /// batch result and never ends the aside stream.
    #[derive(Debug)]
    struct MultiEcho {
        inner: EchoEngine,
        broken: bool,
    }

    impl Engine for MultiEcho {
        fn generate(
            &mut self,
            prompt: engine_api::engine::Prompt<'_>,
            opts: &engine_api::engine::GenerationOptions,
            interrupt: &dyn Fn() -> bool,
            greedy: &dyn Fn() -> bool,
            on_event: &mut dyn FnMut(engine_api::engine::EngineEvent),
        ) -> Result<engine_api::engine::GenerationStats, EngineError> {
            self.inner
                .generate(prompt, opts, interrupt, greedy, on_event)
        }
        fn ctx_size(&self) -> i32 {
            self.inner.ctx_size()
        }
        fn supports_batch_fanout(&self) -> bool {
            true
        }
        fn supports_multiplexing(&self) -> bool {
            true
        }
        fn generate_batch(
            &mut self,
            prompts: &[&str],
            opts: &engine_api::engine::GenerationOptions,
            interrupt: &dyn Fn() -> bool,
            on_event: &mut dyn FnMut(usize, engine_api::engine::EngineEvent),
        ) -> Option<Vec<Result<(String, engine_api::engine::GenerationStats), EngineError>>>
        {
            let mut out = Vec::new();
            for (slot, p) in prompts.iter().enumerate() {
                let mut text = String::new();
                let r = EchoEngine::new(4096).generate(
                    engine_api::engine::Prompt::Flat(p),
                    opts,
                    interrupt,
                    &|| false,
                    &mut |ev| {
                        if let engine_api::engine::EngineEvent::Text(t) = &ev {
                            text.push_str(t);
                        }
                        on_event(slot, ev);
                    },
                );
                out.push(r.map(|s| (text, s)));
            }
            if self.broken {
                out.pop();
            }
            Some(out)
        }
        fn generate_multiplexed(
            &mut self,
            main_prompt: &str,
            aside_prompt: &str,
            opts: &engine_api::engine::GenerationOptions,
            interrupt: &dyn Fn() -> bool,
            on_event: &mut dyn FnMut(
                engine_api::engine::AsideStream,
                engine_api::engine::EngineEvent,
            ),
            on_stream_end: &mut dyn FnMut(engine_api::engine::AsideStream),
        ) -> Result<
            (
                engine_api::engine::GenerationStats,
                engine_api::engine::GenerationStats,
            ),
            EngineError,
        > {
            use engine_api::engine::{AsideStream, Prompt};
            let aside = EchoEngine::new(4096).generate(
                Prompt::Flat(aside_prompt),
                opts,
                interrupt,
                &|| false,
                &mut |ev| on_event(AsideStream::Aside, ev),
            )?;
            if !self.broken {
                on_stream_end(AsideStream::Aside);
            }
            let main = EchoEngine::new(4096).generate(
                Prompt::Flat(main_prompt),
                opts,
                interrupt,
                &|| false,
                &mut |ev| on_event(AsideStream::Main, ev),
            )?;
            on_stream_end(AsideStream::Main);
            Ok((main, aside))
        }
    }

    #[test]
    fn an_engine_with_batch_and_multiplexing_passes_those_checks() {
        let mut e = wire(MultiEcho {
            inner: EchoEngine::new(4096),
            broken: false,
        });
        let x = Expect {
            kv_by_path: false,
            caps: ExpectedCaps {
                supports_multiplexing: true,
                supports_batch_fanout: true,
                ..ExpectedCaps::of(&EchoEngine::new(4096))
            },
        };
        let r = run(&mut e, &x);
        assert!(r.ok(), "{r:?}");
        assert!(r.passed.contains(&"batch") && r.passed.contains(&"multiplexed"));
        assert_eq!(
            r.skipped,
            [
                "kv_roundtrip",
                "kv_wrong_signature",
                "aside",
                "forked_aside",
                "decide",
                "steering",
                "vision",
                "handles"
            ]
        );
    }

    #[test]
    fn a_short_batch_and_a_missing_stream_end_fail_exactly_their_checks() {
        let mut e = wire(MultiEcho {
            inner: EchoEngine::new(4096),
            broken: true,
        });
        let x = Expect {
            kv_by_path: false,
            caps: ExpectedCaps {
                supports_multiplexing: true,
                supports_batch_fanout: true,
                ..ExpectedCaps::of(&EchoEngine::new(4096))
            },
        };
        let r = run(&mut e, &x);
        let failed: Vec<_> = r.failed.iter().map(|(n, _)| *n).collect();
        assert_eq!(failed, ["batch", "multiplexed"], "{r:?}");
    }

    #[test]
    fn an_engine_that_accepts_any_signature_fails_exactly_that_check() {
        let mut e = wire(KvEcho::new(true));
        let r = run(&mut e, &expect(true));
        assert_eq!(r.failed.len(), 1, "{r:?}");
        assert_eq!(r.failed[0].0, "kv_wrong_signature");
        assert_eq!(r.passed.len(), 6, "{r:?}");
    }

    #[test]
    fn a_caps_mismatch_fails_only_the_caps_check() {
        let mut e = wire(EchoEngine::new(4096));
        let mut x = expect(false);
        x.caps.ctx_size = 1;
        let r = run(&mut e, &x);
        assert_eq!(r.failed.len(), 1, "{r:?}");
        assert_eq!(r.failed[0].0, "caps");
    }

    #[derive(Debug)]
    struct Panicky(EchoEngine);

    impl Engine for Panicky {
        fn generate(
            &mut self,
            prompt: engine_api::engine::Prompt<'_>,
            opts: &engine_api::engine::GenerationOptions,
            interrupt: &dyn Fn() -> bool,
            greedy: &dyn Fn() -> bool,
            on_event: &mut dyn FnMut(engine_api::engine::EngineEvent),
        ) -> Result<engine_api::engine::GenerationStats, EngineError> {
            self.0.generate(prompt, opts, interrupt, greedy, on_event)
        }
        fn ctx_size(&self) -> i32 {
            4096
        }
        fn count_tokens(&self, _text: &str) -> i32 {
            panic!("tokenizer exploded")
        }
    }

    #[test]
    fn a_panicking_check_is_reported_and_the_rest_still_run() {
        let r = run(&mut Panicky(EchoEngine::new(4096)), &expect(false));
        let failed: Vec<_> = r.failed.iter().map(|f| f.0).collect();
        assert_eq!(failed, ["count_tokens_stable"], "{r:?}");
        assert!(r.failed[0].1.contains("tokenizer exploded"));
        assert!(r.passed.contains(&"greedy_deterministic"));
    }

    /// An echo engine whose session is a counter that shows in its output, so
    /// a restore is observable. `broken` makes `restore_handle` do nothing.
    #[derive(Debug)]
    struct FullEcho {
        inner: EchoEngine,
        n: u32,
        snaps: std::collections::HashMap<u64, u32>,
        next: u64,
        steering: f32,
        broken: bool,
    }

    impl FullEcho {
        fn new(broken: bool) -> Self {
            Self {
                inner: EchoEngine::new(4096),
                n: 0,
                snaps: std::collections::HashMap::new(),
                next: 0,
                steering: 1.0,
                broken,
            }
        }
    }

    impl Engine for FullEcho {
        fn generate(
            &mut self,
            prompt: engine_api::engine::Prompt<'_>,
            opts: &engine_api::engine::GenerationOptions,
            interrupt: &dyn Fn() -> bool,
            greedy: &dyn Fn() -> bool,
            on_event: &mut dyn FnMut(engine_api::engine::EngineEvent),
        ) -> Result<engine_api::engine::GenerationStats, EngineError> {
            on_event(engine_api::engine::EngineEvent::Text(format!(
                "n={} ",
                self.n
            )));
            self.n += 1;
            self.inner
                .generate(prompt, opts, interrupt, greedy, on_event)
        }
        fn ctx_size(&self) -> i32 {
            self.inner.ctx_size()
        }
        fn warm_reset(&mut self, _system: &str) -> Result<(), EngineError> {
            self.n = 0;
            Ok(())
        }
        fn release_session(&mut self) -> bool {
            self.n = 0;
            true
        }
        fn supports_handles(&self) -> bool {
            true
        }
        fn snapshot_handle(&mut self) -> Result<u64, EngineError> {
            self.next += 1;
            self.snaps.insert(self.next, self.n);
            Ok(self.next)
        }
        fn restore_handle(&mut self, handle: u64) -> Result<(), EngineError> {
            let n = *self
                .snaps
                .get(&handle)
                .ok_or_else(|| EngineError::new("unknown handle"))?;
            if !self.broken {
                self.n = n;
            }
            Ok(())
        }
        fn drop_handle(&mut self, handle: u64) {
            self.snaps.remove(&handle);
        }
        fn steering_ffn(&self) -> Option<f32> {
            Some(self.steering)
        }
        fn set_steering_ffn(&mut self, scale: f32) -> Result<(), EngineError> {
            self.steering = scale;
            Ok(())
        }
        fn has_vision(&self) -> bool {
            true
        }
        fn vision_encode_file(
            &mut self,
            path: &str,
        ) -> Result<engine_api::engine::VisionEmbedding, EngineError> {
            std::fs::metadata(path).map_err(|e| EngineError::new(format!("no such image: {e}")))?;
            Ok(engine_api::engine::VisionEmbedding::opaque(1, 4))
        }
    }

    fn full_expect() -> Expect {
        Expect {
            kv_by_path: false,
            caps: ExpectedCaps::of(&FullEcho::new(false)),
        }
    }

    #[test]
    fn an_engine_with_steering_vision_and_handles_passes_those_checks() {
        let mut e = wire(FullEcho::new(false));
        let r = run(&mut e, &full_expect());
        assert!(r.ok(), "{r:?}");
        for name in ["steering", "vision", "handles"] {
            assert!(r.passed.contains(&name), "{name} did not pass: {r:?}");
        }
    }

    #[test]
    fn a_restore_that_does_nothing_fails_exactly_the_handles_check() {
        let mut e = wire(FullEcho::new(true));
        let r = run(&mut e, &full_expect());
        let failed: Vec<_> = r.failed.iter().map(|(n, _)| *n).collect();
        assert_eq!(failed, ["handles"], "{r:?}");
    }

    #[test]
    fn steering_vision_and_handles_are_skipped_without_their_capability() {
        let mut e = wire(EchoEngine::new(4096));
        let r = run(&mut e, &expect(false));
        for name in ["steering", "vision", "handles"] {
            assert!(r.skipped.contains(&name), "{name} was not skipped: {r:?}");
        }
    }
}
