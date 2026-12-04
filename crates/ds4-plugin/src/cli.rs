// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Everything `main` decides before and around the engine open, kept free of
//! the C engine so it is compiled and tested without it (`PLANK_NO_DS4=1`):
//! the command line, the backend and context rules, the model-lock probe,
//! the file checks, the companion rules plank applies before an open, and the
//! handshake's tool-syntax id.
//!
//! The rules are plank's own (`make_local_engine` and the helpers it calls in
//! the root's `main.rs` and `download.rs`), copied rather than shared because
//! this crate may not depend on the root. Each copy names its origin.

use std::path::{Path, PathBuf};

use engine_api::gguf::ModelFamily;
use engine_api::native::Backend;
use engine_api::tuning::EngineTuning;
use local_inference_engine::ffi::{self, Ds4Backend};
use trace_stream::syntax::ToolSyntax;

// Printed by `main`, which has no use for it without the engine.
#[cfg_attr(not(ds4_engine), allow(dead_code))]
pub(crate) const USAGE: &str = "usage: ds4-plugin <model.gguf> [--ctx N] [--threads N] \
[--power P] [--mtp PATH] [--vision PATH] [--tuning-json JSON] [--chat [--max-tokens N] [--temp F]]";

/// plank's default context window (`config::DEFAULT_CTX_SIZE` in the root),
/// which a launch without `-c` caps at the window the model file declares.
/// A copy: the root crate is out of reach here.
pub(crate) const DEFAULT_CTX_SIZE: i32 = 1_048_576;

/// What the command line asks for.
#[derive(Debug, PartialEq)]
pub(crate) struct Args {
    pub(crate) model: PathBuf,
    /// `0` (or no `--ctx`) sizes the window as plank does without `-c`.
    pub(crate) ctx: i32,
    /// `0` keeps the engine's own thread count.
    pub(crate) threads: i32,
    /// `0` keeps the engine's own power setting; else `1..=100`.
    pub(crate) power: i32,
    /// `--tuning-json`, with `--mtp` and `--vision` laid over it.
    pub(crate) tuning: EngineTuning,
    /// Run the bare chat harness instead of serving the protocol.
    pub(crate) chat: bool,
    /// `--temp`, chat only.
    pub(crate) temp: Option<f32>,
    /// `--max-tokens`, chat only.
    pub(crate) max_tokens: Option<i32>,
}

/// The value after `flag`, refusing a flag given twice.
fn value<'a>(
    it: &mut impl Iterator<Item = &'a String>,
    seen: &mut Vec<&'static str>,
    flag: &'static str,
) -> Result<&'a str, String> {
    if seen.contains(&flag) {
        return Err(format!("{flag} given twice"));
    }
    seen.push(flag);
    it.next()
        .map(String::as_str)
        .ok_or_else(|| format!("{flag} needs a value"))
}

/// A whole number `>= min` for `flag`, or the refusal naming `what`.
fn number(v: &str, flag: &str, min: i32, what: &str) -> Result<i32, String> {
    v.parse::<i32>()
        .ok()
        .filter(|&n| n >= min)
        .ok_or_else(|| format!("{flag}: not {what}: {v}"))
}

/// Parses the command line (without the program name).
///
/// # Errors
/// The message for the first thing wrong with it.
pub(crate) fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut model = None;
    let mut ctx = 0;
    let mut threads = 0;
    let mut power = 0;
    let mut tuning = EngineTuning::default();
    let mut mtp = None;
    let mut vision = None;
    let mut chat = false;
    let mut temp = None;
    let mut max_tokens = None;
    let mut seen = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--chat" => {
                if chat {
                    return Err("--chat given twice".to_owned());
                }
                chat = true;
            }
            "--ctx" => {
                let v = value(&mut it, &mut seen, "--ctx")?;
                ctx = number(v, "--ctx", 0, "a token count")?;
            }
            "--threads" => {
                let v = value(&mut it, &mut seen, "--threads")?;
                threads = number(v, "--threads", 1, "a positive thread count")?;
            }
            "--power" => {
                // plank's `parse_power_percent`: 1 to 100.
                let v = value(&mut it, &mut seen, "--power")?;
                power = v
                    .parse::<i32>()
                    .ok()
                    .filter(|p| (1..=100).contains(p))
                    .ok_or_else(|| format!("--power: not a percentage from 1 to 100: {v}"))?;
            }
            "--mtp" => mtp = Some(PathBuf::from(value(&mut it, &mut seen, "--mtp")?)),
            "--vision" => vision = Some(PathBuf::from(value(&mut it, &mut seen, "--vision")?)),
            "--tuning-json" => {
                let v = value(&mut it, &mut seen, "--tuning-json")?;
                tuning = serde_json::from_str(v).map_err(|e| format!("--tuning-json: {e}"))?;
            }
            "--temp" => {
                let v = value(&mut it, &mut seen, "--temp")?;
                temp = Some(
                    v.parse::<f32>()
                        .ok()
                        .filter(|t| t.is_finite() && *t >= 0.0)
                        .ok_or_else(|| format!("--temp: not a temperature: {v}"))?,
                );
            }
            "--max-tokens" => {
                let v = value(&mut it, &mut seen, "--max-tokens")?;
                max_tokens = Some(number(v, "--max-tokens", 1, "a positive count")?);
            }
            other if other.starts_with('-') => return Err(format!("unknown option {other}")),
            other if model.is_none() => model = Some(PathBuf::from(other)),
            other => return Err(format!("unexpected argument {other}")),
        }
    }
    if !chat && (temp.is_some() || max_tokens.is_some()) {
        return Err("--temp and --max-tokens need --chat".to_owned());
    }
    // The flags win over the JSON whatever their order. A `--mtp` is a
    // companion the user named, as plank's `--mtp-model` is: never dropped by
    // the retry (`EngineTuning::without_auto_companion`).
    if let Some(p) = mtp {
        tuning.mtp_path = Some(p);
        tuning.mtp_path_explicit = true;
    }
    if let Some(p) = vision {
        tuning.vision_path = Some(p);
    }
    Ok(Args {
        model: model.ok_or("no model given")?,
        ctx,
        threads,
        power,
        tuning,
        chat,
        temp,
        max_tokens,
    })
}

/// The context window to open with: `explicit` when positive, else plank's
/// default capped at the model's declared window (`declared`, which is
/// `engine_api::gguf::default_ctx_size` in use). Returns the note plank prints
/// when the cap applied. plank's `ds4_ctx_size`.
pub(crate) fn ctx_size(explicit: i32, declared: impl FnOnce(i32) -> i32) -> (i32, Option<String>) {
    if explicit > 0 {
        return (explicit, None);
    }
    let ctx = declared(DEFAULT_CTX_SIZE);
    let note = (ctx != DEFAULT_CTX_SIZE)
        .then(|| format!("context {ctx} tokens (the model's declared window; --ctx to change)"));
    (ctx, note)
}

/// The backend this binary opens on: Metal, on macOS only. A tuning whose
/// `gpu_vram`/`gpu_devices` imply another backend (plank's `ds4_backend`, via
/// `EngineTuning::placement_backend`) is refused rather than opened on Metal,
/// as is a core built for another backend (`ffi::check_backend`).
///
/// # Errors
/// Why this build or this tuning cannot run.
pub(crate) fn ds4_backend(tuning: &EngineTuning, on_macos: bool) -> Result<Ds4Backend, String> {
    match tuning.placement_backend(None)? {
        None | Some(Backend::Metal) => {}
        Some(other) => {
            return Err(format!(
                "the tuning asks for the {} backend; ds4-plugin runs on Metal only",
                format!("{other:?}").to_lowercase()
            ));
        }
    }
    if !on_macos {
        return Err("ds4-plugin runs on Metal, which needs macOS".to_owned());
    }
    ffi::check_backend(Ds4Backend::Metal)?;
    Ok(Ds4Backend::Metal)
}

/// The single-instance lock file the C engine takes: `DS4_LOCK_FILE` when set
/// and non-empty, else `/tmp/ds4.lock`.
pub(crate) fn lock_path(env: Option<std::ffi::OsString>) -> PathBuf {
    env.filter(|p| !p.is_empty())
        .map_or_else(|| PathBuf::from("/tmp/ds4.lock"), Into::into)
}

/// Probes the model lock without keeping it, as plank's `acquire_model_lock`
/// does through `singleton::probe_lock`: an exclusive non-blocking `flock`
/// (`File::try_lock`), released at once so the engine can take it itself. A
/// path that cannot be opened counts as free; the engine's own check still
/// backstops it.
///
/// # Errors
/// plank's message when another process holds the lock, with the holder's
/// PID when the lock file names one.
pub(crate) fn probe_model_lock(path: &Path) -> Result<(), String> {
    let Ok(file) = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
    else {
        return Ok(());
    };
    if matches!(file.try_lock(), Err(std::fs::TryLockError::WouldBlock)) {
        // The engine writes its PID as the first line of the lock file.
        let who = std::fs::read_to_string(path)
            .ok()
            .and_then(|s| s.lines().next()?.trim().parse::<i32>().ok())
            .map_or_else(String::new, |pid| format!(" (PID {pid})"));
        return Err(format!(
            "another plank (ds4) instance is already running{who}. Only one instance can load the \
             ~82 GB DeepSeek V4 Flash model at a time — close the other instance and try again."
        ));
    }
    drop(file);
    Ok(())
}

/// Refuses a file the C would `exit` on rather than return an error for
/// (plank's `gpuyield::check_model_files`): missing, unreadable or not a
/// regular file.
///
/// # Errors
/// Names the first such file.
pub(crate) fn check_model_files<'p>(
    files: impl IntoIterator<Item = (&'p str, &'p Path)>,
) -> Result<(), String> {
    for (role, path) in files {
        let checked = std::fs::File::open(path)
            .and_then(|f| f.metadata())
            .and_then(|m| {
                if m.is_file() {
                    Ok(())
                } else {
                    Err(std::io::Error::other("not a regular file"))
                }
            });
        if let Err(e) = checked {
            return Err(format!(
                "the {role} file {} cannot be read ({e})",
                path.display()
            ));
        }
    }
    Ok(())
}

/// The companion rules plank's `download::ensure_side_artifacts` applies
/// before an open, minus everything that downloads or reads the machine (the
/// SSD-streaming auto-enable is the caller's, through `--tuning-json`):
/// Qwen opens no vision encoder and only a companion the user named (its PLE
/// sidecar); a `DeepSeek` model keeps its encoder only when it can take one, V4.1
/// never speculates with a chosen `DSpark` companion, and V4 with no companion
/// turns speculation off instead of failing to open. Returns the notes plank
/// prints for those changes.
///
/// # Errors
/// For a family the ds4 engine does not serve (Gemma, Flint, Inkling).
pub(crate) fn prepare_tuning(
    family: ModelFamily,
    supports_vision: bool,
    tuning: &mut EngineTuning,
) -> Result<Vec<&'static str>, String> {
    let mut notes = Vec::new();
    match family {
        ModelFamily::Gemma | ModelFamily::Flint | ModelFamily::Inkling => {
            return Err(format!(
                "a {} model does not run on the ds4 engine; ds4-plugin serves DeepSeek and Qwen",
                family.as_str()
            ));
        }
        ModelFamily::Qwen => {
            tuning.vision_path = None;
            if !tuning.mtp_path_explicit {
                tuning.mtp_path = None;
            }
            return Ok(notes);
        }
        ModelFamily::Ds4 | ModelFamily::Ds41 => {}
    }
    if !supports_vision {
        tuning.vision_path = None;
    }
    if family != ModelFamily::Ds4 {
        // plank's `drop_dspark_for_family`.
        if tuning.mtp && !tuning.mtp_path_explicit {
            tuning.mtp = false;
            tuning.mtp_strict = false;
            notes.push(
                "note: speculative decoding disabled (DSpark is not implemented for DeepSeek V4.1 Flash)",
            );
        }
        if !tuning.mtp_path_explicit {
            tuning.mtp_path = None;
        }
        return Ok(notes);
    }
    if tuning.mtp && tuning.mtp_path.is_none() {
        tuning.mtp = false;
        tuning.mtp_strict = false;
        notes.push(
            "note: speculative decoding disabled (no mtp companion for this model; pass --mtp <path> to enable it)",
        );
    }
    Ok(notes)
}

/// The handshake's tool-syntax id for the model the engine opened, decided
/// from its display name exactly as plank decides it for the same engine
/// (`ToolSyntax::for_model_name(&engine.model_name())`): `dsml` for `DeepSeek`
/// V4, `dsml41` for V4.1, `qwen` for Qwen3.8.
pub(crate) fn syntax_id(model_name: &str) -> &'static str {
    ToolSyntax::for_model_name(model_name).id()
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_host::chat::{Flat, TurnFormat as _};

    fn parse(args: &[&str]) -> Result<Args, String> {
        parse_args(&args.iter().map(|&s| s.to_owned()).collect::<Vec<_>>())
    }

    #[test]
    fn defaults_let_the_engine_size_and_tune_itself() {
        assert_eq!(
            parse(&["m.gguf"]),
            Ok(Args {
                model: PathBuf::from("m.gguf"),
                ctx: 0,
                threads: 0,
                power: 0,
                tuning: EngineTuning::default(),
                chat: false,
                temp: None,
                max_tokens: None,
            })
        );
    }

    #[test]
    fn every_flag_is_honoured_in_any_order() {
        let a = parse(&[
            "--threads",
            "8",
            "--ctx",
            "65536",
            "m.gguf",
            "--power",
            "90",
            "--vision",
            "/v.gguf",
            "--mtp",
            "/d.gguf",
        ])
        .unwrap();
        assert_eq!(a.model, PathBuf::from("m.gguf"));
        assert_eq!((a.ctx, a.threads, a.power), (65536, 8, 90));
        assert_eq!(a.tuning.mtp_path, Some(PathBuf::from("/d.gguf")));
        assert!(a.tuning.mtp_path_explicit, "a --mtp is the user's own");
        assert_eq!(a.tuning.vision_path, Some(PathBuf::from("/v.gguf")));
        assert!(!a.chat);
    }

    /// The command line plank's core builds for this binary
    /// (`plank::ds4plugin::ds4_plugin_args`, which pins the same fixture):
    /// it must parse, with the companions still chosen by plank.
    #[test]
    fn the_core_s_command_line_parses() {
        let fixture: Vec<String> =
            serde_json::from_str(include_str!("../tests/fixtures/core-args.json")).unwrap();
        let a = parse_args(&fixture).unwrap();
        assert_eq!(a.model, PathBuf::from("/m/DeepSeek-V4.1-Flash-Q2.gguf"));
        assert_eq!((a.ctx, a.threads, a.power), (65536, 8, 90));
        assert!(a.tuning.ssd_streaming);
        assert_eq!(a.tuning.mtp_path, Some(PathBuf::from("/m/draft.gguf")));
        assert!(!a.tuning.mtp_path_explicit, "plank chose this companion");
        assert_eq!(a.tuning.vision_path, Some(PathBuf::from("/m/vision.gguf")));
        assert!(!a.chat);
    }

    #[test]
    fn ctx_zero_means_size_it_like_no_ctx() {
        assert_eq!(parse(&["m.gguf", "--ctx", "0"]).unwrap().ctx, 0);
    }

    #[test]
    fn tuning_json_sets_the_other_knobs_and_the_flags_win() {
        let json =
            r#"{"ssd_streaming": true, "mtp_path": "/auto.gguf", "vision_path": "/v0.gguf"}"#;
        let a = parse(&["m.gguf", "--tuning-json", json]).unwrap();
        assert!(a.tuning.ssd_streaming);
        assert_eq!(a.tuning.mtp_path, Some(PathBuf::from("/auto.gguf")));
        assert!(!a.tuning.mtp_path_explicit, "a JSON companion stays auto");
        // Before or after the JSON, the flags override its fields.
        for args in [
            [
                "--mtp",
                "/d.gguf",
                "--vision",
                "/v.gguf",
                "--tuning-json",
                json,
            ],
            [
                "--tuning-json",
                json,
                "--mtp",
                "/d.gguf",
                "--vision",
                "/v.gguf",
            ],
        ] {
            let mut full = vec!["m.gguf"];
            full.extend(args);
            let a = parse(&full).unwrap();
            assert!(a.tuning.ssd_streaming);
            assert_eq!(a.tuning.mtp_path, Some(PathBuf::from("/d.gguf")));
            assert!(a.tuning.mtp_path_explicit);
            assert_eq!(a.tuning.vision_path, Some(PathBuf::from("/v.gguf")));
        }
    }

    #[test]
    fn bad_values_are_refused() {
        for bad in [
            &["m.gguf", "--ctx"][..],
            &["m.gguf", "--ctx", "-1"],
            &["m.gguf", "--ctx", "x"],
            &["m.gguf", "--threads", "0"],
            &["m.gguf", "--threads", "two"],
            &["m.gguf", "--power", "0"],
            &["m.gguf", "--power", "101"],
            &["m.gguf", "--power", "50%"],
            &["m.gguf", "--mtp"],
            &["m.gguf", "--vision"],
            &["m.gguf", "--tuning-json", "{not json"],
            &["m.gguf", "--tuning-json", r#"{"quality": "yes"}"#],
            &["m.gguf", "--tuning-json"],
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
        assert_eq!(
            parse(&["m.gguf", "--power", "101"]),
            Err("--power: not a percentage from 1 to 100: 101".to_owned())
        );
    }

    #[test]
    fn bad_command_lines_are_refused() {
        assert_eq!(parse(&[]), Err("no model given".to_owned()));
        assert_eq!(
            parse(&["a.gguf", "b.gguf"]),
            Err("unexpected argument b.gguf".to_owned())
        );
        assert_eq!(
            parse(&["m.gguf", "--metal"]),
            Err("unknown option --metal".to_owned())
        );
        assert!(parse(&["m.gguf", "--bogus"]).is_err());
    }

    #[test]
    fn a_flag_given_twice_is_refused() {
        assert_eq!(
            parse(&["m.gguf", "--ctx", "1", "--ctx", "2"]),
            Err("--ctx given twice".to_owned())
        );
        assert!(parse(&["m.gguf", "--mtp", "/a", "--mtp", "/b"]).is_err());
        assert!(parse(&["m.gguf", "--tuning-json", "{}", "--tuning-json", "{}"]).is_err());
        assert!(parse(&["m.gguf", "--chat", "--chat"]).is_err());
    }

    #[test]
    fn temp_and_max_tokens_are_chat_only_and_validated() {
        let a = parse(&["m.gguf", "--chat", "--temp", "0", "--max-tokens", "64"]).unwrap();
        assert!(a.chat);
        assert_eq!((a.temp, a.max_tokens), (Some(0.0), Some(64)));
        assert_eq!(
            parse(&["m.gguf", "--temp", "0.5"]),
            Err("--temp and --max-tokens need --chat".to_owned())
        );
        assert!(parse(&["m.gguf", "--max-tokens", "8"]).is_err());
        assert!(parse(&["m.gguf", "--chat", "--temp", "-1"]).is_err());
        assert!(parse(&["m.gguf", "--chat", "--temp", "x"]).is_err());
        assert!(parse(&["m.gguf", "--chat", "--temp", "inf"]).is_err());
        assert!(parse(&["m.gguf", "--chat", "--max-tokens", "0"]).is_err());
        assert!(parse(&["m.gguf", "--chat", "--temp"]).is_err());
    }

    #[test]
    fn ctx_follows_plank_s_rule() {
        // An explicit window is taken as given, without reading the file.
        assert_eq!(ctx_size(8192, |_| unreachable!()), (8192, None));
        // Without one, the default capped at the declared window, with
        // plank's note when the cap applied.
        assert_eq!(ctx_size(0, |d| d), (DEFAULT_CTX_SIZE, None));
        let (ctx, note) = ctx_size(0, |d| d.min(262_144));
        assert_eq!(ctx, 262_144);
        assert_eq!(
            note.as_deref(),
            Some("context 262144 tokens (the model's declared window; --ctx to change)")
        );
        // Through the real reader: a file it cannot read declares nothing.
        let missing = Path::new("/nonexistent/ds4-plugin-test.gguf");
        assert_eq!(
            ctx_size(0, |d| engine_api::gguf::default_ctx_size(missing, d)),
            (DEFAULT_CTX_SIZE, None)
        );
    }

    #[test]
    fn the_backend_is_metal_on_macos_only() {
        let t = EngineTuning::default();
        assert!(ds4_backend(&t, false).is_err());
        // On a mac the answer is the core's: a Metal core (or none) agrees.
        if ffi::built_backend().is_none_or(|b| b == Ds4Backend::Metal) {
            assert_eq!(ds4_backend(&t, true), Ok(Ds4Backend::Metal));
        }
    }

    #[test]
    fn a_tuning_that_places_layers_off_metal_is_refused() {
        let cuda = EngineTuning {
            gpu_vram: Some("auto".to_owned()),
            ..EngineTuning::default()
        };
        assert_eq!(
            ds4_backend(&cuda, true),
            Err("the tuning asks for the cuda backend; ds4-plugin runs on Metal only".to_owned())
        );
        let cpu = EngineTuning {
            gpu_vram: Some("0".to_owned()),
            ..EngineTuning::default()
        };
        assert!(ds4_backend(&cpu, true).unwrap_err().contains("cpu backend"));
    }

    #[test]
    fn the_lock_path_follows_ds4_lock_file() {
        assert_eq!(lock_path(None), PathBuf::from("/tmp/ds4.lock"));
        assert_eq!(lock_path(Some("".into())), PathBuf::from("/tmp/ds4.lock"));
        assert_eq!(
            lock_path(Some("/x/y.lock".into())),
            PathBuf::from("/x/y.lock")
        );
    }

    fn temp_lock(tag: &str) -> PathBuf {
        let p =
            std::env::temp_dir().join(format!("ds4-plugin-cli-{tag}-{}.lock", std::process::id()));
        std::fs::remove_file(&p).ok();
        p
    }

    #[test]
    fn the_probe_sees_a_held_lock_names_its_holder_and_never_keeps_it() {
        let path = temp_lock("probe");
        assert_eq!(probe_model_lock(&path), Ok(()));
        // The probe released it: a holder can take it right after.
        let holder = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        holder.try_lock().expect("the probe kept the lock");
        std::fs::write(&path, "4242\n").unwrap();
        let err = probe_model_lock(&path).unwrap_err();
        assert!(
            err.starts_with("another plank (ds4) instance is already running (PID 4242)."),
            "{err}"
        );
        drop(holder);
        assert_eq!(probe_model_lock(&path), Ok(()));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn an_unopenable_lock_path_counts_as_free() {
        assert_eq!(
            probe_model_lock(Path::new("/nonexistent-dir/ds4.lock")),
            Ok(())
        );
    }

    #[test]
    fn model_files_must_be_readable_regular_files() {
        let dir = std::env::temp_dir();
        let err = check_model_files([("model", Path::new("/nonexistent/m.gguf"))]).unwrap_err();
        assert!(
            err.starts_with("the model file /nonexistent/m.gguf cannot be read"),
            "{err}"
        );
        assert!(
            check_model_files([("model", dir.as_path())])
                .unwrap_err()
                .contains("not a regular file")
        );
        let file = dir.join(format!("ds4-plugin-cli-file-{}", std::process::id()));
        std::fs::write(&file, b"x").unwrap();
        assert_eq!(check_model_files([("model", file.as_path())]), Ok(()));
        std::fs::remove_file(&file).ok();
    }

    fn with_companions(explicit: bool) -> EngineTuning {
        EngineTuning {
            mtp_path: Some("/d.gguf".into()),
            mtp_path_explicit: explicit,
            vision_path: Some("/v.gguf".into()),
            ..EngineTuning::default()
        }
    }

    #[test]
    fn deepseek_v4_without_a_companion_turns_speculation_off() {
        let mut t = EngineTuning::default();
        let notes = prepare_tuning(ModelFamily::Ds4, false, &mut t).unwrap();
        assert!(!t.mtp && !t.mtp_strict);
        assert_eq!(notes.len(), 1);
        assert!(notes[0].contains("no mtp companion"), "{notes:?}");
        // With one, speculation stays on and the companion stays.
        let mut t = with_companions(false);
        assert!(
            prepare_tuning(ModelFamily::Ds4, true, &mut t)
                .unwrap()
                .is_empty()
        );
        assert!(t.mtp);
        assert_eq!(t.mtp_path, Some(PathBuf::from("/d.gguf")));
        assert_eq!(t.vision_path, Some(PathBuf::from("/v.gguf")));
    }

    #[test]
    fn a_model_that_cannot_take_an_encoder_drops_it() {
        let mut t = with_companions(false);
        prepare_tuning(ModelFamily::Ds4, false, &mut t).unwrap();
        assert_eq!(t.vision_path, None);
    }

    #[test]
    fn v41_drops_a_chosen_dspark_companion_but_keeps_a_named_one() {
        let mut t = with_companions(false);
        let notes = prepare_tuning(ModelFamily::Ds41, false, &mut t).unwrap();
        assert!(!t.mtp);
        assert_eq!(t.mtp_path, None);
        assert!(notes[0].contains("DeepSeek V4.1"), "{notes:?}");
        let mut t = with_companions(true);
        assert!(
            prepare_tuning(ModelFamily::Ds41, false, &mut t)
                .unwrap()
                .is_empty()
        );
        assert!(t.mtp);
        assert_eq!(t.mtp_path, Some(PathBuf::from("/d.gguf")));
    }

    #[test]
    fn qwen_opens_no_encoder_and_only_a_named_companion() {
        let mut t = with_companions(false);
        assert!(
            prepare_tuning(ModelFamily::Qwen, true, &mut t)
                .unwrap()
                .is_empty()
        );
        assert_eq!((t.vision_path, t.mtp_path), (None, None));
        assert!(t.mtp, "Qwen speculates from its own GGUF");
        let mut t = with_companions(true);
        prepare_tuning(ModelFamily::Qwen, true, &mut t).unwrap();
        assert_eq!(t.mtp_path, Some(PathBuf::from("/d.gguf")));
    }

    #[test]
    fn the_native_families_are_refused() {
        for f in [ModelFamily::Gemma, ModelFamily::Flint, ModelFamily::Inkling] {
            let err = prepare_tuning(f, false, &mut EngineTuning::default()).unwrap_err();
            assert!(err.contains(f.as_str()), "{err}");
        }
    }

    #[test]
    fn the_syntax_id_follows_the_model_name_as_plank_decides_it() {
        for (name, id) in [
            ("DeepSeek V4 Flash", "dsml"),
            ("DeepSeek V4.1 Flash", "dsml41"),
            ("Qwen3.8 Flash Next", "qwen"),
        ] {
            assert_eq!(syntax_id(name), id, "{name}");
            assert!(ToolSyntax::from_id(id).is_some(), "{id} is a known id");
        }
    }

    /// `--chat` writes its transcript with `engine_host::chat::Flat`, whose
    /// `[user]` / `[assistant]` header lines are the role-tagged text
    /// `Ds4Session` reconciles through `ds4tokens::parse_sections`: a
    /// two-turn chat with no system prompt comes back as its turns.
    #[test]
    fn a_two_turn_chat_transcript_parses_into_its_sections() {
        let transcript = [
            Flat.user("Name a fruit."),
            Flat.assistant("Apple."),
            Flat.user("And a colour?"),
        ]
        .concat();
        assert_eq!(
            engine_api::ds4tokens::parse_sections(&transcript),
            vec![
                ("user", "Name a fruit.".to_owned()),
                ("assistant", "Apple.".to_owned()),
                ("user", "And a colour?".to_owned()),
            ]
        );
        // A multi-line reply stays one section.
        let t = [Flat.user("Two lines?"), Flat.assistant("one\n\ntwo")].concat();
        assert_eq!(
            engine_api::ds4tokens::parse_sections(&t),
            vec![
                ("user", "Two lines?".to_owned()),
                ("assistant", "one\n\ntwo".to_owned()),
            ]
        );
    }
}
