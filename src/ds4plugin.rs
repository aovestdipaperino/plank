// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! The pure half of the ds4 plugin route: the `ds4-plugin` command line the
//! core builds from a finished open (model, window, threads, power and the
//! whole resolved [`EngineTuning`]), the tool syntax a model file runs under,
//! and the backend the plugin can serve.
//!
//! The core keeps every decision that needs the machine or a download
//! (`make_local_engine` in the binary): the backend, the RAM floor, the model
//! and companion downloads, the context window and SSD streaming. The plugin
//! gets their result through `--tuning-json` and only repeats the companion
//! rules that need no probing (`crates/ds4-plugin/src/cli.rs`), which are
//! idempotent over a tuning the core already prepared.

use std::ffi::OsString;
use std::path::Path;

use crate::config::EngineTuning;
use crate::ffi::Ds4Backend;
use crate::gguf::ModelFamily;
use crate::sysprompt::ToolSyntax;

/// The `ds4-plugin` arguments for an open of `model`:
/// `<model> [--ctx N] [--threads N] [--power P] --tuning-json <JSON>`.
///
/// A value the plugin's parser refuses is the engine's own default here, so
/// it is left out: `ctx_size` and `n_threads` below 1, `power_percent`
/// outside 1 to 100. The companions travel inside the JSON, never as
/// `--mtp`/`--vision`: the plugin marks a `--mtp` as named by the user, which
/// would stop its retry from dropping a companion plank chose itself
/// (`EngineTuning::without_auto_companion`), while the JSON keeps
/// `mtp_path_explicit` as the core resolved it.
///
/// # Errors
/// The tuning cannot be written as JSON, which happens only for a companion
/// path that is not UTF-8.
pub fn ds4_plugin_args(
    model: &Path,
    ctx_size: i32,
    n_threads: i32,
    power_percent: i32,
    tuning: &EngineTuning,
) -> Result<Vec<OsString>, String> {
    let mut args = vec![model.as_os_str().to_owned()];
    let mut flag = |name: &str, value: i32| {
        args.push(name.into());
        args.push(value.to_string().into());
    };
    if ctx_size > 0 {
        flag("--ctx", ctx_size);
    }
    if n_threads > 0 {
        flag("--threads", n_threads);
    }
    if (1..=100).contains(&power_percent) {
        flag("--power", power_percent);
    }
    let json = serde_json::to_string(tuning)
        .map_err(|e| format!("the tuning cannot be passed to ds4-plugin: {e}"))?;
    args.push("--tuning-json".into());
    args.push(json.into());
    Ok(args)
}

/// The tool syntax the ds4 engine runs a model of `family` under, the
/// dialect `ds4-plugin` reports at the handshake (it decides from the
/// engine's model name, `ToolSyntax::for_model_name`, which names the same
/// family): `dsml` for `DeepSeek` V4, `dsml41` for V4.1, `qwen` for Qwen.
/// `None` for the families the ds4 engine does not serve.
#[must_use]
pub fn syntax_for_family(family: ModelFamily) -> Option<ToolSyntax> {
    match family {
        ModelFamily::Ds4 => Some(ToolSyntax::Dsml),
        ModelFamily::Ds41 => Some(ToolSyntax::Dsml41),
        ModelFamily::Qwen => Some(ToolSyntax::Qwen),
        ModelFamily::Gemma | ModelFamily::Flint | ModelFamily::Inkling => None,
    }
}

/// [`syntax_for_family`] for the model file at `path`, read from its own
/// header, or `None` when it is not on disk yet. Before the download the
/// catalog's `syntax` hint stands in for it ([`route_syntax`]).
#[must_use]
pub fn syntax_on_disk(path: &Path) -> Option<ToolSyntax> {
    if !path.is_file() {
        return None;
    }
    syntax_for_family(crate::gguf::family_of(path))
}

/// The dialect the ds4 route selects a plugin entry by: the file's own
/// ([`syntax_on_disk`]) once it is on disk, else the catalog's `syntax`
/// hint (`Selection::syntax`), which is what lets an engine not downloaded
/// yet reach its plugin on the first launch. The file wins whenever it
/// exists, whatever the hint says: a mismatch is not an error, the hint is
/// only a forecast of what the header will say. A hint that is not one of
/// the ds4 engine's dialects (`dsml`, `dsml41`, `qwen`) is ignored.
#[must_use]
pub fn route_syntax(path: &Path, hint: Option<&str>) -> Option<ToolSyntax> {
    if path.is_file() {
        return syntax_on_disk(path);
    }
    hint.and_then(ToolSyntax::from_id)
        .filter(|s| matches!(s, ToolSyntax::Dsml | ToolSyntax::Dsml41 | ToolSyntax::Qwen))
}

/// Why `ds4-plugin` cannot serve a launch on `backend`, or `None` for
/// Metal, the only backend it opens. The plugin never sees `--cpu` or
/// `--cuda` (they are not in the tuning), so the core refuses them here
/// rather than let the plugin open on Metal anyway.
#[must_use]
pub fn backend_refusal(backend: Ds4Backend) -> Option<String> {
    (backend != Ds4Backend::Metal).then(|| {
        format!(
            "ds4-plugin runs on Metal only; this launch asks for the {} backend",
            backend.label()
        )
    })
}

/// The last `max_lines` non-blank lines of `appended`, the text a plugin
/// added to the host log during a failed start, joined by newlines: what it
/// said before exiting (for the model lock, plank's own "another plank (ds4)
/// instance is already running" line), shown with the error instead of only
/// pointing at the log. Empty when it wrote nothing.
#[must_use]
pub fn stderr_tail(appended: &str, max_lines: usize) -> String {
    let lines: Vec<&str> = appended
        .lines()
        .map(str::trim_end)
        .filter(|l| !l.trim().is_empty())
        .collect();
    lines[lines.len().saturating_sub(max_lines)..].join("\n")
}

/// The directory of Metal kernel sources to hand a spawned ds4 plugin as
/// `DS4_METAL_DIR`, or `None` when this build has none to offer.
///
/// The C engine compiles its kernels from source at model load and finds
/// them through that variable, a path baked in at build time, or
/// `../share/plank/metal` beside its own executable. A managed plugin is a
/// bare file installed under the plank home, so none of the last two resolve
/// for it: the CI runner's checkout is not on this machine and nothing sits
/// beside it. The core links the same engine and ships the kernels beside
/// itself (`share/plank/metal`), so it names its own copy.
#[must_use]
pub fn metal_dir() -> Option<std::path::PathBuf> {
    #[cfg(ds4_engine)]
    {
        let dir = local_inference_engine::metal::source_dir();
        dir.is_dir().then_some(dir)
    }
    #[cfg(not(ds4_engine))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn strings(args: &[OsString]) -> Vec<String> {
        args.iter()
            .map(|a| a.to_str().unwrap().to_owned())
            .collect()
    }

    /// The `--tuning-json` value, parsed back the way the plugin parses it.
    fn tuning_of(args: &[String]) -> EngineTuning {
        let i = args.iter().position(|a| a == "--tuning-json").unwrap();
        serde_json::from_str(&args[i + 1]).unwrap()
    }

    #[test]
    fn zero_values_are_left_to_the_engine() {
        let args = strings(
            &ds4_plugin_args(Path::new("/m/q.gguf"), 0, 0, 0, &EngineTuning::default()).unwrap(),
        );
        assert_eq!(args[..2], ["/m/q.gguf", "--tuning-json"]);
        assert_eq!(args.len(), 3);
        assert_eq!(tuning_of(&args), EngineTuning::default());
        // Out of the parser's range is the same as unset.
        let args = strings(
            &ds4_plugin_args(Path::new("m.gguf"), -1, -4, 101, &EngineTuning::default()).unwrap(),
        );
        assert_eq!(args.len(), 3, "{args:?}");
    }

    #[test]
    fn the_window_threads_and_power_are_passed_when_set() {
        let args = strings(
            &ds4_plugin_args(
                Path::new("/m/q.gguf"),
                262_144,
                8,
                100,
                &EngineTuning::default(),
            )
            .unwrap(),
        );
        assert_eq!(
            args[..7],
            [
                "/m/q.gguf",
                "--ctx",
                "262144",
                "--threads",
                "8",
                "--power",
                "100"
            ]
        );
        assert_eq!(args[7], "--tuning-json");
        assert_eq!(args.len(), 9);
        let args =
            strings(&ds4_plugin_args(Path::new("m"), 0, 0, 1, &EngineTuning::default()).unwrap());
        assert_eq!(args[..3], ["m", "--power", "1"]);
    }

    #[test]
    fn the_resolved_tuning_travels_whole_in_the_json() {
        let tuning = EngineTuning {
            ssd_streaming: true,
            ssd_streaming_cache_experts: 12,
            mtp_path: Some(PathBuf::from("/m/draft.gguf")),
            mtp_path_explicit: false,
            vision_path: Some(PathBuf::from("/m/vision.gguf")),
            ..EngineTuning::default()
        };
        let args =
            strings(&ds4_plugin_args(Path::new("/m/v41.gguf"), 65_536, 0, 0, &tuning).unwrap());
        assert_eq!(tuning_of(&args), tuning);
        // A companion the user named stays named.
        let named = EngineTuning {
            mtp_path_explicit: true,
            ..tuning
        };
        let args = strings(&ds4_plugin_args(Path::new("m"), 0, 0, 0, &named).unwrap());
        assert!(tuning_of(&args).mtp_path_explicit);
    }

    #[cfg(unix)]
    #[test]
    fn a_path_json_cannot_carry_is_refused_not_mangled() {
        use std::os::unix::ffi::OsStrExt as _;
        let tuning = EngineTuning {
            mtp_path: Some(PathBuf::from(std::ffi::OsStr::from_bytes(b"/m/\xff.gguf"))),
            ..EngineTuning::default()
        };
        assert!(ds4_plugin_args(Path::new("m"), 0, 0, 0, &tuning).is_err());
    }

    #[test]
    fn companions_never_become_flags() {
        let tuning = EngineTuning {
            mtp_path: Some(PathBuf::from("/m/draft.gguf")),
            vision_path: Some(PathBuf::from("/m/vision.gguf")),
            ..EngineTuning::default()
        };
        let args = strings(&ds4_plugin_args(Path::new("m"), 0, 0, 0, &tuning).unwrap());
        assert!(
            !args.iter().any(|a| a == "--mtp" || a == "--vision"),
            "{args:?}"
        );
    }

    /// The command line pinned in the fixture `crates/ds4-plugin` parses with
    /// its own parser (`cli::tests`): a change on either side fails a test.
    #[test]
    fn the_args_match_the_fixture_the_plugin_parses() {
        let fixture: Vec<String> = serde_json::from_str(include_str!(
            "../crates/ds4-plugin/tests/fixtures/core-args.json"
        ))
        .unwrap();
        let fixture_tuning = tuning_of(&fixture);
        let built = strings(
            &ds4_plugin_args(Path::new(&fixture[0]), 65_536, 8, 90, &fixture_tuning).unwrap(),
        );
        assert_eq!(built.len(), fixture.len());
        // Every element literally, but the JSON, which the fixture writes
        // with only the fields it sets: compared as the tuning it carries.
        let json = fixture.len() - 1;
        assert_eq!(built[..json], fixture[..json]);
        assert_eq!(tuning_of(&built), fixture_tuning);
        assert!(fixture_tuning.ssd_streaming);
        assert_eq!(
            fixture_tuning.mtp_path,
            Some(PathBuf::from("/m/draft.gguf"))
        );
    }

    #[test]
    fn each_ds4_family_has_its_dialect() {
        assert_eq!(syntax_for_family(ModelFamily::Ds4), Some(ToolSyntax::Dsml));
        assert_eq!(
            syntax_for_family(ModelFamily::Ds41),
            Some(ToolSyntax::Dsml41)
        );
        assert_eq!(syntax_for_family(ModelFamily::Qwen), Some(ToolSyntax::Qwen));
        for other in [ModelFamily::Gemma, ModelFamily::Flint, ModelFamily::Inkling] {
            assert_eq!(syntax_for_family(other), None, "{other:?}");
        }
        // The same answer the plugin gives from the engine's model name.
        for (family, name) in [
            (ModelFamily::Ds4, "DeepSeek V4 Flash"),
            (ModelFamily::Ds41, "DeepSeek V4.1 Flash"),
            (ModelFamily::Qwen, "Qwen3.8 Flash Next"),
        ] {
            assert_eq!(
                syntax_for_family(family),
                Some(ToolSyntax::for_model_name(name))
            );
        }
    }

    #[test]
    fn a_missing_file_has_no_dialect_yet() {
        assert_eq!(
            syntax_on_disk(Path::new("/nonexistent/ds4plugin-test.gguf")),
            None
        );
    }

    #[test]
    fn the_catalog_hint_names_the_dialect_while_the_file_is_absent() {
        let absent = Path::new("/nonexistent/ds4plugin-hint.gguf");
        for (hint, want) in [
            ("dsml", ToolSyntax::Dsml),
            ("dsml41", ToolSyntax::Dsml41),
            ("qwen", ToolSyntax::Qwen),
        ] {
            assert_eq!(route_syntax(absent, Some(hint)), Some(want), "{hint}");
        }
        assert_eq!(route_syntax(absent, None), None);
    }

    #[test]
    fn the_file_on_disk_wins_over_the_hint() {
        // Not a GGUF: the header reads as DeepSeek V4, as the C's own
        // fallthrough does, so a `qwen` hint is overruled by the file.
        let dir = std::env::temp_dir().join(format!("plank-ds4hint-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("model.gguf");
        std::fs::write(&file, b"not a gguf").unwrap();
        assert_eq!(route_syntax(&file, Some("qwen")), Some(ToolSyntax::Dsml));
        assert_eq!(route_syntax(&file, None), Some(ToolSyntax::Dsml));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_hint_outside_the_ds4_dialects_is_ignored() {
        let absent = Path::new("/nonexistent/ds4plugin-hint.gguf");
        for hint in ["gemma", "flint", "inkling", "dsml42", "", "QWEN"] {
            assert_eq!(route_syntax(absent, Some(hint)), None, "{hint}");
        }
    }

    #[test]
    fn only_metal_is_served() {
        assert_eq!(backend_refusal(Ds4Backend::Metal), None);
        assert_eq!(
            backend_refusal(Ds4Backend::Cpu).as_deref(),
            Some("ds4-plugin runs on Metal only; this launch asks for the cpu backend")
        );
        assert!(
            backend_refusal(Ds4Backend::Cuda)
                .unwrap()
                .contains(Ds4Backend::Cuda.label())
        );
    }

    #[test]
    fn the_stderr_tail_keeps_the_last_said_lines() {
        let log = "ds4-plugin: loading\n\nds4-plugin: another plank (ds4) instance is already running (PID 7).\n\n";
        assert_eq!(
            stderr_tail(log, 1),
            "ds4-plugin: another plank (ds4) instance is already running (PID 7)."
        );
        assert_eq!(
            stderr_tail(log, 5),
            "ds4-plugin: loading\nds4-plugin: another plank (ds4) instance is already running (PID 7)."
        );
        assert_eq!(stderr_tail("", 3), "");
        assert_eq!(stderr_tail("\n  \n", 3), "");
    }
}
