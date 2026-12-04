// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Where a launch of an engine family that has an engine plugin runs its
//! engine: in this process, in the plugin binary an explicit variable names,
//! or in the managed plugin from the catalog (`PLANK_ENGINE_PLUGINS=1`).
//!
//! Everything here is pure: the process-spawning half (argument builders,
//! the spawn closure, the trust prompt) lives in the binary, which owns the
//! launch configuration.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use crate::engineplugin::Launch;
use crate::engines::{Catalog, PluginEntry};

/// An engine family that can run in an engine plugin: what its messages
/// call it, the variable that names an explicit plugin binary, and the
/// catalog `syntax_id`s whose plugins serve it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PluginFamily {
    /// The lowercase name in messages (`flint plugin unavailable`).
    pub name: &'static str,
    /// The name of the engine running in-process, in messages
    /// (`running Flint in-process`).
    pub display: &'static str,
    /// The variable naming an explicit plugin binary.
    pub env_var: &'static str,
    /// The catalog `syntax_id`s of this family's plugins; the launch's own
    /// syntax id selects among them.
    pub catalog_syntax_ids: &'static [&'static str],
}

/// Flint (`flint-plugin`, `PLANK_FLINT_PLUGIN`).
pub const FLINT: PluginFamily = PluginFamily {
    name: "flint",
    display: "Flint",
    env_var: "PLANK_FLINT_PLUGIN",
    catalog_syntax_ids: &["flint"],
};

/// Where a launch of a [`PluginFamily`] runs its engine.
#[derive(Debug, PartialEq, Eq)]
pub enum Route {
    /// In this process.
    InProcess,
    /// In this process too: the family's variable names no existing file.
    Ignored(PathBuf),
    /// In the plugin binary the family's variable names, or the managed one
    /// already installed and trusted.
    Plugin(PathBuf),
    /// In the managed plugin (`PLANK_ENGINE_PLUGINS=1`), which still has to
    /// be installed or trusted: the caller runs `ensure_ready_in`.
    Managed,
    /// In this process, because the managed plugin cannot be used: the
    /// reason is printed as one line.
    Unavailable(String),
}

/// Whether a launch runs its engine in the plugin binary `var` (the
/// family's variable) names: only when it names an existing file, never
/// inside a `plank --engine-host` (a host must not spawn another host), and
/// never for `plank serve`, which stays on the in-process engine. `args` is
/// this launch's, without `argv[0]`.
///
/// A relative value, a bare name included, is a path from `launch_dir`
/// (the directory plank was launched from), and the route carries it
/// absolute: checked against the current directory it would break after
/// `--chdir` or `--worktree`, and a bare name handed to the spawn would be
/// looked up on `PATH`, running a binary the check never saw.
#[must_use]
fn explicit_route(var: Option<&OsStr>, hosting: bool, args: &[String], launch_dir: &Path) -> Route {
    if hosting || args.first().map(String::as_str) == Some("serve") {
        return Route::InProcess;
    }
    match var {
        None => Route::InProcess,
        Some(v) if v.is_empty() => Route::InProcess,
        Some(v) => {
            let joined = launch_dir.join(v);
            // `absolute` drops `.` components; it fails only on an empty path.
            let path = std::path::absolute(&joined).unwrap_or(joined);
            if path.is_file() {
                Route::Plugin(path)
            } else {
                Route::Ignored(path)
            }
        }
    }
}

/// [`explicit_route`] plus the managed route for `family`. The family's
/// variable (`env_plugin`) keeps priority, and a host or `plank serve`
/// never routes. Otherwise, with `managed_enabled`, `resolved` (the catalog
/// plugin's [`Launch`], `None` when the catalog has no entry or target for
/// this machine) picks the route; without a known home (`home_known`) the
/// managed route is refused.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn route(
    family: &PluginFamily,
    env_plugin: Option<&OsStr>,
    managed_enabled: bool,
    host_mode: bool,
    args: &[String],
    launch_dir: &Path,
    resolved: Option<Launch>,
    home_known: bool,
) -> Route {
    let route = explicit_route(env_plugin, host_mode, args, launch_dir);
    let skipped = host_mode || args.first().map(String::as_str) == Some("serve");
    if !managed_enabled || skipped || env_plugin.is_some_and(|v| !v.is_empty()) {
        return route;
    }
    // Without `HOME` the plank home is `./.plank`, a path relative to
    // wherever the launch happens to run: a plugin installed, trusted and
    // executed from there would be whatever that directory holds.
    if !home_known {
        return Route::Unavailable("HOME is not set".to_owned());
    }
    match resolved {
        Some(Launch::Ready(path)) => Route::Plugin(path),
        Some(Launch::NeedsInstall | Launch::NeedsTrust { .. }) => Route::Managed,
        None => Route::Unavailable(format!("no {} plugin for this platform", family.name)),
    }
}

/// The catalog's plugin for `family` serving `syntax_id` when it has a
/// build for `target`; `None` also when `syntax_id` is not the family's.
#[must_use]
pub fn entry_for(
    family: &PluginFamily,
    syntax_id: &str,
    catalog: &Catalog,
    target: &str,
) -> Option<PluginEntry> {
    if !family.catalog_syntax_ids.contains(&syntax_id) {
        return None;
    }
    catalog
        .plugins
        .values()
        .find(|p| p.syntax_id == syntax_id && p.targets.contains_key(target))
        .cloned()
}

/// The one line printed when the managed plugin cannot be used.
#[must_use]
pub fn fallback_line(family: &PluginFamily, reason: &str) -> String {
    format!(
        "plank: {} plugin unavailable: {reason}; running {} in-process",
        family.name, family.display
    )
}

/// The one line printed when the family's variable names no existing file.
#[must_use]
pub fn ignored_line(family: &PluginFamily, path: &Path) -> String {
    format!(
        "plank: {} ignored: {} is not a file; running {} in-process",
        family.env_var,
        path.display(),
        family.display
    )
}

/// Whether `PLANK_ENGINE_PLUGINS` turns the managed plugin route on: only
/// the exact value `1`.
#[must_use]
pub fn managed_plugins_enabled(var: &str) -> bool {
    var == "1"
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The directory these tests run from, standing for the launch one.
    fn here() -> std::path::PathBuf {
        std::env::current_dir().unwrap()
    }

    /// A fresh scratch directory under the temp dir.
    fn flint_plugin_scratch(tag: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("plank-flint-plugin-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_relative_plank_flint_plugin_resolves_against_the_launch_directory() {
        let launch = flint_plugin_scratch("relative");
        std::fs::create_dir_all(launch.join("bin")).unwrap();
        std::fs::write(launch.join("bin").join("fp"), b"").unwrap();
        std::fs::write(launch.join("fp-bare"), b"").unwrap();
        let args = ["-m".to_string(), "flint".to_string()];
        // Neither file is in the directory the tests run from, so only the
        // launch directory can make them resolve.
        assert_eq!(
            explicit_route(Some("bin/fp".as_ref()), false, &args, &launch),
            Route::Plugin(launch.join("bin").join("fp"))
        );
        assert_eq!(
            explicit_route(Some("./bin/fp".as_ref()), false, &args, &launch),
            Route::Plugin(launch.join("bin").join("fp"))
        );
        // A bare name is a file in the launch directory, not a PATH lookup.
        assert_eq!(
            explicit_route(Some("fp-bare".as_ref()), false, &args, &launch),
            Route::Plugin(launch.join("fp-bare"))
        );
        let _ = std::fs::remove_dir_all(&launch);
    }

    #[test]
    fn a_bare_plank_flint_plugin_absent_from_the_launch_directory_is_ignored() {
        let launch = flint_plugin_scratch("bare-launch");
        // A directory standing for one on PATH, holding a file of that name:
        // the spawn would find it there, so the gate must not route to it.
        let on_path = flint_plugin_scratch("bare-path");
        std::fs::write(on_path.join("fp-on-path"), b"").unwrap();
        let args = ["-m".to_string(), "flint".to_string()];
        assert_eq!(
            explicit_route(Some("fp-on-path".as_ref()), false, &args, &launch),
            Route::Ignored(launch.join("fp-on-path"))
        );
        let _ = std::fs::remove_dir_all(&launch);
        let _ = std::fs::remove_dir_all(&on_path);
    }

    #[test]
    fn plank_flint_plugin_routes_only_to_an_existing_file() {
        let launch = ["-m".to_string(), "flint".to_string()];
        // The test binary itself: a file that certainly exists.
        let exe = std::env::current_exe().unwrap();
        assert_eq!(
            explicit_route(Some(exe.as_os_str()), false, &launch, &here()),
            Route::Plugin(exe.clone())
        );
        assert_eq!(
            explicit_route(Some(exe.as_os_str()), false, &[], &here()),
            Route::Plugin(exe.clone())
        );
        let missing = std::env::temp_dir().join(format!(
            "plank-no-flint-plugin-{}/flint-plugin",
            std::process::id()
        ));
        assert_eq!(
            explicit_route(Some(missing.as_os_str()), false, &launch, &here()),
            Route::Ignored(missing)
        );
        // A directory is no binary to run.
        let dir = std::env::temp_dir();
        assert_eq!(
            explicit_route(Some(dir.as_os_str()), false, &launch, &here()),
            Route::Ignored(dir)
        );
    }

    #[test]
    fn an_unset_or_empty_plank_flint_plugin_keeps_flint_in_process() {
        let launch = ["-m".to_string(), "flint".to_string()];
        assert_eq!(
            explicit_route(None, false, &launch, &here()),
            Route::InProcess
        );
        assert_eq!(
            explicit_route(Some(std::ffi::OsStr::new("")), false, &launch, &here()),
            Route::InProcess
        );
    }

    #[test]
    fn an_engine_host_ignores_plank_flint_plugin() {
        let launch = ["-m".to_string(), "flint".to_string()];
        let exe = std::env::current_exe().unwrap();
        // A host inherits the variable; it must serve its own engine, never
        // spawn another host behind it.
        assert_eq!(
            explicit_route(Some(exe.as_os_str()), true, &launch, &here()),
            Route::InProcess
        );
        let missing = std::env::temp_dir().join("plank-no-flint-plugin-host");
        assert_eq!(
            explicit_route(Some(missing.as_os_str()), true, &launch, &here()),
            Route::InProcess
        );
    }

    #[test]
    fn plank_serve_stays_off_the_flint_plugin_route() {
        let exe = std::env::current_exe().unwrap();
        let serve = ["serve".to_string(), "-m".to_string(), "flint".to_string()];
        assert_eq!(
            explicit_route(Some(exe.as_os_str()), false, &serve, &here()),
            Route::InProcess
        );
        // Only the subcommand position counts: a model named "serve" routes.
        let named = ["-m".to_string(), "serve".to_string()];
        assert_eq!(
            explicit_route(Some(exe.as_os_str()), false, &named, &here()),
            Route::Plugin(exe)
        );
    }

    mod managed_flint {
        use super::*;
        use crate::engineplugin::Launch;

        fn flint_route(
            env: Option<&std::ffi::OsStr>,
            managed: bool,
            hosting: bool,
            args: &[String],
            launch_dir: &std::path::Path,
            resolved: Option<Launch>,
            home_known: bool,
        ) -> Route {
            super::route(
                &FLINT, env, managed, hosting, args, launch_dir, resolved, home_known,
            )
        }

        fn route(
            env: Option<&std::ffi::OsStr>,
            managed: bool,
            hosting: bool,
            args: &[String],
            resolved: Option<Launch>,
        ) -> Route {
            flint_route(env, managed, hosting, args, &here(), resolved, true)
        }

        #[test]
        fn the_managed_route_refuses_without_a_home() {
            let ready = Some(Launch::Ready(std::path::PathBuf::from("/p/flint-plugin")));
            assert_eq!(
                flint_route(None, true, false, &[], &here(), ready.clone(), false),
                Route::Unavailable("HOME is not set".to_owned())
            );
            // The explicit variable and the skipped modes do not need a home.
            assert_eq!(
                flint_route(None, true, true, &[], &here(), ready, false),
                Route::InProcess
            );
        }

        #[test]
        fn the_managed_route_is_off_unless_enabled() {
            for l in [
                Some(Launch::Ready("/p".into())),
                Some(Launch::NeedsInstall),
                None,
            ] {
                assert_eq!(route(None, false, false, &[], l), Route::InProcess);
            }
        }

        #[test]
        fn a_ready_plugin_runs_and_a_pending_one_is_resolved_by_the_caller() {
            let ready = Launch::Ready("/p/flint-plugin".into());
            assert_eq!(
                route(None, true, false, &[], Some(ready)),
                Route::Plugin("/p/flint-plugin".into())
            );
            assert_eq!(
                route(None, true, false, &[], Some(Launch::NeedsInstall)),
                Route::Managed
            );
            let trust = Launch::NeedsTrust {
                sha256: "a".repeat(64),
                previously_trusted: None,
            };
            assert_eq!(route(None, true, false, &[], Some(trust)), Route::Managed);
            // An empty variable is unset.
            assert_eq!(
                route(
                    Some("".as_ref()),
                    true,
                    false,
                    &[],
                    Some(Launch::NeedsInstall)
                ),
                Route::Managed
            );
        }

        #[test]
        fn no_entry_or_target_falls_back_in_process_with_a_reason() {
            let Route::Unavailable(reason) = route(None, true, false, &[], None) else {
                panic!("expected a fallback");
            };
            assert_eq!(reason, "no flint plugin for this platform");
        }

        #[test]
        fn plank_flint_plugin_keeps_priority_over_the_managed_route() {
            let exe = std::env::current_exe().unwrap();
            let ready = Some(Launch::Ready("/managed".into()));
            assert_eq!(
                route(Some(exe.as_os_str()), true, false, &[], ready.clone()),
                Route::Plugin(exe)
            );
            let missing = std::env::temp_dir().join("plank-no-such-flint-plugin");
            assert_eq!(
                route(Some(missing.as_os_str()), true, false, &[], ready),
                Route::Ignored(missing)
            );
        }

        #[test]
        fn host_mode_and_serve_never_route() {
            let ready = Some(Launch::Ready("/managed".into()));
            assert_eq!(
                route(None, true, true, &[], ready.clone()),
                Route::InProcess
            );
            assert_eq!(route(None, true, true, &[], None), Route::InProcess);
            let serve = ["serve".to_string()];
            assert_eq!(route(None, true, false, &serve, ready), Route::InProcess);
        }

        #[test]
        fn the_fallback_line_names_the_reason() {
            assert_eq!(
                fallback_line(&FLINT, "plugin flint not trusted"),
                "plank: flint plugin unavailable: plugin flint not trusted; \
                 running Flint in-process"
            );
        }

        fn catalog_with(target: &str) -> crate::engines::Catalog {
            let sha = "a".repeat(64);
            let text = format!(
                r#"{{"version":2,"plugins":{{"flint":{{"version":1,"binary":"flint-plugin","syntax_id":"flint","targets":{{"{target}":{{"url":"https://h/f","bytes":10,"sha256":"{sha}"}}}}}}}}}}"#
            );
            crate::engines::parse(&text, crate::engines::Layer::Published, &mut Vec::new())
                .expect("parses")
        }

        #[test]
        fn the_flint_entry_needs_a_build_for_this_machine() {
            let here = crate::engineplugin::current_target();
            assert_eq!(
                entry_for(&FLINT, "flint", &catalog_with(here), here).map(|e| e.name.clone()),
                Some("flint".to_string())
            );
            assert!(
                entry_for(&FLINT, "flint", &catalog_with("riscv64-unknown-none"), here).is_none()
            );
            // A syntax id outside the family selects nothing.
            assert!(entry_for(&FLINT, "gemma", &catalog_with(here), here).is_none());
        }

        #[test]
        fn the_ignored_line_names_the_variable_and_the_path() {
            assert_eq!(
                ignored_line(&FLINT, std::path::Path::new("/x/fp")),
                "plank: PLANK_FLINT_PLUGIN ignored: /x/fp is not a file; \
                 running Flint in-process"
            );
        }

        #[test]
        fn managed_plugins_are_enabled_only_by_exactly_one() {
            assert!(managed_plugins_enabled("1"));
            for v in ["", "0", "true", "yes", " 1"] {
                assert!(!managed_plugins_enabled(v), "{v:?}");
            }
        }
    }
}
