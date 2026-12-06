//! Byte-diff parity tests of the wire-facing text against committed fixtures.
//!
//! The model was trained on the C agent's exact bytes, so the wire-facing
//! text (tools prompt, DSML syntax, tool-result framing) must stay
//! byte-for-byte identical to what `ds4_agent.c` emitted. The C reference
//! (the `refs/ds4` submodule) was removed with the C engine; its bytes now
//! live only in the fixtures under `tests/fixtures/`, recorded from it and
//! checked against its source up to plank commit 323ea7d7 (FINDINGS.md, "The
//! C engine is gone"). They cannot be regenerated: a fixture that has to
//! change is edited by hand, deliberately, as a wire change.
//!
//! Nondeterministic spans (timestamps) are masked in fixtures with `«MASK»`;
//! [`assert_masked_eq`] compares everything around the masks byte-exactly.

use std::path::{Path, PathBuf};
use std::time::{Duration, UNIX_EPOCH};

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

/// Compares `actual` to the fixture. Byte-exact: any drift is a wire change.
fn assert_fixture_eq(name: &str, actual: &str) {
    let path = fixture_path(name);
    let expected =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("missing fixture {name} ({e})"));
    assert_identical(&expected, actual, name);
}

/// Like [`assert_fixture_eq`] but the fixture may contain `«MASK»` markers
/// that match any (possibly empty) span in `actual`.
fn assert_masked_fixture_eq(name: &str, actual: &str) {
    let path = fixture_path(name);
    let expected =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("missing fixture {name} ({e})"));
    assert_masked_eq(&expected, actual, name);
}

/// Asserts byte equality, reporting the first differing byte in context.
fn assert_identical(expected: &str, actual: &str, what: &str) {
    if expected == actual {
        return;
    }
    let pos = expected
        .bytes()
        .zip(actual.bytes())
        .position(|(a, b)| a != b)
        .unwrap_or(expected.len().min(actual.len()));
    let ctx = |s: &str| {
        let lo = pos.saturating_sub(40);
        let hi = (pos + 40).min(s.len());
        s.get(lo..hi).map_or_else(
            || format!("<non-utf8 boundary near byte {pos}>"),
            str::to_string,
        )
    };
    panic!(
        "{what}: first differing byte at offset {pos}\n  expected …{:?}…\n  actual   …{:?}…",
        ctx(expected),
        ctx(actual)
    );
}

/// Compares `actual` against `pattern`, where `«MASK»` in the pattern matches
/// any span of `actual`. Segments between masks must match byte-exactly and
/// in order; the pattern must consume `actual` completely.
fn assert_masked_eq(pattern: &str, actual: &str, what: &str) {
    const MASK: &str = "«MASK»";
    let segments: Vec<&str> = pattern.split(MASK).collect();
    let mut rest = actual;
    let last = segments.len() - 1;
    for (i, seg) in segments.iter().enumerate() {
        if i == 0 {
            let Some(r) = rest.strip_prefix(seg) else {
                panic!("{what}: output does not start with expected prefix {seg:?}");
            };
            rest = r;
        } else if i == last {
            assert!(
                rest.ends_with(seg) || (seg.is_empty()),
                "{what}: output does not end with expected suffix {seg:?} (tail was {rest:?})"
            );
            rest = "";
        } else {
            let Some(at) = rest.find(seg) else {
                panic!("{what}: expected segment {seg:?} not found after masks");
            };
            rest = &rest[at + seg.len()..];
        }
    }
}

// ---------------------------------------------------------------------------
// Fixtures recorded with the C engine's source still present: each was
// compared against `ds4_agent.c` or `ds4.c` by the removed source layer, which
// passed at plank commit 323ea7d7 with `refs/ds4` at 68ba9aa5.
// ---------------------------------------------------------------------------

#[test]
fn tools_prompt_matches_fixture() {
    assert_fixture_eq(
        "tools_prompt.txt",
        &plank::sysprompt::build_tools_prompt(&[], true),
    );
}

#[test]
fn dsml_syntax_reminder_matches_fixture() {
    assert_fixture_eq(
        "dsml_reminder.txt",
        plank::sysprompt::dsml_syntax_reminder(),
    );
}

#[test]
fn dsml41_tools_prompt_matches_fixture() {
    assert_fixture_eq(
        "tools_prompt_dsml41.txt",
        &plank::sysprompt::dsml41_tools_prompt(&plank::sysprompt::build_tools_prompt(&[], true)),
    );
}

#[test]
fn dsml41_syntax_reminder_matches_fixture() {
    assert_fixture_eq(
        "dsml41_reminder.txt",
        plank::sysprompt::dsml41_syntax_reminder(),
    );
}

#[test]
fn system_prompt_reminder_matches_fixture() {
    assert_fixture_eq(
        "system_prompt_reminder.txt",
        // Empty roster: an agent roster must never perturb the parity bytes.
        &plank::sysprompt::build_system_prompt_reminder(&[], true),
    );
}

#[test]
fn datetime_context_matches_fixture_modulo_timestamp() {
    // The timestamp is local-timezone dependent — that span is masked.
    let line =
        plank::sysprompt::datetime_context_line(UNIX_EPOCH + Duration::from_secs(1_700_000_000));
    assert_masked_fixture_eq("datetime_context.txt", &line);
}

/// Both edit variants of the tools prompt base (`agent_tools_prompt_intro`
/// up to the contracts block, the `edit_exact`/`edit_upto` text, then the
/// after-edit block with the vision schema spliced in).
#[test]
fn tools_prompt_base_matches_fixtures() {
    assert_fixture_eq(
        "tools_prompt_base_exact.txt",
        &plank::sysprompt::build_tools_prompt_base_with(true, false),
    );
    assert_fixture_eq(
        "tools_prompt_base_upto.txt",
        &plank::sysprompt::build_tools_prompt_base_with(true, true),
    );
}

/// `agent_hints_prompt`.
#[test]
fn hints_prompt_matches_fixture() {
    assert_fixture_eq("hints_prompt.txt", plank::hints::PROMPT);
}

/// `DS4_REASONING_EFFORT_MAX_PREFIX` and `DS4_THINK_MAX_MIN_CONTEXT` (ds4.c).
#[test]
fn think_max_prefix_and_floor_match_the_reference() {
    assert_fixture_eq("think_max_prefix.txt", plank::engine::THINK_MAX_PREFIX);
    assert_eq!(plank::engine::THINK_MAX_MIN_CONTEXT, 393_216);
}

/// The Qwen tools prompt (both edit variants) and syntax reminder.
#[test]
fn qwen_prompts_match_fixtures() {
    assert_fixture_eq("tools_prompt_qwen.txt", plank::sysprompt::TOOLS_PROMPT_QWEN);
    assert_fixture_eq(
        "tools_prompt_qwen_exact.txt",
        &plank::sysprompt::tools_prompt_qwen(false),
    );
    assert_fixture_eq(
        "qwen_reminder.txt",
        plank::sysprompt::qwen_syntax_reminder(),
    );
}

/// `"Tool result %d (%s):\n"` and the empty-block error, as the C printed
/// them.
#[test]
fn tool_result_framing_matches_reference() {
    use plank::dsml::ToolCall;
    use plank::tools::{ToolContext, dispatch_all};

    let mut ctx = ToolContext::new(std::env::temp_dir());
    // Unknown tool: exercises both the per-call header and the error text.
    let call = ToolCall {
        name: "nope".to_string(),
        args: Vec::new(),
    };
    let out = dispatch_all(&[call], &mut ctx);
    assert_fixture_eq("tool_result_unknown.txt", &out);

    // Empty block: the C emits a fixed error line.
    let out = dispatch_all(&[], &mut ctx);
    assert_identical(
        "Tool error: empty tool call block\n",
        &out,
        "empty tool call block",
    );
}

/// The compiled-in engine catalog must only name roles this build can
/// actually install.
///
/// `engines.json` is a data file, so nothing else compiles it: a role key
/// this build cannot resolve to an install path would otherwise only surface
/// as a failed install on a user's machine.
#[test]
fn the_engines_catalog_names_only_installable_roles() {
    use plank::engines::{COMPILED_IN, Catalog, Layer, ROLES};
    use plank::manifest::EngineId;

    let mut warnings = Vec::new();
    let catalog: Catalog = plank::engines::parse(COMPILED_IN, Layer::Published, &mut warnings)
        .expect("compiled-in engines catalog must parse");
    assert!(
        warnings.is_empty(),
        "compiled-in engines catalog produced warnings: {warnings:?}"
    );

    for (name, engine) in &catalog.engines {
        assert!(
            engine.files.contains_key("main"),
            "{name} has no main engine"
        );
        for role in engine.files.keys() {
            assert!(
                ROLES.contains(&role.as_str()),
                "{name}: {role} is not an installable role"
            );
            let id = EngineId::new(name).unwrap_or_else(|| panic!("{name} is not a valid id"));
            assert!(
                plank::manifest::local_path_for(id, role).is_some(),
                "{name}: {role} has nowhere to install"
            );
        }
    }
}

/// The frozen legacy manifests must still parse with plank's own parser.
///
/// `ds4.manifest` and `qwen.manifest` stay in the repo only so older plank
/// releases keep upgrading against them; new plank no longer installs from
/// them, so this checks parsing only, not installable kinds.
#[test]
fn the_frozen_manifests_still_parse() {
    for name in ["ds4.manifest", "qwen.manifest"] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(name);
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
        plank::manifest::parse(&text).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}
