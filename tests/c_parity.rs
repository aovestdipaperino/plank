//! Wire-text fixtures and engine-boundary checks.
//!
//! The tools prompt, DSML syntax and tool-result framing are pinned by
//! committed snapshots in `tests/fixtures/`, compared on every `cargo test`.
//! Regenerate with `PLANK_REGEN_FIXTURES=1 cargo test`, then review the diff
//! before committing. They are plank's own regression pins; the C source is
//! no longer the reference for this text.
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

/// Compares `actual` to the fixture, or rewrites the fixture when
/// `PLANK_REGEN_FIXTURES` is set. Byte-exact: any drift is a wire change.
fn assert_fixture_eq(name: &str, actual: &str) {
    let path = fixture_path(name);
    if std::env::var_os("PLANK_REGEN_FIXTURES").is_some() {
        std::fs::write(&path, actual).unwrap();
        return;
    }
    let expected = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!("missing fixture {name} ({e}); regenerate with PLANK_REGEN_FIXTURES=1")
    });
    assert_identical(&expected, actual, name);
}

/// Like [`assert_fixture_eq`] but the fixture may contain `«MASK»` markers
/// that match any (possibly empty) span in `actual`.
fn assert_masked_fixture_eq(name: &str, actual: &str, regen_value: &str) {
    let path = fixture_path(name);
    if std::env::var_os("PLANK_REGEN_FIXTURES").is_some() {
        std::fs::write(&path, regen_value).unwrap();
        return;
    }
    let expected = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!("missing fixture {name} ({e}); regenerate with PLANK_REGEN_FIXTURES=1")
    });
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
// Fixture layer: always runs, submodule or not.
// ---------------------------------------------------------------------------

#[test]
fn tools_prompt_matches_fixture() {
    assert_fixture_eq(
        "tools_prompt.txt",
        &plank::sysprompt::build_tools_prompt(&[]),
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
        &plank::sysprompt::dsml41_tools_prompt(&plank::sysprompt::build_tools_prompt(&[])),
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
        &plank::sysprompt::build_system_prompt_reminder(&[]),
    );
}

#[test]
fn datetime_context_matches_fixture_modulo_timestamp() {
    // The timestamp is local-timezone dependent — that span is masked.
    let line =
        plank::sysprompt::datetime_context_line(UNIX_EPOCH + Duration::from_secs(1_700_000_000));
    let regen = {
        // Rebuild the masked form from the live line: mask the span between
        // the fixed prefix and the fixed suffix.
        let prefix = "Current local date and time at session start: ";
        let suffix = ". Use this only when date or time matters.";
        assert!(
            line.starts_with(prefix) && line.ends_with(suffix),
            "unexpected shape: {line:?}"
        );
        format!("{prefix}«MASK»{suffix}")
    };
    assert_masked_fixture_eq("datetime_context.txt", &line, &regen);
}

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

// ---------------------------------------------------------------------------
// Engine-boundary layer: the Metal kernel table, engine options and FFI
// declarations against the C engine's headers when the submodule is checked
// out. Prompt and wire text are pinned by the fixtures above, not by the C.
// ---------------------------------------------------------------------------

fn c_file(name: &str) -> Option<String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("refs/ds4")
        .join(name);
    std::fs::read_to_string(path).ok()
}

/// plank's Metal kernel table must list exactly what the C engine requires.
///
/// `ds4_gpu_full_source` treats every entry in its `required_sources` array as
/// mandatory and aborts the whole startup ("metal backend unavailable") when
/// one cannot be found. plank has to name each file explicitly, because the
/// C's fallback search paths only resolve relative to the submodule root. So a
/// submodule bump that ships a new kernel silently produces a build that
/// cannot open any model — which is exactly what the Qwen3.8 bump did, adding
/// `qwen4.metal` and `qwen4_vision.metal`.
///
/// Order matters as documentation, not to the engine, so this compares the
/// pairs as sets and reports each side's surplus. The table lives in
/// `crates/local-inference-engine`, which compiles with or without the engine.
#[test]
fn metal_kernels_match_the_c_reference() {
    let Some(src) = c_file("ds4_metal.m") else {
        eprintln!("refs/ds4 submodule absent; skipping source-layer parity check");
        return;
    };
    let table = src
        .split_once("required_sources = @[")
        .expect("required_sources table")
        .1
        .split_once("];")
        .expect("end of required_sources table")
        .0;

    // Each row is `@[@"VAR", @"metal/file.metal"]`; take the quoted pairs.
    let mut from_c: Vec<(String, String)> = Vec::new();
    for row in table.split("@[").skip(1) {
        let mut quoted = row.split('"').skip(1).step_by(2);
        let (Some(var), Some(path)) = (quoted.next(), quoted.next()) else {
            continue;
        };
        let file = path.rsplit('/').next().unwrap_or(path);
        from_c.push((var.to_owned(), file.to_owned()));
    }
    assert!(
        from_c.len() > 20,
        "parsed only {} rows out of the C table; the parser drifted from the \
         source layout rather than the table shrinking",
        from_c.len()
    );

    let ours: Vec<(String, String)> = local_inference_engine::metal::KERNEL_SOURCES
        .iter()
        .map(|(v, f)| ((*v).to_owned(), (*f).to_owned()))
        .collect();

    let missing: Vec<_> = from_c.iter().filter(|e| !ours.contains(e)).collect();
    let extra: Vec<_> = ours.iter().filter(|e| !from_c.contains(e)).collect();
    assert!(
        missing.is_empty(),
        "the C requires kernels plank never points at, so startup aborts with \
         \"metal backend unavailable\": {missing:?}"
    );
    assert!(
        extra.is_empty(),
        "plank points at kernels the C no longer requires: {extra:?}"
    );
}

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

/// The field list of `ds4_engine_options`, read out of the C header itself.
///
/// `Ds4EngineOptions` is `#[repr(C)]` and positional: a field added to,
/// removed from, or reordered in the C shifts every field after it, and
/// *nothing about that fails to compile*. The engine simply reads its
/// configuration from the wrong bytes — which is how `refs/ds4` bd66c40
/// deleting `ple_path` left `--ssd-streaming` silently unread, one slot short,
/// and the V4.1 model unloadable.
///
/// The `offset_of!` assertions in `crates/local-inference-engine/src/ffi.rs` cannot catch that: they compare
/// plank to hardcoded constants, so they stay green while being wrong. This
/// one compares plank to the C, and it is the guard that matters on a bump.
///
/// What it catches: a field added, removed, renamed, or reordered in
/// `ds4_engine_options`. What it does *not*: a field whose **type** changed
/// with its name kept (`uint32_t` → `uint64_t`), a change inside a nested
/// struct (`ds4_distributed_options`, `ds4_tp_options`), or anything about the
/// `extern` function signatures. The `crates/local-inference-engine/src/ffi.rs` offset table covers the
/// widths of the fields it lists; the nested structs and the `extern` block are
/// still reviewed by hand on a submodule bump.
#[test]
fn engine_options_fields_match_the_c_header() {
    let Some(src) = c_file("ds4.h") else {
        eprintln!("refs/ds4 submodule absent; skipping source-layer parity check");
        return;
    };
    let from_c = c_struct_field_names(&src, "ds4_engine_options");
    assert!(
        from_c.len() > 30,
        "parsed only {} fields out of ds4_engine_options; the parser drifted \
         from the header layout rather than the struct shrinking: {from_c:?}",
        from_c.len()
    );
    let ours: Vec<String> = plank::ffi::DS4_ENGINE_OPTIONS_FIELDS
        .iter()
        .map(|&f| f.to_owned())
        .collect();
    assert_eq!(
        ours, from_c,
        "plank's Ds4EngineOptions no longer mirrors ds4_engine_options in \
         refs/ds4/ds4.h. Every field after the first difference is read by the \
         engine from the wrong offset, silently. Fix crates/local-inference-engine/src/ffi.rs (and the \
         offset table in its tests) to match the C, in this order."
    );
}

/// Field names, in declaration order, of the `typedef struct { … } name;` that
/// declares `name` in a C header.
///
/// Deliberately simple: it understands one-line `type name;` declarations with
/// `/* … */` comments, which is all `ds4.h` uses. A nested struct definition or
/// a function-pointer field would confuse it — hence the "parsed enough fields"
/// sanity check at the call site, so the parser drifting out of date fails
/// loudly instead of asserting against an empty list.
fn c_struct_field_names(src: &str, name: &str) -> Vec<String> {
    let body = src
        .split_once(&format!("}} {name};"))
        .unwrap_or_else(|| panic!("no `}} {name};` in the header"))
        .0
        .rsplit_once("typedef struct {")
        .unwrap_or_else(|| panic!("no `typedef struct {{` opening {name}"))
        .1;
    // Strip block comments, which may sit on their own line or trail a field.
    let mut stripped = String::with_capacity(body.len());
    let mut rest = body;
    while let Some((before, after)) = rest.split_once("/*") {
        stripped.push_str(before);
        stripped.push(' ');
        rest = after.split_once("*/").map_or("", |(_, tail)| tail);
    }
    stripped.push_str(rest);

    stripped
        .split(';')
        .filter_map(|decl| {
            let ident = decl.split_whitespace().last()?;
            // `*ptr` and `arr[32]` both reduce to the bare identifier.
            let ident = ident.trim_start_matches('*');
            let ident = ident.split('[').next()?;
            ident
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_')
                .then(|| ident.to_owned())
                .filter(|i| !i.is_empty())
        })
        .collect()
}

// ---------------------------------------------------------------------------
// FFI shape layer: plank's `extern "C"` declarations vs. the C headers.
// ---------------------------------------------------------------------------

/// Holds every function plank declares in `crates/local-inference-engine/src/ffi.rs` equal — in arity and in
/// coarse parameter *shape* — to its prototype in the C headers.
///
/// This is the sibling of [`engine_options_fields_match_the_c_header`], one
/// layer over: a struct field that moves is silent corruption, and so is a
/// bound function that gains or loses a parameter. Both went unnoticed once
/// (`ple_path`), because nothing compared plank to the C at all.
///
/// **What it catches**: a bound function whose C prototype changed arity; a
/// parameter that turned from a pointer into a scalar or vice versa; a scalar
/// whose C spelling changed to a differently-mapped one (`int` → `size_t`);
/// a return that changed shape; and a function plank declares that no longer
/// exists in the headers at all.
///
/// **What it does NOT catch**:
/// - a type change invisible to the shape mapping: any pointer for any other
///   pointer (`ds4_engine *` → `ds4_session *`, `const char *` → `char *`),
///   since pointee types are deliberately not compared;
/// - a scalar swap between C spellings that map to the same Rust type;
/// - struct *contents* behind a pointer parameter (that is what the
///   `ds4_engine_options` field test covers, and only for that one struct);
/// - anything about `src/mempressure.rs`, whose `extern` block binds macOS
///   system libraries rather than the ds4 C;
/// - a C function plank does not bind (deliberately out of scope).
///
/// Skips when the `refs/ds4` submodule is absent, like every other
/// source-layer check here.
#[test]
fn ffi_declarations_match_the_c_headers() {
    const HEADERS: &[&str] = &["ds4.h", "ds4_web.h", "ds4_ssd.h"];
    let mut headers = String::new();
    let mut found_any = false;
    for name in HEADERS {
        if let Some(src) = c_file(name) {
            found_any = true;
            headers.push_str(&strip_c_comments(&src));
            headers.push('\n');
        }
    }
    if !found_any {
        eprintln!("refs/ds4 submodule absent; skipping source-layer parity check");
        return;
    }

    let rust = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("crates/local-inference-engine/src/ffi.rs"),
    )
    .expect("crates/local-inference-engine/src/ffi.rs");
    let ours = rust_extern_fns(&rust);
    assert!(
        ours.len() > 30,
        "parsed only {} extern fns out of crates/local-inference-engine/src/ffi.rs; the parser drifted rather \
         than the binding shrinking: {:?}",
        ours.len(),
        ours.iter().map(|f| &f.name).collect::<Vec<_>>()
    );

    let mut problems: Vec<String> = Vec::new();
    for ours in &ours {
        let Some(theirs) = c_prototype(&headers, &ours.name) else {
            problems.push(format!(
                "{}: plank declares it, but no prototype exists in {HEADERS:?}. \
                 Either it was removed from the C (drop the binding) or it moved \
                 to a header this test does not read (add it to HEADERS).",
                ours.name
            ));
            continue;
        };
        assert_eq!(ours.name, theirs.name);
        if ours.params != theirs.params {
            problems.push(format!(
                "{}: parameters differ.\n     plank: {:?}\n     C    : {:?}\n     \
                 (shapes, not spellings: `ptr` is any pointer or callback)",
                ours.name, ours.params, theirs.params
            ));
        }
        if ours.ret != theirs.ret {
            problems.push(format!(
                "{}: return differs — plank {:?}, C {:?}",
                ours.name, ours.ret, theirs.ret
            ));
        }
    }
    assert!(
        problems.is_empty(),
        "plank's `extern \"C\"` declarations in crates/local-inference-engine/src/ffi.rs no longer match the \
         refs/ds4 headers. Every call through a mismatched declaration is \
         undefined behaviour — arguments land in the wrong registers and no \
         other test can see it. Fix crates/local-inference-engine/src/ffi.rs to match the C:\n  - {}",
        problems.join("\n  - ")
    );
}

/// A function signature reduced to comparable shapes.
#[derive(Debug)]
struct FnShape {
    name: String,
    params: Vec<String>,
    ret: String,
}

/// Removes `/* … */` and `// …` comments, so a prototype-looking mention
/// inside prose is never mistaken for a declaration.
fn strip_c_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    loop {
        let block = rest.find("/*");
        let line = rest.find("//");
        let line_first = match (block, line) {
            (_, None) => false,
            (None, Some(_)) => true,
            (Some(b), Some(l)) => l < b,
        };
        if line_first {
            let l = line.unwrap();
            out.push_str(&rest[..l]);
            rest = rest[l..].split_once('\n').map_or("", |(_, t)| t);
            out.push('\n');
        } else if let Some(b) = block {
            out.push_str(&rest[..b]);
            out.push(' ');
            rest = rest[b + 2..].split_once("*/").map_or("", |(_, t)| t);
        } else {
            out.push_str(rest);
            return out;
        }
    }
}

/// Every `pub fn …;` inside the `unsafe extern "C" { … }` blocks of `src`.
fn rust_extern_fns(src: &str) -> Vec<FnShape> {
    let mut out = Vec::new();
    let mut rest = src;
    while let Some((_, after)) = rest.split_once("unsafe extern \"C\" {\n") {
        // The block ends at the first line-start `}`.
        let (body, tail) = after.split_once("\n}\n").unwrap_or((after, ""));
        rest = tail;
        // Drop doc comments and attributes; keep declaration lines.
        let body: String = body
            .lines()
            .filter(|l| !l.trim_start().starts_with("//") && !l.trim_start().starts_with('#'))
            .collect::<Vec<_>>()
            .join("\n");
        let mut scan = body.as_str();
        while let Some(at) = scan.find("pub fn ") {
            let decl = &scan[at + "pub fn ".len()..];
            let (name, after_name) = decl.split_once('(').expect("extern fn without `(`");
            let (params, after_params) = split_balanced(after_name, '(', ')');
            let return_ty = after_params
                .split_once(';')
                .map_or("", |(r, _)| r)
                .trim()
                .trim_start_matches("->")
                .trim()
                .to_string();
            out.push(FnShape {
                name: name.trim().to_string(),
                params: split_top_level(&params)
                    .iter()
                    .map(|p| rust_shape(rust_param_type(p)))
                    .collect(),
                ret: if return_ty.is_empty() {
                    "void".to_string()
                } else {
                    rust_shape(&return_ty)
                },
            });
            scan = after_params;
        }
    }
    out
}

/// The prototype of `name` in the (comment-stripped) header text, if one is
/// declared there.
fn c_prototype(headers: &str, name: &str) -> Option<FnShape> {
    let mut from = 0usize;
    while let Some(rel) = headers[from..].find(name) {
        let at = from + rel;
        from = at + name.len();
        let before_ok = headers[..at]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_ascii_alphanumeric() && c != '_');
        let after = headers[at + name.len()..].trim_start();
        if !before_ok || !after.starts_with('(') {
            continue;
        }
        let (params, tail) = split_balanced(&after[1..], '(', ')');
        // A declaration, not a call inside a body we happened to read.
        if !tail.trim_start().starts_with(';') {
            continue;
        }
        // The return type is whatever precedes the name on its own line.
        let line_start = headers[..at].rfind('\n').map_or(0, |i| i + 1);
        let ret = headers[line_start..at].trim();
        return Some(FnShape {
            name: name.to_string(),
            params: c_params(&params),
            ret: c_shape(ret),
        });
    }
    None
}

/// Splits `params` into per-parameter shapes; `(void)` means none.
fn c_params(params: &str) -> Vec<String> {
    if params.trim() == "void" || params.trim().is_empty() {
        return Vec::new();
    }
    split_top_level(params)
        .iter()
        .map(|p| {
            // Drop the parameter name: the last identifier, when the
            // declaration has one to spare.
            let p = p.trim();
            let shape = c_shape(p);
            if shape == "ptr" {
                return shape;
            }
            let words: Vec<&str> = p.split_whitespace().collect();
            let ty = if words.len() > 1 {
                words[..words.len() - 1].join(" ")
            } else {
                words.join(" ")
            };
            c_shape(&ty)
        })
        .collect()
}

/// Reduces a C type to `ptr`, `void`, or a normalized scalar spelling.
fn c_shape(ty: &str) -> String {
    let ty = ty.replace("const", " ").replace("struct", " ");
    let ty = ty.trim();
    if ty.contains('*') || ty.contains('[') || ty.ends_with("_fn") {
        return "ptr".to_string();
    }
    let words: Vec<&str> = ty.split_whitespace().collect();
    match words.as_slice() {
        [] | ["void"] => "void".to_string(),
        _ => words.join(" "),
    }
}

/// Reduces a Rust FFI type to the same vocabulary [`c_shape`] produces.
fn rust_shape(ty: &str) -> String {
    let ty = ty.trim();
    if ty.starts_with('*') || ty.starts_with("Option<") || ty.contains("extern \"C\" fn") {
        return "ptr".to_string();
    }
    match ty {
        "c_int" => "int",
        "c_uint" => "unsigned int",
        "c_char" => "char",
        "c_void" | "()" => "void",
        "usize" => "size_t",
        "f32" => "float",
        "f64" => "double",
        "u8" => "uint8_t",
        "u32" => "uint32_t",
        "u64" => "uint64_t",
        "i32" => "int32_t",
        "bool" => "bool",
        "Ds4ThinkMode" => "ds4_think_mode",
        "Ds4Backend" => "ds4_backend",
        other => other,
    }
    .to_string()
}

/// The type half of a Rust `name: Type` parameter (`:` at nesting depth 0).
fn rust_param_type(param: &str) -> &str {
    let mut depth = 0i32;
    let mut prev = ' ';
    for (i, c) in param.char_indices() {
        match c {
            '<' | '(' | '[' => depth += 1,
            // `->` inside a callback type is not a closing angle bracket.
            '>' if prev == '-' => {}
            '>' | ')' | ']' => depth -= 1,
            ':' if depth == 0 => return param[i + 1..].trim(),
            _ => {}
        }
        prev = c;
    }
    param.trim()
}

/// Splits on commas that sit at nesting depth 0, dropping empty trailers.
fn split_top_level(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    let mut prev = ' ';
    for (i, c) in s.char_indices() {
        match c {
            '<' | '(' | '[' => depth += 1,
            // `->` inside a callback type is not a closing angle bracket.
            '>' if prev == '-' => {}
            '>' | ')' | ']' => depth -= 1,
            ',' if depth == 0 => {
                out.push(s[start..i].trim().to_string());
                start = i + c.len_utf8();
            }
            _ => {}
        }
        prev = c;
    }
    out.push(s[start..].trim().to_string());
    out.retain(|p| !p.is_empty());
    out
}

/// Consumes `s` up to the `close` that balances an already-opened `open`,
/// returning (inside, rest-after-close).
fn split_balanced(s: &str, open: char, close: char) -> (String, &str) {
    let mut depth = 1i32;
    for (i, c) in s.char_indices() {
        if c == open {
            depth += 1;
        } else if c == close {
            depth -= 1;
            if depth == 0 {
                return (s[..i].to_string(), &s[i + c.len_utf8()..]);
            }
        }
    }
    (s.to_string(), "")
}
