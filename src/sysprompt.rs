// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! System prompt rendering: tool prompt text, reminders, datetime context.
//!
//! Port of the prompt-construction half of the "System Prompt Rendering And
//! Worker Output Queues" section of `ds4_agent.c` (roughly lines 703-1065).
//! The long tool-protocol strings are model-facing and replicated verbatim
//! from the C reference.

use std::time::{SystemTime, UNIX_EPOCH};

pub use trace_stream::syntax::ToolSyntax;

/// The tools-prompt line forbidding tool calls inside thinking, verbatim from
/// the C (`ds4_agent.c:718`) and a substring of [`TOOLS_PROMPT_INTRO`].
///
/// Removed from the built prompt when `engine.thinkingToolCalls` is on, so the
/// prompt matches the behavior. The C constants themselves are never edited —
/// `tests/wire_parity.rs` pins them with fixtures recorded from the C.
pub use trace_stream::viz::IN_THINK_PROHIBITION;

/// Introductory section of the tools prompt (verbatim from C).
const TOOLS_PROMPT_INTRO: &str = "You are a coding agent running in a local workspace. Use tools for local file and system work. \
Avoid printing large file contents or large code blocks as answers; create or edit files with tools, \
then summarize results briefly.\n\n\
## Tools\n\n\
You have access to native DSML tools. Invoke tools by writing exactly this shape:\n\n\
<｜DSML｜tool_calls>\n\
<｜DSML｜invoke name=\"$TOOL_NAME\">\n\
<｜DSML｜parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜parameter>\n\
</｜DSML｜invoke>\n\
</｜DSML｜tool_calls>\n\n\
Tool calls are not allowed inside <think></think>; finish thinking before emitting DSML.\n\n\
String parameters use raw text and string=\"true\". Numbers and booleans use JSON text and string=\"false\".\n\n\
Inside string values only, escape a literal closing parameter tag as &lt;/｜DSML｜parameter>. \
To write that escaped spelling literally, use &amp;lt;/｜DSML｜parameter>. Other HTML entities are unchanged.\n\n\
Read defaults to a context-sized bounded chunk, not the whole file. \
For first looks at large files, prefer read with explicit max_lines around 80-160; \
if read says more lines are available, call more with count=<lines> to read the next chunk. \
Use more for exact continuation; a byte-limited chunk can end within a line. \
If the user explicitly asks you to read a complete file into context, call read with whole=true. \
A whole-file read may fail if the result would not fit the current context; then explain that and use chunks.\n\n";

/// Tools prompt for the Qwen3.8-Flash-Next dialect (`ds4_agent.c`,
/// `agent_build_qwen_tools_prompt` with `edit_upto`).
/// [`tools_prompt_qwen`] swaps in the exact-edit rule when [`edit_upto`] is off.
///
/// Qwen3.8 does not speak DSML. It is taught its own `<tool_call>` syntax and
/// is handed JSON function schemas inside `<tools>`, which is why this is a
/// separate prompt rather than a variation on [`TOOLS_PROMPT`]. Assembled from
/// the C by decoding its string literals rather than retyping them, since
/// every byte here is model-facing.
///
/// Two deliberate omissions from the C, both because the text would be false
/// of plank rather than merely different:
///
/// - `AGENT_TOOL_CONTRACTS` is left out whole, exactly as the DSML prompt
///   leaves it out. It asserts "Read output is limited to 128 KiB", which is
///   the C's `AGENT_TOOL_MAX_BYTES` buffer limit and not plank's behaviour —
///   plank bounds a read by context, as the rules below still say — and that
///   write and edit "reject hard-linked files", which plank never checks.
///   Its other claims do hold (bash `timeout_sec` 3600, `refresh_sec` 60,
///   search `max_results` 50 in 1-500, `context` 0 in 0-5), so the block is a
///   candidate for adoption sentence by sentence once those two are settled.
/// - The vision schema, because a Qwen run is text-only here (see
///   `Ds4Model::open`).
pub const TOOLS_PROMPT_QWEN: &str = r#"You are a coding agent running in a local workspace. Use tools for local file and system work. Avoid printing large file contents or large code blocks as answers; create or edit files with tools, then summarize results briefly.

# Tools

You have access to the following functions:

<tools>
{"type": "function", "function": {"name":"google_search","description":"Search web pages.","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}}
{"type": "function", "function": {"name":"visit_page","description":"Read a URL in browser.","parameters":{"type":"object","properties":{"url":{"type":"string"}},"required":["url"]}}}
{"type": "function", "function": {"name":"bash","description":"Run a shell command.","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout_sec":{"type":"integer"},"refresh_sec":{"type":"integer"}},"required":["command"]}}}
{"type": "function", "function": {"name":"bash_status","description":"Check a bash job.","parameters":{"type":"object","properties":{"job":{"type":"integer"},"pid":{"type":"integer"},"refresh_sec":{"type":"integer"}},"required":["job"]}}}
{"type": "function", "function": {"name":"bash_stop","description":"Stop a bash job.","parameters":{"type":"object","properties":{"job":{"type":"integer"},"pid":{"type":"integer"},"refresh_sec":{"type":"integer"}},"required":["job"]}}}
{"type": "function", "function": {"name":"read","description":"Read a text file/range.","parameters":{"type":"object","properties":{"path":{"type":"string"},"start_line":{"type":"integer"},"max_lines":{"type":"integer"},"whole":{"type":"boolean"},"raw":{"type":"boolean"}},"required":["path"]}}}
{"type": "function", "function": {"name":"more","description":"Continue previous read-like output.","parameters":{"type":"object","properties":{"count":{"type":"integer"}}}}}
{"type": "function", "function": {"name":"write","description":"Create or overwrite a file.","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}}
{"type": "function", "function": {"name":"edit","description":"Replace one exact old text match.","parameters":{"type":"object","properties":{"path":{"type":"string"},"old":{"type":"string"},"new":{"type":"string"}},"required":["path","old","new"]}}}
{"type": "function", "function": {"name":"search","description":"Search files.","parameters":{"type":"object","properties":{"query":{"type":"string"},"path":{"type":"string"},"mode":{"type":"string","enum":["literal","regex"]},"glob":{"type":"string"},"context":{"type":"integer"},"max_results":{"type":"integer"},"case_sensitive":{"type":"boolean"}},"required":["query"]}}}
{"type": "function", "function": {"name":"list","description":"List one directory.","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}
</tools>

Inside string values only, escape a literal </parameter> as &lt;/parameter>. To write that escaped spelling literally, use &amp;lt;/parameter>. Other HTML entities are unchanged.

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>

Tool calls are not allowed inside <think></think>; finish thinking before emitting <tool_call>.

# Rules

- read path alone returns a context-sized bounded chunk, not the whole file; for first looks at large files, prefer max_lines around 80-160.
- If read says more lines are available, call more with count=<lines> to read the next chunk.
- Use whole=true only when the user explicitly asks for the complete file contents or when bounded chunks are insufficient for the task; add raw=true only when line numbers would corrupt the payload.
- When editing files, state the target filename before the edit; for the edit tool, put path first.
- Use edit with exact old text and replacement new text; old may contain one [upto] marker between unique anchors.
- For long bash jobs, pass refresh_sec and then poll with bash_status or stop with bash_stop.
- Preserve the current system configuration unless the user explicitly asks otherwise.
"#;

/// Returns the short Qwen tool-call syntax reminder (verbatim from C).
///
/// The counterpart of [`dsml_syntax_reminder`]: re-shown after a malformed
/// call so the model has the shape in front of it.
#[must_use]
pub fn qwen_syntax_reminder() -> &'static str {
    "Tool-call syntax reminder:\n\
<tool_call>\n<function=$TOOL_NAME>\n<parameter=$PARAMETER_NAME>\n\
$PARAMETER_VALUE\n</parameter>\n</function>\n</tool_call>\n"
}

/// The short Gemma tool-call syntax reminder.
#[must_use]
pub fn gemma_syntax_reminder() -> &'static str {
    concat!(
        "Tool-call syntax reminder:\n",
        "<|tool_call>call:$TOOL_NAME{$KEY:<|\"|>$STRING_VALUE<|\"|>,$KEY2:$NUMBER_OR_BOOL}<tool_call|>\n",
        "Every string value goes between <|\"|> and <|\"|>, with nothing escaped inside.\n",
    )
}

/// The short Flint tool-call syntax reminder.
#[must_use]
pub fn flint_syntax_reminder() -> &'static str {
    concat!(
        "Tool-call syntax reminder:\n",
        "<tool_call>$TOOL_NAME<arg_key>$KEY</arg_key><arg_value>$VALUE</arg_value></tool_call>\n",
        "One <arg_key>/<arg_value> pair per argument; values are written raw, ",
        "JSON for numbers, booleans, arrays and objects.\n",
    )
}

/// The short Inkling tool-call reminder.
#[must_use]
pub fn inkling_syntax_reminder() -> &'static str {
    concat!(
        "Call a tool with your tool-call message: the tool's name, then one JSON object ",
        "holding its arguments by name. Strings are JSON strings; numbers and booleans are not quoted.\n",
    )
}

/// [`IN_THINK_PROHIBITION`] for Gemma, whose thinking block closes with `<channel|>`.
pub const GEMMA_IN_THINK_PROHIBITION: &str =
    "Tool calls are only run outside the thinking block: close it with <channel|> first.";

/// Editing-instructions section of the tools prompt, `[upto]` variant
/// (verbatim from C, `agent_tools_prompt_edit_upto`).
///
/// Taught only when [`edit_upto`] holds; otherwise the prompt carries
/// [`TOOLS_PROMPT_EDIT_EXACT`], as the C does without `--edit-upto`.
const TOOLS_PROMPT_EDIT_LINE: &str = "## Editing files\n\n\
When editing files, state the target filename before the edit; for the edit tool, put path first.\n\
Use write for new files or deliberate whole-file replacement. Use edit with path, old, and new for changes. \
The old text must match exactly once in the current file; otherwise edit fails for safety.\n\
For large replacements, prefer anchored old text: write the first lines, then [upto], then the final lines. \
The tool replaces everything from the head through the tail. If the head or tail is ambiguous, the edit fails.\n\
After [upto], always write unique final lines before closing old; never close old immediately after [upto].\n\
Do not use a generic tail anchor like:\n\
- BigNum bignum_add(BigNum *a, BigNum *b) {\n\
- [upto]\n\
- }\n\
because the closing brace may match many functions. Instead include final lines that are unique near that function, \
for example its last calculation and return line before the brace.\n\
Example anchored edit:\n\
<｜DSML｜tool_calls>\n\
<｜DSML｜invoke name=\"edit\">\n\
<｜DSML｜parameter name=\"path\" string=\"true\">/tmp/example.c</｜DSML｜parameter>\n\
<｜DSML｜parameter name=\"old\" string=\"true\">static int parse(void) {\n    int ok = 0;\n\
[upto]\n    return ok;\n\
}</｜DSML｜parameter>\n\
<｜DSML｜parameter name=\"new\" string=\"true\">static int parse(void) {\n    return parse_impl();\n\
}</｜DSML｜parameter>\n\
</｜DSML｜invoke>\n\
</｜DSML｜tool_calls>\n\
To insert text, use edit with old set to an exact unique anchor and new set to that anchor plus the added text.\n\
Use read raw=true only when you need plain file text without line numbers.\n\n";

/// Editing-instructions section of the tools prompt, exact old/new variant
/// (verbatim from C, `agent_tools_prompt_edit_exact`): the C's default since
/// `--edit-upto` became opt-in.
const TOOLS_PROMPT_EDIT_EXACT: &str = "## Editing files\n\n\
When editing files, state the target filename before the edit; for the edit tool, put path first.\n\
Use edit with path, old, and new for changes. The old text must match exactly once in the current file; \
otherwise edit fails for safety. Read enough of the file to provide the exact old text being replaced.\n\
To insert text, use edit with old set to an exact unique anchor and new set to that anchor plus the added text.\n\
Use read raw=true only when you need plain file text without line numbers.\n\n";

/// Whether the tools prompt for `syntax` teaches `[upto]` anchored edits, and
/// so whether the edit tool accepts them.
///
/// `tools.editUpto` decides when set. Unset, it follows the C, which made
/// `[upto]` opt-in (`--edit-upto`, upstream `b030961`) because the V4 Flash
/// checkpoint struggles with anchored edits: off for the DSML and Qwen
/// dialects. Gemma's, Flint's and Inkling's prompts are plank's own and keep the anchor.
#[must_use]
pub fn edit_upto(syntax: ToolSyntax) -> bool {
    crate::settings::active()
        .tools
        .edit_upto
        .unwrap_or(matches!(
            syntax,
            ToolSyntax::Gemma | ToolSyntax::Flint | ToolSyntax::Inkling
        ))
}

/// The editing section for the chosen variant.
fn tools_prompt_edit(upto: bool) -> &'static str {
    if upto {
        TOOLS_PROMPT_EDIT_LINE
    } else {
        TOOLS_PROMPT_EDIT_EXACT
    }
}

/// Trailing section of the tools prompt: web tools, schemas, rules.
///
/// Byte-identical to the C `agent_tools_prompt_after_edit`. Kept as a
/// resource file because a `\`-continued Rust string literal strips the
/// next line's leading whitespace, silently deleting the indentation the
/// JSON schemas carry (see FINDINGS.md); `tests/wire_parity.rs` enforces the
/// byte identity.
const TOOLS_PROMPT_AFTER_EDIT: &str = include_str!("resources/tools_prompt_after_edit.txt");

/// Token-estimate distance after which the system prompt reminder is re-injected.
pub const SYSTEM_PROMPT_REMINDER_TOKENS: i32 = 50_000;

/// Selects which system prompt a backend receives (design §4.4).
///
/// The `Ds4` prompt is the byte-parity DS4 prompt (DSML-in-prose tool
/// instructions the local model was trained on); it must never be sent to a
/// third-party provider. The `Provider` prompt is plank's own text — the same
/// behavioral guidance minus the DSML syntax instructions, since native tool
/// definitions replace them. The `Provider` variant is deliberately *not* under
/// `tests/wire_parity.rs`: it is free to evolve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SystemPrompt {
    /// The byte-parity DS4 prompt (local / remote-ds4 engines).
    Ds4,
    /// The provider-facing prompt (OpenAI-compatible / Anthropic engines).
    Provider,
}

/// The provider-facing system prompt (design §4.4).
///
/// Same behavioral guidance as the DS4 prompt's prose — role, editing norms,
/// web-tool norms, the workspace rules — but **without** the DSML tool-call
/// syntax section (native provider tool definitions replace it) and without the
/// verbatim DSML JSON-schema dump. Non-empty `-sys` user text is appended.
#[must_use]
pub fn provider_system_prompt(user_system: &str) -> String {
    if crate::profile::barebone() {
        let mut out = String::from(crate::profile::BAREBONE_PROMPT);
        if !user_system.is_empty() {
            out.push_str("\n\n");
            out.push_str(user_system);
        }
        return out;
    }
    let mut out = String::from(
        "You are Plank, a coding agent running in a local workspace. Use the provided tools for local \
file and system work. Avoid printing large file contents or large code blocks as answers; create \
or edit files with tools, then summarize results briefly.\n\n\
## Reading files\n\n\
read defaults to a bounded chunk: a path alone returns the first 500 lines, not the whole file. \
If read reports more lines are available, call more with count=<lines> for the next chunk. Pass \
whole=true only when explicitly asked to read a complete file into context.\n\n\
## Editing files\n\n\
Use write for new files or deliberate whole-file replacement. Use edit with path, old and new for \
changes; old must match exactly once. For large replacements prefer anchored old text: the first \
lines, then [upto], then unique final lines — never close old immediately after [upto].\n\n\
## Web\n\n\
Use google_search to find web pages and visit_page to read a known URL. The first web call may \
ask permission to start a browser.\n\n\
## Rules\n\n\
- Prefer read/search to get anchors, then anchored edit to avoid retyping large text.\n\
- Write code that is reliable; keep a clear mental model of complex parts.\n\
- Preserve the current system configuration integrity unless explicitly asked otherwise.\n\n\
## Working style\n\n\
- Batch independent tool calls in one message whenever they do not depend on each other's \
results: every round trip is paid for separately.\n\
- Explore briefly, then act. Once you have found and read the code to change, stop exploring \
and edit; never re-read a file you have already seen.\n\
- Decide, do not deliberate. When two designs are both plausible, pick the smaller one that \
covers every call site, say so in one line, and proceed.\n\
- Keep reasoning short and forward-moving; if you are restating an earlier thought, stop and \
emit the tool calls you already planned.\n\
- Narrate progress outside your thinking: before every batch of tool calls, write one or two \
plain sentences for the user saying what the last results told you and what you are about to \
do. Your thinking is hidden from the user by default, so this is the only status they see.\n\
- Edit from search output: search with context, then edit directly from the lines shown \
instead of re-reading them.\n\
- Stay in scope: change the code asked about and its tests; leave docs, changelogs, READMEs and \
examples alone unless asked.\n\
- Review changes per file (git diff -- <path>) or with git diff --stat; a whole-repository diff \
is truncated.\n\
- Delegate isolatable work to a sub-agent: when part of a task has a result you need but steps \
you do not (locate where X is handled, run a test suite and summarize the failures, audit a \
module for Y), call the agent tool with a fully specified task and continue from its report; \
for several independent parts use fanout. Your context then holds conclusions, not file dumps.\n",
    );
    out.push_str("\n## Shell\n\n");
    out.push_str(&shell_rules());
    out.push_str("\n## Git\n\n");
    out.push_str(GIT_RULES);
    if crate::settings::active().git.sign_commits {
        out.push('\n');
        out.push_str(COMMIT_SIGNATURE_INSTRUCTION);
    }
    if !user_system.is_empty() {
        out.push('\n');
        out.push_str(user_system);
    }
    out
}

/// Names of every tool advertised this session, native and MCP.
///
/// Feeds the renderer's pseudo-tool detector, which needs to know which bare
/// `<name>` tags are the model reaching for a real tool.
#[must_use]
pub fn tool_names(mcp: &[crate::tools::mcp::McpServer]) -> Vec<String> {
    provider_tool_registry(mcp)
        .into_iter()
        .map(|spec| spec.name)
        .collect()
}

/// Builds the machine-readable tool registry for a provider engine (§4.3).
///
/// The static tool schemas already live as JSON in the DS4 tools prompt
/// resource (the `### Available Tool Schemas` section, `OpenAI` function shape);
/// this parses them into structured [`crate::engine::ToolSpec`]s — single
/// source of truth — and appends any loaded MCP tools.
#[must_use]
pub fn provider_tool_registry(
    mcp_servers: &[crate::tools::mcp::McpServer],
) -> Vec<crate::engine::ToolSpec> {
    if crate::profile::barebone() {
        return parse_builtin_tool_schemas()
            .into_iter()
            .filter(|s| crate::profile::BAREBONE_TOOLS.contains(&s.name.as_str()))
            .collect();
    }
    let mut specs = parse_builtin_tool_schemas();
    // Native plank tools beyond the C table are appended to the text prompt by
    // `append_native_extra_schemas`; mirror them here so provider engines see
    // the same table.
    specs.push(crate::engine::ToolSpec {
        name: "glob".to_string(),
        description: "Find files by name pattern across a directory tree. Use this instead of shelling out to find or ls. '**' crosses directory boundaries, '*' matches within one path component. Results are paths relative to the search root, sorted, capped at 100.".to_string(),
        parameters: serde_json::json!({
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "glob pattern, e.g. '*.rs', '**/*test*', 'src/**/mod.rs'"},
                "path": {"type": "string", "description": "directory to search from; defaults to the working directory"}
            },
            "required": ["pattern"]
        }),
    });
    specs.push(crate::engine::ToolSpec {
        name: "skill".to_string(),
        description: "Invoke an installed skill (a packaged procedure) by name; its instructions are returned for you to follow. Call with no name to list the installed skills first.".to_string(),
        parameters: serde_json::json!({
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "skill name; omit to enumerate installed skills"},
                "args": {"type": "string", "description": "arguments passed to the skill"}
            }
        }),
    });
    specs.push(crate::engine::ToolSpec {
        name: "task".to_string(),
        description: "Track a plan that survives context compaction. op='add' appends a pending task (needs 'subject') and returns its id; op='update' changes a task's status/subject (needs 'id'); op='list' returns every task. Statuses: pending, in_progress, completed. The current list is shown to you each turn, so use 'list' only to recover it.".to_string(),
        parameters: serde_json::json!({
            "type": "object",
            "properties": {
                "op": {"type": "string", "description": "add, update, or list"},
                "id": {"type": "string", "description": "task id (for update)"},
                "subject": {"type": "string", "description": "task description (for add; optional rename on update)"},
                "status": {"type": "string", "description": "pending, in_progress, or completed (for update)"},
                "active_form": {"type": "string", "description": "present-tense form shown while the task is in progress, e.g. 'Refactoring the parser'"}
            },
            "required": ["op"]
        }),
    });
    specs.push(crate::engine::ToolSpec {
        name: "ask".to_string(),
        description: "Ask the user a multiple-choice question and block until they answer. Use this instead of guessing when a turn is genuinely ambiguous. 'question' is the full question, 'header' a short (~12 char) label, 'options' a JSON array of 2 to 7 {\"label\",\"description\"} choices. Set 'multi' to true to allow several selections. The panel also offers a built-in 'Chat about this' row; if the user picks it, no option applies and you must stop and wait for what they say. Returns the selected label(s). In non-interactive mode it returns immediately telling you no user is available.".to_string(),
        parameters: serde_json::json!({
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "the full question, phrased as a question"},
                "header": {"type": "string", "description": "short UI label, ~12 characters"},
                "options": {"type": "string", "description": "JSON array of 2 to 7 {\"label\",\"description\"} objects"},
                "multi": {"type": "string", "description": "true to allow selecting more than one option (default false)"}
            },
            "required": ["question", "header", "options"]
        }),
    });
    push_agent_and_plan_specs(&mut specs);
    for server in mcp_servers {
        // No `alive` filter, deliberately: a non-alive server is either an
        // offline shadow — whose tools must stay advertised so this registry
        // and the text prompt agree, letting dispatch answer with the "not
        // running" message instead of the provider rejecting an unknown tool —
        // or a mid-session death, where dispatch reports the failure.
        for tool in &server.tools {
            // Only primary tools get a full schema, exactly as on the text path
            // (`append_tool_schemas`). A server like tokensave advertises 82
            // tools whose schemas are 63 KB of JSON — resent on every request,
            // where they inflate prefill and slow every subsequent decode by
            // enlarging the KV context. The rest stay reachable through the
            // directory below.
            if !tool.primary {
                continue;
            }
            let parameters = serde_json::from_str::<serde_json::Value>(&tool.schema_json)
                .unwrap_or_else(|_| serde_json::json!({ "type": "object", "properties": {} }));
            specs.push(crate::engine::ToolSpec {
                // Namespaced, exactly as the text path spells it
                // (`append_one_schema`). Dispatch routes MCP calls on the
                // `mcp__` prefix, so a bare name reaches the unknown-tool
                // fallthrough and the model is told the tool does not exist —
                // while the directory advertises the qualified spelling, which
                // is a contradiction it cannot act on.
                name: format!("mcp__{}__{}", server.name, tool.name),
                description: tool.description.clone(),
                parameters,
            });
        }
    }
    push_mcp_directory_specs(&mut specs, mcp_servers);
    // Resource tools, advertised only when a server actually publishes
    // resources — mirroring `append_resource_tool_schemas` for the text path.
    if mcp_servers.iter().any(|s| !s.resources().is_empty()) {
        specs.push(crate::engine::ToolSpec {
            name: "mcp_list_resources".to_string(),
            description: "List resources published by connected MCP servers, as {server}:{uri}. Optional 'server' filters to one server.".to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"server": {"type": "string"}}
            }),
        });
        specs.push(crate::engine::ToolSpec {
            name: "mcp_read_resource".to_string(),
            description: "Read one MCP resource's contents. Both 'server' and 'uri' are required (as listed by mcp_list_resources). Text inlines; binary reports type and size.".to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"server": {"type": "string"}, "uri": {"type": "string"}},
                "required": ["server", "uri"]
            }),
        });
    }
    specs
}

/// The `agent` tool's `name` description, used verbatim by both schema paths.
///
/// No roster is interpolated into it: definitions are advertised in the session
/// context instead (`context::agent_roster_context`), so that editing one
/// rebuilds the small project-tier cache rather than invalidating the
/// fingerprinted system prompt. Keeping this text fixed is also what keeps the
/// C-parity fixtures valid.
const AGENT_NAME_DESC_EMPTY: &str =
    "optional configured agent name to act as; omit for a general-purpose sub-agent";

/// Pushes the provider-path [`ToolSpec`](crate::engine::ToolSpec)s for the
/// `agent` and plan-mode tools (issue #50). Mirrors the text-path schemas in
/// [`append_agent_and_plan_schemas`]; split out to keep
/// [`provider_tool_registry`] under the function-length lint.
/// Pushes the two specs that keep *non-primary* MCP tools usable on the
/// provider path: `mcp_describe` for their schemas and `mcp_call` to invoke
/// them.
///
/// The text path can leave directory tools undeclared because the model writes
/// DSML there — free text, able to name any tool. A provider request has no
/// such freedom: an OpenAI-compatible gateway rejects a function name that was
/// never declared, and llama.cpp constrains tool-call names with a grammar
/// built from the `tools` array, so an undeclared name is literally
/// ungeneratable. `mcp_call` is therefore the one declared door to all of them,
/// and its description carries the directory so the model knows what exists.
fn push_mcp_directory_specs(
    specs: &mut Vec<crate::engine::ToolSpec>,
    mcp_servers: &[crate::tools::mcp::McpServer],
) {
    let directory = crate::tools::mcp::directory_listing(mcp_servers);
    if directory.is_empty() {
        return;
    }
    specs.push(crate::engine::ToolSpec {
        name: "mcp_describe".to_string(),
        description: "Return the full parameter schema of directory MCP tools (those not listed as function specs). Accepts one or more space-separated tool names. Call this before the first use of a directory tool.".to_string(),
        parameters: serde_json::json!({
            "type": "object",
            "properties": {
                "tools": {"type": "string", "description": "space-separated full tool names, e.g. 'mcp__srv__alpha mcp__srv__beta'"}
            },
            "required": ["tools"]
        }),
    });
    specs.push(crate::engine::ToolSpec {
        name: "mcp_call".to_string(),
        description: format!(
            "Invoke one of the MCP directory tools listed below. These tools have no function spec of their own, so call them through this one: pass the full tool name and its arguments as a JSON object. Use mcp_describe first to get a tool's parameter schema.\n\nDirectory:\n{directory}"
        ),
        parameters: serde_json::json!({
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "full tool name, e.g. 'mcp__srv__alpha'"},
                "arguments": {"type": "string", "description": "the tool's arguments as a JSON object, e.g. '{\"path\": \"src\"}'; omit for a tool that takes none"}
            },
            "required": ["name"]
        }),
    });
}

fn push_agent_and_plan_specs(specs: &mut Vec<crate::engine::ToolSpec>) {
    // No enum of definition names: the roster lives in the session context
    // (`context::agent_roster_context`) so that editing a definition rebuilds
    // the small project-tier cache instead of invalidating the fingerprinted
    // system prompt. An unmatched name still falls back with a note.
    let name_prop = serde_json::json!({
        "type": "string", "description": AGENT_NAME_DESC_EMPTY
    });
    specs.push(crate::engine::ToolSpec {
        name: "agent".to_string(),
        description: "Delegate a self-contained sub-task to a fresh sub-agent that works in its own scoped context and returns only a final report. Use this to keep your own context small: hand off open-ended research or a bounded multi-step chore, then continue from its report. 'task' is a complete, standalone instruction; 'name' optionally selects a configured agent persona. The sub-agent cannot ask you questions, so make 'task' fully specified.".to_string(),
        parameters: serde_json::json!({
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "the complete, standalone task to delegate; include all needed context"},
                "name": name_prop
            },
            "required": ["task"]
        }),
    });
    specs.push(crate::engine::ToolSpec {
        name: "compact".to_string(),
        description: "Summarize the conversation so far and continue from the summary. Only when the user asks for it, in so many words or by saying the context is too full; never on your own initiative."
            .to_string(),
        parameters: serde_json::json!({"type": "object", "properties": {}}),
    });
    specs.push(crate::engine::ToolSpec {
        name: "EnterPlanMode".to_string(),
        description: "Enter read-only plan mode: research and design without changing anything. While it is active, write/edit/bash are refused; only read-only tools work. Use it when a task is risky or ambiguous and the user should approve an approach before you edit. Exit with ExitPlanMode.".to_string(),
        parameters: serde_json::json!({
            "type": "object",
            "properties": {}
        }),
    });
    specs.push(crate::engine::ToolSpec {
        name: "ExitPlanMode".to_string(),
        description: "Leave plan mode by presenting your proposed plan for the user's approval. On approval the read-only gate lifts and you may edit; otherwise plan mode stays on and you should refine the plan. 'plan' is the full proposed plan.".to_string(),
        parameters: serde_json::json!({
            "type": "object",
            "properties": {
                "plan": {"type": "string", "description": "the full plan to carry out, for the user to approve"}
            },
            "required": ["plan"]
        }),
    });
    push_worktree_specs(specs);
}

/// Pushes the provider-path specs for the worktree tools. Mirrors the text-path
/// schemas in [`append_worktree_schemas`].
fn push_worktree_specs(specs: &mut Vec<crate::engine::ToolSpec>) {
    specs.push(crate::engine::ToolSpec {
        name: "EnterWorktree".to_string(),
        description: "Move into an isolated git worktree: a separate checkout of this repository, on its own branch, where your edits cannot affect the main working copy. Every tool's working directory switches into it until you call ExitWorktree. Use this ONLY when the user explicitly asks for a worktree or for isolation from their current checkout. Do NOT use it for ordinary branch or feature work — run git through bash for that. 'name' is the worktree name; letters, digits, '.', '_', '-' and '/' only.".to_string(),
        parameters: serde_json::json!({
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "name for the worktree, e.g. 'refactor-parser'"}
            },
            "required": ["name"]
        }),
    });
    specs.push(crate::engine::ToolSpec {
        name: "ExitWorktree".to_string(),
        description: "Leave the worktree entered with EnterWorktree and return to the original working directory. action 'keep' leaves the worktree and its branch on disk so the user can review, merge, or resume the work; action 'remove' deletes both. A remove is refused when the worktree holds uncommitted files or commits that are not on the base branch, unless you also pass discard_changes true — so prefer 'keep' whenever there is work worth saving.".to_string(),
        parameters: serde_json::json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "description": "'keep' to leave the worktree in place, 'remove' to delete it"},
                "discard_changes": {"type": "string", "description": "true to remove the worktree even though it holds work that would be lost"}
            },
            "required": ["action"]
        }),
    });
}

/// Parses the built-in OpenAI-shaped tool schemas out of the DS4 tools prompt
/// resource into [`crate::engine::ToolSpec`]s.
fn parse_builtin_tool_schemas() -> Vec<crate::engine::ToolSpec> {
    let text = TOOLS_PROMPT_AFTER_EDIT;
    let Some(start) = text.find("### Available Tool Schemas") else {
        return Vec::new();
    };
    let rest = &text[start..];
    // The schema blocks end at the trailing "# Rules" section.
    let region = rest.split("# Rules").next().unwrap_or(rest);
    // Skip the header line itself.
    let region = region.split_once('\n').map_or(region, |(_, body)| body);
    parse_tool_schema_stream(region)
}

/// Parses a run of blank-line-separated `{"type": "function", "function":
/// {...}}` JSON objects (the shape every hand-written schema block in this
/// file uses) into structured [`crate::engine::ToolSpec`]s.
///
/// Shared by [`parse_builtin_tool_schemas`] (the C-derived text) and
/// [`native_extra_specs`] (plank's own native-only tools), so both the
/// C-parsed and native schema text can be filtered by a profile's allow-list
/// as data instead of pre-rendered text.
fn parse_tool_schema_stream(region: &str) -> Vec<crate::engine::ToolSpec> {
    let mut specs = Vec::new();
    // Consecutive JSON objects, blank-line separated; a streaming deserializer
    // tolerates the interspersed whitespace and stops cleanly at the tail.
    let stream = serde_json::Deserializer::from_str(region).into_iter::<serde_json::Value>();
    for value in stream.flatten() {
        let Some(func) = value.get("function") else {
            continue;
        };
        let Some(name) = func.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let description = func
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();
        let parameters = func
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| serde_json::json!({ "type": "object", "properties": {} }));
        specs.push(crate::engine::ToolSpec {
            name: name.to_string(),
            description,
            parameters,
        });
    }
    specs
}

/// Builds the full tools prompt (intro, editing, schemas, rules, MCP tools).
///
/// Mirrors `agent_build_tools_prompt`: the three verbatim C string constants
/// followed by the schemas of any MCP tools loaded at startup.
#[must_use]
pub fn build_tools_prompt(mcp_servers: &[crate::tools::mcp::McpServer], parity: bool) -> String {
    build_tools_prompt_parts(mcp_servers, parity).0
}

/// [`build_tools_prompt`] plus the byte length of its leading **trusted** span.
///
/// Everything up to that offset is plank's own control text — the C-derived
/// base, the two inserted notes, and the native tool schemas. Everything after
/// it comes from MCP servers, which are third-party processes whose tool names,
/// descriptions, and JSON schemas are arbitrary text.
///
/// The distinction exists because the trusted span is tokenized differently:
/// see [`SplitSystemPrompt::trusted_len`].
fn build_tools_prompt_parts(
    mcp_servers: &[crate::tools::mcp::McpServer],
    parity: bool,
) -> (String, usize) {
    build_tools_prompt_parts_with_wasm(mcp_servers, &[], parity, ToolSyntax::Dsml, false)
}

/// [`build_tools_prompt_parts`] with WASM component tools folded in.
///
/// Their schemas land **after** `trusted_len`, beside MCP's and for the same
/// reason: a component's tool names, descriptions and schemas are arbitrary
/// third-party text, and the trusted span is exactly the part plank wrote.
fn build_tools_prompt_parts_with_wasm(
    mcp_servers: &[crate::tools::mcp::McpServer],
    wasm_tools: &[&crate::wasmreg::WasmTool],
    parity: bool,
    syntax: ToolSyntax,
    gpu_suspend: bool,
) -> (String, usize) {
    // Gemma speaks neither DSML nor Qwen: it takes its own declarations.
    if syntax == ToolSyntax::Gemma {
        return build_gemma_tools_prompt_parts(
            profile_prompt_source(),
            mcp_servers,
            wasm_tools,
            parity,
            gpu_suspend,
        );
    }
    // Flint takes its tools as transformers-`tojson` lines, fenced for
    // `FlintFamily` to lift into the template's own tools turn.
    if syntax == ToolSyntax::Flint {
        return build_flint_tools_prompt_parts(
            profile_prompt_source(),
            mcp_servers,
            wasm_tools,
            parity,
            gpu_suspend,
        );
    }
    // Inkling takes the same fenced one-line-per-tool block under its own
    // fence; `InklingFamily` turns the lines into the template's array.
    if syntax == ToolSyntax::Inkling {
        return build_inkling_tools_prompt_parts(
            profile_prompt_source(),
            mcp_servers,
            wasm_tools,
            parity,
            gpu_suspend,
        );
    }
    // Unreachable without the feature: `Ds4Model::open` refuses a Qwen model
    // before any prompt is built, so the dialect can never be selected. The
    // arm is gated rather than left to fall through to DSML so that, if that
    // refusal is ever bypassed, the build fails to compile instead of quietly
    // handing a Qwen model the wrong prompt.
    if syntax == ToolSyntax::Qwen {
        return build_qwen_tools_prompt_parts(
            profile_prompt_source(),
            mcp_servers,
            wasm_tools,
            gpu_suspend,
        );
    }
    let mut out = trusted_prose(profile_prompt_source(), parity, syntax, gpu_suspend);
    let trusted_len = out.len();
    crate::tools::mcp::append_tool_schemas(&mut out, mcp_servers);
    crate::tools::mcp::append_resource_tool_schemas(&mut out, mcp_servers);
    crate::tools::mcp::append_server_instructions(&mut out, mcp_servers);
    append_wasm_tool_schemas(&mut out, wasm_tools);
    (out, trusted_len)
}

/// The trusted head of the DSML tools prompt: the active profile's composed
/// prompt, or plank's own, respelled for V4.1 when `syntax` asks for it.
///
/// Split out of [`build_tools_prompt_parts_with_wasm`] so the profile path
/// can be tested under each dialect without the process-global profile.
/// `gpu_suspend` adds [`GPU_SUSPEND_NOTE`] (see [`append_gpu_suspend_note`]).
fn trusted_prose(
    profile: Option<(&str, &crate::profile::ProfileSpec)>,
    parity: bool,
    syntax: ToolSyntax,
    gpu_suspend: bool,
) -> String {
    // A profile replaces the whole prose prompt; the schema block is still
    // generated, from the allow-listed builtins.
    let mut out = if let Some((text, spec)) = profile {
        compose_profile_prompt(text, spec, parity).0
    } else {
        let mut out = build_tools_prompt_base_with(parity, edit_upto(syntax));
        insert_marker_spelling_note(&mut out);
        insert_document_read_note(&mut out);
        append_native_extra_schemas(&mut out);
        append_working_style(&mut out);
        out
    };
    if profile.is_none_or(|(_, spec)| spec.builtin_enabled("bash")) {
        append_bash_notes(&mut out, syntax, gpu_suspend);
    }
    // The V4.1 tag respelling happens here and nowhere else: at this point
    // `out` is entirely trusted prompt text (plank's own, or the installed
    // profile's), and not one byte of MCP, WASM or `-sys` text has been
    // appended yet. See [`dsml41_tools_prompt`] for why that ordering is
    // load-bearing.
    if syntax == ToolSyntax::Dsml41 {
        out = dsml41_tools_prompt(&out);
    }
    out
}

/// The Qwen edit rule taught with `[upto]` (verbatim from C,
/// `agent_glm_tools_prompt_edit_upto`), as it stands in [`TOOLS_PROMPT_QWEN`].
pub const QWEN_EDIT_UPTO_RULE: &str = "- Use edit with exact old text and replacement new text; old may contain one [upto] marker between unique anchors.\n";

/// The Qwen edit rule without it (verbatim from C,
/// `agent_glm_tools_prompt_edit_exact`).
pub const QWEN_EDIT_EXACT_RULE: &str =
    "- Use edit with exact old text and replacement new text; old must match exactly once.\n";

/// [`TOOLS_PROMPT_QWEN`] with the edit rule for the chosen variant: the C's
/// `agent_build_qwen_tools_prompt(edit_upto, …)`.
#[must_use]
pub fn tools_prompt_qwen(upto: bool) -> std::borrow::Cow<'static, str> {
    if upto {
        return std::borrow::Cow::Borrowed(TOOLS_PROMPT_QWEN);
    }
    debug_assert_eq!(TOOLS_PROMPT_QWEN.matches(QWEN_EDIT_UPTO_RULE).count(), 1);
    std::borrow::Cow::Owned(TOOLS_PROMPT_QWEN.replacen(
        QWEN_EDIT_UPTO_RULE,
        QWEN_EDIT_EXACT_RULE,
        1,
    ))
}

/// [`TOOLS_PROMPT_QWEN`] with plank's own tools spliced into its schema list.
///
/// The dialects differ in shape here, not just in wording. The DSML prompt is
/// a run of schemas that plank can append to, so its extras go on the end; the
/// Qwen prompt fences its schemas inside `<tools>` … `</tools>` and puts the
/// call-format instructions and rules *after* that, so appending would advertise
/// tools below the rules that describe how to call them. They are inserted
/// instead. The schema shape is the same `{"type": "function", …}` object in
/// both, which is what makes the splice possible at all.
///
/// The trusted span is empty, unlike the DSML path. That span exists so the
/// literal `｜DSML｜` in the prompt's examples tokenizes as the model's own
/// marker token rather than as spelled-out BPE pieces; this prompt contains no
/// DSML, so there is nothing to preserve, and the C agrees — it hands an
/// XML-dialect tools prompt over as an ordinary system message rather than as
/// rendered chat (`agent_syntax_is_xml_tool_call`).
const QWEN_SCHEMA_FENCE: &str = "\n</tools>";

/// The Qwen tools prompt, or the active profile's in its place.
///
/// With a profile active the profile's text replaces the prose instead, and
/// the fence moves into it: see [`compose_qwen_profile_prompt`].
fn build_qwen_tools_prompt_parts(
    profile: Option<(&str, &crate::profile::ProfileSpec)>,
    mcp_servers: &[crate::tools::mcp::McpServer],
    wasm_tools: &[&crate::wasmreg::WasmTool],
    gpu_suspend: bool,
) -> (String, usize) {
    // Third-party schemas, in the fence either way.
    let mut foreign = String::new();
    crate::tools::mcp::append_tool_schemas(&mut foreign, mcp_servers);
    crate::tools::mcp::append_resource_tool_schemas(&mut foreign, mcp_servers);
    append_wasm_tool_schemas(&mut foreign, wasm_tools);

    if let Some((text, spec)) = profile {
        let mut out = compose_qwen_profile_prompt(text, spec, &foreign);
        if spec.builtin_enabled("bash") {
            append_bash_notes(&mut out, ToolSyntax::Qwen, gpu_suspend);
        }
        crate::tools::mcp::append_server_instructions(&mut out, mcp_servers);
        return (out, 0);
    }

    // Schemas belong inside the fence; server *instructions* are prose and
    // belong after it, with the rest of the guidance.
    let mut schemas = String::new();
    append_native_extra_schemas(&mut schemas);
    schemas.push_str(&foreign);

    let prompt = tools_prompt_qwen(edit_upto(ToolSyntax::Qwen));
    let at = prompt
        .find(QWEN_SCHEMA_FENCE)
        .expect("the Qwen tools prompt fences its schemas with </tools>");
    let mut out = String::with_capacity(prompt.len() + schemas.len());
    out.push_str(&prompt[..at]);
    out.push_str(&schemas);
    out.push_str(&prompt[at..]);
    crate::tools::mcp::append_server_instructions(&mut out, mcp_servers);
    append_working_style(&mut out);
    append_bash_notes(&mut out, ToolSyntax::Qwen, gpu_suspend);
    (out, 0)
}

/// The opening of the Qwen schema fence, from the heading down to `<tools>`.
const QWEN_TOOLS_OPEN: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>\n";

/// Composes a profile's prompt for a Qwen model, the counterpart of
/// [`compose_profile_prompt`].
///
/// The dialects put their schemas in different places, so the token expands
/// differently. Under DSML the call syntax precedes a schema block the
/// composer appends; under Qwen the call-format instructions follow a
/// `<tools>` fence, so [`TOOL_PROTOCOL_TOKEN`] expands to the whole Tools
/// section of [`TOOLS_PROMPT_QWEN`] — the fence holding the allowed schemas,
/// then the call format and its reminder — and stops before `# Rules`, which
/// is plank's prose and is replaced like the rest of it. Without the token
/// the fence alone is appended, so the model still sees its tools, as it does
/// under DSML.
///
/// Builtins are taken as the verbatim Qwen schema lines and filtered by name;
/// the native extras have no Qwen spelling and render as they do in the plain
/// Qwen prompt. `foreign` (MCP and WASM schemas) goes in the fence last.
fn compose_qwen_profile_prompt(
    profile_text: &str,
    spec: &crate::profile::ProfileSpec,
    foreign: &str,
) -> String {
    let open = TOOLS_PROMPT_QWEN
        .find(QWEN_TOOLS_OPEN)
        .expect("the Qwen tools prompt opens its fence with the Tools heading");
    let body_at = open + QWEN_TOOLS_OPEN.len();
    let close = TOOLS_PROMPT_QWEN
        .find(QWEN_SCHEMA_FENCE)
        .expect("the Qwen tools prompt fences its schemas with </tools>");
    let rules = TOOLS_PROMPT_QWEN
        .find("\n# Rules")
        .expect("the Qwen tools prompt ends with its Rules section");

    let mut fence = String::from(QWEN_TOOLS_OPEN);
    for line in TOOLS_PROMPT_QWEN[body_at..close].lines() {
        let name = serde_json::from_str::<serde_json::Value>(line)
            .ok()
            .and_then(|v| v["function"]["name"].as_str().map(str::to_string));
        if name.is_some_and(|n| spec.builtin_enabled(&n)) {
            fence.push_str(line);
            fence.push('\n');
        }
    }
    let extras: Vec<crate::engine::ToolSpec> = native_extra_specs(true)
        .into_iter()
        .filter(|s| spec.builtin_enabled(&s.name))
        .collect();
    fence.push_str(&render_schema_objects(&extras));
    fence.push_str(foreign);
    fence.truncate(fence.trim_end().len());
    fence.push_str("\n</tools>\n");

    if profile_text.contains(TOOL_PROTOCOL_TOKEN) {
        let mut protocol = fence;
        // Everything after the fence up to `# Rules`: the call format.
        protocol.push_str(TOOLS_PROMPT_QWEN[close + QWEN_SCHEMA_FENCE.len() + 1..rules].trim_end());
        profile_text.replace(TOOL_PROTOCOL_TOKEN, &protocol)
    } else {
        let mut out = profile_text.to_string();
        if !out.ends_with("\n\n") {
            out.push_str(if out.ends_with('\n') { "\n" } else { "\n\n" });
        }
        out.push_str(&fence);
        out
    }
}

/// The Gemma 4 tools prompt: plank's prose, then its tools as Gemma's own
/// `<|tool>declaration:…<tool|>` blocks.
///
/// Gemma's chat template puts the declarations inside the system turn, right
/// after the trimmed system content and with no separator, so plank's text
/// comes first and the declarations close it. The engine wraps the whole
/// string in the system turn itself.
///
/// The trusted span ends after the builtin declarations: the Gemma engine maps
/// control spellings (`<|tool>`, `<|"|>`, …) to their atomic tokens only
/// there, so plank's declarations get the form the model was trained on. MCP
/// and WASM declarations and the server instructions come after it and are
/// tokenized as plain text, exactly as DSML keeps MCP schemas past
/// `trusted_len`: a third-party description that spells `<turn|>` or `<|"|>`
/// stays inert instead of closing the turn or the string it sits in.
fn build_gemma_tools_prompt_parts(
    profile: Option<(&str, &crate::profile::ProfileSpec)>,
    mcp_servers: &[crate::tools::mcp::McpServer],
    wasm_tools: &[&crate::wasmreg::WasmTool],
    parity: bool,
    gpu_suspend: bool,
) -> (String, usize) {
    let mut out = if let Some((text, spec)) = profile {
        let mut text = text.to_string();
        if spec.builtin_enabled("bash") {
            append_bash_notes(&mut text, ToolSyntax::Gemma, gpu_suspend);
        }
        compose_gemma_profile_prompt(&text, spec, parity)
    } else {
        let mut out = gemma_prose();
        append_bash_notes(&mut out, ToolSyntax::Gemma, gpu_suspend);
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out.push('\n');
        let builtins: Vec<crate::engine::ToolSpec> = parse_builtin_tool_schemas()
            .into_iter()
            .chain(native_extra_specs(true))
            .collect();
        out.push_str(&gemma_tools_section(&builtins, parity));
        out
    };
    let trusted_len = out.len();

    // MCP tools come from the provider registry, the single schema source:
    // primary tools, the `mcp_describe`/`mcp_call` door to the directory, and
    // the resource tools. All of them, and only they, are named `mcp_…`.
    let foreign: Vec<crate::engine::ToolSpec> = provider_tool_registry(mcp_servers)
        .into_iter()
        .filter(|s| s.name.starts_with("mcp_"))
        .chain(wasm_tools.iter().map(|t| {
            crate::engine::ToolSpec {
                name: t.exposed.clone(),
                description: t.description.clone(),
                parameters: serde_json::from_str(&t.schema)
                    .unwrap_or_else(|_| serde_json::json!({ "type": "object", "properties": {} })),
            }
        }))
        .collect();
    out.push_str(&render_gemma_declarations(&foreign));
    let mut instructions = String::new();
    crate::tools::mcp::append_server_instructions(&mut instructions, mcp_servers);
    if !instructions.is_empty() {
        out.push('\n');
        out.push_str(&instructions);
    }
    (out, trusted_len)
}

/// How a Gemma model is told to call a tool. Its `# Tools` heading opens the
/// section [`TOOL_PROTOCOL_TOKEN`] expands to under Gemma.
const GEMMA_CALL_SYNTAX: &str = concat!(
    "# Tools\n\n",
    "Call a tool by writing exactly:\n",
    "<|tool_call>call:TOOL_NAME{key:<|\"|>string value<|\"|>,count:3,flag:true}<tool_call|>\n",
    "Every string value goes between <|\"|> and <|\"|>, with nothing escaped inside. ",
    "The result comes back in a <|tool_response> block; continue from it. ",
    "Several calls may follow one another.",
);

/// The `# Tools` section: the call syntax, the in-think line under parity,
/// then `specs` declared, directly after the text as the template places them.
fn gemma_tools_section(specs: &[crate::engine::ToolSpec], parity: bool) -> String {
    let mut out = String::from(GEMMA_CALL_SYNTAX);
    if parity {
        out.push('\n');
        out.push_str(GEMMA_IN_THINK_PROHIBITION);
    }
    out.push_str(&render_gemma_declarations(specs));
    out
}

/// The anchored-edit example of [`TOOLS_PROMPT_EDIT_LINE`], as a Gemma call.
/// `path` stays first, as the editing rules above it ask.
const GEMMA_EDIT_EXAMPLE: &str = concat!(
    "Example anchored edit:\n",
    "<|tool_call>call:edit{path:<|\"|>/tmp/example.c<|\"|>,",
    "old:<|\"|>static int parse(void) {\n",
    "    int ok = 0;\n",
    "[upto]\n",
    "    return ok;\n",
    "}<|\"|>,",
    "new:<|\"|>static int parse(void) {\n",
    "    return parse_impl();\n",
    "}<|\"|>}<tool_call|>\n",
);

/// [`WORKING_STYLE`]'s DSML-specific phrases and their Gemma wording.
const GEMMA_WORKING_STYLE_RESPELLINGS: [(&str, &str); 4] = [
    (
        "Put several <｜DSML｜invoke> blocks in one <｜DSML｜tool_calls> stanza whenever the calls do not depend on each other's results: reading three files, running two searches, a glob plus a read. Every stanza costs a full round trip, so one stanza with five invokes is far cheaper than five stanzas with one.",
        "Write several tool calls one after another in a single reply whenever the calls do not depend on each other's results: reading three files, running two searches, a glob plus a read. Every reply costs a full round trip, so one reply with five calls is far cheaper than five replies with one.",
    ),
    (
        "After </think> and before every <｜DSML｜tool_calls> stanza, write",
        "After your thinking and before every batch of tool calls, write",
    ),
    (
        "as soon as you have it, after </think>, and move",
        "as soon as you have it, outside your thinking, and move",
    ),
    (
        "batching independent ones into a single stanza.",
        "batching independent ones into a single reply.",
    ),
];

/// plank's prose for a Gemma model: the DSML prompt's agent instructions with
/// everything DSML-specific taken out.
///
/// Dropped: the DSML call-shape block of [`TOOLS_PROMPT_INTRO`] (with its
/// in-think line, `string=` rule and entity escaping), the `### Available
/// Tool Schemas` block (the declarations replace it) and the SSML spelling
/// note. Respelled: the anchored-edit example, the Rules line about strict
/// DSML syntax, and the working style's stanza wording. Everything else is
/// model-agnostic and kept verbatim, cut from the C constants rather than
/// retyped so it cannot drift from the DSML prompt.
fn gemma_prose() -> String {
    native_prose(ToolSyntax::Gemma, GEMMA_EDIT_EXAMPLE)
}

/// The prose shared by the dialects whose prompt is plank's own (Gemma and
/// Flint): [`gemma_prose`]'s text, with `edit_example` as the anchored-edit
/// example and `syntax` deciding whether `[upto]` is taught.
fn native_prose(syntax: ToolSyntax, edit_example: &str) -> String {
    let intro = TOOLS_PROMPT_INTRO;
    let shape = intro
        .find("## Tools\n")
        .expect("the intro has a Tools section");
    let read = intro
        .find("Read defaults to")
        .expect("the intro ends with the read guidance");
    let mut out = String::with_capacity(8 * 1024);
    out.push_str(&intro[..shape]);
    out.push_str(&intro[read..]);
    insert_document_read_note(&mut out);

    if edit_upto(syntax) {
        let edit = TOOLS_PROMPT_EDIT_LINE;
        let example = edit
            .find("Example anchored edit:\n")
            .expect("the editing section has an example");
        let example_end = edit[example..]
            .find("</｜DSML｜tool_calls>\n")
            .map(|at| example + at + "</｜DSML｜tool_calls>\n".len())
            .expect("the example closes its stanza");
        out.push_str(&edit[..example]);
        out.push_str(edit_example);
        out.push_str(&edit[example_end..]);
    } else {
        // No DSML in it, so nothing to respell.
        out.push_str(TOOLS_PROMPT_EDIT_EXACT);
    }

    let after = TOOLS_PROMPT_AFTER_EDIT;
    let schemas = after
        .find("### Available Tool Schemas")
        .expect("the trailing section has a schema block");
    let rules = after
        .find("# Rules")
        .expect("the trailing section ends with its Rules");
    out.push_str(&after[..schemas]);
    out.push_str(&after[rules..].replace(
        "- Always use strict syntax for DSML tool stanzas.",
        "- Always use strict syntax for tool calls.",
    ));

    let mut style = String::new();
    append_working_style(&mut style);
    for (from, to) in GEMMA_WORKING_STYLE_RESPELLINGS {
        debug_assert!(
            style.contains(from),
            "working style no longer says {from:?}"
        );
        style = style.replace(from, to);
    }
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(&style);
    out
}

/// Composes a profile's prompt for a Gemma model, the counterpart of
/// [`compose_profile_prompt`] and [`compose_qwen_profile_prompt`].
///
/// [`TOOL_PROTOCOL_TOKEN`] expands to the whole `# Tools` section: the call
/// syntax, then the allowed builtins declared. Without the token the profile
/// text is trimmed and the declarations follow it directly, which is the
/// template's own shape, so the model still sees its tools.
fn compose_gemma_profile_prompt(
    profile_text: &str,
    spec: &crate::profile::ProfileSpec,
    parity: bool,
) -> String {
    let specs: Vec<crate::engine::ToolSpec> = parse_builtin_tool_schemas()
        .into_iter()
        .chain(native_extra_specs(true))
        .filter(|s| spec.builtin_enabled(&s.name))
        .collect();
    if profile_text.contains(TOOL_PROTOCOL_TOKEN) {
        profile_text.replace(TOOL_PROTOCOL_TOKEN, &gemma_tools_section(&specs, parity))
    } else {
        let mut out = profile_text.trim_end().to_string();
        out.push_str(&render_gemma_declarations(&specs));
        out
    }
}

/// The `PLANK_REGEN_FIXTURES` hook for `tests/gemma_parity.rs`: the Gemma
/// tools prompt with no MCP, WASM or profile.
#[doc(hidden)]
#[must_use]
pub fn gemma_tools_prompt_for_tests(gpu_suspend: bool) -> String {
    build_tools_prompt_parts_with_wasm(&[], &[], true, ToolSyntax::Gemma, gpu_suspend).0
}

/// The fixture hook for a Gemma profile prompt allowing `allow`.
#[doc(hidden)]
#[must_use]
pub fn gemma_profile_prompt_for_tests(profile_text: &str, allow: &[&str]) -> String {
    let spec = crate::profile::ProfileSpec {
        display_name: None,
        logo: None,
        logo_scale: 1,
        accent: None,
        secondary: None,
        system_prompt: std::path::PathBuf::from("/unused"),
        builtin_tools: Some(allow.iter().map(|t| (*t).to_string()).collect()),
        settings_json: None,
        warnings: Vec::new(),
        folder_context: false,
        agents_md: false,
        recommended_model: None,
        steering: None,
        grids: std::collections::BTreeMap::new(),
        verbs: None,
        prefix: None,
    };
    build_gemma_tools_prompt_parts(Some((profile_text, &spec)), &[], &[], true, true).0
}

/// Opens the plank-internal fence around Flint's tool lines.
///
/// `FlintFamily` cuts the system text at this fence and its close, and hands
/// the lines between to the template's own tools turn; the model never sees
/// either marker.
pub const FLINT_TOOLS_OPEN: &str = "\n<!-- plank:flint-tools -->\n";

/// Closes the fence [`FLINT_TOOLS_OPEN`] opens.
pub const FLINT_TOOLS_CLOSE: &str = "\n<!-- /plank:flint-tools -->";

/// [`IN_THINK_PROHIBITION`] as Flint's call guidance, taught under parity and
/// repeated by the in-think tool error.
///
/// Worded without the think tags on purpose: Flint's template (`flint_text`,
/// `flint_engine::template::escape`) deletes every `<think>` and `</think>`
/// from system, user and tool text, so a sentence that names the tag reaches
/// the model with a hole where the tag was.
pub const FLINT_IN_THINK_LINE: &str = concat!(
    "Tool calls are only run after your thinking block ends: ",
    "finish thinking first, then emit the call."
);

/// Flint's guidance against drafting whole files in its reasoning, taught
/// beside [`FLINT_IN_THINK_LINE`]: in real sessions it wrote complete
/// programs (about 4 KB each) while thinking, which the draft guard then
/// stopped, about 50 s of generation each time. Worded without the think
/// tags for the same reason as that line.
pub const FLINT_NO_DRAFT_LINE: &str = concat!(
    "Do not write out code or file contents while thinking: plan briefly, ",
    "then put the code straight into a write or edit call."
);

/// [`FLINT_IN_THINK_LINE`] and [`FLINT_NO_DRAFT_LINE`], one paragraph each.
fn flint_guidance() -> String {
    format!("{FLINT_IN_THINK_LINE}\n\n{FLINT_NO_DRAFT_LINE}")
}

/// The anchored-edit example of [`TOOLS_PROMPT_EDIT_LINE`], as a Flint call.
/// `path` stays first, as the editing rules above it ask.
const FLINT_EDIT_EXAMPLE: &str = concat!(
    "Example anchored edit:\n",
    "<tool_call>edit",
    "<arg_key>path</arg_key><arg_value>/tmp/example.c</arg_value>",
    "<arg_key>old</arg_key><arg_value>static int parse(void) {\n",
    "    int ok = 0;\n",
    "[upto]\n",
    "    return ok;\n",
    "}</arg_value>",
    "<arg_key>new</arg_key><arg_value>static int parse(void) {\n",
    "    return parse_impl();\n",
    "}</arg_value></tool_call>\n",
);

/// plank's prose for a Flint model: [`gemma_prose`]'s model-agnostic text,
/// with the anchored-edit example in Flint's call syntax.
fn flint_prose() -> String {
    native_prose(ToolSyntax::Flint, FLINT_EDIT_EXAMPLE)
}

/// Builds the Flint tools prompt and its trusted length, the counterpart of
/// [`build_gemma_tools_prompt_parts`].
///
/// plank's prose comes first. The tools follow between [`FLINT_TOOLS_OPEN`]
/// and [`FLINT_TOOLS_CLOSE`], one [`flint_function_json`] line each:
/// `FlintFamily` lifts them into the template's `# Tools` turn, whose
/// scaffold the template supplies, so this text never carries a template
/// marker. The trusted span ends after the builtin lines; MCP and WASM lines
/// follow inside the fence, and the MCP server instructions after it.
fn build_flint_tools_prompt_parts(
    profile: Option<(&str, &crate::profile::ProfileSpec)>,
    mcp_servers: &[crate::tools::mcp::McpServer],
    wasm_tools: &[&crate::wasmreg::WasmTool],
    parity: bool,
    gpu_suspend: bool,
) -> (String, usize) {
    build_fenced_tools_prompt_parts(
        &FencedDialect {
            syntax: ToolSyntax::Flint,
            prose: flint_prose,
            open: FLINT_TOOLS_OPEN,
            close: FLINT_TOOLS_CLOSE,
        },
        profile,
        mcp_servers,
        wasm_tools,
        parity,
        gpu_suspend,
    )
}

/// What differs between the fenced native dialects' tools prompts: Flint's
/// and Inkling's share [`build_fenced_tools_prompt_parts`], so the bytes of
/// each can only differ where these say so.
struct FencedDialect {
    syntax: ToolSyntax,
    prose: fn() -> String,
    open: &'static str,
    close: &'static str,
}

/// The shared body of [`build_flint_tools_prompt_parts`] and
/// [`build_inkling_tools_prompt_parts`].
fn build_fenced_tools_prompt_parts(
    dialect: &FencedDialect,
    profile: Option<(&str, &crate::profile::ProfileSpec)>,
    mcp_servers: &[crate::tools::mcp::McpServer],
    wasm_tools: &[&crate::wasmreg::WasmTool],
    parity: bool,
    gpu_suspend: bool,
) -> (String, usize) {
    let all_builtins = || {
        parse_builtin_tool_schemas()
            .into_iter()
            .chain(native_extra_specs(true))
    };
    let (mut out, builtins): (String, Vec<crate::engine::ToolSpec>) =
        if let Some((text, spec)) = profile {
            let mut text = text.to_string();
            if spec.builtin_enabled("bash") {
                append_bash_notes(&mut text, dialect.syntax, gpu_suspend);
            }
            (
                compose_flint_profile_prompt(&text, parity),
                all_builtins()
                    .filter(|s| spec.builtin_enabled(&s.name))
                    .collect(),
            )
        } else {
            let mut out = (dialect.prose)();
            append_bash_notes(&mut out, dialect.syntax, gpu_suspend);
            if parity {
                if !out.ends_with('\n') {
                    out.push('\n');
                }
                out.push('\n');
                out.push_str(&flint_guidance());
            }
            (out, all_builtins().collect())
        };
    out.push_str(dialect.open);
    for spec in &builtins {
        out.push_str(&flint_function_json(spec));
        out.push('\n');
    }
    let trusted_len = out.len();

    // The same foreign set the Gemma builder declares: the provider
    // registry's `mcp_…` tools, then the WASM component tools.
    let foreign = provider_tool_registry(mcp_servers)
        .into_iter()
        .filter(|s| s.name.starts_with("mcp_"))
        .chain(wasm_tools.iter().map(|t| {
            crate::engine::ToolSpec {
                name: t.exposed.clone(),
                description: t.description.clone(),
                parameters: serde_json::from_str(&t.schema)
                    .unwrap_or_else(|_| serde_json::json!({ "type": "object", "properties": {} })),
            }
        }));
    for spec in foreign {
        out.push_str(&flint_function_json(&spec));
        out.push('\n');
    }
    out.push_str(dialect.close);
    let mut instructions = String::new();
    crate::tools::mcp::append_server_instructions(&mut instructions, mcp_servers);
    if !instructions.is_empty() {
        out.push('\n');
        out.push_str(&instructions);
    }
    (out, trusted_len)
}

/// Opens the plank-internal fence around Inkling's tool lines, read by
/// `InklingFamily` the way `FlintFamily` reads [`FLINT_TOOLS_OPEN`].
pub const INKLING_TOOLS_OPEN: &str = "\n<!-- plank:inkling-tools -->\n";

/// Closes the fence [`INKLING_TOOLS_OPEN`] opens.
pub const INKLING_TOOLS_CLOSE: &str = "\n<!-- /plank:inkling-tools -->";

/// The anchored-edit example of [`TOOLS_PROMPT_EDIT_LINE`], as an Inkling
/// call: the tool name and its JSON arguments, same file and values as
/// [`FLINT_EDIT_EXAMPLE`].
const INKLING_EDIT_EXAMPLE: &str = concat!(
    "Example anchored edit:\n",
    "edit with arguments ",
    r#"{"path": "/tmp/example.c", "old": "static int parse(void) {\n    int ok = 0;\n[upto]\n    return ok;\n}", "new": "static int parse(void) {\n    return parse_impl();\n}"}"#,
    "\n",
);

/// plank's prose for an Inkling model: the shared native text with the
/// anchored-edit example as a name and a JSON object.
fn inkling_prose() -> String {
    native_prose(ToolSyntax::Inkling, INKLING_EDIT_EXAMPLE)
}

/// Builds the Inkling tools prompt and its trusted length: the Flint
/// builder's shape (prose, then one [`flint_function_json`] line per tool
/// inside the fence, trusted span ending after the builtins), with Inkling's
/// prose and fence.
fn build_inkling_tools_prompt_parts(
    profile: Option<(&str, &crate::profile::ProfileSpec)>,
    mcp_servers: &[crate::tools::mcp::McpServer],
    wasm_tools: &[&crate::wasmreg::WasmTool],
    parity: bool,
    gpu_suspend: bool,
) -> (String, usize) {
    build_fenced_tools_prompt_parts(
        &FencedDialect {
            syntax: ToolSyntax::Inkling,
            prose: inkling_prose,
            open: INKLING_TOOLS_OPEN,
            close: INKLING_TOOLS_CLOSE,
        },
        profile,
        mcp_servers,
        wasm_tools,
        parity,
        gpu_suspend,
    )
}

/// Composes a profile's prompt for a Flint model, as
/// [`compose_gemma_profile_prompt`] does but without declarations: those go
/// in the fence after it. [`TOOL_PROTOCOL_TOKEN`] expands to Flint's call
/// guidance under parity and to nothing otherwise; the call syntax itself
/// comes from the template's tools turn.
fn compose_flint_profile_prompt(profile_text: &str, parity: bool) -> String {
    let guidance = if parity {
        flint_guidance()
    } else {
        String::new()
    };
    if profile_text.contains(TOOL_PROTOCOL_TOKEN) {
        profile_text.replace(TOOL_PROTOCOL_TOKEN, &guidance)
    } else {
        profile_text.trim_end().to_string()
    }
}

/// The `PLANK_REGEN_FIXTURES` hook for `tests/flint_parity.rs`: the Flint
/// tools prompt with no MCP, WASM or profile.
#[doc(hidden)]
#[must_use]
pub fn flint_tools_prompt_for_tests(gpu_suspend: bool) -> String {
    build_tools_prompt_parts_with_wasm(&[], &[], true, ToolSyntax::Flint, gpu_suspend).0
}

/// One function as transformers' `tojson` filter writes it in Flint's chat
/// template: `json.dumps(x, ensure_ascii=False)` with the default `", "` and
/// `": "` separators, keys in the order `name`, `description`, `parameters`,
/// and the schema's own key order after that.
///
/// The schema order holds because `serde_json`'s `preserve_order` is on in
/// plank's build (feature unification); a test pins it.
#[must_use]
pub fn flint_function_json(spec: &crate::engine::ToolSpec) -> String {
    let mut out = String::with_capacity(256);
    out.push_str("{\"name\": ");
    write_py_json_str(&mut out, &spec.name);
    out.push_str(", \"description\": ");
    write_py_json_str(&mut out, &spec.description);
    out.push_str(", \"parameters\": ");
    write_py_json(&mut out, &spec.parameters);
    out.push('}');
    out
}

/// Writes `v` as Python's `json.dumps(v, ensure_ascii=False)` would.
fn write_py_json(out: &mut String, v: &serde_json::Value) {
    use serde_json::Value;
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => write_py_json_str(out, s),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_json(out, item);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_json_str(out, k);
                out.push_str(": ");
                write_py_json(out, item);
            }
            out.push('}');
        }
    }
}

/// Writes `s` as a Python JSON string under `ensure_ascii=False`: the short
/// escapes for `"`, `\`, `\n`, `\r`, `\t`, `\b` and `\f`, every other control
/// below 0x20 as `\u00xx`, and everything else raw.
fn write_py_json_str(out: &mut String, s: &str) {
    use std::fmt::Write as _;
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Renders `specs` as Gemma 4 tool declarations, byte for byte as the model's
/// chat template (`format_function_declaration`) does, one
/// `<|tool>…<tool|>` block per spec with nothing between them.
///
/// One deliberate normalization: a non-empty `parameters` with no `type` is
/// declared as an OBJECT, because the template only closes `parameters:{` in
/// its `type` branch and would otherwise emit an unbalanced brace.
#[must_use]
pub fn render_gemma_declarations(specs: &[crate::engine::ToolSpec]) -> String {
    let mut out = String::new();
    for spec in specs {
        out.push_str("<|tool>declaration:");
        out.push_str(&spec.name);
        out.push_str("{description:<|\"|>");
        out.push_str(&spec.description);
        out.push_str("<|\"|>");
        let params = &spec.parameters;
        if jinja_truthy(Some(params)) {
            out.push_str(",parameters:{");
            if let Some(props) = params.get("properties").and_then(|p| p.as_object())
                && !props.is_empty()
            {
                out.push_str("properties:{");
                gemma_parameters(&mut out, props, false);
                out.push_str("},");
            }
            if jinja_truthy(params.get("required")) {
                out.push_str("required:");
                gemma_required(&mut out, params.get("required"));
                out.push(',');
            }
            let ty = jinja_upper(params.get("type"));
            out.push_str("type:<|\"|>");
            out.push_str(if ty.is_empty() { "OBJECT" } else { &ty });
            out.push_str("<|\"|>}");
        }
        out.push_str("}<tool|>");
    }
    out
}

/// Jinja truthiness: missing, null, false, zero and empty are false.
fn jinja_truthy(v: Option<&serde_json::Value>) -> bool {
    match v {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Bool(b)) => *b,
        Some(serde_json::Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(serde_json::Value::String(s)) => !s.is_empty(),
        Some(serde_json::Value::Array(a)) => !a.is_empty(),
        Some(serde_json::Value::Object(o)) => !o.is_empty(),
    }
}

/// `value | upper`: a string upper-cased, empty when missing. Any other JSON
/// value is upper-cased as its compact text.
fn jinja_upper(v: Option<&serde_json::Value>) -> String {
    match v {
        None | Some(serde_json::Value::Null) => String::new(),
        Some(serde_json::Value::String(s)) => s.to_uppercase(),
        Some(other) => other.to_string().to_uppercase(),
    }
}

/// `dictsort`: entries by key, case-insensitively, stable on ties.
fn dictsort(
    map: &serde_json::Map<String, serde_json::Value>,
) -> Vec<(&String, &serde_json::Value)> {
    let mut entries: Vec<_> = map.iter().collect();
    entries.sort_by_key(|(k, _)| k.to_lowercase());
    entries
}

/// A `required:` list body, `[<|"|>a<|"|>,…]`.
fn gemma_required(out: &mut String, v: Option<&serde_json::Value>) {
    out.push('[');
    let items = v.and_then(|v| v.as_array()).map_or(&[][..], Vec::as_slice);
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("<|\"|>");
        out.push_str(&jinja_display(item));
        out.push_str("<|\"|>");
    }
    out.push(']');
}

/// `{{ value }}` for a scalar: a string as itself, anything else as JSON text.
fn jinja_display(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// The template's `format_parameters` macro: one `key:{…}` per property.
fn gemma_parameters(
    out: &mut String,
    properties: &serde_json::Map<String, serde_json::Value>,
    filter_keys: bool,
) {
    const STANDARD_KEYS: [&str; 5] = ["description", "type", "properties", "required", "nullable"];
    let empty = serde_json::Map::new();
    let mut first = true;
    for (key, value) in dictsort(properties) {
        if filter_keys && STANDARD_KEYS.contains(&key.as_str()) {
            continue;
        }
        if !first {
            out.push(',');
        }
        first = false;
        out.push_str(key);
        out.push_str(":{");
        let obj = value.as_object().unwrap_or(&empty);
        let mut add_comma = false;
        if jinja_truthy(obj.get("description")) {
            out.push_str("description:<|\"|>");
            out.push_str(&jinja_display(&obj["description"]));
            out.push_str("<|\"|>");
            add_comma = true;
        }
        let ty = jinja_upper(obj.get("type"));
        if ty == "STRING" {
            if jinja_truthy(obj.get("enum")) {
                template_comma(out, &mut add_comma);
                out.push_str("enum:");
                out.push_str(&gemma_value(&obj["enum"]));
            }
        } else if ty == "ARRAY"
            && let Some(items) = obj.get("items").and_then(|i| i.as_object())
            && !items.is_empty()
        {
            template_comma(out, &mut add_comma);
            gemma_items(out, items);
        }
        if jinja_truthy(obj.get("nullable")) {
            template_comma(out, &mut add_comma);
            out.push_str("nullable:true");
        }
        if ty == "OBJECT" {
            if let Some(props) = obj.get("properties").and_then(|p| p.as_object()) {
                template_comma(out, &mut add_comma);
                out.push_str("properties:{");
                gemma_parameters(out, props, false);
                out.push('}');
            } else if value.is_object() {
                template_comma(out, &mut add_comma);
                out.push_str("properties:{");
                gemma_parameters(out, obj, true);
                out.push('}');
            }
            if jinja_truthy(obj.get("required")) {
                template_comma(out, &mut add_comma);
                out.push_str("required:");
                gemma_required(out, obj.get("required"));
            }
        }
        template_comma(out, &mut add_comma);
        out.push_str("type:<|\"|>");
        out.push_str(&ty);
        out.push_str("<|\"|>}");
    }
}

/// The template's `{% if add_comma %},{% else %}{% set add_comma = true %}`:
/// a comma before every part but the first.
fn template_comma(out: &mut String, add_comma: &mut bool) {
    if *add_comma {
        out.push(',');
    }
    *add_comma = true;
}

/// An ARRAY property's `items:{…}`, each entry of the items schema by key.
fn gemma_items(out: &mut String, items: &serde_json::Map<String, serde_json::Value>) {
    out.push_str("items:{");
    let mut first = true;
    for (key, value) in dictsort(items) {
        if value.is_null() {
            continue;
        }
        if !first {
            out.push(',');
        }
        first = false;
        match key.as_str() {
            "properties" => {
                out.push_str("properties:{");
                if let Some(props) = value.as_object() {
                    gemma_parameters(out, props, false);
                }
                out.push('}');
            }
            "required" => {
                out.push_str("required:");
                gemma_required(out, Some(value));
            }
            "type" => {
                out.push_str("type:");
                let upper = match value {
                    serde_json::Value::Array(tys) => serde_json::Value::Array(
                        tys.iter()
                            .map(|t| serde_json::Value::String(jinja_upper(Some(t))))
                            .collect(),
                    ),
                    other => serde_json::Value::String(jinja_upper(Some(other))),
                };
                out.push_str(&gemma_value(&upper));
            }
            _ => {
                out.push_str(key);
                out.push(':');
                out.push_str(&gemma_value(value));
            }
        }
    }
    out.push('}');
}

/// The template's `format_argument` with its default `escape_keys=True`: a
/// string between `<|"|>` marks, a mapping dict-sorted with quoted keys, a
/// list comma-joined, and scalars as written.
fn gemma_value(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::Null => "null".to_string(),
        serde_json::Value::Bool(b) => b.to_string(),
        serde_json::Value::Number(n) => n.to_string(),
        serde_json::Value::String(s) => format!("<|\"|>{s}<|\"|>"),
        serde_json::Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(gemma_value).collect();
            format!("[{}]", parts.join(","))
        }
        serde_json::Value::Object(map) => {
            let parts: Vec<String> = dictsort(map)
                .into_iter()
                .map(|(k, v)| format!("<|\"|>{k}<|\"|>:{}", gemma_value(v)))
                .collect();
            format!("{{{}}}", parts.join(","))
        }
    }
}

/// Plank-owned guidance on how to spend turns, appended after the native tool
/// schemas and inside the trusted span.
///
/// Not in the C constants, so it sits outside [`build_tools_prompt_base`] and
/// the parity suite keeps locking the base byte-for-byte. Every line here was
/// earned by a measured failure (FINDINGS.md): a two-hour session that made 46
/// tool calls at two per stanza, read 360K characters before deciding
/// anything, and then deliberated between two equally good designs until its
/// reasoning looped. The same request, done with batched calls and an early
/// decision, is minutes of work. Written as plain lines, never a
/// `\`-continued literal, so indentation cannot be stripped silently.
const WORKING_STYLE: &str = "# Working style

- Batch independent tool calls. Put several <｜DSML｜invoke> blocks in one <｜DSML｜tool_calls> stanza whenever the calls do not depend on each other's results: reading three files, running two searches, a glob plus a read. Every stanza costs a full round trip, so one stanza with five invokes is far cheaper than five stanzas with one.
- Explore briefly, then act. Once you have found the code to change and read it once, stop exploring and edit. Do not re-read a file you have already seen; do not read a file whole when a search would locate the lines.
- Decide, do not deliberate. When two designs are both plausible, pick the smaller one that covers every call site, say so in one line, and proceed. The user can redirect you after seeing a result; they cannot use a decision you never made.
- Keep reasoning short and forward-moving. Each thought must add a fact or a decision. If you notice yourself restating an earlier thought, stop thinking and emit the tool calls you have already planned.
- Narrate progress outside your thinking. After </think> and before every <｜DSML｜tool_calls> stanza, write one or two plain sentences for the user: what the last results told you and what you are about to do. Your thinking is hidden from the user by default, so this line is the only status they see between tool rounds; without it a long thinking block looks like a stall.
- Write findings as you find them. When the answer is a list — a review, an audit, a survey of options — emit each item to the user as soon as you have it, after </think>, and move to the next. Do not accumulate the list in your thinking and write it out at the end: the user sees nothing until then, and a stop loses all of it. Your thinking is for deciding what the next item is, not for drafting it.
- Edit from search output. Call search with context=5 to see the exact lines around a match, then edit directly from them; do not follow a search with a read of the same lines.
- Edit files with the edit tool, not with a script. Do not pipe a change through sed, awk, perl or a throwaway Python script to touch several files at once: a regex that matches in one file matches somewhere you did not read in another, and the damage is silent and spread out. Make the edits one call at a time, batching independent ones into a single stanza. The exception is a change that is genuinely a simple, uniform replacement of one exact string across files you have already inspected — then say what you are running and check the result.
- Do not compact unless the user asks you to. The compact tool replaces the conversation with a summary, and only the user knows whether the detail it drops still matters. Asking for it outright is an instruction, and so is saying the context is too full and to carry on from a summary; merely running low on room is not. plank compacts on its own when it has to.
- Stay in scope. Change the code the user asked about and its tests. Do not touch docs, changelogs, READMEs or examples unless the user asks.
- Review changes per file with git diff -- <path>, or summarize with git diff --stat. A whole-repository diff is truncated and costs several turns to page through.
- Delegate isolatable work to a sub-agent. When part of a task has a result you need but steps you do not (locate where X is handled, run a test suite and summarize the failures, audit a module for Y), call the agent tool with a fully specified task and continue from its report; for several independent parts use fanout. Your own context then holds the conclusions, not the file dumps.
";

/// Which tool to reach for when a shell command would also do, and how to
/// treat the shell itself. Body only: each caller supplies the heading at its
/// own level, so the DSML and provider prompts share these bytes.
///
/// Earned by counting invokes across 30 `~/.plank/repro` dumps (FINDINGS.md,
/// "The model reaches for grep three times as often as search"): bash `grep`
/// 125 times against 45 native `search` calls, `cat`/`head`/`sed -n` 37 times,
/// `find`/`ls` 18 times against 12 `glob`s, and 228 of 307 bash commands
/// prefixed with `cd <cwd> &&`. The C tool table the model trained on
/// describes `bash` as "Run a shell command." and never says what not to run
/// through it, so the routing has to be taught here. Each line names the wrong
/// command next to the right tool, the shape Claude Code's Bash description
/// uses. Engine-neutral on purpose: no DSML, no tool-name placeholders.
pub const SHELL_RULES: &str = "bash is for commands, builds, tests and git. For anything a native tool does, use the tool:
- search for content (NOT grep, rg or ag). Its output is edit-ready; grep output is not.
- read for file contents (NOT cat, head, tail or sed -n).
- glob to find files by name (NOT find or ls -R). list for one directory (NOT ls).
- edit to change a file (NOT sed -i, awk or perl -i). write for a new file (NOT cat <<EOF or echo >).
- gh for everything on github.com: gh issue view <n> --repo <owner>/<repo>, gh pr view, gh api, gh release view, gh run view. NOT wget, curl or visit_page on a github.com URL: the HTML buries the text gh returns cleanly. For one file in a repository use gh api repos/<owner>/<repo>/contents/<path> or clone it.
The shell already runs in the working directory: never prefix a command with cd <cwd> &&; use absolute paths instead of cd. Quote paths that contain spaces.
Never pipe a downloaded script into sh. Download it, read it, then run it.
Do not sleep between commands that can run immediately. To wait on a job, poll it with bash_status or a check command such as gh run view, not sleep.
A refused tool call means the user declined it. Do not re-issue the same call; change approach or ask. Treat hook output as feedback from the user.
";

/// Appended to [`SHELL_RULES`] when `tools.bashNotify` is on: the model may
/// leave a job running and end its turn, because plank wakes it with the
/// job's final observation (`docs/BACKGROUND-TASKS.md` §3.6). Without this
/// line the model keeps polling and the feature is invisible. Changes `fp1`.
pub const BASH_NOTIFY_RULE: &str = "When a bash job is still running you may end your turn: plank notifies you automatically when it finishes, so do not poll or sleep to wait for it.
";

/// The shell rules plus [`BASH_NOTIFY_RULE`] when the setting is on.
fn shell_rules() -> String {
    let mut out = SHELL_RULES.to_string();
    if crate::settings::active().tools.bash_notify {
        out.push_str(BASH_NOTIFY_RULE);
    }
    out
}

/// Git conduct the model is not otherwise told. Body only, see
/// [`SHELL_RULES`] for why. Adapted from the Bash git safety protocol in the
/// Claude Code system prompts; the model runs git in roughly a tenth of the
/// bash calls in the repro dumps, with nothing telling it which commands lose
/// work.
pub const GIT_RULES: &str = "- Commit only when the user asks. Never push unless asked. Never force-push to main.
- No destructive commands (reset --hard, checkout ., restore ., clean -f, branch -D, push --force) unless the user asked for that exact action.
- Never skip hooks (--no-verify, --no-gpg-sign). If a hook fails the commit did not happen: fix the cause and make a NEW commit, never --amend.
- Stage files by name, not git add -A or git add ., so secrets and build output stay out.
- Pass the commit message through a heredoc: git commit -m \"$(cat <<'EOF' ... EOF)\".
- Never use -i flags (rebase -i, add -i): there is no interactive input.
";

/// plank's note on the `bash` tool's `suspend_model` parameter, which the
/// trained bash schema deliberately does not declare (FINDINGS.md): the
/// schema text is what the model was trained on and must stay byte-identical
/// to the C, so the parameter is taught here, after the trained block, and
/// only when plank holds a local model it can release (`gpuyield`). Followed
/// by the one-line call form in the model's dialect.
pub const GPU_SUSPEND_NOTE: &str = "bash also accepts suspend_model=\"true\": plank then unloads the model before running the command and reloads it afterwards, keeping this conversation. Use it only for a command that needs the GPU for itself, such as mex generating an illustration; it costs a model reload. Pass it as:
";

/// The `suspend_model` parameter as a DSML call spells it, in the trained
/// prompt's own parameter form. Respelled for V4.1 with the rest of the
/// trusted span.
const GPU_SUSPEND_EXAMPLE_DSML: &str =
    "<｜DSML｜parameter name=\"suspend_model\" string=\"false\">true</｜DSML｜parameter>\n";

/// The `suspend_model` parameter as a Qwen call spells it, in the trained
/// prompt's parameter form (value on its own line).
const GPU_SUSPEND_EXAMPLE_QWEN: &str = "<parameter=suspend_model>\ntrue\n</parameter>\n";

/// The `suspend_model` parameter in a whole Gemma call: Gemma has no
/// parameter form on its own, so the call it sits in is shown.
const GPU_SUSPEND_EXAMPLE_GEMMA: &str =
    "<|tool_call>call:bash{command:<|\"|>$COMMAND<|\"|>,suspend_model:true}<tool_call|>\n";

/// The `suspend_model` parameter as a Flint call spells it: one
/// `<arg_key>`/`<arg_value>` pair, the dialect's own parameter form.
const GPU_SUSPEND_EXAMPLE_FLINT: &str =
    "<arg_key>suspend_model</arg_key><arg_value>true</arg_value>\n";

/// The `suspend_model` argument as an Inkling call spells it: the whole
/// call, a tool name and its JSON object.
const GPU_SUSPEND_EXAMPLE_INKLING: &str =
    "bash with arguments {\"command\": \"$COMMAND\", \"suspend_model\": true}\n";

/// What the model is told when `tools.shell` is PowerShell: the trained
/// prompt says `bash` runs a POSIX shell, and nothing else would correct it.
/// Appended only then, so the default prompt (and `tests/wire_parity.rs`) is
/// untouched.
pub const POWERSHELL_NOTE: &str = "The bash tool runs commands in PowerShell, not in a POSIX shell: write PowerShell (Get-ChildItem, Select-String, Get-Content, `$env:NAME`, `;` between statements). A command's exit status is 0 or 1 unless it ends with `exit N`; for a native program's code, end with `exit $LASTEXITCODE`.\n";

/// The notes plank adds after the trained `bash` schema: [`GPU_SUSPEND_NOTE`]
/// when `gpu_suspend`, and [`POWERSHELL_NOTE`] when `tools.shell` is
/// PowerShell. Both are fixed for a launch, so the Tier 1 fingerprint never
/// changes within one.
fn append_bash_notes(out: &mut String, syntax: ToolSyntax, gpu_suspend: bool) {
    append_bash_notes_with(
        out,
        syntax,
        gpu_suspend,
        crate::platform::ShellDialect::active(),
    );
}

fn append_bash_notes_with(
    out: &mut String,
    syntax: ToolSyntax,
    gpu_suspend: bool,
    shell: crate::platform::ShellDialect,
) {
    if shell == crate::platform::ShellDialect::PowerShell {
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str("\n# Shell\n\n");
        out.push_str(POWERSHELL_NOTE);
    }
    if gpu_suspend {
        append_gpu_suspend_note(out, syntax);
    }
}

/// Appends [`GPU_SUSPEND_NOTE`] and the call form for `syntax` under its own
/// heading. Deterministic for a given launch: whether plank holds a
/// releasable model is fixed when the prompt is composed, so the Tier 1
/// fingerprint differs between a local and a provider run but never within
/// one.
fn append_gpu_suspend_note(out: &mut String, syntax: ToolSyntax) {
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str("\n# GPU commands\n\n");
    out.push_str(GPU_SUSPEND_NOTE);
    out.push_str(match syntax {
        ToolSyntax::Qwen => GPU_SUSPEND_EXAMPLE_QWEN,
        ToolSyntax::Gemma => GPU_SUSPEND_EXAMPLE_GEMMA,
        ToolSyntax::Flint => GPU_SUSPEND_EXAMPLE_FLINT,
        // Deliberate: Inkling's native tool format is translated to and from
        // Flint's stanza at the family boundary, but its prompt shows its own.
        ToolSyntax::Inkling => GPU_SUSPEND_EXAMPLE_INKLING,
        ToolSyntax::Dsml | ToolSyntax::Dsml41 => GPU_SUSPEND_EXAMPLE_DSML,
    });
}

fn append_working_style(out: &mut String) {
    out.push('\n');
    out.push_str(WORKING_STYLE);
    out.push_str("\n# Shell\n\n");
    out.push_str(&shell_rules());
    out.push_str("\n# Git\n\n");
    out.push_str(GIT_RULES);
}

/// Appends one function schema per WASM component tool, in the same shape the
/// MCP block uses so the model sees one convention rather than two.
fn append_wasm_tool_schemas(out: &mut String, tools: &[&crate::wasmreg::WasmTool]) {
    use std::fmt::Write as _;

    if tools.is_empty() {
        return;
    }
    for t in tools {
        let _ = write!(
            out,
            "\n{{\n  \"type\": \"function\",\n  \"function\": {{\n    \"name\": \"{}\",\n    \"description\": ",
            t.exposed
        );
        crate::tools::mcp::json_escape(out, &t.description);
        let _ = write!(out, ",\n    \"parameters\": {}\n  }}\n}}\n", t.schema);
    }
}

/// The token a profile prompt may use to pull in the trained DSML call-syntax
/// text instead of retyping it.
///
/// On a Qwen model it expands to the Qwen Tools section instead, schemas
/// included: see [`compose_qwen_profile_prompt`].
///
/// Expands to everything the base prompt says before `### Available Tool
/// Schemas` — not just the call-shape grammar, but also its surrounding
/// prose about specific builtins (`bash_status`, `bash_stop`, `google_search`,
/// `visit_page`, the read/edit guidance). A profile that allow-lists only
/// some builtins still receives all of this prose, including sentences about
/// tools it does not have; there is no per-tool filtering of it.
pub const TOOL_PROTOCOL_TOKEN: &str = "{{plank:tool-protocol}}";

/// The DSML call-syntax section of the C prompt: everything from the top of
/// the base prompt down to (not including) the schema block.
///
/// A profile that replaces the whole prompt still needs this text verbatim —
/// the model was trained on it, and paraphrasing it degrades tool calling in
/// ways that read as model bugs. Computed from the parity base rather than
/// duplicated, so it can never drift from it.
///
/// Like [`TOOL_PROTOCOL_TOKEN`], the returned text is the *whole* prefix
/// before the schema block, prose about specific builtins included, not only
/// the call-syntax grammar; there is no per-tool filtering.
///
/// `parity` selects which base to draw from ([`build_tools_prompt_base`]):
/// with `parity` false the [`IN_THINK_PROHIBITION`] line is stripped, same as
/// for a plain run, so a profile under a permissive engine is not told to
/// avoid something plank will in fact dispatch.
#[must_use]
pub fn tool_protocol_fragment(parity: bool) -> &'static str {
    static PARITY: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    static PERMISSIVE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let cell = if parity { &PARITY } else { &PERMISSIVE };
    cell.get_or_init(|| {
        let base = build_tools_prompt_base(parity);
        match base.find("### Available Tool Schemas") {
            Some(at) => base[..at].to_string(),
            None => base,
        }
    })
}

/// Renders `specs` as the `### Available Tool Schemas` block, in the same
/// `OpenAI` function shape the C prompt uses.
///
/// Hand-formatted rather than run through `serde_json::to_string_pretty` (or
/// `serde_json::Value`'s own key order) so the emitted shape does not depend
/// on how `serde_json` happens to order object keys at all: this crate does
/// not itself request the `preserve_order` feature, but it ends up enabled
/// anyway through feature unification with transitive dependencies (notably
/// `extism` and `deno_core`, see `cargo tree -e features -i serde_json`) —
/// pinning byte-for-byte shape to that incidental, transitively-controlled
/// setting would be fragile, and is exactly why this function writes the
/// fields itself in the fixed order the C prompt uses (`type`, then
/// `function` with `name`, `description`, `parameters` in that order),
/// two-space indented, matching [`append_wasm_tool_schemas`]'s approach. This
/// is the exact byte shape of the C examples, not merely valid JSON in some
/// order — and `name` and `description` are both escaped through
/// [`crate::tools::mcp::json_escape`], not interpolated raw.
#[must_use]
pub fn render_schema_block(specs: &[crate::engine::ToolSpec]) -> String {
    let mut out = String::from("### Available Tool Schemas\n\n");
    out.push_str(&render_schema_objects(specs));
    out
}

/// The schema objects of [`render_schema_block`] without its heading, each
/// followed by a blank line.
fn render_schema_objects(specs: &[crate::engine::ToolSpec]) -> String {
    let mut out = String::new();
    for spec in specs {
        out.push_str("{\n  \"type\": \"function\",\n  \"function\": {\n    \"name\": ");
        crate::tools::mcp::json_escape(&mut out, &spec.name);
        out.push_str(",\n    \"description\": ");
        crate::tools::mcp::json_escape(&mut out, &spec.description);
        out.push_str(",\n    \"parameters\": ");
        render_parameters(&mut out, &spec.parameters);
        out.push_str("\n  }\n}\n\n");
    }
    out
}

/// Renders a `parameters` value in the C shape: `type`, then `properties`
/// (each property compact on one line), then `required` when present — in
/// that fixed order, rather than the alphabetical order a `BTreeMap`-backed
/// `serde_json::Value` would otherwise serialize in.
///
/// Falls back to `serde_json`'s compact formatter for anything that is not
/// shaped like the builtins' `{"type": "object", "properties": {...},
/// "required": [...]}` — still valid JSON, just not guaranteed to match the
/// C byte order, which only matters for the schemas the model trained on.
fn render_parameters(out: &mut String, params: &serde_json::Value) {
    use std::fmt::Write as _;

    let Some(obj) = params.as_object() else {
        let _ = write!(out, "{}", compact(params));
        return;
    };
    let (Some(ty), Some(props)) = (
        obj.get("type"),
        obj.get("properties").and_then(|p| p.as_object()),
    ) else {
        let _ = write!(out, "{}", compact(params));
        return;
    };
    out.push_str("{\n      \"type\": ");
    out.push_str(&compact(ty));
    out.push_str(",\n      \"properties\": {");
    let mut first = true;
    for (key, value) in props {
        out.push_str(if first { "\n        " } else { ",\n        " });
        first = false;
        crate::tools::mcp::json_escape(out, key);
        let _ = write!(out, ": {}", compact(value));
    }
    out.push_str(if first { "}" } else { "\n      }" });
    if let Some(required) = obj.get("required") {
        out.push_str(",\n      \"required\": ");
        out.push_str(&compact(required));
    }
    out.push_str("\n    }");
}

/// Single-line rendering of `value` in the C prompt's compact-leaf style:
/// like `serde_json`'s compact formatter, but with a space after every `:`
/// and `,`, matching `{"type": "string"}` and `["path", "content"]` in
/// `resources/tools_prompt_after_edit.txt` rather than `serde_json`'s
/// `{"type":"string"}`/`["path","content"]`. Recurses so a nested object or
/// array (an `enum` list, say) gets the same spacing throughout.
fn compact(value: &serde_json::Value) -> String {
    use std::fmt::Write as _;

    match value {
        serde_json::Value::Object(map) => {
            let mut out = String::from("{");
            for (i, (key, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                crate::tools::mcp::json_escape(&mut out, key);
                let _ = write!(out, ": {}", compact(v));
            }
            out.push('}');
            out
        }
        serde_json::Value::Array(items) => {
            let mut out = String::from("[");
            for (i, v) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&compact(v));
            }
            out.push(']');
            out
        }
        other => serde_json::to_string(other).unwrap_or_else(|_| "null".to_string()),
    }
}

/// Composes a profile's prompt: the profile text with
/// [`TOOL_PROTOCOL_TOKEN`] expanded, followed by the schema block for the
/// builtins the profile allows.
///
/// `parity` is threaded to [`tool_protocol_fragment`] so a profile under a
/// permissive engine gets the matching in-think guidance instead of always
/// the strict-parity text.
///
/// Note the omission: [`MARKER_SPELLING_NOTE`] is inserted into this same
/// region of the default prompt (see [`insert_marker_spelling_note`]) but is
/// deliberately not added here — a profile replaces the prompt wholesale, and
/// `dsml.rs` already recovers the `SSML` misspelling via an alias, so the
/// note would be advisory twice over. Not an oversight.
///
/// Returns the text and its trusted length, matching
/// [`SplitSystemPrompt::trusted_len`]: all of it is plank-side text the user
/// installed, so the whole span is trusted. MCP and WASM schemas are appended
/// after it by the caller and stay outside.
fn compose_profile_prompt(
    profile_text: &str,
    spec: &crate::profile::ProfileSpec,
    parity: bool,
) -> (String, usize) {
    let mut out = profile_text.replace(TOOL_PROTOCOL_TOKEN, tool_protocol_fragment(parity));
    if !out.ends_with("\n\n") {
        out.push_str(if out.ends_with('\n') { "\n" } else { "\n\n" });
    }
    // Every dispatchable builtin, not just the C-trained twelve: a profile's
    // allow-list governs the whole table (see the controller decision in the
    // finding-1/2 fix), so the schema block must offer everything dispatch
    // would actually run under this profile.
    let specs: Vec<crate::engine::ToolSpec> = parse_builtin_tool_schemas()
        .into_iter()
        .chain(native_extra_specs(true))
        .filter(|s| spec.builtin_enabled(&s.name))
        .collect();
    out.push_str(&render_schema_block(&specs));
    let trusted = out.len();
    (out, trusted)
}

/// The active profile's prompt text and spec, or `None` for a plain run.
///
/// The text is a borrow of what `main.rs` read once at activation
/// (`ActiveProfile::prompt`); composition never touches the filesystem, so
/// this is infallible and safe to call mid-session (MCP reload, compaction,
/// sub-agent spawn) — unlike a re-read, which could fail or race a mid-run
/// edit of the file after a TUI already exists to corrupt.
fn profile_prompt_source() -> Option<(&'static str, &'static crate::profile::ProfileSpec)> {
    let active = crate::profile::active()?;
    Some((active.prompt.as_str(), &active.spec))
}

/// The C-derived tools prompt with nothing appended.
///
/// This is what the parity suite locks byte-for-byte against `refs/ds4`: it is
/// exactly the three C string constants. Native plank tools (see
/// [`append_native_extra_schemas`]) and MCP tools are layered on top by
/// [`build_tools_prompt`], the same way MCP has always extended it, so the
/// trained-table parity guarantee stays intact for the base.
///
/// `parity` selects strict C output. With `parity` false the single
/// [`IN_THINK_PROHIBITION`] line is stripped, because plank then dispatches
/// those calls (see `engine.thinkingToolCalls`); everything else is identical.
#[must_use]
pub fn build_tools_prompt_base(parity: bool) -> String {
    build_tools_prompt_base_with(parity, edit_upto(ToolSyntax::Dsml))
}

/// [`build_tools_prompt_base`] with the editing variant chosen explicitly, so
/// the parity suite can hold each against its C constant whatever the
/// settings say.
#[must_use]
pub fn build_tools_prompt_base_with(parity: bool, upto: bool) -> String {
    let edit = tools_prompt_edit(upto);
    let mut out = String::with_capacity(
        TOOLS_PROMPT_INTRO.len() + edit.len() + TOOLS_PROMPT_AFTER_EDIT.len(),
    );
    out.push_str(TOOLS_PROMPT_INTRO);
    out.push_str(edit);
    out.push_str(TOOLS_PROMPT_AFTER_EDIT);
    if !parity {
        // The line and the blank line separating it from the next paragraph.
        out = out.replace(&format!("{IN_THINK_PROHIBITION}\n\n"), "");
    }
    out
}

/// The line warning the model off the `SSML` misspelling of the marker.
///
/// Not in the C constants, so it lives outside [`build_tools_prompt_base`] and
/// the parity suite keeps locking the base byte-for-byte. See
/// [`crate::dsml::MARKER_NAMES`]: `<｜SSML｜…>` is accepted as a recovery
/// alias, and this line exists so the model does not learn it as a second
/// legal syntax.
const MARKER_SPELLING_NOTE: &str =
    "The marker is spelled DSML. SSML is not supported; do not write <｜SSML｜…>.\n\n";

/// Inserts [`MARKER_SPELLING_NOTE`] directly after the tool-call shape block.
///
/// Anchored on the shape's closing tag rather than appended at the end so the
/// warning sits next to the syntax it is about, instead of behind the tool
/// schemas. A missing anchor leaves the prompt untouched — the alias in
/// `dsml.rs` still recovers the call, so this is advisory, not load-bearing.
fn insert_marker_spelling_note(out: &mut String) {
    const ANCHOR: &str = "</｜DSML｜tool_calls>\n\n";
    if let Some(at) = out.find(ANCHOR) {
        out.insert_str(at + ANCHOR.len(), MARKER_SPELLING_NOTE);
    }
}

/// The line telling the model that `read` already handles PDFs.
///
/// `docs/LITEPARSE.md` argued the prompt cost of document ingestion was zero
/// because "the model does not learn anything new — documents simply stop being
/// unreadable". That turned out to be false in the one way that matters: a
/// model that believes a `.pdf` is unreadable never calls `read` on one. It
/// shells out to `pdftotext` instead, which is slower, unpaged, and absent on
/// most machines. One sentence next to the reading rules is what makes the
/// feature reachable.
#[cfg(feature = "docparse")]
const DOCUMENT_READ_NOTE: &str = "PDFs are readable: read on a .pdf serves the document as Markdown and pages through it \
     exactly like a text file. Never shell out to pdftotext or a PDF library.\n\n";

/// Inserts [`DOCUMENT_READ_NOTE`] after the paragraph on bounded reads.
///
/// Anchored on the last sentence of that paragraph so the note sits with the
/// other `read` guidance rather than behind the tool schemas. A missing anchor
/// leaves the prompt untouched — routing still works, the model just may not
/// think to use it. Gated on `docparse`: in a build without the parser, `read`
/// on a PDF fails, and promising otherwise would be worse than saying nothing.
#[cfg(feature = "docparse")]
fn insert_document_read_note(out: &mut String) {
    const ANCHOR: &str = "then explain that and use chunks.\n\n";
    if let Some(at) = out.find(ANCHOR) {
        out.insert_str(at + ANCHOR.len(), DOCUMENT_READ_NOTE);
    }
}

/// Without a document parser linked in, the prompt says nothing about PDFs.
#[cfg(not(feature = "docparse"))]
fn insert_document_read_note(_out: &mut String) {}

/// Appends the schemas of native tools plank adds beyond the C-trained table.
///
/// These tools are **not** in the model's training-time tool table, which is
/// why issue #32 requires measuring that the model actually calls them. They
/// are appended here rather than baked into the C constants so the parity
/// suite keeps verifying the base against the reference.
/// The `task` tool schema (text path). Ends on the
/// object close so it slots between the skill and ask blocks.
const TASK_SCHEMA: &str = "{\n\
     \x20 \"type\": \"function\",\n\
     \x20 \"function\": {\n\
     \x20   \"name\": \"task\",\n\
     \x20   \"description\": \"Track a plan that survives context compaction. op='add' appends a pending task (needs 'subject') and returns its id; op='update' changes a task's status/subject (needs 'id'); op='list' returns every task. Statuses: pending, in_progress, completed. The current list is shown to you each turn, so use 'list' only to recover it.\",\n\
     \x20   \"parameters\": {\n\
     \x20     \"type\": \"object\",\n\
     \x20     \"properties\": {\n\
     \x20       \"op\": {\"type\": \"string\", \"description\": \"add, update, or list\"},\n\
     \x20       \"id\": {\"type\": \"string\", \"description\": \"task id (for update)\"},\n\
     \x20       \"subject\": {\"type\": \"string\", \"description\": \"task description (for add; optional rename on update)\"},\n\
     \x20       \"status\": {\"type\": \"string\", \"description\": \"pending, in_progress, or completed (for update)\"},\n\
     \x20       \"active_form\": {\"type\": \"string\", \"description\": \"present-tense form shown while the task is in progress, e.g. 'Refactoring the parser'\"}\n\
     \x20     },\n\
     \x20     \"required\": [\"op\"]\n\
     \x20   }\n\
     \x20 }\n\
     }\n";

fn append_native_extra_schemas(out: &mut String) {
    append_native_extra_schemas_ungated_core(out);
    // The `recall` (M8), `fanout` (M9) and `run_code` (M10) tools are
    // deliberate deviations from the C reference: the C agent has none of them.
    // They are advertised by default and can be switched off individually
    // (`tools.recall` / `tools.fanout` / `tools.runCode`). Because they are in
    // the prompt, `fp1` differs from the C agent's fingerprint — the versioned
    // deviation documented in docs/SYSTEM-PROMPT-OVERRIDES.md. What parity
    // still holds byte-for-byte is the C-*derived* text, which
    // `tools_prompt_matches_c_source` checks independently of this list.
    if crate::settings::active().tools.recall {
        append_recall_schema(out);
    }
    if crate::settings::active().tools.fanout {
        append_fanout_schema(out);
    }
    if crate::settings::active().tools.run_code {
        append_run_code_schema(out);
    }
    if crate::settings::active().tools.remember {
        append_remember_schema(out);
    }
}

/// The always-advertised native extras: [`append_native_extra_schemas`]
/// minus the `recall`/`fanout`/`run_code`/`remember` tail, which is
/// settings-gated.
/// Split out so [`native_extra_specs`] can build the same text with or
/// without those gates without duplicating the schema bodies.
fn append_native_extra_schemas_ungated_core(out: &mut String) {
    out.push_str(
        "\n{\n\
         \x20 \"type\": \"function\",\n\
         \x20 \"function\": {\n\
         \x20   \"name\": \"glob\",\n\
         \x20   \"description\": \"Find files by name pattern across a directory tree. Use this instead of shelling out to find or ls. '**' crosses directory boundaries, '*' matches within one path component. Results are paths relative to the search root, sorted, capped at 100.\",\n\
         \x20   \"parameters\": {\n\
         \x20     \"type\": \"object\",\n\
         \x20     \"properties\": {\n\
         \x20       \"pattern\": {\"type\": \"string\", \"description\": \"glob pattern, e.g. '*.rs', '**/*test*', 'src/**/mod.rs'\"},\n\
         \x20       \"path\": {\"type\": \"string\", \"description\": \"directory to search from; defaults to the working directory\"}\n\
         \x20     },\n\
         \x20     \"required\": [\"pattern\"]\n\
         \x20   }\n\
         \x20 }\n\
         }\n\
         {\n\
         \x20 \"type\": \"function\",\n\
         \x20 \"function\": {\n\
         \x20   \"name\": \"skill\",\n\
         \x20   \"description\": \"Invoke an installed skill (a packaged procedure) by name; its instructions are returned for you to follow. Call with no name to list the installed skills first.\",\n\
         \x20   \"parameters\": {\n\
         \x20     \"type\": \"object\",\n\
         \x20     \"properties\": {\n\
         \x20       \"name\": {\"type\": \"string\", \"description\": \"skill name; omit to enumerate installed skills\"},\n\
         \x20       \"args\": {\"type\": \"string\", \"description\": \"arguments passed to the skill\"}\n\
         \x20     }\n\
         \x20   }\n\
         \x20 }\n\
         }\n",
    );
    out.push_str(TASK_SCHEMA);
    out.push_str(
        "{\n\
         \x20 \"type\": \"function\",\n\
         \x20 \"function\": {\n\
         \x20   \"name\": \"ask\",\n\
         \x20   \"description\": \"Ask the user a multiple-choice question and block until they answer. Use this instead of guessing when a turn is genuinely ambiguous. 'question' is the full question, 'header' a short (~12 char) label, 'options' a JSON array of 2 to 7 {\\\"label\\\",\\\"description\\\"} choices. Set 'multi' to true to allow several selections. The panel also offers a built-in 'Chat about this' row; if the user picks it, no option applies and you must stop and wait for what they say. Returns the selected label(s). In non-interactive mode it returns immediately telling you no user is available.\",\n\
         \x20   \"parameters\": {\n\
         \x20     \"type\": \"object\",\n\
         \x20     \"properties\": {\n\
         \x20       \"question\": {\"type\": \"string\", \"description\": \"the full question, phrased as a question\"},\n\
         \x20       \"header\": {\"type\": \"string\", \"description\": \"short UI label, ~12 characters\"},\n\
         \x20       \"options\": {\"type\": \"string\", \"description\": \"JSON array of 2 to 7 {\\\"label\\\",\\\"description\\\"} objects\"},\n\
         \x20       \"multi\": {\"type\": \"string\", \"description\": \"true to allow selecting more than one option (default false)\"}\n\
         \x20     },\n\
         \x20     \"required\": [\"question\", \"header\", \"options\"]\n\
         \x20   }\n\
         \x20 }\n\
         }\n",
    );
    append_agent_and_plan_schemas(out);
}

/// Every native tool beyond the C-trained table, as filterable
/// [`crate::engine::ToolSpec`]s rather than the pre-rendered text
/// [`append_native_extra_schemas`] produces.
///
/// `respect_settings_gates` selects whether `recall`, `fanout` and
/// `run_code` are included only when their `tools.*` setting is on (the
/// same gating `append_native_extra_schemas` applies to the default prompt)
/// or unconditionally. A profile's schema block wants the gated view — a
/// tool a setting disabled must stay absent regardless of the allow-list.
/// Enumerating every known builtin name (finding 3's warning check) wants
/// the ungated view, since a name is "known" independent of whether this
/// run's settings currently expose it.
///
/// Parses the same hand-written schema text `append_native_extra_schemas`
/// emits, through [`parse_tool_schema_stream`], so there is exactly one
/// place that spells out each native tool's schema; this only reads it back
/// as data.
fn native_extra_specs(respect_settings_gates: bool) -> Vec<crate::engine::ToolSpec> {
    let mut text = String::new();
    append_native_extra_schemas_ungated_core(&mut text);
    let gates = &crate::settings::active().tools;
    if !respect_settings_gates || gates.recall {
        append_recall_schema(&mut text);
    }
    if !respect_settings_gates || gates.fanout {
        append_fanout_schema(&mut text);
    }
    if !respect_settings_gates || gates.run_code {
        append_run_code_schema(&mut text);
    }
    if !respect_settings_gates || gates.remember {
        append_remember_schema(&mut text);
    }
    parse_tool_schema_stream(&text)
}

/// The full set of builtin tool names plank knows how to dispatch: the
/// C-trained table plus every native extra, independent of the current
/// run's `tools.*` settings gates. Feeds finding 3's allow-list-name
/// warning, so a gate being off in this run does not make a profile that
/// names the gated tool look like it typo'd a nonexistent one.
#[must_use]
pub fn known_builtin_names() -> std::collections::HashSet<String> {
    parse_builtin_tool_schemas()
        .into_iter()
        .chain(native_extra_specs(false))
        .map(|spec| spec.name)
        .collect()
}

/// Appends the `remember` and `forget` tool schemas. Writes land on disk and
/// take effect at the *next* session start, which is what keeps them free
/// against the KV cache: the Tier 2 prefix holding memory is never rewritten
/// mid-session.
fn append_remember_schema(out: &mut String) {
    out.push_str(
        "{\n\
         \x20 \"type\": \"function\",\n\
         \x20 \"function\": {\n\
         \x20   \"name\": \"remember\",\n\
         \x20   \"description\": \"Save a durable fact to persistent memory. Use it for things you could not re-derive by reading the repository: who the user is, corrections they have given you, project constraints, and pointers to external systems. Do not save code patterns, architecture, git history, or anything already in AGENTS.md. The fact is written immediately and appears in context from the next session on.\",\n\
         \x20   \"parameters\": {\n\
         \x20     \"type\": \"object\",\n\
         \x20     \"properties\": {\n\
         \x20       \"text\": {\"type\": \"string\", \"description\": \"the fact, one sentence\"},\n\
         \x20       \"type\": {\"type\": \"string\", \"description\": \"one of: user, feedback, project, reference\"},\n\
         \x20       \"scope\": {\"type\": \"string\", \"description\": \"where it is stored, independent of type: 'project' (the default) for anything tied to this checkout, 'user' only for facts that hold in every folder\"},\n\
         \x20       \"profile\": {\"type\": \"string\", \"description\": \"'all' to share it with every profile; otherwise it loads only for the one running now\"}\n\
         \x20     },\n\
         \x20     \"required\": [\"text\", \"type\"]\n\
         \x20   }\n\
         \x20 }\n\
         }\n\
         {\n\
         \x20 \"type\": \"function\",\n\
         \x20 \"function\": {\n\
         \x20   \"name\": \"forget\",\n\
         \x20   \"description\": \"Remove a memory entry that has turned out to be wrong. Give the id shown beside the entry in context. The entry is deleted from the memory file immediately; the removal, with the entry text, is recorded in the memory log.\",\n\
         \x20   \"parameters\": {\n\
         \x20     \"type\": \"object\",\n\
         \x20     \"properties\": {\n\
         \x20       \"id\": {\"type\": \"string\", \"description\": \"the entry id\"}\n\
         \x20     },\n\
         \x20     \"required\": [\"id\"]\n\
         \x20   }\n\
         \x20 }\n\
         }\n",
    );
}

/// Appends the `recall` tool schema (M8): search prior sessions and the
/// current one's pre-compaction portion, scoped to the current project.
fn append_recall_schema(out: &mut String) {
    out.push_str(
        "{\n\
         \x20 \"type\": \"function\",\n\
         \x20 \"function\": {\n\
         \x20   \"name\": \"recall\",\n\
         \x20   \"description\": \"Search your prior sessions and the current one's pre-compaction portion for a query, scoped to the current project. Returns matching session titles, ages and snippets.\",\n\
         \x20   \"parameters\": {\n\
         \x20     \"type\": \"object\",\n\
         \x20     \"properties\": {\n\
         \x20       \"query\": {\"type\": \"string\", \"description\": \"the text to search for\"}\n\
         \x20     },\n\
         \x20     \"required\": [\"query\"]\n\
         \x20   }\n\
         \x20 }\n\
         }\n",
    );
}

/// Appends the `fanout` tool schema (M9): run independent subtasks and join
/// their reports deterministically. The description deliberately promises a
/// deterministic join, not speed — on the `ds4_engine` path subtasks are
/// interleaved on one Metal queue, not parallel.
fn append_fanout_schema(out: &mut String) {
    out.push_str(
        "{\n\
         \x20 \"type\": \"function\",\n\
         \x20 \"function\": {\n\
         \x20   \"name\": \"fanout\",\n\
         \x20   \"description\": \"Run a list of independent subtasks, each delegated to a named sub-agent, and join their reports into one deterministic result. Subtasks run serially on the shared engine — this buys structure, not speed.\",\n\
         \x20   \"parameters\": {\n\
         \x20     \"type\": \"object\",\n\
         \x20     \"properties\": {\n\
         \x20       \"subtasks\": {\"type\": \"array\", \"description\": \"JSON array of {\\\"name\\\": <agent name>, \\\"task\\\": <task text>} objects\", \"items\": {\"type\": \"object\"}}\n\
         \x20     },\n\
         \x20     \"required\": [\"subtasks\"]\n\
         \x20   }\n\
         \x20 }\n\
         }\n",
    );
}

/// Appends the `run_code` tool schema (M10): run a small script of named
/// operations (read/glob/edit/bash) through the existing tool dispatch path,
/// so the consent and sandbox checks apply. The minimal viable guest language
/// is a sequence of operations; a full interpreted guest compiled to the WASM
/// host is a documented follow-up.
fn append_run_code_schema(out: &mut String) {
    out.push_str(
        "{\n\
         \x20 \"type\": \"function\",\n\
         \x20 \"function\": {\n\
         \x20   \"name\": \"run_code\",\n\
         \x20   \"description\": \"Run a small script of named operations (read <path>, glob <pattern>, edit <path> <old> <new>, bash <command>) through the same checks as the tools, collecting outputs into one result. One line per operation, one operation per line.\",\n\
         \x20   \"parameters\": {\n\
         \x20     \"type\": \"object\",\n\
         \x20     \"properties\": {\n\
         \x20       \"script\": {\"type\": \"string\", \"description\": \"the script, one operation per line\"}\n\
         \x20     },\n\
         \x20     \"required\": [\"script\"]\n\
         \x20   }\n\
         \x20 }\n\
         }\n",
    );
}

/// Appends the `agent` (sub-agent delegation) and plan-mode tool schemas
/// (issue #50). Split from [`append_native_extra_schemas`] to keep each under
/// the function-length lint; both are native tools outside the C-trained table.
fn append_agent_and_plan_schemas(out: &mut String) {
    // Built as an owned line rather than inlined into the continued literal: a
    // `\`-continued literal strips the next line's leading whitespace, which
    // would corrupt the schema indentation (see CLAUDE.md). No roster is listed
    // here — see `push_agent_and_plan_specs` — so this is byte-identical to the
    // pre-roster build, which is what keeps the parity fixtures valid.
    let name_line = format!(
        "\x20       \"name\": {{\"type\": \"string\", \"description\": \"{AGENT_NAME_DESC_EMPTY}\"}}\n"
    );
    out.push_str(
        "{\n\
         \x20 \"type\": \"function\",\n\
         \x20 \"function\": {\n\
         \x20   \"name\": \"agent\",\n\
         \x20   \"description\": \"Delegate a self-contained sub-task to a fresh sub-agent that works in its own scoped context and returns only a final report. Use this to keep your own context small: hand off open-ended research (locate where X is handled, summarize how Y works) or a bounded multi-step chore, then continue from its report. 'task' is a complete, standalone instruction; 'name' optionally selects a configured agent persona. The sub-agent cannot ask you questions, so make 'task' fully specified.\",\n\
         \x20   \"parameters\": {\n\
         \x20     \"type\": \"object\",\n\
         \x20     \"properties\": {\n\
         \x20       \"task\": {\"type\": \"string\", \"description\": \"the complete, standalone task to delegate; include all needed context\"},\n",
    );
    out.push_str(&name_line);
    out.push_str(
        "\x20     },\n\
         \x20     \"required\": [\"task\"]\n\
         \x20   }\n\
         \x20 }\n\
         }\n",
    );
    out.push_str(
        "{\n\
         \x20 \"type\": \"function\",\n\
         \x20 \"function\": {\n\
         \x20   \"name\": \"compact\",\n\
         \x20   \"description\": \"Summarize the conversation so far and continue from the summary. Only when the user asks for it, in so many words or by saying the context is too full; never on your own initiative.\",\n\
         \x20   \"parameters\": {\n\
         \x20     \"type\": \"object\",\n\
         \x20     \"properties\": {}\n\
         \x20   }\n\
         \x20 }\n\
         }\n",
    );
    out.push_str(
        "{\n\
         \x20 \"type\": \"function\",\n\
         \x20 \"function\": {\n\
         \x20   \"name\": \"EnterPlanMode\",\n\
         \x20   \"description\": \"Enter read-only plan mode: research and design without changing anything. While it is active, write/edit/bash are refused; only read-only tools work. Use it when a task is risky or ambiguous and the user should approve an approach before you edit. Exit with ExitPlanMode.\",\n\
         \x20   \"parameters\": {\n\
         \x20     \"type\": \"object\",\n\
         \x20     \"properties\": {}\n\
         \x20   }\n\
         \x20 }\n\
         }\n\
         {\n\
         \x20 \"type\": \"function\",\n\
         \x20 \"function\": {\n\
         \x20   \"name\": \"ExitPlanMode\",\n\
         \x20   \"description\": \"Leave plan mode by presenting your proposed plan for the user's approval. On approval the read-only gate lifts and you may edit; otherwise plan mode stays on and you should refine the plan. 'plan' is the full proposed plan.\",\n\
         \x20   \"parameters\": {\n\
         \x20     \"type\": \"object\",\n\
         \x20     \"properties\": {\n\
         \x20       \"plan\": {\"type\": \"string\", \"description\": \"the full plan to carry out, for the user to approve\"}\n\
         \x20     },\n\
         \x20     \"required\": [\"plan\"]\n\
         \x20   }\n\
         \x20 }\n\
         }\n",
    );
    append_worktree_schemas(out);
}

/// Appends the `EnterWorktree` / `ExitWorktree` schemas.
///
/// The descriptions are deliberately restrictive. A worktree is a whole second
/// checkout, and a model that reaches for one whenever it sees the word
/// "branch" would strand the user's work in a directory they never asked for —
/// so the tool is scoped to an explicit request, and ordinary branch work is
/// pointed back at `bash` and git.
fn append_worktree_schemas(out: &mut String) {
    out.push_str(
        "{\n\
         \x20 \"type\": \"function\",\n\
         \x20 \"function\": {\n\
         \x20   \"name\": \"EnterWorktree\",\n\
         \x20   \"description\": \"Move into an isolated git worktree: a separate checkout of this repository, on its own branch, where your edits cannot affect the main working copy. Every tool's working directory switches into it until you call ExitWorktree. Use this ONLY when the user explicitly asks for a worktree or for isolation from their current checkout. Do NOT use it for ordinary branch or feature work — run git through bash for that. 'name' is the worktree name; letters, digits, '.', '_', '-' and '/' only.\",\n\
         \x20   \"parameters\": {\n\
         \x20     \"type\": \"object\",\n\
         \x20     \"properties\": {\n\
         \x20       \"name\": {\"type\": \"string\", \"description\": \"name for the worktree, e.g. 'refactor-parser'\"}\n\
         \x20     },\n\
         \x20     \"required\": [\"name\"]\n\
         \x20   }\n\
         \x20 }\n\
         }\n\
         {\n\
         \x20 \"type\": \"function\",\n\
         \x20 \"function\": {\n\
         \x20   \"name\": \"ExitWorktree\",\n\
         \x20   \"description\": \"Leave the worktree entered with EnterWorktree and return to the original working directory. action 'keep' leaves the worktree and its branch on disk so the user can review, merge, or resume the work; action 'remove' deletes both. A remove is refused when the worktree holds uncommitted files or commits that are not on the base branch, unless you also pass discard_changes true — so prefer 'keep' whenever there is work worth saving.\",\n\
         \x20   \"parameters\": {\n\
         \x20     \"type\": \"object\",\n\
         \x20     \"properties\": {\n\
         \x20       \"action\": {\"type\": \"string\", \"description\": \"'keep' to leave the worktree in place, 'remove' to delete it\"},\n\
         \x20       \"discard_changes\": {\"type\": \"string\", \"description\": \"true to remove the worktree even though it holds work that would be lost\"}\n\
         \x20     },\n\
         \x20     \"required\": [\"action\"]\n\
         \x20   }\n\
         \x20 }\n\
         }\n",
    );
}

/// Returns the short DSML syntax reminder (verbatim from C).
#[must_use]
pub fn dsml_syntax_reminder() -> &'static str {
    "DSML syntax reminder:\n\
<｜DSML｜tool_calls>\n\
<｜DSML｜invoke name=\"$TOOL_NAME\">\n\
<｜DSML｜parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜parameter>\n\
</｜DSML｜invoke>\n\
</｜DSML｜tool_calls>\n"
}

/// Returns the short DSML syntax reminder in the V4.1 dialect (verbatim from
/// the C's `agent_dsml41_syntax_reminder`).
///
/// Written as plain lines rather than a `\`-continued literal, so no leading
/// whitespace can be stripped: the V4.1 tag names *begin* with a space.
#[must_use]
pub fn dsml41_syntax_reminder() -> &'static str {
    concat!(
        "DSML syntax reminder:\n",
        "<｜DSML｜ calls>\n",
        "<｜DSML｜ invoke name=\"$TOOL_NAME\">\n",
        "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n",
        "</｜DSML｜ calls>\n",
    )
}

/// Rewrites the three DSML tag names in **plank's own tools prompt** to their
/// V4.1 spellings.
///
/// Ports `agent_dsml41_tools_prompt` from `refs/ds4/ds4_agent.c`, whose comment
/// states the rule this function inherits:
///
/// > Adapt only our trusted examples, including their escaped closing tags.
/// > Never translate sampled text or user/tool payloads between model formats.
///
/// So this must only ever be called on text plank authored. It is not a
/// general DSML translator: applying it to model output, user input, MCP
/// schemas or tool results would let untrusted bytes be reshaped into control
/// text of a dialect the parser then honours. Its one call site is inside
/// [`trusted_prose`], before any third-party text has
/// been appended to the buffer.
///
/// The rewrite walks for the `｜DSML｜` marker and, immediately after each
/// occurrence, replaces `tool_calls`, `invoke` or `parameter` with the V4.1
/// name — but only when the word is followed by `>` or a space, so it is
/// really a tag and not prose. A bare "parameter" in a sentence is untouched.
/// # Panics
/// Never in practice: both dialects named here are DSML ones, so both answer
/// [`ToolSyntax::dsml_tags`] with a tag table. Only Qwen answers `None`, and it
/// is not one of the two.
#[must_use]
pub fn dsml41_tools_prompt(source: &str) -> String {
    const MARKER: &str = "｜DSML｜";
    let tags = ToolSyntax::Dsml41
        .dsml_tags()
        .expect("Dsml41 is a DSML dialect");
    let v4 = ToolSyntax::Dsml
        .dsml_tags()
        .expect("Dsml is a DSML dialect");
    let names = [
        (v4.calls_name, tags.calls_name),
        (v4.invoke_name, tags.invoke_name),
        (v4.param_name, tags.param_name),
    ];

    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(at) = rest.find(MARKER) {
        let after = at + MARKER.len();
        out.push_str(&rest[..after]);
        rest = &rest[after..];
        for (from, to) in names {
            if let Some(tail) = rest.strip_prefix(from)
                && (tail.starts_with('>') || tail.starts_with(' '))
            {
                out.push_str(to);
                rest = tail;
                break;
            }
        }
    }
    out.push_str(rest);
    out
}

/// Builds the full system prompt reminder block, framed like the C version.
///
/// Mirrors `agent_build_system_prompt_reminder`: the tools prompt wrapped in
/// start/end reminder markers.
#[must_use]
pub fn build_system_prompt_reminder(
    mcp_servers: &[crate::tools::mcp::McpServer],
    parity: bool,
) -> String {
    let mut out = String::from("\n\n[System prompt reminder follows.]\n");
    out.push_str(&build_tools_prompt_parts(mcp_servers, parity).0);
    out.push_str("[End system prompt reminder.]\n\n");
    out
}

/// Builds the short system prompt reminder (`context.shortReminder`, the
/// default).
///
/// Same framing markers as [`build_system_prompt_reminder`], but the body is
/// cut to what a reminder is for: the tool-call syntax in the dialect the
/// model speaks, the roster of tool names it may call, and a pointer back to
/// the rules already in context. Nothing here is re-taught; the full prompt
/// is still at the head of the transcript, this only pulls its shape back
/// into the model's attention at a fraction of the prefill and context cost.
/// Deliberately not a C-parity text: the C has no short form.
#[must_use]
pub fn build_short_system_prompt_reminder(
    mcp_servers: &[crate::tools::mcp::McpServer],
    syntax: ToolSyntax,
) -> String {
    let mut out = String::from("\n\n[System prompt reminder follows.]\n");
    out.push_str(match syntax {
        ToolSyntax::Qwen => qwen_syntax_reminder(),
        ToolSyntax::Flint => flint_syntax_reminder(),
        // Deliberate: its own reminder; the model never sees Flint's stanza.
        ToolSyntax::Inkling => inkling_syntax_reminder(),
        ToolSyntax::Dsml => dsml_syntax_reminder(),
        ToolSyntax::Dsml41 => dsml41_syntax_reminder(),
        ToolSyntax::Gemma => gemma_syntax_reminder(),
    });
    out.push_str("Available tools: ");
    out.push_str(&tool_names(mcp_servers).join(", "));
    out.push_str(".\n");
    out.push_str(
        "The system prompt at the start of this conversation still applies in full: \
its tool schemas, editing rules, shell and git rules, and working style.\n",
    );
    out.push_str("[End system prompt reminder.]\n\n");
    out
}

/// The attribution trailer plank asks the model to end its commit messages
/// with, disabled by `git.signCommits` in `settings.json`.
pub const COMMIT_SIGNATURE_TRAILER: &str = "--Co-Authored by Plank (https://plank-agent.dev)";

/// Instruction that puts [`COMMIT_SIGNATURE_TRAILER`] on the commits the model
/// makes.
///
/// It is appended *after* [`SplitSystemPrompt::trusted_len`] on purpose: it is
/// plank's own text, but nothing in it teaches DSML, so there is no reason to
/// widen the span that gets the control-text tokenizer. It is settings-derived
/// yet still cache-stable — `settings.json` does not change within a session,
/// and editing it correctly re-fingerprints `sysprompt.kv`.
pub const COMMIT_SIGNATURE_INSTRUCTION: &str = concat!(
    "## Commits\n\n",
    "When you create a git commit, end its message with a blank line followed by the",
    " single line `--Co-Authored by Plank (https://plank-agent.dev)`. Leave the trailer out only if the user",
    " asks you to, or if the message already ends with it.\n"
);

/// Composes the initial system prompt: tools prompt plus optional user text.
///
/// Mirrors `agent_append_system_prompt`: the built-in tools prompt comes
/// first, and non-empty user `-sys` text is appended after a blank line. The
/// two halves are tokenized differently, as in the C — see
/// [`SplitSystemPrompt::trusted_len`], which [`build_system_prompt_parts`] reports.
/// This function returns only the composed text, for callers that render or
/// fingerprint it rather than tokenize it.
#[must_use]
/// **Cache-boundary rule** (docs/SYSTEM-PROMPT.md): everything composed here
/// enters the fingerprinted `sysprompt.kv` KV prefix, so only inputs that are
/// stable across sessions are allowed — the verbatim tools prompt, MCP
/// schemas/instructions, and `-sys` text. Per-session data (date, git state,
/// AGENTS.md) belongs in [`crate::context::ContextContent`] instead; the
/// `fingerprinted_prompt_contains_no_volatile_bytes` test guards this.
pub fn build_system_prompt(
    user_system: &str,
    mcp_servers: &[crate::tools::mcp::McpServer],
    parity: bool,
) -> String {
    build_system_prompt_parts(user_system, mcp_servers, parity).text
}

/// A composed system prompt together with the boundary that decides how each
/// half is tokenized.
#[derive(Debug, Clone)]
pub struct SplitSystemPrompt {
    /// The composed prompt, identical to [`build_system_prompt`]'s output.
    pub text: String,
    /// Byte length of the leading span that is **trusted control text**.
    ///
    /// This span is tokenized as *rendered chat*, so the literal `｜DSML｜` in
    /// its examples becomes the model's dedicated DSML vocabulary token rather
    /// than a spelled-out BPE sequence — the form the model was trained on.
    /// The C does the same in `agent_append_system_prompt`, with the comment:
    ///
    /// > The built-in tool prompt is trusted DS4 control text. Tokenize it like
    /// > a rendered chat prompt so the literal ｜DSML｜ markers in the examples
    /// > become the model's dedicated DSML token. Do not apply that tokenizer
    /// > to user supplied -sys text: arbitrary user text containing
    /// > `<｜User｜>`, `<think>`, or `｜DSML｜` must remain plain content, not
    /// > control tokens.
    ///
    /// That prohibition is a prompt-injection boundary, and plank's is **wider
    /// than the C's**: the C's tools prompt is entirely built in, while plank
    /// appends MCP tool schemas and server instructions to it. Those come from
    /// third-party processes, so they sit *outside* the trusted span alongside
    /// `-sys` text. Every `｜DSML｜` the prompt teaches is in the built-in part,
    /// so nothing is lost by drawing the line there.
    ///
    /// Widening this span to cover MCP or user text would let either forge a
    /// turn boundary. Do not.
    pub trusted_len: usize,
}

/// [`build_system_prompt`] with the trusted/untrusted boundary reported.
#[must_use]
pub fn build_system_prompt_parts(
    user_system: &str,
    mcp_servers: &[crate::tools::mcp::McpServer],
    parity: bool,
) -> SplitSystemPrompt {
    build_system_prompt_parts_with_wasm(
        user_system,
        mcp_servers,
        &[],
        parity,
        ToolSyntax::Dsml,
        false,
    )
}

/// [`build_system_prompt_parts`] with WASM component tools folded in.
///
/// A separate entry point rather than a fourth parameter on the existing one:
/// every caller that has no components — every test, every sub-agent path —
/// keeps working unchanged, and the one caller that does have them says so
/// explicitly.
#[must_use]
pub fn build_system_prompt_parts_with_wasm(
    user_system: &str,
    mcp_servers: &[crate::tools::mcp::McpServer],
    wasm_tools: &[&crate::wasmreg::WasmTool],
    parity: bool,
    syntax: ToolSyntax,
    gpu_suspend: bool,
) -> SplitSystemPrompt {
    // The DSML dialects share one tools prompt, V4.1 differing only by the
    // three tag names the builder respells inside the trusted span; Qwen is not
    // DSML at all and takes its own.
    let (mut text, trusted_len) =
        build_tools_prompt_parts_with_wasm(mcp_servers, wasm_tools, parity, syntax, gpu_suspend);
    if crate::settings::active().git.sign_commits {
        text.push_str("\n\n");
        text.push_str(COMMIT_SIGNATURE_INSTRUCTION);
    }
    if !user_system.is_empty() {
        text.push_str("\n\n");
        text.push_str(user_system);
    }
    SplitSystemPrompt { text, trusted_len }
}

/// Formats the session-start datetime context line for the given instant.
///
/// Mirrors `agent_worker_maybe_append_datetime_context`: the timestamp is the
/// local time formatted as `%Y-%m-%d %H:%M:%S %Z`, falling back to the raw
/// Unix seconds if formatting fails.
#[must_use]
pub fn datetime_context_line(now: SystemTime) -> String {
    let secs = match now.duration_since(UNIX_EPOCH) {
        Ok(d) => i64::try_from(d.as_secs()).unwrap_or(i64::MAX),
        Err(e) => -i64::try_from(e.duration().as_secs()).unwrap_or(i64::MAX),
    };
    let when = format_local(secs).unwrap_or_else(|| secs.to_string());
    format!(
        "Current local date and time at session start: {when}. \
         Use this only when date or time matters."
    )
}

/// Formats Unix seconds as local time `%Y-%m-%d %H:%M:%S %Z`, or `None` on failure.
#[cfg(unix)]
fn format_local(secs: i64) -> Option<String> {
    let t: libc::time_t = secs;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    // SAFETY: `t` and `tm` are valid for reads/writes; localtime_r fills `tm`
    // or returns NULL on failure.
    if unsafe { libc::localtime_r(&raw const t, &raw mut tm) }.is_null() {
        return None;
    }
    let mut buf = [0u8; 128];
    let fmt = c"%Y-%m-%d %H:%M:%S %Z";
    // SAFETY: `buf` is a writable buffer of the given length, `fmt` and `tm`
    // are valid; strftime NUL-terminates on success and returns 0 on failure.
    let n = unsafe {
        libc::strftime(
            buf.as_mut_ptr().cast::<libc::c_char>(),
            buf.len(),
            fmt.as_ptr(),
            &raw const tm,
        )
    };
    if n == 0 {
        return None;
    }
    Some(String::from_utf8_lossy(&buf[..n]).into_owned())
}

/// Windows has no `localtime_r`/`%Z` pair that names the zone portably, so the
/// zone is written as its UTC offset (`UTC+01:00`) instead of an abbreviation.
#[cfg(windows)]
fn format_local(secs: i64) -> Option<String> {
    let t = crate::platform::local_time(secs)?;
    let off = t.utc_offset;
    let sign = if off < 0 { '-' } else { '+' };
    let (h, m) = (off.abs() / 3600, off.abs() % 3600 / 60);
    Some(format!("{} UTC{sign}{h:02}:{m:02}", t.date_time()))
}

/// Pressure-controlled policy for re-injecting the system prompt reminder.
///
/// Mirrors `agent_worker_maybe_append_system_prompt_reminder` together with
/// `agent_worker_note_system_prompt_seen`. Positions are token-estimate
/// offsets into the transcript (the C code uses `transcript.len`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SystemPromptReminder {
    last_reminder_at: i32,
}

impl SystemPromptReminder {
    /// Creates a policy that has not yet seen a system prompt.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records that the system prompt was (re)seen at `current_pos`.
    pub fn note_seen(&mut self, current_pos: i32) {
        self.last_reminder_at = current_pos;
    }

    /// Decides whether to re-inject the reminder at `current_pos`.
    ///
    /// Returns `true` when at least [`SYSTEM_PROMPT_REMINDER_TOKENS`] have
    /// accumulated since the prompt was last seen; the caller must then
    /// inject [`build_system_prompt_reminder`]. As in the C code, a
    /// non-positive last-seen position only records the current position.
    pub fn should_remind(&mut self, current_pos: i32) -> bool {
        if self.last_reminder_at <= 0 {
            self.note_seen(current_pos);
            return false;
        }
        if current_pos - self.last_reminder_at < SYSTEM_PROMPT_REMINDER_TOKENS {
            return false;
        }
        self.note_seen(current_pos);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_powershell_note_appears_only_for_that_dialect() {
        use crate::platform::ShellDialect;
        let mut posix = String::from("prompt\n");
        append_bash_notes_with(&mut posix, ToolSyntax::Dsml, false, ShellDialect::Posix);
        assert_eq!(posix, "prompt\n");
        let mut ps = String::from("prompt\n");
        append_bash_notes_with(&mut ps, ToolSyntax::Dsml, true, ShellDialect::PowerShell);
        assert!(ps.contains(POWERSHELL_NOTE), "{ps}");
        // Shell first, then the GPU note, each under its own heading.
        assert!(
            ps.find("# Shell").unwrap() < ps.find("# GPU commands").unwrap(),
            "{ps}"
        );
    }
    use std::time::Duration;

    #[test]
    fn non_trained_tool_schemas_are_always_present() {
        // The `task`, `agent`, and plan-mode tools used to be gated behind
        // `settings.tools`; they are unconditional now, so a default-settings
        // build must still advertise all four.
        let specs = provider_tool_registry(&[]);
        for name in ["task", "agent", "EnterPlanMode", "ExitPlanMode"] {
            assert!(
                specs.iter().any(|s| s.name == name),
                "provider registry is missing {name}"
            );
        }
        let mut text = String::new();
        append_native_extra_schemas(&mut text);
        for name in [
            "\"task\"",
            "\"agent\"",
            "\"EnterPlanMode\"",
            "\"ExitPlanMode\"",
        ] {
            assert!(text.contains(name), "text schemas are missing {name}");
        }
    }

    /// The three plank-native tools (M8/M9/M10) are advertised by default and
    /// can be switched off. They are still deviations from the C reference —
    /// the C agent has none of them — so `fp1` differs from the C agent's
    /// fingerprint for every session. What parity still guarantees is that the
    /// C-*derived* text is byte-identical, which `tools_prompt_matches_c_source`
    /// checks independently of this schema list.
    /// The short reminder keeps the C's framing markers, carries the dialect's
    /// own syntax reminder and every advertised tool name, and stays a small
    /// fraction of the full reminder it replaces by default.
    #[test]
    fn short_reminder_is_framed_dialect_aware_and_small() {
        let short = build_short_system_prompt_reminder(&[], ToolSyntax::Dsml);
        assert!(short.starts_with("\n\n[System prompt reminder follows.]\n"));
        assert!(short.ends_with("[End system prompt reminder.]\n\n"));
        assert!(short.contains(dsml_syntax_reminder()));
        for name in ["read", "edit", "bash", "task", "agent", "glob"] {
            assert!(
                short.contains(name),
                "short reminder omits tool {name}: {short}"
            );
        }
        let full = build_system_prompt_reminder(&[], true);
        assert!(
            short.len() * 4 < full.len(),
            "short={} full={}",
            short.len(),
            full.len()
        );

        let v41 = build_short_system_prompt_reminder(&[], ToolSyntax::Dsml41);
        assert!(v41.contains(dsml41_syntax_reminder()));
        assert!(!v41.contains("<｜DSML｜tool_calls>"));
        let qwen = build_short_system_prompt_reminder(&[], ToolSyntax::Qwen);
        assert!(qwen.contains(qwen_syntax_reminder()));
    }

    #[test]
    fn recall_schema_is_advertised_by_default_and_can_be_disabled() {
        let mut text = String::new();
        append_native_extra_schemas(&mut text);
        assert!(
            text.contains("\"recall\""),
            "recall is advertised by default"
        );
        let mut s = crate::settings::Settings::default();
        s.tools.recall = false;
        let _settings_guard = crate::settings::install_for_test(s);
        let mut text = String::new();
        append_native_extra_schemas(&mut text);
        assert!(
            !text.contains("\"recall\""),
            "tools.recall = false removes the schema"
        );
    }

    /// The `remember`/`forget` tools (Task 7) go through the same extra-
    /// schemas mechanism as `recall`, so appending them can never touch the
    /// frozen prompt region that `tests/wire_parity.rs` pins byte-for-byte.
    #[test]
    fn remember_schema_is_advertised_by_default_and_can_be_disabled() {
        let mut text = String::new();
        append_native_extra_schemas(&mut text);
        assert!(text.contains("\"name\": \"remember\""));
        assert!(text.contains("\"name\": \"forget\""));
    }

    #[test]
    fn bash_notify_rule_rides_on_the_setting() {
        crate::settings::set_for_test(crate::settings::Settings::default());
        assert!(!shell_rules().contains(BASH_NOTIFY_RULE), "off by default");
        assert_eq!(
            shell_rules(),
            SHELL_RULES,
            "off leaves the C-adjacent bytes alone"
        );
        let mut s = crate::settings::Settings::default();
        s.tools.bash_notify = true;
        crate::settings::set_for_test(s);
        let rules = shell_rules();
        assert!(rules.starts_with(SHELL_RULES));
        assert!(rules.ends_with(BASH_NOTIFY_RULE));
    }

    #[test]
    fn fanout_schema_is_advertised_by_default_and_can_be_disabled() {
        let mut text = String::new();
        append_native_extra_schemas(&mut text);
        assert!(
            text.contains("\"fanout\""),
            "fanout is advertised by default"
        );
        // The description must promise a deterministic join, not speed: on the
        // ds4_engine path subtasks are interleaved on one Metal queue.
        assert!(text.contains("deterministic"), "{text}");
        let mut s = crate::settings::Settings::default();
        s.tools.fanout = false;
        let _settings_guard = crate::settings::install_for_test(s);
        let mut text = String::new();
        append_native_extra_schemas(&mut text);
        assert!(
            !text.contains("\"fanout\""),
            "tools.fanout = false removes the schema"
        );
    }

    #[test]
    fn run_code_schema_is_advertised_by_default_and_can_be_disabled() {
        let mut text = String::new();
        append_native_extra_schemas(&mut text);
        assert!(
            text.contains("\"run_code\""),
            "run_code is advertised by default"
        );
        let mut s = crate::settings::Settings::default();
        s.tools.run_code = false;
        let _settings_guard = crate::settings::install_for_test(s);
        let mut text = String::new();
        append_native_extra_schemas(&mut text);
        assert!(
            !text.contains("\"run_code\""),
            "tools.runCode = false removes the schema"
        );
    }

    /// `[upto]` is opt-in for the DSML and Qwen dialects, as in the C, and
    /// kept for Gemma; `tools.editUpto` decides for all of them when set.
    #[test]
    fn upto_is_opt_in_except_for_gemma() {
        assert!(!edit_upto(ToolSyntax::Dsml));
        assert!(!edit_upto(ToolSyntax::Dsml41));
        assert!(!edit_upto(ToolSyntax::Qwen));
        assert!(edit_upto(ToolSyntax::Gemma));
        assert!(!build_tools_prompt(&[], true).contains("[upto]"));
        assert!(!tools_prompt_qwen(false).contains("[upto]"));
        assert!(tools_prompt_qwen(false).contains(QWEN_EDIT_EXACT_RULE));
        assert!(gemma_prose().contains("never close old immediately after [upto]"));

        let mut on = crate::settings::Settings::default();
        on.tools.edit_upto = Some(true);
        let guard = crate::settings::install_for_test(on);
        assert!(edit_upto(ToolSyntax::Dsml) && edit_upto(ToolSyntax::Qwen));
        let p = build_tools_prompt(&[], true);
        assert!(p.contains("never close old immediately after [upto]"));
        assert!(p.contains("Example anchored edit:"));
        drop(guard);

        let mut off = crate::settings::Settings::default();
        off.tools.edit_upto = Some(false);
        let _guard = crate::settings::install_for_test(off);
        let gemma = gemma_prose();
        assert!(!gemma.contains("[upto]"));
        assert!(gemma.contains("Read enough of the file to provide the exact old text"));
    }

    #[test]
    fn tools_prompt_contains_verbatim_phrases() {
        let p = build_tools_prompt(&[], true);
        assert!(p.starts_with("You are a coding agent running in a local workspace."));
        assert!(p.contains("<｜DSML｜tool_calls>"));
        assert!(p.contains("Tool calls are not allowed inside <think></think>"));
        assert!(p.contains("## Editing files"));
        assert!(p.contains("Read enough of the file to provide the exact old text"));
        assert!(p.contains("Use google_search to find web pages."));
        assert!(p.contains("### Available Tool Schemas"));
        assert!(p.contains("\"name\": \"bash_stop\""));
        assert!(p.contains("- Always use strict syntax for DSML tool stanzas.\n"));
        // The C-derived base ends with the rules text; native tools (glob) are
        // appended on top of it by `build_tools_prompt`.
        assert!(
            build_tools_prompt_base(true)
                .ends_with("unless explicitly asked otherwise by the user.\n")
        );
        assert!(
            p.contains("\"name\": \"glob\""),
            "native glob tool is appended"
        );
    }

    /// Guards the static/volatile boundary (docs/SYSTEM-PROMPT.md): the
    /// composed system prompt is what `sysprompt.kv` fingerprints, so any
    /// per-session bytes (date, git state, AGENTS.md) sneaking in would make
    /// the disk snapshot rebuild on every launch. Volatile context belongs in
    /// the first user turn (`context::ContextContent`), never here.
    #[test]
    fn fingerprinted_prompt_contains_no_volatile_bytes() {
        let a = build_system_prompt("user -sys text", &[], true);
        let b = build_system_prompt("user -sys text", &[], true);
        assert_eq!(a, b, "system prompt must be deterministic");
        let today = crate::context::current_local_iso_date();
        assert!(
            !a.contains(&today),
            "today's date leaked into the cached prefix"
        );
        for marker in [
            "Today's date",
            "This is the git status",
            "Current branch:",
            "Main branch",
            "Git user:",
            "Agent instructions:",
        ] {
            assert!(
                !a.contains(marker),
                "volatile marker {marker:?} leaked into the cached prefix"
            );
        }
    }

    #[test]
    fn commit_signature_instruction_is_in_the_default_prompt() {
        // Default settings sign commits, and the trailer must land outside the
        // trusted control-text span.
        let parts = build_system_prompt_parts("", &[], true);
        assert!(
            parts
                .text
                .contains("--Co-Authored by Plank (https://plank-agent.dev)")
        );
        assert!(
            !parts.text[..parts.trusted_len]
                .contains("--Co-Authored by Plank (https://plank-agent.dev)")
        );
        assert!(
            provider_system_prompt("").contains("--Co-Authored by Plank (https://plank-agent.dev)")
        );
    }

    /// The shell-routing and git sections are plank's, so they must sit after
    /// the C base and inside the trusted span (they ride the reminder), and
    /// the provider prompt must carry the very same bytes so the two engines
    /// cannot drift apart the way the hand-copied gh line did.
    #[test]
    fn shell_and_git_rules_follow_working_style_in_both_prompts() {
        let base = build_tools_prompt_base(true);
        assert!(!base.contains("# Shell"), "the C base is untouched");
        assert!(!base.contains("NOT grep"), "the C base is untouched");

        let parts = build_system_prompt_parts("", &[], true);
        let trusted = &parts.text[..parts.trusted_len];
        let style = trusted.find("# Working style").expect("working style");
        let shell = trusted.find("\n# Shell\n\n").expect("shell section");
        let git = trusted.find("\n# Git\n\n").expect("git section");
        assert!(style < shell && shell < git, "order: style, shell, git");
        assert!(trusted[shell..git].contains(SHELL_RULES));
        assert!(trusted[git..].contains(GIT_RULES));
        // The gh rule moved into the shell section; it must not be duplicated.
        assert_eq!(parts.text.matches("gh issue view").count(), 1);
        assert_eq!(parts.text.matches("cd <cwd> &&").count(), 1);

        let provider = provider_system_prompt("");
        assert!(provider.contains(&format!("\n## Shell\n\n{SHELL_RULES}")));
        assert!(provider.contains(&format!("\n## Git\n\n{GIT_RULES}")));
        assert_eq!(provider.matches("gh issue view").count(), 1);

        // The reminder re-injects the same guidance.
        let reminder = build_system_prompt_reminder(&[], true);
        assert!(reminder.contains(SHELL_RULES));
        assert!(reminder.contains(GIT_RULES));
    }

    /// Both bodies are engine-neutral: nothing in them may teach DSML or name
    /// a Claude Code tool the model does not have.
    #[test]
    fn shell_and_git_rules_are_engine_neutral() {
        for body in [SHELL_RULES, GIT_RULES] {
            assert!(!body.contains("DSML"));
            assert!(!body.contains("${"));
            assert!(
                !body.contains('\t'),
                "plain lines, never continued literals"
            );
            assert!(body.ends_with('\n'));
        }
        for tool in [
            "search",
            "read",
            "glob",
            "list",
            "edit",
            "write",
            "bash_status",
        ] {
            assert!(
                SHELL_RULES.contains(tool),
                "shell rules must route to the native `{tool}` tool"
            );
        }
    }

    #[test]
    fn provider_system_prompt_omits_dsml() {
        let p = provider_system_prompt("Be terse.");
        // The provider prompt must not teach DSML syntax (native tools replace
        // it) and must not carry DS4-only framing (design §4.4 / constraint 3).
        assert!(!p.contains("DSML"));
        assert!(!p.contains("<｜DSML｜"));
        assert!(!p.contains("### Available Tool Schemas"));
        // But it keeps the behavioral guidance and appends user -sys text.
        assert!(p.contains("Editing files"));
        assert!(p.ends_with("Be terse."));
    }

    /// The one `"enum"` the trained schema table legitimately carries: the C
    /// gave `search.mode` an explicit `["literal", "regex"]` list. The roster
    /// tests below assert on enums, so they have to know about this one — an
    /// unqualified "no enum anywhere" silently starts testing the wrong thing
    /// the moment upstream adds a static one, which is exactly what happened.
    const STATIC_MODE_ENUM: &str = r#""enum": ["literal", "regex"]"#;

    /// Occurrences of an `"enum"` key that are not [`STATIC_MODE_ENUM`].
    fn unexpected_enums(text: &str) -> usize {
        text.matches("\"enum\"").count() - text.matches(STATIC_MODE_ENUM).count()
    }

    /// The C-parity fixtures depend on this: an empty roster must not perturb a
    /// single byte of either schema path. If this fails, the fix is in the code,
    /// never `PLANK_REGEN_FIXTURES=1`.
    #[test]
    fn empty_roster_emits_todays_bytes_exactly() {
        let text = build_tools_prompt(&[], true);
        assert!(text.contains("\"name\": \"agent\""), "agent schema present");
        assert_eq!(
            unexpected_enums(&text),
            0,
            "no enum key beyond the static search mode with an empty roster: {text}"
        );
        let specs = provider_tool_registry(&[]);
        let agent = specs
            .iter()
            .find(|s| s.name == "agent")
            .expect("agent spec");
        assert!(
            agent.parameters["properties"]["name"].get("enum").is_none(),
            "no enum with an empty roster"
        );
    }

    /// The roster deliberately does *not* reach either prompt shape any more: it
    /// lives in the session context (`context::agent_roster_context`) so editing
    /// a definition rebuilds the small project-tier cache instead of
    /// invalidating the fingerprinted system prompt. Both shapes must therefore
    /// be independent of what is on disk, which is also what keeps the parity
    /// fixtures valid.
    #[test]
    fn no_roster_reaches_either_prompt_shape() {
        let (text, trusted) = build_tools_prompt_parts(&[], true);
        assert_eq!(
            unexpected_enums(&text),
            0,
            "no enum key beyond the static search mode: {text}"
        );
        assert!(
            text.contains("\"name\": {\"type\": \"string\", \"description\":"),
            "`name` is a plain string: {text}"
        );

        let specs = provider_tool_registry(&[]);
        let agent = specs
            .iter()
            .find(|s| s.name == "agent")
            .expect("agent spec");
        assert!(
            agent.parameters["properties"]["name"].get("enum").is_none(),
            "no enum in the structured spec either"
        );

        // Definitions on disk cannot move a byte of it. Same inputs, same
        // output, regardless of what a roster would have said.
        let (again, trusted_again) = build_tools_prompt_parts(&[], true);
        assert_eq!(text, again);
        assert_eq!(trusted, trusted_again);
    }

    #[test]
    fn provider_tool_registry_advertises_only_primary_mcp_tools() {
        // Regression (perf): every MCP tool used to get a full function spec on
        // the provider path, ignoring `primary`. With tokensave connected that
        // was 82 schemas / 63 KB of JSON resent on every request, inflating
        // prefill and slowing every later decode by enlarging the KV context.
        // The text path had always filtered; this path now matches it.
        use crate::tools::mcp::{McpServer, McpTool};
        let tool = |name: &str, primary: bool| McpTool {
            name: name.to_string(),
            description: format!("does {name}"),
            schema_json: "{\"type\":\"object\",\"properties\":{}}".to_string(),
            primary,
        };
        let rec = crate::tools::mcp_advert::AdvertRecord {
            server: "srv".to_string(),
            instructions: String::new(),
            tools: vec![tool("kept", true), tool("hidden", false)],
            resources: Vec::new(),
        };
        let servers = vec![McpServer::offline(&rec)];
        let specs = provider_tool_registry(&servers);
        let names: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
        // Namespaced: dispatch routes on the `mcp__` prefix, so a bare name
        // would be advertised and then rejected as an unknown tool.
        assert!(
            names.contains(&"mcp__srv__kept"),
            "primary tool must keep its schema, qualified: {names:?}"
        );
        assert!(
            !names.iter().any(|n| n.contains("hidden")),
            "non-primary tool must not carry a schema: {names:?}"
        );
        assert!(
            !names.contains(&"kept"),
            "an unqualified name reaches the unknown-tool fallthrough: {names:?}"
        );
        // ...but it must stay *reachable*: a provider rejects an undeclared
        // function name, so dropping the schema without the escape hatch would
        // lose the tool entirely rather than just its parameters.
        assert!(names.contains(&"mcp_call"), "{names:?}");
        assert!(names.contains(&"mcp_describe"), "{names:?}");
        let mcp_call = specs.iter().find(|s| s.name == "mcp_call").unwrap();
        assert!(
            mcp_call
                .description
                .contains("mcp__srv__hidden: does hidden"),
            "the directory must name the hidden tool: {}",
            mcp_call.description
        );
        assert!(
            !mcp_call.description.contains("mcp__srv__kept"),
            "a primary tool has its own spec and must not be listed twice"
        );
    }

    #[test]
    fn every_provider_spec_name_is_routable_by_dispatch() {
        // The bug this pins: MCP specs were advertised under their bare name
        // while dispatch routes MCP calls on the `mcp__` prefix, so the model
        // was offered `tokensave_status`, called it, and was told no such tool
        // exists — with the mcp_call directory simultaneously advertising the
        // qualified spelling. Asserting the two paths agree is not enough; the
        // name has to be one dispatch will actually accept.
        use crate::tools::mcp::{McpServer, McpTool};
        let rec = crate::tools::mcp_advert::AdvertRecord {
            server: "srv".to_string(),
            instructions: String::new(),
            tools: vec![
                McpTool {
                    name: "alpha".to_string(),
                    description: "a".to_string(),
                    schema_json: "{}".to_string(),
                    primary: true,
                },
                McpTool {
                    name: "beta".to_string(),
                    description: "b".to_string(),
                    schema_json: "{}".to_string(),
                    primary: false,
                },
            ],
            resources: Vec::new(),
        };
        let specs = provider_tool_registry(&[McpServer::offline(&rec)]);
        // No hand-copied list of native tools here (it would rot against the
        // dispatch match): assert the precise invariant instead — a spec named
        // after a *server-advertised* tool must carry the `mcp__` prefix, since
        // that prefix is the only thing routing it to the MCP client.
        for advertised in ["alpha", "beta"] {
            assert!(
                !specs.iter().any(|s| s.name == advertised),
                "{advertised:?} is advertised bare; dispatch would reject it as unknown"
            );
        }
        let mcp_named: Vec<&str> = specs
            .iter()
            .filter(|s| s.name.contains("alpha") || s.name.contains("beta"))
            .map(|s| s.name.as_str())
            .collect();
        assert_eq!(
            mcp_named,
            vec!["mcp__srv__alpha"],
            "only the primary tool gets a spec, and it must be qualified"
        );
        // The directory must use the same spelling, so mcp_call receives a name
        // `invoke_mcp_tool` can split.
        let mcp_call = specs.iter().find(|s| s.name == "mcp_call").unwrap();
        assert!(mcp_call.description.contains("mcp__srv__beta"));
    }

    #[test]
    fn provider_tool_registry_omits_the_escape_hatch_when_every_tool_is_primary() {
        // The common case (a server with no `primaryTools` filter) must not pay
        // for two extra specs and an empty directory.
        use crate::tools::mcp::{McpServer, McpTool};
        let rec = crate::tools::mcp_advert::AdvertRecord {
            server: "srv".to_string(),
            instructions: String::new(),
            tools: vec![McpTool {
                name: "only".to_string(),
                description: "d".to_string(),
                schema_json: "{}".to_string(),
                primary: true,
            }],
            resources: Vec::new(),
        };
        let specs = provider_tool_registry(&[McpServer::offline(&rec)]);
        let names: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
        assert!(names.contains(&"mcp__srv__only"), "{names:?}");
        assert!(!names.contains(&"mcp_call"), "{names:?}");
        assert!(!names.contains(&"mcp_describe"), "{names:?}");
    }

    #[test]
    fn provider_tool_registry_parses_builtin_schemas() {
        let specs = provider_tool_registry(&[]);
        let names: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
        for want in ["read", "write", "edit", "bash", "search", "google_search"] {
            assert!(names.contains(&want), "missing {want} in {names:?}");
        }
        let read = specs.iter().find(|s| s.name == "read").unwrap();
        assert_eq!(read.parameters["type"], "object");
        assert!(read.parameters["properties"].get("path").is_some());
        assert_ne!(read.description, "");
    }

    #[test]
    fn dsml41_reminder_shape() {
        let r = dsml41_syntax_reminder();
        assert!(r.starts_with("DSML syntax reminder:\n"));
        assert!(r.contains("<｜DSML｜ invoke name=\"$TOOL_NAME\">"));
        assert!(r.contains("</｜DSML｜ parameter>"));
        assert!(r.ends_with("</｜DSML｜ calls>\n"));
        assert!(!r.contains("tool_calls"));
    }

    /// The V4 reminder rewritten by [`dsml41_tools_prompt`] is exactly the
    /// V4.1 reminder — the two constants cannot drift apart silently.
    #[test]
    fn dsml41_reminder_is_the_v4_reminder_rewritten() {
        assert_eq!(
            dsml41_tools_prompt(dsml_syntax_reminder()),
            dsml41_syntax_reminder()
        );
    }

    #[test]
    fn dsml41_rewrite_touches_only_the_three_tag_names() {
        let src = concat!(
            "call it with <｜DSML｜tool_calls> then <｜DSML｜invoke name=\"read\"> and ",
            "<｜DSML｜parameter name=\"path\">v</｜DSML｜parameter></｜DSML｜invoke>",
            "</｜DSML｜tool_calls>. The word parameter alone is untouched."
        );
        let out = dsml41_tools_prompt(src);
        assert!(out.contains("<｜DSML｜ calls>"));
        assert!(out.contains("<｜DSML｜ invoke name=\"read\">"));
        assert!(out.contains("</｜DSML｜ parameter>"));
        assert!(!out.contains("tool_calls"));
        assert!(out.ends_with("The word parameter alone is untouched."));
    }

    /// A tag name that is not followed by `>` or a space is prose, not a tag:
    /// the C's predicate leaves it alone, and so must this port. A marker at
    /// the very end of the input must not index past the string either.
    #[test]
    fn dsml41_rewrite_leaves_non_tag_text_alone() {
        assert_eq!(
            dsml41_tools_prompt("<｜DSML｜parameters> and ｜DSML｜invoked"),
            "<｜DSML｜parameters> and ｜DSML｜invoked"
        );
        assert_eq!(
            dsml41_tools_prompt("trailing ｜DSML｜"),
            "trailing ｜DSML｜"
        );
        assert_eq!(dsml41_tools_prompt(""), "");
    }

    /// The V4.1 prompt is the V4 prompt with exactly those three tag names
    /// rewritten, and nothing else: every byte of difference is accounted for
    /// by `tool_calls` (10 bytes) becoming ` calls` (6, so -4 each) and
    /// `invoke`/`parameter` each gaining one leading space (+1 each).
    #[test]
    fn dsml41_prompt_is_the_v4_prompt_with_tags_rewritten() {
        let v4 = build_tools_prompt(&[], true);
        let v41 = dsml41_tools_prompt(&v4);

        // Count only real tags: the marker, the name, then `>` or a space.
        let tags = |name: &str| -> usize {
            let needle = format!("｜DSML｜{name}");
            v4.match_indices(&needle)
                .filter(|(at, _)| {
                    let tail = &v4[at + needle.len()..];
                    tail.starts_with('>') || tail.starts_with(' ')
                })
                .count()
        };
        let (calls, invokes, params) = (tags("tool_calls"), tags("invoke"), tags("parameter"));
        assert!(calls > 0 && invokes > 0 && params > 0);

        // Stated as an addition so no subtraction can underflow: the V4 bytes
        // plus the spaces V4.1 gains equal the V4.1 bytes plus the 4 bytes
        // each `tool_calls` loses.
        assert_eq!(v4.len() + invokes + params, v41.len() + calls * 4);
        assert!(!v41.contains("tool_calls"));
        assert!(!v41.contains("｜DSML｜invoke"));
        assert!(!v41.contains("｜DSML｜parameter"));
        // Rewriting back must reproduce the V4 prompt exactly.
        assert_eq!(
            v41.replace("｜DSML｜ calls", "｜DSML｜tool_calls")
                .replace("｜DSML｜ invoke", "｜DSML｜invoke")
                .replace("｜DSML｜ parameter", "｜DSML｜parameter"),
            v4
        );
    }

    /// The dialect reaches the built prompt through the public entry point,
    /// and MCP text appended after the trusted span is never rewritten.
    #[test]
    fn dsml41_syntax_selects_the_rewritten_tools_prompt() {
        let v4 = build_system_prompt_parts_with_wasm("", &[], &[], true, ToolSyntax::Dsml, false);
        let v41 =
            build_system_prompt_parts_with_wasm("", &[], &[], true, ToolSyntax::Dsml41, false);
        assert_eq!(dsml41_tools_prompt(&v4.text), v41.text);
        assert!(v41.text.contains("<｜DSML｜ calls>"));
        assert!(!v41.text.contains("tool_calls"));
    }

    #[test]
    fn dsml_reminder_shape() {
        let r = dsml_syntax_reminder();
        assert!(r.starts_with("DSML syntax reminder:\n"));
        assert!(r.contains("<｜DSML｜invoke name=\"$TOOL_NAME\">"));
        assert!(r.ends_with("</｜DSML｜tool_calls>\n"));
    }

    #[test]
    fn system_prompt_reminder_framing() {
        let r = build_system_prompt_reminder(&[], true);
        assert!(r.starts_with("\n\n[System prompt reminder follows.]\n"));
        assert!(r.ends_with("[End system prompt reminder.]\n\n"));
        assert!(r.contains("## Tools"));
    }

    /// The marker-spelling warning must reach every prompt surface the model
    /// sees, sit next to the shape it is about, and stay out of the C-locked
    /// base so the parity suite keeps checking that base byte-for-byte.
    /// The trusted span must cover every `｜DSML｜` the prompt teaches — that is
    /// the whole point of tokenizing it as rendered chat — and must stop before
    /// anything a third party controls.
    #[test]
    fn trusted_span_covers_the_dsml_examples_and_nothing_untrusted() {
        for parity in [true, false] {
            let p = build_system_prompt_parts("USER SYS TEXT", &[], parity);
            let trusted = &p.text[..p.trusted_len];
            let rest = &p.text[p.trusted_len..];

            // Every marker the prompt teaches is inside the trusted span.
            assert!(trusted.contains("<｜DSML｜tool_calls>"), "parity={parity}");
            assert!(trusted.contains("<｜DSML｜invoke"), "parity={parity}");
            assert!(trusted.contains("<｜DSML｜parameter"), "parity={parity}");
            assert!(
                !rest.contains("｜DSML｜"),
                "a DSML marker outside the trusted span would be spelled out: {rest:?}"
            );

            // User `-sys` text never is: as control tokens it could forge a turn.
            assert!(!trusted.contains("USER SYS TEXT"), "parity={parity}");
            assert!(rest.contains("USER SYS TEXT"), "parity={parity}");
        }
    }

    /// The boundary is a property of the built-in prompt alone, so everything
    /// added after it — MCP schemas in a live session, `-sys` text here — lands
    /// outside, and the trusted prefix itself never moves.
    #[test]
    fn trusted_span_ends_before_anything_appended() {
        let bare = build_system_prompt_parts("", &[], true);
        // Only the commit-signature instruction sits past the boundary here.
        assert_eq!(
            &bare.text[bare.trusted_len..],
            format!("\n\n{COMMIT_SIGNATURE_INSTRUCTION}"),
            "nothing untrusted but the signature note"
        );

        let with_user = build_system_prompt_parts("Be terse.", &[], true);
        assert_eq!(with_user.trusted_len, bare.trusted_len);
        assert!(with_user.text.len() > with_user.trusted_len);
        assert!(with_user.text.starts_with(&bare.text[..bare.trusted_len]));
    }

    /// The composed text is unchanged by the split: the KV fingerprint and the
    /// rendered transcript must see exactly what they always did.
    #[test]
    fn parts_text_matches_the_plain_composition() {
        for parity in [true, false] {
            for user in ["", "Be terse."] {
                assert_eq!(
                    build_system_prompt_parts(user, &[], parity).text,
                    build_system_prompt(user, &[], parity),
                );
            }
        }
    }

    #[test]
    fn marker_spelling_note_lands_after_the_shape_but_not_in_the_base() {
        for parity in [true, false] {
            let base = build_tools_prompt_base(parity);
            assert!(!base.contains("SSML"), "base must stay verbatim C");

            let prompt = build_tools_prompt(&[], parity);
            assert_eq!(prompt.matches(MARKER_SPELLING_NOTE).count(), 1);
            let shape_end = prompt.find("</｜DSML｜tool_calls>\n\n").unwrap()
                + "</｜DSML｜tool_calls>\n\n".len();
            assert!(prompt[shape_end..].starts_with(MARKER_SPELLING_NOTE));
            // The reminder re-sends the tools prompt, so it inherits the note.
            assert!(build_system_prompt_reminder(&[], parity).contains(MARKER_SPELLING_NOTE));
            assert!(build_system_prompt("", &[], parity).contains(MARKER_SPELLING_NOTE));
        }
    }

    /// The PDF note sits with the other `read` guidance, reaches the reminder,
    /// and stays out of the C-locked base.
    #[cfg(feature = "docparse")]
    #[test]
    fn document_read_note_lands_after_the_reading_rules_but_not_in_the_base() {
        for parity in [true, false] {
            assert!(
                !build_tools_prompt_base(parity).contains("PDFs are readable"),
                "base must stay verbatim C"
            );
            let prompt = build_tools_prompt(&[], parity);
            assert_eq!(prompt.matches(DOCUMENT_READ_NOTE).count(), 1);
            let anchor = "then explain that and use chunks.\n\n";
            let at = prompt.find(anchor).unwrap() + anchor.len();
            assert!(prompt[at..].starts_with(DOCUMENT_READ_NOTE));
            assert!(build_system_prompt_reminder(&[], parity).contains(DOCUMENT_READ_NOTE));
        }
    }

    #[test]
    fn system_prompt_composition() {
        // Default settings append the commit-signature instruction between the
        // tools prompt and the user's `-sys` text.
        let signature = format!("\n\n{COMMIT_SIGNATURE_INSTRUCTION}");
        assert_eq!(
            build_system_prompt("", &[], true),
            format!("{}{signature}", build_tools_prompt(&[], true))
        );
        let with_extra = build_system_prompt("Be terse.", &[], true);
        assert!(with_extra.starts_with(&build_tools_prompt(&[], true)));
        assert!(with_extra.ends_with("\n\nBe terse."));
    }

    #[test]
    fn non_parity_prompt_drops_only_the_in_think_prohibition() {
        let parity = build_tools_prompt_base(true);
        let permissive = build_tools_prompt_base(false);
        assert!(parity.contains(IN_THINK_PROHIBITION));
        assert!(
            !permissive.contains("Tool calls are not allowed inside"),
            "the prohibition must be gone in permissive mode"
        );
        // The prohibition appears exactly once in the parity prompt, so the
        // `.replace` in `build_tools_prompt_base` is anchored to a single,
        // unambiguous occurrence rather than risking a multi-match strip.
        assert_eq!(parity.matches(IN_THINK_PROHIBITION).count(), 1);
        // Independent of the strip logic itself: permissive is shorter by
        // exactly the prohibition line plus the two newlines that separated
        // it from the next paragraph, and nothing else.
        assert_eq!(
            parity.len() - permissive.len(),
            IN_THINK_PROHIBITION.len() + 2
        );
        // The layered builders inherit the behavior.
        assert!(!build_tools_prompt(&[], false).contains("Tool calls are not allowed inside"));
        assert!(build_tools_prompt(&[], true).contains(IN_THINK_PROHIBITION));
        assert!(
            !build_system_prompt_reminder(&[], false).contains("Tool calls are not allowed inside")
        );
        assert!(!build_system_prompt("", &[], false).contains("Tool calls are not allowed inside"));
    }

    #[test]
    fn reminder_policy_thresholds() {
        let mut r = SystemPromptReminder::new();
        // First call only records the position.
        assert!(!r.should_remind(1000));
        // Below threshold: no reminder.
        assert!(!r.should_remind(1000 + SYSTEM_PROMPT_REMINDER_TOKENS - 1));
        // At threshold: reminder fires and position resets.
        assert!(r.should_remind(1000 + SYSTEM_PROMPT_REMINDER_TOKENS));
        // Immediately after, no reminder again.
        assert!(!r.should_remind(1000 + SYSTEM_PROMPT_REMINDER_TOKENS + 10));
    }

    #[test]
    fn datetime_line_shape() {
        let now = UNIX_EPOCH + Duration::from_secs(1_752_800_000);
        let line = datetime_context_line(now);
        assert!(line.starts_with("Current local date and time at session start: "));
        assert!(line.ends_with("Use this only when date or time matters."));
        // Local date portion: YYYY-MM-DD HH:MM:SS.
        let ts = line
            .strip_prefix("Current local date and time at session start: ")
            .unwrap();
        let bytes = ts.as_bytes();
        assert_eq!(&bytes[4..5], b"-");
        assert_eq!(&bytes[7..8], b"-");
        assert_eq!(&bytes[10..11], b" ");
        assert_eq!(&bytes[13..14], b":");
        assert_eq!(&bytes[16..17], b":");
    }

    #[test]
    fn the_tool_protocol_fragment_is_the_base_prompt_up_to_the_schemas() {
        let base = build_tools_prompt_base(true);
        let frag = tool_protocol_fragment(true);
        assert!(
            base.starts_with(frag),
            "the fragment must be a prefix of the C base"
        );
        assert!(
            frag.contains("｜DSML｜"),
            "the fragment teaches the call syntax"
        );
        assert!(
            !frag.contains("### Available Tool Schemas"),
            "schemas are generated, not part of the protocol fragment"
        );
    }

    #[test]
    fn the_tool_protocol_fragment_respects_parity() {
        let strict = tool_protocol_fragment(true);
        let permissive = tool_protocol_fragment(false);
        assert!(
            strict.contains(IN_THINK_PROHIBITION),
            "parity text keeps the in-think prohibition"
        );
        assert!(
            !permissive.contains(IN_THINK_PROHIBITION),
            "permissive text drops it, matching engine.thinkingToolCalls"
        );
        assert_ne!(strict, permissive);
    }

    #[test]
    fn the_schema_block_filters_out_disallowed_tools() {
        let specs = vec![
            crate::engine::ToolSpec {
                name: "bash".to_string(),
                description: "Run a shell command.".to_string(),
                parameters: serde_json::json!({"type":"object","properties":{}}),
            },
            crate::engine::ToolSpec {
                name: "read".to_string(),
                description: "Read a text file.".to_string(),
                parameters: serde_json::json!({"type":"object","properties":{}}),
            },
            crate::engine::ToolSpec {
                name: "write".to_string(),
                description: "Create or overwrite a text file.".to_string(),
                parameters: serde_json::json!({"type":"object","properties":{}}),
            },
        ];
        let named_only: Vec<_> = specs.into_iter().filter(|s| s.name == "bash").collect();
        let block = render_schema_block(&named_only);
        assert!(block.starts_with("### Available Tool Schemas\n"));
        assert!(block.contains("\"name\": \"bash\""));
        assert!(
            !block.contains("\"name\": \"read\""),
            "read was filtered out before rendering, not merely never emitted"
        );
        assert!(
            !block.contains("\"name\": \"write\""),
            "write was filtered out before rendering, not merely never emitted"
        );
    }

    #[test]
    fn an_empty_allow_list_renders_zero_builtin_schemas() {
        // The fail-closed property: `builtin_tools: Some(vec![])` must starve
        // the schema block completely, not silently fall back to "all of
        // them" the way `None` does.
        let spec = crate::profile::ProfileSpec {
            display_name: None,
            logo: None,
            logo_scale: 1,
            accent: None,
            secondary: None,
            system_prompt: std::path::PathBuf::from("/unused"),
            builtin_tools: Some(Vec::new()),
            settings_json: None,
            warnings: Vec::new(),
            folder_context: false,
            agents_md: false,
            recommended_model: None,
            steering: None,
            grids: std::collections::BTreeMap::new(),
            verbs: None,
            prefix: None,
        };
        let specs: Vec<crate::engine::ToolSpec> = parse_builtin_tool_schemas()
            .into_iter()
            .filter(|s| spec.builtin_enabled(&s.name))
            .collect();
        assert!(
            specs.is_empty(),
            "an empty allow-list must admit no builtins"
        );
        let block = render_schema_block(&specs);
        assert_eq!(
            block, "### Available Tool Schemas\n\n",
            "the block is header-only with nothing after it"
        );
    }

    #[test]
    fn an_empty_allow_list_starves_the_composed_profile_prompt_too() {
        // Same fail-closed property as
        // `an_empty_allow_list_renders_zero_builtin_schemas`, but exercised
        // through `compose_profile_prompt` itself — the actual security-shaped
        // path a profile's prompt is built on — rather than through the
        // filter expression re-typed inline. A regression that dropped the
        // filter from the composer would slip past the sibling test but not
        // this one.
        let spec = crate::profile::ProfileSpec {
            display_name: None,
            logo: None,
            logo_scale: 1,
            accent: None,
            secondary: None,
            system_prompt: std::path::PathBuf::from("/unused"),
            builtin_tools: Some(Vec::new()),
            settings_json: None,
            warnings: Vec::new(),
            folder_context: false,
            agents_md: false,
            recommended_model: None,
            steering: None,
            grids: std::collections::BTreeMap::new(),
            verbs: None,
            prefix: None,
        };
        let text = "You are ChatBGT.\n".to_string();
        let (out, _trusted) = compose_profile_prompt(&text, &spec, true);
        assert!(
            out.contains("### Available Tool Schemas\n\n"),
            "the header is still emitted"
        );
        assert!(
            !out.contains("\"type\": \"function\""),
            "an empty allow-list must admit no builtin schema through the composer"
        );
    }

    fn allowing(tools: &[&str]) -> crate::profile::ProfileSpec {
        crate::profile::ProfileSpec {
            display_name: None,
            logo: None,
            logo_scale: 1,
            accent: None,
            secondary: None,
            system_prompt: std::path::PathBuf::from("/unused"),
            builtin_tools: Some(tools.iter().map(|t| (*t).to_string()).collect()),
            settings_json: None,
            warnings: Vec::new(),
            folder_context: false,
            agents_md: false,
            recommended_model: None,
            steering: None,
            grids: std::collections::BTreeMap::new(),
            verbs: None,
            prefix: None,
        }
    }

    #[test]
    fn the_trained_bash_schema_never_declares_suspend_model() {
        assert!(!build_tools_prompt_base(true).contains("suspend_model"));
        assert!(!build_tools_prompt(&[], true).contains("suspend_model"));
        assert!(!TOOLS_PROMPT_QWEN.contains("suspend_model"));
        let bash = parse_builtin_tool_schemas()
            .into_iter()
            .find(|s| s.name == "bash")
            .expect("bash is a trained tool");
        assert!(!bash.parameters.to_string().contains("suspend_model"));
    }

    #[test]
    fn the_suspend_note_rides_only_on_a_releasable_model_in_each_dialect() {
        for syntax in [ToolSyntax::Dsml, ToolSyntax::Dsml41] {
            let (off, _) = build_tools_prompt_parts_with_wasm(&[], &[], true, syntax, false);
            assert!(!off.contains("suspend_model"), "{syntax:?}");
            let (on, trusted) = build_tools_prompt_parts_with_wasm(&[], &[], true, syntax, true);
            assert!(on.contains(GPU_SUSPEND_NOTE), "{syntax:?}");
            assert!(
                on[..trusted].contains(GPU_SUSPEND_NOTE),
                "inside the trusted span"
            );
            assert!(on.starts_with(&off), "appended after everything else");
            let (again, _) = build_tools_prompt_parts_with_wasm(&[], &[], true, syntax, true);
            assert_eq!(on, again, "deterministic, so the fingerprint is stable");
        }
        let (v4, _) = build_tools_prompt_parts_with_wasm(&[], &[], true, ToolSyntax::Dsml, true);
        assert!(v4.ends_with(GPU_SUSPEND_EXAMPLE_DSML));
        let (v41, _) = build_tools_prompt_parts_with_wasm(&[], &[], true, ToolSyntax::Dsml41, true);
        assert!(v41.ends_with(&dsml41_tools_prompt(GPU_SUSPEND_EXAMPLE_DSML)));
        let (qwen_off, _) = build_qwen_tools_prompt_parts(None, &[], &[], false);
        assert!(!qwen_off.contains("suspend_model"));
        let (qwen, _) = build_qwen_tools_prompt_parts(None, &[], &[], true);
        assert!(qwen.contains(GPU_SUSPEND_NOTE));
        assert!(qwen.ends_with(GPU_SUSPEND_EXAMPLE_QWEN));
        assert!(!qwen.contains("｜DSML｜parameter name=\"suspend_model\""));
    }

    #[test]
    fn the_suspend_note_follows_a_profiles_bash_allow_list() {
        let text = format!("You are HAL.\n\n{TOOL_PROTOCOL_TOKEN}\n");
        let with = trusted_prose(
            Some((&text, &allowing(&["bash"]))),
            true,
            ToolSyntax::Dsml,
            true,
        );
        assert!(with.contains(GPU_SUSPEND_NOTE));
        let without = trusted_prose(
            Some((&text, &allowing(&["read"]))),
            true,
            ToolSyntax::Dsml,
            true,
        );
        assert!(!without.contains("suspend_model"));
        let (qwen, _) =
            build_qwen_tools_prompt_parts(Some((&text, &allowing(&["read"]))), &[], &[], true);
        assert!(!qwen.contains("suspend_model"));
    }

    #[test]
    fn a_qwen_profile_prompt_expands_the_token_to_the_fence_and_call_format() {
        let text = format!("You are HAL.\n\n{TOOL_PROTOCOL_TOKEN}\n\nBe brief.\n");
        let out = compose_qwen_profile_prompt(&text, &allowing(&["read", "glob"]), "");
        assert!(out.starts_with("You are HAL.\n\n# Tools\n"), "{out}");
        assert!(
            out.ends_with("before emitting <tool_call>.\n\nBe brief.\n"),
            "{out}"
        );
        let (fence, after) = out.split_once("</tools>").expect("one fence");
        assert!(
            fence.contains("{\"name\":\"read\","),
            "the verbatim Qwen line"
        );
        assert!(
            fence.contains("\"name\": \"glob\""),
            "the allowed native extra"
        );
        assert!(!fence.contains("\"name\":\"bash\""), "bash is not allowed");
        assert!(
            after.contains("<function=example_function_name>"),
            "{after}"
        );
        // plank's own prose is replaced, not kept beside the profile's.
        assert!(!out.contains("You are a coding agent"), "{out}");
        assert!(!out.contains("# Rules"), "{out}");
        assert!(!out.contains("# Working style"), "{out}");
    }

    #[test]
    fn a_qwen_profile_prompt_without_the_token_still_gets_its_schemas() {
        let out = compose_qwen_profile_prompt("You are HAL.", &allowing(&["read"]), "");
        assert!(out.starts_with("You are HAL.\n\n# Tools\n"), "{out}");
        assert!(out.ends_with("</tools>\n"), "{out}");
        assert!(out.contains("{\"name\":\"read\","), "{out}");
        assert!(
            !out.contains("<tool_call>"),
            "no call format without the token"
        );
    }

    #[test]
    fn a_qwen_profile_puts_mcp_schemas_inside_the_fence() {
        let text = format!("You are HAL.\n{TOOL_PROTOCOL_TOKEN}");
        let foreign = "\n{\"type\": \"function\", \"function\": {\"name\": \"mail_list\"}}\n";
        let out = compose_qwen_profile_prompt(&text, &allowing(&[]), foreign);
        let (fence, _) = out.split_once("</tools>").expect("one fence");
        assert!(fence.contains("mail_list"), "{out}");
        assert!(
            !fence.contains("\"name\":\"read\""),
            "an empty allow-list admits no builtin"
        );
    }

    #[test]
    fn the_qwen_builder_uses_the_profile_when_one_is_active() {
        let text = format!("You are HAL.\n{TOOL_PROTOCOL_TOKEN}");
        let spec = allowing(&["read"]);
        let (out, trusted) = build_qwen_tools_prompt_parts(Some((&text, &spec)), &[], &[], false);
        assert_eq!(trusted, 0, "the Qwen prompt has no trusted span");
        assert!(out.starts_with("You are HAL.\n# Tools\n"), "{out}");
        let (plain, _) = build_qwen_tools_prompt_parts(None, &[], &[], false);
        assert!(plain.starts_with("You are a coding agent"), "{plain}");
    }

    #[test]
    fn a_profile_allow_listing_native_extras_gets_exactly_those_in_its_schema_block() {
        // Finding 2: "builtin" means every dispatchable builtin, not just the
        // twelve the C reference parses out of the resource file. `glob` and
        // `ask` are native extras (`append_native_extra_schemas`), never in
        // `parse_builtin_tool_schemas`'s output, so this fails unless the
        // composer folds native extras into the filtered set too.
        let spec = crate::profile::ProfileSpec {
            display_name: None,
            logo: None,
            logo_scale: 1,
            accent: None,
            secondary: None,
            system_prompt: std::path::PathBuf::from("/unused"),
            builtin_tools: Some(vec!["glob".to_string(), "ask".to_string()]),
            settings_json: None,
            warnings: Vec::new(),
            folder_context: false,
            agents_md: false,
            recommended_model: None,
            steering: None,
            grids: std::collections::BTreeMap::new(),
            verbs: None,
            prefix: None,
        };
        let text = "You are ChatBGT.\n".to_string();
        let (out, _trusted) = compose_profile_prompt(&text, &spec, true);
        assert!(
            out.contains("\"name\": \"glob\""),
            "glob must be advertised"
        );
        assert!(out.contains("\"name\": \"ask\""), "ask must be advertised");
        let names: Vec<&str> = out
            .match_indices("\"name\": \"")
            .map(|(i, _)| {
                let rest = &out[i + "\"name\": \"".len()..];
                rest.split('"').next().unwrap_or("")
            })
            .collect();
        for name in &names {
            assert!(
                *name == "glob" || *name == "ask",
                "only the allow-listed tools may appear in the schema block, found {name}"
            );
        }
    }

    #[test]
    fn a_settings_gated_native_extra_stays_absent_even_when_allow_listed() {
        // recall/fanout/run_code are additionally gated by `tools.*`
        // settings; a profile allow-listing one must not resurrect it once
        // the setting has turned it off.
        let mut settings = crate::settings::Settings::default();
        settings.tools.recall = false;
        let _settings_guard = crate::settings::install_for_test(settings);
        let spec = crate::profile::ProfileSpec {
            display_name: None,
            logo: None,
            logo_scale: 1,
            accent: None,
            secondary: None,
            system_prompt: std::path::PathBuf::from("/unused"),
            builtin_tools: Some(vec!["recall".to_string()]),
            settings_json: None,
            warnings: Vec::new(),
            folder_context: false,
            agents_md: false,
            recommended_model: None,
            steering: None,
            grids: std::collections::BTreeMap::new(),
            verbs: None,
            prefix: None,
        };
        let text = "You are ChatBGT.\n".to_string();
        let (out, _trusted) = compose_profile_prompt(&text, &spec, true);
        assert!(
            !out.contains("\"name\": \"recall\""),
            "tools.recall = false must withhold recall even though the profile allow-lists it"
        );
    }

    // Regression test for the settings test-seam guard's `Drop`: libtest
    // spawns a fresh OS thread per test even under `--test-threads=1` (that
    // flag bounds concurrency, not thread reuse), so relying on scheduling
    // order across two `#[test]` functions to land on the same thread is not
    // reliable. Instead this drives both halves — install, then an explicit
    // drop — on the one thread running this test, which is exactly the
    // scenario `TestSettingsGuard` exists for.
    #[test]
    fn a_settings_guard_clears_the_override_on_drop() {
        assert!(
            crate::settings::active().tools.recall,
            "recall must be at its default before the override is installed"
        );
        let mut settings = crate::settings::Settings::default();
        settings.tools.recall = false;
        let guard = crate::settings::install_for_test(settings);
        assert!(
            !crate::settings::active().tools.recall,
            "the override must be visible while the guard is alive"
        );
        drop(guard);
        assert!(
            crate::settings::active().tools.recall,
            "dropping the guard must restore the previous (default) settings on this thread"
        );
    }

    #[test]
    fn the_schema_block_round_trips_through_the_builtin_parser() {
        let specs = parse_builtin_tool_schemas();
        assert!(!specs.is_empty(), "the C prompt carries schemas");
        let block = render_schema_block(&specs);
        let body = block.split_once('\n').expect("has a header line").1;
        let count = serde_json::Deserializer::from_str(body)
            .into_iter::<serde_json::Value>()
            .filter_map(Result::ok)
            .count();
        assert_eq!(
            count,
            specs.len(),
            "every spec round-trips as one JSON object"
        );
    }

    #[test]
    fn the_schema_block_matches_the_c_key_order_and_leaf_shape() {
        // Pins the hand-formatted shape byte-for-byte against the literal C
        // text in `resources/tools_prompt_after_edit.txt`: the
        // `### Available Tool Schemas` header through the closing brace and
        // blank line of the `google_search` example. The expected string is
        // sliced straight out of that file (not retyped) so this test pins
        // the real C bytes, including the space after every `:` and `,` in
        // the compact leaves (`{"type": "string"}`, `["query"]`), rather
        // than the emitter's own output. No deliberate difference remains:
        // this is a full byte match.
        let c_prompt = include_str!("resources/tools_prompt_after_edit.txt");
        let start = c_prompt
            .find("### Available Tool Schemas")
            .expect("C prompt has the schema header");
        let after_header = &c_prompt[start..];
        let end = after_header
            .find("\n}\n\n")
            .expect("google_search example closes with a blank line")
            + "\n}\n\n".len();
        let expected = &after_header[..end];

        let specs = vec![crate::engine::ToolSpec {
            name: "google_search".to_string(),
            description: "Search Google in a visible browser and return compact Markdown links."
                .to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"]
            }),
        }];
        let block = render_schema_block(&specs);
        assert_eq!(block, expected);
    }

    #[test]
    fn a_profile_prompt_replaces_the_base_and_keeps_generated_schemas() {
        let spec = crate::profile::ProfileSpec {
            display_name: None,
            logo: None,
            logo_scale: 1,
            accent: None,
            secondary: None,
            system_prompt: std::path::PathBuf::from("/unused"),
            builtin_tools: Some(vec!["bash".to_string()]),
            settings_json: None,
            warnings: Vec::new(),
            folder_context: false,
            agents_md: false,
            recommended_model: None,
            steering: None,
            grids: std::collections::BTreeMap::new(),
            verbs: None,
            prefix: None,
        };
        let text = format!("You are ChatBGT.\n\n{TOOL_PROTOCOL_TOKEN}\n");
        let (out, trusted) = compose_profile_prompt(&text, &spec, true);
        assert!(out.starts_with("You are ChatBGT."));
        assert!(!out.contains(TOOL_PROTOCOL_TOKEN), "the token is expanded");
        assert!(out.contains("｜DSML｜"), "the protocol fragment landed");
        assert!(out.contains("\"name\": \"bash\""));
        assert!(
            !out.contains("\"name\": \"read\""),
            "read is not allowed here"
        );
        assert_eq!(
            trusted,
            out.len(),
            "no MCP text yet, so all of it is trusted"
        );
    }

    /// A profile on a V4.1 model gets the same tag respelling as plank's own
    /// prompt: its expanded protocol and schema examples would otherwise
    /// teach the V4 tags to a model that parses the V4.1 ones.
    #[test]
    fn a_profile_prompt_is_respelled_for_dsml41() {
        let spec = crate::profile::ProfileSpec {
            display_name: None,
            logo: None,
            logo_scale: 1,
            accent: None,
            secondary: None,
            system_prompt: std::path::PathBuf::from("/unused"),
            builtin_tools: Some(vec!["bash".to_string()]),
            settings_json: None,
            warnings: Vec::new(),
            folder_context: false,
            agents_md: false,
            recommended_model: None,
            steering: None,
            grids: std::collections::BTreeMap::new(),
            verbs: None,
            prefix: None,
        };
        let text = format!("You are ChatBGT. Mind each parameter.\n\n{TOOL_PROTOCOL_TOKEN}\n");
        let v4 = trusted_prose(Some((&text, &spec)), true, ToolSyntax::Dsml, false);
        let v41 = trusted_prose(Some((&text, &spec)), true, ToolSyntax::Dsml41, false);
        assert!(v4.contains("tool_calls"), "the V4 protocol names its tags");
        assert_eq!(v41, dsml41_tools_prompt(&v4));
        assert!(v41.contains("<｜DSML｜ calls>"), "{v41}");
        assert!(!v41.contains("tool_calls"), "{v41}");
        assert!(
            v41.starts_with("You are ChatBGT. Mind each parameter."),
            "prose outside a tag is untouched"
        );
        assert!(
            v41.contains("\"name\": \"bash\""),
            "the schema block survives"
        );
    }

    #[test]
    fn a_profile_prompt_respects_parity_too() {
        let spec = crate::profile::ProfileSpec {
            display_name: None,
            logo: None,
            logo_scale: 1,
            accent: None,
            secondary: None,
            system_prompt: std::path::PathBuf::from("/unused"),
            builtin_tools: None,
            settings_json: None,
            warnings: Vec::new(),
            folder_context: false,
            agents_md: false,
            recommended_model: None,
            steering: None,
            grids: std::collections::BTreeMap::new(),
            verbs: None,
            prefix: None,
        };
        let text = TOOL_PROTOCOL_TOKEN.to_string();
        let (strict, _) = compose_profile_prompt(&text, &spec, true);
        let (permissive, _) = compose_profile_prompt(&text, &spec, false);
        assert!(strict.contains(IN_THINK_PROHIBITION));
        assert!(!permissive.contains(IN_THINK_PROHIBITION));
    }

    #[test]
    fn a_profile_prompt_without_the_token_gets_no_protocol_text() {
        let spec = crate::profile::ProfileSpec {
            display_name: None,
            logo: None,
            logo_scale: 1,
            accent: None,
            secondary: None,
            system_prompt: std::path::PathBuf::from("/unused"),
            builtin_tools: None,
            settings_json: None,
            warnings: Vec::new(),
            folder_context: false,
            agents_md: false,
            recommended_model: None,
            steering: None,
            grids: std::collections::BTreeMap::new(),
            verbs: None,
            prefix: None,
        };
        let (out, _) = compose_profile_prompt("Just prose.\n", &spec, true);
        assert!(out.starts_with("Just prose."));
        assert!(
            out.contains("### Available Tool Schemas"),
            "schemas are never optional"
        );
    }

    fn gemma_spec(
        name: &str,
        description: &str,
        parameters: serde_json::Value,
    ) -> crate::engine::ToolSpec {
        crate::engine::ToolSpec {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }

    /// Derived by hand from `format_function_declaration` and
    /// `format_parameters` in the model's own chat template: properties
    /// dict-sorted, each property's `description` first and `type` last, and
    /// `parameters` ordered `properties`, `required`, `type`.
    #[test]
    fn gemma_declarations_render_the_chat_templates_shape() {
        let spec = gemma_spec(
            "read",
            "Read a file",
            serde_json::json!({"type": "object", "properties": {"path": {"type": "string", "description": "file"}}, "required": ["path"]}),
        );
        assert_eq!(
            render_gemma_declarations(&[spec]),
            concat!(
                "<|tool>declaration:read{description:<|\"|>Read a file<|\"|>,",
                "parameters:{properties:{path:{description:<|\"|>file<|\"|>,type:<|\"|>STRING<|\"|>}},",
                "required:[<|\"|>path<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>",
            )
        );
    }

    /// The less common branches: an `enum`, an ARRAY's `items`, a property
    /// with no description, key sorting, a parameter-less tool, and the
    /// template's lack of any separator between two declarations.
    #[test]
    fn gemma_declarations_render_enums_arrays_and_empty_parameters() {
        let find = gemma_spec(
            "find",
            "Find things",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["literal", "regex"]},
                    "globs": {"type": "array", "description": "patterns", "items": {"type": "string"}},
                    "count": {"type": "integer"}
                },
                "required": ["mode"]
            }),
        );
        let compact = gemma_spec(
            "compact",
            "Summarize",
            serde_json::json!({"type": "object", "properties": {}}),
        );
        assert_eq!(
            render_gemma_declarations(&[find, compact]),
            concat!(
                "<|tool>declaration:find{description:<|\"|>Find things<|\"|>,parameters:{properties:{",
                "count:{type:<|\"|>INTEGER<|\"|>},",
                "globs:{description:<|\"|>patterns<|\"|>,items:{type:<|\"|>STRING<|\"|>},type:<|\"|>ARRAY<|\"|>},",
                "mode:{enum:[<|\"|>literal<|\"|>,<|\"|>regex<|\"|>],type:<|\"|>STRING<|\"|>}",
                "},required:[<|\"|>mode<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>",
                "<|tool>declaration:compact{description:<|\"|>Summarize<|\"|>,parameters:{type:<|\"|>OBJECT<|\"|>}}<tool|>",
            )
        );
    }

    #[test]
    fn the_gemma_prompt_declares_every_builtin_once_inside_the_trusted_span() {
        let (p, trusted) =
            build_tools_prompt_parts_with_wasm(&[], &[], true, ToolSyntax::Gemma, false);
        assert!(trusted > 0 && trusted <= p.len());
        let builtins: Vec<crate::engine::ToolSpec> = parse_builtin_tool_schemas()
            .into_iter()
            .chain(native_extra_specs(true))
            .chain(provider_tool_registry(&[]))
            .collect();
        for spec in builtins {
            let decl = format!("<|tool>declaration:{}{{", spec.name);
            assert_eq!(p.matches(&decl).count(), 1, "{} declared once", spec.name);
            assert!(p[..trusted].contains(&decl), "{} trusted", spec.name);
        }
        assert!(!p.contains("｜DSML｜"), "DSML leaked");
        assert!(!p.contains("<tool_call>"), "Qwen leaked");
        assert!(!p.contains("</think>"), "DeepSeek think tag leaked");
        assert!(!p.contains("stanza"), "DSML wording leaked");
        assert!(!p.contains("### Available Tool Schemas"));
        assert!(p.contains("# Working style"));
        assert!(p.contains("# Rules"));
        assert!(p.contains("[upto]"), "the editing guidance is kept");
        assert!(p.contains(GEMMA_IN_THINK_PROHIBITION));
        assert!(
            p.ends_with("<tool|>"),
            "declarations close the prompt, as in the template"
        );
    }

    #[test]
    fn the_gemma_prompt_drops_the_in_think_line_without_parity() {
        let (p, _) = build_tools_prompt_parts_with_wasm(&[], &[], false, ToolSyntax::Gemma, false);
        assert!(!p.contains(GEMMA_IN_THINK_PROHIBITION));
        assert!(!p.contains(IN_THINK_PROHIBITION));
    }

    #[test]
    fn gemma_mcp_and_wasm_declarations_sit_outside_the_trusted_span() {
        use crate::tools::mcp::{McpServer, McpTool};
        let rec = crate::tools::mcp_advert::AdvertRecord {
            server: "srv".to_string(),
            instructions: "Use srv wisely.".to_string(),
            tools: vec![McpTool {
                name: "probe".to_string(),
                description: "Probe <turn|> things".to_string(),
                schema_json: "{\"type\":\"object\",\"properties\":{\"q\":{\"type\":\"string\"}}}"
                    .to_string(),
                primary: true,
            }],
            resources: Vec::new(),
        };
        let servers = vec![McpServer::offline(&rec)];
        let wasm = crate::wasmreg::WasmTool {
            component: "comp".to_string(),
            name: "draw".to_string(),
            exposed: "draw".to_string(),
            description: "Draw".to_string(),
            schema: "{\"type\":\"object\",\"properties\":{}}".to_string(),
        };
        let (p, trusted) =
            build_tools_prompt_parts_with_wasm(&servers, &[&wasm], true, ToolSyntax::Gemma, false);
        let (plain, plain_trusted) =
            build_tools_prompt_parts_with_wasm(&[], &[], true, ToolSyntax::Gemma, false);
        assert_eq!(
            trusted, plain_trusted,
            "third-party text never widens the span"
        );
        assert_eq!(&p[..trusted], &plain[..plain_trusted]);
        let foreign = &p[trusted..];
        assert!(
            foreign.contains("<|tool>declaration:mcp__srv__probe{"),
            "{foreign}"
        );
        assert!(foreign.contains("<|tool>declaration:draw{"), "{foreign}");
        assert!(foreign.contains("Use srv wisely."), "{foreign}");
        let instructions = foreign.find("# MCP Server Instructions").unwrap();
        assert!(
            foreign.rfind("<tool|>").unwrap() < instructions,
            "declarations stay contiguous; prose follows them"
        );
    }

    #[test]
    fn a_gemma_profile_expands_the_token_to_the_tools_section() {
        let text = format!("You are HAL.\n\n{TOOL_PROTOCOL_TOKEN}\n\nBe brief.\n");
        let out = compose_gemma_profile_prompt(&text, &allowing(&["read", "glob"]), true);
        assert!(out.starts_with("You are HAL.\n\n# Tools\n"), "{out}");
        assert!(out.ends_with("<tool|>\n\nBe brief.\n"), "{out}");
        assert!(out.contains("<|tool>declaration:read{"));
        assert!(out.contains("<|tool>declaration:glob{"));
        assert!(
            !out.contains("<|tool>declaration:bash{"),
            "bash is not allowed"
        );
        assert!(!out.contains("You are a coding agent"), "{out}");
        assert!(!out.contains("# Working style"), "{out}");
    }

    #[test]
    fn a_gemma_profile_without_the_token_still_gets_its_declarations() {
        let out = compose_gemma_profile_prompt("You are HAL.\n", &allowing(&["read"]), true);
        assert_eq!(
            out,
            format!(
                "You are HAL.{}",
                render_gemma_declarations(
                    &parse_builtin_tool_schemas()
                        .into_iter()
                        .filter(|s| s.name == "read")
                        .collect::<Vec<_>>()
                )
            )
        );
    }

    #[test]
    fn the_gemma_suspend_note_uses_gemma_call_syntax() {
        let (off, _) = build_tools_prompt_parts_with_wasm(&[], &[], true, ToolSyntax::Gemma, false);
        assert!(!off.contains("suspend_model"));
        let (on, trusted) =
            build_tools_prompt_parts_with_wasm(&[], &[], true, ToolSyntax::Gemma, true);
        assert!(on[..trusted].contains(GPU_SUSPEND_NOTE));
        assert!(on.contains(GPU_SUSPEND_EXAMPLE_GEMMA));
        assert!(!on.contains("｜DSML｜"));
        let text = format!("You are HAL.\n\n{TOOL_PROTOCOL_TOKEN}\n");
        let (without, _) = build_gemma_tools_prompt_parts(
            Some((&text, &allowing(&["read"]))),
            &[],
            &[],
            true,
            true,
        );
        assert!(!without.contains("suspend_model"));
    }

    #[test]
    fn flint_function_json_matches_transformers_tojson() {
        let spec = crate::engine::ToolSpec {
            name: "read".into(),
            description: "Read a file — fast".into(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"]
            }),
        };
        // python3: json.dumps({"name": ..., "description": ..., "parameters": ...}, ensure_ascii=False)
        assert_eq!(
            flint_function_json(&spec),
            r#"{"name": "read", "description": "Read a file — fast", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}"#
        );
    }

    #[test]
    fn flint_json_escapes_like_python() {
        let spec = crate::engine::ToolSpec {
            name: "x".into(),
            description: "a \"q\" \\ b\n\tc\u{1}".into(),
            parameters: serde_json::json!({}),
        };
        assert_eq!(
            flint_function_json(&spec),
            r#"{"name": "x", "description": "a \"q\" \\ b\n\tc\u0001", "parameters": {}}"#
        );
    }

    /// The rest of Python's control escapes, and the characters it writes raw
    /// under `ensure_ascii=False` (`é`, U+2028, DEL). Expected string from
    /// `python3 -I -c 'import json;print(json.dumps({...},ensure_ascii=False))'`.
    #[test]
    fn flint_json_escapes_the_remaining_controls_like_python() {
        let spec = crate::engine::ToolSpec {
            name: "x".into(),
            description: "\u{8}\u{c}\r\u{1f} é\u{2028}\u{7f}".into(),
            parameters: serde_json::json!({"n": [1, 2.5, true, null], "b": false}),
        };
        assert_eq!(
            flint_function_json(&spec),
            "{\"name\": \"x\", \"description\": \"\\b\\f\\r\\u001f é\u{2028}\u{7f}\", \"parameters\": {\"n\": [1, 2.5, true, null], \"b\": false}}"
        );
    }

    /// `flint_function_json` writes keys in the schema's own order, which
    /// holds only while `serde_json`'s `preserve_order` is on (it arrives
    /// through feature unification). A build without it would sort keys and
    /// put `properties` before `type`.
    #[test]
    fn flint_json_keeps_schema_key_order() {
        let spec = crate::engine::ToolSpec {
            name: "x".into(),
            description: String::new(),
            parameters: serde_json::json!({"type": "object", "properties": {}}),
        };
        let line = flint_function_json(&spec);
        assert!(
            line.find("\"type\"").unwrap() < line.find("\"properties\"").unwrap(),
            "{line}"
        );
    }

    #[test]
    fn the_flint_prompt_fences_one_json_line_per_tool() {
        let (text, trusted) =
            build_tools_prompt_parts_with_wasm(&[], &[], true, ToolSyntax::Flint, false);
        let open = text.find(FLINT_TOOLS_OPEN).expect("fence open");
        let close = text.find(FLINT_TOOLS_CLOSE).expect("fence close");
        assert!(open < close && trusted <= text.len());
        let block = &text[open + FLINT_TOOLS_OPEN.len()..close];
        assert!(block.lines().count() >= 5);
        for line in block.lines() {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            assert!(
                v["name"].is_string() && v["parameters"].is_object(),
                "{line}"
            );
        }
        assert!(
            !text.contains("<|system|>"),
            "markers come from the template, not the prompt"
        );
    }

    /// Flint's prompt speaks its own dialect: no DSML or Gemma call syntax
    /// leaks in through the shared prose, and the anchored-edit example and
    /// the GPU note use `<arg_key>`/`<arg_value>`.
    #[test]
    fn the_flint_prompt_teaches_only_its_own_call_syntax() {
        let text = flint_tools_prompt_for_tests(true);
        assert!(!text.contains("DSML"), "DSML leaked into the Flint prompt");
        assert!(!text.contains("<|tool_call>"), "Gemma syntax leaked");
        assert!(text.contains(
            "<tool_call>edit<arg_key>path</arg_key><arg_value>/tmp/example.c</arg_value>"
        ));
        assert!(text.contains("<arg_key>suspend_model</arg_key><arg_value>true</arg_value>"));
        assert!(text.contains(FLINT_IN_THINK_LINE));
        assert!(text.contains(FLINT_NO_DRAFT_LINE));
    }

    /// The template's `flint_text` escape deletes `<think>` and `</think>`
    /// from the system section, so the guidance must name neither: what the
    /// model reads is exactly what plank wrote, in the default prompt and in
    /// a profile's `{{plank:tool-protocol}}` expansion alike.
    #[cfg(feature = "flint")]
    #[test]
    fn the_flint_in_think_guidance_survives_the_template_escape() {
        use flint_engine::template::escape;
        assert_eq!(escape(FLINT_IN_THINK_LINE), FLINT_IN_THINK_LINE);
        assert_eq!(escape(FLINT_NO_DRAFT_LINE), FLINT_NO_DRAFT_LINE);
        assert!(!FLINT_IN_THINK_LINE.contains("DSML"));
        for gpu in [false, true] {
            let text = flint_tools_prompt_for_tests(gpu);
            let prose = &text[..text.find(FLINT_TOOLS_OPEN).unwrap()];
            let seen = escape(prose);
            assert_eq!(seen, prose, "the escape changed the Flint prose");
            assert!(seen.contains(FLINT_IN_THINK_LINE), "{seen}");
            assert!(!seen.contains("with  first"), "{seen}");
        }
        let profile = compose_flint_profile_prompt(
            &format!("You are a profile.\n\n{TOOL_PROTOCOL_TOKEN}\n\nBe brief."),
            true,
        );
        assert_eq!(escape(&profile), profile);
        assert!(profile.contains(FLINT_IN_THINK_LINE), "{profile}");
    }

    #[test]
    fn the_flint_prompt_trusts_only_the_builtins() {
        let (text, trusted) =
            build_tools_prompt_parts_with_wasm(&[], &[], true, ToolSyntax::Flint, false);
        let close = text.find(FLINT_TOOLS_CLOSE).unwrap();
        // With no MCP or WASM tools the foreign part is empty: the trusted
        // span ends right before the closing fence.
        assert_eq!(trusted, close);
        assert!(text[..trusted].ends_with("}\n"));
    }

    #[test]
    fn edit_upto_defaults_on_for_flint() {
        assert!(edit_upto(ToolSyntax::Flint));
    }

    #[test]
    fn the_inkling_prompt_fences_its_tools_and_spells_no_other_dialect() {
        let (text, trusted) =
            build_tools_prompt_parts_with_wasm(&[], &[], true, ToolSyntax::Inkling, false);
        let open = text.find(INKLING_TOOLS_OPEN).expect("the fence opens");
        let close = text.find(INKLING_TOOLS_CLOSE).expect("the fence closes");
        assert!(open < close);
        assert!(trusted <= text.len());
        // every fenced line is one JSON object naming a function
        let body = &text[open + INKLING_TOOLS_OPEN.len()..close];
        let mut names = Vec::new();
        for line in body.lines().filter(|l| !l.is_empty()) {
            let v: serde_json::Value = serde_json::from_str(line).expect(line);
            let f = v.get("function").unwrap_or(&v);
            names.push(f["name"].as_str().expect("a name").to_string());
        }
        for tool in ["bash", "read", "edit", "write"] {
            assert!(names.iter().any(|n| n == tool), "{tool} in {names:?}");
        }
        // no tag syntax of another family reaches the model
        for foreign in [
            "<tool_call>",
            "<arg_key>",
            "DSML",
            "<|tool_call>",
            "<function=",
            "<think>",
        ] {
            assert!(!text.contains(foreign), "{foreign}");
        }
        // and no control token of its own, so nothing needs a trusted prefix
        assert!(!text.contains("<|"));
        assert!(
            text.contains("\"old\""),
            "the anchored edit example shows its arguments as JSON"
        );
    }

    /// The exact bytes the model reads for the three Inkling-specific texts.
    #[test]
    fn the_inkling_texts_are_byte_exact() {
        assert_eq!(
            inkling_syntax_reminder(),
            "Call a tool with your tool-call message: the tool's name, then one JSON object holding its arguments by name. Strings are JSON strings; numbers and booleans are not quoted.\n"
        );
        assert_eq!(INKLING_TOOLS_OPEN, "\n<!-- plank:inkling-tools -->\n");
        assert_eq!(INKLING_TOOLS_CLOSE, "\n<!-- /plank:inkling-tools -->");
        let text = build_tools_prompt_parts_with_wasm(&[], &[], true, ToolSyntax::Inkling, true).0;
        assert!(text.contains(concat!(
            "Example anchored edit:\n",
            "edit with arguments {\"path\": \"/tmp/example.c\", ",
            "\"old\": \"static int parse(void) {\\n    int ok = 0;\\n[upto]\\n    return ok;\\n}\", ",
            "\"new\": \"static int parse(void) {\\n    return parse_impl();\\n}\"}\n",
        )));
        assert!(text.contains(&format!(
            "{GPU_SUSPEND_NOTE}bash with arguments {{\"command\": \"$COMMAND\", \"suspend_model\": true}}\n"
        )));
        assert!(text.contains(&flint_guidance()));
    }

    /// `blob_family` reads the family from the engine's reported model name,
    /// so an Inkling engine's name must keep this prefix.
    #[test]
    fn an_inkling_model_name_selects_the_inkling_syntax() {
        for name in ["Inkling 2 Mini", "Inkling"] {
            assert_eq!(ToolSyntax::for_model_name(name), ToolSyntax::Inkling);
        }
    }

    #[test]
    fn inkling_keeps_the_upto_anchor_and_has_its_own_reminder() {
        assert!(edit_upto(ToolSyntax::Inkling));
        let r = inkling_syntax_reminder();
        assert!(r.contains("JSON") && !r.contains("<tool_call>") && !r.contains("<|"));
        let short = build_short_system_prompt_reminder(&[], ToolSyntax::Inkling);
        assert!(short.contains(r));
    }

    #[test]
    fn the_short_reminder_speaks_flint() {
        let r = build_short_system_prompt_reminder(&[], ToolSyntax::Flint);
        assert!(r.contains(flint_syntax_reminder()), "{r}");
        assert!(!r.contains("DSML"), "{r}");
    }
}
