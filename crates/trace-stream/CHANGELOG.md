# Changelog

## Unreleased (0.2.0)

- **Breaking:** Extracted shared tool-call types (`ToolArg`, `ToolCall`,
  `ParseState`, renamed from `DsmlState`) into `call.rs` and removed the
  `dsml` module (`DsmlParser`, `find_tool_start`, `TOOL_START_SCAN_HOLD`) and
  `ToolSyntax::{Dsml, Dsml41}` / `DsmlTags`.
- **Breaking:** `ToolSyntax::Qwen` is now the default `ToolSyntax` and the
  default dialect in `StreamRenderer::new` and `ToolSyntax::for_model_name`.

## 0.1.9

- Flint tool calls (`<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>`)
  parse and render, through `flint::FlintParser` and `ToolSyntax::Flint`. A
  key repeated with the same value is dropped (Flint ends some `edit` calls
  with their `path` again); one repeated with a different value is an error
  that names the argument.
- Flint and Qwen spell the opener the same, so a renderer built without a
  dialect reads `<tool_call>` as Qwen and reported a Flint call as
  "expected <function=...> in Qwen tool call". A consumer that cannot know
  the dialect, such as a debug console, opts in with
  `StreamRenderer::set_flint_sniffing(true)`: a stanza whose next bytes are
  not `<function=` then restarts as Flint over the same bytes.
- The `no-tool-error-log` feature keeps the renderer from appending to
  `~/.plank/tool-call-errors.log`, for a dependent's test builds (enable it
  from dev-dependencies; normal builds keep logging).

## 0.1.8

- Gemma 4 tool calls (`<|tool_call>call:NAME{key:<|"|>text<|"|>}<tool_call|>`)
  parse and render, through `gemma::GemmaParser` and `ToolSyntax::Gemma`.
  Only a renderer built for Gemma recognizes the opener, so a DSML or Qwen
  stream quoting it streams it as text. A consumer that cannot know the
  dialect, such as a debug console, opts in with
  `StreamRenderer::set_gemma_opener(true)` and then adopts a Gemma stanza at
  its opener, as it already adopts DSML and Qwen.
- A stanza whose inner tags lost the DSML marker now parses. Inside an opened
  `<｜DSML｜tool_calls>`, `<invoke name="…">`, `<parameter name="…">`,
  `</invoke>` and `</tool_calls>` are read as their marked forms, the
  spelling a model's markup decayed to after a reasoning stop. A bare
  `</parameter>` ends a value only when that parameter was itself opened
  bare, so a literal one inside a canonical value is still value text. A bare
  parameter with no `string` attribute is a string unless its value reads as
  a JSON literal.

## 0.1.7

- A `</think>` quoted in backticks inside a thought no longer ends it. Both
  `StreamRenderer` and `TokenRenderer` took the quoted tag for the control
  token, so it vanished and the rest of the thought rendered as answer text.
  Inline code spans are now tracked while thinking; a span ends at its line,
  so an unmatched backtick cannot hold the thought open past the real close.

## 0.1.6

- A `<think>` right after a Qwen `</tool_call>` is no longer split in two.
  The run stays open after a stanza in case another `<tool_call>` follows, and
  the `<th` it shares with that opener was swallowed into the closed stanza,
  leaving `ink>` as visible text in front of the thought. The renderer now
  settles the run before the first byte that cannot open another stanza.

## 0.1.5

- Qwen3.8's tool-call dialect (`<tool_call>` / `<function=…>` /
  `<parameter=…>`) is parsed and rendered as a banner, adopted from the
  stanza opener like the two DSML spellings, so a stream with no model name
  attached still renders it. Over-escaped HTML entities in Qwen arguments are
  decoded, and selecting the Qwen dialect no longer aborts the render.
- A write whose content streams before its path no longer prints `<file>`.

## 0.1.2

- A DSML error no longer freezes output permanently. `StreamRenderer` used to
  gate every later byte behind a `stream_error` that nothing ever cleared,
  which is correct only for a renderer scoped to a single generation pass. A
  renderer that outlives a pass -- one per connection, as a debug console
  keeps -- went dead at the first bad stanza and rendered nothing afterwards.
  Freezing is now opt-in via `StreamRenderer::set_freeze_on_error` and
  defaults to off; error reporting through `finished().error` is unchanged.

## 0.1.1

- Syntax highlighting now carries text styles in addition to color: keywords
  render **bold** and comments *italic*. Strings, numbers, and normal text are
  unchanged. Each highlighted run still resets with `\x1b[0m`, so terminals that
  ignore a style code fall back to color-only.

## 0.1.0

- Initial release: streaming renderer for model token streams with tool-call
  parsing, thinking-text split, and markdown/syntax highlighting to ANSI.
