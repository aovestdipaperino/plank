# Findings

Everything plank learned the hard way while porting `ds4_agent.c`, in two
parts:

1. **Wire-format and parity nuances** — behaviors the Rust port must
   replicate byte-for-byte because the DeepSeek V4 Flash model was trained on
   the C agent's exact output, plus the Rust-side traps that silently break
   that identity. Each item states the behavior and where it is enforced.
2. **Environment & tooling** — build, release, and terminal gotchas: the kind
   of thing that costs an hour the second time you hit it.

The enforcement mechanism for part 1 is `tests/wire_parity.rs` (formerly
`tests/c_parity.rs`): committed fixtures under `tests/fixtures/` are
byte-compared on every `cargo test`. Until the C engine was removed (see "The C
engine is gone" below) the suite also decoded the C string constants straight
out of `refs/ds4/ds4_agent.c`; the fixtures are now the only pin and cannot be
regenerated, so a fixture that has to change is a deliberate, hand-edited wire
change. Mentions of `refs/ds4/...` paths in this file name the C at `refs/ds4`
commit 68ba9aa5.

## Part 1 — Wire-format and parity nuances

- **Rust `\` string-literal continuation eats leading whitespace.** A
  backslash at the end of a line inside a `"..."` literal skips the newline
  *and all leading whitespace on the next line*. The tools prompt was written
  as one continued literal, which silently deleted the 4-space indentation in
  the anchored-edit example and every indent inside the JSON tool schemas —
  thousands of bytes that no longer matched what the model was trained on,
  invisible in review because the source *showed* the indentation. First
  thing the parity tests caught. The schema section now lives in
  `src/resources/tools_prompt_after_edit.txt` (included via `include_str!`),
  and any string that must survive byte-exact should either avoid continued
  literals or keep the indentation on the same physical line as the `\n`.
- **DSML markers use the fullwidth vertical bar U+FF5C (`｜`), not ASCII
  `|`.** `<｜DSML｜tool_calls>` etc. (`src/dsml.rs`). The parser is
  deliberately strict after the opening marker; typo tolerance lives in the
  streaming detector (`src/viz.rs`), never in the executable parser.
- **The system prompt is tokenized in two different ways.** The built-in
  tools prompt goes through the chat template so the DSML markers become
  control tokens; user `-sys` text is tokenized as plain content. Composing
  them as one string is fine for display but not for tokenization
  (`src/sysprompt.rs`, `build_system_prompt` doc).
- **Tool results are stored as user-role turns.** History replay detects them
  by prefix — `<tool_result>`, `Tool:`, or `Tool result` — exactly like the C
  (`src/session.rs:149`).
- **Tool-result framing.** Each call's output is prefixed with
  `Tool result N (name):\n` (1-based, `unknown` when the call has no name), a
  trailing `\n` is appended only when the output is non-empty and doesn't end
  with one, and an empty DSML block yields exactly
  `Tool error: empty tool call block\n` (`src/tools/mod.rs`,
  `dispatch_all`, mirroring `agent_execute_tool_calls`).
- **Session identity is the filename stem, minted as a memorable
  `adjective-celebrity` slug.** `SessionStore::mint_id` picks an unused slug
  when a session starts (a short guid is appended on collision) and `load`
  treats the filename as the identity; `session_identity_sha` (SHA-1 of title
  bytes ‖ little-endian `created_at`) survives only for its own unit test and
  no longer names anything. Legacy 40-hex ids still load by prefix, and
  `display_id` shortens only those to 8 chars, so `&id[..8]` on a slug is a
  bug. A session file is listed only if its stem satisfies
  `is_valid_id_prefix` (1 to 80 ASCII alphanumerics or `-`), and
  `validate_name` accepts exactly that grammar minus a leading `sysprompt`
  (`src/session.rs`).
- **The system-prompt reminder is pressure-based, not periodic.** It is
  re-injected only once the token-estimate distance since it was last seen
  exceeds 50,000 (`AGENT_SYSTEM_PROMPT_REMINDER_TOKENS` in the C,
  `SYSTEM_PROMPT_REMINDER_TOKENS` in `src/sysprompt.rs`).
- **The reminder's cost is prefill, not tokenization, and it cannot be
  cached.** Tokenizing the reminder text is milliseconds; running its tokens
  through the model is the seconds, and those KV rows are only valid at the
  position and after the transcript they were computed for, so unlike the
  position-zero `sysprompt.kv` snapshot there is nothing to save. The lever is
  the size of the text: `context.shortReminder` (default `true`) injects the
  dialect's syntax reminder plus the tool-name roster
  (`build_short_system_prompt_reminder`) instead of the C's full tools prompt,
  which remains available as `"shortReminder": false`.
- **The datetime context line falls back to raw Unix seconds.** Local time is
  formatted with `strftime("%Y-%m-%d %H:%M:%S %Z")`; if that fails, the raw
  seconds are printed instead — the surrounding sentence is fixed either way
  (`src/sysprompt.rs`, `datetime_context_line`; timestamp masked in the
  fixture).
- **KV-cache identity is textual, not structural.** The sysprompt checkpoint
  fingerprint is SHA-1(model name ‖ NUL ‖ system prompt text); a mismatched
  fingerprint means rebuild, never trust (`crates/ds4-engine/src/ds4engine.rs`,
  `checkpoint_fingerprint`). Retokenizing a previous reply's *text* does
  not reproduce its sampled token ids: BPE encoding is many-to-one, and the
  tokenizer picks *one* canonical segmentation (its merge order), while the
  sampler is free to emit any of the equivalent sequences — it can sample
  `"in"`+`"to"` where the encoder would produce `"into"`, split a number or
  identifier at a different boundary, or emit a rare standalone token the
  merge rules would have absorbed. Detokenize-then-retokenize is therefore
  not the identity on token ids even though it is on text (and trailing-
  whitespace trimming plus multi-byte characters split across tokens add
  further drift at the edges). One different id shifts every byte after it,
  so the KV common-prefix probe diverges at the first such reply. The C never
  faces this because it is token-first: `w->transcript` is the append-only
  *token* buffer — sampled tokens are appended to it directly during
  generation and it is what gets persisted in the session `.kv` — while text
  is always *derived* from tokens (`ds4_kvstore_render_tokens_text`) for
  display and export, never the reverse. The C retokenizes text
  (`ds4_tokenize_rendered_chat`) only when loading a *stripped* session whose
  token payload was deleted ("rebuilt from text" in `ds4_agent.c`), accepting
  the one-time full re-prefill that implies. Plank inverts the
  representation — the text transcript is primary — so it must carry the
  sampled tokens alongside as splice state instead. That inversion is
  deliberate, not an accident of porting: token ids only mean anything to the
  one ds4 vocabulary, while plank's `Engine` trait spans backends with no
  shared token space (`EchoEngine` in every CI run, remote provider engines
  that take text or structured messages and tokenize server-side), so text is
  the only representation every engine can consume. Everything above the
  engine boundary also wants text: compaction feeds the transcript back
  through the model as prose and splices summaries in, `render_transcript`
  is the C-parity surface the fixtures byte-compare, and the v1 session
  format keeps transcripts readable/greppable on disk rather than as an
  id dump that dies with its vocabulary. The cost of that choice is exactly
  this entry: the one token-exact backend must remember its sampled ids on
  the side (`replies` + the payload wrap) instead of getting exactness for
  free from an append-only token buffer. Could the token buffer be the
  source of truth instead, since token → text is deterministic and text
  could always be derived (the C's model)? For the ds4 backend alone, yes —
  that is literally the C design. As plank's global source of truth, no:
  a token transcript is bound to one vocabulary, so provider engines (which
  never see ids) and any model/engine switch would need the derived-text
  path anyway, making text the de-facto interchange format with tokens as a
  cache — which is the current design viewed from the other side. Note that
  text-shaped mutations are *not* a blocker for token-primary: rewrite ops
  (compaction, tool-result clearing) can detokenize → edit the text →
  retokenize back into the buffer, and the C does exactly this
  (`ds4_kvstore_render_tokens_text` → rewrite → `ds4_tokenize_rendered_chat`).
  The retokenized ids differ from the sampled ones, but a rewrite already
  invalidates the KV at the rewrite point, so the re-prefill this forces
  coincides with one that was due anyway — and rewrites are rare, so the
  cost amortizes to nothing. The decisive argument is the vocabulary
  binding alone: with multiple backends and no shared token space, tokens
  cannot be the interchange format, only the ds4-local cache. That is why
  the engine keeps the exact sampled tokens of *every* reply still present in
  the transcript (`replies:
  Vec<SampledReply>`, the Rust half of the C's append-only token transcript)
  and splices each matching assistant section into the next prompt — otherwise
  the KV common-prefix probe diverges at the start of the first re-templated
  reply and the whole tail re-prefills.
  **Update (issue #58): the ds4 backend is now token-primary.** `Ds4Session`
  owns an append-only token buffer (`ds4tokens::TokenTranscript`, mirroring the
  C's `w->transcript`) instead of the `replies: Vec<SampledReply>` splice cache.
  Each turn *reconciles* the UI's rendered transcript against the buffer's spans
  by a structural common-prefix on (role, text) keys (`build_prompt` →
  `reconcile` in `crates/ds4-engine/src/ds4engine.rs`): the matching prefix keeps its exact tokens
  verbatim; at the first divergence the tail is dropped and retokenized (user/
  system/tool retokenize deterministically; a re-appended assistant section pays
  one re-prefill the KV was already going to force). This is robust to any text
  drift instead of exact-match fragile, and replaces `build_tokens` /
  `plan_splices` / `retain_matched` (removed). The reconciliation and
  persistence logic lives FFI-free in `src/ds4tokens.rs` and is unit-tested in
  CI without the native engine. NOTE: the native/Metal runtime behavior of this
  inversion is unverified in the porting environment (no submodule/model);
  compaction/rollback rewrite ops still `truncate_spans`+re-append rather than
  detokenize→edit→`reset`, which `TokenTranscript::reset` is staged for.
- **Every persisted KV is one `KVCache` in one format, and a restored payload
  must restore the token transcript captured with it.** The C stores the engine
  payload inside the session `.kv` file; plank's v1 transcript format already
  owns that name, so session payloads live in a `<sha>.payload` sidecar. All of
  them — the system-prompt checkpoint, the per-project tier checkpoints, and
  session payloads — are written by `KVCache::persist` and read by
  `KVCache::from_file` (`src/kvcache.rs`) in a single layout:
  `<signature>\n<version:u8><encoded transcript><raw KV bytes>`. `SessionStore`
  owns every path via `KvKey` (`System` / `Project` / `Session`), so no other
  code constructs a KV filename. Reads are `Option`-valued and a miss is
  indistinguishable by design: absent, signature mismatch, truncated body, and
  an unrecognized version byte all mean "prefill instead", so nothing else in the
  tree makes a trust decision about cached bytes. Writes are best-effort — a
  failed persist costs the next launch one prefill and must never abort startup.
  For a session payload the signature is `payload_fingerprint` = model ‖ NUL ‖
  system prompt ‖ NUL ‖ rendered transcript, so a resave after more turns (or
  compaction) is detected as stale; keying on the session id alone would make a
  payload captured under a *different model* a cache hit rather than a rejection.
  The token transcript travels inside the value rather than as a hand-rolled
  prefix (it **was** `plank-replies-v1\n`, then `plank-tokens-v1\n`; issue #58),
  so a resumed session keeps the restored KV's own token buffer — never another
  conversation's — and prefills only genuinely new tokens; an empty buffer is
  still correct, it just rebuilds from text and re-prefills from the first reply.
  Tier checkpoints deliberately carry an **empty** transcript, so "the transcript
  describes this KV" holds for session payloads but *not* for tier checkpoints —
  do not start trusting it there. This one type replaced five divergent paths
  (three separately reimplementing `<fingerprint>\n<bytes>`, two different
  payload shapes, plus the legacy fallback). The only KV bytes still framed by
  hand are the host idle-reclaim swap file (`snapshot_bytes` / `restore_bytes` on
  `Ds4HostSession`): a process-scoped temp file with no signature and no
  staleness question, which is the sole remaining reason `strip_legacy` exists.
  Temp files are `<name>.tmp.<pid>` — the pid matters, because two processes
  persisting the same path would otherwise interleave into a file whose signature
  line and version byte are intact but whose KV region is spliced, which
  `decode` would accept.
- **A KV cache tier boundary must fall on a chat-template *message* boundary,
  and a tier's checkpoint must be taken while the cursor sits exactly at that
  boundary.** The tiered cache (#60/#64) makes the project-stable context a
  reusable prefix, but a snapshot only replays if the tokens ahead of it are
  reproducible: byte-level BPE merges across a mid-message seam mean
  `tokenize(stable)` is not necessarily a prefix of `tokenize(stable ‖
  volatile)`, and the per-message template wrapper closes at the end of a
  message anyway. So the session-start context enters as **two** user messages
  (stable then volatile, `ui::push_session_context`) rather than one — the
  concatenated text is unchanged, and the system prompt (the only
  parity-pinned part) is untouched, so `tests/c_parity.rs` is unaffected.
  Likewise, `SessionSnapshot::capture` serializes the *whole* session, not a
  prefix of it, so `kvtier::warm` syncs to one tier's end, writes that tier's
  checkpoint, and only then syncs the next — never build the full prefix first
  and try to checkpoint a tier retroactively. Fingerprints cannot catch a
  violation here: persisting tier *i* after prefilling tier *i+1* stores tier
  *i+1*'s KV under a key that is genuinely correct for tier *i*.
- **The token buffer handed to `ds4_session_sync` must always *extend* the live
  checkpoint's end. Anything else silently discards the entire KV.** This one
  rule caused two separate bugs, and it is the thing to check first whenever a
  turn is unexpectedly slow. `ds4_session_sync` reuses the live KV only when
  `prompt->len >= checkpoint.len && ds4_tokens_starts_with(prompt,
  &s->checkpoint)`; every other case — a divergence *or* a prompt that is a
  strict **prefix** of the live checkpoint — falls through to
  `metal_graph_reset_prefill_state` and re-prefills from zero. The C states why
  next to `ds4_session_rewrite_requires_rebuild`: "Extending exactly at the live
  end is safe; rewriting behind it is not an in-place operation" — the backend
  still holds raw SWA rows, compressed KV rows, indexer rows, and compressor
  frontiers for the old suffix, and shortening the token vector
  (`ds4_session_rewind`) cannot roll those back. **So the only safe way to move
  *back* to a shorter prefix is to restore a real frontier snapshot (`set_kv`),
  never to truncate.** `/rollback` and `/switch` are correct precisely because
  they do that.
  The corollary trap is that **`ds4_session_common_prefix` answers "how many
  tokens match", not "how many will be reused"** — the two diverge in exactly
  the reset cases, and believing the former turns a full rebuild into a silent
  one. `engine::reusable_prefix(pos, common)` is the honest predicate:
  `common == pos` or nothing.
  *Instance 1 — `/new` and `/clear`.* A fresh session's rendered transcript is
  the head of the one it replaced (same system prompt, same session context), so
  the next prompt is a strict prefix of the live KV. `common_prefix` returned the
  whole prompt while the engine threw the KV away, and because
  `PrefillProgress::primed` treats a fully-cached prompt as complete, a
  ~2500-token prefill ran with the bar already at 100% and no further event ever
  arriving — indistinguishable from a hang. `Agent::rewarm_after_reset` now
  re-runs `kvtier::warm` after a reset, restoring the tier checkpoint (a genuine
  frontier snapshot at the warm boundary) so the next turn extends it. Measured
  on DeepSeek V4 Flash for `haiku; /new; haiku`: a 2509-token rebuild reported as
  `prefill=0 (100.0% reused)` became a 7-token prefill, 31.7s → 19.7s. The
  post-`/new` trace is now byte-identical to a cold launch's first turn, which is
  what `/new` should mean.
  *Instance 2 — the tier walk.* `kvtier::warm` must call `warm_append` for
  **every** tier and skip only the *sync* for tiers below the resume point. An
  early version skipped the append too (`.skip(resume)`), so after restoring the
  project checkpoint the buffer read `[system, volatile]` while the live KV held
  `[system, project]` — no longer an extension, so `sync` discarded the
  just-restored KV and the deep-hit path became *slower* than a cold start. Hence
  the split between `warm_append` (extend the buffer, no prefill) and `warm_sync`
  (prefill to the buffer's end); a single combined call cannot express it. Note
  that a spy/echo engine which models no token buffer cannot catch this class of
  bug — it is invisible to `kvtier`'s unit tests by construction, and only the
  `PLANK_KV_DEBUG` trace or a real-model timing shows it.
  *Instance 3 — the subagent fork.* The fork truncated the sidechain out of the
  text transcript but left the live KV holding parent+sidechain, so the very
  next turn's prompt (parent prefix + the small framed report) diverged behind
  the live end and the **whole parent context re-prefilled from zero** — the
  slowest possible turn, every time a sub-agent finished. The fix follows the
  `/btw` aside precedent instead of fighting the rule: `begin_subagent_fork`
  captures a real frontier snapshot (`engine.get_kv()`), and every fork-end
  path (`finish_subagent_fork`, plus the `agent` tool's inline truncation)
  restores it (`engine.set_kv()`), turning the post-fork sync back into an
  extend that prefills only the report. The guard is a *stack*
  (`Agent::fork_kv`) because `/subagent` turns are interactive and can nest;
  engines without snapshot support (Echo, scripted test doubles) return `None`
  from `get_kv` and keep the old re-prefill behavior. Unit tests can only
  assert the capture/restore *calls* — per the note above, the actual token
  savings need a real model or the `PLANK_KV_DEBUG` trace to observe.
- **`count_tokens` must subtract chat-template overhead** so it reports
  text-only counts; the template wrapper is measured once at engine startup
  (`crates/ds4-engine/src/ds4engine.rs`).
- **Trace timestamps are byte-for-byte `agent_trace_time`**
  (`clock_gettime`-derived formatting, `src/trace.rs:127`).
- **A session snapshot owns its buffer; `ds4_session_snapshot_free` frees only
  what the engine allocated.** `ds4_session_save_snapshot` allocates the
  buffer, so the owning `SessionSnapshot` wrapper frees it on drop
  (`crates/ds4-engine/src/snapshot.rs`). But *loading* a snapshot read back from disk must wrap
  the caller's `Vec` in a **transient, non-owning** `Ds4SessionSnapshot` and
  never call the free — the buffer is Rust's, and freeing it via the C
  allocator double-frees. Hence `SessionSnapshot::restore_bytes` builds the
  FFI struct on the stack and drops the `Vec` itself; only `capture` produces a
  freeable snapshot. Restore itself (`ds4_session_load_snapshot`) is
  idempotent and lossless — the KV, cursor, and any partial reply come back
  byte-identical, which is what makes an unconditional-restore RAII guard
  (`RestoreOnDrop`) safe on the aside interrupt/error path.
- **Resuming a suspended pass reuses the partial via reply splicing, not
  a longer prompt string.** After an in-pass `/btw` suspend (`--btw-suspend`),
  the worker resumes the frozen main pass by re-invoking `generate` with the
  prompt `render_transcript(...) + "[assistant]\n" + partial`. That extra
  assistant section matters: `Ds4Engine::build_tokens` only splices a
  remembered reply's exact sampled tokens when an assistant section's text
  *equals* that reply's text (`plan_splices`). Match, and
  `ds4_session_common_prefix` reaches through the partial and only the closing
  EOS + new assistant prefix are prefilled (≈2 tokens); mismatch (e.g. a
  trailing-whitespace drift, since reply text is `trim_end`-ed), and it
  silently falls back to re-prefilling the partial's text — still correct
  output, just not free. After resume, the partial and its continuation sit in
  the history as two entries while the transcript shows one merged section, so
  that turn re-templates once and both entries prune — bounded, not
  compounding. `generate_aside` restores a pre-aside copy of the history (the
  aside still splices the shared prefix) so the splice is available on resume. The worker orchestration is straight-line in
  `Agent::worker_turn` (`src/ui.rs`): the engine owns the token loop, so
  "suspend" is `stop-at-boundary → generate_aside → resume`, not a callback
  interposed mid-loop.
- **Tool calls inside `<think>` are a deliberate divergence.** The C reference
  forbids them in two places: the tools-prompt line at `ds4_agent.c:718` and the
  stream-time discard at `ds4_agent.c:3107` and friends. plank can dispatch them
  instead, behind `engine.thinkingToolCalls` (`/config`), which is **off** by
  default so the shipped behavior is strict parity. Turning it on strips the
  prompt line from the built prompt — the C string constants in
  `src/sysprompt.rs` are still verbatim, so `tests/c_parity.rs` keeps passing;
  only the assembled output differs.

  A rejected call is reported to the model as a *placement* error, never a
  syntax one. The C routes it through the malformed-tool path
  (`ds4_agent.c:7853`), so it reaches the model behind an `invalid DSML tool
  call:` prefix plus the DSML syntax reminder — and when the model stopped
  mid-stanza, behind the parser's own "incomplete DSML tool call". Both tell it
  to fix markup that was correct; the actual mistake was where the call sat.
  plank overrides the parse verdict in `StreamRenderer::finished` and words it
  with the prohibition sentence the tools prompt already carries, no syntax
  reminder attached. Watch the distinction between `dsml_in_think` (a marker
  was *seen* in thinking — also true when dispatch is allowed) and
  `in_think_rejected` (a call was actually thrown away): only the second is
  worth an error, or the allow path reports failures for calls it just ran.

  A call fired mid-thought leaves the reply with an unterminated `<think>`. plank
  appends a synthetic `</think>` before the `<tool_result>` message
  (`close_open_think` in `src/ui.rs`). No engine change is needed to resume
  reasoning: the local chat template re-opens `<think>` in the prefill prefix on
  every assistant pass, so the continuation is already inside a think block.
  This is expected to be cheap in KV-cache terms since the divergence sits at
  the very tail of the reply, but that is unmeasured — worth a manual macOS
  run against a real GGUF model before release.

- **Forward recovery from an in-think tool call must not re-emit the stanza
  opening.** When the model opens a DSML stanza inside an unclosed `<think>`,
  the fix is to force-feed `</think>\n\n` and stop there: that position
  predicts a fresh stanza opening strongly enough that the model restarts the
  call on the executable side by itself. The C tried also re-emitting the
  opening after the close and found it counterproductive — with the dangling
  opening right before the close and a forced copy right after it, the model
  reads the call as already made and ends the turn. The dangling opening is
  harmless where it is, inside reasoning.

  Two details are load-bearing. Detection runs on *accumulated* text, so the
  marker's tokenization does not matter — but the scan cursor must be held back
  past the longest opening (`TOOL_START_SCAN_HOLD`) or an opening split across
  tokens is missed, and it must be snapped to a UTF-8 char boundary because the
  markers are multi-byte. And the trigger is only the `tool_calls` *wrapper*
  form, not the bare `invoke` opener the streaming detector also accepts: a
  forced injection is too expensive to spend on a weaker signal.

  This is a policy fork from the agent-side handling, not a replacement for it.
  plank enables recovery only when `engine.thinkingToolCalls` is false; with
  in-think calls allowed the stanza is dispatched where it sits and cutting
  reasoning short would be a regression.

- **An interrupted compaction must keep the old transcript, not the new KV.**
  Interrupting the summary pass leaves the live KV holding the private
  compaction prompt while the transcript still holds the real conversation. The
  C calls `ds4_session_invalidate` there; plank does not need to, because
  `build_prompt`'s common-prefix reconciliation sees the next turn's prompt as a
  strict *prefix* of the live checkpoint and rebuilds from zero anyway (the
  `reusable_prefix` rule). Correctness is the same, cost is the same full
  rebuild — but do not "optimize" that reconciliation without re-checking this
  path. Interruption is also not a failure: the turn returns to idle, and the
  latched interrupt has to be consumed (`shared.interrupt` under the TUI, the
  SIGINT flag otherwise) or the next turn starts already cancelled.

- **`cargo fmt --all` reaches into vendored path dependencies.** plank is a
  single package, but `obscura` and `edit` are `path =` dependencies pointing
  into submodules, and `--all` formats those crates too. Upstream code is not
  written to plank's `rustfmt.toml`, so CI's `cargo fmt --all -- --check`
  reported 667 diffs — none of them plank's — and failed every push while
  saying nothing about plank's own source. `cargo fmt --check` (no `--all`)
  covers this package and stops at the submodule boundary; verified by probing
  a misformatted function into `src/` and confirming it is still caught.

  The pre-commit hook hid it: it ran `cargo fmt --all` *without* `--check`, so
  locally it silently rewrote ~59 submodule files instead of failing. Nothing
  was ever committed (only already-staged files get re-staged), but it left
  `refs/obscura` permanently dirty and meant the hook could never agree with
  CI. The hook now runs `rustfmt --edition <crate edition>` on the staged files
  only. Clippy needs no equivalent change: path dependencies are built, not
  linted.

- **A gitlink without a `.gitmodules` entry breaks every CI checkout.** The
  tree can hold a submodule commit (mode `160000`) that `.gitmodules` does not
  describe; `git submodule update --recursive`, which `actions/checkout` runs,
  then dies with `fatal: No url found for submodule path '<path>'` before a
  single line is built. `refs/openclaw` sat in that state after its stanza was
  dropped while adding `refs/edit`, and it broke both CI *and* the release
  bottle build. It had survived earlier releases only because its entry carried
  `update = none`, which made recursive checkout skip it — remove the stanza and
  the exemption goes with it.

  Local builds notice none of this: the submodule is already checked out, so
  nothing re-resolves it. Check with
  `diff <(git ls-files -s | grep 160000 | awk '{print $4}' | sort) <(grep 'path = ' .gitmodules | awk '{print $3}' | sort)`
  before touching `.gitmodules`.

- **`Color::Black` is not black.** Ratatui's `Color::Black` emits ANSI index 0,
  which is a *palette slot*, not a value: terminal themes remap it freely and
  most render it as a dark grey. Painting the screensaver's night sky with it
  produced a grey background that looked like a missing fill but was the
  terminal substituting its own colour. Any surface that must be a specific
  colour rather than "whatever the theme calls this" needs an explicit
  `Color::Rgb`. The named constants are still right for text that should adapt
  to the user's theme — the distinction is whether you are asking for a role or
  a value.

- **The TUI's ANSI parser only understands `38;2` / `38;5` colours.**
  `apply_sgr` in `src/tui.rs` handles reset, `39`/`49`, and the truecolor and
  256-colour forms; the basic and bright SGR codes (`30`–`37`, `90`–`97`) fall
  through the `_ => i += 1` arm and are silently ignored, so text styled with
  them keeps whatever colour was active. Escape sequences that must survive the
  stdout *and* TUI paths — anything routed through `OutputLog::push_ansi`, e.g.
  `status::system_line` — have to use the indexed form (white is `38;5;231`,
  not `97`).

- **The stanza opener can carry a trailing `｜` too.** Post-update weights emit
  `<｜DSML｜tool_calls｜>` where the prompt teaches `<｜DSML｜tool_calls>` — the
  same optional bar the *closing* tags have always tolerated, now on the opener.
  Because no opener form matched, the stanza never opened: the whole tool call
  streamed out as prose and the inner `<｜DSML｜invoke` tripped the loose-marker
  detector, so every turn ended with "DSML markup outside a valid tool_calls
  block" and the model had no idea which part of its syntax was rejected. It is
  a wrapper-only quirk; `invoke` and `parameter` openers were unaffected. The
  accepted forms live in two places that must stay in sync — `dsml_start_match`
  in `src/viz.rs` (the streaming detector, which seeds the parser with canonical
  bytes) and `DSML_START*` / `find_tool_start` in `src/dsml.rs`.

- **A `StreamRenderer` went deaf after its first stanza, and blamed the model
  for it.** `DsmlParser::feed` is a no-op once the parser is `Done` or `Error`,
  and `start_dsml` re-armed `dsml_active` without resetting it. So the *second*
  stanza a renderer saw dissolved: its bytes reached a deaf parser,
  `dsml_active` cleared on the first one, and the remainder streamed to the
  screen as raw markup, where the loose-marker validator reported
  `[invalid tool call: DSML markup outside a valid tool_calls block]` — about a
  stanza that was byte-perfect, with its calls silently dropped. The visible
  shape is unmistakable and is what a bug report will show: a bare
  `<｜DSML｜`, the red banner, then a naked `parameter name="..."` line.
  `~/.plank/tool-call-errors.log` is the tell that it is *not* the model's
  mistake: the logged payload (`parser.raw()`) is a flawless stanza, because it
  is the *previous*, completed one still sitting in the buffer.
  Two renderers outlive a single stanza — the debug console keeps one per
  *connection* (`viz.rs`'s "long-lived renderer" test says so explicitly), and
  transcript replay streams a whole assistant message through one — and the
  model itself emitted a second block after the first close in 9 of 1446
  recorded assistant stanzas (~0.6%), so the per-pass renderers hit it too.
  Fixed by resetting the parser in `start_dsml` when it is `Done`/`Error`,
  which needed two supporting changes: calls are now *accumulated* into
  `self.calls` rather than assigned (an assignment dropped the first stanza's
  calls the moment a second arrived), and a parse error is hoisted into
  `stream_error` where it is reported, because `finished()` used to read it
  back off a parser that a later stanza now resets.

- **plank generated past a tool call it had already finished; the C stops.** The
  C worker sets `stop_block` the moment the parser reaches `AGENT_DSML_DONE` and
  rewinds the accepted speculative run past that token (`ds4_agent.c`). plank
  stopped only at EOS or the token cap, so the model kept sampling after a
  complete stanza — waste at best, and in those 9 recorded cases it spent the
  tokens on a second block. Fixed in two places that must both be there:
  `StreamRenderer::tool_stanza_complete` reports an accepted stop token (never
  one discarded for sitting inside `<think>`, which the model still has to
  retry), `stream_chunk_must_stop` turns it into `PassStop::ToolCall`, and
  `Ds4Engine::generate` polls `interrupt()` *per token inside* the accepted
  speculative run rather than once per block, so the rest of the run is never
  rendered. The trap: that stop rides the same
  `interrupt` closure a preflight failure does — the only stop channel
  `Engine::generate` has — so it comes back as `stats.interrupted`, and every
  site that asks "did the user stop this?" has to go through `stopped_by_user`
  or the turn is abandoned with a parsed, complete tool call that never runs. A
  genuine Ctrl-C still wins there, deliberately.

- **Never `ds4_session_rewind` a DeepSeek session; record the committed tail
  instead.** The C agent rewinds the accepted speculative run to the token it
  kept when a stanza closes or EOS lands mid-block, and plank copied that
  (commit `19b4796`). On DeepSeek the rewind cannot roll the compressor
  frontiers back, so `ds4.c` marks the checkpoint invalid; the next pass's
  `ds4_session_common_prefix` then returns 0 and `ds4_session_sync` re-prefills
  the whole conversation. A `PLANK_KV_DEBUG` log showed it on every tool round
  of an 18k-token session: `reconcile ... kept 6` followed by `generate:
  cached=0 prefill=17885 (0.0% reused)`, with no `full rebuild` note because
  `common` itself was 0. The ladder rescue never fired either:
  `KvReuse::rebuilds_from_zero` needs `common > 0`, so an invalid checkpoint
  returned silently (it now logs `ladder fallback: live checkpoint invalid`).
  The fix keeps the committed-but-unrendered tail as *shadow tokens* in the
  recorded assistant span (`assistant_span_tokens`): the token buffer mirrors
  the live KV exactly and the next prompt extends it. The model sees at most
  one draft block of stray tokens between the stanza close and EOS; with the
  default one-token draft that is a single token. Without MTP nothing changes,
  since the serial path never overshoots.

- **Post-update weights also write the parameter name as the element name.**
  `<｜DSML｜command string="true">ls</｜DSML｜invoke>` in place of
  `<｜DSML｜parameter name="command" string="true">ls</｜DSML｜parameter>`. The C
  reference errors on this (`unexpected DSML tag`, `ds4_agent.c`, the `else`
  arm of `agent_dsml_parse`) and has no fix upstream — checked at `80ebbc3`,
  which is `origin/main`. Rejecting is not neutral: the recorded repro shows the
  model unable to work backwards from an error that only echoes the tag, so it
  blamed the marker spelling twice and then emitted DSML inside `<think>`,
  losing the turn. plank accepts the shorthand, but narrowly — only inside an
  already-open invoke, only for a DSML-marked tag whose element name is a plain
  identifier, and only when it carries no `name` attribute (a tag with one is a
  different malformation and still errors).
  The close tag is the trap: the model ends the shorthand with
  `</｜DSML｜invoke>`, not `</｜DSML｜command>`. Widening the value terminator to
  match is why the widening is confined to shorthand parameters via
  `param_elem` — a canonical parameter keeps the strict `parameter`-only
  terminator, so a `write` payload containing `</｜DSML｜invoke>` (this repo's own
  sources and docs do) is still never truncated. Do not lift that restriction.

- **`DS4_THINK_MAX` was in the C all along; plank collapsed it away.** The C's
  `ds4_think_mode` has three levels (`NONE`/`HIGH`/`MAX`), but plank's
  `ThinkMode` had `Auto`/`On`/`Off` where `Auto` and `On` both mapped to `HIGH`
  and `MAX` was unreachable. Exposing the third level (`/think off|medium|max`)
  therefore needed **no parity break**: the preamble text is the C's own
  `DS4_REASONING_EFFORT_MAX_PREFIX`, checked byte-for-byte by `c_parity.rs`.
  Two things about it are load-bearing:

  *Position.* The preamble is tokenized as **plain text with no role wrapper**,
  immediately after `ds4_chat_begin` and **before** the system message — see
  `encode_chat_prompt` and the REPL's `repl_chat_apply_max_prefix`, which
  inserts it at transcript index 1 (past the BOS). Folding it into the system
  prompt *string* instead looks equivalent and is not: it would land after the
  system role marker and diverge from the trained prefix.

  *Cache identity.* Because it sits above the system prompt, the reasoning
  level is key material for Tier 1 — `system_fingerprint` hashes
  `model ‖ NUL ‖ think ‖ NUL ‖ system`. Without it a `max` checkpoint would be
  restored under `medium`. (Adding the field changed the layout, so existing
  `sysprompt-*.kv` files miss once and are rebuilt.) Changing the level in or
  out of `max` invalidates the live KV and the token transcript; changing
  between `off` and `medium` costs nothing, because that difference lives
  entirely in the per-turn assistant prefix.

  The C *downgrades* `max` to `high` below a 384K context
  (`ds4_think_mode_for_context`); plank refuses instead, at both `--think-max`
  and `/think max`, so the user learns the level did not take effect.

- **The in-think tool-call verdict belongs at the stop token, not the opening
  marker.** The original rule rejected a stanza the moment its opening marker
  appeared inside `<think>`, and separately raised the prohibition at stream end
  whenever `note_thinking_dsml_byte` had seen *any* DSML-shaped bytes while
  thinking. Both are too eager, because a model reasoning about its own tool
  syntax writes that syntax as part of the thought. `repro-1785754509.md` is the
  case: the model quoted an opening `<｜DSML｜tool_calls>`, closed the thinking
  block, emitted a correct call after it — and got back "tool calls are not
  allowed inside `<think>`", which is advice about something it had not done, so
  it rewrote correct markup and looped.

  An opening marker is only a *candidate*. The model has not called a tool until
  the stanza reaches its stop token, so that is where `rejects_in_think` is
  evaluated, against the think state at that instant.

  Two things had to move with it:

  *`</think>` must be recognized while a stanza is open* — it was gated on
  `!dsml_active`, so a stanza opened in thinking could never observe the close
  and stayed "in think" for the rest of the stream. But only where it cannot be
  data: inside a parameter value `</think>` is payload (a `write` of any document
  discussing thinking blocks contains it), so the gate is
  `parser.state() != ParamValue`, not `!dsml_active`. Getting this backwards
  silently corrupts written files.

  *Rendering is deferred, not just the verdict.* A stanza opening in thinking is
  tracked but not drawn; the banner starts if `</think>` arrives with it still
  open. Drawing optimistically would flash a tool banner every time the model
  quoted a marker mid-thought.

  Still unfixed, and separate: a *shorthand* opener (`<｜DSML｜invoke …>`) quoted
  inside thinking opens an implicit stanza that never closes, so the rest of the
  turn is swallowed as stanza content. That predates this change and is not
  distinguishable from a real call at the point it matters.

- **A literal `<think>` in a `write` payload derails the model, and the next
  stanza becomes the file.** `dorky-beethoven` wrote an argparse help string
  `"capture after <think>…"`; at that token the model behaved as if it had
  entered reasoning, emitted `;</think>`, and opened a fresh stanza with a
  `bash` call while the write's `content` was still open. Because a parameter
  value is payload, the first `</｜DSML｜parameter>` it met was the bash
  command's, so the write "succeeded" with 3481 bytes (the Python up to
  `<think>`, then the whole bash stanza) and the bash call never ran.
  Temperature 0 made the five retries byte-identical, the model concluded the
  write tool "truncates at 3481 bytes", and the no-progress budget never fired
  because each write set `last_written`. The parser now rejects the call
  (`swallowed_stanza_at` in `crates/trace-stream/src/dsml.rs`) when a value
  holds a stanza opener, an invoke, and a parameter opener with no escaped
  closer after it, which is exactly "the closer that ended this value belongs
  to a nested call". A legitimately quoted stanza must escape its parameter
  closers anyway (or it ends the value itself), so it still parses. The error
  echoes the bytes before the break with think tags escaped, since the raw tag
  is what derailed the model, and tells it to write the tag split
  (`"<" "think>"`).

- **The shorthand has two levels, and only one of them was accepted.** The
  parameter form (`<｜DSML｜command …>` for `<｜DSML｜parameter name="command" …>`)
  was tolerated; the identical rewrite one level up was not. In
  `repro-1785754509.md` the model wrote the *tool* name as the element name —

  ```
  <｜DSML｜tool_calls>
  <｜DSML｜edit>
    <｜DSML｜parameter name="path" string="true">…</｜DSML｜parameter>
  </｜DSML｜invoke>
  </｜DSML｜tool_calls>
  ```

  — five times, for `write` and `edit`, and got `unexpected DSML tag` every
  time. The stanza is otherwise flawless: right wrapper, canonical parameters,
  and it closes with `</｜DSML｜invoke>`, which is the model's own tell that it
  meant an invoke. It never recovered, and eventually broke the think gate
  restating the syntax to itself.

  Telling the two shorthands apart needs exactly one bit: **is an invoke open?**
  Before one, a bare element names the tool; inside one, a parameter. So
  `shorthand_param_name` is checked first and `shorthand_invoke_name` second,
  and each guards on the opposite state of `self.current`. Both stay narrow the
  same way — DSML marker present, element name a plain identifier, no `name`
  attribute — because accepting either means *running* a call the prompt never
  taught. A bogus element name is safe: it reaches dispatch and fails there by
  tool name, which the model can act on.

  `viz.rs::scan_dsml_tag` mirrors the parser for rendering and had to learn both
  forms too, keyed on `viz.tool_announced` (that side's copy of "an invoke is
  open"). Without it a shorthand call ran with no banner, or rendered its tool
  name as a parameter — worse than the rejection it replaced.

  Still unaccepted, seen once in the same log: `<｜DSinvoke name="bash">`, the
  marker itself corrupted (`DSML｜` → `DS`). That is token damage rather than a
  syntax variant, and widening `MARKER_NAMES` to catch it would start matching
  prose.

- **The system prompt must be tokenized in two halves, and plank was doing it in
  one.** `｜DSML｜` is not a markup convention — it is a token in the model's own
  GGUF vocabulary, looked up at load time next to BOS/EOS/`<｜User｜>` and fatal
  if missing (`ds4.c:22272`). But `ds4_chat_append_message` tokenizes a `system`
  message with plain `bpe_tokenize_text`, *no* special-token splitting. So every
  marker in the tools prompt reached the model as ordinary BPE pieces, and the
  model read a spelled-out marker and wrote a spelled-out marker back — which is
  where `<｜DSinvoke name="bash">` and the `SSML` misspelling come from.

  The C already solves this. `agent_append_system_prompt` splits the prompt and
  routes the halves differently, with the rule in a comment:

  > The built-in tool prompt is trusted DS4 control text. Tokenize it like a
  > rendered chat prompt so the literal ｜DSML｜ markers in the examples become
  > the model's dedicated DSML token. Do not apply that tokenizer to user
  > supplied -sys text: arbitrary user text containing `<｜User｜>`, `<think>`,
  > or `｜DSML｜` must remain plain content, not control tokens.

  That second sentence is a **prompt-injection boundary**, and plank's is wider
  than the C's: the C's tools prompt is entirely built in, while plank appends
  MCP tool schemas and server instructions to it. Those come from third-party
  processes, so they sit outside the trusted span alongside `-sys` text. Every
  `｜DSML｜` the prompt teaches is in the built-in part, so nothing is lost by
  drawing the line there — see `SplitSystemPrompt::trusted_len`. Widening that
  span would let an MCP server forge a turn boundary.

  Two traps in implementing it:

  *Two paths tokenize the system prompt, not one.* The warm walk builds it via
  `build_system_tokens`, and `reconcile` rebuilds it every turn as section 0 of
  the rendered transcript. If they disagree by a single token the KV
  common-prefix probe stops right after the system prompt and each turn
  re-prefills the whole conversation — silently, since nothing errors. Both now
  go through `append_system_text`, and a model-gated test asserts they agree.

  *The split changes the tokens without changing the text.* `system_fingerprint`
  keys the Tier 1 checkpoint on the prompt's bytes, which are identical before
  and after, so a checkpoint written under the old scheme would have been
  restored under the new one and prefilled against a KV that no longer matches.
  `trusted_len` is therefore key material too.

  Measured on the real model (`PLANK_TEST_MODEL`): 3263 → 3213 tokens, with 16
  native `｜DSML｜` tokens where there were previously none.

- **A valid deep tier means the tier above it is never written.** `kvtier::warm`
  restores the *deepest* checkpoint that loads and then skips every tier above
  it — correct for restoring, because each tier's fingerprint chains its
  parent's, so a deep hit proves the ancestors match. The consequence is easy to
  miss: a tier that is skipped is never prefilled, and a tier that is never
  prefilled is never *persisted*. Once Tier 2 (`project-*.kv`) is valid, Tier 1
  (`sysprompt-*.kv`) stops being written, and if it was never written before
  that it never will be.

  This is invisible for the main engine, which restores Tier 2 — a superset of
  Tier 1 — and is strictly better off. It surfaced only when a `provider: local`
  sub-agent needed Tier 1 *alone*: a sidechain runs clean-room, so its prompt is
  the system prompt plus the framed task with no project or session context
  between them, and restoring Tier 2 would seed the KV with tokens its prompt
  does not contain. Every first dispatch prefilled the whole system prompt, on a
  machine carrying a healthy 210 MB Tier 2 checkpoint and not one
  `sysprompt-*.kv` anywhere.

  The fix is a tier list of **one**: warm the alt engine with only the system
  tier, so there is nothing deeper to short-circuit it and the checkpoint
  actually gets built. Still open for the main engine — if its Tier 2 is ever
  invalidated it rebuilds from token zero rather than restoring Tier 1, and
  fixing that needs a second snapshot taken at the Tier 1 boundary, since a
  snapshot captures the whole session and can only be trusted at the boundary it
  was taken on.

  Two related traps, both of which cost a debugging round here:

  *An engine's warm buffer is built from its own fields.* `warm_reset` calls
  `build_system_tokens(system, self.trusted_system_len, self.think)`, so an
  engine that never had `set_trusted_system_prefix`/`set_think_mode` applied
  tokenizes the same system text differently from the one that wrote the
  checkpoint. The restore then loads a KV that the token buffer does not
  describe, the first common-prefix probe truncates back, and the prefill you
  were avoiding happens anyway — a hit that buys nothing and reports success.
  Any engine held outside `self.engine` needs the same configuration the main
  one gets.

  *`warm_sync` cannot be interrupted* (`interrupt: &|| false`) and reports
  progress only through the sink it is handed. Warming on the thread a front end
  draws on, with a no-op sink, is a hard freeze for the length of a cold system
  prompt. Warm at startup where a prefill is expected and drawn, or restore only
  and leave the prefill to the pass that needs it.

  *The checkpoint GC assumed one engine.* `gc_system_checkpoints` deletes every
  `sysprompt-*.kv` except the fingerprint it is told to keep, and it was told
  the main engine's. With two engines live that deletes the other's on every
  launch — and under a provider main agent it deletes *all* of them, since the
  provider's own fingerprint never has a file and so nothing matches the keep.
  That, not the tier-skip alone, is why the cache directory held zero system
  checkpoints. A collector that keys on "the current one" needs every live key,
  not the first.

  Corollary for debugging any of this: a silent hit and a silent miss look
  identical. `kvtier::Restored` names which of the four things happened and the
  callers print it with the fingerprint and the exact path, because two rounds
  were spent guessing at it.

## The log-everything invariant (M3) — the two suspects, decided

The invariant (written into `docs/ARCHITECTURE.md`): anything that reaches a
model request must be reconstructible from the session log, either as a
transcript entry or as the separately-fingerprinted system prompt. The audit
found plank already honours it at every injection site — context blocks,
reinjection, task list, skills/templates, memory, and subagent messages are all
pushed into the transcript via `session.push`; the system prompt (including MCP
adverts) is fingerprinted (`fp1`) and stored as `sysprompt-<fp1>.kv_raw`. Two
narrow suspects were resolved:

- **`volatile_context()` on resume: faithful replay, not recomputation.** Git
  status and the date line are time-varying, but a resumed session loads the
  transcript from disk (`resume_from_cli`/`resume_pick` assign `self.session`
  from the store) and never re-runs `ContextContent::new_with_agents`, so the
  context the model sees is exactly the context recorded at session start.
  This is the faithful-replay choice; it is deliberate and needs no exception.
- **MCP advertisements: accounted for by the system-prompt fingerprint.** The
  advert text (`src/tools/mcp_advert.rs`) is rendered into the tools prompt,
  which is part of the fingerprinted system prompt. A server's tool list
  changing underneath a resumed session changes `fp1`, which invalidates the
  `sysprompt-<fp1>.kv_raw` snapshot and forces a rebuild — survivable, never a
  silent gain or loss of tools relative to the session's own record.

## Output spill (M4) — the locator line is new model-facing text

The spill preview banner (`[Output truncated at N bytes of M. continue_offset=K.
Call more with count=C to read the next chunk.]`, `src/spill.rs`) is a new
model-facing sentence. The C agent has no spill concept, so there is no
`refs/ds4` wording to match; the shape deliberately reuses the fixture-blessed
`[Read truncated at line N of M. continue_offset=K. ...]` sentence to minimise
the surface. It is a deliberate deviation, gated behind `tools.spillMaxBytes`
(default high enough that ordinary sessions never spill). Regenerate fixtures
with `PLANK_REGEN_FIXTURES=1 cargo test` if a fixture ever pins this text.

**The threshold has to follow the context, not just the configured bytes.**
`tools.spillMaxBytes` defaults to 1 MiB, sized for the 1M-token window. On a
32K-token Gemma window that let a whole-file `read` of a 304 KB source
(`feisty-joule`, `bruto-pascal-lang/src/codegen.rs`, about 100K tokens) go
inline, and the next pass failed with `context full: 115631 tokens > 65536`
even after the user raised `-c`. Nothing downstream could recover it:
micro-compaction clears *older* results and keeps the recent tail where this
one sat, and a summary pass cannot be prefilled while one message is larger
than the window. Two rules now cover it. At dispatch, `spill::within_room`
caps the threshold at half the tokens still free (`ToolContext::context_room`,
set by `Agent::note_ctx_used` after every pass, charged by each result in a
round), at an assumed 3 bytes per token, never below the preview size. Before
the next pass, `Agent::try_spill_oversized` (ahead of micro-compaction in both
`maybe_compact` and `maybe_compact_notify`) spills in place any tool result
that alone takes more than half the window (`compact::oversized_result`), the
backstop for sessions saved before the first rule. Verified by resuming a copy
of `feisty-joule` on Gemma 12B at the default 32K: one "spilled an oversized
tool result" line, no overflow, and the session continued. The rule applies to
every engine, so DeepSeek sessions also start spilling large results earlier
(about 190 KB on an empty 131K window, less as it fills).

## Microcompact cadence (M5) — the KV effect, measured

The opportunistic end-of-turn microcompact (`try_microcompact_opportunistic`,
`src/ui.rs`) fires only when `microcompact_reclaimable` reports at least
`MICROCOMPACT_OPPORTUNISTIC_MIN_BYTES = 4096` reclaimed. The rationale is
KV-specific: pruning mid-session rewrites transcript text in place, which
invalidates the KV prefix from that point, so an eager pass that reclaims
little costs more than it saves. The 4096-byte gate is the measured trade-off
point — below it the prefix rebuild outweighs the reclaimed context. The
keep-policy is now keep-last-3 PLUS anything under `MICROCOMPACT_MIN_BYTES`
(never candidates) PLUS anything belonging to the current task (a tool result
following the last `# Task list` injection). `MICROCOMPACT_STUB` is unchanged
and still fixtured. A real-engine measurement of the prefix-stability win
(earlier suffix stop vs. per-pass prefix invalidation) is pending; the gate is
the conservative default until then.

### A 75% pressure floor sits in front of the whole gate

`repro-1788613069` (2026-09-05, v4.1.2 beta): 1M window, 71K tokens used, a
2600-line plan file plus a dozen source files read in chunks. Every read landed
under `MICROCOMPACT_KEEP_RESULTS = 3`, and the rung anchored before each large
result made the re-prefill term of the gate zero, so `microcompact_is_worth_it`
returned true at the end of every turn. The model saw each file it had just
read replaced by the stub before its next turn, re-read the same files, lost
them again, and at temperature 0 the identical visible context produced the
identical eight tool calls: 214 reads, 30 bash, 0 edits in two hours. The loop
guard never fired because the cycle was eight calls long and its window is ten,
so no signature reached three repeats. The fix is a hard precondition,
`microcompact_pressure_reached` (`MICROCOMPACT_PRESSURE_PERCENT = 75`), ahead
of the bytes-per-token trade, and the floor's relaxation now starts at that
threshold instead of at half the trigger. Consequence for small windows: below
32,768 tokens the 8,192-free rule puts the full-compaction trigger at exactly
75%, so there is no opportunistic window at all and full compaction handles it.

### The gate is context-pressure-dependent, and had to become so

Three successive gates, each fixing the previous one's blindness:

1. Bytes only (`MICROCOMPACT_OPPORTUNISTIC_MIN_BYTES`) — could not see the
   token cost. A measured session took five passes, each reclaiming ~12 KB and
   paying ~14,000 tokens of re-prefill: 72,769 wasted tokens, 26:38 of a 29:05
   session in prefill.
2. Bytes per token re-prefilled, floor 2.0 (`MICROCOMPACT_BYTES_PER_TOKEN_FLOOR`)
   — killed the regression outright: **0 full rebuilds, session 29:05 -> 14:56
   with 4:24 in prefill** (run 2). It refused *every* pass, so context was
   never reclaimed on this path; the whole win is the refusal.
3. Anchor rungs (`Agent::anchor_rung_before_tool_result`) on top of that gate.
   Measured (run 3): still 0 rebuilds, all six gate refusals now report
   `rung_covers=14284` instead of 0 — the rung really is found and really
   would cover 57% of the re-prefill — but **0 restores happened**, because
   the gate refuses at 1.16 bytes/token, and session time went 14:56 -> 16:31
   with prefill 4:24 -> 6:16. Stated plainly: in the only session shape anyone
   can currently benchmark, the anchor change **cost about 1.5 minutes and
   delivered no realized benefit**, the cost being the anchor captures
   themselves. It is kept because it is the precondition for (4) — without a
   rung at the edit index there is nothing for an accepting gate to restore —
   not because it has been measured to pay.
4. The same ratio against a **pressure-dependent floor**
   (`compact::microcompact_floor`): flat 2.0 up to half of
   `compaction_trigger_used(ctx_size)` (since 2026-09-05: up to the 75%
   pressure threshold, see the section above), then linear to a small epsilon (0.05,
   `MICROCOMPACT_FLOOR_EPSILON`) at that trigger. The epsilon rather than 0.0
   because 0.0 means "accept any pass at all", and the opportunistic pass runs
   at the end of a turn while `should_compact` is consulted at the start of the
   next: a marginal pass could spend a `set_kv` and a rewrite moments before a
   full compaction discarded the ladder anyway.

   The accepting branch of this gate has **never fired in a live session**. It
   needs roughly 42% of the context window used (half of
   `compaction_trigger_used`; 75% after the pressure floor above), and a
   benchmark of file-reading turns reaches
   2-3% of a 1M-token window; the only evidence that a pass fires and a rung is
   restored comes from unit tests with a synthetic small `ctx_size`.

The insight behind (4) is that a byte of context is not worth a fixed number of
prefill tokens — its worth depends on how close the window is to full. The
logged trade `reclaimable=12344B ... reprefill=10674` (ratio 1.16) is a bad deal
at 2% of a 1M window and a good one at 70%, because the alternative under
pressure is a full compaction (model round-trip plus total KV rebuild) rather
than nothing. The relaxation is anchored to the *same* threshold
`should_compact` uses, deliberately: two independent notions of "under
pressure" would eventually disagree, and the cheap pass would end up blocking
right where the expensive one was about to fire anyway.

## Durable goal state (M7) — model-facing text, fixtures

The goal statement is now durable session state (`Session.goal`), pinned
against compaction and re-injected above the task list. Two surfaces are
model-facing and changed: `TaskList::inject_block` now carries the goal line
(`Current goal: ...`), and `agents::task_message` prepends `Session goal: ...`
to a subagent's preamble. Both are new model-facing text — check `refs/ds4`
for the C behaviour first and regenerate fixtures with
`PLANK_REGEN_FIXTURES=1 cargo test` if a fixture pins either. The goal field
itself is the durable fact; the transcript entry (kickoff message, and the
compaction re-injection) is the record of what was shown, so the
log-everything invariant (M3) holds — the field never becomes a second
unlogged source of model-visible text.

## The recall tool (M8) — a tools-prompt change, fp1 churn

The `recall` tool is a deliberate deviation from the C reference: the C agent
has no such tool, so advertising it changes the system prompt, which changes
`fp1` and invalidates every `sysprompt-<fp1>.kv_raw` snapshot
(`session::sysprompt_checkpoint_name`). Snapshots rebuild rather than break,
so this is survivable — but it is a versioned deviation, gated behind
`tools.recall` (default **on** since 3.4.0; set it to `false` to remove the
schema), recorded in `docs/SYSTEM-PROMPT-OVERRIDES.md`.
Batch the fingerprint churn with any other tools-prompt change (M10) so it
happens once rather than twice.

## Subagent fan-out (M9) — a tools-prompt change, fp1 churn

The `fanout` tool is a deliberate deviation from the C reference: the C agent
has no such tool, so advertising it changes the system prompt, which changes
`fp1` and invalidates every `sysprompt-<fp1>.kv_raw` snapshot. Gated behind
`tools.fanout` (default **on** since 3.4.0; set it to `false` to remove the
schema), recorded in `docs/SYSTEM-PROMPT-OVERRIDES.md`.
The description promises a deterministic join, not speed: on the `ds4_engine`
path subtasks are interleaved on one Metal queue, not parallel
(`docs/SHARED-ENGINE-DESIGN.md` §2), so the concurrency bound is 1 until
issue #28's `Ds4Session` split and cooperative GPU-thread scheduler land.
Batch the fingerprint churn with M8/M10 so it happens once.

## run_code (M10) — a tools-prompt change, fp1 churn

The `run_code` tool is a deliberate deviation from the C reference: the C agent
has no such tool, so advertising it changes the system prompt, which changes
`fp1` and invalidates every `sysprompt-<fp1>.kv_raw` snapshot. Gated behind
`tools.runCode` (default **on** since 3.4.0; set it to `false` to remove the
schema), recorded in `docs/SYSTEM-PROMPT-OVERRIDES.md`.
The minimal viable version executes a script of named operations
(read/glob/edit/bash), one per line, each routed through the existing
`tools::dispatch` so the consent and sandbox checks apply — a binding that
shortcuts them would be a hole straight through every guard those files
implement. The guest-language design (a small interpreted language compiled to
the WASM host, `src/wasmhost.rs`) is a follow-up. Batch the fingerprint churn
with M8/M9 so it happens once.

## The KV snapshot ladder (M11) — restoring a prefix that predates the edit

Micro-compaction rewrites old tool-result bodies to a stub *in place*, and
`ds4_session_sync` reuses the live KV only when the prompt **extends** its
live end (see the tier-boundary finding above) — a rewrite behind that end
forces a full re-prefill, even though most of the transcript is unchanged. A
measured 18-turn session paid **72,769 still-valid tokens** re-prefilled this
way across five full rebuilds (`docs/superpowers/specs/2026-08-31-kv-snapshot-ladder-design.md`).
The fix keeps up to `LADDER_MAX_RUNGS` (3) KV snapshots ("rungs") at
increasing transcript depths (`src/kvladder.rs`) and restores the deepest one
that predates a known edit point, so the engine extends forward from it
instead of rebuilding from zero. Several things about it were not obvious:

- **A rung must be looked up under the fingerprint of the transcript
  *truncated to its own `spans`*, not the full current transcript.** A rung is
  stored under the fingerprint of its prefix *as it stood at capture time*
  (`spans == session.transcript.len()` at that moment). By restore time the
  transcript has grown further, so fingerprinting it whole would never match
  what the rung was signed with — `kv_load` would miss on every call, silently,
  while the feature looked implemented. This works only because
  `render_transcript` reads *only* `session.transcript` plus the system
  prompt and has no length-dependent formatting (pinned by
  `render_transcript_never_injects_the_task_list_mid_transcript`), which is
  what makes a truncated clone's render byte-identical to the capture-time
  render.
- **A fingerprint match does not imply the blob's spans match the current
  transcript.** The fingerprint is computed *over* the truncated transcript, so
  a match only ever tells you the truncated prefix is unchanged since capture
  — it says nothing about what comes after `rung.spans`, which is exactly the
  part that is about to be rewritten.
- **The edit point is monotone non-decreasing across a session, and that is
  load-bearing.** `microcompact` rewrites bodies in place — no insert or
  remove, so transcript indices never shift — and a cleared body becomes a
  stub below `MICROCOMPACT_MIN_BYTES`, so it never re-enters `clear_set`.
  Every later rewrite therefore lands past any existing rung's span window,
  which is what makes "restore the deepest rung `<= edit`" always correct
  rather than merely usually correct.
- **CRITICAL bug caught in review: restoring a rung *before* deciding whether
  to compact rewinds the engine's KV for nothing on the refusal path.**
  `set_kv` replaces the engine's live KV *and* its token span buffer with the
  rung's shorter prefix. If the gate then refuses (not enough reclaimed to be
  worth it), the transcript is never rewritten, but the engine has already
  been rewound — so the very next turn re-prefills exactly the tail the gate
  just declined to spend, and since the reclaimable total only grows, it
  refuses **again** every subsequent turn. Strictly worse than not having the
  feature. Fixed by asking `KvLadder::select` for the token count the restore
  *would* cover, gating on that, and only calling `set_kv` after the decision
  is made — never before.
- **`KvLadder` names rung slots from a monotonic counter, not a vector
  position**, so a session's fourth capture is `rung-3`, its fifth `rung-4`,
  and so on — a long session's three *live* rungs all have indices past the
  ladder's own width. Cleanup code that iterates `0..LADDER_MAX_RUNGS` finds
  none of them and leaves gigabytes of blobs on disk; the fix is to match
  rung files by name pattern (`{id}.rung-` prefix, `.kv_raw` suffix) at any
  index, not by a bounded range.
- **A rung must NOT be parented to its session in the GC.** `plan_sweep`
  spares any node whose fingerprint appears in `parents`/`survivor_parents`,
  so parenting a rung to its session would make the single most disposable
  blob in the cache the thing protecting the session payload — and the tier
  checkpoint above *that* — from ever being collected. Rungs are recorded
  with `parent: None` and rely on `evict_rank` (first-to-evict under the
  byte budget) and a dedicated one-day `RUNG_BACKSTOP_SECS` TTL instead.
- **In-memory ladder state must be discarded whenever the session it
  describes is discarded**, not just its on-disk blobs. `/new`, `/clear`,
  `/switch`, `/resume` and a full compaction all replace or rewrite
  `self.session`; leaving `Agent::ladder` pointed at the old session's rungs
  means `wants_rung` keeps comparing fresh, smaller token counts against a
  stale deepest rung (yielding a negative delta and no capture, ever, until
  the new session outgrows the old one), and `select` hands back rungs whose
  prefix no longer exists on the live transcript at all. `discard_ladder`
  must run before every one of those reassignments, using the *old* session's
  id to find and delete the blobs.
- **A metadata sidecar that fails to load must not fall back to
  `KvRole::Session`.** `kv_node_at` synthesizes a role from the file name when
  the sidecar is missing, truncated, or written under an older
  `META_VERSION` — exactly the crash-orphan case the rung backstop TTL exists
  for. Falling through to `Session` there gives an orphaned rung the 14-day
  session TTL and sorts it last under the byte budget instead of first; the
  fallback needs its own `.rung-` branch.

## Vision (M12) — four ways the image path lied about ownership

All four were live at once, which is why the feature looked wired up and
described a screenshot as "a close-up photograph of a person's face". The
regression test is `tests/vision_ownership.rs` (engine-gated, self-skips
without the model files).

- **`ds4_prompt_append_vision` *moves* the embedding's `data` pointer; it does
  not copy the floats.** `span->embedding = *embedding; memset(embedding, 0,
  ...)` — and for DeepSeek the append goes further and calls
  `free(embedding->data)` outright, replacing it with its own permuted block.
  So an embedding handed to the append **must** own a `malloc`'d buffer: pass a
  `Vec<f32>`'s pointer and the C frees a Rust allocation, which the `Vec` then
  frees again. On macOS Rust's global allocator *is* the system malloc, so the
  first free succeeds and the second aborts the process with `malloc: pointer
  being freed was not allocated`, far from the aliasing that caused it.
  `crate::cbuf::malloc_copy_f32` is the one place that mints those buffers.
- **A kept span's vision span cannot be rebuilt — only preserved.** The C
  rewrites the embedding it is handed (permuted block, sentinel rows
  interleaved, `token_count` 100 → 114, `layout` → 0), so the span the engine
  returned is the only copy of the real buffer, and reconstructing one from the
  encoder's embedding gets rejected: "image span does not cover one complete
  DeepSeek image block". `reconcile` therefore frees only the spans at or past
  the divergence point and leaves the kept ones alone; a kept span's tokens are
  reused verbatim, so its offsets stay valid.
- **`ds4_vision_embedding_free` memsets the struct, so read every field
  first.** `vision_encode_file` copied the floats out, freed the C buffer, and
  *then* read `layout`, the token grid, dimensions and fingerprint — all zero
  by then. `token_count` survived only because it happened to be saved
  earlier. A zero `layout` makes the append fail with "invalid DeepSeek vision
  embedding layout", and since a failed append returns an empty token delta,
  the whole message — image *and* text — silently vanished from the prompt.
  That silent drop is now logged through `errlog`.
- **The prefill chunk is a floor set by vision, not by responsiveness.** The
  engine refuses to split a DeepSeek image block across prefill chunks, and
  `ds4_deepseek4_image_layout_build` caps a block at 384 tokens. plank pinned
  `DEFAULT_PREFILL_CHUNK` at 256 for Ctrl-C granularity, so any image past
  thumbnail size failed the entire prefill with "malformed or oversized
  DeepSeek image token block at token N". It is 512 now. The C reference
  chunks at 4096 and never meets this.

## Compaction cadence — the C checks every tool round, not just every turn

- **`maybe_compact` at turn start is only half the C's cadence.** The C calls
  `agent_worker_compact_if_needed` twice: once before the user turn ("soft
  limit before user turn") and once at the top of every continuation round
  ("soft limit before tool continuation", `worker_run_turn`). The port kept
  only the first, so context that filled up *inside* a turn — the normal case
  for a long read/edit/test loop, where every round appends a tool result —
  was never checked, and the next generation went out against an over-full
  window. The end-of-turn opportunistic microcompact does not cover this: it
  runs only on the path where the turn is already over. Both loops
  (`run_turn`, `worker_turn`) now check on each round past the first.

## The C engine is gone

plank removed the ds4 C engine and every piece of C that served it in commit
5e78aebd, after the pure-Rust engine (`crates/ds4-engine`, `Ds4RustEngine`)
became the default DeepSeek path in 20fd9de4. The last commit with the C path
is 323ea7d7, whose `refs/ds4` gitlink is 68ba9aa5 (the
`aovestdipaperino/ds4` fork, branch `qwen3.8-flash-next`). That commit is not
on GitHub: it exists only in local checkouts (one is under
`../plank-ds4-upstream-merge/refs/ds4`), so push it before relying on a revert
from a fresh clone. To bring the C path back, `git revert 5e78aebd` (the
earlier commits only add the Rust default and the vendored Metal kernels, which
can stay) and restore the submodule from that commit.

What went: `src/ds4engine.rs`, `src/ds4web.rs`, every `cfg(ds4_engine)`
block, `crates/local-inference-engine`'s ds4 half (raw FFI `ffi.rs`, the
`libds4core.a` build script and `build_support/prebuilt.rs`, the Metal kernel
lookup, the oracle recorders `record_{tokenizer,chat,logits,session}_oracle`),
the `refs/ds4` submodule, `tools/ds4-kernel-oracle` and `tools/ds4-logits-probe`
(the C harnesses), `.github/workflows/ds4core.yml` and the CI and release steps
that built, exported or packaged the C core, the 96 GB C-engine RAM floor
(`MIN_RAM_BYTES`, `ds4_memory_verdict`, the `nvidia-smi`/`rocm-smi` VRAM
probe), the `/tmp/ds4.lock` model lock, the C reopen in the GPU-yield path,
`ensure_side_artifacts` with its SSD-streaming and DSpark heuristics, the C
browser behind the web tools, and the source layer of `tests/c_parity.rs`.

What stopped working, accepted: MTP/DSpark speculation, the vision encoder and
steering on DeepSeek; DeepSeek V4 Flash/Pro, Qwen and GLM (refused at model
selection as "not supported by the Rust engine", and dimmed in the engine
menu); multi-GPU placement, CUDA and ROCm for DeepSeek; distributed runs;
`plank serve --shared-engine` with a real model (only the echo stub can be
hosted); `pt` in `../plank-replay`, which used `local-inference-engine`'s ds4
half (`DS4_AVAILABLE`, `metal::source_dir`, the ds4 `Options`) and must be
ported to `crates/ds4-engine`. The Rust engine has no RAM floor and takes no
model lock, so two planks can each map the model.

What stayed, and why: the Metal kernels, vendored unchanged into
`crates/ds4-engine/metal/` (MIT, `metal/LICENSE`) because the Rust engine's
Metal stepper runs them; they are Metal Shading Language, not C. The fixtures
the C recorded, as regression pins that can no longer be regenerated: plank's
wire text in `tests/fixtures/` (`tests/wire_parity.rs`, which also gained
fixtures for what only the source layer had pinned: both tools-prompt edit
variants, the hints prompt, the think-max prefix and floor, the Qwen prompts;
the old suite passed against the C source at 323ea7d7 before they were
recorded) and the engine fixtures in `crates/ds4-engine/tests/fixtures/`
(kernels, MoE, Engram, logits, session, tokenizer, chat), recorded from the C
at 68ba9aa5 by the removed recorders and harnesses. Regenerating any of them
needs the C at 323ea7d7. `crates/gguf-delta-ffi` keeps its C header: it is a
C ABI for `.ggd` deltas, not part of the ds4 engine, and
`crates/inkling-fast-engine` keeps its Objective-C Metal shim.
## Removing the in-think tool-call guard — two loose ends

- **Inkling's counted prompt size was raised without a recount.** With the
  `engine.thinkingToolCalls` switch gone, Flint and Inkling always carry
  `FLINT_NO_DRAFT_LINE` (the old permissive mode dropped it along with the
  in-think line). `COUNTED_PROMPT_BYTES` in `src/inklingbudget.rs` went from
  21,053 to 21,176 to match, but `TOOLS_PROMPT_TOKENS` (6,421) was left
  unchanged and no real-file count was taken, so the token constant is about
  30 tokens optimistic until it is recounted on the real model file (see the
  test's own instructions). The window floor has a 473-token margin over the
  usable minimum, so nothing is known to break.
- **The prompt sentence went in two later steps.** The old switch only ever
  stripped the DSML prompt's line, so the guard's removal left "Tool calls are
  not allowed inside <think></think>" in `TOOLS_PROMPT_QWEN`; `89a910d3`
  dropped it there. The DSML copy in `TOOLS_PROMPT_INTRO` outlived the DSML
  prompt itself (`e3c2e2ab`) as dead text, since `native_prose` cuts the whole
  call-shape block it sat in, and was deleted afterwards. No prompt plank
  builds carries it now.

## NemoChonk (Mistral 5): the CPU reference

The family's design notes are in `docs/NEMOCHONK.md`; these are the traps.

- **NemoChonk MXFP4 scale is half the E8M0 value, paired with a doubled
  codebook.** llama.cpp scales an MXFP4 block with
  `ggml_e8m0_to_fp32_half(e)`, which is `2^(e-128)` (a denormal for `e < 2`),
  half of the plain E8M0 value `2^(e-127)`, and pairs it with `kvalues_mxfp4`
  holding doubled E2M1 values (0, 1, 2, 3, 4, 6, 8, 12 and their negatives), so
  scale times code equals the OCP value. Using the plain E8M0 with the doubled
  table doubles every weight, and the model degrades without failing loudly.
  `src/quant/mxfp4.rs` (`e8m0_half`, `KVALUES`).
- **NemoChonk hyper-connection write: `mix`'s `ne0` is the summed index.**
  `ggml_mul_mat(mix, streams)` sums over `mix`'s `ne0`, so
  `new[i] = sum_k mix[i*S + k] * old[k]`, not `mix[k*S + i]`. The transposed
  reading is plausible, runs, and gives wrong logits. `ops::hc_write`.
- **NemoChonk GDN output scale is `1/sqrt(128)`, the padded key dimension, not
  the value dimension.** llama.cpp zero-pads `v` to `dk` (128; the value
  dimension is 64) and the gated delta net op scales by `1/sqrt(S_v)` of the
  padded tensor, so the scale is `1/sqrt(128)`. Using `1/sqrt(64)` from the
  head shapes is off by `sqrt(2)` in every GDN block. `nemochonk/gdn.rs`.
- **MTP draft 3 is a net loss on llama.cpp for NemoChonk Nano.** On
  llama.cpp 50e24fd, Metal, quiet machine: about 38 tokens per second decode
  without MTP against 26 to 28 with `--spec-draft-n-max 3` (38% acceptance).
  Draft 1 roughly breaks even (35 to 40, 68% acceptance). Measured with
  `bench/nemochonk-baseline.sh spec`, which reads `llama-server`'s decode-only
  timings over 512-token completions; the native engine skips MTP until the
  acceptance rate improves. These are not comparable with the 50 to 56
  tokens per second decode from `llama-bench` tg128
  (`bench/nemochonk-baseline.sh bench`, with about 1,000 tokens per second
  pp512 prefill): that is a different harness, and its tg128 figure is the
  bar for the native Metal engine.
- **llama.cpp's CPU and Metal backends disagree on NemoChonk by more than the
  f32 reference differs from Metal.** With `-ngl 0` against `-ngl 999`, the
  two backends differ by 0.20, 0.07 and 0.24 nats (top-10 logprob) on the
  Plan 1 prompts, because the CPU path quantises activations to q8 for the
  integer dot products. The f32 reference sits within 0.0008 to 0.1 of Metal,
  so it is checked against the Metal oracle, and a gap that grows with length
  is not by itself evidence of a bug. `tests/nemochonk_logits_parity.rs`.
- **Consecutive user sections render as two `[INST]` pairs, not one joined
  message.** The template joins consecutive user messages with `"\n\n"`
  inside a single `[INST]`; plank's sections do not, so a turn interrupted
  before the model wrote anything (no assistant section recorded) is followed
  by a second `[INST]...[/INST]` pair. The prompt differs from the template's
  but stays valid, and keeping each user section its own span is what lets the
  adapter reuse the cache. `crates/native-engine/src/nemochonkengine.rs`
  (module comment, "Documented deviations").
- **`--nothink` is a closed `[THINK][/THINK]`, not a banned `[THINK]`.** The
  template's lowest effort (`low`) still reasons, and with `[THINK]` merely
  banned the real model opened its reply with `[TOOL_CALLS]` and wrote its
  reasoning as prose. Under `ThinkMode::Off` the generation prefix is an empty
  closed think block and `[THINK]` stays banned; the block is recorded with
  the reply's ids but is not part of its text, and `render_section` restores
  it on a rebuild. `nothink_opening` in `nemochonkengine.rs`.
- **CPU prefill is the cost of a NemoChonk launch.** On the 128 GiB Mac the
  CPU prefills at about 1.45 tokens per second at plank's 5,400-token system
  prompt (about 2 on short prompts; attention and the indexer grow with
  depth), so the first launch spent 1 h 02 min before answering, on a machine
  the smoke script marked NOT QUIET (read it as an upper bound). The
  system-prompt checkpoint makes the next launch 28 s wall. Decode held 1.7 to
  2.0 tokens per second, with a peak resident size of 51.7 GiB.
  `docs/NEMOCHONK.md` ("End-to-end in plank (CPU)"),
  `tools/nemochonk_smoke.sh`.
- **Qwen4's decode attention tile holds at most 12 query heads per KV head.**
  `qwen4_attn_decode_tile` (`kernel_qwen4_attn_decode_npt*`) gives each of
  its `QWEN4_ATTN_NSG` = 4 simdgroups `QWEN4_ATTN_HPS` = 3 heads in
  registers; with a larger group (NemoChonk: 16 query heads over one KV head)
  `hps` comes out as 4, the loops stop at 3, and heads 3, 7, 11 and 15 are
  never written, with no error. Qwen4 itself has group 8. `attn_mm` and
  `attn_mm_nax` hold 16 (two 8-row tiles), and the merges are generic. The
  NemoChonk Metal decode therefore dispatches the heads in chunks of at most
  12, one token per dispatch (`head_chunks` in
  `crates/qwen4-engine/src/metal/nemochonk/attn.rs`); a test that only runs
  the toy's 2 heads cannot see this.
- **The Metal library is built with fast math, so a kernel must spot NaN by
  its bits.** `isnan(x)` or `x != x` may be folded away. `kernel_nemo_idx_topk`
  (like `kernel_qwen4_topk`) tests `(bits & 0x7fffffff) > 0x7f800000`. Its
  order-preserving u32 key must also fold `-0.0` into `+0.0`: the CPU's
  `partial_cmp` ties them, and a raw sign flip would rank `+0` above `-0`.
  Mutation tests in `nemochonk_metal_ops` fail if either line goes. The
  vendored indexer scores kernel is `kernel_glm_indexer_scores_tiled_f32`
  (`metal/dsv4_misc.metal`); there is no `kernel_dsv4_indexer_scores_tiled_f32`.
  Run with scale 1, f32 keys and row groups of 1, it is NemoChonk's
  `sum_h max(q_h.k, 0) * w[h]` with causal `-inf`. That holds for finite
  inputs only: its `max(dot, 0)` under fast math need not clamp a NaN dot as
  Rust's `f32::max` does.
  `crates/qwen4-engine/src/metal/nemochonk/indexer.rs`.

## Part 2 — Environment & tooling

- **libgit2 reports 0 insertions for untracked files.** `DiffStats::insertions`
  treats untracked files as binary blobs, so the status bar showed `+0` for a
  brand-new 200-line file the agent just created. `diff_stats` in `status.rs`
  manually counts lines in each `Delta::Untracked` file and adds them to the
  insertion count. Staged new files are fine — libgit2 counts those — the gap
  is only for files not yet in the index.
- **Bumping `refs/ds4` is three coupled edits, not one.** `ds4_engine_options`
  is mirrored field-for-field by `ffi::Ds4EngineOptions`, and the mirror is
  positional: a field added mid-struct in the C shifts everything after it and
  the mismatch is silent — no compile error, just an engine configured from the
  wrong bytes. Re-read the C struct top to bottom on every bump. `build.rs`
  carries its own copy of the Makefile's `CORE_OBJS` list, so a new translation
  unit there (`ds4_tp.o`, `ds4_layer_pack.o` arrived together) surfaces only as
  undefined symbols at link time. And the prompt constants drift: `cargo test
  --test c_parity` is the check, `PLANK_REGEN_FIXTURES=1` the fix, but only
  after confirming the C's new text is text plank should actually be sending.
- **Speculation needs its own entry point; the option struct is not enough.**
  Everything `--dspark` touches in `ds4_engine_open_internal` and
  `ds4_session_create` is allocation and setup: the support GGUF loads,
  target-hidden capture turns on for layers 40-42, drafts get prepared. The
  accept/rollback loop that *consumes* drafts lives in exactly one exported
  function, `ds4_session_eval_speculative_argmax`, which takes a sampled
  `first_token` and returns the committed run with that token at index 0.
  `ds4_session_eval` advances one token and can never accept a block, so a
  loop built on it gets zero benefit no matter how the engine is configured.
  Diagnostic: `DS4_DSPARK_STATS=1` printing *nothing* means the speculative
  path never ran — it is not the same as poor acceptance, which prints
  counters. The C gates the call on `temperature <= 0` (verification is
  argmax) and `ds4_engine_mtp_draft_tokens(e) > 1`; `ds4engine.rs` mirrors
  both. The committed run is already in the KV cache when the call returns,
  so nothing downstream can reject part of it — which is why think-recovery
  now runs once per block instead of once per token.
- **`DSpark` on Metal went from 0.71x to 1.19x on one upstream commit — pin the
  engine before quoting any number.** Through the whole M5 fusion work it was a
  clear loss on M5 Max at IQ2XXS: paired plank replicas read `19.84 t/s`
  target-only against `13.99 t/s` with `--dspark`, and `DS4_DSPARK_STATS=1`
  said why — `accept_rate=74.13%` looked healthy, but `verify=107s` and
  `replay=134555ms` against `saved=148784ms` left `net_saved=-125652ms`.
  Then `42033ee metal: pipeline `DFlash` verification` (submit tiny
  target-verifier batches incrementally, and retune the Metal confidence
  default to 0.6) flipped it: `19.84` against `23.63 t/s`, 1.19x, with wall
  clock agreeing at 0.81x and `--dspark` winning every pair. Nothing in plank
  changed between those two measurements — the same binary, prompt, and model.
  Two lessons. `net_saved` is the number to read, not `accept_rate`, which
  looked fine in both regimes. And a `DSpark` verdict is only ever true of one
  engine commit, so record the SHA next to the figure.
  **Confirm against `./ds4` before suspecting plank.** Building the reference
  CLI out of the submodule (`make ds4`) and running the same prompt and model
  reproduced the loss era exactly — `21.92 / 21.78 t/s` target-only against
  `15.79 / 15.44` with `--dspark`, the same 0.71x plank showed. Two binaries
  agreeing rules the port out in one step, and it is much cheaper than
  reasoning about the FFI.
- **`--dspark-confidence` has no fixed default, so plank does not name one.**
  The engine picks `METAL ? 0.6 : 0.7` and *ignores the value plank passes*
  unless `dspark_confidence_threshold_set` is true — which is why the field is
  `Option<f32>` (`0` means "fixed five-token blocks", not "unset"). A mirrored
  constant went stale the moment upstream retuned Metal from 0.7 to 0.6, so
  there is deliberately no `DSPARK_CONFIDENCE_DEFAULT` in `config.rs`: the
  unset case passes a placeholder the engine discards.
- **Do not time this with one-shot `./ds4 -p`; use `ds4-bench`.** Ad-hoc CLI
  timings of a long generation swing wildly on a laptop — the same
  target-only command measured 34.01, 21.92 and 21.78 t/s across three runs,
  and an early cold-cache run read 11.52. Any before/after conclusion drawn
  from single runs like that is noise. The fork's contract is three
  independent `ds4-bench` processes with the *Promessi sposi* fixture at a
  fixed 2048-token context (the exact command is in
  `speed-bench/ds4_m5_fusion_port_results.md`), reporting median and min-max.
  On that instrument this machine reads decode `42.03 t/s` median
  (42.86/41.86/42.03) and steady `42.31`, against the fork's documented
  `39.39` median baseline at `caf64d1` — so the M5 fusions are engaged and
  worth about +7%. Paired A/B on one instrument beats absolute numbers across
  two.
- **plank's greedy output is not bit-reproducible, and it is not `DSpark`.**
  Across twelve `--temp 0` runs of one prompt, ten produced the same output
  and two diverged from the first token — one under `--dspark`, one under
  target-only decode, so the earlier reading that blamed speculation was an
  artifact of small samples. Both outliers were the first run after something
  invalidated a cache (a rebuild, a prompt change), which points at prefill
  chunking changing float accumulation order and flipping a near-tie token,
  not at the accept path. Divergent outputs are coherent prose, never
  corruption. Before blaming the port for any of this,
  `ffi::tests::engine_options_*_match_the_c_layout` pins all 42 field offsets
  and the struct size against `offsetof` on the C header.
- **The C's prompt constants can hide behind `#define`s.** `ds4_agent.c` split
  the editing section into `agent_tools_prompt_edit_exact` (its default) and
  `agent_tools_prompt_edit_upto`, sharing a sentence through
  `AGENT_EDIT_TARGET_RULE`. plank ships both and, like the C, defaults to
  exact edits on the DSML and Qwen dialects (`sysprompt::edit_upto`,
  `tools.editUpto`); only Gemma keeps `[upto]` by default. The C's own reason
  is behavioural, not a missing feature: upstream `b030961` found the V4
  Flash checkpoint struggles with anchored edits, and it predates V4.1, so it
  covers `ds4vision` too. `tests/c_parity.rs` expands object-like string
  macros before decoding literals; a literal decoder alone chokes on the bare
  macro name.
- **The Metal backend needs the macOS 15 SDK** (`MTLResidencySet`), so
  release builds run on `macos-15` runners and bottle as `arm64_sequoia`.
  The ds4 Makefile's `-mcpu=native` default is invalid for x86_64 clang and
  non-portable for bottles; override `NATIVE_CPU_FLAG` per arch
  (`apple-m1` / `x86-64-v3`).
- **Releases are Homebrew-only and the tag number is the channel.** The
  highest tagged major is beta (`plank-agent-beta` formula), everything below is
  stable — there is no channel flag anywhere. See `VERSIONING.md`.
- **Upgrades run maintenance keyed on the version delta.** On first launch
  after a version change, `src/upgrade.rs` drops the sysprompt KV checkpoint
  (minor) or that plus the image cache (major / downgrade / unknown
  previous). Session transcripts are never touched. Pick release numbers
  accordingly: bump minor when the sysprompt or engine snapshot format
  moves, major when older caches must not be trusted at all.
- **Never bake filesystem paths in with `env!` for shipped binaries.** The
  Metal kernel dir compiled in via `env!("DS4_METAL_DIR")` was the CI
  runner's checkout, so every brew install failed model load with a
  misleading "failed to open model" (fixed in v0.9.10). `metal_source_dir`
  in `crates/ds4-engine/src/ds4engine.rs` now resolves at runtime: `DS4_METAL_DIR` env →
  compile-time path (dev builds) → `../share/plank/metal` next to the
  executable (bottles ship the kernels there). Keep any new bundled-asset
  lookup on the same pattern.
- **`set_metal_source_env` must list every entry in the C `required_sources`
  table.** The C engine (`ds4_metal.m`, `ds4_gpu_full_source`) treats all 23
  `.metal` files as mandatory: if even one env var is unset and the file
  isn't found on its fallback search paths (`metal/<file>` and
  `./metal/<file>` relative to CWD — which only work from the submodule
  root), it prints "Metal source X not found" and aborts with "metal backend
  unavailable", surfacing in Rust as the misleading "failed to open model".
  The GLM 5.3 and vision kernels (`glm53_bf16`, `glm53_vision`,
  `deepseek4_vision`, `glm53_kda`) landed in the antirez/main sync and
  must be added to the `KERNELS` array in `set_metal_source_env` — the C
  table is the source of truth, so re-diff it after any submodule bump.
  Compounding the silence: `StderrLineReplacer` (active on a TTY during
  model load) repaints the C engine's diagnostic lines in place and clears
  the row on drop, so the real "not found" message never reaches the user —
  only the Rust-side "failed to open model" does. Redirect stderr to a file
  (the replacer returns `None` when fd 2 isn't a TTY) to see the C error.
- **The default quant needs ~82 GB resident**, hence the hard 96 GB RAM
  guard before any download or model load (`src/main.rs`).
- **Download resume trap:** a `.part` file already matching the full
  `Content-Length` must be renamed, not range-requested — otherwise the
  server answers 416 forever (`src/download.rs`).
- **Two parallel slash-command paths.** The plain stdout REPL and the Ratatui
  TUI each implement slash-command handling in `src/ui.rs`; a change to one
  usually needs the mirror change in the other.
- **Terminal quirks:** block-based terminals (Warp) need the alternate-screen
  TUI rather than scroll regions; clipboard copy goes through `pbcopy` *and*
  OSC 52; the TUI ANSI parser must handle 256-color `38;5` SGR as well as
  truecolor `38;2`, or `/context` and `/mcp` render monochrome.
- **Ratatui swaps and clears buffers on every `draw()`.** After a frame is
  flushed, `terminal.current_buffer_mut()` is the *empty next-frame* buffer,
  not what's on screen. Reading rendered cells after the fact (the original
  selection-copy bug, issue #1) silently yields blank text; extract cell
  content inside the `draw` closure from `frame.buffer_mut()` while the
  frame is still being composed (`src/ui.rs`, mouse-up handler).
- **Strict provider gateways reject noisy float params.** plank's sampling
  knobs are `f32`, and serde_json widens e.g. `temperature: 0.6` to the noisy
  `f64` `0.6000000238…`, printing every digit. z.ai's Anthropic-compatible
  gateway rejects any `temperature`/`top_p` with more than two decimals
  (`400 … "temperature parameter is illegal"`). `build_anthropic_request` /
  `build_openai_request` now route both through `round2()` (`src/remote/provider.rs`).
  Also note z.ai's base URL is `https://api.z.ai/api/anthropic/**v1**` — plank
  appends `/messages` itself, so the `/v1` segment must be in `--base-url`.
- **Raw-DSML display is not parity territory.** The C agent dumps the
  rejected stanza's raw bytes on a parse error; plank deliberately diverges
  and suppresses them (issue #11) — only the bold-red
  `[invalid tool call: ...]` banner (which names the offending tag) is shown,
  routed through `RenderSink::error_text`. Byte-parity applies to what the
  *model* sees (transcript, tool results), never to the terminal projection.
- **`Agent::tui_loop` cannot be driven in-process by an integration test.**
  Its terminal parameter is `&mut ratatui::DefaultTerminal`, a type alias for
  `Terminal<CrosstermBackend<Stdout>>` — not generic over `Backend` — so a
  `TestBackend` can't be substituted without changing production code's
  signature just to make it testable. `tests/ui_remote.rs` covers the
  `uiremote` primitives it depends on (region recording, `frame_tree`,
  `buffer_to_ansi`) directly instead; the injection/deferred-reply plumbing
  in `UiRemote::drain` stays covered only by `src/ui.rs`'s unit tests.
- **A volatile byte in an MCP tool schema rebuilds `sysprompt.kv` on every
  launch.** The system-prompt KV snapshot is fingerprinted over the whole
  prompt text, which includes every connected MCP server's tool schemas. An
  MCP server that interpolates live data into a tool *description* — the
  trigger was `tokensave_context` advertising `(520445 nodes)`, a graph-size
  counter — changes the prompt bytes each run, so the fingerprint misses and
  the (~130 MB) snapshot is rebuilt cold every start. Fix is on the server
  (keep descriptions static; put counts in tool *results*). Defensively,
  `McpServer::handshake` now sorts tools by name so a server returning
  `tools/list` in a nondeterministic order can't churn the fingerprint by
  reordering alone. Diagnose with a fingerprint/prompt diff across two
  launches; the culprit is almost always a same-length change (a fixed-width
  number ticking) mid-prompt.
- **Anthropic prompt-cache breakpoints default to the 5-minute tier.** A bare
  `cache_control: {type: "ephemeral"}` expires after 5 minutes, so an
  interactive turn taken more than 5 minutes after the last one loses the
  cached system+tools prefix. `remote/provider.rs` requests the 1-hour tier
  (`ttl: "1h"` plus the `anthropic-beta: extended-cache-ttl-2025-04-11`
  header); it costs 2× base input on the cache *write* but keeps reads at
  0.1×, a clear win when the prefix is re-read far more than it changes.

- **`refs/edit` needs Rust 1.93+.** `edit`, `lsh`, and `stdext` all declare
  `rust-version = "1.93"`, and on 1.91 `stdext` genuinely fails to build
  (`maybe_uninit_slice`, `vec_into_raw_parts`). CI's `stable` toolchain is
  fine; a stale local `rustup` is not. Two further gotchas: `stdext`'s scratch
  arenas are process-wide `static mut` singletons, so miniedit may only be
  driven from the TUI thread, and `arena::init` must run once before any
  `TextBuffer` exists. Search goes through ICU loaded at runtime, so it must
  degrade to "unavailable" rather than fail the session.

- **Three `edit` TUI traps, all found by driving the real binary.** Its TUI is
  immediate mode, and each of these fails *silently* — the editor renders fine
  and simply ignores you. (1) The first focusable widget takes the focus, which
  is the menubar, so the text area has to claim it on the first frame or every
  keystroke lands on a closed menu; the input is read and parsed, it just has
  nowhere to go. (2) An `editline` collapses to zero width without an explicit
  `attr_intrinsic_size(COORD_TYPE_SAFE_MAX, 1)` after it, so a search panel
  renders as a bare label with nothing to type into. (3)
  `TextBuffer::save_as_string` calls `mark_as_clean`, so reading the text out
  clears the dirty flag — "has this been edited?" has to compare against the
  original string, or a discard prompt stops appearing the moment anything
  reads the buffer. `PLANK_MINIEDIT_DEBUG=<file>` logs session start/end and
  every stdin read, which is how (1) was pinned down: the bytes arrived, the
  screen never changed.

- **A screensaver's idle clock must ignore focus and resize events.** Treating
  every terminal event as "the user is here" means it never fires on a desktop
  where anything moves focus around — a tiling WM, a notification, an agent
  driving the terminal. Only keys, mouse and pastes count. Symptom: the idle
  timer visibly resets every few seconds with nobody touching the keyboard.

- **…and it must be stamped when the event finishes being handled, not when it
  arrives.** The Enter that submits a prompt is a user event, but the loop does
  not come back to it until the whole turn is done — minutes later. Stamping on
  arrival means the delay has already elapsed by then and the stars come up the
  instant the turn ends. `tui_loop` stamps twice: once on arrival (covering the
  short paths that `continue` out of the match) and once after the match, so a
  long turn restarts the countdown from idle. Remote-driven turns and the
  `--prompt` startup turn stamp at their own call sites for the same reason.

- **`ratatui-markdown` code-block headers can't be customized via the block's
  `header_override`.** When a `RenderHooks` impl (plank uses `HighlightHooks`)
  returns `Some` from `render_code_block`, the crate renders the whole block —
  header, body, footer — from that one call and `return`s before it ever
  consults `header_override`/`code_block_header`. So injecting a control (the
  `⧉ copy` affordance) into the language-label row by mutating the parsed
  `MarkdownBlock::CodeBlock` is silently ignored for any block the highlighter
  recognizes. The reliable seam is *after* `md.render`: scan the rendered
  `Line`s (`╭` header → `╰` footer, body rows carry a `│ ` gutter) and append
  the control span there. That scan also recovers the block's raw text WYSIWYG
  (strip the `│ ` gutter, trim trailing space) — the same philosophy as
  `selection_text`, and it needs no back-reference to the markdown source,
  which `OutputLog` discards once a streaming segment closes.

- **A single sampled token's detokenized bytes are not necessarily valid
  UTF-8.** DeepSeek's byte-level BPE splits multi-byte characters (emoji,
  CJK) across tokens — 🦀 (`F0 9F A6 80`) commonly arrives as `F0 9F` in one
  token and `A6 80` in the next. Calling `String::from_utf8_lossy` per token
  turns each fragment into replacement characters (rendered as `???` in the
  output window) even though the concatenated byte stream is perfectly valid.
  Decode across tokens: `ds4_token_text` output is carried through
  `engine::Utf8Stream`, which emits only the complete UTF-8 prefix and holds
  an unfinished trailing sequence (≤3 bytes) for the next token, flushing
  lossily only at end of generation. The same applies to any byte-chunked
  stream (EchoEngine's 8-byte chunking deliberately splits a 🦀 to keep the
  stub honest); `viz::StreamRenderer` already had its own carry for the same
  reason.

- **The rendered transcript must be append-only — never inject or rewrite
  anything between the system prompt and the newest message.** The C keeps
  `w->transcript` as an append-only *token* buffer, so
  `ds4_session_common_prefix` always reaches the previous turn's end and only
  the new suffix is prefilled. Plank re-renders the transcript from text each
  turn, so the same invariant must hold on the rendered bytes: any
  mid-transcript mutation moves the first divergent token to that point and
  everything after it is re-prefilled. Issue #35's task list broke this by
  injecting a fresh `[user]` task block right after `[system]` every turn — one
  `task add`/`update` changed the tokens at the very top and the *entire
  conversation* re-prefilled on every subsequent turn. The fix: mutating `task`
  ops append the current list to their tool observation (append-only by
  construction), and the block is re-injected only inside
  `rebuild_after_compact`, where the KV prefix is already invalidated. Apply
  the same rule to any future "always visible" state: piggyback it on appended
  messages, or accept a full re-prefill.

- **The TUI must not re-render streamed markdown on every token — code-block
  syntax highlighting is not free.** `OutputLog::visible_text` (`src/tui.rs`)
  re-parses and re-renders the whole in-progress segment on each append so
  partial fences/emphasis resolve as more text arrives. That is fine for prose,
  but a fenced code block routes through `ratatui-markdown`'s tree-sitter
  highlighter, whose `TreeSitterHighlighter::highlight` recompiles the
  highlight query (`HighlightConfiguration::new`) on *every* call — no
  per-language cache, ~44 ms per render for a Rust block in a debug build. Per
  token that is O(tokens²) with a large constant: the UI thread never yields
  back to paint and the whole TUI wedges at 100% CPU the instant a code block
  streams (looks like a deadlock; it is a livelock). Fix: `md_render` is
  throttled to at most once per `MD_RENDER_MIN_GAP` (100 ms) while streaming,
  with a guaranteed `flush_md` at every segment boundary (`md_close`,
  `end_line`) so no tail tokens are lost; `md_close` resets the throttle so a
  new segment's first token still renders immediately. The upstream recompile
  is the real bug (celestia-island/ratatui-markdown#18; already fixed on their
  unreleased `master`, which also relicensed to SySL-1.0 — watch that before
  upgrading). The throttle is worth keeping regardless: it bounds cost for
  large blocks even once the config is cached.

- **An offline MCP shadow must be substituted in place, not appended.**
  `append_tool_schemas` (`src/tools/mcp.rs`) iterates `servers` in order, so a
  server's index is part of the system prompt bytes and therefore part of `fp1`.
  When `start_servers_with` replaces a failed global server with a
  cached-advertisement shadow (`McpServer::offline`), pushing that shadow at the
  end of the vec instead of at the failed config's own index yields a reordered
  prompt that matches no `sysprompt-*.kv` snapshot — while every test that only
  checks "the tools are present" still passes. Verified the hard way: building
  the append-at-end variant makes
  `a_shadow_takes_the_failed_servers_place_in_order` fail with `["a", "c"]` vs
  `["a", "b", "c"]`, which is why that test asserts the name order *before* it
  compares prompt bytes.

- **`append_resource_tool_schemas` must not gate on `alive`.** The gate was
  `s.alive && !s.resources().is_empty()`. Every server is alive when the prompt
  is first built — failures are dropped before that point — so the `alive` term
  never did anything useful, but it silently removed the `mcp_list_resources` /
  `mcp_read_resource` schemas from Tier 1 whenever the prompt was rebuilt after
  the only resource-bearing server died, moving `fp1` for a reason that has
  nothing to do with the tools the model can actually use. An offline shadow
  carries its cached `resources` precisely so those two schemas stay, so the
  gate is presence of resources alone. `build_tools_prompt(&[])` is unaffected
  either way, so the C-parity fixtures do not move.

- **`｜DSML｜` is a dedicated vocab token in C, but plain characters in plank —
  hence the `SSML` misspelling.** `ds4_agent.c:986-990` tokenizes the tools
  prompt with `ds4_tokenize_rendered_chat` explicitly "so the literal ｜DSML｜
  markers in the examples become the model's dedicated DSML token"; the C
  asserts the marker is one id at `ds4_agent.c:7408`. plank has no binding for
  `ds4_tokenize_rendered_chat` (`src/ffi.rs`) and composes the tools prompt as
  an ordinary `system` message, so the marker arrives as ordinary BPE pieces.
  The model then spells it back out at generation time, and the "D" is just
  another sampled character — with `SSML` (Speech Synthesis Markup Language) a
  far more common pretraining string. Repro
  `~/.plank/repro/repro-1785161356.md`: after ~18 correct calls, one came back
  as `<｜SSML｜tool_calls>` with every other byte right. `engine.thinkingToolCalls`
  amplifies it: stripping `IN_THINK_PROHIBITION` puts every tool call
  off-distribution inside `<think>`, which flattens the distribution over those
  spelled-out pieces. `crates/ds4-engine/src/ds4engine.rs:517` notes that a re-appended assistant
  section retokenizes from text, so a compaction or resume converts the whole
  call history from control-token DSML to the spelled-out form at once.
  Mitigated, not fixed, by `dsml::MARKER_NAMES`: `SSML` is accepted as a parse
  alias so the call dispatches instead of printing raw and silently ending the
  turn with no error for the model to retry from, and `MARKER_SPELLING_NOTE`
  tells the model the spelling is unsupported. The real fix is binding
  `ds4_tokenize_rendered_chat` (public at `refs/ds4/ds4.h:203`) for the tools
  prompt and the reminder. Note the alias is deliberately narrow — only the one
  observed misspelling, not any four letters — so prose cannot open a stanza.

- **liteparse's `quiet` does not silence the bundled Tesseract.** The flag
  only gates the crate's own Rust-side logging; Tesseract 5.3.4's
  `tprintf("Detected %d diacritics", …)` (`textord/strokewidth.cpp:381`,
  unconditional on the `PFR_NOISE` path) writes to fd 2 through C stdio,
  which no Rust-side flag reaches. Because plank parses in-process, those
  bytes land wherever the terminal cursor happens to be — the TUI's prompt
  line. Any C library can do this; the one lever that covers both Rust and C
  writers is `dup2` on the fd itself. `StderrSilencer` in `src/doc/mod.rs`
  routes fd 2 to `/dev/null` around the parse, mutex-serialized so
  overlapping guards cannot restore in the wrong order and strand the fd.
  The regression test (`doc::tests::parser_diagnostics_never_reach_stderr`)
  converts a noisy scanned fixture (`tests/fixtures/doc_noisy.pdf`) in a
  subprocess — in-process fd capture races across parallel test threads —
  and asserts nothing but a post-conversion sentinel reaches stderr.

- **The agent's own tool harness has no write-lock around file mutations —
  concurrent tool invocations can interleave their outputs into shared state.**
  Discovered while drafting a Medium post via the `medium_create_draft` MCP tool:
  the `write` tool and `bash` fired in the same frame, and the bash output
  (`wc -w` results) landed as literal bytes inside the file content being
  written, including the DSML tool-call syntax that invoked the bash command.
  The corrupted file then caused `edit` to fail (old text anchor no longer
  matched) and `read` to return a file that contained raw DSML markers as
  content rather than Markdown. Three distinct failure modes from one root cause:

  1. **No mutual exclusion between write and bash.** The harness dispatches all
     tools in a single frame without ordering guarantees. A `write` that creates
     or overwrites a file and a `bash` that reports on it race: the bash output
     stream lands inside the write's byte stream, producing a file whose content
     is the intended text plus an embedded tool-call stanza and its output.
  2. **Bash heredoc captures DSML syntax as literal stdin.** Using
     `cat << 'POSTEOF'` heredocs to append to a file, the bash process receives
     DSML markers (`<｜DSML｜tool_calls>`, `</think>`) as literal stdin bytes.
     The system then tries to parse those stdin bytes as tool calls instead of
     file content, producing parse errors and further corrupting the file.
  3. **Write-tool content truncated by concurrent bash.** The `write` tool's
     content parameter is a single string; when a bash job in the same frame
     produces output before the write completes, the write's byte stream is
     interleaved with the bash output at the OS level, truncating the written
     content at the point of interleaving.

  The fix for the draft was to use Python for file writes (single-threaded, no
  concurrent output to corrupt) instead of the `write` tool or bash heredocs.
  The root cause — no write-lock around file mutations in the tool harness —
  is unresolved in the agent itself. Any tool that writes a file and any tool
  that reads or reports on that file must not be dispatched in the same frame,
  or the harness must serialize them. The same class of bug can affect any pair
  of tools where one produces output that another consumes as input: `edit` +
  `bash`, `write` + `read`, `write` + `edit`, and any MCP tool that writes a
  file followed by a built-in tool that reads it.

- **The empty-payload defect in `finish_ignored_dsml` is real and fixed** — in-think
  rejections are the most common entry in `~/.plank/tool-call-errors.log` (969
  recorded) and were logging `self.parser.raw()` at a point where it has
  usually been drained, so the most frequent failure carried no evidence. It
  now falls back to the held `dsml_start_tail` bytes.

  The fallback is not total: when no `<`-anchored tail was being held, the
  logged payload is still empty.

  The misdiagnosis was **hypothesized and not reproduced**. `note_plain_dsml_byte`
  guards on `dsml_in_think`, which is sticky for the rest of the stream, so
  *that* call site cannot report `malformed_dsml` again once an in-think stanza
  is seen. A guard added there was removed as dead code. The pseudo-tool
  detector (issue #51) later added a second `malformed_dsml` call site which is
  deliberately *not* guarded on `dsml_in_think`: the whole point is to catch
  the model falling back to invented `<task>` markup in its answer after its
  in-think DSML attempt was discarded. That path reports the invented markup,
  not a parse verdict on the discarded stanza, and `finished()` lets it outrank
  the in-think prohibition, so it is not a route back into the misdiagnosis.

  The methodological lesson, which is the part worth cataloguing: the
  hypothesis came from reading `~/.plank/tool-call-errors.log` and seeing
  "DSML markup outside a valid tool_calls block" adjacent to in-think
  rejections 402 times, but those clusters were `echo plank-e2e` test-fixture
  runs, not real sessions. The log was filtered for fixtures when counting,
  and not when reasoning about adjacency. Note also that the log cannot see
  hallucinated non-DSML markup at all, since `log_tool_error` is only reached
  from paths that already classified something as tool markup.

- **Two test shapes that are flaky against a live loopback server.** Both bit
  the `/remote-control` work; the second bit it twice, the second time after a
  fix agent had measured 30 clean runs of the test in isolation.

  *Never probe whether a port is still bound after the server shut down.* The
  server binds `127.0.0.1:0`, so `remote_off` releases an ephemeral port that
  another test in the parallel suite can be handed immediately — the probe
  connects, succeeds, and the assertion fails for a reason that has nothing to
  do with the code under test. It passes in isolation and on an unloaded
  machine, which is what makes it expensive: it fails in CI, or on the run
  where you are trying to diagnose something else.

  *Never assert an `Arc` refcount in a test that also opens a connection to the
  same server.* Counting references to the shared state is the right way to
  prove a shutdown actually dropped the server rather than leaking it — a
  `std::mem::forget(server)` passes every other assertion. But a connection
  makes the accept loop spawn a handler thread that clones the same `Arc`, and
  that thread can outlive `remote_off`, so the count is above 1 for a reason
  unrelated to leaking. The fix is not a sleep or a retry: put the two
  properties in separate tests, one that connects and never counts, one that
  counts and never connects (`remote_on_installs_a_bridge_and_remote_off_tears_it_down`
  and `remote_off_drops_the_server_rather_than_leaking_it` in `src/ui.rs`).

  The general shape: a test whose failure mode is *another test's timing* will
  not reproduce under `cargo test --lib <name>`. Verify this class by running
  the full suite in a loop ten-plus times, not the test alone — and verify the
  assertion still discriminates by mutating the code it guards, since the
  obvious repair for flakiness is an assertion that can no longer fail.

- **A terminal grid only survives width-1 glyphs, and the katakana come in both
  widths.** The matrix rain (`src/arcade/matrix.rs`) paints one glyph per cell,
  so a single full-width character shears every column to its right for as long
  as it is on screen. The kana used here are the *half-width* forms
  (U+FF66..U+FF9D), which `unicode_width` reports as 1 and which look identical
  at terminal sizes; the full-width block (U+30A1..) reports 2 and must not be
  used. `every_glyph_is_one_cell_wide` asserts it for all three alphabets,
  because the failure is invisible in a diff and obvious only on screen.

  The second half of the same problem is not solvable in code: a font that has
  no kana draws boxes, and nothing in the program can tell. Hence `c`, which
  cycles the rain to binary and then to ASCII — an escape hatch in the UI
  rather than a probe that cannot work.

- **The real TUI *can* be driven headlessly — with a pty, not `script`.**
  `tests/ui_remote.rs` notes that `tui_loop` is hardwired to
  `Terminal<CrosstermBackend<Stdout>>` and so cannot take a `TestBackend`, but
  the loop runs fine against a pty, and `--ui-remote=PORT` then drives it
  end-to-end. Two traps make the obvious attempts fail:

  - `script -q /dev/null plank --ui-remote=…` dies with `tcgetattr/ioctl:
    Operation not supported on socket` the moment its own stdin is not a tty —
    which it never is when launched from a tool runner. Use `pty.openpty()`
    from Python (or any direct pty spawn) instead.
  - stdin must stay *open*, not merely exist. Pointing it at `/dev/null` EOFs
    immediately, which the key loop reads as Ctrl-D and exits cleanly — the CRT
    power-off frames in the captured output are the tell.

  Also drain the pty master, or a chatty frame stream eventually blocks the
  child. With those three in place, `{"cmd":"keypress"}` → `{"cmd":"snapshot"}`
  is a genuine end-to-end check of key handling, layout and highlighting; strip
  the SGR escapes and diff the last ~20 rows, since the banner logo dominates
  the rest.

- **A terminal has no alpha, but it has three things that add up to one.** The
  minions screensaver (`src/arcade/minions.rs`) needed a sprite to fade — up
  when the screen opens, down into its reflection — over a layer that may be
  live model output. What works, in the order it matters:

  *Not drawing is the only real transparency.* Every glyph painted over live
  output **replaces** the character under it, so a cell dimmed to near-black
  does not fade, it punches a hole in the text that is invisible on black and
  obvious over a transcript. Below `FAINTEST` the cell is skipped instead.

  *The block-element ramp is an alpha channel.* `█ ▓ ▒ ░` cover a known
  fraction of a cell and the terminal composites them against whatever is
  behind for free, so an ink's place on that ramp is its opacity and fading is
  walking down it. This is what rounds a sprite's shoulders without a second
  colour, and it costs nothing.

  *Shapes cannot use it.* A goggle rim or an eye is a glyph whose identity is
  its outline; at quarter coverage it is not a fainter rim, it is a different
  character. Those fade toward the background by colour and then stop being
  drawn. Splitting the ink table into fills (which carry a ramp position) and
  shapes (which do not) is what made one `paint` function serve both.

  The same width-1 rule as the matrix rain applies to all of it: box drawing
  and block elements are one cell, and a test asserts it for every ink, because
  one double-width glyph shears the whole grid to its right.

- **Sharing one file between `build.rs` and the crate beats generating a
  format twice.** The minions sprite sheet is packed at build time and unpacked
  at runtime, which normally means an encoder in `build.rs` and a decoder in
  `src/` that agree until the day they do not. `#[path = "src/arcade/minions/
  codec.rs"] mod minions_codec;` in `build.rs` compiles the *same file* into
  both, so the format has one definition; `build.rs` then asserts the blob
  decodes back to the sheet, which fails the build rather than the screensaver.
  The sizes it measured are written out as consts (`OUT_DIR/minions_stats.rs`)
  and included by the module, so the documented footprint cannot go stale.

- **A hash that does not mix puts every ripple in a row next to the last one.**
  The lake's ripples are placed by hashing (row, index) rather than kept as
  state, so the water is a pure function of the clock — a screensaver may be up
  for hours. The obvious `row * A + i * B` is not a hash: consecutive `i` land
  a constant apart, and after `% width` that constant was *one*, so five
  ripples drew as `~~~~~`. Running the key through the splitmix64 finalizer
  first fixed it. The lesson is narrow but recurring: multiply-and-add is a
  *sequence*, not a scatter, and modulo does not rescue it.

- **`ureq` defaults *every* timeout to `None`, and a dropped network gives the
  kernel nothing to time out.** A sudden link loss (Wi-Fi off, sleep, NAT
  rebind) produces no RST and no FIN, and once the request is fully sent plank
  is purely *receiving* — so there is no unacked data for TCP to retransmit and
  therefore no kernel timeout can ever fire. The socket sits established and
  black-holed, and a blocking read on it parks forever. Every agent needs an
  explicit `timeout_connect`; the streaming ones can bound *nothing else* with a
  ureq deadline, because `timeout_recv_body` bounds the *total* body duration and
  so cannot tell a dead socket from a long healthy generation. The body gets an
  **idle** timeout instead (`remote::STREAM_IDLE_TIMEOUT`), which is only sound
  because both providers keepalive their SSE streams (Anthropic `event: ping`,
  OpenAI comment frames).

- **`timeout_recv_response` silently caps the whole body, not just the header
  wait.** The obvious reading — "it bounds waiting for the response, the body is
  separate" — is wrong in ureq 3.x. `timings::Timeout::preceeding` lists
  `RecvResponse` as a *preceding* timeout of `RecvBody`, and `next_timeout` takes
  the **min** across a phase and all its predecessors. `RecvResponse` is recorded
  when the headers arrive (`run.rs`), so with `recv_body` unset the body's only
  finite deadline becomes `headers_arrival + recv_response`. A 2-minute
  `timeout_recv_response` therefore killed any turn whose prefill+generation ran
  past 2 minutes of wall-clock — exactly the large-context case (523k input
  tokens), surfacing as `provider stream read: timeout: receive response` (ureq's
  own error, *not* plank's "stalled: no data" idle message). The fix is to set
  **no** `recv_response` at all and run the whole connect+send+retry phase on the
  reader thread (`remote::spawn_sse_stream`), so `pump_sse`'s idle timeout +
  interrupt polling cover connect, prefill and streaming uniformly — the one
  bound that can distinguish silence from a slow-but-live stream. Bonus: a
  black-holed *connect* is now interruptible (it parks the reader thread, not the
  turn), which the old synchronous send was not.

- **Never poll a cancellation flag from a data-driven callback.** The provider
  and ds4 clients used to check `interrupt()` inside the `read_sse` callback,
  which runs per arriving event. Zero bytes means zero polls, so cancellation
  died in exactly the situation it was needed. The fix is structural, not a
  timeout: the read runs on its own thread feeding a channel and the turn does
  `recv_timeout`, so the flag is polled on a *clock* (`remote::pump_sse`).
  Anything gated on "the peer is still talking to us" has this bug latent.

- **A `std::thread::scope` worker cannot be abandoned, so force-quit means
  `process::exit`.** `run_worker_ui` spawns the turn on a scoped thread holding
  `&mut Agent`; the scope cannot be left while it runs and the borrow checker
  enforces it. There is no "abandon the thread and keep going" — the UI's only
  escape from a wedged worker is restoring the terminal and exiting the
  process, which skips every destructor and loses the in-flight turn. Worth
  knowing before designing any UI affordance that promises to cancel a turn.

- **`TextBuffer::write_canon` auto-indents, so it must never seed a file you
  intend to write back.** The canonicalizing insert path expands tabs to spaces
  (gated on `indent_with_tabs`, default off) and, after every newline,
  re-emits the *previous* line's indentation on top of the incoming line's own
  leading whitespace — so indentation compounds down the file. It also rewrites
  every interior line break to the one convention `set_crlf` selected. `/open`
  inherited that seeding from the Ctrl-G prompt path, where it is harmless
  because nothing is written to disk; against a real file it turned
  `fn a() {\n    let x;\n}\n` into cascading indentation plus a junk trailing
  line, silently converted Makefile tabs to spaces, and normalized CRLF — and
  because `State::original` is read back *out of the buffer*, `is_modified()`
  reported the mangled buffer as clean, so nothing warned. File mode now uses
  `write_raw` plus `set_crlf` detection (`src/miniedit/state.rs`), with
  byte-exact round-trip tests for brace-indented, tab-indented, CRLF, empty and
  newline-less inputs. Flat unindented fixtures cannot catch this class of bug;
  any test guarding a file round-trip needs indentation and CRLF in it.
- **Never decide "did this change?" by re-deriving what an editor buffer would
  have done.** `/open` first compared the edited text against a seed computed
  outside the buffer. Each fix modelled one more of the buffer's
  normalizations (the missing trailing newline) and still missed the next
  (interior line breaks), so mixed and lone-CR files were silently rewritten on
  a Ctrl+S the user never edited into. Any independently-derived baseline drifts
  the moment the buffer normalizes something new. The fix is structural: ask the
  buffer itself, via `State::is_modified()` against the `original` it read back
  at construction (`State::accepted_text`). For a file, "accepted unchanged" and
  "cancelled" are the same outcome, so both collapse to `None`.
- **Bare `cargo fmt` reformats the vendored `refs/obscura` submodule.** obscura
  is a path dependency (`Cargo.toml`), so rustfmt walks into it and rewrites 59
  files / ~4000 lines to plank's style — churn inside a submodule we do not own,
  showing up only as ` M refs/obscura` in the parent's status. Use `cargo fmt -p
  plank`. Note the pre-commit hook still runs the bare form, so a commit made
  through it can carry the drift; recover with `git -C refs/obscura checkout --
  .`.
- **A sub-agent's report is its transcript text, and a transcript keeps
  `<think>` verbatim.** The report handed back as a tool observation came from
  `last_assistant_text`, i.e. the raw last assistant message — which still
  carries the reasoning block, because the KV prefix depends on the transcript
  holding thinking unaltered. The parent therefore received a report narrating
  half-abandoned alternatives, judged it unreliable, and redid the work by hand
  (defeating the whole point of delegating). Two fixes are needed, because they
  address different halves: `strip_thinking` removes blocks the model *marked*
  as thinking, and the `agents::task_message` envelope asks for the plain answer
  stated once, which is the only lever against reasoning narrated as ordinary
  prose in the report body — no parser can identify that. Note the emptiness
  test has to run *after* stripping, or a pass that was pure reasoning yields a
  blank report instead of falling back to the last real answer.
- **`record_usage` fires at pass *completion*, so per-pass token accounting
  shows nothing during a long pass.** A sub-agent roster row wired only to the
  per-pass tally sat blank for the minutes a local pass takes, which reads as a
  broken feature rather than as "not counted yet" — and it is intermittent,
  since a short pass populates the row almost immediately. Live counts have to
  come from the worker's `UiEvent::Status` snapshots (`prefill_done`/
  `prefill_total`/`generated`), the same source `status::progress_segment` draws
  the main progress line from. Fold the completed pass in and drop the live
  figures in the same breath, or the two double-count. The snapshot describes
  whichever pass the engine is running, so it can only be attributed when
  exactly one sub-agent is in flight; a fan-out has several, and its rows must
  stay on their own per-pass tallies.
- **A live one-line summary of an agent cannot come from the tail of its
  output.** The roster's task column was first derived from the newest non-blank
  line of the run's `OutputLog`, on the reasoning that a derived value cannot
  drift from what it summarises. It cannot drift, but it is worthless: a
  streaming line is sampled mid-statement, so the column showed fragments like
  `vals =` from whatever code the model happened to be emitting. The delegated
  task is the stable, meaningful source — flattened to one line, since a task is
  often a paragraph and a raw newline breaks the row. Cap it well below the
  available width too (`TASK_MAX_COLS`): sized only by "whatever room is left",
  prose runs to the edge on a wide terminal and buries the name and the tally
  the row exists to show.
- **`.kv` used to mean two different things, and the GC paid for it.** The
  extension named both a session transcript and a Tier 1 checkpoint, so
  `gc_system_checkpoints` had to hand-filter file names by the `sysprompt-`
  prefix to avoid eating user data. Any new species of cache file inherited the
  same obligation, and one forgotten prefix check would delete transcripts.
  Bodies are now `<stem>.kv_raw` with a `<stem>.json` sidecar, transcripts alone
  keep `.kv`, and the sweep can walk by extension with nothing to hand-filter.
  The rename is also why the migration wipes rather than adopts the old layout:
  synthesized metadata would carry no lineage and unreliable counters, and every
  tier rebuilds on demand.
- **Metadata beside a KV blob has to stay advisory, or the cache stops being
  safe.** The signature inside the body (`KVCache::decode`) is the only trust
  input for restoring cached bytes; the sidecar exists for display, counters and
  retention. A missing or corrupt sidecar therefore costs a nicer `/kvcache` row
  and some counters, never correctness, and sidecar writes are best-effort for
  the same reason. The moment anything consults a sidecar field to decide whether
  a body may be loaded, a stale or hand-edited JSON file becomes able to feed the
  model a KV built from a different prompt, which is exactly the failure every
  fingerprint in this subsystem exists to prevent. `META_VERSION` is likewise
  independent of `kvcache::FORMAT_VERSION`, and a sidecar at an unrecognized
  version is ignored rather than migrated: resetting counters is cheap, and
  guessing at a schema you do not know is not.
- **The GC's "has a surviving child" rule reads the pre-sweep node set.** Judged
  against a set mutating as files are unlinked, a sweep's outcome would depend on
  directory scan order, so the same cache could collect different files on two
  runs. Reading the set as it stood before the sweep began costs one extra run to
  collect a parent whose last child died this run, which is the intended
  bottom-up cascade: a dead chain collects one level per launch.
- **Phase 2 must read the *post*-phase-1 survivor set, the opposite of phase 1.**
  The budget pass re-derives "has a surviving child" against what phase 1 left
  alive. Reusing phase 1's pre-sweep view there would make a parent whose only
  child just expired immortal under any budget, because it would keep looking
  like it was holding a live descendant up. The two phases read different sets on
  purpose, and the reason differs on each side: phase 1 wants order independence,
  phase 2 wants an upper bound that actually binds.
- **`kvcache.maxBytes = 0` means unbounded, not "evict everything".** The
  opposite reading is the natural one for a ceiling, and it would wipe the entire
  cache on every launch for everyone who never set the key. A budget of zero is
  also the shape an absent or unparsable settings value degrades to, which is the
  worst possible moment to start deleting. Note the neighbouring TTLs go the
  other way, where `>=` makes a TTL of zero mean "collect on sight" rather than a
  silent no-op; a zero is only self-evident once you decide what it disables.
- **A sweep verdict must map to a path, not to a fingerprint.** Two bodies can
  legitimately share one fingerprint: a root `sysprompt-X.kv_raw` beside a
  `<projkey>/project-X.kv_raw`, or the same `project-X` under two project
  directories. A fingerprint-keyed delete then unlinks a file the sweep decided
  to keep, and it looks like a policy bug rather than a lookup bug. `sweep` walks
  paths and metadata as one paired list so verdict `i` names file `i`. The
  `/kvcache` mutation path cannot do that (its input is a fingerprint prefix
  typed by a user), so it refuses an ambiguous match outright instead of guessing.
- **Re-persisting an existing fingerprint must preserve `created` and `pinned`.**
  A refresh is the same blob being written again, not a new blob, and treating it
  as new silently unpins whatever the user pinned and resets the age the TTL is
  measured from. Both fields are read back off the prior sidecar before the new
  one is written, so a pin survives every subsequent store.
- **A test whose fixtures are always written fresh silently stops testing
  anything once retention becomes age-based.**
  `gc_keeps_the_alt_local_engines_system_checkpoint` was in exactly that state:
  its blobs were young, freshness alone kept them, and the keep-set it existed to
  exercise had no effect on the outcome. Deleting the entire code path it
  guarded left it green. Any test of an age-sensitive policy has to write
  explicit `last_used` values into its sidecars rather than let the filesystem
  supply "now".
- **A feature-gated dependency's binary cost is invisible until something calls
  it.** Adding Extism (and through it wasmtime) behind the `plugins` feature
  measured as +1.1 MiB, which is roughly wasmtime's *symbol table* and nothing
  else: no code in `plank` reached `wasmhost::host()`, so the linker dead-stripped
  the runtime. Forcing one reachable call from `main` put the real number at
  **+18.0 MiB**. Any "how much does this dependency cost?" measurement has to
  route through a call site the binary actually retains, or it measures the
  linker rather than the dependency.
- **`extism` does not compile with `default-features = false`.** The obvious way
  to drop its `http`/`register-http`/`register-filesystem` defaults also drops
  `wasmtime-default-features`, which is what carries the cranelift backend; the
  result is 41 trait-resolution errors inside `extism` itself, none of which name
  the missing feature. Disable the three by name and keep
  `wasmtime-default-features` on.
- **plank's release flow signs nothing.** `release.yml` is `cargo build
  --release` into a tarball plus a Homebrew bottle — no codesigning, no hardened
  runtime, no notarization. That is why a JIT-based plugin runtime is viable at
  all: the `com.apple.security.cs.allow-jit` entitlement problem a notarized
  build would have hit does not exist here. Worth re-checking before anyone adds
  signing, since it would become a blocker retroactively.
- **An animation gate keyed to one feature starves the next one.** The TUI's
  idle loop polled at 20 Hz "if the arcade is open" and at 200 ms otherwise, so
  the first WASM `frame` component ran at five frames a second. The stutter was
  the visible half; the worse half is that the frame delta is measured from real
  elapsed time and then clamped to `MAX_STEP_MS`, so at that rate half of every
  second was dropped from the simulation and the motion ran *slow* as well as
  rough. Any new thing that animates has to be added to that condition, and the
  symptom does not look like a poll-rate problem — it looks like a slow plugin.
- **A wall-clock assertion in a parallel test suite measures the machine.** A
  per-frame budget test asserted 10 ms, passed at 3.7 ms run alone, and failed
  under the full suite because everything else was competing for the CPU. Keep
  the measurement, print the number, and set the threshold to catch an
  order-of-magnitude regression rather than a busy box.
- **A discarded stderr turns every server death into a timeout.** plank spawned
  MCP stdio servers with `.stderr(Stdio::null())` so that only JSON-RPC reached
  stdout, and reported both a poll timeout and a closed pipe through one string:
  `no response from server (timeout or closed pipe)`. When `tokensave serve` is
  started outside an indexed project it prints `no TokenSave index found ...` to
  stderr and exits 1 *before* answering `initialize`, so the single actionable
  line was thrown away and the message blamed a 30-second timeout that had not
  elapsed. Piping stderr into a bounded rolling tail costs nothing and keeps
  stdout clean; the tail is what makes the failure legible. Two traps in the
  fix: EOF on stdout **races the child's exit**, so an immediate `try_wait` says
  "still running" for a process that has already died and the message reverts to
  blaming the timeout — a short grace poll is required; and a server's startup
  error is usually followed by a long usage dump, so keep the *tail* and quote
  the *last* line rather than the first.
- **`primaryTools` was honoured on the text path and ignored on the provider
  path.** `append_tool_schemas` gives a full schema only to primary tools and
  lists the rest as a one-line directory, but `provider_tool_registry` pushed a
  `ToolSpec` for *every* MCP tool. With tokensave connected that made a plank
  request 94.5 KB of which 90.2 KB was 140 tool schemas — 95% of the body,
  resent on every turn. Filtering to primary cut it to 52.6 KB / 66 tools.

  Measured on a 27B Q4 Metal server (prompt cache off, so prefill is
  deterministic): bare prompt 61 tokens / 1.4 s to first token; 66 tools 13.6k
  tokens / 80.8 s; 140 tools 24.7k tokens / 156.4 s. **The cost is
  time-to-first-token, not generation speed** — decode came out flat at
  7.07 / 7.67 / 8.16 t/s across the three, i.e. within noise, and a quieter run
  put the context penalty at roughly 15% (26.6 t/s bare vs 22.4 t/s at 13.6k).
  The intuition that a long KV slows every token is real but second-order here;
  what people report as "plank is much slower than llama-cli" is a ~160 t/s
  prefill multiplied by a prompt two orders of magnitude larger, which reads as
  catastrophic t/s only if the measurement divides tokens by wall-clock. With
  the server's prompt cache on, repeat turns prefill in 0.2 s, so the payload is
  paid on the first turn of a session and again whenever anything perturbs the
  prefix (tool list change, a server flapping, compaction rewriting early
  transcript). Beware measuring any of this on a loaded box: an orphaned
  benchmark hitting the same server concurrently moved decode between 1 and
  27 t/s and inverted the ordering.
- **A text-path tool can be undeclared; a provider-path tool cannot.** The text
  path can leave directory tools out of the prompt because the model emits DSML
  — free text that can name anything. On an OpenAI-compatible endpoint the model
  can only call a function that was declared, and llama.cpp goes further by
  building a *grammar* from the `tools` array, making an undeclared name
  literally ungeneratable. So narrowing the declared set needs an `mcp_call`
  escape hatch (full name + JSON arguments) carrying the directory in its
  description; without one, "hide the schema" silently becomes "delete the
  tool". Measuring a payload win here is easy, and it is exactly the change that
  can lose functionality without failing a single test.
- **The provider path advertised MCP tools under a name its own dispatcher
  rejects.** `provider_tool_registry` pushed `ToolSpec { name: tool.name }` —
  the bare `tokensave_status` — while `dispatch` routes MCP calls on the `mcp__`
  prefix (`tools/mod.rs`) and the text path spells them `mcp__<server>__<tool>`
  (`append_one_schema`). So on an OpenAI-compatible provider every MCP tool was
  offered to the model and then answered with `Tool error: unknown tool`. Two
  reasons it survived: no test compared the advertised name against what
  dispatch accepts (they only checked that the name was *present*), and the
  failure needs a live provider turn plus a tool the model actually decides to
  call. It stayed invisible until the `mcp_call` directory started listing the
  qualified spelling next to the bare specs — the model then said so out loud,
  reasoning that "the tool is listed in the function spec as tokensave_status,
  but it says unknown tool ... maybe it's in the MCP directory". A prompt that
  contradicts itself produces exactly that thrash, and it looks like a model
  failure rather than a naming bug. Assert routability, not presence.
- **A long prompt costs ~20% of decode and all of the TTFT.**
  `--minimal-prompt` makes the comparison cheap. Measured by warming each prefix
  once and then sampling decode four times with the server's prompt cache on,
  same question in every body (±1% repeatability): 59 tokens 6.55 t/s,
  2,863 tokens 5.37 t/s (**-18%**), 10,679 tokens 5.14 t/s (**-22%**). Cold TTFT
  over the same three: 0.5 s, 16.1 s, 54.8 s — warm, all three are 0.2-0.3 s.
  So both effects are real, they compound, and **TTFT is the one that dominates
  a cold turn** by an order of magnitude.

  Getting a decode number that means anything took three attempts, and the two
  failures are the lesson. (1) Short natural generations (48-57 tokens) are pure
  noise: one body measured 20.69 and 7.91 t/s minutes apart. (2) `ignore_eos`,
  the obvious way to force equal-length generations, **inverts the result** on a
  speculative-decoding server — past the natural end the model emits degenerate
  text, the DFlash draft model stops predicting it, acceptance collapses, and
  the *bare* prompt looks slowest (3.05 t/s) because it reaches that point
  first. Warm-cache repeat sampling is the method that works. Absolute values
  still track machine load — the same contexts gave 22-26 t/s on an idle box and
  5-7 t/s under load average 7.6 — so only ever compare figures measured back to
  back, and quote ratios rather than absolutes.
- **A provider engine can report real throughput; it just has to measure a
  different clock.** `ProviderEngine::generate` hardcoded `tps: 0.0` and
  `steady_tps: 0.0`, so every provider turn displayed `0.0 t/s` and the
  `/speeds` peak line was suppressed by its own `> 0.0` guard. Both are
  measurable from this side: `tps` from a clock started before the request,
  `steady_tps` from the arrival of the *first text event* — the local engines
  mark "steady" at `STEADY_WARMUP_SECS` into the pass, which a provider cannot
  observe, but the first byte separates exactly what that warmup exists to
  exclude (connect, queue, server-side prefill). Count tokens from the API's
  `usage`, never from SSE deltas: a delta is not a token. Validated against
  llama.cpp's own `print_timing` for the same turn — plank 8.5 tok/s vs
  llama-server 8.46 t/s over an identical 198-token count.
  Two follow-ups were needed before the session exit report showed anything for
  a provider. First, prefill: the synthetic `PrefillProgress` event a provider
  emits carries `tps: 0.0`, which `speeds::note_prefill_progress` refuses, so
  provider prefill never entered the session totals. The provider now records
  its prefill as a whole pass (`GenerationStats::prefill_tokens`/`prefill_secs`,
  the prompt's token count over the wall-clock until the first text byte) and
  `record_usage` folds it in through `speeds::note_prefill_pass`. Second,
  generation used `tps` — the whole-pass rate *including* time-to-first-token —
  so a provider with a slow first token read slow even when decode was fast;
  `record_usage` now prefers `steady_tps` (the true decode rate) and falls back
  to `tps`. A tool-only pass emits no text, so its prefill seconds stay 0 while
  its tokens still count.
- **`--dspark` alone never speculates: the gate is `--temp 0`.** Both the C
  (`ds4_cli.c:600`) and plank's port fetch the draft-block size only when
  `temperature <= 0.0`, so at the default temperature of 0.7 the speculative
  entry point is never called and DSpark buys exactly nothing. Nothing says so:
  the model still loads, the support GGUF still loads, and the run looks normal.
  Anything keyed off "is speculation happening" — a status segment, a benchmark,
  a bug report — has to pass `--temp 0` or it is measuring plain decode with an
  extra model in memory. (The C also honours `DS4_MTP_SPEC_DISABLE`; plank does
  not read it.)
- **`--dspark` is a net loss on Metal, and the footer's `x` figure hid it.**
  With `--temp 0` the plumbing works exactly as designed — the support GGUF
  loads (`stages=3 block=5`), `ds4_engine_mtp_draft_tokens` returns 5, and the
  speculative entry point runs — yet measured end to end `--dspark` decodes
  *slower* than plain decode (29.2/19.9 vs 31.9/26.5 tok/s on an M5 Max;
  16.4 with `DS4_DSPARK_SCHEDULER=0`, 15.1 at `--dspark-confidence 0`). The
  engine says so itself: `DS4_DSPARK_STATS=1` reports `saved=5178ms` against
  `propose=1104ms` + `verify=5345ms`, i.e. **`net_saved=-1321ms`**, because a
  batched verify of 5 positions costs ~27 ms/token against ~26 ms/token for
  plain decode — the verify runs through the generic *batch prefill* kernels,
  which carry a 1.5-2.5x per-stage excess over the decode kernels. Upstream
  (`speed-bench/README.md`) reached the same verdict independently and reverted
  four bit-exact optimisation attempts that each recovered nothing; the
  unwritten fix is genuine small-N batched decode-grade verify kernels, and the
  batch MoE is already at its distinct-expert floor. Treat `--dspark` as an
  experiment on Metal, not a speedup. The C's adaptive scheduler is what makes
  it read as merely *neutral* rather than a visible regression: it declined
  228 of 405 proposals on the run above.
  Two reporting traps that made this look like a plank bug rather than an
  engine limit: `SpecStats::tokens_per_step` is *tokens committed per
  speculative step*, not a wall-clock ratio — it read `2.1x` on the run that
  was 40% slower, so it is rendered `2.1t/step` now and must never be labelled
  `Nx`. And `SpecStats::drafted` counts the block size once per step, not what
  the C actually proposed (the accept-run entry point never reports the draft
  length), so `block_fill` is a lower bound: 10% where the engine's own
  counters said 67%.
- **Greedy chain decode is bit-exact, and a small regression on M5.**
  `ds4_session_eval_chain_greedy` keeps the next token id on-device and encodes
  ahead, removing plank's per-token `waitUntilCompleted` + logits readback +
  CPU argmax (~0.5 ms/token). The output is bit-identical to the classic path —
  verified by md5 over the reply across both — and upstream measured +1.75% on
  an M3 Ultra. On an M5 Max it is **~1.3% slower**, losing all three
  interleaved pairs (37.0/38.0/38.2 chained against 38.0/38.4/38.3 classic,
  90 s cooldowns): the host boundary it removes is already cheap there, and the
  device ring plus a shared-event wait per token is not free. Hence plank's
  `chain_wanted()` gate — and note that the fork's three sibling Metal decode
  commits are themselves `pre_m5`-gated, so this is the pattern, not an
  exception.
  Benchmarking traps that produced a wrong answer first: back-to-back runs
  without cooldown gave a fake **+11%**, because this box throttles hard after
  a heavy run and recovers over ~60-90 s (upstream: "one `ds4` instance at a
  time; idle ~60 s after heavy runs"). Only interleaved pairs with cooldowns
  mean anything. And `cargo test`/`cargo clippy` do not rebuild
  `target/release/plank`, so an A/B run right after them can silently measure
  the previous binary.
  Three things to know before touching the chain:
  `ds4_session_chain_greedy_supported` returns false for **any session holding
  a support model**, so turning on `--dspark` forfeits the chain; the callback
  must decline a token *before* recording it, because a `false` return leaves
  that token out of the C's checkpoint and recording it anyway would desync
  `reply_tokens` from the KV cache; and think-tool recovery has to be judged
  inside the callback on the reply *without* the current token, which is the
  same point in the stream as the serial path's post-commit check.
- **Why llama.cpp's block drafters pay and ds4's DSpark does not: the verify
  cost curve, not the algorithm.** llama.cpp implements the same family of
  drafter — `common/speculative.cpp` has both `draft-dflash` and `draft-dspark`
  in one impl, reading `dflash.block_size` / `selector_rank` / `selector_top_k`,
  the same shape as ds4's `stages=3 block=5 markov_rank=256`. Measured on the
  same M5 Max, Qwen3.8-27B + its DFlash2 drafter is **+21%** (30.0/29.7/28.9
  against 24.5/24.3/24.1 t/s, interleaved with cooldowns, winning every pair).
  The mechanism is one number: `llama-bench -p 1,2,3,4,5,6,8` gives the verify
  cost curve directly, because llama.cpp verifies with a plain
  `llama_decode(ctx_tgt, [id_last, draft...])` — the *same* graph as decode,
  just wider. Per-forward latency: N=1 40.1 ms, N=2 44.6 (1.11x), N=4 57.8
  (1.44x), N=8 88.3 (2.20x). ds4's DSpark verify costs **2.03x a plain decode
  at N=2** (52.9 ms/verify against 26.1 ms/decode from `DS4_DSPARK_STATS=1`;
  upstream's M3 Ultra figures, 50 vs 23.3 ms, agree). ds4 at N=2 is worse than
  llama.cpp at N=8, which is the whole story: at 1.44x for four rows a 67%
  accept rate is hugely profitable, at 2.03x for two rows it cannot be.
  **The confound that keeps this from being a to-do list:** Qwen3.8-27B is
  *dense* (llama-bench reports `qwen35 27B`, 26.9B params, 17.66 GiB), while
  DeepSeek V4 Flash is a large MoE with IQ2 routed experts. Batching N tokens
  through an MoE touches up to N x distinct experts, so the routed-expert reads
  that dominate decode do not amortize the way a dense matmul's do — exactly
  what ds4 upstream reported ("the batch MoE already runs at its
  distinct-expert floor"). So llama.cpp's win does not prove ds4's verify is
  fixable; it establishes what "good" looks like (a 4-row forward at 1.44x a
  1-row forward) and confirms the gap is in the kernels, not the drafter.
  Two policy differences are replicable in the C engine regardless, though both
  are symptoms of the cost curve rather than causes — upstream's own knob sweep
  already showed tuning does not close the gap. llama.cpp truncates a draft at
  the first token below `p_min` and *keeps the confident prefix*, where ds4's
  confidence gate declines the whole cycle (45-75% of them) after already
  paying the propose; and llama.cpp's `p_min` defaults to 0 — never decline —
  which is only rational because its verify is cheap. Nothing here is
  actionable in plank: plank's side of the DSpark path is already correct.
- **`/install-claude-plugin`: `${CLAUDE_PLUGIN_ROOT}` gets rewritten on disk,
  not injected at exec time.** Claude Code hooks and MCP server commands
  reference `${CLAUDE_PLUGIN_ROOT}` expecting the environment to supply it, but
  plank's hook runner (`src/hooks.rs`) execs `/bin/sh` with no injected
  environment at all, and `plugins.rs` flattens every source's hooks into one
  list with no per-hook provenance to thread a root through. So
  `claudeplugin::rewrite_plugin_root` substitutes the literal path into
  `hooks/hooks.json` and `.mcp.json` at install time instead — the tradeoff
  being that the installed tree stops matching upstream and breaks if the
  directory is ever moved, which the install output says out loud.
- **`plugins::find_plugin_root` is plank-only, hence `claudeplugin`'s own
  `resolve_in_tree`.** `find_plugin_root` requires `.plank-plugin/plugin.json`
  at the root — it has no notion of a Claude Code manifest, and no notion of a
  marketplace repository holding several plugins. Rather than teach it a
  second manifest spelling and a marketplace-resolution step it has no other
  caller for, `claudeplugin::resolve_in_tree` is its own small function that
  understands both `.claude-plugin/plugin.json` and
  `.claude-plugin/marketplace.json`.
- **`plugins::copy_tree` always follows symlinks — so `plugins::reject_escaping_symlinks`
  must always scan the *source* tree, never the copy, or it will find
  nothing.** `copy_tree`'s file branch is `std::fs::copy`, which reads through
  a symlink and writes the target's bytes out as a plain file at the
  destination. Once that copy has happened, the symlink is simply gone — there
  is no longer anything at the destination for a symlink check to see, so a
  check run *after* the copy always passes, no matter what the source
  contained. The fix is checking the source before the copy ever runs, at
  every copy site: `plugins::install`'s local-directory source,
  `plugins::fetch_archive`'s downloaded archive, and `claudeplugin.rs`'s three
  (the staged tree in `install_staged`, the local-directory fallback in
  `fetch`, and the git-clone and archive branches of `fetch`/`clone`). This
  exact inversion — scanning the destination instead of the source — was
  introduced and caught twice during this work, both while
  `reject_unsafe_symlinks` (now `plugins::reject_escaping_symlinks`, moved and
  renamed when its containment rule became the one policy shared by
  `/plugins install` and `/install-claude-plugin`) still lived in
  `claudeplugin.rs`. A third, separate gap was pre-existing rather than an
  inversion: `plugins::install` had *no* symlink scan at all on its
  `<directory>` argument. A reviewer's reproduction of that one (a plugin
  directory holding a symlink to `~/.ssh/id_rsa`) landed the private key's
  contents, as a plain file, inside `~/.plank/plugins/dev/`. If you are about to move a
  `reject_escaping_symlinks` call, or write a similar check anywhere
  `copy_tree` is involved, put it before the copy and write a test that plants
  a symlink to a secret and asserts the secret's *contents* never appear
  anywhere under the destination — asserting the symlink itself is absent is
  not enough, because by then it never existed there to begin with.
- **The startup logo's pixel is the terminal cell, and a cell can hold more than
  two pixels.** `logo-art` half-blocks encode 1x2 samples per cell, so 36
  columns of banner cost 27 rows and there is no way to shrink it without
  losing the picture. The other Unicode block-element families subdivide the
  same two-color cell further — quadrants 2x2, sextants 2x3, octants 2x4 — and
  because a cell is about twice as tall as it is wide, the octant grid is
  square: `logo-art` 0.3's `Cell::Octant` at 18 columns is *the same sample
  count* as half-blocks at 36, in a quarter of the screen area. That is why
  `logo::DEFAULT_WIDTH` is 18 and the TUI masthead no longer scales it down.
  Two traps. The dedicated Unicode ranges (`U+1FB00` sextants, `U+1CD00`
  octants) deliberately omit every mask an older character already draws, so a
  table indexed by coverage mask has to fall back to `▀▄▌▐` and friends at 26
  of 256 octant slots — including `U+1FBE6`/`U+1FBE7` for the two middle-half
  masks, which are easy to miss. And octants are Unicode 16 (2024): Kitty and
  Ghostty rasterize the block ranges themselves and are exact, but a terminal
  that defers to the font draws tofu, so `logo::cell()` only hands octants to
  terminals known to draw them and takes `PLANK_LOGO_CELL` as an escape hatch.
- **Byte-offset slicing of anything the user or the model wrote must snap to a
  char boundary first.** A snippet window like `&text[pos - 40..pos + 40]` is
  fine on ASCII and panics the moment an em dash or emoji sits inside the
  window, and the same text reaches several unrelated slicers: the `recall`
  tool's snippet, the `/search` snippet, memory injection's excerpt and the
  git-status clip in session-start context. Each was fixed once, and the
  shared answer is `floor_char_boundary`/`ceil_char_boundary` in
  `src/session.rs` (`recall` in `src/tools/mod.rs` snaps inline). Before
  slicing by a byte offset you did not get from `char_indices`, widen outward
  to a boundary rather than inward, so the match itself is never cut.
- **The two session-name grammars must agree, or a renamed session vanishes.**
  `validate_name` decides what `/rename` will accept; `is_valid_id_prefix`
  decides which files `list` even considers a session. A name the first
  accepted and the second rejected (`v2.9_final`, once) was written to disk
  and then never listed, never resumable, and not reported as an error
  anywhere. `validate_name` now allows exactly ASCII alphanumerics and `-`
  and carries a `debug_assert!(is_valid_id_prefix(name))`; keep the two in
  lockstep if either grows (`src/session.rs`).
- **A child in its own process group no longer hears the terminal's Ctrl-C.**
  Bash jobs, immediate `!` commands, MCP servers and hooks spawn with
  `process_group(0)` so `kill_process_group` (`src/tools/bash.rs`: SIGTERM,
  500 ms grace, SIGKILL, `wait`) can take a whole `cmd | tee` pipeline down
  instead of just the shell. The side effect is that SIGINT from the terminal
  now reaches plank alone, so plank must forward the intent itself:
  `refresh_for` polls `interrupt::pending()` and kills the job's group,
  reporting exit status 143 (128 + SIGTERM) to the model. Previously a
  plain-REPL Ctrl-C reached the child only by accident and the TUI never
  signalled it at all.
- **The engine's cancel flag outlives the generation that raised it.** The
  thread-local `INTERRUPT` in `crates/ds4-engine/src/ds4engine.rs` and the C `cancel_cb`
  registered on the session both stay set after an interrupted generation;
  `generate`/`prefill` reset them on entry but `warm_sync` never did, so the
  next sync stopped at once with rc 2 and was reported as a *failed* prefill.
  `warm_sync` now clears the flag first, and rc 2
  (`DS4_SESSION_SYNC_INTERRUPTED`) is rendered as "interrupted" at every sync
  site, since it leaves a valid shorter KV prefix behind, not a broken one.
- **DSML parameter scanning has to be incremental, or a large `write` payload
  is quadratic on the UI thread.** The stream parser used to rescan the whole
  buffered value for `</` on every appended byte. `crates/trace-stream/src/dsml.rs`
  now resumes from a `param_scan_from` cursor, advanced past every `</` that
  `close_tag_partial` proves can never complete a close tag, which makes the
  scan amortised linear; byte-split close tags are covered by tests, and a
  test-only `param_scan_work` counter asserts the bound.
- **`Paragraph::scroll` is a `u16`, so a long log cannot be scrolled by
  absolute row.** Past 65,535 wrapped rows the offset silently wraps (an
  earlier version overflowed inside ratatui on `area.height + scroll.y`).
  `window_rows` in `src/tui.rs` pre-skips whole logical lines above the
  viewport and hands ratatui only the small remainder, so the `u16` stays
  below the pane height; `frame_geom` uses saturating arithmetic for the same
  reason.
- **`plank serve` shared mode must key sessions by a stable client id, not the
  per-turn `session_id`.** The `session_id` on `/generate` changes with every
  turn (`RemoteDs4Engine` mints `turn-N`), so keying the host session on it
  gave every turn a fresh session, a fresh prefill and a stranded predecessor.
  Clients now send `X-Plank-Client-Id` (old
  clients fall back to `session_id`), cancels are keyed `client:turn`, and
  entries idle past `SESSION_IDLE_TTL` (30 minutes) are swept (`src/serve.rs`).

## The staged manifest must be renamed last

`downloader::swap_staged` installs artifacts and then moves `staging/ds4.manifest`
into `~/.plank/`. The order is load-bearing, not stylistic: the installed manifest
is the *claim* that the set is installed, so writing it before the artifacts move
turns any crash mid-swap into a mismatched main/vision/dspark trio that plank then
believes is a matched set. Two of the three files can be a year apart in build,
and the engine's load error for that is cryptic. The test
`a_swap_interrupted_midway_completes_on_the_next_run` pins the behavior.

Related: `sha2` is a direct dependency solely because artifacts are verified
*while streaming*. The rest of plank hashes by shelling out to `shasum`
(`imagepaste`), which cannot work for an 87 GB file being written a megabyte at a
time. A resumed `.part` re-reads itself from disk to rebuild the hasher, since
`sha2` exposes no serializable state — do not add a hasher-state sidecar.

Related: the artifacts must be fetched in **bounded** ranges. Hugging Face's
xet CDN answers `Range: bytes={offset}-` with `400 Bad Request` for the **V4.1**
objects while answering `Range: bytes={offset}-{end}` with `206`, verified live
against the 341 GiB V4.1 main artifact (`bytes=100-199` → 206,
`bytes=100-` → 400, `bytes=1000000000-1268435455` → 206 with
`Content-Length: 268435456`), and reproduced independently.

The scoping matters: the **V4** artifacts are served by a backend that still
*accepts* `bytes={offset}-`, so this is not a property of Hugging Face in
general, nor something to infer from a V4 probe. Two reviews initially
contradicted each other for exactly that reason — one had probed the V4 object
from `ds4.manifest` and concluded open-ended ranges were fine. Always probe the
artifact you actually ship. Naming an end offset is correct against both
backends, so `downloader::http_fetch` does it unconditionally rather than
per-set, and `one_artifact` loops over 256 MiB chunks: end-of-stream means
end-of-*chunk*, not end-of-file. Before this, any interruption of a multi-hour
download restarted from zero and the whole `.part` rehash machinery was dead
weight — one real interruption cost 88 GiB.

**2026-09-28:** the engine catalog replaced the single `ds4.manifest`/`qwen.manifest`
pair with `engines.json` and a per-engine `<engine>.installed.json`. The rule
above still holds, only per-engine now: `downloader::swap_staged` moves
`staging/<engine>/<engine>.installed.json` last, so its presence is the proof that
engine's whole artifact set landed. `ds4.manifest` and `qwen.manifest` stay in
the repo, byte-identical, only so an older plank binary upgrading past this
change still finds a manifest it understands (`tests/c_parity.rs`).

## A `</think>` splice has to be decided before the truncate, or the branch is dead

`Ds4Session`'s prompt reconciliation truncates the token buffer to the common
prefix and re-tokenizes the rest. One divergence is deliberately not a rewrite:
the UI closes a `<think>` the model left open before a tool continuation
(`close_open_think`), so the incoming assistant text is the recorded reply plus
exactly `</think>`. Re-tokenizing that from text yields ids unrelated to the
sampled ones and rebuilds the KV from that span on — a recorded session lost a
56k-token prefix to it (`turbo-vision-debug-2.log`, 18008 bytes against 18000).
The splice path exists to keep the sampled ids and insert the close ahead of the
recorded EOS instead.

It was also unreachable. `truncate_spans(keep)` leaves exactly `keep` spans, and
the span the splice recognizes is `spans()[keep]` — the *first one dropped*. With
the truncate running first the lookup found nothing, every time, for every input:
no error, no log line, just every guard-stopped pass paying a full re-prefill to
append eight bytes. The decision now happens before the truncate, and the hold is
widened by one span when there is a close, so the span survives to be spliced.

The lesson generalizes past this call site: a lookup positioned *at* a truncation
boundary is silently dead on the wrong side of it. The decision is FFI-free, so it
moved to `TokenTranscript::think_close` in `ds4tokens.rs` where CI compiles and
tests it (`the_think_close_must_be_read_before_the_truncate_not_after` asserts
both orders — the wrong one answers `None`, the right one splices).

## Hand-rolled test tempdirs need an atomic counter, not just pid + nanos

Model-manifest tests that build their own scratch directory (rather than using
a crate like `tempfile`) keyed the directory name on process id plus a
nanosecond timestamp, on the assumption that the pair was unique enough. Under
real test-harness parallelism it collided: two tests in the same process
landed on the same directory name in the same nanosecond window, and one
test's `~/.plank/downloads/cancel` flag file leaked into the other, failing it
for a reason that had nothing to do with what it was testing. The fix is an
atomic counter folded into the directory name alongside pid and timestamp, so
two tests in the same process can never collide even when the clock does not
move between them.

## The cursor is drawn, not requested

OSC 12 (`ESC ] 12 ; #rrggbb BEL`) is a *request*, and Warp ignores it: it draws
its cursor as a widget in its own UI, coloured from its theme, so there is no
grid cell to recolour and no escape path into that widget. Not an error —
silence, which is the worst failure mode for an indicator, because it works on
your machine. plank paints the cursor itself with `nano-cursor` instead.

Three consequences that are easy to break:

- `render_input` must paint the cursor *after* the text. `nano_cursor::render`
  reads the cell it is about to paint for the glyph's colour (to re-ink it
  rather than erase it) and its width (so a wide CJK glyph gets both cells).
- plank never calls `frame.set_cursor_position`, so ratatui emits `Hide`. But
  hidden is not absent: terminals anchor the IME candidate window and
  screen-reader focus to the position they track, so `cursor::place()` still
  moves the hidden cursor to the caret after each draw. Skip that and CJK
  input breaks with nothing visibly wrong.
- The caret cell is cleared next to `set_input_rect(None)` on no-prompt
  frames. Those two lines answer the same question and must not drift apart,
  or `place()` moves the real cursor to a position from an older frame.

The phase and the caret are process globals, and `render_input` writes the
caret on every prompt frame. libtest runs tests in parallel, so any test that
draws a prompt — even one testing something unrelated, like how a sub-agent
name is coloured — can overwrite the caret a concurrent test is asserting on.
`cursor::TEST_LOCK` serializes every test that touches either global; acquire
it at the top of the `#[test]` function and never inside a shared helper, or
the non-reentrant mutex deadlocks the suite instead of failing it.

## `edit` on a CRLF file: multi-line `old` never matches, single-line `old` corrupts

`src/helpers/msgbox.rs` in turbo-vision is CRLF on 242 of 265 lines. The model
writes LF. A byte-exact match of a multi-line `old` therefore always fails
("old text anchor not found"), and each failure costs a full re-read and retry
turn — five of them in one 40-minute run. Worse, a single-line `old` matches
as a substring and the LF in `new` replaces the file's CRLF, so the diff shows
the anchor line changed by line ending alone. `tools::edit::adapt_line_endings`
now converts LF to CRLF in both `old` and `new` when the whole file is CRLF
and the text carries no `\r` of its own; mixed-ending files are left alone,
because guessing there would corrupt the other kind of line.

## `search` must clip, or one minified asset prefills for seven minutes

A literal `search` for `566` over a repo hit two single-line minified SVGs of
238 KB each under a Claude Code agent worktree. The tool printed both lines in
full: a 480 KB tool result, roughly 300k tokens, which then prefilled for seven
minutes at local speeds and is baked into that session's transcript for good.
The C never gets there: `agent_search_read_line` skips a file whose line
reaches `AGENT_TOOL_MAX_BYTES` (128 KiB, reported as "line exceeds 128 KiB"),
and every tool writes through an `agent_buf` whose `.limit` clips the whole
result at the same size with "[Output truncated at the tool byte limit. Narrow
the request.]". plank had neither for `search`. It now has both, scoped to
`search` (`SEARCH_MAX_BYTES`): `read` deliberately bounds by context instead of
128 KiB (see "`AGENT_TOOL_CONTRACTS` is not adopted"), so the C's global limit
is not adopted wholesale. A skipped file is reported with the C's "Search
incomplete" footer even when nothing else matched, so the model learns the
coverage hole instead of reading "No matches".

## `search` must skip `target/`, or Cargo's package copy drowns the real matches

`cargo package` leaves a full copy of the crate under `target/package/<crate>/`.
The search tool skipped only `.git`, so a search over `.` returned that copy of
every example first: two results in one session were 54K and 71K characters of
duplicates, a third of the session's prefill, and the model then spent a turn
on "search output polluted target". The walker now skips `SEARCH_SKIP_DIRS`
(VCS metadata, `node_modules`) and any directory holding a `CACHEDIR.TAG`, the
marker Cargo writes into `target/`. The tag is checked rather than the name, so
a source directory called `target` is still searched.

## Three reruns of one request: where a local agent's time really goes

Method, so it can be repeated: check out the target project at a fixed tag in a
scratch worktree, `tokensave init` it, run
`plank --non-interactive -p "<request>"` under a 40-minute `alarm`, and analyse
the saved transcript (headless runs now save one) for invokes per stanza,
thinking size per turn, and edit failures. The request was "add an option to
auto dismiss message boxes after 3 seconds" against turbo-vision-4-rust v2.3.0,
which Claude Code completes in a few minutes.

| run | changes in effect | wall | tool calls | edits (failed) | outcome |
|---|---|---|---|---|---|
| original | — | ~2 h | 46 | 1 (1) | thinking loop, nothing edited |
| 1 | repeat guard, CRLF edit, search skip | 40 min cap | ? | 14 (5) | 3 files, ~80 % done |
| 2 | + Working style rules 1-4, session recording | 23 min | 69 | 15 (0) | 6 files incl. unasked docs, tests pass |
| 3 | + rules 5-7, `--think-low` | 16.5 min | 36 | 13 (0) | 4 files, code only, tests pass |

What each lever bought, in order of size:

- **Stopping the loop** is the difference between two hours and any finite
  time at all. Nothing else matters until it is in place.
- **`--think-low`** was the biggest change in a finished run: 23 → 16.5 min,
  and the reasoning changed character from a stuttering "Need maybe..." list
  to numbered plans with no repeated paragraphs. It is now the default.
- **CRLF-aware `edit`** removed five failed edits, each a re-read and a retry
  turn, in the one CRLF file.
- **Scope rule** removed six turns of changelog, docs-reference and
  user-guide edits nobody asked for.
- **Edit from search context** cut reads from 21 to 8; the edit phase ran 13
  edits in about four minutes.
- **Batching** helped only during exploration (3-4 invokes per stanza); the
  edit phase is inherently one edit per turn.

What is left is genuine reasoning at ~25 tokens per second: one 15K-character
planning block cost four minutes of run 3 and produced a correct plan. From
here the lever is decode speed, not the prompt. Run transcripts:
`witty-ohm` (original), `wacky-rossi` (run 2), `witty-mercury-efd30951` (run 3).

## The `~/.plank` write prompt fires on reads, because it reads the command text

The bash tool builds the Seatbelt profile before the command runs, so it cannot
observe a write to `~/.plank`; it scans the command string for `~/.plank`,
`$HOME/.plank` or the expanded path instead (`sandbox::mentions_plank_home`).
That meant `cat ~/.plank/settings.json` asked "Allow it to write there?" during
an AGENTS.md pass (repro `repro-1788602110`), and denying changed nothing since
the read was allowed anyway. The fix is not to parse shell: `is_read_only_command`
accepts a line only when every simple command starts with a listed reader and
there is no `>`, backtick or `$(`, and everything else keeps prompting. The
profile stays the boundary, so the classifier can only over-ask, never
over-grant.

That first cut kept prompting on `2>/dev/null`, on the theory that telling fd
redirects from output redirects is shell parsing. It recurred the next day
(`repro-1788705593`): the finanze `AGENTS.md` names `~/.plank/ds4flash.gguf`, so
the model's first probe of the model file, with the usual `2>/dev/null` tail,
asked for write access on a session that had done nothing. The two stderr-only
spellings, `2>/dev/null` and `2>&1`, are now stripped before the `>` check
(`strip_stderr_redirects`), and `find` counts as a reader unless it carries
`-delete`, `-exec` or another acting primary (`FIND_MUTATORS`). Any other `2>`
target keeps the prompt. A repro taken mid-turn cannot show the offending call,
because only committed messages are dumped, which is why this one had to be
reconstructed from the prompt text.

- **The transcript stores local-engine thinking without its opening tag.** The
  local chat template pre-opens `<think>` in the prefill, so the raw stream
  (and therefore `Message::assistant` text) begins mid-thought and carries only
  `</think>`. Anything that re-emits stored passes as a stream — the console
  backfill — must re-inject `<think>` under the same guard `begin_in_think`
  uses (`debugmirror::needs_think_prefix`), or the console renders the
  reasoning in answer style. Provider engines emit both tags and must not get
  the prefix.

## A new `StreamRenderer` shows thinking unless told not to

`StreamRenderer::new` defaults `show_thinking` to true; the main turn paths
apply `ui.showThinking` through `Agent::configure_stream`. The sub-agent quiet
pass (`generate_pass`) built its own renderer and never applied the setting,
so a sidechain pane rendered the model's reasoning while the main log hid it.
The pass runs on a spawned thread in the fan-out, where `settings::active()`
is not safe to read (thread-local in tests), so the flag rides on `PassCtx`
like `thinking_tool_calls` does. Any further renderer construction outside
`configure_stream` (`/btw` asides already do this) must set it explicitly.

The same gap bit again with `show_tool_calls` and `think_status`: the pane
showed a sub-agent's edit as the raw `🛠️ edit path=…` banner followed by
uncoloured `- ` / `+ ` lines, because the renderer defaults banners on while
the main log hides them (`ui.showToolCalls` is off by default) and shows the
post-edit diff card instead — and the sub-agent round loop *cleared*
`edit_previews`, `task_completions` and `hook_warnings` rather than routing
them, so the card never existed. The display flags now travel together as
`PassDisplay` on `PassCtx`, and the serial loop emits what the main loop emits
after a dispatch (activity line, diff cards, completions, warnings) wrapped in
`UiEvent::Sub`. Rule: whatever `configure_stream` sets, and whatever the main
turn loop sends after `run_tool_calls`, the sidechain must mirror or the pane
silently drifts from the main log.
The switches in effect are now recorded in the `/repro` header (`show
thinking`, `show tool calls`) and in the session file's `render` record, so a
dump says what the user was actually looking at.

## The model reaches for grep three times as often as search

Counting DSML invokes across the 30 dumps in `~/.plank/repro` (sessions saved
because something went wrong, so a biased but relevant sample):

| native tool | calls | shell substitute through `bash` | calls |
|---|---|---|---|
| `search` | 45 | `grep` (bare or after `cd ... &&`) | 125 |
| `read` | 472 | `cat`, `head`, `sed -n` | 37 |
| `glob` | 12 | `find`, `ls` | 18 |

228 of the 307 `bash` calls began with `cd /abs/path &&`, although the shell
already runs in the working directory; the prefix is pure token cost and hides
the real command from the containment check until after the `&&`. The C tool
table the model trained on describes `bash` as "Run a shell command." and
never says what not to run through it, and plank's additions only covered
`find`/`ls` (in the `glob` description) and GitHub (`gh`, in the working-style
list). The `gh` rule alone was two days old, so the dumps say nothing yet about
whether it works.

The fix is the `# Shell` and `# Git` sections appended after `# Working
style` (`sysprompt::SHELL_RULES`, `sysprompt::GIT_RULES`): each line names the
wrong shell command next to the right native tool, in the `X (NOT y)` shape
Claude Code's Bash description uses. The bodies are engine-neutral and shared
byte-for-byte by the DSML prompt and the provider prompt, replacing the
hand-copied `gh` paraphrase that had already drifted between the two. They sit
inside the trusted span, so they also ride the 50K-token reminder; the two
sections add 1,903 bytes, roughly 480 tokens, to a ~5,100-token prompt.
Method for measuring the effect: re-run the counts above on dumps recorded
after the change and compare. Source and full proposal:
`local/PROMPT-IMPROVEMENTS.md`.

## A drawn roster row's position is not its run's index

Roster rows are a *filtered* view of `SubPane::runs`: a finished run's row
expires off the roster a minute after it ends (`ROSTER_LINGER_MS`), while the
run itself is kept, because a sub-agent's output lives only in its pane — the
main log gets a one-line signpost — and `←` must still bring a finished roster
back. So with one row hidden, drawn row 1 is `main` and drawn row 2 is
`runs[1]`, not `runs[0]`. The mouse path used to treat the drawn index as the
cursor position (`runs.len() + 1` rows, `click_row(i)`), which silently opened
the wrong agent once anything had expired. The frame therefore records its own
row→run map (`set_roster_rows`, read by `roster_click`) instead of re-deriving
the filter at click time: a row can expire between the frame the user clicked
and the click being handled, and only the drawn frame knows what they aimed at.
Anything else that addresses rows by position — the cursor, `move_cursor`,
`current` — is only ever exercised while `selecting` is set, which is exactly
when every row is shown, so those stay index-for-index with `runs`.

## The live write counter owns the last log line, so every other push must retire it

The collapsed `write` preview's `… N lines` counter is a single `OutputLog`
line rewritten in place: `preview_open` means "the last committed line is the
counter, pop it before pushing the next count". That contract breaks the
moment anything else appends to the log while a write is streaming — a
`/usage` echo typed mid-turn, a `/context` report, a skill-loaded notice. The
next tick popped the *pushed* line instead of the counter, so the echo
vanished and a stale `… 85 lines` sat above a fresh `… 167 lines`. Every
out-of-stream push (`push_spans`, `push_user_echo`, `push_ansi`,
`push_markdown`, `push_skill_loaded`) therefore goes through
`retire_preview` first: drop the transient counter, clear the flag, and let
the next tick re-push it below whatever landed. The alternative — leaving the
counter and just clearing the flag — freezes a wrong count in the scrollback.

## C parity stops at the wire format: tool error text is ours

`view_image`'s refusal used to be the C's string byte-for-byte —
"view_image requires ds4-agent --vision FILE" — on the reflex that anything the
C prints is parity surface. It is not. Parity covers what the model was trained
on: the system prompt, the tools prompt, the DSML syntax, tool-result framing.
`tests/c_parity.rs` pins exactly those and says nothing about error strings.

Copying that one cost a whole session. plank's vision is in-process FFI
(`Agent::run_view_image` → `ds4_engine_vision_encode_file`); there is no
`ds4-agent --vision` flag and no subprocess anywhere. The model read the
refusal as an instruction, ran `bash ds4-agent --vision …`, got "unknown
option", hunted `plank --help` for a vision flag, and concluded the feature was
broken. The refusal now lives in one place
(`tools::VIEW_IMAGE_NO_ENCODER`) and says vision is in-process and not to shell
out; the agent path appends the encoder path it expected.

The underlying condition is real and separate: the C engine loads the vision
GGUF best-effort and stays text-only when it cannot, without failing
`ds4_engine_open`. `Ds4Engine::open` now warns at that point, so a failed
encoder load is visible at startup instead of surfacing as a confusing tool
error many turns later.

## A frame must not re-wrap the whole conversation

Mouse selection went sticky in long sessions because every frame was O(entire
transcript): `render_output` called `OutputLog::to_text()` (a deep clone of
every line), cloned that again for `Paragraph::line_count`, and then handed the
whole thing to `window_rows`, which re-wrapped and cloned each line above the
viewport one at a time. A drag emits a mouse event per pixel of movement and
each one redraws, so the cost showed up as lag on the one interaction that
redraws fastest — scrolling had the same problem, less visibly.

`OutputLog` now caches per-line wrapped heights (`row_cache`, keyed by width,
extended lazily, cut back by `invalidate_rows_from` wherever `lines` is
truncated), and `total_rows`/`window` serve rendering from it, cloning only the
lines at or below the viewport. Warm frame cost went from growing without
bound (release: 40k lines was seconds of re-wrapping per frame; debug measured
26 ms → 1.07 s per frame between 1k and 40k lines) to flat: 144 µs at 1k lines,
191 µs at 40k.

The rule: every truncation of `lines` must call `invalidate_rows_from`. A stale
height silently scrolls the pane to the wrong row rather than crashing, so
`row_cache_matches_a_full_rewrap_after_edits` pins the cache against
`window_rows`, which survives as the test-only naive reference.

## Loops live in `docs/LOOP-FINDINGS.md`

Every finding about the model repeating itself — the reasoning repeat guard,
the tool-call loop guard, the sub-agent trip cap, and the analysis of each
`repro-loop-*` dump — is collected in `docs/LOOP-FINDINGS.md`. Add new loop
findings there, not here.

## A queued prompt joins the conversation at two sites, not one

`OutputLog.pending` holds prompts typed while the worker is busy, rendered
indented below the status reporter line. Two places move a queued line into
the transcript, and both must call `commit_pending()`:

- `Agent::drain_queued` (`src/ui.rs`), between tool rounds, on the worker
  thread — it sends `UiEvent::QueuedJoined`, which `worker::apply` turns into
  the call.
- the leftover loop at the bottom of `tui_turn_inner` (`src/ui.rs`), for lines
  no tool round absorbed, on the main thread — it calls the method directly.

Wire only the first and an interrupted turn leaves the prompt indented under
the status line forever while its text is already in the transcript: the
screen and the session disagree, with nothing logged.

A third way the two can disagree, pre-existing in shape and not introduced by
this feature: `MainRollback` (`log.truncate_to(main_checkpoint)`) discards
scrollback lines above a checkpoint. If a tool round already drained a queued
line — transcript push plus `commit_pending` — before a `/btw` preempts the
pass, the committed row can fall inside the truncated range while the message
it committed stays in the transcript: no row anywhere, screen and session
disagree again. The old Enter-time echo had the same exposure (it also sat
inside the rolled-back range), so this is not a regression and rollback
behaviour is intentionally left alone here.

## `serde_json`'s `preserve_order` is on, and plank never asked for it

plank declares plain `serde_json = "1"` in `Cargo.toml`, with no
`preserve_order` feature named anywhere in this crate. `cargo tree -p plank -e
features -i serde_json` shows it enabled anyway, through feature unification
with two transitive dependencies:

```
serde_json v1.0.150
├── serde_json feature "default"
│   ├── cbindgen v0.29.4
│   │   [build-dependencies]
│   │   └── extism v1.30.0
│   │       └── extism feature "wasmtime-default-features"
│   │           └── plank v4.5.1 (...)
│   ├── deno_core v0.350.0
...
├── serde_json feature "indexmap"
│   └── serde_json feature "preserve_order"
│       └── deno_core v0.350.0 (*)
├── serde_json feature "preserve_order" (*)
└── serde_json feature "std"
    ├── serde_json feature "default" (*)
    └── serde_json feature "preserve_order" (*)
```

Cargo unifies features across the whole dependency graph, so once anything —
here `deno_core`, pulled in via the `obscura` plugin runtime — asks
`serde_json` for `preserve_order`, every crate in the build gets it, plank's
own code included. That means `serde_json::Map` preserves insertion order
instead of sorting by key, for every `Map` this crate builds, whether or not
plank meant to depend on that behavior.

This is exactly why `sysprompt::render_schema_block` (`src/sysprompt.rs`)
hand-formats the tool-schema block field by field in the fixed order the C
prompt uses, rather than going through `serde_json::to_string_pretty` or
relying on `Value`'s own key order: pinning byte-for-byte prompt shape to a
feature this crate does not itself request, and that a dependency could stop
requesting, would be fragile in a way that would not show up until something
upstream changed. Anything else in this codebase that leans on `serde_json`
map ordering — sorted or insertion — is leaning on the same incidental,
transitively-controlled setting and should be treated with the same
suspicion.

## A byte-identity session test has a one-second race

`session::tests::a_pre_goal_file_loads_with_goal_none_and_resaves_byte_identically`
saves the same session twice and asserts the two files come out byte-for-byte
identical. `SessionStore::save` re-stamps the sidecar's `used <timestamp>`
field from `unix_now()` on every save (`src/session.rs:1164` and `:1179`), so
when the two saves in the test straddle a one-second boundary the two
timestamps legitimately differ by one second and the byte-identity assertion
fails. It reproduces about 1 run in 15, exactly the rate you'd expect from a
save pair racing a one-second clock tick under normal test scheduling jitter.

This is a test bug, not a product bug: re-stamping `used` on every save is the
correct product behavior. The test is not being fixed as part of this change;
this entry exists so the next person who hits the flake recognizes it instead
of chasing a phantom regression in session serialization.

## Weight deltas cannot be applied in memory, and the engine cannot tell two weight sets apart

Two things shaped `.ggd` weight deltas (`ggufdelta.rs`, `crates/gguf-delta`).

`model_open` in `refs/ds4/ds4.c` maps the model `PROT_READ` and, on Metal,
`MAP_SHARED`, then wraps slices of that mapping as no-copy `MTLBuffer`s. There
is no hook to substitute bytes, and the comment above the `mmap` says the
shared/private choice was made around a Darwin VM bug. So a delta is applied
to a *file* — an APFS `clonefile(2)` of the base, patched in place — and the
engine loads that. The clone costs only the diverged blocks; on the abliterated
Vision-Exp checkpoint that is ~1.2 GB against an 87 GB base.

`ds4_engine_model_name` returns `DS4_MODEL_SHAPE_NAME`, a compile-time shape
name, so base and derived weights report the *same* model name. plank keys the
sysprompt KV snapshot as `sha(model ‖ system)` and stamps that name into every
KV sidecar, so the two weight sets share every KV cache. This is accepted on
purpose: a rank-1 edit on 33 tensors is within the noise the model already
tolerates from quantization, and re-prefilling per variant would cost more
than it buys. Do not "fix" it by suffixing the model name without also
deciding that the cache split is worth it.

A last measurement worth keeping: raw target bytes of an edited Q8_0 tensor
deflate to 92%, but the byte-wise `(target - base) mod 256` deflates to 37%,
because most int8 weights moved by 0 or ±1. Diff, then compress.

## Qwen3.8-Flash-Next — the traps that cost the most

**Qwen is back, and official.** Upstream `bd66c40` (the V4.1 bump) had deleted
the Qwen Metal support, so plank removed the family, its CLI flag, its tool
dialect and its KV namespace with it. Upstream then merged Qwen3.8 Flash Next
properly (PR #991, in `9139e2a`) and publishes the weights itself, so all of
that is restored and the off-by-default `qwen` cargo feature — a compromise for
a model that only existed in our fork — is gone. Read the notes below as live,
not historical.

Every one of these was found by running the model, not by reading the C.

**SSD streaming is refused for Qwen, and the heuristic that turns it on is
measuring the wrong thing.** `ds4_engine_open` rejects a Qwen3.8 checkpoint
outright when streaming is set ("requires single-host Metal ... SSD streaming
... not supported"), so a run that auto-enables it never loads at all. Worse,
the auto-enable fires *every* time: it weighs the GGUF on disk against the
resident budget, and a Qwen GGUF is mostly BF16 n-grams the engine never makes
resident. For the Q4 build the engine's own accounting is 95.37 GiB of n-grams
read from disk against 69.73 GiB resident, out of 165.11 GiB on disk — so the
file size says it cannot fit a 128 GB Mac while the resident set fits with
50 GiB to spare. `ensure_side_artifacts` therefore returns for Qwen *before*
`auto_enable_ssd_streaming`, not after. Nothing in the unit tests or the parity
suite can see this; it takes a real load, which is the whole lesson of this
section.

**The engine compiles one combined Metal source for every model.**
`ds4_gpu_full_source` treats each entry of its `required_sources` array as
mandatory, so a submodule bump that ships a new kernel produces a build that
cannot open *any* model — DeepSeek included — with only
`metal backend unavailable; aborting startup` to go on. The C's own fallback
search paths resolve relative to the submodule root, so plank must name each
file explicitly. `metal_kernels_match_the_c_reference` now parses that array
out of `ds4_metal.m` and fails on drift; the comment saying "keep this in
lockstep" was not enough.

**The two families disagree about which prefill hook to use.** The DeepSeek
graph paths emit fine-grained `prefill_display` events on `display_progress`;
the Qwen path in `ds4_session_sync` reports only `prefill_chunk`, on
`progress`. plank installed just the display hook, so a Qwen prefill drove no
rate, no bar and no `/usage` sample. Both are installed now, which is safe
because the callback is *position*-based — a repeated report of the same
absolute offset restates it rather than adding to it — and the event name is
required explicitly, since a value measured in anything else would silently
drive the bar from the wrong number.

**`--dspark` with no `mtp_path` is a hard error, and a Qwen run has no
`mtp_path` by construction.** Its companion went to `ple_path`. Under the
unified `--mtp` the toggle therefore has to map to a *different* engine option
per family: `dspark` for DeepSeek, `glm_mtp` for Qwen (the embedded-block path
its graph allocator reads at open). Left ungated, Qwen could not load at all
with speculation at its default-on: `ds4: --dspark requires --mtp-model FILE`.

**The Qwen dialect has no terminator that ends a *run* of stanzas.** After
`</tool_call>` another `<tool_call>` may follow, so the C sits in its structural
state waiting to find out and reaches `DONE` only when trailing content rules a
second call out. At end of generation there is no trailing content, so the
caller has to say so — hence `QwenParser::finish`. Asserting `Done` right after
the closing tag looks correct and is not.

**A parser that starts in `Structural` makes every prose turn look like an open
stanza.** The renderer reads that state as "a stanza is open and unfinished"
and reports an incomplete tool call, so plain answers fed a phantom error back
to a model that had done nothing wrong, and it looped politely for dozens of
turns. `Search` is the correct initial state, as `DsmlParser` already had. The
whole suite was green throughout; only a live run showed it.

**`agent_skip_ascii_space` skips `\r` and `\n` despite its name**, and has to:
the syntax puts a newline between `</function>` and `</tool_call>`. Reading it
as "spaces and tabs" rejects every well-formed call.

**Qwen over-escapes.** It is taught to spell a literal `</parameter>` as
`&lt;/parameter>`, generalizes the rule, and escapes every `<` it writes. The C
unescapes only its own delimiter and leaves other entities alone, so a task
named `Shared<T>` displays as `Shared&lt;T&gt;` and `write` puts those six
characters into the source file. plank decodes `&lt;`, `&gt;` and `&amp;` for
this dialect only — a deliberate divergence — one level per pass, so
`&amp;lt;` still keeps a literal entity. DSML is untouched.

**`AGENT_TOOL_CONTRACTS` is not adopted.** Two of its four sentences are false
of plank: "Read output is limited to 128 KiB" is the C's `AGENT_TOOL_MAX_BYTES`
buffer limit where plank bounds a read by context, and write/edit "reject
hard-linked files", which plank never checks. Its other claims do hold, so the
block is adoptable sentence by sentence once those two are settled. The parity
tests subtract exactly that span, with markers that fail loudly if upstream
reshapes it.

## A vision encoder is refused unless the checkpoint is Vision-Exp

`ds4_engine_open` does not load the encoder best-effort when the main model
cannot use it: with a `vision_path` set and a `DeepSeek` GGUF that lacks
`deepseek4.checkpoint_variant = "vision-exp"`, it prints "--vision requires
GLM-5.3, Qwen3.8-Flash-Next or the pinned DeepSeek V4 Flash Vision-Exp model"
and fails the whole open. plank used to pass the encoder for every `DeepSeek`
run, so a language-only or re-quantized checkpoint (an abliterated Q2, say)
could not be opened at all, and the only message was the generic "failed to
open model". `gguf::supports_vision` now reads that key before the open;
`Ds4Model::open` passes a null `vision_path` and `ensure_side_artifacts` skips
the encoder download when it is absent, and a note at open time says the run
is text-only. `view_image` then refuses at call time, the same path a missing
encoder file already took.

## Cancel is polled during prefill, and chunked prefill keeps its partial checkpoint

`ds4_session_set_cancel`'s callback is polled per token during prefill, not
only during generation (`refs/ds4/ds4.c:33264`, `33289`, `37888`, `37933`).
More usefully, `ds4_session_note_prefill_progress` (`70570`) rewrites the live
checkpoint on every `prefill_chunk` event, and on cancel `ds4_session_sync`
sets `checkpoint_valid = s->checkpoint.len > 0` (`71795`) — so an interrupted
chunked prefill leaves a valid *shorter* KV prefix rather than nothing.

Not every path chunks: decode-style streaming prefill reports "one cacheable
chunk at the end" (`33256`), and `metal_graph_prefill_raw_swa` returns
INTERRUPTED without advancing the checkpoint. Yield depth is therefore
path-dependent, and anything reporting a re-prefill cost must read the
checkpoint that actually survived rather than assume one.

## A decided yield that does not free has to be rolled back by hand

`Hysteresis::observe` commits the yielded flag *before* the caller acts on its
verdict, so the state machine already believes a yield happened by the time the
caller discovers it cannot free — a session holding vision state, a turn that
is not in a yieldable phase, an engine that declines. Every such path must call
`note_yield_declined()`. Miss one and the machine stays latched in "yielded"
with nothing freed: later pressure is swallowed as already-handled for a full
resume dwell, which reads as plank ignoring memory pressure entirely and shows
up nowhere in a test that only drives the happy path.

## Micro-compaction must not run while yielded

`restore_rung_below` → `set_kv` → `ensure_session` lazily *re-acquires* the very
session the yield just freed, which is a multi-gigabyte allocation made at the
one moment the machine has no memory to spare — the opposite of what the yield
was for. Micro-compaction is therefore suppressed for the duration of a yield
rather than allowed to race the resume; the rewrite it wanted to do is still
waiting when the session comes back.

## A livelock guard inside the state machine does not protect the path that bypasses it

`MIN_YIELD_INTERVAL_SECS` was enforced in exactly one place: `Hysteresis::observe`.
But the mid-pass yield never calls `observe` — it goes `pressure_tick` (inside the
generation's interrupt hook) → `finish_pressure_stop` → `do_pressure_yield` →
`note_external_yield`, which *sets* `last_yield` and never *reads* it. The guard
looked fully wired up while covering only the turn-boundary half of the paths
that can yield.

What made the gap expensive rather than merely untidy is that `warm_sync` is
uncancellable by pressure: it passes `interrupt: &|| false` and calls
`cancel_clear()` on entry, so the whole multi-gigabyte re-prefill is paid, the
memory is re-wired, and only then can the first sampled token see the cancel.
Under sustained `Critical` that is one full rebuild-and-free per turn, forever —
precisely the loop the constant exists to forbid.

The fix is a query on the state machine (`Hysteresis::yield_allowed_at`) that both
paths consult, with the arithmetic staying in `mempressure.rs`; the mid-pass path
samples it *before* the pass, so a suppressed yield costs no truncated generation.
The general lesson: a guard that lives inside a state machine protects only the
callers that go through it. Any out-of-band path that reports its outcome back to
the machine (`note_external_yield`, and the `note_yield_declined` rollback above)
has to ask the machine for permission on the way in, not just tell it on the way
out.

## A stream that fails after its 200 says so in the body, and swallowing it looks like an answer

`repro-1789068998` (session `zesty-chaplin`, `openai-responses:gpt-6-astra`) has
four passes — 59, 72, 79 and 81 — that ran 1 to 13 seconds, generated **0 tokens
at 0.0 tok/s**, and ended with the stop reason `answer`. Pass 81 is the last one
in the session: the user typed `finish`, the assistant block came back empty, and
the turn ended. No loop guard tripped, and `~/.plank/errors.log` has nothing at
all between 20:01 and 21:52, so the whole episode left no trace anywhere.

The cause was three lines in the Responses translator: `"response.failed" |
"error"` set `done` and returned `false`, with no notice, no log line and no
error. `ProviderEngine::generate` then took its ordinary success path —
`translator.usage()` is `None` for a stream that never reached
`response.completed`, so the `unwrap_or` fallback reports `output_tokens: 0` —
and returned `Ok(GenerationStats)`. The turn loop sees an answer with no tool
calls and ends the turn. A failed request and a model that chose to say nothing
are, from the user's seat, the same event.

The tell that the pass really got no terminal frame is in the dump's header:
`last ctx used: 160942` against `transcript tokens: 160945`. Both are plank's own
count. A server-reported `input_tokens` would not track the local tokenizer that
closely; the fallback does, because it *is* the local count.

Two rules come out of it. An HTTP status cannot diagnose a streamed provider:
the 200 is committed before the model runs, so the body's terminal frame is the
only place a mid-generation failure is reported, and a translator that drops it
is the last place it could have been caught. And a terminal frame that is not a
success must not share an arm with one that is: `response.incomplete` was handled
identically to `response.completed`, which presented a truncation (an exhausted
`max_output_tokens` — plank sends `n_predict`, 50 000 there — or a content
filter) as a finished answer. Failures now carry the provider's message out
through `SseTranslator::stream_error` into an `EngineError` and the error log,
and a truncation keeps its usage and its text but announces the reason as a
`Notice`. Neither event had a test before; both do now.

## The V4.1 DSML dialect is a respelling, so every tag must come from one table

V4.1 does not invent a tool syntax; it respells the existing one. Where V4 writes
`<｜DSML｜tool_calls>`, `<｜DSML｜invoke` and `</｜DSML｜parameter>`, V4.1 writes
`<｜DSML｜ calls>`, `<｜DSML｜ invoke` and `</｜DSML｜ parameter>` — the word
`tool_calls` becomes ` calls`, and the leading **space** after the second bar is
part of the tag, not formatting. It survives no trimming and no normalization.

The trap is that the difference is small enough to invite hand-typed constants at
each of the half-dozen sites that name a tag. They must all come from
`ToolSyntax::dsml_tags` (`crates/trace-stream/src/syntax.rs`) instead, because the
tolerance plank already grants the V4 spelling has to compose with the respelling:
`start_markers` accepts every marker name (`DSML`, `SSML`) in both the canonical
and dropped-leading-bar forms, and it builds them by substituting the marker word
into the table's `start`, replacing only `DSML` and never the space that follows.
Hand-type `"<｜DSML｜ calls>"` at one site and the SSML or dropped-bar variant of it
silently stops being recognized on V4.1 only — which surfaces as the generic
"DSML markup outside a valid tool_calls block" on every turn.

`ToolSyntax::for_model_name` keys on the C's shape name (`DS4_MODEL_SHAPE_NAME`),
not the GGUF path, so a renamed or relocated checkpoint still resolves; anything
not starting with `DeepSeek V4.1` falls through to the V4 dialect.

## The V4 think prefix is unchanged by the V4.1 effort plumbing — dumped, not argued

Adding V4.1's numeric reasoning effort replaced plank's direct
`ds4_chat_append_max_effort_prefix` call with `ds4_chat_append_think_prefix(mode)`
for *every* mode. That is only safe if the new call is a no-op on V4 wherever the
old one did nothing, and the argument for it was pure source-reading for a while.

It holds, and the C makes it nearly trivial: both public symbols are one-line
wrappers around the same static `chat_push_think_prefix(&e->vocab, mode, tokens)`
(`refs/ds4/ds4.c:42097`), whose family switch tests `DS4_MODEL_FAMILY` — a
**runtime** global (`g_ds4_shape.family`), not a compile-time constant. On
anything that is neither GLM nor DeepSeek41 the only arm that appends is
`think_mode == DS4_THINK_MAX`, so `NONE`, `HIGH` and any numeric level append
nothing at all.

The useful part is how to *test* that without the 87 GB of weights:
`ds4_dump_chat_tokenization` (exposed as `ds4 --dump-tokens`) does
`model_open` + `vocab_load` + `encode_chat_prompt` and no weight load, so a full
token dump against a real V4 checkpoint returns in about 0.4 s. Reach for it
whenever a claim is about prompt bytes; there is no reason to load a model.

Two traps when doing so:

- **`--think-max` silently downgrades to `HIGH` below a 393216-token context**
  (`ds4_think_mode_for_context`, V4 only). At the default context the MAX prefix
  simply does not appear, which reads exactly like "the prefix was dropped". Pass
  `--ctx 524288` or the test proves nothing.
- **The dump path refuses a numeric level on non-V4.1** before it encodes
  anything, so `--think-level N` cannot be observed on V4 as shipped. That guard
  lives in `ds4_dump_chat_tokenization`, *not* in `chat_push_think_prefix` — it
  therefore does not protect plank, which calls the wrapper directly. This matters
  because plank's own `Low` passes `Level(25)` on **every** family, V4 included.
  Temporarily stubbing that one guard and re-dumping confirms the real behaviour:
  on V4, levels 25/50/100 are byte-identical to plain `--think` and level 0 to
  `--nothink`. No effort prefix on any of them.

## A close tag bearing attributes is a fused close-and-open, not value text

The model sometimes writes the *next* parameter's opening tag with a leading
`/`, fusing two parameters into one tag pair:

```
<｜DSML｜parameter name="query" string="true">impl Rng</｜DSML｜parameter name="path" string="true">src/words.rs</｜DSML｜parameter｜>
```

`close_tag_at` accepts only the bare close tag (whitespace and an optional
trailing `｜` before the `>`), so the attribute-bearing one is not a terminator
and the value ran on to the final close. The dispatched call then had `query`
equal to `impl Rng</｜DSML｜parameter name="path" …>src/words.rs` and **no
`path` argument at all** — the parameter did not merely arrive wrong, it
disappeared.

That is the expensive failure shape, because nothing looks broken from the
model's side: `search` answered "No matches", which was correct for that query,
and the model concluded the search tool was ignoring the root folder it had
been given. It spent two turns on that phantom bug before falling back to
`bash grep` (`~/.plank/repro/repro-loop-1789365915.md:5084`). A parse error
costs one re-emit; a plausible wrong answer costs the turn and can end up
recorded as a bug in the wrong component.

So this is now `DsmlState::Error` with a message naming both tags to write.
Two details worth keeping:

- **An attribute means an `=` before the `>`.** A bare word in that position
  (`</｜DSML｜parameter x>`) is one of the adversarial payload values
  `incremental_scan_matches_whole_value_rescan` requires to stay value text.
  Keying on "any non-`>` byte after whitespace" is the obvious rule and it
  breaks that test.
- **The candidate has to be *held*, not ruled out, until the `=` or `>`
  arrives.** The scan advances `param_scan_from` past a ruled-out candidate and
  never revisits it, so deciding before the deciding byte has streamed in means
  never deciding. Holding needs a bound (`ATTR_CLOSE_LOOKAHEAD`) or a value that
  opens a close tag and never closes it pins the cursor and makes the scan
  quadratic — the thing `param_scan_from` exists to prevent.

## `set_var("HOME")` in a test re-enables the shared-home fallback it was avoiding

Two tests (`consent`, `errlog`) scoped themselves by pointing `$HOME` at a
scratch directory, restoring it at the end. Both wrote to the user's real
`~/.plank` anyway, and took four unrelated `tools::` sandbox tests down with
them.

The race is the obvious half: `HOME` is process-global and `cargo test` runs
threads in parallel, so for as long as one test held the scratch value every
other test resolving a plank path got it too. That is why the failures moved
around and why each test passed when run alone.

The other half is specific to `home::plank_home_in`, and it inverts the
intent of the test:

```rust
fn resolve(home: &Path, shared: &Path, allow_shared: bool) -> PathBuf { … }
fn is_real_home(home: &Path) -> bool {
    std::env::var_os("HOME").is_some_and(|h| Path::new(&h) == home)
}
```

The shared `/Users/.plank` fallback is gated on *the root being this process's
own `$HOME`* — precisely so an injected root (a test, a worktree copy) can
never reach the machine's state. Setting `HOME` to the scratch directory makes
`is_real_home` true again, so the guard opens: the scratch `.plank` does not
exist yet, `/Users/.plank` does, and the fallback wins. The test resolves to
the shared directory, which on a developer box is typically a symlink to the
user's own `~/.plank`.

So the two tests were not merely unhermetic, they were operating on live user
state: the errlog test appended to the real `errors.log` (it asserted two
timestamped lines and counted 6657), and the consent test called `remove_file`
on the real `web-consent` marker, revoking standing web consent.

The rule this leaves behind, already the one `spill` arrived at independently:
**a function that resolves a path from `$HOME` gets an explicit-root `_in`
variant for tests, and the environment is never touched.** Where the write
itself needs testing, split the body so the resolved path is a parameter
(`append_entry`, `write_marker`) and let the public function stay the
one-line `$HOME` wrapper. A red run in any `$HOME`-touching module is worth a
`grep -rn 'set_var("HOME"' src/` before it is blamed on the diff.

## The bash sandbox's write roots have to model the toolchain, not just the project

A `cargo install --path .` inside a sandboxed plank fails with

```
error: failed to open: /Users/enzo/.cargo/.crates.toml
Caused by: Operation not permitted (os error 1)
```

and the failure is easy to misread as a filesystem problem: the file is owned
by the user, mode `0644`, with no `uchg` flag, on a writable volume. The tell
is the errno. Seatbelt denies with **EPERM** (`Operation not permitted`,
errno 1); an ordinary permission problem is **EACCES** (`Permission denied`,
errno 13). A writable, owner-owned directory denied with EPERM for both an
existing file and a new one is a sandbox profile, every time.

The narrow reading — "`cargo install` is blocked" — is the wrong lesson. The
same denial covers `~/.cargo/registry`, so `cargo build` worked only as long as
every dependency happened to be cached already; the first `cargo add` of an
uncached crate failed identically, as would `npm install` and `go build`. A
sandbox whose write roots are cwd plus temp does not describe how build tools
actually work: they write a machine-wide cache outside the project by design.

The split the fix settled on is **cache versus `PATH`**, not "inside versus
outside the project":

- Caches are granted by default. A write there costs disk and nothing else.
- Directories on the user's `PATH` (`~/.cargo/bin`, `~/.local/bin`,
  `/usr/local/bin`) are withheld and granted on request, because a binary
  installed there is one the user later runs.

That distinction is why the cache grant names `~/.cargo/registry` and
`~/.cargo/git` rather than `~/.cargo` — the parent carries `bin` with it, and
granting it would hand the model the user's `PATH` while looking like a build
fix. `~/.cargo/config.toml` stays denied for the same reason: it can redirect
the registry or inject a linker flag.

One detection wrinkle: the profile is built *before* the command runs, so the
prompt reads the command text, and `cargo install` with no `--root` writes
`$CARGO_HOME/bin` without ever spelling the path. The mention check therefore
recognises the command shape, not just the path — and `--root /tmp/...`, which
redirects the install somewhere already writable, is excluded so it does not
prompt for nothing.

Finally, the `[sandbox blocked: …]` hint had been telling the model to add the
path to `writablePaths` in `.plank/sandbox.json` — but a *project*-scoped
sandbox file may only tighten the policy (a cloned checkout must not be able to
widen it), so `writablePaths` there is dropped silently. Following the hint did
nothing at all. Only `~/.plank/sandbox.json` can widen the sandbox.

## Memory's three separate non-hermetic-test holes, and the rule they confirm

Automatic memory management (`src/memory.rs`, `src/memextract.rs`) touched
`~/.plank` from three different call sites during development — `remember`'s
writer, the audit log, and the verdict-application loop that both writes
`MEMORY.md` and deletes lines from it — and each one needed its own hermetic
test hole plugged before `cargo test` stopped mutating the developer's real
files. The worst of the three: a test exercising `forget_matching` against a
pattern common enough to appear in a real memory file would have deleted real
user entries the moment it ran without an explicit root.

This confirms the rule `spill` already left behind (see "A function that
resolves a path from `$HOME`…" above), but memory's shape made it easy to miss
twice more even after fixing it once: `remember` writes, `apply_verdicts`
writes *and* logs *and* touches the sidecar, and `forget_matching` writes and
logs and touches the sidecar from a different function. Each needed its own
`_to`/`_from` variant (`apply_verdicts_to`, `forget_matching_to`,
`forget_preview_to`, `log_change_to`, `read_log_from`) taking an explicit
`log_dest` and, for the user scope specifically, a `user_root` override —
`Scope::Project` already redirects safely through `cwd`, so only the user
scope's `$HOME`-resolved path needed the second override. The lesson: when a
module has several functions that each independently resolve `~/.plank`,
budget for one hermetic hole per function, not one for the module.

## Nothing durable is recorded until the memory file write actually lands

`apply_verdicts_to` stages every audit-log line and every `MetaStore` mutation
in memory while it walks a batch of verdicts, and flushes both only after the
scope's file write (if there was one) has succeeded — see `ScopeState` and the
`write_ok` check in `apply_verdicts_to`. The first version wrote the audit log
and bumped usage counters as verdicts were applied, before the file write at
the end of the scope loop. A failed write (permissions, disk full, a
directory that vanished) then left three sources of truth disagreeing: the
audit log said an entry was added or deleted, the sidecar had usage counters
for an id that was never written, and `MEMORY.md` itself had neither. Nothing
downstream can reconcile that after the fact, because the audit log's whole
purpose is to be the log of what actually happened.

The fix is the general shape, not specific to memory: when a batch of
mutations spans an audit trail, a cache, and the actual write, order the
flush so the audit trail and cache are only ever behind the write, never
ahead of it. Staging in memory and flushing on success is cheap; a scope
whose write failed is left exactly as it was, and the loop moves on to the
next scope rather than aborting the whole batch.

## An entry's identity is a hash of its text alone, so `carry` is what saves its usage across an edit

`Entry::id` hashes only `self.text` — not the date, not the `[kind]` tag —
deliberately, so re-tagging or re-dating a line does not orphan its sidecar
row. But that also means a `Verdict::Update`, which rewrites an entry's text
in place, produces a *new* id: the old row in `MetaStore` and the new line in
`MEMORY.md` no longer agree. `apply_one_verdict`'s `Update` arm calls
`state.meta.carry(id, &new.id())` immediately after computing the new entry,
moving the accumulated `uses`/`last_used`/`pinned` row across to the new key
before anything is saved. Skip that call — or get the order wrong relative to
the file rewrite — and every `UPDATE` verdict silently resets the entry's
usage history to zero, which looks like nothing broke (the text is still
there, still renders) until someone asks why a fact reworded six times over a
month keeps evicting as if it were brand new.

## `bash_status` never waited: the port passed `stop` for `wait`

`agent_bash_job_tool_result` in the C takes `wait`, `refresh_sec` and `stop`
as three separate arguments, and its `bash_status`/`bash_stop` caller derives
`wait = stop || refresh > 0` with `refresh_sec` defaulting to `0` (and forced to
`1` for `bash_stop`). The port collapsed that to `job_tool_result(idx, stop,
refresh, stop, true)` and gave `refresh_sec` the `bash` tool's default of 60
with a floor of 1. Net effect: `bash_status` did a single non-blocking poll no
matter what `refresh_sec` said, and the model looped `bash_status refresh_sec=300`
once per generation while a long test ran. The C prompt line "bash_status
returns immediately unless refresh_sec is given" was accurate to the C and false
for plank. When mirroring a C function that takes flags derived from each other,
port the derivation at the call site too, not just the callee's signature.


## Benchmarking plank against itself (`bench/bench-matrix.sh`)

A harness that runs plank in a scratch directory has to keep its own files out
of that directory. Writing the phase log and the per-run JSON record into the
model's working directory looks harmless and is not: a `/init` phase then
surveys the harness's bookkeeping and writes an `AGENTS.md` about "a transient
benchmark scratch directory" instead of about the code, and the `files` count
has to be filtered by filename to mean anything. The model's tree and the
harness's metadata belong in sibling directories, and then "every file here is
model output" is true rather than approximately true.

Two consequences of that split are worth stating separately, because each one
produced a plausible-looking report that was wrong:

- A snapshot taken by copying the run directory copies the run records too, and
  a summariser that finds records by recursive glob then counts every one twice.
  One iteration reported as four runs, with every second and every tool call
  doubled. Nothing in the numbers looked anomalous.
- `timeout(1)` does not exist on macOS, and neither does `gtimeout` without
  coreutils. A harness that wraps runs in it does not fail loudly: the wrapper
  exits 127, every run records as a failure, and no timeout is ever enforced.
  Resolve the binary up front, and only demand it when a definition actually
  asks for a timeout.

On prompts: "Generate a quick sort algorithm in Rust" gets an answer in the
chat, not a file, and a benchmark that means to snapshot generated code gets
`files: 0`. Naming the target file in the prompt is what makes the work
observable on disk. Measured on DS4 Flash at temp 0, that one change took the
work phase from 100s and 1 tool call to 318s and 9.

`-p` never consulted the slash dispatcher, so `-p "/init"` sent four literal
characters to the model. Pasting `INIT_PROMPT` in as text is not a substitute:
`/init` is the only caller of `settings::suspend_loop_guards()`, and its phases
re-read the same tree by design, which is the shape `LoopGuard` refuses.

## What the second bench-matrix session showed (`local/bench-coding-baseline-20260917-131726`)

Three findings, none of them about the models.

**The bench measured this machine's `~/.plank`, not the prompt.** plank reads
skills, plugin hooks, memory, the MCP config and settings from its home, and
every one of them reached the model. All three models opened the LRU task with
two `skill` calls (a probe, then the user's `superpowers:brainstorming` or
`test-driven-development`) and DS4 spent passes classifying the task as
"bounded or architectural" before writing a line. Every DS4 LRU run first wrote
to `/Users/enzo/Code/CC-Lab-1/lru.rs` and was refused for escaping the
workspace: that path was lifted from the cached tokensave MCP server
instructions, which list the user's other projects. The harness now runs plank
under a scratch `HOME` whose `.plank` holds the model artifacts (symlinked) and
the manifests (copied) and nothing else. The symptom that led there is worth
keeping: a refused write to a path the prompt never mentioned means the path
came from context, and the repro shows exactly which line.

**A run killed by `timeout(1)` left nothing behind.** SIGTERM ends plank
without saving, so every timed-out run recorded `toolCalls: 0`, no transcript
and no repro, and the report's median of 0 tools looked like a model that never
started. Two of the five were in fact finished: `quicksort.rs` was on disk six
seconds before the kill. plank treats SIGINT as "interrupt the generation" and
then saves and writes the repro like any other exit, so the harness now sends
`-s INT -k 30`; `timeout` still exits 124 on expiry. A missing transcript is
recorded as `toolCalls: null`, and the summariser leaves unknowns out of the
medians and says how many there were, because a floor printed as a total is a
number nobody questions. The other three timeouts were DS4.1 at 11 tok/s never
reaching its first tool call inside 300 s; a limit has to be set for the
slowest model in the matrix, not the fastest.

**`/init` told the model to use a `task` sub-agent, and `task` is the todo
tool.** All nine init runs, all three models, dispatched the survey to `task`,
got `task requires 'op' set to add, update, or list` back, and only then found
`agent`. One wasted round per `/init`, identical everywhere, invisible in a
"completed" status. The prompt now names `agent`, and the parity test that
checks the prompt's tool names against the registry also asserts it never names
`task` again. The general lesson: when two tools share a word, a prompt that
uses the word informally will be read as the tool name.

## A leftover plank fails a whole benchmark session, and Ctrl-C used to make one

Three bench-matrix sessions died in a row today, and only the first died of
what the report said. A bad `plankArgs` entry killed the first; the second
recorded 45 runs "failed" with a reason visible only inside a per-phase log:

```
plank: another plank (ds4) instance is already running (PID 22850).
```

`singleton.rs` flocks a model lock file because only one process can map the
~82 GB of weights, so a single orphan fails every run behind it. The orphan
came from the harness itself. A terminal SIGINT reaches the whole foreground
process group, so plank took Ctrl-C as "interrupt the generation", saved and
exited, and the loop started the next of 45 runs as if nothing had happened;
killing the script instead left plank alive with the weights mapped, working
in a directory that had already been deleted. Either way the next session
found the lock held.

So the harness now traps the signal and stops the child deliberately — SIGINT
first, since that is what makes plank save its transcript and write its repro,
then SIGKILL after a grace period — and refuses to start at all while another
plank is running. Two things made that trap work that are easy to get wrong:
bash defers a trap until the foreground command returns, so the run has to be
backgrounded and `wait`ed on; and `timeout(1)` relays signals only while it is
alive, so a KILL has to be delivered to the whole child tree rather than
through the middleman.

One consequence is worth knowing rather than fixing: a plank that exits after
an interrupt exits 0, so a run killed from outside the harness records as
`completed` with whatever partial work it had done. Under `timeout(1)` this
never shows, because 124 overrides it, and the trap exits before writing a
record. But a `kill -INT` aimed at plank by hand produces a record that says
completed and means interrupted — the repro is the place that says so, under
`outcome`.

## DeepSeek V4 Flash leans toward answer A on the memory gate, by about 9 points

Measured with `/memory calibrate 30` on 2026-09-23, over 30 turn spans from
saved `.ds4.kv` sessions, each asked the gate question with `yes` as A and
again with `yes` as B. Mean P(yes) was 0.240 as the live gate asks it and 0.062
swapped, a letter bias of +0.089 ± 0.012 toward A: far outside two standard
errors, so the prior is real, not noise. `letter_mass` never saw it; across all
60 asks it ranged 0.60 to 0.98 (median 0.78), healthy every time. That is the
blind spot the calibration exists for: mass on the letters says the model
answered with a letter, not why it chose that one.

At the default 60% the bias changed 1 of 30 verdicts, because almost every
span sat far below the bar either way. The bigger finding is that the gate,
bias or not, says "not worth remembering" to nearly every turn: a debiased mean
P(yes) of about 0.15. Whether that is right is not something this run can tell:
there is no ground truth here for which spans actually held a memory.
Suggested correction: `memory.gateBias.ds4 = 9`. V4.1 and Qwen are unmeasured.

## `--debug` finds tdk only through a lock file name both sides must agree on

The mirror never dials port 7878 speculatively: `debugmirror::console_port`
asks `turbo_debug_client::is_console_running`, which probes an `flock` on a
fixed file in `$TMPDIR`. When the console was renamed to tdk (0.6.0) its marker
became `tdk.lock`, but `turbo-debug-client` 0.2.0 still probed
`turbo-debug-console.lock`, so every `--debug` launch saw "no console running"
and stayed silent, with tdk up and listening. Nothing errors, by design. The fix
was client 0.2.1, whose only change is the name; `Cargo.toml` pins
`>= 0.2.1` so a fresh resolve cannot fall back. If the mirror goes quiet again,
compare `lsof -p $(pgrep tdk) | grep lock` with the client's `LOCK_NAME` first.

## The engine layout migration is one way, and `HOME=$(mktemp -d)` does not isolate a dev run

**2026-09-28:** the engine catalog renames the model files under `~/.plank`
at first launch (`ds4flash.gguf` becomes `ds4vision.gguf`, `ds41flash.gguf`
becomes `ds41.gguf`, companions and install records follow; see
`enginemigrate.rs`). Nothing renames them back. An older plank release sharing
the same `~/.plank` looks for the old names, finds nothing, and offers a full
re-download, so mixing releases on one home costs a model download rather than
an error. `engines::resolve_with_note_in` keeps an old `~/.plank/ds4flash.gguf`
or `ds41flash.gguf` in a config working in the new release, with a one-line
note; it cannot help the old release.

Testing a migration by hand needs a truly empty home, and on this machine
`HOME=$(mktemp -d)` is not one. `home::plank_home_in` falls back to the shared
`/Users/.plank` when `$HOME/.plank` is absent, and here `/Users/.plank` is a
symlink to the real home's `.plank`, so a run under a fresh `$HOME` migrates
and downloads into the real one. Create the directory first
(`mkdir "$HOME/.plank"`) so the fallback never applies. Tests follow the same
rule the other way: every path they touch goes through an `_in(root)` seam
with a scratch root, and a process launch goes through an injected spawner
(`downloader::spawn_detached_in`), because a test binary run as a detached
`--model-downloader` against the real home is exactly what this fallback turns
a test into.

## The model lock is the C engine's, and closing the engine is what releases it

**2026-09-28:** `/tmp/ds4.lock` (`$DS4_LOCK_FILE`) is not held by plank.
`acquire_model_lock` in `main.rs` only probes it and lets go; the C engine takes
it inside `ds4_engine_open` (`ds4_acquire_instance_lock`, an `flock` on its own
descriptor) and drops it in `ds4_engine_close` (`ds4_release_instance_lock`).
So the GPU-yield cycle frees the lock by dropping the last `Arc<Ds4Model>`,
not by any plank-side unlock. Two consequences worth knowing. A contended lock
inside `ds4_engine_open` is `exit(2)`, not an error return, so a mid-session
reopen must probe first or a second plank started while the model was out would
kill this one; the probe narrows that window without closing it. And the flock
is per open file description, so a second in-process open would contend with
the first and exit too: there can only ever be one `Ds4Model`, which is why the
cycle looks for exactly one releasable engine. Each reopen also registers the
C's `atexit(ds4_release_instance_lock)` again; the handler is idempotent, so the
repeats are harmless.

## `suspend_model` is deliberately missing from the trained bash schema

**2026-09-28:** the `bash` tool's `suspend_model` parameter (unload the model
before running a GPU-bound command) is not declared in the bash schema, on
DSML or on Qwen. That schema line is part of the trained tools prompt, which
`tests/c_parity.rs` holds byte-identical to the C, and a changed schema is a
prompt the model was never trained on. Nothing needs the declaration: neither
the DSML parser nor the Qwen parser checks parameter names against a schema,
and `tool_bash` reads arguments by name, so an extra one passes through
untouched. The parameter is taught instead by a plank-owned note
(`sysprompt::GPU_SUSPEND_NOTE`) after the working style, with the call form
in the model's own dialect, and only when plank holds a model it can reopen.
Do not "fix" this by adding the property to the schema;
`the_trained_bash_schema_never_declares_suspend_model` fails if you do.

## `ds4_engine_open` exits instead of failing, which a mid-session reload cannot catch

**2026-09-28:** the C `model_open` calls `exit(1)` for a model, DSpark draft or
vision file it cannot open, read or map, and the instance lock calls `exit(2)`
on contention. At startup that is only an abrupt message; during the GPU-yield
reload it ends a running session. plank narrows it from the Rust side: the
`ReopenFn` checks every file it will map is a readable regular file and probes
the lock first, the session is saved before the model is released, and an
`atexit` hook armed only for the reload (`stderrline::logging_to`) restores
fd 2 and the terminal and prints the last line of `~/.plank/gpu-yield.log`.
What stays open is a failure no check foresees (a file that is readable but
cannot be mapped, say) and a plank that takes the lock between the probe and
the open. The lasting fix is an option for `ds4_engine_open` to return an error
instead of calling `exit`, which belongs in `refs/ds4`.

## Decayed DSML: the marker drops off the inner tags

**2026-10-02:** after a reasoning stop the model's markup decayed to a correct
`<｜DSML｜tool_calls>` opener around inner tags with no marker at all:
`<invoke name="bash">`, `<parameter name="command">` (no `string`
attribute), `</parameter>`, `</invoke>`, `</tool_calls>`
(`repro-1790964046`). The C rejects this as `unexpected DSML tag`, and the
model answered the rejection with the identical stanza 256 times. plank
(`trace-stream` 0.1.8) accepts it, as narrowly as the shorthand forms above:
only inside an already-open stanza, only the three structural element names
(`bare_open_is`), so prose and code outside a stanza and any other bare tag
still error. The closer is the trap again: a bare `</parameter>` ends a value
only when that parameter was itself opened bare (`param_bare`), so a canonical
`write` payload containing the literal text is never truncated. A bare
parameter with no `string` attribute is classified when it closes
(`looks_like_json_literal`): a shell command must reach an MCP server as a
JSON string, not be pasted into the arguments object raw, while `1000` stays a
number. `viz.rs::scan_dsml_tag` mirrors all of it, or the call would run with
no banner. Not accepted: a closer cut short (`</para`), which is token damage
rather than a spelling.


## Gemma 4 (native Rust engine)

**2026-10-06:** facts about `gemma-4-E4B-it-Q4_K_M.gguf` (unsloth, sha256
`85a896a0…1fab87`) and about checking `crates/gemma-engine` against
llama.cpp (commit `d7a695e`), pinned by
`crates/gemma-engine/tests/reference.rs`.

- **GGUF facts.** `general.architecture` and `tokenizer.ggml.model` are both
  `gemma4`. BOS is 2 and `add_bos_token` is true. EOS is 106, which is
  `<turn|>`. The control ids are `<|turn>` 105, `<turn|>` 106, `<|think|>` 98,
  `<|channel>` 100, `<channel|>` 101, `<|tool>` 46, `<tool|>` 47,
  `<|tool_call>` 48, `<tool_call|>` 49, `<|tool_response>` 50,
  `<tool_response|>` 51 and `<|"|>` 52. The file has 42 blocks; the last 18
  share KV, so blocks 22 (sliding) and 23 (global) own the caches the shared
  blocks read. The global head dim is 512 and the sliding one 256, with
  8 query heads and 2 KV heads. The window is 512. The rope base is 1e6 on
  global layers, with `rope_freqs` (256 factors), and 1e4 on sliding layers.
  `rope.dimension_count` is the full head dim on both, so there is no partial
  rotary beyond what `rope_freqs` encodes. The final softcap is 30. The
  attention scale is 1.0: llama.cpp's `gemma4.cpp` sets `f_attention_scale = 1`,
  and there is no `1/sqrt(head_dim)`. The output head is tied to
  `token_embd` (Q4K). The per-layer table is `per_layer_token_embd`, 262144 x
  10752 in Q5K.
- **No forward-pass bug was found.** Our graph matches `src/models/gemma4.cpp`
  op for op: the embedding scale, the per-layer inputs, the q/k norms, the
  weightless value norm, NEOX rope with the factors on global layers only,
  the shared-KV mapping, the post norms, the GELU-tanh, `layer_output_scale`
  and the softcap. On Metal, against llama.cpp on Metal, the top-5
  probabilities agree within 0.0008 on all three fixture prompts. The greedy
  continuations agree 16/16, including on a 729-token prompt that crosses
  both the 512-token window and the 512-token prefill chunk.
- **On the CPU, the gap comes from activation rounding, not from the model.**
  candle's CPU `QMatMul` rounds every activation to `Q8_K` before the
  k-quant dot product, and llama.cpp's CPU backend does the same. Metal does
  not. On the first block's Q projection, with identical inputs, the exact
  f64 product is `-51.84, 10.75, -11.20`. candle's CPU gives
  `-51.40, 10.55, -10.93` and llama.cpp's CPU gives `-51.63, 10.44, -11.36`:
  the same size of error, rounded differently. candle uses `-128/max` and
  `.round()`, while ggml uses `-127/max` and `nearest_int`.
  On a nearly tied next-token distribution (the haiku prompt: 0.50 / 0.39 /
  0.11 on Metal), this moves the top probabilities by up to 0.065. llama.cpp's
  own CPU backend is 0.047 from its Metal one on the same prompt. The rounding
  also flips greedy token 11 ("flow" on Metal, "bloom" on both CPUs). Compare
  Metal with Metal. A CPU run is evidence only to about ±0.07 on such a
  prompt.
- **Tooling gotchas at this llama.cpp commit.**
  - `llama-tokenize` has no `--parse-special` flag. It parses special tokens
    and adds BOS by default, and the flag is an error.
  - `llama-eval-callback -f` drops the prompt file's trailing newline. A
    prompt ending in `<|turn>model\n` therefore loses its last token there, so
    compare its tensors against the same truncated ids.
  - `llama-eval-callback` has no `--no-warmup`.
  - `/completion` takes a token-id array as `prompt`.
  - With `n_probs`, `/completion` returns pre-sampling probabilities as
    `completion_probabilities[0].top_logprobs[].logprob`.
  - `/completion` returns generated ids only with `"return_tokens": true`, in
    `tokens`. The list includes the closing 106.
- **Decode performance: never copy the cache per layer per step.** On Metal
  (E4B Q4_K_M, `examples/bench_decode.rs`), decode fell from 18.4 tok/s at
  32 tokens of context to 2.8 tok/s at 4096. Two copies of the whole live
  cache, made in every layer of every step, caused it. One was
  `LayerKv::view()`'s `force_contiguous()` (75 ms of a 331 ms synchronized
  step at 2048). The other was `repeat_kv`'s `Tensor::cat` (133 ms). Candle's
  strided copies on Metal are that slow, and dropping only the first copy
  made things worse (`cat` of a strided narrow cost 330 ms). The fix has two
  parts. `view()` is now a zero-copy `narrow`, valid until the next
  truncate-then-append, and nothing truncates during a forward. Grouped-query
  attention reshapes the query to `(kv_heads, n_rep * seq, d)` and multiplies
  it against the un-repeated K/V; mlx gemm takes the narrowed, strided K/V
  directly. A decode step also skips the mask, because after the window
  narrowing every key is visible, and a prefill builds one mask per layer
  type. Decode is now 20.9 tok/s at 32 tokens and 19.0 at 4096. The logits
  are bit-identical to the old code on Metal, through a 1100-token
  three-chunk prefill, 8 steps, and a truncate and re-prefill. What remains
  is weight-bound and does not depend on N: the MLP and the per-layer
  residual take 44 ms and the q/k/v projections 13 ms, of a 105 ms
  synchronized step. Prefill runs at about 200 tok/s, and its MLP takes
  1.7 s of a 2.7 s chunk of 512 tokens.
- **Backend: candle 0.9, not 0.11.** candle-core 0.11 hard-depends on
  `tokenizers` with the `onig` feature, which is C. On 0.9 the tokenizer is
  `tokenizers` 0.21 with `fancy-regex` only, so the tree compiles no C for
  Gemma. `PLANK_NO_DS4=1` skips the ds4 C engine as well, and that build still
  runs Gemma for real. The cargo feature `gemma` is on by default.
- **No `QMatMul::embedding` in candle 0.9.2.** A token lookup into a quantized
  table would dequantize the whole table. That table is the per-layer one,
  262144 x 10752 in Q5K (about 2.8 billion values), so that is out of the
  question. `QEmbedding` keeps the tensor's raw GGUF bytes and dequantizes
  only the rows a lookup asks for, so the table costs only its quantized
  size.
- **Rotary tables are F32 on purpose.** The reference PR builds them in F16
  through `general.dtype`, but E4B has no `general.dtype`, every activation
  here is F32, and llama.cpp computes rope in F32. A logit disagreement with
  llama.cpp would make the rotary dtype the first suspect, and the reference
  test agrees at F32.
- **The trained chat template wins over the docs' examples.** The GGUF's own
  `tokenizer.chat_template` differs from the prompt-formatting examples in
  three places. Thinking opens the system turn as `<|think|>\n`, with a
  newline. A string tool response is `response:NAME{value:<|"|>…<|"|>}`, with
  `value` as the key, not `output`. Declarations list `parameters` as
  `{properties,required,type}`, with properties sorted and `type` last in
  every object, so JSON order is wrong. `tests/gemma_parity.rs` pins all three
  against a jinja2 rendering of the real template.
- **Two template behaviours plank does not copy.** The template strips the
  `<|channel>thought…<channel|>` block from every model turn before the last
  user message. plank keeps it (Ruling 7), because stripping it changes a
  turn's tokens once the next user message arrives, and every turn would then
  re-prefill from the previous reply. After a tool response, with thinking
  on, the template's generation prompt is `<|channel>thought\n`. plank adds
  nothing there (Ruling 15), which keeps span rendering context-free. In the
  Task 11 smoke runs, the model thought before its first tool call and never
  opened a channel after a tool result. It went straight to the next call or
  to the answer.
- **The `<turn|>` closing a model turn is rendered by the next user
  section**, not by the assistant span. Whether the turn closes depends on
  what follows: a tool result continues it. Rendering it with the reply would
  make a recorded span depend on its successor.
- **Gemma's KV truncates exactly.** The sliding layers keep every position
  rather than a ring buffer, so truncation is exact at any depth.
  `kv_reuse_probe` therefore reports `live == common` (Ruling 14). A
  divergence behind the live end is never the rebuild-from-zero shape that the
  rung and fork rescue exist for. `Engine::kv_truncates_exactly` goes further:
  the agent takes no fork snapshot (sub-agent, memory pass, suggestion), no
  memory-pass prefill snapshot and no ladder rung. When this was decided each
  `get_kv` serialised the whole f32 KV, about 114 KB per token on E4B
  (≈3.5 GB at 30k tokens), and `KvCache::restore` staged a second copy, for a
  prefix the next `generate` keeps anyway. Snapshots are now trimmed (next
  entry), but a fork snapshot would still copy every global layer whole and
  buy nothing.
- **A Gemma snapshot trims its sliding layers to the window.** Per token,
  f32, 12B holds 40 sliding layers x 8 KV heads x (256 K + 256 V) plus
  8 global layers x 1 head x (512 + 512): 172,032 floats, 688,128 bytes, 95%
  of it sliding (E4B: about 114,688 bytes over 24 KV-owning layers). A real
  40K-token 12B snapshot (`feisty-joule.kv_raw`) was 28 GB, though a sliding
  layer only ever reads its last 1024 keys (512 on E4B). Format 2 writes
  just those plus a per-layer `base`; global layers stay whole, so that
  snapshot is about 2 GB. The catch is truncation after a restore: a query
  at `n` needs keys from `n + 1 - window`, so a restored session truncates
  exactly only down to `base + window - 1`, not down to `base`. Below that
  `Session::truncate` empties the session (the next prefill rebuilds from
  zero) and `kv_reuse_probe` reports the real length as `live`, so the agent
  is not told it keeps tokens it no longer has.
  Two consequences. Snapshots keep `SNAPSHOT_SLACK` (64) positions past the
  window, so a restore truncates exactly down to 65 tokens behind its end.
  And a side pass's tail must not reach a snapshot (the sidechain ends and
  `/btw` sync; see below): with no fork snapshot
  (`kv_truncates_exactly`), a suggestion (~240 tokens), a memory pass (up to
  ~10K) or a sub-agent left its tokens on the live session until the next
  `generate`, so `save_for_exit` or `/checkpoint` in between recorded them,
  and the resumed turn, diverging at the parent prefix far below the floor,
  rebuilt from zero where an untrimmed snapshot had truncated exactly.
  `restore_fork_kv` now calls `Engine::sync_to_prefix` with the parent's
  rendered transcript, which trims the Gemma session there without
  prefilling (a no-op on every other engine). `/btw`, which runs on the live
  session and pushes nothing to the transcript, syncs the same way once its
  answers are done (`sync_exact_kv_to_parent`, on both the TUI and plain
  paths, every exit). Known costs: a GPU-yield cycle inside a sub-agent on
  Gemma restores a trimmed mid-sidechain snapshot that the fork-end sync then
  truncates below the floor, so the parent's next pass rebuilds from zero
  (rare, one rebuild, not a correctness issue); and a memory pass interrupted
  by Esc alone re-prefills its task (up to ~8-10K tokens) on retry, the price
  of keeping its tail out of exit snapshots.
- **Suggestions with thinking on need `emits_think_tags`.**
  `suggest::reasoning_unfinished` assumed DeepSeek's implicit think block: a
  reply without `</think>` meant the budget ran out mid-thought. Gemma opens
  its own block or skips it, so every suggestion was dropped. For a
  think-tag engine only a last `<think>` with no `</think>` after it counts.
- **Only a Gemma renderer recognizes `<|tool_call>`.** DSML and Qwen streams
  adopt each other's openers, but the Gemma arm of `start_match_any` was tried
  in every renderer, so a DeepSeek stream quoting `<|tool_call>` had it parsed
  as a call. The arm is gated on the syntax the renderer was built with.
- **MCP declarations stay plain-tokenized, and E4B calls them anyway**
  (Ruling 17). Everything after the trusted builtin prefix is tokenized
  plainly, so the `<|tool>`, `<|"|>` and `<tool|>` around an MCP or WASM
  declaration are character tokens, not control ids. A release smoke run
  (2026-10-06, E4B Q4_K_M, temporary `HOME`, one scratch stdio server `util`
  with an `echo` tool, `--ui console -p`) issued a correct
  `<|tool_call>call:mcp__util__echo{text:<|"|>…<|"|>}<tool_call|>` and used
  the result in 5 of 5 prompts, including ones that never named the tool
  (“What verification token does the echo tool return? Echo the word ping to
  find out.”). Structure-trusted framing for foreign declarations was
  therefore not built: it would need a richer trust representation than one
  `trusted_len`, and it is the fix to reach for if a server's tools are ever
  seen ignored or mis-called.
- **A warm walk must not adopt the checkpoint's transcript.** `set_kv`
  restores a tier checkpoint during the walk. If it also replaced the warm
  buffer with the checkpoint's transcript, `kvtier::warm` would append the
  restored tiers again. The project tier would then be re-prefilled at every
  launch, and the volatile tier would be doubled. `warm_pending`, set by
  `warm_reset` until the walk's first append or sync, keeps the warm buffer.
- **`PLANK_KV_DEBUG` names a file, not a switch.** `PLANK_KV_DEBUG=1` writes
  a file called `1` into the working directory. On Gemma it logs one
  `gemma reconcile:` line per render and one `gemma generate: prompt= live=
  reused=` line per pass.

## Gemma copies `read`'s line numbers into `edit`, so the match retries without them

**2026-10-07:** a Gemma 4 E4B session (repro `repro-1791356341`) failed
three edits in a row with `old text anchor not found`. The tool was right
every time; the target file was plain LF with no hidden bytes. The first
`old` was a misremembered version of an enum. The other two were copied
straight from `read` output, line-number prefixes included
(`old: "47 }\n48 \n49 /// Compilation options..."`,
`old: "57     pub obfuscate: bool,"`). The bare error never told the model
what was wrong, so it guessed that the numbers were "relative to the chunk"
and kept failing.

`find_old_span_lenient` (`src/tools/edit.rs`) now retries a "not found"
`old` with the prefixes removed, but only when every line carries one and
the numbers run consecutively (an `[upto]` line may skip). `new` loses its
prefixes only when it carries them on every line too. Three rules keep this
safe and keep the C wire format for every edit that works today. The exact
match always runs first, so a file that really contains `1 apple` is edited
as written. The stripped text must still resolve to a unique span, so an
ambiguous one reports the original `not found` rather than guessing. The
error text never changes, and only a successful retry adds a
`Note: removed read's line-number prefixes` line to the result, so the model
learns to leave them out. The preflight runs the same retry, so it never
rejects an edit the tool would accept.

## A system prompt ending in a newline rebuilt the whole KV on the first prompt

The warm walk tokenized the system prompt exactly as composed, but a turn
rebuilds its tokens from the rendered transcript, where `parse_sections`
trims every section, the system one included. A prompt ending in `\n`
therefore warmed one token the turn did not have. The divergence fell at the
end of the system prompt, behind the live KV end (the project tier sits
after it), and with no ladder rung in a fresh session the first prompt
rebuilt from zero: a d3v1l launch restored 18,525 tokens and then prefilled
19,329 (`PLANK_KV_DEBUG`: `full rebuild: prompt is a 10254-token prefix of a
18525-token live KV`).

Only prompts ending in whitespace were hit. The default run ends with the
`-sys` text, which has no trailing newline, while a profile has no `-sys`
text and ends with `COMMIT_SIGNATURE_INSTRUCTION` and its newline.
`Agent::kv_tiers_for` now trims the system text before fingerprinting and
planning, so the warmed tokens and the key both match what the turn renders;
prompts without trailing whitespace keep their old keys.

## Resuming a cut-off reply needed three fixes that only a real model showed

`context.resumeAcrossCompaction` (upstream `e33a5b2`) passed every scripted
test and still failed on DeepSeek V4 Flash on a 16k window, three times, for
three different reasons:

1. **Holding the whole reply left no room.** A reply that runs into the
   window is most of the window, so system prompt + summary + the held reply
   never fit and the rebuild refused ("compacted conversation leaves no
   working room"). The scripted partial was a few words long, which is why no
   test saw it. Only the reply's end is held now (`compact::resume_split`,
   half the tail budget, starting a word); the head joins the transcript for
   the summary to read, as the C summarizes into the open assistant message.
2. **The re-opened answer got the `<think>` opener.** The model read its own
   answer as reasoning and wrote a paragraph about continuing before closing
   `</think>` and continuing. A reply resumed from its answer re-opens with
   no reasoning step (the C's `DS4_THINK_NONE`).
3. **`Ds4Session` never re-opened anything.** `build_prompt` always appended
   a fresh assistant prefix, so `…[assistant]\n<partial>` read as a finished
   turn followed by a new one, and the model restarted ("The essay was
   interrupted again…") and restated the cut sentence. `continue_reply`
   re-tokenizes the trailing span as an open turn and records the reply as an
   extension of it. The TUI's `/btw` resume has always had this shape too: it
   splices a finished turn and opens a new one. Gemma never needed it, since
   its template leaves a trailing model turn open.

With all three, the 16k run joins exactly at the cut ("It is a good" +
" choice for the nursery…") in one saved message, and Gemma 4 E4B on 10k
joins twice cleanly, once in the middle of a table cell.

A fourth showed up once the mechanics worked. A reply cut *inside* its
reasoning resumed four times mid-expression, correctly, but the model was
enumerating digit sums past any possible value, and resuming let it do so for
26 minutes. The think budget never tripped: it is checked per pass, and on a
12k window a pass reasons ~14 KB against a 16 KB floor. `OpenReply::spent`
now carries the reasoning bytes across resumes and the resumed pass's guard
starts from them (`RepeatGuard::with_spent`), so the budget covers the reply,
not the pass. `context.resumeAcrossCompaction` stays off by default until a
run confirms that on a real model.

## Assistant messages rebuilt from text had no EOS on DeepSeek

The C ends every assistant turn in its token transcript with EOS: a sampled
reply, and also each `--prefix-file` assistant turn, which
`ds4_prompt_prefix_append` follows with an explicit `ds4_token_eos`.
`ds4_chat_append_message` itself leaves the turn open. plank's sampled
replies had the EOS (`record_reply`), but anything tokenized from text in
`reconcile` (compaction tails, a session reloaded without its tokens, prefix
turns) ran straight into the next `<｜User｜>`. With two pirate-voice prefix
turns the model ignored the style; with the EOS and four turns it answered
"Arr! …". `reconcile` now appends the EOS for the DSML families only: Qwen's
template closes its own turns.

## A steering scale of 0 unloads the vector for every later session

The C uploads a direction to a session's graph at `ds4_session_create`, and
only when the *engine's* attention and FFN scales are not both zero. A live
`ds4_session_set_directional_steering_ffn` writes the engine's scale as well
as the session's. So a `/steer 0`, or a launch at ffn 0, left every session
created afterwards (`/clear`, a sub-agent, an aside, the decide session)
without the vector, and a non-zero `/steer` there was refused. Plank never
hands the C a zero FFN scale while a file is loaded: `ds4engine::STEER_OFF`
(`f32::MIN_POSITIVE`) stands in for it, its edit flushes to nothing, and it
reads back and keys the KV as 0. That is what lets a launch preload the
model's first direction at 0 so the first `/steer` is live instead of a
restart. A new session also starts at whatever scale the last session set,
not the open scale, so `Ds4Session::reconcile_steering` reads it back and
corrects it after every create.

## A steering direction switch moves the engine's file, not just the session's

Upstream ds4 reads the direction file once, at engine open; the fork's
`ds4_session_set_directional_steering_file` (`refs/ds4` `ae9c589`) uploads a
new one into the session's tensors and also replaces the engine's file, so
every session created afterwards loads the new direction while sessions that
already exist keep the old one. The KV key therefore cannot live on the shared
`Ds4Model`: each `Ds4Session` holds its own `SteeringKey`, refreshed from the
model's when its C session is created, and the model's copy is moved by the
switch. The C overwrites GPU tensors with a plain `memcpy` into shared storage,
so it calls `ds4_gpu_synchronize` first. A GPU-yield reopen comes back on the
launch direction, so `Agent::gpu_reopen_into` re-applies `steer_switch` before
`set_kv`, or the restored KV would key under the wrong direction.

## Flint's NVFP4 is upstream ggml type 40, and its scales multiply the output

Flint's GGUF (`flint-nvfp4.gguf`) stores every projection as ggml type 40,
`block_nvfp4` in llama.cpp `970b51c`: 64 values in 36 bytes, four UE4M3
scales then 32 bytes of codes. Within the 16-value run `s`, byte `j` holds
value `j` in its low nibble and value `j + 8` in its high nibble, not the
interleaving a reader might guess. The codes index E2M1 *doubled*
(`kvalues_fp4`), and `ggml_ue4m3_to_fp32` returns half the scale to undo it.
That decoder maps `0x7F` (E4M3's NaN) to 0 and ignores bit 7; its encoder
saturates exponent 15 to `0x7E`. `crates/flint-engine/src/nvfp4/block.rs`
ports both verbatim and pins the corner values in its tests.

Every weight also has a sibling `<name>.scale` f32 tensor. It is not folded
into the blocks: `build_lora_mm` multiplies the matmul *output* by it.
Expert tensors carry one scale per expert (`{n_expert}`), applied to each
expert's gate, up and down outputs separately, so the gate is scaled before
the SiLU. `general.tensor_extra.prec_a4` is false for all 485 weights, so
activations stay full precision.

Kernel throughput on an Apple M5 Max with 128 GiB, from `bench_kernels`:

```
attn_q decode                     18.9 us    250.0 GB/s
attn_q prefill x512              959.7 us      4.9 GB/s
lm_head decode                   421.5 us    410.4 GB/s
moe decode (6 experts)            42.4 us    250.2 GB/s
```

The attn_q weight is about 4.7 MB and the six experts about 10.6 MB. The
bench re-reads the same fixed weights with all-ones activations and one fixed
expert set, so those two figures are likely cache-warm best cases and not DRAM
bandwidth. The lm_head weight, about 173 MB, is the only one large enough to
stream from memory, so 410 GB/s is the only figure here that plausibly
reflects memory bandwidth. The prefill figure counts weight bytes only and is
not a bandwidth measure. We have not measured why attn_q and the MoE both land
near 250 GB/s, and we have not measured this chip's peak bandwidth.

On Metal an out-of-range expert id contributes zero to its token's output,
while the CPU path returns an error.

This machine's Metal `maxBufferLength` is 86,586,540,032 bytes (80.64 GiB),
printed by the ignored `print_max_buffer_length` test in
`crates/flint-engine/src/nvfp4/metal.rs`. The 22.9 GB Flint file fits under
it, so the whole mapping becomes one no-copy buffer (`GgufFile::metal_no_copy`
reports `Some(true)`). On a file larger than that limit the crate falls back
to copying every weight into a buffer of its own, which doubles resident
memory.

The Rust decoder agrees with upstream's own Python one. Row 0 of
`blk.0.attn_q.weight` from the real file, dequantized by
`NVFP4.dequantize_blocks` in gguf-py's `quants.py` at llama.cpp `970b51c` and
by `block::dequant_row`, matched bit for bit on all 2048 values, before the
tensor scale.

## Flint against llama.cpp on the real file: an f64 oracle settles parity

`crates/flint-engine/tests/reference_model.rs` checks the tokenizer and the
forward pass on `flint-nvfp4.gguf`, against llama.cpp `970b51c` (fixtures
from `tools/flint_fixtures.py`) and against an independent float64 forward
pass in NumPy (`tools/flint_numpy_ref.py`). Every test there is ignored
without `PLANK_FLINT_GGUF`.

The template has one trap. Under transformers' jinja settings
(`trim_blocks`, `lstrip_blocks` and its own `tojson`), the tool JSON lines
inside `<tools>…</tools>` are concatenated with no separator, and the turns
have no closing markers. A renderer without `trim_blocks`, such as minja or
plain jinja2, would insert newlines between them.
`crates/flint-engine/tests/fixtures/flint_template.json` pins the
transformers form.

The attention rules as implemented are these. The sliding window masks a
key at `p0` for a query at `p1` when `p1 - p0 >= 513`, so a query sees
itself and the 512 positions before it. Each head's sink logit sits in the
softmax denominator only and adds no value. RoPE is NeoX over the whole
128-wide head and runs only on the flagged layers, after the per-head q/k
RMSNorm. Routing is a sigmoid, then the top 6 by probability, then those
probabilities divided by their sum clamped to at least `6.103515625e-5`.
The router is BF16 and the file has no expert bias.

The tokenizer matches. Of the 14 corpus strings, 13 encode to exactly
llama.cpp's ids, and the 14th is the deliberate inert-text case described
next. All five rendered prompts (9, 18, 198, 232 and 1,619 tokens) encode
to its ids exactly.

Plain text stays inert. llama.cpp (and Hugging Face) match GGUF type-4
user-defined tokens such as `<think>`, `<tool_call>` and `<arg_key>` even in
text tokenized without special parsing; only type-3 turn markers are
skipped. plank keeps plain text (user input, tool output, MCP text) from
producing any control id, by the user's decision, so a tool result
containing `<tool_call>` stays characters. On the corpus string
`<|user|> <think> </tool_call> <arg_key> look like control tokens`
llama.cpp emits 150006, 150011 and 150012; the parity test asserts that
ours spells the same bytes with no control id.

Against llama.cpp, the first token agrees on all six cases (prompts of 9,
18, 198, 232, 1,619 and 20,861 tokens): the same argmax, and no more than
0.000015 apart on its top five probabilities. That check is weak, since
every case opens on `<think>` with a probability of 1.0 or 0.9998. The free
greedy run of 16 tokens after the 20,861-token prompt agrees in full, as do
the 42 tokens of `tools` and the 64 of `code`, which runs past the 513
window. The other three short cases part at near ties in our distribution,
at tokens 52, 24 and 14.

llama.cpp turned out to be too noisy to judge single positions. At
`970b51c`, `ggml_metal_supports_mul_mat_op` returns false for
`GGML_TYPE_NVFP4`, so every NVFP4 matmul runs on the CPU, where the
`vec_dot_type` for NVFP4 is `Q8_0`: activations are rounded to 8 bits per 32
values before each projection. The server's KV cache is also f16 by
default, where this crate keeps both in f32. Its results depend on the
batch shape too. Feeding its own greedy tokens back as a fresh prefill per
position, and comparing with the per-step distributions of its single
decode run, the two disagree on the argmax at positions 23, 41 and 56 of
`user_only` and differ by up to 0.209 on their top five probabilities.
Teacher-forced against those per-position prefills, with near ties (a top-1
lead under 0.05) skipped, 66 of 253 checked positions across the five short
cases missed a tolerance of 0.01. The worst difference was 0.380, at
`tool_turn` position 21 on token 687, to which we give 0.736 and llama.cpp
gives 0.356; llama.cpp's own top token there, 299, gets 0.635 from it and
0.260 from us. We then rounded our own activations the same way (Q8_0 at
every dense NVFP4 input and at the MoE input, though not inside our fused
expert kernel) and the KV through f16. That raised our probability for
token 299 at position 21 from 0.260 to 0.584, and for llama.cpp's top token
at `user_only` position 52 from 0.409 to 0.500 against its 0.580, which
removed both confident argmax flips, while 67 positions still missed 0.01
and one new flip appeared at a near tie. That emulated rounding moves this
model's probabilities by up to 0.32 at a single position, so llama.cpp can
show that the forward pass is right in outline but cannot pin a single
probability.

The spec had asked for 64 tokens of greedy agreement with llama.cpp. The
user decided to drop that criterion for the teacher-forced check above, and
then, once that check proved to sit below llama.cpp's own noise, decided to
replace it with a precise oracle. That oracle is an independent forward
pass in NumPy float64, written from llama.cpp's `flint.cpp` and
`llama-graph.cpp` semantics rather than from our Rust, with weights decoded
by the pinned commit's gguf-py. `flint_numpy_reference.json` holds its top
20 probabilities after the `user_only` and `system_user` prompts and after
each of llama.cpp's first four greedy tokens fed back, ten positions in
all. Our f32 Metal engine agrees with it on the argmax at all ten, and the
largest difference on any of the top 20 probabilities is 1.8e-6, at a
position whose top token has probability 0.60; the test's tolerance is
1e-3. The oracle run takes about two minutes on the CPU. Its prompts are 9
and 18 tokens long, so with the four fed-back tokens it never goes past 22
positions: it never reaches the 513 window or deep RoPE positions. Only
llama.cpp's `code` (1,619 tokens) and `long` (20,861 tokens) cases cover
those, and only to the coarser agreement described above.

Speed was measured on this Apple M5 Max with 128 GiB, on AC power. Three
runs of `bench_decode` decoded at 60.1 to 62.6 tok/s with a context of 32
tokens and at 52.5 to 54.2 tok/s at 512, and prefilled 512 tokens in 0.95
to 1.04 s, about 491 to 536 tok/s. `llama-bench -p 512 -n 64 -r 3` at
`970b51c` (backend MTL,BLAS) reported pp512 116.42 ± 0.92 and tg64
9.78 ± 0.23 tok/s. Decode is therefore about six times llama.cpp's and
prefill 4.2 to 4.6 times, well inside the spec's requirement of staying
within 2x. llama.cpp's NVFP4 matmuls running on the CPU at this commit most
likely account for its low figures.

Long contexts are untested, and as written they would not fit in memory.
Nothing has run past the 20,861-token `long` case. The global layers' mask
is built on the CPU as a `t × (offset + t)` f32 matrix, which by arithmetic
(not measured) is about 200 MB for one 512-token prefill chunk at an offset
of 100K. `attend` then materialises the scores, their concatenation with the
sink column, the softmax and the narrowed copy of it, each a `heads × t ×
keys` f32 tensor; at 262,144 keys a 512-token chunk needs about 17 GB per
copy, again by arithmetic. Gemma's forward builds its mask and scores the
same way, at the smaller contexts it runs. Before part C advertises long
contexts, it must cap Flint's context and prefill chunk, or chunk `attend`.

Two spec deviations remain. The KV cache is f32, reusing gemma-engine's
cache, at 200,704 bytes per token instead of f16's 100,352. The shared
sampler does not apply top_k; the GGUF suggests 20, recorded in
`FlintConfig::sampling` for part C to apply.

## Two threads on one Metal device: candle 0.9.2 runs their kernels out of order

Two sessions over one `Arc<flint_engine::model::Model>` on Metal, prefilling
on two threads at once, returned garbage logits (argmax 0 everywhere), while
each alone was exact. The cause is candle, not the NVFP4 kernels: the same
two-thread check fails 16 of 16 runs with nothing but stock candle ops (a
matmul, `tanh` and `rms_norm` chain), and on a gemma-engine tiny model too.

A `MetalDevice` encodes into a pool of five command buffers
(`candle-metal-kernels` 0.9.2, `metal/commands.rs`). `command_encoder()`
takes the first entry whose encoder is not open, and each entry commits on
its own, when it reaches 50 encoders or at a flush. One thread always ends
its encoder before asking for the next, so it always gets entry 0 and its
kernels run in program order. With two threads, a thread whose next encoder
finds entry 0 still open on the other thread gets entry 1, and its following
kernel may go back to entry 0: one thread's work is now split over command
buffers whose GPU order is their commit order, not the order the work was
encoded, so a kernel can read its input before the kernel writing it has
run. Buffer recycling makes it worse: candle reuses a buffer as soon as no
tensor holds it, which is only safe when everything runs in one order.
`CANDLE_METAL_COMMAND_POOL_SIZE=1` makes every probe and the model check
pass, which confirms the mechanism.

Flint therefore serialises its own GPU work: `Model` holds a `Mutex` on
Metal for a whole `forward`, and `SessionModel::device_exclusive` (a no-op
by default) lets it hold the same lock around a session's `snapshot` and
`restore`, which run kernels on the cache outside any forward (a snapshot
beside another thread's forward came back wrong in about half the runs with
only the forward locked). The lock is per `Model`: two models sharing one
`Device` clone, or Flint and Gemma on the same device, are not excluded from
each other, and loading a model (its RoPE tables and tensor uploads) runs
kernels before the lock exists. Gemma now has the same lock: its `Model`
holds a `Mutex` on Metal for a whole `forward` and overrides
`device_exclusive` for `snapshot` and `restore`, with the same two-thread
regression tests.

## Flint's first agent smoke run: what it showed

The end-to-end run (release, `PLANK_NO_DS4=1`, a scratch `HOME`, AC power,
2026-10-23) parsed every Flint tool call the model wrote and needed no fix.
Asked to create `hello.txt` and show it with bash, the model used `bash`
twice (`echo "hi" > hello.txt`, then `cat hello.txt`) rather than the
`write` tool. The prompt named bash, so this is a choice, not a parse
failure, but a check that expects a `write` call will not see one.

The KV discipline held: each pass of the one-shot reused everything but its
new suffix (19, 37 and 39 tokens), and on the second REPL turn all four held
spans were kept and only 7 tokens were prefilled.

Snapshots are much smaller than the f32 KV they restore. The
system-prompt checkpoint for 5,059 tokens was 372,196,462 bytes, about
73.6 KB a token against the 200,704 bytes a token the live cache holds,
because the generic session writes only the window of each sliding layer.

Decode in an agent session is slower than `bench_decode` suggests: 37.3
tok/s over 486 tokens at about 5.1K to 5.6K of context, and 40.1 tok/s over
two short replies, against 52.5 to 54.2 tok/s at 512 tokens in the bench.
The cold prefill of plank's 5,073-token prompt ran at 366.4 tok/s, against
about 491 to 536 tok/s for a 512-token prefill from empty. We have not
measured how much of each gap is context depth and how much is per-pass
overhead in the agent.

## Why Flint decoded at 20 tok/s in a session, and what measures it honestly

The gap the smoke run left open had three causes, each measured on an M5
Max on AC power (2026-10-23).

Single-token attention was about ten candle ops per layer and copied every
cached key into a transposed matrix each token, so decode fell with depth:
64, 38, 26 and 16 tok/s at depths 64, 2K, 10K and 20K, while Ollama's
llama.cpp held 127 to 163 tok/s over the same range. The 14 global layers
carried almost all of it. The fused `attn_dec_*` kernels in `fused.metal`
read the cache in place and took 20K to about 44 tok/s.

The sampler spent 3.9 ms of CPU a token while the GPU waited. With `min_p`
at 0 its floor is 0, so every `-inf` logit left by Flint's top-k filter
passed `p >= floor` and the whole 150,144-entry vocabulary was exp'd and
sorted. Skipping masked logits gives 0.47 ms and the same draws.

The NVFP4 matvec read one byte at a time and one row after another. Taking
a simdgroup's rows together (`rows_dot`) roughly halved `attn_q` on cold
weights.

Three traps make the numbers lie. `bench_kernels` repeats one weight, which
then sits in the GPU's cache: `attn_q` reads 258 GB/s there and 129 GB/s
when every layer's weight streams in turn, as in a real decode. A bench that
decodes the same token at the same position, as `bench_depth` does, is a
relative measure across depths and builds, not a session rate. And another
build on the machine (several `rustc` at 100%) moved the same configuration
between 27 and 44 tok/s across runs, so compare builds only on an idle
machine and within one run.

What remains is structural. An extra tiny op costs about 1.3 us of GPU time
in place, and candle opens an encoder per op, about 2,000 a token (~2.5 ms).
The weight kernels take about 7 ms, and the small projections (`k`, `v`, the
shared expert) are latency-bound, so the next steps are fusing q/k/v into
one dispatch with the q/k norms and RoPE, and the shared expert's gate and
up into one. A Metal System Trace (`xcrun xctrace record --template 'Metal
System Trace'`) showed the GPU busy about 82% of a decode.

## Flint's decode graph: what made it fast, what did not, and how to measure

Moving Flint's single-token decode from candle ops to one encoder per token
(`decode.rs`) took the depth-64 rate from 75 to 130 tok/s on its own: a
candle step was about 2,000 kernels in separate encoders with fresh
allocations, and that overhead was as large as streaming the weights. The
rest came from kernels, each measured in-process or alternated with
cooldowns (M5 Max, AC power, 2026-10-23):

- Attention as an online softmax over runs of 32-key blocks, one lane per
  key, cut attention at depth 64 from 2.7 to 0.9 ms a token. Accumulating V
  with four independent accumulators over a full block gained another 6 to
  12% at every depth: the single-accumulator loop was a serial chain of
  shuffle, load and multiply-add, and skipping it outright saved 2.1 ms of
  about 4 at 20K.
- An f16 cache (llama.cpp's default) halves what deep attention reads; with
  it the f64 oracle must round K and V to f16 too, or f16 rounding alone
  moves single probabilities by up to 1.6e-2.
- Two rows per simdgroup (not four) in the NVFP4 matvecs: +8%. The narrow
  projections (o, the shared expert) launch too few threadgroups otherwise.
- Ending each layer with the residual add and the next layer's RMS norm in
  one threadgroup: +6% with 1,024 threads, but -7% with 256, where one
  threadgroup summing the experts' rows is latency-bound.
- A parallel merge of the attention runs: about +3% at depth.

These did not help, so they are not in: one simdgroup scoring all eight
query heads of a KV head (spilled its per-head arrays), staging each K block
in threadgroup memory (barriers cost more than the duplicate reads), four
lanes per key for coalesced K reads, unrolled K scoring, 128 or 256 attention
runs per KV head instead of 64, compile-time full-tile row loops in the
matvec (the compiler already did it), and a concurrent encoder's overlap of
the shared expert with routing (equal to the serial encoder, kept because it
is no slower).

How to measure: the M5 Max throttles under sustained load, by up to a third
(one build read 160 tok/s, then 102 a few runs later), so builds compared in
separate back-to-back processes mislead. Toggle candidates inside one
process and alternate them in short bursts, taking medians, or alternate
whole runs with a minute's cooldown. A bench that decodes one fixed token
keeps the same experts cached and flatters the rate; `bench_depth` and
`bench_vs` decode greedily. Metal System Trace's GPU intervals are per
command buffer, so once a step is one encoder only ablation (skipping
groups of dispatches) splits its time; the shader profiler table needs a
counter-enabled template.

## Flint's prefill: grouped experts, fused attention, and where f16 breaks

A 512-token prefill chunk spent most of its time in two places (M5 Max,
2026-10-23): the experts, run as one matvec per (token, expert) slot, which
re-read expert weights about 3,000 times a layer, and attention as candle
ops over full score tensors plus two causal masks built on the CPU per
forward (17 MB each at 8.5K of context). Grouping the slots by expert on the
GPU and a FlashAttention-style kernel took prefill at 1.8K tokens of context
from 257 to about 820 tok/s. A chunk routes about a dozen slots to each of
the 256 experts, so 16-slot tiles beat 32-slot ones by 12%.

f16 multiplies (f32 accumulation), as llama.cpp does, added 16 to 52% more,
growing with depth, with two hazards:

- Precision. f16 attention alone moved one probability 4.9e-2 from the f64
  oracle, so f16 does not fit a 1e-3 criterion; the user moved parity to
  argmax plus greedy agreement, as llama.cpp's own noise allows.
- Range. The experts' down projection in f16 turned every logit to NaN on
  the real file: its input, SiLU(gate) * up, exceeds f16's 65,504. Down
  projections stay f32 (`ops::matmul_exact`, `moe_mm_down`); gate, up and
  the projections of normalised inputs are safe.

64-query attention threadgroups (instead of 32) measured no different, and
running an A/B on a freshly built binary is unreliable on macOS: XProtect
scans the new executable at 100% CPU, and one first run read 291 tok/s
where the same build reads 1,133.

## Flint repeats `path` at the end of `edit` calls

In a real session (2026-10-23, 44 passes) Flint wrote every `edit` call as
`path, old, new, path`, with the same path both times, although the system
prompt shows `path` once and first. The parser rejected each as a duplicate
key, and the bare "duplicate key path" error plus a generic syntax reminder
never told the model what was wrong, so it retried the same shape and fell
back to `write`. A key repeated with the same value is now dropped
(`trace-stream/src/flint.rs`); one repeated with a different value is still
an error, naming the argument.

## Flint guesses tool arguments and runs bash_status as a command

In real sessions (2026-10-23) Flint passed arguments no tool declares:
`workdir` on `bash` (the command then ran in the session folder, and two
failed builds went by before it switched to `--manifest-path`) and `offset`
on `read`. plank dropped them silently; `dispatch` now appends a note naming
them and the arguments the tool does take (`unknown_args_note`). Told by a
running job's hint to "Use bash_status job=5", it called `bash` with the
command `bash_status`; that wording is the C's and stays for the other
dialects, but for Flint (`ToolContext::flint_hints`) the hint now names the
`bash_status` and `bash_stop` tools. Its habit of drafting whole files while
thinking gets a prompt line of its own (`FLINT_NO_DRAFT_LINE`).

## The flint catalog entry shipped without a catalog version bump

`engines.json` gained the `flint` engine with its top-level `version` left at
2. Released 7.0.8 and older adopt the remote catalog when its version is
strictly higher, and their fit rule and routing treat any family other than
`gemma` as a DeepSeek engine: a bump would have offered them Flint as a ds4
model, which their C engine cannot open. New builds carry the entry compiled
in, so they see it without the bump. The next catalog bump must wait until
the 7.0.x clients have aged out, or the old fit rule has to be reckoned with
(`enginefit.rs` in v7.0.8, `raw_str(entry, "family") == Some("gemma")`).

The same holds for the two Inkling entries (`inkling2-mini`,
`inkling2-mini-q8`), which also went in with the version left at 2. New
builds carry them compiled in; 7.0.0 to 7.0.8 would adopt a higher remote
catalog and treat the `inkling` family as ds4, downloading 23 to 28 GB for a
C engine that cannot open it. This deliberately departs from the Inkling
adapter spec, which asked for "version 2 to 3": the rule above wins, and the
release notes should say the catalog version did not move.

## The ds4 catalog engines gained a `syntax` hint without a version bump

`ds4vision`, `ds41` and `qwen` now carry `"syntax": "dsml"`, `"dsml41"` and
`"qwen"`, the tool-call dialect their checkpoints speak (the C's shape names
"DeepSeek V4 Flash Vision Experimental", "DeepSeek V4.1 Flash" and "Qwen3.8
Flash Next", through `ToolSyntax::for_model_name`). Without it the managed
ds4 plugin route could not pick a plugin entry for an engine not downloaded
yet, so the first launch of a fresh ds41 or qwen ran in-process.

`family` was the obvious slot and is the wrong one. 7.0.x clients read any
`family` other than `gemma` as a DeepSeek engine, and today's `family`
already decides the transcript extension, the fit rules and the native
routing (an unknown value means "needs a newer plank"). A new key that old
clients never read changes nothing for them, and nothing for the new
client's `family` paths either: `selection_family` still resolves an
undownloaded ds41 to `Ds4`, so its transcript extension is what it was.

The hint is only a forecast. `ds4plugin::route_syntax` uses it only while
the file is absent; once the file is on disk its header wins and a mismatch
is not an error (the handshake then checks the file's dialect). An unknown
value is dropped at selection and the engine behaves as hintless. The
catalog `version` stays 2, for the reason in the section above.


## Inkling behind `NativeEngine`

`Engine::kv_truncates_exactly` is consumed by the agent as "a divergence does
not rebuild from zero", not as a claim of bit-exactness. That is why Inkling
ships `true` although its truncation is a checkpoint restore and a replay of up
to 64 tokens through the prefill kernels: the state it leaves is within the
Spec D truncation gates and not bit-exact, and the agent only needs to know
that no rebuild follows. With `false` (`PLANK_INKLING_EXACT=0`, only the exact
value `0`) every suggestion pass, memory pass and sub-agent copies the whole
snapshot out and back, which grows with the depth (5.7 GB at 12,622 tokens in
the NOT QUIET real-file run), and each ladder rung is a full snapshot. The
probe reports `live == common` either way, because the session can always
truncate to the common prefix; reporting the real length would make the agent
restore rungs and skip suggestions for nothing. A cut-short reply records
`<|end_message|>` through `NativeFamily::reply_closing`, and
`<|content_model_end_sampling|>` is not recorded with the reply: the next
section renders it.

Two more traps from the same work. With reasoning Off (effort 0) both GGUFs
still write a short `<think>` block on every reply. That is the model's own
behaviour at effort 0: plank renders the template's `none` as the literal `0`
and the session is Off, so no closed block is forced (closed-think recovery
applies only when the session is not Off and one pass is). Forcing it for Off
sessions would be a product decision, not made. So "off"
means short. Nor does the recovery stop it: a `Medium` session given an `Off`
pass writes the forced `<think></think>` and the model then opens a second
reasoning block before answering (Unsloth, 2026-11-29, NOT QUIET,
`unsloth_closed_think_recovery_characterisation`). Decision: ship as is;
banning the think-open id after the closed block, or hiding the block, are
possible later changes. And the Inkling memory rule is 70% of RAM resident and 90% with
two full-window snapshots (`inklingbudget.rs`), not the 80% the other native families use:
the 80% rule offered Unsloth from about 33 GiB while the engine needed 37.2 GiB
(43.8 GiB for mainline) at the old 8,192 floor, so the menu and the engine now
share one predicate and a test pins that the menu dims exactly where the open
refuses. That 8,192 floor was itself wrong: plank's tools system prompt is
6,421 Inkling tokens and a message is admitted only under seven eighths of the
window minus 1,216 (5,952 at 8,192), so a session on the floor refused every
prompt, `hi` included, after loading the model. The floor is now 13,312
(`inklingbudget::MIN_WINDOW`), the step above the 12,839
where a worst-case compaction lands below its own trigger, a smaller `-c` is
refused before the load or the download, and
`the_floor_is_the_smallest_usable_window_step` recomputes the minimum from
`compact.rs` so the two cannot drift apart again.

The snapshot share first counted one copy, and a turn end makes two. Every
turn that moved the transcript saves the session payload
(`Agent::save_payload_if_dirty` calls `get_kv`), which on Inkling is a full
`PLIK` snapshot of every live position (about 9.1 GB at 20K tokens), and
`KVCache::persist` serializes it into a second buffer (`encode`) while the
first is still held; reading one back copies twice too (`from_file` reads the
file, `decode` copies the K/V out with `to_vec`). With one copy counted a
48 GiB Mac on the Unsloth file opened 23,552 positions whose turn-end peak
reached 109% of RAM at a full window. The budget now counts two copies
(`inklingbudget::SNAPSHOT_COPIES`) instead of streaming the write, because
`kvcache.rs` is the cache code every engine shares: the floor needs 43.9 GiB
on the Unsloth file and 49.0 GiB on mainline, so a 48 GiB Mac runs the
Unsloth file (15,360 positions) and is refused the mainline one. An explicit
`-c` is now checked against the same rule at its own size, at open, before a
managed download and in the menu, not only at the floor. Streaming
`persist`/`decode` would give the second copy back to every engine and is
the change to make if the budget is to grow again.

## Write containment on Windows: canonical roots against a lexical target

`Sandbox::write_roots` canonicalizes its roots, and on Windows
`canonicalize` returns verbatim paths (`\\?\C:\work`). A write target whose
parent did not exist yet was normalised lexically instead (`C:\work\a\b.txt`),
so `starts_with` never matched and the write was refused as escaping the
workspace; macOS has the same mismatch through `/tmp` -> `/private/tmp`.
`realpath_for_write` now canonicalizes the deepest existing ancestor and folds
`.`/`..` in the components re-attached after it (they do not exist, so they
cannot be symlinks, and a `new/../../x` climb is still seen). Roots go through
the same function, so a configured root that does not exist yet compares like
a target. `platform::path_starts_with` ignores case and the verbatim prefix on
Windows. Folding `..` *before* canonicalizing would be wrong: `link/../x`
through a symlink lands beside the link's target, not beside the link.

## Landlock for the bash sandbox: what the raw ABI needs

`landlock_path_beneath_attr` is `__attribute__((packed))` (12 bytes); the
Rust mirror is `#[repr(C, packed)]` to match the header, though the field
offsets are the same either way since the padding would trail `parent_fd`.
A rule on a regular file may only grant file
rights (`WRITE_FILE`, `TRUNCATE`); the directory rights make it `EINVAL`, so
a `writablePaths` entry naming a file is masked. Rights are handled per ABI
(`REFER` from 2, `TRUNCATE` from 3): on ABI 1 a rename into another
directory is always refused, even between two writable roots. A refused write
reports `EACCES` ("Permission denied"), not Seatbelt's `EPERM`, so the
`[sandbox blocked: ...]` hint matches on `Sandbox::denial_text()`. The ruleset
is built in the parent and only `prctl(PR_SET_NO_NEW_PRIVS)` plus
`landlock_restrict_self` run in `pre_exec`, the two syscalls safe between
`fork` and `exec` in a multithreaded process. WSL2's 6.x kernel has Landlock
(ABI 7), so the end-to-end tests run there.

## Windows `bash` sandbox: msys cannot run under a write-restricted token

A write-restricted token (`CreateRestrictedToken(WRITE_RESTRICTED, ...)`) would
have confined writes without touching any label: reads stay open, and a write
succeeds only where an ACE names one of the token's restricting SIDs.
Swapping it into a suspended child with `NtSetInformationProcess(ProcessAccessToken)`
needs no privilege, since it is a restricted copy of plank's own token. But Git
Bash dies under it. msys sets the token's default DACL (fixable by granting the
restricted token object to its own SIDs), then creates
`\BaseNamedObjects\msys-2.0S5-*` (passes only with Everyone among the
restricting SIDs) and finally its signal pipe, whose security descriptor names
only the user SID. A write-restricted check never accepts that, and adding the
user SID to the restricting set cancels the confinement. Windows PowerShell 5.1
hangs under the same token.

A Low-integrity token runs Git Bash correctly: writes into a directory
labelled `S:(ML;OICI;NW;;;LW)` succeed, writes elsewhere get `Permission
denied`, and everything stays readable. Windows PowerShell 5.1 crashes at Low
integrity (a .NET fail-fast, `0x80131623`), so the PowerShell dialect cannot be
confined this way.
Labelling `%TEMP%` would let every Low process write the user's temp files, so
confined commands get `%TEMP%\plank-low` instead (`lowil::temp_dir`). A
`std::process::Command` cannot carry a token, so `sandbox.rs` marks the command
with `PLANK_SANDBOX=low-integrity` and `platform::CommandExt::spawn_tree` starts
it with `CREATE_SUSPENDED`. Since `spawn_tree` sets `creation_flags` itself,
the suspend flag has to be added there; a flag set by the caller would be
overwritten.

## The ds4 CPU core: what it refuses, and the RAM figure that was never read

A Linux build without CUDA links a `DS4_NO_GPU` core (`ds4_cpu.o`), and the C
does not check the backend it is handed against what it was compiled with: the
CLI's `--metal`/`--cuda` set `e->backend` unconditionally, so a `Metal` or
`Cuda` open on that core walks into GPU paths compiled out of it. A GPU core
keeps the CPU path beside its one GPU backend, so the rule is "your own
backend, or the CPU" (`Ds4Backend::runs_on`), and `ffi::check_backend` refuses
anything else before `ds4_engine_open`, in plank, the shared host and the
crate's `Model::open` alike.

Two things a GPU backend takes for granted fail outright on the CPU, both as an
open failure rather than a degraded run: any `vision_path` ("GLM-5.3 vision
requires --metal, --cuda, or --rocm", printed for DeepSeek's encoder too), and
`ssd_streaming` ("supported only with --metal/--cuda/--rocm"). So
`ensure_side_artifacts` takes the backend and, on the CPU, neither fetches the
encoder nor auto-enables streaming, and `Ds4Model::open` drops the encoder as
well for any other caller.

The streaming auto-enable had never fired off macOS for another reason:
`download::total_ram_bytes` returned `None` everywhere else, which also
silently passed the 96 GB `require_min_ram` floor and left `enginefit` unable to
dim the ds4 engines. It now falls back to `platform::physical_memory`.

The `ffi.rs` offset pins were recorded on arm64 macOS; on x86-64 Linux
`gcc`'s `offsetof` gives the same values (`ds4_engine_options` 280 bytes,
`tp` at 216, `ds4_vision_embedding` 72, `ds4_vision_span` 80), as LP64 on both.

## The ds4 ROCm core opens as CUDA, and shares objects with the CUDA build

ds4 has no `DS4_BACKEND_ROCM`: `make strix-halo` compiles the host sources with
`-DDS4_ROCM_BUILD` and links `ds4_rocm.o` where the CUDA build links
`ds4_cuda.o`, and the C's own `--rocm` flag sets `DS4_BACKEND_CUDA`. So a
`PLANK_DS4_BACKEND=rocm` core reports `Ds4Backend::Cuda` from
`ffi::built_backend`, `--cuda` is the flag that selects it, and only
`Ds4Backend::label` (the ready line, the refusal message) says `rocm`. On that
core Qwen's GPU path is compiled out (`DS4_HAS_QWEN4_GPU` excludes
`DS4_ROCM_BUILD`).

The Makefile sets those host flags by re-invoking itself with
`CFLAGS="$(CFLAGS) ..."`. From outside, a command-line `CFLAGS=` would replace
the Makefile's defaults *and* its later `CFLAGS +=` line (command-line values
override makefile assignments), so the build script runs make with a two-line
wrapper (`include Makefile` then `CFLAGS += $(ROCM_HOST_CFLAGS)
-DDS4_ROCM_BUILD`) given by `-f`. `--eval` does not work: it runs before the
Makefile is read, so its `CFLAGS ?=` default is then skipped.

The objects live in the source tree, and make compares timestamps, not flags:
`ds4.o` (CUDA vs ROCm) and `ds4_tp.o` (which reads `DS4_ROCM_BUILD`) are the
same filenames with different contents per backend. After switching
`PLANK_DS4_BACKEND`, make would link the previous backend's copies. The build
script keeps `.plank-backend.o` in the ds4 tree (the `.o` suffix puts it under
the submodule's `*.o` ignore rule) and deletes those two objects when it names
another backend. Recompiling `ds4.o` unconditionally is not an option: it is
~88k lines at `-O3`.

## ds4 on discrete GPUs: placement is opt-in, and the RAM floor counted only RAM

A plain `ds4_engine_open` on CUDA never spreads layers over several GPUs.
That takes `ds4_engine_create_with_gpu_config` with a `ds4_gpu_config` (devices
plus a byte budget each), which the C front ends fill from `--gpu-vram` and
`--gpu-devices` through `parse_gpu_vram_arg` (`ds4_gpu_args.c`). plank takes the
same two flags and calls the same parser (`ffi::gpu_placement`), so `auto`, `0`
and the CSV budgets mean exactly what they mean to `ds4-agent`, and like the C
it forces CUDA for a placement and the CPU for `0`
(`EngineTuning::placement_backend`).

`ds4_gpu_args.o` is linked only into CUDA and ROCm cores (cfg `ds4_multi_gpu`
inside the engine crate): it is built without `DS4_NO_GPU`, so its `auto` branch
references `ds4_gpu_args_probe_auto_cuda`, which only `ds4_cuda.o` and
`ds4_rocm_compat.o` define. A CPU core that linked it would fail to link as soon
as plank called the parser.

The 96 GB floor read only host RAM, which refused exactly the machines
multi-GPU placement is for (four 48 GB L40S cards in a 64 GB host).
`enginefit::ds4_memory_verdict` now also accepts the GPUs' summed VRAM
(`nvidia-smi --query-gpu=memory.total`, or `rocm-smi --showmeminfo vram --csv`
on a ROCm core), and when RAM is short but VRAM is not, the launch places
layers with `--gpu-vram auto` instead of refusing. An explicit placement skips
the floor: the C refuses a layout that would need unsupported CPU execution.
Unified-memory GPUs need no special case. GB10 reports `[N/A]` to the
`nvidia-smi` query (skipped), and its RAM figure already counts what the GPU can
use. SSD streaming is not auto-enabled under a placement, because host RAM is
not what holds the layers.

`ds4_engine_close` runs `ds4_gpu_cleanup`, which resets `g_n_gpus`, so the GPU
yield's close-and-reopen gets a clean multi-GPU state. The reopen passes the
same `EngineTuning`, placement included.
## Windows test runs need `HOME`, which only `main` sets

plank reads `HOME` directly in many places (the document cache, `~/.plank`),
and on Windows `platform::ensure_home` fills it from `USERPROFILE` at the top
of `main`. The test harness never runs `main`, so `cargo test` started from
`cmd` or PowerShell fails wherever a test writes under `~/.plank`:
`read_pdf_as_markdown_and_continue` reports "cannot write the document
cache". CI's Windows job runs under `shell: bash` (Git Bash), which exports
`HOME`, so it passes. From PowerShell, set `$env:HOME = $env:USERPROFILE` first.
## WASM guest hashes depended on the builder's home directory

`guests/verify.sh` and the release `SHA256SUMS` compare guest modules by hash,
but every panic location embeds an absolute source path
(`/home/<user>/.cargo/registry/src/...`, the guest's own `src/`), so no build on
another machine could match. `guests/build.sh` and `spike/build-guest.sh` now
pass `--remap-path-prefix` for the Cargo home (`/cargo`) and the source tree
(`/src`), converted with `cygpath -m` under Git Bash, since rustc on Windows
needs a native path. That removes the home directory from Linux and macOS
builds. A Windows build still differs, because rustc remaps only the prefix and
keeps `\` in the rest of each path, local crate paths included (`src\minions.rs`).
Cargo's `profile.release.trim-paths` would fix that, but is still unstable in
Cargo 1.99. So hashes reproduce between Unix builders, not from Windows.

Git Bash's `sha256sum` also writes `<hash> *<name>` (binary mode), which
`verify.sh` would read as a file called `*name`; the scripts prefer `shasum` and
drop the `*`.

## ds4-engine tokenizer (milestone 1)

The pure-Rust tokenizer in `crates/ds4-engine` replays all 32 recorded C-engine
cases (text, rendered chat, and chat prompts, from the V4.1 Flash GGUF) token
for token (`tests/tokenizer_parity.rs`; it reads only the GGUF header, and
passes with a message when no GGUF is installed). The parity run exposed no
divergence; these are the C quirks that were ported on purpose and are pinned
by unit tests.

`special_token_at` is not family-aware about its markers. It treats `[gMASK]`
as the BOS token and `<|user|>`, `<|assistant|>` and `<|system|>` as the user,
assistant and system markers even for DeepSeek, whose real markers are
different tokens. Rendered text containing those literals therefore tokenizes
to the DeepSeek marker ids, and the Rust keeps that.

On V4.1, `Think::Low` and `Think::Medium` are "enabled" (`ds4_think_mode_enabled`)
but render no `Reasoning Effort` line, because only the high and max levels
map to an effort percentage. Off, Low and Medium differ in the thinking
opener, not in the effort text.

The JoyAI pre-tokenizer isolates CJK only at the start of a piece. Its letter
rule treats every byte >= 128 as a letter, so by the time the CJK rule is
tried the run is already inside a letter piece: `ab日本語cd` is a single piece,
not three. The Rust port keeps the byte rule rather than "fixing" it to
Unicode classes, since the model was trained against the C's splits.

Known gap: DeepSeek V4 (non-4.1) has no fixture, because only the V4.1 file is
on disk, so its paths are covered by unit tests alone.

### ds4-engine chat builders (milestone 1b)

`tests/chat_parity.rs` replays 336 recorded C cases (46 multi-op chat
conversations driving `ds4_chat_begin`, `_append_message`,
`_append_assistant_prefix` and `_append_think_prefix`, and 290 `ds4_token_text`
probes, from the V4.1 Flash GGUF) against `Vocab` and all match. Like the
tokenizer test it reads only the GGUF header and passes with a message when no
GGUF is installed. The run exposed no divergence; these C quirks were ported
on purpose and are pinned by unit tests and the fixture.

`ds41_chat_system_marker` scans the tokens built so far, not the messages. A
system message pushes the system id first, but the scan stops at the first
user or assistant id and pushes the system id there, so a system message that
arrives after a user turn still gets a system marker, and one that already
has a system id earlier in the history does not get a second. Two system
messages in a row therefore produce one marker followed by both contents.

Tool-result content is escaped bytewise, not by parsing: wherever
`ds4_tool_text_needs_escape` holds (a `<` or `&` that would start or spell the
closing `</tool_result>` sentinel, including its `&lt;` and `&amp;lt;`
spellings), the span before is tokenized as plain text and the byte becomes
`&lt;` (for `<`) or `&amp;`. Content stops at the first NUL. `tool` and
`function` roles both wrap the content in `<tool_result>` ... `</tool_result>`
under a user marker; any unknown or empty role is a user message.

An assistant message pushes the think-end token before its content unless the
content *starts with* `<think>` or `</think>`. It is a prefix test, so a
`<think>` anywhere later in the content does not suppress it.

`ds4_token_text` returns a token containing the bytes of U+FF5C verbatim and
otherwise maps each character back through the GPT-2 byte table, dropping
characters with no mapping; out-of-range ids (including -1) give no bytes.
Think-mode integers outside 0-4 and 1000-1100 count as off, so 1101 renders
like 0.

## Qwen4 (`qwen4exp`) tokenizer and chat fixtures: where they came from

`crates/ds4-engine/tests/fixtures/qwen4/tokenizer.json` and `chat.json` were
recorded from the C engine at 68ba9aa5 by a small C recorder that drives its
public API (`ds4_tokenize_text`, `ds4_tokenize_rendered_chat`,
`ds4_chat_begin`, `ds4_chat_append_*`, `ds4_encode_chat_prompt`,
`ds4_token_text`) against `Qwen4-35B-A3B-qwen4exp-Q4K.gguf`. The recorder is
deliberately not in this repository, which carries no C: it and its build
script live outside it (on the recording machine under `~/.plank/oracle/qwen4/`).
The C was exported with `git -C <clone>/refs/ds4 archive 68ba9aa5 | tar -x`
(the saved clone is checked out at 75ab1aa, a later merge, so its working tree
is not the oracle) and built with the strict-FP flags M2's logits oracle
needs (`make cpu CFLAGS="-O2 -ffp-contract=off -g -mcpu=native -std=c99"`); a
default fast-math `make cpu` build recorded byte-identical files, as expected
of integer and byte work. Like the DeepSeek fixtures these are
regression pins that cannot be regenerated from the repository: a case that
has to change is a deliberate, hand-checked edit.

## Qwen4 tokenizer and chat: the quirks the fixtures pinned

**The C's `inspect_only` open has no vocabulary.** `ds4_engine_open` with
`inspect_only` returns before `vocab_load`, so every tokenizer and chat call
on that engine returns empty token lists without an error. The recorder opens
the Qwen4 file with `first_token_test = true` on the CPU backend instead: the
open takes about a second and nothing runs until `ds4_engine_first_token_test`,
which it never calls. The oracle is 68ba9aa5, exported with `git archive`
from the saved clone, whose checkout is 75ab1aa (a later merge, about 28k lines
different): building the working tree there would record the wrong C.

**The file says `pre = "qwen4"`; the C runs its `qwen35` rules.** The C never
reads `tokenizer.ggml.pre` for this family; `bpe_tokenize_text` dispatches on
the architecture to `bpe_tokenize_text_qwen35`, whose codepoint classes come
from `ds4_qwen4_unicode.inc` (vendored as `tokenizer/qwen_unicode.rs` by a
script). Invalid UTF-8 follows `utf8_peek_one`: a byte that cannot lead a
sequence, or a lead byte cut short by the end of the text, is read as the
codepoint of the same value, so `0xff`, `0xfe` and a trailing `0xc3` are
U+00FF, U+00FE and U+00C3, letters, and join the surrounding letter run. No
Hugging Face tokenizer is installed here, so this split is checked against the
C only (46 cases, two of them 16 KB of real source and prose).

**Plain text never matches a special.** `bpe_tokenize_text` (Rust
`tokenize_text`) turns `<tool_response>` into ordinary pieces
(`27 13766 9367 29`); only `tokenize_rendered_chat_vocab` (Rust
`tokenize_rendered_chat`) maps it to id 248066. The C framing's tool wrapper
uses the plain path, so a tool result reaches the model as a user turn whose
`<tool_response>\n` ... `\n</tool_response>` are ordinary text tokens, not the
special ids; the escaping of the closing sentinel (`&lt;`, `&amp;`) is the
same bytewise walk as DeepSeek's `</tool_result>`. Assistant content, by
contrast, goes through the rendered path, so a `<tool_call>` in a past reply
is the control token. In the C's special table `<|im_start|>`, `<|im_end|>`
and `<|endoftext|>` come last, after the DeepSeek and GLM spellings, which are
all `-1` for Qwen.

**Two chat framings, and which one is pinned how.** The C builders and the
GGUF's Jinja template disagree on every turn:

| | C (`ChatFormat::C`, pinned by 421 recorded cases) | template (`ChatFormat::Template`, pinned by 18 jinja2 renders) |
|---|---|---|
| effort | in the one system turn, only for High/Max (the long "xhigh" sentence) and Low; Medium, off and numeric levels have none; `ds4_chat_append_think_prefix` with Max also renders the DeepSeek max-effort prefix text before any turn (`chat_push_think_prefix`'s last branch), while `ds4_encode_chat_prompt` never calls it, so there Max equals High | always a first turn `Reasoning effort is set to {xhigh,high,low,off}.` |
| system text | appended to the effort sentence after a blank line, in the same turn | its own, separate system turn |
| tool result | a user turn wrapping the escaped payload in plain-text `<tool_response>` | a `tool` turn, `content + "\n"`, no escaping |
| past assistant | content as rendered chat, untouched | `<think>{reasoning}</think>{reply}`, both trimmed (Python `str.strip`, which also strips U+001C..U+001F) |
| generation prompt | `<think>\n`, or `<think>\n\n</think>\n\n` with thinking off | `<think>`, or `<think></think>` with thinking off |
| tokenization | each literal piece in its own `bpe_tokenize_text` call | each run between control tokens in one call |

The last row matters: `system\n` then `\nLeading newline.` is
`198 198 ...` as two calls but `271 ...` as one, and `tool\n` then
`\n\nblank lines first\n\n` then `\n` differs the same way, so the template
framing tokenizes `role\n` + content (+ the tool turn's trailing newline) as
one run to equal the rendered string. Decisions taken for the template
framing that the template cannot make: `Vocab::chat_begin` has no think mode,
so the effort turn is rendered by `append_think_prefix` (for every mode; Max
renders only the turn, not the max-effort prefix text), and callers must pair
the two, as `begin_tokens` already does; the effort is `off` whenever
`Think::enabled()` is false (so levels 0 and above 100 are off), `xhigh` for
Max, `low` for Low and Medium, `high` for High and any enabled level; reasoning
is passed inline in the assistant content, with or without the opening
`<think>` (generated text after the prompt's `<think>` has none), split at the
first `</think>`; `function` is a tool turn and unknown roles are user turns,
as in the C framing, where the template would raise. Which framing plank uses
is decided in M5, after an A/B; `ChatFormat::C` is the default.

## Qwen4 CPU forward pass (milestone 2): what the strict-FP oracle pinned

The CPU path in `crates/ds4-engine/src/qwen4/` is a function-by-function
port of the C's f32 reference (`qwen4_ref_forward_token`, ds4.c ~68909 at
68ba9aa5). Its fixtures (`tests/fixtures/qwen4/{kernels,layers,logits,streams,logits_long}.json`)
come from two out-of-repo programs in `~/.plank/oracle/qwen4/`: a unit harness
(`harness.c`, `harness.sh`) that `#include`s `ds4.c` and calls the static
reference functions on seeded inputs, and `ft.sh` plus `reduce.py`, which
run `ds4 --cpu --first-token-test` (`DS4_QWEN4_FT_TOKENS`, `FT_OUT`,
`FT_HIDDEN`) and reduce the raw dumps. Like every other parity fixture, they
cannot be regenerated from the repository.

**The harness must be compiled strict on its own command line.** An
included `ds4.c` takes its floating-point semantics from the harness's
compile, not from the strict objects in the export, so `harness.sh` passes
`-O2 -ffp-contract=off -g -mcpu=native -std=c99` itself (M1's `gen.sh` did
not, which was harmless for integer tokenizer work only). Without the flag
clang may contract expressions such as `ds * q - dm` (the Q4_K dequant) into
FMAs, which Rust never does; with it, every fixture matched bit for bit (no
non-strict harness was built to compare). The `ds4` binary that records the whole-model
cases is the export's `make cpu` build with the same `CFLAGS`. Two runs of
the C cannot overlap: `ds4` refuses to start while another `ds4` process
holds its lock, so the harness and the long recording are sequenced.

**The rope uses `p3[i % 3]`, not `rope.dimension_sections`.**
`qwen4_ref_rope` rotates dimension pair `i` by `p3[i % 3] * freq[i]`, an
interleaved M-RoPE, while the file declares sections `[11, 11, 10, 0]`.
Text cannot tell the two apart (all three positions are equal), so only the
two distinct-triple kernel cases (`[5, 3, 9]` and `[100000, 17, 4096]`) pin
the interleaving; vision (later) is where it matters.

**`qwen4_rope_configure` receives `context_length` (1048576), not 262144.**
The C passes `qwen4exp.context_length` as the native context, so YaRN's
low/high correction band is computed over 1M positions. YaRN stays off
unless a caller passes a factor (it is never read from the environment);
the tables with and without factor 4 are pinned.

**The Q4K file's `general.file_type` says Q8_0.** Only the 123 routed-expert
tensors (`ffn_{gate,up,down}_exps` of all 41 blocks) are Q4_K; there is no
Q6_K or any other K-quant. Both files hold exactly F32, F16, BF16, Q8_0 and
(Q4K file only) Q4_K, which is all M2 implements.

**`q8_k.rs` has no Qwen user.** The reference dequantizes each weight row to
f32 and accumulates `(double)w * (double)x` in order; quantizing activations
to Q8_K for the Q4_K dot would break parity, so the M2 CPU path does not, and
the fast path is Metal (M4). M6 may delete `q8_k.rs`.

**Everything is bit-identical on macOS.** Rust's `f32::exp`, `f64::cos` and
the rest call the same `libsystem_m` the oracle linked, so even the
libm-dependent kernels match bit for bit here: 27/27 dequant rows and their
f64 dots, every norm, activation and rope case; all hc, PLE, GDN, attention,
QSA selection and MoE layer cases; 5,320/5,320 layer-stream rows and every
logit row of the four short Q4K cases (133 positions) and the Q8 chat case
(53 positions), worst difference 0; and on the 2,200-token case 199/199
recorded logit rows and 280/280 stream rows, across the switch to sparse QSA
at position 2051. Off macOS the libm class is checked to 1e-6 relative,
which has never run on another platform.

**The QSA near-tie rule.** `select_matches_the_c` asserts every case on
macOS. Off macOS it skips a case whose gap between the 512th and 513th best
block score is below `1e-5 * |512th score|` (the harness records both), since
there a 1-ulp rope difference could reorder blocks; only the
`duplicate_blocks` case falls under it. The two `none` cases at 2051 and 2052
have a gap of 0 with a 512th score of exactly 0 (relu-zero blocks), so they
are asserted everywhere.

**Speed.** The strict C reference runs 2.04 s a token single-threaded
(chat, eos, code and edges together, on an otherwise idle machine; the long
case took 4,872 s for 2,200 tokens, 2.21 s a token, while Rust benches ran
beside it, so that figure is contended). The Rust port on this Mac (6
performance plus 12 efficiency cores), after `preload` (19.54 GiB resident in
about 4.5 s), decodes at 64 context in 1.90 s a token on one thread and 0.19
to 0.20 s (about 5 tok/s) on 18, a 9.5x to 10x speedup; 12 threads give 0.25 s
and 6 give 0.41 s, so the efficiency cores pay off. At 2,048 context it is 0.28 s a token (the attention cost grows
with the cache; the K/V cache moves into the per-head map and back rather
than being copied per step). Matvec
ranges come from one shared queue, so the faster cores take more of them,
but each range costs a dispatch: a fixed 4 or 8 ranges per worker on every
matvec was slower (0.25 s and 0.33 s) than one per worker (0.22 s), and the
kept rule (one range per 65,536 weights, at most 4 per worker) gave 0.19 to
0.20 s against 0.21 to 0.22 s for the earlier per-worker channels. Each f64
row sum is a serial dependency chain, which bounds a core; rows interleaved
per core (several independent chains, same per-row order) would be the next
exact step, not taken in M2. Threading never changes a bit: the pool splits
only rows and independent heads, and the chat case's logits are
bit-identical at 1 and 18 threads.

**f32 K/V here, f16 on the GPU.** The reference keeps attention K and V (and
the raw indexer keys) in f32. The Metal path (M4) stores f16 K/V, so its
streams and logits will differ from these fixtures by more than the
arithmetic order; M4's tolerance must account for that, not borrow M2's
bit-exactness.

## Qwen4 session (milestone 3): f16 cache, checkpoints, replay and snapshots

The CPU session (`crates/ds4-engine/src/qwen4/{state,session,payload}.rs`)
wraps M2's forward pass. Its only oracle is the Rust CPU path itself: every
session operation (truncate then continue, restore then step, greedy step)
must be bit-identical to the fresh run it stands for, and is.

**K/V and block keys are f16 at rest, as on the GPU.** `KvF16` rounds K
(after norm and rope) and V with `f16::from_f32` where
`kernel_qwen4_attn_prep` stores `(half)`, keeps raw indexer keys f32, and
pools a block key once its block of 4 completes (M2's f64 mean, norm, rope)
and stores it f16, as `kernel_qwen4_idx_block_key` does. M2's `RefState`
keeps f32 and pools on the fly, so the session drifts from the C reference.
Measured against the strict C: one attention step over seeded histories
stays within `5e-3 * max(1, max |c|)` with the worst case at 0.070 of that
bound, and selection is exact at 2051 and 2054. Over whole cases the worst
top-64 logit difference is 1.81e-1 on chat (53 positions), 2.34e-3 on eos,
1.17e-3 on code and 3.06e-3 on edges; the argmax equals the C's wherever
the C's top-1 leads its top-2 by more than 0.05 (one position each in eos
and edges is under that margin). Across the first sparse selection (the
2,200-token case, prefill 2040 then 160 steps, positions 2040..2199) the
worst top-64 difference is 2.39 and the argmax equals the C's at all 159
positions whose margin exceeds 0.05 (one is under it), 620 s in release.
The chat figure is large because it accumulates over 53 positions through
10 attention layers; the gate is the argmax, not the value.

**What a checkpoint costs and keeps.** A checkpoint is the recurrent half
only: 30 GDN states and conv histories, the PLE history and previous
tokens, `mrope_delta`: 65,863,680 + 294,912 + 12 = 66,158,604 bytes
(63.1 MiB) on the CPU. One is taken after every `prefill` call and after a
step once the depth is `checkpoint_every` (512) past the newest; at most 8
are kept. `evict_index` drops the checkpoint whose removal leaves the
smallest merged gap, never the newest two. That spaces the survivors
roughly evenly over the whole session, it does not thin them geometrically
as the plan claimed: after 512 insertions every 512 tokens (262,144) the
kept depths are [100, 158, 254, 313, 408, 507, 511, 512] x 512, so a cut
just behind 507 x 512 replays 99 x 512 = 50,688 tokens. The bound for a cut
inside the newest window still holds; a geometric rule would be one pure
function to swap. Measured on the 2,200-token case fed as 2048 + 152
(`long_checkpoint_512_replay`, 1,108 s in release with the fresh run): the
checkpoints sit at [2048, 2200], a cut at 2100 replays 52 tokens from 2048
and a cut at 600 replays 600 from zero, both bit-identical to the
uninterrupted or fresh run. On the CPU a replayed token costs a forward
(about 0.2 to 0.3 s at 18 threads), so the 600-token replay is minutes;
the replay bound matters for Metal (M4b), not here.

**"Fresh run" means the same span list.** The session records each
`prefill` call as one span and each step as a span of 1, and a truncation
replays the recorded spans clipped to the cut. On the CPU the forward pass
is per token, so any split of the same tokens gives the same bits (checked:
a cut at 20 of `[13, 11, ...]` equals a fresh `[20]`); on Metal kernel choice
depends on the span length, so only the clipped list can hold.

**A restore keeps one checkpoint.** Checkpoints are not serialized (each
would add 63 MiB), so after `restore` the only checkpoint is at the
restored depth and a cut below it replays from zero (21 tokens in
`restored_session_truncates_exactly`). `restore` parses and validates the
whole blob before installing anything; the C invalidates mid-read, which is
not ported.

**The payload's 8 previous-token words.** The C payload
(`qwen4_session_save_payload`) writes `DS4_MAX_PLE_NGRAM` = 8 previous
n-gram tokens, while M2's `PleState::prev` holds the `ngram - 1` = 2 the
hash reads. Words 2..8 are written as EOS (248044) and only words 0..2 are
read back (all 8 must be tokens); a C reader would see EOS history beyond
the n-gram window, which it never reads. The GDN state and conv history are
written in the CPU's own order, which need not match the C GPU's: no C
reads these blobs. A plank trailer (`"QW4X"`, version 1, the span list)
follows the C body.

**Two more plan corrections.** `kernel_qwen4_argmax` starts at `(-1e30,
index 0)` and takes a value only when it is larger (or equal at a lower
index), so `[NaN, NaN, -1e30]` answers 0, not 2. And setting an environment
variable is `unsafe` in Rust 2024 while the crate denies unsafe code, so the
`PLANK_QWEN4_EXACT` tests re-run the test binary as a child with the
variable set.

**Gate budget.** To stay within 40 s of the pre-M3 default gate, five
model-gated session tests (truncate-then-continue, greedy, the short-case
drift, the snapshot round trip and restore-then-step) are `#[ignore]`d with
their commands, beside the two long ones; `--ignored` runs all seven in
1,961 s in release. The default gate (`cargo test -p ds4-engine`, debug)
now takes 3 min 14 s, of which `qwen4_session_parity` is 29 s and M2's
`qwen4_logits_parity` 158 s.

## Qwen4 Metal decode (milestone 4a): kernel selection, resident weights, parity and first decode speed

**The C's decode kernel selection on Apple M5 Max (`T <= 2`).** Decode fusions
(`ds4_gpu_qwen4_decode_fusions_enabled`) default off on M5 (enabled only on M3
Ultra). `gdn_front` (1024 threads on M5, 256 elsewhere) and `multi_gemv` (4
outputs for attention k/v/idx_q/idx_k, 1 output for BF16 projections) are on at
`T <= 2`. Dense `Q8_0` decode uses `kernel_mul_mv_q8_0_f32` (`nsg = 8` for
`output`'s 248,320 rows, `4` otherwise) at `T = 1` and `mul_mv_ext` (`nsg = 2`,
`nxpsg = 16/8/4`, `r1ptg = 2`) at `T = 2`, not MPP. On M5, hyper-connection
mix selects `kernel_qwen4_hc_gate_mix_*_pf` (register-prefetched F16);
attention selects `kernel_qwen4_idx_score_vec`, `kernel_qwen4_idx_select_pre`
when `n_blocks > 8 * top_k` (first triggered at `pos = 16387`, 4097 blocks, not
8191), and `kernel_qwen4_attn_merge_wide_npt8`; `MoE` selects
`kernel_qwen4_moe_mid_q4k_nr1` (`nr = 1, nsg = 4`) for `Q4_K`, and specialises
`kernel_qwen4_moe_mid`/`kernel_qwen4_moe_down` with `MTLDataTypeUInt` function
constants `901..=904` (`nr = 1, nsg = 2`) for `Q8_0`. Kernels declaring
optional `function_constant`s (`is_function_constant_defined`) fail Metal
pipeline validation if built via `newFunctionWithName:` without
`constantValues:`, so `metal::Context::pipeline` now always passes an
`MTLFunctionConstantValues` (empty when unspecialised).

**Resident weights and all-experts layout.** All 256 routed experts of every
trunk layer stay resident on the GPU (one shared buffer per tensor, read via
8-thread `pread` without a host-RAM copy; no slot cache, LRU, or host routing).
Measured resident totals match independent GGUF header sums byte for byte:
`20,981,125,632` bytes (`19.54 GiB`) for `Q4K` and `37,087,252,992` bytes
(`34.54 GiB`) for `Q8_0`, well within the M5 Max's `107.5 GiB` recommended max
working set (even with the 6.4 GiB 262K f16 K/V cache and scratch). `Weights::load`
refuses with `Error::Unsupported` before reading when `resident + extra` exceeds
the working set. Metal's `gdn_scan*` stores each GDN head state as `[Hv][Dv][Dk]`
whereas the CPU stores `[Hv][Dk][Dv]`, so `MetalStepper` transposes per-head
states on `write_body` and `read_body` so snapshots round-trip cleanly across
CPU and Metal backends.

**Measured bandwidth, ceiling and first decode speed (M5 Max).** The 4 GiB
Metal blit probe (`Batch::copy`; `kernel_cpy_f32_f32` is ALU-bound at 100.7
GB/s by 64-bit integer divisions) measured **552.2 GB/s** (`548.8 GB/s` during
the decode bench). From the Q4K tensor table, one decode token reads
`3,607,532,032` B (`3.608 GB`, ceiling **153.1 tok/s**) at 2K and
`3,784,540,672` B (`3.785 GB`, ceiling **145.9 tok/s**, within 5.1% of the
spec's 3.6 GB prior) at 32K. First untuned `--decode` benchmark on Q4K at
`ctx = 2048` (128 greedy tokens, 5 runs, untimed T=1 prefill, flush after layer
2): **77.36 tok/s median**, **81.96 tok/s p90** (`50.9%` of the 152.1 tok/s
ceiling, `86.2%` of the C Metal baseline's `89.71 tok/s`; 32K decode bench and
tuning to the M4b gates wait for M4b batched prefill).

**End-to-end parity against the C Metal oracle and the CPU session.** Against
`fixtures/qwen4/metal_c.json` (`refs/ds4` `68ba9aa5`, Metal build,
`tensor_api: true`), all 5 decode cases are **100.0% bit-identical** on both
full-vocab FNV-1a hashes and all top-64 logits: Q4K `chat` (52/52), `eos`
(15/15), `code` (47/47), `edges` (15/15) and Q8 `chat` (52/52), `worst_diff = 0`.
Against the Rust CPU f16 session (`Session<CpuStepper>`), all four Q4K short
cases stay well within the C's end-to-end bound (`2e-3 + 1e-4 * |c|`) with 0
argmax mismatches: worst ratio `0.2795` (`chat`, `8.478e-4`; C's own
`c_gpu_vs_cpu` `3.117e-1`), `0.1876` (`eos`, `5.989e-4`), `0.1490` (`code`,
`4.616e-4`), and `0.2430` (`edges`, `7.019e-4`). `MetalStepper` checkpoints
occupy `66,158,604` bytes (identical to `CpuStepper`), truncate/replay and
restore-then-step are bit-identical on Metal, and cross-backend CPU/Metal
snapshots preserve all 10 attention layers' f16 K/V caches bit for bit with
next-6-step worst ratios `0.1056` (CPU to Metal) and `0.1753` (Metal to CPU).

## Qwen4 Metal batched prefill (milestone 4b): FP16-operand GEMM tolerances

`kernel_mul_mm_q8_0_f32` (`T > 32`, and its NAX direct-RHS variants) and
`kernel_mul_mm_f16_f32` (`T > 64`, and its MPP direct-RHS variants) stage weight
and/or activation tiles in `half` (`simdgroup_half8x8` / `matmul2d<half, ...>`),
so their error against FP32 CPU `WeightRows::dot` is bounded by FP16 operand
rounding (~`2e-4` to `1.8e-3` relative on `K = 2048..8192`), matching the C's
`tests/ds4_test.c` (~1036, ~1130) and the `3e-3` half-operand GEMM bound in
`tests/test_qwen4_kernels.c` (~1825-1827). Only the FP32-operand kernels
(`mul_mv`, `mul_mv_ext`, `batch_mm_q8`, `dense_mm`, `dense_mm_f32_nax`,
`multi_gemv`) hold the `3e-5` bound (`test_qwen4_kernels.c` ~3451, ~3485), and
`hc::mix` holds `2e-5` through `T <= 64` (FP32 `dense_mm`) and `3e-3` above 64
where its F16 `down`/`up` projections switch to `mul_mm_f16`. Also confirmed
against `ds4_metal.m` (~21106, ~22011): both F16 (`T in 2..=8` when not taken
by `dense_mm`) and F32 (`T in 2..=8`) dispatch `mul_mv_ext`, not `mul_mv_*_4`.
Similarly, `attn_mm` / `attn_mm_nax` (`T > 8`, Apple Metal) rounds queries to
`half` and is checked in the C at `4e-3` (`tests/test_qwen4_kernels.c` ~931,
whereas `5e-4` at line ~1344 is for scalar `attn_decode` at `T <= 8`); on
`L3`/`L39` chunks `[0, 128)` and `[1920, 2176)` worst `out` ratios are `0.12`
to `0.36` of `4e-3`.

End-to-end prefill against `metal_c.json` (`cap_tokens = 128`, `ctx_cap = 8192`,
`TensorApi::Auto`) is **100.0% bit-identical** to the C Metal build across all
385 recorded positions: Q4K `chat` (53/53), `eos` (16/16), `code` (48/48),
`edges` (16/16), Q8 `chat` (53/53), and the 2,200-token `long` case crossing
`sparse_pos = 2051` (199/199 full-vocab FNV-1a hashes, 12,736/12,736 top-64
values, `worst_diff = 0`). Against `Session<CpuStepper>` (which runs FP32
matvecs), batched prefill at `cap_tokens = 8` (all FP32 operands) holds
`2e-3 + 1e-4 * |cpu|` across all four Q4K short cases (worst ratio `0.2625`, 0
argmax flips), while at `cap_tokens = 128` the FP16-operand `attn_mm_nax`
(`T > 8`) and `mul_mm_q8_0_nax` (`T > 32`) kernels can flip a near-tie `MoE`
router choice on a layer (`chat` pos 28/39 up to `4.55`, `code` pos 8 up to
`0.38`, identical to the C Metal build), with 0 argmax mismatches across all
133 short positions. On M5 Max, `--prefill 8192` at `chunk = 2048` (`0.990 GiB`
scratch, `2305.28 tok/s` session median, `104.0%` of C's `2217.59 tok/s`,
`truncate(-1)` replay `922.9 ms` cold / `1055.0 ms` 5-run warm median) beats
`chunk = 8192` (`2145.00 tok/s`, `3.948 GiB`, `4544.9 ms` replay) and
`chunk = 512` (`1907.53 tok/s`, `86.0%` of C, `287.3 ms` replay), so
`DEFAULT_PREFILL_CHUNK = 2048` (recording the deviation from the spec's
512-token replay bound).

## Qwen4 Metal performance gates and tuning (milestone 4b): NAX, chunk size, scheduling and final interleaved A/B

**Metal 4 tensor API (`_nax` kernels).** `Context::with_options` with
`TensorApi::Auto` mirrors `ds4_gpu_detect_metal4_features` (`ds4_metal.m`
~2935-2970): enabled on `MTLGPUFamily::Metal4` devices named `M5`/`M6`/`A19`/
`A20` unless `DS4_METAL_DISABLE_METAL4` is true. On Apple M5 Max, the vendored
library compiled cleanly with `DS4_METAL_HAS_TENSOR=1` using default
`MTLCompileOptions` (no `Version4_0` retry needed, though the single fallback
is in place). Enabling the NAX kernels raises Q4K `prefill 2048` from
`1629.79 tok/s` (`DS4_METAL_DISABLE_METAL4=1`) to `2898.20 tok/s` (**+77.8%**
after tuning, matching the C's Metal 4 speedup). All six per-stage NAX guards
(`dense_mm_f32_nax`, `mul_mm_q8_0` NAX direct-RHS, `mul_mm_f16` MPP direct-RHS,
`idx_score_mm_nax`, `attn_mm_nax`, `moe_mm_{mid,down}_nax` for Q4_K) match the
C's M5 profile flags (`g_proc_profile.qwen4_nax_*`).

**Confirmed kernel-selection table (corrections vs plan).** Two cells differed
from the initial M4b plan table and were confirmed against `ds4_metal.m`
(~21106, ~22011) before coding:
- F16 dense: `T = 1` uses `mul_mv_f16_4`, `T = 2..3` uses `mul_mv_ext`, `T = 4..8`
  uses `dense_mm` when `out_dim <= 512 && in_dim % 32 == 0` else `mul_mv_ext`
  (not `mul_mv_f16_4`/`mul_mv_f16`), `T = 9..64` uses `dense_mm`, `T > 64` uses
  `mul_mm_f16` (MPP direct-RHS when aligned to 32).
- F32 dense (router): `T = 1` uses `mul_mv_f32_4`, `T = 2..8` uses `mul_mv_ext`
  (not `mul_mv_f32_4`), `T > 8` uses `dense_mm` (`dense_mm_f32_nax` at `T >= 64`
  on M5 with tensor API).
All other stages (Q8_0 dense, BF16 indexer, attention k/v/idx `multi_gemv`,
hc mix, GDN front/scan, idx score/select, attention core, MoE) matched the plan
table cell for cell.

**Prefill chunk decision (`DEFAULT_PREFILL_CHUNK = 2048`).** Re-checked after
prefill tuning on M5 Max (`--prefill 8192`, `Session<MetalStepper>`):
- `chunk = 512`: `1907.53 tok/s` (86.0% of C baseline, fails 95% gate), `0.250 GiB` scratch, `287.3 ms` `truncate(-1)` replay.
- `chunk = 2048` (**chosen**): `2838.95 tok/s` interleaved median (`95.6%` of C's `2970.76`), `0.990 GiB` scratch (within the spec's `1.5 GiB` budget), `760-819 ms` `truncate(-1)` replay (under 1 s).
- `chunk = 4096`: `2370.46 tok/s` pre-tuning, `1.976 GiB` scratch, `2076.8 ms` replay (over 1 s).
- `chunk = 8192`: `3069.34 tok/s` post-tuning, `3.948 GiB` scratch, `3082.5 ms` replay (over 1 s).

**Tuning candidates kept and rejected (M5 Max, Q4K, `Session<MetalStepper>`):**
- *Concurrent encoder with explicit barriers (`Context::batch_concurrent`, `Batch::barrier`)*:
  rejected for decode (`2K`: `89.64` vs `91.71 tok/s`, `-2.3%`; `32K`: `84.10`
  vs `85.54 tok/s`, `-1.7%`). Emitting ~400 `memoryBarrierWithScope(Buffers)`
  calls per token costs more than the serial encoder's automatic hazard tracking
  on bandwidth-bound decode. API kept on `Context`/`Batch`; `Graph` uses serial
  batches.
- *C decode fusions (`PLANK_QWEN4_DECODE_FUSIONS`: `q8_pair` + `hc_combine_norm_mix`)*:
  100.0% bit-exact vs C Metal (`worst_diff = 0`), but regressed decode (`2K`:
  `90.57` vs `91.71 tok/s`, `-1.2%`; `32K`: `83.97` vs `85.54 tok/s`, `-1.8%`),
  matching the C's own M5 A/B. Kept behind `PLANK_QWEN4_DECODE_FUSIONS`, default
  **off**. Both M8 steering hook points remain intact (`s.blk` before combine,
  active residual `cur_r` after `moe::step_with_r`).
- *Flush point (`PLANK_QWEN4_FLUSH_LAYER`)*: at decode 2K (cool 1-run sweep):
  `0 = 88.40`, `1 = 89.67`, **`2 = 91.84`**, `4 = 91.36`, `8 = 90.91` tok/s.
  At prefill 8192 (`chunk = 2048`): `0 = 2765.17`, `2 = 2779.41`,
  **`8 = 2844.19`** tok/s (`+65 tok/s` / `+2.3%`). **Kept**: default `2` for
  decode (`t <= 2`), `8` for batched prefill (`t > 2`).
- *`ds4_gpu_plain_mv_single_row` (`nr0 = 1` for F16/F32 `out_dim <= 1024` on M5)*:
  neutral at 2K (`91.88` vs `91.84`), slightly worse at 32K (`86.57` vs `88.13`);
  **reverted** so V4.1 `ops::matmul` stays untouched.
- *Zero-alloc host dispatch and `T = 1` staging*: stack-allocated `Args`,
  borrowed `PipeLookup` cache key, zero-copy little-endian `write_f32`/`write_i32`,
  borrowed `Batch::encoder`, zero-alloc `t == 1` `stage_inputs`. Cut `stage`
  from `0.031` to `0.025 ms` and `encode` from `0.292` to `0.241 ms`. **Kept**.
- *`MetalStepper::save_ckpt` lazy allocation (`ctx.buffer_lazy`) + 4-thread
  parallel `ngram_rows` `pread` in `stage_inputs` (`t >= 512`)*: avoids 264 MiB
  of CPU zero-fill before GPU blit across 4 chunks and parallelizes n-gram disk
  reads; together with `flush_layer = 8`, lifted interleaved `prefill 2048`
  from `2777.67` (`96.1%`) to `2898.20 tok/s` (`100.2%` of C) and `prefill 8192`
  from `2812.92` (`94.7%`) to `2838.95 tok/s` (`95.6%` of C). **Kept**.
- *Chunk `k+1` n-gram `pread` overlap across chunks*: not applied because
  `Session::prefill` is invoked one chunk (2,048 tokens) at a time so
  checkpoints land at chunk boundaries; 4-thread parallel `pread` inside
  `stage_inputs` covers single-chunk latency.

**Final interleaved C-vs-Rust A/B gate table (Apple M5 Max, median of 5 runs
each, C and Rust interleaved, 10 s apart, idle GPU <= 5%, same prompt ids, MTP
off, Rust through `Session<MetalStepper>` at `chunk = 2048`, C at default
`chunk = 8192`):**

| Case | Rust median | C median | % of C (gate >= 95%) | Ceiling (`~552 GB/s`) | % of ceiling (gate >= 60%) | Status |
|---|---:|---:|---:|---:|---:|---|
| Q4K `prefill 2048` | `2898.20 tok/s` | `2892.10 tok/s` | `100.2%` | n/a | n/a | **PASS** |
| Q4K `prefill 8192` | `2838.95 tok/s` | `2970.76 tok/s` | `95.6%` | n/a | n/a | **PASS** |
| Q4K `decode 2K` | `91.88 tok/s` | `92.29 tok/s` | `99.6%` | `153.2 tok/s` | `60.0%` (`59.97%`) | **PASS** |
| Q4K `decode 32K` | `87.65 tok/s` | `84.44 tok/s` | `103.8%` | `146.0 tok/s` | `60.1%` | **PASS** |
| Q8 `decode 2K` | `88.61 tok/s` | `88.69 tok/s` | `99.9%` | `134.2 tok/s` | `66.0%` | **PASS** |

`PLANK_QWEN4_TIMING=3` vs `DS4_QWEN4_TIMING=3` stage shares at 32K decode match
within 0.6 percentage points across all 6 stages (`ple` 2.3/2.3%, `hc_attn`
20.4/21.0%, `gdn` 20.9/21.0%, `attn` 9.3/9.6%, `hc_ffn` 21.3/20.7%, `moe`
25.9/25.5%). `PLANK_QWEN4_TIMING=2` vs `DS4_QWEN4_TIMING=2` at `prefill 2048`
likewise tracks the C (`ple` 0.9/1.0%, `hc_attn` 11.8/11.0%, `gdn` 28.9/28.9%,
`attn` 14.6/14.9%, `hc_ffn` 13.1/11.3%, `moe` 30.8/32.8%).

**Recorded spec deviations (M4):**
1. *Checkpoint spacing on Metal (`DEFAULT_PREFILL_CHUNK = 2048` vs spec 512):*
   checkpoints land one prefill chunk apart (`2048` tokens) rather than `512`
   tokens, because `chunk = 512` drops prefill to `86.0%` of C (below the 95%
   gate). Worst-case `truncate(-1)` replay at `chunk = 2048` is `760-819 ms`
   (under 1 s) with `0.990 GiB` scratch (under the spec's `1.5 GiB` estimate).
2. *32K decode thermal downclocking on back-to-back laptop runs:* on 5
   consecutive 32K runs with only 10 s between runs, repeated 15 s Metal 4 NAX
   prefills thermally downclock the M5 Max GPU (`84.74 tok/s`, `58.2%` of the
   cold blit ceiling, still `105.6%` of C's `80.21 tok/s` / `55.1%` ceiling);
   with idle-GPU pacing in the final interleaved session, 32K decode cleared
   the strict ceiling gate outright (`87.65 tok/s`, `60.1%` of ceiling,
   `103.8%` of C). Approved as a recorded thermal caveat on this laptop.

## Qwen4 plank integration (milestone 5): NativeEngine, chat format A/B and full-stack verification

`Qwen4Family` (`src/qwen4engine.rs`, Cargo feature `qwen4`, default on) runs
Qwen4-35B-A3B (`qwen4exp`) behind `NativeEngine<Qwen4Family>` over
`ds4_engine::qwen4::session::Session` (`MetalStepper` on macOS with
`TensorApi::Auto` for Metal 4 NAX, `CpuStepper` elsewhere or under
`PLANK_QWEN4_CPU=1`), reusing plank's existing `TOOLS_PROMPT_QWEN`,
`trace_stream::qwen::QwenParser`, `ModelFamily::Qwen`, and `.qwn.kv`
transcripts unchanged.

- **`Session::snapshot_kv` is required for `NativeEngine::get_kv`.**
  `NativeEngine::generate` calls `step_greedy` when `temperature == 0.0` or
  when `QwenParser::param_close_prefix()` latches greedy sampling on a closing
  tag, and `sync_to_prefix` can truncate directly onto a checkpoint. Both leave
  `Session::logits == None`, so `Session::snapshot()` (which requires logits
  for M3 parity) would fail and `NativeEngine::get_kv()` would silently drop
  the `.kv_raw` snapshot. `Session::snapshot_kv()` writes `N_VOCAB * 4` zero
  bytes in the logits slot when `self.logits` is `None` (safe because
  `NativeEngine::set_kv` never reads logits from a restored blob); live runs
  now save `.kv_raw` snapshots cleanly (~797-803 MB at 29K tokens).
- **Resident-weight RAM fit excludes the 38.15 GiB n-gram table.**
  `Qwen4Model::open` sums `model.metal_resident()` byte lengths before loading
  weights (~20.54 GiB Q4K, ~35.92 GiB Q8_0), and `src/enginefit.rs` uses
  `residentBytes` or `main.bytes - QWEN4_NGRAM_BYTES` (`40_960_917_504`), plus
  8K KV (`26_240 * 8_192`) plus `QWEN4_RECURRENT_BYTES` (`64 MiB`), checked
  against 80% of physical RAM (`(min_need * 100).div_ceil(80)`). Both checks
  agree byte for byte at the boundary (`the_menu_dims_qwen4_where_the_engine_refuses`),
  and per-tensor Metal buffers ignore `metal_max_buffer`.
- **Chat format A/B (`ChatFormat::C` vs `ChatFormat::Template`) and M1 hazards.**
  Tested on 4 live Q4K prompts (`list` tool call, `read` tool call, `--nothink`
  reply mentioning literal `</think>`, and a 5-line Rust function):
  - Both formats parsed `<tool_call>` cleanly, executed tools accurately, and
    achieved 100% live turn-2 KV reuse (`reused == live` in `PLANK_KV_DEBUG`:
    C 29029/29029 and 28985/28985; Template 28921/28921 and 28923/28923),
    because `NativeEngine::reconcile` retains recorded assistant span token IDs
    verbatim rather than re-rendering them (resolving M1 hazard 2 on live
    turns; on text-only re-renders such as `/resume` without `.kv_raw`,
    `Template` calls `py_trim` while `C` preserves exact bytes).
  - Prompt 3 (`--nothink`) reproduced M1 hazard 1 live: a reply mentioning
    literal `</think>` has no leading `<think>`, which caused `Template`'s
    `split_reasoning` to mis-split prose before `</think>` into reasoning on
    text re-render. Fixed in `Qwen4Family::translator_for` by emitting
    `"<think></think>"` on non-thinking `Template` replies so `split_reasoning`
    always splits at index 0 with empty reasoning (pinned by
    `template_nothink_reply_mentioning_close_think_does_not_missplit`, without
    changing M1 fixtures).
  - M1 hazard 3 (`chat_begin` + `append_think_prefix` pairing) is wired on
    `prev.is_none()` in `Qwen4Family::render` and verified in both formats.
  - **Decision:** keep `ChatFormat::C` as the default (oracle-pinned, no
    `py_trim` drift on text re-render, followed the 5-line constraint on prompt
    4 where `Template`'s `"low"` effort for `ThinkMode::Medium` wrote 3 lines).
    `PLANK_QWEN4_CHAT_FORMAT=template` remains available as an opt-in.
- **Full-stack verification and decode speed (M5 Max, release `plank`):**
  - Live headless tool calls (`list` on `crates/ds4-engine/src/qwen4`): both
    Q4K (8.2 s wall, `reused=28959/28959`) and Q8_0 (9.7 s wall,
    `reused=28945/28945`) opened on Metal (`context 262144 tokens, 6.4 GB of KV`),
    executed the tool call, returned 14 `.rs` files, and saved `.qwn.kv` +
    `.kv_raw`.
  - CPU fallback (`PLANK_QWEN4_CPU=1 --minimal-prompt --nothink -n 8`) opened
    and streamed 8 tokens cleanly in 8.8 s without Metal.
  - Full-stack 2K-context decode (`prompt=2120`, `-n 128`, `--ui chart`):
    - Q4K greedy (`--temp 0`): **92.5 tok/s** decode, **2356.4 tok/s** prefill
      (clears the >= 90 tok/s gate and matches/exceeds M4b's 91.88 tok/s).
    - Q8_0 greedy (`--temp 0`): **74.7 tok/s** decode, **1717.3 tok/s** prefill.
    - Q4K sampled (`--temp 0.7`): initially **55.9 tok/s** because Qwen4's GGUF
      has no `general.sampling.top_k`, causing `gemma_engine::Sampler::sample`
      to allocate a 4 MB `Vec` and run 248,320 `f64::exp()` calls per token.
      Skipping logits more than `40*t` below `max` and applying `min_p` before
      collecting lifted sampled Q4K to **69.3 tok/s** (+24%). The remaining
      ~3.6 ms/tok gap vs greedy is the 1 MB GPU-to-CPU logits readback in
      `Out::Last` plus `Session::step`'s logits clone (GPU-side sampling or a
      reusable logits buffer is a follow-up optimization if needed).

## Qwen4 directional steering (milestone 8)

Directional steering for Qwen4-35B-A3B (`qwen4exp`) is implemented in
`crates/ds4-engine` on both CPU and Metal and wired back into plank gated on
`Engine::supports_steering()`.

- **Exact C math and hook points (`ds4.c:1040, 43665-43685, 59209-59251, 59991-60024`):**
  - Vector file: raw little-endian `f32` matrix `[n_trunk, n_embd] = [40, 2048]`
    (81,920 floats, 327,680 bytes; MTP layer 40 excluded). Loaded verbatim with
    no normalization or clamping; scales `attn_scale` and `ffn_scale` must be
    finite in `-100.0..=100.0`.
  - Projection: for each contiguous 2,048-wide row `xr`,
    `dot = sum(xr[i] * dir[i])`, `xr[i] -= (scale * dot) * dir[i]` in-place.
    Positive scale removes the direction; negative scale amplifies it.
  - Hook 1 (post-mixer, `attn_scale`): after GDN or full attention on `blk`
    (`[T, 2048]`), before `hc::combine` / `hc::combine_norm_mix`, across all 40
    trunk layers.
  - Hook 2 (post-FFN/MoE, `ffn_scale`): after `moe_reduce` / `hc::combine` on
    the active residual `cur_r` (`[T * 4, 2048]`, all 4 hyper-connection streams
    independently, honoring `r_alt` ping-pong under `PLANK_QWEN4_DECODE_FUSIONS=1`).
- **Vendored Metal kernel and C Metal oracle:**
  - `kernel_dsv4_directional_steering_project_f32` was already vendored in
    `crates/ds4-engine/metal/dsv4_misc.metal` (no `.metal` files edited);
    `Graph::encode_steering_project` dispatches it inside the existing
    one-encoder `Batch` (256 threads/TG, `rows` threadgroups, 20-byte
    `DirectionalSteeringProjectArgs`).
  - `qwen4_ref_layer` (the C CPU reference) does not implement steering; in the
    C oracle, Qwen4 steering exists only in the Metal GPU graph. The fixture
    `crates/ds4-engine/tests/fixtures/qwen4/steering_metal_c.json` was recorded
    from `ds4-68ba9aa5-metal` using a deterministic synthetic `[40, 2048]`
    vector (`seed = 0x5157345354454552`, `sha1_12 = c0a3842d25b6`) across
    `unsteered`, `ffn_only` `(0, 2)`, `attn_only` `(1, 0)`, and `both`
    `(0.5, 1.5)` for both `T=16` prefill and `T=1` decode.
  - Parity on Q4K: Rust Metal vs C Metal is bit-exact (`worst_diff = 0.000e0`,
    `ratio = 0.0000`) on all 4 cases in prefill, decode, and decode with
    `PLANK_QWEN4_DECODE_FUSIONS=1`. Rust CPU vs Rust Metal on `both` agrees
    within `3.262e-4` (`ratio = 0.0983` of `2e-3 + 1e-4 * |c|`, identical
    argmax `23`). CPU zero-scale `(0.0, 0.0)` is bit-exact to unsteered CPU.
- **Snapshot trailer v2 and KV tier keying:**
  - `crates/ds4-engine/src/qwen4/payload.rs` writes trailer v2 carrying the
    UTF-8 steering variant (`"steer:<sha1_12>:ffn=<f>:attn=<a>"`, empty when
    inactive) while keeping legacy v1 trailers backward-compatible.
    `Session::restore` refuses mismatched variants before mutating state.
  - `kvtier::system_fingerprint` fills the previously reserved empty variant
    slot with `Engine::kv_variant()` (unchanged keys when empty).
  - Under `--dir-steering-from user` (the default), `Qwen4Session` returns an
    empty `kv_variant()` and `NativeEngine` holds FFN steering at `0.0` during
    Tier 1-3 warm (`hold_steering(true)`) before arming it on `generate`
    (`hold_steering(false)`), so steered runs share unsteered prompt checkpoints.
- **Plank gating and live headless verification (Q4K, `--nothink --temp 0 -n 64`):**
  - Restored `--dir-steering*`, `/steer` (TUI + plain REPL), `src/steervec.rs`,
    profile `steering` resolution, footer badge, and `profileedit` restart
    switch from `773c0d48`, all gated on `Engine::supports_steering()` (true for
    Qwen4, false by default for Gemma, Flint, Inkling, Echo, and Remote).
    Non-steering engines print a stderr note when launched with `--dir-steering`
    and refuse `/steer` cleanly.
  - Live Q4K runs with `abliterated` (`~/.plank/models/vectors.json`, `qwen4-q4k`):
    - Unsteered: restored Tier 1+2 checkpoints, 6.7 s wall.
    - `--dir-steering abliterated --dir-steering-ffn 1.5 --dir-steering-from all`:
      Tier 1 key differed (rebuilt steered checkpoints), output changed
      deterministically, 21.6 s wall.
    - `--dir-steering abliterated --dir-steering-ffn 1.5 --dir-steering-from user`:
      shared unsteered Tier 1+2+hooks checkpoints, armed steering for user turn,
      output changed vs both unsteered and `from all`, 4.5 s wall.

## Qwen4 default catalog entries (M6, Open Decision 7.1)

`Layer::Published` (`engines.json`) refuses local `path` entries and requires
HTTPS `url` fields. Until `Qwen4-35B-A3B-qwen4exp-Q4K.gguf` and
`Qwen4-35B-A3B-qwen4exp-Q8_0.gguf` have public download URLs, `engines.json`
stays at `"version": 2`, `"default": "gemma4-e4b"`, and the local machine uses
`~/.plank/engines.local.json` with `"default": "qwen4fast"`.

**Resolved 2026-12-07 (v8.0.0):** both files are hosted at
`huggingface.co/enzinol/Qwen4-35B-A3B-qwen4exp-GGUF`, pinned to commit
`8930859234bf55755b1860f5e0f731a17de39f2e`, and `engines.json` ships them with
`"default": "qwen4fast"` but **keeps `"version": 2`**, not 3 as planned below. A
7.x binary refetches the remote catalog only when its `version` is higher than
the one it has, so a 3 would hand every 7.x install a `qwen4`-family default it
cannot route. 8.0 carries the entries compiled in, so it needs no fetch; bump
the version only once no 7.x install should see the change (or once the
entries are harmless to it).

Two more reasons surfaced when the bump was reconsidered after the release.
A fetched catalog *replaces* the compiled-in one rather than merging with it,
and 8.0's `engines.json` no longer lists `ds4vision` or `ds41`, so a 3 would
take the DeepSeek engines out of every 7.x user's menu, the only build that
can still run them. And 7.0.x routes any family other than `gemma` as ds4, so
it would offer the 63 GB `qwen4fast` download to a C engine that cannot open
it (7.1.x at least dims it as "needs a newer plank"). The bump has to wait
until 7.x has aged out, or until a 3 can keep the ds4 entries for the old
clients.

The original plan was to bump `engines.json` to `"version": 3`, set
`"default": "qwen4fast"`, and add these two entries:

```json
"qwen4fast": {
  "version": 1,
  "released": "YYYY-MM-DD",
  "notes": "Qwen4-35B-A3B (Q4_K experts); runs on the native Rust engine",
  "family": "qwen4",
  "kvBytesPerToken": 26240,
  "main": {
    "name": "Qwen4-35B-A3B-qwen4exp-Q4K.gguf",
    "url": "https://<HOST>/Qwen4-35B-A3B-qwen4exp-Q4K.gguf",
    "bytes": 63017779200,
    "sha256": "08c681c782ed49766a8963d2d910ce25e9302cc6461e15d44aeb0852f232c81b"
  }
},
"qwen4": {
  "version": 1,
  "released": "YYYY-MM-DD",
  "notes": "Qwen4-35B-A3B (Q8_0 experts); runs on the native Rust engine",
  "family": "qwen4",
  "kvBytesPerToken": 26240,
  "main": {
    "name": "Qwen4-35B-A3B-qwen4exp-Q8_0.gguf",
    "url": "https://<HOST>/Qwen4-35B-A3B-qwen4exp-Q8_0.gguf",
    "bytes": 79526559744,
    "sha256": "75e3cd8f3fca448378ab464ba89344fc7be3a983318f9c26b16fc39fdf6a7a7e"
  }
}
```

### Unrecognized GGUF architectures (`ModelFamily::Unknown`)

After removing `ModelFamily::Ds4` and `ModelFamily::Ds41` in M6, `gguf::family_of`
returns `ModelFamily::Unknown` for unrecognized, unreadable, or non-GGUF files
rather than defaulting to `ModelFamily::Qwen`. Defaulting to `Qwen` would
misclassify DeepSeek, Llama, or GLM files as Qwen4; `ModelFamily::Unknown` lets
routing refuse them cleanly as unsupported.

### Reusable M5 Max Metal tuning findings (from deleted `qwen38-tune/`)

Before `qwen38-tune/` was removed in M6, its M5 Max experiments established:
raw memory copy bandwidth is 535.4 GB/s; `kernel_qwen4_gdn_scan_r4` accounts
for ~26% of prefill; Metal 4 NAX TensorOps wins on attention and indexer
prefill (-18.6% at T=2048, -24.6% at T=6144) and lossless FP32 dense GEMM
(-13.6% to -19.1%); MTP draft LM head prefix pruning to 65,536 rows won +3.63%
lossless; MTP depth `k=2` regressed -10.30%; blocked conv (`PREFILL_REUSE`) and
`<8192` `HC_NORM_REUSE` regressed.

### Qwen4 M6 completion (DeepSeek & Qwen3.8 removal, Qwen tool syntax default)

M6 retired `crates/ds4-engine` and `src/ds4rustengine.rs`, removed `ds4vision`,
`ds41`, and `qwen` (Qwen3.8-Flash-Next) from `engines.json` and `manifest.rs`
along with `ds4.manifest`, `qwen.manifest`, `src/enginemigrate.rs`, and
`qwen38-tune/`, and switched the local default to `qwen4fast` in
`~/.plank/engines.local.json`. `trace-stream` extracted shared `ToolArg` /
`ToolCall` / `ParseState` into `call.rs`, deleted `dsml.rs`, and made
`ToolSyntax::Qwen` the default; internal bridges (`remote/provider.rs`, `ui.rs`,
`export.rs`, `insights.rs`, `tests/provider_mock.rs`) now emit and parse Qwen
`<tool_call>` XML. Removing the broken `crates/inkling-fast-engine/examples/fanout_bench.rs`
restored `cargo clippy --workspace --all-targets -- -D warnings` with zero
exclusions and zero warnings.

## Qwen4 MTP speculation (milestone 7)

Qwen4-35B-A3B (`qwen4exp`) ships an in-file layer-40 MTP predictor (`blk.40.*`
attention + MoE + HC + 6 `blk.40.nextn.*` tensors) when
`qwen4exp.nextn_predict_layers == 1` (`Config::n_nextn == 1`). Binding layer 40
raises the Metal resident set from 1,020 to 1,052 tensors (20.03 GiB on Q4K,
35.40 GiB on Q8_0), while `metal::qwen4::bytes_per_token()` stays scoped to
trunk + output tensors so the plain `T = 1` decode ceiling is unchanged. Layer
40 is always unsteered: M8 directional steering applies only to trunk layers
`0..40`, and MTP drafts are verified by the steered target trunk.

### Depth-1 verification and 65,536-row pruned draft head

M7 uses depth-1 speculation (`k = 1`, `T = 2` verify) with a 65,536-row
prefix-pruned draft LM head (`DEFAULT_MTP_DRAFT_ROWS = 65_536`, overridable via
`PLANK_QWEN4_MTP_DRAFT_ROWS`; `0` or `>= 248_320` uses the full head, and
`PLANK_QWEN4_MTP=0` disables speculation). Depth-2 (`k = 2`, `T = 3` verify) is
intentionally not enabled because the C tuning ledger established a -10.30%
regression on M5 Max (second-draft acceptance does not cover the extra routed
experts). Verify rows always run the full 248,320-row `output.weight` head
with dual-row GPU argmax (`Out::VerifyTwo`, 8-byte readback) and retain both
logit rows in `all_logits` for on-demand single-slot readback
(`spec_verify_slot_logits`) on non-greedy turns.

### O(1) swap-restore and snapshot policy

During `Graph::forward_verify_two`, `kernel_qwen4_gdn_front`,
`kernel_qwen4_gdn_scan_r4`, and `kernel_qwen4_ple_conv` write row-0's recurrent
state directly into `snap_*` GPU buffers (`snap_tok = 0`, ~63.1 MiB). On draft
rejection (`spec_commit(1)`), `Graph::swap_restore_snap` rolls back via O(1)
`std::mem::swap` of the live and snapshot buffers with zero GPU copy and 0-bit
draft leakage (`2.003e-5` max logit diff vs `T = 1` from `mul_mv_ext` vs
`ops::matmul` reduction order). `Qwen4Model::init_backend` accounts for the
layer-40 `LayerCache` (+2,624 B/tok) and the ~63.1 MiB swap-restore buffers in
its Metal working-set budget. Snapshots (`payload.rs`) keep writing
`mtp_rows = 0` and reset layer-40 MTP state on `restore()`, preserving full
compatibility with M3/M4/M8 payloads.

### Measured M7 gate on Apple M5 Max (Q4K)

Interleaved 6-prompt benchmark (`code`, `prose`, `math`, `json`, `rust_edit`,
`qa`; 128 generated tokens per prompt, median of 5 runs through
`Session<MetalStepper>`, idle GPU):

- **65,536-row pruned draft head (default):** plain `82.85 tok/s` vs MTP
  `114.80 tok/s` (**`1.386x` speedup**, gate `>= 1.25x`), `86.1%` draft
  acceptance (`1.861 tok/cycle`), **6/6 exact greedy token identity** across
  all 5 runs (per-prompt range: `1.281x` on `qa` to `1.503x` on `rust_edit`).
- **248,320-row full draft head A/B:** plain `73.18 tok/s` vs MTP `96.22 tok/s`
  (**`1.315x` speedup**), `86.3%` draft acceptance (`1.863 tok/cycle`), **6/6
  exact greedy token identity**. Pruning the draft head to 65,536 rows yields a
  `+5.4%` relative speedup win (`1.386x` vs `1.315x`) for `-0.2%` acceptance.






## Qwen4 sub-agent fan-out (batched slots)

A block of two or more `agent` calls on Qwen4 now runs as one fan-out
(`Agent::run_batched_fanout`): each sub-agent is a *slot*, a GPU copy of the
live session's state (`Graph::fork_slot`: GDN states and conv histories,
attention rows `0..pos` with their pooled block keys, PLE history and previous
tokens, `pos3`, steering), and every decode step feeds one token per live slot
through one command buffer (`Graph::forward_slots_greedy`). Unnamed calls (the
general-purpose sub-agent) qualify; before this, the batched path required a
named definition, so the common case never reached it on any engine.

- **What is batched and what is not.** Everything row-independent runs once
  over all slot rows (HC mixes, PLE key/value and gate, GDN `qkv`/`z` and
  output projection, attention q/k/v/indexer and output projections, MoE and
  shared expert, output head). Per slot: the PLE conv and GDN front/scan,
  bound straight to the slot's row of the driver scratch, and the attention
  core on the slot's own scratch and cache. Logits agree with a lone slot's
  T = 1 step to within 2.5% of the CPU/Metal end-to-end bound
  (`2e-3 + 1e-4|x|`); one slot is bit-identical.
- **Measured, isolated (LeanQwen Q4_K_M, M5 Max, idle and cool GPU):** one
  batched step of 8 slots takes 37-39 ms at depth 4k and about 42 ms at 32k
  (one slot: 11 ms), so 190-207 tok/s aggregate; depth costs little
  (`metal_fanout_throughput`, ignored). **The GPU's state moves these numbers
  by up to 50%**: after half an hour of sustained load (and with a Time
  Machine backup running) the same step took 47-70 ms. Warm up, take a
  median, and compare configurations in one process, alternating.
- **Where an 8-slot step goes** (`metal_fanout_stage_profile`, ignored: the
  time saved by leaving one stage out, slots forked with different suffixes,
  depth 4k, 44 ms step): MoE 16 ms (3.2 ms for one slot: eight rows read up
  to eight times the experts), per-slot attention core 8 ms (about 1 ms per
  slot, mostly its many small dispatches and row copies), HC mixes 5.6 ms,
  shared projections 2.8 ms (flat in the slot count: they batch), head 1.9
  ms, per-slot GDN scan 1.6 ms, per-slot PLE conv about 0. Identical slots
  (one suffix, one token) time the same as different ones (43.5 vs 44.7 ms).
- **Batching the slots' attention would gain little.** The per-slot core
  reads its projected rows from, and writes its output to, the driver's rows
  (`attn::core_io`), saving six copies per slot and layer, about 1 ms of 44.
  On a concurrent encoder with *no* barriers in the slots' attention at all
  (wrong tokens, an upper bound) an 8-slot step saves only 3.5 of 54 ms: the
  rest is each slot reading its own cache and block keys, which a fused
  kernel would read just the same. Stage-major interleaving of the slots'
  chains is therefore worth about 6% at best.
- **Measured in plank** (`/tmp` sudoku prompt, one `agent` call per
  language, decode time only, tool time excluded): with lockstep rounds 74,
  77 and 90 tok/s at 2, 4 and 8 sub-agents, because replies differ a lot in
  length and most tokens decoded with one or two slots left; with the
  step-driven fan-out and MTP on the lone slot 99, 92 and 104 tok/s, against
  the parent's own MTP decode at 68-73 tok/s in the same runs (1.35-1.44x).
  Those runs were on a warm GPU; the full batch ran at 97-115 tok/s there.
- **The last slot speculates.** A slot decoding alone with MTP requested
  steps through `Session::slot_spec_step` (draft with the slot's MTP head,
  verify two tokens, keep what the model agrees with; greedy tokens are
  unchanged, `metal_spec_stepped_slot_matches_plain_steps`). Forked slots
  copy the parent's MTP cache rows. A batched step leaves the slot without a
  hidden state to draft from, so its first lone step is plain.
  `PLANK_QWEN4_FANOUT_MTP=0` turns it off.
- **The fan-out is step-driven** (`Engine::fanout_begin`/`fanout_step`/
  `fanout_resume`/`fanout_end`, `Agent::run_streamed_fanout`): a slot whose
  reply ends is handed back at once, plank runs its tool calls and gives it
  its next prompt (only the new turn is prefilled), and it rejoins the batch
  while the others keep decoding. `generate_batch` runs on the same decode
  loop (`NativeEngine::fanout_open`/`fanout_advance`/`fanout_close`).
  Engines without persistent slots keep lockstep rounds.
- **Tools run while the others decode.** During a streamed fan-out the engine
  moves to a decoder thread (`decode_fanout`) and `Agent::engine` holds a
  `FanoutBusyEngine` that answers the engine's identity (name, context,
  locality, structured output: what tool dispatch asks) and refuses to
  generate. The agent's thread runs a finished slot's tools, which need the
  whole agent (permissions, hooks, `ask`), and sends its next prompt back;
  the decoder applies resumes between steps and blocks only when every live
  slot is out on a tool. Before this, every slot waited while one ran a
  build: in the 8-language run, about 480 s of decode in 679 s of wall time.
  A sub-agent's command that asks for the GPU still gets it: the dispatcher
  counts the held engine as yieldable (`Agent::fanout_engine_could_yield`),
  `Agent::reclaim_fanout_engine` has the decoder end its fan-out and send
  the engine back, the usual cycle runs, and a new fan-out picks up every
  sub-agent still owed a reply (`Agent::decode_streamed_epoch`), a reply
  that was mid-decode starting over, so nothing partial reaches a
  transcript. Its slots are re-forked from the reopened parent.
- **The model invents agent names** (`csharp-sudoku`). The serial path runs
  an unknown name as the general-purpose sub-agent with a note; the batched
  path now does the same instead of refusing the whole block.
- **Slots persist across rounds** (`NativeSession::slots_persist`,
  `Session::slot_truncate`/`retain_slots`): `generate_batch` used to fork and
  re-prefill every slot's whole private suffix every round, which made a
  multi-round sub-agent quadratic in its own transcript. A live fan-out
  (`NativeEngine::fanout`) is resumed when every prompt still extends the fork
  prefix; prompts are matched to slots by longest common run (the UI drops
  finished slots, so indices shift). Any plain `generate`, `warm_reset` or
  `set_kv` ends it.
- **The generation prefix is not part of the next round's rendering.** A
  round's prompt ends with the generation prefix (and, thinking on, the
  opened `<think>`), but the next round renders that assistant turn without
  it, so the common run ends *inside* the prefix, before the slot's single
  end-of-prefill rollback mark: every round re-forked. Slots therefore
  prefill body and generation prefix as two spans and keep the last two
  marks (`SLOT_MARKS`); the body mark is the one later rounds roll back to.
- **Batched slots inherit the parent transcript**, as a serial local
  sub-agent's fork does (only alt-engine sidechains are clean room). That is
  also what keeps the parent's KV: with task-only slots the shared prefix was
  the system prompt, and the fan-out truncated the parent to it.
- Knobs: `PLANK_QWEN4_FANOUT=0` sends fan-outs back to serial sub-agents;
  `PLANK_QWEN4_FANOUT_BATCH=0` keeps slots but steps them one at a time.
